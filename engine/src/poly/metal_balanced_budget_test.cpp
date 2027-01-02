#include "metal_balanced_budget.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>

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

        // Deferred vision grow with 0 freed_prompt and 0 shrink triggers cleanly even when unclamp=false,
        // while still respecting CRITICAL pressure and swap_growing guards.
        MetalEndReadReclaimInput vis_def = in;
        vis_def.freed_prompt_bytes = 0;
        vis_def.peak_cache_bytes = vis_def.held_cache_bytes;
        vis_def.unclamp = false;
        vis_def.vision_grow_deferred = true;
        const MetalEndReadReclaimResult rvd = metal_evaluate_end_read_reclaim_calc(vis_def);
        CHECK(rvd.should_grow && rvd.target_bytes == size_t(1500) * MiB &&
              std::strcmp(rvd.reason, "end-read-vision-reclaim") == 0);
        vis_def.eff_pressure = kMetalVmPressureCritical;
        CHECK(!metal_evaluate_end_read_reclaim_calc(vis_def).should_grow);
        vis_def.eff_pressure = kMetalVmPressureNormal;
        vis_def.swap_growing = true;
        CHECK(!metal_evaluate_end_read_reclaim_calc(vis_def).should_grow);

        // Fix 3 (legacy): transient CRITICAL / swap_growing pauses MUST preserve vision_grow_deferred;
        // clear only on all_cached, actual grow, or calm/non-critical non-swap-growing no-headroom.
        CHECK(!metal_legacy_end_read_should_clear_vision_defer_calc(
            true, false, false, false, false, kMetalVmPressureCritical, false, nullptr));
        CHECK(!metal_legacy_end_read_should_clear_vision_defer_calc(
            true, false, false, false, false, kMetalVmPressureWarn, true, nullptr));
        CHECK(!metal_legacy_end_read_should_clear_vision_defer_calc(
            true, false, false, false, true, kMetalVmPressureWarn, true, "no-headroom"));
        CHECK(metal_legacy_end_read_should_clear_vision_defer_calc(
            true, false, false, false, true, kMetalVmPressureWarn, false, "no-headroom"));
        CHECK(metal_legacy_end_read_should_clear_vision_defer_calc(
            true, false, true, true, true, kMetalVmPressureWarn, true, "end-read-swap-reclaim"));
        CHECK(metal_legacy_end_read_should_clear_vision_defer_calc(
            true, true, false, false, false, kMetalVmPressureCritical, true, nullptr));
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

void test_proc_fp_growth_thresholds_and_failsafe() {
    constexpr uint64_t base_fp = 6000 * MiB;

    // 1. Missing / uninitialized proc_phys_footprint MUST fail-safe conservative (true).
    {
        MetalVmSample invalid_fp{4000 * MiB, 2000 * MiB, 6000 * MiB, 5000 * MiB, true, kMetalVmPressureWarn, 0};
        CHECK(!invalid_fp.proc_phys_footprint_valid);
        CHECK(metal_proc_fp_is_growing_calc(invalid_fp, base_fp, base_fp));
        invalid_fp.proc_phys_footprint_bytes = base_fp;
        CHECK(metal_proc_fp_is_growing_calc(invalid_fp, base_fp, base_fp));

        MetalVmSample valid_fp = invalid_fp;
        valid_fp.proc_phys_footprint_valid = true;
        // Uninitialized prev baseline (UINT64_MAX) -> conservative true even if low == curr.
        CHECK(metal_proc_fp_is_growing_calc(valid_fp, UINT64_MAX, base_fp));
        CHECK(metal_proc_fp_is_growing_calc(valid_fp, UINT64_MAX, UINT64_MAX));
        // Default MetalMindInput keeps proc_fp_growing == true for full backward compatibility.
        CHECK(MetalMindInput{}.proc_fp_growing);
    }

    // 2. Exact single-interval jump boundary: +64 MiB (false) vs +64 MiB + 1 (true).
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.proc_phys_footprint_valid = true;

        vm.proc_phys_footprint_bytes = base_fp;
        CHECK(!metal_proc_fp_is_growing_calc(vm, base_fp, base_fp));

        vm.proc_phys_footprint_bytes = base_fp + kMetalProcFpJumpBytes;
        CHECK(!metal_proc_fp_is_growing_calc(vm, base_fp, base_fp));

        vm.proc_phys_footprint_bytes = base_fp + kMetalProcFpJumpBytes + 1;
        CHECK(metal_proc_fp_is_growing_calc(vm, base_fp, base_fp));

        // low == UINT64_MAX still enforces the single-interval jump guard without creep false positives.
        vm.proc_phys_footprint_bytes = base_fp + kMetalProcFpJumpBytes;
        CHECK(!metal_proc_fp_is_growing_calc(vm, base_fp, UINT64_MAX));
        vm.proc_phys_footprint_bytes = base_fp + kMetalProcFpJumpBytes + 1;
        CHECK(metal_proc_fp_is_growing_calc(vm, base_fp, UINT64_MAX));
    }

    // 3. Exact slow cumulative creep boundary: +32 MiB * 4 = +128 MiB (false) vs +128 MiB + 1 (true).
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.proc_phys_footprint_valid = true;

        uint64_t prev = base_fp;
        for (int step = 1; step <= 4; ++step) {
            vm.proc_phys_footprint_bytes = base_fp + uint64_t(step) * (32 * MiB);
            CHECK(!metal_proc_fp_is_growing_calc(vm, prev, base_fp));
            prev = vm.proc_phys_footprint_bytes;
        }
        // One more byte above +128 MiB creep (even with a 1-byte single-interval delta) trips true!
        vm.proc_phys_footprint_bytes = base_fp + kMetalProcFpCreepBytes + 1;
        CHECK(metal_proc_fp_is_growing_calc(vm, prev, base_fp));
    }

    // 4. Footprint drop after free (curr < prev and/or curr < low) and near-UINT64_MAX overflow safety.
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.proc_phys_footprint_valid = true;

        vm.proc_phys_footprint_bytes = base_fp - 512 * MiB;
        CHECK(!metal_proc_fp_is_growing_calc(vm, base_fp, base_fp));
        CHECK(!metal_proc_fp_is_growing_calc(vm, base_fp, base_fp - 128 * MiB));

        vm.proc_phys_footprint_bytes = UINT64_MAX - 1;
        CHECK(!metal_proc_fp_is_growing_calc(vm, UINT64_MAX - 10, UINT64_MAX - 20));
    }
}

void test_external_swap_burst_proc_fp_guard_and_invariants() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t metal_rec_max = size_t(12) * GiB;
    constexpr size_t non_cache_metal = size_t(2650) * MiB;
    constexpr size_t host_own = size_t(150) * MiB;  // non_cache total = 2800 MiB
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);

    auto make_16g = [&](size_t held, uint64_t swap_used, uint32_t pressure, uint64_t comp_bytes,
                        uint64_t proc_fp_bytes, bool proc_fp_valid = true) {
        MetalMindInput in{};
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = non_cache_metal + held;
        in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
        in.reserve_bytes = size_t(512) * MiB;
        in.base_host_reserve_bytes = hres16;
        in.total_ram_bytes = total_16g;
        in.vm = {3200 * MiB, comp_bytes, 6000 * MiB, swap_used, true, pressure, 0, proc_fp_bytes, proc_fp_valid};
        in.host_avail_bytes = 6000 * MiB;
        in.host_footprint_bytes = host_own;
        in.allow_grow = true;
        in.mid_gen = false;
        in.growth_samples = 1;
        in.growth_sample_due = true;
        return in;
    };

    // 1a. 16 GiB Mac external-swap replay A: swap 6485 -> 6807 MiB (+322 MiB), pressure=2 (WARN),
    //     swap_growing=true, severe_swap_thrash=true, held=3957 MiB, proc_fp flat -> proc_fp_growing=false.
    //     MUST NOT falsely shrink-cap, AND allow_grow=true MUST NOT grow during external swap_growing=true!
    {
        const uint64_t fp_base = 6700 * MiB;
        MetalMindInput case_a = make_16g(size_t(3957) * MiB, 6807 * MiB, kMetalVmPressureWarn, 3000 * MiB, fp_base);
        case_a.swap_growing = true;
        case_a.severe_swap_thrash = true;
        case_a.proc_fp_growing = metal_proc_fp_is_growing_calc(case_a.vm, fp_base, fp_base);
        CHECK(!case_a.proc_fp_growing);

        const MetalMindResult r_guard = metal_evaluate_mind_calc(case_a);
        CHECK(r_guard.action == MetalMindAction::None);
        CHECK(std::strcmp(r_guard.reason, "vm-pressure") == 0);
        CHECK(r_guard.next_growth_samples == 0);

        // Even with lower held cache (ample grow headroom), external swap_growing=true still pauses growth.
        MetalMindInput case_a_under = case_a;
        case_a_under.held_cache_bytes = size_t(2000) * MiB;
        case_a_under.metal_allocated_bytes = non_cache_metal + case_a_under.held_cache_bytes;
        case_a_under.free_vram_bytes = metal_rec_max - case_a_under.metal_allocated_bytes;
        const MetalMindResult r_no_grow = metal_evaluate_mind_calc(case_a_under);
        CHECK(r_no_grow.action == MetalMindAction::None);
        CHECK(std::strcmp(r_no_grow.reason, "vm-pressure") == 0);
        CHECK(r_no_grow.next_growth_samples == 0);

        // Contrast: with proc_fp_growing=true (pre-fix behavior / own footprint growth), shrink-cap fires.
        MetalMindInput case_a_own = case_a;
        case_a_own.proc_fp_growing = true;
        const MetalMindResult r_own = metal_evaluate_mind_calc(case_a_own);
        CHECK(r_own.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_own.reason, "shrink-cap") == 0);
        CHECK(r_own.cap_clamped);
    }

    // 1b. 16 GiB Mac external-swap replay B: swap 5063 -> 5558 MiB (+495 MiB), pressure=2 (WARN),
    //     swap_growing=true, severe_swap_thrash=true, held=4225 MiB, proc_fp flat -> proc_fp_growing=false.
    {
        const uint64_t fp_base = 6950 * MiB;
        MetalMindInput case_b = make_16g(size_t(4225) * MiB, 5558 * MiB, kMetalVmPressureWarn, 2800 * MiB, fp_base);
        case_b.swap_growing = true;
        case_b.severe_swap_thrash = true;
        case_b.proc_fp_growing = metal_proc_fp_is_growing_calc(case_b.vm, fp_base, fp_base);
        CHECK(!case_b.proc_fp_growing);

        const MetalMindResult r_guard = metal_evaluate_mind_calc(case_b);
        CHECK(r_guard.action == MetalMindAction::None);
        CHECK(std::strcmp(r_guard.reason, "vm-pressure") == 0);
        CHECK(r_guard.next_growth_samples == 0);

        // Contrast: if own footprint grew, shrink-cap fires and slashes cap down to -2 GiB trim.
        MetalMindInput case_b_own = case_b;
        case_b_own.proc_fp_growing = true;
        const MetalMindResult r_own = metal_evaluate_mind_calc(case_b_own);
        CHECK(r_own.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_own.reason, "shrink-cap") == 0);
        CHECK(r_own.cap_clamped);
    }

    // 2. Own footprint growing (> 64 MiB single jump OR > 128 MiB creep) alongside swap_growing / severe_swap_thrash
    //    MUST still trigger shrink-cap normally.
    {
        const uint64_t fp_base = 6700 * MiB;
        MetalMindInput jump_in = make_16g(size_t(3957) * MiB, 6807 * MiB, kMetalVmPressureWarn, 3000 * MiB,
                                          fp_base + kMetalProcFpJumpBytes + 1);
        jump_in.swap_growing = true;
        jump_in.severe_swap_thrash = true;
        jump_in.proc_fp_growing = metal_proc_fp_is_growing_calc(jump_in.vm, fp_base, fp_base);
        CHECK(jump_in.proc_fp_growing);
        const MetalMindResult r_jump = metal_evaluate_mind_calc(jump_in);
        CHECK(r_jump.action == MetalMindAction::Shrink && std::strcmp(r_jump.reason, "shrink-cap") == 0);

        MetalMindInput creep_in = make_16g(size_t(3957) * MiB, 6807 * MiB, kMetalVmPressureWarn, 3000 * MiB,
                                           fp_base + kMetalProcFpCreepBytes + 1);
        creep_in.swap_growing = true;
        creep_in.severe_swap_thrash = true;
        creep_in.proc_fp_growing = metal_proc_fp_is_growing_calc(creep_in.vm, fp_base + 100 * MiB, fp_base);
        CHECK(creep_in.proc_fp_growing);
        const MetalMindResult r_creep = metal_evaluate_mind_calc(creep_in);
        CHECK(r_creep.action == MetalMindAction::Shrink && std::strcmp(r_creep.reason, "shrink-cap") == 0);
    }

    // 3. XNU CRITICAL pressure (4) with proc_fp_growing == false MUST still shrink unconditionally (>= 1..2 GiB),
    //    even during mid_gen == true and shrink_cooldown == true.
    {
        const size_t base_cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false, kMetalVmPressureNormal);
        const size_t non_cache_total = non_cache_metal + host_own;

        // 3a. Low swap (1 GiB): CRITICAL applies >= 1 GiB min trim.
        MetalMindInput crit_lo = make_16g(base_cap16 - non_cache_total, 1 * GiB, kMetalVmPressureCritical,
                                          2000 * MiB, 6700 * MiB);
        crit_lo.proc_fp_growing = false;
        crit_lo.mid_gen = true;
        crit_lo.shrink_cooldown = true;
        const MetalMindResult r_lo = metal_evaluate_mind_calc(crit_lo);
        CHECK(r_lo.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_lo.reason, "critical") == 0);
        CHECK(r_lo.eff_small_cap == base_cap16 - kMetalPressureCriticalMinTrimBytes);

        // 3b. High swap (6.5 GiB): CRITICAL applies full 2 GiB trim even with proc_fp_growing == false.
        MetalMindInput crit_hi = make_16g(size_t(3957) * MiB, 6807 * MiB, kMetalVmPressureCritical,
                                          2000 * MiB, 6700 * MiB);
        crit_hi.proc_fp_growing = false;
        crit_hi.mid_gen = true;
        crit_hi.shrink_cooldown = true;
        const MetalMindResult r_hi = metal_evaluate_mind_calc(crit_hi);
        CHECK(r_hi.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_hi.reason, "critical") == 0);
        CHECK(r_hi.eff_small_cap == base_cap16 - size_t(2) * GiB);

        // 3c. target == 0 (hard reserve deficit) with proc_fp_growing == false MUST shrink immediately
        //     under NORMAL/WARN even during mid_gen == true and shrink_cooldown == true.
        MetalMindInput hard_zero = make_16g(size_t(400) * MiB, 2 * GiB, kMetalVmPressureNormal,
                                            2000 * MiB, 6700 * MiB);
        hard_zero.host_avail_bytes = 0;
        hard_zero.proc_fp_growing = false;
        hard_zero.mid_gen = true;
        hard_zero.shrink_cooldown = true;
        const MetalMindResult r_zero = metal_evaluate_mind_calc(hard_zero);
        CHECK(r_zero.action == MetalMindAction::Shrink);
        CHECK(r_zero.target_bytes == 0);
        CHECK(std::strcmp(r_zero.reason, "hard-deficit") == 0);
    }

    // 4. Swap >= calm ceiling with proc_fp_growing == false MUST still fire full ceiling shrink unconditionally:
    //    12 GiB under NORMAL/WARN, and 6.5 GiB when pressure is unknown (0).
    {
        const size_t base_cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false, kMetalVmPressureNormal);
        for (uint32_t lvl : {kMetalVmPressureNormal, kMetalVmPressureWarn}) {
            MetalMindInput ceil_in = make_16g(size_t(3957) * MiB, kMetalNormalPressureSwapCeilingBytes, lvl,
                                              2000 * MiB, 6700 * MiB);
            ceil_in.swap_growing = false;
            ceil_in.severe_swap_thrash = false;
            ceil_in.proc_fp_growing = false;
            const MetalMindResult r = metal_evaluate_mind_calc(ceil_in);
            CHECK(r.action == MetalMindAction::Shrink);
            CHECK(std::strcmp(r.reason, "shrink-cap") == 0);
            CHECK(r.eff_small_cap == base_cap16 - size_t(2) * GiB);
        }

        MetalMindInput unk_ceil = make_16g(size_t(3957) * MiB, kMetalCalmSwapCeilingBytes, 0,
                                           2000 * MiB, 6700 * MiB);
        unk_ceil.swap_growing = false;
        unk_ceil.severe_swap_thrash = false;
        unk_ceil.proc_fp_growing = false;
        const MetalMindResult r_unk = metal_evaluate_mind_calc(unk_ceil);
        CHECK(r_unk.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_unk.reason, "shrink-cap") == 0);
        CHECK(r_unk.eff_small_cap == base_cap16 - size_t(2) * GiB);
    }

    // 5. WARN (2) && compressor > 35% RAM grow pause (with swap_growing=false, proc_fp_growing=false, ample headroom),
    //    while exact 35% boundary and NORMAL (1) with wired+comp <= 65% still allow growth.
    {
        const uint64_t warn_comp_limit =
            (total_16g / 100) * kMetalWarnCompressorPausePct +
            ((total_16g % 100) * kMetalWarnCompressorPausePct) / 100;
        // wired=2000 MiB + comp=5735 MiB (~35%) = 7735 MiB <= 65% (10649 MiB), so ONLY the WARN+comp>35% rule triggers.
        MetalMindInput warn_hi = make_16g(size_t(2000) * MiB, 2 * GiB, kMetalVmPressureWarn,
                                          warn_comp_limit + 1, 5000 * MiB);
        warn_hi.vm.wired_bytes = 2000 * MiB;
        warn_hi.host_avail_bytes = 8 * GiB;
        warn_hi.swap_growing = false;
        warn_hi.proc_fp_growing = false;

        const MetalMindResult r_pause = metal_evaluate_mind_calc(warn_hi);
        CHECK(r_pause.action == MetalMindAction::None);
        CHECK(std::strcmp(r_pause.reason, "vm-pressure") == 0);
        CHECK(r_pause.next_growth_samples == 0);

        // Exact 35% boundary under WARN (<= 35%) still allows growth.
        MetalMindInput warn_eq = warn_hi;
        warn_eq.vm.compressor_bytes = warn_comp_limit;
        const MetalMindResult r_eq = metal_evaluate_mind_calc(warn_eq);
        CHECK(r_eq.action == MetalMindAction::Grow);
        CHECK(std::strcmp(r_eq.reason, "grow-headroom") == 0);

        // NORMAL (1) with compressor > 35% (and wired + comp <= 65%) still allows growth as before.
        MetalMindInput norm_hi = warn_hi;
        norm_hi.vm.pressure_level = kMetalVmPressureNormal;
        const MetalMindResult r_norm = metal_evaluate_mind_calc(norm_hi);
        CHECK(r_norm.action == MetalMindAction::Grow);
        CHECK(std::strcmp(r_norm.reason, "grow-headroom") == 0);
    }
}

void test_proc_fp_calm_rebaseline_plateau_vs_creep() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr size_t metal_rec_max = size_t(12) * GiB;
    constexpr size_t non_cache_metal = size_t(2650) * MiB;
    constexpr size_t host_own = size_t(150) * MiB;
    constexpr uint64_t kSpacingMs = 5000;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);

    auto make_mind_in = [&](const MetalVmSample& vm, bool swap_grow, bool severe_thrash, bool fp_grow) {
        MetalMindInput in{};
        in.held_cache_bytes = size_t(4225) * MiB;
        in.metal_allocated_bytes = non_cache_metal + in.held_cache_bytes;
        in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
        in.reserve_bytes = size_t(512) * MiB;
        in.base_host_reserve_bytes = hres16;
        in.total_ram_bytes = total_16g;
        in.vm = vm;
        in.host_avail_bytes = 6000 * MiB;
        in.host_footprint_bytes = host_own;
        in.allow_grow = true;
        in.swap_growing = swap_grow;
        in.severe_swap_thrash = severe_thrash;
        in.proc_fp_growing = fp_grow;
        return in;
    };

    // Failure Scenario A (decoupled swap rebaseline):
    //   External swap burst (5063 -> 5558 MiB, swapout 100 -> 595 MiB) ends, followed by 0 new swap while
    //   proc_fp grows +35 MiB/turn every 6s across 4 turns (+140 MiB total).
    //   Swap MUST rebaseline independently by t=21s so at t=33s (when proc_fp_growing == true)
    //   swap_growing == false and ZERO delayed shrink-cap occurs!
    {
        const uint64_t sw0 = 5063 * MiB;
        const uint64_t sw1 = 5558 * MiB;
        const uint64_t so0 = 100 * MiB;
        const uint64_t so1 = 595 * MiB;
        const uint64_t fp0 = 6700 * MiB;

        MetalCalmSwapRebaselineState swap_st{sw0, so0, 0, UINT64_MAX};
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};
        uint64_t prev_sw = sw0;
        uint64_t prev_so = so0;
        uint64_t prev_fp = fp0;

        struct StepOut {
            bool swap_rb = false;
            bool fp_rb = false;
            bool swap_grow = false;
            bool severe_thrash = false;
            bool fp_grow = false;
        };
        auto step_poll = [&](uint64_t now_ms, const MetalVmSample& vm) {
            const uint64_t snap_sw = prev_sw;
            const uint64_t snap_so = prev_so;
            const uint64_t snap_fp = prev_fp;
            StepOut out{};
            out.swap_rb = metal_step_calm_swap_rebaseline_calc(swap_st, vm, snap_sw, snap_so, now_ms, kSpacingMs);
            out.fp_rb = metal_step_calm_proc_fp_rebaseline_calc(fp_st, vm, now_ms, kSpacingMs);
            out.swap_grow = metal_swap_is_growing_calc(vm, snap_sw, swap_st.swap_low_bytes, snap_so);
            out.fp_grow = metal_proc_fp_is_growing_calc(vm, snap_fp, fp_st.proc_fp_low_bytes);
            const bool so_jump = snap_so != UINT64_MAX && vm.swapout_bytes > snap_so &&
                                 (vm.swapout_bytes - snap_so) > kMetalSwapThrashBytes;
            const bool so_win = swap_st.swapout_window_base_bytes != UINT64_MAX &&
                                vm.swapout_bytes > swap_st.swapout_window_base_bytes &&
                                (vm.swapout_bytes - swap_st.swapout_window_base_bytes) > 2 * kMetalSwapThrashBytes;
            out.severe_thrash = so_jump || so_win;
            if (vm.valid) {
                prev_sw = vm.swap_used_bytes;
                swap_st.swap_low_bytes = std::min(swap_st.swap_low_bytes, vm.swap_used_bytes);
                prev_so = vm.swapout_bytes;
                if (vm.proc_phys_footprint_valid) {
                    prev_fp = vm.proc_phys_footprint_bytes;
                    fp_st.proc_fp_low_bytes = std::min(fp_st.proc_fp_low_bytes, vm.proc_phys_footprint_bytes);
                }
            }
            return out;
        };

        // t=10s: external swap burst while proc_fp stays flat -> blocked by proc_fp guard (no shrink).
        const MetalVmSample vm_burst{3200 * MiB, 2800 * MiB, 6000 * MiB, sw1, true,
                                     kMetalVmPressureWarn, so1, fp0, true};
        const StepOut s0 = step_poll(10000, vm_burst);
        CHECK(!s0.swap_rb && s0.swap_grow && s0.severe_thrash && !s0.fp_grow);
        CHECK(metal_evaluate_mind_calc(make_mind_in(vm_burst, s0.swap_grow, s0.severe_thrash, s0.fp_grow)).action ==
              MetalMindAction::None);

        // t=15s: Turn 1 (+35 MiB KV growth, 0 new swap) -> swap arms calm_samples=1 despite proc_fp rising!
        const MetalVmSample vm_t1{3200 * MiB, 2800 * MiB, 6000 * MiB, sw1, true,
                                  kMetalVmPressureWarn, so1, fp0 + 35 * MiB, true};
        const StepOut s1 = step_poll(15000, vm_t1);
        CHECK(!s1.swap_rb && swap_st.calm_samples == 1 && !s1.fp_grow);

        // t=21s (+6s >= 5s): Turn 2 (+70 MiB total KV growth, 0 new swap) -> swap MUST rebaseline independently!
        const MetalVmSample vm_t2{3200 * MiB, 2800 * MiB, 6000 * MiB, sw1, true,
                                  kMetalVmPressureWarn, so1, fp0 + 70 * MiB, true};
        const StepOut s2 = step_poll(21000, vm_t2);
        CHECK(s2.swap_rb && !s2.swap_grow && !s2.severe_thrash);
        CHECK(swap_st.swap_low_bytes == sw1 && swap_st.swapout_window_base_bytes == so1 && swap_st.calm_samples == 0);
        CHECK(!s2.fp_rb && fp_st.proc_fp_low_bytes == fp0);

        // t=27s: Turn 3 (+105 MiB total KV growth, 0 new swap) -> swap stays calm.
        const MetalVmSample vm_t3{3200 * MiB, 2800 * MiB, 6000 * MiB, sw1, true,
                                  kMetalVmPressureWarn, so1, fp0 + 105 * MiB, true};
        const StepOut s3 = step_poll(27000, vm_t3);
        CHECK(!s3.swap_grow && !s3.severe_thrash && !s3.fp_grow);

        // t=33s: Turn 4 (+140 MiB total KV growth > 128 MiB -> fp_grow=true, 0 new swap) ->
        // swap_growing is STILL false so ZERO delayed shrink-cap!
        const MetalVmSample vm_t4{3200 * MiB, 2800 * MiB, 6000 * MiB, sw1, true,
                                  kMetalVmPressureWarn, so1, fp0 + 140 * MiB, true};
        const StepOut s4 = step_poll(33000, vm_t4);
        CHECK(s4.fp_grow && !s4.swap_grow && !s4.severe_thrash);
        const MetalMindResult r_t4 =
            metal_evaluate_mind_calc(make_mind_in(vm_t4, s4.swap_grow, s4.severe_thrash, s4.fp_grow));
        CHECK(r_t4.action == MetalMindAction::None);
    }

    // Failure Scenario B (decoupled proc_fp rebaseline):
    //   +150 MiB normal KV growth (6700 -> 6850 MiB), followed by background external swap rising every 3s
    //   while proc_fp stays flat at 6850 MiB. proc_fp MUST rebaseline independently after 5s so a subsequent
    //   external swap burst does NOT bypass the guard or trigger shrink-cap!
    {
        const uint64_t sw0 = 5063 * MiB;
        const uint64_t so0 = 100 * MiB;
        const uint64_t fp0 = 6700 * MiB;
        const uint64_t fp_plateau = fp0 + 150 * MiB;  // +150 MiB > 128 MiB creep threshold

        MetalCalmSwapRebaselineState swap_st{sw0, so0, 0, UINT64_MAX};
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};
        uint64_t prev_sw = sw0;
        uint64_t prev_so = so0;
        uint64_t prev_fp = fp0;

        auto poll = [&](uint64_t now_ms, const MetalVmSample& vm) {
            const uint64_t snap_sw = prev_sw;
            const uint64_t snap_so = prev_so;
            const uint64_t snap_fp = prev_fp;
            const bool swap_rb = metal_step_calm_swap_rebaseline_calc(swap_st, vm, snap_sw, snap_so, now_ms, kSpacingMs);
            const bool fp_rb = metal_step_calm_proc_fp_rebaseline_calc(fp_st, vm, now_ms, kSpacingMs);
            const bool swap_grow = metal_swap_is_growing_calc(vm, snap_sw, swap_st.swap_low_bytes, snap_so);
            const bool fp_grow = metal_proc_fp_is_growing_calc(vm, snap_fp, fp_st.proc_fp_low_bytes);
            if (vm.valid) {
                prev_sw = vm.swap_used_bytes;
                swap_st.swap_low_bytes = std::min(swap_st.swap_low_bytes, vm.swap_used_bytes);
                prev_so = vm.swapout_bytes;
                if (vm.proc_phys_footprint_valid) {
                    prev_fp = vm.proc_phys_footprint_bytes;
                    fp_st.proc_fp_low_bytes = std::min(fp_st.proc_fp_low_bytes, vm.proc_phys_footprint_bytes);
                }
            }
            return std::pair<std::pair<bool, bool>, std::pair<bool, bool>>{{swap_rb, fp_rb}, {swap_grow, fp_grow}};
        };

        // t=100s: normal KV growth raises proc_fp 6700 -> 6850 MiB -> anchors fp window at 6850 MiB.
        const MetalVmSample vm0{3200 * MiB, 2800 * MiB, 6000 * MiB, sw0, true,
                                kMetalVmPressureWarn, so0, fp_plateau, true};
        const auto [rb0, gr0] = poll(100000, vm0);
        CHECK(!rb0.first && !rb0.second && gr0.second);
        CHECK(fp_st.calm_samples == 1 && fp_st.calm_anchor_bytes == fp_plateau && fp_st.proc_fp_low_bytes == fp0);

        // t=103s (+3s): external swap rises (+32 MiB) while proc_fp stays flat -> swap is NOT calm,
        //               yet proc_fp keeps its calm anchor!
        const MetalVmSample vm1{3200 * MiB, 2800 * MiB, 6000 * MiB, sw0 + 32 * MiB, true,
                                kMetalVmPressureWarn, so0 + 32 * MiB, fp_plateau, true};
        const auto [rb1, gr1] = poll(103000, vm1);
        CHECK(!rb1.first && !rb1.second && swap_st.calm_samples == 0);
        CHECK(fp_st.calm_samples == 1 && fp_st.calm_anchor_bytes == fp_plateau && fp_st.proc_fp_low_bytes == fp0);

        // t=106s (+6s >= 5s since anchor): external swap rises AGAIN (+45 MiB) while proc_fp stays flat ->
        //                                  proc_fp MUST rebaseline independently to 6850 MiB!
        const MetalVmSample vm2{3200 * MiB, 2800 * MiB, 6000 * MiB, sw0 + 77 * MiB, true,
                                kMetalVmPressureWarn, so0 + 77 * MiB, fp_plateau, true};
        const auto [rb2, gr2] = poll(106000, vm2);
        CHECK(!rb2.first && rb2.second && !gr2.second);
        CHECK(swap_st.calm_samples == 0 && fp_st.proc_fp_low_bytes == fp_plateau && fp_st.calm_samples == 0);

        // t=109s: big external OS swap burst (+495 MiB) while proc_fp stays flat at 6850 MiB ->
        //         guard holds (fp_grow == false) and ZERO shrink-cap!
        const MetalVmSample vm3{3200 * MiB, 2800 * MiB, 6000 * MiB, 5558 * MiB, true,
                                kMetalVmPressureWarn, so0 + 572 * MiB, fp_plateau, true};
        const auto [rb3, gr3] = poll(109000, vm3);
        CHECK(!rb3.first && !rb3.second && gr3.first && !gr3.second);
        const MetalMindResult r_burst = metal_evaluate_mind_calc(make_mind_in(vm3, gr3.first, true, gr3.second));
        CHECK(r_burst.action == MetalMindAction::None);
        CHECK(std::strcmp(r_burst.reason, "vm-pressure") == 0);
    }

    // 1s-poll jitter tolerance (window anchor + 4 MiB) vs active slow creep:
    //   (i) Dip-and-rebound jitter (6850 -> 6849.97 -> 6850.00 -> 6850.50 MiB every 1s over 5s,
    //       staying within anchor + 4 MiB) cleanly rebaselines proc_fp_low_bytes.
    {
        constexpr uint64_t KiB = uint64_t(1) << 10;
        const uint64_t fp0 = 6700 * MiB;
        const uint64_t p0 = 6850 * MiB;
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};

        const uint64_t samples[] = {
            p0,                  // t=100s: anchor at 6850 MiB
            p0 - 32 * KiB,       // t=101s: 6849.97 MiB (-32 KiB dip)
            p0,                  // t=102s: 6850.00 MiB (rebound; would break strict cur <= prev!)
            p0 + 512 * KiB,      // t=103s: 6850.50 MiB (within anchor + 4 MiB)
            p0 + 512 * KiB,      // t=104s: +4s < 5s spacing
            p0 + 512 * KiB,      // t=105s: +5s >= 5s -> rebaselines!
        };
        for (size_t i = 0; i < 6; ++i) {
            const MetalVmSample vm{3200 * MiB, 2800 * MiB, 6000 * MiB, 5063 * MiB, true,
                                   kMetalVmPressureWarn, 100 * MiB, samples[i], true};
            const bool rb = metal_step_calm_proc_fp_rebaseline_calc(fp_st, vm, 100000 + uint64_t(i) * 1000, kSpacingMs);
            CHECK(rb == (i == 5));
            const uint64_t expect_anchor = (i == 0) ? p0 : (p0 - 32 * KiB);
            if (i < 5) CHECK(fp_st.calm_samples == 1 && fp_st.calm_anchor_bytes == expect_anchor && fp_st.proc_fp_low_bytes == fp0);
        }
        CHECK(fp_st.proc_fp_low_bytes == p0 + 512 * KiB && fp_st.calm_samples == 0 &&
              fp_st.calm_anchor_bytes == UINT64_MAX);

        // Exact +4 MiB jitter boundary passes; +4 MiB + 1 resets window.
        MetalCalmProcFpRebaselineState bnd_ok{fp0, UINT64_MAX, 0, UINT64_MAX};
        MetalVmSample vm_a{3200 * MiB, 2800 * MiB, 6000 * MiB, 5063 * MiB, true, kMetalVmPressureWarn, 100 * MiB, p0, true};
        CHECK(!metal_step_calm_proc_fp_rebaseline_calc(bnd_ok, vm_a, 200000, kSpacingMs));
        vm_a.proc_phys_footprint_bytes = p0 + kMetalProcFpCalmJitterBytes;
        CHECK(metal_step_calm_proc_fp_rebaseline_calc(bnd_ok, vm_a, 205000, kSpacingMs));
        CHECK(bnd_ok.proc_fp_low_bytes == p0 + kMetalProcFpCalmJitterBytes);

        MetalCalmProcFpRebaselineState bnd_hi{fp0, UINT64_MAX, 0, UINT64_MAX};
        vm_a.proc_phys_footprint_bytes = p0;
        CHECK(!metal_step_calm_proc_fp_rebaseline_calc(bnd_hi, vm_a, 200000, kSpacingMs));
        vm_a.proc_phys_footprint_bytes = p0 + kMetalProcFpCalmJitterBytes + 1;
        CHECK(!metal_step_calm_proc_fp_rebaseline_calc(bnd_hi, vm_a, 205000, kSpacingMs));
        CHECK(bnd_hi.calm_samples == 0 && bnd_hi.calm_anchor_bytes == UINT64_MAX && bnd_hi.proc_fp_low_bytes == fp0);
    }

    //   (ii) Active slow creep (+1 MiB/s every 1s over 130s -> +5 MiB > 4 MiB every 5s):
    //        resets calm window before 5s rebaseline can complete, pins proc_fp_low_bytes at fp0,
    //        and trips crept == true once cumulative rise exceeds 128 MiB!
    {
        const uint64_t fp0 = 6700 * MiB;
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};
        uint64_t prev_fp = fp0;
        for (int sec = 1; sec <= 130; ++sec) {
            const uint64_t cur_fp = fp0 + uint64_t(sec) * MiB;
            const MetalVmSample vm{3200 * MiB, 2800 * MiB, 6000 * MiB, 5063 * MiB, true,
                                   kMetalVmPressureWarn, 100 * MiB, cur_fp, true};
            const bool rb = metal_step_calm_proc_fp_rebaseline_calc(fp_st, vm, 300000 + uint64_t(sec) * 1000, kSpacingMs);
            const bool fg = metal_proc_fp_is_growing_calc(vm, prev_fp, fp_st.proc_fp_low_bytes);
            CHECK(!rb && fp_st.proc_fp_low_bytes == fp0);
            CHECK(fg == (sec >= 129));
            prev_fp = cur_fp;
        }
    }

    //   (iii) Active +40 MiB/poll creep every 6s across 4 polls (+160 MiB):
    //         exceeds anchor + 4 MiB, never rebaselines, triggers crept == true and shrink-cap at step 4!
    {
        const uint64_t fp0 = 6700 * MiB;
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};
        uint64_t prev_fp = fp0;
        bool saw_creep_at_step4 = false;
        MetalVmSample last_vm{};
        for (int step = 1; step <= 4; ++step) {
            const uint64_t cur_fp = fp0 + uint64_t(step) * (40 * MiB);
            last_vm = {3200 * MiB, 2800 * MiB, 6000 * MiB, 5063 * MiB, true,
                       kMetalVmPressureWarn, 100 * MiB, cur_fp, true};
            const bool rb = metal_step_calm_proc_fp_rebaseline_calc(fp_st, last_vm, 400000 + uint64_t(step) * 6000, kSpacingMs);
            const bool fg = metal_proc_fp_is_growing_calc(last_vm, prev_fp, fp_st.proc_fp_low_bytes);
            CHECK(!rb && fp_st.proc_fp_low_bytes == fp0);
            CHECK(fg == (step == 4));
            if (step == 4) saw_creep_at_step4 = fg;
            prev_fp = cur_fp;
        }
        CHECK(saw_creep_at_step4);
        last_vm.swap_used_bytes = 5558 * MiB;
        const MetalMindResult r_creep = metal_evaluate_mind_calc(make_mind_in(last_vm, true, true, saw_creep_at_step4));
        CHECK(r_creep.action == MetalMindAction::Shrink);
        CHECK(std::strcmp(r_creep.reason, "shrink-cap") == 0);
    }

    //   (iv) Spike-drop-climb regression (low=6700, t=0: 7100, t=1s: 6750, t=2s..5s: 6800/6850/6900/6950 MiB):
    //        dropping below the spike lowers calm_anchor to 6750 (and resets calm_last_ms since drop > 4 MiB),
    //        climbing to 6800 (> 6754) resets the window, proc_fp_low_bytes stays 6700 (never rebaselines to 6950),
    //        and metal_proc_fp_is_growing_calc() returns true (crept)!
    {
        const uint64_t fp0 = 6700 * MiB;
        MetalCalmProcFpRebaselineState fp_st{fp0, UINT64_MAX, 0, UINT64_MAX};
        const uint64_t trace[] = {
            7100 * MiB,  // t=0s: temporary spike anchors at 7100
            6750 * MiB,  // t=1s: sharp drop lowers anchor to 6750 and restarts calm timer
            6800 * MiB,  // t=2s: climb > 6750 + 4 MiB resets window
            6850 * MiB,  // t=3s: re-anchors at 6850
            6900 * MiB,  // t=4s: climb > 6850 + 4 MiB resets window
            6950 * MiB,  // t=5s: re-anchors at 6950, never rebaselines!
        };
        uint64_t prev_fp = fp0;
        MetalVmSample last_vm{};
        for (size_t sec = 0; sec < 6; ++sec) {
            last_vm = {3200 * MiB, 2800 * MiB, 6000 * MiB, 5063 * MiB, true,
                       kMetalVmPressureWarn, 100 * MiB, trace[sec], true};
            const bool rb = metal_step_calm_proc_fp_rebaseline_calc(
                fp_st, last_vm, 500000 + uint64_t(sec) * 1000, kSpacingMs);
            CHECK(!rb && fp_st.proc_fp_low_bytes == fp0);
            if (sec == 1) {
                CHECK(fp_st.calm_anchor_bytes == 6750 * MiB && fp_st.calm_samples == 1 &&
                      fp_st.calm_last_ms == 501000);
            } else if (sec == 2) {
                CHECK(fp_st.calm_samples == 0 && fp_st.calm_anchor_bytes == UINT64_MAX);
            }
            if (sec < 5) prev_fp = trace[sec];
        }
        // At t=5s (prev=6900, cur=6950, low=6700): single delta +50 MiB <= 64 MiB, cumulative +250 MiB > 128 MiB -> crept!
        CHECK(fp_st.proc_fp_low_bytes == fp0);
        CHECK(metal_proc_fp_is_growing_calc(last_vm, prev_fp, fp_st.proc_fp_low_bytes));
    }
}

void test_aimd_envelope_all_ram_tiers() {
    struct TierCase {
        uint64_t ram_gib;
        uint64_t wrec_mib; // 0 = 74% fallback
        size_t expect_calm_lo_mib;
        size_t expect_calm_hi_mib;
        size_t expect_start_lo_mib;
        size_t expect_start_hi_mib;
        size_t expect_ai_step_mib;
        size_t expect_host_res_mib;
    };
    const TierCase tiers[] = {
        {8,  5458,  4680,  4700,  3140,  3165, 384, 1536}, // 8G (W_rec ~5.33G -> calm ~4.58G, start ~3.08G)
        {16, 0,    10752, 10752,  8622,  8623, 384, 1536}, // 16G (calm == 10.50G, start == 8.42G / 8622 MiB)
        {18, 0,    12480, 12500, 10085, 10105, 384, 2304}, // 18G (calm ~12.20G, start ~9.86G)
        {24, 0,    16645, 16660, 14085, 14100, 512, 3072}, // 24G (calm ~16.26G, start ~13.76G)
        {32, 24576, 22528, 22528, 19968, 19968, 512, 4096}, // 32G (calm == 22.0G, start == 19.5G)
        {36, 27648, 25600, 25600, 23040, 23040, 512, 4096}, // 36G (calm == 25.0G, start == 22.5G)
        {48, 36864, 34816, 34816, 32256, 32256, 512, 4096}, // 48G (calm == 34.0G, start == 31.5G)
        {64, 49152, 47104, 47104, 44544, 44544, 512, 4096}, // 64G (calm == 46.0G, start == 43.5G)
    };

    size_t prev_calm = 0;
    size_t prev_start = 0;
    size_t prev_floor = 0;
    for (const TierCase& tc : tiers) {
        const uint64_t ram = tc.ram_gib * GiB;
        const uint64_t wrec = tc.wrec_mib * MiB;
        const MetalAimdEnvelope env = metal_aimd_envelope_calc(ram, wrec);
        const uint64_t eff_wrec = wrec > 0 ? wrec : metal_pct_u64(ram, 74);
        const uint64_t m_gpu = std::clamp<uint64_t>(ram / 16, 768 * MiB, 2048 * MiB);

        CHECK(env.calm_cap_bytes <= eff_wrec - m_gpu);
        CHECK(env.safe_floor_bytes > 0);
        CHECK(env.safe_floor_bytes <= env.start_cap_bytes);
        CHECK(env.start_cap_bytes <= env.calm_cap_bytes);
        CHECK((env.calm_cap_bytes >> 20) >= tc.expect_calm_lo_mib &&
              (env.calm_cap_bytes >> 20) <= tc.expect_calm_hi_mib);
        CHECK((env.start_cap_bytes >> 20) >= tc.expect_start_lo_mib &&
              (env.start_cap_bytes >> 20) <= tc.expect_start_hi_mib);
        CHECK(env.ai_step_bytes == tc.expect_ai_step_mib * MiB);
        CHECK(env.host_reserve_bytes == tc.expect_host_res_mib * MiB);

        // Strict monotonicity across all 8 tiers (no discontinuous cliff at 24G -> 32G!).
        CHECK(env.calm_cap_bytes > prev_calm);
        CHECK(env.start_cap_bytes > prev_start);
        CHECK(env.safe_floor_bytes > prev_floor);
        prev_calm = env.calm_cap_bytes;
        prev_start = env.start_cap_bytes;
        prev_floor = env.safe_floor_bytes;
    }

    // Zero-RAM fallback stays unbounded; oversized rec_wset (> total_ram) falls back safely to 74%.
    const MetalAimdEnvelope zero_env = metal_aimd_envelope_calc(0, 0);
    CHECK(zero_env.calm_cap_bytes == SIZE_MAX && zero_env.start_cap_bytes == SIZE_MAX);
    const MetalAimdEnvelope ov_env = metal_aimd_envelope_calc(16 * GiB, 48 * GiB);
    const MetalAimdEnvelope fb_env = metal_aimd_envelope_calc(16 * GiB, 0);
    CHECK(ov_env.calm_cap_bytes == fb_env.calm_cap_bytes && ov_env.start_cap_bytes == fb_env.start_cap_bytes);
}

void test_aimd_initial_cap_clamping() {
    // 1. 16 GiB host: clean vs high-baseline OS desktop.
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
    CHECK((env16.start_cap_bytes >> 20) == 8622);
    // Clean host (ample boot_avail = 11 GiB, boot_fp = 2.5 GiB): stays at start_cap (8622 MiB).
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2560) * MiB, 11 * GiB) == env16.start_cap_bytes);
    // High-baseline OS desktop (boot_fp = 3072 MiB, boot_avail = 5632 MiB, reserve = 1536 MiB):
    // clamps cleanly to 3072 + (5632 - 1536) = 7168 MiB (< start_cap 8622 MiB, > safe_floor 5242 MiB).
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(3072) * MiB, 5632 * MiB) == size_t(7168) * MiB);
    // Extreme pressure (boot_avail < host_reserve, boot_fp < safe_floor): never drops below safe_floor.
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 512 * MiB) == env16.safe_floor_bytes);
    // Missing host avail (std::nullopt): preserves start_cap.
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2560) * MiB, std::nullopt) == env16.start_cap_bytes);

    // 2. 24 GiB host with 3.7 GiB external bystander process: clamps safely below start_cap (~13.76 GiB).
    const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(24 * GiB, 0);
    const size_t init24_bystander =
        metal_aimd_initial_cap_calc(env24, size_t(3072) * MiB, 11500 * MiB); // headroom 8428 -> bound 11500 MiB
    CHECK(init24_bystander == size_t(11500) * MiB);
    CHECK(init24_bystander < env24.start_cap_bytes && init24_bystander >= env24.safe_floor_bytes);

    // 3. Boot-time compressor-aware ceiling (boot_wc_bound = 78% of R - boot_os_wired_plus_comp):
    //    - Clean macOS 26 host (os_wc = 3500 MiB -> 78%(16G) - 3500 = 9279 MiB > start_cap 8622 MiB): unchanged.
    //    - High-compressor macOS 27 host (os_wc = 6800 MiB -> 12779 - 6800 = 5979 MiB): clamps below start_cap!
    //    - Extreme os_wc = 9000 MiB (12779 - 9000 = 3779 MiB < safe_floor 5242 MiB): clamped at safe_floor!
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 10 * GiB, 16 * GiB, 3500 * MiB) ==
          env16.start_cap_bytes);
    const size_t expected_wc_bound = size_t(metal_pct_u64(16 * GiB, 78) - 6800 * MiB);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(1000) * MiB, 10 * GiB, 16 * GiB, 6800 * MiB) ==
          expected_wc_bound);
    CHECK(expected_wc_bound < env16.start_cap_bytes && expected_wc_bound > env16.safe_floor_bytes);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(1000) * MiB, 10 * GiB, 16 * GiB, 9000 * MiB) ==
          env16.safe_floor_bytes);

    // 4. High-swap (>= 4 GiB) initial cap guard on <= 18 GiB hosts:
    //    - Clean / moderate swap (< 4 GiB) stays at full start_cap (8622 MiB).
    //    - High historical swap (>= 4 GiB, e.g. 4 GiB or 7.1 GiB) clamps to untrimmed 48% + 256 MiB (8120 MiB).
    //    - 24 GiB+ hosts remain completely untouched even with >= 4 GiB swap.
    const size_t expected_16g_high_swap_cap =
        metal_sat_add_sz(metal_small_ram_cap_for_calc(16 * GiB, 0, false, kMetalVmPressureNormal),
                         kMetalAimdFlatPrefillExtraBytes);
    CHECK((expected_16g_high_swap_cap >> 20) == 8120);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 10 * GiB, 16 * GiB, 3500 * MiB, 3 * GiB) ==
          env16.start_cap_bytes);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 10 * GiB, 16 * GiB, 3500 * MiB,
                                      (uint64_t(4096) << 20) - 1) == env16.start_cap_bytes);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 10 * GiB, 16 * GiB, 3500 * MiB, 4 * GiB) ==
          expected_16g_high_swap_cap);
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(2000) * MiB, 10 * GiB, 16 * GiB, 3500 * MiB, 7200 * MiB) ==
          expected_16g_high_swap_cap);
    // Still respects tighter boot_wc_bound when os_wc is already lower than 8120 MiB.
    CHECK(metal_aimd_initial_cap_calc(env16, size_t(1000) * MiB, 10 * GiB, 16 * GiB, 6800 * MiB, 7200 * MiB) ==
          expected_wc_bound);
    // 24 GiB host (> 18 GiB tier max) is untouched by the <= 18 GiB high-swap guard.
    CHECK(metal_aimd_initial_cap_calc(env24, size_t(3072) * MiB, 18 * GiB, 24 * GiB, 3500 * MiB, 8 * GiB) ==
          env24.start_cap_bytes);
}

void test_aimd_four_signal_pressure_classifier() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB; // ~11.84 GiB
    constexpr size_t reserve_16g = size_t(1536) * MiB;
    const uint64_t base_so = 100 * MiB;
    const uint64_t base_sw = 2 * GiB;
    const uint64_t base_comp = 1000 * MiB;
    const uint64_t base_decomp = 500 * MiB;
    const uint64_t base_pool = 2000 * MiB;

    auto make_vm = [&](uint64_t wired, uint64_t comp_pool, uint64_t swap_used, uint32_t pressure,
                       uint64_t swapout, uint64_t comp_ops, uint64_t decomp_ops, bool valid = true) {
        MetalVmSample vm{};
        vm.wired_bytes = wired;
        vm.compressor_bytes = comp_pool;
        vm.reclaimable_bytes = 5000 * MiB;
        vm.swap_used_bytes = swap_used;
        vm.valid = valid;
        vm.pressure_level = pressure;
        vm.swapout_bytes = swapout;
        vm.compressions_bytes = comp_ops;
        vm.decompressions_bytes = decomp_ops;
        return vm;
    };

    const char* sub = nullptr;

    // 1. Static 8 GiB historical swap with dso == 0 && dsw_u == 0 -> Calm (decoupled from static swap_used level).
    for (uint32_t p : {kMetalVmPressureNormal, kMetalVmPressureWarn}) {
        const MetalVmSample vm = make_vm(7000 * MiB, base_pool, 8 * GiB, p, base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, 8 * GiB, 8 * GiB, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Calm);
        CHECK(sub && std::strcmp(sub, "calm") == 0);
    }

    // 2. Active swapout + net swap_used growth under NORMAL (1) -> Severe ("swap-step", never waits for CRITICAL!).
    {
        const MetalVmSample vm = make_vm(7000 * MiB, base_pool, base_sw + 120 * MiB, kMetalVmPressureNormal,
                                         base_so + 200 * MiB, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Severe);
        CHECK(sub && std::strcmp(sub, "swap-step") == 0);
    }

    // 3. One-way cold-page compression (deleted old S4: comp_ops=1387M, comp_net=+1359M, decomp=0, swapout=0):
    //    MUST NOT fire Severe! (Becomes Hold because comp_ops >= 256M without two-way churn or swap.)
    {
        const MetalVmSample vm = make_vm(7000 * MiB, base_pool + 1359 * MiB, base_sw, kMetalVmPressureWarn,
                                         base_so, base_comp + 1387 * MiB, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Hold);
    }

    // 4. Genuine two-way compressor churn (comp_ops >= 1536M && decomp_ops >= 1536M && !wakeup_rewire) -> Severe ("churn").
    {
        const MetalVmSample vm = make_vm(7000 * MiB, base_pool, base_sw, kMetalVmPressureWarn,
                                         base_so, base_comp + 1536 * MiB, base_decomp + 1536 * MiB);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Severe);
        CHECK(sub && std::strcmp(sub, "churn") == 0);
    }

    // 5. Steady-state swap thrash (dso > 192M, swap_used flat, decomp >= 512M, !wakeup_rewire) -> Severe ("swap-steady").
    {
        const MetalVmSample vm = make_vm(7000 * MiB, base_pool, base_sw, kMetalVmPressureNormal,
                                         base_so + 220 * MiB, base_comp + 300 * MiB, base_decomp + 600 * MiB);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Severe);
        CHECK(sub && std::strcmp(sub, "swap-steady") == 0);
    }

    // 6. pressure == WARN (2) + comp_ops == 0, swapout == 0, pinned == 65% -> Calm (steady-state WARN allowed!).
    {
        const MetalVmSample vm = make_vm(8649 * MiB, base_pool, 4 * GiB, kMetalVmPressureWarn,
                                         base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, 4 * GiB, 4 * GiB, 5000,
                  size_t(7500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Calm);
    }

    // 7. Hold: pinned in [70, 75)% under WARN, unknown pressure (0), !vm.valid, or comp_ops in [256, 768) MiB.
    {
        const MetalVmSample vm_71 = make_vm(9633 * MiB, base_pool, base_sw, kMetalVmPressureWarn, base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_71, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(8000) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Hold);
        const MetalVmSample vm_p0 = make_vm(7000 * MiB, base_pool, base_sw, 0u, base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_p0, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Hold);
        const MetalVmSample vm_inv = make_vm(7000 * MiB, base_pool, base_sw, kMetalVmPressureNormal, base_so, base_comp, base_decomp, false);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_inv, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Hold);
        CHECK(sub && std::strcmp(sub, "vm-invalid") == 0);
        const MetalVmSample vm_c300 = make_vm(7000 * MiB, base_pool, base_sw, kMetalVmPressureNormal, base_so, base_comp + 300 * MiB, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_c300, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Hold);
    }

    // 8. Mild: dynamic (mild-swap, mild-churn) vs static (mild-warn-wc >= 75%, mild-wc80 >= 80%).
    {
        MetalAimdTelemetry tel{};
        const MetalVmSample vm_mswap = make_vm(7000 * MiB, base_pool, base_sw + 20 * MiB, kMetalVmPressureNormal,
                                               base_so + 30 * MiB, base_comp, base_decomp);
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_mswap, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, tel) == MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-swap") == 0 && tel.mild_dynamic);

        const MetalVmSample vm_mchurn = make_vm(7000 * MiB, base_pool, base_sw, kMetalVmPressureWarn,
                                                base_so, base_comp + 768 * MiB, base_decomp + 512 * MiB);
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_mchurn, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, tel) == MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-churn") == 0 && tel.mild_dynamic);

        // WARN + 75% wc (12288 MiB) -> mild-warn-wc (static: mild_dynamic == false).
        const MetalVmSample vm_warn75 = make_vm(10288 * MiB, base_pool, base_sw, kMetalVmPressureWarn,
                                                base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_warn75, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(8000) * MiB, 3000 * MiB, reserve_16g, tel) == MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-warn-wc") == 0 && !tel.mild_dynamic);

        // NORMAL + 80% wc (13108 MiB) -> mild-wc80 (static: mild_dynamic == false).
        const MetalVmSample vm_norm80 = make_vm(10108 * MiB, 3000 * MiB, base_sw, kMetalVmPressureNormal,
                                                base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_norm80, base_so, base_so, base_comp, base_decomp, 3000 * MiB,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(8000) * MiB, 3000 * MiB, reserve_16g, tel) == MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-wc80") == 0 && !tel.mild_dynamic);
    }

    // 9. Emergency: CRITICAL (4) or eff_wired > rec_wset (NEVER gated by unwired_idle); pending_wired_freed reconciles.
    {
        // Even with unwired_idle (wired 2000M < metal_alloc 6500M), CRITICAL fires Emergency ("crit")!
        const MetalVmSample vm_crit = make_vm(2000 * MiB, base_pool, base_sw, kMetalVmPressureCritical, base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_crit, base_so, base_so, base_comp, base_decomp, base_pool,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(6500) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Emergency);
        CHECK(sub && std::strcmp(sub, "crit") == 0);

        const MetalVmSample vm_over_wrec = make_vm(wrec_16g + 256 * MiB, 0, base_sw, kMetalVmPressureWarn, base_so, base_comp, base_decomp);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_over_wrec, base_so, base_so, base_comp, base_decomp, 0,
                  total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
                  size_t(8000) * MiB, 3000 * MiB, reserve_16g, &sub) == MetalAimdSignal::Emergency);
        CHECK(sub && std::strcmp(sub, "wrec") == 0);
        // After 512 MiB pending wired free: eff_wired <= rec_wset -> NOT Emergency!
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_over_wrec, base_so, base_so, base_comp, base_decomp, 0,
                  total_16g, wrec_16g, 512 * MiB, 5000, base_sw, base_sw, 5000,
                  size_t(8000) * MiB, 3000 * MiB, reserve_16g, &sub) != MetalAimdSignal::Emergency);
    }
}

void test_aimd_smooth_avail_no_cliff() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    // wired = 58% (9502 MiB > legacy 55% cliff!), comp = 10% (1638 MiB -> w+c = 68% > legacy 65% cliff!),
    // file_backed = 500 MiB, reclaimable = 4500 MiB, non_pinned = 16384 - 11140 = 5244 MiB.
    const MetalVmSample vm{9502 * MiB, 1638 * MiB, 4500 * MiB, 4000 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalPendingFreeSnapshot no_pending{};

    // Legacy drops off a 4 GiB cliff to 500 MiB.
    const auto legacy = metal_small_ram_avail_from_vm_calc(
        500 * MiB, total_16g, vm.wired_bytes, vm.reclaimable_bytes,
        vm.compressor_bytes, vm.swap_used_bytes, vm.pressure_level);
    CHECK(legacy.has_value() && *legacy == 500 * MiB);

    // AIMD Calm & Hold stay smooth (4500 MiB); Mild smoothly half-discounts to 500 + (4500 - 500)/2 = 2500 MiB!
    const auto aimd_calm = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, vm, no_pending, MetalAimdSignal::Calm);
    const auto aimd_hold = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, vm, no_pending, MetalAimdSignal::Hold);
    const auto aimd_mild = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, vm, no_pending, MetalAimdSignal::Mild);
    CHECK(aimd_calm.has_value() && *aimd_calm == 4500 * MiB);
    CHECK(aimd_hold.has_value() && *aimd_hold == 4500 * MiB);
    CHECK(aimd_mild.has_value() && *aimd_mild == 2500 * MiB);

    // Severe, Emergency, !vm.valid, and eff_wired > rec_wset strictly fall back to file_backed (500 MiB).
    const auto aimd_sev = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, vm, no_pending, MetalAimdSignal::Severe);
    const auto aimd_emg = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, vm, no_pending, MetalAimdSignal::Emergency);
    CHECK(aimd_sev.has_value() && *aimd_sev == 500 * MiB);
    CHECK(aimd_emg.has_value() && *aimd_emg == 500 * MiB);

    MetalVmSample invalid_vm = vm;
    invalid_vm.valid = false;
    const auto aimd_inv = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, invalid_vm, no_pending, MetalAimdSignal::Calm);
    CHECK(aimd_inv.has_value() && *aimd_inv == 500 * MiB);

    MetalVmSample over_wrec_vm = vm;
    over_wrec_vm.wired_bytes = wrec_16g + 128 * MiB;
    const auto aimd_over = metal_aimd_avail_from_vm_calc(500 * MiB, total_16g, wrec_16g, over_wrec_vm, no_pending, MetalAimdSignal::Calm);
    CHECK(aimd_over.has_value() && *aimd_over == 500 * MiB);
}

void test_aimd_state_machine_and_dirty_desktop_lifecycle() {
    // 1. Additive increase: 2 spaced Calm samples -> +384 MiB on 16G, +512 MiB on 24G.
    {
        const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
        MetalAimdState st{};
        st.initialized = true;
        st.cap_bytes = env16.start_cap_bytes;
        st.ssthresh_bytes = env16.calm_cap_bytes;

        MetalAimdStepInput in{};
        in.env = env16;
        in.signal = MetalAimdSignal::Calm;
        in.eff_proc_fp = env16.start_cap_bytes - size_t(256) * MiB;
        in.avail_aimd_bytes = 5 * GiB;
        in.now_ms = 10000;
        in.sample_spacing_ms = 5000;

        // Sample 1 arms calm_streak=1 without changing cap.
        const MetalAimdStepResult r1 = metal_aimd_step_calc(st, in);
        CHECK(!r1.cap_changed && st.calm_streak == 1);
        // Too-early sample (+2s < 5s) does NOT advance calm_streak.
        in.now_ms = 12000;
        const MetalAimdStepResult r_early = metal_aimd_step_calc(st, in);
        CHECK(!r_early.cap_changed && st.calm_streak == 1);
        // Sample 2 (+5s >= 5s) fires AI: +384 MiB on 16G.
        in.now_ms = 15000;
        const MetalAimdStepResult r2 = metal_aimd_step_calc(st, in);
        CHECK(r2.cap_increased && st.cap_bytes == env16.start_cap_bytes + size_t(384) * MiB);
        CHECK(st.calm_streak == 0 && std::strcmp(r2.reason, "aimd-ai") == 0);

        // 24G AI step is +512 MiB; AI headroom requires host_reserve + step (no redundant +512 MiB).
        const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(24 * GiB, 0);
        MetalAimdState st24{true, env24.start_cap_bytes, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput in24 = in;
        in24.env = env24;
        in24.eff_proc_fp = env24.start_cap_bytes - size_t(256) * MiB;
        in24.avail_aimd_bytes = uint64_t(env24.host_reserve_bytes + size_t(512) * MiB); // exact host_reserve + step!
        in24.now_ms = 10000;
        CHECK(!metal_aimd_step_calc(st24, in24).cap_changed);
        in24.now_ms = 15000;
        const MetalAimdStepResult r24 = metal_aimd_step_calc(st24, in24);
        CHECK(r24.cap_increased && st24.cap_bytes == env24.start_cap_bytes + size_t(512) * MiB);
    }

    // 2. Static Mild (mild_dynamic == false, e.g. mild-warn-wc / mild-wc80) with avail >= reserve -> HOLD (0 cut!).
    {
        const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
        MetalAimdState st{true, size_t(9000) * MiB, env16.calm_cap_bytes, 1, 10000, 0, 0, UINT64_MAX};
        MetalAimdStepInput in{};
        in.env = env16;
        in.signal = MetalAimdSignal::Mild;
        in.eff_proc_fp = size_t(8600) * MiB;
        in.proc_fp_growing = true; // even when proc_fp_growing, static wc% alone with avail >= reserve MUST HOLD!
        in.mild_dynamic = false;
        in.avail_aimd_bytes = env16.host_reserve_bytes + 512 * MiB;
        in.now_ms = 20000;
        const MetalAimdStepResult r = metal_aimd_step_calc(st, in);
        CHECK(!r.cap_changed && st.cap_bytes == size_t(9000) * MiB && st.calm_streak == 0);
        CHECK(std::strcmp(r.reason, "aimd-mild-hold") == 0);
    }

    // 3. Self-caused dynamic Mild -> Soft MD + ssthresh latch + inter-MD 10s refractory + tuned backoff (15s->30s).
    {
        const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
        MetalAimdState st{true, size_t(9200) * MiB, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput in{};
        in.env = env16;
        in.signal = MetalAimdSignal::Mild;
        in.eff_proc_fp = size_t(8900) * MiB; // slack = 300M <= 512M -> anchors to st.cap_bytes (9200M)!
        in.proc_fp_growing = true;
        in.mild_dynamic = true;
        in.avail_aimd_bytes = 3 * GiB;
        in.now_ms = 50000;

        const MetalAimdStepResult r1 = metal_aimd_step_calc(st, in);
        CHECK(r1.cap_decreased && r1.bypass_cooldown && !r1.allow_midgen_shrink);
        const size_t span1 = size_t(9200) * MiB - env16.safe_floor_bytes;
        const size_t expected_cap1 = size_t(9200) * MiB - std::max<size_t>(size_t(384) * MiB, span1 / 4);
        CHECK(st.cap_bytes == expected_cap1); // no ref_fp cushion amplification!
        CHECK(st.ssthresh_bytes == st.cap_bytes && st.md_streak == 1 && st.last_md_ms == 50000);
        CHECK(st.backoff_until_ms == 50000 + 15000);

        // Within 10s refractory (t=55s): suppressed cleanly without mutating cap, ssthresh, or md_streak!
        in.eff_proc_fp = st.cap_bytes;
        in.now_ms = 55000;
        const MetalAimdStepResult r_ref = metal_aimd_step_calc(st, in);
        CHECK(!r_ref.cap_changed && !r_ref.bypass_cooldown && st.cap_bytes == expected_cap1);
        CHECK(st.md_streak == 1 && std::strcmp(r_ref.reason, "aimd-md-refractory") == 0);

        // At t=60s (10s elapsed >= 10s refractory): 2nd MD fires with 30s backoff!
        in.now_ms = 60000;
        const MetalAimdStepResult r2 = metal_aimd_step_calc(st, in);
        CHECK(r2.cap_decreased && st.md_streak == 2 && st.last_md_ms == 60000 && st.backoff_until_ms == 60000 + 30000);
    }

    // 4. External 2.5 GiB hog (Severe, proc_fp_growing == false!):
    //    - 1st and 2nd external MDs preserve ssthresh = min(ssthresh, prev_cap) so recovery after hog exits is fast!
    //    - 3rd consecutive external MD (prev_md_streak >= 2) engages the circuit breaker and latches ssthresh = cap_bytes;
    //      reprobe waits backoff + 60s + 4 spaced Calm samples.
    {
        const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
        MetalAimdState st{true, size_t(9600) * MiB, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.eff_proc_fp = size_t(9200) * MiB; // slack 400M <= 512M -> anchor = 9600M
        sev.proc_fp_growing = false; // external hog!
        sev.heavy_severe = true;
        sev.avail_aimd_bytes = 400 * MiB; // < reserve/2 (768 MiB)
        sev.swapout_step_bytes = 280 * MiB;
        sev.now_ms = 100000;

        // 1st external hog hit: heavy Severe cut (35% of span), ssthresh preserved at prev_cap (9600M), 20s backoff!
        const MetalAimdStepResult rs = metal_aimd_step_calc(st, sev);
        CHECK(rs.cap_decreased && rs.bypass_cooldown && rs.allow_midgen_shrink);
        const size_t cap_after_1 = st.cap_bytes;
        CHECK(st.ssthresh_bytes == size_t(9600) * MiB); // external-hog preservation!
        CHECK(st.md_streak == 1 && !st.streak_self_caused);
        CHECK(st.backoff_until_ms == 120000 && st.last_md_ms == 100000);

        // Refractory check: heavy_severe uses 5s window -> blocked at +4s (104000), allowed at +5s (105000)!
        sev.eff_proc_fp = cap_after_1;
        sev.now_ms = 104000;
        CHECK(!metal_aimd_step_calc(st, sev).cap_changed);
        // Non-heavy Severe uses 10s refractory -> blocked at +6s (106000)!
        MetalAimdStepInput sev_mod = sev;
        sev_mod.heavy_severe = false;
        sev_mod.avail_aimd_bytes = 2000 * MiB;
        sev_mod.now_ms = 106000;
        CHECK(!metal_aimd_step_calc(st, sev_mod).cap_changed);

        // 2nd consecutive external MD at +5s (heavy_severe, prev_md_streak == 1): cuts cap_bytes further,
        // sets md_streak == 2 and 40s backoff, and STILL preserves pre-hog ssthresh (9600M)!
        sev.now_ms = 105000;
        const MetalAimdStepResult rs2 = metal_aimd_step_calc(st, sev);
        CHECK(rs2.cap_decreased && st.cap_bytes < cap_after_1);
        CHECK(st.md_streak == 2 && !st.streak_self_caused);
        CHECK(st.ssthresh_bytes == size_t(9600) * MiB);
        CHECK(st.backoff_until_ms == 145000); // 105000 + 40000
        const size_t cap_after_2 = st.cap_bytes;

        // Post-2nd-MD fast recovery on a copy: hog exits -> after 40s backoff (145000) + 2 spaced Calm samples,
        // immediately fires "aimd-ai" (+384 MiB, NO +60s reprobe penalty), resetting md_streak & streak_self_caused!
        {
            MetalAimdState st_fast = st;
            MetalAimdStepInput fast_calm{};
            fast_calm.env = env16;
            fast_calm.signal = MetalAimdSignal::Calm;
            fast_calm.eff_proc_fp = cap_after_2 - size_t(256) * MiB;
            fast_calm.avail_aimd_bytes = 6 * GiB;
            fast_calm.sample_spacing_ms = 5000;

            fast_calm.now_ms = 144000; // < 145000 backoff
            const MetalAimdStepResult r_bo = metal_aimd_step_calc(st_fast, fast_calm);
            CHECK(!r_bo.cap_changed && std::strcmp(r_bo.reason, "aimd-backoff") == 0);

            fast_calm.now_ms = 145000; // 1st Calm sample right at backoff expiry
            const MetalAimdStepResult r_c1 = metal_aimd_step_calc(st_fast, fast_calm);
            CHECK(!r_c1.cap_changed && st_fast.calm_streak == 1);

            fast_calm.now_ms = 150000; // 2nd spaced Calm sample -> immediate fast AI!
            const MetalAimdStepResult r_ai = metal_aimd_step_calc(st_fast, fast_calm);
            CHECK(r_ai.cap_increased && st_fast.cap_bytes == cap_after_2 + size_t(384) * MiB);
            CHECK(st_fast.md_streak == 0 && !st_fast.streak_self_caused);
            CHECK(std::strcmp(r_ai.reason, "aimd-ai") == 0);
        }

        // Emergency ALWAYS bypasses refractory even 1s after MD!
        MetalAimdState st_emg = st;
        MetalAimdStepInput emg = sev;
        emg.signal = MetalAimdSignal::Emergency;
        emg.eff_proc_fp = cap_after_2;
        emg.now_ms = 106000; // only 1s after last_md_ms=105000
        const MetalAimdStepResult remg = metal_aimd_step_calc(st_emg, emg);
        CHECK(remg.bypass_cooldown && remg.allow_midgen_shrink && st_emg.last_md_ms == 106000);

        // 3rd consecutive external Severe MD at +5s (prev_md_streak == 2): circuit breaker latches ssthresh = cap_bytes!
        sev.eff_proc_fp = cap_after_2;
        sev.now_ms = 110000;
        const MetalAimdStepResult rs3 = metal_aimd_step_calc(st, sev);
        CHECK(rs3.cap_decreased && st.cap_bytes < cap_after_2);
        CHECK(st.md_streak == 3 && !st.streak_self_caused);
        CHECK(st.ssthresh_bytes == st.cap_bytes);
        CHECK(st.backoff_until_ms == 150000); // 110000 + 40000
        const size_t latched = st.cap_bytes;

        // Hog exits! Re-probing above latched ssthresh waits backoff_until_ms + 60s = 210000 ms!
        MetalAimdStepInput calm{};
        calm.env = env16;
        calm.signal = MetalAimdSignal::Calm;
        calm.eff_proc_fp = latched - size_t(256) * MiB;
        calm.avail_aimd_bytes = 6 * GiB;
        calm.sample_spacing_ms = 5000;

        calm.now_ms = 205000; // < 210000 -> still in reprobe backoff
        CHECK(!metal_aimd_step_calc(st, calm).cap_changed);
        CHECK(st.calm_streak == 0);

        // At 210000 ms: needs 4 spaced Calm samples to reprobe +256 MiB!
        for (int s = 0; s < 3; ++s) {
            calm.now_ms = 210000 + uint64_t(s) * 5000;
            const MetalAimdStepResult rc = metal_aimd_step_calc(st, calm);
            CHECK(!rc.cap_changed && st.calm_streak == uint32_t(s + 1));
        }
        calm.now_ms = 225000; // 4th spaced Calm sample
        const MetalAimdStepResult rp = metal_aimd_step_calc(st, calm);
        CHECK(rp.cap_increased && st.cap_bytes == latched + size_t(256) * MiB);
        CHECK(st.ssthresh_bytes == st.cap_bytes && st.md_streak == 0 && !st.streak_self_caused);
        CHECK(std::strcmp(rp.reason, "aimd-reprobe") == 0);

        // Slack > 512 MiB anchors down to eff_proc_fp (so MD cuts from actual footprint when huge slack exists).
        MetalAimdState st_slack{true, size_t(10000) * MiB, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput sev_slack{};
        sev_slack.env = env16;
        sev_slack.signal = MetalAimdSignal::Severe;
        sev_slack.eff_proc_fp = size_t(7500) * MiB; // slack = 2500M > 512M -> anchor = 7500M
        sev_slack.heavy_severe = false;
        sev_slack.now_ms = 300000;
        const MetalAimdStepResult rsl = metal_aimd_step_calc(st_slack, sev_slack);
        const size_t expected_slack_cut =
            std::max<size_t>(size_t(512) * MiB, (size_t(7500) * MiB - env16.safe_floor_bytes) / 4);
        CHECK(rsl.cap_decreased && st_slack.cap_bytes == size_t(7500) * MiB - expected_slack_cut);
    }

    // 5. Multi-step closed-loop oscillation replay via metal_evaluate_aimd_mind_calc: zero grow/shrink ping-pong!
    {
        constexpr uint64_t total_16g = 16 * GiB;
        constexpr uint64_t wrec_16g = 12124 * MiB;
        const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(total_16g, wrec_16g);
        MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        const size_t non_cache = size_t(3000) * MiB;
        size_t held = env16.start_cap_bytes - non_cache - size_t(256) * MiB;

        auto make_mind = [&](uint64_t now_ms, const MetalVmSample& vm, uint64_t prev_so,
                             uint64_t prev_sw, uint64_t prev_co, uint64_t prev_do, uint64_t prev_cp,
                             bool fp_grow, bool shrink_cd) {
            MetalAimdMindInput in{};
            in.env = env16;
            in.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
            in.reserve_bytes = size_t(256) * MiB;
            in.total_ram_bytes = total_16g;
            in.rec_wset_bytes = wrec_16g;
            in.vm = vm;
            in.file_backed_avail_bytes = 2500 * MiB;
            in.prev_swapout_bytes = prev_so;
            in.swapout_window_base_bytes = prev_so;
            in.prev_swap_used_bytes = prev_sw;
            in.swap_used_window_base_bytes = prev_sw;
            in.swapout_win_start_ms = now_ms >= 5000 ? now_ms - 5000 : 0;
            in.prev_comp_ops_bytes = prev_co;
            in.prev_decomp_ops_bytes = prev_do;
            in.prev_comp_pool_bytes = prev_cp;
            in.held_cache_bytes = held;
            in.metal_allocated_bytes = non_cache + held;
            in.host_footprint_bytes = 0;
            in.allow_grow = true;
            in.mid_gen = false;
            in.proc_fp_growing = fp_grow;
            in.shrink_cooldown = shrink_cd;
            in.now_ms = now_ms;
            in.sample_spacing_ms = 5000;
            return in;
        };

        const MetalVmSample calm_vm{uint64_t(non_cache + held + 200 * MiB), 2000 * MiB, 5500 * MiB, 4 * GiB, true,
                                    kMetalVmPressureWarn, 100 * MiB, uint64_t(non_cache + held), true, 1000 * MiB, 500 * MiB};
        // Step 1 (t=10s): Calm confirm.
        const auto mind_s1 = metal_evaluate_aimd_mind_calc(
            st, make_mind(10000, calm_vm, 100 * MiB, 4 * GiB, 1000 * MiB, 500 * MiB, 2000 * MiB, false, false));
        CHECK(mind_s1.action == MetalMindAction::None);
        // Step 2 (t=15s): AI +384M -> grows while keeping 256 MiB cushion!
        const auto mind_s2 = metal_evaluate_aimd_mind_calc(
            st, make_mind(15000, calm_vm, 100 * MiB, 4 * GiB, 1000 * MiB, 500 * MiB, 2000 * MiB, false, false));
        CHECK(mind_s2.action == MetalMindAction::Grow);
        CHECK(mind_s2.target_bytes <= mind_s2.cap_target_bytes - kMetalRefillCushionBytes);
        held = mind_s2.target_bytes;

        // Step 3 (t=20s): Probe hits knee (self-caused dynamic Mild swap) while 45s shrink_cooldown == true:
        // bypass_cooldown MUST penetrate 45s cooldown and retreat immediately!
        MetalVmSample knee_vm = calm_vm;
        knee_vm.wired_bytes = uint64_t(non_cache + held + 200 * MiB);
        knee_vm.swapout_bytes = 140 * MiB; // +40 MiB > 24M
        knee_vm.swap_used_bytes = 4 * GiB + 30 * MiB; // +30 MiB > 16M -> mild-swap (dynamic!)
        knee_vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        const auto mind_s3 = metal_evaluate_aimd_mind_calc(
            st, make_mind(20000, knee_vm, 100 * MiB, 4 * GiB, 1000 * MiB, 500 * MiB, 2000 * MiB, true, /*shrink_cd=*/true));
        CHECK(mind_s3.action == MetalMindAction::Shrink && mind_s3.step.bypass_cooldown);
        CHECK(std::strcmp(mind_s3.telemetry.sub_reason, "mild-swap") == 0);
        held = mind_s3.target_bytes;

        // Steps 4..6 (t=35s..80s): Calm polls after self-knee latch MUST NOT ping-pong back into Grow
        // (ssthresh latched at cap_bytes, reprobe requires backoff 15s + 60s = 75s -> t=95s + 4 Calm samples!).
        MetalVmSample post_vm = calm_vm;
        post_vm.wired_bytes = uint64_t(non_cache + held + 200 * MiB);
        post_vm.swapout_bytes = 140 * MiB;
        post_vm.swap_used_bytes = 4 * GiB + 30 * MiB;
        post_vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        for (int k = 1; k <= 3; ++k) {
            const auto mind_sk = metal_evaluate_aimd_mind_calc(
                st, make_mind(20000 + uint64_t(k) * 20000, post_vm, 140 * MiB, 4 * GiB + 30 * MiB,
                              1000 * MiB, 500 * MiB, 2000 * MiB, false, false));
            CHECK(mind_sk.action == MetalMindAction::None);
        }
    }

    // 6. Type 1 recovery helpers: end_read() and vision_return decoupled from static swap.
    {
        MetalAimdEndReadReclaimInput er{};
        er.allow_refill = true;
        er.held_cache_bytes = size_t(4000) * MiB;
        er.target_cache_bytes = size_t(5200) * MiB;
        er.freed_prompt_bytes = size_t(1000) * MiB;
        er.peak_cache_bytes = size_t(5200) * MiB;
        er.all_cached = false;
        er.unclamp = true;
        er.vm_valid = true;

        // Calm & Hold both recover cleanly to target_cache_bytes (already capped at aimd_cap - 256M).
        er.signal = MetalAimdSignal::Calm;
        CHECK(metal_evaluate_aimd_end_read_reclaim_calc(er).should_grow);
        er.signal = MetalAimdSignal::Hold;
        CHECK(metal_evaluate_aimd_end_read_reclaim_calc(er).should_grow);

        // Mild allows net-negative reclaim (>= 512 MiB freed, returning >= max(25%, 256 MiB) = 256 MiB -> +744 MiB).
        er.signal = MetalAimdSignal::Mild;
        const auto rm = metal_evaluate_aimd_end_read_reclaim_calc(er);
        CHECK(rm.should_grow && rm.target_bytes == size_t(4744) * MiB);
        er.freed_prompt_bytes = size_t(400) * MiB; // < 512 MiB -> blocked on Mild
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(er).should_grow);

        // Severe & Emergency pause end_read refill.
        er.freed_prompt_bytes = size_t(1000) * MiB;
        er.signal = MetalAimdSignal::Severe;
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(er).should_grow);
        er.signal = MetalAimdSignal::Emergency;
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(er).should_grow);

        // Deferred vision grow triggers on Calm/Hold even with 0 freed_prompt and unclamp=false,
        // while still pausing on Mild (< 512 MiB freed), Severe, and Emergency.
        MetalAimdEndReadReclaimInput vd = er;
        vd.freed_prompt_bytes = 0;
        vd.peak_cache_bytes = vd.held_cache_bytes;
        vd.unclamp = false;
        vd.vision_grow_deferred = true;
        vd.signal = MetalAimdSignal::Calm;
        const auto rvdc = metal_evaluate_aimd_end_read_reclaim_calc(vd);
        CHECK(rvdc.should_grow && rvdc.target_bytes == size_t(5200) * MiB &&
              std::strcmp(rvdc.reason, "aimd-end-read-vision-reclaim") == 0);
        vd.signal = MetalAimdSignal::Hold;
        CHECK(metal_evaluate_aimd_end_read_reclaim_calc(vd).should_grow);
        vd.signal = MetalAimdSignal::Mild;
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(vd).should_grow);
        vd.signal = MetalAimdSignal::Severe;
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(vd).should_grow);
        vd.signal = MetalAimdSignal::Emergency;
        CHECK(!metal_evaluate_aimd_end_read_reclaim_calc(vd).should_grow);

        // Fix 3 (AIMD): transient Mild/Severe/Emergency pauses preserve vision_grow_deferred until next Calm/Hold;
        // clear only on all_cached, actual growth, or Calm/Hold no-headroom/completed-grow.
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Emergency, nullptr));
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Severe, nullptr));
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Mild, "aimd-mild-below-min-freed"));
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Mild, "aimd-no-headroom"));
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, true, MetalAimdSignal::Mild, "aimd-end-read-mild-reclaim"));
        CHECK(!metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Calm, "aimd-end-read-vision-reclaim"));  // e.g. resize threw
        CHECK(metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Calm, "aimd-no-headroom"));
        CHECK(metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, false, MetalAimdSignal::Hold, "aimd-no-headroom"));
        CHECK(metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, true, true, MetalAimdSignal::Mild, "aimd-end-read-mild-reclaim"));
        CHECK(metal_aimd_end_read_should_clear_vision_defer_calc(
            true, false, false, true, MetalAimdSignal::Calm, "aimd-end-read-vision-reclaim"));
        CHECK(metal_aimd_end_read_should_clear_vision_defer_calc(
            true, true, false, false, MetalAimdSignal::Emergency, nullptr));

        // Fix 1: deferred vision return preserves external delta & pre-vision VM credit across fallback restore
        // on BOTH AIMD and legacy balanced paths, and clears cleanly on a new shrink.
        {
            const size_t ext_vis = size_t(1024) * MiB;
            // Step 1: initial deferred vision return drops ext 1024 -> 0.
            const auto p_def = metal_deferred_vision_return_plan_calc(ext_vis, 0, true, true, false, 0);
            CHECK(!p_def.is_deferred_restore && p_def.is_vision_return_drop && p_def.defer_this_grow);
            CHECK(p_def.effective_ext_released == ext_vis && p_def.effective_old_ext == ext_vis);

            // Step 1b: idempotent repeat of defer-grow with ext 0 -> 0 preserves saved delta.
            const auto p_rep = metal_deferred_vision_return_plan_calc(0, 0, true, true, true, p_def.effective_ext_released);
            CHECK(!p_rep.is_deferred_restore && p_rep.defer_this_grow && p_rep.effective_ext_released == ext_vis);

            // Step 2: fallback synchronous vision-return (ext already 0 -> 0, defer_grow=false) keeps full credit & skip_cushion.
            const auto p_fb = metal_deferred_vision_return_plan_calc(0, 0, true, false, true, p_def.effective_ext_released);
            CHECK(p_fb.is_deferred_restore && p_fb.is_vision_return_drop && !p_fb.defer_this_grow);
            CHECK(p_fb.effective_ext_released == ext_vis && p_fb.effective_old_ext == ext_vis);
            CHECK(metal_aimd_vision_return_bytes_calc(
                      p_fb.effective_old_ext, 0, true, true, MetalAimdSignal::Calm,
                      true, 6000 * MiB, 6800 * MiB) == size_t(800) * MiB);
            CHECK(metal_elastic_vision_skip_cushion_calc(
                      p_fb.effective_old_ext, 0, true, true, true, kMetalVmPressureWarn, 2048 * MiB));
            CHECK(metal_elastic_vision_return_bytes_calc(
                      p_fb.effective_old_ext, 0, true, true, true, kMetalVmPressureWarn, 2048 * MiB,
                      true, 6000 * MiB, 6800 * MiB) == size_t(800) * MiB);

            // Step 3: new shrink while previously deferred clears deferred restore state.
            const auto p_sh = metal_deferred_vision_return_plan_calc(0, ext_vis, false, false, true, ext_vis);
            CHECK(!p_sh.is_deferred_restore && !p_sh.is_vision_return_drop && !p_sh.defer_this_grow);
            CHECK(p_sh.effective_ext_released == 0);
        }

        // Vision return lagging-wired credit works on Calm/Hold regardless of static swap, blocked on Mild/Severe/Emergency.
        CHECK(metal_aimd_vision_return_bytes_calc(size_t(1024) * MiB, 0, true, true, MetalAimdSignal::Calm,
                                                  true, 6000 * MiB, 6800 * MiB) == size_t(800) * MiB);
        CHECK(metal_aimd_vision_return_bytes_calc(size_t(1024) * MiB, 0, true, true, MetalAimdSignal::Hold,
                                                  true, 6000 * MiB, 7500 * MiB) == size_t(1024) * MiB);
        CHECK(metal_aimd_vision_return_bytes_calc(size_t(1024) * MiB, 0, true, true, MetalAimdSignal::Mild,
                                                  true, 6000 * MiB, 6800 * MiB) == 0);
        CHECK(metal_aimd_vision_return_bytes_calc(size_t(1024) * MiB, 0, true, true, MetalAimdSignal::Severe,
                                                  true, 6000 * MiB, 6800 * MiB) == 0);
    }
}

void test_aimd_pending_free_fp_and_two_layer_kv_admission() {
    // 1. Pending-free reconciliation against lagging ri_phys_footprint.
    const size_t metal_alloc = size_t(8000) * MiB;
    const size_t host_own = size_t(256) * MiB;
    const uint64_t lagging_fp = 10256 * MiB; // still includes 2000 MiB just-freed slabs
    const uint64_t pending_unreturned = 2000 * MiB;
    const size_t eff_fp = metal_aimd_eff_proc_fp_calc(metal_alloc, host_own, lagging_fp, true, pending_unreturned);
    CHECK(eff_fp == size_t(8256) * MiB);
    // Never drops below tracked (metal_alloc + host_own) even if pending_unreturned > lagging_fp - tracked.
    CHECK(metal_aimd_eff_proc_fp_calc(metal_alloc, host_own, lagging_fp, true, 5000 * MiB) == size_t(8256) * MiB);
    // Invalid proc_fp falls back cleanly to tracked.
    CHECK(metal_aimd_eff_proc_fp_calc(metal_alloc, host_own, lagging_fp, false, 0) == size_t(8256) * MiB);

    // used_non_cache invariant: always >= (metal_alloc - held) + host_own.
    CHECK(metal_aimd_used_non_cache_calc(size_t(8500) * MiB, size_t(5000) * MiB, metal_alloc, host_own) ==
          size_t(3500) * MiB);

    // 2. C=2 two-layer KV admission:
    //    While held > 0: enforces active soft aimd_.cap_bytes (so experts evict cleanly first).
    //    Once held == 0: relaxes soft cap up to calm_cap so soft aimd_.cap_bytes NEVER rejects KV growth!
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);
    const size_t soft_cap = size_t(7000) * MiB; // retreated well below calm_cap (10752 MiB)
    const size_t ext = size_t(512) * MiB;
    CHECK(metal_aimd_kv_admission_cap_calc(env16, soft_cap, ext, /*held=*/size_t(1024) * MiB) == soft_cap - ext);
    CHECK(metal_aimd_kv_admission_cap_calc(env16, soft_cap, ext, /*held=*/0) == env16.calm_cap_bytes - ext);
    // With ext == 0 and held == 0, an 8.5 GiB C=2 KV working set fits cleanly under calm_cap (10.5 GiB)
    // instead of failing KvFull against soft_cap (7.0 GiB)!
    const size_t kv_cap_held0 = metal_aimd_kv_admission_cap_calc(env16, soft_cap, 0, 0);
    CHECK(kv_cap_held0 == env16.calm_cap_bytes && kv_cap_held0 > size_t(8500) * MiB);
}

void test_aimd_tier_predicate_and_default_off_gate() {
    // 1. Strict tier-predicate isolation: <= 24 GiB true, 0 and > 24 GiB false.
    CHECK(!metal_is_small_ram_tier(0));
    CHECK(metal_is_small_ram_tier(8 * GiB));
    CHECK(metal_is_small_ram_tier(16 * GiB));
    CHECK(metal_is_small_ram_tier(18 * GiB));
    CHECK(metal_is_small_ram_tier(24 * GiB));
    CHECK(!metal_is_small_ram_tier(24 * GiB + 1));
    CHECK(!metal_is_small_ram_tier(32 * GiB));
    CHECK(!metal_is_small_ram_tier(36 * GiB));
    CHECK(!metal_is_small_ram_tier(48 * GiB));
    CHECK(!metal_is_small_ram_tier(64 * GiB));
    CHECK(!metal_is_small_ram_tier(128 * GiB));

    // 2. Tier-default & opt-in gate + atomic STRATA_METAL_AUTOTUNE=0 rollback gate.
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/-1));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/0));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/false, /*env=*/1)); // atomic rollback!
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/false, /*autotune=*/true, /*env=*/1));
    CHECK(metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/1));
    // 4-arg tier_default matrix: autotune=false overrides tier_default=true; explicit env wins over tier_default.
    CHECK(metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/-1, /*tier_default=*/true));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/-1, /*tier_default=*/false));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/0, /*tier_default=*/true));
    CHECK(metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/true, /*env=*/1, /*tier_default=*/false));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/false, /*env=*/-1, /*tier_default=*/true));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/true, /*autotune=*/false, /*env=*/1, /*tier_default=*/true));
    CHECK(!metal_aimd_uma_enabled_calc(/*balanced=*/false, /*autotune=*/true, /*env=*/-1, /*tier_default=*/true));

    // 3. 0-env byte-identical preservation spot-checks on legacy arithmetic.
    CHECK(metal_small_ram_cap_for_calc(16 * GiB, 0, false, kMetalVmPressureNormal) ==
          size_t(metal_pct_u64(16 * GiB, 48)));
    CHECK(metal_small_ram_cap_for_calc(32 * GiB, 0, false, kMetalVmPressureNormal) == SIZE_MAX);
}

void test_aimd_midgen_per_step_rate_vs_swapout_window() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(total_16g, wrec_16g);
    const size_t non_cache = size_t(3000) * MiB;
    const size_t held = env16.start_cap_bytes - non_cache - size_t(256) * MiB;

    // 1. 20 calm/mild 5s mid_gen polls across a 100s long prefill:
    //    each 5s step adds +80 MiB comp_ops and +80 MiB decomp_ops (cumulative +1600M / +1600M!).
    //    Advancing per-step snapshots on every valid 5s window prevents unbounded accumulation into a false Severe.
    {
        MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        uint64_t prev_so = 100 * MiB;
        const uint64_t win_so = prev_so;
        const uint64_t base_sw = 2 * GiB;
        uint64_t prev_co = 500 * MiB;
        uint64_t prev_do = 200 * MiB;
        uint64_t prev_cp = 2000 * MiB;

        MetalVmSample vm{};
        vm.wired_bytes = uint64_t(non_cache + held + 200 * MiB);
        vm.compressor_bytes = prev_cp;
        vm.reclaimable_bytes = 5000 * MiB;
        vm.swap_used_bytes = base_sw;
        vm.valid = true;
        vm.pressure_level = kMetalVmPressureWarn;
        vm.swapout_bytes = prev_so;
        vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        vm.proc_phys_footprint_valid = true;
        vm.compressions_bytes = prev_co;
        vm.decompressions_bytes = prev_do;

        for (int i = 1; i <= 20; ++i) {
            vm.compressions_bytes += 80 * MiB;
            vm.decompressions_bytes += 80 * MiB;
            MetalAimdMindInput in{};
            in.env = env16;
            in.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
            in.reserve_bytes = size_t(256) * MiB;
            in.total_ram_bytes = total_16g;
            in.rec_wset_bytes = wrec_16g;
            in.vm = vm;
            in.file_backed_avail_bytes = 2500 * MiB;
            in.prev_swapout_bytes = prev_so;
            in.swapout_window_base_bytes = win_so;
            in.prev_swap_used_bytes = base_sw;
            in.swap_used_window_base_bytes = base_sw;
            in.swapout_win_start_ms = 10000;
            in.prev_comp_ops_bytes = prev_co;
            in.prev_decomp_ops_bytes = prev_do;
            in.prev_comp_pool_bytes = prev_cp;
            in.held_cache_bytes = held;
            in.metal_allocated_bytes = non_cache + held;
            in.allow_grow = false;
            in.mid_gen = true;
            in.proc_fp_growing = false;
            in.now_ms = 10000 + uint64_t(i) * 5000;
            in.rate_anchor_ms = in.now_ms - 5000;

            const MetalAimdMindResult r = metal_evaluate_aimd_mind_calc(st, in);
            CHECK(r.signal == MetalAimdSignal::Calm);
            CHECK(!r.stepped && r.action == MetalMindAction::None);
            prev_so = vm.swapout_bytes;
            prev_co = vm.compressions_bytes;
            prev_do = vm.decompressions_bytes;
            prev_cp = vm.compressor_bytes;
        }
        // Final request boundary poll sees only the latest 5s step (+80M/+80M), NOT cumulative +1680M/+1680M.
        vm.compressions_bytes += 80 * MiB;
        vm.decompressions_bytes += 80 * MiB;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, win_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  5000, base_sw, base_sw, 5000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Calm);
        CHECK(st.cap_bytes == env16.start_cap_bytes);
        // Contrast: had prev_co/prev_do stayed frozen at 500M/200M with raw dt=5s, +1680M/+1680M would fire Severe!
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, 100 * MiB, win_so, 500 * MiB, 200 * MiB, 2000 * MiB, total_16g, wrec_16g, 0,
                  5000, base_sw, base_sw, 5000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Severe);
    }

    // 2. Sustained multi-step swapout + net swap_used growth (+45M swapout / +30M swap_used per 5s poll within 30s):
    //    even while per-step baselines advance each 5s, rolling 30s window reaches > 192M / > 96M on poll 5 -> Severe!
    {
        MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        uint64_t prev_so = 100 * MiB;
        const uint64_t win_so = prev_so;
        uint64_t prev_sw = 2 * GiB;
        const uint64_t win_sw = prev_sw;
        const uint64_t win_start = 10000;
        uint64_t prev_co = 500 * MiB;
        uint64_t prev_do = 200 * MiB;
        uint64_t prev_cp = 2000 * MiB;

        MetalVmSample vm{};
        vm.wired_bytes = uint64_t(non_cache + held + 200 * MiB);
        vm.compressor_bytes = prev_cp;
        vm.reclaimable_bytes = 5000 * MiB;
        vm.swap_used_bytes = prev_sw;
        vm.valid = true;
        vm.pressure_level = kMetalVmPressureWarn;
        vm.swapout_bytes = prev_so;
        vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        vm.proc_phys_footprint_valid = true;
        vm.compressions_bytes = prev_co;
        vm.decompressions_bytes = prev_do;

        for (int i = 1; i <= 4; ++i) {
            vm.swapout_bytes += 45 * MiB;    // 45, 90, 135, 180 MiB (<= 192M win)
            vm.swap_used_bytes += 30 * MiB;  // 30, 60, 90, 120 MiB (each step > 16M -> Mild)
            MetalAimdMindInput in{};
            in.env = env16;
            in.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
            in.reserve_bytes = size_t(256) * MiB;
            in.total_ram_bytes = total_16g;
            in.rec_wset_bytes = wrec_16g;
            in.vm = vm;
            in.file_backed_avail_bytes = 2000 * MiB;
            in.prev_swapout_bytes = prev_so;
            in.swapout_window_base_bytes = win_so;
            in.prev_swap_used_bytes = prev_sw;
            in.swap_used_window_base_bytes = win_sw;
            in.swapout_win_start_ms = win_start;
            in.prev_comp_ops_bytes = prev_co;
            in.prev_decomp_ops_bytes = prev_do;
            in.prev_comp_pool_bytes = prev_cp;
            in.held_cache_bytes = held;
            in.metal_allocated_bytes = non_cache + held;
            in.allow_grow = false;
            in.mid_gen = true;
            in.proc_fp_growing = false;
            in.now_ms = win_start + uint64_t(i) * 5000;
            in.rate_anchor_ms = in.now_ms - 5000;

            const MetalAimdMindResult r = metal_evaluate_aimd_mind_calc(st, in);
            CHECK(r.signal == MetalAimdSignal::Mild && !r.stepped);
            prev_so = vm.swapout_bytes;
            prev_sw = vm.swap_used_bytes;
            prev_co = vm.compressions_bytes;
            prev_do = vm.decompressions_bytes;
            prev_cp = vm.compressor_bytes;
        }

        // Poll 5 at t+25s (<= 30s rolling window): +45M/+30M step, window = 225M/150M > 192M/96M -> Severe ("swap-win")!
        vm.swapout_bytes += 45 * MiB;
        vm.swap_used_bytes += 30 * MiB;
        const char* sub = nullptr;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, win_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  5000, prev_sw, win_sw, 25000, non_cache + held, 2000 * MiB, env16.host_reserve_bytes, &sub) ==
              MetalAimdSignal::Severe);
        CHECK(sub && std::strcmp(sub, "swap-win") == 0);
        // Same window AFTER 30s expiry (elapsed = 31000ms > 30000ms): win_so/win_sw_u expire to 0 -> drops to Mild!
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, win_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  5000, prev_sw, win_sw, 31000, non_cache + held, 2000 * MiB, env16.host_reserve_bytes, &sub) ==
              MetalAimdSignal::Mild);
        CHECK(sub && std::strcmp(sub, "mild-swap") == 0);

        // At request boundary (t=35s, win_elapsed=25s <= 30s), Severe triggers immediate MD shrink!
        MetalAimdMindInput rb{};
        rb.env = env16;
        rb.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
        rb.reserve_bytes = size_t(256) * MiB;
        rb.total_ram_bytes = total_16g;
        rb.rec_wset_bytes = wrec_16g;
        rb.vm = vm;
        rb.file_backed_avail_bytes = 2000 * MiB;
        rb.prev_swapout_bytes = prev_so;
        rb.swapout_window_base_bytes = win_so;
        rb.prev_swap_used_bytes = prev_sw;
        rb.swap_used_window_base_bytes = win_sw;
        rb.swapout_win_start_ms = win_start;
        rb.prev_comp_ops_bytes = prev_co;
        rb.prev_decomp_ops_bytes = prev_do;
        rb.prev_comp_pool_bytes = prev_cp;
        rb.held_cache_bytes = held;
        rb.metal_allocated_bytes = non_cache + held;
        rb.allow_grow = true;
        rb.mid_gen = false;
        rb.proc_fp_growing = false;
        rb.now_ms = win_start + 25000;
        rb.rate_anchor_ms = win_start + 20000;
        const MetalAimdMindResult r5 = metal_evaluate_aimd_mind_calc(st, rb);
        CHECK(r5.signal == MetalAimdSignal::Severe && r5.stepped && r5.step.cap_decreased &&
              r5.action == MetalMindAction::Shrink);
    }
}

void test_aimd_rate_window_and_polling_cadence() {
    // 1. metal_aimd_scale_rate_u64: raw delta for dt <= 5s, linear 5s scaling for dt > 5s, overflow-safe.
    CHECK(metal_aimd_scale_rate_u64(100 * MiB, 0) == 100 * MiB);
    CHECK(metal_aimd_scale_rate_u64(100 * MiB, 500) == 100 * MiB);
    CHECK(metal_aimd_scale_rate_u64(100 * MiB, 5000) == 100 * MiB);
    CHECK(metal_aimd_scale_rate_u64(100 * MiB, 10000) == 50 * MiB);
    CHECK(metal_aimd_scale_rate_u64(1200 * MiB, 60000) == 100 * MiB);
    CHECK(metal_aimd_scale_rate_u64(0, 60000) == 0);
    const uint64_t scaled_max = metal_aimd_scale_rate_u64(UINT64_MAX, 10000);
    CHECK(scaled_max >= (UINT64_MAX / 2) - 2 && scaled_max <= (UINT64_MAX / 2) + 2);

    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(total_16g, wrec_16g);
    const size_t non_cache = size_t(3000) * MiB;
    const size_t held = env16.start_cap_bytes - non_cache - size_t(256) * MiB;

    auto make_base_vm = [&]() {
        MetalVmSample vm{};
        vm.wired_bytes = uint64_t(non_cache + held + 200 * MiB);
        vm.compressor_bytes = 2000 * MiB;
        vm.reclaimable_bytes = 5000 * MiB;
        vm.swap_used_bytes = 2 * GiB;
        vm.valid = true;
        vm.pressure_level = kMetalVmPressureWarn;
        vm.swapout_bytes = 100 * MiB;
        vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        vm.proc_phys_footprint_valid = true;
        vm.compressions_bytes = 500 * MiB;
        vm.decompressions_bytes = 200 * MiB;
        return vm;
    };

    // 2. 500ms mid_gen heavy swapout burst: +150M/+120M at t+500ms (Severe non-heavy -> deferred),
    //    then +300M/+240M at t+1000ms with unchanged rate_anchor_ms=t -> heavy_severe -> immediate mid_gen Shrink!
    {
        MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalVmSample vm = make_base_vm();
        const uint64_t anchor_ms = 10000;
        const uint64_t prev_so = vm.swapout_bytes;
        const uint64_t prev_sw = vm.swap_used_bytes;

        MetalAimdMindInput in{};
        in.env = env16;
        in.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
        in.reserve_bytes = size_t(256) * MiB;
        in.total_ram_bytes = total_16g;
        in.rec_wset_bytes = wrec_16g;
        in.file_backed_avail_bytes = 2500 * MiB;
        in.prev_swapout_bytes = prev_so;
        in.swapout_window_base_bytes = prev_so;
        in.prev_swap_used_bytes = prev_sw;
        in.swap_used_window_base_bytes = prev_sw;
        in.swapout_win_start_ms = anchor_ms;
        in.prev_comp_ops_bytes = vm.compressions_bytes;
        in.prev_decomp_ops_bytes = vm.decompressions_bytes;
        in.prev_comp_pool_bytes = vm.compressor_bytes;
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = non_cache + held;
        in.allow_grow = false;
        in.mid_gen = true;
        in.proc_fp_growing = false;
        in.rate_anchor_ms = anchor_ms;

        vm.swapout_bytes = prev_so + 150 * MiB;
        vm.swap_used_bytes = prev_sw + 120 * MiB;
        in.vm = vm;
        in.now_ms = anchor_ms + 500;
        const auto r1 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(r1.signal == MetalAimdSignal::Severe && !r1.telemetry.heavy_severe &&
              !r1.stepped && r1.action == MetalMindAction::None);

        // Next 500ms poll: anchor stays at anchor_ms (dt=1000ms <= 5s) -> dso=300M > 256M && dsw_u=240M > 192M!
        vm.swapout_bytes = prev_so + 300 * MiB;
        vm.swap_used_bytes = prev_sw + 240 * MiB;
        in.vm = vm;
        in.now_ms = anchor_ms + 1000;
        const auto r2 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(r2.signal == MetalAimdSignal::Severe && r2.telemetry.heavy_severe &&
              r2.stepped && r2.step.allow_midgen_shrink);
        CHECK(r2.step.cap_decreased && r2.action == MetalMindAction::Shrink);
    }

    // 3. 1s idle polls with sustained +200 MiB/s comp_ops & +150 MiB/s decomp_ops across a 5s rate window:
    //    because rate_anchor_ms stays pinned until dt >= 5s, accumulates Calm -> Hold -> Mild (mild-churn)
    //    instead of looking Calm every 1s!
    {
        MetalVmSample vm = make_base_vm();
        const uint64_t prev_so = vm.swapout_bytes;
        const uint64_t prev_sw = vm.swap_used_bytes;
        const uint64_t prev_co = vm.compressions_bytes;
        const uint64_t prev_do = vm.decompressions_bytes;
        const uint64_t prev_cp = vm.compressor_bytes;

        vm.compressions_bytes = prev_co + 200 * MiB;
        vm.decompressions_bytes = prev_do + 150 * MiB;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, prev_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  1000, prev_sw, prev_sw, 1000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Calm);
        vm.compressions_bytes = prev_co + 400 * MiB;
        vm.decompressions_bytes = prev_do + 300 * MiB;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, prev_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  2000, prev_sw, prev_sw, 2000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Hold);
        vm.compressions_bytes = prev_co + 800 * MiB;
        vm.decompressions_bytes = prev_do + 600 * MiB;
        const char* sub = nullptr;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, prev_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  4000, prev_sw, prev_sw, 4000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes, &sub) ==
              MetalAimdSignal::Mild);
        CHECK(sub && std::strcmp(sub, "mild-churn") == 0);
    }

    // 4. Long dt_ms = 20000ms (<= 30s rolling window) scales step rates down to 5s equivalent,
    //    while rolling swapout_win (<= 30s) stays unscaled (> 192M/> 96M -> Severe; > 256M/> 128M -> mid_gen shrink!).
    {
        MetalVmSample vm = make_base_vm();
        const uint64_t prev_so = vm.swapout_bytes;
        const uint64_t prev_sw = vm.swap_used_bytes;
        const uint64_t prev_co = vm.compressions_bytes;
        const uint64_t prev_do = vm.decompressions_bytes;
        const uint64_t prev_cp = vm.compressor_bytes;

        vm.compressions_bytes = prev_co + 800 * MiB;  // scaled over 20s -> 200M < 256M
        vm.decompressions_bytes = prev_do + 800 * MiB; // scaled over 20s -> 200M < 256M
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, prev_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  20000, prev_sw, prev_sw, 20000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Calm);

        // Rolling 20s window: win_so = 200M (> 192M), win_sw_u = 120M (> 96M) -> Severe ("swap-win")!
        vm.swapout_bytes = prev_so + 200 * MiB;
        vm.swap_used_bytes = prev_sw + 120 * MiB;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, prev_so, prev_so, prev_co, prev_do, prev_cp, total_16g, wrec_16g, 0,
                  20000, prev_sw, prev_sw, 20000, non_cache + held, 2500 * MiB, env16.host_reserve_bytes) ==
              MetalAimdSignal::Severe);

        // With win_so = 300M (> 256M) && win_sw_u = 160M (> 128M) within 20s window during mid_gen:
        // unlocks midgen_urgent + allow_midgen_shrink!
        MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        vm.swapout_bytes = prev_so + 300 * MiB;
        vm.swap_used_bytes = prev_sw + 160 * MiB;
        MetalAimdMindInput in{};
        in.env = env16;
        in.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
        in.reserve_bytes = size_t(256) * MiB;
        in.total_ram_bytes = total_16g;
        in.rec_wset_bytes = wrec_16g;
        in.vm = vm;
        in.file_backed_avail_bytes = 2500 * MiB;
        in.prev_swapout_bytes = prev_so;
        in.swapout_window_base_bytes = prev_so;
        in.prev_swap_used_bytes = prev_sw;
        in.swap_used_window_base_bytes = prev_sw;
        in.swapout_win_start_ms = 10000;
        in.prev_comp_ops_bytes = prev_co;
        in.prev_decomp_ops_bytes = prev_do;
        in.prev_comp_pool_bytes = prev_cp;
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = non_cache + held;
        in.allow_grow = false;
        in.mid_gen = true;
        in.now_ms = 30000;
        in.rate_anchor_ms = 10000; // dt_ms = 20000, win_elapsed = 20000 <= 30000
        const auto rm = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(rm.signal == MetalAimdSignal::Severe && rm.stepped && rm.step.allow_midgen_shrink &&
              rm.action == MetalMindAction::Shrink);
    }

    // 5. Exact metal_pct_u64 70% / 75% (WARN) and 76% / 80% (NORMAL) thresholds.
    {
        constexpr uint64_t total_18g = 18 * GiB;
        constexpr uint64_t wrec_18g = 14 * GiB;
        const uint64_t p70 = metal_pct_u64(total_18g, 70);
        const uint64_t p75 = metal_pct_u64(total_18g, 75);
        const uint64_t p76 = metal_pct_u64(total_18g, 76);
        const uint64_t p80 = metal_pct_u64(total_18g, 80);
        MetalVmSample vm{};
        vm.valid = true;
        vm.compressor_bytes = 2 * GiB;

        // WARN: <70% Calm, [70%, 75%) Hold, >=75% Mild (mild-warn-wc).
        vm.pressure_level = kMetalVmPressureWarn;
        vm.wired_bytes = p70 - vm.compressor_bytes - 1;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Calm);
        vm.wired_bytes = p70 - vm.compressor_bytes;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Hold);
        vm.wired_bytes = p75 - vm.compressor_bytes - 1;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Hold);
        vm.wired_bytes = p75 - vm.compressor_bytes;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Mild);

        // NORMAL: <76% Calm, [76%, 80%) Hold, >=80% Mild (mild-wc80).
        vm.pressure_level = kMetalVmPressureNormal;
        vm.wired_bytes = p76 - vm.compressor_bytes - 1;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Calm);
        vm.wired_bytes = p76 - vm.compressor_bytes;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Hold);
        vm.wired_bytes = p80 - vm.compressor_bytes - 1;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Hold);
        vm.wired_bytes = p80 - vm.compressor_bytes;
        CHECK(metal_aimd_classify_pressure_calc(vm, 0, 0, 0, 0, vm.compressor_bytes, total_18g, wrec_18g, 0) ==
              MetalAimdSignal::Mild);
    }
}

void test_aimd_calm_swapout_rebaseline_decoupled_from_static_swap() {
    MetalAimdCalmSwapoutState st{};
    st.swapout_window_base_bytes = 100 * MiB;
    st.swap_used_window_base_bytes = 5 * GiB;
    st.window_start_ms = 1000;

    MetalVmSample vm{};
    vm.valid = true;
    vm.pressure_level = kMetalVmPressureWarn;
    vm.swapout_bytes = 250 * MiB;
    vm.swap_used_bytes = 6 * GiB;

    // Sample 1 at t=10s (rate_dt=1s < 5s): dso=4M<=8M, dsw_u=0<=8M -> arms calm_samples=1.
    CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 246 * MiB, 10000, 5000, 1000, 6 * GiB));
    CHECK(st.calm_samples == 1 && st.swapout_window_base_bytes == 100 * MiB);

    // Rising swap_used (+20M > 8M) resets calm_samples even when dso == 0!
    vm.swap_used_bytes = 6 * GiB + 20 * MiB;
    CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 250 * MiB, 13000, 5000, 3000, 6 * GiB));
    CHECK(st.calm_samples == 0);

    // High static swap_used (9 GiB) with dso <= 8M && dsw_u <= 8M across 1 calm 5s window (rate_dt >= 5000):
    // resets swapout_window_base, swap_used_window_base, and window_start_ms cleanly!
    vm.swap_used_bytes = 9 * GiB;
    CHECK(metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 248 * MiB, 18000, 5000, 5000, 9 * GiB));
    CHECK(st.swapout_window_base_bytes == 250 * MiB && st.swap_used_window_base_bytes == 9 * GiB &&
          st.window_start_ms == 18000 && st.calm_samples == 0);

    // Active swapout (> 8 MiB) resets calm_samples and does NOT rebaseline.
    st.swapout_window_base_bytes = 250 * MiB;
    vm.swapout_bytes = 280 * MiB;
    CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 260 * MiB, 23000, 5000, 5000, 9 * GiB));
    CHECK(st.calm_samples == 0 && st.swapout_window_base_bytes == 250 * MiB);

    // CRITICAL pressure blocks rebaseline even when dso == 0 && dsw_u == 0.
    vm.pressure_level = kMetalVmPressureCritical;
    CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 280 * MiB, 28000, 5000, 5000, 9 * GiB));
    CHECK(st.calm_samples == 0);

    // Scaled rate over 20s with raw=16M (> 8M raw, 4M scaled <= 8M): requires 2 spaced calm samples before reset.
    vm.pressure_level = kMetalVmPressureNormal;
    CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 264 * MiB, 30000, 5000, 20000, 9 * GiB));
    CHECK(st.calm_samples == 1);
    CHECK(metal_aimd_step_calm_swapout_rebaseline_calc(st, vm, 264 * MiB, 35000, 5000, 20000, 9 * GiB));
    CHECK(st.swapout_window_base_bytes == 280 * MiB && st.window_start_ms == 35000);
}

void test_aimd_v3_silicon_matrix_and_unwired_idle() {
    // Grounded 16-point silicon probe matrix across macOS 26 (NORMAL) & macOS 27 (WARN) 16 GiB hosts
    // (clean + 2.5 GiB external hog) plus XNU idle-unwire, swap-file compaction (-1223M), and wakeup rewire.
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    constexpr size_t reserve_16g = size_t(1536) * MiB;

    auto eval_pt = [&](uint64_t wired_m, uint64_t cp_m, uint64_t prev_cp_m, uint32_t pressure,
                       uint64_t dso_m, int64_t dsw_m, uint64_t dco_m, uint64_t ddc_m,
                       size_t m_alloc_m, uint64_t fb_m, MetalAimdTelemetry& tel,
                       uint64_t win_so_m = 0, uint64_t win_sw_u_m = 0, uint64_t win_ms = 5000) {
        const uint64_t base_so = 1000 * MiB;
        const uint64_t base_sw = 4096 * MiB;
        const uint64_t base_co = 5000 * MiB;
        const uint64_t base_do = 5000 * MiB;
        MetalVmSample vm{};
        vm.wired_bytes = wired_m * MiB;
        vm.compressor_bytes = cp_m * MiB;
        vm.reclaimable_bytes = 3500 * MiB;
        vm.swap_used_bytes = dsw_m >= 0 ? base_sw + uint64_t(dsw_m) * MiB
                                        : metal_sat_sub_u64(base_sw, uint64_t(-dsw_m) * MiB);
        vm.valid = true;
        vm.pressure_level = pressure;
        vm.swapout_bytes = base_so + dso_m * MiB;
        vm.compressions_bytes = base_co + dco_m * MiB;
        vm.decompressions_bytes = base_do + ddc_m * MiB;
        const uint64_t win_so_base = (win_so_m > dso_m) ? (vm.swapout_bytes - win_so_m * MiB) : base_so;
        const uint64_t win_sw_base =
            (win_sw_u_m > 0 && vm.swap_used_bytes >= win_sw_u_m * MiB) ? (vm.swap_used_bytes - win_sw_u_m * MiB) : base_sw;
        return metal_aimd_classify_with_telemetry_calc(
            vm, base_so, win_so_base, base_co, base_do, prev_cp_m * MiB,
            total_16g, wrec_16g, 0, 5000, base_sw, win_sw_base, win_ms,
            m_alloc_m * MiB, fb_m * MiB, reserve_16g, tel);
    };

    MetalAimdTelemetry tel{};

    // --- Group A: macOS 26 16 GiB clean (pressure=NORMAL) ---
    // 1. 8064 MiB working set -> Calm
    CHECK(eval_pt(8064, 1800, 1800, kMetalVmPressureNormal, 0, 0, 40, 20, 7800, 3200, tel) == MetalAimdSignal::Calm);
    CHECK(std::strcmp(tel.sub_reason, "calm") == 0 && !tel.unwired_idle);
    // 2. 8448 MiB working set -> Calm
    CHECK(eval_pt(8448, 2200, 2150, kMetalVmPressureNormal, 0, 0, 90, 30, 8200, 2800, tel) == MetalAimdSignal::Calm);
    // 3. 9216 MiB pre-knee under NORMAL (wc=77.5% in [76, 80)%, zero swapout) -> Hold (pauses AI, 0 MD!)
    CHECK(eval_pt(9216, 3480, 3400, kMetalVmPressureNormal, 0, 0, 220, 80, 9000, 2200, tel) == MetalAimdSignal::Hold);
    // 4. 9216 MiB knee active swapout under NORMAL (dso=180M, dsw=+140M) -> Severe ("swap-step")
    CHECK(eval_pt(9216, 3600, 3400, kMetalVmPressureNormal, 180, +140, 600, 200, 9000, 1800, tel) == MetalAimdSignal::Severe);
    CHECK(std::strcmp(tel.sub_reason, "swap-step") == 0);

    // --- Group B: macOS 26 16 GiB + 2.5 GiB external hog (pressure=NORMAL) ---
    // 5. 6912 MiB pre-knee with hog (wc=74% < 76%, dco=320M) -> Hold
    CHECK(eval_pt(6912, 5200, 5000, kMetalVmPressureNormal, 0, 0, 320, 120, 6800, 2100, tel) == MetalAimdSignal::Hold);
    // 6. 7296 MiB hog swapout knee under NORMAL + tight fb (fb=1600M < 2048M, dso=90M, dsw=+70M) -> Severe
    CHECK(eval_pt(7296, 5400, 5200, kMetalVmPressureNormal, 90, +70, 500, 200, 7100, 1600, tel) == MetalAimdSignal::Severe);
    CHECK(std::strcmp(tel.sub_reason, "swap-step") == 0);

    // --- Group C: macOS 27 16 GiB clean (pressure=WARN, high baseline compressor) ---
    // 7. 5376 MiB -> Calm (wc=63.3% < 70%)
    CHECK(eval_pt(5376, 5000, 5000, kMetalVmPressureWarn, 0, 0, 60, 20, 5200, 2600, tel) == MetalAimdSignal::Calm);
    // 8. 5760 MiB -> Calm (wc=68.7% < 70%)
    CHECK(eval_pt(5760, 5500, 5480, kMetalVmPressureWarn, 0, 0, 100, 40, 5600, 2400, tel) == MetalAimdSignal::Calm);
    // 9. 6144 MiB -> Hold (wc=71.7% in [70, 75)%)
    CHECK(eval_pt(6144, 5600, 5550, kMetalVmPressureWarn, 0, 0, 120, 50, 6000, 2200, tel) == MetalAimdSignal::Hold);
    // 10. 6912 MiB -> Mild static (wc=75.8% >= 75%, mild_dynamic==false -> pauses AI, NO MD when avail>=reserve)
    CHECK(eval_pt(6912, 5500, 5450, kMetalVmPressureWarn, 0, 0, 180, 60, 6800, 1900, tel) == MetalAimdSignal::Mild);
    CHECK(std::strcmp(tel.sub_reason, "mild-warn-wc") == 0 && !tel.mild_dynamic);
    // 11. IDLE-1s (XNU unwired idle buffers: m_alloc=6400M, wired=2400M < 6400M, noisy compression) -> Hold ("unwired-idle")!
    CHECK(eval_pt(2400, 5200, 3900, kMetalVmPressureWarn, 20, -24, 1500, 200, 6400, 3800, tel) == MetalAimdSignal::Hold);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "unwired-idle") == 0);
    // 12a. IDLE-0M with high projected_wc (wired 2200 + m_alloc 6400 + cp 4800 = 13400M = 81.8% >= 70%):
    //      MUST NOT classify as idle-calm (projected_wc guard blocks open-loop AI climb -> Hold "unwired-idle")!
    CHECK(eval_pt(2200, 4800, 4800, kMetalVmPressureWarn, 0, 0, 0, 0, 6400, 4100, tel) == MetalAimdSignal::Hold);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "unwired-idle") == 0);
    // 12b. IDLE-0M with comfortable projected_wc (wired 2200 + m_alloc 4200 + cp 3000 = 9400M = 57.4% < 70%) -> Calm ("idle-calm")!
    CHECK(eval_pt(2200, 3000, 3000, kMetalVmPressureWarn, 0, 0, 0, 0, 4200, 4100, tel) == MetalAimdSignal::Calm);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "idle-calm") == 0);

    // --- Group D: macOS 27 16 GiB + 2.5 GiB external hog (pressure=WARN) ---
    // 13. 4992 MiB pre-knee with hog (wc=72.0% in [70, 75)%) -> Hold
    CHECK(eval_pt(4992, 6800, 6750, kMetalVmPressureWarn, 0, 0, 150, 60, 4800, 1900, tel) == MetalAimdSignal::Hold);
    // 14. 5376 MiB hog knee under WARN (dso=90M, dsw=+70M) -> Severe ("swap-step")
    CHECK(eval_pt(5376, 6900, 6700, kMetalVmPressureWarn, 90, +70, 600, 300, 5200, 1500, tel) == MetalAimdSignal::Severe);
    CHECK(std::strcmp(tel.sub_reason, "swap-step") == 0);

    // --- Group E: Real-world XNU false-positive traps ---
    // 15. Swap-file compaction while active/idle: dso=240M (>192M), ddc=600M (>=512M), swap_used DROPS -1223M!
    //     Active rejects swap-step/swap-steady/mild-swap -> Hold; unwired_idle -> Hold ("unwired-idle") even with high dco!
    CHECK(eval_pt(8000, 2200, 2400, kMetalVmPressureNormal, 240, -1223, 300, 600, 7800, 3800, tel) == MetalAimdSignal::Hold);
    CHECK(metal_aimd_signed_mib(tel.dsw_signed_bytes) == -1223);
    CHECK(eval_pt(2800, 2200, 2400, kMetalVmPressureNormal, 240, -1223, 800, 600, 7800, 3800, tel) == MetalAimdSignal::Hold);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "unwired-idle") == 0);

    // 16. Wakeup rewire (decomp_ops=2000M >= 512M && comp_pool drops -1200M >= 1000M):
    //     MUST suppress churn/swap-steady and classify Hold ("wakeup-rewire")!
    CHECK(eval_pt(8000, 1800, 3000, kMetalVmPressureNormal, 210, 0, 1800, 2000, 7800, 3200, tel) == MetalAimdSignal::Hold);
    CHECK(tel.wakeup_rewire && std::strcmp(tel.sub_reason, "wakeup-rewire") == 0);
    CHECK(metal_aimd_signed_mib(tel.dcn_signed_bytes) == -1200);

    // 17. Unwired-idle real external host squeeze (fb < host_reserve + active swapout+swap_used growth) -> Severe!
    CHECK(eval_pt(2400, 5200, 5000, kMetalVmPressureNormal, 90, +70, 500, 200, 6400, 1200, tel) == MetalAimdSignal::Severe);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "idle-host-squeeze") == 0);
    // Unwired-idle WARN + larger burst (dso=150M, dsw=+110M) even with fb=1800M >= reserve -> Severe ("idle-host-squeeze")!
    CHECK(eval_pt(2400, 5200, 5000, kMetalVmPressureWarn, 150, +110, 500, 200, 6400, 1800, tel) == MetalAimdSignal::Severe);
    CHECK(tel.unwired_idle && std::strcmp(tel.sub_reason, "idle-host-squeeze") == 0);
}

void test_aimd_v3_p0_p1_invariants() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(total_16g, wrec_16g);

    // 1. P0-1: Open-loop idle-calm AI climb prevention (eff_file_backed gate + idle_ai_pending single-step latch).
    {
        MetalAimdState st{};
        st.initialized = true;
        st.cap_bytes = env16.start_cap_bytes;
        st.ssthresh_bytes = env16.calm_cap_bytes;

        MetalAimdStepInput in{};
        in.env = env16;
        in.signal = MetalAimdSignal::Calm;
        in.eff_proc_fp = env16.start_cap_bytes - size_t(256) * MiB;
        in.avail_aimd_bytes = 8 * GiB; // inflated reclaimable_bytes while unwired_idle!
        in.unwired_idle = true;
        in.sample_spacing_ms = 5000;

        // (a) eff_file_backed < host_reserve + step (1536 + 384 = 1920 MiB): BLOCKED even with 8 GiB avail_aimd!
        in.eff_file_backed_bytes = 1800 * MiB;
        in.now_ms = 10000;
        CHECK(!metal_aimd_step_calc(st, in).cap_changed);
        in.now_ms = 15000;
        const auto r_low_fb = metal_aimd_step_calc(st, in);
        CHECK(!r_low_fb.cap_changed && std::strcmp(r_low_fb.reason, "aimd-low-headroom") == 0 && !st.idle_ai_pending);

        // (b) eff_file_backed >= host_reserve + step (2500 MiB): 1st idle AI step succeeds & latches idle_ai_pending!
        in.eff_file_backed_bytes = 2500 * MiB;
        in.now_ms = 20000;
        CHECK(!metal_aimd_step_calc(st, in).cap_changed);
        in.now_ms = 25000;
        const auto r_idle1 = metal_aimd_step_calc(st, in);
        const size_t cap_after_idle1 = env16.start_cap_bytes + size_t(384) * MiB;
        CHECK(r_idle1.cap_increased && st.cap_bytes == cap_after_idle1 && st.idle_ai_pending);

        // (c) 2nd idle AI while still unwired_idle: BLOCKED by idle_ai_pending!
        in.now_ms = 30000;
        const auto r_idle2a = metal_aimd_step_calc(st, in);
        CHECK(!r_idle2a.cap_changed && std::strcmp(r_idle2a.reason, "aimd-idle-ai-pending") == 0);
        in.now_ms = 35000;
        const auto r_idle2b = metal_aimd_step_calc(st, in);
        CHECK(!r_idle2b.cap_changed && st.cap_bytes == cap_after_idle1 && st.idle_ai_pending);

        // (d) Active GPU pass (!unwired_idle) clears idle_ai_pending and allows normal AI progression!
        in.unwired_idle = false;
        in.now_ms = 40000;
        CHECK(!metal_aimd_step_calc(st, in).cap_changed && !st.idle_ai_pending);
        in.now_ms = 45000;
        const auto r_act = metal_aimd_step_calc(st, in);
        CHECK(r_act.cap_increased && st.cap_bytes == cap_after_idle1 + size_t(384) * MiB && !st.idle_ai_pending);

        // (e) MD retreat also clears idle_ai_pending.
        st.idle_ai_pending = true;
        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.eff_proc_fp = st.cap_bytes;
        sev.unwired_idle = true;
        sev.now_ms = 60000;
        CHECK(metal_aimd_step_calc(st, sev).cap_decreased && !st.idle_ai_pending);
    }

    // 2. P0-2: unwired_idle -> active wakeup frame with comp_pool_drop == 0 (3000 -> 4000 -> 3000)
    //    shields churn/mild-churn/swap-steady, while STILL preserving Emergency & real active net swap!
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = 8000 * MiB; // >= metal_alloc 7500M -> active (!unwired_idle)
        vm.compressor_bytes = 3000 * MiB; // same as prev_comp_pool=3000M -> comp_pool_drop == 0!
        vm.reclaimable_bytes = 4000 * MiB;
        vm.swap_used_bytes = 2 * GiB;
        vm.pressure_level = kMetalVmPressureNormal;
        vm.swapout_bytes = 300 * MiB; // +200M (> 192M steady swapout!)
        vm.compressions_bytes = 3000 * MiB; // +2000M (>= 1536M churn!)
        vm.decompressions_bytes = 3000 * MiB; // +2000M (>= 1536M churn!)

        MetalAimdTelemetry tel{};
        // Without was_unwired_idle: fires Severe ("swap-steady" / "churn").
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3000 * MiB,
                  total_16g, wrec_16g, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(7500) * MiB, 3000 * MiB, env16.host_reserve_bytes, tel,
                  /*was_unwired_idle=*/false) == MetalAimdSignal::Severe);

        // With was_unwired_idle == true (exact wakeup frame): shielded -> Hold ("wakeup-rewire")!
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3000 * MiB,
                  total_16g, wrec_16g, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(7500) * MiB, 3000 * MiB, env16.host_reserve_bytes, tel,
                  /*was_unwired_idle=*/true) == MetalAimdSignal::Hold);
        CHECK(tel.wakeup_rewire && std::strcmp(tel.sub_reason, "wakeup-rewire") == 0);

        // Real active net swap growth (+200M swapout && +150M swap_used) on wakeup frame STILL fires Severe ("swap-step")!
        vm.swap_used_bytes = 2 * GiB + 150 * MiB;
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3000 * MiB,
                  total_16g, wrec_16g, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(7500) * MiB, 3000 * MiB, env16.host_reserve_bytes, tel,
                  /*was_unwired_idle=*/true) == MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "swap-step") == 0);

        // Emergency (CRITICAL) on wakeup frame STILL fires Emergency ("crit")!
        vm.pressure_level = kMetalVmPressureCritical;
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3000 * MiB,
                  total_16g, wrec_16g, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(7500) * MiB, 3000 * MiB, env16.host_reserve_bytes, tel,
                  /*was_unwired_idle=*/true) == MetalAimdSignal::Emergency);
        CHECK(std::strcmp(tel.sub_reason, "crit") == 0);
    }

    // 3. P1-1: Boot-time os_wired when vm.wired_bytes < metal_alloc (unwired Metal at init):
    //    2.2 GiB wired, 3.0 GiB unwired Metal, 3.5 GiB compressor -> os_wired = 2.2 GiB (NOT 0!),
    //    boot_os_wc = 5.7 GiB -> boot_wc_bound = 78%(16G) - 5.7 GiB = 6943 MiB < start_cap (8622 MiB)!
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = 2252 * MiB;       // ~2.2 GiB (< 3.0 GiB metal_alloc!)
        vm.compressor_bytes = 3584 * MiB;  // ~3.5 GiB
        const uint64_t boot_os_wc = metal_aimd_boot_os_wired_plus_comp_calc(vm, size_t(3072) * MiB);
        CHECK(boot_os_wc == (2252 + 3584) * MiB);
        const size_t init_cap =
            metal_aimd_initial_cap_calc(env16, size_t(3072) * MiB, 10 * GiB, total_16g, boot_os_wc);
        const size_t expected = size_t(metal_pct_u64(total_16g, 78) - boot_os_wc);
        CHECK(init_cap == expected && init_cap < env16.start_cap_bytes && init_cap > env16.safe_floor_bytes);

        // Normal wired boot (wired 5000M >= metal_alloc 2000M): os_wired = 3000M, boot_os_wc = 3000 + 1500 = 4500M.
        vm.wired_bytes = 5000 * MiB;
        vm.compressor_bytes = 1500 * MiB;
        CHECK(metal_aimd_boot_os_wired_plus_comp_calc(vm, size_t(2000) * MiB) == 4500 * MiB);
    }

    // 4. P1-2: Quiet periods advance rolling swapout window_start_ms so a ramp starting at t=27s
    //    is NOT dropped at t=30.1s!
    {
        MetalAimdCalmSwapoutState wst{};
        wst.swapout_window_base_bytes = 100 * MiB;
        wst.swap_used_window_base_bytes = 2 * GiB;
        wst.window_start_ms = 0;

        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = 8000 * MiB;
        vm.compressor_bytes = 2000 * MiB;
        vm.reclaimable_bytes = 4000 * MiB;
        vm.pressure_level = kMetalVmPressureWarn;
        vm.swapout_bytes = 100 * MiB;
        vm.swap_used_bytes = 2 * GiB;

        // 27s of quiet samples advance window_start_ms to 27000!
        for (uint64_t t = 1000; t <= 27000; t += 1000) {
            CHECK(!metal_aimd_step_calm_swapout_rebaseline_calc(wst, vm, 100 * MiB, t, 5000, 1000, 2 * GiB));
        }
        CHECK(wst.window_start_ms == 27000);

        // Swap ramp starts at t=28s..30.1s (win_so=220M > 192M, win_sw_u=120M > 96M):
        // elapsed = 30100 - 27000 = 3100ms <= 30000ms -> STILL catches Severe ("swap-win")!
        vm.swapout_bytes = 320 * MiB;
        vm.swap_used_bytes = 2 * GiB + 120 * MiB;
        const char* sub = nullptr;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, 280 * MiB, wst.swapout_window_base_bytes, 0, 0, 2000 * MiB,
                  total_16g, wrec_16g, 0, 1000, 2 * GiB + 90 * MiB, wst.swap_used_window_base_bytes,
                  30100 - wst.window_start_ms, size_t(7500) * MiB, 2500 * MiB,
                  env16.host_reserve_bytes, &sub) == MetalAimdSignal::Severe);
        CHECK(sub && std::strcmp(sub, "swap-win") == 0);
    }
}

void test_aimd_v5_churn_pressure_gate() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    constexpr size_t reserve_16g = size_t(1536) * MiB; // fb_tight iff eff_file_backed < 2048 MiB
    constexpr uint64_t base_so = 100 * MiB;
    constexpr uint64_t base_sw = 4 * GiB;
    constexpr uint64_t base_co = 1000 * MiB;
    constexpr uint64_t base_do = 1000 * MiB;

    auto classify = [&](uint64_t wired_bytes, uint64_t comp_pool_bytes, uint32_t pressure,
                        int64_t dsw_mib, uint64_t dco_mib, uint64_t ddc_mib,
                        size_t m_alloc_mib, uint64_t fb_mib, MetalAimdTelemetry& tel) {
        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = wired_bytes;
        vm.compressor_bytes = comp_pool_bytes;
        vm.reclaimable_bytes = fb_mib * MiB;
        vm.swap_used_bytes = dsw_mib >= 0 ? base_sw + uint64_t(dsw_mib) * MiB
                                          : metal_sat_sub_u64(base_sw, uint64_t(-dsw_mib) * MiB);
        vm.pressure_level = pressure;
        vm.swapout_bytes = base_so;
        vm.compressions_bytes = base_co + dco_mib * MiB;
        vm.decompressions_bytes = base_do + ddc_mib * MiB;
        return metal_aimd_classify_with_telemetry_calc(
            vm, base_so, base_so, base_co, base_do, comp_pool_bytes,
            total_16g, wrec_16g, 0, 5000, base_sw, base_sw, 5000,
            m_alloc_mib * MiB, fb_mib * MiB, reserve_16g, tel);
    };

    // (a) 6 benign-headroom churn frames (p=NORMAL, dso=0, dsw<=0, wc=51..71%, fb=2177..4641 MiB):
    //     MUST NOT trigger Severe("churn"), Mild("mild-churn"), or heavy_severe -> Hold!
    struct BenignChurnFrame {
        uint64_t wired_m;
        uint64_t cp_m;
        int64_t dsw_m;
        uint64_t dco_m;
        uint64_t ddc_m;
        size_t m_alloc_m;
        uint64_t fb_m;
    };
    const BenignChurnFrame benign_frames[] = {
        {8600, 3030,  0,   7729, 4980, 8200, 2215}, // wc=71%, fb=2215M, massive churn (>4096M)
        {7500, 2000, -512, 2679, 1578, 7000, 4641}, // wc=58%, fb=4641M (post-hog exit recovery!)
        {8600, 3030, -120, 1310,  879, 8200, 2177}, // wc=71%, fb=2177M, mild-churn velocity
        {6400, 1956,  0,   2100, 1800, 6000, 3900}, // wc=51%, fb=3900M
        {7800, 2520, -64,  1800, 1600, 7400, 2850}, // wc=63%, fb=2850M
        {8200, 2940,  0,   4500, 4200, 7800, 2400}, // wc=68%, fb=2400M, >4096M heavy churn
    };
    for (const BenignChurnFrame& f : benign_frames) {
        MetalAimdTelemetry tel{};
        const MetalAimdSignal sig = classify(
            f.wired_m * MiB, f.cp_m * MiB, kMetalVmPressureNormal, f.dsw_m,
            f.dco_m, f.ddc_m, f.m_alloc_m, f.fb_m, tel);
        CHECK(sig == MetalAimdSignal::Hold);
        CHECK(!tel.heavy_severe && !tel.mild_dynamic && std::strcmp(tel.sub_reason, "hold") == 0);
    }

    // (b) All 3 churn gate limbs individually trigger BOTH "churn" (and heavy_severe at >=4096M) AND "mild-churn":
    const uint64_t p73 = metal_pct_u64(total_16g, 73);
    const uint64_t p75 = metal_pct_u64(total_16g, 75);
    const uint64_t p72 = metal_pct_u64(total_16g, 72);
    const uint64_t p74 = metal_pct_u64(total_16g, 74);

    // Limb 1: eff_pressure >= WARN (p=2) even when wc=60% (9830M), fb=3000M (!fb_tight).
    {
        MetalAimdTelemetry tel{};
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureWarn, 0, 1600, 1600, 7000, 3000, tel) ==
              MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "churn") == 0 && !tel.heavy_severe);
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureWarn, 0, 4200, 4200, 7000, 3000, tel) ==
              MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "churn") == 0 && tel.heavy_severe);
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureWarn, 0, 800, 600, 7000, 3000, tel) ==
              MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-churn") == 0 && tel.mild_dynamic);
    }

    // Limb 2: fb_tight (fb = 2047M < 1536M + 512M = 2048M) even when p=1, wc=60%; boundary fb=2048M stays Hold!
    {
        MetalAimdTelemetry tel{};
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureNormal, 0, 1600, 1600, 7000, 2047, tel) ==
              MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "churn") == 0);
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureNormal, 0, 4200, 4200, 7000, 2047, tel) ==
              MetalAimdSignal::Severe);
        CHECK(tel.heavy_severe);
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureNormal, 0, 800, 600, 7000, 2047, tel) ==
              MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-churn") == 0 && tel.mild_dynamic);

        // Exact boundary fb = 2048M (!fb_tight) at p=1, wc=60%: Hold & !heavy_severe!
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureNormal, 0, 4200, 4200, 7000, 2048, tel) ==
              MetalAimdSignal::Hold);
        CHECK(!tel.heavy_severe);
        CHECK(classify(7830 * MiB, 2000 * MiB, kMetalVmPressureNormal, 0, 800, 600, 7000, 2048, tel) ==
              MetalAimdSignal::Hold);
    }

    // Limb 3: wc >= 73% for "churn" / heavy_severe and wc >= 75% for "mild-churn" even when p=1, fb=3000M (!fb_tight);
    //         boundaries: wc=72% / p73-1 does NOT trigger "churn"; wc=74% / p75-1 does NOT trigger "mild-churn"!
    {
        MetalAimdTelemetry tel{};
        const uint64_t cp = 3000 * MiB;

        // Churn below 73% (72% and exact p73 - 1) -> Hold, !heavy_severe.
        CHECK(classify(p72 - cp, cp, kMetalVmPressureNormal, 0, 4200, 4200, 7000, 3000, tel) ==
              MetalAimdSignal::Hold);
        CHECK(!tel.heavy_severe);
        CHECK(classify(p73 - cp - 1, cp, kMetalVmPressureNormal, 0, 4200, 4200, 7000, 3000, tel) ==
              MetalAimdSignal::Hold);
        CHECK(!tel.heavy_severe);

        // Churn at exact 73% -> Severe ("churn") and heavy_severe at >= 4096M!
        CHECK(classify(p73 - cp, cp, kMetalVmPressureNormal, 0, 1600, 1600, 7000, 3000, tel) ==
              MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "churn") == 0 && !tel.heavy_severe);
        CHECK(classify(p73 - cp, cp, kMetalVmPressureNormal, 0, 4200, 4200, 7000, 3000, tel) ==
              MetalAimdSignal::Severe);
        CHECK(std::strcmp(tel.sub_reason, "churn") == 0 && tel.heavy_severe);

        // Mild-churn below 75% (74% and exact p75 - 1) -> Hold!
        CHECK(classify(p74 - cp, cp, kMetalVmPressureNormal, 0, 800, 600, 7000, 3000, tel) ==
              MetalAimdSignal::Hold);
        CHECK(classify(p75 - cp - 1, cp, kMetalVmPressureNormal, 0, 800, 600, 7000, 3000, tel) ==
              MetalAimdSignal::Hold);

        // Mild-churn at exact 75% -> Mild ("mild-churn", dynamic)!
        CHECK(classify(p75 - cp, cp, kMetalVmPressureNormal, 0, 800, 600, 7000, 3000, tel) ==
              MetalAimdSignal::Mild);
        CHECK(std::strcmp(tel.sub_reason, "mild-churn") == 0 && tel.mild_dynamic);
    }
}

void test_aimd_external_wired_vs_self_fp_reconciliation() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;

    MetalVmSample pre_vm{};
    pre_vm.wired_bytes = 9500 * MiB;
    pre_vm.compressor_bytes = 1500 * MiB;
    pre_vm.reclaimable_bytes = 3500 * MiB;
    pre_vm.valid = true;
    pre_vm.pressure_level = kMetalVmPressureWarn;
    pre_vm.proc_phys_footprint_bytes = 8000 * MiB;
    pre_vm.proc_phys_footprint_valid = true;

    // 1. External-process wired free (e.g., vision teardown returning 2 GiB):
    //    MUST credit global wired/avail, MUST NOT subtract from THIS process's ri_phys_footprint!
    const MetalPendingFreeSnapshot ext_only = metal_compose_pending_free_snapshot(
        MetalPendingFreeSnapshot{}, /*wired_freed=*/0, /*pageable_freed=*/0,
        std::optional<uint64_t>(1000 * MiB), pre_vm, /*external_wired_freed=*/size_t(2000) * MiB);
    CHECK(ext_only.has_pending() && ext_only.freed_bytes == 0 &&
          ext_only.external_wired_freed_bytes == size_t(2000) * MiB);

    const MetalUnreclaimedFree global_split = metal_unreclaimed_free_split_calc(ext_only, 1000 * MiB, pre_vm);
    CHECK(global_split.wired_bytes == 2000 * MiB && global_split.pageable_bytes == 0);
    // Global avail gets the 2000 MiB credit: eff_reclaim = 5500 MiB, non_pinned = 16384 - (7500 + 1500) = 7384 MiB.
    const auto avail_ext = metal_aimd_avail_from_vm_calc(
        1000 * MiB, total_16g, wrec_16g, pre_vm, ext_only, MetalAimdSignal::Calm);
    CHECK(avail_ext.has_value() && *avail_ext == 5500 * MiB);
    // Process-local self footprint credit MUST be 0 (never subtracts external vision bytes from poly's fp!).
    CHECK(metal_unreclaimed_self_fp_bytes_calc(ext_only, pre_vm) == 0);
    CHECK(metal_aimd_eff_proc_fp_calc(size_t(6000) * MiB, 0, pre_vm, ext_only) == size_t(8000) * MiB);

    // 2. Synchronous ri_phys_footprint drop while global file_backed still lags:
    //    self freed 2000 MiB, pre_vm.fp = 10000 MiB -> cur_vm.fp = 8000 MiB (dropped synchronously!).
    //    unreturned_self_fp MUST be 0 (NO double-subtraction to 6000 MiB!).
    MetalVmSample pre_self = pre_vm;
    pre_self.proc_phys_footprint_bytes = 10000 * MiB;
    MetalVmSample cur_self = pre_vm;
    cur_self.proc_phys_footprint_bytes = 8000 * MiB; // already dropped by 2000 MiB synchronously!

    const MetalPendingFreeSnapshot self_snap = metal_compose_pending_free_snapshot(
        MetalPendingFreeSnapshot{}, /*wired_freed=*/size_t(2000) * MiB, /*pageable_freed=*/0,
        std::optional<uint64_t>(1000 * MiB), pre_self);
    CHECK(metal_unreclaimed_self_fp_bytes_calc(self_snap, cur_self) == 0);
    CHECK(metal_aimd_eff_proc_fp_calc(size_t(5000) * MiB, 0, cur_self, self_snap) == size_t(8000) * MiB);

    // Partial synchronous drop (10000 -> 9000 MiB): unreturned_self_fp = 1000 MiB -> reconciled_fp = 8000 MiB!
    cur_self.proc_phys_footprint_bytes = 9000 * MiB;
    CHECK(metal_unreclaimed_self_fp_bytes_calc(self_snap, cur_self) == 1000 * MiB);
    CHECK(metal_aimd_eff_proc_fp_calc(size_t(5000) * MiB, 0, cur_self, self_snap) == size_t(8000) * MiB);

    // Composing self wired + external wired keeps them strictly separated.
    const MetalPendingFreeSnapshot composed = metal_compose_pending_free_snapshot(
        self_snap, /*wired_freed=*/0, /*pageable_freed=*/size_t(256) * MiB,
        std::optional<uint64_t>(1000 * MiB), cur_self, /*external_wired_freed=*/size_t(1024) * MiB);
    CHECK(composed.freed_bytes == size_t(2000) * MiB &&
          composed.pageable_freed_bytes == size_t(256) * MiB &&
          composed.external_wired_freed_bytes == size_t(1024) * MiB);
    // Only self (2000 + 256) - fp_drop(1000) = 1256 MiB credits self fp (external 1024M excluded).
    CHECK(metal_unreclaimed_self_fp_bytes_calc(composed, cur_self) == 1256 * MiB);
}

void test_aimd_pool_reseed_memory_limit_and_evictable_cache() {
    // 1. metal_aimd_pool_reseed_allowed_calc covers every signal and in_place branch cleanly.
    const char* why = nullptr;
    CHECK(!metal_aimd_pool_reseed_allowed_calc(false, MetalAimdSignal::Calm, true, 4 * GiB, 2 * GiB, &why) &&
          why && std::strcmp(why, "vm-unavailable") == 0);
    CHECK(!metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Emergency, true, 4 * GiB, 2 * GiB, &why) &&
          why && std::strcmp(why, "aimd-pressure") == 0);
    CHECK(!metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Severe, true, 4 * GiB, 2 * GiB, &why) &&
          why && std::strcmp(why, "aimd-pressure") == 0);
    CHECK(!metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Mild, /*in_place=*/false, 4 * GiB, 2 * GiB, &why) &&
          why && std::strcmp(why, "aimd-mild-pressure") == 0);
    CHECK(metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Mild, /*in_place=*/true, 512 * MiB, 2 * GiB, &why) &&
          why == nullptr);
    CHECK(!metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Calm, /*in_place=*/false, 1 * GiB, 2 * GiB, &why) &&
          why && std::strcmp(why, "low-host-ram") == 0);
    CHECK(metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Calm, /*in_place=*/true, 1 * GiB, 2 * GiB, &why) &&
          why == nullptr);
    CHECK(metal_aimd_pool_reseed_allowed_calc(true, MetalAimdSignal::Hold, /*in_place=*/false, 2 * GiB, 2 * GiB, &why) &&
          why == nullptr);

    // 2. memory_limit_bytes > 0 strictly clamps metal_aimd_avail_from_vm_calc to min(eff_file, memory_limit)
    //    and NEVER bypasses via reclaimable_bytes (both directly and inside metal_evaluate_aimd_mind_calc).
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t wrec_16g = 12124 * MiB;
    const MetalVmSample calm_vm{7500 * MiB, 1500 * MiB, 5500 * MiB, 0, true, kMetalVmPressureNormal, 0};
    const MetalPendingFreeSnapshot no_pending{};

    const auto unlimited = metal_aimd_avail_from_vm_calc(
        800 * MiB, total_16g, wrec_16g, calm_vm, no_pending, MetalAimdSignal::Calm, /*memory_limit=*/0);
    CHECK(unlimited.has_value() && *unlimited == 5500 * MiB);

    const auto limited_hi = metal_aimd_avail_from_vm_calc(
        800 * MiB, total_16g, wrec_16g, calm_vm, no_pending, MetalAimdSignal::Calm, /*memory_limit=*/4 * GiB);
    CHECK(limited_hi.has_value() && *limited_hi == 800 * MiB);

    const auto limited_lo = metal_aimd_avail_from_vm_calc(
        800 * MiB, total_16g, wrec_16g, calm_vm, no_pending, MetalAimdSignal::Calm, /*memory_limit=*/500 * MiB);
    CHECK(limited_lo.has_value() && *limited_lo == 500 * MiB);

    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(total_16g, wrec_16g);
    MetalAimdState st{true, env16.start_cap_bytes, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0};
    MetalAimdMindInput mind{};
    mind.env = env16;
    mind.free_vram_bytes = 4 * GiB;
    mind.reserve_bytes = size_t(256) * MiB;
    mind.total_ram_bytes = total_16g;
    mind.rec_wset_bytes = wrec_16g;
    mind.vm = calm_vm;
    mind.file_backed_avail_bytes = 800 * MiB;
    mind.held_cache_bytes = size_t(3000) * MiB;
    mind.metal_allocated_bytes = size_t(5000) * MiB;
    mind.memory_limit_bytes = 4 * GiB;
    mind.now_ms = 10000;
    const auto rlim = metal_evaluate_aimd_mind_calc(st, mind);
    CHECK(rlim.avail_aimd_bytes.has_value() && *rlim.avail_aimd_bytes == 800 * MiB);
    // Host target = 800 + 3000 - 1536 = 2264 MiB < 3000 MiB -> shrinks cleanly to respect memory_limit!
    CHECK(rlim.action == MetalMindAction::Shrink && rlim.target_bytes == size_t(2264) * MiB);

    // 3. Non-evictable cache (evictable_cache == 0, e.g. planar_q6_n8 on >24G) relaxes KV admission to calm_cap - ext.
    const MetalAimdEnvelope env32 = metal_aimd_envelope_calc(32 * GiB, 24 * GiB);
    const size_t retreated_cap = size_t(14) * GiB;
    CHECK(metal_aimd_kv_admission_cap_calc(env32, retreated_cap, 0, /*evictable_cache=*/0) == env32.calm_cap_bytes);
    CHECK(metal_aimd_kv_admission_cap_calc(env32, retreated_cap, size_t(1) * GiB, /*evictable_cache=*/0) ==
          env32.calm_cap_bytes - size_t(1) * GiB);
}

void test_aimd_double_external_hog_md_recovery_and_circuit_breaker() {
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 0);

    // 1. Mixed-signal double external MD sequences (proc_fp_growing == false):
    //    (a) Mild(mild_dynamic) + Severe -> preserves pre-hog ssthresh & fast 2-sample AI; 3rd Mild latches cap.
    {
        const size_t start_cap = size_t(10200) * MiB;
        MetalAimdState st{true, start_cap, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        MetalAimdStepInput mild{};
        mild.env = env16;
        mild.signal = MetalAimdSignal::Mild;
        mild.mild_dynamic = true;
        mild.proc_fp_growing = false;
        mild.eff_proc_fp = start_cap - size_t(256) * MiB;
        mild.avail_aimd_bytes = 3 * GiB;
        mild.now_ms = 10000;
        const auto r1 = metal_aimd_step_calc(st, mild);
        CHECK(r1.cap_decreased && std::strcmp(r1.reason, "aimd-mild-md") == 0);
        CHECK(st.md_streak == 1 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
        const size_t cap1 = st.cap_bytes;

        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.heavy_severe = false;
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = cap1;
        sev.avail_aimd_bytes = 2 * GiB;
        sev.now_ms = 20000; // +10s clears Severe refractory
        const auto r2 = metal_aimd_step_calc(st, sev);
        CHECK(r2.cap_decreased && std::strcmp(r2.reason, "aimd-severe") == 0);
        CHECK(st.md_streak == 2 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
        CHECK(st.backoff_until_ms == 60000); // 20000 + 40000
        const size_t cap2 = st.cap_bytes;

        // Copy recovers via fast 2-sample AI immediately after 40s backoff (no +60s reprobe penalty).
        {
            MetalAimdState st_fast = st;
            MetalAimdStepInput calm{};
            calm.env = env16;
            calm.signal = MetalAimdSignal::Calm;
            calm.eff_proc_fp = cap2 - size_t(256) * MiB;
            calm.avail_aimd_bytes = 6 * GiB;
            calm.sample_spacing_ms = 5000;
            calm.now_ms = 60000;
            CHECK(!metal_aimd_step_calc(st_fast, calm).cap_changed && st_fast.calm_streak == 1);
            calm.now_ms = 65000;
            const auto rai = metal_aimd_step_calc(st_fast, calm);
            CHECK(rai.cap_increased && std::strcmp(rai.reason, "aimd-ai") == 0);
            CHECK(st_fast.cap_bytes == cap2 + env16.ai_step_bytes && st_fast.md_streak == 0 &&
                  !st_fast.streak_self_caused);
        }

        // 3rd external MD (Mild) latches ssthresh == cap_bytes.
        mild.eff_proc_fp = cap2;
        mild.now_ms = 30000; // +10s clears Mild refractory
        const auto r3 = metal_aimd_step_calc(st, mild);
        CHECK(r3.cap_decreased && st.md_streak == 3 && !st.streak_self_caused);
        CHECK(st.ssthresh_bytes == st.cap_bytes && st.cap_bytes < cap2);
    }

    //    (b) Severe + Emergency -> preserves pre-hog ssthresh & fast 2-sample AI;
    //        3rd Emergency latches cap + 256 MiB, while 3rd Severe latches cap.
    {
        const size_t start_cap = size_t(10500) * MiB;
        MetalAimdState st{true, start_cap, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.heavy_severe = false;
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = start_cap - size_t(256) * MiB;
        sev.avail_aimd_bytes = 2 * GiB;
        sev.now_ms = 10000;
        const auto r1 = metal_aimd_step_calc(st, sev);
        CHECK(r1.cap_decreased && st.md_streak == 1 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
        const size_t cap1 = st.cap_bytes;

        MetalAimdStepInput emg{};
        emg.env = env16;
        emg.signal = MetalAimdSignal::Emergency;
        emg.proc_fp_growing = false;
        emg.eff_proc_fp = cap1;
        emg.avail_aimd_bytes = 512 * MiB;
        emg.now_ms = 11000; // Emergency bypasses refractory
        const auto r2 = metal_aimd_step_calc(st, emg);
        CHECK(r2.cap_decreased && std::strcmp(r2.reason, "aimd-emergency") == 0);
        CHECK(st.md_streak == 2 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
        CHECK(st.backoff_until_ms == 71000); // 11000 + 60000
        const size_t cap2 = st.cap_bytes;

        // Fast 2-sample AI recovery on copy right after 60s backoff.
        {
            MetalAimdState st_fast = st;
            MetalAimdStepInput calm{};
            calm.env = env16;
            calm.signal = MetalAimdSignal::Calm;
            calm.eff_proc_fp = cap2 - size_t(256) * MiB;
            calm.avail_aimd_bytes = 6 * GiB;
            calm.sample_spacing_ms = 5000;
            calm.now_ms = 71000;
            CHECK(!metal_aimd_step_calc(st_fast, calm).cap_changed);
            calm.now_ms = 76000;
            const auto rai = metal_aimd_step_calc(st_fast, calm);
            CHECK(rai.cap_increased && std::strcmp(rai.reason, "aimd-ai") == 0);
            CHECK(st_fast.cap_bytes == cap2 + env16.ai_step_bytes && st_fast.md_streak == 0 &&
                  !st_fast.streak_self_caused);
        }

        // Branch 1: 3rd external MD is Emergency -> circuit breaker latches ssthresh = cap + 256 MiB.
        {
            MetalAimdState st_e3 = st;
            emg.eff_proc_fp = cap2;
            emg.now_ms = 12000;
            const auto r3 = metal_aimd_step_calc(st_e3, emg);
            CHECK(r3.cap_decreased && st_e3.md_streak == 3 && !st_e3.streak_self_caused);
            CHECK(st_e3.ssthresh_bytes == st_e3.cap_bytes + size_t(256) * MiB);
        }

        // Branch 2: 3rd external MD is Severe -> circuit breaker latches ssthresh = cap.
        {
            MetalAimdState st_s3 = st;
            sev.eff_proc_fp = cap2;
            sev.now_ms = 21000; // +10s clears Severe refractory
            const auto r3 = metal_aimd_step_calc(st_s3, sev);
            CHECK(r3.cap_decreased && st_s3.md_streak == 3 && !st_s3.streak_self_caused);
            CHECK(st_s3.ssthresh_bytes == st_s3.cap_bytes);
        }
    }

    // 2. Self-caused streak propagation & clean reset on AI/reprobe:
    //    - 1st MD with proc_fp_growing == true latches ssthresh and sets streak_self_caused = true.
    //    - 2nd MD with proc_fp_growing == false STILL latches ssthresh down to new cap_bytes (streak_self_caused stays true).
    //    - Subsequent successful reprobe resets streak_self_caused = false so a future external MD starts fresh!
    {
        const size_t start_cap = size_t(10000) * MiB;
        MetalAimdState st{true, start_cap, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.heavy_severe = false;
        sev.proc_fp_growing = true;
        sev.eff_proc_fp = start_cap;
        sev.avail_aimd_bytes = 2 * GiB;
        sev.now_ms = 10000;
        const auto r1 = metal_aimd_step_calc(st, sev);
        CHECK(r1.cap_decreased && st.md_streak == 1 && st.streak_self_caused);
        CHECK(st.ssthresh_bytes == st.cap_bytes);
        const size_t cap1 = st.cap_bytes;

        // 2nd MD has proc_fp_growing == false, yet inherits streak_self_caused == true -> MUST latch down to cap2!
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = cap1;
        sev.now_ms = 20000;
        const auto r2 = metal_aimd_step_calc(st, sev);
        CHECK(r2.cap_decreased && st.md_streak == 2 && st.streak_self_caused);
        CHECK(st.ssthresh_bytes == st.cap_bytes && st.cap_bytes < cap1);
        CHECK(st.backoff_until_ms == 60000);
        const size_t cap2 = st.cap_bytes;

        // Successful reprobe (at backoff + 60s = 120000, 4 spaced Calm samples) resets md_streak & streak_self_caused.
        MetalAimdStepInput calm{};
        calm.env = env16;
        calm.signal = MetalAimdSignal::Calm;
        calm.eff_proc_fp = cap2 - size_t(256) * MiB;
        calm.avail_aimd_bytes = 6 * GiB;
        calm.sample_spacing_ms = 5000;
        for (int s = 0; s < 3; ++s) {
            calm.now_ms = 120000 + uint64_t(s) * 5000;
            CHECK(!metal_aimd_step_calc(st, calm).cap_changed);
        }
        calm.now_ms = 135000;
        const auto rp = metal_aimd_step_calc(st, calm);
        CHECK(rp.cap_increased && std::strcmp(rp.reason, "aimd-reprobe") == 0);
        CHECK(st.md_streak == 0 && !st.streak_self_caused);

        // Fresh external MD after reset preserves pre-MD cap in ssthresh (does NOT latch down to new cap).
        st.cap_bytes = size_t(9600) * MiB;
        st.ssthresh_bytes = env16.calm_cap_bytes;
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = size_t(9600) * MiB;
        sev.now_ms = 200000;
        const auto r_fresh = metal_aimd_step_calc(st, sev);
        CHECK(r_fresh.cap_decreased && st.md_streak == 1 && !st.streak_self_caused);
        CHECK(st.ssthresh_bytes == size_t(9600) * MiB && st.cap_bytes < st.ssthresh_bytes);

        // Reverse order: external MD #1 (proc_fp_growing == false) preserves pre-hog ssthresh,
        // then non-refractory self-caused MD #2 (proc_fp_growing == true) immediately latches ssthresh
        // (cap_bytes for Severe, cap_bytes + 256 MiB for Emergency) and sets streak_self_caused = true.
        const size_t rev_start = size_t(10000) * MiB;
        MetalAimdState st_rev{true, rev_start, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = rev_start;
        sev.now_ms = 300000;
        const auto rr1 = metal_aimd_step_calc(st_rev, sev);
        CHECK(rr1.cap_decreased && st_rev.md_streak == 1 && !st_rev.streak_self_caused);
        CHECK(st_rev.ssthresh_bytes == rev_start && st_rev.cap_bytes < rev_start);
        const size_t rev_cap1 = st_rev.cap_bytes;

        // Branch A: non-refractory self-caused Severe MD #2 latches ssthresh = cap_bytes.
        {
            MetalAimdState st_rev_sev = st_rev;
            sev.proc_fp_growing = true;
            sev.eff_proc_fp = rev_cap1;
            sev.now_ms = 310000; // +10s clears Severe refractory
            const auto rr2s = metal_aimd_step_calc(st_rev_sev, sev);
            CHECK(rr2s.cap_decreased && st_rev_sev.md_streak == 2 && st_rev_sev.streak_self_caused);
            CHECK(st_rev_sev.ssthresh_bytes == st_rev_sev.cap_bytes && st_rev_sev.cap_bytes < rev_cap1);
        }

        // Branch B: self-caused Emergency MD #2 latches ssthresh = cap_bytes + 256 MiB.
        {
            MetalAimdState st_rev_emg = st_rev;
            MetalAimdStepInput emg{};
            emg.env = env16;
            emg.signal = MetalAimdSignal::Emergency;
            emg.proc_fp_growing = true;
            emg.eff_proc_fp = rev_cap1;
            emg.avail_aimd_bytes = 512 * MiB;
            emg.now_ms = 301000; // Emergency bypasses refractory
            const auto rr2e = metal_aimd_step_calc(st_rev_emg, emg);
            CHECK(rr2e.cap_decreased && st_rev_emg.md_streak == 2 && st_rev_emg.streak_self_caused);
            CHECK(st_rev_emg.ssthresh_bytes == st_rev_emg.cap_bytes + size_t(256) * MiB);
            CHECK(st_rev_emg.ssthresh_bytes < rev_start);
        }
    }

    // 3. Refractory immunity: after a 1st external MD (streak_self_caused == false), refractory-suppressed
    //    Severe and Mild events with proc_fp_growing == true MUST NOT mutate ssthresh or streak_self_caused!
    {
        const size_t start_cap = size_t(9600) * MiB;
        MetalAimdState st{true, start_cap, env16.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

        MetalAimdStepInput sev{};
        sev.env = env16;
        sev.signal = MetalAimdSignal::Severe;
        sev.heavy_severe = true;
        sev.proc_fp_growing = false;
        sev.eff_proc_fp = start_cap;
        sev.avail_aimd_bytes = 512 * MiB;
        sev.now_ms = 100000;
        const auto r1 = metal_aimd_step_calc(st, sev);
        CHECK(r1.cap_decreased && st.md_streak == 1 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
        const size_t cap1 = st.cap_bytes;

        // Refractory-suppressed heavy Severe with proc_fp_growing == true at +2s (< 5s).
        MetalAimdStepInput ref_sev = sev;
        ref_sev.proc_fp_growing = true;
        ref_sev.eff_proc_fp = cap1;
        ref_sev.now_ms = 102000;
        const auto rr1 = metal_aimd_step_calc(st, ref_sev);
        CHECK(!rr1.cap_changed && std::strcmp(rr1.reason, "aimd-md-refractory") == 0);
        CHECK(st.md_streak == 1 && !st.streak_self_caused && st.ssthresh_bytes == start_cap && st.cap_bytes == cap1);

        // Refractory-suppressed dynamic Mild with proc_fp_growing == true at +4s (< 10s).
        MetalAimdStepInput ref_mild{};
        ref_mild.env = env16;
        ref_mild.signal = MetalAimdSignal::Mild;
        ref_mild.mild_dynamic = true;
        ref_mild.proc_fp_growing = true;
        ref_mild.eff_proc_fp = cap1;
        ref_mild.avail_aimd_bytes = 2 * GiB;
        ref_mild.now_ms = 104000;
        const auto rr2 = metal_aimd_step_calc(st, ref_mild);
        CHECK(!rr2.cap_changed && std::strcmp(rr2.reason, "aimd-md-refractory") == 0);
        CHECK(st.md_streak == 1 && !st.streak_self_caused && st.ssthresh_bytes == start_cap && st.cap_bytes == cap1);

        // After 5s heavy refractory expires, 2nd external MD STILL preserves start_cap in ssthresh!
        sev.eff_proc_fp = cap1;
        sev.now_ms = 105000;
        const auto r2 = metal_aimd_step_calc(st, sev);
        CHECK(r2.cap_decreased && st.md_streak == 2 && !st.streak_self_caused && st.ssthresh_bytes == start_cap);
    }

    // 4. 8G..64G envelope continuity (strict monotonicity, no step cliff) + 24G busy-desktop boot_wc_bound clamp.
    {
        const uint64_t ram_tiers_gib[] = {8, 16, 18, 24, 32, 36, 48, 64};
        size_t prev_calm = 0;
        size_t prev_start = 0;
        size_t prev_floor = 0;
        for (uint64_t gib : ram_tiers_gib) {
            const MetalAimdEnvelope env = metal_aimd_envelope_calc(gib * GiB, 0);
            CHECK(env.safe_floor_bytes > prev_floor);
            CHECK(env.start_cap_bytes > prev_start);
            CHECK(env.calm_cap_bytes > prev_calm);
            CHECK(env.safe_floor_bytes < env.start_cap_bytes && env.start_cap_bytes < env.calm_cap_bytes);
            if (prev_calm > 0) {
                // Verify smooth scaling without a downward or >2.5x discontinuous cliff across adjacent tiers.
                CHECK(env.calm_cap_bytes <= prev_calm * 25 / 10);
                CHECK(env.start_cap_bytes <= prev_start * 30 / 10);
            }
            prev_calm = env.calm_cap_bytes;
            prev_start = env.start_cap_bytes;
            prev_floor = env.safe_floor_bytes;
        }

        // 24 GiB busy-desktop boot_wc_bound = 78%(24G) - boot_os_wc clamps init_cap below clean start_cap (>= floor).
        const uint64_t ram24 = 24 * GiB;
        const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(ram24, 0);
        const uint64_t busy_os_wc = 9000 * MiB; // 78%(24G) = 19169 MiB -> bound = 10169 MiB < start (~14093 MiB)
        const size_t init24_busy =
            metal_aimd_initial_cap_calc(env24, size_t(3072) * MiB, 14 * GiB, ram24, busy_os_wc);
        const size_t expected_24_bound = size_t(metal_pct_u64(ram24, 78) - busy_os_wc);
        CHECK(init24_busy == expected_24_bound);
        CHECK(init24_busy < env24.start_cap_bytes && init24_busy >= env24.safe_floor_bytes);

        // Extreme busy 24G desktop never drops below safe_floor.
        const size_t init24_extreme =
            metal_aimd_initial_cap_calc(env24, size_t(3072) * MiB, 14 * GiB, ram24, 15000 * MiB);
        CHECK(init24_extreme == env24.safe_floor_bytes);
    }

    // 5. High static historical swap (6 GiB and 8 GiB, dso == 0, dsw_u == 0, wc < 70%) classifies Calm
    //    with zero false MD/shrink and allows normal 2-sample AI recovery.
    {
        constexpr uint64_t total_16g = 16 * GiB;
        constexpr uint64_t wrec_16g = 12124 * MiB;
        const MetalAimdEnvelope env = metal_aimd_envelope_calc(total_16g, wrec_16g);
        const size_t non_cache = size_t(3000) * MiB;

        for (uint64_t static_swap : {6 * GiB, 8 * GiB}) {
            for (uint32_t pressure : {kMetalVmPressureNormal, kMetalVmPressureWarn}) {
                const size_t start_cap = size_t(8000) * MiB;
                const size_t held = start_cap - non_cache - size_t(256) * MiB;
                MetalAimdState st{true, start_cap, env.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};

                MetalVmSample vm{};
                vm.valid = true;
                vm.wired_bytes = 8000 * MiB;
                vm.compressor_bytes = 2000 * MiB; // wc = 10000 / 16384 = 61.0% < 70%
                vm.reclaimable_bytes = 5500 * MiB;
                vm.swap_used_bytes = static_swap;
                vm.pressure_level = pressure;
                vm.swapout_bytes = 500 * MiB;
                vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
                vm.proc_phys_footprint_valid = true;
                vm.compressions_bytes = 1000 * MiB;
                vm.decompressions_bytes = 500 * MiB;

                MetalAimdMindInput mind{};
                mind.env = env;
                mind.free_vram_bytes = size_t(wrec_16g) - (non_cache + held);
                mind.reserve_bytes = size_t(256) * MiB;
                mind.total_ram_bytes = total_16g;
                mind.rec_wset_bytes = wrec_16g;
                mind.vm = vm;
                mind.file_backed_avail_bytes = 3500 * MiB;
                mind.prev_swapout_bytes = vm.swapout_bytes;
                mind.swapout_window_base_bytes = vm.swapout_bytes;
                mind.prev_swap_used_bytes = static_swap;
                mind.swap_used_window_base_bytes = static_swap;
                mind.swapout_win_start_ms = 5000;
                mind.prev_comp_ops_bytes = vm.compressions_bytes;
                mind.prev_decomp_ops_bytes = vm.decompressions_bytes;
                mind.prev_comp_pool_bytes = vm.compressor_bytes;
                mind.held_cache_bytes = held;
                mind.metal_allocated_bytes = non_cache + held;
                mind.allow_grow = true;
                mind.mid_gen = false;
                mind.sample_spacing_ms = 5000;

                // Sample 1 -> Calm confirm, zero MD/shrink.
                mind.now_ms = 10000;
                mind.rate_anchor_ms = 5000;
                const auto r1 = metal_evaluate_aimd_mind_calc(st, mind);
                CHECK(r1.signal == MetalAimdSignal::Calm && r1.action == MetalMindAction::None);
                CHECK(!r1.step.cap_decreased && st.cap_bytes == start_cap);

                // Sample 2 (+5s) -> normal AI recovery (+384 MiB) and Grow!
                mind.now_ms = 15000;
                mind.rate_anchor_ms = 10000;
                const auto r2 = metal_evaluate_aimd_mind_calc(st, mind);
                CHECK(r2.signal == MetalAimdSignal::Calm && r2.step.cap_increased &&
                      std::strcmp(r2.step.reason, "aimd-ai") == 0);
                CHECK(st.cap_bytes == start_cap + env.ai_step_bytes && r2.action == MetalMindAction::Grow);
            }
        }
    }
}

void test_aimd_flat_prefill_effective_cap() {
    constexpr size_t kAimdStart16 = size_t(8614) * MiB;
    constexpr size_t kSmallCap16 = size_t(7864) * MiB;
    constexpr size_t kExpectedFlatCap16 = kSmallCap16 + kMetalAimdFlatPrefillExtraBytes; // 8120 MiB
    constexpr size_t kRetreatedCap = size_t(7000) * MiB;

    static_assert(kMetalAimdFlatPrefillExtraBytes == (size_t(256) << 20),
                  "flat-prefill AIMD cap extra must be 256 MiB");
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, false) == kAimdStart16);
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, true) == kExpectedFlatCap16);
    static_assert(metal_aimd_effective_cap_calc(kRetreatedCap, kSmallCap16, true) == kRetreatedCap);
    static_assert(metal_aimd_effective_cap_calc(SIZE_MAX, kSmallCap16, true) == SIZE_MAX);
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, SIZE_MAX, true) == kAimdStart16);

    // Runtime checks + saturation near SIZE_MAX.
    CHECK(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, false) == kAimdStart16);
    CHECK(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, true) == size_t(8120) * MiB);
    CHECK(metal_aimd_effective_cap_calc(kRetreatedCap, kSmallCap16, true) == kRetreatedCap);
    CHECK(metal_aimd_effective_cap_calc(SIZE_MAX, kSmallCap16, true) == SIZE_MAX);
    CHECK(metal_aimd_effective_cap_calc(kAimdStart16, SIZE_MAX, true) == kAimdStart16);
    CHECK(metal_aimd_effective_cap_calc(kAimdStart16, SIZE_MAX - MiB, true) == kAimdStart16);

    // Two-layer KV admission interaction under active prompt prefill (4K..200K / flat prefill) on 16 GiB:
    // - held_cache_bytes > 0 enforces temporary prefill cap (8120 MiB) so experts evict before prompt/KV growth.
    // - held_cache_bytes == 0 still relaxes to calm_cap_bytes so KV growth does not hit spurious KvFull.
    const MetalAimdEnvelope env16 = metal_aimd_envelope_calc(16 * GiB, 12124 * MiB);
    const size_t active_cap = metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, /*prompt_prefill_active=*/true);
    CHECK(active_cap == size_t(8120) * MiB);
    CHECK(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, /*prompt_prefill_active=*/false) == kAimdStart16);
    CHECK(metal_aimd_kv_admission_cap_calc(env16, active_cap, /*ext=*/0, /*held_cache=*/size_t(2048) * MiB) ==
          active_cap);
    CHECK(metal_aimd_kv_admission_cap_calc(env16, active_cap, /*ext=*/0, /*held_cache=*/0) ==
          env16.calm_cap_bytes);
    CHECK(metal_aimd_kv_admission_cap_calc(env16, active_cap, /*ext=*/size_t(512) * MiB, /*held_cache=*/size_t(2048) * MiB) ==
          active_cap - size_t(512) * MiB);
}

void test_auto_pool_plan_and_planned_pool_bytes() {
    constexpr uint64_t kRam16 = 16 * GiB;
    constexpr uint64_t kRam18 = 18 * GiB;
    constexpr uint64_t kRam24 = 24 * GiB;
    constexpr uint64_t kRam32 = 32 * GiB;
    constexpr size_t kSlot1M = size_t(1) * MiB;

    // Compile-time constexpr sanity checks for both pure policy helpers.
    constexpr MetalAutoPoolPlan kM5Auto = metal_auto_pool_plan_calc(
        /*metal_balanced=*/true, /*tier_pool_uncached_512=*/true,
        /*opt_pool_uncached=*/false, /*opt_pool_uncached_explicit=*/false,
        /*pool_uncached_already=*/false, /*opt_lock_experts=*/false,
        /*opt_ram_experts_mib=*/-2, kRam16, /*budget_bytes=*/size_t(2) * GiB,
        /*has_uncached_io=*/true);
    static_assert(kM5Auto.enable_uncached && kM5Auto.auto_ram_experts_mib == 512 && kM5Auto.auto_512_active);
    static_assert(metal_planned_pool_bytes_calc(
                      false, 0, true, true, false, false, false, false, -2, kRam16, kSlot1M, true) ==
                  size_t(512) * MiB);

    // 1. apple10-m5-16g 0-env auto: activates 512 MiB uncached pool and reserves exact 512 MiB before fill.
    {
        const MetalAutoPoolPlan p = metal_auto_pool_plan_calc(
            true, true, false, false, false, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(p.enable_uncached && p.auto_ram_experts_mib == 512 && p.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, kRam16, 0, true) ==
              size_t(512) * MiB);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, kRam16, kSlot1M, true) ==
              size_t(512) * MiB);
        // Once pool_ is allocated (pool_ != nullptr or pool_bytes_ > 0), planned bytes MUST drop to 0.
        CHECK(metal_planned_pool_bytes_calc(true, 0, true, true, false, false, false, false, -2, kRam16, kSlot1M, true) == 0);
        CHECK(metal_planned_pool_bytes_calc(false, size_t(512) * MiB, true, true, false, false, false, false, -2, kRam16, kSlot1M, true) == 0);
    }

    // 2. Atomic rollback (tier_pool_uncached_512=false: STRATA_METAL_AUTOTUNE=0, M4 16G, Muse-Glimmer):
    //    preserves exact cb15eb418 baseline {false, 512, false} and 128 MiB planned pool.
    {
        const MetalAutoPoolPlan p = metal_auto_pool_plan_calc(
            true, false, false, false, false, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(!p.enable_uncached && p.auto_ram_experts_mib == 512 && !p.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, false, -2, kRam16, kSlot1M, true) ==
              size_t(128) * MiB);
    }

    // 3. Explicit --no-pool-uncached / STRATA_POOL_UNCACHED=0 (explicit=true, opt=false) overrides tier default.
    {
        const MetalAutoPoolPlan p = metal_auto_pool_plan_calc(
            true, true, false, true, false, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(!p.enable_uncached && p.auto_ram_experts_mib == 512 && !p.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, true, false, false, -2, kRam16, kSlot1M, true) ==
              size_t(128) * MiB);
    }

    // 4. Explicit --pool-uncached / STRATA_POOL_UNCACHED=1 (explicit=true, opt=true, ram=-2) preserves
    //    legacy 256 MiB uncached auto budget (and programmatic opt=true / pool_uncached_already=true does too).
    for (bool explicit_flag : {true, false}) {
        const MetalAutoPoolPlan p = metal_auto_pool_plan_calc(
            true, true, true, explicit_flag, false, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(p.enable_uncached && p.auto_ram_experts_mib == 256 && !p.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, true, explicit_flag, false, false, -2, kRam16, kSlot1M, true) ==
              size_t(256) * MiB);
    }
    {
        const MetalAutoPoolPlan p_already = metal_auto_pool_plan_calc(
            true, true, false, false, true, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(p_already.enable_uncached && p_already.auto_ram_experts_mib == 256 && !p_already.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, true, false, -2, kRam16, kSlot1M, true) ==
              size_t(256) * MiB);
    }

    // 5. Explicit --ram-experts-mib overrides: -1 (pure mmap), 0, 512 (cached), 1024 + --pool-uncached.
    {
        const MetalAutoPoolPlan p_m1 = metal_auto_pool_plan_calc(
            true, true, false, false, false, false, -1, kRam16, size_t(2) * GiB, true);
        CHECK(!p_m1.auto_512_active && !p_m1.enable_uncached);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -1, kRam16, kSlot1M, true) == 0);

        const MetalAutoPoolPlan p_0 = metal_auto_pool_plan_calc(
            true, true, false, false, false, false, 0, kRam16, size_t(2) * GiB, true);
        CHECK(!p_0.auto_512_active);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, 0, kRam16, kSlot1M, true) == 0);

        // Explicit --ram-experts-mib 1024 + explicit --pool-uncached -> planned 1024 MiB.
        const MetalAutoPoolPlan p_1024u = metal_auto_pool_plan_calc(
            true, true, true, true, false, false, 1024, kRam16, size_t(2) * GiB, true);
        CHECK(!p_1024u.auto_512_active && p_1024u.enable_uncached);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, true, true, false, false, 1024, kRam16, kSlot1M, true) ==
              size_t(1024) * MiB);

        // Explicit --ram-experts-mib 512 without --pool-uncached -> planned 128 MiB, auto_512_active=false.
        const MetalAutoPoolPlan p_512c = metal_auto_pool_plan_calc(
            true, true, false, false, false, false, 512, kRam16, size_t(2) * GiB, true);
        CHECK(!p_512c.auto_512_active && !p_512c.enable_uncached);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, 512, kRam16, kSlot1M, true) ==
              size_t(128) * MiB);

        // Explicit --ram-experts-mib 512 with --lock-experts -> full 512 MiB planned.
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, true, 512, kRam16, kSlot1M, true) ==
              size_t(512) * MiB);
    }

    // 6. Gating guards: !metal_balanced, lock_experts=true, has_uncached_io=false, and non-<=16GiB RAM
    //    all keep auto_512_active=false and preserve exact cb15eb418 baseline values.
    {
        // !metal_balanced
        const MetalAutoPoolPlan p_unbal = metal_auto_pool_plan_calc(
            false, true, false, false, false, false, -2, kRam16, size_t(2) * GiB, true);
        CHECK(!p_unbal.auto_512_active && !p_unbal.enable_uncached && p_unbal.auto_ram_experts_mib == 512);
        CHECK(metal_planned_pool_bytes_calc(false, 0, false, true, false, false, false, false, -2, kRam16, kSlot1M, true) ==
              size_t(128) * MiB);

        // lock_experts=true
        const MetalAutoPoolPlan p_lock = metal_auto_pool_plan_calc(
            true, true, false, false, false, true, -2, kRam16, size_t(2) * GiB, true);
        CHECK(!p_lock.auto_512_active && !p_lock.enable_uncached && p_lock.auto_ram_experts_mib == 512);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, true, -2, kRam16, kSlot1M, true) ==
              size_t(128) * MiB);

        // has_uncached_io=false
        const MetalAutoPoolPlan p_noio = metal_auto_pool_plan_calc(
            true, true, false, false, false, false, -2, kRam16, size_t(2) * GiB, false);
        CHECK(!p_noio.auto_512_active && !p_noio.enable_uncached && p_noio.auto_ram_experts_mib == 512);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, kRam16, kSlot1M, false) ==
              size_t(128) * MiB);

        // > 16 GiB RAM (16 GiB + 1, 18 GiB, 24 GiB) -> <= 24 GiB legacy branch (512..1024 MiB, planned 256 MiB)
        for (uint64_t ram : {kRam16 + 1, kRam18, kRam24}) {
            const MetalAutoPoolPlan p_hi = metal_auto_pool_plan_calc(
                true, true, false, false, false, false, -2, ram, size_t(4) * GiB, true);
            CHECK(!p_hi.auto_512_active && !p_hi.enable_uncached && p_hi.auto_ram_experts_mib == 1024);
            const MetalAutoPoolPlan p_lo = metal_auto_pool_plan_calc(
                true, true, false, false, false, false, -2, ram, size_t(0), true);
            CHECK(!p_lo.auto_512_active && !p_lo.enable_uncached && p_lo.auto_ram_experts_mib == 512);
            const MetalAutoPoolPlan p_unc = metal_auto_pool_plan_calc(
                true, true, true, true, false, false, -2, ram, size_t(4) * GiB, true);
            CHECK(!p_unc.auto_512_active && p_unc.enable_uncached && p_unc.auto_ram_experts_mib == 512);
            CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, ram, kSlot1M, true) ==
                  size_t(256) * MiB);
            CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, true, true, false, false, -2, ram, kSlot1M, true) ==
                  size_t(512) * MiB);
        }

        // > 24 GiB (32 GiB) and unknown (0) RAM -> legacy >= 1024 MiB auto, planned 256 MiB (!uncached) / 512 MiB (uncached)
        for (uint64_t ram : {kRam32, uint64_t(0)}) {
            const MetalAutoPoolPlan p_big = metal_auto_pool_plan_calc(
                true, true, false, false, false, false, -2, ram, size_t(4) * GiB, true);
            CHECK(!p_big.auto_512_active && !p_big.enable_uncached && p_big.auto_ram_experts_mib == 4096);
            const MetalAutoPoolPlan p_big_min = metal_auto_pool_plan_calc(
                true, true, false, false, false, false, -2, ram, size_t(0), true);
            CHECK(!p_big_min.auto_512_active && p_big_min.auto_ram_experts_mib == 1024);
            CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, ram, kSlot1M, true) ==
                  size_t(256) * MiB);
            CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, true, true, false, false, -2, ram, kSlot1M, true) ==
                  size_t(512) * MiB);
        }
    }

    // 7. 64-slot floor and overflow-safety boundary checks.
    {
        // slot_max = 4 MiB -> 64 * 4 = 256 MiB lifts 128 MiB (!uncached 512 MiB) want to 256 MiB.
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, false, -2, kRam16, size_t(4) * MiB, true) ==
              size_t(256) * MiB);
        // slot_max = 16 MiB -> 64 * 16 = 1024 MiB clamps to full = 512 MiB (both legacy cached and auto-512 uncached).
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, false, -2, kRam16, size_t(16) * MiB, true) ==
              size_t(512) * MiB);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, kRam16, size_t(16) * MiB, true) ==
              size_t(512) * MiB);
        // Overflow-safe slot_max (> SIZE_MAX / 64) clamps cleanly to full without wrapping.
        const size_t huge_slot = (SIZE_MAX / 64) + 1;
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, false, -2, kRam16, huge_slot, true) ==
              size_t(512) * MiB);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, true, false, false, false, false, -2, kRam16, huge_slot, true) ==
              size_t(512) * MiB);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, false, 512, kRam16, huge_slot, true) ==
              size_t(512) * MiB);
        // Overflow-safe huge explicit --ram-experts-mib saturates to SIZE_MAX cleanly.
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, true, true, false, false,
                                            std::numeric_limits<int64_t>::max(), kRam16, kSlot1M, true) == SIZE_MAX);
        CHECK(metal_planned_pool_bytes_calc(false, 0, true, false, false, false, false, true,
                                            std::numeric_limits<int64_t>::max(), kRam16, kSlot1M, true) == SIZE_MAX);
    }
}

void test_aimd_predict_partial_cache_pending_and_cap_room() {
    // Compile-time constexpr checks on constants, pending-runtime calculation, and cap-room arithmetic.
    static_assert(kMetalPredictPendingScratchKvBytes == (size_t(768) << 20));
    static_assert(kMetalPredictPendingStageFallbackBytes == (size_t(330) << 20));
    static_assert(kMetalPredictPendingDrafterBytes == (size_t(256) << 20));
    static_assert(metal_predict_partial_cache_pending_bytes_calc(false, false, 0, true) ==
                  size_t(768 + 330 + 256) * MiB);
    static_assert(metal_predict_partial_cache_pending_bytes_calc(false, false, size_t(200) * MiB, false) ==
                  size_t(768 + 200) * MiB);
    static_assert(metal_predict_partial_cache_pending_bytes_calc(true, true, size_t(200) * MiB, false) == 0);
    static_assert(metal_predict_partial_cache_pending_bytes_calc(false, false, SIZE_MAX, true) == SIZE_MAX);
    static_assert(metal_predict_partial_cache_cap_room_calc(SIZE_MAX, size_t(4096) * MiB, 0,
                                                            size_t(1354) * MiB) == SIZE_MAX);
    static_assert(metal_predict_partial_cache_cap_room_calc(size_t(14090) * MiB, size_t(4000) * MiB, 0,
                                                            size_t(1354) * MiB) == size_t(8736) * MiB);
    static_assert(metal_predict_partial_cache_cap_room_calc(size_t(14090) * MiB, size_t(12000) * MiB,
                                                            size_t(8000) * MiB, 0) == size_t(10090) * MiB);
    static_assert(metal_predict_partial_cache_cap_room_calc(size_t(1000) * MiB, size_t(4000) * MiB, 0,
                                                            size_t(1354) * MiB) == 0);
    static_assert(metal_predict_partial_cache_cap_room_calc(size_t(14090) * MiB, size_t(4000) * MiB, 0,
                                                            SIZE_MAX) == 0);

    // 1. <= 18 GiB (0, 16 GiB, exact 18 GiB): metal_predict_partial_cache_aimd_avail_calc stays 100%
    //    byte-identical to baseline (no pending_rt deduction, no post-fill addback).
    for (uint64_t ram : {uint64_t(0), 16 * GiB, 18 * GiB}) {
        const size_t avail_pre = metal_predict_partial_cache_aimd_avail_calc(
            /*free_b=*/size_t(9000) * MiB, /*reserve=*/size_t(256) * MiB,
            /*host_mem=*/8000 * MiB, /*host_reserve=*/size_t(1536) * MiB,
            /*eff_cap=*/size_t(8614) * MiB, /*eff_fp=*/size_t(2600) * MiB,
            /*held=*/0, ram, /*pending_rt=*/size_t(1354) * MiB);
        CHECK(avail_pre == size_t(8614 - 2600) * MiB);
        CHECK(size_t(15000) * MiB > avail_pre);

        const size_t avail_post = metal_predict_partial_cache_aimd_avail_calc(
            /*free_b=*/size_t(7000) * MiB, /*reserve=*/size_t(256) * MiB,
            /*host_mem=*/6000 * MiB, /*host_reserve=*/size_t(1536) * MiB,
            /*eff_cap=*/size_t(8614) * MiB, /*eff_fp=*/size_t(4600) * MiB,
            /*held=*/size_t(2000) * MiB, ram, /*pending_rt=*/0);
        CHECK(avail_post == size_t(8614 - 4600) * MiB);
    }

    // 2. 24 GiB M3 (~14336 MiB start_cap with 18 GiB rec_wset):
    //    - 35B MoE (~11.3..15 GiB experts, ~2.5 GiB dense): deducting pending_rt (1354 MiB) without
    //      double-deducting reserve/ext yields cap_room < all_expert_bytes -> partial=true!
    //    - Small 9B MoE (~3.5 GiB experts, ~1.5 GiB dense): fits comfortably pre-fill AND post-fill -> false.
    {
        const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(24 * GiB, 18 * GiB);
        const size_t pending_early =
            metal_predict_partial_cache_pending_bytes_calc(/*scratch=*/false, /*stage=*/false, 0, /*drafter=*/true);
        CHECK(pending_early == size_t(1354) * MiB);

        const size_t cap_room_35b_early = metal_predict_partial_cache_cap_room_calc(
            env24.start_cap_bytes, size_t(2500) * MiB, /*held=*/0, pending_early);
        CHECK(cap_room_35b_early == env24.start_cap_bytes - size_t(2500 + 1354) * MiB);
        CHECK(size_t(11300) * MiB > cap_room_35b_early);

        // With explicit --vram-reserve-mib 1536 (ext=1280 MiB, eff_cap=start_cap-1280):
        // cap_room deducts ext ONCE (via eff_cap) and does NOT double-deduct reserve (1536 MiB).
        const size_t ext = size_t(1280) * MiB;
        const size_t eff_cap_ext = env24.start_cap_bytes - ext;
        const size_t avail_with_res = metal_predict_partial_cache_aimd_avail_calc(
            /*free_b=*/size_t(15000) * MiB, /*reserve=*/size_t(1536) * MiB,
            /*host_mem=*/15000 * MiB, env24.host_reserve_bytes,
            eff_cap_ext, /*eff_fp=*/size_t(2500) * MiB, /*held=*/0, 24 * GiB, pending_early);
        CHECK(avail_with_res == eff_cap_ext - size_t(2500 + 1354) * MiB);

        // Even at load_shape() before dense weights load (eff_fp ~ 100 MiB, all_expert_bytes ~ GGUF 19 GiB),
        // deducting pending_rt still classifies 35B MoE as partial=true and small 9B MoE as all-cached=false.
        const size_t cap_room_shape = metal_predict_partial_cache_cap_room_calc(
            env24.start_cap_bytes, size_t(100) * MiB, /*held=*/0, pending_early);
        CHECK(size_t(19000) * MiB > cap_room_shape);
        CHECK(size_t(5000) * MiB <= cap_room_shape);

        // Small 9B MoE (3.5 GiB experts, 1.5 GiB dense): fits comfortably pre-fill -> partial=false.
        const size_t cap_room_9b = metal_predict_partial_cache_cap_room_calc(
            env24.start_cap_bytes, size_t(1500) * MiB, /*held=*/0, pending_early);
        CHECK(size_t(3584) * MiB <= cap_room_9b);

        // Post-fill runtime query (e.g. batch_window_rows_cap() after filling 10 GiB all-cached experts):
        // adding held_cache_bytes back to free_b and host_mem and subtracting from eff_fp keeps partial=false!
        const size_t held_10g = size_t(10000) * MiB;
        const size_t avail_24g_post = metal_predict_partial_cache_aimd_avail_calc(
            /*free_b=*/size_t(2000) * MiB, /*reserve=*/size_t(256) * MiB,
            /*host_mem=*/5000 * MiB, env24.host_reserve_bytes,
            env24.start_cap_bytes, /*eff_fp=*/size_t(2500) * MiB + held_10g,
            held_10g, 24 * GiB, /*pending_rt=*/0);
        CHECK(avail_24g_post == size_t(2000) * MiB + held_10g - size_t(256) * MiB);
        CHECK(held_10g <= avail_24g_post);
    }

    // 3. 64 GiB M5 Pro (continuous AIMD envelope ~43.5 GiB start_cap): both pre-fill and post-fill
    //    comfortably exceed 35B MoE expert bytes (~15..19 GiB) -> partial=false; also check SIZE_MAX.
    {
        const MetalAimdEnvelope env64 = metal_aimd_envelope_calc(64 * GiB, 48 * GiB);
        CHECK(env64.start_cap_bytes == size_t(44544) * MiB);
        const size_t pending =
            metal_predict_partial_cache_pending_bytes_calc(false, false, size_t(512) * MiB, true);
        CHECK(pending == size_t(768 + 512 + 256) * MiB);
        const size_t cap_room = metal_predict_partial_cache_cap_room_calc(
            env64.start_cap_bytes, size_t(4000) * MiB, /*held=*/0, pending);
        CHECK(cap_room == env64.start_cap_bytes - size_t(4000 + 1536) * MiB);
        CHECK(size_t(15000) * MiB <= cap_room);
        CHECK(size_t(19000) * MiB <= cap_room);

        // Post-fill 64 GiB 35B MoE (15 GiB experts already resident): stays partial=false.
        const size_t held_15g = size_t(15000) * MiB;
        const size_t avail_64g_post = metal_predict_partial_cache_aimd_avail_calc(
            /*free_b=*/size_t(10000) * MiB, /*reserve=*/size_t(256) * MiB,
            /*host_mem=*/12000 * MiB, env64.host_reserve_bytes,
            env64.start_cap_bytes, /*eff_fp=*/size_t(4000) * MiB + held_15g,
            held_15g, 64 * GiB, /*pending_rt=*/0);
        CHECK(avail_64g_post == size_t(12000) * MiB + held_15g - env64.host_reserve_bytes);
        CHECK(held_15g <= avail_64g_post);

        CHECK(metal_predict_partial_cache_cap_room_calc(
                  SIZE_MAX, size_t(4000) * MiB, /*held=*/0, pending) == SIZE_MAX);
    }

    // 4. Subsequent call after expert cache allocation (held_cache_bytes > 0):
    //    must subtract held_cache_bytes from eff_fp so already-held expert slabs are NEVER double-deducted.
    {
        constexpr size_t kCap = size_t(14090) * MiB;
        constexpr size_t kDense = size_t(2800) * MiB;
        constexpr size_t kHeld = size_t(8000) * MiB;
        const size_t before_alloc =
            metal_predict_partial_cache_cap_room_calc(kCap, kDense, /*held=*/0, /*pending=*/0);
        const size_t after_alloc =
            metal_predict_partial_cache_cap_room_calc(kCap, kDense + kHeld, kHeld, /*pending=*/0);
        CHECK(after_alloc == before_alloc);
        CHECK(after_alloc == kCap - kDense);
        // held_cache_bytes > eff_fp saturates non_cache_fp cleanly to 0 (no unsigned underflow).
        CHECK(metal_predict_partial_cache_cap_room_calc(kCap, size_t(500) * MiB, size_t(1000) * MiB, 0) == kCap);
    }

    // 5. Overflow / saturation safety near SIZE_MAX.
    {
        CHECK(metal_predict_partial_cache_pending_bytes_calc(false, false, SIZE_MAX - MiB, true) == SIZE_MAX);
        CHECK(metal_predict_partial_cache_cap_room_calc(size_t(14090) * MiB, SIZE_MAX - MiB, 0,
                                                        size_t(1024) * MiB) == 0);
        CHECK(metal_predict_partial_cache_cap_room_calc(size_t(14090) * MiB, size_t(100) * MiB, 0,
                                                        SIZE_MAX - MiB) == 0);
    }
}

void test_aimd_effective_cap_ram_tier_matrix() {
    constexpr size_t kAimdStart16 = size_t(8614) * MiB;
    constexpr size_t kSmallCap16 = size_t(7864) * MiB;
    constexpr size_t kExpectedFlatCap16 = kSmallCap16 + kMetalAimdFlatPrefillExtraBytes; // 8120 MiB
    constexpr size_t kAimdStart24 = size_t(14090) * MiB;
    constexpr size_t kAimdCalm24 = size_t(16640) * MiB;
    constexpr size_t kAimdRetreated24 = size_t(11500) * MiB;
    constexpr size_t kSmallCap24 = size_t(11796) * MiB;

    // Compile-time verification across <= 18 GiB, exact 18 GiB vs 18 GiB + 1, 24 GiB non-flat vs flat, and SIZE_MAX.
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, true, 0, kAimdStart16, false) ==
                  kExpectedFlatCap16);
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, true, 16 * GiB, kAimdStart16, false) ==
                  kExpectedFlatCap16);
    static_assert(metal_aimd_effective_cap_calc(kAimdStart16, kSmallCap16, true, 18 * GiB, kAimdStart16, false) ==
                  kExpectedFlatCap16);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, true, 18 * GiB + 1, kAimdStart24, false) ==
                  kAimdCalm24);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, true, 18 * GiB + 1, kAimdStart24, true) ==
                  kAimdStart24);
    static_assert(metal_aimd_effective_cap_calc(kAimdStart24, kSmallCap24, true, 24 * GiB, kAimdStart24, false) ==
                  kAimdStart24);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, true, 24 * GiB, kAimdStart24, false) ==
                  kAimdCalm24);
    static_assert(metal_aimd_effective_cap_calc(kAimdRetreated24, kSmallCap24, true, 24 * GiB, kAimdStart24, false) ==
                  kAimdRetreated24);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, true, 24 * GiB, kAimdStart24, true) ==
                  kAimdStart24);
    static_assert(metal_aimd_effective_cap_calc(kAimdRetreated24, kSmallCap24, true, 24 * GiB, kAimdStart24, true) ==
                  kAimdRetreated24);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, true, 24 * GiB, SIZE_MAX, true) ==
                  kAimdCalm24);
    static_assert(metal_aimd_effective_cap_calc(SIZE_MAX, kSmallCap24, true, 24 * GiB, kAimdStart24, true) ==
                  SIZE_MAX);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, SIZE_MAX, true, 24 * GiB, kAimdStart24, true) ==
                  kAimdCalm24);
    static_assert(metal_aimd_effective_cap_calc(kAimdCalm24, kSmallCap24, false, 24 * GiB, kAimdStart24, true) ==
                  kAimdCalm24);

    // 1. <= 18 GiB (0, 16 GiB, exact 18 GiB): 6-arg overload is 100% byte-identical to 3-arg overload.
    for (uint64_t ram : {uint64_t(0), 16 * GiB, 18 * GiB}) {
        for (size_t cap : {size_t(7000 * MiB), kAimdStart16, size_t(10000 * MiB), SIZE_MAX}) {
            for (bool prompt_on : {false, true}) {
                const size_t legacy3 = metal_aimd_effective_cap_calc(cap, kSmallCap16, prompt_on);
                for (bool flat_on : {false, true}) {
                    CHECK(metal_aimd_effective_cap_calc(cap, kSmallCap16, prompt_on, ram, kAimdStart16, flat_on) ==
                          legacy3);
                }
            }
        }
    }

    // 2. 24 GiB (> 18 GiB):
    //    - Non-flat prompt prefill preserves live aimd_cap_bytes (start_cap, calm_cap, or MD-retreated lower cap)
    //      with zero 48%+256 MiB cliff.
    //    - Heavy flat prefill smoothly caps calm_cap down to start_cap while preserving lower MD-retreated cap.
    const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(24 * GiB, 18 * GiB);
    const size_t small24 = metal_small_ram_cap_for_calc(24 * GiB, 0, false, kMetalVmPressureNormal);
    CHECK(small24 + kMetalAimdFlatPrefillExtraBytes < env24.start_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(env24.start_cap_bytes, small24, true, 24 * GiB, env24.start_cap_bytes, false) ==
          env24.start_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(env24.calm_cap_bytes, small24, true, 24 * GiB, env24.start_cap_bytes, false) ==
          env24.calm_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(kAimdRetreated24, small24, true, 24 * GiB, env24.start_cap_bytes, false) ==
          kAimdRetreated24);
    CHECK(metal_aimd_effective_cap_calc(env24.calm_cap_bytes, small24, true, 24 * GiB, env24.start_cap_bytes, true) ==
          env24.start_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(env24.start_cap_bytes, small24, true, 24 * GiB, env24.start_cap_bytes, true) ==
          env24.start_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(kAimdRetreated24, small24, true, 24 * GiB, env24.start_cap_bytes, true) ==
          kAimdRetreated24);
    // Pass-through when !prompt_prefill_active, aimd_cap == SIZE_MAX, or small_ram_cap == SIZE_MAX (e.g. 64 GiB).
    CHECK(metal_aimd_effective_cap_calc(env24.calm_cap_bytes, small24, false, 24 * GiB, env24.start_cap_bytes, true) ==
          env24.calm_cap_bytes);
    CHECK(metal_aimd_effective_cap_calc(SIZE_MAX, small24, true, 24 * GiB, env24.start_cap_bytes, true) == SIZE_MAX);
    CHECK(metal_aimd_effective_cap_calc(env24.calm_cap_bytes, SIZE_MAX, true, 64 * GiB, SIZE_MAX, true) ==
          env24.calm_cap_bytes);
}

void test_aimd_consecutive_prompt_shrink_pending_free_reconciliation() {
    static_assert(kMetalPromptPendingFreeTtlMs == 2000);

    // Models consecutive proactive prompt shrink + allocation calls inside a single read()
    // while XNU's ri_phys_footprint lags behind cudaFree(slab), verifying:
    //   1. Net accounting invariant (`stale_fp - pending.freed_bytes == tracked`) across 3 consecutive
    //      apply_calc calls (including deficit==0 consumption) and exhaustion to zero.
    //   2. Embedded prompt_owned / prompt_ts_ms + read-side metal_pending_free_effective_calc() gating
    //      on !in_read and 2000 ms TTL (zero stale reads after InReadGuard exits before end_read()).
    //   3. Cross-TTL-boundary capture: when shrink crosses the 2000 ms TTL, the newly installed snapshot
    //      retains valid pre_file_backed and pre_vm baselines.
    //   4. MetalPendingFreeGuard save/compose(prompt_owned=false)/restore atomic ownership transfer and
    //      outer guard protection.
    //   5. end_read() entry force_clear prevents stale prefill snapshots from over-crediting end_free_snap.
    constexpr size_t kDensePlusKv = size_t(3800) * MiB;
    constexpr size_t kHostOwn = size_t(200) * MiB;
    constexpr size_t kInitialCache = size_t(9000) * MiB; // tracked total = 13000 MiB
    constexpr size_t kTracked0 = kDensePlusKv + kHostOwn + kInitialCache;

    MetalVmSample pre_vm{};
    pre_vm.valid = true;
    pre_vm.wired_bytes = 12000 * MiB;
    pre_vm.reclaimable_bytes = 4000 * MiB;
    pre_vm.proc_phys_footprint_valid = true;
    pre_vm.proc_phys_footprint_bytes = uint64_t(kTracked0); // 13000 MiB
    const std::optional<uint64_t> pre_fb = 4000 * MiB;

    MetalPendingFreeSnapshot pending{};
    CHECK(!pending.prompt_owned && pending.prompt_ts_ms == UINT64_MAX);

    // 1a. Call #1 (t=1000ms): needs 600 MiB, whole-slab shrink frees 1024 MiB -> net_add = 424 MiB.
    constexpr size_t kShrink1 = size_t(1024) * MiB;
    constexpr size_t kAlloc1 = size_t(600) * MiB;
    metal_prompt_pending_free_apply_calc(pending, kShrink1, kAlloc1, pre_fb, pre_vm, /*now_ms=*/1000);
    CHECK(pending.prompt_owned && pending.prompt_ts_ms == 1000);
    CHECK(pending.has_pending() && pending.freed_bytes == (kShrink1 - kAlloc1)); // 424 MiB
    CHECK(pending.pre_vm.proc_phys_footprint_bytes == pre_vm.proc_phys_footprint_bytes);
    const size_t tracked_1 = kTracked0 - kShrink1 + kAlloc1; // 12576 MiB
    CHECK(size_t(pre_vm.proc_phys_footprint_bytes) - pending.freed_bytes == tracked_1);
    CHECK(metal_aimd_eff_proc_fp_calc(tracked_1 - kHostOwn, kHostOwn, pre_vm, pending) == tracked_1);
    CHECK(metal_aimd_eff_proc_fp_calc(tracked_1 - kHostOwn, kHostOwn, pre_vm, MetalPendingFreeSnapshot{}) ==
          kTracked0);

    // Read-side effective view: live while in_read && < 2000 ms; empty immediately on !in_read or >= 2000 ms or clock back.
    CHECK(metal_pending_free_effective_calc(pending, /*in_read=*/true, /*now_ms=*/2999).freed_bytes ==
          size_t(424) * MiB);
    CHECK(!metal_pending_free_effective_calc(pending, /*in_read=*/false, /*now_ms=*/1001).has_pending());
    CHECK(!metal_pending_free_effective_calc(pending, /*in_read=*/true, /*now_ms=*/3000).has_pending());
    CHECK(!metal_pending_free_effective_calc(pending, /*in_read=*/true, /*now_ms=*/999).has_pending());

    // 1b. Call #2 (t=1100ms): deficit==0 (actual_freed==0), caller allocates 300 MiB -> consumes 300 MiB from pending.
    constexpr size_t kAlloc2 = size_t(300) * MiB;
    metal_prompt_pending_free_apply_calc(
        pending, /*actual_freed=*/0, kAlloc2, std::nullopt, MetalVmSample{}, /*now_ms=*/1100);
    CHECK(pending.prompt_owned && pending.prompt_ts_ms == 1000); // consumption does not extend original TTL
    CHECK(pending.freed_bytes == size_t(124) * MiB); // 424 - 300
    const size_t tracked_2 = tracked_1 + kAlloc2; // 12876 MiB
    CHECK(size_t(pre_vm.proc_phys_footprint_bytes) - pending.freed_bytes == tracked_2);
    CHECK(metal_aimd_eff_proc_fp_calc(tracked_2 - kHostOwn, kHostOwn, pre_vm, pending) == tracked_2);

    // 1c. Call #3 (t=1200ms): needs 330 MiB, slab shrink frees 512 MiB -> net_add = 182 MiB (total pending = 306 MiB).
    constexpr size_t kShrink3 = size_t(512) * MiB;
    constexpr size_t kAlloc3 = size_t(330) * MiB;
    MetalVmSample vm_s3 = pre_vm;
    vm_s3.proc_phys_footprint_bytes = uint64_t(kTracked0 + 999 * MiB);
    metal_prompt_pending_free_apply_calc(pending, kShrink3, kAlloc3, pre_fb, vm_s3, /*now_ms=*/1200);
    CHECK(pending.prompt_owned && pending.prompt_ts_ms == 1200);
    CHECK(pending.freed_bytes == size_t(306) * MiB); // 124 + 182
    CHECK(pending.pre_vm.proc_phys_footprint_bytes == pre_vm.proc_phys_footprint_bytes); // original baseline kept
    const size_t tracked_3 = tracked_2 - kShrink3 + kAlloc3; // 12694 MiB
    CHECK(size_t(pre_vm.proc_phys_footprint_bytes) - pending.freed_bytes == tracked_3);
    CHECK(metal_aimd_eff_proc_fp_calc(tracked_3 - kHostOwn, kHostOwn, pre_vm, pending) == tracked_3);

    // Partial XNU settlement (-100 MiB) credits only remaining 206 MiB (zero double-crediting),
    // and a large new alloc pushing tracked above reconciled_fp is immediately accounted via std::max.
    {
        MetalVmSample vm_partial = pre_vm;
        vm_partial.proc_phys_footprint_bytes = pre_vm.proc_phys_footprint_bytes - 100 * MiB;
        CHECK(metal_unreclaimed_self_fp_bytes_calc(pending, vm_partial) == size_t(206) * MiB);
        CHECK(metal_aimd_eff_proc_fp_calc(tracked_3 - kHostOwn, kHostOwn, vm_partial, pending) == tracked_3);

        const size_t big_tracked = tracked_3 + size_t(1000) * MiB; // 13694 MiB > stale 13000 MiB
        CHECK(metal_aimd_eff_proc_fp_calc(big_tracked - kHostOwn, kHostOwn, pre_vm, pending) == big_tracked);
    }

    // 1d. Call #4 (t=1300ms): deficit==0 alloc of 500 MiB exhausts remaining 306 MiB -> fully cleared.
    metal_prompt_pending_free_apply_calc(
        pending, /*actual_freed=*/0, size_t(500) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/1300);
    CHECK(!pending.prompt_owned && !pending.has_pending() && pending.prompt_ts_ms == UINT64_MAX);

    // 2. TTL (2000 ms) expiry in expire_calc() and apply_calc() (including cross-TTL-boundary baseline capture).
    {
        metal_prompt_pending_free_apply_calc(
            pending, size_t(712) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/1000);
        CHECK(pending.prompt_owned && pending.freed_bytes == size_t(512) * MiB && pending.prompt_ts_ms == 1000);

        // 1999 ms elapsed -> still live.
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/2999, /*force_clear=*/false);
        CHECK(pending.prompt_owned && pending.freed_bytes == size_t(512) * MiB && pending.prompt_ts_ms == 1000);

        // Exact 2000 ms elapsed -> expired.
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/3000, /*force_clear=*/false);
        CHECK(!pending.prompt_owned && !pending.has_pending() && pending.prompt_ts_ms == UINT64_MAX);

        // Backward clock (now_ms < prompt_ts_ms) -> expires safely without unsigned underflow.
        metal_prompt_pending_free_apply_calc(
            pending, size_t(712) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/5000);
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/4999, /*force_clear=*/false);
        CHECK(!pending.prompt_owned && !pending.has_pending() && pending.prompt_ts_ms == UINT64_MAX);

        // Cross-TTL-boundary shrink (t=1000 installed; shrink finishes at t=3015 with freshly captured pre_fb2/pre_vm2):
        // old 512 MiB snapshot expires FIRST, and new 400 MiB snapshot MUST retain valid pre_fb2 and pre_vm2!
        metal_prompt_pending_free_apply_calc(
            pending, size_t(712) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/1000);
        const std::optional<uint64_t> pre_fb2 = 3600 * MiB;
        MetalVmSample fresh_vm = pre_vm;
        fresh_vm.proc_phys_footprint_bytes = uint64_t(14000) * MiB;
        metal_prompt_pending_free_apply_calc(
            pending, size_t(600) * MiB, size_t(200) * MiB, pre_fb2, fresh_vm, /*now_ms=*/3015);
        CHECK(pending.prompt_owned && pending.prompt_ts_ms == 3015);
        CHECK(pending.freed_bytes == size_t(400) * MiB); // NOT 512 + 400!
        CHECK(pending.pre_file_backed == pre_fb2);
        CHECK(pending.pre_vm.valid && pending.pre_vm.proc_phys_footprint_bytes == fresh_vm.proc_phys_footprint_bytes);

        // Expiry inside apply_calc() on deficit==0 consumption path (t=5015ms >= 3015 + 2000).
        metal_prompt_pending_free_apply_calc(
            pending, /*actual_freed=*/0, size_t(100) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/5015);
        CHECK(!pending.prompt_owned && !pending.has_pending() && pending.prompt_ts_ms == UINT64_MAX);
    }

    // 3. MetalPendingFreeGuard save / compose(prompt_owned=false) / restore atomic ownership transfer
    //    + strict protection of non-prompt guard snapshots against apply_calc() and expire_calc().
    {
        metal_prompt_pending_free_apply_calc(
            pending, size_t(1024) * MiB, size_t(600) * MiB, pre_fb, pre_vm, /*now_ms=*/1000);
        CHECK(pending.prompt_owned && pending.prompt_ts_ms == 1000 && pending.freed_bytes == size_t(424) * MiB);

        // Simulate MetalPendingFreeGuard entering cover() during read(): saves full struct (incl. prompt_owned/ts),
        // composes non-prompt wired free -> composed snapshot has prompt_owned=false & prompt_ts_ms=UINT64_MAX.
        const MetalPendingFreeSnapshot saved_by_guard = pending;
        MetalPendingFreeSnapshot guard_snap = metal_compose_pending_free_snapshot(
            metal_pending_free_effective_calc(pending, /*in_read=*/true, /*now_ms=*/1200),
            size_t(500) * MiB, /*pageable=*/0, pre_fb, pre_vm);
        CHECK(!guard_snap.prompt_owned && guard_snap.prompt_ts_ms == UINT64_MAX);
        CHECK(guard_snap.freed_bytes == size_t(924) * MiB);
        CHECK(guard_snap.pre_vm.proc_phys_footprint_bytes == pre_vm.proc_phys_footprint_bytes);
        pending = guard_snap;

        // Non-prompt snapshot passes through metal_pending_free_effective_calc even when !in_read or huge now_ms.
        CHECK(metal_pending_free_effective_calc(pending, /*in_read=*/false, /*now_ms=*/999999999).freed_bytes ==
              size_t(924) * MiB);

        // While guard_snap is active, neither apply_calc nor expire_calc (even force_clear=true) may alter it.
        metal_prompt_pending_free_apply_calc(
            pending, size_t(1024) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/1300);
        metal_prompt_pending_free_apply_calc(
            pending, /*actual_freed=*/0, size_t(500) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/999999);
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/999999, /*force_clear=*/false);
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/0, /*force_clear=*/true);
        CHECK(!pending.prompt_owned && pending.prompt_ts_ms == UINT64_MAX);
        CHECK(pending.freed_bytes == size_t(924) * MiB);

        // Guard exit restores exact prompt_owned + prompt_ts_ms atomically (zero desync!).
        pending = saved_by_guard;
        CHECK(pending.prompt_owned && pending.prompt_ts_ms == 1000 && pending.freed_bytes == size_t(424) * MiB);
        pending = {};
    }

    // 4. end_read() entry force_clear=true clears live prompt snapshot BEFORE composing end_free_snap,
    //    preventing stale prefill freed_bytes/pre_vm from over-crediting end_read() reclaim.
    {
        metal_prompt_pending_free_apply_calc(
            pending, size_t(712) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/1000);
        CHECK(pending.prompt_owned && pending.freed_bytes == size_t(512) * MiB);

        // end_read() starts at t=1500ms (still within 2000 ms TTL) and force-clears immediately.
        metal_prompt_pending_free_expire_calc(pending, /*now_ms=*/0, /*force_clear=*/true);
        CHECK(!pending.prompt_owned && !pending.has_pending() && pending.prompt_ts_ms == UINT64_MAX);

        MetalVmSample pre_vm_end_read = pre_vm;
        pre_vm_end_read.proc_phys_footprint_bytes = uint64_t(14200) * MiB;
        const std::optional<uint64_t> pre_fb_end = 3500 * MiB;
        const MetalPendingFreeSnapshot end_free_snap = metal_compose_pending_free_snapshot(
            pending, /*wired_freed_bytes=*/size_t(1000) * MiB, /*pageable=*/0, pre_fb_end, pre_vm_end_read);
        CHECK(!end_free_snap.prompt_owned && end_free_snap.prompt_ts_ms == UINT64_MAX);
        CHECK(end_free_snap.freed_bytes == size_t(1000) * MiB); // NOT 1512 MiB!
        CHECK(end_free_snap.pre_vm.proc_phys_footprint_bytes == pre_vm_end_read.proc_phys_footprint_bytes);
        CHECK(end_free_snap.pre_file_backed == pre_fb_end);
    }

    // 5. metal_pending_free_deduct_bytes(), metal_cover() stage_alloc + outer-refill deduction math,
    //    ensure_stage() OOM-retry alloc_need=0 math, and pre-load (n_moe==0) vs post-fill all_cached gating.
    {
        // (a) Wired-only deduction preserves prompt_owned + prompt_ts_ms; wired-then-pageable spillover
        //     and full exhaustion clear cleanly to empty.
        MetalPendingFreeSnapshot snap{};
        snap.freed_bytes = size_t(500) * MiB;
        snap.pageable_freed_bytes = size_t(100) * MiB;
        snap.prompt_owned = true;
        snap.prompt_ts_ms = 4200;
        metal_pending_free_deduct_bytes(snap, 0);
        CHECK(snap.freed_bytes == size_t(500) * MiB && snap.pageable_freed_bytes == size_t(100) * MiB &&
              snap.prompt_owned && snap.prompt_ts_ms == 4200);
        metal_pending_free_deduct_bytes(snap, size_t(200) * MiB);
        CHECK(snap.freed_bytes == size_t(300) * MiB && snap.pageable_freed_bytes == size_t(100) * MiB &&
              snap.prompt_owned && snap.prompt_ts_ms == 4200);
        metal_pending_free_deduct_bytes(snap, size_t(350) * MiB);
        CHECK(snap.freed_bytes == 0 && snap.pageable_freed_bytes == size_t(50) * MiB &&
              snap.has_pending() && snap.prompt_owned);
        metal_pending_free_deduct_bytes(snap, size_t(80) * MiB);
        CHECK(!snap.has_pending() && !snap.prompt_owned && snap.prompt_ts_ms == UINT64_MAX);
        // Empty no-op safety.
        metal_pending_free_deduct_bytes(snap, size_t(64) * MiB);
        CHECK(!snap.has_pending() && !snap.prompt_owned);

        // (b) metal_cover() outer-refill consumption math with stage_alloc:
        //     cache_freed=1024M, net_delta=100M, stage_alloc=330M -> total_alloc=430M, net_wired_freed=594M.
        //     Refill=800M consumes 206M from outer prompt_owned 500M -> 294M left; refill<=594M consumes 0;
        //     refill=1000M consumes 406M >= 294M -> clears outer snapshot.
        const size_t cache_freed = size_t(1024) * MiB;
        const size_t net_delta = size_t(100) * MiB;
        const size_t stage_alloc = size_t(330) * MiB;
        const size_t total_alloc = metal_sat_add_sz(net_delta, stage_alloc);
        const size_t net_wired_freed = metal_sat_sub_sz(cache_freed, total_alloc);
        CHECK(total_alloc == size_t(430) * MiB && net_wired_freed == size_t(594) * MiB);

        MetalPendingFreeSnapshot outer{};
        outer.freed_bytes = size_t(500) * MiB;
        outer.prompt_owned = true;
        outer.prompt_ts_ms = 5000;
        metal_pending_free_deduct_bytes(outer, metal_sat_sub_sz(size_t(500) * MiB, net_wired_freed));
        CHECK(outer.freed_bytes == size_t(500) * MiB && outer.prompt_owned);
        metal_pending_free_deduct_bytes(outer, metal_sat_sub_sz(size_t(800) * MiB, net_wired_freed));
        CHECK(outer.freed_bytes == size_t(294) * MiB && outer.prompt_owned && outer.prompt_ts_ms == 5000);
        metal_pending_free_deduct_bytes(outer, metal_sat_sub_sz(size_t(1000) * MiB, net_wired_freed));
        CHECK(!outer.has_pending() && !outer.prompt_owned && outer.prompt_ts_ms == UINT64_MAX);

        // (c) ensure_stage() unified post-alloc deduction math: pre-try and catch shrinks both pass
        //     alloc_need=0, and alloc_need (330M) is deducted once after dmalloc succeeds across all P0 tiers:
        //     - P0 == 0: catch frees 1024M, post-try deducts 330M -> 694M (no +330M over-credit);
        //     - 0 < P0 (100M) < 330M: catch frees 1024M -> 1124M, post-try deducts 330M -> 794M;
        //     - P0 (500M) > 330M: catch frees 1024M -> 1524M, post-try deducts 330M -> 1194M.
        {
            MetalPendingFreeSnapshot s0{};
            metal_prompt_pending_free_apply_calc(
                s0, size_t(1024) * MiB, /*allocated_need=*/0, pre_fb, pre_vm, /*now_ms=*/6000);
            metal_prompt_pending_free_apply_calc(
                s0, /*actual_freed=*/0, size_t(330) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/6010);
            CHECK(s0.prompt_owned && s0.freed_bytes == size_t(694) * MiB);

            MetalPendingFreeSnapshot s_lt{};
            metal_prompt_pending_free_apply_calc(
                s_lt, size_t(100) * MiB, /*allocated_need=*/0, pre_fb, pre_vm, /*now_ms=*/6000);
            metal_prompt_pending_free_apply_calc(
                s_lt, size_t(1024) * MiB, /*allocated_need=*/0, pre_fb, pre_vm, /*now_ms=*/6010);
            metal_prompt_pending_free_apply_calc(
                s_lt, /*actual_freed=*/0, size_t(330) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/6020);
            CHECK(s_lt.prompt_owned && s_lt.freed_bytes == size_t(794) * MiB);

            MetalPendingFreeSnapshot s_gt{};
            metal_prompt_pending_free_apply_calc(
                s_gt, size_t(700) * MiB, size_t(200) * MiB, pre_fb, pre_vm, /*now_ms=*/6000);
            CHECK(s_gt.freed_bytes == size_t(500) * MiB);
            metal_prompt_pending_free_apply_calc(
                s_gt, size_t(1024) * MiB, /*allocated_need=*/0, pre_fb, pre_vm, /*now_ms=*/6010);
            metal_prompt_pending_free_apply_calc(
                s_gt, /*actual_freed=*/0, size_t(330) * MiB, std::nullopt, MetalVmSample{}, /*now_ms=*/6020);
            CHECK(s_gt.prompt_owned && s_gt.freed_bytes == size_t(1194) * MiB);
        }

        // (d) Pre-load (n_moe == 0, cached == 0 == n_moe*n_expert) must still treat stage_alloc as false
        //     (deducting stage_bytes_), whereas post-fill (n_moe > 0 && all_cached) treats stage as satisfied.
        const auto stage_satisfied = [](bool stage_non_null, int n_moe, bool all_cached) {
            return stage_non_null || (n_moe > 0 && all_cached);
        };
        CHECK(metal_predict_partial_cache_pending_bytes_calc(
                  /*scratch_alloc=*/true, stage_satisfied(false, /*n_moe=*/0, /*all_cached=*/true),
                  size_t(330) * MiB, /*drafter_pending=*/false) == size_t(330) * MiB);
        CHECK(metal_predict_partial_cache_pending_bytes_calc(
                  /*scratch_alloc=*/true, stage_satisfied(false, /*n_moe=*/24, /*all_cached=*/true),
                  size_t(330) * MiB, /*drafter_pending=*/false) == 0);
        CHECK(metal_predict_partial_cache_pending_bytes_calc(
                  /*scratch_alloc=*/true, stage_satisfied(false, /*n_moe=*/24, /*all_cached=*/false),
                  size_t(330) * MiB, /*drafter_pending=*/false) == size_t(330) * MiB);
    }
}

void test_aimd_24gb_ai_ceiling_and_unwired_idle_guard() {
    static_assert(kMetal24GbTierMaxBytes == (uint64_t(28) << 30), "24 GiB band upper bound must be 28 GiB");
    static_assert(kMetal24GbAiActiveCeilingPct == 60, "24 GiB active AI ceiling percent must be 60%");
    static_assert(kMetal24GbAiPromptMarginBytes == (uint64_t(1024) << 20), "24 GiB AI prompt margin must be 1024 MiB");
    static_assert(!metal_aimd_is_24gb_band(0), "unknown RAM must stay outside 24 GiB band");
    static_assert(!metal_aimd_is_24gb_band(16 * GiB), "16 GiB must stay outside 24 GiB band");
    static_assert(!metal_aimd_is_24gb_band(18 * GiB), "18 GiB must stay outside 24 GiB band");
    static_assert(metal_aimd_is_24gb_band(18 * GiB + 1), "18 GiB + 1 must enter 24 GiB band");
    static_assert(metal_aimd_is_24gb_band(24 * GiB), "24 GiB must be inside 24 GiB band");
    static_assert(metal_aimd_is_24gb_band(28 * GiB), "28 GiB must be inside 24 GiB band");
    static_assert(!metal_aimd_is_24gb_band(28 * GiB + 1), "28 GiB + 1 must stay outside 24 GiB band");
    static_assert(!metal_aimd_is_24gb_band(32 * GiB), "32 GiB must stay outside 24 GiB band");
    static_assert(!metal_aimd_is_24gb_band(64 * GiB), "64 GiB must stay outside 24 GiB band");

    // 1. Outside (18, 28] GiB (0 / 16G / 18G / 28G+1 / 32G / 64G): 100% byte-identical to baseline
    //    (ai_ceiling == calm_cap_bytes, extra_margin == 0, both active and unwired_idle climb above start_cap).
    for (uint64_t ram : {uint64_t(0), 16 * GiB, 18 * GiB, 28 * GiB + 1, 32 * GiB, 64 * GiB}) {
        const MetalAimdEnvelope env = metal_aimd_envelope_calc(ram, 0);
        CHECK(metal_aimd_ai_ceiling_calc(env, ram, /*unwired_idle=*/false) == env.calm_cap_bytes);
        CHECK(metal_aimd_ai_ceiling_calc(env, ram, /*unwired_idle=*/true) == env.calm_cap_bytes);
        if (ram == 0) continue;

        // Baseline headroom (host_reserve + ai_step, zero extra prompt margin) allows climbing above start_cap.
        const uint64_t exact_base_need =
            metal_sat_add_u64(uint64_t(env.host_reserve_bytes), uint64_t(env.ai_step_bytes));
        for (bool idle : {false, true}) {
            MetalAimdState st{true, env.start_cap_bytes, env.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
            MetalAimdStepInput sin{};
            sin.env = env;
            sin.signal = MetalAimdSignal::Calm;
            sin.eff_proc_fp = env.start_cap_bytes;
            sin.avail_aimd_bytes = exact_base_need;
            sin.eff_file_backed_bytes = exact_base_need;
            sin.unwired_idle = idle;
            sin.total_ram_bytes = ram;
            sin.sample_spacing_ms = 5000;
            sin.now_ms = 10000;
            const auto r1 = metal_aimd_step_calc(st, sin);
            CHECK(std::strcmp(r1.reason, "aimd-calm-confirm") == 0 && !r1.cap_changed);
            sin.now_ms = 15000;
            const auto r2 = metal_aimd_step_calc(st, sin);
            CHECK(std::strcmp(r2.reason, "aimd-ai") == 0 && r2.cap_increased);
            CHECK(st.cap_bytes == std::min(env.calm_cap_bytes, env.start_cap_bytes + env.ai_step_bytes));
        }
    }

    // 2. Band boundaries inside (18, 28] GiB: 18G+1 / 20G / 24G (rec_wset = 0, 18186 MiB, 18 GiB) / 28G.
    {
        struct Case {
            uint64_t ram;
            uint64_t rec_wset;
        };
        for (const Case& c : {Case{18 * GiB + 1, 0},
                              Case{20 * GiB, 0},
                              Case{24 * GiB, 0},
                              Case{24 * GiB, uint64_t(18186) * MiB},
                              Case{24 * GiB, 18 * GiB},
                              Case{28 * GiB, 0}}) {
            const MetalAimdEnvelope env = metal_aimd_envelope_calc(c.ram, c.rec_wset);
            const size_t lo = std::min(env.safe_floor_bytes, env.calm_cap_bytes);
            CHECK(metal_aimd_ai_ceiling_calc(env, c.ram, /*unwired_idle=*/true) ==
                  std::clamp(env.start_cap_bytes, lo, env.calm_cap_bytes));
            const size_t want_active = std::clamp(
                std::min(metal_sat_add_sz(env.start_cap_bytes, env.ai_step_bytes),
                         metal_clamp_u64_to_sz(metal_pct_u64(c.ram, kMetal24GbAiActiveCeilingPct))),
                lo, env.calm_cap_bytes);
            CHECK(metal_aimd_ai_ceiling_calc(env, c.ram, /*unwired_idle=*/false) == want_active);
            CHECK(want_active <= env.calm_cap_bytes);
        }

        // Exact M3 24 GiB numbers (rec_wset = 18186 MiB): start=14090M, active ceiling=14602M <= 60%(24G) < 15114M,
        // calm_cap=16650M unchanged; with rec_wset = 18 GiB (start=14336M), 60% cap clamps 14848M -> 14745.6 MiB.
        const MetalAimdEnvelope env_m3 = metal_aimd_envelope_calc(24 * GiB, uint64_t(18186) * MiB);
        CHECK(env_m3.start_cap_bytes == size_t(14090) * MiB);
        CHECK(env_m3.calm_cap_bytes == size_t(16650) * MiB);
        CHECK(env_m3.ai_step_bytes == size_t(512) * MiB);
        CHECK(metal_aimd_ai_ceiling_calc(env_m3, 24 * GiB, /*unwired_idle=*/true) == size_t(14090) * MiB);
        CHECK(metal_aimd_ai_ceiling_calc(env_m3, 24 * GiB, /*unwired_idle=*/false) == size_t(14602) * MiB);
        CHECK(size_t(14602) * MiB <= metal_clamp_u64_to_sz(metal_pct_u64(24 * GiB, kMetal24GbAiActiveCeilingPct)));
        CHECK(size_t(14602) * MiB < size_t(15114) * MiB);

        const MetalAimdEnvelope env_18g_wset = metal_aimd_envelope_calc(24 * GiB, 18 * GiB);
        CHECK(env_18g_wset.start_cap_bytes == size_t(14336) * MiB);
        CHECK(metal_aimd_ai_ceiling_calc(env_18g_wset, 24 * GiB, /*unwired_idle=*/false) ==
              metal_clamp_u64_to_sz(metal_pct_u64(24 * GiB, kMetal24GbAiActiveCeilingPct)));

        // Unbounded envelope stays SIZE_MAX; degenerate safe_floor > calm_cap clamps safely without UB.
        MetalAimdEnvelope unbounded{};
        CHECK(metal_aimd_ai_ceiling_calc(unbounded, 24 * GiB, true) == SIZE_MAX);
        MetalAimdEnvelope degen = env_m3;
        degen.safe_floor_bytes = env_m3.calm_cap_bytes + size_t(512) * MiB;
        CHECK(metal_aimd_ai_ceiling_calc(degen, 24 * GiB, true) == env_m3.calm_cap_bytes);
    }

    const uint64_t kRam24 = 24 * GiB;
    const uint64_t kWrecM3 = uint64_t(18186) * MiB;
    const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(kRam24, kWrecM3);
    const size_t kStart24 = env24.start_cap_bytes;       // 14,090 MiB
    const size_t kActiveCeil24 = size_t(14602) * MiB;    // 14,090 + 512 MiB
    const uint64_t kBaseNeed512 = uint64_t(env24.host_reserve_bytes) + uint64_t(env24.ai_step_bytes);
    const uint64_t kPromptNeed512 = kBaseNeed512 + kMetal24GbAiPromptMarginBytes;

    // 3. unwired_idle=true blocks blind climbing at >= start_cap ("aimd-calm-capped"), while allowing
    //    post-MD recovery from < start_cap up to start_cap WITHOUT requiring the extra 1024 MiB prompt margin.
    {
        MetalAimdState st{true, kStart24, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput sin{};
        sin.env = env24;
        sin.signal = MetalAimdSignal::Calm;
        sin.eff_proc_fp = kStart24;
        sin.avail_aimd_bytes = 10 * GiB;
        sin.eff_file_backed_bytes = 10 * GiB;
        sin.unwired_idle = true;
        sin.total_ram_bytes = kRam24;
        sin.sample_spacing_ms = 5000;
        sin.now_ms = 10000;
        const auto r_block = metal_aimd_step_calc(st, sin);
        CHECK(!r_block.cap_changed && st.cap_bytes == kStart24 && std::strcmp(r_block.reason, "aimd-calm-capped") == 0);

        // Simulate ram_hog MD dropping cap below start_cap, then recovering while unwired_idle with exact base need.
        st.cap_bytes = kStart24 - size_t(1024) * MiB;
        st.ssthresh_bytes = kStart24;
        st.idle_ai_pending = false;
        sin.eff_proc_fp = st.cap_bytes;
        sin.avail_aimd_bytes = kBaseNeed512;
        sin.eff_file_backed_bytes = kBaseNeed512;
        sin.now_ms = 20000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        sin.now_ms = 25000;
        const auto r_rec1 = metal_aimd_step_calc(st, sin);
        CHECK(r_rec1.cap_increased && std::strcmp(r_rec1.reason, "aimd-ai") == 0);
        CHECK(st.cap_bytes == kStart24 - size_t(512) * MiB && st.idle_ai_pending);

        // Recovery near start_cap clamps strictly at start_cap (never exceeds start_cap while unwired_idle).
        st.cap_bytes = kStart24 - size_t(200) * MiB;
        st.idle_ai_pending = false;
        sin.eff_proc_fp = st.cap_bytes;
        sin.now_ms = 35000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        sin.now_ms = 40000;
        const auto r_rec2 = metal_aimd_step_calc(st, sin);
        CHECK(r_rec2.cap_increased && st.cap_bytes == kStart24 && std::strcmp(r_rec2.reason, "aimd-ai") == 0);
        st.idle_ai_pending = false;
        sin.now_ms = 50000;
        const auto r_cap = metal_aimd_step_calc(st, sin);
        CHECK(!r_cap.cap_changed && st.cap_bytes == kStart24 && std::strcmp(r_cap.reason, "aimd-calm-capped") == 0);
    }

    // 4. Active (!unwired_idle) at start_cap requires host_reserve + step + 1024 MiB to climb 1 step to 14,602 MiB,
    //    never climbs to 15,114 MiB, and holds 14,602 MiB cleanly without shrinking on switching to unwired_idle.
    {
        MetalAimdState st{true, kStart24, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput sin{};
        sin.env = env24;
        sin.signal = MetalAimdSignal::Calm;
        sin.eff_proc_fp = kStart24;
        sin.unwired_idle = false;
        sin.total_ram_bytes = kRam24;
        sin.sample_spacing_ms = 5000;

        // avail == need - 1 -> rejected with "aimd-low-headroom".
        sin.avail_aimd_bytes = kPromptNeed512 - 1;
        sin.now_ms = 10000;
        const auto r_low = metal_aimd_step_calc(st, sin);
        CHECK(!r_low.cap_changed && st.cap_bytes == kStart24 && std::strcmp(r_low.reason, "aimd-low-headroom") == 0);

        // avail == need -> 2 spaced Calm samples climb 1 step to 14,602 MiB.
        sin.avail_aimd_bytes = kPromptNeed512;
        sin.now_ms = 15000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        sin.now_ms = 20000;
        const auto r_ai = metal_aimd_step_calc(st, sin);
        CHECK(r_ai.cap_increased && st.cap_bytes == kActiveCeil24 && std::strcmp(r_ai.reason, "aimd-ai") == 0);

        // Even with 10 GiB free, active AI stays strictly capped at 14,602 MiB (never climbs to 15,114 MiB).
        sin.eff_proc_fp = kActiveCeil24;
        sin.avail_aimd_bytes = 10 * GiB;
        sin.now_ms = 30000;
        const auto r_stop = metal_aimd_step_calc(st, sin);
        CHECK(!r_stop.cap_changed && st.cap_bytes == kActiveCeil24 &&
              std::strcmp(r_stop.reason, "aimd-calm-capped") == 0);

        // 5. Switching to unwired_idle=true after active climb to 14,602 MiB holds 14,602 MiB with zero shrink/drop.
        sin.unwired_idle = true;
        sin.eff_file_backed_bytes = 10 * GiB;
        sin.now_ms = 40000;
        const auto r_idle_hold = metal_aimd_step_calc(st, sin);
        CHECK(!r_idle_hold.cap_changed && !r_idle_hold.cap_decreased && st.cap_bytes == kActiveCeil24 &&
              std::strcmp(r_idle_hold.reason, "aimd-calm-capped") == 0);
    }

    // 6. Post-MD reprobe branch (below_ssthresh == false, step=256 MiB, req_samples=4) obeys ai_ceiling & prompt_margin.
    {
        constexpr size_t kReprobeStep = size_t(256) << 20;
        const uint64_t kReprobeNeed =
            uint64_t(env24.host_reserve_bytes) + uint64_t(kReprobeStep) + kMetal24GbAiPromptMarginBytes;
        MetalAimdState st{true, kStart24, kStart24, 0, UINT64_MAX, /*backoff_until_ms=*/20000, 1, 10000};
        MetalAimdStepInput sin{};
        sin.env = env24;
        sin.signal = MetalAimdSignal::Calm;
        sin.eff_proc_fp = kStart24;
        sin.total_ram_bytes = kRam24;
        sin.sample_spacing_ms = 5000;

        // unwired_idle blocks reprobe at start_cap immediately.
        sin.unwired_idle = true;
        sin.avail_aimd_bytes = 10 * GiB;
        sin.eff_file_backed_bytes = 10 * GiB;
        sin.now_ms = 100000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-capped") == 0 && st.cap_bytes == kStart24);

        // Active reprobe enforces +1024 MiB prompt margin (need - 1 rejected; need succeeds after 4 Calm samples).
        sin.unwired_idle = false;
        sin.avail_aimd_bytes = kReprobeNeed - 1;
        sin.now_ms = 105000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-low-headroom") == 0 && st.cap_bytes == kStart24);

        sin.avail_aimd_bytes = kReprobeNeed;
        for (int k = 0; k < 3; ++k) {
            sin.now_ms = 110000 + uint64_t(k) * 5000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        }
        sin.now_ms = 125000;
        const auto rp1 = metal_aimd_step_calc(st, sin);
        CHECK(rp1.cap_increased && std::strcmp(rp1.reason, "aimd-reprobe") == 0 &&
              st.cap_bytes == kStart24 + kReprobeStep);

        // Second reprobe reaches exact kActiveCeil24 (14,602 MiB), then caps strictly at kActiveCeil24.
        for (int k = 0; k < 3; ++k) {
            sin.now_ms = 130000 + uint64_t(k) * 5000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        }
        sin.now_ms = 145000;
        const auto rp2 = metal_aimd_step_calc(st, sin);
        CHECK(rp2.cap_increased && std::strcmp(rp2.reason, "aimd-reprobe") == 0 && st.cap_bytes == kActiveCeil24);
        sin.now_ms = 155000;
        const auto rp_cap = metal_aimd_step_calc(st, sin);
        CHECK(!rp_cap.cap_changed && st.cap_bytes == kActiveCeil24 &&
              std::strcmp(rp_cap.reason, "aimd-calm-capped") == 0);
    }

    // 7. End-to-end metal_evaluate_aimd_mind_calc() replay: 4K R1 -> 10s+ unwired_idle (repeated 5s Calm polls)
    //    -> active climb -> unwired_idle hold; envelope & KV admission remain 100% unchanged.
    {
        MetalAimdState st{true, kStart24, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        const size_t non_cache = size_t(4500) * MiB;
        size_t held = kStart24 - non_cache - size_t(256) * MiB;

        auto make_mind = [&](uint64_t now_ms, const MetalVmSample& vm, uint64_t fb_bytes, bool was_idle) {
            MetalAimdMindInput in{};
            in.env = env24;
            in.free_vram_bytes = size_t(kWrecM3) - (non_cache + held);
            in.reserve_bytes = size_t(256) * MiB;
            in.total_ram_bytes = kRam24;
            in.rec_wset_bytes = kWrecM3;
            in.vm = vm;
            in.file_backed_avail_bytes = fb_bytes;
            in.prev_swapout_bytes = vm.swapout_bytes;
            in.swapout_window_base_bytes = vm.swapout_bytes;
            in.prev_swap_used_bytes = vm.swap_used_bytes;
            in.swap_used_window_base_bytes = vm.swap_used_bytes;
            in.swapout_win_start_ms = now_ms - 5000;
            in.prev_comp_ops_bytes = vm.compressions_bytes;
            in.prev_decomp_ops_bytes = vm.decompressions_bytes;
            in.prev_comp_pool_bytes = vm.compressor_bytes;
            in.held_cache_bytes = held;
            in.metal_allocated_bytes = non_cache + held;
            in.allow_grow = true;
            in.mid_gen = false;
            in.now_ms = now_ms;
            in.rate_anchor_ms = now_ms - 5000;
            in.sample_spacing_ms = 5000;
            in.was_unwired_idle = was_idle;
            return in;
        };

        // 4 consecutive 5s unwired-idle Calm polls (eff_wired 2500M < metal_allocated 13834M, projected_wc < 76%):
        // every poll classifies Calm ("idle-calm") with unwired_idle=true, and cap stays locked at 14,090M!
        MetalVmSample idle_vm{2500 * MiB, 1000 * MiB, 9000 * MiB, 0, true,
                              kMetalVmPressureNormal, 0, uint64_t(non_cache + held), true, 0, 0};
        for (int i = 0; i < 4; ++i) {
            const auto r = metal_evaluate_aimd_mind_calc(
                st, make_mind(10000 + uint64_t(i) * 5000, idle_vm, 8000 * MiB, i > 0));
            CHECK(r.signal == MetalAimdSignal::Calm && r.telemetry.unwired_idle);
            CHECK(r.stepped && !r.step.cap_changed && std::strcmp(r.step.reason, "aimd-calm-capped") == 0);
            CHECK(r.action == MetalMindAction::None && st.cap_bytes == kStart24);
        }

        // Transition back to active (wired >= metal_allocated, abundant host RAM): 2 spaced Calm polls climb to 14,602M.
        MetalVmSample active_vm = idle_vm;
        active_vm.wired_bytes = uint64_t(non_cache + held) + 500 * MiB;
        const auto a1 = metal_evaluate_aimd_mind_calc(st, make_mind(30000, active_vm, 7500 * MiB, /*was_idle=*/true));
        CHECK(a1.signal == MetalAimdSignal::Calm && !a1.telemetry.unwired_idle);
        CHECK(std::strcmp(a1.step.reason, "aimd-calm-confirm") == 0 && st.cap_bytes == kStart24);

        const auto a2 = metal_evaluate_aimd_mind_calc(st, make_mind(35000, active_vm, 7500 * MiB, /*was_idle=*/false));
        CHECK(a2.signal == MetalAimdSignal::Calm && a2.step.cap_increased &&
              std::strcmp(a2.step.reason, "aimd-ai") == 0);
        CHECK(st.cap_bytes == kActiveCeil24 && a2.action == MetalMindAction::Grow);
        held = a2.target_bytes;

        // Subsequent active poll stays capped at 14,602M; returning to unwired_idle keeps 14,602M without shrinking!
        active_vm.wired_bytes = uint64_t(non_cache + held) + 500 * MiB;
        active_vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        const auto a3 = metal_evaluate_aimd_mind_calc(st, make_mind(45000, active_vm, 7500 * MiB, false));
        CHECK(std::strcmp(a3.step.reason, "aimd-calm-capped") == 0 && st.cap_bytes == kActiveCeil24 &&
              a3.action == MetalMindAction::None);

        idle_vm.proc_phys_footprint_bytes = uint64_t(non_cache + held);
        const auto back_idle = metal_evaluate_aimd_mind_calc(st, make_mind(55000, idle_vm, 7500 * MiB, false));
        CHECK(back_idle.telemetry.unwired_idle && std::strcmp(back_idle.step.reason, "aimd-calm-capped") == 0);
        CHECK(st.cap_bytes == kActiveCeil24 && back_idle.action == MetalMindAction::None);

        // Envelope & two-layer KV admission remain completely unaffected.
        CHECK(metal_aimd_kv_admission_cap_calc(env24, st.cap_bytes, 0, /*held_cache=*/0) == env24.calm_cap_bytes);
        CHECK(metal_aimd_kv_admission_cap_calc(env24, st.cap_bytes, 0, held) == st.cap_bytes);
    }

    // 8. P1 regression: st.cap_bytes in (start_cap - step, start_cap) must NEVER leap past start_cap
    //    without prompt_need (base_need + 1024 MiB), for both AI and reprobe, while <=18G & >28G stay unchanged.
    {
        // (a) Active AI from dirty-desktop boot cap 13,969 MiB (< start_cap 14,090 MiB, gap 121 MiB < 512 MiB):
        //     - avail = 3,600 MiB (>= base_need 3,584 MiB, < prompt_need 4,608 MiB) clamps smoothly at 14,090 MiB.
        //     - avail = 4,608 MiB (== prompt_need) crosses start_cap in 1 step to 14,481 MiB, then caps at 14,602 MiB.
        CHECK(kBaseNeed512 == uint64_t(3584) * MiB && kPromptNeed512 == uint64_t(4608) * MiB);
        {
            MetalAimdState st{true, size_t(13969) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
            MetalAimdStepInput sin{};
            sin.env = env24;
            sin.signal = MetalAimdSignal::Calm;
            sin.eff_proc_fp = st.cap_bytes;
            sin.avail_aimd_bytes = uint64_t(3600) * MiB;
            sin.unwired_idle = false;
            sin.total_ram_bytes = kRam24;
            sin.sample_spacing_ms = 5000;
            sin.now_ms = 10000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
            sin.now_ms = 15000;
            const auto r_clamp = metal_aimd_step_calc(st, sin);
            CHECK(r_clamp.cap_increased && std::strcmp(r_clamp.reason, "aimd-ai") == 0);
            CHECK(st.cap_bytes == kStart24); // 14,090 MiB, NOT 14,481 MiB!
            // Next active Calm at 14,090 MiB with same 3,600 MiB is rejected by prompt margin.
            sin.now_ms = 20000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-low-headroom") == 0 &&
                  st.cap_bytes == kStart24);
        }
        {
            MetalAimdState st{true, size_t(13969) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
            MetalAimdStepInput sin{};
            sin.env = env24;
            sin.signal = MetalAimdSignal::Calm;
            sin.eff_proc_fp = st.cap_bytes;
            sin.avail_aimd_bytes = kPromptNeed512; // 4,608 MiB
            sin.unwired_idle = false;
            sin.total_ram_bytes = kRam24;
            sin.sample_spacing_ms = 5000;
            sin.now_ms = 10000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
            sin.now_ms = 15000;
            const auto r_cross = metal_aimd_step_calc(st, sin);
            CHECK(r_cross.cap_increased && std::strcmp(r_cross.reason, "aimd-ai") == 0);
            CHECK(st.cap_bytes == size_t(14481) * MiB); // 13,969 + 512 MiB
            sin.eff_proc_fp = st.cap_bytes;
            sin.now_ms = 25000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
            sin.now_ms = 30000;
            const auto r_top = metal_aimd_step_calc(st, sin);
            CHECK(r_top.cap_increased && st.cap_bytes == kActiveCeil24 && std::strcmp(r_top.reason, "aimd-ai") == 0);
            sin.now_ms = 40000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-capped") == 0 &&
                  st.cap_bytes == kActiveCeil24);
        }

        // (b) Active reprobe (below_ssthresh == false, step=256 MiB, st.cap_bytes == start_cap - 100 MiB):
        //     avail < prompt_need clamps cleanly at start_cap; avail >= prompt_need crosses to start_cap + 156 MiB.
        {
            constexpr size_t kReprobeStep = size_t(256) << 20;
            const size_t kBelowStart = kStart24 - size_t(100) * MiB;
            const uint64_t kReprobePromptNeed =
                uint64_t(env24.host_reserve_bytes) + uint64_t(kReprobeStep) + kMetal24GbAiPromptMarginBytes;

            // avail == prompt_need - 1 -> clamped at start_cap (14,090 MiB).
            MetalAimdState st_lo{true, kBelowStart, kBelowStart, 0, UINT64_MAX, /*backoff_until_ms=*/20000, 1, 10000};
            MetalAimdStepInput sin{};
            sin.env = env24;
            sin.signal = MetalAimdSignal::Calm;
            sin.eff_proc_fp = kBelowStart;
            sin.avail_aimd_bytes = kReprobePromptNeed - 1;
            sin.unwired_idle = false;
            sin.total_ram_bytes = kRam24;
            sin.sample_spacing_ms = 5000;
            for (int k = 0; k < 3; ++k) {
                sin.now_ms = 100000 + uint64_t(k) * 5000;
                CHECK(std::strcmp(metal_aimd_step_calc(st_lo, sin).reason, "aimd-calm-confirm") == 0);
            }
            sin.now_ms = 115000;
            const auto r_lo = metal_aimd_step_calc(st_lo, sin);
            CHECK(r_lo.cap_increased && std::strcmp(r_lo.reason, "aimd-reprobe") == 0 &&
                  st_lo.cap_bytes == kStart24);

            // avail == prompt_need -> crosses start_cap to min(kBelowStart + 256 MiB, ai_ceiling).
            MetalAimdState st_hi{true, kBelowStart, kBelowStart, 0, UINT64_MAX, /*backoff_until_ms=*/20000, 1, 10000};
            sin.avail_aimd_bytes = kReprobePromptNeed;
            for (int k = 0; k < 3; ++k) {
                sin.now_ms = 100000 + uint64_t(k) * 5000;
                CHECK(std::strcmp(metal_aimd_step_calc(st_hi, sin).reason, "aimd-calm-confirm") == 0);
            }
            sin.now_ms = 115000;
            const auto r_hi = metal_aimd_step_calc(st_hi, sin);
            CHECK(r_hi.cap_increased && std::strcmp(r_hi.reason, "aimd-reprobe") == 0 &&
                  st_hi.cap_bytes == std::min(kBelowStart + kReprobeStep, kActiveCeil24));
        }

        // (c) Outside (18, 28] GiB (<= 18 GiB and > 28 GiB): starting in (start_cap - step, start_cap)
        //     with exact base_need (< base_need + 1024 MiB) still crosses start_cap with zero behavior change.
        for (uint64_t ram : {16 * GiB, 18 * GiB, 32 * GiB}) {
            const MetalAimdEnvelope env = metal_aimd_envelope_calc(ram, 0);
            const size_t init_cap = env.start_cap_bytes - size_t(100) * MiB;
            const uint64_t exact_base = uint64_t(env.host_reserve_bytes) + uint64_t(env.ai_step_bytes);
            MetalAimdState st{true, init_cap, env.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
            MetalAimdStepInput sin{};
            sin.env = env;
            sin.signal = MetalAimdSignal::Calm;
            sin.eff_proc_fp = init_cap;
            sin.avail_aimd_bytes = exact_base;
            sin.unwired_idle = false;
            sin.total_ram_bytes = ram;
            sin.sample_spacing_ms = 5000;
            sin.now_ms = 10000;
            CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
            sin.now_ms = 15000;
            const auto r = metal_aimd_step_calc(st, sin);
            CHECK(r.cap_increased && std::strcmp(r.reason, "aimd-ai") == 0);
            CHECK(st.cap_bytes == std::min(env.calm_cap_bytes, init_cap + env.ai_step_bytes));
            CHECK(st.cap_bytes > env.start_cap_bytes);
        }
    }

    // 9. P2 regression: when raised iogpu.wired_limit_mb pushes start_cap > 60%(total_ram),
    //    ai_ceiling(idle) == ai_ceiling(active) == 60%(total_ram) (strict lo <= idle <= active <= calm_cap monotonicity),
    //    and unwired_idle climbing from below 60% never exceeds 60%(total_ram).
    {
        struct HighWrecCase {
            uint64_t ram;
            uint64_t rec_wset;
        };
        for (const HighWrecCase& c : {HighWrecCase{24 * GiB, 20 * GiB}, HighWrecCase{28 * GiB, 22 * GiB}}) {
            const MetalAimdEnvelope env = metal_aimd_envelope_calc(c.ram, c.rec_wset);
            const size_t pct60 = metal_clamp_u64_to_sz(metal_pct_u64(c.ram, kMetal24GbAiActiveCeilingPct));
            CHECK(env.start_cap_bytes > pct60);
            const size_t idle_ceil = metal_aimd_ai_ceiling_calc(env, c.ram, /*unwired_idle=*/true);
            const size_t active_ceil = metal_aimd_ai_ceiling_calc(env, c.ram, /*unwired_idle=*/false);
            CHECK(idle_ceil == pct60 && active_ceil == pct60);
            CHECK(env.safe_floor_bytes <= idle_ceil && idle_ceil <= active_ceil && active_ceil <= env.calm_cap_bytes);
        }

        // 24 GiB, rec_wset = 20 GiB (start_cap = 15,360 MiB > 60% = 14,745.6 MiB):
        // climbing from 14,500 MiB while unwired_idle must clamp strictly at 60%(24G), never past it.
        const MetalAimdEnvelope env_24_20 = metal_aimd_envelope_calc(24 * GiB, 20 * GiB);
        const size_t pct60_24 = metal_clamp_u64_to_sz(metal_pct_u64(24 * GiB, kMetal24GbAiActiveCeilingPct));
        CHECK(env_24_20.start_cap_bytes == size_t(15360) * MiB && env_24_20.start_cap_bytes > pct60_24);

        MetalAimdState st{true, size_t(14500) * MiB, env_24_20.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput sin{};
        sin.env = env_24_20;
        sin.signal = MetalAimdSignal::Calm;
        sin.eff_proc_fp = st.cap_bytes;
        sin.avail_aimd_bytes = 10 * GiB;
        sin.eff_file_backed_bytes = 10 * GiB;
        sin.unwired_idle = true;
        sin.total_ram_bytes = 24 * GiB;
        sin.sample_spacing_ms = 5000;
        sin.now_ms = 10000;
        CHECK(std::strcmp(metal_aimd_step_calc(st, sin).reason, "aimd-calm-confirm") == 0);
        sin.now_ms = 15000;
        const auto r_climb = metal_aimd_step_calc(st, sin);
        CHECK(r_climb.cap_increased && std::strcmp(r_climb.reason, "aimd-ai") == 0);
        CHECK(st.cap_bytes == pct60_24); // clamped strictly to 60%(24G), never 15,012 MiB!
        st.idle_ai_pending = false;
        sin.now_ms = 25000;
        const auto r_cap = metal_aimd_step_calc(st, sin);
        CHECK(!r_cap.cap_changed && st.cap_bytes == pct60_24 && std::strcmp(r_cap.reason, "aimd-calm-capped") == 0);
    }
}

void test_aimd_24gb_partial_unwire_projected_wc_and_os_wired_obs() {
    constexpr uint64_t kRam24 = 24 * GiB;
    constexpr uint64_t kWrec24 = uint64_t(18186) * MiB;
    const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(kRam24, kWrec24);

    // 1. metal_aimd_seed_boot_os_wired_calc() & metal_aimd_observe_os_wired_calc() edge cases.
    {
        // (a) Boot seeding uses vm.wired_bytes directly (never subtracts unwired boot metal_alloc,
        //     working identically whether boot metal_alloc is 0, 3000M, or 4000M).
        MetalAimdState boot_st{};
        boot_st.idle_wired_min_bytes = 1234 * MiB;
        MetalVmSample vm{};
        vm.valid = false;
        vm.wired_bytes = 3500 * MiB;
        metal_aimd_seed_boot_os_wired_calc(boot_st, vm);
        CHECK(boot_st.known_os_wired_bytes == UINT64_MAX && boot_st.idle_wired_min_bytes == UINT64_MAX);

        vm.valid = true;
        vm.wired_bytes = 3217 * MiB;
        metal_aimd_seed_boot_os_wired_calc(boot_st, vm);
        CHECK(boot_st.known_os_wired_bytes == 3217 * MiB && boot_st.idle_wired_min_bytes == UINT64_MAX);
        // Even with 3000M or 4000M unwired boot allocations, boot_st.known_os_wired_bytes stays vm.wired_bytes.
        metal_aimd_observe_os_wired_calc(boot_st.known_os_wired_bytes, boot_st.idle_wired_min_bytes,
                                         vm, size_t(3000) * MiB, 0);
        CHECK(boot_st.known_os_wired_bytes == 3217 * MiB);
        metal_aimd_observe_os_wired_calc(boot_st.known_os_wired_bytes, boot_st.idle_wired_min_bytes,
                                         vm, size_t(4000) * MiB, 0);
        CHECK(boot_st.known_os_wired_bytes == 3217 * MiB && boot_st.idle_wired_min_bytes == 3217 * MiB);

        // (b) !vm.valid and pending_wired_freed > 0 never corrupt known_os_wired_bytes.
        uint64_t os_wired = 3500 * MiB;
        uint64_t idle_min = UINT64_MAX;
        vm.valid = false;
        vm.wired_bytes = 20000 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 3500 * MiB && idle_min == UINT64_MAX);

        vm.valid = true;
        vm.wired_bytes = 15000 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 1024 * MiB);
        CHECK(os_wired == 3500 * MiB && idle_min == UINT64_MAX);

        // (c) Monotonic upward invariant under partial unwire where vm.wired >= metal_allocated_bytes:
        //     boot_os_wired=3500M, m_alloc=8000M, wired_metal=4500M -> vm.wired=8000M -> active_os_wired=0M.
        //     known_os_wired_bytes MUST remain 3500M (NEVER poisoned downward to 0M)!
        vm.wired_bytes = 8000 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 3500 * MiB && idle_min == UINT64_MAX);

        // Poll 2 after partial unwire: vm.wired=7500M, m_alloc=8000M, cp=7200M ->
        // projected_wired = max(7500, 3500 + 8000) = 11500M, projected_wc = 18700M (76.1% > 76%) -> Hold!
        MetalVmSample vm_p2{};
        vm_p2.valid = true;
        vm_p2.wired_bytes = 7500 * MiB;
        vm_p2.compressor_bytes = 7200 * MiB;
        vm_p2.reclaimable_bytes = 6000 * MiB;
        vm_p2.pressure_level = kMetalVmPressureNormal;
        MetalAimdTelemetry tel_p2{};
        const MetalAimdSignal sig_p2 = metal_aimd_classify_with_telemetry_calc(
            vm_p2, 0, 0, 0, 0, 7200 * MiB, kRam24, kWrec24, 0, 5000, 0, 0, 5000,
            size_t(8000) * MiB, 5000 * MiB, env24.host_reserve_bytes, tel_p2,
            /*was_unwired_idle=*/false, os_wired, idle_min);
        CHECK(sig_p2 == MetalAimdSignal::Hold && tel_p2.unwired_idle &&
              std::strcmp(tel_p2.sub_reason, "unwired-idle") == 0);

        // (d) True active OS wired growth (wired = 8000M + 4100M) raises known_os_wired_bytes monotonically
        //     from 3500M -> 4100M and resets idle_wired_min_bytes to UINT64_MAX.
        idle_min = 3100 * MiB;
        vm.wired_bytes = (8000 + 4100) * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 4100 * MiB && idle_min == UINT64_MAX);

        // (e) Continuous unwired_idle stretch tracks min eff_wired (7142M -> 3200M -> stays 3200M on 7200M jump).
        vm.wired_bytes = 7142 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 4100 * MiB && idle_min == 7142 * MiB);
        vm.wired_bytes = 3200 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 4100 * MiB && idle_min == 3200 * MiB);
        vm.wired_bytes = 7200 * MiB;
        metal_aimd_observe_os_wired_calc(os_wired, idle_min, vm, size_t(8000) * MiB, 0);
        CHECK(os_wired == 4100 * MiB && idle_min == 3200 * MiB);
    }

    // 2. Partial-unwire de-double-counting & concurrent GPU app wired growth on 24 GiB UMA:
    //    boot_os_wired=3217M, eff_w=7142M, m_alloc=7901M, cp=4943M, fb=5111M:
    //    - Without known_os_wired (UINT64_MAX): projected_wc = 7142 + 7901 + 4943 = 19986M (81.3% >= 76%) -> Hold.
    //    - With known_os_wired=3217M: projected_wired = max(7142, 3217 + 7901) = 11118M,
    //      projected_wc = 16061M (65.4% < 76% and < 70%) -> Calm ("idle-calm")!
    {
        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = 7142 * MiB;
        vm.compressor_bytes = 4943 * MiB;
        vm.reclaimable_bytes = 6000 * MiB;
        vm.swap_used_bytes = 2 * GiB;
        vm.pressure_level = kMetalVmPressureNormal;
        vm.swapout_bytes = 100 * MiB;
        vm.compressions_bytes = 1000 * MiB;
        vm.decompressions_bytes = 1000 * MiB;

        MetalAimdTelemetry tel_old{};
        const MetalAimdSignal sig_old = metal_aimd_classify_with_telemetry_calc(
            vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4943 * MiB,
            kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
            size_t(7901) * MiB, 5111 * MiB, env24.host_reserve_bytes, tel_old,
            /*was_unwired_idle=*/false, /*known_os_wired_bytes=*/UINT64_MAX);
        CHECK(sig_old == MetalAimdSignal::Hold && tel_old.unwired_idle &&
              std::strcmp(tel_old.sub_reason, "unwired-idle") == 0);

        MetalAimdTelemetry tel_new{};
        const MetalAimdSignal sig_new = metal_aimd_classify_with_telemetry_calc(
            vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4943 * MiB,
            kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
            size_t(7901) * MiB, 5111 * MiB, env24.host_reserve_bytes, tel_new,
            /*was_unwired_idle=*/false, /*known_os_wired_bytes=*/3217 * MiB);
        CHECK(sig_new == MetalAimdSignal::Calm && tel_new.unwired_idle &&
              std::strcmp(tel_new.sub_reason, "idle-calm") == 0);

        // Wrapper metal_aimd_classify_pressure_calc forwards known_os_wired_bytes & idle_wired_min_bytes identically.
        const char* sub_p = nullptr;
        CHECK(metal_aimd_classify_pressure_calc(
                  vm, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4943 * MiB,
                  kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(7901) * MiB, 5111 * MiB, env24.host_reserve_bytes, &sub_p,
                  false, 3217 * MiB, UINT64_MAX) == MetalAimdSignal::Calm);
        CHECK(sub_p && std::strcmp(sub_p, "idle-calm") == 0);

        // Concurrent GPU app wires +4000M while continuously unwired_idle:
        // known_os_wired=3200M, idle_wired_min=3200M, eff_wired=7200M, m_alloc=9500M, cp=3500M ->
        // idle_ext_wired_growth=4000M, eff_os_wired=7200M, projected_wc=20200M (82.2% > 76%) -> Hold!
        MetalVmSample vm_ext_gpu = vm;
        vm_ext_gpu.wired_bytes = 7200 * MiB;
        vm_ext_gpu.compressor_bytes = 3500 * MiB;
        MetalAimdTelemetry tel_ext{};
        const MetalAimdSignal sig_ext = metal_aimd_classify_with_telemetry_calc(
            vm_ext_gpu, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3500 * MiB,
            kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
            size_t(9500) * MiB, 5000 * MiB, env24.host_reserve_bytes, tel_ext,
            /*was_unwired_idle=*/true, /*known_os_wired_bytes=*/3200 * MiB,
            /*idle_wired_min_bytes=*/3200 * MiB);
        CHECK(sig_ext == MetalAimdSignal::Hold && tel_ext.unwired_idle &&
              std::strcmp(tel_ext.sub_reason, "unwired-idle") == 0);
        CHECK(metal_aimd_classify_pressure_calc(
                  vm_ext_gpu, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 3500 * MiB,
                  kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(9500) * MiB, 5000 * MiB, env24.host_reserve_bytes, &sub_p,
                  /*was_unwired_idle=*/true, 3200 * MiB, 3200 * MiB) == MetalAimdSignal::Hold);

        // Higher-allocation partial unwire (m_alloc=9500M, eff_w=8200M, cp=4500M, os_w=3217M):
        // old projected_wc = 22200M (90.3% -> Hold), new projected_wc = 3217+9500+4500 = 17217M (70.1% < 76% -> Calm).
        MetalVmSample vm_turn5 = vm;
        vm_turn5.wired_bytes = 8200 * MiB;
        vm_turn5.compressor_bytes = 4500 * MiB;
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_turn5, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4500 * MiB,
                  kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(9500) * MiB, 4800 * MiB, env24.host_reserve_bytes, tel_old,
                  false, UINT64_MAX) == MetalAimdSignal::Hold);
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_turn5, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4500 * MiB,
                  kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(9500) * MiB, 4800 * MiB, env24.host_reserve_bytes, tel_new,
                  false, 3217 * MiB) == MetalAimdSignal::Calm);
        CHECK(std::strcmp(tel_new.sub_reason, "idle-calm") == 0);

        // Full unwire with high compressor (os_w=3158M, eff_w=2622M < os_w, m_alloc=11868M, cp=6149M):
        // min(2622, 3158)=2622, projected_wired=14490M, projected_wc=20639M (84.0% > 76%) -> STILL Hold!
        MetalVmSample vm_full = vm;
        vm_full.wired_bytes = 2622 * MiB;
        vm_full.compressor_bytes = 6149 * MiB;
        MetalAimdTelemetry tel_full{};
        const MetalAimdSignal sig_full = metal_aimd_classify_with_telemetry_calc(
            vm_full, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 6149 * MiB,
            kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
            size_t(11868) * MiB, 4500 * MiB, env24.host_reserve_bytes, tel_full,
            false, 3158 * MiB);
        CHECK(sig_full == MetalAimdSignal::Hold && tel_full.unwired_idle &&
              std::strcmp(tel_full.sub_reason, "unwired-idle") == 0);

        // eff_wired < known_os_wired_bytes clamps cleanly via std::min so projection never overstates beyond
        // eff_wired + m_alloc: eff_w=2000M, os_w=5000M, m_alloc=10000M, cp=5000M -> projected_wc=17000M < 76% -> Calm.
        MetalVmSample vm_clamp = vm;
        vm_clamp.wired_bytes = 2000 * MiB;
        vm_clamp.compressor_bytes = 5000 * MiB;
        MetalAimdTelemetry tel_clamp{};
        CHECK(metal_aimd_classify_with_telemetry_calc(
                  vm_clamp, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 5000 * MiB,
                  kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
                  size_t(10000) * MiB, 5000 * MiB, env24.host_reserve_bytes, tel_clamp,
                  false, 5000 * MiB) == MetalAimdSignal::Calm);
        CHECK(std::strcmp(tel_clamp.sub_reason, "idle-calm") == 0);

        // Active host squeeze while unwired_idle (fb < host_reserve + swapout/swap_used surge) STILL fires
        // Severe ("idle-host-squeeze") before calm_metrics even when projected_wc < 76%!
        MetalVmSample vm_sq = vm;
        vm_sq.swapout_bytes = 220 * MiB; // dso = 120M > 64M
        vm_sq.swap_used_bytes = 2 * GiB + 80 * MiB; // dsw_u = 80M > 48M
        MetalAimdTelemetry tel_sq{};
        const MetalAimdSignal sig_sq = metal_aimd_classify_with_telemetry_calc(
            vm_sq, 100 * MiB, 100 * MiB, 1000 * MiB, 1000 * MiB, 4943 * MiB,
            kRam24, kWrec24, 0, 5000, 2 * GiB, 2 * GiB, 5000,
            size_t(7901) * MiB, /*fb < reserve*/ 1500 * MiB, env24.host_reserve_bytes, tel_sq,
            false, 3217 * MiB);
        CHECK(sig_sq == MetalAimdSignal::Severe && tel_sq.unwired_idle &&
              std::strcmp(tel_sq.sub_reason, "idle-host-squeeze") == 0);
    }

    // 3. Outside (18, 28] GiB (0, 16 GiB, 18 GiB, 28 GiB + 1, 32 GiB, 64 GiB): 100% byte-identical even
    //    when known_os_wired_bytes and idle_wired_min_bytes are provided.
    for (uint64_t ram : {uint64_t(0), 16 * GiB, 18 * GiB, 28 * GiB + 1, 32 * GiB, 64 * GiB}) {
        const MetalAimdEnvelope env = metal_aimd_envelope_calc(ram, 0);
        const uint64_t m_alloc = ram > 0 ? metal_pct_u64(ram, 35) : uint64_t(6000) * MiB;
        const uint64_t eff_w = m_alloc - uint64_t(512) * MiB; // partial unwire (unwired_idle == true)
        const uint64_t cp = ram > 0 ? metal_pct_u64(ram, 20) : uint64_t(3000) * MiB;
        const uint64_t low_os_w = ram > 0 ? metal_pct_u64(ram, 10) : uint64_t(1024) * MiB;
        MetalVmSample vm{};
        vm.valid = true;
        vm.wired_bytes = eff_w;
        vm.compressor_bytes = cp;
        vm.reclaimable_bytes = 4 * GiB;
        vm.pressure_level = kMetalVmPressureNormal;

        MetalAimdTelemetry tel_base{}, tel_with_os{};
        const MetalAimdSignal s_base = metal_aimd_classify_with_telemetry_calc(
            vm, 0, 0, 0, 0, cp, ram, 0, 0, 5000, 0, 0, 5000,
            size_t(m_alloc), 4 * GiB, env.host_reserve_bytes, tel_base, false, UINT64_MAX, UINT64_MAX);
        const MetalAimdSignal s_with_os = metal_aimd_classify_with_telemetry_calc(
            vm, 0, 0, 0, 0, cp, ram, 0, 0, 5000, 0, 0, 5000,
            size_t(m_alloc), 4 * GiB, env.host_reserve_bytes, tel_with_os, true, low_os_w, low_os_w);
        CHECK(s_base == s_with_os);
        CHECK(std::strcmp(tel_base.sub_reason, tel_with_os.sub_reason) == 0);
        if (ram > 0) {
            CHECK(s_with_os == MetalAimdSignal::Hold &&
                  std::strcmp(tel_with_os.sub_reason, "unwired-idle") == 0);
        }
    }

    // 4. metal_evaluate_aimd_mind_calc() reads/writes st.known_os_wired_bytes & st.idle_wired_min_bytes directly:
    //    - Catches concurrent GPU app wired growth across consecutive unwired_idle polls.
    //    - Raises st.known_os_wired_bytes monotonically on active frames (never lowers on partial unwire).
    //    - Skips updates when unreclaimed pending_wired_freed > 0.
    {
        MetalAimdState st{true, size_t(9516) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalVmSample boot_vm{};
        boot_vm.valid = true;
        boot_vm.wired_bytes = 3200 * MiB;
        metal_aimd_seed_boot_os_wired_calc(st, boot_vm);

        MetalAimdMindInput in{};
        in.env = env24;
        in.free_vram_bytes = 8 * GiB;
        in.reserve_bytes = size_t(256) * MiB;
        in.total_ram_bytes = kRam24;
        in.rec_wset_bytes = kWrec24;
        in.vm.valid = true;
        in.vm.wired_bytes = 3200 * MiB;
        in.vm.compressor_bytes = 3500 * MiB;
        in.vm.reclaimable_bytes = 6000 * MiB;
        in.vm.pressure_level = kMetalVmPressureNormal;
        in.vm.proc_phys_footprint_valid = true;
        in.vm.proc_phys_footprint_bytes = 9500 * MiB;
        in.file_backed_avail_bytes = 5111 * MiB;
        in.prev_swapout_bytes = 0;
        in.swapout_window_base_bytes = 0;
        in.prev_swap_used_bytes = 0;
        in.swap_used_window_base_bytes = 0;
        in.prev_comp_ops_bytes = 0;
        in.prev_decomp_ops_bytes = 0;
        in.prev_comp_pool_bytes = 3500 * MiB;
        in.held_cache_bytes = size_t(4500) * MiB;
        in.metal_allocated_bytes = size_t(9500) * MiB;
        in.now_ms = 10000;
        in.rate_anchor_ms = 5000;
        in.swapout_win_start_ms = 5000;
        in.sample_spacing_ms = 5000;
        in.was_unwired_idle = false;

        // Idle poll 1 (eff_wired=3200M): Calm ("idle-calm"), records idle_wired_min_bytes = 3200M.
        const auto r1 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(r1.signal == MetalAimdSignal::Calm && r1.telemetry.unwired_idle &&
              std::strcmp(r1.telemetry.sub_reason, "idle-calm") == 0);
        CHECK(st.known_os_wired_bytes == 3200 * MiB && st.idle_wired_min_bytes == 3200 * MiB);

        // Idle poll 2 (concurrent GPU app wires +4000M -> eff_wired=7200M):
        // projected_wc = 7200 + 9500 + 3500 = 20200M (82.2% > 76%) -> Hold!
        in.was_unwired_idle = true;
        in.vm.wired_bytes = 7200 * MiB;
        in.now_ms = 15000;
        const auto r2 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(r2.signal == MetalAimdSignal::Hold && r2.telemetry.unwired_idle &&
              std::strcmp(r2.telemetry.sub_reason, "unwired-idle") == 0);
        CHECK(st.idle_wired_min_bytes == 3200 * MiB);

        // Active frame with partial unwire (wired=9500M >= m_alloc=9500M -> active_os_wired=0M):
        // MUST NOT reduce known_os_wired_bytes below 3200M, and resets idle_wired_min_bytes = UINT64_MAX!
        in.vm.wired_bytes = 9500 * MiB;
        in.now_ms = 20000;
        const auto r3 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(!r3.telemetry.unwired_idle && st.known_os_wired_bytes == 3200 * MiB &&
              st.idle_wired_min_bytes == UINT64_MAX);

        // Active frame with real OS wired growth (wired = 9500M + 3600M): raises known_os_wired_bytes -> 3600M.
        in.was_unwired_idle = false;
        in.vm.wired_bytes = (9500 + 3600) * MiB;
        in.now_ms = 25000;
        const auto r4 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(!r4.telemetry.unwired_idle && st.known_os_wired_bytes == 3600 * MiB &&
              st.idle_wired_min_bytes == UINT64_MAX);

        // Active frame with unreclaimed pending wired free does NOT corrupt st.known_os_wired_bytes.
        in.vm.wired_bytes = (9500 + 6000) * MiB;
        in.pending.freed_bytes = size_t(1024) * MiB;
        in.pending.pre_vm = in.vm;
        in.pending.pre_file_backed = 5111 * MiB;
        in.now_ms = 30000;
        (void) metal_evaluate_aimd_mind_calc(st, in);
        CHECK(st.known_os_wired_bytes == 3600 * MiB);

        // Active frame with external_reserve_bytes > 0 (e.g. concurrent vision process) MUST NOT raise
        // known_os_wired_bytes, while still resetting idle_wired_min_bytes = UINT64_MAX.
        in.pending = {};
        st.idle_wired_min_bytes = 3200 * MiB;
        in.external_reserve_bytes = size_t(2048) * MiB;
        in.vm.wired_bytes = (9500 + 6000) * MiB;
        in.now_ms = 35000;
        const auto r5 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(!r5.telemetry.unwired_idle && st.known_os_wired_bytes == 3600 * MiB &&
              st.idle_wired_min_bytes == UINT64_MAX);

        // Direct metal_aimd_observe_os_wired_calc() with allow_os_wired_raise == false (e.g. untracked free)
        // resets idle_wired_min_bytes on !unwired_idle without raising known_os_wired_bytes.
        st.idle_wired_min_bytes = 3200 * MiB;
        metal_aimd_observe_os_wired_calc(
            st.known_os_wired_bytes, st.idle_wired_min_bytes,
            in.vm, in.metal_allocated_bytes, /*pending_wired_freed=*/0, /*allow_os_wired_raise=*/false);
        CHECK(st.known_os_wired_bytes == 3600 * MiB && st.idle_wired_min_bytes == UINT64_MAX);

        // Seeded unwired_idle end_read (eff_wired=3200M) followed immediately by idle poll #1 with +4000M
        // external GPU app wired growth (eff_wired=7200M, m_alloc=9500M, cp=3500M) -> Hold (NOT Calm!),
        // and preserves idle_wired_min_bytes == 3200M (never locks at 7200M).
        st.known_os_wired_bytes = 3200 * MiB;
        st.idle_wired_min_bytes = 3200 * MiB;
        in.external_reserve_bytes = 0;
        in.was_unwired_idle = true;
        in.vm.wired_bytes = 7200 * MiB;
        in.vm.compressor_bytes = 3500 * MiB;
        in.now_ms = 40000;
        const auto r6 = metal_evaluate_aimd_mind_calc(st, in);
        CHECK(r6.signal == MetalAimdSignal::Hold && r6.telemetry.unwired_idle &&
              std::strcmp(r6.telemetry.sub_reason, "unwired-idle") == 0);
        CHECK(st.idle_wired_min_bytes == 3200 * MiB);
    }
}

void test_aimd_24gb_end_read_step_recovery() {
    constexpr uint64_t kRam24 = 24 * GiB;
    constexpr uint64_t kWrec24 = uint64_t(18186) * MiB;
    const MetalAimdEnvelope env24 = metal_aimd_envelope_calc(kRam24, kWrec24);
    const size_t kStart24 = env24.start_cap_bytes; // 14,090 MiB
    const uint64_t kBaseNeed = uint64_t(env24.host_reserve_bytes) + uint64_t(env24.ai_step_bytes);

    MetalAimdTelemetry idle_tel{};
    idle_tel.unwired_idle = true;
    idle_tel.sub_reason = "idle-calm";

    // 1. Depressed boot cap (9,516 MiB) climbs smoothly across consecutive calm turns back to start_cap (14,090 MiB),
    //    clearing idle_ai_pending on each real prompt turn while preserving freshly seeded idle_wired_min_bytes,
    //    and stopping strictly at 14,090 MiB.
    {
        MetalAimdState st{true, size_t(9516) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        st.idle_ai_pending = true; // Simulate latched idle_ai_pending from an earlier idle step.
        st.idle_wired_min_bytes = 3200 * MiB; // Freshly seeded by metal_aimd_observe_os_wired_calc() before step.

        uint64_t now_ms = 10000;
        int steps = 0;
        while (st.cap_bytes < kStart24 && steps < 40) {
            const size_t before = st.cap_bytes;
            // Confirm sample (clears idle_ai_pending, preserves seeded idle_wired_min_bytes, increments streak 0 -> 1).
            const auto r_confirm = metal_aimd_end_read_step_calc(
                st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
                /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
                /*external_reserve_bytes=*/0, kRam24, now_ms, /*sample_spacing_ms=*/5000);
            CHECK(!r_confirm.cap_changed && !st.idle_ai_pending && st.idle_wired_min_bytes == 3200 * MiB &&
                  std::strcmp(r_confirm.reason, "aimd-calm-confirm") == 0);

            // Rapid follow-up (< sample_spacing_ms) does not double-count calm_streak.
            const auto r_too_soon = metal_aimd_end_read_step_calc(
                st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
                /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
                /*external_reserve_bytes=*/0, kRam24, now_ms + 2000, /*sample_spacing_ms=*/5000);
            CHECK(!r_too_soon.cap_changed && std::strcmp(r_too_soon.reason, "aimd-calm-confirm") == 0);

            // Spaced calm turn (>= 5000 ms) steps cap up by +512 MiB (clamped at 14,090 MiB) and latches idle_ai_pending.
            now_ms += 5000;
            const auto r_step = metal_aimd_end_read_step_calc(
                st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
                /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
                /*external_reserve_bytes=*/0, kRam24, now_ms, /*sample_spacing_ms=*/5000);
            CHECK(r_step.cap_increased && std::strcmp(r_step.reason, "aimd-ai") == 0);
            CHECK(st.cap_bytes == std::min(kStart24, before + env24.ai_step_bytes));
            CHECK(st.idle_ai_pending && st.idle_wired_min_bytes == 3200 * MiB);
            now_ms += 5000;
            ++steps;
        }
        CHECK(st.cap_bytes == kStart24); // Reached 14,090 MiB in 9 AI steps (4574 MiB / 512 MiB = 9).
        CHECK(steps == 9);

        // Further calm turns while unwired_idle=true MUST stop strictly at 14,090 MiB (zero creep above ceiling),
        // preserving seeded idle_wired_min_bytes for the upcoming idle stretch.
        for (int i = 0; i < 4; ++i) {
            now_ms += 5000;
            st.idle_wired_min_bytes = 3200 * MiB;
            const auto r_cap = metal_aimd_end_read_step_calc(
                st, env24, MetalAimdSignal::Calm, idle_tel, 10 * GiB, 10 * GiB, st.cap_bytes,
                /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
                /*external_reserve_bytes=*/0, kRam24, now_ms, /*sample_spacing_ms=*/5000);
            CHECK(!r_cap.cap_changed && st.cap_bytes == kStart24 && !st.idle_ai_pending &&
                  st.idle_wired_min_bytes == 3200 * MiB &&
                  std::strcmp(r_cap.reason, "aimd-end-read-noop") == 0);
        }
    }

    // 2. Non-prompt end_read (was_prompt_active == false) MUST NOT clear idle_ai_pending or idle_wired_min_bytes.
    {
        MetalAimdState st{true, size_t(10000) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        st.idle_ai_pending = true;
        st.idle_wired_min_bytes = 3200 * MiB;
        const auto r = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
            /*was_prompt_active=*/false, /*allow_grow=*/true, /*all_cached=*/false,
            /*external_reserve_bytes=*/0, kRam24, 10000, 5000);
        CHECK(!r.cap_changed && st.idle_ai_pending && st.idle_wired_min_bytes == 3200 * MiB &&
              std::strcmp(r.reason, "aimd-idle-ai-pending") == 0);
    }

    // 3. Non-Calm signals (Hold / Mild / Severe / Emergency): NEVER step cap or trigger MD,
    //    ALWAYS reset calm_streak == 0 and last_calm_ms == UINT64_MAX; only Hold with was_prompt_active
    //    clears idle_ai_pending; seeded idle_wired_min_bytes is preserved across all signals.
    {
        for (MetalAimdSignal sig :
             {MetalAimdSignal::Hold, MetalAimdSignal::Mild, MetalAimdSignal::Severe, MetalAimdSignal::Emergency}) {
            MetalAimdState st{true, size_t(10000) * MiB, env24.calm_cap_bytes, 1, 5000, 0, 0, UINT64_MAX};
            st.idle_ai_pending = true;
            st.idle_wired_min_bytes = 3200 * MiB;
            const auto r = metal_aimd_end_read_step_calc(
                st, env24, sig, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
                /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
                /*external_reserve_bytes=*/0, kRam24, 15000, 5000);
            CHECK(!r.cap_changed && !r.cap_decreased && st.cap_bytes == size_t(10000) * MiB &&
                  std::strcmp(r.reason, "aimd-end-read-noop") == 0);
            CHECK(st.calm_streak == 0 && st.last_calm_ms == UINT64_MAX);
            CHECK(st.idle_wired_min_bytes == 3200 * MiB);
            if (sig == MetalAimdSignal::Hold) {
                CHECK(!st.idle_ai_pending);
            } else {
                CHECK(st.idle_ai_pending);
            }
        }
    }

    // 4. Safety gates: growth_cooldown (allow_grow=false), backoff_until_ms, external_reserve_bytes > 0,
    //    all_cached, low eff_file_backed, low post_avail.
    {
        // (a) growth_cooldown / allow_refill=false (allow_grow == false) blocks AI step and preserves calm_streak
        //     and seeded idle_wired_min_bytes, while still clearing idle_ai_pending after a clean prompt.
        MetalAimdState st_cd{true, size_t(10000) * MiB, env24.calm_cap_bytes, 1, 5000, 0, 0, UINT64_MAX};
        st_cd.idle_ai_pending = true;
        st_cd.idle_wired_min_bytes = 3200 * MiB;
        const auto r_cd = metal_aimd_end_read_step_calc(
            st_cd, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st_cd.cap_bytes,
            /*was_prompt_active=*/true, /*allow_grow=*/false, /*all_cached=*/false,
            0, kRam24, 15000, 5000);
        CHECK(!r_cd.cap_changed && st_cd.cap_bytes == size_t(10000) * MiB && st_cd.calm_streak == 1 &&
              !st_cd.idle_ai_pending && st_cd.idle_wired_min_bytes == 3200 * MiB &&
              std::strcmp(r_cd.reason, "aimd-calm-paused") == 0);

        // (b) Post-MD backoff_until_ms blocks AI recovery until backoff expires.
        MetalAimdState st{true, size_t(10000) * MiB, env24.calm_cap_bytes, 0, UINT64_MAX,
                          /*backoff_until_ms=*/30000, 1, 10000};
        const auto r_bo = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
            true, true, false, 0, kRam24, 25000, 5000);
        CHECK(!r_bo.cap_changed && std::strcmp(r_bo.reason, "aimd-backoff") == 0);

        // (c) external_reserve_bytes > 0 blocks AI.
        st.backoff_until_ms = 0;
        const auto r_ext = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
            true, true, false, /*external_reserve_bytes=*/size_t(1024) * MiB, kRam24, 35000, 5000);
        CHECK(!r_ext.cap_changed && std::strcmp(r_ext.reason, "aimd-calm-capped") == 0);

        // (d) all_cached == true blocks AI.
        const auto r_all = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, st.cap_bytes,
            true, true, /*all_cached=*/true, 0, kRam24, 35000, 5000);
        CHECK(!r_all.cap_changed && std::strcmp(r_all.reason, "aimd-all-cached") == 0);

        // (e) eff_file_backed < need_avail blocks AI while unwired_idle.
        const auto r_low_fb = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, kBaseNeed - 1, st.cap_bytes,
            true, true, false, 0, kRam24, 35000, 5000);
        CHECK(!r_low_fb.cap_changed && std::strcmp(r_low_fb.reason, "aimd-low-headroom") == 0);

        // (f) post_avail < need_avail blocks AI.
        const auto r_low_av = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, kBaseNeed - 1, 6 * GiB, st.cap_bytes,
            true, true, false, 0, kRam24, 35000, 5000);
        CHECK(!r_low_av.cap_changed && std::strcmp(r_low_av.reason, "aimd-low-headroom") == 0);
    }

    // 4b. Post-external-pressure (ram-hog exit) 2-turn recovery with 15 s spacing (> sample_spacing_ms = 5 s):
    //     after external MD retreated cap below ssthresh and cooldown/backoff expired, two consecutive calm
    //     short-prompt end_read turns 15 s apart advance calm_streak 0 -> 1 -> 2 and raise cap by +512 MiB.
    {
        MetalAimdState st{true, kStart24, env24.calm_cap_bytes, 0, UINT64_MAX, 0, 0, UINT64_MAX};
        MetalAimdStepInput md{};
        md.env = env24;
        md.signal = MetalAimdSignal::Severe;
        md.eff_proc_fp = kStart24;
        md.proc_fp_growing = false; // external pressure -> ssthresh stays at kStart24
        md.now_ms = 100000;
        md.total_ram_bytes = kRam24;
        const auto r_md = metal_aimd_step_calc(st, md);
        CHECK(r_md.cap_decreased && st.cap_bytes < kStart24 && st.ssthresh_bytes == kStart24);
        CHECK(st.backoff_until_ms == 120000 && st.calm_streak == 0);
        const size_t cap_after_md = st.cap_bytes;

        // Turn 1 at t=140s (after 30 s shrink cooldown + 20 s backoff): calm_streak 0 -> 1.
        const auto t1 = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, cap_after_md,
            /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
            0, kRam24, /*now_ms=*/140000, /*sample_spacing_ms=*/5000);
        CHECK(!t1.cap_changed && st.calm_streak == 1 && st.last_calm_ms == 140000 &&
              std::strcmp(t1.reason, "aimd-calm-confirm") == 0);

        // Turn 2 at t=155s (15 s later >= 5 s sample_spacing_ms): calm_streak 1 -> 2 -> AI +512 MiB!
        const auto t2 = metal_aimd_end_read_step_calc(
            st, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, cap_after_md,
            /*was_prompt_active=*/true, /*allow_grow=*/true, /*all_cached=*/false,
            0, kRam24, /*now_ms=*/155000, /*sample_spacing_ms=*/5000);
        CHECK(t2.cap_increased && std::strcmp(t2.reason, "aimd-ai") == 0);
        CHECK(st.cap_bytes == std::min(kStart24, cap_after_md + env24.ai_step_bytes));
        CHECK(st.calm_streak == 0 && st.md_streak == 0 && st.idle_ai_pending);
    }

    // 5. Strict tier & init gating: no-op on !st.initialized, total_ram == 0, <= 18 GiB, and > 28 GiB.
    {
        MetalAimdState uninit{};
        uninit.initialized = false;
        uninit.cap_bytes = size_t(9516) * MiB;
        uninit.idle_ai_pending = true;
        uninit.idle_wired_min_bytes = 3200 * MiB;
        const auto r_uninit = metal_aimd_end_read_step_calc(
            uninit, env24, MetalAimdSignal::Calm, idle_tel, 6 * GiB, 6 * GiB, uninit.cap_bytes,
            true, true, false, 0, kRam24, 10000, 5000);
        CHECK(!r_uninit.cap_changed && uninit.idle_ai_pending && uninit.idle_wired_min_bytes == 3200 * MiB &&
              std::strcmp(r_uninit.reason, "aimd-end-read-noop") == 0);

        for (uint64_t ram : {uint64_t(0), 16 * GiB, 18 * GiB, 28 * GiB + 1, 32 * GiB, 64 * GiB}) {
            const MetalAimdEnvelope env = metal_aimd_envelope_calc(ram, 0);
            const size_t init_cap =
                env.start_cap_bytes != SIZE_MAX ? (env.start_cap_bytes - size_t(1024) * MiB) : SIZE_MAX;
            MetalAimdState st{true, init_cap, env.calm_cap_bytes, 1, 5000, 0, 0, UINT64_MAX};
            st.idle_ai_pending = true;
            st.idle_wired_min_bytes = 3200 * MiB;
            const auto r = metal_aimd_end_read_step_calc(
                st, env, MetalAimdSignal::Calm, idle_tel, 10 * GiB, 10 * GiB,
                init_cap == SIZE_MAX ? size_t(4096) * MiB : init_cap,
                true, true, false, 0, ram, 15000, 5000);
            CHECK(!r.cap_changed && st.cap_bytes == init_cap && st.calm_streak == 1 && st.idle_ai_pending &&
                  st.idle_wired_min_bytes == 3200 * MiB &&
                  std::strcmp(r.reason, "aimd-end-read-noop") == 0);
        }
    }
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
    test_proc_fp_growth_thresholds_and_failsafe();
    test_external_swap_burst_proc_fp_guard_and_invariants();
    test_proc_fp_calm_rebaseline_plateau_vs_creep();
    test_aimd_envelope_all_ram_tiers();
    test_aimd_initial_cap_clamping();
    test_aimd_four_signal_pressure_classifier();
    test_aimd_smooth_avail_no_cliff();
    test_aimd_state_machine_and_dirty_desktop_lifecycle();
    test_aimd_pending_free_fp_and_two_layer_kv_admission();
    test_aimd_tier_predicate_and_default_off_gate();
    test_aimd_midgen_per_step_rate_vs_swapout_window();
    test_aimd_rate_window_and_polling_cadence();
    test_aimd_calm_swapout_rebaseline_decoupled_from_static_swap();
    test_aimd_v3_silicon_matrix_and_unwired_idle();
    test_aimd_v3_p0_p1_invariants();
    test_aimd_v5_churn_pressure_gate();
    test_aimd_external_wired_vs_self_fp_reconciliation();
    test_aimd_pool_reseed_memory_limit_and_evictable_cache();
    test_aimd_double_external_hog_md_recovery_and_circuit_breaker();
    test_aimd_flat_prefill_effective_cap();
    test_auto_pool_plan_and_planned_pool_bytes();
    test_aimd_predict_partial_cache_pending_and_cap_room();
    test_aimd_effective_cap_ram_tier_matrix();
    test_aimd_consecutive_prompt_shrink_pending_free_reconciliation();
    test_aimd_24gb_ai_ceiling_and_unwired_idle_guard();
    test_aimd_24gb_partial_unwire_projected_wc_and_os_wired_obs();
    test_aimd_24gb_end_read_step_recovery();
    std::printf("poly_metal_balanced_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
