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
    std::printf("poly_metal_balanced_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
