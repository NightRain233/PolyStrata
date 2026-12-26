// metal/src/poly/metal_bell_adapt_test.cpp - Host unit tests for adaptive Metal Doorbell
// hysteresis, prompt-prefill EMA reset gating, Apple10 8-core <= 18 GiB tier whitelist,
// and tri-state env override policies.
#include "metal_bell_adapt.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

using strata::poly::metal_detail::MetalBellAdaptConfig;
using strata::poly::metal_detail::MetalBellAdaptState;
using strata::poly::metal_detail::MetalHwTopo;
using strata::poly::metal_detail::is_apple10_8c_16g_streaming_tier;
using strata::poly::metal_detail::is_apple10_m5_16g_bell_tier;
using strata::poly::metal_detail::metal_bell_adapt_initial_state;
using strata::poly::metal_detail::metal_bell_adapt_model_eligible;
using strata::poly::metal_detail::metal_bell_adapt_policy;
using strata::poly::metal_detail::metal_router_flush_auto_policy;
using strata::poly::metal_detail::metal_router_flush_policy;
using strata::poly::metal_detail::parse_optional_bool_str;

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL metal_bell_adapt_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

MetalHwTopo make_topo(bool apple10, bool apple11, int gen, int cores, uint64_t ram_gib) {
    MetalHwTopo t{};
    t.is_apple10 = apple10;
    t.is_apple11 = apple11;
    t.gpu_gen = gen;
    t.gpu_cores = cores;
    t.host_ram_bytes = ram_gib << 30;
    return t;
}

void test_tier_predicate() {
    // Verified target SKU: Apple10, !Apple11, gpu_gen==17, 8 cores, <= 18 GiB RAM.
    const MetalHwTopo a10_8c_16g = make_topo(true, false, 17, 8, 16);
    CHECK(is_apple10_m5_16g_bell_tier(a10_8c_16g));
    CHECK(is_apple10_m5_16g_bell_tier(a10_8c_16g, uint64_t(16) << 30));
    CHECK(is_apple10_m5_16g_bell_tier(a10_8c_16g, uint64_t(18) << 30));
    CHECK(!is_apple10_m5_16g_bell_tier(a10_8c_16g, (uint64_t(18) << 30) + 1));

    // Zero RAM rejected.
    const MetalHwTopo a10_8c_0g = make_topo(true, false, 17, 8, 0);
    CHECK(!is_apple10_m5_16g_bell_tier(a10_8c_0g));
    CHECK(!is_apple10_m5_16g_bell_tier(a10_8c_16g, 0));

    // Unmeasured Apple10 SKUs rejected: 10c, 24 GiB, Pro 20c/64G, Ultra 48c/96G, 7c/9c, 48 GiB.
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 10, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 7, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 9, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 8, 24)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 20, 48)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 20, 64)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 17, 48, 96)));

    // Future Apple11 / gpu_gen != 17 rejected.
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, true, 17, 8, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, true, 18, 8, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 18, 8, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(true, false, 16, 8, 16)));

    // Apple9 (M4 16G, M3 24G, M3 16G) and Apple7/8 (M1/M2) rejected.
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(false, false, 16, 10, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(false, false, 16, 8, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(false, false, 15, 10, 24)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(false, false, 15, 8, 16)));
    CHECK(!is_apple10_m5_16g_bell_tier(make_topo(false, false, 14, 8, 16)));
}

void test_policies_and_overrides() {
    const MetalHwTopo target = make_topo(true, false, 17, 8, 16);
    const MetalHwTopo m4_16g = make_topo(false, false, 16, 10, 16);
    const MetalHwTopo a10_10c = make_topo(true, false, 17, 10, 16);
    const MetalHwTopo a10_24g = make_topo(true, false, 17, 8, 24);
    const MetalHwTopo a10_48g = make_topo(true, false, 17, 20, 48);
    const MetalHwTopo a11 = make_topo(true, true, 17, 8, 16);
    const MetalHwTopo a11_gen18 = make_topo(true, true, 18, 8, 16);

    // Auto mode with autotune=true: ON strictly on target tier, OFF on all others.
    CHECK(metal_bell_adapt_policy(-1, -1, true, target));
    CHECK(metal_router_flush_auto_policy(-1, true, target));

    for (const MetalHwTopo& other : {m4_16g, a10_10c, a10_24g, a10_48g, a11, a11_gen18}) {
        CHECK(!metal_bell_adapt_policy(-1, -1, true, other));
        CHECK(!metal_router_flush_auto_policy(-1, true, other));
    }

    // STRATA_METAL_AUTOTUNE=0 or --no-metal-optimize (metal_auto = metal_optimize && autotune == false)
    // rolls back both auto policies on target tier.
    CHECK(!metal_bell_adapt_policy(-1, -1, false, target));
    CHECK(!metal_router_flush_auto_policy(-1, false, target));
    for (bool metal_optimize : {false, true}) {
        for (bool autotune : {false, true}) {
            const bool metal_auto = metal_optimize && autotune;
            CHECK(metal_bell_adapt_policy(-1, -1, metal_auto, target) == metal_auto);
            CHECK(metal_router_flush_auto_policy(-1, metal_auto, target) == metal_auto);
            CHECK(metal_router_flush_policy(-1, autotune, metal_optimize, target) == metal_auto);
            CHECK(metal_router_flush_policy(0, autotune, metal_optimize, target) == false);
            CHECK(metal_router_flush_policy(1, autotune, metal_optimize, target) == true);
            CHECK(metal_router_flush_policy(-1, autotune, metal_optimize, m4_16g) == false);
        }
    }
    // Verify 1-arg opt-in helper from a10_16g_policy.hpp remains cleanly overloadable and unchanged.
    CHECK(!metal_router_flush_policy(-1));
    CHECK(!metal_router_flush_policy(0));
    CHECK(metal_router_flush_policy(1));
    CHECK(is_apple10_m5_16g_bell_tier(target) == is_apple10_8c_16g_streaming_tier(target));
    CHECK(is_apple10_m5_16g_bell_tier(m4_16g) == is_apple10_8c_16g_streaming_tier(m4_16g));

    // Consistent tri-state parsing for STRATA_METAL_BELL (0/off/false/no -> 0, 1/on/true/yes -> 1, unset/"" -> -1).
    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);
    for (const char* off_v : {"0", "off", "OFF", "false", "no"}) {
        const int tri = parse_optional_bool_str(off_v);
        CHECK(tri == 0);
        CHECK(!metal_bell_adapt_policy(-1, tri, true, target));
        CHECK(!metal_bell_adapt_policy(1, tri, true, target));
    }
    for (const char* on_v : {"1", "on", "ON", "true", "yes"}) {
        const int tri = parse_optional_bool_str(on_v);
        CHECK(tri == 1);
        CHECK(!metal_bell_adapt_policy(-1, tri, true, target));
        CHECK(!metal_bell_adapt_policy(1, tri, true, target));
    }

    // Explicit STRATA_METAL_BELL=0 or =1 ALWAYS disables adaptive switching, even if ADAPT=1.
    CHECK(!metal_bell_adapt_policy(-1, 0, true, target));
    CHECK(!metal_bell_adapt_policy(-1, 1, true, target));
    CHECK(!metal_bell_adapt_policy(1, 0, true, target));
    CHECK(!metal_bell_adapt_policy(1, 1, true, target));
    CHECK(!metal_bell_adapt_policy(0, 0, true, target));
    CHECK(!metal_bell_adapt_policy(0, 1, true, target));

    // Explicit STRATA_METAL_BELL_FORCE=1 ALWAYS disables adaptive switching, even if ADAPT=-1 or 1 on target tier.
    CHECK(!metal_bell_adapt_policy(-1, -1, true, target, /*bell_force=*/true));
    CHECK(!metal_bell_adapt_policy(1, -1, true, target, /*bell_force=*/true));
    CHECK(!metal_bell_adapt_policy(1, -1, false, target, /*bell_force=*/true));
    CHECK(!metal_bell_adapt_policy(0, -1, true, target, /*bell_force=*/true));
    CHECK(!metal_bell_adapt_policy(1, -1, true, m4_16g, /*bell_force=*/true));
    CHECK(metal_bell_adapt_policy(-1, -1, true, target, /*bell_force=*/false));
    CHECK(metal_bell_adapt_policy(1, -1, false, target, /*bell_force=*/false));

    // Explicit STRATA_METAL_BELL_ADAPT=0/1 overrides auto & autotune when STRATA_METAL_BELL is unset.
    CHECK(!metal_bell_adapt_policy(0, -1, true, target));
    CHECK(metal_bell_adapt_policy(1, -1, false, target));
    CHECK(metal_bell_adapt_policy(1, -1, true, m4_16g));
    CHECK(metal_bell_adapt_policy(1, -1, false, m4_16g));
    CHECK(!metal_bell_adapt_policy(0, -1, true, m4_16g));

    // Explicit STRATA_METAL_ROUTER_FLUSH=0/1 overrides auto & autotune on every tier.
    CHECK(!metal_router_flush_auto_policy(0, true, target));
    CHECK(metal_router_flush_auto_policy(1, false, target));
    CHECK(metal_router_flush_auto_policy(1, true, m4_16g));
    CHECK(metal_router_flush_auto_policy(1, false, m4_16g));
    CHECK(!metal_router_flush_auto_policy(0, true, m4_16g));

    // Initial workload state heuristic (warm-biased or deferred workloads start ON; pure streaming starts OFF).
    CHECK(!metal_bell_adapt_initial_state(0.f, 0.f));
    CHECK(!metal_bell_adapt_initial_state(0.f, 0.f, -1));
    CHECK(!metal_bell_adapt_initial_state(-0.5f, 0.f, -1));
    CHECK(metal_bell_adapt_initial_state(0.5f, 0.f, -1));
    CHECK(metal_bell_adapt_initial_state(0.f, 0.05f, -1));
    CHECK(metal_bell_adapt_initial_state(0.5f, 0.05f, -1));
    CHECK(metal_bell_adapt_initial_state(0.f, 0.f, 0));
    CHECK(metal_bell_adapt_initial_state(0.f, 0.f, 1));
    CHECK(metal_bell_adapt_initial_state(0.f, 0.f, 4));

    // Tiny-model exclusion: models with n_moe * n_used < min_experts (64) stay on legacy doorbell.
    CHECK(!metal_bell_adapt_model_eligible(0, 8));
    CHECK(!metal_bell_adapt_model_eligible(40, 0));
    CHECK(!metal_bell_adapt_model_eligible(-1, 8));
    CHECK(!metal_bell_adapt_model_eligible(3, 2));    // tiny synthetic fixture (6 < 64)
    CHECK(!metal_bell_adapt_model_eligible(4, 4));    // tiny synthetic fixture (16 < 64)
    CHECK(!metal_bell_adapt_model_eligible(7, 8));    // 56 < 64
    CHECK(!metal_bell_adapt_model_eligible(63, 1));   // 63 < 64
    CHECK(metal_bell_adapt_model_eligible(8, 8));     // exact boundary 64 >= 64
    CHECK(metal_bell_adapt_model_eligible(32, 2));    // exact boundary 64 >= 64
    CHECK(metal_bell_adapt_model_eligible(24, 4));    // 96 >= 64
    CHECK(metal_bell_adapt_model_eligible(40, 8));    // 320 >= 64
}

void test_spike_immunity_and_hysteresis() {
    const MetalBellAdaptConfig cfg{};

    // Cold streaming (92% hit) starts OFF; two consecutive 99% spikes must stay OFF.
    {
        MetalBellAdaptState st{};
        st.reset_for_workload(false);
        CHECK(!st.bell_enabled);
        CHECK(!st.ema_initialized);
        CHECK(near(st.ema_hit, 0.0));
        CHECK(st.updates == 0 && st.switches == 0);

        // Pass 0: 920 / 1000 = 92.0% -> initializes EMA to 0.92, stays OFF.
        CHECK(!st.observe_pass(920, 80, cfg));
        CHECK(!st.bell_enabled);
        CHECK(st.ema_initialized);
        CHECK(near(st.ema_hit, 0.92));
        CHECK(st.updates == 1 && st.switches == 0);

        // Spike 1: 990 / 1000 = 99.0% -> EMA = 0.25*0.99 + 0.75*0.92 = 0.9375 < 0.975 -> stays OFF.
        CHECK(!st.observe_pass(990, 10, cfg));
        CHECK(!st.bell_enabled);
        CHECK(near(st.ema_hit, 0.9375));
        CHECK(st.switches == 0);

        // Spike 2: 990 / 1000 = 99.0% -> EMA = 0.25*0.99 + 0.75*0.9375 = 0.950625 < 0.975 -> stays OFF.
        CHECK(!st.observe_pass(990, 10, cfg));
        CHECK(!st.bell_enabled);
        CHECK(near(st.ema_hit, 0.950625));
        CHECK(st.switches == 0);
    }

    // Warm workload (98.7% hit) starts ON; a single 90% dip must stay ON.
    {
        MetalBellAdaptState st{};
        st.reset_for_workload(true);
        CHECK(st.bell_enabled);
        CHECK(!st.ema_initialized);
        CHECK(near(st.ema_hit, 1.0));

        // Pass 0: 987 / 1000 = 98.7% -> initializes EMA to 0.987, stays ON.
        CHECK(!st.observe_pass(987, 13, cfg));
        CHECK(st.bell_enabled);
        CHECK(near(st.ema_hit, 0.987));

        // Dip 1: 900 / 1000 = 90.0% -> EMA = 0.25*0.90 + 0.75*0.987 = 0.96525 >= 0.955 -> stays ON.
        CHECK(!st.observe_pass(900, 100, cfg));
        CHECK(st.bell_enabled);
        CHECK(near(st.ema_hit, 0.96525));
        CHECK(st.switches == 0);
    }

    // Hysteresis deadband [0.955, 0.975) preserves existing state in both directions.
    {
        MetalBellAdaptState st_on{};
        st_on.reset_for_workload(true);
        CHECK(!st_on.observe_pass(965, 35, cfg));
        CHECK(st_on.bell_enabled);
        CHECK(st_on.switches == 0);

        MetalBellAdaptState st_off{};
        st_off.reset_for_workload(false);
        CHECK(!st_off.observe_pass(965, 35, cfg));
        CHECK(!st_off.bell_enabled);
        CHECK(st_off.switches == 0);
    }
}

void test_regime_switch_and_prefill_reset_gating() {
    const MetalBellAdaptConfig cfg{};
    MetalBellAdaptState st{};
    st.reset_for_workload(true);

    // Establish warm 98.7% regime.
    CHECK(!st.observe_pass(987, 13, cfg));
    CHECK(st.bell_enabled);
    CHECK(near(st.ema_hit, 0.987));

    // Genuine drop to 85% flips OFF in 1 pass (0.25*0.85 + 0.75*0.987 = 0.95275 < 0.955).
    CHECK(st.observe_pass(850, 150, cfg));
    CHECK(!st.bell_enabled);
    CHECK(near(st.ema_hit, 0.95275));
    CHECK(st.switches == 1);

    // Settle into cold 85% regime.
    for (int i = 0; i < 20; ++i) (void) st.observe_pass(850, 150, cfg);
    CHECK(!st.bell_enabled);
    CHECK(st.ema_hit < 0.86);
    const double saved_ema = st.ema_hit;

    // Short / decode commits (< 64 rows) must NEVER reset EMA!
    CHECK(!st.on_prompt_prefill(-1, cfg));
    CHECK(!st.on_prompt_prefill(0, cfg));
    CHECK(!st.on_prompt_prefill(1, cfg));
    CHECK(!st.on_prompt_prefill(8, cfg));
    CHECK(!st.on_prompt_prefill(63, cfg));
    CHECK(st.ema_initialized);
    CHECK(near(st.ema_hit, saved_ema));

    // A single 98.7% pass without a genuine prefill reset stays OFF because EMA was not cleared.
    CHECK(!st.observe_pass(987, 13, cfg));
    CHECK(!st.bell_enabled);
    CHECK(st.switches == 1);

    // Genuine multi-token prompt prefill (>= 64 rows) re-arms EMA initialization.
    CHECK(st.on_prompt_prefill(64, cfg));
    CHECK(!st.ema_initialized);
    CHECK(!st.bell_enabled);  // state unchanged until next pass is observed

    // First decode pass after prompt prefill at 98.7% flips ON in 1 pass!
    CHECK(st.observe_pass(987, 13, cfg));
    CHECK(st.bell_enabled);
    CHECK(st.ema_initialized);
    CHECK(near(st.ema_hit, 0.987));
    CHECK(st.switches == 2);

    // Large prefill (4096 rows) also resets EMA.
    CHECK(st.on_prompt_prefill(4096, cfg));
    CHECK(!st.ema_initialized);
    // Cold pass immediately flips back OFF in 1 pass.
    CHECK(st.observe_pass(850, 150, cfg));
    CHECK(!st.bell_enabled);
    CHECK(st.switches == 3);
}

void test_small_and_invalid_passes_ignored() {
    const MetalBellAdaptConfig cfg{};
    MetalBellAdaptState st{};
    st.reset_for_workload(true);
    CHECK(!st.observe_pass(987, 13, cfg));
    const double base_ema = st.ema_hit;
    const int64_t base_updates = st.updates;
    const int64_t base_switches = st.switches;

    // 1-layer draft_step (8 experts), zero pass, and boundary 63 experts are ignored.
    CHECK(!st.observe_pass(0, 8, cfg));
    CHECK(!st.observe_pass(8, 0, cfg));
    CHECK(!st.observe_pass(0, 0, cfg));
    CHECK(!st.observe_pass(0, 63, cfg));
    CHECK(!st.observe_pass(32, 31, cfg));

    // Negative counts are ignored.
    CHECK(!st.observe_pass(-1, 100, cfg));
    CHECK(!st.observe_pass(100, -1, cfg));
    CHECK(!st.observe_pass(-100, -100, cfg));

    CHECK(st.bell_enabled);
    CHECK(near(st.ema_hit, base_ema));
    CHECK(st.updates == base_updates);
    CHECK(st.switches == base_switches);

    // Exact boundary total == 64 IS observed (0 / 64 = 0% -> 0.75*0.987 = 0.74025 < 0.955 -> flips OFF).
    CHECK(st.observe_pass(0, 64, cfg));
    CHECK(!st.bell_enabled);
    CHECK(st.updates == base_updates + 1);
    CHECK(st.switches == base_switches + 1);

    // Huge positive int64 values must not overflow signed addition.
    const int64_t big = std::numeric_limits<int64_t>::max();
    st.reset_for_workload(false);
    CHECK(st.observe_pass(big, 0, cfg));
    CHECK(st.bell_enabled);
    CHECK(near(st.ema_hit, 1.0));
}

}  // namespace

int main() {
    test_tier_predicate();
    test_policies_and_overrides();
    test_spike_immunity_and_hysteresis();
    test_regime_switch_and_prefill_reset_gating();
    test_small_and_invalid_passes_ignored();
    if (g_fail != 0) {
        std::fprintf(stderr, "poly_metal_bell_adapt_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_metal_bell_adapt_test: PASS\n");
    return 0;
}
