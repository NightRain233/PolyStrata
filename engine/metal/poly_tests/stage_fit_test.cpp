#include "engine.hpp"
#include "poly_memory_defaults.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

using strata::poly::Engine;
using strata::poly::kTail;
using strata::poly::pad;

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL stage_fit_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

size_t ref_stride(size_t step, size_t down, size_t h) {
    return pad(pad(h * step) + h * down + kTail);
}

int sim_ring_half(size_t stage_bytes, size_t step, size_t down) {
    if (step + down == 0) return 0;
    int h = (int) (stage_bytes / (step + down)) / 2;
    while (h > 0 && 2 * ref_stride(step, down, (size_t) h) > stage_bytes + 256 + kTail) --h;
    return h;
}

void test_zero_and_bounds() {
    const size_t min_b = 128ULL << 20;
    const size_t cap_b = 512ULL << 20;
    CHECK(Engine::metal_stage_fit_bytes(1024, 512, 0, true, min_b, cap_b) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(1024, 512, -7, true, min_b, cap_b) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(1024, 512, 0, false, min_b, cap_b) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(0, 0, 64, true, min_b, cap_b) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(0, 0, 64, false, min_b, cap_b) == min_b);

    // min_bytes floor when required size is smaller than min_bytes
    CHECK(Engine::metal_stage_fit_bytes(1000, 500, 4, true, min_b, cap_b) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(1000, 500, 4, false, min_b, cap_b) == min_b);

    // cap_bytes clamp when required size exceeds cap_bytes
    const size_t step = 2ULL << 20;
    const size_t down = 1ULL << 20;
    CHECK(Engine::metal_stage_fit_bytes(step, down, 256, true, min_b, cap_b) == cap_b);
    CHECK(Engine::metal_stage_fit_bytes(step, down, 256, false, min_b, cap_b) == cap_b);

    // cap_bytes < min_bytes must clamp safely to min_bytes
    CHECK(Engine::metal_stage_fit_bytes(step, down, 256, true, min_b, min_b / 2) == min_b);
    CHECK(Engine::metal_stage_fit_bytes(step, down, 1, false, min_b, 0) == min_b);
}

void test_ring_and_non_ring_formulas() {
    struct Shape {
        size_t step;
        size_t down;
    };
    const Shape shapes[] = {
        {1000, 500},           // unaligned sizes exercising pad() rounding
        {4096, 2048},          // page-aligned small experts
        {1835008, 917504},     // Qwen4-like ~2.6 MiB IQ3_XXS experts
        {2228224, 1114112},    // ~3.2 MiB experts
        {524288, 0},           // edge: down_max == 0, step_max > 0
        {0, 524288},           // edge: step_max == 0, down_max > 0
    };
    const int targets[] = {1, 2, 3, 4, 5, 15, 16, 63, 64, 127, 128, 199, 200, 255, 256};

    for (const Shape& sh : shapes) {
        for (int target : targets) {
            // Non-ring exact formula
            const size_t nr = Engine::metal_stage_fit_bytes(sh.step, sh.down, target, false, 0, SIZE_MAX);
            const size_t nr_exp = ref_stride(sh.step, sh.down, (size_t) target);
            CHECK(nr == nr_exp);

            // Ring exact formula + ring_plan() invariant: ring_half >= ceil(target / 2) and 2 * ring_half >= target
            const size_t rg = Engine::metal_stage_fit_bytes(sh.step, sh.down, target, true, 0, SIZE_MAX);
            const int h_want = std::max(1, (target + 1) / 2);
            const size_t rg_exp = 2 * ref_stride(sh.step, sh.down, (size_t) h_want);
            CHECK(rg == rg_exp);

            const int rh = sim_ring_half(rg, sh.step, sh.down);
            CHECK(rh >= h_want);
            CHECK(2 * rh >= target);

            // Per-layer Metal ring helpers round-trip invariant
            const size_t hb = Engine::metal_ring_half_bytes(rg);
            CHECK(hb % 256 == 0);
            CHECK(2 * hb <= rg + 256 + kTail);
            const int mh = Engine::metal_ring_half_for_layer(hb, sh.step, sh.down);
            CHECK(mh >= h_want);
            CHECK(2 * mh >= target);
            CHECK(pad((size_t) mh * sh.step) + (size_t) mh * sh.down + kTail <= hb);
            CHECK(pad((size_t) (mh + 1) * sh.step) + (size_t) (mh + 1) * sh.down + kTail > hb);
        }
    }
}

void test_per_layer_ring_plan() {
    // Edge cases: zero/tiny stage_bytes and zero/huge layer sizes
    for (size_t sb : {size_t(0), size_t(1), size_t(255), size_t(256), size_t(511), size_t(512), size_t(1024)}) {
        const size_t hb = Engine::metal_ring_half_bytes(sb);
        CHECK(hb % 256 == 0);
        CHECK(2 * hb <= sb + 256 + kTail);
    }
    CHECK(Engine::metal_ring_half_for_layer(0, 1024, 512) == 0);
    CHECK(Engine::metal_ring_half_for_layer(kTail, 1024, 512) == 0);
    CHECK(Engine::metal_ring_half_for_layer(1024, 0, 0) == 0);
    CHECK(Engine::metal_ring_half_for_layer(512, 1024, 512) == 0);   // too small for even 1 expert

    // Heterogeneous Qwen4-GSQ-RCO-like layers sharing one stage buffer:
    // a large Q4_K draft layer (blk.40) must NOT shrink smaller trunk IQ3_S / IQ2_XXS / IQ1_M layers.
    struct LayerSpec {
        size_t step;
        size_t down;
    };
    const LayerSpec blk40_q4k{1180000, 590000};     // ~1.688 MiB/expert
    const LayerSpec trunk_iq3s{901120, 450560};     // ~1.289 MiB/expert
    const LayerSpec trunk_iq2xxs{546133, 273067};   // ~0.781 MiB/expert (unaligned)
    const LayerSpec trunk_iq1m{393216, 196608};     // ~0.562 MiB/expert

    const size_t stage_sizes[] = {
        size_t(128) << 20,
        size_t(256) << 20,
        Engine::metal_stage_fit_bytes(trunk_iq3s.step, trunk_iq3s.down, 200, true, size_t(128) << 20, SIZE_MAX),
    };
    for (size_t sb : stage_sizes) {
        const size_t hb = Engine::metal_ring_half_bytes(sb);
        CHECK(hb % 256 == 0);
        CHECK(2 * hb <= sb + 256 + kTail);

        const int h_q4k = Engine::metal_ring_half_for_layer(hb, blk40_q4k.step, blk40_q4k.down);
        const int h_iq3s = Engine::metal_ring_half_for_layer(hb, trunk_iq3s.step, trunk_iq3s.down);
        const int h_iq2xxs = Engine::metal_ring_half_for_layer(hb, trunk_iq2xxs.step, trunk_iq2xxs.down);
        const int h_iq1m = Engine::metal_ring_half_for_layer(hb, trunk_iq1m.step, trunk_iq1m.down);

        // Smaller trunk layers get strictly larger ring halves than blk.40 Q4_K
        CHECK(h_q4k >= 1);
        CHECK(h_iq3s > h_q4k);
        CHECK(h_iq2xxs > h_iq3s);
        CHECK(h_iq1m > h_iq2xxs);

        // Every layer obeys strict no-overflow + maximality within shared hb
        for (const auto& [spec, h] : {std::pair{blk40_q4k, h_q4k}, std::pair{trunk_iq3s, h_iq3s},
                                      std::pair{trunk_iq2xxs, h_iq2xxs}, std::pair{trunk_iq1m, h_iq1m}}) {
            CHECK(pad((size_t) h * spec.step) + (size_t) h * spec.down + kTail <= hb);
            CHECK(pad((size_t) (h + 1) * spec.step) + (size_t) (h + 1) * spec.down + kTail > hb);
        }
    }

    // Trunk-only --stage-fit sized for IQ3_S (200 cold) guarantees 2 * h_iq3s >= 200 (1-pass whole-layer ring)
    // and stays well below blk.40's 256-expert Q4_K full-layer requirement.
    const size_t trunk_fit =
        Engine::metal_stage_fit_bytes(trunk_iq3s.step, trunk_iq3s.down, 200, true, size_t(128) << 20, SIZE_MAX);
    const size_t blk40_full =
        Engine::metal_stage_fit_bytes(blk40_q4k.step, blk40_q4k.down, 256, true, size_t(128) << 20, SIZE_MAX);
    CHECK(trunk_fit < blk40_full);
    const int h_fit = Engine::metal_ring_half_for_layer(Engine::metal_ring_half_bytes(trunk_fit), trunk_iq3s.step,
                                                        trunk_iq3s.down);
    CHECK(2 * h_fit >= 200);
}

#if defined(STRATA_GPU_METAL)
void test_parse_metal_bool_env() {
    CHECK(!Engine::parse_metal_bool_env(nullptr, "STRATA_METAL_STAGE_FIT"));
    CHECK(!Engine::parse_metal_bool_env("", "STRATA_METAL_STAGE_FIT"));
    for (const char* f : {"0", "false", "FALSE", "False", "off", "OFF", "Off"}) {
        CHECK(!Engine::parse_metal_bool_env(f, "STRATA_METAL_STAGE_FIT"));
    }
    for (const char* t : {"1", "true", "TRUE", "True", "on", "ON", "On"}) {
        CHECK(Engine::parse_metal_bool_env(t, "STRATA_METAL_ZERO_COPY_RES"));
    }
    for (const char* bad : {"maybe", "2", "-1", "yes", "no", " 1"}) {
        bool threw = false;
        try {
            (void) Engine::parse_metal_bool_env(bad, "STRATA_METAL_STAGE_FIT");
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_STAGE_FIT") != std::string::npos;
        }
        CHECK(threw);
    }
    CHECK(!Engine::parse_metal_bool_env("0", "STRATA_METAL_STAGE_RING"));
    CHECK(!Engine::parse_metal_bool_env("false", "STRATA_METAL_STAGE_RING"));
    CHECK(!Engine::parse_metal_bool_env("off", "STRATA_METAL_STAGE_RING"));
    CHECK(Engine::parse_metal_bool_env("1", "STRATA_METAL_STAGE_RING"));
    CHECK(Engine::parse_metal_bool_env("true", "STRATA_METAL_STAGE_RING"));
    CHECK(Engine::parse_metal_bool_env("on", "STRATA_METAL_STAGE_RING"));
    for (const char* bad : {"maybe", "2", "-1", "yes", "no", " 1"}) {
        bool threw = false;
        try {
            (void) Engine::parse_metal_bool_env(bad, "STRATA_METAL_STAGE_RING");
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_STAGE_RING") != std::string::npos;
        }
        CHECK(threw);
    }
}

void test_parse_metal_moe_agg_window_env() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    CHECK(Engine::parse_metal_moe_agg_window_env(nullptr, 16 * kGiB) == 8192);
    CHECK(Engine::parse_metal_moe_agg_window_env("", 256 * kGiB) == 8192);
    // auto: 8192 on < 64 GiB (or unknown 0), 16384 on >= 64 GiB
    for (const char* auto_s : {"auto", "AUTO", "Auto"}) {
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 0) == 8192);
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 16 * kGiB) == 8192);
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 32 * kGiB) == 8192);
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 64 * kGiB - 1) == 8192);
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 64 * kGiB) == 16384);
        CHECK(Engine::parse_metal_moe_agg_window_env(auto_s, 256 * kGiB) == 16384);
    }
    // Valid explicit multiples of 1024 in [4096, 32768]
    for (const auto& [s, want] : {std::pair{"4096", 4096}, std::pair{"5120", 5120}, std::pair{"8192", 8192},
                                  std::pair{"16384", 16384}, std::pair{"32768", 32768}}) {
        CHECK(Engine::parse_metal_moe_agg_window_env(s, 16 * kGiB) == want);
        CHECK(Engine::parse_metal_moe_agg_window_env(s, 256 * kGiB) == want);
    }
    // Invalid values must fail fast
    for (const char* bad : {"0", "-8192", "1024", "3072", "4095", "4097", "8000", "33792", "65536",
                            "99999999999999999999", "maybe", " 8192", "8192 ", "+8192", "8192x"}) {
        bool threw = false;
        try {
            (void) Engine::parse_metal_moe_agg_window_env(bad, 64 * kGiB);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_MOE_AGG_WINDOW") != std::string::npos;
        }
        CHECK(threw);
    }
}
#endif

void test_poly_default_conversation_min_free_mib() {
    using strata::poly::poly_default_conversation_min_free_mib;
    constexpr uint64_t GiB = uint64_t(1) << 30;

    CHECK(poly_default_conversation_min_free_mib(0, true) == 2560);
    CHECK(poly_default_conversation_min_free_mib(0, false) == 2560);
    CHECK(poly_default_conversation_min_free_mib(4 * GiB, true) == 512);
    CHECK(poly_default_conversation_min_free_mib(8 * GiB, true) == 512);
    CHECK(poly_default_conversation_min_free_mib(16 * GiB, true) == 1024);
    CHECK(poly_default_conversation_min_free_mib(18 * GiB, true) == 1152);
    CHECK(poly_default_conversation_min_free_mib(24 * GiB, true) == 1536);
    CHECK(poly_default_conversation_min_free_mib(32 * GiB, true) == 2560);
    CHECK(poly_default_conversation_min_free_mib(256 * GiB, true) == 2560);

    for (uint64_t gb : {uint64_t(8), uint64_t(16), uint64_t(18), uint64_t(24), uint64_t(32), uint64_t(256)}) {
        CHECK(poly_default_conversation_min_free_mib(gb * GiB, false) == 2560);
    }
}

}   // namespace

int main() {
    test_zero_and_bounds();
    test_ring_and_non_ring_formulas();
    test_per_layer_ring_plan();
    test_poly_default_conversation_min_free_mib();
#if defined(STRATA_GPU_METAL)
    test_parse_metal_bool_env();
    test_parse_metal_moe_agg_window_env();
#endif
    if (g_fail != 0) {
        std::fprintf(stderr, "stage_fit_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("stage_fit_test: OK\n");
    return 0;
}
