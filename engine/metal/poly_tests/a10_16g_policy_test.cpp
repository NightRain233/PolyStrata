// metal/poly_tests/a10_16g_policy_test.cpp - Pure CPU unit tests for Apple10 8-core <= 18 GiB
// streaming-tier policies and tri-state boolean parsing.
#include "a10_16g_policy.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using strata::poly::metal_detail::MetalHwTopo;
using strata::poly::metal_detail::df2_compact_head_policy;
using strata::poly::metal_detail::is_apple10_8c_16g_streaming_tier;
using strata::poly::metal_detail::metal_router_flush_policy;
using strata::poly::metal_detail::metal_scratch_shrink_policy;
using strata::poly::metal_detail::parse_optional_bool_str;

constexpr uint64_t kGiB = uint64_t(1) << 30;

static_assert(noexcept(is_apple10_8c_16g_streaming_tier(MetalHwTopo{}, uint64_t(0))),
              "is_apple10_8c_16g_streaming_tier(topo, ram) must be noexcept");
static_assert(noexcept(is_apple10_8c_16g_streaming_tier(MetalHwTopo{})),
              "is_apple10_8c_16g_streaming_tier(topo) must be noexcept");
static_assert(noexcept(df2_compact_head_policy(-1, false, false, true, MetalHwTopo{})),
              "df2_compact_head_policy() must be noexcept");
static_assert(noexcept(metal_scratch_shrink_policy(-1, true, MetalHwTopo{})),
              "metal_scratch_shrink_policy() must be noexcept");
static_assert(noexcept(metal_router_flush_policy(-1)),
              "metal_router_flush_policy() must be noexcept");
static_assert(noexcept(parse_optional_bool_str(nullptr)),
              "parse_optional_bool_str() must be noexcept");

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL a10_16g_policy_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

MetalHwTopo make_topo(bool is_apple10, bool is_apple11, int gpu_gen, int gpu_cores, uint64_t ram_bytes) {
    MetalHwTopo t{};
    t.is_apple10 = is_apple10;
    t.is_apple11 = is_apple11;
    t.gpu_gen = gpu_gen;
    t.gpu_cores = gpu_cores;
    t.host_ram_bytes = ram_bytes;
    return t;
}

void test_streaming_tier_predicate() {
    const MetalHwTopo a10_8c_16g = make_topo(true, false, 17, 8, 16 * kGiB);
    const MetalHwTopo a10_8c_18g = make_topo(true, false, 17, 8, 18 * kGiB);
    CHECK(is_apple10_8c_16g_streaming_tier(a10_8c_16g));
    CHECK(is_apple10_8c_16g_streaming_tier(a10_8c_18g));
    CHECK(is_apple10_8c_16g_streaming_tier(a10_8c_16g, 16 * kGiB));
    CHECK(is_apple10_8c_16g_streaming_tier(a10_8c_16g, 18 * kGiB));

    // Exclusions: core count, RAM bounds, Apple11, gpu_gen, is_apple10
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 17, 10, 16 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 17, 16, 16 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 17, 8, 24 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 17, 8, 18 * kGiB + 1)));
    CHECK(!is_apple10_8c_16g_streaming_tier(a10_8c_16g, 18 * kGiB + 1));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 17, 8, 0)));
    CHECK(!is_apple10_8c_16g_streaming_tier(a10_8c_16g, 0));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, true, 17, 8, 16 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 16, 8, 16 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(true, false, 18, 8, 16 * kGiB)));
    CHECK(!is_apple10_8c_16g_streaming_tier(make_topo(false, false, 17, 8, 16 * kGiB)));
}

void test_df2_compact_head_policy() {
    const MetalHwTopo a10_8c_16g = make_topo(true, false, 17, 8, 16 * kGiB);
    const MetalHwTopo excluded[] = {
        make_topo(true, false, 17, 10, 16 * kGiB),
        make_topo(true, false, 17, 8, 24 * kGiB),
        make_topo(true, false, 17, 16, 64 * kGiB),
        make_topo(true, true, 17, 8, 16 * kGiB),
        make_topo(false, false, 16, 10, 16 * kGiB),
    };

    // Explicit compact_env overrides everything.
    for (bool dense : {false, true}) {
        for (bool tile : {false, true}) {
            for (bool auto_on : {false, true}) {
                CHECK(!df2_compact_head_policy(0, dense, tile, auto_on, a10_8c_16g));
                CHECK(df2_compact_head_policy(1, dense, tile, auto_on, a10_8c_16g));
                for (const MetalHwTopo& t : excluded) {
                    CHECK(!df2_compact_head_policy(0, dense, tile, auto_on, t));
                    CHECK(df2_compact_head_policy(1, dense, tile, auto_on, t));
                }
            }
        }
    }

    // tile_q6k_n8 returns true when compact_env is unset.
    for (bool dense : {false, true}) {
        for (bool auto_on : {false, true}) {
            CHECK(df2_compact_head_policy(-1, dense, true, auto_on, a10_8c_16g));
            for (const MetalHwTopo& t : excluded) {
                CHECK(df2_compact_head_policy(-1, dense, true, auto_on, t));
            }
        }
    }

    // Apple10 8c 16 GiB with autotune on suppresses compact head even when dense_a10_on is true.
    CHECK(!df2_compact_head_policy(-1, true, false, true, a10_8c_16g));
    CHECK(!df2_compact_head_policy(-1, false, false, true, a10_8c_16g));
    // With autotune off, falls back to dense_a10_on.
    CHECK(df2_compact_head_policy(-1, true, false, false, a10_8c_16g));
    CHECK(!df2_compact_head_policy(-1, false, false, false, a10_8c_16g));

    // Excluded tiers always return dense_a10_on when unset and tile_q6k_n8 is false.
    for (const MetalHwTopo& t : excluded) {
        for (bool auto_on : {false, true}) {
            CHECK(df2_compact_head_policy(-1, true, false, auto_on, t));
            CHECK(!df2_compact_head_policy(-1, false, false, auto_on, t));
        }
    }
}

void test_scratch_shrink_policy() {
    const MetalHwTopo a9_gen16_16g = make_topo(false, false, 16, 10, 16 * kGiB);
    const MetalHwTopo a9_gen15_24g = make_topo(false, false, 15, 10, 24 * kGiB);
    const MetalHwTopo a10_8c_16g = make_topo(true, false, 17, 8, 16 * kGiB);

    const MetalHwTopo enabled_tiers[] = {a9_gen16_16g, a9_gen15_24g, a10_8c_16g};
    const MetalHwTopo excluded_tiers[] = {
        make_topo(true, false, 17, 10, 16 * kGiB),
        make_topo(true, false, 17, 8, 24 * kGiB),
        make_topo(true, false, 17, 16, 64 * kGiB),
        make_topo(true, true, 17, 8, 16 * kGiB),
    };

    for (const MetalHwTopo& t : enabled_tiers) {
        CHECK(!metal_scratch_shrink_policy(0, true, t));
        CHECK(!metal_scratch_shrink_policy(0, false, t));
        CHECK(metal_scratch_shrink_policy(1, true, t));
        CHECK(metal_scratch_shrink_policy(1, false, t));
        CHECK(metal_scratch_shrink_policy(-1, true, t));
        CHECK(!metal_scratch_shrink_policy(-1, false, t));
    }

    for (const MetalHwTopo& t : excluded_tiers) {
        CHECK(!metal_scratch_shrink_policy(0, true, t));
        CHECK(!metal_scratch_shrink_policy(0, false, t));
        CHECK(metal_scratch_shrink_policy(1, true, t));
        CHECK(metal_scratch_shrink_policy(1, false, t));
        CHECK(!metal_scratch_shrink_policy(-1, true, t));
        CHECK(!metal_scratch_shrink_policy(-1, false, t));
    }
}

void test_router_flush_policy() {
    CHECK(!metal_router_flush_policy(-1));
    CHECK(!metal_router_flush_policy(0));
    CHECK(metal_router_flush_policy(1));
}

void test_parse_optional_bool_str() {
    CHECK(parse_optional_bool_str(nullptr) == -1);
    CHECK(parse_optional_bool_str("") == -1);
    CHECK(parse_optional_bool_str("0") == 0);
    CHECK(parse_optional_bool_str("1") == 1);
    CHECK(parse_optional_bool_str("on") == 1);
    CHECK(parse_optional_bool_str("OFF") == 0);
    CHECK(parse_optional_bool_str("true") == 1);
    CHECK(parse_optional_bool_str("false") == 0);
    CHECK(parse_optional_bool_str("yes") == 1);
    CHECK(parse_optional_bool_str("no") == 0);
}

}  // namespace

int main() {
    test_streaming_tier_predicate();
    test_df2_compact_head_policy();
    test_scratch_shrink_policy();
    test_router_flush_policy();
    test_parse_optional_bool_str();
    if (g_fail != 0) {
        std::fprintf(stderr, "a10_16g_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("a10_16g_policy_test: PASS\n");
    return 0;
}
