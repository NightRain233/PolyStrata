// metal/poly_tests/a10_16g_policy_test.cpp - Pure CPU unit tests for Apple10 8-core <= 18 GiB
// streaming-tier policies and tri-state boolean parsing.
#include "a10_16g_policy.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using strata::poly::metal_detail::MetalHwTopo;
using strata::poly::metal_detail::df2_compact_head_policy;
using strata::poly::metal_detail::is_apple10_8c_16g_streaming_tier;
using strata::poly::metal_detail::metal_disk_kv_direct_mount_policy;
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
static_assert(noexcept(metal_scratch_shrink_policy(-1, true, MetalHwTopo{}, true)),
              "metal_scratch_shrink_policy(env, at, topo, broad) must be noexcept");
static_assert(noexcept(metal_disk_kv_direct_mount_policy(-1, true, MetalHwTopo{})),
              "metal_disk_kv_direct_mount_policy() must be noexcept");
static_assert(noexcept(metal_disk_kv_direct_mount_policy(-1, true, MetalHwTopo{}, true)),
              "metal_disk_kv_direct_mount_policy(env, at, topo, broad) must be noexcept");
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
    const MetalHwTopo a10_stream[] = {
        make_topo(true, false, 17, 8, 16 * kGiB),
        make_topo(true, false, 17, 10, 16 * kGiB),
        make_topo(true, false, 17, 10, 24 * kGiB),
        make_topo(true, false, 17, 10, 32 * kGiB),
        make_topo(true, false, 17, 16, 36 * kGiB),
    };
    const MetalHwTopo non_stream[] = {
        make_topo(true, false, 17, 16, 64 * kGiB),
        make_topo(true, false, 17, 40, 128 * kGiB),
        make_topo(true, false, 17, 20, 48 * kGiB),
        make_topo(true, true, 18, 12, 24 * kGiB),
        make_topo(true, true, 17, 8, 16 * kGiB),
        make_topo(false, false, 16, 10, 16 * kGiB),
    };

    // Explicit compact_env overrides everything.
    for (bool dense : {false, true}) {
        for (bool tile : {false, true}) {
            for (bool auto_on : {false, true}) {
                for (const MetalHwTopo& t : a10_stream) {
                    CHECK(!df2_compact_head_policy(0, dense, tile, auto_on, t));
                    CHECK(df2_compact_head_policy(1, dense, tile, auto_on, t));
                }
                for (const MetalHwTopo& t : non_stream) {
                    CHECK(!df2_compact_head_policy(0, dense, tile, auto_on, t));
                    CHECK(df2_compact_head_policy(1, dense, tile, auto_on, t));
                }
            }
        }
    }

    // tile_q6k_n8 returns true when compact_env is unset.
    for (bool dense : {false, true}) {
        for (bool auto_on : {false, true}) {
            for (const MetalHwTopo& t : a10_stream) {
                CHECK(df2_compact_head_policy(-1, dense, true, auto_on, t));
            }
            for (const MetalHwTopo& t : non_stream) {
                CHECK(df2_compact_head_policy(-1, dense, true, auto_on, t));
            }
        }
    }

    // All Apple10 streaming SKUs (<= 16c, <= 36 GiB) with autotune on suppress compact head even when dense_a10_on is true.
    for (const MetalHwTopo& t : a10_stream) {
        CHECK(!df2_compact_head_policy(-1, true, false, true, t));
        CHECK(!df2_compact_head_policy(-1, false, false, true, t));
        // With autotune off, falls back to dense_a10_on.
        CHECK(df2_compact_head_policy(-1, true, false, false, t));
        CHECK(!df2_compact_head_policy(-1, false, false, false, t));
    }

    // HighRAM Apple10 and non-streaming / baseline tiers return dense_a10_on when unset and tile_q6k_n8 is false.
    for (const MetalHwTopo& t : non_stream) {
        for (bool auto_on : {false, true}) {
            CHECK(df2_compact_head_policy(-1, true, false, auto_on, t));
            CHECK(!df2_compact_head_policy(-1, false, false, auto_on, t));
        }
    }
}

void test_scratch_shrink_policy() {
    const MetalHwTopo enabled_tiers[] = {
        make_topo(false, false, 16, 10, 16 * kGiB),  // apple9-m4-16g
        make_topo(false, false, 16, 10, 24 * kGiB),  // apple9-stream-base
        make_topo(false, false, 15, 10, 16 * kGiB),  // apple9-stream-base
        make_topo(false, false, 15, 14, 18 * kGiB),  // apple9-stream-base
        make_topo(false, false, 15, 10, 24 * kGiB),  // apple9-m3-24g
        make_topo(true, false, 17, 8, 16 * kGiB),    // apple10-m5-16g
        make_topo(true, false, 17, 10, 16 * kGiB),   // apple10-stream-base
        make_topo(true, false, 17, 10, 24 * kGiB),   // apple10-stream-base
        make_topo(true, false, 17, 16, 36 * kGiB),   // apple10-stream-base
    };
    const MetalHwTopo excluded_tiers[] = {
        make_topo(false, false, 16, 20, 48 * kGiB),  // apple9-base (>16c / >24G)
        make_topo(false, false, 15, 10, 32 * kGiB),  // apple9-base (>24G)
        make_topo(false, false, 14, 10, 24 * kGiB),  // Apple8 M2
        make_topo(true, false, 17, 20, 48 * kGiB),   // 48 GiB Apple10 baseline
        make_topo(true, false, 17, 16, 64 * kGiB),   // apple10-64g+
        make_topo(true, true, 17, 8, 16 * kGiB),     // Apple11
        make_topo(true, false, 18, 12, 24 * kGiB),   // Apple11 gen=18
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

    // Broad Metal 3 opt-in (4th arg m3_broad_opt): unlocks Apple7/8 streaming (<= 24 GiB, 7..16c) only;
    // Apple7/8 >= 32 GiB, Apple11, low-core/wide-core, and autotune=0 remain OFF.
    const MetalHwTopo a78_stream[] = {
        make_topo(false, false, 13,  7,  8 * kGiB),  // M1 Air 7c 8G
        make_topo(false, false, 13,  8, 16 * kGiB),  // M1 8c 16G
        make_topo(false, false, 14, 10, 24 * kGiB),  // M2 10c 24G
        make_topo(false, false, 14, 16, 24 * kGiB),  // M2 Pro 16c 24G
    };
    const MetalHwTopo a78_or_a11_excluded[] = {
        make_topo(false, false, 13, 14, 32 * kGiB),  // M1 Pro 14c 32G (High-RAM)
        make_topo(false, false, 13, 32, 64 * kGiB),  // M1 Max 32c 64G (High-RAM)
        make_topo(false, false, 14, 10, 32 * kGiB),  // M2 10c 32G (> 24 GiB)
        make_topo(false, false, 13,  6, 16 * kGiB),  // < 7 cores
        make_topo(false, false, 14, 18, 24 * kGiB),  // > 16 cores
        make_topo(true,  true,  17,  8, 16 * kGiB),  // Apple11 flag
        make_topo(true,  false, 18, 12, 24 * kGiB),  // Apple11 gen=18
    };
    for (const MetalHwTopo& t : a78_stream) {
        CHECK(!metal_scratch_shrink_policy(-1, true,  t, false));
        CHECK(metal_scratch_shrink_policy(-1,  true,  t, true));
        CHECK(!metal_scratch_shrink_policy(-1, false, t, true));
        CHECK(!metal_scratch_shrink_policy(0,  true,  t, true));
        CHECK(metal_scratch_shrink_policy(1,   false, t, false));
    }
    for (const MetalHwTopo& t : a78_or_a11_excluded) {
        CHECK(!metal_scratch_shrink_policy(-1, true,  t, false));
        CHECK(!metal_scratch_shrink_policy(-1, true,  t, true));
        CHECK(!metal_scratch_shrink_policy(-1, false, t, true));
    }
}

void test_router_flush_policy() {
    CHECK(!metal_router_flush_policy(-1));
    CHECK(!metal_router_flush_policy(0));
    CHECK(metal_router_flush_policy(1));
}

void test_disk_kv_direct_mount_policy() {
    const MetalHwTopo enabled_tiers[] = {
        make_topo(false, false, 16,  8, 16 * kGiB),  // apple9-m4-16g (8c)
        make_topo(false, false, 16, 10, 16 * kGiB),  // apple9-m4-16g (10c)
        make_topo(false, false, 16, 16, 18 * kGiB),  // apple9-m4-16g (16c <= 18G)
        make_topo(false, false, 15,  8, 24 * kGiB),  // apple9-m3-24g (8c 24G)
        make_topo(false, false, 15, 10, 24 * kGiB),  // apple9-m3-24g (10c 24G)
        make_topo(true,  false, 17,  8, 16 * kGiB),  // apple10-m5-16g (8c 16G)
        make_topo(true,  false, 17,  8, 18 * kGiB),  // apple10-m5-16g (8c 18G)
    };
    const MetalHwTopo excluded_tiers[] = {
        make_topo(false, false, 15, 10, 16 * kGiB),      // apple9-stream-base (M3 16G)
        make_topo(false, false, 15, 10, 18 * kGiB),      // apple9-stream-base (M3 18G boundary)
        make_topo(false, false, 15, 14, 24 * kGiB),      // apple9-stream-base (M3 Pro 14c 24G)
        make_topo(false, false, 16, 10, 24 * kGiB),      // apple9-stream-base (M4 24G)
        make_topo(true,  false, 17,  8, 18 * kGiB + 1),  // apple10-stream-base (8c > 18 GiB)
        make_topo(true,  false, 17,  8, 24 * kGiB),      // apple10-stream-base (8c 24G)
        make_topo(true,  false, 17,  7, 16 * kGiB),      // baseline (7c 16G)
        make_topo(true,  false, 17,  9, 16 * kGiB),      // apple10-stream-base (9c 16G)
        make_topo(true,  false, 17, 10, 16 * kGiB),      // apple10-stream-base (10c 16G)
        make_topo(true,  false, 17, 20, 64 * kGiB),      // apple10-64g+
        make_topo(true,  false, 17, 64, 256 * kGiB),     // apple10-ultra-96g+
        make_topo(false, false, 13,  8, 16 * kGiB),      // Apple7 M1 16G
        make_topo(false, false, 14, 10, 24 * kGiB),      // Apple8 M2 24G
        make_topo(true,  true,  17,  8, 16 * kGiB),      // Apple11
        make_topo(true,  false, 18,  8, 16 * kGiB),      // Apple11 gen=18
    };

    for (const MetalHwTopo& t : enabled_tiers) {
        for (bool broad : {false, true}) {
            CHECK(metal_disk_kv_direct_mount_policy(-1, true,  t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0,  true,  t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0,  false, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1,   true,  t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1,   false, t, broad));
        }
    }
    for (const MetalHwTopo& t : excluded_tiers) {
        for (bool broad : {false, true}) {
            CHECK(!metal_disk_kv_direct_mount_policy(-1, true,  t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(-1, false, t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0,  true,  t, broad));
            CHECK(!metal_disk_kv_direct_mount_policy(0,  false, t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1,   true,  t, broad));
            CHECK(metal_disk_kv_direct_mount_policy(1,   false, t, broad));
        }
    }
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
    test_disk_kv_direct_mount_policy();
    test_parse_optional_bool_str();
    if (g_fail != 0) {
        std::fprintf(stderr, "a10_16g_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("a10_16g_policy_test: PASS\n");
    return 0;
}
