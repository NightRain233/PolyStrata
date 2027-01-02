// metal/poly_tests/df2_batch_a10_parity.cpp - Parity & policy tests for opt-in Apple10 Metal 4
// batched DFlash2 shared-KV MPP attention (df2_attn_part_batch_f16_mpp) and zero-atomic M=17..32
// Q8_0 GEMM (df2_a10_q8_coop_pad_m32_16_k8, sk=1, total_rows >= 2048) under STRATA_METAL_DF2_BATCH_A10_MPP.
#include "test_utils.hpp"
#include "df2_batch_a10.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "strata/gpu/metal.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace strata::poly::metal_detail {
bool df2_test_attn_batch_f16(const float* q, const void* const* krings, const void* const* vrings,
                             const float* kblk, const float* vblk,
                             const int32_t* meta, int meta_stride, int s_off, int ep_off, size_t meta_bytes,
                             const int64_t* const* tags,
                             float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                             int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                             void* stream);
}  // namespace strata::poly::metal_detail

namespace {

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;
constexpr int kMaxAttnChunks = 33;

struct ResetOverrides {
    ~ResetOverrides() {
        p::metal_df2_batch_a10_mpp_set_override(-1);
        p::metal_df2_batch_m32_nosk_set_override(-1);
        p::metal_df2_attn_1pass_set_override(-1);
        p::metal_df2_ring_cow_set_override(-1);
        p::metal_df2_b16_adapt_set_override(-1);
        p::metal_df2_batch_b_eff_set_override(-1);
        p::metal_df2_large_m_set_override(-1);
        p::metal_df2_large_m_tile_set_override(0);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::df2_q4_occ_route_set_override(-1);
        p::metal_df2_large_m_sk_set_override(-1);
        md::df2_topk_vec4_set_override(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::df2_a10_set_override(-1);
        md::df2_q8_v2_set_override(-1);
        md::df2_kv_fp16_set_override(-1);
        g::metal::set_optimize(true);
    }
};

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had) setenv(key.c_str(), old.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

std::vector<float> rand_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = ggml_fp32_to_fp16(std::clamp(src[i], -65504.0f, 65504.0f));
    }
    return dst;
}

// ============================================================================
// Test 1: Policy, Default-OFF, Guard Rejections, and Non-Apple10 Stay-OFF
// ============================================================================

int test_policy_and_guards(g::Stream s, bool is_a10_m4) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy/guard: %s\n", msg);
            ++bad;
        }
    };
    ResetOverrides guard;

    // Tier-aware default & autotune=0 rollback invariant
    const auto td = md::metal_tier_defaults_now();
    if (!std::getenv("STRATA_METAL_DF2_BATCH_A10_MPP")) {
        const bool expect_batch_mpp = is_a10_m4 && td.df2_batch_a10_mpp;
        expect(p::metal_df2_batch_a10_mpp_enabled() == expect_batch_mpp,
               "DF2_BATCH_A10_MPP default must match tier default");
        expect(p::metal_df2_batch_m32_nosk_enabled() == expect_batch_mpp,
               "m32_nosk default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_df2_batch_a10_mpp_enabled(), "DF2_BATCH_A10_MPP autotune=0 must roll back to OFF");
        expect(!p::metal_df2_batch_m32_nosk_enabled(), "m32_nosk autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!std::getenv("STRATA_METAL_DF2_LARGE_M")) {
        const bool expect_large_m = is_a10_m4 &&
                                    md::hw_topo().host_ram_bytes >= (uint64_t(96) << 30) &&
                                    td.df2_large_m;
        expect(p::metal_df2_large_m_enabled() == expect_large_m,
               "DF2_LARGE_M default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_df2_large_m_enabled(), "DF2_LARGE_M autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") < 0) {
        const bool expect_1pass = is_a10_m4 && td.df2_attn_1pass;
        expect(md::df2_attn_1pass_flag_on() == td.df2_attn_1pass,
               "DF2_ATTN_1PASS flag default must match tier default");
        expect(p::metal_df2_attn_1pass_enabled() == expect_1pass,
               "DF2_ATTN_1PASS default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_attn_1pass_flag_on(), "DF2_ATTN_1PASS flag autotune=0 must roll back to OFF");
        expect(!p::metal_df2_attn_1pass_enabled(), "DF2_ATTN_1PASS autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0) {
        const bool expect_cow = is_a10_m4 && td.df2_ring_cow;
        expect(md::df2_ring_cow_flag_on() == td.df2_ring_cow,
               "DF2_RING_COW flag default must match tier default");
        expect(p::metal_df2_ring_cow_enabled() == expect_cow,
               "DF2_RING_COW default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_ring_cow_flag_on(), "DF2_RING_COW flag autotune=0 must roll back to OFF");
        expect(!p::metal_df2_ring_cow_enabled(), "DF2_RING_COW autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    {
        const bool expect_b16 = is_a10_m4 && td.df2_b16_adapt;
        expect(md::df2_b16_adapt_flag_on() == td.df2_b16_adapt,
               "df2_b16_adapt flag default must match tier default");
        expect(p::metal_df2_b16_adapt_enabled() == expect_b16,
               "df2_b16_adapt default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_b16_adapt_flag_on(), "df2_b16_adapt flag autotune=0 must roll back to OFF");
        expect(!p::metal_df2_b16_adapt_enabled(), "df2_b16_adapt autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    {
        const bool expect_beff = p::metal_df2_b16_adapt_enabled() && td.df2_batch_b_eff;
        expect(md::df2_batch_b_eff_flag_on() == td.df2_batch_b_eff,
               "df2_batch_b_eff flag default must match tier default");
        expect(p::metal_df2_batch_b_eff_enabled() == expect_beff,
               "df2_batch_b_eff default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_batch_b_eff_flag_on(), "df2_batch_b_eff flag autotune=0 must roll back to OFF");
        expect(!p::metal_df2_batch_b_eff_enabled(), "df2_batch_b_eff autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    {
        expect(md::df2_q4_occ_route_mode() == td.df2_q4_occ_route,
               "df2_q4_occ_route default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(md::df2_q4_occ_route_mode() == 0, "df2_q4_occ_route autotune=0 must roll back to 0");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_SK") < 0) {
        const bool expect_sk = p::metal_df2_large_m_enabled() && td.df2_large_m_sk;
        expect(md::df2_large_m_sk_flag_on() == td.df2_large_m_sk,
               "DF2_LARGE_M_SK flag default must match tier default");
        expect(p::metal_df2_large_m_sk_enabled() == expect_sk,
               "DF2_LARGE_M_SK default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_large_m_sk_flag_on(), "DF2_LARGE_M_SK flag autotune=0 must roll back to OFF");
        expect(!p::metal_df2_large_m_sk_enabled(), "DF2_LARGE_M_SK autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_TOPK_VEC4") < 0) {
        expect(md::df2_topk_vec4_enabled() == td.df2_topk_vec4,
               "DF2_TOPK_VEC4 default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_topk_vec4_enabled(), "DF2_TOPK_VEC4 autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_SK") < 0 &&
        md::parse_optional_bool_env("STRATA_METAL_DF2_TOPK_VEC4") < 0) {
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g  = make_topo(true,  17, 64, 256);
        const auto pro_64g     = make_topo(true,  17, 20,  64);
        const auto max_40c_64g = make_topo(true,  17, 40,  64);
        const auto m5_16g      = make_topo(true,  17,  8,  16);
        const auto m4_16g      = make_topo(false, 16, 10,  16);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::df2_large_m_sk_flag_on(), "apple10-ultra-96g+ autotune=1 must enable DF2_LARGE_M_SK flag");
        expect(md::df2_topk_vec4_enabled(), "apple10-ultra-96g+ autotune=1 must enable DF2_TOPK_VEC4");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_large_m_sk_flag_on(), "apple10-ultra-96g+ autotune=0 must disable DF2_LARGE_M_SK flag");
        expect(!md::df2_topk_vec4_enabled(), "apple10-ultra-96g+ autotune=0 must disable DF2_TOPK_VEC4");
        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::df2_large_m_sk_flag_on(), "non-Ultra tier must keep DF2_LARGE_M_SK flag OFF");
            expect(!md::df2_topk_vec4_enabled(), "non-Ultra tier must keep DF2_TOPK_VEC4 OFF");
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }
    // Verified Apple10 (apple10-64g+ and apple10-ultra-96g+) MuseGlimmer Wave 3 DF2 tier-matrix & rollback checks
    {
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g   = make_topo(true,  17, 64, 256);
        const auto pro_64g      = make_topo(true,  17, 20,  64);
        const auto max_36c_128g = make_topo(true,  17, 36, 128);
        const auto m5_16g       = make_topo(true,  17,  8,  16);
        const auto m4_16g       = make_topo(false, 16, 10,  16);
        const auto m3_36g       = make_topo(false, 15, 18,  36);
        const auto a11_256g     = make_topo(true,  18, 64, 256);

        // Verified Apple10 (Pro 64G & Ultra 256G) + Muse + autotune=1 -> ON, with full rollback checks
        for (const auto& t_ver : {pro_64g, ultra_256g}) {
            md::set_hw_topo_override_for_test(&t_ver);
            md::set_metal_muse_glimmer_override_for_test(1);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            expect(md::df2_b16_adapt_flag_on(), "VerifiedA10+Muse autotune=1 must enable df2_b16_adapt");
            expect(md::df2_batch_b_eff_flag_on(), "VerifiedA10+Muse autotune=1 must enable df2_batch_b_eff");
            expect(md::df2_q4_occ_route_mode() == 2, "VerifiedA10+Muse autotune=1 must set df2_q4_occ_route=2");

            // Explicit overrides = 0 roll back even on VerifiedA10+Muse
            p::metal_df2_b16_adapt_set_override(0);
            p::metal_df2_batch_b_eff_set_override(0);
            md::df2_q4_occ_route_set_override(0);
            expect(!md::df2_b16_adapt_flag_on(), "VerifiedA10+Muse override=0 must disable df2_b16_adapt");
            expect(!md::df2_batch_b_eff_flag_on(), "VerifiedA10+Muse override=0 must disable df2_batch_b_eff");
            expect(md::df2_q4_occ_route_mode() == 0, "VerifiedA10+Muse override=0 must set df2_q4_occ_route=0");
            p::metal_df2_b16_adapt_set_override(-1);
            p::metal_df2_batch_b_eff_set_override(-1);
            md::df2_q4_occ_route_set_override(-1);

            // autotune=0 -> ALL OFF
            md::set_metal_autotune_override_for_test(0);
            expect(!md::df2_b16_adapt_flag_on(), "VerifiedA10+Muse autotune=0 must disable df2_b16_adapt");
            expect(!md::df2_batch_b_eff_flag_on(), "VerifiedA10+Muse autotune=0 must disable df2_batch_b_eff");
            expect(md::df2_q4_occ_route_mode() == 0, "VerifiedA10+Muse autotune=0 must disable df2_q4_occ_route");

            // FORCE_M3=1 -> ALL OFF
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(1);
            expect(!md::df2_b16_adapt_flag_on(), "VerifiedA10+Muse FORCE_M3=1 must disable df2_b16_adapt");
            expect(!md::df2_batch_b_eff_flag_on(), "VerifiedA10+Muse FORCE_M3=1 must disable df2_batch_b_eff");
            expect(md::df2_q4_occ_route_mode() == 0, "VerifiedA10+Muse FORCE_M3=1 must disable df2_q4_occ_route");
            md::set_metal_force_m3_override_for_test(0);

            // Non-Muse -> ALL OFF
            md::set_metal_muse_glimmer_override_for_test(0);
            expect(!md::df2_b16_adapt_flag_on(), "VerifiedA10 non-Muse must keep df2_b16_adapt OFF");
            expect(!md::df2_batch_b_eff_flag_on(), "VerifiedA10 non-Muse must keep df2_batch_b_eff OFF");
            expect(md::df2_q4_occ_route_mode() == 0, "VerifiedA10 non-Muse must keep df2_q4_occ_route=0");
        }

        // Unmeasured tiers + Muse -> ALL OFF
        md::set_metal_muse_glimmer_override_for_test(1);
        for (const auto& t : {max_36c_128g, m5_16g, m4_16g, m3_36g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::df2_b16_adapt_flag_on(), "unmeasured+Muse must keep df2_b16_adapt OFF");
            expect(!md::df2_batch_b_eff_flag_on(), "unmeasured+Muse must keep df2_batch_b_eff OFF");
            expect(md::df2_q4_occ_route_mode() == 0, "unmeasured+Muse must keep df2_q4_occ_route=0");
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_muse_glimmer_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
    }
    md::df2_topk_vec4_set_override(1);
    expect(md::df2_topk_vec4_enabled(), "DF2_TOPK_VEC4 override=1 must enable");
    md::df2_topk_vec4_set_override(2);
    expect(!md::df2_topk_vec4_enabled(), "DF2_TOPK_VEC4 invalid override=2 must disable");
    md::df2_topk_vec4_set_override(0);
    expect(!md::df2_topk_vec4_enabled(), "DF2_TOPK_VEC4 override=0 must disable");
    md::df2_topk_vec4_set_override(-1);

    // Adaptive chunk selection boundaries (B=8 unchanged + B=16 occupancy-scaled by GPU core count)
    expect(p::metal_df2_attn_adapt_chunks(1) == 33, "adapt_chunks(1) == 33");
    expect(p::metal_df2_attn_adapt_chunks(11) == 33, "adapt_chunks(11) == 33");
    expect(p::metal_df2_attn_adapt_chunks(12) == 4, "adapt_chunks(12) == 4");
    expect(p::metal_df2_attn_adapt_chunks(16) == 4, "adapt_chunks(16) == 4");
    expect(p::metal_df2_attn_adapt_chunks(31) == 4, "adapt_chunks(31) == 4");
    expect(p::metal_df2_attn_adapt_chunks(32) == 1, "adapt_chunks(32) == 1");
    expect(p::metal_df2_attn_adapt_chunks(64) == 1, "adapt_chunks(64) == 1");

    expect(p::metal_df2_attn_adapt_chunks_for_blk(4, 2, 8) == 33, "adapt_chunks_for_blk(4,2,8) == 33");
    expect(p::metal_df2_attn_adapt_chunks_for_blk(12, 2, 8) == 4, "adapt_chunks_for_blk(12,2,8) == 4");
    expect(p::metal_df2_attn_adapt_chunks_for_blk(32, 2, 8) == 1, "adapt_chunks_for_blk(32,2,8) == 1");
    expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 8) == 33, "adapt_chunks_for_blk(8,8,8,b16=false) == 33");
    expect(p::metal_df2_attn_adapt_chunks_for_blk(12, 8, 8) == 4, "adapt_chunks_for_blk(12,8,8,b16=false) == 4");
    expect(p::metal_df2_attn_adapt_chunks_for_blk(32, 8, 8) == 1, "adapt_chunks_for_blk(32,8,8,b16=false) == 1");
    {
        struct ScopedTopoReset {
            ~ScopedTopoReset() { md::set_hw_topo_override_for_test(nullptr); }
        } topo_guard;

        md::MetalHwTopo fake_pro = md::hw_topo();
        fake_pro.is_apple10 = true;
        fake_pro.gpu_gen = 17;
        fake_pro.gpu_cores = 20;
        fake_pro.host_ram_bytes = uint64_t(64) << 30;
        md::set_hw_topo_override_for_test(&fake_pro);
        expect(p::metal_df2_attn_adapt_chunks_for_blk(4, 8, 16, true) == 1, "Pro 20c B=16 C=4 -> 1");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 16, true) == 1, "Pro 20c B=16 C=8 -> 1");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(16, 8, 16, true) == 1, "Pro 20c B=16 C=16 -> 1");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(2, 8, 16, true) == 4, "Pro 20c B=16 C=2 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(1, 8, 16, true) == 8, "Pro 20c B=16 C=1 -> 8");

        md::MetalHwTopo fake_ultra = fake_pro;
        fake_ultra.gpu_cores = 64;
        fake_ultra.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&fake_ultra);
        expect(p::metal_df2_attn_adapt_chunks_for_blk(4, 8, 16, true) == 4, "Ultra 64c B=16 C=4 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 16, true) == 2, "Ultra 64c B=16 C=8 -> 2");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(16, 8, 16, true) == 1, "Ultra 64c B=16 C=16 -> 1");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(2, 8, 16, true) == 8, "Ultra 64c B=16 C=2 -> 8");
        // Smooth monotonic occupancy across B_eff in {4, 6, 7, 8, 9, 16} when b16_family=true (no n_kv jump at B=8)
        expect(p::metal_df2_attn_adapt_chunks_for_blk(4, 8, 4, true) == 8, "Ultra 64c B=4 C=4 -> 8");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 4, true) == 4, "Ultra 64c B=4 C=8 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(4, 8, 6, true) == 8, "Ultra 64c B=6 C=4 -> 8");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 6, true) == 4, "Ultra 64c B=6 C=8 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 7, true) == 4, "Ultra 64c B=7 C=8 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 8, true) == 4, "Ultra 64c B=8 b16_family=true C=8 -> 4");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 8, 9, true) == 2, "Ultra 64c B=9 b16_family=true C=8 -> 2");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(8, 2, 8, true) == 8, "Ultra 64c B=8 n_kv=2 b16_family=true C=8 -> 8");
        expect(p::metal_df2_attn_adapt_chunks_for_blk(24, 8, 6, true) == 1, "Ultra 64c B=6 C=24 -> 1");
    }

    // optimize()==false must keep all disabled even with overrides
    p::metal_df2_batch_a10_mpp_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);
    p::metal_df2_b16_adapt_set_override(1);
    p::metal_df2_batch_b_eff_set_override(1);
    p::metal_df2_large_m_set_override(1);
    p::metal_df2_large_m_sk_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_df2_batch_a10_mpp_enabled(), "optimize=false must disable DF2_BATCH_A10_MPP");
    expect(!p::metal_df2_batch_m32_nosk_enabled(), "optimize=false must disable m32_nosk");
    expect(!p::metal_df2_attn_1pass_enabled(), "optimize=false must disable DF2_ATTN_1PASS");
    expect(!p::metal_df2_ring_cow_enabled(), "optimize=false must disable DF2_RING_COW");
    expect(!p::metal_df2_b16_adapt_enabled(), "optimize=false must disable df2_b16_adapt");
    expect(!p::metal_df2_batch_b_eff_enabled(), "optimize=false must disable df2_batch_b_eff");
    expect(!p::metal_df2_large_m_enabled(), "optimize=false must disable DF2_LARGE_M");
    expect(!p::metal_df2_large_m_sk_enabled(), "optimize=false must disable DF2_LARGE_M_SK");
    g::metal::set_optimize(true);
    p::metal_df2_attn_1pass_set_override(-1);
    p::metal_df2_ring_cow_set_override(-1);
    p::metal_df2_b16_adapt_set_override(-1);
    p::metal_df2_batch_b_eff_set_override(-1);
    p::metal_df2_large_m_set_override(-1);
    p::metal_df2_large_m_sk_set_override(-1);

    // Non-Apple10 fail-closed check via hw_topo override (even with override=1)
    {
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);
        p::metal_df2_b16_adapt_set_override(1);
        p::metal_df2_batch_b_eff_set_override(1);
        expect(!p::metal_df2_attn_1pass_enabled(), "Apple9 must fail closed on DF2_ATTN_1PASS=1");
        expect(!p::metal_df2_ring_cow_enabled(), "Apple9 must fail closed on DF2_RING_COW=1");
        expect(!p::metal_df2_b16_adapt_enabled(), "Apple9 must fail closed on df2_b16_adapt=1");
        expect(!p::metal_df2_batch_b_eff_enabled(), "Apple9 must fail closed on df2_batch_b_eff=1");
        md::set_hw_topo_override_for_test(nullptr);
        p::metal_df2_attn_1pass_set_override(-1);
        p::metal_df2_ring_cow_set_override(-1);
        p::metal_df2_b16_adapt_set_override(-1);
        p::metal_df2_batch_b_eff_set_override(-1);
    }

    // RAM-tier gate check: < 96 GiB Apple10 and Apple9 must fail closed on DF2_LARGE_M even with override=1
    {
        md::MetalHwTopo fake64 = md::hw_topo();
        fake64.is_apple10 = true;
        fake64.host_ram_bytes = uint64_t(64) << 30;
        md::set_hw_topo_override_for_test(&fake64);
        p::metal_df2_large_m_set_override(1);
        p::metal_df2_large_m_sk_set_override(1);
        expect(!p::metal_df2_large_m_enabled(), "64 GiB Apple10 must fail closed on DF2_LARGE_M=1");
        expect(!p::metal_df2_large_m_sk_enabled(), "64 GiB Apple10 must fail closed on DF2_LARGE_M_SK=1");

        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_df2_large_m_set_override(1);
        p::metal_df2_large_m_sk_set_override(1);
        expect(!p::metal_df2_large_m_enabled(), "Apple9 must fail closed on DF2_LARGE_M=1");
        expect(!p::metal_df2_large_m_sk_enabled(), "Apple9 must fail closed on DF2_LARGE_M_SK=1");

        md::set_hw_topo_override_for_test(nullptr);
        p::metal_df2_large_m_set_override(-1);
        p::metal_df2_large_m_sk_set_override(-1);
    }

    // Prepare minimal valid GPU buffers so guard tests never dereference bogus pointers
    Buffer d_dummy(1024);
    p::Df2BatchAttnMppArgs base{};
    base.q = d_dummy.ptr;
    base.kblk = d_dummy.ptr;
    base.vblk = d_dummy.ptr;
    base.meta = d_dummy.ptr;
    base.part = d_dummy.ptr;
    base.spec_k = d_dummy.ptr;
    base.spec_v = d_dummy.ptr;
    for (int r = 0; r < 64; ++r) {
        base.kring[r] = d_dummy.ptr;
        base.vring[r] = d_dummy.ptr;
        base.tag[r] = d_dummy.ptr;
    }
    base.ring_slots = 256;
    base.window = 0;
    base.n_heads = 16;
    base.n_kv = 2;
    base.q_tiles = 2;
    base.n_blk = 8;
    base.is_causal = 1;
    base.n_spec = 0;
    base.n_reqs = 2;
    base.meta_stride = 4;
    base.s_off = 1;
    base.ep_off = 2;

    // Disabled override=0 must return false
    p::metal_df2_batch_a10_mpp_set_override(0);
    expect(!p::metal_df2_batch_attn_mpp_try(base, s, {}), "override=0 must reject launch");

    // Guard rejections with override=1 (runs on both Apple9 and Apple10)
    p::metal_df2_batch_a10_mpp_set_override(1);
    auto check_reject = [&](auto mutator, const char* msg) {
        p::Df2BatchAttnMppArgs a = base;
        mutator(a);
        expect(!p::metal_df2_batch_attn_mpp_try(a, s, {}), msg);
    };
    check_reject([](auto& a) { a.n_reqs = 0; }, "n_reqs=0 must fail");
    check_reject([](auto& a) { a.n_reqs = 65; }, "n_reqs=65 must fail");
    check_reject([](auto& a) { a.n_reqs = 64; a.kring[63] = nullptr; }, "n_reqs=64 null kring[63] must fail");
    check_reject([](auto& a) { a.n_reqs = 64; a.vring[63] = nullptr; }, "n_reqs=64 null vring[63] must fail");
    check_reject([](auto& a) { a.n_blk = 4; }, "n_blk=4 must fail");
    check_reject([](auto& a) { a.n_blk = 12; }, "n_blk=12 must fail");
    check_reject([](auto& a) { a.n_blk = 24; }, "n_blk=24 must fail");
    check_reject([](auto& a) { a.n_kv = 0; }, "n_kv=0 must fail");
    check_reject([](auto& a) { a.n_heads = 1; a.n_kv = 2; }, "n_heads < n_kv must fail");
    check_reject([](auto& a) { a.n_heads = 10; a.n_kv = 4; }, "n_heads % n_kv != 0 must fail");
    check_reject([](auto& a) { a.n_heads = 6; a.n_kv = 2; a.q_tiles = 1; }, "gqa=3 must fail");
    check_reject([](auto& a) { a.n_heads = 12; a.n_kv = 2; a.q_tiles = 1; }, "gqa=6 (gqa%4!=0) must fail");
    check_reject([](auto& a) { a.q_tiles = 1; }, "q_tiles != gqa/4 must fail");
    check_reject([](auto& a) { a.ring_slots = 0; }, "ring_slots=0 must fail");
    check_reject([](auto& a) { a.ring_slots = -4; }, "ring_slots<0 must fail");
    check_reject([](auto& a) { a.q = nullptr; }, "null q must fail");
    check_reject([](auto& a) { a.kblk = nullptr; }, "null kblk must fail");
    check_reject([](auto& a) { a.vblk = nullptr; }, "null vblk must fail");
    check_reject([](auto& a) { a.meta = nullptr; }, "null meta must fail");
    check_reject([](auto& a) { a.part = nullptr; }, "null part must fail");
    check_reject([](auto& a) { a.kring[0] = nullptr; }, "null kring[0] must fail");
    check_reject([](auto& a) { a.vring[0] = nullptr; }, "null vring[0] must fail");
    check_reject([](auto& a) { a.kring[1] = nullptr; }, "null kring[n_reqs-1] must fail");
    check_reject([](auto& a) { a.vring[1] = nullptr; }, "null vring[n_reqs-1] must fail");
    check_reject([](auto& a) { a.n_spec = 3; a.spec_k = nullptr; }, "n_spec>0 null spec_k must fail");
    check_reject([](auto& a) { a.n_spec = 3; a.spec_v = nullptr; }, "n_spec>0 null spec_v must fail");
    check_reject([](auto& a) { a.n_spec = -1; }, "n_spec<0 must fail");
    check_reject([](auto& a) { a.meta_stride = -1; }, "meta_stride<0 must fail");
    check_reject([](auto& a) { a.s_off = -1; }, "s_off<0 must fail");
    check_reject([](auto& a) { a.ep_off = -1; }, "ep_off<0 must fail");

    // Guard rejections for adaptive 1-pass / CoW attention
    p::Df2BatchAttnAdaptArgs abase{};
    abase.q = d_dummy.ptr;
    abase.kblk = d_dummy.ptr;
    abase.vblk = d_dummy.ptr;
    abase.meta = d_dummy.ptr;
    abase.part = d_dummy.ptr;
    abase.spec_k = d_dummy.ptr;
    abase.spec_v = d_dummy.ptr;
    abase.ao_out = d_dummy.ptr;
    for (int r = 0; r < 64; ++r) {
        abase.kring[r] = d_dummy.ptr;
        abase.vring[r] = d_dummy.ptr;
        abase.tag[r] = d_dummy.ptr;
        abase.pfx_kring[r] = d_dummy.ptr;
        abase.pfx_vring[r] = d_dummy.ptr;
        abase.pfx_tag[r] = d_dummy.ptr;
        abase.pfx_s[r] = 16;
        abase.pfx_epoch[r] = 1;
    }
    abase.ring_slots = 256;
    abase.window = 0;
    abase.n_heads = 16;
    abase.n_kv = 2;
    abase.q_tiles = 2;
    abase.n_blk = 8;
    abase.is_causal = 1;
    abase.n_spec = 0;
    abase.n_reqs = 16;
    abase.meta_stride = 4;
    abase.s_off = 1;
    abase.ep_off = 2;
    abase.pfx_s_off = -1;
    abase.n_chunks = 4;

    p::metal_df2_attn_1pass_set_override(0);
    p::metal_df2_ring_cow_set_override(0);
    p::metal_df2_b16_adapt_set_override(0);
    expect(!p::metal_df2_batch_attn_adapt_try(abase, 256, false, s), "adapt disabled must reject non-CoW");
    expect(!p::metal_df2_batch_attn_adapt_try(abase, 256, true, s), "adapt disabled must reject CoW");

    p::metal_df2_attn_1pass_set_override(0);
    p::metal_df2_ring_cow_set_override(1);
    p::metal_df2_b16_adapt_set_override(0);
    expect(!p::metal_df2_batch_attn_adapt_try(abase, 256, false, s), "COW=1 1PASS=0 must reject non-CoW");
    expect(!p::metal_df2_batch_attn_adapt_try(abase, 256, true, s), "COW=1 1PASS=0 must reject n_chunks=4");

    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);
    p::metal_df2_b16_adapt_set_override(0);
    auto check_adapt_reject = [&](auto mutator, bool use_cow, const char* msg) {
        p::Df2BatchAttnAdaptArgs a = abase;
        mutator(a);
        const uint64_t d0 = g::metal::stats().dispatches;
        expect(!p::metal_df2_batch_attn_adapt_try(a, 256, use_cow, s), msg);
        expect(g::metal::stats().dispatches == d0, "rejected adapt_try must emit 0 dispatches");
    };
    check_adapt_reject([](auto& a) { a.n_reqs = 0; }, false, "adapt n_reqs=0 must fail");
    check_adapt_reject([](auto& a) { a.n_reqs = 65; }, false, "adapt n_reqs=65 must fail");
    check_adapt_reject([](auto& a) { a.n_blk = 1; }, false, "adapt n_blk<2 must fail");
    check_adapt_reject([](auto& a) { a.n_blk = 9; }, false, "adapt n_blk>8 must fail when B16_ADAPT=0");
    check_adapt_reject([](auto& a) { a.n_blk = 12; }, false, "adapt n_blk=12 must fail when B16_ADAPT=0");
    check_adapt_reject([](auto& a) { a.n_blk = 24; }, false, "adapt n_blk=24 must fail");
    check_adapt_reject([](auto& a) { a.n_blk = 16; }, false, "adapt B=16 non-CoW must reject when B16_ADAPT=0");
    check_adapt_reject([](auto& a) { a.n_blk = 16; }, true, "adapt B=16 CoW must reject when B16_ADAPT=0");
    p::metal_df2_b16_adapt_set_override(1);
    check_adapt_reject([](auto& a) { a.n_blk = 0; }, false, "adapt n_blk=0 must fail when B16_ADAPT=1");
    check_adapt_reject([](auto& a) { a.n_blk = 1; }, false, "adapt n_blk=1 must fail when B16_ADAPT=1");
    check_adapt_reject([](auto& a) { a.n_blk = 17; }, false, "adapt n_blk=17 must fail when B16_ADAPT=1");
    check_adapt_reject([](auto& a) { a.n_blk = 24; }, false, "adapt n_blk=24 must fail when B16_ADAPT=1");
    p::metal_df2_ring_cow_set_override(0);
    check_adapt_reject([](auto& a) { a.n_blk = 16; }, true, "adapt B=16 CoW must reject when RING_COW=0");
    check_adapt_reject([](auto& a) { a.n_blk = 6; }, true, "adapt B=6 CoW must reject when RING_COW=0");
    p::metal_df2_ring_cow_set_override(1);
    p::metal_df2_b16_adapt_set_override(-1);
    check_adapt_reject([](auto& a) { a.ao_out = nullptr; }, false, "adapt no outputs must fail");
    check_adapt_reject([](auto& a) { a.ao_out = nullptr; a.xq_out = a.part; a.xd_out = nullptr; }, false,
                       "adapt xq_out without xd_out must fail");
    check_adapt_reject([](auto& a) { a.n_chunks = 4; a.part = nullptr; }, false, "adapt n_chunks=4 null part must fail");
    check_adapt_reject([](auto& a) { a.n_chunks = 34; }, false, "adapt n_chunks>33 must fail");
    check_adapt_reject([](auto& a) { a.n_chunks = -1; }, false, "adapt n_chunks<0 must fail");
    check_adapt_reject([](auto& a) { a.kring[0] = nullptr; }, false, "adapt non-CoW half-null kring must fail");
    check_adapt_reject([](auto& a) { a.kring[0] = nullptr; a.vring[0] = nullptr; }, false,
                       "adapt non-CoW null priv ring must fail");
    check_adapt_reject([](auto& a) { a.pfx_kring[0] = nullptr; }, true, "adapt CoW half-null pfx_kring must fail");
    check_adapt_reject([](auto& a) { a.kring[0] = nullptr; a.vring[0] = nullptr; a.pfx_kring[0] = nullptr; a.pfx_vring[0] = nullptr; },
                       true, "adapt CoW both priv and pfx null must fail");
    p::metal_df2_attn_1pass_set_override(-1);
    p::metal_df2_ring_cow_set_override(-1);

    if (!is_a10_m4) {
        p::metal_df2_batch_a10_mpp_set_override(1);
        p::metal_df2_batch_m32_nosk_set_override(1);
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);
        p::metal_df2_b16_adapt_set_override(1);
        p::metal_df2_batch_b_eff_set_override(1);
        p::metal_df2_large_m_set_override(1);
        p::metal_df2_large_m_sk_set_override(1);
        expect(!p::metal_df2_batch_attn_mpp_ready(), "non-Apple10/non-M4: ready() must remain false");
        expect(!p::metal_df2_batch_a10_mpp_enabled(), "non-Apple10/non-M4: enabled() must remain false with override=1");
        expect(!p::metal_df2_batch_m32_nosk_enabled(), "non-Apple10/non-M4: m32_nosk must remain false with override=1");
        expect(!p::metal_df2_batch_attn_mpp_try(base, s, {}), "non-Apple10/non-M4: try() must return false");
        expect(!p::metal_df2_batch_attn_adapt_ready(), "non-Apple10/non-M4: adapt_ready() must remain false");
        expect(!p::metal_df2_attn_1pass_enabled(), "non-Apple10/non-M4: 1pass must remain false with override=1");
        expect(!p::metal_df2_ring_cow_enabled(), "non-Apple10/non-M4: ring_cow must remain false with override=1");
        expect(!p::metal_df2_b16_adapt_enabled(), "non-Apple10/non-M4: b16_adapt must remain false with override=1");
        expect(!p::metal_df2_batch_b_eff_enabled(), "non-Apple10/non-M4: batch_b_eff must remain false with override=1");
        expect(!p::metal_df2_batch_attn_adapt_try(abase, 256, false, s), "non-Apple10/non-M4: adapt_try() must return false");
        expect(!p::metal_df2_large_m_ready(), "non-Apple10/non-M4: large_m_ready() must remain false");
        expect(!p::metal_df2_large_m_enabled(), "non-Apple10/non-M4: large_m_enabled() must remain false");
        expect(!p::metal_df2_large_m_sk_ready(), "non-Apple10/non-M4: large_m_sk_ready() must remain false");
        expect(!p::metal_df2_large_m_sk_enabled(), "non-Apple10/non-M4: large_m_sk_enabled() must remain false");
    } else {
        p::metal_df2_attn_1pass_set_override(0);
        p::metal_df2_ring_cow_set_override(0);
        p::metal_df2_b16_adapt_set_override(0);
        p::metal_df2_batch_b_eff_set_override(0);
        expect(!p::metal_df2_attn_1pass_enabled(), "Apple10 M4: 1pass override=0 must disable");
        expect(!p::metal_df2_ring_cow_enabled(), "Apple10 M4: ring_cow override=0 must disable");
        expect(!p::metal_df2_b16_adapt_enabled(), "Apple10 M4: b16_adapt override=0 must disable");
        expect(!p::metal_df2_batch_b_eff_enabled(), "Apple10 M4: batch_b_eff override=0 must disable");
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);
        p::metal_df2_b16_adapt_set_override(1);
        p::metal_df2_batch_b_eff_set_override(1);
        expect(p::metal_df2_batch_attn_adapt_ready(), "Apple10 M4: adapt_ready() must succeed");
        expect(p::metal_df2_attn_1pass_enabled(), "Apple10 M4: 1pass override=1 must enable");
        expect(p::metal_df2_ring_cow_enabled(), "Apple10 M4: ring_cow override=1 must enable");
        expect(p::metal_df2_b16_adapt_enabled(), "Apple10 M4: b16_adapt override=1 must enable");
        expect(p::metal_df2_batch_b_eff_enabled(), "Apple10 M4: batch_b_eff override=1 must enable");
        // Dependency check: batch_b_eff requires b16_adapt even when batch_b_eff override=1
        {
            struct ScopedBeffDepReset {
                ~ScopedBeffDepReset() {
                    p::metal_df2_b16_adapt_set_override(-1);
                    p::metal_df2_batch_b_eff_set_override(-1);
                }
            } beff_dep_guard;
            p::metal_df2_b16_adapt_set_override(0);
            p::metal_df2_batch_b_eff_set_override(1);
            expect(!p::metal_df2_batch_b_eff_enabled(),
                   "Apple10 M4: batch_b_eff must be false when b16_adapt override=0");
            p::metal_df2_b16_adapt_set_override(1);
            expect(p::metal_df2_batch_b_eff_enabled(),
                   "Apple10 M4: batch_b_eff must be true when both b16_adapt and batch_b_eff overrides=1");
        }
        p::metal_df2_attn_1pass_set_override(2);
        p::metal_df2_ring_cow_set_override(2);
        p::metal_df2_b16_adapt_set_override(2);
        p::metal_df2_batch_b_eff_set_override(2);
        expect(!p::metal_df2_attn_1pass_enabled(), "Apple10 M4: invalid override=2 must disable 1pass");
        expect(!p::metal_df2_ring_cow_enabled(), "Apple10 M4: invalid override=2 must disable ring_cow");
        expect(!p::metal_df2_b16_adapt_enabled(), "Apple10 M4: invalid override=2 must disable b16_adapt");
        expect(!p::metal_df2_batch_b_eff_enabled(), "Apple10 M4: invalid override=2 must disable batch_b_eff");
        p::metal_df2_attn_1pass_set_override(-1);
        p::metal_df2_ring_cow_set_override(-1);
        p::metal_df2_b16_adapt_set_override(-1);
        p::metal_df2_batch_b_eff_set_override(-1);
        if (md::parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") < 0) {
            expect(p::metal_df2_attn_1pass_enabled() == td.df2_attn_1pass,
                   "Apple10 M4: 1pass reset override=-1 must restore tier default");
        }
        if (md::parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") < 0) {
            expect(p::metal_df2_ring_cow_enabled() == td.df2_ring_cow,
                   "Apple10 M4: ring_cow reset override=-1 must restore tier default");
        }
        p::metal_df2_batch_a10_mpp_set_override(1);
        p::metal_df2_batch_m32_nosk_set_override(-1);
        expect(p::metal_df2_batch_attn_mpp_ready(), "Apple10 M4: ready() must succeed");
        expect(p::metal_df2_batch_a10_mpp_enabled(), "Apple10 M4: enabled() must be true with override=1");
        expect(p::metal_df2_batch_m32_nosk_enabled(), "Apple10 M4: m32_nosk follows batch_a10_mpp when override=-1");

        // Independent ablation overrides
        p::metal_df2_batch_m32_nosk_set_override(0);
        expect(p::metal_df2_batch_a10_mpp_enabled(), "m32_nosk=0 must not disable batch_a10_mpp");
        expect(!p::metal_df2_batch_m32_nosk_enabled(), "m32_nosk=0 must disable m32_nosk");
        p::metal_df2_batch_a10_mpp_set_override(0);
        p::metal_df2_batch_m32_nosk_set_override(1);
        expect(!p::metal_df2_batch_a10_mpp_enabled(), "batch_a10_mpp=0 must disable attn_mpp");
        expect(p::metal_df2_batch_m32_nosk_enabled(), "m32_nosk=1 must enable m32_nosk independently");

        // Selector checks for M=17..32 zero-atomic sk=1 policy
        p::metal_df2_batch_m32_nosk_set_override(0);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8_s2") == 0,
               "m32_nosk=0 2048x2048 -> pad_m32_16_k8_s2");
        p::metal_df2_batch_m32_nosk_set_override(1);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 2048x2048 -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 256, 2048, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 n_in=256 total_rows=2048 -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 128, 2048, 24), "none") == 0,
               "m32_nosk=1 n_in=128 (n_in%256!=0) total_rows=2048 -> none");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 384, 2048, 24), "none") == 0,
               "m32_nosk=1 n_in=384 (n_in%256!=0) total_rows=2048 -> none");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 5120, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 total_rows=5120 (>kDf2MaxSkTilesPad) -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 12288, 24), "pad_m32_32_k4") == 0,
               "m32_nosk=1 total_rows>=10000 -> pad_m32_32_k4");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2047, 24), "pad_m32_16_k8_s2") == 0,
               "m32_nosk=1 total_rows=2047 stays pad_m32_16_k8_s2");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 1536, 24), "pad_m32_16_k8_s2") == 0,
               "m32_nosk=1 total_rows<2048 stays pad_m32_16_k8_s2");

        // Large-M DF2 guard checks on Apple10
        const bool has_96g = md::hw_topo().host_ram_bytes >= (uint64_t(96) << 30);
        const void* w1[1] = {d_dummy.ptr};
        float* y1[1] = {d_dummy.as<float>()};
        int no1[1] = {256};
        if (!has_96g) {
            p::metal_df2_large_m_set_override(1);
            expect(!p::metal_df2_large_m_ready(), "Apple10 <96G: large_m_ready() must remain false");
            expect(!p::metal_df2_large_m_enabled(), "Apple10 <96G: large_m_enabled() must remain false");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 256, 64, s),
                   "Apple10 <96G: large_m_gemm_i8 must fail closed");
            p::metal_df2_large_m_set_override(0);
        } else {
            p::metal_df2_large_m_set_override(1);
            expect(p::metal_df2_large_m_ready(), "Apple10 >=96G: large_m_ready() must succeed");
            expect(p::metal_df2_large_m_enabled(), "Apple10 >=96G: override=1 -> enabled");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 256, 63, s),
                   "large_m i8 ncols=63 must fail");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 0, 256, 64, s),
                   "large_m i8 n_mats=0 must fail");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 4, 256, 64, s),
                   "large_m i8 n_mats=4 must fail");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 96, 64, s),
                   "large_m i8 n_in%64!=0 must fail");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, nullptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 256, 64, s),
                   "large_m i8 null x_i8 scratch must fail");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, nullptr,
                                                 y1, no1, 1, 256, 64, s),
                   "large_m i8 null x_s scratch must fail");
            p::metal_df2_large_m_set_override(2);
            expect(!p::metal_df2_large_m_enabled(), "large_m invalid override=2 -> disabled");
            p::metal_df2_large_m_set_override(0);
            expect(!p::metal_df2_large_m_enabled(), "large_m override=0 -> disabled");
            p::metal_df2_large_m_sk_set_override(1);
            expect(!p::metal_df2_large_m_sk_enabled(), "large_m=0 must disable large_m_sk even with sk override=1");
            p::metal_df2_large_m_set_override(1);
            expect(p::metal_df2_large_m_sk_ready(), "Apple10 >=96G: large_m_sk_ready() must succeed");
            expect(p::metal_df2_large_m_sk_enabled(), "Apple10 >=96G: large_m=1 & sk=1 -> sk enabled");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 256, 32, s),
                   "large_m_sk ncols=32 (<64) must fail and fall back to df2_a10");
            expect(!p::metal_df2_large_m_gemm_i8(w1, w1, d_dummy.ptr, d_dummy.ptr, d_dummy.as<float>(),
                                                 y1, no1, 1, 256, 63, s),
                   "large_m_sk ncols=63 (<64) must fail");
            p::metal_df2_large_m_sk_set_override(2);
            expect(!p::metal_df2_large_m_sk_enabled(), "large_m_sk invalid override=2 -> disabled");
            p::metal_df2_large_m_sk_set_override(0);
            expect(!p::metal_df2_large_m_sk_enabled(), "large_m_sk override=0 -> disabled");
            p::metal_df2_large_m_set_override(0);
        }
    }

    std::printf("test_policy_and_guards: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Helpers for Test 2: Raw part comparison & FP64 CPU reference for n_spec
// ============================================================================

struct PartCheckStats {
    float max_m_err = 0.0f;
    float max_l_err = 0.0f;
    float max_o_err = 0.0f;
    int nonfin = 0;
    int masked_mismatch = 0;
    int bad = 0;
};

PartCheckStats compare_raw_part(const std::vector<float>& got, const std::vector<float>& ref,
                                const int* s_vals, int n_reqs, int n_tiles, int window, int n_blk,
                                float tol, bool check_exact_tol) {
    PartCheckStats st{};
    const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
    for (int r = 0; r < n_reqs; ++r) {
        const int s = s_vals[r];
        const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
        const int nkeys = (s - lo) + n_blk;
        if (nkeys <= 0) continue;
        const int active_chunks = std::clamp((nkeys + kAttnChunk - 1) / kAttnChunk, 1, kMaxAttnChunks);
        const size_t req_base = size_t(r) * part_per_req;
        for (int c = 0; c < active_chunks; ++c) {
            for (int t = 0; t < n_tiles; ++t) {
                for (int qi = 0; qi < 32; ++qi) {
                    const size_t base = req_base + ((size_t(c) * size_t(n_tiles) + size_t(t)) * 32u + size_t(qi)) * 130u;
                    const float gm = got[base + 0];
                    const float gl = got[base + 1];
                    const float rm = ref[base + 0];
                    const float rl = ref[base + 1];

                    if (std::isnan(gm) || std::isinf(gl) || std::isnan(gl) || (std::isinf(gm) && gm > 0.0f)) {
                        ++st.nonfin;
                        ++st.bad;
                        continue;
                    }
                    if (rm == -std::numeric_limits<float>::infinity()) {
                        if (gm != -std::numeric_limits<float>::infinity() || gl != 0.0f) {
                            ++st.masked_mismatch;
                            ++st.bad;
                        }
                        for (int d = 0; d < kHd; ++d) {
                            if (got[base + 2u + size_t(d)] != 0.0f) {
                                ++st.masked_mismatch;
                                ++st.bad;
                            }
                        }
                        continue;
                    }
                    if (!std::isfinite(gm)) {
                        ++st.nonfin;
                        ++st.bad;
                        continue;
                    }
                    const float em = std::fabs(gm - rm);
                    const float el = std::fabs(gl - rl);
                    st.max_m_err = std::max(st.max_m_err, em);
                    st.max_l_err = std::max(st.max_l_err, el);
                    if (check_exact_tol && (em > tol || el > tol * std::max(1.0f, std::fabs(rl)))) {
                        ++st.bad;
                    }
                    for (int d = 0; d < kHd; ++d) {
                        const float go = got[base + 2u + size_t(d)];
                        const float ro = ref[base + 2u + size_t(d)];
                        if (!std::isfinite(go)) {
                            ++st.nonfin;
                            ++st.bad;
                            continue;
                        }
                        const float eo = std::fabs(go - ro);
                        st.max_o_err = std::max(st.max_o_err, eo);
                        if (check_exact_tol && eo > tol) {
                            ++st.bad;
                        }
                    }
                }
            }
        }
    }
    return st;
}

// CPU FP64 reference mirroring df2_attn_part_batch_f16 (including req==0 n_spec handling)
void cpu_ref_batch_attn_part(
    const std::vector<float>& q,
    const std::vector<std::vector<uint16_t>>& krings,
    const std::vector<std::vector<uint16_t>>& vrings,
    const std::vector<std::vector<int64_t>>& tags,
    const std::vector<float>& kblk, const std::vector<float>& vblk,
    const std::vector<float>& spec_k, const std::vector<float>& spec_v,
    const int* s_vals, const int* ep_vals,
    int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal, int n_spec_arg,
    std::vector<float>& part_out, std::vector<float>& ao_out) {
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
    part_out.assign(size_t(n_reqs) * part_per_req, 0.0f);
    ao_out.assign(size_t(n_reqs * n_blk) * size_t(n_heads * kHd), 0.0f);

    const double scale = 1.0 / std::sqrt(double(kHd));
    for (int req = 0; req < n_reqs; ++req) {
        const int s = s_vals[req];
        const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
        const int nprev = s - lo;
        const int n_spec = (req == 0) ? n_spec_arg : 0;
        const int s_real = s - n_spec;
        const int nctx = (s_real > lo) ? (s_real - lo) : 0;
        const int nkeys = nprev + n_blk;
        const int active_chunks = (nkeys > 0) ? std::clamp((nkeys + kAttnChunk - 1) / kAttnChunk, 1, kMaxAttnChunks) : 0;
        const int64_t ep = int64_t(ep_vals[req]) << 32;

        for (int tile_idx = 0; tile_idx < n_tiles; ++tile_idx) {
            const int kvh = tile_idx / q_tiles;
            const int qt = tile_idx - kvh * q_tiles;
            const int qh0 = kvh * gqa + qt * 4;

            for (int c = 0; c < active_chunks; ++c) {
                const int k_begin = c * kAttnChunk;
                const int k_end = std::min(k_begin + kAttnChunk, nkeys);

                for (int row = 0; row < n_blk; ++row) {
                    const int win_min_p = (window > 0) ? (s + row - window) : -1;
                    for (int g = 0; g < 4; ++g) {
                        const int qi = row * 4 + g;
                        const size_t q_off = (size_t(req * n_blk + row) * size_t(n_heads) + size_t(qh0 + g)) * size_t(kHd);
                        double m = -std::numeric_limits<double>::infinity();
                        double l = 0.0;
                        double o[kHd]{};

                        for (int k = k_begin; k < k_end; ++k) {
                            double kv[kHd];
                            double vv[kHd];
                            if (k < nctx) {
                                const int p = lo + k;
                                if (window > 0 && p <= win_min_p) continue;
                                const int slot = p % ring_slots;
                                if (!tags[size_t(req)].empty() && tags[size_t(req)][size_t(slot)] != (ep | int64_t(p))) {
                                    continue;
                                }
                                const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                                for (int d = 0; d < kHd; ++d) {
                                    kv[d] = double(ggml_fp16_to_fp32(krings[size_t(req)][off + size_t(d)]));
                                    vv[d] = double(ggml_fp16_to_fp32(vrings[size_t(req)][off + size_t(d)]));
                                }
                            } else if (k < nprev) {
                                const int p = lo + k;
                                if (window > 0 && p <= win_min_p) continue;
                                const int spec_idx = p - s_real;
                                const size_t off = (size_t(spec_idx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                                for (int d = 0; d < kHd; ++d) {
                                    kv[d] = double(std::clamp(spec_k[off + size_t(d)], -65504.0f, 65504.0f));
                                    vv[d] = double(std::clamp(spec_v[off + size_t(d)], -65504.0f, 65504.0f));
                                }
                            } else {
                                if (is_causal && k > nprev + row) continue;
                                const int blk_idx = k - nprev;
                                const size_t off = (size_t(req * n_blk + blk_idx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                                for (int d = 0; d < kHd; ++d) {
                                    kv[d] = double(std::clamp(kblk[off + size_t(d)], -65504.0f, 65504.0f));
                                    vv[d] = double(std::clamp(vblk[off + size_t(d)], -65504.0f, 65504.0f));
                                }
                            }
                            double sc = 0.0;
                            for (int d = 0; d < kHd; ++d) {
                                sc += double(std::clamp(float(double(q[q_off + size_t(d)]) * scale), -65504.0f, 65504.0f)) * kv[d];
                            }
                            const double mn = std::max(m, sc);
                            const double corr = (m == -std::numeric_limits<double>::infinity()) ? 0.0 : std::exp(m - mn);
                            const double pr = std::exp(sc - mn);
                            l = l * corr + pr;
                            m = mn;
                            for (int d = 0; d < kHd; ++d) o[d] = o[d] * corr + pr * vv[d];
                        }

                        const size_t pbase = size_t(req) * part_per_req +
                                             ((size_t(c) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u;
                        part_out[pbase + 0] = (m == -std::numeric_limits<double>::infinity())
                                                  ? -std::numeric_limits<float>::infinity()
                                                  : float(m);
                        part_out[pbase + 1] = float(l);
                        for (int d = 0; d < kHd; ++d) part_out[pbase + 2u + size_t(d)] = float(o[d]);
                    }
                }
            }

            // Merge chunks identically to df2_attn_merge_batch_f16
            for (int row = 0; row < n_blk; ++row) {
                for (int g = 0; g < 4; ++g) {
                    const int qi = row * 4 + g;
                    double M = -std::numeric_limits<double>::infinity();
                    for (int c = 0; c < active_chunks; ++c) {
                        const size_t pbase = size_t(req) * part_per_req +
                                             ((size_t(c) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u;
                        M = std::max(M, double(part_out[pbase + 0]));
                    }
                    double L = 0.0;
                    double o[kHd]{};
                    for (int c = 0; c < active_chunks; ++c) {
                        const size_t pbase = size_t(req) * part_per_req +
                                             ((size_t(c) * size_t(n_tiles) + size_t(tile_idx)) * 32u + size_t(qi)) * 130u;
                        const double mc = double(part_out[pbase + 0]);
                        const double w = (mc == -std::numeric_limits<double>::infinity()) ? 0.0 : std::exp(mc - M);
                        L += double(part_out[pbase + 1]) * w;
                        for (int d = 0; d < kHd; ++d) o[d] += double(part_out[pbase + 2u + size_t(d)]) * w;
                    }
                    const size_t ao_off = (size_t(req * n_blk + row) * size_t(n_heads) + size_t(qh0 + g)) * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) {
                        ao_out[ao_off + size_t(d)] = (L > 0.0) ? float(o[d] / L) : 0.0f;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Test 2: df2_attn_part_batch_f16_mpp Parity Matrix (Apple10 Metal 4)
// ============================================================================

int test_batch_attn_mpp_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    float worst_ao = 0.0f;
    float worst_xh = 0.0f;
    float worst_part_m = 0.0f;
    float worst_part_o = 0.0f;
    int total_cases = 0;

    auto run_ref_vs_mpp = [&](int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int is_causal,
                              const std::vector<int>& s_vec,
                              const std::vector<std::vector<uint16_t>>& h_krings,
                              const std::vector<std::vector<uint16_t>>& h_vrings,
                              const std::vector<std::vector<int64_t>>& h_tags,
                              const std::vector<float>& h_q,
                              const std::vector<float>& h_kblk,
                              const std::vector<float>& h_vblk,
                              const std::vector<int>& ep_vec,
                              bool check_part_tol, bool check_ao_tol, const char* label) {
        const int B = 8;
        const int gqa = n_heads / n_kv;
        const int q_tiles = gqa / 4;
        const int n_tiles = n_kv * q_tiles;
        const int HQ = n_heads * kHd;
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;

        std::unique_ptr<Buffer> d_kring[64], d_vring[64], d_tag[64];
        const void* krings[64]{};
        const void* vrings[64]{};
        const int64_t* tags[64]{};
        bool any_tag = false;
        for (int r = 0; r < n_reqs; ++r) {
            d_kring[r] = std::make_unique<Buffer>(h_krings[size_t(r)].size() * sizeof(uint16_t));
            d_vring[r] = std::make_unique<Buffer>(h_vrings[size_t(r)].size() * sizeof(uint16_t));
            d_kring[r]->put(h_krings[size_t(r)].data(), h_krings[size_t(r)].size() * sizeof(uint16_t));
            d_vring[r]->put(h_vrings[size_t(r)].data(), h_vrings[size_t(r)].size() * sizeof(uint16_t));
            krings[r] = d_kring[r]->ptr;
            vrings[r] = d_vring[r]->ptr;
            if (!h_tags[size_t(r)].empty()) {
                d_tag[r] = std::make_unique<Buffer>(h_tags[size_t(r)].size() * sizeof(int64_t));
                d_tag[r]->put(h_tags[size_t(r)].data(), h_tags[size_t(r)].size() * sizeof(int64_t));
                tags[r] = static_cast<const int64_t*>(d_tag[r]->ptr);
                any_tag = true;
            }
        }
        const int64_t* const* tags_arg = any_tag ? tags : nullptr;

        Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk);
        std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
        for (int r = 0; r < n_reqs; ++r) {
            h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
            h_meta[size_t(r * 4 + 2)] = ep_vec[size_t(r)];
        }
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

        const size_t part_n = size_t(n_reqs) * part_per_req;
        const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);
        Buffer d_part_ref(part_n * sizeof(float)), d_part_mpp(part_n * sizeof(float));
        Buffer d_ao_ref(ao_n * sizeof(float)), d_ao_mpp(ao_n * sizeof(float));
        Buffer d_xh_ref(ao_n * sizeof(uint16_t)), d_xh_mpp(ao_n * sizeof(uint16_t));
        // Poison output buffers with NaN bits to verify active chunks are fully overwritten
        ck(g::memset_device(d_part_ref.ptr, 0xFF, part_n * sizeof(float)));
        ck(g::memset_device(d_part_mpp.ptr, 0xFF, part_n * sizeof(float)));
        ck(g::memset_device(d_ao_mpp.ptr, 0xFF, ao_n * sizeof(float)));
        ck(g::memset_device(d_xh_mpp.ptr, 0xFF, ao_n * sizeof(uint16_t)));

        p::metal_df2_batch_a10_mpp_set_override(0);
        if (!md::df2_test_attn_batch_f16(
                d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags_arg,
                d_part_ref.as(), d_ao_ref.as(), nullptr, nullptr, d_xh_ref.ptr,
                n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
            std::printf("FAIL %s: reference dispatch returned false\n", label);
            ++bad;
            return;
        }
        p::metal_df2_batch_a10_mpp_set_override(1);
        if (!md::df2_test_attn_batch_f16(
                d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags_arg,
                d_part_mpp.as(), d_ao_mpp.as(), nullptr, nullptr, d_xh_mpp.ptr,
                n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
            std::printf("FAIL %s: MPP dispatch returned false\n", label);
            ++bad;
            return;
        }
        ck(g::stream_synchronize(s));

        auto got_part = d_part_mpp.read<float>(part_n);
        auto ref_part = d_part_ref.read<float>(part_n);
        auto got_ao = d_ao_mpp.read<float>(ao_n);
        auto ref_ao = d_ao_ref.read<float>(ao_n);
        auto got_xh = d_xh_mpp.read<uint16_t>(ao_n);
        auto ref_xh = d_xh_ref.read<uint16_t>(ao_n);

        const PartCheckStats ps = compare_raw_part(got_part, ref_part, s_vec.data(), n_reqs, n_tiles,
                                                   window, B, 1e-2f, check_part_tol);
        if (check_part_tol) {
            worst_part_m = std::max(worst_part_m, ps.max_m_err);
            worst_part_o = std::max(worst_part_o, ps.max_o_err);
        }

        float case_ao_err = 0.0f, case_xh_err = 0.0f;
        int ao_nonfin = 0, ao_bad = 0;
        for (size_t i = 0; i < ao_n; ++i) {
            const float g_ao = got_ao[i];
            const float g_xh = ggml_fp16_to_fp32(got_xh[i]);
            if (!std::isfinite(g_ao) || !std::isfinite(g_xh)) {
                ++ao_nonfin;
                ++ao_bad;
                continue;
            }
            if (check_ao_tol) {
                const float ea = std::fabs(g_ao - ref_ao[i]);
                const float ex = std::fabs(g_xh - ggml_fp16_to_fp32(ref_xh[i]));
                case_ao_err = std::max(case_ao_err, ea);
                case_xh_err = std::max(case_xh_err, ex);
                if (ea > 1e-2f || ex > 1e-2f) ++ao_bad;
            }
        }
        worst_ao = std::max(worst_ao, case_ao_err);
        worst_xh = std::max(worst_xh, case_xh_err);
        ++total_cases;

        if (ps.bad > 0 || ao_bad > 0) {
            std::printf("FAIL %s: part_bad=%d (nonfin=%d masked=%d max_m=%.3e max_l=%.3e max_o=%.3e) "
                        "ao_bad=%d (nonfin=%d max_ao=%.3e max_xh=%.3e)\n",
                        label, ps.bad, ps.nonfin, ps.masked_mismatch, ps.max_m_err, ps.max_l_err, ps.max_o_err,
                        ao_bad, ao_nonfin, case_ao_err, case_xh_err);
            bad += ps.bad + ao_bad;
        }
    };

    // Case A: Heterogeneous s matrix across n_reqs = {1, 2, 4, 8}, ring_slots = {256, 2048},
    // is_causal = {0, 1}, window = {0, 64} (+ extra GQA=4 and GQA=12 geometries + s < 0 edge).
    const int s_pool_256[8]  = {0, 17, 32, 64, 137, 255, 310, 512};
    const int s_pool_2048[8] = {0, 17, 32, 64, 137, 255, 310, 2090};

    for (int ring_slots : {256, 2048}) {
        const int n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<std::vector<uint16_t>> krings(8), vrings(8);
        for (int r = 0; r < 8; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
        }

        const int* pool = (ring_slots == 256) ? s_pool_256 : s_pool_2048;
        for (int n_reqs : {1, 2, 4, 8}) {
            for (int window : {0, 64}) {
                for (int is_causal : {0, 1}) {
                    std::vector<int> s_vec(static_cast<size_t>(n_reqs)), ep_vec(static_cast<size_t>(n_reqs));
                    std::vector<std::vector<int64_t>> tags(static_cast<size_t>(n_reqs));
                    for (int r = 0; r < n_reqs; ++r) {
                        // Rotate starting offset for n_reqs < 8 so empty/multi-chunk/wrap are all exercised
                        const int idx = (n_reqs == 1) ? ((window > 0 ? 6 : 4) + is_causal) % 8
                                                      : (r + (is_causal ? 3 : 0)) % 8;
                        s_vec[size_t(r)] = pool[idx];
                        ep_vec[size_t(r)] = 5 + r;
                        tags[size_t(r)].assign(size_t(ring_slots), -1);
                        const int s_pos = s_vec[size_t(r)];
                        const int fill_lo = std::max(0, s_pos - ring_slots);
                        for (int pos = fill_lo; pos < s_pos; ++pos) {
                            tags[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
                        }
                    }
                    auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
                    auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
                    auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "CaseA(R=%d,ring=%d,win=%d,causal=%d)",
                                  n_reqs, ring_slots, window, is_causal);
                    run_ref_vs_mpp(n_reqs, ring_slots, window, n_heads, n_kv, is_causal,
                                   s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                                   /*check_part_tol=*/true, /*check_ao_tol=*/true, lbl);
                }
            }
        }
    }

    // Extra GQA geometries (gqa=4 and gqa=12) + s < 0 safety check
    for (int gqa_mult : {4, 12}) {
        const int n_reqs = 4, ring_slots = 256, n_kv = 2, n_heads = n_kv * gqa_mult, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<std::vector<uint16_t>> krings(4), vrings(4);
        std::vector<std::vector<int64_t>> tags(4);
        std::vector<int> s_vec = {0, 33, 129, 270};
        std::vector<int> ep_vec = {2, 3, 4, 5};
        for (int r = 0; r < n_reqs; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            tags[size_t(r)].assign(size_t(ring_slots), -1);
            for (int pos = std::max(0, s_vec[size_t(r)] - ring_slots); pos < s_vec[size_t(r)]; ++pos) {
                tags[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
            }
        }
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "CaseA_GQA(gqa=%d)", gqa_mult);
        run_ref_vs_mpp(n_reqs, ring_slots, 64, n_heads, n_kv, 1,
                       s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                       true, true, lbl);
    }

    // s < 0 edge case (no OOB read, parity with reference)
    {
        const int n_reqs = 4, ring_slots = 256, n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<std::vector<uint16_t>> krings(4), vrings(4);
        std::vector<std::vector<int64_t>> tags(4);
        std::vector<int> s_vec = {-1, -3, 0, 12};
        std::vector<int> ep_vec = {1, 2, 3, 4};
        for (int r = 0; r < n_reqs; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            tags[size_t(r)].assign(size_t(ring_slots), -1);
            for (int pos = 0; pos < s_vec[size_t(r)]; ++pos) {
                tags[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
            }
        }
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        run_ref_vs_mpp(n_reqs, ring_slots, 0, n_heads, n_kv, 1,
                       s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                       true, true, "CaseA_NegS");
    }

    // Case B: Stale/mismatched tags + NaN/Inf poison in invalid ring slots + all-masked chunks & sub-tiles
    for (int window : {0, 64}) {
        const int n_reqs = 4, ring_slots = 256, n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<int> s_vec = {140, 137, 70, 32};
        std::vector<int> ep_vec = {7, 8, 9, 10};
        std::vector<std::vector<uint16_t>> krings(4), vrings(4);
        std::vector<std::vector<int64_t>> tags(4);

        constexpr uint16_t kFp16QNaN = 0x7E00u;
        constexpr uint16_t kFp16Inf  = 0x7C00u;

        for (int r = 0; r < n_reqs; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            tags[size_t(r)].assign(size_t(ring_slots), -1);
            for (int pos = 0; pos < s_vec[size_t(r)]; ++pos) {
                bool keep = true;
                if (r == 0) {
                    // Chunk 0 [0..63] completely stale; chunk 1 sub-tile 0 [64..95] stale; [96..139] valid
                    if (pos < 96) keep = false;
                } else if (r == 1) {
                    // Chunk 1 sub-tile 1 [96..127] stale; alternating stale in chunk 0
                    if ((pos >= 96 && pos < 128) || (pos < 64 && (pos % 3 == 0))) keep = false;
                } else if (r == 2) {
                    // ALL ring entries stale -> chunk 0 completely masked (-INFINITY/0), chunk 1 only kblk
                    keep = false;
                } else if (r == 3) {
                    // Mixed stale with wrong epoch
                    if (pos % 2 == 1) keep = false;
                }
                const int slot = pos % ring_slots;
                if (keep) {
                    tags[size_t(r)][size_t(slot)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
                } else {
                    // Wrong epoch or wrong pos + poison KV ring with NaN/Inf to ensure kernel never reads stale slots
                    tags[size_t(r)][size_t(slot)] = (pos % 2 == 0)
                                                        ? ((int64_t(ep_vec[size_t(r)] - 1) << 32) | int64_t(pos))
                                                        : -1;
                    for (int kvh = 0; kvh < n_kv; ++kvh) {
                        const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            krings[size_t(r)][off + size_t(d)] = (d & 1) ? kFp16QNaN : kFp16Inf;
                            vrings[size_t(r)][off + size_t(d)] = (d & 1) ? kFp16Inf : kFp16QNaN;
                        }
                    }
                }
            }
        }
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "CaseB_StaleAllMasked(win=%d)", window);
        run_ref_vs_mpp(n_reqs, ring_slots, window, n_heads, n_kv, 1,
                       s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                       true, true, lbl);
    }

    // Case C: n_spec = 3 (req == 0 uses spec_k/spec_v, req > 0 ignores n_spec) vs FP64 CPU reference
    {
        const int n_reqs = 4, ring_slots = 256, n_heads = 16, n_kv = 2, B = 8, n_spec = 3;
        const int gqa = n_heads / n_kv;
        const int q_tiles = gqa / 4;
        const int n_tiles = n_kv * q_tiles;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t part_n = size_t(n_reqs) * part_per_req;

        const std::vector<std::vector<int>> s_configs = {
            {67, 70, 5, 130},   // req=0: s_real=64 (chunk 0=ring, chunk 1=spec+blk)
            {62, 62, 3, 66},    // req=0: s_real=59 (chunk 0 straddles ring+spec+blk); req=1 same s=62 must use ring
        };
        const int ep_vals[4] = {11, 12, 13, 14};

        for (size_t ci = 0; ci < s_configs.size(); ++ci) {
            for (int causal_win = 0; causal_win < 2; ++causal_win) {
                const int window = causal_win ? 64 : 0;
                const int is_causal = causal_win ? 1 : 0;
                const auto& s_vec = s_configs[ci];

                std::vector<std::vector<uint16_t>> krings(4), vrings(4);
                std::vector<std::vector<int64_t>> tags(4);
                std::unique_ptr<Buffer> d_kring[4], d_vring[4], d_tag[4];
                for (int r = 0; r < n_reqs; ++r) {
                    krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
                    vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
                    tags[size_t(r)].assign(size_t(ring_slots), -1);
                    for (int pos = 0; pos < s_vec[size_t(r)]; ++pos) {
                        tags[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vals[r]) << 32) | int64_t(pos);
                    }
                    d_kring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_vring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_tag[r] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                    d_kring[r]->put(krings[size_t(r)].data(), ring_elems * sizeof(uint16_t));
                    d_vring[r]->put(vrings[size_t(r)].data(), ring_elems * sizeof(uint16_t));
                    d_tag[r]->put(tags[size_t(r)].data(), size_t(ring_slots) * sizeof(int64_t));
                }

                auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
                auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
                auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
                // Distinct large-contrast spec_k/spec_v so req>0 reading spec_k would immediately fail parity
                auto h_spec_k = rand_f32(size_t(n_spec) * size_t(n_kv * kHd), rng, 0.4f, 0.9f);
                auto h_spec_v = rand_f32(size_t(n_spec) * size_t(n_kv * kHd), rng, -0.9f, -0.4f);

                Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk), d_spec_k(h_spec_k), d_spec_v(h_spec_v);
                std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
                for (int r = 0; r < n_reqs; ++r) {
                    h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
                    h_meta[size_t(r * 4 + 2)] = ep_vals[r];
                }
                Buffer d_meta(h_meta.size() * sizeof(int32_t));
                d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
                Buffer d_part(part_n * sizeof(float));
                ck(g::memset_device(d_part.ptr, 0xFF, part_n * sizeof(float)));

                p::Df2BatchAttnMppArgs a{};
                a.q = d_q.ptr;
                a.kblk = d_kblk.ptr;
                a.vblk = d_vblk.ptr;
                a.meta = d_meta.ptr;
                a.part = d_part.ptr;
                a.spec_k = d_spec_k.ptr;
                a.spec_v = d_spec_v.ptr;
                for (int r = 0; r < n_reqs; ++r) {
                    a.kring[r] = d_kring[r]->ptr;
                    a.vring[r] = d_vring[r]->ptr;
                    a.tag[r] = d_tag[r]->ptr;
                }
                a.ring_slots = ring_slots;
                a.window = window;
                a.n_heads = n_heads;
                a.n_kv = n_kv;
                a.q_tiles = q_tiles;
                a.n_blk = B;
                a.is_causal = is_causal;
                a.n_spec = n_spec;
                a.n_reqs = n_reqs;
                a.meta_stride = 4;
                a.s_off = 1;
                a.ep_off = 2;

                const void* ptrs[20]{};
                g::metal::Access modes[20]{};
                size_t sizes[20]{};
                size_t nres = 0;
                auto add_res = [&](const void* ptr, g::metal::Access m, size_t sz) {
                    ptrs[nres] = ptr;
                    modes[nres] = m;
                    sizes[nres] = sz;
                    ++nres;
                };
                add_res(a.q, g::metal::Access::R, h_q.size() * sizeof(float));
                add_res(a.kblk, g::metal::Access::R, h_kblk.size() * sizeof(float));
                add_res(a.vblk, g::metal::Access::R, h_vblk.size() * sizeof(float));
                add_res(a.meta, g::metal::Access::R, h_meta.size() * sizeof(int32_t));
                add_res(a.part, g::metal::Access::W, part_n * sizeof(float));
                add_res(a.spec_k, g::metal::Access::R, h_spec_k.size() * sizeof(float));
                add_res(a.spec_v, g::metal::Access::R, h_spec_v.size() * sizeof(float));
                for (int r = 0; r < n_reqs; ++r) {
                    add_res(a.kring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
                    add_res(a.vring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
                    add_res(a.tag[r], g::metal::Access::R, size_t(ring_slots) * sizeof(int64_t));
                }

                p::metal_df2_batch_a10_mpp_set_override(1);
                if (!p::metal_df2_batch_attn_mpp_try(a, s, {ptrs, nres, true, nullptr, modes, sizes})) {
                    std::printf("FAIL CaseC_nSpec(ci=%zu,cw=%d): mpp_try returned false\n", ci, causal_win);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_part = d_part.read<float>(part_n);
                std::vector<float> ref_part, ref_ao;
                cpu_ref_batch_attn_part(h_q, krings, vrings, tags, h_kblk, h_vblk, h_spec_k, h_spec_v,
                                        s_vec.data(), ep_vals, n_reqs, ring_slots, window, n_heads, n_kv, B,
                                        is_causal, n_spec, ref_part, ref_ao);

                const PartCheckStats ps = compare_raw_part(got_part, ref_part, s_vec.data(), n_reqs, n_tiles,
                                                           window, B, 1e-2f, true);
                worst_part_m = std::max(worst_part_m, ps.max_m_err);
                worst_part_o = std::max(worst_part_o, ps.max_o_err);
                ++total_cases;
                if (ps.bad > 0) {
                    std::printf("FAIL CaseC_nSpec(ci=%zu,cw=%d): bad=%d nonfin=%d max_m=%.3e max_l=%.3e max_o=%.3e\n",
                                ci, causal_win, ps.bad, ps.nonfin, ps.max_m_err, ps.max_l_err, ps.max_o_err);
                    bad += ps.bad;
                }
            }
        }
    }

    // Case D: Large Q/K/V magnitudes (> 65504.0f clamp safety, 0 NaN/Inf)
    {
        const int n_reqs = 2, ring_slots = 256, n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<int> s_vec = {40, 80};
        std::vector<int> ep_vec = {20, 21};
        std::vector<std::vector<uint16_t>> krings(2), vrings(2);
        std::vector<std::vector<int64_t>> tags(2);
        for (int r = 0; r < n_reqs; ++r) {
            auto kf = rand_f32(ring_elems, rng, -50000.0f, 50000.0f);
            auto vf = rand_f32(ring_elems, rng, -50000.0f, 50000.0f);
            kf[0] = 65504.0f;
            vf[0] = -65504.0f;
            krings[size_t(r)] = f32_to_f16_vec(kf);
            vrings[size_t(r)] = f32_to_f16_vec(vf);
            tags[size_t(r)].assign(size_t(ring_slots), -1);
            for (int pos = 0; pos < s_vec[size_t(r)]; ++pos) {
                tags[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
            }
        }
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -200000.0f, 200000.0f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -200000.0f, 200000.0f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -200000.0f, 200000.0f);
        h_q[0] = 1e6f;
        h_q[1] = -1e6f;
        h_kblk[0] = 5e5f;
        h_vblk[0] = -5e5f;
        run_ref_vs_mpp(n_reqs, ring_slots, 64, n_heads, n_kv, 1,
                       s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                       /*check_part_tol=*/false, /*check_ao_tol=*/false, "CaseD_LargeMagnitudeClamp");

        // Also test n_spec = 2 with >65504.0f values in spec_k/spec_v directly via metal_df2_batch_attn_mpp_try
        const int n_spec = 2;
        const int n_tiles = n_kv * ((n_heads / n_kv) / 4);
        const size_t part_n = size_t(n_reqs) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        auto h_spec_k = rand_f32(size_t(n_spec) * size_t(n_kv * kHd), rng, -300000.0f, 300000.0f);
        auto h_spec_v = rand_f32(size_t(n_spec) * size_t(n_kv * kHd), rng, -300000.0f, 300000.0f);
        h_spec_k[0] = 1e6f;
        h_spec_v[0] = -1e6f;
        Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk), d_sk(h_spec_k), d_sv(h_spec_v);
        Buffer d_kr0(ring_elems * sizeof(uint16_t)), d_vr0(ring_elems * sizeof(uint16_t)), d_t0(size_t(ring_slots) * 8u);
        Buffer d_kr1(ring_elems * sizeof(uint16_t)), d_vr1(ring_elems * sizeof(uint16_t)), d_t1(size_t(ring_slots) * 8u);
        d_kr0.put(krings[0].data(), ring_elems * 2u); d_vr0.put(vrings[0].data(), ring_elems * 2u); d_t0.put(tags[0].data(), size_t(ring_slots) * 8u);
        d_kr1.put(krings[1].data(), ring_elems * 2u); d_vr1.put(vrings[1].data(), ring_elems * 2u); d_t1.put(tags[1].data(), size_t(ring_slots) * 8u);
        int32_t h_meta[8] = {0, s_vec[0], ep_vec[0], 0, 0, s_vec[1], ep_vec[1], 0};
        Buffer d_meta(sizeof(h_meta));
        d_meta.put(h_meta, sizeof(h_meta));
        Buffer d_part(part_n * sizeof(float));
        ck(g::memset_device(d_part.ptr, 0xFF, part_n * sizeof(float)));

        p::Df2BatchAttnMppArgs a{};
        a.q = d_q.ptr; a.kblk = d_kblk.ptr; a.vblk = d_vblk.ptr; a.meta = d_meta.ptr; a.part = d_part.ptr;
        a.spec_k = d_sk.ptr; a.spec_v = d_sv.ptr;
        a.kring[0] = d_kr0.ptr; a.vring[0] = d_vr0.ptr; a.tag[0] = d_t0.ptr;
        a.kring[1] = d_kr1.ptr; a.vring[1] = d_vr1.ptr; a.tag[1] = d_t1.ptr;
        a.ring_slots = ring_slots; a.window = 64; a.n_heads = n_heads; a.n_kv = n_kv;
        a.q_tiles = (n_heads / n_kv) / 4; a.n_blk = B; a.is_causal = 1; a.n_spec = n_spec;
        a.n_reqs = n_reqs; a.meta_stride = 4; a.s_off = 1; a.ep_off = 2;
        const void* ptrs[13] = {a.q, a.kblk, a.vblk, a.meta, a.part, a.spec_k, a.spec_v,
                                a.kring[0], a.vring[0], a.tag[0], a.kring[1], a.vring[1], a.tag[1]};
        const g::metal::Access modes[13] = {
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W,
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R};
        const size_t sizes[13] = {
            h_q.size() * 4u, h_kblk.size() * 4u, h_vblk.size() * 4u, sizeof(h_meta), part_n * 4u,
            h_spec_k.size() * 4u, h_spec_v.size() * 4u, ring_elems * 2u, ring_elems * 2u, size_t(ring_slots) * 8u,
            ring_elems * 2u, ring_elems * 2u, size_t(ring_slots) * 8u};
        p::metal_df2_batch_a10_mpp_set_override(1);
        if (!p::metal_df2_batch_attn_mpp_try(a, s, {ptrs, 13u, true, nullptr, modes, sizes})) {
            std::printf("FAIL CaseD_LargeMagnitudeSpec: mpp_try returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            auto got_part = d_part.read<float>(part_n);
            const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
            int nonfin = 0;
            for (int r = 0; r < n_reqs; ++r) {
                const int sv = s_vec[size_t(r)];
                const int lo = (sv - 63 > 0) ? (sv - 63) : 0;
                const int active_chunks = std::clamp(((sv - lo) + B + kAttnChunk - 1) / kAttnChunk, 1, kMaxAttnChunks);
                for (int c = 0; c < active_chunks; ++c) {
                    for (int t = 0; t < n_tiles; ++t) {
                        for (int qi = 0; qi < 32; ++qi) {
                            const size_t base = size_t(r) * part_per_req +
                                                ((size_t(c) * size_t(n_tiles) + size_t(t)) * 32u + size_t(qi)) * 130u;
                            if (std::isnan(got_part[base + 0]) || (std::isinf(got_part[base + 0]) && got_part[base + 0] > 0.0f) ||
                                !std::isfinite(got_part[base + 1]) || got_part[base + 1] < 0.0f) {
                                ++nonfin;
                            }
                            for (int d = 0; d < kHd; ++d) {
                                if (!std::isfinite(got_part[base + 2u + size_t(d)])) ++nonfin;
                            }
                        }
                    }
                }
            }
            ++total_cases;
            if (nonfin > 0) {
                std::printf("FAIL CaseD_LargeMagnitudeSpec: nonfin=%d\n", nonfin);
                bad += nonfin;
            }
        }
    }

    // Case E: Untagged KV ring (tag[r] == nullptr for all reqs AND mixed null/non-null tags)
    {
        const int n_reqs = 4, ring_slots = 256, n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        std::vector<std::vector<uint16_t>> krings(4), vrings(4);
        for (int r = 0; r < n_reqs; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
        }
        std::vector<int> s_vec = {0, 32, 137, 310};
        std::vector<int> ep_vec = {1, 2, 3, 4};
        std::vector<std::vector<int64_t>> null_tags(4);  // empty => tags_arg == nullptr (all tag[r] == nullptr)
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.6f, 0.6f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        for (int window : {0, 64}) {
            for (int is_causal : {0, 1}) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "CaseE_NullTagsAll(win=%d,causal=%d)", window, is_causal);
                run_ref_vs_mpp(n_reqs, ring_slots, window, n_heads, n_kv, is_causal,
                               s_vec, krings, vrings, null_tags, h_q, h_kblk, h_vblk, ep_vec,
                               true, true, lbl);
            }
        }
        // Mixed: r=0,2 have tag[r]==nullptr, r=1,3 have populated tags (with stale slots on r=3)
        std::vector<std::vector<int64_t>> mixed_tags(4);
        mixed_tags[1].assign(size_t(ring_slots), -1);
        for (int pos = 0; pos < s_vec[1]; ++pos) {
            mixed_tags[1][size_t(pos % ring_slots)] = (int64_t(ep_vec[1]) << 32) | int64_t(pos);
        }
        mixed_tags[3].assign(size_t(ring_slots), -1);
        for (int pos = std::max(0, s_vec[3] - ring_slots); pos < s_vec[3]; ++pos) {
            if (pos % 4 != 0) {
                mixed_tags[3][size_t(pos % ring_slots)] = (int64_t(ep_vec[3]) << 32) | int64_t(pos);
            }
        }
        run_ref_vs_mpp(n_reqs, ring_slots, 64, n_heads, n_kv, 1,
                       s_vec, krings, vrings, mixed_tags, h_q, h_kblk, h_vblk, ep_vec,
                       true, true, "CaseE_NullTagsMixed");
    }

    // Case F: High-concurrency n_reqs = {16, 32, 64} (heterogeneous s, ring wrap, stale/NaN poison, causal & non-causal)
    for (int n_reqs : {16, 32, 64}) {
        const int ring_slots = 256, n_heads = 16, n_kv = 2, B = 8;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        constexpr uint16_t kFp16QNaN = 0x7E00u;
        std::vector<std::vector<uint16_t>> krings(static_cast<size_t>(n_reqs)), vrings(static_cast<size_t>(n_reqs));
        std::vector<std::vector<int64_t>> tags(static_cast<size_t>(n_reqs));
        std::vector<int> s_vec(static_cast<size_t>(n_reqs)), ep_vec(static_cast<size_t>(n_reqs));
        const int s_pat[8] = {0, 17, 32, 64, 137, 255, 310, 512};
        for (int r = 0; r < n_reqs; ++r) {
            krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            s_vec[size_t(r)] = s_pat[r % 8];
            ep_vec[size_t(r)] = 100 + r;
            tags[size_t(r)].assign(size_t(ring_slots), -1);
            const int sv = s_vec[size_t(r)];
            const int fill_lo = std::max(0, sv - ring_slots);
            for (int pos = fill_lo; pos < sv; ++pos) {
                const int slot = pos % ring_slots;
                // Inject stale/NaN entries on every 7th req to test 64-req tag isolation
                if ((r % 7 == 0) && (pos % 5 == 0)) {
                    tags[size_t(r)][size_t(slot)] = -1;
                    for (int kvh = 0; kvh < n_kv; ++kvh) {
                        const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            krings[size_t(r)][off + size_t(d)] = kFp16QNaN;
                            vrings[size_t(r)][off + size_t(d)] = kFp16QNaN;
                        }
                    }
                } else {
                    tags[size_t(r)][size_t(slot)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
                }
            }
        }
        auto h_q = rand_f32(size_t(n_reqs * B) * size_t(n_heads * kHd), rng, -0.5f, 0.5f);
        auto h_kblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.4f, 0.4f);
        auto h_vblk = rand_f32(size_t(n_reqs * B) * size_t(n_kv * kHd), rng, -0.4f, 0.4f);
        for (int window : {0, 64}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "CaseF_HighConc(R=%d,win=%d)", n_reqs, window);
            run_ref_vs_mpp(n_reqs, ring_slots, window, n_heads, n_kv, /*is_causal=*/(window ? 1 : 0),
                           s_vec, krings, vrings, tags, h_q, h_kblk, h_vblk, ep_vec,
                           true, true, lbl);
        }
    }

    std::printf("test_batch_attn_mpp_parity (%d cases): %s (worst_part_m=%.3e worst_part_o=%.3e worst_ao=%.3e worst_xh=%.3e)\n",
                total_cases, bad ? "FAIL" : "OK", worst_part_m, worst_part_o, worst_ao, worst_xh);
    return bad;
}

// ============================================================================
// Test 3: df2_a10_q8_coop_pad_m32_16_k8 (sk=1) Parity Matrix (Apple10 Metal 4)
// ============================================================================

void cpu_ref_q8_gemm(const std::vector<int8_t>& wq, const std::vector<uint16_t>& wd,
                     const std::vector<uint16_t>& xh, int n_out, int n_in, int ncols,
                     std::vector<float>& y_out) {
    const int nb = n_in >> 5;
    y_out.assign(size_t(ncols) * size_t(n_out), 0.0f);
    for (int col = 0; col < ncols; ++col) {
        const uint16_t* xrow = xh.data() + size_t(col) * size_t(n_in);
        for (int r = 0; r < n_out; ++r) {
            const int8_t* qrow = wq.data() + size_t(r) * size_t(n_in);
            const uint16_t* drow = wd.data() + size_t(r) * size_t(nb);
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double d = double(ggml_fp16_to_fp32(drow[b]));
                double blk_dot = 0.0;
                const int k0 = b * 32;
                for (int k = 0; k < 32; ++k) {
                    blk_dot += double(qrow[k0 + k]) * double(ggml_fp16_to_fp32(xrow[k0 + k]));
                }
                acc += blk_dot * d;
            }
            y_out[size_t(col) * size_t(n_out) + size_t(r)] = float(acc);
        }
    }
}

int test_m32_nosk_gemm_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);

    if (!md::df2_a10_v2_compile_all_pipelines()) {
        std::printf("FAIL test_m32_nosk_gemm_parity: df2_a10_v2_compile_all_pipelines() failed\n");
        return 1;
    }

    struct ShapeCase {
        const char* tag;
        int n_in;
        std::vector<int> n_outs;
    };
    const std::vector<ShapeCase> shapes = {
        // n_mats = 1: total_rows = 2048, 2051 (unaligned!), 4096, 5120 (> sk scratch cap)
        {"m1_2048_k256",  256,  {2048}},
        {"m1_2051_k256",  256,  {2051}},
        {"m1_2048_k512",  512,  {2048}},
        {"m1_2051_k512",  512,  {2051}},
        {"m1_4096_k2048", 2048, {4096}},
        {"m1_5120_k2048", 2048, {5120}},
        {"m1_2048_k6144", 6144, {2048}},
        // n_mats = 2: total_rows = 2560, 2051 (unaligned!)
        {"m2_2560_k512",  512,  {1024, 1536}},
        {"m2_2051_k2048", 2048, {1027, 1024}},
        {"m2_2560_k6144", 6144, {1280, 1280}},
        // n_mats = 3: total_rows = 2048, 2560, 4096, 2051 (unaligned!)
        {"m3_2048_k256",  256,  {512, 1024, 512}},
        {"m3_2560_k512",  512,  {1024, 1024, 512}},
        {"m3_4096_k2048", 2048, {1024, 2048, 1024}},
        {"m3_2051_k2048", 2048, {515, 1024, 512}},
        {"m3_2560_k6144", 6144, {1024, 1024, 512}},
    };

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.001f, 0.006f);
    constexpr int kGuardFloats = 16;
    constexpr float kGuardVal = 12345.625f;

    float worst_abs = 0.0f;
    int total_checks = 0;

    // Verify zero Split-K scratch allocation on sk=1 path before any sk=2 dispatch
    const size_t scratch_before_sk1 = md::df2_a10_scratch_allocated_bytes();
    bool any_sk2_ran = false;

    for (const auto& sh : shapes) {
        const int n_mats = int(sh.n_outs.size());
        const int n_in = sh.n_in;
        const int nb = n_in >> 5;
        int n_outs[3]{};
        uint32_t total_tiles_16 = 0u;
        std::vector<std::vector<int8_t>> h_wq(static_cast<size_t>(n_mats));
        std::vector<std::vector<uint16_t>> h_wd(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_p[3]{};
        const void* wd_p[3]{};
        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = sh.n_outs[size_t(j)];
            total_tiles_16 += uint32_t((n_outs[j] + 15) / 16);
            h_wq[size_t(j)].resize(size_t(n_outs[j]) * size_t(n_in));
            h_wd[size_t(j)].resize(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : h_wq[size_t(j)]) c = int8_t(cdist(rng));
            for (auto& d : h_wd[size_t(j)]) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(h_wq[size_t(j)].size()));
            d_wq.back()->put(h_wq[size_t(j)].data(), h_wq[size_t(j)].size());
            d_wd.push_back(std::make_unique<Buffer>(h_wd[size_t(j)].size() * sizeof(uint16_t)));
            d_wd.back()->put(h_wd[size_t(j)].data(), h_wd[size_t(j)].size() * sizeof(uint16_t));
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
        }
        const bool sk2_eligible = ((n_in % 512) == 0) && (total_tiles_16 <= 256u);

        for (int ncols : {17, 24, 31, 32}) {
            auto h_x = rand_f32(size_t(ncols) * size_t(n_in), rng, -0.5f, 0.5f);
            auto h_xh = f32_to_f16_vec(h_x);
            Buffer d_xh(h_xh.size() * sizeof(uint16_t));
            d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));

            std::vector<std::unique_ptr<Buffer>> d_ygot, d_yref;
            float* ygot_p[3]{};
            float* yref_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                std::vector<float> init(n_el + kGuardFloats, NAN);
                for (int g_i = 0; g_i < kGuardFloats; ++g_i) init[n_el + size_t(g_i)] = kGuardVal;
                d_ygot.push_back(std::make_unique<Buffer>(init.size() * sizeof(float)));
                d_ygot.back()->put(init.data(), init.size() * sizeof(float));
                ygot_p[j] = d_ygot.back()->as<float>();
                if (sk2_eligible) {
                    d_yref.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
                    ck(g::memset_device(d_yref.back()->ptr, 0xFF, n_el * sizeof(float)));
                    yref_p[j] = d_yref.back()->as<float>();
                }
            }

            // Auto-select via df2_a10_v2_gemm_q8 with m32_nosk=1 (all shapes have total_rows>=2048 -> sk=1)
            p::metal_df2_batch_m32_nosk_set_override(1);
            if (!md::df2_a10_v2_gemm_q8(wq_p, wd_p, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, 1, s)) {
                std::printf("FAIL m32_nosk %s(M=%d): auto-select sk=1 dispatch returned false\n", sh.tag, ncols);
                ++bad;
                continue;
            }
            if (!any_sk2_ran && md::df2_a10_scratch_allocated_bytes() != scratch_before_sk1) {
                std::printf("FAIL m32_nosk %s(M=%d): sk=1 allocated Split-K scratch (%zu -> %zu bytes)\n",
                            sh.tag, ncols, scratch_before_sk1, md::df2_a10_scratch_allocated_bytes());
                ++bad;
            }

            if (sk2_eligible) {
                any_sk2_ran = true;
                if (!md::df2_a10_v2_gemm_q8_explicit(wq_p, wd_p, d_xh.ptr, yref_p, n_outs, n_mats, n_in, ncols,
                                                     /*kind=*/1, /*tn=*/16, /*k_sg=*/8, /*sk=*/2, s)) {
                    std::printf("FAIL m32_nosk %s(M=%d): sk=2 reference dispatch returned false\n", sh.tag, ncols);
                    ++bad;
                    continue;
                }
            }
            ck(g::stream_synchronize(s));

            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                auto got_full = d_ygot[size_t(j)]->read<float>(n_el + kGuardFloats);
                int oob = 0;
                for (int g_i = 0; g_i < kGuardFloats; ++g_i) {
                    if (got_full[n_el + size_t(g_i)] != kGuardVal) ++oob;
                }
                if (oob > 0) {
                    std::printf("FAIL m32_nosk %s(M=%d,mat=%d): %d OOB guard writes\n", sh.tag, ncols, j, oob);
                    bad += oob;
                }

                std::vector<float> ref;
                if (sk2_eligible) {
                    ref = d_yref[size_t(j)]->read<float>(n_el);
                } else {
                    cpu_ref_q8_gemm(h_wq[size_t(j)], h_wd[size_t(j)], h_xh, n_outs[j], n_in, ncols, ref);
                }

                float max_abs = 0.0f;
                int nonfin = 0;
                for (size_t i = 0; i < n_el; ++i) {
                    if (!std::isfinite(got_full[i])) {
                        ++nonfin;
                        continue;
                    }
                    max_abs = std::max(max_abs, std::fabs(got_full[i] - ref[i]));
                }
                worst_abs = std::max(worst_abs, max_abs);
                ++total_checks;
                if (nonfin > 0 || max_abs > 5e-3f) {
                    std::printf("FAIL m32_nosk %s(M=%d,mat=%d,ref=%s): nonfin=%d max_abs=%.4e (tol=5e-3)\n",
                                sh.tag, ncols, j, sk2_eligible ? "sk2" : "cpu64", nonfin, max_abs);
                    ++bad;
                }
            }
            if (sk2_eligible && !md::df2_a10_tile_arrive_all_zero()) {
                std::printf("FAIL m32_nosk %s(M=%d): sk=2 tile_arrive non-zero\n", sh.tag, ncols);
                ++bad;
            }
        }
    }

    std::printf("test_m32_nosk_gemm_parity (%d checks): %s (worst_abs=%.4e)\n",
                total_checks, bad ? "FAIL" : "OK", worst_abs);
    return bad;
}

// ============================================================================
// Test 4: Metal ICB Graph Capture + 3x Mutated Replay (Apple10 Metal 4)
//   A) metal_df2_batch_attn_mpp_try with n_reqs == 8 (29 resources under ICB)
//   B) df2_a10_v2_gemm_q8 M = 24, m32_nosk = 1 (sk = 1 zero-atomic path)
// ============================================================================

int test_icb_graph_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;

    // Subtest A: metal_df2_batch_attn_mpp_try n_reqs == 8 capture + 3x mutated replay
    {
        const int n_reqs = 8, ring_slots = 256, window = 64, n_heads = 16, n_kv = 2, B = 8, is_causal = 1;
        const int gqa = n_heads / n_kv;
        const int q_tiles = gqa / 4;
        const int n_tiles = n_kv * q_tiles;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t part_n = size_t(n_reqs) * part_per_req;
        const size_t q_n = size_t(n_reqs * B) * size_t(n_heads * kHd);
        const size_t kvb_n = size_t(n_reqs * B) * size_t(n_kv * kHd);

        std::unique_ptr<Buffer> d_kring[64], d_vring[64], d_tag[64];
        const void* krings[64]{};
        const void* vrings[64]{};
        const int64_t* tags[64]{};
        for (int r = 0; r < n_reqs; ++r) {
            auto kh = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            auto vh = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.5f, 0.5f));
            d_kring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tag[r] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_kring[r]->put(kh.data(), ring_elems * sizeof(uint16_t));
            d_vring[r]->put(vh.data(), ring_elems * sizeof(uint16_t));
            krings[r] = d_kring[r]->ptr;
            vrings[r] = d_vring[r]->ptr;
            tags[r] = static_cast<const int64_t*>(d_tag[r]->ptr);
        }

        Buffer d_q(q_n * sizeof(float));
        Buffer d_kblk(kvb_n * sizeof(float));
        Buffer d_vblk(kvb_n * sizeof(float));
        Buffer d_meta(size_t(n_reqs) * 4u * sizeof(int32_t));
        Buffer d_part_icb(part_n * sizeof(float));
        Buffer d_part_ref(part_n * sizeof(float));
        Buffer d_ao_ref(q_n * sizeof(float));

        p::Df2BatchAttnMppArgs a{};
        a.q = d_q.ptr;
        a.kblk = d_kblk.ptr;
        a.vblk = d_vblk.ptr;
        a.meta = d_meta.ptr;
        a.part = d_part_icb.ptr;
        for (int r = 0; r < n_reqs; ++r) {
            a.kring[r] = krings[r];
            a.vring[r] = vrings[r];
            a.tag[r] = tags[r];
        }
        a.ring_slots = ring_slots;
        a.window = window;
        a.n_heads = n_heads;
        a.n_kv = n_kv;
        a.q_tiles = q_tiles;
        a.n_blk = B;
        a.is_causal = is_causal;
        a.n_spec = 0;
        a.n_reqs = n_reqs;
        a.meta_stride = 4;
        a.s_off = 1;
        a.ep_off = 2;

        const void* ptrs[32]{};
        g::metal::Access modes[32]{};
        size_t sizes[32]{};
        size_t nres = 0;
        auto add_res = [&](const void* ptr, g::metal::Access m, size_t sz) {
            ptrs[nres] = ptr;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.q, g::metal::Access::R, q_n * sizeof(float));
        add_res(a.kblk, g::metal::Access::R, kvb_n * sizeof(float));
        add_res(a.vblk, g::metal::Access::R, kvb_n * sizeof(float));
        add_res(a.meta, g::metal::Access::R, size_t(n_reqs) * 4u * sizeof(int32_t));
        add_res(a.part, g::metal::Access::W, part_n * sizeof(float));
        for (int r = 0; r < n_reqs; ++r) {
            add_res(a.kring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
            add_res(a.vring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
            add_res(a.tag[r], g::metal::Access::R, size_t(ring_slots) * sizeof(int64_t));
        }

        p::metal_df2_batch_a10_mpp_set_override(1);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::metal_df2_batch_attn_mpp_try(a, s, {ptrs, nres, true, nullptr, modes, sizes});
        ck(g::end_capture(s, &graph));
        if (!cap_ok) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL icb_attn_n8: capture launch returned false\n");
            return 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        const int s_replays[3][8] = {
            {0, 17, 32, 64, 137, 255, 270, 310},
            {64, 0, 128, 19, 255, 33, 180, 7},
            {137, 255, 0, 72, 16, 129, 64, 290},
        };
        float worst_m = 0.0f, worst_o = 0.0f;
        for (int it = 0; it < 3; ++it) {
            auto h_q = rand_f32(q_n, rng, -0.6f, 0.6f);
            auto h_kb = rand_f32(kvb_n, rng, -0.5f, 0.5f);
            auto h_vb = rand_f32(kvb_n, rng, -0.5f, 0.5f);
            d_q.put(h_q.data(), q_n * sizeof(float));
            d_kblk.put(h_kb.data(), kvb_n * sizeof(float));
            d_vblk.put(h_vb.data(), kvb_n * sizeof(float));

            std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
            for (int r = 0; r < n_reqs; ++r) {
                const int sv = s_replays[it][r];
                const int ep = 10 + it * 8 + r;
                h_meta[size_t(r * 4 + 1)] = sv;
                h_meta[size_t(r * 4 + 2)] = ep;
                std::vector<int64_t> htag(size_t(ring_slots), -1);
                for (int pos = std::max(0, sv - ring_slots); pos < sv; ++pos) {
                    htag[size_t(pos % ring_slots)] = (int64_t(ep) << 32) | int64_t(pos);
                }
                d_tag[r]->put(htag.data(), size_t(ring_slots) * sizeof(int64_t));
            }
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
            ck(g::memset_device(d_part_icb.ptr, 0xFF, part_n * sizeof(float)));
            ck(g::memset_device(d_part_ref.ptr, 0xFF, part_n * sizeof(float)));

            ck(g::graph_launch(exec, s));
            p::metal_df2_batch_a10_mpp_set_override(0);
            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags,
                    d_part_ref.as(), d_ao_ref.as(), nullptr, nullptr, nullptr,
                    n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                std::printf("FAIL icb_attn_n8 replay %d: ref returned false\n", it);
                ++bad;
                break;
            }
            ck(g::stream_synchronize(s));

            const PartCheckStats ps = compare_raw_part(d_part_icb.read<float>(part_n),
                                                       d_part_ref.read<float>(part_n),
                                                       s_replays[it], n_reqs, n_tiles, window, B, 1e-2f, true);
            worst_m = std::max(worst_m, ps.max_m_err);
            worst_o = std::max(worst_o, ps.max_o_err);
            if (ps.bad > 0) {
                std::printf("FAIL icb_attn_n8 replay %d: bad=%d nonfin=%d masked=%d max_m=%.3e max_o=%.3e\n",
                            it, ps.bad, ps.nonfin, ps.masked_mismatch, ps.max_m_err, ps.max_o_err);
                bad += ps.bad;
            }
        }
        ck(g::graph_exec_destroy(exec));
        std::printf("icb_attn_n8 (3x mutated replay): %s (worst_m=%.3e worst_o=%.3e)\n",
                    bad ? "FAIL" : "OK", worst_m, worst_o);
    }

    // Subtest B: df2_a10_v2_gemm_q8 M=24, m32_nosk=1 (sk=1) capture + 3x mutated replay
    {
        const int n_in = 2048, nb = n_in >> 5, ncols = 24, n_mats = 3;
        const int n_outs[3] = {1024, 1024, 512};
        constexpr int kGuardFloats = 16;
        constexpr float kGuardVal = 9876.25f;

        std::uniform_int_distribution<int> cdist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.001f, 0.006f);
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd, d_ygot, d_yref;
        const void* wq_p[3]{};
        const void* wd_p[3]{};
        float* ygot_p[3]{};
        float* yref_p[3]{};
        for (int j = 0; j < n_mats; ++j) {
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * sizeof(uint16_t)));
            d_wd.back()->put(hd.data(), hd.size() * sizeof(uint16_t));
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;

            const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
            d_ygot.push_back(std::make_unique<Buffer>((n_el + kGuardFloats) * sizeof(float)));
            d_yref.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
            ygot_p[j] = d_ygot.back()->as<float>();
            yref_p[j] = d_yref.back()->as<float>();
        }
        Buffer d_xh(size_t(ncols) * size_t(n_in) * sizeof(uint16_t));

        md::df2_a10_set_override(1);
        md::df2_q8_v2_set_override(1);
        p::metal_df2_batch_m32_nosk_set_override(1);

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = md::df2_a10_v2_gemm_q8(wq_p, wd_p, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, 1, s);
        ck(g::end_capture(s, &graph));
        if (!cap_ok) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL icb_m32_nosk: capture launch returned false\n");
            return bad + 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        int gemm_bad = 0;
        float worst_abs = 0.0f;
        for (int it = 0; it < 3; ++it) {
            auto h_xh = f32_to_f16_vec(rand_f32(size_t(ncols) * size_t(n_in), rng, -0.5f, 0.5f));
            d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                std::vector<float> init(n_el + kGuardFloats, NAN);
                for (int g_i = 0; g_i < kGuardFloats; ++g_i) init[n_el + size_t(g_i)] = kGuardVal;
                d_ygot[size_t(j)]->put(init.data(), init.size() * sizeof(float));
                ck(g::memset_device(d_yref[size_t(j)]->ptr, 0xFF, n_el * sizeof(float)));
            }

            ck(g::graph_launch(exec, s));
            if (!md::df2_a10_v2_gemm_q8_explicit(wq_p, wd_p, d_xh.ptr, yref_p, n_outs, n_mats, n_in, ncols,
                                                 /*kind=*/1, /*tn=*/16, /*k_sg=*/8, /*sk=*/2, s)) {
                std::printf("FAIL icb_m32_nosk replay %d: sk=2 ref returned false\n", it);
                ++gemm_bad;
                break;
            }
            ck(g::stream_synchronize(s));

            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                auto got = d_ygot[size_t(j)]->read<float>(n_el + kGuardFloats);
                auto ref = d_yref[size_t(j)]->read<float>(n_el);
                for (int g_i = 0; g_i < kGuardFloats; ++g_i) {
                    if (got[n_el + size_t(g_i)] != kGuardVal) ++gemm_bad;
                }
                for (size_t i = 0; i < n_el; ++i) {
                    if (!std::isfinite(got[i])) { ++gemm_bad; continue; }
                    const float e = std::fabs(got[i] - ref[i]);
                    worst_abs = std::max(worst_abs, e);
                    if (e > 5e-3f) ++gemm_bad;
                }
            }
            if (!md::df2_a10_tile_arrive_all_zero()) ++gemm_bad;
        }
        ck(g::graph_exec_destroy(exec));
        bad += gemm_bad;
        std::printf("icb_m32_nosk (M=24, 3x mutated replay): %s (worst_abs=%.4e)\n",
                    gemm_bad ? "FAIL" : "OK", worst_abs);
    }

    // Subtest A2: metal_df2_batch_attn_mpp_try n_reqs == 64 (197 resources under ICB) capture + 3x mutated replay
    {
        const int n_reqs = 64, ring_slots = 256, window = 64, n_heads = 16, n_kv = 2, B = 8, is_causal = 1;
        const int gqa = n_heads / n_kv;
        const int q_tiles = gqa / 4;
        const int n_tiles = n_kv * q_tiles;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t part_n = size_t(n_reqs) * part_per_req;
        const size_t q_n = size_t(n_reqs * B) * size_t(n_heads * kHd);
        const size_t kvb_n = size_t(n_reqs * B) * size_t(n_kv * kHd);

        std::unique_ptr<Buffer> d_kring[64], d_vring[64], d_tag[64];
        const void* krings[64]{};
        const void* vrings[64]{};
        const int64_t* tags[64]{};
        for (int r = 0; r < n_reqs; ++r) {
            auto kh = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            auto vh = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            d_kring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vring[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tag[r] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_kring[r]->put(kh.data(), ring_elems * sizeof(uint16_t));
            d_vring[r]->put(vh.data(), ring_elems * sizeof(uint16_t));
            krings[r] = d_kring[r]->ptr;
            vrings[r] = d_vring[r]->ptr;
            tags[r] = static_cast<const int64_t*>(d_tag[r]->ptr);
        }

        Buffer d_q(q_n * sizeof(float));
        Buffer d_kblk(kvb_n * sizeof(float));
        Buffer d_vblk(kvb_n * sizeof(float));
        Buffer d_meta(size_t(n_reqs) * 4u * sizeof(int32_t));
        Buffer d_part_icb(part_n * sizeof(float));
        Buffer d_part_ref(part_n * sizeof(float));
        Buffer d_ao_ref(q_n * sizeof(float));

        p::Df2BatchAttnMppArgs a{};
        a.q = d_q.ptr;
        a.kblk = d_kblk.ptr;
        a.vblk = d_vblk.ptr;
        a.meta = d_meta.ptr;
        a.part = d_part_icb.ptr;
        for (int r = 0; r < n_reqs; ++r) {
            a.kring[r] = krings[r];
            a.vring[r] = vrings[r];
            a.tag[r] = tags[r];
        }
        a.ring_slots = ring_slots;
        a.window = window;
        a.n_heads = n_heads;
        a.n_kv = n_kv;
        a.q_tiles = q_tiles;
        a.n_blk = B;
        a.is_causal = is_causal;
        a.n_spec = 0;
        a.n_reqs = n_reqs;
        a.meta_stride = 4;
        a.s_off = 1;
        a.ep_off = 2;

        const void* ptrs[208]{};
        g::metal::Access modes[208]{};
        size_t sizes[208]{};
        size_t nres = 0;
        auto add_res = [&](const void* ptr, g::metal::Access m, size_t sz) {
            ptrs[nres] = ptr;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.q, g::metal::Access::R, q_n * sizeof(float));
        add_res(a.kblk, g::metal::Access::R, kvb_n * sizeof(float));
        add_res(a.vblk, g::metal::Access::R, kvb_n * sizeof(float));
        add_res(a.meta, g::metal::Access::R, size_t(n_reqs) * 4u * sizeof(int32_t));
        add_res(a.part, g::metal::Access::W, part_n * sizeof(float));
        for (int r = 0; r < n_reqs; ++r) {
            add_res(a.kring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
            add_res(a.vring[r], g::metal::Access::R, ring_elems * sizeof(uint16_t));
            add_res(a.tag[r], g::metal::Access::R, size_t(ring_slots) * sizeof(int64_t));
        }

        p::metal_df2_batch_a10_mpp_set_override(1);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::metal_df2_batch_attn_mpp_try(a, s, {ptrs, nres, true, nullptr, modes, sizes});
        ck(g::end_capture(s, &graph));
        if (!cap_ok) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL icb_attn_n64: capture launch returned false\n");
            return bad + 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        int attn64_bad = 0;
        float worst_m = 0.0f, worst_o = 0.0f;
        const int s_pat[8] = {0, 17, 32, 64, 137, 255, 270, 310};
        for (int it = 0; it < 3; ++it) {
            auto h_q = rand_f32(q_n, rng, -0.5f, 0.5f);
            auto h_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
            auto h_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
            d_q.put(h_q.data(), q_n * sizeof(float));
            d_kblk.put(h_kb.data(), kvb_n * sizeof(float));
            d_vblk.put(h_vb.data(), kvb_n * sizeof(float));

            std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
            std::vector<int> s_vec(static_cast<size_t>(n_reqs), 0);
            for (int r = 0; r < n_reqs; ++r) {
                const int sv = s_pat[(r + it * 3) % 8];
                const int ep = 200 + it * 64 + r;
                s_vec[size_t(r)] = sv;
                h_meta[size_t(r * 4 + 1)] = sv;
                h_meta[size_t(r * 4 + 2)] = ep;
                std::vector<int64_t> htag(size_t(ring_slots), -1);
                for (int pos = std::max(0, sv - ring_slots); pos < sv; ++pos) {
                    htag[size_t(pos % ring_slots)] = (int64_t(ep) << 32) | int64_t(pos);
                }
                d_tag[r]->put(htag.data(), size_t(ring_slots) * sizeof(int64_t));
            }
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
            ck(g::memset_device(d_part_icb.ptr, 0xFF, part_n * sizeof(float)));
            ck(g::memset_device(d_part_ref.ptr, 0xFF, part_n * sizeof(float)));

            ck(g::graph_launch(exec, s));
            p::metal_df2_batch_a10_mpp_set_override(0);
            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kblk.as(), d_vblk.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tags,
                    d_part_ref.as(), d_ao_ref.as(), nullptr, nullptr, nullptr,
                    n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                std::printf("FAIL icb_attn_n64 replay %d: ref returned false\n", it);
                ++attn64_bad;
                break;
            }
            ck(g::stream_synchronize(s));

            const PartCheckStats ps = compare_raw_part(d_part_icb.read<float>(part_n),
                                                       d_part_ref.read<float>(part_n),
                                                       s_vec.data(), n_reqs, n_tiles, window, B, 1e-2f, true);
            worst_m = std::max(worst_m, ps.max_m_err);
            worst_o = std::max(worst_o, ps.max_o_err);
            if (ps.bad > 0) {
                std::printf("FAIL icb_attn_n64 replay %d: bad=%d nonfin=%d masked=%d max_m=%.3e max_o=%.3e\n",
                            it, ps.bad, ps.nonfin, ps.masked_mismatch, ps.max_m_err, ps.max_o_err);
                attn64_bad += ps.bad;
            }
        }
        ck(g::graph_exec_destroy(exec));
        bad += attn64_bad;
        std::printf("icb_attn_n64 (197 res, 3x mutated replay): %s (worst_m=%.3e worst_o=%.3e)\n",
                    attn64_bad ? "FAIL" : "OK", worst_m, worst_o);
    }

    // Subtest C: Large-M INT8 GEMM ICB capture + 3x mutated replay (>= 96 GiB)
    if (md::hw_topo().host_ram_bytes >= (uint64_t(96) << 30)) {
        const int ncols = 512, n_in = 2048, nb = n_in >> 5, n_mats = 3;
        const int n_outs[3] = {2048, 256, 256};
        constexpr int kGuardFloats = 16;
        constexpr float kGuardVal = 7654.5f;
        std::uniform_int_distribution<int> cdist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.001f, 0.005f);

        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd, d_wi8, d_ws;
        std::vector<std::unique_ptr<Buffer>> d_ygot, d_yref;
        const void *wq_p[3]{}, *wd_p[3]{}, *wi8_p[3]{}, *ws_p[3]{};
        float *ygot_p[3]{}, *yref_p[3]{};

        for (int j = 0; j < n_mats; ++j) {
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * sizeof(uint16_t)));
            d_wd.back()->put(hd.data(), hd.size() * sizeof(uint16_t));
            d_wi8.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * size_t(n_in)));
            d_ws.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * sizeof(float)));
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
            wi8_p[j] = d_wi8.back()->ptr;
            ws_p[j] = d_ws.back()->ptr;

            const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
            d_ygot.push_back(std::make_unique<Buffer>((n_el + kGuardFloats) * sizeof(float)));
            d_yref.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
            ygot_p[j] = d_ygot.back()->as<float>();
            yref_p[j] = d_yref.back()->as<float>();
        }
        Buffer d_xh(size_t(ncols) * size_t(n_in) * sizeof(uint16_t));
        Buffer d_xi8(size_t(ncols) * size_t(n_in));
        Buffer d_xs(size_t(ncols) * sizeof(float));

        // Pre-convert weights BEFORE capture (identical to ensure_df2_large_m_cache!)
        // Pin SK OFF so Subtest C preserves non-SK (df2_large_m_gemm_i8_128_64_4) ICB coverage on Ultra 0ENV.
        struct ScopedSkOff {
            ScopedSkOff() { p::metal_df2_large_m_sk_set_override(0); }
            ~ScopedSkOff() { p::metal_df2_large_m_sk_set_override(-1); }
        } sk_off_guard;
        p::metal_df2_large_m_set_override(1);
        for (int j = 0; j < n_mats; ++j) {
            if (!p::metal_df2_q8_to_i8_row(wq_p[j], wd_p[j], d_wi8[size_t(j)]->ptr, d_ws[size_t(j)]->as<float>(),
                                           n_outs[j], n_in, s)) {
                std::printf("FAIL icb_large_m_i8: q8_to_i8_row failed\n");
                return bad + 1;
            }
        }
        ck(g::stream_synchronize(s));

        p::metal_df2_large_m_tile_set_override(0);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                                         ygot_p, n_outs, n_mats, n_in, ncols, s);
        ck(g::end_capture(s, &graph));
        if (!cap_ok) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL icb_large_m_i8: capture launch returned false\n");
            ++bad;
        } else {
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            int lm_bad = 0;
            float worst_abs = 0.0f;
            for (int it = 0; it < 3; ++it) {
                auto h_xh = f32_to_f16_vec(rand_f32(size_t(ncols) * size_t(n_in), rng, -0.5f, 0.5f));
                d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    std::vector<float> init(n_el + kGuardFloats, NAN);
                    for (int gi = 0; gi < kGuardFloats; ++gi) init[n_el + size_t(gi)] = kGuardVal;
                    d_ygot[size_t(j)]->put(init.data(), init.size() * sizeof(float));
                    ck(g::memset_device(d_yref[size_t(j)]->ptr, 0xFF, n_el * sizeof(float)));
                }
                ck(g::graph_launch(exec, s));
                const bool ref_ok = p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                                                 yref_p, n_outs, n_mats, n_in, ncols, s);
                if (!ref_ok) { ++lm_bad; break; }
                ck(g::stream_synchronize(s));

                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    auto got = d_ygot[size_t(j)]->read<float>(n_el + kGuardFloats);
                    auto ref = d_yref[size_t(j)]->read<float>(n_el);
                    for (int gi = 0; gi < kGuardFloats; ++gi) {
                        if (got[n_el + size_t(gi)] != kGuardVal) ++lm_bad;
                    }
                    for (size_t i = 0; i < n_el; ++i) {
                        if (!std::isfinite(got[i])) { ++lm_bad; continue; }
                        const float e = std::fabs(got[i] - ref[i]);
                        worst_abs = std::max(worst_abs, e);
                        if (e > 1e-4f) ++lm_bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(exec));
            bad += lm_bad;
            std::printf("icb_large_m_i8 (M=512, 3x mutated replay): %s (worst_abs=%.4e)\n",
                        lm_bad ? "FAIL" : "OK", worst_abs);
        }
    }

    // Subtest D: Large-M Split-K (ksg4_32_32 + ksg2_64_32) real ICB segment (4 dispatches >= 4 -> build_icb_segment)
    //            + 3x mutated replay (>= 96 GiB)
    if (md::hw_topo().host_ram_bytes >= (uint64_t(96) << 30)) {
        const int n_in = 2048, nb = n_in >> 5;
        const int m1 = 128, m2 = 256;
        const int no1[1] = {2048};            // M=128, N=2048 -> ksg4_32_32
        const int no2[3] = {2048, 256, 256};  // M=256, total_no=2560 (2048<N<6144) -> ksg2_64_32
        constexpr int kGuardFloats = 16;
        constexpr float kGuardVal = 9182.25f;
        std::uniform_int_distribution<int> cdist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.001f, 0.005f);

        auto make_w = [&](int no, std::unique_ptr<Buffer>& d_wi8, std::unique_ptr<Buffer>& d_ws) -> bool {
            std::vector<int8_t> hq(size_t(no) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(no) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            Buffer d_wq(hq.size()), d_wd(hd.size() * sizeof(uint16_t));
            d_wq.put(hq.data(), hq.size());
            d_wd.put(hd.data(), hd.size() * sizeof(uint16_t));
            d_wi8 = std::make_unique<Buffer>(size_t(no) * size_t(n_in));
            d_ws = std::make_unique<Buffer>(size_t(no) * sizeof(float));
            const bool ok = p::metal_df2_q8_to_i8_row(d_wq.ptr, d_wd.ptr, d_wi8->ptr, d_ws->as<float>(), no, n_in, s);
            ck(g::stream_synchronize(s));
            return ok;
        };

        p::metal_df2_large_m_set_override(1);
        p::metal_df2_large_m_sk_set_override(1);
        p::metal_df2_large_m_tile_set_override(0);

        std::unique_ptr<Buffer> d_w1_i8, d_w1_s;
        std::unique_ptr<Buffer> d_w2_i8[3], d_w2_s[3];
        bool w_ok = make_w(no1[0], d_w1_i8, d_w1_s);
        for (int j = 0; j < 3 && w_ok; ++j) w_ok = make_w(no2[j], d_w2_i8[j], d_w2_s[j]);
        if (!w_ok) {
            std::printf("FAIL icb_large_m_sk: q8_to_i8_row failed\n");
            ++bad;
        } else {
            const void* w1_i8p[1] = {d_w1_i8->ptr};
            const void* w1_sp[1] = {d_w1_s->ptr};
            const void* w2_i8p[3] = {d_w2_i8[0]->ptr, d_w2_i8[1]->ptr, d_w2_i8[2]->ptr};
            const void* w2_sp[3] = {d_w2_s[0]->ptr, d_w2_s[1]->ptr, d_w2_s[2]->ptr};

            Buffer d_xh1(size_t(m1) * size_t(n_in) * sizeof(uint16_t));
            Buffer d_xh2(size_t(m2) * size_t(n_in) * sizeof(uint16_t));
            // Shared scratch across both calls (4 dispatches: half_to_i8 -> ksg4 -> half_to_i8 -> ksg2).
            Buffer d_xi8(size_t(m2) * size_t(n_in));
            Buffer d_xs(size_t(m2) * sizeof(float));

            const size_t y1_el = size_t(m1) * size_t(no1[0]);
            Buffer d_y1_got((y1_el + kGuardFloats) * sizeof(float));
            Buffer d_y1_ref(y1_el * sizeof(float));
            float* y1_gotp[1] = {d_y1_got.as<float>()};
            float* y1_refp[1] = {d_y1_ref.as<float>()};

            std::unique_ptr<Buffer> d_y2_got[3], d_y2_ref[3];
            float *y2_gotp[3]{}, *y2_refp[3]{};
            for (int j = 0; j < 3; ++j) {
                const size_t el = size_t(m2) * size_t(no2[j]);
                d_y2_got[j] = std::make_unique<Buffer>((el + kGuardFloats) * sizeof(float));
                d_y2_ref[j] = std::make_unique<Buffer>(el * sizeof(float));
                y2_gotp[j] = d_y2_got[j]->as<float>();
                y2_refp[j] = d_y2_ref[j]->as<float>();
            }

            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            const bool c1_ok = p::metal_df2_large_m_gemm_i8(
                w1_i8p, w1_sp, d_xh1.ptr, d_xi8.ptr, d_xs.as<float>(), y1_gotp, no1, 1, n_in, m1, s);
            const bool c2_ok = p::metal_df2_large_m_gemm_i8(
                w2_i8p, w2_sp, d_xh2.ptr, d_xi8.ptr, d_xs.as<float>(), y2_gotp, no2, 3, n_in, m2, s);
            ck(g::end_capture(s, &graph));
            if (!c1_ok || !c2_ok) {
                if (graph) ck(g::graph_destroy(graph));
                std::printf("FAIL icb_large_m_sk: capture launch returned false (%d, %d)\n", int(c1_ok), int(c2_ok));
                ++bad;
            } else {
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));

                int sk_icb_bad = 0;
                float worst_abs = 0.0f;
                for (int it = 0; it < 3; ++it) {
                    auto h_xh1 = f32_to_f16_vec(rand_f32(size_t(m1) * size_t(n_in), rng, -0.5f, 0.5f));
                    auto h_xh2 = f32_to_f16_vec(rand_f32(size_t(m2) * size_t(n_in), rng, -0.5f, 0.5f));
                    d_xh1.put(h_xh1.data(), h_xh1.size() * sizeof(uint16_t));
                    d_xh2.put(h_xh2.data(), h_xh2.size() * sizeof(uint16_t));

                    {
                        std::vector<float> init(y1_el + kGuardFloats, NAN);
                        for (int gi = 0; gi < kGuardFloats; ++gi) init[y1_el + size_t(gi)] = kGuardVal;
                        d_y1_got.put(init.data(), init.size() * sizeof(float));
                        ck(g::memset_device(d_y1_ref.ptr, 0xFF, y1_el * sizeof(float)));
                    }
                    for (int j = 0; j < 3; ++j) {
                        const size_t el = size_t(m2) * size_t(no2[j]);
                        std::vector<float> init(el + kGuardFloats, NAN);
                        for (int gi = 0; gi < kGuardFloats; ++gi) init[el + size_t(gi)] = kGuardVal;
                        d_y2_got[j]->put(init.data(), init.size() * sizeof(float));
                        ck(g::memset_device(d_y2_ref[j]->ptr, 0xFF, el * sizeof(float)));
                    }

                    ck(g::graph_launch(exec, s));
                    const bool r1_ok = p::metal_df2_large_m_gemm_i8(
                        w1_i8p, w1_sp, d_xh1.ptr, d_xi8.ptr, d_xs.as<float>(), y1_refp, no1, 1, n_in, m1, s);
                    const bool r2_ok = p::metal_df2_large_m_gemm_i8(
                        w2_i8p, w2_sp, d_xh2.ptr, d_xi8.ptr, d_xs.as<float>(), y2_refp, no2, 3, n_in, m2, s);
                    if (!r1_ok || !r2_ok) { ++sk_icb_bad; break; }
                    ck(g::stream_synchronize(s));

                    auto chk_buf = [&](Buffer& bgot, Buffer& bref, size_t el) {
                        auto got = bgot.read<float>(el + kGuardFloats);
                        auto ref = bref.read<float>(el);
                        for (int gi = 0; gi < kGuardFloats; ++gi) {
                            if (got[el + size_t(gi)] != kGuardVal) ++sk_icb_bad;
                        }
                        for (size_t i = 0; i < el; ++i) {
                            if (!std::isfinite(got[i])) { ++sk_icb_bad; continue; }
                            const float e = std::fabs(got[i] - ref[i]);
                            worst_abs = std::max(worst_abs, e);
                            if (e > 1e-4f) ++sk_icb_bad;
                        }
                    };
                    chk_buf(d_y1_got, d_y1_ref, y1_el);
                    for (int j = 0; j < 3; ++j) {
                        chk_buf(*d_y2_got[j], *d_y2_ref[j], size_t(m2) * size_t(no2[j]));
                    }
                }
                ck(g::graph_exec_destroy(exec));
                bad += sk_icb_bad;
                std::printf("icb_large_m_sk (ksg4+ksg2 4-disp ICB, 3x mutated replay): %s (worst_abs=%.4e)\n",
                            sk_icb_bad ? "FAIL" : "OK", worst_abs);
            }
        }
    }

    return bad;
}

// ============================================================================
// Test 4B: Large-M DF2 INT8 MPP GEMM Parity (>= 96 GiB)
// ============================================================================

void cpu_ref_q8_to_i8_gemm(const std::vector<int8_t>& wq, const std::vector<uint16_t>& wd,
                           const std::vector<uint16_t>& xh, int n_out, int n_in, int ncols,
                           std::vector<float>& y_out) {
    const int nb = n_in >> 5;
    std::vector<int8_t> wi8(size_t(n_out) * size_t(n_in), 0);
    std::vector<float> ws(size_t(n_out), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        float amax = 0.0f;
        for (int k = 0; k < n_in; ++k) {
            const float v = float(wq[size_t(r) * size_t(n_in) + size_t(k)]) *
                            ggml_fp16_to_fp32(wd[size_t(r) * size_t(nb) + size_t(k >> 5)]);
            amax = std::max(amax, std::fabs(v));
        }
        ws[size_t(r)] = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < n_in; ++k) {
            const float v = float(wq[size_t(r) * size_t(n_in) + size_t(k)]) *
                            ggml_fp16_to_fp32(wd[size_t(r) * size_t(nb) + size_t(k >> 5)]);
            wi8[size_t(r) * size_t(n_in) + size_t(k)] =
                int8_t(std::clamp(std::nearbyint(v * inv), -127.0f, 127.0f));
        }
    }
    std::vector<int8_t> xi8(size_t(ncols) * size_t(n_in), 0);
    std::vector<float> xs(size_t(ncols), 0.0f);
    for (int c = 0; c < ncols; ++c) {
        float amax = 0.0f;
        for (int k = 0; k < n_in; ++k) {
            amax = std::max(amax, std::fabs(ggml_fp16_to_fp32(xh[size_t(c) * size_t(n_in) + size_t(k)])));
        }
        xs[size_t(c)] = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < n_in; ++k) {
            const float v = ggml_fp16_to_fp32(xh[size_t(c) * size_t(n_in) + size_t(k)]);
            xi8[size_t(c) * size_t(n_in) + size_t(k)] =
                int8_t(std::clamp(std::nearbyint(v * inv), -127.0f, 127.0f));
        }
    }
    y_out.assign(size_t(ncols) * size_t(n_out), 0.0f);
    for (int c = 0; c < ncols; ++c) {
        const int8_t* xr = xi8.data() + size_t(c) * size_t(n_in);
        const float sa = xs[size_t(c)];
        for (int r = 0; r < n_out; ++r) {
            const int8_t* wr = wi8.data() + size_t(r) * size_t(n_in);
            int32_t acc = 0;
            for (int k = 0; k < n_in; ++k) acc += int32_t(xr[k]) * int32_t(wr[k]);
            y_out[size_t(c) * size_t(n_out) + size_t(r)] = float(acc) * (sa * ws[size_t(r)]);
        }
    }
}

int test_large_m_gemm_parity(g::Stream s, std::mt19937& rng) {
    if (md::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("[SKIP] test_large_m_gemm_parity requires >= 96 GiB host RAM\n");
        return 0;
    }
    int bad = 0;
    ResetOverrides guard;
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);

    struct Shape {
        const char* tag;
        int n_in;
        std::vector<int> n_outs;
    };
    const std::vector<Shape> shapes = {
        {"conv_512_k2048",    2048,  {512}},
        {"qkv_m3_k2048",      2048,  {2048, 256, 256}},
        {"o_2048_k2048",      2048,  {2048}},
        {"gu_m2_k2048",       2048,  {6144, 6144}},
        {"down_2048_k6144",   6144,  {2048}},
        {"fc_2048_k10240",   10240,  {2048}},
        {"unaligned_m3_k512",  512,  {515, 257, 131}},
    };

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.001f, 0.005f);
    constexpr int kGuardFloats = 16;
    constexpr float kGuardVal = 54321.125f;

    float worst_i8_vs_exact = 0.0f;
    double min_i8_cos = 1.0;
    int total_checks = 0;

    for (const auto& sh : shapes) {
        const int n_mats = int(sh.n_outs.size());
        const int n_in = sh.n_in;
        const int nb = n_in >> 5;
        int n_outs[3]{};
        std::vector<std::vector<int8_t>> h_wq(static_cast<size_t>(n_mats));
        std::vector<std::vector<uint16_t>> h_wd(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd, d_wi8, d_ws;
        const void *wq_p[3]{}, *wd_p[3]{}, *wi8_p[3]{}, *ws_p[3]{};

        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = sh.n_outs[size_t(j)];
            h_wq[size_t(j)].resize(size_t(n_outs[j]) * size_t(n_in));
            h_wd[size_t(j)].resize(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : h_wq[size_t(j)]) c = int8_t(cdist(rng));
            for (auto& d : h_wd[size_t(j)]) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(h_wq[size_t(j)].size()));
            d_wq.back()->put(h_wq[size_t(j)].data(), h_wq[size_t(j)].size());
            d_wd.push_back(std::make_unique<Buffer>(h_wd[size_t(j)].size() * sizeof(uint16_t)));
            d_wd.back()->put(h_wd[size_t(j)].data(), h_wd[size_t(j)].size() * sizeof(uint16_t));
            d_wi8.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * size_t(n_in)));
            d_ws.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * sizeof(float)));
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
            wi8_p[j] = d_wi8.back()->ptr;
            ws_p[j] = d_ws.back()->ptr;
        }

        // Pre-convert Q8_0 weights to per-row INT8 + FP32 scale
        p::metal_df2_large_m_set_override(1);
        for (int j = 0; j < n_mats; ++j) {
            if (!p::metal_df2_q8_to_i8_row(wq_p[j], wd_p[j], d_wi8[size_t(j)]->ptr, d_ws[size_t(j)]->as<float>(),
                                           n_outs[j], n_in, s)) {
                std::printf("FAIL large_m %s: q8_to_i8_row returned false\n", sh.tag);
                return bad + 1;
            }
        }
        ck(g::stream_synchronize(s));

        const std::vector<int> m_list = (n_in <= 2048 && sh.n_outs[0] <= 2048)
                                            ? std::vector<int>{64, 65, 128, 193, 512}
                                            : std::vector<int>{64, 128, 512};
        for (int ncols : m_list) {
            auto h_xh = f32_to_f16_vec(rand_f32(size_t(ncols) * size_t(n_in), rng, -0.5f, 0.5f));
            Buffer d_xh(h_xh.size() * sizeof(uint16_t));
            d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
            Buffer d_xi8(size_t(ncols) * size_t(n_in));
            Buffer d_xs(size_t(ncols) * sizeof(float));

            // Reference output: for unaligned/small shapes use CPU FP64; for large shapes use chunked df2_a10_q8_v2
            // (and verify exact CPU FP64 on unaligned_m3_k512 and conv_512_k2048!).
            const bool use_cpu_ref = (sh.n_in == 512) || (sh.n_outs[0] == 512 && ncols == 65);
            std::vector<std::vector<float>> ref_f32(static_cast<size_t>(n_mats));
            std::vector<std::vector<float>> ref_i8_cpu(static_cast<size_t>(n_mats));
            if (use_cpu_ref) {
                for (int j = 0; j < n_mats; ++j) {
                    cpu_ref_q8_gemm(h_wq[size_t(j)], h_wd[size_t(j)], h_xh, n_outs[j], n_in, ncols, ref_f32[size_t(j)]);
                    cpu_ref_q8_to_i8_gemm(h_wq[size_t(j)], h_wd[size_t(j)], h_xh, n_outs[j], n_in, ncols, ref_i8_cpu[size_t(j)]);
                }
            } else {
                std::vector<std::unique_ptr<Buffer>> d_yref;
                float* yref_p[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    d_yref.push_back(std::make_unique<Buffer>(size_t(ncols) * size_t(n_outs[j]) * sizeof(float)));
                    yref_p[j] = d_yref.back()->as<float>();
                }
                for (int c0 = 0; c0 < ncols;) {
                    const int rem = ncols - c0;
                    const int nc = (rem <= 32) ? rem : ((rem < 36) ? (rem / 2) : 32);
                    float* sub_y[3]{};
                    for (int j = 0; j < n_mats; ++j) sub_y[j] = yref_p[j] + size_t(c0) * size_t(n_outs[j]);
                    const uint16_t* sub_x = static_cast<const uint16_t*>(d_xh.ptr) + size_t(c0) * size_t(n_in);
                    if (nc > 16 && md::df2_a10_v2_gemm_q8(wq_p, wd_p, sub_x, sub_y, n_outs, n_mats, n_in, nc, 1, s)) {
                        c0 += nc;
                    } else {
                        int sub_c = 0;
                        while (sub_c < nc) {
                            const int srem = nc - sub_c;
                            const int snc = (srem <= 16) ? srem : ((srem < 20) ? (srem / 2) : 16);
                            float* sy[3]{};
                            for (int j = 0; j < n_mats; ++j) sy[j] = sub_y[j] + size_t(sub_c) * size_t(n_outs[j]);
                            const uint16_t* sx = sub_x + size_t(sub_c) * size_t(n_in);
                            if (!md::df2_a10_gemm_q8(wq_p, wd_p, sx, sy, n_outs, n_mats, n_in, snc, s)) {
                                std::printf("FAIL large_m ref %s M=%d (c0=%d snc=%d)\n", sh.tag, ncols, c0 + sub_c, snc);
                                return bad + 1;
                            }
                            sub_c += snc;
                        }
                        c0 += nc;
                    }
                }
                ck(g::stream_synchronize(s));
                for (int j = 0; j < n_mats; ++j) {
                    ref_f32[size_t(j)] = d_yref[size_t(j)]->read<float>(size_t(ncols) * size_t(n_outs[j]));
                }
            }

            std::vector<std::unique_ptr<Buffer>> d_ygot;
            float* ygot_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                d_ygot.push_back(std::make_unique<Buffer>((size_t(ncols) * size_t(n_outs[j]) + kGuardFloats) * sizeof(float)));
                ygot_p[j] = d_ygot.back()->as<float>();
            }

            const std::vector<int> tiles = (ncols == 128 || ncols == 512)
                                               ? std::vector<int>{0, 1, 2, 3}
                                               : std::vector<int>{0};
            // Pin SK OFF so tile_ov==0 preserves non-SK (e.g. df2_large_m_gemm_i8_128_64_4) coverage on Ultra 0ENV.
            struct ScopedSkOff {
                ScopedSkOff() { p::metal_df2_large_m_sk_set_override(0); }
                ~ScopedSkOff() { p::metal_df2_large_m_sk_set_override(-1); }
            } sk_off_guard;
            p::metal_df2_large_m_set_override(1);
            for (int tid_ov : tiles) {
                p::metal_df2_large_m_tile_set_override(tid_ov);
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    std::vector<float> init(n_el + kGuardFloats, NAN);
                    for (int gi = 0; gi < kGuardFloats; ++gi) init[n_el + size_t(gi)] = kGuardVal;
                    d_ygot[size_t(j)]->put(init.data(), init.size() * sizeof(float));
                }
                const bool ok = p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                                             ygot_p, n_outs, n_mats, n_in, ncols, s);
                if (!ok) {
                    std::printf("FAIL large_m %s(M=%d,tile=%d): dispatch false\n", sh.tag, ncols, tid_ov);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    auto got = d_ygot[size_t(j)]->read<float>(n_el + kGuardFloats);
                    int oob = 0;
                    for (int gi = 0; gi < kGuardFloats; ++gi) {
                        if (got[n_el + size_t(gi)] != kGuardVal) ++oob;
                    }
                    if (oob > 0) {
                        std::printf("FAIL large_m %s(M=%d,tile=%d,mat=%d): %d OOB guard writes\n",
                                    sh.tag, ncols, tid_ov, j, oob);
                        bad += oob;
                    }
                    int nonfin = 0;
                    float max_abs = 0.0f;
                    double dot = 0.0, ng = 0.0, nr = 0.0;
                    const auto& ref = use_cpu_ref ? ref_i8_cpu[size_t(j)] : ref_f32[size_t(j)];
                    for (size_t i = 0; i < n_el; ++i) {
                        if (!std::isfinite(got[i])) { ++nonfin; continue; }
                        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                        dot += double(got[i]) * double(ref_f32[size_t(j)][i]);
                        ng += double(got[i]) * double(got[i]);
                        nr += double(ref_f32[size_t(j)][i]) * double(ref_f32[size_t(j)][i]);
                    }
                    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
                    ++total_checks;
                    min_i8_cos = std::min(min_i8_cos, cos_sim);
                    if (use_cpu_ref) {
                        worst_i8_vs_exact = std::max(worst_i8_vs_exact, max_abs);
                        if (nonfin > 0 || max_abs > 5e-3f) {
                            std::printf("FAIL large_m_i8 %s(M=%d,tile=%d,mat=%d): nonfin=%d exact_err=%.4e\n",
                                        sh.tag, ncols, tid_ov, j, nonfin, max_abs);
                            ++bad;
                        }
                    }
                    if (nonfin > 0 || cos_sim < 0.998) {
                        std::printf("FAIL large_m_i8 %s(M=%d,tile=%d,mat=%d): nonfin=%d cos=%.6f\n",
                                    sh.tag, ncols, tid_ov, j, nonfin, cos_sim);
                        ++bad;
                    }
                }
            }
        }
    }
    std::printf("test_large_m_gemm_parity (%d checks): %s (worst_i8_exact=%.4e min_i8_cos=%.6f)\n",
                total_checks, bad ? "FAIL" : "OK", worst_i8_vs_exact, min_i8_cos);
    return bad;
}

// ============================================================================
// Test 4b: STRATA_METAL_DF2_LARGE_M_SK Parity (M={64,65,96,128,256,512} x 5 DF2 shapes + fallbacks + M=32 reject)
// ============================================================================

int test_large_m_sk_parity(g::Stream s, std::mt19937& rng) {
    if (md::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("[SKIP] test_large_m_sk_parity requires >= 96 GiB host RAM\n");
        return 0;
    }
    int bad = 0;
    ResetOverrides guard;

    struct Shape {
        const char* tag;
        int n_in;
        std::vector<int> n_outs;
        bool sk_aligned;
    };
    const std::vector<Shape> shapes = {
        {"conv_512_k2048",     2048,  {512},            true},
        {"qkv_m3_k2048",       2048,  {2048, 256, 256}, true},
        {"o_2048_k2048",       2048,  {2048},           true},
        {"gu_m2_k2048",        2048,  {6144, 6144},     true},
        {"down_2048_k6144",    6144,  {2048},           true},
        {"k_not_mult128",       192,  {128},            false},
        {"n_not_mult32",        256,  {131, 67},        false},
    };

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.001f, 0.005f);
    constexpr int kGuardFloats = 16;
    constexpr float kGuardVal = 54321.125f;

    float worst_abs = 0.0f;
    double min_cos = 1.0;
    int total_checks = 0;

    for (const auto& sh : shapes) {
        const int n_mats = int(sh.n_outs.size());
        const int n_in = sh.n_in;
        const int nb = n_in >> 5;
        int n_outs[3]{};
        std::vector<std::vector<int8_t>> h_wq(static_cast<size_t>(n_mats));
        std::vector<std::vector<uint16_t>> h_wd(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd, d_wi8, d_ws;
        const void *wi8_p[3]{}, *ws_p[3]{};

        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = sh.n_outs[size_t(j)];
            h_wq[size_t(j)].resize(size_t(n_outs[j]) * size_t(n_in));
            h_wd[size_t(j)].resize(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : h_wq[size_t(j)]) c = int8_t(cdist(rng));
            for (auto& d : h_wd[size_t(j)]) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(h_wq[size_t(j)].size()));
            d_wq.back()->put(h_wq[size_t(j)].data(), h_wq[size_t(j)].size());
            d_wd.push_back(std::make_unique<Buffer>(h_wd[size_t(j)].size() * sizeof(uint16_t)));
            d_wd.back()->put(h_wd[size_t(j)].data(), h_wd[size_t(j)].size() * sizeof(uint16_t));
            d_wi8.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * size_t(n_in)));
            d_ws.push_back(std::make_unique<Buffer>(size_t(n_outs[j]) * sizeof(float)));
            wi8_p[j] = d_wi8.back()->ptr;
            ws_p[j] = d_ws.back()->ptr;
        }

        p::metal_df2_large_m_set_override(1);
        for (int j = 0; j < n_mats; ++j) {
            if (!p::metal_df2_q8_to_i8_row(d_wq[size_t(j)]->ptr, d_wd[size_t(j)]->ptr,
                                           d_wi8[size_t(j)]->ptr, d_ws[size_t(j)]->as<float>(),
                                           n_outs[j], n_in, s)) {
                std::printf("FAIL large_m_sk %s: q8_to_i8_row false\n", sh.tag);
                return bad + 1;
            }
        }
        ck(g::stream_synchronize(s));

        // Explicit M=32 rejection check under SK=1 (must fall back to native FP16 df2_a10).
        if (std::strcmp(sh.tag, "conv_512_k2048") == 0) {
            Buffer d_xh32(size_t(32) * size_t(n_in) * sizeof(uint16_t));
            Buffer d_xi8_32(size_t(32) * size_t(n_in));
            Buffer d_xs_32(size_t(32) * sizeof(float));
            Buffer d_y32(size_t(32) * size_t(n_outs[0]) * sizeof(float));
            float* y32_p[1] = {d_y32.as<float>()};
            p::metal_df2_large_m_sk_set_override(1);
            p::metal_df2_large_m_tile_set_override(0);
            if (p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh32.ptr, d_xi8_32.ptr, d_xs_32.as<float>(),
                                             y32_p, n_outs, 1, n_in, 32, s)) {
                std::printf("FAIL large_m_sk M=32 must return false even with SK=1\n");
                ++bad;
            }
            ++total_checks;
        }

        const std::vector<int> m_list = sh.sk_aligned
            ? std::vector<int>{64, 65, 96, 128, 256, 512}
            : std::vector<int>{64, 65};

        for (int ncols : m_list) {
            auto h_xh = f32_to_f16_vec(rand_f32(size_t(ncols) * size_t(n_in), rng, -0.5f, 0.5f));
            Buffer d_xh(h_xh.size() * sizeof(uint16_t));
            d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
            Buffer d_xi8(size_t(ncols) * size_t(n_in));
            Buffer d_xs(size_t(ncols) * sizeof(float));

            // Exact reference from baseline SK=0 (tile=1 -> df2_large_m_gemm_i8_64_32_4) on ncols rows.
            std::vector<std::unique_ptr<Buffer>> d_yref, d_ygot;
            float *yref_p[3]{}, *ygot_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                d_yref.push_back(std::make_unique<Buffer>(size_t(ncols) * size_t(n_outs[j]) * sizeof(float)));
                yref_p[j] = d_yref.back()->as<float>();
                d_ygot.push_back(std::make_unique<Buffer>((size_t(ncols) * size_t(n_outs[j]) + kGuardFloats) * sizeof(float)));
                ygot_p[j] = d_ygot.back()->as<float>();
            }
            p::metal_df2_large_m_sk_set_override(0);
            p::metal_df2_large_m_tile_set_override(1);
            if (!p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                              yref_p, n_outs, n_mats, n_in, ncols, s)) {
                std::printf("FAIL large_m_sk ref %s(M=%d)\n", sh.tag, ncols);
                return bad + 1;
            }
            ck(g::stream_synchronize(s));
            std::vector<std::vector<float>> ref_vec(static_cast<size_t>(n_mats));
            for (int j = 0; j < n_mats; ++j) {
                ref_vec[size_t(j)] = d_yref[size_t(j)]->read<float>(size_t(ncols) * size_t(n_outs[j]));
            }

            // Cross-check CPU exact INT8 reference on conv M=65 (non-aligned tail).
            if (std::strcmp(sh.tag, "conv_512_k2048") == 0 && ncols == 65) {
                std::vector<float> cpu_ref;
                cpu_ref_q8_to_i8_gemm(h_wq[0], h_wd[0], h_xh, n_outs[0], n_in, ncols, cpu_ref);
                float cpu_err = 0.0f;
                for (size_t i = 0; i < cpu_ref.size(); ++i) {
                    cpu_err = std::max(cpu_err, std::fabs(ref_vec[0][i] - cpu_ref[i]));
                }
                if (cpu_err > 1e-3f) {
                    std::printf("FAIL large_m_sk cpu_check conv M=65: max_abs=%.4e\n", cpu_err);
                    ++bad;
                }
            }

            // Test SK=1 auto routing (tile=0), plus direct ksg4_32_32 (tile=4) and ksg2_64_32 (tile=5) on aligned shapes.
            const std::vector<int> tiles = sh.sk_aligned ? std::vector<int>{0, 4, 5} : std::vector<int>{0};
            p::metal_df2_large_m_sk_set_override(1);
            for (int tid_ov : tiles) {
                p::metal_df2_large_m_tile_set_override(tid_ov);
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    std::vector<float> init(n_el + kGuardFloats, NAN);
                    for (int gi = 0; gi < kGuardFloats; ++gi) init[n_el + size_t(gi)] = kGuardVal;
                    d_ygot[size_t(j)]->put(init.data(), init.size() * sizeof(float));
                }
                if (!p::metal_df2_large_m_gemm_i8(wi8_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                                  ygot_p, n_outs, n_mats, n_in, ncols, s)) {
                    std::printf("FAIL large_m_sk %s(M=%d,tile=%d): dispatch false\n", sh.tag, ncols, tid_ov);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    auto got = d_ygot[size_t(j)]->read<float>(n_el + kGuardFloats);
                    int oob = 0;
                    for (int gi = 0; gi < kGuardFloats; ++gi) {
                        if (got[n_el + size_t(gi)] != kGuardVal) ++oob;
                    }
                    int nonfin = 0;
                    float max_abs = 0.0f;
                    double dot = 0.0, ng = 0.0, nr = 0.0;
                    const auto& ref = ref_vec[size_t(j)];
                    for (size_t i = 0; i < n_el; ++i) {
                        if (!std::isfinite(got[i])) { ++nonfin; continue; }
                        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                        dot += double(got[i]) * double(ref[i]);
                        ng += double(got[i]) * double(got[i]);
                        nr += double(ref[i]) * double(ref[i]);
                    }
                    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
                    ++total_checks;
                    worst_abs = std::max(worst_abs, max_abs);
                    min_cos = std::min(min_cos, cos_sim);
                    if (oob > 0 || nonfin > 0 || cos_sim < 0.999999 || max_abs > 1e-3f) {
                        std::printf("FAIL large_m_sk %s(M=%d,tile=%d,mat=%d): oob=%d nonfin=%d cos=%.7f max_abs=%.4e\n",
                                    sh.tag, ncols, tid_ov, j, oob, nonfin, cos_sim, max_abs);
                        ++bad;
                    }
                }
            }
        }
    }

    std::printf("test_large_m_sk_parity (%d checks): %s (min_cos=%.7f worst_abs=%.4e)\n",
                total_checks, bad ? "FAIL" : "OK", min_cos, worst_abs);
    return bad;
}

// ============================================================================
// Test 4c: STRATA_METAL_DF2_TOPK_VEC4 BIT-EXACT Parity (All Metal GPUs)
// ============================================================================

int test_topk_vec4_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    constexpr int kTopBlocks = 64;
    constexpr int kTopK = 16;

    struct TopkCase {
        const char* tag;
        int D;
        int V;
        int stride;       // 0 = packed (V), >0 = explicit padded stride
        bool use_idx_map;
    };
    const std::vector<TopkCase> cases = {
        {"d1_v248320_packed",         1, 248320,      0, false},
        {"d48_v248320_packed",       48, 248320,      0, false},
        {"d48_v248320_padded",       48, 248320, 248384, false},
        {"d1_v106003_packed_map",     1, 106003,      0, true},
        {"d48_v106003_packed_map",   48, 106003,      0, true},
        {"d48_v106003_oddpad_map",   48, 106003, 106016, true},
        {"d48_v106003_unalign_pad",  48, 106003, 106005, true},
        {"d1_v262200_stream_fb",      1, 262200,      0, false},
    };

    std::normal_distribution<float> nd(0.0f, 3.0f);
    int total_checks = 0;

    for (const auto& tc : cases) {
        const int eff_stride = (tc.stride > 0) ? tc.stride : tc.V;
        std::vector<float> h_logits(size_t(tc.D) * size_t(eff_stride), 0.0f);
        for (int r = 0; r < tc.D; ++r) {
            float* row = h_logits.data() + size_t(r) * size_t(eff_stride);
            for (int i = 0; i < tc.V; ++i) row[i] = nd(rng);
            // Poison padding columns past V with huge +1e9 values to catch any OOB read past V.
            for (int i = tc.V; i < eff_stride; ++i) row[i] = 1e9f;

            if (tc.D > 1 && r == tc.D - 1) {
                // Edge case: all -INFINITY / NaN row
                for (int i = 0; i < tc.V; ++i) {
                    row[i] = (i & 1) ? -std::numeric_limits<float>::infinity()
                                     : std::numeric_limits<float>::quiet_NaN();
                }
            } else {
                // Adversarial ties across 4-float & block boundaries + NaN + -INFINITY + signed zero
                const int tie_pos[20] = {
                    0, 1, 2, 3, 17, 1023, 1024, 1025, 3879, 3880,
                    tc.V / 4, tc.V / 2, (tc.V * 3) / 4, tc.V - 7, tc.V - 6,
                    tc.V - 5, tc.V - 4, tc.V - 3, tc.V - 2, tc.V - 1
                };
                const float hi = (r % 3 == 0) ? 1000.0f : ((r % 3 == 1) ? 25.5f : -0.0f);
                for (int t = 0; t < 20; ++t) {
                    const int idx = tie_pos[t];
                    if (idx >= 0 && idx < tc.V) {
                        row[idx] = (t < 12) ? hi : (hi - 0.5f);
                    }
                }
                if (tc.V > 505) {
                    row[500] = -std::numeric_limits<float>::infinity();
                    row[501] = std::numeric_limits<float>::quiet_NaN();
                    row[502] = +0.0f;
                    row[503] = -0.0f;
                }
            }
        }

        std::vector<int32_t> h_map;
        std::unique_ptr<Buffer> d_map;
        const int32_t* d_map_ptr = nullptr;
        if (tc.use_idx_map) {
            h_map.resize(size_t(tc.V));
            for (int i = 0; i < tc.V; ++i) h_map[size_t(i)] = 500000 - i;
            d_map = std::make_unique<Buffer>(h_map.size() * sizeof(int32_t));
            d_map->put(h_map.data(), h_map.size() * sizeof(int32_t));
            d_map_ptr = static_cast<const int32_t*>(d_map->ptr);
        }

        Buffer d_logits(h_logits);
        const size_t scratch_u32 = size_t(tc.D) * size_t(kTopBlocks) * size_t(kTopK) * 2u;
        const size_t out_b = size_t(tc.D) * size_t(kTopK) * sizeof(float);
        Buffer d_scratch(scratch_u32 * sizeof(uint32_t));
        Buffer d_val_ref(out_b);
        Buffer d_tok_ref(out_b);
        Buffer d_val_v4(out_b);
        Buffer d_tok_v4(out_b);
        ck(g::memset_device(d_val_v4.ptr, 0xFF, out_b));
        ck(g::memset_device(d_tok_v4.ptr, 0xFF, out_b));

        md::df2_test_topk_raw(d_logits.as(), tc.V, tc.stride, tc.D, d_map_ptr,
                              d_scratch.ptr, d_val_ref.as(), d_tok_ref.as<int32_t>(), false, s);
        md::df2_test_topk_raw(d_logits.as(), tc.V, tc.stride, tc.D, d_map_ptr,
                              d_scratch.ptr, d_val_v4.as(), d_tok_v4.as<int32_t>(), true, s);
        ck(g::stream_synchronize(s));

        auto rv = d_val_ref.read<float>(size_t(tc.D) * size_t(kTopK));
        auto rt = d_tok_ref.read<int32_t>(size_t(tc.D) * size_t(kTopK));
        auto gv = d_val_v4.read<float>(size_t(tc.D) * size_t(kTopK));
        auto gt = d_tok_v4.read<int32_t>(size_t(tc.D) * size_t(kTopK));

        int mm = 0;
        for (size_t i = 0; i < rv.size(); ++i) {
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, &gv[i], 4);
            std::memcpy(&b1, &rv[i], 4);
            if (b0 != b1 || gt[i] != rt[i]) {
                if (mm < 4) {
                    std::printf("FAIL topk_vec4 %s idx=%zu: got=(%.6g [0x%08x], %d) ref=(%.6g [0x%08x], %d)\n",
                                tc.tag, i, gv[i], b0, gt[i], rv[i], b1, rt[i]);
                }
                ++mm;
            }
        }
        // Cross-check row 0 against CPU std::partial_sort oracle.
        {
            std::vector<std::pair<float, int32_t>> cpu_v;
            cpu_v.reserve(size_t(tc.V));
            for (int i = 0; i < tc.V; ++i) {
                const float v = h_logits[size_t(i)];
                if (v > -std::numeric_limits<float>::infinity()) cpu_v.emplace_back(v, i);
            }
            const int take = std::min<int>(kTopK, int(cpu_v.size()));
            std::partial_sort(cpu_v.begin(), cpu_v.begin() + take, cpu_v.end(),
                              [](const auto& a, const auto& b) {
                                  return a.first > b.first || (a.first == b.first && a.second < b.second);
                              });
            for (int k = 0; k < kTopK; ++k) {
                const float ev = (k < take) ? cpu_v[size_t(k)].first : -std::numeric_limits<float>::infinity();
                const int32_t et = (k < take)
                                       ? (tc.use_idx_map ? h_map[size_t(cpu_v[size_t(k)].second)] : cpu_v[size_t(k)].second)
                                       : 0;
                uint32_t b0 = 0, b1 = 0;
                std::memcpy(&b0, &gv[size_t(k)], 4);
                std::memcpy(&b1, &ev, 4);
                if (b0 != b1 || gt[size_t(k)] != et) {
                    std::printf("FAIL topk_vec4 %s cpu_oracle k=%d: got=(%.6g, %d) exp=(%.6g, %d)\n",
                                tc.tag, k, gv[size_t(k)], gt[size_t(k)], ev, et);
                    ++mm;
                }
            }
        }
        ++total_checks;
        bad += mm;
    }

    // Targeted streaming-fallback tie-displacement regression cases (V = 262200, stride = 0 -> cs > 4096):
    // 1) Same-thread tie order preservation: logits[10..23]=10, logits[0..2]=5, logits[1024]=8, rest=-1.
    //    Rank 16 (index 15) MUST be (5.0f, 0), NOT (5.0f, 1), matching both baseline df2_topk_part and CPU oracle.
    {
        constexpr int V = 262200;
        std::vector<float> h_logits(size_t(V), -1.0f);
        for (int i = 10; i <= 23; ++i) h_logits[size_t(i)] = 10.0f;
        for (int i = 0; i <= 2; ++i) h_logits[size_t(i)] = 5.0f;
        h_logits[1024] = 8.0f;

        Buffer d_logits(h_logits);
        const size_t scratch_u32 = size_t(kTopBlocks) * size_t(kTopK) * 2u;
        const size_t out_b = size_t(kTopK) * sizeof(float);
        Buffer d_scratch(scratch_u32 * sizeof(uint32_t));
        Buffer d_val_ref(out_b), d_tok_ref(out_b), d_val_v4(out_b), d_tok_v4(out_b);
        ck(g::memset_device(d_val_v4.ptr, 0xFF, out_b));
        ck(g::memset_device(d_tok_v4.ptr, 0xFF, out_b));

        md::df2_test_topk_raw(d_logits.as(), V, 0, 1, nullptr,
                              d_scratch.ptr, d_val_ref.as(), d_tok_ref.as<int32_t>(), false, s);
        md::df2_test_topk_raw(d_logits.as(), V, 0, 1, nullptr,
                              d_scratch.ptr, d_val_v4.as(), d_tok_v4.as<int32_t>(), true, s);
        ck(g::stream_synchronize(s));

        auto rv = d_val_ref.read<float>(kTopK), gv = d_val_v4.read<float>(kTopK);
        auto rt = d_tok_ref.read<int32_t>(kTopK), gt = d_tok_v4.read<int32_t>(kTopK);
        int mm = 0;
        for (int k = 0; k < kTopK; ++k) {
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, &gv[size_t(k)], 4);
            std::memcpy(&b1, &rv[size_t(k)], 4);
            const float ev = (k < 14) ? 10.0f : ((k == 14) ? 8.0f : 5.0f);
            const int32_t et = (k < 14) ? (10 + k) : ((k == 14) ? 1024 : 0);
            uint32_t be = 0;
            std::memcpy(&be, &ev, 4);
            if (b0 != b1 || gt[size_t(k)] != rt[size_t(k)] || b0 != be || gt[size_t(k)] != et) {
                std::printf("FAIL topk_vec4 streaming_tie_order k=%d: got=(%.6g,%d) ref=(%.6g,%d) exp=(%.6g,%d)\n",
                            k, gv[size_t(k)], gt[size_t(k)], rv[size_t(k)], rt[size_t(k)], ev, et);
                ++mm;
            }
        }
        ++total_checks;
        bad += mm;
    }

    // 2) Global #2 token non-eviction guard: tid=0's first 16 elements (0..3, 1024..1027, 2048..2051, 3072..3075)
    //    all equal 5.0f, logits[4096]=8.0f, rest=-1.0f. Token 0 MUST remain at rank #2 (index 1), matching CPU oracle.
    //    (Compared against CPU oracle because legacy df2_topk_part uses `v > lv[j]` without df2_better on ties.)
    {
        constexpr int V = 262200;
        std::vector<float> h_logits(size_t(V), -1.0f);
        const int bases[4] = {0, 1024, 2048, 3072};
        for (int b : bases) {
            for (int off = 0; off < 4; ++off) h_logits[size_t(b + off)] = 5.0f;
        }
        h_logits[4096] = 8.0f;

        Buffer d_logits(h_logits);
        const size_t scratch_u32 = size_t(kTopBlocks) * size_t(kTopK) * 2u;
        const size_t out_b = size_t(kTopK) * sizeof(float);
        Buffer d_scratch(scratch_u32 * sizeof(uint32_t));
        Buffer d_val_v4(out_b), d_tok_v4(out_b);
        ck(g::memset_device(d_val_v4.ptr, 0xFF, out_b));
        ck(g::memset_device(d_tok_v4.ptr, 0xFF, out_b));

        md::df2_test_topk_raw(d_logits.as(), V, 0, 1, nullptr,
                              d_scratch.ptr, d_val_v4.as(), d_tok_v4.as<int32_t>(), true, s);
        ck(g::stream_synchronize(s));

        auto gv = d_val_v4.read<float>(kTopK);
        auto gt = d_tok_v4.read<int32_t>(kTopK);
        const int32_t exp_tok[kTopK] = {
            4096, 0, 1, 2, 3, 1024, 1025, 1026, 1027, 2048, 2049, 2050, 2051, 3072, 3073, 3074
        };
        int mm = 0;
        for (int k = 0; k < kTopK; ++k) {
            const float ev = (k == 0) ? 8.0f : 5.0f;
            uint32_t b0 = 0, be = 0;
            std::memcpy(&b0, &gv[size_t(k)], 4);
            std::memcpy(&be, &ev, 4);
            if (b0 != be || gt[size_t(k)] != exp_tok[k]) {
                std::printf("FAIL topk_vec4 streaming_no_evict_tok0 k=%d: got=(%.6g,%d) exp=(%.6g,%d)\n",
                            k, gv[size_t(k)], gt[size_t(k)], ev, exp_tok[k]);
                ++mm;
            }
        }
        ++total_checks;
        bad += mm;
    }

    // 3) Real Metal ICB segment capture (4 dispatches >= 4 -> build_icb_segment) + 3x mutated replay on ALL Metal GPUs.
    //    Captures 2 df2_test_topk_raw calls (fast unaligned+idx_map path + streaming fallback path = 4 dispatches total).
    {
        constexpr int D1 = 8, V1 = 106003, S1 = 106005;
        constexpr int D2 = 2, V2 = 262200, S2 = 262200;
        std::vector<int32_t> h_map(static_cast<size_t>(V1));
        for (int i = 0; i < V1; ++i) h_map[size_t(i)] = 500000 - i;
        Buffer d_map(h_map.size() * sizeof(int32_t));
        d_map.put(h_map.data(), h_map.size() * sizeof(int32_t));

        Buffer d_log1(size_t(D1) * size_t(S1) * sizeof(float));
        Buffer d_log2(size_t(D2) * size_t(S2) * sizeof(float));
        const size_t max_d = size_t(std::max(D1, D2));
        Buffer d_scratch(max_d * size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t));
        const size_t out1_b = size_t(D1) * size_t(kTopK) * sizeof(float);
        const size_t out2_b = size_t(D2) * size_t(kTopK) * sizeof(float);
        Buffer d_v1_icb(out1_b), d_t1_icb(out1_b), d_v1_ref(out1_b), d_t1_ref(out1_b);
        Buffer d_v2_icb(out2_b), d_t2_icb(out2_b), d_v2_ref(out2_b), d_t2_ref(out2_b);

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        md::df2_test_topk_raw(d_log1.as(), V1, S1, D1, d_map.as<int32_t>(),
                              d_scratch.ptr, d_v1_icb.as(), d_t1_icb.as<int32_t>(), true, s);
        md::df2_test_topk_raw(d_log2.as(), V2, 0, D2, nullptr,
                              d_scratch.ptr, d_v2_icb.as(), d_t2_icb.as<int32_t>(), true, s);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        int icb_mm = 0;
        for (int it = 0; it < 3; ++it) {
            std::vector<float> h1(size_t(D1) * size_t(S1), 0.0f);
            for (int r = 0; r < D1; ++r) {
                float* row = h1.data() + size_t(r) * size_t(S1);
                for (int i = 0; i < V1; ++i) row[i] = nd(rng);
                for (int i = V1; i < S1; ++i) row[i] = 1e9f;
                row[(it * 997 + r * 31) % V1] = 123.5f + float(it);
                row[(it * 997 + r * 31 + 1) % V1] = 123.5f + float(it);
            }
            std::vector<float> h2(size_t(D2) * size_t(S2), 0.0f);
            for (int r = 0; r < D2; ++r) {
                float* row = h2.data() + size_t(r) * size_t(S2);
                for (int i = 0; i < V2; ++i) row[i] = nd(rng);
                row[0] = 50.0f + float(it);
                row[1] = 50.0f + float(it);
                row[4096 + r] = 60.0f + float(it);
            }
            d_log1.put(h1.data(), h1.size() * sizeof(float));
            d_log2.put(h2.data(), h2.size() * sizeof(float));
            ck(g::memset_device(d_v1_icb.ptr, 0xFF, out1_b));
            ck(g::memset_device(d_t1_icb.ptr, 0xFF, out1_b));
            ck(g::memset_device(d_v2_icb.ptr, 0xFF, out2_b));
            ck(g::memset_device(d_t2_icb.ptr, 0xFF, out2_b));

            ck(g::graph_launch(exec, s));
            md::df2_test_topk_raw(d_log1.as(), V1, S1, D1, d_map.as<int32_t>(),
                                  d_scratch.ptr, d_v1_ref.as(), d_t1_ref.as<int32_t>(), true, s);
            md::df2_test_topk_raw(d_log2.as(), V2, 0, D2, nullptr,
                                  d_scratch.ptr, d_v2_ref.as(), d_t2_ref.as<int32_t>(), true, s);
            ck(g::stream_synchronize(s));

            auto chk_pair = [&](Buffer& dvg, Buffer& dtg, Buffer& dvr, Buffer& dtr, int rows, const char* lbl) {
                const size_t n = size_t(rows) * size_t(kTopK);
                auto gv = dvg.read<float>(n), rv = dvr.read<float>(n);
                auto gt = dtg.read<int32_t>(n), rt = dtr.read<int32_t>(n);
                for (size_t i = 0; i < n; ++i) {
                    uint32_t b0 = 0, b1 = 0;
                    std::memcpy(&b0, &gv[i], 4);
                    std::memcpy(&b1, &rv[i], 4);
                    if (b0 != b1 || gt[i] != rt[i]) {
                        if (icb_mm < 4) {
                            std::printf("FAIL icb_topk_vec4 %s it=%d idx=%zu: got=(%.6g,%d) ref=(%.6g,%d)\n",
                                        lbl, it, i, gv[i], gt[i], rv[i], rt[i]);
                        }
                        ++icb_mm;
                    }
                }
            };
            chk_pair(d_v1_icb, d_t1_icb, d_v1_ref, d_t1_ref, D1, "fast_map");
            chk_pair(d_v2_icb, d_t2_icb, d_v2_ref, d_t2_ref, D2, "streaming");
        }
        ck(g::graph_exec_destroy(exec));
        ++total_checks;
        bad += icb_mm;
        std::printf("icb_topk_vec4 (4-disp ICB, 3x mutated replay): %s\n", icb_mm ? "FAIL" : "OK");
    }

    std::printf("test_topk_vec4_parity (%d cases): %s\n", total_checks, bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Test 5: Synthetic DFlash2Drafter sync_runtime_mode() + BatchGraphKey Invalidation
// (Runs on ALL Macs; exercises both MPP attention & M=32 sk=1 GEMM on Apple10)
// ============================================================================

struct TinyBatchDf2Fixture {
    std::filesystem::path dir;
    int N = 512, L = 1, NH = 8, NKV = 2, HD = 128, I = 1024, V = 32, B = 8;
    int win = 2048, ks = 2, grp = 16, rank = 256, mask_id = 31;
    std::vector<float> embed;
    std::vector<float> head;

    explicit TinyBatchDf2Fixture(std::mt19937& rng) {
        dir = std::filesystem::temp_directory_path() / "poly_df2_batch_a10_parity_synth";
        std::filesystem::create_directories(dir);

        struct StTensor { std::string name; std::vector<int64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StTensor> tensors;
        auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            StTensor t{name, shape, std::vector<uint16_t>(static_cast<size_t>(n))};
            std::uniform_real_distribution<float> dist(-scale, scale);
            for (int64_t i = 0; i < n; ++i) t.bf16[static_cast<size_t>(i)] = f32_to_bf16(bias + dist(rng));
            tensors.push_back(std::move(t));
        };

        const int HQ = NH * HD, KV = NKV * HD, TAP_N = 2 * N, DYN_R = 2 * ks * (N / grp);
        add_t("fc.weight", {N, TAP_N}, 0.05f);
        add_t("hidden_norm.weight", {N}, 0.1f, 1.0f);
        add_t("norm.weight", {N}, 0.1f, 1.0f);
        add_t("candidate_selector.hidden_projection.weight", {rank, N}, 0.05f);
        add_t("candidate_selector.predecessor_codebook", {V, rank}, 0.1f);
        add_t("candidate_selector.successor_codebook", {V, rank}, 0.1f);
        for (int l = 0; l < L; ++l) {
            const std::string pr = "layers." + std::to_string(l) + ".";
            add_t(pr + "input_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
            add_t(pr + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
            add_t(pr + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
            add_t(pr + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.05f);
            add_t(pr + "self_attn.q_proj.weight", {HQ, N}, 0.05f);
            add_t(pr + "self_attn.k_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.v_proj.weight", {KV, N}, 0.05f);
            add_t(pr + "self_attn.o_proj.weight", {N, HQ}, 0.05f);
            add_t(pr + "mlp.gate_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.up_proj.weight", {I, N}, 0.05f);
            add_t(pr + "mlp.down_proj.weight", {N, I}, 0.05f);
        }

        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const uint64_t bytes = uint64_t(t.bf16.size()) * 2u;
            if (i) hdr << ",";
            hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
        const uint64_t hlen = uint64_t(hs.size());
        {
            std::ofstream sf(dir / "model.safetensors", std::ios::binary);
            sf.write(reinterpret_cast<const char*>(&hlen), 8);
            sf.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& t : tensors) {
                sf.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
            }
        }
        {
            std::ofstream cf(dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": " << win << ",\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [0, 1],\n"
               << "    \"mask_token_id\": " << mask_id << ",\n"
               << "    \"conv_kernel_size\": " << ks << ",\n"
               << "    \"conv_group_size\": " << grp << ",\n"
               << "    \"selector_rank\": " << rank << ",\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }
        embed = rand_f32(size_t(V) * size_t(N), rng, -0.5f, 0.5f);
        head = rand_f32(size_t(V) * size_t(N), rng, -0.25f, 0.25f);
    }

    ~TinyBatchDf2Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

int test_drafter_graph_invalidation(std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    ScopedEnv env_attn_batch("STRATA_METAL_DF2_ATTN_BATCH", "1");

    TinyBatchDf2Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int n_ctx = 24;
    const int n_new = 2;
    auto h_taps_ctx = rand_f32(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
    auto h_taps_step = rand_f32(size_t(8 * n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
    Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step);
    Buffer d_embed(fx.embed), d_head(fx.head);

    md::df2_kv_fp16_set_override(1);
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    p::metal_df2_batch_a10_mpp_set_override(0);
    p::metal_df2_batch_m32_nosk_set_override(0);
    p::metal_df2_large_m_set_override(0);

    p::DFlash2Drafter d;
    std::string err;
    p::DFlash2Drafter::LoadOptions opt;
    opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
    opt.target_n_layer = 4;
    if (!d.load(fx.dir.string(), 0, err, opt) ||
        !d.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
        !d.bind_head(d_head.ptr, 0u, fx.V, {}, err) ||
        !d.init_slot_rings(8, err)) {
        std::printf("FAIL test_drafter_graph_invalidation setup: %s\n", err.c_str());
        return 1;
    }

    struct ModeStep {
        const char* tag;
        int mpp_ov;
        int nosk_ov;
        int lm_ov;
        int lm_sk_ov;
        int topk_v4_ov;
        int one_pass_ov;
        int cow_ov;
        bool opt_on;
    };
    const ModeStep steps[] = {
        {"base_off",      0, 0, 0, 0, 0, 0, 0, true},
        {"both_on",       1, 1, 0, 0, 0, 0, 0, true},
        {"1pass_cow_on",  1, 1, 0, 0, 0, 1, 1, true},
        {"large_m_on",    1, 1, 1, 0, 0, 1, 1, true},
        {"sk_topk_on",    1, 1, 1, 1, 1, 1, 1, true},
        {"sk_only",       1, 1, 1, 1, 0, 1, 1, true},
        {"topk_only",     1, 1, 0, 0, 1, 1, 1, true},
        {"attn_only",     1, 0, 0, 0, 0, 1, 0, true},
        {"nosk_only",     0, 1, 0, 0, 1, 0, 1, true},
        {"opt_false",     1, 1, 1, 1, 1, 1, 1, false},
        {"opt_restored",  1, 1, 1, 1, 1, 1, 1, true},
        {"return_off",    0, 0, 0, 0, 0, 0, 0, true},
    };

    const auto& topo = md::hw_topo();
    const bool has_lm_hw = topo.is_apple10 &&
                           (md::mm_backend() == md::MmBackend::Metal4Mpp) &&
                           (topo.host_ram_bytes >= (uint64_t(96) << 30));
    const int nd = fx.B - 1;
    std::vector<float> base_solo_p, base_ms_p, base_batch_p;
    float worst_diff = 0.0f;
    uint64_t vram_before_lm = 0;
    int64_t lm_vram_delta = 0;
    int64_t lm_release_delta = 0;

    for (const auto& st : steps) {
        g::metal::set_optimize(st.opt_on);
        p::metal_df2_batch_a10_mpp_set_override(st.mpp_ov);
        p::metal_df2_batch_m32_nosk_set_override(st.nosk_ov);
        p::metal_df2_large_m_set_override(st.lm_ov);
        p::metal_df2_large_m_sk_set_override(st.lm_sk_ov);
        md::df2_topk_vec4_set_override(st.topk_v4_ov);
        p::metal_df2_attn_1pass_set_override(st.one_pass_ov);
        p::metal_df2_ring_cow_set_override(st.cow_ov);

        d.reset();
        if (!d.context(d_taps_ctx.as(), n_ctx, 0, err)) {
            std::printf("FAIL drafter_inval [%s] context: %s\n", st.tag, err.c_str());
            return 1;
        }
        for (int si = 1; si < 8; ++si) {
            if (!d.copy_slot_ring(0, si, err)) {
                std::printf("FAIL drafter_inval [%s] copy_slot_ring(%d): %s\n", st.tag, si, err.c_str());
                return 1;
            }
        }

        // 1) Solo draft (capture + replay via exec[] / RuntimeModeKey)
        std::vector<int32_t> solo_tok(static_cast<size_t>(nd), 0);
        std::vector<float> solo_p(static_cast<size_t>(nd), 0.0f);
        for (int rep = 0; rep < 2; ++rep) {
            if (!d.draft(d_taps_step.as(), n_new, n_ctx, 3, solo_tok.data(), solo_p.data(), err)) {
                std::printf("FAIL drafter_inval [%s] draft(rep=%d): %s\n", st.tag, rep, err.c_str());
                return 1;
            }
        }

        // 2) Multi-slot draft_slots (M = 4*8 = 32 -> ms_blk_exec[] + RuntimeModeKey)
        std::vector<int32_t> ms_tok(static_cast<size_t>(4 * nd), 0);
        std::vector<float> ms_p(static_cast<size_t>(4 * nd), 0.0f);
        p::DFlash2Drafter::SlotDraftItem items[4]{};
        for (int si = 0; si < 4; ++si) {
            items[si].slot = si;
            items[si].taps = d_taps_step.as() + size_t(si * n_new) * size_t(TAP_N);
            items[si].n_new = (si == 0) ? 0 : n_new;
            items[si].pos0 = (si == 0) ? (n_ctx + n_new) : n_ctx;
            items[si].anchor = 4 + si;
            items[si].drafts = ms_tok.data() + si * nd;
            items[si].probs = ms_p.data() + si * nd;
        }
        for (int rep = 0; rep < 2; ++rep) {
            if (!d.draft_slots(items, 4, nd, err)) {
                std::printf("FAIL drafter_inval [%s] draft_slots(rep=%d): %s\n", st.tag, rep, err.c_str());
                return 1;
            }
        }

        // 3) Batched early commit_batch_after (BatchCommitGraphKey invalidation + capture/replay)
        p::DFlash2Drafter::BatchSlotReq commit_reqs[8]{};
        for (int si = 0; si < 8; ++si) {
            commit_reqs[si].slot = si;
            commit_reqs[si].row_off = si * n_new;
            commit_reqs[si].n_new = n_new;
            commit_reqs[si].pos0 = n_ctx;
            commit_reqs[si].anchor = 4 + si;
        }
        for (int rep = 0; rep < 2; ++rep) {
            if (!d.commit_batch_after(nullptr, d_taps_step.as(), commit_reqs, 8, err)) {
                std::printf("FAIL drafter_inval [%s] commit_batch_after(rep=%d): %s\n", st.tag, rep, err.c_str());
                return 1;
            }
        }

        // 4) Batched draft_batch with n_reqs=8 (M = 8*8 = 64 -> triggers Large-M INT8/SK + TopK vec4 + BatchGraphKey)
        std::vector<int32_t> b_tok(static_cast<size_t>(8 * nd), 0);
        std::vector<float> b_p(static_cast<size_t>(8 * nd), 0.0f);
        p::DFlash2Drafter::BatchSlotReq reqs[8]{};
        for (int si = 0; si < 8; ++si) {
            reqs[si].slot = si;
            reqs[si].row_off = si * n_new;
            reqs[si].n_new = 0;
            reqs[si].pos0 = n_ctx + n_new;
            reqs[si].anchor = 4 + si;
        }
        for (int rep = 0; rep < 2; ++rep) {
            if (!d.draft_batch(d_taps_step.as(), reqs, 8, b_tok.data(), b_p.data(), nd, err)) {
                std::printf("FAIL drafter_inval [%s] draft_batch(rep=%d): %s\n", st.tag, rep, err.c_str());
                return 1;
            }
        }

        if (std::strcmp(st.tag, "both_on") == 0) {
            vram_before_lm = d.vram_bytes();
        } else if (std::strcmp(st.tag, "large_m_on") == 0) {
            lm_vram_delta = int64_t(d.vram_bytes()) - int64_t(vram_before_lm);
            if (has_lm_hw && lm_vram_delta <= 0) {
                std::printf("FAIL drafter_inval [large_m_on]: expected Large-M cache alloc on >=96G Apple10, got delta=%lld B\n",
                            static_cast<long long>(lm_vram_delta));
                ++bad;
            } else if (!has_lm_hw && lm_vram_delta != 0) {
                std::printf("FAIL drafter_inval [large_m_on]: fail-closed tier must allocate 0 B, got delta=%lld B\n",
                            static_cast<long long>(lm_vram_delta));
                ++bad;
            }
        } else if (std::strcmp(st.tag, "return_off") == 0) {
            lm_release_delta = int64_t(d.vram_bytes()) - int64_t(vram_before_lm);
            if (lm_release_delta != 0) {
                std::printf("FAIL drafter_inval [return_off]: expected 0 B VRAM leak after toggle OFF, got delta=%lld B\n",
                            static_cast<long long>(lm_release_delta));
                ++bad;
            }
        }

        auto check_vec = [&](const std::vector<float>& got, std::vector<float>& ref, const char* kind) {
            for (float v : got) {
                if (!std::isfinite(v) || v < 0.0f || v > 1.001f) {
                    std::printf("FAIL drafter_inval [%s] %s non-finite/oob prob=%g\n", st.tag, kind, v);
                    ++bad;
                    return;
                }
            }
            if (ref.empty()) {
                ref = got;
                return;
            }
            // Note: opt_false / lm_ov==1 (on >=96G Apple10) uses per-row INT8 vs block-32 Q8_0; allow bounded quant delta
            const bool lm_active = has_lm_hw && st.opt_on && st.lm_ov == 1;
            const float tol = (!st.opt_on || lm_active) ? 8e-2f : 2e-2f;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float e = std::fabs(got[i] - ref[i]);
                if (st.opt_on && !lm_active) worst_diff = std::max(worst_diff, e);
                if (e > tol) {
                    std::printf("FAIL drafter_inval [%s] %s idx=%zu got=%g ref=%g err=%g (tol=%g)\n",
                                st.tag, kind, i, got[i], ref[i], e, tol);
                    ++bad;
                    return;
                }
            }
        };
        check_vec(solo_p, base_solo_p, "solo");
        check_vec(ms_p, base_ms_p, "draft_slots");
        check_vec(b_p, base_batch_p, "draft_batch");
    }

    std::printf("test_drafter_graph_invalidation (12 mode toggles x solo/slots/commit/batch8): %s "
                "(worst_diff=%.3e lm_vram_delta=%lld B release_delta=%lld B)\n",
                bad ? "FAIL" : "OK", worst_diff,
                static_cast<long long>(lm_vram_delta), static_cast<long long>(lm_release_delta));
    return bad;
}

// ============================================================================
// Helper: FP64 CPU reference for one request (with optional n_spec)
// ============================================================================

void cpu_ref_single_req_attn(
    const std::vector<float>& q,
    const std::vector<uint16_t>& kring,
    const std::vector<uint16_t>& vring,
    const std::vector<int64_t>& tag,
    const std::vector<float>& kblk, const std::vector<float>& vblk,
    const std::vector<float>& spec_k, const std::vector<float>& spec_v,
    int req, int s, int ep_val, int ring_slots, int window, int n_heads, int n_kv,
    int n_blk, int is_causal, int n_spec_arg,
    std::vector<float>& ao_req_out) {
    const int gqa = n_heads / n_kv;
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int n_spec = (req == 0) ? n_spec_arg : 0;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int64_t ep = int64_t(ep_val) << 32;
    const double scale = 1.0 / std::sqrt(double(kHd));

    ao_req_out.assign(size_t(n_blk) * size_t(n_heads * kHd), 0.0f);
    for (int kvh = 0; kvh < n_kv; ++kvh) {
        for (int row = 0; row < n_blk; ++row) {
            const int win_min_p = (window > 0) ? (s + row - window) : -1;
            for (int g = 0; g < gqa; ++g) {
                const int qh = kvh * gqa + g;
                const size_t q_off = (size_t(req * n_blk + row) * size_t(n_heads) + size_t(qh)) * size_t(kHd);
                double m = -std::numeric_limits<double>::infinity();
                double l = 0.0;
                double o[kHd]{};

                for (int k = 0; k < nkeys; ++k) {
                    double kv[kHd];
                    double vv[kHd];
                    if (k < nctx) {
                        const int p = lo + k;
                        if (window > 0 && p <= win_min_p) continue;
                        const int slot = p % ring_slots;
                        if (!tag.empty() && tag[size_t(slot)] != (ep | int64_t(p))) continue;
                        const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            kv[d] = double(ggml_fp16_to_fp32(kring[off + size_t(d)]));
                            vv[d] = double(ggml_fp16_to_fp32(vring[off + size_t(d)]));
                        }
                    } else if (k < nprev) {
                        const int p = lo + k;
                        if (window > 0 && p <= win_min_p) continue;
                        const int spec_idx = p - s_real;
                        const size_t off = (size_t(spec_idx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            kv[d] = double(std::clamp(spec_k[off + size_t(d)], -65504.0f, 65504.0f));
                            vv[d] = double(std::clamp(spec_v[off + size_t(d)], -65504.0f, 65504.0f));
                        }
                    } else {
                        if (is_causal && k > nprev + row) continue;
                        const int blk_idx = k - nprev;
                        const size_t off = (size_t(req * n_blk + blk_idx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            kv[d] = double(std::clamp(kblk[off + size_t(d)], -65504.0f, 65504.0f));
                            vv[d] = double(std::clamp(vblk[off + size_t(d)], -65504.0f, 65504.0f));
                        }
                    }
                    double sc = 0.0;
                    for (int d = 0; d < kHd; ++d) {
                        sc += double(std::clamp(float(double(q[q_off + size_t(d)]) * scale), -65504.0f, 65504.0f)) * kv[d];
                    }
                    const double mn = std::max(m, sc);
                    const double corr = (m == -std::numeric_limits<double>::infinity()) ? 0.0 : std::exp(m - mn);
                    const double pr = std::exp(sc - mn);
                    l = l * corr + pr;
                    m = mn;
                    for (int d = 0; d < kHd; ++d) o[d] = o[d] * corr + pr * vv[d];
                }

                const size_t ao_off = (size_t(row) * size_t(n_heads) + size_t(qh)) * size_t(kHd);
                for (int d = 0; d < kHd; ++d) {
                    ao_req_out[ao_off + size_t(d)] = (l > 0.0) ? float(o[d] / l) : 0.0f;
                }
            }
        }
    }
}

// ============================================================================
// Test 6: Adaptive 1-Pass (n_reqs in {32, 64}) & 4-Chunk (n_reqs in {12, 16, 24})
//         DF2 Batch FlashAttention Parity vs 33-Chunk + Merge (and FP64 CPU for n_spec=4)
// ============================================================================

int test_attn_adapt_1pass_and_4chunk_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;

    const int ring_slots = 2064, window = 2048, n_heads = 16, n_kv = 2, B = 8;
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const int HQ = n_heads * kHd;
    const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
    const size_t max_reqs = 64;

    // Allocate 64 independent ring buffers once and reuse across n_reqs configs
    std::vector<std::vector<uint16_t>> h_kr(max_reqs), h_vr(max_reqs);
    std::vector<std::vector<int64_t>> h_tg(max_reqs);
    std::vector<std::unique_ptr<Buffer>> d_kr(max_reqs), d_vr(max_reqs), d_tg(max_reqs);
    std::vector<int> s_all(max_reqs), ep_all(max_reqs);

    for (size_t r = 0; r < max_reqs; ++r) {
        h_kr[r] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.45f, 0.45f));
        h_vr[r] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.45f, 0.45f));
        // Mix ring wrap-around (s = 4096 > window = 2048) + short + boundary lengths
        if (r == 0 || r == 1 || r == 15 || r == 31 || r == 63) {
            s_all[r] = 4096;
        } else if (r % 9 == 2) {
            s_all[r] = 0;
        } else if (r % 9 == 3) {
            s_all[r] = 17;
        } else if (r % 9 == 4) {
            s_all[r] = 129;
        } else if (r % 9 == 5) {
            s_all[r] = 2048;
        } else {
            s_all[r] = 4096 + int(r) * 13;
        }
        ep_all[r] = 10 + int(r);
        h_tg[r].assign(size_t(ring_slots), -1);
        const int fill_lo = std::max(0, s_all[r] - ring_slots);
        for (int pos = fill_lo; pos < s_all[r]; ++pos) {
            h_tg[r][size_t(pos % ring_slots)] = (int64_t(ep_all[r]) << 32) | int64_t(pos);
        }
        d_kr[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_vr[r] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_tg[r] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
        d_kr[r]->put(h_kr[r].data(), ring_elems * sizeof(uint16_t));
        d_vr[r]->put(h_vr[r].data(), ring_elems * sizeof(uint16_t));
        d_tg[r]->put(h_tg[r].data(), size_t(ring_slots) * sizeof(int64_t));
    }

    auto h_q_all = rand_f32(max_reqs * size_t(B) * size_t(HQ), rng, -0.5f, 0.5f);
    auto h_kb_all = rand_f32(max_reqs * size_t(B) * size_t(n_kv * kHd), rng, -0.45f, 0.45f);
    auto h_vb_all = rand_f32(max_reqs * size_t(B) * size_t(n_kv * kHd), rng, -0.45f, 0.45f);
    auto h_sk = rand_f32(4u * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
    auto h_sv = rand_f32(4u * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
    Buffer d_q(h_q_all), d_kb(h_kb_all), d_vb(h_vb_all), d_sk(h_sk), d_sv(h_sv);

    std::vector<int32_t> h_meta(max_reqs * 4u, 0);
    for (size_t r = 0; r < max_reqs; ++r) {
        h_meta[r * 4u + 1u] = s_all[r];
        h_meta[r * 4u + 2u] = ep_all[r];
    }
    Buffer d_meta(h_meta.size() * sizeof(int32_t));
    d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

    const size_t part_per_req_33 = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
    const size_t part_per_req_4 = size_t(4) * size_t(n_tiles) * 32u * 130u;
    Buffer d_part_ref(max_reqs * part_per_req_33 * sizeof(float));
    Buffer d_part_adapt(max_reqs * part_per_req_4 * sizeof(float));
    const size_t ao_max = max_reqs * size_t(B) * size_t(HQ);
    Buffer d_ao_ref(ao_max * sizeof(float)), d_ao_got(ao_max * sizeof(float));
    Buffer d_xh_ref(ao_max * sizeof(uint16_t)), d_xh_got(ao_max * sizeof(uint16_t));
    Buffer d_xq_ref(ao_max), d_xq_got(ao_max);
    Buffer d_xd_ref((ao_max >> 5) * sizeof(float)), d_xd_got((ao_max >> 5) * sizeof(float));

    const void* krings[64]{};
    const void* vrings[64]{};
    const int64_t* tags[64]{};
    for (size_t r = 0; r < max_reqs; ++r) {
        krings[r] = d_kr[r]->ptr;
        vrings[r] = d_vr[r]->ptr;
        tags[r] = static_cast<const int64_t*>(d_tg[r]->ptr);
    }

    float worst_ao = 0.0f, worst_xh = 0.0f, worst_q8 = 0.0f;
    int total_cases = 0;

    const int n_reqs_list[5] = {12, 16, 24, 32, 64};
    for (int n_reqs : n_reqs_list) {
        const int expect_chunks = (n_reqs >= 32) ? 1 : 4;
        const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);

        for (int n_spec : {0, 4}) {
            for (int is_causal : {0, 1}) {
                // Poison output buffers with NaN bits to prove full overwrite
                ck(g::memset_device(d_ao_got.ptr, 0xFF, ao_n * sizeof(float)));
                ck(g::memset_device(d_xh_got.ptr, 0xFF, ao_n * sizeof(uint16_t)));
                ck(g::memset_device(d_xq_got.ptr, 0x7F, ao_n));
                ck(g::memset_device(d_xd_got.ptr, 0xFF, (ao_n >> 5) * sizeof(float)));
                if (expect_chunks > 1) {
                    ck(g::memset_device(d_part_adapt.ptr, 0xFF, size_t(n_reqs) * size_t(expect_chunks) * size_t(n_tiles) * 32u * 130u * sizeof(float)));
                }

                // Reference: 33-chunk + merge
                if (n_spec == 0) {
                    p::metal_df2_batch_a10_mpp_set_override(1);
                    p::metal_df2_attn_1pass_set_override(0);
                    if (!md::df2_test_attn_batch_f16(
                            d_q.as(), krings, vrings, d_kb.as(), d_vb.as(),
                            static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, size_t(n_reqs) * 16u, tags,
                            d_part_ref.as(), d_ao_ref.as(), d_xq_ref.ptr, d_xd_ref.as(), d_xh_ref.ptr,
                            n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                        std::printf("FAIL adapt_ref(R=%d,spec=%d,c=%d)\n", n_reqs, n_spec, is_causal);
                        return 1;
                    }
                } else {
                    p::metal_df2_attn_1pass_set_override(1);
                    p::Df2BatchAttnAdaptArgs ra{};
                    ra.q = d_q.ptr; ra.kblk = d_kb.ptr; ra.vblk = d_vb.ptr; ra.meta = d_meta.ptr;
                    ra.part = d_part_ref.ptr; ra.spec_k = d_sk.ptr; ra.spec_v = d_sv.ptr;
                    ra.ao_out = d_ao_ref.ptr; ra.xq_out = d_xq_ref.ptr; ra.xd_out = d_xd_ref.ptr; ra.xh_out = d_xh_ref.ptr;
                    for (int r = 0; r < n_reqs; ++r) {
                        ra.kring[r] = krings[r]; ra.vring[r] = vrings[r]; ra.tag[r] = tags[r];
                    }
                    ra.ring_slots = ring_slots; ra.window = window; ra.n_heads = n_heads; ra.n_kv = n_kv;
                    ra.q_tiles = q_tiles; ra.n_blk = B; ra.is_causal = is_causal; ra.n_spec = n_spec;
                    ra.n_reqs = n_reqs; ra.meta_stride = 4; ra.s_off = 1; ra.ep_off = 2; ra.pfx_s_off = -1;
                    ra.n_chunks = kMaxAttnChunks;
                    if (!p::metal_df2_batch_attn_adapt_try(ra, size_t(n_reqs) * 16u, false, s)) {
                        std::printf("FAIL adapt_ref33(R=%d,spec=%d,c=%d)\n", n_reqs, n_spec, is_causal);
                        return 1;
                    }
                }

                // Candidate: adaptive auto n_chunks == 0 (1-pass direct-out with part == nullptr for >=32; 4-chunk for 12..31)
                p::metal_df2_attn_1pass_set_override(1);
                p::Df2BatchAttnAdaptArgs aa{};
                aa.q = d_q.ptr; aa.kblk = d_kb.ptr; aa.vblk = d_vb.ptr; aa.meta = d_meta.ptr;
                aa.part = (expect_chunks == 1) ? nullptr : d_part_adapt.ptr;  // nullptr proves 0 part writes for 1-pass!
                aa.spec_k = (n_spec > 0) ? d_sk.ptr : nullptr;
                aa.spec_v = (n_spec > 0) ? d_sv.ptr : nullptr;
                aa.ao_out = d_ao_got.ptr;
                aa.xq_out = d_xq_got.ptr;
                aa.xd_out = d_xd_got.ptr;
                aa.xh_out = d_xh_got.ptr;
                for (int r = 0; r < n_reqs; ++r) {
                    aa.kring[r] = krings[r]; aa.vring[r] = vrings[r]; aa.tag[r] = tags[r];
                }
                aa.ring_slots = ring_slots; aa.window = window; aa.n_heads = n_heads; aa.n_kv = n_kv;
                aa.q_tiles = q_tiles; aa.n_blk = B; aa.is_causal = is_causal; aa.n_spec = n_spec;
                aa.n_reqs = n_reqs; aa.meta_stride = 4; aa.s_off = 1; aa.ep_off = 2; aa.pfx_s_off = -1;
                aa.n_chunks = 0;  // auto-select
                if (!p::metal_df2_batch_attn_adapt_try(aa, size_t(n_reqs) * 16u, false, s)) {
                    std::printf("FAIL adapt_run(R=%d,spec=%d,c=%d)\n", n_reqs, n_spec, is_causal);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_ao = d_ao_got.read<float>(ao_n);
                auto ref_ao = d_ao_ref.read<float>(ao_n);
                auto got_xh = d_xh_got.read<uint16_t>(ao_n);
                auto ref_xh = d_xh_ref.read<uint16_t>(ao_n);
                auto got_xq = d_xq_got.read<int8_t>(ao_n);
                auto got_xd = d_xd_got.read<float>(ao_n >> 5);

                float case_ao = 0.0f, case_xh = 0.0f, case_q8 = 0.0f;
                int case_bad = 0;
                for (size_t i = 0; i < ao_n; ++i) {
                    const float ga = got_ao[i], ra = ref_ao[i];
                    const float gh = ggml_fp16_to_fp32(got_xh[i]), rh = ggml_fp16_to_fp32(ref_xh[i]);
                    const float gq = float(got_xq[i]) * got_xd[i >> 5];
                    if (!std::isfinite(ga) || !std::isfinite(gh) || !std::isfinite(gq)) {
                        ++case_bad;
                        continue;
                    }
                    const float ea = std::fabs(ga - ra);
                    const float eh = std::fabs(gh - rh);
                    const float eq = std::fabs(gq - ra);
                    case_ao = std::max(case_ao, ea);
                    case_xh = std::max(case_xh, eh);
                    case_q8 = std::max(case_q8, eq);
                    if (ea >= 2e-3f || eh >= 2e-3f || eq >= 1.5e-2f) ++case_bad;
                }

                // For n_spec == 4, also anchor req = {0, 1, n_reqs - 1} directly to FP64 CPU reference
                if (n_spec == 4) {
                    for (int rr : {0, 1, n_reqs - 1}) {
                        std::vector<float> cpu_ao;
                        cpu_ref_single_req_attn(h_q_all, h_kr[size_t(rr)], h_vr[size_t(rr)], h_tg[size_t(rr)],
                                                h_kb_all, h_vb_all, h_sk, h_sv, rr, s_all[size_t(rr)], ep_all[size_t(rr)],
                                                ring_slots, window, n_heads, n_kv, B, is_causal, n_spec, cpu_ao);
                        const size_t base_r = size_t(rr * B) * size_t(HQ);
                        for (size_t i = 0; i < cpu_ao.size(); ++i) {
                            const float ec = std::fabs(got_ao[base_r + i] - cpu_ao[i]);
                            case_ao = std::max(case_ao, ec);
                            if (ec >= 2e-3f) ++case_bad;
                        }
                    }
                }

                worst_ao = std::max(worst_ao, case_ao);
                worst_xh = std::max(worst_xh, case_xh);
                worst_q8 = std::max(worst_q8, case_q8);
                ++total_cases;
                if (case_bad > 0) {
                    std::printf("FAIL adapt(R=%d,chunks=%d,spec=%d,causal=%d): bad=%d max_ao=%.3e max_xh=%.3e max_q8=%.3e\n",
                                n_reqs, expect_chunks, n_spec, is_causal, case_bad, case_ao, case_xh, case_q8);
                    bad += case_bad;
                }
            }
        }
    }

    // Also verify Metal ICB graph capture + 3x replay for 1-pass n_reqs == 64 (part == nullptr)
    {
        const int n_reqs = 64;
        const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);
        p::metal_df2_attn_1pass_set_override(1);
        p::Df2BatchAttnAdaptArgs aa{};
        aa.q = d_q.ptr; aa.kblk = d_kb.ptr; aa.vblk = d_vb.ptr; aa.meta = d_meta.ptr;
        aa.part = nullptr;
        aa.ao_out = d_ao_got.ptr;
        aa.xh_out = d_xh_got.ptr;
        for (int r = 0; r < n_reqs; ++r) {
            aa.kring[r] = krings[r]; aa.vring[r] = vrings[r]; aa.tag[r] = tags[r];
        }
        aa.ring_slots = ring_slots; aa.window = window; aa.n_heads = n_heads; aa.n_kv = n_kv;
        aa.q_tiles = q_tiles; aa.n_blk = B; aa.is_causal = 1; aa.n_spec = 0;
        aa.n_reqs = n_reqs; aa.meta_stride = 4; aa.s_off = 1; aa.ep_off = 2; aa.pfx_s_off = -1;
        aa.n_chunks = 1;

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::metal_df2_batch_attn_adapt_try(aa, size_t(n_reqs) * 16u, false, s);
        ck(g::end_capture(s, &graph));
        if (!cap_ok || !graph) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL adapt_icb_1pass_64: capture failed\n");
            return bad + 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        for (int rep = 0; rep < 3; ++rep) {
            auto rq = rand_f32(ao_n, rng, -0.5f, 0.5f);
            d_q.put(rq.data(), ao_n * sizeof(float));
            ck(g::memset_device(d_ao_got.ptr, 0xFF, ao_n * sizeof(float)));
            ck(g::graph_launch(exec, s));
            ck(g::stream_synchronize(s));

            p::metal_df2_batch_a10_mpp_set_override(1);
            p::metal_df2_attn_1pass_set_override(0);
            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kb.as(), d_vb.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, size_t(n_reqs) * 16u, tags,
                    d_part_ref.as(), d_ao_ref.as(), nullptr, nullptr, d_xh_ref.ptr,
                    n_reqs, ring_slots, window, n_heads, n_kv, B, 1, s)) {
                ck(g::graph_exec_destroy(exec));
                std::printf("FAIL adapt_icb_1pass_64: ref failed\n");
                return bad + 1;
            }
            ck(g::stream_synchronize(s));
            auto ga = d_ao_got.read<float>(ao_n);
            auto ra = d_ao_ref.read<float>(ao_n);
            float rep_err = 0.0f;
            for (size_t i = 0; i < ao_n; ++i) {
                const float e = std::fabs(ga[i] - ra[i]);
                rep_err = std::max(rep_err, e);
                if (!std::isfinite(ga[i]) || e >= 2e-3f) ++bad;
            }
            worst_ao = std::max(worst_ao, rep_err);
        }
        ck(g::graph_exec_destroy(exec));
    }

    std::printf("test_attn_adapt_1pass_and_4chunk_parity (%d cases + 3x ICB64): %s "
                "(worst_ao=%.3e worst_xh=%.3e worst_q8=%.3e)\n",
                total_cases, bad ? "FAIL" : "OK", worst_ao, worst_xh, worst_q8);
    return bad;
}

// ============================================================================
// Test 7: 2-Segment Shared-Prefix CoW Attention Parity + Materialize Kernel Parity
// ============================================================================

int test_attn_cow_2seg_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;

    const int ring_slots = 2064, window = 2048, n_heads = 16, n_kv = 2, B = 8;
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const int HQ = n_heads * kHd;
    const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
    const int n_reqs_max = 64;
    const int pfx_s_base = 4096;
    const int pfx_epoch = 7;

    // 1 single shared immutable prefix ring populated for [4096 - 2064, 4096)
    auto h_pfx_k = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.45f, 0.45f));
    auto h_pfx_v = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.45f, 0.45f));
    std::vector<int64_t> h_pfx_tag(size_t(ring_slots), -1);
    for (int pos = pfx_s_base - ring_slots; pos < pfx_s_base; ++pos) {
        h_pfx_tag[size_t(pos % ring_slots)] = (int64_t(pfx_epoch) << 32) | int64_t(pos);
    }
    Buffer d_pfx_k(ring_elems * sizeof(uint16_t)), d_pfx_v(ring_elems * sizeof(uint16_t));
    Buffer d_pfx_tag(size_t(ring_slots) * sizeof(int64_t));
    d_pfx_k.put(h_pfx_k.data(), ring_elems * sizeof(uint16_t));
    d_pfx_v.put(h_pfx_v.data(), ring_elems * sizeof(uint16_t));
    d_pfx_tag.put(h_pfx_tag.data(), size_t(ring_slots) * sizeof(int64_t));

    // Per-req CoW private suffix rings AND flat merged private-ring references
    std::vector<std::unique_ptr<Buffer>> d_priv_k(n_reqs_max), d_priv_v(n_reqs_max), d_priv_tag(n_reqs_max);
    std::vector<std::unique_ptr<Buffer>> d_flat_k(n_reqs_max), d_flat_v(n_reqs_max), d_flat_tag(n_reqs_max);
    std::vector<int> s_vec(n_reqs_max), ep_vec(n_reqs_max), pfx_s_vec(n_reqs_max);
    std::vector<bool> has_pfx(n_reqs_max, true);
    std::vector<bool> has_priv(n_reqs_max, true);

    std::vector<uint16_t> flat_k_check, flat_v_check;
    std::vector<int64_t> flat_tag_check;
    int mat_check_req = 15;  // straddles pfx_s=4096 with suffix [4096..4201) colliding onto ring slots 2032..2137

    for (int r = 0; r < n_reqs_max; ++r) {
        ep_vec[size_t(r)] = 20 + r;
        pfx_s_vec[size_t(r)] = pfx_s_base;
        if (r == 0) {
            // Pure CoW child with 0 suffix tokens and NULL private ring!
            s_vec[size_t(r)] = pfx_s_base;
            has_priv[size_t(r)] = false;
        } else if (r <= 50) {
            // Divergent suffixes s = 4096 + r * 7
            s_vec[size_t(r)] = pfx_s_base + r * 7;
        } else if (r <= 58) {
            // Crossing exact sliding-window boundary pfx_s + 2048 = 6144
            s_vec[size_t(r)] = pfx_s_base + 2040 + (r - 51) * 3;
        } else if (r <= 61) {
            // Full ring wrap-around past pfx_s + 2064 = 6160
            s_vec[size_t(r)] = pfx_s_base + 2100 + (r - 59) * 17;
        } else if (r == 62) {
            // Dynamic rewind inside prefix: pfx_s clamped to 3900, suffix [3900..3950)
            pfx_s_vec[size_t(r)] = 3900;
            s_vec[size_t(r)] = 3950;
        } else {
            // Mixed non-CoW request in same batch (pfx_kring == nullptr)
            has_pfx[size_t(r)] = false;
            pfx_s_vec[size_t(r)] = 0;
            s_vec[size_t(r)] = 1234;
        }

        const int cur_s = s_vec[size_t(r)];
        const int cur_pfx_s = pfx_s_vec[size_t(r)];
        const int cur_ep = ep_vec[size_t(r)];

        std::vector<uint16_t> priv_k(ring_elems, 0u), priv_v(ring_elems, 0u);
        std::vector<int64_t> priv_tag(size_t(ring_slots), -1);
        std::vector<uint16_t> flat_k(ring_elems, 0u), flat_v(ring_elems, 0u);
        std::vector<int64_t> flat_tag(size_t(ring_slots), -1);

        // First populate flat reference with valid prefix entries < cur_pfx_s
        if (has_pfx[size_t(r)]) {
            const int pfx_lo = std::max(0, pfx_s_base - ring_slots);
            for (int pos = pfx_lo; pos < cur_pfx_s; ++pos) {
                const int sl = pos % ring_slots;
                flat_tag[size_t(sl)] = (int64_t(cur_ep) << 32) | int64_t(pos);
                for (int kvh = 0; kvh < n_kv; ++kvh) {
                    const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                    std::memcpy(flat_k.data() + off, h_pfx_k.data() + off, size_t(kHd) * sizeof(uint16_t));
                    std::memcpy(flat_v.data() + off, h_pfx_v.data() + off, size_t(kHd) * sizeof(uint16_t));
                }
            }
        }

        // Write divergent private suffix [cur_pfx_s, cur_s) into BOTH priv and flat
        if (has_priv[size_t(r)]) {
            const int suf_start = std::max(cur_pfx_s, cur_s - ring_slots);
            std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
            for (int pos = suf_start; pos < cur_s; ++pos) {
                const int sl = pos % ring_slots;
                const int64_t tg = (int64_t(cur_ep) << 32) | int64_t(pos);
                priv_tag[size_t(sl)] = tg;
                flat_tag[size_t(sl)] = tg;
                for (int kvh = 0; kvh < n_kv; ++kvh) {
                    const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) {
                        const uint16_t kh = ggml_fp32_to_fp16(dist(rng));
                        const uint16_t vh = ggml_fp32_to_fp16(dist(rng));
                        priv_k[off + size_t(d)] = kh;
                        priv_v[off + size_t(d)] = vh;
                        flat_k[off + size_t(d)] = kh;
                        flat_v[off + size_t(d)] = vh;
                    }
                }
            }
            d_priv_k[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_priv_v[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_priv_tag[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_priv_k[size_t(r)]->put(priv_k.data(), ring_elems * sizeof(uint16_t));
            d_priv_v[size_t(r)]->put(priv_v.data(), ring_elems * sizeof(uint16_t));
            d_priv_tag[size_t(r)]->put(priv_tag.data(), size_t(ring_slots) * sizeof(int64_t));
        }

        if (r == mat_check_req) {
            flat_k_check = flat_k;
            flat_v_check = flat_v;
            flat_tag_check = flat_tag;
        }

        d_flat_k[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_flat_v[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_flat_tag[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
        d_flat_k[size_t(r)]->put(flat_k.data(), ring_elems * sizeof(uint16_t));
        d_flat_v[size_t(r)]->put(flat_v.data(), ring_elems * sizeof(uint16_t));
        d_flat_tag[size_t(r)]->put(flat_tag.data(), size_t(ring_slots) * sizeof(int64_t));
    }

    auto h_q = rand_f32(size_t(n_reqs_max * B) * size_t(HQ), rng, -0.5f, 0.5f);
    auto h_kb = rand_f32(size_t(n_reqs_max * B) * size_t(n_kv * kHd), rng, -0.45f, 0.45f);
    auto h_vb = rand_f32(size_t(n_reqs_max * B) * size_t(n_kv * kHd), rng, -0.45f, 0.45f);
    Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);

    std::vector<int32_t> h_meta(size_t(n_reqs_max) * 4u, 0);
    for (int r = 0; r < n_reqs_max; ++r) {
        h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
        h_meta[size_t(r * 4 + 2)] = ep_vec[size_t(r)];
        h_meta[size_t(r * 4 + 3)] = pfx_s_vec[size_t(r)];
    }
    Buffer d_meta(h_meta.size() * sizeof(int32_t));
    d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

    const size_t part_per_req_33 = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
    const size_t ao_max = size_t(n_reqs_max * B) * size_t(HQ);
    Buffer d_part_ref(size_t(n_reqs_max) * part_per_req_33 * sizeof(float));
    Buffer d_part_cow(size_t(n_reqs_max) * part_per_req_33 * sizeof(float));
    Buffer d_ao_ref(ao_max * sizeof(float)), d_ao_cow(ao_max * sizeof(float));
    Buffer d_xh_ref(ao_max * sizeof(uint16_t)), d_xh_cow(ao_max * sizeof(uint16_t));

    const void* flat_kr[64]{};
    const void* flat_vr[64]{};
    const int64_t* flat_tg[64]{};
    for (int r = 0; r < n_reqs_max; ++r) {
        flat_kr[r] = d_flat_k[size_t(r)]->ptr;
        flat_vr[r] = d_flat_v[size_t(r)]->ptr;
        flat_tg[r] = static_cast<const int64_t*>(d_flat_tag[size_t(r)]->ptr);
    }

    float worst_ao = 0.0f, worst_xh = 0.0f;
    struct CowCfg { int n_reqs; int n_chunks; };
    const CowCfg cfgs[3] = {{8, 33}, {16, 4}, {64, 1}};
    for (const auto& cfg : cfgs) {
        const size_t ao_n = size_t(cfg.n_reqs * B) * size_t(HQ);
        for (int is_causal : {0, 1}) {
            // Full private-ring 33-chunk reference
            p::metal_df2_batch_a10_mpp_set_override(1);
            p::metal_df2_attn_1pass_set_override(0);
            p::metal_df2_ring_cow_set_override(0);
            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), flat_kr, flat_vr, d_kb.as(), d_vb.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, size_t(cfg.n_reqs) * 16u, flat_tg,
                    d_part_ref.as(), d_ao_ref.as(), nullptr, nullptr, d_xh_ref.ptr,
                    cfg.n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                std::printf("FAIL cow_2seg_ref(R=%d,c=%d)\n", cfg.n_reqs, is_causal);
                return 1;
            }

            // 2-segment CoW kernel with dynamic pfx_s_off = 3
            ck(g::memset_device(d_ao_cow.ptr, 0xFF, ao_n * sizeof(float)));
            ck(g::memset_device(d_xh_cow.ptr, 0xFF, ao_n * sizeof(uint16_t)));
            p::metal_df2_attn_1pass_set_override(cfg.n_chunks == 33 ? 0 : 1);
            p::metal_df2_ring_cow_set_override(1);

            p::Df2BatchAttnAdaptArgs ca{};
            ca.q = d_q.ptr; ca.kblk = d_kb.ptr; ca.vblk = d_vb.ptr; ca.meta = d_meta.ptr;
            ca.part = (cfg.n_chunks == 1) ? nullptr : d_part_cow.ptr;
            ca.ao_out = d_ao_cow.ptr;
            ca.xh_out = d_xh_cow.ptr;
            for (int r = 0; r < cfg.n_reqs; ++r) {
                if (has_priv[size_t(r)]) {
                    ca.kring[r] = d_priv_k[size_t(r)]->ptr;
                    ca.vring[r] = d_priv_v[size_t(r)]->ptr;
                    ca.tag[r] = d_priv_tag[size_t(r)]->ptr;
                }
                if (has_pfx[size_t(r)]) {
                    ca.pfx_kring[r] = d_pfx_k.ptr;
                    ca.pfx_vring[r] = d_pfx_v.ptr;
                    ca.pfx_tag[r] = d_pfx_tag.ptr;
                    ca.pfx_s[r] = 999999;  // deliberately bogus to prove dynamic meta pfx_s_off=3 is used!
                    ca.pfx_epoch[r] = pfx_epoch;
                }
            }
            ca.ring_slots = ring_slots; ca.window = window; ca.n_heads = n_heads; ca.n_kv = n_kv;
            ca.q_tiles = q_tiles; ca.n_blk = B; ca.is_causal = is_causal; ca.n_spec = 0;
            ca.n_reqs = cfg.n_reqs; ca.meta_stride = 4; ca.s_off = 1; ca.ep_off = 2; ca.pfx_s_off = 3;
            ca.n_chunks = 0;  // auto (33 for R=8, 4 for R=16, 1 for R=64)
            if (!p::metal_df2_batch_attn_adapt_try(ca, size_t(cfg.n_reqs) * 16u, true, s)) {
                std::printf("FAIL cow_2seg_run(R=%d,chunks=%d,c=%d)\n", cfg.n_reqs, cfg.n_chunks, is_causal);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            auto ga = d_ao_cow.read<float>(ao_n);
            auto ra = d_ao_ref.read<float>(ao_n);
            auto gh = d_xh_cow.read<uint16_t>(ao_n);
            auto rh = d_xh_ref.read<uint16_t>(ao_n);
            float case_ao = 0.0f, case_xh = 0.0f;
            int case_bad = 0;
            for (size_t i = 0; i < ao_n; ++i) {
                const float ea = std::fabs(ga[i] - ra[i]);
                const float eh = std::fabs(ggml_fp16_to_fp32(gh[i]) - ggml_fp16_to_fp32(rh[i]));
                if (!std::isfinite(ga[i]) || !std::isfinite(ggml_fp16_to_fp32(gh[i])) || ea >= 2e-3f || eh >= 2e-3f) {
                    ++case_bad;
                }
                case_ao = std::max(case_ao, ea);
                case_xh = std::max(case_xh, eh);
            }
            worst_ao = std::max(worst_ao, case_ao);
            worst_xh = std::max(worst_xh, case_xh);
            if (case_bad > 0) {
                std::printf("FAIL cow_2seg(R=%d,chunks=%d,causal=%d): bad=%d max_ao=%.3e max_xh=%.3e\n",
                            cfg.n_reqs, cfg.n_chunks, is_causal, case_bad, case_ao, case_xh);
                bad += case_bad;
            }
        }
    }

    // Verify metal_df2_cow_materialize_f16 produces BIT-EXACT merge on wrapped straddling prefix+suffix
    {
        if (!p::metal_df2_cow_materialize_f16(
                d_pfx_k.ptr, d_pfx_v.ptr, d_pfx_tag.ptr,
                d_priv_k[size_t(mat_check_req)]->ptr, d_priv_v[size_t(mat_check_req)]->ptr,
                d_priv_tag[size_t(mat_check_req)]->ptr,
                ring_slots, n_kv, pfx_s_vec[size_t(mat_check_req)],
                pfx_epoch, ep_vec[size_t(mat_check_req)], /*write_tag=*/true, s)) {
            std::printf("FAIL cow_materialize_f16: dispatch returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            auto mk = d_priv_k[size_t(mat_check_req)]->read<uint16_t>(ring_elems);
            auto mv = d_priv_v[size_t(mat_check_req)]->read<uint16_t>(ring_elems);
            auto mt = d_priv_tag[size_t(mat_check_req)]->read<int64_t>(size_t(ring_slots));
            int mat_mm = 0;
            for (size_t i = 0; i < size_t(ring_slots); ++i) {
                if (mt[i] != flat_tag_check[i]) ++mat_mm;
            }
            for (size_t i = 0; i < ring_elems; ++i) {
                if (mk[i] != flat_k_check[i] || mv[i] != flat_v_check[i]) ++mat_mm;
            }
            if (mat_mm > 0) {
                std::printf("FAIL cow_materialize_f16: %d bit mismatches vs flat reference\n", mat_mm);
                bad += mat_mm;
            }
        }
    }

    std::printf("test_attn_cow_2seg_parity (R=8/16/64, wrap+rewind+null_priv+mixed+materialize): %s "
                "(worst_ao=%.3e worst_xh=%.3e)\n",
                bad ? "FAIL" : "OK", worst_ao, worst_xh);
    return bad;
}

// ============================================================================
// Test 8: CoW Slot Lifecycle (64-way Fork -> Mutate Source -> Divergent Suffix
//         -> Rewind Child -> Solo & Flag-OFF Materialize Fallback -> Full Release)
// ============================================================================

int test_cow_slot_lifecycle(std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    ScopedEnv env_attn_batch("STRATA_METAL_DF2_ATTN_BATCH", "1");
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL cow_lifecycle: %s\n", msg);
            ++bad;
        }
    };

    TinyBatchDf2Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int n_pfx = 96;
    const int pfx_pos0 = 4000;      // [4000..4096) exercises ring wrap-around past window=2048
    const int pfx_s = pfx_pos0 + n_pfx;
    const int n_suf = 4;            // 7 * 4 = 28 <= 32 default batch_landing_rows()
    const int nd = fx.B - 1;

    auto h_taps_pfx = rand_f32(size_t(n_pfx) * size_t(TAP_N), rng, -0.5f, 0.5f);
    auto h_taps_mut = rand_f32(size_t(64) * size_t(TAP_N), rng, 0.3f, 0.9f);
    auto h_taps_suf = rand_f32(size_t(8 * n_suf) * size_t(TAP_N), rng, -0.5f, 0.5f);
    auto h_taps_rew = rand_f32(size_t(4) * size_t(TAP_N), rng, -0.6f, 0.6f);
    Buffer d_taps_pfx(h_taps_pfx), d_taps_mut(h_taps_mut), d_taps_suf(h_taps_suf), d_taps_rew(h_taps_rew);
    Buffer d_embed(fx.embed), d_head(fx.head);

    md::df2_kv_fp16_set_override(1);
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    p::metal_df2_batch_a10_mpp_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);
    p::metal_df2_large_m_set_override(0);

    // Reference drafter (CoW OFF, 1PASS OFF)
    p::metal_df2_attn_1pass_set_override(0);
    p::metal_df2_ring_cow_set_override(0);
    p::DFlash2Drafter d_ref;
    std::string err;
    p::DFlash2Drafter::LoadOptions opt;
    opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
    opt.target_n_layer = 4;
    if (!d_ref.load(fx.dir.string(), 0, err, opt) ||
        !d_ref.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
        !d_ref.bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
        std::printf("FAIL cow_lifecycle d_ref setup: %s\n", err.c_str());
        return 1;
    }

    // CoW drafter (CoW ON, 1PASS ON)
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);
    p::DFlash2Drafter d_cow;
    if (!d_cow.load(fx.dir.string(), 0, err, opt) ||
        !d_cow.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
        !d_cow.bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
        std::printf("FAIL cow_lifecycle d_cow setup: %s\n", err.c_str());
        return 1;
    }

    // Step 1: Prefill shared prefix into slot 0 of both drafters
    expect(d_ref.context(d_taps_pfx.as(), n_pfx, pfx_pos0, err), "d_ref context pfx");
    expect(d_cow.context(d_taps_pfx.as(), n_pfx, pfx_pos0, err), "d_cow context pfx");
    const uint64_t vram_before_fork = d_cow.vram_bytes();

    // Step 2: Fork 64 slots (0 -> 1..63) on d_cow, and 0 -> 1..7 on d_ref
    p::metal_df2_ring_cow_set_override(0);
    for (int sl = 1; sl <= 7; ++sl) {
        expect(d_ref.copy_slot(0, sl, err), "d_ref copy_slot");
    }
    p::metal_df2_ring_cow_set_override(1);
    for (int sl = 1; sl < 64; ++sl) {
        expect(d_cow.copy_slot(0, sl, err), "d_cow copy_slot(0, 1..63)");
    }
    const uint64_t vram_after_64_fork = d_cow.vram_bytes();
    const size_t one_ring_bytes =
        size_t(fx.L) * 2u * size_t(p::DFlash2Drafter::kRing) * size_t(fx.NKV) * size_t(kHd) * sizeof(uint16_t) +
        size_t(p::DFlash2Drafter::kRing) * sizeof(int64_t);

    expect(d_cow.debug_slot_cow_use_count(0) == 64, "after 64-way fork: slot 0 use_count == 64");
    expect(d_cow.debug_slot_cow_use_count(63) == 64, "after 64-way fork: slot 63 use_count == 64");
    expect(d_cow.debug_slot_cow_pfx_s(63) == pfx_s, "after 64-way fork: pfx_s == 4096");
    for (int sl = 1; sl < 64; ++sl) {
        if (d_cow.debug_slot_has_private_ring(sl)) {
            std::printf("FAIL cow_lifecycle: slot %d should NOT allocate private ring at fork time\n", sl);
            ++bad;
            break;
        }
    }
    expect(vram_after_64_fork - vram_before_fork == one_ring_bytes,
           "64-way fork must allocate exactly 1 shared prefix snapshot ring");

    // Step 3: Mutate source slot 0 completely -> verify children 1..7 are 100% unaffected
    d_cow.reset_slot(0);
    expect(d_cow.debug_slot_cow_use_count(0) == 0, "after reset_slot(0): slot 0 use_count == 0");
    expect(d_cow.debug_slot_cow_use_count(1) == 63, "after reset_slot(0): children use_count == 63");
    expect(d_cow.context(d_taps_mut.as(), 64, 0, err), "mutate slot 0 with unrelated taps");
    expect(d_cow.debug_slot_cow_use_count(1) == 63, "slot 0 mutation must leave children refcount == 63");

    auto check_batch_parity = [&](const p::DFlash2Drafter::BatchSlotReq* reqs, int n_reqs,
                                  const float* taps_dev, const char* lbl, bool cow_flag_on) {
        std::vector<int32_t> tok_ref(size_t(n_reqs * nd), 0), tok_cow(size_t(n_reqs * nd), 0);
        std::vector<float> p_ref(size_t(n_reqs * nd), 0.0f), p_cow(size_t(n_reqs * nd), 0.0f);

        p::metal_df2_attn_1pass_set_override(0);
        p::metal_df2_ring_cow_set_override(0);
        if (!d_ref.draft_batch(taps_dev, reqs, n_reqs, tok_ref.data(), p_ref.data(), nd, err)) {
            std::printf("FAIL cow_lifecycle %s d_ref.draft_batch: %s\n", lbl, err.c_str());
            ++bad;
            return;
        }
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(cow_flag_on ? 1 : 0);
        if (!d_cow.draft_batch(taps_dev, reqs, n_reqs, tok_cow.data(), p_cow.data(), nd, err)) {
            std::printf("FAIL cow_lifecycle %s d_cow.draft_batch: %s\n", lbl, err.c_str());
            ++bad;
            return;
        }
        float max_dp = 0.0f;
        int mm = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) {
            const float dp = std::fabs(p_cow[i] - p_ref[i]);
            max_dp = std::max(max_dp, dp);
            if (!std::isfinite(p_cow[i]) || dp > 2e-2f || tok_cow[i] != tok_ref[i]) ++mm;
        }
        if (mm > 0) {
            std::printf("FAIL cow_lifecycle %s: %d mismatches (max_dp=%.3e)\n", lbl, mm, max_dp);
            bad += mm;
        }
    };

    // Pure CoW read on children 1..7 (n_new = 0, still 0 private rings!)
    p::DFlash2Drafter::BatchSlotReq reqs_ro[7]{};
    for (int i = 0; i < 7; ++i) {
        reqs_ro[i].slot = i + 1;
        reqs_ro[i].n_new = 0;
        reqs_ro[i].pos0 = pfx_s;
        reqs_ro[i].anchor = 2 + i;
    }
    check_batch_parity(reqs_ro, 7, nullptr, "post_src_mutate_pure_cow", true);
    check_batch_parity(reqs_ro, 7, nullptr, "post_src_mutate_pure_cow_icb_replay", true);
    expect(!d_cow.debug_slot_has_private_ring(1), "n_new=0 pure CoW read must keep private ring unallocated");

    // Step 4: Divergent suffix writes on children 1..7 via draft_batch (allocates priv ONLY for 1..7, NOT 8..63!)
    p::DFlash2Drafter::BatchSlotReq reqs_suf[7]{};
    for (int i = 0; i < 7; ++i) {
        reqs_suf[i].slot = i + 1;
        reqs_suf[i].row_off = i * n_suf;
        reqs_suf[i].n_new = n_suf;
        reqs_suf[i].pos0 = pfx_s;
        reqs_suf[i].anchor = 10 + i;
    }
    check_batch_parity(reqs_suf, 7, d_taps_suf.as(), "divergent_suffix_step1", true);
    expect(d_cow.debug_slot_has_private_ring(1), "written child 1 must now have private ring");
    expect(!d_cow.debug_slot_has_private_ring(8), "untouched child 8 must still have NO private ring");
    expect(d_cow.debug_slot_cow_use_count(1) == 63, "suffix write keeps shared prefix attached");

    // Step 5: Rewind child slot 2 to (pfx_s - 16) and write new divergent tokens [pfx_s - 16, pfx_s - 12)
    const int rew_pos = pfx_s - 16;
    p::metal_df2_ring_cow_set_override(1);
    d_cow.truncate_slot(2, rew_pos);
    expect(d_cow.debug_slot_cow_pfx_s(2) == rew_pos, "truncate_slot(2) must clamp pfx_s");
    expect(d_cow.context_slot(2, d_taps_rew.as(), 4, rew_pos, err), "d_cow write after rewind");
    // Rebuild d_ref slot 2 cleanly to exact [pfx_pos0..rew_pos) + rew [rew_pos..rew_pos+4)
    p::metal_df2_ring_cow_set_override(0);
    d_ref.reset_slot(2);
    expect(d_ref.context_slot(2, d_taps_pfx.as(), n_pfx - 16, pfx_pos0, err), "d_ref rebuild prefix");
    expect(d_ref.context_slot(2, d_taps_rew.as(), 4, rew_pos, err), "d_ref rebuild rew suffix");

    p::DFlash2Drafter::BatchSlotReq req_rew[2]{};
    req_rew[0] = {2, 0, 0, rew_pos + 4, 7};
    req_rew[1] = {1, 0, 0, pfx_s + n_suf, 11};
    check_batch_parity(req_rew, 2, nullptr, "rewound_child2_plus_child1", true);

    // Step 6A: Solo fallback materialization via draft_slot(3)
    {
        std::vector<int32_t> t_ref(size_t(nd), 0), t_cow(size_t(nd), 0);
        std::vector<float> pr_ref(size_t(nd), 0.0f), pr_cow(size_t(nd), 0.0f);
        p::metal_df2_ring_cow_set_override(0);
        expect(d_ref.draft_slot(3, nullptr, 0, pfx_s + n_suf, 15, t_ref.data(), pr_ref.data(), err),
               "d_ref draft_slot(3)");
        p::metal_df2_ring_cow_set_override(1);
        expect(d_cow.draft_slot(3, nullptr, 0, pfx_s + n_suf, 15, t_cow.data(), pr_cow.data(), err),
               "d_cow draft_slot(3) solo materialize fallback");
        expect(d_cow.debug_slot_cow_use_count(3) == 0, "solo draft_slot(3) must materialize and detach CoW");
        expect(d_cow.debug_slot_cow_use_count(1) == 62, "after slot 3 materialize: remaining use_count == 62");
        for (int i = 0; i < nd; ++i) {
            if (t_cow[size_t(i)] != t_ref[size_t(i)] || std::fabs(pr_cow[size_t(i)] - pr_ref[size_t(i)]) > 2e-2f) {
                ++bad;
            }
        }
    }

    // Step 6B: Runtime flag-OFF fallback materialization via draft_batch on slot 4
    p::DFlash2Drafter::BatchSlotReq req_fb[1] = {{4, 0, 0, pfx_s + n_suf, 19}};
    check_batch_parity(req_fb, 1, nullptr, "flag_off_materialize_fallback", /*cow_flag_on=*/false);
    expect(d_cow.debug_slot_cow_use_count(4) == 0, "flag-OFF draft_batch must materialize slot 4");
    expect(d_cow.debug_slot_cow_use_count(1) == 61, "after slot 4 fallback: remaining use_count == 61");

    // Step 6C: Overwrite dirty CoW child slot 5 from pos0 == 0 without reset_slot() -> must detach AND bump epoch
    {
        p::metal_df2_ring_cow_set_override(1);
        expect(d_cow.context_slot(5, d_taps_mut.as(), 16, 0, err), "d_cow overwrite dirty slot 5 at pos0=0");
        expect(d_cow.debug_slot_cow_use_count(5) == 0, "pos0=0 write must detach CoW on slot 5");
        expect(d_cow.debug_slot_cow_use_count(1) == 60, "after slot 5 detach: remaining use_count == 60");
        p::metal_df2_ring_cow_set_override(0);
        d_ref.reset_slot(5);
        expect(d_ref.context_slot(5, d_taps_mut.as(), 16, 0, err), "d_ref clean slot 5 at pos0=0");
        p::DFlash2Drafter::BatchSlotReq req_s5_new[1] = {{5, 0, 0, 16, 21}};
        check_batch_parity(req_s5_new, 1, nullptr, "on_slot_write_pos0_fresh16", true);
        // Query at old suffix end (pfx_s + n_suf): stale private tags [4096..4100) must be invalid!
        p::DFlash2Drafter::BatchSlotReq req_s5_stale[1] = {{5, 0, 0, pfx_s + n_suf, 23}};
        check_batch_parity(req_s5_stale, 1, nullptr, "on_slot_write_pos0_stale_tags_invalidated", true);
    }

    // Step 6D: Truncate mutated CoW child slot 6 to exact fork boundary (pos == pfx_s) -> must restore priv_dirty=false & bump epoch
    {
        p::metal_df2_ring_cow_set_override(1);
        d_cow.reset_slot(63);
        expect(d_cow.debug_slot_cow_use_count(6) == 59, "before exact-boundary truncate: use_count == 59");
        d_cow.truncate_slot(6, pfx_s);
        expect(d_cow.debug_slot_cow_pfx_s(6) == pfx_s, "truncate_slot(6, pfx_s) keeps pfx_s");
        const uint64_t vram_before_refork = d_cow.vram_bytes();
        expect(d_cow.copy_slot(6, 63, err), "re-fork slot 6 -> 63 after exact-boundary truncate");
        expect(d_cow.vram_bytes() == vram_before_refork,
               "re-fork after exact-boundary truncate must take O(1) path (0 VRAM alloc)");
        expect(d_cow.debug_slot_cow_use_count(6) == 60, "re-fork slot 6 -> 63 restores use_count == 60");
        p::metal_df2_ring_cow_set_override(0);
        d_ref.reset_slot(6);
        expect(d_ref.context_slot(6, d_taps_pfx.as(), n_pfx, pfx_pos0, err), "d_ref rebuild clean prefix slot 6");
        p::DFlash2Drafter::BatchSlotReq req_tr[1] = {{6, 0, 0, pfx_s + n_suf, 25}};
        check_batch_parity(req_tr, 1, nullptr, "truncate_exact_pfx_s_stale_tags_invalidated", true);
    }

    // Step 6E: Invalid draft_launch(pos0 < 0) must not mutate CoW slot 0, then draft_slots() must materialize CoW slot 0
    {
        p::metal_df2_ring_cow_set_override(1);
        expect(d_cow.copy_slot(6, 0, err), "attach CoW prefix to slot 0");
        expect(d_cow.debug_slot_cow_use_count(0) == 61, "slot 0 holds shared CoW prefix (use_count == 61)");
        std::string bad_err;
        expect(!d_cow.draft_launch(nullptr, 0, -1, 5, bad_err), "draft_launch(pos0=-1) must fail");
        expect(d_cow.debug_slot_cow_use_count(0) == 61, "failed draft_launch must not mutate slot 0 CoW state");

        p::metal_df2_ring_cow_set_override(0);
        expect(d_ref.copy_slot(6, 0, err), "d_ref copy clean prefix slot 6 -> 0");
        std::vector<int32_t> t_ms_ref(size_t(nd), 0), t_ms_cow(size_t(nd), 0);
        std::vector<float> p_ms_ref(size_t(nd), 0.0f), p_ms_cow(size_t(nd), 0.0f);
        p::DFlash2Drafter::SlotDraftItem item_ref{};
        item_ref.slot = 0;
        item_ref.taps = d_taps_rew.as();
        item_ref.n_new = 4;
        item_ref.pos0 = pfx_s;
        item_ref.anchor = 29;
        item_ref.drafts = t_ms_ref.data();
        item_ref.probs = p_ms_ref.data();
        p::DFlash2Drafter::SlotDraftItem item_cow = item_ref;
        item_cow.drafts = t_ms_cow.data();
        item_cow.probs = p_ms_cow.data();

        p::metal_df2_attn_1pass_set_override(0);
        p::metal_df2_ring_cow_set_override(0);
        expect(d_ref.draft_slots(&item_ref, 1, nd, err), "d_ref draft_slots(slot 0)");
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);
        expect(d_cow.draft_slots(&item_cow, 1, nd, err), "d_cow draft_slots(CoW slot 0)");
        expect(d_cow.debug_slot_cow_use_count(0) == 0, "draft_slots must materialize CoW slot 0");
        expect(d_cow.debug_slot_cow_use_count(1) == 60, "after draft_slots(0): remaining use_count == 60");
        for (int i = 0; i < nd; ++i) {
            if (t_ms_cow[size_t(i)] != t_ms_ref[size_t(i)] ||
                std::fabs(p_ms_cow[size_t(i)] - p_ms_ref[size_t(i)]) > 2e-2f) {
                ++bad;
            }
        }
    }

    // Step 6F: CoW compatibility seams with copy_slot_many, save_slot_ring_host, and load_slot_ring_host
    {
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);

        // (1) copy_slot_many(src_empty=true) detaches stale CoW refs on destinations
        expect(d_cow.copy_slot_many(0, {60, 61, 62}, /*src_empty=*/true, err), "6F: copy_slot_many(src_empty=true)");
        expect(d_cow.debug_slot_cow_use_count(60) == 0 && d_cow.debug_slot_cow_use_count(61) == 0 &&
                   d_cow.debug_slot_cow_use_count(62) == 0,
               "6F: copy_slot_many(src_empty=true) detaches CoW on {60,61,62}");
        expect(d_cow.debug_slot_cow_use_count(1) == 57, "6F: use_count == 57 after detaching {60,61,62}");

        // (2) copy_slot_many(src_empty=false) from a lazy CoW slot takes O(1) zero-copy CoW path (0 VRAM alloc)
        const uint64_t vram_before_csm = d_cow.vram_bytes();
        expect(d_cow.copy_slot_many(8, {60, 61, 62}, /*src_empty=*/false, err),
               "6F: copy_slot_many from lazy CoW slot 8 -> {60,61,62}");
        expect(d_cow.vram_bytes() == vram_before_csm, "6F: copy_slot_many O(1) CoW fork allocates 0 B");
        expect(d_cow.debug_slot_cow_use_count(60) == 60 && d_cow.debug_slot_cow_pfx_s(62) == pfx_s,
               "6F: copy_slot_many restores use_count == 60 and pfx_s == 4096");
        expect(!d_cow.debug_slot_has_private_ring(60) && !d_cow.debug_slot_has_private_ring(61) &&
                   !d_cow.debug_slot_has_private_ring(62),
               "6F: copy_slot_many keeps {60,61,62} private rings unallocated");

        // (3) save_slot_ring_host performs a non-destructive read-only CoW host export on both a CoW+suffix
        //     slot (1) and a pure lazy CoW slot (60): 0 B GPU alloc, CoW refcount & lazy state preserved!
        const size_t host_ring_bytes = d_cow.slot_ring_bytes();
        expect(host_ring_bytes == one_ring_bytes && d_ref.slot_ring_bytes() == one_ring_bytes,
               "6F: slot_ring_bytes matches FP16 ring size");
        std::vector<uint8_t> buf_cow1(host_ring_bytes, 0), buf_ref1(host_ring_bytes, 0);
        std::vector<uint8_t> buf_cow60(host_ring_bytes, 0), buf_ref6(host_ring_bytes, 0);
        int32_t ep_cow1 = -1, ep_ref1 = -1, ep_cow60 = -1, ep_ref6 = -1;
        const uint64_t vram_before_save = d_cow.vram_bytes();
        expect(d_cow.save_slot_ring_host(1, buf_cow1.data(), ep_cow1, err),
               "6F: save_slot_ring_host(CoW+suffix slot 1)");
        expect(d_cow.vram_bytes() == vram_before_save,
               "6F: non-destructive save(slot 1) allocates 0 B VRAM");
        expect(d_cow.debug_slot_cow_use_count(1) == 60 && d_cow.debug_slot_cow_use_count(6) == 60,
               "6F: save(slot 1) preserves CoW sharing");
        expect(d_cow.save_slot_ring_host(60, buf_cow60.data(), ep_cow60, err),
               "6F: save_slot_ring_host(pure lazy CoW slot 60)");
        expect(d_cow.vram_bytes() == vram_before_save,
               "6F: non-destructive save(slot 60) allocates 0 B VRAM");
        expect(d_cow.debug_slot_cow_use_count(60) == 60 && d_cow.debug_slot_cow_use_count(6) == 60,
               "6F: save(slot 60) preserves CoW sharing");
        expect(!d_cow.debug_slot_has_private_ring(60),
               "6F: save(slot 60) keeps pure CoW slot lazy (no private ring allocated)");
        expect(d_ref.save_slot_ring_host(1, buf_ref1.data(), ep_ref1, err), "6F: d_ref save_slot_ring_host(slot 1)");
        expect(d_ref.save_slot_ring_host(6, buf_ref6.data(), ep_ref6, err), "6F: d_ref save_slot_ring_host(slot 6)");

        auto verify_host_ring = [&](const std::vector<uint8_t>& got, int32_t ep_got,
                                    const std::vector<uint8_t>& ref, int32_t ep_ref,
                                    int pos_lo, int pos_hi, const char* lbl) {
            constexpr int kR = p::DFlash2Drafter::kRing;
            const size_t kv_bytes = size_t(kR) * size_t(fx.NKV) * size_t(kHd) * sizeof(uint16_t);
            const size_t tag_off = size_t(fx.L) * 2u * kv_bytes;
            const uint64_t ep_got_hi = uint64_t(uint32_t(ep_got)) << 32;
            const uint64_t ep_ref_hi = uint64_t(uint32_t(ep_ref)) << 32;
            std::vector<uint8_t> in_range(size_t(kR), 0);
            int tag_mm = 0;
            int kv_mm = 0;
            for (int pos = pos_lo; pos < pos_hi; ++pos) {
                const int rs = pos % kR;
                in_range[size_t(rs)] = 1;
                int64_t tg_got = -1, tg_ref = -1;
                std::memcpy(&tg_got, got.data() + tag_off + size_t(rs) * sizeof(int64_t), sizeof(int64_t));
                std::memcpy(&tg_ref, ref.data() + tag_off + size_t(rs) * sizeof(int64_t), sizeof(int64_t));
                const int64_t exp_got = static_cast<int64_t>(ep_got_hi | (uint64_t(pos) & 0xFFFFFFFFULL));
                const int64_t exp_ref = static_cast<int64_t>(ep_ref_hi | (uint64_t(pos) & 0xFFFFFFFFULL));
                if (tg_got != exp_got || tg_ref != exp_ref) ++tag_mm;
                for (int l = 0; l < fx.L; ++l) {
                    const size_t k_base = size_t(l) * 2u * kv_bytes;
                    const size_t v_base = k_base + kv_bytes;
                    for (int kvh = 0; kvh < fx.NKV; ++kvh) {
                        const size_t row_b = (size_t(kvh) * size_t(kR) + size_t(rs)) * size_t(kHd) * sizeof(uint16_t);
                        for (int d = 0; d < kHd; ++d) {
                            uint16_t gk = 0, rk = 0, gv = 0, rv = 0;
                            const size_t eb = row_b + size_t(d) * sizeof(uint16_t);
                            std::memcpy(&gk, got.data() + k_base + eb, sizeof(uint16_t));
                            std::memcpy(&rk, ref.data() + k_base + eb, sizeof(uint16_t));
                            std::memcpy(&gv, got.data() + v_base + eb, sizeof(uint16_t));
                            std::memcpy(&rv, ref.data() + v_base + eb, sizeof(uint16_t));
                            if (std::fabs(ggml_fp16_to_fp32(gk) - ggml_fp16_to_fp32(rk)) > 1e-3f ||
                                std::fabs(ggml_fp16_to_fp32(gv) - ggml_fp16_to_fp32(rv)) > 1e-3f) {
                                ++kv_mm;
                            }
                        }
                    }
                }
            }
            for (int rs = 0; rs < kR; ++rs) {
                if (in_range[size_t(rs)]) continue;
                int64_t tg_got = -1;
                std::memcpy(&tg_got, got.data() + tag_off + size_t(rs) * sizeof(int64_t), sizeof(int64_t));
                if (tg_got != -1 && (static_cast<uint64_t>(tg_got) >> 32) == uint64_t(uint32_t(ep_got))) ++tag_mm;
            }
            if (tag_mm > 0 || kv_mm > 0) {
                std::printf("FAIL cow_lifecycle 6F %s: tag_mm=%d kv_mm=%d\n", lbl, tag_mm, kv_mm);
                bad += tag_mm + kv_mm;
            }
        };
        verify_host_ring(buf_cow1, ep_cow1, buf_ref1, ep_ref1, pfx_pos0, pfx_s + n_suf, "save_cow_suffix_slot1");
        verify_host_ring(buf_cow60, ep_cow60, buf_ref6, ep_ref6, pfx_pos0, pfx_s, "save_cow_lazy_slot60");

        // (4) load_slot_ring_host onto active CoW slot 61 detaches old CoW ref and reconstructs high_pos
        expect(d_cow.load_slot_ring_host(61, buf_cow1.data(), ep_cow1, err),
               "6F: load_slot_ring_host(slot 61) from saved prefix+suffix");
        expect(d_cow.debug_slot_cow_use_count(61) == 0 && d_cow.debug_slot_cow_use_count(6) == 59,
               "6F: load(slot 61) detaches old CoW ref");

        // (5) Subsequent CoW fork from loaded slot 61 via copy_slot_many(61 -> {62, 63})
        const uint64_t vram_before_loaded_fork = d_cow.vram_bytes();
        expect(d_cow.copy_slot_many(61, {62, 63}, /*src_empty=*/false, err),
               "6F: copy_slot_many from loaded slot 61 -> {62,63}");
        expect(d_cow.vram_bytes() - vram_before_loaded_fork == one_ring_bytes,
               "6F: fork from loaded slot allocates exactly 1 shared snapshot");
        expect(d_cow.debug_slot_cow_use_count(6) == 57,
               "6F: old CoW snapshot use_count drops to 57 after {62,63} re-fork");
        expect(d_cow.debug_slot_cow_use_count(61) == 3 && d_cow.debug_slot_cow_use_count(62) == 3 &&
                   d_cow.debug_slot_cow_use_count(63) == 3,
               "6F: loaded-slot CoW snapshot use_count == 3 across {61,62,63}");
        expect(d_cow.debug_slot_cow_pfx_s(62) == pfx_s + n_suf && d_cow.debug_slot_cow_pfx_s(63) == pfx_s + n_suf,
               "6F: loaded-slot CoW fork pfx_s == 4100 (prefix + suffix)");
        expect(!d_cow.debug_slot_has_private_ring(62) && !d_cow.debug_slot_has_private_ring(63),
               "6F: loaded-slot CoW children {62,63} remain lazy");

        // (6) Verify draft_batch parity on loaded + CoW-forked {61, 62, 63} against d_ref {1, 2, 3}
        p::metal_df2_attn_1pass_set_override(0);
        p::metal_df2_ring_cow_set_override(0);
        expect(d_ref.copy_slot_many(1, {2, 3}, /*src_empty=*/false, err), "6F: d_ref copy_slot_many(1 -> {2,3})");
        p::DFlash2Drafter::BatchSlotReq reqs_6f_ref[3] = {
            {1, 0, 0, pfx_s + n_suf, 31},
            {2, 0, 0, pfx_s + n_suf, 32},
            {3, 0, 0, pfx_s + n_suf, 33},
        };
        p::DFlash2Drafter::BatchSlotReq reqs_6f_cow[3] = {
            {61, 0, 0, pfx_s + n_suf, 31},
            {62, 0, 0, pfx_s + n_suf, 32},
            {63, 0, 0, pfx_s + n_suf, 33},
        };
        std::vector<int32_t> tok_6f_ref(size_t(3 * nd), 0), tok_6f_cow(size_t(3 * nd), 0);
        std::vector<float> p_6f_ref(size_t(3 * nd), 0.0f), p_6f_cow(size_t(3 * nd), 0.0f);
        expect(d_ref.draft_batch(nullptr, reqs_6f_ref, 3, tok_6f_ref.data(), p_6f_ref.data(), nd, err),
               "6F: d_ref draft_batch({1,2,3})");
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);
        expect(d_cow.draft_batch(nullptr, reqs_6f_cow, 3, tok_6f_cow.data(), p_6f_cow.data(), nd, err),
               "6F: d_cow draft_batch({61,62,63}) after load+CoW fork");
        int mm_6f = 0;
        for (size_t i = 0; i < tok_6f_ref.size(); ++i) {
            if (!std::isfinite(p_6f_cow[i]) || std::fabs(p_6f_cow[i] - p_6f_ref[i]) > 2e-2f ||
                tok_6f_cow[i] != tok_6f_ref[i]) {
                ++mm_6f;
            }
        }
        if (mm_6f > 0) {
            std::printf("FAIL cow_lifecycle 6F draft_batch parity: %d mismatches\n", mm_6f);
            bad += mm_6f;
        }

        // (7) Release the 2nd CoW snapshot via copy_slot_many(src_empty=true) so Step 7 tests the 1st snapshot
        const uint64_t vram_before_6f_release = d_cow.vram_bytes();
        expect(d_cow.copy_slot_many(0, {61, 62, 63}, /*src_empty=*/true, err),
               "6F: copy_slot_many(src_empty=true) releases 2nd CoW snapshot");
        expect(d_cow.debug_slot_cow_use_count(61) == 0 && d_cow.debug_slot_cow_use_count(62) == 0 &&
                   d_cow.debug_slot_cow_use_count(63) == 0,
               "6F: {61,62,63} detached after src_empty release");
        expect(vram_before_6f_release - d_cow.vram_bytes() == one_ring_bytes,
               "6F: releasing 2nd CoW snapshot frees exact one_ring_bytes VRAM");
    }

    // Step 7: Release ALL children -> verify refcount drops to 0 and snapshot VRAM is fully freed
    const uint64_t vram_before_final_release = d_cow.vram_bytes();
    for (int sl = 0; sl < 64; ++sl) {
        d_cow.reset_slot(sl);
    }
    for (int sl = 0; sl < 64; ++sl) {
        if (d_cow.debug_slot_cow_use_count(sl) != 0) {
            std::printf("FAIL cow_lifecycle: slot %d refcount != 0 after release\n", sl);
            ++bad;
            break;
        }
    }
    const uint64_t vram_after_final_release = d_cow.vram_bytes();
    expect(vram_before_final_release - vram_after_final_release == one_ring_bytes,
           "releasing all 64 children must free the shared snapshot ring VRAM (0 leak)");

    std::printf("test_cow_slot_lifecycle (64-way fork, mutate, rewind, materialize fallback, release): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Test 9: block_size=16 Adaptive 1-Pass / N-Chunk + 2-Segment CoW Parity
//   Geometry: n_blk=16, n_heads=32, n_kv=8, window=2048, ring=2048, is_causal=0
// ============================================================================

int test_attn_b16_adapt_and_cow_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;

    constexpr int ring_slots = 2048;
    constexpr int window = 2048;
    constexpr int n_heads = 32;
    constexpr int n_kv = 8;
    constexpr int B = 16;
    constexpr int is_causal = 0;
    constexpr int gqa = n_heads / n_kv;
    constexpr int q_tiles = gqa / 4;
    constexpr int n_tiles = n_kv * q_tiles;
    constexpr int HQ = n_heads * kHd;
    constexpr size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
    constexpr int max_reqs = 16;

    auto calc_err = [](const float* got, const float* ref, size_t n,
                       double& max_abs_out, double& cos_out, int& nonfin_out) {
        double ma = 0.0, dot = 0.0, g2 = 0.0, r2 = 0.0;
        int nf = 0;
        for (size_t i = 0; i < n; ++i) {
            const float gv = got[i];
            const float rv = ref[i];
            if (!std::isfinite(gv) || !std::isfinite(rv)) {
                ++nf;
                continue;
            }
            const double d = std::fabs(double(gv) - double(rv));
            ma = std::max(ma, d);
            dot += double(gv) * double(rv);
            g2 += double(gv) * double(gv);
            r2 += double(rv) * double(rv);
        }
        max_abs_out = ma;
        cos_out = (g2 > 0.0 && r2 > 0.0) ? (dot / (std::sqrt(g2) * std::sqrt(r2)))
                                         : ((g2 == 0.0 && r2 == 0.0) ? 1.0 : 0.0);
        nonfin_out = nf;
    };

    // ---- Part A: Non-CoW (use_cow=false), C in {1, 4, 8, 16}, n_chunks in {1, 2, 4, 8} ----
    double worst_ao = 0.0, worst_xh = 0.0, worst_q8 = 0.0;
    double min_cos_ao = 1.0, min_cos_xh = 1.0;
    int non_cow_cases = 0;
    {
        std::vector<std::unique_ptr<Buffer>> d_kr(max_reqs), d_vr(max_reqs), d_tg(max_reqs);
        std::vector<int> s_all(max_reqs), ep_all(max_reqs);
        const int s_pat[8] = {2048, 0, 17, 195, 1024, 2048, 3000, 4096};
        for (int r = 0; r < max_reqs; ++r) {
            auto h_kr = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
            auto h_vr = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
            s_all[size_t(r)] = s_pat[r % 8] + (r >= 8 ? r * 11 : 0);
            ep_all[size_t(r)] = 30 + r;
            std::vector<int64_t> h_tg(size_t(ring_slots), -1);
            const int sv = s_all[size_t(r)];
            const int fill_lo = std::max(0, sv - ring_slots);
            for (int pos = fill_lo; pos < sv; ++pos) {
                if ((pos % 29) == 13) continue;  // intentional stale slot
                h_tg[size_t(pos % ring_slots)] = (int64_t(ep_all[size_t(r)]) << 32) | int64_t(pos);
            }
            d_kr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_kr[size_t(r)]->put(h_kr.data(), ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)]->put(h_vr.data(), ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)]->put(h_tg.data(), size_t(ring_slots) * sizeof(int64_t));
        }

        auto h_q = rand_f32(size_t(max_reqs * B) * size_t(HQ), rng, -0.35f, 0.35f);
        auto h_kb = rand_f32(size_t(max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        auto h_vb = rand_f32(size_t(max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);

        std::vector<int32_t> h_meta(size_t(max_reqs) * 4u, 0);
        for (int r = 0; r < max_reqs; ++r) {
            h_meta[size_t(r * 4 + 1)] = s_all[size_t(r)];
            h_meta[size_t(r * 4 + 2)] = ep_all[size_t(r)];
        }
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

        const size_t part_per_req_33 = size_t(kMaxAttnChunks) * size_t(n_tiles) * 64u * 130u;
        const size_t part_per_req_8 = size_t(8) * size_t(n_tiles) * 64u * 130u;
        Buffer d_part_ref(size_t(max_reqs) * part_per_req_33 * sizeof(float));
        Buffer d_part_got(size_t(max_reqs) * part_per_req_8 * sizeof(float));
        const size_t ao_max = size_t(max_reqs * B) * size_t(HQ);
        Buffer d_ao_ref(ao_max * sizeof(float)), d_ao_got(ao_max * sizeof(float));
        Buffer d_xh_ref(ao_max * sizeof(uint16_t)), d_xh_got(ao_max * sizeof(uint16_t));
        Buffer d_xq_ref(ao_max), d_xq_got(ao_max);
        Buffer d_xd_ref((ao_max >> 5) * sizeof(float)), d_xd_got((ao_max >> 5) * sizeof(float));

        const void* krings[max_reqs]{};
        const void* vrings[max_reqs]{};
        const int64_t* tags[max_reqs]{};
        for (int r = 0; r < max_reqs; ++r) {
            krings[r] = d_kr[size_t(r)]->ptr;
            vrings[r] = d_vr[size_t(r)]->ptr;
            tags[r] = static_cast<const int64_t*>(d_tg[size_t(r)]->ptr);
        }

        for (int n_reqs : {1, 4, 8, 16}) {
            const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);
            // Baseline 33-chunk MPP reference
            p::metal_df2_batch_a10_mpp_set_override(1);
            p::metal_df2_b16_adapt_set_override(0);
            if (!md::df2_test_attn_batch_f16(
                    d_q.as(), krings, vrings, d_kb.as(), d_vb.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, size_t(n_reqs) * 16u, tags,
                    d_part_ref.as(), d_ao_ref.as(), d_xq_ref.ptr, d_xd_ref.as(), d_xh_ref.ptr,
                    n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                std::printf("FAIL b16_adapt ref(C=%d)\n", n_reqs);
                return 1;
            }
            ck(g::stream_synchronize(s));
            auto ref_ao = d_ao_ref.read<float>(ao_n);
            auto ref_xh_u16 = d_xh_ref.read<uint16_t>(ao_n);
            auto ref_xq = d_xq_ref.read<int8_t>(ao_n);
            auto ref_xd = d_xd_ref.read<float>(ao_n >> 5);
            std::vector<float> ref_xh(ao_n), ref_q8(ao_n);
            for (size_t i = 0; i < ao_n; ++i) {
                ref_xh[i] = ggml_fp16_to_fp32(ref_xh_u16[i]);
                ref_q8[i] = float(ref_xq[i]) * ref_xd[i >> 5];
            }

            for (int n_chunks : {1, 2, 4, 8}) {
                ck(g::memset_device(d_ao_got.ptr, 0xFF, ao_n * sizeof(float)));
                ck(g::memset_device(d_xh_got.ptr, 0xFF, ao_n * sizeof(uint16_t)));
                ck(g::memset_device(d_xq_got.ptr, 0x7F, ao_n));
                ck(g::memset_device(d_xd_got.ptr, 0xFF, (ao_n >> 5) * sizeof(float)));
                if (n_chunks > 1) {
                    ck(g::memset_device(d_part_got.ptr, 0xFF,
                                        size_t(n_reqs) * size_t(n_chunks) * size_t(n_tiles) * 64u * 130u * sizeof(float)));
                }

                p::metal_df2_b16_adapt_set_override(1);
                p::Df2BatchAttnAdaptArgs aa{};
                aa.q = d_q.ptr; aa.kblk = d_kb.ptr; aa.vblk = d_vb.ptr; aa.meta = d_meta.ptr;
                aa.part = (n_chunks == 1) ? nullptr : d_part_got.ptr;
                aa.ao_out = d_ao_got.ptr;
                aa.xq_out = d_xq_got.ptr;
                aa.xd_out = d_xd_got.ptr;
                aa.xh_out = d_xh_got.ptr;
                for (int r = 0; r < n_reqs; ++r) {
                    aa.kring[r] = krings[r]; aa.vring[r] = vrings[r]; aa.tag[r] = tags[r];
                }
                aa.ring_slots = ring_slots; aa.window = window; aa.n_heads = n_heads; aa.n_kv = n_kv;
                aa.q_tiles = q_tiles; aa.n_blk = B; aa.is_causal = is_causal; aa.n_spec = 0;
                aa.n_reqs = n_reqs; aa.meta_stride = 4; aa.s_off = 1; aa.ep_off = 2; aa.pfx_s_off = -1;
                aa.n_chunks = n_chunks;
                if (!p::metal_df2_batch_attn_adapt_try(aa, size_t(n_reqs) * 16u, false, s)) {
                    std::printf("FAIL b16_adapt launch(C=%d,chunks=%d)\n", n_reqs, n_chunks);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_ao = d_ao_got.read<float>(ao_n);
                auto got_xh_u16 = d_xh_got.read<uint16_t>(ao_n);
                auto got_xq = d_xq_got.read<int8_t>(ao_n);
                auto got_xd = d_xd_got.read<float>(ao_n >> 5);
                std::vector<float> got_xh(ao_n), got_q8(ao_n);
                for (size_t i = 0; i < ao_n; ++i) {
                    got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                    got_q8[i] = float(got_xq[i]) * got_xd[i >> 5];
                }

                double ma_ao = 0.0, cos_ao = 1.0; int nf_ao = 0;
                double ma_xh = 0.0, cos_xh = 1.0; int nf_xh = 0;
                double ma_xd = 0.0, cos_xd = 1.0; int nf_xd = 0;
                double ma_q8 = 0.0, cos_q8 = 1.0; int nf_q8 = 0;
                calc_err(got_ao.data(), ref_ao.data(), ao_n, ma_ao, cos_ao, nf_ao);
                calc_err(got_xh.data(), ref_xh.data(), ao_n, ma_xh, cos_xh, nf_xh);
                calc_err(got_xd.data(), ref_xd.data(), ao_n >> 5, ma_xd, cos_xd, nf_xd);
                calc_err(got_q8.data(), ref_q8.data(), ao_n, ma_q8, cos_q8, nf_q8);
                worst_ao = std::max(worst_ao, ma_ao);
                worst_xh = std::max(worst_xh, ma_xh);
                worst_q8 = std::max(worst_q8, ma_q8);
                min_cos_ao = std::min(min_cos_ao, cos_ao);
                min_cos_xh = std::min(min_cos_xh, cos_xh);
                ++non_cow_cases;
                if (nf_ao != 0 || nf_xh != 0 || nf_xd != 0 || nf_q8 != 0 ||
                    ma_ao > 1e-4 || cos_ao < 0.999999 ||
                    ma_xh > 1e-3 || cos_xh < 0.999999 ||
                    ma_xd > 1e-4 || ma_q8 > 1e-2 || cos_q8 < 0.9999) {
                    std::printf("FAIL b16_adapt(C=%d,chunks=%d): ao(nf=%d ma=%.3e cos=%.8f) "
                                "xh(nf=%d ma=%.3e cos=%.8f) xd(nf=%d ma=%.3e) q8(nf=%d ma=%.3e cos=%.8f)\n",
                                n_reqs, n_chunks, nf_ao, ma_ao, cos_ao,
                                nf_xh, ma_xh, cos_xh, nf_xd, ma_xd, nf_q8, ma_q8, cos_q8);
                    ++bad;
                }
            }
        }
    }

    // ---- Part B: 2-segment CoW (use_cow=true), C in {4, 8}, n_chunks in {1, 4} ----
    // Tests BOTH pure-CoW (all null private rings, s == pfx_s) AND mixed CoW (prefix + private suffix).
    int cow_cases = 0;
    {
        constexpr int cow_max_reqs = 8;
        constexpr int pfx_s_base = 2500;
        constexpr int pfx_epoch = 17;

        auto h_pfx_k = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
        auto h_pfx_v = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
        std::vector<int64_t> h_pfx_tag(size_t(ring_slots), -1);
        for (int pos = pfx_s_base - ring_slots; pos < pfx_s_base; ++pos) {
            h_pfx_tag[size_t(pos % ring_slots)] = (int64_t(pfx_epoch) << 32) | int64_t(pos);
        }
        Buffer d_pfx_k(ring_elems * sizeof(uint16_t)), d_pfx_v(ring_elems * sizeof(uint16_t));
        Buffer d_pfx_tag(size_t(ring_slots) * sizeof(int64_t));
        d_pfx_k.put(h_pfx_k.data(), ring_elems * sizeof(uint16_t));
        d_pfx_v.put(h_pfx_v.data(), ring_elems * sizeof(uint16_t));
        d_pfx_tag.put(h_pfx_tag.data(), size_t(ring_slots) * sizeof(int64_t));

        auto h_q = rand_f32(size_t(cow_max_reqs * B) * size_t(HQ), rng, -0.35f, 0.35f);
        auto h_kb = rand_f32(size_t(cow_max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        auto h_vb = rand_f32(size_t(cow_max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);

        const size_t part_per_req_33 = size_t(kMaxAttnChunks) * size_t(n_tiles) * 64u * 130u;
        const size_t part_per_req_4 = size_t(4) * size_t(n_tiles) * 64u * 130u;
        const size_t ao_max = size_t(cow_max_reqs * B) * size_t(HQ);
        Buffer d_part_ref(size_t(cow_max_reqs) * part_per_req_33 * sizeof(float));
        Buffer d_part_cow(size_t(cow_max_reqs) * part_per_req_4 * sizeof(float));
        Buffer d_ao_ref(ao_max * sizeof(float)), d_ao_cow(ao_max * sizeof(float));
        Buffer d_xh_ref(ao_max * sizeof(uint16_t)), d_xh_cow(ao_max * sizeof(uint16_t));
        Buffer d_xq_ref(ao_max), d_xq_cow(ao_max);
        Buffer d_xd_ref((ao_max >> 5) * sizeof(float)), d_xd_cow((ao_max >> 5) * sizeof(float));

        for (int cow_mode = 0; cow_mode < 2; ++cow_mode) {
            const bool pure_cow = (cow_mode == 0);
            std::vector<std::unique_ptr<Buffer>> d_priv_k(cow_max_reqs), d_priv_v(cow_max_reqs), d_priv_tag(cow_max_reqs);
            std::vector<std::unique_ptr<Buffer>> d_flat_k(cow_max_reqs), d_flat_v(cow_max_reqs), d_flat_tag(cow_max_reqs);
            std::vector<int> s_vec(cow_max_reqs), ep_vec(cow_max_reqs), pfx_s_vec(cow_max_reqs);
            std::vector<bool> has_priv(cow_max_reqs, !pure_cow);
            std::vector<bool> has_pfx(cow_max_reqs, true);

            for (int r = 0; r < cow_max_reqs; ++r) {
                ep_vec[size_t(r)] = 50 + cow_mode * 20 + r;
                pfx_s_vec[size_t(r)] = pfx_s_base;
                if (pure_cow) {
                    s_vec[size_t(r)] = pfx_s_base;
                    has_priv[size_t(r)] = false;
                } else {
                    if (r == 0) {
                        // Pure CoW request inside mixed batch (null private ring!)
                        s_vec[size_t(r)] = pfx_s_base;
                        has_priv[size_t(r)] = false;
                    } else if (r == cow_max_reqs - 1) {
                        // Rewound pfx_s + divergent suffix
                        pfx_s_vec[size_t(r)] = pfx_s_base - 120;
                        s_vec[size_t(r)] = pfx_s_base - 40;
                    } else {
                        // Prefix [0, pfx_s) + private suffix [pfx_s, s)
                        s_vec[size_t(r)] = pfx_s_base + r * 73;
                    }
                }

                const int cur_s = s_vec[size_t(r)];
                const int cur_pfx_s = pfx_s_vec[size_t(r)];
                const int cur_ep = ep_vec[size_t(r)];

                std::vector<uint16_t> priv_k(ring_elems, 0u), priv_v(ring_elems, 0u);
                std::vector<int64_t> priv_tag(size_t(ring_slots), -1);
                std::vector<uint16_t> flat_k(ring_elems, 0u), flat_v(ring_elems, 0u);
                std::vector<int64_t> flat_tag(size_t(ring_slots), -1);

                const int pfx_lo = std::max(0, pfx_s_base - ring_slots);
                for (int pos = pfx_lo; pos < cur_pfx_s; ++pos) {
                    const int sl = pos % ring_slots;
                    flat_tag[size_t(sl)] = (int64_t(cur_ep) << 32) | int64_t(pos);
                    for (int kvh = 0; kvh < n_kv; ++kvh) {
                        const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                        std::memcpy(flat_k.data() + off, h_pfx_k.data() + off, size_t(kHd) * sizeof(uint16_t));
                        std::memcpy(flat_v.data() + off, h_pfx_v.data() + off, size_t(kHd) * sizeof(uint16_t));
                    }
                }
                if (has_priv[size_t(r)]) {
                    const int suf_start = std::max(cur_pfx_s, cur_s - ring_slots);
                    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
                    for (int pos = suf_start; pos < cur_s; ++pos) {
                        const int sl = pos % ring_slots;
                        const int64_t tg = (int64_t(cur_ep) << 32) | int64_t(pos);
                        priv_tag[size_t(sl)] = tg;
                        flat_tag[size_t(sl)] = tg;
                        for (int kvh = 0; kvh < n_kv; ++kvh) {
                            const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                            for (int d = 0; d < kHd; ++d) {
                                const uint16_t kh = ggml_fp32_to_fp16(dist(rng));
                                const uint16_t vh = ggml_fp32_to_fp16(dist(rng));
                                priv_k[off + size_t(d)] = kh;
                                priv_v[off + size_t(d)] = vh;
                                flat_k[off + size_t(d)] = kh;
                                flat_v[off + size_t(d)] = vh;
                            }
                        }
                    }
                    d_priv_k[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_priv_v[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_priv_tag[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                    d_priv_k[size_t(r)]->put(priv_k.data(), ring_elems * sizeof(uint16_t));
                    d_priv_v[size_t(r)]->put(priv_v.data(), ring_elems * sizeof(uint16_t));
                    d_priv_tag[size_t(r)]->put(priv_tag.data(), size_t(ring_slots) * sizeof(int64_t));
                }

                d_flat_k[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_flat_v[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_flat_tag[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                d_flat_k[size_t(r)]->put(flat_k.data(), ring_elems * sizeof(uint16_t));
                d_flat_v[size_t(r)]->put(flat_v.data(), ring_elems * sizeof(uint16_t));
                d_flat_tag[size_t(r)]->put(flat_tag.data(), size_t(ring_slots) * sizeof(int64_t));
            }

            std::vector<int32_t> h_meta(size_t(cow_max_reqs) * 4u, 0);
            for (int r = 0; r < cow_max_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
                h_meta[size_t(r * 4 + 2)] = ep_vec[size_t(r)];
                h_meta[size_t(r * 4 + 3)] = pfx_s_vec[size_t(r)];
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            const void* flat_kr[cow_max_reqs]{};
            const void* flat_vr[cow_max_reqs]{};
            const int64_t* flat_tg[cow_max_reqs]{};
            for (int r = 0; r < cow_max_reqs; ++r) {
                flat_kr[r] = d_flat_k[size_t(r)]->ptr;
                flat_vr[r] = d_flat_v[size_t(r)]->ptr;
                flat_tg[r] = static_cast<const int64_t*>(d_flat_tag[size_t(r)]->ptr);
            }

            for (int n_reqs : {4, 8}) {
                const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);
                p::metal_df2_batch_a10_mpp_set_override(1);
                p::metal_df2_b16_adapt_set_override(0);
                p::metal_df2_ring_cow_set_override(0);
                if (!md::df2_test_attn_batch_f16(
                        d_q.as(), flat_kr, flat_vr, d_kb.as(), d_vb.as(),
                        static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, size_t(n_reqs) * 16u, flat_tg,
                        d_part_ref.as(), d_ao_ref.as(), d_xq_ref.ptr, d_xd_ref.as(), d_xh_ref.ptr,
                        n_reqs, ring_slots, window, n_heads, n_kv, B, is_causal, s)) {
                    std::printf("FAIL b16_cow ref(mode=%d,C=%d)\n", cow_mode, n_reqs);
                    return 1;
                }
                ck(g::stream_synchronize(s));
                auto ref_ao = d_ao_ref.read<float>(ao_n);
                auto ref_xh_u16 = d_xh_ref.read<uint16_t>(ao_n);
                auto ref_xq = d_xq_ref.read<int8_t>(ao_n);
                auto ref_xd = d_xd_ref.read<float>(ao_n >> 5);
                std::vector<float> ref_xh(ao_n), ref_q8(ao_n);
                for (size_t i = 0; i < ao_n; ++i) {
                    ref_xh[i] = ggml_fp16_to_fp32(ref_xh_u16[i]);
                    ref_q8[i] = float(ref_xq[i]) * ref_xd[i >> 5];
                }

                for (int n_chunks : {1, 4}) {
                    ck(g::memset_device(d_ao_cow.ptr, 0xFF, ao_n * sizeof(float)));
                    ck(g::memset_device(d_xh_cow.ptr, 0xFF, ao_n * sizeof(uint16_t)));
                    ck(g::memset_device(d_xq_cow.ptr, 0x7F, ao_n));
                    ck(g::memset_device(d_xd_cow.ptr, 0xFF, (ao_n >> 5) * sizeof(float)));
                    if (n_chunks > 1) {
                        ck(g::memset_device(d_part_cow.ptr, 0xFF,
                                            size_t(n_reqs) * size_t(n_chunks) * size_t(n_tiles) * 64u * 130u * sizeof(float)));
                    }

                    p::metal_df2_b16_adapt_set_override(1);
                    p::metal_df2_ring_cow_set_override(1);
                    p::Df2BatchAttnAdaptArgs ca{};
                    ca.q = d_q.ptr; ca.kblk = d_kb.ptr; ca.vblk = d_vb.ptr; ca.meta = d_meta.ptr;
                    ca.part = (n_chunks == 1) ? nullptr : d_part_cow.ptr;
                    ca.ao_out = d_ao_cow.ptr;
                    ca.xq_out = d_xq_cow.ptr;
                    ca.xd_out = d_xd_cow.ptr;
                    ca.xh_out = d_xh_cow.ptr;
                    for (int r = 0; r < n_reqs; ++r) {
                        if (has_priv[size_t(r)]) {
                            ca.kring[r] = d_priv_k[size_t(r)]->ptr;
                            ca.vring[r] = d_priv_v[size_t(r)]->ptr;
                            ca.tag[r] = d_priv_tag[size_t(r)]->ptr;
                        }
                        if (has_pfx[size_t(r)]) {
                            ca.pfx_kring[r] = d_pfx_k.ptr;
                            ca.pfx_vring[r] = d_pfx_v.ptr;
                            ca.pfx_tag[r] = d_pfx_tag.ptr;
                            ca.pfx_s[r] = 999999;  // verify dynamic meta pfx_s_off=3 wins
                            ca.pfx_epoch[r] = pfx_epoch;
                        }
                    }
                    ca.ring_slots = ring_slots; ca.window = window; ca.n_heads = n_heads; ca.n_kv = n_kv;
                    ca.q_tiles = q_tiles; ca.n_blk = B; ca.is_causal = is_causal; ca.n_spec = 0;
                    ca.n_reqs = n_reqs; ca.meta_stride = 4; ca.s_off = 1; ca.ep_off = 2; ca.pfx_s_off = 3;
                    ca.n_chunks = n_chunks;
                    if (!p::metal_df2_batch_attn_adapt_try(ca, size_t(n_reqs) * 16u, true, s)) {
                        std::printf("FAIL b16_cow launch(mode=%d,C=%d,chunks=%d)\n", cow_mode, n_reqs, n_chunks);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));

                    auto got_ao = d_ao_cow.read<float>(ao_n);
                    auto got_xh_u16 = d_xh_cow.read<uint16_t>(ao_n);
                    auto got_xq = d_xq_cow.read<int8_t>(ao_n);
                    auto got_xd = d_xd_cow.read<float>(ao_n >> 5);
                    std::vector<float> got_xh(ao_n), got_q8(ao_n);
                    for (size_t i = 0; i < ao_n; ++i) {
                        got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                        got_q8[i] = float(got_xq[i]) * got_xd[i >> 5];
                    }

                    double ma_ao = 0.0, cos_ao = 1.0; int nf_ao = 0;
                    double ma_xh = 0.0, cos_xh = 1.0; int nf_xh = 0;
                    double ma_xd = 0.0, cos_xd = 1.0; int nf_xd = 0;
                    double ma_q8 = 0.0, cos_q8 = 1.0; int nf_q8 = 0;
                    calc_err(got_ao.data(), ref_ao.data(), ao_n, ma_ao, cos_ao, nf_ao);
                    calc_err(got_xh.data(), ref_xh.data(), ao_n, ma_xh, cos_xh, nf_xh);
                    calc_err(got_xd.data(), ref_xd.data(), ao_n >> 5, ma_xd, cos_xd, nf_xd);
                    calc_err(got_q8.data(), ref_q8.data(), ao_n, ma_q8, cos_q8, nf_q8);
                    worst_ao = std::max(worst_ao, ma_ao);
                    worst_xh = std::max(worst_xh, ma_xh);
                    worst_q8 = std::max(worst_q8, ma_q8);
                    min_cos_ao = std::min(min_cos_ao, cos_ao);
                    min_cos_xh = std::min(min_cos_xh, cos_xh);
                    ++cow_cases;
                    if (nf_ao != 0 || nf_xh != 0 || nf_xd != 0 || nf_q8 != 0 ||
                        ma_ao > 1e-4 || cos_ao < 0.999999 ||
                        ma_xh > 1e-3 || cos_xh < 0.999999 ||
                        ma_xd > 1e-4 || ma_q8 > 1e-2 || cos_q8 < 0.9999) {
                        std::printf("FAIL b16_cow(mode=%s,C=%d,chunks=%d): ao(nf=%d ma=%.3e cos=%.8f) "
                                    "xh(nf=%d ma=%.3e cos=%.8f) xd(nf=%d ma=%.3e) q8(nf=%d ma=%.3e cos=%.8f)\n",
                                    pure_cow ? "pure" : "mixed", n_reqs, n_chunks,
                                    nf_ao, ma_ao, cos_ao, nf_xh, ma_xh, cos_xh,
                                    nf_xd, ma_xd, nf_q8, ma_q8, cos_q8);
                        ++bad;
                    }
                }
            }
        }
    }

    std::printf("test_attn_b16_adapt_and_cow_parity (%d non-CoW + %d CoW cases): %s "
                "(worst_ao=%.3e cos_ao=%.8f worst_xh=%.3e cos_xh=%.8f worst_q8=%.3e)\n",
                non_cow_cases, cow_cases, bad ? "FAIL" : "OK",
                worst_ao, min_cos_ao, worst_xh, min_cos_xh, worst_q8);
    return bad;
}

// ============================================================================
// Test 12: Adaptive Truncated Block (n_blk in {4, 6}) DirectOut + N-Chunk + CoW
//          Parity vs Exact CPU FP64 Reference + OOB Canary Check
// ============================================================================

int test_attn_b_eff_adapt_and_cow_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;

    constexpr int ring_slots = 2048;
    constexpr int window = 2048;
    constexpr int n_heads = 32;
    constexpr int n_kv = 8;
    constexpr int is_causal = 0;
    constexpr int gqa = n_heads / n_kv;
    constexpr int q_tiles = gqa / 4;
    constexpr int n_tiles = n_kv * q_tiles;
    constexpr int HQ = n_heads * kHd;
    constexpr size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
    constexpr int max_reqs = 8;
    constexpr size_t kCanaryAo = size_t(HQ);
    constexpr size_t kCanaryXd = size_t(HQ >> 5);
    constexpr size_t kCanaryPart = 1024u;
    constexpr uint32_t kCanaryU32 = 0xA5A55A5Au;
    constexpr uint16_t kCanaryU16 = 0xA55Au;
    constexpr int8_t   kCanaryI8  = int8_t(0x5A);

    auto calc_err = [](const float* got, const float* ref, size_t n,
                       double& max_abs_out, double& cos_out, int& nonfin_out) {
        double ma = 0.0, dot = 0.0, g2 = 0.0, r2 = 0.0;
        int nf = 0;
        for (size_t i = 0; i < n; ++i) {
            const float gv = got[i];
            const float rv = ref[i];
            if (!std::isfinite(gv) || !std::isfinite(rv)) {
                ++nf;
                continue;
            }
            const double d = std::fabs(double(gv) - double(rv));
            ma = std::max(ma, d);
            dot += double(gv) * double(rv);
            g2 += double(gv) * double(gv);
            r2 += double(rv) * double(rv);
        }
        max_abs_out = ma;
        cos_out = (g2 > 0.0 && r2 > 0.0) ? (dot / (std::sqrt(g2) * std::sqrt(r2)))
                                         : ((g2 == 0.0 && r2 == 0.0) ? 1.0 : 0.0);
        nonfin_out = nf;
    };

    double worst_ao = 0.0, worst_xh = 0.0, worst_q8 = 0.0;
    double min_cos_ao = 1.0, min_cos_xh = 1.0, min_cos_q8 = 1.0;
    int non_cow_cases = 0, cow_cases = 0;
    const std::vector<float> empty_spec;

    for (int B : {4, 6}) {
        const size_t ao_max = size_t(max_reqs * B) * size_t(HQ);
        const size_t xd_max = ao_max >> 5;
        const size_t part_max = size_t(max_reqs) * 4u * size_t(n_tiles) * 32u * 130u;

        auto h_q = rand_f32(ao_max, rng, -0.35f, 0.35f);
        auto h_kb = rand_f32(size_t(max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        auto h_vb = rand_f32(size_t(max_reqs * B) * size_t(n_kv * kHd), rng, -0.35f, 0.35f);
        Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);

        Buffer d_ao((ao_max + kCanaryAo) * sizeof(float));
        Buffer d_xh((ao_max + kCanaryAo) * sizeof(uint16_t));
        Buffer d_xq(ao_max + kCanaryAo);
        Buffer d_xd((xd_max + kCanaryXd) * sizeof(float));
        Buffer d_part((part_max + kCanaryPart) * sizeof(float));

        auto prepare_and_check = [&](const p::Df2BatchAttnAdaptArgs& base_a,
                                     size_t meta_bytes, bool use_cow,
                                     int n_reqs, int n_chunks,
                                     const std::vector<float>& ref_ao,
                                     const char* tag_lbl) {
            const size_t ao_n = size_t(n_reqs * B) * size_t(HQ);
            const size_t xd_n = ao_n >> 5;
            const size_t part_n = (n_chunks > 1)
                                      ? (size_t(n_reqs) * size_t(n_chunks) * size_t(n_tiles) * 32u * 130u)
                                      : 0u;

            // Poison active region with NaN/0x7F and stamp canary tails past [0, ao_n)
            std::vector<uint32_t> init_ao(ao_n + kCanaryAo, 0xFFFFFFFFu);
            std::fill(init_ao.begin() + static_cast<std::ptrdiff_t>(ao_n), init_ao.end(), kCanaryU32);
            d_ao.put(init_ao.data(), init_ao.size() * sizeof(uint32_t));

            std::vector<uint16_t> init_xh(ao_n + kCanaryAo, 0xFFFFu);
            std::fill(init_xh.begin() + static_cast<std::ptrdiff_t>(ao_n), init_xh.end(), kCanaryU16);
            d_xh.put(init_xh.data(), init_xh.size() * sizeof(uint16_t));

            std::vector<int8_t> init_xq(ao_n + kCanaryAo, int8_t(0x7F));
            std::fill(init_xq.begin() + static_cast<std::ptrdiff_t>(ao_n), init_xq.end(), kCanaryI8);
            d_xq.put(init_xq.data(), init_xq.size());

            std::vector<uint32_t> init_xd(xd_n + kCanaryXd, 0xFFFFFFFFu);
            std::fill(init_xd.begin() + static_cast<std::ptrdiff_t>(xd_n), init_xd.end(), kCanaryU32);
            d_xd.put(init_xd.data(), init_xd.size() * sizeof(uint32_t));

            if (n_chunks > 1) {
                std::vector<uint32_t> init_part(part_n + kCanaryPart, 0xFFFFFFFFu);
                std::fill(init_part.begin() + static_cast<std::ptrdiff_t>(part_n), init_part.end(), kCanaryU32);
                d_part.put(init_part.data(), init_part.size() * sizeof(uint32_t));
            }

            p::Df2BatchAttnAdaptArgs a = base_a;
            a.n_reqs = n_reqs;
            a.n_blk = B;
            a.n_chunks = n_chunks;
            a.part = (n_chunks > 1) ? d_part.ptr : nullptr;
            a.ao_out = d_ao.ptr;
            a.xh_out = d_xh.ptr;
            a.xq_out = d_xq.ptr;
            a.xd_out = d_xd.ptr;

            p::metal_df2_b16_adapt_set_override(1);
            p::metal_df2_ring_cow_set_override(use_cow ? 1 : 0);
            if (!p::metal_df2_batch_attn_adapt_try(a, meta_bytes, use_cow, s)) {
                std::printf("FAIL %s(B=%d,C=%d,chunks=%d): adapt_try returned false\n",
                            tag_lbl, B, n_reqs, n_chunks);
                ++bad;
                return;
            }
            ck(g::stream_synchronize(s));

            auto got_ao_u32 = d_ao.read<uint32_t>(ao_n + kCanaryAo);
            auto got_xh_u16 = d_xh.read<uint16_t>(ao_n + kCanaryAo);
            auto got_xq_i8  = d_xq.read<int8_t>(ao_n + kCanaryAo);
            auto got_xd_u32 = d_xd.read<uint32_t>(xd_n + kCanaryXd);

            int canary_bad = 0;
            for (size_t i = ao_n; i < ao_n + kCanaryAo; ++i) {
                if (got_ao_u32[i] != kCanaryU32) ++canary_bad;
                if (got_xh_u16[i] != kCanaryU16) ++canary_bad;
                if (got_xq_i8[i] != kCanaryI8) ++canary_bad;
            }
            for (size_t i = xd_n; i < xd_n + kCanaryXd; ++i) {
                if (got_xd_u32[i] != kCanaryU32) ++canary_bad;
            }
            if (n_chunks > 1) {
                auto got_part_u32 = d_part.read<uint32_t>(part_n + kCanaryPart);
                for (size_t i = part_n; i < part_n + kCanaryPart; ++i) {
                    if (got_part_u32[i] != kCanaryU32) ++canary_bad;
                }
            }

            std::vector<float> got_ao(ao_n), got_xh(ao_n), got_q8(ao_n);
            std::vector<float> got_xd(xd_n);
            std::memcpy(got_ao.data(), got_ao_u32.data(), ao_n * sizeof(float));
            std::memcpy(got_xd.data(), got_xd_u32.data(), xd_n * sizeof(float));
            for (size_t i = 0; i < ao_n; ++i) {
                got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                got_q8[i] = float(got_xq_i8[i]) * got_xd[i >> 5];
            }

            double ma_ao = 0.0, cos_ao = 1.0; int nf_ao = 0;
            double ma_xh = 0.0, cos_xh = 1.0; int nf_xh = 0;
            double ma_q8 = 0.0, cos_q8 = 1.0; int nf_q8 = 0;
            calc_err(got_ao.data(), ref_ao.data(), ao_n, ma_ao, cos_ao, nf_ao);
            calc_err(got_xh.data(), ref_ao.data(), ao_n, ma_xh, cos_xh, nf_xh);
            calc_err(got_q8.data(), ref_ao.data(), ao_n, ma_q8, cos_q8, nf_q8);

            worst_ao = std::max(worst_ao, ma_ao);
            worst_xh = std::max(worst_xh, ma_xh);
            worst_q8 = std::max(worst_q8, ma_q8);
            min_cos_ao = std::min(min_cos_ao, cos_ao);
            min_cos_xh = std::min(min_cos_xh, cos_xh);
            min_cos_q8 = std::min(min_cos_q8, cos_q8);

            if (use_cow) ++cow_cases;
            else ++non_cow_cases;

            if (canary_bad != 0 || nf_ao != 0 || nf_xh != 0 || nf_q8 != 0 ||
                cos_ao < 0.9999 || ma_ao > 5e-3 ||
                cos_xh < 0.9999 || ma_xh > 6e-3 ||
                cos_q8 < 0.9995 || ma_q8 > 2e-2) {
                std::printf("FAIL %s(B=%d,C=%d,chunks=%d): canary_bad=%d "
                            "ao(nf=%d ma=%.3e cos=%.8f) xh(nf=%d ma=%.3e cos=%.8f) "
                            "q8(nf=%d ma=%.3e cos=%.8f)\n",
                            tag_lbl, B, n_reqs, n_chunks, canary_bad,
                            nf_ao, ma_ao, cos_ao, nf_xh, ma_xh, cos_xh, nf_q8, ma_q8, cos_q8);
                ++bad;
            }
        };

        // ---- Part A: Non-CoW vs exact CPU FP64 reference ----
        {
            std::vector<std::vector<uint16_t>> h_kr(max_reqs), h_vr(max_reqs);
            std::vector<std::vector<int64_t>> h_tg(max_reqs);
            std::vector<std::unique_ptr<Buffer>> d_kr(max_reqs), d_vr(max_reqs), d_tg(max_reqs);
            const std::vector<int> s_vec = {0, 17, 64, 195, 513, 1024, 2048, 2500};
            std::vector<int> ep_vec(max_reqs);
            for (int r = 0; r < max_reqs; ++r) {
                h_kr[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
                h_vr[size_t(r)] = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
                ep_vec[size_t(r)] = 70 + B * 10 + r;
                h_tg[size_t(r)].assign(size_t(ring_slots), -1);
                const int sv = s_vec[size_t(r)];
                const int fill_lo = std::max(0, sv - ring_slots);
                for (int pos = fill_lo; pos < sv; ++pos) {
                    if ((pos % 31) == 7) continue;  // intentional stale slot
                    h_tg[size_t(r)][size_t(pos % ring_slots)] = (int64_t(ep_vec[size_t(r)]) << 32) | int64_t(pos);
                }
                d_kr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_vr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                d_kr[size_t(r)]->put(h_kr[size_t(r)].data(), ring_elems * sizeof(uint16_t));
                d_vr[size_t(r)]->put(h_vr[size_t(r)].data(), ring_elems * sizeof(uint16_t));
                d_tg[size_t(r)]->put(h_tg[size_t(r)].data(), size_t(ring_slots) * sizeof(int64_t));
            }
            std::vector<float> ref_part, ref_ao;
            cpu_ref_batch_attn_part(h_q, h_kr, h_vr, h_tg, h_kb, h_vb, empty_spec, empty_spec,
                                    s_vec.data(), ep_vec.data(), max_reqs, ring_slots, window,
                                    n_heads, n_kv, B, is_causal, 0, ref_part, ref_ao);

            std::vector<int32_t> h_meta(size_t(max_reqs) * 4u, 0);
            for (int r = 0; r < max_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
                h_meta[size_t(r * 4 + 2)] = ep_vec[size_t(r)];
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            p::Df2BatchAttnAdaptArgs aa{};
            aa.q = d_q.ptr; aa.kblk = d_kb.ptr; aa.vblk = d_vb.ptr; aa.meta = d_meta.ptr;
            for (int r = 0; r < max_reqs; ++r) {
                aa.kring[r] = d_kr[size_t(r)]->ptr;
                aa.vring[r] = d_vr[size_t(r)]->ptr;
                aa.tag[r]   = d_tg[size_t(r)]->ptr;
            }
            aa.ring_slots = ring_slots; aa.window = window; aa.n_heads = n_heads; aa.n_kv = n_kv;
            aa.q_tiles = q_tiles; aa.is_causal = is_causal; aa.n_spec = 0;
            aa.meta_stride = 4; aa.s_off = 1; aa.ep_off = 2; aa.pfx_s_off = -1;

            for (int n_reqs : {4, 8}) {
                for (int n_chunks : {1, 4}) {
                    prepare_and_check(aa, size_t(n_reqs) * 16u, false, n_reqs, n_chunks, ref_ao, "beff_nocow");
                }
            }
        }

        // ---- Part B: 2-Segment CoW (pure-CoW + mixed) vs exact CPU FP64 reference ----
        {
            constexpr int pfx_s_base = 2300;
            constexpr int pfx_epoch = 23;
            auto h_pfx_k = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
            auto h_pfx_v = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.35f, 0.35f));
            std::vector<int64_t> h_pfx_tag(size_t(ring_slots), -1);
            for (int pos = pfx_s_base - ring_slots; pos < pfx_s_base; ++pos) {
                h_pfx_tag[size_t(pos % ring_slots)] = (int64_t(pfx_epoch) << 32) | int64_t(pos);
            }
            Buffer d_pfx_k(ring_elems * sizeof(uint16_t)), d_pfx_v(ring_elems * sizeof(uint16_t));
            Buffer d_pfx_tag(size_t(ring_slots) * sizeof(int64_t));
            d_pfx_k.put(h_pfx_k.data(), ring_elems * sizeof(uint16_t));
            d_pfx_v.put(h_pfx_v.data(), ring_elems * sizeof(uint16_t));
            d_pfx_tag.put(h_pfx_tag.data(), size_t(ring_slots) * sizeof(int64_t));

            for (int cow_mode = 0; cow_mode < 2; ++cow_mode) {
                const bool pure_cow = (cow_mode == 0);
                std::vector<std::vector<uint16_t>> flat_k(max_reqs), flat_v(max_reqs);
                std::vector<std::vector<int64_t>> flat_tg(max_reqs);
                std::vector<std::unique_ptr<Buffer>> d_priv_k(max_reqs), d_priv_v(max_reqs), d_priv_tg(max_reqs);
                std::vector<int> s_vec(max_reqs), ep_vec(max_reqs), pfx_s_vec(max_reqs);
                std::vector<bool> has_priv(max_reqs, !pure_cow);

                for (int r = 0; r < max_reqs; ++r) {
                    ep_vec[size_t(r)] = 90 + cow_mode * 16 + r;
                    pfx_s_vec[size_t(r)] = pfx_s_base;
                    if (pure_cow || r == 0) {
                        s_vec[size_t(r)] = pfx_s_base;
                        has_priv[size_t(r)] = false;
                    } else if (r == max_reqs - 1) {
                        pfx_s_vec[size_t(r)] = pfx_s_base - 96;
                        s_vec[size_t(r)] = pfx_s_base - 24;
                    } else {
                        s_vec[size_t(r)] = pfx_s_base + r * 53;
                    }
                    const int cur_s = s_vec[size_t(r)];
                    const int cur_pfx_s = pfx_s_vec[size_t(r)];
                    const int cur_ep = ep_vec[size_t(r)];

                    flat_k[size_t(r)].assign(ring_elems, 0u);
                    flat_v[size_t(r)].assign(ring_elems, 0u);
                    flat_tg[size_t(r)].assign(size_t(ring_slots), -1);
                    std::vector<uint16_t> priv_k(ring_elems, 0u), priv_v(ring_elems, 0u);
                    std::vector<int64_t> priv_tg(size_t(ring_slots), -1);

                    const int pfx_lo = std::max(0, pfx_s_base - ring_slots);
                    for (int pos = pfx_lo; pos < cur_pfx_s; ++pos) {
                        const int sl = pos % ring_slots;
                        flat_tg[size_t(r)][size_t(sl)] = (int64_t(cur_ep) << 32) | int64_t(pos);
                        for (int kvh = 0; kvh < n_kv; ++kvh) {
                            const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                            std::memcpy(flat_k[size_t(r)].data() + off, h_pfx_k.data() + off, size_t(kHd) * sizeof(uint16_t));
                            std::memcpy(flat_v[size_t(r)].data() + off, h_pfx_v.data() + off, size_t(kHd) * sizeof(uint16_t));
                        }
                    }
                    if (has_priv[size_t(r)]) {
                        const int suf_start = std::max(cur_pfx_s, cur_s - ring_slots);
                        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
                        for (int pos = suf_start; pos < cur_s; ++pos) {
                            const int sl = pos % ring_slots;
                            const int64_t tg = (int64_t(cur_ep) << 32) | int64_t(pos);
                            priv_tg[size_t(sl)] = tg;
                            flat_tg[size_t(r)][size_t(sl)] = tg;
                            for (int kvh = 0; kvh < n_kv; ++kvh) {
                                const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(sl)) * size_t(kHd);
                                for (int d = 0; d < kHd; ++d) {
                                    const uint16_t kh = ggml_fp32_to_fp16(dist(rng));
                                    const uint16_t vh = ggml_fp32_to_fp16(dist(rng));
                                    priv_k[off + size_t(d)] = kh;
                                    priv_v[off + size_t(d)] = vh;
                                    flat_k[size_t(r)][off + size_t(d)] = kh;
                                    flat_v[size_t(r)][off + size_t(d)] = vh;
                                }
                            }
                        }
                        d_priv_k[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                        d_priv_v[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                        d_priv_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                        d_priv_k[size_t(r)]->put(priv_k.data(), ring_elems * sizeof(uint16_t));
                        d_priv_v[size_t(r)]->put(priv_v.data(), ring_elems * sizeof(uint16_t));
                        d_priv_tg[size_t(r)]->put(priv_tg.data(), size_t(ring_slots) * sizeof(int64_t));
                    }
                }

                std::vector<float> ref_part, ref_ao;
                cpu_ref_batch_attn_part(h_q, flat_k, flat_v, flat_tg, h_kb, h_vb, empty_spec, empty_spec,
                                        s_vec.data(), ep_vec.data(), max_reqs, ring_slots, window,
                                        n_heads, n_kv, B, is_causal, 0, ref_part, ref_ao);

                std::vector<int32_t> h_meta(size_t(max_reqs) * 4u, 0);
                for (int r = 0; r < max_reqs; ++r) {
                    h_meta[size_t(r * 4 + 1)] = s_vec[size_t(r)];
                    h_meta[size_t(r * 4 + 2)] = ep_vec[size_t(r)];
                    h_meta[size_t(r * 4 + 3)] = pfx_s_vec[size_t(r)];
                }
                Buffer d_meta(h_meta.size() * sizeof(int32_t));
                d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

                p::Df2BatchAttnAdaptArgs ca{};
                ca.q = d_q.ptr; ca.kblk = d_kb.ptr; ca.vblk = d_vb.ptr; ca.meta = d_meta.ptr;
                for (int r = 0; r < max_reqs; ++r) {
                    if (has_priv[size_t(r)]) {
                        ca.kring[r] = d_priv_k[size_t(r)]->ptr;
                        ca.vring[r] = d_priv_v[size_t(r)]->ptr;
                        ca.tag[r]   = d_priv_tg[size_t(r)]->ptr;
                    }
                    ca.pfx_kring[r] = d_pfx_k.ptr;
                    ca.pfx_vring[r] = d_pfx_v.ptr;
                    ca.pfx_tag[r]   = d_pfx_tag.ptr;
                    ca.pfx_s[r]     = 999999;  // dynamic pfx_s_off=3 must win
                    ca.pfx_epoch[r] = pfx_epoch;
                }
                ca.ring_slots = ring_slots; ca.window = window; ca.n_heads = n_heads; ca.n_kv = n_kv;
                ca.q_tiles = q_tiles; ca.is_causal = is_causal; ca.n_spec = 0;
                ca.meta_stride = 4; ca.s_off = 1; ca.ep_off = 2; ca.pfx_s_off = 3;

                for (int n_reqs : {4, 8}) {
                    for (int n_chunks : {1, 4}) {
                        prepare_and_check(ca, size_t(n_reqs) * 16u, true, n_reqs, n_chunks, ref_ao,
                                          pure_cow ? "beff_cow_pure" : "beff_cow_mixed");
                    }
                }
            }
        }
    }

    std::printf("test_attn_b_eff_adapt_and_cow_parity (%d non-CoW + %d CoW cases, OOB canary verified): %s "
                "(worst_ao=%.3e cos_ao=%.8f worst_xh=%.3e cos_xh=%.8f worst_q8=%.3e cos_q8=%.8f)\n",
                non_cow_cases, cow_cases, bad ? "FAIL" : "OK",
                worst_ao, min_cos_ao, worst_xh, min_cos_xh, worst_q8, min_cos_q8);
    return bad;
}

// ============================================================================
// Test 11: Zero-VRAM Live-Rewind (`rewind_slot`) & Non-Destructive CoW Host Snapshot
//   1) Non-CoW rewind_slot(0, pos) preserves [pos - actual_warm, pos) bit-exact vs fresh context,
//      wipes >= pos tags, and handles delta >= keep, pos == 0, and invalid args.
//   2) CoW rewind_slot(slot, pos <= pfx_s) clamps slot's pfx_s WITHOUT mutating sibling CoW slot
//      and WITHOUT allocating a private ring (0 B VRAM), plus clears priv_dirty if previously dirty.
//   3) CoW rewind_slot(slot, pos > pfx_s) preserves prefix + [pfx_s, pos) and wipes >= pos private tail.
//   4) Non-destructive CoW save_slot_ring_host on clean, clamped-clean, and dirty (ring-wrapped) CoW slots:
//      preserves CoW refcount, keeps clean slot lazy, allocates 0 B VRAM, and load_slot_ring_host
//      round-trip drafts bit-exact vs original slot.
// ============================================================================

int test_rewind_slot_and_cow_save_parity(std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    ScopedEnv env_attn_batch("STRATA_METAL_DF2_ATTN_BATCH", "1");
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL rewind_cow_save: %s\n", msg);
            ++bad;
        }
    };

    TinyBatchDf2Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int nd = fx.B - 1;
    constexpr int kR = p::DFlash2Drafter::kRing;
    const int64_t keep = kR;

    auto h_taps_a = rand_f32(size_t(140) * size_t(TAP_N), rng, -0.5f, 0.5f);
    auto h_taps_b = rand_f32(size_t(48) * size_t(TAP_N), rng, -0.45f, 0.45f);
    auto h_taps_c = rand_f32(size_t(32) * size_t(TAP_N), rng, -0.4f, 0.4f);
    Buffer d_taps_a(h_taps_a), d_taps_b(h_taps_b), d_taps_c(h_taps_c);
    Buffer d_embed(fx.embed), d_head(fx.head);

    md::df2_kv_fp16_set_override(1);
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    p::metal_df2_batch_a10_mpp_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);
    p::metal_df2_large_m_set_override(0);
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    p::DFlash2Drafter::LoadOptions opt;
    opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
    opt.target_n_layer = 4;

    p::DFlash2Drafter d_ref, d_test;
    std::string err;
    for (p::DFlash2Drafter* dr : {&d_ref, &d_test}) {
        if (!dr->load(fx.dir.string(), 0, err, opt) ||
            !dr->bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
            !dr->bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
            std::printf("FAIL rewind_cow_save setup: %s\n", err.c_str());
            return 1;
        }
    }

    auto assert_draft_slot_exact = [&](p::DFlash2Drafter& got_dr, int got_slot,
                                       p::DFlash2Drafter& ref_dr, int ref_slot,
                                       int64_t pos, int32_t anchor, const char* lbl) {
        std::vector<int32_t> t_got(size_t(nd), 0), t_ref(size_t(nd), 0);
        std::vector<float> p_got(size_t(nd), 0.0f), p_ref(size_t(nd), 0.0f);
        std::string e1, e2;
        if (!got_dr.draft_slot(got_slot, nullptr, 0, pos, anchor, t_got.data(), p_got.data(), e1) ||
            !ref_dr.draft_slot(ref_slot, nullptr, 0, pos, anchor, t_ref.data(), p_ref.data(), e2)) {
            std::printf("FAIL rewind_cow_save %s draft_slot: %s / %s\n", lbl, e1.c_str(), e2.c_str());
            ++bad;
            return;
        }
        for (int i = 0; i < nd; ++i) {
            if (t_got[size_t(i)] != t_ref[size_t(i)] ||
                !std::isfinite(p_got[size_t(i)]) ||
                std::fabs(p_got[size_t(i)] - p_ref[size_t(i)]) > 1e-4f) {
                std::printf("FAIL rewind_cow_save %s mismatch[%d]: got=(%d,%.5f) ref=(%d,%.5f)\n",
                            lbl, i, t_got[size_t(i)], p_got[size_t(i)], t_ref[size_t(i)], p_ref[size_t(i)]);
                ++bad;
                break;
            }
        }
    };

    auto assert_batch_single_exact = [&](p::DFlash2Drafter& got_dr, int got_slot,
                                         p::DFlash2Drafter& ref_dr, int ref_slot,
                                         int64_t pos, int32_t anchor, const char* lbl) {
        std::vector<int32_t> t_got(size_t(nd), 0), t_ref(size_t(nd), 0);
        std::vector<float> p_got(size_t(nd), 0.0f), p_ref(size_t(nd), 0.0f);
        p::DFlash2Drafter::BatchSlotReq r_got = {got_slot, 0, 0, pos, anchor};
        p::DFlash2Drafter::BatchSlotReq r_ref = {ref_slot, 0, 0, pos, anchor};
        std::string e1, e2;
        if (!got_dr.draft_batch(nullptr, &r_got, 1, t_got.data(), p_got.data(), nd, e1) ||
            !ref_dr.draft_batch(nullptr, &r_ref, 1, t_ref.data(), p_ref.data(), nd, e2)) {
            std::printf("FAIL rewind_cow_save %s draft_batch: %s / %s\n", lbl, e1.c_str(), e2.c_str());
            ++bad;
            return;
        }
        for (int i = 0; i < nd; ++i) {
            if (t_got[size_t(i)] != t_ref[size_t(i)] ||
                !std::isfinite(p_got[size_t(i)]) ||
                std::fabs(p_got[size_t(i)] - p_ref[size_t(i)]) > 2e-2f) {
                std::printf("FAIL rewind_cow_save %s batch mismatch[%d]: got=(%d,%.5f) ref=(%d,%.5f)\n",
                            lbl, i, t_got[size_t(i)], p_got[size_t(i)], t_ref[size_t(i)], p_ref[size_t(i)]);
                ++bad;
                break;
            }
        }
    };

    const size_t ring_bytes = d_test.slot_ring_bytes();
    const size_t tag_bytes = size_t(kR) * sizeof(int64_t);
    const size_t tag_off = ring_bytes - tag_bytes;

    // ------------------------------------------------------------------------
    // Subtest 1: Non-CoW rewind_slot(0, pos) — wrap-around, tag wipe, delta >= keep, pos == 0, bad args
    // ------------------------------------------------------------------------
    {
        const int64_t pos0 = 2000;  // [2000..2140) crosses ring wrap at 2048
        const int64_t synced = pos0 + 140;
        const int64_t rew_pos = pos0 + 100;  // keep [2000..2100), wipe [2100..2140)
        d_test.reset_slot(0);
        d_ref.reset_slot(0);
        expect(d_test.context(d_taps_a.as(), 140, pos0, err), "T1: context d_test [2000..2140)");
        expect(d_ref.context(d_taps_a.as(), 100, pos0, err), "T1: context d_ref [2000..2100)");

        int64_t actual_warm = -1;
        const uint64_t vram_before = d_test.vram_bytes();
        expect(d_test.rewind_slot(0, rew_pos, synced, keep, actual_warm, err), "T1: rewind_slot(0, 2100)");
        expect(d_test.vram_bytes() == vram_before, "T1: non-CoW rewind allocates 0 B VRAM");
        expect(actual_warm == 100, "T1: non-CoW rewind actual_warm == 100");
        assert_draft_slot_exact(d_test, 0, d_ref, 0, rew_pos, 11, "T1_non_cow_rewound");

        // Verify trailing tags [2100..2140) are wiped to -1 in the saved host ring.
        std::vector<uint8_t> snap(ring_bytes, 0);
        int32_t ep = -1;
        expect(d_test.save_slot_ring_host(0, snap.data(), ep, err), "T1: save_slot_ring_host(0)");
        const uint64_t ep_hi = uint64_t(uint32_t(ep)) << 32;
        int bad_tags = 0;
        for (int64_t p = rew_pos; p < synced; ++p) {
            int64_t raw = 0;
            std::memcpy(&raw, snap.data() + tag_off + size_t(p % kR) * sizeof(int64_t), sizeof(int64_t));
            if (raw != -1) ++bad_tags;
        }
        for (int64_t p = pos0; p < rew_pos; ++p) {
            int64_t raw = 0;
            std::memcpy(&raw, snap.data() + tag_off + size_t(p % kR) * sizeof(int64_t), sizeof(int64_t));
            const int64_t exp_t = static_cast<int64_t>(ep_hi | (uint64_t(p) & 0xFFFFFFFFULL));
            if (raw != exp_t) ++bad_tags;
        }
        expect(bad_tags == 0, "T1: non-CoW rewind preserved [2000..2100) and wiped [2100..2140)");

        // Query at old synced position (2140): stale [2100..2140) are wiped so matches d_ref at 2140 too.
        assert_draft_slot_exact(d_test, 0, d_ref, 0, synced, 13, "T1_non_cow_stale_tail_wiped");

        // delta >= keep case: rewind with keep=64 when synced=2100, rew=2030 (delta=70 >= 64) still sanitizes to [2030-30, 2030)
        // and when rew_pos = 1990 (< pos0=2000), actual_warm == 0 and all tags wiped!
        int64_t warm_empty = -1;
        expect(d_test.rewind_slot(0, 1990, rew_pos, keep, warm_empty, err), "T1: rewind before pos0 -> actual_warm=0");
        expect(warm_empty == 0, "T1: rewind before valid suffix yields actual_warm == 0");

        // pos == 0 resets cleanly.
        expect(d_test.context(d_taps_a.as(), 40, 0, err), "T1: refill [0..40)");
        int64_t warm_zero = -1;
        expect(d_test.rewind_slot(0, 0, 40, keep, warm_zero, err), "T1: rewind_slot(pos=0)");
        expect(warm_zero == 0, "T1: rewind_slot(pos=0) actual_warm == 0");

        // Invalid args rejected cleanly with actual_warm_out == 0.
        int64_t warm_bad = 77;
        std::string berr;
        expect(!d_test.rewind_slot(0, -1, 10, keep, warm_bad, berr) && warm_bad == 0, "T1: reject pos < 0");
        expect(!d_test.rewind_slot(0, 50, 40, keep, warm_bad, berr) && warm_bad == 0, "T1: reject synced < pos");
        expect(!d_test.rewind_slot(0, 10, 20, 0, warm_bad, berr) && warm_bad == 0, "T1: reject keep <= 0");
        expect(!d_test.rewind_slot(99, 10, 20, keep, warm_bad, berr) && warm_bad == 0, "T1: reject bad slot");
        expect(!d_test.rewind_slot(5, 10, 20, keep, warm_bad, berr) && warm_bad == 0, "T1: reject unallocated extra slot");
    }

    // ------------------------------------------------------------------------
    // Subtest 2 & 3 & 4: CoW rewind (pos <= pfx_s AND pos > pfx_s) + Non-Destructive CoW save_slot_ring_host
    // ------------------------------------------------------------------------
    {
        const int64_t pfx_pos0 = 2000;  // [2000..2100) wraps past kRing=2048
        const int64_t n_pfx = 100;
        const int64_t pfx_s = pfx_pos0 + n_pfx;  // 2100

        d_test.reset_slot(0);
        d_test.reset_slot(1);
        d_test.reset_slot(2);
        d_test.reset_slot(3);
        d_test.reset_slot(4);
        d_ref.reset_slot(0);

        expect(d_test.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T2: context slot 0 [2000..2100)");
        expect(d_test.copy_slot_many(0, {1, 2, 3, 4}, /*src_empty=*/false, err), "T2: CoW fork 0 -> {1,2,3,4}");
        expect(d_test.debug_slot_cow_use_count(0) == 5 && d_test.debug_slot_cow_use_count(1) == 5,
               "T2: 5-way CoW refcount == 5");
        expect(!d_test.debug_slot_has_private_ring(1) && !d_test.debug_slot_has_private_ring(2) &&
                   !d_test.debug_slot_has_private_ring(3) && !d_test.debug_slot_has_private_ring(4),
               "T2: forked children start lazy with 0 private rings");

        // Subtest 2A: Clean CoW slot 1 rewinds to pos = 2080 <= pfx_s (2100)
        //   - 0 B VRAM allocated, slot 1 stays lazy, sibling slot 2 keeps pfx_s=2100 and drafts bit-exact!
        const uint64_t vram_t2 = d_test.vram_bytes();
        int64_t warm_s1 = -1;
        expect(d_test.rewind_slot(1, 2080, pfx_s, keep, warm_s1, err), "T2A: CoW rewind slot 1 -> 2080");
        expect(warm_s1 == 80, "T2A: CoW rewind slot 1 actual_warm == 80");
        expect(d_test.vram_bytes() == vram_t2, "T2A: CoW rewind allocates 0 B VRAM");
        expect(!d_test.debug_slot_has_private_ring(1), "T2A: clean CoW slot 1 stays lazy after rewind");
        expect(d_test.debug_slot_cow_use_count(1) == 5 && d_test.debug_slot_cow_use_count(2) == 5,
               "T2A: CoW refcount preserved == 5");
        expect(d_test.debug_slot_cow_pfx_s(1) == 2080 && d_test.debug_slot_cow_pfx_s(2) == 2100,
               "T2A: slot 1 pfx_s clamped to 2080 while sibling slot 2 stays 2100");

        // Verify slot 1 drafts bit-exact at 2080 vs fresh ref [2000..2080)
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), 80, pfx_pos0, err), "T2A: d_ref [2000..2080)");
        assert_batch_single_exact(d_test, 1, d_ref, 0, 2080, 17, "T2A_cow_rewound_slot1_at_2080");

        // Verify sibling slot 2 STILL drafts bit-exact at full prefix 2100 (pfx->tag NEVER mutated!)
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T2A: d_ref [2000..2100)");
        assert_batch_single_exact(d_test, 2, d_ref, 0, 2100, 19, "T2A_sibling_slot2_untouched_at_2100");

        // Subtest 2B: Dirty CoW slot 3 writes [2100..2124) then rewinds back into prefix at 2070 <= pfx_s
        expect(d_test.context_slot(3, d_taps_b.as(), 24, pfx_s, err), "T2B: write private tail [2100..2124) on slot 3");
        int64_t warm_s3 = -1;
        expect(d_test.rewind_slot(3, 2070, pfx_s + 24, keep, warm_s3, err), "T2B: dirty CoW rewind slot 3 -> 2070");
        expect(warm_s3 == 70, "T2B: dirty CoW rewind slot 3 actual_warm == 70");
        expect(d_test.debug_slot_cow_pfx_s(3) == 2070 && d_test.debug_slot_cow_use_count(3) == 5,
               "T2B: slot 3 pfx_s==2070 and CoW preserved");
        // Verify slot 3 matches fresh [2000..2070) BOTH at 2070 and when queried at old 2124 (private epoch bumped!)
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), 70, pfx_pos0, err), "T2B: d_ref [2000..2070)");
        assert_batch_single_exact(d_test, 3, d_ref, 0, 2070, 23, "T2B_dirty_cow_rewound_to_2070");
        assert_batch_single_exact(d_test, 3, d_ref, 0, pfx_s + 24, 25, "T2B_dirty_cow_private_tail_invalidated");

        // Subtest 3A: CoW slot 4 writes [2100..2132) then rewinds to pos = 2116 > pfx_s (2100)
        expect(d_test.context_slot(4, d_taps_b.as(), 32, pfx_s, err), "T3A: write private tail [2100..2132) on slot 4");
        int64_t warm_s4 = -1;
        const uint64_t vram_t3 = d_test.vram_bytes();
        expect(d_test.rewind_slot(4, pfx_s + 16, pfx_s + 32, keep, warm_s4, err),
               "T3A: CoW rewind slot 4 -> 2116 (> pfx_s)");
        expect(d_test.vram_bytes() == vram_t3, "T3A: Subcase B rewind allocates 0 B VRAM");
        expect(warm_s4 == n_pfx + 16, "T3A: Subcase B actual_warm == 116 (100 pfx + 16 priv)");
        expect(d_test.debug_slot_cow_use_count(4) == 5 && d_test.debug_slot_cow_pfx_s(4) == pfx_s,
               "T3A: Subcase B preserves CoW refcount and pfx_s == 2100");

        // Verify slot 4 drafts bit-exact vs fresh [2000..2100) + b[0..16) at BOTH 2116 and stale 2132!
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T3A: d_ref pfx");
        expect(d_ref.context(d_taps_b.as(), 16, pfx_s, err), "T3A: d_ref priv [2100..2116)");
        assert_batch_single_exact(d_test, 4, d_ref, 0, pfx_s + 16, 27, "T3A_cow_subcaseB_at_2116");
        assert_batch_single_exact(d_test, 4, d_ref, 0, pfx_s + 32, 29, "T3A_cow_subcaseB_tail_2116_2132_wiped");
        // Sibling slot 2 STILL untouched!
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T3A: d_ref sibling 2100");
        assert_batch_single_exact(d_test, 2, d_ref, 0, 2100, 31, "T3A_sibling_slot2_still_untouched");

        // Subtest 3B: Clean CoW slot 2 queried with rewind_slot(pos > pfx_s) -> actual_warm == 0, still lazy (0 B VRAM)
        const uint64_t vram_t3b = d_test.vram_bytes();
        int64_t warm_clean_gt = -1;
        expect(d_test.rewind_slot(2, pfx_s + 10, pfx_s + 20, keep, warm_clean_gt, err),
               "T3B: clean CoW rewind(pos > pfx_s) succeeds");
        expect(warm_clean_gt == 0, "T3B: clean CoW rewind(pos > pfx_s) has 0 contiguous warm tokens");
        expect(d_test.vram_bytes() == vram_t3b && !d_test.debug_slot_has_private_ring(2),
               "T3B: clean CoW slot 2 stays lazy with 0 B VRAM alloc");

        // Subtest 4: Non-destructive CoW save_slot_ring_host on:
        //   (a) clean full CoW slot 2 (pfx_s=2100, lazy),
        //   (b) clean clamped CoW slot 1 (pfx_s=2080 < 2100, lazy — must sanitize >=2080 in host snapshot only!),
        //   (c) dirty CoW slot 4 (pfx_s=2100 + priv [2100..2116) — must merge pfx+priv bit-exact without detaching CoW!).
        const uint64_t vram_t4 = d_test.vram_bytes();
        std::vector<uint8_t> snap_clean2(ring_bytes, 0), snap_clamped1(ring_bytes, 0), snap_dirty4(ring_bytes, 0);
        int32_t ep2 = -1, ep1 = -1, ep4 = -1;
        expect(d_test.save_slot_ring_host(2, snap_clean2.data(), ep2, err), "T4a: save clean CoW slot 2");
        expect(d_test.save_slot_ring_host(1, snap_clamped1.data(), ep1, err), "T4b: save clamped CoW slot 1");
        expect(d_test.save_slot_ring_host(4, snap_dirty4.data(), ep4, err), "T4c: save dirty CoW slot 4");

        expect(d_test.vram_bytes() == vram_t4, "T4: non-destructive CoW saves allocate 0 B VRAM");
        expect(d_test.debug_slot_cow_use_count(1) == 5 && d_test.debug_slot_cow_use_count(2) == 5 &&
                   d_test.debug_slot_cow_use_count(4) == 5,
               "T4: CoW refcount == 5 completely preserved after all 3 saves");
        expect(!d_test.debug_slot_has_private_ring(1) && !d_test.debug_slot_has_private_ring(2),
               "T4: clean CoW slots 1 & 2 remain lazy (no private ring allocated)");

        // Verify clamped slot 1 host snapshot wiped [2080..2100) while live sibling slot 2 still has [2000..2100)!
        int clamped_leak = 0;
        for (int64_t p = 2080; p < 2100; ++p) {
            int64_t raw = 0;
            std::memcpy(&raw, snap_clamped1.data() + tag_off + size_t(p % kR) * sizeof(int64_t), sizeof(int64_t));
            if (raw != -1) ++clamped_leak;
        }
        expect(clamped_leak == 0, "T4b: clamped CoW host snapshot sanitized tags >= pfx_s (2080)");

        // Verify load_slot_ring_host round-trip on slot 10 drafts bit-exact vs original CoW slots!
        expect(d_ref.load_slot_ring_host(0, snap_clean2.data(), ep2, err), "T4a: load snap_clean2 into d_ref[0]");
        assert_batch_single_exact(d_test, 2, d_ref, 0, 2100, 37, "T4a_roundtrip_clean_cow_slot2");

        expect(d_ref.load_slot_ring_host(0, snap_clamped1.data(), ep1, err), "T4b: load snap_clamped1 into d_ref[0]");
        assert_batch_single_exact(d_test, 1, d_ref, 0, 2080, 41, "T4b_roundtrip_clamped_cow_slot1");
        assert_batch_single_exact(d_test, 1, d_ref, 0, 2100, 43, "T4b_roundtrip_clamped_cow_no_stale_2080_2100");

        expect(d_ref.load_slot_ring_host(0, snap_dirty4.data(), ep4, err), "T4c: load snap_dirty4 into d_ref[0]");
        assert_batch_single_exact(d_test, 4, d_ref, 0, pfx_s + 16, 47, "T4c_roundtrip_dirty_cow_slot4");

        // Subtest 4D: Dirty CoW slot with private suffix straddling ring wrap boundary (2047 -> 0)!
        d_test.reset_slot(0);
        d_test.reset_slot(1);
        d_test.reset_slot(2);
        d_test.reset_slot(3);
        d_test.reset_slot(4);
        const int64_t wrap_pfx0 = 1980;
        const int64_t wrap_pfx_s = 2040;  // 60 tokens [1980..2040)
        expect(d_test.context(d_taps_a.as(), 60, wrap_pfx0, err), "T4D: context [1980..2040)");
        expect(d_test.copy_slot(0, 1, err), "T4D: CoW fork 0 -> 1");
        expect(d_test.context_slot(1, d_taps_c.as(), 32, wrap_pfx_s, err),
               "T4D: write private suffix [2040..2072) straddling ring wrap at 2048");
        const uint64_t vram_t4d = d_test.vram_bytes();
        std::vector<uint8_t> snap_wrap(ring_bytes, 0);
        int32_t ep_wrap = -1;
        expect(d_test.save_slot_ring_host(1, snap_wrap.data(), ep_wrap, err), "T4D: save wrapped dirty CoW slot 1");
        expect(d_test.vram_bytes() == vram_t4d && d_test.debug_slot_cow_use_count(1) == 2,
               "T4D: wrapped dirty CoW save preserves CoW with 0 B VRAM alloc");
        expect(d_ref.load_slot_ring_host(0, snap_wrap.data(), ep_wrap, err), "T4D: load wrapped CoW snap into d_ref[0]");
        assert_batch_single_exact(d_test, 1, d_ref, 0, wrap_pfx_s + 32, 53, "T4D_roundtrip_wrapped_dirty_cow");
    }

    // ------------------------------------------------------------------------
    // Subtest 3C: Subcase B private-hole detach + on_slot_write wrap-straddle detach
    // ------------------------------------------------------------------------
    {
        const int64_t pfx_pos0 = 2000;
        const int64_t n_pfx = 100;
        const int64_t pfx_s = pfx_pos0 + n_pfx;  // 2100

        d_test.reset_slot(0);
        d_test.reset_slot(1);
        d_test.reset_slot(2);
        d_test.reset_slot(3);
        d_ref.reset_slot(0);

        expect(d_test.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T3C: context slot 0 [2000..2100)");
        expect(d_test.copy_slot_many(0, {1, 2, 3}, /*src_empty=*/false, err), "T3C: CoW fork 0 -> {1,2,3}");
        expect(d_test.debug_slot_cow_use_count(1) == 4 && d_test.debug_slot_cow_use_count(2) == 4 &&
                   d_test.debug_slot_cow_use_count(3) == 4,
               "T3C: 4-way CoW refcount == 4");

        // 1) Subcase B private-hole detach: write [pfx_s + 16 .. pfx_s + 64) leaving a 16-token hole [pfx_s .. pfx_s + 16)
        expect(d_test.context_slot(1, d_taps_b.as(), 48, pfx_s + 16, err),
               "T3C-1: write private segment [pfx_s+16..pfx_s+64) on slot 1");
        expect(d_test.debug_slot_cow_use_count(1) == 4, "T3C-1: slot 1 stays CoW-attached before rewind");

        const uint64_t vram_before_hole = d_test.vram_bytes();
        int64_t warm_hole = -1;
        expect(d_test.rewind_slot(1, pfx_s + 56, pfx_s + 64, keep, warm_hole, err),
               "T3C-1: rewind_slot(1, pfx_s+56) across private hole");
        expect(warm_hole == 40, "T3C-1: actual_warm == 40 (contiguous private suffix [pfx_s+16..pfx_s+56))");
        expect(d_test.debug_slot_cow_use_count(1) == 0, "T3C-1: slot 1 CoW detached on private hole");
        expect(d_test.vram_bytes() == vram_before_hole, "T3C-1: CoW detach allocates 0 B VRAM");
        expect(d_test.debug_slot_cow_use_count(3) == 3 && d_test.debug_slot_cow_pfx_s(3) == pfx_s,
               "T3C-1: sibling slot 3 CoW untouched");

        // Slot 1 must match a fresh non-CoW reference populated ONLY with [pfx_s+16..pfx_s+56) (0 stale prefix leak).
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_b.as(), 40, pfx_s + 16, err), "T3C-1: d_ref private-only [pfx_s+16..pfx_s+56)");
        assert_batch_single_exact(d_test, 1, d_ref, 0, pfx_s + 56, 59, "T3C_1_hole_detached_no_pfx_leak");
        d_ref.reset_slot(0);
        expect(d_ref.context(d_taps_a.as(), n_pfx, pfx_pos0, err), "T3C-1: d_ref sibling [2000..2100)");
        assert_batch_single_exact(d_test, 3, d_ref, 0, pfx_s, 61, "T3C_1_sibling_untouched");

        // 2) on_slot_write wrap-straddle detach: pos0 = pfx_s + kR - 8, n = 24 straddles pfx_s + kR
        expect(d_test.context_slot(2, d_taps_c.as(), 24, pfx_s + int64_t(kR) - 8, err),
               "T3C-2: write wrap-straddling chunk [pfx_s+kR-8 .. pfx_s+kR+16) on slot 2");
        expect(d_test.debug_slot_cow_use_count(2) == 0,
               "T3C-2: on_slot_write detaches CoW immediately on wrap-straddle");
        expect(d_test.debug_slot_cow_use_count(3) == 2 && d_test.debug_slot_cow_pfx_s(3) == pfx_s,
               "T3C-2: sibling slot 3 remains CoW-attached at pfx_s");
        assert_batch_single_exact(d_test, 3, d_ref, 0, pfx_s, 67, "T3C_2_sibling_still_untouched");
    }

    std::printf("test_rewind_slot_and_cow_save_parity (non-CoW + CoW Subcase A/B/3C + non-destructive CoW save): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}


}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const auto& topo = md::hw_topo();
    const bool is_a10_m4 = topo.is_apple10 && (md::mm_backend() == md::MmBackend::Metal4Mpp);
    std::mt19937 rng(0xDF2BA10u);

    int bad = 0;
    bad += test_policy_and_guards(s, is_a10_m4);
    bad += test_topk_vec4_parity(s, rng);
    bad += test_drafter_graph_invalidation(rng);

    if (!is_a10_m4) {
        std::printf("[SKIP] Apple10 Metal 4 GPU parity subtests skipped on %s (is_apple10=%d, mm_backend=%s)\n",
                    topo.device_name.c_str(), int(topo.is_apple10), md::mm_backend_name());
    } else {
        bad += test_batch_attn_mpp_parity(s, rng);
        bad += test_m32_nosk_gemm_parity(s, rng);
        bad += test_large_m_gemm_parity(s, rng);
        bad += test_large_m_sk_parity(s, rng);
        bad += test_icb_graph_replay(s, rng);
        bad += test_attn_adapt_1pass_and_4chunk_parity(s, rng);
        bad += test_attn_cow_2seg_parity(s, rng);
        bad += test_cow_slot_lifecycle(rng);
        bad += test_attn_b16_adapt_and_cow_parity(s, rng);
        bad += test_attn_b_eff_adapt_and_cow_parity(s, rng);
        bad += test_rewind_slot_and_cow_save_parity(rng);
    }

    ck(g::stream_destroy(s));
    std::printf("poly_df2_batch_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
