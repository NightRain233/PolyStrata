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
#include <chrono>
#include <cmath>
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
        p::metal_df2_large_m_set_override(-1);
        p::metal_df2_large_m_tile_set_override(0);
        md::set_hw_topo_override_for_test(nullptr);
        md::df2_a10_set_override(-1);
        md::df2_splitk_set_override(-1);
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

    // optimize()==false must keep all disabled even with overrides
    p::metal_df2_batch_a10_mpp_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);
    p::metal_df2_large_m_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_df2_batch_a10_mpp_enabled(), "optimize=false must disable DF2_BATCH_A10_MPP");
    expect(!p::metal_df2_batch_m32_nosk_enabled(), "optimize=false must disable m32_nosk");
    expect(!p::metal_df2_large_m_enabled(), "optimize=false must disable DF2_LARGE_M");
    g::metal::set_optimize(true);
    p::metal_df2_large_m_set_override(-1);

    // RAM-tier gate check: < 96 GiB Apple10 and Apple9 must fail closed on DF2_LARGE_M even with override=1
    {
        md::MetalHwTopo fake64 = md::hw_topo();
        fake64.is_apple10 = true;
        fake64.host_ram_bytes = uint64_t(64) << 30;
        md::set_hw_topo_override_for_test(&fake64);
        p::metal_df2_large_m_set_override(1);
        expect(!p::metal_df2_large_m_enabled(), "64 GiB Apple10 must fail closed on DF2_LARGE_M=1");

        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_df2_large_m_set_override(1);
        expect(!p::metal_df2_large_m_enabled(), "Apple9 must fail closed on DF2_LARGE_M=1");

        md::set_hw_topo_override_for_test(nullptr);
        p::metal_df2_large_m_set_override(-1);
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
    check_reject([](auto& a) { a.n_blk = 16; }, "n_blk=16 must fail");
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

    if (!is_a10_m4) {
        p::metal_df2_batch_a10_mpp_set_override(1);
        p::metal_df2_batch_m32_nosk_set_override(1);
        p::metal_df2_large_m_set_override(1);
        expect(!p::metal_df2_batch_attn_mpp_ready(), "non-Apple10/non-M4: ready() must remain false");
        expect(!p::metal_df2_batch_a10_mpp_enabled(), "non-Apple10/non-M4: enabled() must remain false with override=1");
        expect(!p::metal_df2_batch_m32_nosk_enabled(), "non-Apple10/non-M4: m32_nosk must remain false with override=1");
        expect(!p::metal_df2_batch_attn_mpp_try(base, s, {}), "non-Apple10/non-M4: try() must return false");
        expect(!p::metal_df2_large_m_ready(), "non-Apple10/non-M4: large_m_ready() must remain false");
        expect(!p::metal_df2_large_m_enabled(), "non-Apple10/non-M4: large_m_enabled() must remain false");
    } else {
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
        md::df2_splitk_set_override(0);
        p::metal_df2_batch_m32_nosk_set_override(0);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "none") == 0,
               "m32_nosk=0 splitk=0 2048x2048 -> none");
        md::df2_splitk_set_override(1);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8_s2") == 0,
               "m32_nosk=0 splitk=1 2048x2048 -> pad_m32_16_k8_s2");
        md::df2_splitk_set_override(0);
        p::metal_df2_batch_m32_nosk_set_override(1);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 splitk=0 2048x2048 -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 256, 2048, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 n_in=256 total_rows=2048 -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 128, 2048, 24), "none") == 0,
               "m32_nosk=1 n_in=128 (n_in%256!=0) total_rows=2048 -> none");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 384, 2048, 24), "none") == 0,
               "m32_nosk=1 n_in=384 (n_in%256!=0) total_rows=2048 -> none");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2047, 24), "none") == 0,
               "m32_nosk=1 splitk=0 total_rows=2047 (<2048) -> none");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 5120, 24), "pad_m32_16_k8") == 0,
               "m32_nosk=1 total_rows=5120 (>kDf2MaxSkTilesPad) -> pad_m32_16_k8");
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 12288, 24), "pad_m32_32_k4") == 0,
               "m32_nosk=1 total_rows>=10000 -> pad_m32_32_k4");
        md::df2_splitk_set_override(1);
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2047, 24), "pad_m32_16_k8_s2") == 0,
               "m32_nosk=1 splitk=1 total_rows=2047 stays pad_m32_16_k8_s2");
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

            // Force auto-select via df2_a10_v2_gemm_q8 with splitk=0 + m32_nosk=1 so ONLY sk=1 can run
            md::df2_splitk_set_override(0);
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
                md::df2_splitk_set_override(1);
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
        md::df2_splitk_set_override(0);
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
            md::df2_splitk_set_override(1);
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
    md::df2_splitk_set_override(1);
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
    md::df2_splitk_set_override(1);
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
        bool opt_on;
    };
    const ModeStep steps[] = {
        {"base_off",      0, 0, 0, true},
        {"both_on",       1, 1, 0, true},
        {"large_m_on",    1, 1, 1, true},
        {"attn_only",     1, 0, 0, true},
        {"nosk_only",     0, 1, 0, true},
        {"opt_false",     1, 1, 1, false},
        {"opt_restored",  1, 1, 1, true},
        {"return_off",    0, 0, 0, true},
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

        // 1) Solo draft (capture + replay via exec[])
        std::vector<int32_t> solo_tok(static_cast<size_t>(nd), 0);
        std::vector<float> solo_p(static_cast<size_t>(nd), 0.0f);
        for (int rep = 0; rep < 2; ++rep) {
            if (!d.draft(d_taps_step.as(), n_new, n_ctx, 3, solo_tok.data(), solo_p.data(), err)) {
                std::printf("FAIL drafter_inval [%s] draft(rep=%d): %s\n", st.tag, rep, err.c_str());
                return 1;
            }
        }

        // 2) Multi-slot draft_slots (M = 4*8 = 32 -> ms_blk_exec[] + sync_runtime_mode())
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

        // 3) Batched draft_batch with n_reqs=8 (M = 8*8 = 64 -> triggers Large-M INT8 + ICB capture/replay on >=96 GiB Apple10!)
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

    std::printf("test_drafter_graph_invalidation (8 mode toggles x solo/slots/batch8): %s "
                "(worst_diff=%.3e lm_vram_delta=%lld B release_delta=%lld B)\n",
                bad ? "FAIL" : "OK", worst_diff,
                static_cast<long long>(lm_vram_delta), static_cast<long long>(lm_release_delta));
    return bad;
}

// ============================================================================
// Standalone Cold-Weight Microbench (--bench-c4d)
//   - All 5 DF2 Qwen4 layer shapes at M=128 (16x) and M=512 (64x)
//     comparing coop_pad (c0+=32) vs INT8 Large-M MPP across tiles {auto, 64x32, 64x64, 128x64}
//   - Batch DF2 Attention: df2_attn_part_batch_f16 vs df2_attn_part_batch_f16_mpp
//     at n_reqs=16 and n_reqs=64 (5 layers, ring=2048, win=2048, s=2048)
// ============================================================================

int run_bench_c4d(g::Stream s) {
    ResetOverrides guard;
    const auto& topo = md::hw_topo();
    if (!topo.is_apple10 || md::mm_backend() != md::MmBackend::Metal4Mpp ||
        topo.host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("--bench-c4d requires Apple10 Metal 4 with >= 96 GiB RAM (%s)\n", topo.device_name.c_str());
        return 1;
    }

    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);
    md::df2_splitk_set_override(1);
    p::metal_df2_batch_m32_nosk_set_override(1);
    p::metal_df2_batch_a10_mpp_set_override(1);
    if (!md::df2_a10_v2_compile_all_pipelines() || !p::metal_df2_large_m_ready()) {
        std::printf("FAIL --bench-c4d: pipeline compile failed\n");
        return 1;
    }

    std::mt19937 rng(0xC4DB34C4u);
    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.001f, 0.005f);

    struct BenchShape {
        const char* name;
        int n_in;
        std::vector<int> n_outs;
        int reps_per_step;  // count across 5 DF2 layers
    };
    // Full Qwen4 incoai 5-layer DF2 projection inventory
    const std::vector<BenchShape> shapes = {
        {"conv_proj",   2048,  {512},           10},  // 5x attn_conv + 5x mlp_conv
        {"qkv_proj",    2048,  {2048, 256, 256}, 5},
        {"o_proj",      2048,  {2048},           5},
        {"gate_up",     2048,  {6144, 6144},     5},
        {"down_proj",   6144,  {2048},           5},
        {"fc_ctx",     10240,  {2048},           1},
        {"sel_proj",    2048,  {256},            1},
    };

    std::printf("\n=== Cold-Weight DF2 GEMM Microbench (%s) ===\n", topo.device_name.c_str());
    for (int M : {128, 512}) {
        std::printf("\n--- M = %d (%s) ---\n", M, (M == 128) ? "16x" : "64x");
        std::printf("%-10s %5s | %8s %8s %7s | %8s %8s %8s %8s\n",
                    "shape", "xStep", "baseA_us", "baseB_us", "drift%",
                    "i8_auto", "i8_6432", "i8_6464", "i8_1286");

        double sum_baseA = 0.0, sum_baseB = 0.0;
        double sum_i8[4]{};

        for (const auto& sh : shapes) {
            const int n_mats = int(sh.n_outs.size());
            const int n_in = sh.n_in;
            const int nb = n_in >> 5;
            int n_outs[3]{};
            size_t elems_1 = 0;
            for (int j = 0; j < n_mats; ++j) {
                n_outs[j] = sh.n_outs[size_t(j)];
                elems_1 += size_t(n_outs[j]) * size_t(n_in);
            }
            // Pre-fault >= 420 MiB cold pool of independent weight copies
            const size_t q8_bytes_1 = elems_1 + (elems_1 >> 5) * 2u;
            const int pool_n = std::clamp(int((440ULL << 20) / std::max<size_t>(q8_bytes_1, 1u)) + 1, 8, 96);

            std::vector<std::unique_ptr<Buffer>> d_wq(size_t(pool_n * n_mats));
            std::vector<std::unique_ptr<Buffer>> d_wd(size_t(pool_n * n_mats));
            std::vector<std::unique_ptr<Buffer>> d_wi8(size_t(pool_n * n_mats));
            std::vector<std::unique_ptr<Buffer>> d_ws(size_t(pool_n * n_mats));

            // Generate 1 random template per mat and upload across pool_n distinct allocations
            for (int j = 0; j < n_mats; ++j) {
                std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
                std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
                for (auto& c : hq) c = int8_t(cdist(rng));
                for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
                for (int pi = 0; pi < pool_n; ++pi) {
                    const size_t idx = size_t(pi * n_mats + j);
                    d_wq[idx] = std::make_unique<Buffer>(hq.size());
                    d_wq[idx]->put(hq.data(), hq.size());
                    d_wd[idx] = std::make_unique<Buffer>(hd.size() * sizeof(uint16_t));
                    d_wd[idx]->put(hd.data(), hd.size() * sizeof(uint16_t));
                    d_wi8[idx] = std::make_unique<Buffer>(size_t(n_outs[j]) * size_t(n_in));
                    d_ws[idx] = std::make_unique<Buffer>(size_t(n_outs[j]) * sizeof(float));
                }
            }
            p::metal_df2_large_m_set_override(1);
            for (int pi = 0; pi < pool_n; ++pi) {
                for (int j = 0; j < n_mats; ++j) {
                    const size_t idx = size_t(pi * n_mats + j);
                    (void) p::metal_df2_q8_to_i8_row(d_wq[idx]->ptr, d_wd[idx]->ptr, d_wi8[idx]->ptr,
                                                     d_ws[idx]->as<float>(), n_outs[j], n_in, s);
                }
            }
            ck(g::stream_synchronize(s));

            auto h_xh = f32_to_f16_vec(rand_f32(size_t(M) * size_t(n_in), rng, -0.5f, 0.5f));
            Buffer d_xh(h_xh.size() * sizeof(uint16_t));
            d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
            Buffer d_xi8(size_t(M) * size_t(n_in));
            Buffer d_xs(size_t(M) * sizeof(float));
            std::vector<std::unique_ptr<Buffer>> d_y;
            float* y_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                d_y.push_back(std::make_unique<Buffer>(size_t(M) * size_t(n_outs[j]) * sizeof(float)));
                y_p[j] = d_y.back()->as<float>();
            }

            auto run_base = [&](int pi) {
                const void *wq_p[3]{}, *wd_p[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    wq_p[j] = d_wq[size_t(pi * n_mats + j)]->ptr;
                    wd_p[j] = d_wd[size_t(pi * n_mats + j)]->ptr;
                }
                for (int c0 = 0; c0 < M; c0 += 32) {
                    const int nc = std::min(32, M - c0);
                    float* sub_y[3]{};
                    for (int j = 0; j < n_mats; ++j) sub_y[j] = y_p[j] + size_t(c0) * size_t(n_outs[j]);
                    const uint16_t* sub_x = static_cast<const uint16_t*>(d_xh.ptr) + size_t(c0) * size_t(n_in);
                    (void) md::df2_a10_v2_gemm_q8(wq_p, wd_p, sub_x, sub_y, n_outs, n_mats, n_in, nc, 1, s);
                }
            };
            auto run_i8 = [&](int pi, int tid_ov) {
                p::metal_df2_large_m_set_override(1);
                p::metal_df2_large_m_tile_set_override(tid_ov);
                const void *wi_p[3]{}, *ws_p[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    wi_p[j] = d_wi8[size_t(pi * n_mats + j)]->ptr;
                    ws_p[j] = d_ws[size_t(pi * n_mats + j)]->ptr;
                }
                (void) p::metal_df2_large_m_gemm_i8(wi_p, ws_p, d_xh.ptr, d_xi8.ptr, d_xs.as<float>(),
                                                    y_p, n_outs, n_mats, n_in, M, s);
            };

            auto measure_us = [&](auto fn, int n_iters) -> double {
                for (int pi = 0; pi < pool_n; ++pi) fn(pi);
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_iters; ++it) fn(it % pool_n);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_iters);
            };

            const int iters = std::max(pool_n * 2, 32);
            for (int pi = 0; pi < pool_n; ++pi) { run_base(pi); run_i8(pi, 0); }
            ck(g::stream_synchronize(s));

            const double baseA = measure_us(run_base, iters);
            double i8_us[4]{};
            for (int t = 0; t < 4; ++t) i8_us[t] = measure_us([&](int pi) { run_i8(pi, t); }, iters);
            const double baseB = measure_us(run_base, iters);
            const double drift = 100.0 * (baseB - baseA) / std::max(baseA, 1e-6);

            std::printf("%-10s %5d | %8.1f %8.1f %+6.2f%% | %8.1f %8.1f %8.1f %8.1f\n",
                        sh.name, sh.reps_per_step, baseA, baseB, drift,
                        i8_us[0], i8_us[1], i8_us[2], i8_us[3]);
            if (std::strcmp(sh.name, "fc_ctx") != 0 && std::strcmp(sh.name, "sel_proj") != 0) {
                sum_baseA += baseA * sh.reps_per_step / 1000.0;
                sum_baseB += baseB * sh.reps_per_step / 1000.0;
                for (int t = 0; t < 4; ++t) {
                    sum_i8[t] += i8_us[t] * sh.reps_per_step / 1000.0;
                }
            }
        }
        const double base_avg = 0.5 * (sum_baseA + sum_baseB);
        std::printf("5-LAYER TOTAL (ms/step): baseA=%.3f baseB=%.3f (avg=%.3f) | "
                    "i8_auto=%.3f (%.2fx) [6432=%.3f 6464=%.3f 12864=%.3f]\n",
                    sum_baseA, sum_baseB, base_avg,
                    sum_i8[0], base_avg / sum_i8[0], sum_i8[1], sum_i8[2], sum_i8[3]);
    }

    // Batch DF2 Attention microbench at n_reqs = 16 and 64 (5 layers, ring=2048, win=2048, s=2048)
    std::printf("\n=== Batch DF2 Attention Microbench (5L, ring=2048, win=2048, s=2048, H=16, KV=2, B=8) ===\n");
    for (int n_reqs : {16, 64}) {
        const int ring_slots = 2048, window = 2048, n_heads = 16, n_kv = 2, B = 8, n_layers = 5;
        const int q_tiles = (n_heads / n_kv) / 4;
        const int n_tiles = n_kv * q_tiles;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const size_t part_n = size_t(n_reqs) * part_per_req;
        const size_t q_n = size_t(n_reqs * B) * size_t(n_heads * kHd);
        const size_t kvb_n = size_t(n_reqs * B) * size_t(n_kv * kHd);

        std::vector<std::unique_ptr<Buffer>> d_kr(static_cast<size_t>(n_layers * n_reqs)), d_vr(static_cast<size_t>(n_layers * n_reqs));
        std::vector<std::unique_ptr<Buffer>> d_tg(static_cast<size_t>(n_reqs));
        auto kh_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        auto vh_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        std::vector<int64_t> htag(size_t(ring_slots), 0);
        for (int pos = 0; pos < ring_slots; ++pos) htag[size_t(pos)] = (int64_t(1) << 32) | int64_t(pos);
        for (int r = 0; r < n_reqs; ++r) {
            d_tg[size_t(r)] = std::make_unique<Buffer>(htag.size() * sizeof(int64_t));
            d_tg[size_t(r)]->put(htag.data(), htag.size() * sizeof(int64_t));
            for (int l = 0; l < n_layers; ++l) {
                d_kr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_vr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_kr[size_t(l * n_reqs + r)]->put(kh_tpl.data(), ring_elems * sizeof(uint16_t));
                d_vr[size_t(l * n_reqs + r)]->put(vh_tpl.data(), ring_elems * sizeof(uint16_t));
            }
        }
        auto h_q = rand_f32(q_n, rng, -0.5f, 0.5f);
        auto h_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
        auto h_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
        Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);
        std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
        for (int r = 0; r < n_reqs; ++r) {
            h_meta[size_t(r * 4 + 1)] = 2048;
            h_meta[size_t(r * 4 + 2)] = 1;
        }
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
        Buffer d_part(part_n * sizeof(float)), d_ao(q_n * sizeof(float)), d_xh(q_n * sizeof(uint16_t));

        const void* kr_p[5][64]{};
        const void* vr_p[5][64]{};
        const int64_t* tg_p[64]{};
        for (int r = 0; r < n_reqs; ++r) {
            tg_p[r] = static_cast<const int64_t*>(d_tg[size_t(r)]->ptr);
            for (int l = 0; l < n_layers; ++l) {
                kr_p[l][r] = d_kr[size_t(l * n_reqs + r)]->ptr;
                vr_p[l][r] = d_vr[size_t(l * n_reqs + r)]->ptr;
            }
        }

        auto run_attn = [&](int mpp_on) {
            p::metal_df2_batch_a10_mpp_set_override(mpp_on);
            for (int l = 0; l < n_layers; ++l) {
                (void) md::df2_test_attn_batch_f16(
                    d_q.as(), kr_p[l], vr_p[l], d_kb.as(), d_vb.as(),
                    static_cast<const int32_t*>(d_meta.ptr), 4, 1, 2, h_meta.size() * sizeof(int32_t), tg_p,
                    d_part.as(), d_ao.as(), nullptr, nullptr, d_xh.ptr,
                    n_reqs, ring_slots, window, n_heads, n_kv, B, 1, s);
            }
        };
        auto time_ms = [&](int mpp_on, int reps) -> double {
            for (int i = 0; i < 3; ++i) run_attn(mpp_on);
            ck(g::stream_synchronize(s));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run_attn(mpp_on);
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(reps);
        };
        // Pre-fault KV rings
        run_attn(0); run_attn(1); ck(g::stream_synchronize(s));
        const int reps = (n_reqs == 64) ? 20 : 40;
        const double scA = time_ms(0, reps);
        const double mpp = time_ms(1, reps);
        const double scB = time_ms(0, reps);
        const double sc_avg = 0.5 * (scA + scB);
        std::printf("n_reqs=%2d (5L part+merge): scalarA=%.3f ms | mpp=%.3f ms (%.2fx, -%.3f ms/step) | scalarB=%.3f ms (drift %+.2f%%)\n",
                    n_reqs, scA, mpp, sc_avg / mpp, sc_avg - mpp, scB, 100.0 * (scB - scA) / scA);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_c4d = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-c4d") == 0) bench_c4d = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    if (bench_c4d) {
        const int rc = run_bench_c4d(s);
        ck(g::stream_destroy(s));
        return rc;
    }

    const auto& topo = md::hw_topo();
    const bool is_a10_m4 = topo.is_apple10 && (md::mm_backend() == md::MmBackend::Metal4Mpp);
    std::mt19937 rng(0xDF2BA10u);

    int bad = 0;
    bad += test_policy_and_guards(s, is_a10_m4);
    bad += test_drafter_graph_invalidation(rng);

    if (!is_a10_m4) {
        std::printf("[SKIP] Apple10 Metal 4 GPU parity subtests skipped on %s (is_apple10=%d, mm_backend=%s)\n",
                    topo.device_name.c_str(), int(topo.is_apple10), md::mm_backend_name());
    } else {
        bad += test_batch_attn_mpp_parity(s, rng);
        bad += test_m32_nosk_gemm_parity(s, rng);
        bad += test_large_m_gemm_parity(s, rng);
        bad += test_icb_graph_replay(s, rng);
    }

    ck(g::stream_destroy(s));
    std::printf("poly_df2_batch_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
