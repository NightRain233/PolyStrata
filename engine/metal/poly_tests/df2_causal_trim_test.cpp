// metal/poly_tests/df2_causal_trim_test.cpp - Policy, parity, edge-case, ICB capture/replay,
// and GPU micro-benchmark tests for opt-in Metal causal block trim + Apple10 Metal 4 in-TGSM P=2
// shared-prefix packed CoW batched DFlash2 attention (STRATA_METAL_DF2_CAUSAL_TRIM_BLK).
#include "test_utils.hpp"
#include "df2_attn_cow_pack2.hpp"
#include "df2_batch_a10.hpp"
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
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kHd = 128;
constexpr int kMaxAttnChunks = 33;
constexpr float kCanaryF32 = 12345.625f;
constexpr uint16_t kCanaryH16 = 0x5678u;
constexpr int8_t kCanaryI8 = 0x5A;

struct ResetOverrides {
    ~ResetOverrides() {
        p::metal_df2_causal_trim_blk_set_override(-1);
        p::metal_df2_attn_cow_pack2_chunks_override(0);
        p::metal_df2_attn_1pass_set_override(-1);
        p::metal_df2_ring_cow_set_override(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        g::metal::set_optimize(true);
    }
};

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

struct DiffStats {
    int nonfin = 0;
    float max_abs = 0.0f;
};

DiffStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref, size_t n) {
    DiffStats st{};
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nonfin;
            continue;
        }
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    return st;
}

DiffStats compare_f16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, size_t n) {
    DiffStats st{};
    for (size_t i = 0; i < n; ++i) {
        const float a = ggml_fp16_to_fp32(got[i]);
        const float b = ggml_fp16_to_fp32(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nonfin;
            continue;
        }
        st.max_abs = std::max(st.max_abs, std::fabs(a - b));
    }
    return st;
}

DiffStats compare_q8_dequant(const std::vector<int8_t>& xq_got, const std::vector<float>& xd_got,
                             const std::vector<int8_t>& xq_ref, const std::vector<float>& xd_ref,
                             size_t n) {
    DiffStats st{};
    for (size_t i = 0; i < n; ++i) {
        const float a = float(xq_got[i]) * xd_got[i >> 5];
        const float b = float(xq_ref[i]) * xd_ref[i >> 5];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++st.nonfin;
            continue;
        }
        st.max_abs = std::max(st.max_abs, std::fabs(a - b));
    }
    return st;
}

// ============================================================================
// Test 1: Policy, Default-OFF 0-byte alloc, Chunk Selector, Fail-Closed Guards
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

    // 1. Strict Ultra-only graduation (ON on apple10-ultra-96g+ with AUTOTUNE=1 && !FORCE_M3; OFF everywhere else)
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_CAUSAL_TRIM_BLK") < 0) {
        md::MetalHwTopo ultra{};
        ultra.gpu_cores = 80;
        ultra.gpu_gen = 17;
        ultra.is_apple10 = true;
        ultra.host_ram_bytes = uint64_t(256) << 30;
        md::MetalHwTopo pro{};
        pro.gpu_cores = 20;
        pro.gpu_gen = 17;
        pro.is_apple10 = true;
        pro.host_ram_bytes = uint64_t(64) << 30;
        md::MetalHwTopo a9{};
        a9.gpu_cores = 10;
        a9.gpu_gen = 16;
        a9.is_apple10 = false;
        a9.host_ram_bytes = uint64_t(16) << 30;

        md::set_hw_topo_override_for_test(&ultra);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        expect(p::metal_df2_causal_trim_blk_enabled(),
               "must default ON on apple10-ultra-96g+ with AUTOTUNE=1 && !FORCE_M3");
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_df2_causal_trim_blk_enabled(),
               "FORCE_M3=1 must disable trim on apple10-ultra-96g+");
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_df2_causal_trim_blk_enabled(),
               "AUTOTUNE=0 must disable trim on apple10-ultra-96g+");
        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&pro);
        expect(!p::metal_df2_causal_trim_blk_enabled(),
               "apple10-64g+ (Pro) must keep trim OFF when env is unset");
        md::set_hw_topo_override_for_test(&a9);
        expect(!p::metal_df2_causal_trim_blk_enabled(),
               "apple9-m4-16g must keep trim OFF when env is unset");
        md::set_metal_force_m3_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }

    // 2. Pure Metal toggle override behavior across Apple9 and Apple10
    p::metal_df2_causal_trim_blk_set_override(1);
    expect(p::metal_df2_causal_trim_blk_enabled(), "override=1 must enable trim");
    {
        md::MetalHwTopo a9{};
        a9.gpu_cores = 10;
        a9.gpu_gen = 16;
        a9.is_apple10 = false;
        a9.host_ram_bytes = uint64_t(16) << 30;
        md::set_hw_topo_override_for_test(&a9);
        expect(p::metal_df2_causal_trim_blk_enabled(),
               "trim toggle must remain allowed on Apple9 Macs when override=1");
        expect(!p::metal_df2_attn_cow_pack2_ready(),
               "cow_pack2_ready must stay false on Apple9 (gpu_gen=16)");
        md::set_hw_topo_override_for_test(nullptr);
    }
    p::metal_df2_causal_trim_blk_set_override(0);
    expect(!p::metal_df2_causal_trim_blk_enabled(), "override=0 must disable trim");

    // 3. Auto chunk selector math (128-TG target)
    p::metal_df2_attn_cow_pack2_chunks_override(0);
    expect(p::metal_df2_attn_cow_pack2_select_chunks(64, 4, 0) == 1, "64x4 tiles -> c=1 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(32, 4, 0) == 2, "32x4 tiles -> c=2 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(32, 4, 1) == 1, "32x4 tiles max=1 -> c=1");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 0) == 4, "16x4 tiles -> c=4 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 4) == 4, "16x4 tiles max=4 -> c=4");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 1) == 1, "16x4 tiles max=1 -> c=1");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(8, 4, 0) == 8, "8x4 tiles -> c=8 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(8, 4, 33) == 8, "8x4 tiles max=33 -> c=8");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(4, 4, 0) == 16, "4x4 tiles -> c=16 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(2, 4, 0) == 32, "2x4 tiles -> c=32 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(2, 1, 0) == 32, "2x1 tiles -> c=32");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(3, 4, 0) == 0, "odd n_reqs=3 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(1, 4, 0) == 0, "odd n_reqs=1 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, -1) == 0, "max_chunks=-1 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 34) == 0, "max_chunks=34 -> 0");
    p::metal_df2_attn_cow_pack2_chunks_override(2);
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 0) == 2, "explicit override=2 -> 2");
    p::metal_df2_attn_cow_pack2_chunks_override(8);
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 4) == 0, "override=8 > max_chunks=4 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 8) == 8, "override=8 == max_chunks=8 -> 8");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 0) == 8, "override=8 with max_chunks=0 -> 8");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, -1) == 0, "override=8 with max_chunks=-1 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 34) == 0, "override=8 with max_chunks=34 -> 0");
    p::metal_df2_attn_cow_pack2_chunks_override(34);
    expect(p::metal_df2_attn_cow_pack2_select_chunks(16, 4, 0) == 0, "invalid override=34 -> 0");
    p::metal_df2_attn_cow_pack2_chunks_override(0);

    // 3b. Group-based chunk selector math (pairs + singletons, 128-TG target)
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(1, 4, 0) == 32, "groups=1 x4 -> c=32");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(2, 4, 0) == 16, "groups=2 x4 -> c=16");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(3, 4, 0) == 16, "groups=3 x4 -> c=16");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(7, 4, 0) == 8, "groups=7 x4 -> c=8");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 0) == 4, "groups=9 x4 -> c=4 (144 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 2) == 2, "groups=9 x4 max=2 -> c=2");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(32, 4, 0) == 1, "groups=32 x4 -> c=1 (128 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(63, 4, 0) == 1, "groups=63 x4 -> c=1 (252 TGs)");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(0, 4, 0) == 0, "groups=0 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(-1, 4, 0) == 0, "groups=-1 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 0, 0) == 0, "groups n_tiles=0 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, -1) == 0, "groups max_chunks=-1 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 34) == 0, "groups max_chunks=34 -> 0");
    p::metal_df2_attn_cow_pack2_chunks_override(8);
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 4) == 0, "groups ov=8 > max_chunks=4 -> 0");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 8) == 8, "groups ov=8 == max_chunks=8 -> 8");
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 0) == 8, "groups ov=8 max=0 -> 8");
    p::metal_df2_attn_cow_pack2_chunks_override(34);
    expect(p::metal_df2_attn_cow_pack2_select_chunks_groups(9, 4, 0) == 0, "groups invalid ov=34 -> 0");
    p::metal_df2_attn_cow_pack2_chunks_override(0);

    // 4. Default-OFF 0-byte alloc + fail-closed rejection checks (0 dispatches)
    Buffer dummy_q(4096), dummy_kb(4096), dummy_vb(4096), dummy_meta(256), dummy_out(4096), dummy_part(4096);
    Buffer dummy_pk0(4096), dummy_pv0(4096), dummy_pt0(256);
    Buffer dummy_pk1(4096), dummy_pv1(4096), dummy_pt1(256);

    auto make_valid_args = [&]() {
        p::Df2BatchAttnAdaptArgs a{};
        a.q = dummy_q.ptr;
        a.kblk = dummy_kb.ptr;
        a.vblk = dummy_vb.ptr;
        a.meta = dummy_meta.ptr;
        a.part = dummy_part.ptr;
        a.ao_out = dummy_out.ptr;
        a.ring_slots = 16;
        a.window = 0;
        a.n_heads = 16;
        a.n_kv = 1;
        a.q_tiles = 4;
        a.n_blk = 4;
        a.is_causal = 1;
        a.n_spec = 0;
        a.n_reqs = 4;
        a.meta_stride = 4;
        a.s_off = 1;
        a.ep_off = 2;
        a.pfx_s_off = 3;
        a.n_chunks = 0;
        for (int r = 0; r < 4; ++r) {
            a.pfx_kring[r] = dummy_pk0.ptr;
            a.pfx_vring[r] = dummy_pv0.ptr;
            a.pfx_tag[r] = dummy_pt0.ptr;
            a.pfx_epoch[r] = 1;
        }
        return a;
    };

    const size_t alloc_before = g::metal::current_allocated_bytes();
    const uint64_t disp_before = g::metal::stats().dispatches;

    // OFF path: must fail closed with 0 allocs and 0 dispatches
    p::metal_df2_causal_trim_blk_set_override(0);
    p::metal_df2_ring_cow_set_override(1);
    {
        auto a = make_valid_args();
        expect(!p::metal_df2_attn_cow_pack2_try(a, 256, s), "pack2 must fail closed when trim is OFF");
    }
    expect(g::metal::current_allocated_bytes() == alloc_before, "OFF path must allocate 0 GPU bytes");
    expect(g::metal::stats().dispatches == disp_before, "OFF path must emit 0 dispatches");

    // Guard rejections when ON
    p::metal_df2_causal_trim_blk_set_override(1);
    p::metal_df2_ring_cow_set_override(1);
    auto check_reject = [&](p::Df2BatchAttnAdaptArgs a, const char* why) {
        const uint64_t d0 = g::metal::stats().dispatches;
        const bool ok = p::metal_df2_attn_cow_pack2_try(a, 256, s);
        expect(!ok, why);
        expect(g::metal::stats().dispatches == d0, "rejected call must emit 0 dispatches");
    };

    { auto a = make_valid_args(); a.n_blk = 1; check_reject(a, "reject n_blk=1"); }
    { auto a = make_valid_args(); a.n_blk = 5; check_reject(a, "reject n_blk=5"); }
    { auto a = make_valid_args(); a.n_blk = 8; check_reject(a, "reject n_blk=8"); }
    { auto a = make_valid_args(); a.n_spec = 1; check_reject(a, "reject n_spec=1"); }
    { auto a = make_valid_args(); a.n_reqs = 1; check_reject(a, "reject n_reqs=1"); }
    { auto a = make_valid_args(); a.n_reqs = 65; check_reject(a, "reject n_reqs=65"); }
    { auto a = make_valid_args(); a.n_reqs = 66; check_reject(a, "reject n_reqs=66"); }
    { auto a = make_valid_args(); a.n_reqs = 2; a.pfx_kring[1] = dummy_pk1.ptr; check_reject(a, "reject n_paired=0 distinct pfx_kring"); }
    { auto a = make_valid_args(); a.n_reqs = 2; a.pfx_vring[1] = dummy_pv1.ptr; check_reject(a, "reject n_paired=0 distinct pfx_vring"); }
    { auto a = make_valid_args(); a.n_reqs = 2; a.pfx_tag[1] = dummy_pt1.ptr; check_reject(a, "reject n_paired=0 distinct pfx_tag"); }
    { auto a = make_valid_args(); a.n_reqs = 2; a.pfx_tag[1] = nullptr; check_reject(a, "reject n_paired=0 null vs non-null pfx_tag"); }
    { auto a = make_valid_args(); a.n_reqs = 2; a.pfx_epoch[1] = 2; check_reject(a, "reject n_paired=0 distinct pfx_epoch"); }
    {
        auto a = make_valid_args();
        a.n_reqs = 2;
        a.pfx_kring[0] = nullptr;
        a.pfx_vring[0] = nullptr;
        a.pfx_tag[0] = nullptr;
        a.kring[0] = dummy_pk1.ptr;
        a.vring[0] = dummy_pv1.ptr;
        check_reject(a, "reject n_paired=0 1 null + 1 non-null pfx");
    }
    {
        auto a = make_valid_args();
        for (int r = 0; r < 4; ++r) {
            a.pfx_kring[r] = nullptr;
            a.pfx_vring[r] = nullptr;
            a.pfx_tag[r] = nullptr;
            a.kring[r] = dummy_pk1.ptr;
            a.vring[r] = dummy_pv1.ptr;
        }
        check_reject(a, "reject n_paired=0 all-null pfx_kring");
    }
    { auto a = make_valid_args(); a.pfx_kring[0] = nullptr; check_reject(a, "reject half-null pfx_kring"); }
    { auto a = make_valid_args(); a.pfx_vring[0] = nullptr; check_reject(a, "reject half-null pfx_vring"); }
    { auto a = make_valid_args(); a.kring[0] = dummy_pk1.ptr; a.vring[0] = nullptr; check_reject(a, "reject half-null priv ring"); }
    {
        auto a = make_valid_args();
        a.pfx_kring[0] = nullptr;
        a.pfx_vring[0] = nullptr;
        a.pfx_tag[0] = nullptr;
        check_reject(a, "reject req with neither priv nor pfx ring");
    }
    { auto a = make_valid_args(); a.ao_out = nullptr; check_reject(a, "reject all outputs null"); }
    { auto a = make_valid_args(); a.xq_out = dummy_out.ptr; a.xd_out = nullptr; check_reject(a, "reject xq without xd"); }
    { auto a = make_valid_args(); a.part = nullptr; a.n_chunks = 0; check_reject(a, "reject chunked with null part"); }
    { auto a = make_valid_args(); a.n_chunks = -1; check_reject(a, "reject n_chunks=-1"); }
    { auto a = make_valid_args(); a.n_chunks = 34; check_reject(a, "reject n_chunks=34"); }
    {
        p::metal_df2_attn_cow_pack2_chunks_override(8);
        auto a = make_valid_args();
        a.n_chunks = 4;
        check_reject(a, "reject override=8 exceeding args.n_chunks=4");
        p::metal_df2_attn_cow_pack2_chunks_override(0);
    }

    // Delegated adapt_try(use_cow=true, trim=1) must also fail closed on invalid n_chunks and cap-exceeding override
    auto check_adapt_cow_reject = [&](p::Df2BatchAttnAdaptArgs a, const char* why) {
        const uint64_t d0 = g::metal::stats().dispatches;
        const bool ok = p::metal_df2_batch_attn_adapt_try(a, 256, /*use_cow=*/true, s);
        expect(!ok, why);
        expect(g::metal::stats().dispatches == d0, "rejected adapt_try(use_cow=true) must emit 0 dispatches");
    };
    p::metal_df2_attn_1pass_set_override(1);
    { auto a = make_valid_args(); a.n_chunks = -1; check_adapt_cow_reject(a, "adapt_try(cow,trim) reject n_chunks=-1"); }
    { auto a = make_valid_args(); a.n_chunks = 34; check_adapt_cow_reject(a, "adapt_try(cow,trim) reject n_chunks=34"); }
    {
        p::metal_df2_attn_1pass_set_override(0);
        p::metal_df2_attn_cow_pack2_chunks_override(8);
        auto a = make_valid_args();
        a.n_chunks = 4;
        check_adapt_cow_reject(a, "adapt_try(cow,trim,1pass=0) reject ov=8 with args.n_chunks=4");
        p::metal_df2_attn_cow_pack2_chunks_override(0);
        p::metal_df2_attn_1pass_set_override(1);
    }
    {
        p::metal_df2_attn_cow_pack2_chunks_override(8);
        auto a = make_valid_args();
        a.n_chunks = 4;
        a.part = nullptr;
        check_adapt_cow_reject(a, "adapt_try(cow,trim,1pass=1) reject ov=8 with args.n_chunks=4 null part");
        p::metal_df2_attn_cow_pack2_chunks_override(0);
    }

    // Non-Apple10 fail-closed
    if (is_a10_m4) {
        md::MetalHwTopo a9{};
        a9.gpu_cores = 10;
        a9.gpu_gen = 16;
        a9.is_apple10 = false;
        a9.host_ram_bytes = uint64_t(16) << 30;
        md::set_hw_topo_override_for_test(&a9);
        check_reject(make_valid_args(), "reject on Apple9 topo override");
        md::set_hw_topo_override_for_test(nullptr);
    }

    expect(g::metal::current_allocated_bytes() == alloc_before, "pack2 guards must allocate 0 GPU bytes");
    std::printf("policy_and_guards: %s\n", bad ? "FAIL" : "PASS");
    return bad;
}

// ============================================================================
// Test 2: df2_attn_adapt_batch_f16_mpp n_blk in {2, 3, 4} vs n_blk=8 slice [0..n_blk-1]
// ============================================================================

int test_adapt_causal_trim_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    p::metal_df2_causal_trim_blk_set_override(0);  // Force adapt path (not pack2)
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    struct Case {
        const char* name;
        int n_reqs;
        int n_blk_trim;
        int n_chunks;
        bool use_cow;
        int window;
    };
    const Case cases[] = {
        {"adapt_direct_nocow_b4", 32, 4, 1, false, 0},
        {"adapt_direct_cow_b4",   32, 4, 1, true,  0},
        {"adapt_chunk4_cow_b4",   16, 4, 4, true,  0},
        {"adapt_chunk4_win_b3",   16, 3, 4, true,  128},
        {"adapt_direct_cow_b2",   32, 2, 1, true,  0},
    };

    const int ring_slots = 256;
    const int n_heads = 16;
    const int n_kv = 1;
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const int hq = n_heads * kHd;
    const int kv = n_kv * kHd;

    for (const auto& tc : cases) {
        const int full_B = 8;
        const int trim_B = tc.n_blk_trim;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);

        auto h_q8 = rand_f32(size_t(tc.n_reqs * full_B) * size_t(hq), rng, -0.5f, 0.5f);
        auto h_kb8 = rand_f32(size_t(tc.n_reqs * full_B) * size_t(kv), rng, -0.4f, 0.4f);
        auto h_vb8 = rand_f32(size_t(tc.n_reqs * full_B) * size_t(kv), rng, -0.4f, 0.4f);

        std::vector<float> h_qt(size_t(tc.n_reqs * trim_B) * size_t(hq));
        std::vector<float> h_kbt(size_t(tc.n_reqs * trim_B) * size_t(kv));
        std::vector<float> h_vbt(size_t(tc.n_reqs * trim_B) * size_t(kv));
        for (int r = 0; r < tc.n_reqs; ++r) {
            std::memcpy(&h_qt[size_t(r * trim_B) * size_t(hq)],
                        &h_q8[size_t(r * full_B) * size_t(hq)],
                        size_t(trim_B) * size_t(hq) * sizeof(float));
            std::memcpy(&h_kbt[size_t(r * trim_B) * size_t(kv)],
                        &h_kb8[size_t(r * full_B) * size_t(kv)],
                        size_t(trim_B) * size_t(kv) * sizeof(float));
            std::memcpy(&h_vbt[size_t(r * trim_B) * size_t(kv)],
                        &h_vb8[size_t(r * full_B) * size_t(kv)],
                        size_t(trim_B) * size_t(kv) * sizeof(float));
        }

        auto h_pfx_k = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        auto h_pfx_v = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        std::vector<int64_t> h_pfx_tag(size_t(ring_slots), -1);
        for (int pos = 0; pos < ring_slots; ++pos) h_pfx_tag[size_t(pos)] = (int64_t(2) << 32) | int64_t(pos);

        Buffer d_pfx_k(ring_elems * sizeof(uint16_t));
        Buffer d_pfx_v(ring_elems * sizeof(uint16_t));
        Buffer d_pfx_tag(size_t(ring_slots) * sizeof(int64_t));
        d_pfx_k.put(h_pfx_k.data(), ring_elems * sizeof(uint16_t));
        d_pfx_v.put(h_pfx_v.data(), ring_elems * sizeof(uint16_t));
        d_pfx_tag.put(h_pfx_tag.data(), size_t(ring_slots) * sizeof(int64_t));

        std::vector<std::unique_ptr<Buffer>> d_kr(static_cast<size_t>(tc.n_reqs)), d_vr(static_cast<size_t>(tc.n_reqs)), d_tg(static_cast<size_t>(tc.n_reqs));
        std::vector<int32_t> h_meta(size_t(tc.n_reqs) * 4u, 0);
        for (int r = 0; r < tc.n_reqs; ++r) {
            auto hk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            auto hv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            std::vector<int64_t> htg(size_t(ring_slots), -1);
            const int ep = 1 + (r & 3);
            for (int pos = 0; pos < ring_slots; ++pos) htg[size_t(pos)] = (int64_t(ep) << 32) | int64_t(pos);
            d_kr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_kr[size_t(r)]->put(hk.data(), ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)]->put(hv.data(), ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)]->put(htg.data(), size_t(ring_slots) * sizeof(int64_t));
            h_meta[size_t(r * 4 + 1)] = 150 + (r % 60);  // s
            h_meta[size_t(r * 4 + 2)] = ep;              // priv epoch
            h_meta[size_t(r * 4 + 3)] = 128;             // pfx_s
        }

        Buffer d_q8(h_q8), d_kb8(h_kb8), d_vb8(h_vb8);
        Buffer d_qt(h_qt), d_kbt(h_kbt), d_vbt(h_vbt);
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

        const size_t part_elems = size_t(tc.n_reqs) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        Buffer d_part(part_elems * sizeof(float));

        const size_t out8_n = size_t(tc.n_reqs * full_B) * size_t(hq);
        const size_t outt_n = size_t(tc.n_reqs * trim_B) * size_t(hq);
        const size_t canary_n = 256u;
        const size_t xd_t_n = size_t(tc.n_reqs * trim_B) * size_t(hq >> 5);
        const size_t xd_8_n = size_t(tc.n_reqs * full_B) * size_t(hq >> 5);

        Buffer d_ao8(out8_n * sizeof(float)), d_xh8(out8_n * sizeof(uint16_t));
        Buffer d_xq8(out8_n), d_xd8(xd_8_n * sizeof(float));

        std::vector<float> ao_init(outt_n + canary_n, kCanaryF32);
        std::vector<uint16_t> xh_init(outt_n + canary_n, kCanaryH16);
        std::vector<int8_t> xq_init(outt_n + canary_n, kCanaryI8);
        std::vector<float> xd_init(xd_t_n + canary_n, kCanaryF32);
        Buffer d_aot(ao_init);
        Buffer d_xht(xh_init.size() * sizeof(uint16_t));
        d_xht.put(xh_init.data(), xh_init.size() * sizeof(uint16_t));
        Buffer d_xqt(xq_init.size());
        d_xqt.put(xq_init.data(), xq_init.size());
        Buffer d_xdt(xd_init);

        auto build_args = [&](int blk, const Buffer& dq, const Buffer& dkb, const Buffer& dvb,
                              Buffer& dao, Buffer& dxh, Buffer& dxq, Buffer& dxd) {
            p::Df2BatchAttnAdaptArgs a{};
            a.q = dq.ptr;
            a.kblk = dkb.ptr;
            a.vblk = dvb.ptr;
            a.meta = d_meta.ptr;
            a.part = (tc.n_chunks == 1) ? nullptr : d_part.ptr;
            a.ao_out = dao.ptr;
            a.xh_out = dxh.ptr;
            a.xq_out = dxq.ptr;
            a.xd_out = dxd.ptr;
            for (int r = 0; r < tc.n_reqs; ++r) {
                a.kring[r] = d_kr[size_t(r)]->ptr;
                a.vring[r] = d_vr[size_t(r)]->ptr;
                a.tag[r] = d_tg[size_t(r)]->ptr;
                if (tc.use_cow) {
                    a.pfx_kring[r] = d_pfx_k.ptr;
                    a.pfx_vring[r] = d_pfx_v.ptr;
                    a.pfx_tag[r] = d_pfx_tag.ptr;
                    a.pfx_epoch[r] = 2;
                }
            }
            a.ring_slots = ring_slots;
            a.window = tc.window;
            a.n_heads = n_heads;
            a.n_kv = n_kv;
            a.q_tiles = q_tiles;
            a.n_blk = blk;
            a.is_causal = 1;
            a.n_spec = 0;
            a.n_reqs = tc.n_reqs;
            a.meta_stride = 4;
            a.s_off = 1;
            a.ep_off = 2;
            a.pfx_s_off = 3;
            a.n_chunks = tc.n_chunks;
            return a;
        };

        auto a8 = build_args(full_B, d_q8, d_kb8, d_vb8, d_ao8, d_xh8, d_xq8, d_xd8);
        auto at = build_args(trim_B, d_qt, d_kbt, d_vbt, d_aot, d_xht, d_xqt, d_xdt);
        const bool ok8 = p::metal_df2_batch_attn_adapt_try(a8, h_meta.size() * sizeof(int32_t), tc.use_cow, s);
        const bool okt = p::metal_df2_batch_attn_adapt_try(at, h_meta.size() * sizeof(int32_t), tc.use_cow, s);
        ck(g::stream_synchronize(s));
        if (!ok8 || !okt) {
            std::printf("FAIL %s: launch failed (ok8=%d okt=%d)\n", tc.name, int(ok8), int(okt));
            ++bad;
            continue;
        }

        auto h_ao8 = d_ao8.read<float>(out8_n);
        auto h_xh8 = d_xh8.read<uint16_t>(out8_n);
        auto h_xq8 = d_xq8.read<int8_t>(out8_n);
        auto h_xd8 = d_xd8.read<float>(xd_8_n);

        auto h_aot = d_aot.read<float>(outt_n + canary_n);
        auto h_xht = d_xht.read<uint16_t>(outt_n + canary_n);
        auto h_xqt = d_xqt.read<int8_t>(outt_n + canary_n);
        auto h_xdt = d_xdt.read<float>(xd_t_n + canary_n);

        // Slice [0..trim_B-1] per request from full B=8 reference
        std::vector<float> ref_ao(outt_n);
        std::vector<uint16_t> ref_xh(outt_n);
        std::vector<int8_t> ref_xq(outt_n);
        std::vector<float> ref_xd(xd_t_n);
        for (int r = 0; r < tc.n_reqs; ++r) {
            std::memcpy(&ref_ao[size_t(r * trim_B) * size_t(hq)],
                        &h_ao8[size_t(r * full_B) * size_t(hq)],
                        size_t(trim_B) * size_t(hq) * sizeof(float));
            std::memcpy(&ref_xh[size_t(r * trim_B) * size_t(hq)],
                        &h_xh8[size_t(r * full_B) * size_t(hq)],
                        size_t(trim_B) * size_t(hq) * sizeof(uint16_t));
            std::memcpy(&ref_xq[size_t(r * trim_B) * size_t(hq)],
                        &h_xq8[size_t(r * full_B) * size_t(hq)],
                        size_t(trim_B) * size_t(hq));
            std::memcpy(&ref_xd[size_t(r * trim_B) * size_t(hq >> 5)],
                        &h_xd8[size_t(r * full_B) * size_t(hq >> 5)],
                        size_t(trim_B) * size_t(hq >> 5) * sizeof(float));
        }

        const auto dao = compare_f32(h_aot, ref_ao, outt_n);
        const auto dxh = compare_f16(h_xht, ref_xh, outt_n);
        const auto dq8 = compare_q8_dequant(h_xqt, h_xdt, ref_xq, ref_xd, outt_n);

        int canary_bad = 0;
        for (size_t i = 0; i < canary_n; ++i) {
            if (h_aot[outt_n + i] != kCanaryF32) ++canary_bad;
            if (h_xht[outt_n + i] != kCanaryH16) ++canary_bad;
            if (h_xqt[outt_n + i] != kCanaryI8) ++canary_bad;
            if (h_xdt[xd_t_n + i] != kCanaryF32) ++canary_bad;
        }

        const bool ok = (dao.nonfin == 0 && dxh.nonfin == 0 && dq8.nonfin == 0 &&
                         dao.max_abs < 1e-5f && dxh.max_abs < 2e-3f && dq8.max_abs < 2e-2f &&
                         canary_bad == 0);
        std::printf("%s: %s (ao=%.3e xh=%.3e q8=%.3e canary_bad=%d)\n",
                    tc.name, ok ? "PASS" : "FAIL", dao.max_abs, dxh.max_abs, dq8.max_abs, canary_bad);
        if (!ok) ++bad;
    }
    return bad;
}

// ============================================================================
// Test 3: df2_attn_cow_pack2 vs df2_attn_adapt_batch_f16_mpp Parity & Edge Cases
// ============================================================================

struct Pack2Case {
    const char* name;
    int n_reqs;
    int ring_slots;
    int window;
    int n_heads;
    int n_kv;
    int n_blk;
    int is_causal;
    int pack2_chunks_ov;  // 0 = auto, >0 = explicit
    int adapt_chunks;     // reference adapt chunk count
    bool null_priv_rings;
    bool untagged_pfx;
    bool static_pfx_s;
    bool inject_stale_tags;
    bool two_prefix_groups;
    std::vector<int> s_vec;
    std::vector<int> pfx_s_vec;
};

int run_pack2_case(g::Stream s, std::mt19937& rng, const Pack2Case& tc) {
    ResetOverrides guard;
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    const int gqa = tc.n_heads / tc.n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = tc.n_kv * q_tiles;
    const int hq = tc.n_heads * kHd;
    const int kv = tc.n_kv * kHd;
    const size_t ring_elems = size_t(tc.n_kv) * size_t(tc.ring_slots) * size_t(kHd);

    const size_t q_n = size_t(tc.n_reqs * tc.n_blk) * size_t(hq);
    const size_t kvb_n = size_t(tc.n_reqs * tc.n_blk) * size_t(kv);
    const size_t xd_n = size_t(tc.n_reqs * tc.n_blk) * size_t(hq >> 5);
    const size_t canary_n = 256u;

    auto h_q = rand_f32(q_n, rng, -0.5f, 0.5f);
    auto h_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
    auto h_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);

    const int n_pfx_groups = tc.two_prefix_groups ? 2 : 1;
    std::vector<std::unique_ptr<Buffer>> d_pk(static_cast<size_t>(n_pfx_groups)), d_pv(static_cast<size_t>(n_pfx_groups)), d_pt(static_cast<size_t>(n_pfx_groups));
    const int pfx_epochs[2] = {3, 7};
    for (int g = 0; g < n_pfx_groups; ++g) {
        auto hpk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        auto hpv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        d_pk[size_t(g)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_pv[size_t(g)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_pk[size_t(g)]->put(hpk.data(), ring_elems * sizeof(uint16_t));
        d_pv[size_t(g)]->put(hpv.data(), ring_elems * sizeof(uint16_t));
        if (!tc.untagged_pfx) {
            std::vector<int64_t> hpt(size_t(tc.ring_slots), -1);
            for (int pos = 0; pos < tc.ring_slots; ++pos) {
                if (tc.inject_stale_tags && (pos % 19 == 5)) {
                    hpt[size_t(pos)] = (int64_t(pfx_epochs[g] + 1) << 32) | int64_t(pos);
                } else {
                    hpt[size_t(pos)] = (int64_t(pfx_epochs[g]) << 32) | int64_t(pos);
                }
            }
            d_pt[size_t(g)] = std::make_unique<Buffer>(size_t(tc.ring_slots) * sizeof(int64_t));
            d_pt[size_t(g)]->put(hpt.data(), size_t(tc.ring_slots) * sizeof(int64_t));
        }
    }

    std::vector<std::unique_ptr<Buffer>> d_kr(static_cast<size_t>(tc.n_reqs)), d_vr(static_cast<size_t>(tc.n_reqs)), d_tg(static_cast<size_t>(tc.n_reqs));
    std::vector<int32_t> h_meta(size_t(tc.n_reqs) * 4u, 0);
    if (!tc.null_priv_rings) {
        // Generate one template and vary per request cleanly without slow RNG overhead at 64K
        auto hk_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        auto hv_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        for (int r = 0; r < tc.n_reqs; ++r) {
            const int ep = 11 + (r & 7);
            std::vector<int64_t> htg(size_t(tc.ring_slots), -1);
            const int s_r = tc.s_vec[size_t(r)];
            const int lo_r = (tc.window > 0 && s_r - (tc.window - 1) > 0) ? (s_r - (tc.window - 1)) : 0;
            for (int pos = lo_r; pos < s_r; ++pos) {
                const int slot = pos % tc.ring_slots;
                if (tc.inject_stale_tags && (pos % 23 == 7)) {
                    htg[size_t(slot)] = -1;
                } else {
                    htg[size_t(slot)] = (int64_t(ep) << 32) | int64_t(pos);
                }
            }
            // Perturb private suffix region per request so r0 and r1 have distinct private KV entries
            if (tc.ring_slots <= 512) {
                hk_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                hv_tpl = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            } else {
                const int p_mid = std::max(0, std::min(tc.ring_slots - 1, s_r - 1));
                const size_t slot_start = size_t(std::max(0, p_mid - 128));
                const size_t patch_off = (slot_start * size_t(kHd)) % ring_elems;
                const size_t patch_len = std::min<size_t>(16384u, ring_elems - patch_off);
                auto pk = f32_to_f16_vec(rand_f32(patch_len, rng, -0.4f, 0.4f));
                auto pv = f32_to_f16_vec(rand_f32(patch_len, rng, -0.4f, 0.4f));
                std::memcpy(hk_tpl.data() + patch_off, pk.data(), patch_len * sizeof(uint16_t));
                std::memcpy(hv_tpl.data() + patch_off, pv.data(), patch_len * sizeof(uint16_t));
            }
            d_kr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(tc.ring_slots) * sizeof(int64_t));
            d_kr[size_t(r)]->put(hk_tpl.data(), ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)]->put(hv_tpl.data(), ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)]->put(htg.data(), size_t(tc.ring_slots) * sizeof(int64_t));
            h_meta[size_t(r * 4 + 2)] = ep;
        }
    }
    for (int r = 0; r < tc.n_reqs; ++r) {
        h_meta[size_t(r * 4 + 1)] = tc.s_vec[size_t(r)];
        h_meta[size_t(r * 4 + 3)] = tc.pfx_s_vec[size_t(r)];
    }

    Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);
    Buffer d_meta(h_meta.size() * sizeof(int32_t));
    d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

    const int eff_p2_chunks = p::metal_df2_attn_cow_pack2_select_chunks(tc.n_reqs, n_tiles, tc.pack2_chunks_ov > 0 ? tc.pack2_chunks_ov : 0);
    const int max_chunks_needed = std::max(tc.adapt_chunks, std::max(eff_p2_chunks, tc.pack2_chunks_ov));
    const size_t part_elems = size_t(tc.n_reqs) * size_t(std::max(1, max_chunks_needed)) * size_t(n_tiles) * 32u * 130u;
    Buffer d_part(part_elems * sizeof(float));

    Buffer d_ao_ref(q_n * sizeof(float)), d_xh_ref(q_n * sizeof(uint16_t));
    Buffer d_xq_ref(q_n), d_xd_ref(xd_n * sizeof(float));

    std::vector<float> ao_init(q_n + canary_n, kCanaryF32);
    std::vector<uint16_t> xh_init(q_n + canary_n, kCanaryH16);
    std::vector<int8_t> xq_init(q_n + canary_n, kCanaryI8);
    std::vector<float> xd_init(xd_n + canary_n, kCanaryF32);
    Buffer d_ao_p2(ao_init);
    Buffer d_xh_p2(xh_init.size() * sizeof(uint16_t));
    d_xh_p2.put(xh_init.data(), xh_init.size() * sizeof(uint16_t));
    Buffer d_xq_p2(xq_init.size());
    d_xq_p2.put(xq_init.data(), xq_init.size());
    Buffer d_xd_p2(xd_init);

    auto make_args = [&](int n_chunks, Buffer& dao, Buffer& dxh, Buffer& dxq, Buffer& dxd) {
        p::Df2BatchAttnAdaptArgs a{};
        a.q = d_q.ptr;
        a.kblk = d_kb.ptr;
        a.vblk = d_vb.ptr;
        a.meta = d_meta.ptr;
        a.part = (n_chunks == 1) ? nullptr : d_part.ptr;
        a.ao_out = dao.ptr;
        a.xh_out = dxh.ptr;
        a.xq_out = dxq.ptr;
        a.xd_out = dxd.ptr;
        for (int r = 0; r < tc.n_reqs; ++r) {
            if (!tc.null_priv_rings) {
                a.kring[r] = d_kr[size_t(r)]->ptr;
                a.vring[r] = d_vr[size_t(r)]->ptr;
                a.tag[r] = d_tg[size_t(r)]->ptr;
            }
            const int pg = tc.two_prefix_groups ? ((r / 2) & 1) : 0;
            a.pfx_kring[r] = d_pk[size_t(pg)]->ptr;
            a.pfx_vring[r] = d_pv[size_t(pg)]->ptr;
            a.pfx_tag[r] = tc.untagged_pfx ? nullptr : d_pt[size_t(pg)]->ptr;
            a.pfx_s[r] = tc.pfx_s_vec[size_t(r)];
            a.pfx_epoch[r] = pfx_epochs[pg];
        }
        a.ring_slots = tc.ring_slots;
        a.window = tc.window;
        a.n_heads = tc.n_heads;
        a.n_kv = tc.n_kv;
        a.q_tiles = q_tiles;
        a.n_blk = tc.n_blk;
        a.is_causal = tc.is_causal;
        a.n_spec = 0;
        a.n_reqs = tc.n_reqs;
        a.meta_stride = 4;
        a.s_off = 1;
        a.ep_off = 2;
        a.pfx_s_off = tc.static_pfx_s ? -1 : 3;
        a.n_chunks = n_chunks;
        return a;
    };

    // Reference: df2_attn_adapt_batch_f16_mpp (trim OFF)
    p::metal_df2_causal_trim_blk_set_override(0);
    p::metal_df2_attn_cow_pack2_chunks_override(0);
    ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
    auto a_ref = make_args(tc.adapt_chunks, d_ao_ref, d_xh_ref, d_xq_ref, d_xd_ref);
    const bool ok_ref = p::metal_df2_batch_attn_adapt_try(a_ref, h_meta.size() * sizeof(int32_t), true, s);
    ck(g::stream_synchronize(s));

    // Candidate: df2_attn_cow_pack2 (trim ON, via adapt_try delegation!)
    p::metal_df2_causal_trim_blk_set_override(1);
    p::metal_df2_attn_cow_pack2_chunks_override(tc.pack2_chunks_ov);
    const int want_c = p::metal_df2_attn_cow_pack2_select_chunks(tc.n_reqs, n_tiles, 0);
    ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
    const size_t alloc_before = g::metal::current_allocated_bytes();
    const uint64_t disp_before = g::metal::stats().dispatches;
    auto a_p2 = make_args(want_c == 1 ? 1 : 0, d_ao_p2, d_xh_p2, d_xq_p2, d_xd_p2);
    const bool ok_p2 = p::metal_df2_batch_attn_adapt_try(a_p2, h_meta.size() * sizeof(int32_t), true, s);
    const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
    const size_t alloc_after = g::metal::current_allocated_bytes();
    ck(g::stream_synchronize(s));

    if (!ok_ref || !ok_p2) {
        std::printf("FAIL %s: launch failed (ref=%d p2=%d)\n", tc.name, int(ok_ref), int(ok_p2));
        return 1;
    }

    auto h_ao_ref = d_ao_ref.read<float>(q_n);
    auto h_xh_ref = d_xh_ref.read<uint16_t>(q_n);
    auto h_xq_ref = d_xq_ref.read<int8_t>(q_n);
    auto h_xd_ref = d_xd_ref.read<float>(xd_n);

    auto h_ao_p2 = d_ao_p2.read<float>(q_n + canary_n);
    auto h_xh_p2 = d_xh_p2.read<uint16_t>(q_n + canary_n);
    auto h_xq_p2 = d_xq_p2.read<int8_t>(q_n + canary_n);
    auto h_xd_p2 = d_xd_p2.read<float>(xd_n + canary_n);

    const auto dao = compare_f32(h_ao_p2, h_ao_ref, q_n);
    const auto dxh = compare_f16(h_xh_p2, h_xh_ref, q_n);
    const auto dq8 = compare_q8_dequant(h_xq_p2, h_xd_p2, h_xq_ref, h_xd_ref, q_n);

    int canary_bad = 0;
    for (size_t i = 0; i < canary_n; ++i) {
        if (h_ao_p2[q_n + i] != kCanaryF32) ++canary_bad;
        if (h_xh_p2[q_n + i] != kCanaryH16) ++canary_bad;
        if (h_xq_p2[q_n + i] != kCanaryI8) ++canary_bad;
        if (h_xd_p2[xd_n + i] != kCanaryF32) ++canary_bad;
    }
    const uint64_t expect_disp = (want_c == 1) ? 1ULL : 2ULL;
    const bool ok = (dao.nonfin == 0 && dxh.nonfin == 0 && dq8.nonfin == 0 &&
                     dao.max_abs < 5e-5f && dxh.max_abs < 2e-3f && dq8.max_abs < 2e-2f &&
                     canary_bad == 0 && disp_delta == expect_disp && alloc_after == alloc_before);
    std::printf("%s (c=%d, disp=%llu): %s (ao=%.3e xh=%.3e q8=%.3e canary=%d extra_bytes=%zu)\n",
                tc.name, want_c, static_cast<unsigned long long>(disp_delta),
                ok ? "PASS" : "FAIL", dao.max_abs, dxh.max_abs, dq8.max_abs,
                canary_bad, alloc_after - alloc_before);
    return ok ? 0 : 1;
}

int test_pack2_vs_adapt_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;

    // 1. 64x4K DirectOut (n_blk=4, c=1)
    {
        Pack2Case tc{};
        tc.name = "pack2_64x4K_direct_c1";
        tc.n_reqs = 64; tc.ring_slots = 4096; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.pack2_chunks_ov = 0; tc.adapt_chunks = 1;
        tc.s_vec.resize(64); tc.pfx_s_vec.resize(64);
        for (int r = 0; r < 64; ++r) {
            tc.pfx_s_vec[size_t(r)] = 3840;
            tc.s_vec[size_t(r)] = 3840 + (r % 97);  // includes 0 suffix, 1 suffix, >32, >64
        }
        bad += run_pack2_case(s, rng, tc);
    }

    // 2. 16x32K Chunk (c=2 explicit AND c=4 auto [128 TGs])
    for (int ov : {2, 0}) {
        Pack2Case tc{};
        tc.name = (ov == 2) ? "pack2_16x32K_chunk_c2" : "pack2_16x32K_chunk_c4";
        tc.n_reqs = 16; tc.ring_slots = 32768; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.pack2_chunks_ov = ov; tc.adapt_chunks = 4;
        tc.s_vec.resize(16); tc.pfx_s_vec.resize(16);
        const int suf[16] = {0, 1, 17, 32, 33, 64, 65, 99, 0, 7, 31, 48, 80, 111, 128, 3};
        for (int r = 0; r < 16; ++r) {
            tc.pfx_s_vec[size_t(r)] = 32000;
            tc.s_vec[size_t(r)] = 32000 + suf[r];
        }
        bad += run_pack2_case(s, rng, tc);
    }

    // 3. 8x64K Chunk (c=8 auto [128 TGs], window=0 AND window=1024, differing s[0]!=s[1] and lo[0]!=lo[1])
    {
        Pack2Case tc{};
        tc.name = "pack2_8x64K_chunk_c8_nowin";
        tc.n_reqs = 8; tc.ring_slots = 65536; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.pack2_chunks_ov = 0; tc.adapt_chunks = 4;
        tc.s_vec = {64000, 64045, 64010, 64120, 63950, 64033, 64000, 64001};
        tc.pfx_s_vec = {64000, 64000, 64000, 64000, 64000, 64000, 64000, 64000};
        bad += run_pack2_case(s, rng, tc);
    }
    {
        Pack2Case tc{};
        tc.name = "pack2_8x64K_chunk_c8_win1024";
        tc.n_reqs = 8; tc.ring_slots = 65536; tc.window = 1024;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.pack2_chunks_ov = 0; tc.adapt_chunks = 4;
        // Exercises all 4 (has_pfx0, has_pfx1) states under sliding window=1024 with pfx_s=64000:
        // pair 0: both overlap prefix with differing lo0!=lo1
        // pair 1: only r0 overlaps prefix (lo0=63077 < 64000, lo1=64177 > 64000)
        // pair 2: only r1 overlaps prefix (lo0=64277 > 64000, lo1=63057 < 64000)
        // pair 3: neither overlaps prefix (both lo > 64000)
        tc.s_vec = {64050, 64400, 64100, 65200, 65300, 64080, 65300, 65350};
        tc.pfx_s_vec = {64000, 64000, 64000, 64000, 64000, 64000, 64000, 64000};
        bad += run_pack2_case(s, rng, tc);
    }

    // 4. Edge cases (n_blk=2 & 3, pfx_s=0, s==pfx_s null priv rings, pfx_s>s, pfx_s_off=-1,
    //    untagged prefix, stale tags, non-causal, 2 distinct prefix groups, multi-KV)
    for (int ov : {1, 4}) {
        const char* suf = (ov == 1) ? "direct" : "chunk4";
        {
            Pack2Case tc{};
            std::string nm = std::string("pack2_edge_b2_mixed_") + suf;
            tc.name = nm.c_str();
            tc.n_reqs = 6; tc.ring_slots = 256; tc.window = 0;
            tc.n_heads = 16; tc.n_kv = 2; tc.n_blk = 2; tc.is_causal = 1;
            tc.pack2_chunks_ov = ov; tc.adapt_chunks = ov;
            tc.inject_stale_tags = true; tc.two_prefix_groups = true;
            // Includes pfx_s=0, s==pfx_s, pfx_s>s, and differing s within each pair
            tc.s_vec = {120, 64, 96, 96, 80, 150};
            tc.pfx_s_vec = {0, 0, 96, 96, 140, 100};
            bad += run_pack2_case(s, rng, tc);
        }
        {
            Pack2Case tc{};
            std::string nm = std::string("pack2_edge_b3_nullpriv_static_") + suf;
            tc.name = nm.c_str();
            tc.n_reqs = 4; tc.ring_slots = 256; tc.window = 0;
            tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 3; tc.is_causal = 0;
            tc.pack2_chunks_ov = ov; tc.adapt_chunks = ov;
            tc.null_priv_rings = true; tc.static_pfx_s = true;
            // s == pfx_s and pfx_s > s with null private rings
            tc.s_vec = {128, 90, 64, 200};
            tc.pfx_s_vec = {128, 128, 100, 200};
            bad += run_pack2_case(s, rng, tc);
        }
        {
            Pack2Case tc{};
            std::string nm = std::string("pack2_edge_b4_untagged_pfx0_") + suf;
            tc.name = nm.c_str();
            tc.n_reqs = 4; tc.ring_slots = 256; tc.window = 96;
            tc.n_heads = 8; tc.n_kv = 2; tc.n_blk = 4; tc.is_causal = 1;
            tc.pack2_chunks_ov = ov; tc.adapt_chunks = ov;
            tc.untagged_pfx = true;
            tc.s_vec = {180, 40, 200, 110};
            tc.pfx_s_vec = {0, 50, 160, 0};
            bad += run_pack2_case(s, rng, tc);
        }
    }

    return bad;
}

// ============================================================================
// Test 3b: Homogeneous-Subset Pairing, Odd n_reqs, Unshared Singletons & Mixed ICB
// ============================================================================

struct SubsetCase {
    const char* name;
    int n_reqs;
    int ring_slots;
    int window;
    int n_heads;
    int n_kv;
    int n_blk;
    int is_causal;
    int n_groups_expect;
    int pack2_chunks_ov;  // 0 = auto, >0 = explicit
    int adapt_chunks;
    std::vector<int> pfx_group;  // -1 = unshared (pfx_kring=nullptr), >=0 = shared prefix id
    std::vector<int> s_vec;
    std::vector<int> pfx_s_vec;
    std::vector<bool> null_priv;  // optional per-req flag: true -> kring/vring/tag = nullptr
};

int run_subset_case(g::Stream s, std::mt19937& rng, const SubsetCase& tc) {
    ResetOverrides guard;
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    const int gqa = tc.n_heads / tc.n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = tc.n_kv * q_tiles;
    const int hq = tc.n_heads * kHd;
    const int kv = tc.n_kv * kHd;
    const size_t ring_elems = size_t(tc.n_kv) * size_t(tc.ring_slots) * size_t(kHd);

    const size_t q_n = size_t(tc.n_reqs * tc.n_blk) * size_t(hq);
    const size_t kvb_n = size_t(tc.n_reqs * tc.n_blk) * size_t(kv);
    const size_t xd_n = size_t(tc.n_reqs * tc.n_blk) * size_t(hq >> 5);
    const size_t canary_n = 256u;

    auto h_q = rand_f32(q_n, rng, -0.5f, 0.5f);
    auto h_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
    auto h_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);

    int max_pg = -1;
    for (int pg : tc.pfx_group) max_pg = std::max(max_pg, pg);
    const int n_pfx_groups = std::max(1, max_pg + 1);
    const size_t n_pfx_sz = static_cast<size_t>(n_pfx_groups);
    std::vector<std::unique_ptr<Buffer>> d_pk(n_pfx_sz);
    std::vector<std::unique_ptr<Buffer>> d_pv(n_pfx_sz);
    std::vector<std::unique_ptr<Buffer>> d_pt(n_pfx_sz);
    std::vector<int> pfx_epochs(size_t(n_pfx_groups), 0);
    for (int g = 0; g < n_pfx_groups; ++g) {
        pfx_epochs[size_t(g)] = 3 + g * 4;
        int pfx_hi = tc.ring_slots;
        for (int r = 0; r < tc.n_reqs; ++r) {
            if (tc.pfx_group[size_t(r)] == g) {
                pfx_hi = std::max(pfx_hi, tc.pfx_s_vec[size_t(r)]);
            }
        }
        const int pfx_lo = std::max(0, pfx_hi - tc.ring_slots);
        auto hpk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        auto hpv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
        std::vector<int64_t> hpt(size_t(tc.ring_slots), -1);
        for (int pos = pfx_lo; pos < pfx_hi; ++pos) {
            hpt[size_t(pos % tc.ring_slots)] = (int64_t(pfx_epochs[size_t(g)]) << 32) | int64_t(pos);
        }
        d_pk[size_t(g)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_pv[size_t(g)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
        d_pt[size_t(g)] = std::make_unique<Buffer>(size_t(tc.ring_slots) * sizeof(int64_t));
        d_pk[size_t(g)]->put(hpk.data(), ring_elems * sizeof(uint16_t));
        d_pv[size_t(g)]->put(hpv.data(), ring_elems * sizeof(uint16_t));
        d_pt[size_t(g)]->put(hpt.data(), size_t(tc.ring_slots) * sizeof(int64_t));
    }

    std::vector<std::unique_ptr<Buffer>> d_kr(size_t(tc.n_reqs));
    std::vector<std::unique_ptr<Buffer>> d_vr(size_t(tc.n_reqs));
    std::vector<std::unique_ptr<Buffer>> d_tg(size_t(tc.n_reqs));
    std::vector<int32_t> h_meta(size_t(tc.n_reqs) * 4u, 0);

    // Build distinct private rings quickly even at 32K by tiling a 128K random pool at per-request offsets.
    constexpr size_t kPoolElems = 131072u;
    std::vector<uint16_t> pool_k, pool_v, buf_k, buf_v;
    if (tc.ring_slots > 512) {
        pool_k = f32_to_f16_vec(rand_f32(kPoolElems, rng, -0.4f, 0.4f));
        pool_v = f32_to_f16_vec(rand_f32(kPoolElems, rng, -0.4f, 0.4f));
        buf_k.resize(ring_elems);
        buf_v.resize(ring_elems);
    }
    for (int r = 0; r < tc.n_reqs; ++r) {
        const int ep = 11 + (r & 7);
        const int s_r = tc.s_vec[size_t(r)];
        const bool no_priv = !tc.null_priv.empty() && tc.null_priv[size_t(r)];
        if (!no_priv) {
            const int lo_r = (tc.window > 0 && s_r - (tc.window - 1) > 0) ? (s_r - (tc.window - 1)) : 0;
            std::vector<int64_t> htg(size_t(tc.ring_slots), -1);
            for (int pos = lo_r; pos < s_r; ++pos) {
                htg[size_t(pos % tc.ring_slots)] = (int64_t(ep) << 32) | int64_t(pos);
            }
            d_kr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_vr[size_t(r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(tc.ring_slots) * sizeof(int64_t));
            if (tc.ring_slots <= 512) {
                auto hk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                auto hv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                d_kr[size_t(r)]->put(hk.data(), ring_elems * sizeof(uint16_t));
                d_vr[size_t(r)]->put(hv.data(), ring_elems * sizeof(uint16_t));
            } else {
                const size_t base_off = (size_t(r) * 7919u) & 65535u;
                for (size_t pos = 0; pos < ring_elems; pos += 65536u) {
                    const size_t chunk = std::min<size_t>(65536u, ring_elems - pos);
                    const size_t src_off = (base_off + (pos >> 16) * 257u) & 65535u;
                    std::memcpy(buf_k.data() + pos, pool_k.data() + src_off, chunk * sizeof(uint16_t));
                    std::memcpy(buf_v.data() + pos, pool_v.data() + src_off, chunk * sizeof(uint16_t));
                }
                d_kr[size_t(r)]->put(buf_k.data(), ring_elems * sizeof(uint16_t));
                d_vr[size_t(r)]->put(buf_v.data(), ring_elems * sizeof(uint16_t));
            }
            d_tg[size_t(r)]->put(htg.data(), size_t(tc.ring_slots) * sizeof(int64_t));
        }
        h_meta[size_t(r * 4 + 1)] = s_r;
        h_meta[size_t(r * 4 + 2)] = ep;
        h_meta[size_t(r * 4 + 3)] = tc.pfx_s_vec[size_t(r)];
    }

    Buffer d_q(h_q), d_kb(h_kb), d_vb(h_vb);
    Buffer d_meta(h_meta.size() * sizeof(int32_t));
    d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

    p::metal_df2_attn_cow_pack2_chunks_override(tc.pack2_chunks_ov);
    const int want_c = p::metal_df2_attn_cow_pack2_select_chunks_groups(tc.n_groups_expect, n_tiles, 0);
    p::metal_df2_attn_cow_pack2_chunks_override(0);
    const int max_chunks_needed = std::max(tc.adapt_chunks, std::max(want_c, tc.pack2_chunks_ov));
    const size_t part_elems = size_t(tc.n_reqs) * size_t(std::max(1, max_chunks_needed)) * size_t(n_tiles) * 32u * 130u;
    Buffer d_part(part_elems * sizeof(float));

    Buffer d_ao_ref(q_n * sizeof(float)), d_xh_ref(q_n * sizeof(uint16_t));
    Buffer d_xq_ref(q_n), d_xd_ref(xd_n * sizeof(float));

    std::vector<float> ao_init(q_n + canary_n, kCanaryF32);
    std::vector<uint16_t> xh_init(q_n + canary_n, kCanaryH16);
    std::vector<int8_t> xq_init(q_n + canary_n, kCanaryI8);
    std::vector<float> xd_init(xd_n + canary_n, kCanaryF32);
    Buffer d_ao_p2(ao_init);
    Buffer d_xh_p2(xh_init.size() * sizeof(uint16_t));
    d_xh_p2.put(xh_init.data(), xh_init.size() * sizeof(uint16_t));
    Buffer d_xq_p2(xq_init.size());
    d_xq_p2.put(xq_init.data(), xq_init.size());
    Buffer d_xd_p2(xd_init);

    auto make_args = [&](int n_chunks, Buffer& dao, Buffer& dxh, Buffer& dxq, Buffer& dxd) {
        p::Df2BatchAttnAdaptArgs a{};
        a.q = d_q.ptr;
        a.kblk = d_kb.ptr;
        a.vblk = d_vb.ptr;
        a.meta = d_meta.ptr;
        a.part = (n_chunks == 1) ? nullptr : d_part.ptr;
        a.ao_out = dao.ptr;
        a.xh_out = dxh.ptr;
        a.xq_out = dxq.ptr;
        a.xd_out = dxd.ptr;
        for (int r = 0; r < tc.n_reqs; ++r) {
            if (d_kr[size_t(r)]) {
                a.kring[r] = d_kr[size_t(r)]->ptr;
                a.vring[r] = d_vr[size_t(r)]->ptr;
                a.tag[r] = d_tg[size_t(r)]->ptr;
            }
            const int pg = tc.pfx_group[size_t(r)];
            if (pg >= 0) {
                a.pfx_kring[r] = d_pk[size_t(pg)]->ptr;
                a.pfx_vring[r] = d_pv[size_t(pg)]->ptr;
                a.pfx_tag[r] = d_pt[size_t(pg)]->ptr;
                a.pfx_s[r] = tc.pfx_s_vec[size_t(r)];
                a.pfx_epoch[r] = pfx_epochs[size_t(pg)];
            }
        }
        a.ring_slots = tc.ring_slots;
        a.window = tc.window;
        a.n_heads = tc.n_heads;
        a.n_kv = tc.n_kv;
        a.q_tiles = q_tiles;
        a.n_blk = tc.n_blk;
        a.is_causal = tc.is_causal;
        a.n_spec = 0;
        a.n_reqs = tc.n_reqs;
        a.meta_stride = 4;
        a.s_off = 1;
        a.ep_off = 2;
        a.pfx_s_off = 3;
        a.n_chunks = n_chunks;
        return a;
    };

    // Baseline: df2_attn_adapt_batch_f16_mpp (trim OFF)
    p::metal_df2_causal_trim_blk_set_override(0);
    p::metal_df2_attn_cow_pack2_chunks_override(0);
    ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
    auto a_ref = make_args(tc.adapt_chunks, d_ao_ref, d_xh_ref, d_xq_ref, d_xd_ref);
    const bool ok_ref = p::metal_df2_batch_attn_adapt_try(a_ref, h_meta.size() * sizeof(int32_t), true, s);
    ck(g::stream_synchronize(s));

    // Candidate: direct metal_df2_attn_cow_pack2_try() (trim ON)
    p::metal_df2_causal_trim_blk_set_override(1);
    p::metal_df2_attn_cow_pack2_chunks_override(tc.pack2_chunks_ov);
    ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
    const size_t alloc_before = g::metal::current_allocated_bytes();
    const uint64_t disp_before = g::metal::stats().dispatches;
    auto a_p2 = make_args(want_c == 1 ? 1 : 0, d_ao_p2, d_xh_p2, d_xq_p2, d_xd_p2);
    const bool ok_p2 = p::metal_df2_attn_cow_pack2_try(a_p2, h_meta.size() * sizeof(int32_t), s);
    const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
    const size_t alloc_after = g::metal::current_allocated_bytes();
    ck(g::stream_synchronize(s));

    if (!ok_ref || !ok_p2) {
        std::printf("FAIL %s: launch failed (ref=%d p2=%d)\n", tc.name, int(ok_ref), int(ok_p2));
        return 1;
    }

    auto h_ao_ref = d_ao_ref.read<float>(q_n);
    auto h_xh_ref = d_xh_ref.read<uint16_t>(q_n);
    auto h_xq_ref = d_xq_ref.read<int8_t>(q_n);
    auto h_xd_ref = d_xd_ref.read<float>(xd_n);

    auto h_ao_p2 = d_ao_p2.read<float>(q_n + canary_n);
    auto h_xh_p2 = d_xh_p2.read<uint16_t>(q_n + canary_n);
    auto h_xq_p2 = d_xq_p2.read<int8_t>(q_n + canary_n);
    auto h_xd_p2 = d_xd_p2.read<float>(xd_n + canary_n);

    const auto dao = compare_f32(h_ao_p2, h_ao_ref, q_n);
    const auto dxh = compare_f16(h_xh_p2, h_xh_ref, q_n);
    const auto dq8 = compare_q8_dequant(h_xq_p2, h_xd_p2, h_xq_ref, h_xd_ref, q_n);

    int canary_bad = 0;
    for (size_t i = 0; i < canary_n; ++i) {
        if (h_ao_p2[q_n + i] != kCanaryF32) ++canary_bad;
        if (h_xh_p2[q_n + i] != kCanaryH16) ++canary_bad;
        if (h_xq_p2[q_n + i] != kCanaryI8) ++canary_bad;
        if (h_xd_p2[xd_n + i] != kCanaryF32) ++canary_bad;
    }
    const uint64_t expect_disp = (want_c == 1) ? 1ULL : 2ULL;
    const bool ok = (dao.nonfin == 0 && dxh.nonfin == 0 && dq8.nonfin == 0 &&
                     dao.max_abs < 5e-5f && dxh.max_abs < 2e-3f && dq8.max_abs < 2e-2f &&
                     canary_bad == 0 && disp_delta == expect_disp && alloc_after == alloc_before);
    std::printf("%s (g=%d, c=%d, disp=%llu): %s (ao=%.3e xh=%.3e q8=%.3e canary=%d extra_bytes=%zu)\n",
                tc.name, tc.n_groups_expect, want_c, static_cast<unsigned long long>(disp_delta),
                ok ? "PASS" : "FAIL", dao.max_abs, dxh.max_abs, dq8.max_abs,
                canary_bad, alloc_after - alloc_before);
    return ok ? 0 : 1;
}

int test_pack2_subset_and_singleton_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;

    // 1. Live 16x32K repro: reqs {0, 3} unshared (pfx=nullptr, full private ring),
    //    remaining 14 share pfx0 -> 7 pairs + 2 unshared singletons (n_groups = 9), c=1 and c=4 (auto).
    for (int ov : {1, 0}) {
        SubsetCase tc{};
        tc.name = (ov == 1) ? "pack2_subset_16x32K_14cow_2unshared_c1"
                            : "pack2_subset_16x32K_14cow_2unshared_c4";
        tc.n_reqs = 16; tc.ring_slots = 32768; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.n_groups_expect = 9;
        tc.pack2_chunks_ov = ov; tc.adapt_chunks = (ov == 1) ? 1 : 4;
        tc.pfx_group = {-1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const int suf[16] = {10, 0, 17, 45, 32, 33, 64, 65, 99, 0, 7, 31, 48, 80, 111, 3};
        tc.s_vec.resize(16);
        tc.pfx_s_vec.resize(16);
        for (int r = 0; r < 16; ++r) {
            tc.s_vec[size_t(r)] = 32000 + suf[r];
            // Include non-zero dummy meta[pfx_s_off] on req 0 to prove kernel forces ps_m = 0 when pfx_kring == nullptr.
            tc.pfx_s_vec[size_t(r)] = (r == 0) ? 16000 : ((r == 3) ? 0 : 32000);
        }
        bad += run_subset_case(s, rng, tc);
    }

    // 2. Odd n_reqs=5: 3 share pfx0 (1 pair + 1 CoW singleton) + 2 share pfx1 (1 pair),
    //    interleaved [pfx0, pfx1, pfx0, pfx1, pfx0] -> n_groups = 3, c=1 and c=4.
    for (int ov : {1, 4}) {
        SubsetCase tc{};
        tc.name = (ov == 1) ? "pack2_subset_odd5_interleaved_c1"
                            : "pack2_subset_odd5_interleaved_c4";
        tc.n_reqs = 5; tc.ring_slots = 512; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 3; tc.is_causal = 1;
        tc.n_groups_expect = 3;
        tc.pack2_chunks_ov = ov; tc.adapt_chunks = ov;
        tc.pfx_group = {0, 1, 0, 1, 0};
        tc.s_vec = {310, 260, 345, 290, 300};
        tc.pfx_s_vec = {256, 200, 256, 200, 256};
        bad += run_subset_case(s, rng, tc);
    }

    // 3. Non-adjacent multi-prefix + unshared mix (n_reqs=7):
    //    [null(nprev=0), pfx0, pfx1, null(nprev=100), pfx0, pfx1, pfx0] -> 2 pairs + 3 singletons (n_groups = 5),
    //    both c=1 (DirectOut) and c=8 (auto: 5*4=20 -> c=8, 160 TGs).
    for (int ov : {1, 0}) {
        SubsetCase tc{};
        tc.name = (ov == 1) ? "pack2_subset_mix7_nprev0_100_c1"
                            : "pack2_subset_mix7_nprev0_100_c8";
        tc.n_reqs = 7; tc.ring_slots = 512; tc.window = 0;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.n_groups_expect = 5;
        tc.pack2_chunks_ov = ov; tc.adapt_chunks = (ov == 1) ? 1 : 8;
        tc.pfx_group = {-1, 0, 1, -1, 0, 1, 0};
        tc.s_vec = {0, 220, 190, 100, 240, 205, 210};
        // Non-zero dummy pfx_s on unshared reqs 0 and 3 verifies ps_m is forced to 0 when pfx_kring == nullptr.
        tc.pfx_s_vec = {64, 180, 150, 64, 180, 150, 180};
        bad += run_subset_case(s, rng, tc);
    }

    // 3b. Sliding window (window > 0) + ring wraparound (s > ring_slots) on unshared singletons & CoW singleton,
    //     plus a CoW pair (1, 2) where r0 has kring == nullptr and r1 has kring != nullptr, both c=1 and c=4.
    for (int ov : {1, 4}) {
        SubsetCase tc{};
        tc.name = (ov == 1) ? "pack2_subset_win192_wrap_mixedpriv_c1"
                            : "pack2_subset_win192_wrap_mixedpriv_c4";
        tc.n_reqs = 5; tc.ring_slots = 256; tc.window = 192;
        tc.n_heads = 16; tc.n_kv = 1; tc.n_blk = 4; tc.is_causal = 1;
        tc.n_groups_expect = 4;
        tc.pack2_chunks_ov = ov; tc.adapt_chunks = ov;
        tc.pfx_group = {-1, 0, 0, -1, 0};
        tc.s_vec = {380, 320, 365, 450, 340};
        tc.pfx_s_vec = {128, 320, 320, 0, 320};
        tc.null_priv = {false, true, false, false, false};
        bad += run_subset_case(s, rng, tc);
    }

    // 4. 3x Metal ICB capture & replay on mixed 16-req subset (reqs {0, 3} unshared, 14 share pfx0, n_groups=9):
    //    verify bit-for-bit equality vs direct execution + parity vs baseline adapt + 0 B persistent GPU alloc.
    {
        ResetOverrides guard;
        p::metal_df2_attn_1pass_set_override(1);
        p::metal_df2_ring_cow_set_override(1);

        auto run_mixed16_icb = [&](const char* label, int chunks_ov) {
            const int n_reqs = 16;
            const int n_layers = (chunks_ov == 1) ? 4 : 2;
            const int ring_slots = 512;
            const int n_heads = 16;
            const int n_kv = 1;
            const int q_tiles = (n_heads / n_kv) / 4;
            const int n_tiles = n_kv * q_tiles;
            const int n_blk = 4;
            const int hq = n_heads * kHd;
            const int kv = n_kv * kHd;
            const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
            const size_t q_n = size_t(n_reqs * n_blk) * size_t(hq);
            const size_t kvb_n = size_t(n_reqs * n_blk) * size_t(kv);
            const size_t xd_n = size_t(n_reqs * n_blk) * size_t(hq >> 5);
            const size_t part_elems = size_t(n_reqs) * size_t(std::max(1, chunks_ov)) * size_t(n_tiles) * 32u * 130u;

            std::vector<int64_t> h_pt(size_t(ring_slots), -1);
            for (int pos = 0; pos < ring_slots; ++pos) h_pt[size_t(pos)] = (int64_t(5) << 32) | int64_t(pos);
            Buffer d_pt(size_t(ring_slots) * sizeof(int64_t));
            d_pt.put(h_pt.data(), size_t(ring_slots) * sizeof(int64_t));

            const size_t n_lay_sz = static_cast<size_t>(n_layers);
            const size_t n_req_sz = static_cast<size_t>(n_reqs);
            std::vector<std::unique_ptr<Buffer>> d_pk(n_lay_sz), d_pv(n_lay_sz);
            std::vector<std::unique_ptr<Buffer>> d_kr(n_lay_sz * n_req_sz), d_vr(n_lay_sz * n_req_sz);
            std::vector<std::unique_ptr<Buffer>> d_tg(n_req_sz);
            std::vector<std::unique_ptr<Buffer>> d_ao_icb(n_lay_sz), d_ao_dir(n_lay_sz), d_ao_ref(n_lay_sz);
            std::vector<std::unique_ptr<Buffer>> d_xh_icb(n_lay_sz), d_xh_dir(n_lay_sz), d_xh_ref(n_lay_sz);
            std::vector<std::unique_ptr<Buffer>> d_xq_icb(n_lay_sz), d_xq_dir(n_lay_sz), d_xq_ref(n_lay_sz);
            std::vector<std::unique_ptr<Buffer>> d_xd_icb(n_lay_sz), d_xd_dir(n_lay_sz), d_xd_ref(n_lay_sz);

            for (int r = 0; r < n_reqs; ++r) {
                std::vector<int64_t> htg(size_t(ring_slots), -1);
                for (int pos = 0; pos < ring_slots; ++pos) htg[size_t(pos)] = (int64_t(9) << 32) | int64_t(pos);
                d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
                d_tg[size_t(r)]->put(htg.data(), size_t(ring_slots) * sizeof(int64_t));
            }
            for (int l = 0; l < n_layers; ++l) {
                auto hpk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                auto hpv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                d_pk[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_pv[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_pk[size_t(l)]->put(hpk.data(), ring_elems * sizeof(uint16_t));
                d_pv[size_t(l)]->put(hpv.data(), ring_elems * sizeof(uint16_t));
                for (int r = 0; r < n_reqs; ++r) {
                    auto hk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                    auto hv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                    d_kr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_vr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_kr[size_t(l * n_reqs + r)]->put(hk.data(), ring_elems * sizeof(uint16_t));
                    d_vr[size_t(l * n_reqs + r)]->put(hv.data(), ring_elems * sizeof(uint16_t));
                }
                d_ao_icb[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(float));
                d_ao_dir[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(float));
                d_ao_ref[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(float));
                d_xh_icb[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(uint16_t));
                d_xh_dir[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(uint16_t));
                d_xh_ref[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(uint16_t));
                d_xq_icb[size_t(l)] = std::make_unique<Buffer>(q_n);
                d_xq_dir[size_t(l)] = std::make_unique<Buffer>(q_n);
                d_xq_ref[size_t(l)] = std::make_unique<Buffer>(q_n);
                d_xd_icb[size_t(l)] = std::make_unique<Buffer>(xd_n * sizeof(float));
                d_xd_dir[size_t(l)] = std::make_unique<Buffer>(xd_n * sizeof(float));
                d_xd_ref[size_t(l)] = std::make_unique<Buffer>(xd_n * sizeof(float));
            }

            Buffer d_q(rand_f32(q_n, rng, -0.5f, 0.5f));
            Buffer d_kb(rand_f32(kvb_n, rng, -0.4f, 0.4f));
            Buffer d_vb(rand_f32(kvb_n, rng, -0.4f, 0.4f));
            Buffer d_part(part_elems * sizeof(float));
            std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
            for (int r = 0; r < n_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = 200;
                h_meta[size_t(r * 4 + 2)] = 9;
                h_meta[size_t(r * 4 + 3)] = (r == 0 || r == 3) ? 0 : 160;
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            auto build_layer_args = [&](int l, Buffer& dao, Buffer& dxh, Buffer& dxq, Buffer& dxd, int n_chunks) {
                p::Df2BatchAttnAdaptArgs a{};
                a.q = d_q.ptr;
                a.kblk = d_kb.ptr;
                a.vblk = d_vb.ptr;
                a.meta = d_meta.ptr;
                a.part = (n_chunks == 1) ? nullptr : d_part.ptr;
                a.ao_out = dao.ptr;
                a.xh_out = dxh.ptr;
                a.xq_out = dxq.ptr;
                a.xd_out = dxd.ptr;
                for (int r = 0; r < n_reqs; ++r) {
                    a.kring[r] = d_kr[size_t(l * n_reqs + r)]->ptr;
                    a.vring[r] = d_vr[size_t(l * n_reqs + r)]->ptr;
                    a.tag[r] = d_tg[size_t(r)]->ptr;
                    if (r != 0 && r != 3) {
                        a.pfx_kring[r] = d_pk[size_t(l)]->ptr;
                        a.pfx_vring[r] = d_pv[size_t(l)]->ptr;
                        a.pfx_tag[r] = d_pt.ptr;
                        a.pfx_epoch[r] = 5;
                    }
                }
                a.ring_slots = ring_slots;
                a.window = 0;
                a.n_heads = n_heads;
                a.n_kv = n_kv;
                a.q_tiles = q_tiles;
                a.n_blk = n_blk;
                a.is_causal = 1;
                a.n_spec = 0;
                a.n_reqs = n_reqs;
                a.meta_stride = 4;
                a.s_off = 1;
                a.ep_off = 2;
                a.pfx_s_off = 3;
                a.n_chunks = n_chunks;
                return a;
            };

            p::metal_df2_causal_trim_blk_set_override(1);
            p::metal_df2_attn_cow_pack2_chunks_override(chunks_ov);
            if (!p::metal_df2_attn_cow_pack2_ready()) {
                std::printf("FAIL %s: pack2 pipelines not ready\n", label);
                ++bad;
                return;
            }

            const size_t alloc_before_icb = g::metal::current_allocated_bytes();
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            bool cap_ok = true;
            for (int l = 0; l < n_layers; ++l) {
                auto a = build_layer_args(l, *d_ao_icb[size_t(l)], *d_xh_icb[size_t(l)],
                                          *d_xq_icb[size_t(l)], *d_xd_icb[size_t(l)], chunks_ov);
                if (!p::metal_df2_attn_cow_pack2_try(a, h_meta.size() * sizeof(int32_t), s)) {
                    cap_ok = false;
                }
            }
            ck(g::end_capture(s, &graph));
            size_t node_cnt = 0;
            if (graph) ck(g::graph_node_count(graph, &node_cnt));
            const size_t expect_nodes = size_t(n_layers) * size_t((chunks_ov == 1) ? 1 : 2);
            if (!cap_ok || !graph || node_cnt != expect_nodes) {
                if (graph) ck(g::graph_destroy(graph));
                std::printf("FAIL %s: ICB capture failed (cap_ok=%d nodes=%zu expect=%zu)\n",
                            label, int(cap_ok), node_cnt, expect_nodes);
                ++bad;
                return;
            }
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            float worst_ao = 0.0f;
            float worst_xh = 0.0f;
            float worst_q8 = 0.0f;
            int bit_mismatch = 0;
            int replay_bad = 0;
            size_t extra_dir_bytes = 0;
            const int replay_s_cow[3] = {256, 384, 140};
            const int replay_pfx_cow[3] = {200, 384, 0};
            const int replay_s_u0[3] = {250, 0, 100};
            const int replay_s_u3[3] = {100, 384, 1};

            for (int it = 0; it < 3; ++it) {
                for (int r = 0; r < n_reqs; ++r) {
                    if (r == 0) {
                        h_meta[size_t(r * 4 + 1)] = replay_s_u0[it];
                        h_meta[size_t(r * 4 + 3)] = 128;  // dummy non-zero pfx_s ignored for unshared
                    } else if (r == 3) {
                        h_meta[size_t(r * 4 + 1)] = replay_s_u3[it];
                        h_meta[size_t(r * 4 + 3)] = 0;
                    } else {
                        h_meta[size_t(r * 4 + 1)] = std::min(ring_slots, replay_s_cow[it] + (r % 37));
                        h_meta[size_t(r * 4 + 3)] = replay_pfx_cow[it];
                    }
                }
                d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
                auto new_q = rand_f32(q_n, rng, -0.5f, 0.5f);
                auto new_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
                auto new_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
                d_q.put(new_q.data(), q_n * sizeof(float));
                d_kb.put(new_kb.data(), kvb_n * sizeof(float));
                d_vb.put(new_vb.data(), kvb_n * sizeof(float));

                for (int l = 0; l < n_layers; ++l) {
                    ck(g::memset_device(d_ao_icb[size_t(l)]->ptr, 0xFF, q_n * sizeof(float)));
                    ck(g::memset_device(d_xh_icb[size_t(l)]->ptr, 0xFF, q_n * sizeof(uint16_t)));
                    ck(g::memset_device(d_xq_icb[size_t(l)]->ptr, 0xFF, q_n));
                    ck(g::memset_device(d_xd_icb[size_t(l)]->ptr, 0xFF, xd_n * sizeof(float)));
                    ck(g::memset_device(d_ao_dir[size_t(l)]->ptr, 0xEE, q_n * sizeof(float)));
                    ck(g::memset_device(d_xh_dir[size_t(l)]->ptr, 0xEE, q_n * sizeof(uint16_t)));
                    ck(g::memset_device(d_xq_dir[size_t(l)]->ptr, 0xEE, q_n));
                    ck(g::memset_device(d_xd_dir[size_t(l)]->ptr, 0xEE, xd_n * sizeof(float)));
                }
                ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));

                // Direct eager pack2 execution for bit-for-bit verification + 0 B alloc check
                p::metal_df2_causal_trim_blk_set_override(1);
                p::metal_df2_attn_cow_pack2_chunks_override(chunks_ov);
                ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
                const size_t dir_alloc_before = g::metal::current_allocated_bytes();
                for (int l = 0; l < n_layers; ++l) {
                    auto ad = build_layer_args(l, *d_ao_dir[size_t(l)], *d_xh_dir[size_t(l)],
                                               *d_xq_dir[size_t(l)], *d_xd_dir[size_t(l)], chunks_ov);
                    if (!p::metal_df2_attn_cow_pack2_try(ad, h_meta.size() * sizeof(int32_t), s)) {
                        ++replay_bad;
                    }
                }
                extra_dir_bytes = std::max(extra_dir_bytes, g::metal::current_allocated_bytes() - dir_alloc_before);
                ck(g::stream_synchronize(s));

                // Baseline eager adapt execution (trim OFF)
                p::metal_df2_causal_trim_blk_set_override(0);
                p::metal_df2_attn_cow_pack2_chunks_override(0);
                ck(g::memset_device(d_part.ptr, 0xFF, part_elems * sizeof(float)));
                for (int l = 0; l < n_layers; ++l) {
                    auto ar = build_layer_args(l, *d_ao_ref[size_t(l)], *d_xh_ref[size_t(l)],
                                               *d_xq_ref[size_t(l)], *d_xd_ref[size_t(l)], chunks_ov);
                    if (!p::metal_df2_batch_attn_adapt_try(ar, h_meta.size() * sizeof(int32_t), true, s)) {
                        ++replay_bad;
                    }
                }
                ck(g::stream_synchronize(s));

                for (int l = 0; l < n_layers; ++l) {
                    auto h_ao_i = d_ao_icb[size_t(l)]->read<float>(q_n);
                    auto h_xh_i = d_xh_icb[size_t(l)]->read<uint16_t>(q_n);
                    auto h_xq_i = d_xq_icb[size_t(l)]->read<int8_t>(q_n);
                    auto h_xd_i = d_xd_icb[size_t(l)]->read<float>(xd_n);

                    auto h_ao_d = d_ao_dir[size_t(l)]->read<float>(q_n);
                    auto h_xh_d = d_xh_dir[size_t(l)]->read<uint16_t>(q_n);
                    auto h_xq_d = d_xq_dir[size_t(l)]->read<int8_t>(q_n);
                    auto h_xd_d = d_xd_dir[size_t(l)]->read<float>(xd_n);

                    if (std::memcmp(h_ao_i.data(), h_ao_d.data(), q_n * sizeof(float)) != 0 ||
                        std::memcmp(h_xh_i.data(), h_xh_d.data(), q_n * sizeof(uint16_t)) != 0 ||
                        std::memcmp(h_xq_i.data(), h_xq_d.data(), q_n) != 0 ||
                        std::memcmp(h_xd_i.data(), h_xd_d.data(), xd_n * sizeof(float)) != 0) {
                        ++bit_mismatch;
                    }

                    const auto dao = compare_f32(h_ao_i, d_ao_ref[size_t(l)]->read<float>(q_n), q_n);
                    const auto dxh = compare_f16(h_xh_i, d_xh_ref[size_t(l)]->read<uint16_t>(q_n), q_n);
                    const auto dq8 = compare_q8_dequant(h_xq_i, h_xd_i,
                                                        d_xq_ref[size_t(l)]->read<int8_t>(q_n),
                                                        d_xd_ref[size_t(l)]->read<float>(xd_n), q_n);
                    worst_ao = std::max(worst_ao, dao.max_abs);
                    worst_xh = std::max(worst_xh, dxh.max_abs);
                    worst_q8 = std::max(worst_q8, dq8.max_abs);
                    // With chunks_ov > 1 and s=1 (2 valid keys on q_row=0), pack2 merges chunk 0 (ring) and
                    // chunk n_chunks-1 (block) in FP32 while adapt rounds both weights in FP16 sP (~1e-4 diff).
                    const float ao_tol = (chunks_ov > 1) ? 2e-4f : 5e-5f;
                    if (dao.nonfin || dxh.nonfin || dq8.nonfin ||
                        dao.max_abs >= ao_tol || dxh.max_abs >= 2e-3f || dq8.max_abs >= 2e-2f) {
                        ++replay_bad;
                    }
                }
            }

            ck(g::graph_exec_destroy(exec));
            const size_t alloc_after_icb = g::metal::current_allocated_bytes();
            const bool ok = (replay_bad == 0 && bit_mismatch == 0 &&
                             extra_dir_bytes == 0u && alloc_after_icb == alloc_before_icb);
            std::printf("%s (3x bit-exact replay): %s (bit_mismatch=%d worst_ao=%.3e worst_xh=%.3e worst_q8=%.3e extra_dir=%zu leak=%lld)\n",
                        label, ok ? "PASS" : "FAIL", bit_mismatch, worst_ao, worst_xh, worst_q8,
                        extra_dir_bytes, static_cast<long long>(alloc_after_icb) - static_cast<long long>(alloc_before_icb));
            if (!ok) ++bad;
        };

        run_mixed16_icb("icb_pack2_subset_mixed16_c1", 1);
        run_mixed16_icb("icb_pack2_subset_mixed16_c4", 4);
    }

    return bad;
}

// ============================================================================
// Test 4: Metal ICB Capture + 3x Mutated Replay (DirectOut 4L=4 disp & Chunk 2L=4 disp)
// ============================================================================

int test_icb_capture_and_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    auto run_icb_mode = [&](const char* label, int n_reqs, int n_layers, int chunks_ov) {
        const int ring_slots = 512;
        const int n_heads = 16;
        const int n_kv = 1;
        const int q_tiles = (n_heads / n_kv) / 4;
        const int n_tiles = n_kv * q_tiles;
        const int n_blk = 4;
        const int hq = n_heads * kHd;
        const int kv = n_kv * kHd;
        const size_t ring_elems = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        const size_t q_n = size_t(n_reqs * n_blk) * size_t(hq);
        const size_t kvb_n = size_t(n_reqs * n_blk) * size_t(kv);
        const size_t part_elems = size_t(n_reqs) * size_t(std::max(1, chunks_ov)) * size_t(n_tiles) * 32u * 130u;

        std::vector<std::unique_ptr<Buffer>> d_pk(static_cast<size_t>(n_layers)), d_pv(static_cast<size_t>(n_layers));
        std::vector<std::unique_ptr<Buffer>> d_kr(static_cast<size_t>(n_layers * n_reqs)), d_vr(static_cast<size_t>(n_layers * n_reqs));
        std::vector<std::unique_ptr<Buffer>> d_tg(static_cast<size_t>(n_reqs));
        std::vector<std::unique_ptr<Buffer>> d_ao_icb(static_cast<size_t>(n_layers)), d_ao_ref(static_cast<size_t>(n_layers));
        std::vector<std::unique_ptr<Buffer>> d_xh_icb(static_cast<size_t>(n_layers)), d_xh_ref(static_cast<size_t>(n_layers));

        std::vector<int64_t> h_pt(size_t(ring_slots), -1);
        for (int pos = 0; pos < ring_slots; ++pos) h_pt[size_t(pos)] = (int64_t(5) << 32) | int64_t(pos);
        Buffer d_pt(size_t(ring_slots) * sizeof(int64_t));
        d_pt.put(h_pt.data(), size_t(ring_slots) * sizeof(int64_t));

        for (int r = 0; r < n_reqs; ++r) {
            std::vector<int64_t> htg(size_t(ring_slots), -1);
            for (int pos = 0; pos < ring_slots; ++pos) htg[size_t(pos)] = (int64_t(9) << 32) | int64_t(pos);
            d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t));
            d_tg[size_t(r)]->put(htg.data(), size_t(ring_slots) * sizeof(int64_t));
        }

        for (int l = 0; l < n_layers; ++l) {
            auto hpk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            auto hpv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
            d_pk[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_pv[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
            d_pk[size_t(l)]->put(hpk.data(), ring_elems * sizeof(uint16_t));
            d_pv[size_t(l)]->put(hpv.data(), ring_elems * sizeof(uint16_t));
            for (int r = 0; r < n_reqs; ++r) {
                auto hk = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                auto hv = f32_to_f16_vec(rand_f32(ring_elems, rng, -0.4f, 0.4f));
                d_kr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_vr[size_t(l * n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_kr[size_t(l * n_reqs + r)]->put(hk.data(), ring_elems * sizeof(uint16_t));
                d_vr[size_t(l * n_reqs + r)]->put(hv.data(), ring_elems * sizeof(uint16_t));
            }
            d_ao_icb[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(float));
            d_ao_ref[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(float));
            d_xh_icb[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(uint16_t));
            d_xh_ref[size_t(l)] = std::make_unique<Buffer>(q_n * sizeof(uint16_t));
        }

        Buffer d_q(rand_f32(q_n, rng, -0.5f, 0.5f));
        Buffer d_kb(rand_f32(kvb_n, rng, -0.4f, 0.4f));
        Buffer d_vb(rand_f32(kvb_n, rng, -0.4f, 0.4f));
        Buffer d_part(part_elems * sizeof(float));
        std::vector<int32_t> h_meta(size_t(n_reqs) * 4u, 0);
        for (int r = 0; r < n_reqs; ++r) {
            h_meta[size_t(r * 4 + 1)] = 200;
            h_meta[size_t(r * 4 + 2)] = 9;
            h_meta[size_t(r * 4 + 3)] = 160;
        }
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

        auto build_layer_args = [&](int l, Buffer& dao, Buffer& dxh, int n_chunks) {
            p::Df2BatchAttnAdaptArgs a{};
            a.q = d_q.ptr;
            a.kblk = d_kb.ptr;
            a.vblk = d_vb.ptr;
            a.meta = d_meta.ptr;
            a.part = (n_chunks == 1) ? nullptr : d_part.ptr;
            a.ao_out = dao.ptr;
            a.xh_out = dxh.ptr;
            for (int r = 0; r < n_reqs; ++r) {
                a.kring[r] = d_kr[size_t(l * n_reqs + r)]->ptr;
                a.vring[r] = d_vr[size_t(l * n_reqs + r)]->ptr;
                a.tag[r] = d_tg[size_t(r)]->ptr;
                a.pfx_kring[r] = d_pk[size_t(l)]->ptr;
                a.pfx_vring[r] = d_pv[size_t(l)]->ptr;
                a.pfx_tag[r] = d_pt.ptr;
                a.pfx_epoch[r] = 5;
            }
            a.ring_slots = ring_slots;
            a.window = 0;
            a.n_heads = n_heads;
            a.n_kv = n_kv;
            a.q_tiles = q_tiles;
            a.n_blk = n_blk;
            a.is_causal = 1;
            a.n_spec = 0;
            a.n_reqs = n_reqs;
            a.meta_stride = 4;
            a.s_off = 1;
            a.ep_off = 2;
            a.pfx_s_off = 3;
            a.n_chunks = n_chunks;
            return a;
        };

        // Warm pipelines before capture
        p::metal_df2_causal_trim_blk_set_override(1);
        p::metal_df2_attn_cow_pack2_chunks_override(chunks_ov);
        if (!p::metal_df2_attn_cow_pack2_ready()) {
            std::printf("FAIL %s: pack2 pipelines not ready\n", label);
            ++bad;
            return;
        }

        // Capture graph across n_layers (DirectOut: 4L = 4 dispatches; Chunk: 2L = 4 dispatches)
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        bool cap_ok = true;
        for (int l = 0; l < n_layers; ++l) {
            auto a = build_layer_args(l, *d_ao_icb[size_t(l)], *d_xh_icb[size_t(l)], chunks_ov);
            if (!p::metal_df2_batch_attn_adapt_try(a, h_meta.size() * sizeof(int32_t), true, s)) {
                cap_ok = false;
            }
        }
        ck(g::end_capture(s, &graph));
        size_t node_cnt = 0;
        if (graph) ck(g::graph_node_count(graph, &node_cnt));
        const size_t expect_nodes = size_t(n_layers) * size_t((chunks_ov == 1) ? 1 : 2);
        if (!cap_ok || !graph || node_cnt != expect_nodes) {
            if (graph) ck(g::graph_destroy(graph));
            std::printf("FAIL %s: ICB capture failed (cap_ok=%d nodes=%zu expect=%zu)\n",
                        label, int(cap_ok), node_cnt, expect_nodes);
            ++bad;
            return;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        float worst_ao = 0.0f;
        float worst_xh = 0.0f;
        int replay_bad = 0;
        const int replay_s_base[3] = {256, 384, 140};
        const int replay_pfx_base[3] = {200, 384, 0};  // includes suffix, pure prefix, and pfx_s=0!

        for (int it = 0; it < 3; ++it) {
            // Mutate meta (s & pfx_s) and q/kblk/vblk between replays
            for (int r = 0; r < n_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = std::min(ring_slots, replay_s_base[it] + (r % 37));
                h_meta[size_t(r * 4 + 3)] = replay_pfx_base[it];
            }
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
            auto new_q = rand_f32(q_n, rng, -0.5f, 0.5f);
            auto new_kb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
            auto new_vb = rand_f32(kvb_n, rng, -0.4f, 0.4f);
            d_q.put(new_q.data(), q_n * sizeof(float));
            d_kb.put(new_kb.data(), kvb_n * sizeof(float));
            d_vb.put(new_vb.data(), kvb_n * sizeof(float));

            for (int l = 0; l < n_layers; ++l) {
                ck(g::memset_device(d_ao_icb[size_t(l)]->ptr, 0xFF, q_n * sizeof(float)));
                ck(g::memset_device(d_xh_icb[size_t(l)]->ptr, 0xFF, q_n * sizeof(uint16_t)));
            }
            ck(g::graph_launch(exec, s));
            ck(g::stream_synchronize(s));

            // Compare each layer against eager adapt_batch_f16_mpp (trim OFF)
            p::metal_df2_causal_trim_blk_set_override(0);
            p::metal_df2_attn_cow_pack2_chunks_override(0);
            for (int l = 0; l < n_layers; ++l) {
                auto ar = build_layer_args(l, *d_ao_ref[size_t(l)], *d_xh_ref[size_t(l)], chunks_ov);
                if (!p::metal_df2_batch_attn_adapt_try(ar, h_meta.size() * sizeof(int32_t), true, s)) {
                    ++replay_bad;
                }
            }
            ck(g::stream_synchronize(s));

            for (int l = 0; l < n_layers; ++l) {
                const auto dao = compare_f32(d_ao_icb[size_t(l)]->read<float>(q_n),
                                             d_ao_ref[size_t(l)]->read<float>(q_n), q_n);
                const auto dxh = compare_f16(d_xh_icb[size_t(l)]->read<uint16_t>(q_n),
                                             d_xh_ref[size_t(l)]->read<uint16_t>(q_n), q_n);
                worst_ao = std::max(worst_ao, dao.max_abs);
                worst_xh = std::max(worst_xh, dxh.max_abs);
                if (dao.nonfin || dxh.nonfin || dao.max_abs >= 5e-5f || dxh.max_abs >= 2e-3f) {
                    ++replay_bad;
                }
            }
            p::metal_df2_causal_trim_blk_set_override(1);
            p::metal_df2_attn_cow_pack2_chunks_override(chunks_ov);
        }

        ck(g::graph_exec_destroy(exec));
        std::printf("%s (3x mutated replay): %s (worst_ao=%.3e worst_xh=%.3e)\n",
                    label, replay_bad ? "FAIL" : "PASS", worst_ao, worst_xh);
        if (replay_bad) ++bad;
    };

    run_icb_mode("icb_pack2_direct_4L_4disp", 64, 4, 1);
    run_icb_mode("icb_pack2_chunk_2L_4disp",  16, 2, 4);
    return bad;
}

// ============================================================================
// Test 5: GPU Micro-Benchmark (--bench): baseline(B=8) vs adapt_trim(B=4) vs pack2(B=4)
// ============================================================================

int run_bench(g::Stream s, std::mt19937& rng) {
    ResetOverrides guard;
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);

    struct BenchCase {
        const char* name;
        int n_reqs;
        int ring_slots;
        int pfx_s;
        int s_pos;
        int adapt_chunks;
        int pack2_chunks;
        int reps;
    };
    const BenchCase cases[] = {
        {"64x4K (c=1)",  64, 4096,  4000,  4032,  1, 1, 30},
        {"16x32K (c=2)", 16, 32768, 32000, 32032, 4, 2, 20},
        {"16x32K (c=4)", 16, 32768, 32000, 32032, 4, 4, 20},
        {"8x64K (c=4)",  8,  65536, 64000, 64032, 4, 4, 15},
        {"8x64K (c=8)",  8,  65536, 64000, 64032, 4, 8, 15},
    };

    const int n_layers = 5;
    const int n_heads = 16;
    const uint64_t host_ram = md::hw_topo().host_ram_bytes;

    for (int n_kv : {1, 4}) {
        const int q_tiles = (n_heads / n_kv) / 4;
        const int n_tiles = n_kv * q_tiles;
        const int hq = n_heads * kHd;
        const int kv = n_kv * kHd;

        std::printf("\n=== DF2 Causal Block Trim + In-TGSM P=2 CoW Attention Microbench (5L, H=%d, KV=%d, causal=1) ===\n",
                    n_heads, n_kv);
        for (const auto& bc : cases) {
            const size_t ring_elems = size_t(n_kv) * size_t(bc.ring_slots) * size_t(kHd);
            const uint64_t est_ring_bytes =
                uint64_t(n_layers) * uint64_t(bc.n_reqs + 1) * 2ULL * uint64_t(ring_elems) * 2ULL;
            if (host_ram > 0 && est_ring_bytes > host_ram / 2ULL) {
                std::printf("%-13s | [SKIP] requires %.2f GiB KV rings on %.1f GiB host\n",
                            bc.name, double(est_ring_bytes) / double(1ULL << 30),
                            double(host_ram) / double(1ULL << 30));
                continue;
            }
            auto hk_tpl = f32_to_f16_vec(rand_f32(std::min<size_t>(ring_elems, 65536u), rng, -0.4f, 0.4f));
            auto hv_tpl = f32_to_f16_vec(rand_f32(std::min<size_t>(ring_elems, 65536u), rng, -0.4f, 0.4f));
            std::vector<uint16_t> hk_full(ring_elems), hv_full(ring_elems);
            for (size_t i = 0; i < ring_elems; ++i) {
                hk_full[i] = hk_tpl[i % hk_tpl.size()];
                hv_full[i] = hv_tpl[i % hv_tpl.size()];
            }
            std::vector<int64_t> h_pt(size_t(bc.ring_slots), 0);
            std::vector<int64_t> h_tg(size_t(bc.ring_slots), 0);
            for (int pos = 0; pos < bc.ring_slots; ++pos) {
                h_pt[size_t(pos)] = (int64_t(1) << 32) | int64_t(pos);
                h_tg[size_t(pos)] = (int64_t(2) << 32) | int64_t(pos);
            }

            Buffer d_pt(size_t(bc.ring_slots) * sizeof(int64_t));
            d_pt.put(h_pt.data(), size_t(bc.ring_slots) * sizeof(int64_t));
            std::vector<std::unique_ptr<Buffer>> d_pk(static_cast<size_t>(n_layers)), d_pv(static_cast<size_t>(n_layers));
            std::vector<std::unique_ptr<Buffer>> d_kr(static_cast<size_t>(n_layers * bc.n_reqs)), d_vr(static_cast<size_t>(n_layers * bc.n_reqs));
            std::vector<std::unique_ptr<Buffer>> d_tg(static_cast<size_t>(bc.n_reqs));
            for (int r = 0; r < bc.n_reqs; ++r) {
                d_tg[size_t(r)] = std::make_unique<Buffer>(size_t(bc.ring_slots) * sizeof(int64_t));
                d_tg[size_t(r)]->put(h_tg.data(), size_t(bc.ring_slots) * sizeof(int64_t));
            }
            for (int l = 0; l < n_layers; ++l) {
                d_pk[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_pv[size_t(l)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                d_pk[size_t(l)]->put(hk_full.data(), ring_elems * sizeof(uint16_t));
                d_pv[size_t(l)]->put(hv_full.data(), ring_elems * sizeof(uint16_t));
                for (int r = 0; r < bc.n_reqs; ++r) {
                    d_kr[size_t(l * bc.n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_vr[size_t(l * bc.n_reqs + r)] = std::make_unique<Buffer>(ring_elems * sizeof(uint16_t));
                    d_kr[size_t(l * bc.n_reqs + r)]->put(hk_full.data(), ring_elems * sizeof(uint16_t));
                    d_vr[size_t(l * bc.n_reqs + r)]->put(hv_full.data(), ring_elems * sizeof(uint16_t));
                }
            }

            const size_t q8_n = size_t(bc.n_reqs * 8) * size_t(hq);
            const size_t kvb8_n = size_t(bc.n_reqs * 8) * size_t(kv);
            const size_t part_n = size_t(bc.n_reqs) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
            Buffer d_q(rand_f32(q8_n, rng, -0.5f, 0.5f));
            Buffer d_kb(rand_f32(kvb8_n, rng, -0.4f, 0.4f));
            Buffer d_vb(rand_f32(kvb8_n, rng, -0.4f, 0.4f));
            Buffer d_part(part_n * sizeof(float));
            Buffer d_xh(q8_n * sizeof(uint16_t));

            std::vector<int32_t> h_meta(size_t(bc.n_reqs) * 4u, 0);
            for (int r = 0; r < bc.n_reqs; ++r) {
                h_meta[size_t(r * 4 + 1)] = bc.s_pos;
                h_meta[size_t(r * 4 + 2)] = 2;
                h_meta[size_t(r * 4 + 3)] = bc.pfx_s;
            }
            Buffer d_meta(h_meta.size() * sizeof(int32_t));
            d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));

            auto run_5l = [&](int n_blk, bool use_pack2, int n_chunks) {
                p::metal_df2_causal_trim_blk_set_override(use_pack2 ? 1 : 0);
                p::metal_df2_attn_cow_pack2_chunks_override(use_pack2 ? n_chunks : 0);
                for (int l = 0; l < n_layers; ++l) {
                    p::Df2BatchAttnAdaptArgs a{};
                    a.q = d_q.ptr;
                    a.kblk = d_kb.ptr;
                    a.vblk = d_vb.ptr;
                    a.meta = d_meta.ptr;
                    a.part = (n_chunks == 1) ? nullptr : d_part.ptr;
                    a.xh_out = d_xh.ptr;
                    for (int r = 0; r < bc.n_reqs; ++r) {
                        a.kring[r] = d_kr[size_t(l * bc.n_reqs + r)]->ptr;
                        a.vring[r] = d_vr[size_t(l * bc.n_reqs + r)]->ptr;
                        a.tag[r] = d_tg[size_t(r)]->ptr;
                        a.pfx_kring[r] = d_pk[size_t(l)]->ptr;
                        a.pfx_vring[r] = d_pv[size_t(l)]->ptr;
                        a.pfx_tag[r] = d_pt.ptr;
                        a.pfx_epoch[r] = 1;
                    }
                    a.ring_slots = bc.ring_slots;
                    a.window = 0;
                    a.n_heads = n_heads;
                    a.n_kv = n_kv;
                    a.q_tiles = q_tiles;
                    a.n_blk = n_blk;
                    a.is_causal = 1;
                    a.n_spec = 0;
                    a.n_reqs = bc.n_reqs;
                    a.meta_stride = 4;
                    a.s_off = 1;
                    a.ep_off = 2;
                    a.pfx_s_off = 3;
                    a.n_chunks = n_chunks;
                    if (!p::metal_df2_batch_attn_adapt_try(a, h_meta.size() * sizeof(int32_t), true, s)) {
                        throw std::runtime_error("bench dispatch failed");
                    }
                }
            };

            auto time_ms = [&](int n_blk, bool use_pack2, int n_chunks) -> double {
                for (int i = 0; i < 3; ++i) run_5l(n_blk, use_pack2, n_chunks);
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < bc.reps; ++i) run_5l(n_blk, use_pack2, n_chunks);
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(bc.reps);
            };

            // Pre-fault buffers across all 3 paths
            run_5l(8, false, bc.adapt_chunks);
            run_5l(4, false, bc.adapt_chunks);
            run_5l(4, true, bc.pack2_chunks);
            ck(g::stream_synchronize(s));

            const double base_a = time_ms(8, false, bc.adapt_chunks);
            const double trim_4 = time_ms(4, false, bc.adapt_chunks);
            const double pack_2 = time_ms(4, true, bc.pack2_chunks);
            const double base_b = time_ms(8, false, bc.adapt_chunks);
            const double base_avg = 0.5 * (base_a + base_b);
            const double drift_pct = 100.0 * (base_b - base_a) / base_a;

            std::printf("%-13s | base(B=8,c=%d)=%.3f ms | adapt_trim(B=4,c=%d)=%.3f ms (%.2fx) | pack2(B=4,c=%d)=%.3f ms (%.2fx vs base, %.2fx vs trim) | drift=%+.2f%%\n",
                        bc.name, bc.adapt_chunks, base_avg,
                        bc.adapt_chunks, trim_4, base_avg / trim_4,
                        bc.pack2_chunks, pack_2, base_avg / pack_2, trim_4 / pack_2, drift_pct);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        if (std::strcmp(argv[i], "--bench-only") == 0) {
            do_bench = true;
            bench_only = true;
        }
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const auto& topo = md::hw_topo();
    const bool is_a10_m4 = topo.is_apple10 && (topo.gpu_gen == 0 || topo.gpu_gen >= 17) &&
                           (md::mm_backend() == md::MmBackend::Metal4Mpp);
    std::mt19937 rng(0xDF2C102u);

    int bad = 0;
    if (!bench_only) {
        bad += test_policy_and_guards(s, is_a10_m4);
        if (!is_a10_m4) {
            std::printf("[SKIP] Apple10 Metal 4 GPU parity subtests skipped on %s (is_apple10=%d, gpu_gen=%d, mm_backend=%s)\n",
                        topo.device_name.c_str(), int(topo.is_apple10), topo.gpu_gen, md::mm_backend_name());
        } else {
            bad += test_adapt_causal_trim_parity(s, rng);
            bad += test_pack2_vs_adapt_parity(s, rng);
            bad += test_pack2_subset_and_singleton_parity(s, rng);
            bad += test_icb_capture_and_replay(s, rng);
        }
    }
    if (do_bench) {
        if (!is_a10_m4) {
            std::printf("[SKIP] Apple10 Metal 4 GPU microbench skipped on %s\n", topo.device_name.c_str());
        } else {
            bad += run_bench(s, rng);
        }
    }

    ck(g::stream_destroy(s));
    std::printf("poly_df2_causal_trim_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
