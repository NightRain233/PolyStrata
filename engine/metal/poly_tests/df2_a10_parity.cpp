// metal/poly_tests/df2_a10_parity.cpp - Unit & synthetic E2E parity tests for the
// DFlash2 Turbo Suite on Metal:
//   - STRATA_METAL_DF2_CONV_VEC (vectorized conv_rms_quant for BOTH FP16/F32 and Q8_0!)
//   - STRATA_POLY_DF2_KV_FP16 (FP16 KV rings in single-slot + multi-slot + copy_slot_ring + chain)
//   - Direct FP16 producers (df2_f32_to_half, rms_quant, conv_quant, conv_rms_quant, swiglu_quant, attn_merge)
//   - STRATA_METAL_DF2_A10 / STRATA_METAL_DF2_Q8_V2 (policy/zero-VRAM on non-Apple10;
//     live Metal 4 COOP_K4 GEMM + Split-K + v2 M=17..32 + ICB Graph + synthetic E2E on Apple10)
//   - Q4_0 fast-path regression check alongside DF2_CONV_VEC & DF2_KV_FP16
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/df2_batch_a10.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "dflash2_poly.hpp"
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
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline int fp16_ordered(uint16_t h) {
    const int mag = int(h & 0x7FFFu);
    return (h & 0x8000u) ? -mag : mag;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int compare_f16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                int ulp_tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    int max_ulp = 0;
    size_t nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ggml_fp16_to_fp32(got[i]))) ++nonfin;
        max_ulp = std::max(max_ulp, std::abs(fp16_ordered(got[i]) - fp16_ordered(ref[i])));
    }
    if (nonfin > 0 || max_ulp > ulp_tol) {
        std::printf("FAIL %s: nonfin=%zu max_ulp=%d (tol=%d)\n", label, nonfin, max_ulp, ulp_tol);
        return 1;
    }
    return 0;
}

int compare_rel(const std::vector<float>& got, const std::vector<float>& ref,
                float tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f, max_ref = 0.0f;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const float rel = max_abs / (1e-5f + max_ref);
    if (nonfin > 0 || rel > tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g (tol=%g)\n", label, nonfin, max_abs, rel, tol);
        return 1;
    }
    return 0;
}

struct ResetOverrides {
    ~ResetOverrides() {
        md::df2_a10_set_override(-1);
        md::df2_a10_q4_set_override(-1);
        md::df2_q8_v2_set_override(-1);
        md::df2_conv_vec_set_override(-1);
        md::df2_kv_fp16_set_override(-1);
        md::df2_attn_mpp_set_override(-1);
        md::df2_select_fast_set_override(-1);
        md::df2_head_q6k_n8_wide_set_override(-1);
        p::metal_df2_planar_q8_k8_set_override(-1);
        p::metal_dense_a10_set_override(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        p::metal_df2_batch_m32_nosk_set_override(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }
};

int test_policy_and_zero_vram(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    ResetOverrides guard;

    // Tier-aware default verification + autotune=0 rollback
    const auto td = md::metal_tier_defaults_now();
    const bool a10_opt = is_a10 && g::metal::optimize();
    if (!std::getenv("STRATA_METAL_DF2_A10")) {
        expect(md::df2_a10_enabled() == (a10_opt && td.df2_a10), "DF2_A10 default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_DF2_Q8_V2")) {
        const int want_v2 = (md::df2_a10_enabled() && td.df2_q8_v2) ? 1 : 0;
        expect(md::df2_q8_v2_mode() == want_v2, "DF2_Q8_V2 default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_DF2_CONV_VEC")) {
        expect(md::df2_conv_vec_enabled() == td.df2_conv_vec, "DF2_CONV_VEC default must match tier default");
    }
    if (!std::getenv("STRATA_POLY_DF2_KV_FP16")) {
        expect(md::df2_kv_fp16_enabled() == td.df2_kv_fp16, "DF2_KV_FP16 default must match tier default");
    }
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0) {
        expect(md::df2_head_q6k_n8_wide_flag_on() == td.df2_head_q6k_n8_wide,
               "DF2_HEAD_Q6K_N8_WIDE default must match tier default");
    }
    md::set_metal_autotune_override_for_test(0);
    if (!std::getenv("STRATA_METAL_DF2_A10")) {
        expect(!md::df2_a10_enabled(), "DF2_A10 autotune=0 must roll back to OFF");
    }
    if (!std::getenv("STRATA_METAL_DF2_Q8_V2")) expect(md::df2_q8_v2_mode() == 0, "DF2_Q8_V2 autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_DF2_CONV_VEC")) expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC autotune=0 OFF");
    if (!std::getenv("STRATA_POLY_DF2_KV_FP16")) expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 autotune=0 OFF");
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0) {
        expect(!md::df2_head_q6k_n8_wide_flag_on(), "DF2_HEAD_Q6K_N8_WIDE autotune=0 OFF");
    }
    md::set_metal_autotune_override_for_test(-1);

    // Synthetic hw_topo tier policy checks for DF2_HEAD_Q6K_N8_WIDE when env is unset.
    if (md::parse_optional_bool_env("STRATA_METAL_DF2_HEAD_Q6K_N8_WIDE") < 0) {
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
        expect(md::df2_head_q6k_n8_wide_flag_on(), "apple10-ultra-96g+ autotune=1 must enable DF2_HEAD_Q6K_N8_WIDE");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::df2_head_q6k_n8_wide_flag_on(), "apple10-ultra-96g+ autotune=0 must disable DF2_HEAD_Q6K_N8_WIDE");
        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::df2_head_q6k_n8_wide_flag_on(), "non-Ultra tier must keep DF2_HEAD_Q6K_N8_WIDE OFF");
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }

    md::df2_head_q6k_n8_wide_set_override(1);
    expect(md::df2_head_q6k_n8_wide_flag_on(), "DF2_HEAD_Q6K_N8_WIDE override=1 must enable flag");
    expect(md::df2_head_q6k_n8_wide_enabled(), "DF2_HEAD_Q6K_N8_WIDE override=1 + optimize=true must enable");
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(false);
        expect(md::df2_head_q6k_n8_wide_flag_on(),
               "DF2_HEAD_Q6K_N8_WIDE flag_on() must stay pure under optimize=false");
        expect(!md::df2_head_q6k_n8_wide_enabled(),
               "optimize=false must disable DF2_HEAD_Q6K_N8_WIDE runtime gate");
        g::metal::set_optimize(prev_opt);
    }
    md::df2_head_q6k_n8_wide_set_override(2);
    expect(!md::df2_head_q6k_n8_wide_flag_on(), "DF2_HEAD_Q6K_N8_WIDE invalid override=2 must disable");
    expect(!md::df2_head_q6k_n8_wide_enabled(), "DF2_HEAD_Q6K_N8_WIDE invalid override=2 must disable runtime gate");
    md::df2_head_q6k_n8_wide_set_override(0);
    expect(!md::df2_head_q6k_n8_wide_flag_on(), "DF2_HEAD_Q6K_N8_WIDE override=0 must disable");
    expect(!md::df2_head_q6k_n8_wide_enabled(), "DF2_HEAD_Q6K_N8_WIDE override=0 must disable runtime gate");
    md::df2_head_q6k_n8_wide_set_override(-1);

    // Cross-chip toggle checks
    md::df2_conv_vec_set_override(1);
    expect(md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=1 must enable");
    md::df2_conv_vec_set_override(0);
    expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=0 must disable");

    md::df2_kv_fp16_set_override(1);
    expect(md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=1 must enable");
    md::df2_kv_fp16_set_override(0);
    expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=0 must disable");

    // Pick-label checks
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048), "16_k4_s4") == 0, "pick_label 8192x2048 sk=4");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 2048), "16_k8_s2") == 0, "pick_label 2048x2048 sk=2");
    expect(std::strcmp(md::df2_a10_pick_label(1024, 2048), "16_k8") == 0, "pick_label 1024x2048 -> 16_k8");
    p::metal_df2_batch_m32_nosk_set_override(0);
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8_s2") == 0,
           "v2 pick_label m32_nosk=0 2048x2048 -> pad_m32_16_k8_s2");
    p::metal_df2_batch_m32_nosk_set_override(-1);
    if (is_a10 && p::metal_df2_batch_m32_nosk_enabled()) {
        expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "pad_m32_16_k8") == 0,
               "v2 pick_label m32_nosk=on 2048x2048 -> pad_m32_16_k8");
    }
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 12288, 24), "pad_m32_32_k4") == 0,
           "v2 pick_label 2048x12288 -> pad_m32_32_k4");

    if (!is_a10) {
        md::df2_a10_set_override(1);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "non-Apple10: DF2_A10 must remain OFF even with override=1");
        expect(md::df2_q8_v2_mode() == 0, "non-Apple10: DF2_Q8_V2 must remain OFF");
        expect(md::df2_a10_scratch_allocated_bytes() == 0, "non-Apple10: Df2A10Scratch must remain 0 bytes");
    } else {
        md::df2_a10_set_override(0);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "Apple10: DF2_A10 override=0 must disable");
        expect(md::df2_q8_v2_mode() == 0, "Apple10: DF2_A10=0 must disable Q8_V2");
        md::df2_a10_set_override(1);
        expect(md::df2_a10_enabled(), "Apple10: DF2_A10 override=1 must enable");
        expect(md::df2_q8_v2_mode() == 1, "Apple10: DF2_A10=1 + Q8_V2=1 must enable v2");
    }

    std::printf("policy_and_zero_vram: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_fp16_producers_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    // 1) df2_f32_to_half (aligned multiple of 4 + unaligned tail + clamp)
    for (int n : {1024, 1027}) {
        std::vector<float> h_in = rand_vec(size_t(n), rng, -100.0f, 100.0f);
        h_in[0] = 100000.0f;
        h_in[1] = -100000.0f;
        h_in[2] = 0.0f;
        Buffer d_in(h_in);
        Buffer d_out(size_t(n) * sizeof(uint16_t));
        ck(g::memset_device(d_out.ptr, 0xFF, size_t(n) * sizeof(uint16_t)));
        md::df2_f32_to_half_raw(d_in.as<float>(), d_out.ptr, n, s);
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> ref(static_cast<size_t>(n), 0u);
        for (int i = 0; i < n; ++i) {
            const float c = std::clamp(h_in[size_t(i)], -65504.0f, 65504.0f);
            ref[size_t(i)] = ggml_fp32_to_fp16(c);
        }
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "f32_to_half(n=%d)", n);
        bad += compare_f16(d_out.read<uint16_t>(size_t(n)), ref, 0, lbl);
    }
    // 1b) df2_f32_to_half unaligned src/dst pointer scalar fallback check (multiple-of-4 count, non-16B/8B ptrs)
    {
        const int n = 64;
        std::vector<float> h_in = rand_vec(size_t(n) + 4u, rng, -50.0f, 50.0f);
        h_in[1] = 80000.0f;
        h_in[2] = -80000.0f;
        Buffer d_in(h_in);
        Buffer d_out((size_t(n) + 4u) * sizeof(uint16_t));
        ck(g::memset_device(d_out.ptr, 0xFF, (size_t(n) + 4u) * sizeof(uint16_t)));
        md::df2_f32_to_half_raw(d_in.as<float>() + 1, static_cast<uint16_t*>(d_out.ptr) + 1, n, s);
        ck(g::stream_synchronize(s));
        auto got_all = d_out.read<uint16_t>(size_t(n) + 2u);
        std::vector<uint16_t> got(got_all.begin() + 1, got_all.begin() + 1 + n);
        std::vector<uint16_t> ref(static_cast<size_t>(n), 0u);
        for (int i = 0; i < n; ++i) {
            ref[size_t(i)] = ggml_fp32_to_fp16(std::clamp(h_in[size_t(i + 1)], -65504.0f, 65504.0f));
        }
        bad += compare_f16(got, ref, 0, "f32_to_half(unaligned_ptrs)");
    }

    // 2) df2_rms_quant optional xh
    {
        const int N = 1024, B = 8;
        auto h_x = rand_vec(size_t(B) * size_t(N), rng, -2.0f, 2.0f);
        auto h_g = rand_vec(size_t(N), rng, 0.5f, 1.5f);
        Buffer d_x(h_x), d_g(h_g);
        Buffer d_xn(size_t(B) * size_t(N) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(N) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(N) * sizeof(uint16_t));
        md::df2_rms_quant_raw(d_x.as<float>(), d_g.as<float>(), d_xn.as<float>(),
                              nullptr, nullptr, d_xh.ptr, N, 1e-6f, B, s);
        md::df2_f32_to_half_raw(d_xn.as<float>(), d_xh_ref.ptr, int64_t(B) * N, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(N)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(N)), 0, "rms_quant_xh");
    }

    // 3) df2_conv_quant optional xh (including multi-slot blk_len=8, B=16)
    {
        const int H = 1024, group = 16, B = 16, blk_len = 8;
        const int dyn_stride = 2 * 2 * (H / group);
        auto h_x = rand_vec(size_t(B) * size_t(H), rng, -1.5f, 1.5f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.5f, 0.5f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.5f, 0.5f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base);
        Buffer d_xc(size_t(B) * size_t(H) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(H) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(H) * sizeof(uint16_t));
        md::df2_conv_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                               d_xc.as<float>(), nullptr, nullptr, d_xh.ptr, H, group, B, blk_len, s);
        md::df2_f32_to_half_raw(d_xc.as<float>(), d_xh_ref.ptr, int64_t(B) * H, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(H)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(H)), 0, "conv_quant_xh");
    }

    // 4) df2_swiglu_quant optional xh
    {
        const int I = 1024, B = 8;
        auto h_g = rand_vec(size_t(B) * size_t(I), rng, -3.0f, 3.0f);
        auto h_u = rand_vec(size_t(B) * size_t(I), rng, -2.0f, 2.0f);
        Buffer d_g(h_g), d_u(h_u);
        Buffer d_f(size_t(B) * size_t(I) * sizeof(float));
        Buffer d_xh(size_t(B) * size_t(I) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(B) * size_t(I) * sizeof(uint16_t));
        md::df2_swiglu_quant_raw(d_g.as<float>(), d_u.as<float>(), d_f.as<float>(),
                                 nullptr, nullptr, d_xh.ptr, I, B, s);
        md::df2_f32_to_half_raw(d_f.as<float>(), d_xh_ref.ptr, int64_t(B) * I, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(B) * size_t(I)),
                           d_xh_ref.read<uint16_t>(size_t(B) * size_t(I)), 0, "swiglu_quant_xh");
    }

    // 5) df2_attn_merge optional xh (multi-slot n_slots=2, B=8)
    {
        const int n_heads = 8, n_kv = 2, gqa = 4, q_tiles = 1, B = 8, n_slots = 2, win = 2048;
        const int n_tiles = n_kv * q_tiles;
        const int hq = n_heads * 128;
        const int M = n_slots * B;
        const size_t part_n = size_t(n_slots) * 33u * size_t(n_tiles) * 32u * 130u;
        std::vector<float> h_part(part_n, 0.0f);
        std::uniform_real_distribution<float> pd(-1.0f, 1.0f);
        std::uniform_real_distribution<float> ld(0.2f, 4.0f);
        for (int si = 0; si < n_slots; ++si) {
            for (int c = 0; c < 4; ++c) {
                for (int t = 0; t < n_tiles; ++t) {
                    for (int row = 0; row < 32; ++row) {
                        const size_t base = (((size_t(si) * 33u + size_t(c)) * size_t(n_tiles) + size_t(t)) * 32u + size_t(row)) * 130u;
                        h_part[base + 0] = pd(rng);
                        h_part[base + 1] = ld(rng);
                        for (int d = 0; d < 128; ++d) h_part[base + 2 + d] = pd(rng);
                    }
                }
            }
        }
        const int32_t h_s[2] = {150, 200};
        Buffer d_part(h_part);
        Buffer d_s(sizeof(h_s));
        d_s.put(h_s, sizeof(h_s));
        Buffer d_ao(size_t(M) * size_t(hq) * sizeof(float));
        Buffer d_xh(size_t(M) * size_t(hq) * sizeof(uint16_t));
        Buffer d_xh_ref(size_t(M) * size_t(hq) * sizeof(uint16_t));
        md::df2_attn_merge_raw(d_part.as<float>(), d_s.as<int32_t>(), d_ao.as<float>(),
                               nullptr, nullptr, d_xh.ptr, win, n_heads, n_kv, q_tiles, B, n_slots, s);
        md::df2_f32_to_half_raw(d_ao.as<float>(), d_xh_ref.ptr, int64_t(M) * hq, s);
        ck(g::stream_synchronize(s));
        bad += compare_f16(d_xh.read<uint16_t>(size_t(M) * size_t(hq)),
                           d_xh_ref.read<uint16_t>(size_t(M) * size_t(hq)), 0, "attn_merge_xh");
    }

    std::printf("fp16_producers_parity (all 5 kernels): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int compare_cos_rmse(const std::vector<float>& got, const std::vector<float>& ref,
                     double min_cos, double max_rmse, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        const double a = got[i], b = ref[i];
        mse += (a - b) * (a - b);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double rmse = std::sqrt(mse / double(std::max<size_t>(1, ref.size())));
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    if (nonfin > 0 || cos_sim < min_cos || rmse > max_rmse) {
        std::printf("FAIL %s: nonfin=%d cos=%.7f (min=%.6f) rmse=%.6f (max=%.6f)\n",
                    label, nonfin, cos_sim, min_cos, rmse, max_rmse);
        return 1;
    }
    return 0;
}

int test_conv_vec_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct Case { int H; int group; int B; int blk_len; bool want_q8; bool want_xh; };
    const Case cases[] = {
        {512,  16,  8, 0, true,  false},  // Q8_0 decode (M4 Apple9 primary hot path!)
        {2048, 16,  8, 0, true,  false},  // Qwen4 DFlash2 hidden_size=2048 Q8_0
        {3072, 16,  8, 0, true,  true},   // max H=3072 simultaneous Q8_0 + FP16 + FP32
        {2048, 16, 16, 8, true,  false},  // multi-slot blk_len=8 Q8_0
        {2048, 16,  8, 0, false, true},   // Apple10 FP16-only path (xq == nullptr)
        {1024,  4,  1, 0, true,  true},   // min group=4, B=1
        {768,   6,  8, 0, true,  true},   // negative guard: non-power-of-two group must safely fall back to scalar!
    };

    for (const auto& c : cases) {
        const int dyn_stride = 2 * 2 * (c.H / c.group);
        const size_t n_el = size_t(c.B) * size_t(c.H);
        const size_t nb_el = size_t(c.B) * size_t(c.H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.5f, 1.5f);
        auto h_dyn = rand_vec(size_t(c.B) * size_t(dyn_stride), rng, -0.4f, 0.4f);
        auto h_base = rand_vec(size_t(2 * c.H), rng, -0.4f, 0.4f);
        auto h_h0 = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_g = rand_vec(size_t(c.H), rng, 0.5f, 1.5f);

        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_g(h_g);
        Buffer d_h_ref(h_h0), d_h_vec(h_h0);
        Buffer d_xn_ref(n_el * sizeof(float)), d_xn_vec(n_el * sizeof(float));
        Buffer d_xq_ref(std::max<size_t>(64, n_el)), d_xq_vec(std::max<size_t>(64, n_el));
        Buffer d_xd_ref(std::max<size_t>(64, nb_el * sizeof(float))), d_xd_vec(std::max<size_t>(64, nb_el * sizeof(float)));
        Buffer d_xh_ref(std::max<size_t>(64, n_el * sizeof(uint16_t))), d_xh_vec(std::max<size_t>(64, n_el * sizeof(uint16_t)));

        ck(g::memset_device(d_xq_vec.ptr, 0xFF, std::max<size_t>(64, n_el)));
        ck(g::memset_device(d_xh_vec.ptr, 0xFF, std::max<size_t>(64, n_el * sizeof(uint16_t))));

        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_ref.as<float>(), d_g.as<float>(), d_xn_ref.as<float>(),
                                   c.H, c.group, 1e-6f,
                                   c.want_q8 ? d_xq_ref.ptr : nullptr, c.want_q8 ? d_xd_ref.as<float>() : nullptr,
                                   c.want_xh ? d_xh_ref.ptr : nullptr, c.B, c.blk_len, /*use_vec=*/false, s);
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_vec.as<float>(), d_g.as<float>(), d_xn_vec.as<float>(),
                                   c.H, c.group, 1e-6f,
                                   c.want_q8 ? d_xq_vec.ptr : nullptr, c.want_q8 ? d_xd_vec.as<float>() : nullptr,
                                   c.want_xh ? d_xh_vec.ptr : nullptr, c.B, c.blk_len, /*use_vec=*/true, s);
        ck(g::stream_synchronize(s));

        char lbl[128];
        std::snprintf(lbl, sizeof lbl, "conv_vec_h(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
        bad += compare(d_h_vec.read<float>(n_el), d_h_ref.read<float>(n_el), lbl, 1e-6f);
        std::snprintf(lbl, sizeof lbl, "conv_vec_xn(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
        bad += compare(d_xn_vec.read<float>(n_el), d_xn_ref.read<float>(n_el), lbl, 1e-5f);
        if (c.want_xh) {
            std::snprintf(lbl, sizeof lbl, "conv_vec_xh(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
            bad += compare_f16(d_xh_vec.read<uint16_t>(n_el), d_xh_ref.read<uint16_t>(n_el), 1, lbl);
        }
        if (c.want_q8) {
            auto xd_v = d_xd_vec.read<float>(nb_el);
            auto xd_r = d_xd_ref.read<float>(nb_el);
            std::snprintf(lbl, sizeof lbl, "conv_vec_xd(H=%d,B=%d,blk=%d)", c.H, c.B, c.blk_len);
            bad += compare(xd_v, xd_r, lbl, 1e-5f);
            auto xq_v = d_xq_vec.read<int8_t>(n_el);
            auto xq_r = d_xq_ref.read<int8_t>(n_el);
            int max_qdiff = 0;
            for (size_t i = 0; i < n_el; ++i) max_qdiff = std::max(max_qdiff, std::abs(int(xq_v[i]) - int(xq_r[i])));
            if (max_qdiff > 1) {
                std::printf("FAIL conv_vec_xq(H=%d,B=%d,blk=%d): max_qdiff=%d\n", c.H, c.B, c.blk_len, max_qdiff);
                ++bad;
            }
        }
    }

    // Negative alignment guard: misaligned xq_out (+1 byte) must safely fall back to scalar df2_conv_rms_quant
    {
        const int H = 512, group = 16, B = 4, dyn_stride = 2 * 2 * (H / group);
        const size_t n_el = size_t(B) * size_t(H), nb_el = size_t(B) * size_t(H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.3f, 0.3f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.3f, 0.3f);
        auto h_h0 = rand_vec(n_el, rng, -0.5f, 0.5f);
        auto h_g = rand_vec(size_t(H), rng, 0.8f, 1.2f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_h_ref(h_h0), d_h_vec(h_h0), d_g(h_g);
        Buffer d_xn_ref(n_el * sizeof(float)), d_xn_vec(n_el * sizeof(float));
        Buffer d_xq_ref(n_el + 16), d_xq_vec(n_el + 16);
        Buffer d_xd_ref(nb_el * sizeof(float)), d_xd_vec(nb_el * sizeof(float));
        void* unaligned_ref = static_cast<uint8_t*>(d_xq_ref.ptr) + 1;
        void* unaligned_vec = static_cast<uint8_t*>(d_xq_vec.ptr) + 1;
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_ref.as<float>(), d_g.as<float>(), d_xn_ref.as<float>(), H, group, 1e-6f,
                                   unaligned_ref, d_xd_ref.as<float>(), nullptr, B, 0, /*use_vec=*/false, s);
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h_vec.as<float>(), d_g.as<float>(), d_xn_vec.as<float>(), H, group, 1e-6f,
                                   unaligned_vec, d_xd_vec.as<float>(), nullptr, B, 0, /*use_vec=*/true, s);
        ck(g::stream_synchronize(s));
        bad += compare(d_xn_vec.read<float>(n_el), d_xn_ref.read<float>(n_el), "conv_vec_unaligned_xq_fallback", 0.0f);
        auto q_ref = d_xq_ref.read<int8_t>(n_el + 1);
        auto q_vec = d_xq_vec.read<int8_t>(n_el + 1);
        for (size_t i = 1; i < n_el + 1; ++i) {
            if (q_ref[i] != q_vec[i]) {
                std::printf("FAIL conv_vec_unaligned_xq_fallback: byte mismatch at %zu\n", i);
                ++bad;
                break;
            }
        }
    }

    // Metal ICB Graph capture + 3x replay for df2_conv_rms_quant_vec (Q8_0 + FP16)
    {
        const int H = 2048, group = 16, B = 8, dyn_stride = 2 * 2 * (H / group);
        const size_t n_el = size_t(B) * size_t(H), nb_el = size_t(B) * size_t(H >> 5);
        auto h_x = rand_vec(n_el, rng, -1.0f, 1.0f);
        auto h_dyn = rand_vec(size_t(B) * size_t(dyn_stride), rng, -0.3f, 0.3f);
        auto h_base = rand_vec(size_t(2 * H), rng, -0.3f, 0.3f);
        auto h_h0 = rand_vec(n_el, rng, -0.5f, 0.5f);
        auto h_g = rand_vec(size_t(H), rng, 0.8f, 1.2f);
        Buffer d_x(h_x), d_dyn(h_dyn), d_base(h_base), d_h(h_h0), d_g(h_g);
        Buffer d_xn(n_el * sizeof(float)), d_xq(n_el), d_xd(nb_el * sizeof(float)), d_xh(n_el * sizeof(uint16_t));
        Buffer d_href(h_h0), d_xnref(n_el * sizeof(float)), d_xqref(n_el), d_xdref(nb_el * sizeof(float));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                   d_h.as<float>(), d_g.as<float>(), d_xn.as<float>(), H, group, 1e-6f,
                                   d_xq.ptr, d_xd.as<float>(), d_xh.ptr, B, 0, /*use_vec=*/true, s);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        for (int it = 0; it < 3; ++it) {
            auto nx = rand_vec(n_el, rng, -1.0f, 1.0f);
            d_x.put(nx.data(), n_el * sizeof(float));
            d_h.put(h_h0.data(), n_el * sizeof(float));
            d_href.put(h_h0.data(), n_el * sizeof(float));
            ck(g::graph_launch(exec, s));
            md::df2_conv_rms_quant_raw(d_x.as<float>(), d_dyn.as<float>(), dyn_stride, d_base.as<float>(),
                                       d_href.as<float>(), d_g.as<float>(), d_xnref.as<float>(), H, group, 1e-6f,
                                       d_xqref.ptr, d_xdref.as<float>(), nullptr, B, 0, /*use_vec=*/false, s);
            ck(g::stream_synchronize(s));
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "conv_vec_graph_it%d", it);
            bad += compare(d_xn.read<float>(n_el), d_xnref.read<float>(n_el), lbl, 1e-5f);
        }
        ck(g::graph_exec_destroy(exec));
    }

    std::printf("conv_vec_parity (Q8_0 + FP16 + blk_len + ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// Minimal synthetic DFlash2 model fixture builder
struct SynthDf2Fixture {
    std::filesystem::path dir;
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 64, B = 8;
    int win = 2048, ks = 2, grp = 16, rank = 256, mask_id = 63;
    std::vector<float> embed;
    std::vector<float> head;

    explicit SynthDf2Fixture(std::mt19937& rng, int nh = 8, int nkv = 2, int b = 8)
        : NH(nh), NKV(nkv), B(b) {
        dir = std::filesystem::temp_directory_path() / "poly_df2_a10_parity_synth";
        std::filesystem::create_directories(dir);

        struct StTensor { std::string name; std::vector<int64_t> shape; std::vector<uint16_t> bf16; };
        std::vector<StTensor> tensors;
        auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            StTensor t{name, shape, std::vector<uint16_t>(size_t(n))};
            std::uniform_real_distribution<float> dist(-scale, scale);
            for (int64_t i = 0; i < n; ++i) t.bf16[size_t(i)] = f32_to_bf16(bias + dist(rng));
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
               << "    \"target_layer_ids\": [1, 3],\n"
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
        embed = rand_vec(size_t(V) * size_t(N), rng, -0.5f, 0.5f);
        head = rand_vec(size_t(V) * size_t(N), rng, -0.25f, 0.25f);
    }

    ~SynthDf2Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

int test_synthetic_drafter_e2e(std::mt19937& rng, bool is_a10) {
    int bad = 0;
    ResetOverrides guard;
    SynthDf2Fixture fx(rng);
    const int TAP_N = 2 * fx.N;
    const int n_ctx = 40;
    const int n_new = 4;
    const auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_step = rand_vec(size_t(n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_s2 = rand_vec(size_t(12) * size_t(TAP_N), rng, -0.5f, 0.5f);
    Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step), d_taps_s2(h_taps_s2);
    Buffer d_embed(fx.embed), d_head(fx.head);

    auto load_drafter = [&](p::DFlash2Drafter& d, p::DFlash2Drafter::WeightQuant wq, std::string& err) -> bool {
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = wq;
        opt.target_n_layer = 8;
        if (!d.load(fx.dir.string(), 0, err, opt)) return false;
        if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err)) return false;
        if (!d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) return false;
        return true;
    };

    struct RunResult {
        uint64_t vram_1slot = 0;
        uint64_t vram_4slots = 0;
        std::vector<float> fn_solo;
        std::vector<int32_t> tok_solo, tok_chain;
        std::vector<float> prob_solo, prob_chain;
        std::vector<int32_t> tok_ms[4];
        std::vector<float> prob_ms[4];
    };

    auto run_full_flow = [&](p::DFlash2Drafter& d, RunResult& res, const char* tag) -> bool {
        std::string err;
        d.reset();
        res.vram_1slot = d.vram_bytes();
        if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
            std::printf("FAIL %s context: %s\n", tag, err.c_str());
            return false;
        }
        res.tok_solo.resize(size_t(fx.B - 1));
        res.prob_solo.resize(size_t(fx.B - 1));
        // Run twice to exercise both capture + ICB replay
        if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, res.tok_solo.data(), res.prob_solo.data(), err)) {
            std::printf("FAIL %s draft1: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, res.tok_solo.data(), res.prob_solo.data(), err)) {
            std::printf("FAIL %s draft2(ICB): %s\n", tag, err.c_str());
            return false;
        }
        if (!d.debug_final_hidden(res.fn_solo, err)) {
            std::printf("FAIL %s debug_final_hidden: %s\n", tag, err.c_str());
            return false;
        }
        res.tok_chain.resize(size_t(fx.B - 1));
        res.prob_chain.resize(size_t(fx.B - 1));
        if (!d.draft_chain(n_ctx + n_new + fx.B - 1, res.tok_solo.back(),
                           res.tok_chain.data(), res.prob_chain.data(), err)) {
            std::printf("FAIL %s draft_chain: %s\n", tag, err.c_str());
            return false;
        }
        // Multi-slot flow: 4 slots -> M = 4 * 8 = 32 rows (exercises DF2_Q8_V2 on Apple10 too!)
        if (!d.init_slot_rings(4, err)) {
            std::printf("FAIL %s init_slot_rings: %s\n", tag, err.c_str());
            return false;
        }
        res.vram_4slots = d.vram_bytes();
        if (!d.copy_slot_ring(0, 1, err) || !d.copy_slot_ring(0, 3, err)) {
            std::printf("FAIL %s copy_slot_ring: %s\n", tag, err.c_str());
            return false;
        }
        if (!d.context_slot(2, d_taps_s2.as<float>(), 12, 0, err)) {
            std::printf("FAIL %s context_slot: %s\n", tag, err.c_str());
            return false;
        }
        p::DFlash2Drafter::SlotDraftItem items[4]{};
        for (int s_i = 0; s_i < 4; ++s_i) {
            res.tok_ms[s_i].resize(size_t(fx.B - 1));
            res.prob_ms[s_i].resize(size_t(fx.B - 1));
            items[s_i].slot = s_i;
            items[s_i].taps = (s_i % 2 == 0) ? d_taps_step.as<float>() : nullptr;
            items[s_i].n_new = (s_i % 2 == 0) ? 2 : 0;
            items[s_i].pos0 = (s_i == 2) ? 12 : (n_ctx + n_new);
            items[s_i].anchor = 7 + s_i;
            items[s_i].drafts = res.tok_ms[s_i].data();
            items[s_i].probs = res.prob_ms[s_i].data();
        }
        if (!d.draft_slots(items, 4, fx.B - 1, err) || !d.draft_slots(items, 4, fx.B - 1, err)) {
            std::printf("FAIL %s draft_slots: %s\n", tag, err.c_str());
            return false;
        }
        return true;
    };

    // 1) Baseline Q8_0 (ALL PR4 flags OFF)
    md::df2_a10_set_override(0);
    md::df2_q8_v2_set_override(0);
    md::df2_conv_vec_set_override(0);
    md::df2_kv_fp16_set_override(0);
    RunResult base_q8{};
    {
        p::DFlash2Drafter d;
        std::string err;
        if (!load_drafter(d, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
            !run_full_flow(d, base_q8, "base_q8")) {
            std::printf("FAIL base_q8 setup: %s\n", err.c_str());
            return 1;
        }
        if (md::df2_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL base_q8: scratch bytes=%zu != 0\n", md::df2_a10_scratch_allocated_bytes());
            ++bad;
        }
        // Toggle DF2_CONV_VEC=1 mid-lifetime on the SAME drafter (tests RuntimeModeKey graph invalidation!)
        md::df2_conv_vec_set_override(1);
        d.reset();
        for (int s_i = 1; s_i < 4; ++s_i) d.reset_slot(s_i);
        RunResult cvec_same{};
        if (!run_full_flow(d, cvec_same, "q8_conv_vec_hot_toggle")) return 1;
        bad += compare_cos_rmse(cvec_same.fn_solo, base_q8.fn_solo, 0.9999, 5e-3, "q8_conv_vec_fn_solo");
        bad += compare_rel(cvec_same.prob_solo, base_q8.prob_solo, 5e-3f, "q8_conv_vec_prob_solo");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "q8_conv_vec_prob_ms_s%d", s_i);
            bad += compare_rel(cvec_same.prob_ms[s_i], base_q8.prob_ms[s_i], 5e-3f, lbl);
        }
    }

    // 1b) BF16 exact FP16-KV parity (no Q8_0 activation rint() noise -> strict rmse < 1e-3, cos >= 0.99999!)
    RunResult bf16_base{};
    {
        md::df2_conv_vec_set_override(0);
        md::df2_kv_fp16_set_override(0);
        p::DFlash2Drafter db0;
        std::string err;
        if (!load_drafter(db0, p::DFlash2Drafter::WeightQuant::kBF16, err) ||
            !run_full_flow(db0, bf16_base, "bf16_base")) {
            std::printf("FAIL bf16_base: %s\n", err.c_str());
            return 1;
        }
        md::df2_conv_vec_set_override(1);
        md::df2_kv_fp16_set_override(1);
        p::DFlash2Drafter db1;
        RunResult bf16_kv16{};
        if (!load_drafter(db1, p::DFlash2Drafter::WeightQuant::kBF16, err) ||
            !run_full_flow(db1, bf16_kv16, "bf16_kv_fp16")) {
            std::printf("FAIL bf16_kv_fp16: %s\n", err.c_str());
            return 1;
        }
        bad += compare_cos_rmse(bf16_kv16.fn_solo, bf16_base.fn_solo, 0.99999, 1e-3, "kv_fp16_bf16_fn_solo");
        bad += compare_rel(bf16_kv16.prob_solo, bf16_base.prob_solo, 2e-3f, "kv_fp16_bf16_prob_solo");
        bad += compare_rel(bf16_kv16.prob_chain, bf16_base.prob_chain, 2e-3f, "kv_fp16_bf16_prob_chain");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "kv_fp16_bf16_prob_ms_s%d", s_i);
            bad += compare_rel(bf16_kv16.prob_ms[s_i], bf16_base.prob_ms[s_i], 2e-3f, lbl);
        }
    }

    // 2) STRATA_POLY_DF2_KV_FP16=1 + STRATA_METAL_DF2_CONV_VEC=1 on Q8_0 (runs on BOTH M4 and Apple10!)
    md::df2_kv_fp16_set_override(1);
    md::df2_conv_vec_set_override(1);
    {
        p::DFlash2Drafter d;
        std::string err;
        RunResult kv16_q8{};
        if (!load_drafter(d, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
            !run_full_flow(d, kv16_q8, "kv_fp16_q8")) {
            std::printf("FAIL kv_fp16_q8: %s\n", err.c_str());
            return 1;
        }
        const uint64_t expected_slot_saving =
            uint64_t(fx.L) * 2ULL * uint64_t(p::DFlash2Drafter::kRing) * uint64_t(fx.NKV) * uint64_t(fx.HD) * 2ULL;
        if (base_q8.vram_1slot - kv16_q8.vram_1slot != expected_slot_saving) {
            std::printf("FAIL kv_fp16 vram_1slot saving: got=%llu expected=%llu\n",
                        (unsigned long long)(base_q8.vram_1slot - kv16_q8.vram_1slot),
                        (unsigned long long)expected_slot_saving);
            ++bad;
        }
        if (base_q8.vram_4slots - kv16_q8.vram_4slots != 4ULL * expected_slot_saving) {
            std::printf("FAIL kv_fp16 vram_4slots saving: got=%llu expected=%llu\n",
                        (unsigned long long)(base_q8.vram_4slots - kv16_q8.vram_4slots),
                        (unsigned long long)(4ULL * expected_slot_saving));
            ++bad;
        }
        bad += compare_cos_rmse(kv16_q8.fn_solo, base_q8.fn_solo, 0.999, 2e-2, "kv_fp16_q8_fn_solo");
        bad += compare_rel(kv16_q8.prob_solo, base_q8.prob_solo, 6e-2f, "kv_fp16_q8_prob_solo");
        bad += compare_rel(kv16_q8.prob_chain, base_q8.prob_chain, 6e-2f, "kv_fp16_q8_prob_chain");
        for (int s_i = 0; s_i < 4; ++s_i) {
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "kv_fp16_q8_prob_ms_s%d", s_i);
            bad += compare_rel(kv16_q8.prob_ms[s_i], base_q8.prob_ms[s_i], 6e-2f, lbl);
        }
    }

    // 3) Q4_0 regression check (baseline vs DF2_CONV_VEC=1 + DF2_KV_FP16=1)
    {
        md::df2_conv_vec_set_override(0);
        md::df2_kv_fp16_set_override(0);
        p::DFlash2Drafter d0;
        std::string err;
        RunResult q4_base{};
        if (!load_drafter(d0, p::DFlash2Drafter::WeightQuant::kQ4_0, err) ||
            !run_full_flow(d0, q4_base, "q4_base")) {
            std::printf("FAIL q4_base: %s\n", err.c_str());
            return 1;
        }
        md::df2_conv_vec_set_override(1);
        md::df2_kv_fp16_set_override(1);
        p::DFlash2Drafter d1;
        RunResult q4_opt{};
        if (!load_drafter(d1, p::DFlash2Drafter::WeightQuant::kQ4_0, err) ||
            !run_full_flow(d1, q4_opt, "q4_conv_vec_kv16")) {
            std::printf("FAIL q4_conv_vec_kv16: %s\n", err.c_str());
            return 1;
        }
        bad += compare_cos_rmse(q4_opt.fn_solo, q4_base.fn_solo, 0.999, 2e-2, "q4_opt_fn_solo");
        bad += compare_rel(q4_opt.prob_solo, q4_base.prob_solo, 6e-2f, "q4_opt_prob_solo");
    }

    // 4) Apple10 live E2E with DF2_A10=1 + DF2_Q8_V2=1 + DF2_CONV_VEC=1 (both KV_FP16=0 and KV_FP16=1)
    if (is_a10) {
        md::df2_a10_set_override(1);
        md::df2_q8_v2_set_override(1);
        md::df2_conv_vec_set_override(1);
        for (int kv16 = 0; kv16 < 2; ++kv16) {
            md::df2_kv_fp16_set_override(kv16);
            p::DFlash2Drafter da10;
            std::string err;
            RunResult a10_res{};
            const char* tag = kv16 ? "apple10_q8_kv16" : "apple10_q8_kv32";
            if (!load_drafter(da10, p::DFlash2Drafter::WeightQuant::kQ8_0, err) ||
                !run_full_flow(da10, a10_res, tag)) {
                std::printf("FAIL %s: %s\n", tag, err.c_str());
                return 1;
            }
            // DF2_A10=1 uses FP16 activations (higher precision than base_q8's INT8 activations),
            // so verify both tight fidelity against the unquantized BF16 reference AND parity vs base_q8.
            const double min_cos = 0.999;
            const double max_rmse = 2e-2;
            const float prob_tol = 1e-1f;
            bad += compare_cos_rmse(a10_res.fn_solo, bf16_base.fn_solo, 0.9995, 2.5e-2,
                                    kv16 ? "apple10_q8_kv16_vs_bf16_fn_solo" : "apple10_q8_kv32_vs_bf16_fn_solo");
            bad += compare_cos_rmse(a10_res.fn_solo, base_q8.fn_solo, min_cos, max_rmse,
                                    kv16 ? "apple10_q8_kv16_fn_solo" : "apple10_q8_kv32_fn_solo");
            bad += compare_rel(a10_res.prob_solo, base_q8.prob_solo, prob_tol,
                               kv16 ? "apple10_q8_kv16_prob_solo" : "apple10_q8_kv32_prob_solo");
            for (int s_i = 0; s_i < 4; ++s_i) {
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "%s_prob_ms_s%d", tag, s_i);
                bad += compare_rel(a10_res.prob_ms[s_i], base_q8.prob_ms[s_i], prob_tol, lbl);
            }
            if (!md::df2_a10_tile_arrive_all_zero()) {
                std::printf("FAIL %s: tile_arrive counters not reset to 0\n", tag);
                ++bad;
            }
        }
    }

    std::printf("synthetic_drafter_e2e (KV_FP16 + CONV_VEC + Q4_0 + multi-slot): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_apple10_gemms(g::Stream s, std::mt19937& rng, bool is_a10) {
    if (!is_a10) {
        std::printf("apple10_gemms: SKIP live Metal 4 COOP_K4 GEMM on non-Apple10 (policy/zero-VRAM verified)\n");
        return 0;
    }
    int bad = 0;
    ResetOverrides guard;
    md::df2_a10_set_override(1);
    md::df2_q8_v2_set_override(1);

    if (!md::df2_a10_compile_all_pipelines() || !md::df2_a10_v2_compile_all_pipelines()) {
        std::printf("FAIL apple10_gemms: Metal 4 pipeline compilation failed\n");
        return 1;
    }

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);

    auto run_shape = [&](int n_in, const std::vector<int>& n_outs_vec, const std::vector<int>& ncols_list,
                         const char* tag) {
        const int n_mats = int(n_outs_vec.size());
        const int nb = n_in >> 5;
        int n_outs[3]{};
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_ptrs[3]{};
        const void* wd_ptrs[3]{};
        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = n_outs_vec[size_t(j)];
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
            d_wd.back()->put(hd.data(), hd.size() * 2u);
            wq_ptrs[j] = d_wq.back()->ptr;
            wd_ptrs[j] = d_wd.back()->ptr;
        }

        for (int ncols : ncols_list) {
            auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
            Buffer d_x(h_x);
            Buffer d_xh(size_t(ncols) * size_t(n_in) * sizeof(uint16_t));
            Buffer d_xq(size_t(ncols) * size_t(n_in));
            Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
            md::df2_f32_to_half_raw(d_x.as<float>(), d_xh.ptr, int64_t(ncols) * n_in, s);
            md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

            std::vector<std::unique_ptr<Buffer>> d_y_ref, d_y_got;
            float* yref_p[3]{};
            float* ygot_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                const size_t bytes = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
                d_y_ref.push_back(std::make_unique<Buffer>(bytes));
                d_y_got.push_back(std::make_unique<Buffer>(bytes));
                ck(g::memset_device(d_y_got.back()->ptr, 0xFF, bytes));
                yref_p[j] = d_y_ref.back()->as<float>();
                ygot_p[j] = d_y_got.back()->as<float>();
            }
            md::df2_baseline_gemm_q8(wq_ptrs, wd_ptrs, d_xq.ptr, d_xd.as<float>(),
                                     yref_p, n_outs, n_mats, n_in, ncols,
                                     ncols > 8 ? "df2_gemm_q8_ctx_mma" : "df2_gemm_q8_2", s);
            bool ok = false;
            if (ncols <= 16) {
                ok = md::df2_a10_gemm_q8(wq_ptrs, wd_ptrs, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, s);
            } else {
                ok = md::df2_a10_v2_gemm_q8(wq_ptrs, wd_ptrs, d_xh.ptr, ygot_p, n_outs, n_mats, n_in, ncols, 1, s);
            }
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL apple10_gemms %s launch ncols=%d\n", tag, ncols);
                ++bad;
                continue;
            }
            for (int j = 0; j < n_mats; ++j) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "a10_%s(M=%d,mat=%d)", tag, ncols, j);
                bad += compare_rel(d_y_got[j]->read<float>(size_t(ncols) * size_t(n_outs[j])),
                                   d_y_ref[j]->read<float>(size_t(ncols) * size_t(n_outs[j])), 2e-2f, lbl);
            }
            if (!md::df2_a10_tile_arrive_all_zero()) {
                std::printf("FAIL apple10_gemms %s ncols=%d: tile_arrive non-zero\n", tag, ncols);
                ++bad;
            }
        }
    };

    // Cover all auto-selected v1 + v2 shapes + non-TN-multiple tail masking
    run_shape(2048, {512, 1024, 256},  {4, 8, 16, 17, 24, 32}, "std_2k_sk");         // 16_k8_sk + pad_m32_16_k8_sk
    run_shape(8192, {512, 1024, 256},  {4, 8, 16},             "k8192_sk4");         // 16_k4_sk (sk=4)
    run_shape(2048, {4096, 4096, 2048},{4, 8, 16, 24, 32},     "rows10240_tn32");    // 32_k4 + pad_m32_32_k4 (TN=32 hoisted)
    run_shape(2048, {512, 256},        {8, 24, 32},            "rows768_pad_gz2");   // 16_k8_sk + pad_16_k8_sk (gz=2)
    run_shape(1024, {512, 1024, 256},  {8, 16},                "16k8");              // n_in < 2048 -> 16_k8
    run_shape(2048, {2048, 2048},      {8, 16},                "16k4");              // total_rows=4096 -> 16_k4
    run_shape(192,  {512, 256},        {8},                    "16k2");              // n_in%128!=0 -> 16_k2
    run_shape(2048, {515, 259},        {8, 24},                "tail_mask_tn16");    // non-16-multiple tail masking
    run_shape(2048, {5123, 5125},      {8, 24},                "tail_mask_tn32");    // non-32-multiple TN=32 tail masking

    // Explicitly exercise df2_a10_q8_16_k2_sk (sk=2 & sk=4) + multi-stream concurrent Split-K isolation
    {
        const int n_in = 1024, nb = n_in >> 5, ncols = 8;
        const int n_outs[2] = {512, 256};
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_p[2]{};
        const void* wd_p[2]{};
        for (int j = 0; j < 2; ++j) {
            std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& c : hq) c = int8_t(cdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
            d_wd.back()->put(hd.data(), hd.size() * 2u);
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
        }
        auto h_x1 = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
        auto h_x2 = rand_vec(size_t(24) * size_t(n_in), rng, -1.0f, 1.0f);
        Buffer d_x1(h_x1), d_x2(h_x2);
        Buffer d_xh1(size_t(ncols) * size_t(n_in) * 2u), d_xq1(size_t(ncols) * size_t(n_in)), d_xd1(size_t(ncols) * size_t(nb) * 4u);
        Buffer d_xh2(size_t(24) * size_t(n_in) * 2u), d_xq2(size_t(24) * size_t(n_in)), d_xd2(size_t(24) * size_t(nb) * 4u);
        md::df2_f32_to_half_raw(d_x1.as<float>(), d_xh1.ptr, int64_t(ncols) * n_in, s);
        md::df2_baseline_quant_rows(d_x1.as<float>(), n_in, d_xq1.ptr, d_xd1.as<float>(), ncols, s);
        md::df2_f32_to_half_raw(d_x2.as<float>(), d_xh2.ptr, int64_t(24) * n_in, s);
        md::df2_baseline_quant_rows(d_x2.as<float>(), n_in, d_xq2.ptr, d_xd2.as<float>(), 24, s);
        Buffer d_yr10(size_t(ncols) * size_t(n_outs[0]) * 4u), d_yr11(size_t(ncols) * size_t(n_outs[1]) * 4u);
        Buffer d_yg10(size_t(ncols) * size_t(n_outs[0]) * 4u), d_yg11(size_t(ncols) * size_t(n_outs[1]) * 4u);
        Buffer d_yr20(size_t(24) * size_t(n_outs[0]) * 4u), d_yr21(size_t(24) * size_t(n_outs[1]) * 4u);
        Buffer d_yg20(size_t(24) * size_t(n_outs[0]) * 4u), d_yg21(size_t(24) * size_t(n_outs[1]) * 4u);
        float* yr1[2] = {d_yr10.as<float>(), d_yr11.as<float>()};
        float* yg1[2] = {d_yg10.as<float>(), d_yg11.as<float>()};
        float* yr2[2] = {d_yr20.as<float>(), d_yr21.as<float>()};
        float* yg2[2] = {d_yg20.as<float>(), d_yg21.as<float>()};
        md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq1.ptr, d_xd1.as<float>(), yr1, n_outs, 2, n_in, ncols, "df2_gemm_q8_2", s);
        md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq2.ptr, d_xd2.as<float>(), yr2, n_outs, 2, n_in, 24, "df2_gemm_q8_ctx_mma", s);
        ck(g::stream_synchronize(s));

        g::Stream s1 = nullptr, s2 = nullptr;
        ck(g::stream_create(&s1));
        ck(g::stream_create(&s2));
        // Concurrent Split-K dispatches across two distinct streams (exercises per-stream Df2A10Scratch isolation!)
        const bool ok1 = md::df2_a10_gemm_q8_cfg_sk(wq_p, wd_p, d_xh1.ptr, yg1, n_outs, 2, n_in, ncols, 16, 2, 4, s1);
        const bool ok2 = md::df2_a10_v2_gemm_q8(wq_p, wd_p, d_xh2.ptr, yg2, n_outs, 2, n_in, 24, 1, s2);
        ck(g::stream_synchronize(s1));
        ck(g::stream_synchronize(s2));
        ck(g::stream_destroy(s1));
        ck(g::stream_destroy(s2));
        if (!ok1 || !ok2) {
            std::printf("FAIL apple10_gemms multi-stream concurrent Split-K ok1=%d ok2=%d\n", int(ok1), int(ok2));
            ++bad;
        } else {
            bad += compare_rel(d_yg10.read<float>(size_t(ncols) * size_t(n_outs[0])),
                               d_yr10.read<float>(size_t(ncols) * size_t(n_outs[0])), 2e-2f, "a10_ms_s1_k2sk4_m0");
            bad += compare_rel(d_yg11.read<float>(size_t(ncols) * size_t(n_outs[1])),
                               d_yr11.read<float>(size_t(ncols) * size_t(n_outs[1])), 2e-2f, "a10_ms_s1_k2sk4_m1");
            bad += compare_rel(d_yg20.read<float>(size_t(24) * size_t(n_outs[0])),
                               d_yr20.read<float>(size_t(24) * size_t(n_outs[0])), 2e-2f, "a10_ms_s2_v2_m0");
            bad += compare_rel(d_yg21.read<float>(size_t(24) * size_t(n_outs[1])),
                               d_yr21.read<float>(size_t(24) * size_t(n_outs[1])), 2e-2f, "a10_ms_s2_v2_m1");
        }
        if (!md::df2_a10_tile_arrive_all_zero()) {
            std::printf("FAIL apple10_gemms multi-stream: tile_arrive non-zero\n");
            ++bad;
        }
    }

    std::printf("apple10_gemms (all 10 pipelines + tail mask + multi-stream): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_df2_gemm_q8_mma32_and_policy(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    auto check_pick = [&](const md::MetalHwTopo& topo, uint64_t ram_bytes, int env, bool autotune, bool optimize,
                          int ncols, int n_in, int total_rows, bool all_mult8,
                          const char* exp_name, uint32_t exp_rptg, uint32_t exp_threads, const char* tag) {
        uint32_t rptg = 0, threads = 0;
        const char* got = md::df2_gemm_q8_kernel_name(topo, ram_bytes, env, autotune, optimize,
                                                      ncols, n_in, total_rows, all_mult8, &rptg, &threads);
        if (std::strcmp(got, exp_name) != 0 || rptg != exp_rptg || threads != exp_threads) {
            std::printf("FAIL df2_q8_policy [%s]: got=%s(rptg=%u,thr=%u) expected=%s(rptg=%u,thr=%u)\n",
                        tag, got, rptg, threads, exp_name, exp_rptg, exp_threads);
            ++bad;
        }
    };

    // 1) Tier policy verification across Apple9 M4, unmeasured Apple9, and Apple10
    constexpr uint64_t k16G = uint64_t(16) << 30;
    constexpr uint64_t k24G = uint64_t(24) << 30;
    constexpr uint64_t k32G = uint64_t(32) << 30;
    constexpr uint64_t k64G = uint64_t(64) << 30;

    md::MetalHwTopo m4{};
    m4.is_apple10 = false;
    m4.gpu_gen = 16;
    m4.gpu_cores = 10;
    m4.host_ram_bytes = k16G;

    // Apple9 M4 default ON (autotune=1) for both 8c (binned Air) and 10c (full base M4):
    // 512..3072 -> mma32, 4096/8192 -> mma64, 256 -> k4
    for (int cores : {8, 10}) {
        md::MetalHwTopo m4_c = m4;
        m4_c.gpu_cores = cores;
        for (int rows : {512, 1024, 2048, 3072})
            check_pick(m4_c, k16G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_mma32");
        for (int rows : {4096, 8192})
            check_pick(m4_c, k16G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma64", 64u, 128u, "m4_mma64");
        check_pick(m4_c, k16G, -1, true, true, 8, 2048, 256, true, "df2_gemm_q8_k4", 1u, 128u, "m4_256_k4");
    }
    // Upper verified boundary (16c, 24 GiB) -> ON
    md::MetalHwTopo m4_hi = m4;
    m4_hi.gpu_cores = 16;
    m4_hi.host_ram_bytes = k24G;
    check_pick(m4_hi, k24G, -1, true, true, 4, 1024, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_16c_24g");
    // Rollback switches & guards on Apple9 M4
    check_pick(m4, k16G, -1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_autotune0");
    check_pick(m4, k16G, -1, false, true, 8, 2048, 512, true, "df2_gemm_q8_k4", 1u, 128u, "m4_autotune0_512");
    check_pick(m4, k16G, 0, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_env0_2048");
    check_pick(m4, k16G, 0, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "m4_env0_8192");
    check_pick(m4, k16G, 1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m4_env1_override");
    check_pick(m4, k16G, -1, true, false, 8, 2048, 2048, true, "df2_gemm_q8", 4u, 128u, "m4_opt0");
    check_pick(m4, k16G, -1, true, true, 8, 2048, 2048, false, "df2_gemm_q8_2", 2u, 64u, "m4_not_mult8");
    check_pick(m4, k16G, -1, true, true, 3, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_ncols3");
    check_pick(m4, k16G, -1, true, true, 8, 128, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m4_nin128");

    // Apple9 M3 24 GiB verified tier (gpu_gen=15, 8..10c, >18..<=24 GiB): default ON (mma32/mma64) with
    // autotune=1, clean rollback with autotune=0 or env=0, and synthetic ram_bytes override support.
    constexpr uint64_t k18G = uint64_t(18) << 30;
    md::MetalHwTopo m3_24g{};
    m3_24g.is_apple10 = false;
    m3_24g.gpu_gen = 15;
    m3_24g.gpu_cores = 10;
    m3_24g.host_ram_bytes = k24G;
    for (int cores : {8, 10}) {
        md::MetalHwTopo m3_c = m3_24g;
        m3_c.gpu_cores = cores;
        for (int rows : {512, 1024, 2048, 3072})
            check_pick(m3_c, k24G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma32", 32u, 128u, "m3_24g_mma32");
        for (int rows : {4096, 8192})
            check_pick(m3_c, k24G, -1, true, true, 8, 2048, rows, true, "df2_gemm_q8_mma64", 64u, 128u, "m3_24g_mma64");
        check_pick(m3_c, k24G, -1, true, true, 8, 2048, 256, true, "df2_gemm_q8_k4", 1u, 128u, "m3_24g_256_k4");
    }
    check_pick(m3_24g, k24G, -1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m3_24g_autotune0");
    check_pick(m3_24g, k24G, -1, false, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "m3_24g_autotune0_8192");
    check_pick(m3_24g, k24G, 0, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m3_24g_env0_2048");
    check_pick(m3_24g, k24G, 0, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "m3_24g_env0_8192");
    check_pick(m3_24g, k24G, 1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m3_24g_env1_override");
    // Layer 1 Apple9 base tiers (gen 15/16, >= 8 cores, any RAM): default ON (mma32/mma64) with autotune=1.
    for (const auto& t_on : {
             [&] { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 8; t.host_ram_bytes = k16G; return t; }(),
             [&] { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 10; t.host_ram_bytes = k16G; return t; }(),
             [&] { auto t = m3_24g; t.host_ram_bytes = k18G; return t; }(),
             [&] { auto t = m3_24g; t.gpu_cores = 14; t.host_ram_bytes = k18G; return t; }(),
             [&] { auto t = m3_24g; t.gpu_cores = 14; return t; }(),
             [&] { auto t = m3_24g; t.gpu_cores = 18; return t; }(),
             [&] { auto t = m3_24g; t.host_ram_bytes = k32G; return t; }(),
             [&] { auto t = m4; t.gpu_cores = 20; t.host_ram_bytes = k64G; return t; }(),
             [&] { auto t = m4; t.host_ram_bytes = k32G; return t; }(),
         }) {
        check_pick(t_on, t_on.host_ram_bytes, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "a9_base_mma32");
        check_pick(t_on, t_on.host_ram_bytes, -1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_mma64", 64u, 128u, "a9_base_mma64");
        check_pick(t_on, t_on.host_ram_bytes, -1, false, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "a9_base_at0");
    }

    // Excluded tiers (Apple7/8 gen < 15, < 8 cores, Apple11): default OFF (_2), explicit env=1 -> mma
    auto check_excluded_non_a10 = [&](md::MetalHwTopo t, uint64_t ram, const char* tag) {
        check_pick(t, ram, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_mma64", 64u, 128u, tag);
    };
    { auto t = m3_24g; t.gpu_cores = 7; check_excluded_non_a10(t, k24G, "a9_gen15_7c_24g"); }
    { auto t = m3_24g; t.gpu_gen = 14; check_excluded_non_a10(t, k24G, "a8_gen14_10c_24g"); }
    { auto t = m4; t.gpu_cores = 7; check_excluded_non_a10(t, k16G, "a9_gen16_7c"); }
    { auto t = m4; t.gpu_gen = 13; check_excluded_non_a10(t, k16G, "a7_gen13_10c"); }

    // Apple10 gen17: 2048/4096 -> _2, 8192 -> mma64, never mma32; Apple11 stays OFF when unset
    md::MetalHwTopo a10{};
    a10.is_apple10 = true;
    a10.gpu_gen = 17;
    a10.gpu_cores = 20;
    a10.host_ram_bytes = k64G;
    check_pick(a10, k64G, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "a10_2048");
    check_pick(a10, k64G, -1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_2", 2u, 64u, "a10_4096");
    check_pick(a10, k64G, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_mma64", 64u, 128u, "a10_8192");
    check_pick(a10, k64G, 1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "a10_env1_no_mma32");
    check_pick(a10, k64G, -1, false, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "a10_autotune0");
    check_pick(a10, k64G, 0, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "a10_env0");
    {
        md::MetalHwTopo a11 = a10;
        a11.is_apple11 = true;
        a11.gpu_gen = 18;
        check_pick(a11, k64G, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, "a11_default_off");
        check_pick(a11, k64G, 1, false, true, 8, 2048, 8192, true, "df2_gemm_q8_mma64", 64u, 128u, "a11_env1");
    }

    // 2) Live GPU numerical parity: df2_gemm_q8_mma32 vs df2_gemm_q8_2 (runs on both Apple9 and Apple10!)
    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
    struct Shape { std::vector<int> n_outs; const char* tag; };
    const Shape shapes[] = {
        {{512},             "512_1m"},
        {{256, 256},        "512_2m"},
        {{512, 512},        "1024_2m"},
        {{1024, 512, 512},  "2048_3m"},
        {{1024, 1024, 1024},"3072_3m"},
        {{256, 264},        "520_tail2m"},
        {{1024, 512, 520},  "2056_tail3m"},
    };
    constexpr int kGuardFloats = 16;
    constexpr float kGuardVal = -98765.25f;

    for (int n_in : {1024, 2048}) {
        const int nb = n_in >> 5;
        for (const auto& sh : shapes) {
            const int n_mats = int(sh.n_outs.size());
            int n_outs[3]{};
            std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
            const void* wq_p[3]{};
            const void* wd_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                n_outs[j] = sh.n_outs[size_t(j)];
                std::vector<int8_t> hq(size_t(n_outs[j]) * size_t(n_in));
                std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
                for (auto& c : hq) c = int8_t(cdist(rng));
                for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
                d_wq.push_back(std::make_unique<Buffer>(hq.size()));
                d_wq.back()->put(hq.data(), hq.size());
                d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
                d_wd.back()->put(hd.data(), hd.size() * 2u);
                wq_p[j] = d_wq.back()->ptr;
                wd_p[j] = d_wd.back()->ptr;
            }
            for (int ncols : {4, 6, 8}) {
                auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
                Buffer d_x(h_x);
                Buffer d_xq(size_t(ncols) * size_t(n_in));
                Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
                md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

                std::vector<std::unique_ptr<Buffer>> d_yref, d_ygot;
                float* yref_p[3]{};
                float* ygot_p[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    std::vector<float> init(n_el + kGuardFloats, NAN);
                    for (int g_i = 0; g_i < kGuardFloats; ++g_i) init[n_el + size_t(g_i)] = kGuardVal;
                    d_yref.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
                    d_ygot.push_back(std::make_unique<Buffer>(init.size() * sizeof(float)));
                    d_ygot.back()->put(init.data(), init.size() * sizeof(float));
                    yref_p[j] = d_yref.back()->as<float>();
                    ygot_p[j] = d_ygot.back()->as<float>();
                }
                md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                         yref_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q8_2", s);
                md::df2_baseline_gemm_q8(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                         ygot_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q8_mma32", s);
                ck(g::stream_synchronize(s));
                for (int j = 0; j < n_mats; ++j) {
                    const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                    auto got_full = d_ygot[j]->read<float>(n_el + kGuardFloats);
                    int oob = 0;
                    for (int g_i = 0; g_i < kGuardFloats; ++g_i)
                        if (got_full[n_el + size_t(g_i)] != kGuardVal) ++oob;
                    if (oob) {
                        std::printf("FAIL mma32_%s(K=%d,M=%d,mat=%d): %d OOB guard writes\n",
                                    sh.tag, n_in, ncols, j, oob);
                        bad += oob;
                    }
                    std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(n_el));
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "mma32_%s(K=%d,M=%d,mat=%d)", sh.tag, n_in, ncols, j);
                    bad += compare_rel(got, d_yref[j]->read<float>(n_el), 1e-4f, lbl);
                }
            }
        }
    }

    std::printf("df2_gemm_q8_mma32_and_policy: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Apple10 DF2 Attn MPP + Fast Tree16 Select Parity Tests
// ============================================================================

std::vector<uint8_t> pack_q4_codebook(const std::vector<uint16_t>& bf16, int n_rows, int rank) {
    const int n_blks = rank >> 5;
    std::vector<uint8_t> out(size_t(n_rows) * size_t(n_blks) * 18u, 0u);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_blks; ++b) {
            const size_t s_off = size_t(r) * size_t(rank) + size_t(b) * 32u;
            float v[32];
            float amax = 0.0f, mx = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const uint32_t u = uint32_t(bf16[s_off + size_t(i)]) << 16u;
                std::memcpy(&v[i], &u, 4);
                const float av = std::fabs(v[i]);
                if (av > amax) {
                    amax = av;
                    mx = v[i];
                }
            }
            const float d = mx / -8.0f;
            const uint16_t dbits = ggml_fp32_to_fp16(d);
            uint8_t* dst = out.data() + (size_t(r) * size_t(n_blks) + size_t(b)) * 18u;
            dst[0] = uint8_t(dbits & 0xFFu);
            dst[1] = uint8_t(dbits >> 8u);
            const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int q0 = std::clamp(int(v[i] * inv + 8.5f), 0, 15);
                const int q1 = std::clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
                dst[2 + i] = uint8_t(q0 | (q1 << 4));
            }
        }
    }
    return out;
}

int test_df2_opt_attn_mpp_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    ResetOverrides guard;
    if (!std::getenv("STRATA_METAL_DF2_ATTN_MPP")) {
        const bool expect_on = is_a10 && md::mm_backend() == md::MmBackend::Metal4Mpp &&
                               g::metal::optimize() && md::metal_tier_defaults_now().df2_attn_mpp;
        if (md::df2_attn_mpp_enabled() != expect_on) {
            std::printf("FAIL df2_opt_attn_mpp: default mismatch (got=%d exp=%d)\n",
                        int(md::df2_attn_mpp_enabled()), int(expect_on));
            ++bad;
        }
        md::set_metal_autotune_override_for_test(0);
        if (md::df2_attn_mpp_enabled()) {
            std::printf("FAIL df2_opt_attn_mpp: autotune=0 must roll back to OFF\n");
            ++bad;
        }
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!is_a10) {
        md::df2_attn_mpp_set_override(1);
        if (md::df2_attn_mpp_enabled()) {
            std::printf("FAIL df2_opt_attn_mpp: non-Apple10 must keep DF2_ATTN_MPP OFF\n");
            ++bad;
        }
        std::printf("df2_opt_attn_mpp_parity: SKIP live Metal 4 MPP on non-Apple10 (policy %s)\n",
                    bad ? "FAIL" : "OK");
        return bad;
    }

    md::df2_attn_mpp_set_override(1);
    if (!md::df2_attn_mpp_compile_pipeline() || !md::df2_attn_mpp_enabled()) {
        std::printf("FAIL df2_opt_attn_mpp: pipeline compilation or enable failed on Apple10\n");
        return 1;
    }
    md::df2_attn_mpp_set_override(0);
    if (md::df2_attn_mpp_enabled()) {
        std::printf("FAIL df2_opt_attn_mpp: override=0 failed to disable\n");
        ++bad;
    }
    md::df2_attn_mpp_set_override(1);

    constexpr int kRing = 2064;
    constexpr int kWin = 2048;
    constexpr int kHd = 128;
    constexpr int kBlk = 8;
    constexpr int kMaxChunks = 33;
    constexpr int kMaxSpec = 7;

    struct AttnShape {
        int n_heads;
        int n_kv;
        const char* tag;
    };
    const AttnShape attn_shapes[] = {
        {16, 2, "h16_kv2_gqa8"},  // real Qwen4 DFlash2 shape (q_tiles=2)
        {32, 8, "h32_kv8_gqa4"},  // gqa=4 (q_tiles=1)
    };

    struct AttnCase {
        int s_pos;
        int is_causal;
        int n_spec;
        bool use_tag;
        bool stale_pattern;
        const char* name;
    };
    const AttnCase cases[] = {
        {12,   1, 0, false, false, "s12_causal_notag"},
        {12,   0, 0, false, false, "s12_noncausal_notag"},
        {2048, 1, 0, false, false, "s2048_causal_notag"},
        {2048, 0, 0, false, false, "s2048_noncausal_notag"},
        {2048, 1, 0, true,  true,  "s2048_causal_stale_tag_nan"},
        {2048, 1, 7, true,  true,  "s2048_causal_nspec7_stale_tag"},
        {5000, 1, 4, true,  true,  "s5000_wrap_nspec4_stale_tag"},
    };

    const int32_t epoch = 17;
    Buffer d_s(sizeof(int32_t)), d_ep(sizeof(int32_t));
    Buffer d_tag(size_t(kRing) * sizeof(int64_t));
    d_ep.put(&epoch, sizeof(epoch));

    for (const auto& sh : attn_shapes) {
        const int kHeads = sh.n_heads;
        const int kKv = sh.n_kv;
        const int q_tiles = (kHeads / kKv) / 4;
        const int n_tiles = kKv * q_tiles;

        const size_t q_el = size_t(kBlk) * size_t(kHeads) * size_t(kHd);
        const size_t kv_ring_el = size_t(kKv) * size_t(kRing) * size_t(kHd);
        const size_t kv_blk_el = size_t(kBlk) * size_t(kKv) * size_t(kHd);
        const size_t kv_spec_el = size_t(kMaxSpec) * size_t(kKv) * size_t(kHd);
        const size_t part_el = size_t(kMaxChunks) * size_t(n_tiles) * 32u * 130u;

        auto h_q = rand_vec(q_el, rng, -1.5f, 1.5f);
        auto h_kblk = rand_vec(kv_blk_el, rng, -1.5f, 1.5f);
        auto h_vblk = rand_vec(kv_blk_el, rng, -1.5f, 1.5f);
        auto h_speck = rand_vec(kv_spec_el, rng, -1.5f, 1.5f);
        auto h_specv = rand_vec(kv_spec_el, rng, -1.5f, 1.5f);

        std::vector<uint16_t> h_kring_clean(kv_ring_el), h_vring_clean(kv_ring_el);
        {
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
            for (size_t i = 0; i < kv_ring_el; ++i) {
                h_kring_clean[i] = ggml_fp32_to_fp16(dist(rng));
                h_vring_clean[i] = ggml_fp32_to_fp16(dist(rng));
            }
        }

        Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk), d_speck(h_speck), d_specv(h_specv);
        Buffer d_kring(kv_ring_el * sizeof(uint16_t)), d_vring(kv_ring_el * sizeof(uint16_t));
        Buffer d_part_ref(part_el * sizeof(float)), d_part_mpp(part_el * sizeof(float));
        Buffer d_ao_ref(q_el * sizeof(float)), d_ao_mpp(q_el * sizeof(float));

        for (const auto& tc : cases) {
            d_s.put(&tc.s_pos, sizeof(tc.s_pos));
            auto h_kr = h_kring_clean;
            auto h_vr = h_vring_clean;

            const int lo = (kWin > 0 && tc.s_pos - (kWin - 1) > 0) ? (tc.s_pos - (kWin - 1)) : 0;
            const int s_real = tc.s_pos - tc.n_spec;
            const int nctx = (s_real > lo) ? (s_real - lo) : 0;
            std::vector<int64_t> h_tag(size_t(kRing), -1);
            for (int k = 0; k < nctx; ++k) {
                const int p = lo + k;
                const int slot = p % kRing;
                bool stale = false;
                if (tc.stale_pattern) {
                    // Chunk 0 partial stale, chunk 5 ALL stale (tests -INFINITY chunk),
                    // chunk 10 sub-tile 0 ALL stale / sub-tile 1 valid,
                    // chunk 11 sub-tile 0 valid / sub-tile 1 ALL stale, chunk 31 scattered stale.
                    if (k >= 10 && k < 25) stale = true;
                    if (k >= 5 * 64 && k < 6 * 64) stale = true;
                    if (k >= 10 * 64 && k < 10 * 64 + 32) stale = true;
                    if (k >= 11 * 64 + 32 && k < 12 * 64) stale = true;
                    if (k >= 31 * 64 && (k % 5 == 0)) stale = true;
                }
                if (stale) {
                    h_tag[size_t(slot)] = (int64_t(epoch - 1) << 32) | int64_t(p);
                    // Poison stale ring slots with FP16 NaN (0x7E00) to prove MPP zeros them before matmul2d.
                    for (int h = 0; h < kKv; ++h) {
                        const size_t base = (size_t(h) * size_t(kRing) + size_t(slot)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            h_kr[base + size_t(d)] = 0x7E00u;
                            h_vr[base + size_t(d)] = 0x7C00u;  // +Inf
                        }
                    }
                } else {
                    h_tag[size_t(slot)] = (int64_t(epoch) << 32) | int64_t(p);
                }
            }
            d_kring.put(h_kr.data(), h_kr.size() * sizeof(uint16_t));
            d_vring.put(h_vr.data(), h_vr.size() * sizeof(uint16_t));
            d_tag.put(h_tag.data(), h_tag.size() * sizeof(int64_t));

            ck(g::memset_device(d_part_ref.ptr, 0xFF, part_el * sizeof(float)));
            ck(g::memset_device(d_part_mpp.ptr, 0xFF, part_el * sizeof(float)));

            md::df2_test_attn_part_f16_ref(
                d_q.as<float>(), d_kring.ptr, d_vring.ptr, d_kblk.as<float>(), d_vblk.as<float>(),
                d_s.as<int32_t>(), tc.use_tag ? d_tag.as<int64_t>() : nullptr,
                tc.use_tag ? d_ep.as<int32_t>() : nullptr,
                tc.n_spec > 0 ? d_speck.as<float>() : nullptr,
                tc.n_spec > 0 ? d_specv.as<float>() : nullptr,
                d_part_ref.as<float>(), kRing, kWin, kHeads, kKv, kBlk, tc.is_causal, tc.n_spec, s);
            md::df2_attn_merge_raw(d_part_ref.as<float>(), d_s.as<int32_t>(), d_ao_ref.as<float>(),
                                   nullptr, nullptr, nullptr, kWin, kHeads, kKv, q_tiles, kBlk, 1, s);

            const bool ok = md::df2_test_attn_part_f16_mpp(
                d_q.as<float>(), d_kring.ptr, d_vring.ptr, d_kblk.as<float>(), d_vblk.as<float>(),
                d_s.as<int32_t>(), tc.use_tag ? d_tag.as<int64_t>() : nullptr,
                tc.use_tag ? d_ep.as<int32_t>() : nullptr,
                tc.n_spec > 0 ? d_speck.as<float>() : nullptr,
                tc.n_spec > 0 ? d_specv.as<float>() : nullptr,
                d_part_mpp.as<float>(), kRing, kWin, kHeads, kKv, kBlk, tc.is_causal, tc.n_spec, s);
            if (!ok) {
                std::printf("FAIL df2_opt_attn_mpp %s_%s: launch returned false\n", sh.tag, tc.name);
                ++bad;
                continue;
            }
            md::df2_attn_merge_raw(d_part_mpp.as<float>(), d_s.as<int32_t>(), d_ao_mpp.as<float>(),
                                   nullptr, nullptr, nullptr, kWin, kHeads, kKv, q_tiles, kBlk, 1, s);
            ck(g::stream_synchronize(s));

            auto ao_r = d_ao_ref.read<float>(q_el);
            auto ao_m = d_ao_mpp.read<float>(q_el);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "df2_opt_attn_mpp_%s_%s", sh.tag, tc.name);
            bad += compare_rel(ao_m, ao_r, 4e-3f, lbl);
            bad += compare_cos_rmse(ao_m, ao_r, 0.99999, 2e-3, lbl);

            // Verify all-stale chunk 5 writes exact m_i == -INFINITY and l_i == 0.0f across all n_tiles
            if (tc.stale_pattern && tc.s_pos >= 2048) {
                auto pm = d_part_mpp.read<float>(part_el);
                for (int tile = 0; tile < n_tiles; ++tile) {
                    for (int qi = 0; qi < 32; ++qi) {
                        const size_t base = ((size_t(5) * size_t(n_tiles) + size_t(tile)) * 32u + size_t(qi)) * 130u;
                        if (pm[base + 0] != -INFINITY || pm[base + 1] != 0.0f) {
                            std::printf("FAIL %s_%s: stale chunk 5 tile=%d qi=%d m=%g l=%g (expected -inf, 0)\n",
                                        sh.tag, tc.name, tile, qi, pm[base + 0], pm[base + 1]);
                            ++bad;
                            break;
                        }
                    }
                }
            }
        }

        // 3x Metal ICB Graph capture + replay bitwise identity
        {
            const int32_t s_icb = 2048;
            d_s.put(&s_icb, sizeof(s_icb));
            d_kring.put(h_kring_clean.data(), h_kring_clean.size() * sizeof(uint16_t));
            d_vring.put(h_vring_clean.data(), h_vring_clean.size() * sizeof(uint16_t));
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            const bool ok = md::df2_test_attn_part_f16_mpp(
                d_q.as<float>(), d_kring.ptr, d_vring.ptr, d_kblk.as<float>(), d_vblk.as<float>(),
                d_s.as<int32_t>(), nullptr, nullptr, nullptr, nullptr,
                d_part_mpp.as<float>(), kRing, kWin, kHeads, kKv, kBlk, 1, 0, s);
            md::df2_attn_merge_raw(d_part_mpp.as<float>(), d_s.as<int32_t>(), d_ao_mpp.as<float>(),
                                   nullptr, nullptr, nullptr, kWin, kHeads, kKv, q_tiles, kBlk, 1, s);
            ck(g::end_capture(s, &graph));
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));
            if (!ok) {
                std::printf("FAIL df2_opt_attn_mpp_icb_%s: capture dispatch failed\n", sh.tag);
                ++bad;
            }

            std::vector<float> first_ao;
            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_device(d_ao_mpp.ptr, 0, q_el * sizeof(float)));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                auto cur = d_ao_mpp.read<float>(q_el);
                if (rep == 0) {
                    first_ao = cur;
                } else if (std::memcmp(cur.data(), first_ao.data(), q_el * sizeof(float)) != 0) {
                    std::printf("FAIL df2_opt_attn_mpp_icb_%s: replay %d not bitwise identical to replay 0\n",
                                sh.tag, rep);
                    ++bad;
                }
            }
            ck(g::graph_exec_destroy(exec));
        }

        // Guard checks: ring_slots <= 0 and tag != nullptr without ep_dev must reject cleanly.
        if (md::df2_test_attn_part_f16_mpp(
                d_q.as<float>(), d_kring.ptr, d_vring.ptr, d_kblk.as<float>(), d_vblk.as<float>(),
                d_s.as<int32_t>(), nullptr, nullptr, nullptr, nullptr,
                d_part_mpp.as<float>(), 0, kWin, kHeads, kKv, kBlk, 1, 0, s)) {
            std::printf("FAIL df2_opt_attn_mpp_%s: ring_slots=0 must return false\n", sh.tag);
            ++bad;
        }
        if (md::df2_test_attn_part_f16_mpp(
                d_q.as<float>(), d_kring.ptr, d_vring.ptr, d_kblk.as<float>(), d_vblk.as<float>(),
                d_s.as<int32_t>(), d_tag.as<int64_t>(), nullptr, nullptr, nullptr,
                d_part_mpp.as<float>(), kRing, kWin, kHeads, kKv, kBlk, 1, 0, s)) {
            std::printf("FAIL df2_opt_attn_mpp_%s: tag!=null with ep_dev==null must return false\n", sh.tag);
            ++bad;
        }
    }

    // Synthetic DFlash2Drafter E2E checks with STRATA_METAL_DF2_ATTN_MPP=1 + KV_FP16=1
    // covering BOTH gqa=4 (q_tiles=1) and gqa=8 (q_tiles=2, real Qwen4 DFlash2 shape).
    for (int nh : {8, 16}) {
        SynthDf2Fixture fx(rng, nh, 2);
        const int TAP_N = 2 * fx.N;
        const int n_ctx = 40, n_new = 4;
        auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
        auto h_taps_step = rand_vec(size_t(n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
        Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step);
        Buffer d_embed(fx.embed), d_head(fx.head);

        auto run_e2e = [&](bool use_mpp, std::vector<float>& fn_out) -> bool {
            md::df2_kv_fp16_set_override(1);
            md::df2_attn_mpp_set_override(use_mpp ? 1 : 0);
            p::DFlash2Drafter d;
            std::string err;
            p::DFlash2Drafter::LoadOptions opt;
            opt.quant = p::DFlash2Drafter::WeightQuant::kBF16;
            opt.target_n_layer = 8;
            if (!d.load(fx.dir.string(), 0, err, opt)) return false;
            if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err)) return false;
            if (!d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) return false;
            d.reset();
            if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) return false;
            std::vector<int32_t> tok(size_t(fx.B - 1));
            std::vector<float> prob(size_t(fx.B - 1));
            if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), prob.data(), err)) return false;
            if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), prob.data(), err)) return false;
            return d.debug_final_hidden(fn_out, err);
        };
        std::vector<float> fn_ref, fn_mpp;
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "df2_opt_attn_mpp_e2e_nh%d_kv2", nh);
        if (!run_e2e(false, fn_ref) || !run_e2e(true, fn_mpp)) {
            std::printf("FAIL %s: drafter flow failed\n", lbl);
            ++bad;
        } else {
            bad += compare_cos_rmse(fn_mpp, fn_ref, 0.9999, 5e-3, lbl);
        }
    }

    std::printf("df2_opt_attn_mpp_parity (gqa=8 & gqa=4 x 7 matrix cases + NaN stale tag + 3x ICB + E2E): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

int test_df2_opt_select_fast_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    if (!std::getenv("STRATA_METAL_DF2_SELECT_FAST")) {
        const bool expect_on = md::metal_tier_defaults_now().df2_select_fast;
        if (md::df2_select_fast_enabled() != expect_on) {
            std::printf("FAIL df2_opt_select_fast: default mismatch (got=%d exp=%d)\n",
                        int(md::df2_select_fast_enabled()), int(expect_on));
            ++bad;
        }
        md::set_metal_autotune_override_for_test(0);
        if (md::df2_select_fast_enabled()) {
            std::printf("FAIL df2_opt_select_fast: autotune=0 must roll back to OFF\n");
            ++bad;
        }
        md::set_metal_autotune_override_for_test(-1);
    }
    md::df2_select_fast_set_override(1);
    if (!md::df2_select_fast_enabled()) {
        std::printf("FAIL df2_opt_select_fast: override=1 failed\n");
        ++bad;
    }
    md::df2_select_fast_set_override(0);
    if (md::df2_select_fast_enabled()) {
        std::printf("FAIL df2_opt_select_fast: override=0 failed\n");
        ++bad;
    }

    // Fail-closed kernel selection: fast kernel only when flag=1 AND extended args a.n[4..7] are all 0.
    {
        auto expect_kname = [&](bool q4, int n4, int n5, int n6, int n7, const char* want, const char* msg) {
            const char* got = md::df2_select_tree16_kernel_name(q4, n4, n5, n6, n7);
            if (!got || std::strcmp(got, want) != 0) {
                std::printf("FAIL df2_opt_select_fast (%s): got=%s want=%s\n", msg, got ? got : "<null>", want);
                ++bad;
            }
        };
        md::df2_select_fast_set_override(0);
        expect_kname(false, 0, 0, 0, 0, "df2_select_tree16_bf16", "off_bf16");
        expect_kname(true,  0, 0, 0, 0, "df2_select_tree16_q4",   "off_q4");

        md::df2_select_fast_set_override(1);
        expect_kname(false, 0, 0, 0, 0, "df2_select_tree16_fast_bf16", "on_uniform_bf16");
        expect_kname(true,  0, 0, 0, 0, "df2_select_tree16_fast_q4",   "on_uniform_q4");

        const int ext_cases[][4] = {
            {4, 0, 0, 0},
            {0, 2, 0, 0},
            {0, 0, 1, 0},
            {0, 0, 0, 750},
            {4, 2, 2, 800},
            {-1, 0, 0, 0},
        };
        for (const auto& ec : ext_cases) {
            expect_kname(false, ec[0], ec[1], ec[2], ec[3], "df2_select_tree16_bf16", "on_ext_fail_closed_bf16");
            expect_kname(true,  ec[0], ec[1], ec[2], ec[3], "df2_select_tree16_q4",   "on_ext_fail_closed_q4");
        }
        md::df2_select_fast_set_override(0);
    }

    constexpr int kV = 256;
    constexpr int kRank = 256;
    constexpr int kRows = 7;
    constexpr int kTopK = 16;

    auto h_hp = rand_vec(size_t(kRows) * size_t(kRank), rng, -0.5f, 0.5f);
    auto h_unary = rand_vec(size_t(kRows) * size_t(kTopK), rng, -3.0f, 3.0f);
    std::vector<int32_t> h_tok(size_t(kRows) * size_t(kTopK));
    std::uniform_int_distribution<int> vdist(0, kV - 1);
    for (int r = 0; r < kRows; ++r) {
        // Distinct tokens per row for realistic top-16
        for (int j = 0; j < kTopK; ++j) h_tok[size_t(r * kTopK + j)] = (r * 31 + j * 13 + vdist(rng)) % kV;
    }
    std::vector<uint16_t> h_pred_bf16(size_t(kV) * size_t(kRank));
    std::vector<uint16_t> h_succ_bf16(size_t(kV) * size_t(kRank));
    {
        std::uniform_real_distribution<float> cdist(-0.4f, 0.4f);
        for (size_t i = 0; i < h_pred_bf16.size(); ++i) {
            h_pred_bf16[i] = f32_to_bf16(cdist(rng));
            h_succ_bf16[i] = f32_to_bf16(cdist(rng));
        }
    }
    auto h_pred_q4 = pack_q4_codebook(h_pred_bf16, kV, kRank);
    auto h_succ_q4 = pack_q4_codebook(h_succ_bf16, kV, kRank);

    Buffer d_hp(h_hp), d_unary(h_unary);
    Buffer d_tok(h_tok.size() * sizeof(int32_t));
    d_tok.put(h_tok.data(), h_tok.size() * sizeof(int32_t));
    Buffer d_pred_bf16(h_pred_bf16.size() * sizeof(uint16_t));
    d_pred_bf16.put(h_pred_bf16.data(), h_pred_bf16.size() * sizeof(uint16_t));
    Buffer d_succ_bf16(h_succ_bf16.size() * sizeof(uint16_t));
    d_succ_bf16.put(h_succ_bf16.data(), h_succ_bf16.size() * sizeof(uint16_t));
    Buffer d_pred_q4(h_pred_q4.size()), d_succ_q4(h_succ_q4.size());
    d_pred_q4.put(h_pred_q4.data(), h_pred_q4.size());
    d_succ_q4.put(h_succ_q4.data(), h_succ_q4.size());

    const int32_t anchor = 42;
    Buffer d_anc(sizeof(anchor));
    d_anc.put(&anchor, sizeof(anchor));

    Buffer d_ot_ref(16u * sizeof(int32_t)), d_ot_fast(16u * sizeof(int32_t));
    Buffer d_op_ref(16u * sizeof(float)), d_op_fast(16u * sizeof(float));
    Buffer d_tr_ref(sizeof(p::PolyTreeSpec16)), d_tr_fast(sizeof(p::PolyTreeSpec16));

    auto run_pair = [&](bool q4, const void* hp_p, const void* un_p, const void* tk_p,
                        const void* pcb, const void* scb, int rows, int max_w, int target_n,
                        float softcap, float depth_decay, bool with_tree, const char* tag) {
        ck(g::memset_device(d_ot_ref.ptr, 0xAA, 16u * sizeof(int32_t)));
        ck(g::memset_device(d_ot_fast.ptr, 0x55, 16u * sizeof(int32_t)));
        ck(g::memset_device(d_tr_ref.ptr, 0xAA, sizeof(p::PolyTreeSpec16)));
        ck(g::memset_device(d_tr_fast.ptr, 0x55, sizeof(p::PolyTreeSpec16)));

        md::dispatch_df2_select_tree16_test(
            q4, static_cast<const float*>(hp_p), static_cast<const float*>(un_p),
            static_cast<const int32_t*>(tk_p), pcb, scb, d_anc.as<int32_t>(),
            d_ot_ref.as<int32_t>(), d_op_ref.as<float>(),
            with_tree ? d_tr_ref.as<p::PolyTreeSpec16>() : nullptr,
            kV, kRank, rows, max_w, target_n, 1.0f, softcap, 1.0f, depth_decay, s);
        md::dispatch_df2_select_tree16_fast_test(
            q4, static_cast<const float*>(hp_p), static_cast<const float*>(un_p),
            static_cast<const int32_t*>(tk_p), pcb, scb, d_anc.as<int32_t>(),
            d_ot_fast.as<int32_t>(), d_op_fast.as<float>(),
            with_tree ? d_tr_fast.as<p::PolyTreeSpec16>() : nullptr,
            kV, kRank, rows, max_w, target_n, 1.0f, softcap, 1.0f, depth_decay, s);
        ck(g::stream_synchronize(s));

        auto ot_r = d_ot_ref.read<int32_t>(16u);
        auto ot_f = d_ot_fast.read<int32_t>(16u);
        if (std::memcmp(ot_r.data(), ot_f.data(), 16u * sizeof(int32_t)) != 0) {
            std::printf("FAIL df2_opt_select_fast %s: out_tok mismatch\n", tag);
            ++bad;
        }
        auto op_r = d_op_ref.read<float>(16u);
        auto op_f = d_op_fast.read<float>(16u);
        float max_pdiff = 0.0f;
        for (int i = 0; i < 16; ++i) {
            if (!std::isfinite(op_f[size_t(i)])) {
                std::printf("FAIL df2_opt_select_fast %s: non-finite out_prob[%d]\n", tag, i);
                ++bad;
                break;
            }
            max_pdiff = std::max(max_pdiff, std::fabs(op_f[size_t(i)] - op_r[size_t(i)]));
        }
        if (max_pdiff > 1e-5f) {
            std::printf("FAIL df2_opt_select_fast %s: max out_prob diff=%g > 1e-5\n", tag, max_pdiff);
            ++bad;
        }
        if (with_tree) {
            auto tr_r = d_tr_ref.read<uint8_t>(sizeof(p::PolyTreeSpec16));
            auto tr_f = d_tr_fast.read<uint8_t>(sizeof(p::PolyTreeSpec16));
            if (std::memcmp(tr_r.data(), tr_f.data(), sizeof(p::PolyTreeSpec16)) != 0) {
                std::printf("FAIL df2_opt_select_fast %s: PolyTreeSpec16 struct byte mismatch\n", tag);
                ++bad;
            }
        }
    };

    for (int q4 = 0; q4 < 2; ++q4) {
        const void* pcb = q4 ? d_pred_q4.ptr : d_pred_bf16.ptr;
        const void* scb = q4 ? d_succ_q4.ptr : d_succ_bf16.ptr;
        for (int target_n : {4, 8, 12, 16}) {
            for (int max_w : {1, 2, 3, 4}) {
                char tag[64];
                std::snprintf(tag, sizeof tag, "%s_N%d_W%d", q4 ? "q4" : "bf16", target_n, max_w);
                run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, kRows, max_w, target_n,
                         0.0f, 0.96f, true, tag);
            }
        }
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, kRows, 3, 12, 30.0f, 0.96f, true,
                 q4 ? "q4_softcap30" : "bf16_softcap30");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, kRows, 3, 12, 0.0f, 0.96f, false,
                 q4 ? "q4_nulltree" : "bf16_nulltree");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, 0, 3, 12, 0.0f, 0.96f, true,
                 q4 ? "q4_rows0" : "bf16_rows0");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, 0, 3, 12, 0.0f, 0.96f, false,
                 q4 ? "q4_rows0_nulltree" : "bf16_rows0_nulltree");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, 1, 3, 12, 0.0f, 0.96f, true,
                 q4 ? "q4_rows1" : "bf16_rows1");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, 1, 3, 12, 0.0f, 0.96f, false,
                 q4 ? "q4_rows1_nulltree" : "bf16_rows1_nulltree");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, kRows, 3, 1, 0.0f, 0.96f, true,
                 q4 ? "q4_target1" : "bf16_target1");
        run_pair(q4 != 0, d_hp.ptr, d_unary.ptr, d_tok.ptr, pcb, scb, kRows, 3, 12, 0.0f, 0.0f, true,
                 q4 ? "q4_decay0" : "bf16_decay0");
    }

    // Exact tie-breaking stress (zero codebooks + equal unary -> stresses deterministic (ui, j) ascending order)
    {
        std::vector<float> zero_hp(size_t(kRows) * size_t(kRank), 0.0f);
        std::vector<float> tied_un(size_t(kRows) * size_t(kTopK), 1.25f);
        Buffer d_zhp(zero_hp), d_tun(tied_un);
        for (int target_n : {4, 8, 12, 16}) {
            char tag[64];
            std::snprintf(tag, sizeof tag, "tie_N%d", target_n);
            run_pair(false, d_zhp.ptr, d_tun.ptr, d_tok.ptr, d_pred_bf16.ptr, d_succ_bf16.ptr,
                     kRows, 3, target_n, 0.0f, 0.96f, true, tag);
        }
    }

    // Sparse invalid (-1) tokens stress (including an all-invalid row at depth 2 -> -INFINITY softmax & early stop)
    {
        auto sparse_tok = h_tok;
        for (int j = 2; j < kTopK; ++j) sparse_tok[size_t(0 * kTopK + j)] = -1;
        for (int j = 0; j < kTopK; ++j) sparse_tok[size_t(2 * kTopK + j)] = -1;
        Buffer d_stok(sparse_tok.size() * sizeof(int32_t));
        d_stok.put(sparse_tok.data(), sparse_tok.size() * sizeof(int32_t));
        run_pair(false, d_hp.ptr, d_unary.ptr, d_stok.ptr, d_pred_bf16.ptr, d_succ_bf16.ptr,
                 kRows, 3, 12, 0.0f, 0.96f, true, "sparse_bf16");
        run_pair(true, d_hp.ptr, d_unary.ptr, d_stok.ptr, d_pred_q4.ptr, d_succ_q4.ptr,
                 kRows, 3, 12, 0.0f, 0.96f, true, "sparse_q4");
        run_pair(false, d_hp.ptr, d_unary.ptr, d_stok.ptr, d_pred_bf16.ptr, d_succ_bf16.ptr,
                 kRows, 1, 8, 0.0f, 0.96f, true, "sparse_linear_bf16");
    }

    std::printf(
        "df2_opt_select_fast_parity (bf16+q4 x N={1,4,8,12,16} x W={1..4} + rows={0,1} + decay=0 + nulltree + ties + sparse): %s\n",
        bad ? "FAIL" : "OK");
    return bad;
}

int test_df2_planar_q8_k8_parity_and_e2e(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    ResetOverrides guard;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL df2_planar_q8_k8: %s\n", msg);
            ++bad;
        }
    };

    // 1) Policy gating: strict apple10-64g+ (non-Muse) & apple10-ultra-96g+ graduation
    //    (ON with AUTOTUNE=1 && !FORCE_M3; OFF on Pro Muse and all other tiers),
    //    FORCE_M3=1 fails closed, non-Apple10 fails closed.
    if (std::getenv("STRATA_METAL_DF2_PLANAR_Q8_K8") == nullptr) {
        const bool want_flag = !md::metal_force_m3_enabled() && md::metal_tier_defaults_now().df2_planar_q8_k8;
        expect(p::metal_df2_planar_q8_k8_flag_on() == want_flag, "unset flag_on must match tier default");
        const bool want_en = want_flag && md::hw_topo().is_apple10 &&
                             md::mm_backend() == md::MmBackend::Metal4Mpp &&
                             p::metal_dense_a10_enabled();
        expect(p::metal_df2_planar_q8_k8_enabled() == want_en, "unset enabled() must match tier default");

        md::MetalHwTopo ultra{};
        ultra.gpu_cores = 64; ultra.gpu_gen = 17; ultra.is_apple10 = true; ultra.host_ram_bytes = uint64_t(256) << 30;
        md::MetalHwTopo pro{};
        pro.gpu_cores = 20; pro.gpu_gen = 17; pro.is_apple10 = true; pro.host_ram_bytes = uint64_t(64) << 30;
        md::MetalHwTopo max_base{};
        max_base.gpu_cores = 40; max_base.gpu_gen = 17; max_base.is_apple10 = true; max_base.host_ram_bytes = uint64_t(128) << 30;
        md::MetalHwTopo a9{};
        a9.gpu_cores = 10; a9.gpu_gen = 16; a9.is_apple10 = false; a9.host_ram_bytes = uint64_t(16) << 30;

        md::set_hw_topo_override_for_test(&ultra);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_muse_glimmer_override_for_test(0);
        expect(p::metal_df2_planar_q8_k8_flag_on(), "Ultra + AUTOTUNE=1 must enable flag_on");
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "FORCE_M3=1 must disable flag_on on Ultra");
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "AUTOTUNE=0 must disable flag_on on Ultra");
        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&pro);
        expect(p::metal_df2_planar_q8_k8_flag_on(), "Pro non-Muse + AUTOTUNE=1 must enable flag_on");
        md::set_metal_muse_glimmer_override_for_test(1);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "Pro Muse must keep flag_on OFF when unset");
        md::set_metal_muse_glimmer_override_for_test(0);
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "FORCE_M3=1 must disable flag_on on Pro");
        md::set_metal_force_m3_override_for_test(0);
        md::set_hw_topo_override_for_test(&max_base);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "apple10-base-64g+ must keep flag_on OFF when unset");
        md::set_hw_topo_override_for_test(&a9);
        expect(!p::metal_df2_planar_q8_k8_flag_on(), "Apple9 must keep flag_on OFF when unset");
        md::set_metal_muse_glimmer_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
    p::metal_df2_planar_q8_k8_set_override(0);
    expect(!p::metal_df2_planar_q8_k8_flag_on(), "override=0 must disable flag_on");
    expect(!p::metal_df2_planar_q8_k8_enabled(), "override=0 must disable enabled");

    // 2) CPU pack bit-exactness vs manual BF16->GGML Q8_0 + repack_q8_0_to_k8_cpu (runs on all Macs!)
    {
        const struct { int rows; int cols; } pack_shapes[] = {
            {1, 256}, {16, 512}, {37, 1024}, {64, 2048},
        };
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        for (const auto& ps : pack_shapes) {
            std::vector<uint16_t> bf16(size_t(ps.rows) * size_t(ps.cols));
            for (auto& h : bf16) h = f32_to_bf16(dist(rng));
            // Inject exact zero block & edge values
            for (int i = 0; i < 32; ++i) bf16[size_t(i)] = 0u;
            bf16[32] = f32_to_bf16(127.0f);
            bf16[33] = f32_to_bf16(-127.0f);

            const size_t nblk_row = size_t(ps.cols / 32);
            const size_t mat_bytes = size_t(ps.rows) * nblk_row * 34u;
            std::vector<uint8_t> got_k8(mat_bytes, 0xCC);
            md::df2_bf16_to_tile_q8_k8_cpu(bf16.data(), got_k8.data(), ps.rows, ps.cols);

            std::vector<uint8_t> ggml_q8(mat_bytes, 0);
            for (int r = 0; r < ps.rows; ++r) {
                for (size_t b = 0; b < nblk_row; ++b) {
                    const uint16_t* sp = bf16.data() + size_t(r) * size_t(ps.cols) + b * 32u;
                    float v[32], amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        uint32_t u = uint32_t(sp[i]) << 16u;
                        std::memcpy(&v[i], &u, 4);
                        amax = std::max(amax, std::fabs(v[i]));
                    }
                    const float d = amax / 127.0f;
                    const uint16_t df16 = ggml_fp32_to_fp16(d);
                    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    uint8_t* blk = ggml_q8.data() + (size_t(r) * nblk_row + b) * 34u;
                    std::memcpy(blk, &df16, 2);
                    for (int i = 0; i < 32; ++i) {
                        blk[2 + i] = uint8_t(int8_t(std::clamp(int(std::rint(v[i] * inv)), -127, 127)));
                    }
                }
            }
            std::vector<uint8_t> ref_k8(mat_bytes, 0x33);
            p::repack_q8_0_to_k8_cpu(ggml_q8.data(), ref_k8.data(), ps.cols, ps.rows);
            if (got_k8 != ref_k8) {
                std::printf("FAIL df2_planar_q8_k8 cpu_pack (%dx%d): byte mismatch vs repack_q8_0_to_k8_cpu\n",
                            ps.rows, ps.cols);
                ++bad;
            }
        }
    }

    const bool mpp_a10 = is_a10 && !md::metal_force_m3_enabled() &&
                         md::mm_backend() == md::MmBackend::Metal4Mpp;
    if (!mpp_a10) {
        p::metal_dense_a10_set_override(1);
        p::metal_df2_planar_q8_k8_set_override(1);
        expect(!p::metal_df2_planar_q8_k8_enabled(), "non-Apple10/FORCE_M3 must stay OFF even with override=1");
        std::printf("df2_planar_q8_k8_parity: CPU pack + non-Apple10/FORCE_M3 gate %s\n", bad ? "FAIL" : "OK");
        return bad;
    }

    p::metal_dense_a10_set_override(1);
    p::metal_df2_planar_q8_k8_set_override(1);
    expect(p::metal_df2_planar_q8_k8_flag_on(), "override=1 must enable flag_on");
    expect(p::metal_df2_planar_q8_k8_enabled(), "override=1 + dense_a10=1 must enable on Apple10");

    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_df2_planar_q8_k8_enabled(), "FORCE_M3=1 must disable df2_planar_q8_k8");
    md::set_metal_force_m3_override_for_test(-1);

    p::metal_dense_a10_set_override(0);
    expect(!p::metal_df2_planar_q8_k8_enabled(), "dense_a10=0 must disable df2_planar_q8_k8");
    p::metal_dense_a10_set_override(1);
    p::warm_dense_a10_pipelines();

    // 3) Direct TileQ8_0_K8 GEMM parity: 1-mat, 2-mat, 3-mat across ncols={1,2,4,7,8,12,16,48,96}
    //    (both xh_in != nullptr and xh_in == nullptr FP32 fallback, plus allow_sk=true/false + 3x ICB replay)
    {
        struct MatGroup { const char* tag; int n_in; std::vector<int> n_outs; };
        const MatGroup groups[] = {
            {"1m_2048x256_sel",      2048, {256}},
            {"1m_2048x2048_o",       2048, {2048}},
            {"1m_6144x512_dn",       6144, {512}},
            {"2m_2048x256_256_kv",   2048, {256, 256}},
            {"2m_2048x2048_2048_gu", 2048, {2048, 2048}},
            {"3m_2048x1024_256_256", 2048, {1024, 256, 256}},
            {"1m_512x128_tiny",       512, {128}},
        };
        const int ncols_list[] = {1, 2, 4, 7, 8, 12, 16, 48, 96};
        std::uniform_real_distribution<float> wdist(-0.4f, 0.4f);

        for (const auto& grp : groups) {
            const int n_mats = int(grp.n_outs.size());
            const int n_in = grp.n_in;
            const size_t nblk_row = size_t(n_in / 32);
            std::vector<std::unique_ptr<Buffer>> d_w;
            std::vector<std::vector<float>> w_deq(static_cast<size_t>(n_mats));
            const void* ws[3]{};
            int n_outs[3]{};
            std::vector<size_t> w_bytes(static_cast<size_t>(n_mats));

            for (int j = 0; j < n_mats; ++j) {
                n_outs[j] = grp.n_outs[size_t(j)];
                std::vector<uint16_t> bf16(size_t(n_outs[j]) * size_t(n_in));
                for (auto& h : bf16) h = f32_to_bf16(wdist(rng));
                w_bytes[size_t(j)] = size_t(n_outs[j]) * nblk_row * 34u;
                std::vector<uint8_t> k8(w_bytes[size_t(j)]);
                md::df2_bf16_to_tile_q8_k8_cpu(bf16.data(), k8.data(), n_outs[j], n_in);

                // Dequantize exact quantized Q8_0 weights for FP32 CPU reference
                w_deq[size_t(j)].resize(size_t(n_outs[j]) * size_t(n_in));
                for (int r = 0; r < n_outs[j]; ++r) {
                    for (size_t b = 0; b < nblk_row; ++b) {
                        const uint16_t* sp = bf16.data() + size_t(r) * size_t(n_in) + b * 32u;
                        float v[32], amax = 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            uint32_t u = uint32_t(sp[i]) << 16u;
                            std::memcpy(&v[i], &u, 4);
                            amax = std::max(amax, std::fabs(v[i]));
                        }
                        const float d = amax / 127.0f;
                        const float d_h = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
                        const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
                        for (int i = 0; i < 32; ++i) {
                            const int q = std::clamp(int(std::rint(v[i] * inv)), -127, 127);
                            w_deq[size_t(j)][size_t(r) * size_t(n_in) + b * 32u + size_t(i)] = float(q) * d_h;
                        }
                    }
                }

                d_w.push_back(std::make_unique<Buffer>(w_bytes[size_t(j)]));
                d_w.back()->put(k8.data(), w_bytes[size_t(j)]);
                p::metal_planar_pack_register(d_w.back()->ptr, w_bytes[size_t(j)],
                                              p::PlanarPackFormat::Q8_0_K8, n_in, n_outs[j]);
                ws[j] = d_w.back()->ptr;
            }

            struct UnregGuard {
                std::vector<std::unique_ptr<Buffer>>& bufs;
                const std::vector<size_t>& bytes;
                ~UnregGuard() {
                    for (size_t i = 0; i < bufs.size(); ++i) {
                        p::metal_planar_pack_unregister_range(bufs[i]->ptr, bytes[i]);
                    }
                }
            } unreg{d_w, w_bytes};

            for (int ncols : ncols_list) {
                auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
                Buffer d_x(h_x);
                Buffer d_xh(size_t(ncols) * size_t(n_in) * sizeof(uint16_t));
                md::df2_f32_to_half_raw(d_x.as<float>(), d_xh.ptr, int64_t(ncols) * int64_t(n_in), s);

                // FP32 CPU reference
                std::vector<std::vector<float>> y_ref(static_cast<size_t>(n_mats));
                for (int j = 0; j < n_mats; ++j) {
                    y_ref[size_t(j)].resize(size_t(ncols) * size_t(n_outs[j]));
                    for (int c = 0; c < ncols; ++c) {
                        const float* xr = h_x.data() + size_t(c) * size_t(n_in);
                        for (int r = 0; r < n_outs[j]; ++r) {
                            const float* wr = w_deq[size_t(j)].data() + size_t(r) * size_t(n_in);
                            double acc = 0.0;
                            for (int k_i = 0; k_i < n_in; ++k_i) acc += double(wr[k_i]) * double(xr[k_i]);
                            y_ref[size_t(j)][size_t(c) * size_t(n_outs[j]) + size_t(r)] = float(acc);
                        }
                    }
                }

                std::vector<std::unique_ptr<Buffer>> d_y;
                float* ys[3]{};
                for (int j = 0; j < n_mats; ++j) {
                    d_y.push_back(std::make_unique<Buffer>(size_t(ncols) * size_t(n_outs[j]) * sizeof(float)));
                    ys[j] = d_y.back()->as<float>();
                }

                // Mode 0: xh_in != null, allow_sk = true; Mode 1: xh_in != null, allow_sk = false;
                // Mode 2: xh_in == null (FP32 fallback) on representative ncols {2, 8, 48}
                const int n_modes = (ncols == 2 || ncols == 8 || ncols == 48) ? 3 : 2;
                for (int mode = 0; mode < n_modes; ++mode) {
                    const bool allow_sk = (mode != 1);
                    const void* xh_arg = (mode == 2) ? nullptr : d_xh.ptr;
                    const float* f32_arg = (mode == 2) ? d_x.as<float>() : nullptr;
                    for (int j = 0; j < n_mats; ++j) {
                        ck(g::memset_async(ys[j], 0xFF, size_t(ncols) * size_t(n_outs[j]) * sizeof(float), s));
                    }
                    const bool ok = md::df2_test_planar_q8_k8_gemm(
                        ws, xh_arg, f32_arg, ys, n_outs, n_mats, n_in, ncols, allow_sk, s);
                    if (!ok) {
                        std::printf("FAIL df2_planar_q8_k8 %s ncols=%d mode=%d: dispatch returned false\n",
                                    grp.tag, ncols, mode);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    std::vector<std::vector<float>> eager(static_cast<size_t>(n_mats));
                    for (int j = 0; j < n_mats; ++j) {
                        eager[size_t(j)] = d_y[size_t(j)]->read<float>(size_t(ncols) * size_t(n_outs[j]));
                        char lbl[128];
                        std::snprintf(lbl, sizeof lbl, "df2_k8_%s_M%d_m%d_j%d", grp.tag, ncols, mode, j);
                        bad += compare_rel(eager[size_t(j)], y_ref[size_t(j)], 4e-3f, lbl);
                    }

                    // 3x bitwise-identical Metal ICB capture & replay on mode 0 for ncols in {8, 48}
                    if (mode == 0 && (ncols == 8 || ncols == 48)) {
                        g::Graph gr = nullptr;
                        g::GraphExec ex = nullptr;
                        ck(g::begin_capture(s));
                        const bool cap_ok = md::df2_test_planar_q8_k8_gemm(
                            ws, d_xh.ptr, nullptr, ys, n_outs, n_mats, n_in, ncols, true, s);
                        ck(g::end_capture(s, &gr));
                        if (!cap_ok) {
                            if (gr) g::graph_destroy(gr);
                            std::printf("FAIL df2_planar_q8_k8 ICB capture %s ncols=%d\n", grp.tag, ncols);
                            ++bad;
                            continue;
                        }
                        ck(g::graph_instantiate(&ex, gr));
                        ck(g::graph_destroy(gr));
                        for (int rep = 0; rep < 3; ++rep) {
                            for (int j = 0; j < n_mats; ++j) {
                                ck(g::memset_async(ys[j], 0xFF, size_t(ncols) * size_t(n_outs[j]) * sizeof(float), s));
                            }
                            ck(g::graph_launch(ex, s));
                            ck(g::stream_synchronize(s));
                            for (int j = 0; j < n_mats; ++j) {
                                auto got = d_y[size_t(j)]->read<float>(size_t(ncols) * size_t(n_outs[j]));
                                if (std::memcmp(got.data(), eager[size_t(j)].data(),
                                                got.size() * sizeof(float)) != 0) {
                                    std::printf("FAIL df2_planar_q8_k8 ICB replay %s M=%d j=%d rep=%d\n",
                                                grp.tag, ncols, j, rep);
                                    ++bad;
                                }
                            }
                        }
                        ck(g::graph_exec_destroy(ex));
                    }
                }
            }
        }
        expect(md::dense_a10_tile_arrive_all_zero(), "DenseA10Scratch::tile_arrive must remain all-zero after sk=2");
    }

    // 4) Full synthetic DFlash2Drafter E2E: baseline Q8_0 vs STRATA_METAL_DF2_PLANAR_Q8_K8=1
    //    (covers n_ctx=48 > 32 prefill chunking, n_ctx=2 small-M SIMT, 2x ICB draft, draft_chain,
    //     4-slot draft_slots M=32, context_slot_async, +0 B weight VRAM, and clean registry unregister!)
    {
        SynthDf2Fixture fx(rng);
        const int TAP_N = 2 * fx.N;
        const int n_ctx = 48;  // > 32 to exercise prefill chunking!
        const int n_new = 2;   // in [1, 3] to exercise small-M SIMT!
        auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
        auto h_taps_step = rand_vec(size_t(n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
        auto h_taps_async = rand_vec(size_t(40) * size_t(TAP_N), rng, -0.5f, 0.5f);
        Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step), d_taps_async(h_taps_async);
        Buffer d_embed(fx.embed), d_head(fx.head);

        struct E2eOut {
            uint64_t vram = 0;
            std::vector<float> fn_fp16_exact;
            std::vector<float> prob_fp16_exact;
            std::vector<float> fn_solo;
            std::vector<float> prob_solo, prob_chain;
            std::vector<float> prob_ms[4];
            std::vector<float> prob_batch;
        };
        auto h_taps_step4 = rand_vec(size_t(4) * size_t(TAP_N), rng, -0.5f, 0.5f);
        Buffer d_taps_step4(h_taps_step4);
        auto run_e2e = [&](bool planar_on, p::DFlash2Drafter::WeightQuant wq, E2eOut& out, const char* tag) -> bool {
            md::df2_a10_set_override(1);
            md::df2_q8_v2_set_override(1);
            md::df2_conv_vec_set_override(1);
            md::df2_kv_fp16_set_override(1);
            p::metal_df2_planar_q8_k8_set_override(planar_on ? 1 : 0);

            p::DFlash2Drafter d;
            std::string err;
            p::DFlash2Drafter::LoadOptions opt;
            opt.quant = wq;
            opt.target_n_layer = 8;
            if (!d.load(fx.dir.string(), 0, err, opt)) {
                std::printf("FAIL %s load: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
                !d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
                std::printf("FAIL %s bind: %s\n", tag, err.c_str());
                return false;
            }
            // Sub-test A: n_ctx=16, n_new=4 (both DF2_A10 and planar_q8_k8 use FP16 activations -> tight parity!)
            d.reset();
            out.vram = d.vram_bytes();
            if (!d.context(d_taps_ctx.as<float>(), 16, 0, err)) {
                std::printf("FAIL %s context(16): %s\n", tag, err.c_str());
                return false;
            }
            std::vector<int32_t> tok4(size_t(fx.B - 1));
            out.prob_fp16_exact.resize(size_t(fx.B - 1));
            if (!d.draft(d_taps_step4.as<float>(), 4, 16, 5, tok4.data(), out.prob_fp16_exact.data(), err) ||
                !d.draft(d_taps_step4.as<float>(), 4, 16, 5, tok4.data(), out.prob_fp16_exact.data(), err)) {
                std::printf("FAIL %s draft(n_new=4): %s\n", tag, err.c_str());
                return false;
            }
            if (!d.debug_final_hidden(out.fn_fp16_exact, err)) {
                std::printf("FAIL %s debug_final_hidden(16): %s\n", tag, err.c_str());
                return false;
            }

            // Sub-test B: n_ctx=48 (>32 prefill chunking) + n_new=2 (1..3 SIMT) + chain + async + batch + M=32 slots
            d.reset();
            if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
                std::printf("FAIL %s context(48): %s\n", tag, err.c_str());
                return false;
            }
            std::vector<int32_t> tok(size_t(fx.B - 1));
            out.prob_solo.resize(size_t(fx.B - 1));
            if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), out.prob_solo.data(), err) ||
                !d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), out.prob_solo.data(), err)) {
                std::printf("FAIL %s draft(n_new=2): %s\n", tag, err.c_str());
                return false;
            }
            if (!d.debug_final_hidden(out.fn_solo, err)) {
                std::printf("FAIL %s debug_final_hidden: %s\n", tag, err.c_str());
                return false;
            }
            std::vector<int32_t> tok_c(size_t(fx.B - 1));
            out.prob_chain.resize(size_t(fx.B - 1));
            if (!d.draft_chain(n_ctx + n_new + fx.B - 1, tok.back(), tok_c.data(), out.prob_chain.data(), err)) {
                std::printf("FAIL %s draft_chain: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.context_slot_async(1, d_taps_async.as<float>(), 40, 0, err) || !d.context_wait(err)) {
                std::printf("FAIL %s context_slot_async: %s\n", tag, err.c_str());
                return false;
            }
            p::DFlash2Drafter::BatchSlotReq breqs[2]{};
            breqs[0] = {0, 0, 0, n_ctx + n_new, 5};
            breqs[1] = {1, 0, 0, 40, 7};
            std::vector<int32_t> btok(size_t(2 * (fx.B - 1)));
            out.prob_batch.resize(size_t(2 * (fx.B - 1)));
            if (!d.draft_batch(nullptr, breqs, 2, btok.data(), out.prob_batch.data(), fx.B - 1, err) ||
                !d.draft_batch(nullptr, breqs, 2, btok.data(), out.prob_batch.data(), fx.B - 1, err)) {
                std::printf("FAIL %s draft_batch: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.init_slot_rings(4, err) || !d.copy_slot_ring(0, 1, err) ||
                !d.copy_slot_ring(0, 2, err) || !d.copy_slot_ring(0, 3, err)) {
                std::printf("FAIL %s init_slot_rings: %s\n", tag, err.c_str());
                return false;
            }
            p::DFlash2Drafter::SlotDraftItem items[4]{};
            std::vector<int32_t> mtok[4];
            for (int si = 0; si < 4; ++si) {
                mtok[si].resize(size_t(fx.B - 1));
                out.prob_ms[si].resize(size_t(fx.B - 1));
                items[si] = {si, (si == 0) ? d_taps_step.as<float>() : nullptr, (si == 0) ? 2 : 0,
                             n_ctx + n_new, 5 + si, mtok[si].data(), out.prob_ms[si].data()};
            }
            if (!d.draft_slots(items, 4, fx.B - 1, err) || !d.draft_slots(items, 4, fx.B - 1, err)) {
                std::printf("FAIL %s draft_slots(M=32): %s\n", tag, err.c_str());
                return false;
            }
            return true;
        };

        E2eOut ref_out{}, k8_out{}, bf16_out{};
        if (!run_e2e(false, p::DFlash2Drafter::WeightQuant::kQ8_0, ref_out, "e2e_base_q8") ||
            !run_e2e(false, p::DFlash2Drafter::WeightQuant::kBF16, bf16_out, "e2e_bf16_ref") ||
            !run_e2e(true,  p::DFlash2Drafter::WeightQuant::kQ8_0, k8_out, "e2e_planar_q8_k8")) {
            ++bad;
        } else {
            expect(k8_out.vram == ref_out.vram, "planar_q8_k8 must use +0 B extra weight VRAM vs base Q8_0");
            // Tight FP16-vs-FP16 parity when both paths use FP16 activations (n_ctx=16, n_new=4)
            bad += compare_cos_rmse(k8_out.fn_fp16_exact, ref_out.fn_fp16_exact, 0.99999, 2e-3,
                                    "e2e_planar_k8_fp16_exact_fn");
            bad += compare_rel(k8_out.prob_fp16_exact, ref_out.prob_fp16_exact, 3e-3f,
                               "e2e_planar_k8_fp16_exact_prob");
            // n_ctx=48 + n_new=2 uses higher-precision FP16 activations vs base_q8's INT8 activations:
            // verify both tight fidelity vs unquantized BF16 reference and parity vs base_q8.
            bad += compare_cos_rmse(k8_out.fn_solo, bf16_out.fn_solo, 0.9995, 2.5e-2, "e2e_planar_k8_vs_bf16_fn_solo");
            bad += compare_cos_rmse(k8_out.fn_solo, ref_out.fn_solo, 0.9995, 1.5e-2, "e2e_planar_k8_fn_solo");
            bad += compare_rel(k8_out.prob_solo, ref_out.prob_solo, 4e-2f, "e2e_planar_k8_prob_solo");
            bad += compare_rel(k8_out.prob_chain, ref_out.prob_chain, 4e-2f, "e2e_planar_k8_prob_chain");
            bad += compare_rel(k8_out.prob_batch, ref_out.prob_batch, 4e-2f, "e2e_planar_k8_prob_batch");
            for (int si = 0; si < 4; ++si) {
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "e2e_planar_k8_prob_ms_s%d", si);
                bad += compare_rel(k8_out.prob_ms[si], ref_out.prob_ms[si], 4e-2f, lbl);
            }
        }
        // Sub-test C: P0 regression — fresh drafter calling context_slot_async(1) + context_wait() + draft_slot(1)
        // AND fresh drafter calling draft_slot(1) directly as its very first call (never calling draft(slot=0)!).
        auto run_slot1_only = [&](bool planar_on, bool with_async_ctx, std::vector<float>& prob_out,
                                  std::vector<float>& fn_out, const char* tag) -> bool {
            md::df2_a10_set_override(1);
            md::df2_q8_v2_set_override(1);
            md::df2_conv_vec_set_override(1);
            md::df2_kv_fp16_set_override(1);
            p::metal_df2_planar_q8_k8_set_override(planar_on ? 1 : 0);

            p::DFlash2Drafter d;
            std::string err;
            p::DFlash2Drafter::LoadOptions opt;
            opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
            opt.target_n_layer = 8;
            if (!d.load(fx.dir.string(), 0, err, opt)) {
                std::printf("FAIL %s load: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err) ||
                !d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) {
                std::printf("FAIL %s bind: %s\n", tag, err.c_str());
                return false;
            }
            int64_t pos0 = 0;
            if (with_async_ctx) {
                if (!d.context_slot_async(1, d_taps_async.as<float>(), 40, 0, err) || !d.context_wait(err)) {
                    std::printf("FAIL %s context_slot_async(1): %s\n", tag, err.c_str());
                    return false;
                }
                pos0 = 40;
            }
            std::vector<int32_t> tok(size_t(fx.B - 1));
            prob_out.resize(size_t(fx.B - 1));
            if (!d.draft_slot(1, d_taps_step4.as<float>(), 4, pos0, 5, tok.data(), prob_out.data(), err)) {
                std::printf("FAIL %s draft_slot(1): %s\n", tag, err.c_str());
                return false;
            }
            if (!d.debug_final_hidden(fn_out, err)) {
                std::printf("FAIL %s debug_final_hidden: %s\n", tag, err.c_str());
                return false;
            }
            return true;
        };

        std::vector<float> s1_async_prob_ref, s1_async_fn_ref, s1_async_prob_k8, s1_async_fn_k8;
        if (!run_slot1_only(false, true, s1_async_prob_ref, s1_async_fn_ref, "slot1_async_base") ||
            !run_slot1_only(true,  true, s1_async_prob_k8,  s1_async_fn_k8,  "slot1_async_k8")) {
            ++bad;
        } else {
            // context_slot_async(40) uses FP16 activations on planar_q8_k8 vs INT8 on base Q8_0.
            bad += compare_cos_rmse(s1_async_fn_k8, s1_async_fn_ref, 0.9995, 1.5e-2, "slot1_async_fn");
            bad += compare_rel(s1_async_prob_k8, s1_async_prob_ref, 4e-2f, "slot1_async_prob");
        }

        std::vector<float> s1_direct_prob_ref, s1_direct_fn_ref, s1_direct_prob_k8, s1_direct_fn_k8;
        if (!run_slot1_only(false, false, s1_direct_prob_ref, s1_direct_fn_ref, "slot1_direct_base") ||
            !run_slot1_only(true,  false, s1_direct_prob_k8,  s1_direct_fn_k8,  "slot1_direct_k8")) {
            ++bad;
        } else {
            // Both paths use FP16 activations at n_new=4 -> tight parity.
            bad += compare_cos_rmse(s1_direct_fn_k8, s1_direct_fn_ref, 0.99999, 2e-3, "slot1_direct_fn");
            bad += compare_rel(s1_direct_prob_k8, s1_direct_prob_ref, 3e-3f, "slot1_direct_prob");
        }

        // Verify clean unregister: after drafter destructor ran, registry has no lingering entries from this test.
        expect(!p::metal_planar_pack_registry_active(),
               "metal_planar_pack_registry must be empty after DFlash2Drafter destruction");
    }

    std::printf("df2_planar_q8_k8_parity (CPU pack + 1/2/3-mat M=1..96 + ICB + E2E + slot1 + unregister): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

float cpu_ref_q4_dot(const uint8_t* wq_row, const uint16_t* wd_row,
                     const int8_t* xq_col, const float* xd_col, int n_in) {
    const int nb = n_in >> 5;
    double acc = 0.0;
    for (int blk = 0; blk < nb; ++blk) {
        const float dw = ggml_fp16_to_fp32(wd_row[blk]);
        const float dx = xd_col[blk];
        const uint8_t* qb = wq_row + size_t(blk) * 16u;
        const int8_t* xb = xq_col + size_t(blk) * 32u;
        int32_t sum = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qb[j];
            const int w0 = int(byte & 0x0Fu) - 8;
            const int w1 = int(byte >> 4u) - 8;
            sum += w0 * int(xb[j]) + w1 * int(xb[j + 16]);
        }
        acc += double(dw * dx) * double(sum);
    }
    return float(acc);
}

int compare_rel_and_cos(const std::vector<float>& got, const std::vector<float>& ref,
                        float rel_tol, double min_cos, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f, max_ref = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        const float a = got[i], b = ref[i];
        max_abs = std::max(max_abs, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(b));
        dot += double(a) * double(b);
        na += double(a) * double(a);
        nb += double(b) * double(b);
    }
    const float rel = max_abs / (1e-5f + max_ref);
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    if (nonfin > 0 || rel > rel_tol || cos < min_cos) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g(tol=%g) cos=%.8f(min=%.8f)\n",
                    label, nonfin, max_abs, rel, rel_tol, cos, min_cos);
        return 1;
    }
    return 0;
}

void launch_2x_q4_mma32(const void* const* wq_p, const void* const* wd_p,
                        const void* xq_ptr, const float* xd_ptr,
                        float* const* ys_p, const int* n_outs, int n_mats,
                        int n_in, int ncols, g::Stream s) {
    const int nb = n_in >> 5;
    const int c0 = std::min(8, ncols);
    md::df2_baseline_gemm_q4(wq_p, wd_p, xq_ptr, xd_ptr, ys_p, n_outs, n_mats, n_in, c0, "df2_gemm_q4_mma32", s);
    if (ncols > 8) {
        float* ys_hi[3]{};
        for (int j = 0; j < n_mats; ++j) ys_hi[j] = ys_p[j] + size_t(8) * size_t(n_outs[j]);
        const void* xq_hi = static_cast<const uint8_t*>(xq_ptr) + size_t(8) * size_t(n_in);
        const float* xd_hi = xd_ptr + size_t(8) * size_t(nb);
        md::df2_baseline_gemm_q4(wq_p, wd_p, xq_hi, xd_hi, ys_hi, n_outs, n_mats, n_in, ncols - 8,
                                 "df2_gemm_q4_mma32", s);
    }
}

int test_df2_gemm_q4_mma32_r16_and_policy(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ResetOverrides guard;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL df2_q4_r16: %s\n", msg);
            ++bad;
        }
    };

    // 1) Pure policy & zero-extrapolation checks
    {
        constexpr uint64_t GiB = uint64_t(1) << 30;
        auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * GiB;
            return t;
        };
        const auto m3_24g  = make_topo(false, false, 15, 10, 24);
        const auto m3_8c24 = make_topo(false, false, 15,  8, 24);
        const auto m4_16g  = make_topo(false, false, 16, 10, 16);
        const auto m5_64g  = make_topo(true,  false, 17, 20, 64);
        const auto a11_64g = make_topo(true,  true,  18, 20, 64);

        for (const auto& t : {m3_8c24, m3_24g}) {
            for (int c : {9, 12, 15, 16}) {
                expect(md::df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, c, 6656, true),
                       "apple9-m3-24g default must enable r16 for ncols 9..16");
            }
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, false, true, true, 16, 6656, true),
                   "AUTOTUNE=0 must roll back r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t,  0, true,  true, true, 16, 6656, true),
                   "DF2_MMA=0 must roll back r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  true, false, 16, 6656, true),
                   "DF2_Q4_FAST=0 must disable r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  false, true, 16, 6656, true),
                   "optimize=false must disable r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  true, true, 8, 6656, true),
                   "ncols=8 must not dispatch r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  true, true, 17, 6656, true),
                   "ncols=17 must not dispatch r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  true, true, 16, 128, true),
                   "n_in=128 must not dispatch r16");
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true,  true, true, 16, 6656, false),
                   "all_mult8=false must not dispatch r16");
        }
        for (const auto& t : {m4_16g, m5_64g, a11_64g}) {
            expect(!md::df2_gemm_q4_r16_enabled_for(t, -1, true, true, true, 16, 6656, true),
                   "non-whitelisted SKU default must keep r16 OFF");
            expect(md::df2_gemm_q4_r16_enabled_for(t, 1, true, true, true, 16, 6656, true),
                   "DF2_MMA=1 must allow opt-in r16 testing on any Apple GPU");
        }
    }

    // 2) Live GPU numerical parity vs CPU FP32 ref and df2_gemm_q4_ctx_mma + OOB canary + ICB replay
    constexpr int kGuardFloats = 64;
    constexpr float kGuardVal = -98765.25f;
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);

    struct Q4Shape {
        std::vector<int> n_outs;
        int n_in;
        bool full_cpu_ref;
        const char* tag;
    };
    const Q4Shape shapes[] = {
        {{24},               256,  true,  "partial_24_k256"},
        {{40},               256,  true,  "partial_40_k256"},
        {{24, 40},           256,  true,  "cross_nt_24_40_k256"},
        {{24, 16, 40},       256,  true,  "cross_nt3_80_k256"},
        {{256},              256,  true,  "sel_256_k256"},
        {{256, 128, 120},    256,  true,  "asym3_504_k256"},
        {{256, 264},         256,  true,  "asym2_520_k256"},
        {{4096, 256, 256},   256,  true,  "qkv3_4608_k256"},
        {{6656},             256,  true,  "down_6656_k256"},
        {{19968, 19968},     256,  true,  "gu2_39936_k256"},
        {{256, 264},         512,  true,  "asym2_520_k512"},
        {{4096, 256, 256},   512,  true,  "qkv3_4608_k512"},
        {{256},             6656,  false, "muse_sel_256_k6656"},
        {{4096, 256, 256},  6656,  false, "muse_qkv_4608_k6656"},
        {{6656},            6656,  false, "muse_o_6656_k6656"},
        {{19968, 19968},    6656,  false, "muse_gu_39936_k6656"},
    };

    for (const auto& sh : shapes) {
        const int n_mats = int(sh.n_outs.size());
        const int n_in = sh.n_in;
        const int nb = n_in >> 5;
        int n_outs[3]{};
        std::vector<std::vector<uint8_t>> h_wq(static_cast<size_t>(n_mats));
        std::vector<std::vector<uint16_t>> h_wd(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd;
        const void* wq_p[3]{};
        const void* wd_p[3]{};
        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = sh.n_outs[size_t(j)];
            h_wq[size_t(j)].resize(size_t(n_outs[j]) * size_t(n_in >> 1));
            h_wd[size_t(j)].resize(size_t(n_outs[j]) * size_t(nb));
            for (auto& b : h_wq[size_t(j)]) b = uint8_t(bdist(rng));
            // Inject extreme nibbles (0 -> -8, 15 -> +7) on row 0
            if (!h_wq[size_t(j)].empty()) {
                h_wq[size_t(j)][0] = 0x00u;
                if (h_wq[size_t(j)].size() > 1) h_wq[size_t(j)][1] = 0xFFu;
                if (h_wq[size_t(j)].size() > 2) h_wq[size_t(j)][2] = 0x0Fu;
                if (h_wq[size_t(j)].size() > 3) h_wq[size_t(j)][3] = 0xF0u;
            }
            for (auto& d : h_wd[size_t(j)]) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(h_wq[size_t(j)].size()));
            d_wq.back()->put(h_wq[size_t(j)].data(), h_wq[size_t(j)].size());
            d_wd.push_back(std::make_unique<Buffer>(h_wd[size_t(j)].size() * 2u));
            d_wd.back()->put(h_wd[size_t(j)].data(), h_wd[size_t(j)].size() * 2u);
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
        }

        const std::vector<int> ncols_list = sh.full_cpu_ref ? std::vector<int>{9, 12, 15, 16}
                                                            : std::vector<int>{9, 15, 16};
        for (int ncols : ncols_list) {
            auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
            Buffer d_x(h_x);
            Buffer d_xq(size_t(ncols) * size_t(n_in));
            Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
            md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

            std::vector<std::unique_ptr<Buffer>> d_yctx, d_yr16, d_y2x;
            float* yctx_p[3]{};
            float* yr16_p[3]{};
            float* y2x_p[3]{};
            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                std::vector<float> init(n_el + size_t(kGuardFloats), NAN);
                for (int gi = 0; gi < kGuardFloats; ++gi) init[n_el + size_t(gi)] = kGuardVal;
                d_yctx.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
                d_yr16.push_back(std::make_unique<Buffer>(init.size() * sizeof(float)));
                d_yr16.back()->put(init.data(), init.size() * sizeof(float));
                d_y2x.push_back(std::make_unique<Buffer>(n_el * sizeof(float)));
                yctx_p[j] = d_yctx.back()->as<float>();
                yr16_p[j] = d_yr16.back()->as<float>();
                y2x_p[j] = d_y2x.back()->as<float>();
            }

            md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                     yctx_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_ctx_mma", s);
            md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                     yr16_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_mma32_r16", s);
            const bool check_2x = (!sh.full_cpu_ref && (ncols == 15 || ncols == 16));
            if (check_2x) {
                launch_2x_q4_mma32(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(), y2x_p, n_outs, n_mats, n_in, ncols, s);
            }
            ck(g::stream_synchronize(s));

            const auto h_xq = d_xq.read<int8_t>(size_t(ncols) * size_t(n_in));
            const auto h_xd = d_xd.read<float>(size_t(ncols) * size_t(nb));

            for (int j = 0; j < n_mats; ++j) {
                const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                auto got_full = d_yr16[size_t(j)]->read<float>(n_el + size_t(kGuardFloats));
                int oob = 0;
                for (int gi = 0; gi < kGuardFloats; ++gi) {
                    if (got_full[n_el + size_t(gi)] != kGuardVal) ++oob;
                }
                if (oob > 0) {
                    std::printf("FAIL q4_r16_%s(M=%d,mat=%d): %d OOB canary writes\n", sh.tag, ncols, j, oob);
                    bad += oob;
                }
                std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(n_el));
                auto ref_ctx = d_yctx[size_t(j)]->read<float>(n_el);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "q4_r16_vs_ctx_%s_M%d_j%d", sh.tag, ncols, j);
                bad += compare_rel_and_cos(got, ref_ctx, 1e-3f, 0.99999, lbl);

                if (check_2x) {
                    auto ref_2x = d_y2x[size_t(j)]->read<float>(n_el);
                    std::snprintf(lbl, sizeof lbl, "q4_r16_vs_2x_%s_M%d_j%d", sh.tag, ncols, j);
                    bad += compare_rel_and_cos(got, ref_2x, 1e-3f, 0.99999, lbl);
                }

                // Exact CPU FP32 reference check (full on smaller K, sampled head/mid/tail on K=6656)
                std::vector<float> cpu_got, cpu_ref;
                if (sh.full_cpu_ref) {
                    cpu_got = got;
                    cpu_ref.resize(n_el);
                    for (int c = 0; c < ncols; ++c) {
                        const int8_t* xqc = h_xq.data() + size_t(c) * size_t(n_in);
                        const float* xdc = h_xd.data() + size_t(c) * size_t(nb);
                        for (int r = 0; r < n_outs[j]; ++r) {
                            cpu_ref[size_t(c) * size_t(n_outs[j]) + size_t(r)] = cpu_ref_q4_dot(
                                h_wq[size_t(j)].data() + size_t(r) * size_t(n_in >> 1),
                                h_wd[size_t(j)].data() + size_t(r) * size_t(nb),
                                xqc, xdc, n_in);
                        }
                    }
                } else {
                    std::vector<int> sample_rows;
                    for (int r = 0; r < std::min(16, n_outs[j]); ++r) sample_rows.push_back(r);
                    const int mid = n_outs[j] / 2;
                    for (int r = std::max(0, mid - 8); r < std::min(n_outs[j], mid + 8); ++r) sample_rows.push_back(r);
                    for (int r = std::max(0, n_outs[j] - 16); r < n_outs[j]; ++r) sample_rows.push_back(r);
                    cpu_got.reserve(size_t(ncols) * sample_rows.size());
                    cpu_ref.reserve(size_t(ncols) * sample_rows.size());
                    for (int c = 0; c < ncols; ++c) {
                        const int8_t* xqc = h_xq.data() + size_t(c) * size_t(n_in);
                        const float* xdc = h_xd.data() + size_t(c) * size_t(nb);
                        for (int r : sample_rows) {
                            cpu_got.push_back(got[size_t(c) * size_t(n_outs[j]) + size_t(r)]);
                            cpu_ref.push_back(cpu_ref_q4_dot(
                                h_wq[size_t(j)].data() + size_t(r) * size_t(n_in >> 1),
                                h_wd[size_t(j)].data() + size_t(r) * size_t(nb),
                                xqc, xdc, n_in));
                        }
                    }
                }
                std::snprintf(lbl, sizeof lbl, "q4_r16_vs_cpu_%s_M%d_j%d", sh.tag, ncols, j);
                bad += compare_rel_and_cos(cpu_got, cpu_ref, 1e-3f, 0.99999, lbl);
            }

            // Metal ICB capture + 3x bitwise-identical replay on representative Muse shapes
            if (!sh.full_cpu_ref && ((n_mats == 3 && ncols == 15) || (n_mats == 2 && ncols == 16))) {
                std::vector<std::vector<float>> eager(static_cast<size_t>(n_mats));
                for (int j = 0; j < n_mats; ++j) {
                    eager[size_t(j)] = d_yr16[size_t(j)]->read<float>(size_t(ncols) * size_t(n_outs[j]));
                }
                g::Graph gr = nullptr;
                g::GraphExec ex = nullptr;
                ck(g::begin_capture(s));
                md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                         yr16_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_mma32_r16", s);
                ck(g::end_capture(s, &gr));
                ck(g::graph_instantiate(&ex, gr));
                ck(g::graph_destroy(gr));
                for (int rep = 0; rep < 3; ++rep) {
                    for (int j = 0; j < n_mats; ++j) {
                        const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                        ck(g::memset_async(yr16_p[j], 0xFF, n_el * sizeof(float), s));
                    }
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < n_mats; ++j) {
                        const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
                        auto got_full = d_yr16[size_t(j)]->read<float>(n_el + size_t(kGuardFloats));
                        if (std::memcmp(got_full.data(), eager[size_t(j)].data(), n_el * sizeof(float)) != 0) {
                            std::printf("FAIL q4_r16 ICB replay %s M=%d j=%d rep=%d\n", sh.tag, ncols, j, rep);
                            ++bad;
                        }
                        for (int gi = 0; gi < kGuardFloats; ++gi) {
                            if (got_full[n_el + size_t(gi)] != kGuardVal) {
                                std::printf("FAIL q4_r16 ICB canary %s M=%d j=%d rep=%d\n", sh.tag, ncols, j, rep);
                                ++bad;
                                break;
                            }
                        }
                    }
                }
                ck(g::graph_exec_destroy(ex));
            }
        }
    }

    // 2b) Extreme activation scale tests (tiny subnormal xd & large outlier xd with zero-nibble weights 8):
    //     verifies FP32 q4*d pre-scaling prevents premature FP16 underflow (amax<=3.8e-6) and Inf*0->NaN (amax>=65500).
    {
        const int n_out = 64, n_in = 256, nb = n_in >> 5, ncols = 16;
        std::vector<uint8_t> h_wq(size_t(n_out) * size_t(n_in >> 1));
        std::vector<uint16_t> h_wd(size_t(n_out) * size_t(nb));
        for (auto& b : h_wq) b = uint8_t(bdist(rng));
        for (auto& d : h_wd) d = ggml_fp32_to_fp16(sdist(rng));
        // Row 0: half zero-nibble (0x88 -> q-8==0) mixed with non-zero weights; Row 1: all zero-nibble (0x88 -> exact 0)
        for (int i = 0; i < (n_in >> 2); ++i) h_wq[size_t(i)] = 0x88u;
        for (int i = 0; i < (n_in >> 1); ++i) h_wq[size_t(n_in >> 1) + size_t(i)] = 0x88u;
        Buffer d_wq(h_wq.size()), d_wd(h_wd.size() * 2u);
        d_wq.put(h_wq.data(), h_wq.size());
        d_wd.put(h_wd.data(), h_wd.size() * 2u);
        const void* wq_p[1] = {d_wq.ptr};
        const void* wd_p[1] = {d_wd.ptr};
        const int n_outs[1] = {n_out};

        auto cpu_ref_q4_clamped_f16 = [&](const uint8_t* wq_r, const uint16_t* wd_r,
                                          const int8_t* xq_c, const float* xd_c) -> float {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const float dw = ggml_fp16_to_fp32(wd_r[b]);
                const float dx = xd_c[b];
                const uint8_t* wb = wq_r + size_t(b) * 16u;
                const int8_t* xb = xq_c + size_t(b) * 32u;
                for (int i = 0; i < 16; ++i) {
                    const float w0 = float(int(wb[i] & 0x0Fu) - 8) * dw;
                    const float w1 = float(int(wb[i] >> 4u) - 8) * dw;
                    const float x0 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(float(xb[i]) * dx, -65504.0f, 65504.0f)));
                    const float x1 = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(float(xb[i + 16]) * dx, -65504.0f, 65504.0f)));
                    acc += double(w0) * double(x0) + double(w1) * double(x1);
                }
            }
            return float(acc);
        };

        struct ExtremeCase { const char* tag; float amax; bool tiny; float rel_tol; double min_cos; };
        const ExtremeCase xcases[] = {
            {"tiny_1e-5",      1e-5f,     true,  1e-2f, 0.9999},
            {"tiny_3e-6",      3e-6f,     true,  1e-2f, 0.999},
            {"outlier_65504",  65504.0f,  false, 1e-3f, 0.99999},
            {"outlier_70000",  70000.0f,  false, 1e-3f, 0.99999},
        };
        for (const auto& xc : xcases) {
            auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -xc.amax, xc.amax);
            // Guarantee every 32-elem block hits exact +/-amax (triggers q4=+/-127 and exact xd=amax/127)
            for (int c = 0; c < ncols; ++c) {
                for (int b = 0; b < nb; ++b) {
                    const size_t base = size_t(c) * size_t(n_in) + size_t(b) * 32u;
                    h_x[base + 0] = xc.amax;
                    h_x[base + 1] = -xc.amax;
                }
            }
            Buffer d_x(h_x);
            Buffer d_xq(size_t(ncols) * size_t(n_in));
            Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
            md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);

            const size_t n_el = size_t(ncols) * size_t(n_out);
            std::vector<float> init(n_el + size_t(kGuardFloats), NAN);
            for (int gi = 0; gi < kGuardFloats; ++gi) init[n_el + size_t(gi)] = kGuardVal;
            Buffer d_y(init.size() * sizeof(float));
            d_y.put(init.data(), init.size() * sizeof(float));
            float* y_p[1] = {d_y.as<float>()};
            md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                     y_p, n_outs, 1, n_in, ncols, "df2_gemm_q4_mma32_r16", s);
            ck(g::stream_synchronize(s));

            auto h_xq = d_xq.read<int8_t>(size_t(ncols) * size_t(n_in));
            auto h_xd = d_xd.read<float>(size_t(ncols) * size_t(nb));
            auto got_full = d_y.read<float>(n_el + size_t(kGuardFloats));
            int oob = 0, nan_cnt = 0, inf_cnt = 0, zero_row_bad = 0;
            for (int gi = 0; gi < kGuardFloats; ++gi) {
                if (got_full[n_el + size_t(gi)] != kGuardVal) ++oob;
            }
            float max_abs_exact = 0.0f, max_ref_exact = 0.0f, max_got = 0.0f;
            float max_abs_clamp = 0.0f, max_ref_clamp = 0.0f;
            double dot_e = 0.0, na_e = 0.0, nb_e = 0.0;
            double dot_c = 0.0, na_c = 0.0, nb_c = 0.0;
            for (int c = 0; c < ncols; ++c) {
                const int8_t* xqc = h_xq.data() + size_t(c) * size_t(n_in);
                const float* xdc = h_xd.data() + size_t(c) * size_t(nb);
                for (int r = 0; r < n_out; ++r) {
                    const float g_v = got_full[size_t(c) * size_t(n_out) + size_t(r)];
                    if (std::isnan(g_v)) ++nan_cnt;
                    if (std::isinf(g_v)) ++inf_cnt;
                    if (r == 1 && g_v != 0.0f) ++zero_row_bad;
                    const float ref_e = cpu_ref_q4_dot(h_wq.data() + size_t(r) * size_t(n_in >> 1),
                                                       h_wd.data() + size_t(r) * size_t(nb), xqc, xdc, n_in);
                    const float ref_c = cpu_ref_q4_clamped_f16(h_wq.data() + size_t(r) * size_t(n_in >> 1),
                                                               h_wd.data() + size_t(r) * size_t(nb), xqc, xdc);
                    max_got = std::max(max_got, std::fabs(g_v));
                    max_abs_exact = std::max(max_abs_exact, std::fabs(g_v - ref_e));
                    max_ref_exact = std::max(max_ref_exact, std::fabs(ref_e));
                    max_abs_clamp = std::max(max_abs_clamp, std::fabs(g_v - ref_c));
                    max_ref_clamp = std::max(max_ref_clamp, std::fabs(ref_c));
                    dot_e += double(g_v) * double(ref_e); na_e += double(g_v) * double(g_v); nb_e += double(ref_e) * double(ref_e);
                    dot_c += double(g_v) * double(ref_c); na_c += double(g_v) * double(g_v); nb_c += double(ref_c) * double(ref_c);
                }
            }
            const float rel_exact = max_abs_exact / (1e-12f + max_ref_exact);
            const double cos_exact = (na_e > 0.0 && nb_e > 0.0) ? (dot_e / (std::sqrt(na_e) * std::sqrt(nb_e))) : 1.0;
            const float rel_clamp = max_abs_clamp / (1e-12f + max_ref_clamp);
            const double cos_clamp = (na_c > 0.0 && nb_c > 0.0) ? (dot_c / (std::sqrt(na_c) * std::sqrt(nb_c))) : 1.0;
            const float rel_use = xc.tiny ? rel_exact : rel_clamp;
            const double cos_use = xc.tiny ? cos_exact : cos_clamp;
            const bool flush_zero = xc.tiny && !(max_ref_exact > 0.0f && max_got > 0.5f * max_ref_exact);
            const bool outlier_exact_fail = (!xc.tiny && xc.amax <= 65504.0f) &&
                                            (rel_exact > xc.rel_tol || cos_exact < xc.min_cos);
            const bool failed = (oob > 0 || nan_cnt > 0 || inf_cnt > 0 || zero_row_bad > 0 || flush_zero ||
                                 rel_use > xc.rel_tol || cos_use < xc.min_cos || outlier_exact_fail);
            std::printf("q4_r16_extreme_%s: nan=%d inf=%d oob=%d zrow_bad=%d max_got=%g max_ref=%g "
                        "rel_exact=%g cos_exact=%.7f rel_clamp=%g cos_clamp=%.7f [%s]\n",
                        xc.tag, nan_cnt, inf_cnt, oob, zero_row_bad, max_got, max_ref_exact,
                        rel_exact, cos_exact, rel_clamp, cos_clamp, failed ? "FAIL" : "OK");
            if (failed) ++bad;
        }
    }

    // 3) Synthetic DFlash2Drafter E2E with block_size=16, WeightQuant::kQ4_0:
    //    exercises launch_gemm() + warm pipeline + ICB capture/replay on ncols=16 & sel_proj ncols=15.
    if (!std::getenv("STRATA_METAL_DF2_MMA") && !std::getenv("STRATA_METAL_DF2_Q4_FAST")) {
        SynthDf2Fixture fx16(rng, /*nh=*/8, /*nkv=*/2, /*b=*/16);
        const int TAP_N = 2 * fx16.N;
        const int n_ctx = 16;
        const int n_new = 4;
        auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
        auto h_taps_step = rand_vec(size_t(n_new) * size_t(TAP_N), rng, -0.5f, 0.5f);
        Buffer d_taps_ctx(h_taps_ctx), d_taps_step(h_taps_step);
        Buffer d_embed(fx16.embed), d_head(fx16.head);

        auto make_topo = [](int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = false;
            t.is_apple11 = false;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto m4_16g = make_topo(16, 10, 16);
        const auto m3_24g = make_topo(15, 10, 24);

        auto run_b16_q4 = [&](const md::MetalHwTopo& topo, std::vector<float>& fn_out,
                              std::vector<float>& prob_out, const char* tag) -> bool {
            md::set_hw_topo_override_for_test(&topo);
            md::set_metal_autotune_override_for_test(1);
            md::df2_a10_q4_set_override(0);
            md::df2_a10_set_override(0);
            md::df2_conv_vec_set_override(0);
            md::df2_kv_fp16_set_override(0);
            p::DFlash2Drafter d;
            std::string err;
            p::DFlash2Drafter::LoadOptions opt;
            opt.quant = p::DFlash2Drafter::WeightQuant::kQ4_0;
            opt.target_n_layer = 8;
            if (!d.load(fx16.dir.string(), 0, err, opt)) {
                std::printf("FAIL %s load: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.bind_device_embed(d_embed.ptr, 0u, fx16.V, err) ||
                !d.bind_head(d_head.ptr, 0u, fx16.V, {}, err)) {
                std::printf("FAIL %s bind: %s\n", tag, err.c_str());
                return false;
            }
            d.reset();
            if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
                std::printf("FAIL %s context: %s\n", tag, err.c_str());
                return false;
            }
            std::vector<int32_t> tok(size_t(fx16.B - 1));
            prob_out.resize(size_t(fx16.B - 1));
            // 2 calls exercise both eager/capture and ICB graph replay
            if (!d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), prob_out.data(), err) ||
                !d.draft(d_taps_step.as<float>(), n_new, n_ctx, 5, tok.data(), prob_out.data(), err)) {
                std::printf("FAIL %s draft: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.debug_final_hidden(fn_out, err)) {
                std::printf("FAIL %s debug_final_hidden: %s\n", tag, err.c_str());
                return false;
            }
            return true;
        };

        std::vector<float> fn_ctx, prob_ctx, fn_r16, prob_r16;
        if (!run_b16_q4(m4_16g, fn_ctx, prob_ctx, "b16_q4_ctx_mma") ||
            !run_b16_q4(m3_24g, fn_r16, prob_r16, "b16_q4_mma32_r16")) {
            ++bad;
        } else {
            // 2-layer Q4_0 E2E propagates FP16-scaled GEMM rounding through Q8_0 activation rint() boundaries
            // (matching q4_opt_fn_solo / q4_opt_prob_solo tolerances above); per-GEMM checks stay <= 2e-3 / cos >= 0.9999.
            bad += compare_cos_rmse(fn_r16, fn_ctx, 0.9995, 2e-2, "b16_q4_e2e_fn");
            bad += compare_rel(prob_r16, prob_ctx, 6e-2f, "b16_q4_e2e_prob");
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }

    std::printf("df2_gemm_q4_mma32_r16_and_policy (policy + CPU/ctx/2x parity + canary + ICB + B16 E2E): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

int bench_df2_gemm_q4_r16(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const auto& topo = md::hw_topo();
    std::printf("[BENCH r16] device='%s' gpu_cores=%d gpu_gen=%d apple10=%d\n",
                topo.device_name.c_str(), topo.gpu_cores, topo.gpu_gen, int(topo.is_apple10));

    struct BenchShape {
        const char* tag;
        std::vector<int> n_outs;
        int n_in;
        int ncols;
    };
    const BenchShape shapes[] = {
        {"muse_gate_19968x6656_c16",    {19968},          6656, 16},
        {"muse_gate_up_39936x6656_c16", {19968, 19968},   6656, 16},
        {"muse_down_6656x19968_c16",    {6656},          19968, 16},
        {"muse_qkv_4608x6656_c16",      {4096, 256, 256}, 6656, 16},
        {"muse_sel_proj_256x6656_c15",  {256},            6656, 15},
    };

    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);

    for (const auto& sh : shapes) {
        const int n_mats = int(sh.n_outs.size());
        const int n_in = sh.n_in;
        const int ncols = sh.ncols;
        const int nb = n_in >> 5;
        int n_outs[3]{};
        int total_rows = 0;
        std::vector<std::unique_ptr<Buffer>> d_wq, d_wd, d_yctx, d_yr16, d_y2x;
        const void* wq_p[3]{};
        const void* wd_p[3]{};
        float* yctx_p[3]{};
        float* yr16_p[3]{};
        float* y2x_p[3]{};
        for (int j = 0; j < n_mats; ++j) {
            n_outs[j] = sh.n_outs[size_t(j)];
            total_rows += n_outs[j];
            std::vector<uint8_t> hq(size_t(n_outs[j]) * size_t(n_in >> 1));
            std::vector<uint16_t> hd(size_t(n_outs[j]) * size_t(nb));
            for (auto& b : hq) b = uint8_t(bdist(rng));
            for (auto& d : hd) d = ggml_fp32_to_fp16(sdist(rng));
            d_wq.push_back(std::make_unique<Buffer>(hq.size()));
            d_wq.back()->put(hq.data(), hq.size());
            d_wd.push_back(std::make_unique<Buffer>(hd.size() * 2u));
            d_wd.back()->put(hd.data(), hd.size() * 2u);
            wq_p[j] = d_wq.back()->ptr;
            wd_p[j] = d_wd.back()->ptr;
            const size_t yb = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
            d_yctx.push_back(std::make_unique<Buffer>(yb));
            d_yr16.push_back(std::make_unique<Buffer>(yb));
            d_y2x.push_back(std::make_unique<Buffer>(yb));
            yctx_p[j] = d_yctx.back()->as<float>();
            yr16_p[j] = d_yr16.back()->as<float>();
            y2x_p[j] = d_y2x.back()->as<float>();
        }
        auto h_x = rand_vec(size_t(ncols) * size_t(n_in), rng, -1.0f, 1.0f);
        Buffer d_x(h_x);
        Buffer d_xq(size_t(ncols) * size_t(n_in));
        Buffer d_xd(size_t(ncols) * size_t(nb) * sizeof(float));
        md::df2_baseline_quant_rows(d_x.as<float>(), n_in, d_xq.ptr, d_xd.as<float>(), ncols, s);
        ck(g::stream_synchronize(s));

        // Parity check before timing
        md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                 yctx_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_ctx_mma", s);
        md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                 yr16_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_mma32_r16", s);
        launch_2x_q4_mma32(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(), y2x_p, n_outs, n_mats, n_in, ncols, s);
        ck(g::stream_synchronize(s));
        for (int j = 0; j < n_mats; ++j) {
            const size_t n_el = size_t(ncols) * size_t(n_outs[j]);
            auto v_ctx = d_yctx[size_t(j)]->read<float>(n_el);
            auto v_r16 = d_yr16[size_t(j)]->read<float>(n_el);
            auto v_2x = d_y2x[size_t(j)]->read<float>(n_el);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "bench_%s_r16_vs_ctx_j%d", sh.tag, j);
            bad += compare_rel_and_cos(v_r16, v_ctx, 1e-3f, 0.99999, lbl);
            std::snprintf(lbl, sizeof lbl, "bench_%s_r16_vs_2x_j%d", sh.tag, j);
            bad += compare_rel_and_cos(v_r16, v_2x, 1e-3f, 0.99999, lbl);
        }

        auto run_ctx = [&] {
            md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                     yctx_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_ctx_mma", s);
        };
        auto run_r16 = [&] {
            md::df2_baseline_gemm_q4(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(),
                                     yr16_p, n_outs, n_mats, n_in, ncols, "df2_gemm_q4_mma32_r16", s);
        };
        auto run_2x = [&] {
            launch_2x_q4_mma32(wq_p, wd_p, d_xq.ptr, d_xd.as<float>(), y2x_p, n_outs, n_mats, n_in, ncols, s);
        };

        // Warmup
        for (int w = 0; w < 6; ++w) {
            run_ctx();
            run_r16();
            run_2x();
        }
        ck(g::stream_synchronize(s));

        constexpr int kTrials = 11;
        constexpr int kBatch = 4;
        std::vector<double> t_ctx, t_r16, t_2x;
        t_ctx.reserve(kTrials);
        t_r16.reserve(kTrials);
        t_2x.reserve(kTrials);
        auto measure_one = [&](auto&& fn) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            for (int b = 0; b < kBatch; ++b) fn();
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kBatch);
        };
        for (int tr = 0; tr < kTrials; ++tr) {
            t_ctx.push_back(measure_one(run_ctx));
            t_r16.push_back(measure_one(run_r16));
            t_2x.push_back(measure_one(run_2x));
        }
        auto median = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double ms_ctx = median(t_ctx);
        const double ms_r16 = median(t_r16);
        const double ms_2x = median(t_2x);
        const double flops = 2.0 * double(total_rows) * double(n_in) * double(ncols);
        const double tf_ctx = flops / (ms_ctx * 1e9);
        const double tf_r16 = flops / (ms_r16 * 1e9);
        const double tf_2x = flops / (ms_2x * 1e9);
        std::printf("[BENCH r16] %-28s rows=%5d K=%5d C=%2d | ctx_mma=%6.3fms (%5.2f TF/s) | "
                    "mma32_r16=%6.3fms (%5.2f TF/s, %.2fx vs ctx) | 2x_mma32=%6.3fms (%5.2f TF/s, r16=%.2fx vs 2x)\n",
                    sh.tag, total_rows, n_in, ncols,
                    ms_ctx, tf_ctx,
                    ms_r16, tf_r16, ms_ctx / ms_r16,
                    ms_2x, tf_2x, ms_2x / ms_r16);
    }

    std::printf("[BENCH r16] parity=%s\n", bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_r16 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-r16") == 0) bench_r16 = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::df2_is_apple10();
    std::mt19937 rng(0xDF2A10u);

    if (bench_r16) {
        const int bad = bench_df2_gemm_q4_r16(s, rng);
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }

    int bad = 0;
    bad += test_policy_and_zero_vram(is_a10);
    bad += test_df2_gemm_q8_mma32_and_policy(s, rng);
    bad += test_df2_gemm_q4_mma32_r16_and_policy(s, rng);
    bad += test_fp16_producers_parity(s, rng);
    bad += test_conv_vec_parity(s, rng);
    bad += test_synthetic_drafter_e2e(rng, is_a10);
    bad += test_apple10_gemms(s, rng, is_a10);
    bad += test_df2_opt_attn_mpp_parity(s, rng, is_a10);
    bad += test_df2_opt_select_fast_parity(s, rng);
    bad += test_df2_planar_q8_k8_parity_and_e2e(s, rng, is_a10);

    ck(g::stream_destroy(s));
    std::printf("poly_df2_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
