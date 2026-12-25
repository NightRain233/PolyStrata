// metal/poly_tests/df2_a10_parity.cpp - Unit & synthetic E2E parity tests for the
// DFlash2 Turbo Suite on Metal:
//   - STRATA_METAL_DF2_CONV_VEC (vectorized conv_rms_quant for BOTH FP16/F32 and Q8_0!)
//   - STRATA_POLY_DF2_KV_FP16 (FP16 KV rings in single-slot + multi-slot + copy_slot_ring + chain)
//   - Direct FP16 producers (df2_f32_to_half, rms_quant, conv_quant, conv_rms_quant, swiglu_quant, attn_merge)
//   - STRATA_METAL_DF2_A10 / STRATA_METAL_DF2_SPLITK / STRATA_METAL_DF2_Q8_V2 (policy/zero-VRAM on non-Apple10;
//     live Metal 4 COOP_K4 GEMM + Split-K + v2 M=17..32 + ICB Graph + synthetic E2E on Apple10)
//   - Q4_0 fast-path regression check alongside DF2_CONV_VEC & DF2_KV_FP16
#include "test_utils.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/hw_topo.hpp"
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
#include <string_view>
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
        md::df2_splitk_set_override(-1);
        md::df2_q8_v2_set_override(-1);
        md::df2_conv_vec_set_override(-1);
        md::df2_kv_fp16_set_override(-1);
        md::df2_attn_mpp_set_override(-1);
        md::df2_select_fast_set_override(-1);
        md::metal_df2_solo_par_set_override(-1);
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
        if (!md::df2_a10_enabled()) {
            expect(!md::df2_splitk_enabled(), "DF2_SPLITK must be inactive when DF2_A10=0");
        }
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
    md::set_metal_autotune_override_for_test(0);
    if (!std::getenv("STRATA_METAL_DF2_A10")) {
        expect(!md::df2_a10_enabled(), "DF2_A10 autotune=0 must roll back to OFF");
        expect(!md::df2_splitk_enabled(), "DF2_SPLITK must be inactive under autotune=0");
    }
    if (!std::getenv("STRATA_METAL_DF2_Q8_V2")) expect(md::df2_q8_v2_mode() == 0, "DF2_Q8_V2 autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_DF2_CONV_VEC")) expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC autotune=0 OFF");
    if (!std::getenv("STRATA_POLY_DF2_KV_FP16")) expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 autotune=0 OFF");
    md::set_metal_autotune_override_for_test(-1);

    // Cross-chip toggle checks
    md::df2_conv_vec_set_override(1);
    expect(md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=1 must enable");
    md::df2_conv_vec_set_override(0);
    expect(!md::df2_conv_vec_enabled(), "DF2_CONV_VEC override=0 must disable");

    md::df2_kv_fp16_set_override(1);
    expect(md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=1 must enable");
    md::df2_kv_fp16_set_override(0);
    expect(!md::df2_kv_fp16_enabled(), "DF2_KV_FP16 override=0 must disable");

    // Pick-label checks (Split-K rollback)
    md::df2_splitk_set_override(1);
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048), "16_k4_s4") == 0, "pick_label 8192x2048 sk=4");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 2048), "16_k8_s2") == 0, "pick_label 2048x2048 sk=2");
    md::df2_splitk_set_override(0);
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048), "16_k8") == 0, "pick_label splitk=0 -> 16_k8");
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 2048, 24), "none") == 0,
           "v2 pick_label splitk=0 2048x2048 -> none");
    expect(std::strcmp(md::df2_a10_v2_pick_label(1, 2048, 12288, 24), "pad_m32_32_k4") == 0,
           "v2 pick_label 2048x12288 -> pad_m32_32_k4");
    md::df2_splitk_set_override(-1);

    if (!is_a10) {
        md::df2_a10_set_override(1);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "non-Apple10: DF2_A10 must remain OFF even with override=1");
        expect(!md::df2_splitk_enabled(), "non-Apple10: DF2_SPLITK must remain OFF");
        expect(md::df2_q8_v2_mode() == 0, "non-Apple10: DF2_Q8_V2 must remain OFF");
        expect(md::df2_a10_scratch_allocated_bytes() == 0, "non-Apple10: Df2A10Scratch must remain 0 bytes");
    } else {
        md::df2_a10_set_override(0);
        md::df2_q8_v2_set_override(1);
        expect(!md::df2_a10_enabled(), "Apple10: DF2_A10 override=0 must disable");
        expect(md::df2_q8_v2_mode() == 0, "Apple10: DF2_A10=0 must disable Q8_V2");
        md::df2_a10_set_override(1);
        expect(md::df2_a10_enabled(), "Apple10: DF2_A10 override=1 must enable");
        expect(md::df2_splitk_enabled(), "Apple10: DF2_SPLITK defaults ON inside DF2_A10=1");
        md::df2_splitk_set_override(0);
        expect(!md::df2_splitk_enabled(), "Apple10: DF2_SPLITK override=0 disables Split-K");
        md::df2_splitk_set_override(1);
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

    explicit SynthDf2Fixture(std::mt19937& rng, int nh = 8, int nkv = 2,
                             int num_layers = 2, int vocab = 64, int hidden = 512)
        : N(hidden), L(num_layers), NH(nh), NKV(nkv), V(vocab), mask_id(vocab - 1) {
        dir = std::filesystem::temp_directory_path() /
              ("poly_df2_a10_parity_synth_L" + std::to_string(L) + "_V" + std::to_string(V) +
               "_N" + std::to_string(N));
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
        md::df2_splitk_set_override(1);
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
    md::df2_splitk_set_override(1);
    md::df2_q8_v2_set_override(1);

    if (!md::df2_a10_compile_all_pipelines() || !md::df2_a10_v2_compile_all_pipelines()) {
        std::printf("FAIL apple10_gemms: Metal 4 pipeline compilation failed\n");
        return 1;
    }

    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.002f, 0.015f);

    auto run_shape = [&](int n_in, const std::vector<int>& n_outs_vec, const std::vector<int>& ncols_list,
                         int splitk_ov, const char* tag) {
        md::df2_splitk_set_override(splitk_ov);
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

    // Cover all auto-selected v1 + v2 shapes + Split-K rollback + non-TN-multiple tail masking
    run_shape(2048, {512, 1024, 256},  {4, 8, 16, 17, 24, 32}, 1, "std_2k_sk");         // 16_k8_sk + pad_m32_16_k8_sk
    run_shape(8192, {512, 1024, 256},  {4, 8, 16},             1, "k8192_sk4");         // 16_k4_sk (sk=4)
    run_shape(2048, {4096, 4096, 2048},{4, 8, 16, 24, 32},     1, "rows10240_tn32");    // 32_k4 + pad_m32_32_k4 (TN=32 hoisted)
    run_shape(2048, {512, 256},        {8, 24, 32},            1, "rows768_pad_gz2");   // 16_k8_sk + pad_16_k8_sk (gz=2)
    run_shape(2048, {512, 1024, 256},  {8, 16},                0, "sk0_16k8");          // splitk=0 -> 16_k8
    run_shape(2048, {2048, 2048},      {8, 16},                0, "sk0_16k4");          // splitk=0 -> 16_k4 (total_rows=4096)
    run_shape(192,  {512, 256},        {8},                    0, "sk0_16k2");          // splitk=0 -> 16_k2 (n_in%128!=0)
    run_shape(2048, {515, 259},        {8, 24},                1, "tail_mask_tn16");    // non-16-multiple tail masking
    run_shape(2048, {5123, 5125},      {8, 24},                1, "tail_mask_tn32");    // non-32-multiple TN=32 tail masking

    // Explicitly exercise df2_a10_q8_16_k2_sk (sk=2 & sk=4) + multi-stream concurrent Split-K isolation
    md::df2_splitk_set_override(1);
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
    // Synthetic ram_bytes argument overrides topo.host_ram_bytes in both directions.
    {
        auto t = m3_24g;
        t.host_ram_bytes = k16G;
        check_pick(t, k24G, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, "m3_synth_ram24g");
        check_pick(m3_24g, k16G, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m3_synth_ram16g");
        check_pick(m3_24g, k18G, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, "m3_synth_ram18g");
    }

    // Unmeasured Apple9 tiers: default OFF (_2), explicit env=1 -> mma32/mma64
    auto check_unmeasured_a9 = [&](md::MetalHwTopo t, uint64_t ram, const char* tag) {
        check_pick(t, ram, -1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, -1, true, true, 8, 2048, 8192, true, "df2_gemm_q8_2", 2u, 64u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 2048, true, "df2_gemm_q8_mma32", 32u, 128u, tag);
        check_pick(t, ram, 1, true, true, 8, 2048, 4096, true, "df2_gemm_q8_mma64", 64u, 128u, tag);
    };
    { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 8; check_unmeasured_a9(t, k16G, "a9_gen15_8c_16g"); }
    { auto t = m4; t.gpu_gen = 15; t.gpu_cores = 10; check_unmeasured_a9(t, k16G, "a9_gen15_10c_16g"); }
    { auto t = m3_24g; t.host_ram_bytes = k18G; check_unmeasured_a9(t, k18G, "a9_gen15_10c_18g"); }
    { auto t = m3_24g; t.gpu_cores = 14; t.host_ram_bytes = k18G; check_unmeasured_a9(t, k18G, "a9_gen15_14c_18g"); }
    { auto t = m3_24g; t.gpu_cores = 14; check_unmeasured_a9(t, k24G, "a9_gen15_14c_24g"); }
    { auto t = m3_24g; t.gpu_cores = 16; check_unmeasured_a9(t, k24G, "a9_gen15_16c_24g"); }
    { auto t = m3_24g; t.gpu_cores = 18; check_unmeasured_a9(t, k24G, "a9_gen15_18c_24g"); }
    { auto t = m3_24g; t.gpu_cores = 7; check_unmeasured_a9(t, k24G, "a9_gen15_7c_24g"); }
    { auto t = m3_24g; t.host_ram_bytes = k32G; check_unmeasured_a9(t, k32G, "a9_gen15_10c_32g"); }
    { auto t = m3_24g; t.gpu_gen = 14; check_unmeasured_a9(t, k24G, "a9_gen14_10c_24g"); }
    { auto t = m4; t.gpu_cores = 7; check_unmeasured_a9(t, k16G, "a9_7c"); }
    { auto t = m4; t.gpu_cores = 20; check_unmeasured_a9(t, k16G, "a9_20c"); }
    { auto t = m4; t.host_ram_bytes = k32G; check_unmeasured_a9(t, k32G, "a9_32g"); }
    { auto t = m4; t.host_ram_bytes = 0; check_unmeasured_a9(t, 0, "a9_ram0"); }

    // Apple10: byte-identical to origin/main (2048/4096 -> _2, 8192 -> mma64, never mma32)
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
// Apple10 DF2 Attn MPP + Fast Tree16 Select Parity Tests & --bench-df2-opt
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
    if (!std::getenv("STRATA_METAL_DF2_ATTN_MPP") && md::df2_attn_mpp_enabled()) {
        std::printf("FAIL df2_opt_attn_mpp: STRATA_METAL_DF2_ATTN_MPP must default OFF\n");
        ++bad;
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
    if (!std::getenv("STRATA_METAL_DF2_SELECT_FAST") && md::df2_select_fast_enabled()) {
        std::printf("FAIL df2_opt_select_fast: STRATA_METAL_DF2_SELECT_FAST must default OFF\n");
        ++bad;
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

int test_df2_solo_par(std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL df2_solo_par: %s\n", msg);
            ++bad;
        }
    };

    struct ScopedTestState {
        bool had_head_tile_env = false;
        std::string orig_head_tile_env;
        ScopedTestState() {
            if (const char* v = std::getenv("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8")) {
                had_head_tile_env = true;
                orig_head_tile_env = v;
            }
        }
        ~ScopedTestState() {
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            g::metal::set_optimize(true);
            if (had_head_tile_env) {
                setenv("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8", orig_head_tile_env.c_str(), 1);
            } else {
                unsetenv("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8");
            }
        }
    } scoped_state;
    ResetOverrides guard;

    // 1) Default-OFF check
    if (!std::getenv("STRATA_METAL_DF2_SOLO_PAR")) {
        expect(!md::metal_df2_solo_par_enabled(), "STRATA_METAL_DF2_SOLO_PAR must default OFF");
    }

    // 2) Split-K policy check: allow_splitk=false forces sk=1 (16_k8) on Apple10 K/V projection shapes
    md::df2_splitk_set_override(1);
    expect(std::strcmp(md::df2_a10_pick_label(2048, 512, true), "16_k8_s2") == 0,
           "pick_label(2048, 512, sk=true) must be 16_k8_s2");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 512, false), "16_k8") == 0,
           "pick_label(2048, 512, sk=false) must be 16_k8");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 2048, true), "16_k8_s2") == 0,
           "pick_label(2048, 2048, sk=true) must be 16_k8_s2");
    expect(std::strcmp(md::df2_a10_pick_label(2048, 2048, false), "16_k8") == 0,
           "pick_label(2048, 2048, sk=false) must be 16_k8");
    expect(std::strcmp(md::df2_a10_pick_label(8192, 2048, false), "16_k8") == 0,
           "pick_label(8192, 2048, sk=false) must be 16_k8");

    // 3) Synthetic 5-layer fixture for non-Apple10 zero-VRAM + Apple10 E2E parity & barrier checks
    SynthDf2Fixture fx(rng, /*nh=*/8, /*nkv=*/2, /*num_layers=*/5, /*vocab=*/64, /*hidden=*/512);
    const int TAP_N = 2 * fx.N;
    const int n_ctx = 40;
    const auto h_taps_ctx = rand_vec(size_t(n_ctx) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_4 = rand_vec(size_t(4) * size_t(TAP_N), rng, -0.5f, 0.5f);
    const auto h_taps_2 = rand_vec(size_t(2) * size_t(TAP_N), rng, -0.5f, 0.5f);
    Buffer d_taps_ctx(h_taps_ctx), d_taps_4(h_taps_4), d_taps_2(h_taps_2);
    Buffer d_embed(fx.embed), d_head(fx.head);

    // 3a) Non-Apple10 fail-closed check (override=1 with is_apple10=false -> disabled, 0 extra VRAM)
    {
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake_a9);
        md::df2_a10_set_override(0);
        md::df2_kv_fp16_set_override(0);

        md::metal_df2_solo_par_set_override(1);
        expect(!md::metal_df2_solo_par_enabled(),
               "non-Apple10: metal_df2_solo_par_enabled must stay false with override=1");

        p::DFlash2Drafter d0, d1;
        std::string err;
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
        opt.target_n_layer = 8;
        md::metal_df2_solo_par_set_override(0);
        expect(d0.load(fx.dir.string(), 0, err, opt), "non-Apple10 load(off) failed");
        md::metal_df2_solo_par_set_override(1);
        expect(d1.load(fx.dir.string(), 0, err, opt), "non-Apple10 load(on) failed");
        expect(d1.vram_bytes() == d0.vram_bytes(),
               "non-Apple10: STRATA_METAL_DF2_SOLO_PAR=1 must allocate 0 extra VRAM");
    }

    // 3b) --no-metal-optimize fail-closed check on Apple10 topology
    md::MetalHwTopo topo_a10 = md::hw_topo();
    if (!is_a10) {
        topo_a10.is_apple10 = true;
        md::set_hw_topo_override_for_test(&topo_a10);
        md::set_metal_autotune_override_for_test(0);
        md::df2_a10_set_override(0);
        md::df2_kv_fp16_set_override(1);
    } else {
        md::set_hw_topo_override_for_test(nullptr);
        md::df2_a10_set_override(1);
        md::df2_splitk_set_override(1);
        md::df2_kv_fp16_set_override(1);
    }
    md::metal_df2_solo_par_set_override(1);
    g::metal::set_optimize(false);
    expect(!md::metal_df2_solo_par_enabled(),
           "Apple10 with optimize=false: metal_df2_solo_par_enabled must stay false");
    g::metal::set_optimize(true);
    expect(md::metal_df2_solo_par_enabled(),
           "Apple10 with optimize=true + override=1: metal_df2_solo_par_enabled must be true");

    // 4) 5-layer Q8_0 E2E parity + 3x ICB replay + exact VRAM + barrier delta (>= 8/rd)
    auto load_5l = [&](p::DFlash2Drafter& d, bool solo_par, std::string& err) -> bool {
        md::metal_df2_solo_par_set_override(solo_par ? 1 : 0);
        p::DFlash2Drafter::LoadOptions opt;
        opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
        opt.target_n_layer = 8;
        if (!d.load(fx.dir.string(), 0, err, opt)) return false;
        if (!d.bind_device_embed(d_embed.ptr, 0u, fx.V, err)) return false;
        if (!d.bind_head(d_head.ptr, 0u, fx.V, {}, err)) return false;
        return true;
    };

    struct SoloParStats {
        uint64_t vram = 0;
        uint64_t direct_barriers_n4 = 0;
        uint64_t direct_barriers_n2 = 0;
        uint64_t icb_barriers_n4 = 0;
        uint64_t icb_dispatches_n4 = 0;
        std::vector<int32_t> tok_n4, tok_n2, tok_icb[3];
        std::vector<float> prob_n4, prob_n2, prob_icb[3];
        std::vector<float> fn_n4, fn_n2, fn_icb[3];
    };

    auto run_5l_eval = [&](p::DFlash2Drafter& d, bool solo_par, SoloParStats& out, const char* tag) -> bool {
        md::metal_df2_solo_par_set_override(solo_par ? 1 : 0);
        std::string err;
        out.vram = d.vram_bytes();
        out.tok_n4.resize(size_t(fx.B - 1));
        out.prob_n4.resize(size_t(fx.B - 1));
        out.tok_n2.resize(size_t(fx.B - 1));
        out.prob_n2.resize(size_t(fx.B - 1));

        // Direct path (graphs OFF): warmup + measure n_new=4 and n_new=2
        d.set_graphs_enabled(false);
        d.reset();
        if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) {
            std::printf("FAIL %s context: %s\n", tag, err.c_str());
            return false;
        }
        // Warmup once so lazy pipelines/scratch are initialized before measuring prof_counts().
        if (!d.draft(d_taps_4.as<float>(), 4, n_ctx, 5, out.tok_n4.data(), out.prob_n4.data(), err)) {
            std::printf("FAIL %s warmup direct n4: %s\n", tag, err.c_str());
            return false;
        }
        auto p0 = g::metal::prof_counts();
        if (!d.draft(d_taps_4.as<float>(), 4, n_ctx, 5, out.tok_n4.data(), out.prob_n4.data(), err)) {
            std::printf("FAIL %s direct n4: %s\n", tag, err.c_str());
            return false;
        }
        auto p1 = g::metal::prof_counts();
        out.direct_barriers_n4 = p1.barriers - p0.barriers;
        if (!d.debug_final_hidden(out.fn_n4, err)) return false;

        p0 = g::metal::prof_counts();
        if (!d.draft(d_taps_2.as<float>(), 2, n_ctx, 5, out.tok_n2.data(), out.prob_n2.data(), err)) {
            std::printf("FAIL %s direct n2: %s\n", tag, err.c_str());
            return false;
        }
        p1 = g::metal::prof_counts();
        out.direct_barriers_n2 = p1.barriers - p0.barriers;
        if (!d.debug_final_hidden(out.fn_n2, err)) return false;

        // ICB Graph path (graphs ON): capture + 3x replay
        d.set_graphs_enabled(true);
        d.reset();
        if (!d.context(d_taps_ctx.as<float>(), n_ctx, 0, err)) return false;
        std::vector<int32_t> cap_tok(size_t(fx.B - 1));
        std::vector<float> cap_prob(size_t(fx.B - 1));
        if (!d.draft(d_taps_4.as<float>(), 4, n_ctx, 5, cap_tok.data(), cap_prob.data(), err)) {
            std::printf("FAIL %s capture n4: %s\n", tag, err.c_str());
            return false;
        }
        for (int rep = 0; rep < 3; ++rep) {
            out.tok_icb[rep].resize(size_t(fx.B - 1));
            out.prob_icb[rep].resize(size_t(fx.B - 1));
            const auto c0 = g::metal::prof_counts();
            if (!d.draft(d_taps_4.as<float>(), 4, n_ctx, 5, out.tok_icb[rep].data(), out.prob_icb[rep].data(), err)) {
                std::printf("FAIL %s icb rep%d: %s\n", tag, rep, err.c_str());
                return false;
            }
            const auto c1 = g::metal::prof_counts();
            if (rep == 0) {
                out.icb_barriers_n4 = c1.barriers - c0.barriers;
                out.icb_dispatches_n4 = c1.dispatches - c0.dispatches;
            }
            if (!d.debug_final_hidden(out.fn_icb[rep], err)) return false;
        }
        return true;
    };

    uint64_t observed_direct_delta_n4 = 0;
    uint64_t observed_direct_delta_n2 = 0;
    uint64_t observed_icb_delta_n4 = 0;
    {
        p::DFlash2Drafter d_off, d_on;
        std::string err;
        SoloParStats st_off{}, st_on{};
        if (!load_5l(d_off, false, err) || !load_5l(d_on, true, err)) {
            std::printf("FAIL df2_solo_par 5L load: %s\n", err.c_str());
            return 1;
        }
        const uint64_t expect_kv_par_bytes =
            uint64_t(fx.L) * 2ULL * uint64_t(p::DFlash2Drafter::kLandingRows) *
            uint64_t(fx.NKV * fx.HD) * sizeof(float);
        if (d_on.vram_bytes() - d_off.vram_bytes() != expect_kv_par_bytes) {
            std::printf("FAIL df2_solo_par 5L VRAM delta: got=%llu expect=%llu\n",
                        (unsigned long long)(d_on.vram_bytes() - d_off.vram_bytes()),
                        (unsigned long long)expect_kv_par_bytes);
            ++bad;
        }

        if (!run_5l_eval(d_off, false, st_off, "solo_par_off") ||
            !run_5l_eval(d_on, true, st_on, "solo_par_on")) {
            return 1;
        }

        // Exact token / prob / hidden parity (n_new=4 direct, n_new=2 direct, and 3x ICB replay)
        expect(st_on.tok_n4 == st_off.tok_n4, "5L direct n4 tokens mismatch");
        expect(st_on.tok_n2 == st_off.tok_n2, "5L direct n2 tokens mismatch");
        bad += compare_rel(st_on.prob_n4, st_off.prob_n4, 1e-4f, "solo_par_5L_prob_n4");
        bad += compare_rel(st_on.prob_n2, st_off.prob_n2, 1e-4f, "solo_par_5L_prob_n2");
        bad += compare_cos_rmse(st_on.fn_n4, st_off.fn_n4, 0.99999, 1e-3, "solo_par_5L_fn_n4");
        bad += compare_cos_rmse(st_on.fn_n2, st_off.fn_n2, 0.99999, 1e-3, "solo_par_5L_fn_n2");
        for (int rep = 0; rep < 3; ++rep) {
            expect(st_on.tok_icb[rep] == st_off.tok_icb[0], "5L ICB replay tokens mismatch vs OFF");
            bad += compare_rel(st_on.prob_icb[rep], st_off.prob_icb[0], 1e-4f, "solo_par_5L_icb_prob");
            if (rep > 0) {
                expect(st_on.tok_icb[rep] == st_on.tok_icb[0], "5L ICB replay tokens not deterministic");
                expect(std::memcmp(st_on.prob_icb[rep].data(), st_on.prob_icb[0].data(),
                                   st_on.prob_icb[0].size() * sizeof(float)) == 0,
                       "5L ICB replay probs not bitwise identical");
                expect(std::memcmp(st_on.fn_icb[rep].data(), st_on.fn_icb[0].data(),
                                   st_on.fn_icb[0].size() * sizeof(float)) == 0,
                       "5L ICB replay fn not bitwise identical");
            }
        }

        if (g::metal::prof_level() > 0) {
            observed_direct_delta_n4 = (st_off.direct_barriers_n4 > st_on.direct_barriers_n4)
                                           ? (st_off.direct_barriers_n4 - st_on.direct_barriers_n4)
                                           : 0;
            observed_direct_delta_n2 = (st_off.direct_barriers_n2 > st_on.direct_barriers_n2)
                                           ? (st_off.direct_barriers_n2 - st_on.direct_barriers_n2)
                                           : 0;
            observed_icb_delta_n4 = (st_off.icb_barriers_n4 > st_on.icb_barriers_n4)
                                        ? (st_off.icb_barriers_n4 - st_on.icb_barriers_n4)
                                        : 0;
            if (observed_direct_delta_n4 < 8) {
                std::printf("FAIL df2_solo_par 5L direct n4 barriers: off=%llu on=%llu (delta=%llu < 8)\n",
                            (unsigned long long)st_off.direct_barriers_n4,
                            (unsigned long long)st_on.direct_barriers_n4,
                            (unsigned long long)observed_direct_delta_n4);
                ++bad;
            }
            if (observed_direct_delta_n2 < 8) {
                std::printf("FAIL df2_solo_par 5L direct n2 barriers: off=%llu on=%llu (delta=%llu < 8)\n",
                            (unsigned long long)st_off.direct_barriers_n2,
                            (unsigned long long)st_on.direct_barriers_n2,
                            (unsigned long long)observed_direct_delta_n2);
                ++bad;
            }
            if (observed_icb_delta_n4 < 8) {
                std::printf("FAIL df2_solo_par 5L ICB n4 barriers: off=%llu on=%llu (delta=%llu < 8)\n",
                            (unsigned long long)st_off.icb_barriers_n4,
                            (unsigned long long)st_on.icb_barriers_n4,
                            (unsigned long long)observed_icb_delta_n4);
                ++bad;
            }

            // RuntimeModeKey graph invalidation check: hot-toggle SOLO_PAR 1 -> 0 -> 1 on d_on
            md::metal_df2_solo_par_set_override(0);
            std::vector<int32_t> ht_tok(size_t(fx.B - 1));
            std::vector<float> ht_prob(size_t(fx.B - 1));
            expect(d_on.draft(d_taps_4.as<float>(), 4, n_ctx, 5, ht_tok.data(), ht_prob.data(), err),
                   "hot-toggle 1->0 capture failed");
            auto h0 = g::metal::prof_counts();
            expect(d_on.draft(d_taps_4.as<float>(), 4, n_ctx, 5, ht_tok.data(), ht_prob.data(), err),
                   "hot-toggle 1->0 replay failed");
            auto h1 = g::metal::prof_counts();
            const uint64_t ht_off_b = h1.barriers - h0.barriers;
            expect(ht_off_b == st_off.icb_barriers_n4,
                   "hot-toggle 1->0 ICB barrier count must match OFF baseline");

            md::metal_df2_solo_par_set_override(1);
            expect(d_on.draft(d_taps_4.as<float>(), 4, n_ctx, 5, ht_tok.data(), ht_prob.data(), err),
                   "hot-toggle 0->1 capture failed");
            h0 = g::metal::prof_counts();
            expect(d_on.draft(d_taps_4.as<float>(), 4, n_ctx, 5, ht_tok.data(), ht_prob.data(), err),
                   "hot-toggle 0->1 replay failed");
            h1 = g::metal::prof_counts();
            const uint64_t ht_on_b = h1.barriers - h0.barriers;
            expect(ht_on_b == st_on.icb_barriers_n4,
                   "hot-toggle 0->1 ICB barrier count must restore ON reduction");
        }
    }

    // 5) 5-layer Q8_0 + TileQ6K_N8 head E2E parity + 3x ICB + FP16 head reuse check
    uint64_t q6_icb_b_off = 0, q6_icb_b_on = 0, q6_icb_d_off = 0, q6_icb_d_on = 0;
    {
        setenv("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8", "1", 1);
        const int q6_n = is_a10 ? 2048 : 512;
        SynthDf2Fixture fx_q6(rng, /*nh=*/8, /*nkv=*/2, /*num_layers=*/5, /*vocab=*/4096, /*hidden=*/q6_n);
        const int tap_n6 = 2 * fx_q6.N;
        const auto h_taps_ctx6 = rand_vec(size_t(n_ctx) * size_t(tap_n6), rng, -0.4f, 0.4f);
        const auto h_taps_4_6 = rand_vec(size_t(4) * size_t(tap_n6), rng, -0.4f, 0.4f);
        Buffer d_taps_ctx6(h_taps_ctx6), d_taps_4_6(h_taps_4_6);
        Buffer d_embed6(fx_q6.embed);

        ggml_quantize_init(GGML_TYPE_Q6_K);
        const size_t q6_row_b = size_t(fx_q6.N / 256) * 210u;
        std::vector<uint8_t> h_head_q6(size_t(fx_q6.V) * q6_row_b);
        std::vector<float> imat(size_t(fx_q6.N), 1.0f);
        ggml_quantize_chunk(GGML_TYPE_Q6_K, fx_q6.head.data(), h_head_q6.data(),
                            0, fx_q6.V, fx_q6.N, imat.data());
        Buffer d_head_q6(h_head_q6.size());
        d_head_q6.put(h_head_q6.data(), h_head_q6.size());

        std::vector<int32_t> draft_vocab(size_t(fx_q6.V));
        for (int i = 0; i < fx_q6.V; ++i) draft_vocab[size_t(i)] = i;

        auto run_q6 = [&](bool solo_par, std::vector<int32_t>& tok_out, std::vector<float>& prob_out,
                          std::vector<float>& fn_out, uint64_t& icb_b, uint64_t& icb_d,
                          const char* tag) -> bool {
            md::metal_df2_solo_par_set_override(solo_par ? 1 : 0);
            p::DFlash2Drafter d;
            std::string err;
            p::DFlash2Drafter::LoadOptions opt;
            opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
            opt.target_n_layer = 8;
            if (!d.load(fx_q6.dir.string(), 0, err, opt)) {
                std::printf("FAIL %s load: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.bind_device_embed(d_embed6.ptr, 0u, fx_q6.V, err)) {
                std::printf("FAIL %s embed: %s\n", tag, err.c_str());
                return false;
            }
            if (!d.bind_head(d_head_q6.ptr, 14u, fx_q6.V, draft_vocab, err)) {
                std::printf("FAIL %s head: %s\n", tag, err.c_str());
                return false;
            }
            d.set_graphs_enabled(true);
            d.reset();
            if (!d.context(d_taps_ctx6.as<float>(), n_ctx, 0, err)) {
                std::printf("FAIL %s ctx: %s\n", tag, err.c_str());
                return false;
            }
            std::vector<int32_t> t0(size_t(fx_q6.B - 1));
            std::vector<float> p0v(size_t(fx_q6.B - 1));
            if (!d.draft(d_taps_4_6.as<float>(), 4, n_ctx, 5, t0.data(), p0v.data(), err)) {
                std::printf("FAIL %s capture: %s\n", tag, err.c_str());
                return false;
            }
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<int32_t> tr(size_t(fx_q6.B - 1));
                std::vector<float> pr(size_t(fx_q6.B - 1));
                const auto c0 = g::metal::prof_counts();
                if (!d.draft(d_taps_4_6.as<float>(), 4, n_ctx, 5, tr.data(), pr.data(), err)) {
                    std::printf("FAIL %s icb rep%d: %s\n", tag, rep, err.c_str());
                    return false;
                }
                const auto c1 = g::metal::prof_counts();
                std::vector<float> fnr;
                if (!d.debug_final_hidden(fnr, err)) return false;
                if (rep == 0) {
                    icb_b = c1.barriers - c0.barriers;
                    icb_d = c1.dispatches - c0.dispatches;
                    tok_out = std::move(tr);
                    prob_out = std::move(pr);
                    fn_out = std::move(fnr);
                } else {
                    if (tr != tok_out ||
                        std::memcmp(pr.data(), prob_out.data(), prob_out.size() * sizeof(float)) != 0 ||
                        std::memcmp(fnr.data(), fn_out.data(), fn_out.size() * sizeof(float)) != 0) {
                        std::printf("FAIL %s icb rep%d not bitwise identical to rep0\n", tag, rep);
                        return false;
                    }
                }
            }
            return true;
        };

        std::vector<int32_t> tok0, tok1;
        std::vector<float> prob0, prob1, fn0, fn1;
        if (!run_q6(false, tok0, prob0, fn0, q6_icb_b_off, q6_icb_d_off, "solo_par_q6_off") ||
            !run_q6(true, tok1, prob1, fn1, q6_icb_b_on, q6_icb_d_on, "solo_par_q6_on")) {
            return 1;
        }
        expect(tok1 == tok0, "5L TileQ6K_N8 tokens mismatch");
        // On Apple10 (N=2048), OFF runs sk=2 Split-K while ON runs sk=1 direct across 5 layers;
        // match q8_conv_vec_prob_solo's 5e-3f softmax prob tolerance while keeping 1e-4f strict on non-Apple10.
        bad += compare_rel(prob1, prob0, is_a10 ? 5e-3f : 1e-4f, "solo_par_q6_prob");
        bad += compare_cos_rmse(fn1, fn0, 0.99999, 1e-3, "solo_par_q6_fn");
        if (g::metal::prof_level() > 0) {
            const uint64_t q6_b_delta = (q6_icb_b_off > q6_icb_b_on) ? (q6_icb_b_off - q6_icb_b_on) : 0;
            const uint64_t q6_d_delta = (q6_icb_d_off > q6_icb_d_on) ? (q6_icb_d_off - q6_icb_d_on) : 0;
            const uint64_t min_b_delta = is_a10 ? 9u : 8u;
            if (q6_b_delta < min_b_delta) {
                std::printf("FAIL df2_solo_par 5L TileQ6K_N8 ICB barriers: off=%llu on=%llu (delta=%llu < %llu)\n",
                            (unsigned long long)q6_icb_b_off, (unsigned long long)q6_icb_b_on,
                            (unsigned long long)q6_b_delta, (unsigned long long)min_b_delta);
                ++bad;
            }
            if (is_a10 && q6_d_delta < 1u) {
                std::printf("FAIL df2_solo_par 5L TileQ6K_N8 ICB dispatches: off=%llu on=%llu (expected >=1 fewer)\n",
                            (unsigned long long)q6_icb_d_off, (unsigned long long)q6_icb_d_on);
                ++bad;
            }
        }
        if (is_a10) {
            expect(md::df2_a10_tile_arrive_all_zero(), "Apple10 tile_arrive counters must be 0 after solo_par");
        }
    }

    std::printf("df2_solo_par (5L Q8_0 + TileQ6K_N8 + 3x ICB + hot-toggle; barriers_delta direct_n4=-%llu direct_n2=-%llu icb_n4=-%llu q6_icb=-%llu q6_disp=%llu->%llu prof=%d): %s\n",
                (unsigned long long)observed_direct_delta_n4,
                (unsigned long long)observed_direct_delta_n2,
                (unsigned long long)observed_icb_delta_n4,
                (unsigned long long)((q6_icb_b_off > q6_icb_b_on) ? (q6_icb_b_off - q6_icb_b_on) : 0),
                (unsigned long long)q6_icb_d_off,
                (unsigned long long)q6_icb_d_on,
                g::metal::prof_level(),
                bad ? "FAIL" : "OK");
    return bad;
}

void run_bench_df2_opt(g::Stream s, std::mt19937& rng, bool is_a10) {
    ResetOverrides guard;
    if (g::metal::prof_level() != 0) {
        std::printf("WARNING --bench-df2-opt: PROF=%d detected (set PROF=0 for accurate timing)\n",
                    g::metal::prof_level());
    }
    constexpr int kWarmup = 20;
    constexpr int kIters = 200;

    auto time_ms_per_rd = [&](auto&& fn) -> double {
        for (int w = 0; w < kWarmup; ++w) fn();
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) fn();
        ck(g::stream_synchronize(s));
        const double total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return total_ms / double(kIters);
    };

    std::printf("\n================================================================================\n");
    std::printf("  Apple10 DF2 Attn MPP + Fast Tree16 Select Bench (PROF=%d, warmup=%d, iters=%d, A10=%d)\n",
                g::metal::prof_level(), kWarmup, kIters, int(is_a10));
    std::printf("================================================================================\n");

    double attn_h16_base = 0.0, attn_h16_cand = 0.0;
    double attn_h32_base = 0.0, attn_h32_cand = 0.0;
    double sel_bf16_base = 0.0, sel_bf16_cand = 0.0;
    double sel_q4_base = 0.0, sel_q4_cand = 0.0;

    // 1) Solo FP16 KV attention MPP (5 layers x S=2048, B=8):
    //    both (n_heads=16, n_kv=2, gqa=8, q_tiles=2) and (n_heads=32, n_kv=8, gqa=4, q_tiles=1)
    if (is_a10) {
        auto bench_attn_shape = [&](int kHeads, int kKv, double& out_base, double& out_cand) {
            constexpr int kLayers = 5, kRing = 2064, kWin = 2048, kHd = 128, kBlk = 8;
            const int q_tiles = (kHeads / kKv) / 4;
            const int n_tiles = kKv * q_tiles;
            const size_t q_el = size_t(kBlk) * size_t(kHeads) * size_t(kHd);
            const size_t kv_ring_el = size_t(kKv) * size_t(kRing) * size_t(kHd);
            const size_t kv_blk_el = size_t(kBlk) * size_t(kKv) * size_t(kHd);
            const size_t part_el = 33u * size_t(n_tiles) * 32u * 130u;

            Buffer d_q(rand_vec(q_el, rng, -1.0f, 1.0f));
            Buffer d_kblk(rand_vec(kv_blk_el, rng, -1.0f, 1.0f));
            Buffer d_vblk(rand_vec(kv_blk_el, rng, -1.0f, 1.0f));
            Buffer d_part(part_el * sizeof(float));
            const int32_t s_pos = 2048;
            Buffer d_s(sizeof(s_pos));
            d_s.put(&s_pos, sizeof(s_pos));

            std::vector<std::unique_ptr<Buffer>> krings, vrings;
            std::vector<uint16_t> init_kv(kv_ring_el, ggml_fp32_to_fp16(0.25f));
            for (int l = 0; l < kLayers; ++l) {
                krings.push_back(std::make_unique<Buffer>(kv_ring_el * sizeof(uint16_t)));
                vrings.push_back(std::make_unique<Buffer>(kv_ring_el * sizeof(uint16_t)));
                krings.back()->put(init_kv.data(), init_kv.size() * sizeof(uint16_t));
                vrings.back()->put(init_kv.data(), init_kv.size() * sizeof(uint16_t));
            }

            out_base = time_ms_per_rd([&] {
                for (int l = 0; l < kLayers; ++l) {
                    md::df2_test_attn_part_f16_ref(
                        d_q.as<float>(), krings[size_t(l)]->ptr, vrings[size_t(l)]->ptr,
                        d_kblk.as<float>(), d_vblk.as<float>(), d_s.as<int32_t>(),
                        nullptr, nullptr, nullptr, nullptr, d_part.as<float>(),
                        kRing, kWin, kHeads, kKv, kBlk, 1, 0, s);
                }
            });
            out_cand = time_ms_per_rd([&] {
                for (int l = 0; l < kLayers; ++l) {
                    if (!md::df2_test_attn_part_f16_mpp(
                            d_q.as<float>(), krings[size_t(l)]->ptr, vrings[size_t(l)]->ptr,
                            d_kblk.as<float>(), d_vblk.as<float>(), d_s.as<int32_t>(),
                            nullptr, nullptr, nullptr, nullptr, d_part.as<float>(),
                            kRing, kWin, kHeads, kKv, kBlk, 1, 0, s)) {
                        throw std::runtime_error("bench-df2-opt: df2_attn_part_f16_mpp failed");
                    }
                }
            });
        };
        bench_attn_shape(16, 2, attn_h16_base, attn_h16_cand);
        bench_attn_shape(32, 8, attn_h32_base, attn_h32_cand);
    } else {
        std::printf("[attn_mpp] SKIP (non-Apple10)\n");
    }

    // 2) Tree16 candidate selector (realistic V=16384, rank=256, rows=7, target_nodes=12, W=3)
    {
        constexpr int kV = 16384, kRank = 256, kRows = 7, kTopK = 16;
        auto h_hp = rand_vec(size_t(kRows) * size_t(kRank), rng, -0.5f, 0.5f);
        auto h_unary = rand_vec(size_t(kRows) * size_t(kTopK), rng, -3.0f, 3.0f);
        std::vector<int32_t> h_tok(size_t(kRows) * size_t(kTopK));
        std::uniform_int_distribution<int> vdist(0, kV - 1);
        for (auto& t : h_tok) t = vdist(rng);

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
        const int32_t anchor = 123;
        Buffer d_anc(sizeof(anchor));
        d_anc.put(&anchor, sizeof(anchor));
        Buffer d_ot(16u * sizeof(int32_t)), d_op(16u * sizeof(float)), d_tr(sizeof(p::PolyTreeSpec16));

        sel_bf16_base = time_ms_per_rd([&] {
            md::dispatch_df2_select_tree16_test(
                false, d_hp.as<float>(), d_unary.as<float>(), d_tok.as<int32_t>(),
                d_pred_bf16.ptr, d_succ_bf16.ptr, d_anc.as<int32_t>(),
                d_ot.as<int32_t>(), d_op.as<float>(), d_tr.as<p::PolyTreeSpec16>(),
                kV, kRank, kRows, 3, 12, 1.0f, 0.0f, 1.0f, 0.96f, s);
        });
        sel_bf16_cand = time_ms_per_rd([&] {
            md::dispatch_df2_select_tree16_fast_test(
                false, d_hp.as<float>(), d_unary.as<float>(), d_tok.as<int32_t>(),
                d_pred_bf16.ptr, d_succ_bf16.ptr, d_anc.as<int32_t>(),
                d_ot.as<int32_t>(), d_op.as<float>(), d_tr.as<p::PolyTreeSpec16>(),
                kV, kRank, kRows, 3, 12, 1.0f, 0.0f, 1.0f, 0.96f, s);
        });
        sel_q4_base = time_ms_per_rd([&] {
            md::dispatch_df2_select_tree16_test(
                true, d_hp.as<float>(), d_unary.as<float>(), d_tok.as<int32_t>(),
                d_pred_q4.ptr, d_succ_q4.ptr, d_anc.as<int32_t>(),
                d_ot.as<int32_t>(), d_op.as<float>(), d_tr.as<p::PolyTreeSpec16>(),
                kV, kRank, kRows, 3, 12, 1.0f, 0.0f, 1.0f, 0.96f, s);
        });
        sel_q4_cand = time_ms_per_rd([&] {
            md::dispatch_df2_select_tree16_fast_test(
                true, d_hp.as<float>(), d_unary.as<float>(), d_tok.as<int32_t>(),
                d_pred_q4.ptr, d_succ_q4.ptr, d_anc.as<int32_t>(),
                d_ot.as<int32_t>(), d_op.as<float>(), d_tr.as<p::PolyTreeSpec16>(),
                kV, kRank, kRows, 3, 12, 1.0f, 0.0f, 1.0f, 0.96f, s);
        });
    }

    auto print_row = [](const char* label, double base_ms, double cand_ms) {
        const double delta = cand_ms - base_ms;
        const double speedup = (cand_ms > 0.0) ? (base_ms / cand_ms) : 0.0;
        std::printf("  %-32s %9.4f %9.4f %+10.4f %8.2fx\n",
                    label, base_ms, cand_ms, delta, speedup);
    };

    std::printf("\n[Summary Table (ms/rd)]\n");
    std::printf("  %-32s %9s %9s %10s %9s\n",
                "Kernel", "Base_ms", "Cand_ms", "Delta_ms", "Speedup");
    std::printf("  ----------------------------------------------------------------------------\n");
    if (is_a10) {
        print_row("1a. attn_mpp (5L H16/KV2 S2048)", attn_h16_base, attn_h16_cand);
        print_row("1b. attn_mpp (5L H32/KV8 S2048)", attn_h32_base, attn_h32_cand);
    }
    print_row("2a. select_fast (bf16 N12)",     sel_bf16_base, sel_bf16_cand);
    print_row("2b. select_fast (q4 N12)",       sel_q4_base,   sel_q4_cand);
    std::printf("================================================================================\n\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_df2_opt = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench-df2-opt") bench_df2_opt = true;
    }
    if (!bench_df2_opt) {
        // Enable profiling counters BEFORE first Metal runtime initialization so prof_counts()
        // verifies per-round barrier and dispatch reductions across Direct + ICB paths.
        setenv("STRATA_METAL_PROF", "1", 0);
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::df2_is_apple10();
    std::mt19937 rng(0xDF2A10u);

    int bad = 0;
    bad += test_policy_and_zero_vram(is_a10);
    bad += test_df2_gemm_q8_mma32_and_policy(s, rng);
    bad += test_fp16_producers_parity(s, rng);
    bad += test_conv_vec_parity(s, rng);
    bad += test_synthetic_drafter_e2e(rng, is_a10);
    bad += test_apple10_gemms(s, rng, is_a10);
    bad += test_df2_opt_attn_mpp_parity(s, rng, is_a10);
    bad += test_df2_opt_select_fast_parity(s, rng);
    bad += test_df2_solo_par(rng, is_a10);

    if (bad == 0 && bench_df2_opt) {
        run_bench_df2_opt(s, rng, is_a10);
    }

    ck(g::stream_destroy(s));
    std::printf("poly_df2_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
