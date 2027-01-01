// metal/poly_tests/gr_mpp_i8_parity.cpp - Unit parity and policy/zero-VRAM checks
// for Apple10 Metal 4 prefill Gated Residual acceleration
// (STRATA_METAL_PREFILL_A10_GR, STRATA_METAL_GR_PREFILL_I8, STRATA_METAL_GR_PREFILL_I8_V2):
//  1) Policy & zero-VRAM gates (PREFILL_A10=0, PREFILL_A10_GR=0/1, GR_PREFILL_I8=0/1, V2=0/1, non-Apple10, optimize=false).
//  2) Compile-check & occupancy check all 18 gr_mpp_i8.metal pipelines (works on Apple9 & Apple10).
//  3) Live GPU parity for 1-TG-per-row 4-stream norm_half_4s & write_norm_half_4s vs legacy q4_gr_*norm_half.
//  4) Dual-output norm_half_4s_i8 bit-exactness + DenseI8XCache hit/miss/one-shot/invalidation/DqStore release & capture pin.
//  5) Live GPU parity for Step A (split_silu_h, silu_h), Step B (dequant_q8_0_to_half), and full
//     metal_gr_mpp_up_gate_mean (FP16, INT8 V1, INT8 V2) vs FP64 CPU reference & legacy GPU path.
#include "test_utils.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

constexpr const char* kSafePipelines[] = {
    "poly_a10_gr_norm_half_4s",
    "poly_a10_gr_norm_half_4s_xn",
    "poly_a10_gr_write_norm_half_4s",
    "poly_a10_gr_write_norm_half_4s_xn",
    "poly_a10_gr_split_silu_h",
    "poly_a10_gr_silu_h",
    "poly_a10_dequant_q8_0_to_half",
};

constexpr const char* kI8SafePipelines[] = {
    "poly_a10_gr_norm_half_4s_i8",
    "poly_a10_gr_norm_half_4s_i8_xn",
    "poly_a10_gr_write_norm_half_4s_i8",
    "poly_a10_gr_write_norm_half_4s_i8_xn",
    "poly_a10_gr_norm_half_4s_i8_inj_raw",
    "poly_a10_gr_norm_half_4s_i8_inj_raw_xn",
    "poly_a10_gr_write_norm_half_4s_i8_inj_raw",
    "poly_a10_gr_write_norm_half_4s_i8_inj_raw_xn",
    "poly_a10_gr_norm_half_4s_i8_inj_k8",
    "poly_a10_gr_norm_half_4s_i8_inj_k8_xn",
    "poly_a10_gr_write_norm_half_4s_i8_inj_k8",
    "poly_a10_gr_write_norm_half_4s_i8_inj_k8_xn",
    "poly_a10_gr_write_norm_half_4s_i8_combine",
    "poly_a10_gr_write_norm_half_4s_i8_combine_xn",
    "poly_a10_gr_write_norm_half_4s_i8_combine_inj_raw",
    "poly_a10_gr_write_norm_half_4s_i8_combine_inj_raw_xn",
    "poly_a10_gr_write_norm_half_4s_i8_combine_inj_k8",
    "poly_a10_gr_write_norm_half_4s_i8_combine_inj_k8_xn",
    "poly_a10_shexp_gate_sig_f32",
    "poly_a10_moe_combine_f16_sg",
    "poly_a10_gr_split_silu_i8_k256",
    "poly_a10_gr_silu_i8_k256",
    "poly_a10_dequant_q8_0_to_i8_k256",
    "poly_a10_dequant_q8_0_k8_to_i8_k256",
};

struct HalfToI8ArgsHost {
    const void* p[3]{};
    int32_t rows = 0;
    int32_t cols = 0;
};
static_assert(sizeof(HalfToI8ArgsHost) == 32);

void dispatch_poly_half_to_i8_row(const void* src_h, void* dst_i8, void* dst_s, int rows, int cols, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_half_to_i8_row", err, /*fast_math=*/false);
    if (!pipe) {
        std::fprintf(stderr, "FATAL: poly_half_to_i8_row compile failed: %s\n", err.c_str());
        std::exit(1);
    }
    HalfToI8ArgsHost a{};
    a.p[0] = src_h;
    a.p[1] = dst_i8;
    a.p[2] = dst_s;
    a.rows = rows;
    a.cols = cols;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {2ULL * size_t(rows) * size_t(cols), size_t(rows) * size_t(cols), 4ULL * size_t(rows)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(rows), 1u, 1u}, {256u, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct ErrStats {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    double cos = 1.0;
    size_t non_finite = 0;
    bool finite = true;
};

ErrStats eval_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats r;
    if (got.size() != ref.size()) {
        r.finite = false;
        r.non_finite = 1;
        r.cos = 0.0;
        r.max_abs = std::numeric_limits<float>::infinity();
        r.rel_err = std::numeric_limits<float>::infinity();
        return r;
    }
    double sq_diff = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++r.non_finite;
            r.finite = false;
            continue;
        }
        const double g_v = double(got[i]);
        const double r_v = double(ref[i]);
        const double d = g_v - r_v;
        sq_diff += d * d;
        sq_ref += r_v * r_v;
        sq_got += g_v * g_v;
        dot += g_v * r_v;
        r.max_abs = std::max(r.max_abs, std::fabs(float(d)));
    }
    if (!r.finite) {
        r.cos = 0.0;
        r.max_abs = std::numeric_limits<float>::infinity();
        r.rel_err = std::numeric_limits<float>::infinity();
        return r;
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
    const double denom = std::sqrt(sq_got) * std::sqrt(sq_ref);
    r.cos = (denom > 1e-24) ? (dot / denom) : ((sq_diff == 0.0) ? 1.0 : 0.0);
    return r;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct WeightQ8 {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
};

WeightQ8 make_q8_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.12f) {
    WeightQ8 w;
    const size_t total = size_t(n_out) * size_t(n_in);
    auto src = rand_vec(total, rng, scale);
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t rb = q::row_bytes(8, n_in);
    w.raw.resize(size_t(n_out) * rb);
    w.fp32.resize(total);
    std::vector<float> imp(size_t(n_in), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

std::vector<float> fp16_to_f32_vec(const std::vector<uint16_t>& h) {
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = ggml_fp16_to_fp32(h[i]);
    return out;
}

// 1) Startup policy & zero-VRAM checks (runs BEFORE any overrides or pipeline compile checks).
int test_policy_and_zero_vram(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const auto td = md::metal_tier_defaults_now();
    const int env_master = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10");
    const int env_gr = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GR");
    const int env_gr_i8 = md::parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8");
    const int env_gr_i8_v2 = md::parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8_V2");
    const bool expect_master = is_a10 && ((env_master >= 0) ? (env_master != 0) : td.prefill_a10);
    const bool expect_gr = has_m4 && expect_master && (env_gr < 0 ? true : (env_gr != 0));
    const bool expect_gr_f16 = has_m4 && (expect_master || td.prefill_gr_f16) && (env_gr < 0 ? true : (env_gr != 0));
    const bool expect_gr_i8 = expect_gr && ((env_gr_i8 >= 0) ? (env_gr_i8 != 0) : td.gr_prefill_i8);
    const bool expect_gr_i8_v2 = expect_gr_i8 && ((env_gr_i8_v2 >= 0) ? (env_gr_i8_v2 != 0) : td.gr_prefill_i8_v2);

    const size_t alloc_before = g::metal::current_allocated_bytes();
    expect(p::metal_prefill_a10_gr_enabled() == expect_gr, "startup metal_prefill_a10_gr_enabled() mismatch");
    expect(p::metal_prefill_gr_f16_enabled() == expect_gr_f16, "startup metal_prefill_gr_f16_enabled() mismatch");
    expect(p::metal_gr_prefill_i8_enabled() == expect_gr_i8, "startup metal_gr_prefill_i8_enabled() mismatch");
    expect(p::metal_gr_prefill_i8_v2_enabled() == expect_gr_i8_v2, "startup metal_gr_prefill_i8_v2_enabled() mismatch");
    if (env_gr_i8 < 0) {
        expect(md::gr_prefill_i8_flag_on() == td.gr_prefill_i8,
               "STRATA_METAL_GR_PREFILL_I8 default must match tier default");
    }
    if (env_gr_i8_v2 < 0) {
        expect(md::gr_prefill_i8_v2_flag_on() == td.gr_prefill_i8_v2,
               "STRATA_METAL_GR_PREFILL_I8_V2 default must match tier default");
    }
    md::set_metal_autotune_override_for_test(0);
    if (env_gr_i8 < 0) expect(!md::gr_prefill_i8_flag_on(), "GR_PREFILL_I8 autotune=0 must roll back to OFF");
    if (env_gr_i8_v2 < 0) expect(!md::gr_prefill_i8_v2_flag_on(), "GR_PREFILL_I8_V2 autotune=0 must roll back to OFF");
    if (env_master < 0) {
        expect(!p::metal_prefill_a10_gr_enabled(), "PREFILL_A10_GR autotune=0 must roll back to OFF");
        expect(!p::metal_prefill_gr_f16_enabled(), "metal_prefill_gr_f16_enabled autotune=0 must roll back to OFF");
    }
    md::set_metal_autotune_override_for_test(-1);
    p::warm_gr_mpp_i8_pipelines();
    const size_t alloc_after_warm = g::metal::current_allocated_bytes();
    expect(alloc_after_warm == alloc_before, "warm_gr_mpp_i8_pipelines() must allocate 0 persistent GPU bytes");

    // PREFILL_A10=0 must disable GR, GR_PREFILL_I8, and GR_PREFILL_I8_V2 even if overrides are 1.
    md::set_prefill_a10_for_test(0, 0, false);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(!p::metal_prefill_a10_gr_enabled(), "PREFILL_A10=0 must disable metal_prefill_a10_gr_enabled()");
    expect(!p::metal_gr_prefill_i8_enabled(), "PREFILL_A10=0 must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "PREFILL_A10=0 must disable metal_gr_prefill_i8_v2_enabled()");

    // PREFILL_A10=1 + PREFILL_A10_GR=0 must fall back cleanly & disable GR_PREFILL_I8 and GR_PREFILL_I8_V2.
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/true);
    p::metal_prefill_a10_gr_set_override(0);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(!p::metal_prefill_a10_gr_enabled(), "PREFILL_A10_GR=0 must disable independently");
    expect(!p::metal_gr_prefill_i8_enabled(), "PREFILL_A10_GR=0 must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "PREFILL_A10_GR=0 must disable metal_gr_prefill_i8_v2_enabled()");

    // Non-Apple10 without force_non_a10 must stay disabled even when master=1 & GR=1 & GR_PREFILL_I8=1 & V2=1.
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/false);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_prefill_a10_gr_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_prefill_a10_gr_enabled()");
    expect(p::metal_gr_prefill_i8_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_gr_prefill_i8_enabled()");
    expect(p::metal_gr_prefill_i8_v2_enabled() == (is_a10 && has_m4),
           "non-Apple10 or non-Metal4 must gate metal_gr_prefill_i8_v2_enabled()");

    // Forced on (for live Apple9 parity) must enable iff Metal 4 MPP is active, warm allocates 0 bytes, and optimize=false overrides to off.
    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/true);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_prefill_a10_gr_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 must enable" : "GR must stay disabled without Metal 4 MPP");
    expect(!p::metal_gr_prefill_i8_enabled(), "GR_PREFILL_I8=0 must disable independently");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "GR_PREFILL_I8=0 must disable GR_PREFILL_I8_V2");
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(0);
    expect(p::metal_gr_prefill_i8_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 + GR_PREFILL_I8=1 must enable"
                  : "GR_PREFILL_I8 must stay disabled without Metal 4 MPP");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "GR_PREFILL_I8_V2=0 must disable independently");
    p::metal_gr_prefill_i8_v2_set_override(1);
    expect(p::metal_gr_prefill_i8_v2_enabled() == has_m4,
           has_m4 ? "forced PREFILL_A10=1 + GR=1 + GR_PREFILL_I8=1 + V2=1 must enable"
                  : "GR_PREFILL_I8_V2 must stay disabled without Metal 4 MPP");
    const size_t alloc_before_forced_warm = g::metal::current_allocated_bytes();
    p::warm_gr_mpp_i8_pipelines();
    expect(g::metal::current_allocated_bytes() == alloc_before_forced_warm,
           "enabled warm_gr_mpp_i8_pipelines() (including i8 & i8_v2) must allocate 0 persistent GPU bytes");

    g::metal::set_optimize(false);
    expect(!p::metal_prefill_a10_gr_enabled(), "optimize=false must disable metal_prefill_a10_gr_enabled()");
    expect(!p::metal_gr_prefill_i8_enabled(), "optimize=false must disable metal_gr_prefill_i8_enabled()");
    expect(!p::metal_gr_prefill_i8_v2_enabled(), "optimize=false must disable metal_gr_prefill_i8_v2_enabled()");
    g::metal::set_optimize(true);

    // Precondition rejection guards in metal_gr_mpp_up_gate_mean (must return false cleanly).
    Buffer dummy_a(4096), dummy_b(4096), dummy_c(4096), dummy_d(4096), dummy_e(4096);
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_a.ptr, nullptr, dummy_b.ptr, dummy_c.ptr,
                                         dummy_d.ptr, dummy_e.as(), 256, 4, 256, 128, s),
           "aliasing lo_in == lo_h_scratch must return false");
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_b.ptr, nullptr, dummy_c.ptr, dummy_d.ptr,
                                         dummy_e.ptr, dummy_e.as(), 256, 4, 256, 64, s),
           "2*rows < hc_lr must return false");
    expect(!p::metal_gr_mpp_up_gate_mean(true, dummy_a.as(), dummy_b.ptr, nullptr, dummy_c.ptr, dummy_d.ptr,
                                         dummy_e.ptr, dummy_a.as(), 256, 3, 256, 128, s),
           "hc != 4 must return false");

    // Restore env defaults.
    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);
    expect(p::metal_gr_prefill_i8_v2_enabled() == expect_gr_i8_v2, "override(-1) must restore GR_PREFILL_I8_V2 default");

    // Synthetic hardware-tier policy matrix for metal_prefill_gr_f16_enabled() (strict apple9-m4-16g whitelist):
    {
        struct SynthPolicyGuard {
            ~SynthPolicyGuard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
                md::set_metal_force_m3_override_for_test(-1);
                md::set_prefill_a10_for_test(-1);
                p::metal_prefill_a10_gr_set_override(-1);
                p::metal_gr_prefill_i8_set_override(-1);
                p::metal_gr_prefill_i8_v2_set_override(-1);
                g::metal::set_optimize(true);
            }
        } spg;
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const md::MetalHwTopo m4_16g = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo m3_24g = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m4_24g = make_topo(false, 16, 10, 24);
        const md::MetalHwTopo a7_16g = make_topo(false, 13,  8, 16);
        const md::MetalHwTopo a8_24g = make_topo(false, 14, 10, 24);

        md::set_hw_topo_override_for_test(&m4_16g);
        md::set_metal_autotune_override_for_test(1);
        md::set_prefill_a10_for_test(0, 0, false);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(-1);
        p::metal_gr_prefill_i8_v2_set_override(-1);
        expect(p::metal_prefill_gr_f16_enabled() == has_m4,
               "apple9-m4-16g must enable metal_prefill_gr_f16_enabled() iff Metal4Mpp");
        expect(!p::metal_prefill_a10_gr_enabled(),
               "apple9-m4-16g must keep metal_prefill_a10_gr_enabled() false");
        expect(!p::metal_gr_prefill_i8_enabled(),
               "apple9-m4-16g must keep metal_gr_prefill_i8_enabled() false");
        expect(!p::metal_gr_prefill_i8_v2_enabled(),
               "apple9-m4-16g must keep metal_gr_prefill_i8_v2_enabled() false");

        // Rollback gates on apple9-m4-16g: AUTOTUNE=0, PREFILL_A10_GR=0, FORCE_M3=1, optimize=false.
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_prefill_gr_f16_enabled(), "apple9-m4-16g AUTOTUNE=0 must disable metal_prefill_gr_f16_enabled()");
        md::set_metal_autotune_override_for_test(1);

        p::metal_prefill_a10_gr_set_override(0);
        expect(!p::metal_prefill_gr_f16_enabled(), "PREFILL_A10_GR=0 must disable metal_prefill_gr_f16_enabled()");
        p::metal_prefill_a10_gr_set_override(1);

        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_prefill_gr_f16_enabled(), "FORCE_M3=1 must disable metal_prefill_gr_f16_enabled()");
        md::set_metal_force_m3_override_for_test(-1);

        g::metal::set_optimize(false);
        expect(!p::metal_prefill_gr_f16_enabled(), "optimize=false must disable metal_prefill_gr_f16_enabled()");
        g::metal::set_optimize(true);

        // Non-whitelisted non-Apple10 tiers must remain strictly OFF.
        for (const md::MetalHwTopo& non_m4 : {m3_24g, m4_24g, a7_16g, a8_24g}) {
            md::set_hw_topo_override_for_test(&non_m4);
            expect(!p::metal_prefill_gr_f16_enabled(),
                   "non-apple9-m4-16g non-Apple10 tier must keep metal_prefill_gr_f16_enabled() false");
            expect(!p::metal_prefill_a10_gr_enabled(),
                   "non-Apple10 tier must keep metal_prefill_a10_gr_enabled() false");
        }
    }

    if (bad == 0) {
        std::printf("PASS policy & zero-VRAM gates (is_a10=%d, env_master=%d, env_gr=%d, env_gr_i8=%d, env_gr_i8_v2=%d, extra_vram=0 B)\n",
                    is_a10 ? 1 : 0, env_master, env_gr, env_gr_i8, env_gr_i8_v2);
    }
    return bad;
}

// 2) Compile-check & occupancy check all 19 gr_mpp_i8.metal pipelines (9 FP16 + 10 INT8; works on Apple9 & Apple10).
int test_compile_all_pipelines() {
    const auto& src = md::gr_mpp_i8_source();
    int bad = 0;
    size_t ok_cnt = 0;
    for (const char* fn : kSafePipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), fn, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        } else {
            ++ok_cnt;
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_f16", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_f16 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            ++ok_cnt;
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_gr_up_gate_mean_mpp_64x64_sg8_f16", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_gr_up_gate_mean_mpp_64x64_sg8_f16 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", "poly_gr_up_gate_mean_mpp_64x64_sg8_f16", mt);
            if (mt < 256u) {
                std::printf("FAIL occupancy poly_gr_up_gate_mean_mpp_64x64_sg8_f16: max_threads=%u < 256\n", mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    std::printf("GR INT8 pipelines compile & occupancy (max_threads >= 256):\n");
    for (const char* fn : kI8SafePipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), fn, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", fn, mt);
            if (mt < 256u) {
                std::printf("FAIL occupancy %s: max_threads=%u < 256\n", fn, mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_i8 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", "poly_a10_gr_up_gate_mean_mpp_i8", mt);
            if (mt < 256u) {
                std::printf("FAIL occupancy poly_a10_gr_up_gate_mean_mpp_i8: max_threads=%u < 256\n", mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_gr_mpp_i8", src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8_v2", err,
                                        /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile poly_a10_gr_up_gate_mean_mpp_i8_v2 (fast_math=true): %s\n", err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", "poly_a10_gr_up_gate_mean_mpp_i8_v2", mt);
            if (mt < 128u) {
                std::printf("FAIL occupancy poly_a10_gr_up_gate_mean_mpp_i8_v2: max_threads=%u < 128\n", mt);
                ++bad;
            } else {
                ++ok_cnt;
            }
        }
    }
    const size_t total = std::size(kSafePipelines) + 2u + std::size(kI8SafePipelines) + 2u;
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gr_mpp_i8.metal pipelines compiled\n", ok_cnt, total);
    }
    return bad;
}

// 3) Live GPU parity for 1-TG-per-row 4-stream norm_half_4s & write_norm_half_4s vs legacy q4_gr_*norm_half.
int test_norm_half_4s_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(424242u);

    for (int n_embd : {256, 2048}) {
        const int hc = 4;
        const int hc_dim = hc * n_embd;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : {1, 16, 128, 513, 4096}) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.5f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);

            Buffer d_bo(bo);
            Buffer d_pinj(pinj);

            const size_t r_bytes = size_t(rows) * size_t(hc_dim) * sizeof(float);
            const size_t mq_bytes = size_t(rows) * size_t(hc_dim) * sizeof(uint16_t);
            const size_t inv_bytes = size_t(rows) * size_t(hc) * sizeof(float);

            for (bool write_prev : {false, true}) {
                for (bool with_inv : {true, false}) {
                    if (rows == 4096 && n_embd == 2048 && !with_inv) continue;

                    Buffer d_r_ref(r0);
                    Buffer d_r_got(r0);
                    Buffer d_mq_ref(mq_bytes);
                    Buffer d_mq_got(mq_bytes);
                    Buffer d_inv_ref(with_inv ? inv_bytes : 16u);
                    Buffer d_inv_got(with_inv ? inv_bytes : 16u);
                    Buffer d_xn_ref(with_inv ? 16u : r_bytes);
                    Buffer d_xn_got(with_inv ? 16u : r_bytes);

                    ck(g::memset_async(d_mq_ref.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_mq_got.ptr, 0xFF, mq_bytes, s));
                    if (with_inv) {
                        ck(g::memset_async(d_inv_ref.ptr, 0xFF, inv_bytes, s));
                        ck(g::memset_async(d_inv_got.ptr, 0xFF, inv_bytes, s));
                    } else {
                        ck(g::memset_async(d_xn_ref.ptr, 0xFF, r_bytes, s));
                        ck(g::memset_async(d_xn_got.ptr, 0xFF, r_bytes, s));
                    }

                    // Reference: legacy path (PREFILL_A10_GR=0)
                    md::set_prefill_a10_for_test(0, 0, false);
                    p::metal_prefill_a10_gr_set_override(0);
                    p::metal_gr_prefill_i8_set_override(0);
                    if (write_prev) {
                        p::q4_gr_write_norm_half(d_r_ref.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                                                 with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                                                 n_embd, hc, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    } else {
                        p::q4_gr_norm_half(d_r_ref.as(), d_wn.as(),
                                           with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                                           n_embd, hc, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    }

                    // Candidate: 1-TG-per-row 4-stream FP16 path (PREFILL_A10=1, PREFILL_A10_GR=1, GR_PREFILL_I8=0)
                    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
                    p::metal_prefill_a10_gr_set_override(1);
                    p::metal_gr_prefill_i8_set_override(0);
                    if (write_prev) {
                        p::q4_gr_write_norm_half(d_r_got.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                                                 with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                                                 n_embd, hc, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    } else {
                        p::q4_gr_norm_half(d_r_got.as(), d_wn.as(),
                                           with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                                           n_embd, hc, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    }
                    ck(g::stream_synchronize(s));

                    auto got_r = d_r_got.read(r0.size());
                    auto ref_r = d_r_ref.read(r0.size());
                    if (!write_prev) {
                        if (std::memcmp(got_r.data(), r0.data(), r_bytes) != 0) {
                            std::printf("FAIL norm_half_4s ne=%d r=%d inv=%d: r_in modified\n",
                                        n_embd, rows, int(with_inv));
                            ++bad;
                        }
                    } else {
                        auto er = eval_err(got_r, ref_r);
                        if (!er.finite || er.max_abs > 1e-5f) {
                            std::printf("FAIL write_norm_half_4s r_io ne=%d r=%d inv=%d: finite=%d max_abs=%g\n",
                                        n_embd, rows, int(with_inv), int(er.finite), er.max_abs);
                            ++bad;
                        }
                    }

                    auto got_mq = fp16_to_f32_vec(d_mq_got.read<uint16_t>(size_t(rows) * size_t(hc_dim)));
                    auto ref_mq = fp16_to_f32_vec(d_mq_ref.read<uint16_t>(size_t(rows) * size_t(hc_dim)));
                    auto em = eval_err(got_mq, ref_mq);
                    if (!em.finite || em.rel_err > 1e-4f || em.max_abs > 5e-3f) {
                        std::printf("FAIL %s mq ne=%d r=%d inv=%d: finite=%d max_abs=%g rel=%g\n",
                                    write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                    n_embd, rows, int(with_inv), int(em.finite), em.max_abs, em.rel_err);
                        ++bad;
                    }

                    if (with_inv) {
                        auto ei = eval_err(d_inv_got.read(size_t(rows) * 4u), d_inv_ref.read(size_t(rows) * 4u));
                        if (!ei.finite || ei.max_abs > 1e-5f) {
                            std::printf("FAIL %s inv ne=%d r=%d: finite=%d max_abs=%g\n",
                                        write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                        n_embd, rows, int(ei.finite), ei.max_abs);
                            ++bad;
                        }
                    } else {
                        auto ex = eval_err(d_xn_got.read(r0.size()), d_xn_ref.read(r0.size()));
                        if (!ex.finite || ex.max_abs > 1e-5f) {
                            std::printf("FAIL %s xn ne=%d r=%d: finite=%d max_abs=%g\n",
                                        write_prev ? "write_norm_half_4s" : "norm_half_4s",
                                        n_embd, rows, int(ex.finite), ex.max_abs);
                            ++bad;
                        }
                    }
                    ++checks;
                }
            }
        }
    }

    // Verify n_embd > 2048 cleanly falls back to legacy without error.
    {
        const int n_embd = 2560, hc = 4, rows = 8;
        const int hc_dim = hc * n_embd;
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_r(r0), d_wn(wn), d_mq(size_t(rows) * size_t(hc_dim) * 2u), d_inv(size_t(rows) * 4u * 4u);
        md::set_prefill_a10_for_test(1, 0, !is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        if (p::metal_gr_mpp_norm_half_4s(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as())) {
            std::printf("FAIL norm_half_4s: n_embd=2560 must return false and fall back\n");
            ++bad;
        }
        ++checks;
    }

    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS norm_half_4s & write_norm_half_4s parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 3b) Dual-output write_norm_half_4s_i8 bit-exactness vs write_norm_half_4s + poly_half_to_i8_row,
// plus DenseI8XCache hit/miss/one-shot/invalidation/DqStore-growth & capture-pin verification.
int test_norm_half_4s_i8_and_xcache(g::Stream s, bool is_a10) {
    int bad = 0;
    int bit_checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(280028u);

    // Part 1: Bit-exact comparison of dual-output poly_a10_gr_{write_}norm_half_4s_i8{_xn}
    // vs poly_a10_gr_{write_}norm_half_4s{_xn} + poly_half_to_i8_row (MUST be 0 bit diffs!).
    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(0);
    for (int n_embd : {256, 2048}) {
        const int hc = 4;
        const int hc_dim = hc * n_embd;
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : {128, 257}) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.5f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.5f);
            Buffer d_bo(bo), d_pinj(pinj);

            const size_t r_bytes = size_t(rows) * size_t(hc_dim) * sizeof(float);
            const size_t mq_bytes = size_t(rows) * size_t(hc_dim) * sizeof(uint16_t);
            const size_t inv_bytes = size_t(rows) * size_t(hc) * sizeof(float);
            const size_t i8_bytes = size_t(rows) * size_t(hc_dim);
            const size_t xs_bytes = size_t(rows) * sizeof(float);

            for (bool write_prev : {false, true}) {
                for (bool with_inv : {true, false}) {
                    Buffer d_r_ref(r0), d_r_got(r0);
                    Buffer d_mq_ref(mq_bytes), d_mq_got(mq_bytes);
                    Buffer d_inv_ref(with_inv ? inv_bytes : 16u), d_inv_got(with_inv ? inv_bytes : 16u);
                    Buffer d_xn_ref(with_inv ? 16u : r_bytes), d_xn_got(with_inv ? 16u : r_bytes);
                    Buffer d_i8_ref(i8_bytes), d_i8_got(i8_bytes);
                    Buffer d_xs_ref(xs_bytes), d_xs_got(xs_bytes);

                    ck(g::memset_async(d_mq_ref.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_mq_got.ptr, 0xFF, mq_bytes, s));
                    ck(g::memset_async(d_i8_ref.ptr, 0xA5, i8_bytes, s));
                    ck(g::memset_async(d_i8_got.ptr, 0x5A, i8_bytes, s));
                    ck(g::memset_async(d_xs_ref.ptr, 0xFF, xs_bytes, s));
                    ck(g::memset_async(d_xs_got.ptr, 0xFF, xs_bytes, s));
                    if (with_inv) {
                        ck(g::memset_async(d_inv_ref.ptr, 0xFF, inv_bytes, s));
                        ck(g::memset_async(d_inv_got.ptr, 0xFF, inv_bytes, s));
                    } else {
                        ck(g::memset_async(d_xn_ref.ptr, 0xFF, r_bytes, s));
                        ck(g::memset_async(d_xn_got.ptr, 0xFF, r_bytes, s));
                    }

                    // Reference: FP16 4s norm + poly_half_to_i8_row
                    if (write_prev) {
                        md::gr_mpp_write_norm_half_4s_raw(
                            d_r_ref.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    } else {
                        md::gr_mpp_norm_half_4s_raw(
                            d_r_ref.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_ref.as() : nullptr);
                    }
                    dispatch_poly_half_to_i8_row(d_mq_ref.ptr, d_i8_ref.ptr, d_xs_ref.ptr, rows, hc_dim, s);

                    // Candidate: dual-output poly_a10_gr_{write_}norm_half_4s_i8{_xn}
                    if (write_prev) {
                        md::gr_mpp_write_norm_half_4s_i8_raw(
                            d_r_got.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr, d_i8_got.ptr, d_xs_got.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    } else {
                        md::gr_mpp_norm_half_4s_i8_raw(
                            d_r_got.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr, d_i8_got.ptr, d_xs_got.ptr,
                            n_embd, rows, eps, s, with_inv ? d_inv_got.as() : nullptr);
                    }
                    ck(g::stream_synchronize(s));

                    auto mq_r = d_mq_ref.read<uint16_t>(size_t(rows) * size_t(hc_dim));
                    auto mq_g = d_mq_got.read<uint16_t>(size_t(rows) * size_t(hc_dim));
                    auto i8_r = d_i8_ref.read<int8_t>(i8_bytes);
                    auto i8_g = d_i8_got.read<int8_t>(i8_bytes);
                    auto xs_r = d_xs_ref.read<uint32_t>(size_t(rows));
                    auto xs_g = d_xs_got.read<uint32_t>(size_t(rows));

                    size_t mq_diffs = 0, i8_diffs = 0, xs_diffs = 0;
                    for (size_t i = 0; i < mq_r.size(); ++i) if (mq_r[i] != mq_g[i]) ++mq_diffs;
                    for (size_t i = 0; i < i8_r.size(); ++i) if (i8_r[i] != i8_g[i]) ++i8_diffs;
                    for (size_t i = 0; i < xs_r.size(); ++i) if (xs_r[i] != xs_g[i]) ++xs_diffs;

                    if (mq_diffs != 0 || i8_diffs != 0 || xs_diffs != 0) {
                        std::printf("FAIL norm_half_4s_i8 bit-exact ne=%d r=%d wp=%d inv=%d: mq_diffs=%zu i8_diffs=%zu xs_diffs=%zu\n",
                                    n_embd, rows, int(write_prev), int(with_inv), mq_diffs, i8_diffs, xs_diffs);
                        ++bad;
                    }
                    if (write_prev) {
                        auto r_r = d_r_ref.read<uint32_t>(r0.size());
                        auto r_g = d_r_got.read<uint32_t>(r0.size());
                        if (r_r != r_g) {
                            std::printf("FAIL norm_half_4s_i8 r_io bit-exact ne=%d r=%d inv=%d\n",
                                        n_embd, rows, int(with_inv));
                            ++bad;
                        }
                    }
                    if (with_inv) {
                        if (d_inv_ref.read<uint32_t>(size_t(rows) * 4u) != d_inv_got.read<uint32_t>(size_t(rows) * 4u)) {
                            std::printf("FAIL norm_half_4s_i8 inv bit-exact ne=%d r=%d wp=%d\n",
                                        n_embd, rows, int(write_prev));
                            ++bad;
                        }
                    } else {
                        if (d_xn_ref.read<uint32_t>(r0.size()) != d_xn_got.read<uint32_t>(r0.size())) {
                            std::printf("FAIL norm_half_4s_i8 xn bit-exact ne=%d r=%d wp=%d\n",
                                        n_embd, rows, int(write_prev));
                            ++bad;
                        }
                    }
                    ++bit_checks;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS norm_half_4s_i8 bit-exact vs norm_half_4s + poly_half_to_i8_row: %d/%d cases (0 bit diffs)\n",
                    bit_checks, bit_checks);
    }

    // Helper: CPU FP32 reference for y = mq_f16 @ w_fp32^T on sampled rows.
    auto check_mmq_vs_cpu = [&](const std::vector<float>& y_got, const std::vector<uint16_t>& mq_h,
                                const std::vector<float>& w_fp32, int rows, int nc, int nr,
                                const char* label) -> int {
        std::vector<int> srows;
        for (int t : {0, 1, 17, rows / 2, rows - 2, rows - 1}) {
            if (t >= 0 && t < rows) srows.push_back(t);
        }
        std::vector<float> sub_got(srows.size() * size_t(nr));
        std::vector<float> sub_ref(srows.size() * size_t(nr));
        std::vector<float> x_row(static_cast<size_t>(nc));
        for (size_t ri = 0; ri < srows.size(); ++ri) {
            const int t = srows[ri];
            for (int k = 0; k < nc; ++k) x_row[size_t(k)] = ggml_fp16_to_fp32(mq_h[size_t(t) * size_t(nc) + size_t(k)]);
            for (int j = 0; j < nr; ++j) {
                double acc = 0.0;
                const float* wj = w_fp32.data() + size_t(j) * size_t(nc);
                for (int k = 0; k < nc; ++k) acc += double(x_row[size_t(k)]) * double(wj[k]);
                sub_ref[ri * size_t(nr) + size_t(j)] = float(acc);
                sub_got[ri * size_t(nr) + size_t(j)] = y_got[size_t(t) * size_t(nr) + size_t(j)];
            }
        }
        const auto e = eval_err(sub_got, sub_ref);
        if (!e.finite || e.cos < 0.999 || e.rel_err > 0.025f) {
            std::printf("FAIL %s: finite=%d cos=%.6f rel=%.4e max=%.4e\n",
                        label, int(e.finite), e.cos, e.rel_err, e.max_abs);
            return 1;
        }
        std::printf("PASS %s: cos=%.6f rel=%.4e\n", label, e.cos, e.rel_err);
        return 0;
    };

    // Part 2: DenseI8XCache pre-quant integration tests (d), (a), (b), (c), (e).
    p::Mmq mmq;
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    p::set_dense_i8_x_cache_enabled(true);
    p::set_dense_i8_x_epoch(0);
    p::dq_cache_end_read(s);
    p::dq_cache_free(s);

    // (d) First-call DqStore reallocation safety (run while DqStore cap starts at 0).
    {
        const int rows = 128, n_embd = 2048, hc = 4, nc = hc * n_embd, nr = 512;
        auto r0 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        auto wn = rand_vec(size_t(nc), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        auto w1 = make_q8_weight(nc, nr, rng, 0.10f);

        Buffer d_r(r0), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mq(size_t(rows) * size_t(nc) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_w1(w1.raw.size());
        d_w1.put(w1.raw.data(), w1.raw.size());
        Buffer d_y(size_t(rows) * size_t(nr) * sizeof(float));

        const size_t cap0 = md::dq_store_cap_bytes();
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const size_t cap1 = md::dq_store_cap_bytes();
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C00001ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        const size_t cap2 = md::dq_store_cap_bytes();
        const uint64_t h1 = md::dense_i8_x_cache_hits();
        const uint64_t m1 = md::dense_i8_x_cache_misses();
        if (cap0 == 0 && !(cap2 > cap1)) {
            std::printf("FAIL xcache(d) DqStore growth expected cap2(%zu) > cap1(%zu)\n", cap2, cap1);
            ++bad;
        }
        if (cap2 > cap1) {
            if (h1 != h0 || m1 != m0 + 1) {
                std::printf("FAIL xcache(d) growth miss counts: d_hits=%llu d_misses=%llu (want 0, 1)\n",
                            (unsigned long long)(h1 - h0), (unsigned long long)(m1 - m0));
                ++bad;
            }
        }
        bad += check_mmq_vs_cpu(d_y.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(d) DqStore-growth first-call");

        // Second cycle at steady-state cap2 must HIT!
        d_r.put(r0.data(), r0.size() * sizeof(float));
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const uint64_t h2_before = md::dense_i8_x_cache_hits();
        const uint64_t m2_before = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C00002ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        const uint64_t h2_after = md::dense_i8_x_cache_hits();
        const uint64_t m2_after = md::dense_i8_x_cache_misses();
        if (h2_after != h2_before + 1 || m2_after != m2_before) {
            std::printf("FAIL xcache(d) steady-state hit: d_hits=%llu d_misses=%llu (want 1, 0)\n",
                        (unsigned long long)(h2_after - h2_before), (unsigned long long)(m2_after - m2_before));
            ++bad;
        } else {
            std::printf("PASS xcache(d) DqStore growth (%zu -> %zu -> %zu B) miss then steady-state HIT (+1/+0)\n",
                        cap0, cap1, cap2);
        }
    }

    // Shared buffers for (a), (b), (c), (e): real Qwen4 down_inject shape (rows=256, nc=8192, nr=260).
    {
        const int rows = 256, n_embd = 2048, hc = 4, nc = hc * n_embd, nr = 260;
        auto r1 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        auto r2 = rand_vec(size_t(rows) * size_t(nc), rng, 1.2f);
        for (float& v : r2) v = -v * 1.3f + 0.25f;
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        auto wn = rand_vec(size_t(nc), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        auto w1 = make_q8_weight(nc, nr, rng, 0.10f);
        auto w2 = make_q8_weight(nc, nr, rng, 0.10f);

        Buffer d_r(r1), d_r2(r2), d_bo(bo), d_pinj(pinj), d_wn(wn);
        Buffer d_mq(size_t(rows) * size_t(nc) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_w1(w1.raw.size()), d_w2(w2.raw.size());
        d_w1.put(w1.raw.data(), w1.raw.size());
        d_w2.put(w2.raw.data(), w2.raw.size());
        Buffer d_y1(size_t(rows) * size_t(nr) * sizeof(float));
        Buffer d_y2(size_t(rows) * size_t(nr) * sizeof(float));

        // Prime DqStore to cover rows=256 x_part + w_part + part_b cleanly.
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));

        // (a) Real Qwen4 flow: epoch==0 during write_norm_half_4s -> DenseI8EpochScope(ep) -> Mmq::mul #1 & #2.
        const char* prev_dq_cache = std::getenv("STRATA_METAL_DQ_CACHE");
        const std::string saved_dq_cache = prev_dq_cache ? std::string(prev_dq_cache) : std::string();
        const bool had_dq_cache = (prev_dq_cache != nullptr);
        for (bool use_layer_cache : {false, true}) {
            if (use_layer_cache) {
                setenv("STRATA_METAL_DQ_CACHE", "1", 1);
                md::dq_cache_reset_stats();
                p::dq_cache_begin_layer(s);
                if (!md::dq_cache_stats().active) {
                    std::printf("FAIL xcache(a) LayerDqCache failed to activate\n");
                    ++bad;
                }
            } else {
                p::dq_cache_end_read(s);
            }
            d_r.put(r1.data(), r1.size() * sizeof(float));
            p::set_dense_i8_x_epoch(0);
            p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                               n_embd, hc, rows, eps, s, d_inv.as());
            const uint64_t h0 = md::dense_i8_x_cache_hits();
            const uint64_t m0 = md::dense_i8_x_cache_misses();
            {
                p::DenseI8EpochScope ep(use_layer_cache ? 0x28C10002ULL : 0x28C10001ULL);
                mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
                const uint64_t h1 = md::dense_i8_x_cache_hits();
                const uint64_t m1 = md::dense_i8_x_cache_misses();
                if (h1 != h0 + 1 || m1 != m0) {
                    std::printf("FAIL xcache(a) [layer_cache=%d] 1st mul: d_hits=%llu d_misses=%llu (want +1, +0)\n",
                                int(use_layer_cache), (unsigned long long)(h1 - h0), (unsigned long long)(m1 - m0));
                    ++bad;
                }
                mmq.mul(d_w2.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y2.as(), nr, s);
            }
            ck(g::stream_synchronize(s));
            const uint64_t h2 = md::dense_i8_x_cache_hits();
            const uint64_t m2 = md::dense_i8_x_cache_misses();
            if (h2 != h0 + 2 || m2 != m0) {
                std::printf("FAIL xcache(a) [layer_cache=%d] 2nd SameX mul: d_hits=%llu d_misses=%llu (want +2, +0)\n",
                            int(use_layer_cache), (unsigned long long)(h2 - h0), (unsigned long long)(m2 - m0));
                ++bad;
            }
            auto mq_host = d_mq.read<uint16_t>(size_t(rows) * size_t(nc));
            bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)), mq_host, w1.fp32, rows, nc, nr,
                                    use_layer_cache ? "xcache(a) Qwen4-flow [LayerDqCache=ON] mul#1"
                                                    : "xcache(a) Qwen4-flow [LayerDqCache=OFF] mul#1");
            bad += check_mmq_vs_cpu(d_y2.read(size_t(rows) * size_t(nr)), mq_host, w2.fp32, rows, nc, nr,
                                    use_layer_cache ? "xcache(a) Qwen4-flow [LayerDqCache=ON] mul#2"
                                                    : "xcache(a) Qwen4-flow [LayerDqCache=OFF] mul#2");
        }
        p::dq_cache_end_read(s);
        p::dq_cache_free(s);
        if (had_dq_cache) setenv("STRATA_METAL_DQ_CACHE", saved_dq_cache.c_str(), 1);
        else unsetenv("STRATA_METAL_DQ_CACHE");

        // Re-prime DqStore after dq_cache_free(s) for steady-state (b)/(c).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));

        // (b) One-shot epoch == 0 flow: 1st Mmq::mul hits (+1/+0), 2nd Mmq::mul with epoch == 0 misses (+0/+1).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        const uint64_t hb0 = md::dense_i8_x_cache_hits();
        const uint64_t mb0 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        const uint64_t hb1 = md::dense_i8_x_cache_hits();
        const uint64_t mb1 = md::dense_i8_x_cache_misses();
        mmq.mul(d_w2.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y2.as(), nr, s);
        ck(g::stream_synchronize(s));
        const uint64_t hb2 = md::dense_i8_x_cache_hits();
        const uint64_t mb2 = md::dense_i8_x_cache_misses();
        if (hb1 != hb0 + 1 || mb1 != mb0 || hb2 != hb1 || mb2 != mb1 + 1) {
            std::printf("FAIL xcache(b) one-shot epoch==0: 1st=(+%llu,+%llu) 2nd=(+%llu,+%llu) want (+1,+0) then (+0,+1)\n",
                        (unsigned long long)(hb1 - hb0), (unsigned long long)(mb1 - mb0),
                        (unsigned long long)(hb2 - hb1), (unsigned long long)(mb2 - mb1));
            ++bad;
        } else {
            std::printf("PASS xcache(b) one-shot epoch==0: 1st HIT (+1/+0), 2nd MISS (+0/+1)\n");
        }

        // (c1) Invalidation via invalidate_dense_i8_x_cache()
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::invalidate_dense_i8_x_cache();
        const uint64_t hc1_h = md::dense_i8_x_cache_hits();
        const uint64_t hc1_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20001ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc1_h || md::dense_i8_x_cache_misses() != hc1_m + 1) {
            std::printf("FAIL xcache(c1) invalidate_dense_i8_x_cache did not prevent hit\n");
            ++bad;
        }

        // (c2) Invalidation via Mmq::quantize overwriting d_mq
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::Mmq::quantize(d_r2.as(), nullptr, d_mq.ptr, 8, nc, nc, rows, s);
        const uint64_t hc2_h = md::dense_i8_x_cache_hits();
        const uint64_t hc2_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20002ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc2_h || md::dense_i8_x_cache_misses() != hc2_m + 1) {
            std::printf("FAIL xcache(c2) Mmq::quantize did not invalidate pending prequant\n");
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(c2) post-Mmq::quantize fresh-X");

        // (c3) Invalidation via FP16 launch_norm_half_4s (gr_prefill_i8=0) overwriting d_mq
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_mpp_norm_half_4s(d_r2.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as());
        p::metal_gr_prefill_i8_set_override(1);
        const uint64_t hc3_h = md::dense_i8_x_cache_hits();
        const uint64_t hc3_m = md::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope ep(0x28C20003ULL);
            mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != hc3_h || md::dense_i8_x_cache_misses() != hc3_m + 1) {
            std::printf("FAIL xcache(c3) FP16 norm_half_4s overwrite did not invalidate pending prequant\n");
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(c3) post-FP16-norm overwrite fresh-X");

        // (e) Resident VRAM release contract for DqStore:
        d_r.put(r1.data(), r1.size() * sizeof(float));
        p::set_dense_i8_x_epoch(0);
        p::metal_gr_mpp_write_norm_half_4s(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                           n_embd, hc, rows, eps, s, d_inv.as());
        if (md::dq_store_cap_bytes() == 0) {
            std::printf("FAIL xcache(e1) expected non-zero DqStore cap before dq_cache_free\n");
            ++bad;
        }
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0 || md::dq_store_retired_bytes() != 0) {
            std::printf("FAIL xcache(e1) dq_cache_free did not release DqStore: cap=%zu retired=%zu\n",
                        md::dq_store_cap_bytes(), md::dq_store_retired_bytes());
            ++bad;
        }
        const uint64_t he1_h = md::dense_i8_x_cache_hits();
        const uint64_t he1_m = md::dense_i8_x_cache_misses();
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));
        if (md::dense_i8_x_cache_hits() != he1_h || md::dense_i8_x_cache_misses() != he1_m + 1 ||
            md::dq_store_cap_bytes() == 0) {
            std::printf("FAIL xcache(e1) post-free rebuild: d_hits=%llu d_misses=%llu cap=%zu\n",
                        (unsigned long long)(md::dense_i8_x_cache_hits() - he1_h),
                        (unsigned long long)(md::dense_i8_x_cache_misses() - he1_m),
                        md::dq_store_cap_bytes());
            ++bad;
        }
        bad += check_mmq_vs_cpu(d_y1.read(size_t(rows) * size_t(nr)),
                                d_mq.read<uint16_t>(size_t(rows) * size_t(nc)),
                                w1.fp32, rows, nc, nr, "xcache(e1) post-dq_cache_free rebuild");
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0 || md::dq_store_retired_bytes() != 0) {
            std::printf("FAIL xcache(e1) second dq_cache_free did not release DqStore: cap=%zu retired=%zu\n",
                        md::dq_store_cap_bytes(), md::dq_store_retired_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e1) gr_prefill_i8=1 dq_cache_free releases DqStore (0 B) + clean rebuild\n");
        }

        // (e2) Release triggers OFF: dq_cache_free(s) MUST preserve DqStore when dq_store_release_on_end_read_enabled()
        //      is false (and on <=18 GiB Macs where #994 defaults release ON, explicit set_dq_store_release_for_test(0)
        //      must preserve DqStore).
        p::metal_gr_prefill_i8_set_override(0);
        p::metal_moe_mpp_a10_set_override(0);
        md::set_dense_i8_splitk_small_n_for_test(0);
        const bool small_ram_rel = md::dq_store_release_on_end_read_enabled();
        if (small_ram_rel) md::set_dq_store_release_for_test(0);
        mmq.mul(d_w1.ptr, 8, nr, nc, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_y1.as(), nr, s);
        ck(g::stream_synchronize(s));
        const size_t cap_off_before = md::dq_store_cap_bytes();
        p::dq_cache_free(s);
        const size_t cap_off_after = md::dq_store_cap_bytes();
        if (small_ram_rel) md::set_dq_store_release_for_test(-1);
        p::metal_moe_mpp_a10_set_override(-1);
        if (cap_off_before == 0 || cap_off_after != cap_off_before) {
            std::printf("FAIL xcache(e2) default-OFF dq_cache_free modified DqStore: %zu -> %zu\n",
                        cap_off_before, cap_off_after);
            ++bad;
        } else {
            std::printf("PASS xcache(e2) default-OFF dq_cache_free preserves DqStore (%zu B)\n", cap_off_after);
        }

        // (e3) Default-stream (nullptr) capture + streamless dq_store_ensure(size_t) MUST pin DqStore against release.
        p::metal_gr_prefill_i8_set_override(1);
        p::dq_cache_free(s);
        ck(g::begin_capture(nullptr));
        void* p_cap = md::dq_store_ensure(size_t(2) << 20, nullptr);
        const size_t cap_during = md::dq_store_cap_bytes();
        p::dq_cache_free(nullptr);
        const size_t cap_during_after = md::dq_store_cap_bytes();
        g::Graph gr_cap = nullptr;
        ck(g::end_capture(nullptr, &gr_cap));
        if (gr_cap) g::graph_destroy(gr_cap);
        p::dq_cache_free(nullptr);
        const size_t cap_post_cap = md::dq_store_cap_bytes();
        if (!p_cap || cap_during == 0 || cap_during_after != cap_during || cap_post_cap != cap_during) {
            std::printf("FAIL xcache(e3) nullptr-stream capture pin failed: during=%zu->%zu post=%zu\n",
                        cap_during, cap_during_after, cap_post_cap);
            ++bad;
        } else {
            std::printf("PASS xcache(e3) default-stream(nullptr) capture pins DqStore (%zu B preserved)\n",
                        cap_post_cap);
        }
        md::dq_store_reset_capture_pin_for_test();
        p::dq_cache_free(nullptr);
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e3) post-reset dq_cache_free(nullptr) left %zu B\n", md::dq_store_cap_bytes());
            ++bad;
        }
        void* p_unstr = md::dq_store_ensure(size_t(2) << 20);
        const size_t cap_unstr = md::dq_store_cap_bytes();
        p::dq_cache_free(s);
        if (!p_unstr || cap_unstr == 0 || md::dq_store_cap_bytes() != cap_unstr) {
            std::printf("FAIL xcache(e3) streamless dq_store_ensure pin failed: %zu -> %zu\n",
                        cap_unstr, md::dq_store_cap_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e3) streamless dq_store_ensure(size_t) conservatively pins DqStore (%zu B)\n",
                        cap_unstr);
        }
        md::dq_store_reset_capture_pin_for_test();
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e3) post-streamless reset release left %zu B\n", md::dq_store_cap_bytes());
            ++bad;
        }

        // (e4) Raw FP16 launcher gr_mpp_write_norm_half_4s_raw MUST stay FP16 (no DqStore alloc / no prequant).
        d_r.put(r1.data(), r1.size() * sizeof(float));
        md::gr_mpp_write_norm_half_4s_raw(d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
                                          n_embd, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        if (md::dq_store_cap_bytes() != 0) {
            std::printf("FAIL xcache(e4) raw FP16 launcher unexpectedly allocated DqStore (%zu B)\n",
                        md::dq_store_cap_bytes());
            ++bad;
        } else {
            std::printf("PASS xcache(e4) gr_mpp_write_norm_half_4s_raw stays pure FP16 under gr_prefill_i8=1 (0 B DqStore)\n");
        }
    }

    p::set_dense_i8_x_epoch(0);
    md::set_dense_i8_mode(-1);
    md::set_dense_i8_splitk_small_n_for_test(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS dual-output norm_half_4s_i8 & DenseI8XCache suite\n");
    }
    return bad;
}

// 4a) Unit parity for Step A (split_silu_h, silu_h) and Step B (dequant_q8_0_to_half).
int test_step_a_b_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(77777u);

    for (int hc_lr : {128, 256}) {
        for (int rows : {128, 257}) {
            const int hc = 4;
            auto lo_inj = rand_vec(size_t(rows) * size_t(hc_lr + hc), rng, 3.0f);
            auto lo_only = rand_vec(size_t(rows) * size_t(hc_lr), rng, 3.0f);
            Buffer d_li(lo_inj), d_lo(lo_only);
            Buffer d_loh_a(size_t(rows) * size_t(hc_lr) * 2u);
            Buffer d_loh_b(size_t(rows) * size_t(hc_lr) * 2u);
            Buffer d_inj(size_t(rows) * size_t(hc) * 4u);

            ck(g::memset_async(d_loh_a.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            ck(g::memset_async(d_loh_b.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * 4u, s));

            md::gr_mpp_split_silu_h_raw(d_li.as(), d_loh_a.ptr, d_inj.as(), hc_lr, hc, rows, s);
            md::gr_mpp_silu_h_raw(d_lo.as(), d_loh_b.ptr, hc_lr, hc, rows, s);
            ck(g::stream_synchronize(s));

            std::vector<float> ref_a(size_t(rows) * size_t(hc_lr));
            std::vector<float> ref_b(size_t(rows) * size_t(hc_lr));
            std::vector<float> ref_inj(size_t(rows) * size_t(hc));
            for (int t = 0; t < rows; ++t) {
                for (int k = 0; k < hc_lr; ++k) {
                    const double va = double(lo_inj[size_t(t) * size_t(hc_lr + hc) + size_t(k)]) * 0.25;
                    const float ya = float(va * sig64(va));
                    ref_a[size_t(t) * size_t(hc_lr) + size_t(k)] =
                        ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(ya, -65504.0f, 65504.0f)));
                    const double vb = double(lo_only[size_t(t) * size_t(hc_lr) + size_t(k)]) * 0.25;
                    const float yb = float(vb * sig64(vb));
                    ref_b[size_t(t) * size_t(hc_lr) + size_t(k)] =
                        ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(yb, -65504.0f, 65504.0f)));
                }
                for (int c = 0; c < hc; ++c) {
                    ref_inj[size_t(t) * size_t(hc) + size_t(c)] = lo_inj[size_t(t) * size_t(hc_lr + hc) + size_t(hc_lr + c)];
                }
            }

            auto ea = eval_err(fp16_to_f32_vec(d_loh_a.read<uint16_t>(ref_a.size())), ref_a);
            auto eb = eval_err(fp16_to_f32_vec(d_loh_b.read<uint16_t>(ref_b.size())), ref_b);
            auto ei = eval_err(d_inj.read(ref_inj.size()), ref_inj);
            if (!ea.finite || ea.max_abs > 2e-3f || !eb.finite || eb.max_abs > 2e-3f || !ei.finite || ei.max_abs > 0.0f) {
                std::printf("FAIL Step A silu_h hc_lr=%d r=%d: ea=%g eb=%g ei=%g\n",
                            hc_lr, rows, ea.max_abs, eb.max_abs, ei.max_abs);
                ++bad;
            }

            ck(g::memset_async(d_loh_a.ptr, 0xFF, size_t(rows) * size_t(hc_lr) * 2u, s));
            md::gr_mpp_split_silu_h_raw(d_li.as(), d_loh_a.ptr, nullptr, hc_lr, hc, rows, s);
            ck(g::stream_synchronize(s));
            auto ea_null = eval_err(fp16_to_f32_vec(d_loh_a.read<uint16_t>(ref_a.size())), ref_a);
            if (!ea_null.finite || ea_null.max_abs > 2e-3f) {
                std::printf("FAIL Step A split_silu_h(null inj) hc_lr=%d r=%d: max_abs=%g\n",
                            hc_lr, rows, ea_null.max_abs);
                ++bad;
            }
        }
    }

    for (int no : {1024, 8192}) {
        for (int ni : {128, 256}) {
            auto w = make_q8_weight(ni, no, rng, 0.2f);
            Buffer d_w(w.raw.size());
            d_w.put(w.raw.data(), w.raw.size());
            const size_t dst_b = size_t(no) * size_t(ni) * 2u;
            Buffer d_h(dst_b);
            ck(g::memset_async(d_h.ptr, 0xFF, dst_b, s));
            md::gr_mpp_dequant_q8_0_to_half_raw(d_w.ptr, d_h.ptr, no, ni, s);
            ck(g::stream_synchronize(s));

            auto got = fp16_to_f32_vec(d_h.read<uint16_t>(size_t(no) * size_t(ni)));
            std::vector<float> ref(w.fp32.size());
            for (size_t i = 0; i < w.fp32.size(); ++i) ref[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w.fp32[i]));
            auto ed = eval_err(got, ref);
            if (!ed.finite || ed.max_abs > 2e-4f) {
                std::printf("FAIL Step B dequant_q8_0_to_half no=%d ni=%d: finite=%d max_abs=%g rel=%g\n",
                            no, ni, int(ed.finite), ed.max_abs, ed.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Step A (split_silu_h, silu_h) & Step B (dequant_q8_0_to_half) parity\n");
    }
    return bad;
}

// 4b) Live Metal 4 MPP end-to-end parity for FP16 metal_gr_mpp_up_gate_mean vs FP64 CPU ref & legacy GPU path.
int test_up_gate_mean_mpp_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(987654u);
    p::Mmq mmq;

    struct Case {
        int rows;
        int n_embd;
        int hc_lr;
        bool has_split;
        bool null_inj;
    };
    const Case cases[] = {
        {128,  256, 128, true,  false},
        {128,  256, 256, true,  false},
        {128,  256, 256, false, true},
        {257,  132, 128, true,  false},
        {257,  256, 256, true,  true},
        {257, 2048, 256, true,  false},
        {1024, 256, 128, false, true},
        {1024,2048, 256, true,  false},
        {4096,2048, 256, true,  false},
    };

    for (const auto& tc : cases) {
        const int hc = 4;
        const int hc_dim = hc * tc.n_embd;
        const int rows = tc.rows;
        const int hc_lr = tc.hc_lr;

        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h);
        Buffer d_wn(wn_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_lo_in(lo_in_h);
        Buffer d_lo_leg(size_t(rows) * size_t(hc_lr) * sizeof(float));
        Buffer d_lo_q_leg(p::Mmq::q8_bytes(rows, hc_lr));
        Buffer d_lo_h_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_wup(w_up.raw.size());
        d_wup.put(w_up.raw.data(), w_up.raw.size());
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix_leg(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_mix_mpp(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_inj_leg(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inj_mpp(size_t(rows) * size_t(hc) * sizeof(float));

        md::set_prefill_a10_for_test(0, 0, false);
        p::metal_prefill_a10_gr_set_override(0);
        p::metal_gr_prefill_i8_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix_leg.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj_leg.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));
        if (tc.has_split) {
            p::q4_gr_split_silu_quant(d_lo_in.as(), d_lo_leg.as(), nullptr,
                                      tc.null_inj ? nullptr : d_inj_leg.as(), hc_lr, hc, rows, s);
        } else {
            ck(g::memcpy_async(d_lo_leg.ptr, d_lo_in.ptr, size_t(rows) * size_t(hc_lr) * sizeof(float),
                               g::kDeviceToDevice, s));
            p::q4_gr_silu_quant(d_lo_leg.as(), nullptr, hc_lr, hc, rows, s);
        }
        p::Mmq::quantize(d_lo_leg.as(), nullptr, d_lo_q_leg.ptr, 8, hc_lr, hc_lr, rows, s);
        mmq.mul(d_wup.ptr, 8, hc_dim, hc_lr, 0, 1, d_lo_q_leg.ptr, nullptr, nullptr, rows, rows,
                d_gate.as(), hc_dim, s);
        p::q4_gr_gate_mean_r(d_r.as(), d_inv.as(), d_wn.as(), d_gate.as(), d_mix_leg.as(), nullptr,
                             tc.n_embd, hc, rows, s);
        ck(g::stream_synchronize(s));

        ck(g::memset_async(d_lo_h_sc.ptr, 0xFF, size_t(rows) * size_t(hc_lr + hc) * sizeof(float), s));
        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix_mpp.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj_mpp.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));

        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(0);
        const bool ran = p::metal_gr_mpp_up_gate_mean(
            tc.has_split, d_lo_in.as(), d_lo_h_sc.ptr,
            (tc.has_split && !tc.null_inj) ? d_inj_mpp.as() : nullptr,
            d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_mpp.as(),
            tc.n_embd, hc, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        if (!ran) {
            std::printf("FAIL gr_mpp_up_gate_mean r=%d ne=%d lr=%d split=%d: returned false\n",
                        rows, tc.n_embd, hc_lr, int(tc.has_split));
            ++bad;
            continue;
        }

        if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
            std::printf("FAIL gr_mpp_up_gate_mean r=%d ne=%d lr=%d: mqx_ modified\n", rows, tc.n_embd, hc_lr);
            ++bad;
        }

        auto mix_leg = d_mix_leg.read(size_t(rows) * size_t(tc.n_embd));
        auto mix_mpp = d_mix_mpp.read(size_t(rows) * size_t(tc.n_embd));
        auto e_gpu = eval_err(mix_mpp, mix_leg);

        std::vector<int> sample_rows;
        if (rows <= 257 && tc.n_embd <= 256) {
            sample_rows.resize(size_t(rows));
            for (int t = 0; t < rows; ++t) sample_rows[size_t(t)] = t;
        } else {
            for (int t : {0, 1, 31, 32, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows) sample_rows.push_back(t);
            }
        }
        std::vector<float> cpu_ref(sample_rows.size() * size_t(tc.n_embd));
        std::vector<float> mpp_sub(sample_rows.size() * size_t(tc.n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < sample_rows.size(); ++ri) {
            const int t = sample_rows[ri];
            const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < tc.n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                mpp_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_mpp[size_t(t) * size_t(tc.n_embd) + size_t(d)];
            }
        }
        auto e_cpu = eval_err(mpp_sub, cpu_ref);

        bool inj_ok = true;
        if (tc.has_split && !tc.null_inj) {
            auto ei = eval_err(d_inj_mpp.read(size_t(rows) * 4u), d_inj_leg.read(size_t(rows) * 4u));
            inj_ok = ei.finite && ei.max_abs == 0.0f;
            if (!inj_ok) {
                std::printf("FAIL gr_mpp out_inj r=%d ne=%d lr=%d: max_abs=%g\n", rows, tc.n_embd, hc_lr, ei.max_abs);
                ++bad;
            }
        }

        const bool ok = e_gpu.finite && e_gpu.rel_err < 2e-3f && e_cpu.finite && e_cpu.rel_err < 2e-3f && inj_ok;
        std::printf("%s gr_mpp r=%4d ne=%4d lr=%3d split=%d null_inj=%d | vs_legacy max=%.3e rel=%.3e | vs_cpu max=%.3e rel=%.3e\n",
                    ok ? "PASS" : "FAIL", rows, tc.n_embd, hc_lr, int(tc.has_split), int(tc.null_inj),
                    e_gpu.max_abs, e_gpu.rel_err, e_cpu.max_abs, e_cpu.rel_err);
        if (!ok) ++bad;
        ++checks;
    }

    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean FP16 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 4c) Live GPU parity for INT8 GR up+gate-mean V1 (native Q8_0) vs FP64 CPU reference.
int test_up_gate_mean_i8_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(282828u);

    struct Case {
        int rows;
        int n_embd;
        int hc_lr;
        bool has_split;
        bool null_inj;
    };
    const Case cases[] = {
        {128,  256, 256, true,  false},
        {128,  256, 256, false, true},
        {256,  256, 512, true,  false},
        {257,  256, 256, true,  true},
        {257,  256, 512, false, true},
        {257, 2048, 256, true,  false},
        {1024, 256, 512, true,  false},
        {1024,2048, 256, true,  false},
        {1024,2048, 256, false, true},
        {4096,2048, 256, true,  false},
        {4096,2048, 512, true,  false},
    };

    for (const auto& tc : cases) {
        const int hc = 4;
        const int hc_dim = hc * tc.n_embd;
        const int rows = tc.rows;
        const int hc_lr = tc.hc_lr;

        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        const size_t lo_sc_bytes = (rows <= 257)
            ? (size_t(rows) * size_t(hc_lr) * sizeof(uint16_t))
            : (size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_lo_sc(lo_sc_bytes);
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

        Buffer d_wup(w_up.raw.size());
        d_wup.put(w_up.raw.data(), w_up.raw.size());

        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_prefill_i8_v2_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        ck(g::memset_async(d_lo_sc.ptr, 0xFF, lo_sc_bytes, s));
        ck(g::memset_async(d_gate.ptr, 0xFF, size_t(rows) * size_t(hc_dim) * sizeof(float), s));
        ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
        ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));

        p::metal_gr_prefill_i8_set_override(1);
        const bool ran = p::metal_gr_mpp_up_gate_mean(
            tc.has_split, d_lo_in.as(), d_lo_sc.ptr,
            (tc.has_split && !tc.null_inj) ? d_inj.as() : nullptr,
            d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
            tc.n_embd, hc, hc_lr, rows, s);
        ck(g::stream_synchronize(s));
        if (!ran) {
            std::printf("FAIL gr_mpp_i8 r=%d ne=%d lr=%d split=%d: returned false\n",
                        rows, tc.n_embd, hc_lr, int(tc.has_split));
            ++bad;
            continue;
        }

        if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
            std::printf("FAIL gr_mpp_i8 r=%d ne=%d lr=%d: mqx_ modified\n", rows, tc.n_embd, hc_lr);
            ++bad;
        }

        auto mix_got = d_mix.read(size_t(rows) * size_t(tc.n_embd));
        std::vector<int> sample_rows;
        if (rows <= 257 && tc.n_embd <= 256) {
            sample_rows.resize(size_t(rows));
            for (int t = 0; t < rows; ++t) sample_rows[size_t(t)] = t;
        } else {
            for (int t : {0, 1, 31, 32, 63, 64, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows) sample_rows.push_back(t);
            }
        }
        std::vector<float> cpu_ref(sample_rows.size() * size_t(tc.n_embd));
        std::vector<float> got_sub(sample_rows.size() * size_t(tc.n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < sample_rows.size(); ++ri) {
            const int t = sample_rows[ri];
            const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < tc.n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                got_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_got[size_t(t) * size_t(tc.n_embd) + size_t(d)];
            }
        }
        auto e_cpu = eval_err(got_sub, cpu_ref);

        size_t full_non_finite = 0;
        for (float v : mix_got) if (!std::isfinite(v)) ++full_non_finite;

        bool inj_ok = true;
        if (tc.has_split && !tc.null_inj) {
            auto inj_got = d_inj.read(size_t(rows) * 4u);
            std::vector<float> inj_ref(size_t(rows) * 4u);
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    inj_ref[size_t(t) * 4u + size_t(c)] = lo_in_h[size_t(t) * size_t(hc_lr + hc) + size_t(hc_lr + c)];
                }
            }
            auto ei = eval_err(inj_got, inj_ref);
            inj_ok = ei.finite && ei.max_abs == 0.0f &&
                     (std::memcmp(inj_got.data(), inj_ref.data(), inj_ref.size() * sizeof(float)) == 0);
            if (!inj_ok) {
                std::printf("FAIL gr_mpp_i8 out_inj r=%d ne=%d lr=%d: max_abs=%g\n",
                            rows, tc.n_embd, hc_lr, ei.max_abs);
                ++bad;
            }
        }

        const bool ok = e_cpu.finite && full_non_finite == 0 && e_cpu.cos >= 0.999 && e_cpu.rel_err <= 0.025f && inj_ok;
        std::printf("%s gr_mpp_i8 r=%4d ne=%4d lr=%3d split=%d | cos=%.6f rel=%.3e max=%.3e nonfin=%zu\n",
                    ok ? "PASS" : "FAIL", rows, tc.n_embd, hc_lr, int(tc.has_split),
                    e_cpu.cos, e_cpu.rel_err, e_cpu.max_abs, full_non_finite);
        if (!ok) ++bad;
        ++checks;
    }

    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean INT8 V1 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 4c-2) Live GPU parity for INT8 GR Up-Gate-Mean V2 (STRATA_METAL_GR_PREFILL_I8_V2=1).
int test_up_gate_mean_i8_v2_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(303030u);

    struct RestoreV2 {
        ~RestoreV2() {
            p::metal_gr_prefill_i8_v2_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_prefill_a10_gr_set_override(-1);
            md::set_prefill_a10_for_test(-1);
        }
    } restore;

    // Part A: Raw gr_mpp_up_gate_mean_i8_v2_raw vs V1 & exact FP64 CPU reference on INT8 inputs.
    {
        constexpr int kHcLr = 256;
        std::uniform_int_distribution<int> idist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.002f, 0.015f);
        std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

        auto run_raw_case = [&](int rows, int n_embd, bool extreme_gate, const char* tag) {
            const size_t lo_n = size_t(rows) * kHcLr;
            const size_t w_n = 4ULL * size_t(n_embd) * kHcLr;
            const size_t xn_n = size_t(rows) * 4ULL * size_t(n_embd);
            const size_t out_n = size_t(rows) * size_t(n_embd);

            std::vector<int8_t> lo_i8(lo_n);
            std::vector<float> lo_s(static_cast<size_t>(rows));
            std::vector<int8_t> w_i8(w_n);
            std::vector<float> w_s(4ULL * size_t(n_embd));
            std::vector<uint16_t> xn_h(xn_n);

            for (int8_t& v : lo_i8) v = int8_t(idist(rng));
            for (int8_t& v : w_i8) v = int8_t(idist(rng));
            for (size_t i = 0; i < lo_s.size(); ++i) lo_s[i] = extreme_gate ? (0.40f + 0.05f * float(i % 7)) : sdist(rng);
            for (size_t i = 0; i < w_s.size(); ++i) w_s[i] = extreme_gate ? (0.40f + 0.05f * float(i % 5)) : sdist(rng);
            for (size_t i = 0; i < xn_n; ++i) xn_h[i] = ggml_fp32_to_fp16(xdist(rng));

            if (extreme_gate) {
                for (int t = 0; t < rows; ++t) {
                    for (int k = 0; k < kHcLr; ++k) lo_i8[size_t(t) * kHcLr + size_t(k)] = 100;
                }
                for (int c = 0; c < 4; ++c) {
                    for (int d = 0; d < n_embd; ++d) {
                        const int8_t val = (((c + d) & 1) == 0) ? int8_t(100) : int8_t(-100);
                        for (int k = 0; k < kHcLr; ++k) {
                            w_i8[(size_t(c) * size_t(n_embd) + size_t(d)) * kHcLr + size_t(k)] = val;
                        }
                    }
                }
            }

            Buffer d_lo_i8(lo_n), d_lo_s(lo_s), d_w_i8(w_n), d_w_s(w_s);
            Buffer d_xn_h(xn_n * sizeof(uint16_t));
            Buffer d_out_v1(out_n * sizeof(float)), d_out_v2(out_n * sizeof(float));
            d_lo_i8.put(lo_i8.data(), lo_n);
            d_w_i8.put(w_i8.data(), w_n);
            d_xn_h.put(xn_h.data(), xn_n * sizeof(uint16_t));
            ck(g::memset_async(d_out_v1.ptr, 0xFF, out_n * sizeof(float), s));
            ck(g::memset_async(d_out_v2.ptr, 0xFF, out_n * sizeof(float), s));

            md::gr_mpp_up_gate_mean_i8_raw(d_lo_i8.ptr, d_lo_s.ptr, d_w_i8.ptr, d_w_s.ptr,
                                           d_xn_h.ptr, d_out_v1.as(), n_embd, kHcLr, rows, s);
            md::gr_mpp_up_gate_mean_i8_v2_raw(d_lo_i8.ptr, d_lo_s.ptr, d_w_i8.ptr, d_w_s.ptr,
                                              d_xn_h.ptr, d_out_v2.as(), n_embd, kHcLr, rows, s);
            ck(g::stream_synchronize(s));

            const auto got_v1 = d_out_v1.read(out_n);
            const auto got_v2 = d_out_v2.read(out_n);

            size_t nonfin_v2 = 0;
            for (float v : got_v2) {
                if (!std::isfinite(v)) ++nonfin_v2;
            }

            std::vector<int> srows;
            if (rows <= 65 && n_embd <= 136) {
                srows.resize(size_t(rows));
                for (int t = 0; t < rows; ++t) srows[size_t(t)] = t;
            } else {
                for (int t : {0, 1, 15, 16, 31, 63, 64, rows / 2, rows - 2, rows - 1}) {
                    if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                        srows.push_back(t);
                    }
                }
            }
            std::vector<float> cpu_ref(srows.size() * size_t(n_embd));
            std::vector<float> v2_sub(srows.size() * size_t(n_embd));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const int8_t* lo_r = lo_i8.data() + size_t(t) * kHcLr;
                const double sa = double(lo_s[size_t(t)]);
                for (int d = 0; d < n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        const int8_t* w_r = w_i8.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * kHcLr;
                        int32_t dot_i = 0;
                        for (int k = 0; k < kHcLr; ++k) dot_i += int32_t(lo_r[k]) * int32_t(w_r[k]);
                        const double g_val = double(dot_i) * (sa * double(w_s[size_t(c) * size_t(n_embd) + size_t(d)]));
                        const double xv = double(ggml_fp16_to_fp32(
                            xn_h[(size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d)]));
                        acc += xv * sig64(g_val);
                    }
                    cpu_ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
                    v2_sub[ri * size_t(n_embd) + size_t(d)] = got_v2[size_t(t) * size_t(n_embd) + size_t(d)];
                }
            }

            const auto e_cpu = eval_err(v2_sub, cpu_ref);
            const auto e_v1 = eval_err(got_v2, got_v1);
            const bool v1_ok = extreme_gate ? (!e_v1.finite || e_v1.rel_err < 1e-5f) : (e_v1.finite && e_v1.rel_err < 1e-5f);
            const bool ok = (nonfin_v2 == 0) && e_cpu.finite && e_cpu.rel_err < 1e-5f && v1_ok;
            if (!ok) {
                std::printf("FAIL gr_i8_v2_raw [%s] r=%d ne=%d ext=%d | nonfin=%zu | vs_v1 rel=%.3e | vs_cpu rel=%.3e max=%.3e\n",
                            tag, rows, n_embd, int(extreme_gate), nonfin_v2, e_v1.rel_err, e_cpu.rel_err, e_cpu.max_abs);
                ++bad;
            }
            ++checks;
        };

        for (int n_embd : {64, 136, 2048}) {
            for (int rows : {1, 17, 63, 64, 65, 256}) {
                run_raw_case(rows, n_embd, false, "rand");
            }
        }
        for (int n_embd : {64, 136}) {
            for (int rows : {1, 65}) {
                run_raw_case(rows, n_embd, true, "extreme_gate_gt200");
            }
        }
    }

    // Part B: Full metal_gr_mpp_up_gate_mean with V2 override=1 vs V1 (V2 override=0) & CPU FP64 ref + zero extra VRAM.
    {
        struct FullCase {
            int rows;
            int n_embd;
            bool has_split;
        };
        const FullCase cases[] = {
            {128,   64, true},
            {128,   64, false},
            {129,  136, true},
            {256, 2048, true},
            {256, 2048, false},
        };

        for (const auto& tc : cases) {
            const int hc = 4, hc_lr = 256;
            const int hc_dim = hc * tc.n_embd;
            const int rows = tc.rows;
            auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
            auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn_h) v += 1.0f;
            auto lo_in_h = rand_vec(size_t(rows) * size_t(tc.has_split ? (hc_lr + hc) : hc_lr), rng, 2.0f);
            auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

            Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
            Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
            Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_lo_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
            Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
            Buffer d_mix_v1(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
            Buffer d_mix_v2(size_t(rows) * size_t(tc.n_embd) * sizeof(float));
            Buffer d_inj_v1(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_inj_v2(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_wup(w_up.raw.size());
            d_wup.put(w_up.raw.data(), w_up.raw.size());

            md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
            p::metal_prefill_a10_gr_set_override(1);
            p::metal_gr_prefill_i8_set_override(0);
            p::metal_gr_prefill_i8_v2_set_override(0);
            p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, tc.n_embd, hc, rows, eps, s, d_inv.as());
            ck(g::stream_synchronize(s));
            const auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
            const auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

            p::metal_gr_prefill_i8_set_override(1);
            p::metal_gr_prefill_i8_v2_set_override(0);
            ck(g::memset_async(d_mix_v1.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
            const bool ok1 = p::metal_gr_mpp_up_gate_mean(
                tc.has_split, d_lo_in.as(), d_lo_sc.ptr, tc.has_split ? d_inj_v1.as() : nullptr,
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_v1.as(), tc.n_embd, hc, hc_lr, rows, s);

            p::metal_gr_prefill_i8_v2_set_override(1);
            ck(g::memset_async(d_mix_v2.ptr, 0xFF, size_t(rows) * size_t(tc.n_embd) * sizeof(float), s));
            const size_t alloc_before = g::metal::current_allocated_bytes();
            const bool ok2 = p::metal_gr_mpp_up_gate_mean(
                tc.has_split, d_lo_in.as(), d_lo_sc.ptr, tc.has_split ? d_inj_v2.as() : nullptr,
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix_v2.as(), tc.n_embd, hc, hc_lr, rows, s);
            const size_t alloc_after = g::metal::current_allocated_bytes();
            ck(g::stream_synchronize(s));

            if (!ok1 || !ok2 || alloc_after != alloc_before) {
                std::printf("FAIL gr_i8_v2 full r=%d ne=%d split=%d: ok=%d/%d alloc_delta=%zd\n",
                            rows, tc.n_embd, int(tc.has_split), int(ok1), int(ok2),
                            static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before));
                ++bad;
                ++checks;
                continue;
            }
            if (d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
                std::printf("FAIL gr_i8_v2 full r=%d ne=%d: mqx_ mutated\n", rows, tc.n_embd);
                ++bad;
            }
            const auto mix_v1 = d_mix_v1.read(size_t(rows) * size_t(tc.n_embd));
            const auto mix_v2 = d_mix_v2.read(size_t(rows) * size_t(tc.n_embd));
            const auto e_v1 = eval_err(mix_v2, mix_v1);

            std::vector<int> srows;
            for (int t : {0, 1, 63, 64, rows / 2, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                    srows.push_back(t);
                }
            }
            std::vector<float> cpu_ref(srows.size() * size_t(tc.n_embd));
            std::vector<float> v2_sub(srows.size() * size_t(tc.n_embd));
            std::vector<double> lo_row(static_cast<size_t>(hc_lr));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const size_t lo_stride = size_t(tc.has_split ? (hc_lr + hc) : hc_lr);
                for (int k = 0; k < hc_lr; ++k) {
                    const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                    lo_row[size_t(k)] = v * sig64(v);
                }
                for (int d = 0; d < tc.n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < hc; ++c) {
                        const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(tc.n_embd) + size_t(d);
                        const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                            double(wn_h[size_t(c) * size_t(tc.n_embd) + size_t(d)]);
                        const float* wu = w_up.fp32.data() + (size_t(c) * size_t(tc.n_embd) + size_t(d)) * size_t(hc_lr);
                        double g_val = 0.0;
                        for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                        acc += xn_v * sig64(g_val);
                    }
                    cpu_ref[ri * size_t(tc.n_embd) + size_t(d)] = float(0.25 * acc);
                    v2_sub[ri * size_t(tc.n_embd) + size_t(d)] = mix_v2[size_t(t) * size_t(tc.n_embd) + size_t(d)];
                }
            }
            const auto e_cpu = eval_err(v2_sub, cpu_ref);
            bool inj_ok = true;
            if (tc.has_split) {
                inj_ok = (d_inj_v1.read<uint32_t>(size_t(rows) * 4u) == d_inj_v2.read<uint32_t>(size_t(rows) * 4u));
            }
            const bool ok = e_v1.finite && e_v1.rel_err < 1e-5f && e_cpu.finite && e_cpu.cos >= 0.999 &&
                            e_cpu.rel_err <= 0.025f && inj_ok;
            std::printf("%s gr_i8_v2 full r=%3d ne=%4d split=%d | vs_v1 rel=%.3e | vs_cpu cos=%.6f rel=%.3e\n",
                        ok ? "PASS" : "FAIL", rows, tc.n_embd, int(tc.has_split),
                        e_v1.rel_err, e_cpu.cos, e_cpu.rel_err);
            if (!ok) ++bad;
            ++checks;
        }
    }

    // Part C: Clean fallback to V1 when V2 preconditions aren't met (hc_lr=512, n_embd%8!=0, 8B-aligned xn_h).
    {
        md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(1);
        struct FallbackCase {
            int rows;
            int n_embd;
            int hc_lr;
            size_t xn_pad_halfs;
            const char* tag;
        };
        const FallbackCase fcs[] = {
            {256,  64, 512, 0u, "hc_lr_512"},
            {128, 132, 256, 0u, "n_embd_nonmul8"},
            {128,  64, 256, 4u, "xn_8b_align"},
        };
        for (const auto& fc : fcs) {
            const int hc = 4, hc_dim = hc * fc.n_embd;
            auto lo_in = rand_vec(size_t(fc.rows) * size_t(fc.hc_lr + hc), rng, 1.5f);
            auto w_up = make_q8_weight(fc.hc_lr, hc_dim, rng, 0.10f);
            auto xn_f = rand_vec(size_t(fc.rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> xn_h(fc.xn_pad_halfs + xn_f.size(), 0u);
            for (size_t i = 0; i < xn_f.size(); ++i) xn_h[fc.xn_pad_halfs + i] = ggml_fp32_to_fp16(xn_f[i]);

            Buffer d_lo_in(lo_in), d_lo_sc(size_t(fc.rows) * size_t(fc.hc_lr + hc) * sizeof(float));
            Buffer d_wup(w_up.raw.size()), d_gate(size_t(fc.rows) * size_t(hc_dim) * sizeof(float));
            Buffer d_xn(xn_h.size() * sizeof(uint16_t));
            Buffer d_m1(size_t(fc.rows) * size_t(fc.n_embd) * sizeof(float));
            Buffer d_m2(size_t(fc.rows) * size_t(fc.n_embd) * sizeof(float));
            d_wup.put(w_up.raw.data(), w_up.raw.size());
            d_xn.put(xn_h.data(), xn_h.size() * sizeof(uint16_t));
            const void* xn_ptr = d_xn.as<uint16_t>() + fc.xn_pad_halfs;

            p::metal_gr_prefill_i8_v2_set_override(0);
            const bool ok1 = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, nullptr, d_wup.ptr, d_gate.ptr, xn_ptr,
                d_m1.as(), fc.n_embd, hc, fc.hc_lr, fc.rows, s);
            p::metal_gr_prefill_i8_v2_set_override(1);
            const bool ok2 = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, nullptr, d_wup.ptr, d_gate.ptr, xn_ptr,
                d_m2.as(), fc.n_embd, hc, fc.hc_lr, fc.rows, s);
            ck(g::stream_synchronize(s));
            const bool eq = ok1 && ok2 &&
                (d_m1.read<uint32_t>(size_t(fc.rows) * size_t(fc.n_embd)) ==
                 d_m2.read<uint32_t>(size_t(fc.rows) * size_t(fc.n_embd)));
            if (!eq) {
                std::printf("FAIL gr_i8_v2 fallback [%s]: ok=%d/%d or output mismatch\n", fc.tag, int(ok1), int(ok2));
                ++bad;
            }
            ++checks;
        }
    }

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean INT8 V2 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 4d) TileQ8_0_K8 parity for gr_mpp_dequant_q8_0_to_i8_k256_raw(is_k8=true), planar_q8_k8_dq_to_f16,
//     format/alignment rejection guards, and end-to-end metal_gr_mpp_up_gate_mean across FP16, INT8 V1, and INT8 V2.
int test_q8_k8_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    const float eps = 1e-6f;
    std::mt19937 rng(25282026u);

    md::set_prefill_a10_for_test(1, 0, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);

    // 1) Raw kernel parity: poly_a10_dequant_q8_0_k8_to_i8_k256 must be bit-exact with poly_a10_dequant_q8_0_to_i8_k256,
    //    and planar_q8_k8_dq_to_f16 must match CPU FP32 reference.
    {
        const int no = 1024, ni = 256;
        auto w_up = make_q8_weight(ni, no, rng, 0.12f);
        Buffer d_raw(w_up.raw.size()), d_k8(w_up.raw.size());
        d_raw.put(w_up.raw.data(), w_up.raw.size());
        d_k8.put(w_up.raw.data(), w_up.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_k8.ptr, ni, no, s);

        Buffer i8_raw(size_t(no) * size_t(ni)), i8_k8(size_t(no) * size_t(ni));
        Buffer s_raw(size_t(no) * sizeof(float)), s_k8(size_t(no) * sizeof(float));
        Buffer f16_k8(size_t(no) * size_t(ni) * sizeof(uint16_t));
        md::gr_mpp_dequant_q8_0_to_i8_k256_raw(d_raw.ptr, i8_raw.ptr, s_raw.ptr, no, ni, s, /*is_k8=*/false);
        md::gr_mpp_dequant_q8_0_to_i8_k256_raw(d_k8.ptr, i8_k8.ptr, s_k8.ptr, no, ni, s, /*is_k8=*/true);
        p::planar_q8_k8_dq_to_f16(d_k8.ptr, f16_k8.ptr, no, ni, s);
        ck(g::stream_synchronize(s));

        if (i8_raw.read<int8_t>(size_t(no) * size_t(ni)) != i8_k8.read<int8_t>(size_t(no) * size_t(ni)) ||
            s_raw.read<uint32_t>(size_t(no)) != s_k8.read<uint32_t>(size_t(no))) {
            std::printf("FAIL q8_k8 raw gr_mpp_dequant_q8_0_k8_to_i8_k256 mismatch vs raw Q8_0\n");
            ++bad;
        }
        auto got_f32 = fp16_to_f32_vec(f16_k8.read<uint16_t>(size_t(no) * size_t(ni)));
        auto e = eval_err(got_f32, w_up.fp32);
        if (!e.finite || e.max_abs > 5e-3f) {
            std::printf("FAIL q8_k8 raw planar_q8_k8_dq_to_f16: finite=%d max=%.4e\n", int(e.finite), e.max_abs);
            ++bad;
        }
        if (bad == 0) {
            std::printf("PASS q8_k8 raw dequant (i8_k256 bit-exact vs Q8_0, dq_to_f16 max=%.3e)\n", e.max_abs);
        }
    }

    // 2) End-to-end metal_gr_mpp_up_gate_mean on GPU-repacked TileQ8_0_K8 weights across FP16, INT8 V1, and INT8 V2,
    //    plus fail-closed rejection on non-k8 planar format (Q6_K_N8) and misaligned Q8_0_K8 pointer.
    {
        const int rows = 256, n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256;
        auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto lo_in_h = rand_vec(size_t(rows) * size_t(hc_lr + hc), rng, 2.0f);
        auto w_up = make_q8_weight(hc_lr, hc_dim, rng, 0.10f);

        Buffer d_r(r_h), d_wn(wn_h), d_lo_in(lo_in_h);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_lo_sc(size_t(rows) * size_t(hc_lr + hc) * sizeof(float));
        Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_wup(w_up.raw.size() + 16u);
        d_wup.put(w_up.raw.data(), w_up.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wup.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        // Fail-closed guard: Q6_K_N8 registration must be rejected for Q8_0 w_up.
        p::metal_planar_pack_register(d_wup.ptr, w_up.raw.size(), p::PlanarPackFormat::Q6_K_N8, hc_lr, hc_dim);
        if (p::metal_gr_mpp_up_gate_mean(true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                                         d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                         n_embd, hc, hc_lr, rows, s)) {
            std::printf("FAIL q8_k8: Q6_K_N8 must fail closed\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(d_wup.ptr, w_up.raw.size());

        // Fail-closed guard: misaligned Q8_0_K8 pointer must be rejected.
        void* mis_wup = static_cast<uint8_t*>(d_wup.ptr) + 8u;
        p::metal_planar_pack_register(mis_wup, w_up.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        if (p::metal_gr_mpp_up_gate_mean(true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                                         mis_wup, d_gate.ptr, d_mq.ptr, d_mix.as(),
                                         n_embd, hc, hc_lr, rows, s)) {
            std::printf("FAIL q8_k8: misaligned Q8_0_K8 pointer must fail closed\n");
            ++bad;
        }
        p::metal_planar_pack_unregister_range(mis_wup, w_up.raw.size());

        p::metal_planar_pack_register(d_wup.ptr, w_up.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        p::metal_gr_prefill_i8_set_override(0);
        p::metal_gr_prefill_i8_v2_set_override(0);
        p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as());
        ck(g::stream_synchronize(s));
        auto inv_host = d_inv.read(size_t(rows) * size_t(hc));

        std::vector<int> srows = {0, 1, 31, 64, rows / 2, rows - 2, rows - 1};
        std::vector<float> cpu_ref(srows.size() * size_t(n_embd));
        std::vector<double> lo_row(static_cast<size_t>(hc_lr));
        for (size_t ri = 0; ri < srows.size(); ++ri) {
            const int t = srows[ri];
            for (int k = 0; k < hc_lr; ++k) {
                const double v = double(lo_in_h[size_t(t) * size_t(hc_lr + hc) + size_t(k)]) * 0.25;
                lo_row[size_t(k)] = v * sig64(v);
            }
            for (int d = 0; d < n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d);
                    const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                        double(wn_h[size_t(c) * size_t(n_embd) + size_t(d)]);
                    const float* wu = w_up.fp32.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                    double g_val = 0.0;
                    for (int k = 0; k < hc_lr; ++k) g_val += double(wu[k]) * lo_row[size_t(k)];
                    acc += xn_v * sig64(g_val);
                }
                cpu_ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
            }
        }

        const struct { int i8; int v2; const char* tag; float rel_lim; } modes[] = {
            {0, 0, "FP16",    2e-3f},
            {1, 0, "INT8_V1", 0.025f},
            {1, 1, "INT8_V2", 0.025f},
        };
        for (const auto& m : modes) {
            p::metal_gr_prefill_i8_set_override(m.i8);
            p::metal_gr_prefill_i8_v2_set_override(m.v2);
            ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(n_embd) * sizeof(float), s));
            const bool ran = p::metal_gr_mpp_up_gate_mean(
                true, d_lo_in.as(), d_lo_sc.ptr, d_inj.as(),
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(),
                n_embd, hc, hc_lr, rows, s);
            ck(g::stream_synchronize(s));
            if (!ran) {
                std::printf("FAIL q8_k8 gr_mpp_up_gate_mean(%s) returned false\n", m.tag);
                ++bad;
                continue;
            }
            auto mix_got = d_mix.read(size_t(rows) * size_t(n_embd));
            std::vector<float> got_sub(srows.size() * size_t(n_embd));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                std::memcpy(got_sub.data() + ri * size_t(n_embd),
                            mix_got.data() + size_t(srows[ri]) * size_t(n_embd),
                            size_t(n_embd) * sizeof(float));
            }
            auto e = eval_err(got_sub, cpu_ref);
            const bool ok = e.finite && e.cos >= 0.999 && e.rel_err <= m.rel_lim;
            std::printf("%s q8_k8 gr_mpp_up_gate_mean (%s): cos=%.6f rel=%.3e max=%.3e\n",
                        ok ? "PASS" : "FAIL", m.tag, e.cos, e.rel_err, e.max_abs);
            if (!ok) ++bad;
        }
        p::metal_planar_pack_unregister_range(d_wup.ptr, w_up.raw.size());
    }

    p::metal_gr_prefill_i8_v2_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    md::set_prefill_a10_for_test(-1);
    return bad;
}

// 4e) Live GPU parity for 0-TGSM 64x64 SG=8 FP16 poly_gr_up_gate_mean_mpp_64x64_sg8_f16 (including non-multiple-of-64
//     tail rows) and end-to-end metal_gr_mpp_up_gate_mean on synthetic apple9-m4-16g topology.
int test_up_gate_mean_f16_64x64_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    constexpr int kHc = 4;
    constexpr int kHcLr = 256;
    std::mt19937 rng(646408u);

    // Part A: Raw 64x64 SG=8 FP16 kernel vs independent FP64 CPU reference on exact-sized buffers.
    for (int n_embd : {64, 256, 2048}) {
        const size_t w_n = size_t(kHc) * size_t(n_embd) * size_t(kHcLr);
        auto w_f = rand_vec(w_n, rng, 0.12f);
        std::vector<uint16_t> w_h(w_n);
        std::vector<float> w_q(w_n);
        for (size_t i = 0; i < w_n; ++i) {
            w_h[i] = ggml_fp32_to_fp16(w_f[i]);
            w_q[i] = ggml_fp16_to_fp32(w_h[i]);
        }
        Buffer d_w(w_n * sizeof(uint16_t));
        d_w.put(w_h.data(), w_n * sizeof(uint16_t));

        for (int rows : {32, 63, 64, 65, 127, 256}) {
            const size_t lo_n = size_t(rows) * size_t(kHcLr);
            const size_t xn_n = size_t(rows) * size_t(kHc) * size_t(n_embd);
            const size_t out_n = size_t(rows) * size_t(n_embd);
            auto lo_f = rand_vec(lo_n, rng, 1.2f);
            auto xn_f = rand_vec(xn_n, rng, 1.5f);
            std::vector<uint16_t> lo_h(lo_n), xn_h(xn_n);
            std::vector<float> lo_q(lo_n), xn_q(xn_n);
            for (size_t i = 0; i < lo_n; ++i) {
                lo_h[i] = ggml_fp32_to_fp16(lo_f[i]);
                lo_q[i] = ggml_fp16_to_fp32(lo_h[i]);
            }
            for (size_t i = 0; i < xn_n; ++i) {
                xn_h[i] = ggml_fp32_to_fp16(xn_f[i]);
                xn_q[i] = ggml_fp16_to_fp32(xn_h[i]);
            }

            Buffer d_lo(lo_n * sizeof(uint16_t));
            Buffer d_xn(xn_n * sizeof(uint16_t));
            Buffer d_out(out_n * sizeof(float));
            d_lo.put(lo_h.data(), lo_n * sizeof(uint16_t));
            d_xn.put(xn_h.data(), xn_n * sizeof(uint16_t));
            ck(g::memset_async(d_out.ptr, 0xFF, out_n * sizeof(float), s));

            md::gr_mpp_up_gate_mean_f16_64x64_raw(d_lo.ptr, d_w.ptr, d_xn.ptr, d_out.as(),
                                                  n_embd, kHcLr, rows, s);
            ck(g::stream_synchronize(s));
            auto got = d_out.read(out_n);

            size_t full_nonfin = 0;
            for (float v : got) if (!std::isfinite(v)) ++full_nonfin;

            std::vector<int> srows;
            if (n_embd <= 256) {
                srows.resize(size_t(rows));
                for (int t = 0; t < rows; ++t) srows[size_t(t)] = t;
            } else {
                for (int t : {0, 1, 31, 32, 62, 63, 64, rows / 2, rows - 2, rows - 1}) {
                    if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                        srows.push_back(t);
                    }
                }
            }
            std::vector<float> ref(srows.size() * size_t(n_embd));
            std::vector<float> sub(srows.size() * size_t(n_embd));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const float* lo_r = lo_q.data() + size_t(t) * size_t(kHcLr);
                for (int d = 0; d < n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < kHc; ++c) {
                        const float* wu = w_q.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(kHcLr);
                        double gv = 0.0;
                        for (int k = 0; k < kHcLr; ++k) gv += double(lo_r[k]) * double(wu[k]);
                        const double xv = double(xn_q[(size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d)]);
                        acc += xv * sig64(std::clamp(gv, -80.0, 80.0));
                    }
                    ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
                    sub[ri * size_t(n_embd) + size_t(d)] = got[size_t(t) * size_t(n_embd) + size_t(d)];
                }
            }
            const auto e = eval_err(sub, ref);
            const bool ok = (full_nonfin == 0) && e.finite && e.max_abs < 1e-3f && e.cos >= 0.999999;
            if (!ok) {
                std::printf("FAIL gr_f16_64x64_raw r=%d ne=%d | nonfin=%zu max=%.3e rel=%.3e cos=%.8f\n",
                            rows, n_embd, full_nonfin, e.max_abs, e.rel_err, e.cos);
                ++bad;
            }
            ++checks;
        }
    }

    // Part B: Full metal_gr_mpp_up_gate_mean under synthetic apple9-m4-16g topology (dispatches 64x64 SG=8 FP16,
    //         keeping metal_prefill_a10_gr_enabled() == false, metal_gr_prefill_i8_enabled() == false, 0 B extra VRAM).
    {
        struct Apple9Guard {
            ~Apple9Guard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
                md::set_prefill_a10_for_test(-1);
                p::metal_prefill_a10_gr_set_override(-1);
                p::metal_gr_prefill_i8_set_override(-1);
            }
        } a9g;
        md::MetalHwTopo m4_16g{};
        m4_16g.is_apple10 = false;
        m4_16g.gpu_gen = 16;
        m4_16g.gpu_cores = 10;
        m4_16g.host_ram_bytes = uint64_t(16) << 30;
        md::set_hw_topo_override_for_test(&m4_16g);
        md::set_metal_autotune_override_for_test(1);
        md::set_prefill_a10_for_test(0, 0, false);
        p::metal_prefill_a10_gr_set_override(1);
        p::metal_gr_prefill_i8_set_override(-1);

        if (p::metal_prefill_a10_gr_enabled() || p::metal_gr_prefill_i8_enabled() ||
            !p::metal_prefill_gr_f16_enabled()) {
            std::printf("FAIL gr_f16_64x64 apple9-m4-16g policy mismatch (a10_gr=%d i8=%d gr_f16=%d)\n",
                        int(p::metal_prefill_a10_gr_enabled()), int(p::metal_gr_prefill_i8_enabled()),
                        int(p::metal_prefill_gr_f16_enabled()));
            ++bad;
        }

        const int n_embd = 2048;
        const int hc_dim = kHc * n_embd;
        const float eps = 1e-6f;
        auto wn_h = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn_h) v += 1.0f;
        auto w_up = make_q8_weight(kHcLr, hc_dim, rng, 0.10f);
        Buffer d_wn(wn_h), d_wup(w_up.raw.size());
        d_wup.put(w_up.raw.data(), w_up.raw.size());

        for (int rows : {128, 129, 256, 257}) {
            const bool has_split = ((rows & 1) == 0);
            auto r_h = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.2f);
            auto lo_in_h = rand_vec(size_t(rows) * size_t(has_split ? (kHcLr + kHc) : kHcLr), rng, 2.0f);
            Buffer d_r(r_h), d_lo_in(lo_in_h);
            Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
            Buffer d_inv(size_t(rows) * size_t(kHc) * sizeof(float));
            Buffer d_lo_sc(size_t(rows) * size_t(kHcLr + kHc) * sizeof(float));
            Buffer d_gate(size_t(rows) * size_t(hc_dim) * sizeof(float));
            Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
            Buffer d_inj(size_t(rows) * size_t(kHc) * sizeof(float));

            p::q4_gr_norm_half(d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, kHc, rows, eps, s, d_inv.as());
            ck(g::stream_synchronize(s));
            auto mq_before = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
            auto inv_host = d_inv.read(size_t(rows) * size_t(kHc));

            ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(n_embd) * sizeof(float), s));
            const size_t alloc_before = g::metal::current_allocated_bytes();
            const bool ran = p::metal_gr_mpp_up_gate_mean(
                has_split, d_lo_in.as(), d_lo_sc.ptr, has_split ? d_inj.as() : nullptr,
                d_wup.ptr, d_gate.ptr, d_mq.ptr, d_mix.as(), n_embd, kHc, kHcLr, rows, s);
            const size_t alloc_after = g::metal::current_allocated_bytes();
            ck(g::stream_synchronize(s));

            if (!ran || alloc_after != alloc_before ||
                d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim)) != mq_before) {
                std::printf("FAIL gr_f16_64x64 apple9 full r=%d split=%d: ran=%d alloc_delta=%zd\n",
                            rows, int(has_split), int(ran),
                            static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before));
                ++bad;
                ++checks;
                continue;
            }
            auto mix_got = d_mix.read(size_t(rows) * size_t(n_embd));
            std::vector<int> srows;
            for (int t : {0, 1, 63, 64, 127, rows - 2, rows - 1}) {
                if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end()) {
                    srows.push_back(t);
                }
            }
            std::vector<float> cpu_ref(srows.size() * size_t(n_embd));
            std::vector<float> sub_got(srows.size() * size_t(n_embd));
            std::vector<double> lo_row(static_cast<size_t>(kHcLr));
            for (size_t ri = 0; ri < srows.size(); ++ri) {
                const int t = srows[ri];
                const size_t lo_stride = size_t(has_split ? (kHcLr + kHc) : kHcLr);
                for (int k = 0; k < kHcLr; ++k) {
                    const double v = double(lo_in_h[size_t(t) * lo_stride + size_t(k)]) * 0.25;
                    lo_row[size_t(k)] = v * sig64(v);
                }
                for (int d = 0; d < n_embd; ++d) {
                    double acc = 0.0;
                    for (int c = 0; c < kHc; ++c) {
                        const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d);
                        const double xn_v = double(r_h[x_off]) * double(inv_host[size_t(t) * 4u + size_t(c)]) *
                                            double(wn_h[size_t(c) * size_t(n_embd) + size_t(d)]);
                        const float* wu = w_up.fp32.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(kHcLr);
                        double gv = 0.0;
                        for (int k = 0; k < kHcLr; ++k) gv += double(wu[k]) * lo_row[size_t(k)];
                        acc += xn_v * sig64(gv);
                    }
                    cpu_ref[ri * size_t(n_embd) + size_t(d)] = float(0.25 * acc);
                    sub_got[ri * size_t(n_embd) + size_t(d)] = mix_got[size_t(t) * size_t(n_embd) + size_t(d)];
                }
            }
            const auto e = eval_err(sub_got, cpu_ref);
            const bool ok = e.finite && e.rel_err < 2e-3f && e.cos >= 0.99999;
            std::printf("%s gr_f16_64x64 apple9 full r=%3d split=%d | max=%.3e rel=%.3e cos=%.8f\n",
                        ok ? "PASS" : "FAIL", rows, int(has_split), e.max_abs, e.rel_err, e.cos);
            if (!ok) ++bad;
            ++checks;
        }
    }

    if (bad == 0) {
        std::printf("PASS gr_mpp_up_gate_mean_f16_64x64_sg8 parity: %d/%d cases passed\n", checks, checks);
    }
    return bad;
}

// 9) Sub-3a parity: inline 4-row hc_inject inside poly_a10_gr_{write_}norm_half_4s_i8 (raw Q8_0 + TileQ8_0_K8)
//    + zero-dead-col [256, 8192] gr_down via Mmq::mul + fail-closed eligibility guards.
int test_sub3a_inline_inject_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    std::mt19937 rng(0x3A3A1001u);

    struct Guard {
        ~Guard() {
            p::clear_dense_i8_prequant();
            md::set_prefill_a10_for_test(-1);
            p::metal_prefill_a10_gr_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_gr_prefill_a10_ultra_fuse_set_override(-1);
            md::set_dense_i8_mode(-1);
            p::set_dense_i8_x_cache_enabled(false);
        }
    } g_guard;
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_a10_ultra_fuse_set_override(1);
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    p::set_dense_i8_x_cache_enabled(true);

    const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256, n_out_full = hc_lr + hc;
    const float eps = 1e-6f;
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    auto w_di = make_q8_weight(hc_dim, n_out_full, rng, 0.08f);

    Buffer d_wn(wn);
    Buffer d_w_raw(w_di.raw.size());
    d_w_raw.put(w_di.raw.data(), w_di.raw.size());

    Buffer d_w_k8(w_di.raw.size());
    d_w_k8.put(w_di.raw.data(), w_di.raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w_k8.ptr, hc_dim, n_out_full, s);
    ck(g::stream_synchronize(s));
    p::metal_planar_pack_register(d_w_k8.ptr, w_di.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, n_out_full);
    struct UnregK8 {
        void* p_buf;
        size_t sz;
        ~UnregK8() { p::metal_planar_pack_unregister_range(p_buf, sz); }
    } unreg_k8{d_w_k8.ptr, w_di.raw.size()};

    // Part A: Raw launcher & high-level API across both Q8_0 and TileQ8_0_K8, rows in {16,32,63,64,129,256,4096}.
    const int kRowsList[] = {16, 32, 63, 64, 129, 256, 4096};
    for (int rows : kRowsList) {
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.1f);
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.2f);
        Buffer d_bo(bo), d_pinj(pinj);
        Buffer d_r_ref(r0), d_r_got(r0);
        Buffer d_mq_ref(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_mq_got(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv_ref(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inv_got(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_xn_ref(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_xn_got(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_i8_ref(size_t(rows) * size_t(hc_dim));
        Buffer d_i8_got(size_t(rows) * size_t(hc_dim));
        Buffer d_xs_ref(size_t(rows) * sizeof(float));
        Buffer d_xs_got(size_t(rows) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

        for (bool is_k8 : {false, true}) {
            void* w_ptr = is_k8 ? d_w_k8.ptr : d_w_raw.ptr;
            // Test all 4 (write_prev x with_inv) variants for rows <= 256, and representative pair for 4096.
            for (bool write_prev : {false, true}) {
                for (bool with_inv : {true, false}) {
                    if (rows == 4096 && !with_inv) continue;
                    d_r_ref.put(r0.data(), r0.size() * sizeof(float));
                    d_r_got.put(r0.data(), r0.size() * sizeof(float));
                    ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));

                    const p::MetalGrInlineInj inj{w_ptr, 8, 1.0f, hc_dim, n_out_full, hc_lr, d_inj.as()};
                    if (write_prev) {
                        md::gr_mpp_write_norm_half_4s_i8_raw(
                            d_r_ref.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            d_i8_ref.ptr, d_xs_ref.as(), n_embd, rows, eps, s,
                            with_inv ? d_inv_ref.as() : nullptr);
                        md::gr_mpp_write_norm_half_4s_i8_inj_raw(
                            d_r_got.as(), d_bo.as(), d_pinj.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                            d_i8_got.ptr, d_xs_got.as(), inj, is_k8, n_embd, rows, eps, s,
                            with_inv ? d_inv_got.as() : nullptr);
                    } else {
                        md::gr_mpp_norm_half_4s_i8_raw(
                            d_r_ref.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                            d_i8_ref.ptr, d_xs_ref.as(), n_embd, rows, eps, s,
                            with_inv ? d_inv_ref.as() : nullptr);
                        md::gr_mpp_norm_half_4s_i8_inj_raw(
                            d_r_got.as(), d_wn.as(),
                            with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
                            d_i8_got.ptr, d_xs_got.as(), inj, is_k8, n_embd, rows, eps, s,
                            with_inv ? d_inv_got.as() : nullptr);
                    }
                    ck(g::stream_synchronize(s));

                    // Verify r_io is bit-exact and mq/i8/xs/inv/xn match within 1-ULP contiguous-pair reduction.
                    bool ok = true;
                    if (write_prev && d_r_ref.read<uint32_t>(r0.size()) != d_r_got.read<uint32_t>(r0.size())) ok = false;
                    const auto emq_i = eval_err(fp16_to_f32_vec(d_mq_got.read<uint16_t>(r0.size())),
                                                fp16_to_f32_vec(d_mq_ref.read<uint16_t>(r0.size())));
                    const auto exs_i = eval_err(d_xs_got.read(size_t(rows)), d_xs_ref.read(size_t(rows)));
                    if (!emq_i.finite || emq_i.rel_err >= 1e-4f || !exs_i.finite || exs_i.max_abs >= 1e-4f) ok = false;
                    const auto i8_g = d_i8_got.read<int8_t>(r0.size());
                    const auto i8_r = d_i8_ref.read<int8_t>(r0.size());
                    for (size_t i = 0; i < i8_g.size(); ++i) {
                        if (std::abs(int(i8_g[i]) - int(i8_r[i])) > 1) { ok = false; break; }
                    }
                    if (with_inv) {
                        const auto einv = eval_err(d_inv_got.read(size_t(rows) * 4u), d_inv_ref.read(size_t(rows) * 4u));
                        if (!einv.finite || einv.max_abs >= 1e-5f) ok = false;
                    } else {
                        const auto exn = eval_err(d_xn_got.read(r0.size()), d_xn_ref.read(r0.size()));
                        if (!exn.finite || exn.max_abs >= 1e-4f) ok = false;
                    }

                    // Verify out_inj vs FP64 CPU reference (full finite check + sampled exact dot check).
                    auto inj_got = d_inj.read(size_t(rows) * size_t(hc));
                    size_t nonfin = 0;
                    for (float v : inj_got) if (!std::isfinite(v)) ++nonfin;
                    auto r_after = write_prev ? d_r_got.read(r0.size()) : r0;
                    auto inv_h = with_inv ? d_inv_got.read(size_t(rows) * 4u) : std::vector<float>{};
                    auto xn_h = with_inv ? std::vector<float>{} : d_xn_got.read(r0.size());

                    std::vector<int> srows;
                    for (int t : {0, 1, 15, 31, 62, 63, 128, rows / 2, rows - 2, rows - 1}) {
                        if (t >= 0 && t < rows && std::find(srows.begin(), srows.end(), t) == srows.end())
                            srows.push_back(t);
                    }
                    std::vector<float> sub_got(srows.size() * size_t(hc));
                    std::vector<float> sub_ref(srows.size() * size_t(hc));
                    for (size_t ri = 0; ri < srows.size(); ++ri) {
                        const int t = srows[ri];
                        for (int r = 0; r < hc; ++r) {
                            const float* wr = w_di.fp32.data() + size_t(hc_lr + r) * size_t(hc_dim);
                            double acc = 0.0;
                            for (int c = 0; c < hc; ++c) {
                                const float inv_v = with_inv ? inv_h[size_t(t) * 4u + size_t(c)] : 1.0f;
                                for (int d = 0; d < n_embd; ++d) {
                                    const size_t x_off = (size_t(t) * 4u + size_t(c)) * size_t(n_embd) + size_t(d);
                                    const double yv = with_inv
                                        ? (double(r_after[x_off]) * double(inv_v) * double(wn[size_t(c) * size_t(n_embd) + size_t(d)]))
                                        : double(xn_h[x_off]);
                                    acc += yv * double(wr[size_t(c) * size_t(n_embd) + size_t(d)]);
                                }
                            }
                            sub_ref[ri * size_t(hc) + size_t(r)] = float(acc);
                            sub_got[ri * size_t(hc) + size_t(r)] = inj_got[size_t(t) * size_t(hc) + size_t(r)];
                        }
                    }
                    const auto e = eval_err(sub_got, sub_ref);
                    if (!ok || nonfin > 0 || !e.finite || e.max_abs >= 1e-4f) {
                        std::printf("FAIL sub3a_inj k8=%d r=%d wp=%d inv=%d | bit_ok=%d nonfin=%zu max=%.3e\n",
                                    int(is_k8), rows, int(write_prev), int(with_inv), int(ok), nonfin, e.max_abs);
                        ++bad;
                    }
                    ++checks;
                }
            }
        }
    }

    // Part B: High-level API + Mmq::mul [256, 8192] zero-dead-col + fail-closed guards.
    {
        const int rows = 256;
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
        auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.4f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        Buffer d_r(r0), d_bo(bo), d_pinj(pinj);
        Buffer d_mq(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_lo(size_t(rows) * size_t(hc_lr) * sizeof(float));

        p::Mmq mmq;
        p::MetalGrInlineInj inj{d_w_k8.ptr, 8, 1.0f, hc_dim, n_out_full, hc_lr, d_inj.as()};
        bool inj_done = false;
        const bool ran = p::metal_gr_mpp_write_norm_half_4s(
            d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), nullptr, d_mq.ptr,
            n_embd, hc, rows, eps, s, d_inv.as(), &inj, &inj_done);
        {
            p::DenseI8EpochScope ep(0x3A256001ULL);
            mmq.mul(d_w_k8.ptr, 8, hc_lr, hc_dim, 0, 1, d_mq.ptr, nullptr, nullptr, rows, rows, d_lo.as(), hc_lr, s);
        }
        ck(g::stream_synchronize(s));
        auto lo_got = d_lo.read(size_t(rows) * size_t(hc_lr));
        auto mq_h = d_mq.read<uint16_t>(size_t(rows) * size_t(hc_dim));
        std::vector<float> sub_got(static_cast<size_t>(hc_lr)), sub_ref(static_cast<size_t>(hc_lr));
        for (int j = 0; j < hc_lr; ++j) {
            double acc = 0.0;
            const float* wj = w_di.fp32.data() + size_t(j) * size_t(hc_dim);
            for (int k = 0; k < hc_dim; ++k) acc += double(ggml_fp16_to_fp32(mq_h[size_t(k)])) * double(wj[k]);
            sub_ref[size_t(j)] = float(acc);
            sub_got[size_t(j)] = lo_got[size_t(j)];
        }
        const auto e_lo = eval_err(sub_got, sub_ref);
        if (!ran || !inj_done || !e_lo.finite || e_lo.cos < 0.999 || e_lo.rel_err > 0.025f) {
            std::printf("FAIL sub3a high-level + mmq[256,8192]: ran=%d inj_done=%d cos=%.6f rel=%.3e\n",
                        int(ran), int(inj_done), e_lo.cos, e_lo.rel_err);
            ++bad;
        }
        ++checks;

        // Fail-closed guard: bad type/scale/n_out/out_inj==nullptr -> inj_done == false while norm succeeds.
        p::MetalGrInlineInj bad_inj = inj;
        bad_inj.w_n_out = hc_lr + 2;
        bool inj_bad = true;
        const bool ran2 = p::metal_gr_mpp_norm_half_4s(
            d_r.as(), d_wn.as(), nullptr, d_mq.ptr, n_embd, hc, rows, eps, s, d_inv.as(), &bad_inj, &inj_bad);
        ck(g::stream_synchronize(s));
        md::dense_i8_clear_prequant_for_x(d_mq.ptr);
        if (!ran2 || inj_bad) {
            std::printf("FAIL sub3a fail-closed n_out guard: ran=%d inj_done=%d\n", int(ran2), int(inj_bad));
            ++bad;
        }
        ++checks;
    }

    if (bad == 0) {
        std::printf("PASS sub3a_inline_inject_parity (Q8_0 + TileQ8_0_K8 + [256,8192] gr_down): %d/%d cases passed\n",
                    checks, checks);
    }
    return bad;
}

// 10) Sub-3b parity: shexp_gate_sig_f32 + fused gr_write_norm_half_4s_i8_combine (+ inline hc_inject)
//     + fail-safe moe_combine_f16_sg flush + MetalDeferredMoeCombine RAII lease release.
int test_sub3b_fused_combine_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    std::mt19937 rng(0x3B3B2002u);

    struct Guard {
        ~Guard() {
            p::clear_dense_i8_prequant();
            md::set_prefill_a10_for_test(-1);
            p::metal_prefill_a10_gr_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_gr_prefill_a10_ultra_fuse_set_override(-1);
            md::set_dense_i8_mode(-1);
            p::set_dense_i8_x_cache_enabled(false);
        }
    } g_guard;
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_a10_ultra_fuse_set_override(1);
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    p::set_dense_i8_x_cache_enabled(true);

    const int n_embd = 2048, hc = 4, hc_dim = hc * n_embd, hc_lr = 256, n_out_full = hc_lr + hc;
    const float eps = 1e-6f;
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    auto w_shg = rand_vec(size_t(n_embd), rng, 0.08f);
    auto w_di = make_q8_weight(hc_dim, n_out_full, rng, 0.08f);

    Buffer d_wn(wn), d_wshg(w_shg);
    Buffer d_w_k8(w_di.raw.size());
    d_w_k8.put(w_di.raw.data(), w_di.raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w_k8.ptr, hc_dim, n_out_full, s);
    ck(g::stream_synchronize(s));
    p::metal_planar_pack_register(d_w_k8.ptr, w_di.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, n_out_full);
    struct UnregK8 {
        void* p_buf;
        size_t sz;
        ~UnregK8() { p::metal_planar_pack_unregister_range(p_buf, sz); }
    } unreg_k8{d_w_k8.ptr, w_di.raw.size()};

    // Part A: poly_a10_shexp_gate_sig_f32 vs FP64 reference.
    for (int rows : {16, 32, 63, 129, 256, 4096}) {
        auto x_h = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.7f);
        Buffer d_x(x_h);
        Buffer d_sg(size_t(rows) * sizeof(float));
        ck(g::memset_async(d_sg.ptr, 0xFF, size_t(rows) * sizeof(float), s));
        const bool ok_ran = p::metal_gr_shexp_gate_sig_f32(d_wshg.as(), d_x.as(), d_sg.as(), n_embd, rows, s);
        ck(g::stream_synchronize(s));
        auto sg_got = d_sg.read(size_t(rows));
        std::vector<float> sg_ref(static_cast<size_t>(rows));
        for (int t = 0; t < rows; ++t) {
            double dot = 0.0;
            const float* xt = x_h.data() + size_t(t) * size_t(n_embd);
            for (int d = 0; d < n_embd; ++d) dot += double(w_shg[size_t(d)]) * double(xt[d]);
            sg_ref[size_t(t)] = float(sig64(dot));
        }
        const auto e = eval_err(sg_got, sg_ref);
        if (!ok_ran || !e.finite || e.max_abs >= 1e-5f) {
            std::printf("FAIL sub3b shexp_gate_sig r=%d | ran=%d finite=%d max=%.3e\n",
                        rows, int(ok_ran), int(e.finite), e.max_abs);
            ++bad;
        }
        ++checks;
    }

    // Part B: Fused gr_write_norm_half_4s_i8_combine (+ inline inject) vs separate reference across n_used in {1,4,8}.
    const struct { int rows; int n_used; bool with_inj; bool with_inv; } cases[] = {
        {16,   1, false, true},
        {32,   4, true,  true},
        {63,   8, true,  false},
        {129,  8, true,  true},
        {256,  4, false, false},
        {256,  8, true,  true},
        {4096, 8, true,  true},
    };
    for (const auto& tc : cases) {
        const int rows = tc.rows, n_used = tc.n_used;
        const int total_slots = rows * n_used;
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.1f);
        auto sh_fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto xn_prev = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.6f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
        auto ye_f32 = rand_vec(size_t(total_slots) * size_t(n_embd), rng, 0.4f);
        std::vector<uint16_t> ye_h(ye_f32.size());
        for (size_t i = 0; i < ye_f32.size(); ++i) ye_h[i] = ggml_fp32_to_fp16(ye_f32[i]);

        std::vector<int32_t> pos_h(static_cast<size_t>(total_slots));
        for (int i = 0; i < total_slots; ++i) pos_h[size_t(i)] = i;
        std::shuffle(pos_h.begin(), pos_h.end(), rng);
        auto wts_h = rand_vec(size_t(total_slots), rng, 0.4f);
        for (float& wv : wts_h) wv = std::fabs(wv) + 0.05f;
        // Inject skipped slot (pos < 0) and zero weight edge cases on row 0 and last row.
        if (n_used >= 4) {
            pos_h[1] = -1;
            wts_h[size_t(rows - 1) * size_t(n_used) + 2u] = 0.0f;
        }

        Buffer d_r_ref(r0), d_r_got(r0);
        Buffer d_sh_fo(sh_fo), d_xn_prev(xn_prev), d_pinj(pinj);
        Buffer d_ye(ye_h.size() * sizeof(uint16_t));
        d_ye.put(ye_h.data(), ye_h.size() * sizeof(uint16_t));
        Buffer d_pos(pos_h.size() * sizeof(int32_t));
        d_pos.put(pos_h.data(), pos_h.size() * sizeof(int32_t));
        Buffer d_wts(wts_h);
        Buffer d_sg(size_t(rows) * sizeof(float));

        // Compute sg_ via poly_a10_shexp_gate_sig_f32.
        p::metal_gr_shexp_gate_sig_f32(d_wshg.as(), d_xn_prev.as(), d_sg.as(), n_embd, rows, s);

        // Reference block_out = q4_shexp_gate_mul(sh_fo) + moe_combine(ye_h, pos, wts)
        // using poly_a10_moe_combine_f16's exact accumulation order (acc starts at 0, added to gated sh_fo).
        Buffer d_fo_ref(sh_fo);
        p::q4_shexp_gate_mul(d_wshg.as(), d_xn_prev.as(), d_fo_ref.as(), n_embd, rows, s);
        ck(g::stream_synchronize(s));
        auto fo_ref_h = d_fo_ref.read(size_t(rows) * size_t(n_embd));
        std::vector<float> acc_row(static_cast<size_t>(n_embd));
        for (int t = 0; t < rows; ++t) {
            std::fill(acc_row.begin(), acc_row.end(), 0.0f);
            for (int k = 0; k < n_used; ++k) {
                const int rp = pos_h[size_t(t) * size_t(n_used) + size_t(k)];
                const float wv = wts_h[size_t(t) * size_t(n_used) + size_t(k)];
                if (rp < 0 || wv == 0.0f) continue;
                const uint16_t* row_y = ye_h.data() + size_t(rp) * size_t(n_embd);
                for (int d = 0; d < n_embd; ++d) {
                    acc_row[size_t(d)] = std::fma(wv, ggml_fp16_to_fp32(row_y[d]), acc_row[size_t(d)]);
                }
            }
            float* dst_row = fo_ref_h.data() + size_t(t) * size_t(n_embd);
            for (int d = 0; d < n_embd; ++d) dst_row[d] += acc_row[size_t(d)];
        }
        d_fo_ref.put(fo_ref_h.data(), fo_ref_h.size() * sizeof(float));

        Buffer d_mq_ref(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_mq_got(size_t(rows) * size_t(hc_dim) * sizeof(uint16_t));
        Buffer d_inv_ref(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inv_got(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_xn_ref(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_xn_got(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_i8_ref(size_t(rows) * size_t(hc_dim));
        Buffer d_i8_got(size_t(rows) * size_t(hc_dim));
        Buffer d_xs_ref(size_t(rows) * sizeof(float));
        Buffer d_xs_got(size_t(rows) * sizeof(float));
        Buffer d_inj_ref(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_inj_got(size_t(rows) * size_t(hc) * sizeof(float));

        const p::MetalGrInlineInj inj_ref{d_w_k8.ptr, 8, 1.0f, hc_dim, n_out_full, hc_lr, d_inj_ref.as()};
        const p::MetalGrInlineInj inj_got{d_w_k8.ptr, 8, 1.0f, hc_dim, n_out_full, hc_lr, d_inj_got.as()};

        // Reference: non-combine write_norm_half_4s_i8 (+ inline inject if tc.with_inj).
        if (tc.with_inj) {
            md::gr_mpp_write_norm_half_4s_i8_inj_raw(
                d_r_ref.as(), d_fo_ref.as(), d_pinj.as(), d_wn.as(),
                tc.with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                d_i8_ref.ptr, d_xs_ref.as(), inj_ref, /*is_k8=*/true,
                n_embd, rows, eps, s, tc.with_inv ? d_inv_ref.as() : nullptr);
        } else {
            md::gr_mpp_write_norm_half_4s_i8_raw(
                d_r_ref.as(), d_fo_ref.as(), d_pinj.as(), d_wn.as(),
                tc.with_inv ? nullptr : d_xn_ref.as(), d_mq_ref.ptr,
                d_i8_ref.ptr, d_xs_ref.as(),
                n_embd, rows, eps, s, tc.with_inv ? d_inv_ref.as() : nullptr);
        }

        // Candidate: fused combine write_norm_half_4s_i8_combine (+ inline inject if tc.with_inj).
        p::MetalDeferredMoeCombine raw_mc{};
        raw_mc.active = true;
        raw_mc.ye_h = d_ye.ptr;
        raw_mc.ye_h_b = ye_h.size() * sizeof(uint16_t);
        raw_mc.pos = d_pos.ptr;
        raw_mc.pos_b = pos_h.size() * sizeof(int32_t);
        raw_mc.d_wts = d_wts.ptr;
        raw_mc.wts_b = wts_h.size() * sizeof(float);
        raw_mc.sh_fo = d_sh_fo.as();
        raw_mc.sg = d_sg.as();
        raw_mc.n_embd = n_embd;
        raw_mc.n_used = n_used;
        raw_mc.rows = rows;
        raw_mc.stream = s;
        md::gr_mpp_write_norm_half_4s_i8_combine_raw(
            d_r_got.as(), raw_mc, d_pinj.as(), d_wn.as(),
            tc.with_inv ? nullptr : d_xn_got.as(), d_mq_got.ptr,
            d_i8_got.ptr, d_xs_got.as(), tc.with_inj ? &inj_got : nullptr, tc.with_inj,
            n_embd, rows, eps, s, tc.with_inv ? d_inv_got.as() : nullptr);
        ck(g::stream_synchronize(s));

        const auto er = eval_err(d_r_got.read(r0.size()), d_r_ref.read(r0.size()));
        const auto mq_got_h = d_mq_got.read<uint16_t>(r0.size());
        const auto mq_ref_h = d_mq_ref.read<uint16_t>(r0.size());
        const auto emq = eval_err(fp16_to_f32_vec(mq_got_h), fp16_to_f32_vec(mq_ref_h));
        int max_mq_ulp = 0;
        for (size_t i = 0; i < mq_got_h.size(); ++i) {
            const int u = std::abs(int(mq_got_h[i]) - int(mq_ref_h[i]));
            if (u > max_mq_ulp) max_mq_ulp = u;
        }
        const auto exs = eval_err(d_xs_got.read(size_t(rows)), d_xs_ref.read(size_t(rows)));
        const auto einj = tc.with_inj
            ? eval_err(d_inj_got.read(size_t(rows) * size_t(hc)), d_inj_ref.read(size_t(rows) * size_t(hc)))
            : ErrStats{};
        const auto i8_got = d_i8_got.read<int8_t>(r0.size());
        const auto i8_ref = d_i8_ref.read<int8_t>(r0.size());
        int max_i8_diff = 0;
        for (size_t i = 0; i < i8_got.size(); ++i) {
            max_i8_diff = std::max(max_i8_diff, std::abs(int(i8_got[i]) - int(i8_ref[i])));
        }
        const bool ok = er.finite && emq.finite && exs.finite && einj.finite &&
                        er.max_abs < 1e-4f && emq.rel_err < 1e-4f && emq.max_abs < 5e-3f &&
                        exs.max_abs < 1e-4f && einj.max_abs < 1e-4f && max_i8_diff <= 1;
        if (!ok) {
            std::printf("FAIL sub3b combine r=%d k=%d inj=%d inv=%d | r=%.3e mq_rel=%.3e mq_ulp=%d xs=%.3e inj=%.3e i8d=%d\n",
                        rows, n_used, int(tc.with_inj), int(tc.with_inv),
                        er.max_abs, emq.rel_err, max_mq_ulp, exs.max_abs, einj.max_abs, max_i8_diff);
            ++bad;
        }
        ++checks;

        // Also test high-level metal_gr_mpp_write_norm_half_4s_combine + fail-safe flush + RAII lease release on r=129.
        if (rows == 129) {
            int lease_released = 0;
            auto rel_cb = [](void* ctx) noexcept { ++(*static_cast<int*>(ctx)); };
            p::MetalDeferredMoeCombine dmc{};
            dmc.active = true;
            dmc.ye_h = d_ye.ptr;
            dmc.ye_h_b = ye_h.size() * sizeof(uint16_t);
            dmc.pos = d_pos.ptr;
            dmc.pos_b = pos_h.size() * sizeof(int32_t);
            dmc.d_wts = d_wts.ptr;
            dmc.wts_b = wts_h.size() * sizeof(float);
            dmc.sh_fo = d_sh_fo.as();
            dmc.sg = d_sg.as();
            dmc.n_embd = n_embd;
            dmc.n_used = n_used;
            dmc.rows = rows;
            dmc.stream = s;
            dmc.lease_ctx = &lease_released;
            dmc.release_lease = rel_cb;

            d_r_got.put(r0.data(), r0.size() * sizeof(float));
            p::MetalGrInlineInj inj{d_w_k8.ptr, 8, 1.0f, hc_dim, n_out_full, hc_lr, d_inj_got.as()};
            bool inj_done = false;
            const bool hi_ok = p::metal_gr_mpp_write_norm_half_4s_combine(
                d_r_got.as(), dmc, d_pinj.as(), d_wn.as(), nullptr, d_mq_got.ptr,
                n_embd, hc, rows, eps, s, d_inv_got.as(), &inj, &inj_done);
            dmc.reset();
            ck(g::stream_synchronize(s));
            md::dense_i8_clear_prequant_for_x(d_mq_got.ptr);
            const auto e_hi = eval_err(d_r_got.read(r0.size()), d_r_ref.read(r0.size()));
            if (!hi_ok || !inj_done || lease_released != 1 || dmc.active || !e_hi.finite || e_hi.max_abs >= 1e-4f) {
                std::printf("FAIL sub3b high-level combine: ok=%d inj=%d rel=%d active=%d err=%.3e\n",
                            int(hi_ok), int(inj_done), lease_released, int(dmc.active), e_hi.max_abs);
                ++bad;
            }
            ++checks;

            // Test fail-safe flush (poly_a10_moe_combine_f16_sg) writes fo_ref_h and releases lease.
            Buffer d_fo_flush(sh_fo);
            p::MetalDeferredMoeCombine fmc{};
            fmc.active = true;
            fmc.ye_h = d_ye.ptr;
            fmc.ye_h_b = ye_h.size() * sizeof(uint16_t);
            fmc.pos = d_pos.ptr;
            fmc.pos_b = pos_h.size() * sizeof(int32_t);
            fmc.d_wts = d_wts.ptr;
            fmc.wts_b = wts_h.size() * sizeof(float);
            fmc.sh_fo = d_fo_flush.as();
            fmc.sg = d_sg.as();
            fmc.n_embd = n_embd;
            fmc.n_used = n_used;
            fmc.rows = rows;
            fmc.stream = s;
            fmc.lease_ctx = &lease_released;
            fmc.release_lease = rel_cb;
            p::metal_gr_flush_deferred_moe_combine(fmc);
            ck(g::stream_synchronize(s));
            const auto e_fl = eval_err(d_fo_flush.read(fo_ref_h.size()), fo_ref_h);
            if (fmc.active || lease_released != 2 || !e_fl.finite || e_fl.max_abs >= 1e-4f) {
                std::printf("FAIL sub3b flush fallback: active=%d rel=%d err=%.3e\n",
                            int(fmc.active), lease_released, e_fl.max_abs);
                ++bad;
            }
            ++checks;
        }
    }

    if (bad == 0) {
        std::printf("PASS sub3b_fused_combine_parity (shexp_sig + fused combine + flush + lease): %d/%d cases passed\n",
                    checks, checks);
    }
    return bad;
}

// 11a) Compile-free & zero-alloc pure tier-whitelist policy check (runs even under STRATA_METAL_MM_BACKEND=m3).
int test_ultra_fuse_policy_pure() {
    int bad = 0;
    int checks = 0;
    auto expect = [&](bool cond, const char* msg) {
        ++checks;
        if (!cond) {
            std::printf("FAIL ultra_fuse_policy_pure: %s\n", msg);
            ++bad;
        }
    };

    auto mk_topo = [](bool a10, bool a11, int gen, int cores, uint64_t gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = gib << 30;
        return t;
    };

    const md::MetalHwTopo t_ultra_256 = mk_topo(true,  false, 17, 64, 256);
    const md::MetalHwTopo t_ultra_96  = mk_topo(true,  false, 17, 48, 96);
    const md::MetalHwTopo t_pro_16_64 = mk_topo(true,  false, 17, 16, 64);
    const md::MetalHwTopo t_pro_64    = mk_topo(true,  false, 17, 20, 64);
    const md::MetalHwTopo t_pro_24_64 = mk_topo(true,  false, 17, 24, 64);
    const md::MetalHwTopo t_pro_48    = mk_topo(true,  false, 17, 20, 48);
    const md::MetalHwTopo t_max_128   = mk_topo(true,  false, 17, 40, 128);
    const md::MetalHwTopo t_ultra_64g = mk_topo(true,  false, 17, 64, 64);
    const md::MetalHwTopo t_m5_16     = mk_topo(true,  false, 17, 8,  16);
    const md::MetalHwTopo t_a9_m4_16  = mk_topo(false, false, 16, 10, 16);
    const md::MetalHwTopo t_a9_128    = mk_topo(false, false, 15, 40, 128);
    const md::MetalHwTopo t_a11_256   = mk_topo(true,  true,  18, 64, 256);

    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_256, true,  false),        "ultra 64c/256G must be ON");
    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_96,  true,  false),        "ultra 48c/96G must be ON");
    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_16_64, true,  false),        "apple10-pro 16c/64G must be ON");
    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_64,    true,  false),        "apple10-pro 20c/64G must be ON");
    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_24_64, true,  false),        "apple10-pro 24c/64G must be ON");
    expect( p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_64,    true,  false, false), "apple10-pro-64g non-Muse must be ON");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_64,    true,  false, true),  "apple10-pro-64g Muse must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_256, true,  false, true),  "ultra 64c/256G Muse must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_48,    true,  false),        "apple10 20c/48G must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_max_128,   true,  false),        "apple10 40c/128G must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_64g, true,  false),        "apple10 64c/64G must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_m5_16,     true,  false),        "apple10-m5-16g must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_a9_m4_16,  true,  false),        "apple9-m4-16g must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_a9_128,    true,  false),        "apple9 40c/128G must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_a11_256,   true,  false),        "apple11 64c/256G must be OFF");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_256, false, false),        "AUTOTUNE=0 must be OFF (ultra)");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_ultra_256, true,  true),         "FORCE_M3=1 must be OFF (ultra)");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_64,    false, false),        "AUTOTUNE=0 must be OFF (pro)");
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled_for(t_pro_64,    true,  true),         "FORCE_M3=1 must be OFF (pro)");

    if (!md::mm_backend_is_m4()) {
        expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled(), "non-M4 active backend must disable ultra_fuse");
    }

    if (bad == 0) {
        std::printf("PASS ultra_fuse_policy_pure: %d/%d checks passed\n", checks, checks);
    }
    return bad;
}

// 11b) Live GPU zero-extrapolation hardware-tier whitelist, mm_backend pin, dense_i8_can_prequant_row_x,
//      stream-mismatch, and (n_embd & 7) != 0 fail-closed checks (runs AFTER xcache(d) cap0==0 test).
int test_ultra_fuse_tier_gating(g::Stream s, bool is_a10) {
    int bad = 0;
    int checks = 0;
    auto expect = [&](bool cond, const char* msg) {
        ++checks;
        if (!cond) {
            std::printf("FAIL ultra_fuse_tier_gating: %s\n", msg);
            ++bad;
        }
    };

    auto mk_topo = [](bool a10, bool a11, int gen, int cores, uint64_t gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = gib << 30;
        return t;
    };

    const md::MetalHwTopo t_ultra_256 = mk_topo(true,  false, 17, 64, 256);
    const md::MetalHwTopo t_pro_64    = mk_topo(true,  false, 17, 20, 64);
    const md::MetalHwTopo t_pro_48    = mk_topo(true,  false, 17, 20, 48);
    const md::MetalHwTopo t_max_128   = mk_topo(true,  false, 17, 40, 128);
    const md::MetalHwTopo t_ultra_64g = mk_topo(true,  false, 17, 64, 64);
    const md::MetalHwTopo t_m5_16     = mk_topo(true,  false, 17, 8,  16);
    const md::MetalHwTopo t_a9_m4_16  = mk_topo(false, false, 16, 10, 16);
    const md::MetalHwTopo t_a9_128    = mk_topo(false, false, 15, 40, 128);
    const md::MetalHwTopo t_a11_256   = mk_topo(true,  true,  18, 64, 256);

    struct Guard {
        g::Stream st = nullptr;
        ~Guard() {
            p::clear_dense_i8_prequant();
            md::set_mm_backend_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_muse_glimmer_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_prefill_a10_for_test(-1);
            p::metal_prefill_a10_gr_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_gr_prefill_a10_ultra_fuse_set_override(-1);
            md::set_dense_i8_mode(-1);
            p::set_dense_i8_x_cache_enabled(false);
            if (st) md::dq_store_release_uncaptured(st);
        }
    } g_guard{s};

    md::set_mm_backend_for_test(2);
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_a10_ultra_fuse_set_override(-1);
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    p::set_dense_i8_x_cache_enabled(true);

    const struct { const md::MetalHwTopo* topo; int at; int fm3; int muse; bool want; const char* name; } rt_cases[] = {
        {&t_pro_64,    1, 0, 0, true,  "rt apple10-pro-64g non-Muse"},
        {&t_pro_64,    1, 0, 1, false, "rt apple10-pro-64g Muse"},
        {&t_pro_64,    0, 0, 0, false, "rt apple10-pro-64g AUTOTUNE=0"},
        {&t_pro_64,    1, 1, 0, false, "rt apple10-pro-64g FORCE_M3=1"},
        {&t_pro_48,    1, 0, 0, false, "rt apple10 20c/48G"},
        {&t_max_128,   1, 0, 0, false, "rt apple10 40c/128G"},
        {&t_ultra_64g, 1, 0, 0, false, "rt apple10 64c/64G"},
        {&t_m5_16,     1, 0, 0, false, "rt apple10-m5-16g"},
        {&t_a9_m4_16,  1, 0, 0, false, "rt apple9-m4-16g"},
        {&t_a9_128,    1, 0, 0, false, "rt apple9 40c/128G"},
        {&t_a11_256,   1, 0, 0, false, "rt apple11"},
        {&t_ultra_256, 0, 0, 0, false, "rt ultra AUTOTUNE=0"},
        {&t_ultra_256, 1, 1, 0, false, "rt ultra FORCE_M3=1"},
        {&t_ultra_256, 1, 0, 1, false, "rt ultra Muse"},
        {&t_ultra_256, 1, 0, 0, true,  "rt apple10-ultra-96g+ non-Muse"},
    };
    for (const auto& tc : rt_cases) {
        md::set_hw_topo_override_for_test(tc.topo);
        md::set_metal_autotune_override_for_test(tc.at);
        md::set_metal_force_m3_override_for_test(tc.fm3);
        md::set_metal_muse_glimmer_override_for_test(tc.muse);
        expect(p::metal_gr_prefill_a10_ultra_fuse_enabled() == tc.want, tc.name);
    }

    // Negative mm_backend checks: M3 (1) and Scalar (0) must disable ultra_fuse on both Pro 64G and Ultra.
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_muse_glimmer_override_for_test(0);
    for (const md::MetalHwTopo* tp : {&t_pro_64, &t_ultra_256}) {
        md::set_hw_topo_override_for_test(tp);
        md::set_mm_backend_for_test(1);
        expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled(), "rt mm_backend=M3 must be OFF");
        md::set_mm_backend_for_test(0);
        expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled(), "rt mm_backend=Scalar must be OFF");
    }
    md::set_mm_backend_for_test(2);
    md::set_hw_topo_override_for_test(&t_ultra_256);

    // Explicit test override=0 must force OFF even on apple10-ultra-96g+.
    p::metal_gr_prefill_a10_ultra_fuse_set_override(0);
    expect(!p::metal_gr_prefill_a10_ultra_fuse_enabled(), "rt override=0 must force OFF");
    p::metal_gr_prefill_a10_ultra_fuse_set_override(-1);

    // Read-only dense_i8_can_prequant_row_x precheck matches kDqRows / xcache / dq_store_limit_bytes() preconditions.
    expect(!md::dense_i8_can_prequant_row_x(64, 512, s), "can_prequant must reject total < kDqRows (64)");
    expect( md::dense_i8_can_prequant_row_x(128, 512, s), "can_prequant must accept total=128 nc=512");
    md::set_metal_muse_glimmer_override_for_test(0);
    expect( md::dense_i8_can_prequant_row_x(16384, 8192, s), "can_prequant must accept 16384x8192 on ultra-192g+");
    md::set_hw_topo_override_for_test(&t_pro_64);
    expect(!md::dense_i8_can_prequant_row_x(16384, 8192, s), "can_prequant must reject 16384x8192 on 64 MiB DqStore");
    md::set_hw_topo_override_for_test(&t_ultra_256);
    md::set_metal_muse_glimmer_override_for_test(-1);
    p::set_dense_i8_x_cache_enabled(false);
    expect(!md::dense_i8_can_prequant_row_x(128, 512, s), "can_prequant must reject when xcache OFF");
    p::set_dense_i8_x_cache_enabled(true);

    // Verify unverified tiers and Muse-Glimmer on apple10-pro-64g leave high-level combine/shexp/inline-inj disabled.
    Buffer d_dummy(4096);
    p::MetalDeferredMoeCombine dummy_mc{};
    dummy_mc.active = true;
    dummy_mc.ye_h = d_dummy.ptr;
    dummy_mc.ye_h_b = 4096;
    dummy_mc.pos = d_dummy.ptr;
    dummy_mc.pos_b = 256;
    dummy_mc.d_wts = d_dummy.ptr;
    dummy_mc.wts_b = 256;
    dummy_mc.sh_fo = d_dummy.as();
    dummy_mc.sg = d_dummy.as();
    dummy_mc.n_used = 4;
    dummy_mc.rows = 16;
    dummy_mc.n_embd = 64;
    dummy_mc.stream = s;
    md::set_metal_muse_glimmer_override_for_test(0);
    for (const md::MetalHwTopo* unverified : {&t_m5_16, &t_max_128}) {
        md::set_hw_topo_override_for_test(unverified);
        expect(!p::metal_gr_shexp_gate_sig_f32(d_dummy.as(), d_dummy.as(), d_dummy.as(), 64, 16, s),
               "shexp_gate_sig must return false on unverified Apple10 tier");
        expect(!p::metal_gr_mpp_write_norm_half_4s_combine(
                    d_dummy.as(), dummy_mc, d_dummy.as(), d_dummy.as(), nullptr, d_dummy.ptr,
                    64, 4, 16, 1e-6f, s, d_dummy.as(), nullptr, nullptr),
               "write_norm_combine must return false on unverified Apple10 tier");
    }
    md::set_hw_topo_override_for_test(&t_pro_64);
    md::set_metal_muse_glimmer_override_for_test(1);
    expect(!p::metal_gr_shexp_gate_sig_f32(d_dummy.as(), d_dummy.as(), d_dummy.as(), 64, 16, s),
           "shexp_gate_sig must return false on apple10-pro-64g under Muse");
    expect(!p::metal_gr_mpp_write_norm_half_4s_combine(
                d_dummy.as(), dummy_mc, d_dummy.as(), d_dummy.as(), nullptr, d_dummy.ptr,
                64, 4, 16, 1e-6f, s, d_dummy.as(), nullptr, nullptr),
           "write_norm_combine must return false on apple10-pro-64g under Muse");
    md::set_metal_muse_glimmer_override_for_test(-1);

    // Sub-3a inline-inject tier gate: OFF on unverified tiers and Muse, ON on non-Muse apple10-pro-64g & apple10-ultra-96g+.
    // Use rows=128 (>= kDqRows) and n_embd=128 (hc_dim=512 >= cfg.min_k) so dense_i8_prepare_prequant_row_x succeeds.
    constexpr int kTgRows = 128, kTgEmb = 128, kTgDim = 4 * kTgEmb;
    Buffer d_r_tg(size_t(kTgRows) * size_t(kTgDim) * sizeof(float));
    Buffer d_wn_tg(size_t(kTgDim) * sizeof(float));
    Buffer d_mq_tg(size_t(kTgRows) * size_t(kTgDim) * sizeof(uint16_t));
    Buffer d_inv_tg(size_t(kTgRows) * 4u * sizeof(float));
    Buffer d_winj_tg(260u * q::row_bytes(8, kTgDim));
    Buffer d_oinj_tg(size_t(kTgRows) * 4u * sizeof(float));
    ck(g::memset_async(d_r_tg.ptr, 0, size_t(kTgRows) * size_t(kTgDim) * sizeof(float), s));
    ck(g::memset_async(d_wn_tg.ptr, 0, size_t(kTgDim) * sizeof(float), s));
    ck(g::memset_async(d_winj_tg.ptr, 0, 260u * q::row_bytes(8, kTgDim), s));
    const p::MetalGrInlineInj tg_inj{d_winj_tg.ptr, 8, 1.0f, kTgDim, 260, 256, d_oinj_tg.as()};
    bool inj_done = true;
    md::set_hw_topo_override_for_test(&t_m5_16);
    md::set_metal_muse_glimmer_override_for_test(0);
    bool ran_m5 = p::metal_gr_mpp_norm_half_4s(
        d_r_tg.as(), d_wn_tg.as(), nullptr, d_mq_tg.ptr, kTgEmb, 4, kTgRows, 1e-6f, s, d_inv_tg.as(), &tg_inj, &inj_done);
    ck(g::stream_synchronize(s));
    md::dense_i8_clear_prequant_for_x(d_mq_tg.ptr);
    expect(ran_m5 && !inj_done, "norm_half_4s must skip inline_inj on apple10-m5-16g");

    md::set_hw_topo_override_for_test(&t_pro_64);
    md::set_metal_muse_glimmer_override_for_test(1);
    inj_done = true;
    bool ran_pro_muse = p::metal_gr_mpp_norm_half_4s(
        d_r_tg.as(), d_wn_tg.as(), nullptr, d_mq_tg.ptr, kTgEmb, 4, kTgRows, 1e-6f, s, d_inv_tg.as(), &tg_inj, &inj_done);
    ck(g::stream_synchronize(s));
    md::dense_i8_clear_prequant_for_x(d_mq_tg.ptr);
    expect(ran_pro_muse && !inj_done, "norm_half_4s must skip inline_inj on apple10-pro-64g under Muse");

    md::set_metal_muse_glimmer_override_for_test(0);
    inj_done = false;
    bool ran_pro = p::metal_gr_mpp_norm_half_4s(
        d_r_tg.as(), d_wn_tg.as(), nullptr, d_mq_tg.ptr, kTgEmb, 4, kTgRows, 1e-6f, s, d_inv_tg.as(), &tg_inj, &inj_done);
    ck(g::stream_synchronize(s));
    md::dense_i8_clear_prequant_for_x(d_mq_tg.ptr);
    expect(ran_pro && inj_done, "norm_half_4s must enable inline_inj on non-Muse apple10-pro-64g");

    md::set_hw_topo_override_for_test(&t_ultra_256);
    inj_done = false;
    bool ran_ultra = p::metal_gr_mpp_norm_half_4s(
        d_r_tg.as(), d_wn_tg.as(), nullptr, d_mq_tg.ptr, kTgEmb, 4, kTgRows, 1e-6f, s, d_inv_tg.as(), &tg_inj, &inj_done);
    ck(g::stream_synchronize(s));
    md::dense_i8_clear_prequant_for_x(d_mq_tg.ptr);
    expect(ran_ultra && inj_done, "norm_half_4s must enable inline_inj on non-Muse apple10-ultra-96g+");
    md::set_metal_muse_glimmer_override_for_test(-1);

    // Verify mc.stream != stream fails closed without dispatching even on apple10-ultra-96g+.
    g::Stream s2 = nullptr;
    ck(g::stream_create(&s2));
    dummy_mc.rows = kTgRows;
    dummy_mc.n_embd = kTgEmb;
    dummy_mc.stream = s2;
    expect(!p::metal_gr_mpp_write_norm_half_4s_combine(
                d_r_tg.as(), dummy_mc, d_oinj_tg.as(), d_wn_tg.as(), nullptr, d_mq_tg.ptr,
                kTgEmb, 4, kTgRows, 1e-6f, s, d_inv_tg.as(), nullptr, nullptr),
           "write_norm_combine must reject mc.stream != stream");
    ck(g::stream_destroy(s2));

    // Verify (n_embd & 7) != 0 fails closed even on apple10-ultra-96g+.
    dummy_mc.stream = s;
    dummy_mc.rows = 16;
    dummy_mc.n_embd = 60;
    expect(!p::metal_gr_mpp_write_norm_half_4s_combine(
                d_dummy.as(), dummy_mc, d_dummy.as(), d_dummy.as(), nullptr, d_dummy.ptr,
                60, 4, 16, 1e-6f, s, d_dummy.as(), nullptr, nullptr),
           "write_norm_combine must reject (n_embd & 7) != 0");

    if (bad == 0) {
        std::printf("PASS ultra_fuse_tier_gating: %d/%d checks passed\n", checks, checks);
    }
    return bad;
}

}  // namespace

int main() {
    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("poly_gr_mpp_i8_parity: gpu_cores=%d is_apple10=%d\n",
                md::hw_topo().gpu_cores, is_a10 ? 1 : 0);

    int bad = 0;
    bad += test_policy_and_zero_vram(s, is_a10);
    bad += test_ultra_fuse_policy_pure();
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += test_compile_all_pipelines();
    bad += test_norm_half_4s_parity(s, is_a10);
    bad += test_norm_half_4s_i8_and_xcache(s, is_a10);
    bad += test_ultra_fuse_tier_gating(s, is_a10);
    bad += test_step_a_b_parity(s);
    bad += test_up_gate_mean_mpp_parity(s, is_a10);
    bad += test_up_gate_mean_f16_64x64_parity(s);
    bad += test_up_gate_mean_i8_parity(s, is_a10);
    bad += test_up_gate_mean_i8_v2_parity(s, is_a10);
    bad += test_q8_k8_parity(s, is_a10);
    bad += test_sub3a_inline_inject_parity(s, is_a10);
    bad += test_sub3b_fused_combine_parity(s, is_a10);

    ck(g::stream_destroy(s));
    std::printf("\npoly_gr_mpp_i8_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
