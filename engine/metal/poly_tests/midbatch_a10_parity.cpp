// metal/poly_tests/midbatch_a10_parity.cpp - Policy, tier-whitelist, zero-compile,
// and Apple10 GPU parity tests for the Apple10 Ultra mid-batch bandwidth optimization
// (STRATA_METAL_PLANAR_MOE_N16=2|midbatch):
//   - Whole-step Metal ICB DN upgrade for R in [12, 31] (m=1..3 SIMT + TM=8/TM=16 NAX,
//     grid_y=count; keeps baseline TM=16 GU untouched unless STRATA_METAL_MOE_N16_ADAPTIVE=1)
//   - Batched R=32..64 Hybrid m==1 SIMT+NAX Routed MoE (moe_mpp_a10_n16)
//   - Dense TileQ8_0_K8 D1_1x48 (R in [33, 48])
//
// Runs cleanly on ALL Macs:
//   - Non-Apple10 Macs: executes all default-OFF / zero-compile / zero-warmup /
//     synthetic-topology tier-whitelist / simt_max_m / icb_grid_y checks, then skips GPU kernels.
//   - Apple10 Metal4Mpp Macs: executes all policy checks plus full ICB-captured MoE,
//     R=32..64 Hybrid MoE, and Dense D1_1x48 parity, edge distributions, OOB canary,
//     |x|=1000 outlier, and 3x bit-exact determinism tests.
#include "test_utils.hpp"
#include "dense_a10.hpp"
#include "dense_a10_b64.hpp"
#include "hw_topo.hpp"
#include "midbatch_a10.hpp"
#include "moe_a10.hpp"
#include "moe_mpp_a10.hpp"
#include "poly_env.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

constexpr int kT_Q8_0 = 8;
constexpr int kT_Q4_K = 12;
constexpr int kT_Q5_K = 13;
constexpr int kT_Q6_K = 14;

int g_fails = 0;

void check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

struct ScopedPlanarN16Override {
    explicit ScopedPlanarN16Override(int v) noexcept { p::metal_planar_moe_n16_set_override(v); }
    ~ScopedPlanarN16Override() { p::metal_planar_moe_n16_set_override(-1); }
};

struct ScopedMidbatchOverride {
    explicit ScopedMidbatchOverride(int v) noexcept { p::set_metal_midbatch_a10_override_for_test(v); }
    ~ScopedMidbatchOverride() { p::set_metal_midbatch_a10_override_for_test(-1); }
};

struct ScopedAdaptiveOverride {
    explicit ScopedAdaptiveOverride(int v) noexcept { p::metal_moe_n16_adaptive_set_override(v); }
    ~ScopedAdaptiveOverride() { p::metal_moe_n16_adaptive_set_override(-1); }
};

struct ScopedDenseA10Override {
    explicit ScopedDenseA10Override(int v) noexcept { p::metal_dense_a10_set_override(v); }
    ~ScopedDenseA10Override() { p::metal_dense_a10_set_override(-1); }
};

struct ScopedAutotuneOverride {
    explicit ScopedAutotuneOverride(int v) { md::set_metal_autotune_override_for_test(v); }
    ~ScopedAutotuneOverride() { md::set_metal_autotune_override_for_test(-1); }
};

struct ScopedForceM3Override {
    explicit ScopedForceM3Override(int v) noexcept { md::set_metal_force_m3_override_for_test(v); }
    ~ScopedForceM3Override() { md::set_metal_force_m3_override_for_test(-1); }
};

struct ScopedTopoOverride {
    explicit ScopedTopoOverride(const md::MetalHwTopo* t) { md::set_hw_topo_override_for_test(t); }
    ~ScopedTopoOverride() { md::set_hw_topo_override_for_test(nullptr); }
};

struct ScopedMoeOverride {
    explicit ScopedMoeOverride(int v) noexcept { p::metal_moe_mpp_a10_set_override(v); }
    ~ScopedMoeOverride() { p::metal_moe_mpp_a10_set_override(-1); }
};

struct ScopedPrefillA10Override {
    explicit ScopedPrefillA10Override(int master) noexcept { md::set_prefill_a10_for_test(master, -1, false); }
    ~ScopedPrefillA10Override() { md::set_prefill_a10_for_test(-1, -1, false); }
};

struct ScopedB64Override {
    explicit ScopedB64Override(int v) noexcept { p::metal_dense_a10_b64_set_override(v); }
    ~ScopedB64Override() { p::metal_dense_a10_b64_set_override(-1); }
};

struct ScopedK8Reg {
    const void* ptr = nullptr;
    size_t bytes = 0;
    ScopedK8Reg(const void* p_in, size_t b, int ni, int no) : ptr(p_in), bytes(b) {
        p::metal_planar_pack_register(ptr, bytes, p::PlanarPackFormat::Q8_0_K8, ni, no);
    }
    ~ScopedK8Reg() {
        if (ptr && bytes) p::metal_planar_pack_unregister_range(ptr, bytes);
    }
};

struct StreamGuard {
    g::Stream s = nullptr;
    StreamGuard() { ck(g::stream_create(&s)); }
    ~StreamGuard() { if (s) (void) g::stream_destroy(s); }
};

md::MetalHwTopo make_topo(int gen, int cores, uint64_t ram_gib, bool a10, bool a11) {
    md::MetalHwTopo t{};
    t.gpu_gen = gen;
    t.gpu_cores = cores;
    t.host_ram_bytes = ram_gib << 30;
    t.working_set_bytes = (ram_gib * 3ULL / 4ULL) << 30;
    t.is_apple10 = a10;
    t.is_apple11 = a11;
    t.from_iokit = true;
    return t;
}

uint64_t splitmix64(uint64_t& st) noexcept {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_u01(uint64_t& st) noexcept {
    return float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

struct ErrStats {
    double cos = 1.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t nan_inf = 0;
};

ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nan_inf;
            continue;
        }
        const double dg = got[i], dr = ref[i], d = dg - dr;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
        diff2 += d * d;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    st.cos = (den > 0.0) ? (dot / den) : ((diff2 == 0.0) ? 1.0 : 0.0);
    st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return st;
}

// ---- Part 1: Default-OFF, Zero-Compile, Zero-Warmup, Policy & Tier Whitelist Tests ----

void test_default_off_and_zero_compile() {
    std::printf("--- [1] Default/tier-policy & zero-compile / zero-warmup checks ---\n");
    const bool host_m4 = [&]() {
        ScopedForceM3Override fm3(0);
        try {
            return md::mm_backend() == md::MmBackend::Metal4Mpp;
        } catch (...) {
            return false;
        }
    }();
    if (md::parse_optional_bool_env("STRATA_METAL_PLANAR_MOE_N16") < 0 &&
        !std::getenv("STRATA_METAL_PLANAR_Q6K")) {
        // Atomic rollback under AUTOTUNE=0 (mode == 0 everywhere, zero midbatch active).
        {
            ScopedAutotuneOverride auto_off(0);
            check_cond(p::metal_planar_moe_n16_mode() == 0, "AUTOTUNE=0 planar_moe_n16_mode == 0");
            check_cond(!p::metal_planar_moe_n16_flag_on(), "AUTOTUNE=0 planar_moe_n16_flag_on == false");
            check_cond(!p::metal_planar_moe_n16_midbatch_flag_on(), "AUTOTUNE=0 midbatch_flag_on == false");
            check_cond(!p::metal_midbatch_a10_enabled(), "AUTOTUNE=0 metal_midbatch_a10_enabled == false");
        }
        // Synthetic tier graduation check: Ultra -> mode 2, Pro -> mode 1, non-verified -> mode 0.
        {
            ScopedAutotuneOverride auto_on(1);
            ScopedForceM3Override fm3_off(0);
            const auto ultra256 = make_topo(17, 64, 256, true, false);
            const auto pro64    = make_topo(17, 20,  64, true, false);
            const auto m4_16g   = make_topo(16, 10,  16, false, false);
            {
                ScopedTopoOverride t(&ultra256);
                check_cond(p::metal_planar_moe_n16_mode() == (host_m4 ? 2 : 0),
                           "Ultra + AUTOTUNE=1 unset env yields mode==2 (when Metal4Mpp)");
                check_cond(p::metal_planar_moe_n16_midbatch_flag_on() == host_m4,
                           "Ultra + AUTOTUNE=1 unset env enables midbatch_flag_on (when Metal4Mpp)");
            }
            {
                ScopedTopoOverride t(&pro64);
                check_cond(p::metal_planar_moe_n16_mode() == (host_m4 ? 1 : 0),
                           "Pro + AUTOTUNE=1 unset env yields mode==1 (when Metal4Mpp)");
                check_cond(!p::metal_planar_moe_n16_midbatch_flag_on(),
                           "Pro + AUTOTUNE=1 unset env keeps midbatch_flag_on == false");
            }
            {
                ScopedTopoOverride t(&m4_16g);
                check_cond(p::metal_planar_moe_n16_mode() == 0, "Apple9 unset env yields mode==0");
            }
        }
    }
    check_cond(!md::midbatch_a10_moe_pipelines_probed_for_test(), "default moe_probed == false");
    check_cond(!md::midbatch_a10_dense_r48_pipelines_probed_for_test(), "default dense_r48_probed == false");
    check_cond(md::midbatch_a10_warmed_moe_pipelines_for_test() == 0, "default warmed_moe == 0");
    check_cond(md::midbatch_a10_warmed_dense_r48_pipelines_for_test() == 0, "default warmed_dense_r48 == 0");
    check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0, "default warmed_n16_opt == 0");

    // Verify AUTOTUNE=0 (rollback) and override=0/1 (with adaptive=0) NEVER probe or warm kMidbatchMoeLibName,
    // kMidbatchDenseR48LibName, or kN16OptLibName. Run on real host topo so non-Apple10 Macs do not
    // try to compile unrelated Apple10 base libraries while Apple10 Macs execute all base warmers.
    {
        ScopedAutotuneOverride auto_off(0);
        ScopedPlanarN16Override n16_unset(-1);
        ScopedAdaptiveOverride adapt_off(0);
        std::string err;
        md::warm_midbatch_a10_moe_pipelines(err);
        md::warm_midbatch_a10_dense_r48_pipelines(err);
        p::warm_moe_mpp_a10_pipelines();
        p::warm_dense_a10_b64_pipelines();
        p::warm_moe_a10_pipelines();
        check_cond(!md::midbatch_a10_moe_pipelines_probed_for_test(), "AUTOTUNE=0 moe_probed == false");
        check_cond(!md::midbatch_a10_dense_r48_pipelines_probed_for_test(), "AUTOTUNE=0 dense_r48_probed == false");
        check_cond(md::midbatch_a10_warmed_moe_pipelines_for_test() == 0, "AUTOTUNE=0 warmed_moe == 0");
        check_cond(md::midbatch_a10_warmed_dense_r48_pipelines_for_test() == 0, "AUTOTUNE=0 warmed_dense_r48 == 0");
        check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0, "AUTOTUNE=0 warmed_n16_opt == 0");
    }
    ScopedAutotuneOverride auto_ov(1);
    ScopedForceM3Override fm3_ov(0);
    ScopedAdaptiveOverride adapt_off(0);

    for (int ov_val : {0, 1}) {
        ScopedPlanarN16Override n16_ov(ov_val);
        check_cond(p::metal_planar_moe_n16_mode() == ov_val, "planar_moe_n16_mode matches override 0/1");
        check_cond(p::metal_planar_moe_n16_flag_on() == (ov_val >= 1), "planar_moe_n16_flag_on matches override 0/1");
        check_cond(!p::metal_planar_moe_n16_midbatch_flag_on(), "midbatch_flag_on false for override 0/1");
        check_cond(!p::metal_midbatch_a10_enabled(), "metal_midbatch_a10_enabled false for override 0/1");
        check_cond(!md::midbatch_a10_moe_ready(), "midbatch_a10_moe_ready false when OFF");
        check_cond(!md::midbatch_a10_dense_r48_ready(), "midbatch_a10_dense_r48_ready false when OFF");

        std::string err;
        md::warm_midbatch_a10_moe_pipelines(err);
        md::warm_midbatch_a10_dense_r48_pipelines(err);
        p::warm_moe_mpp_a10_pipelines();
        p::warm_dense_a10_b64_pipelines();
        p::warm_moe_a10_pipelines();

        check_cond(!md::midbatch_a10_moe_pipelines_probed_for_test(), "moe_probed still false for override 0/1");
        check_cond(!md::midbatch_a10_dense_r48_pipelines_probed_for_test(), "dense_r48_probed still false for override 0/1");
        check_cond(md::midbatch_a10_warmed_moe_pipelines_for_test() == 0, "warmed_moe still 0 for override 0/1");
        check_cond(md::midbatch_a10_warmed_dense_r48_pipelines_for_test() == 0, "warmed_dense_r48 still 0 for override 0/1");
        check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0, "warmed_n16_opt still 0 for override 0/1");
    }

    // Even with PLANAR_MOE_N16=2, explicit STRATA_METAL_MOE_N16_ADAPTIVE=0 must NOT warm kN16OptLibName or kMidbatchMoeLibName in warm_moe_a10_pipelines().
    {
        ScopedPlanarN16Override n16_ov(2);
        p::warm_moe_a10_pipelines();
        check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0, "PLANAR_MOE_N16=2 + ADAPTIVE=0 -> warmed_n16_opt == 0");
        check_cond(!md::midbatch_a10_moe_pipelines_probed_for_test(), "PLANAR_MOE_N16=2 + ADAPTIVE=0 -> moe_probed == false");
        check_cond(md::midbatch_a10_warmed_moe_pipelines_for_test() == 0, "PLANAR_MOE_N16=2 + ADAPTIVE=0 -> warmed_moe == 0");
    }
}

void test_policy_and_tier_whitelist() {
    std::printf("--- [2] Synthetic MetalHwTopo tier whitelist, simt_max_m & icb_grid_y checks ---\n");
    const auto ultra256   = make_topo(17, 64, 256, true,  false);
    const auto ultra96    = make_topo(17, 48,  96, true,  false);
    const auto pro64      = make_topo(17, 20,  64, true,  false);
    const auto m5_16g     = make_topo(17,  8,  16, true,  false);
    const auto a10_48c64g = make_topo(17, 48,  64, true,  false);
    const auto a10_32c128 = make_topo(17, 32, 128, true,  false);
    const auto a9_m4_16g  = make_topo(16, 10,  16, false, false);
    const auto a11_u18    = make_topo(18, 64, 256, true,  true);
    const auto a11_u17    = make_topo(17, 64, 256, true,  true);

    // Pure policy predicate tests (independent of host GPU / Metal4Mpp availability).
    check_cond( md::metal_midbatch_a10_policy_for(ultra256,   true,  true,  false, true),  "policy ON: apple10-ultra-256g");
    check_cond( md::metal_midbatch_a10_policy_for(ultra96,    true,  true,  false, true),  "policy ON: apple10-ultra-96g");
    check_cond(!md::metal_midbatch_a10_policy_for(pro64,      true,  true,  false, true),  "policy OFF: apple10-pro-64g");
    check_cond(!md::metal_midbatch_a10_policy_for(m5_16g,     true,  true,  false, true),  "policy OFF: apple10-m5-16g");
    check_cond(!md::metal_midbatch_a10_policy_for(a10_48c64g, true,  true,  false, true),  "policy OFF: apple10-48c-64g (<96GiB)");
    check_cond(!md::metal_midbatch_a10_policy_for(a10_32c128, true,  true,  false, true),  "policy OFF: apple10-32c-128g (<48c)");
    check_cond(!md::metal_midbatch_a10_policy_for(a9_m4_16g,  true,  true,  false, true),  "policy OFF: apple9-m4-16g");
    check_cond(!md::metal_midbatch_a10_policy_for(a11_u18,    true,  true,  false, true),  "policy OFF: apple11 gen18");
    check_cond(!md::metal_midbatch_a10_policy_for(a11_u17,    true,  true,  false, true),  "policy OFF: apple11 gen17");

    // Negative gate combinations on apple10-ultra-256g.
    check_cond(!md::metal_midbatch_a10_policy_for(ultra256, true,  false, false, true),  "policy OFF: flag_on=false");
    check_cond(!md::metal_midbatch_a10_policy_for(ultra256, false, true,  false, true),  "policy OFF: autotune=false");
    check_cond(!md::metal_midbatch_a10_policy_for(ultra256, true,  true,  true,  true),  "policy OFF: force_m3=true");
    check_cond(!md::metal_midbatch_a10_policy_for(ultra256, true,  true,  false, false), "policy OFF: m4_backend=false");

    // Runtime metal_midbatch_a10_enabled() with synthetic topo overrides.
    const bool host_m4 = [&]() {
        ScopedForceM3Override fm3(0);
        try {
            return md::mm_backend() == md::MmBackend::Metal4Mpp;
        } catch (...) {
            return false;
        }
    }();
    {
        ScopedPlanarN16Override n16_ov(2);
        ScopedAutotuneOverride auto_ov(1);
        ScopedForceM3Override fm3_ov(0);
        check_cond(p::metal_planar_moe_n16_mode() == 2, "override=2 -> mode==2");
        check_cond(p::metal_planar_moe_n16_flag_on(), "override=2 -> flag_on==true");
        check_cond(p::metal_planar_moe_n16_midbatch_flag_on(), "override=2 -> midbatch_flag_on==true");

        {
            ScopedTopoOverride t(&ultra256);
            check_cond(p::metal_midbatch_a10_enabled() == host_m4, "runtime Ultra 256g matches host_m4");
            {
                ScopedMidbatchOverride mb_off(0);
                check_cond(!p::metal_midbatch_a10_enabled(), "midbatch test override=0 forces OFF");
            }
            {
                ScopedAutotuneOverride auto_off(0);
                check_cond(!p::metal_midbatch_a10_enabled(), "runtime Ultra with AUTOTUNE=0 is OFF");
            }
            {
                ScopedForceM3Override fm3_on(1);
                check_cond(!p::metal_midbatch_a10_enabled(), "runtime Ultra with FORCE_M3=1 is OFF");
            }
        }
        {
            ScopedTopoOverride t(&ultra96);
            check_cond(p::metal_midbatch_a10_enabled() == host_m4, "runtime Ultra 96g matches host_m4");
        }
        for (const md::MetalHwTopo* neg : {&pro64, &m5_16g, &a10_48c64g, &a10_32c128, &a9_m4_16g, &a11_u18}) {
            ScopedTopoOverride t(neg);
            check_cond(!p::metal_midbatch_a10_enabled(), "runtime non-Ultra tier is strictly OFF");
        }
    }
    {
        ScopedPlanarN16Override n16_ov(3);
        check_cond(p::metal_planar_moe_n16_mode() == 2, "override>=2 clamps to mode==2");
    }
    {
        ScopedPlanarN16Override n16_ov(0);
        ScopedMidbatchOverride mb_on(1);
        ScopedTopoOverride t(&ultra256);
        ScopedAutotuneOverride auto_ov(1);
        ScopedForceM3Override fm3_ov(0);
        check_cond(p::metal_midbatch_a10_enabled() == host_m4, "midbatch test override=1 enables on Ultra");
    }

    // simt_max_m(n) schedule: 1 for n in [32, 64], 0 outside.
    for (int n : {0, 1, 16, 24, 31, 65, 128}) {
        check_cond(p::midbatch_a10_simt_max_m(n) == 0, "midbatch_a10_simt_max_m(outside [32,64]) == 0");
    }
    for (int n : {32, 33, 48, 64}) {
        check_cond(p::midbatch_a10_simt_max_m(n) == 1, "midbatch_a10_simt_max_m(in [32,64]) == 1");
    }

    // midbatch_a10_icb_grid_y(n_tok, count, midbatch_on) policy matrix.
    struct GridYCase { int n_tok; int count; bool mb; int want; };
    const GridYCase gy_cases[] = {
        { 1,   0, false,   1}, { 1,   1, false,   1}, { 1,   8, false,   8}, { 1,  40, false,  28},
        { 1,   8, true,    8}, { 1,  40, true,   28},
        { 5,  20, false,  20}, { 5,  40, false,  28}, { 5,  20, true,   20}, { 5,  40, true,   28},
        { 6,  32, false,  32}, { 6,  48, false,  48}, { 6,  64, false,  48},
        { 6,  32, true,   32}, { 6,  64, true,   48},
        {16,  40, false,  40}, {16, 128, false,  48}, {16,  40, true,   40}, {16, 128, true,   48},
        {24,  40, false,  40}, {24, 192, false,  48}, {24,  40, true,   40}, {24, 192, true,   48},
        {25,  40, false,  40}, {25, 200, false,  48}, {25,  80, true,   80}, {25, 200, true,  128},
        {31,  40, false,  40}, {31, 248, false,  48}, {31, 100, true,  100}, {31, 248, true,  128},
    };
    for (const auto& c : gy_cases) {
        const int got = p::midbatch_a10_icb_grid_y(c.n_tok, c.count, c.mb);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL: icb_grid_y(n_tok=%d, count=%d, mb=%d) = %d, want %d\n",
                         c.n_tok, c.count, int(c.mb), got, c.want);
            ++g_fails;
        }
    }
}

// ---- Shared MoE Test Helpers ----

void fill_qk_matrix(std::vector<uint8_t>& raw, int fmt, int rows, int cols, uint64_t seed) {
    const auto gt = static_cast<ggml_type>(fmt);
    ggml_quantize_init(gt);
    const size_t rb = q::row_bytes(fmt, cols);
    raw.resize(size_t(rows) * rb);
    uint64_t st = seed;
    std::vector<float> src(size_t(rows) * size_t(cols));
    for (auto& v : src) v = 0.25f * (rand_u01(st) + rand_u01(st) - 1.0f);
    std::vector<float> imp(size_t(cols), 1.0f);
    ggml_quantize_chunk(gt, src.data(), raw.data(), 0, rows, cols, imp.data());
}

struct PlanarN16ExpertPool {
    int gu_type = kT_Q4_K;
    int d_type = kT_Q6_K;
    int n_exp = 256;
    int n_embd = 2048;
    int n_ff = 512;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t expert_bytes = 0;
    std::vector<std::unique_ptr<Buffer>> distinct_bufs;
    std::vector<const void*> h_table;
    std::unique_ptr<Buffer> d_table;

    void init(int gu_t, int d_t, int ne, int embd, int ff, int distinct, uint64_t seed) {
        gu_type = gu_t;
        d_type = d_t;
        n_exp = ne;
        n_embd = embd;
        n_ff = ff;
        const size_t gu_b = q::row_bytes(gu_type, n_embd) * size_t(n_ff);
        const size_t d_b  = q::row_bytes(d_type,  n_ff)   * size_t(n_embd);
        up_off = (gu_b + 15ULL) & ~15ULL;
        down_off = (up_off + gu_b + 15ULL) & ~15ULL;
        expert_bytes = (down_off + d_b + 15ULL) & ~15ULL;

        auto repack_one = [](int t, const void* src, void* dst, int ni, int no) {
            if (t == kT_Q4_K)      p::repack_q4_k_to_n16_cpu(src, dst, ni, no);
            else if (t == kT_Q5_K) p::repack_q5_k_to_n16_cpu(src, dst, ni, no);
            else                   p::repack_q6_k_to_n16_cpu(src, dst, ni, no);
        };

        distinct_bufs.clear();
        distinct_bufs.reserve(size_t(distinct));
        std::vector<uint8_t> blob(expert_bytes, 0);
        for (int i = 0; i < distinct; ++i) {
            std::vector<uint8_t> gr, ur, dr;
            fill_qk_matrix(gr, gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 1ULL);
            fill_qk_matrix(ur, gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 2ULL);
            fill_qk_matrix(dr, d_type,  n_embd, n_ff, seed + uint64_t(i) * 97ULL + 3ULL);
            std::fill(blob.begin(), blob.end(), uint8_t(0));
            repack_one(gu_type, gr.data(), blob.data(),            n_embd, n_ff);
            repack_one(gu_type, ur.data(), blob.data() + up_off,   n_embd, n_ff);
            repack_one(d_type,  dr.data(), blob.data() + down_off, n_ff,   n_embd);
            auto b = std::make_unique<Buffer>(expert_bytes);
            b->put(blob.data(), expert_bytes);
            distinct_bufs.push_back(std::move(b));
        }

        h_table.resize(size_t(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            h_table[size_t(e)] = distinct_bufs[size_t((e * 7 + 3) % distinct)]->ptr;
        }
        d_table = std::make_unique<Buffer>(size_t(n_exp) * sizeof(const void*));
        d_table->put(h_table.data(), size_t(n_exp) * sizeof(const void*));
        ck(g::metal::register_indirect(d_table->ptr, h_table.data(), h_table.size()));
    }
};

std::vector<int32_t> build_ids_from_counts(int R, int n_used, int n_expert,
                                           const std::vector<int>& counts, uint32_t seed) {
    const int rr = R * n_used;
    const int total = std::accumulate(counts.begin(), counts.end(), 0);
    if (total != rr) throw std::runtime_error("build_ids_from_counts: sum != R * n_used");
    if (int(counts.size()) > n_expert) throw std::runtime_error("build_ids_from_counts: too many experts");

    std::mt19937 rng(seed);
    std::vector<int> eids(static_cast<size_t>(n_expert));
    std::iota(eids.begin(), eids.end(), 0);
    std::shuffle(eids.begin(), eids.end(), rng);

    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) pairs.emplace_back(counts[i], eids[i]);
    std::sort(pairs.begin(), pairs.end(), [](auto a, auto b) { return a.first > b.first; });

    std::vector<std::vector<int32_t>> tok_e(static_cast<size_t>(R));
    std::vector<int> ord(static_cast<size_t>(R));
    std::iota(ord.begin(), ord.end(), 0);
    for (const auto& pr : pairs) {
        if (pr.first > R) throw std::runtime_error("build_ids_from_counts: count > R");
        std::shuffle(ord.begin(), ord.end(), rng);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            return tok_e[size_t(a)].size() < tok_e[size_t(b)].size();
        });
        for (int j = 0; j < pr.first; ++j) tok_e[size_t(ord[size_t(j)])].push_back(pr.second);
    }

    std::vector<int32_t> ids(static_cast<size_t>(rr));
    for (int t = 0; t < R; ++t) {
        auto& te = tok_e[size_t(t)];
        if (int(te.size()) != n_used) throw std::runtime_error("build_ids_from_counts: uneven token load");
        std::shuffle(te.begin(), te.end(), rng);
        for (int k_i = 0; k_i < n_used; ++k_i) ids[size_t(t * n_used + k_i)] = te[size_t(k_i)];
    }
    return ids;
}

std::vector<float> make_moe_x(int R, int n_embd, uint64_t seed, bool outlier) {
    uint64_t st = seed;
    std::vector<float> x(size_t(R) * size_t(n_embd));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = outlier ? ((i & 1u) ? 1000.0f : -1000.0f)
                       : (rand_u01(st) * 2.0f - 1.0f) * 0.5f;
    }
    return x;
}

std::vector<float> make_norm_weights(int R, int n_used, uint64_t seed) {
    uint64_t st = seed;
    std::vector<float> wts(size_t(R) * size_t(n_used));
    for (int t = 0; t < R; ++t) {
        float sm = 0.0f;
        for (int k_i = 0; k_i < n_used; ++k_i) {
            const float w = 0.1f + 0.9f * rand_u01(st);
            wts[size_t(t * n_used + k_i)] = w;
            sm += w;
        }
        for (int k_i = 0; k_i < n_used; ++k_i) wts[size_t(t * n_used + k_i)] /= sm;
    }
    return wts;
}

// ---- Part 2: Apple10 GPU Parity — Whole-Step Metal ICB MoE (R in [12, 31] TM=16 DN + ADAPTIVE=1 grid_y=128) ----

void run_icb_moe_case(const char* label, const PlanarN16ExpertPool& pool, int R, int n_used,
                      const std::vector<int32_t>& ids, const std::vector<float>& x_f32,
                      g::Stream stream, int test_adapt_ov, bool check_icb_det3,
                      bool check_adaptive0_fallback = false,
                      bool expect_bit_exact_vs_baseline = false,
                      bool expect_bit_exact_vs_1497 = false) {
    const int rr = R * n_used;
    const size_t x_n = size_t(R) * size_t(pool.n_embd);
    const size_t mid_n = size_t(rr) * size_t(pool.n_ff);
    const size_t out_n = size_t(rr) * size_t(pool.n_embd);

    std::vector<uint16_t> x_h(x_n);
    ggml_fp32_to_fp16_row(x_f32.data(), reinterpret_cast<ggml_fp16_t*>(x_h.data()), int64_t(x_n));
    Buffer d_xh(x_n * sizeof(uint16_t));
    d_xh.put(x_h.data(), x_n * sizeof(uint16_t));
    Buffer d_ids(size_t(rr) * sizeof(int32_t));
    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
    Buffer d_grp(k::kMmvqIdsGroupBytes);

    // 256-byte pre/post canary guard bands on both mid_h and d_out (preserves 256B alignment).
    constexpr size_t kMidCanary = 128;      // 128 * 2B = 256B
    constexpr uint16_t kMidCanaryVal = 0x5A3Cu;
    constexpr size_t kOutCanary = 64;       // 64 * 4B = 256B
    constexpr float kOutCanaryVal = 1337.25f;

    Buffer d_mid((mid_n + 2 * kMidCanary) * sizeof(uint16_t));
    Buffer d_out((out_n + 2 * kOutCanary) * sizeof(float));
    uint16_t* mid_ptr = d_mid.as<uint16_t>() + kMidCanary;
    float* out_ptr = d_out.as<float>() + kOutCanary;

    const std::vector<uint16_t> mid_init(mid_n + 2 * kMidCanary, kMidCanaryVal);
    const std::vector<float> out_init(out_n + 2 * kOutCanary, kOutCanaryVal);

    auto poison_and_prep = [&]() {
        ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, stream));
        ck(g::stream_synchronize(stream));
        d_mid.put(mid_init.data(), mid_init.size() * sizeof(uint16_t));
        d_out.put(out_init.data(), out_init.size() * sizeof(float));
    };

    auto read_and_check_canaries = [&](std::vector<float>& out, bool& can_ok) {
        const auto mid_full = d_mid.read<uint16_t>(mid_n + 2 * kMidCanary);
        const auto out_full = d_out.read<float>(out_n + 2 * kOutCanary);
        can_ok = true;
        for (size_t i = 0; i < kMidCanary; ++i) {
            if (mid_full[i] != kMidCanaryVal || mid_full[kMidCanary + mid_n + i] != kMidCanaryVal) {
                can_ok = false;
            }
        }
        for (size_t i = 0; i < kOutCanary; ++i) {
            if (std::memcmp(&out_full[i], &kOutCanaryVal, sizeof(float)) != 0 ||
                std::memcmp(&out_full[kOutCanary + out_n + i], &kOutCanaryVal, sizeof(float)) != 0) {
                can_ok = false;
            }
        }
        out.assign(out_full.begin() + ptrdiff_t(kOutCanary),
                   out_full.begin() + ptrdiff_t(kOutCanary + out_n));
    };

    auto dispatch_raw = [&]() -> bool {
        md::moe_a10_group_sort_desc_raw(d_ids.as<int32_t>(), rr, d_grp.ptr, stream);
        if (!md::moe_a10_gu_direct_raw(pool.gu_type, static_cast<const void* const*>(pool.d_table->ptr),
                                       0ULL, pool.up_off, d_grp.ptr, d_xh.ptr, mid_ptr,
                                       pool.n_embd, pool.n_ff, R, rr, n_used, stream,
                                       /*planar_moe_n16=*/true)) {
            return false;
        }
        return md::moe_a10_down_raw(pool.d_type, static_cast<const void* const*>(pool.d_table->ptr),
                                    pool.down_off, d_grp.ptr, mid_ptr, out_ptr,
                                    pool.n_ff, pool.n_embd, rr, n_used, stream,
                                    /*planar_q6_n8=*/false, /*planar_moe_n16=*/true);
    };

    auto exec_eager = [&](int planar_ov, int adapt_ov, std::vector<float>& out, bool& can_ok) {
        ScopedPlanarN16Override n16_ov(planar_ov);
        ScopedAdaptiveOverride ad_ov(adapt_ov);
        poison_and_prep();
        check_cond(dispatch_raw(), label);
        ck(g::stream_synchronize(stream));
        read_and_check_canaries(out, can_ok);
    };

    // Baseline: planar=1, adaptive=0 -> baseline moe_a10_n16.metal (TM=16 GU + baseline DN)
    std::vector<float> ref, got;
    bool ref_can = true, got_can = true;
    exec_eager(1, 0, ref, ref_can);

    // Target config: planar=2, adaptive=test_adapt_ov (-1 for standard midbatch, 1 for ADAPTIVE=1 + midbatch)
    exec_eager(2, test_adapt_ov, got, got_can);
    const auto st = compare_f32(got, ref);

    bool extra_ok = true;
    if (expect_bit_exact_vs_baseline) {
        if (std::memcmp(got.data(), ref.data(), out_n * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: %s did not match baseline moe_a10_n16 bit-identically\n", label);
            extra_ok = false;
        }
    }

    if (check_adaptive0_fallback) {
        // Explicit STRATA_METAL_MOE_N16_ADAPTIVE=0 with PLANAR_MOE_N16=2 must fall back bit-identically to baseline moe_a10_n16.
        std::vector<float> fb;
        bool fb_can = true;
        exec_eager(2, 0, fb, fb_can);
        got_can = got_can && fb_can;
        if (std::memcmp(fb.data(), ref.data(), out_n * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: %s ADAPTIVE=0 override did not match baseline bit-identically\n", label);
            extra_ok = false;
        }
    }

    if (expect_bit_exact_vs_1497) {
        // n_tok=8 (< 12) under ADAPTIVE=1 + midbatch must match #1497 (planar=1, adaptive=1) bit-identically.
        std::vector<float> ref_1497;
        bool c1497 = true;
        exec_eager(1, 1, ref_1497, c1497);
        got_can = got_can && c1497;
        if (std::memcmp(got.data(), ref_1497.data(), out_n * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: %s n_tok<12 did not match #1497 opt DN bit-identically\n", label);
            extra_ok = false;
        }
    }

    bool icb_det_ok = true;
    if (check_icb_det3) {
        ScopedPlanarN16Override n16_ov(2);
        ScopedAdaptiveOverride ad_ov(test_adapt_ov);
        ck(g::begin_capture(stream));
        const bool cap_ok = dispatch_raw();
        g::Graph gr{};
        ck(g::end_capture(stream, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            icb_det_ok = false;
        } else {
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                poison_and_prep();
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                std::vector<float> replay;
                bool r_can = true;
                read_and_check_canaries(replay, r_can);
                got_can = got_can && r_can;
                if (std::memcmp(replay.data(), got.data(), out_n * sizeof(float)) != 0) {
                    icb_det_ok = false;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    const bool pass = ref_can && got_can && extra_ok && icb_det_ok &&
                      (st.nan_inf == 0) && (st.cos >= 0.99999) && (st.rel_l2 <= 1e-3);
    std::printf("  [%s] %-46s cos=%.7f rl2=%.2e max=%.2e nan=%zu can=%d icb3=%d\n",
                pass ? "PASS" : "FAIL", label, st.cos, st.rel_l2, st.max_abs,
                st.nan_inf, int(ref_can && got_can), int(icb_det_ok));
    check_cond(pass, label);
}

void test_apple10_icb_moe_parity(g::Stream stream) {
    std::printf("--- [3] Apple10 GPU Parity: Whole-Step ICB MoE (TM=16 GU + midbatch TM=16 DN) ---\n");
    constexpr int kNExp = 256, kNEmbd = 2048, kNFf = 512, kNUsed = 8;
    const int env_adapt = strata::poly::env::env_tri("STRATA_METAL_MOE_N16_ADAPTIVE");

    PlanarN16ExpertPool pool_q4q6, pool_q5q5;
    pool_q4q6.init(kT_Q4_K, kT_Q6_K, kNExp, kNEmbd, kNFf, 16, 202612301ULL);
    pool_q5q5.init(kT_Q5_K, kT_Q5_K, kNExp, kNEmbd, kNFf, 16, 202612302ULL);

    // R=8 (rr=64, E_uniq=50 > 48): under standard midbatch (<12), stays bit-exact on baseline moe_a10_n16.
    std::vector<int> cnt_r8 = {8, 4, 3, 2, 2};
    cnt_r8.insert(cnt_r8.end(), 45, 1);

    // R=16 (rr=128, E_uniq=75): covers TM=16 (m=16,12,9), TM=8 (m=8,6,4), SIMT (m=3,2,1).
    std::vector<int> cnt_r16 = {16, 12, 9, 8, 6, 4, 3, 2, 2};
    cnt_r16.insert(cnt_r16.end(), 66, 1);

    // R=31 (rr=248, E_uniq=142 > 128): covers multi-tile TM=16 (m=25 -> 16+9),
    // TM=16+TM=8 tail (m=17 -> 16+1), single TM=16 (m=16,15,12,9), TM=8 (m=8,6,4), SIMT (m=3,2,1),
    // plus persistent grid_y=128 wraparound when ADAPTIVE=1 is also active.
    std::vector<int> cnt_r31_wrap = {25, 17, 16, 15, 12, 9, 8, 6, 4, 3, 2};
    cnt_r31_wrap.insert(cnt_r31_wrap.end(), 131, 1);

    // R=31 heavy tail (rr=248, E_uniq=113): adds m=31 (16+15) and m=24 (16+8 exact TM=8 tail).
    std::vector<int> cnt_r31_heavy = {31, 24, 17, 16, 15, 12, 9, 8, 6, 4, 3, 2};
    cnt_r31_heavy.insert(cnt_r31_heavy.end(), 101, 1);

    const PlanarN16ExpertPool* pools[2] = {&pool_q4q6, &pool_q5q5};
    const char* fnames[2] = {"Q4/Q6", "Q5/Q5"};

    // 3A. Standard STRATA_METAL_PLANAR_MOE_N16=midbatch (ADAPTIVE unset: baseline TM=16 GU + grid_y=count midbatch TM=16 DN).
    if (env_adapt == -1) {
        for (int fi = 0; fi < 2; ++fi) {
            {
                auto ids = build_ids_from_counts(8, kNUsed, kNExp, cnt_r8, 7001u + uint32_t(fi));
                auto x = make_moe_x(8, kNEmbd, 7011ULL + uint64_t(fi), false);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ICB %s R=8 (<12 base DN, bit-exact)", fnames[fi]);
                run_icb_moe_case(lbl, *pools[fi], 8, kNUsed, ids, x, stream,
                                 /*test_adapt_ov=*/-1, /*check_icb_det3=*/true,
                                 /*check_adaptive0_fallback=*/true,
                                 /*expect_bit_exact_vs_baseline=*/true);
            }
            {
                auto ids = build_ids_from_counts(16, kNUsed, kNExp, cnt_r16, 7101u + uint32_t(fi));
                auto x = make_moe_x(16, kNEmbd, 7111ULL + uint64_t(fi), false);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ICB %s R=16 (base GU + tm16 DN, gy=cnt)", fnames[fi]);
                run_icb_moe_case(lbl, *pools[fi], 16, kNUsed, ids, x, stream,
                                 /*test_adapt_ov=*/-1, /*check_icb_det3=*/true,
                                 /*check_adaptive0_fallback=*/true);
            }
            {
                auto ids = build_ids_from_counts(31, kNUsed, kNExp, cnt_r31_wrap, 7201u + uint32_t(fi));
                auto x = make_moe_x(31, kNEmbd, 7211ULL + uint64_t(fi), false);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ICB %s R=31 (base GU + tm16 DN, gy=cnt)", fnames[fi]);
                run_icb_moe_case(lbl, *pools[fi], 31, kNUsed, ids, x, stream,
                                 /*test_adapt_ov=*/-1, /*check_icb_det3=*/true,
                                 /*check_adaptive0_fallback=*/true);
            }
            {
                auto ids = build_ids_from_counts(31, kNUsed, kNExp, cnt_r31_heavy, 7301u + uint32_t(fi));
                auto xo = make_moe_x(31, kNEmbd, 7311ULL + uint64_t(fi), true);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ICB %s R=31 |x|=1000 outlier (m=31,24)", fnames[fi]);
                run_icb_moe_case(lbl, *pools[fi], 31, kNUsed, ids, xo, stream,
                                 /*test_adapt_ov=*/-1, /*check_icb_det3=*/true);
            }
        }

        // Edge shape n_sb == 1 (ni=256, n_ff=256) at R=16 to cover sg=0 empty K-slice (sb0 == sb1 == 0).
        for (int fi = 0; fi < 2; ++fi) {
            PlanarN16ExpertPool tiny_pool;
            tiny_pool.init(fi == 0 ? kT_Q4_K : kT_Q5_K, fi == 0 ? kT_Q6_K : kT_Q5_K,
                           128, 256, 256, 8, 7401ULL + uint64_t(fi));
            auto ids = build_ids_from_counts(16, kNUsed, 128, cnt_r16, 7411u + uint32_t(fi));
            auto x = make_moe_x(16, 256, 7421ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "ICB %s R=16 n_sb=1 (256x256, tm16)", fnames[fi]);
            run_icb_moe_case(lbl, tiny_pool, 16, kNUsed, ids, x, stream,
                             /*test_adapt_ov=*/-1, /*check_icb_det3=*/true);
        }

        // Verify standard PLANAR_MOE_N16=midbatch NEVER warmed kN16OptLibName.
        check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0,
                   "standard midbatch ICB must keep warmed_n16_opt == 0");
    } else {
        std::printf("  [SKIP] Section 3A standard midbatch ICB (external STRATA_METAL_MOE_N16_ADAPTIVE=%d set)\n",
                    env_adapt);
    }

    // 3B. Explicit STRATA_METAL_MOE_N16_ADAPTIVE=1 + PLANAR_MOE_N16=midbatch (grid_y=128 persistent wraparound at R=31).
    for (int fi = 0; fi < 2; ++fi) {
        {
            auto ids = build_ids_from_counts(8, kNUsed, kNExp, cnt_r8, 7501u + uint32_t(fi));
            auto x = make_moe_x(8, kNEmbd, 7511ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "ICB+ADAPT1 %s R=8 (<12 #1497 bit-exact)", fnames[fi]);
            run_icb_moe_case(lbl, *pools[fi], 8, kNUsed, ids, x, stream,
                             /*test_adapt_ov=*/1, /*check_icb_det3=*/true,
                             /*check_adaptive0_fallback=*/true,
                             /*expect_bit_exact_vs_baseline=*/false,
                             /*expect_bit_exact_vs_1497=*/true);
        }
        {
            auto ids = build_ids_from_counts(31, kNUsed, kNExp, cnt_r31_wrap, 7601u + uint32_t(fi));
            auto x = make_moe_x(31, kNEmbd, 7611ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "ICB+ADAPT1 %s R=31 (gy=128, E=142>128)", fnames[fi]);
            run_icb_moe_case(lbl, *pools[fi], 31, kNUsed, ids, x, stream,
                             /*test_adapt_ov=*/1, /*check_icb_det3=*/true,
                             /*check_adaptive0_fallback=*/true);
        }
    }
}

// ---- Part 3: Apple10 GPU Parity — Batched R=32..64 Hybrid m==1 SIMT+NAX MoE ----

void run_moe_case(const char* label, const PlanarN16ExpertPool& pool, int R, int n_used,
                  const std::vector<int32_t>& ids, const std::vector<float>& wts,
                  const std::vector<float>& x_f32, float clamp_limit,
                  bool use_xh_pre, bool add_to_out, g::Stream stream,
                  bool check_det3 = false, int moe_mode = 2,
                  bool expect_bit_exact_vs_ref = false) {
    const size_t x_n = size_t(R) * size_t(pool.n_embd);
    const size_t rr = size_t(R) * size_t(n_used);

    Buffer d_xn(x_n * sizeof(float));
    d_xn.put(x_f32.data(), x_n * sizeof(float));

    std::vector<uint16_t> x_h(x_n);
    ggml_fp32_to_fp16_row(x_f32.data(), reinterpret_cast<ggml_fp16_t*>(x_h.data()), int64_t(x_n));
    Buffer d_xh(x_n * sizeof(uint16_t));
    d_xh.put(x_h.data(), x_n * sizeof(uint16_t));

    Buffer d_ids(rr * sizeof(int32_t));
    d_ids.put(ids.data(), rr * sizeof(int32_t));
    Buffer d_wts(rr * sizeof(float));
    d_wts.put(wts.data(), rr * sizeof(float));

    std::vector<float> seed_fo(x_n);
    for (size_t i = 0; i < x_n; ++i) seed_fo[i] = 0.25f * std::sin(float(i) * 0.13f + 0.7f);
    Buffer d_fo(x_n * sizeof(float));

    auto exec_once = [&](int planar_ov, std::vector<float>& out) {
        ScopedPlanarN16Override n16_ov(planar_ov);
        ScopedMoeOverride moe_ov(moe_mode);
        if (add_to_out) {
            d_fo.put(seed_fo.data(), x_n * sizeof(float));
        } else {
            ck(g::memset_async(d_fo.ptr, 0xFF, x_n * sizeof(float), stream));
            ck(g::stream_synchronize(stream));
        }
        const bool ok = p::metal_moe_mpp_a10_run(
            static_cast<const void* const*>(pool.d_table->ptr),
            pool.gu_type, pool.d_type, pool.up_off, pool.down_off,
            pool.n_exp, n_used, pool.n_embd, pool.n_ff, R, clamp_limit,
            use_xh_pre ? nullptr : d_xn.as<float>(), d_ids.as<int32_t>(),
            d_wts.as<float>(), d_fo.as<float>(), stream,
            use_xh_pre ? d_xh.ptr : nullptr, add_to_out,
            /*planar_q6_n8=*/false, /*planar_moe_n16=*/true);
        check_cond(ok, label);
        ck(g::stream_synchronize(stream));
        out = d_fo.read<float>(x_n);
    };

    std::vector<float> ref, got;
    exec_once(1, ref);
    exec_once(2, got);
    const auto st = compare_f32(got, ref);
    bool exact_ok = true;
    if (expect_bit_exact_vs_ref) {
        exact_ok = (std::memcmp(got.data(), ref.data(), x_n * sizeof(float)) == 0);
    }
    bool det_ok = true;
    if (check_det3) {
        std::vector<float> run2, run3;
        exec_once(2, run2);
        exec_once(2, run3);
        det_ok = (std::memcmp(got.data(), run2.data(), x_n * sizeof(float)) == 0) &&
                 (std::memcmp(got.data(), run3.data(), x_n * sizeof(float)) == 0);
    }
    const bool pass = (st.nan_inf == 0) && (st.cos >= 0.99999) && (st.rel_l2 <= 1e-3) && det_ok && exact_ok;
    std::printf("  [%s] %-46s cos=%.7f rl2=%.2e max=%.2e nan=%zu det3=%d\n",
                pass ? "PASS" : "FAIL", label, st.cos, st.rel_l2, st.max_abs, st.nan_inf, int(det_ok));
    check_cond(pass, label);
}

void test_apple10_moe_parity(g::Stream stream) {
    std::printf("--- [4] Apple10 GPU Parity: Batched R=32..64 Hybrid m==1 SIMT+NAX MoE ---\n");
    constexpr int kNExp = 256, kNEmbd = 2048, kNFf = 512, kNUsed = 8;

    PlanarN16ExpertPool pool_q4q6, pool_q5q5;
    pool_q4q6.init(kT_Q4_K, kT_Q6_K, kNExp, kNEmbd, kNFf, 16, 202612291ULL);
    pool_q5q5.init(kT_Q5_K, kT_Q5_K, kNExp, kNEmbd, kNFf, 16, 202612292ULL);

    const std::vector<int> cnt_r16 = {
        16, 15, 12, 10, 9, 8, 7, 6, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1
    };
    const std::vector<int> cnt_r32 = {
        32, 24, 17, 17, 16, 15, 12, 10, 9, 8, 7, 6, 5,
        4, 4, 4, 4, 4, 4,
        3, 3, 3, 3, 3, 3,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };
    // Mixed m including {1, 2, 3, 4, 16, 17, 32, 33, 34, 35, 36} (verifies tot=33 full_t=1, rem_t=1 stays on NAX & 3x deterministic).
    const std::vector<int> cnt_r48 = {
        36, 35, 34, 33, 32, 32, 31, 24, 17, 17, 16, 15, 12, 9, 8, 8, 6, 4, 4, 3, 3, 2, 1, 1, 1
    };
    const std::vector<int> cnt_r64 = {
        38, 36, 35, 34, 33, 32, 32, 31, 24, 20, 17, 17, 16, 15, 12, 10, 9, 8, 8, 6, 5,
        4, 4, 4, 4, 4,
        3, 3, 3, 3, 3, 3,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };

    const PlanarN16ExpertPool* pools[2] = {&pool_q4q6, &pool_q5q5};
    const char* fnames[2] = {"Q4/Q6", "Q5/Q5"};

    struct RCase { int R; const std::vector<int>* cnt; bool xh; bool add; float clamp; bool det3; int mode; };
    const RCase sweep[] = {
        {32, &cnt_r32, true,  false, 7.0f, true,  2},
        {32, &cnt_r32, false, true,  0.0f, false, 4},
        {48, &cnt_r48, true,  false, 7.0f, true,  2},
        {48, &cnt_r48, false, true,  0.0f, false, 4},
        {64, &cnt_r64, true,  true,  7.0f, true,  2},
        {64, &cnt_r64, false, false, 0.0f, false, 2},
    };

    for (int fi = 0; fi < 2; ++fi) {
        // Negative boundary check: R=16 (< 32) in moe_mpp_a10 stays bit-identical to planar=1 (no hybrid split).
        {
            auto ids = build_ids_from_counts(16, kNUsed, kNExp, cnt_r16, 901u + uint32_t(fi));
            auto wts = make_norm_weights(16, kNUsed, 911ULL + uint64_t(fi));
            auto x   = make_moe_x(16, kNEmbd, 921ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=16 (<32 mpp unchanged, bit-exact)", fnames[fi]);
            run_moe_case(lbl, *pools[fi], 16, kNUsed, ids, wts, x, 7.0f, true, false, stream,
                         false, 2, /*expect_bit_exact_vs_ref=*/true);
        }

        for (const auto& sc : sweep) {
            auto ids = build_ids_from_counts(sc.R, kNUsed, kNExp, *sc.cnt, uint32_t(1000 + sc.R * 17 + fi));
            auto wts = make_norm_weights(sc.R, kNUsed, 2000ULL + uint64_t(sc.R * 31 + fi));
            auto x   = make_moe_x(sc.R, kNEmbd, 3000ULL + uint64_t(sc.R * 43 + fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=%d m%d %s %s cl=%.0f",
                          fnames[fi], sc.R, sc.mode, sc.xh ? "xh" : "f32",
                          sc.add ? "add1" : "add0", sc.clamp);
            run_moe_case(lbl, *pools[fi], sc.R, kNUsed, ids, wts, x, sc.clamp,
                         sc.xh, sc.add, stream, sc.det3, sc.mode);
        }

        // All-small (n_nax == 0, F1 m==1): R=32 (256 experts x m=1) and R=48 n_used=4 (192 experts x m=1).
        {
            std::vector<int> c32(256, 1);
            auto ids = build_ids_from_counts(32, kNUsed, kNExp, c32, 4101u + uint32_t(fi));
            auto wts = make_norm_weights(32, kNUsed, 4111ULL + uint64_t(fi));
            auto x   = make_moe_x(32, kNEmbd, 4121ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=32 all-small (n_nax==0, F1)", fnames[fi]);
            run_moe_case(lbl, *pools[fi], 32, kNUsed, ids, wts, x, 0.0f, false, true, stream, true);
        }
        {
            std::vector<int> c48(192, 1);
            auto ids = build_ids_from_counts(48, 4, kNExp, c48, 4201u + uint32_t(fi));
            auto wts = make_norm_weights(48, 4, 4211ULL + uint64_t(fi));
            auto x   = make_moe_x(48, kNEmbd, 4221ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=48 all-small (n_nax==0, F1)", fnames[fi]);
            run_moe_case(lbl, *pools[fi], 48, 4, ids, wts, x, 7.0f, true, false, stream, true);
        }

        // All-large (n_simt == 0): R=32 (16 experts x m=16) and R=48 (16 experts x m=24).
        {
            std::vector<int> c32(16, 16);
            auto ids = build_ids_from_counts(32, kNUsed, kNExp, c32, 4301u + uint32_t(fi));
            auto wts = make_norm_weights(32, kNUsed, 4311ULL + uint64_t(fi));
            auto x   = make_moe_x(32, kNEmbd, 4321ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=32 all-large (n_simt==0)", fnames[fi]);
            run_moe_case(lbl, *pools[fi], 32, kNUsed, ids, wts, x, 0.0f, true, true, stream);
        }
        {
            std::vector<int> c48(16, 24);
            auto ids = build_ids_from_counts(48, kNUsed, kNExp, c48, 4401u + uint32_t(fi));
            auto wts = make_norm_weights(48, kNUsed, 4411ULL + uint64_t(fi));
            auto x   = make_moe_x(48, kNEmbd, 4421ULL + uint64_t(fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=48 all-large (n_simt==0)", fnames[fi]);
            run_moe_case(lbl, *pools[fi], 48, kNUsed, ids, wts, x, 7.0f, false, false, stream);
        }

        // Invalid expert IDs (-1 and n_expert) mixed with valid IDs.
        for (int R : {32, 48}) {
            const auto& cnt = (R == 32) ? cnt_r32 : cnt_r48;
            auto ids = build_ids_from_counts(R, kNUsed, kNExp, cnt, uint32_t(4500 + R + fi));
            ids[0] = -1;
            ids[7] = kNExp;
            ids[ids.size() / 2] = -1;
            ids[ids.size() - 1] = kNExp + 3;
            auto wts = make_norm_weights(R, kNUsed, 4510ULL + uint64_t(R + fi));
            auto x   = make_moe_x(R, kNEmbd, 4520ULL + uint64_t(R + fi), false);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=%d invalid IDs (-1, >=n_exp)", fnames[fi], R);
            run_moe_case(lbl, *pools[fi], R, kNUsed, ids, wts, x, 7.0f, true, true, stream);
        }

        // |x| = 1000 outlier stress (0 NaN/Inf).
        for (int R : {32, 48}) {
            const auto& cnt = (R == 32) ? cnt_r32 : cnt_r48;
            auto ids = build_ids_from_counts(R, kNUsed, kNExp, cnt, uint32_t(4600 + R + fi));
            auto wts = make_norm_weights(R, kNUsed, 4610ULL + uint64_t(R + fi));
            auto xo  = make_moe_x(R, kNEmbd, 4620ULL + uint64_t(R + fi), true);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s R=%d |x|=1000 outlier", fnames[fi], R);
            run_moe_case(lbl, *pools[fi], R, kNUsed, ids, wts, xo, 7.0f, true, false, stream);
        }
    }

    // Edge shape n_sb == 1 (ni=256, n_ff=256) at R=32 to cover simt_gu_4sg_m1 empty K-split half (sb0 == sb1 == 0).
    for (int fi = 0; fi < 2; ++fi) {
        PlanarN16ExpertPool tiny_pool;
        tiny_pool.init(fi == 0 ? kT_Q4_K : kT_Q5_K, fi == 0 ? kT_Q6_K : kT_Q5_K,
                       128, 256, 256, 8, 4701ULL + uint64_t(fi));
        auto ids = build_ids_from_counts(32, kNUsed, 128, cnt_r32, 4711u + uint32_t(fi));
        auto wts = make_norm_weights(32, kNUsed, 4721ULL + uint64_t(fi));
        auto x   = make_moe_x(32, 256, 4731ULL + uint64_t(fi), false);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "%s R=32 n_sb=1 (256x256, simt_gu k_sg0=0)", fnames[fi]);
        run_moe_case(lbl, tiny_pool, 32, kNUsed, ids, wts, x, 7.0f, true, false, stream, /*check_det3=*/true);
    }
    p::metal_moe_mpp_a10_release_scratch(stream);
}

// ---- Part 4: Apple10 GPU Parity — Dense D1_1x48 (1x48_k64_sg1 wide + 1x48_k8 narrow) ----

std::vector<uint8_t> make_q8_k8_weights(int ni, int no, uint32_t seed) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t rb = q::row_bytes(kT_Q8_0, ni);
    std::vector<uint8_t> raw(size_t(no) * rb);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    std::vector<float> chunk(size_t(std::min(no, 256)) * size_t(ni));
    std::vector<float> imp(size_t(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += 256) {
        const int rc = std::min(256, no - r0);
        for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, chunk.data(), raw.data() + size_t(r0) * rb,
                            0, rc, ni, imp.data());
    }
    std::vector<uint8_t> k8(raw.size());
    p::repack_q8_0_to_k8_cpu(raw.data(), k8.data(), ni, no);
    return k8;
}

std::vector<float> make_dense_x(int rows, int ni, uint32_t seed, bool outlier) {
    std::mt19937 rng(seed);
    std::vector<float> x(size_t(rows) * size_t(ni));
    if (outlier) {
        std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
        for (auto& v : x) v = tiny(rng);
        for (int r = 0; r < rows; ++r) {
            const size_t base = size_t(r) * size_t(ni);
            x[base + size_t((r * 37 + 3) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
            x[base + size_t((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
        }
    } else {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int r = 0; r < rows; ++r) {
            double sq = 0.0;
            const size_t base = size_t(r) * size_t(ni);
            for (int c = 0; c < ni; ++c) {
                const float v = std::clamp(dist(rng), -3.0f, 3.0f);
                x[base + size_t(c)] = v;
                sq += double(v) * double(v);
            }
            const float inv = float(1.0 / std::sqrt(sq / double(ni) + 1e-12));
            for (int c = 0; c < ni; ++c) x[base + size_t(c)] *= inv;
        }
    }
    return x;
}

void run_dense_r48_case(const char* label, int ni, const std::vector<int>& n_outs,
                        int rows, uint32_t seed, bool outlier, bool check_det3, g::Stream stream) {
    const int count = int(n_outs.size());
    std::vector<std::unique_ptr<Buffer>> w_bufs;
    std::vector<std::unique_ptr<ScopedK8Reg>> w_regs;
    std::vector<const void*> ws(static_cast<size_t>(count));
    for (int j = 0; j < count; ++j) {
        auto k8 = make_q8_k8_weights(ni, n_outs[size_t(j)], seed + uint32_t(j * 97 + 1));
        auto b = std::make_unique<Buffer>(k8.size());
        b->put(k8.data(), k8.size());
        ws[size_t(j)] = b->ptr;
        w_regs.push_back(std::make_unique<ScopedK8Reg>(b->ptr, k8.size(), ni, n_outs[size_t(j)]));
        w_bufs.push_back(std::move(b));
    }

    auto x = make_dense_x(rows, ni, seed + 503u, outlier);
    Buffer d_x(x.size() * sizeof(float));
    d_x.put(x.data(), x.size() * sizeof(float));

    // Allocate pre/post canary guard bands (64 floats = 256 bytes each side, preserving 256B alignment).
    constexpr size_t kCanary = 64;
    constexpr float kCanaryVal = 1337.25f;
    std::vector<std::unique_ptr<Buffer>> y_bufs;
    std::vector<float*> ys(static_cast<size_t>(count));
    std::vector<size_t> y_elems(static_cast<size_t>(count));
    for (int j = 0; j < count; ++j) {
        const size_t ne = size_t(rows) * size_t(n_outs[size_t(j)]);
        y_elems[size_t(j)] = ne;
        auto b = std::make_unique<Buffer>((ne + 2 * kCanary) * sizeof(float));
        ys[size_t(j)] = b->as<float>() + kCanary;
        y_bufs.push_back(std::move(b));
    }

    auto exec_once = [&](int planar_ov, std::vector<std::vector<float>>& outs, bool& canary_ok) {
        ScopedB64Override b64_ov(1);
        ScopedPlanarN16Override n16_ov(planar_ov);
        for (int j = 0; j < count; ++j) {
            std::vector<float> fill(y_elems[size_t(j)] + 2 * kCanary, kCanaryVal);
            y_bufs[size_t(j)]->put(fill.data(), fill.size() * sizeof(float));
        }
        void* x_h = p::metal_dense_a10_b64_to_half(d_x.as<float>(), ni, rows, stream);
        check_cond(x_h != nullptr, "dense_a10_b64_to_half != nullptr");
        const bool ok = p::metal_dense_a10_b64_mul_many_f16(
            kT_Q8_0, ws.data(), x_h, ys.data(), n_outs.data(), count, ni, rows, stream);
        check_cond(ok, label);
        ck(g::stream_synchronize(stream));

        outs.resize(size_t(count));
        canary_ok = true;
        for (int j = 0; j < count; ++j) {
            const size_t ne = y_elems[size_t(j)];
            auto full = y_bufs[size_t(j)]->read<float>(ne + 2 * kCanary);
            for (size_t i = 0; i < kCanary; ++i) {
                if (std::memcmp(&full[i], &kCanaryVal, sizeof(float)) != 0 ||
                    std::memcmp(&full[kCanary + ne + i], &kCanaryVal, sizeof(float)) != 0) {
                    canary_ok = false;
                }
            }
            outs[size_t(j)].assign(full.begin() + ptrdiff_t(kCanary),
                                   full.begin() + ptrdiff_t(kCanary + ne));
        }
    };

    std::vector<std::vector<float>> ref, got;
    bool ref_can = true, got_can = true;
    exec_once(1, ref, ref_can);
    exec_once(2, got, got_can);

    double min_cos = 1.0, max_rl2 = 0.0, max_abs = 0.0;
    size_t total_nan = 0;
    for (int j = 0; j < count; ++j) {
        const auto st = compare_f32(got[size_t(j)], ref[size_t(j)]);
        min_cos = std::min(min_cos, st.cos);
        max_rl2 = std::max(max_rl2, st.rel_l2);
        max_abs = std::max(max_abs, st.max_abs);
        total_nan += st.nan_inf;
    }

    bool det_ok = true;
    if (check_det3) {
        std::vector<std::vector<float>> r2, r3;
        bool c2 = true, c3 = true;
        exec_once(2, r2, c2);
        exec_once(2, r3, c3);
        got_can = got_can && c2 && c3;
        for (int j = 0; j < count; ++j) {
            if (std::memcmp(got[size_t(j)].data(), r2[size_t(j)].data(),
                            y_elems[size_t(j)] * sizeof(float)) != 0 ||
                std::memcmp(got[size_t(j)].data(), r3[size_t(j)].data(),
                            y_elems[size_t(j)] * sizeof(float)) != 0) {
                det_ok = false;
            }
        }
    }

    const bool pass = ref_can && got_can && (total_nan == 0) &&
                      (min_cos >= 0.999999) && (max_rl2 <= 1e-4) && det_ok;
    std::printf("  [%s] %-46s cos=%.8f rl2=%.2e max=%.2e nan=%zu can=%d det3=%d\n",
                pass ? "PASS" : "FAIL", label, min_cos, max_rl2, max_abs,
                total_nan, int(ref_can && got_can), int(det_ok));
    check_cond(pass, label);
}

void test_apple10_dense_r48_parity(g::Stream stream) {
    std::printf("--- [5] Apple10 GPU Parity: Dense D1_1x48 (1x48_k64_sg1 wide + 1x48_k8 narrow) ---\n");
    for (int R : {33, 35, 40, 47, 48}) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "wide single no=6144 R=%d", R);
        run_dense_r48_case(lbl, 2048, {6144}, R, uint32_t(5000 + R), false, (R == 48), stream);

        std::snprintf(lbl, sizeof(lbl), "wide count=2 {2048,2048} R=%d", R);
        run_dense_r48_case(lbl, 2048, {2048, 2048}, R, uint32_t(5100 + R), false, false, stream);

        std::snprintf(lbl, sizeof(lbl), "wide count=3 {2048,1024,1024} R=%d", R);
        run_dense_r48_case(lbl, 2048, {2048, 1024, 1024}, R, uint32_t(5200 + R), false, false, stream);

        std::snprintf(lbl, sizeof(lbl), "narrow single no=2048 R=%d", R);
        run_dense_r48_case(lbl, 2048, {2048}, R, uint32_t(5300 + R), false, (R == 48), stream);

        std::snprintf(lbl, sizeof(lbl), "narrow single no=512 R=%d", R);
        run_dense_r48_case(lbl, 2048, {512}, R, uint32_t(5400 + R), false, false, stream);

        std::snprintf(lbl, sizeof(lbl), "narrow count=2 {512,512} R=%d", R);
        run_dense_r48_case(lbl, 2048, {512, 512}, R, uint32_t(5500 + R), false, false, stream);
    }

    // Non-multiple-of-16 cur_no tails + OOB canary checks (covers both 1x48_k8 and 1x48_k64_sg1).
    for (int R : {33, 48}) {
        for (int no : {1, 7, 17, 50, 2065}) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "tail cur_no=%d R=%d (canary)", no, R);
            run_dense_r48_case(lbl, 2048, {no}, R, uint32_t(5600 + R * 13 + no), false, false, stream);
        }
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "tail count=2 {2048,17} R=%d (canary)", R);
        run_dense_r48_case(lbl, 2048, {2048, 17}, R, uint32_t(5700 + R), false, false, stream);
    }

    // Non-512 ni parity for both wide (TK=64 fast path) and narrow (fallback loop) at R=48.
    run_dense_r48_case("ni=768 wide no=2560 R=48 (tk64 fast)", 768, {2560}, 48, 5801u, false, false, stream);
    run_dense_r48_case("fallback ni=768 narrow no=512 R=48",  768, {512},  48, 5802u, false, false, stream);

    // |x|=1000 outlier stress + 3x bit-exact determinism for wide and narrow at R=48.
    run_dense_r48_case("outlier |x|=1000 wide no=6144 R=48",  2048, {6144}, 48, 5901u, true, true, stream);
    run_dense_r48_case("outlier |x|=1000 narrow no=2048 R=48", 2048, {2048}, 48, 5902u, true, true, stream);
}

}  // namespace

int main() {
    try {
        g::metal::set_optimize(true);

        // 1. Default-OFF & zero-compile / zero-warmup checks MUST run before any mid-batch enablement.
        test_default_off_and_zero_compile();

        // 2. Policy, synthetic MetalHwTopo tier whitelist, simt_max_m & icb_grid_y checks (runs on all Macs).
        test_policy_and_tier_whitelist();

        const auto real_topo = md::hw_topo();
        const bool is_a10_m4 = real_topo.is_apple10 &&
                               !md::metal_force_m3_enabled() &&
                               (md::mm_backend() == md::MmBackend::Metal4Mpp);
        if (!is_a10_m4) {
            std::printf("SKIP Apple10 GPU parity (not Apple10 Metal4Mpp; all policy & zero-compile checks ran)\n");
            return g_fails == 0 ? 0 : 1;
        }

        // On non-Ultra Apple10 silicon (e.g. Apple10 Pro / M5), apply a scoped Ultra topo override
        // so Apple10 GPU kernels are still parity-verified; on real Apple10 Ultra, run un-overridden.
        const auto ultra256 = make_topo(17, 64, 256, true, false);
        const bool need_topo_ov = !md::is_apple10_ultra_96g_tier(real_topo);
        ScopedTopoOverride gpu_topo_ov(need_topo_ov ? &ultra256 : nullptr);
        ScopedAutotuneOverride auto_ov(1);
        ScopedForceM3Override fm3_ov(0);
        ScopedPrefillA10Override pa10_ov(1);
        ScopedDenseA10Override da10_ov(1);

        // Verify standard PLANAR_MOE_N16=midbatch (ADAPTIVE unset/OFF) warms 7 mid-batch MoE + 2 Dense R48
        // + 4 baseline moe_a10_n16 PSOs while keeping kN16OptLibName strictly at 0 compiles!
        {
            ScopedPlanarN16Override n16_ov(2);
            ScopedAdaptiveOverride adapt_ov(-1);
            ScopedMoeOverride moe_ov(2);
            ScopedB64Override b64_ov(1);
            p::warm_moe_mpp_a10_pipelines();
            p::warm_moe_a10_pipelines();
            p::warm_dense_a10_b64_pipelines();
            check_cond(md::midbatch_a10_moe_pipelines_probed_for_test(), "enabled moe_probed == true");
            check_cond(md::midbatch_a10_dense_r48_pipelines_probed_for_test(), "enabled dense_r48_probed == true");
            check_cond(md::midbatch_a10_warmed_moe_pipelines_for_test() == 7, "warmed 7 midbatch MoE PSOs");
            check_cond(md::midbatch_a10_warmed_dense_r48_pipelines_for_test() == 2, "warmed 2 midbatch Dense R48 PSOs");
            if (strata::poly::env::env_tri("STRATA_METAL_MOE_N16_ADAPTIVE") != 1) {
                check_cond(md::moe_a10_warmed_n16_opt_pipelines_for_test() == 0,
                           "PLANAR_MOE_N16=midbatch with ADAPTIVE unset/OFF keeps warmed_n16_opt == 0");
                check_cond(md::moe_a10_warmed_n16_pipelines_for_test() == 4,
                           "PLANAR_MOE_N16=midbatch warms 4 baseline moe_a10_n16 PSOs");
            }
            check_cond(md::midbatch_a10_moe_ready(), "midbatch_a10_moe_ready() == true");
            check_cond(md::midbatch_a10_dense_r48_ready(), "midbatch_a10_dense_r48_ready() == true");
            check_cond(p::metal_moe_a10_fits(kT_Q4_K, kT_Q6_K, 2048, 512, 16, 8, true), "moe_a10_fits Q4/Q6 R=16");
            check_cond(p::metal_moe_a10_fits(kT_Q4_K, kT_Q6_K, 2048, 512, 31, 8, true), "moe_a10_fits Q4/Q6 R=31");
            check_cond(p::metal_moe_a10_fits(kT_Q5_K, kT_Q5_K, 2048, 512, 31, 8, true), "moe_a10_fits Q5/Q5 R=31");
        }

        StreamGuard sg;
        test_apple10_icb_moe_parity(sg.s);
        test_apple10_moe_parity(sg.s);
        test_apple10_dense_r48_parity(sg.s);

        if (g_fails == 0) {
            std::printf("ALL midbatch_a10_parity checks PASSED\n");
            return 0;
        }
        std::fprintf(stderr, "midbatch_a10_parity FAILED (%d failures)\n", g_fails);
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "midbatch_a10_parity EXCEPTION: %s\n", e.what());
        return 1;
    }
}
