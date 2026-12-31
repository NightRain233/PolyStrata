// metal/poly_tests/dense_a10_b64_parity.cpp - Unit parity, guard, outlier, and Metal ICB
// capture/replay tests for opt-in Apple10 Metal 4 pure-lossless FP16 (rows in [17, 256])
// TileQ8_0_K8 dense decode GEMM (STRATA_METAL_DENSE_A10_B64).
//
// Runs cleanly on all Macs:
//  - On non-Apple10 (e.g. M4 Apple9): verifies Default-OFF (0 B scratch, 0 PSOs probed),
//    override(0/1), fail-closed on non-Apple10, optimize=false, force_m3=1, non-Metal4Mpp,
//    all 5-bucket kernel selector boundaries, hostile/invalid shape & pointer guards, and
//    compile-checks all 6 dense_a10_b64.metal pipelines when Metal4Mpp is available.
//  - On Apple10: runs all policy/guard tests plus pre-warm capture safety, f32_to_half parity
//    up to 2.0 MiB (256 x 4096), all 5 Qwen4 shapes across R in {17, 32, 33, 64, 65, 96, 128,
//    129, 251, 256} vs CPU FP16-rounded ref & dense_a10_b32, non-512 ni={256, 768} fallback
//    parity, non-multiple cur_no={1, 7, 50, 2065} x rows=96 OOB NaN/canary checks across all 5
//    GEMM kernels (including sg1 direct acc.store), |x|=1000 outlier stress, ParallelScope
//    shared-x_h concurrency parity, and 3x Metal ICB graph capture + mutated replay bit-exactness.
#include "test_utils.hpp"
#include "../src/poly/dense_a10_b32.hpp"
#include "../src/poly/dense_a10_b64.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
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
namespace q = strata::quant;

namespace {

struct ScopedB64Override {
    explicit ScopedB64Override(int v) noexcept { p::metal_dense_a10_b64_set_override(v); }
    ~ScopedB64Override() { p::metal_dense_a10_b64_set_override(-1); }
};

struct ScopedB32Override {
    explicit ScopedB32Override(int v) noexcept { p::metal_dense_a10_b32_set_override(v); }
    ~ScopedB32Override() { p::metal_dense_a10_b32_set_override(-1); }
};

struct ScopedForceM3Override {
    explicit ScopedForceM3Override(int v) noexcept { md::set_metal_force_m3_override_for_test(v); }
    ~ScopedForceM3Override() { md::set_metal_force_m3_override_for_test(-1); }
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

std::vector<uint8_t> make_q8_weights(int ni, int no, std::mt19937& rng, float scale = 0.08f) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<uint8_t> raw(size_t(no) * row_b);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> chunk(size_t(std::min(no, 256)) * size_t(ni));
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += 256) {
        const int rc = std::min(256, no - r0);
        for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, chunk.data(), raw.data() + size_t(r0) * row_b,
                            0, rc, ni, imp.data());
    }
    return raw;
}

std::vector<float> make_unit_rms_x(int rows, int ni, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(size_t(rows) * size_t(ni));
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int c = 0; c < ni; ++c) {
            const float v = std::clamp(dist(rng), -3.0f, 3.0f);
            x[size_t(r) * size_t(ni) + size_t(c)] = v;
            sq += double(v) * double(v);
        }
        const float inv = float(1.0 / std::sqrt(sq / double(ni) + 1e-12));
        for (int c = 0; c < ni; ++c) {
            x[size_t(r) * size_t(ni) + size_t(c)] *= inv;
        }
    }
    return x;
}

std::vector<float> make_outlier_x(int rows, int ni, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
    std::vector<float> x(size_t(rows) * size_t(ni));
    for (size_t i = 0; i < x.size(); ++i) x[i] = tiny(rng);
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(ni);
        x[base + size_t((r * 37) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
        x[base + size_t((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
    }
    return x;
}

std::vector<float> f16_roundtrip_clamped(const std::vector<float>& src) {
    std::vector<float> tmp(src.size());
    for (size_t i = 0; i < src.size(); ++i) tmp[i] = std::clamp(src[i], -65504.0f, 65504.0f);
    std::vector<uint16_t> h(src.size());
    ggml_fp32_to_fp16_row(tmp.data(), reinterpret_cast<ggml_fp16_t*>(h.data()), int64_t(src.size()));
    std::vector<float> out(src.size());
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(h.data()), out.data(), int64_t(src.size()));
    return out;
}

std::vector<int> sample_cols(int no) {
    std::vector<int> c;
    auto push = [&](int v) {
        if (v >= 0 && v < no && std::find(c.begin(), c.end(), v) == c.end()) c.push_back(v);
    };
    if (no <= 128) {
        for (int i = 0; i < no; ++i) c.push_back(i);
        return c;
    }
    for (int i = 0; i < std::min(no, 36); ++i) push(i);
    const int mid = (no / 2) & ~15;
    for (int i = mid; i < std::min(no, mid + 32); ++i) push(i);
    for (int i = std::max(0, no - 36); i < no; ++i) push(i);
    std::sort(c.begin(), c.end());
    return c;
}

std::vector<float> ref_gemm_sampled(const uint8_t* w_raw, int ni, const std::vector<int>& cols,
                                    const float* x_f16_rt, int rows) {
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<float> wf(cols.size() * size_t(ni));
    for (size_t ci = 0; ci < cols.size(); ++ci) {
        traits->to_float(w_raw + size_t(cols[ci]) * row_b, wf.data() + ci * size_t(ni), ni);
    }
    std::vector<uint16_t> wh(wf.size());
    ggml_fp32_to_fp16_row(wf.data(), reinterpret_cast<ggml_fp16_t*>(wh.data()), int64_t(wf.size()));
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(wh.data()), wf.data(), int64_t(wf.size()));

    std::vector<float> y(size_t(rows) * cols.size(), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x_f16_rt + size_t(r) * size_t(ni);
        for (size_t ci = 0; ci < cols.size(); ++ci) {
            const float* wr = wf.data() + ci * size_t(ni);
            double acc = 0.0;
            for (int k = 0; k < ni; ++k) acc += double(xr[k]) * double(wr[k]);
            y[size_t(r) * cols.size() + ci] = float(acc);
        }
    }
    return y;
}

struct ParityStat {
    double cos_sim = 1.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t nan_inf = 0;
    bool ok = true;
};

ParityStat check_sampled(const std::vector<float>& got, int rows, int no,
                         const std::vector<int>& cols, const std::vector<float>& ref,
                         double min_cos = 0.999999, double max_abs_lim = 1e-3,
                         double max_rel_l2 = 1e-4) {
    ParityStat st;
    for (float v : got) {
        if (!std::isfinite(v)) ++st.nan_inf;
    }
    double drg = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (size_t ci = 0; ci < cols.size(); ++ci) {
            const float gv = got[size_t(r) * size_t(no) + size_t(cols[ci])];
            const float rv = ref[size_t(r) * cols.size() + ci];
            if (!std::isfinite(gv) || !std::isfinite(rv)) continue;
            const double d = double(gv) - double(rv);
            const double ad = std::fabs(d);
            st.max_abs = std::max(st.max_abs, ad);
            st.max_rel = std::max(st.max_rel, ad / std::max(std::fabs(double(rv)), 1e-3));
            drg += double(rv) * double(gv);
            nr += double(rv) * double(rv);
            ng += double(gv) * double(gv);
            diff2 += d * d;
        }
    }
    const double den = std::sqrt(nr) * std::sqrt(ng);
    st.cos_sim = (den > 0.0) ? (drg / den) : (st.max_abs == 0.0 ? 1.0 : 0.0);
    st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    st.ok = (st.nan_inf == 0 && std::isfinite(st.cos_sim) && st.cos_sim >= min_cos &&
             std::isfinite(st.rel_l2) && (max_rel_l2 <= 0.0 || st.rel_l2 <= max_rel_l2) &&
             (max_abs_lim <= 0.0 || st.max_abs <= max_abs_lim));
    return st;
}

ParityStat check_full_vs(const std::vector<float>& got, const std::vector<float>& ref,
                         double min_cos = 0.999999, double max_abs_lim = 1e-3,
                         double max_rel_l2 = 0.0) {
    ParityStat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        return st;
    }
    double drg = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float gv = got[i], rv = ref[i];
        if (!std::isfinite(gv)) ++st.nan_inf;
        if (!std::isfinite(gv) || !std::isfinite(rv)) continue;
        const double diff = double(gv) - double(rv);
        const double d = std::fabs(diff);
        st.max_abs = std::max(st.max_abs, d);
        st.max_rel = std::max(st.max_rel, d / std::max(std::fabs(double(rv)), 1e-3));
        drg += double(rv) * double(gv);
        nr += double(rv) * double(rv);
        ng += double(gv) * double(gv);
        diff2 += diff * diff;
    }
    const double den = std::sqrt(nr) * std::sqrt(ng);
    st.cos_sim = (den > 0.0) ? (drg / den) : (st.max_abs == 0.0 ? 1.0 : 0.0);
    st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    st.ok = (st.nan_inf == 0 && std::isfinite(st.cos_sim) && st.cos_sim >= min_cos &&
             std::isfinite(st.rel_l2) && (max_rel_l2 <= 0.0 || st.rel_l2 <= max_rel_l2) &&
             (max_abs_lim <= 0.0 || st.max_abs <= max_abs_lim));
    return st;
}

int test_default_off_and_gates(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL gates: %s\n", msg);
            ++bad;
        }
    };

    const int env_b64 = md::parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64");
    const bool expect_on =
        (env_b64 >= 0) ? (env_b64 != 0) : md::metal_tier_defaults_now().dense_a10_b64;
    expect(md::dense_a10_b64_flag_on() == expect_on,
           "default flag must match explicit env or metal_tier_defaults_now().dense_a10_b64");
    if (env_b64 < 0) {
        struct ScopedTopoOverride {
            ~ScopedTopoOverride() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
            }
        } topo_guard;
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

        // autotune=0 on active host must roll back to OFF with 0 pipelines and 0 bytes.
        md::set_metal_autotune_override_for_test(0);
        expect(!md::dense_a10_b64_flag_on(), "autotune=0 must roll flag back to OFF");
        expect(!p::metal_dense_a10_b64_enabled(), "autotune=0 must disable enabled()");
        p::warm_dense_a10_b64_pipelines();
        expect(!md::dense_a10_b64_pipelines_probed(), "autotune=0 warm must compile 0 pipelines");
        expect(!md::dense_a10_pro_pipelines_probed(), "autotune=0 warm must compile 0 Pro pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "autotune=0 warm must allocate 0 bytes");
        expect(md::dense_a10_pro_sh_xh_allocated_bytes() == 0, "autotune=0 warm must allocate 0 Pro sh_xh bytes");

        // Synthetic tier matrix: verified apple10-ultra-96g+ and apple10-64g+ under autotune=1 ON
        // (flag_on only, keeping pipelines/scratch cold); autotune=0 and all unmeasured tiers strictly
        // OFF with 0 pipelines and 0 bytes.
        for (const auto& t : {ultra_256g, pro_64g}) {
            md::set_hw_topo_override_for_test(&t);
            md::set_metal_autotune_override_for_test(1);
            expect(md::dense_a10_b64_flag_on(), "verified apple10-ultra-96g+/apple10-64g+ autotune=1 must enable flag");
            md::set_metal_autotune_override_for_test(0);
            expect(!md::dense_a10_b64_flag_on(), "verified tier autotune=0 must roll flag back to OFF");
            expect(!p::metal_dense_a10_b64_enabled(), "verified tier autotune=0 must disable enabled()");
            p::warm_dense_a10_b64_pipelines();
            expect(!md::dense_a10_b64_pipelines_probed(), "verified tier autotune=0 warm must compile 0 pipelines");
            expect(!md::dense_a10_pro_pipelines_probed(), "verified tier autotune=0 warm must compile 0 Pro pipelines");
            expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "verified tier autotune=0 warm must allocate 0 bytes");
            expect(md::dense_a10_pro_sh_xh_allocated_bytes() == 0, "verified tier autotune=0 warm must allocate 0 Pro bytes");
        }

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::dense_a10_b64_flag_on(), "unmeasured/non-verified tier must keep dense_a10_b64 flag OFF");
            expect(!p::metal_dense_a10_b64_enabled(), "unmeasured/non-verified tier must keep dense_a10_b64 disabled");
            p::warm_dense_a10_b64_pipelines();
            expect(!md::dense_a10_b64_pipelines_probed(), "unmeasured tier warm must compile 0 pipelines");
            expect(!md::dense_a10_pro_pipelines_probed(), "unmeasured tier warm must compile 0 Pro pipelines");
            expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "unmeasured tier warm must allocate 0 bytes");
            expect(md::dense_a10_pro_sh_xh_allocated_bytes() == 0, "unmeasured tier warm must allocate 0 Pro bytes");
        }
    }
    if (!expect_on) {
        expect(!p::metal_dense_a10_b64_enabled(), "enabled() must be false when default OFF");
        p::warm_dense_a10_b64_pipelines();
        expect(!md::dense_a10_b64_pipelines_probed(), "default OFF warm must compile 0 pipelines");
        expect(!md::dense_a10_pro_pipelines_probed(), "default OFF warm must compile 0 Pro pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "default OFF warm must allocate 0 bytes");
        expect(md::dense_a10_pro_sh_xh_allocated_bytes() == 0, "default OFF warm must allocate 0 Pro bytes");
    }

    // Engine decode row-range guard: strictly [17, 127] so R in [65, 127] avoids the dense dead
    // zone while R >= 128 stays on wider-batch dense_i8_r256_opt INT8/MPP.
    static_assert(!p::metal_dense_a10_b64_decode_rows_ok(16));
    static_assert(p::metal_dense_a10_b64_decode_rows_ok(17));
    static_assert(p::metal_dense_a10_b64_decode_rows_ok(64));
    static_assert(p::metal_dense_a10_b64_decode_rows_ok(65));
    static_assert(p::metal_dense_a10_b64_decode_rows_ok(96));
    static_assert(p::metal_dense_a10_b64_decode_rows_ok(127));
    static_assert(!p::metal_dense_a10_b64_decode_rows_ok(128));
    static_assert(!p::metal_dense_a10_b64_decode_rows_ok(256));
    expect(!p::metal_dense_a10_b64_decode_rows_ok(-1), "decode_rows_ok(-1) must be false");
    expect(!p::metal_dense_a10_b64_decode_rows_ok(0), "decode_rows_ok(0) must be false");
    expect(!p::metal_dense_a10_b64_decode_rows_ok(16), "decode_rows_ok(16) must be false");
    expect(p::metal_dense_a10_b64_decode_rows_ok(17), "decode_rows_ok(17) must be true");
    expect(p::metal_dense_a10_b64_decode_rows_ok(32), "decode_rows_ok(32) must be true");
    expect(p::metal_dense_a10_b64_decode_rows_ok(64), "decode_rows_ok(64) must be true");
    expect(p::metal_dense_a10_b64_decode_rows_ok(65), "decode_rows_ok(65) must be true");
    expect(p::metal_dense_a10_b64_decode_rows_ok(96), "decode_rows_ok(96) must be true");
    expect(p::metal_dense_a10_b64_decode_rows_ok(127), "decode_rows_ok(127) must be true");
    expect(!p::metal_dense_a10_b64_decode_rows_ok(128), "decode_rows_ok(128) must be false");
    expect(!p::metal_dense_a10_b64_decode_rows_ok(256), "decode_rows_ok(256) must be false");
    expect(!p::metal_dense_a10_b64_decode_rows_ok(257), "decode_rows_ok(257) must be false");

    // Explicit override(0) always OFF with 0 allocations / 0 probes.
    {
        ScopedB64Override ov0(0);
        expect(!md::dense_a10_b64_flag_on(), "override(0) must turn flag OFF");
        expect(!p::metal_dense_a10_b64_enabled(), "override(0) must disable enabled()");
        p::warm_dense_a10_b64_pipelines();
        expect(!md::dense_a10_b64_pipelines_probed(), "override(0) must compile 0 pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "override(0) must allocate 0 bytes");
    }

    // optimize=false must keep b64 OFF even with override=1.
    {
        ScopedB64Override ov1(1);
        g::metal::set_optimize(false);
        expect(!p::metal_dense_a10_b64_enabled(), "optimize=false must disable dense_a10_b64");
        p::warm_dense_a10_b64_pipelines();
        expect(!md::dense_a10_b64_pipelines_probed(), "optimize=false must compile 0 pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "optimize=false must allocate 0 bytes");
        g::metal::set_optimize(true);
    }

    // STRATA_METAL_FORCE_M3=1 must keep b64 OFF even with override=1.
    {
        ScopedB64Override ov1(1);
        ScopedForceM3Override m3(1);
        expect(!p::metal_dense_a10_b64_enabled(), "force_m3=1 must disable dense_a10_b64");
        p::warm_dense_a10_b64_pipelines();
        expect(!md::dense_a10_b64_pipelines_probed(), "force_m3=1 must compile 0 pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "force_m3=1 must allocate 0 bytes");
    }

    // Non-Metal4Mpp backend must stay OFF even with override=1.
    {
        ScopedB64Override ov1(1);
        md::set_mm_backend_for_test(0);  // None
        expect(!p::metal_dense_a10_b64_enabled(), "MmBackend::None must disable dense_a10_b64");
        md::set_mm_backend_for_test(1);  // Metal3Simdgroup
        expect(!p::metal_dense_a10_b64_enabled(), "MmBackend::Metal3Simdgroup must disable dense_a10_b64");
        md::set_mm_backend_for_test(-1);
        expect(!md::dense_a10_b64_pipelines_probed(), "non-Metal4Mpp must compile 0 pipelines");
        expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "non-Metal4Mpp must allocate 0 bytes");
    }

    // Non-Apple10 must stay OFF even with override=1 (real non-Apple10 OR simulated via hw_topo override).
    {
        ScopedB64Override ov1(1);
        if (!is_a10) {
            expect(!p::metal_dense_a10_b64_enabled(), "non-Apple10 must stay OFF even with override=1");
            p::warm_dense_a10_b64_pipelines();
            expect(!md::dense_a10_b64_pipelines_probed(), "non-Apple10 must compile 0 pipelines");
            expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "non-Apple10 must allocate 0 bytes");
            Buffer dummy_x(64ULL * 512ULL * sizeof(float));
            expect(p::metal_dense_a10_b64_to_half(dummy_x.as(), 512, 24, s) == nullptr,
                   "non-Apple10 to_half must return nullptr");
            expect(md::dense_a10_b64_scratch_allocated_bytes() == 0,
                   "non-Apple10 to_half must allocate 0 bytes");
        } else {
            md::MetalHwTopo fake = md::hw_topo();
            fake.is_apple10 = false;
            md::set_hw_topo_override_for_test(&fake);
            expect(!p::metal_dense_a10_b64_enabled(), "simulated non-Apple10 must stay OFF with override=1");
            expect(!md::dense_a10_b64_pipelines_probed(), "simulated non-Apple10 must compile 0 pipelines");
            expect(md::dense_a10_b64_scratch_allocated_bytes() == 0, "simulated non-Apple10 must allocate 0 bytes");
            md::set_hw_topo_override_for_test(nullptr);
        }
    }

    // Kernel selector boundaries (all 7 dispatch buckets, including threads & tile_m).
    struct PickCase {
        int rows;
        uint64_t sum_no;
        const char* want_name;
        uint32_t want_threads;
        uint32_t want_tile_m;
    };
    constexpr PickCase kPickCases[] = {
        {17,  512,   "poly_a10_b64_2x32_k8",          256u, 64u},
        {32,  12352, "poly_a10_b64_2x32_k8",          256u, 64u},
        {33,  2048,  "poly_a10_b64_1x64_k8",          256u, 64u},
        {64,  2048,  "poly_a10_b64_1x64_k8",          256u, 64u},
        {33,  2049,  "poly_a10_b64_1x64_k64_sg1",     32u,  64u},
        {64,  12352, "poly_a10_b64_1x64_k64_sg1",     32u,  64u},
        {65,  512,   "poly_a10_b64_1x32_k64_sg4",     128u, 32u},
        {68,  1024,  "poly_a10_b64_1x32_k64_sg4",     128u, 32u},
        {80,  2048,  "poly_a10_b64_1x32_k64_sg4",     128u, 32u},
        {96,  2048,  "poly_a10_b64_1x32_k64_sg4",     128u, 32u},
        {65,  2049,  "poly_a10_b64_64_or_32_k64_sg1", 32u,  64u},
        {68,  4096,  "poly_a10_b64_64_or_32_k64_sg1", 32u,  64u},
        {80,  6144,  "poly_a10_b64_64_or_32_k64_sg1", 32u,  64u},
        {96,  8192,  "poly_a10_b64_64_or_32_k64_sg1", 32u,  64u},
        {97,  2048,  "poly_a10_b64_1x64_k64_sg4",     128u, 64u},
        {128, 2048,  "poly_a10_b64_1x64_k64_sg4",     128u, 64u},
        {97,  2049,  "poly_a10_b64_1x64_k64_sg1",     32u,  64u},
        {128, 9216,  "poly_a10_b64_1x64_k64_sg1",     32u,  64u},
        {129, 2048,  "poly_a10_b64_1x64_k2",          64u,  64u},
        {251, 512,   "poly_a10_b64_1x64_k2",          64u,  64u},
        {256, 2048,  "poly_a10_b64_1x64_k2",          64u,  64u},
        {256, 12352, "poly_a10_b64_1x64_k64_sg1",     32u,  64u},
    };
    for (const auto& pc : kPickCases) {
        uint32_t th = 0u;
        uint32_t tm = 0u;
        const char* got = md::dense_a10_b64_pick_kernel(pc.rows, pc.sum_no, &th, &tm);
        if (!got || std::strcmp(got, pc.want_name) != 0 ||
            th != pc.want_threads || tm != pc.want_tile_m) {
            std::printf("FAIL pick_kernel(rows=%d, sum_no=%llu): got %s (th=%u tm=%u), want %s (th=%u tm=%u)\n",
                        pc.rows, static_cast<unsigned long long>(pc.sum_no),
                        got ? got : "null", th, tm, pc.want_name, pc.want_threads, pc.want_tile_m);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS default-OFF / non-Apple10 / force_m3 / non-Metal4Mpp / optimize=false / 7-bucket selector (0 B, 0 pipelines)\n");
    }
    return bad;
}

int test_hostile_guards(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL guards: %s\n", msg);
            ++bad;
        }
    };

    ScopedB64Override ov1(1);

    constexpr int ni = 512;
    constexpr int no = 64;
    const size_t w_bytes = size_t(no) * q::row_bytes(8, ni);
    Buffer d_w_k8(w_bytes);
    Buffer d_w_raw(w_bytes);
    Buffer d_x(size_t(256) * 4352ULL * sizeof(float));
    Buffer d_xh(size_t(256) * 512ULL * sizeof(uint16_t) + 16ULL);
    Buffer d_y(size_t(256) * size_t(no) * sizeof(float) + 16ULL);

    ScopedK8Reg reg_k8(d_w_k8.ptr, w_bytes, ni, no);

    // Valid shapes (true on Apple10, false on non-Apple10).
    expect(p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 256, 1, 17) == is_a10, "valid rows=17 ni=256 no=1");
    expect(p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 64, 17) == is_a10, "valid rows=17");
    expect(p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 4096, 2048, 256) == is_a10, "exact 2 MiB rows=256 ni=4096");
    expect(p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 8192, 64, 128) == is_a10, "exact 2 MiB rows=128 ni=8192");

    // Invalid rows
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 64, -1), "rows=-1 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 64, 0), "rows=0 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 64, 16), "rows=16 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 64, 257), "rows=257 rejected");

    // Invalid ni
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, -256, 64, 32), "ni=-256 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 0, 64, 32), "ni=0 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 128, 64, 32), "ni=128 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 384, 64, 32), "ni=384 (non-256) rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 640, 64, 32), "ni=640 (non-256) rejected");

    // Scratch capacity overflow: rows * ni > 1,048,576 (2.0 MiB)
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 4352, 64, 256), "256*4352 > 1048576 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 8192, 64, 129), "129*8192 > 1048576 rejected");

    // Invalid no
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, 0, 32), "no=0 rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_k8.ptr, 512, -16, 32), "no=-16 rejected");

    // Invalid type
    expect(!p::metal_dense_a10_b64_fits(12, d_w_k8.ptr, 512, 64, 32), "type=12 (Q4_K) rejected");
    expect(!p::metal_dense_a10_b64_fits(14, d_w_k8.ptr, 512, 64, 32), "type=14 (Q6_K) rejected");
    expect(!p::metal_dense_a10_b64_fits(30, d_w_k8.ptr, 512, 64, 32), "type=30 (BF16) rejected");

    // Invalid weights: null, raw unregistered, misaligned (+2B)
    expect(!p::metal_dense_a10_b64_fits(8, nullptr, 512, 64, 32), "w==nullptr rejected");
    expect(!p::metal_dense_a10_b64_fits(8, d_w_raw.ptr, 512, 64, 32), "unregistered raw w rejected");
    const void* w_unaligned = static_cast<const uint8_t*>(d_w_k8.ptr) + 2;
    expect(!p::metal_dense_a10_b64_fits(8, w_unaligned, 512, 64, 32), "unaligned w (+2B) rejected");

    // Multi-matrix guards
    const void* ws9[9] = {d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr,
                          d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr};
    const int nos9[9] = {64, 64, 64, 64, 64, 64, 64, 64, 64};
    expect(!p::metal_dense_a10_b64_many_fits(8, ws9, 512, nos9, 0, 32), "count=0 rejected");
    expect(!p::metal_dense_a10_b64_many_fits(8, ws9, 512, nos9, 9, 32), "count=9 rejected");
    expect(!p::metal_dense_a10_b64_many_fits(8, nullptr, 512, nos9, 2, 32), "ws==nullptr rejected");
    expect(!p::metal_dense_a10_b64_many_fits(8, ws9, 512, nullptr, 2, 32), "n_outs==nullptr rejected");
    const void* ws_mix[2] = {d_w_k8.ptr, d_w_raw.ptr};
    const int nos_mix[2] = {64, 64};
    expect(!p::metal_dense_a10_b64_many_fits(8, ws_mix, 512, nos_mix, 2, 32), "mixed K8/raw rejected");
    const int nos_zero[2] = {64, 0};
    expect(!p::metal_dense_a10_b64_many_fits(8, ws9, 512, nos_zero, 2, 32), "n_outs[1]=0 rejected");

    // mul_f16 / mul_many_f16 pointer guards
    float* ys_ok[2] = {d_y.as(), d_y.as()};
    float* ys_null_el[2] = {d_y.as(), nullptr};
    float* ys_mis[2] = {reinterpret_cast<float*>(static_cast<uint8_t*>(d_y.ptr) + 2), d_y.as()};
    const void* xh_odd = static_cast<const uint8_t*>(d_xh.ptr) + 1;
    expect(!p::metal_dense_a10_b64_mul_many_f16(8, ws9, nullptr, ys_ok, nos9, 2, 512, 32, s),
           "mul_many x_h==nullptr rejected");
    expect(!p::metal_dense_a10_b64_mul_many_f16(8, ws9, xh_odd, ys_ok, nos9, 2, 512, 32, s),
           "mul_many odd x_h rejected");
    expect(!p::metal_dense_a10_b64_mul_many_f16(8, ws9, d_xh.ptr, nullptr, nos9, 2, 512, 32, s),
           "mul_many ys==nullptr rejected");
    expect(!p::metal_dense_a10_b64_mul_many_f16(8, ws9, d_xh.ptr, ys_null_el, nos9, 2, 512, 32, s),
           "mul_many ys[1]==nullptr rejected");
    expect(!p::metal_dense_a10_b64_mul_many_f16(8, ws9, d_xh.ptr, ys_mis, nos9, 2, 512, 32, s),
           "mul_many misaligned ys[0] rejected");
    expect(!p::metal_dense_a10_b64_mul_f16(8, d_w_k8.ptr, nullptr, d_y.as(), 512, 64, 32, s),
           "mul_f16 x_h==nullptr rejected");
    expect(!p::metal_dense_a10_b64_mul_f16(8, d_w_k8.ptr, d_xh.ptr, nullptr, 512, 64, 32, s),
           "mul_f16 y==nullptr rejected");

    // to_half guards
    const auto* x_odd = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_x.ptr) + 1);
    expect(p::metal_dense_a10_b64_to_half(nullptr, 512, 32, s) == nullptr, "to_half x==nullptr rejected");
    expect(p::metal_dense_a10_b64_to_half(x_odd, 512, 32, s) == nullptr, "to_half misaligned x rejected");
    expect(p::metal_dense_a10_b64_to_half(d_x.as(), 0, 32, s) == nullptr, "to_half ni=0 rejected");
    expect(p::metal_dense_a10_b64_to_half(d_x.as(), 514, 32, s) == nullptr, "to_half ni%4!=0 rejected");
    expect(p::metal_dense_a10_b64_to_half(d_x.as(), 512, 0, s) == nullptr, "to_half rows=0 rejected");
    expect(p::metal_dense_a10_b64_to_half(d_x.as(), 512, 257, s) == nullptr, "to_half rows=257 rejected");
    expect(p::metal_dense_a10_b64_to_half(d_x.as(), 4352, 256, s) == nullptr, "to_half >2MiB rejected");

    if (bad == 0) {
        std::printf("PASS hostile/invalid guards (is_apple10=%d)\n", int(is_a10));
    }
    return bad;
}

int test_compile_all_pipelines() {
    struct Spec {
        const char* name;
        bool fast_math;
        uint32_t min_threads;
    };
    constexpr Spec kSpecs[] = {
        {"poly_a10_b64_f32_to_half",      false, 256u},
        {"poly_a10_b64_2x32_k8",          true,  256u},
        {"poly_a10_b64_1x64_k64_sg1",     true,  32u},
        {"poly_a10_b64_64_or_32_k64_sg1", true,  32u},
        {"poly_a10_b64_1x64_k8",          true,  256u},
        {"poly_a10_b64_1x32_k64_sg4",     true,  128u},
        {"poly_a10_b64_1x64_k64_sg4",     true,  128u},
        {"poly_a10_b64_1x64_k2",          true,  64u},
    };
    const auto& src = md::dense_a10_b64_source();
    int bad = 0;
    for (const auto& sp : kSpecs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10_b64", src.c_str(), sp.name, err, sp.fast_math);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", sp.name, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            if (mt < sp.min_threads) {
                std::printf("FAIL max_threads %s: got %u < required %u\n", sp.name, mt, sp.min_threads);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: 8/8 poly_dense_a10_b64 pipelines compiled (max_threads OK)\n");
    }

    constexpr Spec kProSpecs[] = {
        {"poly_a10_b64_1x32_k32_sg4",      true, 128u},
        {"poly_a10_b64_1x32_k32_sg2",      true,  64u},
        {"poly_a10_b64_1x64_k64_sg2",      true,  64u},
        {"poly_a10_sh_gu_f16_1x16_tn16_k8", true, 256u},
        {"poly_a10_sh_gu_f16_1x32_tn16_k8", true, 256u},
        {"poly_a10_sh_gu_f16_1x64_tn16_k8", true, 256u},
    };
    const auto& pro_src = md::dense_a10_pro_source();
    int pro_bad = 0;
    for (const auto& sp : kProSpecs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10_pro", pro_src.c_str(), sp.name, err, sp.fast_math);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", sp.name, err.c_str());
            ++pro_bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            if (mt < sp.min_threads) {
                std::printf("FAIL max_threads %s: got %u < required %u\n", sp.name, mt, sp.min_threads);
                ++pro_bad;
            }
        }
    }
    if (pro_bad == 0) {
        std::printf("PASS compile-check: 6/6 poly_dense_a10_pro pipelines compiled (max_threads OK)\n");
    }
    return bad + pro_bad;
}

int test_apple10_capture_before_warm(g::Stream s) {
    if (md::dense_a10_b64_scratch_allocated_bytes() != 0) {
        return 0;
    }
    int bad = 0;
    ScopedB64Override ov1(1);
    Buffer d_x(size_t(32) * 512ULL * sizeof(float));
    ck(g::begin_capture(s));
    void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), 512, 24, s);
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    g::graph_destroy(gr);
    if (xh != nullptr || md::dense_a10_b64_scratch_allocated_bytes() != 0) {
        std::printf("FAIL pre-warm capture: expected nullptr + 0 alloc, got ptr=%p bytes=%zu\n",
                    xh, md::dense_a10_b64_scratch_allocated_bytes());
        ++bad;
    } else {
        std::printf("PASS pre-warm capture guard: returns nullptr cleanly with 0 bytes allocated\n");
    }
    return bad;
}

int test_apple10_f32_to_half_parity(g::Stream s) {
    int bad = 0;
    ScopedB64Override ov1(1);
    struct Case {
        int ni;
        int rows;
        int float_offset;
    };
    const Case cases[] = {
        {256,  1,   0},
        {512,  17,  1},
        {2048, 96,  1},
        {4096, 256, 0},  // exact 2.0 MiB capacity
    };
    for (const auto& c : cases) {
        const size_t n = size_t(c.rows) * size_t(c.ni);
        std::vector<float> host(n + size_t(c.float_offset), 0.0f);
        for (size_t i = 0; i < n; ++i) {
            float v = 12.5f * std::sin(float(i) * 0.17f + 0.31f);
            if (i == 0) v = 100000.0f;
            else if (i == 1) v = -100000.0f;
            else if (i == 2) v = std::numeric_limits<float>::infinity();
            else if (i == 3) v = -std::numeric_limits<float>::infinity();
            else if (i == 4) v = 65504.0f;
            else if (i == 5) v = -65504.0f;
            else if (i == 6) v = 0.0f;
            else if (i == 7) v = -0.0f;
            host[i + size_t(c.float_offset)] = v;
        }
        Buffer d_x(host);
        void* xh = p::metal_dense_a10_b64_to_half(d_x.as() + c.float_offset, c.ni, c.rows, s);
        if (!xh) {
            std::printf("FAIL to_half(ni=%d, rows=%d, off=%d): returned nullptr\n",
                        c.ni, c.rows, c.float_offset);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        std::vector<uint16_t> got_bits(n);
        ck(g::memcpy_sync(got_bits.data(), xh, n * sizeof(uint16_t), g::kDeviceToHost));
        int mis = 0;
        for (size_t i = 0; i < n; ++i) {
            const float clamped = std::clamp(host[i + size_t(c.float_offset)], -65504.0f, 65504.0f);
            const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
            const float got = ggml_fp16_to_fp32(got_bits[i]);
            const float d = std::fabs(got - ref);
            if (!std::isfinite(got) || d > 1e-3f * (1.0f + std::fabs(ref))) ++mis;
        }
        if (mis > 0) {
            std::printf("FAIL to_half(ni=%d, rows=%d, off=%d): %d mismatches\n",
                        c.ni, c.rows, c.float_offset, mis);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 poly_a10_b64_f32_to_half parity (clamp +/-65504, +/-Inf, 4B offset, up to 2.0 MiB)\n");
    }
    return bad;
}

int test_apple10_qwen4_and_fallback_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB64Override ov_b64(1);
    ScopedB32Override ov_b32(1);
    p::warm_dense_a10_b32_pipelines();

    const std::vector<int> all_rows = {17, 32, 33, 64, 65, 68, 80, 96, 97, 128, 129, 251, 256};

    struct ShapeGroup {
        const char* name;
        int ni;
        std::vector<int> n_outs;
    };
    const ShapeGroup groups[] = {
        {"qkv_ba",    2048, {12288, 64}},
        {"qkv_qsa",   2048, {8192, 512, 512}},
        {"qsa_5way",  2048, {4096, 512, 512, 128, 128}},                  // count=5 (QSA 5-way fusion)
        {"wide_4096", 2048, {4096}},                                      // Wide count=1 (64_or_32_k64_sg1 for R=65..96)
        {"wide_6144", 2048, {4096, 2048}},                                // Wide count=2 (64_or_32_k64_sg1 for R=65..96)
        {"wide_8192", 2048, {8192}},                                      // Wide count=1 (64_or_32_k64_sg1 for R=65..96)
        {"wo",        4096, {2048}},                                      // Narrow count=1 sum_no=2048 (1x32_k64_sg4 for R=65..96)
        {"nar_512",   2048, {512}},                                       // Narrow count=1 sum_no=512
        {"nar_1024",  2048, {1024}},                                      // Narrow count=1 sum_no=1024
        {"sh_gu",     2048, {512, 512}},                                  // Narrow count=2 sum_no=1024
        {"nar_2048p", 2048, {1024, 1024}},                                // Narrow count=2 sum_no=2048
        {"sh_d",      512,  {2048}},
        {"fb_ni256",  256,  {512, 64}},
        {"fb_ni768",  768,  {1536, 513}},                                 // sum_no = 2049 (> 2048 -> sg1/64_or_32 at R>=33)
        {"fb_ni768s", 768,  {513, 257}},                                  // sum_no = 770  (<= 2048 -> k8/1x32_sg4/sg4/k2)
        {"m8_small",  512,  {32, 47, 63, 65, 97, 129, 257, 513}},         // count=8 max ABI, sum_no=1203 (<= 2048)
        {"m8_large",  512,  {256, 257, 271, 273, 287, 289, 303, 305}},    // count=8 max ABI, sum_no=2241 (> 2048)
    };

    double worst_cos = 1.0, worst_rel_l2 = 0.0, worst_abs = 0.0, worst_b32_abs = 0.0;
    for (const auto& grp : groups) {
        const int cnt = int(grp.n_outs.size());
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy_b64(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy_b32(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        std::vector<std::vector<int>> cols(static_cast<size_t>(cnt));
        const void* ws[8]{};
        float* ys_b64[8]{};
        float* ys_b32[8]{};

        for (int j = 0; j < cnt; ++j) {
            w_raws[size_t(j)] = make_q8_weights(grp.ni, grp.n_outs[size_t(j)], rng);
            dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
            dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, grp.ni, grp.n_outs[size_t(j)], s);
            dy_b64[size_t(j)] = std::make_unique<Buffer>(size_t(256) * size_t(grp.n_outs[size_t(j)]) * sizeof(float));
            dy_b32[size_t(j)] = std::make_unique<Buffer>(size_t(64) * size_t(grp.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = dw[size_t(j)]->ptr;
            ys_b64[j] = dy_b64[size_t(j)]->as();
            ys_b32[j] = dy_b32[size_t(j)]->as();
            cols[size_t(j)] = sample_cols(grp.n_outs[size_t(j)]);
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                         grp.ni, grp.n_outs[size_t(j)]));
        }

        auto x_all = make_unit_rms_x(256, grp.ni, 1001u + uint32_t(grp.ni));
        auto x_f16 = f16_roundtrip_clamped(x_all);
        Buffer d_x(x_all);

        for (int rows : all_rows) {
            void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), grp.ni, rows, s);
            if (!xh) {
                std::printf("FAIL %s(R=%d): to_half failed\n", grp.name, rows);
                ++bad;
                continue;
            }
            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(dy_b64[size_t(j)]->ptr, 0xFF,
                                   size_t(rows) * size_t(grp.n_outs[size_t(j)]) * sizeof(float), s));
            }
            const bool ok = (cnt == 1)
                ? p::metal_dense_a10_b64_mul_f16(8, ws[0], xh, ys_b64[0], grp.ni, grp.n_outs[0], rows, s)
                : p::metal_dense_a10_b64_mul_many_f16(8, ws, xh, ys_b64, grp.n_outs.data(), cnt, grp.ni, rows, s);
            if (!ok) {
                std::printf("FAIL %s(R=%d): b64 dispatch returned false\n", grp.name, rows);
                ++bad;
                continue;
            }
            const bool cmp_b32 = (rows <= 64 && grp.ni >= 512 &&
                                  p::metal_dense_a10_b32_many_fits(8, ws, grp.ni, grp.n_outs.data(), cnt, rows));
            if (cmp_b32) {
                void* xh32 = p::metal_dense_a10_b32_to_half(d_x.as(), grp.ni, rows, s);
                for (int j = 0; j < cnt; ++j) {
                    ck(g::memset_async(dy_b32[size_t(j)]->ptr, 0xFF,
                                       size_t(rows) * size_t(grp.n_outs[size_t(j)]) * sizeof(float), s));
                }
                if (!xh32 || !p::metal_dense_a10_b32_mul_many_f16(8, ws, xh32, ys_b32, grp.n_outs.data(), cnt,
                                                                  grp.ni, rows, s)) {
                    std::printf("FAIL %s(R=%d): b32 reference failed\n", grp.name, rows);
                    ++bad;
                }
            }
            ck(g::stream_synchronize(s));

            for (int j = 0; j < cnt; ++j) {
                const size_t el = size_t(rows) * size_t(grp.n_outs[size_t(j)]);
                auto got = dy_b64[size_t(j)]->read(el);
                auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), grp.ni, cols[size_t(j)], x_f16.data(), rows);
                auto st = check_sampled(got, rows, grp.n_outs[size_t(j)], cols[size_t(j)], ref, 0.999999, 1e-3, 1e-4);
                worst_cos = std::min(worst_cos, st.cos_sim);
                worst_rel_l2 = std::max(worst_rel_l2, st.rel_l2);
                worst_abs = std::max(worst_abs, st.max_abs);
                if (!st.ok) {
                    std::printf("FAIL %s[%d](R=%d): vs CPU ref cos=%.7f rel_l2=%.2e max_abs=%g nan_inf=%zu\n",
                                grp.name, j, rows, st.cos_sim, st.rel_l2, st.max_abs, st.nan_inf);
                    ++bad;
                }
                if (cmp_b32) {
                    auto got32 = dy_b32[size_t(j)]->read(el);
                    auto sb = check_full_vs(got, got32, 0.999999, 1e-3);
                    worst_b32_abs = std::max(worst_b32_abs, sb.max_abs);
                    if (!sb.ok) {
                        std::printf("FAIL %s[%d](R=%d): vs b32 cos=%.7f max_abs=%g nan_inf=%zu\n",
                                    grp.name, j, rows, sb.cos_sim, sb.max_abs, sb.nan_inf);
                        ++bad;
                    }
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 all Qwen4 + R=65..96 Wide/Narrow + ni={256,768} fallback across R={17..256}: "
                    "worst_cos=%.7f worst_rel_l2=%.2e worst_abs=%g worst_vs_b32=%g\n",
                    worst_cos, worst_rel_l2, worst_abs, worst_b32_abs);
    }
    return bad;
}

int test_apple10_tail_oob_canary_all_kernels(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB64Override ov1(1);

    constexpr size_t kLeadCanary = 64;
    constexpr size_t kTrailCanary = 1024;
    constexpr uint32_t kNanCanaryBits = 0x7FC01234u;  // quiet NaN sentinel

    struct TailCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        int rows;
        const char* want_kernel;
    };
    const TailCase cases[] = {
        {"tail_2x32_k8_no50_r17",         512, {50},       17,  "poly_a10_b64_2x32_k8"},
        {"tail_2x32_k8_no50_r31",         512, {50},       31,  "poly_a10_b64_2x32_k8"},
        {"tail_2x32_k8_no50_r32",         512, {50},       32,  "poly_a10_b64_2x32_k8"},
        {"tail_1x64_k8_no50_r33",         512, {50},       33,  "poly_a10_b64_1x64_k8"},
        {"tail_1x64_k8_no50_r63",         512, {50},       63,  "poly_a10_b64_1x64_k8"},
        {"tail_1x64_k8_no50_r64",         512, {50},       64,  "poly_a10_b64_1x64_k8"},
        {"tail_1x32_sg4_no50_r65",        512, {50},       65,  "poly_a10_b64_1x32_k64_sg4"},
        {"tail_1x32_sg4_no50_r68",        512, {50},       68,  "poly_a10_b64_1x32_k64_sg4"},
        {"tail_1x32_sg4_no50_r80",        512, {50},       80,  "poly_a10_b64_1x32_k64_sg4"},
        {"tail_1x32_sg4_no50_r96",        512, {50},       96,  "poly_a10_b64_1x32_k64_sg4"},
        {"tail_1x32_sg4_no1_r96",         256, {1},        96,  "poly_a10_b64_1x32_k64_sg4"},
        {"tail_64_32_sg1_no50_r65",       512, {2048, 50}, 65,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no2065_r65",     512, {2065},     65,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no50_r68",       512, {2048, 50}, 68,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no50_r80",       512, {2048, 50}, 80,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no50_r96",       512, {2048, 50}, 96,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no2065_r96",     512, {2065},     96,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_64_32_sg1_no7_r96",        512, {2048, 7},  96,  "poly_a10_b64_64_or_32_k64_sg1"},
        {"tail_1x64_sg4_no50_r97",        512, {50},       97,  "poly_a10_b64_1x64_k64_sg4"},
        {"tail_1x64_sg4_no1_r112",        256, {1},        112, "poly_a10_b64_1x64_k64_sg4"},
        {"tail_1x64_sg1_no2065_r97",      512, {2065},     97,  "poly_a10_b64_1x64_k64_sg1"},
        {"tail_1x64_sg1_no7_r112",        512, {2048, 7},  112, "poly_a10_b64_1x64_k64_sg1"},
        {"tail_1x64_k2_no50_r129",        512, {50},       129, "poly_a10_b64_1x64_k2"},
        {"tail_1x64_k2_no50_r150",        512, {50},       150, "poly_a10_b64_1x64_k2"},
    };

    for (const auto& tc : cases) {
        uint64_t sum_no = 0;
        for (int no : tc.n_outs) sum_no += uint64_t(no);
        const char* picked = md::dense_a10_b64_pick_kernel(tc.rows, sum_no);
        if (std::strcmp(picked, tc.want_kernel) != 0) {
            std::printf("FAIL %s: expected kernel %s, got %s\n", tc.name, tc.want_kernel, picked);
            ++bad;
            continue;
        }

        const int cnt = int(tc.n_outs.size());
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        const void* ws[8]{};
        float* ys[8]{};

        for (int j = 0; j < cnt; ++j) {
            w_raws[size_t(j)] = make_q8_weights(tc.ni, tc.n_outs[size_t(j)], rng);
            dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
            dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, tc.ni, tc.n_outs[size_t(j)], s);

            const size_t active_el = size_t(tc.rows) * size_t(tc.n_outs[size_t(j)]);
            const size_t total_el = kLeadCanary + active_el + kTrailCanary;
            std::vector<uint32_t> init_bits(total_el, kNanCanaryBits);
            for (size_t i = 0; i < active_el; ++i) init_bits[kLeadCanary + i] = 0x7FC0DEADu;
            dy[size_t(j)] = std::make_unique<Buffer>(total_el * sizeof(uint32_t));
            dy[size_t(j)]->put(init_bits.data(), total_el * sizeof(uint32_t));

            ws[j] = dw[size_t(j)]->ptr;
            ys[j] = dy[size_t(j)]->as() + kLeadCanary;
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                         tc.ni, tc.n_outs[size_t(j)]));
        }

        auto x = make_unit_rms_x(tc.rows, tc.ni, 2027u + uint32_t(tc.rows));
        auto x_f16 = f16_roundtrip_clamped(x);
        Buffer d_x(x);
        void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), tc.ni, tc.rows, s);
        if (!xh || !p::metal_dense_a10_b64_mul_many_f16(8, ws, xh, ys, tc.n_outs.data(), cnt, tc.ni, tc.rows, s)) {
            std::printf("FAIL %s: dispatch failed\n", tc.name);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));

        for (int j = 0; j < cnt; ++j) {
            const size_t active_el = size_t(tc.rows) * size_t(tc.n_outs[size_t(j)]);
            const size_t total_el = kLeadCanary + active_el + kTrailCanary;
            auto got_bits = dy[size_t(j)]->read<uint32_t>(total_el);
            size_t corrupt = 0;
            for (size_t i = 0; i < kLeadCanary; ++i) {
                if (got_bits[i] != kNanCanaryBits) ++corrupt;
            }
            for (size_t i = kLeadCanary + active_el; i < total_el; ++i) {
                if (got_bits[i] != kNanCanaryBits) ++corrupt;
            }
            if (corrupt > 0) {
                std::printf("FAIL %s[%d]: %zu OOB canary words corrupted!\n", tc.name, j, corrupt);
                ++bad;
                continue;
            }
            std::vector<float> got(active_el);
            std::memcpy(got.data(), got_bits.data() + kLeadCanary, active_el * sizeof(float));
            auto cols = sample_cols(tc.n_outs[size_t(j)]);
            auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), tc.ni, cols, x_f16.data(), tc.rows);
            auto st = check_sampled(got, tc.rows, tc.n_outs[size_t(j)], cols, ref, 0.999999, 1e-3);
            if (!st.ok) {
                std::printf("FAIL %s[%d]: parity cos=%.7f max_abs=%g nan_inf=%zu\n",
                            tc.name, j, st.cos_sim, st.max_abs, st.nan_inf);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 non-multiple cur_no={1,7,50,2065} x rows={17..150} NaN canary guard "
                    "(all 7 GEMM kernels incl. 64_or_32_sg1 & 1x32_sg4, 0 OOB writes)\n");
    }
    return bad;
}

int test_apple10_parallel_scope_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB64Override ov1(1);

    constexpr int ni = 2048;
    const int nos[5] = {2560, 513, 1027, 1025, 1029};  // [0] >2048 (sg1), [1,2] <=2048, [3,4] >2048 (sg1)
    std::vector<std::vector<uint8_t>> w_raws(5);
    std::vector<std::unique_ptr<Buffer>> dw(5);
    std::vector<std::unique_ptr<Buffer>> dy_ser(5);
    std::vector<std::unique_ptr<Buffer>> dy_par(5);
    std::vector<std::unique_ptr<ScopedK8Reg>> regs;
    for (int j = 0; j < 5; ++j) {
        w_raws[size_t(j)] = make_q8_weights(ni, nos[j], rng);
        dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
        dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
        p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, ni, nos[j], s);
        dy_ser[size_t(j)] = std::make_unique<Buffer>(size_t(256) * size_t(nos[j]) * sizeof(float));
        dy_par[size_t(j)] = std::make_unique<Buffer>(size_t(256) * size_t(nos[j]) * sizeof(float));
    }
    ck(g::stream_synchronize(s));
    for (int j = 0; j < 5; ++j) {
        regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(), ni, nos[j]));
    }

    auto x_all = make_unit_rms_x(256, ni, 5555u);
    auto x_f16 = f16_roundtrip_clamped(x_all);
    Buffer d_x(x_all);

    const void* ws12[2] = {dw[1]->ptr, dw[2]->ptr};
    const int nos12[2] = {nos[1], nos[2]};
    const void* ws34[2] = {dw[3]->ptr, dw[4]->ptr};
    const int nos34[2] = {nos[3], nos[4]};

    for (int rows : {28, 48, 96, 150}) {
        void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), ni, rows, s);
        if (!xh) {
            std::printf("FAIL parallel_scope(rows=%d): to_half failed\n", rows);
            ++bad;
            continue;
        }
        for (int j = 0; j < 5; ++j) {
            ck(g::memset_async(dy_ser[size_t(j)]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), s));
            ck(g::memset_async(dy_par[size_t(j)]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), s));
        }
        float* ys12_ser[2] = {dy_ser[1]->as(), dy_ser[2]->as()};
        float* ys34_ser[2] = {dy_ser[3]->as(), dy_ser[4]->as()};
        const bool ok_ser =
            p::metal_dense_a10_b64_mul_f16(8, dw[0]->ptr, xh, dy_ser[0]->as(), ni, nos[0], rows, s) &&
            p::metal_dense_a10_b64_mul_many_f16(8, ws12, xh, ys12_ser, nos12, 2, ni, rows, s) &&
            p::metal_dense_a10_b64_mul_many_f16(8, ws34, xh, ys34_ser, nos34, 2, ni, rows, s);

        float* ys12_par[2] = {dy_par[1]->as(), dy_par[2]->as()};
        float* ys34_par[2] = {dy_par[3]->as(), dy_par[4]->as()};
        bool ok_par = false;
        {
            g::metal::ParallelScope par(s, true);
            ok_par = p::metal_dense_a10_b64_mul_f16(8, dw[0]->ptr, xh, dy_par[0]->as(), ni, nos[0], rows, s) &&
                     p::metal_dense_a10_b64_mul_many_f16(8, ws12, xh, ys12_par, nos12, 2, ni, rows, s) &&
                     p::metal_dense_a10_b64_mul_many_f16(8, ws34, xh, ys34_par, nos34, 2, ni, rows, s);
        }
        if (!ok_ser || !ok_par) {
            std::printf("FAIL parallel_scope(rows=%d): dispatch failed (ser=%d par=%d)\n",
                        rows, int(ok_ser), int(ok_par));
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < 5; ++j) {
            const size_t el = size_t(rows) * size_t(nos[j]);
            auto got_ser = dy_ser[size_t(j)]->read(el);
            auto got_par = dy_par[size_t(j)]->read(el);
            if (std::memcmp(got_ser.data(), got_par.data(), el * sizeof(float)) != 0) {
                std::printf("FAIL parallel_scope[%d](rows=%d): not bitwise identical to serial\n", j, rows);
                ++bad;
            }
            auto cols = sample_cols(nos[j]);
            auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), ni, cols, x_f16.data(), rows);
            auto st = check_sampled(got_par, rows, nos[j], cols, ref, 0.999999, 1e-3);
            if (!st.ok) {
                std::printf("FAIL parallel_scope[%d](rows=%d): vs CPU ref cos=%.7f max_abs=%g\n",
                            j, rows, st.cos_sim, st.max_abs);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 ParallelScope shared-x_h concurrency parity "
                    "(3 concurrent dispatches across rows={28,48,96,150}, bitwise exact)\n");
    }
    return bad;
}

int test_apple10_outlier_stress(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB64Override ov1(1);

    constexpr int ni = 2048;
    struct OutlierCase {
        const char* name;
        int rows;
        int no;
    };
    const OutlierCase cases[] = {
        {"out_2x32_k8",       32,  512},
        {"out_1x64_k8",       64,  512},
        {"out_1x32_sg4_r68",  68,  512},
        {"out_1x32_sg4_r96",  96,  1024},
        {"out_64_32_sg1_r68", 68,  4096},
        {"out_64_32_sg1_r96", 96,  6144},
        {"out_1x64_sg4",      112, 512},
        {"out_1x64_k2",       160, 512},
        {"out_1x64_sg1",      128, 2560},
    };

    for (const auto& oc : cases) {
        auto w_raw = make_q8_weights(ni, oc.no, rng);
        Buffer d_w(w_raw.size());
        d_w.put(w_raw.data(), w_raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, oc.no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, w_raw.size(), ni, oc.no);

        auto x = make_outlier_x(oc.rows, ni, 7777u + uint32_t(oc.rows));
        auto x_f16 = f16_roundtrip_clamped(x);
        Buffer d_x(x);
        Buffer d_y(size_t(oc.rows) * size_t(oc.no) * sizeof(float));

        void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), ni, oc.rows, s);
        if (!xh || !p::metal_dense_a10_b64_mul_f16(8, d_w.ptr, xh, d_y.as(), ni, oc.no, oc.rows, s)) {
            std::printf("FAIL %s: dispatch failed\n", oc.name);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto got = d_y.read(size_t(oc.rows) * size_t(oc.no));
        auto cols = sample_cols(oc.no);
        auto ref = ref_gemm_sampled(w_raw.data(), ni, cols, x_f16.data(), oc.rows);
        // On |x|=1000 rows, intermediate terms reach ~1000 (1 FP32 ULP = 6.1e-5) and can cancel near 0,
        // so check 0 NaN/Inf + cos >= 0.999999 + max_abs <= 5e-3 (measured <= 2.44e-4 = 4 ULPs of 1000).
        auto st = check_sampled(got, oc.rows, oc.no, cols, ref, 0.999999, 5e-3);
        if (!st.ok) {
            std::printf("FAIL %s: cos=%.7f max_abs=%g max_rel=%.2e nan_inf=%zu\n",
                        oc.name, st.cos_sim, st.max_abs, st.max_rel, st.nan_inf);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 |x|=1000.0f outlier stress (mixed 1e-3 / +/-1000 rows across all 7 GEMM kernels, 0 NaN/Inf)\n");
    }
    return bad;
}

int test_apple10_icb_mutated_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB64Override ov1(1);

    struct IcbCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        int rows;
    };
    const IcbCase cases[] = {
        {"icb_2x32_k8_r28",      2048, {512, 512},  28},
        {"icb_1x64_k8_r48",      512,  {513, 1027}, 48},
        {"icb_1x32_sg4_r68",     512,  {513, 513},  68},
        {"icb_1x32_sg4_r96",     512,  {513, 513},  96},
        {"icb_64_32_sg1_r68",    512,  {2048, 50},  68},
        {"icb_64_32_sg1_r96",    512,  {2048, 50},  96},
        {"icb_1x64_sg4_r112",    512,  {513, 513},  112},
        {"icb_1x64_sg1_r112",    512,  {2048, 50},  112},
        {"icb_1x64_k2_r150",     512,  {513, 513},  150},
    };

    for (const auto& ic : cases) {
        const int cnt = int(ic.n_outs.size());
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            w_raws[size_t(j)] = make_q8_weights(ic.ni, ic.n_outs[size_t(j)], rng);
            dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
            dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, ic.ni, ic.n_outs[size_t(j)], s);
            dy[size_t(j)] = std::make_unique<Buffer>(size_t(ic.rows) * size_t(ic.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = dw[size_t(j)]->ptr;
            ys[j] = dy[size_t(j)]->as();
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                         ic.ni, ic.n_outs[size_t(j)]));
        }

        const size_t x_el = size_t(ic.rows) * size_t(ic.ni);
        Buffer d_x(x_el * sizeof(float));

        auto encode_seq = [&]() -> bool {
            void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), ic.ni, ic.rows, s);
            if (!xh) return false;
            return p::metal_dense_a10_b64_mul_many_f16(8, ws, xh, ys, ic.n_outs.data(), cnt, ic.ni, ic.rows, s);
        };

        ck(g::begin_capture(s));
        const bool cap_ok = encode_seq();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL %s: capture returned false\n", ic.name);
            ++bad;
            continue;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        for (int rep = 0; rep < 3; ++rep) {
            std::vector<float> x_mut(x_el);
            for (size_t i = 0; i < x_el; ++i) {
                x_mut[i] = 0.8f * std::sin(float(i) * (0.29f + 0.13f * float(rep)) + float(rep) * 1.1f);
            }
            auto x_f16 = f16_roundtrip_clamped(x_mut);
            d_x.put(x_mut.data(), x_el * sizeof(float));

            // 1) Graph replay
            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(dy[size_t(j)]->ptr, 0xFF,
                                   size_t(ic.rows) * size_t(ic.n_outs[size_t(j)]) * sizeof(float), s));
            }
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            std::vector<std::vector<float>> got_graph(static_cast<size_t>(cnt));
            for (int j = 0; j < cnt; ++j) {
                got_graph[size_t(j)] = dy[size_t(j)]->read(size_t(ic.rows) * size_t(ic.n_outs[size_t(j)]));
            }

            // 2) Eager run on identical mutated input
            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(dy[size_t(j)]->ptr, 0xFF,
                                   size_t(ic.rows) * size_t(ic.n_outs[size_t(j)]) * sizeof(float), s));
            }
            if (!encode_seq()) {
                std::printf("FAIL %s rep=%d: eager failed\n", ic.name, rep);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            for (int j = 0; j < cnt; ++j) {
                auto got_eager = dy[size_t(j)]->read(size_t(ic.rows) * size_t(ic.n_outs[size_t(j)]));
                if (std::memcmp(got_graph[size_t(j)].data(), got_eager.data(),
                                got_eager.size() * sizeof(float)) != 0) {
                    std::printf("FAIL %s[%d] rep=%d: ICB replay not bitwise identical to eager\n",
                                ic.name, j, rep);
                    ++bad;
                }
                auto cols = sample_cols(ic.n_outs[size_t(j)]);
                auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), ic.ni, cols, x_f16.data(), ic.rows);
                auto st = check_sampled(got_graph[size_t(j)], ic.rows, ic.n_outs[size_t(j)], cols, ref, 0.999999, 1e-3);
                if (!st.ok) {
                    std::printf("FAIL %s[%d] rep=%d: vs CPU ref cos=%.7f max_abs=%g\n",
                                ic.name, j, rep, st.cos_sim, st.max_abs);
                    ++bad;
                }
            }
        }

        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS Apple10 Metal ICB capture + 3x mutated replay (all 7 GEMM kernels, bitwise exact)\n");
    }
    return bad;
}

double cpu_swiglu_clamp_f64(double g, double u, double clim) noexcept {
    if (std::isfinite(clim) && clim > 0.0) {
        g = std::min(g, clim);
        u = std::clamp(u, -clim, clim);
    }
    const double sig = (g > -80.0) ? (g / (1.0 + std::exp(-g))) : 0.0;
    return std::clamp(sig * u, -65504.0, 65504.0);
}

std::vector<float> ref_sh_gu_swiglu_full(const uint8_t* wg_raw, const uint8_t* wu_raw,
                                         int ni, int n_ff, const float* x_f16_rt,
                                         int rows, float clamp_limit) {
    std::vector<int> all_cols(static_cast<size_t>(n_ff));
    for (int i = 0; i < n_ff; ++i) all_cols[static_cast<size_t>(i)] = i;
    auto g_ref = ref_gemm_sampled(wg_raw, ni, all_cols, x_f16_rt, rows);
    auto u_ref = ref_gemm_sampled(wu_raw, ni, all_cols, x_f16_rt, rows);
    const size_t n = size_t(rows) * size_t(n_ff);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = float(cpu_swiglu_clamp_f64(double(g_ref[i]), double(u_ref[i]), double(clamp_limit)));
    }
    return f16_roundtrip_clamped(out);
}

std::vector<float> decode_f16_vec(const std::vector<uint16_t>& bits) {
    std::vector<float> out(bits.size());
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(bits.data()), out.data(), int64_t(bits.size()));
    return out;
}

int test_apple10_pro_6_kernels_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL pro_6_kernels: %s\n", msg);
            ++bad;
        }
    };

    md::MetalHwTopo pro_topo = md::hw_topo();
    pro_topo.is_apple10 = true;
    pro_topo.is_apple11 = false;
    pro_topo.gpu_gen = 17;
    pro_topo.gpu_cores = 20;
    pro_topo.host_ram_bytes = uint64_t(64) << 30;

    md::MetalHwTopo ultra_topo = pro_topo;
    ultra_topo.gpu_cores = 64;
    ultra_topo.host_ram_bytes = uint64_t(256) << 30;

    struct ScopedProTopo {
        explicit ScopedProTopo(const md::MetalHwTopo& t) {
            md::set_hw_topo_override_for_test(&t);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            p::metal_dense_a10_b64_set_override(1);
        }
        ~ScopedProTopo() {
            p::metal_dense_a10_b64_set_override(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } pro_scope(pro_topo);

    p::warm_dense_a10_b64_pipelines();
    expect(md::dense_a10_pro_pipelines_probed(), "Pro warm must probe companion pipelines");
    expect(md::dense_a10_pro_sh_xh_allocated_bytes() == size_t(64ULL * 2048ULL * 2ULL),
           "Pro warm must pre-allocate 256 KiB sh_xh");

    // 1) Pro sh_gu hostile/invalid guards.
    {
        const size_t wb = size_t(64) * q::row_bytes(8, 512);
        Buffer dw_k8(wb), dw_raw(wb);
        Buffer d_xh(size_t(64) * 512ULL * sizeof(uint16_t) + 16ULL);
        Buffer d_oh(size_t(64) * 64ULL * sizeof(uint16_t) + 16ULL);
        ScopedK8Reg reg(dw_k8.ptr, wb, 512, 64);

        expect(p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 2), "valid R=2 fits");
        expect(p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 64), "valid R=64 fits");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 0), "R=0 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 1), "R=1 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 65), "R=65 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 128, 64, 8), "ni=128 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 384, 64, 8), "ni=384 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 0, 8), "n_ff=0 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 2049, 64), "64*2049 > 131072 rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(12, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 8), "non-Q8 gate rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 14, dw_k8.ptr, 512, 64, 8), "non-Q8 up rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_raw.ptr, 8, dw_k8.ptr, 512, 64, 8), "unregistered gate rejected");
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_raw.ptr, 512, 64, 8), "unregistered up rejected");
        const void* mis_w = static_cast<const uint8_t*>(dw_k8.ptr) + 4;
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, mis_w, 8, dw_k8.ptr, 512, 64, 8), "misaligned gate rejected");
        expect(p::metal_dense_a10_pro_sh_gu_swiglu_f16(dw_k8.ptr, dw_k8.ptr, nullptr, 512, 64, 8, 0.0f, s) == nullptr,
               "null x_h rejected");
        const void* odd_xh = static_cast<const uint8_t*>(d_xh.ptr) + 1;
        expect(p::metal_dense_a10_pro_sh_gu_swiglu_f16(dw_k8.ptr, dw_k8.ptr, odd_xh, 512, 64, 8, 0.0f, s) == nullptr,
               "odd x_h rejected");
        void* odd_oh = static_cast<uint8_t*>(d_oh.ptr) + 1;
        expect(p::metal_dense_a10_pro_sh_gu_swiglu_f16(dw_k8.ptr, dw_k8.ptr, d_xh.ptr, 512, 64, 8, 0.0f, s, odd_oh) == nullptr,
               "odd out_h rejected");

        // Tier & rollback guards
        md::set_hw_topo_override_for_test(&ultra_topo);
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 32), "Ultra must reject sh_gu");
        md::set_hw_topo_override_for_test(&pro_topo);
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 32), "autotune=0 must reject sh_gu");
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_dense_a10_pro_sh_gu_fits(8, dw_k8.ptr, 8, dw_k8.ptr, 512, 64, 32), "force_m3=1 must reject sh_gu");
        md::set_metal_force_m3_override_for_test(0);
    }

    // 2) All 3 new Pro Dense b64 kernels + Pro-routed 1x64_k64_sg4 / 1x64_k2:
    //    CPU parity, odd no=48, OOB NaN canaries, |x|=1000 outliers, 3x bitwise determinism,
    //    and Metal ICB capture + 3x mutated replay.
    {
        constexpr size_t kLeadCanary = 64;
        constexpr size_t kTrailCanary = 1024;
        constexpr uint32_t kNanCanaryBits = 0x7FC01234u;

        struct ProDenseCase {
            const char* name;
            int ni;
            std::vector<int> n_outs;
            std::vector<int> rows_list;
            const char* want_kernel;
            bool want_pro_lib;
        };
        const ProDenseCase cases[] = {
            {"pro_wo_1x32_k32_sg4_no48",    4096, {48},       {17, 24, 31, 32}, "poly_a10_b64_1x32_k32_sg4", true},
            {"pro_wo_1x32_k32_sg4_no2048",  4096, {2048},     {24, 32},         "poly_a10_b64_1x32_k32_sg4", true},
            {"pro_shd_1x32_k32_sg2_no48",   512,  {48},       {17, 24, 31, 32}, "poly_a10_b64_1x32_k32_sg2", true},
            {"pro_shd_1x32_k32_sg2_no2048", 512,  {2048},     {24, 32},         "poly_a10_b64_1x32_k32_sg2", true},
            {"pro_shd_1x32_k32_sg2_pair",   512,  {48, 513},  {24, 32},         "poly_a10_b64_1x32_k32_sg2", true},
            {"pro_wide_1x64_k64_sg2_no48",  2048, {2048, 48}, {33, 48, 64},     "poly_a10_b64_1x64_k64_sg2", true},
            {"pro_wide_1x64_k64_sg2_4096",  2048, {4096},     {48, 64},         "poly_a10_b64_1x64_k64_sg2", true},
            {"pro_wo_1x64_k64_sg4_2048",    4096, {2048},     {48, 64},         "poly_a10_b64_1x64_k64_sg4", false},
            {"pro_shd_1x64_k2_2048",        512,  {2048},     {48, 64},         "poly_a10_b64_1x64_k2",      false},
        };

        for (const auto& tc : cases) {
            const int cnt = int(tc.n_outs.size());
            uint64_t sum_no = 0;
            for (int no : tc.n_outs) sum_no += uint64_t(no);
            std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
            std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
            std::vector<std::unique_ptr<ScopedK8Reg>> regs;
            const void* ws[8]{};
            for (int j = 0; j < cnt; ++j) {
                w_raws[size_t(j)] = make_q8_weights(tc.ni, tc.n_outs[size_t(j)], rng);
                dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
                dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
                p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, tc.ni, tc.n_outs[size_t(j)], s);
                ws[j] = dw[size_t(j)]->ptr;
            }
            ck(g::stream_synchronize(s));
            for (int j = 0; j < cnt; ++j) {
                regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                             tc.ni, tc.n_outs[size_t(j)]));
            }

            for (int rows : tc.rows_list) {
                uint32_t th = 0u, tm = 0u;
                bool use_pro = false;
                const char* picked = md::dense_a10_b64_pick_kernel(
                    pro_topo, true, false, cnt, tc.ni, rows, sum_no, &th, &tm, &use_pro);
                if (!picked || std::strcmp(picked, tc.want_kernel) != 0 || use_pro != tc.want_pro_lib) {
                    std::printf("FAIL %s(R=%d): picked %s (pro=%d), want %s (pro=%d)\n",
                                tc.name, rows, picked ? picked : "null", int(use_pro),
                                tc.want_kernel, int(tc.want_pro_lib));
                    ++bad;
                    continue;
                }

                // Normal unit-RMS + OOB canary + 3x bitwise determinism
                std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
                float* ys[8]{};
                for (int j = 0; j < cnt; ++j) {
                    const size_t active_el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                    const size_t total_el = kLeadCanary + active_el + kTrailCanary;
                    dy[size_t(j)] = std::make_unique<Buffer>(total_el * sizeof(uint32_t));
                    ys[j] = dy[size_t(j)]->as() + kLeadCanary;
                }
                auto x = make_unit_rms_x(rows, tc.ni, 9100u + uint32_t(rows) + uint32_t(tc.ni));
                auto x_f16 = f16_roundtrip_clamped(x);
                Buffer d_x(x);

                std::vector<std::vector<float>> run0(static_cast<size_t>(cnt));
                for (int rep = 0; rep < 3; ++rep) {
                    for (int j = 0; j < cnt; ++j) {
                        const size_t active_el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                        const size_t total_el = kLeadCanary + active_el + kTrailCanary;
                        std::vector<uint32_t> init_bits(total_el, kNanCanaryBits);
                        for (size_t i = 0; i < active_el; ++i) init_bits[kLeadCanary + i] = 0x7FC0DEADu;
                        dy[size_t(j)]->put(init_bits.data(), total_el * sizeof(uint32_t));
                    }
                    void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), tc.ni, rows, s);
                    const bool ok = xh != nullptr &&
                        ((cnt == 1)
                             ? p::metal_dense_a10_b64_mul_f16(8, ws[0], xh, ys[0], tc.ni, tc.n_outs[0], rows, s)
                             : p::metal_dense_a10_b64_mul_many_f16(8, ws, xh, ys, tc.n_outs.data(), cnt, tc.ni, rows, s));
                    if (!ok) {
                        std::printf("FAIL %s(R=%d) rep=%d: dispatch failed\n", tc.name, rows, rep);
                        ++bad;
                        break;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < cnt; ++j) {
                        const size_t active_el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                        const size_t total_el = kLeadCanary + active_el + kTrailCanary;
                        auto bits = dy[size_t(j)]->read<uint32_t>(total_el);
                        size_t corrupt = 0;
                        for (size_t i = 0; i < kLeadCanary; ++i) if (bits[i] != kNanCanaryBits) ++corrupt;
                        for (size_t i = kLeadCanary + active_el; i < total_el; ++i) if (bits[i] != kNanCanaryBits) ++corrupt;
                        if (corrupt > 0) {
                            std::printf("FAIL %s[%d](R=%d): %zu OOB canary words corrupted\n", tc.name, j, rows, corrupt);
                            ++bad;
                        }
                        std::vector<float> got(active_el);
                        std::memcpy(got.data(), bits.data() + kLeadCanary, active_el * sizeof(float));
                        if (rep == 0) {
                            auto cols = sample_cols(tc.n_outs[size_t(j)]);
                            auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), tc.ni, cols, x_f16.data(), rows);
                            auto st = check_sampled(got, rows, tc.n_outs[size_t(j)], cols, ref, 0.999999, 1e-3, 1e-4);
                            if (!st.ok) {
                                std::printf("FAIL %s[%d](R=%d): cos=%.7f rel_l2=%.2e max_abs=%g nan_inf=%zu\n",
                                            tc.name, j, rows, st.cos_sim, st.rel_l2, st.max_abs, st.nan_inf);
                                ++bad;
                            }
                            run0[size_t(j)] = std::move(got);
                        } else if (std::memcmp(got.data(), run0[size_t(j)].data(), active_el * sizeof(float)) != 0) {
                            std::printf("FAIL %s[%d](R=%d) rep=%d: non-deterministic output\n", tc.name, j, rows, rep);
                            ++bad;
                        }
                    }
                }

                // |x|=1000 outlier stress + Metal ICB capture & 3x mutated replay on representative rows
                if (tc.want_pro_lib && (rows == 24 || rows == 32 || rows == 64)) {
                    auto xo = make_outlier_x(rows, tc.ni, 9500u + uint32_t(rows));
                    auto xo_f16 = f16_roundtrip_clamped(xo);
                    d_x.put(xo.data(), xo.size() * sizeof(float));
                    void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), tc.ni, rows, s);
                    const bool ok = xh != nullptr &&
                        p::metal_dense_a10_b64_mul_many_f16(8, ws, xh, ys, tc.n_outs.data(), cnt, tc.ni, rows, s);
                    ck(g::stream_synchronize(s));
                    if (!ok) {
                        std::printf("FAIL %s(R=%d) outlier: dispatch failed\n", tc.name, rows);
                        ++bad;
                    } else {
                        for (int j = 0; j < cnt; ++j) {
                            const size_t active_el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                            auto bits = dy[size_t(j)]->read<uint32_t>(kLeadCanary + active_el);
                            std::vector<float> got(active_el);
                            std::memcpy(got.data(), bits.data() + kLeadCanary, active_el * sizeof(float));
                            auto cols = sample_cols(tc.n_outs[size_t(j)]);
                            auto ref = ref_gemm_sampled(w_raws[size_t(j)].data(), tc.ni, cols, xo_f16.data(), rows);
                            auto st = check_sampled(got, rows, tc.n_outs[size_t(j)], cols, ref, 0.999999, 5e-3);
                            if (!st.ok) {
                                std::printf("FAIL %s[%d](R=%d) outlier: cos=%.7f max_abs=%g nan_inf=%zu\n",
                                            tc.name, j, rows, st.cos_sim, st.max_abs, st.nan_inf);
                                ++bad;
                            }
                        }
                    }

                    // Metal ICB capture + 3x mutated replay
                    auto encode_dense = [&]() -> bool {
                        void* xh_cap = p::metal_dense_a10_b64_to_half(d_x.as(), tc.ni, rows, s);
                        return xh_cap != nullptr &&
                               p::metal_dense_a10_b64_mul_many_f16(8, ws, xh_cap, ys, tc.n_outs.data(), cnt, tc.ni, rows, s);
                    };
                    ck(g::begin_capture(s));
                    const bool cap_ok = encode_dense();
                    g::Graph gr{};
                    ck(g::end_capture(s, &gr));
                    if (!cap_ok) {
                        g::graph_destroy(gr);
                        std::printf("FAIL %s(R=%d) ICB: capture failed\n", tc.name, rows);
                        ++bad;
                    } else {
                        g::GraphExec ex{};
                        ck(g::graph_instantiate(&ex, gr));
                        const size_t x_el = size_t(rows) * size_t(tc.ni);
                        for (int rep = 0; rep < 3; ++rep) {
                            std::vector<float> xm(x_el);
                            for (size_t i = 0; i < x_el; ++i) {
                                xm[i] = 0.7f * std::sin(float(i) * (0.19f + 0.11f * float(rep)) + float(rep));
                            }
                            d_x.put(xm.data(), x_el * sizeof(float));
                            for (int j = 0; j < cnt; ++j) {
                                ck(g::memset_async(ys[j], 0xFF, size_t(rows) * size_t(tc.n_outs[size_t(j)]) * sizeof(float), s));
                            }
                            ck(g::graph_launch(ex, s));
                            ck(g::stream_synchronize(s));
                            std::vector<std::vector<float>> g_icb(static_cast<size_t>(cnt));
                            for (int j = 0; j < cnt; ++j) {
                                const size_t el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                                g_icb[size_t(j)].resize(el);
                                ck(g::memcpy_sync(g_icb[size_t(j)].data(), ys[j], el * sizeof(float), g::kDeviceToHost));
                            }
                            for (int j = 0; j < cnt; ++j) {
                                ck(g::memset_async(ys[j], 0xFF, size_t(rows) * size_t(tc.n_outs[size_t(j)]) * sizeof(float), s));
                            }
                            expect(encode_dense(), "Pro dense eager replay failed");
                            ck(g::stream_synchronize(s));
                            for (int j = 0; j < cnt; ++j) {
                                const size_t el = size_t(rows) * size_t(tc.n_outs[size_t(j)]);
                                std::vector<float> g_eag(el);
                                ck(g::memcpy_sync(g_eag.data(), ys[j], el * sizeof(float), g::kDeviceToHost));
                                if (std::memcmp(g_icb[size_t(j)].data(), g_eag.data(), el * sizeof(float)) != 0) {
                                    std::printf("FAIL %s[%d](R=%d) ICB rep=%d: mismatch vs eager\n", tc.name, j, rows, rep);
                                    ++bad;
                                }
                            }
                        }
                        g::graph_exec_destroy(ex);
                        g::graph_destroy(gr);
                    }
                }
            }
        }
    }

    // 3) All 3 Pro Fused sh_gu_swiglu_f16 kernels (1x16, 1x32, 1x64):
    //    R in {2, 8, 16, 17, 24, 31, 32, 48, 64}, odd n_ff={48, 50} + Qwen4 {2048, 512},
    //    clamp_val = 0.0f / 7.0f / NaN / Inf / -1.0f, |x|=1000 outliers, OOB canaries,
    //    3x bitwise determinism, sh_xh non-aliasing + sh_down chain, and ICB capture + 3x replay.
    {
        constexpr size_t kLeadHalf = 64;
        constexpr size_t kTrailHalf = 1024;
        constexpr uint16_t kCanaryF16 = 0xC780u;  // -7.5h sentinel

        struct ShGuShape {
            const char* name;
            int ni;
            int n_ff;
        };
        const ShGuShape shapes[] = {
            {"shgu_qwen4_2048x512", 2048, 512},
            {"shgu_odd_512x48",      512,  48},
            {"shgu_tail_256x50",     256,  50},
        };
        const std::vector<int> sh_rows = {2, 8, 16, 17, 24, 31, 32, 48, 64};

        for (const auto& sh : shapes) {
            auto wg_raw = make_q8_weights(sh.ni, sh.n_ff, rng, 0.12f);
            auto wu_raw = make_q8_weights(sh.ni, sh.n_ff, rng, 0.12f);
            Buffer d_wg(wg_raw.size()), d_wu(wu_raw.size());
            d_wg.put(wg_raw.data(), wg_raw.size());
            d_wu.put(wu_raw.data(), wu_raw.size());
            p::repack_q8_0_to_k8_inplace_gpu(d_wg.ptr, sh.ni, sh.n_ff, s);
            p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, sh.ni, sh.n_ff, s);
            ck(g::stream_synchronize(s));
            ScopedK8Reg reg_g(d_wg.ptr, wg_raw.size(), sh.ni, sh.n_ff);
            ScopedK8Reg reg_u(d_wu.ptr, wu_raw.size(), sh.ni, sh.n_ff);

            for (int rows : sh_rows) {
                const size_t el = size_t(rows) * size_t(sh.n_ff);
                const size_t tot_h = kLeadHalf + el + kTrailHalf;
                Buffer d_out(tot_h * sizeof(uint16_t));
                void* out_p = static_cast<uint16_t*>(d_out.ptr) + kLeadHalf;

                // Test both clamp_val = 0.0f and clamp_val = 7.0f (amplified x so clamp triggers!).
                for (float clim : {0.0f, 7.0f}) {
                    auto x = make_unit_rms_x(rows, sh.ni, 4200u + uint32_t(rows) + (clim > 0.0f ? 77u : 0u));
                    if (clim > 0.0f) {
                        for (float& v : x) v *= 4.0f;
                    }
                    auto x_f16 = f16_roundtrip_clamped(x);
                    Buffer d_x(x);
                    void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), sh.ni, rows, s);
                    expect(xh != nullptr, "sh_gu to_half failed");
                    if (!xh) continue;

                    std::vector<uint16_t> run0_bits;
                    const int n_reps = (clim == 0.0f && (rows == 8 || rows == 24 || rows == 32 || rows == 64)) ? 3 : 1;
                    for (int rep = 0; rep < n_reps; ++rep) {
                        std::vector<uint16_t> init_h(tot_h, kCanaryF16);
                        for (size_t i = 0; i < el; ++i) init_h[kLeadHalf + i] = 0x7FFFu;
                        d_out.put(init_h.data(), tot_h * sizeof(uint16_t));

                        void* got_p = p::metal_dense_a10_pro_sh_gu_swiglu_f16(
                            d_wg.ptr, d_wu.ptr, xh, sh.ni, sh.n_ff, rows, clim, s, out_p);
                        if (got_p != out_p) {
                            std::printf("FAIL %s(R=%d, clamp=%.1f): dispatch returned %p\n", sh.name, rows, clim, got_p);
                            ++bad;
                            break;
                        }
                        ck(g::stream_synchronize(s));
                        auto all_bits = d_out.read<uint16_t>(tot_h);
                        size_t corrupt = 0;
                        for (size_t i = 0; i < kLeadHalf; ++i) if (all_bits[i] != kCanaryF16) ++corrupt;
                        for (size_t i = kLeadHalf + el; i < tot_h; ++i) if (all_bits[i] != kCanaryF16) ++corrupt;
                        if (corrupt > 0) {
                            std::printf("FAIL %s(R=%d, clamp=%.1f): %zu OOB f16 canary words corrupted\n",
                                        sh.name, rows, clim, corrupt);
                            ++bad;
                        }
                        std::vector<uint16_t> got_bits(all_bits.begin() + ptrdiff_t(kLeadHalf),
                                                       all_bits.begin() + ptrdiff_t(kLeadHalf + el));
                        if (rep == 0) {
                            auto got_f32 = decode_f16_vec(got_bits);
                            auto ref_f32 = ref_sh_gu_swiglu_full(wg_raw.data(), wu_raw.data(),
                                                                 sh.ni, sh.n_ff, x_f16.data(), rows, clim);
                            // Gate 0 measured cos=1.000000, rel_l2 <= 1.4e-5 vs FP16-rounded FP64 ref.
                            auto st = check_full_vs(got_f32, ref_f32, 0.999999, 0.0, 2e-4);
                            if (!st.ok) {
                                std::printf("FAIL %s(R=%d, clamp=%.1f): cos=%.7f rel_l2=%.2e max_abs=%g nan_inf=%zu\n",
                                            sh.name, rows, clim, st.cos_sim, st.rel_l2, st.max_abs, st.nan_inf);
                                ++bad;
                            }
                            run0_bits = std::move(got_bits);
                        } else if (got_bits != run0_bits) {
                            std::printf("FAIL %s(R=%d) rep=%d: sh_gu non-deterministic\n", sh.name, rows, rep);
                            ++bad;
                        }
                    }

                    // Verify hostile clamp_val (-1.0f, NaN, +Inf) matches clamp_val == 0.0f bitwise.
                    if (clim == 0.0f && rows == 24 && sh.n_ff == 48 && !run0_bits.empty()) {
                        const float bad_clamps[3] = {
                            -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()
                        };
                        for (float bc : bad_clamps) {
                            void* got_p = p::metal_dense_a10_pro_sh_gu_swiglu_f16(
                                d_wg.ptr, d_wu.ptr, xh, sh.ni, sh.n_ff, rows, bc, s, out_p);
                            ck(g::stream_synchronize(s));
                            auto all_bits = d_out.read<uint16_t>(tot_h);
                            std::vector<uint16_t> got_bits(all_bits.begin() + ptrdiff_t(kLeadHalf),
                                                           all_bits.begin() + ptrdiff_t(kLeadHalf + el));
                            if (got_p != out_p || got_bits != run0_bits) {
                                std::printf("FAIL %s(R=%d) hostile clamp=%g mismatch vs 0.0f\n", sh.name, rows, bc);
                                ++bad;
                            }
                        }
                    }
                }

                // |x|=1000 outlier stress on Qwen4 shape for R in {8, 24, 32, 64}
                if (sh.ni == 2048 && (rows == 8 || rows == 24 || rows == 32 || rows == 64)) {
                    auto xo = make_outlier_x(rows, sh.ni, 6100u + uint32_t(rows));
                    auto xo_f16 = f16_roundtrip_clamped(xo);
                    Buffer d_xo(xo);
                    void* xh = p::metal_dense_a10_b64_to_half(d_xo.as(), sh.ni, rows, s);
                    void* sh_xh = xh ? p::metal_dense_a10_pro_sh_gu_swiglu_f16(
                                           d_wg.ptr, d_wu.ptr, xh, sh.ni, sh.n_ff, rows, 0.0f, s)
                                     : nullptr;
                    expect(sh_xh != nullptr && sh_xh != xh, "internal sh_xh must be non-null and disjoint from xh");
                    if (sh_xh) {
                        ck(g::stream_synchronize(s));
                        std::vector<uint16_t> got_bits(el);
                        ck(g::memcpy_sync(got_bits.data(), sh_xh, el * sizeof(uint16_t), g::kDeviceToHost));
                        auto got_f32 = decode_f16_vec(got_bits);
                        auto ref_f32 = ref_sh_gu_swiglu_full(wg_raw.data(), wu_raw.data(),
                                                             sh.ni, sh.n_ff, xo_f16.data(), rows, 0.0f);
                        auto st = check_full_vs(got_f32, ref_f32, 0.999999, 0.0, 2e-4);
                        if (!st.ok) {
                            std::printf("FAIL %s(R=%d) outlier: cos=%.7f rel_l2=%.2e max_abs=%g nan_inf=%zu\n",
                                        sh.name, rows, st.cos_sim, st.rel_l2, st.max_abs, st.nan_inf);
                            ++bad;
                        }
                    }
                }
            }

            // Metal ICB capture + 3x mutated replay for sh_gu (R={8, 24, 32, 64})
            // + chained sh_gu -> sh_down for R={24, 32, 64} on Qwen4 2048x512 shape.
            if (sh.ni == 2048 && sh.n_ff == 512) {
                auto wd_raw = make_q8_weights(sh.n_ff, sh.ni, rng, 0.08f);
                Buffer d_wd(wd_raw.size());
                d_wd.put(wd_raw.data(), wd_raw.size());
                p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, sh.n_ff, sh.ni, s);
                ck(g::stream_synchronize(s));
                ScopedK8Reg reg_d(d_wd.ptr, wd_raw.size(), sh.n_ff, sh.ni);

                for (int rows : {8, 24, 32, 64}) {
                    const size_t x_el = size_t(rows) * size_t(sh.ni);
                    const size_t sh_el = size_t(rows) * size_t(sh.n_ff);
                    Buffer d_x(x_el * sizeof(float));
                    Buffer d_y(x_el * sizeof(float));
                    void* sh_xh_ptr = nullptr;
                    const bool chain_down = (rows >= 17);

                    auto encode_sh = [&]() -> bool {
                        void* xh = p::metal_dense_a10_b64_to_half(d_x.as(), sh.ni, rows, s);
                        if (!xh) return false;
                        void* sh_xh = p::metal_dense_a10_pro_sh_gu_swiglu_f16(
                            d_wg.ptr, d_wu.ptr, xh, sh.ni, sh.n_ff, rows, 0.0f, s);
                        if (!sh_xh || sh_xh == xh) return false;
                        sh_xh_ptr = sh_xh;
                        if (chain_down) {
                            return p::metal_dense_a10_b64_mul_f16(8, d_wd.ptr, sh_xh, d_y.as(), sh.n_ff, sh.ni, rows, s);
                        }
                        return true;
                    };

                    ck(g::begin_capture(s));
                    const bool cap_ok = encode_sh();
                    g::Graph gr{};
                    ck(g::end_capture(s, &gr));
                    if (!cap_ok || !sh_xh_ptr) {
                        g::graph_destroy(gr);
                        std::printf("FAIL shgu ICB(R=%d): capture failed\n", rows);
                        ++bad;
                        continue;
                    }
                    g::GraphExec ex{};
                    ck(g::graph_instantiate(&ex, gr));

                    for (int rep = 0; rep < 3; ++rep) {
                        std::vector<float> xm(x_el);
                        for (size_t i = 0; i < x_el; ++i) {
                            xm[i] = 0.6f * std::sin(float(i) * (0.23f + 0.09f * float(rep)) + float(rep));
                        }
                        auto xm_f16 = f16_roundtrip_clamped(xm);
                        d_x.put(xm.data(), x_el * sizeof(float));

                        ck(g::memset_async(sh_xh_ptr, 0xFF, sh_el * sizeof(uint16_t), s));
                        if (chain_down) ck(g::memset_async(d_y.ptr, 0xFF, x_el * sizeof(float), s));
                        ck(g::graph_launch(ex, s));
                        ck(g::stream_synchronize(s));
                        std::vector<uint16_t> sh_icb(sh_el);
                        ck(g::memcpy_sync(sh_icb.data(), sh_xh_ptr, sh_el * sizeof(uint16_t), g::kDeviceToHost));
                        std::vector<float> y_icb;
                        if (chain_down) y_icb = d_y.read(x_el);

                        ck(g::memset_async(sh_xh_ptr, 0xFF, sh_el * sizeof(uint16_t), s));
                        if (chain_down) ck(g::memset_async(d_y.ptr, 0xFF, x_el * sizeof(float), s));
                        expect(encode_sh(), "shgu eager replay failed");
                        ck(g::stream_synchronize(s));
                        std::vector<uint16_t> sh_eag(sh_el);
                        ck(g::memcpy_sync(sh_eag.data(), sh_xh_ptr, sh_el * sizeof(uint16_t), g::kDeviceToHost));
                        if (sh_icb != sh_eag) {
                            std::printf("FAIL shgu ICB(R=%d) rep=%d: sh_xh mismatch vs eager\n", rows, rep);
                            ++bad;
                        }
                        if (chain_down) {
                            auto y_eag = d_y.read(x_el);
                            if (std::memcmp(y_icb.data(), y_eag.data(), x_el * sizeof(float)) != 0) {
                                std::printf("FAIL shgu+shdown ICB(R=%d) rep=%d: y mismatch vs eager\n", rows, rep);
                                ++bad;
                            }
                            auto sh_f32 = decode_f16_vec(sh_icb);
                            auto cols = sample_cols(sh.ni);
                            auto y_ref = ref_gemm_sampled(wd_raw.data(), sh.n_ff, cols, sh_f32.data(), rows);
                            auto st = check_sampled(y_icb, rows, sh.ni, cols, y_ref, 0.999999, 1e-3, 1e-4);
                            if (!st.ok) {
                                std::printf("FAIL shgu+shdown ICB(R=%d) rep=%d: cos=%.7f max_abs=%g\n",
                                            rows, rep, st.cos_sim, st.max_abs);
                                ++bad;
                            }
                        } else {
                            auto sh_f32 = decode_f16_vec(sh_icb);
                            auto sh_ref = ref_sh_gu_swiglu_full(wg_raw.data(), wu_raw.data(),
                                                                sh.ni, sh.n_ff, xm_f16.data(), rows, 0.0f);
                            auto st = check_full_vs(sh_f32, sh_ref, 0.999999, 0.0, 2e-4);
                            if (!st.ok) {
                                std::printf("FAIL shgu ICB(R=%d) rep=%d: cos=%.7f rel_l2=%.2e max_abs=%g\n",
                                            rows, rep, st.cos_sim, st.rel_l2, st.max_abs);
                                ++bad;
                            }
                        }
                    }

                    g::graph_exec_destroy(ex);
                    g::graph_destroy(gr);
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 Pro 6-kernel GPU parity (3 dense b64 + 3 fused sh_gu_swiglu_f16: "
                    "R={2,8,16,17,24,31,32,48,64}, odd no/n_ff, clamp 0/7/hostile, |x|=1000, "
                    "OOB canaries, 3x determinism, ICB 3x mutated replay)\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const bool is_a10 = md::hw_topo().is_apple10 && has_m4;
    std::printf("dense_a10_b64_parity: is_apple10=%d, mm_backend=%s, optimize=%d, flag=%d\n",
                int(md::hw_topo().is_apple10), md::mm_backend_name(),
                int(g::metal::optimize()), int(md::dense_a10_b64_flag_on()));

    int bad = 0;
    bad += test_default_off_and_gates(s, is_a10);

    if (!is_a10) {
        bad += test_hostile_guards(s, false);
        if (md::dense_a10_b64_pipelines_probed() || md::dense_a10_pro_pipelines_probed() ||
            md::dense_a10_b64_scratch_allocated_bytes() != 0 ||
            md::dense_a10_pro_sh_xh_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: probed=%d pro_probed=%d alloc_bytes=%zu pro_sh=%zu (expected 0/0/0/0)\n",
                        int(md::dense_a10_b64_pipelines_probed()),
                        int(md::dense_a10_pro_pipelines_probed()),
                        md::dense_a10_b64_scratch_allocated_bytes(),
                        md::dense_a10_pro_sh_xh_allocated_bytes());
            ++bad;
        }
        if (!has_m4) {
            std::printf("SKIP compile-check & Apple10 GPU parity: mm_backend=%s (requires Metal4Mpp)\n",
                        md::mm_backend_name());
        } else {
            bad += test_compile_all_pipelines();
        }
    } else {
        bad += test_apple10_capture_before_warm(s);
        const bool host_pro = md::dense_a10_pro_policy_for(
            md::hw_topo(), md::metal_autotune_enabled(), md::metal_force_m3_enabled());
        {
            ScopedB64Override ov1(1);
            p::warm_dense_a10_b64_pipelines();
            if (!p::metal_dense_a10_b64_enabled()) {
                std::printf("FAIL Apple10: metal_dense_a10_b64_enabled() remained false after warm\n");
                ++bad;
            }
            const size_t want_sh_bytes = host_pro ? size_t(64ULL * 2048ULL * 2ULL) : 0ULL;
            const size_t want_tot_bytes = size_t(1048576ULL * 2ULL) + want_sh_bytes;
            if (md::dense_a10_pro_pipelines_probed() != host_pro) {
                std::printf("FAIL Apple10: pro_pipelines_probed=%d (expected %d for host tier)\n",
                            int(md::dense_a10_pro_pipelines_probed()), int(host_pro));
                ++bad;
            }
            if (md::dense_a10_pro_sh_xh_allocated_bytes() != want_sh_bytes) {
                std::printf("FAIL Apple10: pro sh_xh bytes=%zu (expected %zu)\n",
                            md::dense_a10_pro_sh_xh_allocated_bytes(), want_sh_bytes);
                ++bad;
            }
            if (md::dense_a10_b64_scratch_allocated_bytes() != want_tot_bytes) {
                std::printf("FAIL Apple10: scratch bytes=%zu (expected %zu)\n",
                            md::dense_a10_b64_scratch_allocated_bytes(), want_tot_bytes);
                ++bad;
            }
        }
        bad += test_compile_all_pipelines();
        bad += test_hostile_guards(s, true);
        std::mt19937 rng(0xB640A10u);
        bad += test_apple10_f32_to_half_parity(s);
        bad += test_apple10_qwen4_and_fallback_parity(s, rng);
        bad += test_apple10_tail_oob_canary_all_kernels(s, rng);
        bad += test_apple10_parallel_scope_parity(s, rng);
        bad += test_apple10_outlier_stress(s, rng);
        bad += test_apple10_icb_mutated_replay(s, rng);
        if (!host_pro) {
            if (md::dense_a10_pro_pipelines_probed() || md::dense_a10_pro_sh_xh_allocated_bytes() != 0) {
                std::printf("FAIL non-Pro Apple10 (e.g. Ultra): baseline b64 parity leaked Pro probe=%d sh_xh=%zu\n",
                            int(md::dense_a10_pro_pipelines_probed()),
                            md::dense_a10_pro_sh_xh_allocated_bytes());
                ++bad;
            } else {
                std::printf("PASS non-Pro Apple10 zero-leak check: 0 Pro pipelines probed, 0 B Pro sh_xh after full b64 suite\n");
            }
        }
        bad += test_apple10_pro_6_kernels_parity(s, rng);
    }

    ggml_quantize_free();
    ck(g::stream_destroy(s));
    if (bad > 0) {
        std::printf("FAIL dense_a10_b64_parity (%d failures)\n", bad);
        return 1;
    }
    std::printf("ALL PASS dense_a10_b64_parity\n");
    return 0;
}
