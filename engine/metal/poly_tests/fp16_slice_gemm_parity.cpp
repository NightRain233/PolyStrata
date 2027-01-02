// metal/poly_tests/fp16_slice_gemm_parity.cpp - L1 parity, policy, and guard checks for
// lossless FP16 N-slice + M-chunk prefill GEMM (STRATA_METAL_FP16_SLICE_GEMM) across
// Metal 4 (Apple9/Apple10) and pure Metal 3 (simdgroup).
#include "test_utils.hpp"
#include "mmq.hpp"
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
#include <memory>
#include <random>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

constexpr int kQ8_0Type = 8;
constexpr int kQ2kType = 10;
constexpr int kQ3kType = 11;
constexpr int kQ4kType = 12;
constexpr int kQ5kType = 13;
constexpr int kQ6kType = 14;
constexpr int kIq2XxsType = 16;
constexpr int kIq2XsType = 17;
constexpr int kIq3XxsType = 18;
constexpr int kIq1SType = 19;
constexpr int kIq3SType = 21;
constexpr int kIq2SType = 22;
constexpr int kIq4XsType = 23;
constexpr int kIq1MType = 29;
constexpr int kQ2_0Type = 42;

constexpr int kMuse12Types[] = {
    kIq3SType, kIq3XxsType, kIq2SType, kIq2XxsType, kIq2XsType,
    kQ3kType, kQ2kType, kIq4XsType, kQ4kType, kQ2_0Type,
    kIq1SType, kIq1MType,
};

ggml_type to_ggml_type(int type) {
    return static_cast<ggml_type>(type);
}

struct ResetOverrides {
    bool prev_opt = true;
    ResetOverrides() : prev_opt(g::metal::optimize()) {}
    ~ResetOverrides() {
        md::set_fp16_slice_gemm_for_test(-1);
        md::set_dense_i8_mode(-1);
        md::set_prefill_a10_for_test(-1);
        md::set_mm_backend_for_test(-1);
        p::set_dense_i8_x_epoch(0);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        g::metal::set_optimize(prev_opt);
    }
};

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nonfin = 0;
};

ErrorStats compute_stats(const float* got, const double* ref, size_t n) {
    ErrorStats st{};
    double err2 = 0.0;
    double ref2 = 0.0;
    double got2 = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float gv = got[i];
        if (!std::isfinite(gv)) {
            ++st.nonfin;
            continue;
        }
        const double dv = double(gv);
        const double rv = ref[i];
        const double d = std::fabs(dv - rv);
        st.max_abs = std::max(st.max_abs, d);
        err2 += d * d;
        ref2 += rv * rv;
        got2 += dv * dv;
        dot += dv * rv;
    }
    st.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    if (got2 > 0.0 && ref2 > 0.0) st.cos_sim = dot / (std::sqrt(got2) * std::sqrt(ref2));
    else if (got2 == 0.0 && ref2 == 0.0) st.cos_sim = 1.0;
    else st.cos_sim = 0.0;
    return st;
}

std::vector<float> rand_f32(size_t n, std::mt19937& rng, float lo = -0.35f, float hi = 0.35f) {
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

std::vector<float> f16_to_f32_vec(const std::vector<uint16_t>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
    return dst;
}

// Quantize up to `max_unique` distinct rows (prime count so every 64/128-col tile is distinct)
// and tile cyclically to `no` rows, enabling fast exact FP64 CPU verification on large shapes.
struct QuantMatrix {
    int type = kQ4kType;
    int ni = 0;
    int no = 0;
    int unique_rows = 0;
    size_t row_b = 0;
    std::vector<uint8_t> raw;
    std::vector<float> deq_unique;  // [unique_rows, ni] (rounded to FP16 matching poly_dq)
    std::unique_ptr<Buffer> d_w;

    void init(int qtype, int n_in, int n_out, int max_unique, std::mt19937& rng) {
        type = qtype;
        ni = n_in;
        no = n_out;
        unique_rows = std::min(n_out, max_unique);
        row_b = q::row_bytes(type, ni);
        const ggml_type gtype = to_ggml_type(type);
        ggml_quantize_init(gtype);
        std::vector<uint8_t> uniq_raw(size_t(unique_rows) * row_b);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        std::vector<float> chunk(size_t(std::min(unique_rows, 256)) * size_t(ni));
        std::vector<float> imp(size_t(ni), 1.0f);
        for (int r0 = 0; r0 < unique_rows; r0 += 256) {
            const int rc = std::min(256, unique_rows - r0);
            for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
            ggml_quantize_chunk(gtype, chunk.data(),
                                uniq_raw.data() + size_t(r0) * row_b, 0, rc, ni, imp.data());
        }
        const auto* traits = ggml_get_type_traits(gtype);
        deq_unique.resize(size_t(unique_rows) * size_t(ni));
        for (int r = 0; r < unique_rows; ++r) {
            traits->to_float(uniq_raw.data() + size_t(r) * row_b,
                             deq_unique.data() + size_t(r) * size_t(ni), ni);
        }
        // Match poly_dq_*'s FP16 weight materialization while also checking vs FP32 tolerance.
        for (float& v : deq_unique) {
            v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(v, -65504.0f, 65504.0f)));
        }
        raw.resize(size_t(no) * row_b);
        for (int o = 0; o < no; ++o) {
            std::memcpy(raw.data() + size_t(o) * row_b,
                        uniq_raw.data() + size_t(o % unique_rows) * row_b, row_b);
        }
        d_w = std::make_unique<Buffer>(raw.size());
        d_w->put(raw.data(), raw.size());
    }

    std::vector<double> ref_gemm_f64(const std::vector<float>& x_f16_as_f32, int rows) const {
        std::vector<double> uniq_y(size_t(rows) * size_t(unique_rows), 0.0);
        for (int u = 0; u < unique_rows; ++u) {
            const float* wu = deq_unique.data() + size_t(u) * size_t(ni);
            for (int r = 0; r < rows; ++r) {
                const float* xr = x_f16_as_f32.data() + size_t(r) * size_t(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) acc += double(wu[k]) * double(xr[k]);
                uniq_y[size_t(r) * size_t(unique_rows) + size_t(u)] = acc;
            }
        }
        std::vector<double> out(size_t(rows) * size_t(no), 0.0);
        for (int r = 0; r < rows; ++r) {
            const double* uy = uniq_y.data() + size_t(r) * size_t(unique_rows);
            double* oy = out.data() + size_t(r) * size_t(no);
            for (int o = 0; o < no; ++o) oy[o] = uy[o % unique_rows];
        }
        return out;
    }
};

// Section 1: Synthetic MetalHwTopo policy & rollback checks (Default-OFF on Apple9/Metal3 & non-Muse;
// opt-in STRATA_METAL_FP16_SLICE_GEMM=1 allows both Metal4Mpp and Metal3Simdgroup).
int test_policy_and_rollback() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    ResetOverrides guard;
    g::metal::set_optimize(true);

    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = (gen >= 18);
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const md::MetalHwTopo m5_pro_64g    = make_topo(true,  17, 20,  64);
    const md::MetalHwTopo m5_ultra_256g = make_topo(true,  17, 64, 256);
    const md::MetalHwTopo m5_8c_16g     = make_topo(true,  17,  8,  16);
    const md::MetalHwTopo m5_max_36c    = make_topo(true,  17, 36, 128);
    const md::MetalHwTopo m3_24g        = make_topo(false, 15, 10,  24);
    const md::MetalHwTopo m4_16g        = make_topo(false, 16, 10,  16);
    const md::MetalHwTopo a11_20c_64g   = make_topo(true,  18, 20,  64);

    // Probe host backend availability cleanly before mutating overrides.
    md::set_metal_force_m3_override_for_test(0);
    md::set_mm_backend_for_test(2);
    const bool host_has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_mm_backend_for_test(1);
    const bool host_has_m3 = (md::mm_backend() == md::MmBackend::Metal3Simdgroup);
    md::set_mm_backend_for_test(-1);

    if (md::parse_optional_bool_env("STRATA_METAL_FP16_SLICE_GEMM") < 0) {
        // Strictly Default-OFF for non-Muse on ALL tiers under both autotune=1 and autotune=0.
        md::set_fp16_slice_gemm_for_test(-1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_muse_glimmer_override_for_test(0);
        for (const md::MetalHwTopo* t : {&m5_pro_64g, &m5_ultra_256g, &m5_8c_16g,
                                         &m5_max_36c, &m3_24g, &m4_16g, &a11_20c_64g}) {
            md::set_hw_topo_override_for_test(t);
            md::set_metal_autotune_override_for_test(1);
            expect(!md::metal_fp16_slice_gemm_flag_on(),
                   "0-env non-Muse with autotune=1 must keep fp16_slice_gemm OFF on all tiers");
            expect(!md::metal_fp16_slice_gemm_enabled(),
                   "0-env non-Muse with autotune=1 must keep fp16_slice_gemm_enabled OFF on all tiers");
            md::set_metal_autotune_override_for_test(0);
            expect(!md::metal_fp16_slice_gemm_flag_on(),
                   "0-env non-Muse with autotune=0 must keep fp16_slice_gemm OFF on all tiers");
            expect(!md::metal_fp16_slice_gemm_enabled(),
                   "0-env non-Muse with autotune=0 must keep fp16_slice_gemm_enabled OFF on all tiers");
        }

        // Strictly Default-OFF under FORCE_M3=1 on Apple9 (m3_24g, m4_16g) when env is unset.
        md::set_metal_force_m3_override_for_test(1);
        md::set_metal_autotune_override_for_test(1);
        for (int muse : {0, 1}) {
            md::set_metal_muse_glimmer_override_for_test(muse);
            for (const md::MetalHwTopo* t : {&m3_24g, &m4_16g}) {
                md::set_hw_topo_override_for_test(t);
                expect(!md::metal_fp16_slice_gemm_flag_on(),
                       "0-env FORCE_M3=1 on Apple9 must keep fp16_slice_gemm OFF");
                expect(!md::metal_fp16_slice_gemm_enabled(),
                       "0-env FORCE_M3=1 on Apple9 must keep fp16_slice_gemm_enabled OFF");
            }
        }
        md::set_metal_force_m3_override_for_test(0);

        // Strictly ON for MuseGlimmer on verified apple10-64g+ and apple10-ultra-96g+ when autotune=1 && !force_m3.
        for (const md::MetalHwTopo* t : {&m5_pro_64g, &m5_ultra_256g}) {
            md::set_hw_topo_override_for_test(t);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(1);
            expect(md::metal_fp16_slice_gemm_flag_on(),
                   "MuseGlimmer on verified Apple10 tier must enable fp16_slice_gemm");

            // Default Muse tier path must remain Metal4Mpp-only (byte-identical to baseline under M3 backend).
            md::set_mm_backend_for_test(1);
            expect(!md::metal_fp16_slice_gemm_enabled(),
                   "default Muse tier path must keep Metal3Simdgroup OFF without explicit opt-in");
            md::set_mm_backend_for_test(-1);

            // Rollback via STRATA_METAL_AUTOTUNE=0.
            md::set_metal_autotune_override_for_test(0);
            expect(!md::metal_fp16_slice_gemm_flag_on(), "Muse autotune=0 must disable fp16_slice_gemm");
            expect(!md::metal_fp16_slice_gemm_enabled(), "Muse autotune=0 must disable fp16_slice_gemm_enabled");
            md::set_metal_autotune_override_for_test(1);

            // Rollback via STRATA_METAL_FORCE_M3=1.
            md::set_metal_force_m3_override_for_test(1);
            expect(!md::metal_fp16_slice_gemm_flag_on(), "Muse force_m3=1 must disable fp16_slice_gemm");
            expect(!md::metal_fp16_slice_gemm_enabled(), "Muse force_m3=1 must disable fp16_slice_gemm_enabled");
            md::set_metal_force_m3_override_for_test(0);
        }

        // All unmeasured / non-verified tiers (including apple9-m3-24g) stay OFF even for MuseGlimmer.
        md::set_metal_muse_glimmer_override_for_test(1);
        md::set_metal_autotune_override_for_test(1);
        for (const md::MetalHwTopo* t : {&m5_8c_16g, &m5_max_36c, &m3_24g, &m4_16g, &a11_20c_64g}) {
            md::set_hw_topo_override_for_test(t);
            expect(!md::metal_fp16_slice_gemm_flag_on(),
                   "Muse on unmeasured/non-verified tier must keep fp16_slice_gemm OFF");
            expect(!md::metal_fp16_slice_gemm_enabled(),
                   "Muse on unmeasured/non-verified tier must keep fp16_slice_gemm_enabled OFF");
        }
        md::set_metal_muse_glimmer_override_for_test(-1);
    }

    // Explicit override=0 forces OFF across all topologies (including MuseGlimmer on verified Apple10).
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_muse_glimmer_override_for_test(1);
    md::set_fp16_slice_gemm_for_test(0);
    for (const md::MetalHwTopo* t : {&m5_pro_64g, &m5_ultra_256g, &m5_8c_16g,
                                     &m5_max_36c, &m3_24g, &m4_16g, &a11_20c_64g}) {
        md::set_hw_topo_override_for_test(t);
        expect(!md::metal_fp16_slice_gemm_flag_on(), "override=0 must force flag OFF");
        expect(!md::metal_fp16_slice_gemm_enabled(), "override=0 must force enabled OFF");
    }
    md::set_metal_muse_glimmer_override_for_test(-1);

    // Explicit override=1 (opt-in): allows BOTH Metal4Mpp and Metal3Simdgroup across Apple9 & Apple10,
    // including when force_m3=1, while still failing closed on Scalar backend and optimize=false.
    md::set_fp16_slice_gemm_for_test(1);
    for (const md::MetalHwTopo* t : {&m5_pro_64g, &m5_ultra_256g, &m3_24g, &m4_16g}) {
        md::set_hw_topo_override_for_test(t);
        md::set_metal_force_m3_override_for_test(0);
        md::set_mm_backend_for_test(2);
        expect(md::metal_fp16_slice_gemm_flag_on(), "override=1 with force_m3=0 must set flag ON");
        if (host_has_m4) {
            expect(md::metal_fp16_slice_gemm_enabled(),
                   "override=1 on Metal4Mpp must enable fp16_slice_gemm across Apple9 & Apple10");
        }
        md::set_mm_backend_for_test(1);
        if (host_has_m3) {
            expect(md::metal_fp16_slice_gemm_enabled(),
                   "override=1 on Metal3Simdgroup must enable fp16_slice_gemm across Apple9 & Apple10");
        }
        md::set_mm_backend_for_test(-1);
        md::set_metal_force_m3_override_for_test(1);
        expect(md::metal_fp16_slice_gemm_flag_on(),
               "override=1 with force_m3=1 must keep explicit opt-in flag ON");
        if (host_has_m3) {
            expect(md::metal_fp16_slice_gemm_enabled(),
                   "override=1 with force_m3=1 must enable Metal3Simdgroup fp16_slice_gemm");
        }
    }

    // Fail-closed checks under explicit override=1: Scalar backend (MmBackend::None) and optimize=false.
    md::set_metal_force_m3_override_for_test(0);
    md::set_hw_topo_override_for_test(&m3_24g);
    md::set_mm_backend_for_test(0);  // None (Scalar)
    expect(!md::metal_fp16_slice_gemm_enabled(), "Scalar backend must fail closed even with override=1");
    md::set_mm_backend_for_test(-1);

    g::metal::set_optimize(false);
    expect(!md::metal_fp16_slice_gemm_enabled(), "optimize=false must fail closed even with override=1");

    if (bad == 0) std::printf("PASS policy_and_rollback\n");
    return bad;
}

// Section 2: Size gate & fail-closed guards (runs on active Metal4Mpp / Metal3Simdgroup with override=1).
int test_size_gate_and_guards(g::Stream s, bool is_m3_backend) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL guard(%s): %s\n", is_m3_backend ? "m3" : "m4", msg);
            ++bad;
        }
    };

    // Small dummy buffers: every check below must fail closed before touching dq_store or GPU memory.
    Buffer d_w(4096);
    Buffer d_x(4096);
    Buffer d_y(4096);
    const size_t dq_cap_before = md::dq_store_cap_bytes();

    // <= 64 MiB shapes must return false when bypass_size_gate is false (0, 0).
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 6656,
                                              d_x.ptr, 512, d_y.as<float>(), s, 0, 0),
           "52 MiB (4096x6656) must be rejected by > 64 MiB size gate");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8192,
                                              d_x.ptr, 512, d_y.as<float>(), s, 0, 0),
           "64.0 MiB exact boundary (4096x8192) must be rejected by > 64 MiB size gate");

    // Shape & alignment guards on > 64 MiB dimensions.
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                              d_x.ptr, 63, d_y.as<float>(), s, 0, 0),
           "total < 64 (M=63) must fail closed");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 255, 512,
                                              d_x.ptr, 128, d_y.as<float>(), s, 128, 0),
           "nr < 256 (N=255) must fail closed");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 128, 262208,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "nr < 256 (N=128, > 64 MiB) must fail closed");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ8_0Type, 4096, 8480,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "nc % 64 != 0 (K=8480) must fail closed");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 256, 262208,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "nc > 262144 (max_slice < 128) must fail closed");
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, /*unsupported type=*/99, 4096, 8448,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "unsupported quant type must fail closed");

    // Planar-packed weight guard: temporarily register d_w and unregister cleanly via RAII.
    {
        struct PlanarGuard {
            const void* ptr = nullptr;
            size_t bytes = 0;
            PlanarGuard(const void* p_in, size_t b_in, p::PlanarPackFormat fmt, int64_t ni, int64_t no)
                : ptr(p_in), bytes(b_in) {
                p::metal_planar_pack_register(ptr, bytes, fmt, ni, no);
            }
            ~PlanarGuard() { p::metal_planar_pack_unregister_range(ptr, bytes); }
        };
        {
            PlanarGuard pg(d_w.ptr, 4096, p::PlanarPackFormat::Q8_0_K8, 8448, 4096);
            expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ8_0Type, 4096, 8448,
                                                      d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
                   "planar-packed Q8_0_K8 weight must fail closed");
        }
        if (is_m3_backend) {
            PlanarGuard pg_n16(d_w.ptr, 4096, p::PlanarPackFormat::Q4_K_N16, 8448, 4096);
            expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                                      d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
                   "planar-packed Q4_K_N16 weight must fail closed on Metal3Simdgroup");
        }
    }

    // Runtime toggle rollback guards on a valid > 64 MiB shape.
    md::set_fp16_slice_gemm_for_test(0);
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "override=0 must fail closed");
    md::set_fp16_slice_gemm_for_test(1);

    // Scalar backend guard on a valid > 64 MiB shape.
    const int saved_bk = is_m3_backend ? 1 : 2;
    md::set_mm_backend_for_test(0);
    expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                              d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
           "Scalar backend must fail closed");
    md::set_mm_backend_for_test(saved_bk);

    // Default unset + force_m3=1 must fail closed when env is unset.
    if (md::parse_optional_bool_env("STRATA_METAL_FP16_SLICE_GEMM") < 0) {
        md::set_fp16_slice_gemm_for_test(-1);
        md::set_metal_force_m3_override_for_test(1);
        expect(!md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                                  d_x.ptr, 128, d_y.as<float>(), s, 0, 0),
               "unset default with force_m3=1 must fail closed");
        md::set_metal_force_m3_override_for_test(is_m3_backend ? 1 : 0);
        md::set_fp16_slice_gemm_for_test(1);
    }

    // Metal graph capture must fail closed (both default size gate and override bypass).
    ck(g::begin_capture(s));
    const bool cap_ret0 = md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 4096, 8448,
                                                            d_x.ptr, 128, d_y.as<float>(), s, 0, 0);
    const bool cap_ret1 = md::metal_fp16_slice_mul_for_test(d_w.ptr, kQ4kType, 384, 512,
                                                            d_x.ptr, 128, d_y.as<float>(), s, 128, 2048);
    g::Graph graph = nullptr;
    ck(g::end_capture(s, &graph));
    size_t node_count = 0;
    ck(g::graph_node_count(graph, &node_count));
    ck(g::graph_destroy(graph));
    expect(!cap_ret0 && !cap_ret1, "Metal graph capture must fail closed");
    expect(node_count == 0, "Metal graph capture rejection must enqueue 0 ops");

    expect(md::dq_store_cap_bytes() == dq_cap_before,
           "rejected calls must not allocate dq_store");

    if (bad == 0) std::printf("PASS size_gate_and_guards(%s)\n", is_m3_backend ? "m3" : "m4");
    return bad;
}

int verify_case(const char* label, p::Mmq& mmq, g::Stream s,
                int qtype, int m, int n, int k, int max_unique,
                bool use_mmq_mul, int64_t nr_slice_ov, int64_t m_chunk_ov,
                std::mt19937& rng, bool check_rollback_mmq = false) {
    QuantMatrix mat;
    mat.init(qtype, k, n, max_unique, rng);
    const std::vector<float> x_f32 = rand_f32(size_t(m) * size_t(k), rng);
    const std::vector<uint16_t> x_f16 = f32_to_f16_vec(x_f32);
    const std::vector<float> x_f16_f32 = f16_to_f32_vec(x_f16);
    const std::vector<double> ref = mat.ref_gemm_f64(x_f16_f32, m);

    Buffer d_x(x_f16.size() * sizeof(uint16_t));
    d_x.put(x_f16.data(), x_f16.size() * sizeof(uint16_t));

    // Add 256 canary floats past M*N to verify zero out-of-bounds writes on unaligned tail tiles.
    constexpr size_t kCanary = 256;
    constexpr float kCanaryVal = -12345.25f;
    const size_t y_elems = size_t(m) * size_t(n);
    std::vector<float> y_init(y_elems + kCanary, kCanaryVal);
    Buffer d_y(y_init.size() * sizeof(float));
    d_y.put(y_init.data(), y_init.size() * sizeof(float));

    if (use_mmq_mul) {
        mmq.mul(mat.d_w->ptr, qtype, n, k, 0, 1, d_x.ptr, nullptr, nullptr, m, m,
                d_y.as<float>(), n, s);
    } else {
        const bool ok = md::metal_fp16_slice_mul_for_test(
            mat.d_w->ptr, qtype, n, k, d_x.ptr, m, d_y.as<float>(), s, nr_slice_ov, m_chunk_ov);
        if (!ok) {
            std::printf("FAIL %s: metal_fp16_slice_mul_for_test returned false\n", label);
            return 1;
        }
    }
    ck(g::stream_synchronize(s));

    const std::vector<float> got_full = d_y.read<float>(y_init.size());
    int canary_bad = 0;
    for (size_t i = y_elems; i < y_init.size(); ++i) {
        if (got_full[i] != kCanaryVal) ++canary_bad;
    }

    const ErrorStats st = compute_stats(got_full.data(), ref.data(), y_elems);
    // poly_dq_* uses dequant.metal's half dequantize (matching baseline poly_mm_*), so vs CPU FP64
    // rel_l2 is <= 1e-3 with cos >= 0.999999; rollback check verifies tight parity vs baseline Mmq::mul.
    const bool pass = (st.nonfin == 0) && (canary_bad == 0) &&
                      (st.max_abs <= 2.5e-2) && (st.rel_l2 <= 1e-3) && (st.cos_sim >= 0.999999);
    std::printf("%s %-28s t=%2d M=%4d N=%5d K=%5d: max_abs=%.3e rel_l2=%.3e cos=%.8f nonfin=%d canary_bad=%d\n",
                pass ? "PASS" : "FAIL", label, qtype, m, n, k,
                st.max_abs, st.rel_l2, st.cos_sim, st.nonfin, canary_bad);
    if (!pass) return 1;

    if (check_rollback_mmq) {
        // Verify STRATA_METAL_FP16_SLICE_GEMM=0 rollback via Mmq::mul matches CPU ref & slice output.
        md::set_fp16_slice_gemm_for_test(0);
        Buffer d_y_rb(y_elems * sizeof(float));
        mmq.mul(mat.d_w->ptr, qtype, n, k, 0, 1, d_x.ptr, nullptr, nullptr, m, m,
                d_y_rb.as<float>(), n, s);
        ck(g::stream_synchronize(s));
        md::set_fp16_slice_gemm_for_test(1);
        const std::vector<float> got_rb = d_y_rb.read<float>(y_elems);
        double diff_max = 0.0;
        for (size_t i = 0; i < y_elems; ++i) {
            diff_max = std::max(diff_max, std::fabs(double(got_full[i]) - double(got_rb[i])));
        }
        const ErrorStats st_rb = compute_stats(got_rb.data(), ref.data(), y_elems);
        const bool rb_pass = (st_rb.nonfin == 0) && (diff_max <= 1e-4) &&
                             (st_rb.max_abs <= 2.5e-2) && (st_rb.rel_l2 <= 1e-3) && (st_rb.cos_sim >= 0.999999);
        std::printf("%s %-28s rollback(0)           : max_abs=%.3e rel_l2=%.3e cos=%.8f diff_vs_slice=%.3e nonfin=%d\n",
                    rb_pass ? "PASS" : "FAIL", label, st_rb.max_abs, st_rb.rel_l2, st_rb.cos_sim, diff_max, st_rb.nonfin);
        if (!rb_pass) return 1;
    }
    return 0;
}

int test_dense_i8_xcache_invalidation(p::Mmq& mmq, g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int kM = 128;
    constexpr int kN = 256;
    constexpr int kK = 512;

    QuantMatrix mat_q8;
    mat_q8.init(kQ8_0Type, kK, kN, kN, rng);
    QuantMatrix mat_q4;
    mat_q4.init(kQ4kType, kK, kN, kN, rng);

    const std::vector<float> x_f32 = rand_f32(size_t(kM) * size_t(kK), rng);
    const std::vector<uint16_t> x_f16 = f32_to_f16_vec(x_f32);
    const std::vector<float> x_f16_f32 = f16_to_f32_vec(x_f16);
    const std::vector<double> ref_q8 = mat_q8.ref_gemm_f64(x_f16_f32, kM);
    const std::vector<double> ref_q4 = mat_q4.ref_gemm_f64(x_f16_f32, kM);

    Buffer d_x(x_f16.size() * sizeof(uint16_t));
    d_x.put(x_f16.data(), x_f16.size() * sizeof(uint16_t));
    const size_t y_elems = size_t(kM) * size_t(kN);
    Buffer d_y1(y_elems * sizeof(float));
    Buffer d_y_slice(y_elems * sizeof(float));
    Buffer d_y2(y_elems * sizeof(float));

    p::set_dense_i8_x_cache_enabled(true);
    md::set_dense_i8_mode(2, /*force_non_a10=*/false, /*min_n=*/1, /*min_k=*/512, /*max_k=*/0);
    {
        p::DenseI8EpochScope epoch_scope(7777u);
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        mmq.mul(mat_q8.d_w->ptr, kQ8_0Type, kN, kK, 0, 1, d_x.ptr, nullptr, nullptr, kM, kM,
                d_y1.as<float>(), kN, s);
        ck(g::stream_synchronize(s));
        const uint64_t m1 = md::dense_i8_x_cache_misses();
        if (m1 != m0 + 1) {
            std::printf("FAIL dense_i8_xcache_invalidation: initial INT8 call did not populate x_cache (d_miss=%llu)\n",
                        (unsigned long long)(m1 - m0));
            ++bad;
        }

        // Overwrite dq_store via FP16 N-slice GEMM (must call invalidate_dense_i8_x_cache()).
        const bool ok = md::metal_fp16_slice_mul_for_test(
            mat_q4.d_w->ptr, kQ4kType, kN, kK, d_x.ptr, kM, d_y_slice.as<float>(), s, 128, 2048);
        if (!ok) {
            std::printf("FAIL dense_i8_xcache_invalidation: metal_fp16_slice_mul_for_test returned false\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));

        const uint64_t h_before = md::dense_i8_x_cache_hits();
        const uint64_t m_before = md::dense_i8_x_cache_misses();
        mmq.mul(mat_q8.d_w->ptr, kQ8_0Type, kN, kK, 0, 1, d_x.ptr, nullptr, nullptr, kM, kM,
                d_y2.as<float>(), kN, s);
        ck(g::stream_synchronize(s));
        const uint64_t h_after = md::dense_i8_x_cache_hits();
        const uint64_t m_after = md::dense_i8_x_cache_misses();
        if (h_after != h_before || m_after != m_before + 1) {
            std::printf("FAIL dense_i8_xcache_invalidation: stale x_cache hit after FP16 slice (d_hits=%llu d_miss=%llu)\n",
                        (unsigned long long)(h_after - h_before), (unsigned long long)(m_after - m_before));
            ++bad;
        }
    }
    md::set_dense_i8_mode(0, false, -1, -1, -1);

    const std::vector<float> y1 = d_y1.read<float>(y_elems);
    const std::vector<float> y2 = d_y2.read<float>(y_elems);
    const std::vector<float> ys = d_y_slice.read<float>(y_elems);
    const bool bit_exact = (std::memcmp(y1.data(), y2.data(), y_elems * sizeof(float)) == 0);
    const ErrorStats st_i8 = compute_stats(y2.data(), ref_q8.data(), y_elems);
    const ErrorStats st_sl = compute_stats(ys.data(), ref_q4.data(), y_elems);
    const bool ok_i8 = bit_exact && (st_i8.nonfin == 0) && (st_i8.rel_l2 <= 2e-2) && (st_i8.cos_sim >= 0.9999);
    const bool ok_sl = (st_sl.nonfin == 0) && (st_sl.rel_l2 <= 1e-3) && (st_sl.cos_sim >= 0.999999);
    if (!ok_i8 || !ok_sl) ++bad;
    std::printf("%s dense_i8_xcache_invalidation: bit_exact=%d i8(rel_l2=%.3e cos=%.6f nonfin=%d) slice(rel_l2=%.3e cos=%.8f nonfin=%d)\n",
                (bad == 0) ? "PASS" : "FAIL", bit_exact ? 1 : 0,
                st_i8.rel_l2, st_i8.cos_sim, st_i8.nonfin,
                st_sl.rel_l2, st_sl.cos_sim, st_sl.nonfin);
    return bad;
}

int test_backend_12_muse_types(const char* backend_tag, p::Mmq& mmq, g::Stream s,
                               std::mt19937& rng, bool check_low_ram_caps) {
    int bad = 0;
    // 1. All 12 Muse quant types with non-tile-multiple multi-slice (nr=300 = 128+128+44) and
    //    multi-chunk (total=137 = 64+64+9) + 256-float canary OOB verification.
    for (int qt : kMuse12Types) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s_t%02d_%s_m137_n300", backend_tag, qt,
                      ggml_type_name(to_ggml_type(qt)));
        bad += verify_case(lbl, mmq, s, qt, 137, 300, 512, 300,
                           /*use_mmq_mul=*/false, /*nr_slice_ov=*/128, /*m_chunk_ov=*/64, rng);
    }
    // 2. Mixed full + tail last slice (nr=346 = 128+128+90 where 90 = 64 full + 26 tail) with
    //    multi-chunk M=137 = 64+64+9 on IQ3_S and Q4_K.
    {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s_mix_iq3s_m137_n346", backend_tag);
        bad += verify_case(lbl, mmq, s, kIq3SType, 137, 346, 512, 346,
                           /*use_mmq_mul=*/false, /*nr_slice_ov=*/128, /*m_chunk_ov=*/64, rng);
        std::snprintf(lbl, sizeof(lbl), "%s_mix_q4k_m137_n346", backend_tag);
        bad += verify_case(lbl, mmq, s, kQ4kType, 137, 346, 512, 346,
                           /*use_mmq_mul=*/false, /*nr_slice_ov=*/128, /*m_chunk_ov=*/64, rng);
    }
    // 3. Large > 64 MiB dense 3-bit 30B shape (14336x5120 = 140 MiB, 5120x14336 = 140 MiB) via
    //    Mmq::mul under synthetic apple9-m3-24g verifying slice-cap memory safety & rollback parity.
    {
        md::MetalHwTopo a9_m3_24g{};
        a9_m3_24g.is_apple10 = false;
        a9_m3_24g.is_apple11 = false;
        a9_m3_24g.gpu_gen = 15;
        a9_m3_24g.gpu_cores = 10;
        a9_m3_24g.host_ram_bytes = uint64_t(24) << 30;
        md::set_hw_topo_override_for_test(&a9_m3_24g);

        char lbl_gu[64];
        std::snprintf(lbl_gu, sizeof(lbl_gu), "%s_30b_iq3s_gu_m128", backend_tag);
        bad += verify_case(lbl_gu, mmq, s, kIq3SType, 128, 14336, 5120, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/true);
        if (check_low_ram_caps) {
            const size_t cap_gu = md::dq_store_cap_bytes();
            if (cap_gu == 0 || cap_gu > (size_t(16) << 20)) {
                std::printf("FAIL %s: K=5120 low-RAM cap expected (0, 16 MiB], got %.2f MiB\n",
                            backend_tag, double(cap_gu) / 1048576.0);
                ++bad;
            } else {
                std::printf("PASS %s_lowram_k5120 dq_store_cap=%.1f MiB <= 16.0 MiB\n",
                            backend_tag, double(cap_gu) / 1048576.0);
            }
        }

        char lbl_dn[64];
        std::snprintf(lbl_dn, sizeof(lbl_dn), "%s_30b_iq3s_dn_m128", backend_tag);
        bad += verify_case(lbl_dn, mmq, s, kIq3SType, 128, 5120, 14336, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
        if (check_low_ram_caps) {
            const size_t cap_dn = md::dq_store_cap_bytes();
            // K=14336 caps alloc_bytes <= 24 MiB (768 * 14336 * 2 = 21.0 MiB), which fits in DqStore's 32 MiB bucket.
            if (cap_dn == 0 || cap_dn > (size_t(32) << 20)) {
                std::printf("FAIL %s: K=14336 low-RAM cap expected (0, 32 MiB], got %.2f MiB\n",
                            backend_tag, double(cap_dn) / 1048576.0);
                ++bad;
            } else {
                std::printf("PASS %s_lowram_k14336 dq_store_cap=%.1f MiB <= 32.0 MiB\n",
                            backend_tag, double(cap_dn) / 1048576.0);
            }
        }

        md::set_hw_topo_override_for_test(nullptr);
    }
    return bad;
}

}  // namespace

int main() {
    int bad = test_policy_and_rollback();

    ResetOverrides guard;
    g::metal::set_optimize(true);
    md::set_dense_i8_mode(0);
    md::set_prefill_a10_for_test(0);
    md::set_fp16_slice_gemm_for_test(1);

    // Probe host backend capabilities (Metal 3 is available on all Apple Silicon Macs; Metal 4 on macOS 26+).
    md::set_metal_force_m3_override_for_test(0);
    md::set_mm_backend_for_test(2);
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_mm_backend_for_test(1);
    const bool has_m3 = (md::mm_backend() == md::MmBackend::Metal3Simdgroup);
    md::set_mm_backend_for_test(-1);

    if (!has_m4 && !has_m3) {
        std::printf("SKIP fp16_slice_gemm_parity GPU checks: neither Metal4Mpp nor Metal3Simdgroup available (%s, mm=%s)\n",
                    md::hw_topo().device_name.c_str(), md::mm_backend_name());
        return bad == 0 ? 0 : 1;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    p::Mmq mmq;
    std::mt19937 rng(20261228u);

    // Section 2 & 3A: Pure Metal 3 (Metal3Simdgroup via FORCE_M3=1 + FP16_SLICE_GEMM=1)
    // Run BEFORE any > 32 MiB Apple10 allocation so dq_store_cap_bytes() directly verifies the <= 16/24 MiB low-RAM caps!
    if (has_m3) {
        md::set_metal_force_m3_override_for_test(1);
        md::set_mm_backend_for_test(1);
        md::set_fp16_slice_gemm_for_test(1);
        if (!md::metal_fp16_slice_gemm_enabled()) {
            std::printf("FAIL: metal_fp16_slice_gemm_enabled() returned false on Metal3Simdgroup with override=1\n");
            ++bad;
        } else {
            bad += test_size_gate_and_guards(s, /*is_m3_backend=*/true);
            bad += test_backend_12_muse_types("m3", mmq, s, rng, /*check_low_ram_caps=*/true);
        }
        md::set_mm_backend_for_test(-1);
        md::set_metal_force_m3_override_for_test(0);
    }

    // Section 3B: Metal 4 (Metal4Mpp) across all 12 Muse types + tails (runs on both Apple9 macOS 26 and Apple10!)
    if (has_m4) {
        md::set_metal_force_m3_override_for_test(0);
        md::set_mm_backend_for_test(2);
        md::set_fp16_slice_gemm_for_test(1);
        if (!md::metal_fp16_slice_gemm_enabled()) {
            std::printf("FAIL: metal_fp16_slice_gemm_enabled() returned false on Metal4Mpp with override=1\n");
            ++bad;
        } else {
            bad += test_size_gate_and_guards(s, /*is_m3_backend=*/false);
            bad += test_backend_12_muse_types("m4", mmq, s, rng, /*check_low_ram_caps=*/!has_m3);
        }
        md::set_mm_backend_for_test(-1);
    }

    // Section 4: Apple10-specific Metal 4 wide/tall-K/Wave-5A/dense_i8 xcache checks.
    if (md::hw_topo().is_apple10 && has_m4) {
        md::set_metal_force_m3_override_for_test(0);
        md::set_mm_backend_for_test(2);
        md::set_fp16_slice_gemm_for_test(1);

        // > 64 MiB shapes via Mmq::mul + rollback check vs override=0:
        // 1. Wide FFN gate/up (253.5 MiB, Q4_K, K <= 8192 N-slicing).
        bad += verify_case("wide_ffn_gu_q4k_mmq", mmq, s, kQ4kType, 128, 19968, 6656, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/true);
        if (md::dq_store_cap_bytes() == 0) {
            std::printf("FAIL: dq_store_cap_bytes() == 0 after wide_ffn_gu_q4k_mmq (Mmq::mul did not hit try_fp16_slice_mul)\n");
            ++bad;
        } else {
            std::printf("PASS mmq_hit_fp16_slice dq_store_cap=%.1f MiB > 0\n",
                        double(md::dq_store_cap_bytes()) / 1048576.0);
        }
        // 2. Tall-K FFN down (253.5 MiB, Q4_K, K > 8192, 64_128_4 tile).
        bad += verify_case("tallk_ffn_down_q4k_mmq", mmq, s, kQ4kType, 128, 6656, 19968, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
        // 2b. Wave 5A: Apple10 Pro Muse policy (nc<=8192 -> 52 MiB slice, nc>8192 M<2048 -> nr_slice=1024,
        //     nc>8192 M>=2048 -> nr_slice=max_slice, m_chunk=2048) + autotune=0 rollback.
        {
            md::MetalHwTopo pro_64g = md::hw_topo();
            pro_64g.is_apple10 = true;
            pro_64g.is_apple11 = false;
            pro_64g.gpu_gen = 17;
            pro_64g.gpu_cores = 20;
            pro_64g.host_ram_bytes = uint64_t(64) << 30;
            md::set_hw_topo_override_for_test(&pro_64g);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(1);
            bad += verify_case("tallk_ffn_down_q4k_pro64g_muse_m128", mmq, s, kQ4kType, 128, 6656, 19968, 257,
                               /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
            bad += verify_case("tallk_m2048_q4k_pro64g_muse", mmq, s, kQ4kType, 2048, 4096, 8448, 257,
                               /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
            bad += verify_case("wide_ffn_gu_q4k_pro64g_muse", mmq, s, kQ4kType, 128, 19968, 6656, 257,
                               /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
            md::set_metal_autotune_override_for_test(0);
            if (md::parse_optional_bool_env("STRATA_METAL_FP16_SLICE_GEMM") < 0) {
                md::set_fp16_slice_gemm_for_test(-1);
                if (md::metal_fp16_slice_gemm_flag_on()) {
                    std::printf("FAIL: pro64g Muse autotune=0 must disable default fp16_slice_gemm\n");
                    ++bad;
                }
                md::set_fp16_slice_gemm_for_test(1);
            }
            bad += verify_case("tallk_ffn_down_q4k_pro64g_autotune0", mmq, s, kQ4kType, 128, 6656, 19968, 257,
                               /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/false);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
        // 3. Tall-K M=2048 (66.0 MiB, Q4_K, K > 8192, M >= 2048: exercises Pro max_slice and Ultra 1280-row uneven tail).
        bad += verify_case("tallk_m2048_q4k_mmq", mmq, s, kQ4kType, 2048, 4096, 8448, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/true);
        // 4. Wide Q6_K and Q8_0 (96.0 MiB each) + rollback checks.
        bad += verify_case("wide_q6k_mmq", mmq, s, kQ6kType, 128, 12288, 4096, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/true);
        bad += verify_case("wide_q8_0_mmq", mmq, s, kQ8_0Type, 128, 12288, 4096, 257,
                           /*use_mmq_mul=*/true, 0, 0, rng, /*check_rollback_mmq=*/true);

        // Non-aligned tail-N & tail-M + canary OOB checks via metal_fp16_slice_mul_for_test:
        bad += verify_case("tail_n300_q4k", mmq, s, kQ4kType, 96, 300, 512, 300,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("tail_n257_q4k", mmq, s, kQ4kType, 99, 257, 512, 257,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("tail_n301_q6k", mmq, s, kQ6kType, 96, 301, 512, 301,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("tail_n257_q8_0", mmq, s, kQ8_0Type, 96, 257, 512, 257,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("tail_n300_q5k", mmq, s, kQ5kType, 96, 300, 512, 300,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("tail_m600_n346_128_64", mmq, s, kQ4kType, 600, 346, 512, 346,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("m_chunk_2100_n384", mmq, s, kQ4kType, 2100, 384, 512, 257,
                           /*use_mmq_mul=*/false, 128, 2048, rng);
        bad += verify_case("m_chunk_2100_tail_n301", mmq, s, kQ4kType, 2100, 301, 512, 301,
                           /*use_mmq_mul=*/false, 128, 2048, rng);

        // Interaction check: FP16 slice overwrites dq_store and must invalidate dense_i8_x_cache.
        bad += test_dense_i8_xcache_invalidation(mmq, s, rng);
        md::set_mm_backend_for_test(-1);
    }

    const size_t dq_cap = md::dq_store_cap_bytes();
    const size_t dq_max = md::dq_store_max_bytes();
    if (dq_cap > dq_max) {
        std::printf("FAIL: dq_store_cap_bytes=%zu exceeded dq_store_max_bytes=%zu\n", dq_cap, dq_max);
        ++bad;
    } else {
        std::printf("PASS dq_store_cap=%.1f MiB <= %.1f MiB (0 B extra persistent VRAM)\n",
                    double(dq_cap) / 1048576.0, double(dq_max) / 1048576.0);
    }

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAIL poly_fp16_slice_gemm_parity: %d failures\n", bad);
        return 1;
    }
    std::printf("ALL PASSED (poly_fp16_slice_gemm_parity)\n");
    return 0;
}
