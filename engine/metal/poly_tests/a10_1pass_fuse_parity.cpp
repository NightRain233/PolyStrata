// metal/poly_tests/a10_1pass_fuse_parity.cpp - Unit parity, policy, zero-VRAM, and
// ParallelScope concurrency tests for Apple10 Metal 4 1-pass TGSM-reduction kernels
// (STRATA_METAL_A10_1PASS_FUSE; default ON on apple10-ultra-96g+, OFF elsewhere, 0 B persistent scratch).
//
// Runs cleanly on all Macs:
//  - Verifies synthetic tier-pinned policy (non-Ultra tiers & AUTOTUNE=0 default OFF with 0 B scratch
//    and 0 PSOs probed; apple10-ultra-96g+ defaults ON under autotune=1), tri-state override(0/1/-1),
//    atomic STRATA_METAL_AUTOTUNE=0 rollback, fail-closed on non-Apple10, optimize=false, force_m3=1,
//    non-Metal4Mpp, and compiles all 10 MSL kernels when Metal4Mpp is available.
//  - On Apple10: runs full GPU parity for all 3 kernel families + ParallelScope & xcache safety:
//    (2A) Lossless pure-FP16 TileQ8_0_K8 16x16_ksg8 (R=32,64,65,128,255,256,384 + |x|=1000 outlier)
//    (2B) Lossless small-N BF16 (16x16/16x32/32x16 ksg8) & F32 direct-rw (16x16/32x16 ksg8)
//         across R=32..384 + top-8 expert agreement vs FP64 CPU reference
//    (2C) 1-pass INT8 K_SG=4 / K_SG=2 (32x16, 32x32, 64x32 ksg4 & ksg2; single + paired)
//         across all real Qwen4 (m, n, k) shapes vs production INT8 GEMM (0 B split-K partials)
//         + ParallelScope(router || sh_gu) concurrency parity + cross-epoch / stale-xcache regression
#include "test_utils.hpp"
#include "../src/poly/dense_a10_1pass.hpp"
#include "../src/poly/dense_a10_b64.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "mmq.hpp"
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
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct Scoped1PassOverride {
    explicit Scoped1PassOverride(int v) noexcept { p::metal_a10_1pass_fuse_set_override(v); }
    ~Scoped1PassOverride() { p::metal_a10_1pass_fuse_set_override(-1); }
};

struct ScopedForceM3Override {
    explicit ScopedForceM3Override(int v) noexcept { md::set_metal_force_m3_override_for_test(v); }
    ~ScopedForceM3Override() { md::set_metal_force_m3_override_for_test(-1); }
};

struct ScopedAutotuneOverride {
    explicit ScopedAutotuneOverride(int v) noexcept { md::set_metal_autotune_override_for_test(v); }
    ~ScopedAutotuneOverride() { md::set_metal_autotune_override_for_test(-1); }
};

struct ScopedTopoOverride {
    explicit ScopedTopoOverride(const md::MetalHwTopo* t) noexcept { md::set_hw_topo_override_for_test(t); }
    ~ScopedTopoOverride() { md::set_hw_topo_override_for_test(nullptr); }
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

struct HalfToI8ArgsHost {
    const void* p[3]{};
    int32_t rows = 0;
    int32_t cols = 0;
};
static_assert(sizeof(HalfToI8ArgsHost) == 32);

struct DqI8ArgsHost {
    const void* p[3]{};
    uint64_t row_bytes = 0;
    int32_t ni = 0;
    int32_t no = 0;
};
static_assert(sizeof(DqI8ArgsHost) == 40);

struct GemmI8ArgsHost {
    const void* p[5]{};
    int32_t m = 0;
    int32_t n = 0;
    int32_t k = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GemmI8ArgsHost) == 56);

void run_half_to_i8_row(const void* x_h, void* x_i8, void* xs, int rows, int cols, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_half_to_i8_row", err, false);
    expect(pipe != nullptr, ("poly_half_to_i8_row compile failed: " + err).c_str());
    HalfToI8ArgsHost a{};
    a.p[0] = x_h;
    a.p[1] = x_i8;
    a.p[2] = xs;
    a.rows = rows;
    a.cols = cols;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {2ULL * size_t(rows) * size_t(cols), size_t(rows) * size_t(cols), 4ULL * size_t(rows)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(rows), 1u, 1u}, {256u, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

void run_dq_i8_row_q8(const void* w_q8, void* w_i8, void* ws, int ni, int no, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_dq_i8_row_q8_0", err, false);
    expect(pipe != nullptr, ("poly_dq_i8_row_q8_0 compile failed: " + err).c_str());
    DqI8ArgsHost a{};
    a.p[0] = w_q8;
    a.p[1] = w_i8;
    a.p[2] = ws;
    a.row_bytes = q::row_bytes(8, ni);
    a.ni = ni;
    a.no = no;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {size_t(a.row_bytes) * size_t(no), size_t(no) * size_t(ni), 4ULL * size_t(no)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(no), 1u, 1u}, {256u, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

void run_prod_gemm_i8_row(const void* x_i8, const void* w_i8, const void* xs, const void* ws,
                          float* y, int m, int n, int k, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_gemm_i8_row_64_64_4", err, false);
    expect(pipe != nullptr, ("poly_gemm_i8_row_64_64_4 compile failed: " + err).c_str());
    GemmI8ArgsHost a{};
    a.p[0] = x_i8;
    a.p[1] = w_i8;
    a.p[2] = xs;
    a.p[3] = ws;
    a.p[4] = y;
    a.m = m;
    a.n = n;
    a.k = k;
    const g::metal::Access modes[5] = {
        g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
        g::metal::Access::R, g::metal::Access::W};
    const size_t sizes[5] = {
        size_t(m) * size_t(k), size_t(n) * size_t(k), 4ULL * size_t(m),
        4ULL * size_t(n), 4ULL * size_t(m) * size_t(n)};
    const uint32_t gx = uint32_t((n + 63) / 64);
    const uint32_t gy = uint32_t((m + 63) / 64);
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {gx, gy, 1u}, {128u, 1u, 1u}, 0u,
                          {a.p, 5u, true, nullptr, modes, sizes}));
}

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
        for (int c = 0; c < ni; ++c) x[size_t(r) * size_t(ni) + size_t(c)] *= inv;
    }
    return x;
}

std::vector<float> make_outlier_x(int rows, int ni, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
    std::vector<float> x(size_t(rows) * size_t(ni));
    for (float& v : x) v = tiny(rng);
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(ni);
        x[base + size_t((r * 37 + 3) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
        x[base + size_t((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
    }
    return x;
}

std::vector<uint16_t> to_f16_clamped(const std::vector<float>& src) {
    std::vector<float> tmp(src.size());
    for (size_t i = 0; i < src.size(); ++i) tmp[i] = std::clamp(src[i], -65504.0f, 65504.0f);
    std::vector<uint16_t> h(src.size());
    ggml_fp32_to_fp16_row(tmp.data(), reinterpret_cast<ggml_fp16_t*>(h.data()), int64_t(src.size()));
    return h;
}

std::vector<float> f16_to_f32(const std::vector<uint16_t>& h) {
    std::vector<float> out(h.size());
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(h.data()), out.data(), int64_t(h.size()));
    return out;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], 4);
        const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
        out[i] = static_cast<uint16_t>((bits + round_bias) >> 16);
    }
    return out;
}

std::vector<float> bf16_to_f32_vec(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const uint32_t bits = uint32_t(src[i]) << 16;
        std::memcpy(&out[i], &bits, 4);
    }
    return out;
}

struct ErrStats {
    double cos_sim = 1.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t nan_inf = 0;
};

ErrStats eval_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st{};
    expect(got.size() == ref.size(), "eval_vec size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0, d2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nan_inf;
            continue;
        }
        const double gv = got[i], rv = ref[i], d = gv - rv;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        d2 += d * d;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    st.cos_sim = (den > 0.0) ? (dot / den) : ((d2 == 0.0) ? 1.0 : 0.0);
    st.rel_l2 = (nr > 0.0) ? std::sqrt(d2 / nr) : std::sqrt(d2);
    return st;
}

double top8_overlap_pct(const std::vector<float>& got, const std::vector<float>& ref, int rows, int n) {
    constexpr int kTop = 8;
    std::vector<int> og(static_cast<size_t>(n)), orf(static_cast<size_t>(n));
    int matched = 0;
    for (int r = 0; r < rows; ++r) {
        const float* gr = got.data() + size_t(r) * size_t(n);
        const float* rr = ref.data() + size_t(r) * size_t(n);
        for (int i = 0; i < n; ++i) {
            og[size_t(i)] = i;
            orf[size_t(i)] = i;
        }
        std::partial_sort(og.begin(), og.begin() + kTop, og.end(),
                          [&](int a, int b) { return gr[a] != gr[b] ? gr[a] > gr[b] : a < b; });
        std::partial_sort(orf.begin(), orf.begin() + kTop, orf.end(),
                          [&](int a, int b) { return rr[a] != rr[b] ? rr[a] > rr[b] : a < b; });
        for (int i = 0; i < kTop; ++i) {
            for (int j = 0; j < kTop; ++j) {
                if (og[size_t(i)] == orf[size_t(j)]) {
                    ++matched;
                    break;
                }
            }
        }
    }
    return 100.0 * double(matched) / double(rows * kTop);
}

std::vector<float> cpu_ref_gemm_f32(const std::vector<float>& x, const std::vector<float>& w,
                                    int m, int n, int k) {
    std::vector<float> y(size_t(m) * size_t(n), 0.0f);
    for (int r = 0; r < m; ++r) {
        const float* xr = x.data() + size_t(r) * size_t(k);
        for (int c = 0; c < n; ++c) {
            const float* wr = w.data() + size_t(c) * size_t(k);
            double acc = 0.0;
            for (int i = 0; i < k; ++i) acc += double(xr[i]) * double(wr[i]);
            y[size_t(r) * size_t(n) + size_t(c)] = float(acc);
        }
    }
    return y;
}

std::vector<float> cpu_ref_q8_gemm(const uint8_t* w_raw, int ni, int no,
                                   const std::vector<float>& x_f16_rt, int rows) {
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<float> wf(size_t(no) * size_t(ni));
    for (int c = 0; c < no; ++c) {
        traits->to_float(w_raw + size_t(c) * row_b, wf.data() + size_t(c) * size_t(ni), ni);
    }
    std::vector<uint16_t> wh(wf.size());
    ggml_fp32_to_fp16_row(wf.data(), reinterpret_cast<ggml_fp16_t*>(wh.data()), int64_t(wf.size()));
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(wh.data()), wf.data(), int64_t(wf.size()));
    return cpu_ref_gemm_f32(x_f16_rt, wf, rows, no, ni);
}

void test_policy_and_zero_scratch() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * kGiB;
        return t;
    };
    const md::MetalHwTopo orig           = md::hw_topo();
    const md::MetalHwTopo a9_m4_16g      = make_topo(false, false, 16, 10,  16);
    const md::MetalHwTopo a10_m5_16g     = make_topo(true,  false, 17,  8,  16);
    const md::MetalHwTopo a10_pro_64g    = make_topo(true,  false, 17, 20,  64);
    const md::MetalHwTopo a10_max_128g   = make_topo(true,  false, 17, 40, 128);
    const md::MetalHwTopo a10_ultra_256g = make_topo(true,  false, 17, 64, 256);
    const md::MetalHwTopo a11_256g       = make_topo(true,  true,  18, 64, 256);

    // 1. Synthetic tier-pinned default checks (run non-Ultra / OFF paths BEFORE any Ultra probe
    //    so a10_1pass_fuse_pipelines_probed() stays strictly false when OFF on ALL hosts).
    const bool env_unset = (md::parse_optional_bool_env("STRATA_METAL_A10_1PASS_FUSE") < 0);
    if (env_unset) {
        for (const md::MetalHwTopo& t : {a9_m4_16g, a10_m5_16g, a10_pro_64g, a10_max_128g, a11_256g}) {
            ScopedTopoOverride topo(&t);
            ScopedAutotuneOverride at_on(1);
            Scoped1PassOverride ov_auto(-1);
            expect(!md::a10_1pass_fuse_flag_on(), "non-Ultra tiers must default OFF for STRATA_METAL_A10_1PASS_FUSE");
            expect(!p::metal_a10_1pass_fuse_enabled(), "metal_a10_1pass_fuse_enabled() must be false on non-Ultra tiers");
            p::warm_dense_a10_1pass_pipelines();
            expect(!md::a10_1pass_fuse_pipelines_probed(), "warm_dense_a10_1pass_pipelines() must not probe when OFF");
        }
        // apple10-ultra-96g+ with AUTOTUNE=0 or explicit override=0 must also stay OFF with 0 PSO probes.
        {
            ScopedTopoOverride topo(&a10_ultra_256g);
            {
                ScopedAutotuneOverride at_off(0);
                Scoped1PassOverride ov_auto(-1);
                expect(!md::a10_1pass_fuse_flag_on(), "AUTOTUNE=0 must force a10_1pass_fuse_flag_on() == false on Ultra");
                expect(!p::metal_a10_1pass_fuse_enabled(), "AUTOTUNE=0 must disable 1pass fuse on Ultra");
                p::warm_dense_a10_1pass_pipelines();
                expect(!md::a10_1pass_fuse_pipelines_probed(), "AUTOTUNE=0 must not probe 1pass pipelines on Ultra");
            }
            {
                ScopedAutotuneOverride at_on(1);
                Scoped1PassOverride ov_off(0);
                expect(!md::a10_1pass_fuse_flag_on(), "override=0 must force a10_1pass_fuse_flag_on() == false on Ultra");
                expect(!p::metal_a10_1pass_fuse_enabled(), "override=0 must disable 1pass fuse on Ultra");
                p::warm_dense_a10_1pass_pipelines();
                expect(!md::a10_1pass_fuse_pipelines_probed(), "override=0 must not probe 1pass pipelines on Ultra");
            }
        }
        // apple10-ultra-96g+ with autotune=1 defaults ON.
        {
            ScopedTopoOverride topo(&a10_ultra_256g);
            ScopedAutotuneOverride at_on(1);
            Scoped1PassOverride ov_auto(-1);
            expect(md::a10_1pass_fuse_flag_on(), "apple10-ultra-96g+ must default ON under autotune=1");
            if (orig.is_apple10 && md::mm_backend() == md::MmBackend::Metal4Mpp && !md::metal_force_m3_enabled()) {
                expect(p::metal_a10_1pass_fuse_enabled(),
                       "apple10-ultra-96g+ must enable 1pass fuse by default on Apple10 Metal4Mpp");
            }
        }
    }

    // 2. STRATA_METAL_AUTOTUNE=0 atomic rollback overrides even override=1 on apple10-ultra-96g+.
    {
        ScopedTopoOverride topo(&a10_ultra_256g);
        ScopedAutotuneOverride at_off(0);
        Scoped1PassOverride ov_on(1);
        expect(!md::a10_1pass_fuse_flag_on(), "AUTOTUNE=0 must force a10_1pass_fuse_flag_on() == false");
        expect(!p::metal_a10_1pass_fuse_enabled(), "AUTOTUNE=0 must force metal_a10_1pass_fuse_enabled() == false");
    }

    // 3. STRATA_METAL_FORCE_M3=1 and optimize=false both disable runtime enablement on apple10-ultra-96g+.
    {
        ScopedTopoOverride topo(&a10_ultra_256g);
        ScopedAutotuneOverride at_on(1);
        Scoped1PassOverride ov_on(1);
        {
            ScopedForceM3Override fm3(1);
            expect(!p::metal_a10_1pass_fuse_enabled(), "STRATA_METAL_FORCE_M3=1 must disable 1pass fuse");
        }
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(false);
        expect(!p::metal_a10_1pass_fuse_enabled(), "optimize=false must disable 1pass fuse");
        g::metal::set_optimize(prev_opt);
    }

    // 4. Non-Apple10 synthetic topology strictly fails closed.
    {
        ScopedTopoOverride topo(&a9_m4_16g);
        ScopedAutotuneOverride at_on(1);
        Scoped1PassOverride ov_on(1);
        expect(!p::metal_a10_1pass_fuse_enabled(), "non-Apple10 topology must disable 1pass fuse");
    }

    // 5. All 10 dense_a10_1pass MSL kernels compile via archive-backed pipeline cache
    //    and satisfy required threadgroup max_threads bounds when Metal4Mpp is available.
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        const std::string& src1p = md::dense_a10_1pass_source();
        struct KernelSpec {
            const char* name;
            uint32_t min_threads;
        };
        static constexpr KernelSpec k1pSpecs[] = {
            {"poly_a10_1pass_q8k8_16x16_ksg8", 256u},
            {"poly_a10_1pass_bf16_16x16_ksg8", 256u},
            {"poly_a10_1pass_bf16_16x32_ksg8", 256u},
            {"poly_a10_1pass_bf16_32x16_ksg8", 256u},
            {"poly_a10_1pass_f32rw_16x16_ksg8", 256u},
            {"poly_a10_1pass_f32rw_32x16_ksg8", 256u},
            {"poly_a10_1pass_i8_32x16_ksg4", 128u},
            {"poly_a10_1pass_i8_32x32_ksg4", 128u},
            {"poly_a10_1pass_i8_64x32_ksg4", 128u},
            {"poly_a10_1pass_i8_64x32_ksg2", 128u},
        };
        for (const KernelSpec& k : k1pSpecs) {
            std::string err;
            auto* pipe = md::pipeline("poly_dense_a10_1pass", src1p.c_str(), k.name, err, true);
            expect(pipe != nullptr, (std::string("compile failed for ") + k.name + ": " + err).c_str());
            expect(g::metal::max_threads(pipe) >= k.min_threads,
                   (std::string("max_threads too small for ") + k.name).c_str());
        }
    }

    std::printf("[PASS] policy, zero-VRAM, and MSL compile checks\n");
}

void test_2a_q8k8_lossless(g::Stream s) {
    std::mt19937 rng(1001);
    constexpr int kNi = 2048;
    constexpr int kNo = 64;
    auto w_raw = make_q8_weights(kNi, kNo, rng, 0.08f);
    Buffer d_k8(w_raw.size());
    d_k8.put(w_raw.data(), w_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_k8.ptr, kNi, kNo, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg(d_k8.ptr, w_raw.size(), kNi, kNo);

    const int row_cases[] = {32, 64, 65, 128, 255, 256, 384};
    for (int rows : row_cases) {
        auto x_f32 = make_unit_rms_x(rows, kNi, 2000u + uint32_t(rows));
        auto x_h = to_f16_clamped(x_f32);
        auto x_rt = f16_to_f32(x_h);
        auto ref = cpu_ref_q8_gemm(w_raw.data(), kNi, kNo, x_rt, rows);

        const size_t xh_bytes = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xh_bytes);
        d_xh.put(x_h.data(), xh_bytes);
        const size_t y_elems = size_t(rows) * size_t(kNo);
        Buffer d_y(y_elems * sizeof(float));
        expect(p::metal_a10_1pass_q8k8_mul_f16(d_k8.ptr, d_xh.ptr, d_y.as<float>(), kNi, kNo, rows, s),
               "2A q8k8_16x16_ksg8 dispatch failed");
        ck(g::stream_synchronize(s));

        const std::vector<float> got = d_y.read<float>(y_elems);
        const ErrStats st = eval_vec(got, ref);
        expect(st.nan_inf == 0 && st.cos_sim >= 0.99999 && st.rel_l2 <= 5e-3,
               "2A q8k8_16x16_ksg8 parity failed");
    }

    // Outlier stress (|x| = 1000) to confirm 100% lossless pure-FP16 headroom.
    {
        constexpr int rows = 128;
        auto x_f32 = make_outlier_x(rows, kNi, 2999u);
        auto x_h = to_f16_clamped(x_f32);
        auto x_rt = f16_to_f32(x_h);
        auto ref = cpu_ref_q8_gemm(w_raw.data(), kNi, kNo, x_rt, rows);

        const size_t xh_bytes = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xh_bytes);
        d_xh.put(x_h.data(), xh_bytes);
        const size_t y_elems = size_t(rows) * size_t(kNo);
        Buffer d_y(y_elems * sizeof(float));
        expect(p::metal_a10_1pass_q8k8_mul_f16(d_k8.ptr, d_xh.ptr, d_y.as<float>(), kNi, kNo, rows, s),
               "2A q8k8 outlier dispatch failed");
        ck(g::stream_synchronize(s));

        const std::vector<float> got = d_y.read<float>(y_elems);
        const ErrStats st = eval_vec(got, ref);
        expect(st.nan_inf == 0 && st.cos_sim >= 0.99999 && st.rel_l2 <= 5e-3,
               "2A q8k8 outlier parity failed");
    }

    // Partial-N + uneven K_SG=8 split (k = 1280 = 5 * 256, no = 68 not a multiple of 16).
    {
        constexpr int rows = 48;
        constexpr int no = 68;
        constexpr int ni = 1280;
        auto w_part = make_q8_weights(ni, no, rng, 0.08f);
        Buffer d_k8_p(w_part.size());
        d_k8_p.put(w_part.data(), w_part.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_k8_p.ptr, ni, no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg_p(d_k8_p.ptr, w_part.size(), ni, no);

        auto x_f32 = make_unit_rms_x(rows, ni, 2888u);
        auto x_h = to_f16_clamped(x_f32);
        auto x_rt = f16_to_f32(x_h);
        auto ref = cpu_ref_q8_gemm(w_part.data(), ni, no, x_rt, rows);

        const size_t xh_bytes = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xh_bytes);
        d_xh.put(x_h.data(), xh_bytes);
        const size_t y_elems = size_t(rows) * size_t(no);
        Buffer d_y(y_elems * sizeof(float));
        expect(p::metal_a10_1pass_q8k8_mul_f16(d_k8_p.ptr, d_xh.ptr, d_y.as<float>(), ni, no, rows, s),
               "2A q8k8 partial-N uneven-K dispatch failed");
        ck(g::stream_synchronize(s));

        const std::vector<float> got = d_y.read<float>(y_elems);
        const ErrStats st = eval_vec(got, ref);
        expect(st.nan_inf == 0 && st.cos_sim >= 0.99999 && st.rel_l2 <= 5e-3,
               "2A q8k8 partial-N uneven-K parity failed");
    }

    std::printf("[PASS] 2A lossless FP16 TileQ8_0_K8 16x16_ksg8 (R=32..384 + tail + partial-N/uneven-K + outlier)\n");
}

void test_2b_bf16_and_f32_small_n(g::Stream s) {
    std::mt19937 rng(3001);
    std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
    constexpr int kNi = 2048;

    // BF16: router (256), indexer.k_proj (128), indexer.q_proj (512) across R = 32, 48, 65, 128, 256, 384
    // (R=48 with no=256/512 exercises poly_a10_1pass_bf16_32x16_ksg8).
    const int bf16_nos[] = {128, 256, 512};
    const int row_cases[] = {32, 48, 65, 128, 256, 384};
    for (int no : bf16_nos) {
        std::vector<float> w_f32(size_t(no) * size_t(kNi));
        for (float& v : w_f32) v = wdist(rng);
        auto w_bf16 = to_bf16_vec(w_f32);
        auto w_rt = bf16_to_f32_vec(w_bf16);

        const size_t wb = w_bf16.size() * sizeof(uint16_t);
        Buffer d_w(wb);
        d_w.put(w_bf16.data(), wb);

        for (int rows : row_cases) {
            auto x_f32 = make_unit_rms_x(rows, kNi, 4000u + uint32_t(no * 17 + rows));
            auto x_h = to_f16_clamped(x_f32);
            auto x_rt = f16_to_f32(x_h);
            auto ref = cpu_ref_gemm_f32(x_rt, w_rt, rows, no, kNi);

            const size_t xhb = x_h.size() * sizeof(uint16_t);
            Buffer d_xh(xhb);
            d_xh.put(x_h.data(), xhb);
            const size_t y_elems = size_t(rows) * size_t(no);
            Buffer d_y(y_elems * sizeof(float));
            expect(p::metal_a10_1pass_bf16_mul_f16(d_w.ptr, d_xh.ptr, d_y.as<float>(), kNi, no, rows, s),
                   "2B bf16 dispatch failed");
            ck(g::stream_synchronize(s));

            const std::vector<float> got = d_y.read<float>(y_elems);
            const ErrStats st = eval_vec(got, ref);
            expect(st.nan_inf == 0 && st.cos_sim >= 0.9999 && st.rel_l2 <= 5e-3,
                   "2B bf16 parity failed");
            if (no == 256) {
                const double t8 = top8_overlap_pct(got, ref, rows, no);
                expect(t8 >= 99.0, "2B bf16 router top-8 agreement below 99%");
            }
        }
    }

    // F32 direct-rw: router (256) across R = 32, 65, 128, 256, 384 (covers both 16x16 and 32x16 ksg8).
    {
        constexpr int no = 256;
        std::vector<float> w_f32(size_t(no) * size_t(kNi));
        for (float& v : w_f32) v = wdist(rng);
        const size_t wb = w_f32.size() * sizeof(float);
        Buffer d_w(wb);
        d_w.put(w_f32.data(), wb);

        for (int rows : row_cases) {
            auto x_f32 = make_unit_rms_x(rows, kNi, 5000u + uint32_t(rows));
            auto x_h = to_f16_clamped(x_f32);
            auto x_rt = f16_to_f32(x_h);
            auto ref = cpu_ref_gemm_f32(x_rt, w_f32, rows, no, kNi);

            const size_t xhb = x_h.size() * sizeof(uint16_t);
            Buffer d_xh(xhb);
            d_xh.put(x_h.data(), xhb);
            const size_t y_elems = size_t(rows) * size_t(no);
            Buffer d_y(y_elems * sizeof(float));
            expect(p::metal_a10_1pass_f32rw_mul_f16(d_w.ptr, d_xh.ptr, d_y.as<float>(), kNi, no, rows, s),
                   "2B f32rw dispatch failed");
            ck(g::stream_synchronize(s));

            const std::vector<float> got = d_y.read<float>(y_elems);
            const ErrStats st = eval_vec(got, ref);
            expect(st.nan_inf == 0 && st.cos_sim >= 0.9999 && st.rel_l2 <= 5e-3,
                   "2B f32rw parity failed");
            const double t8 = top8_overlap_pct(got, ref, rows, no);
            expect(t8 >= 99.0, "2B f32rw router top-8 agreement below 99%");
        }
    }

    // Partial-N + uneven K_SG=8 split for both BF16 (32x16_ksg8) and F32 direct-rw (16x16_ksg8):
    // rows = 48, no = 260 (not multiple of 16/32), k = 1280 (5 * 256 uneven across K_SG=8).
    {
        constexpr int rows = 48;
        constexpr int no = 260;
        constexpr int ni = 1280;
        std::vector<float> w_f32(size_t(no) * size_t(ni));
        for (float& v : w_f32) v = wdist(rng);
        auto w_bf16 = to_bf16_vec(w_f32);
        auto w_bf16_rt = bf16_to_f32_vec(w_bf16);

        auto x_f32 = make_unit_rms_x(rows, ni, 5888u);
        auto x_h = to_f16_clamped(x_f32);
        auto x_rt = f16_to_f32(x_h);
        auto ref_bf16 = cpu_ref_gemm_f32(x_rt, w_bf16_rt, rows, no, ni);
        auto ref_f32 = cpu_ref_gemm_f32(x_rt, w_f32, rows, no, ni);

        const size_t xhb = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xhb);
        d_xh.put(x_h.data(), xhb);

        const size_t w_bf16_b = w_bf16.size() * sizeof(uint16_t);
        Buffer d_w_bf16(w_bf16_b);
        d_w_bf16.put(w_bf16.data(), w_bf16_b);
        const size_t y_elems = size_t(rows) * size_t(no);
        Buffer d_y_bf16(y_elems * sizeof(float));
        expect(p::metal_a10_1pass_bf16_mul_f16(d_w_bf16.ptr, d_xh.ptr, d_y_bf16.as<float>(), ni, no, rows, s),
               "2B bf16 partial-N uneven-K dispatch failed");

        const size_t w_f32_b = w_f32.size() * sizeof(float);
        Buffer d_w_f32(w_f32_b);
        d_w_f32.put(w_f32.data(), w_f32_b);
        Buffer d_y_f32(y_elems * sizeof(float));
        expect(p::metal_a10_1pass_f32rw_mul_f16(d_w_f32.ptr, d_xh.ptr, d_y_f32.as<float>(), ni, no, rows, s),
               "2B f32rw partial-N uneven-K dispatch failed");
        ck(g::stream_synchronize(s));

        const ErrStats st_bf16 = eval_vec(d_y_bf16.read<float>(y_elems), ref_bf16);
        const ErrStats st_f32 = eval_vec(d_y_f32.read<float>(y_elems), ref_f32);
        expect(st_bf16.nan_inf == 0 && st_bf16.cos_sim >= 0.9999 && st_bf16.rel_l2 <= 5e-3,
               "2B bf16 partial-N uneven-K parity failed");
        expect(st_f32.nan_inf == 0 && st_f32.cos_sim >= 0.9999 && st_f32.rel_l2 <= 5e-3,
               "2B f32rw partial-N uneven-K parity failed");
    }

    std::printf("[PASS] 2B lossless BF16 & F32 direct-rw ksg8 (R=32..384 + 32x16 + partial-N/uneven-K + top-8)\n");
}

void test_2c_i8_single_pair_and_parallel(g::Stream s) {
    std::mt19937 rng(6001);
    constexpr int kNi = 2048;

    // Single-matrix parity across all 4 INT8 kernels (32x16_ksg4, 32x32_ksg4, 64x32_ksg4, 64x32_ksg2)
    // covering all real Qwen4 (m, n, k) dense prefill & verify shapes.
    struct Case { int m; int n; int k; };
    const Case cases[] = {
        {128,  256, 2048},
        {240,  256, 8192},
        {240,  260, 8192},
        {240,  512, 2048},
        {240, 1024, 2048},
        {240, 2048,  512},
        {240, 2048, 2048},
        {240, 2048, 4096},
        {208, 2048, 4096},
        {193,  512, 2048},
        {256, 2048, 2048},
        {336, 2048, 4096},
        {384, 2048, 2048},
    };
    for (const Case& c : cases) {
        auto w_raw = make_q8_weights(c.k, c.n, rng, 0.08f);
        auto x_f32 = make_unit_rms_x(c.m, c.k, 6100u + uint32_t(c.m * 3 + c.n));
        auto x_h = to_f16_clamped(x_f32);

        Buffer d_wq8(w_raw.size());
        d_wq8.put(w_raw.data(), w_raw.size());
        Buffer d_wi8(size_t(c.n) * size_t(c.k));
        Buffer d_ws(size_t(c.n) * sizeof(float));
        run_dq_i8_row_q8(d_wq8.ptr, d_wi8.ptr, d_ws.ptr, c.k, c.n, s);

        const size_t xhb = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xhb);
        d_xh.put(x_h.data(), xhb);
        Buffer d_xi8(size_t(c.m) * size_t(c.k));
        Buffer d_xs(size_t(c.m) * sizeof(float));
        run_half_to_i8_row(d_xh.ptr, d_xi8.ptr, d_xs.ptr, c.m, c.k, s);

        const size_t y_elems = size_t(c.m) * size_t(c.n);
        Buffer d_ref(y_elems * sizeof(float));
        Buffer d_got(y_elems * sizeof(float));
        run_prod_gemm_i8_row(d_xi8.ptr, d_wi8.ptr, d_xs.ptr, d_ws.ptr, d_ref.as<float>(), c.m, c.n, c.k, s);
        expect(p::metal_a10_1pass_i8_mul(d_xi8.ptr, d_xs.ptr, d_wi8.ptr, d_ws.ptr,
                                         d_got.as<float>(), c.m, c.n, c.k, s),
               "2C i8 single dispatch failed");
        ck(g::stream_synchronize(s));

        const std::vector<float> ref = d_ref.read<float>(y_elems);
        const std::vector<float> got = d_got.read<float>(y_elems);
        const ErrStats st = eval_vec(got, ref);
        expect(st.nan_inf == 0 && st.max_abs <= 1e-4 && st.cos_sim >= 0.9999999,
               "2C i8 single vs prod INT8 mismatch");
    }

    // Paired INT8 + ParallelScope(router || sh_gu) concurrency check
    // (R=128/256 exercise 32x32_ksg4 paired; R=336 exercises 64x32_ksg4 paired).
    for (int rows : {128, 256, 336}) {
        constexpr int kShNo = 512;
        constexpr int kRtrNo = 256;
        auto w1_raw = make_q8_weights(kNi, kShNo, rng, 0.08f);
        auto w2_raw = make_q8_weights(kNi, kShNo, rng, 0.08f);
        std::uniform_real_distribution<float> rdist(-0.08f, 0.08f);
        std::vector<float> rtr_w_f32(size_t(kRtrNo) * size_t(kNi));
        for (float& v : rtr_w_f32) v = rdist(rng);
        auto rtr_w_bf16 = to_bf16_vec(rtr_w_f32);

        auto x_f32 = make_unit_rms_x(rows, kNi, 6500u + uint32_t(rows));
        auto x_h = to_f16_clamped(x_f32);

        Buffer d_w1q8(w1_raw.size()), d_w2q8(w2_raw.size());
        d_w1q8.put(w1_raw.data(), w1_raw.size());
        d_w2q8.put(w2_raw.data(), w2_raw.size());
        Buffer d_w1i8(size_t(kShNo) * size_t(kNi)), d_ws1(size_t(kShNo) * sizeof(float));
        Buffer d_w2i8(size_t(kShNo) * size_t(kNi)), d_ws2(size_t(kShNo) * sizeof(float));
        run_dq_i8_row_q8(d_w1q8.ptr, d_w1i8.ptr, d_ws1.ptr, kNi, kShNo, s);
        run_dq_i8_row_q8(d_w2q8.ptr, d_w2i8.ptr, d_ws2.ptr, kNi, kShNo, s);

        const size_t rtr_wb = rtr_w_bf16.size() * sizeof(uint16_t);
        Buffer d_rtr_w(rtr_wb);
        d_rtr_w.put(rtr_w_bf16.data(), rtr_wb);
        const size_t xhb = x_h.size() * sizeof(uint16_t);
        Buffer d_xh(xhb);
        d_xh.put(x_h.data(), xhb);
        Buffer d_xi8(size_t(rows) * size_t(kNi)), d_xs(size_t(rows) * sizeof(float));
        run_half_to_i8_row(d_xh.ptr, d_xi8.ptr, d_xs.ptr, rows, kNi, s);

        const size_t sh_elems = size_t(rows) * size_t(kShNo);
        const size_t rtr_elems = size_t(rows) * size_t(kRtrNo);
        Buffer d_ref1(sh_elems * sizeof(float));
        Buffer d_ref2(sh_elems * sizeof(float));
        Buffer d_ref_rtr(rtr_elems * sizeof(float));
        run_prod_gemm_i8_row(d_xi8.ptr, d_w1i8.ptr, d_xs.ptr, d_ws1.ptr, d_ref1.as<float>(), rows, kShNo, kNi, s);
        run_prod_gemm_i8_row(d_xi8.ptr, d_w2i8.ptr, d_xs.ptr, d_ws2.ptr, d_ref2.as<float>(), rows, kShNo, kNi, s);
        expect(p::metal_a10_1pass_bf16_mul_f16(d_rtr_w.ptr, d_xh.ptr, d_ref_rtr.as<float>(), kNi, kRtrNo, rows, s),
               "serial ref router failed");

        Buffer d_par1(sh_elems * sizeof(float));
        Buffer d_par2(sh_elems * sizeof(float));
        Buffer d_par_rtr(rtr_elems * sizeof(float));
        {
            g::metal::ParallelScope par(s, true);
            expect(p::metal_a10_1pass_bf16_mul_f16(d_rtr_w.ptr, d_xh.ptr, d_par_rtr.as<float>(), kNi, kRtrNo, rows, s),
                   "parallel router failed");
            expect(p::metal_a10_1pass_i8_mul_pair(d_xi8.ptr, d_xs.ptr, d_w1i8.ptr, d_ws1.ptr,
                                                  d_w2i8.ptr, d_ws2.ptr, d_par1.as<float>(), d_par2.as<float>(),
                                                  rows, kShNo, kShNo, kNi, s),
                   "parallel sh_gu pair failed");
        }
        ck(g::stream_synchronize(s));

        const std::vector<float> r1 = d_ref1.read<float>(sh_elems);
        const std::vector<float> p1 = d_par1.read<float>(sh_elems);
        const std::vector<float> r2 = d_ref2.read<float>(sh_elems);
        const std::vector<float> p2 = d_par2.read<float>(sh_elems);
        const std::vector<float> rr = d_ref_rtr.read<float>(rtr_elems);
        const std::vector<float> pr = d_par_rtr.read<float>(rtr_elems);

        const ErrStats s1 = eval_vec(p1, r1);
        const ErrStats s2 = eval_vec(p2, r2);
        const ErrStats sr = eval_vec(pr, rr);
        expect(s1.nan_inf == 0 && s1.max_abs <= 1e-4, "2C paired y1 mismatch");
        expect(s2.nan_inf == 0 && s2.max_abs <= 1e-4, "2C paired y2 mismatch");
        expect(sr.nan_inf == 0 && sr.max_abs == 0.0, "ParallelScope router vs serial mismatch");
    }

    std::printf("[PASS] 2C 1-pass INT8 ksg4/ksg2 (13 Qwen4 shapes + paired + ParallelScope)\n");
}

void test_prepare_pair_xcache_safety_regression(g::Stream s) {
    // Regression test verifying metal_dense_i8_prepare_pair_for_parallel():
    //   1. Never leaves DenseI8XCache::prequant_pending armed after pre-quantizing xh (epoch == 0).
    //   2. Overwriting the same xh device buffer with distinct input B (even without calling
    //      dense_i8_clear_prequant_for_x) NEVER causes a stale DenseI8XCache hit in a subsequent
    //      Mmq::mul(..., xh) when epoch == 0 (or after epoch changes via DenseI8EpochScope).
    //   3. Within the SAME non-zero epoch, Mmq::mul reuses the cached x_i8 cleanly and matches input A.
    struct ScopedI8Overrides {
        ScopedI8Overrides() {
            md::set_prefill_a10_for_test(/*master=*/1, /*dense=*/1);
            md::metal_dense_i8_wcache_set_override(1);
            p::set_dense_i8_x_cache_enabled(true);
            p::invalidate_dense_i8_x_cache();
        }
        ~ScopedI8Overrides() {
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_set_override(-1);
            md::set_prefill_a10_for_test(-1, -1);
            p::invalidate_dense_i8_x_cache();
        }
    } ov;

    constexpr int kRows = 128;
    constexpr int kEmbd = 2048;
    constexpr int kNo = 256;

    std::mt19937 rng(8001);
    auto w1_raw = make_q8_weights(kEmbd, kNo, rng, 0.08f);
    auto w2_raw = make_q8_weights(kEmbd, kNo, rng, 0.08f);
    auto w_next_raw = make_q8_weights(kEmbd, kNo, rng, 0.08f);

    Buffer d_w1(w1_raw.size()), d_w2(w2_raw.size()), d_w_next(w_next_raw.size());
    d_w1.put(w1_raw.data(), w1_raw.size());
    d_w2.put(w2_raw.data(), w2_raw.size());
    d_w_next.put(w_next_raw.data(), w_next_raw.size());

    auto x_a_f32 = make_unit_rms_x(kRows, kEmbd, 8101u);
    auto x_b_f32 = make_unit_rms_x(kRows, kEmbd, 8202u);
    // Flip sign + rescale input B so stale A vs fresh B is unmistakable (cos ~ -1 if stale).
    for (float& v : x_b_f32) v = -1.75f * v;
    const auto x_a_h = to_f16_clamped(x_a_f32);
    const auto x_b_h = to_f16_clamped(x_b_f32);
    const auto x_a_rt = f16_to_f32(x_a_h);
    const auto x_b_rt = f16_to_f32(x_b_h);

    const size_t xh_bytes = x_a_h.size() * sizeof(uint16_t);
    Buffer d_xh(xh_bytes);
    d_xh.put(x_a_h.data(), xh_bytes);

    // Step 1: Prepare paired INT8 on d_xh with input A under epoch == 0 (unheld xh buffer).
    md::PreparedDenseI8Pair prep{};
    md::DqStoreLease lease;
    const bool prep_ok = md::metal_dense_i8_prepare_pair_for_parallel(
        d_w1.ptr, d_w2.ptr, /*type=*/8, kNo, kNo, kEmbd,
        d_xh.ptr, /*x_is_f32=*/false, kRows, s, prep, lease);
    if (prep_ok) {
        Buffer d_g(size_t(kRows) * size_t(kNo) * sizeof(float));
        Buffer d_u(size_t(kRows) * size_t(kNo) * sizeof(float));
        expect(p::metal_a10_1pass_i8_mul_pair(
                   prep.x_i8, prep.xs, prep.w1_i8, prep.ws1, prep.w2_i8, prep.ws2,
                   d_g.as<float>(), d_u.as<float>(), kRows, kNo, kNo, kEmbd, s),
               "xcache regression: 1-pass pair dispatch failed");
    }
    lease.reset();
    ck(g::stream_synchronize(s));

    // Step 2: Overwrite the EXACT SAME device pointer d_xh with input B (no explicit xcache clear).
    d_xh.put(x_b_h.data(), xh_bytes);

    // Step 3: Subsequent Mmq::mul on d_xh (epoch == 0) MUST NOT hit stale input A!
    p::Mmq mmq;
    Buffer d_y_b(size_t(kRows) * size_t(kNo) * sizeof(float));
    mmq.mul(d_w_next.ptr, /*type=*/8, kNo, kEmbd, 0, 1, d_xh.ptr, nullptr, nullptr, kRows, kRows,
            d_y_b.as<float>(), kNo, s);
    ck(g::stream_synchronize(s));

    const auto ref_a = cpu_ref_q8_gemm(w_next_raw.data(), kEmbd, kNo, x_a_rt, kRows);
    const auto ref_b = cpu_ref_q8_gemm(w_next_raw.data(), kEmbd, kNo, x_b_rt, kRows);
    const std::vector<float> y_b = d_y_b.read<float>(size_t(kRows) * size_t(kNo));
    const ErrStats st_b = eval_vec(y_b, ref_b);
    const ErrStats st_a = eval_vec(y_b, ref_a);
    expect(st_b.nan_inf == 0 && st_b.cos_sim >= 0.998 && st_b.rel_l2 <= 0.08,
           "xcache regression (epoch=0): Mmq::mul(d_xh) did NOT match fresh input B");
    expect(st_a.cos_sim < 0.5,
           "xcache regression (epoch=0): Mmq::mul(d_xh) contaminated by stale input A");

    // Step 4: Same-epoch cache hit + cross-epoch safety:
    //   - First prepare under epoch 101 populates DenseI8XCache (input B).
    //   - Second prepare under the SAME epoch 101 MUST hit DenseI8XCache (+1 hit) without clobbering it.
    //   - Overwrite d_xh with input A and call Mmq::mul under epoch 102; must match input A (zero leak).
    uint64_t same_epoch_hit_delta = 0;
    {
        p::DenseI8EpochScope ep1(101);
        md::PreparedDenseI8Pair prep_ep1{};
        md::DqStoreLease lease_ep1;
        const bool ok1 = md::metal_dense_i8_prepare_pair_for_parallel(
            d_w1.ptr, d_w2.ptr, /*type=*/8, kNo, kNo, kEmbd,
            d_xh.ptr, /*x_is_f32=*/false, kRows, s, prep_ep1, lease_ep1);
        lease_ep1.reset();
        if (md::metal_dense_i8_wcache_enabled()) {
            expect(ok1, "xcache regression (same-epoch): first prepare under epoch 101 failed");
            const uint64_t hits_before = md::dense_i8_x_cache_hits();
            md::PreparedDenseI8Pair prep_ep2{};
            md::DqStoreLease lease_ep2;
            const bool ok2 = md::metal_dense_i8_prepare_pair_for_parallel(
                d_w1.ptr, d_w2.ptr, /*type=*/8, kNo, kNo, kEmbd,
                d_xh.ptr, /*x_is_f32=*/false, kRows, s, prep_ep2, lease_ep2);
            expect(ok2, "xcache regression (same-epoch): second prepare under epoch 101 failed");
            same_epoch_hit_delta = md::dense_i8_x_cache_hits() - hits_before;
            expect(same_epoch_hit_delta == 1,
                   "xcache regression (same-epoch): second prepare under same epoch did NOT hit DenseI8XCache");
            lease_ep2.reset();
        }
        ck(g::stream_synchronize(s));
    }
    d_xh.put(x_a_h.data(), xh_bytes);
    Buffer d_y_a(size_t(kRows) * size_t(kNo) * sizeof(float));
    {
        p::DenseI8EpochScope ep2(102);
        mmq.mul(d_w_next.ptr, /*type=*/8, kNo, kEmbd, 0, 1, d_xh.ptr, nullptr, nullptr, kRows, kRows,
                d_y_a.as<float>(), kNo, s);
        ck(g::stream_synchronize(s));
    }
    const std::vector<float> y_a = d_y_a.read<float>(size_t(kRows) * size_t(kNo));
    const ErrStats st_a2 = eval_vec(y_a, ref_a);
    const ErrStats st_b2 = eval_vec(y_a, ref_b);
    expect(st_a2.nan_inf == 0 && st_a2.cos_sim >= 0.998 && st_a2.rel_l2 <= 0.08,
           "xcache regression (cross-epoch): Mmq::mul(d_xh) did NOT match fresh input A");
    expect(st_b2.cos_sim < 0.5,
           "xcache regression (cross-epoch): Mmq::mul(d_xh) contaminated by stale input B");

    std::printf("[PASS] prepare_pair_for_parallel xcache & cross-epoch safety "
                "(cos_B=%.6f, cos_A=%.6f, prep_ok=%d, same_epoch_hits=+%llu)\n",
                st_b.cos_sim, st_a2.cos_sim, prep_ok ? 1 : 0,
                static_cast<unsigned long long>(same_epoch_hit_delta));
}

}  // namespace

int main() {
    g::metal::set_optimize(true);
    test_policy_and_zero_scratch();

    if (!md::hw_topo().is_apple10 || md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("poly_a10_1pass_fuse_parity: non-Apple10/non-MPP host; GPU kernel parity skipped\n");
        std::printf("poly_a10_1pass_fuse_parity: ALL PASSED\n");
        return 0;
    }

    ScopedAutotuneOverride at_on(1);
    Scoped1PassOverride ov_on(1);
    expect(p::metal_a10_1pass_fuse_enabled(), "metal_a10_1pass_fuse_enabled() must be true on Apple10 with override=1");

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    test_2a_q8k8_lossless(s);
    test_2b_bf16_and_f32_small_n(s);
    test_2c_i8_single_pair_and_parallel(s);
    test_prepare_pair_xcache_safety_regression(s);
    ck(g::stream_destroy(s));

    std::printf("poly_a10_1pass_fuse_parity: ALL PASSED\n");
    return 0;
}
