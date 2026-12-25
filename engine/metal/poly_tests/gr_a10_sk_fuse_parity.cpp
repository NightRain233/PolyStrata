// metal/poly_tests/gr_a10_sk_fuse_parity.cpp - Standalone unit parity, fall-through,
// extreme-value, 3x Metal ICB Graph capture/replay, policy checks, and DRAM-cold (>= 420 MiB)
// micro-benchmark for opt-in Apple10 atomic-free Split-K (sk=8) GR (STRATA_METAL_GR_A10_SK_FUSE=1).
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/gr_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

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
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

struct ScopedPlanarPackReg {
    const void* ptr = nullptr;
    size_t bytes = 0;
    ScopedPlanarPackReg() = default;
    ScopedPlanarPackReg(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        attach(p_dev, b, fmt, n_in, n_out);
    }
    void attach(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        release();
        if (p_dev && b) {
            p::metal_planar_pack_register(p_dev, b, fmt, n_in, n_out);
            ptr = p_dev;
            bytes = b;
        }
    }
    void release() {
        if (ptr && bytes) {
            p::metal_planar_pack_unregister_range(ptr, bytes);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~ScopedPlanarPackReg() { release(); }
    ScopedPlanarPackReg(const ScopedPlanarPackReg&) = delete;
    ScopedPlanarPackReg& operator=(const ScopedPlanarPackReg&) = delete;
};

struct UpV5RawArgs {
    const void* w_up = nullptr;
    void* lo_h = nullptr;
    const void* xn_h = nullptr;
    float* out_mixed = nullptr;
    void* out_xh = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(UpV5RawArgs) == 64);

inline double sig64(double x) {
    const double cx = std::clamp(-x, -80.0, 80.0);
    return 1.0 / (1.0 + std::exp(cx));
}

struct L2Err {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool finite = true;
};

L2Err eval_l2_err(const std::vector<float>& got, const std::vector<float>& ref) {
    L2Err r;
    double sq_diff = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            r.finite = false;
            r.max_abs = std::numeric_limits<float>::infinity();
            r.rel_err = std::numeric_limits<float>::infinity();
            return r;
        }
        const double d = double(got[i]) - double(ref[i]);
        sq_diff += d * d;
        sq_ref += double(ref[i]) * double(ref[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(float(d)));
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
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

WeightQ8 make_q8_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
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

WeightQ8 make_q8_weight_from_vec(int n_in, int n_out, const std::vector<float>& src) {
    WeightQ8 w;
    const size_t total = size_t(n_out) * size_t(n_in);
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t rb = q::row_bytes(8, n_in);
    w.raw.resize(size_t(n_out) * rb);
    w.fp32.resize(total);
    std::vector<float> imp(size_t(n_in), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

void run_fp64_gr_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                     const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_inj,
                     const std::vector<float>& w_up, bool apply, bool has_inject, bool separate_inj,
                     int n_embd, int hc, int hc_lr, int rows, float eps,
                     std::vector<float>& r_ref, std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    r_ref = r0;
    inj_ref.assign(size_t(rows) * size_t(hc), 0.0f);
    mix_ref.assign(size_t(rows) * size_t(n_embd), 0.0f);

    std::vector<double> xn(static_cast<size_t>(hc_dim));
    std::vector<double> lo(static_cast<size_t>(hc_lr));

    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            const double gw = apply ? (2.0 * sig64(double(prev_inj[size_t(t) * size_t(hc) + size_t(c)]) / double(hc))) : 0.0;
            const size_t off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double rv = double(r0[off + size_t(d)]);
                if (apply) {
                    rv = std::fma(double(bo[size_t(t) * size_t(n_embd) + size_t(d)]), gw, rv);
                    r_ref[off + size_t(d)] = float(rv);
                }
                ss += rv * rv;
            }
            const double rs = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
            for (int d = 0; d < n_embd; ++d) {
                const double rv = apply ? double(r_ref[off + size_t(d)]) : double(r0[off + size_t(d)]);
                const float x_clamped = std::clamp(float(rv * rs * double(wnorm[size_t(c) * size_t(n_embd) + size_t(d)])),
                                                   -65504.0f, 65504.0f);
                xn[size_t(c) * size_t(n_embd) + size_t(d)] = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(x_clamped)));
            }
        }

        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
            const double v = dot / double(hc);
            const float lo_clamped = std::clamp(float(v * sig64(v)), -65504.0f, 65504.0f);
            lo[size_t(r)] = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(lo_clamped)));
        }

        if (has_inject) {
            for (int j = 0; j < hc; ++j) {
                double dot = 0.0;
                const float* wr = separate_inj
                                      ? (w_inj.data() + size_t(j) * size_t(hc_dim))
                                      : (w_down.data() + size_t(hc_lr + j) * size_t(hc_dim));
                for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
                inj_ref[size_t(t) * size_t(hc) + size_t(j)] = float(dot);
            }
        }

        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const float* wu = w_up.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                double g_val = 0.0;
                for (int r = 0; r < hc_lr; ++r) g_val += double(wu[r]) * lo[size_t(r)];
                acc += xn[size_t(c) * size_t(n_embd) + size_t(d)] * sig64(g_val);
            }
            mix_ref[size_t(t) * size_t(n_embd) + size_t(d)] = float(acc / double(hc));
        }
    }
}

void run_fp64_down_up_ref(const std::vector<float>& xn_q,
                          const std::vector<float>& w_down, const std::vector<float>& w_inj,
                          const std::vector<float>& w_up,
                          bool has_inject, bool separate_inj,
                          int n_embd, int hc, int hc_lr, int rows,
                          std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    inj_ref.assign(size_t(rows) * size_t(hc), 0.0f);
    mix_ref.assign(size_t(rows) * size_t(n_embd), 0.0f);
    std::vector<double> lo(static_cast<size_t>(hc_lr));

    for (int t = 0; t < rows; ++t) {
        const float* xrow = xn_q.data() + size_t(t) * size_t(hc_dim);
        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * double(xrow[i]);
            const double v = dot / double(hc);
            const float lo_clamped = std::clamp(float(v * sig64(v)), -65504.0f, 65504.0f);
            lo[size_t(r)] = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(lo_clamped)));
        }
        if (has_inject) {
            for (int j = 0; j < hc; ++j) {
                double dot = 0.0;
                const float* wr = separate_inj
                                      ? (w_inj.data() + size_t(j) * size_t(hc_dim))
                                      : (w_down.data() + size_t(hc_lr + j) * size_t(hc_dim));
                for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * double(xrow[i]);
                inj_ref[size_t(t) * size_t(hc) + size_t(j)] = float(dot);
            }
        }
        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const float* wu = w_up.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                double g_val = 0.0;
                for (int r = 0; r < hc_lr; ++r) g_val += double(wu[r]) * lo[size_t(r)];
                acc += double(xrow[size_t(c) * size_t(n_embd) + size_t(d)]) * sig64(g_val);
            }
            mix_ref[size_t(t) * size_t(n_embd) + size_t(d)] = float(acc / double(hc));
        }
    }
}

void dispatch_up_v5_k8_raw(const void* w_up, void* lo_h, const void* xn_h,
                           float* out_mixed, void* out_xh,
                           int n_embd, int hc_lr, int rows, g::Stream s) {
    const uint64_t up_rb = q::row_bytes(8, hc_lr);
    const int hc_dim = 4 * n_embd;
    const size_t up_b = size_t(up_rb) * size_t(hc_dim);
    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t xh_b = out_xh ? (2ULL * size_t(rows) * size_t(n_embd)) : 0ULL;

    UpV5RawArgs au{};
    au.w_up = w_up;
    au.lo_h = lo_h;
    au.xn_h = xn_h;
    au.out_mixed = out_mixed;
    au.out_xh = out_xh;
    au.row_bytes = up_rb;
    au.n_embd = n_embd;
    au.hc_lr = hc_lr;
    au.rows = rows;

    const void* ptrs[5]{};
    g::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nres = 0;
    ptrs[nres] = w_up;      modes[nres] = g::metal::Access::R; sizes[nres++] = up_b;
    ptrs[nres] = lo_h;      modes[nres] = g::metal::Access::R; sizes[nres++] = lo_b;
    ptrs[nres] = xn_h;      modes[nres] = g::metal::Access::R; sizes[nres++] = xn_b;
    ptrs[nres] = out_mixed; modes[nres] = g::metal::Access::W; sizes[nres++] = out_b;
    if (out_xh) {
        ptrs[nres] = out_xh; modes[nres] = g::metal::Access::W; sizes[nres++] = xh_b;
    }
    md::dispatch("poly_gr_a10", md::gr_a10_source(), "poly_a10_gr_up_v5_q8_k8", au, s,
                 {uint32_t((n_embd + 15) / 16), 1u, 1u}, 256u,
                 {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

int check_compile_simt_source() {
    const auto& simt_src = md::gr_a10_simt_source();
    struct SimtCheck {
        const char* name;
        bool fast_math;
    };
    static constexpr SimtCheck kChecks[] = {
        {"poly_a10_gr_norm_write_h_a0", false},
        {"poly_a10_gr_down_inj_simt_k8_ksg4_r4", true},
    };
    int bad = 0;
    for (const auto& c : kChecks) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gr_a10_simt", simt_src.c_str(), c.name, err, c.fast_math);
        if (!pso) {
            std::printf("FAIL compile SIMT %s (fm=%d): %s\n", c.name, int(c.fast_math), err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: gr_a10_simt_source() compiled cleanly (0 MPP token leaks)\n");
    }
    return bad;
}

int check_compile_sk_fuse_pipelines() {
    const auto& src = md::gr_a10_source();
    static constexpr const char* kNames[] = {
        "poly_a10_gr_down_inj_sk8_part_k8",
        "poly_a10_gr_up_v5_reduce_sk8_k8",
    };
    int bad = 0;
    for (const char* name : kNames) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gr_a10", src.c_str(), name, err, /*fast_math=*/true);
        if (!pso) {
            std::printf("FAIL compile %s: %s\n", name, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: 2/2 SK8_FUSE MPP pipelines compiled (poly_gr_a10, fast_math=true)\n");
    }
    return bad;
}

int check_policy_and_guards(bool is_a10, g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Tier-aware env/default check + autotune=0 rollback
    p::metal_gr_a10_set_sk_fuse_override(-1);
    const int env_sk = md::parse_optional_bool_env("STRATA_METAL_GR_A10_SK_FUSE");
    const bool env_expect = (env_sk >= 0) ? (env_sk != 0) : md::metal_tier_defaults_now().gr_a10_sk_fuse;
    expect(md::gr_a10_sk_fuse_flag_on() == env_expect, "default flag must match STRATA_METAL_GR_A10_SK_FUSE or tier default");
    if (env_sk < 0) {
        md::set_metal_autotune_override_for_test(0);
        expect(!md::gr_a10_sk_fuse_flag_on(), "autotune=0 must roll SK_FUSE flag back to OFF");
        expect(!p::metal_gr_a10_sk_fuse_enabled(), "autotune=0 must keep metal_gr_a10_sk_fuse_enabled() == false");
        expect(!md::gr_a10_sk_fuse_ready_probed(), "autotune=0 must not probe/compile SK_FUSE pipelines");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!env_expect) {
        expect(!p::metal_gr_a10_sk_fuse_enabled(), "default OFF must keep metal_gr_a10_sk_fuse_enabled() == false");
        expect(!md::gr_a10_sk_fuse_ready_probed(), "default OFF must not probe/compile SK_FUSE pipelines");
    }

    // Override parsing check on all Macs
    p::metal_gr_a10_set_sk_fuse_override(0);
    expect(!md::gr_a10_sk_fuse_flag_on(), "override(0) -> false");
    expect(!p::metal_gr_a10_sk_fuse_enabled(), "override(0) must disable sk_fuse");
    expect(!md::gr_a10_sk_fuse_ready_probed(), "override(0) must not probe/compile SK_FUSE pipelines");
    p::metal_gr_a10_set_sk_fuse_override(1);
    expect(md::gr_a10_sk_fuse_flag_on(), "override(1) -> true");

    if (!is_a10) {
        for (int ov : {0, 1}) {
            p::metal_dense_a10_set_override(1);
            p::metal_gr_a10_set_override(1);
            p::metal_gr_a10_set_sk_fuse_override(ov);
            expect(!p::metal_gr_a10_sk_fuse_enabled(), "non-Apple10 must keep metal_gr_a10_sk_fuse_enabled() == false");
            expect(!md::gr_a10_sk_fuse_ready_probed(), "non-Apple10 must compile 0 SK_FUSE pipelines");
            p::warm_gr_a10_pipelines();
            expect(!md::gr_a10_sk_fuse_ready_probed(), "non-Apple10 warm must compile 0 SK_FUSE pipelines");
            expect(md::gr_a10_scratch_allocated_bytes() == 0, "non-Apple10 must allocate 0 scratch bytes");
        }
        p::metal_gr_a10_set_sk_fuse_override(-1);
        p::metal_gr_a10_set_override(-1);
        p::metal_dense_a10_set_override(-1);
        if (bad == 0) {
            std::printf("PASS non-Apple10 SK_FUSE policy, zero-compile, & zero-VRAM checks\n");
        }
        return bad;
    }

    // Apple10 policy & gating checks (verify zero-compile & zero-VRAM before enabling on eligible shape)
    p::metal_dense_a10_set_override(0);
    p::metal_gr_a10_set_override(-1);
    p::metal_gr_a10_set_sk_fuse_override(1);
    expect(!p::metal_gr_a10_sk_fuse_enabled(), "dense_a10=0 must disable sk_fuse");
    p::warm_gr_a10_pipelines();
    expect(md::gr_a10_scratch_allocated_bytes() == 0, "disabled gr_a10 must allocate 0 bytes");
    expect(!md::gr_a10_sk_fuse_ready_probed(), "dense_a10=0 must not probe/compile SK_FUSE pipelines");

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(0);
    expect(!p::metal_gr_a10_sk_fuse_enabled(), "GR_A10=0 must disable sk_fuse");
    expect(!md::gr_a10_sk_fuse_ready_probed(), "GR_A10=0 must not probe/compile SK_FUSE pipelines");

    p::metal_gr_a10_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_sk_fuse_enabled(), "optimize=false must disable sk_fuse");
    g::metal::set_optimize(true);

    p::metal_gr_a10_set_sk_fuse_override(0);
    expect(!p::metal_gr_a10_sk_fuse_enabled(), "SK_FUSE=0 must keep sk_fuse off");
    expect(!md::gr_a10_sk_fuse_ready_probed(), "SK_FUSE=0 must not probe/compile SK_FUSE pipelines");

    // Fail-closed checks: raw Q8_0 weights, rows=20 (>16), hc_lr=128 (!=256), hc_dim=1024 (1024 % 2048 != 0)
    // plus explicit bit-for-bit fall-through check for rows in {1, 2, 4, 6, 8}!
    {
        std::mt19937 rng(991122u);
        constexpr int hc = 4;
        constexpr float eps = 1e-6f;

        // 1) Raw Q8_0 (not TileQ8_0_K8) at rows=12 with SK_FUSE=1 must cleanly run raw path and match FP64
        {
            constexpr int n_embd = 512, hc_lr = 256, rows = 12, hc_dim = hc * n_embd;
            auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng);
            auto wu = make_q8_weight(hc_lr, hc_dim, rng);
            auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn) v += 1.0f;
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
            Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn), d_r(r0);
            d_wd.put(wd.raw.data(), wd.raw.size());
            d_wu.put(wu.raw.data(), wu.raw.size());
            Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
            Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
            p::metal_gr_a10_set_sk_fuse_override(1);
            void* xh = nullptr;
            const bool ok = p::metal_gr_a10_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                 d_r.as(), nullptr, nullptr, d_wn.as(),
                                                 d_mix.as(), d_inj.as(), &xh,
                                                 n_embd, hc, hc_lr, rows, eps, s, false);
            expect(ok && xh != nullptr, "raw Q8_0 fail-closed fallback must succeed");
            ck(g::stream_synchronize(s));
            std::vector<float> r_ref, inj_ref, mix_ref;
            run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32, false, true, false,
                            n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);
            auto em = eval_l2_err(d_mix.read(mix_ref.size()), mix_ref);
            auto ei = eval_l2_err(d_inj.read(inj_ref.size()), inj_ref);
            expect(em.finite && em.rel_err < 3e-3f && ei.finite && ei.rel_err < 3e-3f,
                   "raw Q8_0 fail-closed fallback parity");
        }

        // 2) TileQ8_0_K8 with rows=20 (>16) and with hc_dim=1024 (1024 % 2048 != 0) must cleanly fall back
        {
            constexpr int n_embd = 256, hc_lr = 256, hc_dim = hc * n_embd;
            auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng);
            auto wu = make_q8_weight(hc_lr, hc_dim, rng);
            auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn) v += 1.0f;
            Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn);
            d_wd.put(wd.raw.data(), wd.raw.size());
            d_wu.put(wu.raw.data(), wu.raw.size());
            p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
            p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
            ck(g::stream_synchronize(s));
            ScopedPlanarPackReg reg_d(d_wd.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
            ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

            for (int rows : {12, 20}) {
                auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
                Buffer d_r(r0);
                Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
                Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
                p::metal_gr_a10_set_sk_fuse_override(1);
                void* xh = nullptr;
                const bool ok = p::metal_gr_a10_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                     d_r.as(), nullptr, nullptr, d_wn.as(),
                                                     d_mix.as(), d_inj.as(), &xh,
                                                     n_embd, hc, hc_lr, rows, eps, s, false);
                expect(ok && xh != nullptr, "K8 ineligible shape fail-closed fallback must succeed");
                ck(g::stream_synchronize(s));
                std::vector<float> r_ref, inj_ref, mix_ref;
                run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32, false, true, false,
                                n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);
                auto em = eval_l2_err(d_mix.read(mix_ref.size()), mix_ref);
                auto ei = eval_l2_err(d_inj.read(inj_ref.size()), inj_ref);
                expect(em.finite && em.rel_err < 3e-3f && ei.finite && ei.rel_err < 3e-3f,
                       "K8 ineligible shape fail-closed fallback parity");
            }
        }

        // 3) hc_lr=128 (!=256) raw Q8_0 with SK_FUSE=1 must cleanly fall back and match FP64
        {
            constexpr int n_embd = 512, hc_lr = 128, rows = 12, hc_dim = hc * n_embd;
            auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng);
            auto wu = make_q8_weight(hc_lr, hc_dim, rng);
            auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn) v += 1.0f;
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
            Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn), d_r(r0);
            d_wd.put(wd.raw.data(), wd.raw.size());
            d_wu.put(wu.raw.data(), wu.raw.size());
            Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
            Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
            p::metal_gr_a10_set_sk_fuse_override(1);
            void* xh = nullptr;
            const bool ok = p::metal_gr_a10_read(8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                 d_r.as(), nullptr, nullptr, d_wn.as(),
                                                 d_mix.as(), d_inj.as(), &xh,
                                                 n_embd, hc, hc_lr, rows, eps, s, false);
            expect(ok && xh != nullptr, "hc_lr=128 fail-closed fallback must succeed");
            ck(g::stream_synchronize(s));
            std::vector<float> r_ref, inj_ref, mix_ref;
            run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32, false, true, false,
                            n_embd, hc, hc_lr, rows, eps, r_ref, inj_ref, mix_ref);
            auto em = eval_l2_err(d_mix.read(mix_ref.size()), mix_ref);
            auto ei = eval_l2_err(d_inj.read(inj_ref.size()), inj_ref);
            expect(em.finite && em.rel_err < 3e-3f && ei.finite && ei.rel_err < 3e-3f,
                   "hc_lr=128 fail-closed fallback parity");
        }

        // 4) Explicit fall-through bit-for-bit check for rows in {1, 2, 4, 6, 8}:
        //    metal_gr_a10_read() with SK_FUSE=1 MUST stay 100% bitwise identical to SK_FUSE=0!
        {
            constexpr int n_embd = 2048, hc_lr = 256, hc_dim = hc * n_embd;
            auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
            auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
            auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
            for (float& v : wn) v += 1.0f;
            Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn);
            d_wd.put(wd.raw.data(), wd.raw.size());
            d_wu.put(wu.raw.data(), wu.raw.size());
            p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
            p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
            ck(g::stream_synchronize(s));
            ScopedPlanarPackReg reg_d(d_wd.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
            ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

            p::metal_gr_a10_set_down_inj_simt_k8_override(1);
            for (int rows : {1, 2, 4, 6, 8}) {
                const size_t r_n = size_t(rows) * size_t(hc_dim);
                const size_t m_n = size_t(rows) * size_t(n_embd);
                const size_t i_n = size_t(rows) * size_t(hc);
                auto r0 = rand_vec(r_n, rng, 0.9f);
                auto bo = rand_vec(m_n, rng, 0.5f);
                auto pinj = rand_vec(i_n, rng, 1.2f);
                Buffer d_bo(bo), d_pinj(pinj);

                for (bool apply : {false, true}) {
                    Buffer d_r0(r0), d_r1(r0);
                    Buffer d_m0(m_n * sizeof(float)), d_m1(m_n * sizeof(float));
                    Buffer d_i0(i_n * sizeof(float)), d_i1(i_n * sizeof(float));
                    ck(g::memset_async(d_m0.ptr, 0xFF, m_n * sizeof(float), s));
                    ck(g::memset_async(d_m1.ptr, 0xFF, m_n * sizeof(float), s));
                    ck(g::memset_async(d_i0.ptr, 0xFF, i_n * sizeof(float), s));
                    ck(g::memset_async(d_i1.ptr, 0xFF, i_n * sizeof(float), s));

                    void* xh0 = nullptr;
                    void* xh1 = nullptr;
                    p::metal_gr_a10_set_sk_fuse_override(0);
                    const bool ok0 = p::metal_gr_a10_read(
                        8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                        d_r0.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_m0.as(), d_i0.as(), &xh0, n_embd, hc, hc_lr, rows, eps, s, false);
                    ck(g::stream_synchronize(s));
                    std::vector<uint16_t> xh0_v(m_n);
                    if (ok0 && xh0) {
                        ck(g::memcpy_sync(xh0_v.data(), xh0, m_n * sizeof(uint16_t), g::kDeviceToHost));
                    }

                    p::metal_gr_a10_set_sk_fuse_override(1);
                    const bool ok1 = p::metal_gr_a10_read(
                        8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                        d_r1.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_m1.as(), d_i1.as(), &xh1, n_embd, hc, hc_lr, rows, eps, s, false);
                    ck(g::stream_synchronize(s));
                    std::vector<uint16_t> xh1_v(m_n);
                    if (ok1 && xh1) {
                        ck(g::memcpy_sync(xh1_v.data(), xh1, m_n * sizeof(uint16_t), g::kDeviceToHost));
                    }

                    auto rv0 = d_r0.read(r_n), rv1 = d_r1.read(r_n);
                    auto mv0 = d_m0.read(m_n), mv1 = d_m1.read(m_n);
                    auto iv0 = d_i0.read(i_n), iv1 = d_i1.read(i_n);
                    if (!ok0 || !ok1 || !xh0 || !xh1 ||
                        std::memcmp(rv0.data(), rv1.data(), r_n * sizeof(float)) != 0 ||
                        std::memcmp(mv0.data(), mv1.data(), m_n * sizeof(float)) != 0 ||
                        std::memcmp(iv0.data(), iv1.data(), i_n * sizeof(float)) != 0 ||
                        std::memcmp(xh0_v.data(), xh1_v.data(), m_n * sizeof(uint16_t)) != 0) {
                        std::printf("FAIL rows<=8 fall-through not bitwise identical (rows=%d apply=%d)\n",
                                    rows, int(apply));
                        ++bad;
                    }
                }
            }
            p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
        }

        // All ineligible / rows<=8 calls above must not have triggered lazy SK_FUSE PSO compilation!
        expect(!md::gr_a10_sk_fuse_ready_probed(),
               "ineligible / raw Q8_0 / rows<=8 calls must not probe/compile SK_FUSE pipelines");
    }

    // Finally verify SK_FUSE=1 enables & compiles SK_FUSE pipelines on Apple10.
    p::metal_gr_a10_set_sk_fuse_override(1);
    expect(p::metal_gr_a10_sk_fuse_enabled(), "SK_FUSE=1 must enable sk_fuse on Apple10");
    expect(md::gr_a10_sk_fuse_ready_probed(), "SK_FUSE=1 on Apple10 must probe SK_FUSE pipelines");

    p::metal_gr_a10_set_sk_fuse_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 SK_FUSE policy, zero-compile guards, fail-closed fallbacks, and rows<=8 bit-for-bit fall-through\n");
    }
    return bad;
}

// Direct raw kernel parity across rows in {1, 2, 3, 4, 6, 8, 9, 10, 12, 16},
// separate vs contiguous w_inj, need_inj in {false, true}, out_xh in {nullptr, non-null}.
int test_sk8_fuse_raw_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr float kRelTol = 3e-3f;
    std::mt19937 rng(246810u);

    for (int n_embd : {512, 2048}) {
        const int hc_dim = hc * n_embd;
        auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
        auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

        Buffer d_wd_m(wd_merged.raw.size()), d_wd_o(wd_only.raw.size());
        Buffer d_wi(wi_sep.raw.size()), d_wu(wu.raw.size());
        d_wd_m.put(wd_merged.raw.data(), wd_merged.raw.size());
        d_wd_o.put(wd_only.raw.data(), wd_only.raw.size());
        d_wi.put(wi_sep.raw.data(), wi_sep.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());

        p::repack_q8_0_to_k8_inplace_gpu(d_wd_m.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_o.ptr, hc_dim, hc_lr, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wi.ptr, hc_dim, hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        // Max down_part size: 8 * 16 * 260 * 4 = 133,120 B
        Buffer d_part(8ULL * 16ULL * 260ULL * sizeof(float));

        for (int rows : {1, 2, 3, 4, 6, 8, 9, 10, 12, 16}) {
            auto xn_f = rand_vec(size_t(rows) * size_t(hc_dim), rng, 1.0f);
            std::vector<uint16_t> xn_u16(xn_f.size());
            std::vector<float> xn_q(xn_f.size());
            for (size_t i = 0; i < xn_f.size(); ++i) {
                xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
                xn_q[i] = ggml_fp16_to_fp32(xn_u16[i]);
            }
            Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
            d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));

            const size_t mix_n = size_t(rows) * size_t(n_embd);
            const size_t inj_n = size_t(rows) * size_t(hc);
            Buffer d_mix(mix_n * sizeof(float));
            Buffer d_inj(inj_n * sizeof(float));
            Buffer d_xh(mix_n * sizeof(uint16_t));

            for (bool sep_inj : {false, true}) {
                for (bool need_inj : {false, true}) {
                    if (sep_inj && !need_inj) continue;
                    std::vector<float> inj_ref, mix_ref;
                    run_fp64_down_up_ref(xn_q,
                                         sep_inj ? wd_only.fp32 : wd_merged.fp32,
                                         sep_inj ? wi_sep.fp32 : std::vector<float>{},
                                         wu.fp32, need_inj, sep_inj,
                                         n_embd, hc, hc_lr, rows, inj_ref, mix_ref);

                    const bool with_xh = ((rows + int(sep_inj) + int(need_inj)) & 1) != 0;
                    ck(g::memset_async(d_part.ptr, 0xFF, 8ULL * 16ULL * 260ULL * sizeof(float), s));
                    ck(g::memset_async(d_mix.ptr, 0xFF, mix_n * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xA5, inj_n * sizeof(float), s));
                    ck(g::memset_async(d_xh.ptr, 0xFF, mix_n * sizeof(uint16_t), s));

                    md::gr_a10_sk8_fuse_raw(
                        sep_inj ? d_wd_o.ptr : d_wd_m.ptr,
                        sep_inj ? d_wi.ptr : nullptr,
                        need_inj,
                        d_wu.ptr,
                        d_xnh.ptr,
                        d_part.ptr,
                        d_mix.as(),
                        need_inj ? d_inj.as() : nullptr,
                        with_xh ? d_xh.ptr : nullptr,
                        n_embd, hc, hc_lr, rows, s);
                    ck(g::stream_synchronize(s));

                    auto got_mix = d_mix.read(mix_n);
                    auto em = eval_l2_err(got_mix, mix_ref);
                    if (!em.finite || em.rel_err >= kRelTol) {
                        std::printf("FAIL raw ne=%d rows=%d sep=%d inj=%d xh=%d mix: finite=%d max=%g rel=%.3e\n",
                                    n_embd, rows, int(sep_inj), int(need_inj), int(with_xh),
                                    int(em.finite), em.max_abs, em.rel_err);
                        ++bad;
                    }
                    if (need_inj) {
                        auto got_inj = d_inj.read(inj_n);
                        auto ei = eval_l2_err(got_inj, inj_ref);
                        if (!ei.finite || ei.rel_err >= kRelTol) {
                            std::printf("FAIL raw ne=%d rows=%d sep=%d inj: finite=%d max=%g rel=%.3e\n",
                                        n_embd, rows, int(sep_inj), int(ei.finite), ei.max_abs, ei.rel_err);
                            ++bad;
                        }
                    } else {
                        auto got_inj_b = d_inj.read<uint8_t>(inj_n * sizeof(float));
                        for (uint8_t b : got_inj_b) {
                            if (b != 0xA5u) {
                                std::printf("FAIL raw ne=%d rows=%d: out_inj modified when need_inj=false\n",
                                            n_embd, rows);
                                ++bad;
                                break;
                            }
                        }
                    }
                    if (with_xh) {
                        auto got_xh = d_xh.read<uint16_t>(mix_n);
                        for (size_t i = 0; i < mix_n; ++i) {
                            const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                            if (got_xh[i] != exp_u16) {
                                std::printf("FAIL raw ne=%d rows=%d: out_xh bit mismatch at %zu (got=0x%04x exp=0x%04x)\n",
                                            n_embd, rows, i, got_xh[i], exp_u16);
                                ++bad;
                                break;
                            }
                        }
                    }
                    ++checks;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS gr_a10_sk8_fuse_raw parity (%d cases: ne=512/2048, rows=1..16, sep+contig, inj=0/1, xh=0/1)\n",
                    checks);
    }
    return bad;
}

// End-to-end metal_gr_a10_read() parity for rows in {9, 10, 12, 16} comparing SK_FUSE=1 against BOTH
// production metal_gr_a10_read() (SK_FUSE=0) AND CPU FP64 reference across:
//   need_inj in {false, true}, separate vs contiguous w_inj, out_xh in {nullptr, non-null},
//   use_cached_part_ss in {false, true}, apply in {false, true}.
int test_sk_fuse_e2e_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr float eps = 1e-6f;
    constexpr float kRelTol = 3e-3f;
    std::mt19937 rng(135791u);

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(1);

    for (int n_embd : {512, 2048}) {
        const int hc_dim = hc * n_embd;
        auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
        auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;

        Buffer d_wd_m(wd_merged.raw.size()), d_wd_o(wd_only.raw.size());
        Buffer d_wi(wi_sep.raw.size()), d_wu(wu.raw.size()), d_wn(wn);
        d_wd_m.put(wd_merged.raw.data(), wd_merged.raw.size());
        d_wd_o.put(wd_only.raw.data(), wd_only.raw.size());
        d_wi.put(wi_sep.raw.data(), wi_sep.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());

        p::repack_q8_0_to_k8_inplace_gpu(d_wd_m.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_o.ptr, hc_dim, hc_lr, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wi.ptr, hc_dim, hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        ScopedPlanarPackReg reg_dm(d_wd_m.ptr, wd_merged.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg reg_do(d_wd_o.ptr, wd_only.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
        ScopedPlanarPackReg reg_wi(d_wi.ptr, wi_sep.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        ScopedPlanarPackReg reg_wu(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        for (int rows : {9, 10, 12, 16}) {
            const size_t r_n = size_t(rows) * size_t(hc_dim);
            const size_t m_n = size_t(rows) * size_t(n_embd);
            const size_t i_n = size_t(rows) * size_t(hc);
            constexpr int n_used = 4;

            auto r0 = rand_vec(r_n, rng, 0.9f);
            auto bo = rand_vec(m_n, rng, 0.5f);
            auto pinj = rand_vec(i_n, rng, 1.2f);
            auto sh_fo = rand_vec(m_n, rng, 0.4f);
            auto sg = rand_vec(size_t(rows), rng, 1.0f);
            auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.3f);
            auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.4f);

            Buffer d_bo(bo), d_pinj(pinj);
            Buffer d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w);

            struct CaseCfg {
                bool apply;
                bool use_cached_ss;
                bool has_inject;
                bool pass_out_inj;
                bool sep_inj;
                bool want_xh;
            };
            static constexpr CaseCfg kCases[] = {
                {false, false, true,  true,  false, true},
                {true,  false, true,  true,  false, false},
                {false, true,  true,  true,  true,  true},
                {true,  false, true,  true,  true,  true},
                {false, false, false, false, false, true},
                {true,  false, true,  false, false, false},  // has_inject=true, out_inj=nullptr -> need_inj=false
            };

            for (size_t ci = 0; ci < std::size(kCases); ++ci) {
                const auto& c = kCases[ci];
                const bool need_inj = c.has_inject && c.pass_out_inj;

                std::vector<float> r_start = r0;
                auto run_one = [&](int sk_ov, std::vector<float>& out_r, std::vector<float>& out_m,
                                   std::vector<float>& out_i, std::vector<uint16_t>& out_xh_v) -> bool {
                    Buffer d_r(r0);
                    Buffer d_mix(m_n * sizeof(float));
                    Buffer d_inj(i_n * sizeof(float));
                    ck(g::memset_async(d_mix.ptr, 0xFF, m_n * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xA5, i_n * sizeof(float), s));

                    if (c.use_cached_ss) {
                        if (!p::metal_gr_a10_moe_combine_gr_write_ss(
                                d_r.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                                nullptr, 0, n_embd, n_used, hc, rows, s)) {
                            return false;
                        }
                        if (sk_ov == 0) {
                            ck(g::stream_synchronize(s));
                            r_start = d_r.read(r_n);
                        }
                    }

                    p::metal_gr_a10_set_sk_fuse_override(sk_ov);
                    void* xh_ptr = nullptr;
                    const bool ok = p::metal_gr_a10_read(
                        8, c.sep_inj ? d_wd_o.ptr : d_wd_m.ptr,
                        c.sep_inj ? 8 : 0, c.sep_inj ? d_wi.ptr : nullptr,
                        c.has_inject,
                        8, d_wu.ptr,
                        d_r.as(),
                        c.apply ? d_bo.as() : nullptr,
                        c.apply ? d_pinj.as() : nullptr,
                        d_wn.as(),
                        d_mix.as(),
                        c.pass_out_inj ? d_inj.as() : nullptr,
                        c.want_xh ? &xh_ptr : nullptr,
                        n_embd, hc, hc_lr, rows, eps, s, c.use_cached_ss);
                    if (!ok || (c.want_xh && xh_ptr == nullptr)) return false;
                    ck(g::stream_synchronize(s));

                    out_r = d_r.read(r_n);
                    out_m = d_mix.read(m_n);
                    out_i = d_inj.read(i_n);
                    if (c.want_xh) {
                        out_xh_v.resize(m_n);
                        ck(g::memcpy_sync(out_xh_v.data(), xh_ptr, m_n * sizeof(uint16_t), g::kDeviceToHost));
                    } else {
                        out_xh_v.clear();
                    }
                    return true;
                };

                std::vector<float> prod_r, prod_m, prod_i;
                std::vector<uint16_t> prod_xh;
                if (!run_one(0, prod_r, prod_m, prod_i, prod_xh)) {
                    std::printf("FAIL e2e prod(SK_FUSE=0) failed ne=%d rows=%d ci=%zu\n", n_embd, rows, ci);
                    ++bad;
                    continue;
                }

                std::vector<float> ref_r, ref_i, ref_m;
                run_fp64_gr_ref(r_start, bo, pinj, wn,
                                c.sep_inj ? wd_only.fp32 : wd_merged.fp32,
                                c.sep_inj ? wi_sep.fp32 : std::vector<float>{},
                                wu.fp32,
                                c.apply, need_inj, c.sep_inj,
                                n_embd, hc, hc_lr, rows, eps, ref_r, ref_i, ref_m);

                std::vector<float> got_r, got_m, got_i;
                std::vector<uint16_t> got_xh;
                if (!run_one(1, got_r, got_m, got_i, got_xh)) {
                    std::printf("FAIL e2e SK_FUSE=1 failed ne=%d rows=%d ci=%zu\n", n_embd, rows, ci);
                    ++bad;
                    continue;
                }

                if (!c.apply && !c.use_cached_ss) {
                    if (std::memcmp(got_r.data(), r0.data(), r_n * sizeof(float)) != 0) {
                        std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu: r_io modified when apply=0\n",
                                    n_embd, rows, ci);
                        ++bad;
                    }
                } else {
                    auto er_ref = eval_l2_err(got_r, ref_r);
                    auto er_prod = eval_l2_err(got_r, prod_r);
                    if (!er_ref.finite || er_ref.max_abs > 1e-4f || er_prod.max_abs > 1e-5f) {
                        std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu r_io: vs_ref=%g vs_prod=%g\n",
                                    n_embd, rows, ci, er_ref.max_abs, er_prod.max_abs);
                        ++bad;
                    }
                }

                auto em_ref = eval_l2_err(got_m, ref_m);
                auto em_prod = eval_l2_err(got_m, prod_m);
                if (!em_ref.finite || em_ref.rel_err >= kRelTol ||
                    !em_prod.finite || em_prod.rel_err >= kRelTol) {
                    std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu mix: vs_ref=%.3e vs_prod=%.3e\n",
                                n_embd, rows, ci, em_ref.rel_err, em_prod.rel_err);
                    ++bad;
                }

                if (need_inj) {
                    auto ei_ref = eval_l2_err(got_i, ref_i);
                    auto ei_prod = eval_l2_err(got_i, prod_i);
                    if (!ei_ref.finite || ei_ref.rel_err >= kRelTol ||
                        !ei_prod.finite || ei_prod.rel_err >= kRelTol) {
                        std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu inj: vs_ref=%.3e vs_prod=%.3e\n",
                                    n_embd, rows, ci, ei_ref.rel_err, ei_prod.rel_err);
                        ++bad;
                    }
                }

                if (c.want_xh) {
                    for (size_t i = 0; i < m_n; ++i) {
                        const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_m[i], -65504.0f, 65504.0f));
                        if (got_xh[i] != exp_u16) {
                            std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu out_xh mismatch at %zu\n",
                                        n_embd, rows, ci, i);
                            ++bad;
                            break;
                        }
                    }
                }

                if (!md::gr_a10_down_arrive_all_zero()) {
                    std::printf("FAIL e2e SK_FUSE=1 ne=%d rows=%d ci=%zu: down_arrive non-zero\n",
                                n_embd, rows, ci);
                    ++bad;
                }
                ++checks;
            }
        }
    }

    p::metal_gr_a10_set_sk_fuse_override(-1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);

    if (bad == 0) {
        std::printf("PASS Apple10 metal_gr_a10_read() SK_FUSE=1 vs prod & FP64 parity (%d cases, rows=9/10/12/16)\n",
                    checks);
    }
    return bad;
}

// Extreme-value test: large positive/negative values saturating sigmoid (±80) and FP16 (±65504),
// plus all-zero row and moderate rows in the same batch. Verifies 0 NaNs, 0 Infs, and FP64 agreement.
int test_sk_fuse_extreme_values(g::Stream s) {
    int bad = 0;
    constexpr int n_embd = 512;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int rows = 12;

    std::mt19937 rng(777888u);

    std::vector<float> wd_src(size_t(hc_lr + hc) * size_t(hc_dim));
    for (int r = 0; r < hc_lr + hc; ++r) {
        const float sign = (r % 3 == 0) ? 1.0f : ((r % 3 == 1) ? -1.0f : 0.0f);
        const float mag = (r % 4 == 0) ? 12.0f : 4.0f;
        for (int k_i = 0; k_i < hc_dim; ++k_i) {
            wd_src[size_t(r) * size_t(hc_dim) + size_t(k_i)] = sign * mag;
        }
    }
    auto wd = make_q8_weight_from_vec(hc_dim, hc_lr + hc, wd_src);

    std::vector<float> wu_src(size_t(hc_dim) * size_t(hc_lr));
    for (int row = 0; row < hc_dim; ++row) {
        const float wv = (row & 1) ? 0.125f : -0.125f;
        for (int r = 0; r < hc_lr; ++r) {
            wu_src[size_t(row) * size_t(hc_lr) + size_t(r)] = wv;
        }
    }
    auto wu = make_q8_weight_from_vec(hc_lr, hc_dim, wu_src);

    Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size());
    d_wd.put(wd.raw.data(), wd.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
    ck(g::stream_synchronize(s));

    std::uniform_real_distribution<float> mod_dist(-0.02f, 0.02f);
    std::vector<uint16_t> xn_u16(size_t(rows) * size_t(hc_dim));
    std::vector<float> xn_q(size_t(rows) * size_t(hc_dim));
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < hc_dim; ++i) {
            float v = 0.0f;
            if (t == 0) v = 8.0f;
            else if (t == 1) v = -8.0f;
            else if (t == 2) v = 0.0f;
            else if (t == 3) v = 32.0f;
            else if (t == 4) v = -32.0f;
            else v = mod_dist(rng);
            const size_t idx = size_t(t) * size_t(hc_dim) + size_t(i);
            xn_u16[idx] = ggml_fp32_to_fp16(v);
            xn_q[idx] = ggml_fp16_to_fp32(xn_u16[idx]);
        }
    }
    Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
    d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));
    Buffer d_part(8ULL * 16ULL * 260ULL * sizeof(float));
    Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
    Buffer d_xh(size_t(rows) * size_t(n_embd) * sizeof(uint16_t));

    std::vector<float> inj_ref, mix_ref;
    run_fp64_down_up_ref(xn_q, wd.fp32, {}, wu.fp32, true, false, n_embd, hc, hc_lr, rows, inj_ref, mix_ref);

    ck(g::memset_async(d_part.ptr, 0xFF, 8ULL * 16ULL * 260ULL * sizeof(float), s));
    ck(g::memset_async(d_mix.ptr, 0xFF, size_t(rows) * size_t(n_embd) * sizeof(float), s));
    ck(g::memset_async(d_inj.ptr, 0xFF, size_t(rows) * size_t(hc) * sizeof(float), s));
    ck(g::memset_async(d_xh.ptr, 0xFF, size_t(rows) * size_t(n_embd) * sizeof(uint16_t), s));

    md::gr_a10_sk8_fuse_raw(d_wd.ptr, nullptr, true, d_wu.ptr,
                            d_xnh.ptr, d_part.ptr, d_mix.as(), d_inj.as(), d_xh.ptr,
                            n_embd, hc, hc_lr, rows, s);
    ck(g::stream_synchronize(s));

    auto got_mix = d_mix.read(mix_ref.size());
    auto got_inj = d_inj.read(inj_ref.size());
    auto got_xh = d_xh.read<uint16_t>(mix_ref.size());
    auto em = eval_l2_err(got_mix, mix_ref);
    auto ei = eval_l2_err(got_inj, inj_ref);
    bool xh_finite = true;
    for (uint16_t h : got_xh) {
        if (!std::isfinite(ggml_fp16_to_fp32(h))) {
            xh_finite = false;
            break;
        }
    }
    bool zero_ok = true;
    for (int d = 0; d < n_embd; ++d) {
        if (got_mix[size_t(2) * size_t(n_embd) + size_t(d)] != 0.0f) {
            zero_ok = false;
            break;
        }
    }
    for (int j = 0; j < hc; ++j) {
        if (got_inj[size_t(2) * size_t(hc) + size_t(j)] != 0.0f) {
            zero_ok = false;
            break;
        }
    }
    if (!em.finite || em.rel_err >= 5e-3f || !ei.finite || ei.rel_err >= 5e-3f || !xh_finite || !zero_ok) {
        std::printf("FAIL extreme: mix(fin=%d rel=%.3e) inj(fin=%d rel=%.3e) xh_fin=%d zero=%d\n",
                    int(em.finite), em.rel_err, int(ei.finite), ei.rel_err, int(xh_finite), int(zero_ok));
        ++bad;
    }

    if (bad == 0) {
        std::printf("PASS Apple10 SK8_FUSE extreme values (saturating SiLU/FP16 clamp + all-zero row)\n");
    }
    return bad;
}

// 3x Metal ICB Graph capture & bitwise-identical replay for SK_FUSE=1,
// testing both direct apply and cached moe_combine_gr_write_ss -> apply_norm_h chaining.
int test_sk_fuse_icb_replay(g::Stream s, bool with_moe_ss, int rows) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_used = 4;
    constexpr float eps = 1e-6f;

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(1);
    p::metal_gr_a10_set_sk_fuse_override(1);
    p::warm_gr_a10_pipelines();

    std::mt19937 rng(314159u + uint32_t(with_moe_ss) * 101u + uint32_t(rows) * 13u);
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wu0 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
    auto wd1 = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi1 = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu1 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

    Buffer d_wd0(wd0.raw.size()), d_wu0(wu0.raw.size());
    Buffer d_wd1(wd1.raw.size()), d_wi1(wi1.raw.size()), d_wu1(wu1.raw.size());
    d_wd0.put(wd0.raw.data(), wd0.raw.size());
    d_wu0.put(wu0.raw.data(), wu0.raw.size());
    d_wd1.put(wd1.raw.data(), wd1.raw.size());
    d_wi1.put(wi1.raw.data(), wi1.raw.size());
    d_wu1.put(wu1.raw.data(), wu1.raw.size());

    p::repack_q8_0_to_k8_inplace_gpu(d_wd0.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu0.ptr, hc_lr, hc_dim, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd1.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi1.ptr, hc_dim, hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu1.ptr, hc_lr, hc_dim, s);
    ck(g::stream_synchronize(s));

    ScopedPlanarPackReg r0_reg(d_wd0.ptr, wd0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg r1_reg(d_wu0.ptr, wu0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
    ScopedPlanarPackReg r2_reg(d_wd1.ptr, wd1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg r3_reg(d_wi1.ptr, wi1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg r4_reg(d_wu1.ptr, wu1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.25f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;
    Buffer d_wn0(wn0), d_wn1(wn1);

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);

    auto r0 = rand_vec(r_elems, rng, 0.9f);
    auto ao = rand_vec(m_elems, rng, 0.5f);
    auto sh = rand_vec(m_elems, rng, 0.4f);
    auto sg = rand_vec(size_t(rows), rng, 1.0f);
    auto md_v = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.3f);
    auto mw_v = rand_vec(size_t(rows) * size_t(n_used), rng, 0.4f);

    Buffer d_ao(ao), d_sh(sh), d_sg(sg), d_md(md_v), d_mw(mw_v);
    Buffer d_r_dir(r0), d_r_grp(r0);
    Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
    Buffer d_inja_dir(i_elems * sizeof(float)), d_inja_grp(i_elems * sizeof(float));
    Buffer d_injf_dir(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

    void* xh_dir = nullptr;
    void* xh_grp = nullptr;
    auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
        void* x0 = nullptr;
        void* x1 = nullptr;
        bool ok1 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                        dr.as(), nullptr, nullptr, d_wn0.as(),
                                        dmix.as(), dinja.as(), &x0,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok2 = p::metal_gr_a10_read(8, d_wd1.ptr, 8, d_wi1.ptr, true, 8, d_wu1.ptr,
                                        dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                        dmix.as(), dinjf.as(), &x1,
                                        n_embd, hc, hc_lr, rows, eps, s, false);
        bool ok3 = false;
        if (with_moe_ss) {
            bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                dr.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), dinjf.as(),
                nullptr, 0, n_embd, n_used, hc, rows, s);
            ok3 = ok_ss && p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                dr.as(), nullptr, nullptr, d_wn0.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s, true);
        } else {
            ok3 = p::metal_gr_a10_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                       dr.as(), d_sh.as(), dinjf.as(), d_wn0.as(),
                                       dmix.as(), dinja.as(), xh_out,
                                       n_embd, hc, hc_lr, rows, eps, s, false);
        }
        return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
    };

    int bad = 0;
    ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
    if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
        std::printf("FAIL ICB replay (ss=%d rows=%d): eager failed\n", int(with_moe_ss), rows);
        bad = 1;
    } else {
        ck(g::stream_synchronize(s));
        auto eager_r = d_r_dir.read(r_elems);
        auto eager_mix = d_mix_dir.read(m_elems);
        auto eager_inja = d_inja_dir.read(i_elems);
        auto eager_injf = d_injf_dir.read(i_elems);
        std::vector<uint16_t> eager_xh(m_elems);
        ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

        g::Graph gr{};
        ck(g::begin_capture(s));
        const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL ICB replay (ss=%d rows=%d): capture failed\n", int(with_moe_ss), rows);
            bad = 1;
        } else {
            Buffer d_r_zero(with_moe_ss ? r_elems * sizeof(float) : 64);
            Buffer d_sh_zero(with_moe_ss ? m_elems * sizeof(float) : 64);
            Buffer d_sg_zero(with_moe_ss ? size_t(rows) * sizeof(float) : 64);
            Buffer d_md_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float) : 64);
            Buffer d_mw_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * sizeof(float) : 64);
            Buffer d_pinj_zero(with_moe_ss ? i_elems * sizeof(float) : 64);
            if (with_moe_ss) {
                ck(g::memset_async(d_sh_zero.ptr, 0, m_elems * sizeof(float), s));
                ck(g::memset_async(d_sg_zero.ptr, 0, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_md_zero.ptr, 0, size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float), s));
                ck(g::memset_async(d_mw_zero.ptr, 0, size_t(rows) * size_t(n_used) * sizeof(float), s));
                ck(g::memset_async(d_pinj_zero.ptr, 0, i_elems * sizeof(float), s));
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                if (with_moe_ss) {
                    ck(g::memset_async(d_r_zero.ptr, 0, r_elems * sizeof(float), s));
                    if (!p::metal_gr_a10_moe_combine_gr_write_ss(
                            d_r_zero.as(), d_sh_zero.as(), d_sg_zero.as(), d_md_zero.as(), d_mw_zero.as(), d_pinj_zero.as(),
                            nullptr, 0, n_embd, n_used, hc, rows, s)) {
                        std::printf("FAIL ICB replay (ss=1 rows=%d) rep=%d: part_ss clobber failed\n", rows, rep);
                        ++bad;
                    }
                }
                d_r_grp.put(r0.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));

                auto got_r = d_r_grp.read(r_elems);
                auto got_mix = d_mix_grp.read(m_elems);
                auto got_inja = d_inja_grp.read(i_elems);
                auto got_injf = d_injf_grp.read(i_elems);
                std::vector<uint16_t> got_xh(m_elems);
                ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                if (std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL ICB replay (ss=%d rows=%d) rep=%d: not bitwise identical to eager\n",
                                int(with_moe_ss), rows, rep);
                    ++bad;
                }
            }
            if (!md::gr_a10_down_arrive_all_zero()) {
                std::printf("FAIL ICB replay (ss=%d rows=%d): down_arrive non-zero\n", int(with_moe_ss), rows);
                ++bad;
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    p::metal_gr_a10_set_sk_fuse_override(-1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (sk8_fuse, ss=%d, rows=%d, bitwise identical, counters==0)\n",
                    int(with_moe_ss), rows);
    }
    return bad;
}

// DRAM-cold (>= 420 MiB: 200 distinct layers of [260, 8192] + [8192, 256] TileQ8_0_K8 weights = 856.6 MiB)
// A-B-A benchmark timing 81x combined (down_inj + up_gate_mean) for M in {9, 10, 12, 16}.
int run_bench_gr_sk_fuse(g::Stream s, bool is_a10) {
    if (!is_a10) {
        std::printf("SKIP --bench-gr-sk-fuse: requires Apple10 Metal 4 GPU\n");
        return 0;
    }

    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;      // 8192
    constexpr int n_out = hc_lr + hc;        // 260
    constexpr int kLayers = 200;             // 200 * 4.283 MiB = 856.6 MiB >= 420 MiB DRAM-cold
    constexpr int kSeedVariants = 4;
    constexpr int kMaxBenchRows = 16;
    constexpr double kCallsPerRd = 81.0;

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(1);
    p::metal_gr_a10_set_sk_fuse_override(1);
    p::warm_gr_a10_pipelines();

    std::mt19937 rng(424242u);
    std::vector<std::unique_ptr<Buffer>> wd_layers;
    std::vector<std::unique_ptr<Buffer>> wu_layers;
    wd_layers.reserve(kLayers);
    wu_layers.reserve(kLayers);

    size_t wd_bytes = 0;
    size_t wu_bytes = 0;
    for (int sv = 0; sv < kSeedVariants; ++sv) {
        auto wd_src = make_q8_weight(hc_dim, n_out, rng, 0.08f);
        auto wu_src = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        wd_bytes = wd_src.raw.size();
        wu_bytes = wu_src.raw.size();
        auto bd = std::make_unique<Buffer>(wd_bytes);
        auto bu = std::make_unique<Buffer>(wu_bytes);
        bd->put(wd_src.raw.data(), wd_bytes);
        bu->put(wu_src.raw.data(), wu_bytes);
        p::repack_q8_0_to_k8_inplace_gpu(bd->ptr, hc_dim, n_out, s);
        p::repack_q8_0_to_k8_inplace_gpu(bu->ptr, hc_lr, hc_dim, s);
        wd_layers.push_back(std::move(bd));
        wu_layers.push_back(std::move(bu));
    }
    for (int l = kSeedVariants; l < kLayers; ++l) {
        auto bd = std::make_unique<Buffer>(wd_bytes);
        auto bu = std::make_unique<Buffer>(wu_bytes);
        const int src_i = l % kSeedVariants;
        ck(g::memcpy_async(bd->ptr, wd_layers[size_t(src_i)]->ptr, wd_bytes, g::kDeviceToDevice, s));
        ck(g::memcpy_async(bu->ptr, wu_layers[size_t(src_i)]->ptr, wu_bytes, g::kDeviceToDevice, s));
        wd_layers.push_back(std::move(bd));
        wu_layers.push_back(std::move(bu));
    }
    ck(g::stream_synchronize(s));

    const double layer_w_bytes = double(wd_bytes + wu_bytes);
    const double total_mib = (layer_w_bytes * double(kLayers)) / (1024.0 * 1024.0);

    auto xn_f = rand_vec(size_t(kMaxBenchRows) * size_t(hc_dim), rng, 1.0f);
    std::vector<uint16_t> xn_u16(xn_f.size());
    for (size_t i = 0; i < xn_f.size(); ++i) xn_u16[i] = ggml_fp32_to_fp16(xn_f[i]);
    Buffer d_xnh(xn_u16.size() * sizeof(uint16_t));
    d_xnh.put(xn_u16.data(), xn_u16.size() * sizeof(uint16_t));

    Buffer d_loh(size_t(kMaxBenchRows) * size_t(hc_lr) * sizeof(uint16_t));
    Buffer d_part(8ULL * size_t(kMaxBenchRows) * size_t(n_out) * sizeof(float));
    Buffer d_mix(size_t(kMaxBenchRows) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(kMaxBenchRows) * size_t(hc) * sizeof(float));
    Buffer d_xh(size_t(kMaxBenchRows) * size_t(n_embd) * sizeof(uint16_t));

    // Explicit UMA pre-fault sweep over all 200 layers before timing baseline (eliminates first-touch page faults).
    {
        volatile uint64_t sink = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (const auto* p_d = static_cast<const uint8_t*>(g::host_view(wd_layers[size_t(l)]->ptr))) {
                for (size_t off = 0; off < wd_bytes; off += 4096) sink += p_d[off];
            }
            if (const auto* p_u = static_cast<const uint8_t*>(g::host_view(wu_layers[size_t(l)]->ptr))) {
                for (size_t off = 0; off < wu_bytes; off += 4096) sink += p_u[off];
            }
        }
        (void) sink;
        for (int l = 0; l < kLayers; ++l) {
            md::gr_a10_down_inj_simt_k8_raw(wd_layers[size_t(l)]->ptr, nullptr, true,
                                            d_xnh.ptr, d_loh.ptr, d_inj.as(),
                                            hc_dim, hc, hc_lr, kMaxBenchRows, s);
            dispatch_up_v5_k8_raw(wu_layers[size_t(l)]->ptr, d_loh.ptr, d_xnh.ptr,
                                  d_mix.as(), d_xh.ptr, n_embd, hc_lr, kMaxBenchRows, s);
        }
        for (int l = 0; l < kLayers; ++l) {
            md::gr_a10_sk8_fuse_raw(wd_layers[size_t(l)]->ptr, nullptr, true, wu_layers[size_t(l)]->ptr,
                                    d_xnh.ptr, d_part.ptr, d_mix.as(), d_inj.as(), d_xh.ptr,
                                    n_embd, hc, hc_lr, kMaxBenchRows, s);
        }
        ck(g::stream_synchronize(s));
    }

    // Quick correctness sanity check on layer 0 at M=12 before timing
    {
        constexpr int sanity_m = 12;
        const size_t mix_n = size_t(sanity_m) * size_t(n_embd);
        const size_t inj_n = size_t(sanity_m) * size_t(hc);
        md::gr_a10_down_inj_simt_k8_raw(wd_layers[0]->ptr, nullptr, true, d_xnh.ptr, d_loh.ptr, d_inj.as(),
                                        hc_dim, hc, hc_lr, sanity_m, s);
        dispatch_up_v5_k8_raw(wu_layers[0]->ptr, d_loh.ptr, d_xnh.ptr, d_mix.as(), d_xh.ptr,
                              n_embd, hc_lr, sanity_m, s);
        ck(g::stream_synchronize(s));
        auto ref_mix = d_mix.read(mix_n);
        auto ref_inj = d_inj.read(inj_n);

        md::gr_a10_sk8_fuse_raw(wd_layers[0]->ptr, nullptr, true, wu_layers[0]->ptr,
                                d_xnh.ptr, d_part.ptr, d_mix.as(), d_inj.as(), d_xh.ptr,
                                n_embd, hc, hc_lr, sanity_m, s);
        ck(g::stream_synchronize(s));
        auto em = eval_l2_err(d_mix.read(mix_n), ref_mix);
        auto ei = eval_l2_err(d_inj.read(inj_n), ref_inj);
        if (!em.finite || em.rel_err >= 3e-3f || !ei.finite || ei.rel_err >= 3e-3f) {
            std::printf("FAIL --bench-gr-sk-fuse sanity check: mix_rel=%.3e inj_rel=%.3e\n",
                        em.rel_err, ei.rel_err);
            return 1;
        }
    }

    auto bench_median_us = [&](auto&& fn) -> double {
        for (int l = 0; l < kLayers; ++l) fn(l);
        ck(g::stream_synchronize(s));

        constexpr int kRounds = 5;
        std::vector<double> round_us;
        round_us.reserve(kRounds);
        for (int rd = 0; rd < kRounds; ++rd) {
            const int base = (rd * 81) % kLayers;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kLayers; ++i) {
                fn((base + i) % kLayers);
            }
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / double(kLayers);
            round_us.push_back(us);
        }
        std::sort(round_us.begin(), round_us.end());
        return round_us[kRounds / 2];
    };

    std::printf("\n=== DRAM-Cold GR Combined (down_inj + up_gate_mean) A-B-A Benchmark ===\n");
    std::printf("Layers=%d (%.1f MiB TileQ8_0_K8 weights), n_embd=%d, hc=%d, hc_lr=%d, 81 calls/rd\n",
                kLayers, total_mib, n_embd, hc, hc_lr);
    std::printf("%-4s | %-15s | %9s | %8s | %10s | %11s | %s\n",
                "M", "variant", "us/call", "GB/s", "81x ms/rd", "delta ms/rd", "base_drift_%");

    for (int rows : {9, 10, 12, 16}) {
        const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const size_t xh_b = 2ULL * size_t(rows) * size_t(n_embd);
        const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
        const double io_bytes = layer_w_bytes + double(xn_b + out_b + xh_b + inj_b);

        auto run_prod = [&](int l) {
            md::gr_a10_down_inj_simt_k8_raw(wd_layers[size_t(l)]->ptr, nullptr, true,
                                            d_xnh.ptr, d_loh.ptr, d_inj.as(),
                                            hc_dim, hc, hc_lr, rows, s);
            dispatch_up_v5_k8_raw(wu_layers[size_t(l)]->ptr, d_loh.ptr, d_xnh.ptr,
                                  d_mix.as(), d_xh.ptr, n_embd, hc_lr, rows, s);
        };
        auto run_sk8 = [&](int l) {
            md::gr_a10_sk8_fuse_raw(wd_layers[size_t(l)]->ptr, nullptr, true, wu_layers[size_t(l)]->ptr,
                                    d_xnh.ptr, d_part.ptr, d_mix.as(), d_inj.as(), d_xh.ptr,
                                    n_embd, hc, hc_lr, rows, s);
        };

        const double base_start_us = bench_median_us(run_prod);
        const double sk8_us = bench_median_us(run_sk8);
        const double base_end_us = bench_median_us(run_prod);

        const double base_start_ms = base_start_us * kCallsPerRd / 1000.0;
        const double sk8_ms = sk8_us * kCallsPerRd / 1000.0;
        const double base_end_ms = base_end_us * kCallsPerRd / 1000.0;
        const double drift_pct = (base_end_us - base_start_us) / base_start_us * 100.0;

        std::printf("%-4d | %-15s | %7.2fus | %6.1fGB | %8.3fms | %11s | %s\n",
                    rows, "prod_simt+upv5", base_start_us, io_bytes / (base_start_us * 1e3),
                    base_start_ms, "baseline", "-");
        std::printf("%-4d | %-15s | %7.2fus | %6.1fGB | %8.3fms | %+9.3fms | %s\n",
                    rows, "sk8_fuse", sk8_us, io_bytes / (sk8_us * 1e3),
                    sk8_ms, sk8_ms - base_start_ms, "-");
        std::printf("%-4d | %-15s | %7.2fus | %6.1fGB | %8.3fms | %+9.3fms | %+6.2f%%\n",
                    rows, "base_end", base_end_us, io_bytes / (base_end_us * 1e3),
                    base_end_ms, base_end_ms - base_start_ms, drift_pct);
    }

    p::metal_gr_a10_set_sk_fuse_override(-1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench-gr-sk-fuse") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("gr_a10_sk_fuse_parity: is_apple10=%d, optimize=%d, gr_a10=%d, sk_fuse_flag=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_gr_a10_enabled()),
                int(md::gr_a10_sk_fuse_flag_on()));

    int bad = 0;
    if (do_bench) {
        bad += check_compile_simt_source();
        if (is_a10) bad += check_compile_sk_fuse_pipelines();
        if (bad == 0) bad += run_bench_gr_sk_fuse(s, is_a10);
        ck(g::stream_destroy(s));
        std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
        return bad == 0 ? 0 : 1;
    }

    // Run policy & zero-compile checks FIRST before compiling any SK_FUSE pipelines.
    bad += check_policy_and_guards(is_a10, s);
    bad += check_compile_simt_source();

    if (is_a10) {
        bad += check_compile_sk_fuse_pipelines();
        bad += test_sk8_fuse_raw_parity(s);
        bad += test_sk_fuse_e2e_parity(s);
        bad += test_sk_fuse_extreme_values(s);
        for (int rows : {9, 12, 16}) {
            bad += test_sk_fuse_icb_replay(s, /*with_moe_ss=*/false, rows);
            bad += test_sk_fuse_icb_replay(s, /*with_moe_ss=*/true, rows);
        }
    }

    ck(g::stream_destroy(s));
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
