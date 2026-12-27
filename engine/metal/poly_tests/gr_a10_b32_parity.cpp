// metal/poly_tests/gr_a10_b32_parity.cpp - Unit parity, policy/guard checks, and Metal ICB Graph
// capture/mutated-replay tests for opt-in Apple10 Metal 4 atomic-free SK=8 TM=32 GR (gr_a10_b32).
//
// Runs on all Macs:
//  - On all Macs (including Apple9 M4): verifies Default-OFF, 0-byte scratch when OFF, non-Apple10
//    stay-OFF (even with override=1), non-Metal4Mpp stay-OFF, optimize=false stay-OFF, invalid/hostile
//    guard rejection, and MSL compile-check of all 4 gr_a10_b32.metal pipelines.
//  - On Apple10: additionally runs un-warmed capture rejection, warm_gr_a10_b32_pipelines() scratch
//    accounting, full GPU numerical parity vs FP64 CPU reference across rows={17,24,28,32,33,48,49,63,64},
//    n_embd={512,1024,1536,2048}, apply={false,true}, has_inj={false,true} (merged + separate w_inj +
//    null out_inj), out_xh={null,non-null}, and Metal ICB Graph capture + 3x mutated replay.
#include "test_utils.hpp"
#include "../src/poly/gr_a10_b32.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "qwen4_kernels.hpp"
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

struct PipelineSpec {
    const char* name;
    bool fast_math;
    uint32_t min_threads;
};

constexpr PipelineSpec kPipelines[] = {
    {"poly_a10_gr_b32_norm_write_h_a0", false, 256u},
    {"poly_a10_gr_b32_norm_write_h_a1", false, 256u},
    {"poly_a10_gr_b32_norm_write_h_mc_c4", false, 256u},
    {"poly_a10_gr_b32_norm_write_h_mc_c1", false, 256u},
    {"poly_a10_gr_b32_down_sk8_k8", true, 128u},
    {"poly_a10_gr_b32_up_reduce_sk8_k8", true, 256u},
    {"poly_a10_gr_b32_down_sk8_devlo_k8", true, 128u},
    {"poly_a10_gr_b32_up_devlo_16_k2_k8", true, 256u},
};

constexpr size_t kExpectedScratchBytes =
    64ULL * 8192ULL * 2ULL + 8ULL * 64ULL * 260ULL * 4ULL + 64ULL * 2048ULL * 2ULL;
constexpr size_t kExpectedDevloScratchBytes =
    64ULL * 256ULL * sizeof(uint16_t) + 2ULL * 17ULL * 32ULL * sizeof(uint32_t);  // 32 KiB + 4,352 B = 37,120 B
constexpr size_t kExpectedR127ScratchBytes =
    128ULL * 8192ULL * 2ULL + 8ULL * 128ULL * 260ULL * 4ULL + 128ULL * 2048ULL * 2ULL;
constexpr size_t kExpectedR127DevloScratchBytes =
    128ULL * 256ULL * sizeof(uint16_t) + 4ULL * 17ULL * 32ULL * sizeof(uint32_t);  // 64 KiB + 8,704 B = 74,240 B
constexpr size_t kExpectedR256ScratchBytes =
    256ULL * 8192ULL * 2ULL + 8ULL * 256ULL * 260ULL * 4ULL + 256ULL * 2048ULL * 2ULL;
constexpr size_t kExpectedR256DevloScratchBytes =
    256ULL * 256ULL * sizeof(uint16_t) + 8ULL * 17ULL * 32ULL * sizeof(uint32_t);  // 128 KiB + 17,408 B = 148,480 B

struct ScopedDevloOverride {
    explicit ScopedDevloOverride(int v) { p::metal_gr_a10_b32_devlo_set_override(v); }
    ~ScopedDevloOverride() { p::metal_gr_a10_b32_devlo_set_override(-1); }
    ScopedDevloOverride(const ScopedDevloOverride&) = delete;
    ScopedDevloOverride& operator=(const ScopedDevloOverride&) = delete;
};

struct ScopedR127Override {
    explicit ScopedR127Override(int v) { p::metal_gr_a10_b32_r127_set_override(v); }
    ~ScopedR127Override() { p::metal_gr_a10_b32_r127_set_override(-1); }
    ScopedR127Override(const ScopedR127Override&) = delete;
    ScopedR127Override& operator=(const ScopedR127Override&) = delete;
};

struct ScopedR256Override {
    explicit ScopedR256Override(int v) { p::metal_gr_a10_b32_r256_set_override(v); }
    ~ScopedR256Override() { p::metal_gr_a10_b32_r256_set_override(-1); }
    ScopedR256Override(const ScopedR256Override&) = delete;
    ScopedR256Override& operator=(const ScopedR256Override&) = delete;
};

struct ScopedSerialFuseOverride {
    explicit ScopedSerialFuseOverride(int v) { p::metal_a10_serial_fuse_set_override(v); }
    ~ScopedSerialFuseOverride() { p::metal_a10_serial_fuse_set_override(-1); }
    ScopedSerialFuseOverride(const ScopedSerialFuseOverride&) = delete;
    ScopedSerialFuseOverride& operator=(const ScopedSerialFuseOverride&) = delete;
};

struct ParityErr {
    double cos = 0.0;
    float max_abs = 0.0f;
    bool finite = true;
};

ParityErr eval_parity_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityErr r;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            r.finite = false;
            r.cos = 0.0;
            r.max_abs = std::numeric_limits<float>::infinity();
            return r;
        }
        const double a = double(got[i]);
        const double b = double(ref[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        r.max_abs = std::max(r.max_abs, std::fabs(float(a - b)));
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    r.cos = (denom > 0.0) ? (dot / denom) : ((r.max_abs == 0.0f) ? 1.0 : 0.0);
    return r;
}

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

inline double sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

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

void run_fp64_gr_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                     const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_inj,
                     const std::vector<float>& w_up, bool apply, bool has_inj, bool separate_inj,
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
            const double gw =
                apply ? (2.0 * sig64(double(prev_inj[size_t(t) * size_t(hc) + size_t(c)]) / double(hc))) : 0.0;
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
                xn[size_t(c) * size_t(n_embd) + size_t(d)] =
                    rv * rs * double(wnorm[size_t(c) * size_t(n_embd) + size_t(d)]);
            }
        }

        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
            const double v = dot / double(hc);
            lo[size_t(r)] = v * sig64(v);
        }

        if (has_inj) {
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

int test_default_off_and_policy_gates(g::Stream s, bool is_a10, bool has_m4) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // 1. Tier-aware default check + autotune=0 rollback (before any override or pipeline compile).
    const int env_b32 = md::parse_optional_bool_env("STRATA_METAL_GR_A10_B32");
    const bool expect_b32 = (env_b32 >= 0) ? (env_b32 != 0) : md::metal_tier_defaults_now().gr_a10_b32;
    p::metal_gr_a10_b32_set_override(-1);
    expect(md::gr_a10_b32_flag_on() == expect_b32,
           "default flag must match explicit env or metal_tier_defaults_now().gr_a10_b32");
    if (env_b32 < 0) {
        md::set_metal_autotune_override_for_test(0);
        expect(!md::gr_a10_b32_flag_on(), "autotune=0 must roll flag back to OFF");
        expect(!p::metal_gr_a10_b32_enabled(), "autotune=0 must disable gr_a10_b32");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "autotune=0 warm_gr_a10_b32_pipelines must allocate 0 bytes");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!expect_b32) {
        expect(!p::metal_gr_a10_b32_enabled(), "must be OFF when tier default & env are OFF");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "Default-OFF warm_gr_a10_b32_pipelines must allocate 0 bytes");
    }

    // 2. Explicit override(0): disabled + 0 scratch.
    p::metal_gr_a10_b32_set_override(0);
    expect(!md::gr_a10_b32_flag_on(), "override(0) must clear flag");
    expect(!p::metal_gr_a10_b32_enabled(), "override(0) must disable gr_a10_b32");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
           "override(0) warm_gr_a10_b32_pipelines must allocate 0 bytes");

    // 3. Non-Apple10 stay-OFF even with override(1) (tested via real HW on M4 and hw_topo override on Apple10).
    p::metal_gr_a10_b32_set_override(1);
    expect(md::gr_a10_b32_flag_on(), "override(1) must set flag");
    {
        md::MetalHwTopo fake = md::hw_topo();
        fake.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake);
        expect(!p::metal_gr_a10_b32_enabled(), "non-Apple10 must stay OFF even with override(1)");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "non-Apple10 warm must allocate 0 bytes");
        void* xh = reinterpret_cast<void*>(0x1);
        expect(!p::metal_gr_a10_b32_read(8, nullptr, 0, nullptr, true, 8, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &xh,
                                         2048, 4, 256, 32, 1e-6f, s) && xh == nullptr,
               "non-Apple10 read must return false and clear *out_xh");
        md::set_hw_topo_override_for_test(nullptr);
    }

    // 4. Non-Metal4Mpp stay-OFF even with override(1).
    for (int mm_mode : {0, 1}) {
        md::set_mm_backend_for_test(mm_mode);
        expect(!p::metal_gr_a10_b32_enabled(), "non-Metal4Mpp must stay OFF even with override(1)");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "non-Metal4Mpp warm must allocate 0 bytes");
    }
    md::set_mm_backend_for_test(-1);

    // 5. optimize=false stay-OFF even with override(1).
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_b32_enabled(), "optimize=false must stay OFF even with override(1)");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
           "optimize=false warm must allocate 0 bytes");
    g::metal::set_optimize(true);

    // 6. On non-Apple10 or non-Metal4Mpp real HW, override(1) must STILL stay OFF and allocate 0 bytes.
    if (!is_a10 || !has_m4) {
        expect(!p::metal_gr_a10_b32_enabled(),
               "non-Apple10 or non-Metal4Mpp HW must stay OFF with override(1)");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "non-Apple10 or non-Metal4Mpp HW must allocate 0 bytes with override(1)");
    } else {
        expect(p::metal_gr_a10_b32_enabled(), "Apple10 + Metal4Mpp + optimize + override(1) must enable");
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS policy gates (Default-OFF, non-Apple10, non-Metal4Mpp, optimize=false, 0-byte scratch)\n");
    }
    return bad;
}

int test_invalid_and_hostile_guards(g::Stream s, bool is_a10, bool has_m4) {
    int bad = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride force_stock(0);
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL guard: %s\n", msg);
            ++bad;
        }
    };

    constexpr int n_embd = 512;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int rows = 32;
    const size_t down_rb = q::row_bytes(8, hc_dim);
    const size_t up_rb = q::row_bytes(8, hc_lr);
    const size_t wd_merged_b = size_t(hc_lr + hc) * down_rb;
    const size_t wd_only_b = size_t(hc_lr) * down_rb;
    const size_t wi_b = size_t(hc) * down_rb;
    const size_t wu_b = size_t(hc_dim) * up_rb;

    // Valid Q8_0_K8 registered weights
    Buffer d_wd_k8(wd_merged_b + 64), d_wd_only_k8(wd_only_b), d_wi_k8(wi_b + 64), d_wu_k8(wu_b + 64);
    // Adjacent back-to-back Q8_0_K8 tensors in one slab: [hc_lr] immediately followed by [hc]
    Buffer d_adj_slab(wd_only_b + wi_b);
    // Unregistered raw Q8_0 weights
    Buffer d_wd_raw(wd_merged_b), d_wi_raw(wi_b), d_wu_raw(wu_b);
    // Activations & outputs
    Buffer d_r(size_t(64) * size_t(hc_dim) * sizeof(float));
    Buffer d_bo(size_t(64) * size_t(n_embd) * sizeof(float));
    Buffer d_pinj(size_t(64) * size_t(hc) * sizeof(float));
    Buffer d_wn(size_t(hc_dim) * sizeof(float));
    Buffer d_mix(size_t(64) * size_t(n_embd) * sizeof(float));
    Buffer d_inj(size_t(64) * size_t(hc) * sizeof(float));

    ScopedPlanarPackReg reg_wd(d_wd_k8.ptr, wd_merged_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg reg_wd_only(d_wd_only_k8.ptr, wd_only_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg reg_adj_wd(d_adj_slab.ptr, wd_only_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg reg_adj_wi(static_cast<const uint8_t*>(d_adj_slab.ptr) + wd_only_b, wi_b,
                                   p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg reg_wi(d_wi_k8.ptr, wi_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg reg_wu(d_wu_k8.ptr, wu_b, p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

    p::metal_gr_a10_b32_set_override(1);

    auto reject_call = [&](const char* label,
                           int wdt, const void* wd, int wit, const void* wi, bool hi,
                           int wut, const void* wu,
                           float* rio, const float* bo, const float* pi, const float* wn,
                           float* mix, float* oinj,
                           int ne, int h, int hlr, int r) {
        void* xh = reinterpret_cast<void*>(0x1);
        const bool ok = p::metal_gr_a10_b32_read(wdt, wd, wit, wi, hi, wut, wu,
                                                 rio, bo, pi, wn, mix, oinj, &xh,
                                                 ne, h, hlr, r, 1e-6f, s);
        if (ok || xh != nullptr) {
            std::printf("FAIL guard(%s): expected reject + null *out_xh, got ok=%d xh=%p\n",
                        label, int(ok), xh);
            ++bad;
        }
    };

    // Row bounds (with R256 OFF, rows > 64 including 65 and 240 must be rejected)
    for (int r : {0, 1, 16, 65, 128, 240, 256, 257}) {
        reject_call("rows_oob", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, r);
    }
    // hc != 4
    for (int h : {1, 2, 8}) {
        reject_call("hc_invalid", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, h, hc_lr, rows);
    }
    // hc_lr != 256
    for (int hlr : {128, 192, 512}) {
        reject_call("hc_lr_invalid", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hlr, rows);
    }
    // n_embd invalid (0, <512, non-multiple of 512, >2048)
    for (int ne : {0, 256, 768, 2560, 4096}) {
        reject_call("n_embd_invalid", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                    d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), ne, hc, hc_lr, rows);
    }
    // Mismatched block_out / prev_inj
    reject_call("bo_without_pinj", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), d_bo.as(), nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("pinj_without_bo", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, d_pinj.as(), d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Weight types != 8
    reject_call("w_down_type_q4k", 12, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("w_up_type_q6k", 8, d_wd_k8.ptr, 0, nullptr, true, 14, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("w_inj_type_q4k", 8, d_wd_only_k8.ptr, 12, d_wi_k8.ptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Null required pointers
    reject_call("null_w_down", 8, nullptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("null_w_up", 8, d_wd_k8.ptr, 0, nullptr, true, 8, nullptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("null_r_io", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                nullptr, nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("null_w_norm", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, nullptr, d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("null_out_mixed", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), nullptr, d_inj.as(), n_embd, hc, hc_lr, rows);
    // Non-Q8_0_K8 weights (raw Q8_0)
    reject_call("raw_w_down", 8, d_wd_raw.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("raw_w_up", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_raw.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("raw_w_inj", 8, d_wd_only_k8.ptr, 8, d_wi_raw.ptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Truncated merged w_down (only hc_lr rows registered) with has_inj=true, w_inj=nullptr
    reject_call("truncated_merged_inj", 8, d_wd_only_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Adjacent back-to-back Q8_0_K8 entry in same slab must not spoof merged-inject span
    reject_call("adjacent_slab_spoof_merged_inj", 8, d_adj_slab.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Misaligned Q8_0_K8 pointers
    reject_call("misaligned_w_down", 8, static_cast<const uint8_t*>(d_wd_k8.ptr) + 2, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("misaligned_w_up", 8, d_wd_k8.ptr, 0, nullptr, true, 8, static_cast<const uint8_t*>(d_wu_k8.ptr) + 2,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("misaligned_w_inj", 8, d_wd_only_k8.ptr, 8, static_cast<const uint8_t*>(d_wi_k8.ptr) + 2, true,
                8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    // Aliasing guards
    reject_call("alias_mix_r", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_r.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("alias_mix_bo", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), d_bo.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("alias_r_bo", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_bo.as(), d_bo.as(), d_pinj.as(), d_wn.as(), d_mix.as(), d_inj.as(), n_embd, hc, hc_lr, rows);
    reject_call("alias_inj_pinj", 8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
                d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), d_mix.as(), d_pinj.as(), n_embd, hc, hc_lr, rows);

    // Un-warmed Metal ICB capture rejection (must not allocate scratch inside capture).
    if (is_a10 && has_m4 && md::gr_a10_b32_scratch_allocated_bytes() == 0) {
        g::Graph gr{};
        ck(g::begin_capture(s));
        void* xh = reinterpret_cast<void*>(0x1);
        const bool cap_ok = p::metal_gr_a10_b32_read(
            8, d_wd_k8.ptr, 0, nullptr, true, 8, d_wu_k8.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, rows, 1e-6f, s);
        ck(g::end_capture(s, &gr));
        g::graph_destroy(gr);
        expect(!cap_ok && xh == nullptr, "un-warmed read inside capture must return false and clear *out_xh");
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "un-warmed capture rejection must allocate 0 bytes");
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS hostile/invalid guards (rows/hc/hc_lr/n_embd/types/K8/slab-bounds/alignment/aliasing%s)\n",
                    (is_a10 && has_m4) ? "/unwarmed-capture" : "");
    }
    return bad;
}

int check_compile_all_pipelines() {
    const auto& src = md::gr_a10_b32_source();
    int bad = 0;
    for (const auto& pc : kPipelines) {
        std::string err;
        auto* pso = md::pipeline("poly_gr_a10_b32", src.c_str(), pc.name, err, pc.fast_math);
        if (!pso) {
            std::printf("FAIL compile %s (fast_math=%d): %s\n", pc.name, int(pc.fast_math), err.c_str());
            ++bad;
        } else if (g::metal::max_threads(pso) < pc.min_threads) {
            std::printf("FAIL compile %s: max_threads=%u < %u\n",
                        pc.name, g::metal::max_threads(pso), pc.min_threads);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu gr_a10_b32.metal pipelines compiled\n",
                    std::size(kPipelines), std::size(kPipelines));
    }
    return bad;
}

int test_apple10_full_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride force_stock(0);
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr float eps = 1e-6f;
    constexpr float kRelTol = 3e-3f;
    std::mt19937 rng(20261223u);

    p::metal_gr_a10_b32_set_override(1);
    p::warm_gr_a10_b32_pipelines();
    if (md::gr_a10_b32_scratch_allocated_bytes() != kExpectedScratchBytes) {
        std::printf("FAIL Apple10 scratch size: got %zu, expected %zu\n",
                    md::gr_a10_b32_scratch_allocated_bytes(), kExpectedScratchBytes);
        ++bad;
    }

    const int embds[] = {512, 1024, 1536, 2048};
    const int row_cases[] = {17, 24, 28, 32, 33, 48, 49, 63, 64};

    for (int n_embd : embds) {
        const int hc_dim = hc * n_embd;
        auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
        auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

        Buffer d_wd_merged(wd_merged.raw.size()), d_wd_only(wd_only.raw.size());
        Buffer d_wi_sep(wi_sep.raw.size()), d_wu(wu.raw.size());
        d_wd_merged.put(wd_merged.raw.data(), wd_merged.raw.size());
        d_wd_only.put(wd_only.raw.data(), wd_only.raw.size());
        d_wi_sep.put(wi_sep.raw.data(), wi_sep.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());

        p::repack_q8_0_to_k8_inplace_gpu(d_wd_merged.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_only.ptr, hc_dim, hc_lr, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wi_sep.ptr, hc_dim, hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        ScopedPlanarPackReg reg_m(d_wd_merged.ptr, wd_merged.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg reg_o(d_wd_only.ptr, wd_only.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
        ScopedPlanarPackReg reg_i(d_wi_sep.ptr, wi_sep.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        enum InjMode { kNoInj = 0, kMergedInj = 1, kSepInj = 2, kHasInjNullOut = 3 };

        for (int rows : row_cases) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
            Buffer d_bo(bo), d_pinj(pinj);
            Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
            Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

            for (bool apply : {false, true}) {
                for (int im = 0; im < 4; ++im) {
                    // Cover kHasInjNullOut on representative shapes to keep total matrix brisk.
                    if (im == kHasInjNullOut && !(rows == 17 || rows == 48)) continue;
                    const bool has_inj = (im != kNoInj);
                    const bool sep_inj = (im == kSepInj);
                    const bool pass_out_inj = (im != kHasInjNullOut);
                    const bool want_xh = ((rows + int(apply) + im) & 1) == 0;

                    std::vector<float> r_ref, inj_ref, mix_ref;
                    run_fp64_gr_ref(r0, bo, pinj, wn,
                                    sep_inj ? wd_only.fp32 : wd_merged.fp32,
                                    sep_inj ? wi_sep.fp32 : std::vector<float>{},
                                    wu.fp32,
                                    apply, has_inj && pass_out_inj, sep_inj,
                                    n_embd, hc, hc_lr, rows, eps,
                                    r_ref, inj_ref, mix_ref);

                    Buffer d_r(r0);
                    ck(g::memset_async(d_mix.ptr, 0xFF, mix_ref.size() * sizeof(float), s));
                    // Sentinel pattern for out_inj: verifies untouched when has_inj==false.
                    ck(g::memset_async(d_inj.ptr, 0xA5, inj_ref.size() * sizeof(float), s));

                    void* out_xh = nullptr;
                    const bool ok = p::metal_gr_a10_b32_read(
                        8, sep_inj ? d_wd_only.ptr : d_wd_merged.ptr,
                        sep_inj ? 8 : 0, sep_inj ? d_wi_sep.ptr : nullptr,
                        has_inj,
                        8, d_wu.ptr,
                        d_r.as(),
                        apply ? d_bo.as() : nullptr,
                        apply ? d_pinj.as() : nullptr,
                        d_wn.as(),
                        d_mix.as(),
                        pass_out_inj ? d_inj.as() : nullptr,
                        want_xh ? &out_xh : nullptr,
                        n_embd, hc, hc_lr, rows, eps, s);
                    if (!ok || (want_xh && out_xh == nullptr)) {
                        std::printf("FAIL parity(ne=%d r=%d apply=%d im=%d xh=%d): read failed (ok=%d xh=%p)\n",
                                    n_embd, rows, int(apply), im, int(want_xh), int(ok), out_xh);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));

                    auto got_r = d_r.read(r_ref.size());
                    if (!apply) {
                        if (std::memcmp(got_r.data(), r0.data(), r0.size() * sizeof(float)) != 0) {
                            std::printf("FAIL parity(ne=%d r=%d apply=0 im=%d): r_io modified\n",
                                        n_embd, rows, im);
                            ++bad;
                        }
                    } else {
                        auto er = eval_l2_err(got_r, r_ref);
                        if (!er.finite || er.max_abs > 1e-4f) {
                            std::printf("FAIL parity(ne=%d r=%d apply=1 im=%d) r_io: finite=%d max_abs=%g\n",
                                        n_embd, rows, im, int(er.finite), er.max_abs);
                            ++bad;
                        }
                    }

                    auto got_mix = d_mix.read(mix_ref.size());
                    auto em = eval_l2_err(got_mix, mix_ref);
                    if (!em.finite || em.rel_err >= kRelTol) {
                        std::printf("FAIL parity(ne=%d r=%d apply=%d im=%d) mix: finite=%d max_abs=%g rel=%.3e\n",
                                    n_embd, rows, int(apply), im, int(em.finite), em.max_abs, em.rel_err);
                        ++bad;
                    }

                    if (has_inj && pass_out_inj) {
                        auto got_inj = d_inj.read(inj_ref.size());
                        auto ei = eval_l2_err(got_inj, inj_ref);
                        if (!ei.finite || ei.rel_err >= kRelTol) {
                            std::printf("FAIL parity(ne=%d r=%d apply=%d im=%d) inj: finite=%d max_abs=%g rel=%.3e\n",
                                        n_embd, rows, int(apply), im, int(ei.finite), ei.max_abs, ei.rel_err);
                            ++bad;
                        }
                    } else if (!has_inj && pass_out_inj) {
                        auto raw_inj = d_inj.read<uint8_t>(inj_ref.size() * sizeof(float));
                        bool touched = false;
                        for (uint8_t b : raw_inj) {
                            if (b != 0xA5) {
                                touched = true;
                                break;
                            }
                        }
                        if (touched) {
                            std::printf("FAIL parity(ne=%d r=%d apply=%d has_inj=0): out_inj modified\n",
                                        n_embd, rows, int(apply));
                            ++bad;
                        }
                    }

                    if (want_xh) {
                        std::vector<uint16_t> got_xh_u16(mix_ref.size());
                        ck(g::memcpy_sync(got_xh_u16.data(), out_xh,
                                          got_xh_u16.size() * sizeof(uint16_t), g::kDeviceToHost));
                        for (size_t i = 0; i < mix_ref.size(); ++i) {
                            const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                            if (got_xh_u16[i] != exp_u16) {
                                std::printf("FAIL parity(ne=%d r=%d apply=%d im=%d): out_xh mismatch at %zu "
                                            "(got=0x%04x exp=0x%04x)\n",
                                            n_embd, rows, int(apply), im, i, got_xh_u16[i], exp_u16);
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

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 full numerical parity (%d cases, n_embd=512/1024/1536/2048, "
                    "rows=17/24/28/32/33/48/49/63/64, apply=0/1, inj=none/merged/sep/null, out_xh=0/1)\n",
                    checks);
    }
    return bad;
}

int test_apple10_icb_graph_replay(g::Stream s) {
    int bad = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride force_stock(0);
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;

    p::metal_gr_a10_b32_set_override(1);
    p::warm_gr_a10_b32_pipelines();

    std::mt19937 rng(987654u);
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wu0 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
    auto wd1 = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi1 = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu1 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.2f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.2f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;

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

    ScopedPlanarPackReg r_wd0(d_wd0.ptr, wd0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg r_wu0(d_wu0.ptr, wu0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
    ScopedPlanarPackReg r_wd1(d_wd1.ptr, wd1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg r_wi1(d_wi1.ptr, wi1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg r_wu1(d_wu1.ptr, wu1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
    Buffer d_wn0(wn0), d_wn1(wn1);

    for (int rows : {28, 48}) {
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);

        Buffer d_r_dir(r_elems * sizeof(float)), d_r_grp(r_elems * sizeof(float));
        Buffer d_ao(m_elems * sizeof(float)), d_fo(m_elems * sizeof(float));
        Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
        Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
        Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

        auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
            void* x0 = nullptr;
            void* x1 = nullptr;
            bool ok1 = p::metal_gr_a10_b32_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                dr.as(), nullptr, nullptr, d_wn0.as(),
                                                dmix.as(), dinja.as(), &x0,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok2 = p::metal_gr_a10_b32_read(8, d_wd1.ptr, 8, d_wi1.ptr, true, 8, d_wu1.ptr,
                                                dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                                dmix.as(), dinjf.as(), &x1,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok3 = p::metal_gr_a10_b32_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                dr.as(), d_fo.as(), dinjf.as(), d_wn0.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s);
            return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
        };

        void* xh_grp = nullptr;
        g::Graph gr{};
        ck(g::begin_capture(s));
        const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL ICB capture (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        std::vector<float> prev_mix;
        for (int rep = 0; rep < 3; ++rep) {
            auto r_mut = rand_vec(r_elems, rng, 0.7f);
            auto ao_mut = rand_vec(m_elems, rng, 0.4f);
            auto fo_mut = rand_vec(m_elems, rng, 0.4f);

            d_ao.put(ao_mut.data(), m_elems * sizeof(float));
            d_fo.put(fo_mut.data(), m_elems * sizeof(float));

            // Eager run on this replay's mutated inputs
            d_r_dir.put(r_mut.data(), r_elems * sizeof(float));
            ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
            ck(g::memset_async(d_inja_dir.ptr, 0xFF, i_elems * sizeof(float), s));
            ck(g::memset_async(d_injf_dir.ptr, 0xFF, i_elems * sizeof(float), s));
            void* xh_dir = nullptr;
            if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
                std::printf("FAIL ICB eager (rows=%d rep=%d)\n", rows, rep);
                ++bad;
                break;
            }
            ck(g::stream_synchronize(s));
            auto eager_r = d_r_dir.read(r_elems);
            auto eager_mix = d_mix_dir.read(m_elems);
            auto eager_inja = d_inja_dir.read(i_elems);
            auto eager_injf = d_injf_dir.read(i_elems);
            std::vector<uint16_t> eager_xh(m_elems);
            ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

            // Captured ICB replay on the exact same mutated inputs
            d_r_grp.put(r_mut.data(), r_elems * sizeof(float));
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
                std::printf("FAIL ICB replay (rows=%d rep=%d): not bitwise identical to eager\n", rows, rep);
                ++bad;
            }
            if (rep > 0 && std::memcmp(got_mix.data(), prev_mix.data(), m_elems * sizeof(float)) == 0) {
                std::printf("FAIL ICB replay (rows=%d rep=%d): mutated inputs produced identical output\n",
                            rows, rep);
                ++bad;
            }
            prev_mix = std::move(got_mix);
        }

        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x mutated replay (rows=28/48, 3-step chain, bitwise identical)\n");
    }
    return bad;
}

int test_devlo_policy_gates(bool is_a10, bool has_m4) {
    int bad = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride restore_devlo(-1);
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL devlo policy: %s\n", msg);
            ++bad;
        }
    };

    const int env_devlo = md::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO");
    const bool expect_devlo =
        (env_devlo >= 0) ? (env_devlo != 0) : md::metal_tier_defaults_now().gr_a10_b32_devlo;
    p::metal_gr_a10_b32_devlo_set_override(-1);
    expect(md::gr_a10_b32_devlo_flag_on() == expect_devlo,
           "default DEVLO flag must match explicit env or metal_tier_defaults_now().gr_a10_b32_devlo");
    expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
           "initial DEVLO scratch must be 0 bytes");

    // Synthetic hw_topo tier policy checks when STRATA_METAL_GR_A10_B32_DEVLO is unset.
    if (env_devlo < 0) {
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const md::MetalHwTopo pro_64g = make_topo(true, 17, 20, 64);
        const md::MetalHwTopo max_40c_64g = make_topo(true, 17, 40, 64);
        const md::MetalHwTopo ultra_256g = make_topo(true, 17, 64, 256);
        const md::MetalHwTopo m4_16g = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo a11_256g = make_topo(true, 18, 64, 256);

        // Keep stock B32 override(0) during synthetic warm checks so stock un-warmed capture test stays intact.
        p::metal_gr_a10_b32_set_override(0);

        md::set_hw_topo_override_for_test(&pro_64g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::gr_a10_b32_devlo_flag_on(), "apple10-64g+ with autotune=1 must enable DEVLO by default");

        md::set_metal_autotune_override_for_test(0);
        expect(!md::gr_a10_b32_devlo_flag_on(), "apple10-64g+ with autotune=0 must roll DEVLO back to OFF");
        p::warm_gr_a10_b32_pipelines();
        expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
               "apple10-64g+ autotune=0 warm must allocate 0 devlo bytes");

        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&ultra_256g);
        expect(md::gr_a10_b32_devlo_flag_on(), "apple10-ultra-96g+ with autotune=1 must enable DEVLO by default");

        md::set_metal_autotune_override_for_test(0);
        expect(!md::gr_a10_b32_devlo_flag_on(), "apple10-ultra-96g+ with autotune=0 must roll DEVLO back to OFF");
        p::warm_gr_a10_b32_pipelines();
        expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
               "apple10-ultra-96g+ autotune=0 warm must allocate 0 devlo bytes");

        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&max_40c_64g);
        expect(!md::gr_a10_b32_devlo_flag_on(), "apple10-base-64g+ (40c 64G) must keep DEVLO OFF by default");

        md::set_hw_topo_override_for_test(&m4_16g);
        expect(!md::gr_a10_b32_devlo_flag_on(), "apple9-m4-16g must keep DEVLO OFF by default");

        md::set_hw_topo_override_for_test(&a11_256g);
        expect(!md::gr_a10_b32_devlo_flag_on(), "Apple11 must keep DEVLO OFF by default");

        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        p::metal_gr_a10_b32_set_override(-1);
    }

    // Keep stock override=0 during warm checks here so stock un-warmed capture test stays intact.
    p::metal_gr_a10_b32_set_override(0);
    p::metal_gr_a10_b32_devlo_set_override(0);
    expect(!md::gr_a10_b32_devlo_flag_on(), "DEVLO override(0) must clear flag");
    p::warm_gr_a10_b32_pipelines();
    expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
           "DEVLO override(0) warm must allocate 0 bytes");

    p::metal_gr_a10_b32_devlo_set_override(1);
    expect(md::gr_a10_b32_devlo_flag_on(), "DEVLO override(1) must set flag");
    // B32=0 + DEVLO=1 must stay OFF and allocate 0 bytes.
    p::metal_gr_a10_b32_set_override(0);
    expect(!p::metal_gr_a10_b32_enabled(), "B32=0 + DEVLO=1 must keep gr_a10_b32 disabled");
    p::warm_gr_a10_b32_pipelines();
    expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
           "B32=0 + DEVLO=1 warm must allocate 0 bytes");
    // optimize=false + DEVLO=1 must stay OFF and allocate 0 bytes.
    p::metal_gr_a10_b32_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_b32_enabled(), "optimize=false + DEVLO=1 must keep gr_a10_b32 disabled");
    p::warm_gr_a10_b32_pipelines();
    expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
           "optimize=false + DEVLO=1 warm must allocate 0 bytes");
    g::metal::set_optimize(true);
    // mm_backend != Metal4Mpp + DEVLO=1 must stay OFF and allocate 0 bytes.
    for (int mm_mode : {0, 1}) {
        md::set_mm_backend_for_test(mm_mode);
        expect(!p::metal_gr_a10_b32_enabled(), "non-Metal4Mpp + DEVLO=1 must stay disabled");
        p::warm_gr_a10_b32_pipelines();
        expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
               "non-Metal4Mpp + DEVLO=1 warm must allocate 0 bytes");
    }
    md::set_mm_backend_for_test(-1);
    {
        md::MetalHwTopo fake = md::hw_topo();
        fake.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake);
        p::metal_gr_a10_b32_set_override(1);
        p::warm_gr_a10_b32_pipelines();
        expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
               "DEVLO on non-Apple10 must allocate 0 bytes");
        p::metal_gr_a10_b32_set_override(0);
        md::set_hw_topo_override_for_test(nullptr);
    }
    if (!is_a10 || !has_m4) {
        p::metal_gr_a10_b32_set_override(1);
        p::warm_gr_a10_b32_pipelines();
        expect(p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0,
               "DEVLO on non-Apple10 or non-Metal4Mpp HW must allocate 0 bytes");
    }
    p::metal_gr_a10_b32_set_override(-1);
    p::metal_gr_a10_b32_devlo_set_override(-1);
    expect(md::gr_a10_b32_devlo_flag_on() == expect_devlo,
           "DEVLO override(-1) must restore env default");

    if (bad == 0) {
        std::printf("PASS devlo policy gates (tier defaults, autotune=0, B32=0/optimize=0/non-Metal4Mpp/non-Apple10, override 0/1/-1, 0-byte scratch)\n");
    }
    return bad;
}

int test_apple10_devlo_parity_stress_and_icb(g::Stream s) {
    int bad = 0;
    int checks = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride restore_devlo(-1);
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr float eps = 1e-6f;
    constexpr double kMinCos = 0.99999;
    constexpr float kMaxAbs = 5e-3f;
    std::mt19937 rng(20261225u);

    p::metal_gr_a10_b32_set_override(1);

    // 1. After stock tests ran with ScopedDevloOverride(0), devlo scratch must still be 0 bytes.
    if (md::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_DEVLO") <= 0 &&
        p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() != 0) {
        std::printf("FAIL devlo: expected 0 bytes before enabling DEVLO, got %zu\n",
                    p::metal_gr_a10_b32_devlo_scratch_allocated_bytes());
        ++bad;
    }

    // 2. Un-warmed DEVLO=1 inside Metal ICB capture must fall back cleanly to stock with 0 B devlo scratch.
    if (p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() == 0) {
        constexpr int n_embd = 2048;
        constexpr int hc_dim = hc * n_embd;
        constexpr int rows = 32;
        const size_t down_rb = q::row_bytes(8, hc_dim);
        const size_t up_rb = q::row_bytes(8, hc_lr);
        const size_t wd_b = size_t(hc_lr + hc) * down_rb;
        const size_t wu_b = size_t(hc_dim) * up_rb;
        Buffer d_wd(wd_b), d_wu(wu_b);
        Buffer d_r(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_wn(size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
        ScopedPlanarPackReg rm(d_wd.ptr, wd_b, p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg ru(d_wu.ptr, wu_b, p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        p::metal_gr_a10_b32_devlo_set_override(1);
        const uint64_t dc_before_unwarmed = md::gr_a10_b32_devlo_dispatch_count();
        g::Graph gr{};
        ck(g::begin_capture(s));
        void* xh = nullptr;
        const bool ok = p::metal_gr_a10_b32_read(
            8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, rows, eps, s);
        ck(g::end_capture(s, &gr));
        g::graph_destroy(gr);
        if (!ok || p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() != 0 ||
            md::gr_a10_b32_devlo_dispatch_count() != dc_before_unwarmed) {
            std::printf("FAIL devlo unwarmed capture fallback: ok=%d bytes=%zu dc_delta=%llu\n",
                        int(ok), p::metal_gr_a10_b32_devlo_scratch_allocated_bytes(),
                        static_cast<unsigned long long>(md::gr_a10_b32_devlo_dispatch_count() - dc_before_unwarmed));
            ++bad;
        }
        p::metal_gr_a10_b32_devlo_set_override(-1);
    }

    // 3. Warm DEVLO and verify exact separate scratch size (32 KiB lo_h + 4,352 B padded tile_done).
    p::metal_gr_a10_b32_devlo_set_override(1);
    p::warm_gr_a10_b32_pipelines();
    if (p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() != kExpectedDevloScratchBytes) {
        std::printf("FAIL devlo scratch size: got %zu, expected %zu\n",
                    p::metal_gr_a10_b32_devlo_scratch_allocated_bytes(), kExpectedDevloScratchBytes);
        ++bad;
    }

    // 4. Parity vs stock gr_a10_b32_read (DEVLO=0 vs DEVLO=1), proving real devlo dispatches.
    const uint64_t dc_parity0 = md::gr_a10_b32_devlo_dispatch_count();
    const int embds[] = {512, 1024, 1536, 2048};
    const int row_cases[] = {17, 24, 32, 33, 48, 49, 63, 64};
    enum InjMode { kNoInj = 0, kMergedInj = 1, kSepInj = 2, kHasInjNullOut = 3 };

    for (int n_embd : embds) {
        const int hc_dim = hc * n_embd;
        auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
        auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

        Buffer d_wd_merged(wd_merged.raw.size()), d_wd_only(wd_only.raw.size());
        Buffer d_wi_sep(wi_sep.raw.size()), d_wu(wu.raw.size());
        d_wd_merged.put(wd_merged.raw.data(), wd_merged.raw.size());
        d_wd_only.put(wd_only.raw.data(), wd_only.raw.size());
        d_wi_sep.put(wi_sep.raw.data(), wi_sep.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());

        p::repack_q8_0_to_k8_inplace_gpu(d_wd_merged.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wd_only.ptr, hc_dim, hc_lr, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wi_sep.ptr, hc_dim, hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));

        ScopedPlanarPackReg reg_m(d_wd_merged.ptr, wd_merged.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg reg_o(d_wd_only.ptr, wd_only.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
        ScopedPlanarPackReg reg_i(d_wi_sep.ptr, wi_sep.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(),
                                  p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_wn(wn);

        for (int rows : row_cases) {
            auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
            auto bo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
            auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);
            Buffer d_bo(bo), d_pinj(pinj);
            const size_t m_elems = size_t(rows) * size_t(n_embd);
            const size_t i_elems = size_t(rows) * size_t(hc);
            Buffer d_mix_ref(m_elems * sizeof(float)), d_mix_got(m_elems * sizeof(float));
            Buffer d_inj_ref(i_elems * sizeof(float)), d_inj_got(i_elems * sizeof(float));

            for (bool apply : {false, true}) {
                for (int im = 0; im < 4; ++im) {
                    if (im == kHasInjNullOut && !(rows == 17 || rows == 48 || rows == 64)) continue;
                    const bool has_inj = (im != kNoInj);
                    const bool sep_inj = (im == kSepInj);
                    const bool pass_out_inj = (im != kHasInjNullOut);
                    const bool want_xh = ((rows + int(apply) + im) & 1) == 0;

                    Buffer d_r_ref(r0), d_r_got(r0);
                    ck(g::memset_async(d_mix_ref.ptr, 0xFF, m_elems * sizeof(float), s));
                    ck(g::memset_async(d_mix_got.ptr, 0xFF, m_elems * sizeof(float), s));
                    ck(g::memset_async(d_inj_ref.ptr, 0xA5, i_elems * sizeof(float), s));
                    ck(g::memset_async(d_inj_got.ptr, 0xA5, i_elems * sizeof(float), s));

                    p::metal_gr_a10_b32_devlo_set_override(0);
                    const uint64_t dc_ref0 = md::gr_a10_b32_devlo_dispatch_count();
                    void* xh_ref = nullptr;
                    const bool ok_ref = p::metal_gr_a10_b32_read(
                        8, sep_inj ? d_wd_only.ptr : d_wd_merged.ptr,
                        sep_inj ? 8 : 0, sep_inj ? d_wi_sep.ptr : nullptr,
                        has_inj, 8, d_wu.ptr,
                        d_r_ref.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_mix_ref.as(), pass_out_inj ? d_inj_ref.as() : nullptr,
                        want_xh ? &xh_ref : nullptr,
                        n_embd, hc, hc_lr, rows, eps, s);
                    ck(g::stream_synchronize(s));
                    const uint64_t dc_ref_delta = md::gr_a10_b32_devlo_dispatch_count() - dc_ref0;

                    p::metal_gr_a10_b32_devlo_set_override(1);
                    const uint64_t dc_got0 = md::gr_a10_b32_devlo_dispatch_count();
                    void* xh_got = nullptr;
                    const bool ok_got = p::metal_gr_a10_b32_read(
                        8, sep_inj ? d_wd_only.ptr : d_wd_merged.ptr,
                        sep_inj ? 8 : 0, sep_inj ? d_wi_sep.ptr : nullptr,
                        has_inj, 8, d_wu.ptr,
                        d_r_got.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_mix_got.as(), pass_out_inj ? d_inj_got.as() : nullptr,
                        want_xh ? &xh_got : nullptr,
                        n_embd, hc, hc_lr, rows, eps, s);
                    ck(g::stream_synchronize(s));
                    const uint64_t dc_got_delta = md::gr_a10_b32_devlo_dispatch_count() - dc_got0;

                    if (!ok_ref || !ok_got || (want_xh && (!xh_ref || !xh_got)) ||
                        dc_ref_delta != 0 || dc_got_delta != 1) {
                        std::printf("FAIL devlo parity(ne=%d r=%d apply=%d im=%d): ok_ref=%d ok_got=%d dc_ref=%llu dc_got=%llu\n",
                                    n_embd, rows, int(apply), im, int(ok_ref), int(ok_got),
                                    static_cast<unsigned long long>(dc_ref_delta),
                                    static_cast<unsigned long long>(dc_got_delta));
                        ++bad;
                        continue;
                    }

                    auto got_r = d_r_got.read(r0.size());
                    auto ref_r = d_r_ref.read(r0.size());
                    if (std::memcmp(got_r.data(), ref_r.data(), r0.size() * sizeof(float)) != 0) {
                        std::printf("FAIL devlo parity(ne=%d r=%d apply=%d im=%d): r_io differs from stock\n",
                                    n_embd, rows, int(apply), im);
                        ++bad;
                    }

                    auto got_mix = d_mix_got.read(m_elems);
                    auto ref_mix = d_mix_ref.read(m_elems);
                    auto em = eval_parity_err(got_mix, ref_mix);
                    if (!em.finite || em.cos <= kMinCos || em.max_abs >= kMaxAbs) {
                        std::printf("FAIL devlo parity(ne=%d r=%d apply=%d im=%d) mix: fin=%d cos=%.9f max_abs=%g\n",
                                    n_embd, rows, int(apply), im, int(em.finite), em.cos, em.max_abs);
                        ++bad;
                    }

                    if (has_inj && pass_out_inj) {
                        auto got_inj = d_inj_got.read(i_elems);
                        auto ref_inj = d_inj_ref.read(i_elems);
                        auto ei = eval_parity_err(got_inj, ref_inj);
                        if (!ei.finite || ei.cos <= kMinCos || ei.max_abs >= kMaxAbs) {
                            std::printf("FAIL devlo parity(ne=%d r=%d apply=%d im=%d) inj: fin=%d cos=%.9f max_abs=%g\n",
                                        n_embd, rows, int(apply), im, int(ei.finite), ei.cos, ei.max_abs);
                            ++bad;
                        }
                    } else if (!has_inj && pass_out_inj) {
                        auto raw_inj = d_inj_got.read<uint8_t>(i_elems * sizeof(float));
                        bool touched = false;
                        for (uint8_t b : raw_inj) {
                            if (b != 0xA5) { touched = true; break; }
                        }
                        if (touched) {
                            std::printf("FAIL devlo parity(ne=%d r=%d apply=%d has_inj=0): out_inj modified\n",
                                        n_embd, rows, int(apply));
                            ++bad;
                        }
                    }

                    if (want_xh) {
                        std::vector<uint16_t> got_xh_u16(m_elems);
                        ck(g::memcpy_sync(got_xh_u16.data(), xh_got,
                                          m_elems * sizeof(uint16_t), g::kDeviceToHost));
                        for (size_t i = 0; i < m_elems; ++i) {
                            const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                            if (got_xh_u16[i] != exp_u16) {
                                std::printf("FAIL devlo parity(ne=%d r=%d apply=%d im=%d): out_xh mismatch at %zu\n",
                                            n_embd, rows, int(apply), im, i);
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

    if (md::gr_a10_b32_devlo_dispatch_count() - dc_parity0 != uint64_t(checks)) {
        std::printf("FAIL devlo parity dispatch count: delta=%llu expected=%d\n",
                    static_cast<unsigned long long>(md::gr_a10_b32_devlo_dispatch_count() - dc_parity0),
                    checks);
        ++bad;
    }

    // 5. 100 consecutive mixed-shape / flag-transition dispatches stress:
    //    cycles 33(no_inj) -> 17(inj, null out_inj) -> 49(inj) -> 64(inj) => transitions
    //    64->33->17->49->64, has_inj true->false->true, out_inj non-null->null->non-null,
    //    clearing out_mixed/out_inj/xh_cur before each verified checkpoint (#97..#100).
    {
        constexpr int n_embd = 2048;
        constexpr int hc_dim = hc * n_embd;
        constexpr int kMaxR = 64;
        const size_t max_m_elems = size_t(kMaxR) * size_t(n_embd);
        const size_t max_i_elems = size_t(kMaxR) * size_t(hc);
        auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wd.raw.data(), wd.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));
        ScopedPlanarPackReg r_wd(d_wd.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg r_wu(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        auto r0 = rand_vec(size_t(kMaxR) * size_t(hc_dim), rng, 0.8f);
        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        Buffer d_r(r0), d_wn(wn);
        Buffer d_mix(max_m_elems * sizeof(float)), d_inj(max_i_elems * sizeof(float));

        struct StressCase {
            int rows;
            bool has_inj;
            bool pass_out_inj;
        };
        constexpr StressCase kCycle[4] = {
            {33, false, true},   // 2 m_tiles, 16 tg.x, out_inj must remain 0xA5
            {17, true,  false},  // 1 m_tile,  16 tg.x, has_inj=true & out_inj=nullptr
            {49, true,  true},   // 2 m_tiles, 17 tg.x, rows0=16 rows1=1
            {64, true,  true},   // 2 m_tiles, 17 tg.x, all 34 tile_done slots active
        };
        struct RefOut {
            std::vector<float> mix;
            std::vector<float> inj;
            std::vector<uint16_t> xh;
        };
        RefOut refs[4];
        p::metal_gr_a10_b32_devlo_set_override(1);
        void* xh_base = nullptr;
        for (int ci = 0; ci < 4; ++ci) {
            const auto& sc = kCycle[ci];
            const size_t me = size_t(sc.rows) * size_t(n_embd);
            const size_t ie = size_t(sc.rows) * size_t(hc);
            ck(g::memset_async(d_mix.ptr, 0xFF, max_m_elems * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xA5, max_i_elems * sizeof(float), s));
            if (xh_base) ck(g::memset_async(xh_base, 0xFF, max_m_elems * sizeof(uint16_t), s));
            void* xh_cur = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, sc.has_inj, 8, d_wu.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(),
                sc.pass_out_inj ? d_inj.as() : nullptr, &xh_cur,
                n_embd, hc, hc_lr, sc.rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok || !xh_cur) {
                std::printf("FAIL devlo stress ref(ci=%d rows=%d)\n", ci, sc.rows);
                ++bad;
            }
            if (!xh_base) xh_base = xh_cur;
            refs[ci].mix = d_mix.read(me);
            if (sc.has_inj && sc.pass_out_inj) refs[ci].inj = d_inj.read(ie);
            refs[ci].xh.resize(me);
            if (xh_cur) {
                ck(g::memcpy_sync(refs[ci].xh.data(), xh_cur, me * sizeof(uint16_t), g::kDeviceToHost));
            }
        }

        const uint64_t dc_stress0 = md::gr_a10_b32_devlo_dispatch_count();
        bool ok_all = true;
        for (int it = 1; it <= 100; ++it) {
            const int ci = (it - 1) % 4;
            const auto& sc = kCycle[ci];
            const size_t me = size_t(sc.rows) * size_t(n_embd);
            const size_t ie = size_t(sc.rows) * size_t(hc);
            const bool verify = (it >= 97);  // full final cycle: 33 -> 17 -> 49 -> 64 (#100)
            if (verify) {
                ck(g::memset_async(d_mix.ptr, 0xFF, max_m_elems * sizeof(float), s));
                ck(g::memset_async(d_inj.ptr, 0xA5, max_i_elems * sizeof(float), s));
                if (xh_base) ck(g::memset_async(xh_base, 0xFF, max_m_elems * sizeof(uint16_t), s));
            }
            void* xh_cur = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, sc.has_inj, 8, d_wu.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(),
                sc.pass_out_inj ? d_inj.as() : nullptr, &xh_cur,
                n_embd, hc, hc_lr, sc.rows, eps, s);
            ok_all &= ok && (xh_cur != nullptr);
            if (verify) {
                ck(g::stream_synchronize(s));
                auto got_mix = d_mix.read(me);
                std::vector<uint16_t> got_xh(me);
                if (xh_cur) {
                    ck(g::memcpy_sync(got_xh.data(), xh_cur, me * sizeof(uint16_t), g::kDeviceToHost));
                }
                bool match = ok && xh_cur != nullptr &&
                             std::memcmp(got_mix.data(), refs[ci].mix.data(), me * sizeof(float)) == 0 &&
                             std::memcmp(got_xh.data(), refs[ci].xh.data(), me * sizeof(uint16_t)) == 0;
                if (sc.has_inj && sc.pass_out_inj) {
                    auto got_inj = d_inj.read(ie);
                    match &= (std::memcmp(got_inj.data(), refs[ci].inj.data(), ie * sizeof(float)) == 0);
                } else {
                    auto raw_inj = d_inj.read<uint8_t>(max_i_elems * sizeof(float));
                    for (uint8_t b : raw_inj) {
                        if (b != 0xA5) { match = false; break; }
                    }
                }
                if (!match) {
                    std::printf("FAIL devlo 100x stress at it=%d (rows=%d has_inj=%d out_inj=%d)\n",
                                it, sc.rows, int(sc.has_inj), int(sc.pass_out_inj));
                    ++bad;
                }
            }
        }
        ck(g::stream_synchronize(s));
        const uint64_t dc_stress_delta = md::gr_a10_b32_devlo_dispatch_count() - dc_stress0;
        if (!ok_all || dc_stress_delta != 100) {
            std::printf("FAIL devlo 100x stress: ok_all=%d dc_delta=%llu (expected 100)\n",
                        int(ok_all), static_cast<unsigned long long>(dc_stress_delta));
            ++bad;
        }
    }

    // 6. ICB Graph capture & 3x mutated replay with DEVLO=1 (tail & full rows: 17, 32, 33, 49, 63, 64),
    //    exercising merged/sep inject, has_inj=false (sentinel untouched), and has_inj=true + out_inj=nullptr.
    {
        constexpr int n_embd = 2048;
        constexpr int hc_dim = hc * n_embd;
        auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wu0 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        auto wd1 = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
        auto wi1 = make_q8_weight(hc_dim, hc, rng, 0.08f);
        auto wu1 = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        auto wn0 = rand_vec(size_t(hc_dim), rng, 0.2f);
        auto wn1 = rand_vec(size_t(hc_dim), rng, 0.2f);
        for (float& v : wn0) v += 1.0f;
        for (float& v : wn1) v += 1.0f;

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

        ScopedPlanarPackReg r_wd0(d_wd0.ptr, wd0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg r_wu0(d_wu0.ptr, wu0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        ScopedPlanarPackReg r_wd1(d_wd1.ptr, wd1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
        ScopedPlanarPackReg r_wi1(d_wi1.ptr, wi1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
        ScopedPlanarPackReg r_wu1(d_wu1.ptr, wu1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);
        Buffer d_wn0(wn0), d_wn1(wn1);

        p::metal_gr_a10_b32_devlo_set_override(1);
        for (int rows : {17, 32, 33, 49, 63, 64}) {
            const size_t r_elems = size_t(rows) * size_t(hc_dim);
            const size_t m_elems = size_t(rows) * size_t(n_embd);
            const size_t i_elems = size_t(rows) * size_t(hc);

            Buffer d_r_dir(r_elems * sizeof(float)), d_r_grp(r_elems * sizeof(float));
            Buffer d_ao(m_elems * sizeof(float)), d_fo(m_elems * sizeof(float));
            Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
            Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
            Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));
            Buffer d_inj_unused_dir(i_elems * sizeof(float)), d_inj_unused_grp(i_elems * sizeof(float));

            auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf,
                                 Buffer& dinj_unused, void** xh_out) -> bool {
                void* x0 = nullptr;
                void* x1 = nullptr;
                void* x2 = nullptr;
                bool ok1 = p::metal_gr_a10_b32_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                    dr.as(), nullptr, nullptr, d_wn0.as(),
                                                    dmix.as(), dinja.as(), &x0,
                                                    n_embd, hc, hc_lr, rows, eps, s);
                bool ok2 = p::metal_gr_a10_b32_read(8, d_wd0.ptr, 0, nullptr, false, 8, d_wu0.ptr,
                                                    dr.as(), d_ao.as(), dinja.as(), d_wn0.as(),
                                                    dmix.as(), dinj_unused.as(), &x1,
                                                    n_embd, hc, hc_lr, rows, eps, s);
                bool ok3 = p::metal_gr_a10_b32_read(8, d_wd0.ptr, 0, nullptr, true, 8, d_wu0.ptr,
                                                    dr.as(), d_fo.as(), dinja.as(), d_wn0.as(),
                                                    dmix.as(), nullptr, &x2,
                                                    n_embd, hc, hc_lr, rows, eps, s);
                bool ok4 = p::metal_gr_a10_b32_read(8, d_wd1.ptr, 8, d_wi1.ptr, true, 8, d_wu1.ptr,
                                                    dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                                    dmix.as(), dinjf.as(), xh_out,
                                                    n_embd, hc, hc_lr, rows, eps, s);
                return ok1 && ok2 && ok3 && ok4 && x0 != nullptr && x1 != nullptr && x2 != nullptr &&
                       *xh_out != nullptr;
            };

            const uint64_t dc_icb0 = md::gr_a10_b32_devlo_dispatch_count();
            void* xh_grp = nullptr;
            g::Graph gr{};
            ck(g::begin_capture(s));
            const bool cap_ok =
                run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, d_inj_unused_grp, &xh_grp);
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL devlo ICB capture (rows=%d)\n", rows);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));

            std::vector<float> prev_mix;
            for (int rep = 0; rep < 3; ++rep) {
                auto r_mut = rand_vec(r_elems, rng, 0.7f);
                auto ao_mut = rand_vec(m_elems, rng, 0.4f);
                auto fo_mut = rand_vec(m_elems, rng, 0.4f);
                d_ao.put(ao_mut.data(), m_elems * sizeof(float));
                d_fo.put(fo_mut.data(), m_elems * sizeof(float));

                d_r_dir.put(r_mut.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_inj_unused_dir.ptr, 0xA5, i_elems * sizeof(float), s));
                void* xh_dir = nullptr;
                if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, d_inj_unused_dir, &xh_dir)) {
                    std::printf("FAIL devlo ICB eager (rows=%d rep=%d)\n", rows, rep);
                    ++bad;
                    break;
                }
                ck(g::stream_synchronize(s));
                auto eager_r = d_r_dir.read(r_elems);
                auto eager_mix = d_mix_dir.read(m_elems);
                auto eager_inja = d_inja_dir.read(i_elems);
                auto eager_injf = d_injf_dir.read(i_elems);
                std::vector<uint16_t> eager_xh(m_elems);
                ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                d_r_grp.put(r_mut.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_inj_unused_grp.ptr, 0xA5, i_elems * sizeof(float), s));
                ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));

                auto got_r = d_r_grp.read(r_elems);
                auto got_mix = d_mix_grp.read(m_elems);
                auto got_inja = d_inja_grp.read(i_elems);
                auto got_injf = d_injf_grp.read(i_elems);
                auto got_unused = d_inj_unused_grp.read<uint8_t>(i_elems * sizeof(float));
                std::vector<uint16_t> got_xh(m_elems);
                ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                bool unused_ok = true;
                for (uint8_t b : got_unused) {
                    if (b != 0xA5) { unused_ok = false; break; }
                }
                if (!unused_ok ||
                    std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL devlo ICB replay (rows=%d rep=%d): mismatch or unused out_inj touched (unused_ok=%d)\n",
                                rows, rep, int(unused_ok));
                    ++bad;
                }
                if (rep > 0 && std::memcmp(got_mix.data(), prev_mix.data(), m_elems * sizeof(float)) == 0) {
                    std::printf("FAIL devlo ICB replay (rows=%d rep=%d): mutated inputs produced identical output\n",
                                rows, rep);
                    ++bad;
                }
                prev_mix = std::move(got_mix);
            }
            const uint64_t dc_icb_delta = md::gr_a10_b32_devlo_dispatch_count() - dc_icb0;
            if (dc_icb_delta != 16) {
                std::printf("FAIL devlo ICB dispatch count (rows=%d): delta=%llu expected=16\n",
                            rows, static_cast<unsigned long long>(dc_icb_delta));
                ++bad;
            }

            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 devlo parity (%d cases vs stock, n_embd=512/1024/1536/2048, "
                    "rows=17/24/32/33/48/49/63/64, cos>%.5f, max_abs<%.3g, real devlo dc verified), "
                    "100x mixed-shape stress (33/17/49/64, inj/null transitions), and "
                    "ICB 3x mutated replay (rows=17/32/33/49/63/64, 4-step chain)\n",
                    checks, kMinCos, kMaxAbs);
    }
    return bad;
}

int test_r127_policy_gates(g::Stream s, bool is_a10, bool has_m4) {
    int bad = 0;
    ScopedR127Override restore_r127(-1);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride restore_devlo(-1);
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL r127 policy: %s\n", msg);
            ++bad;
        }
    };

    const int env_r127 = md::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R127");
    const bool expect_r127 =
        (env_r127 >= 0) ? (env_r127 != 0) : md::metal_tier_defaults_now().gr_a10_b32_r127;
    p::metal_gr_a10_b32_r127_set_override(-1);
    expect(md::gr_a10_b32_r127_flag_on() == expect_r127,
           "default R127 flag must match explicit env or metal_tier_defaults_now().gr_a10_b32_r127");
    expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
           "initial R127 scratch must be 0 bytes");

    // Synthetic hw_topo tier policy checks when STRATA_METAL_GR_A10_B32_R127 is unset.
    if (env_r127 < 0) {
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const md::MetalHwTopo ultra_96g  = make_topo(true,  17, 48,  96);
        const md::MetalHwTopo ultra_256g = make_topo(true,  17, 64, 256);
        const md::MetalHwTopo pro_64g    = make_topo(true,  17, 20,  64);
        const md::MetalHwTopo max_40c    = make_topo(true,  17, 40, 128);
        const md::MetalHwTopo m5_16g     = make_topo(true,  17,  8,  16);
        const md::MetalHwTopo m4_16g     = make_topo(false, 16, 10,  16);
        const md::MetalHwTopo a11_256g   = make_topo(true,  18, 64, 256);

        p::metal_gr_a10_b32_set_override(0);
        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {ultra_96g, ultra_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(md::gr_a10_b32_r127_flag_on(), "apple10-ultra-96g+ with autotune=1 must enable R127 flag");
        }
        md::set_metal_autotune_override_for_test(0);
        md::set_hw_topo_override_for_test(&ultra_256g);
        expect(!md::gr_a10_b32_r127_flag_on(), "apple10-ultra-96g+ with autotune=0 must roll R127 back to OFF");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
               "autotune=0 warm must allocate 0 R127 bytes");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::gr_a10_b32_r127_flag_on(), "non-Ultra tier must keep R127 flag OFF by default");
            expect(!p::metal_gr_a10_b32_r127_enabled(), "non-Ultra tier must keep R127 disabled");
            p::warm_gr_a10_b32_pipelines();
            expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
                   "non-Ultra warm must allocate 0 R127 bytes");
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        p::metal_gr_a10_b32_set_override(-1);
    }

    // Override(0): OFF, max_rows==64, 0 bytes allocated.
    p::metal_gr_a10_b32_set_override(0);
    p::metal_gr_a10_b32_r127_set_override(0);
    expect(!md::gr_a10_b32_r127_flag_on(), "R127 override(0) must clear flag");
    expect(!p::metal_gr_a10_b32_r127_enabled(), "R127 override(0) must disable R127");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "max_rows() must be 64 when R127 and R256 are OFF");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
           "R127 override(0) warm must allocate 0 R127 bytes");

    // Override(1) with B32=0: must stay OFF, max_rows==64, 0 bytes.
    p::metal_gr_a10_b32_r127_set_override(1);
    expect(md::gr_a10_b32_r127_flag_on(), "R127 override(1) must set flag");
    p::metal_gr_a10_b32_set_override(0);
    expect(!p::metal_gr_a10_b32_r127_enabled(), "B32=0 + R127=1 must keep R127 disabled");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "B32=0 + R127=1 must keep max_rows==64");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
           "B32=0 + R127=1 warm must allocate 0 R127 bytes");

    // optimize=false + R127=1: must stay OFF, max_rows==64, 0 bytes.
    p::metal_gr_a10_b32_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_b32_r127_enabled(), "optimize=false + R127=1 must keep R127 disabled");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "optimize=false must keep max_rows==64");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
           "optimize=false + R127=1 warm must allocate 0 R127 bytes");
    g::metal::set_optimize(true);

    // Non-Metal4Mpp + R127=1: must stay OFF, max_rows==64, 0 bytes.
    for (int mm_mode : {0, 1}) {
        md::set_mm_backend_for_test(mm_mode);
        expect(!p::metal_gr_a10_b32_r127_enabled(), "non-Metal4Mpp + R127=1 must stay disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Metal4Mpp must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
               "non-Metal4Mpp + R127=1 warm must allocate 0 R127 bytes");
    }
    md::set_mm_backend_for_test(-1);

    // Non-Apple10 + R127=1: must stay OFF, max_rows==64, 0 bytes.
    {
        md::MetalHwTopo fake = md::hw_topo();
        fake.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake);
        p::metal_gr_a10_b32_set_override(1);
        expect(!p::metal_gr_a10_b32_r127_enabled(), "non-Apple10 + R127=1 must stay disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Apple10 must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
               "non-Apple10 + R127=1 warm must allocate 0 R127 bytes");
        p::metal_gr_a10_b32_set_override(0);
        md::set_hw_topo_override_for_test(nullptr);
    }

    // Real HW gate & R256 > R127 > 64 precedence.
    p::metal_gr_a10_b32_set_override(1);
    if (!is_a10 || !has_m4) {
        expect(!p::metal_gr_a10_b32_r127_enabled(), "non-Apple10 HW must keep R127 disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Apple10 HW must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
               "non-Apple10 HW must allocate 0 R127 bytes");
    } else {
        expect(p::metal_gr_a10_b32_r127_enabled(), "Apple10 + B32=1 + R127=1 must enable R127");
        expect(p::metal_gr_a10_b32_max_rows() == 127, "Apple10 + B32=1 + R127=1 + R256=0 must report max_rows==127");
        // R256=1 must strictly take precedence over R127=1.
        p::metal_gr_a10_b32_r256_set_override(1);
        expect(p::metal_gr_a10_b32_max_rows() == 256, "R256=1 must override R127=1 and report max_rows==256");
        p::metal_gr_a10_b32_r256_set_override(0);
        expect(p::metal_gr_a10_b32_max_rows() == 127, "R256=0 + R127=1 must restore max_rows==127");
        // Turning R127=0 restores max_rows==64 and rejects rows > 64 without allocating R127 scratch.
        p::metal_gr_a10_b32_r127_set_override(0);
        expect(p::metal_gr_a10_b32_max_rows() == 64, "R127=0 + R256=0 must restore max_rows==64");
        for (int bad_r : {65, 127, 128}) {
            void* xh = reinterpret_cast<void*>(0x1);
            expect(!p::metal_gr_a10_b32_read(8, nullptr, 0, nullptr, true, 8, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &xh,
                                             2048, 4, 256, bad_r, 1e-6f, s) && xh == nullptr,
                   "R127=0 + R256=0 must reject rows > 64");
        }
        expect(md::gr_a10_b32_r127_scratch_allocated_bytes() == 0,
               "R127=0 rejected calls must allocate 0 R127 bytes");
    }

    p::metal_gr_a10_b32_set_override(-1);
    p::metal_gr_a10_b32_r127_set_override(-1);
    expect(md::gr_a10_b32_r127_flag_on() == expect_r127,
           "R127 override(-1) must restore env/tier default");

    if (bad == 0) {
        std::printf("PASS r127 policy gates (tier default, autotune=0, precedence 256>127>64, B32=0/optimize=0/non-Metal4Mpp/non-Apple10, 0-byte R127 scratch)\n");
    }
    return bad;
}

int test_r256_policy_gates(g::Stream s, bool is_a10, bool has_m4) {
    int bad = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override restore_r256(-1);
    ScopedDevloOverride restore_devlo(-1);
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL r256 policy: %s\n", msg);
            ++bad;
        }
    };

    const int env_r256 = md::parse_optional_bool_env("STRATA_METAL_GR_A10_B32_R256");
    const bool expect_r256 = (env_r256 == 1);
    p::metal_gr_a10_b32_r256_set_override(-1);
    expect(md::gr_a10_b32_r256_flag_on() == expect_r256,
           "default R256 flag must be false unless STRATA_METAL_GR_A10_B32_R256=1");
    expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
           "initial R256 scratch must be 0 bytes");

    // Override(0): OFF, max_rows==64, 0 bytes allocated.
    p::metal_gr_a10_b32_set_override(0);
    p::metal_gr_a10_b32_r256_set_override(0);
    expect(!md::gr_a10_b32_r256_flag_on(), "R256 override(0) must clear flag");
    expect(!p::metal_gr_a10_b32_r256_enabled(), "R256 override(0) must disable R256");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "max_rows() must be 64 when R256 is OFF");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
           "R256 override(0) warm must allocate 0 R256 bytes");

    // Override(1) with B32=0: must stay OFF, max_rows==64, 0 bytes.
    p::metal_gr_a10_b32_r256_set_override(1);
    expect(md::gr_a10_b32_r256_flag_on(), "R256 override(1) must set flag");
    p::metal_gr_a10_b32_set_override(0);
    expect(!p::metal_gr_a10_b32_r256_enabled(), "B32=0 + R256=1 must keep R256 disabled");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "B32=0 + R256=1 must keep max_rows==64");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
           "B32=0 + R256=1 warm must allocate 0 R256 bytes");

    // optimize=false + R256=1: must stay OFF, max_rows==64, 0 bytes.
    p::metal_gr_a10_b32_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_gr_a10_b32_r256_enabled(), "optimize=false + R256=1 must keep R256 disabled");
    expect(p::metal_gr_a10_b32_max_rows() == 64, "optimize=false must keep max_rows==64");
    p::warm_gr_a10_b32_pipelines();
    expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
           "optimize=false + R256=1 warm must allocate 0 R256 bytes");
    g::metal::set_optimize(true);

    // Non-Metal4Mpp + R256=1: must stay OFF, max_rows==64, 0 bytes.
    for (int mm_mode : {0, 1}) {
        md::set_mm_backend_for_test(mm_mode);
        expect(!p::metal_gr_a10_b32_r256_enabled(), "non-Metal4Mpp + R256=1 must stay disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Metal4Mpp must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
               "non-Metal4Mpp + R256=1 warm must allocate 0 R256 bytes");
    }
    md::set_mm_backend_for_test(-1);

    // Non-Apple10 + R256=1: must stay OFF, max_rows==64, 0 bytes.
    {
        md::MetalHwTopo fake = md::hw_topo();
        fake.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake);
        p::metal_gr_a10_b32_set_override(1);
        expect(!p::metal_gr_a10_b32_r256_enabled(), "non-Apple10 + R256=1 must stay disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Apple10 must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
               "non-Apple10 + R256=1 warm must allocate 0 R256 bytes");
        p::metal_gr_a10_b32_set_override(0);
        md::set_hw_topo_override_for_test(nullptr);
    }

    // Real HW gate: non-Apple10 stays OFF with 0 bytes; Apple10 enables and reports max_rows==256.
    p::metal_gr_a10_b32_set_override(1);
    if (!is_a10 || !has_m4) {
        expect(!p::metal_gr_a10_b32_r256_enabled(), "non-Apple10 HW must keep R256 disabled");
        expect(p::metal_gr_a10_b32_max_rows() == 64, "non-Apple10 HW must keep max_rows==64");
        p::warm_gr_a10_b32_pipelines();
        expect(md::gr_a10_b32_r256_scratch_allocated_bytes() == 0,
               "non-Apple10 HW must allocate 0 R256 bytes");
    } else {
        expect(p::metal_gr_a10_b32_r256_enabled(), "Apple10 + B32=1 + R256=1 must enable R256");
        expect(p::metal_gr_a10_b32_max_rows() == 256, "Apple10 + B32=1 + R256=1 must report max_rows==256");
        // Verify turning R256 back OFF restores max_rows==64 and rejects rows=65, 240 without allocating R256 scratch.
        p::metal_gr_a10_b32_r256_set_override(0);
        expect(p::metal_gr_a10_b32_max_rows() == 64, "R256=0 must restore max_rows==64");
        for (int bad_r : {65, 240}) {
            void* xh = reinterpret_cast<void*>(0x1);
            expect(!p::metal_gr_a10_b32_read(8, nullptr, 0, nullptr, true, 8, nullptr,
                                             nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &xh,
                                             2048, 4, 256, bad_r, 1e-6f, s) && xh == nullptr,
                   "R256=0 must reject rows > 64");
        }
    }

    p::metal_gr_a10_b32_set_override(-1);
    p::metal_gr_a10_b32_r256_set_override(-1);
    expect(md::gr_a10_b32_r256_flag_on() == expect_r256,
           "R256 override(-1) must restore env default");

    if (bad == 0) {
        std::printf("PASS r256 policy gates (default-OFF, max_rows=64/256, B32=0/optimize=0/non-Metal4Mpp/non-Apple10, override 0/1/-1, 0-byte R256 scratch)\n");
    }
    return bad;
}

int test_apple10_r127_parity_and_stress(g::Stream s) {
    int bad = 0;
    int checks = 0;
    ScopedR127Override restore_r127(-1);
    ScopedR256Override force_r256_off(0);
    ScopedDevloOverride restore_devlo(-1);
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    constexpr float kRelTol = 3e-3f;
    constexpr double kMinCos = 0.999999;
    std::mt19937 rng(20261227u);

    p::metal_gr_a10_b32_set_override(1);

    // 1. After all legacy 64-row tests ran with R127=0, R127 scratch must still be 0 bytes.
    if (md::gr_a10_b32_r127_scratch_allocated_bytes() != 0) {
        std::printf("FAIL r127: expected 0 R127 bytes before enabling R127, got %zu\n",
                    md::gr_a10_b32_r127_scratch_allocated_bytes());
        ++bad;
    }

    auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

    Buffer d_wd_merged(wd_merged.raw.size()), d_wd_only(wd_only.raw.size());
    Buffer d_wi_sep(wi_sep.raw.size()), d_wu(wu.raw.size());
    d_wd_merged.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_only.put(wd_only.raw.data(), wd_only.raw.size());
    d_wi_sep.put(wi_sep.raw.data(), wi_sep.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());

    p::repack_q8_0_to_k8_inplace_gpu(d_wd_merged.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd_only.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi_sep.ptr, hc_dim, hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
    ck(g::stream_synchronize(s));

    ScopedPlanarPackReg reg_m(d_wd_merged.ptr, wd_merged.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg reg_o(d_wd_only.ptr, wd_only.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg reg_i(d_wi_sep.ptr, wi_sep.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    Buffer d_wn(wn);

    // 2. Un-warmed R127 inside Metal ICB capture must reject cleanly with 0 R127 bytes allocated.
    {
        constexpr int cap_rows = 96;
        Buffer d_r(size_t(cap_rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(cap_rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(cap_rows) * size_t(hc) * sizeof(float));
        p::metal_gr_a10_b32_r127_set_override(1);
        p::metal_gr_a10_b32_devlo_set_override(0);
        g::Graph gr{};
        ck(g::begin_capture(s));
        void* xh = reinterpret_cast<void*>(0x1);
        const bool cap_ok = p::metal_gr_a10_b32_read(
            8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, cap_rows, eps, s);
        ck(g::end_capture(s, &gr));
        g::graph_destroy(gr);
        if (cap_ok || xh != nullptr || md::gr_a10_b32_r127_scratch_allocated_bytes() != 0) {
            std::printf("FAIL r127 unwarmed capture: ok=%d xh=%p bytes=%zu\n",
                        int(cap_ok), xh, md::gr_a10_b32_r127_scratch_allocated_bytes());
            ++bad;
        }
    }

    // 3. Warm R127 (stock first, then +devlo) and verify exact right-sized scratch accounting,
    //    0 B R256 scratch, and strict rejection of rows=128 (so R>=128 stays on gr_mpp_i8).
    const size_t legacy_devlo_before = p::metal_gr_a10_b32_devlo_scratch_allocated_bytes();
    p::metal_gr_a10_b32_r127_set_override(1);
    p::metal_gr_a10_b32_devlo_set_override(0);
    p::warm_gr_a10_b32_pipelines();
    if (md::gr_a10_b32_r127_scratch_allocated_bytes() != kExpectedR127ScratchBytes) {
        std::printf("FAIL r127 main scratch size: got %zu, expected %zu\n",
                    md::gr_a10_b32_r127_scratch_allocated_bytes(), kExpectedR127ScratchBytes);
        ++bad;
    }
    p::metal_gr_a10_b32_devlo_set_override(1);
    p::warm_gr_a10_b32_pipelines();
    if (md::gr_a10_b32_r127_scratch_allocated_bytes() !=
        (kExpectedR127ScratchBytes + kExpectedR127DevloScratchBytes)) {
        std::printf("FAIL r127+devlo scratch size: got %zu, expected %zu\n",
                    md::gr_a10_b32_r127_scratch_allocated_bytes(),
                    kExpectedR127ScratchBytes + kExpectedR127DevloScratchBytes);
        ++bad;
    }
    if (p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() != legacy_devlo_before) {
        std::printf("FAIL r127 warm mutated legacy devlo scratch size\n");
        ++bad;
    }
    if (md::gr_a10_b32_r256_scratch_allocated_bytes() != 0) {
        std::printf("FAIL r127 warm allocated R256 scratch: %zu bytes\n",
                    md::gr_a10_b32_r256_scratch_allocated_bytes());
        ++bad;
    }
    {
        Buffer d_r(size_t(128) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(128) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(128) * size_t(hc) * sizeof(float));
        void* xh = reinterpret_cast<void*>(0x1);
        const bool ok128 = p::metal_gr_a10_b32_read(
            8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, 128, eps, s);
        if (ok128 || xh != nullptr) {
            std::printf("FAIL r127 accepted rows=128 when r256=0\n");
            ++bad;
        }
    }

    // 4. Full GPU parity vs FP64 CPU reference for rows={32, 64, 65, 68, 80, 96, 112, 127},
    //    devlo={0, 1}, apply={0, 1}, has_inj={none, merged, sep}, out_xh != nullptr.
    const int row_cases[] = {32, 64, 65, 68, 80, 96, 112, 127};
    enum InjMode { kNoInj = 0, kMergedInj = 1, kSepInj = 2 };

    for (int rows : row_cases) {
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        auto bo = rand_vec(m_elems, rng, 0.5f);
        auto pinj = rand_vec(i_elems, rng, 1.0f);
        Buffer d_bo(bo), d_pinj(pinj);
        Buffer d_mix(m_elems * sizeof(float)), d_inj(i_elems * sizeof(float));

        for (bool apply : {false, true}) {
            for (int im = 0; im < 3; ++im) {
                const bool has_inj = (im != kNoInj);
                const bool sep_inj = (im == kSepInj);

                std::vector<float> r_ref, inj_ref, mix_ref;
                run_fp64_gr_ref(r0, bo, pinj, wn,
                                sep_inj ? wd_only.fp32 : wd_merged.fp32,
                                sep_inj ? wi_sep.fp32 : std::vector<float>{},
                                wu.fp32,
                                apply, has_inj, sep_inj,
                                n_embd, hc, hc_lr, rows, eps,
                                r_ref, inj_ref, mix_ref);

                for (int devlo : {0, 1}) {
                    p::metal_gr_a10_b32_devlo_set_override(devlo);
                    Buffer d_r(r0);
                    ck(g::memset_async(d_mix.ptr, 0xFF, m_elems * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xA5, i_elems * sizeof(float), s));
                    const uint64_t dc0 = md::gr_a10_b32_devlo_dispatch_count();
                    void* out_xh = nullptr;
                    const bool ok = p::metal_gr_a10_b32_read(
                        8, sep_inj ? d_wd_only.ptr : d_wd_merged.ptr,
                        sep_inj ? 8 : 0, sep_inj ? d_wi_sep.ptr : nullptr,
                        has_inj, 8, d_wu.ptr,
                        d_r.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                        n_embd, hc, hc_lr, rows, eps, s);
                    ck(g::stream_synchronize(s));
                    const uint64_t dc_delta = md::gr_a10_b32_devlo_dispatch_count() - dc0;

                    if (!ok || out_xh == nullptr || dc_delta != uint64_t(devlo)) {
                        std::printf("FAIL r127 parity(r=%d devlo=%d apply=%d im=%d): ok=%d xh=%p dc=%llu\n",
                                    rows, devlo, int(apply), im, int(ok), out_xh,
                                    static_cast<unsigned long long>(dc_delta));
                        ++bad;
                        continue;
                    }

                    auto got_r = d_r.read(r_elems);
                    if (!apply) {
                        if (std::memcmp(got_r.data(), r0.data(), r_elems * sizeof(float)) != 0) {
                            std::printf("FAIL r127 parity(r=%d devlo=%d apply=0 im=%d): r_io modified\n",
                                        rows, devlo, im);
                            ++bad;
                        }
                    } else {
                        auto er = eval_l2_err(got_r, r_ref);
                        if (!er.finite || er.max_abs > 1e-4f) {
                            std::printf("FAIL r127 parity(r=%d devlo=%d apply=1 im=%d) r_io: fin=%d max_abs=%g\n",
                                        rows, devlo, im, int(er.finite), er.max_abs);
                            ++bad;
                        }
                    }

                    auto got_mix = d_mix.read(m_elems);
                    auto em = eval_l2_err(got_mix, mix_ref);
                    auto em_cos = eval_parity_err(got_mix, mix_ref);
                    if (!em.finite || em.rel_err >= kRelTol || em_cos.cos < kMinCos) {
                        std::printf("FAIL r127 parity(r=%d devlo=%d apply=%d im=%d) mix: fin=%d rel=%.3e cos=%.7f\n",
                                    rows, devlo, int(apply), im, int(em.finite), em.rel_err, em_cos.cos);
                        ++bad;
                    }

                    if (has_inj) {
                        auto got_inj = d_inj.read(i_elems);
                        auto ei = eval_l2_err(got_inj, inj_ref);
                        auto ei_cos = eval_parity_err(got_inj, inj_ref);
                        if (!ei.finite || ei.rel_err >= kRelTol || ei_cos.cos < kMinCos) {
                            std::printf("FAIL r127 parity(r=%d devlo=%d apply=%d im=%d) inj: fin=%d rel=%.3e cos=%.7f\n",
                                        rows, devlo, int(apply), im, int(ei.finite), ei.rel_err, ei_cos.cos);
                            ++bad;
                        }
                    } else {
                        auto raw_inj = d_inj.read<uint8_t>(i_elems * sizeof(float));
                        bool touched = false;
                        for (uint8_t b : raw_inj) {
                            if (b != 0xA5) { touched = true; break; }
                        }
                        if (touched) {
                            std::printf("FAIL r127 parity(r=%d devlo=%d apply=%d has_inj=0): out_inj modified\n",
                                        rows, devlo, int(apply));
                            ++bad;
                        }
                    }

                    std::vector<uint16_t> got_xh(m_elems);
                    ck(g::memcpy_sync(got_xh.data(), out_xh, m_elems * sizeof(uint16_t), g::kDeviceToHost));
                    for (size_t i = 0; i < m_elems; ++i) {
                        const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                        if (got_xh[i] != exp_u16) {
                            std::printf("FAIL r127 parity(r=%d devlo=%d apply=%d im=%d): out_xh mismatch at %zu\n",
                                        rows, devlo, int(apply), im, i);
                            ++bad;
                            break;
                        }
                    }
                    ++checks;
                }
            }
        }
    }

    // 5. Outlier |x|=1000 stress at rows={65, 96, 127} (devlo=0 and devlo=1): 0 NaN/Inf.
    for (int rows : {65, 96, 127}) {
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        auto bo = rand_vec(m_elems, rng, 0.5f);
        auto pinj = rand_vec(i_elems, rng, 1.0f);
        for (size_t i = 0; i < r_elems; i += 37) r0[i] = ((i & 1) ? 1000.0f : -1000.0f);
        for (size_t i = 0; i < m_elems; i += 29) bo[i] = ((i & 1) ? -1000.0f : 1000.0f);
        for (size_t i = 0; i < i_elems; i += 7) pinj[i] = ((i & 1) ? 1000.0f : -1000.0f);
        Buffer d_bo(bo), d_pinj(pinj);
        Buffer d_mix(m_elems * sizeof(float)), d_inj(i_elems * sizeof(float));

        for (int devlo : {0, 1}) {
            p::metal_gr_a10_b32_devlo_set_override(devlo);
            Buffer d_r(r0);
            void* out_xh = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                n_embd, hc, hc_lr, rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok || !out_xh) {
                std::printf("FAIL r127 outlier(r=%d devlo=%d): read failed\n", rows, devlo);
                ++bad;
                continue;
            }
            auto got_r = d_r.read(r_elems);
            auto got_mix = d_mix.read(m_elems);
            auto got_inj = d_inj.read(i_elems);
            std::vector<uint16_t> got_xh(m_elems);
            ck(g::memcpy_sync(got_xh.data(), out_xh, m_elems * sizeof(uint16_t), g::kDeviceToHost));

            int non_finite = 0;
            for (float v : got_r) if (!std::isfinite(v)) ++non_finite;
            for (float v : got_mix) if (!std::isfinite(v)) ++non_finite;
            for (float v : got_inj) if (!std::isfinite(v)) ++non_finite;
            for (uint16_t h : got_xh) if ((h & 0x7C00u) == 0x7C00u) ++non_finite;
            if (non_finite > 0) {
                std::printf("FAIL r127 outlier(r=%d devlo=%d): %d NaN/Inf values\n",
                            rows, devlo, non_finite);
                ++bad;
            }
        }
    }

    // 6. Unsynchronized back-to-back mixed-shape GPU-only burst under devlo=1 across all
    //    4 * 17 = 68 tile_done slots (proving tile_done self-reset without host sync).
    p::metal_gr_a10_b32_devlo_set_override(1);
    {
        constexpr int kMaxR = 127;
        const size_t max_r_elems = size_t(kMaxR) * size_t(hc_dim);
        const size_t max_m_elems = size_t(kMaxR) * size_t(n_embd);
        const size_t max_i_elems = size_t(kMaxR) * size_t(hc);
        auto r0 = rand_vec(max_r_elems, rng, 0.8f);
        Buffer d_r(r0);
        Buffer d_mix(max_m_elems * sizeof(float)), d_inj(max_i_elems * sizeof(float));

        auto capture_single_ref = [&](int rows, std::vector<float>& ref_mix,
                                      std::vector<float>& ref_inj,
                                      std::vector<uint16_t>& ref_xh) -> bool {
            const size_t me = size_t(rows) * size_t(n_embd);
            const size_t ie = size_t(rows) * size_t(hc);
            ck(g::memset_async(d_mix.ptr, 0xFF, max_m_elems * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xA5, max_i_elems * sizeof(float), s));
            void* out_xh = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                n_embd, hc, hc_lr, rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok || !out_xh) return false;
            ref_mix = d_mix.read(me);
            ref_inj = d_inj.read(ie);
            ref_xh.resize(me);
            ck(g::memcpy_sync(ref_xh.data(), out_xh, me * sizeof(uint16_t), g::kDeviceToHost));
            return true;
        };

        std::vector<float> ref_mix_127, ref_inj_127, ref_mix_96, ref_inj_96;
        std::vector<uint16_t> ref_xh_127, ref_xh_96;
        if (!capture_single_ref(127, ref_mix_127, ref_inj_127, ref_xh_127) ||
            !capture_single_ref(96, ref_mix_96, ref_inj_96, ref_xh_96)) {
            std::printf("FAIL r127 unsync burst: single-call reference capture failed\n");
            ++bad;
        } else {
            auto run_unsync_burst = [&](const char* tag, const int* seq, size_t count,
                                        const std::vector<float>& ref_mix,
                                        const std::vector<float>& ref_inj,
                                        const std::vector<uint16_t>& ref_xh) {
                const int final_rows = seq[count - 1];
                const size_t me = size_t(final_rows) * size_t(n_embd);
                const size_t ie = size_t(final_rows) * size_t(hc);
                const uint64_t dc0 = md::gr_a10_b32_devlo_dispatch_count();
                void* final_xh = nullptr;
                bool ok_all = true;
                for (size_t i = 0; i < count; ++i) {
                    if (i + 1 == count) {
                        ck(g::memset_async(d_mix.ptr, 0xFF, me * sizeof(float), s));
                        ck(g::memset_async(d_inj.ptr, 0xA5, ie * sizeof(float), s));
                    }
                    void* xh_cur = nullptr;
                    const bool ok = p::metal_gr_a10_b32_read(
                        8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                        d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh_cur,
                        n_embd, hc, hc_lr, seq[i], eps, s);
                    ok_all &= (ok && xh_cur != nullptr);
                    final_xh = xh_cur;
                }
                ck(g::stream_synchronize(s));
                const uint64_t dc_delta = md::gr_a10_b32_devlo_dispatch_count() - dc0;
                if (!ok_all || !final_xh || dc_delta != uint64_t(count)) {
                    std::printf("FAIL r127 unsync burst(%s): ok_all=%d dc_delta=%llu expected=%zu\n",
                                tag, int(ok_all), static_cast<unsigned long long>(dc_delta), count);
                    ++bad;
                    return;
                }
                auto got_mix = d_mix.read(me);
                auto got_inj = d_inj.read(ie);
                std::vector<uint16_t> got_xh(me);
                ck(g::memcpy_sync(got_xh.data(), final_xh, me * sizeof(uint16_t), g::kDeviceToHost));
                if (std::memcmp(got_mix.data(), ref_mix.data(), me * sizeof(float)) != 0 ||
                    std::memcmp(got_inj.data(), ref_inj.data(), ie * sizeof(float)) != 0 ||
                    std::memcmp(got_xh.data(), ref_xh.data(), me * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL r127 unsync burst(%s): final output differs from single-call ref\n",
                                tag);
                    ++bad;
                }
            };

            constexpr int kBurst127[10] = {127, 65, 96, 112, 68, 80, 32, 17, 96, 127};
            constexpr int kBurst96[6]   = {127, 80, 65, 112, 68, 96};
            run_unsync_burst("10x_mixed_to_127", kBurst127, std::size(kBurst127),
                             ref_mix_127, ref_inj_127, ref_xh_127);
            run_unsync_burst("6x_mixed_to_96", kBurst96, std::size(kBurst96),
                             ref_mix_96, ref_inj_96, ref_xh_96);
        }
    }

    // 7. Warmed R127 Metal ICB Graph capture & 3x mutated replay at rows=127 for devlo=0 and devlo=1.
    {
        constexpr int rows = 127;
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);

        Buffer d_r_dir(r_elems * sizeof(float)), d_r_grp(r_elems * sizeof(float));
        Buffer d_ao(m_elems * sizeof(float)), d_fo(m_elems * sizeof(float));
        Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
        Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
        Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

        auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
            void* x0 = nullptr;
            void* x1 = nullptr;
            bool ok1 = p::metal_gr_a10_b32_read(8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                dr.as(), nullptr, nullptr, d_wn.as(),
                                                dmix.as(), dinja.as(), &x0,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok2 = p::metal_gr_a10_b32_read(8, d_wd_only.ptr, 8, d_wi_sep.ptr, true, 8, d_wu.ptr,
                                                dr.as(), d_ao.as(), dinja.as(), d_wn.as(),
                                                dmix.as(), dinjf.as(), &x1,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok3 = p::metal_gr_a10_b32_read(8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                dr.as(), d_fo.as(), dinjf.as(), d_wn.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s);
            return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
        };

        for (int devlo : {0, 1}) {
            p::metal_gr_a10_b32_devlo_set_override(devlo);
            void* xh_grp = nullptr;
            g::Graph gr{};
            ck(g::begin_capture(s));
            const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL r127 ICB capture (rows=%d devlo=%d)\n", rows, devlo);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));

            std::vector<float> prev_mix;
            for (int rep = 0; rep < 3; ++rep) {
                auto r_mut = rand_vec(r_elems, rng, 0.7f);
                auto ao_mut = rand_vec(m_elems, rng, 0.4f);
                auto fo_mut = rand_vec(m_elems, rng, 0.4f);
                d_ao.put(ao_mut.data(), m_elems * sizeof(float));
                d_fo.put(fo_mut.data(), m_elems * sizeof(float));

                d_r_dir.put(r_mut.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                void* xh_dir = nullptr;
                if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
                    std::printf("FAIL r127 ICB eager (rows=%d devlo=%d rep=%d)\n", rows, devlo, rep);
                    ++bad;
                    break;
                }
                ck(g::stream_synchronize(s));
                auto eager_r = d_r_dir.read(r_elems);
                auto eager_mix = d_mix_dir.read(m_elems);
                auto eager_inja = d_inja_dir.read(i_elems);
                auto eager_injf = d_injf_dir.read(i_elems);
                std::vector<uint16_t> eager_xh(m_elems);
                ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                d_r_grp.put(r_mut.data(), r_elems * sizeof(float));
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
                    std::printf("FAIL r127 ICB replay (rows=%d devlo=%d rep=%d): not bitwise identical to eager\n",
                                rows, devlo, rep);
                    ++bad;
                }
                if (rep > 0 && std::memcmp(got_mix.data(), prev_mix.data(), m_elems * sizeof(float)) == 0) {
                    std::printf("FAIL r127 ICB replay (rows=%d devlo=%d rep=%d): mutated inputs produced identical output\n",
                                rows, devlo, rep);
                    ++bad;
                }
                prev_mix = std::move(got_mix);
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 R127 parity (%d cases, rows=32/64/65/68/80/96/112/127, R=128 rejected, "
                    "devlo=0/1, apply=0/1, inj=none/merged/sep, cos>=0.999999, |x|=1000 0 NaN/Inf, "
                    "unsync tile_done self-reset across 68 slots, ICB 3x replay)\n",
                    checks);
    }
    return bad;
}

int test_apple10_r256_parity_and_stress(g::Stream s) {
    int bad = 0;
    int checks = 0;
    ScopedR127Override force_r127_off(0);
    ScopedR256Override restore_r256(-1);
    ScopedDevloOverride restore_devlo(-1);
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    constexpr float kRelTol = 3e-3f;
    constexpr double kMinCos = 0.99999;
    std::mt19937 rng(20261226u);

    p::metal_gr_a10_b32_set_override(1);

    // 1. After all legacy 64-row tests ran with R256=0, R256 scratch must still be 0 bytes.
    if (md::gr_a10_b32_r256_scratch_allocated_bytes() != 0) {
        std::printf("FAIL r256: expected 0 R256 bytes before enabling R256, got %zu\n",
                    md::gr_a10_b32_r256_scratch_allocated_bytes());
        ++bad;
    }

    auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);

    Buffer d_wd_merged(wd_merged.raw.size()), d_wd_only(wd_only.raw.size());
    Buffer d_wi_sep(wi_sep.raw.size()), d_wu(wu.raw.size());
    d_wd_merged.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_only.put(wd_only.raw.data(), wd_only.raw.size());
    d_wi_sep.put(wi_sep.raw.data(), wi_sep.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());

    p::repack_q8_0_to_k8_inplace_gpu(d_wd_merged.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd_only.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi_sep.ptr, hc_dim, hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
    ck(g::stream_synchronize(s));

    ScopedPlanarPackReg reg_m(d_wd_merged.ptr, wd_merged.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg reg_o(d_wd_only.ptr, wd_only.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg reg_i(d_wi_sep.ptr, wi_sep.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);
    ScopedPlanarPackReg reg_u(d_wu.ptr, wu.raw.size(),
                              p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;
    Buffer d_wn(wn);

    // 2. Un-warmed R256 inside Metal ICB capture must reject cleanly with 0 R256 bytes allocated.
    {
        constexpr int cap_rows = 128;
        Buffer d_r(size_t(cap_rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(cap_rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(cap_rows) * size_t(hc) * sizeof(float));
        p::metal_gr_a10_b32_r256_set_override(1);
        p::metal_gr_a10_b32_devlo_set_override(0);
        g::Graph gr{};
        ck(g::begin_capture(s));
        void* xh = reinterpret_cast<void*>(0x1);
        const bool cap_ok = p::metal_gr_a10_b32_read(
            8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, cap_rows, eps, s);
        ck(g::end_capture(s, &gr));
        g::graph_destroy(gr);
        if (cap_ok || xh != nullptr || md::gr_a10_b32_r256_scratch_allocated_bytes() != 0) {
            std::printf("FAIL r256 unwarmed capture: ok=%d xh=%p bytes=%zu\n",
                        int(cap_ok), xh, md::gr_a10_b32_r256_scratch_allocated_bytes());
            ++bad;
        }
    }

    // 3. Warm R256 (stock first, then +devlo) and verify exact scratch accounting & rows=257 rejection.
    const size_t legacy_devlo_before = p::metal_gr_a10_b32_devlo_scratch_allocated_bytes();
    p::metal_gr_a10_b32_r256_set_override(1);
    p::metal_gr_a10_b32_devlo_set_override(0);
    p::warm_gr_a10_b32_pipelines();
    if (md::gr_a10_b32_r256_scratch_allocated_bytes() != kExpectedR256ScratchBytes) {
        std::printf("FAIL r256 main scratch size: got %zu, expected %zu\n",
                    md::gr_a10_b32_r256_scratch_allocated_bytes(), kExpectedR256ScratchBytes);
        ++bad;
    }
    p::metal_gr_a10_b32_devlo_set_override(1);
    p::warm_gr_a10_b32_pipelines();
    if (md::gr_a10_b32_r256_scratch_allocated_bytes() !=
        (kExpectedR256ScratchBytes + kExpectedR256DevloScratchBytes)) {
        std::printf("FAIL r256+devlo scratch size: got %zu, expected %zu\n",
                    md::gr_a10_b32_r256_scratch_allocated_bytes(),
                    kExpectedR256ScratchBytes + kExpectedR256DevloScratchBytes);
        ++bad;
    }
    if (p::metal_gr_a10_b32_devlo_scratch_allocated_bytes() != legacy_devlo_before) {
        std::printf("FAIL r256 warm mutated legacy devlo scratch size\n");
        ++bad;
    }
    {
        Buffer d_r(size_t(257) * size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(257) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(257) * size_t(hc) * sizeof(float));
        void* xh = reinterpret_cast<void*>(0x1);
        const bool ok257 = p::metal_gr_a10_b32_read(
            8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
            d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh,
            n_embd, hc, hc_lr, 257, eps, s);
        if (ok257 || xh != nullptr) {
            std::printf("FAIL r256 accepted rows=257\n");
            ++bad;
        }
    }

    // 4. Full GPU parity vs FP64 CPU reference for rows={17, 32, 64, 65, 96, 128, 203, 240, 256},
    //    devlo={0, 1}, apply={0, 1}, has_inj={0, 1} (merged + separate w_inj), out_xh != nullptr.
    //    Including rows={17, 32, 64} verifies [17, 64] redirected onto gr_b32_r256_scratch under R256=1.
    const int row_cases[] = {17, 32, 64, 65, 96, 128, 203, 240, 256};
    enum InjMode { kNoInj = 0, kMergedInj = 1, kSepInj = 2 };

    for (int rows : row_cases) {
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        auto bo = rand_vec(m_elems, rng, 0.5f);
        auto pinj = rand_vec(i_elems, rng, 1.0f);
        Buffer d_bo(bo), d_pinj(pinj);
        Buffer d_mix(m_elems * sizeof(float)), d_inj(i_elems * sizeof(float));

        for (bool apply : {false, true}) {
            for (int im = 0; im < 3; ++im) {
                const bool has_inj = (im != kNoInj);
                const bool sep_inj = (im == kSepInj);

                std::vector<float> r_ref, inj_ref, mix_ref;
                run_fp64_gr_ref(r0, bo, pinj, wn,
                                sep_inj ? wd_only.fp32 : wd_merged.fp32,
                                sep_inj ? wi_sep.fp32 : std::vector<float>{},
                                wu.fp32,
                                apply, has_inj, sep_inj,
                                n_embd, hc, hc_lr, rows, eps,
                                r_ref, inj_ref, mix_ref);

                for (int devlo : {0, 1}) {
                    p::metal_gr_a10_b32_devlo_set_override(devlo);
                    Buffer d_r(r0);
                    ck(g::memset_async(d_mix.ptr, 0xFF, m_elems * sizeof(float), s));
                    ck(g::memset_async(d_inj.ptr, 0xA5, i_elems * sizeof(float), s));
                    const uint64_t dc0 = md::gr_a10_b32_devlo_dispatch_count();
                    void* out_xh = nullptr;
                    const bool ok = p::metal_gr_a10_b32_read(
                        8, sep_inj ? d_wd_only.ptr : d_wd_merged.ptr,
                        sep_inj ? 8 : 0, sep_inj ? d_wi_sep.ptr : nullptr,
                        has_inj, 8, d_wu.ptr,
                        d_r.as(), apply ? d_bo.as() : nullptr, apply ? d_pinj.as() : nullptr,
                        d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                        n_embd, hc, hc_lr, rows, eps, s);
                    ck(g::stream_synchronize(s));
                    const uint64_t dc_delta = md::gr_a10_b32_devlo_dispatch_count() - dc0;

                    if (!ok || out_xh == nullptr || dc_delta != uint64_t(devlo)) {
                        std::printf("FAIL r256 parity(r=%d devlo=%d apply=%d im=%d): ok=%d xh=%p dc=%llu\n",
                                    rows, devlo, int(apply), im, int(ok), out_xh,
                                    static_cast<unsigned long long>(dc_delta));
                        ++bad;
                        continue;
                    }

                    auto got_r = d_r.read(r_elems);
                    if (!apply) {
                        if (std::memcmp(got_r.data(), r0.data(), r_elems * sizeof(float)) != 0) {
                            std::printf("FAIL r256 parity(r=%d devlo=%d apply=0 im=%d): r_io modified\n",
                                        rows, devlo, im);
                            ++bad;
                        }
                    } else {
                        auto er = eval_l2_err(got_r, r_ref);
                        if (!er.finite || er.max_abs > 1e-4f) {
                            std::printf("FAIL r256 parity(r=%d devlo=%d apply=1 im=%d) r_io: fin=%d max_abs=%g\n",
                                        rows, devlo, im, int(er.finite), er.max_abs);
                            ++bad;
                        }
                    }

                    auto got_mix = d_mix.read(m_elems);
                    auto em = eval_l2_err(got_mix, mix_ref);
                    auto em_cos = eval_parity_err(got_mix, mix_ref);
                    if (!em.finite || em.rel_err >= kRelTol || em_cos.cos <= kMinCos) {
                        std::printf("FAIL r256 parity(r=%d devlo=%d apply=%d im=%d) mix: fin=%d rel=%.3e cos=%.7f\n",
                                    rows, devlo, int(apply), im, int(em.finite), em.rel_err, em_cos.cos);
                        ++bad;
                    }

                    if (has_inj) {
                        auto got_inj = d_inj.read(i_elems);
                        auto ei = eval_l2_err(got_inj, inj_ref);
                        auto ei_cos = eval_parity_err(got_inj, inj_ref);
                        if (!ei.finite || ei.rel_err >= kRelTol || ei_cos.cos <= kMinCos) {
                            std::printf("FAIL r256 parity(r=%d devlo=%d apply=%d im=%d) inj: fin=%d rel=%.3e cos=%.7f\n",
                                        rows, devlo, int(apply), im, int(ei.finite), ei.rel_err, ei_cos.cos);
                            ++bad;
                        }
                    } else {
                        auto raw_inj = d_inj.read<uint8_t>(i_elems * sizeof(float));
                        bool touched = false;
                        for (uint8_t b : raw_inj) {
                            if (b != 0xA5) { touched = true; break; }
                        }
                        if (touched) {
                            std::printf("FAIL r256 parity(r=%d devlo=%d apply=%d has_inj=0): out_inj modified\n",
                                        rows, devlo, int(apply));
                            ++bad;
                        }
                    }

                    std::vector<uint16_t> got_xh(m_elems);
                    ck(g::memcpy_sync(got_xh.data(), out_xh, m_elems * sizeof(uint16_t), g::kDeviceToHost));
                    for (size_t i = 0; i < m_elems; ++i) {
                        const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                        if (got_xh[i] != exp_u16) {
                            std::printf("FAIL r256 parity(r=%d devlo=%d apply=%d im=%d): out_xh mismatch at %zu\n",
                                        rows, devlo, int(apply), im, i);
                            ++bad;
                            break;
                        }
                    }
                    ++checks;
                }
            }
        }
    }

    // 5. Outlier |x|=1000 stress at rows=240 and rows=256 (devlo=0 and devlo=1): 0 NaN/Inf.
    for (int rows : {240, 256}) {
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);
        auto r0 = rand_vec(r_elems, rng, 0.8f);
        auto bo = rand_vec(m_elems, rng, 0.5f);
        auto pinj = rand_vec(i_elems, rng, 1.0f);
        for (size_t i = 0; i < r_elems; i += 37) r0[i] = ((i & 1) ? 1000.0f : -1000.0f);
        for (size_t i = 0; i < m_elems; i += 29) bo[i] = ((i & 1) ? -1000.0f : 1000.0f);
        for (size_t i = 0; i < i_elems; i += 7) pinj[i] = ((i & 1) ? 1000.0f : -1000.0f);
        Buffer d_bo(bo), d_pinj(pinj);
        Buffer d_mix(m_elems * sizeof(float)), d_inj(i_elems * sizeof(float));

        for (int devlo : {0, 1}) {
            p::metal_gr_a10_b32_devlo_set_override(devlo);
            Buffer d_r(r0);
            void* out_xh = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r.as(), d_bo.as(), d_pinj.as(), d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                n_embd, hc, hc_lr, rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok || !out_xh) {
                std::printf("FAIL r256 outlier(r=%d devlo=%d): read failed\n", rows, devlo);
                ++bad;
                continue;
            }
            auto got_r = d_r.read(r_elems);
            auto got_mix = d_mix.read(m_elems);
            auto got_inj = d_inj.read(i_elems);
            std::vector<uint16_t> got_xh(m_elems);
            ck(g::memcpy_sync(got_xh.data(), out_xh, m_elems * sizeof(uint16_t), g::kDeviceToHost));

            int non_finite = 0;
            for (float v : got_r) if (!std::isfinite(v)) ++non_finite;
            for (float v : got_mix) if (!std::isfinite(v)) ++non_finite;
            for (float v : got_inj) if (!std::isfinite(v)) ++non_finite;
            for (uint16_t h : got_xh) if ((h & 0x7C00u) == 0x7C00u) ++non_finite;
            if (non_finite > 0) {
                std::printf("FAIL r256 outlier(r=%d devlo=%d): %d NaN/Inf values\n",
                            rows, devlo, non_finite);
                ++bad;
            }
        }
    }

    // 6. Unsynchronized back-to-back mixed-shape GPU-only stress under devlo=1 (ZERO host sync
    //    between dispatches), proving real GPU tile_done self-reset and Metal Access::RW barrier
    //    tracking across all 8 * 17 = 136 tile slots.
    p::metal_gr_a10_b32_devlo_set_override(1);
    {
        constexpr int kMaxR = 256;
        const size_t max_r_elems = size_t(kMaxR) * size_t(hc_dim);
        const size_t max_m_elems = size_t(kMaxR) * size_t(n_embd);
        const size_t max_i_elems = size_t(kMaxR) * size_t(hc);
        auto r0 = rand_vec(max_r_elems, rng, 0.8f);
        Buffer d_r(r0);
        Buffer d_mix(max_m_elems * sizeof(float)), d_inj(max_i_elems * sizeof(float));

        auto capture_single_ref = [&](int rows, std::vector<float>& ref_mix,
                                      std::vector<float>& ref_inj,
                                      std::vector<uint16_t>& ref_xh) -> bool {
            const size_t me = size_t(rows) * size_t(n_embd);
            const size_t ie = size_t(rows) * size_t(hc);
            ck(g::memset_async(d_mix.ptr, 0xFF, max_m_elems * sizeof(float), s));
            ck(g::memset_async(d_inj.ptr, 0xA5, max_i_elems * sizeof(float), s));
            void* out_xh = nullptr;
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &out_xh,
                n_embd, hc, hc_lr, rows, eps, s);
            ck(g::stream_synchronize(s));
            if (!ok || !out_xh) return false;
            ref_mix = d_mix.read(me);
            ref_inj = d_inj.read(ie);
            ref_xh.resize(me);
            ck(g::memcpy_sync(ref_xh.data(), out_xh, me * sizeof(uint16_t), g::kDeviceToHost));
            return true;
        };

        std::vector<float> ref_mix_240, ref_inj_240, ref_mix_256, ref_inj_256;
        std::vector<uint16_t> ref_xh_240, ref_xh_256;
        if (!capture_single_ref(240, ref_mix_240, ref_inj_240, ref_xh_240) ||
            !capture_single_ref(256, ref_mix_256, ref_inj_256, ref_xh_256)) {
            std::printf("FAIL r256 unsync burst: single-call reference capture failed\n");
            ++bad;
        } else {
            auto run_unsync_burst = [&](const char* tag, const int* seq, size_t count,
                                        const std::vector<float>& ref_mix,
                                        const std::vector<float>& ref_inj,
                                        const std::vector<uint16_t>& ref_xh) {
                const int final_rows = seq[count - 1];
                const size_t me = size_t(final_rows) * size_t(n_embd);
                const size_t ie = size_t(final_rows) * size_t(hc);
                const uint64_t dc0 = md::gr_a10_b32_devlo_dispatch_count();
                void* final_xh = nullptr;
                bool ok_all = true;
                for (size_t i = 0; i < count; ++i) {
                    if (i + 1 == count) {
                        ck(g::memset_async(d_mix.ptr, 0xFF, me * sizeof(float), s));
                        ck(g::memset_async(d_inj.ptr, 0xA5, ie * sizeof(float), s));
                    }
                    void* xh_cur = nullptr;
                    const bool ok = p::metal_gr_a10_b32_read(
                        8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                        d_r.as(), nullptr, nullptr, d_wn.as(), d_mix.as(), d_inj.as(), &xh_cur,
                        n_embd, hc, hc_lr, seq[i], eps, s);
                    ok_all &= (ok && xh_cur != nullptr);
                    final_xh = xh_cur;
                }
                // Single sync after the entire unsynchronized GPU burst.
                ck(g::stream_synchronize(s));
                const uint64_t dc_delta = md::gr_a10_b32_devlo_dispatch_count() - dc0;
                if (!ok_all || !final_xh || dc_delta != uint64_t(count)) {
                    std::printf("FAIL r256 unsync burst(%s): ok_all=%d dc_delta=%llu expected=%zu\n",
                                tag, int(ok_all), static_cast<unsigned long long>(dc_delta), count);
                    ++bad;
                    return;
                }
                auto got_mix = d_mix.read(me);
                auto got_inj = d_inj.read(ie);
                std::vector<uint16_t> got_xh(me);
                ck(g::memcpy_sync(got_xh.data(), final_xh, me * sizeof(uint16_t), g::kDeviceToHost));
                if (std::memcmp(got_mix.data(), ref_mix.data(), me * sizeof(float)) != 0 ||
                    std::memcmp(got_inj.data(), ref_inj.data(), ie * sizeof(float)) != 0 ||
                    std::memcmp(got_xh.data(), ref_xh.data(), me * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL r256 unsync burst(%s): final output differs from single-call ref\n",
                                tag);
                    ++bad;
                }
            };

            constexpr int kBurst240[12] = {240, 256, 65, 128, 32, 17, 256, 203, 64, 96, 256, 240};
            constexpr int kBurst256[6]  = {240, 17, 256, 65, 32, 256};
            run_unsync_burst("12x_mixed_to_240", kBurst240, std::size(kBurst240),
                             ref_mix_240, ref_inj_240, ref_xh_240);
            run_unsync_burst("6x_mixed_to_256", kBurst256, std::size(kBurst256),
                             ref_mix_256, ref_inj_256, ref_xh_256);
        }
    }

    // 7. Warmed R256 Metal ICB Graph capture & 3x mutated replay at rows=240 for devlo=0 and devlo=1.
    {
        constexpr int rows = 240;
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);

        Buffer d_r_dir(r_elems * sizeof(float)), d_r_grp(r_elems * sizeof(float));
        Buffer d_ao(m_elems * sizeof(float)), d_fo(m_elems * sizeof(float));
        Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
        Buffer d_inja_dir(i_elems * sizeof(float)), d_injf_dir(i_elems * sizeof(float));
        Buffer d_inja_grp(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));

        auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, void** xh_out) -> bool {
            void* x0 = nullptr;
            void* x1 = nullptr;
            bool ok1 = p::metal_gr_a10_b32_read(8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                dr.as(), nullptr, nullptr, d_wn.as(),
                                                dmix.as(), dinja.as(), &x0,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok2 = p::metal_gr_a10_b32_read(8, d_wd_only.ptr, 8, d_wi_sep.ptr, true, 8, d_wu.ptr,
                                                dr.as(), d_ao.as(), dinja.as(), d_wn.as(),
                                                dmix.as(), dinjf.as(), &x1,
                                                n_embd, hc, hc_lr, rows, eps, s);
            bool ok3 = p::metal_gr_a10_b32_read(8, d_wd_merged.ptr, 0, nullptr, true, 8, d_wu.ptr,
                                                dr.as(), d_fo.as(), dinjf.as(), d_wn.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s);
            return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
        };

        for (int devlo : {0, 1}) {
            p::metal_gr_a10_b32_devlo_set_override(devlo);
            const uint64_t dc_icb0 = md::gr_a10_b32_devlo_dispatch_count();
            void* xh_grp = nullptr;
            g::Graph gr{};
            ck(g::begin_capture(s));
            const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, &xh_grp);
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL r256 ICB capture (rows=%d devlo=%d)\n", rows, devlo);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));

            std::vector<float> prev_mix;
            for (int rep = 0; rep < 3; ++rep) {
                auto r_mut = rand_vec(r_elems, rng, 0.7f);
                auto ao_mut = rand_vec(m_elems, rng, 0.4f);
                auto fo_mut = rand_vec(m_elems, rng, 0.4f);
                d_ao.put(ao_mut.data(), m_elems * sizeof(float));
                d_fo.put(fo_mut.data(), m_elems * sizeof(float));

                d_r_dir.put(r_mut.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_dir.ptr, 0xFF, i_elems * sizeof(float), s));
                void* xh_dir = nullptr;
                if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, &xh_dir)) {
                    std::printf("FAIL r256 ICB eager (rows=%d devlo=%d rep=%d)\n", rows, devlo, rep);
                    ++bad;
                    break;
                }
                ck(g::stream_synchronize(s));
                auto eager_r = d_r_dir.read(r_elems);
                auto eager_mix = d_mix_dir.read(m_elems);
                auto eager_inja = d_inja_dir.read(i_elems);
                auto eager_injf = d_injf_dir.read(i_elems);
                std::vector<uint16_t> eager_xh(m_elems);
                ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                d_r_grp.put(r_mut.data(), r_elems * sizeof(float));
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
                    std::printf("FAIL r256 ICB replay (rows=%d devlo=%d rep=%d): not bitwise identical to eager\n",
                                rows, devlo, rep);
                    ++bad;
                }
                if (rep > 0 && std::memcmp(got_mix.data(), prev_mix.data(), m_elems * sizeof(float)) == 0) {
                    std::printf("FAIL r256 ICB replay (rows=%d devlo=%d rep=%d): mutated inputs produced identical output\n",
                                rows, devlo, rep);
                    ++bad;
                }
                prev_mix = std::move(got_mix);
            }
            const uint64_t expected_dc = devlo ? 12u : 0u;  // 3 capture + 3x3 eager
            const uint64_t dc_delta = md::gr_a10_b32_devlo_dispatch_count() - dc_icb0;
            if (dc_delta != expected_dc) {
                std::printf("FAIL r256 ICB dispatch count (rows=%d devlo=%d): delta=%llu expected=%llu\n",
                            rows, devlo, static_cast<unsigned long long>(dc_delta),
                            static_cast<unsigned long long>(expected_dc));
                ++bad;
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 R256 parity (%d cases, rows=17/32/64/65/96/128/203/240/256, devlo=0/1, "
                    "apply=0/1, inj=none/merged/sep, out_xh exact), |x|=1000 outlier (0 NaN/Inf), "
                    "unsynchronized mixed-shape devlo=1 GPU bursts across 136 slots, and "
                    "ICB 3x mutated replay (rows=240, devlo=0/1)\n",
                    checks);
    }
    return bad;
}

int test_serial_fuse_policy_gates(bool is_a10, bool has_m4) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL serial_fuse policy: %s\n", msg);
            ++bad;
        }
    };

    // 1. Pure string parser tests on all Macs.
    expect(md::parse_a10_serial_fuse_str(nullptr) == 0, "null -> 0");
    expect(md::parse_a10_serial_fuse_str("") == 0, "empty -> 0");
    expect(md::parse_a10_serial_fuse_str("0") == 0, "\"0\" -> 0");
    expect(md::parse_a10_serial_fuse_str("off") == 0, "\"off\" -> 0");
    expect(md::parse_a10_serial_fuse_str("FALSE") == 0, "\"FALSE\" -> 0");
    expect(md::parse_a10_serial_fuse_str("no") == 0, "\"no\" -> 0");
    expect(md::parse_a10_serial_fuse_str("1") == 7, "\"1\" -> 7");
    expect(md::parse_a10_serial_fuse_str("on") == 7, "\"on\" -> 7");
    expect(md::parse_a10_serial_fuse_str("true") == 7, "\"true\" -> 7");
    expect(md::parse_a10_serial_fuse_str("yes") == 7, "\"yes\" -> 7");
    expect(md::parse_a10_serial_fuse_str("all") == 7, "\"all\" -> 7");
    expect(md::parse_a10_serial_fuse_str("qsa") == 1, "\"qsa\" -> 1");
    expect(md::parse_a10_serial_fuse_str("QSA") == 1, "\"QSA\" -> 1");
    expect(md::parse_a10_serial_fuse_str("gdn") == 2, "\"gdn\" -> 2");
    expect(md::parse_a10_serial_fuse_str("gr") == 4, "\"gr\" -> 4");
    expect(md::parse_a10_serial_fuse_str("qsa,gdn") == 3, "\"qsa,gdn\" -> 3");
    expect(md::parse_a10_serial_fuse_str("qsa+gr") == 5, "\"qsa+gr\" -> 5");
    expect(md::parse_a10_serial_fuse_str("gdn,gr") == 6, "\"gdn,gr\" -> 6");
    expect(md::parse_a10_serial_fuse_str("bogus") == 0, "invalid -> 0");
    expect(md::parse_a10_serial_fuse_str("2") == 0, "numeric \"2\" -> 0");
    expect(md::parse_a10_serial_fuse_str("qsa,") == 0, "trailing sep -> 0");

    // 2. Tier-aware defaults when STRATA_METAL_A10_SERIAL_FUSE is unset:
    //    apple10-ultra-96g+ autotune=1 enables qsa,gdn (mask=3) strictly for R >= 64 (gr=false);
    //    autotune=0 and all non-Ultra tiers stay OFF (mask=0, min_rows=0, 0 B scratch).
    const char* env_raw = std::getenv("STRATA_METAL_A10_SERIAL_FUSE");
    if (!env_raw || !*env_raw) {
        p::metal_a10_serial_fuse_set_override(-1);
        const auto host_d = md::metal_tier_defaults_now();
        expect(md::a10_serial_fuse_flag_mask() == host_d.a10_serial_fuse_auto_mask,
               "host flag_mask must match metal_tier_defaults_now()");
        expect(md::a10_serial_fuse_flag_min_rows() == host_d.a10_serial_fuse_auto_min_rows,
               "host flag_min_rows must match metal_tier_defaults_now()");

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
        const auto m3_24g      = make_topo(false, 15, 10,  24);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        // Ultra + autotune=1: mask=3 (qsa|gdn, never gr), min_rows=64 -> for_rows(63)==false, for_rows(64)==true.
        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::a10_serial_fuse_flag_mask() == 3, "Ultra autotune=1 flag_mask must be 3 (qsa|gdn)");
        expect(md::a10_serial_fuse_flag_min_rows() == 64, "Ultra autotune=1 flag_min_rows must be 64");
        const bool hw_ok = has_m4 && g::metal::optimize() && !md::metal_force_m3_enabled();
        expect(p::metal_a10_serial_fuse_mask() == (hw_ok ? 3 : 0), "Ultra autotune=1 effective mask");
        expect(p::metal_a10_serial_fuse_min_rows() == (hw_ok ? 64 : 0), "Ultra autotune=1 effective min_rows");
        expect(!p::metal_a10_serial_fuse_gr_enabled(), "Ultra autotune=1 must never auto-enable gr");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(63), "Ultra autotune=1 qsa_for_rows(63) must be false");
        expect(p::metal_a10_serial_fuse_qsa_for_rows(64) == hw_ok, "Ultra autotune=1 qsa_for_rows(64) must match hw_ok");
        expect(!p::metal_a10_serial_fuse_gdn_for_rows(63), "Ultra autotune=1 gdn_for_rows(63) must be false");
        expect(p::metal_a10_serial_fuse_gdn_for_rows(64) == hw_ok, "Ultra autotune=1 gdn_for_rows(64) must match hw_ok");

        // Ultra + autotune=0 -> rollback to OFF.
        md::set_metal_autotune_override_for_test(0);
        expect(md::a10_serial_fuse_flag_mask() == 0, "Ultra autotune=0 flag_mask must be 0");
        expect(md::a10_serial_fuse_flag_min_rows() == 0, "Ultra autotune=0 flag_min_rows must be 0");
        expect(p::metal_a10_serial_fuse_mask() == 0, "Ultra autotune=0 mask must be 0");
        expect(p::metal_a10_serial_fuse_min_rows() == 0, "Ultra autotune=0 min_rows must be 0");
        expect(!p::metal_a10_serial_fuse_qsa_for_rows(64), "Ultra autotune=0 qsa_for_rows(64) must be false");
        expect(!p::metal_a10_serial_fuse_gdn_for_rows(64), "Ultra autotune=0 gdn_for_rows(64) must be false");

        // All non-Ultra tiers stay strictly OFF under autotune=1.
        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, m3_24g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(md::a10_serial_fuse_flag_mask() == 0, "non-Ultra tier flag_mask must be 0");
            expect(md::a10_serial_fuse_flag_min_rows() == 0, "non-Ultra tier flag_min_rows must be 0");
            expect(p::metal_a10_serial_fuse_mask() == 0, "non-Ultra tier mask must be 0");
            expect(!p::metal_a10_serial_fuse_enabled(), "non-Ultra tier enabled must be false");
            expect(!p::metal_a10_serial_fuse_qsa_for_rows(64), "non-Ultra tier qsa_for_rows(64) must be false");
            expect(!p::metal_a10_serial_fuse_gdn_for_rows(64), "non-Ultra tier gdn_for_rows(64) must be false");
            expect(!p::metal_a10_serial_fuse_gr_enabled(), "non-Ultra tier gr must be false");
        }
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }

    // 3. Override bitmasks 0, 1, 2, 4, 7 on Apple10 vs non-Apple10 / force_m3 / non-M4 / optimize=false.
    {
        ScopedSerialFuseOverride guard(0);
        expect(md::a10_serial_fuse_flag_mask() == 0, "override(0) flag_mask == 0");
        expect(md::a10_serial_fuse_flag_min_rows() == 0, "override(0) flag_min_rows == 0");
        expect(!p::metal_a10_serial_fuse_enabled(), "override(0) disabled");
        expect(md::gr_a10_b32_scratch_allocated_bytes() == 0,
               "override(0) must allocate 0 gr_a10_b32 scratch bytes");
    }
    for (int m : {1, 2, 4, 7}) {
        ScopedSerialFuseOverride guard(m);
        expect(md::a10_serial_fuse_flag_mask() == m, "override(m) flag_mask == m");
        expect(md::a10_serial_fuse_flag_min_rows() == 1, "explicit override(m) must apply from rows >= 1");
        const int want = (is_a10 && has_m4 && g::metal::optimize() && !md::metal_force_m3_enabled()) ? m : 0;
        expect(p::metal_a10_serial_fuse_mask() == want, "effective mask matches hardware gate");
        expect(p::metal_a10_serial_fuse_min_rows() == (want ? 1 : 0), "effective min_rows matches explicit override");
        expect(p::metal_a10_serial_fuse_qsa_enabled() == ((want & 1) != 0), "qsa bit matches");
        expect(p::metal_a10_serial_fuse_gdn_enabled() == ((want & 2) != 0), "gdn bit matches");
        expect(p::metal_a10_serial_fuse_gr_enabled() == ((want & 4) != 0), "gr bit matches");
        expect(p::metal_a10_serial_fuse_qsa_for_rows(1) == ((want & 1) != 0), "explicit override qsa_for_rows(1)");
        expect(p::metal_a10_serial_fuse_gdn_for_rows(1) == ((want & 2) != 0), "explicit override gdn_for_rows(1)");
    }

    // 4. Fail-closed checks under override(7).
    {
        ScopedSerialFuseOverride guard(7);
        md::MetalHwTopo fake = md::hw_topo();
        fake.is_apple10 = false;
        md::set_hw_topo_override_for_test(&fake);
        expect(p::metal_a10_serial_fuse_mask() == 0, "non-Apple10 must fail closed");
        md::set_hw_topo_override_for_test(nullptr);

        md::set_metal_force_m3_override_for_test(1);
        expect(p::metal_a10_serial_fuse_mask() == 0, "force_m3=1 must fail closed");
        md::set_metal_force_m3_override_for_test(-1);

        for (int mm_mode : {0, 1}) {
            md::set_mm_backend_for_test(mm_mode);
            expect(p::metal_a10_serial_fuse_mask() == 0, "non-Metal4Mpp must fail closed");
        }
        md::set_mm_backend_for_test(-1);

        g::metal::set_optimize(false);
        expect(p::metal_a10_serial_fuse_mask() == 0, "optimize=false must fail closed");
        g::metal::set_optimize(true);
    }

    if (bad == 0) {
        std::printf("PASS serial_fuse policy gates (parser, Default-OFF, 1/2/4/7 bitmasks, non-A10/force_m3/M3/opt=0 fail-closed)\n");
    }
    return bad;
}

int test_apple10_mc_parity_and_guards(g::Stream s) {
    int bad = 0;
    int checks = 0;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int n_used = 8;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(20261226u);

    p::metal_gr_a10_b32_set_override(1);
    ScopedSerialFuseOverride force_gr(4);
    ScopedR127Override force_r127_off(0);
    ScopedR256Override r256_guard(0);
    ScopedDevloOverride devlo_guard(0);
    p::warm_gr_a10_b32_pipelines();

    // 1. Invalid & aliased pointer rejection for moe_combine != nullptr.
    {
        constexpr int n_embd = 2048;
        constexpr int hc_dim = hc * n_embd;
        constexpr int rows = 24;
        auto wd_m = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        Buffer d_wd(wd_m.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wd_m.raw.data(), wd_m.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));
        ScopedPlanarPackReg r_wd(d_wd.ptr, wd_m.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg r_wu(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        Buffer d_r(size_t(rows) * size_t(hc_dim) * sizeof(float));
        Buffer d_bo(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_sh(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_sg(size_t(rows) * sizeof(float));
        Buffer d_md(size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float));
        Buffer d_mw(size_t(rows) * size_t(n_used) * sizeof(float));
        Buffer d_pinj(size_t(rows) * size_t(hc) * sizeof(float));
        Buffer d_wn(size_t(hc_dim) * sizeof(float));
        Buffer d_mix(size_t(rows) * size_t(n_embd) * sizeof(float));
        Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));

        const p::Q4GrMoeCombine valid_mc{d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), n_used};
        const uint64_t mc_cnt0 = md::gr_a10_b32_mc_dispatch_count();
        auto reject_mc = [&](const char* lbl, float* r_p, const float* bo_p, const float* pinj_p,
                             float* mix_p, float* inj_p, const p::Q4GrMoeCombine* mc_p) {
            void* xh = reinterpret_cast<void*>(0x1);
            const bool ok = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                r_p, bo_p, pinj_p, d_wn.as(), mix_p, inj_p, &xh,
                n_embd, hc, hc_lr, rows, eps, s, mc_p);
            if (ok || xh != nullptr) {
                std::printf("FAIL mc guard(%s): expected reject + null *out_xh, got ok=%d xh=%p\n",
                            lbl, int(ok), xh);
                ++bad;
            }
        };
        reject_mc("bo_nonnull_with_mc", d_r.as(), d_bo.as(), d_pinj.as(), d_mix.as(), d_inj.as(), &valid_mc);
        reject_mc("pinj_null_with_mc", d_r.as(), nullptr, nullptr, d_mix.as(), d_inj.as(), &valid_mc);
        {
            p::Q4GrMoeCombine m = valid_mc; m.sh_fo = nullptr;
            reject_mc("null_sh_fo", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &m);
        }
        {
            p::Q4GrMoeCombine m = valid_mc; m.sg = nullptr;
            reject_mc("null_sg", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &m);
        }
        {
            p::Q4GrMoeCombine m = valid_mc; m.moe_d = nullptr;
            reject_mc("null_moe_d", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &m);
        }
        {
            p::Q4GrMoeCombine m = valid_mc; m.moe_w = nullptr;
            reject_mc("null_moe_w", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &m);
        }
        {
            p::Q4GrMoeCombine m = valid_mc; m.n_used = 0;
            reject_mc("n_used_0", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &m);
        }
        reject_mc("alias_inj_pinj", d_r.as(), nullptr, d_pinj.as(), d_mix.as(), d_pinj.as(), &valid_mc);
        reject_mc("alias_r_sh", d_sh.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &valid_mc);
        reject_mc("alias_r_md", d_md.as(), nullptr, d_pinj.as(), d_mix.as(), d_inj.as(), &valid_mc);
        reject_mc("alias_mix_sh", d_r.as(), nullptr, d_pinj.as(), d_sh.as(), d_inj.as(), &valid_mc);
        reject_mc("alias_mix_md", d_r.as(), nullptr, d_pinj.as(), d_md.as(), d_inj.as(), &valid_mc);
        reject_mc("alias_mix_r", d_r.as(), nullptr, d_pinj.as(), d_r.as(), d_inj.as(), &valid_mc);
        if (md::gr_a10_b32_mc_dispatch_count() != mc_cnt0) {
            std::printf("FAIL mc guard: rejected calls incremented mc_dispatch_count\n");
            ++bad;
        }
    }

    // 2. GPU numerical parity: rows=24 (mc_c4 grid), rows=64 (mc_c1 grid), and rows=128 (mc_c1 under R256).
    struct McCase { int n_embd; int rows; bool use_r256; };
    const McCase cases[] = {
        {512,  24, false},
        {2048, 24, false},
        {2048, 64, false},
        {2048, 128, true},
    };
    for (const auto& tc : cases) {
        const int n_embd = tc.n_embd;
        const int rows = tc.rows;
        const int hc_dim = hc * n_embd;
        p::metal_gr_a10_b32_r256_set_override(tc.use_r256 ? 1 : 0);
        p::warm_gr_a10_b32_pipelines();

        auto wd_m = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
        auto wu = make_q8_weight(hc_lr, hc_dim, rng, 0.08f);
        Buffer d_wd(wd_m.raw.size()), d_wu(wu.raw.size());
        d_wd.put(wd_m.raw.data(), wd_m.raw.size());
        d_wu.put(wu.raw.data(), wu.raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_wu.ptr, hc_lr, hc_dim, s);
        ck(g::stream_synchronize(s));
        ScopedPlanarPackReg r_wd(d_wd.ptr, wd_m.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
        ScopedPlanarPackReg r_wu(d_wu.ptr, wu.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, hc_dim);

        auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
        for (float& v : wn) v += 1.0f;
        auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 0.8f);
        auto sh_fo = rand_vec(size_t(rows) * size_t(n_embd), rng, 0.5f);
        auto sg = rand_vec(size_t(rows), rng, 1.5f);
        auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.4f);
        auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.3f);
        auto pinj = rand_vec(size_t(rows) * size_t(hc), rng, 1.0f);

        Buffer d_wn(wn), d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w), d_pinj(pinj);
        const size_t r_elems = size_t(rows) * size_t(hc_dim);
        const size_t m_elems = size_t(rows) * size_t(n_embd);
        const size_t i_elems = size_t(rows) * size_t(hc);
        Buffer d_mix_ref(m_elems * sizeof(float)), d_inj_ref(i_elems * sizeof(float));
        Buffer d_mix_got(m_elems * sizeof(float)), d_inj_got(i_elems * sizeof(float));

        const p::Q4GrMoeCombine mc{d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), n_used};

        for (int devlo : {0, 1}) {
            p::metal_gr_a10_b32_devlo_set_override(devlo);
            if (devlo) p::warm_gr_a10_b32_pipelines();

            // Reference: q4_moe_combine_gr_write + metal_gr_a10_b32_read(apply=false)
            Buffer d_r_ref(r0);
            void* xh_ref = nullptr;
            p::q4_moe_combine_gr_write(d_r_ref.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(),
                                       nullptr, nullptr, d_pinj.as(), nullptr, 0,
                                       n_embd, n_used, hc, rows, s);
            const bool ok_ref = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r_ref.as(), nullptr, nullptr, d_wn.as(),
                d_mix_ref.as(), d_inj_ref.as(), &xh_ref,
                n_embd, hc, hc_lr, rows, eps, s, nullptr);
            ck(g::stream_synchronize(s));
            if (!ok_ref || !xh_ref) {
                std::printf("FAIL mc ref(ne=%d r=%d devlo=%d)\n", n_embd, rows, devlo);
                ++bad;
                continue;
            }
            const auto ref_r = d_r_ref.read(r_elems);
            const auto ref_mix = d_mix_ref.read(m_elems);
            const auto ref_inj = d_inj_ref.read(i_elems);
            std::vector<uint16_t> ref_xh(m_elems);
            ck(g::memcpy_sync(ref_xh.data(), xh_ref, m_elems * sizeof(uint16_t), g::kDeviceToHost));

            // Fused path: metal_gr_a10_b32_read(..., &mc)
            Buffer d_r_got(r0);
            ck(g::memset_async(d_mix_got.ptr, 0xFF, m_elems * sizeof(float), s));
            ck(g::memset_async(d_inj_got.ptr, 0xA5, i_elems * sizeof(float), s));
            const uint64_t mc_c0 = md::gr_a10_b32_mc_dispatch_count();
            void* xh_got = nullptr;
            const bool ok_got = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r_got.as(), nullptr, d_pinj.as(), d_wn.as(),
                d_mix_got.as(), d_inj_got.as(), &xh_got,
                n_embd, hc, hc_lr, rows, eps, s, &mc);
            ck(g::stream_synchronize(s));
            const uint64_t mc_delta = md::gr_a10_b32_mc_dispatch_count() - mc_c0;
            if (!ok_got || !xh_got || mc_delta != 1u) {
                std::printf("FAIL mc fused(ne=%d r=%d devlo=%d): ok=%d xh=%p delta=%llu\n",
                            n_embd, rows, devlo, int(ok_got), xh_got,
                            static_cast<unsigned long long>(mc_delta));
                ++bad;
                continue;
            }

            const auto got_r = d_r_got.read(r_elems);
            const auto got_mix = d_mix_got.read(m_elems);
            const auto got_inj = d_inj_got.read(i_elems);
            std::vector<uint16_t> got_xh(m_elems);
            ck(g::memcpy_sync(got_xh.data(), xh_got, m_elems * sizeof(uint16_t), g::kDeviceToHost));

            // Strict fast_math=false vs q4_moe_combine_gr_write's fast_math=true exp/sigmoid
            // can differ by ~1 FP32 ULP (~1.19e-7) on r_io.
            auto er = eval_l2_err(got_r, ref_r);
            if (!er.finite || er.max_abs >= 1e-5f) {
                std::printf("FAIL mc(ne=%d r=%d devlo=%d) r_io: fin=%d max_abs=%g\n",
                            n_embd, rows, devlo, int(er.finite), er.max_abs);
                ++bad;
            }
            auto em = eval_l2_err(got_mix, ref_mix);
            auto ei = eval_l2_err(got_inj, ref_inj);
            if (!em.finite || em.max_abs >= 1e-3f) {
                std::printf("FAIL mc(ne=%d r=%d devlo=%d) mix: fin=%d max_abs=%g\n",
                            n_embd, rows, devlo, int(em.finite), em.max_abs);
                ++bad;
            }
            if (!ei.finite || ei.max_abs >= 1e-3f) {
                std::printf("FAIL mc(ne=%d r=%d devlo=%d) inj: fin=%d max_abs=%g\n",
                            n_embd, rows, devlo, int(ei.finite), ei.max_abs);
                ++bad;
            }
            float max_xh_err = 0.0f;
            for (size_t i = 0; i < m_elems; ++i) {
                const float g_f = ggml_fp16_to_fp32(got_xh[i]);
                const float r_f = ggml_fp16_to_fp32(ref_xh[i]);
                if (!std::isfinite(g_f) || !std::isfinite(r_f)) {
                    max_xh_err = std::numeric_limits<float>::infinity();
                    break;
                }
                max_xh_err = std::max(max_xh_err, std::fabs(g_f - r_f));
            }
            if (!std::isfinite(max_xh_err) || max_xh_err >= 1e-3f) {
                std::printf("FAIL mc(ne=%d r=%d devlo=%d) out_xh: max_abs=%g\n",
                            n_embd, rows, devlo, max_xh_err);
                ++bad;
            }
            ++checks;
        }

        // ICB Graph capture + 3x mutated replay for rows=24 (mc_c4) and rows=64 (mc_c1).
        if (n_embd == 2048 && (rows == 24 || rows == 64)) {
            p::metal_gr_a10_b32_devlo_set_override(0);
            Buffer d_r_grp(r_elems * sizeof(float)), d_r_dir(r_elems * sizeof(float));
            Buffer d_mix_grp(m_elems * sizeof(float)), d_inj_grp(i_elems * sizeof(float));
            void* xh_grp = nullptr;
            g::Graph gr{};
            ck(g::begin_capture(s));
            const bool cap_ok = p::metal_gr_a10_b32_read(
                8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                d_r_grp.as(), nullptr, d_pinj.as(), d_wn.as(),
                d_mix_grp.as(), d_inj_grp.as(), &xh_grp,
                n_embd, hc, hc_lr, rows, eps, s, &mc);
            ck(g::end_capture(s, &gr));
            if (!cap_ok || !xh_grp) {
                g::graph_destroy(gr);
                std::printf("FAIL mc ICB capture(r=%d)\n", rows);
                ++bad;
            } else {
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    auto r_mut = rand_vec(r_elems, rng, 0.7f);
                    auto sh_mut = rand_vec(m_elems, rng, 0.4f);
                    auto md_mut = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.3f);
                    d_sh.put(sh_mut.data(), m_elems * sizeof(float));
                    d_md.put(md_mut.data(), md_mut.size() * sizeof(float));

                    d_r_dir.put(r_mut.data(), r_elems * sizeof(float));
                    void* xh_dir = nullptr;
                    const bool ok_d = p::metal_gr_a10_b32_read(
                        8, d_wd.ptr, 0, nullptr, true, 8, d_wu.ptr,
                        d_r_dir.as(), nullptr, d_pinj.as(), d_wn.as(),
                        d_mix_got.as(), d_inj_got.as(), &xh_dir,
                        n_embd, hc, hc_lr, rows, eps, s, &mc);
                    ck(g::stream_synchronize(s));
                    if (!ok_d || !xh_dir) {
                        std::printf("FAIL mc ICB eager(r=%d rep=%d)\n", rows, rep);
                        ++bad;
                        break;
                    }
                    const auto er_v = d_r_dir.read(r_elems);
                    const auto em_v = d_mix_got.read(m_elems);
                    const auto ei_v = d_inj_got.read(i_elems);
                    std::vector<uint16_t> ex_v(m_elems);
                    ck(g::memcpy_sync(ex_v.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                    d_r_grp.put(r_mut.data(), r_elems * sizeof(float));
                    ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
                    ck(g::memset_async(d_inj_grp.ptr, 0xA5, i_elems * sizeof(float), s));
                    ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));

                    const auto gr_v = d_r_grp.read(r_elems);
                    const auto gm_v = d_mix_grp.read(m_elems);
                    const auto gi_v = d_inj_grp.read(i_elems);
                    std::vector<uint16_t> gx_v(m_elems);
                    ck(g::memcpy_sync(gx_v.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));
                    if (std::memcmp(gr_v.data(), er_v.data(), r_elems * sizeof(float)) != 0 ||
                        std::memcmp(gm_v.data(), em_v.data(), m_elems * sizeof(float)) != 0 ||
                        std::memcmp(gi_v.data(), ei_v.data(), i_elems * sizeof(float)) != 0 ||
                        std::memcmp(gx_v.data(), ex_v.data(), m_elems * sizeof(uint16_t)) != 0) {
                        std::printf("FAIL mc ICB replay(r=%d rep=%d): not bitwise identical to eager\n", rows, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    p::metal_gr_a10_b32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 MoE-combine fused gr_a10_b32 parity (%d cases, rows=24[c4]/64[c1]/128[c1], "
                    "devlo=0/1, r_io max_abs < 1e-5, bitwise ICB 3x replay, max_abs < 1e-3, hostile/alias guards)\n",
                    checks);
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool is_a10 = md::is_apple10();
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    std::printf("gr_a10_b32_parity: is_apple10=%d, mm_backend=%s, optimize=%d, default_flag=%d\n",
                int(is_a10), md::mm_backend_name(), int(g::metal::optimize()),
                int(md::gr_a10_b32_flag_on()));

    int bad = 0;
    bad += test_default_off_and_policy_gates(s, is_a10, has_m4);
    bad += test_devlo_policy_gates(is_a10, has_m4);
    bad += test_r127_policy_gates(s, is_a10, has_m4);
    bad += test_r256_policy_gates(s, is_a10, has_m4);
    bad += test_serial_fuse_policy_gates(is_a10, has_m4);
    bad += test_invalid_and_hostile_guards(s, is_a10, has_m4);

    if (!has_m4) {
        std::printf("SKIP compile-check & Apple10 GPU parity: Metal 4 MPP backend unavailable (mm_backend=%s)\n",
                    md::mm_backend_name());
    } else {
        bad += check_compile_all_pipelines();
        if (is_a10) {
            bad += test_apple10_full_parity(s);
            bad += test_apple10_icb_graph_replay(s);
            bad += test_apple10_devlo_parity_stress_and_icb(s);
            bad += test_apple10_r127_parity_and_stress(s);
            bad += test_apple10_r256_parity_and_stress(s);
            bad += test_apple10_mc_parity_and_guards(s);
        }
    }

    ck(g::stream_destroy(s));
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
