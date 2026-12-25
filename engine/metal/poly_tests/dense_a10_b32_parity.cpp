// metal/poly_tests/dense_a10_b32_parity.cpp - Unit parity, guard, and Metal ICB capture/replay
// tests for opt-in Apple10 Metal 4 TM=32 (rows in [17, 64]) TileQ8_0_K8 dense decode GEMM.
//
// Runs cleanly on all Macs:
//  - On non-Apple10 (e.g. M4 Apple9): verifies Default-OFF, stay-OFF with override=1, optimize=false,
//    0 GPU scratch bytes allocated, 0 pipelines probed by production APIs, hostile/invalid guards,
//    and compile-checks all 3 dense_a10_b32.metal pipelines.
//  - On Apple10: verifies Default-OFF, non-Apple10/non-Metal4Mpp/optimize=false stay-OFF, pre-warm
//    capture safety (returns nullptr with 0 bytes allocated), all invalid/hostile guards,
//    f32_to_half parity (clamp saturation + 4B-aligned offset), full GPU numerical parity vs exact
//    CPU FP32 reference across rows {17, 24, 28, 32, 33, 48, 63, 64}, ni {512, 768, 2048, 4096},
//    both 16_k8 (sum_no < 4096) and 32_k4 (sum_no >= 4096), multi-matrix count {2, 3, 4} with
//    non-multiple-of-16/32 tails, and Metal ICB capture + 3x mutated replay for both kernels.
#include "test_utils.hpp"
#include "../src/poly/dense_a10_b32.hpp"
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

struct ScopedB32Override {
    explicit ScopedB32Override(int v) noexcept { p::metal_dense_a10_b32_set_override(v); }
    ~ScopedB32Override() { p::metal_dense_a10_b32_set_override(-1); }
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

struct ScopedLegacyPlanarQ8Reg {
    const void* ptr = nullptr;
    ScopedLegacyPlanarQ8Reg(const void* p_in, size_t b, int ni, int no) : ptr(p_in) {
        p::metal_planar_q8_register(ptr, b, ni, no);
    }
    ~ScopedLegacyPlanarQ8Reg() {
        if (ptr) p::metal_planar_q8_unregister(ptr);
    }
};

std::vector<uint8_t> make_q8_weights(int ni, int no, std::mt19937& rng) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<uint8_t> raw(size_t(no) * row_b);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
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

std::vector<float> ref_gemm_f32(const uint8_t* w_raw, int ni, int no,
                                const float* x, int rows) {
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
    std::vector<float> w_row(static_cast<size_t>(ni));
    for (int o = 0; o < no; ++o) {
        traits->to_float(w_raw + size_t(o) * row_b, w_row.data(), ni);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + size_t(r) * size_t(ni);
            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            int i = 0;
            for (; i + 3 < ni; i += 4) {
                acc0 += double(w_row[size_t(i + 0)]) * double(xr[i + 0]);
                acc1 += double(w_row[size_t(i + 1)]) * double(xr[i + 1]);
                acc2 += double(w_row[size_t(i + 2)]) * double(xr[i + 2]);
                acc3 += double(w_row[size_t(i + 3)]) * double(xr[i + 3]);
            }
            double acc = (acc0 + acc1) + (acc2 + acc3);
            for (; i < ni; ++i) acc += double(w_row[size_t(i)]) * double(xr[i]);
            y[size_t(r) * size_t(no) + size_t(o)] = float(acc);
        }
    }
    return y;
}

struct ErrStat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool ok = true;
};

ErrStat check_err(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol = 5e-3f) {
    ErrStat st;
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.ok = false;
            return st;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    st.rel_err = st.max_abs / (1e-6f + max_ref);
    st.ok = std::isfinite(st.max_abs) && st.rel_err <= rel_tol;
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

    const int env_b32 = md::parse_optional_bool_env("STRATA_METAL_DENSE_A10_B32");
    const bool expect_on = (env_b32 >= 0) ? (env_b32 != 0) : md::metal_tier_defaults_now().dense_a10_b32;
    expect(md::dense_a10_b32_flag_on() == expect_on,
           "default flag must match explicit env or metal_tier_defaults_now().dense_a10_b32");
    if (env_b32 < 0) {
        md::set_metal_autotune_override_for_test(0);
        expect(!md::dense_a10_b32_flag_on(), "autotune=0 must roll flag back to OFF");
        expect(!p::metal_dense_a10_b32_enabled(), "autotune=0 must disable enabled()");
        p::warm_dense_a10_b32_pipelines();
        expect(!md::dense_a10_b32_pipelines_probed(), "autotune=0 warm must compile 0 pipelines");
        expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "autotune=0 warm must allocate 0 bytes");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!expect_on) {
        expect(!md::dense_a10_b32_flag_on(), "default flag must be OFF on non-Apple10/baseline tiers");
        expect(!p::metal_dense_a10_b32_enabled(), "enabled() must be false when default OFF");
        p::warm_dense_a10_b32_pipelines();
        expect(!md::dense_a10_b32_pipelines_probed(), "default OFF warm must compile 0 pipelines");
        expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "default OFF warm must allocate 0 bytes");
    }

    // Explicit override(0) always OFF with 0 allocations / 0 probes (before any warm_dense_a10_b32_pipelines).
    {
        ScopedB32Override ov0(0);
        expect(!md::dense_a10_b32_flag_on(), "override(0) must turn flag OFF");
        expect(!p::metal_dense_a10_b32_enabled(), "override(0) must disable enabled()");
        p::warm_dense_a10_b32_pipelines();
        expect(!md::dense_a10_b32_pipelines_probed(), "override(0) must compile 0 pipelines");
        expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "override(0) must allocate 0 bytes");
    }

    // optimize=false must keep b32 OFF even with override=1.
    {
        ScopedB32Override ov1(1);
        g::metal::set_optimize(false);
        expect(!p::metal_dense_a10_b32_enabled(), "optimize=false must disable dense_a10_b32");
        p::warm_dense_a10_b32_pipelines();
        expect(!md::dense_a10_b32_pipelines_probed(), "optimize=false must compile 0 pipelines");
        expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "optimize=false must allocate 0 bytes");
        g::metal::set_optimize(true);
    }

    // Non-Metal4Mpp backend must stay OFF even with override=1.
    {
        ScopedB32Override ov1(1);
        md::set_mm_backend_for_test(0);  // None
        expect(!p::metal_dense_a10_b32_enabled(), "MmBackend::None must disable dense_a10_b32");
        md::set_mm_backend_for_test(1);  // Metal3Simdgroup
        expect(!p::metal_dense_a10_b32_enabled(), "MmBackend::Metal3Simdgroup must disable dense_a10_b32");
        md::set_mm_backend_for_test(-1);
        expect(!md::dense_a10_b32_pipelines_probed(), "non-Metal4Mpp must compile 0 pipelines");
        expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "non-Metal4Mpp must allocate 0 bytes");
    }

    // Non-Apple10 must stay OFF even with override=1 (real non-Apple10 OR simulated via hw_topo override on Apple10).
    {
        ScopedB32Override ov1(1);
        if (!is_a10) {
            expect(!p::metal_dense_a10_b32_enabled(), "non-Apple10 must stay OFF even with override=1");
            p::warm_dense_a10_b32_pipelines();
            expect(!md::dense_a10_b32_pipelines_probed(), "non-Apple10 must compile 0 pipelines");
            expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "non-Apple10 must allocate 0 bytes");
            Buffer dummy_x(64ULL * 512ULL * sizeof(float));
            expect(p::metal_dense_a10_b32_to_half(dummy_x.as(), 512, 24, s) == nullptr,
                   "non-Apple10 to_half must return nullptr");
            expect(md::dense_a10_b32_scratch_allocated_bytes() == 0,
                   "non-Apple10 to_half must allocate 0 bytes");
        } else {
            md::MetalHwTopo fake = md::hw_topo();
            fake.is_apple10 = false;
            md::set_hw_topo_override_for_test(&fake);
            expect(!p::metal_dense_a10_b32_enabled(), "simulated non-Apple10 must stay OFF with override=1");
            expect(!md::dense_a10_b32_pipelines_probed(), "simulated non-Apple10 must compile 0 pipelines");
            expect(md::dense_a10_b32_scratch_allocated_bytes() == 0, "simulated non-Apple10 must allocate 0 bytes");
            md::set_hw_topo_override_for_test(nullptr);
        }
    }

    if (bad == 0) {
        std::printf("PASS default-OFF / non-Apple10 / non-Metal4Mpp / optimize=false gates (0 B, 0 pipelines)\n");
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

    ScopedB32Override ov1(1);

    constexpr int ni = 512;
    constexpr int no = 64;
    const size_t w_bytes = size_t(no) * q::row_bytes(8, ni);
    Buffer d_w_k8(w_bytes);
    Buffer d_w_raw(w_bytes);
    Buffer d_w_legacy(w_bytes);
    Buffer d_x(size_t(64) * 8448ULL * sizeof(float));
    Buffer d_xh(size_t(64) * 512ULL * sizeof(uint16_t) + 16ULL);
    Buffer d_y(size_t(64) * size_t(no) * sizeof(float) + 16ULL);

    ScopedK8Reg reg_k8(d_w_k8.ptr, w_bytes, ni, no);
    ScopedLegacyPlanarQ8Reg reg_legacy(d_w_legacy.ptr, w_bytes, ni, no);

    // Baseline valid check (true on Apple10, false on non-Apple10).
    expect(p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, 17) == is_a10, "valid rows=17");
    expect(p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, 64) == is_a10, "valid rows=64");
    expect(p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 8192, 64, 64) == is_a10, "exact 1 MiB rows=64 ni=8192");

    // Invalid rows
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, 0), "rows=0 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, 16), "rows=16 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, 65), "rows=65 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 64, -1), "rows=-1 rejected");

    // Invalid ni
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 256, 64, 24), "ni=256 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 640, 64, 24), "ni=640 (non-256) rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 0, 64, 24), "ni=0 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, -512, 64, 24), "ni=-512 rejected");

    // Scratch capacity overflow: 64 * 8448 * 2 = 1,081,344 > 1 MiB
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 8448, 64, 64), "rows*ni*2 > 1 MiB rejected");

    // Invalid no
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 16, 24), "no=16 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 31, 24), "no=31 rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_k8.ptr, 512, 0, 24), "no=0 rejected");

    // Invalid type
    expect(!p::metal_dense_a10_b32_fits(14, d_w_k8.ptr, 512, 64, 24), "type=14 (Q6_K) rejected");
    expect(!p::metal_dense_a10_b32_fits(12, d_w_k8.ptr, 512, 64, 24), "type=12 (Q4_K) rejected");
    expect(!p::metal_dense_a10_b32_fits(30, d_w_k8.ptr, 512, 64, 24), "type=30 (BF16) rejected");

    // Invalid weights: null, un-packed raw, legacy planar Q8 registered, unaligned (+2B)
    expect(!p::metal_dense_a10_b32_fits(8, nullptr, 512, 64, 24), "w==nullptr rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_raw.ptr, 512, 64, 24), "un-packed raw w rejected");
    expect(!p::metal_dense_a10_b32_fits(8, d_w_legacy.ptr, 512, 64, 24), "legacy planar Q8 w rejected");
    const void* w_unaligned = static_cast<const uint8_t*>(d_w_k8.ptr) + 2;
    expect(!p::metal_dense_a10_b32_fits(8, w_unaligned, 512, 64, 24), "unaligned w (+2B) rejected");

    // Multi-matrix guards: count=0, count=9, null arrays, mixed packed/unpacked
    const void* ws9[9] = {d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr,
                          d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr};
    const int nos9[9] = {64, 64, 64, 64, 64, 64, 64, 64, 64};
    expect(!p::metal_dense_a10_b32_many_fits(8, ws9, 512, nos9, 0, 24), "count=0 rejected");
    expect(!p::metal_dense_a10_b32_many_fits(8, ws9, 512, nos9, 9, 24), "count=9 rejected");
    expect(!p::metal_dense_a10_b32_many_fits(8, nullptr, 512, nos9, 2, 24), "ws==nullptr rejected");
    expect(!p::metal_dense_a10_b32_many_fits(8, ws9, 512, nullptr, 2, 24), "n_outs==nullptr rejected");
    const void* ws_mix[2] = {d_w_k8.ptr, d_w_raw.ptr};
    const int nos_mix[2] = {64, 64};
    expect(!p::metal_dense_a10_b32_many_fits(8, ws_mix, 512, nos_mix, 2, 24), "mixed K8/raw rejected");
    const int nos_small[2] = {64, 16};
    expect(!p::metal_dense_a10_b32_many_fits(8, ws9, 512, nos_small, 2, 24), "n_outs[1]=16 rejected");

    // mul_many_f16 pointer guards: x_h==nullptr, odd x_h (+1B), ys==nullptr, ys[j]==nullptr
    float* ys_ok[2] = {d_y.as(), d_y.as()};
    float* ys_null_el[2] = {d_y.as(), nullptr};
    const void* xh_odd = static_cast<const uint8_t*>(d_xh.ptr) + 1;
    expect(!p::metal_dense_a10_b32_mul_many_f16(8, ws9, nullptr, ys_ok, nos9, 2, 512, 24, s),
           "mul_many x_h==nullptr rejected");
    expect(!p::metal_dense_a10_b32_mul_many_f16(8, ws9, xh_odd, ys_ok, nos9, 2, 512, 24, s),
           "mul_many odd x_h rejected");
    expect(!p::metal_dense_a10_b32_mul_many_f16(8, ws9, d_xh.ptr, nullptr, nos9, 2, 512, 24, s),
           "mul_many ys==nullptr rejected");
    expect(!p::metal_dense_a10_b32_mul_many_f16(8, ws9, d_xh.ptr, ys_null_el, nos9, 2, 512, 24, s),
           "mul_many ys[1]==nullptr rejected");
    expect(!p::metal_dense_a10_b32_mul_f16(8, d_w_k8.ptr, nullptr, d_y.as(), 512, 64, 24, s),
           "mul_f16 x_h==nullptr rejected");
    expect(!p::metal_dense_a10_b32_mul_f16(8, d_w_k8.ptr, d_xh.ptr, nullptr, 512, 64, 24, s),
           "mul_f16 y==nullptr rejected");

    // to_half guards
    const auto* x_odd = reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_x.ptr) + 1);
    expect(p::metal_dense_a10_b32_to_half(nullptr, 512, 24, s) == nullptr, "to_half x==nullptr rejected");
    expect(p::metal_dense_a10_b32_to_half(x_odd, 512, 24, s) == nullptr, "to_half misaligned x rejected");
    expect(p::metal_dense_a10_b32_to_half(d_x.as(), 0, 24, s) == nullptr, "to_half ni=0 rejected");
    expect(p::metal_dense_a10_b32_to_half(d_x.as(), 514, 24, s) == nullptr, "to_half ni%4!=0 rejected");
    expect(p::metal_dense_a10_b32_to_half(d_x.as(), 512, 0, s) == nullptr, "to_half rows=0 rejected");
    expect(p::metal_dense_a10_b32_to_half(d_x.as(), 512, 65, s) == nullptr, "to_half rows=65 rejected");
    expect(p::metal_dense_a10_b32_to_half(d_x.as(), 8448, 64, s) == nullptr, "to_half >1MiB rejected");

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
        {"poly_a10_b32_f32_to_half",      false, 256u},
        {"poly_a10_b32_pipe_q8_k8_16_k8", true,  256u},
        {"poly_a10_b32_q8_k8_32_k4",      true,  128u},
    };
    const auto& src = md::dense_a10_b32_source();
    int bad = 0;
    for (const auto& sp : kSpecs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10_b32", src.c_str(), sp.name, err, sp.fast_math);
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
        std::printf("PASS compile-check: 3/3 poly_dense_a10_b32 pipelines compiled (max_threads OK)\n");
    }
    return bad;
}

int test_apple10_capture_before_warm(g::Stream s) {
    if (md::dense_a10_b32_scratch_allocated_bytes() != 0) {
        return 0;  // already warmed (e.g. env pre-enabled)
    }
    int bad = 0;
    ScopedB32Override ov1(1);
    Buffer d_x(size_t(32) * 512ULL * sizeof(float));
    ck(g::begin_capture(s));
    void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), 512, 24, s);
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    g::graph_destroy(gr);
    if (xh != nullptr || md::dense_a10_b32_scratch_allocated_bytes() != 0) {
        std::printf("FAIL pre-warm capture: expected nullptr + 0 alloc, got ptr=%p bytes=%zu\n",
                    xh, md::dense_a10_b32_scratch_allocated_bytes());
        ++bad;
    } else {
        std::printf("PASS pre-warm capture guard: returns nullptr cleanly with 0 bytes allocated\n");
    }
    return bad;
}

int test_apple10_f32_to_half_parity(g::Stream s) {
    int bad = 0;
    ScopedB32Override ov1(1);
    struct Case {
        int ni;
        int rows;
        int float_offset;  // 0 = 16B aligned, 1 = 4B-aligned non-16B-aligned
    };
    const Case cases[] = {
        {512,  1,  0},
        {512,  17, 1},
        {768,  32, 1},
        {2048, 33, 0},
        {4096, 64, 1},
        {8192, 64, 0},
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
        void* xh = p::metal_dense_a10_b32_to_half(d_x.as() + c.float_offset, c.ni, c.rows, s);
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
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float clamped = std::clamp(host[i + size_t(c.float_offset)], -65504.0f, 65504.0f);
            const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
            const float got = ggml_fp16_to_fp32(got_bits[i]);
            const float d = std::fabs(got - ref);
            max_err = std::max(max_err, d);
            if (!std::isfinite(got) || d > 1e-3f * (1.0f + std::fabs(ref))) ++mis;
        }
        if (mis > 0) {
            std::printf("FAIL to_half(ni=%d, rows=%d, off=%d): %d mismatches, max_err=%g\n",
                        c.ni, c.rows, c.float_offset, mis, max_err);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 poly_a10_b32_f32_to_half parity (clamp +/-65504, +/-Inf, 4B offset, up to 1 MiB)\n");
    }
    return bad;
}

int test_apple10_single_and_multi_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB32Override ov1(1);

    const std::vector<int> all_rows = {17, 24, 28, 32, 33, 48, 63, 64};

    // 1) Single-matrix parity across both 16_k8 (no < 4096) and 32_k4 (no >= 4096),
    //    covering hoisted 64-K/256-K paths (ni=512/2048/4096) AND generic fallbacks (ni=768 for both, ni=512 for 32_k4).
    struct SingleCase {
        const char* name;
        int ni;
        int no;
        std::vector<int> rows_list;
    };
    const SingleCase single_cases[] = {
        {"16k8_512x32",    512,  32,   all_rows},
        {"16k8_512x47",    512,  47,   all_rows},
        {"16k8_768x47_fb", 768,  47,   all_rows},
        {"16k8_768x512",   768,  512,  {17, 28, 32, 33, 64}},
        {"16k8_2048x512",  2048, 512,  all_rows},
        {"16k8_2048x2048", 2048, 2048, {17, 24, 32, 33, 48, 64}},
        {"16k8_4096x2048", 4096, 2048, {17, 28, 32, 33, 63, 64}},
        {"32k4_512x4096",  512,  4096, {17, 28, 32, 33, 64}},
        {"32k4_768x4113",  768,  4113, {17, 28, 32, 33, 64}},
        {"32k4_2048x4096", 2048, 4096, all_rows},
        {"32k4_2048x4113", 2048, 4113, all_rows},
        {"32k4_2048x8192", 2048, 8192, {17, 28, 32, 33, 48, 64}},
        {"32k4_4096x4113", 4096, 4113, {17, 28, 32, 33, 63, 64}},
    };

    float worst_abs = 0.0f, worst_rel = 0.0f;
    for (const auto& sc : single_cases) {
        auto w_raw = make_q8_weights(sc.ni, sc.no, rng);
        Buffer d_w(w_raw.size());
        d_w.put(w_raw.data(), w_raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, sc.ni, sc.no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, w_raw.size(), sc.ni, sc.no);

        auto x_all = values(size_t(64) * size_t(sc.ni), 0.75f);
        Buffer d_x(x_all);
        Buffer d_y(size_t(64) * size_t(sc.no) * sizeof(float));

        for (int rows : sc.rows_list) {
            auto ref = ref_gemm_f32(w_raw.data(), sc.ni, sc.no, x_all.data(), rows);
            void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), sc.ni, rows, s);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", sc.name, rows);
                ++bad;
                continue;
            }
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(sc.no) * sizeof(float), s));
            if (!p::metal_dense_a10_b32_mul_f16(8, d_w.ptr, xh, d_y.as(), sc.ni, sc.no, rows, s)) {
                std::printf("FAIL %s(rows=%d): mul_f16 returned false\n", sc.name, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_y.read(size_t(rows) * size_t(sc.no));
            auto st = check_err(got, ref);
            worst_abs = std::max(worst_abs, st.max_abs);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.ok) {
                std::printf("FAIL %s(rows=%d): max_abs=%g rel_err=%.2e\n",
                            sc.name, rows, st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    // 2) Multi-matrix count in {2, 3, 4, 5, 8} with mixed non-multiple-of-16/32 n_outs crossing < 4096 and >= 4096.
    struct MultiCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        std::vector<int> rows_list;
    };
    const MultiCase multi_cases[] = {
        {"m2_16k8_tail",     2048, {32, 47},                                  {17, 28, 32, 33, 64}},
        {"m2_16k8_shgu",     2048, {512, 512},                                {17, 24, 32, 48, 64}},
        {"m2_32k4_boundary", 2048, {2049, 2047},                              {17, 28, 32, 33, 63, 64}},  // sum = 4096 exact
        {"m2_32k4_qkvz_ba",  2048, {8192, 64},                                {17, 28, 32, 33, 64}},
        {"m3_16k8_fb768",    768,  {513, 1027, 2049},                         {17, 28, 32, 33, 64}},      // sum = 3589 < 4096
        {"m3_32k4_mixed",    2048, {1000, 1500, 1613},                        {17, 24, 32, 33, 48, 64}},  // sum = 4113 >= 4096
        {"m4_16k8_mixed",    512,  {33, 65, 129, 257},                        {17, 28, 32, 33, 63, 64}},  // sum = 484 < 4096
        {"m4_32k4_mixed",    4096, {1025, 1027, 1029, 1031},                  {17, 28, 32, 33, 64}},      // sum = 4112 >= 4096
        {"m5_16k8_attn_s",   512,  {513, 257, 259, 65, 97},                   {17, 28, 33, 64}},          // sum = 1191 < 4096
        {"m5_32k4_attn",     2048, {4096, 512, 512, 128, 128},                {17, 28, 32, 33, 64}},      // sum = 5376 >= 4096
        {"m8_16k8_max_abi",  512,  {32, 47, 63, 65, 97, 129, 257, 513},       {17, 32, 33, 64}},          // count=8, ptrs[17], sum=1203
        {"m8_32k4_max_abi",  2048, {512, 513, 527, 529, 543, 545, 559, 561},  {17, 28, 33, 64}},          // count=8, ptrs[17], sum=4289
    };

    for (const auto& mc : multi_cases) {
        const int cnt = int(mc.n_outs.size());
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            w_raws[size_t(j)] = make_q8_weights(mc.ni, mc.n_outs[size_t(j)], rng);
            dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
            dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, mc.ni, mc.n_outs[size_t(j)], s);
            dy[size_t(j)] = std::make_unique<Buffer>(size_t(64) * size_t(mc.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = dw[size_t(j)]->ptr;
            ys[j] = dy[size_t(j)]->as();
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                         mc.ni, mc.n_outs[size_t(j)]));
        }

        auto x_all = values(size_t(64) * size_t(mc.ni), 0.75f);
        Buffer d_x(x_all);

        for (int rows : mc.rows_list) {
            void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), mc.ni, rows, s);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", mc.name, rows);
                ++bad;
                continue;
            }
            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(dy[size_t(j)]->ptr, 0xFF,
                                   size_t(rows) * size_t(mc.n_outs[size_t(j)]) * sizeof(float), s));
            }
            if (!p::metal_dense_a10_b32_mul_many_f16(8, ws, xh, ys, mc.n_outs.data(), cnt, mc.ni, rows, s)) {
                std::printf("FAIL %s(rows=%d): mul_many_f16 returned false\n", mc.name, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            for (int j = 0; j < cnt; ++j) {
                auto ref = ref_gemm_f32(w_raws[size_t(j)].data(), mc.ni, mc.n_outs[size_t(j)],
                                        x_all.data(), rows);
                auto got = dy[size_t(j)]->read(size_t(rows) * size_t(mc.n_outs[size_t(j)]));
                auto st = check_err(got, ref);
                worst_abs = std::max(worst_abs, st.max_abs);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.ok) {
                    std::printf("FAIL %s[%d](rows=%d): max_abs=%g rel_err=%.2e\n",
                                mc.name, j, rows, st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 single + multi-matrix (count=1..5,8, 16_k8 + 32_k4, hoisted + fallback) parity: worst_abs=%g worst_rel=%.2e\n",
                    worst_abs, worst_rel);
    }
    return bad;
}

int test_apple10_oob_canary(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB32Override ov1(1);

    constexpr size_t kLeadCanary = 64;
    constexpr size_t kTrailCanary = 1024;
    constexpr uint32_t kCanaryBits = 0x7F123456u;

    struct CanaryCase {
        const char* name;
        int ni;
        int no;
    };
    const CanaryCase cases[] = {
        {"oob_16k8_512x47",   512,  47},
        {"oob_16k8_768x47",   768,  47},
        {"oob_32k4_768x4113", 768,  4113},
        {"oob_32k4_2048x4113", 2048, 4113},
    };
    const int row_cases[] = {17, 33, 49, 63};

    for (const auto& cc : cases) {
        auto w_raw = make_q8_weights(cc.ni, cc.no, rng);
        Buffer d_w(w_raw.size());
        d_w.put(w_raw.data(), w_raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, cc.ni, cc.no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, w_raw.size(), cc.ni, cc.no);

        auto x_all = values(size_t(64) * size_t(cc.ni), 0.75f);
        Buffer d_x(x_all);

        for (int rows : row_cases) {
            const size_t active_el = size_t(rows) * size_t(cc.no);
            const size_t total_el = kLeadCanary + active_el + kTrailCanary;
            std::vector<uint32_t> init_bits(total_el, kCanaryBits);
            for (size_t i = 0; i < active_el; ++i) {
                init_bits[kLeadCanary + i] = 0xFFFFFFFFu;
            }
            Buffer d_y(total_el * sizeof(uint32_t));
            d_y.put(init_bits.data(), total_el * sizeof(uint32_t));

            void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), cc.ni, rows, s);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", cc.name, rows);
                ++bad;
                continue;
            }
            if (!p::metal_dense_a10_b32_mul_f16(8, d_w.ptr, xh, d_y.as() + kLeadCanary, cc.ni, cc.no, rows, s)) {
                std::printf("FAIL %s(rows=%d): mul_f16 returned false\n", cc.name, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            auto got_bits = d_y.read<uint32_t>(total_el);
            size_t canary_corrupt = 0;
            for (size_t i = 0; i < kLeadCanary; ++i) {
                if (got_bits[i] != kCanaryBits) ++canary_corrupt;
            }
            for (size_t i = kLeadCanary + active_el; i < total_el; ++i) {
                if (got_bits[i] != kCanaryBits) ++canary_corrupt;
            }
            if (canary_corrupt > 0) {
                std::printf("FAIL %s(rows=%d): %zu canary words corrupted (OOB write)\n",
                            cc.name, rows, canary_corrupt);
                ++bad;
                continue;
            }

            std::vector<float> got(active_el);
            std::memcpy(got.data(), got_bits.data() + kLeadCanary, active_el * sizeof(float));
            auto ref = ref_gemm_f32(w_raw.data(), cc.ni, cc.no, x_all.data(), rows);
            auto st = check_err(got, ref);
            if (!st.ok) {
                std::printf("FAIL %s(rows=%d): max_abs=%g rel_err=%.2e\n",
                            cc.name, rows, st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 OOB canary guard (no=47/4113, rows=17/33/49/63, 0 corrupted sentinels)\n");
    }
    return bad;
}

int test_apple10_parallel_scope_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB32Override ov1(1);

    constexpr int ni = 2048;
    const int nos[5] = {4113, 513, 1027, 2049, 2064};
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
        dy_ser[size_t(j)] = std::make_unique<Buffer>(size_t(64) * size_t(nos[j]) * sizeof(float));
        dy_par[size_t(j)] = std::make_unique<Buffer>(size_t(64) * size_t(nos[j]) * sizeof(float));
    }
    ck(g::stream_synchronize(s));
    for (int j = 0; j < 5; ++j) {
        regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(), ni, nos[j]));
    }

    auto x_all = values(size_t(64) * size_t(ni), 0.75f);
    Buffer d_x(x_all);

    const void* ws12[2] = {dw[1]->ptr, dw[2]->ptr};
    const int nos12[2] = {nos[1], nos[2]};
    const void* ws34[2] = {dw[3]->ptr, dw[4]->ptr};
    const int nos34[2] = {nos[3], nos[4]};

    for (int rows : {17, 28, 48, 64}) {
        void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), ni, rows, s);
        if (!xh) {
            std::printf("FAIL parallel_scope(rows=%d): to_half failed\n", rows);
            ++bad;
            continue;
        }
        // Serial reference
        for (int j = 0; j < 5; ++j) {
            ck(g::memset_async(dy_ser[size_t(j)]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), s));
            ck(g::memset_async(dy_par[size_t(j)]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), s));
        }
        float* ys12_ser[2] = {dy_ser[1]->as(), dy_ser[2]->as()};
        float* ys34_ser[2] = {dy_ser[3]->as(), dy_ser[4]->as()};
        bool ok_ser = p::metal_dense_a10_b32_mul_f16(8, dw[0]->ptr, xh, dy_ser[0]->as(), ni, nos[0], rows, s) &&
                      p::metal_dense_a10_b32_mul_many_f16(8, ws12, xh, ys12_ser, nos12, 2, ni, rows, s) &&
                      p::metal_dense_a10_b32_mul_many_f16(8, ws34, xh, ys34_ser, nos34, 2, ni, rows, s);
        // Concurrent inside ParallelScope reading the shared pre-converted xh
        float* ys12_par[2] = {dy_par[1]->as(), dy_par[2]->as()};
        float* ys34_par[2] = {dy_par[3]->as(), dy_par[4]->as()};
        bool ok_par = false;
        {
            g::metal::ParallelScope par(s, true);
            ok_par = p::metal_dense_a10_b32_mul_f16(8, dw[0]->ptr, xh, dy_par[0]->as(), ni, nos[0], rows, s) &&
                     p::metal_dense_a10_b32_mul_many_f16(8, ws12, xh, ys12_par, nos12, 2, ni, rows, s) &&
                     p::metal_dense_a10_b32_mul_many_f16(8, ws34, xh, ys34_par, nos34, 2, ni, rows, s);
        }
        if (!ok_ser || !ok_par) {
            std::printf("FAIL parallel_scope(rows=%d): dispatch failed (ser=%d par=%d)\n",
                        rows, int(ok_ser), int(ok_par));
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < 5; ++j) {
            auto got_ser = dy_ser[size_t(j)]->read(size_t(rows) * size_t(nos[j]));
            auto got_par = dy_par[size_t(j)]->read(size_t(rows) * size_t(nos[j]));
            if (std::memcmp(got_ser.data(), got_par.data(), got_ser.size() * sizeof(float)) != 0) {
                std::printf("FAIL parallel_scope[%d](rows=%d): not bitwise identical to serial\n", j, rows);
                ++bad;
            }
            auto ref = ref_gemm_f32(w_raws[size_t(j)].data(), ni, nos[j], x_all.data(), rows);
            auto st = check_err(got_par, ref);
            if (!st.ok) {
                std::printf("FAIL parallel_scope[%d](rows=%d): vs CPU ref max_abs=%g rel_err=%.2e\n",
                            j, rows, st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 ParallelScope shared-x_h concurrency parity (3 concurrent dispatches, 16_k8 + 32_k4, bitwise exact)\n");
    }
    return bad;
}

int test_apple10_icb_mutated_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedB32Override ov1(1);

    struct IcbCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        int rows;
    };
    const IcbCase cases[] = {
        {"icb_16k8_r28",       2048, {2048},       28},
        {"icb_16k8_multi_r48", 512,  {513, 1027},  48},
        {"icb_32k4_r28",       2048, {4113},       28},
        {"icb_32k4_multi_r64", 2048, {2049, 2064}, 64},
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
            void* xh = p::metal_dense_a10_b32_to_half(d_x.as(), ic.ni, ic.rows, s);
            if (!xh) return false;
            return p::metal_dense_a10_b32_mul_many_f16(8, ws, xh, ys, ic.n_outs.data(), cnt, ic.ni, ic.rows, s);
        };

        // Capture once after warm_dense_a10_b32_pipelines()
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

        // 3x mutated replays: mutate input d_x each round, compare graph replay against BOTH
        // CPU FP32 reference AND eager GPU run on the exact same mutated input!
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<float> x_mut(x_el);
            for (size_t i = 0; i < x_el; ++i) {
                x_mut[i] = 0.8f * std::sin(float(i) * (0.29f + 0.13f * float(rep)) + float(rep) * 1.1f);
            }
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
                auto ref = ref_gemm_f32(w_raws[size_t(j)].data(), ic.ni, ic.n_outs[size_t(j)],
                                        x_mut.data(), ic.rows);
                auto st = check_err(got_graph[size_t(j)], ref);
                if (!st.ok) {
                    std::printf("FAIL %s[%d] rep=%d: vs CPU ref max_abs=%g rel_err=%.2e\n",
                                ic.name, j, rep, st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }

        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS Apple10 Metal ICB capture + 3x mutated replay (16_k8 + 32_k4, single + multi, bitwise exact)\n");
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
    std::printf("dense_a10_b32_parity: is_apple10=%d, mm_backend=%s, optimize=%d, flag=%d\n",
                int(md::hw_topo().is_apple10), md::mm_backend_name(),
                int(g::metal::optimize()), int(md::dense_a10_b32_flag_on()));

    int bad = 0;
    bad += test_default_off_and_gates(s, is_a10);

    if (!is_a10) {
        bad += test_hostile_guards(s, false);
        if (md::dense_a10_b32_pipelines_probed() || md::dense_a10_b32_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: probed=%d alloc_bytes=%zu (expected 0/0)\n",
                        int(md::dense_a10_b32_pipelines_probed()),
                        md::dense_a10_b32_scratch_allocated_bytes());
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
        {
            ScopedB32Override ov1(1);
            p::warm_dense_a10_b32_pipelines();
            if (!p::metal_dense_a10_b32_enabled()) {
                std::printf("FAIL Apple10: metal_dense_a10_b32_enabled() remained false after warm\n");
                ++bad;
            }
            if (md::dense_a10_b32_scratch_allocated_bytes() != size_t(64ULL * 8192ULL * 2ULL)) {
                std::printf("FAIL Apple10: scratch bytes=%zu (expected %zu)\n",
                            md::dense_a10_b32_scratch_allocated_bytes(), size_t(64ULL * 8192ULL * 2ULL));
                ++bad;
            }
        }
        bad += test_compile_all_pipelines();
        bad += test_hostile_guards(s, true);
        bad += test_apple10_f32_to_half_parity(s);
        std::mt19937 rng(3232u);
        bad += test_apple10_single_and_multi_parity(s, rng);
        bad += test_apple10_oob_canary(s, rng);
        bad += test_apple10_parallel_scope_parity(s, rng);
        bad += test_apple10_icb_mutated_replay(s, rng);
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("dense_a10_b32_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
