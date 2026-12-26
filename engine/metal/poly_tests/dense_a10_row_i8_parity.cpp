// metal/poly_tests/dense_a10_row_i8_parity.cpp - Unit parity, gate, PersistentWCache
// coexistence/rollback, outlier/NaN sanitization, canary, and capture-safety tests for
// opt-in Apple10 Ultra Metal 4 Row-INT8 dense decode GEMM (rows in [24, 128]).
#include "test_utils.hpp"
#include "../src/poly/dense_a10_row_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

struct ScopedRowI8Override {
    explicit ScopedRowI8Override(int v) noexcept { p::metal_dense_a10_row_i8_set_override(v); }
    ~ScopedRowI8Override() { p::metal_dense_a10_row_i8_set_override(-1); }
};

struct ScopedWCacheOverride {
    explicit ScopedWCacheOverride(int v) noexcept { md::metal_dense_i8_wcache_set_override(v); }
    ~ScopedWCacheOverride() { md::metal_dense_i8_wcache_set_override(-1); }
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
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    const int chunk_rows = std::min(no, 256);
    std::vector<float> chunk(size_t(chunk_rows) * size_t(ni));
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += chunk_rows) {
        const int rc = std::min(chunk_rows, no - r0);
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

std::vector<uint16_t> to_fp16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t*>(dst.data()),
                           static_cast<int64_t>(src.size()));
    return dst;
}

std::vector<float> ref_gemm_f32(const uint8_t* w_raw, int ni, int no,
                                const float* x, int rows, bool sanitize_x = false) {
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t row_b = q::row_bytes(8, ni);
    std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
    std::vector<float> w_row(static_cast<size_t>(ni));
    for (int o = 0; o < no; ++o) {
        traits->to_float(w_raw + size_t(o) * row_b, w_row.data(), ni);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + size_t(r) * size_t(ni);
            double acc = 0.0;
            for (int k = 0; k < ni; ++k) {
                const float xv = (sanitize_x && !std::isfinite(xr[k])) ? 0.0f : xr[k];
                acc += double(w_row[size_t(k)]) * double(xv);
            }
            y[size_t(r) * size_t(no) + size_t(o)] = float(acc);
        }
    }
    return y;
}

struct Parity {
    double cos_sim = 1.0;
    double max_abs = 0.0;
    size_t nan_inf = 0;
    bool ok = true;
};

Parity compare_all(const std::vector<float>& got, const std::vector<float>& ref, double min_cos) {
    Parity st;
    double drg = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float gv = got[i];
        const float rv = ref[i];
        if (!std::isfinite(gv) || !std::isfinite(rv)) {
            ++st.nan_inf;
            continue;
        }
        st.max_abs = std::max(st.max_abs, std::abs(double(gv) - double(rv)));
        drg += double(rv) * double(gv);
        nr += double(rv) * double(rv);
        ng += double(gv) * double(gv);
    }
    const double den = std::sqrt(nr) * std::sqrt(ng);
    st.cos_sim = (den > 0.0) ? (drg / den) : ((nr == 0.0 && ng == 0.0) ? 1.0 : 0.0);
    st.ok = (st.nan_inf == 0 && std::isfinite(st.cos_sim) && st.cos_sim >= min_cos);
    return st;
}

int test_default_off_and_gates(g::Stream s, bool is_ultra_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL gates: %s\n", msg);
            ++bad;
        }
    };

    const int env_val = md::parse_optional_bool_env("STRATA_METAL_DENSE_A10_ROW_I8");
    if (env_val < 0) {
        expect(!md::dense_a10_row_i8_flag_on(), "default flag must be OFF");
        expect(!p::metal_dense_a10_row_i8_enabled(), "enabled() must be false when default OFF");
        p::warm_dense_a10_row_i8_pipelines();
        expect(!md::dense_a10_row_i8_pipelines_probed(), "default OFF warm must compile 0 pipelines");
        expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "default OFF warm must allocate 0 bytes");
    }

    // Explicit override(0) always OFF.
    {
        ScopedRowI8Override ov0(0);
        expect(!md::dense_a10_row_i8_flag_on(), "override(0) must turn flag OFF");
        expect(!p::metal_dense_a10_row_i8_enabled(), "override(0) must disable enabled()");
        p::warm_dense_a10_row_i8_pipelines();
        expect(!md::dense_a10_row_i8_pipelines_probed(), "override(0) must compile 0 pipelines");
        expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "override(0) must allocate 0 bytes");
    }

    // optimize=false stays OFF even with override=1.
    {
        ScopedRowI8Override ov1(1);
        g::metal::set_optimize(false);
        expect(!p::metal_dense_a10_row_i8_enabled(), "optimize=false must disable row_i8");
        p::warm_dense_a10_row_i8_pipelines();
        expect(!md::dense_a10_row_i8_pipelines_probed(), "optimize=false must compile 0 pipelines");
        expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "optimize=false must allocate 0 bytes");
        g::metal::set_optimize(true);
    }

    // Non-Metal4Mpp backend stays OFF even with override=1.
    {
        ScopedRowI8Override ov1(1);
        md::set_mm_backend_for_test(0);
        expect(!p::metal_dense_a10_row_i8_enabled(), "MmBackend::None must disable row_i8");
        md::set_mm_backend_for_test(1);
        expect(!p::metal_dense_a10_row_i8_enabled(), "MmBackend::Metal3Simdgroup must disable row_i8");
        md::set_mm_backend_for_test(-1);
        expect(!md::dense_a10_row_i8_pipelines_probed(), "non-Metal4Mpp must compile 0 pipelines");
        expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "non-Metal4Mpp must allocate 0 bytes");
    }

    // STRATA_METAL_DENSE_I8_WCACHE=0 disables row_i8.
    {
        ScopedRowI8Override ov1(1);
        ScopedWCacheOverride wc0(0);
        expect(!p::metal_dense_a10_row_i8_enabled(), "wcache=0 must disable row_i8");
        expect(!md::dense_a10_row_i8_pipelines_probed(), "wcache=0 must compile 0 pipelines");
        expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "wcache=0 must allocate 0 bytes");
    }

    // Unsupported tiers stay OFF even with override=1.
    {
        ScopedRowI8Override ov1(1);
        if (!is_ultra_a10) {
            expect(!p::metal_dense_a10_row_i8_enabled(), "non-Ultra tier must stay OFF with override=1");
            p::warm_dense_a10_row_i8_pipelines();
            expect(!md::dense_a10_row_i8_pipelines_probed(), "non-Ultra tier must compile 0 pipelines");
            expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "non-Ultra tier must allocate 0 bytes");
        }
        // Explicitly test simulated unsupported tiers (including Apple11 gpu_gen=18, 64c, 256 GiB)
        // on ALL hosts with Metal4Mpp + wcache forced ON so only the tier predicate can reject them.
        {
            ScopedWCacheOverride wc1(1);
            md::set_mm_backend_for_test(int(md::MmBackend::Metal4Mpp));
            auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
                md::MetalHwTopo t{};
                t.is_apple10 = a10;
                t.gpu_gen = gen;
                t.gpu_cores = cores;
                t.host_ram_bytes = ram_gib << 30;
                return t;
            };

            const md::MetalHwTopo f_non_a10     = make_topo(false, 17, 64, 256);
            const md::MetalHwTopo f_small_cores = make_topo(true,  17, 40, 256);
            const md::MetalHwTopo f_low_ram     = make_topo(true,  17, 64,  64);
            const md::MetalHwTopo f_low_gen     = make_topo(true,  16, 64, 256);
            const md::MetalHwTopo f_apple11     = make_topo(true,  18, 64, 256);

            md::set_hw_topo_override_for_test(&f_non_a10);
            expect(!p::metal_dense_a10_row_i8_enabled(), "simulated non-Apple10 must stay OFF");

            md::set_hw_topo_override_for_test(&f_small_cores);
            expect(!p::metal_dense_a10_row_i8_enabled(), "simulated 40-core Apple10 must stay OFF");

            md::set_hw_topo_override_for_test(&f_low_ram);
            expect(!p::metal_dense_a10_row_i8_enabled(), "simulated 64 GiB Apple10 must stay OFF");

            md::set_hw_topo_override_for_test(&f_low_gen);
            expect(!p::metal_dense_a10_row_i8_enabled(), "simulated gpu_gen=16 must stay OFF");

            md::set_hw_topo_override_for_test(&f_apple11);
            expect(!md::is_apple10_ultra_96g_tier(f_apple11), "Apple11 (gpu_gen=18, 64c, 256 GiB) must fail ultra tier predicate");
            expect(!p::metal_dense_a10_row_i8_enabled(), "simulated Apple11 (gpu_gen=18, 64c, 256 GiB) must stay OFF");

            md::set_hw_topo_override_for_test(nullptr);
            md::set_mm_backend_for_test(-1);
            expect(!md::dense_a10_row_i8_pipelines_probed(), "simulated unsupported tiers must compile 0 pipelines");
            expect(md::dense_a10_row_i8_scratch_allocated_bytes() == 0, "simulated unsupported tiers must allocate 0 bytes");
        }
    }

    (void) s;
    if (bad == 0) {
        std::printf("PASS default-OFF / tier whitelist / wcache=0 / non-Metal4Mpp / optimize=false gates\n");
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
        {"poly_a10_row_i8_dq_q8_k8",       false, 256u},
        {"poly_a10_row_i8_f32_to_i8",      false, 256u},
        {"poly_a10_row_i8_h_to_i8",        false, 256u},
        {"poly_a10_row_i8_32x16_tk128_k4", true,  128u},
        {"poly_a10_row_i8_32x32_tk128_k2", true,   64u},
    };
    const auto& src = md::dense_a10_row_i8_source();
    int bad = 0;
    for (const auto& sp : kSpecs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10_row_i8", src.c_str(), sp.name, err, sp.fast_math);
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
        std::printf("PASS compile-check: 5/5 poly_dense_a10_row_i8 pipelines compiled (max_threads OK)\n");
    }
    return bad;
}

int test_hostile_guards(g::Stream s, bool is_ultra_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL guards: %s\n", msg);
            ++bad;
        }
    };

    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);

    constexpr int ni = 1024;
    constexpr int no = 2048;
    const size_t w_bytes = size_t(no) * q::row_bytes(8, ni);
    Buffer d_w_k8(w_bytes);
    Buffer d_w_raw(w_bytes);
    Buffer d_w_legacy(w_bytes);
    Buffer d_x(size_t(128) * 1024ULL * sizeof(float) + 16ULL);
    Buffer d_y(size_t(128) * size_t(no) * sizeof(float) + 16ULL);

    ScopedK8Reg reg_k8(d_w_k8.ptr, w_bytes, ni, no);
    ScopedLegacyPlanarQ8Reg reg_legacy(d_w_legacy.ptr, w_bytes, ni, no);

    // Valid boundaries
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 2048, 24) == is_ultra_a10, "valid rows=24 sum_no=2048");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 2048, 64) == is_ultra_a10, "valid rows=64 sum_no=2048");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 512, 2048, 24) == is_ultra_a10, "valid sh_d ni=512 rows=24");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 512, 2048, 64) == is_ultra_a10, "valid sh_d ni=512 rows=64");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 512, 1024, 64) == is_ultra_a10, "valid ni=512 sum_no=1024 rows=64");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 768, 2048, 24) == is_ultra_a10, "valid ni=768 rows=24");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 512, 65) == is_ultra_a10, "valid rows=65 sum_no=512");
    expect(p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 8192, 512, 128) == is_ultra_a10, "exact 1 MiB rows=128 ni=8192");

    // Invalid rows
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 2048, 0), "rows=0 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 2048, 23), "rows=23 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 2048, 129), "rows=129 rejected");

    // Invalid ni / scratch overflow
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 256, 2048, 24), "ni=256 rows=24 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 256, 2048, 64), "ni=256 rows=64 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 256, 2048, 128), "ni=256 rows=128 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1152, 2048, 24), "ni=1152 (non-256) rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 131328, 2048, 24), "ni>131072 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 8448, 512, 128), "rows*ni > 1 MiB rejected");

    // sum_no gate: >=1024 for rows<=64, >=512 for rows>64; each n_out >= 16
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 1023, 64), "sum_no=1023 @ rows=64 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 511, 65), "sum_no=511 @ rows=65 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_k8.ptr, 1024, 15, 65), "no=15 rejected");

    const void* ws9[9] = {d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr,
                          d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr, d_w_k8.ptr};
    const int nos_shgu[2] = {512, 512};
    expect(p::metal_dense_a10_row_i8_many_fits(8, ws9, 2048, nos_shgu, 2, 24) == is_ultra_a10,
           "sh_gu sum=1024 @ rows=24 allowed");
    expect(p::metal_dense_a10_row_i8_many_fits(8, ws9, 2048, nos_shgu, 2, 64) == is_ultra_a10,
           "sh_gu sum=1024 @ rows=64 allowed");
    expect(p::metal_dense_a10_row_i8_many_fits(8, ws9, 2048, nos_shgu, 2, 65) == is_ultra_a10,
           "sh_gu sum=1024 @ rows=65 allowed");

    // Shape-split routing boundary: 32x32_tk128_k2 only for (rows > 32 && sum_no > 2048).
    expect(!md::dense_a10_row_i8_select_32x32(32, 2048ULL), "rows=32 sum_no=2048 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(32, 2049ULL), "rows=32 sum_no=2049 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(32, 4096ULL), "rows=32 sum_no=4096 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(33, 1024ULL), "sh_gu rows=33 sum_no=1024 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(64, 1024ULL), "sh_gu rows=64 sum_no=1024 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(128, 1024ULL), "sh_gu rows=128 sum_no=1024 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(33, 2048ULL), "wo/sh_d rows=33 sum_no=2048 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(64, 2048ULL), "wo/sh_d rows=64 sum_no=2048 -> 32x16");
    expect(!md::dense_a10_row_i8_select_32x32(128, 2048ULL), "wo/sh_d rows=128 sum_no=2048 -> 32x16");
    expect(md::dense_a10_row_i8_select_32x32(33, 2049ULL), "rows=33 sum_no=2049 -> 32x32");
    expect(md::dense_a10_row_i8_select_32x32(64, 3072ULL), "qkv rows=64 sum_no=3072 -> 32x32");
    expect(md::dense_a10_row_i8_select_32x32(128, 4096ULL), "qkv rows=128 sum_no=4096 -> 32x32");
    const int nos_small_el[2] = {2048, 15};
    expect(!p::metal_dense_a10_row_i8_many_fits(8, ws9, 1024, nos_small_el, 2, 32), "n_outs[1]=15 rejected");
    const int nos9[9] = {256, 256, 256, 256, 256, 256, 256, 256, 256};
    expect(!p::metal_dense_a10_row_i8_many_fits(8, ws9, 1024, nos9, 0, 32), "count=0 rejected");
    expect(!p::metal_dense_a10_row_i8_many_fits(8, ws9, 1024, nos9, 9, 32), "count=9 rejected");
    expect(!p::metal_dense_a10_row_i8_many_fits(8, nullptr, 1024, nos9, 2, 32), "ws==nullptr rejected");
    expect(!p::metal_dense_a10_row_i8_many_fits(8, ws9, 1024, nullptr, 2, 32), "n_outs==nullptr rejected");

    // Type and weight guards
    expect(!p::metal_dense_a10_row_i8_fits(12, d_w_k8.ptr, 1024, 2048, 32), "type=12 rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, nullptr, 1024, 2048, 32), "w==nullptr rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_raw.ptr, 1024, 2048, 32), "un-packed raw w rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, d_w_legacy.ptr, 1024, 2048, 32), "legacy planar Q8 w rejected");
    expect(!p::metal_dense_a10_row_i8_fits(8, static_cast<const uint8_t*>(d_w_k8.ptr) + 2, 1024, 2048, 32),
           "unaligned w (+2B) rejected");

    // mul_many pointer / alignment / stream guards
    float* ys_ok[2] = {d_y.as(), d_y.as()};
    float* ys_null[2] = {d_y.as(), nullptr};
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, d_x.ptr, false, ys_ok, nos_shgu, 2, 1024, 96, nullptr),
           "stream==nullptr rejected");
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, nullptr, false, ys_ok, nos_shgu, 2, 1024, 96, s),
           "x==nullptr rejected");
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, static_cast<const uint8_t*>(d_x.ptr) + 2, false, ys_ok,
                                               nos_shgu, 2, 1024, 96, s),
           "misaligned FP32 x (+2B) rejected");
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, static_cast<const uint8_t*>(d_x.ptr) + 1, true, ys_ok,
                                               nos_shgu, 2, 1024, 96, s),
           "misaligned FP16 x (+1B) rejected");
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, d_x.ptr, false, nullptr, nos_shgu, 2, 1024, 96, s),
           "ys==nullptr rejected");
    expect(!p::metal_dense_a10_row_i8_mul_many(8, ws9, d_x.ptr, false, ys_null, nos_shgu, 2, 1024, 96, s),
           "ys[1]==nullptr rejected");

    if (bad == 0) {
        std::printf("PASS hostile/invalid guards (is_ultra_a10=%d)\n", int(is_ultra_a10));
    }
    return bad;
}

int test_apple10_capture_safety(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();

    constexpr int ni = 1024;
    constexpr int no = 2048;
    constexpr int rows = 32;
    auto w_raw = make_q8_weights(ni, no, rng);
    Buffer d_w(w_raw.size());
    d_w.put(w_raw.data(), w_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg(d_w.ptr, w_raw.size(), ni, no);

    auto x = make_unit_rms_x(rows, ni, 901u);
    Buffer d_x(x);
    Buffer d_y(size_t(rows) * size_t(no) * sizeof(float));

    const md::DqCacheStats st_before = md::metal_dense_i8_wcache_stats();
    ck(g::begin_capture(s));
    const bool ok_cap = p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y.as(), ni, no, rows, s);
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    g::graph_destroy(gr);
    const md::DqCacheStats st_after = md::metal_dense_i8_wcache_stats();

    if (ok_cap || st_after.misses != st_before.misses || st_after.hits != st_before.hits ||
        st_after.used_bytes != st_before.used_bytes) {
        std::printf("FAIL capture safety: ok_cap=%d misses=%llu->%llu hits=%llu->%llu used=%zu->%zu\n",
                    int(ok_cap),
                    static_cast<unsigned long long>(st_before.misses),
                    static_cast<unsigned long long>(st_after.misses),
                    static_cast<unsigned long long>(st_before.hits),
                    static_cast<unsigned long long>(st_after.hits),
                    st_before.used_bytes, st_after.used_bytes);
        ++bad;
    } else {
        std::printf("PASS capture safety: returns false without mutating PersistentWCache\n");
    }
    return bad;
}

int test_apple10_single_and_multi_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();

    const std::vector<int> all_rows = {24, 32, 33, 37, 48, 63, 64, 95, 96, 127, 128};
    double worst_cos = 1.0;

    // Single-matrix parity across ni in {512, 1024, 2048, 4096} and odd tail no, for both FP32 and FP16 x.
    // Covers both 32x16_tk128_k4 (sum_no <= 2048 or rows <= 32) and 32x32_tk128_k2 (sum_no > 2048 && rows > 32).
    struct SingleCase {
        const char* name;
        int ni;
        int no;
        std::vector<int> rows;
    };
    const SingleCase singles[] = {
        {"s_shd_512x2048", 512,  2048, {24, 32, 33, 48, 63, 64, 96, 128}},
        {"s_512x2053",     512,  2053, {33, 48, 63, 64, 96, 128}},
        {"s_1024x2048",    1024, 2048, all_rows},
        {"s_1024x2061",    1024, 2061, {24, 33, 37, 63, 64, 95, 127, 128}},
        {"s_2048x2048",    2048, 2048, {24, 32, 33, 48, 64, 96, 128}},
        {"s_2048x513",     2048, 513,  {95, 96, 127, 128}},
        {"s_4096x2053",    4096, 2053, {24, 33, 37, 64, 96, 128}},
    };
    for (const auto& sc : singles) {
        auto w_raw = make_q8_weights(sc.ni, sc.no, rng);
        Buffer d_w(w_raw.size());
        d_w.put(w_raw.data(), w_raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, sc.ni, sc.no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, w_raw.size(), sc.ni, sc.no);

        auto x_f32 = make_unit_rms_x(128, sc.ni, 1100u + uint32_t(sc.ni + sc.no));
        auto x_f16 = to_fp16_vec(x_f32);
        Buffer d_xf(x_f32);
        Buffer d_xh(x_f16.size() * sizeof(uint16_t));
        d_xh.put(x_f16.data(), x_f16.size() * sizeof(uint16_t));
        Buffer d_y(size_t(128) * size_t(sc.no) * sizeof(float));

        for (int rows : sc.rows) {
            auto ref = ref_gemm_f32(w_raw.data(), sc.ni, sc.no, x_f32.data(), rows);
            for (bool is_half : {false, true}) {
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(sc.no) * sizeof(float), s));
                if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, is_half ? d_xh.ptr : d_xf.ptr,
                                                   is_half, d_y.as(), sc.ni, sc.no, rows, s)) {
                    std::printf("FAIL %s(rows=%d, half=%d): returned false\n", sc.name, rows, int(is_half));
                    ++bad;
                    continue;
                }
                const int exp_tn = md::dense_a10_row_i8_select_32x32(rows, uint64_t(sc.no)) ? 32 : 16;
                const int got_tn = md::dense_a10_row_i8_last_tile_n();
                if (got_tn != exp_tn) {
                    std::printf("FAIL %s(rows=%d, half=%d): dispatched tile_n=%d expected %d\n",
                                sc.name, rows, int(is_half), got_tn, exp_tn);
                    ++bad;
                }
                ck(g::stream_synchronize(s));
                auto got = d_y.read(size_t(rows) * size_t(sc.no));
                auto st = compare_all(got, ref, 0.9999);
                worst_cos = std::min(worst_cos, st.cos_sim);
                if (!st.ok) {
                    std::printf("FAIL %s(rows=%d, half=%d): cos=%.6f max_abs=%.5f nan=%zu\n",
                                sc.name, rows, int(is_half), st.cos_sim, st.max_abs, st.nan_inf);
                    ++bad;
                }
            }
        }
    }

    // Multi-matrix parity: count in {2, 3, 8} + duplicate weight pointer in count=2.
    struct MultiCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        std::vector<int> rows;
        bool dup_w0 = false;
    };
    const MultiCase multis[] = {
        {"m2_shgu",        2048, {512, 512},                               {24, 32, 33, 48, 63, 64, 96, 128}, false},
        {"m2_tail32_17",   512,  {1024, 17},                               {32, 33, 48, 63, 64, 96, 128},     false},
        {"m2_tail32_33",   512,  {1024, 33},                               {32, 33, 48, 63, 64, 96, 128},     false},
        {"m2_tail32_100",  512,  {1024, 100},                              {32, 33, 48, 63, 64, 96, 128},     false},
        {"m2_odd_tail",    1024, {1025, 1023},                             {24, 33, 37, 64, 95, 128},         false},
        {"m2_dup_ptr",     1024, {2048, 2048},                             {32, 64},                          true},
        {"m3_tail32",      512,  {100, 33, 891},                           {32, 33, 48, 63, 64, 96, 128},     false},
        {"m3_tail32_17",   512,  {17, 33, 1000},                           {32, 33, 48, 63, 64, 96, 128},     false},
        {"m3_tail32_gt2k", 512,  {17, 33, 2001},                           {32, 33, 48, 63, 64, 96, 128},     false},
        {"m3_qsa_mixed",   2048, {2049, 513, 515},                         {24, 33, 48, 63, 64, 96, 128},     false},
        {"m8_max_abi",     1024, {256, 257, 259, 261, 263, 265, 267, 269}, {24, 33, 37, 64, 95, 128},         false},
    };
    for (const auto& mc : multis) {
        const int cnt = int(mc.n_outs.size());
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            if (mc.dup_w0 && j > 0) {
                w_raws[size_t(j)] = w_raws[0];
                ws[j] = dw[0]->ptr;
            } else {
                w_raws[size_t(j)] = make_q8_weights(mc.ni, mc.n_outs[size_t(j)], rng);
                dw[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
                dw[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
                p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, mc.ni, mc.n_outs[size_t(j)], s);
                ws[j] = dw[size_t(j)]->ptr;
            }
            dy[size_t(j)] = std::make_unique<Buffer>(size_t(128) * size_t(mc.n_outs[size_t(j)]) * sizeof(float));
            ys[j] = dy[size_t(j)]->as();
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            if (!mc.dup_w0 || j == 0) {
                regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr, w_raws[size_t(j)].size(),
                                                             mc.ni, mc.n_outs[size_t(j)]));
            }
        }

        auto x_f32 = make_unit_rms_x(128, mc.ni, 2200u + uint32_t(mc.ni + cnt));
        auto x_f16 = to_fp16_vec(x_f32);
        Buffer d_xf(x_f32);
        Buffer d_xh(x_f16.size() * sizeof(uint16_t));
        d_xh.put(x_f16.data(), x_f16.size() * sizeof(uint16_t));

        for (int rows : mc.rows) {
            for (bool is_half : {false, true}) {
                for (int j = 0; j < cnt; ++j) {
                    ck(g::memset_async(dy[size_t(j)]->ptr, 0xFF,
                                       size_t(rows) * size_t(mc.n_outs[size_t(j)]) * sizeof(float), s));
                }
                if (!p::metal_dense_a10_row_i8_mul_many(8, ws, is_half ? d_xh.ptr : d_xf.ptr, is_half,
                                                        ys, mc.n_outs.data(), cnt, mc.ni, rows, s)) {
                    std::printf("FAIL %s(rows=%d, half=%d): returned false\n", mc.name, rows, int(is_half));
                    ++bad;
                    continue;
                }
                uint64_t sum_no = 0;
                for (int j = 0; j < cnt; ++j) sum_no += uint64_t(mc.n_outs[size_t(j)]);
                const int exp_tn = md::dense_a10_row_i8_select_32x32(rows, sum_no) ? 32 : 16;
                const int got_tn = md::dense_a10_row_i8_last_tile_n();
                if (got_tn != exp_tn) {
                    std::printf("FAIL %s(rows=%d, half=%d): dispatched tile_n=%d expected %d (sum_no=%llu)\n",
                                mc.name, rows, int(is_half), got_tn, exp_tn,
                                static_cast<unsigned long long>(sum_no));
                    ++bad;
                }
                ck(g::stream_synchronize(s));
                for (int j = 0; j < cnt; ++j) {
                    auto ref = ref_gemm_f32(w_raws[size_t(j)].data(), mc.ni, mc.n_outs[size_t(j)],
                                            x_f32.data(), rows);
                    auto got = dy[size_t(j)]->read(size_t(rows) * size_t(mc.n_outs[size_t(j)]));
                    auto st = compare_all(got, ref, 0.9999);
                    worst_cos = std::min(worst_cos, st.cos_sim);
                    if (!st.ok) {
                        std::printf("FAIL %s[%d](rows=%d, half=%d): cos=%.6f max_abs=%.5f nan=%zu\n",
                                    mc.name, j, rows, int(is_half), st.cos_sim, st.max_abs, st.nan_inf);
                        ++bad;
                    }
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS single + multi (count=1,2,3,8, dup ptr, FP32+FP16 x) parity: worst_cos=%.6f\n",
                    worst_cos);
    }
    return bad;
}

int test_apple10_wcache_coexistence_and_rollback(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);

    constexpr int ni = 2048;
    constexpr int no = 2048;
    constexpr int rows = 128;

    auto w_raw = make_q8_weights(ni, no, rng);
    Buffer d_w(w_raw.size());
    d_w.put(w_raw.data(), w_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg(d_w.ptr, w_raw.size(), ni, no);

    auto x_f32 = make_unit_rms_x(rows, ni, 3301u);
    Buffer d_x(x_f32);
    Buffer d_y_row(size_t(rows) * size_t(no) * sizeof(float));
    Buffer d_y_di8_a(size_t(rows) * size_t(no) * sizeof(float));
    Buffer d_y_di8_b(size_t(rows) * size_t(no) * sizeof(float));

    // 1) Cache miss -> cache hit for dense_a10_row_i8.
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y_row.as(), ni, no, rows, s)) {
        std::printf("FAIL wcache: cold row_i8 call returned false\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    const md::DqCacheStats st1 = md::metal_dense_i8_wcache_stats();
    if (st1.misses < 1 || st1.hits != 0) {
        std::printf("FAIL wcache cold: misses=%llu hits=%llu (expected >=1, 0)\n",
                    static_cast<unsigned long long>(st1.misses),
                    static_cast<unsigned long long>(st1.hits));
        ++bad;
    }

    if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y_row.as(), ni, no, rows, s)) {
        std::printf("FAIL wcache: warm row_i8 call returned false\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    const md::DqCacheStats st2 = md::metal_dense_i8_wcache_stats();
    if (st2.misses != st1.misses || st2.hits < 1) {
        std::printf("FAIL wcache warm: misses=%llu->%llu hits=%llu->%llu\n",
                    static_cast<unsigned long long>(st1.misses),
                    static_cast<unsigned long long>(st2.misses),
                    static_cast<unsigned long long>(st1.hits),
                    static_cast<unsigned long long>(st2.hits));
        ++bad;
    }

    // 2) Coexistence with metal_dense_i8_mul_f32 (fmt_tag=1, DenseI8Mode::Row) at R=128:
    //    Compare result populated by row_i8 vs freshly populated by poly_dq_i8_row_q8_0_k8 (BIT-IDENTICAL).
    {
        md::set_prefill_a10_for_test(1, 1, false);
        md::set_dense_i8_r256_opt_for_test(1);
        md::set_dense_i8_mode(2, false, 1, 1, 0);
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::SplitKDyn4_64x64);

        const md::DqCacheStats st_pre_di8 = md::metal_dense_i8_wcache_stats();
        if (!md::metal_dense_i8_mul_f32(d_w.ptr, 8, no, ni, d_x.as(), rows, d_y_di8_a.as(), s)) {
            std::printf("FAIL coexist: metal_dense_i8_mul_f32 (warm fmt_tag=1) returned false\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));
        const md::DqCacheStats st_post_di8 = md::metal_dense_i8_wcache_stats();
        if (st_post_di8.hits <= st_pre_di8.hits || st_post_di8.misses != st_pre_di8.misses) {
            std::printf("FAIL coexist: dense_i8 did not HIT row_i8's fmt_tag=1 entry (hits %llu->%llu, misses %llu->%llu)\n",
                        static_cast<unsigned long long>(st_pre_di8.hits),
                        static_cast<unsigned long long>(st_post_di8.hits),
                        static_cast<unsigned long long>(st_pre_di8.misses),
                        static_cast<unsigned long long>(st_post_di8.misses));
            ++bad;
        }

        // Now clear cache and let dense_i8 populate via mm.metal's poly_dq_i8_row_q8_0_k8.
        md::metal_dense_i8_wcache_clear();
        md::metal_dense_i8_wcache_reset_stats();
        if (!md::metal_dense_i8_mul_f32(d_w.ptr, 8, no, ni, d_x.as(), rows, d_y_di8_b.as(), s)) {
            std::printf("FAIL coexist: metal_dense_i8_mul_f32 (cold) returned false\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));
        auto got_a = d_y_di8_a.read(size_t(rows) * size_t(no));
        auto got_b = d_y_di8_b.read(size_t(rows) * size_t(no));
        if (std::memcmp(got_a.data(), got_b.data(), got_a.size() * sizeof(float)) != 0) {
            std::printf("FAIL coexist: fmt_tag=1 populated by row_i8 vs poly_dq_i8_row_q8_0_k8 is NOT bit-identical\n");
            ++bad;
        }

        // Verify row_i8 hits dense_i8's fmt_tag=1 entry cleanly.
        const md::DqCacheStats st_pre_r = md::metal_dense_i8_wcache_stats();
        if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y_row.as(), ni, no, rows, s)) {
            std::printf("FAIL coexist: row_i8 (warm after dense_i8) returned false\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));
        const md::DqCacheStats st_post_r = md::metal_dense_i8_wcache_stats();
        if (st_post_r.hits <= st_pre_r.hits || st_post_r.misses != st_pre_r.misses) {
            std::printf("FAIL coexist: row_i8 did not HIT dense_i8's fmt_tag=1 entry\n");
            ++bad;
        }

        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
        md::set_dense_i8_mode(-1);
        md::set_dense_i8_r256_opt_for_test(-1);
        md::set_prefill_a10_for_test(-1, -1, false);
    }

    // 3) ScopedSuppressPersistentWCache fails closed cleanly without leaking entries.
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    bool sup_ok = false;
    {
        md::ScopedSuppressPersistentWCache sup(true);
        sup_ok = p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y_row.as(), ni, no, rows, s);
    }
    const md::DqCacheStats st_sup = md::metal_dense_i8_wcache_stats();
    if (sup_ok || st_sup.misses != 0 || st_sup.hits != 0 || st_sup.used_bytes != 0) {
        std::printf("FAIL suppress: ok=%d misses=%llu hits=%llu used=%zu\n",
                    int(sup_ok),
                    static_cast<unsigned long long>(st_sup.misses),
                    static_cast<unsigned long long>(st_sup.hits),
                    st_sup.used_bytes);
        ++bad;
    }

    if (bad == 0) {
        std::printf("PASS PersistentWCache hit, fmt_tag=1 bit-identical coexistence with dense_i8 R=128, and suppress rollback\n");
    }
    return bad;
}

int test_apple10_outlier_and_nan(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);

    constexpr int ni = 2048;
    constexpr int no = 2048;
    constexpr int rows = 64;
    auto w_raw = make_q8_weights(ni, no, rng);
    Buffer d_w(w_raw.size());
    d_w.put(w_raw.data(), w_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg(d_w.ptr, w_raw.size(), ni, no);

    // Outlier +-1000 mixed with pure 1e-3 rows + NaN/+Inf/-Inf sanitization.
    std::vector<float> x(size_t(rows) * size_t(ni));
    std::mt19937 rng2(4242u);
    std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
    for (float& v : x) v = tiny(rng2);
    for (int r = 32; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(ni);
        x[base + size_t((r * 37) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
        x[base + size_t((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
    }
    auto x_nan = x;
    x_nan[0] = std::numeric_limits<float>::quiet_NaN();
    x_nan[1] = std::numeric_limits<float>::infinity();
    x_nan[2] = -std::numeric_limits<float>::infinity();
    x_nan[size_t(33) * size_t(ni) + 5] = std::numeric_limits<float>::quiet_NaN();

    Buffer d_x(x_nan);
    auto x_nan_h = to_fp16_vec(x_nan);
    Buffer d_xh(x_nan_h.size() * sizeof(uint16_t));
    d_xh.put(x_nan_h.data(), x_nan_h.size() * sizeof(uint16_t));
    Buffer d_y(size_t(rows) * size_t(no) * sizeof(float));

    auto ref_all = ref_gemm_f32(w_raw.data(), ni, no, x_nan.data(), rows, /*sanitize_x=*/true);
    for (bool is_half : {false, true}) {
        ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
        if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, is_half ? d_xh.ptr : d_x.ptr,
                                           is_half, d_y.as(), ni, no, rows, s)) {
            std::printf("FAIL outlier(half=%d): returned false\n", int(is_half));
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto got = d_y.read(size_t(rows) * size_t(no));
        auto st_all = compare_all(got, ref_all, 0.999);
        std::vector<float> got_tiny(got.begin(), got.begin() + long(32) * long(no));
        std::vector<float> ref_tiny(ref_all.begin(), ref_all.begin() + long(32) * long(no));
        auto st_tiny = compare_all(got_tiny, ref_tiny, 0.999);
        if (!st_all.ok || !st_tiny.ok) {
            std::printf("FAIL outlier(half=%d): all(cos=%.6f nan=%zu) tiny(cos=%.6f nan=%zu)\n",
                        int(is_half), st_all.cos_sim, st_all.nan_inf, st_tiny.cos_sim, st_tiny.nan_inf);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS |x|=1000 outlier + pure 1e-3 rows + NaN/Inf sanitization (FP32+FP16 x)\n");
    }
    return bad;
}

int test_apple10_oob_canary(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    ScopedRowI8Override ov1(1);
    ScopedWCacheOverride wc1(1);

    constexpr size_t kLeadCanary = 64;
    constexpr size_t kTrailCanary = 1024;
    constexpr uint32_t kCanaryBits = 0x7F123456u;

    constexpr int ni = 1024;
    constexpr int no = 2053;
    auto w_raw = make_q8_weights(ni, no, rng);
    Buffer d_w(w_raw.size());
    d_w.put(w_raw.data(), w_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg(d_w.ptr, w_raw.size(), ni, no);

    auto x_all = make_unit_rms_x(128, ni, 5555u);
    Buffer d_x(x_all);

    for (int rows : {24, 33, 37, 48, 63, 64, 95, 127}) {
        const size_t active_el = size_t(rows) * size_t(no);
        const size_t total_el = kLeadCanary + active_el + kTrailCanary;
        std::vector<uint32_t> init_bits(total_el, kCanaryBits);
        for (size_t i = 0; i < active_el; ++i) init_bits[kLeadCanary + i] = 0xFFFFFFFFu;
        Buffer d_y(total_el * sizeof(uint32_t));
        d_y.put(init_bits.data(), total_el * sizeof(uint32_t));

        if (!p::metal_dense_a10_row_i8_mul(8, d_w.ptr, d_x.ptr, false, d_y.as() + kLeadCanary,
                                           ni, no, rows, s)) {
            std::printf("FAIL canary(rows=%d): returned false\n", rows);
            ++bad;
            continue;
        }
        const int exp_tn = md::dense_a10_row_i8_select_32x32(rows, uint64_t(no)) ? 32 : 16;
        if (md::dense_a10_row_i8_last_tile_n() != exp_tn) {
            std::printf("FAIL canary(rows=%d): dispatched tile_n=%d expected %d\n",
                        rows, md::dense_a10_row_i8_last_tile_n(), exp_tn);
            ++bad;
        }
        ck(g::stream_synchronize(s));

        auto got_bits = d_y.read<uint32_t>(total_el);
        size_t corrupt = 0;
        for (size_t i = 0; i < kLeadCanary; ++i) {
            if (got_bits[i] != kCanaryBits) ++corrupt;
        }
        for (size_t i = kLeadCanary + active_el; i < total_el; ++i) {
            if (got_bits[i] != kCanaryBits) ++corrupt;
        }
        if (corrupt > 0) {
            std::printf("FAIL canary(rows=%d): %zu sentinel words corrupted\n", rows, corrupt);
            ++bad;
        }
    }

    // Multi-matrix tail canary: {17, 33, 1000} and {100, 1024} (sum_no <= 2048 -> 32x16_tk128_k4)
    // plus {17, 33, 2001} (sum_no = 2051 > 2048 -> 32x32_tk128_k2 for rows > 32).
    const std::vector<int> tail_cases[3] = {{17, 33, 1000}, {100, 1024}, {17, 33, 2001}};
    for (const auto& n_outs : tail_cases) {
        const int cnt = int(n_outs.size());
        uint64_t sum_no = 0;
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        const void* ws[3]{};
        for (int j = 0; j < cnt; ++j) {
            sum_no += uint64_t(n_outs[size_t(j)]);
            auto wm = make_q8_weights(ni, n_outs[size_t(j)], rng);
            dw[size_t(j)] = std::make_unique<Buffer>(wm.size());
            dw[size_t(j)]->put(wm.data(), wm.size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[size_t(j)]->ptr, ni, n_outs[size_t(j)], s);
            ws[j] = dw[size_t(j)]->ptr;
        }
        ck(g::stream_synchronize(s));
        for (int j = 0; j < cnt; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[size_t(j)]->ptr,
                                                         size_t(n_outs[size_t(j)]) * q::row_bytes(8, ni),
                                                         ni, n_outs[size_t(j)]));
        }
        for (int rows : {33, 63, 64, 95, 127}) {
            std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
            float* ys[3]{};
            for (int j = 0; j < cnt; ++j) {
                const size_t active_el = size_t(rows) * size_t(n_outs[size_t(j)]);
                const size_t total_el = kLeadCanary + active_el + kTrailCanary;
                std::vector<uint32_t> init_bits(total_el, kCanaryBits);
                for (size_t i = 0; i < active_el; ++i) init_bits[kLeadCanary + i] = 0xFFFFFFFFu;
                dy[size_t(j)] = std::make_unique<Buffer>(total_el * sizeof(uint32_t));
                dy[size_t(j)]->put(init_bits.data(), total_el * sizeof(uint32_t));
                ys[j] = dy[size_t(j)]->as() + kLeadCanary;
            }
            if (!p::metal_dense_a10_row_i8_mul_many(8, ws, d_x.ptr, false, ys, n_outs.data(), cnt, ni, rows, s)) {
                std::printf("FAIL multi-canary(cnt=%d rows=%d): returned false\n", cnt, rows);
                ++bad;
                continue;
            }
            const int exp_tn = md::dense_a10_row_i8_select_32x32(rows, sum_no) ? 32 : 16;
            if (md::dense_a10_row_i8_last_tile_n() != exp_tn) {
                std::printf("FAIL multi-canary(cnt=%d sum_no=%llu rows=%d): dispatched tile_n=%d expected %d\n",
                            cnt, static_cast<unsigned long long>(sum_no), rows,
                            md::dense_a10_row_i8_last_tile_n(), exp_tn);
                ++bad;
            }
            ck(g::stream_synchronize(s));
            for (int j = 0; j < cnt; ++j) {
                const size_t active_el = size_t(rows) * size_t(n_outs[size_t(j)]);
                const size_t total_el = kLeadCanary + active_el + kTrailCanary;
                auto got_bits = dy[size_t(j)]->read<uint32_t>(total_el);
                size_t corrupt = 0;
                for (size_t i = 0; i < kLeadCanary; ++i) {
                    if (got_bits[i] != kCanaryBits) ++corrupt;
                }
                for (size_t i = kLeadCanary + active_el; i < total_el; ++i) {
                    if (got_bits[i] != kCanaryBits) ++corrupt;
                }
                if (corrupt > 0) {
                    std::printf("FAIL multi-canary(cnt=%d j=%d no=%d rows=%d): %zu sentinel words corrupted\n",
                                cnt, j, n_outs[size_t(j)], rows, corrupt);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS OOB canary guard (no=2053 + multi tail {17,33,1000}/{100,1024}/{17,33,2001}, 0 corrupted sentinels)\n");
    }
    return bad;
}

int test_apple10_icb_replay_r64(g::Stream s, std::mt19937& rng) {
    struct DqArgs {
        const void* w_k8 = nullptr;
        void* dst_i8 = nullptr;
        float* dst_s = nullptr;
        uint64_t row_bytes = 0;
        int32_t ni = 0;
        int32_t no = 0;
    };
    static_assert(sizeof(DqArgs) == 40);

    struct QuantArgs {
        const void* x = nullptr;
        void* x_i8 = nullptr;
        float* x_s = nullptr;
        int32_t ni = 0;
        int32_t rows = 0;
    };
    static_assert(sizeof(QuantArgs) == 32);

    struct RowI8Args {
        const void* w[8]{};
        float* y[8]{};
        const void* x_i8 = nullptr;
        const float* x_s = nullptr;
        const float* w_s[8]{};
        uint32_t no[8]{};
        uint32_t tile_off[9]{};
        int32_t ni = 0;
        int32_t rows = 0;
        int32_t count = 0;
    };
    static_assert(sizeof(RowI8Args) == 288);

    const auto& src = md::dense_a10_row_i8_source();
    std::string err;
    auto* p_dq = g::metal::pipeline("poly_dense_a10_row_i8", src.c_str(), "poly_a10_row_i8_dq_q8_k8", err, false);
    auto* p_f32 = g::metal::pipeline("poly_dense_a10_row_i8", src.c_str(), "poly_a10_row_i8_f32_to_i8", err, false);
    auto* p_mm16 = g::metal::pipeline("poly_dense_a10_row_i8", src.c_str(), "poly_a10_row_i8_32x16_tk128_k4", err, true);
    auto* p_mm32 = g::metal::pipeline("poly_dense_a10_row_i8", src.c_str(), "poly_a10_row_i8_32x32_tk128_k2", err, true);
    if (!p_dq || !p_f32 || !p_mm16 || !p_mm32 ||
        g::metal::max_threads(p_mm16) < 128u || g::metal::max_threads(p_mm32) < 64u) {
        std::printf("FAIL icb_replay_r64: pipeline lookup failed (%s)\n", err.c_str());
        return 1;
    }

    // Production API stays capture-safe (returns false during capture because of PersistentWCache);
    // verify raw kernel graph capture + 3x mutated replay matching shape-split routing at rows=64:
    // sum_no <= 2048 (sh_gu, sh_d) -> 32x16_tk128_k4; sum_no > 2048 (qkv) -> 32x32_tk128_k2.
    struct IcbCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
    };
    const IcbCase cases[] = {
        {"icb_sh_gu_r64", 2048, {512, 512}},
        {"icb_sh_d_r64",  512,  {2048}},
        {"icb_qkv_r64",   2048, {2048, 512, 512}},
    };
    constexpr int kRows = 64;
    int bad = 0;

    for (const auto& ic : cases) {
        const int cnt = int(ic.n_outs.size());
        uint64_t sum_no = 0;
        for (int j = 0; j < cnt; ++j) sum_no += uint64_t(ic.n_outs[size_t(j)]);
        const bool use_32x32 = md::dense_a10_row_i8_select_32x32(kRows, sum_no);
        auto* p_mm = use_32x32 ? p_mm32 : p_mm16;
        const uint32_t tile_n = use_32x32 ? 32u : 16u;
        const uint32_t tg_threads = use_32x32 ? 64u : 128u;
        const uint64_t row_bytes = uint64_t(ic.ni / 256) * 272ULL;
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> d_wk8(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> d_wi8(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> d_ws(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> d_y(static_cast<size_t>(cnt));

        for (int j = 0; j < cnt; ++j) {
            const int cur_no = ic.n_outs[size_t(j)];
            w_raws[size_t(j)] = make_q8_weights(ic.ni, cur_no, rng);
            d_wk8[size_t(j)] = std::make_unique<Buffer>(w_raws[size_t(j)].size());
            d_wk8[size_t(j)]->put(w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
            p::repack_q8_0_to_k8_inplace_gpu(d_wk8[size_t(j)]->ptr, ic.ni, cur_no, s);

            const size_t w_i8_bytes = size_t(cur_no) * size_t(ic.ni);
            const size_t ws_bytes = size_t(cur_no) * sizeof(float);
            d_wi8[size_t(j)] = std::make_unique<Buffer>(w_i8_bytes);
            d_ws[size_t(j)] = std::make_unique<Buffer>(ws_bytes);
            d_y[size_t(j)] = std::make_unique<Buffer>(size_t(kRows) * size_t(cur_no) * sizeof(float));

            DqArgs da{};
            da.w_k8 = d_wk8[size_t(j)]->ptr;
            da.dst_i8 = d_wi8[size_t(j)]->ptr;
            da.dst_s = d_ws[size_t(j)]->as();
            da.row_bytes = row_bytes;
            da.ni = ic.ni;
            da.no = cur_no;
            const void* d_ptrs[3] = {da.w_k8, da.dst_i8, da.dst_s};
            const g::metal::Access d_modes[3] = {
                g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
            const size_t d_sizes[3] = {size_t(cur_no) * size_t(row_bytes), w_i8_bytes, ws_bytes};
            const uint32_t gx = uint32_t((uint32_t(cur_no) + 7u) / 8u);
            ck(g::metal::dispatch(s, p_dq, &da, sizeof(da), {gx, 1u, 1u}, {256u, 1u, 1u}, 0u,
                                  {d_ptrs, 3u, true, nullptr, d_modes, d_sizes}));
        }
        ck(g::stream_synchronize(s));

        const size_t x_el = size_t(kRows) * size_t(ic.ni);
        const size_t x_bytes = x_el * sizeof(float);
        const size_t xs_bytes = size_t(kRows) * sizeof(float);
        Buffer d_x(x_bytes);
        Buffer d_xi8(x_el);
        Buffer d_xs(xs_bytes);

        auto encode_seq = [&]() {
            QuantArgs qa{};
            qa.x = d_x.ptr;
            qa.x_i8 = d_xi8.ptr;
            qa.x_s = d_xs.as();
            qa.ni = ic.ni;
            qa.rows = kRows;
            const void* q_ptrs[3] = {qa.x, qa.x_i8, qa.x_s};
            const g::metal::Access q_modes[3] = {
                g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
            const size_t q_sizes[3] = {x_bytes, x_el, xs_bytes};
            ck(g::metal::dispatch(s, p_f32, &qa, sizeof(qa), {uint32_t(kRows), 1u, 1u}, {256u, 1u, 1u}, 0u,
                                  {q_ptrs, 3u, true, nullptr, q_modes, q_sizes}));

            RowI8Args a{};
            a.x_i8 = d_xi8.ptr;
            a.x_s = d_xs.as();
            a.ni = ic.ni;
            a.rows = kRows;
            a.count = cnt;
            const void* ptrs[26]{};
            g::metal::Access modes[26]{};
            size_t sizes[26]{};
            size_t nres = 0;
            uint32_t tiles = 0;
            for (int j = 0; j < cnt; ++j) {
                const int cur_no = ic.n_outs[size_t(j)];
                a.w[j] = d_wi8[size_t(j)]->ptr;
                a.y[j] = d_y[size_t(j)]->as();
                a.w_s[j] = d_ws[size_t(j)]->as();
                a.no[j] = uint32_t(cur_no);
                a.tile_off[j] = tiles;
                tiles += uint32_t((uint32_t(cur_no) + tile_n - 1u) / tile_n);
                ptrs[nres] = d_wi8[size_t(j)]->ptr;
                modes[nres] = g::metal::Access::R;
                sizes[nres++] = size_t(cur_no) * size_t(ic.ni);
                ptrs[nres] = d_y[size_t(j)]->ptr;
                modes[nres] = g::metal::Access::W;
                sizes[nres++] = size_t(kRows) * size_t(cur_no) * sizeof(float);
                ptrs[nres] = d_ws[size_t(j)]->ptr;
                modes[nres] = g::metal::Access::R;
                sizes[nres++] = size_t(cur_no) * sizeof(float);
            }
            a.tile_off[cnt] = tiles;
            ptrs[nres] = d_xi8.ptr;
            modes[nres] = g::metal::Access::R;
            sizes[nres++] = x_el;
            ptrs[nres] = d_xs.ptr;
            modes[nres] = g::metal::Access::R;
            sizes[nres++] = xs_bytes;
            ck(g::metal::dispatch(s, p_mm, &a, sizeof(a), {tiles, 1u, uint32_t((kRows + 31) / 32)},
                                  {tg_threads, 1u, 1u}, 0u, {ptrs, nres, true, nullptr, modes, sizes}));
        };

        ck(g::begin_capture(s));
        encode_seq();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        for (int rep = 0; rep < 3; ++rep) {
            auto x_mut = make_unit_rms_x(kRows, ic.ni, 7100u + uint32_t(ic.ni + rep * 17));
            d_x.put(x_mut.data(), x_bytes);

            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(d_y[size_t(j)]->ptr, 0xFF,
                                   size_t(kRows) * size_t(ic.n_outs[size_t(j)]) * sizeof(float), s));
            }
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            std::vector<std::vector<float>> got_graph(static_cast<size_t>(cnt));
            for (int j = 0; j < cnt; ++j) {
                got_graph[size_t(j)] = d_y[size_t(j)]->read(size_t(kRows) * size_t(ic.n_outs[size_t(j)]));
            }

            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(d_y[size_t(j)]->ptr, 0xFF,
                                   size_t(kRows) * size_t(ic.n_outs[size_t(j)]) * sizeof(float), s));
            }
            encode_seq();
            ck(g::stream_synchronize(s));

            for (int j = 0; j < cnt; ++j) {
                auto got_eager = d_y[size_t(j)]->read(size_t(kRows) * size_t(ic.n_outs[size_t(j)]));
                if (std::memcmp(got_graph[size_t(j)].data(), got_eager.data(),
                                got_eager.size() * sizeof(float)) != 0) {
                    std::printf("FAIL %s[%d] rep=%d: ICB replay not bitwise identical to eager\n",
                                ic.name, j, rep);
                    ++bad;
                }
                auto ref = ref_gemm_f32(w_raws[size_t(j)].data(), ic.ni, ic.n_outs[size_t(j)],
                                        x_mut.data(), kRows);
                auto st = compare_all(got_graph[size_t(j)], ref, 0.9999);
                if (!st.ok) {
                    std::printf("FAIL %s[%d] rep=%d: cos=%.6f max_abs=%.5f nan=%zu\n",
                                ic.name, j, rep, st.cos_sim, st.max_abs, st.nan_inf);
                    ++bad;
                }
            }
        }

        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    if (bad == 0) {
        std::printf("PASS 3x ICB graph replay at rows=64 (32x16 sh_gu/sh_d + 32x32 qkv, bitwise exact vs eager)\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const md::MetalHwTopo topo = md::hw_topo();
    const bool is_ultra_a10 = md::is_apple10_ultra_96g_tier(topo) && has_m4;
    std::printf("dense_a10_row_i8_parity: is_apple10=%d, gpu_gen=%d, gpu_cores=%d, ram_gib=%.1f, mm_backend=%s, flag=%d\n",
                int(topo.is_apple10), topo.gpu_gen, topo.gpu_cores,
                double(topo.host_ram_bytes) / double(1ULL << 30),
                md::mm_backend_name(), int(md::dense_a10_row_i8_flag_on()));

    int bad = 0;
    bad += test_default_off_and_gates(s, is_ultra_a10);

    if (!is_ultra_a10) {
        bad += test_hostile_guards(s, false);
        if (md::dense_a10_row_i8_pipelines_probed() || md::dense_a10_row_i8_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Ultra: probed=%d alloc_bytes=%zu (expected 0/0)\n",
                        int(md::dense_a10_row_i8_pipelines_probed()),
                        md::dense_a10_row_i8_scratch_allocated_bytes());
            ++bad;
        }
        if (!has_m4) {
            std::printf("SKIP compile-check & Apple10 Ultra GPU parity: mm_backend=%s (requires Metal4Mpp)\n",
                        md::mm_backend_name());
        } else {
            bad += test_compile_all_pipelines();
        }
    } else {
        bad += test_compile_all_pipelines();
        bad += test_hostile_guards(s, true);
        std::mt19937 rng(4848u);
        bad += test_apple10_capture_safety(s, rng);
        bad += test_apple10_single_and_multi_parity(s, rng);
        bad += test_apple10_wcache_coexistence_and_rollback(s, rng);
        bad += test_apple10_outlier_and_nan(s, rng);
        bad += test_apple10_oob_canary(s, rng);
        bad += test_apple10_icb_replay_r64(s, rng);
        md::metal_dense_i8_wcache_clear();
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("dense_a10_row_i8_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
