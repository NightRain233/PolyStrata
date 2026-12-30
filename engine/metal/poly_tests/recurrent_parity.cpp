#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/gdn_mpp_v2.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
namespace p=strata::poly;
namespace md=strata::poly::metal_detail;
namespace {
struct ScopedGdnWyM3 {
    explicit ScopedGdnWyM3(int mode) { md::set_metal_gdn_wy_m3_for_test(mode); }
    ~ScopedGdnWyM3() { md::set_metal_gdn_wy_m3_for_test(-1); }
    ScopedGdnWyM3(const ScopedGdnWyM3&) = delete;
    ScopedGdnWyM3& operator=(const ScopedGdnWyM3&) = delete;
};
struct ScopedHwTopo {
    explicit ScopedHwTopo(const md::MetalHwTopo& topo) { md::set_hw_topo_override_for_test(&topo); }
    ~ScopedHwTopo() { md::set_hw_topo_override_for_test(nullptr); }
    ScopedHwTopo(const ScopedHwTopo&) = delete;
    ScopedHwTopo& operator=(const ScopedHwTopo&) = delete;
};
struct ScopedForceM3 {
    explicit ScopedForceM3(int mode) { md::set_metal_force_m3_override_for_test(mode); }
    ~ScopedForceM3() { md::set_metal_force_m3_override_for_test(-1); }
    ScopedForceM3(const ScopedForceM3&) = delete;
    ScopedForceM3& operator=(const ScopedForceM3&) = delete;
};
uint16_t f32_to_bf16_rtne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}
float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint16_t> pack_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16_rtne(v[i]);
    return out;
}
std::vector<float> unpack_bf16(const std::vector<uint16_t>& b) {
    std::vector<float> out(b.size());
    for (size_t i = 0; i < b.size(); ++i) out[i] = bf16_to_f32(b[i]);
    return out;
}
struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    void set(const char* v) { setenv(name, v, 1); }
    void unset() { unsetenv(name); }
    ~ScopedEnv() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
};
float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            f = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}
std::vector<float> unpack_f16(const std::vector<uint16_t>& h) {
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = f16_to_f32(h[i]);
    return out;
}
int compare_f32_exact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &ref[i], 4);
        if (a != b) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int compare_u16_exact(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* label) {
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) ++bad;
    }
    std::printf("%s: %d bit mismatches out of %zu\n", label, bad, ref.size());
    return bad;
}
int check_slice_untouched(const std::vector<float>& got, const std::vector<float>& orig,
                          int rows, int stride, int col_begin, int col_end, const char* label) {
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const size_t base = size_t(r) * size_t(stride);
        for (int c = col_begin; c < col_end; ++c) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &got[base + size_t(c)], 4);
            std::memcpy(&b, &orig[base + size_t(c)], 4);
            if (a != b) ++bad;
        }
    }
    std::printf("%s: %d modified elements\n", label, bad);
    return bad;
}
void cpu_conv4_gdn_sigmoid_ref(
    const std::vector<float>& proj, int x_stride, std::vector<float>& conv_state, const std::vector<float>& conv_w,
    const std::vector<float>& alpha, const std::vector<float>& beta, int ab_stride,
    const std::vector<float>& dt, const std::vector<float>& decay, std::vector<float>& state,
    const std::vector<float>& z, int z_stride, const std::vector<float>& norm,
    std::vector<float>& out, int dim, int heads, int keys, int rows, float eps) {
    const int conv_dim = (2 * keys + heads) * dim;
    const int d_inner = heads * dim;
    const int eff_x = (x_stride > 0) ? x_stride : conv_dim;
    const int eff_z = (z_stride > 0) ? z_stride : d_inner;
    const int eff_ab = (ab_stride > 0) ? ab_stride : heads;
    out.assign(size_t(rows) * size_t(d_inner), 0.0f);
    std::vector<double> qkv(size_t(conv_dim), 0.0);
    std::vector<double> st(state.begin(), state.end());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < conv_dim; ++c) {
            float* cs = conv_state.data() + size_t(c) * 3;
            const double x = double(proj[size_t(r) * size_t(eff_x) + size_t(c)]);
            const double v = double(cs[0]) * conv_w[size_t(c) * 4 + 0] +
                             double(cs[1]) * conv_w[size_t(c) * 4 + 1] +
                             double(cs[2]) * conv_w[size_t(c) * 4 + 2] +
                             x * conv_w[size_t(c) * 4 + 3];
            qkv[size_t(c)] = v / (1.0 + std::exp(-v));
            cs[0] = cs[1];
            cs[1] = cs[2];
            cs[2] = float(x);
        }
        for (int hk = 0; hk < keys; ++hk) {
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < dim; ++i) {
                const double qv = qkv[size_t(hk * dim + i)];
                const double kv = qkv[size_t((keys + hk) * dim + i)];
                qs += qv * qv;
                ks += kv * kv;
            }
            const double qi = 1.0 / (std::sqrt(qs + double(eps)) * std::sqrt(double(dim)));
            const double ki = 1.0 / std::sqrt(ks + double(eps));
            for (int i = 0; i < dim; ++i) {
                qkv[size_t(hk * dim + i)] *= qi;
                qkv[size_t((keys + hk) * dim + i)] *= ki;
            }
        }
        for (int h = 0; h < heads; ++h) {
            const int hk = h % keys;
            const double g_in = double(alpha[size_t(r) * size_t(eff_ab) + size_t(h)]) + double(dt[size_t(h)]);
            const double sp = (g_in > 20.0) ? g_in : std::log1p(std::exp(g_in));
            const double g_dec = std::exp(sp * double(decay[size_t(h)]));
            const double b_val = 1.0 / (1.0 + std::exp(-double(beta[size_t(r) * size_t(eff_ab) + size_t(h)])));
            double o_row[256];
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) {
                double* col = st.data() + size_t(h * dim + j) * size_t(dim);
                double sk = 0.0;
                for (int i = 0; i < dim; ++i) sk += col[i] * g_dec * qkv[size_t((keys + hk) * dim + i)];
                const double d = (qkv[size_t((2 * keys + h) * dim + j)] - sk) * b_val;
                double o = 0.0;
                for (int i = 0; i < dim; ++i) {
                    col[i] = col[i] * g_dec + qkv[size_t((keys + hk) * dim + i)] * d;
                    o += col[i] * qkv[size_t(hk * dim + i)];
                }
                o_row[j] = o;
                ss += o * o;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(eps));
            for (int j = 0; j < dim; ++j) {
                const double zv = double(z[size_t(r) * size_t(eff_z) + size_t(h * dim + j)]);
                const double sig = 1.0 / (1.0 + std::exp(-zv));
                out[size_t(r) * size_t(d_inner) + size_t(h * dim + j)] = float(o_row[j] * inv * double(norm[size_t(j)]) * sig);
            }
        }
    }
    for (size_t i = 0; i < state.size(); ++i) state[i] = float(st[i]);
}
void cpu_gdn_ref(
    const std::vector<float>& qkv_in, const std::vector<float>& alpha, const std::vector<float>& beta, int ab_stride,
    const std::vector<float>& dt, const std::vector<float>& decay, std::vector<float>& state,
    const std::vector<float>& z, int z_stride, const std::vector<float>& norm,
    std::vector<float>& out, int dim, int heads, int keys, int rows, float eps, bool sigmoid_gate) {
    const int conv_dim = (2 * keys + heads) * dim;
    const int d_inner = heads * dim;
    const int eff_z = (z_stride > 0) ? z_stride : d_inner;
    const int eff_ab = (ab_stride > 0) ? ab_stride : heads;
    out.assign(size_t(rows) * size_t(d_inner), 0.0f);
    std::vector<double> qkv(size_t(conv_dim), 0.0);
    std::vector<double> st(state.begin(), state.end());
    for (int r = 0; r < rows; ++r) {
        const float* x = qkv_in.data() + size_t(r) * size_t(conv_dim);
        for (int c = 0; c < conv_dim; ++c) qkv[size_t(c)] = double(x[c]);
        for (int hk = 0; hk < keys; ++hk) {
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < dim; ++i) {
                const double qv = qkv[size_t(hk * dim + i)];
                const double kv = qkv[size_t((keys + hk) * dim + i)];
                qs += qv * qv;
                ks += kv * kv;
            }
            const double qi = 1.0 / (std::sqrt(qs + double(eps)) * std::sqrt(double(dim)));
            const double ki = 1.0 / std::sqrt(ks + double(eps));
            for (int i = 0; i < dim; ++i) {
                qkv[size_t(hk * dim + i)] *= qi;
                qkv[size_t((keys + hk) * dim + i)] *= ki;
            }
        }
        for (int h = 0; h < heads; ++h) {
            const int hk = h % keys;
            const double g_in = double(alpha[size_t(r) * size_t(eff_ab) + size_t(h)]) + double(dt[size_t(h)]);
            const double sp = (g_in > 20.0) ? g_in : std::log1p(std::exp(g_in));
            const double g_dec = std::exp(sp * double(decay[size_t(h)]));
            const double b_val = 1.0 / (1.0 + std::exp(-double(beta[size_t(r) * size_t(eff_ab) + size_t(h)])));
            double o_row[256];
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) {
                double* col = st.data() + size_t(h * dim + j) * size_t(dim);
                double sk = 0.0;
                for (int i = 0; i < dim; ++i) sk += col[i] * g_dec * qkv[size_t((keys + hk) * dim + i)];
                const double d = (qkv[size_t((2 * keys + h) * dim + j)] - sk) * b_val;
                double o = 0.0;
                for (int i = 0; i < dim; ++i) {
                    col[i] = col[i] * g_dec + qkv[size_t((keys + hk) * dim + i)] * d;
                    o += col[i] * qkv[size_t(hk * dim + i)];
                }
                o_row[j] = o;
                ss += o * o;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(eps));
            for (int j = 0; j < dim; ++j) {
                const double zv = double(z[size_t(r) * size_t(eff_z) + size_t(h * dim + j)]);
                const double gate = sigmoid_gate ? (1.0 / (1.0 + std::exp(-zv))) : (zv / (1.0 + std::exp(-zv)));
                out[size_t(r) * size_t(d_inner) + size_t(h * dim + j)] = float(o_row[j] * inv * double(norm[size_t(j)]) * gate);
            }
        }
    }
    for (size_t i = 0; i < state.size(); ++i) state[i] = float(st[i]);
}
int test_gdn_wy_m3_msl31_compile_gate() {
    int bad = 0;
    MTL::Device* dev = g::metal::device();
    if (!dev) {
        std::printf("FAIL: gdn_wy_m3 MSL 3.1 compile gate: no Metal device\n");
        return 1;
    }
    struct KernelSpec {
        const char* name;
        uint32_t min_threads;
    };
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    auto check_src = [&](const std::string& src, const char* tag, const std::vector<KernelSpec>& specs) {
        if (src.empty()) {
            std::printf("FAIL: gdn_wy_m3 MSL 3.1 (%s): empty source\n", tag);
            ++bad;
            return;
        }
        MTL::CompileOptions* co = MTL::CompileOptions::alloc()->init();
        co->setLanguageVersion(MTL::LanguageVersion3_1);
        co->setMathMode(MTL::MathModeSafe);
        NS::Error* err = nullptr;
        MTL::Library* lib = dev->newLibrary(NS::String::string(src.c_str(), NS::UTF8StringEncoding), co, &err);
        co->release();
        if (!lib) {
            std::printf("FAIL: gdn_wy_m3 MSL 3.1 (%s) compile failed: %s\n",
                        tag, err ? err->localizedDescription()->utf8String() : "unknown error");
            ++bad;
            return;
        }
        for (const KernelSpec& spec : specs) {
            MTL::Function* fn = lib->newFunction(NS::String::string(spec.name, NS::UTF8StringEncoding));
            if (!fn) {
                std::printf("FAIL: gdn_wy_m3 MSL 3.1 (%s) missing function %s\n", tag, spec.name);
                ++bad;
                continue;
            }
            MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
            fn->release();
            if (!pso) {
                std::printf("FAIL: gdn_wy_m3 MSL 3.1 (%s) PSO failed for %s: %s\n",
                            tag, spec.name, err ? err->localizedDescription()->utf8String() : "unknown error");
                ++bad;
                continue;
            }
            const uint32_t max_th = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup());
            if (max_th < spec.min_threads) {
                std::printf("FAIL: gdn_wy_m3 MSL 3.1 (%s) %s maxTotalThreadsPerThreadgroup=%u < %u\n",
                            tag, spec.name, max_th, spec.min_threads);
                ++bad;
            }
            pso->release();
        }
        lib->release();
    };
    check_src(md::gdn_wy_m3_source(), "F32", {
        {"poly_gdn_wy_m3_norm_pack", 256u},
        {"poly_gdn_wy_m3_conv4_norm_pack", 32u},
        {"poly_gdn_wy_m3_conv4_state_update", 256u},
        {"poly_gdn_wy_m3_gram", 128u},
        {"poly_gdn_wy_m3_prepare", 128u},
        {"poly_gdn_wy_m3_state_scan", 256u},
        {"poly_gdn_wy_m3_out_fused", 128u},
    });
    check_src(md::gdn_wy_m3_bf16_source(), "BF16", {
        {"poly_gdn_wy_m3_state_scan_bf16", 256u},
    });
    pool->release();
    if (bad == 0) {
        std::printf("gdn_wy_m3 MSL 3.1 compile gate: PASS (8/8 PSOs under LanguageVersion3_1 + MathModeSafe, maxThreads verified)\n");
    }
    return bad;
}
int test_gdn_wy_m3_routing_priority(g::Stream stream) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL: gdn_wy_m3 routing priority: %s\n", msg);
            ++bad;
        }
    };

    // 1. Pure routing priority matrix (covers all Apple10/Apple9, Metal 4/Metal 3, MPP env, and WY_M3 combinations).
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, -1, true, true, true) == md::GdnWyBackend::Metal4Mpp,
                  "Apple10 + Metal 4 ready + MPP=default + WY_M3=1 must select gdn_mpp");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, -1, false, true, true) == md::GdnWyBackend::Metal3Wy,
                  "Apple10 + Metal 3 (mpp_ready=false) + MPP=default + WY_M3=1 must fall back to gdn_wy_m3");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, 0, true, true, true) == md::GdnWyBackend::Metal3Wy,
                  "Apple10 + Metal 4 ready + MPP=0 + WY_M3=1 must honor explicit MPP=0 and select gdn_wy_m3");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/false, -1, true, true, true) == md::GdnWyBackend::Metal3Wy,
                  "Apple9 M4 + MPP=default + WY_M3=1 must select gdn_wy_m3");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/false, -1, false, true, true) == md::GdnWyBackend::Metal3Wy,
                  "Apple9 M4 + Metal 3 + MPP=default + WY_M3=1 must select gdn_wy_m3");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/false, 1, true, true, true) == md::GdnWyBackend::Metal4Mpp,
                  "Apple9 M4 + Metal 4 ready + explicit MPP=1 + WY_M3=1 must select gdn_mpp");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, -1, true, false, true) == md::GdnWyBackend::Metal4Mpp,
                  "Apple10 + Metal 4 ready + MPP=default + WY_M3=0 must select gdn_mpp");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, -1, false, false, true) == md::GdnWyBackend::Legacy,
                  "Apple10 + Metal 3 + MPP=default + WY_M3=0 must fall back to legacy");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/false, -1, true, false, true) == md::GdnWyBackend::Legacy,
                  "Apple9 M4 + MPP=default + WY_M3=0 must fall back to legacy");
    static_assert(md::select_gdn_wy_backend(/*is_apple10=*/true, 0, true, true, false) == md::GdnWyBackend::Legacy,
                  "WY_M3 enabled but not ready with MPP=0 must fall back to legacy");
    static_assert(!md::should_try_gdn_wy_m3(/*gdn_mpp_ran=*/true, true, true),
                  "should_try_gdn_wy_m3 must return false when gdn_mpp already ran");
    static_assert(md::should_try_gdn_wy_m3(/*gdn_mpp_ran=*/false, true, true),
                  "should_try_gdn_wy_m3 must return true when gdn_mpp did not run and WY_M3 is enabled & ready");
    static_assert(!md::should_try_gdn_wy_m3(/*gdn_mpp_ran=*/false, false, true),
                  "should_try_gdn_wy_m3 must return false when WY_M3 is disabled");
    static_assert(!md::should_try_gdn_wy_m3(/*gdn_mpp_ran=*/false, true, false),
                  "should_try_gdn_wy_m3 must return false when WY_M3 is not ready");

    // 2. Live GPU dispatch priority verification across BOTH call sites
    //    (gdn_conv4_step_sigmoid_strided_try and gdn_step_strided, FP32 + BF16 state):
    //    - gdn_mpp allocates from GdnMppStore and leaves DqStore at 0 B.
    //    - gdn_wy_m3 leases DqStore (dq_store_cap_bytes() > 0).
    //    - Legacy poly_gdn_norm mutates qkv in place (whereas both WY paths leave qkv untouched).
    const int dim = 128, heads = 4, keys = 2, rows = 64;
    const int conv_dim = (2 * keys + heads) * dim;
    const int d_inner = heads * dim;
    const int stride = conv_dim + d_inner + 2 * heads;
    const size_t qkv_n = size_t(rows) * size_t(conv_dim);
    const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

    auto pack = values(size_t(rows) * size_t(stride), 0.7f);
    auto cw = values(size_t(conv_dim) * 4, 0.3f);
    auto cs0 = values(size_t(conv_dim) * 3, 0.2f);
    auto dt = values(size_t(heads), 0.1f);
    std::vector<float> dec = {-0.05f, -0.25f, -0.55f, -1.20f};
    auto st0 = values(st_n, 0.04f);
    auto st0_bf = pack_bf16(st0);
    auto norm = values(size_t(dim), 0.1f);
    for (auto& v : norm) v += 1.0f;
    std::vector<float> qkv_only(qkv_n);
    for (int r = 0; r < rows; ++r) {
        const float* row = pack.data() + size_t(r) * size_t(stride);
        std::copy(row, row + conv_dim, qkv_only.data() + size_t(r) * size_t(conv_dim));
    }

    Buffer dpack(pack), dcw(cw), ddt(dt), ddec(dec), dnorm(norm);
    Buffer dcs(cs0), dst(st0), dst_bf(st_n * 2), dout(size_t(rows) * size_t(d_inner) * 4);
    dst_bf.put(st0_bf.data(), st_n * 2);

    // Probe whether this OS/GPU can compile Metal 4 gdn_mpp pipelines (FP32 and BF16).
    bool host_has_m4_mpp = false;
    bool host_has_m4_mpp_bf16 = false;
    {
        ScopedForceM3 allow_m4(0);
        ScopedGdnWyM3 disable_m3(0);
        ScopedEnv mpp_env("STRATA_METAL_GDN_MPP");
        mpp_env.set("1");
        host_has_m4_mpp = p::gdn_conv4_step_sigmoid_strided_try(
            dpack.as(), stride, dcs.as(), dcw.as(),
            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
            ddt.as(), ddec.as(), dst.as(), dpack.as() + conv_dim, stride, dnorm.as(),
            dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
        host_has_m4_mpp_bf16 = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
            dpack.as(), stride, dcs.as(), dcw.as(),
            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
            ddt.as(), ddec.as(), dst_bf.as(), dpack.as() + conv_dim, stride, dnorm.as(),
            dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
        ck(g::stream_synchronize(stream));
    }

    auto verify_live_case = [&](const char* label, bool is_apple10, int force_m3,
                                const char* mpp_env_val, md::GdnWyBackend want, bool check_bf16) {
        md::MetalHwTopo topo = md::hw_topo();
        topo.is_apple10 = is_apple10;
        topo.is_apple11 = false;
        topo.gpu_gen = is_apple10 ? 17 : 16;
        ScopedHwTopo topo_guard(topo);
        ScopedForceM3 fm3_guard(force_m3);
        ScopedGdnWyM3 m3_guard(1);
        ScopedEnv mpp_env("STRATA_METAL_GDN_MPP");
        if (mpp_env_val) mpp_env.set(mpp_env_val);
        else mpp_env.unset();

        const bool want_dq = (want == md::GdnWyBackend::Metal3Wy);
        auto check_conv4 = [&](bool state_bf16) {
            md::dq_store_release_uncaptured(stream);
            expect(md::dq_store_cap_bytes() == 0, "DqStore must be 0 B before routing probe");
            Buffer dcs_c(cs0), dst_c(st0), dst_cbf(st_n * 2), dout_c(size_t(rows) * size_t(d_inner) * 4);
            if (state_bf16) dst_cbf.put(st0_bf.data(), st_n * 2);
            const bool ran = state_bf16
                ? p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                      dpack.as(), stride, dcs_c.as(), dcw.as(),
                      dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                      ddt.as(), ddec.as(), dst_cbf.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                      dout_c.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream)
                : p::gdn_conv4_step_sigmoid_strided_try(
                      dpack.as(), stride, dcs_c.as(), dcw.as(),
                      dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                      ddt.as(), ddec.as(), dst_c.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                      dout_c.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));
            const size_t dq_after = md::dq_store_cap_bytes();
            md::dq_store_release_uncaptured(stream);
            if (!ran || (dq_after > 0) != want_dq) {
                std::printf("FAIL: gdn_wy_m3 routing [%s] conv4(%s): ran=%d dq_cap=%zu (want %s)\n",
                            label, state_bf16 ? "bf16" : "f32", int(ran), dq_after,
                            want_dq ? "gdn_wy_m3 (dq>0)" : "gdn_mpp (dq==0)");
                ++bad;
            }
        };
        auto check_step = [&](bool state_bf16) {
            md::dq_store_release_uncaptured(stream);
            expect(md::dq_store_cap_bytes() == 0, "DqStore must be 0 B before gdn_step routing probe");
            Buffer dqkv_c(qkv_only), dst_c(st0), dst_cbf(st_n * 2), dout_c(size_t(rows) * size_t(d_inner) * 4);
            if (state_bf16) dst_cbf.put(st0_bf.data(), st_n * 2);
            if (state_bf16) {
                p::metal_gdn_step_sigmoid_strided_bf16(
                    dqkv_c.as(), dpack.as() + conv_dim + d_inner + heads,
                    dpack.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                    dst_cbf.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    dout_c.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
            } else {
                p::gdn_step_strided(
                    dqkv_c.as(), dpack.as() + conv_dim + d_inner + heads,
                    dpack.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                    dst_c.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    dout_c.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
            }
            ck(g::stream_synchronize(stream));
            const size_t dq_after = md::dq_store_cap_bytes();
            md::dq_store_release_uncaptured(stream);
            const auto qkv_after = dqkv_c.read(qkv_n);
            const bool qkv_untouched = (std::memcmp(qkv_after.data(), qkv_only.data(), qkv_n * sizeof(float)) == 0);
            if (!qkv_untouched || (dq_after > 0) != want_dq) {
                std::printf("FAIL: gdn_wy_m3 routing [%s] step(%s): qkv_untouched=%d dq_cap=%zu (want %s)\n",
                            label, state_bf16 ? "bf16" : "f32", int(qkv_untouched), dq_after,
                            want_dq ? "gdn_wy_m3 (dq>0)" : "gdn_mpp (dq==0)");
                ++bad;
            }
        };

        check_conv4(false);
        check_step(false);
        if (check_bf16) {
            check_conv4(true);
            check_step(true);
        }
    };

    if (host_has_m4_mpp) {
        verify_live_case("Apple10 + Metal 4 ready + MPP=default + WY_M3=1",
                         /*is_apple10=*/true, /*force_m3=*/0, /*mpp_env_val=*/nullptr,
                         md::GdnWyBackend::Metal4Mpp, host_has_m4_mpp_bf16);
    }
    verify_live_case("Apple10 + Metal 3 (gdn_mpp_ready=false) + MPP=default + WY_M3=1",
                     /*is_apple10=*/true, /*force_m3=*/1, /*mpp_env_val=*/nullptr,
                     md::GdnWyBackend::Metal3Wy, /*check_bf16=*/true);
    verify_live_case("Apple10 + Metal 4 ready + MPP=0 + WY_M3=1",
                     /*is_apple10=*/true, /*force_m3=*/0, /*mpp_env_val=*/"0",
                     md::GdnWyBackend::Metal3Wy, /*check_bf16=*/true);
    verify_live_case("Apple9 M4 + MPP=default + WY_M3=1",
                     /*is_apple10=*/false, /*force_m3=*/0, /*mpp_env_val=*/nullptr,
                     md::GdnWyBackend::Metal3Wy, /*check_bf16=*/true);

    if (bad == 0) {
        std::printf("gdn_wy_m3 routing priority matrix: PASS (pure matrix + live conv4 & step dispatch; host_m4_mpp=%d, host_m4_mpp_bf16=%d)\n",
                    int(host_has_m4_mpp), int(host_has_m4_mpp_bf16));
    }
    return bad;
}
}
int main(){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    // 5 rows: a SIMD group to each state column; 40: a lane to each (poly_gdn_scan, heads of 64 and 128), q and k
    // staged in blocks the 40 rows cross
    for(int rows:{5,40})for(int dim:{32,64,128,256}){
        const int heads=4,keys=2;const size_t row_n=(2*keys+heads)*dim,state_n=heads*dim*dim,stride=state_n+17;const unsigned snaps=0x15;
        auto qkv=values(rows*row_n,.7f),alpha=values(rows*heads,.4f),beta=values(rows*heads,.2f),dt=values(heads,.1f),decay=values(heads,.1f),state=values(state_n,.03f),z=values(rows*heads*dim,.8f),norm=values(dim,.1f);
        for(auto& v:decay)v=-.4f-std::abs(v);for(auto& v:norm)v+=1;
        Buffer dq(qkv),da(alpha),db(beta),dd(dt),ddec(decay),dstate(state),dz(z),dn(norm),out(rows*heads*dim*4),snap(stride*3*4);
        std::vector<float> ref(rows*heads*dim),snapref(stride*3,0);
        int saved=0;
        for(int r=0;r<rows;++r){
            float* x=qkv.data()+r*row_n;
            for(int h=0;h<keys;++h){double qs=0,ks=0;for(int i=0;i<dim;++i){qs+=double(x[h*dim+i])*x[h*dim+i];ks+=double(x[(keys+h)*dim+i])*x[(keys+h)*dim+i];}
                for(int i=0;i<dim;++i){x[h*dim+i]/=std::sqrt(qs+1e-5)*std::sqrt(double(dim));x[(keys+h)*dim+i]/=std::sqrt(ks+1e-5);}}
            for(int h=0;h<heads;++h){double g=alpha[r*heads+h]+dt[h];alpha[r*heads+h]=std::exp(std::log1p(std::exp(g))*decay[h]);beta[r*heads+h]=1/(1+std::exp(-beta[r*heads+h]));
                for(int j=0;j<dim;++j){float* col=state.data()+(h*dim+j)*dim;double sk=0;for(int i=0;i<dim;++i)sk+=double(col[i])*alpha[r*heads+h]*x[(keys+h%keys)*dim+i];
                    double d=(x[(2*keys+h)*dim+j]-sk)*beta[r*heads+h],o=0;
                    for(int i=0;i<dim;++i){col[i]=col[i]*alpha[r*heads+h]+x[(keys+h%keys)*dim+i]*d;o+=double(col[i])*x[(h%keys)*dim+i];}ref[(r*heads+h)*dim+j]=o;}
                double ss=0;for(int j=0;j<dim;++j){double v=ref[(r*heads+h)*dim+j];ss+=v*v;}
                for(int j=0;j<dim;++j){size_t at=(r*heads+h)*dim+j;ref[at]*=norm[j]/std::sqrt(ss/dim+1e-5)*(z[at]/(1+std::exp(-z[at])));}
            }
            if(r<32 && ((snaps>>r)&1u)){std::copy(state.begin(),state.end(),snapref.begin()+saved*stride);++saved;}
        }
        ck(g::memset_async(snap.ptr,0,stride*3*4,stream));
        p::gdn_step(dq.as(),da.as(),db.as(),dd.as(),ddec.as(),dstate.as(),dz.as(),dn.as(),out.as(),dim,heads,keys,rows,1e-5f,stream,snap.as(),stride,snaps);ck(g::stream_synchronize(stream));
        bad+=compare(out.read(ref.size()),ref,"GDN output",2e-4f);bad+=compare(dstate.read(state.size()),state,"GDN state");bad+=compare(snap.read(snapref.size()),snapref,"GDN snapshots");
        bad+=compare(dq.read(qkv.size()),qkv,"GDN normalized Q/K");bad+=compare(da.read(alpha.size()),alpha,"GDN decay");
    }
    // The fourth convolution tap and sparse snapshots, used by Qwen's GDN.
    int channels=37,rows=7;auto x=values(channels*rows),w=values(channels*4,.3f),state=values(channels*3,.1f);auto ref=values(x.size(),0),snapref=values(channels*3*3,0);
    Buffer dx(x),dw(w),ds(state),out(x.size()*4),snap(snapref.size()*4);unsigned mask=0x49;int saved=0;
    for(int r=0;r<rows;++r){for(int c=0;c<channels;++c){float* st=state.data()+c*3;float v=st[0]*w[c*4]+st[1]*w[c*4+1]+st[2]*w[c*4+2]+x[r*channels+c]*w[c*4+3];ref[r*channels+c]=v/(1+std::exp(-v));st[0]=st[1];st[1]=st[2];st[2]=x[r*channels+c];}if((mask>>r)&1){std::copy(state.begin(),state.end(),snapref.begin()+saved*state.size());++saved;}}
    p::conv4_silu(dx.as(),ds.as(),dw.as(),out.as(),channels,rows,stream,snap.as(),state.size(),mask);ck(g::stream_synchronize(stream));bad+=compare(out.read(ref.size()),ref,"conv4 output");bad+=compare(snap.read(snapref.size()),snapref,"conv4 snapshots");
    bad+=compare(ds.read(state.size()),state,"conv4 state");
    // LFM2's short convolution (B * x in, C * out, two taps of state), over two calls: 7 rows, then 1 (fewer rows
    // than the state holds, so part of the old state stays)
    {
        int ch=29;auto xs=values(ch*3*8,.7f),ws=values(ch*3,.4f),st=values(ch*2,.2f);auto stref=st;std::vector<float> want(ch*8);
        for(int r=0;r<8;++r)for(int c=0;c<ch;++c){const float* x=&xs[r*ch*3];float v=x[c]*x[2*ch+c];float* s=&stref[c*2];
            want[r*ch+c]=(s[0]*ws[c*3]+s[1]*ws[c*3+1]+v*ws[c*3+2])*x[ch+c];s[0]=s[1];s[1]=v;}
        Buffer dxs(xs),dws(ws),dst(st),o(ch*8*4);
        p::shortconv(dxs.as(),dst.as(),dws.as(),o.as(),ch,7,stream,nullptr,0,0);
        p::shortconv(dxs.as()+ch*3*7,dst.as(),dws.as(),o.as()+ch*7,ch,1,stream,nullptr,0,0);ck(g::stream_synchronize(stream));
        bad+=compare(o.read(want.size()),want,"short conv output");bad+=compare(dst.read(stref.size()),stref,"short conv state");
    }
    // Strided conv4_silu on interleaved [qkv | z] matches q4_split_2d + conv4_silu bit-for-bit, leaving z untouched.
    for (int srows : {7, 128}) {
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int x_stride = conv_dim + d_inner;
        const size_t state_n = size_t(conv_dim) * 3;
        const size_t snap_stride = state_n + 13;
        const unsigned smask = (srows == 7) ? 0x49u : 0x105u;
        const int n_snaps = 3;
        auto qg = values(size_t(srows) * size_t(x_stride), 0.7f);
        auto cw = values(size_t(conv_dim) * 4, 0.3f);
        auto st0 = values(state_n, 0.1f);
        Buffer dqg_ref(qg), dqg_str(qg), dcw(cw);
        Buffer dproj(size_t(srows) * size_t(conv_dim) * 4), dz(size_t(srows) * size_t(d_inner) * 4);
        Buffer dst_ref(st0), dst_str(st0);
        Buffer dout_ref(size_t(srows) * size_t(conv_dim) * 4), dout_str(size_t(srows) * size_t(conv_dim) * 4);
        Buffer dsnap_ref(snap_stride * size_t(n_snaps) * 4), dsnap_str(snap_stride * size_t(n_snaps) * 4);
        ck(g::memset_async(dsnap_ref.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        ck(g::memset_async(dsnap_str.ptr, 0, snap_stride * size_t(n_snaps) * 4, stream));
        p::q4_split_2d(dqg_ref.as(), dproj.as(), dz.as(), conv_dim, d_inner, srows, stream);
        p::conv4_silu(dproj.as(), dst_ref.as(), dcw.as(), dout_ref.as(), conv_dim, srows, stream,
                      dsnap_ref.as(), snap_stride, smask);
        p::conv4_silu_strided(dqg_str.as(), x_stride, dst_str.as(), dcw.as(), dout_str.as(), conv_dim, srows, stream,
                              dsnap_str.as(), snap_stride, smask);
        ck(g::stream_synchronize(stream));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d out", srows);
        bad += compare_f32_exact(dout_str.read(size_t(srows) * size_t(conv_dim)),
                                 dout_ref.read(size_t(srows) * size_t(conv_dim)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d state", srows);
        bad += compare_f32_exact(dst_str.read(state_n), dst_ref.read(state_n), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d snaps", srows);
        bad += compare_f32_exact(dsnap_str.read(snap_stride * size_t(n_snaps)),
                                 dsnap_ref.read(snap_stride * size_t(n_snaps)), lbl);
        std::snprintf(lbl, sizeof(lbl), "conv4_silu_strided rows=%d z untouched", srows);
        bad += check_slice_untouched(dqg_str.read(qg.size()), qg, srows, x_stride, conv_dim, x_stride, lbl);
    }
    // Strided gdn_step_sigmoid on interleaved [qkv | z] and [beta | alpha], FP32 and direct FP16 output.
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int z_stride = conv_dim + d_inner;
        const int ab_stride = 2 * heads;
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        for (int grows : {5, 40, 128, 256}) {
            const size_t qkv_n = size_t(grows) * size_t(conv_dim);
            const size_t out_n = size_t(grows) * size_t(d_inner);
            auto qkv = values(qkv_n, 0.7f);
            auto qg = values(size_t(grows) * size_t(z_stride), 0.8f);
            auto ba = values(size_t(grows) * size_t(ab_stride), 0.35f);
            auto dt = values(heads, 0.1f);
            auto dec = values(heads, 0.1f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(state_n, 0.03f);
            auto norm = values(dim, 0.1f);
            for (auto& v : norm) v += 1.0f;

            Buffer ddt(dt), ddec(dec), dnorm(norm);
            // Reference: q4_split_2d + packed gdn_step_sigmoid + to_half
            Buffer dqkv_r(qkv), dqg_r(qg), dba_r(ba), dst_r(st0);
            Buffer dproj_r(qkv_n * 4), dz_r(out_n * 4);
            Buffer dbeta_r(size_t(grows) * size_t(heads) * 4), dalpha_r(size_t(grows) * size_t(heads) * 4);
            Buffer dout_r(out_n * 4), douth_r(out_n * 2);
            p::q4_split_2d(dqg_r.as(), dproj_r.as(), dz_r.as(), conv_dim, d_inner, grows, stream);
            p::q4_split_2d(dba_r.as(), dbeta_r.as(), dalpha_r.as(), heads, heads, grows, stream);
            p::gdn_step_sigmoid(dqkv_r.as(), dalpha_r.as(), dbeta_r.as(), ddt.as(), ddec.as(), dst_r.as(),
                                dz_r.as(), dnorm.as(), dout_r.as(), dim, heads, keys, grows, 1e-5f, stream);
            p::to_half(dout_r.as(), douth_r.ptr, d_inner, d_inner, grows, stream);

            // Strided FP32 (out_h = nullptr)
            Buffer dqkv_s1(qkv), dqg_s1(qg), dba_s1(ba), dst_s1(st0), dout_s1(out_n * 4);
            p::gdn_step_sigmoid_strided(dqkv_s1.as(), dba_s1.as() + heads, dba_s1.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s1.as(), dqg_s1.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s1.as(), nullptr, dim, heads, keys, grows, 1e-5f, stream);

            // Strided direct FP16 (out_h != nullptr)
            Buffer dqkv_s2(qkv), dqg_s2(qg), dba_s2(ba), dst_s2(st0), dout_s2(out_n * 4), douth_s2(out_n * 2);
            p::gdn_step_sigmoid_strided(dqkv_s2.as(), dba_s2.as() + heads, dba_s2.as(), ab_stride,
                                        ddt.as(), ddec.as(), dst_s2.as(), dqg_s2.as() + conv_dim, z_stride,
                                        dnorm.as(), dout_s2.as(), douth_s2.ptr, dim, heads, keys, grows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));

            const auto ref_out = dout_r.read(out_n);
            const auto ref_st = dst_r.read(state_n);
            const auto ref_h = douth_r.read<uint16_t>(out_n);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 out", grows);
            bad += compare_f32_exact(dout_s1.read(out_n), ref_out, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 state", grows);
            bad += compare_f32_exact(dst_s1.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f32 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s1.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 out", grows);
            bad += compare_u16_exact(douth_s2.read<uint16_t>(out_n), ref_h, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 state", grows);
            bad += compare_f32_exact(dst_s2.read(state_n), ref_st, lbl);
            std::snprintf(lbl, sizeof(lbl), "gdn_step_sigmoid_strided rows=%d f16 qkv half untouched", grows);
            bad += check_slice_untouched(dqg_s2.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
        }
        g::metal::set_optimize(prev_opt);
    }
    // Direct FP16 gdn_step_strided (silu gate, contiguous and strided) matches gdn_step + to_half bit-for-bit
    // on both Metal 3 (poly_gdn_out, optimize=false) and Metal 4 (gdn_mpp, optimize=true, rows >= 64).
    {
        const bool prev_opt = g::metal::optimize();
        const int dim = 128, heads = 4, keys = 2;
        const int conv_dim = (2 * keys + heads) * dim;
        const int d_inner = heads * dim;
        const int z_stride = conv_dim + d_inner;
        const int ab_stride = 2 * heads;
        const size_t state_n = size_t(heads) * size_t(dim) * size_t(dim);
        for (bool opt_mode : {false, true}) {
            g::metal::set_optimize(opt_mode);
            for (int grows : {1, 16, 32, 64, 128}) {
                const size_t qkv_n = size_t(grows) * size_t(conv_dim);
                const size_t out_n = size_t(grows) * size_t(d_inner);
                auto qkv = values(qkv_n, 0.7f);
                auto qg = values(size_t(grows) * size_t(z_stride), 0.8f);
                auto ba = values(size_t(grows) * size_t(ab_stride), 0.35f);
                auto dt = values(heads, 0.1f);
                auto dec = values(heads, 0.1f);
                for (auto& v : dec) v = -0.4f - std::abs(v);
                auto st0 = values(state_n, 0.03f);
                auto norm = values(dim, 0.1f);
                for (auto& v : norm) v += 1.0f;

                Buffer ddt(dt), ddec(dec), dnorm(norm);
                // Reference: split + packed gdn_step + to_half
                Buffer dqkv_r(qkv), dqg_r(qg), dba_r(ba), dst_r(st0);
                Buffer dproj_r(qkv_n * 4), dz_r(out_n * 4);
                Buffer dbeta_r(size_t(grows) * size_t(heads) * 4), dalpha_r(size_t(grows) * size_t(heads) * 4);
                Buffer dout_r(out_n * 4), douth_r(out_n * 2);
                p::q4_split_2d(dqg_r.as(), dproj_r.as(), dz_r.as(), conv_dim, d_inner, grows, stream);
                p::q4_split_2d(dba_r.as(), dbeta_r.as(), dalpha_r.as(), heads, heads, grows, stream);
                p::gdn_step(dqkv_r.as(), dalpha_r.as(), dbeta_r.as(), ddt.as(), ddec.as(), dst_r.as(),
                            dz_r.as(), dnorm.as(), dout_r.as(), dim, heads, keys, grows, 1e-5f, stream);
                p::to_half(dout_r.as(), douth_r.ptr, d_inner, d_inner, grows, stream);

                // Contiguous (ab_stride=0, z_stride=0) direct FP16 (out_h != nullptr) — Qwen35::gdn() path
                Buffer dqkv_c(qkv), dqg_c(qg), dba_c(ba), dst_c(st0);
                Buffer dproj_c(qkv_n * 4), dz_c(out_n * 4);
                Buffer dbeta_c(size_t(grows) * size_t(heads) * 4), dalpha_c(size_t(grows) * size_t(heads) * 4);
                Buffer dout_c(out_n * 4), douth_c(out_n * 2);
                p::q4_split_2d(dqg_c.as(), dproj_c.as(), dz_c.as(), conv_dim, d_inner, grows, stream);
                p::q4_split_2d(dba_c.as(), dbeta_c.as(), dalpha_c.as(), heads, heads, grows, stream);
                p::gdn_step_strided(dqkv_c.as(), dalpha_c.as(), dbeta_c.as(), 0,
                                    ddt.as(), ddec.as(), dst_c.as(), dz_c.as(), 0,
                                    dnorm.as(), dout_c.as(), douth_c.ptr, dim, heads, keys, grows, 1e-5f, stream);

                // Strided direct FP16 (out_h != nullptr)
                Buffer dqkv_s(qkv), dqg_s(qg), dba_s(ba), dst_s(st0), dout_s(out_n * 4), douth_s(out_n * 2);
                p::gdn_step_strided(dqkv_s.as(), dba_s.as() + heads, dba_s.as(), ab_stride,
                                    ddt.as(), ddec.as(), dst_s.as(), dqg_s.as() + conv_dim, z_stride,
                                    dnorm.as(), dout_s.as(), douth_s.ptr, dim, heads, keys, grows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));

                const auto ref_st = dst_r.read(state_n);
                const auto ref_h = douth_r.read<uint16_t>(out_n);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d contig f16 out", int(opt_mode), grows);
                bad += compare_u16_exact(douth_c.read<uint16_t>(out_n), ref_h, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d contig f16 state", int(opt_mode), grows);
                bad += compare_f32_exact(dst_c.read(state_n), ref_st, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided f16 out", int(opt_mode), grows);
                bad += compare_u16_exact(douth_s.read<uint16_t>(out_n), ref_h, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided f16 state", int(opt_mode), grows);
                bad += compare_f32_exact(dst_s.read(state_n), ref_st, lbl);
                std::snprintf(lbl, sizeof(lbl), "gdn_step_strided opt=%d rows=%d strided qkv untouched", int(opt_mode), grows);
                bad += check_slice_untouched(dqg_s.read(qg.size()), qg, grows, z_stride, 0, conv_dim, lbl);
            }
        }
        g::metal::set_optimize(prev_opt);
    }
    // Direct FP16 swiglu_clamp_half matches swiglu_clamp + to_half bit-for-bit (unclamped and clamped).
    {
        const int srows = 64, n_ff = 256;
        const int total = srows * n_ff;
        auto gv = values(size_t(total), 12.0f);
        auto uv = values(size_t(total), 12.0f);
        for (size_t i = 0; i < uv.size(); ++i) uv[i] = 12.0f * std::cos(float(i) * 0.29f - 0.11f);
        Buffer dg(gv), du(uv), df32(size_t(total) * 4), dh_ref(size_t(total) * 2), dh_got(size_t(total) * 2);
        for (float limit : {std::numeric_limits<float>::infinity(), 7.0f}) {
            p::swiglu_clamp(dg.as(), du.as(), df32.as(), total, limit, stream);
            p::to_half(df32.as(), dh_ref.ptr, n_ff, n_ff, srows, stream);
            const bool ok = p::swiglu_clamp_half(dg.as(), du.as(), dh_got.ptr, total, limit, stream);
            ck(g::stream_synchronize(stream));
            if (!ok) {
                std::printf("swiglu_clamp_half(limit=%g) returned false\n", limit);
                ++bad;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "swiglu_clamp_half limit=%g", limit);
            bad += compare_u16_exact(dh_got.read<uint16_t>(size_t(total)), dh_ref.read<uint16_t>(size_t(total)), lbl);
        }
    }
    // Fused Metal 4 MPP conv4 + SiLU + Q/K L2-norm + WY GDN prefill parity, rollback, and Qwen4 microbenchmark.
    {
        ScopedGdnWyM3 disable_m3_for_mpp(0);
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        const char* orig_env = std::getenv("STRATA_METAL_GDN_MPP");
        const bool user_forced_off = (orig_env && std::string(orig_env) == "0");
        const bool user_forced_on = (orig_env && *orig_env && std::string(orig_env) != "0");

        // 1. Explicit rollback test: STRATA_METAL_GDN_MPP=0 must return false and touch no outputs/states.
        {
            ScopedEnv env("STRATA_METAL_GDN_MPP");
            env.set("0");
            const int dim = 128, heads = 4, keys = 2, rows = 64;
            const int conv_dim = (2 * keys + heads) * dim, d_inner = heads * dim;
            const int stride = conv_dim + d_inner + 2 * heads;
            auto buf = values(size_t(rows) * size_t(stride), 0.7f);
            auto cw = values(size_t(conv_dim) * 4, 0.3f);
            auto cs0 = values(size_t(conv_dim) * 3, 0.25f);
            auto dt = values(size_t(heads), 0.1f);
            auto dec = values(size_t(heads), 0.1f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(size_t(heads) * size_t(dim) * size_t(dim), 0.05f);
            auto norm = values(size_t(dim), 0.1f);
            for (auto& v : norm) v += 1.0f;
            auto out0 = values(size_t(rows) * size_t(d_inner), 0.13f);
            Buffer dbuf(buf), dcw(cw), dcs(cs0), ddt(dt), ddec(dec), dst(st0), dnorm(norm), dout(out0);
            const bool ran = p::gdn_conv4_step_sigmoid_strided_try(
                dbuf.as(), stride, dcs.as(), dcw.as(),
                dbuf.as() + conv_dim + d_inner + heads, dbuf.as() + conv_dim + d_inner, stride,
                ddt.as(), ddec.as(), dst.as(), dbuf.as() + conv_dim, stride, dnorm.as(),
                dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
            ck(g::stream_synchronize(stream));
            if (ran) {
                std::printf("gdn_conv4_step_sigmoid_strided_try rollback (MPP=0): unexpectedly returned true\n");
                ++bad;
            }
            bad += compare_f32_exact(dcs.read(cs0.size()), cs0, "gdn_conv4 rollback conv_state untouched");
            bad += compare_f32_exact(dst.read(st0.size()), st0, "gdn_conv4 rollback state untouched");
            bad += compare_f32_exact(dout.read(out0.size()), out0, "gdn_conv4 rollback out untouched");
        }

        if (!user_forced_off) {
            ScopedEnv env("STRATA_METAL_GDN_MPP");
            env.set("1");

            // Probe whether Metal 4 GDN MPP pipelines are available on this OS/GPU.
            bool mpp_avail = false;
            {
                const int dim = 128, heads = 4, keys = 2, rows = 64;
                const int conv_dim = (2 * keys + heads) * dim, d_inner = heads * dim;
                Buffer dp(size_t(rows) * size_t(conv_dim) * 4), dcs(size_t(conv_dim) * 3 * 4),
                       dcw(size_t(conv_dim) * 4 * 4), da(size_t(rows) * size_t(heads) * 4),
                       db(size_t(rows) * size_t(heads) * 4), ddt(size_t(heads) * 4), ddec(size_t(heads) * 4),
                       dst(size_t(heads) * size_t(dim) * size_t(dim) * 4), dz(size_t(rows) * size_t(d_inner) * 4),
                       dnorm(size_t(dim) * 4), dout(size_t(rows) * size_t(d_inner) * 4);
                ck(g::memset_async(dp.ptr, 0, size_t(rows) * size_t(conv_dim) * 4, stream));
                ck(g::memset_async(dcs.ptr, 0, size_t(conv_dim) * 3 * 4, stream));
                ck(g::memset_async(dcw.ptr, 0, size_t(conv_dim) * 4 * 4, stream));
                ck(g::memset_async(da.ptr, 0, size_t(rows) * size_t(heads) * 4, stream));
                ck(g::memset_async(db.ptr, 0, size_t(rows) * size_t(heads) * 4, stream));
                ck(g::memset_async(ddt.ptr, 0, size_t(heads) * 4, stream));
                ck(g::memset_async(ddec.ptr, 0, size_t(heads) * 4, stream));
                ck(g::memset_async(dst.ptr, 0, size_t(heads) * size_t(dim) * size_t(dim) * 4, stream));
                ck(g::memset_async(dz.ptr, 0, size_t(rows) * size_t(d_inner) * 4, stream));
                ck(g::memset_async(dnorm.ptr, 0, size_t(dim) * 4, stream));
                mpp_avail = p::gdn_conv4_step_sigmoid_strided_try(
                    dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                    dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
                if (!mpp_avail && user_forced_on) {
                    std::printf("gdn_conv4_step_sigmoid_strided_try probe failed with STRATA_METAL_GDN_MPP=1\n");
                    ++bad;
                }
                // Guard fallback checks: rows<64, dim!=128, unaligned x_stride must return false.
                if (mpp_avail) {
                    const bool r63 = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, 63, 1e-5f, stream);
                    const bool d64 = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), 0, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, 64, heads, keys, rows, 1e-5f, stream);
                    const bool bad_str = p::gdn_conv4_step_sigmoid_strided_try(
                        dp.as(), conv_dim + 1, dcs.as(), dcw.as(), da.as(), db.as(), 0, ddt.as(), ddec.as(),
                        dst.as(), dz.as(), 0, dnorm.as(), dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    if (r63 || d64 || bad_str) {
                        std::printf("gdn_conv4 guard fallback failed: r63=%d d64=%d bad_str=%d\n", r63, d64, bad_str);
                        ++bad;
                    }
                }
            }

            if (mpp_avail) {
                // 2. CPU FP64 ground-truth parity across all 16x16/32x32/64x64 chunk-tail boundaries.
                // Tests both grouped (heads=4, keys=2) and ungrouped (heads=4, keys=4) paths, with
                // mixed per-head decay scales (slow long-memory -0.01 to fast -1.5) to stress L inversion.
                for (int keys : {2, 4}) {
                    const int dim = 128, heads = 4;
                    const int conv_dim = (2 * keys + heads) * dim;
                    const int d_inner = heads * dim;
                    const int stride = conv_dim + d_inner + 2 * heads;
                    for (int rows : {64, 65, 81, 97, 113, 130}) {
                        auto packed = values(size_t(rows) * size_t(stride), 0.7f);
                        auto cw = values(size_t(conv_dim) * 4, 0.3f);
                        auto cs0 = values(size_t(conv_dim) * 3, 0.25f);
                        auto dt = values(size_t(heads), 0.1f);
                        std::vector<float> dec = {-0.01f, -0.15f, -0.45f, -1.50f};
                        auto st0 = values(size_t(heads) * size_t(dim) * size_t(dim), 0.04f);
                        auto norm = values(size_t(dim), 0.1f);
                        for (auto& v : norm) v += 1.0f;

                        // Extract views for CPU FP64 reference.
                        std::vector<float> z_ref(size_t(rows) * size_t(d_inner));
                        std::vector<float> a_ref(size_t(rows) * size_t(heads));
                        std::vector<float> b_ref(size_t(rows) * size_t(heads));
                        for (int r = 0; r < rows; ++r) {
                            const float* row = packed.data() + size_t(r) * size_t(stride);
                            std::copy(row + conv_dim, row + conv_dim + d_inner, z_ref.data() + size_t(r) * size_t(d_inner));
                            std::copy(row + conv_dim + d_inner, row + conv_dim + d_inner + heads, b_ref.data() + size_t(r) * size_t(heads));
                            std::copy(row + conv_dim + d_inner + heads, row + conv_dim + d_inner + 2 * heads, a_ref.data() + size_t(r) * size_t(heads));
                        }
                        auto cs_ref = cs0;
                        auto st_ref = st0;
                        std::vector<float> out_ref;
                        cpu_conv4_gdn_sigmoid_ref(packed, stride, cs_ref, cw, a_ref, b_ref, heads,
                                                  dt, dec, st_ref, z_ref, d_inner, norm, out_ref,
                                                  dim, heads, keys, rows, 1e-5f);

                        Buffer dpack(packed), dcw(cw), ddt(dt), ddec(dec), dnorm(norm);
                        Buffer dcs_f32(cs0), dst_f32(st0), dout_f32(size_t(rows) * size_t(d_inner) * 4);
                        Buffer dcs_f16(cs0), dst_f16(st0), dout_f16(size_t(rows) * size_t(d_inner) * 2);
                        const bool ok1 = p::gdn_conv4_step_sigmoid_strided_try(
                            dpack.as(), stride, dcs_f32.as(), dcw.as(),
                            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                            ddt.as(), ddec.as(), dst_f32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                            dout_f32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                        const bool ok2 = p::gdn_conv4_step_sigmoid_strided_try(
                            dpack.as(), stride, dcs_f16.as(), dcw.as(),
                            dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                            ddt.as(), ddec.as(), dst_f16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                            nullptr, dout_f16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        if (!ok1 || !ok2) {
                            std::printf("gdn_conv4 FP64 test h=%d k=%d r=%d returned false\n", heads, keys, rows);
                            ++bad;
                        }
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(dcs_f32.read(cs_ref.size()), cs_ref, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(dout_f32.read(out_ref.size()), out_ref, lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(dst_f32.read(st_ref.size()), st_ref, lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                        bad += compare(unpack_f16(dout_f16.read<uint16_t>(out_ref.size())), out_ref, lbl, 5e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                        bad += compare(dst_f16.read(st_ref.size()), st_ref, lbl, 3e-3f);
                    }
                }

                // 3. Full-scale GPU parity: fused gdn_conv4_step_sigmoid_strided_try vs unfused
                //    conv4_silu_strided + gdn_step_sigmoid_strided (both MPP=1 and legacy FP32 MPP=0).
                //    Covers rows = {64, 65, 128, 130, 512, 1024}, (heads=32, keys=16) and (heads=16, keys=16),
                //    strided and unstrided layouts, FP32 and direct FP16 outputs, non-zero initial states.
                struct ShapeCfg { int heads, keys; };
                for (ShapeCfg cfg : {ShapeCfg{32, 16}, ShapeCfg{16, 16}}) {
                    const int dim = 128, heads = cfg.heads, keys = cfg.keys;
                    const int conv_dim = (2 * keys + heads) * dim;
                    const int d_inner = heads * dim;
                    const size_t cs_n = size_t(conv_dim) * 3;
                    const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

                    auto cw = values(size_t(conv_dim) * 4, 0.3f);
                    auto cs0 = values(cs_n, 0.2f);
                    auto dt = values(size_t(heads), 0.1f);
                    auto dec = values(size_t(heads), 0.12f);
                    for (auto& v : dec) v = -0.4f - std::abs(v);
                    auto st0 = values(st_n, 0.03f);
                    auto norm = values(size_t(dim), 0.1f);
                    for (auto& v : norm) v += 1.0f;
                    Buffer dcw(cw), ddt(dt), ddec(dec), dnorm(norm);

                    for (int rows : {64, 65, 128, 130, 512, 1024}) {
                        const bool unstrided = (rows == 130 && heads == 16);
                        const int x_stride = unstrided ? 0 : (conv_dim + d_inner + 2 * heads);
                        const int z_stride = unstrided ? 0 : x_stride;
                        const int ab_stride = unstrided ? 0 : x_stride;
                        const size_t out_n = size_t(rows) * size_t(d_inner);
                        const size_t qkv_n = size_t(rows) * size_t(conv_dim);

                        const size_t pack_n = unstrided ? qkv_n : (size_t(rows) * size_t(x_stride));
                        auto pack = values(pack_n, 0.7f);
                        auto z_sep = unstrided ? values(out_n, 0.8f) : std::vector<float>();
                        auto a_sep = unstrided ? values(size_t(rows) * size_t(heads), 0.35f) : std::vector<float>();
                        auto b_sep = unstrided ? values(size_t(rows) * size_t(heads), 0.25f) : std::vector<float>();

                        Buffer dpack(pack);
                        Buffer dz_sep(unstrided ? z_sep : std::vector<float>(1, 0.0f));
                        Buffer da_sep(unstrided ? a_sep : std::vector<float>(1, 0.0f));
                        Buffer db_sep(unstrided ? b_sep : std::vector<float>(1, 0.0f));

                        const float* proj_p = dpack.as();
                        const float* z_p = unstrided ? dz_sep.as() : (dpack.as() + conv_dim);
                        float* beta_p = unstrided ? db_sep.as() : (dpack.as() + conv_dim + d_inner);
                        float* alpha_p = unstrided ? da_sep.as() : (dpack.as() + conv_dim + d_inner + heads);

                        // (a) Fused MPP=1 (FP32 and direct FP16 outputs).
                        env.set("1");
                        Buffer dcs_f32(cs0), dst_f32(st0), dout_f32(out_n * 4);
                        Buffer dcs_f16(cs0), dst_f16(st0), douth_f16(out_n * 2);
                        const bool ok_f32 = p::gdn_conv4_step_sigmoid_strided_try(
                            proj_p, x_stride, dcs_f32.as(), dcw.as(), alpha_p, beta_p, ab_stride,
                            ddt.as(), ddec.as(), dst_f32.as(), z_p, z_stride, dnorm.as(),
                            dout_f32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                        const bool ok_f16 = p::gdn_conv4_step_sigmoid_strided_try(
                            proj_p, x_stride, dcs_f16.as(), dcw.as(), alpha_p, beta_p, ab_stride,
                            ddt.as(), ddec.as(), dst_f16.as(), z_p, z_stride, dnorm.as(),
                            nullptr, douth_f16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        if (!ok_f32 || !ok_f16) {
                            std::printf("gdn_conv4_step_sigmoid_strided_try h=%d k=%d r=%d returned false\n", heads, keys, rows);
                            ++bad;
                        }
                        const auto got_cs = dcs_f32.read(cs_n);
                        const auto got_cs16 = dcs_f16.read(cs_n);
                        const auto got_out32 = dout_f32.read(out_n);
                        const auto got_st32 = dst_f32.read(st_n);
                        const auto got_out16 = unpack_f16(douth_f16.read<uint16_t>(out_n));
                        const auto got_st16 = dst_f16.read(st_n);

                        // Verify input buffers were never modified by fused MPP path.
                        char lbl[144];
                        if (!unstrided) {
                            std::snprintf(lbl, sizeof(lbl), "gdn_conv4 h=%d k=%d r=%d input untouched", heads, keys, rows);
                            bad += compare_f32_exact(dpack.read(pack_n), pack, lbl);
                        }

                        // (b) Unfused MPP=1 reference: conv4_silu_strided + gdn_step_sigmoid_strided.
                        Buffer dqkv_tmp(qkv_n * 4), dcs_umpp(cs0), dst_umpp(st0), dout_umpp(out_n * 4);
                        Buffer douth_umpp(out_n * 2), dcs_umpp16(cs0), dst_umpp16(st0);
                        p::conv4_silu_strided(proj_p, x_stride, dcs_umpp.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_p, beta_p, ab_stride, ddt.as(), ddec.as(),
                                                    dst_umpp.as(), z_p, z_stride, dnorm.as(), dout_umpp.as(), nullptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        p::conv4_silu_strided(proj_p, x_stride, dcs_umpp16.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_p, beta_p, ab_stride, ddt.as(), ddec.as(),
                                                    dst_umpp16.as(), z_p, z_stride, dnorm.as(), dout_umpp.as(), douth_umpp.ptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));

                        const auto ref_cs_umpp = dcs_umpp.read(cs_n);
                        const auto ref_out32_umpp = dout_umpp.read(out_n);
                        const auto ref_st32_umpp = dst_umpp.read(st_n);
                        const auto ref_out16_umpp = unpack_f16(douth_umpp.read<uint16_t>(out_n));

                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs, ref_cs_umpp, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4(f16) vs unfused(MPP=1) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs16, ref_cs_umpp, lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(got_out32, ref_out32_umpp, lbl, 1e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(got_st32, ref_st32_umpp, lbl, 1e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs unfused(MPP=1) h=%d k=%d r=%d f16 out", heads, keys, rows);
                        bad += compare(got_out16, ref_out16_umpp, lbl, 2e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4(f16) vs unfused(MPP=1) h=%d k=%d r=%d state", heads, keys, rows);
                        bad += compare_f32_exact(got_st16, got_st32, lbl);

                        // (c) Unfused Legacy FP32 reference (STRATA_METAL_GDN_MPP=0): verifies both 4A and 4B!
                        // Note: legacy poly_gdn_gates overwrites alpha/beta in place, so use a fresh copy.
                        env.set("0");
                        Buffer dpack_leg(pack);
                        Buffer dz_leg(unstrided ? z_sep : std::vector<float>(1, 0.0f));
                        Buffer da_leg(unstrided ? a_sep : std::vector<float>(1, 0.0f));
                        Buffer db_leg(unstrided ? b_sep : std::vector<float>(1, 0.0f));
                        Buffer dcs_leg(cs0), dst_leg(st0), dout_leg(out_n * 4);
                        const float* proj_l = dpack_leg.as();
                        const float* z_l = unstrided ? dz_leg.as() : (dpack_leg.as() + conv_dim);
                        float* beta_l = unstrided ? db_leg.as() : (dpack_leg.as() + conv_dim + d_inner);
                        float* alpha_l = unstrided ? da_leg.as() : (dpack_leg.as() + conv_dim + d_inner + heads);
                        p::conv4_silu_strided(proj_l, x_stride, dcs_leg.as(), dcw.as(), dqkv_tmp.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv_tmp.as(), alpha_l, beta_l, ab_stride, ddt.as(), ddec.as(),
                                                    dst_leg.as(), z_l, z_stride, dnorm.as(), dout_leg.as(), nullptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                        ck(g::stream_synchronize(stream));
                        env.set("1");

                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d conv_state", heads, keys, rows);
                        bad += compare_f32_exact(got_cs, dcs_leg.read(cs_n), lbl);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d f32 out", heads, keys, rows);
                        bad += compare(got_out32, dout_leg.read(out_n), lbl, 3e-3f);
                        std::snprintf(lbl, sizeof(lbl), "gdn_conv4 vs legacy(MPP=0) h=%d k=%d r=%d f32 state", heads, keys, rows);
                        bad += compare(got_st32, dst_leg.read(st_n), lbl, 3e-3f);
                    }
                }

                // 4. Qwen4 shape microbenchmark:
                //    rows=1024, heads=32, keys=16, dim=128, x_stride=12352, z_stride=12352, ab_stride=12352.
                {
                    const int dim = 128, heads = 32, keys = 16, rows = 1024;
                    const int conv_dim = (2 * keys + heads) * dim;  // 8192
                    const int d_inner = heads * dim;                 // 4096
                    const int stride = conv_dim + d_inner + 2 * heads;  // 12352
                    const size_t out_n = size_t(rows) * size_t(d_inner);
                    const size_t qkv_n = size_t(rows) * size_t(conv_dim);
                    const size_t cs_n = size_t(conv_dim) * 3;
                    const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

                    auto pack = values(size_t(rows) * size_t(stride), 0.7f);
                    auto cw = values(size_t(conv_dim) * 4, 0.3f);
                    auto cs0 = values(cs_n, 0.2f);
                    auto dt = values(size_t(heads), 0.1f);
                    auto dec = values(size_t(heads), 0.12f);
                    for (auto& v : dec) v = -0.4f - std::abs(v);
                    auto st0 = values(st_n, 0.03f);
                    auto norm = values(size_t(dim), 0.1f);
                    for (auto& v : norm) v += 1.0f;

                    Buffer dpack(pack), dcw(cw), dcs(cs0), ddt(dt), ddec(dec), dst(st0), dnorm(norm);
                    Buffer dqkv(qkv_n * 4), dout(out_n * 4), douth(out_n * 2);
                    const float* proj_p = dpack.as();
                    const float* z_p = dpack.as() + conv_dim;
                    float* beta_p = dpack.as() + conv_dim + d_inner;
                    float* alpha_p = dpack.as() + conv_dim + d_inner + heads;

                    const int warmup = 5, iters = 20;
                    auto time_fn = [&](auto&& fn) -> double {
                        for (int i = 0; i < warmup; ++i) fn();
                        ck(g::stream_synchronize(stream));
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < iters; ++i) fn();
                        ck(g::stream_synchronize(stream));
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
                    };

                    env.set("1");
                    const double ms_unfused_mpp = time_fn([&] {
                        p::conv4_silu_strided(proj_p, stride, dcs.as(), dcw.as(), dqkv.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv.as(), alpha_p, beta_p, stride, ddt.as(), ddec.as(),
                                                    dst.as(), z_p, stride, dnorm.as(), dout.as(), douth.ptr,
                                                    dim, heads, keys, rows, 1e-5f, stream);
                    });
                    const double ms_fused_mpp = time_fn([&] {
                        p::gdn_conv4_step_sigmoid_strided_try(proj_p, stride, dcs.as(), dcw.as(),
                                                              alpha_p, beta_p, stride, ddt.as(), ddec.as(),
                                                              dst.as(), z_p, stride, dnorm.as(),
                                                              dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    });

                    // Time unfused legacy (MPP=0) on a separate copy since poly_gdn_gates mutates alpha/beta.
                    env.set("0");
                    Buffer dpack_leg(pack);
                    const double ms_unfused_leg = time_fn([&] {
                        p::conv4_silu_strided(dpack_leg.as(), stride, dcs.as(), dcw.as(), dqkv.as(), conv_dim, rows, stream);
                        p::gdn_step_sigmoid_strided(dqkv.as(), dpack_leg.as() + conv_dim + d_inner + heads,
                                                    dpack_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                                                    dst.as(), dpack_leg.as() + conv_dim, stride, dnorm.as(),
                                                    dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    });
                    env.set("1");

                    std::printf("\n--- Qwen4 GDN Prefill Microbench (rows=%d, heads=%d, keys=%d, dim=%d, stride=%d) ---\n",
                                rows, heads, keys, dim, stride);
                    std::printf("  unfused legacy (MPP=0): %.3f ms/call\n", ms_unfused_leg);
                    std::printf("  unfused MPP    (MPP=1): %.3f ms/call (%.2fx vs legacy)\n",
                                ms_unfused_mpp, ms_unfused_leg / ms_unfused_mpp);
                    std::printf("  fused MPP      (MPP=1): %.3f ms/call (%.2fx vs unfused MPP, %.2fx vs legacy)\n",
                                ms_fused_mpp, ms_unfused_mpp / ms_fused_mpp, ms_unfused_leg / ms_fused_mpp);
                }
            } else {
                std::printf("gdn_conv4_step_sigmoid_strided_try: Metal 4 GDN MPP unavailable on this OS/GPU, skipping MPP tests\n");
            }
        }
        g::metal::set_optimize(prev_opt);
    }
    // Pure Metal 3 (MSL 3.1) simdgroup_half8x8 chunkwise WY GDN prefill: compile gate, default-OFF & zero-VRAM,
    // FP64 parity (conv4 fused + post-conv SiLU + BF16 state), multi-slice boundary (rows=1025), and microbench.
    {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);

        // 1. Strict MSL 3.1 + MathModeSafe compile gate for all 8 kernel PSOs (F32 + BF16).
        bad += test_gdn_wy_m3_msl31_compile_gate();

        // 1b. Routing priority matrix (gdn_mpp Metal 4 first -> gdn_wy_m3 Metal 3 fallback -> legacy).
        bad += test_gdn_wy_m3_routing_priority(stream);

        // 2. Default-OFF, tier-default/M3-broad-opt precedence, zero-persistent-VRAM
        //    (via production dq_cache_free on simulated 32 GiB tier), and stream-capture non-pinning checks.
        {
            const int m3_env_tri = md::parse_optional_bool_str(std::getenv("STRATA_METAL_GDN_WY_M3"));
            const md::MmBackend cur_be = md::mm_backend();
            const bool tier_wy_m3 =
                md::metal_tier_defaults_now().gdn_wy_m3 &&
                (md::metal_m3_broad_opt_enabled() ||
                 md::metal_gdn_wy_m3_backend_eligible(
                     md::hw_topo(),
                     cur_be == md::MmBackend::Metal3Simdgroup,
                     cur_be == md::MmBackend::Metal4Mpp));
            const bool expect_wy_m3 = md::resolve_metal_bool_override(m3_env_tri, tier_wy_m3);
            if (md::metal_gdn_wy_m3_enabled() != expect_wy_m3) {
                std::printf("FAIL: metal_gdn_wy_m3_enabled() initial state mismatch (expected %d, got %d)\n",
                            int(expect_wy_m3), int(md::metal_gdn_wy_m3_enabled()));
                ++bad;
            }
            {
                ScopedGdnWyM3 off_guard(0);
                if (md::metal_gdn_wy_m3_enabled()) {
                    std::printf("FAIL: set_metal_gdn_wy_m3_for_test(0) did not disable gdn_wy_m3\n");
                    ++bad;
                }
            }
            if (m3_env_tri < 0) {
                auto make_topo = [](int cores, uint64_t ram_gib, int gen) {
                    md::MetalHwTopo t{};
                    t.gpu_cores = cores;
                    t.host_ram_bytes = ram_gib << 30;
                    t.gpu_gen = gen;
                    t.is_apple10 = false;
                    t.is_apple11 = false;
                    return t;
                };
                const md::MetalHwTopo m1_max_64g = make_topo(32, 64, 13);
                const md::MetalHwTopo m3_16g = make_topo(10, 16, 15);
                const md::MetalHwTopo m3_24g = make_topo(10, 24, 15);
                for (const md::MetalHwTopo& synth : {m1_max_64g, m3_16g}) {
                    ScopedHwTopo topo_guard(synth);
                    md::set_metal_autotune_override_for_test(1);
                    md::set_metal_m3_broad_opt_override_for_test(0);
                    if (md::metal_gdn_wy_m3_enabled()) {
                        std::printf("FAIL: metal_gdn_wy_m3_enabled() unexpectedly on with m3_broad_opt=0 (gen=%d)\n",
                                    synth.gpu_gen);
                        ++bad;
                    }
                    md::set_metal_m3_broad_opt_override_for_test(1);
                    if (!md::metal_gdn_wy_m3_enabled()) {
                        std::printf("FAIL: set_metal_m3_broad_opt_override_for_test(1) did not enable gdn_wy_m3 (gen=%d)\n",
                                    synth.gpu_gen);
                        ++bad;
                    }
                    {
                        ScopedGdnWyM3 off_guard(0);
                        if (md::metal_gdn_wy_m3_enabled()) {
                            std::printf("FAIL: set_metal_gdn_wy_m3_for_test(0) did not roll back under m3_broad_opt=1 (gen=%d)\n",
                                        synth.gpu_gen);
                            ++bad;
                        }
                    }
                    md::set_metal_autotune_override_for_test(0);
                    if (md::metal_gdn_wy_m3_enabled()) {
                        std::printf("FAIL: autotune=0 did not roll back gdn_wy_m3 under m3_broad_opt=1 (gen=%d)\n",
                                    synth.gpu_gen);
                        ++bad;
                    }
                }
                {
                    ScopedHwTopo topo_guard(m3_24g);
                    md::set_metal_autotune_override_for_test(1);
                    md::set_metal_m3_broad_opt_override_for_test(0);
                    const bool expect_m3_24g_on = md::metal_gdn_wy_m3_backend_eligible(
                        m3_24g,
                        cur_be == md::MmBackend::Metal3Simdgroup,
                        cur_be == md::MmBackend::Metal4Mpp);
                    if (md::metal_gdn_wy_m3_enabled() != expect_m3_24g_on) {
                        std::printf("FAIL: metal_gdn_wy_m3_enabled() mismatch on graduated apple9-m3-24g\n");
                        ++bad;
                    }
                    {
                        ScopedGdnWyM3 off_guard(0);
                        if (md::metal_gdn_wy_m3_enabled()) {
                            std::printf("FAIL: set_metal_gdn_wy_m3_for_test(0) did not roll back apple9-m3-24g\n");
                            ++bad;
                        }
                    }
                    md::set_metal_autotune_override_for_test(0);
                    if (md::metal_gdn_wy_m3_enabled()) {
                        std::printf("FAIL: autotune=0 did not roll back gdn_wy_m3 on apple9-m3-24g\n");
                        ++bad;
                    }
                }
                md::set_metal_m3_broad_opt_override_for_test(-1);
                md::set_metal_autotune_override_for_test(-1);
            }
            md::dq_store_release_uncaptured(stream);
            const size_t mpp_store_before = md::gdn_mpp_store_allocated_bytes();
            {
                ScopedEnv mpp_off("STRATA_METAL_GDN_MPP");
                mpp_off.set("0");
                ScopedGdnWyM3 on_guard(1);
                md::MetalHwTopo topo32 = md::hw_topo();
                topo32.is_apple10 = false;
                topo32.host_ram_bytes = uint64_t(32) << 30;
                ScopedHwTopo topo_guard(topo32);
                const bool rel_forced_off = (md::parse_optional_bool_str(std::getenv("STRATA_METAL_DQ_STORE_RELEASE")) == 0);
                if (!rel_forced_off && !md::dq_store_release_on_end_read_enabled()) {
                    std::printf("FAIL: dq_store_release_on_end_read_enabled() must be true when gdn_wy_m3 is enabled (even on 32 GiB tier)\n");
                    ++bad;
                }

                const int dim = 128, heads = 4, keys = 2, rows = 64;
                const int conv_dim = (2 * keys + heads) * dim, d_inner = heads * dim;
                const int stride = conv_dim + d_inner + 2 * heads;
                auto pack = values(size_t(rows) * size_t(stride), 0.7f);
                auto cw = values(size_t(conv_dim) * 4, 0.3f);
                auto cs = values(size_t(conv_dim) * 3, 0.2f);
                auto dt = values(size_t(heads), 0.1f);
                std::vector<float> dec = {-0.05f, -0.25f, -0.55f, -1.20f};
                auto st = values(size_t(heads) * size_t(dim) * size_t(dim), 0.04f);
                auto norm = values(size_t(dim), 0.1f);
                for (auto& v : norm) v += 1.0f;
                Buffer dpack(pack), dcw(cw), dcs(cs), ddt(dt), ddec(dec), dst(st), dnorm(norm);
                Buffer dout(size_t(rows) * size_t(d_inner) * 4);
                const bool ran = p::gdn_conv4_step_sigmoid_strided_try(
                    dpack.as(), stride, dcs.as(), dcw.as(),
                    dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
                if (!ran) {
                    std::printf("FAIL: gdn_wy_m3 fused conv4 returned false when enabled\n");
                    ++bad;
                }
                const size_t mpp_store_after = md::gdn_mpp_store_allocated_bytes();
                const size_t dq_cap_during = md::dq_store_cap_bytes();
                p::dq_cache_free(stream);
                const size_t dq_cap_after = md::dq_store_cap_bytes();
                if (mpp_store_after != mpp_store_before) {
                    std::printf("FAIL: gdn_wy_m3 increased GdnMppStore bytes (%zu -> %zu)\n",
                                mpp_store_before, mpp_store_after);
                    ++bad;
                }
                if (dq_cap_during == 0 || (!rel_forced_off && dq_cap_after != 0)) {
                    std::printf("FAIL: gdn_wy_m3 DqStore lease/dq_cache_free check failed (during=%zu, after=%zu)\n",
                                dq_cap_during, dq_cap_after);
                    ++bad;
                }
                if (ran && mpp_store_after == mpp_store_before && dq_cap_during > 0 && (rel_forced_off || dq_cap_after == 0)) {
                    std::printf("gdn_wy_m3 default-OFF & zero-persistent-VRAM check: PASS (GdnMppStore +%zu B, DqStore %zu -> %zu B via dq_cache_free on 32 GiB tier)\n",
                                mpp_store_after - mpp_store_before, dq_cap_during, dq_cap_after);
                }

                // Stream-capture non-pinning check: during graph capture, gdn_wy_m3 must decline (return false
                // on conv4_try, fall back to legacy on gdn_step_strided) and never touch/pin DqStore.
                md::dq_store_release_uncaptured(stream);
                Buffer dqkv_cap(size_t(rows) * size_t(conv_dim) * 4);
                Buffer dpack_cap(pack), dcs_cap(cs), dst_cap(st), dout_cap(size_t(rows) * size_t(d_inner) * 4);
                ck(g::memset_async(dqkv_cap.ptr, 0, size_t(rows) * size_t(conv_dim) * 4, stream));
                ck(g::stream_synchronize(stream));
                ck(g::begin_capture(stream));
                if (!g::stream_capturing(stream)) {
                    std::printf("FAIL: gdn_wy_m3 capture test: stream_capturing(stream) is false after begin_capture\n");
                    ++bad;
                }
                const bool cap_conv4 = p::gdn_conv4_step_sigmoid_strided_try(
                    dpack_cap.as(), stride, dcs_cap.as(), dcw.as(),
                    dpack_cap.as() + conv_dim + d_inner + heads, dpack_cap.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst_cap.as(), dpack_cap.as() + conv_dim, stride, dnorm.as(),
                    dout_cap.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                p::gdn_step_strided(
                    dqkv_cap.as(), dpack_cap.as() + conv_dim + d_inner + heads,
                    dpack_cap.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst_cap.as(), dpack_cap.as() + conv_dim, stride, dnorm.as(),
                    dout_cap.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                g::Graph cap_graph = nullptr;
                ck(g::end_capture(stream, &cap_graph));
                if (cap_graph) ck(g::graph_destroy(cap_graph));
                const size_t dq_cap_after_capture = md::dq_store_cap_bytes();
                if (cap_conv4) {
                    std::printf("FAIL: gdn_wy_m3 conv4_try unexpectedly returned true during stream capture\n");
                    ++bad;
                }
                if (dq_cap_after_capture != 0) {
                    std::printf("FAIL: gdn_wy_m3 touched DqStore during stream capture (cap=%zu B)\n",
                                dq_cap_after_capture);
                    ++bad;
                }
                // Confirm DqStore remains unpinned: uncaptured gdn_wy_m3 acquires it and dq_cache_free frees back to 0 B.
                const bool post_cap_ran = p::gdn_conv4_step_sigmoid_strided_try(
                    dpack.as(), stride, dcs.as(), dcw.as(),
                    dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    dout.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
                const size_t dq_cap_post = md::dq_store_cap_bytes();
                p::dq_cache_free(stream);
                if (rel_forced_off) md::dq_store_release_uncaptured(stream);
                const size_t dq_cap_post_free = md::dq_store_cap_bytes();
                if (!post_cap_ran || dq_cap_post == 0 || dq_cap_post_free != 0) {
                    std::printf("FAIL: gdn_wy_m3 post-capture DqStore unpinned release failed (ran=%d during=%zu after=%zu)\n",
                                int(post_cap_ran), dq_cap_post, dq_cap_post_free);
                    ++bad;
                } else if (!cap_conv4 && dq_cap_after_capture == 0) {
                    std::printf("gdn_wy_m3 stream-capture non-pinning check: PASS (conv4_try=false, capture DqStore=0 B, post-capture %zu -> 0 B)\n",
                                dq_cap_post);
                }
            }
        }

        // 3. CPU FP64 ground-truth parity across keys={2,4}, heads=4, rows={64,65,81,97,113,130}:
        //    - fused gdn_conv4_step_sigmoid_strided_try (FP32 & FP16 out, FP32 state)
        //    - post-conv gdn_step_strided (SiLU gate, FP32 & FP16 out, FP32 state)
        //    - BF16 state: metal_gdn_conv4_step_sigmoid_strided_bf16_try & metal_gdn_step_sigmoid_strided_bf16
        {
            ScopedEnv mpp_off("STRATA_METAL_GDN_MPP");
            mpp_off.set("0");
            ScopedGdnWyM3 on_guard(1);

            for (int keys : {2, 4}) {
                const int dim = 128, heads = 4;
                const int conv_dim = (2 * keys + heads) * dim;
                const int d_inner = heads * dim;
                const int stride = conv_dim + d_inner + 2 * heads;
                const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

                for (int rows : {64, 65, 81, 97, 113, 130}) {
                    const size_t out_n = size_t(rows) * size_t(d_inner);
                    const size_t qkv_n = size_t(rows) * size_t(conv_dim);
                    auto packed = values(size_t(rows) * size_t(stride), 0.7f);
                    auto cw = values(size_t(conv_dim) * 4, 0.3f);
                    auto cs0 = values(size_t(conv_dim) * 3, 0.25f);
                    auto dt = values(size_t(heads), 0.1f);
                    std::vector<float> dec = {-0.01f, -0.15f, -0.45f, -1.50f};
                    auto st0 = values(st_n, 0.04f);
                    auto st0_bf = pack_bf16(st0);
                    auto st0_bf_f32 = unpack_bf16(st0_bf);
                    auto norm = values(size_t(dim), 0.1f);
                    for (auto& v : norm) v += 1.0f;

                    std::vector<float> qkv_only(qkv_n);
                    std::vector<float> z_ref(out_n);
                    std::vector<float> a_ref(size_t(rows) * size_t(heads));
                    std::vector<float> b_ref(size_t(rows) * size_t(heads));
                    for (int r = 0; r < rows; ++r) {
                        const float* row = packed.data() + size_t(r) * size_t(stride);
                        std::copy(row, row + conv_dim, qkv_only.data() + size_t(r) * size_t(conv_dim));
                        std::copy(row + conv_dim, row + conv_dim + d_inner, z_ref.data() + size_t(r) * size_t(d_inner));
                        std::copy(row + conv_dim + d_inner, row + conv_dim + d_inner + heads, b_ref.data() + size_t(r) * size_t(heads));
                        std::copy(row + conv_dim + d_inner + heads, row + conv_dim + d_inner + 2 * heads, a_ref.data() + size_t(r) * size_t(heads));
                    }

                    // (3a) Fused conv4 + sigmoid gate (FP32 state: FP32 & FP16 out; BF16 state: FP32 & FP16 out).
                    auto cs_ref = cs0;
                    auto st_ref = st0;
                    std::vector<float> out_ref;
                    cpu_conv4_gdn_sigmoid_ref(packed, stride, cs_ref, cw, a_ref, b_ref, heads,
                                              dt, dec, st_ref, z_ref, d_inner, norm, out_ref,
                                              dim, heads, keys, rows, 1e-5f);
                    auto cs_bf_ref = cs0;
                    auto st_bf_ref = st0_bf_f32;
                    std::vector<float> out_bf_ref;
                    cpu_conv4_gdn_sigmoid_ref(packed, stride, cs_bf_ref, cw, a_ref, b_ref, heads,
                                              dt, dec, st_bf_ref, z_ref, d_inner, norm, out_bf_ref,
                                              dim, heads, keys, rows, 1e-5f);

                    Buffer dpack(packed), dcw(cw), ddt(dt), ddec(dec), dnorm(norm);
                    Buffer dcs_f32(cs0), dst_f32(st0), dout_f32(out_n * 4);
                    Buffer dcs_f16(cs0), dst_f16(st0), dout_f16(out_n * 2);
                    Buffer dcs_bf32(cs0), dst_bf32(st_n * 2), dout_bf32(out_n * 4);
                    Buffer dcs_bf16(cs0), dst_bf16(st_n * 2), dout_bf16(out_n * 2);
                    dst_bf32.put(st0_bf.data(), st_n * 2);
                    dst_bf16.put(st0_bf.data(), st_n * 2);

                    const bool ok1 = p::gdn_conv4_step_sigmoid_strided_try(
                        dpack.as(), stride, dcs_f32.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_f32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_f32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    const bool ok2 = p::gdn_conv4_step_sigmoid_strided_try(
                        dpack.as(), stride, dcs_f16.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_f16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        nullptr, dout_f16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    const bool ok3 = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                        dpack.as(), stride, dcs_bf32.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_bf32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_bf32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    const bool ok4 = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                        dpack.as(), stride, dcs_bf16.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_bf16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        nullptr, dout_bf16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));
                    if (!ok1 || !ok2 || !ok3 || !ok4) {
                        std::printf("FAIL: gdn_wy_m3 conv4 h=%d k=%d r=%d returned false (%d,%d,%d,%d)\n",
                                    heads, keys, rows, ok1, ok2, ok3, ok4);
                        ++bad;
                    }
                    char lbl[144];
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 vs FP64 h=%d k=%d r=%d conv_state", heads, keys, rows);
                    bad += compare_f32_exact(dcs_f32.read(cs_ref.size()), cs_ref, lbl);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                    bad += compare(dout_f32.read(out_ref.size()), out_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 vs FP64 h=%d k=%d r=%d f32 state", heads, keys, rows);
                    bad += compare(dst_f32.read(st_ref.size()), st_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                    bad += compare(unpack_f16(dout_f16.read<uint16_t>(out_ref.size())), out_ref, lbl, 5e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                    bad += compare(dst_f16.read(st_ref.size()), st_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 bf16 vs FP64 h=%d k=%d r=%d conv_state", heads, keys, rows);
                    bad += compare_f32_exact(dcs_bf32.read(cs_bf_ref.size()), cs_bf_ref, lbl);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 bf16 vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                    bad += compare(dout_bf32.read(out_bf_ref.size()), out_bf_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 bf16 vs FP64 h=%d k=%d r=%d state", heads, keys, rows);
                    bad += compare(unpack_bf16(dst_bf32.read<uint16_t>(st_n)), st_bf_ref, lbl, 1e-2f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 bf16 vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                    bad += compare(unpack_f16(dout_bf16.read<uint16_t>(out_bf_ref.size())), out_bf_ref, lbl, 5e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 conv4 bf16 vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                    bad += compare(unpack_bf16(dst_bf16.read<uint16_t>(st_n)), st_bf_ref, lbl, 1e-2f);

                    // (3b) Post-conv gdn_step_strided (SiLU gate, FP32 & FP16 out) and
                    //      metal_gdn_step_sigmoid_strided_bf16 (Sigmoid gate, BF16 state, FP32 & FP16 out).
                    auto st_silu_ref = st0;
                    std::vector<float> out_silu_ref;
                    cpu_gdn_ref(qkv_only, a_ref, b_ref, heads, dt, dec, st_silu_ref, z_ref, d_inner, norm,
                                out_silu_ref, dim, heads, keys, rows, 1e-5f, /*sigmoid_gate=*/false);

                    auto st_sbf_ref = st0_bf_f32;
                    std::vector<float> out_sbf_ref;
                    cpu_gdn_ref(qkv_only, a_ref, b_ref, heads, dt, dec, st_sbf_ref, z_ref, d_inner, norm,
                                out_sbf_ref, dim, heads, keys, rows, 1e-5f, /*sigmoid_gate=*/true);

                    Buffer dqkv(qkv_only);
                    Buffer dst_s32(st0), dout_s32(out_n * 4);
                    Buffer dst_s16(st0), dout_s16_tmp(out_n * 4), douth_s16(out_n * 2);
                    Buffer dst_sb32(st_n * 2), dout_sb32(out_n * 4);
                    Buffer dst_sb16(st_n * 2), dout_sb16_tmp(out_n * 4), douth_sb16(out_n * 2);
                    dst_sb32.put(st0_bf.data(), st_n * 2);
                    dst_sb16.put(st0_bf.data(), st_n * 2);

                    p::gdn_step_strided(
                        dqkv.as(), dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_s32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_s32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    p::gdn_step_strided(
                        dqkv.as(), dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_s16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_s16_tmp.as(), douth_s16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    p::metal_gdn_step_sigmoid_strided_bf16(
                        dqkv.as(), dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_sb32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_sb32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    p::metal_gdn_step_sigmoid_strided_bf16(
                        dqkv.as(), dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_sb16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_sb16_tmp.as(), douth_sb16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));

                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(silu) vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                    bad += compare(dout_s32.read(out_n), out_silu_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(silu) vs FP64 h=%d k=%d r=%d f32 state", heads, keys, rows);
                    bad += compare(dst_s32.read(st_n), st_silu_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(silu) vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                    bad += compare(unpack_f16(douth_s16.read<uint16_t>(out_n)), out_silu_ref, lbl, 5e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(silu) vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                    bad += compare(dst_s16.read(st_n), st_silu_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(sig,bf16) vs FP64 h=%d k=%d r=%d f32 out", heads, keys, rows);
                    bad += compare(dout_sb32.read(out_n), out_sbf_ref, lbl, 3e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(sig,bf16) vs FP64 h=%d k=%d r=%d state", heads, keys, rows);
                    bad += compare(unpack_bf16(dst_sb32.read<uint16_t>(st_n)), st_sbf_ref, lbl, 1e-2f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(sig,bf16) vs FP64 h=%d k=%d r=%d f16 out", heads, keys, rows);
                    bad += compare(unpack_f16(douth_sb16.read<uint16_t>(out_n)), out_sbf_ref, lbl, 5e-3f);
                    std::snprintf(lbl, sizeof(lbl), "gdn_wy_m3 step(sig,bf16) vs FP64 h=%d k=%d r=%d f16 state", heads, keys, rows);
                    bad += compare(unpack_bf16(dst_sb16.read<uint16_t>(st_n)), st_sbf_ref, lbl, 1e-2f);
                }
            }
        }

        // 4. Multi-slice boundary test: rows=1025, heads=32, keys=16 (slice 0 = 1024 + slice 1 = 1!)
        //    Compares fused gdn_wy_m3 against unfused legacy conv4_silu_strided + gdn_step_sigmoid_strided.
        {
            ScopedEnv mpp_off("STRATA_METAL_GDN_MPP");
            mpp_off.set("0");
            const int dim = 128, heads = 32, keys = 16, rows = 1025;
            const int conv_dim = (2 * keys + heads) * dim;  // 8192
            const int d_inner = heads * dim;                // 4096
            const int stride = conv_dim + d_inner + 2 * heads;
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t qkv_n = size_t(rows) * size_t(conv_dim);
            const size_t cs_n = size_t(conv_dim) * 3;
            const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

            auto pack = values(size_t(rows) * size_t(stride), 0.7f);
            auto cw = values(size_t(conv_dim) * 4, 0.3f);
            auto cs0 = values(cs_n, 0.2f);
            auto dt = values(size_t(heads), 0.1f);
            auto dec = values(size_t(heads), 0.12f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(st_n, 0.03f);
            auto norm = values(size_t(dim), 0.1f);
            for (auto& v : norm) v += 1.0f;

            Buffer dpack(pack), dcw(cw), ddt(dt), ddec(dec), dnorm(norm);
            Buffer dcs_m3(cs0), dst_m3(st0), dout_m3(out_n * 4);
            Buffer dcs_m3h(cs0), dst_m3h(st0), douth_m3(out_n * 2);
            {
                ScopedGdnWyM3 on_guard(1);
                const bool ok_f32 = p::gdn_conv4_step_sigmoid_strided_try(
                    dpack.as(), stride, dcs_m3.as(), dcw.as(),
                    dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst_m3.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    dout_m3.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                const bool ok_f16 = p::gdn_conv4_step_sigmoid_strided_try(
                    dpack.as(), stride, dcs_m3h.as(), dcw.as(),
                    dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                    ddt.as(), ddec.as(), dst_m3h.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                    nullptr, douth_m3.ptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
                if (!ok_f32 || !ok_f16) {
                    std::printf("FAIL: gdn_wy_m3 multi-slice rows=1025 returned false (%d,%d)\n", ok_f32, ok_f16);
                    ++bad;
                }
            }
            // Input buffer must remain untouched by fused gdn_wy_m3.
            bad += compare_f32_exact(dpack.read(pack.size()), pack, "gdn_wy_m3 rows=1025 input untouched");

            // Legacy unfused reference (MPP=0, M3=0) on fresh copy since poly_gdn_gates mutates alpha/beta.
            Buffer dpack_leg(pack), dqkv_leg(qkv_n * 4), dcs_leg(cs0), dst_leg(st0), dout_leg(out_n * 4);
            {
                ScopedGdnWyM3 off_guard(0);
                p::conv4_silu_strided(dpack_leg.as(), stride, dcs_leg.as(), dcw.as(), dqkv_leg.as(), conv_dim, rows, stream);
                p::gdn_step_sigmoid_strided(
                    dqkv_leg.as(), dpack_leg.as() + conv_dim + d_inner + heads,
                    dpack_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                    dst_leg.as(), dpack_leg.as() + conv_dim, stride, dnorm.as(),
                    dout_leg.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                ck(g::stream_synchronize(stream));
            }
            const auto leg_cs = dcs_leg.read(cs_n);
            const auto leg_out = dout_leg.read(out_n);
            const auto leg_st = dst_leg.read(st_n);
            bad += compare_f32_exact(dcs_m3.read(cs_n), leg_cs, "gdn_wy_m3 rows=1025 vs legacy conv_state");
            bad += compare_f32_exact(dcs_m3h.read(cs_n), leg_cs, "gdn_wy_m3(f16) rows=1025 vs legacy conv_state");
            bad += compare(dout_m3.read(out_n), leg_out, "gdn_wy_m3 rows=1025 vs legacy f32 out", 3e-3f);
            bad += compare(dst_m3.read(st_n), leg_st, "gdn_wy_m3 rows=1025 vs legacy f32 state", 3e-3f);
            bad += compare(unpack_f16(douth_m3.read<uint16_t>(out_n)), leg_out, "gdn_wy_m3 rows=1025 vs legacy f16 out", 5e-3f);
            bad += compare(dst_m3h.read(st_n), leg_st, "gdn_wy_m3 rows=1025 vs legacy f16 state", 3e-3f);

            // (4b) Multi-slice rows=1025 BF16 state: fused metal_gdn_conv4_step_sigmoid_strided_bf16_try vs unfused legacy.
            {
                auto st0_bf = pack_bf16(st0);
                Buffer dcs_bf(cs0), dst_bf(st_n * 2), dout_bf(out_n * 4);
                Buffer dcs_bfh(cs0), dst_bfh(st_n * 2), douth_bf(out_n * 2);
                dst_bf.put(st0_bf.data(), st_n * 2);
                dst_bfh.put(st0_bf.data(), st_n * 2);
                {
                    ScopedGdnWyM3 on_guard(1);
                    const bool ok_bf32 = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                        dpack.as(), stride, dcs_bf.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_bf.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_bf.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    const bool ok_bf16 = p::metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                        dpack.as(), stride, dcs_bfh.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst_bfh.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        nullptr, douth_bf.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));
                    if (!ok_bf32 || !ok_bf16) {
                        std::printf("FAIL: gdn_wy_m3 multi-slice bf16 rows=1025 returned false (%d,%d)\n", ok_bf32, ok_bf16);
                        ++bad;
                    }
                }
                Buffer dpack_bf_leg(pack), dqkv_bf_leg(qkv_n * 4), dcs_bf_leg(cs0), dst_bf_leg(st_n * 2), dout_bf_leg(out_n * 4);
                dst_bf_leg.put(st0_bf.data(), st_n * 2);
                {
                    ScopedGdnWyM3 off_guard(0);
                    p::conv4_silu_strided(dpack_bf_leg.as(), stride, dcs_bf_leg.as(), dcw.as(), dqkv_bf_leg.as(), conv_dim, rows, stream);
                    p::metal_gdn_step_sigmoid_strided_bf16(
                        dqkv_bf_leg.as(), dpack_bf_leg.as() + conv_dim + d_inner + heads,
                        dpack_bf_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                        dst_bf_leg.as(), dpack_bf_leg.as() + conv_dim, stride, dnorm.as(),
                        dout_bf_leg.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));
                }
                const auto leg_bf_cs = dcs_bf_leg.read(cs_n);
                const auto leg_bf_out = dout_bf_leg.read(out_n);
                const auto leg_bf_st = unpack_bf16(dst_bf_leg.read<uint16_t>(st_n));
                bad += compare_f32_exact(dcs_bf.read(cs_n), leg_bf_cs, "gdn_wy_m3(bf16) rows=1025 vs legacy conv_state");
                bad += compare_f32_exact(dcs_bfh.read(cs_n), leg_bf_cs, "gdn_wy_m3(bf16,f16) rows=1025 vs legacy conv_state");
                bad += compare(dout_bf.read(out_n), leg_bf_out, "gdn_wy_m3(bf16) rows=1025 vs legacy f32 out", 3e-3f);
                bad += compare(unpack_bf16(dst_bf.read<uint16_t>(st_n)), leg_bf_st, "gdn_wy_m3(bf16) rows=1025 vs legacy state", 1e-2f);
                bad += compare(unpack_f16(douth_bf.read<uint16_t>(out_n)), leg_bf_out, "gdn_wy_m3(bf16) rows=1025 vs legacy f16 out", 5e-3f);
                bad += compare(unpack_bf16(dst_bfh.read<uint16_t>(st_n)), leg_bf_st, "gdn_wy_m3(bf16,f16) rows=1025 vs legacy state", 1e-2f);
            }

            // (4c) Multi-slice rows=1025 post-conv gdn_step_strided (SiLU gate) vs unfused legacy.
            {
                std::vector<float> qkv_post(qkv_n);
                for (int r = 0; r < rows; ++r) {
                    const float* row = pack.data() + size_t(r) * size_t(stride);
                    std::copy(row, row + conv_dim, qkv_post.data() + size_t(r) * size_t(conv_dim));
                }
                Buffer dqkv_m3(qkv_post), dst_s32(st0), dout_s32(out_n * 4);
                Buffer dst_s16(st0), dout_s16_tmp(out_n * 4), douth_s16(out_n * 2);
                {
                    ScopedGdnWyM3 on_guard(1);
                    p::gdn_step_strided(
                        dqkv_m3.as(), dpack.as() + conv_dim + d_inner + heads,
                        dpack.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                        dst_s32.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_s32.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    p::gdn_step_strided(
                        dqkv_m3.as(), dpack.as() + conv_dim + d_inner + heads,
                        dpack.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                        dst_s16.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout_s16_tmp.as(), douth_s16.ptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));
                }
                bad += compare_f32_exact(dqkv_m3.read(qkv_n), qkv_post, "gdn_wy_m3 step(silu) rows=1025 qkv untouched");

                Buffer dqkv_s_leg(qkv_post), dpack_s_leg(pack), dst_s_leg(st0), dout_s_leg(out_n * 4);
                {
                    ScopedGdnWyM3 off_guard(0);
                    p::gdn_step_strided(
                        dqkv_s_leg.as(), dpack_s_leg.as() + conv_dim + d_inner + heads,
                        dpack_s_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                        dst_s_leg.as(), dpack_s_leg.as() + conv_dim, stride, dnorm.as(),
                        dout_s_leg.as(), nullptr, dim, heads, keys, rows, 1e-5f, stream);
                    ck(g::stream_synchronize(stream));
                }
                const auto leg_s_out = dout_s_leg.read(out_n);
                const auto leg_s_st = dst_s_leg.read(st_n);
                bad += compare(dout_s32.read(out_n), leg_s_out, "gdn_wy_m3 step(silu) rows=1025 vs legacy f32 out", 3e-3f);
                bad += compare(dst_s32.read(st_n), leg_s_st, "gdn_wy_m3 step(silu) rows=1025 vs legacy f32 state", 3e-3f);
                bad += compare(unpack_f16(douth_s16.read<uint16_t>(out_n)), leg_s_out, "gdn_wy_m3 step(silu) rows=1025 vs legacy f16 out", 5e-3f);
                bad += compare(dst_s16.read(st_n), leg_s_st, "gdn_wy_m3 step(silu) rows=1025 vs legacy f16 state", 3e-3f);
            }
        }

        // 5. Concise Qwen4 microbenchmark: rows=1024, h=32, k=16, d=128 (legacy vs gdn_wy_m3 fused).
        {
            ScopedEnv mpp_off("STRATA_METAL_GDN_MPP");
            mpp_off.set("0");
            const int dim = 128, heads = 32, keys = 16, rows = 1024;
            const int conv_dim = (2 * keys + heads) * dim;
            const int d_inner = heads * dim;
            const int stride = conv_dim + d_inner + 2 * heads;
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t qkv_n = size_t(rows) * size_t(conv_dim);
            const size_t cs_n = size_t(conv_dim) * 3;
            const size_t st_n = size_t(heads) * size_t(dim) * size_t(dim);

            auto pack = values(size_t(rows) * size_t(stride), 0.7f);
            auto cw = values(size_t(conv_dim) * 4, 0.3f);
            auto cs0 = values(cs_n, 0.2f);
            auto dt = values(size_t(heads), 0.1f);
            auto dec = values(size_t(heads), 0.12f);
            for (auto& v : dec) v = -0.4f - std::abs(v);
            auto st0 = values(st_n, 0.03f);
            auto norm = values(size_t(dim), 0.1f);
            for (auto& v : norm) v += 1.0f;

            Buffer dpack(pack), dpack_leg(pack), dcw(cw), dcs(cs0), ddt(dt), ddec(dec), dst(st0), dnorm(norm);
            Buffer dqkv(qkv_n * 4), dout(out_n * 4), douth(out_n * 2);

            const int warmup = 5, iters = 20;
            auto time_fn = [&](auto&& fn) -> double {
                for (int i = 0; i < warmup; ++i) fn();
                ck(g::stream_synchronize(stream));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) fn();
                ck(g::stream_synchronize(stream));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };

            double ms_leg = 0.0, ms_m3 = 0.0;
            {
                ScopedGdnWyM3 off_guard(0);
                ms_leg = time_fn([&] {
                    p::conv4_silu_strided(dpack_leg.as(), stride, dcs.as(), dcw.as(), dqkv.as(), conv_dim, rows, stream);
                    p::gdn_step_sigmoid_strided(dqkv.as(),
                                                dpack_leg.as() + conv_dim + d_inner + heads,
                                                dpack_leg.as() + conv_dim + d_inner, stride, ddt.as(), ddec.as(),
                                                dst.as(), dpack_leg.as() + conv_dim, stride, dnorm.as(),
                                                dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                });
            }
            {
                ScopedGdnWyM3 on_guard(1);
                ms_m3 = time_fn([&] {
                    p::gdn_conv4_step_sigmoid_strided_try(
                        dpack.as(), stride, dcs.as(), dcw.as(),
                        dpack.as() + conv_dim + d_inner + heads, dpack.as() + conv_dim + d_inner, stride,
                        ddt.as(), ddec.as(), dst.as(), dpack.as() + conv_dim, stride, dnorm.as(),
                        dout.as(), douth.ptr, dim, heads, keys, rows, 1e-5f, stream);
                });
            }
            std::printf("Qwen4 GDN Prefill M3 Microbench (rows=%d, h=%d, k=%d, d=%d): legacy=%.3f ms vs gdn_wy_m3 (fused)=%.3f ms (%.2fx)\n",
                        rows, heads, keys, dim, ms_leg, ms_m3, ms_leg / ms_m3);
        }

        md::dq_store_release_uncaptured(stream);
        md::set_metal_gdn_wy_m3_for_test(-1);
        g::metal::set_optimize(prev_opt);
    }
    ck(g::stream_destroy(stream));return bad?1:0;
}
