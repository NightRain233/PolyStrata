// metal/poly_tests/direct_i8_a10_parity.cpp - Focused L1 parity & policy gate tests for
// verified Apple10 >= 64 GiB (non-Muse) zero-copy direct-INT8 prefill (Sub-3c MoE 1x quant+copy gather,
// Sub-3d-1 GDN out_norm_gate_v2_i8, Sub-3d-2 QSA mul_sigmoid_to_i8_row,
// Sub-3d-3 ShExp swiglu_clamp_to_i8_row).
#include "test_utils.hpp"
#include "../src/poly/direct_i8_a10.hpp"
#include "../src/poly/gdn_mpp_v2.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "mmq.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/fp16.hpp"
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

void ck_msg(strata::gpu::Error e, const char* what) {
    if (e != strata::gpu::kSuccess) {
        std::fprintf(stderr, "GPU FAIL (%s): %s\n", what, strata::gpu::error_string(e));
        std::exit(1);
    }
}

uint64_t splitmix64(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_f32(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = q::fp32_to_fp16(src[i]);
    return out;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t b) : bytes(std::max<size_t>(b, 256ULL)) {
        ck_msg(strata::gpu::malloc_device_raw(&ptr, bytes), "malloc_device_raw");
    }
    ~DevBuf() {
        if (ptr) strata::gpu::free_device(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const void* src, size_t n) {
        ck_msg(strata::gpu::memcpy_sync(ptr, src, n, strata::gpu::kHostToDevice), "memcpy_h2d");
    }
    void download(void* dst, size_t n) const {
        ck_msg(strata::gpu::memcpy_sync(dst, ptr, n, strata::gpu::kDeviceToHost), "memcpy_d2h");
    }
};

struct QMat {
    std::vector<uint8_t> raw;
    std::vector<float> f32;
    size_t row_bytes = 0;
};

QMat make_qmat(int type, int rows, int cols, uint64_t seed, float scale = 0.25f) {
    QMat out;
    out.row_bytes = q::row_bytes(type, cols);
    out.raw.resize(size_t(rows) * out.row_bytes);
    out.f32.resize(size_t(rows) * size_t(cols));
    const auto src = rand_f32(size_t(rows) * size_t(cols), scale, seed);
    const auto gt = static_cast<ggml_type>(type);
    const auto* tr = ggml_get_type_traits(gt);
    expect(tr && tr->from_float_ref && tr->to_float, "ggml type traits missing");
    for (int r = 0; r < rows; ++r) {
        tr->from_float_ref(src.data() + size_t(r) * size_t(cols),
                           out.raw.data() + size_t(r) * out.row_bytes, cols);
        tr->to_float(out.raw.data() + size_t(r) * out.row_bytes,
                     out.f32.data() + size_t(r) * size_t(cols), cols);
    }
    return out;
}

void quant_row_cpu(const float* src, int cols, int8_t* dst_i8, float& dst_s) {
    float amax = 0.0f;
    for (int k = 0; k < cols; ++k) {
        const float v = std::isfinite(src[k]) ? src[k] : 0.0f;
        amax = std::max(amax, std::fabs(v));
    }
    dst_s = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f && std::isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!std::isfinite(inv)) inv = 0.0f;
    for (int k = 0; k < cols; ++k) {
        const float v = std::isfinite(src[k]) ? src[k] : 0.0f;
        const float qv = std::clamp(std::rint(v * inv), -127.0f, 127.0f);
        dst_i8[k] = static_cast<int8_t>(qv);
    }
}

struct Metric {
    double max_abs = 0.0;
    double cos_sim = 0.0;
    bool finite = true;
};

Metric compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    Metric m{};
    if (got.size() != ref.size()) {
        m.finite = false;
        return m;
    }
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            m.finite = false;
            return m;
        }
        m.max_abs = std::max(m.max_abs, std::fabs(double(got[i]) - double(ref[i])));
        dot += double(got[i]) * double(ref[i]);
        ng += double(got[i]) * double(got[i]);
        nr += double(ref[i]) * double(ref[i]);
    }
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    return m;
}

void test_hw_topo_gating() {
    auto mk = [](int gen, int cores, uint64_t ram_gib, bool a10, bool a11) {
        md::MetalHwTopo t{};
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        return t;
    };
    const auto m5_ultra_256  = mk(17, 64, 256, true, false);
    const auto m5_ultra_96   = mk(17, 48, 96,  true, false);
    const auto m5_pro_16c_64 = mk(17, 16, 64,  true, false);
    const auto m5_pro_64     = mk(17, 20, 64,  true, false);
    const auto m5_pro_24c_64 = mk(17, 24, 64,  true, false);
    const auto m5_pro_48     = mk(17, 20, 48,  true, false);
    const auto m5_max_128    = mk(17, 40, 128, true, false);
    const auto m5_ultra_64   = mk(17, 48, 64,  true, false);
    const auto m5_16         = mk(17, 8,  16,  true, false);
    const auto m4_16         = mk(16, 10, 16,  false, false);
    const auto m3_24         = mk(15, 10, 24,  false, false);
    const auto m2_ultra_192  = mk(14, 76, 192, false, false);
    const auto a11_256       = mk(18, 64, 256, true, true);
    const auto unknown_256   = mk(0,  64, 256, false, false);

    // Pure predicate matrix: strict whitelist to verified Apple10 >= 64 GiB (Pro 16..24c >= 64G
    // and Ultra >= 48c >= 96G) + non-Muse + autotune + !force_m3.
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_256,  true, false),        "M5 Ultra 256G must be ON");
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_96,   true, false),        "M5 Ultra 96G must be ON");
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_16c_64, true, false),        "M5 Pro 16c 64G must be ON");
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_64,     true, false),        "M5 Pro 20c 64G must be ON");
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_24c_64, true, false),        "M5 Pro 24c 64G must be ON");
    expect(md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_64,     true, false, false), "M5 Pro 20c 64G non-Muse ON");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_256,  true, false, true), "M5 Ultra 256G Muse must be OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_16c_64, true, false, true), "M5 Pro 16c 64G Muse must be OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_64,     true, false, true), "M5 Pro 20c 64G Muse must be OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_24c_64, true, false, true), "M5 Pro 24c 64G Muse must be OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_256,  false, false),      "AUTOTUNE=0 rollback must disable (Ultra)");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_256,  true,  true),       "FORCE_M3=1 rollback must disable (Ultra)");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_64,     false, false),      "AUTOTUNE=0 rollback must disable (Pro)");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_64,     true,  true),       "FORCE_M3=1 rollback must disable (Pro)");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_pro_48,     true, false),       "M5 Pro 20c 48G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_max_128,    true, false),       "M5 Max 40c 128G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_ultra_64,   true, false),       "M5 Ultra 48c 64G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m5_16,         true, false),       "M5 16G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m4_16,         true, false),       "M4 16G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m3_24,         true, false),       "M3 24G must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(m2_ultra_192,  true, false),       "M2 Ultra must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(a11_256,       true, false),       "Apple11 must stay OFF");
    expect(!md::metal_a10_direct_i8_prefill_enabled_for(unknown_256,   true, false),       "unknown arch must stay OFF");

    // Runtime gate with synthetic hw_topo + autotune + force_m3 + muse + mm_backend overrides.
    struct GateGuard {
        ~GateGuard() {
            md::set_mm_backend_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_muse_glimmer_override_for_test(-1);
            p::set_metal_a10_direct_i8_prefill_for_test(-1);
        }
    } gate_guard;
    p::set_metal_a10_direct_i8_prefill_for_test(-1);
    strata::gpu::metal::set_optimize(true);
    md::set_mm_backend_for_test(2);  // Metal4Mpp (env-isolated vs STRATA_METAL_MM_BACKEND=m3)
    md::set_hw_topo_override_for_test(&m5_ultra_256);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_muse_glimmer_override_for_test(0);
    expect(p::metal_a10_direct_i8_prefill_enabled(), "runtime gate ON on synthetic M5 Ultra + Metal4Mpp");

    md::set_metal_muse_glimmer_override_for_test(1);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Ultra when Muse active");
    md::set_metal_muse_glimmer_override_for_test(0);

    md::set_mm_backend_for_test(1);  // Metal3Simd
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on Metal3Simd");

    md::set_mm_backend_for_test(0);  // Scalar
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on Scalar backend");

    md::set_mm_backend_for_test(2);  // Metal4Mpp
    md::set_metal_autotune_override_for_test(0);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF when AUTOTUNE=0");

    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF when FORCE_M3=1");

    md::set_metal_force_m3_override_for_test(0);
    md::set_hw_topo_override_for_test(&m5_pro_16c_64);
    expect(p::metal_a10_direct_i8_prefill_enabled(), "runtime gate ON on M5 Pro 16c 64G");
    md::set_hw_topo_override_for_test(&m5_pro_64);
    expect(p::metal_a10_direct_i8_prefill_enabled(), "runtime gate ON on M5 Pro 20c 64G");
    md::set_hw_topo_override_for_test(&m5_pro_24c_64);
    expect(p::metal_a10_direct_i8_prefill_enabled(), "runtime gate ON on M5 Pro 24c 64G");

    // Pro 64G rollback & non-Muse / backend checks.
    md::set_hw_topo_override_for_test(&m5_pro_64);
    md::set_metal_muse_glimmer_override_for_test(1);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 64G when Muse active");
    md::set_metal_muse_glimmer_override_for_test(0);
    md::set_metal_autotune_override_for_test(0);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 64G when AUTOTUNE=0");
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 64G when FORCE_M3=1");
    md::set_metal_force_m3_override_for_test(0);
    md::set_mm_backend_for_test(1);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 64G with Metal3Simd");
    md::set_mm_backend_for_test(0);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 64G with Scalar backend");
    md::set_mm_backend_for_test(2);

    // Boundary negative runtime checks.
    md::set_hw_topo_override_for_test(&m5_pro_48);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Pro 20c 48G");
    md::set_hw_topo_override_for_test(&m5_max_128);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Max 40c 128G");
    md::set_hw_topo_override_for_test(&m5_ultra_64);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 Ultra 48c 64G");
    md::set_hw_topo_override_for_test(&m5_16);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M5 16G");
    md::set_hw_topo_override_for_test(&m4_16);
    expect(!p::metal_a10_direct_i8_prefill_enabled(), "runtime gate OFF on M4 16G");

    std::printf("[PASS] hw_topo gating & AUTOTUNE=0 / FORCE_M3=1 / Muse / mm_backend rollback\n");
}

void test_sub3c_gather_bit_exact(strata::gpu::Stream st) {
    struct Case { uint32_t n_tok; uint32_t topk; uint32_t cols; bool from_h16; };
    const Case cases[] = {
        {37,  8, 2048, false}, // odd rows, fast cols=2048 FP32
        {37,  8, 2048, true},  // odd rows, fast cols=2048 FP16
        {257, 8, 2048, false}, // larger odd rows, FP32
        {41,  8, 3072, false}, // generic <= 4096 FP32
        {41,  8, 3072, true},  // generic <= 4096 FP16
        {29,  8, 4352, false}, // generic > 4096 2-pass FP32
        {29,  8, 4352, true},  // generic > 4096 2-pass FP16
    };
    for (const auto& tc : cases) {
        const uint32_t n_ent = tc.n_tok * tc.topk;
        auto h_x = rand_f32(size_t(tc.n_tok) * size_t(tc.cols), 3.0f, 1001ULL + tc.cols + (tc.from_h16 ? 77 : 0));
        // Inject NaN, +Inf, -Inf, and an all-zero row for sanitization coverage.
        h_x[0] = std::numeric_limits<float>::quiet_NaN();
        h_x[1] = std::numeric_limits<float>::infinity();
        h_x[2] = -std::numeric_limits<float>::infinity();
        std::fill(h_x.begin() + size_t(tc.cols), h_x.begin() + 2 * size_t(tc.cols), 0.0f);

        std::vector<uint32_t> h_meta(64, 0u);
        h_meta[1] = n_ent - 3u; // leave 3 tail rows out-of-range to test row >= total_rows guard
        std::vector<int32_t> h_stok(n_ent);
        uint64_t rng = 4242ULL + tc.cols;
        for (uint32_t i = 0; i < n_ent; ++i) {
            if (i % 19u == 5u) h_stok[i] = -1; // padding row
            else h_stok[i] = int32_t(splitmix64(rng) % tc.n_tok);
        }

        DevBuf d_meta(256), d_stok(size_t(n_ent) * sizeof(int32_t));
        d_meta.upload(h_meta.data(), 256);
        d_stok.upload(h_stok.data(), size_t(n_ent) * sizeof(int32_t));

        const auto h_xh = f32_to_f16_vec(h_x);
        const size_t src_b = tc.from_h16 ? (h_xh.size() * sizeof(uint16_t)) : (h_x.size() * sizeof(float));
        DevBuf d_src(src_b);
        d_src.upload(tc.from_h16 ? static_cast<const void*>(h_xh.data()) : static_cast<const void*>(h_x.data()), src_b);

        const size_t dst_b = size_t(n_ent) * size_t(tc.cols);
        const size_t ds_b = size_t(n_ent) * sizeof(float);
        DevBuf d_ref_i8(dst_b), d_ref_s(ds_b), d_got_i8(dst_b), d_got_s(ds_b);
        DevBuf d_tmp_i8(size_t(tc.n_tok) * size_t(tc.cols)), d_tmp_s(size_t(tc.n_tok) * sizeof(float));
        std::vector<int8_t> init_i8(dst_b, int8_t(0x55));
        std::vector<float> init_s(n_ent, -99.0f);
        d_ref_i8.upload(init_i8.data(), dst_b);
        d_ref_s.upload(init_s.data(), ds_b);
        d_got_i8.upload(init_i8.data(), dst_b);
        d_got_s.upload(init_s.data(), ds_b);

        expect(md::moe_mpp_a10_gather_i8_raw_for_test(
                   d_meta.ptr, d_stok.ptr, d_src.ptr, tc.from_h16,
                   d_ref_i8.ptr, d_ref_s.ptr, nullptr, nullptr,
                   tc.n_tok, n_ent, tc.cols, /*use_copy_gather=*/false, st),
               "baseline gather_i8_raw failed");
        expect(md::moe_mpp_a10_gather_i8_raw_for_test(
                   d_meta.ptr, d_stok.ptr, d_src.ptr, tc.from_h16,
                   d_got_i8.ptr, d_got_s.ptr, d_tmp_i8.ptr, d_tmp_s.ptr,
                   tc.n_tok, n_ent, tc.cols, /*use_copy_gather=*/true, st),
               "copy gather_i8_raw failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3c");

        std::vector<int8_t> ref_i8(dst_b), got_i8(dst_b);
        std::vector<float> ref_s(n_ent), got_s(n_ent);
        d_ref_i8.download(ref_i8.data(), dst_b);
        d_got_i8.download(got_i8.data(), dst_b);
        d_ref_s.download(ref_s.data(), ds_b);
        d_got_s.download(got_s.data(), ds_b);

        int max_i8_diff = 0;
        float max_s_diff = 0.0f;
        for (uint32_t r = 0; r < h_meta[1]; ++r) {
            expect(std::isfinite(got_s[r]), "non-finite scale in sub3c");
            max_s_diff = std::max(max_s_diff, std::fabs(got_s[r] - ref_s[r]));
            if (h_stok[r] < 0) {
                expect(got_s[r] == 0.0f, "tok < 0 row must have 0 scale");
                for (uint32_t k = 0; k < tc.cols; ++k) {
                    expect(got_i8[size_t(r) * tc.cols + k] == 0, "tok < 0 row must be zeroed");
                }
            }
            for (uint32_t k = 0; k < tc.cols; ++k) {
                const int d = std::abs(int(got_i8[size_t(r) * tc.cols + k]) - int(ref_i8[size_t(r) * tc.cols + k]));
                max_i8_diff = std::max(max_i8_diff, d);
            }
        }
        // Tail rows >= total_rows must remain untouched (0x55 / -99.0f).
        for (uint32_t r = h_meta[1]; r < n_ent; ++r) {
            expect(got_s[r] == -99.0f, "tail row scale must be untouched");
            expect(got_i8[size_t(r) * tc.cols] == int8_t(0x55), "tail row data must be untouched");
        }
        expect(max_i8_diff == 0 && max_s_diff == 0.0f, "Sub-3c copy gather must be 100% bit-exact");
    }

    // End-to-end MoE mode=4 A/B bit-exactness check (off vs on).
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        const int n_exp = 16, n_used = 4, n_embd = 2048, n_ff = 512, n = 137;
        const int gu_type = 12, d_type = 14; // Q4_K, Q6_K
        const size_t gu_row = q::row_bytes(gu_type, n_embd);
        const size_t dn_row = q::row_bytes(d_type, n_ff);
        const size_t up_off = (size_t(n_ff) * gu_row + 255ULL) & ~255ULL;
        const size_t dn_off = (up_off + size_t(n_ff) * gu_row + 255ULL) & ~255ULL;
        const size_t exp_b = dn_off + size_t(n_embd) * dn_row;

        std::vector<std::unique_ptr<DevBuf>> d_exps;
        std::vector<const void*> h_tab(n_exp, nullptr);
        for (int e = 0; e < n_exp; ++e) {
            auto g = make_qmat(gu_type, n_ff, n_embd, 5000ULL + e * 3);
            auto u = make_qmat(gu_type, n_ff, n_embd, 5001ULL + e * 3);
            auto d = make_qmat(d_type, n_embd, n_ff, 5002ULL + e * 3);
            std::vector<uint8_t> blob(exp_b, 0);
            std::memcpy(blob.data(), g.raw.data(), g.raw.size());
            std::memcpy(blob.data() + up_off, u.raw.data(), u.raw.size());
            std::memcpy(blob.data() + dn_off, d.raw.data(), d.raw.size());
            d_exps.emplace_back(std::make_unique<DevBuf>(exp_b));
            d_exps.back()->upload(blob.data(), exp_b);
            h_tab[e] = d_exps.back()->ptr;
        }
        DevBuf d_tab(size_t(n_exp) * sizeof(void*));
        d_tab.upload(h_tab.data(), size_t(n_exp) * sizeof(void*));
        ck_msg(strata::gpu::metal::register_indirect(d_tab.ptr, h_tab.data(), size_t(n_exp)), "register_indirect");

        const auto h_xn = rand_f32(size_t(n) * size_t(n_embd), 1.5f, 9991ULL);
        std::vector<int32_t> h_ids(size_t(n) * size_t(n_used));
        std::vector<float> h_wts(size_t(n) * size_t(n_used));
        uint64_t rng = 7777ULL;
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used; ++k) {
                h_ids[size_t(t) * n_used + k] = int32_t((t + k * 3 + int(splitmix64(rng) % 5)) % n_exp);
                h_wts[size_t(t) * n_used + k] = 0.25f;
            }
        }
        DevBuf d_xn(h_xn.size() * sizeof(float)), d_ids(h_ids.size() * sizeof(int32_t)),
               d_wts(h_wts.size() * sizeof(float)), d_fo_ref(h_xn.size() * sizeof(float)),
               d_fo_got(h_xn.size() * sizeof(float));
        d_xn.upload(h_xn.data(), h_xn.size() * sizeof(float));
        d_ids.upload(h_ids.data(), h_ids.size() * sizeof(int32_t));
        d_wts.upload(h_wts.data(), h_wts.size() * sizeof(float));

        md::set_moe_mpp_a10_i8_min_n_for_test(64);
        p::set_metal_a10_direct_i8_prefill_for_test(0);
        expect(md::moe_mpp_a10_run_mode(4, static_cast<const void* const*>(d_tab.ptr), gu_type, d_type,
                                        up_off, dn_off, n_exp, n_used, n_embd, n_ff, n, 7.0f,
                                        static_cast<const float*>(d_xn.ptr), static_cast<const int32_t*>(d_ids.ptr),
                                        static_cast<const float*>(d_wts.ptr), static_cast<float*>(d_fo_ref.ptr),
                                        st, nullptr, /*add_to_out=*/false),
               "moe_mpp_a10 mode=4 baseline run failed");
        p::set_metal_a10_direct_i8_prefill_for_test(1);
        expect(md::moe_mpp_a10_run_mode(4, static_cast<const void* const*>(d_tab.ptr), gu_type, d_type,
                                        up_off, dn_off, n_exp, n_used, n_embd, n_ff, n, 7.0f,
                                        static_cast<const float*>(d_xn.ptr), static_cast<const int32_t*>(d_ids.ptr),
                                        static_cast<const float*>(d_wts.ptr), static_cast<float*>(d_fo_got.ptr),
                                        st, nullptr, /*add_to_out=*/false),
               "moe_mpp_a10 mode=4 copy-gather run failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync moe e2e");
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);
        p::set_metal_a10_direct_i8_prefill_for_test(-1);

        std::vector<float> fo_ref(h_xn.size()), fo_got(h_xn.size());
        d_fo_ref.download(fo_ref.data(), fo_ref.size() * sizeof(float));
        d_fo_got.download(fo_got.data(), fo_got.size() * sizeof(float));
        const Metric m = compare_f32(fo_got, fo_ref);
        expect(m.finite && m.max_abs == 0.0 && m.cos_sim >= 0.999999, "MoE mode=4 E2E must be bit-exact");
    }
    std::printf("[PASS] Sub-3c MoE 1x quant + 0-barrier uint4 copy gather (bit-exact)\n");
}

void test_sub3d1_gdn_direct_i8(strata::gpu::Stream st) {
    struct Case { int heads; int rows; int z_stride; int row_start; int slice_rows; bool sig; };
    const Case cases[] = {
        {32, 131, 4096, 0,  131, true},  // Qwen4 shape, odd rows, sigmoid
        {32, 131, 4352, 64, 67,  false}, // strided z, second slice, silu
        {40, 73,  5120, 0,  73,  true},  // >32 heads 2-pass generic
    };
    for (const auto& tc : cases) {
        const int d_inner = tc.heads * 128;
        const int num_chunks = (tc.rows + 63) / 64;
        const size_t oraw_elems = size_t(num_chunks) * size_t(tc.heads) * 8192ULL;
        auto h_oraw_f = rand_f32(oraw_elems, 2.0f, 2001ULL + tc.heads + tc.row_start);
        auto h_oraw = f32_to_f16_vec(h_oraw_f);
        auto h_norm = rand_f32(128, 1.5f, 2002ULL + tc.heads);
        auto h_z = rand_f32(size_t(tc.rows) * size_t(tc.z_stride), 3.0f, 2003ULL + tc.heads);
        // Inject NaN/Inf in row 0 of slice and all-zero in row 1 of slice.
        h_z[size_t(tc.row_start) * tc.z_stride + 3] = std::numeric_limits<float>::quiet_NaN();
        h_z[size_t(tc.row_start) * tc.z_stride + 7] = std::numeric_limits<float>::infinity();
        const int t1 = tc.row_start + 1;
        if (t1 < tc.rows) {
            const int c1 = t1 >> 6, r1 = t1 & 63;
            for (int h = 0; h < tc.heads; ++h) {
                const size_t ch = size_t(c1) * size_t(tc.heads) + size_t(h);
                for (int d = 0; d < 128; ++d) h_oraw[ch * 8192ULL + size_t(r1) * 128ULL + d] = 0;
            }
        }

        DevBuf d_oraw(h_oraw.size() * sizeof(uint16_t)), d_norm(128 * sizeof(float)),
               d_z(h_z.size() * sizeof(float)), d_i8(size_t(tc.slice_rows) * size_t(d_inner)),
               d_s(size_t(tc.slice_rows) * sizeof(float));
        d_oraw.upload(h_oraw.data(), h_oraw.size() * sizeof(uint16_t));
        d_norm.upload(h_norm.data(), 128 * sizeof(float));
        d_z.upload(h_z.data(), h_z.size() * sizeof(float));

        const float eps = 1e-6f;
        expect(md::gdn_mpp_v2_out_norm_gate_i8_raw(
                   d_oraw.ptr, static_cast<const float*>(d_norm.ptr), static_cast<const float*>(d_z.ptr),
                   d_i8.ptr, d_s.ptr, tc.heads, tc.rows, tc.z_stride, tc.row_start, tc.slice_rows,
                   eps, tc.sig, st),
               "gdn_mpp_v2_out_norm_gate_i8_raw failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d1 raw");

        std::vector<int8_t> got_i8(size_t(tc.slice_rows) * size_t(d_inner));
        std::vector<float> got_s(size_t(tc.slice_rows));
        d_i8.download(got_i8.data(), got_i8.size());
        d_s.download(got_s.data(), got_s.size() * sizeof(float));

        std::vector<float> ref_deq(got_i8.size()), got_deq(got_i8.size());
        int max_lsb = 0;
        for (int sr = 0; sr < tc.slice_rows; ++sr) {
            const int t = tc.row_start + sr;
            const int c = t >> 6, r = t & 63;
            std::vector<float> row_f(d_inner);
            for (int h = 0; h < tc.heads; ++h) {
                const size_t ch = size_t(c) * size_t(tc.heads) + size_t(h);
                float ss = 0.0f;
                float ov[128];
                for (int d = 0; d < 128; ++d) {
                    ov[d] = q::fp16_to_fp32(h_oraw[ch * 8192ULL + size_t(r) * 128ULL + d]);
                    ss += ov[d] * ov[d];
                }
                const float inv = 1.0f / std::sqrt(ss * (1.0f / 128.0f) + eps);
                for (int d = 0; d < 128; ++d) {
                    const float zv = h_z[size_t(t) * tc.z_stride + size_t(h) * 128ULL + d];
                    const float g = tc.sig ? (1.0f / (1.0f + std::exp(-zv))) : (zv / (1.0f + std::exp(-zv)));
                    const float v = ov[d] * (inv * h_norm[d] * g);
                    row_f[size_t(h) * 128ULL + d] = std::isfinite(v) ? v : 0.0f;
                }
            }
            std::vector<int8_t> ref_i8(d_inner);
            float ref_s = 0.0f;
            quant_row_cpu(row_f.data(), d_inner, ref_i8.data(), ref_s);
            expect(std::isfinite(got_s[sr]), "non-finite GDN scale");
            for (int k = 0; k < d_inner; ++k) {
                const int d = std::abs(int(got_i8[size_t(sr) * d_inner + k]) - int(ref_i8[k]));
                max_lsb = std::max(max_lsb, d);
                ref_deq[size_t(sr) * d_inner + k] = float(ref_i8[k]) * ref_s;
                got_deq[size_t(sr) * d_inner + k] = float(got_i8[size_t(sr) * d_inner + k]) * got_s[sr];
            }
        }
        const Metric m = compare_f32(got_deq, ref_deq);
        expect(m.finite && max_lsb <= 1 && m.cos_sim >= 0.99999, "Sub-3d-1 GDN kernel parity failed");
    }

    // End-to-end GDN Stage 0..3 + direct B.wo GEMM parity vs h16 + Mmq::mul.
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        const int s_dim = 128, v_heads = 32, k_heads = 16, d_inner = v_heads * s_dim;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int rows = 137, n_out = 2048;
        const auto h_qkv = rand_f32(size_t(rows) * size_t(conv_dim), 0.5f, 3001ULL);
        const auto h_z = rand_f32(size_t(rows) * size_t(d_inner), 0.8f, 3002ULL);
        const auto h_a = rand_f32(size_t(rows) * size_t(v_heads), 0.5f, 3003ULL);
        const auto h_b = rand_f32(size_t(rows) * size_t(v_heads), 0.5f, 3004ULL);
        const auto h_cw = rand_f32(size_t(conv_dim) * 4ULL, 0.3f, 3005ULL);
        const auto h_past = rand_f32(size_t(conv_dim) * 3ULL, 0.2f, 3006ULL);
        const auto h_dt = rand_f32(size_t(v_heads), 0.2f, 3007ULL);
        const auto h_av = rand_f32(size_t(v_heads), 0.5f, 3008ULL);
        const auto h_st = rand_f32(size_t(v_heads) * 128ULL * 128ULL, 0.1f, 3009ULL);
        const auto h_on = rand_f32(128, 1.0f, 3010ULL);
        const auto wo = make_qmat(8, n_out, d_inner, 3011ULL, 0.2f);

        DevBuf d_qkv(h_qkv.size() * 4), d_z(h_z.size() * 4), d_a(h_a.size() * 4), d_b(h_b.size() * 4),
               d_cw(h_cw.size() * 4), d_past1(h_past.size() * 4), d_past2(h_past.size() * 4),
               d_dt(h_dt.size() * 4), d_av(h_av.size() * 4), d_st1(h_st.size() * 4), d_st2(h_st.size() * 4),
               d_on(h_on.size() * 4), d_wo(wo.raw.size()),
               d_out_h(size_t(rows) * size_t(d_inner) * 2), d_y_ref(size_t(rows) * size_t(n_out) * 4),
               d_y_got(size_t(rows) * size_t(n_out) * 4);
        d_qkv.upload(h_qkv.data(), h_qkv.size() * 4);
        d_z.upload(h_z.data(), h_z.size() * 4);
        d_a.upload(h_a.data(), h_a.size() * 4);
        d_b.upload(h_b.data(), h_b.size() * 4);
        d_cw.upload(h_cw.data(), h_cw.size() * 4);
        d_past1.upload(h_past.data(), h_past.size() * 4);
        d_past2.upload(h_past.data(), h_past.size() * 4);
        d_dt.upload(h_dt.data(), h_dt.size() * 4);
        d_av.upload(h_av.data(), h_av.size() * 4);
        d_st1.upload(h_st.data(), h_st.size() * 4);
        d_st2.upload(h_st.data(), h_st.size() * 4);
        d_on.upload(h_on.data(), h_on.size() * 4);
        d_wo.upload(wo.raw.data(), wo.raw.size());

        md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/true);
        md::set_dense_i8_mode(2, /*force_non_a10=*/true, -1, -1, -1);
        p::metal_prefill_a10_gdn_set_override(1);
        p::metal_gdn_mpp_v2_fp16_out_set_override(1);

        // Baseline: direct_i8 off -> wo_done must be false, then Mmq::mul consumes d_out_h.
        p::set_metal_a10_direct_i8_prefill_for_test(0);
        bool wo_done_ref = true;
        expect(p::metal_gdn_mpp_v2_prefill_h16(
                   static_cast<const float*>(d_qkv.ptr), conv_dim,
                   static_cast<const float*>(d_z.ptr), d_inner,
                   static_cast<const float*>(d_a.ptr), static_cast<const float*>(d_b.ptr), v_heads,
                   static_cast<const float*>(d_cw.ptr), static_cast<float*>(d_past1.ptr),
                   static_cast<const float*>(d_dt.ptr), static_cast<const float*>(d_av.ptr),
                   static_cast<float*>(d_st1.ptr), static_cast<const float*>(d_on.ptr),
                   d_out_h.ptr, s_dim, v_heads, k_heads, rows, 1e-6f, true, st, false,
                   d_wo.ptr, 8, n_out, static_cast<float*>(d_y_ref.ptr), &wo_done_ref),
               "GDN h16 baseline failed");
        expect(!wo_done_ref, "GDN wo_done must be false when direct_i8 is disabled");
        p::Mmq mmq;
        mmq.mul(d_wo.ptr, 8, n_out, d_inner, 0, 1, d_out_h.ptr, nullptr, nullptr, rows, rows,
                static_cast<float*>(d_y_ref.ptr), n_out, st);

        // Candidate: direct_i8 on -> wo_done must be true!
        p::set_metal_a10_direct_i8_prefill_for_test(1);
        bool wo_done_got = false;
        expect(p::metal_gdn_mpp_v2_prefill_h16(
                   static_cast<const float*>(d_qkv.ptr), conv_dim,
                   static_cast<const float*>(d_z.ptr), d_inner,
                   static_cast<const float*>(d_a.ptr), static_cast<const float*>(d_b.ptr), v_heads,
                   static_cast<const float*>(d_cw.ptr), static_cast<float*>(d_past2.ptr),
                   static_cast<const float*>(d_dt.ptr), static_cast<const float*>(d_av.ptr),
                   static_cast<float*>(d_st2.ptr), static_cast<const float*>(d_on.ptr),
                   d_out_h.ptr, s_dim, v_heads, k_heads, rows, 1e-6f, true, st, false,
                   d_wo.ptr, 8, n_out, static_cast<float*>(d_y_got.ptr), &wo_done_got),
               "GDN direct_i8 wo failed");
        expect(wo_done_got, "GDN wo_done must be true when direct_i8 is enabled");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d1 e2e");

        std::vector<float> y_ref(size_t(rows) * size_t(n_out)), y_got(size_t(rows) * size_t(n_out));
        d_y_ref.download(y_ref.data(), y_ref.size() * 4);
        d_y_got.download(y_got.data(), y_got.size() * 4);
        const Metric m = compare_f32(y_got, y_ref);
        expect(m.finite && m.cos_sim >= 0.9999, "GDN direct_i8 E2E cos parity failed");

        p::set_metal_a10_direct_i8_prefill_for_test(-1);
        p::metal_gdn_mpp_v2_fp16_out_set_override(-1);
        p::metal_prefill_a10_gdn_set_override(-1);
        md::set_dense_i8_mode(-1, false, -1, -1, -1);
        md::set_prefill_a10_for_test(-1, -1, false);
    }
    std::printf("[PASS] Sub-3d-1 GDN out_norm_gate_v2_i8 kernel + direct wo E2E\n");
}

void test_sub3d2_qsa_mul_sigmoid_direct_i8(strata::gpu::Stream st) {
    struct Case { int hd; int nh; int rows; };
    const Case cases[] = {
        {256, 16, 137}, // Qwen4 QSA shape, odd rows
        {256, 20, 71},  // > 4096 2-pass generic
        {128, 4,  65},  // cols = 512 (1 SG)
    };
    for (const auto& tc : cases) {
        const int cols = tc.hd * tc.nh;
        auto h_att = rand_f32(size_t(tc.rows) * size_t(cols), 2.5f, 4001ULL + cols);
        auto h_qg = rand_f32(size_t(tc.rows) * size_t(2 * cols), 3.0f, 4002ULL + cols);
        h_att[0] = std::numeric_limits<float>::quiet_NaN();
        h_att[1] = std::numeric_limits<float>::infinity();
        std::fill(h_att.begin() + cols, h_att.begin() + 2 * cols, 0.0f);

        DevBuf d_att(h_att.size() * 4), d_qg(h_qg.size() * 4),
               d_i8(size_t(tc.rows) * size_t(cols)), d_s(size_t(tc.rows) * 4);
        d_att.upload(h_att.data(), h_att.size() * 4);
        d_qg.upload(h_qg.data(), h_qg.size() * 4);

        const float* d_qg_gate = static_cast<const float*>(d_qg.ptr) + tc.hd;
        expect(md::direct_i8_mul_sigmoid_to_i8_raw(
                   static_cast<const float*>(d_att.ptr), d_qg_gate,
                   d_i8.ptr, d_s.ptr, tc.hd, tc.nh, tc.rows, st),
               "direct_i8_mul_sigmoid_to_i8_raw failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d2 raw");

        std::vector<int8_t> got_i8(size_t(tc.rows) * size_t(cols));
        std::vector<float> got_s(size_t(tc.rows));
        d_i8.download(got_i8.data(), got_i8.size());
        d_s.download(got_s.data(), got_s.size() * 4);

        int max_lsb = 0;
        std::vector<float> ref_deq(got_i8.size()), got_deq(got_i8.size());
        for (int r = 0; r < tc.rows; ++r) {
            std::vector<float> row_f(cols);
            for (int h = 0; h < tc.nh; ++h) {
                for (int d = 0; d < tc.hd; ++d) {
                    const float a = h_att[size_t(r) * cols + size_t(h) * tc.hd + d];
                    const float g = h_qg[size_t(r) * (2 * cols) + size_t(h) * (2 * tc.hd) + tc.hd + d];
                    const float v = a / (1.0f + std::exp(-g));
                    row_f[size_t(h) * tc.hd + d] = std::isfinite(v) ? v : 0.0f;
                }
            }
            std::vector<int8_t> ref_i8(cols);
            float ref_s = 0.0f;
            quant_row_cpu(row_f.data(), cols, ref_i8.data(), ref_s);
            expect(std::isfinite(got_s[r]), "non-finite QSA scale");
            for (int k = 0; k < cols; ++k) {
                max_lsb = std::max(max_lsb, std::abs(int(got_i8[size_t(r) * cols + k]) - int(ref_i8[k])));
                ref_deq[size_t(r) * cols + k] = float(ref_i8[k]) * ref_s;
                got_deq[size_t(r) * cols + k] = float(got_i8[size_t(r) * cols + k]) * got_s[r];
            }
        }
        const Metric m = compare_f32(got_deq, ref_deq);
        expect(m.finite && max_lsb <= 1 && m.cos_sim >= 0.999999, "Sub-3d-2 QSA kernel parity failed");
    }

    // End-to-end metal_direct_i8_mul_sigmoid_wo vs mul_sigmoid + metal_dense_i8_mul_f32 + fail-closed checks.
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        const int hd = 256, nh = 16, cols = hd * nh, n_out = 2048, rows = 137;
        const auto h_att = rand_f32(size_t(rows) * size_t(cols), 1.2f, 4101ULL);
        const auto h_qg = rand_f32(size_t(rows) * size_t(2 * cols), 2.0f, 4102ULL);
        const auto wo = make_qmat(8, n_out, cols, 4103ULL, 0.2f);
        DevBuf d_att_got(h_att.size() * 4), d_att_ref(h_att.size() * 4), d_qg(h_qg.size() * 4),
               d_wo(wo.raw.size()), d_y_got(size_t(rows) * n_out * 4), d_y_ref(size_t(rows) * n_out * 4);
        d_att_got.upload(h_att.data(), h_att.size() * 4);
        d_att_ref.upload(h_att.data(), h_att.size() * 4);
        d_qg.upload(h_qg.data(), h_qg.size() * 4);
        d_wo.upload(wo.raw.data(), wo.raw.size());

        md::set_prefill_a10_for_test(1, 1, true);
        md::set_dense_i8_mode(2, true, 256, 512, -1);
        md::set_dense_i8_r256_opt_for_test(1);

        // Fail-closed: override=0 or scale!=1 or rows<128 must return false.
        p::set_metal_a10_direct_i8_prefill_for_test(0);
        expect(!p::metal_direct_i8_mul_sigmoid_wo(
                   static_cast<const float*>(d_att_got.ptr), static_cast<const float*>(d_qg.ptr) + hd,
                   hd, nh, rows, d_wo.ptr, 8, n_out, cols, 1.0f, static_cast<float*>(d_y_got.ptr), st),
               "QSA direct_i8 must return false when disabled");
        p::set_metal_a10_direct_i8_prefill_for_test(1);
        expect(!p::metal_direct_i8_mul_sigmoid_wo(
                   static_cast<const float*>(d_att_got.ptr), static_cast<const float*>(d_qg.ptr) + hd,
                   hd, nh, rows, d_wo.ptr, 8, n_out, cols, 0.5f, static_cast<float*>(d_y_got.ptr), st),
               "QSA direct_i8 must reject scale != 1.0f");
        expect(!p::metal_direct_i8_mul_sigmoid_wo(
                   static_cast<const float*>(d_att_got.ptr), static_cast<const float*>(d_qg.ptr) + hd,
                   hd, nh, 64, d_wo.ptr, 8, n_out, cols, 1.0f, static_cast<float*>(d_y_got.ptr), st),
               "QSA direct_i8 must reject rows < 128");

        expect(p::metal_direct_i8_mul_sigmoid_wo(
                   static_cast<const float*>(d_att_got.ptr), static_cast<const float*>(d_qg.ptr) + hd,
                   hd, nh, rows, d_wo.ptr, 8, n_out, cols, 1.0f, static_cast<float*>(d_y_got.ptr), st),
               "QSA direct_i8 E2E failed");
        p::mul_sigmoid(static_cast<float*>(d_att_ref.ptr), static_cast<const float*>(d_qg.ptr) + hd,
                       hd, rows * nh, 2 * hd, false, st);
        expect(md::metal_dense_i8_mul_f32(d_wo.ptr, 8, n_out, cols,
                                          static_cast<const float*>(d_att_ref.ptr), rows,
                                          static_cast<float*>(d_y_ref.ptr), st),
               "reference metal_dense_i8_mul_f32 failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d2 e2e");

        std::vector<float> y_got(size_t(rows) * n_out), y_ref(size_t(rows) * n_out), att_after(h_att.size());
        d_y_got.download(y_got.data(), y_got.size() * 4);
        d_y_ref.download(y_ref.data(), y_ref.size() * 4);
        d_att_got.download(att_after.data(), att_after.size() * 4);
        expect(att_after == h_att, "QSA direct_i8 must not mutate att input");
        const Metric m = compare_f32(y_got, y_ref);
        expect(m.finite && m.max_abs <= 1e-5 && m.cos_sim >= 0.999999, "QSA direct_i8 E2E parity failed");

        p::set_metal_a10_direct_i8_prefill_for_test(-1);
        md::set_dense_i8_r256_opt_for_test(-1);
        md::set_dense_i8_mode(-1, false, -1, -1, -1);
        md::set_prefill_a10_for_test(-1, -1, false);
    }
    std::printf("[PASS] Sub-3d-2 QSA mul_sigmoid_to_i8_row kernel + direct wo E2E\n");
}

void test_sub3d3_shexp_swiglu_direct_i8(strata::gpu::Stream st) {
    struct Case { int cols; int rows; float limit; };
    const Case cases[] = {
        {512,  139, 7.0f},                                 // Qwen4 ShExp fast 0-barrier path, clamped
        {512,  139, std::numeric_limits<float>::infinity()}, // unclamped
        {2048, 73,  7.0f},                                 // 1-pass TG path
        {4608, 41,  7.0f},                                 // 2-pass > 4096 path
    };
    for (const auto& tc : cases) {
        auto h_g = rand_f32(size_t(tc.rows) * size_t(tc.cols), 10.0f, 5001ULL + tc.cols);
        auto h_u = rand_f32(size_t(tc.rows) * size_t(tc.cols), 10.0f, 5002ULL + tc.cols);
        h_g[0] = std::numeric_limits<float>::quiet_NaN();
        h_u[1] = std::numeric_limits<float>::infinity();
        std::fill(h_g.begin() + tc.cols, h_g.begin() + 2 * tc.cols, 0.0f);

        DevBuf d_g(h_g.size() * 4), d_u(h_u.size() * 4),
               d_i8(size_t(tc.rows) * size_t(tc.cols)), d_s(size_t(tc.rows) * 4);
        d_g.upload(h_g.data(), h_g.size() * 4);
        d_u.upload(h_u.data(), h_u.size() * 4);

        expect(md::direct_i8_swiglu_clamp_to_i8_raw(
                   static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                   d_i8.ptr, d_s.ptr, tc.cols, tc.rows, tc.limit, st),
               "direct_i8_swiglu_clamp_to_i8_raw failed");
        ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d3 raw");

        std::vector<int8_t> got_i8(size_t(tc.rows) * size_t(tc.cols));
        std::vector<float> got_s(size_t(tc.rows));
        d_i8.download(got_i8.data(), got_i8.size());
        d_s.download(got_s.data(), got_s.size() * 4);

        const bool do_clamp = std::isfinite(tc.limit) && tc.limit > 0.0f;
        int max_lsb = 0;
        std::vector<float> ref_deq(got_i8.size()), got_deq(got_i8.size());
        for (int r = 0; r < tc.rows; ++r) {
            std::vector<float> row_f(tc.cols);
            for (int k = 0; k < tc.cols; ++k) {
                float gv = h_g[size_t(r) * tc.cols + k];
                float uv = h_u[size_t(r) * tc.cols + k];
                if (!std::isfinite(gv) || !std::isfinite(uv)) {
                    row_f[k] = 0.0f;
                    continue;
                }
                if (do_clamp) {
                    gv = std::min(gv, tc.limit);
                    uv = std::clamp(uv, -tc.limit, tc.limit);
                }
                const float v = (gv / (1.0f + std::exp(-gv))) * uv;
                row_f[k] = std::isfinite(v) ? v : 0.0f;
            }
            std::vector<int8_t> ref_i8(tc.cols);
            float ref_s = 0.0f;
            quant_row_cpu(row_f.data(), tc.cols, ref_i8.data(), ref_s);
            expect(std::isfinite(got_s[r]), "non-finite ShExp scale");
            for (int k = 0; k < tc.cols; ++k) {
                max_lsb = std::max(max_lsb, std::abs(int(got_i8[size_t(r) * tc.cols + k]) - int(ref_i8[k])));
                ref_deq[size_t(r) * tc.cols + k] = float(ref_i8[k]) * ref_s;
                got_deq[size_t(r) * tc.cols + k] = float(got_i8[size_t(r) * tc.cols + k]) * got_s[r];
            }
        }
        const Metric m = compare_f32(got_deq, ref_deq);
        expect(m.finite && max_lsb <= 1 && m.cos_sim >= 0.999999, "Sub-3d-3 ShExp kernel parity failed");
    }

    // End-to-end metal_direct_i8_swiglu_down vs swiglu_clamp_half + Mmq::mul + fail-closed checks.
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        const int n_ff = 512, n_out = 2048, rows = 139;
        const auto h_g = rand_f32(size_t(rows) * size_t(n_ff), 2.5f, 5101ULL);
        const auto h_u = rand_f32(size_t(rows) * size_t(n_ff), 2.5f, 5102ULL);
        const auto wd = make_qmat(8, n_out, n_ff, 5103ULL, 0.2f);
        DevBuf d_g(h_g.size() * 4), d_u(h_u.size() * 4), d_w(wd.raw.size()),
               d_xh(size_t(rows) * size_t(n_ff) * 2),
               d_y_got(size_t(rows) * n_out * 4), d_y_ref(size_t(rows) * n_out * 4);
        d_g.upload(h_g.data(), h_g.size() * 4);
        d_u.upload(h_u.data(), h_u.size() * 4);
        d_w.upload(wd.raw.data(), wd.raw.size());

        md::set_prefill_a10_for_test(1, 1, true);
        md::set_dense_i8_mode(2, true, 256, 512, -1);

        p::set_metal_a10_direct_i8_prefill_for_test(0);
        expect(!p::metal_direct_i8_swiglu_down(
                   static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                   n_ff, rows, 7.0f, d_w.ptr, 8, n_out, n_ff, 1.0f, static_cast<float*>(d_y_got.ptr), st),
               "ShExp direct_i8 must return false when disabled");
        p::set_metal_a10_direct_i8_prefill_for_test(1);
        expect(!p::metal_direct_i8_swiglu_down(
                   static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                   n_ff, rows, 7.0f, d_w.ptr, 8, n_out, n_ff, 2.0f, static_cast<float*>(d_y_got.ptr), st),
               "ShExp direct_i8 must reject scale != 1.0f");

        for (float lim : {7.0f, std::numeric_limits<float>::infinity()}) {
            expect(p::metal_direct_i8_swiglu_down(
                       static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                       n_ff, rows, lim, d_w.ptr, 8, n_out, n_ff, 1.0f, static_cast<float*>(d_y_got.ptr), st),
                   "ShExp direct_i8 E2E failed");
            p::swiglu_clamp_half(static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                                 d_xh.ptr, rows * n_ff, lim, st);
            p::Mmq mmq;
            mmq.mul(d_w.ptr, 8, n_out, n_ff, 0, 1, d_xh.ptr, nullptr, nullptr, rows, rows,
                    static_cast<float*>(d_y_ref.ptr), n_out, st);
            ck_msg(strata::gpu::stream_synchronize(st), "sync sub3d3 e2e");

            std::vector<float> y_got(size_t(rows) * n_out), y_ref(size_t(rows) * n_out);
            d_y_got.download(y_got.data(), y_got.size() * 4);
            d_y_ref.download(y_ref.data(), y_ref.size() * 4);
            const Metric m = compare_f32(y_got, y_ref);
            expect(m.finite && m.cos_sim >= 0.9999, "ShExp direct_i8 E2E parity failed");
        }

        p::set_metal_a10_direct_i8_prefill_for_test(-1);
        md::set_dense_i8_mode(-1, false, -1, -1, -1);
        md::set_prefill_a10_for_test(-1, -1, false);
    }
    std::printf("[PASS] Sub-3d-3 ShExp swiglu_clamp_to_i8_row kernel + direct sh_down E2E\n");
}

void test_ffn_direct_i8_xcache_preserve_and_moe_reuse(strata::gpu::Stream st) {
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] FFN DenseI8XCache preserve + MoE reuse (requires Metal4Mpp)\n");
        return;
    }
    const int n = 640, n_embd = 2048, n_ff = 512, n_expert = 4, n_used = 2;
    const auto h_xn = rand_f32(size_t(n) * size_t(n_embd), 2.5f, 6101ULL);
    const auto wg = make_qmat(8, n_ff, n_embd, 6102ULL, 0.2f);
    const auto wu = make_qmat(8, n_ff, n_embd, 6103ULL, 0.2f);
    const auto wd = make_qmat(8, n_embd, n_ff, 6104ULL, 0.2f);
    DevBuf d_xn(h_xn.size() * 4), d_wg(wg.raw.size()), d_wu(wu.raw.size()), d_wd(wd.raw.size());
    DevBuf d_g(size_t(n) * n_ff * 4), d_u(size_t(n) * n_ff * 4), d_fo(size_t(n) * n_embd * 4);
    DevBuf d_g_ref(size_t(n) * n_ff * 4), d_u_ref(size_t(n) * n_ff * 4);
    d_xn.upload(h_xn.data(), h_xn.size() * 4);
    d_wg.upload(wg.raw.data(), wg.raw.size());
    d_wu.upload(wu.raw.data(), wu.raw.size());
    d_wd.upload(wd.raw.data(), wd.raw.size());

    // Build small MoE experts for E2E bit-exact check of DenseI8XCache borrow inside moe_mpp_a10_run_mode(4).
    const size_t gu_b = size_t(n_ff) * size_t(n_embd / 32) * 34u;
    const size_t d_b  = size_t(n_embd) * size_t(n_ff / 32) * 34u;
    const size_t up_off = (gu_b + 255u) & ~size_t(255u);
    const size_t down_off = (up_off + gu_b + 255u) & ~size_t(255u);
    const size_t exp_b = down_off + d_b;
    std::vector<std::unique_ptr<DevBuf>> exp_bufs;
    std::vector<const void*> h_table(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        auto eg = make_qmat(8, n_ff, n_embd, 6200ULL + e * 3u, 0.15f);
        auto eu = make_qmat(8, n_ff, n_embd, 6201ULL + e * 3u, 0.15f);
        auto ed = make_qmat(8, n_embd, n_ff, 6202ULL + e * 3u, 0.15f);
        std::vector<uint8_t> blob(exp_b, 0);
        std::memcpy(blob.data(), eg.raw.data(), eg.raw.size());
        std::memcpy(blob.data() + up_off, eu.raw.data(), eu.raw.size());
        std::memcpy(blob.data() + down_off, ed.raw.data(), ed.raw.size());
        exp_bufs.push_back(std::make_unique<DevBuf>(exp_b));
        exp_bufs.back()->upload(blob.data(), blob.size());
        h_table[e] = exp_bufs.back()->ptr;
    }
    DevBuf d_table(size_t(n_expert) * sizeof(void*));
    d_table.upload(h_table.data(), size_t(n_expert) * sizeof(void*));
    ck_msg(strata::gpu::metal::register_indirect(d_table.ptr, h_table.data(), size_t(n_expert)), "reg indirect ffn");
    std::vector<int32_t> h_ids(size_t(n) * n_used);
    std::vector<float> h_wts(size_t(n) * n_used);
    uint64_t rng = 6301ULL;
    for (int t = 0; t < n; ++t) {
        int e0 = int(splitmix64(rng) % uint64_t(n_expert));
        int e1 = (e0 + 1 + int(splitmix64(rng) % uint64_t(n_expert - 1))) % n_expert;
        h_ids[t * 2 + 0] = e0;
        h_ids[t * 2 + 1] = e1;
        h_wts[t * 2 + 0] = 0.6f;
        h_wts[t * 2 + 1] = 0.4f;
    }
    DevBuf d_ids(h_ids.size() * 4), d_wts(h_wts.size() * 4);
    DevBuf d_moe_ref(size_t(n) * n_embd * 4), d_moe_got(size_t(n) * n_embd * 4);
    d_ids.upload(h_ids.data(), h_ids.size() * 4);
    d_wts.upload(h_wts.data(), h_wts.size() * 4);

    md::set_prefill_a10_for_test(1, 1, true);
    md::set_dense_i8_mode(2, true, 256, 512, -1);
    md::set_moe_mpp_a10_i8_min_n_for_test(64);
    p::set_dense_i8_x_cache_enabled(true);

    // Reference legacy MoE output (direct_i8 off) + reference Mmq::mul for sh_gate/sh_up.
    p::set_metal_a10_direct_i8_prefill_for_test(0);
    expect(!p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                            static_cast<const float*>(d_xn.ptr), n,
                                            static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 must return false when disabled");
    expect(md::moe_mpp_a10_run_mode(4, static_cast<const void* const*>(d_table.ptr), 8, 8, up_off, down_off,
                                    n_expert, n_used, n_embd, n_ff, n, 7.0f,
                                    static_cast<const float*>(d_xn.ptr), static_cast<const int32_t*>(d_ids.ptr),
                                    static_cast<const float*>(d_wts.ptr), static_cast<float*>(d_moe_ref.ptr),
                                    st, nullptr, false, false, false, false),
           "legacy moe_mpp_a10 mode 4 failed");
    DevBuf d_xh(size_t(n) * n_embd * 2);
    p::Mmq::quantize(static_cast<const float*>(d_xn.ptr), nullptr, d_xh.ptr, 8, n_embd, n_embd, n, st);
    p::Mmq mmq;
    mmq.mul(d_wg.ptr, 8, n_ff, n_embd, 0, 1, d_xh.ptr, nullptr, nullptr, n, n, static_cast<float*>(d_g_ref.ptr), n_ff, st);
    mmq.mul(d_wu.ptr, 8, n_ff, n_embd, 0, 1, d_xh.ptr, nullptr, nullptr, n, n, static_cast<float*>(d_u_ref.ptr), n_ff, st);
    ck_msg(strata::gpu::stream_synchronize(st), "sync ffn ref");

    // Test 1: sh_gate+sh_up direct F32 -> sh_down direct_x preserves DenseI8XCache -> explicit borrow succeeds ONCE!
    p::set_metal_a10_direct_i8_prefill_for_test(1);
    const uint64_t hits_before = md::dense_i8_x_cache_hits();
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 failed");
    expect(md::dense_i8_x_cache_hits() > hits_before, "sh_up must hit DenseI8XCache from sh_gate");
    expect(p::metal_direct_i8_swiglu_down(static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                                          n_ff, n, 7.0f, d_wd.ptr, 8, n_embd, n_ff, 1.0f,
                                          static_cast<float*>(d_fo.ptr), st),
           "sh_down direct_i8 failed");

    const void* bx_i8 = nullptr;
    const void* bx_s = nullptr;
    md::DqStoreLease b_lease;
    expect(md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                  bx_i8, bx_s, b_lease),
           "DenseI8XCache src_f32 must be preserved across sh_down direct_x");
    expect(bx_i8 != nullptr && bx_s != nullptr && b_lease.leased, "borrowed pointers/lease invalid");
    // Verify one-shot consume prevents stale reuse on second borrow!
    const void* bx2_i8 = nullptr;
    const void* bx2_s = nullptr;
    md::DqStoreLease b_lease2;
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "second borrow on same src_f32 must fail (one-shot consume)");
    ck_msg(strata::gpu::stream_synchronize(st), "sync ffn borrow");
    // Verify borrowed (x_i8, xs) is 0-LSB bit-exact with CPU reference quantization of h_xn!
    std::vector<int8_t> got_xi8(static_cast<size_t>(n) * static_cast<size_t>(n_embd));
    std::vector<float> got_xs(static_cast<size_t>(n));
    ck_msg(strata::gpu::memcpy_sync(got_xi8.data(), bx_i8, got_xi8.size(), strata::gpu::kDeviceToHost), "d2h bx_i8");
    ck_msg(strata::gpu::memcpy_sync(got_xs.data(), bx_s, got_xs.size() * 4, strata::gpu::kDeviceToHost), "d2h bx_s");
    b_lease.reset();
    std::vector<int8_t> ref_row(static_cast<size_t>(n_embd));
    for (int r = 0; r < n; ++r) {
        float ref_s = 0.0f;
        quant_row_cpu(h_xn.data() + size_t(r) * n_embd, n_embd, ref_row.data(), ref_s);
        expect(got_xs[r] == ref_s, "borrowed xs mismatch");
        for (int k = 0; k < n_embd; ++k) {
            expect(got_xi8[size_t(r) * n_embd + k] == ref_row[k], "borrowed x_i8 not 0-LSB exact");
        }
    }
    std::vector<float> h_g(size_t(n) * n_ff), h_u(size_t(n) * n_ff);
    std::vector<float> h_g_ref(size_t(n) * n_ff), h_u_ref(size_t(n) * n_ff);
    d_g.download(h_g.data(), h_g.size() * 4);
    d_u.download(h_u.data(), h_u.size() * 4);
    d_g_ref.download(h_g_ref.data(), h_g_ref.size() * 4);
    d_u_ref.download(h_u_ref.data(), h_u_ref.size() * 4);
    expect(compare_f32(h_g, h_g_ref).cos_sim >= 0.9999 && compare_f32(h_u, h_u_ref).cos_sim >= 0.9999,
           "shexp_gu_f32 parity mismatch");

    // Test 2: Full FFN chain (shexp_gu_f32 -> sh_down -> moe_mpp_a10_run_mode(4) borrowing DenseI8XCache!)
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 pass 2 failed");
    expect(p::metal_direct_i8_swiglu_down(static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr),
                                          n_ff, n, 7.0f, d_wd.ptr, 8, n_embd, n_ff, 1.0f,
                                          static_cast<float*>(d_fo.ptr), st),
           "sh_down direct_i8 pass 2 failed");
    expect(md::moe_mpp_a10_run_mode(4, static_cast<const void* const*>(d_table.ptr), 8, 8, up_off, down_off,
                                    n_expert, n_used, n_embd, n_ff, n, 7.0f,
                                    static_cast<const float*>(d_xn.ptr), static_cast<const int32_t*>(d_ids.ptr),
                                    static_cast<const float*>(d_wts.ptr), static_cast<float*>(d_moe_got.ptr),
                                    st, nullptr, false, false, false, false),
           "moe_mpp_a10 mode 4 with borrowed DenseI8XCache failed");
    // Confirm moe_mpp_a10 consumed the src_f32 tag!
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "moe_mpp_a10 must have consumed DenseI8XCache src_f32");
    ck_msg(strata::gpu::stream_synchronize(st), "sync ffn moe got");
    std::vector<float> moe_ref(size_t(n) * n_embd), moe_got(size_t(n) * n_embd);
    d_moe_ref.download(moe_ref.data(), moe_ref.size() * 4);
    d_moe_got.download(moe_got.data(), moe_got.size() * 4);
    const Metric mm = compare_f32(moe_got, moe_ref);
    expect(mm.finite && mm.max_abs == 0.0, "MoE output with borrowed DenseI8XCache must be bit-exact");

    // Test 3: metal_dense_i8_mul_direct_x(..., preserve_f32_xcache=false) must invalidate xc.src_f32 (e.g. GDN/QSA wo).
    struct SwigluCtx { const float* g; const float* u; int n_ff; int rows; float lim; };
    SwigluCtx sctx{static_cast<const float*>(d_g.ptr), static_cast<const float*>(d_u.ptr), n_ff, n, 7.0f};
    auto ok_prod = [](void* ctx, void* x_i8, void* xs, size_t, size_t, void* stream) -> bool {
        const auto* c = static_cast<const SwigluCtx*>(ctx);
        return md::direct_i8_swiglu_clamp_to_i8_raw(c->g, c->u, x_i8, xs, c->n_ff, c->rows, c->lim, stream);
    };
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 pass 3 failed");
    expect(md::metal_dense_i8_mul_direct_x(d_wd.ptr, 8, n_embd, n_ff, n, static_cast<float*>(d_fo.ptr),
                                           st, ok_prod, &sctx, /*preserve_f32_xcache=*/false),
           "non-preserving direct_x failed");
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "direct_x with preserve_f32_xcache=false must invalidate xc.src_f32");

    // Test 4: failing producer_fn with !preserve_xc must invalidate xc.src_f32 BEFORE running (no stale alias).
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 pass 4 failed");
    bool fail_prod_called = false;
    auto fail_prod = [](void* ctx, void* x_i8, void* xs, size_t, size_t, void*) -> bool {
        *static_cast<bool*>(ctx) = (x_i8 != nullptr && xs != nullptr);
        return false;
    };
    expect(!md::metal_dense_i8_mul_direct_x(d_wd.ptr, 8, n_embd, n_ff, n, static_cast<float*>(d_fo.ptr),
                                            st, fail_prod, &fail_prod_called, /*preserve_f32_xcache=*/false),
           "failing producer_fn must return false");
    expect(fail_prod_called, "failing producer_fn must have been invoked");
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "failing producer_fn with !preserve_xc must leave xc.src_f32 invalidated");

    // Test 5: dense_i8_clear_prequant_for_x(xn) (called on gr_mpp_i8 write to out_mixed/xn) invalidates xc.src_f32.
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 pass 5 failed");
    md::dense_i8_clear_prequant_for_x(d_xn.ptr);
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "dense_i8_clear_prequant_for_x(xn) must invalidate xc.src_f32");

    // Test 6 & 7: prepare_pair_for_parallel and metal_dense_i8_mul_pair require apple10-ultra-96g+ wcache + 1pass_fuse.
    // Pin synthetic apple10-ultra-96g+ topology so these invalidation guards run deterministically on every Apple10 host.
    {
        struct UltraPairGuard {
            strata::gpu::Stream stream = nullptr;
            md::MetalHwTopo topo{};
            explicit UltraPairGuard(strata::gpu::Stream s) : stream(s) {
                topo.is_apple10 = true;
                topo.is_apple11 = false;
                topo.gpu_gen = 17;
                topo.gpu_cores = 64;
                topo.host_ram_bytes = uint64_t(256) << 30;
                md::set_hw_topo_override_for_test(&topo);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(0);
            }
            ~UltraPairGuard() {
                if (stream) {
                    (void) strata::gpu::stream_synchronize(stream);
                    md::metal_dense_i8_wcache_release_stream(stream);
                }
                md::set_metal_force_m3_override_for_test(-1);
                md::set_metal_autotune_override_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
            }
        } ultra_pair_guard(st);

        // Test 6: metal_dense_i8_prepare_pair_for_parallel miss after tagged src_f32 clears src_f32 (no stale resurrection).
        expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                               static_cast<const float*>(d_xn.ptr), n,
                                               static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
               "shexp_gu_f32 pass 6 failed");
        {
            p::DenseI8EpochScope par_ep(0x7000000000000001ULL);
            md::PreparedDenseI8Pair prep{};
            md::DqStoreLease prep_lease;
            expect(md::metal_dense_i8_prepare_pair_for_parallel(
                       d_wg.ptr, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                       d_xn.ptr, /*x_is_f32=*/true, /*total=*/256, st, prep, prep_lease),
                   "prepare_pair_for_parallel must succeed for m=256");
            prep_lease.reset();
        }
        expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                       bx2_i8, bx2_s, b_lease2),
               "prepare_pair_for_parallel miss must clear prior src_f32 (m=640)");
        expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), 256, n_embd, st,
                                                       bx2_i8, bx2_s, b_lease2),
               "prepare_pair_for_parallel writeback must not tag src_f32 (m=256)");

        // Test 7: metal_dense_i8_mul_pair(..., x_is_f32=true) must NOT populate xc.src_f32 (cross-model lin_pair safety).
        expect(md::metal_dense_i8_mul_pair(d_wg.ptr, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           d_xn.ptr, /*x_is_f32=*/true, /*total=*/256,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
               "metal_dense_i8_mul_pair must succeed for m=256");
        expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), 256, n_embd, st,
                                                       bx2_i8, bx2_s, b_lease2),
               "metal_dense_i8_mul_pair must never tag xc.src_f32");
    }

    // Test 8: rms_norm(..., y=xn) must invalidate any tagged xc.src_f32 == xn.
    std::vector<float> h_wn(static_cast<size_t>(n_embd), 1.0f);
    DevBuf d_wn(h_wn.size() * 4);
    d_wn.upload(h_wn.data(), h_wn.size() * 4);
    expect(p::metal_direct_i8_shexp_gu_f32(d_wg.ptr, 8, d_wu.ptr, 8, n_ff, n_ff, n_embd,
                                           static_cast<const float*>(d_xn.ptr), n,
                                           static_cast<float*>(d_g.ptr), static_cast<float*>(d_u.ptr), st),
           "shexp_gu_f32 pass 8 failed");
    p::rms_norm(static_cast<const float*>(d_fo.ptr), static_cast<const float*>(d_wn.ptr),
                static_cast<float*>(d_xn.ptr), n_embd, n, 1e-6f, st);
    expect(!md::metal_dense_i8_borrow_cached_x_f32(static_cast<const float*>(d_xn.ptr), n, n_embd, st,
                                                   bx2_i8, bx2_s, b_lease2),
           "rms_norm(..., y=xn) must invalidate xc.src_f32");
    ck_msg(strata::gpu::stream_synchronize(st), "sync ffn invalidation tests");

    p::set_metal_a10_direct_i8_prefill_for_test(-1);
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);
    md::set_dense_i8_mode(-1, false, -1, -1, -1);
    md::set_prefill_a10_for_test(-1, -1, false);
    std::printf("[PASS] FFN direct-F32 ShExp GU -> preserve DenseI8XCache across ShDown -> MoE 0-LSB borrow + invalidation E2E\n");
}

}  // namespace

int main() {
    test_hw_topo_gating();
    strata::gpu::metal::set_optimize(true);
    strata::gpu::Stream st = nullptr;
    ck_msg(strata::gpu::stream_create(&st), "stream_create");
    test_sub3c_gather_bit_exact(st);
    test_sub3d1_gdn_direct_i8(st);
    test_sub3d2_qsa_mul_sigmoid_direct_i8(st);
    test_sub3d3_shexp_swiglu_direct_i8(st);
    test_ffn_direct_i8_xcache_preserve_and_moe_reuse(st);
    ck_msg(strata::gpu::stream_destroy(st), "stream_destroy");
    std::printf("ALL direct_i8_a10_parity TESTS PASSED\n");
    return 0;
}
