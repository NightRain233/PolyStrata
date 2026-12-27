// metal/poly_tests/m41_prefill_parity.cpp - Policy, prep/repack/quant parity (runs on ALL Macs),
// and Apple11 Metal 4.1 hardware MXFP4 & native FP8 NAX GEMM parity, Mmq::mul / mm_gemm_ex E2E,
// Metal ICB Graph 3x replay, MTLBinaryArchive persistence, and optional --bench A-B-A harness.
#include "test_utils.hpp"
#include "../src/poly/gemm_swizzle.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/m41_prefill.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "../src/poly/quantized.hpp"
#include "mmq.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;

namespace {

constexpr const char* kAllM41NaxPipelines[] = {
    "poly_m41_gemm_f16_mxfp4_64_64_4",
    "poly_m41_gemm_f16_mxfp4_32_64_2",
    "poly_m41_gemm_fp8_swiz_64_64_2",
    "poly_m41_gemm_fp8_swiz_128_64_4",
};

constexpr uint32_t kAllM41NaxMinThreads[] = {128u, 64u, 64u, 128u};
static_assert(std::size(kAllM41NaxPipelines) == std::size(kAllM41NaxMinThreads));

constexpr float kMxfp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

float e8m0_to_f32_cpu(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : (uint32_t(e) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_uniform_sym(uint64_t& st) {
    const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
    const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
    return u0 + u1 - 1.0f;  // triangular in [-1, 1]
}

uint16_t float_to_f16(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_float(uint16_t bits) {
    _Float16 h{};
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_float(uint16_t bits) {
    const uint32_t u = uint32_t(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> make_llm_weights(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) v[i] = scale * rand_uniform_sym(st);
    return v;
}

std::vector<float> make_llm_activations(int m, int k_dim, float scale, float outlier_mult, uint64_t seed) {
    std::vector<float> v(size_t(m) * size_t(k_dim));
    uint64_t st = seed;
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < k_dim; ++c) {
            float val = scale * rand_uniform_sym(st);
            // Inject persistent LLM-like outlier channels (2% of columns)
            if (outlier_mult > 1.0f && (c % 64 == 7 || c % 64 == 37)) {
                val *= outlier_mult;
            }
            v[size_t(r) * size_t(k_dim) + size_t(c)] = val;
        }
    }
    return v;
}

struct QuantMatrix {
    int type = 0;
    int nr = 0;
    int nc = 0;
    std::vector<uint8_t> packed;
    std::vector<float> dwf;
};

QuantMatrix make_quant_matrix(int type, int nr, int nc, float scale, uint64_t seed) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const auto wf = make_llm_weights(size_t(nr) * size_t(nc), scale, seed);
    const size_t wb = k::native_mmvq_weight_bytes(type, nc, nr);
    std::vector<uint8_t> packed(wb);
    std::vector<float> imp(size_t(nc), 1.0f);
    ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, nr, nc, imp.data());
    std::vector<float> dwf(wf.size());
    ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), int64_t(dwf.size()));
    return {type, nr, nc, std::move(packed), std::move(dwf)};
}

// Low-RSS chunked quantization for large GPU-vs-GPU parity & benchmark matrices (avoids full FP32 host staging).
std::vector<uint8_t> make_quant_packed_only(int type, int nr, int nc, float scale, uint64_t seed) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const size_t row_b = k::native_mmvq_weight_bytes(type, nc, 1);
    std::vector<uint8_t> packed(row_b * size_t(nr));
    constexpr int kChunkRows = 256;
    std::vector<float> chunk(size_t(std::min(nr, kChunkRows)) * size_t(nc));
    std::vector<float> imp(size_t(nc), 1.0f);
    uint64_t st = seed;
    for (int r0 = 0; r0 < nr; r0 += kChunkRows) {
        const int rows = std::min(kChunkRows, nr - r0);
        const size_t elems = size_t(rows) * size_t(nc);
        for (size_t i = 0; i < elems; ++i) chunk[i] = scale * rand_uniform_sym(st);
        ggml_quantize_chunk(gt, chunk.data(), packed.data() + size_t(r0) * row_b, 0, rows, nc, imp.data());
    }
    return packed;
}

std::vector<float> cpu_ref_f32(const std::vector<float>& a_f32, const std::vector<float>& b_f32, int m, int n, int kk) {
    std::vector<float> ref(size_t(m) * size_t(n));
    for (int r = 0; r < m; ++r) {
        const float* ar = a_f32.data() + size_t(r) * size_t(kk);
        for (int f = 0; f < n; ++f) {
            const float* bf = b_f32.data() + size_t(f) * size_t(kk);
            double sum = 0.0;
            for (int i = 0; i < kk; ++i) sum += double(ar[i]) * double(bf[i]);
            ref[size_t(r) * size_t(n) + size_t(f)] = float(sum);
        }
    }
    return ref;
}

std::vector<float> round_to_f16_f32(const std::vector<float>& x) {
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = float(_Float16(x[i]));
    return out;
}

int check_rel_l2(const std::vector<float>& got, const std::vector<float>& ref,
                 const char* label, double max_rel_l2) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double nr = 0.0, nd = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            continue;
        }
        const double d = double(got[i]) - double(ref[i]);
        nr += double(ref[i]) * double(ref[i]);
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const bool ok = (non_finite == 0) && (rel_l2 < max_rel_l2);
    std::printf("%s %s: non_finite=%zu rel_l2=%.3e (tol=%.1e) max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, rel_l2, max_rel_l2, max_abs);
    return ok ? 0 : 1;
}

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::filesystem::path p) : path(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ~TempDirGuard() {
        md::set_pipeline_archive_dir_for_test("");
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// 1) Policy, Default-OFF, Apple11 fail-closed, and FP8 tile selector tests (runs on ALL Macs).
int test_policy_and_tile_selector(bool is_a11, g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const char* env_mx = std::getenv("STRATA_METAL_M41_MXFP4");
    const int env_fp8 = md::parse_optional_bool_env("STRATA_METAL_M41_FP8");
    const size_t alloc_before = g::metal::current_allocated_bytes();

    // Default-OFF verification
    if (!env_mx || !*env_mx) {
        expect(!md::metal_m41_mxfp4_flag_on(), "default MXFP4 flag_on() must be false");
        expect(!md::metal_m41_mxfp4_force_on(), "default MXFP4 force_on() must be false");
        expect(!md::metal_m41_mxfp4_enabled(), "default MXFP4 enabled() must be false");
        expect(!md::try_dispatch_m41_mxfp4_mul(nullptr, 128, 128, nullptr, 128, nullptr, s),
               "try_dispatch_m41_mxfp4_mul must return false when default OFF");
    }
    if (env_fp8 <= 0) {
        expect(!md::metal_m41_fp8_flag_on(), "default FP8 flag_on() must be false");
        expect(!md::metal_m41_fp8_enabled(), "default FP8 enabled() must be false");
        expect(!md::try_dispatch_m41_fp8_mul(nullptr, 12, 256, 256, nullptr, 256, nullptr, s),
               "try_dispatch_m41_fp8_mul must return false when default OFF");
        expect(!md::try_dispatch_m41_fp8_gemm(nullptr, nullptr, nullptr, 256, 256, 256, false, false, s),
               "try_dispatch_m41_fp8_gemm must return false when default OFF");
    }
    expect(g::metal::current_allocated_bytes() == alloc_before,
           "default OFF must allocate 0 extra GPU bytes");

    // hw_topo().is_apple11 must match metal_device_supports_apple11()
    expect(md::hw_topo().is_apple11 == is_a11, "hw_topo().is_apple11 must match metal_device_supports_apple11()");

    // Overrides & fail-closed checks
    md::metal_m41_mxfp4_set_override(0);
    md::metal_m41_fp8_set_override(0);
    expect(!md::metal_m41_mxfp4_flag_on() && !md::metal_m41_mxfp4_enabled(), "MXFP4 override(0) must be OFF");
    expect(!md::metal_m41_fp8_flag_on() && !md::metal_m41_fp8_enabled(), "FP8 override(0) must be OFF");

    md::metal_m41_mxfp4_set_override(1);
    expect(md::metal_m41_mxfp4_flag_on() && !md::metal_m41_mxfp4_force_on(), "MXFP4 override(1) flag=1 force=0");
    md::metal_m41_mxfp4_set_override(2);
    expect(md::metal_m41_mxfp4_flag_on() && md::metal_m41_mxfp4_force_on(), "MXFP4 override(2) flag=1 force=1");
    md::metal_m41_fp8_set_override(1);
    expect(md::metal_m41_fp8_flag_on(), "FP8 override(1) flag=1");

    if (!is_a11) {
        std::string err;
        auto* pso = md::pipeline_msl41("poly_m41_prefill", md::m41_prefill_nax_source().c_str(),
                                       "poly_m41_gemm_fp8_swiz_64_64_2", err);
        expect(pso == nullptr && !err.empty(), "pipeline_msl41 must fail closed on non-Apple11");
        expect(!md::metal_m41_mxfp4_enabled(), "MXFP4 must fail closed on non-Apple11");
        expect(!md::metal_m41_fp8_enabled(), "FP8 must fail closed on non-Apple11");

        // Even with fake hw_topo is_apple11=true, hardware gate in pipeline_msl41 fails closed cleanly.
        md::MetalHwTopo fake_a11 = md::hw_topo();
        fake_a11.is_apple11 = true;
        md::set_hw_topo_override_for_test(&fake_a11);
        expect(!md::metal_m41_mxfp4_enabled(), "MXFP4 must fail closed even with fake topo on non-Apple11");
        expect(!md::metal_m41_fp8_enabled(), "FP8 must fail closed even with fake topo on non-Apple11");
        md::set_hw_topo_override_for_test(nullptr);

        expect(!md::try_dispatch_m41_mxfp4_mul(nullptr, 128, 128, nullptr, 128, nullptr, s),
               "non-Apple11 try_dispatch_m41_mxfp4_mul must return false");
        expect(!md::try_dispatch_m41_fp8_mul(nullptr, 12, 256, 256, nullptr, 256, nullptr, s),
               "non-Apple11 try_dispatch_m41_fp8_mul must return false");
        expect(!md::try_dispatch_m41_fp8_gemm(nullptr, nullptr, nullptr, 256, 256, 256, false, false, s),
               "non-Apple11 try_dispatch_m41_fp8_gemm must return false");
        expect(g::metal::current_allocated_bytes() == alloc_before,
               "non-Apple11 fail-closed must allocate 0 GPU bytes");
    } else {
        expect(md::metal_m41_mxfp4_enabled(), "Apple11 MXFP4 override(2) must be enabled");
        expect(md::metal_m41_fp8_enabled(), "Apple11 FP8 override(1) must be enabled");

        // Fake non-Apple11 topo fails closed
        md::MetalHwTopo fake_a10 = md::hw_topo();
        fake_a10.is_apple11 = false;
        md::set_hw_topo_override_for_test(&fake_a10);
        expect(!md::metal_m41_mxfp4_enabled(), "fake non-Apple11 topo must disable MXFP4");
        expect(!md::metal_m41_fp8_enabled(), "fake non-Apple11 topo must disable FP8");
        md::set_hw_topo_override_for_test(nullptr);
    }

    // STRATA_METAL_MM_BACKEND=m3 (override 1) and scalar (override 0) must disable both M41 paths
    md::set_mm_backend_for_test(1);
    expect(!md::mm_backend_is_m4(), "mm_backend override(1=M3) must report mm_backend_is_m4()==false");
    expect(!md::metal_m41_mxfp4_enabled(), "MM backend M3 must disable MXFP4");
    expect(!md::metal_m41_fp8_enabled(), "MM backend M3 must disable FP8");
    md::set_mm_backend_for_test(0);
    expect(!md::mm_backend_is_m4(), "mm_backend override(0=scalar) must report mm_backend_is_m4()==false");
    expect(!md::metal_m41_mxfp4_enabled(), "MM backend scalar must disable MXFP4");
    expect(!md::metal_m41_fp8_enabled(), "MM backend scalar must disable FP8");
    md::set_mm_backend_for_test(-1);

    // optimize(false) fails closed on all hardware
    g::metal::set_optimize(false);
    expect(!md::metal_m41_mxfp4_enabled(), "optimize=false must disable MXFP4");
    expect(!md::metal_m41_fp8_enabled(), "optimize=false must disable FP8");
    g::metal::set_optimize(true);

    // Shape, excluded-type, and pointer-alignment guards (must reject before touching memory)
    alignas(16) uint8_t aligned_buf[32]{};
    const void* aligned_ptr = aligned_buf;
    const void* mis2_ptr = aligned_buf + 2;
    void* mis8_ptr = aligned_buf + 8;
    void* mis1_ptr = aligned_buf + 1;
    float dummy_y = 0.0f;

    md::metal_m41_mxfp4_set_override(1);
    expect(!md::try_dispatch_m41_mxfp4_mul(aligned_ptr, 64, 64, aligned_ptr, 96, &dummy_y, s),
           "MXFP4 mode=1 total=96 (< 128) rejected");
    md::metal_m41_mxfp4_set_override(2);
    expect(!md::try_dispatch_m41_mxfp4_mul(aligned_ptr, 32, 64, aligned_ptr, 128, &dummy_y, s), "MXFP4 nr < 64 rejected");
    expect(!md::try_dispatch_m41_mxfp4_mul(aligned_ptr, 64, 64, aligned_ptr, 32, &dummy_y, s), "MXFP4 force total < 64 rejected");
    expect(!md::try_dispatch_m41_mxfp4_mul(aligned_ptr, 64, 48, aligned_ptr, 64, &dummy_y, s), "MXFP4 nc%32 != 0 rejected");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 40, 256, 256, aligned_ptr, 256, &dummy_y, s), "FP8 NVFP4(40) excluded");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 0, 256, 256, aligned_ptr, 256, &dummy_y, s), "FP8 F32(0) excluded");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 12, 64, 256, aligned_ptr, 256, &dummy_y, s), "FP8 nr < 128 rejected");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 12, 256, 128, aligned_ptr, 256, &dummy_y, s), "FP8 nc < 256 rejected");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 12, 256, 256, aligned_ptr, 64, &dummy_y, s), "FP8 total < 128 rejected");
    expect(!md::try_dispatch_m41_fp8_mul(aligned_ptr, 12, 256, 256, mis2_ptr, 256, &dummy_y, s), "FP8 mul misaligned x rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(aligned_ptr, aligned_ptr, &dummy_y, 64, 256, 256, false, false, s), "FP8 gemm m < 128 rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(aligned_ptr, aligned_ptr, &dummy_y, 256, 64, 256, false, false, s), "FP8 gemm n < 128 rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(aligned_ptr, aligned_ptr, &dummy_y, 256, 256, 192, false, false, s), "FP8 gemm k < 256 rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(aligned_ptr, aligned_ptr, &dummy_y, 256, 256, 300, false, false, s), "FP8 gemm k%64 != 0 rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(mis2_ptr, aligned_ptr, &dummy_y, 256, 256, 256, false, false, s), "FP8 gemm misaligned a rejected");
    expect(!md::try_dispatch_m41_fp8_gemm(aligned_ptr, mis2_ptr, &dummy_y, 256, 256, 256, false, false, s), "FP8 gemm misaligned b rejected");
    expect(!md::m41_dq_quant_to_fp8_a16(aligned_ptr, 12, 32, 256, mis8_ptr, s), "dq_quant_to_fp8 misaligned dst rejected");
    {
        bool threw = false;
        try { md::m41_repack_mxfp4_ggml_to_planar_gpu(aligned_ptr, mis8_ptr, aligned_buf, 32, 1, s); }
        catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "repack_mxfp4 misaligned dst_data must throw invalid_argument");
    }
    {
        bool threw_src = false, threw_dst = false;
        try { md::m41_quantize_half_to_fp8_a16(mis2_ptr, aligned_buf, 16, false, s); }
        catch (const std::invalid_argument&) { threw_src = true; }
        try { md::m41_quantize_bf16_to_fp8_a16(aligned_ptr, mis1_ptr, 16, false, s); }
        catch (const std::invalid_argument&) { threw_dst = true; }
        expect(threw_src && threw_dst, "elem_to_fp8 misaligned src/dst must throw invalid_argument");
    }

    md::metal_m41_mxfp4_set_override(-1);
    md::metal_m41_fp8_set_override(-1);

    // Tile selector unit tests across shapes and overrides
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Auto);
    auto check_tile = [&](int m, int n, int kk, int cores, int tm, int tn, int sg, const char* tag) {
        const auto ch = md::pick_m41_fp8_tile(m, n, kk, cores);
        if (ch.tm != tm || ch.tn != tn || ch.sg != sg || ch.group_m != 8) {
            std::printf("FAIL pick_m41_fp8_tile %s: got (%d,%d,%d,G=%d) want (%d,%d,%d,G=8)\n",
                        tag, ch.tm, ch.tn, ch.sg, ch.group_m, tm, tn, sg);
            ++bad;
        }
    };
    for (int cores : {12, 20, 64}) {
        check_tile(512, 8192, 2048, cores, 64, 64, 2, "512_gate");
        check_tile(1024, 8192, 2048, cores, 64, 64, 2, "1024_gate");
        check_tile(2048, 512, 2048, cores, 64, 64, 2, "2048x512");
        check_tile(2048, 2048, 2048, cores, 128, 64, 4, "2048_sq");
        check_tile(4096, 4096, 4096, cores, 128, 64, 4, "4096_sq");
    }
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Tile64x64Sg2);
    check_tile(4096, 4096, 4096, 12, 64, 64, 2, "override_64x64_sg2");
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Tile128x64Sg4);
    check_tile(512, 512, 512, 12, 128, 64, 4, "override_128x64_sg4");
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Auto);

    if (bad == 0) {
        std::printf("PASS policy & tile selector checks (is_apple11=%d)\n", is_a11 ? 1 : 0);
    }
    return bad;
}

// 2) CPU vs GPU MXFP4 GGML -> Apple11 planar repack bit-exact parity + GGML value check (ALL Macs).
int test_mxfp4_repack_parity(g::Stream s) {
    int bad = 0;
    struct Shape { int n, k; const char* tag; };
    const Shape shapes[] = {
        {17,  32,   "17x32(odd)"},
        {17,  96,   "17x96(odd)"},
        {128, 96,   "128x96"},
        {128, 1024, "128x1024"},
        {512, 1024, "512x1024"},
    };
    for (const auto& sh : shapes) {
        const uint64_t seed = 0x3100ULL + uint64_t(sh.n) * 37ULL + uint64_t(sh.k);
        auto qm = make_quant_matrix(39, sh.n, sh.k, 0.4f, seed);
        const size_t data_bytes = size_t(sh.n) * size_t(sh.k / 2);
        const size_t scale_bytes = size_t(sh.n) * size_t(sh.k / 32);

        std::vector<uint8_t> cpu_data(data_bytes, 0xCC);
        std::vector<uint8_t> cpu_scales(scale_bytes, 0xCC);
        md::repack_mxfp4_ggml_to_a11_cpu(qm.packed.data(), cpu_data.data(), cpu_scales.data(), sh.k, sh.n);

        Buffer d_src(qm.packed.size());
        Buffer d_data(data_bytes);
        Buffer d_scales(scale_bytes);
        d_src.put(qm.packed.data(), qm.packed.size());
        ck(g::memset_async(d_data.ptr, 0xAA, data_bytes, s));
        ck(g::memset_async(d_scales.ptr, 0xAA, scale_bytes, s));
        md::m41_repack_mxfp4_ggml_to_planar_gpu(d_src.ptr, d_data.ptr, d_scales.ptr, sh.k, sh.n, s);
        ck(g::stream_synchronize(s));

        auto gpu_data = d_data.read<uint8_t>(data_bytes);
        auto gpu_scales = d_scales.read<uint8_t>(scale_bytes);
        const bool data_eq = (std::memcmp(cpu_data.data(), gpu_data.data(), data_bytes) == 0);
        const bool scale_eq = (std::memcmp(cpu_scales.data(), gpu_scales.data(), scale_bytes) == 0);

        // Unpack planar lo_first nibbles + UE8M0 scales and verify exact equality with GGML dequant.
        size_t val_diffs = 0;
        const int n_kb = sh.k / 32;
        for (int r = 0; r < sh.n; ++r) {
            for (int kb = 0; kb < n_kb; ++kb) {
                const float sc = e8m0_to_f32_cpu(gpu_scales[size_t(r) * size_t(n_kb) + size_t(kb)]);
                const uint8_t* blk_data = gpu_data.data() + size_t(r) * size_t(sh.k / 2) + size_t(kb) * 16u;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = blk_data[j];
                    const float v0 = sc * kMxfp4Lut[b & 0x0Fu];
                    const float v1 = sc * kMxfp4Lut[b >> 4];
                    const size_t idx0 = size_t(r) * size_t(sh.k) + size_t(kb) * 32u + size_t(2 * j);
                    const float ref0 = qm.dwf[idx0];
                    const float ref1 = qm.dwf[idx0 + 1];
                    if (std::fabs(v0 - ref0) > 1e-6f || std::fabs(v1 - ref1) > 1e-6f) ++val_diffs;
                }
            }
        }
        const bool ok = data_eq && scale_eq && (val_diffs == 0);
        std::printf("%s repack_mxfp4 %s: data_memcmp=%d scales_memcmp=%d ggml_val_diffs=%zu\n",
                    ok ? "PASS" : "FAIL", sh.tag, data_eq ? 0 : 1, scale_eq ? 0 : 1, val_diffs);
        if (!ok) ++bad;
    }
    return bad;
}

// 3) GPU FP8 E4M3FN quantizer parity (half, bf16, and GGML quants) on ALL Macs.
int test_fp8_quantizers_parity(g::Stream s) {
    int bad = 0;

    // 3a) Special boundary + random values for half_to_fp8_a16[_w] and bf16_to_fp8_a16[_w]
    {
        const float specials[] = {
            0.0f, -0.0f, 1e-6f, -1e-6f, 0.0005f, 0.001953125f, 0.0146484375f, 0.015625f,
            0.03125f, 0.1f, -0.1f, 0.25f, 1.0f, -1.0f, 1.0625f, 1.1875f, 1.9375f,
            16.0f, -16.0f, 28.0f, -28.0f, 30.0f, 448.0f, -448.0f, 500.0f, -500.0f,
            7168.0f, -7168.0f, 10000.0f, -10000.0f,
            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()
        };
        const size_t n_total = 4099;  // non-multiple of 4 to test tail path too!
        std::vector<uint16_t> h_f16(n_total), h_bf16(n_total);
        uint64_t st = 0x4200ULL;
        for (size_t i = 0; i < n_total; ++i) {
            float v = (i < std::size(specials)) ? specials[i] : (60.0f * rand_uniform_sym(st));
            if (i >= std::size(specials) && (i % 17 == 0)) v *= 0.001f;
            h_f16[i] = float_to_f16(v);
            h_bf16[i] = float_to_bf16(v);
        }

        Buffer d_f16(n_total * 2), d_bf16(n_total * 2), d_out(n_total);
        d_f16.put(h_f16.data(), n_total * 2);
        d_bf16.put(h_bf16.data(), n_total * 2);

        auto run_elem_case = [&](bool is_bf16, bool is_weight, const char* tag) {
            ck(g::memset_async(d_out.ptr, 0xFF, n_total, s));
            if (is_bf16) md::m41_quantize_bf16_to_fp8_a16(d_bf16.ptr, d_out.ptr, int64_t(n_total), is_weight, s);
            else         md::m41_quantize_half_to_fp8_a16(d_f16.ptr, d_out.ptr, int64_t(n_total), is_weight, s);
            ck(g::stream_synchronize(s));
            auto got = d_out.read<uint8_t>(n_total);
            const float mul = is_weight ? md::kM41Fp8Alpha : md::kM41Fp8InvAlpha;
            size_t mismatches = 0, nan_codes = 0;
            for (size_t i = 0; i < n_total; ++i) {
                if ((got[i] & 0x7Fu) == 0x7Fu) ++nan_codes;
                const float x = is_bf16 ? bf16_to_float(h_bf16[i]) : f16_to_float(h_f16[i]);
                const uint8_t want = md::m41_f32_to_fp8_e4m3_cpu(x * mul);
                if (got[i] != want) ++mismatches;
            }
            const bool ok = (mismatches == 0 && nan_codes == 0);
            std::printf("%s %s: mismatches=%zu nan_codes=%zu (n=%zu)\n",
                        ok ? "PASS" : "FAIL", tag, mismatches, nan_codes, n_total);
            if (!ok) ++bad;
        };

        run_elem_case(false, false, "half_to_fp8_a16(x/16)");
        run_elem_case(false, true,  "half_to_fp8_w_a16(w*16)");
        run_elem_case(true,  false, "bf16_to_fp8_a16(x/16)");
        run_elem_case(true,  true,  "bf16_to_fp8_w_a16(w*16)");
    }

    // 3b) GGML quant -> FP8 a16 kernels for all 8 instantiated types
    {
        struct QCase { int type; const char* name; };
        const QCase qcases[] = {
            {12, "q4_K"}, {13, "q5_K"}, {14, "q6_K"}, {8, "q8_0"},
            {39, "mxfp4"}, {18, "iq3_xxs"}, {21, "iq3_s"}, {23, "iq4_xs"},
        };
        const int nr = 37, nc = 512;
        for (const auto& qc : qcases) {
            auto qm = make_quant_matrix(qc.type, nr, nc, 0.25f, 0x4300ULL + uint64_t(qc.type));
            Buffer d_w(qm.packed.size());
            Buffer d_fp8(size_t(nr) * size_t(nc));
            d_w.put(qm.packed.data(), qm.packed.size());
            ck(g::memset_async(d_fp8.ptr, 0xFF, size_t(nr) * size_t(nc), s));
            if (!md::m41_dq_quant_to_fp8_a16(d_w.ptr, qc.type, nr, nc, d_fp8.ptr, s)) {
                std::printf("FAIL dq_fp8_a16_%s: returned false\n", qc.name);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_fp8.read<uint8_t>(size_t(nr) * size_t(nc));

            size_t nan_codes = 0, exact = 0, gt1_lsb = 0;
            double nr_acc = 0.0, nd_acc = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                if ((got[i] & 0x7Fu) == 0x7Fu) ++nan_codes;
                const uint8_t want = md::m41_f32_to_fp8_e4m3_cpu(qm.dwf[i] * md::kM41Fp8Alpha);
                if (got[i] == want) {
                    ++exact;
                } else {
                    const int g_mag = int(got[i] & 0x7Fu);
                    const int w_mag = int(want & 0x7Fu);
                    const bool same_sign = ((got[i] & 0x80u) == (want & 0x80u)) || (g_mag == 0 && w_mag == 0);
                    if (!same_sign || std::abs(g_mag - w_mag) > 1) ++gt1_lsb;
                }
                const double gf = double(md::m41_fp8_e4m3_to_f32_cpu(got[i]));
                const double wf = double(md::m41_fp8_e4m3_to_f32_cpu(want));
                nr_acc += wf * wf;
                nd_acc += (gf - wf) * (gf - wf);
            }
            const double rel_l2 = (nr_acc > 0.0) ? std::sqrt(nd_acc / nr_acc) : 0.0;
            const bool ok = (nan_codes == 0 && gt1_lsb == 0 && rel_l2 < 1e-3);
            std::printf("%s dq_fp8_a16_%s: exact=%zu/%zu gt1_lsb=%zu nan=%zu rel_l2=%.3e\n",
                        ok ? "PASS" : "FAIL", qc.name, exact, got.size(), gt1_lsb, nan_codes, rel_l2);
            if (!ok) ++bad;
        }
    }

    return bad;
}

// 4) Apple11 MSL 4.1 compile-check + MTLBinaryArchive persistence test.
int test_apple11_compile_and_archive(g::Stream s) {
    int bad = 0;
    const auto& src = md::m41_prefill_nax_source();
    for (size_t i = 0; i < std::size(kAllM41NaxPipelines); ++i) {
        std::string err;
        auto* pso = md::pipeline_msl41("poly_m41_prefill", src.c_str(), kAllM41NaxPipelines[i], err);
        if (!pso) {
            std::printf("FAIL msl41 compile %s: %s\n", kAllM41NaxPipelines[i], err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pso);
        if (mt < kAllM41NaxMinThreads[i]) {
            std::printf("FAIL msl41 occupancy %s: max_threads=%u < %u\n",
                        kAllM41NaxPipelines[i], mt, kAllM41NaxMinThreads[i]);
            ++bad;
        }
    }

    if (bad == 0 && g::metal::prof_level() == 0) {
        const std::filesystem::path root =
            std::filesystem::temp_directory_path() /
            ("polystrata_m41_arc_test_" + std::to_string(static_cast<unsigned long long>(::getpid())));
        TempDirGuard guard(root);
        const std::filesystem::path cache_dir = root / "archives";

        md::set_pipeline_archive_dir_for_test(cache_dir.c_str());
        for (const char* fn : kAllM41NaxPipelines) {
            std::string err;
            auto* pso = md::pipeline_msl41("poly_m41_prefill", src.c_str(), fn, err);
            if (!pso) {
                std::printf("FAIL msl41 archive cold %s: %s\n", fn, err.c_str());
                ++bad;
            }
        }
        md::flush_pipeline_archives();
        const auto cold_st = md::pipeline_archive_stats();
        if (cold_st.archives_saved < 1 || cold_st.save_errors != 0) {
            std::printf("FAIL msl41 archive flush: saved=%llu err=%llu\n",
                        (unsigned long long) cold_st.archives_saved, (unsigned long long) cold_st.save_errors);
            ++bad;
        }

        // Warm reload
        md::set_pipeline_archive_dir_for_test(cache_dir.c_str());
        for (const char* fn : kAllM41NaxPipelines) {
            std::string err;
            auto* pso = md::pipeline_msl41("poly_m41_prefill", src.c_str(), fn, err);
            if (!pso) {
                std::printf("FAIL msl41 archive warm %s: %s\n", fn, err.c_str());
                ++bad;
            }
        }
        const auto warm_st = md::pipeline_archive_stats();
        if (warm_st.archives_loaded != 1 || warm_st.hits != std::size(kAllM41NaxPipelines) || warm_st.misses != 0) {
            std::printf("FAIL msl41 archive warm stats: loaded=%llu hits=%llu misses=%llu\n",
                        (unsigned long long) warm_st.archives_loaded,
                        (unsigned long long) warm_st.hits,
                        (unsigned long long) warm_st.misses);
            ++bad;
        }
        md::set_pipeline_archive_dir_for_test("");
    }
    (void) s;
    if (bad == 0) {
        std::printf("PASS Apple11 MSL 4.1 compile & MTLBinaryArchive persistence (%zu/%zu NAX kernels)\n",
                    std::size(kAllM41NaxPipelines), std::size(kAllM41NaxPipelines));
    }
    return bad;
}

// 5) Apple11 hardware F16 x MXFP4 -> F32 direct GEMM + Mmq::mul E2E + 3x ICB replay.
int test_apple11_mxfp4_parity(g::Stream s) {
    int bad = 0;
    struct Shape { int m, n, k; const char* tag; };
    const Shape shapes[] = {
        {67,  133, 128,  "67x133x128(odd)"},
        {128, 512, 1024, "128x512x1024"},
    };
    for (const auto& sh : shapes) {
        const uint64_t seed = 0x5100ULL + uint64_t(sh.m) * 19ULL + uint64_t(sh.n);
        auto x_f32 = make_llm_activations(sh.m, sh.k, 0.5f, 1.0f, seed);
        auto x_f16_f32 = round_to_f16_f32(x_f32);
        std::vector<uint16_t> x_h(x_f32.size());
        for (size_t i = 0; i < x_f32.size(); ++i) x_h[i] = float_to_f16(x_f32[i]);

        auto qm = make_quant_matrix(39, sh.n, sh.k, 0.35f, seed + 1ULL);
        auto ref = cpu_ref_f32(x_f16_f32, qm.dwf, sh.m, sh.n, sh.k);

        const size_t data_bytes = size_t(sh.n) * size_t(sh.k / 2);
        const size_t scale_bytes = size_t(sh.n) * size_t(sh.k / 32);
        const size_t y_elems = size_t(sh.m) * size_t(sh.n);
        Buffer dA(x_h.size() * 2), dW_ggml(qm.packed.size()), dB_data(data_bytes), dB_scales(scale_bytes), dY(y_elems * 4);
        dA.put(x_h.data(), x_h.size() * 2);
        dW_ggml.put(qm.packed.data(), qm.packed.size());
        md::m41_repack_mxfp4_ggml_to_planar_gpu(dW_ggml.ptr, dB_data.ptr, dB_scales.ptr, sh.k, sh.n, s);

        for (int tile : {1, 2}) {
            const char* tname = (tile == 1) ? "32x64_sg2" : "64x64_sg4";
            ck(g::memset_async(dY.ptr, 0xFF, y_elems * 4, s));
            md::m41_gemm_f16_mxfp4_planar(dA.ptr, dB_data.ptr, dB_scales.ptr, dY.as(), sh.m, sh.n, sh.k, s, tile);
            ck(g::stream_synchronize(s));
            auto got = dY.read(y_elems);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "m41_mxfp4_direct %s %s", sh.tag, tname);
            bad += check_rel_l2(got, ref, lbl, 1e-4);
        }
    }

    // Mmq::mul(MXFP4) E2E parity:
    //  1) mode=1 on half_bytes > kDqMax (128x12288x3072: FP16=72 MiB > 64 MiB, MXFP4 planar=19.1 MiB fits!)
    //     comparing GPU mode=1 vs GPU mode=0 (SW_LUT poly_mm_mxfp4) + 3x Metal ICB Graph replay.
    //  2) mode=2 (force) on 192x384x512 WITH DenseI8Mode::Row active (proving force takes precedence over DenseI8!)
    //     + 3x Metal ICB Graph replay.
    //  3) mode=2 (force) on 96x256x512 (total=96 >= 64 allowed under force) vs CPU FP32 ref.
    p::Mmq mmq;
    md::metal_m41_fp8_set_override(0);
    {
        const int M = 128, N = 12288, K = 3072;  // FP16 = 72 MiB > 64 MiB; MXFP4 planar = 19.1 MiB
        auto x = make_llm_activations(M, K, 0.5f, 1.0f, 0x5210ULL);
        auto packed = make_quant_packed_only(39, N, K, 0.35f, 0x5211ULL);

        Buffer dw(packed.size()), dx(x), qx(p::Mmq::q8_bytes(M, K)), dy(size_t(M) * size_t(N) * 4);
        dw.put(packed.data(), packed.size());
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 39, K, K, M, s);
        ck(g::stream_synchronize(s));

        md::set_dense_i8_mode(0);
        // Baseline GPU mode=0 (SW_LUT poly_mm_mxfp4)
        md::metal_m41_mxfp4_set_override(0);
        ck(g::memset_async(dy.ptr, 0xFF, size_t(M) * size_t(N) * 4, s));
        mmq.mul(dw.ptr, 39, N, K, 0, 1, qx.ptr, nullptr, nullptr, M, M, dy.as(), N, s);
        ck(g::stream_synchronize(s));
        auto ref_swlut = dy.read(size_t(M) * size_t(N));

        // Opt-in GPU mode=1 (hardware MXFP4 after FP16 DqStore skips > 64 MiB)
        md::metal_m41_mxfp4_set_override(1);
        ck(g::memset_async(dy.ptr, 0xFF, size_t(M) * size_t(N) * 4, s));
        mmq.mul(dw.ptr, 39, N, K, 0, 1, qx.ptr, nullptr, nullptr, M, M, dy.as(), N, s);
        ck(g::stream_synchronize(s));
        auto eager = dy.read(size_t(M) * size_t(N));
        bad += check_rel_l2(eager, ref_swlut, "Mmq::mul_mxfp4_mode1_big72MiB_vs_swlut", 1e-4);

        // 3x Metal ICB Graph Capture/Replay
        ck(g::begin_capture(s));
        mmq.mul(dw.ptr, 39, N, K, 0, 1, qx.ptr, nullptr, nullptr, M, M, dy.as(), N, s);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(dy.ptr, 0xFF, size_t(M) * size_t(N) * 4, s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(M) * size_t(N));
            if (std::memcmp(got.data(), eager.data(), got.size() * 4) != 0) {
                std::printf("FAIL ICB Mmq::mul_mxfp4_mode1_big72MiB rep=%d: not bitwise identical to eager\n", rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    struct ForceCase { int m, n, k; bool dense_i8_on; const char* tag; };
    const ForceCase fcases[] = {
        {192, 384, 512, true,  "Mmq::mul_mxfp4_force_M192_over_dense_i8"},
        {96,  256, 512, false, "Mmq::mul_mxfp4_force_M96"},
    };
    for (const auto& fc : fcases) {
        const uint64_t seed = 0x5200ULL + uint64_t(fc.m) * 13ULL;
        auto x = make_llm_activations(fc.m, fc.k, 0.5f, 1.0f, seed);
        auto qm = make_quant_matrix(39, fc.n, fc.k, 0.35f, seed + 1ULL);
        auto ref = cpu_ref_f32(round_to_f16_f32(x), qm.dwf, fc.m, fc.n, fc.k);

        Buffer dw(qm.packed.size()), dx(x), qx(p::Mmq::q8_bytes(fc.m, fc.k)), dy(size_t(fc.m) * size_t(fc.n) * 4);
        dw.put(qm.packed.data(), qm.packed.size());
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 39, fc.k, fc.k, fc.m, s);
        ck(g::stream_synchronize(s));

        if (fc.dense_i8_on) md::set_dense_i8_mode(2, false, 1, 256, 0);
        else                md::set_dense_i8_mode(0);
        md::metal_m41_mxfp4_set_override(2);

        ck(g::memset_async(dy.ptr, 0xFF, size_t(fc.m) * size_t(fc.n) * 4, s));
        mmq.mul(dw.ptr, 39, fc.n, fc.k, 0, 1, qx.ptr, nullptr, nullptr, fc.m, fc.m, dy.as(), fc.n, s);
        ck(g::stream_synchronize(s));
        auto eager = dy.read(size_t(fc.m) * size_t(fc.n));
        bad += check_rel_l2(eager, ref, fc.tag, 1e-4);

        // 3x Metal ICB Graph Capture/Replay
        ck(g::begin_capture(s));
        mmq.mul(dw.ptr, 39, fc.n, fc.k, 0, 1, qx.ptr, nullptr, nullptr, fc.m, fc.m, dy.as(), fc.n, s);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(dy.ptr, 0xFF, size_t(fc.m) * size_t(fc.n) * 4, s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(fc.m) * size_t(fc.n));
            if (std::memcmp(got.data(), eager.data(), got.size() * 4) != 0) {
                std::printf("FAIL ICB %s rep=%d: not bitwise identical to eager\n", fc.tag, rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }
    md::metal_m41_mxfp4_set_override(-1);
    md::metal_m41_fp8_set_override(-1);
    md::set_dense_i8_mode(-1);
    return bad;
}

// 6) Apple11 native FP8 x FP8 -> F32 direct GEMM + Mmq::mul + mm_gemm_ex E2E + NVFP4 guard + 3x ICB replay.
int test_apple11_fp8_parity(g::Stream s) {
    int bad = 0;

    // 6a) Direct native FP8 GEMM parity (64x64_sg2 & 128x64_sg4) vs exact E4M3FN CPU reference
    struct Shape { int m, n, k; const char* tag; };
    const Shape shapes[] = {
        {131, 197, 256,  "131x197x256(odd)"},
        {256, 512, 1024, "256x512x1024"},
    };
    for (const auto& sh : shapes) {
        uint64_t st = 0x6100ULL + uint64_t(sh.m) * 29ULL + uint64_t(sh.n);
        std::vector<uint8_t> a_fp8(size_t(sh.m) * size_t(sh.k));
        std::vector<uint8_t> b_fp8(size_t(sh.n) * size_t(sh.k));
        std::vector<float> a_f32(a_fp8.size()), b_f32(b_fp8.size());
        for (size_t i = 0; i < a_fp8.size(); ++i) {
            a_fp8[i] = md::m41_f32_to_fp8_e4m3_cpu(2.0f * rand_uniform_sym(st));
            a_f32[i] = md::m41_fp8_e4m3_to_f32_cpu(a_fp8[i]);
        }
        for (size_t i = 0; i < b_fp8.size(); ++i) {
            b_fp8[i] = md::m41_f32_to_fp8_e4m3_cpu(2.0f * rand_uniform_sym(st));
            b_f32[i] = md::m41_fp8_e4m3_to_f32_cpu(b_fp8[i]);
        }
        auto ref = cpu_ref_f32(a_f32, b_f32, sh.m, sh.n, sh.k);

        const size_t y_elems = size_t(sh.m) * size_t(sh.n);
        Buffer dA(a_fp8.size()), dB(b_fp8.size()), dY(y_elems * 4);
        dA.put(a_fp8.data(), a_fp8.size());
        dB.put(b_fp8.data(), b_fp8.size());

        for (auto tile : {md::M41Fp8Tile::Tile64x64Sg2, md::M41Fp8Tile::Tile128x64Sg4}) {
            const char* tname = (tile == md::M41Fp8Tile::Tile64x64Sg2) ? "64x64_sg2" : "128x64_sg4";
            md::metal_m41_fp8_set_tile_override(tile);
            ck(g::memset_async(dY.ptr, 0xFF, y_elems * 4, s));
            md::m41_gemm_fp8_direct(dA.ptr, dB.ptr, dY.as(), sh.m, sh.n, sh.k, s);
            ck(g::stream_synchronize(s));
            auto got = dY.read(y_elems);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "m41_fp8_direct %s %s", sh.tag, tname);
            bad += check_rel_l2(got, ref, lbl, 1e-4);
        }
    }
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Auto);

    // 6b) Mmq::mul E2E parity (Q4_K, Q6_K, Q8_0, MXFP4) with STRATA_METAL_M41_FP8=1 + 40x outlier stress + ICB
    p::Mmq mmq;
    md::metal_m41_mxfp4_set_override(0);
    md::metal_m41_fp8_set_override(1);
    {
        struct QCase { int type; const char* name; float outlier_mult; };
        const QCase qcases[] = {
            {12, "Q4_K_40x_outlier", 40.0f},
            {14, "Q6_K_40x_outlier", 40.0f},
            {8,  "Q8_0_40x_outlier", 40.0f},
            {39, "MXFP4_40x_outlier", 40.0f},
        };
        const int M = 192, N = 384, K = 512;
        for (const auto& qc : qcases) {
            const uint64_t seed = 0x6200ULL + uint64_t(qc.type) * 17ULL;
            auto x = make_llm_activations(M, K, 1.0f, qc.outlier_mult, seed);
            auto qm = make_quant_matrix(qc.type, N, K, 0.08f, seed + 1ULL);
            auto ref = cpu_ref_f32(round_to_f16_f32(x), qm.dwf, M, N, K);

            Buffer dw(qm.packed.size()), dx(x), qx(p::Mmq::q8_bytes(M, K)), dy(size_t(M) * size_t(N) * 4);
            dw.put(qm.packed.data(), qm.packed.size());
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, qc.type, K, K, M, s);
            ck(g::stream_synchronize(s));

            ck(g::memset_async(dy.ptr, 0xFF, size_t(M) * size_t(N) * 4, s));
            mmq.mul(dw.ptr, qc.type, N, K, 0, 1, qx.ptr, nullptr, nullptr, M, M, dy.as(), N, s);
            ck(g::stream_synchronize(s));
            auto eager = dy.read(size_t(M) * size_t(N));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "Mmq::mul_m41_fp8 %s", qc.name);
            bad += check_rel_l2(eager, ref, lbl, 0.055);

            // 3x Metal ICB Graph Capture/Replay on Q4_K
            if (qc.type == 12) {
                ck(g::begin_capture(s));
                mmq.mul(dw.ptr, qc.type, N, K, 0, 1, qx.ptr, nullptr, nullptr, M, M, dy.as(), N, s);
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(dy.ptr, 0xFF, size_t(M) * size_t(N) * 4, s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got = dy.read(size_t(M) * size_t(N));
                    if (std::memcmp(got.data(), eager.data(), got.size() * 4) != 0) {
                        std::printf("FAIL ICB Mmq::mul_m41_fp8 Q4_K rep=%d: mismatch\n", rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }

        // Verify NVFP4 (type=40) with large raw weights (> 28) is strictly excluded and stays accurate via FP16 fallback!
        {
            const int M2 = 128, N2 = 256, K2 = 256;
            auto x = make_llm_activations(M2, K2, 1.0f, 1.0f, 0x6299ULL);
            auto qm = make_quant_matrix(40, N2, K2, 800.0f, 0x629AULL);  // large raw NVFP4 weights (> 448/16 = 28)
            auto ref = cpu_ref_f32(round_to_f16_f32(x), qm.dwf, M2, N2, K2);

            Buffer dw(qm.packed.size()), dx(x), qx(p::Mmq::q8_bytes(M2, K2)), dy(size_t(M2) * size_t(N2) * 4);
            dw.put(qm.packed.data(), qm.packed.size());
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 40, K2, K2, M2, s);
            ck(g::stream_synchronize(s));

            md::set_dense_i8_mode(0);
            ck(g::memset_async(dy.ptr, 0xFF, size_t(M2) * size_t(N2) * 4, s));
            mmq.mul(dw.ptr, 40, N2, K2, 0, 1, qx.ptr, nullptr, nullptr, M2, M2, dy.as(), N2, s);
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(M2) * size_t(N2));
            bad += check_rel_l2(got, ref, "Mmq::mul_nvfp4_excluded_from_fp8", 1e-3);
            md::set_dense_i8_mode(-1);
        }
    }

    // 6c) mm_gemm_ex E2E parity (F16, F16_BF16, BF16) with STRATA_METAL_M41_FP8=1 + 40x outlier stress + 3x ICB replay
    {
        const int M = 256, N = 512, K = 512;
        struct PrecSpec { md::GemmPrec gp; bool a_bf; bool b_bf; const char* name; uint64_t seed; };
        const PrecSpec precs[] = {
            {md::GemmPrec::F16,      false, false, "F16",      0x6310ULL},
            {md::GemmPrec::F16_BF16, false, true,  "F16_BF16", 0x6320ULL},
            {md::GemmPrec::BF16,     true,  true,  "BF16",     0x6300ULL},
        };
        for (const auto& ps : precs) {
            auto a_f32 = make_llm_activations(M, K, 1.0f, 40.0f, ps.seed);
            auto b_f32 = make_llm_weights(size_t(N) * size_t(K), 0.08f, ps.seed + 1ULL);
            std::vector<uint16_t> a_h(a_f32.size()), b_h(b_f32.size());
            std::vector<float> a_q(a_f32.size()), b_q(b_f32.size());
            for (size_t i = 0; i < a_f32.size(); ++i) {
                a_h[i] = ps.a_bf ? float_to_bf16(a_f32[i]) : float_to_f16(a_f32[i]);
                a_q[i] = ps.a_bf ? bf16_to_float(a_h[i]) : f16_to_float(a_h[i]);
            }
            for (size_t i = 0; i < b_f32.size(); ++i) {
                b_h[i] = ps.b_bf ? float_to_bf16(b_f32[i]) : float_to_f16(b_f32[i]);
                b_q[i] = ps.b_bf ? bf16_to_float(b_h[i]) : f16_to_float(b_h[i]);
            }
            auto ref = cpu_ref_f32(a_q, b_q, M, N, K);

            const size_t y_elems = size_t(M) * size_t(N);
            Buffer dA(a_h.size() * 2), dB(b_h.size() * 2), dY(y_elems * 4);
            dA.put(a_h.data(), a_h.size() * 2);
            dB.put(b_h.data(), b_h.size() * 2);

            ck(g::memset_async(dY.ptr, 0xFF, y_elems * 4, s));
            if (!md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), M, N, K, ps.gp, s)) {
                std::printf("FAIL mm_gemm_ex_m41_fp8 %s: returned false\n", ps.name);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto eager = dY.read(y_elems);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "mm_gemm_ex_m41_fp8 %s_40x_outlier", ps.name);
            bad += check_rel_l2(eager, ref, lbl, 0.055);

            // 3x ICB Graph Capture/Replay
            ck(g::begin_capture(s));
            const bool cap_ok = md::mm_gemm_ex(dA.ptr, dB.ptr, dY.as(), M, N, K, ps.gp, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL ICB mm_gemm_ex_m41_fp8 %s: capture failed\n", ps.name);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_async(dY.ptr, 0xFF, y_elems * 4, s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto got = dY.read(y_elems);
                if (std::memcmp(got.data(), eager.data(), y_elems * 4) != 0) {
                    std::printf("FAIL ICB mm_gemm_ex_m41_fp8 %s rep=%d: mismatch\n", ps.name, rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    md::metal_m41_mxfp4_set_override(-1);
    md::metal_m41_fp8_set_override(-1);
    md::metal_m41_fp8_set_tile_override(md::M41Fp8Tile::Auto);
    return bad;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() & 1u) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

double peak_rss_mib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return double(ru.ru_maxrss) / (1024.0 * 1024.0);
}

// 7) Optional --bench: 5-round forward/backward interleaved A-B-A on Apple11.
void run_bench(g::Stream s) {
    p::Mmq mmq;
    constexpr int kRounds = 5;

    std::printf("\n=== Apple11 Metal 4.1 Prefill A-B-A Benchmark (5 rounds fwd+bwd, gpu_cores=%d) ===\n",
                md::hw_topo().gpu_cores);

    // Part A: MXFP4 E2E (SW_LUT -> M41_MXFP4=1 when FP16 > 64 MiB; plus fp16dq_vs_force comparison)
    {
        struct Shape { const char* name; const char* compare; int m, n, k, iters, m41_mode; };
        const Shape shapes[] = {
            {"mxfp4_256_big",  "sw_lut_vs_m1",    256, 12288, 3072, 4, 1},
            {"mxfp4_512_big",  "sw_lut_vs_m1",    512, 12288, 3072, 3, 1},
            {"mxfp4_512_gate", "fp16dq_vs_force", 512,  8192, 2048, 6, 2},
        };
        std::printf("\n-- Part A: MXFP4 E2E (baseline vs STRATA_METAL_M41_MXFP4) --\n");
        std::printf("%-16s %-16s | %9s %9s | %7s\n", "shape", "compare", "base_TF", "m41_TF", "speedup");

        md::set_dense_i8_mode(0);
        md::metal_m41_fp8_set_override(0);
        for (const auto& sh : shapes) {
            auto x = make_llm_activations(sh.m, sh.k, 0.5f, 1.0f, 0x9100ULL + uint64_t(sh.m));
            auto packed = make_quant_packed_only(39, sh.n, sh.k, 0.35f, 0x9101ULL + uint64_t(sh.n));
            Buffer dw(packed.size()), dx(x), qx(p::Mmq::q8_bytes(sh.m, sh.k)), dy(size_t(sh.m) * size_t(sh.n) * 4);
            dw.put(packed.data(), packed.size());
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 39, sh.k, sh.k, sh.m, s);
            ck(g::stream_synchronize(s));

            auto run_v = [&](int v, int iters) -> double {
                md::metal_m41_mxfp4_set_override(v == 0 ? 0 : sh.m41_mode);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    mmq.mul(dw.ptr, 39, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, dy.as(), sh.n, s);
                }
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };
            run_v(0, 2); run_v(1, 2);
            std::vector<double> samp[2];
            for (int r = 0; r < kRounds; ++r) {
                samp[0].push_back(run_v(0, sh.iters));
                samp[1].push_back(run_v(1, sh.iters));
                samp[1].push_back(run_v(1, sh.iters));
                samp[0].push_back(run_v(0, sh.iters));
            }
            const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
            const double tf0 = (flops / (median_of(samp[0]) * 1e-3)) / 1e12;
            const double tf1 = (flops / (median_of(samp[1]) * 1e-3)) / 1e12;
            std::printf("%-16s %-16s | %9.2f %9.2f | %6.2fx\n", sh.name, sh.compare, tf0, tf1, tf1 / tf0);
        }
    }

    // Part B: Q4_K E2E (I8_row_swiz vs STRATA_METAL_M41_FP8=1)
    {
        struct Shape { const char* name; int m, n, k, iters; };
        const Shape shapes[] = {
            {"q4k_512_gate",  512,  8192, 2048, 6},
            {"q4k_1024_gate", 1024, 8192, 2048, 4},
            {"q4k_2048_sq",   2048, 2048, 2048, 8},
            {"q4k_4096_sq",   4096, 4096, 4096, 3},
        };
        std::printf("\n-- Part B: Q4_K E2E (I8_row_swiz vs STRATA_METAL_M41_FP8=1) --\n");
        std::printf("%-16s | %9s %9s | %7s\n", "shape", "i8swiz_TF", "m41fp8_TF", "speedup");

        md::metal_m41_mxfp4_set_override(0);
        for (const auto& sh : shapes) {
            auto x = make_llm_activations(sh.m, sh.k, 1.0f, 10.0f, 0x9200ULL + uint64_t(sh.m));
            auto packed = make_quant_packed_only(12, sh.n, sh.k, 0.08f, 0x9201ULL + uint64_t(sh.n));
            Buffer dw(packed.size()), dx(x), qx(p::Mmq::q8_bytes(sh.m, sh.k)), dy(size_t(sh.m) * size_t(sh.n) * 4);
            dw.put(packed.data(), packed.size());
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 12, sh.k, sh.k, sh.m, s);
            ck(g::stream_synchronize(s));

            auto run_v = [&](int v, int iters) -> double {
                if (v == 0) {
                    md::metal_m41_fp8_set_override(0);
                    md::set_dense_i8_mode(2, false, 1, 256, 0);
                    md::metal_gemm_swizzle_set_override(1);
                } else {
                    md::metal_gemm_swizzle_set_override(0);
                    md::set_dense_i8_mode(0);
                    md::metal_m41_fp8_set_override(1);
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    mmq.mul(dw.ptr, 12, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, dy.as(), sh.n, s);
                }
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };
            run_v(0, 2); run_v(1, 2);
            std::vector<double> samp[2];
            for (int r = 0; r < kRounds; ++r) {
                samp[0].push_back(run_v(0, sh.iters));
                samp[1].push_back(run_v(1, sh.iters));
                samp[1].push_back(run_v(1, sh.iters));
                samp[0].push_back(run_v(0, sh.iters));
            }
            const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
            const double tf0 = (flops / (median_of(samp[0]) * 1e-3)) / 1e12;
            const double tf1 = (flops / (median_of(samp[1]) * 1e-3)) / 1e12;
            std::printf("%-16s | %9.2f %9.2f | %6.2fx\n", sh.name, tf0, tf1, tf1 / tf0);
        }
    }

    md::metal_m41_mxfp4_set_override(-1);
    md::metal_m41_fp8_set_override(-1);
    md::metal_gemm_swizzle_set_override(-1);
    md::set_dense_i8_mode(-1);
    std::printf("Peak RSS: %.1f MiB\n", peak_rss_mib());
}

}  // namespace

int main(int argc, char** argv) {
    md::set_pipeline_archive_dir_for_test("");
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a11 = md::metal_device_supports_apple11();
    std::printf("poly_m41_prefill_parity: device=%s arch=%s is_apple11=%d gpu_cores=%d mm_backend=%s\n",
                prop.name, prop.gcnArchName, is_a11 ? 1 : 0, md::hw_topo().gpu_cores, md::mm_backend_name());

    int bad = 0;
    bad += test_policy_and_tile_selector(is_a11, s);
    bad += test_mxfp4_repack_parity(s);
    bad += test_fp8_quantizers_parity(s);

    if (!is_a11) {
        std::printf("SKIP Apple11 Metal 4.1 NAX GEMM parity & ICB tests on non-Apple11 device (policy + prep GPU parity verified)\n");
    } else {
        bad += test_apple11_compile_and_archive(s);
        if (bad == 0) {
            bad += test_apple11_mxfp4_parity(s);
            bad += test_apple11_fp8_parity(s);
            if (do_bench && bad == 0) {
                run_bench(s);
            }
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("poly_m41_prefill_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
