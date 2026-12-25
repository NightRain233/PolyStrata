// metal/poly_tests/gemm_small_n_sk_parity.cpp - Policy, ks-selection, and Metal 4 MPP
// parity tests for opt-in STRATA_METAL_GEMM_SMALL_N_SK (poly_gemm_*_sk_64_32_4 + reduce).
#include "test_utils.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return uint16_t(bits >> 16);
}

md::MetalHwTopo make_topo(bool is_apple10, int gpu_gen, int gpu_cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = is_apple10;
    t.gpu_gen = gpu_gen;
    t.gpu_cores = gpu_cores;
    t.host_ram_bytes = ram_gib << 30;
    t.working_set_bytes = ram_gib << 30;
    t.device_name = is_apple10 ? "synthetic-apple10" : "synthetic-apple9";
    return t;
}

struct TestStateGuard {
    ~TestStateGuard() {
        md::metal_gemm_small_n_sk_set_override(-1);
        md::set_gemm_splitk_mode(-1);
        md::set_mm_backend_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        g::metal::set_optimize(false);
    }
};

int check_ks(int m, int n, int k, int gpu_cores, int want, const char* label) {
    const int got = md::metal_gemm_small_n_sk_choose_ks(m, n, k, gpu_cores);
    if (got != want) {
        std::printf("FAIL ks %s (%dx%dx%d, cores=%d): got=%d want=%d\n",
                    label, m, n, k, gpu_cores, got, want);
        return 1;
    }
    return 0;
}

int test_policy_and_ks() {
    int bad = 0;
    const md::MetalHwTopo orig_topo = md::hw_topo();
    const md::MetalHwTopo a10_64c = make_topo(true, 17, 64, 256);
    const md::MetalHwTopo a9_10c = make_topo(false, 16, 10, 16);

    g::metal::set_optimize(true);
    md::set_mm_backend_for_test(-1);
    md::set_hw_topo_override_for_test(&a10_64c);

    // Default-OFF check when STRATA_METAL_GEMM_SMALL_N_SK is unset/empty.
    const char* env_raw = std::getenv("STRATA_METAL_GEMM_SMALL_N_SK");
    if (!env_raw || !*env_raw) {
        md::metal_gemm_small_n_sk_set_override(-1);
        if (md::metal_gemm_small_n_sk_enabled()) {
            std::printf("FAIL policy: default OFF must return false on Apple10\n");
            ++bad;
        }
    }

    // Explicit override=0 stays OFF.
    md::metal_gemm_small_n_sk_set_override(0);
    if (md::metal_gemm_small_n_sk_enabled()) {
        std::printf("FAIL policy: override=0 must return false\n");
        ++bad;
    }

    // Fail-closed on non-Apple10 even with override=1.
    md::metal_gemm_small_n_sk_set_override(1);
    md::set_hw_topo_override_for_test(&a9_10c);
    if (md::metal_gemm_small_n_sk_enabled()) {
        std::printf("FAIL policy: override=1 must fail closed on non-Apple10\n");
        ++bad;
    }

    // Native hardware fail-closed check when host is non-Apple10.
    if (!orig_topo.is_apple10) {
        md::set_hw_topo_override_for_test(nullptr);
        if (md::metal_gemm_small_n_sk_enabled()) {
            std::printf("FAIL policy: native non-Apple10 must fail closed with override=1\n");
            ++bad;
        }
    }

    // Fail-closed when optimize() is false.
    md::set_hw_topo_override_for_test(&a10_64c);
    g::metal::set_optimize(false);
    if (md::metal_gemm_small_n_sk_enabled()) {
        std::printf("FAIL policy: optimize=false must fail closed\n");
        ++bad;
    }

    // Fail-closed on non-Metal4Mpp backends.
    g::metal::set_optimize(true);
    md::set_mm_backend_for_test(0);  // None
    if (md::metal_gemm_small_n_sk_enabled()) {
        std::printf("FAIL policy: MmBackend::None must fail closed\n");
        ++bad;
    }
    md::set_mm_backend_for_test(1);  // Metal3Simdgroup
    if (md::metal_gemm_small_n_sk_enabled()) {
        std::printf("FAIL policy: MmBackend::Metal3Simdgroup must fail closed\n");
        ++bad;
    }

    // Active when optimize=true && Apple10 && Metal4Mpp && override=1.
    md::set_mm_backend_for_test(-1);
    if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
        if (!md::metal_gemm_small_n_sk_enabled()) {
            std::printf("FAIL policy: override=1 on Apple10 + Metal4Mpp must enable\n");
            ++bad;
        }
    }

    md::metal_gemm_small_n_sk_set_override(-1);
    md::set_hw_topo_override_for_test(nullptr);

    // Verify dynamic ks selection on 64-core (M5 Ultra) and 20-core (M5 Pro).
    bad += check_ks(64, 64, 2048, 64, 8, "64c_16x16k");
    bad += check_ks(128, 64, 2048, 64, 8, "64c_m128_n64");
    bad += check_ks(256, 64, 2048, 64, 8, "64c_64x4k_beta_alpha");
    bad += check_ks(256, 128, 2048, 64, 4, "64c_m256_n128");
    bad += check_ks(96, 48, 1024, 64, 4, "64c_m96_n48_k1024");
    bad += check_ks(255, 63, 2048, 64, 8, "64c_ragged_255x63");
    bad += check_ks(256, 64, 1536, 64, 2, "64c_k1536_div512");
    bad += check_ks(256, 128, 1024, 64, 4, "64c_k_eq_8n");
    bad += check_ks(2048, 64, 2048, 64, 0, "64c_already_saturated");

    bad += check_ks(64, 64, 2048, 20, 8, "20c_m64_n64");
    bad += check_ks(256, 64, 2048, 20, 4, "20c_m256_n64");
    bad += check_ks(512, 64, 2048, 20, 2, "20c_m512_n64");
    bad += check_ks(1024, 64, 2048, 20, 0, "20c_already_saturated");

    // Verify guard rejections return 0 cleanly.
    bad += check_ks(32, 64, 2048, 64, 0, "guard_m32");
    bad += check_ks(63, 64, 2048, 64, 0, "guard_m63");
    bad += check_ks(256, 0, 2048, 64, 0, "guard_n0");
    bad += check_ks(256, 129, 2048, 64, 0, "guard_n129");
    bad += check_ks(256, 64, 512, 64, 0, "guard_k512");
    bad += check_ks(256, 64, 768, 64, 0, "guard_k768");
    bad += check_ks(256, 64, 1280, 64, 0, "guard_k1280_unaligned");
    bad += check_ks(256, 64, 1088, 64, 0, "guard_k1088_unaligned");
    bad += check_ks(256, 64, 1152, 64, 0, "guard_k1152_unaligned");

    std::printf("policy_and_ks: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_gpu_parity(g::Stream s) {
    int bad = 0;
    g::metal::set_optimize(true);
    md::set_mm_backend_for_test(-1);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("Skipping GPU parity: Metal 4 MPP backend unavailable.\n");
        return 0;
    }

    const md::MetalHwTopo a10_64c = make_topo(true, 17, 64, 256);
    const md::MetalHwTopo a10_20c = make_topo(true, 17, 20, 64);
    const md::MetalHwTopo a9_10c = make_topo(false, 16, 10, 16);

    struct Shape {
        int m;
        int n;
        int k;
        bool sentinel;
    };
    const Shape shapes[] = {
        {64, 64, 2048, false},
        {128, 64, 2048, false},
        {256, 64, 2048, false},
        {256, 128, 2048, false},
        {96, 48, 1024, true},
        {255, 63, 2048, true},
    };
    const md::GemmPrec precs[2] = {md::GemmPrec::F16, md::GemmPrec::F16_BF16};
    const char* pnames[2] = {"f16", "f16_bf16"};

    constexpr int kPadRows = 64;
    constexpr size_t kOutPadElems = 4096;
    constexpr uint16_t kF16Nan = 0x7E00u;
    constexpr uint16_t kBf16Nan = 0x7FC0u;
    constexpr uint32_t kOutNanBits = 0x7FC01234u;
    constexpr float kMaxAbsTol = 5e-3f;

    uint64_t seed = 0x51a7c4e001ULL;
    for (const auto& sh : shapes) {
        const size_t a_cnt = size_t(sh.m) * size_t(sh.k);
        const size_t b_cnt = size_t(sh.n) * size_t(sh.k);
        const size_t y_cnt = size_t(sh.m) * size_t(sh.n);
        const size_t a_alloc = a_cnt + (sh.sentinel ? size_t(kPadRows) * size_t(sh.k) : 0ULL);
        const size_t b_alloc = b_cnt + (sh.sentinel ? size_t(kPadRows) * size_t(sh.k) : 0ULL);
        const size_t y_alloc = y_cnt + (sh.sentinel ? kOutPadElems : 0ULL);

        const auto a_f32 = rand_values(a_cnt, 0.35f, seed++);
        const auto b_f32 = rand_values(b_cnt, 0.35f, seed++);
        Buffer da_f32(a_f32), db_f32(b_f32);
        Buffer da_f16(a_alloc * sizeof(uint16_t));
        Buffer db_f16(b_alloc * sizeof(uint16_t));
        Buffer db_bf16(b_alloc * sizeof(uint16_t));
        if (sh.sentinel) {
            std::vector<uint16_t> a_init(a_alloc, kF16Nan);
            std::vector<uint16_t> b_f16_init(b_alloc, kF16Nan);
            da_f16.put(a_init.data(), a_alloc * sizeof(uint16_t));
            db_f16.put(b_f16_init.data(), b_alloc * sizeof(uint16_t));
        }
        p::to_half(da_f32.as(), da_f16.ptr, sh.k, sh.k, sh.m, s);
        p::to_half(db_f32.as(), db_f16.ptr, sh.k, sh.k, sh.n, s);

        std::vector<uint16_t> b_bf(b_alloc, kBf16Nan);
        for (size_t i = 0; i < b_cnt; ++i) b_bf[i] = f32_to_bf16(b_f32[i]);
        db_bf16.put(b_bf.data(), b_alloc * sizeof(uint16_t));

        Buffer y_ref(y_cnt * sizeof(float));
        Buffer y_cand(y_alloc * sizeof(uint32_t));
        std::vector<uint32_t> y_poison(y_alloc, kOutNanBits);

        for (int pi = 0; pi < 2; ++pi) {
            const void* bp = (precs[pi] == md::GemmPrec::F16) ? db_f16.ptr : db_bf16.ptr;

            // Baseline reference: small-N Split-K OFF and standard Split-K OFF.
            md::set_hw_topo_override_for_test(&a10_64c);
            md::set_gemm_splitk_mode(0);
            md::metal_gemm_small_n_sk_set_override(0);
            if (!md::mm_gemm_ex(da_f16.ptr, bp, y_ref.as(), sh.m, sh.n, sh.k, precs[pi], s)) {
                std::printf("FAIL ref mm_gemm_ex returned false (%s %dx%dx%d)\n",
                            pnames[pi], sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            const auto ref = y_ref.read<float>(y_cnt);

            auto check_mode = [&](const char* tag, const md::MetalHwTopo* topo, float tol) {
                y_cand.put(y_poison.data(), y_alloc * sizeof(uint32_t));
                md::set_hw_topo_override_for_test(topo);
                md::set_gemm_splitk_mode(0);
                md::metal_gemm_small_n_sk_set_override(1);
                if (!md::mm_gemm_ex(da_f16.ptr, bp, y_cand.as<float>(), sh.m, sh.n, sh.k, precs[pi], s)) {
                    std::printf("FAIL %s mm_gemm_ex returned false (%s %dx%dx%d)\n",
                                tag, pnames[pi], sh.m, sh.n, sh.k);
                    ++bad;
                    return;
                }
                ck(g::stream_synchronize(s));
                const auto got_bits = y_cand.read<uint32_t>(y_alloc);
                int nan_cnt = 0;
                int oob_cnt = 0;
                float max_abs = 0.0f;
                for (size_t i = 0; i < y_cnt; ++i) {
                    float gv = 0.0f;
                    std::memcpy(&gv, &got_bits[i], sizeof(float));
                    if (!std::isfinite(gv) || !std::isfinite(ref[i])) {
                        ++nan_cnt;
                    } else {
                        max_abs = std::max(max_abs, std::fabs(gv - ref[i]));
                    }
                }
                if (sh.sentinel) {
                    for (size_t i = y_cnt; i < y_alloc; ++i) {
                        if (got_bits[i] != kOutNanBits) ++oob_cnt;
                    }
                }
                const bool fail = (nan_cnt > 0) || (oob_cnt > 0) || (max_abs > tol);
                std::printf("%s %s %dx%dx%d: %s max_abs=%g (tol=%g, nan=%d, oob=%d)\n",
                            tag, pnames[pi], sh.m, sh.n, sh.k, fail ? "FAIL" : "OK",
                            max_abs, tol, nan_cnt, oob_cnt);
                if (fail) ++bad;
            };

            check_mode("small_n_sk_a10_64c", &a10_64c, kMaxAbsTol);
            check_mode("small_n_sk_a10_20c", &a10_20c, kMaxAbsTol);
            check_mode("small_n_sk_a9_failclosed", &a9_10c, 0.0f);
        }
    }

    // Verify poly::gemm_bf16() entry point (UD-Q8_K_XL BF16 beta_alpha path).
    for (const Shape sh : {Shape{256, 64, 2048, false}, Shape{255, 63, 2048, false}}) {
        const size_t a_cnt = size_t(sh.m) * size_t(sh.k);
        const size_t b_cnt = size_t(sh.n) * size_t(sh.k);
        const size_t y_cnt = size_t(sh.m) * size_t(sh.n);
        const auto a_f32 = rand_values(a_cnt, 0.35f, seed++);
        const auto b_f32 = rand_values(b_cnt, 0.35f, seed++);
        std::vector<uint16_t> b_bf(b_cnt);
        for (size_t i = 0; i < b_cnt; ++i) b_bf[i] = f32_to_bf16(b_f32[i]);

        Buffer da_f32(a_f32);
        Buffer d_scratch(a_cnt * sizeof(uint16_t));
        Buffer db_bf16(b_cnt * sizeof(uint16_t));
        db_bf16.put(b_bf.data(), b_cnt * sizeof(uint16_t));
        Buffer y_ref(y_cnt * sizeof(float));
        Buffer y_got(y_cnt * sizeof(float));

        md::set_hw_topo_override_for_test(&a10_64c);
        md::set_gemm_splitk_mode(0);
        md::metal_gemm_small_n_sk_set_override(0);
        if (!p::gemm_bf16(db_bf16.as<uint16_t>(), da_f32.as(), nullptr, d_scratch.ptr,
                          a_cnt * sizeof(uint16_t), y_ref.as(), sh.k, sh.n, sh.n, sh.m, s)) {
            std::printf("FAIL gemm_bf16 ref returned false (%dx%dx%d)\n", sh.m, sh.n, sh.k);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        const auto ref = y_ref.read<float>(y_cnt);

        md::metal_gemm_small_n_sk_set_override(1);
        if (!p::gemm_bf16(db_bf16.as<uint16_t>(), da_f32.as(), nullptr, d_scratch.ptr,
                          a_cnt * sizeof(uint16_t), y_got.as(), sh.k, sh.n, sh.n, sh.m, s)) {
            std::printf("FAIL gemm_bf16 cand returned false (%dx%dx%d)\n", sh.m, sh.n, sh.k);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        const auto got = y_got.read<float>(y_cnt);
        float max_abs = 0.0f;
        int nan_cnt = 0;
        for (size_t i = 0; i < y_cnt; ++i) {
            if (!std::isfinite(got[i])) ++nan_cnt;
            else max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        }
        const bool fail = (nan_cnt > 0) || (max_abs > kMaxAbsTol);
        std::printf("gemm_bf16_entry %dx%dx%d: %s max_abs=%g (tol=%g, nan=%d)\n",
                    sh.m, sh.n, sh.k, fail ? "FAIL" : "OK", max_abs, kMaxAbsTol, nan_cnt);
        if (fail) ++bad;
    }

    // Guard fallback GPU checks: k < 1024, unaligned k, m < 64 must match OFF bit-for-bit.
    struct FallbackCase {
        int m, n, k;
        const char* label;
    };
    const FallbackCase fallbacks[] = {
        {256, 64, 512, "fallback_k_lt_1024"},
        {256, 64, 1280, "fallback_k_unaligned"},
        {32, 64, 2048, "fallback_m_lt_64"},
    };
    for (const auto& fc : fallbacks) {
        const size_t a_cnt = size_t(fc.m) * size_t(fc.k);
        const size_t b_cnt = size_t(fc.n) * size_t(fc.k);
        const size_t y_cnt = size_t(fc.m) * size_t(fc.n);
        const auto a_f32 = rand_values(a_cnt, 0.35f, seed++);
        const auto b_f32 = rand_values(b_cnt, 0.35f, seed++);
        Buffer da_f32(a_f32), db_f32(b_f32);
        Buffer da_f16(a_cnt * sizeof(uint16_t));
        Buffer db_f16(b_cnt * sizeof(uint16_t));
        Buffer db_bf16(b_cnt * sizeof(uint16_t));
        p::to_half(da_f32.as(), da_f16.ptr, fc.k, fc.k, fc.m, s);
        p::to_half(db_f32.as(), db_f16.ptr, fc.k, fc.k, fc.n, s);
        std::vector<uint16_t> b_bf(b_cnt);
        for (size_t i = 0; i < b_cnt; ++i) b_bf[i] = f32_to_bf16(b_f32[i]);
        db_bf16.put(b_bf.data(), b_cnt * sizeof(uint16_t));
        Buffer y_ref(y_cnt * sizeof(float)), y_got(y_cnt * sizeof(float));

        for (int pi = 0; pi < 2; ++pi) {
            const void* bp = (precs[pi] == md::GemmPrec::F16) ? db_f16.ptr : db_bf16.ptr;
            md::set_hw_topo_override_for_test(&a10_64c);
            md::set_gemm_splitk_mode(0);
            md::metal_gemm_small_n_sk_set_override(0);
            if (!md::mm_gemm_ex(da_f16.ptr, bp, y_ref.as(), fc.m, fc.n, fc.k, precs[pi], s)) {
                std::printf("FAIL %s ref returned false\n", fc.label);
                ++bad;
                continue;
            }
            md::metal_gemm_small_n_sk_set_override(1);
            if (!md::mm_gemm_ex(da_f16.ptr, bp, y_got.as(), fc.m, fc.n, fc.k, precs[pi], s)) {
                std::printf("FAIL %s cand returned false\n", fc.label);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            const auto ref = y_ref.read<float>(y_cnt);
            const auto got = y_got.read<float>(y_cnt);
            float max_abs = 0.0f;
            int nan_cnt = 0;
            for (size_t i = 0; i < y_cnt; ++i) {
                if (!std::isfinite(got[i])) ++nan_cnt;
                else max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
            }
            const bool fail = (nan_cnt > 0) || (max_abs > 0.0f);
            std::printf("%s %s %dx%dx%d: %s max_abs=%g\n",
                        fc.label, pnames[pi], fc.m, fc.n, fc.k, fail ? "FAIL" : "OK", max_abs);
            if (fail) ++bad;
        }
    }

    // Unsupported precisions (F32, BF16-x-BF16) and graph-captured streams must fall back cleanly.
    {
        const int m = 256, n = 64, k = 2048;
        const size_t a_cnt = size_t(m) * size_t(k);
        const size_t b_cnt = size_t(n) * size_t(k);
        const size_t y_cnt = size_t(m) * size_t(n);
        const auto a_f32 = rand_values(a_cnt, 0.35f, seed++);
        const auto b_f32 = rand_values(b_cnt, 0.35f, seed++);
        Buffer da_f32(a_f32), db_f32(b_f32);
        Buffer da_f16(a_cnt * sizeof(uint16_t)), db_f16(b_cnt * sizeof(uint16_t));
        p::to_half(da_f32.as(), da_f16.ptr, k, k, m, s);
        p::to_half(db_f32.as(), db_f16.ptr, k, k, n, s);
        std::vector<uint16_t> a_bf(a_cnt), b_bf(b_cnt);
        for (size_t i = 0; i < a_cnt; ++i) a_bf[i] = f32_to_bf16(a_f32[i]);
        for (size_t i = 0; i < b_cnt; ++i) b_bf[i] = f32_to_bf16(b_f32[i]);
        Buffer da_bf16(a_cnt * sizeof(uint16_t)), db_bf16(b_cnt * sizeof(uint16_t));
        da_bf16.put(a_bf.data(), a_cnt * sizeof(uint16_t));
        db_bf16.put(b_bf.data(), b_cnt * sizeof(uint16_t));
        Buffer y_ref(y_cnt * sizeof(float)), y_got(y_cnt * sizeof(float));

        md::set_hw_topo_override_for_test(&a10_64c);
        md::set_gemm_splitk_mode(0);

        // F32 and BF16 fallback exactness.
        for (md::GemmPrec prec : {md::GemmPrec::F32, md::GemmPrec::BF16}) {
            const void* ap = (prec == md::GemmPrec::F32) ? da_f32.ptr : da_bf16.ptr;
            const void* bp = (prec == md::GemmPrec::F32) ? db_f32.ptr : db_bf16.ptr;
            const char* pname = (prec == md::GemmPrec::F32) ? "f32" : "bf16_bf16";
            md::metal_gemm_small_n_sk_set_override(0);
            if (!md::mm_gemm_ex(ap, bp, y_ref.as(), m, n, k, prec, s)) {
                std::printf("FAIL fallback_prec %s ref returned false\n", pname);
                ++bad;
                continue;
            }
            md::metal_gemm_small_n_sk_set_override(1);
            if (!md::mm_gemm_ex(ap, bp, y_got.as(), m, n, k, prec, s)) {
                std::printf("FAIL fallback_prec %s cand returned false\n", pname);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            const auto ref = y_ref.read<float>(y_cnt);
            const auto got = y_got.read<float>(y_cnt);
            float max_abs = 0.0f;
            int nan_cnt = 0;
            for (size_t i = 0; i < y_cnt; ++i) {
                if (!std::isfinite(got[i])) ++nan_cnt;
                else max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
            }
            const bool fail = (nan_cnt > 0) || (max_abs > 0.0f);
            std::printf("fallback_prec %s 256x64x2048: %s max_abs=%g\n",
                        pname, fail ? "FAIL" : "OK", max_abs);
            if (fail) ++bad;
        }

        // Graph capture fallback exactness.
        for (int pi = 0; pi < 2; ++pi) {
            const void* bp = (precs[pi] == md::GemmPrec::F16) ? db_f16.ptr : db_bf16.ptr;
            md::metal_gemm_small_n_sk_set_override(0);
            if (!md::mm_gemm_ex(da_f16.ptr, bp, y_ref.as(), m, n, k, precs[pi], s)) {
                std::printf("FAIL capture_fallback %s ref returned false\n", pnames[pi]);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            const auto ref = y_ref.read<float>(y_cnt);

            md::metal_gemm_small_n_sk_set_override(1);
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            const bool ok = md::mm_gemm_ex(da_f16.ptr, bp, y_got.as(), m, n, k, precs[pi], s);
            ck(g::end_capture(s, &graph));
            if (!ok) {
                if (graph) g::graph_destroy(graph);
                std::printf("FAIL capture_fallback %s returned false\n", pnames[pi]);
                ++bad;
                continue;
            }
            ck(g::graph_instantiate(&exec, graph));
            for (int run = 0; run < 2; ++run) {
                std::vector<uint32_t> y_p(y_cnt, kOutNanBits);
                y_got.put(y_p.data(), y_cnt * sizeof(uint32_t));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                const auto got = y_got.read<float>(y_cnt);
                float max_abs = 0.0f;
                int nan_cnt = 0;
                for (size_t i = 0; i < y_cnt; ++i) {
                    if (!std::isfinite(got[i])) ++nan_cnt;
                    else max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                }
                const bool fail = (nan_cnt > 0) || (max_abs > 0.0f);
                std::printf("capture_fallback %s run=%d: %s max_abs=%g\n",
                            pnames[pi], run, fail ? "FAIL" : "OK", max_abs);
                if (fail) ++bad;
            }
            g::graph_exec_destroy(exec);
            g::graph_destroy(graph);
        }
    }

    return bad;
}

}  // namespace

int main() {
    TestStateGuard guard;
    int bad = 0;
    bad += test_policy_and_ks();

    g::Stream s{};
    ck(g::stream_create(&s));
    bad += test_gpu_parity(s);
    g::stream_destroy(s);

    std::printf("poly_gemm_small_n_sk_parity: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
