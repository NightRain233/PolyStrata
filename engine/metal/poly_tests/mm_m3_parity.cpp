// Metal 3 pure simdgroup matrix-unit parity suite and microbenchmark (mm_m3.metal).
// Verifies:
//  1) MSL 3.1 strict compilation gate (MTL::LanguageVersion3_1) with zero Metal 4 MPP dependencies.
//  2) MmBackend selection, overrides, and Metal 4-only feature guards (dense_i8, moe_i8, moe_mpp, coop_k4, gemm64).
//  3) mm_gemm_ex parity (F16, F16_BF16, BF16, F32) across aligned & unaligned M, N, K shapes.
//  4) Mmq::mul, Mmq::mul_at (offset & multi-buffer pointer table), poly_dq_m3, and LayerDqCache across all 22 quant types.
//  5) Optional --bench microbenchmark comparing scalar vs m3 vs m4 on Qwen4 dense & MoE shapes.

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "mmq.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/moe_i8.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/dense_a10_1pass.hpp"
#include "../src/poly/dense_a10_b32.hpp"
#include "../src/poly/gr_a10.hpp"
#include "../src/poly/gr_a10_b32.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/gdn_mpp_v2.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/moe_a10_b64.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/router_a10.hpp"
#include "../src/poly/repack.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_nvfp4_mpp.hpp"
#include "../src/poly/qsa_score_r256.hpp"
#include "../src/poly/nemochonk_metal.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/dflash2_ctx_mpp_test.hpp"
#include "../src/poly/df2_batch_a10.hpp"
#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

constexpr int kAll22Types[] = {
    2, 3, 6, 7, 8, 42, 39, 40,          // q4_0, q4_1, q5_0, q5_1, q8_0, q2_0, mxfp4, nvfp4
    10, 11, 12, 13, 14,                  // q2_K, q3_K, q4_K, q5_K, q6_K
    16, 17, 18, 19, 20, 21, 22, 23, 29   // iq2_xxs, iq2_xs, iq3_xxs, iq1_s, iq4_nl, iq3_s, iq2_s, iq4_xs, iq1_m
};

uint16_t float_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}

float bf16_to_float(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void quantize_and_dequant(int type, int rows, int cols, const std::vector<float>& src,
                          std::vector<uint8_t>& packed, std::vector<float>& deq) {
    const size_t wb = k::native_mmvq_weight_bytes(type, cols, rows);
    packed.assign(wb, 0);
    deq.assign(size_t(rows) * size_t(cols), 0.0f);
    if (type == 40) {
        // Deterministic valid NVFP4 blocks (36 bytes per 64 values: 4 UE4M3 scales + 32 nibble bytes)
        std::mt19937 rng(40 + uint32_t(rows * 31 + cols));
        for (size_t i = 0; i < wb; ++i) {
            const size_t at = i % 36;
            packed[i] = uint8_t(at < 4 ? (0x28 + (rng() % 16)) : rng());
        }
        const size_t rb = q::row_bytes(type, cols);
        for (int r = 0; r < rows; ++r) {
            q::dequant_row(static_cast<q::Type>(type), packed.data() + size_t(r) * rb, deq.data() + size_t(r) * size_t(cols), cols);
        }
        return;
    }
    const auto gt = ggml_type(type);
    ggml_quantize_init(gt);
    std::vector<float> imp(size_t(cols), 1.0f);
    ggml_quantize_chunk(gt, src.data(), packed.data(), 0, rows, cols, imp.data());
    ggml_get_type_traits(gt)->to_float(packed.data(), deq.data(), deq.size());
}

// 1. Strict MSL 3.1 compile gate (zero Metal 4 / MPP dependency)
int test_msl31_compile_gate() {
    int bad = 0;
    MTL::Device* dev = g::metal::device();
    if (!dev) {
        std::printf("FAIL: no Metal device\n");
        return 1;
    }
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const std::string& src = md::mm_m3_source();
    MTL::CompileOptions* co = MTL::CompileOptions::alloc()->init();
    co->setLanguageVersion(MTL::LanguageVersion3_1);
    co->setMathMode(MTL::MathModeSafe);
    NS::Error* err = nullptr;
    MTL::Library* lib = dev->newLibrary(NS::String::string(src.c_str(), NS::UTF8StringEncoding), co, &err);
    co->release();
    if (!lib) {
        std::printf("FAIL: MSL 3.1 compile of mm_m3.metal failed: %s\n",
                    err ? err->localizedDescription()->utf8String() : "unknown error");
        pool->release();
        return 1;
    }
    const char* required_fns[] = {
        "poly_dq_m3_q4_K", "poly_dq_m3_iq3_xxs", "poly_dq_m3_nvfp4", "poly_dq_m3_q8_0",
        "poly_gemm_m3_half_half_16_32_1", "poly_gemm_m3_half_half_16_64_2",
        "poly_gemm_m3_half_half_32_64_4", "poly_gemm_m3_half_half_64_32_4", "poly_gemm_m3_half_half_64_64_4",
        "poly_gemm_m3_slice_half_half_64_64_4",
        "poly_gemm_m3_half_bfloat_f16_16_32_1", "poly_gemm_m3_half_bfloat_f16_16_64_2",
        "poly_gemm_m3_half_bfloat_f16_32_64_4", "poly_gemm_m3_half_bfloat_f16_64_32_4",
        "poly_gemm_m3_half_bfloat_f16_64_64_4",
        "poly_gemm_m3_half_bfloat_16_32_1", "poly_gemm_m3_half_bfloat_64_64_4",
        "poly_gemm_m3_bfloat_bfloat_16_64_2", "poly_gemm_m3_bfloat_bfloat_64_64_4",
        "poly_gemm_m3_float_16_32_1", "poly_gemm_m3_float_64_32_4", "poly_gemm_m3_float_64_64_4",
        "poly_mm_m3_q4_K_8_64_32_2", "poly_mm_m3_q4_K_16_32_32_2", "poly_mm_m3_q4_K_16_64_32_2",
        "poly_mm_m3_q4_K_32_64_32_4", "poly_mm_m3_q4_K_64_64_32_4",
        "poly_mm_m3_idx_iq3_xxs_8_64_32_2", "poly_mm_m3_idx_iq3_xxs_64_64_32_4",
        "poly_mm_m3_nvfp4_8_64_32_2", "poly_mm_m3_iq1_m_64_64_32_4"
    };
    const char* new_g0_fns[] = {
        // G0-2: TK=64 vectorized deq32 fused quantized GEMM (6 hot types x 3 tiles x {direct, idx})
        "poly_mm_m3_q4_K_8_64_64_2", "poly_mm_m3_q4_K_16_64_64_2", "poly_mm_m3_q4_K_32_64_64_4",
        "poly_mm_m3_idx_q4_K_8_64_64_2", "poly_mm_m3_idx_q4_K_16_64_64_2", "poly_mm_m3_idx_q4_K_32_64_64_4",
        "poly_mm_m3_q5_K_8_64_64_2", "poly_mm_m3_q5_K_16_64_64_2", "poly_mm_m3_q5_K_32_64_64_4",
        "poly_mm_m3_idx_q5_K_8_64_64_2", "poly_mm_m3_idx_q5_K_16_64_64_2", "poly_mm_m3_idx_q5_K_32_64_64_4",
        "poly_mm_m3_q6_K_8_64_64_2", "poly_mm_m3_q6_K_16_64_64_2", "poly_mm_m3_q6_K_32_64_64_4",
        "poly_mm_m3_idx_q6_K_8_64_64_2", "poly_mm_m3_idx_q6_K_16_64_64_2", "poly_mm_m3_idx_q6_K_32_64_64_4",
        "poly_mm_m3_q8_0_8_64_64_2", "poly_mm_m3_q8_0_16_64_64_2", "poly_mm_m3_q8_0_32_64_64_4",
        "poly_mm_m3_idx_q8_0_8_64_64_2", "poly_mm_m3_idx_q8_0_16_64_64_2", "poly_mm_m3_idx_q8_0_32_64_64_4",
        "poly_mm_m3_iq3_xxs_8_64_64_2", "poly_mm_m3_iq3_xxs_16_64_64_2", "poly_mm_m3_iq3_xxs_32_64_64_4",
        "poly_mm_m3_idx_iq3_xxs_8_64_64_2", "poly_mm_m3_idx_iq3_xxs_16_64_64_2", "poly_mm_m3_idx_iq3_xxs_32_64_64_4",
        "poly_mm_m3_iq3_s_8_64_64_2", "poly_mm_m3_iq3_s_16_64_64_2", "poly_mm_m3_iq3_s_32_64_64_4",
        "poly_mm_m3_idx_iq3_s_8_64_64_2", "poly_mm_m3_idx_iq3_s_16_64_64_2", "poly_mm_m3_idx_iq3_s_32_64_64_4",
        // G0-3: Metal 3 Split-K dense GEMM + reduction
        "poly_gemm_m3_half_half_sk_64_32_4", "poly_gemm_m3_half_half_sk_32_64_4", "poly_gemm_m3_half_half_sk_64_64_4",
        "poly_gemm_m3_half_bfloat_f16_sk_64_32_4", "poly_gemm_m3_half_bfloat_f16_sk_32_64_4", "poly_gemm_m3_half_bfloat_f16_sk_64_64_4",
        "poly_gemm_m3_sk_reduce",
    };
    for (const char* fn_name : required_fns) {
        MTL::Function* fn = lib->newFunction(NS::String::string(fn_name, NS::UTF8StringEncoding));
        if (!fn) {
            std::printf("FAIL: MSL 3.1 library missing function %s\n", fn_name);
            ++bad;
            continue;
        }
        MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
        fn->release();
        if (!pso) {
            std::printf("FAIL: MSL 3.1 pipeline creation failed for %s: %s\n",
                        fn_name, err ? err->localizedDescription()->utf8String() : "unknown");
            ++bad;
            continue;
        }
        pso->release();
    }
    for (const char* fn_name : new_g0_fns) {
        MTL::Function* fn = lib->newFunction(NS::String::string(fn_name, NS::UTF8StringEncoding));
        if (!fn) {
            std::printf("FAIL: MSL 3.1 library missing G0 function %s\n", fn_name);
            ++bad;
            continue;
        }
        MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
        fn->release();
        if (!pso) {
            std::printf("FAIL: MSL 3.1 pipeline creation failed for %s: %s\n",
                        fn_name, err ? err->localizedDescription()->utf8String() : "unknown");
            ++bad;
            continue;
        }
        if (pso->maxTotalThreadsPerThreadgroup() < 128) {
            std::printf("FAIL: %s maxTotalThreadsPerThreadgroup=%lu (< 128)\n",
                        fn_name, (unsigned long) pso->maxTotalThreadsPerThreadgroup());
            ++bad;
        }
        pso->release();
    }
    lib->release();
    pool->release();
    std::printf("[1/4] MSL 3.1 compile gate: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 2. Backend switching & Metal 4-only feature guards
int test_backend_guards() {
    int bad = 0;
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    md::set_mm_backend_for_test(1);
    if (md::mm_backend() != md::MmBackend::Metal3Simdgroup || std::string(md::mm_backend_name()) != "m3") {
        std::printf("FAIL: expected Metal3Simdgroup (m3), got %s\n", md::mm_backend_name());
        ++bad;
    }
    if (!md::mm_rows(32) || !md::mm_rows(96) || md::mm_rows(16) || !md::mm_gemm_ready()) {
        std::printf("FAIL: mm_rows/mm_gemm_ready mismatch on m3\n");
        ++bad;
    }

    // Force Metal 4-only toggles ON and assert they remain strictly OFF under Metal3Simdgroup.
    md::set_dense_i8_mode(2, true);
    md::set_moe_i8_override_for_test(1, true, 16);
    md::set_mpp_overrides_for_test(1, 1, 8, 1, 1);

    if (md::dense_i8_x_cache_active()) {
        std::printf("FAIL: dense_i8 remained active under Metal3Simdgroup\n");
        ++bad;
    }
    if (md::metal_moe_i8_mode() != md::MoeI8Mode::Off || md::metal_moe_i8_active()) {
        std::printf("FAIL: moe_i8 remained active under Metal3Simdgroup\n");
        ++bad;
    }
    if (md::coop_k4() || md::moe_mpp_enabled() || md::gemm64_enabled() ||
        p::metal_moe_mpp_ready_for(12, 12, 64, 2048, 1024)) {
        std::printf("FAIL: moe_mpp/coop_k4/gemm64 remained active under Metal3Simdgroup\n");
        ++bad;
    }

    md::set_dense_i8_mode(-1);
    md::set_moe_i8_override_for_test(-1, false);
    md::set_mpp_overrides_for_test(-1, -1, -1, -1, -1);

    md::set_mm_backend_for_test(0);
    if (md::mm_backend() != md::MmBackend::None || std::string(md::mm_backend_name()) != "scalar" ||
        md::mm_rows(64) || md::mm_gemm_ready()) {
        std::printf("FAIL: scalar backend override failed\n");
        ++bad;
    }

    // STRATA_METAL_M3_BF16_F16: explicit env > metal_tier_defaults_now().m3_bf16_f16 (runtime-gated to
    // Metal3Simdgroup unless STRATA_METAL_M3_BROAD_OPT=1), honors test overrides (0/1/-1), and autotune=0 rollback.
    const int env_bf16_f16_tri = md::parse_optional_bool_str(std::getenv("STRATA_METAL_M3_BF16_F16"));
    const bool tier_bf16_f16 =
        md::metal_tier_defaults_now().m3_bf16_f16 &&
        (md::metal_m3_broad_opt_enabled() || md::mm_backend() == md::MmBackend::Metal3Simdgroup);
    const bool env_bf16_f16_on = md::resolve_metal_bool_override(env_bf16_f16_tri, tier_bf16_f16);
    if (md::metal_m3_bf16_f16_enabled() != env_bf16_f16_on) {
        std::printf("FAIL: metal_m3_bf16_f16_enabled initial state mismatch (expected %d, got %d)\n",
                    int(env_bf16_f16_on), int(md::metal_m3_bf16_f16_enabled()));
        ++bad;
    }
    md::set_metal_m3_bf16_f16_for_test(0);
    if (md::metal_m3_bf16_f16_enabled()) {
        std::printf("FAIL: set_metal_m3_bf16_f16_for_test(0) did not disable fast path\n");
        ++bad;
    }
    md::set_metal_m3_bf16_f16_for_test(1);
    if (!md::metal_m3_bf16_f16_enabled()) {
        std::printf("FAIL: set_metal_m3_bf16_f16_for_test(1) did not enable fast path\n");
        ++bad;
    }
    md::set_metal_m3_bf16_f16_for_test(-1);
    if (md::metal_m3_bf16_f16_enabled() != env_bf16_f16_on) {
        std::printf("FAIL: set_metal_m3_bf16_f16_for_test(-1) did not restore env/tier default\n");
        ++bad;
    }
    if (env_bf16_f16_tri < 0) {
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
        const md::MetalHwTopo m3_24g = make_topo(10, 24, 15);
        for (const md::MetalHwTopo& synth : {m1_max_64g, m3_24g}) {
            md::set_hw_topo_override_for_test(&synth);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_m3_broad_opt_override_for_test(0);
            if (md::metal_m3_bf16_f16_enabled()) {
                std::printf("FAIL: metal_m3_bf16_f16_enabled unexpectedly on with m3_broad_opt=0 (gen=%d)\n",
                            synth.gpu_gen);
                ++bad;
            }
            md::set_metal_m3_broad_opt_override_for_test(1);
            if (!md::metal_m3_bf16_f16_enabled()) {
                std::printf("FAIL: set_metal_m3_broad_opt_override_for_test(1) did not enable metal_m3_bf16_f16 (gen=%d)\n",
                            synth.gpu_gen);
                ++bad;
            }
            md::set_metal_m3_bf16_f16_for_test(0);
            if (md::metal_m3_bf16_f16_enabled()) {
                std::printf("FAIL: set_metal_m3_bf16_f16_for_test(0) did not roll back under m3_broad_opt=1 (gen=%d)\n",
                            synth.gpu_gen);
                ++bad;
            }
            md::set_metal_m3_bf16_f16_for_test(-1);
            md::set_metal_autotune_override_for_test(0);
            if (md::metal_m3_bf16_f16_enabled()) {
                std::printf("FAIL: autotune=0 did not roll back metal_m3_bf16_f16 under m3_broad_opt=1 (gen=%d)\n",
                            synth.gpu_gen);
                ++bad;
            }
        }
        md::set_metal_m3_bf16_f16_for_test(-1);
        md::set_metal_m3_broad_opt_override_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }

    md::set_mm_backend_for_test(-1);
    std::printf("[2/4] Backend & M4-only guards: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 2b. Unified STRATA_METAL_FORCE_M3 pure Metal 3 fallback guards across all MPP paths
int test_force_m3_full_fallback_guards(bool has_m4) {
    int bad = 0;
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    md::set_mm_backend_for_test(-1);
    md::set_metal_force_m3_override_for_test(1);

    // Force opt-in MPP switches ON and verify STRATA_METAL_FORCE_M3 suppresses every single one.
    md::set_dense_i8_mode(2, true);
    md::set_moe_i8_override_for_test(1, true, 16);
    md::set_mpp_overrides_for_test(1, 1, 8, 1, 1);
    md::set_prefill_a10_for_test(1, 1, false);
    p::metal_dense_a10_set_override(1);
    p::metal_a10_1pass_fuse_set_override(1);
    p::metal_dense_a10_b32_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_b32_set_override(1);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_prefill_a10_gdn_set_override(1);
    p::metal_moe_a10_b64_set_override(1);
    p::metal_moe_a10_b64_indirect_set_override(1);
    p::metal_moe_mpp_a10_set_override(4);
    p::metal_router_a10_set_override(1);
    p::metal_qsa_decode_shared_pfx_set_override(1);
    p::metal_qsa_a10_nvfp4_mpp_set_override(1);
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);
    p::metal_qsa_score_r256_set_override(1);
    p::metal_qsa_score_r256_grouped_set_override(1);
    p::set_qsa_decode_u16_for_test(1);
    md::df2_a10_set_override(1);
    md::df2_attn_mpp_set_override(1);
    md::df2_ctx_mpp_set_override(1);
    p::metal_df2_batch_a10_mpp_set_override(1);
    p::metal_df2_attn_1pass_set_override(1);
    p::metal_df2_ring_cow_set_override(1);
    p::metal_df2_large_m_set_override(1);

    auto lower_env = [](const char* name) -> std::string {
        const char* raw = std::getenv(name);
        if (!raw) return {};
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    const std::string mm_env = lower_env("STRATA_METAL_MM_BACKEND");
    const bool env_scalar = (mm_env == "scalar");

    auto check_all_gates = [&](const char* topo_tag) {
        if (!env_scalar && md::mm_backend() != md::MmBackend::Metal3Simdgroup) {
            std::printf("FAIL [%s]: force_m3 expected Metal3Simdgroup, got %s\n", topo_tag, md::mm_backend_name());
            ++bad;
        }
        if (md::mm_backend() == md::MmBackend::Metal4Mpp) {
            std::printf("FAIL [%s]: force_m3 allowed Metal4Mpp\n", topo_tag);
            ++bad;
        }
        const std::string flash_name = md::metal_flash_backend_name();
        if (flash_name == "metal4" || (flash_name != "metal3-mma" && flash_name != "scalar")) {
            std::printf("FAIL [%s]: force_m3 unexpected flash backend '%s'\n", topo_tag, flash_name.c_str());
            ++bad;
        }
        auto expect_false = [&](bool v, const char* what) {
            if (v) {
                std::printf("FAIL [%s]: force_m3 %s remained true\n", topo_tag, what);
                ++bad;
            }
        };
        expect_false(md::coop_k4(), "coop_k4");
        expect_false(md::dense_i8_x_cache_active(), "dense_i8_x_cache_active");
        expect_false(md::metal_moe_i8_active(), "metal_moe_i8_active");
        expect_false(p::metal_moe_mpp_ready_for(12, 12, 64, 2048, 1024), "metal_moe_mpp_ready_for");
        expect_false(p::metal_dense_a10_enabled(), "metal_dense_a10_enabled");
        expect_false(p::metal_a10_1pass_fuse_enabled(), "metal_a10_1pass_fuse_enabled");
        expect_false(p::metal_gr_a10_enabled(), "metal_gr_a10_enabled");
        expect_false(p::metal_moe_a10_enabled(), "metal_moe_a10_enabled");
        expect_false(p::metal_router_a10_enabled(), "metal_router_a10_enabled");
        expect_false(p::metal_planar_pack_a10_available(), "metal_planar_pack_a10_available");
        expect_false(p::metal_qsa_decode_shared_pfx_enabled(), "metal_qsa_decode_shared_pfx_enabled");
        expect_false(p::q4_metal_qsa_decode_u16_enabled(), "q4_metal_qsa_decode_u16_enabled");
        expect_false(p::nemochonk_metal::mpp_ready(), "nemochonk_metal::mpp_ready");
        expect_false(md::df2_a10_enabled(), "df2_a10_enabled");
        expect_false(md::df2_attn_mpp_enabled(), "df2_attn_mpp_enabled");
        expect_false(md::df2_ctx_mpp_enabled(), "df2_ctx_mpp_enabled");
        expect_false(p::metal_prefill_a10_gdn_enabled(), "metal_prefill_a10_gdn_enabled");
        expect_false(p::metal_prefill_a10_gr_enabled(), "metal_prefill_a10_gr_enabled");
        expect_false(p::metal_prefill_gr_f16_enabled(), "metal_prefill_gr_f16_enabled");
        expect_false(p::metal_moe_mpp_a10_enabled(), "metal_moe_mpp_a10_enabled");
        expect_false(p::metal_dense_a10_b32_enabled(), "metal_dense_a10_b32_enabled");
        expect_false(p::metal_gr_a10_b32_enabled(), "metal_gr_a10_b32_enabled");
        expect_false(p::metal_moe_a10_b64_enabled(), "metal_moe_a10_b64_enabled");
        expect_false(md::moe_a10_b64_indirect_enabled(), "moe_a10_b64_indirect_enabled");
        expect_false(p::metal_df2_batch_a10_mpp_enabled(), "metal_df2_batch_a10_mpp_enabled");
        expect_false(p::metal_df2_attn_1pass_enabled(), "metal_df2_attn_1pass_enabled");
        expect_false(p::metal_df2_ring_cow_enabled(), "metal_df2_ring_cow_enabled");
        expect_false(p::metal_df2_large_m_enabled(), "metal_df2_large_m_enabled");
        expect_false(p::metal_qsa_a10_nvfp4_mpp_enabled(), "metal_qsa_a10_nvfp4_mpp_enabled");
        expect_false(p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "metal_qsa_a10_nvfp4_pfx_f16_enabled");
        expect_false(p::metal_qsa_score_r256_enabled(), "metal_qsa_score_r256_enabled");
        expect_false(p::metal_qsa_score_r256_grouped_enabled(), "metal_qsa_score_r256_grouped_enabled");
        expect_false(md::qsa_score_r256_mpp_ready(), "qsa_score_r256_mpp_ready");
    };

    // 1. Live host topology
    check_all_gates("live");

    // 2. Simulated Apple10 64 GiB and 96 GiB topologies (genuinely exercises Apple10 gates on M1-M4 hosts)
    md::MetalHwTopo sim_a10{};
    sim_a10.is_apple10 = true;
    sim_a10.gpu_gen = 17;
    sim_a10.gpu_cores = 20;
    sim_a10.host_ram_bytes = uint64_t(64) << 30;
    md::set_hw_topo_override_for_test(&sim_a10);
    check_all_gates("sim_a10_64g");

    sim_a10.host_ram_bytes = uint64_t(96) << 30;
    md::set_hw_topo_override_for_test(&sim_a10);
    check_all_gates("sim_a10_96g");

    sim_a10.gpu_cores = 64;
    sim_a10.host_ram_bytes = uint64_t(256) << 30;
    md::set_hw_topo_override_for_test(&sim_a10);
    check_all_gates("sim_a10_ultra_256g");

    md::set_hw_topo_override_for_test(nullptr);

    // Restore all opt-in overrides before default-Ultra force_m3 and reversibility checks.
    p::metal_df2_large_m_set_override(-1);
    p::metal_df2_ring_cow_set_override(-1);
    p::metal_df2_attn_1pass_set_override(-1);
    p::metal_df2_batch_a10_mpp_set_override(-1);
    md::df2_ctx_mpp_set_override(-1);
    md::df2_attn_mpp_set_override(-1);
    md::df2_a10_set_override(-1);
    p::set_qsa_decode_u16_for_test(-1);
    p::metal_qsa_score_r256_grouped_set_override(-1);
    p::metal_qsa_score_r256_set_override(-1);
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    p::metal_qsa_decode_shared_pfx_set_override(-1);
    p::metal_router_a10_set_override(-1);
    p::metal_moe_mpp_a10_set_override(-1);
    p::metal_moe_a10_b64_indirect_set_override(-1);
    p::metal_moe_a10_b64_set_override(-1);
    p::metal_prefill_a10_gdn_set_override(-1);
    p::metal_prefill_a10_gr_set_override(-1);
    p::metal_gr_a10_b32_set_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_b32_set_override(-1);
    p::metal_a10_1pass_fuse_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    md::set_prefill_a10_for_test(-1, -1, false);
    md::set_mpp_overrides_for_test(-1, -1, -1, -1, -1);
    md::set_moe_i8_override_for_test(-1, false);
    md::set_dense_i8_mode(-1);

    // 2b. Verify apple10-ultra-96g+ graduated defaults stay fail-closed under force_m3=1 with overrides reset (-1).
    md::set_hw_topo_override_for_test(&sim_a10);
    md::set_metal_autotune_override_for_test(1);
    check_all_gates("sim_a10_ultra_256g_defaults");
    md::set_metal_autotune_override_for_test(-1);
    md::set_hw_topo_override_for_test(nullptr);

    // 3. Dynamic reversibility check (catches static-cache poisoning when force_m3 is toggled off)
    md::set_metal_force_m3_override_for_test(0);
    if (has_m4) {
        if (mm_env != "m3" && mm_env != "scalar" && md::mm_backend() != md::MmBackend::Metal4Mpp) {
            std::printf("FAIL [reversibility]: expected Metal4Mpp after force_m3=0, got %s\n", md::mm_backend_name());
            ++bad;
        }
        const char* no_mpp_flash = std::getenv("STRATA_METAL_FLASH_NO_MPP");
        if (!(no_mpp_flash && std::string(no_mpp_flash) == "1") &&
            std::string(md::metal_flash_backend_name()) != "metal4") {
            std::printf("FAIL [reversibility]: expected metal4 flash backend after force_m3=0, got %s\n",
                        md::metal_flash_backend_name());
            ++bad;
        }
        if (md::hw_topo().is_apple10 && !md::qsa_score_r256_mpp_ready()) {
            std::printf("FAIL [reversibility]: expected qsa_score_r256_mpp_ready() true on Apple10 after force_m3=0\n");
            ++bad;
        }
    }

    md::set_metal_force_m3_override_for_test(-1);
    md::set_mm_backend_for_test(-1);

    std::printf("[2b/4] STRATA_METAL_FORCE_M3 full fallback guards: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 3. mm_gemm_ex parity across F16, F16_BF16, BF16, F32 for aligned & unaligned shapes
int test_gemm_parity(g::Stream stream, bool has_m4) {
    int bad = 0;
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    struct Shape { int m, n, k; };
    const std::vector<Shape> shapes = {
        {1, 17, 32},   {7, 32, 64},   {8, 64, 96},   {13, 129, 32},
        {16, 256, 64}, {31, 64, 96},  {32, 129, 256}, {65, 17, 32},
        {65, 65, 64},  {128, 256, 256},
        // Non-multiple-of-32 K tails (scalar/partial vec4 K loads)
        {9, 35, 1},    {17, 70, 17},  {33, 130, 33}, {66, 65, 65},
    };

    const md::GemmPrec precs[] = {
        md::GemmPrec::F16, md::GemmPrec::F16_BF16, md::GemmPrec::BF16, md::GemmPrec::F32
    };
    const char* prec_names[] = {"F16", "F16_BF16", "BF16", "F32"};

    md::set_metal_m3_bf16_f16_for_test(0);
    for (int pi = 0; pi < 4; ++pi) {
        const md::GemmPrec prec = precs[pi];
        const bool a_is_f32 = (prec == md::GemmPrec::F32);
        const bool a_is_bf16 = (prec == md::GemmPrec::BF16);
        const bool b_is_f32 = (prec == md::GemmPrec::F32);
        const bool b_is_bf16 = (prec == md::GemmPrec::F16_BF16 || prec == md::GemmPrec::BF16);
        const float tol = (prec == md::GemmPrec::F32) ? 2e-5f : 5e-4f;

        for (const Shape& sh : shapes) {
            auto af = values(size_t(sh.m) * size_t(sh.k), 0.55f);
            auto bf = values(size_t(sh.n) * size_t(sh.k), 0.45f);
            // Distinct phase for B so A != B
            for (size_t i = 0; i < bf.size(); ++i) bf[i] = 0.45f * std::cos(float(i) * 0.23f - 0.41f);

            std::vector<float> a_ref(af.size()), b_ref(bf.size());
            std::vector<uint8_t> a_raw, b_raw;

            if (a_is_f32) {
                a_ref = af;
                a_raw.resize(af.size() * 4);
                std::memcpy(a_raw.data(), af.data(), a_raw.size());
            } else if (a_is_bf16) {
                a_raw.resize(af.size() * 2);
                auto* dst = reinterpret_cast<uint16_t*>(a_raw.data());
                for (size_t i = 0; i < af.size(); ++i) { dst[i] = float_to_bf16(af[i]); a_ref[i] = bf16_to_float(dst[i]); }
            } else {
                a_raw.resize(af.size() * 2);
                auto* dst = reinterpret_cast<_Float16*>(a_raw.data());
                for (size_t i = 0; i < af.size(); ++i) { dst[i] = _Float16(af[i]); a_ref[i] = float(dst[i]); }
            }

            if (b_is_f32) {
                b_ref = bf;
                b_raw.resize(bf.size() * 4);
                std::memcpy(b_raw.data(), bf.data(), b_raw.size());
            } else if (b_is_bf16) {
                b_raw.resize(bf.size() * 2);
                auto* dst = reinterpret_cast<uint16_t*>(b_raw.data());
                for (size_t i = 0; i < bf.size(); ++i) { dst[i] = float_to_bf16(bf[i]); b_ref[i] = bf16_to_float(dst[i]); }
            } else {
                b_raw.resize(bf.size() * 2);
                auto* dst = reinterpret_cast<_Float16*>(b_raw.data());
                for (size_t i = 0; i < bf.size(); ++i) { dst[i] = _Float16(bf[i]); b_ref[i] = float(dst[i]); }
            }

            // Extra guard floats past M*N to catch any OOB write on edge tiles
            const size_t y_elems = size_t(sh.m) * size_t(sh.n);
            const size_t guard_elems = 128;
            Buffer da(a_raw.size()), db(b_raw.size()), dy((y_elems + guard_elems) * sizeof(float));
            da.put(a_raw.data(), a_raw.size());
            db.put(b_raw.data(), b_raw.size());
            std::vector<float> init_y(y_elems + guard_elems, -777.25f);
            dy.put(init_y.data(), init_y.size() * sizeof(float));

            md::set_mm_backend_for_test(1);
            if (!md::mm_gemm_ex(da.ptr, db.ptr, dy.as(), sh.m, sh.n, sh.k, prec, stream)) {
                std::printf("FAIL: mm_gemm_ex returned false on m3 for %s %dx%dx%d\n",
                            prec_names[pi], sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(stream));
            auto got_full = dy.read(y_elems + guard_elems);
            for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                if (got_full[i] != -777.25f) {
                    std::printf("FAIL: OOB write at +%zu for %s %dx%dx%d (got %g)\n",
                                i - y_elems, prec_names[pi], sh.m, sh.n, sh.k, got_full[i]);
                    ++bad;
                    break;
                }
            }
            std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(y_elems));

            std::vector<float> ref(y_elems, 0.0f);
            for (int r = 0; r < sh.m; ++r) {
                for (int c = 0; c < sh.n; ++c) {
                    double sum = 0.0;
                    for (int i = 0; i < sh.k; ++i) {
                        sum += double(a_ref[size_t(r) * size_t(sh.k) + size_t(i)]) *
                               double(b_ref[size_t(c) * size_t(sh.k) + size_t(i)]);
                    }
                    ref[size_t(r) * size_t(sh.n) + size_t(c)] = float(sum);
                }
            }

            int mismatches = 0;
            float max_err = 0.0f;
            for (size_t i = 0; i < y_elems; ++i) {
                const float d = std::abs(got[i] - ref[i]);
                max_err = std::max(max_err, d);
                if (!std::isfinite(got[i]) || d > tol * (1.0f + std::abs(ref[i]))) ++mismatches;
            }
            if (mismatches > 0) {
                std::printf("FAIL: mm_gemm_ex m3 %s %dx%dx%d: %d mismatches, max err %g\n",
                            prec_names[pi], sh.m, sh.n, sh.k, mismatches, max_err);
                bad += mismatches;
            }

            // Cross-check m3 vs m4 on representative shapes if Metal 4 is present
            if (has_m4 && sh.m == 128 && sh.n == 256 && sh.k == 256) {
                Buffer dy4(y_elems * sizeof(float));
                md::set_mm_backend_for_test(2);
                if (md::mm_gemm_ex(da.ptr, db.ptr, dy4.as(), sh.m, sh.n, sh.k, prec, stream)) {
                    ck(g::stream_synchronize(stream));
                    auto got4 = dy4.read(y_elems);
                    const float m4_tol = (prec == md::GemmPrec::F32) ? 2e-5f : 2e-3f;
                    int d4 = 0;
                    float me4 = 0.0f;
                    for (size_t i = 0; i < y_elems; ++i) {
                        const float d = std::abs(got[i] - got4[i]);
                        me4 = std::max(me4, d);
                        if (!std::isfinite(got4[i]) || d > m4_tol * (1.0f + std::abs(got4[i]))) ++d4;
                    }
                    if (d4 > 0) {
                        std::printf("FAIL: mm_gemm_ex m3 vs m4 %s %dx%dx%d: %d mismatches, max diff %g\n",
                                    prec_names[pi], sh.m, sh.n, sh.k, d4, me4);
                        bad += d4;
                    }
                }
            }
        }
    }

    // 3b. Opt-in Metal 3 simdgroup_half8x8 fast path for GemmPrec::F16_BF16 (STRATA_METAL_M3_BF16_F16=1)
    {
        md::set_metal_m3_bf16_f16_for_test(1);
        std::vector<Shape> bf16_f16_shapes = shapes;
        // Ensure all 5 tile variants hit both interior aligned fast path and edge epilogue (incl. 16x32 & 64x64).
        bf16_f16_shapes.push_back({16, 32, 64});
        bf16_f16_shapes.push_back({128, 576, 64});
        bf16_f16_shapes.push_back({65, 513, 64});

        for (const Shape& sh : bf16_f16_shapes) {
            auto af = values(size_t(sh.m) * size_t(sh.k), 0.55f);
            auto bf = values(size_t(sh.n) * size_t(sh.k), 0.45f);
            for (size_t i = 0; i < bf.size(); ++i) bf[i] = 0.45f * std::cos(float(i) * 0.23f - 0.41f);

            std::vector<float> a_ref(af.size()), b_ref(bf.size());
            std::vector<uint8_t> a_raw(af.size() * 2), b_raw(bf.size() * 2);
            auto* a_dst = reinterpret_cast<_Float16*>(a_raw.data());
            for (size_t i = 0; i < af.size(); ++i) {
                a_dst[i] = _Float16(af[i]);
                a_ref[i] = float(a_dst[i]);
            }
            auto* b_dst = reinterpret_cast<uint16_t*>(b_raw.data());
            for (size_t i = 0; i < bf.size(); ++i) {
                b_dst[i] = float_to_bf16(bf[i]);
                b_ref[i] = bf16_to_float(b_dst[i]);
            }

            const size_t y_elems = size_t(sh.m) * size_t(sh.n);
            const size_t guard_elems = 128;
            Buffer da(a_raw.size()), db(b_raw.size()), dy((y_elems + guard_elems) * sizeof(float));
            da.put(a_raw.data(), a_raw.size());
            db.put(b_raw.data(), b_raw.size());
            std::vector<float> init_y(y_elems + guard_elems, -777.25f);
            dy.put(init_y.data(), init_y.size() * sizeof(float));

            md::set_mm_backend_for_test(1);
            if (!md::mm_gemm_ex(da.ptr, db.ptr, dy.as(), sh.m, sh.n, sh.k, md::GemmPrec::F16_BF16, stream)) {
                std::printf("FAIL: mm_gemm_ex returned false on m3 F16_BF16_F16 %dx%dx%d\n", sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(stream));
            auto got_full = dy.read(y_elems + guard_elems);
            for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                if (got_full[i] != -777.25f) {
                    std::printf("FAIL: OOB write at +%zu for F16_BF16_F16 %dx%dx%d (got %g)\n",
                                i - y_elems, sh.m, sh.n, sh.k, got_full[i]);
                    ++bad;
                    break;
                }
            }
            std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(y_elems));

            std::vector<float> ref(y_elems, 0.0f);
            for (int r = 0; r < sh.m; ++r) {
                for (int c = 0; c < sh.n; ++c) {
                    double sum = 0.0;
                    for (int i = 0; i < sh.k; ++i) {
                        sum += double(a_ref[size_t(r) * size_t(sh.k) + size_t(i)]) *
                               double(b_ref[size_t(c) * size_t(sh.k) + size_t(i)]);
                    }
                    ref[size_t(r) * size_t(sh.n) + size_t(c)] = float(sum);
                }
            }

            int mismatches = 0;
            float max_err = 0.0f;
            for (size_t i = 0; i < y_elems; ++i) {
                const float d = std::abs(got[i] - ref[i]);
                max_err = std::max(max_err, d);
                if (!std::isfinite(got[i]) || d > 5e-4f * (1.0f + std::abs(ref[i]))) ++mismatches;
            }
            if (mismatches > 0) {
                std::printf("FAIL: mm_gemm_ex m3 F16_BF16_F16 %dx%dx%d: %d mismatches, max err %g\n",
                            sh.m, sh.n, sh.k, mismatches, max_err);
                bad += mismatches;
            }

            if (has_m4 && sh.m == 128 && sh.n == 256 && sh.k == 256) {
                Buffer dy4(y_elems * sizeof(float));
                md::set_mm_backend_for_test(2);
                if (md::mm_gemm_ex(da.ptr, db.ptr, dy4.as(), sh.m, sh.n, sh.k, md::GemmPrec::F16_BF16, stream)) {
                    ck(g::stream_synchronize(stream));
                    auto got4 = dy4.read(y_elems);
                    int d4 = 0;
                    float me4 = 0.0f;
                    for (size_t i = 0; i < y_elems; ++i) {
                        const float d = std::abs(got[i] - got4[i]);
                        me4 = std::max(me4, d);
                        if (!std::isfinite(got4[i]) || d > 2e-3f * (1.0f + std::abs(got4[i]))) ++d4;
                    }
                    if (d4 > 0) {
                        std::printf("FAIL: mm_gemm_ex m3 F16_BF16_F16 vs m4 %dx%dx%d: %d mismatches, max diff %g\n",
                                    sh.m, sh.n, sh.k, d4, me4);
                        bad += d4;
                    }
                }
            }
        }

        // Unaligned pointer (+2 B) check forcing a.pad == 0 general fallback on an aligned-K shape (64x64x64)
        {
            const int m = 64, n = 64, k = 64;
            auto af = values(size_t(m) * size_t(k), 0.55f);
            auto bf = values(size_t(n) * size_t(k), 0.45f);
            for (size_t i = 0; i < bf.size(); ++i) bf[i] = 0.45f * std::cos(float(i) * 0.29f + 0.13f);
            std::vector<float> a_ref(af.size()), b_ref(bf.size());
            std::vector<uint8_t> a_raw(af.size() * 2 + 2, 0), b_raw(bf.size() * 2 + 2, 0);
            auto* a_dst = reinterpret_cast<_Float16*>(a_raw.data() + 2);
            for (size_t i = 0; i < af.size(); ++i) {
                a_dst[i] = _Float16(af[i]);
                a_ref[i] = float(a_dst[i]);
            }
            auto* b_dst = reinterpret_cast<uint16_t*>(b_raw.data() + 2);
            for (size_t i = 0; i < bf.size(); ++i) {
                b_dst[i] = float_to_bf16(bf[i]);
                b_ref[i] = bf16_to_float(b_dst[i]);
            }
            const size_t y_elems = size_t(m) * size_t(n);
            const size_t guard_elems = 128;
            Buffer da(a_raw.size()), db(b_raw.size()), dy((y_elems + guard_elems) * sizeof(float));
            da.put(a_raw.data(), a_raw.size());
            db.put(b_raw.data(), b_raw.size());
            std::vector<float> init_y(y_elems + guard_elems, -777.25f);
            dy.put(init_y.data(), init_y.size() * sizeof(float));

            md::set_mm_backend_for_test(1);
            const void* a_unaligned = static_cast<const uint8_t*>(da.ptr) + 2;
            const void* b_unaligned = static_cast<const uint8_t*>(db.ptr) + 2;
            if (!md::mm_gemm_ex(a_unaligned, b_unaligned, dy.as(), m, n, k, md::GemmPrec::F16_BF16, stream)) {
                std::printf("FAIL: mm_gemm_ex returned false on m3 F16_BF16_F16 unaligned +2B 64x64x64\n");
                ++bad;
            } else {
                ck(g::stream_synchronize(stream));
                auto got_full = dy.read(y_elems + guard_elems);
                for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                    if (got_full[i] != -777.25f) {
                        std::printf("FAIL: OOB write at +%zu for F16_BF16_F16 unaligned +2B 64x64x64 (got %g)\n",
                                    i - y_elems, got_full[i]);
                        ++bad;
                        break;
                    }
                }
                std::vector<float> ref(y_elems, 0.0f);
                for (int r = 0; r < m; ++r) {
                    for (int c = 0; c < n; ++c) {
                        double sum = 0.0;
                        for (int i = 0; i < k; ++i) {
                            sum += double(a_ref[size_t(r) * size_t(k) + size_t(i)]) *
                                   double(b_ref[size_t(c) * size_t(k) + size_t(i)]);
                        }
                        ref[size_t(r) * size_t(n) + size_t(c)] = float(sum);
                    }
                }
                int mismatches = 0;
                float max_err = 0.0f;
                for (size_t i = 0; i < y_elems; ++i) {
                    const float d = std::abs(got_full[i] - ref[i]);
                    max_err = std::max(max_err, d);
                    if (!std::isfinite(got_full[i]) || d > 5e-4f * (1.0f + std::abs(ref[i]))) ++mismatches;
                }
                if (mismatches > 0) {
                    std::printf("FAIL: mm_gemm_ex m3 F16_BF16_F16 unaligned +2B 64x64x64: %d mismatches, max err %g\n",
                                mismatches, max_err);
                    bad += mismatches;
                }
            }
        }

        // Extreme BF16 weight clamp check (+/-1e10f weights with mixed 0.0f and non-zero activations -> 0 NaN/Inf)
        const std::vector<Shape> extreme_shapes = {{64, 64, 64}, {17, 35, 35}};
        for (const Shape& sh : extreme_shapes) {
            std::vector<_Float16> a_h(size_t(sh.m) * size_t(sh.k));
            std::vector<uint16_t> b_bf(size_t(sh.n) * size_t(sh.k));
            std::vector<float> a_ref(a_h.size()), b_ref(b_bf.size());
            for (int r = 0; r < sh.m; ++r) {
                for (int i = 0; i < sh.k; ++i) {
                    const size_t idx = size_t(r) * size_t(sh.k) + size_t(i);
                    float av = 0.0f;
                    if (r % 3 != 0 && ((r + i) & 1) == 0) {
                        av = ((i & 2) == 0) ? 1e-3f : -1e-3f;
                    }
                    a_h[idx] = _Float16(av);
                    a_ref[idx] = float(a_h[idx]);
                }
            }
            for (size_t i = 0; i < b_bf.size(); ++i) {
                float bv = 0.25f;
                switch (i % 6) {
                    case 0: bv = 1e10f; break;
                    case 1: bv = -1e10f; break;
                    case 2: bv = 3e38f; break;
                    case 3: bv = -3e38f; break;
                    case 4: bv = 0.5f; break;
                    default: bv = -0.25f; break;
                }
                b_bf[i] = float_to_bf16(bv);
                const float clamped = std::clamp(bf16_to_float(b_bf[i]), -65504.0f, 65504.0f);
                b_ref[i] = float(_Float16(clamped));
            }
            const size_t y_elems = size_t(sh.m) * size_t(sh.n);
            const size_t guard_elems = 128;
            Buffer da(a_h.size() * 2), db(b_bf.size() * 2), dy((y_elems + guard_elems) * sizeof(float));
            da.put(a_h.data(), a_h.size() * 2);
            db.put(b_bf.data(), b_bf.size() * 2);
            std::vector<float> init_y(y_elems + guard_elems, -777.25f);
            dy.put(init_y.data(), init_y.size() * sizeof(float));

            md::set_mm_backend_for_test(1);
            if (!md::mm_gemm_ex(da.ptr, db.ptr, dy.as(), sh.m, sh.n, sh.k, md::GemmPrec::F16_BF16, stream)) {
                std::printf("FAIL: mm_gemm_ex returned false on m3 F16_BF16_F16 extreme %dx%dx%d\n", sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(stream));
            auto got_full = dy.read(y_elems + guard_elems);
            for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                if (got_full[i] != -777.25f) {
                    std::printf("FAIL: OOB write at +%zu for F16_BF16_F16 extreme %dx%dx%d (got %g)\n",
                                i - y_elems, sh.m, sh.n, sh.k, got_full[i]);
                    ++bad;
                    break;
                }
            }
            int nonfinite = 0;
            int mismatches = 0;
            float max_err = 0.0f;
            for (int r = 0; r < sh.m; ++r) {
                for (int c = 0; c < sh.n; ++c) {
                    double sum = 0.0;
                    for (int i = 0; i < sh.k; ++i) {
                        sum += double(a_ref[size_t(r) * size_t(sh.k) + size_t(i)]) *
                               double(b_ref[size_t(c) * size_t(sh.k) + size_t(i)]);
                    }
                    const float ref_v = float(sum);
                    const float got_v = got_full[size_t(r) * size_t(sh.n) + size_t(c)];
                    if (!std::isfinite(got_v)) {
                        ++nonfinite;
                    } else {
                        const float d = std::abs(got_v - ref_v);
                        max_err = std::max(max_err, d);
                        if (d > 5e-4f * (1.0f + std::abs(ref_v))) ++mismatches;
                    }
                }
            }
            if (nonfinite > 0 || mismatches > 0) {
                std::printf("FAIL: mm_gemm_ex m3 F16_BF16_F16 extreme %dx%dx%d: %d non-finite, %d mismatches, max err %g\n",
                            sh.m, sh.n, sh.k, nonfinite, mismatches, max_err);
                bad += nonfinite + mismatches;
            }
        }
        md::set_metal_m3_bf16_f16_for_test(-1);
    }

    md::set_mm_backend_for_test(-1);
    std::printf("[3/4] mm_gemm_ex parity (4 precs + F16_BF16_F16 fast path): %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 4. All 22 quantization types + Mmq::mul, Mmq::mul_at (offset & pointer table), poly_dq_m3, LayerDqCache
int test_quantized_m3_parity(g::Stream stream, bool has_m4) {
    int bad = 0;
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    md::set_mm_backend_for_test(1);

    p::Mmq mmq;

    // 4a. All 22 quant types: fused poly_mm_m3 (M = 1, 8, 16, 32, 64) + dense poly_dq_m3 + poly_gemm_m3 (M = 140)
    {
        const int bad_before = bad;
        const int ni = 256, no = 70;
        const int max_m = 140;
        auto wf = values(size_t(no) * size_t(ni), 0.5f);
        auto xf = values(size_t(max_m) * size_t(ni), 0.6f);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = 0.6f * std::cos(float(i) * 0.19f + 0.3f);

        Buffer dx(xf), qx(p::Mmq::q8_bytes(max_m, ni));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, ni, ni, max_m, stream);
        ck(g::stream_synchronize(stream));

        std::vector<float> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = float(_Float16(xf[i]));

        for (int type : kAll22Types) {
            std::vector<uint8_t> packed;
            std::vector<float> deq;
            quantize_and_dequant(type, no, ni, wf, packed, deq);
            Buffer dw(packed.size());
            dw.put(packed.data(), packed.size());

            // Precompute FP16-rounded weight matrix matching poly_mm / poly_dq
            std::vector<float> wh(deq.size());
            for (size_t i = 0; i < deq.size(); ++i) wh[i] = float(_Float16(deq[i]));

            const bool full_m_sweep = (type == 8 || type == 12 || type == 18 || type == 21 || type == 23 || type == 40);
            const std::vector<int> m_list = full_m_sweep
                ? std::vector<int>{1, 5, 8, 15, 16, 31, 32, 63, 64, 100, 140}
                : std::vector<int>{1, 8, 16, 32, 64, 140};

            for (int m : m_list) {
                Buffer dy(size_t(m) * size_t(no) * sizeof(float));
                ck(g::memset_async(dy.ptr, 0, size_t(m) * size_t(no) * sizeof(float), stream));
                md::set_mm_backend_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy.as(), no, stream);
                ck(g::stream_synchronize(stream));
                auto got = dy.read(size_t(m) * size_t(no));

                std::vector<float> ref(size_t(m) * size_t(no), 0.0f);
                for (int r = 0; r < m; ++r) {
                    for (int o = 0; o < no; ++o) {
                        double sum = 0.0;
                        for (int i = 0; i < ni; ++i) {
                            sum += double(wh[size_t(o) * size_t(ni) + size_t(i)]) *
                                   double(xh[size_t(r) * size_t(ni) + size_t(i)]);
                        }
                        ref[size_t(r) * size_t(no) + size_t(o)] = float(sum);
                    }
                }
                int mm = 0;
                float me = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const float d = std::abs(got[i] - ref[i]);
                    me = std::max(me, d);
                    if (!std::isfinite(got[i]) || d > 2e-4f * (1.0f + std::abs(ref[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: Mmq::mul m3 type=%s(%d) M=%d: %d mismatches, max err %g\n",
                                md::quant_name(type), type, m, mm, me);
                    bad += mm;
                }

                // Cross-check m3 vs m4 if Metal 4 is available (M=64 fused and M=140 dq+gemm)
                if (has_m4 && (m == 64 || m == 140)) {
                    Buffer dy4(size_t(m) * size_t(no) * sizeof(float));
                    md::set_mm_backend_for_test(2);
                    mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy4.as(), no, stream);
                    ck(g::stream_synchronize(stream));
                    auto got4 = dy4.read(size_t(m) * size_t(no));
                    int mm4 = 0;
                    float me4 = 0.0f;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        const float d = std::abs(got[i] - got4[i]);
                        me4 = std::max(me4, d);
                        if (!std::isfinite(got4[i]) || d > 2e-4f * (1.0f + std::abs(got4[i]))) ++mm4;
                    }
                    if (mm4 > 0) {
                        std::printf("FAIL: m3 vs m4 type=%s(%d) M=%d: %d mismatches, max diff %g\n",
                                    md::quant_name(type), type, m, mm4, me4);
                        bad += mm4;
                    }
                    md::set_mm_backend_for_test(1);
                }
            }
        }
        std::printf("  4a. All 22 quant types (fused poly_mm_m3 + dense poly_dq_m3/gemm): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 4b. K = 32 (non-64-aligned K, Metal 3 exclusive!), narrow N <= 32 (16x32x32x2), and indexed gather
    {
        const int ni = 32, no = 19, n_exp = 2, n_tok = 20;
        auto wf = values(size_t(n_exp) * size_t(no) * size_t(ni), 0.5f);
        auto xf = values(size_t(n_tok) * size_t(ni), 0.7f);
        Buffer dx(xf), qx(p::Mmq::q8_bytes(n_tok, ni));
        md::set_mm_backend_for_test(1);
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, ni, ni, n_tok, stream);
        ck(g::stream_synchronize(stream));
        std::vector<float> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = float(_Float16(xf[i]));

        for (int type : {8, 2, 39, 20}) {   // QK=32 types: q8_0, q4_0, mxfp4, iq4_nl
            std::vector<uint8_t> packed;
            std::vector<float> deq;
            quantize_and_dequant(type, n_exp * no, ni, wf, packed, deq);
            const size_t wb_one = k::native_mmvq_weight_bytes(type, ni, no);
            Buffer dw(packed.size());
            dw.put(packed.data(), packed.size());

            // (i) Contiguous single-matrix M=12, N=19 <= 32 -> hits poly_mm_m3_*_16_32_32_2!
            {
                const int m = 12;
                Buffer dy(size_t(m) * size_t(no) * sizeof(float));
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy.as(), no, stream);
                ck(g::stream_synchronize(stream));
                auto got = dy.read(size_t(m) * size_t(no));
                std::vector<float> ref(size_t(m) * size_t(no), 0.0f);
                for (int r = 0; r < m; ++r)
                    for (int o = 0; o < no; ++o) {
                        double s = 0.0;
                        for (int i = 0; i < ni; ++i)
                            s += double(float(_Float16(deq[size_t(o) * ni + i]))) * double(xh[size_t(r) * ni + i]);
                        ref[size_t(r) * no + o] = float(s);
                    }
                bad += compare(got, ref, "  4b. K=32 narrow N=19 (16x32)", 2e-4f);
            }

            // (ii) Batched indexed gather (from != nullptr) with K=32, bounds, ids, ld > no
            {
                std::vector<int32_t> bounds = {0, 11, 16};
                std::vector<int32_t> from(16), ids(16);
                for (int r = 0; r < 16; ++r) {
                    from[size_t(r)] = (r * 7 + 3) % n_tok;
                    ids[size_t(r)] = 15 - r;
                }
                const int ld = no + 5;
                Buffer db(bounds.size() * 4), df(from.size() * 4), di(ids.size() * 4);
                Buffer dy(size_t(16) * size_t(ld) * sizeof(float));
                db.put(bounds.data(), bounds.size() * 4);
                df.put(from.data(), from.size() * 4);
                di.put(ids.data(), ids.size() * 4);
                std::vector<float> init_y(size_t(16) * size_t(ld), -55.0f);
                dy.put(init_y.data(), init_y.size() * sizeof(float));

                mmq.mul(dw.ptr, type, no, ni, wb_one, n_exp, qx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                        n_tok, 11, dy.as(), ld, stream, df.as<int32_t>());
                ck(g::stream_synchronize(stream));
                auto got = dy.read(init_y.size());
                std::vector<float> ref = init_y;
                for (int r = 0; r < 16; ++r) {
                    const int e = (r < 11) ? 0 : 1;
                    const int src = from[size_t(r)];
                    const int dst = ids[size_t(r)];
                    for (int o = 0; o < no; ++o) {
                        double s = 0.0;
                        for (int i = 0; i < ni; ++i)
                            s += double(float(_Float16(deq[(size_t(e) * no + o) * ni + i]))) *
                                 double(xh[size_t(src) * ni + i]);
                        ref[size_t(dst) * ld + o] = float(s);
                    }
                }
                bad += compare(got, ref, "  4b. K=32 batched from/ids/ld", 2e-4f);
            }
        }
    }

    // 4c. Multi-buffer pointer table Mmq::mul_at(nullptr, d_ptrs, ...) + single-buffer offset Mmq::mul_at
    {
        const int bad_before = bad;
        const int ni = 256, no = 96, n_exp = 6;
        auto wf = values(size_t(n_exp) * size_t(no) * size_t(ni), 0.45f);

        struct CaseCfg {
            const char* name;
            std::vector<int32_t> counts;   // expert 2 is always empty (tests nullptr slot!)
            int32_t bound0;
            bool use_from;
        };
        const std::vector<CaseCfg> cases = {
            {"m3_ptrs_tm8_direct",   {5, 7, 0, 3, 8, 4},       2, false},
            {"m3_ptrs_tm16_direct",  {12, 9, 0, 16, 4, 11},    1, false},
            {"m3_ptrs_tm32_direct",  {25, 18, 0, 31, 7, 19},   0, false},
            {"m3_ptrs_tm64_direct",  {40, 12, 0, 65, 9, 33},   3, false},
            {"m3_ptrs_tm8_indexed",  {6, 4, 0, 8, 2, 5},       1, true},
            {"m3_ptrs_tm64_indexed", {36, 15, 0, 50, 11, 22},  0, true},
        };

        for (int type : {18, 12, 8, 40}) {  // iq3_xxs, q4_K, q8_0, nvfp4
            std::vector<uint8_t> packed;
            std::vector<float> deq;
            quantize_and_dequant(type, n_exp * no, ni, wf, packed, deq);
            const size_t wb_one = k::native_mmvq_weight_bytes(type, ni, no);
            const size_t wb_aligned = (wb_one + 15u) & ~size_t(15u);

            // Contiguous reference buffer
            std::vector<uint8_t> contig(size_t(n_exp) * wb_aligned, 0);
            for (int e = 0; e < n_exp; ++e) {
                std::memcpy(contig.data() + size_t(e) * wb_aligned, packed.data() + size_t(e) * wb_one, wb_one);
            }
            Buffer dw_contig(contig.size());
            dw_contig.put(contig.data(), contig.size());

            // Separate per-expert Metal allocations (multi-buffer pointer table with nullptr for empty expert 2!)
            std::vector<std::unique_ptr<Buffer>> sep_bufs(static_cast<size_t>(n_exp));
            std::vector<const void*> host_ptrs(size_t(n_exp), nullptr);
            for (int e = 0; e < n_exp; ++e) {
                if (e == 2) {
                    host_ptrs[size_t(e)] = nullptr;   // empty expert: must never be dereferenced
                    continue;
                }
                sep_bufs[size_t(e)] = std::make_unique<Buffer>(wb_one);
                sep_bufs[size_t(e)]->put(packed.data() + size_t(e) * wb_one, wb_one);
                host_ptrs[size_t(e)] = sep_bufs[size_t(e)]->ptr;
            }
            Buffer d_ptrs(size_t(n_exp) * sizeof(void*));
            d_ptrs.put(host_ptrs.data(), size_t(n_exp) * sizeof(void*));
            ck(g::metal::register_indirect(d_ptrs.ptr, host_ptrs.data(), size_t(n_exp)));

            // Single-buffer offset table
            std::vector<int64_t> offsets(size_t(n_exp), 0);
            for (int e = 0; e < n_exp; ++e) offsets[size_t(e)] = int64_t(size_t(e) * wb_aligned);
            Buffer d_at(size_t(n_exp) * sizeof(int64_t));
            d_at.put(offsets.data(), size_t(n_exp) * sizeof(int64_t));

            for (const auto& cc : cases) {
                std::vector<int32_t> bounds(size_t(n_exp) + 1, 0);
                bounds[0] = cc.bound0;
                int max_r = 0;
                for (int e = 0; e < n_exp; ++e) {
                    bounds[size_t(e) + 1] = bounds[size_t(e)] + cc.counts[size_t(e)];
                    max_r = std::max(max_r, cc.counts[size_t(e)]);
                }
                const int total_r = bounds[size_t(n_exp)];
                const int x_rows = cc.use_from ? 64 : total_r;
                auto x_in = values(size_t(x_rows) * size_t(ni), 0.65f);
                std::vector<int32_t> scatter_ids(size_t(total_r), 0);
                std::vector<int32_t> from_ids(size_t(total_r), 0);
                for (int r = 0; r < total_r; ++r) {
                    scatter_ids[size_t(r)] = r;
                    from_ids[size_t(r)] = (r * 17 + 5) % x_rows;
                }
                std::mt19937 perm_rng(12345 + uint32_t(type * 17 + total_r));
                std::shuffle(scatter_ids.begin(), scatter_ids.end(), perm_rng);
                const int ld = no + 13;
                Buffer dx_at(x_in), qx_at(p::Mmq::q8_bytes(x_rows, ni)),
                    db_at(bounds.size() * 4), ds_at(scatter_ids.size() * 4), df_at(from_ids.size() * 4),
                    y_contig(size_t(total_r) * size_t(ld) * 4),
                    y_off(size_t(total_r) * size_t(ld) * 4),
                    y_ptrs(size_t(total_r) * size_t(ld) * 4);
                db_at.put(bounds.data(), bounds.size() * 4);
                ds_at.put(scatter_ids.data(), scatter_ids.size() * 4);
                df_at.put(from_ids.data(), from_ids.size() * 4);
                md::set_mm_backend_for_test(1);
                p::Mmq::quantize(dx_at.as(), nullptr, qx_at.ptr, type, ni, ni, x_rows, stream);

                std::vector<float> init_y(size_t(total_r) * size_t(ld), -123.5f);
                y_contig.put(init_y.data(), init_y.size() * 4);
                y_off.put(init_y.data(), init_y.size() * 4);
                y_ptrs.put(init_y.data(), init_y.size() * 4);

                const int32_t* d_from = cc.use_from ? df_at.as<int32_t>() : nullptr;
                mmq.mul(dw_contig.ptr, type, no, ni, wb_aligned, n_exp, qx_at.ptr,
                        db_at.as<int32_t>(), ds_at.as<int32_t>(), x_rows, max_r, y_contig.as(), ld, stream, d_from);
                mmq.mul_at(dw_contig.ptr, d_at.as<int64_t>(), type, no, ni, n_exp, qx_at.ptr,
                           db_at.as<int32_t>(), ds_at.as<int32_t>(), x_rows, max_r, y_off.as(), ld, stream, d_from);
                mmq.mul_at(nullptr, d_ptrs.as<int64_t>(), type, no, ni, n_exp, qx_at.ptr,
                           db_at.as<int32_t>(), ds_at.as<int32_t>(), x_rows, max_r, y_ptrs.as(), ld, stream, d_from);
                ck(g::stream_synchronize(stream));

                auto r_contig = y_contig.read(init_y.size());
                auto r_off = y_off.read(init_y.size());
                auto r_ptrs = y_ptrs.read(init_y.size());
                if (std::memcmp(r_contig.data(), r_off.data(), init_y.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: mul_at offset not bit-exact for %s %s\n", md::quant_name(type), cc.name);
                    ++bad;
                }
                if (std::memcmp(r_contig.data(), r_ptrs.data(), init_y.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: mul_at(nullptr, ptrs) not bit-exact for %s %s\n", md::quant_name(type), cc.name);
                    ++bad;
                }
            }

            // On Metal 4, mul_at(nullptr, d_ptrs, ...) also supports multi-buffer pointer tables (bit-exact vs contiguous).
            if (has_m4 && type == 8) {
                md::set_mm_backend_for_test(2);
                Buffer db_min(8), dx_f32(4 * ni * 4), qx_min(p::Mmq::q8_bytes(4, ni));
                Buffer dy_ref(4 * no * 4), dy_ptr(4 * no * 4);
                int32_t b01[2] = {0, 4};
                auto xf_min = values(size_t(4) * size_t(ni), 0.7f);
                db_min.put(b01, 8);
                dx_f32.put(xf_min.data(), xf_min.size() * 4);
                p::Mmq::quantize(dx_f32.as(), nullptr, qx_min.ptr, type, ni, ni, 4, stream);
                mmq.mul(dw_contig.ptr, type, no, ni, wb_aligned, 1, qx_min.ptr,
                        db_min.as<int32_t>(), nullptr, 4, 4, dy_ref.as(), no, stream);
                mmq.mul_at(nullptr, d_ptrs.as<int64_t>(), type, no, ni, 1, qx_min.ptr,
                           db_min.as<int32_t>(), nullptr, 4, 4, dy_ptr.as(), no, stream);
                ck(g::stream_synchronize(stream));
                auto ref_m4 = dy_ref.read(size_t(4) * size_t(no));
                auto ptr_m4 = dy_ptr.read(size_t(4) * size_t(no));
                if (std::memcmp(ref_m4.data(), ptr_m4.data(), ref_m4.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: mul_at(nullptr, ptrs) not bit-exact on Metal4Mpp\n");
                    ++bad;
                }
                md::set_mm_backend_for_test(1);
            }
        }
        std::printf("  4c. Mmq::mul_at offset & multi-buffer pointer-table (4 types x %zu cases): %s\n",
                    cases.size(), bad == bad_before ? "PASS" : "FAIL");
    }

    // 4d. LayerDqCache under Metal3Simdgroup
    {
        const int bad_before = bad;
        struct EnvRestore {
            const char* name;
            std::string prev;
            bool had;
            explicit EnvRestore(const char* n) : name(n), had(std::getenv(n) != nullptr) {
                if (had) prev = std::getenv(n);
            }
            ~EnvRestore() {
                if (had) setenv(name, prev.c_str(), 1);
                else unsetenv(name);
            }
        } r_en("STRATA_METAL_DQ_CACHE"), r_mib("STRATA_METAL_DQ_CACHE_MIB");

        setenv("STRATA_METAL_DQ_CACHE", "1", 1);
        setenv("STRATA_METAL_DQ_CACHE_MIB", "16", 1);
        md::set_mm_backend_for_test(1);
        md::dq_cache_reset_stats();
        p::dq_cache_begin_layer(stream);

        const int ni = 256, no = 128, m = 160;
        auto wf = values(size_t(no) * size_t(ni), 0.5f);
        auto xf = values(size_t(m) * size_t(ni), 0.6f);
        std::vector<uint8_t> packed;
        std::vector<float> deq;
        quantize_and_dequant(18, no, ni, wf, packed, deq);  // IQ3_XXS
        Buffer dw(packed.size()), dx(xf), qx(p::Mmq::q8_bytes(m, ni)),
            y1(size_t(m) * size_t(no) * 4), y2(size_t(m) * size_t(no) * 4);
        dw.put(packed.data(), packed.size());
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 18, ni, ni, m, stream);
        mmq.mul(dw.ptr, 18, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), no, stream);
        mmq.mul(dw.ptr, 18, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), no, stream);
        ck(g::stream_synchronize(stream));

        const auto st = md::dq_cache_stats();
        if (!st.active || st.misses != 1 || st.hits != 1) {
            std::printf("FAIL: LayerDqCache on m3 expected active=1 misses=1 hits=1, got active=%d misses=%llu hits=%llu\n",
                        int(st.active), (unsigned long long) st.misses, (unsigned long long) st.hits);
            ++bad;
        }
        auto r1 = y1.read(size_t(m) * size_t(no));
        auto r2 = y2.read(size_t(m) * size_t(no));
        if (std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) != 0) {
            std::printf("FAIL: LayerDqCache m3 hit output differed from miss output\n");
            ++bad;
        }
        p::dq_cache_end_read(stream);
        p::dq_cache_free(stream);
        std::printf("  4d. LayerDqCache on m3: %s\n", bad == bad_before ? "PASS" : "FAIL");
    }

    md::set_mm_backend_for_test(-1);
    std::printf("[4/4] Quantized M3 parity suite: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 4e. Wave 2 production parity, synthetic-topology policy matrix, and online Bandit verification
int test_m3_ops_generalization_and_bandit(g::Stream stream) {
    int bad = 0;
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    md::set_mm_backend_for_test(1);
    md::set_metal_m3_ops_opt_for_test(0);

    constexpr int kHot6Types[] = {12, 13, 14, 8, 18, 21};  // q4_K, q5_K, q6_K, q8_0, iq3_xxs, iq3_s
    constexpr float kRelTol = 2e-3f;
    p::Mmq mmq;

    // 1. Parser contract check for STRATA_METAL_M3_OPS_OPT
    {
        const int bad_before = bad;
        auto chk_parse = [&](const char* s, md::MetalM3OpsMode want) {
            if (md::parse_m3_ops_opt_str(s) != want) {
                std::printf("FAIL: parse_m3_ops_opt_str('%s') mismatch\n", s ? s : "(null)");
                ++bad;
            }
        };
        chk_parse(nullptr, md::MetalM3OpsMode::Off);
        chk_parse("", md::MetalM3OpsMode::Off);
        chk_parse("0", md::MetalM3OpsMode::Off);
        chk_parse("off", md::MetalM3OpsMode::Off);
        chk_parse("FALSE", md::MetalM3OpsMode::Off);
        chk_parse("no", md::MetalM3OpsMode::Off);
        chk_parse("garbage", md::MetalM3OpsMode::Off);
        chk_parse("1", md::MetalM3OpsMode::Direct);
        chk_parse("on", md::MetalM3OpsMode::Direct);
        chk_parse("true", md::MetalM3OpsMode::Direct);
        chk_parse("yes", md::MetalM3OpsMode::Direct);
        chk_parse("direct", md::MetalM3OpsMode::Direct);
        chk_parse("DIRECT", md::MetalM3OpsMode::Direct);
        chk_parse("2", md::MetalM3OpsMode::Bandit);
        chk_parse("bandit", md::MetalM3OpsMode::Bandit);
        chk_parse("auto", md::MetalM3OpsMode::Bandit);
        chk_parse("AUTO", md::MetalM3OpsMode::Bandit);
        std::printf("  5a. STRATA_METAL_M3_OPS_OPT parser: %s\n", bad == bad_before ? "PASS" : "FAIL");
    }

    // 2. TK=64 direct (BY_IDX=false) + odd rows/no + 2B-aligned block offsets + rows>32 fallback + unaligned X
    {
        const int bad_before = bad;
        const int ni = 256;
        const int no = 130;  // odd tail past 128 -> exercises odd row indices (r=1,3,...,129) & edge epilogue
        const int max_m = 64;
        auto wf = values(size_t(no) * size_t(ni), 0.55f);
        auto xf = values(size_t(max_m) * size_t(ni), 0.65f);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = 0.65f * std::cos(float(i) * 0.17f - 0.25f);

        Buffer dx(xf), qx(p::Mmq::q8_bytes(max_m, ni));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, ni, ni, max_m, stream);
        ck(g::stream_synchronize(stream));
        std::vector<float> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = float(_Float16(xf[i]));

        // Padded +2B unaligned copy of quantized FP16 activations to verify x_a16==false fallback
        std::vector<uint8_t> qx_host(size_t(max_m) * size_t(ni) * 2 + 2, 0);
        ck(g::memcpy_sync(qx_host.data() + 2, qx.ptr, size_t(max_m) * size_t(ni) * 2, g::kDeviceToHost));
        Buffer qx_unaligned(qx_host.size());
        qx_unaligned.put(qx_host.data(), qx_host.size());
        const void* qx_plus2 = static_cast<const uint8_t*>(qx_unaligned.ptr) + 2;

        const std::vector<int> m_list = {7, 8, 13, 16, 29, 31, 32, 64};
        const size_t guard_elems = 64;

        for (int type : kHot6Types) {
            std::vector<uint8_t> packed;
            std::vector<float> deq;
            quantize_and_dequant(type, no, ni, wf, packed, deq);
            Buffer dw(packed.size());
            dw.put(packed.data(), packed.size());

            std::vector<float> wh(deq.size());
            for (size_t i = 0; i < deq.size(); ++i) wh[i] = float(_Float16(deq[i]));

            for (int m : m_list) {
                const size_t y_elems = size_t(m) * size_t(no);
                Buffer dy_base((y_elems + guard_elems) * sizeof(float));
                Buffer dy_tk64((y_elems + guard_elems) * sizeof(float));
                std::vector<float> init_y(y_elems + guard_elems, -333.5f);
                dy_base.put(init_y.data(), init_y.size() * sizeof(float));
                dy_tk64.put(init_y.data(), init_y.size() * sizeof(float));

                md::set_m3_mm_tk64_for_test(0);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_base.as(), no, stream);
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_tk64.as(), no, stream);
                ck(g::stream_synchronize(stream));

                auto got_base = dy_base.read(y_elems + guard_elems);
                auto got_tk64 = dy_tk64.read(y_elems + guard_elems);
                for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                    if (got_tk64[i] != -333.5f) {
                        std::printf("FAIL: G0-2 direct OOB write +%zu for %s M=%d (got %g)\n",
                                    i - y_elems, md::quant_name(type), m, got_tk64[i]);
                        ++bad;
                        break;
                    }
                }
                int mm_ref = 0, mm_base = 0;
                float max_rel_ref = 0.0f, max_rel_base = 0.0f;
                for (int r = 0; r < m; ++r) {
                    for (int o = 0; o < no; ++o) {
                        double sum = 0.0;
                        for (int i = 0; i < ni; ++i) {
                            sum += double(wh[size_t(o) * size_t(ni) + size_t(i)]) *
                                   double(xh[size_t(r) * size_t(ni) + size_t(i)]);
                        }
                        const float ref_v = float(sum);
                        const size_t idx = size_t(r) * size_t(no) + size_t(o);
                        const float v = got_tk64[idx];
                        const float b = got_base[idx];
                        const float rel_ref = std::abs(v - ref_v) / (1.0f + std::abs(ref_v));
                        const float rel_base = std::abs(v - b) / (1.0f + std::abs(b));
                        max_rel_ref = std::max(max_rel_ref, rel_ref);
                        max_rel_base = std::max(max_rel_base, rel_base);
                        if (!std::isfinite(v) || rel_ref > kRelTol) ++mm_ref;
                        if (!std::isfinite(v) || rel_base > kRelTol) ++mm_base;
                    }
                }
                if (mm_ref > 0 || mm_base > 0) {
                    std::printf("FAIL: G0-2 direct %s M=%d N=%d K=%d: mm_ref=%d (max_rel=%g), mm_base=%d (max_rel=%g)\n",
                                md::quant_name(type), m, no, ni, mm_ref, max_rel_ref, mm_base, max_rel_base);
                    bad += mm_ref + mm_base;
                }
            }

            // Unaligned +2B x_base check on M=16 (exercises x_a16==false fallback in poly_mm_m3_v2)
            {
                const int m = 16;
                const size_t y_elems = size_t(m) * size_t(no);
                Buffer dy_a(y_elems * sizeof(float)), dy_u(y_elems * sizeof(float));
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_a.as(), no, stream);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx_plus2, nullptr, nullptr, m, m, dy_u.as(), no, stream);
                ck(g::stream_synchronize(stream));
                auto ra = dy_a.read(y_elems);
                auto ru = dy_u.read(y_elems);
                if (std::memcmp(ra.data(), ru.data(), y_elems * sizeof(float)) != 0) {
                    std::printf("FAIL: G0-2 unaligned +2B x_base mismatch for %s\n", md::quant_name(type));
                    ++bad;
                }
            }
        }
        md::set_m3_mm_tk64_for_test(-1);
        std::printf("  G0-2a. TK=64 direct (6 types x 8 M's incl. odd rows & N=130 + unaligned X): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // G0-2b: Indexed (BY_IDX=true, from != nullptr, ids != nullptr, ld > no) across TM in {8, 16, 32}
    {
        const int bad_before = bad;
        const int ni = 256, no = 130, n_exp = 3, n_tok = 48;
        const int ld = no + 7;
        auto wf = values(size_t(n_exp) * size_t(no) * size_t(ni), 0.5f);
        auto xf = values(size_t(n_tok) * size_t(ni), 0.6f);
        Buffer dx(xf), qx(p::Mmq::q8_bytes(n_tok, ni));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, ni, ni, n_tok, stream);
        ck(g::stream_synchronize(stream));
        std::vector<float> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = float(_Float16(xf[i]));

        struct IdxCase { int max_r; std::vector<int32_t> counts; };
        const std::vector<IdxCase> idx_cases = {
            {7,  {7, 0, 5}},      // TM=8 odd tail
            {8,  {8, 6, 8}},      // TM=8 full
            {13, {13, 9, 0}},     // TM=16 odd tail
            {16, {16, 11, 16}},   // TM=16 full
            {29, {29, 13, 7}},    // TM=32 odd tail
            {31, {31, 0, 19}},    // TM=32 odd tail
            {32, {32, 17, 32}},   // TM=32 full
        };

        for (int type : kHot6Types) {
            std::vector<uint8_t> packed;
            std::vector<float> deq;
            quantize_and_dequant(type, n_exp * no, ni, wf, packed, deq);
            const size_t wb_one = k::native_mmvq_weight_bytes(type, ni, no);
            Buffer dw(packed.size());
            dw.put(packed.data(), packed.size());

            for (const auto& ic : idx_cases) {
                std::vector<int32_t> bounds(size_t(n_exp) + 1, 0);
                for (int e = 0; e < n_exp; ++e) bounds[size_t(e) + 1] = bounds[size_t(e)] + ic.counts[size_t(e)];
                const int total_r = bounds[size_t(n_exp)];
                std::vector<int32_t> from(static_cast<size_t>(total_r), 0), ids(static_cast<size_t>(total_r), 0);
                for (int r = 0; r < total_r; ++r) {
                    from[size_t(r)] = (r * 11 + 3) % n_tok;
                    ids[size_t(r)] = total_r - 1 - r;
                }
                Buffer db(bounds.size() * 4), df(from.size() * 4), di(ids.size() * 4);
                db.put(bounds.data(), bounds.size() * 4);
                df.put(from.data(), from.size() * 4);
                di.put(ids.data(), ids.size() * 4);

                std::vector<float> init_y(size_t(total_r) * size_t(ld), -99.25f);
                Buffer dy_base(init_y.size() * sizeof(float)), dy_tk64(init_y.size() * sizeof(float));
                dy_base.put(init_y.data(), init_y.size() * sizeof(float));
                dy_tk64.put(init_y.data(), init_y.size() * sizeof(float));

                md::set_m3_mm_tk64_for_test(0);
                mmq.mul(dw.ptr, type, no, ni, wb_one, n_exp, qx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                        n_tok, ic.max_r, dy_base.as(), ld, stream, df.as<int32_t>());
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, wb_one, n_exp, qx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                        n_tok, ic.max_r, dy_tk64.as(), ld, stream, df.as<int32_t>());
                ck(g::stream_synchronize(stream));

                auto r_base = dy_base.read(init_y.size());
                auto r_tk64 = dy_tk64.read(init_y.size());
                int mm = 0;
                float max_rel = 0.0f;
                for (size_t i = 0; i < init_y.size(); ++i) {
                    const float rel = std::abs(r_tk64[i] - r_base[i]) / (1.0f + std::abs(r_base[i]));
                    max_rel = std::max(max_rel, rel);
                    if (!std::isfinite(r_tk64[i]) || rel > kRelTol) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: G0-2 indexed %s max_r=%d: %d mismatches, max_rel=%g\n",
                                md::quant_name(type), ic.max_r, mm, max_rel);
                    bad += mm;
                }
            }
        }
        md::set_m3_mm_tk64_for_test(-1);
        std::printf("  G0-2b. TK=64 indexed (6 types x 7 odd/full TM={8,16,32} cases): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 2c. Extra TK=64 edge-case parity:
    //   (a) BY_IDX=false && ids != nullptr (direct scatter + ld > no)
    //   (b) odd M > 32 hitting use_32_for_gt32 (M = 33, 65)
    //   (c) q8_0 with nc = 32 and nc = 96 (nc % 64 != 0 fallback to TK=32)
    //   (d) Mmq::mul_at (offset + multi-buffer pointer table with nullptr empty expert) under TK=64
    {
        const int bad_before = bad;
        const int ni = 256, no = 130, max_m = 65;
        auto wf = values(size_t(no) * size_t(ni), 0.5f);
        auto xf = values(size_t(max_m) * size_t(ni), 0.6f);
        Buffer dx(xf), qx(p::Mmq::q8_bytes(max_m, ni));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, ni, ni, max_m, stream);
        ck(g::stream_synchronize(stream));

        const int ld = no + 5;
        const size_t guard_elems = 64;

        for (int type : kHot6Types) {
            std::vector<uint8_t> packed;
            std::vector<float> dummy_deq;
            quantize_and_dequant(type, no, ni, wf, packed, dummy_deq);
            Buffer dw(packed.size());
            dw.put(packed.data(), packed.size());

            // (a) BY_IDX=false && ids != nullptr across TM in {8, 16, 32}
            for (int m : {7, 13, 29}) {
                std::vector<int32_t> ids(static_cast<size_t>(m), 0);
                for (int r = 0; r < m; ++r) ids[size_t(r)] = m - 1 - r;
                Buffer di(ids.size() * 4);
                di.put(ids.data(), ids.size() * 4);
                const size_t y_elems = size_t(m) * size_t(ld);
                std::vector<float> init_y(y_elems + guard_elems, -444.25f);
                Buffer dy32(init_y.size() * 4), dy64(init_y.size() * 4);
                dy32.put(init_y.data(), init_y.size() * 4);
                dy64.put(init_y.data(), init_y.size() * 4);

                md::set_m3_mm_tk64_for_test(0);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, di.as<int32_t>(), m, m, dy32.as(), ld, stream);
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, di.as<int32_t>(), m, m, dy64.as(), ld, stream);
                ck(g::stream_synchronize(stream));

                auto r32 = dy32.read(init_y.size());
                auto r64 = dy64.read(init_y.size());
                for (size_t i = y_elems; i < init_y.size(); ++i) {
                    if (r64[i] != -444.25f) {
                        std::printf("FAIL: TK=64 direct+ids OOB +%zu for %s M=%d\n", i - y_elems, md::quant_name(type), m);
                        ++bad;
                        break;
                    }
                }
                int mm = 0;
                for (size_t i = 0; i < y_elems; ++i) {
                    if (!std::isfinite(r64[i]) || std::abs(r64[i] - r32[i]) > kRelTol * (1.0f + std::abs(r32[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: TK=64 direct+ids %s M=%d: %d mismatches\n", md::quant_name(type), m, mm);
                    bad += mm;
                }
            }

            // (b) Odd M > 32 hitting use_32_for_gt32 (M = 33, 65; no=130 -> tgs_64_64 = 3..6 < 32)
            for (int m : {33, 65}) {
                const size_t y_elems = size_t(m) * size_t(no);
                std::vector<float> init_y(y_elems + guard_elems, -222.5f);
                Buffer dy32(init_y.size() * 4), dy64(init_y.size() * 4);
                dy32.put(init_y.data(), init_y.size() * 4);
                dy64.put(init_y.data(), init_y.size() * 4);

                md::set_m3_mm_tk64_for_test(0);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy32.as(), no, stream);
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy64.as(), no, stream);
                ck(g::stream_synchronize(stream));

                auto r32 = dy32.read(init_y.size());
                auto r64 = dy64.read(init_y.size());
                for (size_t i = y_elems; i < init_y.size(); ++i) {
                    if (r64[i] != -222.5f) {
                        std::printf("FAIL: TK=64 odd M>32 OOB +%zu for %s M=%d\n", i - y_elems, md::quant_name(type), m);
                        ++bad;
                        break;
                    }
                }
                int mm = 0;
                for (size_t i = 0; i < y_elems; ++i) {
                    if (!std::isfinite(r64[i]) || std::abs(r64[i] - r32[i]) > kRelTol * (1.0f + std::abs(r32[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: TK=64 odd M>32 %s M=%d: %d mismatches\n", md::quant_name(type), m, mm);
                    bad += mm;
                }
            }
        }

        // (c) q8_0 with nc = 32 and nc = 96 (nc % 64 != 0 must cleanly fall back to TK=32)
        for (int nc_odd : {32, 96}) {
            const int m = 13, no_q8 = 70;
            auto wf_q8 = values(size_t(no_q8) * size_t(nc_odd), 0.5f);
            auto xf_q8 = values(size_t(m) * size_t(nc_odd), 0.6f);
            std::vector<uint8_t> packed_q8;
            std::vector<float> dummy_deq;
            quantize_and_dequant(8, no_q8, nc_odd, wf_q8, packed_q8, dummy_deq);
            Buffer dw_q8(packed_q8.size()), dx_q8(xf_q8), qx_q8(p::Mmq::q8_bytes(m, nc_odd)),
                dy32(size_t(m) * size_t(no_q8) * 4), dy64(size_t(m) * size_t(no_q8) * 4);
            dw_q8.put(packed_q8.data(), packed_q8.size());
            p::Mmq::quantize(dx_q8.as(), nullptr, qx_q8.ptr, 8, nc_odd, nc_odd, m, stream);

            md::set_m3_mm_tk64_for_test(0);
            mmq.mul(dw_q8.ptr, 8, no_q8, nc_odd, 0, 1, qx_q8.ptr, nullptr, nullptr, m, m, dy32.as(), no_q8, stream);
            md::set_m3_mm_tk64_for_test(1);
            mmq.mul(dw_q8.ptr, 8, no_q8, nc_odd, 0, 1, qx_q8.ptr, nullptr, nullptr, m, m, dy64.as(), no_q8, stream);
            ck(g::stream_synchronize(stream));
            auto r32 = dy32.read(size_t(m) * size_t(no_q8));
            auto r64 = dy64.read(size_t(m) * size_t(no_q8));
            if (std::memcmp(r32.data(), r64.data(), r32.size() * sizeof(float)) != 0) {
                std::printf("FAIL: q8_0 nc=%d fallback not bit-exact with TK=32\n", nc_odd);
                ++bad;
            }
        }

        // (d) Mmq::mul_at (offset + multi-buffer pointer table with nullptr empty expert) under TK=64
        {
            const int n_exp = 4, no_at = 96, ni_at = 256;
            auto wf_at = values(size_t(n_exp) * size_t(no_at) * size_t(ni_at), 0.45f);
            std::vector<int32_t> bounds = {1, 8, 8, 21, 50};  // counts {7, 0, 13, 29}; expert 1 empty!
            const int total_r = bounds.back();
            const int max_r = 29;
            std::vector<int32_t> ids(static_cast<size_t>(total_r), 0), from(static_cast<size_t>(total_r), 0);
            for (int r = 0; r < total_r; ++r) {
                ids[size_t(r)] = total_r - 1 - r;
                from[size_t(r)] = (r * 13 + 5) % 48;
            }
            auto xf_at = values(size_t(48) * size_t(ni_at), 0.6f);
            Buffer dx_at(xf_at), qx_at(p::Mmq::q8_bytes(48, ni_at)),
                db_at(bounds.size() * 4), di_at(ids.size() * 4), df_at(from.size() * 4);
            db_at.put(bounds.data(), bounds.size() * 4);
            di_at.put(ids.data(), ids.size() * 4);
            df_at.put(from.data(), from.size() * 4);
            p::Mmq::quantize(dx_at.as(), nullptr, qx_at.ptr, 12, ni_at, ni_at, 48, stream);

            const int ld_at = no_at + 9;
            std::vector<float> init_y(size_t(total_r) * size_t(ld_at), -77.5f);

            for (int type : {12, 14, 8, 18}) {  // q4_K, q6_K, q8_0, iq3_xxs
                std::vector<uint8_t> packed;
                std::vector<float> dummy_deq;
                quantize_and_dequant(type, n_exp * no_at, ni_at, wf_at, packed, dummy_deq);
                const size_t wb_one = k::native_mmvq_weight_bytes(type, ni_at, no_at);
                const size_t wb_al = (wb_one + 15u) & ~size_t(15u);
                std::vector<uint8_t> contig(size_t(n_exp) * wb_al, 0);
                std::vector<int64_t> offsets(size_t(n_exp), 0);
                std::vector<std::unique_ptr<Buffer>> sep(static_cast<size_t>(n_exp));
                std::vector<const void*> host_ptrs(size_t(n_exp), nullptr);
                for (int e = 0; e < n_exp; ++e) {
                    std::memcpy(contig.data() + size_t(e) * wb_al, packed.data() + size_t(e) * wb_one, wb_one);
                    offsets[size_t(e)] = int64_t(size_t(e) * wb_al);
                    if (e == 1) continue;  // empty expert -> nullptr
                    sep[size_t(e)] = std::make_unique<Buffer>(wb_one);
                    sep[size_t(e)]->put(packed.data() + size_t(e) * wb_one, wb_one);
                    host_ptrs[size_t(e)] = sep[size_t(e)]->ptr;
                }
                Buffer dw_c(contig.size()), d_off(offsets.size() * 8), d_ptrs(host_ptrs.size() * sizeof(void*));
                dw_c.put(contig.data(), contig.size());
                d_off.put(offsets.data(), offsets.size() * 8);
                d_ptrs.put(host_ptrs.data(), host_ptrs.size() * sizeof(void*));
                ck(g::metal::register_indirect(d_ptrs.ptr, host_ptrs.data(), size_t(n_exp)));

                Buffer y32(init_y.size() * 4), yc64(init_y.size() * 4), yoff64(init_y.size() * 4), yptr64(init_y.size() * 4);
                y32.put(init_y.data(), init_y.size() * 4);
                yc64.put(init_y.data(), init_y.size() * 4);
                yoff64.put(init_y.data(), init_y.size() * 4);
                yptr64.put(init_y.data(), init_y.size() * 4);

                md::set_m3_mm_tk64_for_test(0);
                mmq.mul(dw_c.ptr, type, no_at, ni_at, wb_al, n_exp, qx_at.ptr,
                        db_at.as<int32_t>(), di_at.as<int32_t>(), 48, max_r, y32.as(), ld_at, stream, df_at.as<int32_t>());
                md::set_m3_mm_tk64_for_test(1);
                mmq.mul(dw_c.ptr, type, no_at, ni_at, wb_al, n_exp, qx_at.ptr,
                        db_at.as<int32_t>(), di_at.as<int32_t>(), 48, max_r, yc64.as(), ld_at, stream, df_at.as<int32_t>());
                mmq.mul_at(dw_c.ptr, d_off.as<int64_t>(), type, no_at, ni_at, n_exp, qx_at.ptr,
                           db_at.as<int32_t>(), di_at.as<int32_t>(), 48, max_r, yoff64.as(), ld_at, stream, df_at.as<int32_t>());
                mmq.mul_at(nullptr, d_ptrs.as<int64_t>(), type, no_at, ni_at, n_exp, qx_at.ptr,
                           db_at.as<int32_t>(), di_at.as<int32_t>(), 48, max_r, yptr64.as(), ld_at, stream, df_at.as<int32_t>());
                ck(g::stream_synchronize(stream));

                auto r32 = y32.read(init_y.size());
                auto rc64 = yc64.read(init_y.size());
                auto roff = yoff64.read(init_y.size());
                auto rptr = yptr64.read(init_y.size());
                if (std::memcmp(rc64.data(), roff.data(), init_y.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: TK=64 mul_at offset not bit-exact for %s\n", md::quant_name(type));
                    ++bad;
                }
                if (std::memcmp(rc64.data(), rptr.data(), init_y.size() * sizeof(float)) != 0) {
                    std::printf("FAIL: TK=64 mul_at(nullptr, ptrs) not bit-exact for %s\n", md::quant_name(type));
                    ++bad;
                }
                int mm = 0;
                for (size_t i = 0; i < init_y.size(); ++i) {
                    if (!std::isfinite(rc64[i]) || std::abs(rc64[i] - r32[i]) > kRelTol * (1.0f + std::abs(r32[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: TK=64 mul_at vs TK=32 for %s: %d mismatches\n", md::quant_name(type), mm);
                    bad += mm;
                }
            }
        }
        md::set_m3_mm_tk64_for_test(-1);
        std::printf("  G0-2c. TK=64 edges (direct+ids, odd M=33/65, q8_0 nc=32/96 fallback, mul_at offset/ptrs): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 3. Metal 3 Split-K (poly_gemm_m3_f16_sk + poly_gemm_m3_sk_reduce) across F16 & F16_BF16,
    // all 3 tiles (64x32, 32x64, 64x64), ks in {2, 4, 8}, aligned & unaligned M, N, +2B unaligned ptrs,
    // F16_BF16 with M3_BF16_F16=0 guard, SplitKStore OOM/cross-stream safety, and release_uncaptured.
    {
        const int bad_before = bad;
        struct SkShape { int m, n, k; };
        const std::vector<SkShape> sk_shapes = {
            {64,  64,  256},  // aligned interior
            {128, 128, 512},  // aligned multi-tile
            {65,  65,  512},  // M*N = 4225 (non-multiple-of-4 tail in sk_reduce + edge epilogue)
            {17,  35,  256},  // M*N = 595 (sub-tile edge + non-multiple-of-4)
            {33,  130, 512},  // M*N = 4290 (non-multiple-of-4 + multi-tile)
        };
        const md::GemmPrec sk_precs[] = {md::GemmPrec::F16, md::GemmPrec::F16_BF16};
        const char* sk_prec_names[] = {"F16", "F16_BF16"};
        const size_t guard_elems = 128;

        md::set_metal_m3_bf16_f16_for_test(1);
        for (int pi = 0; pi < 2; ++pi) {
            const md::GemmPrec prec = sk_precs[pi];
            const bool b_is_bf16 = (prec == md::GemmPrec::F16_BF16);

            for (const SkShape& sh : sk_shapes) {
                auto af = values(size_t(sh.m) * size_t(sh.k), 0.55f);
                auto bf = values(size_t(sh.n) * size_t(sh.k), 0.45f);
                for (size_t i = 0; i < bf.size(); ++i) bf[i] = 0.45f * std::cos(float(i) * 0.21f + 0.37f);

                std::vector<float> a_ref(af.size()), b_ref(bf.size());
                std::vector<uint8_t> a_raw(af.size() * 2), b_raw(bf.size() * 2);
                auto* a_dst = reinterpret_cast<_Float16*>(a_raw.data());
                for (size_t i = 0; i < af.size(); ++i) { a_dst[i] = _Float16(af[i]); a_ref[i] = float(a_dst[i]); }
                if (b_is_bf16) {
                    auto* b_dst = reinterpret_cast<uint16_t*>(b_raw.data());
                    for (size_t i = 0; i < bf.size(); ++i) {
                        b_dst[i] = float_to_bf16(bf[i]);
                        b_ref[i] = float(_Float16(std::clamp(bf16_to_float(b_dst[i]), -65504.0f, 65504.0f)));
                    }
                } else {
                    auto* b_dst = reinterpret_cast<_Float16*>(b_raw.data());
                    for (size_t i = 0; i < bf.size(); ++i) { b_dst[i] = _Float16(bf[i]); b_ref[i] = float(b_dst[i]); }
                }

                const size_t y_elems = size_t(sh.m) * size_t(sh.n);
                Buffer da(a_raw.size()), db(b_raw.size());
                da.put(a_raw.data(), a_raw.size());
                db.put(b_raw.data(), b_raw.size());

                std::vector<float> ref(y_elems, 0.0f);
                for (int r = 0; r < sh.m; ++r) {
                    for (int c = 0; c < sh.n; ++c) {
                        double sum = 0.0;
                        for (int i = 0; i < sh.k; ++i) {
                            sum += double(a_ref[size_t(r) * size_t(sh.k) + size_t(i)]) *
                                   double(b_ref[size_t(c) * size_t(sh.k) + size_t(i)]);
                        }
                        ref[size_t(r) * size_t(sh.n) + size_t(c)] = float(sum);
                    }
                }

                // Baseline ks=1
                Buffer dy1(y_elems * sizeof(float));
                md::set_m3_gemm_sk_for_test(0);
                if (!md::mm_gemm_ex(da.ptr, db.ptr, dy1.as(), sh.m, sh.n, sh.k, prec, stream)) {
                    std::printf("FAIL: G0-3 ks=1 returned false for %s %dx%dx%d\n",
                                sk_prec_names[pi], sh.m, sh.n, sh.k);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(stream));
                auto got1 = dy1.read(y_elems);

                // Split-K: sweep ks in {2, 4, 8} and all 3 tiles (1=64x32, 2=32x64, 3=64x64)
                for (int ks : {2, 4, 8}) {
                    for (int tile_id : {1, 2, 3}) {
                        Buffer dysk((y_elems + guard_elems) * sizeof(float));
                        std::vector<float> init_y(y_elems + guard_elems, -616.25f);
                        dysk.put(init_y.data(), init_y.size() * sizeof(float));
                        md::set_m3_gemm_sk_for_test(1, ks, tile_id);
                        if (!md::mm_gemm_ex(da.ptr, db.ptr, dysk.as(), sh.m, sh.n, sh.k, prec, stream)) {
                            std::printf("FAIL: G0-3 sk ks=%d tile=%d returned false for %s %dx%dx%d\n",
                                        ks, tile_id, sk_prec_names[pi], sh.m, sh.n, sh.k);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(stream));
                        auto got_sk = dysk.read(y_elems + guard_elems);
                        for (size_t i = y_elems; i < y_elems + guard_elems; ++i) {
                            if (got_sk[i] != -616.25f) {
                                std::printf("FAIL: G0-3 sk OOB +%zu for %s ks=%d tile=%d %dx%dx%d\n",
                                            i - y_elems, sk_prec_names[pi], ks, tile_id, sh.m, sh.n, sh.k);
                                ++bad;
                                break;
                            }
                        }
                        int mm_ref = 0, mm_k1 = 0;
                        float max_rel = 0.0f;
                        for (size_t i = 0; i < y_elems; ++i) {
                            const float rel_r = std::abs(got_sk[i] - ref[i]) / (1.0f + std::abs(ref[i]));
                            const float rel_1 = std::abs(got_sk[i] - got1[i]) / (1.0f + std::abs(got1[i]));
                            max_rel = std::max(max_rel, std::max(rel_r, rel_1));
                            if (!std::isfinite(got_sk[i]) || rel_r > kRelTol) ++mm_ref;
                            if (!std::isfinite(got_sk[i]) || rel_1 > kRelTol) ++mm_k1;
                        }
                        if (mm_ref > 0 || mm_k1 > 0) {
                            std::printf("FAIL: G0-3 sk %s ks=%d tile=%d %dx%dx%d: mm_ref=%d mm_k1=%d max_rel=%g\n",
                                        sk_prec_names[pi], ks, tile_id, sh.m, sh.n, sh.k, mm_ref, mm_k1, max_rel);
                            bad += mm_ref + mm_k1;
                        }
                    }
                }
            }

            // Unaligned +2B pointers on A & B with Split-K ks=4 (aligned16==0 fallback)
            {
                const int m = 64, n = 64, k = 256;
                auto af = values(size_t(m) * size_t(k), 0.5f);
                auto bf = values(size_t(n) * size_t(k), 0.4f);
                std::vector<uint8_t> a_raw(af.size() * 2 + 2, 0), b_raw(bf.size() * 2 + 2, 0);
                auto* a_dst = reinterpret_cast<_Float16*>(a_raw.data() + 2);
                for (size_t i = 0; i < af.size(); ++i) a_dst[i] = _Float16(af[i]);
                if (b_is_bf16) {
                    auto* b_dst = reinterpret_cast<uint16_t*>(b_raw.data() + 2);
                    for (size_t i = 0; i < bf.size(); ++i) b_dst[i] = float_to_bf16(bf[i]);
                } else {
                    auto* b_dst = reinterpret_cast<_Float16*>(b_raw.data() + 2);
                    for (size_t i = 0; i < bf.size(); ++i) b_dst[i] = _Float16(bf[i]);
                }
                const size_t y_elems = size_t(m) * size_t(n);
                Buffer da(a_raw.size()), db(b_raw.size()), dy1(y_elems * 4), dysk(y_elems * 4);
                da.put(a_raw.data(), a_raw.size());
                db.put(b_raw.data(), b_raw.size());
                const void* au = static_cast<const uint8_t*>(da.ptr) + 2;
                const void* bu = static_cast<const uint8_t*>(db.ptr) + 2;
                md::set_m3_gemm_sk_for_test(0);
                md::mm_gemm_ex(au, bu, dy1.as(), m, n, k, prec, stream);
                md::set_m3_gemm_sk_for_test(1, 4, 3);
                md::mm_gemm_ex(au, bu, dysk.as(), m, n, k, prec, stream);
                ck(g::stream_synchronize(stream));
                auto r1 = dy1.read(y_elems);
                auto rsk = dysk.read(y_elems);
                int mm = 0;
                for (size_t i = 0; i < y_elems; ++i) {
                    if (!std::isfinite(rsk[i]) || std::abs(rsk[i] - r1[i]) > kRelTol * (1.0f + std::abs(r1[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: G0-3 sk unaligned +2B %s ks=4: %d mismatches\n", sk_prec_names[pi], mm);
                    bad += mm;
                }
            }
        }

        // Verify SplitKStore::release_uncaptured frees SplitKStore when wired through dq_store_release_uncaptured
        if (md::splitk_store_cap_bytes() == 0) {
            std::printf("FAIL: G0-3 expected SplitKStore cap > 0 after Split-K runs\n");
            ++bad;
        }
        md::dq_store_release_uncaptured(stream);
        if (md::splitk_store_cap_bytes() != 0) {
            std::printf("FAIL: G0-3 expected SplitKStore cap == 0 after dq_store_release_uncaptured, got %zu\n",
                        md::splitk_store_cap_bytes());
            ++bad;
        }

        // (e) F16_BF16 with STRATA_METAL_M3_BF16_F16=0 must NOT dispatch F16 Split-K (must preserve FP32 range > 65504)
        {
            const int m = 128, n = 64, k = 256;
            std::vector<_Float16> a_h(size_t(m) * size_t(k), _Float16(1.0f));
            std::vector<uint16_t> b_bf(size_t(n) * size_t(k), float_to_bf16(1e6f));
            const size_t y_elems = size_t(m) * size_t(n);
            Buffer da(a_h.size() * 2), db(b_bf.size() * 2), dy_f32(y_elems * 4);
            da.put(a_h.data(), a_h.size() * 2);
            db.put(b_bf.data(), b_bf.size() * 2);
            md::set_metal_m3_bf16_f16_for_test(0);
            md::set_m3_gemm_sk_for_test(1, 4, 1);
            if (!md::mm_gemm_ex(da.ptr, db.ptr, dy_f32.as(), m, n, k, md::GemmPrec::F16_BF16, stream)) {
                std::printf("FAIL: F16_BF16 with M3_BF16_F16=0 returned false\n");
                ++bad;
            } else {
                ck(g::stream_synchronize(stream));
                auto got = dy_f32.read(y_elems);
                const float want = float(k) * bf16_to_float(b_bf[0]);  // ~2.56e8 (would clamp to 1.67e7 if F16 SK ran!)
                if (!std::isfinite(got[0]) || std::abs(got[0] - want) > 1e-3f * std::abs(want)) {
                    std::printf("FAIL: F16_BF16 with M3_BF16_F16=0 got %g, expected FP32 %g (F16 SK leaked!)\n",
                                got[0], want);
                    ++bad;
                }
                if (md::splitk_store_cap_bytes() != 0) {
                    std::printf("FAIL: F16_BF16 with M3_BF16_F16=0 unexpectedly allocated SplitKStore\n");
                    ++bad;
                }
            }
            md::set_metal_m3_bf16_f16_for_test(1);
        }

        // (f) SplitKStore OOM/null-lease safety + cross-stream reuse synchronization parity
        {
            g::Stream stream2 = nullptr;
            ck(g::stream_create(&stream2));
            if (!md::splitk_store_lease_safety_selftest(stream, stream2)) {
                std::printf("FAIL: splitk_store_lease_safety_selftest failed\n");
                ++bad;
            }
            // Real GPU back-to-back cross-stream Split-K without host sync between stream & stream2
            const int m = 128, n = 64, k = 512;
            const size_t y_elems = size_t(m) * size_t(n);
            auto af1 = values(size_t(m) * size_t(k), 0.5f);
            auto bf1 = values(size_t(n) * size_t(k), 0.4f);
            auto af2 = values(size_t(m) * size_t(k), -0.35f);
            auto bf2 = values(size_t(n) * size_t(k), 0.6f);
            std::vector<_Float16> ah1(af1.size()), bh1(bf1.size()), ah2(af2.size()), bh2(bf2.size());
            for (size_t i = 0; i < af1.size(); ++i) { ah1[i] = _Float16(af1[i]); ah2[i] = _Float16(af2[i]); }
            for (size_t i = 0; i < bf1.size(); ++i) { bh1[i] = _Float16(bf1[i]); bh2[i] = _Float16(bf2[i]); }
            Buffer da1(ah1.size() * 2), db1(bh1.size() * 2), dy1_ref(y_elems * 4), dy1_sk(y_elems * 4);
            Buffer da2(ah2.size() * 2), db2(bh2.size() * 2), dy2_ref(y_elems * 4), dy2_sk(y_elems * 4);
            da1.put(ah1.data(), ah1.size() * 2); db1.put(bh1.data(), bh1.size() * 2);
            da2.put(ah2.data(), ah2.size() * 2); db2.put(bh2.data(), bh2.size() * 2);

            md::set_m3_gemm_sk_for_test(0);
            md::mm_gemm_ex(da1.ptr, db1.ptr, dy1_ref.as(), m, n, k, md::GemmPrec::F16, stream);
            md::mm_gemm_ex(da2.ptr, db2.ptr, dy2_ref.as(), m, n, k, md::GemmPrec::F16, stream2);
            ck(g::stream_synchronize(stream));
            ck(g::stream_synchronize(stream2));
            auto ref1 = dy1_ref.read(y_elems);
            auto ref2 = dy2_ref.read(y_elems);

            md::set_m3_gemm_sk_for_test(1, 4, 1);
            md::mm_gemm_ex(da1.ptr, db1.ptr, dy1_sk.as(), m, n, k, md::GemmPrec::F16, stream);
            md::mm_gemm_ex(da2.ptr, db2.ptr, dy2_sk.as(), m, n, k, md::GemmPrec::F16, stream2);
            ck(g::stream_synchronize(stream));
            ck(g::stream_synchronize(stream2));
            auto got1 = dy1_sk.read(y_elems);
            auto got2 = dy2_sk.read(y_elems);
            int mm = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (!std::isfinite(got1[i]) || std::abs(got1[i] - ref1[i]) > kRelTol * (1.0f + std::abs(ref1[i]))) ++mm;
                if (!std::isfinite(got2[i]) || std::abs(got2[i] - ref2[i]) > kRelTol * (1.0f + std::abs(ref2[i]))) ++mm;
            }
            if (mm > 0) {
                std::printf("FAIL: Split-K cross-stream parity: %d mismatches\n", mm);
                bad += mm;
            }
            md::dq_store_release_uncaptured(stream2);
            ck(g::stream_destroy(stream2));
        }

        md::set_m3_gemm_sk_for_test(-1);
        md::set_metal_m3_bf16_f16_for_test(-1);
        std::printf("  G0-3. Metal 3 Split-K (F16 & F16_BF16 x 3 tiles x ks={2,4,8} + M3_BF16_F16=0 + OOM/xstream + release): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 4. Synthetic-topology policy matrix (7 Apple Silicon SKUs x {0-env, M3_OPS_OPT=1, AUTOTUNE=0 rollback})
    {
        const int bad_before = bad;
        auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool a10, bool a11) {
            md::MetalHwTopo t{};
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            t.working_set_bytes = (ram_gib * 3ULL / 4ULL) << 30;
            t.gpu_gen = gen;
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            return t;
        };
        struct TopoCase {
            const char* name;
            md::MetalHwTopo topo;
            int base_dedup;
            bool is_a78;
            bool is_a9;
        };
        const std::vector<TopoCase> topos = {
            {"M1 Air 7c 8G",      make_topo( 7,   8, 13, false, false),  64, true,  false},
            {"M1 Max 32c 64G",    make_topo(32,  64, 13, false, false),  64, true,  false},
            {"M2 Ultra 76c 192G", make_topo(76, 192, 14, false, false),  64, true,  false},
            {"M3 10c 24G",        make_topo(10,  24, 15, false, false),  64, false, true },
            {"M4 Pro 20c 48G",    make_topo(20,  48, 16, false, false), 256, false, true },
            {"M5 Pro 20c 64G",    make_topo(20,  64, 17, true,  false), 256, false, false},
            {"Apple11 64c 256G",  make_topo(64, 256, 18, true,  true ),  64, false, false},
        };

        auto chk = [&](bool cond, const char* topo_name, const char* what) {
            if (!cond) {
                std::printf("FAIL [%s]: %s\n", topo_name, what);
                ++bad;
            }
        };

        md::set_m5_decode_for_test(-1);
        md::set_metal_autotune_override_for_test(1);
        const bool env_no_override =
            (std::getenv("STRATA_METAL_MULR16") == nullptr) &&
            (std::getenv("STRATA_METAL_DEDUP_256") == nullptr) &&
            (std::getenv("STRATA_METAL_Q568_K1") == nullptr) &&
            (std::getenv("STRATA_METAL_QSA_A10_FAST") == nullptr) &&
            (std::getenv("STRATA_METAL_QSA_A10_MERGE_V2") == nullptr) &&
            (std::getenv("STRATA_METAL_IQ3_MMA") == nullptr) &&
            (std::getenv("STRATA_METAL_Q8_KS4") == nullptr);

        for (const auto& tc : topos) {
            md::set_hw_topo_override_for_test(&tc.topo);
            const bool is_a10_g17 = tc.topo.is_apple10 && !tc.topo.is_apple11 && tc.topo.gpu_gen == 17;
            const bool is_a11 = tc.topo.is_apple11;
            const bool non_a10 = !tc.topo.is_apple10 && !is_a11;
            const bool is_m3_24g = md::is_apple9_m3_24g_tier(tc.topo);

            // (a) 0-env (M3_OPS_OPT=0): strict baseline parity (iq3_mma is an independent apple9-m3-24g default)
            md::set_metal_m3_ops_opt_for_test(0);
            chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off, tc.name, "0-env mode != Off");
            chk(!md::metal_m3_ops_opt_enabled(), tc.name, "0-env enabled != false");
            chk(!md::metal_m3_q8_k4_fast1_allowed_for_test(), tc.name, "0-env q8_k4_fast1 != false");
            if (env_no_override) {
                chk(md::metal_dedup_max_count() == tc.base_dedup, tc.name, "0-env dedup mismatch");
                chk(md::metal_q568_k1_mode() == (is_a10_g17 ? 2 : 0), tc.name, "0-env q568_k1 mismatch");
                chk(md::metal_mulr16_mode() == (is_a10_g17 ? 1 : 0), tc.name, "0-env mulr16 mismatch");
                if (non_a10 || is_a11) {
                    chk(!p::metal_qsa_a10_fast_enabled(), tc.name, "0-env qsa_a10_fast remained ON");
                    chk(md::metal_iq3_mma_enabled() == is_m3_24g, tc.name, "0-env iq3_mma tier mismatch");
                    chk(!md::metal_q8_ks4_enabled(), tc.name, "0-env q8_ks4 remained ON");
                }
            }
            if (tc.is_a78 || is_a11) {
                const char* df2_b = md::df2_gemm_q8_kernel_name(
                    tc.topo, tc.topo.host_ram_bytes, -1, true, true, 8, 2048, 2048, true, nullptr, nullptr, false);
                chk(std::strcmp(df2_b, "df2_gemm_q8_2") == 0, tc.name, "0-env df2_gemm_q8 expected _2");
            }

            // (b) M3_OPS_OPT=1 (Direct): unlocks verified pure Metal 3 ops, enforces core>=32, no IQ3_MMA, no Apple11
            md::set_metal_m3_ops_opt_for_test(1);
            if (is_a11) {
                chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off, tc.name, "Apple11 must stay Off");
                chk(!md::metal_m3_ops_opt_enabled(), tc.name, "Apple11 enabled must stay false");
                if (env_no_override) {
                    chk(md::metal_mulr16_mode() == 0, tc.name, "Apple11 mulr16 must stay 0");
                    chk(md::metal_dedup_max_count() == 64, tc.name, "Apple11 dedup must stay 64");
                    chk(md::metal_q568_k1_mode() == 0, tc.name, "Apple11 q568_k1 must stay 0");
                    chk(!p::metal_qsa_a10_fast_enabled(), tc.name, "Apple11 qsa_a10_fast must stay false");
                    chk(!md::metal_iq3_mma_enabled(), tc.name, "Apple11 iq3_mma must stay false");
                    chk(!md::metal_q8_ks4_enabled(), tc.name, "Apple11 q8_ks4 must stay false");
                }
                const char* df2_a11 = md::df2_gemm_q8_kernel_name(
                    tc.topo, tc.topo.host_ram_bytes, -1, true, true, 8, 2048, 8192, true, nullptr, nullptr, true);
                chk(std::strcmp(df2_a11, "df2_gemm_q8_2") == 0, tc.name, "Apple11 df2_gemm_q8 must stay _2");
            } else {
                chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Direct, tc.name, "M3_OPS_OPT=1 mode != Direct");
                chk(md::metal_m3_ops_opt_enabled(), tc.name, "M3_OPS_OPT=1 enabled != true");
                if (non_a10) {
                    // IQ3_XXS / IQ3_S MMA unlocked strictly on apple9-m3-24g; excluded on all other non-Apple10 SKUs
                    if (env_no_override) {
                        chk(md::metal_iq3_mma_enabled() == is_m3_24g, tc.name, "non-Apple10 iq3_mma tier mismatch");
                        chk(md::metal_mma256_nt_for_test(18, 4, 4096, 2048) == (is_m3_24g ? 2 : 0),
                            tc.name, "IQ3_XXS mma256_nt mismatch");
                        chk(md::metal_mma256_nt_for_test(21, 4, 4096, 2048) == (is_m3_24g ? 2 : 0),
                            tc.name, "IQ3_S mma256_nt mismatch");
                    }

                    // _mma256_32 (NT=1) unlock when total_no in [2048, nt2_min)
                    if (tc.topo.gpu_cores >= 20) {
                        chk(md::metal_mma256_nt_for_test(14, 4, 2048, 2048) == 1, tc.name, "Q6_K mma256_32 NT=1 expected");
                        chk(md::metal_mma256_nt_for_test(8, 4, 2048, 2048) == 1, tc.name, "Q8_0 mma256_32 NT=1 expected");
                    }

                    // Critical Gate 0 guard: q8_0_k4r4/k4r8 & q8_0_k4/fast1 strictly require cores >= 32!
                    const char* q8_r4 = md::metal_mulr_q8_kernel_for_test(4, 512, 2048);
                    const char* q8_r8 = md::metal_mulr_q8_kernel_for_test(8, 512, 2048);
                    if (tc.topo.gpu_cores < 32) {
                        chk(std::strcmp(q8_r4, "poly_mulr2_q8_0_fast_r4") == 0, tc.name, "cores<32 must NOT use k4r4");
                        chk(std::strcmp(q8_r8, "poly_mulr2_q8_0_fast_r8") == 0, tc.name, "cores<32 must NOT use k4r8");
                        chk(!md::metal_m3_q8_k4_fast1_allowed_for_test(), tc.name, "cores<32 q8_k4_fast1 must be false");
                    } else {
                        chk(std::strcmp(q8_r4, "poly_mulr2_q8_0_k4r4") == 0, tc.name, "cores>=32 expected k4r4");
                        chk(std::strcmp(q8_r8, "poly_mulr2_q8_0_k4r8") == 0, tc.name, "cores>=32 expected k4r8");
                        chk(md::metal_m3_q8_k4_fast1_allowed_for_test(), tc.name, "cores>=32 q8_k4_fast1 expected true");
                    }

                    if (env_no_override) {
                        chk(md::metal_mulr16_mode() == 1, tc.name, "M3_OPS_OPT=1 mulr16 expected 1");
                        chk(md::metal_dedup_max_count() == (tc.topo.gpu_cores >= 16 ? 256 : 64),
                            tc.name, "M3_OPS_OPT=1 dedup mismatch");
                        chk(md::metal_q568_k1_mode() == 2, tc.name, "M3_OPS_OPT=1 q568_k1 expected 2");
                        chk(md::metal_q8_ks4_enabled() == (tc.topo.gpu_cores >= 16),
                            tc.name, "M3_OPS_OPT=1 q8_ks4 mismatch");
                        chk(p::metal_qsa_a10_fast_enabled(), tc.name, "M3_OPS_OPT=1 qsa_a10_fast expected true");
                        chk(p::metal_qsa_a10_merge_v2_enabled(), tc.name, "M3_OPS_OPT=1 qsa_a10_merge_v2 expected true");
                        chk(!p::metal_qsa_decode_shared_pfx_enabled(), tc.name, "non-Apple10 shared_pfx must stay false");
                    }

                    // Apple7/8 DF2 Q8 MMA unlock (mma64 >= max(2048, cores*64), mma32 >= 512)
                    if (tc.is_a78) {
                        const int mma64_min = std::max(2048, tc.topo.gpu_cores * 64);
                        const char* k64 = md::df2_gemm_q8_kernel_name(
                            tc.topo, tc.topo.host_ram_bytes, -1, true, true, 8, 2048, mma64_min, true, nullptr, nullptr, true);
                        const char* k32 = md::df2_gemm_q8_kernel_name(
                            tc.topo, tc.topo.host_ram_bytes, -1, true, true, 8, 2048, 512, true, nullptr, nullptr, true);
                        chk(std::strcmp(k64, "df2_gemm_q8_mma64") == 0, tc.name, "Apple7/8 df2 expected mma64");
                        chk(std::strcmp(k32, "df2_gemm_q8_mma32") == 0, tc.name, "Apple7/8 df2 expected mma32");
                    }
                }
                // Split-K chooser occupancy target check (target = max(32, 4 * gpu_cores))
                int sk_tm = 0, sk_tn = 0;
                const int ks_small = md::metal_m3_gemm_choose_sk(128, 64, 4096, tc.topo.gpu_cores, sk_tm, sk_tn);
                chk(ks_small == 8 && sk_tm == 64 && sk_tn == 32, tc.name, "choose_sk(128,64,4096) expected ks=8 64x32");
                if (tc.topo.gpu_cores <= 20) {
                    const int ks_sat = md::metal_m3_gemm_choose_sk(512, 1024, 4096, tc.topo.gpu_cores, sk_tm, sk_tn);
                    chk(ks_sat == 0, tc.name, "choose_sk(512,1024,4096) saturated expected ks=0");
                }
            }

            // (c) STRATA_METAL_AUTOTUNE=0 rollback with M3_OPS_OPT=1 and M3_OPS_OPT=bandit -> 100% baseline!
            md::set_metal_autotune_override_for_test(0);
            for (int mode : {1, 2}) {
                md::set_metal_m3_ops_opt_for_test(mode);
                chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off, tc.name, "AUTOTUNE=0 must force Off");
                chk(!md::metal_m3_ops_opt_enabled(), tc.name, "AUTOTUNE=0 must disable m3_ops_opt");
                chk(!md::metal_m3_q8_k4_fast1_allowed_for_test(), tc.name, "AUTOTUNE=0 must disable q8_k4_fast1");
                if (env_no_override) {
                    chk(md::metal_mulr16_mode() == 0, tc.name, "AUTOTUNE=0 mulr16 must be 0");
                    chk(md::metal_dedup_max_count() == 64, tc.name, "AUTOTUNE=0 dedup must be 64");
                    chk(md::metal_q568_k1_mode() == 0, tc.name, "AUTOTUNE=0 q568_k1 must be 0");
                    chk(!p::metal_qsa_a10_fast_enabled(), tc.name, "AUTOTUNE=0 qsa_a10_fast must be false");
                    chk(!md::metal_iq3_mma_enabled(), tc.name, "AUTOTUNE=0 iq3_mma must be false");
                    chk(!md::metal_q8_ks4_enabled(), tc.name, "AUTOTUNE=0 q8_ks4 must be false");
                }
                const char* df2_rb = md::df2_gemm_q8_kernel_name(
                    tc.topo, tc.topo.host_ram_bytes, -1, false, true, 8, 2048, 8192, true, nullptr, nullptr, true);
                chk(std::strcmp(df2_rb, "df2_gemm_q8_2") == 0, tc.name, "AUTOTUNE=0 df2 must roll back to _2");
            }
            md::set_metal_autotune_override_for_test(1);
        }

        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_m3_ops_opt_for_test(-1);
        std::printf("  5b. Synthetic-topology matrix (7 SKUs x {0-env, M3_OPS_OPT=1, AUTOTUNE=0 rollback}): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 5. End-to-end Bandit mode (M3_OPS_OPT=bandit) on poly_mm_m3 & mm_gemm_ex + graph-capture safety
    {
        const int bad_before = bad;
        md::reset_m3_ops_bandits_for_test();
        md::set_mm_backend_for_test(1);
        md::set_m3_mm_tk64_for_test(-1);
        md::set_m3_gemm_sk_for_test(-1);
        md::set_metal_m3_bf16_f16_for_test(1);
        md::set_metal_autotune_override_for_test(1);

        // 5c-i. poly_mm_m3 Bandit on >= 256M FLOP shape (Q4_K, M=32, N=2048, K=2048 -> 268.4M FLOPs)
        {
            const int type = 12, m = 32, no = 2048, ni = 2048;
            auto wf = values(size_t(no) * size_t(ni), 0.45f);
            auto xf = values(size_t(m) * size_t(ni), 0.55f);
            std::vector<uint8_t> packed;
            std::vector<float> dummy_deq;
            quantize_and_dequant(type, no, ni, wf, packed, dummy_deq);
            Buffer dw(packed.size()), dx(xf), qx(p::Mmq::q8_bytes(m, ni)),
                dy_ref(size_t(m) * size_t(no) * 4), dy_b(size_t(m) * size_t(no) * 4);
            dw.put(packed.data(), packed.size());
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, type, ni, ni, m, stream);

            md::set_metal_m3_ops_opt_for_test(0);
            mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_ref.as(), no, stream);
            ck(g::stream_synchronize(stream));
            auto ref = dy_ref.read(size_t(m) * size_t(no));

            md::set_metal_m3_ops_opt_for_test(2);  // Bandit mode: 4 warmup (0,1,0,1) + 2 steady calls
            for (int iter = 0; iter < 6; ++iter) {
                mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_b.as(), no, stream);
                ck(g::stream_synchronize(stream));
                auto got = dy_b.read(size_t(m) * size_t(no));
                int mm = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (!std::isfinite(got[i]) || std::abs(got[i] - ref[i]) > kRelTol * (1.0f + std::abs(ref[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: Bandit poly_mm_m3 iter=%d: %d mismatches\n", iter, mm);
                    bad += mm;
                    break;
                }
            }

            // Capture-safe replay under Bandit mode (must call steady_arm() with zero sync/mutation)
            ck(g::memset_async(dy_b.ptr, 0, size_t(m) * size_t(no) * 4, stream));
            ck(g::stream_synchronize(stream));
            g::Graph gr = nullptr;
            g::GraphExec ge = nullptr;
            ck(g::begin_capture(stream));
            mmq.mul(dw.ptr, type, no, ni, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_b.as(), no, stream);
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&ge, gr));
            ck(g::graph_launch(ge, stream));
            ck(g::stream_synchronize(stream));
            ck(g::graph_exec_destroy(ge));
            ck(g::graph_destroy(gr));
            auto got_cap = dy_b.read(size_t(m) * size_t(no));
            int mm_cap = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got_cap[i]) || std::abs(got_cap[i] - ref[i]) > kRelTol * (1.0f + std::abs(ref[i]))) ++mm_cap;
            }
            if (mm_cap > 0) {
                std::printf("FAIL: Bandit poly_mm_m3 graph-capture replay: %d mismatches\n", mm_cap);
                bad += mm_cap;
            }
        }

        // 5c-ii. mm_gemm_ex Split-K Bandit on >= 256M FLOP shape (F16, M=128, N=256, K=4096 -> 268.4M FLOPs) + capture
        {
            const int m = 128, n = 256, k = 4096;
            auto af = values(size_t(m) * size_t(k), 0.5f);
            auto bf = values(size_t(n) * size_t(k), 0.4f);
            std::vector<_Float16> a_h(af.size()), b_h(bf.size());
            for (size_t i = 0; i < af.size(); ++i) a_h[i] = _Float16(af[i]);
            for (size_t i = 0; i < bf.size(); ++i) b_h[i] = _Float16(bf[i]);
            const size_t y_elems = size_t(m) * size_t(n);
            Buffer da(a_h.size() * 2), db(b_h.size() * 2), dy_ref(y_elems * 4), dy_b(y_elems * 4);
            da.put(a_h.data(), a_h.size() * 2);
            db.put(b_h.data(), b_h.size() * 2);

            md::set_metal_m3_ops_opt_for_test(0);
            md::mm_gemm_ex(da.ptr, db.ptr, dy_ref.as(), m, n, k, md::GemmPrec::F16, stream);
            ck(g::stream_synchronize(stream));
            auto ref = dy_ref.read(y_elems);

            md::set_metal_m3_ops_opt_for_test(2);  // Bandit mode: 4 warmup + 2 steady calls
            for (int iter = 0; iter < 6; ++iter) {
                md::mm_gemm_ex(da.ptr, db.ptr, dy_b.as(), m, n, k, md::GemmPrec::F16, stream);
                ck(g::stream_synchronize(stream));
                auto got = dy_b.read(y_elems);
                int mm = 0;
                for (size_t i = 0; i < y_elems; ++i) {
                    if (!std::isfinite(got[i]) || std::abs(got[i] - ref[i]) > kRelTol * (1.0f + std::abs(ref[i]))) ++mm;
                }
                if (mm > 0) {
                    std::printf("FAIL: Bandit mm_gemm_ex F16 iter=%d: %d mismatches\n", iter, mm);
                    bad += mm;
                    break;
                }
            }

            // Capture-safe replay under Bandit mode (Split-K skipped during capture, zero sync/mutation)
            ck(g::memset_async(dy_b.ptr, 0, y_elems * 4, stream));
            ck(g::stream_synchronize(stream));
            g::Graph gr = nullptr;
            g::GraphExec ge = nullptr;
            ck(g::begin_capture(stream));
            md::mm_gemm_ex(da.ptr, db.ptr, dy_b.as(), m, n, k, md::GemmPrec::F16, stream);
            ck(g::end_capture(stream, &gr));
            ck(g::graph_instantiate(&ge, gr));
            ck(g::graph_launch(ge, stream));
            ck(g::stream_synchronize(stream));
            ck(g::graph_exec_destroy(ge));
            ck(g::graph_destroy(gr));
            auto got_cap = dy_b.read(y_elems);
            int mm_cap = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                if (!std::isfinite(got_cap[i]) || std::abs(got_cap[i] - ref[i]) > kRelTol * (1.0f + std::abs(ref[i]))) ++mm_cap;
            }
            if (mm_cap > 0) {
                std::printf("FAIL: Bandit mm_gemm_ex graph-capture replay: %d mismatches\n", mm_cap);
                bad += mm_cap;
            }
            md::dq_store_release_uncaptured(stream);
        }

        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_m3_ops_opt_for_test(-1);
        md::set_metal_m3_bf16_f16_for_test(-1);
        md::reset_m3_ops_bandits_for_test();
        std::printf("  5c. Online Bandit end-to-end (poly_mm_m3 + mm_gemm_ex + graph-capture safety): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 5d. (g) Apple9 QSA_A9_COW_FAST=1 + M3_OPS_OPT=1 coexistence + (h) M3BanditKey non-aliasing & sparse MoE (n < 4)
    {
        const int bad_before = bad;

        // (g) Apple9 QSA_A9_COW_FAST=1 + M3_OPS_OPT=1 coexistence
        {
            md::MetalHwTopo m4_pro{};
            m4_pro.gpu_cores = 20;
            m4_pro.host_ram_bytes = uint64_t(48) << 30;
            m4_pro.working_set_bytes = uint64_t(36) << 30;
            m4_pro.gpu_gen = 16;
            m4_pro.is_apple10 = false;
            m4_pro.is_apple11 = false;
            md::set_hw_topo_override_for_test(&m4_pro);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_m3_ops_opt_for_test(1);
            p::metal_qsa_a9_cow_fast_set_override(1);

            const int dim = 256, n_head = 4, n_kv = 1, rows = 2, sel_cap = 8, pfx_len = 4;
            std::vector<float> q_h(size_t(rows) * size_t(n_head) * size_t(dim), 0.125f);
            std::vector<int32_t> sel_ids_h(size_t(rows) * size_t(sel_cap), 0);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < sel_cap; ++j) sel_ids_h[size_t(r) * size_t(sel_cap) + size_t(j)] = j;
            std::vector<int32_t> sel_cnt_h(size_t(rows), sel_cap);
            std::vector<uint8_t> nv4_h(size_t(sel_cap) * 144u, 0u);
            for (size_t b = 0; b < nv4_h.size(); b += 9u) nv4_h[b] = 0x38u;  // finite UE4M3 scale
            std::vector<int8_t> q8_c(size_t(sel_cap) * size_t(dim), 1);
            std::vector<uint16_t> q8_s(size_t(sel_cap) * size_t(dim), 0x3C00u);  // 1.0h

            Buffer bq(q_h), bsel(sel_ids_h.size() * 4), bcnt(sel_cnt_h.size() * 4);
            Buffer bout(size_t(rows) * size_t(n_head) * size_t(dim) * 4);
            Buffer bpart(size_t(rows) * size_t(n_head) * size_t(dim + 2) * 8u * 4u);
            Buffer bnv_p(nv4_h.size()), bnv_s(nv4_h.size());
            Buffer bq8c_p(q8_c.size()), bq8s_p(q8_s.size() * 2), bq8c_s(q8_c.size()), bq8s_s(q8_s.size() * 2);
            bsel.put(sel_ids_h.data(), sel_ids_h.size() * 4);
            bcnt.put(sel_cnt_h.data(), sel_cnt_h.size() * 4);
            bnv_p.put(nv4_h.data(), nv4_h.size());
            bnv_s.put(nv4_h.data(), nv4_h.size());
            bq8c_p.put(q8_c.data(), q8_c.size());
            bq8s_p.put(q8_s.data(), q8_s.size() * 2);
            bq8c_s.put(q8_c.data(), q8_c.size());
            bq8s_s.put(q8_s.data(), q8_s.size() * 2);

            // Solo NVFP4 2-seg CoW must remain active when both M3_OPS_OPT=1 and QSA_A9_COW_FAST=1 are enabled on Apple9
            p::QsaKv2Seg pfx_nv{};
            pfx_nv.k_nvfp4 = static_cast<const uint8_t*>(bnv_p.ptr);
            pfx_nv.v_nvfp4 = static_cast<const uint8_t*>(bnv_p.ptr);
            pfx_nv.pfx_len = pfx_len;
            const bool ok_solo_nv4 = p::q4_qsa_a10_attend_nvfp4_cow_try(
                bq.as(), static_cast<const uint8_t*>(bnv_s.ptr), static_cast<const uint8_t*>(bnv_s.ptr),
                &pfx_nv, bsel.as<int32_t>(), sel_cap, bcnt.as<int32_t>(),
                nullptr, nullptr, bout.as(), nullptr, bpart.as(),
                size_t(rows) * size_t(n_head) * size_t(dim + 2) * 8u,
                dim, n_head, n_kv, rows, 0.0625f, 0, stream);
            if (!ok_solo_nv4) {
                std::printf("FAIL: Apple9 q4_qsa_a10_attend_nvfp4_cow_try blocked by M3_OPS_OPT=1\n");
                ++bad;
            }

            // Multi-seq NVFP4 2-seg CoW must also remain active
            p::Q4MetalKvSeqs seqs_nv{};
            seqs_nv.n_rows = rows;
            seqs_nv.is_nvfp4 = 1;
            for (int r = 0; r < rows; ++r) {
                seqs_nv.k_data[r] = bnv_s.ptr;
                seqs_nv.v_data[r] = bnv_s.ptr;
                seqs_nv.pfx_k_data[r] = bnv_p.ptr;
                seqs_nv.pfx_v_data[r] = bnv_p.ptr;
                seqs_nv.pfx_len[r] = pfx_len;
            }
            const bool ok_seqs_nv4 = p::q4_qsa_a10_attend_seqs(
                bq.as(), seqs_nv, bsel.as<int32_t>(), sel_cap, bcnt.as<int32_t>(),
                nullptr, nullptr, bout.as(), nullptr, bpart.as(),
                size_t(rows) * size_t(n_head) * size_t(dim + 2) * 8u,
                dim, n_head, n_kv, 0.0625f, stream);
            if (!ok_seqs_nv4) {
                std::printf("FAIL: Apple9 q4_qsa_a10_attend_seqs(NVFP4 CoW) blocked by M3_OPS_OPT=1\n");
                ++bad;
            }

            // Multi-seq Q8_0 2-seg CoW must also remain active
            p::Q4MetalKvSeqs seqs_q8{};
            seqs_q8.n_rows = rows;
            seqs_q8.is_q8 = 1;
            for (int r = 0; r < rows; ++r) {
                seqs_q8.k_data[r] = bq8c_s.ptr;
                seqs_q8.k_scales[r] = bq8s_s.ptr;
                seqs_q8.v_data[r] = bq8c_s.ptr;
                seqs_q8.v_scales[r] = bq8s_s.ptr;
                seqs_q8.pfx_k_data[r] = bq8c_p.ptr;
                seqs_q8.pfx_k_scales[r] = bq8s_p.ptr;
                seqs_q8.pfx_v_data[r] = bq8c_p.ptr;
                seqs_q8.pfx_v_scales[r] = bq8s_p.ptr;
                seqs_q8.pfx_len[r] = pfx_len;
            }
            const bool ok_seqs_q8 = p::q4_qsa_a10_attend_seqs(
                bq.as(), seqs_q8, bsel.as<int32_t>(), sel_cap, bcnt.as<int32_t>(),
                nullptr, nullptr, bout.as(), nullptr, bpart.as(),
                size_t(rows) * size_t(n_head) * size_t(dim + 2) * 8u,
                dim, n_head, n_kv, 0.0625f, stream);
            if (!ok_seqs_q8) {
                std::printf("FAIL: Apple9 q4_qsa_a10_attend_seqs(Q8 CoW) blocked by M3_OPS_OPT=1\n");
                ++bad;
            }
            ck(g::stream_synchronize(stream));

            p::metal_qsa_a9_cow_fast_set_override(-1);
            md::set_metal_m3_ops_opt_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }

        // (h) M3BanditKey non-aliasing + sparse MoE (n < 4) zero-measurement guard
        {
            const uint64_t k_dense = md::m3_mm_bandit_key_u64_for_test(12, 16, 2048, 2048, false, false, 1);
            const uint64_t k_moe_dir = md::m3_mm_bandit_key_u64_for_test(12, 16, 2048, 2048, true, false, 16);
            const uint64_t k_moe_idx = md::m3_mm_bandit_key_u64_for_test(12, 16, 2048, 2048, true, true, 16);
            const uint64_t k_moe_n4 = md::m3_mm_bandit_key_u64_for_test(12, 16, 2048, 2048, true, false, 4);
            const uint64_t k_moe_n32 = md::m3_mm_bandit_key_u64_for_test(12, 16, 2048, 2048, true, false, 32);
            if (k_dense == k_moe_dir || k_dense == k_moe_idx || k_moe_dir == k_moe_idx ||
                k_moe_dir == k_moe_n4 || k_moe_dir == k_moe_n32 || k_moe_n4 == k_moe_n32) {
                std::printf("FAIL: M3BanditKey aliased across launch kinds or expert counts\n");
                ++bad;
            }

            // Sparse MoE (n = 2 < 4) must NOT trigger synchronous bandit measurement or insert a bandit slot
            md::reset_m3_ops_bandits_for_test();
            md::set_mm_backend_for_test(1);
            md::set_m3_mm_tk64_for_test(-1);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_m3_ops_opt_for_test(2);  // Bandit mode
            const int no_sp = 2048, ni_sp = 2048, n_exp_sp = 2;
            const size_t wb_one = k::native_mmvq_weight_bytes(12, ni_sp, no_sp);
            std::vector<uint8_t> zeros_w(wb_one * size_t(n_exp_sp), 0u);
            Buffer dw(zeros_w.size()), qx(p::Mmq::q8_bytes(16, ni_sp)), dy(size_t(16) * size_t(no_sp) * 4);
            dw.put(zeros_w.data(), zeros_w.size());
            ck(g::memset_async(qx.ptr, 0, p::Mmq::q8_bytes(16, ni_sp), stream));
            int32_t b_sp[3] = {0, 8, 16};
            Buffer db(sizeof(b_sp));
            db.put(b_sp, sizeof(b_sp));
            // Pass large prompt-wide total=8192 with n=2, max_rows=8: must skip sync bandit & leave 0 slots!
            mmq.mul(dw.ptr, 12, no_sp, ni_sp, wb_one, n_exp_sp, qx.ptr,
                    db.as<int32_t>(), nullptr, 8192, 8, dy.as(), no_sp, stream);
            ck(g::stream_synchronize(stream));
            if (md::m3_mm_bandit_slot_count_for_test() != 0u) {
                std::printf("FAIL: sparse MoE (n=2 < 4) polluted bandit table (%zu slots)\n",
                            md::m3_mm_bandit_slot_count_for_test());
                ++bad;
            }
            md::set_metal_m3_ops_opt_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::reset_m3_ops_bandits_for_test();
        }

        std::printf("  5d. Apple9 QSA_A9_COW_FAST+M3_OPS_OPT coexistence & BanditKey/sparse-MoE guards: %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    // 5e. apple9-m3-24g default graduation: metal_m3_ops_opt_policy() + live metal_m3_ops_opt_mode() (ov=-1)
    {
        const int bad_before = bad;
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        auto make_topo = [](int cores, uint64_t ram_bytes, int gen, bool a10, bool a11) {
            md::MetalHwTopo t{};
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_bytes;
            t.working_set_bytes = ram_bytes * 3ULL / 4ULL;
            t.gpu_gen = gen;
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            return t;
        };
        auto chk = [&](bool cond, const char* label, const char* what) {
            if (!cond) {
                std::printf("FAIL [5e %s]: %s\n", label, what);
                ++bad;
            }
        };

        struct PolicySku {
            const char* name;
            md::MetalHwTopo topo;
            bool expect_default_direct;
        };
        const std::vector<PolicySku> skus = {
            {"M3 8c 24G",          make_topo( 8, 24 * kGiB,     15, false, false), true },
            {"M3 10c 24G",         make_topo(10, 24 * kGiB,     15, false, false), true },
            {"M3 10c >18G",        make_topo(10, 18 * kGiB + 1, 15, false, false), true },
            {"M3 10c 16G",         make_topo(10, 16 * kGiB,     15, false, false), false},
            {"M3 10c 18G",         make_topo(10, 18 * kGiB,     15, false, false), false},
            {"M3 10c 32G",         make_topo(10, 32 * kGiB,     15, false, false), false},
            {"M3 Pro 14c 24G",     make_topo(14, 24 * kGiB,     15, false, false), false},
            {"M3 Max 40c 128G",    make_topo(40, 128 * kGiB,    15, false, false), false},
            {"M4 10c 16G",         make_topo(10, 16 * kGiB,     16, false, false), false},
            {"M4 10c 24G",         make_topo(10, 24 * kGiB,     16, false, false), false},
            {"M5 8c 16G",          make_topo( 8, 16 * kGiB,     17, true,  false), false},
            {"M5 Pro 20c 64G",     make_topo(20, 64 * kGiB,     17, true,  false), false},
            {"M5 Ultra 64c 256G",  make_topo(64, 256 * kGiB,    17, true,  false), false},
            {"M1 8c 16G",          make_topo( 8, 16 * kGiB,     13, false, false), false},
            {"M2 10c 24G",         make_topo(10, 24 * kGiB,     14, false, false), false},
            {"Apple11 gen15 24G",  make_topo(10, 24 * kGiB,     15, false, true ), false},
            {"Apple11 64c 256G",   make_topo(64, 256 * kGiB,    18, true,  true ), false},
        };

        // (i) Pure metal_m3_ops_opt_policy() matrix (independent of process env)
        for (const auto& s : skus) {
            const md::MetalM3OpsMode want_unset =
                s.expect_default_direct ? md::MetalM3OpsMode::Direct : md::MetalM3OpsMode::Off;
            for (bool broad : {false, true}) {
                chk(md::metal_m3_ops_opt_policy(nullptr, true, true, s.topo, broad) == want_unset,
                    s.name, "policy(nullptr, opt=1, at=1) mismatch");
                chk(md::metal_m3_ops_opt_policy("", true, true, s.topo, broad) == want_unset,
                    s.name, "policy(\"\", opt=1, at=1) mismatch");

                // Explicit falsy & unrecognized garbage fail closed to Off (even on apple9-m3-24g)
                for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "no", "NO", "garbage"}) {
                    chk(md::metal_m3_ops_opt_policy(off_v, true, true, s.topo, broad) == md::MetalM3OpsMode::Off,
                        s.name, "policy(off/garbage) must be Off");
                }
                // Explicit Direct / Bandit (Apple11 always fails closed to Off)
                const md::MetalM3OpsMode want_dir =
                    s.topo.is_apple11 ? md::MetalM3OpsMode::Off : md::MetalM3OpsMode::Direct;
                const md::MetalM3OpsMode want_ban =
                    s.topo.is_apple11 ? md::MetalM3OpsMode::Off : md::MetalM3OpsMode::Bandit;
                for (const char* dir_v : {"1", "on", "true", "yes", "direct", "DIRECT"}) {
                    chk(md::metal_m3_ops_opt_policy(dir_v, true, true, s.topo, broad) == want_dir,
                        s.name, "policy(direct) mismatch");
                }
                for (const char* ban_v : {"2", "bandit", "BANDIT", "auto", "AUTO"}) {
                    chk(md::metal_m3_ops_opt_policy(ban_v, true, true, s.topo, broad) == want_ban,
                        s.name, "policy(bandit/auto) mismatch");
                }
                // AUTOTUNE=0 or optimize=false always forces Off
                for (const char* env_v : {static_cast<const char*>(nullptr), "", "1", "2", "bandit"}) {
                    chk(md::metal_m3_ops_opt_policy(env_v, true, false, s.topo, broad) == md::MetalM3OpsMode::Off,
                        s.name, "policy(at=0) must be Off");
                    chk(md::metal_m3_ops_opt_policy(env_v, false, true, s.topo, broad) == md::MetalM3OpsMode::Off,
                        s.name, "policy(opt=0) must be Off");
                }
            }
        }

        // (ii) Live metal_m3_ops_opt_mode() & downstream dispatch gates with ov=-1 + hw_topo override
        const char* raw_m3_ops_env = std::getenv("STRATA_METAL_M3_OPS_OPT");
        const bool m3_ops_env_unset = (!raw_m3_ops_env || !*raw_m3_ops_env);
        const bool env_no_override =
            m3_ops_env_unset &&
            (std::getenv("STRATA_METAL_MULR16") == nullptr) &&
            (std::getenv("STRATA_METAL_Q568_K1") == nullptr) &&
            (std::getenv("STRATA_METAL_QSA_A10_FAST") == nullptr) &&
            (std::getenv("STRATA_METAL_QSA_A10_MERGE_V2") == nullptr) &&
            (std::getenv("STRATA_METAL_IQ3_MMA") == nullptr);

        if (m3_ops_env_unset) {
            md::set_m5_decode_for_test(-1);
            md::set_metal_m3_broad_opt_override_for_test(0);
            p::metal_qsa_a10_fast_set_override(-1);
            p::metal_qsa_a10_merge_v2_set_override(-1);

            for (const auto& s : skus) {
                md::set_hw_topo_override_for_test(&s.topo);
                g::metal::set_optimize(true);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_m3_ops_opt_for_test(-1);

                const md::MetalM3OpsMode want_mode =
                    md::metal_m3_ops_opt_policy(nullptr, true, true, s.topo, false);
                chk(md::metal_m3_ops_opt_mode() == want_mode, s.name, "live mode(ov=-1) != policy");
                chk(md::metal_m3_ops_opt_enabled() == (want_mode != md::MetalM3OpsMode::Off),
                    s.name, "live enabled(ov=-1) mismatch");

                if (s.expect_default_direct) {
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Direct,
                        s.name, "apple9-m3-24g live default must be Direct");
                    if (env_no_override) {
                        chk(p::metal_qsa_a10_fast_enabled(), s.name, "apple9-m3-24g ov=-1 qsa_a10_fast expected true");
                        chk(p::metal_qsa_a10_merge_v2_enabled(), s.name, "apple9-m3-24g ov=-1 qsa_a10_merge_v2 expected true");
                        chk(md::metal_q568_k1_mode() == 2, s.name, "apple9-m3-24g ov=-1 q568_k1 expected 2");
                        chk(md::metal_mulr16_mode() == 1, s.name, "apple9-m3-24g ov=-1 mulr16 expected 1");
                        chk(md::metal_iq3_mma_enabled(), s.name, "apple9-m3-24g ov=-1 iq3_mma expected true");
                    }

                    // Rollback via ov=0 (m3_ops_opt=0 leaves independent iq3_mma default ON; AUTOTUNE=0 rolls both back)
                    md::set_metal_m3_ops_opt_for_test(0);
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off,
                        s.name, "apple9-m3-24g ov=0 must roll back to Off");
                    if (env_no_override) {
                        chk(!p::metal_qsa_a10_fast_enabled(), s.name, "apple9-m3-24g ov=0 qsa_a10_fast must be false");
                        chk(!p::metal_qsa_a10_merge_v2_enabled(), s.name, "apple9-m3-24g ov=0 qsa_a10_merge_v2 must be false");
                        chk(md::metal_q568_k1_mode() == 0, s.name, "apple9-m3-24g ov=0 q568_k1 must be 0");
                        chk(md::metal_mulr16_mode() == 0, s.name, "apple9-m3-24g ov=0 mulr16 must be 0");
                        chk(md::metal_iq3_mma_enabled(), s.name, "apple9-m3-24g ov=0 iq3_mma stays true");
                    }

                    // Upgrade via ov=2 (Bandit)
                    md::set_metal_m3_ops_opt_for_test(2);
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Bandit,
                        s.name, "apple9-m3-24g ov=2 must upgrade to Bandit");

                    // Rollback via AUTOTUNE=0 (with ov=-1)
                    md::set_metal_m3_ops_opt_for_test(-1);
                    md::set_metal_autotune_override_for_test(0);
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off,
                        s.name, "apple9-m3-24g AUTOTUNE=0 must force Off");
                    if (env_no_override) {
                        chk(!p::metal_qsa_a10_fast_enabled(), s.name, "apple9-m3-24g AUTOTUNE=0 qsa_a10_fast must be false");
                        chk(!p::metal_qsa_a10_merge_v2_enabled(), s.name, "apple9-m3-24g AUTOTUNE=0 qsa_a10_merge_v2 must be false");
                        chk(md::metal_q568_k1_mode() == 0, s.name, "apple9-m3-24g AUTOTUNE=0 q568_k1 must be 0");
                        chk(md::metal_mulr16_mode() == 0, s.name, "apple9-m3-24g AUTOTUNE=0 mulr16 must be 0");
                        chk(!md::metal_iq3_mma_enabled(), s.name, "apple9-m3-24g AUTOTUNE=0 iq3_mma must be false");
                    }

                    // Rollback via optimize=false (with ov=-1, AUTOTUNE=1)
                    md::set_metal_autotune_override_for_test(1);
                    g::metal::set_optimize(false);
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off,
                        s.name, "apple9-m3-24g optimize=false must force Off");
                    g::metal::set_optimize(true);
                } else {
                    chk(md::metal_m3_ops_opt_mode() == md::MetalM3OpsMode::Off,
                        s.name, "non-apple9-m3-24g live default(ov=-1) must stay Off");
                }
            }

            md::set_metal_m3_ops_opt_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_m3_broad_opt_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(true);
        }

        std::printf("  5e. apple9-m3-24g default graduation (policy + live ov=-1 & rollback): %s\n",
                    bad == bad_before ? "PASS" : "FAIL");
    }

    md::set_mm_backend_for_test(-1);
    std::printf("[5/5] Wave 2 M3 ops generalization & Bandit suite: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// 6. Wave 2 Gate 0 benchmark harness (--bench-g0): G0-2 (TK=64 + deq32 + uint4 xa) and G0-3 (Metal 3 Split-K)
void run_bench_g0(g::Stream stream) {
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    md::set_mm_backend_for_test(1);
    const auto topo = md::hw_topo();
    std::printf("\n=== Wave 2 Gate 0 Benchmark (Metal 3, device=%s, gpu_cores=%d, gpu_gen=%d) ===\n",
                topo.device_name.c_str(), topo.gpu_cores, topo.gpu_gen);

    p::Mmq mmq;
    constexpr int kHot6Types[] = {12, 13, 14, 8, 18, 21};  // q4_K, q5_K, q6_K, q8_0, iq3_xxs, iq3_s

    auto measure_ms = [&](auto&& fn, int warmup, int reps) -> double {
        for (int w = 0; w < warmup; ++w) fn();
        ck(g::stream_synchronize(stream));
        double best_ms = 1e30;
        for (int round = 0; round < 3; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) fn();
            ck(g::stream_synchronize(stream));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              double(reps);
            best_ms = std::min(best_ms, ms);
        }
        return best_ms;
    };

    // ---- G0-2a: MoE shapes (E=16x8, E=32x16, E=32x32) x (N=1024 K=512, N=2048 K=2048) ----
    std::printf("\n--- G0-2a: MoE Fused TK=32 vs TK=64(deq32+u4) vs dq+gemm ---\n");
    std::printf("%-8s %-19s | %8s %6s | %8s %6s %6s | %8s %6s %7s\n",
                "Type", "Shape", "TK32 ms", "TF", "TK64 ms", "TF", "vs32", "DQ+G ms", "TF", "64vsDQ");
    struct MoeShape { const char* tag; int n_exp, rpe, no, ni; };
    const std::vector<MoeShape> moe_shapes = {
        {"E=16x8  N1024 K512 ", 16,  8, 1024,  512},
        {"E=16x8  N2048 K2048", 16,  8, 2048, 2048},
        {"E=32x16 N1024 K512 ", 32, 16, 1024,  512},
        {"E=32x16 N2048 K2048", 32, 16, 2048, 2048},
        {"E=32x32 N1024 K512 ", 32, 32, 1024,  512},
        {"E=32x32 N2048 K2048", 32, 32, 2048, 2048},
    };
    for (int type : kHot6Types) {
        for (const auto& sh : moe_shapes) {
            const int total_rows = sh.n_exp * sh.rpe;
            const size_t wb_one = k::native_mmvq_weight_bytes(type, sh.ni, sh.no);
            auto wf_one = values(size_t(sh.no) * size_t(sh.ni), 0.4f);
            std::vector<uint8_t> one;
            std::vector<float> dummy_deq;
            quantize_and_dequant(type, sh.no, sh.ni, wf_one, one, dummy_deq);

            Buffer dw(wb_one * size_t(sh.n_exp));
            for (int e = 0; e < sh.n_exp; ++e) {
                ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(e) * wb_one,
                                  one.data(), wb_one, g::kHostToDevice));
            }
            auto xf = values(size_t(total_rows) * size_t(sh.ni), 0.5f);
            Buffer dx(xf), qx(p::Mmq::q8_bytes(total_rows, sh.ni)),
                dy(size_t(total_rows) * size_t(sh.no) * sizeof(float));
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, type, sh.ni, sh.ni, total_rows, stream);
            std::vector<int32_t> bounds(size_t(sh.n_exp) + 1);
            for (int e = 0; e <= sh.n_exp; ++e) bounds[size_t(e)] = e * sh.rpe;
            Buffer db(bounds.size() * sizeof(int32_t));
            db.put(bounds.data(), bounds.size() * sizeof(int32_t));
            ck(g::stream_synchronize(stream));

            const double flops = 2.0 * double(total_rows) * double(sh.no) * double(sh.ni);
            const int reps = (sh.ni >= 2048) ? 8 : 15;

            md::set_m3_gemm_sk_for_test(0);
            md::set_m3_mm_tk64_for_test(0);
            const double ms32 = measure_ms([&]() {
                mmq.mul(dw.ptr, type, sh.no, sh.ni, wb_one, sh.n_exp, qx.ptr,
                        db.as<int32_t>(), nullptr, total_rows, sh.rpe, dy.as(), sh.no, stream);
            }, 2, reps);

            md::set_m3_mm_tk64_for_test(1);
            const double ms64 = measure_ms([&]() {
                mmq.mul(dw.ptr, type, sh.no, sh.ni, wb_one, sh.n_exp, qx.ptr,
                        db.as<int32_t>(), nullptr, total_rows, sh.rpe, dy.as(), sh.no, stream);
            }, 2, reps);

            md::set_m3_mm_tk64_for_test(0);
            const double ms_dq = measure_ms([&]() {
                for (int e = 0; e < sh.n_exp; ++e) {
                    const void* we = static_cast<const uint8_t*>(dw.ptr) + size_t(e) * wb_one;
                    const void* xe = static_cast<const uint8_t*>(qx.ptr) +
                                     size_t(e * sh.rpe) * size_t(sh.ni) * 2u;
                    float* ye = dy.as() + size_t(e * sh.rpe) * size_t(sh.no);
                    md::DqStoreLease lease;
                    if (const void* cur = md::dq_to_half_cached_leased(we, type, sh.no, sh.ni, stream, lease)) {
                        md::mm_gemm(xe, cur, ye, sh.rpe, sh.no, sh.ni, false, stream);
                    }
                }
            }, 2, std::max(3, reps / 2));

            const double tf32 = (flops / (ms32 * 1e-3)) * 1e-12;
            const double tf64 = (flops / (ms64 * 1e-3)) * 1e-12;
            const double tfdq = (flops / (ms_dq * 1e-3)) * 1e-12;
            std::printf("%-8s %-19s | %8.3f %6.2f | %8.3f %6.2f %5.2fx | %8.3f %6.2f %6.2fx\n",
                        md::quant_name(type), sh.tag,
                        ms32, tf32, ms64, tf64, ms32 / ms64, ms_dq, tfdq, ms_dq / ms64);
        }
    }

    // ---- G0-2b: Dense crossover M in {64, 128, 256, 512} ----
    std::printf("\n--- G0-2b: Dense Crossover (M=64,128,256,512) TK=32(64x64) vs TK=64(32x64) vs dq+gemm ---\n");
    std::printf("%-8s %-19s | %8s %6s | %8s %6s %6s | %8s %6s %7s\n",
                "Type", "Shape", "TK32 ms", "TF", "TK64 ms", "TF", "vs32", "DQ+G ms", "TF", "64vsDQ");
    struct DenseNk { int no, ni; };
    const std::vector<DenseNk> dense_nks = {{1024, 512}, {2048, 2048}};
    for (int type : kHot6Types) {
        for (const auto& nk : dense_nks) {
            const int max_m = 512;
            const size_t wb_one = k::native_mmvq_weight_bytes(type, nk.ni, nk.no);
            auto wf = values(size_t(nk.no) * size_t(nk.ni), 0.4f);
            std::vector<uint8_t> packed;
            std::vector<float> dummy_deq;
            quantize_and_dequant(type, nk.no, nk.ni, wf, packed, dummy_deq);
            Buffer dw(wb_one);
            dw.put(packed.data(), wb_one);

            auto xf = values(size_t(max_m) * size_t(nk.ni), 0.5f);
            Buffer dx(xf), qx(p::Mmq::q8_bytes(max_m, nk.ni)),
                dy(size_t(max_m) * size_t(nk.no) * sizeof(float));
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, type, nk.ni, nk.ni, max_m, stream);
            ck(g::stream_synchronize(stream));

            for (int m : {64, 128, 256, 512}) {
                int32_t b01[2] = {0, m};
                Buffer db(sizeof(b01));
                db.put(b01, sizeof(b01));
                const double flops = 2.0 * double(m) * double(nk.no) * double(nk.ni);
                const int reps = (nk.ni >= 2048 && m >= 256) ? 8 : 15;

                // 1-expert bounds={0,m} routes directly to mm_mul_launch for M >= 128 so we compare fused vs dq+gemm cleanly.
                md::set_m3_gemm_sk_for_test(0);
                md::set_m3_mm_tk64_for_test(0);
                const double ms32 = measure_ms([&]() {
                    mmq.mul(dw.ptr, type, nk.no, nk.ni, wb_one, 1, qx.ptr,
                            db.as<int32_t>(), nullptr, m, m, dy.as(), nk.no, stream);
                }, 2, reps);

                md::set_m3_mm_tk64_for_test(2);  // force 32x64x64 even when M > 32
                const double ms64 = measure_ms([&]() {
                    mmq.mul(dw.ptr, type, nk.no, nk.ni, wb_one, 1, qx.ptr,
                            db.as<int32_t>(), nullptr, m, m, dy.as(), nk.no, stream);
                }, 2, reps);

                md::set_m3_mm_tk64_for_test(0);
                const double ms_dq = measure_ms([&]() {
                    md::DqStoreLease lease;
                    if (const void* cur = md::dq_to_half_cached_leased(dw.ptr, type, nk.no, nk.ni, stream, lease)) {
                        md::mm_gemm(qx.ptr, cur, dy.as(), m, nk.no, nk.ni, false, stream);
                    }
                }, 2, reps);

                char tag[32];
                std::snprintf(tag, sizeof(tag), "M=%-3d N%-4d K%-4d", m, nk.no, nk.ni);
                const double tf32 = (flops / (ms32 * 1e-3)) * 1e-12;
                const double tf64 = (flops / (ms64 * 1e-3)) * 1e-12;
                const double tfdq = (flops / (ms_dq * 1e-3)) * 1e-12;
                std::printf("%-8s %-19s | %8.3f %6.2f | %8.3f %6.2f %5.2fx | %8.3f %6.2f %6.2fx\n",
                            md::quant_name(type), tag,
                            ms32, tf32, ms64, tf64, ms32 / ms64, ms_dq, tfdq, ms_dq / ms64);
            }
        }
    }
    md::set_m3_mm_tk64_for_test(-1);
    md::dq_store_release_uncaptured(stream);

    // ---- G0-3: Metal 3 Split-K Dense GEMM ----
    std::printf("\n--- G0-3: Metal 3 Dense GEMM Baseline(ks=1) vs AutoSK(target=max(32,4*c)) vs BestSK(ks in {2,4,8}) ---\n");
    std::printf("%-8s %-18s | %8s %6s | %8s %6s %6s | %8s %6s %6s %-10s\n",
                "Prec", "Shape", "Base ms", "TF", "AutoSK", "TF", "vsB", "BestSK", "TF", "vsB", "ks(auto)");
    const int max_m = 1024, max_n = 4096, max_k = 4096;
    auto af_max = values(size_t(max_m) * size_t(max_k), 0.5f);
    auto bf_max = values(size_t(max_n) * size_t(max_k), 0.4f);
    std::vector<_Float16> a_h(af_max.size()), b_h(bf_max.size());
    std::vector<uint16_t> b_bf(bf_max.size());
    for (size_t i = 0; i < af_max.size(); ++i) a_h[i] = _Float16(af_max[i]);
    for (size_t i = 0; i < bf_max.size(); ++i) {
        b_h[i] = _Float16(bf_max[i]);
        b_bf[i] = float_to_bf16(bf_max[i]);
    }
    Buffer da(a_h.size() * 2), db_f16(b_h.size() * 2), db_bf16(b_bf.size() * 2),
        dy(size_t(max_m) * size_t(max_n) * sizeof(float));
    da.put(a_h.data(), a_h.size() * 2);
    db_f16.put(b_h.data(), b_h.size() * 2);
    db_bf16.put(b_bf.data(), b_bf.size() * 2);

    const md::GemmPrec precs[] = {md::GemmPrec::F16, md::GemmPrec::F16_BF16};
    const char* pnames[] = {"F16", "F16_BF16"};
    md::set_metal_m3_bf16_f16_for_test(1);

    for (int pi = 0; pi < 2; ++pi) {
        const md::GemmPrec prec = precs[pi];
        const void* db_ptr = (prec == md::GemmPrec::F16) ? db_f16.ptr : db_bf16.ptr;
        for (int k_dim : {2048, 4096}) {
            for (int m : {128, 256, 512, 1024}) {
                for (int n : {64, 256, 512, 1024, 2048, 4096}) {
                    const double flops = 2.0 * double(m) * double(n) * double(k_dim);
                    const int reps = (double(m) * double(n) * double(k_dim) >= 4e9) ? 4 : 8;

                    md::set_m3_gemm_sk_for_test(0);
                    const double ms_base = measure_ms([&]() {
                        md::mm_gemm_ex(da.ptr, db_ptr, dy.as(), m, n, k_dim, prec, stream);
                    }, 2, reps);

                    int auto_tm = 64, auto_tn = 64;
                    const int auto_ks = md::metal_m3_gemm_choose_sk(m, n, k_dim, topo.gpu_cores, auto_tm, auto_tn);

                    double ms_auto = ms_base;
                    double best_sk_ms = ms_base;
                    int best_ks = 1;
                    const uint64_t out_bytes = 4ULL * uint64_t(m) * uint64_t(n);
                    constexpr uint64_t kSkCap = uint64_t(8) << 20;
                    for (int cand : {2, 4, 8}) {
                        if ((k_dim % (cand * 32)) != 0) continue;
                        if (out_bytes > kSkCap / uint64_t(cand)) continue;
                        md::set_m3_gemm_sk_for_test(1, cand, 0);
                        const double ms_c = measure_ms([&]() {
                            md::mm_gemm_ex(da.ptr, db_ptr, dy.as(), m, n, k_dim, prec, stream);
                        }, 2, reps);
                        if (cand == auto_ks) ms_auto = ms_c;
                        if (ms_c < best_sk_ms) {
                            best_sk_ms = ms_c;
                            best_ks = cand;
                        }
                    }

                    char shape_s[32], ks_s[24];
                    std::snprintf(shape_s, sizeof(shape_s), "M%-4d N%-4d K%-4d", m, n, k_dim);
                    std::snprintf(ks_s, sizeof(ks_s), "ks=%d(a=%d)", best_ks, auto_ks > 0 ? auto_ks : 1);
                    const double tf_b = (flops / (ms_base * 1e-3)) * 1e-12;
                    const double tf_a = (flops / (ms_auto * 1e-3)) * 1e-12;
                    const double tf_s = (flops / (best_sk_ms * 1e-3)) * 1e-12;
                    std::printf("%-8s %-18s | %8.3f %6.2f | %8.3f %6.2f %5.2fx | %8.3f %6.2f %5.2fx %-10s\n",
                                pnames[pi], shape_s,
                                ms_base, tf_b,
                                ms_auto, tf_a, ms_base / ms_auto,
                                best_sk_ms, tf_s, ms_base / best_sk_ms, ks_s);
                }
            }
        }
    }

    md::dq_store_release_uncaptured(stream);
    md::set_m3_gemm_sk_for_test(-1);
    md::set_metal_m3_bf16_f16_for_test(-1);
    md::set_mm_backend_for_test(-1);
}

// 5. Microbenchmark: scalar vs m3 vs m4 on Qwen4 dense & MoE shapes
void run_bench(g::Stream stream, bool has_m4) {
    std::printf("\n=== Metal Matrix Backend Microbenchmark (Qwen4 shapes) ===\n");
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    p::Mmq mmq;

    struct BenchCase {
        const char* label;
        int type;
        int n_exp;
        int rows_per_exp;
        int no;
        int ni;
    };
    const std::vector<BenchCase> cases = {
        {"Dense IQ3_XXS  M=512  N=4096 K=2048", 18,  1, 512, 4096, 2048},
        {"Dense Q8_0     M=512  N=4096 K=2048",  8,  1, 512, 4096, 2048},
        {"MoE   IQ3_XXS  E=32x16 N=2048 K=2048", 18, 32,  16, 2048, 2048},
        {"MoE   Q8_0     E=32x16 N=2048 K=2048",  8, 32,  16, 2048, 2048},
    };

    const int modes[] = {0, 1, 2};
    const char* mode_names[] = {"scalar", "m3", "m4"};

    for (const auto& bc : cases) {
        const int total_rows = bc.n_exp * bc.rows_per_exp;
        const size_t wb_one = k::native_mmvq_weight_bytes(bc.type, bc.ni, bc.no);
        auto wf_one = values(size_t(bc.no) * size_t(bc.ni), 0.4f);
        std::vector<uint8_t> one;
        std::vector<float> dummy_deq;
        quantize_and_dequant(bc.type, bc.no, bc.ni, wf_one, one, dummy_deq);

        Buffer dw(wb_one * size_t(bc.n_exp));
        for (int e = 0; e < bc.n_exp; ++e) {
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(e) * wb_one,
                              one.data(), wb_one, g::kHostToDevice));
        }

        auto xf = values(size_t(total_rows) * size_t(bc.ni), 0.5f);
        Buffer dx(xf), qx(p::Mmq::q8_bytes(total_rows, bc.ni)), dy(size_t(total_rows) * size_t(bc.no) * sizeof(float));

        std::vector<int32_t> bounds;
        std::unique_ptr<Buffer> db;
        if (bc.n_exp > 1) {
            bounds.resize(size_t(bc.n_exp) + 1);
            for (int e = 0; e <= bc.n_exp; ++e) bounds[size_t(e)] = e * bc.rows_per_exp;
            db = std::make_unique<Buffer>(bounds.size() * sizeof(int32_t));
            db->put(bounds.data(), bounds.size() * sizeof(int32_t));
        }

        const double flops = 2.0 * double(total_rows) * double(bc.no) * double(bc.ni);
        double ms_res[3] = {0.0, 0.0, 0.0};

        std::printf("\n%s\n", bc.label);
        for (int mi = 0; mi < 3; ++mi) {
            if (modes[mi] == 2 && !has_m4) {
                std::printf("  %-8s  (unavailable on this macOS)\n", mode_names[mi]);
                continue;
            }
            md::set_mm_backend_for_test(modes[mi]);
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, bc.type, bc.ni, bc.ni, total_rows, stream);
            ck(g::stream_synchronize(stream));

            auto run_once = [&]() {
                mmq.mul(dw.ptr, bc.type, bc.no, bc.ni, wb_one, bc.n_exp, qx.ptr,
                        db ? db->as<int32_t>() : nullptr, nullptr,
                        total_rows, bc.rows_per_exp, dy.as(), bc.no, stream);
            };
            // Warmup
            for (int w = 0; w < 3; ++w) run_once();
            ck(g::stream_synchronize(stream));

            const int reps = (modes[mi] == 0) ? 5 : 15;
            double best_ms = 1e30;
            for (int round = 0; round < 3; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) run_once();
                ck(g::stream_synchronize(stream));
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count() /
                                  double(reps);
                best_ms = std::min(best_ms, ms);
            }
            ms_res[mi] = best_ms;
            const double tflops = (flops / (best_ms * 1e-3)) * 1e-12;
            std::printf("  %-8s  %8.3f ms   %6.2f TFLOP/s\n", mode_names[mi], best_ms, tflops);
        }
        if (ms_res[0] > 0.0 && ms_res[1] > 0.0) {
            std::printf("  speedup: m3 vs scalar = %.2fx", ms_res[0] / ms_res[1]);
            if (ms_res[2] > 0.0) std::printf("   |   m3 vs m4 = %.2fx", ms_res[2] / ms_res[1]);
            std::printf("\n");
        }
    }

    struct GemmBenchCase {
        const char* label;
        int m, n, k;
    };
    const std::vector<GemmBenchCase> gemm_cases = {
        {"Dense F16_BF16 M=1024 N=8192 K=256",  1024, 8192,  256},
        {"Dense F16_BF16 M=1024 N=2048 K=2048", 1024, 2048, 2048},
    };
    for (const auto& gc : gemm_cases) {
        auto af = values(size_t(gc.m) * size_t(gc.k), 0.5f);
        auto bf = values(size_t(gc.n) * size_t(gc.k), 0.4f);
        std::vector<_Float16> a_h(af.size());
        std::vector<uint16_t> b_bf(bf.size());
        for (size_t i = 0; i < af.size(); ++i) a_h[i] = _Float16(af[i]);
        for (size_t i = 0; i < bf.size(); ++i) b_bf[i] = float_to_bf16(bf[i]);

        Buffer da(a_h.size() * 2), db(b_bf.size() * 2), dy(size_t(gc.m) * size_t(gc.n) * sizeof(float));
        da.put(a_h.data(), a_h.size() * 2);
        db.put(b_bf.data(), b_bf.size() * 2);

        const double flops = 2.0 * double(gc.m) * double(gc.n) * double(gc.k);
        const char* cfg_names[] = {"m3_f32", "m3_bf16_f16", "m4"};
        double ms_res[3] = {0.0, 0.0, 0.0};

        std::printf("\n%s\n", gc.label);
        for (int ci = 0; ci < 3; ++ci) {
            if (ci == 2 && !has_m4) {
                std::printf("  %-12s  (unavailable on this macOS)\n", cfg_names[ci]);
                continue;
            }
            if (ci == 0) {
                md::set_mm_backend_for_test(1);
                md::set_metal_m3_bf16_f16_for_test(0);
            } else if (ci == 1) {
                md::set_mm_backend_for_test(1);
                md::set_metal_m3_bf16_f16_for_test(1);
            } else {
                md::set_mm_backend_for_test(2);
                md::set_metal_m3_bf16_f16_for_test(-1);
            }
            auto run_once = [&]() {
                md::mm_gemm_ex(da.ptr, db.ptr, dy.as(), gc.m, gc.n, gc.k, md::GemmPrec::F16_BF16, stream);
            };
            for (int w = 0; w < 3; ++w) run_once();
            ck(g::stream_synchronize(stream));

            const int reps = (ci == 0) ? 5 : 15;
            double best_ms = 1e30;
            for (int round = 0; round < 3; ++round) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) run_once();
                ck(g::stream_synchronize(stream));
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count() /
                                  double(reps);
                best_ms = std::min(best_ms, ms);
            }
            ms_res[ci] = best_ms;
            const double tflops = (flops / (best_ms * 1e-3)) * 1e-12;
            std::printf("  %-12s  %8.3f ms   %6.2f TFLOP/s\n", cfg_names[ci], best_ms, tflops);
        }
        if (ms_res[0] > 0.0 && ms_res[1] > 0.0) {
            std::printf("  speedup: m3_bf16_f16 vs m3_f32 = %.2fx", ms_res[0] / ms_res[1]);
            if (ms_res[2] > 0.0) std::printf("   |   m3_bf16_f16 vs m4 = %.2fx", ms_res[2] / ms_res[1]);
            std::printf("\n");
        }
    }
    md::set_metal_m3_bf16_f16_for_test(-1);
    md::set_mm_backend_for_test(-1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_g0 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        if (std::string(argv[i]) == "--bench-g0") do_bench_g0 = true;
    }

    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));
    g::metal::set_optimize(true);

    // Probe whether Metal 4 MPP is available on this host
    md::set_mm_backend_for_test(2);
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_mm_backend_for_test(-1);
    std::printf("Host Metal 4 MPP available: %s (default backend: %s)\n",
                has_m4 ? "yes" : "no", md::mm_backend_name());

    int bad = 0;
    bad += test_msl31_compile_gate();
    bad += test_backend_guards();
    bad += test_force_m3_full_fallback_guards(has_m4);
    bad += test_gemm_parity(stream, has_m4);
    bad += test_quantized_m3_parity(stream, has_m4);
    bad += test_m3_ops_generalization_and_bandit(stream);

    if (bad == 0 && do_bench) {
        run_bench(stream, has_m4);
    }
    if (bad == 0 && do_bench_g0) {
        run_bench_g0(stream);
    }

    ck(g::stream_destroy(stream));
    ggml_quantize_free();
    std::printf("\npoly_mm_m3_parity: %s (%d total failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
