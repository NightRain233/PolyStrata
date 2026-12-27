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
#include "../src/poly/gemm_swizzle.hpp"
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

    // STRATA_METAL_M3_BF16_F16: explicit env > metal_tier_defaults_now().m3_bf16_f16 (default OFF),
    // honors test overrides (0/1/-1), STRATA_METAL_M3_BROAD_OPT, and STRATA_METAL_AUTOTUNE=0 rollback.
    const int env_bf16_f16_tri = md::parse_optional_bool_str(std::getenv("STRATA_METAL_M3_BF16_F16"));
    const bool env_bf16_f16_on =
        md::resolve_metal_bool_override(env_bf16_f16_tri, md::metal_tier_defaults_now().m3_bf16_f16);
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
    md::metal_gemm_swizzle_set_override(1, false);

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
        expect_false(p::metal_qsa_score_r256_enabled(), "metal_qsa_score_r256_enabled");
        expect_false(p::metal_qsa_score_r256_grouped_enabled(), "metal_qsa_score_r256_grouped_enabled");
        expect_false(md::qsa_score_r256_mpp_ready(), "qsa_score_r256_mpp_ready");
        expect_false(md::metal_gemm_swizzle_enabled(), "metal_gemm_swizzle_enabled");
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
    md::metal_gemm_swizzle_set_override(-1, false);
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
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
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

    if (bad == 0 && do_bench) {
        run_bench(stream, has_m4);
    }

    ck(g::stream_destroy(stream));
    ggml_quantize_free();
    std::printf("\npoly_mm_m3_parity: %s (%d total failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
