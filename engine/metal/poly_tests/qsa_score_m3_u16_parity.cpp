// metal/poly_tests/qsa_score_m3_u16_parity.cpp - Unit parity, MSL 3.1 compile gate,
// policy/rollback checks, zero-VRAM verification, and --bench microbenchmark for pure-MSL-3.1
// 32x32 simdgroup_half8x8 monotonic-uint16 QSA indexer scoring (STRATA_METAL_QSA_SCORE_M3_U16).
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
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

namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kIdxBlock = 4;
constexpr int kTopBlocks = 512;
constexpr int kSelCap = kTopBlocks * kIdxBlock + kIdxBlock;
constexpr float kHalfMax = 65504.0f;

struct ScopedForceM3 {
    explicit ScopedForceM3(int mode) { md::set_metal_force_m3_override_for_test(mode); }
    ~ScopedForceM3() { md::set_metal_force_m3_override_for_test(-1); }
    ScopedForceM3(const ScopedForceM3&) = delete;
    ScopedForceM3& operator=(const ScopedForceM3&) = delete;
};

struct ScopedHwTopo {
    explicit ScopedHwTopo(const md::MetalHwTopo& topo) { md::set_hw_topo_override_for_test(&topo); }
    ~ScopedHwTopo() { md::set_hw_topo_override_for_test(nullptr); }
    ScopedHwTopo(const ScopedHwTopo&) = delete;
    ScopedHwTopo& operator=(const ScopedHwTopo&) = delete;
};

uint16_t encode_qsa_score_u16_cpu(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? uint16_t(0u) : uint16_t(1u);
    }
    const float clamped = std::min(sc, kHalfMax);
    const uint16_t hbits = ggml_fp32_to_fp16(clamped);
    return uint16_t(1u + uint32_t(hbits));
}

float clamp_f16_cpu(float v) {
    if (v > kHalfMax) v = kHalfMax;
    else if (v < -kHalfMax) v = -kHalfMax;
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

uint16_t expected_score_u16_cpu(const float* idx_q, const float* idx_pool_f32_quant,
                                int idx_heads, int idx_block, int max_blocks,
                                int64_t pos, bool uniform_committed, int t, int b) {
    const int64_t nv = uniform_committed ? (pos / int64_t(idx_block))
                                         : ((pos + int64_t(t) + 1LL) / int64_t(idx_block));
    const bool masked = (b >= max_blocks) || (int64_t(b) >= nv);
    if (masked) return uint16_t(0u);
    const float* kb = idx_pool_f32_quant + size_t(b) * size_t(kIdxDim);
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = idx_q + (size_t(t) * size_t(idx_heads) + size_t(h)) * size_t(kIdxDim);
        float d = 0.0f;
        for (int i = 0; i < kIdxDim; ++i) {
            d += clamp_f16_cpu(qh[i]) * kb[i];
        }
        if (d > 0.0f) total += d;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(float(kIdxDim));
    return encode_qsa_score_u16_cpu(total * inv_sqrt_d, false);
}

int test_msl31_compile_gate() {
    int bad = 0;
    MTL::Device* dev = g::metal::device();
    if (!dev) {
        std::printf("[FAIL] MSL 3.1 compile gate: no Metal device\n");
        return 1;
    }
    struct KernelSpec {
        const char* name;
        uint32_t min_threads;
    };
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    const std::string& src = md::qwen4_source();
    if (src.empty()) {
        std::printf("[FAIL] MSL 3.1 compile gate: empty qwen4_source()\n");
        pool->release();
        return 1;
    }
    MTL::CompileOptions* co = MTL::CompileOptions::alloc()->init();
    co->setLanguageVersion(MTL::LanguageVersion3_1);
    co->setMathMode(MTL::MathModeSafe);
    NS::Error* err = nullptr;
    MTL::Library* lib = dev->newLibrary(NS::String::string(src.c_str(), NS::UTF8StringEncoding), co, &err);
    co->release();
    if (!lib) {
        std::printf("[FAIL] MSL 3.1 compile gate: qwen4.metal compile failed: %s\n",
                    err ? err->localizedDescription()->utf8String() : "unknown error");
        pool->release();
        return 1;
    }
    const KernelSpec specs[] = {
        {"q4_qsa_score_m3_32x32_f16_u16", 128u},
        {"q4_qsa_score_m3_32x32_u16",     128u},
        {"q4_qsa_topk_u16_small_4",       256u},
        {"q4_qsa_topk_u16_2pass",         256u},
    };
    for (const KernelSpec& spec : specs) {
        MTL::Function* fn = lib->newFunction(NS::String::string(spec.name, NS::UTF8StringEncoding));
        if (!fn) {
            std::printf("[FAIL] MSL 3.1 compile gate: missing function %s\n", spec.name);
            ++bad;
            continue;
        }
        MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
        fn->release();
        if (!pso) {
            std::printf("[FAIL] MSL 3.1 compile gate: PSO failed for %s: %s\n",
                        spec.name, err ? err->localizedDescription()->utf8String() : "unknown error");
            ++bad;
            continue;
        }
        const uint32_t max_th = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup());
        if (max_th < spec.min_threads) {
            std::printf("[FAIL] MSL 3.1 compile gate: %s maxTotalThreadsPerThreadgroup=%u < %u\n",
                        spec.name, max_th, spec.min_threads);
            ++bad;
        }
        pso->release();
    }
    lib->release();
    pool->release();
    if (bad == 0) {
        std::printf("[PASS] MSL 3.1 compile gate (4/4 PSOs under LanguageVersion3_1 + MathModeSafe, maxThreads verified)\n");
    }
    return bad;
}

int test_policy_and_guards(g::Stream s) {
    int bad = 0;
    struct RestoreGuard {
        bool prev_opt = g::metal::optimize();
        ~RestoreGuard() {
            p::set_qsa_score_m3_u16_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_m3_broad_opt_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_mm_backend_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } guard;

    auto make_topo = [](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const md::MetalHwTopo m4_16g = make_topo(false, false, 16, 10, 16);
    const md::MetalHwTopo m3_8c_24g = make_topo(false, false, 15, 8, 24);
    const md::MetalHwTopo m3_10c_24g = make_topo(false, false, 15, 10, 24);
    const md::MetalHwTopo m3_16g = make_topo(false, false, 15, 10, 16);
    const md::MetalHwTopo m4_24g = make_topo(false, false, 16, 10, 24);
    const md::MetalHwTopo m5_pro_64g = make_topo(true, false, 17, 20, 64);
    const md::MetalHwTopo m5_ult_256g = make_topo(true, false, 17, 64, 256);
    const md::MetalHwTopo a11_64g = make_topo(true, true, 18, 20, 64);

    const bool env_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_M3_U16") < 0);

    // 1) Tier whitelist: strictly ON on verified apple9-m4-16g and apple9-m3-24g (8c/10c) with autotune=1;
    //    OFF on autotune=0 and all other tiers.
    for (const md::MetalHwTopo& verified : {m4_16g, m3_8c_24g, m3_10c_24g}) {
        ScopedHwTopo tg(verified);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_m3_broad_opt_override_for_test(0);
        p::set_qsa_score_m3_u16_for_test(-1);
        if (env_unset && !p::q4_metal_qsa_score_m3_u16_enabled()) {
            std::printf("[FAIL] policy: expected ON on verified Apple9 tier (gen=%d cores=%d) with autotune=1\n",
                        verified.gpu_gen, verified.gpu_cores);
            ++bad;
        }
        p::set_qsa_score_m3_u16_for_test(0);
        if (p::q4_metal_qsa_score_m3_u16_enabled()) {
            std::printf("[FAIL] policy: override=0 failed to disable (gen=%d cores=%d)\n",
                        verified.gpu_gen, verified.gpu_cores);
            ++bad;
        }
        p::set_qsa_score_m3_u16_for_test(1);
        if (!p::q4_metal_qsa_score_m3_u16_enabled()) {
            std::printf("[FAIL] policy: override=1 failed to enable (gen=%d cores=%d)\n",
                        verified.gpu_gen, verified.gpu_cores);
            ++bad;
        }
        p::set_qsa_score_m3_u16_for_test(-1);
        md::set_metal_autotune_override_for_test(0);
        if (env_unset && p::q4_metal_qsa_score_m3_u16_enabled()) {
            std::printf("[FAIL] policy: AUTOTUNE=0 failed to roll back verified Apple9 tier (gen=%d cores=%d)\n",
                        verified.gpu_gen, verified.gpu_cores);
            ++bad;
        }
    }

    for (const md::MetalHwTopo& excluded : {m3_16g, m4_24g, m5_pro_64g, m5_ult_256g, a11_64g}) {
        ScopedHwTopo tg(excluded);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_m3_broad_opt_override_for_test(1);
        p::set_qsa_score_m3_u16_for_test(-1);
        if (env_unset && p::q4_metal_qsa_score_m3_u16_enabled()) {
            std::printf("[FAIL] policy: leaked ON to unverified tier (gen=%d cores=%d)\n",
                        excluded.gpu_gen, excluded.gpu_cores);
            ++bad;
        }
    }

    // 2) Ready probe works under BOTH Metal3Simdgroup (including FORCE_M3=1) and Metal4Mpp; false when optimize=false.
    g::metal::set_optimize(true);
    md::set_metal_force_m3_override_for_test(1);
    if (!p::q4_qsa_score_m3_u16_ready(true) || !p::q4_qsa_score_m3_u16_ready(false)) {
        std::printf("[FAIL] policy: q4_qsa_score_m3_u16_ready must be true under FORCE_M3=1\n");
        ++bad;
    }
    md::set_metal_force_m3_override_for_test(0);
    if (!p::q4_qsa_score_m3_u16_ready(true) || !p::q4_qsa_score_m3_u16_ready(false)) {
        std::printf("[FAIL] policy: q4_qsa_score_m3_u16_ready must be true under default backend\n");
        ++bad;
    }
    g::metal::set_optimize(false);
    if (p::q4_qsa_score_m3_u16_ready(true) || p::q4_qsa_score_m3_u16_ready(false)) {
        std::printf("[FAIL] policy: q4_qsa_score_m3_u16_ready must be false when metal_optimize=false\n");
        ++bad;
    }
    g::metal::set_optimize(true);

    // 3) Invalid-argument & unaligned-pointer guards fail closed cleanly.
    Buffer dq(1024), dk(1024), dsc(1024);
    if (p::q4_qsa_score_m3_u16(nullptr, dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 4, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), nullptr, true, dsc.as<uint16_t>(), 16, 16, 4, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, nullptr, 16, 16, 4, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 4, 64, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 0, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 17, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 4, 128, 0, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), 15, 16, 4, 128, 4, 64, 16, s) ||
        p::q4_qsa_score_m3_u16(dq.as() + 1, dk.ptr, true, dsc.as<uint16_t>(), 16, 16, 4, 128, 4, 64, 16, s)) {
        std::printf("[FAIL] policy: invalid/unaligned guard failed to return false\n");
        ++bad;
    }

    if (bad == 0) {
        std::printf("[PASS] policy, rollback, ready probe, and argument guards\n");
    }
    return bad;
}

int test_score_and_topk_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    constexpr int kMaxRows = 128;
    constexpr int kMaxBlocksCap = 50000;
    constexpr int kMaxStride = (kMaxBlocksCap + 7) & ~7;

    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> dist(-0.85f, 0.85f);

    std::vector<float> h_q(size_t(kMaxRows) * kIdxHeads * kIdxDim);
    for (float& v : h_q) v = dist(rng);
    // Inject strong sparse peaks + negative-only blocks to exercise ReLU=0 (code 1u) and positive sorting.
    for (int r = 0; r < kMaxRows; ++r) {
        for (int i = 0; i < kIdxDim; ++i) {
            if ((r % 7) == 0) h_q[(size_t(r) * kIdxHeads + 0) * kIdxDim + size_t(i)] *= 1.8f;
        }
    }

    std::vector<float> h_pool_f32(size_t(kMaxBlocksCap) * kIdxDim);
    std::vector<float> h_pool_f16_q(size_t(kMaxBlocksCap) * kIdxDim);
    std::vector<uint16_t> h_pool_f16(size_t(kMaxBlocksCap) * kIdxDim);
    for (size_t i = 0; i < h_pool_f32.size(); ++i) {
        const float v = dist(rng);
        h_pool_f32[i] = v;
        h_pool_f16[i] = ggml_fp32_to_fp16(v);
        h_pool_f16_q[i] = ggml_fp16_to_fp32(h_pool_f16[i]);
    }
    // Inject a few high-magnitude salient blocks to test sharp top-K selectivity across the full 50K range.
    for (int b = 0; b < kMaxBlocksCap; b += 97) {
        for (int i = 0; i < kIdxDim; ++i) {
            const float v = 1.6f * ((i & 1) ? 1.0f : -1.0f);
            h_pool_f32[size_t(b) * kIdxDim + size_t(i)] = v;
            h_pool_f16[size_t(b) * kIdxDim + size_t(i)] = ggml_fp32_to_fp16(v);
            h_pool_f16_q[size_t(b) * kIdxDim + size_t(i)] = ggml_fp16_to_fp32(h_pool_f16[size_t(b) * kIdxDim + size_t(i)]);
        }
    }

    Buffer dq(h_q);
    Buffer dpool_f32(h_pool_f32);
    Buffer dpool_f16(h_pool_f16.size() * 2ULL);
    dpool_f16.put(h_pool_f16.data(), h_pool_f16.size() * 2ULL);

    Buffer dsc_u16(size_t(kMaxRows) * kMaxStride * 2ULL);
    Buffer dsc_f32(size_t(kMaxRows) * kMaxStride * 4ULL);
    Buffer dids_u16(size_t(kMaxRows) * kSelCap * 4ULL);
    Buffer dcnt_u16(size_t(kMaxRows) * 4ULL);
    Buffer dids_ref(size_t(kMaxRows) * kSelCap * 4ULL);
    Buffer dcnt_ref(size_t(kMaxRows) * 4ULL);

    // A) Exhaustive CPU u16 score parity across rows, pool_f16, uniform_committed, causal diagonal/early-out,
    //    and both aligned padded stride ((max_blocks+7)&~7) and unaligned scalar stride (max_blocks).
    {
        struct CpuCase {
            int rows;
            int max_blocks;
            int score_stride;
            int64_t pos;
            bool pool_f16;
            bool uniform_committed;
        };
        const CpuCase cases[] = {
            // Partial causal diagonal + early-out tiles (pos starts mid-way through blocks, nv_max < max_blocks)
            {17,  128,  128,  160, true,  false},
            {17,  128,  128,  160, false, false},
            {32,  128,  128,  200, true,  true},
            {63, 1024, 1024, 3800, true,  false},
            {63, 1024, 1024, 3800, false, false},
            {63, 1024, 1024, 3200, true,  true},
            // Unaligned tail max_blocks: padded aligned8 stride vs exact unaligned scalar stride
            {33,  129,  136,  480, true,  false},
            {33,  129,  129,  480, true,  false},
            {33,  129,  129,  480, false, true},
            {63, 1027, 1032, 3900, true,  false},
            {63, 1027, 1027, 3900, false, false},
        };
        int score_bad = 0;
        for (const CpuCase& c : cases) {
            // Poison output buffer with 0xBEEF to confirm masked & padded slots are explicitly zeroed!
            std::vector<uint16_t> poison(size_t(c.rows) * size_t(c.score_stride), 0xBEEFu);
            dsc_u16.put(poison.data(), poison.size() * 2ULL);

            const void* pool_ptr = c.pool_f16 ? dpool_f16.ptr : dpool_f32.ptr;
            const bool ok = p::q4_qsa_score_m3_u16(
                dq.as(), pool_ptr, c.pool_f16, dsc_u16.as<uint16_t>(),
                c.score_stride, c.max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                c.pos, c.rows, s, nullptr, c.uniform_committed);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("[FAIL] score_m3_u16 launch failed rows=%d mb=%d st=%d f16=%d uc=%d\n",
                            c.rows, c.max_blocks, c.score_stride, int(c.pool_f16), int(c.uniform_committed));
                ++score_bad;
                continue;
            }
            const auto got = dsc_u16.read<uint16_t>(size_t(c.rows) * size_t(c.score_stride));
            int mismatches = 0;
            int max_ulp = 0;
            for (int r = 0; r < c.rows; ++r) {
                for (int b = 0; b < c.score_stride; ++b) {
                    const uint16_t gval = got[size_t(r) * size_t(c.score_stride) + size_t(b)];
                    const uint16_t rval = expected_score_u16_cpu(
                        h_q.data(), h_pool_f16_q.data(), kIdxHeads, kIdxBlock, c.max_blocks,
                        c.pos, c.uniform_committed, r, b);
                    const int64_t nv = c.uniform_committed ? (c.pos / int64_t(kIdxBlock))
                                                           : ((c.pos + int64_t(r) + 1LL) / int64_t(kIdxBlock));
                    const bool masked = (b >= c.max_blocks) || (int64_t(b) >= nv);
                    if (masked) {
                        if (gval != 0u) {
                            if (mismatches < 5) {
                                std::printf("[FAIL] masked/pad non-zero r=%d b=%d got=%u (mb=%d st=%d uc=%d)\n",
                                            r, b, unsigned(gval), c.max_blocks, c.score_stride, int(c.uniform_committed));
                            }
                            ++mismatches;
                        }
                    } else {
                        const int ulp = std::abs(int(gval) - int(rval));
                        if (ulp > max_ulp) max_ulp = ulp;
                        if (ulp > 1) {
                            if (mismatches < 5) {
                                std::printf("[FAIL] u16 mismatch r=%d b=%d got=%u ref=%u ulp=%d (mb=%d st=%d f16=%d uc=%d)\n",
                                            r, b, unsigned(gval), unsigned(rval), ulp,
                                            c.max_blocks, c.score_stride, int(c.pool_f16), int(c.uniform_committed));
                            }
                            ++mismatches;
                        }
                    }
                }
            }
            if (mismatches != 0) ++score_bad;
            std::printf("[%s] CPU u16 parity rows=%d mb=%d stride=%d f16=%d uc=%d: max_ulp=%d mismatches=%d\n",
                        mismatches == 0 ? "PASS" : "FAIL",
                        c.rows, c.max_blocks, c.score_stride, int(c.pool_f16), int(c.uniform_committed),
                        max_ulp, mismatches);
        }
        bad += score_bad;
    }

    // B) End-to-end q4_qsa_score_m3_u16 + q4_qsa_topk_v3_u16 vs q4_qsa_score_batch_mma[_f16] + q4_qsa_topk
    //    across rows in {17, 32, 63, 128} and max_blocks in {128, 1024, 4096, 16387, 50000}.
    {
        // Force pure Metal 3 for the reference call so Apple10 hosts also compare against q4_qsa_score_batch_mma[_f16].
        ScopedForceM3 ref_m3(1);
        struct E2eCase {
            int rows;
            int max_blocks;
            int score_stride;
            bool pool_f16;
            bool uniform_committed;
        };
        const E2eCase cases[] = {
            { 17,   128,   128, true,  false},
            { 32,  1024,  1024, true,  false},
            { 32,  1024,  1024, false, false},
            { 63,  4096,  4096, true,  false},
            { 63,  4096,  4096, false, false},
            { 63, 16387, 16392, true,  false},  // aligned padded tail
            { 63, 16387, 16387, true,  false},  // unaligned scalar tail
            {128, 16387, 16392, false, false},
            {128, 50000, 50000, true,  false},  // 200K context!
            { 32, 50000, 50000, false, false},
            { 32, 16387, 16392, true,  true},   // uniform_committed causal early-out at large mb
        };
        int e2e_bad = 0;
        for (const E2eCase& c : cases) {
            const int64_t pos = c.uniform_committed
                ? (int64_t(c.max_blocks - 64) * kIdxBlock)
                : (int64_t(c.max_blocks) * kIdxBlock - int64_t(c.rows) - 1LL);

            // Reference: FP32 q4_qsa_score_batch_mma[_f16] -> q4_qsa_topk
            if (c.pool_f16) {
                p::q4_qsa_score_f16(dq.as(), dpool_f16.as<uint16_t>(), dsc_f32.as(),
                                    c.max_blocks, c.max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                                    pos, c.rows, s, nullptr, nullptr, c.uniform_committed);
            } else {
                p::q4_qsa_score(dq.as(), dpool_f32.as(), dsc_f32.as(),
                                c.max_blocks, c.max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                                pos, c.rows, s, nullptr, nullptr, c.uniform_committed);
            }
            if (!c.uniform_committed) {
                p::q4_qsa_topk(dsc_f32.as(), c.max_blocks, dids_ref.as<int32_t>(), kSelCap, dcnt_ref.as<int32_t>(),
                               kTopBlocks, kIdxBlock, pos, c.rows, s, nullptr);
            }

            // Candidate: pure-MSL-3.1 32x32 u16 score -> u16 top-K
            const void* pool_ptr = c.pool_f16 ? dpool_f16.ptr : dpool_f32.ptr;
            bool ok = p::q4_qsa_score_m3_u16(
                dq.as(), pool_ptr, c.pool_f16, dsc_u16.as<uint16_t>(),
                c.score_stride, c.max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                pos, c.rows, s, nullptr, c.uniform_committed);
            if (ok && !c.uniform_committed) {
                ok = p::q4_qsa_topk_v3_u16(
                    dsc_u16.as<uint16_t>(), c.score_stride, dids_u16.as<int32_t>(), kSelCap, dcnt_u16.as<int32_t>(),
                    kTopBlocks, kIdxBlock, pos, c.rows, s, nullptr, false);
            }
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("[FAIL] e2e launch failed rows=%d mb=%d stride=%d f16=%d uc=%d\n",
                            c.rows, c.max_blocks, c.score_stride, int(c.pool_f16), int(c.uniform_committed));
                ++e2e_bad;
                continue;
            }

            // Spot-check sampled u16 scores against FP32 batch_mma reference (0..1 ULP) across all rows,
            // including tail columns & causal early-out tiles.
            const auto sc_f32 = dsc_f32.read<float>(size_t(c.rows) * size_t(c.max_blocks));
            const auto sc_u16 = dsc_u16.read<uint16_t>(size_t(c.rows) * size_t(c.score_stride));
            int sample_bad = 0;
            const int b_step = std::max(1, c.max_blocks / 257);
            for (int r = 0; r < c.rows; ++r) {
                const int64_t nv = c.uniform_committed ? (pos / int64_t(kIdxBlock))
                                                       : ((pos + int64_t(r) + 1LL) / int64_t(kIdxBlock));
                for (int b = 0; b < c.score_stride; b += (b < c.max_blocks - 32 ? b_step : 1)) {
                    const uint16_t gv = sc_u16[size_t(r) * size_t(c.score_stride) + size_t(b)];
                    const bool masked = (b >= c.max_blocks) || (int64_t(b) >= nv);
                    if (masked) {
                        if (gv != 0u) ++sample_bad;
                    } else {
                        const float rf = sc_f32[size_t(r) * size_t(c.max_blocks) + size_t(b)];
                        const uint16_t rv = encode_qsa_score_u16_cpu(rf, false);
                        if (std::abs(int(gv) - int(rv)) > 1) ++sample_bad;
                    }
                }
            }
            if (c.uniform_committed) {
                if (sample_bad != 0) ++e2e_bad;
                std::printf("[%s] uniform_committed score parity rows=%d mb=%d stride=%d f16=%d: sample_bad=%d\n",
                            sample_bad == 0 ? "PASS" : "FAIL",
                            c.rows, c.max_blocks, c.score_stride, int(c.pool_f16), sample_bad);
                continue;
            }

            const auto c_ref = dcnt_ref.read<int32_t>(size_t(c.rows));
            const auto i_ref = dids_ref.read<int32_t>(size_t(c.rows) * kSelCap);
            const auto c_got = dcnt_u16.read<int32_t>(size_t(c.rows));
            const auto i_got = dids_u16.read<int32_t>(size_t(c.rows) * kSelCap);

            int cnt_bad = 0;
            int order_bad = 0;
            int tail_bad = 0;
            size_t total_blks = 0;
            size_t overlap_blks = 0;
            for (int r = 0; r < c.rows; ++r) {
                if (c_ref[size_t(r)] != c_got[size_t(r)]) {
                    ++cnt_bad;
                    continue;
                }
                const int cnt = c_got[size_t(r)];
                const size_t base = size_t(r) * kSelCap;
                for (int j = 1; j < cnt; ++j) {
                    if (i_got[base + size_t(j)] <= i_got[base + size_t(j - 1)]) {
                        ++order_bad;
                        break;
                    }
                }
                const int64_t n_kv = pos + int64_t(r) + 1LL;
                const int64_t nv = n_kv / kIdxBlock;
                const int n_full_blks = int(std::min<int64_t>(nv, kTopBlocks));
                const int n_full = n_full_blks * kIdxBlock;
                // Verify tail tokens beyond full blocks match exact reference
                for (int j = n_full; j < cnt; ++j) {
                    if (i_ref[base + size_t(j)] != i_got[base + size_t(j)]) {
                        ++tail_bad;
                        break;
                    }
                }
                int ia = 0, ib = 0;
                while (ia < n_full && ib < n_full) {
                    const int va = i_ref[base + size_t(ia)];
                    const int vb = i_got[base + size_t(ib)];
                    if (va == vb) { ++overlap_blks; ia += kIdxBlock; ib += kIdxBlock; }
                    else if (va < vb) ia += kIdxBlock;
                    else ib += kIdxBlock;
                }
                total_blks += size_t(n_full_blks);
            }
            const double recall = total_blks > 0 ? (100.0 * double(overlap_blks) / double(total_blks)) : 100.0;
            const bool pass = (sample_bad == 0) && (cnt_bad == 0) && (order_bad == 0) &&
                              (tail_bad == 0) && (recall >= 99.5);
            if (!pass) ++e2e_bad;
            std::printf("[%s] e2e m3_u16->topk_u16 rows=%3d mb=%5d stride=%5d f16=%d: "
                        "sample_bad=%d cnt_bad=%d order_bad=%d tail_bad=%d recall=%.3f%%\n",
                        pass ? "PASS" : "FAIL",
                        c.rows, c.max_blocks, c.score_stride, int(c.pool_f16),
                        sample_bad, cnt_bad, order_bad, tail_bad, recall);
        }
        bad += e2e_bad;
    }

    // C) Zero-VRAM check: repeated steady-state dispatches must allocate 0 B extra GPU memory & 0 B scratch.
    {
        constexpr int kZRows = 64;
        constexpr int kZMb = 16384;
        const int64_t pos = int64_t(kZMb) * kIdxBlock - kZRows - 1LL;
        // 1 warmup call (already compiled above, settles command buffers)
        bool ok = p::q4_qsa_score_m3_u16(dq.as(), dpool_f16.ptr, true, dsc_u16.as<uint16_t>(),
                                         kZMb, kZMb, kIdxHeads, kIdxDim, kIdxBlock, pos, kZRows, s) &&
                  p::q4_qsa_topk_v3_u16(dsc_u16.as<uint16_t>(), kZMb, dids_u16.as<int32_t>(), kSelCap,
                                        dcnt_u16.as<int32_t>(), kTopBlocks, kIdxBlock, pos, kZRows, s);
        ck(g::stream_synchronize(s));
        const size_t dev_before = g::metal::device() ? size_t(g::metal::device()->currentAllocatedSize()) : 0u;
        const size_t mpp_before = md::q4_qsa_mpp_store_bytes();
        const size_t kst_before = md::q4_qsa_mpp_k_store_bytes();
        const size_t tpk_before = md::q4_qsa_topk_part_scratch_bytes();
        for (int it = 0; it < 4 && ok; ++it) {
            ok = p::q4_qsa_score_m3_u16(dq.as(), dpool_f16.ptr, true, dsc_u16.as<uint16_t>(),
                                        kZMb, kZMb, kIdxHeads, kIdxDim, kIdxBlock, pos, kZRows, s) &&
                 p::q4_qsa_topk_v3_u16(dsc_u16.as<uint16_t>(), kZMb, dids_u16.as<int32_t>(), kSelCap,
                                       dcnt_u16.as<int32_t>(), kTopBlocks, kIdxBlock, pos, kZRows, s);
        }
        ck(g::stream_synchronize(s));
        const size_t dev_after = g::metal::device() ? size_t(g::metal::device()->currentAllocatedSize()) : 0u;
        const size_t mpp_after = md::q4_qsa_mpp_store_bytes();
        const size_t kst_after = md::q4_qsa_mpp_k_store_bytes();
        const size_t tpk_after = md::q4_qsa_topk_part_scratch_bytes();
        const bool zero_vram = ok && (dev_after == dev_before) && (mpp_after == mpp_before) &&
                               (kst_after == kst_before) && (tpk_after == tpk_before);
        if (!zero_vram) ++bad;
        std::printf("[%s] zero-VRAM check: dev_delta=%td B, mpp_store=%zu->%zu, k_store=%zu->%zu, topk_scratch=%zu->%zu\n",
                    zero_vram ? "PASS" : "FAIL",
                    ptrdiff_t(dev_after) - ptrdiff_t(dev_before),
                    mpp_before, mpp_after, kst_before, kst_after, tpk_before, tpk_after);
    }

    g::metal::set_optimize(prev_opt);
    return bad;
}

void run_bench(g::Stream s) {
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    ScopedForceM3 m3_ref(1);

    constexpr int kRows = 1024;
    constexpr int kMaxBlocksList[2] = {16384, 50000};
    constexpr int kWarmup = 3;
    constexpr int kIters = 10;

    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> h_q(size_t(kRows) * kIdxHeads * kIdxDim);
    for (float& v : h_q) v = dist(rng);
    std::vector<uint16_t> h_k(size_t(kMaxBlocksList[1]) * kIdxDim);
    for (uint16_t& v : h_k) v = ggml_fp32_to_fp16(dist(rng));

    Buffer dq(h_q);
    Buffer dk(h_k.size() * 2ULL);
    dk.put(h_k.data(), h_k.size() * 2ULL);
    // Reuse one shared score buffer (200 MiB) for both FP32 baseline and U16 candidate.
    Buffer dsc(size_t(kRows) * size_t(kMaxBlocksList[1]) * 4ULL);
    Buffer dids(size_t(kRows) * kSelCap * 4ULL);
    Buffer dcnt(size_t(kRows) * 4ULL);

    auto measure_ms = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarmup; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kIters);
    };

    std::printf("=== QSA Score + TopK M3 U16 Microbench (rows=%d, heads=%d, dim=%d, top_blocks=%d, pool=f16) ===\n",
                kRows, kIdxHeads, kIdxDim, kTopBlocks);
    for (int mb : kMaxBlocksList) {
        const int stride_u16 = (mb + 7) & ~7;
        const int64_t pos = int64_t(mb) * kIdxBlock - kRows - 1LL;

        const double base_sc_ms = measure_ms([&]() {
            p::q4_qsa_score_f16(dq.as(), dk.as<uint16_t>(), dsc.as(), mb, mb,
                                kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, s, nullptr);
        });
        const double base_tk_ms = measure_ms([&]() {
            p::q4_qsa_topk(dsc.as(), mb, dids.as<int32_t>(), kSelCap, dcnt.as<int32_t>(),
                           kTopBlocks, kIdxBlock, pos, kRows, s, nullptr);
        });
        const double base_tot_ms = measure_ms([&]() {
            p::q4_qsa_score_f16(dq.as(), dk.as<uint16_t>(), dsc.as(), mb, mb,
                                kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, s, nullptr);
            p::q4_qsa_topk(dsc.as(), mb, dids.as<int32_t>(), kSelCap, dcnt.as<int32_t>(),
                           kTopBlocks, kIdxBlock, pos, kRows, s, nullptr);
        });

        const double u16_sc_ms = measure_ms([&]() {
            (void) p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), stride_u16, mb,
                                          kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, s, nullptr, false);
        });
        const double u16_tk_ms = measure_ms([&]() {
            (void) p::q4_qsa_topk_v3_u16(dsc.as<uint16_t>(), stride_u16, dids.as<int32_t>(), kSelCap,
                                         dcnt.as<int32_t>(), kTopBlocks, kIdxBlock, pos, kRows, s, nullptr, false);
        });
        const double u16_tot_ms = measure_ms([&]() {
            (void) p::q4_qsa_score_m3_u16(dq.as(), dk.ptr, true, dsc.as<uint16_t>(), stride_u16, mb,
                                          kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, s, nullptr, false);
            (void) p::q4_qsa_topk_v3_u16(dsc.as<uint16_t>(), stride_u16, dids.as<int32_t>(), kSelCap,
                                         dcnt.as<int32_t>(), kTopBlocks, kIdxBlock, pos, kRows, s, nullptr, false);
        });

        std::printf("max_blocks=%5d (~%3dK ctx):\n"
                    "  baseline (batch_mma_f16 + topk_large_2pass): score=%7.3f ms  topk=%7.3f ms  total=%7.3f ms\n"
                    "  m3_u16   (m3_32x32_f16_u16 + topk_u16_2pass): score=%7.3f ms  topk=%7.3f ms  total=%7.3f ms\n"
                    "  speedup: score=%.2fx  topk=%.2fx  total=%.2fx\n",
                    mb, (mb * kIdxBlock) / 1024,
                    base_sc_ms, base_tk_ms, base_tot_ms,
                    u16_sc_ms, u16_tk_ms, u16_tot_ms,
                    base_sc_ms / u16_sc_ms, base_tk_ms / u16_tk_ms, base_tot_ms / u16_tot_ms);
    }

    g::metal::set_optimize(prev_opt);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_msl31_compile_gate();
    bad += test_policy_and_guards(s);
    bad += test_score_and_topk_parity(s);

    if (do_bench && bad == 0) {
        run_bench(s);
    }

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("qsa_score_m3_u16_parity: FAILED (%d failures)\n", bad);
        return 1;
    }
    std::printf("qsa_score_m3_u16_parity: PASS\n");
    return 0;
}
