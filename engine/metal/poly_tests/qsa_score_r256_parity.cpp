// metal/poly_tests/qsa_score_r256_parity.cpp - Unit parity, policy/guard checks,
// ICB capture fail-closed verification, and ring-wraparound stress test for opt-in
// Apple10 R <= 256 single-dispatch QSA non-attend batch pipeline (STRATA_METAL_QSA_SCORE_R256).
//
// Runs on ALL Macs (Apple9 M4 and Apple10):
//  - Verifies Default-OFF gate, 0 B lazy ring allocation when disabled / non-Apple10,
//    invalid guard rejections, and Metal Graph/ICB capture fail-closed behavior.
//  - Verifies SIMT score (f16/f32, uniform & mixed prefix, skip_pfx), exact radix top-K
//    (small_4, small_8, small_16, large_2pass), KV store (NVFP4-G16, Q8_0, FP16 w/ CoW),
//    and indexer pool store (f16/f32, multi-row same-seq block-boundary crossing) at
//    n in {33, 64, 128, 256} against existing chunk-32 / chunk-64 Metal functions.
//  - On Apple10, additionally verifies MPP shared-prefix (16x64 & 32x64) + suffix (16x64)
//    score parity (dev_k=true and dev_k=false) and gated public entry points.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_score_r256.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"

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

namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kIdxBlock = 4;
constexpr int kIdxRawRing = 128;
constexpr int kNRot = 64;
constexpr int kSections = 1;
constexpr float kThetaScale = 0.86596432f;
constexpr float kEps = 1e-6f;
constexpr int kHeadDim = 256;
constexpr int kNKv = 2;
constexpr int kKvElems = kNKv * kHeadDim;

std::vector<float> rand_f32(size_t n, std::mt19937& rng, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

std::vector<float> quant_to_f16_exact(const std::vector<float>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(src[i]));
    }
    return out;
}

std::vector<uint16_t> f32_to_f16(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_fp16(src[i]);
    return out;
}

std::unique_ptr<Buffer> make_pool_buf(const std::vector<float>& src, bool f16) {
    if (f16) {
        const auto h = f32_to_f16(src);
        auto b = std::make_unique<Buffer>(std::max<size_t>(64u, h.size() * 2u));
        b->put(h.data(), h.size() * 2u);
        return b;
    }
    auto b = std::make_unique<Buffer>(std::max<size_t>(64u, src.size() * 4u));
    b->put(src.data(), src.size() * 4u);
    return b;
}

struct SeqSpan {
    int first = 0;
    int len = 0;
};

// Partition `n` rows into heterogeneous contiguous sequence runs of length m in [1..4].
std::vector<SeqSpan> make_hetero_seqs(int n, std::mt19937& rng, bool include_m8 = false) {
    std::vector<SeqSpan> segs;
    int off = 0;
    int idx = 0;
    while (off < n) {
        int m = (include_m8 && idx == 0 && n - off >= 8) ? 8 : (1 + int(rng() % 4u));
        m = std::min(m, n - off);
        segs.push_back({off, m});
        off += m;
        ++idx;
    }
    return segs;
}

int check_score_buf(const std::vector<float>& got, const std::vector<float>& ref,
                    int rows, int score_stride, int max_blocks, float tol, const char* label) {
    int bad = 0;
    float worst = 0.0f;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < max_blocks; ++b) {
            const size_t i = size_t(r) * size_t(score_stride) + size_t(b);
            const float gval = got[i];
            const float rval = ref[i];
            const bool g_ninf = std::isinf(gval) && gval < 0.0f;
            const bool r_ninf = std::isinf(rval) && rval < 0.0f;
            if (g_ninf || r_ninf) {
                if (g_ninf != r_ninf) {
                    if (bad < 5) {
                        std::printf("FAIL %s inf mismatch r=%d b=%d got=%g ref=%g\n", label, r, b, gval, rval);
                    }
                    ++bad;
                }
                continue;
            }
            if (!std::isfinite(gval) || !std::isfinite(rval)) {
                if (bad < 5) {
                    std::printf("FAIL %s nonfin r=%d b=%d got=%g ref=%g\n", label, r, b, gval, rval);
                }
                ++bad;
                continue;
            }
            const float d = std::fabs(gval - rval);
            if (d > worst) worst = d;
            if (d > tol) {
                if (bad < 5) {
                    std::printf("FAIL %s diff r=%d b=%d got=%g ref=%g diff=%g (tol=%g)\n",
                                label, r, b, gval, rval, d, tol);
                }
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS %s: rows=%d max_blocks=%d worst_abs=%g\n", label, rows, max_blocks, worst);
    } else {
        std::printf("FAIL %s: %d mismatches (worst_abs=%g)\n", label, bad, worst);
    }
    return bad;
}

int test_default_off_and_policy_gates(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const bool prev_opt = g::metal::optimize();
    struct PolicyGuard {
        bool prev_opt;
        ~PolicyGuard() {
            p::metal_qsa_score_r256_set_override(-1);
            p::metal_qsa_score_r256_grouped_set_override(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool a10) {
        md::MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = a10;
        return t;
    };
    const md::MetalHwTopo a10_ultra_256g = make_topo(64, 256, 17, true);
    const md::MetalHwTopo a10_pro_64g    = make_topo(20,  64, 17, true);
    const md::MetalHwTopo a9_m4_16g      = make_topo(10,  16, 16, false);

    const bool is_a10 = md::hw_topo().is_apple10;
    const bool env_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256") < 0);
    const bool expect_ultra_default =
        g::metal::optimize() && is_a10 && !md::metal_force_m3_enabled() &&
        md::metal_tier_defaults_now().qsa_score_r256;

    // 1. Tier-default check BEFORE touching any raw launcher (0 B ring allocation).
    p::metal_qsa_score_r256_set_override(-1);
    if (env_unset) {
        expect(md::qsa_score_r256_flag_on() == md::metal_tier_defaults_now().qsa_score_r256,
               "flag default must match metal_tier_defaults_now().qsa_score_r256 when env is unset");
        expect(p::metal_qsa_score_r256_enabled() == expect_ultra_default,
               "enabled() default must match tier default when env is unset");
        p::q4_qsa_score_r256_warm_pipelines();
        expect(md::qsa_score_r256_ring_bytes() == 0u, "warm_pipelines must allocate 0 ring bytes");

        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::qsa_score_r256_flag_on(), "apple10-ultra-96g+ + autotune=1 must set qsa_score_r256_flag_on()");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::qsa_score_r256_flag_on(), "apple10-ultra-96g+ + autotune=0 must clear qsa_score_r256_flag_on()");
        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&a10_pro_64g);
        expect(!md::qsa_score_r256_flag_on(), "apple10-64g+ must keep qsa_score_r256_flag_on() false");
        md::set_hw_topo_override_for_test(&a9_m4_16g);
        expect(!md::qsa_score_r256_flag_on(), "apple9-m4-16g must keep qsa_score_r256_flag_on() false");
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }

    // 2. Non-Apple10 fail-closed check (real non-Apple10 AND simulated Apple9 override).
    if (!is_a10) {
        p::metal_qsa_score_r256_set_override(1);
        expect(!p::metal_qsa_score_r256_enabled(), "non-Apple10 must stay OFF even with override=1");
        expect(md::qsa_score_r256_ring_bytes() == 0u, "non-Apple10 must keep 0 ring bytes");
        p::metal_qsa_score_r256_set_override(-1);
    } else {
        g::metal::set_optimize(true);
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_qsa_score_r256_set_override(1);
        expect(!p::metal_qsa_score_r256_enabled(), "simulated non-Apple10 must stay OFF with override=1");
        md::set_hw_topo_override_for_test(nullptr);

        g::metal::set_optimize(false);
        p::metal_qsa_score_r256_set_override(1);
        expect(!p::metal_qsa_score_r256_enabled(), "Apple10 optimize=false must disable even with override=1");

        g::metal::set_optimize(true);
        p::metal_qsa_score_r256_set_override(0);
        expect(!p::metal_qsa_score_r256_enabled(), "Apple10 override=0 must disable");
        p::metal_qsa_score_r256_set_override(1);
        expect(p::metal_qsa_score_r256_enabled() == !md::metal_force_m3_enabled(),
               "Apple10 override=1 + optimize=true must match !metal_force_m3_enabled()");

        // STRATA_METAL_FORCE_M3=1 must fail closed even on Apple10 override=1 and Ultra default.
        md::set_metal_force_m3_override_for_test(1);
        expect(!md::qsa_score_r256_mpp_ready(), "Apple10 force_m3=1 must suppress qsa_score_r256_mpp_ready()");
        expect(!p::metal_qsa_score_r256_enabled(), "Apple10 force_m3=1 must fail closed even with override=1");
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        p::metal_qsa_score_r256_set_override(-1);
        expect(!p::metal_qsa_score_r256_enabled(), "Apple10 Ultra + force_m3=1 must fail closed on default path");
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);

        p::metal_qsa_score_r256_set_override(-1);
        if (env_unset) {
            expect(p::metal_qsa_score_r256_enabled() ==
                       (!md::metal_force_m3_enabled() && md::metal_tier_defaults_now().qsa_score_r256),
                   "Apple10 optimize=true reset override=-1 must match tier default");
            md::set_metal_autotune_override_for_test(0);
            expect(!p::metal_qsa_score_r256_enabled(), "Apple10 autotune=0 must roll back to OFF");
            md::set_metal_autotune_override_for_test(1);
            md::set_hw_topo_override_for_test(&a10_ultra_256g);
            expect(p::metal_qsa_score_r256_enabled() == !md::metal_force_m3_enabled(),
                   "Apple10 simulated ultra + autotune=1 must enable unless force_m3");
            md::set_hw_topo_override_for_test(&a10_pro_64g);
            expect(!p::metal_qsa_score_r256_enabled(), "Apple10 simulated pro + autotune=1 must stay OFF");
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
        }
        g::metal::set_optimize(prev_opt);
        if (env_unset) {
            expect(p::metal_qsa_score_r256_enabled() == expect_ultra_default,
                   "Apple10 reset override=-1 must restore expect_ultra_default");
        }
    }

    // 3. Invalid argument & guard rejections (must return false cleanly without allocating/throwing).
    Buffer dummy(4096u);
    {
        p::QsaKvStoreR256Desc d{};
        d.n_rows = 0;
        expect(!md::qsa_kv_store_seqs_r256_raw(dummy.as(), dummy.as(), d, dummy.as<long long>(), kKvElems, s, kHeadDim),
               "kv_store rows=0 must return false");
        d.n_rows = 257;
        expect(!md::qsa_kv_store_seqs_r256_raw(dummy.as(), dummy.as(), d, dummy.as<long long>(), kKvElems, s, kHeadDim),
               "kv_store rows=257 must return false");
        d.n_rows = 1;
        d.is_q8 = 1;
        d.is_nvfp4 = 1;
        d.k_data[0] = dummy.ptr;
        d.v_data[0] = dummy.ptr;
        expect(!md::qsa_kv_store_seqs_r256_raw(dummy.as(), dummy.as(), d, dummy.as<long long>(), kKvElems, s, kHeadDim),
               "kv_store is_q8 && is_nvfp4 must return false");
        d.is_q8 = 0;
        d.pfx_len[0] = -1;
        expect(!md::qsa_kv_store_seqs_r256_raw(dummy.as(), dummy.as(), d, dummy.as<long long>(), kKvElems, s, kHeadDim),
               "kv_store negative pfx_len must return false");
    }
    {
        const void* pools[2] = {dummy.ptr, dummy.ptr};
        const int32_t bad_pb[2] = {0, -1};
        expect(!md::qsa_score_seqs_r256_raw(dummy.as(), pools, nullptr, bad_pb, nullptr, dummy.as(),
                                            16, 16, kIdxHeads, kIdxDim, kIdxBlock, dummy.as<long long>(),
                                            2, true, s, false, false, false),
               "score negative pfx_blocks must return false");
        expect(!md::qsa_score_seqs_r256_raw(dummy.as(), pools, nullptr, nullptr, nullptr, dummy.as(),
                                            8, 16, kIdxHeads, kIdxDim, kIdxBlock, dummy.as<long long>(),
                                            2, true, s, false, false, false),
               "score score_stride < max_blocks must return false");
        expect(!md::qsa_topk_seqs_r256_raw(dummy.as(), 16, dummy.as<int32_t>(), 64, dummy.as<int32_t>(),
                                           8, kIdxBlock, dummy.as<long long>(), 0, s),
               "topk rows=0 must return false");
    }
    {
        // idx_store: reject run_len > kIdxRawRing - idx_block (125 > 124) and non-contiguous duplicate raw_ring.
        std::vector<float*> rings(125, dummy.as<float>());
        std::vector<void*> pools(125, dummy.ptr);
        expect(!md::qsa_idx_store_pool_seqs_r256_raw(dummy.as(), dummy.as(), rings.data(), pools.data(),
                                                     nullptr, true, dummy.as<long long>(), kIdxDim, kIdxBlock,
                                                     kNRot, kThetaScale, kSections, 125, kEps, s),
               "idx_store run_len > kIdxRawRing - idx_block must return false");
        Buffer dummy2(4096u);
        float* non_contig_rings[3] = {dummy.as<float>(), dummy2.as<float>(), dummy.as<float>()};
        void* non_contig_pools[3] = {dummy.ptr, dummy2.ptr, dummy.ptr};
        expect(!md::qsa_idx_store_pool_seqs_r256_raw(dummy.as(), dummy.as(), non_contig_rings, non_contig_pools,
                                                     nullptr, true, dummy.as<long long>(), kIdxDim, kIdxBlock,
                                                     kNRot, kThetaScale, kSections, 3, kEps, s),
               "idx_store non-contiguous duplicate raw_ring must return false");
    }

    // 4. Metal Graph / ICB capture fail-closed check (all ring-backed launchers must return false during capture).
    {
        g::Graph graph = nullptr;
        ck(g::begin_capture(s));
        p::QsaKvStoreR256Desc d{};
        d.n_rows = 1;
        d.is_nvfp4 = 1;
        d.k_data[0] = dummy.ptr;
        d.v_data[0] = dummy.ptr;
        expect(!md::qsa_kv_store_seqs_r256_raw(dummy.as(), dummy.as(), d, dummy.as<long long>(), kKvElems, s, kHeadDim),
               "kv_store must fail-closed during graph capture");
        const void* pools[1] = {dummy.ptr};
        expect(!md::qsa_score_seqs_r256_raw(dummy.as(), pools, nullptr, nullptr, nullptr, dummy.as(),
                                            16, 16, kIdxHeads, kIdxDim, kIdxBlock, dummy.as<long long>(),
                                            1, true, s, false, false, false),
               "score must fail-closed during graph capture");
        expect(!md::qsa_score_seqs_r256_grouped_raw(dummy.as(), pools, nullptr, nullptr, nullptr, dummy.as(),
                                                    16, 16, kIdxHeads, kIdxDim, kIdxBlock, dummy.as<long long>(),
                                                    1, true, s, false, false, false),
               "score_grouped must fail-closed during graph capture");
        float* rings[1] = {dummy.as<float>()};
        void* ipools[1] = {dummy.ptr};
        expect(!md::qsa_idx_store_pool_seqs_r256_raw(dummy.as(), dummy.as(), rings, ipools,
                                                     nullptr, true, dummy.as<long long>(), kIdxDim, kIdxBlock,
                                                     kNRot, kThetaScale, kSections, 1, kEps, s),
               "idx_store must fail-closed during graph capture");
        ck(g::end_capture(s, &graph));
        if (graph) ck(g::graph_destroy(graph));
    }

    if (bad == 0) std::printf("PASS policy_and_guards (is_apple10=%d)\n", int(is_a10));
    return bad;
}

int test_pipeline_compile(bool is_a10) {
    int bad = 0;
    if (!md::qsa_score_r256_base_ready()) {
        std::printf("FAIL compile: qsa_score_r256_base_ready() returned false\n");
        ++bad;
    } else {
        std::printf("PASS compile: all 9 base qsa_score_r256 pipelines ready\n");
    }
    if (is_a10) {
        if (!md::qsa_score_r256_mpp_ready()) {
            std::printf("FAIL compile: qsa_score_r256_mpp_ready() returned false on Apple10\n");
            ++bad;
        } else {
            std::printf("PASS compile: all 9 MPP qsa_score_r256 pipelines ready\n");
        }
    }
    return bad;
}

int test_score_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    std::mt19937 rng(20261225u);
    const int ns[] = {33, 64, 128, 256};

    for (int f16_i = 0; f16_i < 2; ++f16_i) {
        const bool f16 = (f16_i != 0);
        for (int n : ns) {
            for (int mode = 0; mode < 3; ++mode) {
                // mode 0: uniform shared prefix (pfx_blocks=260 -> exercises TM=32 when n>=32, + 40 suffix blocks = 300)
                // mode 1: mixed prefixes (pfx A=80, pfx B=96, no-pfx, + singleton)
                // mode 2: no prefix (pfx_blocks=0, heterogeneous m=1..4 independent sequences)
                const int pfx_a = (mode == 0) ? ((n >= 64) ? 260 : 80) : ((mode == 1) ? 80 : 0);
                const int pfx_b = (mode == 1) ? 96 : 0;
                const int max_blocks = (mode == 0) ? (pfx_a + 44) : ((mode == 1) ? 140 : 120);
                const int score_stride = (max_blocks + 3) & ~3;

                const auto segs = make_hetero_seqs(n, rng, false);
                const int n_seqs = int(segs.size());

                // Use FP16-exact Q values when testing MPP vs SIMT reference so FP16 Q quantization
                // is identically zero and max_abs < 1e-4 verifies pure math parity.
                const auto h_q_raw = rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f);
                const auto h_q = quant_to_f16_exact(h_q_raw);
                Buffer d_q(h_q);

                std::unique_ptr<Buffer> d_pfx_a, d_pfx_b;
                if (pfx_a > 0) {
                    const auto h_pa = quant_to_f16_exact(rand_f32(size_t(pfx_a) * size_t(kIdxDim), rng, -1.0f, 1.0f));
                    d_pfx_a = make_pool_buf(h_pa, f16);
                }
                if (pfx_b > 0) {
                    const auto h_pb = quant_to_f16_exact(rand_f32(size_t(pfx_b) * size_t(kIdxDim), rng, -1.0f, 1.0f));
                    d_pfx_b = make_pool_buf(h_pb, f16);
                }

                std::vector<std::unique_ptr<Buffer>> seq_pools;
                seq_pools.reserve(static_cast<size_t>(n_seqs));
                std::vector<const void*> pools(static_cast<size_t>(n), nullptr);
                std::vector<const void*> pfx_pools(static_cast<size_t>(n), nullptr);
                std::vector<int32_t> pfx_blocks(static_cast<size_t>(n), 0);
                std::vector<int32_t> max_blocks_row(static_cast<size_t>(n), max_blocks);
                std::vector<long long> h_at(static_cast<size_t>(n) * 2u, 0);

                for (int si = 0; si < n_seqs; ++si) {
                    const int first = segs[si].first;
                    const int len = segs[si].len;
                    int pb = 0;
                    const void* pp = nullptr;
                    if (mode == 0) {
                        pb = pfx_a;
                        pp = d_pfx_a->ptr;
                    } else if (mode == 1) {
                        if (si == n_seqs - 1 && len == 1) {
                            pb = pfx_a;
                            pp = d_pfx_a->ptr;
                        } else if (si < n_seqs / 3) {
                            pb = pfx_a;
                            pp = d_pfx_a->ptr;
                        } else if (si < (2 * n_seqs) / 3) {
                            pb = pfx_b;
                            pp = d_pfx_b->ptr;
                        }
                    }
                    const int sfx_cap = std::max(1, max_blocks - pb);
                    const auto h_sp = quant_to_f16_exact(rand_f32(size_t(sfx_cap) * size_t(kIdxDim), rng, -1.0f, 1.0f));
                    seq_pools.push_back(make_pool_buf(h_sp, f16));

                    // Vary base position across boundary cases: below pfx, at pfx, mid-sfx, and max_blocks.
                    int base_blks = max_blocks - int(rng() % 16u);
                    if (pb > 0 && (si % 7) == 0) base_blks = std::max(1, pb - 2);
                    else if (pb > 0 && (si % 7) == 1) base_blks = pb;
                    const long long base_pos = (long long) base_blks * kIdxBlock + int(rng() % kIdxBlock);
                    const bool clamp_mb = ((si % 5) == 0);
                    for (int j = 0; j < len; ++j) {
                        const int r = first + j;
                        pools[r] = seq_pools.back()->ptr;
                        pfx_pools[r] = pp;
                        pfx_blocks[r] = pb;
                        const long long pos_r = std::min<long long>(base_pos + j, (long long) max_blocks * kIdxBlock - 1);
                        h_at[2 * r] = pos_r;
                        h_at[2 * r + 1] = pos_r;
                        max_blocks_row[r] = clamp_mb ? std::max(1, int((pos_r + 1) / kIdxBlock) - 1) : max_blocks;
                    }
                }
                Buffer d_at(h_at.size() * sizeof(long long));
                d_at.put(h_at.data(), h_at.size() * sizeof(long long));

                // Reference: chunk-32 q4_qsa_score_seqs_metal[_f16].
                const size_t sc_elems = size_t(n) * size_t(score_stride);
                Buffer d_ref(sc_elems * sizeof(float));
                ck(g::memset_device(d_ref.ptr, 0, sc_elems * sizeof(float)));
                const size_t iq = size_t(kIdxHeads) * size_t(kIdxDim);
                const bool any_pfx = (mode != 2);
                for (int off = 0; off < n; off += p::Q4MetalKvSeqs::kMax) {
                    const int m = std::min(p::Q4MetalKvSeqs::kMax, n - off);
                    if (f16) {
                        const uint16_t* ps[p::Q4MetalKvSeqs::kMax]{};
                        const uint16_t* pps[p::Q4MetalKvSeqs::kMax]{};
                        for (int r = 0; r < m; ++r) {
                            ps[r] = static_cast<const uint16_t*>(pools[off + r]);
                            pps[r] = static_cast<const uint16_t*>(pfx_pools[off + r]);
                        }
                        p::q4_qsa_score_seqs_metal_f16(
                            d_q.as() + size_t(off) * iq, ps,
                            d_ref.as() + size_t(off) * size_t(score_stride), score_stride, max_blocks,
                            kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>() + 2 * off, m, s,
                            any_pfx ? pps : nullptr, any_pfx ? (pfx_blocks.data() + off) : nullptr,
                            max_blocks_row.data() + off);
                    } else {
                        const float* ps[p::Q4MetalKvSeqs::kMax]{};
                        const float* pps[p::Q4MetalKvSeqs::kMax]{};
                        for (int r = 0; r < m; ++r) {
                            ps[r] = static_cast<const float*>(pools[off + r]);
                            pps[r] = static_cast<const float*>(pfx_pools[off + r]);
                        }
                        p::q4_qsa_score_seqs_metal(
                            d_q.as() + size_t(off) * iq, ps,
                            d_ref.as() + size_t(off) * size_t(score_stride), score_stride, max_blocks,
                            kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>() + 2 * off, m, s,
                            any_pfx ? pps : nullptr, any_pfx ? (pfx_blocks.data() + off) : nullptr,
                            max_blocks_row.data() + off);
                    }
                }
                ck(g::stream_synchronize(s));
                const auto h_ref = d_ref.read<float>(sc_elems);

                // Test A: SIMT R <= 256 single dispatch (runs on ALL Macs).
                {
                    Buffer d_got(sc_elems * sizeof(float));
                    ck(g::memset_device(d_got.ptr, 0, sc_elems * sizeof(float)));
                    const bool ok = md::qsa_score_seqs_r256_raw(
                        d_q.as(), pools.data(), any_pfx ? pfx_pools.data() : nullptr,
                        any_pfx ? pfx_blocks.data() : nullptr, max_blocks_row.data(),
                        d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                        d_at.as<long long>(), n, f16, s, /*allow_mpp=*/false, /*dev_k=*/false, false);
                    if (!ok) {
                        std::printf("FAIL score_simt launch f16=%d n=%d mode=%d\n", f16_i, n, mode);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        char lbl[96];
                        std::snprintf(lbl, sizeof lbl, "score_simt(f16=%d,n=%d,mode=%d)", f16_i, n, mode);
                        bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
                    }
                }

                // Test B: SIMT skip_pfx=true (pre-fill prefix from ref, compute suffix in 1 dispatch).
                if (mode == 0 && n == 64) {
                    Buffer d_got(sc_elems * sizeof(float));
                    // Clobber suffix columns with sentinel before running skip_pfx=true.
                    auto h_init = h_ref;
                    for (int r = 0; r < n; ++r) {
                        for (int b = pfx_a; b < max_blocks; ++b) {
                            h_init[size_t(r) * size_t(score_stride) + size_t(b)] = 12345.0f;
                        }
                    }
                    d_got.put(h_init.data(), sc_elems * sizeof(float));
                    const bool ok = md::qsa_score_seqs_r256_raw(
                        d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks.data(), max_blocks_row.data(),
                        d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                        d_at.as<long long>(), n, f16, s, /*allow_mpp=*/false, /*dev_k=*/false, /*skip_pfx_simt=*/true);
                    if (!ok) {
                        std::printf("FAIL score_simt_skip_pfx launch f16=%d n=%d\n", f16_i, n);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        char lbl[96];
                        std::snprintf(lbl, sizeof lbl, "score_simt_skip_pfx(f16=%d,n=%d)", f16_i, n);
                        bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
                    }
                }

                // Test C: Apple10 MPP shared-prefix + suffix R <= 256 (dev_k=false and dev_k=true for f16).
                if (is_a10) {
                    const int dk_max = f16 ? 2 : 1;
                    for (int dk = 0; dk < dk_max; ++dk) {
                        Buffer d_got(sc_elems * sizeof(float));
                        ck(g::memset_device(d_got.ptr, 0, sc_elems * sizeof(float)));
                        const bool ok = md::qsa_score_seqs_r256_raw(
                            d_q.as(), pools.data(), any_pfx ? pfx_pools.data() : nullptr,
                            any_pfx ? pfx_blocks.data() : nullptr, max_blocks_row.data(),
                            d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                            d_at.as<long long>(), n, f16, s, /*allow_mpp=*/true, /*dev_k=*/(dk != 0), false);
                        if (!ok) {
                            std::printf("FAIL score_mpp launch f16=%d n=%d mode=%d dk=%d\n", f16_i, n, mode, dk);
                            ++bad;
                        } else {
                            ck(g::stream_synchronize(s));
                            char lbl[96];
                            std::snprintf(lbl, sizeof lbl, "score_mpp(f16=%d,n=%d,mode=%d,dk=%d)", f16_i, n, mode, dk);
                            bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
                        }
                    }
                }
            }
        }
    }

    // Apple10 MPP-vs-MPP parity with non-FP16-rounded random FP32 Q against chunk-32 qsa_a10_score_shared_pfx_raw.
    if (is_a10) {
        const int n = 64;  // 16 seqs x 4 rows/seq -> 2 chunk-32 blocks of 8 segs each (<= kMaxSegs=16)
        const int pfx_blocks = 260;
        const int max_blocks = 300;
        const int score_stride = 300;
        const auto h_q = rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -2.0f, 2.0f);
        Buffer d_q(h_q);
        const auto h_pfx = rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.5f, 1.5f);
        auto d_pfx = make_pool_buf(h_pfx, true);

        std::vector<std::unique_ptr<Buffer>> seq_pools;
        std::vector<const void*> pools(static_cast<size_t>(n), nullptr);
        std::vector<const void*> pfx_pools(static_cast<size_t>(n), d_pfx->ptr);
        std::vector<int32_t> pfx_blks(static_cast<size_t>(n), pfx_blocks);
        std::vector<long long> h_at(static_cast<size_t>(n) * 2u, 0);
        for (int si = 0; si < 16; ++si) {
            const auto h_sp = rand_f32(size_t(max_blocks - pfx_blocks) * size_t(kIdxDim), rng, -1.5f, 1.5f);
            seq_pools.push_back(make_pool_buf(h_sp, true));
            const long long p0 = (long long) (pfx_blocks + 8 + (si % 20)) * kIdxBlock + (si % kIdxBlock);
            for (int j = 0; j < 4; ++j) {
                const int r = si * 4 + j;
                pools[r] = seq_pools.back()->ptr;
                h_at[2 * r] = p0 + j;
                h_at[2 * r + 1] = p0 + j;
            }
        }
        Buffer d_at(h_at.size() * sizeof(long long));
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));

        const size_t sc_elems = size_t(n) * size_t(score_stride);
        Buffer d_ref(sc_elems * sizeof(float));
        Buffer d_got(sc_elems * sizeof(float));
        ck(g::memset_device(d_ref.ptr, 0, sc_elems * sizeof(float)));
        ck(g::memset_device(d_got.ptr, 0, sc_elems * sizeof(float)));

        const size_t iq = size_t(kIdxHeads) * size_t(kIdxDim);
        for (int off = 0; off < n; off += 32) {
            p::QsaA10SharedPfxScoreDesc desc{};
            desc.pfx_idx_pool = d_pfx->ptr;
            desc.pfx_blocks = pfx_blocks;
            desc.n_segs = 8;
            desc.total_rows = 32;
            desc.uniform_committed = 0;
            for (int si = 0; si < 8; ++si) {
                desc.seg_first[si] = si * 4;
                desc.seg_rows[si] = 4;
                desc.seg_at[si] = d_at.as<long long>() + 2 * (off + si * 4);
                desc.seg_pos[si] = h_at[2 * (off + si * 4)];
                desc.sfx_idx_pool[si] = pools[off + si * 4];
            }
            if (!md::qsa_a10_score_shared_pfx_raw(d_q.as() + size_t(off) * iq, desc,
                                                  d_ref.as() + size_t(off) * size_t(score_stride),
                                                  score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                                                  /*f16_idx=*/true, s, /*dev_k=*/true)) {
                std::printf("FAIL mpp_vs_mpp: ref qsa_a10_score_shared_pfx_raw returned false\n");
                ++bad;
            }
        }
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        p::metal_qsa_score_r256_set_override(1);
        const bool ok = p::q4_qsa_score_seqs_r256(d_q.as(), pools.data(), pfx_pools.data(), pfx_blks.data(),
                                                  nullptr, d_got.as(), score_stride, max_blocks,
                                                  kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>(), n, true, s);
        p::metal_qsa_score_r256_set_override(-1);
        g::metal::set_optimize(prev_opt);
        if (!ok) {
            std::printf("FAIL mpp_vs_mpp: gated q4_qsa_score_seqs_r256 returned false\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_score_buf(d_got.read<float>(sc_elems), d_ref.read<float>(sc_elems),
                                   n, score_stride, max_blocks, 1e-4f, "score_mpp_vs_a10_fp32q(n=64)");
        }
    }
    return bad;
}

int test_topk_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(987654321u);
    const int ns[] = {33, 64, 128, 256};
    struct Case {
        int score_stride;
        int top_blocks;
        const char* tag;
    };
    const Case cases[] = {
        {512,  128, "small4"},
        {1088, 256, "small8"},
        {3072, 256, "small16"},
        {5120, 256, "large2pass"},
    };

    for (const auto& c : cases) {
        for (int n : ns) {
            const int sel_cap = c.top_blocks * kIdxBlock + kIdxBlock - 1;
            const size_t sc_elems = size_t(n) * size_t(c.score_stride);
            std::vector<float> h_score(sc_elems, -std::numeric_limits<float>::infinity());
            std::vector<long long> h_at(static_cast<size_t>(n) * 2u, 0);
            std::uniform_real_distribution<float> dist(-2.0f, 10.0f);

            for (int r = 0; r < n; ++r) {
                int nv_r = c.score_stride - int(rng() % 16u);
                if ((r % 17) == 0) nv_r = std::max(1, c.top_blocks - 3);  // early-out nv <= top_blocks
                else if ((r % 17) == 1) nv_r = c.top_blocks;              // exact boundary nv == top_blocks
                else if ((r % 17) == 2) nv_r = c.top_blocks + 1;          // 1 block above top_blocks
                nv_r = std::min(nv_r, c.score_stride);
                const int tail = int(rng() % kIdxBlock);
                const long long pos = (long long) nv_r * kIdxBlock + tail - 1;
                h_at[2 * r] = std::max<long long>(0, pos);
                h_at[2 * r + 1] = h_at[2 * r];

                float* row = h_score.data() + size_t(r) * size_t(c.score_stride);
                const bool tie_heavy = ((r % 5) == 0);
                for (int b = 0; b < nv_r; ++b) {
                    if (tie_heavy) {
                        // Quantize to 32 discrete levels so heavy ties exercise exact lowest-ID tie-breaking.
                        row[b] = float(int(rng() % 32u)) * 0.25f - 2.0f;
                    } else {
                        row[b] = dist(rng);
                    }
                }
                if (nv_r > 8 && (r % 11) == 0) {
                    row[3] = std::numeric_limits<float>::quiet_NaN();
                    row[5] = -0.0f;
                    row[6] = +0.0f;
                }
            }

            Buffer d_score(h_score);
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));

            const size_t sel_elems = size_t(n) * size_t(sel_cap);
            Buffer d_ref_ids(sel_elems * sizeof(int32_t));
            Buffer d_ref_cnt(static_cast<size_t>(n) * sizeof(int32_t));
            Buffer d_got_ids(sel_elems * sizeof(int32_t));
            Buffer d_got_cnt(static_cast<size_t>(n) * sizeof(int32_t));
            ck(g::memset_device(d_ref_ids.ptr, 0xCC, sel_elems * sizeof(int32_t)));
            ck(g::memset_device(d_ref_cnt.ptr, 0, size_t(n) * sizeof(int32_t)));
            ck(g::memset_device(d_got_ids.ptr, 0xAA, sel_elems * sizeof(int32_t)));
            ck(g::memset_device(d_got_cnt.ptr, 0, size_t(n) * sizeof(int32_t)));

            // Reference: chunk-32 q4_qsa_topk_seqs_metal.
            for (int off = 0; off < n; off += p::Q4MetalKvSeqs::kMax) {
                const int m = std::min(p::Q4MetalKvSeqs::kMax, n - off);
                p::q4_qsa_topk_seqs_metal(d_score.as() + size_t(off) * size_t(c.score_stride), c.score_stride,
                                          d_ref_ids.as<int32_t>() + size_t(off) * size_t(sel_cap), sel_cap,
                                          d_ref_cnt.as<int32_t>() + off, c.top_blocks, kIdxBlock,
                                          d_at.as<long long>() + 2 * off, m, s);
            }
            // Candidate: single-dispatch R <= 256.
            if (!md::qsa_topk_seqs_r256_raw(d_score.as(), c.score_stride, d_got_ids.as<int32_t>(), sel_cap,
                                            d_got_cnt.as<int32_t>(), c.top_blocks, kIdxBlock,
                                            d_at.as<long long>(), n, s)) {
                std::printf("FAIL topk launch %s n=%d\n", c.tag, n);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            const auto ref_cnt = d_ref_cnt.read<int32_t>(size_t(n));
            const auto got_cnt = d_got_cnt.read<int32_t>(size_t(n));
            const auto ref_ids = d_ref_ids.read<int32_t>(sel_elems);
            const auto got_ids = d_got_ids.read<int32_t>(sel_elems);

            int mismatches = 0;
            for (int r = 0; r < n; ++r) {
                if (got_cnt[r] != ref_cnt[r]) {
                    if (mismatches < 5) {
                        std::printf("FAIL topk %s n=%d r=%d cnt got=%d ref=%d\n",
                                    c.tag, n, r, got_cnt[r], ref_cnt[r]);
                    }
                    ++mismatches;
                    continue;
                }
                const int cnt = ref_cnt[r];
                for (int j = 0; j < cnt; ++j) {
                    const size_t idx = size_t(r) * size_t(sel_cap) + size_t(j);
                    if (got_ids[idx] != ref_ids[idx]) {
                        if (mismatches < 5) {
                            std::printf("FAIL topk %s n=%d r=%d j=%d got=%d ref=%d\n",
                                        c.tag, n, r, j, got_ids[idx], ref_ids[idx]);
                        }
                        ++mismatches;
                        break;
                    }
                }
            }
            if (mismatches == 0) {
                std::printf("PASS topk(%s,n=%d,stride=%d): exact bit-identical match\n", c.tag, n, c.score_stride);
            } else {
                std::printf("FAIL topk(%s,n=%d,stride=%d): %d row mismatches\n", c.tag, n, c.score_stride, mismatches);
                bad += mismatches;
            }
        }
    }
    return bad;
}

int test_kv_store_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(135792468u);
    const int ns[] = {33, 64, 128, 256};

    // fmt: 0=NVFP4-G16, 1=Q8_0, 2=FP16
    const char* fmt_names[3] = {"nvfp4", "q8_0", "fp16"};
    for (int fmt = 0; fmt < 3; ++fmt) {
        const size_t nv4_rb = p::kv_nvfp4_bytes_per_row(kNKv, kHeadDim);
        const size_t q8_sc_rb = size_t(kKvElems / 32) * 2u;
        const size_t f16_rb = size_t(kKvElems) * 2u;

        for (int n : ns) {
            const auto segs = make_hetero_seqs(n, rng, false);
            const int n_seqs = int(segs.size());
            const int sfx_rows = 48;

            const auto h_k = rand_f32(size_t(n) * size_t(kKvElems), rng, -6.0f, 6.0f);
            const auto h_v = rand_f32(size_t(n) * size_t(kKvElems), rng, -6.0f, 6.0f);
            Buffer d_k(h_k);
            Buffer d_v(h_v);

            struct SeqBufs {
                std::unique_ptr<Buffer> kd, vd, ks, vs;
            };
            std::vector<SeqBufs> ref_bufs(static_cast<size_t>(n_seqs));
            std::vector<SeqBufs> got_bufs(static_cast<size_t>(n_seqs));
            std::vector<long long> h_at(static_cast<size_t>(n) * 2u, 0);

            p::QsaKvStoreR256Desc d_r256{};
            d_r256.n_rows = n;
            d_r256.is_nvfp4 = (fmt == 0) ? 1 : 0;
            d_r256.is_q8 = (fmt == 1) ? 1 : 0;

            const size_t data_bytes = size_t(sfx_rows) * ((fmt == 0) ? nv4_rb : ((fmt == 1) ? size_t(kKvElems) : f16_rb));
            const size_t scale_bytes = (fmt == 1) ? (size_t(sfx_rows) * q8_sc_rb) : 0u;

            for (int si = 0; si < n_seqs; ++si) {
                const bool use_cow = (fmt != 2) && ((si % 3) != 0);
                const int32_t pfx_len = use_cow ? (((si % 3) == 1) ? 64 : 128) : 0;
                const bool in_pfx_row = use_cow && ((si % 9) == 1);
                const long long pos0 = in_pfx_row
                    ? (long long) (pfx_len - 2)  // straddles pfx_len boundary!
                    : (long long) pfx_len + (long long) (si % 32);

                ref_bufs[si].kd = std::make_unique<Buffer>(data_bytes);
                ref_bufs[si].vd = std::make_unique<Buffer>(data_bytes);
                got_bufs[si].kd = std::make_unique<Buffer>(data_bytes);
                got_bufs[si].vd = std::make_unique<Buffer>(data_bytes);
                ck(g::memset_device(ref_bufs[si].kd->ptr, 0x5A, data_bytes));
                ck(g::memset_device(ref_bufs[si].vd->ptr, 0xA5, data_bytes));
                ck(g::memset_device(got_bufs[si].kd->ptr, 0x5A, data_bytes));
                ck(g::memset_device(got_bufs[si].vd->ptr, 0xA5, data_bytes));
                if (scale_bytes > 0u) {
                    ref_bufs[si].ks = std::make_unique<Buffer>(scale_bytes);
                    ref_bufs[si].vs = std::make_unique<Buffer>(scale_bytes);
                    got_bufs[si].ks = std::make_unique<Buffer>(scale_bytes);
                    got_bufs[si].vs = std::make_unique<Buffer>(scale_bytes);
                    ck(g::memset_device(ref_bufs[si].ks->ptr, 0x3C, scale_bytes));
                    ck(g::memset_device(ref_bufs[si].vs->ptr, 0xC3, scale_bytes));
                    ck(g::memset_device(got_bufs[si].ks->ptr, 0x3C, scale_bytes));
                    ck(g::memset_device(got_bufs[si].vs->ptr, 0xC3, scale_bytes));
                }

                for (int j = 0; j < segs[si].len; ++j) {
                    const int r = segs[si].first + j;
                    h_at[2 * r] = pos0 + j;
                    h_at[2 * r + 1] = pos0 + j;
                    d_r256.k_data[r] = got_bufs[si].kd->ptr;
                    d_r256.v_data[r] = got_bufs[si].vd->ptr;
                    d_r256.k_scales[r] = scale_bytes ? got_bufs[si].ks->ptr : nullptr;
                    d_r256.v_scales[r] = scale_bytes ? got_bufs[si].vs->ptr : nullptr;
                    d_r256.pfx_len[r] = pfx_len;
                }
            }

            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));

            // Reference: chunk-32 q4_kv_store_seqs_metal.
            for (int off = 0; off < n; off += p::Q4MetalKvSeqs::kMax) {
                const int m = std::min(p::Q4MetalKvSeqs::kMax, n - off);
                p::Q4MetalKvSeqs kv{};
                kv.n_rows = m;
                kv.is_nvfp4 = d_r256.is_nvfp4;
                kv.is_q8 = d_r256.is_q8;
                for (int r = 0; r < m; ++r) {
                    const int g_r = off + r;
                    int si = 0;
                    while (si + 1 < n_seqs && segs[si].first + segs[si].len <= g_r) ++si;
                    kv.k_data[r] = ref_bufs[si].kd->ptr;
                    kv.v_data[r] = ref_bufs[si].vd->ptr;
                    kv.k_scales[r] = scale_bytes ? ref_bufs[si].ks->ptr : nullptr;
                    kv.v_scales[r] = scale_bytes ? ref_bufs[si].vs->ptr : nullptr;
                    kv.pfx_len[r] = d_r256.pfx_len[g_r];
                }
                p::q4_kv_store_seqs_metal(d_k.as() + size_t(off) * size_t(kKvElems),
                                          d_v.as() + size_t(off) * size_t(kKvElems),
                                          kv, d_at.as<long long>() + 2 * off, kKvElems, s, kHeadDim);
            }

            // Candidate: single-dispatch R <= 256.
            if (!md::qsa_kv_store_seqs_r256_raw(d_k.as(), d_v.as(), d_r256, d_at.as<long long>(), kKvElems, s, kHeadDim)) {
                std::printf("FAIL kv_store launch fmt=%s n=%d\n", fmt_names[fmt], n);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            int seq_bad = 0;
            for (int si = 0; si < n_seqs; ++si) {
                const auto rk = ref_bufs[si].kd->read<uint8_t>(data_bytes);
                const auto gk = got_bufs[si].kd->read<uint8_t>(data_bytes);
                const auto rv = ref_bufs[si].vd->read<uint8_t>(data_bytes);
                const auto gv = got_bufs[si].vd->read<uint8_t>(data_bytes);
                bool eq = (std::memcmp(rk.data(), gk.data(), data_bytes) == 0) &&
                          (std::memcmp(rv.data(), gv.data(), data_bytes) == 0);
                if (eq && scale_bytes > 0u) {
                    const auto rks = ref_bufs[si].ks->read<uint8_t>(scale_bytes);
                    const auto gks = got_bufs[si].ks->read<uint8_t>(scale_bytes);
                    const auto rvs = ref_bufs[si].vs->read<uint8_t>(scale_bytes);
                    const auto gvs = got_bufs[si].vs->read<uint8_t>(scale_bytes);
                    eq = (std::memcmp(rks.data(), gks.data(), scale_bytes) == 0) &&
                         (std::memcmp(rvs.data(), gvs.data(), scale_bytes) == 0);
                }
                if (!eq) {
                    if (seq_bad < 5) {
                        std::printf("FAIL kv_store(%s,n=%d) byte mismatch on seq=%d\n", fmt_names[fmt], n, si);
                    }
                    ++seq_bad;
                }
            }
            if (seq_bad == 0) {
                std::printf("PASS kv_store(%s,n=%d,seqs=%d): exact byte-identical match\n",
                            fmt_names[fmt], n, n_seqs);
            } else {
                bad += seq_bad;
            }
        }
    }
    return bad;
}

int test_idx_store_pool_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(246813579u);
    const int ns[] = {33, 64, 128, 256};

    const auto h_knorm = rand_f32(kIdxDim, rng, 0.5f, 1.5f);
    Buffer d_knorm(h_knorm);

    for (int f16_i = 0; f16_i < 2; ++f16_i) {
        const bool f16 = (f16_i != 0);
        for (int n : ns) {
            // Include an m=8 run (crossing 2 block boundaries) plus heterogeneous m=1..4 runs!
            const auto segs = make_hetero_seqs(n, rng, /*include_m8=*/true);
            const int n_seqs = int(segs.size());
            const int pool_blocks = 32;

            const auto h_kraw = rand_f32(size_t(n) * size_t(kIdxDim), rng, -1.5f, 1.5f);
            Buffer d_kraw(h_kraw);

            const size_t ring_elems = size_t(kIdxRawRing) * size_t(kIdxDim);
            const size_t pool_elems = size_t(pool_blocks) * size_t(kIdxDim);
            const size_t pool_bytes = pool_elems * (f16 ? 2u : 4u);

            std::vector<std::unique_ptr<Buffer>> ref_rings, got_rings, ref_pools, got_pools;
            ref_rings.reserve(static_cast<size_t>(n_seqs));
            got_rings.reserve(static_cast<size_t>(n_seqs));
            ref_pools.reserve(static_cast<size_t>(n_seqs));
            got_pools.reserve(static_cast<size_t>(n_seqs));

            std::vector<float*> got_ring_ptrs(static_cast<size_t>(n), nullptr);
            std::vector<void*> got_pool_ptrs(static_cast<size_t>(n), nullptr);
            std::vector<int32_t> pfx_blocks(static_cast<size_t>(n), 0);
            std::vector<long long> h_at(static_cast<size_t>(n) * 2u, 0);

            for (int si = 0; si < n_seqs; ++si) {
                const auto h_ring0 = rand_f32(ring_elems, rng, -1.0f, 1.0f);
                ref_rings.push_back(std::make_unique<Buffer>(h_ring0));
                got_rings.push_back(std::make_unique<Buffer>(h_ring0));

                ref_pools.push_back(std::make_unique<Buffer>(pool_bytes));
                got_pools.push_back(std::make_unique<Buffer>(pool_bytes));
                ck(g::memset_device(ref_pools.back()->ptr, 0, pool_bytes));
                ck(g::memset_device(got_pools.back()->ptr, 0, pool_bytes));

                const int32_t pb = ((si % 3) == 0) ? 0 : (((si % 3) == 1) ? 16 : 32);
                // Place pos0 right before a block boundary (e.g. ...2 -> ...2,3,4,5) to test multi-row boundary crossing,
                // and occasionally before pfx_blocks * idx_block to test CoW prefix protection!
                long long pos0 = (long long) pb * kIdxBlock + (long long) ((si % 12) * kIdxBlock) + (long long) (si % kIdxBlock);
                if (pb > 0 && (si % 9) == 2) {
                    pos0 = (long long) pb * kIdxBlock - 2;  // straddles pfx boundary!
                } else if (segs[si].len >= 4) {
                    pos0 = (long long) pb * kIdxBlock + (long long) ((si % 10) * kIdxBlock) + 2;  // crosses block boundary!
                }
                for (int j = 0; j < segs[si].len; ++j) {
                    const int r = segs[si].first + j;
                    got_ring_ptrs[r] = got_rings.back()->as<float>();
                    got_pool_ptrs[r] = got_pools.back()->ptr;
                    pfx_blocks[r] = pb;
                    h_at[2 * r] = pos0 + j;
                    h_at[2 * r + 1] = pos0 + j + 7;  // distinct turn offset
                }
            }
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));

            // Reference: chunk-64 q4_idx_store_pool_seqs[_f16] on whole sequence boundaries.
            for (int off = 0; off < n; ) {
                int end = off;
                while (end < n) {
                    int m = 1;
                    while (end + m < n && got_ring_ptrs[end + m] == got_ring_ptrs[end]) ++m;
                    if (end - off + m > p::Q4IdxSeqs::kMax) break;
                    end += m;
                }
                if (end == off) end = std::min(n, off + p::Q4IdxSeqs::kMax);
                const int cnt = end - off;
                int32_t pb_sub[p::Q4IdxSeqs::kMax]{};
                if (f16) {
                    p::Q4IdxSeqsF16 iseq{};
                    for (int r = 0; r < cnt; ++r) {
                        const int g_r = off + r;
                        int si = 0;
                        while (si + 1 < n_seqs && segs[si].first + segs[si].len <= g_r) ++si;
                        iseq.raw_ring[r] = ref_rings[si]->as<float>();
                        iseq.pool[r] = ref_pools[si]->as<uint16_t>();
                        pb_sub[r] = pfx_blocks[g_r];
                    }
                    p::q4_idx_store_pool_seqs_f16(d_kraw.as() + size_t(off) * size_t(kIdxDim), d_knorm.as(),
                                                  iseq, d_at.as<long long>() + 2 * off, kIdxDim, kIdxBlock,
                                                  kNRot, kThetaScale, kSections, cnt, kEps, s, pb_sub);
                } else {
                    p::Q4IdxSeqs iseq{};
                    for (int r = 0; r < cnt; ++r) {
                        const int g_r = off + r;
                        int si = 0;
                        while (si + 1 < n_seqs && segs[si].first + segs[si].len <= g_r) ++si;
                        iseq.raw_ring[r] = ref_rings[si]->as<float>();
                        iseq.pool[r] = ref_pools[si]->as<float>();
                        pb_sub[r] = pfx_blocks[g_r];
                    }
                    p::q4_idx_store_pool_seqs(d_kraw.as() + size_t(off) * size_t(kIdxDim), d_knorm.as(),
                                              iseq, d_at.as<long long>() + 2 * off, kIdxDim, kIdxBlock,
                                              kNRot, kThetaScale, kSections, cnt, kEps, s, pb_sub);
                }
                off = end;
            }

            // Candidate: single-dispatch R <= 256.
            if (!md::qsa_idx_store_pool_seqs_r256_raw(d_kraw.as(), d_knorm.as(), got_ring_ptrs.data(),
                                                      got_pool_ptrs.data(), pfx_blocks.data(), f16,
                                                      d_at.as<long long>(), kIdxDim, kIdxBlock,
                                                      kNRot, kThetaScale, kSections, n, kEps, s)) {
                std::printf("FAIL idx_store launch f16=%d n=%d\n", f16_i, n);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));

            float worst_pool = 0.0f;
            float worst_ring = 0.0f;
            int seq_bad = 0;
            for (int si = 0; si < n_seqs; ++si) {
                const auto rr = ref_rings[si]->read<float>(ring_elems);
                const auto gr = got_rings[si]->read<float>(ring_elems);
                for (size_t i = 0; i < ring_elems; ++i) {
                    const float d = std::fabs(gr[i] - rr[i]);
                    if (d > worst_ring) worst_ring = d;
                    if (!std::isfinite(gr[i]) || d > 1e-4f) {
                        ++seq_bad;
                        break;
                    }
                }
                if (f16) {
                    const auto rp = ref_pools[si]->read<uint16_t>(pool_elems);
                    const auto gp = got_pools[si]->read<uint16_t>(pool_elems);
                    for (size_t i = 0; i < pool_elems; ++i) {
                        const float fr = ggml_fp16_to_fp32(rp[i]);
                        const float fg = ggml_fp16_to_fp32(gp[i]);
                        const float d = std::fabs(fg - fr);
                        if (d > worst_pool) worst_pool = d;
                        if (!std::isfinite(fg) || d > 1e-4f) {
                            ++seq_bad;
                            break;
                        }
                    }
                } else {
                    const auto rp = ref_pools[si]->read<float>(pool_elems);
                    const auto gp = got_pools[si]->read<float>(pool_elems);
                    for (size_t i = 0; i < pool_elems; ++i) {
                        const float d = std::fabs(gp[i] - rp[i]);
                        if (d > worst_pool) worst_pool = d;
                        if (!std::isfinite(gp[i]) || d > 1e-4f) {
                            ++seq_bad;
                            break;
                        }
                    }
                }
            }
            if (seq_bad == 0) {
                std::printf("PASS idx_store(f16=%d,n=%d,seqs=%d): worst_pool=%g worst_ring=%g\n",
                            f16_i, n, n_seqs, worst_pool, worst_ring);
            } else {
                std::printf("FAIL idx_store(f16=%d,n=%d,seqs=%d): %d seq failures (worst_pool=%g worst_ring=%g)\n",
                            f16_i, n, n_seqs, seq_bad, worst_pool, worst_ring);
                bad += seq_bad;
            }
        }
    }
    return bad;
}

int test_ring_wraparound_stress(g::Stream s) {
    // Dispatch 160 (> kRingSlots = 128) back-to-back NVFP4 KV stores without calling stream_synchronize
    // in between, verifying the per-slot gpu::Event ring has zero host-GPU race on slot reuse.
    constexpr int kIters = 160;
    constexpr int kRows = 64;
    const size_t nv4_rb = p::kv_nvfp4_bytes_per_row(kNKv, kHeadDim);

    std::mt19937 rng(424242u);
    const auto h_k = rand_f32(size_t(kIters) * size_t(kRows) * size_t(kKvElems), rng, -4.0f, 4.0f);
    const auto h_v = rand_f32(size_t(kIters) * size_t(kRows) * size_t(kKvElems), rng, -4.0f, 4.0f);
    Buffer d_k(h_k);
    Buffer d_v(h_v);

    std::vector<long long> h_at(static_cast<size_t>(kIters) * static_cast<size_t>(kRows) * 2u, 0);
    for (int it = 0; it < kIters; ++it) {
        for (int r = 0; r < kRows; ++r) {
            h_at[size_t(it * kRows + r) * 2u] = (long long) it;
            h_at[size_t(it * kRows + r) * 2u + 1u] = (long long) it;
        }
    }
    Buffer d_at(h_at.size() * sizeof(long long));
    d_at.put(h_at.data(), h_at.size() * sizeof(long long));

    const size_t seq_bytes = size_t(kIters) * nv4_rb;
    std::vector<std::unique_ptr<Buffer>> ref_k, ref_v, got_k, got_v;
    for (int r = 0; r < kRows; ++r) {
        ref_k.push_back(std::make_unique<Buffer>(seq_bytes));
        ref_v.push_back(std::make_unique<Buffer>(seq_bytes));
        got_k.push_back(std::make_unique<Buffer>(seq_bytes));
        got_v.push_back(std::make_unique<Buffer>(seq_bytes));
        ck(g::memset_device(ref_k.back()->ptr, 0, seq_bytes));
        ck(g::memset_device(ref_v.back()->ptr, 0, seq_bytes));
        ck(g::memset_device(got_k.back()->ptr, 0, seq_bytes));
        ck(g::memset_device(got_v.back()->ptr, 0, seq_bytes));
    }

    for (int it = 0; it < kIters; ++it) {
        const size_t kv_off = size_t(it) * size_t(kRows) * size_t(kKvElems);
        const size_t at_off = size_t(it) * size_t(kRows) * 2u;
        p::QsaKvStoreR256Desc d{};
        d.n_rows = kRows;
        d.is_nvfp4 = 1;
        for (int r = 0; r < kRows; ++r) {
            // Rotate sequence mapping across iterations so overwriting an in-flight descriptor slot
            // would immediately corrupt outputs to the wrong sequence!
            const int seq = (r + it) % kRows;
            d.k_data[r] = got_k[seq]->ptr;
            d.v_data[r] = got_v[seq]->ptr;
        }
        if (!md::qsa_kv_store_seqs_r256_raw(d_k.as() + kv_off, d_v.as() + kv_off, d,
                                            d_at.as<long long>() + at_off, kKvElems, s, kHeadDim)) {
            std::printf("FAIL ring_wraparound: launch failed at iter=%d\n", it);
            return 1;
        }
    }
    ck(g::stream_synchronize(s));

    // Compute chunk-32 reference.
    for (int it = 0; it < kIters; ++it) {
        const size_t kv_off = size_t(it) * size_t(kRows) * size_t(kKvElems);
        const size_t at_off = size_t(it) * size_t(kRows) * 2u;
        for (int off = 0; off < kRows; off += p::Q4MetalKvSeqs::kMax) {
            const int m = std::min(p::Q4MetalKvSeqs::kMax, kRows - off);
            p::Q4MetalKvSeqs kv{};
            kv.n_rows = m;
            kv.is_nvfp4 = 1;
            for (int r = 0; r < m; ++r) {
                const int seq = (off + r + it) % kRows;
                kv.k_data[r] = ref_k[seq]->ptr;
                kv.v_data[r] = ref_v[seq]->ptr;
            }
            p::q4_kv_store_seqs_metal(d_k.as() + kv_off + size_t(off) * size_t(kKvElems),
                                      d_v.as() + kv_off + size_t(off) * size_t(kKvElems),
                                      kv, d_at.as<long long>() + at_off + 2 * off, kKvElems, s, kHeadDim);
        }
    }
    ck(g::stream_synchronize(s));

    int bad = 0;
    for (int r = 0; r < kRows; ++r) {
        const auto rk = ref_k[r]->read<uint8_t>(seq_bytes);
        const auto gk = got_k[r]->read<uint8_t>(seq_bytes);
        const auto rv = ref_v[r]->read<uint8_t>(seq_bytes);
        const auto gv = got_v[r]->read<uint8_t>(seq_bytes);
        if (std::memcmp(rk.data(), gk.data(), seq_bytes) != 0 ||
            std::memcmp(rv.data(), gv.data(), seq_bytes) != 0) {
            if (bad < 5) std::printf("FAIL ring_wraparound: byte mismatch on seq=%d\n", r);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS ring_wraparound_stress(%d dispatches > 128 slots, ring_bytes=%zu): exact byte-identical\n",
                    kIters, md::qsa_score_r256_ring_bytes());
    }
    return bad;
}

int test_grouped_policy_and_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL grouped_policy: %s\n", msg);
            ++bad;
        }
    };

    const bool prev_opt = g::metal::optimize();
    struct GroupedPolicyGuard {
        bool prev_opt;
        ~GroupedPolicyGuard() {
            p::metal_qsa_score_r256_grouped_set_override(-1);
            p::metal_qsa_score_r256_set_override(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    auto make_topo = [](int cores, uint64_t ram_gib, int gen, bool a10) {
        md::MetalHwTopo t{};
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        t.gpu_gen = gen;
        t.is_apple10 = a10;
        return t;
    };
    const md::MetalHwTopo a10_ultra_256g = make_topo(64, 256, 17, true);
    const md::MetalHwTopo a10_pro_64g    = make_topo(20,  64, 17, true);
    const md::MetalHwTopo a9_m4_16g      = make_topo(10,  16, 16, false);

    const bool env_r256_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256") < 0);
    const bool env_grp_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_R256_GROUPED") < 0);
    const bool expect_ultra_default =
        g::metal::optimize() && is_a10 && !md::metal_force_m3_enabled() &&
        md::metal_tier_defaults_now().qsa_score_r256 &&
        md::metal_tier_defaults_now().qsa_score_r256_grouped;

    // 1. Tier-default & isolation checks for STRATA_METAL_QSA_SCORE_R256_GROUPED.
    p::metal_qsa_score_r256_set_override(-1);
    p::metal_qsa_score_r256_grouped_set_override(-1);
    if (env_grp_unset) {
        expect(md::qsa_score_r256_grouped_flag_on() == md::metal_tier_defaults_now().qsa_score_r256_grouped,
               "grouped flag default must match metal_tier_defaults_now().qsa_score_r256_grouped");
        expect(p::metal_qsa_score_r256_grouped_enabled() ==
                   (p::metal_qsa_score_r256_enabled() && md::metal_tier_defaults_now().qsa_score_r256_grouped),
               "grouped enabled() default must match base && tier default when env is unset");

        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::qsa_score_r256_grouped_flag_on(),
               "apple10-ultra-96g+ + autotune=1 must set qsa_score_r256_grouped_flag_on()");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::qsa_score_r256_grouped_flag_on(),
               "apple10-ultra-96g+ + autotune=0 must clear qsa_score_r256_grouped_flag_on()");
        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&a10_pro_64g);
        expect(!md::qsa_score_r256_grouped_flag_on(), "apple10-64g+ must keep grouped flag false");
        md::set_hw_topo_override_for_test(&a9_m4_16g);
        expect(!md::qsa_score_r256_grouped_flag_on(), "apple9-m4-16g must keep grouped flag false");
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
    }
    p::metal_qsa_score_r256_set_override(0);
    p::metal_qsa_score_r256_grouped_set_override(-1);
    expect(!p::metal_qsa_score_r256_grouped_enabled(), "base override=0 must disable grouped default");
    p::metal_qsa_score_r256_grouped_set_override(1);
    expect(!p::metal_qsa_score_r256_grouped_enabled(), "grouped override=1 must stay false when base R256=0");
    if (!is_a10) {
        p::metal_qsa_score_r256_set_override(1);
        expect(!p::metal_qsa_score_r256_grouped_enabled(), "non-Apple10 must keep grouped OFF even with overrides=1");
    } else {
        g::metal::set_optimize(true);
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_qsa_score_r256_set_override(1);
        expect(!p::metal_qsa_score_r256_grouped_enabled(), "simulated non-Apple10 must keep grouped OFF");
        md::set_hw_topo_override_for_test(nullptr);

        // Even on simulated Ultra with grouped unset, base override=0 must cascade-disable grouped.
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        p::metal_qsa_score_r256_set_override(0);
        p::metal_qsa_score_r256_grouped_set_override(-1);
        expect(!p::metal_qsa_score_r256_grouped_enabled(),
               "Apple10 Ultra: base override=0 must cascade-disable grouped");
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);

        p::metal_qsa_score_r256_set_override(1);
        p::metal_qsa_score_r256_grouped_set_override(0);
        expect(!p::metal_qsa_score_r256_grouped_enabled(), "grouped override=0 must disable");
        p::metal_qsa_score_r256_grouped_set_override(1);
        expect(p::metal_qsa_score_r256_grouped_enabled() == !md::metal_force_m3_enabled(),
               "Apple10 grouped override=1 + optimize=true must match !metal_force_m3_enabled()");

        // STRATA_METAL_FORCE_M3=1 must fail closed for grouped under both override=1 and Ultra default.
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_qsa_score_r256_grouped_enabled(),
               "Apple10 force_m3=1 must fail closed on grouped even with overrides=1");
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        p::metal_qsa_score_r256_set_override(-1);
        p::metal_qsa_score_r256_grouped_set_override(-1);
        expect(!p::metal_qsa_score_r256_grouped_enabled(),
               "Apple10 Ultra + force_m3=1 must fail closed on grouped default path");
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);

        p::metal_qsa_score_r256_set_override(1);
        p::metal_qsa_score_r256_grouped_set_override(1);
        g::metal::set_optimize(false);
        expect(!p::metal_qsa_score_r256_grouped_enabled(), "Apple10 optimize=false must disable grouped");
        g::metal::set_optimize(prev_opt);
    }
    p::metal_qsa_score_r256_grouped_set_override(-1);
    p::metal_qsa_score_r256_set_override(-1);
    if (env_r256_unset && env_grp_unset) {
        expect(p::metal_qsa_score_r256_grouped_enabled() == expect_ultra_default,
               "reset overrides must restore grouped expect_ultra_default");
    }

    auto run_simt_ref = [&](const Buffer& d_q, const std::vector<const void*>& pools,
                            const std::vector<const void*>& pfx_pools,
                            const std::vector<int32_t>& pfx_blocks,
                            const std::vector<int32_t>& max_blocks_row,
                            const Buffer& d_at, int rows, int score_stride, int max_blocks,
                            bool f16, bool any_pfx) -> std::vector<float> {
        const size_t sc_elems = size_t(rows) * size_t(score_stride);
        Buffer d_ref(sc_elems * sizeof(float));
        std::vector<float> init(sc_elems, -999.0f);
        d_ref.put(init.data(), sc_elems * sizeof(float));
        const size_t iq = size_t(kIdxHeads) * size_t(kIdxDim);
        for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
            const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
            if (f16) {
                const uint16_t* ps[p::Q4MetalKvSeqs::kMax]{};
                const uint16_t* pps[p::Q4MetalKvSeqs::kMax]{};
                for (int r = 0; r < m; ++r) {
                    ps[r] = static_cast<const uint16_t*>(pools[size_t(off + r)]);
                    pps[r] = static_cast<const uint16_t*>(pfx_pools[size_t(off + r)]);
                }
                p::q4_qsa_score_seqs_metal_f16(
                    d_q.as() + size_t(off) * iq, ps,
                    d_ref.as() + size_t(off) * size_t(score_stride), score_stride, max_blocks,
                    kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>() + 2 * off, m, s,
                    any_pfx ? pps : nullptr, any_pfx ? (pfx_blocks.data() + off) : nullptr,
                    max_blocks_row.data() + off);
            } else {
                const float* ps[p::Q4MetalKvSeqs::kMax]{};
                const float* pps[p::Q4MetalKvSeqs::kMax]{};
                for (int r = 0; r < m; ++r) {
                    ps[r] = static_cast<const float*>(pools[size_t(off + r)]);
                    pps[r] = static_cast<const float*>(pfx_pools[size_t(off + r)]);
                }
                p::q4_qsa_score_seqs_metal(
                    d_q.as() + size_t(off) * iq, ps,
                    d_ref.as() + size_t(off) * size_t(score_stride), score_stride, max_blocks,
                    kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>() + 2 * off, m, s,
                    any_pfx ? pps : nullptr, any_pfx ? (pfx_blocks.data() + off) : nullptr,
                    max_blocks_row.data() + off);
            }
        }
        ck(g::stream_synchronize(s));
        return d_ref.read<float>(sc_elems);
    };

    std::mt19937 rng(0xB1600D5u);

    // 2. Interleaved 2-room [A,A,B,B,A,A,B,B,...] with partial tail CTA & non-multiple-of-4 stride.
    {
        const int pfx_blocks = 133;
        const int max_blocks = 177;
        const int score_stride = 179;
        const int ns[] = {8, 16, 32};
        for (int f16_i = 0; f16_i < 2; ++f16_i) {
            const bool f16 = (f16_i != 0);
            const auto h_pa = quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            const auto h_pb = quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            auto d_pa = make_pool_buf(h_pa, f16);
            auto d_pb = make_pool_buf(h_pb, f16);
            for (int n : ns) {
                const auto h_q = quant_to_f16_exact(rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
                Buffer d_q(h_q);
                std::vector<std::unique_ptr<Buffer>> sfx_bufs;
                std::vector<const void*> pools(size_t(n), nullptr);
                std::vector<const void*> pfx_pools(size_t(n), nullptr);
                std::vector<int32_t> pfx_blocks_v(size_t(n), pfx_blocks);
                std::vector<int32_t> max_blocks_row(size_t(n), max_blocks);
                std::vector<long long> h_at(size_t(n) * 2u, 0);
                for (int seg = 0; seg < n / 2; ++seg) {
                    const auto h_s = quant_to_f16_exact(rand_f32(size_t(max_blocks - pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f));
                    sfx_bufs.push_back(make_pool_buf(h_s, f16));
                    const void* pp = ((seg & 1) == 0) ? d_pa->ptr : d_pb->ptr;
                    long long base_pos = (long long) (max_blocks - 3) * kIdxBlock + 2;
                    if (seg == 0) base_pos = (long long) 50 * kIdxBlock;  // triggers full b0>=64 -INFINITY exit
                    else if (seg == 1) base_pos = (long long) (pfx_blocks - 2) * kIdxBlock + 1;
                    for (int j = 0; j < 2; ++j) {
                        const int r = seg * 2 + j;
                        pools[size_t(r)] = sfx_bufs.back()->ptr;
                        pfx_pools[size_t(r)] = pp;
                        h_at[size_t(2 * r)] = base_pos + j;
                        h_at[size_t(2 * r + 1)] = base_pos + j;
                        if (seg == 2 && j == 1) max_blocks_row[size_t(r)] = pfx_blocks - 5;
                        else if (seg == 3 && j == 0) max_blocks_row[size_t(r)] = max_blocks - 9;
                    }
                }
                Buffer d_at(h_at.size() * sizeof(long long));
                d_at.put(h_at.data(), h_at.size() * sizeof(long long));
                const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                                d_at, n, score_stride, max_blocks, f16, /*any_pfx=*/true);
                const size_t sc_elems = size_t(n) * size_t(score_stride);
                const int dk_max = (is_a10 && f16) ? 2 : 1;
                for (int dk = 0; dk < dk_max; ++dk) {
                    Buffer d_got(sc_elems * sizeof(float));
                    std::vector<float> sentinel(sc_elems, -999.0f);
                    d_got.put(sentinel.data(), sc_elems * sizeof(float));
                    const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                        d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                        d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                        d_at.as<long long>(), n, f16, s, /*allow_mpp=*/is_a10, /*dev_k=*/(dk != 0), false);
                    if (!ok) {
                        std::printf("FAIL score_grouped_2room launch f16=%d n=%d dk=%d\n", f16_i, n, dk);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        char lbl[96];
                        std::snprintf(lbl, sizeof lbl, "score_grouped_2room(f16=%d,n=%d,dk=%d)", f16_i, n, dk);
                        bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
                    }
                }
            }
        }
    }

    // 3. 3-room interleaved (A,B,C) + non-CoW same-pool group (D) + solo CoW (E) + solo non-CoW (F)
    //    with partial tail CTAs, odd stride, at -INFINITY masking, and max_blocks_row truncation.
    {
        const int n = 16;
        const int pb_ab = 133;
        const int pb_c = 141;
        const int max_blocks = 177;
        const int score_stride = 179;
        for (int f16_i = 0; f16_i < 2; ++f16_i) {
            const bool f16 = (f16_i != 0);
            const auto h_q = quant_to_f16_exact(rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            Buffer d_q(h_q);
            auto d_pa = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb_ab) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pb = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb_ab) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pc = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb_c) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pe = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb_ab) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pool_d = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pool_f = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto make_sfx = [&](int pb) {
                return make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks - pb) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            };
            auto sa0 = make_sfx(pb_ab), sa1 = make_sfx(pb_ab);
            auto sb0 = make_sfx(pb_ab), sb1 = make_sfx(pb_ab);
            auto sc0 = make_sfx(pb_c),  sc1 = make_sfx(pb_c);
            auto se0 = make_sfx(pb_ab);

            const void* pools[n] = {
                sa0->ptr, sa0->ptr, sb0->ptr, sb0->ptr, sc0->ptr, sc0->ptr, d_pool_d->ptr, d_pool_d->ptr,
                sa1->ptr, sa1->ptr, se0->ptr, d_pool_f->ptr, sb1->ptr, sb1->ptr, sc1->ptr, d_pool_d->ptr
            };
            const void* pfx_pools_a[n] = {
                d_pa->ptr, d_pa->ptr, d_pb->ptr, d_pb->ptr, d_pc->ptr, d_pc->ptr, nullptr, nullptr,
                d_pa->ptr, d_pa->ptr, d_pe->ptr, nullptr, d_pb->ptr, d_pb->ptr, d_pc->ptr, nullptr
            };
            const int32_t pb_a[n] = {
                pb_ab, pb_ab, pb_ab, pb_ab, pb_c, pb_c, 0, 0,
                pb_ab, pb_ab, pb_ab, 0, pb_ab, pb_ab, pb_c, 0
            };
            std::vector<const void*> pools_v(pools, pools + n);
            std::vector<const void*> pfx_pools_v(pfx_pools_a, pfx_pools_a + n);
            std::vector<int32_t> pfx_blocks_v(pb_a, pb_a + n);
            std::vector<int32_t> max_blocks_row(size_t(n), max_blocks);
            std::vector<long long> h_at(size_t(n) * 2u, 0);
            for (int r = 0; r < n; ++r) {
                long long b_pos = (long long) (max_blocks - 4 + (r % 4)) * kIdxBlock + (r % kIdxBlock);
                if (r == 0 || r == 14) b_pos = (long long) 40 * kIdxBlock;  // scalar -INFINITY tail exit
                else if (r == 6) b_pos = (long long) 120 * kIdxBlock + 2;
                h_at[size_t(2 * r)] = b_pos;
                h_at[size_t(2 * r + 1)] = b_pos;
            }
            max_blocks_row[2] = pb_ab - 3;
            max_blocks_row[9] = max_blocks - 7;
            max_blocks_row[15] = 100;
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));

            const auto h_ref = run_simt_ref(d_q, pools_v, pfx_pools_v, pfx_blocks_v, max_blocks_row,
                                            d_at, n, score_stride, max_blocks, f16, /*any_pfx=*/true);
            const size_t sc_elems = size_t(n) * size_t(score_stride);
            const int dk_max = (is_a10 && f16) ? 2 : 1;
            for (int dk = 0; dk < dk_max; ++dk) {
                Buffer d_got(sc_elems * sizeof(float));
                std::vector<float> sentinel(sc_elems, -999.0f);
                d_got.put(sentinel.data(), sc_elems * sizeof(float));
                const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                    d_q.as(), pools_v.data(), pfx_pools_v.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                    d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                    d_at.as<long long>(), n, f16, s, /*allow_mpp=*/is_a10, /*dev_k=*/(dk != 0), false);
                if (!ok) {
                    std::printf("FAIL score_grouped_3room_mixed launch f16=%d dk=%d\n", f16_i, dk);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "score_grouped_3room_mixed(f16=%d,dk=%d)", f16_i, dk);
                    bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
                }
            }
        }
    }

    // 4. Unaligned pointer fallback check inside grouped mode (f16, +8 B offset = half4-aligned, not 16 B-aligned).
    {
        const int n = 8;
        const int pfx_blocks = 80;
        const int max_blocks = 112;
        const int score_stride = 112;
        const auto h_q = quant_to_f16_exact(rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
        Buffer d_q(h_q);

        auto make_off8_f16 = [&](int blks) {
            const size_t n_h = size_t(blks) * size_t(kIdxDim) + 4u;
            std::vector<uint16_t> buf(n_h, 0u);
            const auto src = f32_to_f16(quant_to_f16_exact(rand_f32(size_t(blks) * size_t(kIdxDim), rng, -1.0f, 1.0f)));
            std::copy(src.begin(), src.end(), buf.begin() + 4u);
            auto b = std::make_unique<Buffer>(n_h * sizeof(uint16_t));
            b->put(buf.data(), n_h * sizeof(uint16_t));
            return b;
        };
        auto d_pa_aligned = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
        auto d_pb_raw = make_off8_f16(pfx_blocks);
        const void* d_pb_unalign = static_cast<const uint8_t*>(d_pb_raw->ptr) + 8u;
        auto d_sfx_aligned = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks - pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
        auto d_sfx_raw = make_off8_f16(max_blocks - pfx_blocks);
        const void* d_sfx_unalign = static_cast<const uint8_t*>(d_sfx_raw->ptr) + 8u;

        // Rows {0,4,6} aligned room A; row 2 room A w/ unaligned sfx; rows {1,3,5,7} unaligned room B.
        std::vector<const void*> pools = {
            d_sfx_aligned->ptr, d_sfx_aligned->ptr, d_sfx_unalign, d_sfx_aligned->ptr,
            d_sfx_aligned->ptr, d_sfx_aligned->ptr, d_sfx_aligned->ptr, d_sfx_aligned->ptr
        };
        std::vector<const void*> pfx_pools = {
            d_pa_aligned->ptr, d_pb_unalign, d_pa_aligned->ptr, d_pb_unalign,
            d_pa_aligned->ptr, d_pb_unalign, d_pa_aligned->ptr, d_pb_unalign
        };
        std::vector<int32_t> pfx_blocks_v(size_t(n), pfx_blocks);
        std::vector<int32_t> max_blocks_row(size_t(n), max_blocks);
        std::vector<long long> h_at(size_t(n) * 2u, (long long) max_blocks * kIdxBlock - 1);
        Buffer d_at(h_at.size() * sizeof(long long));
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));

        const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                        d_at, n, score_stride, max_blocks, /*f16=*/true, /*any_pfx=*/true);
        const size_t sc_elems = size_t(n) * size_t(score_stride);
        Buffer d_got(sc_elems * sizeof(float));
        std::vector<float> sentinel(sc_elems, -999.0f);
        d_got.put(sentinel.data(), sc_elems * sizeof(float));
        const bool ok = md::qsa_score_seqs_r256_grouped_raw(
            d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
            d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
            d_at.as<long long>(), n, /*f16=*/true, s, /*allow_mpp=*/is_a10, /*dev_k=*/true, false);
        if (!ok) {
            std::printf("FAIL score_grouped_unaligned launch\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f,
                                   "score_grouped_unaligned_fallback(f16)");
        }
    }

    // 5. High room-count guard (> DescRing::kSlots / 2 == 64 unique rooms): must not deadlock, 0 dropped rows.
    {
        constexpr int kRooms = 70;
        constexpr int n = kRooms * 2;
        const int pfx_blocks = 16;
        const int max_blocks = 24;
        const int score_stride = 24;
        const auto h_q = quant_to_f16_exact(rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
        Buffer d_q(h_q);
        std::vector<std::unique_ptr<Buffer>> room_pfx;
        room_pfx.reserve(kRooms);
        for (int rm = 0; rm < kRooms; ++rm) {
            room_pfx.push_back(make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true));
        }
        auto d_sfx = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks - pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
        std::vector<int32_t> pfx_blocks_v(size_t(n), pfx_blocks);
        std::vector<int32_t> max_blocks_row(size_t(n), max_blocks);
        std::vector<long long> h_at(size_t(n) * 2u, (long long) max_blocks * kIdxBlock - 1);
        Buffer d_at(h_at.size() * sizeof(long long));
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));

        for (int inter = 0; inter < 2; ++inter) {
            std::vector<const void*> pools(size_t(n), d_sfx->ptr);
            std::vector<const void*> pfx_pools(size_t(n), nullptr);
            for (int r = 0; r < n; ++r) {
                const int rm = inter ? (r % kRooms) : (r / 2);
                pfx_pools[size_t(r)] = room_pfx[size_t(rm)]->ptr;
            }
            const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                            d_at, n, score_stride, max_blocks, /*f16=*/true, /*any_pfx=*/true);
            const size_t sc_elems = size_t(n) * size_t(score_stride);
            Buffer d_got(sc_elems * sizeof(float));
            std::vector<float> sentinel(sc_elems, -999.0f);
            d_got.put(sentinel.data(), sc_elems * sizeof(float));
            const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                d_got.as(), score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                d_at.as<long long>(), n, /*f16=*/true, s, /*allow_mpp=*/is_a10, /*dev_k=*/true, false);
            if (!ok) {
                std::printf("FAIL score_grouped_70rooms launch inter=%d\n", inter);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n, score_stride, max_blocks, 1e-4f,
                                       inter ? "score_grouped_70rooms_inter" : "score_grouped_70rooms_contig");
            }
        }
    }

    // 6. Extended edge cases:
    //    (a) TM=32 with has_row_map==1 (rows=64 interleaved 2-room, 32 rows/room, pfx=260, max=272, f32 & f16 dev_k=1)
    //    (b) n>32 (rows=48) interleaved 3-room (3 plans in [2,64]) taking grouped MPP path
    //    (c) 4 B-aligned (non-16 B) score pointer (+1 float offset)
    //    (d) max_blocks_row[r] == 0
    //    (e) pb > 0 && max_blocks > pb && pools[r] == nullptr (pure-prefix row mixed in CoW room, nv <= pb)
    //    (f) pb > max_blocks
    {
        // (a) TM=32 + has_row_map==1
        const int n = 64;
        const int pfx_blocks = 260;
        const int max_blocks = 272;
        const int score_stride = 272;
        for (int f16_i = 0; f16_i < 2; ++f16_i) {
            const bool f16 = (f16_i != 0);
            const auto h_q = quant_to_f16_exact(rand_f32(size_t(n) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            Buffer d_q(h_q);
            auto d_pa = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_pb = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            auto d_sfx = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(max_blocks - pfx_blocks) * size_t(kIdxDim), rng, -1.0f, 1.0f)), f16);
            std::vector<const void*> pools(size_t(n), d_sfx->ptr);
            std::vector<const void*> pfx_pools(size_t(n), nullptr);
            std::vector<int32_t> pfx_blocks_v(size_t(n), pfx_blocks);
            std::vector<int32_t> max_blocks_row(size_t(n), max_blocks);
            std::vector<long long> h_at(size_t(n) * 2u, (long long) max_blocks * kIdxBlock - 1);
            for (int r = 0; r < n; ++r) {
                pfx_pools[size_t(r)] = (((r / 2) & 1) == 0) ? d_pa->ptr : d_pb->ptr;
                // Trigger TM=32 early-exit on row 0..31 and row 0/1 max_blocks_row==0.
                if (r == 0 || r == 1) max_blocks_row[size_t(r)] = 0;
                else if (r == 4 || r == 5) {
                    // Pure-prefix row mixed into CoW room A (pools[r] == nullptr, nv <= pb).
                    pools[size_t(r)] = nullptr;
                    h_at[size_t(2 * r)] = (long long) (pfx_blocks - 2) * kIdxBlock;
                    h_at[size_t(2 * r + 1)] = (long long) (pfx_blocks - 2) * kIdxBlock;
                }
            }
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));
            const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                            d_at, n, score_stride, max_blocks, f16, /*any_pfx=*/true);
            const size_t sc_elems = size_t(n) * size_t(score_stride);
            // Offset score by +1 float (4 B-aligned, non-16 B-aligned).
            Buffer d_got_raw((sc_elems + 1u) * sizeof(float));
            std::vector<float> sentinel(sc_elems + 1u, -999.0f);
            d_got_raw.put(sentinel.data(), (sc_elems + 1u) * sizeof(float));
            float* d_got_p = d_got_raw.as() + 1;
            const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                d_got_p, score_stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                d_at.as<long long>(), n, f16, s, /*allow_mpp=*/is_a10, /*dev_k=*/f16, false);
            if (!ok) {
                std::printf("FAIL score_grouped_tm32_edges launch f16=%d\n", f16_i);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                const auto got_all = d_got_raw.read<float>(sc_elems + 1u);
                std::vector<float> got(got_all.begin() + 1, got_all.end());
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "score_grouped_tm32_edges(f16=%d)", f16_i);
                bad += check_score_buf(got, h_ref, n, score_stride, max_blocks, 1e-4f, lbl);
            }
        }

        // (b) n=48 (>32) interleaved 3-room + (c) non-16B score + (d) max_blocks_row==0 + (f) pb > max_blocks
        {
            const int n48 = 48;
            const int pb48 = 128;
            const int mb48 = 148;
            const int st48 = 148;
            const auto h_q = quant_to_f16_exact(rand_f32(size_t(n48) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            Buffer d_q(h_q);
            auto d_pa = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb48) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            auto d_pb = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb48) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            auto d_pc = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pb48) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            auto d_sfx = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(mb48 - pb48) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            std::vector<const void*> pools(size_t(n48), d_sfx->ptr);
            std::vector<const void*> pfx_pools(size_t(n48), nullptr);
            std::vector<int32_t> pfx_blocks_v(size_t(n48), pb48);
            std::vector<int32_t> max_blocks_row(size_t(n48), mb48);
            std::vector<long long> h_at(size_t(n48) * 2u, (long long) mb48 * kIdxBlock - 1);
            for (int r = 0; r < n48; ++r) {
                const int rm = (r / 2) % 3;
                pfx_pools[size_t(r)] = (rm == 0) ? d_pa->ptr : ((rm == 1) ? d_pb->ptr : d_pc->ptr);
            }
            max_blocks_row[7] = 0;
            max_blocks_row[25] = 0;
            pools[12] = nullptr;
            h_at[24] = (long long) (pb48 - 1) * kIdxBlock - 1;
            h_at[25] = h_at[24];
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));
            const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                            d_at, n48, st48, mb48, /*f16=*/true, /*any_pfx=*/true);
            const size_t sc_elems = size_t(n48) * size_t(st48);
            Buffer d_got(sc_elems * sizeof(float));
            std::vector<float> sentinel(sc_elems, -999.0f);
            d_got.put(sentinel.data(), sc_elems * sizeof(float));
            const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                d_got.as(), st48, mb48, kIdxHeads, kIdxDim, kIdxBlock,
                d_at.as<long long>(), n48, /*f16=*/true, s, /*allow_mpp=*/is_a10, /*dev_k=*/true, false);
            if (!ok) {
                std::printf("FAIL score_grouped_n48_3room launch\n");
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, n48, st48, mb48, 1e-4f,
                                       "score_grouped_n48_3room(f16)");
            }
        }

        // (f) pb > max_blocks + contiguous pb==0 multi-room fast-path check
        {
            const int nf = 8;
            const int pbf = 100;
            const int mbf = 80;
            const int stf = 80;
            const auto h_q = quant_to_f16_exact(rand_f32(size_t(nf) * size_t(kIdxHeads) * size_t(kIdxDim), rng, -1.0f, 1.0f));
            Buffer d_q(h_q);
            auto d_pa = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pbf) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            auto d_pb = make_pool_buf(quant_to_f16_exact(rand_f32(size_t(pbf) * size_t(kIdxDim), rng, -1.0f, 1.0f)), true);
            std::vector<const void*> pools(size_t(nf), nullptr);
            std::vector<const void*> pfx_pools(size_t(nf), nullptr);
            std::vector<int32_t> pfx_blocks_v(size_t(nf), pbf);
            std::vector<int32_t> max_blocks_row(size_t(nf), mbf);
            std::vector<long long> h_at(size_t(nf) * 2u, (long long) mbf * kIdxBlock - 1);
            for (int r = 0; r < nf; ++r) {
                pfx_pools[size_t(r)] = (((r / 2) & 1) == 0) ? d_pa->ptr : d_pb->ptr;
            }
            Buffer d_at(h_at.size() * sizeof(long long));
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));
            const auto h_ref = run_simt_ref(d_q, pools, pfx_pools, pfx_blocks_v, max_blocks_row,
                                            d_at, nf, stf, mbf, /*f16=*/true, /*any_pfx=*/true);
            const size_t sc_elems = size_t(nf) * size_t(stf);
            Buffer d_got(sc_elems * sizeof(float));
            std::vector<float> sentinel(sc_elems, -999.0f);
            d_got.put(sentinel.data(), sc_elems * sizeof(float));
            const bool ok = md::qsa_score_seqs_r256_grouped_raw(
                d_q.as(), pools.data(), pfx_pools.data(), pfx_blocks_v.data(), max_blocks_row.data(),
                d_got.as(), stf, mbf, kIdxHeads, kIdxDim, kIdxBlock,
                d_at.as<long long>(), nf, /*f16=*/true, s, /*allow_mpp=*/is_a10, /*dev_k=*/true, false);
            if (!ok) {
                std::printf("FAIL score_grouped_pb_gt_max launch\n");
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                bad += check_score_buf(d_got.read<float>(sc_elems), h_ref, nf, stf, mbf, 1e-4f,
                                       "score_grouped_pb_gt_max(f16)");
            }

            // Contiguous pb==0 multi-room [A,A,A,A,B,B,B,B] -> prefer_contig_sfx fast path.
            std::vector<const void*> pb0_pools(size_t(nf), nullptr);
            std::vector<int32_t> pb0_blks(size_t(nf), 0);
            for (int r = 0; r < nf; ++r) pb0_pools[size_t(r)] = (r < 4) ? d_pa->ptr : d_pb->ptr;
            const auto h_ref0 = run_simt_ref(d_q, pb0_pools, pfx_pools, pb0_blks, max_blocks_row,
                                             d_at, nf, stf, mbf, /*f16=*/true, /*any_pfx=*/false);
            d_got.put(sentinel.data(), sc_elems * sizeof(float));
            const bool ok0 = md::qsa_score_seqs_r256_grouped_raw(
                d_q.as(), pb0_pools.data(), nullptr, nullptr, max_blocks_row.data(),
                d_got.as(), stf, mbf, kIdxHeads, kIdxDim, kIdxBlock,
                d_at.as<long long>(), nf, /*f16=*/true, s, /*allow_mpp=*/is_a10, /*dev_k=*/true, false);
            if (!ok0) {
                std::printf("FAIL score_grouped_pb0_contig launch\n");
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                bad += check_score_buf(d_got.read<float>(sc_elems), h_ref0, nf, stf, mbf, 1e-4f,
                                       "score_grouped_pb0_contig(f16)");
            }
        }
    }

    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("poly_qsa_score_r256_parity: device=%s is_apple10=%d cores=%d\n",
                md::hw_topo().device_name.c_str(), int(is_a10), md::hw_topo().gpu_cores);

    int bad = 0;
    bad += test_default_off_and_policy_gates(s);
    bad += test_pipeline_compile(is_a10);
    bad += test_score_parity(s, is_a10);
    bad += test_grouped_policy_and_parity(s, is_a10);
    bad += test_topk_parity(s);
    bad += test_kv_store_parity(s);
    bad += test_idx_store_pool_parity(s);
    bad += test_ring_wraparound_stress(s);

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASS poly_qsa_score_r256_parity (0 failures)\n");
        return 0;
    }
    std::printf("FAIL poly_qsa_score_r256_parity (%d failures)\n", bad);
    return 1;
}
