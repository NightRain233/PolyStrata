// metal/poly_tests/qsa_256k_parity.cpp - Unit parity, zero-alloc/scratch-release,
// Metal ICB Graph replay, and NVFP4 stacking tests for:
//   - STRATA_METAL_QSA_TOPK_DECODE_PAR (1-dispatch bitset 4097..16384 + 2-stage hist+select >16384)
//   - STRATA_METAL_QSA_DECODE_U16 (Apple10 1-dispatch U16 score + 2-stage 8-bank Zero-Bitset U16 TopK)
//
// Runs live GPU parity of QSA_TOPK_DECODE_PAR, U16 TopK (part_4096_v2 + merge_v2), and NVFP4 stacking
// on BOTH Apple9 (M4) and Apple10, plus full U16 score+topk on Apple10.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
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
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace strata::poly::metal_detail {
size_t q4_qsa_topk_dp_scratch_bytes() noexcept;
void release_qsa_topk_dp_scratch(void* stream);
size_t q4_qsa_topk_part_scratch_bytes() noexcept;
void release_qsa_topk_part_scratch(void* stream);
bool q4_qsa_decode_u16_score_raw(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score_u16,
                                 int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at,
                                 bool uniform_committed);
bool q4_qsa_decode_u16_topk_raw(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                                int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                                void* stream, const long long* at, bool per_row_at);
}

namespace {

inline uint16_t encode_u16_ref(float s) {
    if (!std::isfinite(s) || s < 0.0f) return 0u;
    const float c = std::min(s, 65504.0f);
    const uint16_t h = ggml_fp32_to_fp16(c);
    // Keep non-negative finite half bits; map -0.0 to +0.0
    const uint16_t mag = (h & 0x8000u) ? 0u : h;
    return uint16_t(std::min<uint32_t>(uint32_t(mag) + 1u, 0x7C00u));
}

void cpu_ref_topk_u16(const std::vector<uint16_t>& scores_u16, int score_stride,
                      int top_blocks, int idx_block, const std::vector<int64_t>& row_pos,
                      int sel_cap, std::vector<int32_t>& out_ids, std::vector<int32_t>& out_cnt) {
    const int rows = int(row_pos.size());
    out_ids.assign(size_t(rows) * size_t(sel_cap), 0);
    out_cnt.assign(size_t(rows), 0);
    for (int r = 0; r < rows; ++r) {
        const int64_t p_val = row_pos[r];
        const int64_t total_tok = p_val + 1;
        const int n_blocks = int(total_tok / idx_block);
        const int tail = int(total_tok % idx_block);
        if (n_blocks <= top_blocks) {
            const int cnt = int(std::min<int64_t>(total_tok, sel_cap));
            out_cnt[r] = cnt;
            for (int i = 0; i < cnt; ++i) out_ids[size_t(r) * size_t(sel_cap) + size_t(i)] = i;
            continue;
        }
        const int nv = std::min(n_blocks, score_stride);
        std::vector<int> idx(static_cast<size_t>(nv), 0);
        std::iota(idx.begin(), idx.end(), 0);
        const uint16_t* row_s = scores_u16.data() + size_t(r) * size_t(score_stride);
        std::nth_element(idx.begin(), idx.begin() + top_blocks, idx.end(), [&](int a, int b) {
            if (row_s[a] != row_s[b]) return row_s[a] > row_s[b];
            return a < b;
        });
        idx.resize(size_t(top_blocks));
        std::sort(idx.begin(), idx.end());
        int w = 0;
        for (int b : idx) {
            for (int k = 0; k < idx_block && w < sel_cap; ++k) {
                out_ids[size_t(r) * size_t(sel_cap) + size_t(w++)] = b * idx_block + k;
            }
        }
        const int tail_base = n_blocks * idx_block;
        for (int k = 0; k < tail && w < sel_cap; ++k) {
            out_ids[size_t(r) * size_t(sel_cap) + size_t(w++)] = tail_base + k;
        }
        out_cnt[r] = w;
    }
}

int compare_sel(const std::vector<int32_t>& got_ids, const std::vector<int32_t>& got_cnt,
                const std::vector<int32_t>& ref_ids, const std::vector<int32_t>& ref_cnt,
                int rows, int sel_cap, const char* label) {
    for (int r = 0; r < rows; ++r) {
        if (got_cnt[r] != ref_cnt[r]) {
            std::printf("FAIL %s row %d: cnt got=%d ref=%d\n", label, r, got_cnt[r], ref_cnt[r]);
            return 1;
        }
        for (int j = 0; j < ref_cnt[r]; ++j) {
            const int32_t g = got_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
            const int32_t e = ref_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
            if (g != e) {
                std::printf("FAIL %s row %d idx %d: got=%d ref=%d\n", label, r, j, g, e);
                return 1;
            }
        }
    }
    return 0;
}

int test_policy_and_zero_alloc(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    md::release_qsa_topk_dp_scratch(s);
    md::release_qsa_topk_part_scratch(s);
    expect(md::q4_qsa_topk_dp_scratch_bytes() == 0, "initial dp scratch must be 0");
    expect(md::q4_qsa_topk_part_scratch_bytes() == 0, "initial part scratch must be 0");

    p::set_qsa_topk_decode_par_for_test(-1);
    p::set_qsa_merge_gate_q8_for_test(-1);
    p::q4_metal_qsa_score_simt_r_set_override(-1);
    p::set_qsa_decode_u16_for_test(-1);

    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib, bool a11 = false) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    const md::MetalHwTopo a9_verified_on[] = {
        make_topo(false, 16, 8, 16),
        make_topo(false, 16, 10, 16),
        make_topo(false, 16, 16, 24),
        make_topo(false, 16, 20, 48),  // Apple9 M4 Pro (apple9-base)
        make_topo(false, 15, 8, 24),   // Apple9 M3 8c 24 GiB
        make_topo(false, 15, 10, 24),  // Apple9 M3 10c 24 GiB
        make_topo(false, 15, 10, 16),  // Apple9 M3 16 GiB (apple9-stream-base)
        make_topo(false, 15, 14, 18),  // Apple9 M3 Pro 14c (apple9-stream-base)
        make_topo(false, 15, 40, 128), // Apple9 M3 Max (apple9-base)
    };
    const md::MetalHwTopo a9_unmeasured[] = {
        make_topo(false, 15, 7, 24),         // M3 < 8 cores
        make_topo(false, 14, 10, 24),        // M2 24 GiB (gen == 14)
        make_topo(false, 13, 32, 64),        // M1 Max (gen == 13)
        make_topo(false, 16, 7, 16),         // M4 < 8 cores
        make_topo(false, 16, 10, 16, true),  // is_apple11=true
    };
    const md::MetalHwTopo a10_tiers[] = {
        make_topo(true, 17, 10, 16),         // Apple10 Stream Base (apple10-stream-base)
        make_topo(true, 17, 20, 48),         // Apple10 48 GiB (baseline)
        make_topo(true, 17, 20, 64),         // Apple10 Pro (apple10-64g+)
        make_topo(true, 17, 40, 64),         // Apple10 Max (apple10-base-64g+)
        make_topo(true, 17, 64, 256),        // Apple10 Ultra (apple10-ultra-96g+)
        make_topo(true, 18, 20, 64, true),   // Apple11 (baseline)
    };

    // apple10_mode: 0 = OFF on all Apple10, 1 = ON on Apple10 gen17 when m5_decode=1,
    //               2 = ON on Layer 1/2 Apple10 tiers (metal_tier_defaults(t, true).qsa_topk_decode_par).
    auto check_a9_verified_policy = [&](const char* env_name, auto set_ov, auto fn, int apple10_mode) {
        const bool env_unset = (md::parse_optional_bool_env(env_name) < 0);
        const bool m5_unset = (md::parse_optional_bool_env("STRATA_METAL_M5_DECODE") < 0);
        set_ov(-1);
        md::set_m5_decode_for_test(-1);
        if (env_unset && (apple10_mode != 1 || m5_unset)) {
            md::set_metal_autotune_override_for_test(1);
            for (const auto& t : a9_verified_on) {
                md::set_hw_topo_override_for_test(&t);
                if (!fn()) {
                    std::printf("FAIL policy %s: expected ON on Apple9 base (gen=%d c=%d ram=%lluG)\n",
                                env_name, t.gpu_gen, t.gpu_cores,
                                static_cast<unsigned long long>(t.host_ram_bytes >> 30));
                    ++bad;
                }
            }
            for (const auto& t : a9_unmeasured) {
                md::set_hw_topo_override_for_test(&t);
                if (fn()) {
                    std::printf("FAIL policy %s: expected OFF on excluded non-Apple9 (gen=%d c=%d ram=%lluG)\n",
                                env_name, t.gpu_gen, t.gpu_cores,
                                static_cast<unsigned long long>(t.host_ram_bytes >> 30));
                    ++bad;
                }
            }
            for (const auto& t : a10_tiers) {
                md::set_hw_topo_override_for_test(&t);
                const bool want_a10 = (apple10_mode == 1 && md::is_apple10_gen17(t)) ||
                                      (apple10_mode == 2 && md::metal_tier_defaults(t, true).qsa_topk_decode_par);
                if (fn() != want_a10) {
                    std::printf("FAIL policy %s: expected %s on Apple10/11 (gen=%d c=%d ram=%lluG)\n",
                                env_name, want_a10 ? "ON" : "OFF", t.gpu_gen, t.gpu_cores,
                                static_cast<unsigned long long>(t.host_ram_bytes >> 30));
                    ++bad;
                }
            }
            if (apple10_mode == 1) {
                md::set_hw_topo_override_for_test(&a10_tiers[2]);
                md::set_m5_decode_for_test(0);
                if (fn()) {
                    std::printf("FAIL policy %s: expected OFF on Apple10 when m5_decode=0\n", env_name);
                    ++bad;
                }
                md::set_m5_decode_for_test(-1);
            }
            md::set_metal_autotune_override_for_test(0);
            for (const auto& t : {a9_verified_on[1], a9_verified_on[4]}) {
                md::set_hw_topo_override_for_test(&t);
                if (fn()) {
                    std::printf("FAIL policy %s: expected OFF when autotune=0 (gen=%d ram=%lluG)\n",
                                env_name, t.gpu_gen,
                                static_cast<unsigned long long>(t.host_ram_bytes >> 30));
                    ++bad;
                }
            }
        }
        md::set_metal_autotune_override_for_test(1);
        set_ov(0);
        for (const auto& t : {a9_verified_on[1], a9_verified_on[4]}) {
            md::set_hw_topo_override_for_test(&t);
            if (fn()) {
                std::printf("FAIL policy %s: override=0 must disable (gen=%d ram=%lluG)\n",
                            env_name, t.gpu_gen,
                            static_cast<unsigned long long>(t.host_ram_bytes >> 30));
                ++bad;
            }
        }
        md::set_hw_topo_override_for_test(&a9_unmeasured[0]);
        set_ov(1);
        if (!fn()) {
            std::printf("FAIL policy %s: override=1 must enable\n", env_name);
            ++bad;
        }
        g::metal::set_optimize(false);
        if (fn()) {
            std::printf("FAIL policy %s: optimize=false must disable\n", env_name);
            ++bad;
        }
        g::metal::set_optimize(true);

        set_ov(-1);
        md::set_m5_decode_for_test(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    };

    check_a9_verified_policy("STRATA_METAL_QSA_TOPK_DECODE_PAR",
                             p::set_qsa_topk_decode_par_for_test,
                             p::q4_metal_qsa_topk_decode_par_enabled,
                             /*apple10_mode=*/2);
    check_a9_verified_policy("STRATA_METAL_QSA_MERGE_GATE_Q8",
                             p::set_qsa_merge_gate_q8_for_test,
                             p::q4_metal_qsa_merge_gate_q8_enabled,
                             /*apple10_mode=*/1);
    check_a9_verified_policy("STRATA_METAL_QSA_SCORE_SIMT_R",
                             p::q4_metal_qsa_score_simt_r_set_override,
                             p::q4_metal_qsa_score_simt_r_enabled,
                             /*apple10_mode=*/0);

    const auto td = md::metal_tier_defaults_now();
    if (!std::getenv("STRATA_METAL_QSA_TOPK_DECODE_PAR")) {
        expect(p::q4_metal_qsa_topk_decode_par_enabled() == (g::metal::optimize() && td.qsa_topk_decode_par),
               "QSA_TOPK_DECODE_PAR default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_DECODE_U16")) {
        expect(p::q4_metal_qsa_decode_u16_enabled() == (is_a10 && g::metal::optimize() && td.qsa_decode_u16),
               "QSA_DECODE_U16 default must match tier default");
    }
    md::set_metal_autotune_override_for_test(0);
    if (!std::getenv("STRATA_METAL_QSA_TOPK_DECODE_PAR")) {
        expect(!p::q4_metal_qsa_topk_decode_par_enabled(), "QSA_TOPK_DECODE_PAR autotune=0 must roll back to OFF");
    }
    if (!std::getenv("STRATA_METAL_QSA_DECODE_U16")) {
        expect(!p::q4_metal_qsa_decode_u16_enabled(), "QSA_DECODE_U16 autotune=0 must roll back to OFF");
    }
    md::set_metal_autotune_override_for_test(-1);

    // Zero-alloc check: prewarm when disabled must allocate 0 bytes
    p::set_qsa_topk_decode_par_for_test(0);
    p::q4_metal_qsa_topk_dp_prewarm(s);
    expect(md::q4_qsa_topk_dp_scratch_bytes() == 0, "prewarm when disabled must allocate 0 bytes");

    p::set_qsa_topk_decode_par_for_test(1);
    // Zero-alloc check: <= 4096 and <= 16384 blocks (including wide rows=17/32/64) must allocate 0 DP scratch bytes
    for (int stride : {4096, 8192, 16384}) {
        const int rows = (stride == 4096) ? 4 : 64;
        const int top_blocks = 64, idx_block = 4;
        const int sel_cap = top_blocks * idx_block + idx_block;
        std::vector<float> h_s(size_t(rows) * size_t(stride), 0.25f);
        Buffer d_s(h_s);
        Buffer d_ids(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(rows) * sizeof(int32_t));
        p::q4_qsa_topk(d_s.as<float>(), stride, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       top_blocks, idx_block, int64_t(stride) * idx_block - rows - 1, rows, s);
        ck(g::stream_synchronize(s));
        expect(md::q4_qsa_topk_dp_scratch_bytes() == 0, "dp scratch must remain 0 for stride <= 16384");
    }

    // QSA_DECODE_U16 policy & negative guards (including unified q4_qsa_decode_u16_supported pre-check)
    p::set_qsa_decode_u16_for_test(1);
    if (!is_a10) {
        expect(!p::q4_metal_qsa_decode_u16_enabled(), "non-Apple10: QSA_DECODE_U16 must stay OFF");
    } else {
        expect(p::q4_qsa_decode_u16_supported(32768, 32768, 4, 128, 4, 512, 4),
               "Apple10: q4_qsa_decode_u16_supported valid 32K shape must return true");
    }
    // max_blocks <= 16384 and oversized n_parts / max_cand must be rejected upfront on ALL chips
    expect(!p::q4_qsa_decode_u16_supported(16384, 16384, 4, 128, 4, 64, 1),
           "decode_u16_supported max_blocks=16384 must return false");
    expect(!p::q4_qsa_decode_u16_supported(65544, 65544, 4, 128, 4, 1024, 4),
           "decode_u16_supported n_parts=17*top_blocks=1024 > 16384 must return false");
    expect(!p::q4_qsa_decode_u16_supported(262152, 262152, 4, 128, 4, 64, 4),
           "decode_u16_supported n_parts=65 > 64 must return false");
    expect(!p::q4_qsa_decode_u16_supported(32768, 32768, 4, 128, 4, 512, 17),
           "decode_u16_supported rows=17 must return false");
    expect(!p::q4_qsa_decode_u16_supported(32768, 32768, 2, 128, 4, 512, 4),
           "decode_u16_supported idx_heads=2 must return false");
    expect(!p::q4_qsa_score_decode_u16(nullptr, nullptr, nullptr, 16384, 16384, 4, 128, 4, 65535, 1, s),
           "score_decode_u16 max_blocks=16384 must return false");
    expect(!p::q4_qsa_topk_decode_u16(nullptr, 16384, nullptr, 260, nullptr, 64, 4, 65535, 1, s),
           "topk_decode_u16 score_stride=16384 must return false");
    // Raw U16 TopK shape rejections must also return false with 0 scratch on BOTH Apple9 and Apple10
    {
        Buffer dummy_u16(64), dummy_ids(64), dummy_cnt(64);
        expect(!md::q4_qsa_decode_u16_topk_raw(dummy_u16.as<uint16_t>(), 65544, dummy_ids.as<int32_t>(), 4100,
                                               dummy_cnt.as<int32_t>(), 1024, 4, 262175, 1, s, nullptr, false),
               "raw u16_topk n_parts=17*1024 > 16384 must return false");
        expect(!md::q4_qsa_decode_u16_topk_raw(dummy_u16.as<uint16_t>(), 262152, dummy_ids.as<int32_t>(), 260,
                                               dummy_cnt.as<int32_t>(), 64, 4, 1048607, 1, s, nullptr, false),
               "raw u16_topk n_parts=65 > 64 must return false");
    }
    expect(md::q4_qsa_topk_part_scratch_bytes() == 0, "part scratch must stay 0 after negative guards");

    p::set_qsa_topk_decode_par_for_test(-1);
    p::set_qsa_decode_u16_for_test(-1);
    std::printf("policy_and_zero_alloc: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_topk_decode_par_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int idx_block = 4;
    struct Case { int stride; int rows; int top_b; bool per_row; int pat; };
    const Case cases[] = {
        // 1-dispatch bitset (4097..16384, rows up to 256 with 0 B scratch)
        {4097,  1,   64, false, 0},
        {4097,  8,  512, false, 1},  // ties
        {8192,  4, 1024, true,  0},
        {8192,  17, 512, true,  0},  // rows=17 wide fast path
        {8192,  32, 512, true,  1},  // rows=32 ties
        {8192,  64, 512, false, 0},  // rows=64 fast path
        {16384, 16, 512, false, 2},  // NaN / -inf mix
        {16384, 4,  512, true,  3},  // edge: n_blocks == 0 and <= top_blocks
        {16384, 17, 512, true,  2},  // rows=17 NaN / -inf mix
        {16384, 32, 512, true,  0},  // rows=32 fast path
        {16384, 64, 512, true,  1},  // rows=64 ties
        // 2-stage hist+select (>16384, rows up to 64 with 512 KiB scratch)
        {16385, 1,   64, false, 0},
        {16385, 8,  512, true,  1},  // ties + non-4-aligned
        {32768, 4, 1024, false, 2},  // NaN / -inf mix
        {32768, 17, 512, true,  0},  // rows=17 2-stage
        {32768, 32, 512, true,  1},  // rows=32 2-stage ties
        {32768, 64, 512, true,  2},  // rows=64 2-stage NaN / -inf + mixed short/long
        {66250, 1,  512, false, 0},  // 256K scale non-4-aligned
        {66250, 8,  512, false, 1},  // 256K scale ties
        {66250, 4,  512, true,  3},  // 256K scale mixed short/long per_row_at
    };

    for (const auto& c : cases) {
        const int sel_cap = c.top_b * idx_block + idx_block;
        std::vector<float> h_s(size_t(c.rows) * size_t(c.stride));
        std::uniform_real_distribution<float> dist(-2.0f, 12.0f);
        for (int r = 0; r < c.rows; ++r) {
            float* rp = h_s.data() + size_t(r) * size_t(c.stride);
            for (int b = 0; b < c.stride; ++b) {
                if (c.pat == 1) {
                    // Heavy quantized ties across buckets
                    rp[b] = float((b * 17 + r * 31) % 23) * 0.5f;
                } else if (c.pat == 2 && (b % 29 == 0)) {
                    rp[b] = (b % 58 == 0) ? -std::numeric_limits<float>::infinity()
                                          : std::numeric_limits<float>::quiet_NaN();
                } else {
                    rp[b] = dist(rng);
                }
            }
        }
        Buffer d_s(h_s);
        Buffer d_ids_ref(size_t(c.rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_ref(size_t(c.rows) * sizeof(int32_t));
        Buffer d_ids_got(size_t(c.rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_got(size_t(c.rows) * sizeof(int32_t));

        std::vector<long long> h_at;
        Buffer d_at(std::max<size_t>(64, size_t(c.rows) * 2u * sizeof(long long)));
        const int64_t pos_fixed = int64_t(c.stride) * idx_block - c.rows - 1;
        if (c.per_row) {
            h_at.resize(size_t(c.rows) * 2u, 0);
            for (int r = 0; r < c.rows; ++r) {
                if (c.pat == 3 && r == 0) h_at[size_t(r) * 2u] = 2;  // 0 complete blocks, 3 tail tokens
                else if (c.pat == 3 && r == 1) h_at[size_t(r) * 2u] = int64_t(c.top_b - 1) * idx_block + 1;
                else h_at[size_t(r) * 2u] = int64_t(c.stride - (r % 5)) * idx_block - 1;
            }
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));
        }

        // Baseline (decode_par = 0)
        p::set_qsa_topk_decode_par_for_test(0);
        if (c.per_row) {
            p::q4_qsa_topk_seqs_metal(d_s.as<float>(), c.stride, d_ids_ref.as<int32_t>(), sel_cap,
                                      d_cnt_ref.as<int32_t>(), c.top_b, idx_block, d_at.as<long long>(), c.rows, s);
        } else {
            p::q4_qsa_topk(d_s.as<float>(), c.stride, d_ids_ref.as<int32_t>(), sel_cap,
                           d_cnt_ref.as<int32_t>(), c.top_b, idx_block, pos_fixed, c.rows, s);
        }

        // Parallel (decode_par = 1)
        p::set_qsa_topk_decode_par_for_test(1);
        if (c.per_row) {
            p::q4_qsa_topk_seqs_metal(d_s.as<float>(), c.stride, d_ids_got.as<int32_t>(), sel_cap,
                                      d_cnt_got.as<int32_t>(), c.top_b, idx_block, d_at.as<long long>(), c.rows, s);
        } else {
            p::q4_qsa_topk(d_s.as<float>(), c.stride, d_ids_got.as<int32_t>(), sel_cap,
                           d_cnt_got.as<int32_t>(), c.top_b, idx_block, pos_fixed, c.rows, s);
        }
        ck(g::stream_synchronize(s));

        char lbl[128];
        std::snprintf(lbl, sizeof lbl, "dp_topk(stride=%d,M=%d,K=%d,per=%d,pat=%d)",
                      c.stride, c.rows, c.top_b, int(c.per_row), c.pat);
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(c.rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(c.rows)),
                           d_ids_ref.read<int32_t>(size_t(c.rows) * size_t(sel_cap)),
                           d_cnt_ref.read<int32_t>(size_t(c.rows)),
                           c.rows, sel_cap, lbl);

        // Consecutive replay with a distinct score matrix for wide rows (17/32/64) to prove
        // g_hist stays cleanly zeroed across calls with zero stale bin bleed.
        if (c.rows >= 17) {
            for (int r = 0; r < c.rows; ++r) {
                float* rp = h_s.data() + size_t(r) * size_t(c.stride);
                for (int b = 0; b < c.stride; ++b) {
                    rp[b] = dist(rng);
                }
            }
            d_s.put(h_s.data(), h_s.size() * sizeof(float));
            p::set_qsa_topk_decode_par_for_test(0);
            if (c.per_row) {
                p::q4_qsa_topk_seqs_metal(d_s.as<float>(), c.stride, d_ids_ref.as<int32_t>(), sel_cap,
                                          d_cnt_ref.as<int32_t>(), c.top_b, idx_block, d_at.as<long long>(), c.rows, s);
            } else {
                p::q4_qsa_topk(d_s.as<float>(), c.stride, d_ids_ref.as<int32_t>(), sel_cap,
                               d_cnt_ref.as<int32_t>(), c.top_b, idx_block, pos_fixed, c.rows, s);
            }
            p::set_qsa_topk_decode_par_for_test(1);
            if (c.per_row) {
                p::q4_qsa_topk_seqs_metal(d_s.as<float>(), c.stride, d_ids_got.as<int32_t>(), sel_cap,
                                          d_cnt_got.as<int32_t>(), c.top_b, idx_block, d_at.as<long long>(), c.rows, s);
            } else {
                p::q4_qsa_topk(d_s.as<float>(), c.stride, d_ids_got.as<int32_t>(), sel_cap,
                               d_cnt_got.as<int32_t>(), c.top_b, idx_block, pos_fixed, c.rows, s);
            }
            ck(g::stream_synchronize(s));
            std::snprintf(lbl, sizeof lbl, "dp_topk_replay2(stride=%d,M=%d,K=%d,per=%d)",
                          c.stride, c.rows, c.top_b, int(c.per_row));
            bad += compare_sel(d_ids_got.read<int32_t>(size_t(c.rows) * size_t(sel_cap)),
                               d_cnt_got.read<int32_t>(size_t(c.rows)),
                               d_ids_ref.read<int32_t>(size_t(c.rows) * size_t(sel_cap)),
                               d_cnt_ref.read<int32_t>(size_t(c.rows)),
                               c.rows, sel_cap, lbl);
        }
    }

    // Verify eager 2-stage DP scratch frees cleanly to 0 bytes BEFORE any ICB graph captures it
    if (md::q4_qsa_topk_dp_scratch_bytes() == 0) {
        std::printf("FAIL dp_scratch_alloc: expected non-zero scratch after >16384 eager runs\n");
        ++bad;
    }
    md::release_qsa_topk_dp_scratch(s);
    if (md::q4_qsa_topk_dp_scratch_bytes() != 0) {
        std::printf("FAIL dp_scratch_release(pre-capture): bytes=%zu\n", md::q4_qsa_topk_dp_scratch_bytes());
        ++bad;
    }

    // Verify q4_metal_qsa_topk_dp_prewarm(stream) + 256K (score_stride=65536) Metal ICB Graph capture
    // captures the 2-stage DP path directly WITHOUT any prior eager q4_qsa_topk call or fallback to large_2pass.
    {
        const int stride = 65536, rows = 4, top_b = 512, sel_cap = top_b * idx_block + idx_block;
        std::vector<float> h_s(size_t(rows) * size_t(stride));
        std::uniform_real_distribution<float> dist(-1.0f, 10.0f);
        for (float& v : h_s) v = dist(rng);
        Buffer d_s(h_s);
        Buffer d_at(2u * sizeof(long long));
        Buffer d_ids_got(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_got(size_t(rows) * sizeof(int32_t));
        Buffer d_ids_ref(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_ref(size_t(rows) * sizeof(int32_t));

        p::set_qsa_topk_decode_par_for_test(1);
        p::q4_metal_qsa_topk_dp_prewarm(s);
        if (md::q4_qsa_topk_dp_scratch_bytes() != 524288u) {
            std::printf("FAIL dp_prewarm_256k: expected 524288 scratch bytes, got %zu\n",
                        md::q4_qsa_topk_dp_scratch_bytes());
            ++bad;
        }
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_topk(d_s.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                       d_cnt_got.as<int32_t>(), top_b, idx_block, 0, rows, s, d_at.as<long long>());
        ck(g::end_capture(s, &graph));
        // If capture fell back to large_2pass, captured_in_graph would still be false and release() would free to 0.
        md::release_qsa_topk_dp_scratch(s);
        if (md::q4_qsa_topk_dp_scratch_bytes() != 524288u) {
            std::printf("FAIL dp_prewarm_256k: ICB capture fell back to large_2pass (scratch=%zu)\n",
                        md::q4_qsa_topk_dp_scratch_bytes());
            ++bad;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        const int64_t pos_iters[3] = {
            int64_t(stride - 500) * idx_block + 1,
            int64_t(stride - 4) * idx_block + 3,
            int64_t(top_b - 5) * idx_block + 2,
        };
        for (int it = 0; it < 3; ++it) {
            const long long at_val[2] = {pos_iters[it], 0};
            d_at.put(at_val, sizeof(at_val));
            ck(g::graph_launch(exec, s));
            p::set_qsa_topk_decode_par_for_test(0);
            p::q4_qsa_topk(d_s.as<float>(), stride, d_ids_ref.as<int32_t>(), sel_cap,
                           d_cnt_ref.as<int32_t>(), top_b, idx_block, 0, rows, s, d_at.as<long long>());
            p::set_qsa_topk_decode_par_for_test(1);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "dp_topk_prewarm_256k_graph(it=%d)", it);
            bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt_got.read<int32_t>(size_t(rows)),
                               d_ids_ref.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt_ref.read<int32_t>(size_t(rows)),
                               rows, sel_cap, lbl);
        }
        ck(g::graph_exec_destroy(exec));
    }

    // Metal ICB Graph capture + 3x replay for both 1-dispatch (8192) and 2-stage (32768)
    for (int stride : {8192, 32768}) {
        const int rows = 4, top_b = 512, sel_cap = top_b * idx_block + idx_block;
        std::vector<float> h_s(size_t(rows) * size_t(stride));
        std::uniform_real_distribution<float> dist(-1.0f, 10.0f);
        for (float& v : h_s) v = dist(rng);
        Buffer d_s(h_s);
        Buffer d_at(2u * sizeof(long long));
        Buffer d_ids_got(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_got(size_t(rows) * sizeof(int32_t));
        Buffer d_ids_ref(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_ref(size_t(rows) * sizeof(int32_t));

        p::set_qsa_topk_decode_par_for_test(1);
        if (stride > 16384) {
            p::q4_metal_qsa_topk_dp_prewarm(s);
        }
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_topk(d_s.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                       d_cnt_got.as<int32_t>(), top_b, idx_block, 0, rows, s, d_at.as<long long>());
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        const int64_t pos_iters[3] = {
            int64_t(stride - 500) * idx_block + 1,
            int64_t(stride - 10) * idx_block + 3,
            int64_t(top_b - 5) * idx_block + 2,
        };
        for (int it = 0; it < 3; ++it) {
            const long long at_val[2] = {pos_iters[it], 0};
            d_at.put(at_val, sizeof(at_val));
            ck(g::graph_launch(exec, s));
            p::set_qsa_topk_decode_par_for_test(0);
            p::q4_qsa_topk(d_s.as<float>(), stride, d_ids_ref.as<int32_t>(), sel_cap,
                           d_cnt_ref.as<int32_t>(), top_b, idx_block, 0, rows, s, d_at.as<long long>());
            p::set_qsa_topk_decode_par_for_test(1);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "dp_topk_graph(stride=%d,it=%d)", stride, it);
            bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt_got.read<int32_t>(size_t(rows)),
                               d_ids_ref.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt_ref.read<int32_t>(size_t(rows)),
                               rows, sel_cap, lbl);
        }
        ck(g::graph_exec_destroy(exec));
    }

    p::set_qsa_topk_decode_par_for_test(-1);
    // Capture-safety check: once scratch is captured in a Metal ICB, release() must retain it safely.
    md::release_qsa_topk_dp_scratch(s);
    if (md::q4_qsa_topk_dp_scratch_bytes() == 0) {
        std::printf("FAIL dp_scratch_capture_safety: captured buffer was freed\n");
        ++bad;
    }
    std::printf("topk_decode_par_parity (4097..66250 + ICB + release): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_u16_topk_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int idx_block = 4;
    struct Case { int stride; int rows; int top_b; bool per_row; int pat; };
    const Case cases[] = {
        {16392, 1,   64, false, 0},
        {16392, 4,  512, false, 1},  // ties
        {32768, 8, 1024, false, 0},
        {32768, 4,  512, true,  2},  // edge: 0 blocks + <= top_b + long
        {66256, 1,  512, false, 0},  // 256K scale
        {66256, 8,  512, false, 1},  // 256K scale ties
        {66256, 16, 512, false, 0},  // 16 rows
    };

    for (const auto& c : cases) {
        const int sel_cap = c.top_b * idx_block + idx_block;
        std::vector<uint16_t> h_u16(size_t(c.rows) * size_t(c.stride), 0u);
        std::uniform_real_distribution<float> dist(-0.5f, 32.0f);
        for (int r = 0; r < c.rows; ++r) {
            uint16_t* rp = h_u16.data() + size_t(r) * size_t(c.stride);
            for (int b = 0; b < c.stride; ++b) {
                if (c.pat == 1) {
                    rp[b] = encode_u16_ref(float((b * 13 + r * 7) % 19) * 0.5f);
                } else {
                    rp[b] = encode_u16_ref(dist(rng));
                }
            }
        }
        std::vector<int64_t> row_pos(size_t(c.rows));
        std::vector<long long> h_at(size_t(c.rows) * 2u, 0);
        const int64_t pos0 = int64_t(c.stride - 10) * idx_block + 2;
        for (int r = 0; r < c.rows; ++r) {
            if (!c.per_row) {
                row_pos[r] = pos0 + r;
            } else if (c.pat == 2 && r == 0) {
                row_pos[r] = 1;  // 0 blocks, 2 tail tokens
            } else if (c.pat == 2 && r == 1) {
                row_pos[r] = int64_t(c.top_b - 2) * idx_block + 3;
            } else {
                row_pos[r] = int64_t(c.stride - 1 - r) * idx_block + 2;
            }
            h_at[size_t(r) * 2u] = row_pos[r];
        }

        Buffer d_u16(h_u16.size() * sizeof(uint16_t));
        d_u16.put(h_u16.data(), h_u16.size() * sizeof(uint16_t));
        Buffer d_at(h_at.size() * sizeof(long long));
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));
        Buffer d_ids(size_t(c.rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(c.rows) * sizeof(int32_t));
        ck(g::memset_device(d_ids.ptr, 0xFF, size_t(c.rows) * size_t(sel_cap) * sizeof(int32_t)));
        ck(g::memset_device(d_cnt.ptr, 0xFF, size_t(c.rows) * sizeof(int32_t)));

        const bool ok = md::q4_qsa_decode_u16_topk_raw(
            d_u16.as<uint16_t>(), c.stride, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            c.top_b, idx_block, pos0, c.rows, s, c.per_row ? d_at.as<long long>() : nullptr, c.per_row);
        if (!ok) {
            std::printf("FAIL u16_topk launch (stride=%d M=%d K=%d)\n", c.stride, c.rows, c.top_b);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));

        std::vector<int32_t> ref_ids, ref_cnt;
        cpu_ref_topk_u16(h_u16, c.stride, c.top_b, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);

        char lbl[128];
        std::snprintf(lbl, sizeof lbl, "u16_topk(stride=%d,M=%d,K=%d,per=%d,pat=%d)",
                      c.stride, c.rows, c.top_b, int(c.per_row), c.pat);
        bad += compare_sel(d_ids.read<int32_t>(size_t(c.rows) * size_t(sel_cap)),
                           d_cnt.read<int32_t>(size_t(c.rows)),
                           ref_ids, ref_cnt, c.rows, sel_cap, lbl);
    }

    // Verify eager U16 partition scratch frees cleanly to 0 bytes BEFORE any ICB graph captures it
    if (md::q4_qsa_topk_part_scratch_bytes() == 0) {
        std::printf("FAIL part_scratch_alloc: expected non-zero scratch after >16384 eager runs\n");
        ++bad;
    }
    md::release_qsa_topk_part_scratch(s);
    if (md::q4_qsa_topk_part_scratch_bytes() != 0) {
        std::printf("FAIL part_scratch_release(pre-capture): bytes=%zu\n", md::q4_qsa_topk_part_scratch_bytes());
        ++bad;
    }

    // Metal ICB Graph capture + 3x replay for U16 TopK
    {
        const int stride = 32768, rows = 4, top_b = 512, sel_cap = top_b * idx_block + idx_block;
        std::vector<uint16_t> h_u16(size_t(rows) * size_t(stride));
        std::uniform_real_distribution<float> dist(0.0f, 20.0f);
        for (uint16_t& v : h_u16) v = encode_u16_ref(dist(rng));
        Buffer d_u16(h_u16.size() * sizeof(uint16_t));
        d_u16.put(h_u16.data(), h_u16.size() * sizeof(uint16_t));
        Buffer d_at(2u * sizeof(long long));
        Buffer d_ids(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(rows) * sizeof(int32_t));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool ok = md::q4_qsa_decode_u16_topk_raw(
            d_u16.as<uint16_t>(), stride, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            top_b, idx_block, 0, rows, s, d_at.as<long long>(), false);
        ck(g::end_capture(s, &graph));
        if (!ok || !graph) {
            std::printf("FAIL u16_topk_graph: capture failed\n");
            return bad + 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        const int64_t pos_iters[3] = {
            int64_t(stride - 200) * idx_block + 1,
            int64_t(stride - 16) * idx_block + 3,
            int64_t(top_b - 10) * idx_block + 2,
        };
        for (int it = 0; it < 3; ++it) {
            const long long at_val[2] = {pos_iters[it], 0};
            d_at.put(at_val, sizeof(at_val));
            ck(g::graph_launch(exec, s));
            ck(g::stream_synchronize(s));
            std::vector<int64_t> rp(static_cast<size_t>(rows), 0);
            for (int r = 0; r < rows; ++r) rp[r] = pos_iters[it] + r;
            std::vector<int32_t> ref_ids, ref_cnt;
            cpu_ref_topk_u16(h_u16, stride, top_b, idx_block, rp, sel_cap, ref_ids, ref_cnt);
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "u16_topk_graph_it%d", it);
            bad += compare_sel(d_ids.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt.read<int32_t>(size_t(rows)),
                               ref_ids, ref_cnt, rows, sel_cap, lbl);
        }
        ck(g::graph_exec_destroy(exec));
    }

    // Capture-safety check: once scratch is captured in a Metal ICB, release() must retain it safely.
    md::release_qsa_topk_part_scratch(s);
    if (md::q4_qsa_topk_part_scratch_bytes() == 0) {
        std::printf("FAIL part_scratch_capture_safety: captured buffer was freed\n");
        ++bad;
    }
    std::printf("u16_topk_parity (part_4096_v2 + merge_v2 + ICB + release): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_stacking_and_u16_score(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4;
    const int max_blocks = 16448;  // > 16384 and multiple of 8 for both QSA_TOPK_DECODE_PAR & QSA_DECODE_U16
    const int score_stride = max_blocks;
    const int top_blocks = 64;
    const int sel_cap = top_blocks * idx_block + idx_block;
    const int rows = 4;
    const int n_head = 16, n_kv = 2, dim = 256;
    const int d_inner = n_head * dim;
    const float scale = 1.0f / std::sqrt(float(dim));
    const int ring = 512;  // wrap selected cell ids into a compact 512-row NVFP4 ring

    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> h_idx_q(size_t(rows) * size_t(idx_heads) * size_t(idx_dim));
    for (float& v : h_idx_q) v = dist(rng);
    std::vector<uint16_t> h_idx_pool(size_t(max_blocks) * size_t(idx_dim));
    for (size_t i = 0; i < h_idx_pool.size(); ++i) h_idx_pool[i] = ggml_fp32_to_fp16(dist(rng));

    // Build NVFP4 K/V ring [ring, n_kv, dim]
    const size_t hb = p::kv_nvfp4_bytes_per_head(dim);
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    std::vector<uint8_t> h_k_nv4(size_t(ring) * rb, 0u);
    std::vector<uint8_t> h_v_nv4(size_t(ring) * rb, 0u);
    std::vector<float> tmp_head(static_cast<size_t>(dim), 0.0f);
    for (int r = 0; r < ring; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < dim; ++d) tmp_head[d] = dist(rng);
            p::kv_nvfp4_quantize_head_host(tmp_head.data(), dim, h_k_nv4.data() + size_t(r) * rb + size_t(h) * hb);
            for (int d = 0; d < dim; ++d) tmp_head[d] = dist(rng);
            p::kv_nvfp4_quantize_head_host(tmp_head.data(), dim, h_v_nv4.data() + size_t(r) * rb + size_t(h) * hb);
        }
    }

    std::vector<float> h_q(size_t(rows) * size_t(d_inner));
    std::vector<float> h_qg(size_t(rows) * size_t(2 * d_inner));
    for (float& v : h_q) v = dist(rng);
    for (float& v : h_qg) v = dist(rng) * 2.0f;

    Buffer d_idx_q(h_idx_q);
    Buffer d_idx_pool(h_idx_pool.size() * sizeof(uint16_t));
    d_idx_pool.put(h_idx_pool.data(), h_idx_pool.size() * sizeof(uint16_t));
    Buffer d_k_nv4(h_k_nv4.size());
    d_k_nv4.put(h_k_nv4.data(), h_k_nv4.size());
    Buffer d_v_nv4(h_v_nv4.size());
    d_v_nv4.put(h_v_nv4.data(), h_v_nv4.size());
    Buffer d_q(h_q), d_qg(h_qg);

    const size_t part_floats = size_t(rows) * size_t(n_head) * 32u * size_t(dim + 2);
    Buffer d_score_f32(size_t(rows) * size_t(score_stride) * sizeof(float));
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_ids_base(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
    Buffer d_cnt_base(size_t(rows) * sizeof(int32_t));
    Buffer d_ids_par(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
    Buffer d_cnt_par(size_t(rows) * sizeof(int32_t));
    Buffer d_out_base(size_t(rows) * size_t(d_inner) * sizeof(float));
    Buffer d_out_par(size_t(rows) * size_t(d_inner) * sizeof(float));
    const size_t q8_b = size_t(rows) * size_t(d_inner >> 5) * 36u;
    Buffer d_q8_base(q8_b);
    Buffer d_q8_par(q8_b);

    const int64_t pos = int64_t(max_blocks - 10) * idx_block + 2;

    // 1) Stock baseline: q4_qsa_score_f16 -> q4_qsa_topk(DP=0) -> q4_qsa_attend_nvfp4 + gated_try
    p::set_qsa_topk_decode_par_for_test(0);
    p::q4_qsa_score_f16(d_idx_q.as<float>(), d_idx_pool.as<uint16_t>(), d_score_f32.as<float>(),
                        score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
    p::q4_qsa_topk(d_score_f32.as<float>(), score_stride, d_ids_base.as<int32_t>(), sel_cap,
                   d_cnt_base.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
    p::q4_qsa_attend_nvfp4(d_q.as<float>(), d_k_nv4.as<uint8_t>(), d_v_nv4.as<uint8_t>(),
                           d_ids_base.as<int32_t>(), sel_cap, d_cnt_base.as<int32_t>(),
                           d_out_base.as<float>(), d_part.as<float>(), part_floats,
                           dim, n_head, n_kv, rows, scale, ring, s);
    const bool g_base = p::q4_qsa_attend_nvfp4_gated_try(
        d_q.as<float>(), d_k_nv4.as<uint8_t>(), d_v_nv4.as<uint8_t>(),
        d_ids_base.as<int32_t>(), sel_cap, d_cnt_base.as<int32_t>(),
        d_out_base.as<float>(), d_qg.as<float>(), d_q8_base.ptr, d_part.as<float>(), part_floats,
        dim, n_head, n_kv, rows, scale, ring, s);

    // 2) QSA_TOPK_DECODE_PAR=1 + NVFP4
    p::set_qsa_topk_decode_par_for_test(1);
    p::q4_qsa_topk(d_score_f32.as<float>(), score_stride, d_ids_par.as<int32_t>(), sel_cap,
                   d_cnt_par.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
    p::q4_qsa_attend_nvfp4(d_q.as<float>(), d_k_nv4.as<uint8_t>(), d_v_nv4.as<uint8_t>(),
                           d_ids_par.as<int32_t>(), sel_cap, d_cnt_par.as<int32_t>(),
                           d_out_par.as<float>(), d_part.as<float>(), part_floats,
                           dim, n_head, n_kv, rows, scale, ring, s);
    const bool g_par = p::q4_qsa_attend_nvfp4_gated_try(
        d_q.as<float>(), d_k_nv4.as<uint8_t>(), d_v_nv4.as<uint8_t>(),
        d_ids_par.as<int32_t>(), sel_cap, d_cnt_par.as<int32_t>(),
        d_out_par.as<float>(), d_qg.as<float>(), d_q8_par.ptr, d_part.as<float>(), part_floats,
        dim, n_head, n_kv, rows, scale, ring, s);
    ck(g::stream_synchronize(s));
    p::set_qsa_topk_decode_par_for_test(-1);

    bad += compare_sel(d_ids_par.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                       d_cnt_par.read<int32_t>(size_t(rows)),
                       d_ids_base.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                       d_cnt_base.read<int32_t>(size_t(rows)),
                       rows, sel_cap, "nvfp4_stack_dp_sel");
    bad += compare(d_out_par.read<float>(size_t(rows) * size_t(d_inner)),
                   d_out_base.read<float>(size_t(rows) * size_t(d_inner)),
                   "nvfp4_stack_dp_out", 1e-6f);
    if (g_base != g_par) {
        std::printf("FAIL nvfp4_stack_dp_gated: g_base=%d g_par=%d\n", int(g_base), int(g_par));
        ++bad;
    } else if (g_base) {
        auto qb = d_q8_base.read<uint8_t>(q8_b);
        auto qp = d_q8_par.read<uint8_t>(q8_b);
        if (qb != qp) {
            std::printf("FAIL nvfp4_stack_dp_gated: Q8_1 bytes mismatch\n");
            ++bad;
        }
    }

    // 3) On Apple10: full U16 score -> U16 topk -> NVFP4 attend parity + ICB Graph replay
    p::set_qsa_decode_u16_for_test(1);
    if (is_a10 && p::q4_metal_qsa_decode_u16_enabled()) {
        Buffer d_score_u16(size_t(rows) * size_t(score_stride) * sizeof(uint16_t));
        Buffer d_ids_u16(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt_u16(size_t(rows) * sizeof(int32_t));
        Buffer d_out_u16(size_t(rows) * size_t(d_inner) * sizeof(float));

        const bool ok_s = p::q4_qsa_score_decode_u16(
            d_idx_q.as<float>(), d_idx_pool.as<uint16_t>(), d_score_u16.as<uint16_t>(),
            score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        const bool ok_t = p::q4_qsa_topk_decode_u16(
            d_score_u16.as<uint16_t>(), score_stride, d_ids_u16.as<int32_t>(), sel_cap,
            d_cnt_u16.as<int32_t>(), top_blocks, idx_block, pos, rows, s);
        p::q4_qsa_attend_nvfp4(d_q.as<float>(), d_k_nv4.as<uint8_t>(), d_v_nv4.as<uint8_t>(),
                               d_ids_u16.as<int32_t>(), sel_cap, d_cnt_u16.as<int32_t>(),
                               d_out_u16.as<float>(), d_part.as<float>(), part_floats,
                               dim, n_head, n_kv, rows, scale, ring, s);
        ck(g::stream_synchronize(s));
        if (!ok_s || !ok_t) {
            std::printf("FAIL apple10 u16 score/topk launch ok_s=%d ok_t=%d\n", int(ok_s), int(ok_t));
            ++bad;
        } else {
            // 3a) Direct U16 score verification against encode_u16_ref(d_score_f32)
            auto sc_u16_got = d_score_u16.read<uint16_t>(size_t(rows) * size_t(score_stride));
            auto sc_f32_ref = d_score_f32.read<float>(size_t(rows) * size_t(score_stride));
            int sc_bad = 0;
            for (int r = 0; r < rows; ++r) {
                const int nb = int((pos + r + 1) / idx_block);
                for (int b = 0; b < max_blocks; ++b) {
                    const size_t idx = size_t(r) * size_t(score_stride) + size_t(b);
                    const uint16_t got_u = sc_u16_got[idx];
                    if (b >= nb) {
                        if (got_u != 0u) {
                            if (sc_bad < 4) {
                                std::printf("FAIL apple10 u16 score mask r=%d b=%d got=%u (expected 0)\n",
                                            r, b, unsigned(got_u));
                            }
                            ++sc_bad;
                        }
                    } else {
                        const uint16_t ref_u = encode_u16_ref(sc_f32_ref[idx]);
                        const int ulp = std::abs(int(got_u) - int(ref_u));
                        const float got_f = (got_u > 0u) ? ggml_fp16_to_fp32(uint16_t(got_u - 1u)) : 0.0f;
                        const float ref_f = (ref_u > 0u) ? ggml_fp16_to_fp32(uint16_t(ref_u - 1u)) : 0.0f;
                        if (ulp > 4 && std::fabs(got_f - ref_f) > 2e-2f * (1.0f + std::fabs(ref_f))) {
                            if (sc_bad < 4) {
                                std::printf("FAIL apple10 u16 score val r=%d b=%d got=%u(%g) ref=%u(%g) ulp=%d\n",
                                            r, b, unsigned(got_u), got_f, unsigned(ref_u), ref_f, ulp);
                            }
                            ++sc_bad;
                        }
                    }
                }
            }
            if (sc_bad > 0) ++bad;

            // 3b) Verify high overlap (>= 95%) between FP16-quantized U16 top-K and FP32 top-K + NVFP4 attend parity
            auto ids_u16 = d_ids_u16.read<int32_t>(size_t(rows) * size_t(sel_cap));
            auto cnt_u16 = d_cnt_u16.read<int32_t>(size_t(rows));
            auto ids_b = d_ids_base.read<int32_t>(size_t(rows) * size_t(sel_cap));
            auto cnt_b = d_cnt_base.read<int32_t>(size_t(rows));
            for (int r = 0; r < rows; ++r) {
                if (cnt_u16[r] != cnt_b[r]) {
                    std::printf("FAIL apple10 u16 cnt mismatch row %d: %d vs %d\n", r, cnt_u16[r], cnt_b[r]);
                    ++bad;
                    continue;
                }
                const int cnt = cnt_b[r];
                int common = 0;
                const int32_t* pu = ids_u16.data() + size_t(r) * size_t(sel_cap);
                const int32_t* pb = ids_b.data() + size_t(r) * size_t(sel_cap);
                int iu = 0, ib = 0;
                while (iu < cnt && ib < cnt) {
                    if (pu[iu] == pb[ib]) { ++common; ++iu; ++ib; }
                    else if (pu[iu] < pb[ib]) { ++iu; }
                    else { ++ib; }
                }
                const double overlap = (cnt > 0) ? (double(common) / double(cnt)) : 1.0;
                if (overlap < 0.95) {
                    std::printf("FAIL apple10 u16 topk overlap row %d: %.3f (%d/%d < 0.95)\n",
                                r, overlap, common, cnt);
                    ++bad;
                }
            }
            bad += compare(d_out_u16.read<float>(size_t(rows) * size_t(d_inner)),
                           d_out_base.read<float>(size_t(rows) * size_t(d_inner)),
                           "nvfp4_stack_u16_out", 5e-2f);

            // 3c) 2x Metal ICB Graph capture+replay of q4_qsa_score_decode_u16 + q4_qsa_topk_decode_u16 with mutated at
            Buffer d_at_u16(2u * sizeof(long long));
            Buffer d_ids_g(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
            Buffer d_cnt_g(size_t(rows) * sizeof(int32_t));
            Buffer d_ids_e(size_t(rows) * size_t(sel_cap) * sizeof(int32_t));
            Buffer d_cnt_e(size_t(rows) * sizeof(int32_t));
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            const bool gok_s = p::q4_qsa_score_decode_u16(
                d_idx_q.as<float>(), d_idx_pool.as<uint16_t>(), d_score_u16.as<uint16_t>(),
                score_stride, max_blocks, idx_heads, idx_dim, idx_block, 0, rows, s, d_at_u16.as<long long>());
            const bool gok_t = p::q4_qsa_topk_decode_u16(
                d_score_u16.as<uint16_t>(), score_stride, d_ids_g.as<int32_t>(), sel_cap,
                d_cnt_g.as<int32_t>(), top_blocks, idx_block, 0, rows, s, d_at_u16.as<long long>(), false);
            ck(g::end_capture(s, &graph));
            if (!gok_s || !gok_t || !graph) {
                std::printf("FAIL apple10 u16 graph capture gok_s=%d gok_t=%d\n", int(gok_s), int(gok_t));
                ++bad;
            } else {
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                const int64_t pos_iters[2] = {
                    int64_t(max_blocks - 64) * idx_block + 1,
                    int64_t(max_blocks - 4) * idx_block + 3,
                };
                for (int it = 0; it < 2; ++it) {
                    const long long at_val[2] = {pos_iters[it], 0};
                    d_at_u16.put(at_val, sizeof(at_val));
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    auto got_ids_g = d_ids_g.read<int32_t>(size_t(rows) * size_t(sel_cap));
                    auto got_cnt_g = d_cnt_g.read<int32_t>(size_t(rows));
                    // Compare against eager execution at the same mutated position
                    (void) p::q4_qsa_score_decode_u16(
                        d_idx_q.as<float>(), d_idx_pool.as<uint16_t>(), d_score_u16.as<uint16_t>(),
                        score_stride, max_blocks, idx_heads, idx_dim, idx_block, 0, rows, s, d_at_u16.as<long long>());
                    (void) p::q4_qsa_topk_decode_u16(
                        d_score_u16.as<uint16_t>(), score_stride, d_ids_e.as<int32_t>(), sel_cap,
                        d_cnt_e.as<int32_t>(), top_blocks, idx_block, 0, rows, s, d_at_u16.as<long long>(), false);
                    ck(g::stream_synchronize(s));
                    char lbl[64];
                    std::snprintf(lbl, sizeof lbl, "apple10_u16_graph_it%d", it);
                    bad += compare_sel(got_ids_g, got_cnt_g,
                                       d_ids_e.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                                       d_cnt_e.read<int32_t>(size_t(rows)),
                                       rows, sel_cap, lbl);
                }
                ck(g::graph_exec_destroy(exec));
            }
        }
    } else {
        std::printf("u16_score_apple10_mpp: SKIP live MPP score on non-Apple10\n");
    }
    p::set_qsa_decode_u16_for_test(-1);
    md::release_qsa_topk_dp_scratch(s);
    md::release_qsa_topk_part_scratch(s);

    std::printf("nvfp4_stacking_and_u16_score: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int compare_f32_zero_ulp(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch got=%zu ref=%zu\n", label, got.size(), ref.size());
        return 1;
    }
    if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0) return 0;
    int diffs = 0;
    size_t first = 0;
    uint32_t gb = 0, rb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t g0 = 0, r0 = 0;
        std::memcpy(&g0, &got[i], 4u);
        std::memcpy(&r0, &ref[i], 4u);
        if (g0 != r0) {
            if (diffs == 0) {
                first = i;
                gb = g0;
                rb = r0;
            }
            ++diffs;
        }
    }
    std::printf("FAIL %s: %d/%zu 0-ULP bit diffs (first idx=%zu got=0x%08x(%g) ref=0x%08x(%g))\n",
                label, diffs, ref.size(), first, gb, got[first], rb, ref[first]);
    return 1;
}

int test_score_simt_r_parity_and_bench(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4;
    const int kMaxRows = 4;
    const int kMaxBlocks = 65536;
    const int kMaxStride = kMaxBlocks + 16;

    // Force QSA MPP OFF during this test so q4_qsa_score_f16_r2 and batch_mma_f16 execute on BOTH Apple9 & Apple10.
    const char* prev_mpp_env = std::getenv("STRATA_METAL_QSA_MPP");
    const bool had_mpp = (prev_mpp_env != nullptr);
    const std::string prev_mpp = had_mpp ? std::string(prev_mpp_env) : std::string();
    auto restore_env = [&]() {
        if (had_mpp) setenv("STRATA_METAL_QSA_MPP", prev_mpp.c_str(), 1);
        else unsetenv("STRATA_METAL_QSA_MPP");
        p::q4_metal_qsa_score_simt_r_set_override(-1);
        g::metal::set_optimize(true);
    };
    setenv("STRATA_METAL_QSA_MPP", "0", 1);

    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> h_q(size_t(kMaxRows) * size_t(idx_heads) * size_t(idx_dim));
    for (float& v : h_q) v = dist(rng);
    Buffer d_q(h_q);

    // Reusable 65536-block FP16 pool with NaN-poisoned tail blocks [65534, 65536) for causal boundary checks.
    std::vector<uint16_t> h_pool_64k(size_t(kMaxBlocks) * size_t(idx_dim));
    for (size_t i = 0; i < h_pool_64k.size(); ++i) h_pool_64k[i] = ggml_fp32_to_fp16(dist(rng));
    for (int b = kMaxBlocks - 2; b < kMaxBlocks; ++b) {
        for (int d = 0; d < idx_dim; ++d) h_pool_64k[size_t(b) * size_t(idx_dim) + size_t(d)] = 0x7E00u;
    }
    Buffer d_pool_64k(h_pool_64k.size() * sizeof(uint16_t));
    d_pool_64k.put(h_pool_64k.data(), h_pool_64k.size() * sizeof(uint16_t));

    Buffer d_sc_ref(size_t(kMaxRows) * size_t(kMaxStride) * sizeof(float));
    Buffer d_sc_got(size_t(kMaxRows) * size_t(kMaxStride) * sizeof(float));
    Buffer d_at(2u * sizeof(long long));

    const int blk_cases[] = {512, 16384, 65536};

    // 1) Exhaustive 0-ULP parity for rows == 2 (q4_qsa_score_f16_r2 vs q4_qsa_score_f16_kernel)
    //    across max_blocks={512,16384,65536}, uniform_committed={false,true}, causal boundary + NaN tail,
    //    host pos & device at!=nullptr.
    for (int max_blocks : blk_cases) {
        const int score_stride = (max_blocks == kMaxBlocks) ? max_blocks : (max_blocks + 13);
        const int64_t pos = int64_t(max_blocks - 4) * int64_t(idx_block) + 2;
        const long long at_val[2] = {pos, 0};
        d_at.put(at_val, sizeof(at_val));

        std::unique_ptr<Buffer> d_pool_sub;
        const uint16_t* pool_ptr = d_pool_64k.as<uint16_t>();
        if (max_blocks != kMaxBlocks) {
            std::vector<uint16_t> sub(h_pool_64k.begin(), h_pool_64k.begin() + ptrdiff_t(size_t(max_blocks) * idx_dim));
            for (int b = max_blocks - 2; b < max_blocks; ++b) {
                for (int d = 0; d < idx_dim; ++d) sub[size_t(b) * size_t(idx_dim) + size_t(d)] = 0x7E00u;
            }
            d_pool_sub = std::make_unique<Buffer>(sub.size() * sizeof(uint16_t));
            d_pool_sub->put(sub.data(), sub.size() * sizeof(uint16_t));
            pool_ptr = d_pool_sub->as<uint16_t>();
        }

        const int rows = 2;
        const size_t sc_n = size_t(rows) * size_t(score_stride);
        std::vector<float> init_sc(sc_n, 987.5f);
        for (bool uniform_committed : {false, true}) {
            for (bool use_at : {false, true}) {
                d_sc_ref.put(init_sc.data(), sc_n * sizeof(float));
                d_sc_got.put(init_sc.data(), sc_n * sizeof(float));

                const long long* at_p = use_at ? d_at.as<long long>() : nullptr;
                const int64_t call_pos = use_at ? 0 : pos;

                // Reference: q4_qsa_score_f16_kernel (optimize=false)
                g::metal::set_optimize(false);
                p::q4_qsa_score_f16(d_q.as<float>(), pool_ptr, d_sc_ref.as<float>(),
                                    score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                    call_pos, rows, s, at_p, nullptr, uniform_committed);
                // Candidate: q4_qsa_score_f16_r2 (rows == 2)
                g::metal::set_optimize(true);
                p::q4_metal_qsa_score_simt_r_set_override(1);
                p::q4_qsa_score_f16(d_q.as<float>(), pool_ptr, d_sc_got.as<float>(),
                                    score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                    call_pos, rows, s, at_p, nullptr, uniform_committed);
                ck(g::stream_synchronize(s));

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "score_simt_r2(M=2,B=%d,uni=%d,at=%d)",
                              max_blocks, int(uniform_committed), int(use_at));
                bad += compare_f32_zero_ulp(d_sc_got.read<float>(sc_n), d_sc_ref.read<float>(sc_n), lbl);
            }
        }
    }

    // 1b) Verify rows == 4 stays 0-ULP on q4_qsa_score_batch_mma_f16 regardless of simt_r override (0 vs 1).
    for (int max_blocks : {512, 65536}) {
        const int rows = 4;
        const size_t sc_n = size_t(rows) * size_t(max_blocks);
        const int64_t pos = int64_t(max_blocks - 4) * int64_t(idx_block) + 2;
        g::metal::set_optimize(true);
        p::q4_metal_qsa_score_simt_r_set_override(0);
        p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_ref.as<float>(),
                            max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        p::q4_metal_qsa_score_simt_r_set_override(1);
        p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_got.as<float>(),
                            max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        ck(g::stream_synchronize(s));
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "score_rows4_stays_mma(B=%d)", max_blocks);
        bad += compare_f32_zero_ulp(d_sc_got.read<float>(sc_n), d_sc_ref.read<float>(sc_n), lbl);
    }

    // 2) 2-segment CoW (pfx_blocks > 0) 0-ULP parity for rows == 2 across 512 / 16384 / 65536 blocks
    struct CowCase { int max_blocks; int pfx_blocks; };
    const CowCase cow_cases[] = {
        {512,   127},
        {16384, 4099},
        {65536, 32771},
    };
    for (const auto& cc : cow_cases) {
        const size_t pfx_elems = size_t(cc.pfx_blocks) * size_t(idx_dim);
        const size_t sfx_elems = size_t(cc.max_blocks - cc.pfx_blocks) * size_t(idx_dim);
        std::vector<uint16_t> flat(h_pool_64k.begin(), h_pool_64k.begin() + ptrdiff_t(pfx_elems + sfx_elems));
        // Poison future tail blocks beyond pos
        const int64_t pos = int64_t(cc.max_blocks - 4) * int64_t(idx_block) + 2;
        for (int b = cc.max_blocks - 2; b < cc.max_blocks; ++b) {
            for (int d = 0; d < idx_dim; ++d) flat[size_t(b) * size_t(idx_dim) + size_t(d)] = 0x7E00u;
        }
        Buffer d_flat(flat.size() * sizeof(uint16_t));
        d_flat.put(flat.data(), flat.size() * sizeof(uint16_t));
        Buffer d_pfx(pfx_elems * sizeof(uint16_t));
        d_pfx.put(flat.data(), pfx_elems * sizeof(uint16_t));
        Buffer d_sfx(sfx_elems * sizeof(uint16_t));
        d_sfx.put(flat.data() + pfx_elems, sfx_elems * sizeof(uint16_t));

        p::QsaKv2Seg seg{};
        seg.idx_pool = d_pfx.ptr;
        seg.pfx_len = int32_t(cc.pfx_blocks * idx_block);
        seg.pfx_blocks = cc.pfx_blocks;

        const long long at_val[2] = {pos, 0};
        d_at.put(at_val, sizeof(at_val));

        const int rows = 2;
        const size_t sc_n = size_t(rows) * size_t(cc.max_blocks);
        for (bool uniform_committed : {false, true}) {
            g::metal::set_optimize(false);
            p::q4_qsa_score_f16(d_q.as<float>(), d_flat.as<uint16_t>(), d_sc_ref.as<float>(),
                                cc.max_blocks, cc.max_blocks, idx_heads, idx_dim, idx_block,
                                0, rows, s, d_at.as<long long>(), nullptr, uniform_committed);
            g::metal::set_optimize(true);
            p::q4_metal_qsa_score_simt_r_set_override(1);
            p::q4_qsa_score_f16(d_q.as<float>(), d_sfx.as<uint16_t>(), d_sc_got.as<float>(),
                                cc.max_blocks, cc.max_blocks, idx_heads, idx_dim, idx_block,
                                0, rows, s, d_at.as<long long>(), &seg, uniform_committed);
            ck(g::stream_synchronize(s));

            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "score_simt_r2_cow(M=2,B=%d,pfx=%d,uni=%d)",
                          cc.max_blocks, cc.pfx_blocks, int(uniform_committed));
            bad += compare_f32_zero_ulp(d_sc_got.read<float>(sc_n), d_sc_ref.read<float>(sc_n), lbl);
        }
    }

    // 3) Metal ICB Graph capture + 3x mutated at replay (rows == 2 -> r2, 65536 blocks + CoW)
    {
        const int max_blocks = kMaxBlocks;
        const int pfx_blocks = 32771;
        const size_t pfx_elems = size_t(pfx_blocks) * size_t(idx_dim);
        const size_t sfx_elems = size_t(max_blocks - pfx_blocks) * size_t(idx_dim);
        Buffer d_pfx(pfx_elems * sizeof(uint16_t));
        d_pfx.put(h_pool_64k.data(), pfx_elems * sizeof(uint16_t));
        Buffer d_sfx(sfx_elems * sizeof(uint16_t));
        d_sfx.put(h_pool_64k.data() + pfx_elems, sfx_elems * sizeof(uint16_t));

        p::QsaKv2Seg seg{};
        seg.idx_pool = d_pfx.ptr;
        seg.pfx_len = int32_t(pfx_blocks * idx_block);
        seg.pfx_blocks = pfx_blocks;

        const int64_t pos_iters[3] = {
            100,                                           // prefix-only
            int64_t(pfx_blocks) * idx_block + 1,           // exact CoW prefix/suffix boundary
            int64_t(max_blocks - 4) * idx_block + 2,       // near-256K causal boundary
        };

        const int rows = 2;
        const size_t sc_n = size_t(rows) * size_t(max_blocks);
        g::metal::set_optimize(true);
        p::q4_metal_qsa_score_simt_r_set_override(1);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_score_f16(d_q.as<float>(), d_sfx.as<uint16_t>(), d_sc_got.as<float>(),
                            max_blocks, max_blocks, idx_heads, idx_dim, idx_block,
                            0, rows, s, d_at.as<long long>(), &seg, false);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        for (int it = 0; it < 3; ++it) {
            const long long at_val[2] = {pos_iters[it], 0};
            d_at.put(at_val, sizeof(at_val));
            ck(g::graph_launch(exec, s));

            g::metal::set_optimize(false);
            p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_ref.as<float>(),
                                max_blocks, max_blocks, idx_heads, idx_dim, idx_block,
                                0, rows, s, d_at.as<long long>(), nullptr, false);
            g::metal::set_optimize(true);
            ck(g::stream_synchronize(s));

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "score_simt_r2_icb(M=2,it=%d)", it);
            bad += compare_f32_zero_ulp(d_sc_got.read<float>(sc_n), d_sc_ref.read<float>(sc_n), lbl);
        }
        ck(g::graph_exec_destroy(exec));
    }

    // 4) Microbenchmark: q4_qsa_score_batch_mma_f16 vs q4_qsa_score_f16_r2 at max_blocks=65536, rows=2
    {
        const int max_blocks = kMaxBlocks;
        const int rows = 2;
        const int64_t pos = int64_t(max_blocks - 4) * int64_t(idx_block) + 2;
        const int kWarm = 5;
        const int kReps = 30;
        const double k_bytes = 2.0 * double(max_blocks) * double(idx_dim);
        const double score_bytes = 4.0 * double(rows) * double(max_blocks);
        const double total_bytes = k_bytes + score_bytes;

        g::metal::set_optimize(true);
        p::q4_metal_qsa_score_simt_r_set_override(0);
        for (int w = 0; w < kWarm; ++w) {
            p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_ref.as<float>(),
                                max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        }
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < kReps; ++rep) {
            p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_ref.as<float>(),
                                max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        }
        ck(g::stream_synchronize(s));
        const double mma_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              double(kReps);

        p::q4_metal_qsa_score_simt_r_set_override(1);
        for (int w = 0; w < kWarm; ++w) {
            p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_got.as<float>(),
                                max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        }
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < kReps; ++rep) {
            p::q4_qsa_score_f16(d_q.as<float>(), d_pool_64k.as<uint16_t>(), d_sc_got.as<float>(),
                                max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, s);
        }
        ck(g::stream_synchronize(s));
        const double simt_r_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t1)
                                     .count() /
                                 double(kReps);

        std::printf("qsa_score_256k_bench(M=%d,B=%d): mma_ms=%.4f (%.1f GB/s) simt_r2_ms=%.4f (%.1f GB/s, %.2fx)\n",
                    rows, max_blocks,
                    mma_ms, (total_bytes / (mma_ms * 1e-3)) / 1e9,
                    simt_r_ms, (total_bytes / (simt_r_ms * 1e-3)) / 1e9,
                    mma_ms / simt_r_ms);
    }

    restore_env();
    std::printf("score_simt_r_parity_and_bench (0-ULP r2 + rows=4 MMA + CoW + ICB + 256K bench): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::hw_topo().is_apple10;
    std::mt19937 rng(0x256001u);

    int bad = 0;
    bad += test_policy_and_zero_alloc(s, is_a10);
    bad += test_topk_decode_par_parity(s, rng);
    bad += test_u16_topk_parity(s, rng);
    bad += test_nvfp4_stacking_and_u16_score(s, rng, is_a10);
    bad += test_score_simt_r_parity_and_bench(s, rng);

    ck(g::stream_destroy(s));
    std::printf("poly_qsa_256k_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
