// metal/poly_tests/muse_tree16_a10_parity.cpp - L1 Parity & Policy Suite for Wave 5B:
//   Test 1: try_attend_128_q8_mpp(..., d_tree16) vs exact FP64 CPU tree attention reference
//           (SWA window=2048 ring=4096 at pos0=64/3500/4090, Global at pos0=64 q32_k32 & pos0=4200 q64_k64_devq,
//            eager + graph-capture `at`, strict 0.0f cross-sibling isolation)
//   Test 2: try_attend_128_nvfp4_mpp(..., d_tree16) vs exact FP64 CPU tree attention reference
//           (pos0=64 q32_k32 & pos0=2500 q64_k32_devq, eager + graph-capture `at`, strict 0.0f sibling isolation)
//   Test 3: muse_kv_compact_all_layers across 52 mixed layers (39 SWA Q8_0 ring wraparound pos0=4092 +
//           13 Global mixed Q8_0/NVFP4/FP16) with non-contiguous PolyCommitPath={0,2,5,11,14},
//           neighbor preservation, and invalid argument/path rejection
//   Test 4: STRATA_METAL_MUSE_BATCH_DF2 `<C>` / `<C>:<R>` parsing, C=16 auto-W policy,
//           MuseGlimmer Tree16 fail-closed policies + C=16 batch caps + E2E Tree16 greedy & residual verify
//           + non-linear KV compaction parity vs sequential decode!
//
// Exit 0: all checks passed; 77: non-Apple10 GPU where MPP attention tests skip.
#include "test_utils.hpp"
#include "../src/poly/attn_q8_mpp.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/df2_batch_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/muse_tree16_a10.hpp"
#include "batch_df2_policy.hpp"
#include "batch_leviathan_ctx.hpp"
#include "muse_glimmer.hpp"
#include "muse_glimmer_test_common.hpp"
#include "poly_tree.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "solo_tree16_leviathan.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
using namespace strata::poly::muse_test;

namespace {

constexpr int kHd = 128;

// Build a rich 16-node branching pre-order DFS tree with:
//   - spine of depth 5: 0 -> 1 -> 2 -> 3 -> 4 -> 5
//   - sibling branch A from node 1: 1 -> 6 -> 7 -> 8 (with off-spine leaf 6 -> 9)
//   - sibling branch B from node 0: 0 -> 10 -> 11 -> 12 (depth 1..3, so depth[10]=1 << r_first!)
//   - sibling branch C from node 2: 2 -> 13 -> 14, and leaf 0 -> 15 (depth 1 at index 15!)
p::PolyTreeSpec16 make_branching_tree16() {
    // Raw parent array (root 0 has parent -1)
    const int8_t raw_par[16] = {
        -1, // 0 (depth 0)
        0,  // 1 (depth 1)
        1,  // 2 (depth 2)
        2,  // 3 (depth 3)
        3,  // 4 (depth 4)
        4,  // 5 (depth 5)
        1,  // 6 (depth 2, branch off 1)
        6,  // 7 (depth 3)
        7,  // 8 (depth 4)
        6,  // 9 (depth 3)
        0,  // 10 (depth 1, branch off 0 -> sibling B)
        10, // 11 (depth 2)
        11, // 12 (depth 3)
        2,  // 13 (depth 3, branch off 2)
        13, // 14 (depth 4)
        0,  // 15 (depth 1, branch off 0 -> worst-case off-spine depth=1 at qi_row=15!)
    };
    p::PolyTreeSpec16 ts{};
    p::rebuild_poly_tree16_dfs(raw_par, 16, &ts);
    CHECK(ts.n == 16 && ts.is_linear == 0, "expected non-linear 16-node DFS tree");
    // Verify we have a high DFS index with depth == 1 (exercises SWA tile_lo fix!)
    bool found_late_shallow = false;
    for (int i = 8; i < 16; ++i) {
        if (ts.depth[i] == 1) found_late_shallow = true;
    }
    CHECK(found_late_shallow, "tree must include shallow depth-1 node at DFS index >= 8");
    return ts;
}

struct Metrics {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    int nonfinite = 0;
};

Metrics eval_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    Metrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++m.nonfinite;
            continue;
        }
        const double g = double(got[i]);
        const double r = double(ref[i]);
        m.max_abs = std::max(m.max_abs, std::abs(g - r));
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    if (ng > 0.0 && nr > 0.0) m.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    else if (ng == 0.0 && nr == 0.0) m.cos_sim = 1.0;
    else m.cos_sim = 0.0;
    return m;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

void quantize_q8_row(const float* src, int n_kv, int8_t* codes, uint16_t* scales) {
    const int n_blk = n_kv * (kHd / 32);
    for (int blk = 0; blk < n_blk; ++blk) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[blk * 32 + j]));
        const float d = amax / 127.0f;
        scales[blk] = ggml_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            const float q = (d != 0.0f) ? std::clamp(std::roundf(src[blk * 32 + j] / d), -127.0f, 127.0f) : 0.0f;
            codes[blk * 32 + j] = int8_t(int(q));
        }
    }
}

void dequant_q8_head(const std::vector<int8_t>& c, const std::vector<uint16_t>& s,
                     int phys_row, int n_kv, int kvh, double* out128) {
    const size_t coff = (size_t(phys_row) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
    const size_t soff = (size_t(phys_row) * size_t(n_kv) + size_t(kvh)) * size_t(kHd / 32);
    for (int d = 0; d < kHd; ++d) {
        const double sc = double(ggml_fp16_to_fp32(s[soff + size_t(d >> 5)]));
        out128[d] = double(c[coff + size_t(d)]) * sc;
    }
}

void dequant_nvfp4_head(const std::vector<uint8_t>& buf, int phys_row, int n_kv, int kvh, double* out128) {
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kHd);
    const size_t hb = p::kv_nvfp4_bytes_per_head(kHd);
    float tmp[kHd];
    p::kv_nvfp4_dequantize_head_host(buf.data() + size_t(phys_row) * rb + size_t(kvh) * hb, kHd, tmp);
    for (int d = 0; d < kHd; ++d) out128[d] = double(tmp[d]);
}

// Exact FP64 CPU reference for B<=16 tree attention over Q8_0 or NVFP4 KV cache.
template <class DequantFn>
std::vector<float> cpu_ref_tree16_attn(const std::vector<float>& q, int64_t pos0, int rows,
                                       int n_head, int n_kv, float scale, int window, int ring,
                                       const p::PolyTreeSpec16& ts, DequantFn&& dequant_kv) {
    const int gqa = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(kHd), 0.0f);
    double kv_k[kHd], kv_v[kHd];
    for (int r = 0; r < rows; ++r) {
        const int64_t q_depth = int64_t(ts.depth[r]);
        const uint16_t q_mask = ts.mask[r];
        const int64_t lo_q = (window > 0) ? std::max<int64_t>(0, pos0 + q_depth - int64_t(window) + 1) : 0;
        const int64_t hi_q = pos0 + int64_t(r);
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / gqa;
            const float* qv = q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            std::vector<int64_t> valid_k;
            std::vector<double> scores;
            double m = -std::numeric_limits<double>::infinity();
            for (int64_t k = lo_q; k <= hi_q; ++k) {
                if (k >= pos0) {
                    const uint32_t k_idx = uint32_t(k - pos0);
                    if (((q_mask >> k_idx) & 1u) == 0u) continue;
                    if (window > 0 && pos0 + int64_t(ts.depth[k_idx]) < lo_q) continue;
                }
                const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k);
                dequant_kv(phys, kvh, /*is_v=*/false, kv_k);
                double s = 0.0;
                for (int d = 0; d < kHd; ++d) s += double(qv[d]) * kv_k[d];
                s *= double(scale);
                valid_k.push_back(k);
                scores.push_back(s);
                if (s > m) m = s;
            }
            double acc[kHd] = {};
            double l = 0.0;
            for (size_t i = 0; i < valid_k.size(); ++i) {
                const double w = std::exp(scores[i] - m);
                l += w;
                const int phys = (ring > 0) ? int(valid_k[i] % int64_t(ring)) : int(valid_k[i]);
                dequant_kv(phys, kvh, /*is_v=*/true, kv_v);
                for (int d = 0; d < kHd; ++d) acc[d] += w * kv_v[d];
            }
            float* dst = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < kHd; ++d) dst[d] = float(acc[d] * inv_l);
        }
    }
    return out;
}

// ---- Test 1: Q8_0 MPP Attention Tree16 (SWA + Global, eager + captured `at`, sibling isolation) ----
void test_q8_mpp_tree16(strata::gpu::Stream st) {
    std::printf("[Test 1] try_attend_128_q8_mpp(..., d_tree16) parity & sibling isolation...\n");
    struct OvGuard {
        ~OvGuard() { p::metal_attn_q8_mpp_set_override(-1); }
    } guard;
    p::metal_attn_q8_mpp_set_override(1);
    CHECK(p::metal_attn_q8_mpp_enabled(), "attn_q8_mpp must be enabled on Apple10");

    const p::PolyTreeSpec16 ts = make_branching_tree16();
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    d_tree.put(&ts, sizeof(ts));

    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int rows = 16;
    const float scale = 1.0f / std::sqrt(float(kHd));
    std::mt19937 rng(20260401u);

    struct Case {
        const char* name;
        int64_t pos0;
        int window;
        int ring;
        int kv_cap;
    };
    const Case cases[] = {
        {"SWA_pos64",          64,   2048, 4096, 4096},
        {"SWA_pos3500_tilelo", 3500, 2048, 4096, 4096},  // exercises off-spine depth < r_first tile_lo fix!
        {"SWA_pos4090_wrap",   4090, 2048, 4096, 4096},  // exercises ring wraparound across 4096!
        {"Global_pos64_q32",   64,   0,    0,    128},   // q32_k32 path
        {"Global_pos4200_devq", 4200, 0,   0,    4256},  // q64_k64_devq path (keys > 4096)!
    };

    for (const Case& c : cases) {
        const size_t q_el = size_t(rows) * size_t(n_head) * size_t(kHd);
        const auto h_q = rand_vec(q_el, rng, -0.4f, 0.4f);

        const size_t kv_cel = size_t(c.kv_cap) * size_t(n_kv) * size_t(kHd);
        const size_t kv_sel = size_t(c.kv_cap) * size_t(n_kv) * size_t(kHd / 32);
        std::vector<int8_t> h_kc(kv_cel), h_vc(kv_cel);
        std::vector<uint16_t> h_ks(kv_sel), h_vs(kv_sel);
        std::vector<float> row_tmp(size_t(n_kv) * size_t(kHd));
        for (int r = 0; r < c.kv_cap; ++r) {
            for (float& x : row_tmp) x = std::uniform_real_distribution<float>(-0.45f, 0.45f)(rng);
            quantize_q8_row(row_tmp.data(), n_kv,
                            h_kc.data() + size_t(r) * size_t(n_kv) * size_t(kHd),
                            h_ks.data() + size_t(r) * size_t(n_kv) * size_t(kHd / 32));
            for (float& x : row_tmp) x = std::uniform_real_distribution<float>(-0.45f, 0.45f)(rng);
            quantize_q8_row(row_tmp.data(), n_kv,
                            h_vc.data() + size_t(r) * size_t(n_kv) * size_t(kHd),
                            h_vs.data() + size_t(r) * size_t(n_kv) * size_t(kHd / 32));
        }

        Buffer d_q(q_el * sizeof(float));
        Buffer d_out(q_el * sizeof(float));
        Buffer d_kc(kv_cel), d_vc(kv_cel);
        Buffer d_ks(kv_sel * sizeof(uint16_t)), d_vs(kv_sel * sizeof(uint16_t));
        Buffer d_at(32u * sizeof(long long));
        d_q.put(h_q.data(), q_el * sizeof(float));
        d_kc.put(h_kc.data(), kv_cel);
        d_vc.put(h_vc.data(), kv_cel);
        d_ks.put(h_ks.data(), kv_sel * sizeof(uint16_t));
        d_vs.put(h_vs.data(), kv_sel * sizeof(uint16_t));

        long long h_at[32]{};
        for (int r = 0; r < rows; ++r) {
            h_at[2 * r] = (long long) (c.pos0 + r);
            h_at[2 * r + 1] = (long long) (c.pos0 + int64_t(ts.depth[r]));
        }
        d_at.put(h_at, sizeof(h_at));

        const auto ref = cpu_ref_tree16_attn(
            h_q, c.pos0, rows, n_head, n_kv, scale, c.window, c.ring, ts,
            [&](int phys, int kvh, bool is_v, double* dst) {
                dequant_q8_head(is_v ? h_vc : h_kc, is_v ? h_vs : h_ks, phys, n_kv, kvh, dst);
            });

        p::Kvq8 kq{d_kc.as<int8_t>(), d_ks.as<uint16_t>(), 0};
        p::Kvq8 vq{d_vc.as<int8_t>(), d_vs.as<uint16_t>(), 0};

        std::vector<float> out_eager;
        for (int use_at = 0; use_at <= 1; ++use_at) {
            const long long* at_ptr = use_at ? d_at.as<long long>() : nullptr;
            const int room = use_at ? int(c.pos0 + rows + 1024) : 0;
            const bool ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), use_at ? 0 : c.pos0, rows, d_out.as<float>(),
                kHd, n_head, n_kv, scale, st, c.window, c.ring, false, at_ptr, room,
                kq, vq, nullptr, nullptr, d_tree.ptr);
            CHECK(ok, "try_attend_128_q8_mpp(..., d_tree16) returned false");
            ck(strata::gpu::stream_synchronize(st));
            const auto got = d_out.read<float>(q_el);
            const Metrics m = eval_metrics(got, ref);
            std::printf("  [Q8 %s %s] cos=%.7f max_abs=%.6f nonfinite=%d\n",
                        c.name, use_at ? "at!=null" : "eager", m.cos_sim, m.max_abs, m.nonfinite);
            CHECK(m.nonfinite == 0 && m.cos_sim > 0.9999 && m.max_abs < 5e-3,
                  "Q8_0 MPP Tree16 parity exceeded tolerance");
            if (!use_at) out_eager = got;
        }

        // Strict sibling isolation: find two disjoint sibling subtrees (node a != b where neither is ancestor of the other).
        int node_a = -1, node_b = -1;
        for (int a = 1; a < rows && node_a < 0; ++a) {
            for (int b = a + 1; b < rows; ++b) {
                if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                    node_a = a;
                    node_b = b;
                    break;
                }
            }
        }
        CHECK(node_a > 0 && node_b > 0, "expected disjoint sibling pair in tree");

        // Perturb node_b's K and V by +10.0f and re-run: node_a's output MUST change by exact 0.0f!
        const int phys_b = (c.ring > 0) ? int((c.pos0 + node_b) % c.ring) : int(c.pos0 + node_b);
        std::vector<float> big_kv(size_t(n_kv) * size_t(kHd), 10.0f);
        quantize_q8_row(big_kv.data(), n_kv,
                        h_kc.data() + size_t(phys_b) * size_t(n_kv) * size_t(kHd),
                        h_ks.data() + size_t(phys_b) * size_t(n_kv) * size_t(kHd / 32));
        quantize_q8_row(big_kv.data(), n_kv,
                        h_vc.data() + size_t(phys_b) * size_t(n_kv) * size_t(kHd),
                        h_vs.data() + size_t(phys_b) * size_t(n_kv) * size_t(kHd / 32));
        d_kc.put(h_kc.data(), kv_cel);
        d_vc.put(h_vc.data(), kv_cel);
        d_ks.put(h_ks.data(), kv_sel * sizeof(uint16_t));
        d_vs.put(h_vs.data(), kv_sel * sizeof(uint16_t));

        CHECK(p::try_attend_128_q8_mpp(
                  d_q.as<float>(), c.pos0, rows, d_out.as<float>(),
                  kHd, n_head, n_kv, scale, st, c.window, c.ring, false, nullptr, 0,
                  kq, vq, nullptr, nullptr, d_tree.ptr),
              "Q8_0 sibling isolation dispatch failed");
        ck(strata::gpu::stream_synchronize(st));
        const auto got_pert = d_out.read<float>(q_el);
        const size_t row_floats = size_t(n_head) * size_t(kHd);
        float max_a_delta = 0.0f;
        float max_b_delta = 0.0f;
        for (size_t i = 0; i < row_floats; ++i) {
            max_a_delta = std::max(max_a_delta, std::fabs(got_pert[size_t(node_a) * row_floats + i] -
                                                          out_eager[size_t(node_a) * row_floats + i]));
            max_b_delta = std::max(max_b_delta, std::fabs(got_pert[size_t(node_b) * row_floats + i] -
                                                          out_eager[size_t(node_b) * row_floats + i]));
        }
        std::printf("  [Q8 %s sibling isolation] node_a=%d delta=%.8f (expect 0.0), node_b=%d delta=%.4f\n",
                    c.name, node_a, max_a_delta, node_b, max_b_delta);
        CHECK(max_a_delta == 0.0f, "Q8_0 Tree16 sibling isolation violated (non-zero cross-branch leakage)");
        CHECK(max_b_delta > 0.05f, "Q8_0 Tree16 perturbation on node_b had no effect on self");
    }

    // Reject unaligned d_tree16 pointer cleanly (returns false, zero side effects).
    {
        const uintptr_t bad_ptr = reinterpret_cast<uintptr_t>(d_tree.ptr) + 4u;
        Buffer d_q(size_t(rows) * size_t(n_head) * size_t(kHd) * sizeof(float));
        Buffer d_out(size_t(rows) * size_t(n_head) * size_t(kHd) * sizeof(float));
        Buffer d_kc(size_t(64) * size_t(n_kv) * size_t(kHd));
        Buffer d_ks(size_t(64) * size_t(n_kv) * size_t(kHd / 32) * sizeof(uint16_t));
        p::Kvq8 kq{d_kc.as<int8_t>(), d_ks.as<uint16_t>(), 0};
        CHECK(!p::try_attend_128_q8_mpp(
                  d_q.as<float>(), 16, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, st,
                  0, 0, false, nullptr, 0, kq, kq, nullptr, nullptr, reinterpret_cast<const void*>(bad_ptr)),
              "Q8_0 MPP must reject unaligned d_tree16");
    }
    std::printf("  [Test 1] PASS\n");
}

// ---- Test 2: NVFP4 MPP Attention Tree16 (q32_k32 & q64_k32_devq, eager + `at`, sibling isolation) ----
void test_nvfp4_mpp_tree16(strata::gpu::Stream st) {
    std::printf("[Test 2] try_attend_128_nvfp4_mpp(..., d_tree16) parity & sibling isolation...\n");
    struct OvGuard {
        ~OvGuard() { p::metal_attn_nvfp4_mpp_set_override(-1); }
    } guard;
    p::metal_attn_nvfp4_mpp_set_override(1);
    CHECK(p::metal_attn_nvfp4_mpp_enabled(), "attn_nvfp4_mpp must be enabled on Apple10");

    const p::PolyTreeSpec16 ts = make_branching_tree16();
    Buffer d_tree(sizeof(p::PolyTreeSpec16));
    d_tree.put(&ts, sizeof(ts));

    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int rows = 16;
    const float scale = 1.0f / std::sqrt(float(kHd));
    std::mt19937 rng(20260402u);

    struct Case {
        const char* name;
        int64_t pos0;
        int kv_cap;
    };
    const Case cases[] = {
        {"NVFP4_pos64_q32",    64,   128},   // q32_k32 path
        {"NVFP4_pos2500_devq", 2500, 2560},  // q64_k32_devq path (keys > 2048)!
    };

    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kHd);
    const size_t hb = p::kv_nvfp4_bytes_per_head(kHd);

    for (const Case& c : cases) {
        const size_t q_el = size_t(rows) * size_t(n_head) * size_t(kHd);
        const auto h_q = rand_vec(q_el, rng, -0.4f, 0.4f);

        const size_t kv_bytes = size_t(c.kv_cap) * rb;
        std::vector<uint8_t> h_knv(kv_bytes), h_vnv(kv_bytes);
        std::vector<float> row_tmp(size_t(n_kv) * size_t(kHd));
        for (int r = 0; r < c.kv_cap; ++r) {
            for (float& x : row_tmp) x = std::uniform_real_distribution<float>(-0.45f, 0.45f)(rng);
            for (int h = 0; h < n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(row_tmp.data() + size_t(h) * kHd, kHd,
                                               h_knv.data() + size_t(r) * rb + size_t(h) * hb);
            }
            for (float& x : row_tmp) x = std::uniform_real_distribution<float>(-0.45f, 0.45f)(rng);
            for (int h = 0; h < n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(row_tmp.data() + size_t(h) * kHd, kHd,
                                               h_vnv.data() + size_t(r) * rb + size_t(h) * hb);
            }
        }

        Buffer d_q(q_el * sizeof(float));
        Buffer d_out(q_el * sizeof(float));
        Buffer d_knv(kv_bytes), d_vnv(kv_bytes);
        Buffer d_at(32u * sizeof(long long));
        d_q.put(h_q.data(), q_el * sizeof(float));
        d_knv.put(h_knv.data(), kv_bytes);
        d_vnv.put(h_vnv.data(), kv_bytes);

        long long h_at[32]{};
        for (int r = 0; r < rows; ++r) {
            h_at[2 * r] = (long long) (c.pos0 + r);
            h_at[2 * r + 1] = (long long) (c.pos0 + int64_t(ts.depth[r]));
        }
        d_at.put(h_at, sizeof(h_at));

        const auto ref = cpu_ref_tree16_attn(
            h_q, c.pos0, rows, n_head, n_kv, scale, /*window=*/0, /*ring=*/0, ts,
            [&](int phys, int kvh, bool is_v, double* dst) {
                dequant_nvfp4_head(is_v ? h_vnv : h_knv, phys, n_kv, kvh, dst);
            });

        std::vector<float> out_eager;
        for (int use_at = 0; use_at <= 1; ++use_at) {
            const long long* at_ptr = use_at ? d_at.as<long long>() : nullptr;
            const int room = use_at ? int(c.pos0 + rows + 1024) : 0;
            const bool ok = p::try_attend_128_nvfp4_mpp(
                d_q.as<float>(), use_at ? 0 : c.pos0, rows, d_out.as<float>(),
                kHd, n_head, n_kv, scale, st, at_ptr, room,
                d_knv.as<uint8_t>(), d_vnv.as<uint8_t>(), d_tree.ptr);
            CHECK(ok, "try_attend_128_nvfp4_mpp(..., d_tree16) returned false");
            ck(strata::gpu::stream_synchronize(st));
            const auto got = d_out.read<float>(q_el);
            const Metrics m = eval_metrics(got, ref);
            std::printf("  [%s %s] cos=%.7f max_abs=%.6f nonfinite=%d\n",
                        c.name, use_at ? "at!=null" : "eager", m.cos_sim, m.max_abs, m.nonfinite);
            CHECK(m.nonfinite == 0 && m.cos_sim > 0.9999 && m.max_abs < 5e-3,
                  "NVFP4 MPP Tree16 parity exceeded tolerance");
            if (!use_at) out_eager = got;
        }

        // Strict sibling isolation: perturb sibling B (+10.0f) -> assert sibling A delta == exact 0.0f.
        int node_a = -1, node_b = -1;
        for (int a = 1; a < rows && node_a < 0; ++a) {
            for (int b = a + 1; b < rows; ++b) {
                if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                    node_a = a;
                    node_b = b;
                    break;
                }
            }
        }
        CHECK(node_a > 0 && node_b > 0, "expected disjoint sibling pair in tree");

        const int phys_b = int(c.pos0 + node_b);
        std::vector<float> big_kv(size_t(kHd), 10.0f);
        for (int h = 0; h < n_kv; ++h) {
            p::kv_nvfp4_quantize_head_host(big_kv.data(), kHd, h_knv.data() + size_t(phys_b) * rb + size_t(h) * hb);
            p::kv_nvfp4_quantize_head_host(big_kv.data(), kHd, h_vnv.data() + size_t(phys_b) * rb + size_t(h) * hb);
        }
        d_knv.put(h_knv.data(), kv_bytes);
        d_vnv.put(h_vnv.data(), kv_bytes);

        CHECK(p::try_attend_128_nvfp4_mpp(
                  d_q.as<float>(), c.pos0, rows, d_out.as<float>(),
                  kHd, n_head, n_kv, scale, st, nullptr, 0,
                  d_knv.as<uint8_t>(), d_vnv.as<uint8_t>(), d_tree.ptr),
              "NVFP4 sibling isolation dispatch failed");
        ck(strata::gpu::stream_synchronize(st));
        const auto got_pert = d_out.read<float>(q_el);
        const size_t row_floats = size_t(n_head) * size_t(kHd);
        float max_a_delta = 0.0f;
        float max_b_delta = 0.0f;
        for (size_t i = 0; i < row_floats; ++i) {
            max_a_delta = std::max(max_a_delta, std::fabs(got_pert[size_t(node_a) * row_floats + i] -
                                                          out_eager[size_t(node_a) * row_floats + i]));
            max_b_delta = std::max(max_b_delta, std::fabs(got_pert[size_t(node_b) * row_floats + i] -
                                                          out_eager[size_t(node_b) * row_floats + i]));
        }
        std::printf("  [%s sibling isolation] node_a=%d delta=%.8f (expect 0.0), node_b=%d delta=%.4f\n",
                    c.name, node_a, max_a_delta, node_b, max_b_delta);
        CHECK(max_a_delta == 0.0f, "NVFP4 Tree16 sibling isolation violated");
        CHECK(max_b_delta > 0.05f, "NVFP4 Tree16 perturbation on node_b had no effect on self");
    }

    // Reject unaligned d_tree16 cleanly.
    {
        const uintptr_t bad_ptr = reinterpret_cast<uintptr_t>(d_tree.ptr) + 8u;
        Buffer d_q(size_t(rows) * size_t(n_head) * size_t(kHd) * sizeof(float));
        Buffer d_out(size_t(rows) * size_t(n_head) * size_t(kHd) * sizeof(float));
        Buffer d_kv(size_t(64) * rb);
        CHECK(!p::try_attend_128_nvfp4_mpp(
                  d_q.as<float>(), 16, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, st,
                  nullptr, 0, d_kv.as<uint8_t>(), d_kv.as<uint8_t>(), reinterpret_cast<const void*>(bad_ptr)),
              "NVFP4 MPP must reject unaligned d_tree16");
    }
    std::printf("  [Test 2] PASS\n");
}

// ---- Test 3: 52-layer muse_kv_compact_all_layers (SWA wraparound + Global Q8/NVFP4/FP16 + validation) ----
void test_muse_kv_compact_52_layers(strata::gpu::Stream st) {
    std::printf("[Test 3] muse_kv_compact_all_layers across 52 mixed layers (SWA wrap + Global Q8/NVFP4/FP16)...\n");
    constexpr int kLayers = 52;
    constexpr int n_kv = 2;
    constexpr int64_t pos0 = 4092;  // SWA ring=4096 wraps across 4092..4107 -> slots 4092..4095, 0..11!
    constexpr int kRing = 4096;
    constexpr int64_t kGlobalPfx = 4032;  // Linear Global suffix starts at pos 4032 -> suffix slots 60..75
    constexpr int kGlobalCap = 128;

    const p::PolyCommitPath path = {{0, 2, 5, 11, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    constexpr int n_keep = 5;

    const size_t q8_c_row = size_t(n_kv) * size_t(kHd);
    const size_t q8_s_row = size_t(n_kv) * size_t(kHd / 32) * sizeof(uint16_t);
    const size_t nv4_row  = p::kv_nvfp4_bytes_per_row(n_kv, kHd);
    const size_t f16_row  = size_t(n_kv) * size_t(kHd) * sizeof(uint16_t);

    struct LayerBuf {
        int ring = 0;
        int kv_mode = 1;
        int64_t pfx_len = 0;
        int cap_rows = 0;
        size_t k_row_b = 0;
        size_t s_row_b = 0;
        std::vector<uint8_t> h_k, h_v, h_ks, h_vs;
        std::unique_ptr<Buffer> d_k, d_v, d_ks, d_vs;
    };

    std::vector<LayerBuf> bufs(kLayers);
    std::vector<p::MuseKvCompactLayer> descs(kLayers);
    std::mt19937 rng(20260403u);

    auto fill_bytes = [&](std::vector<uint8_t>& v, uint32_t salt) {
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = uint8_t((i * 131u + salt * 17u + (i >> 7)) & 0xFFu);
        }
    };

    for (int il = 0; il < kLayers; ++il) {
        LayerBuf& b = bufs[size_t(il)];
        const bool is_swa = (((il + 1) % 4) != 0);  // 39 SWA + 13 Global
        if (is_swa) {
            b.ring = kRing;
            b.kv_mode = 1;  // SWA Q8_0
            b.pfx_len = 0;
            b.cap_rows = kRing;
            b.k_row_b = q8_c_row;
            b.s_row_b = q8_s_row;
        } else {
            b.ring = 0;
            const int g_idx = il / 4;  // 0..12
            b.kv_mode = (g_idx % 3 == 0) ? 1 : ((g_idx % 3 == 1) ? 2 : 0);  // mix Q8_0, NVFP4, FP16
            b.pfx_len = kGlobalPfx;
            b.cap_rows = kGlobalCap;
            b.k_row_b = (b.kv_mode == 1) ? q8_c_row : ((b.kv_mode == 2) ? nv4_row : f16_row);
            b.s_row_b = (b.kv_mode == 1) ? q8_s_row : 0u;
        }
        b.h_k.resize(size_t(b.cap_rows) * b.k_row_b);
        b.h_v.resize(size_t(b.cap_rows) * b.k_row_b);
        fill_bytes(b.h_k, uint32_t(il * 4 + 1));
        fill_bytes(b.h_v, uint32_t(il * 4 + 2));
        b.d_k = std::make_unique<Buffer>(b.h_k.size());
        b.d_v = std::make_unique<Buffer>(b.h_v.size());
        b.d_k->put(b.h_k.data(), b.h_k.size());
        b.d_v->put(b.h_v.data(), b.h_v.size());

        if (b.kv_mode == 1) {
            b.h_ks.resize(size_t(b.cap_rows) * b.s_row_b);
            b.h_vs.resize(size_t(b.cap_rows) * b.s_row_b);
            fill_bytes(b.h_ks, uint32_t(il * 4 + 3));
            fill_bytes(b.h_vs, uint32_t(il * 4 + 4));
            b.d_ks = std::make_unique<Buffer>(b.h_ks.size());
            b.d_vs = std::make_unique<Buffer>(b.h_vs.size());
            b.d_ks->put(b.h_ks.data(), b.h_ks.size());
            b.d_vs->put(b.h_vs.data(), b.h_vs.size());
        }

        descs[size_t(il)] = p::MuseKvCompactLayer{
            b.d_k->ptr, b.d_ks ? b.d_ks->ptr : nullptr,
            b.d_v->ptr, b.d_vs ? b.d_vs->ptr : nullptr,
            b.pfx_len, b.ring, b.kv_mode};
    }

    p::muse_kv_compact_all_layers(descs.data(), kLayers, n_kv, kHd, pos0, n_keep, path, st);
    ck(strata::gpu::stream_synchronize(st));

    // Verify bit-exact compaction AND untouched neighbor slots across all 52 layers.
    for (int il = 0; il < kLayers; ++il) {
        const LayerBuf& b = bufs[size_t(il)];
        std::vector<uint8_t> exp_k = b.h_k;
        std::vector<uint8_t> exp_v = b.h_v;
        std::vector<uint8_t> exp_ks = b.h_ks;
        std::vector<uint8_t> exp_vs = b.h_vs;
        for (int k = 0; k < n_keep; ++k) {
            const int src_i = int(path.idx[k]);
            if (src_i == k) continue;
            const int64_t src_slot = (b.ring > 0) ? ((pos0 + src_i) % b.ring) : (pos0 - b.pfx_len + src_i);
            const int64_t dst_slot = (b.ring > 0) ? ((pos0 + k) % b.ring) : (pos0 - b.pfx_len + k);
            std::memcpy(exp_k.data() + size_t(dst_slot) * b.k_row_b,
                        exp_k.data() + size_t(src_slot) * b.k_row_b, b.k_row_b);
            std::memcpy(exp_v.data() + size_t(dst_slot) * b.k_row_b,
                        exp_v.data() + size_t(src_slot) * b.k_row_b, b.k_row_b);
            if (b.kv_mode == 1) {
                std::memcpy(exp_ks.data() + size_t(dst_slot) * b.s_row_b,
                            exp_ks.data() + size_t(src_slot) * b.s_row_b, b.s_row_b);
                std::memcpy(exp_vs.data() + size_t(dst_slot) * b.s_row_b,
                            exp_vs.data() + size_t(src_slot) * b.s_row_b, b.s_row_b);
            }
        }
        const auto got_k = b.d_k->read<uint8_t>(b.h_k.size());
        const auto got_v = b.d_v->read<uint8_t>(b.h_v.size());
        CHECK(got_k == exp_k, "muse_kv_compact_all_layers K mismatch");
        CHECK(got_v == exp_v, "muse_kv_compact_all_layers V mismatch");
        if (b.kv_mode == 1) {
            const auto got_ks = b.d_ks->read<uint8_t>(b.h_ks.size());
            const auto got_vs = b.d_vs->read<uint8_t>(b.h_vs.size());
            CHECK(got_ks == exp_ks, "muse_kv_compact_all_layers K scale mismatch");
            CHECK(got_vs == exp_vs, "muse_kv_compact_all_layers V scale mismatch");
        }
    }

    // Invalid path / argument rejection checks.
    auto expect_invalid = [](auto&& fn, const char* what) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, what);
    };
    const p::PolyCommitPath bad_dup = {{0, 2, 2, 5}};
    const p::PolyCommitPath bad_dec = {{0, 5, 3}};
    const p::PolyCommitPath bad_oob = {{0, 16}};
    const p::PolyCommitPath bad_neg = {{0, -1}};
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 4, bad_dup, st); },
                   "duplicate path idx must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 3, bad_dec, st); },
                   "non-increasing path idx must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 2, bad_oob, st); },
                   "out-of-range path idx>=16 must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 2, bad_neg, st); },
                   "negative path idx must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 0, n_kv, kHd, pos0, 2, path, st); },
                   "n_layers==0 must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 0, path, st); },
                   "n_keep==0 must throw");
    expect_invalid([&] { p::muse_kv_compact_all_layers(descs.data(), 1, n_kv, kHd, pos0, 17, path, st); },
                   "n_keep==17 must throw");

    std::printf("  [Test 3] 52-layer mixed compaction (39 SWA wrap + 13 Global Q8/NVFP4/FP16) + validation PASS\n");
}

// ---- Test 4: Batch DF2 `<C>`/`<C>:<R>` parsing, C=16 auto-W policy, MuseGlimmer Tree16 policy + E2E ----
void test_policy_and_e2e(const std::string& tmp) {
    std::printf("[Test 4] Batch DF2 `<C>`/`<C>:<R>` parsing, C=16 auto-W, MuseGlimmer Tree16 policy & E2E...\n");

    // 4A. Pure STRATA_METAL_MUSE_BATCH_DF2 `<C>` / `<C>:<R>` parsing
    {
        auto chk = [](const char* raw, int exp_en, int exp_c, int exp_r, const char* msg) {
            const p::MuseBatchDf2EnvSpec s = p::parse_metal_muse_batch_df2_env(raw);
            CHECK(s.enabled == exp_en && s.max_c == exp_c && s.max_r == exp_r, msg);
        };
        chk(nullptr,   -1, 0, 0, "null env must defer to tier default");
        chk("",        -1, 0, 0, "empty env must defer to tier default");
        chk("   ",     -1, 0, 0, "whitespace env must defer to tier default");
        chk("0",        0, 0, 0, "'0' must disable");
        chk("off",      0, 0, 0, "'off' must disable");
        chk("FALSE",    0, 0, 0, "'FALSE' must disable");
        chk("1",        1, 0, 0, "'1' must enable with default caps (0 -> 8/64)");
        chk("on",       1, 0, 0, "'on' must enable with default caps");
        chk("TRUE",     1, 0, 0, "'TRUE' must enable with default caps");
        chk("16",       1, 16, 0, "'16' must enable with max_c=16, default max_r");
        chk(" 16:32 ",  1, 16, 32, "'16:32' must enable with max_c=16, max_r=32");
        chk("16:48",    1, 16, 48, "'16:48' must enable with max_c=16, max_r=48");
        chk("16:64",    1, 16, 64, "'16:64' must enable with max_c=16, max_r=64");
        chk("16:128",   1, 16, 64, "'16:128' must clamp max_r to 64");
        chk("16:4",     1, 16, 16, "'16:4' must clamp max_r to 16");
        chk("100:48",   1, 65, 48, "'100:48' must clamp max_c to 65");
        chk("0:32",     0, 0, 0, "'0:32' must fail closed");
        chk("16:0",     0, 0, 0, "'16:0' must fail closed");
        chk("16:",      0, 0, 0, "'16:' must fail closed");
        chk(":32",      0, 0, 0, "':32' must fail closed");
        chk("-16",      0, 0, 0, "'-16' must fail closed");
        chk("16:32:4",  0, 0, 0, "'16:32:4' must fail closed");
        chk("abc",      0, 0, 0, "'abc' must fail closed");
    }

    // 4B. C=16 auto-W policy checks (max_r=32 -> W=1, max_r=48 -> W=2, max_r=64 -> W=3)
    {
        CHECK(p::muse_batch_df2_auto_w_policy(16, 32, 0, false, true) == 1, "C=16 max_r=32 -> W=1");
        CHECK(p::muse_batch_df2_auto_w_policy(16, 48, 0, false, true) == 2, "C=16 max_r=48 -> W=2");
        CHECK(p::muse_batch_df2_auto_w_policy(16, 64, 0, false, true) == 3, "C=16 max_r=64 -> W=3");
        CHECK(p::muse_batch_df2_auto_w_policy(16, 64, 0, true,  true) == 3, "C=16 Ultra max_r=64 -> W=3");
        CHECK(p::muse_batch_df2_auto_w_policy(8,  64, 0, false, true) == 3, "C=8 unchanged W=3");
    }

    // 4C. Live MuseGlimmer Tree16 policy checks + C=16 env caps + E2E Tree16 greedy & residual parity
    struct CleanupGuard {
        ~CleanupGuard() {
            p::MuseGlimmer::set_metal_tree16_for_test(-1);
            p::MuseGlimmer::set_metal_batch_df2_caps_for_test(-1, -1, -1);
            p::set_metal_muse_batch_df2_for_test(-1);
            p::metal_attn_q8_mpp_set_override(-1);
            p::metal_attn_nvfp4_mpp_set_override(-1);
            p::dflash2_draw_context().clear();
        }
    } cguard;

    MuseSpec sp;
    sp.n_layer = 4;       // 3 SWA + 1 Global
    sp.n_embd = 512;      // DFlash2 requires hidden_size % 512 == 0
    sp.n_ff = 512;
    sp.n_head = 16;
    sp.n_kv = 2;          // 8:1 GQA (within 4..32)
    sp.head_dim = 128;    // required for Metal 4 MPP attention
    sp.n_rot = 128;
    sp.n_vocab = 256;
    sp.window = 32;
    const auto w = generate_muse_weights(sp, 20260404u);
    const std::string gguf = join_path(tmp, "muse_tree16_e2e.gguf");
    write_muse_gguf(gguf, w);

    const std::string df2_dir = join_path(tmp, "df2_b16_r512");
    build_synthetic_df2_dir(df2_dir, sp.n_embd, sp.n_vocab, /*block_size=*/16, /*taps=*/{0, 2},
                            20260405u, nullptr, /*num_heads=*/4, /*num_kv_heads=*/2,
                            /*inter=*/512, /*grp=*/32, /*sliding_window=*/128);

    // Default OFF check (STRATA_METAL_TREE_VERIFY unset -> tree16_verify_supported() == false)
    {
        ScopedEnvVar env_tv("STRATA_METAL_TREE_VERIFY", "");
        p::MuseGlimmer::set_metal_tree16_for_test(-1);
        p::Options o;
        o.model = gguf;
        o.draft_model = df2_dir;
        o.draft = true;
        o.window = 0;
        o.max_context = 128;
        o.prompt_batch = 32;
        o.kv_format = p::KvFmt::kQ8_0;
        o.metal_optimize = true;
        auto e = p::Engine::open(o);
        CHECK(!e->tree16_verify_supported(), "MuseGlimmer Tree16 MUST default to OFF when env unset");
        CHECK(!e->tree16_residual_enabled(), "MuseGlimmer Tree16 residual MUST default to OFF");
        CHECK(e->tree16_window_cap() == 0, "MuseGlimmer tree16_window_cap must be 0 when OFF");
    }

    // Batch DF2 C=16 env caps check via STRATA_METAL_MUSE_BATCH_DF2=16:32 / 16:48 / 16:64 / 16
    {
        p::set_metal_muse_batch_df2_for_test(-1);
        p::MuseGlimmer::set_metal_batch_df2_caps_for_test(-1, -1, -1);
        p::Options o;
        o.model = gguf;
        o.draft_model = df2_dir;
        o.draft = true;
        o.batch = 16;
        o.window = 0;
        o.max_context = 128;
        o.prompt_batch = 64;
        o.kv_format = p::KvFmt::kQ8_0;
        o.metal_optimize = true;
        {
            ScopedEnvVar env_b("STRATA_METAL_MUSE_BATCH_DF2", "1");
            auto e = p::Engine::open(o);
            auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "expected MuseGlimmer engine");
            CHECK(e->supports_batch_df2(), "STRATA_METAL_MUSE_BATCH_DF2=1 must enable batch_df2");
            CHECK(e->batch_df2_max_active_seqs() == 8, "STRATA_METAL_MUSE_BATCH_DF2=1 must keep default max_c=8");
            CHECK(mg->batch_window_rows_cap() == 64, "STRATA_METAL_MUSE_BATCH_DF2=1 must keep default max_r=64");
        }
        {
            ScopedEnvVar env_b("STRATA_METAL_MUSE_BATCH_DF2", "16:32");
            auto e = p::Engine::open(o);
            auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "expected MuseGlimmer engine");
            CHECK(e->supports_batch_df2(), "STRATA_METAL_MUSE_BATCH_DF2=16:32 must enable batch_df2");
            CHECK(e->batch_df2_max_active_seqs() == 16, "STRATA_METAL_MUSE_BATCH_DF2=16:32 -> max_c=16");
            CHECK(mg->batch_window_rows_cap() == 32, "STRATA_METAL_MUSE_BATCH_DF2=16:32 -> max_r=32");
        }
        {
            ScopedEnvVar env_b("STRATA_METAL_MUSE_BATCH_DF2", "16:48");
            auto e = p::Engine::open(o);
            auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "expected MuseGlimmer engine");
            CHECK(e->batch_df2_max_active_seqs() == 16 && mg->batch_window_rows_cap() == 48,
                  "STRATA_METAL_MUSE_BATCH_DF2=16:48 -> max_c=16, max_r=48");
        }
        {
            ScopedEnvVar env_b("STRATA_METAL_MUSE_BATCH_DF2", "16");
            auto e = p::Engine::open(o);
            auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "expected MuseGlimmer engine");
            CHECK(e->batch_df2_max_active_seqs() == 16 && mg->batch_window_rows_cap() == 64,
                  "STRATA_METAL_MUSE_BATCH_DF2=16 -> max_c=16, max_r=64");
        }
    }

    // Batch DF2 0-env tier graduation check (apple10-ultra-96g+ -> 16/32, apple10-64g+ -> 8/64,
    // AUTOTUNE=0 / FORCE_M3=1 rollbacks -> OFF/0/0, non-Apple10 M4 -> OFF/0/0).
    {
        struct ZeroEnvTierGuard {
            ~ZeroEnvTierGuard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
                md::set_metal_force_m3_override_for_test(-1);
                p::set_metal_muse_batch_df2_for_test(-1);
                p::MuseGlimmer::set_metal_batch_df2_caps_for_test(-1, -1, -1);
            }
        };

        p::set_metal_muse_batch_df2_for_test(-1);
        p::MuseGlimmer::set_metal_batch_df2_caps_for_test(-1, -1, -1);

        const md::MetalHwTopo orig_topo = md::hw_topo();
        auto make_synth_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t = orig_topo;
            t.is_apple10 = a10;
            t.is_apple11 = a11;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            t.from_iokit = false;
            return t;
        };
        const md::MetalHwTopo ultra_64c_256g = make_synth_topo(true,  false, 17, 64, 256);
        const md::MetalHwTopo pro_20c_64g    = make_synth_topo(true,  false, 17, 20,  64);
        const md::MetalHwTopo m4_10c_16g     = make_synth_topo(false, false, 16, 10,  16);

        p::Options o;
        o.model = gguf;
        o.draft_model = df2_dir;
        o.draft = true;
        o.batch = 16;
        o.window = 0;
        o.max_context = 128;
        o.prompt_batch = 64;
        o.kv_format = p::KvFmt::kQ8_0;
        o.metal_optimize = true;

        // 1. Cross-architecture safe (Apple9 + Apple10): open once on real host hw_topo() so no Apple10-only
        //    init/repack/warmup runs on an Apple9 host, then unset STRATA_METAL_MUSE_BATCH_DF2 and verify
        //    dynamic policy resolution across all 5 synthetic (hw_topo, autotune, force_m3) configurations.
        {
            std::unique_ptr<p::Engine> e;
            {
                ScopedEnvVar env_open("STRATA_METAL_MUSE_BATCH_DF2", "1");
                e = p::Engine::open(o);
            }
            auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
            CHECK(mg != nullptr, "expected MuseGlimmer engine (0-env dynamic matrix)");

            ZeroEnvTierGuard zguard;
            ScopedEnvVar env_unset("STRATA_METAL_MUSE_BATCH_DF2", nullptr);

            md::set_hw_topo_override_for_test(&ultra_64c_256g);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            CHECK(e->supports_batch_df2(), "0-env Ultra Muse must enable batch_df2");
            CHECK(e->batch_df2_max_active_seqs() == 16, "0-env Ultra Muse must resolve max_c=16");
            CHECK(mg->batch_window_rows_cap() == 32, "0-env Ultra Muse must resolve max_r=32");
            CHECK(e->step_windows_max_rows() == 32, "0-env Ultra Muse step_windows_max_rows must be 32");

            md::set_hw_topo_override_for_test(&pro_20c_64g);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            CHECK(e->supports_batch_df2(), "0-env Pro 64G Muse must enable batch_df2");
            CHECK(e->batch_df2_max_active_seqs() == 8, "0-env Pro 64G Muse must preserve max_c=8");
            CHECK(mg->batch_window_rows_cap() == 64, "0-env Pro 64G Muse must preserve max_r=64");
            CHECK(e->step_windows_max_rows() == 64, "0-env Pro 64G Muse step_windows_max_rows must be 64");

            md::set_hw_topo_override_for_test(&ultra_64c_256g);
            md::set_metal_autotune_override_for_test(0);
            md::set_metal_force_m3_override_for_test(0);
            CHECK(!e->supports_batch_df2(), "0-env Ultra AUTOTUNE=0 must disable batch_df2");
            CHECK(!e->steps_windows(), "0-env Ultra AUTOTUNE=0 must disable steps_windows");
            CHECK(e->batch_df2_max_active_seqs() == 0, "0-env Ultra AUTOTUNE=0 max_c must be 0");
            CHECK(mg->batch_window_rows_cap() == 0, "0-env Ultra AUTOTUNE=0 max_r must be 0");

            md::set_hw_topo_override_for_test(&ultra_64c_256g);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(1);
            CHECK(!e->supports_batch_df2(), "0-env Ultra FORCE_M3=1 must disable batch_df2");
            CHECK(!e->steps_windows(), "0-env Ultra FORCE_M3=1 must disable steps_windows");
            CHECK(e->batch_df2_max_active_seqs() == 0, "0-env Ultra FORCE_M3=1 max_c must be 0");
            CHECK(mg->batch_window_rows_cap() == 0, "0-env Ultra FORCE_M3=1 max_r must be 0");

            md::set_hw_topo_override_for_test(&m4_10c_16g);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            CHECK(!e->supports_batch_df2(), "0-env M4 16G Muse must keep batch_df2 OFF");
            CHECK(!e->steps_windows(), "0-env M4 16G Muse must keep steps_windows OFF");
            CHECK(e->batch_df2_max_active_seqs() == 0, "0-env M4 16G Muse max_c must be 0");
            CHECK(mg->batch_window_rows_cap() == 0, "0-env M4 16G Muse max_r must be 0");
        }

        // 2. Real Apple10 silicon only: exercise fresh cold 0-env Engine::open(o) allocation & sizing
        //    under apple10-ultra-96g+ (16/32, step_windows_max_rows=32) and apple10-64g+ (8/64).
        if (orig_topo.is_apple10) {
            ZeroEnvTierGuard zguard;
            ScopedEnvVar env_unset("STRATA_METAL_MUSE_BATCH_DF2", nullptr);
            {
                md::set_hw_topo_override_for_test(&ultra_64c_256g);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(0);
                auto e = p::Engine::open(o);
                auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
                CHECK(mg != nullptr, "expected MuseGlimmer engine (cold 0-env Ultra)");
                CHECK(e->supports_batch_df2(), "cold 0-env Ultra Muse must enable batch_df2");
                CHECK(e->batch_df2_max_active_seqs() == 16, "cold 0-env Ultra Muse must resolve max_c=16");
                CHECK(mg->batch_window_rows_cap() == 32, "cold 0-env Ultra Muse must resolve max_r=32");
                CHECK(e->step_windows_max_rows() == 32, "cold 0-env Ultra Muse step_windows_max_rows must be 32");
            }
            {
                md::set_hw_topo_override_for_test(&pro_20c_64g);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(0);
                auto e = p::Engine::open(o);
                auto* mg = dynamic_cast<p::MuseGlimmer*>(e.get());
                CHECK(mg != nullptr, "expected MuseGlimmer engine (cold 0-env Pro 64G)");
                CHECK(e->supports_batch_df2(), "cold 0-env Pro 64G Muse must enable batch_df2");
                CHECK(e->batch_df2_max_active_seqs() == 8, "cold 0-env Pro 64G Muse must preserve max_c=8");
                CHECK(mg->batch_window_rows_cap() == 64, "cold 0-env Pro 64G Muse must preserve max_r=64");
                CHECK(e->step_windows_max_rows() == 64, "cold 0-env Pro 64G Muse step_windows_max_rows must be 64");
            }
        }
    }

    // Real MuseGlimmer::draft_batch_blocks() multi-chunk (n=18 > max_chunk=16) + BatchDFlash2DrawContext
    // chunk_off/bounds/unary guard regression test (runs on both Apple9 and Apple10).
    {
        struct BatchLevTestGuard {
            ~BatchLevTestGuard() {
                p::metal_step_r256_set_override(-1);
                p::MuseGlimmer::set_metal_batch_df2_caps_for_test(-1, -1, -1);
                p::set_metal_muse_batch_df2_for_test(-1);
                p::batch_dflash2_draw_context().clear();
            }
        } bguard;

        // Force max_chunk == 16 so n = 18 deterministically executes two chunks (0..15 and 16..17).
        p::metal_step_r256_set_override(0);
        p::set_metal_muse_batch_df2_for_test(1);
        p::MuseGlimmer::set_metal_batch_df2_caps_for_test(20, 64, 0);

        p::Options o_mb;
        o_mb.model = gguf;
        o_mb.draft_model = df2_dir;
        o_mb.draft = true;
        o_mb.batch = 20;
        o_mb.window = 0;
        o_mb.max_context = 128;
        o_mb.prompt_batch = 64;
        o_mb.kv_format = p::KvFmt::kQ8_0;
        o_mb.metal_optimize = true;
        auto e_mb = p::Engine::open(o_mb);
        CHECK(e_mb != nullptr && e_mb->supports_batch_df2(),
              "MuseGlimmer batch_df2 must be enabled for multi-chunk Leviathan regression test");
        CHECK(e_mb->batch_df2_max_active_seqs() == 20, "expected max_c == 20 for multi-chunk test");

        constexpr int kN18 = 18;
        constexpr int kGuardSlots = 20;
        constexpr int kStride = 5;
        constexpr int kTopK = p::DFlash2Drafter::kTopK;
        constexpr int32_t kCanaryId = -999999;
        constexpr float kCanaryP = -77.0f;

        std::vector<int32_t> pfx12(12);
        for (size_t i = 0; i < pfx12.size(); ++i) {
            pfx12[i] = static_cast<int32_t>((i * 11u + 5u) % static_cast<size_t>(sp.n_vocab - 2) + 1u);
        }
        e_mb->bind(0);
        e_mb->reset();
        read_chunked(*e_mb, pfx12.data(), static_cast<int>(pfx12.size()));
        std::vector<int> dst_slots;
        dst_slots.reserve(static_cast<size_t>(kN18 - 1));
        for (int s = 1; s < kN18; ++s) dst_slots.push_back(s);
        e_mb->copy_seq_many(0, dst_slots);

        int seqs18[kN18]{};
        int32_t ancs18[kN18]{};
        for (int i = 0; i < kN18; ++i) {
            seqs18[i] = i;
            ancs18[i] = static_cast<int32_t>((i * 13 + 7) % (sp.n_vocab - 2) + 1);
        }

        auto fill_bctx_canaries = [&](p::BatchDFlash2DrawContext& bctx) {
            const size_t q_total = static_cast<size_t>(kGuardSlots) * static_cast<size_t>(kStride) *
                                   static_cast<size_t>(kTopK);
            for (size_t k = 0; k < q_total; ++k) {
                bctx.q_ids[k] = kCanaryId;
                bctx.q_p[k] = kCanaryP;
            }
            const size_t u_total = static_cast<size_t>(kGuardSlots) * static_cast<size_t>(kStride);
            for (size_t k = 0; k < u_total; ++k) bctx.unary_max[k] = kCanaryP;
        };

        auto verify_18_slots = [&](const p::BatchDFlash2DrawContext& bctx,
                                   const std::vector<int32_t>& drafts,
                                   const std::vector<float>& probs,
                                   const std::vector<int>& counts,
                                   const char* tag) {
            CHECK(bctx.chunk_off == 0, "MuseGlimmer::draft_batch_blocks must restore bctx.chunk_off == 0");
            CHECK(bctx.valid && bctx.unary_valid && !bctx.unary_failed,
                  "MuseGlimmer::draft_batch_blocks n=18 must set valid=true and unary_valid=true");
            CHECK(bctx.stride_d == kStride && bctx.top_k == kTopK, "bctx stride_d/top_k mismatch");
            const int nd = counts[0];
            CHECK(nd >= 1 && nd <= kStride, "expected nd >= 1 for n=18");
            for (int i = 0; i < kN18; ++i) {
                CHECK(counts[static_cast<size_t>(i)] == nd, "per-slot counts mismatch");
                const size_t q_base = static_cast<size_t>(i) * static_cast<size_t>(kStride) *
                                      static_cast<size_t>(kTopK);
                const size_t u_base = static_cast<size_t>(i) * static_cast<size_t>(kStride);
                if (bctx.draw_temp[i] <= 0.0f) {
                    // Greedy slot 0 must keep its q_ids/q_p canary intact (catches chunk 2 clobbering slot 0!).
                    for (size_t k = 0; k < static_cast<size_t>(kStride) * static_cast<size_t>(kTopK); ++k) {
                        CHECK(bctx.q_ids[q_base + k] == kCanaryId && bctx.q_p[q_base + k] == kCanaryP,
                              "greedy slot q slice clobbered (chunk_off missing?)");
                    }
                    for (int j = 0; j < kStride; ++j) {
                        CHECK(bctx.unary_max[u_base + static_cast<size_t>(j)] == 0.0f,
                              "greedy slot unary_max must be 0.0f");
                    }
                } else {
                    for (int j = 0; j < nd; ++j) {
                        const int32_t dtok = drafts[static_cast<size_t>(i) * static_cast<size_t>(kStride) +
                                                    static_cast<size_t>(j)];
                        const float dprob = probs[static_cast<size_t>(i) * static_cast<size_t>(kStride) +
                                                  static_cast<size_t>(j)];
                        CHECK(dtok >= 0 && dtok < sp.n_vocab, tag);
                        double q_sum = 0.0;
                        float max_qp = 0.0f;
                        bool found = false;
                        const size_t row = q_base + static_cast<size_t>(j) * static_cast<size_t>(kTopK);
                        for (int k = 0; k < kTopK; ++k) {
                            const int32_t qid = bctx.q_ids[row + static_cast<size_t>(k)];
                            const float qp = bctx.q_p[row + static_cast<size_t>(k)];
                            CHECK(qid >= 0 && qid < sp.n_vocab, "invalid q_id in multi-chunk MuseGlimmer output");
                            CHECK(std::isfinite(qp) && qp >= 0.0f && qp <= 1.0001f,
                                  "invalid q_p in multi-chunk MuseGlimmer output");
                            q_sum += static_cast<double>(qp);
                            if (qp > max_qp) max_qp = qp;
                            if (qid == dtok && qp > 0.0f) found = true;
                        }
                        CHECK(std::fabs(q_sum - 1.0) <= 1e-4, "sum(q_p) != 1.0 in multi-chunk MuseGlimmer output");
                        CHECK(found, "drafted token missing from q_ids in multi-chunk MuseGlimmer output");
                        if (std::fabs(bctx.draw_temp[i] - 1.0f) < 1e-6f) {
                            CHECK(std::fabs(max_qp - dprob) <= 1e-4f, "T=1 max(q_p) != out_prob");
                        }
                        const float um = bctx.unary_max[u_base + static_cast<size_t>(j)];
                        CHECK(std::isfinite(um) && um > 0.0f && um <= 1.0001f,
                              "invalid unary_max in multi-chunk MuseGlimmer output");
                    }
                    for (int j = nd; j < kStride; ++j) {
                        const size_t row = q_base + static_cast<size_t>(j) * static_cast<size_t>(kTopK);
                        for (int k = 0; k < kTopK; ++k) {
                            CHECK(bctx.q_ids[row + static_cast<size_t>(k)] == 0 &&
                                      bctx.q_p[row + static_cast<size_t>(k)] == 0.0f,
                                  "tail q_ids/q_p not zeroed");
                        }
                        CHECK(bctx.unary_max[u_base + static_cast<size_t>(j)] == 0.0f,
                              "tail unary_max not zeroed");
                    }
                }
            }
            for (int s = kN18; s < kGuardSlots; ++s) {
                const size_t q_base = static_cast<size_t>(s) * static_cast<size_t>(kStride) *
                                      static_cast<size_t>(kTopK);
                for (size_t k = 0; k < static_cast<size_t>(kStride) * static_cast<size_t>(kTopK); ++k) {
                    CHECK(bctx.q_ids[q_base + k] == kCanaryId && bctx.q_p[q_base + k] == kCanaryP,
                          "out-of-range tail slot q canary corrupted");
                }
                const size_t u_base = static_cast<size_t>(s) * static_cast<size_t>(kStride);
                for (int j = 0; j < kStride; ++j) {
                    CHECK(bctx.unary_max[u_base + static_cast<size_t>(j)] == kCanaryP,
                          "out-of-range tail slot unary_max canary corrupted");
                }
            }
        };

        // (a) n=18 > max_chunk(16): two chunks (0..15 and 16..17), mixed greedy slot 0 + stochastic slots 1..17.
        //     If muse_batch_df2_metal.hpp omitted chunk_off=off, chunk 2 clobbers slot 0/1 and leaves 16/17 canary!
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kN18;
            bctx.chunk_off = 0;
            for (int i = 0; i < kN18; ++i) {
                bctx.draw_temp[i] = (i == 0) ? 0.0f : ((i % 2 == 0) ? 1.0f : 0.8f);
                bctx.seed[i] = 0x33000000ull + static_cast<uint64_t>(i) * 97ull;
                bctx.counter[i] = 400ull + static_cast<uint64_t>(i) * 16ull;
            }
            fill_bctx_canaries(bctx);
            std::vector<int32_t> drafts(static_cast<size_t>(kN18 * kStride), -1);
            std::vector<float> probs(static_cast<size_t>(kN18 * kStride), -1.0f);
            std::vector<int> counts(static_cast<size_t>(kN18), 0);
            CHECK(e_mb->draft_batch_blocks(seqs18, ancs18, kN18, drafts.data(), probs.data(), kStride, counts.data()),
                  "MuseGlimmer::draft_batch_blocks(n=18) failed");
            verify_18_slots(bctx, drafts, probs, counts, "muse_n18_clean");
        }

        // (b1) Dirty entry bctx.chunk_off = 7 on normal return: chunk loop resets off=0,16 and ChunkOffGuard restores 0.
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.n_reqs = kN18;
            bctx.chunk_off = 7;
            for (int i = 0; i < kN18; ++i) {
                bctx.draw_temp[i] = (i == 0) ? 0.0f : 1.0f;
                bctx.seed[i] = 0x44000000ull + static_cast<uint64_t>(i) * 73ull;
                bctx.counter[i] = 600ull + static_cast<uint64_t>(i) * 16ull;
            }
            fill_bctx_canaries(bctx);
            std::vector<int32_t> drafts(static_cast<size_t>(kN18 * kStride), -1);
            std::vector<float> probs(static_cast<size_t>(kN18 * kStride), -1.0f);
            std::vector<int> counts(static_cast<size_t>(kN18), 0);
            CHECK(e_mb->draft_batch_blocks(seqs18, ancs18, kN18, drafts.data(), probs.data(), kStride, counts.data()),
                  "MuseGlimmer::draft_batch_blocks(n=18, dirty chunk_off=7) failed");
            verify_18_slots(bctx, drafts, probs, counts, "muse_n18_dirty_off");
        }

        // (b2) Dirty entry bctx.chunk_off = 7 on early-return invalid seq: resets chunk_off=0 & invalidates bctx.
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.valid = true;
            bctx.unary_valid = true;
            bctx.unary_failed = false;
            bctx.n_reqs = 2;
            bctx.chunk_off = 7;
            const int bad_seqs[2] = {-1, 0};
            std::vector<int32_t> drafts(static_cast<size_t>(2 * kStride), 0);
            std::vector<float> probs(static_cast<size_t>(2 * kStride), 0.0f);
            std::vector<int> counts(2, 0);
            CHECK(!e_mb->draft_batch_blocks(bad_seqs, ancs18, 2, drafts.data(), probs.data(), kStride, counts.data()),
                  "expected false for invalid seq");
            CHECK(bctx.chunk_off == 0 && !bctx.valid && !bctx.unary_valid && bctx.unary_failed,
                  "early-return invalid seq must reset chunk_off=0 and invalidate valid/unary_valid");
        }

        // (b3) Dirty entry bctx.chunk_off = 7 on early-return nd < 1 (slot 19 at max_context - 1 = 127).
        {
            std::vector<int32_t> p127(127);
            for (size_t i = 0; i < p127.size(); ++i) {
                p127[i] = static_cast<int32_t>((i * 7u + 3u) % static_cast<size_t>(sp.n_vocab - 2) + 1u);
            }
            e_mb->bind(19);
            e_mb->reset();
            read_chunked(*e_mb, p127.data(), static_cast<int>(p127.size()));

            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.valid = true;
            bctx.unary_valid = true;
            bctx.unary_failed = false;
            bctx.n_reqs = 2;
            bctx.chunk_off = 7;
            const int full_seqs[2] = {0, 19};
            std::vector<int32_t> drafts(static_cast<size_t>(2 * kStride), 0);
            std::vector<float> probs(static_cast<size_t>(2 * kStride), 0.0f);
            std::vector<int> counts(2, 0);
            CHECK(!e_mb->draft_batch_blocks(full_seqs, ancs18, 2, drafts.data(), probs.data(), kStride, counts.data()),
                  "expected false when seq at max_context - 1 yields nd < 1");
            CHECK(bctx.chunk_off == 0 && !bctx.valid && !bctx.unary_valid && bctx.unary_failed,
                  "early-return nd < 1 must reset chunk_off=0 and invalidate valid/unary_valid");
        }

        // (c1) bctx.n_reqs != n mismatch: deactivates & invalidates bctx, resets chunk_off=0, falls back cleanly.
        {
            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.valid = true;
            bctx.unary_valid = true;
            bctx.unary_failed = false;
            bctx.n_reqs = 4;  // mismatch vs n=2
            bctx.chunk_off = 5;
            std::vector<int32_t> drafts(static_cast<size_t>(2 * kStride), 0);
            std::vector<float> probs(static_cast<size_t>(2 * kStride), 0.0f);
            std::vector<int> counts(2, 0);
            CHECK(e_mb->draft_batch_blocks(seqs18, ancs18, 2, drafts.data(), probs.data(), kStride, counts.data()),
                  "n_reqs mismatch should fall back to greedy drafting cleanly");
            CHECK(!bctx.active && !bctx.valid && !bctx.unary_valid && bctx.unary_failed && bctx.chunk_off == 0,
                  "bctx.n_reqs != n must deactivate and invalidate bctx (valid/unary_valid) and reset chunk_off");
        }

        // (c2) n > BatchDFlash2DrawContext::kMaxReqs: deactivates & invalidates bctx and resets chunk_off=0.
        {
            constexpr int kOverMax = p::BatchDFlash2DrawContext::kMaxReqs + 1;
            std::vector<int> seqs65(static_cast<size_t>(kOverMax), -1);
            std::vector<int32_t> ancs65(static_cast<size_t>(kOverMax), 1);
            std::vector<int32_t> drafts65(static_cast<size_t>(kOverMax * kStride), 0);
            std::vector<float> probs65(static_cast<size_t>(kOverMax * kStride), 0.0f);
            std::vector<int> counts65(static_cast<size_t>(kOverMax), 0);

            p::BatchDFlash2DrawGuard guard;
            auto& bctx = p::batch_dflash2_draw_context();
            bctx.active = true;
            bctx.capture_unary = true;
            bctx.valid = true;
            bctx.unary_valid = true;
            bctx.unary_failed = false;
            bctx.n_reqs = kOverMax;
            bctx.chunk_off = 9;
            CHECK(!e_mb->draft_batch_blocks(seqs65.data(), ancs65.data(), kOverMax,
                                            drafts65.data(), probs65.data(), kStride, counts65.data()),
                  "n > kMaxReqs with invalid seq must return false");
            CHECK(!bctx.active && !bctx.valid && !bctx.unary_valid && bctx.unary_failed && bctx.chunk_off == 0,
                  "n > kMaxReqs must deactivate and invalidate bctx (valid/unary_valid) and reset chunk_off");
        }

        std::printf("  [Test 4b] MuseGlimmer::draft_batch_blocks() n=18 multi-chunk + chunk_off/bounds guards PASS\n");
    }

    if (!md::hw_topo().is_apple10) {
        std::printf("  [Test 4] non-Apple10 host: skipping Apple10 E2E Tree16 GPU run\n");
        return;
    }

    // Fail-closed on FP16 KV (requires swa_q8() i.e. Q8_0 or NVFP4 KV)
    {
        p::metal_attn_q8_mpp_set_override(1);
        p::MuseGlimmer::set_metal_tree16_for_test(2, 16, 3, 0.90f);
        p::Options o;
        o.model = gguf;
        o.draft_model = df2_dir;
        o.draft = true;
        o.window = 0;
        o.max_context = 128;
        o.prompt_batch = 32;
        o.kv_format = p::KvFmt::kFp16;
        o.metal_optimize = true;
        auto e = p::Engine::open(o);
        CHECK(!e->tree16_verify_supported(), "MuseGlimmer Tree16 must fail closed on FP16 KV");
    }

    // E2E Tree16 verify + non-linear KV compaction parity vs sequential decode (Q8_0 & NVFP4 KV, eager & graph)
    p::metal_attn_q8_mpp_set_override(1);
    p::metal_attn_nvfp4_mpp_set_override(1);
    const std::vector<int32_t> prompt = {3, 17, 5, 42, 11, 29, 8, 53, 1, 24, 37, 61, 14, 2, 48, 19};
    const p::PolyTreeSpec16 ts = make_branching_tree16();
    // Pick a non-contiguous DFS path from root 0 into an off-spine branch: 0 -> node_b -> child -> ...
    // Let's find the deepest non-contiguous path in `ts` (where idx[k] != k for some k).
    p::PolyCommitPath cpath{};
    int path_len = 0;
    {
        int best_leaf = -1;
        int best_dep = -1;
        for (int i = 1; i < int(ts.n); ++i) {
            // Check if node i has any non-contiguous ancestor jump
            bool non_contig = false;
            for (int d = 0; d <= int(ts.depth[i]); ++d) {
                if (int(ts.anc[i][d]) != d) non_contig = true;
            }
            if (non_contig && int(ts.depth[i]) > best_dep) {
                best_dep = int(ts.depth[i]);
                best_leaf = i;
            }
        }
        CHECK(best_leaf > 0 && best_dep >= 2, "expected non-contiguous branch of depth >= 2");
        path_len = best_dep + 1;
        for (int d = 0; d < path_len; ++d) cpath.idx[d] = int8_t(ts.anc[best_leaf][d]);
    }

    int32_t tree_toks[16] = {};
    for (int i = 0; i < 16; ++i) tree_toks[i] = int32_t((i * 7 + 5) % (sp.n_vocab - 2) + 1);
    const int32_t follow_tok = 23;

    for (p::KvFmt fmt : {p::KvFmt::kQ8_0, p::KvFmt::kNvfp4}) {
        p::MuseGlimmer::set_metal_tree16_for_test(2, 16, 3, 0.90f);
        p::Options o;
        o.model = gguf;
        o.draft_model = df2_dir;
        o.draft = true;
        o.window = 0;
        o.max_context = 128;
        o.prompt_batch = 32;
        o.kv_format = fmt;
        o.metal_optimize = true;
        o.graphs = true;

        auto e_tree = p::Engine::open(o);
        CHECK(e_tree->tree16_verify_supported(), "MuseGlimmer Tree16 must be supported on Apple10 Q8_0/NVFP4");
        CHECK(e_tree->tree16_residual_enabled(), "MuseGlimmer Tree16 residual must be enabled in mode=2");
        CHECK(e_tree->tree16_window_cap() == 16, "MuseGlimmer tree16_window_cap must be 16");

        // Verify set_tree16_request_allowed(false) fail-closed
        e_tree->set_tree16_request_allowed(false);
        CHECK(!e_tree->can_tree16_verify(16), "can_tree16_verify must be false when request_allowed=false");
        e_tree->set_tree16_request_allowed(true);
        CHECK(e_tree->can_tree16_verify(16), "can_tree16_verify(16) must be true when request_allowed=true");

        // Prefill prompt
        e_tree->eval(prompt.data(), int(prompt.size()), true);

        // Exercise greedy Tree16 draft (T=0) + block_tree16()
        p::dflash2_draw_context().clear();
        float dp0 = 0.0f;
        (void) e_tree->draft(tree_toks[0], 0, &dp0);
        const p::PolyTreeSpec16* bt16 = e_tree->block_tree16();
        CHECK(bt16 != nullptr && bt16->n == 16 && bt16->is_linear == 0,
              "MuseGlimmer greedy T=0 draft must emit 16-node non-linear PolyTreeSpec16");

        // Exercise residual Tree16 builder (T>0)
        p::dflash2_draw_context().temperature = 0.8f;
        (void) e_tree->draft(tree_toks[0], 0, &dp0);
        CHECK(e_tree->block_tree16() == nullptr, "block_tree16() must be null when T>0");
        p::SoloResidualTree16Result res_t16{};
        CHECK(e_tree->build_solo_residual_tree16(tree_toks[0], 16, 0.8f, 12345ULL, 1ULL, res_t16),
              "MuseGlimmer::build_solo_residual_tree16 must succeed");
        CHECK(res_t16.valid && res_t16.tree.n == 16, "residual tree16 must have 16 nodes");
        p::dflash2_draw_context().clear();

        // Run Tree16 window() with our known branching tree `ts`, verify EVERY node's logits against
        // an independent sequential reference along that node's exact root->node ancestor chain!
        e_tree->window(tree_toks, 16, nullptr, &ts);

        // Sequential reference engine (Tree16 OFF)
        p::MuseGlimmer::set_metal_tree16_for_test(0);
        p::Options o_ref = o;
        o_ref.draft = false;
        o_ref.draft_model.clear();
        o_ref.window = 1;
        o_ref.graphs = false;
        auto e_ref = p::Engine::open(o_ref);

        // Check logits of the accepted non-contiguous branch leaf AND a disjoint sibling node!
        float worst_win_err = 0.0f;
        for (int node_idx : {0, int(cpath.idx[path_len - 1]), 5, 15}) {
            e_ref->reset();
            e_ref->eval(prompt.data(), int(prompt.size()), false);
            const int dep = int(ts.depth[node_idx]);
            for (int d = 0; d <= dep; ++d) {
                const int32_t tk = tree_toks[ts.anc[node_idx][d]];
                e_ref->eval(&tk, 1, d == dep);
            }
            const auto ref_lg = read_logits(*e_ref);
            const auto got_lg = read_logits_of(*e_tree, node_idx);
            const float err = max_abs_diff_f32(got_lg, ref_lg);
            worst_win_err = std::max(worst_win_err, err);
            CHECK(argmax_of(got_lg) == argmax_of(ref_lg), "Tree16 node top1 diverged from sequential ref");
        }

        // Now commit the non-contiguous accepted path via keep(path_len, &cpath) (exercises 52-layer KV compaction
        // + DFlash2 landing compaction), then evaluate `follow_tok` and verify post-compaction parity!
        e_tree->keep(path_len, &cpath);
        e_tree->eval(&follow_tok, 1, true);
        const auto got_follow = read_logits(*e_tree);

        e_ref->reset();
        e_ref->eval(prompt.data(), int(prompt.size()), false);
        for (int d = 0; d < path_len; ++d) {
            const int32_t tk = tree_toks[cpath.idx[d]];
            e_ref->eval(&tk, 1, false);
        }
        e_ref->eval(&follow_tok, 1, true);
        const auto ref_follow = read_logits(*e_ref);
        const float follow_err = max_abs_diff_f32(got_follow, ref_follow);
        std::printf("  [E2E %s Tree16] window worst_err=%.5f, post-compact follow_err=%.5f (path_len=%d)\n",
                    fmt == p::KvFmt::kNvfp4 ? "NVFP4" : "Q8_0", worst_win_err, follow_err, path_len);
        const float tol = (fmt == p::KvFmt::kNvfp4) ? 5e-2f : 2e-2f;
        CHECK(worst_win_err < tol, "E2E Tree16 window logits diverged from sequential ref");
        CHECK(follow_err < tol, "E2E Tree16 post-compaction follow logits diverged from sequential ref");
        CHECK(argmax_of(got_follow) == argmax_of(ref_follow),
              "E2E Tree16 post-compaction follow top1 diverged from sequential ref");
    }

    // P0 regression: solo opt_.window < t (window=8, batch=0) with Tree16 max_nodes=16 in BOTH greedy (1) and
    // residual (2) modes must size h_at_/at_ via ro_verify_supported() and pass window()+keep() with zero OOB.
    for (int mode : {1, 2}) {
        p::MuseGlimmer::set_metal_tree16_for_test(mode, 16, 3, 0.90f);
        p::Options o_w8;
        o_w8.model = gguf;
        o_w8.draft_model = df2_dir;
        o_w8.draft = true;
        o_w8.window = 8;
        o_w8.batch = 0;
        o_w8.max_context = 128;
        o_w8.prompt_batch = 32;
        o_w8.kv_format = p::KvFmt::kQ8_0;
        o_w8.metal_optimize = true;
        o_w8.graphs = true;

        auto e_w8 = p::Engine::open(o_w8);
        CHECK(e_w8->tree16_verify_supported(), "window=8 batch=0 Tree16 must be supported");
        CHECK(e_w8->tree16_residual_enabled() == (mode == 2), "window=8 batch=0 residual flag mismatch");
        CHECK(e_w8->tree16_window_cap() == 16, "window=8 batch=0 tree16_window_cap must be 16");
        CHECK(e_w8->can_tree16_verify(16), "window=8 batch=0 can_tree16_verify(16) must be true");

        e_w8->eval(prompt.data(), int(prompt.size()), true);
        e_w8->window(tree_toks, 16, nullptr, &ts);

        p::MuseGlimmer::set_metal_tree16_for_test(0);
        p::Options o_ref = o_w8;
        o_ref.draft = false;
        o_ref.draft_model.clear();
        o_ref.window = 1;
        o_ref.graphs = false;
        auto e_ref = p::Engine::open(o_ref);

        float worst_err = 0.0f;
        for (int node_idx : {0, int(cpath.idx[path_len - 1]), 5, 15}) {
            e_ref->reset();
            e_ref->eval(prompt.data(), int(prompt.size()), false);
            const int dep = int(ts.depth[node_idx]);
            for (int d = 0; d <= dep; ++d) {
                const int32_t tk = tree_toks[ts.anc[node_idx][d]];
                e_ref->eval(&tk, 1, d == dep);
            }
            const auto ref_lg = read_logits(*e_ref);
            const auto got_lg = read_logits_of(*e_w8, node_idx);
            worst_err = std::max(worst_err, max_abs_diff_f32(got_lg, ref_lg));
            CHECK(argmax_of(got_lg) == argmax_of(ref_lg), "window=8 batch=0 Tree16 top1 diverged");
        }

        e_w8->keep(path_len, &cpath);
        e_w8->eval(&follow_tok, 1, true);
        const auto got_follow = read_logits(*e_w8);

        e_ref->reset();
        e_ref->eval(prompt.data(), int(prompt.size()), false);
        for (int d = 0; d < path_len; ++d) {
            const int32_t tk = tree_toks[cpath.idx[d]];
            e_ref->eval(&tk, 1, false);
        }
        e_ref->eval(&follow_tok, 1, true);
        const auto ref_follow = read_logits(*e_ref);
        const float follow_err = max_abs_diff_f32(got_follow, ref_follow);
        std::printf("  [E2E window=8 batch=0 mode=%d] window worst_err=%.5f, follow_err=%.5f\n",
                    mode, worst_err, follow_err);
        CHECK(worst_err < 2e-2f, "window=8 batch=0 Tree16 window logits diverged");
        CHECK(follow_err < 2e-2f, "window=8 batch=0 Tree16 follow logits diverged");
        CHECK(argmax_of(got_follow) == argmax_of(ref_follow), "window=8 batch=0 Tree16 follow top1 diverged");
    }

    // Fail-closed regression: tiny SWA ring (window_=4, rows_=8 -> ring_ = min(16, 4+8) = 12 < 16)
    // must fail closed in can_tree16_verify() without throwing in muse_kv_compact_all_layers.
    {
        MuseSpec sp_tiny = sp;
        sp_tiny.window = 4;
        const std::string gguf_tiny = join_path(tmp, "muse_tree16_tiny_ring.gguf");
        write_muse_gguf(gguf_tiny, generate_muse_weights(sp_tiny, 20260406u));
        p::MuseGlimmer::set_metal_tree16_for_test(2, 8, 3, 0.90f);
        p::Options o_tiny;
        o_tiny.model = gguf_tiny;
        o_tiny.draft_model = df2_dir;
        o_tiny.draft = true;
        o_tiny.window = 8;
        o_tiny.batch = 0;
        o_tiny.max_context = 16;
        o_tiny.prompt_batch = 8;
        o_tiny.kv_format = p::KvFmt::kQ8_0;
        o_tiny.metal_optimize = true;
        auto e_tiny = p::Engine::open(o_tiny);
        CHECK(e_tiny->tree16_verify_supported(), "tiny-ring engine should still report tree16_verify_supported");
        CHECK(e_tiny->tree16_window_cap() == 8, "tiny-ring engine tree16_window_cap must be 8");
        CHECK(!e_tiny->can_tree16_verify(4), "can_tree16_verify(4) must fail closed when ring_ < 16");
        CHECK(!e_tiny->can_tree16_verify(8), "can_tree16_verify(8) must fail closed when ring_ < 16");
    }

    // Non-finite float env fallback regression (NaN / inf must not poison tree16_decay_ / tree16_temp_).
    {
        p::MuseGlimmer::set_metal_tree16_for_test(-1);
        ScopedEnvVar env_tv("STRATA_METAL_TREE_VERIFY", "1");
        ScopedEnvVar env_mn("STRATA_METAL_TREE_MAX_N", "");
        ScopedEnvVar env_w("STRATA_POLY_TREE_WIDTH", "");
        ScopedEnvVar env_dec("STRATA_POLY_TREE_DECAY", "nan");
        ScopedEnvVar env_tmp("STRATA_POLY_TREE_TEMP", "inf");
        p::Options o_nan;
        o_nan.model = gguf;
        o_nan.draft_model = df2_dir;
        o_nan.draft = true;
        o_nan.window = 0;
        o_nan.batch = 0;
        o_nan.max_context = 128;
        o_nan.prompt_batch = 32;
        o_nan.kv_format = p::KvFmt::kQ8_0;
        o_nan.metal_optimize = true;
        auto e_nan = p::Engine::open(o_nan);
        CHECK(e_nan->tree16_verify_supported(), "non-finite env fallback engine must support Tree16");
        e_nan->eval(prompt.data(), int(prompt.size()), true);
        p::dflash2_draw_context().clear();
        float dp0 = 0.0f;
        (void) e_nan->draft(tree_toks[0], 0, &dp0);
        const p::PolyTreeSpec16* bt16 = e_nan->block_tree16();
        CHECK(bt16 != nullptr && bt16->n == 16 && bt16->is_linear == 0,
              "NaN/inf STRATA_POLY_TREE_DECAY/TEMP must fall back to defaults and emit valid 16-node tree");
    }

    std::printf("  [Test 4] PASS\n");
}

}  // namespace

int main() {
    strata::gpu::Stream st = nullptr;
    ck(strata::gpu::stream_create(&st));
    strata::gpu::metal::set_optimize(true);
    struct StreamGuard {
        strata::gpu::Stream s = nullptr;
        ~StreamGuard() {
            if (s) (void) strata::gpu::stream_destroy(s);
        }
    } sg{st};

    try {
        TempDir td("muse_tree16_a10_parity");
        test_muse_kv_compact_52_layers(st);
        if (md::hw_topo().is_apple10) {
            test_q8_mpp_tree16(st);
            test_nvfp4_mpp_tree16(st);
        } else {
            std::printf("poly_muse_tree16_a10_parity: non-Apple10 GPU; skipping Apple10 MPP Tests 1-2\n");
        }
        test_policy_and_e2e(td.path());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poly_muse_tree16_a10_parity FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("poly_muse_tree16_a10_parity: ALL PASS\n");
    return 0;
}
