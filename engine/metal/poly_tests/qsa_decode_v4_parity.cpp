// metal/poly_tests/qsa_decode_v4_parity.cpp - L1 parity, adversarial poison/isolation,
// topology whitelist, and Metal ICB Graph capture/replay tests for Apple10 Ultra QSA Decode V4:
//   - Part A: CoW & non-CoW Split-K Multi-Seq Decode V4 (qsa_a10_nvfp4_mpp_v4.metal)
//   - Part B: Solo Dense Tree16 cooperative s_lut Split-K (qsa_a10_dense_nvfp4.metal)
//
// Runs on ALL Macs:
//  - Policy, split-picker, non-Apple10 fail-closed 0-B checks, and Part B Solo Dense s_lut GPU
//    parity + ICB replay run on every Apple Silicon Mac (pure MSL, no Metal 4 dependency).
//  - Part A CoW Decode V4 GPU parity + ICB replay runs on Apple10 Metal 4 hosts.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_dense_nvfp4.hpp"
#include "../src/poly/qsa_a10_nvfp4_mpp.hpp"
#include "../src/poly/qsa_attend_a10_nvfp4.hpp"
#include "../src/poly/quantized.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <climits>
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

constexpr int kDim = 256;
constexpr int kNHead = 16;
constexpr int kNKv = 2;
constexpr int kDInner = kNHead * kDim;
constexpr float kScale = 0.0625f;  // 1 / sqrt(256)

struct StreamGuard {
    g::Stream s = nullptr;
    StreamGuard() { ck(g::stream_create(&s)); }
    ~StreamGuard() {
        if (s) {
            p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
            (void) g::stream_destroy(s);
        }
    }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

struct PolicyRestoreGuard {
    bool prev_opt = g::metal::optimize();
    ~PolicyRestoreGuard() {
        md::set_metal_qsa_decode_v4_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_dense_nvfp4_set_override(-1);
        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
        g::metal::set_optimize(prev_opt);
    }
};

struct MetricResult {
    float  max_abs = 0.0f;
    double cos_sim = 1.0;
    int    nonfin  = 0;
};

MetricResult compute_metrics(const float* got, const float* ref, size_t n) {
    MetricResult r{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++r.nonfin;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > r.max_abs) r.max_abs = d;
        dot += double(got[i]) * double(ref[i]);
        ng  += double(got[i]) * double(got[i]);
        nr  += double(ref[i]) * double(ref[i]);
    }
    if (ng == 0.0 && nr == 0.0) {
        r.cos_sim = (r.max_abs == 0.0f) ? 1.0 : 0.0;
    } else if (ng == 0.0 || nr == 0.0) {
        r.cos_sim = 0.0;
    } else {
        r.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    }
    return r;
}

int check_parity(const std::vector<float>& got, const std::vector<float>& ref,
                 const char* label, float max_abs_tol, double min_cos) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %-52s size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    const MetricResult r = compute_metrics(got.data(), ref.data(), ref.size());
    if (r.nonfin > 0 || r.max_abs > max_abs_tol || r.cos_sim < min_cos) {
        std::printf("FAIL %-52s max_abs=%.3e cos=%.8f nonfin=%d (tol=%.1e cos>=%.5f)\n",
                    label, r.max_abs, r.cos_sim, r.nonfin, max_abs_tol, min_cos);
        return 1;
    }
    return 0;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

inline size_t q8_1_row_bytes(int cols) noexcept {
    return size_t(cols >> 5) * 36ULL;
}

std::vector<float> decode_q8_1_rows(const std::vector<uint8_t>& raw, int rows, int d_inner) {
    const int nblk = d_inner >> 5;
    std::vector<float> out(size_t(rows) * size_t(d_inner), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + size_t(r) * size_t(nblk) * 36u;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* bp = rp + size_t(b) * 36u;
            uint16_t dh = 0;
            std::memcpy(&dh, bp, 2u);
            const float d = ggml_fp16_to_fp32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4u);
            for (int i = 0; i < 32; ++i) {
                out[size_t(r) * size_t(d_inner) + size_t(b * 32 + i)] = float(qs[i]) * d;
            }
        }
    }
    return out;
}

struct HostNvfp4Pool {
    int    n_cells = 0;
    int    n_kv    = 0;
    size_t rb      = 0;
    std::vector<uint8_t> k_data;
    std::vector<uint8_t> v_data;

    double get_k(int row, int kvh, int d) const {
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        const uint8_t* base = k_data.data() + size_t(row) * rb + size_t(kvh) * hb;
        const uint8_t byte = base[size_t(d >> 1)];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
        return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
    }

    double get_v(int row, int kvh, int d) const {
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        const uint8_t* base = v_data.data() + size_t(row) * rb + size_t(kvh) * hb;
        const uint8_t byte = base[size_t(d >> 1)];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
        return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
    }

    void poison_row(int row, uint8_t nib_byte, uint8_t sc_byte) {
        if (row < 0 || row >= n_cells) return;
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        for (int kh = 0; kh < n_kv; ++kh) {
            uint8_t* kp = k_data.data() + size_t(row) * rb + size_t(kh) * hb;
            uint8_t* vp = v_data.data() + size_t(row) * rb + size_t(kh) * hb;
            std::memset(kp, nib_byte, 128);
            std::memset(kp + 128, sc_byte, 16);
            std::memset(vp, nib_byte, 128);
            std::memset(vp + 128, sc_byte, 16);
        }
    }
};

HostNvfp4Pool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng, float amp = 0.6f) {
    HostNvfp4Pool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    kv.rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    kv.k_data.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    kv.v_data.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    std::uniform_real_distribution<float> fdist(-amp, amp);
    std::vector<float> tmp(kDim, 0.0f);
    for (int r = 0; r < n_cells; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.k_data.data() + size_t(r) * kv.rb + size_t(h) * hb);
            for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.v_data.data() + size_t(r) * kv.rb + size_t(h) * hb);
        }
    }
    if (n_cells > 0) {
        const uint8_t edge_sc[6] = {0x00u, 0x01u, 0x07u, 0x08u, 0x7Fu, 0x80u};
        for (int h = 0; h < n_kv; ++h) {
            uint8_t* kp = kv.k_data.data() + size_t(h) * hb;
            uint8_t* vp = kv.v_data.data() + size_t(h) * hb;
            for (int g = 0; g < 6; ++g) {
                kp[128u + size_t(g)] = edge_sc[g];
                vp[128u + size_t(g)] = edge_sc[5 - g];
            }
        }
    }
    return kv;
}

struct DevNvfp4Pool {
    Buffer k_buf;
    Buffer v_buf;
    explicit DevNvfp4Pool(const HostNvfp4Pool& h)
        : k_buf(std::max<size_t>(64, h.k_data.size())),
          v_buf(std::max<size_t>(64, h.v_data.size())) {
        k_buf.put(h.k_data.data(), h.k_data.size());
        v_buf.put(h.v_data.data(), h.v_data.size());
    }
};

std::vector<md::QsaA10SeqsGroupDesc> build_groups(const std::vector<md::QsaA10SeqsDevDesc>& hd) {
    std::vector<md::QsaA10SeqsGroupDesc> gs;
    const int n = int(hd.size());
    for (int r = 0; r < n; ) {
        const auto& d0 = hd[size_t(r)];
        int qt = 1;
        if (r + 1 < n) {
            const auto& d1 = hd[size_t(r + 1)];
            if (d1.k_data == d0.k_data && d1.v_data == d0.v_data &&
                d1.pfx_k_data == d0.pfx_k_data && d1.pfx_v_data == d0.pfx_v_data &&
                d1.pfx_len == d0.pfx_len) {
                qt = 2;
            }
        }
        md::QsaA10SeqsGroupDesc g{};
        g.k_data     = d0.k_data;
        g.v_data     = d0.v_data;
        g.pfx_k_data = (d0.pfx_len > 0) ? d0.pfx_k_data : nullptr;
        g.pfx_v_data = (d0.pfx_len > 0) ? d0.pfx_v_data : nullptr;
        g.pfx_len    = d0.pfx_len;
        g.row0       = r;
        g.qt         = qt;
        gs.push_back(g);
        r += qt;
    }
    return gs;
}

std::vector<float> cpu_ref_dense_tree16(const std::vector<float>& q,
                                        const HostNvfp4Pool* pfx, const HostNvfp4Pool* sfx,
                                        int pfx_len, const uint16_t* tree_masks,
                                        int64_t base_pos, int rows, int n_head, int n_kv, float scale) {
    const int G = n_head / n_kv;
    const int64_t n_valid = std::max<int64_t>(base_pos + rows, 0);
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(kDim), 0.0f);
    if (base_pos < 0 || n_valid <= 0) return out;
    std::vector<double> scores(static_cast<size_t>(n_valid));
    std::array<double, kDim> acc;
    for (int r = 0; r < rows; ++r) {
        const uint16_t mask = tree_masks[r];
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / G;
            const float* qr = q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            double m = -1e300;
            bool any = false;
            for (int64_t c = 0; c < n_valid; ++c) {
                bool vis = true;
                if (c >= base_pos) {
                    const uint32_t rel = uint32_t(c - base_pos);
                    vis = (rel < 16u) && (((mask >> rel) & 1u) != 0u);
                }
                if (!vis) {
                    scores[size_t(c)] = -1e300;
                    continue;
                }
                any = true;
                const bool in_pfx = (pfx_len > 0 && c < pfx_len);
                const int row = int(in_pfx ? c : (c - pfx_len));
                const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
                double dot = 0.0;
                if (kv != nullptr) {
                    for (int d = 0; d < kDim; ++d) dot += double(qr[d]) * kv->get_k(row, kh, d);
                }
                scores[size_t(c)] = dot * double(scale);
                if (scores[size_t(c)] > m) m = scores[size_t(c)];
            }
            if (!any) continue;
            double l = 0.0;
            acc.fill(0.0);
            for (int64_t c = 0; c < n_valid; ++c) {
                if (scores[size_t(c)] <= -1e299) continue;
                const double w = std::exp(scores[size_t(c)] - m);
                l += w;
                const bool in_pfx = (pfx_len > 0 && c < pfx_len);
                const int row = int(in_pfx ? c : (c - pfx_len));
                const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
                if (kv != nullptr) {
                    for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * kv->get_v(row, kh, d);
                }
            }
            float* dst = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            for (int d = 0; d < kDim; ++d) dst[d] = (l > 0.0) ? float(acc[size_t(d)] / l) : 0.0f;
        }
    }
    return out;
}

// ============================================================================
// Part 0: Policy, Split-Picker, Compile-Check, & Non-Apple10 Fail-Closed
// ============================================================================

int test_policy_and_compile(bool is_a10, bool has_m4) {
    PolicyRestoreGuard guard;
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // 1. V4 split schedule check on 64-core Ultra.
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(16,  8,   2, 2048, 64) == 16, "R=16 ng=8 -> s16");
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(24,  12,  2, 2048, 64) == 12, "R=24 ng=12 -> s12");
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(32,  16,  2, 2048, 64) == 8,  "R=32 ng=16 -> s8");
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(64,  32,  2, 2048, 64) == 4,  "R=64 ng=32 -> s4");
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(128, 64,  2, 2048, 64) == 2,  "R=128 ng=64 -> s2");
    expect(md::qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(256, 128, 2, 2048, 64) == 1,  "R=256 ng=128 -> s1");

    // 2. Pure-MSL Solo Dense Tree16 s_lut kernels compile on every Apple Silicon Mac.
    expect(md::qsa_a10_dense_nvfp4_tree16_slut_ready(), "dense tree16 slut pipelines must compile");
    expect(md::qsa_a10_dense_nvfp4_tree16_slut_fexp_ready(), "dense tree16 slut_fexp pipelines must compile");

    // 3. Non-Apple10 / non-Metal4Mpp must fail closed on V4 MPP with 0 GPU bytes allocated.
    if (!is_a10 || !has_m4) {
        const size_t alloc0 = g::metal::current_allocated_bytes();
        expect(!md::qsa_a10_nvfp4_mpp_v4_ready(), "non-Apple10/non-M4 must fail closed on V4 MPP ready()");
        expect(g::metal::current_allocated_bytes() == alloc0, "non-Apple10 V4 ready() must allocate 0 B");
    } else {
        expect(md::qsa_attend_a10_nvfp4_layout_probe_ok(), "Apple10 Metal 4 layout probe must pass");
        expect(md::qsa_a10_nvfp4_mpp_v4_ready(), "Apple10 Metal 4 V4 decode pipelines must compile");
    }

    std::printf("[%s] policy, split-picker, and pipeline compile\n", bad ? "FAIL" : "PASS");
    return bad;
}

// ============================================================================
// Part B: Solo Dense Tree16 s_lut Split Parity + Masked Poison + ICB
// ============================================================================

int test_part_b_solo_dense_slut(std::mt19937& rng) {
    PolicyRestoreGuard guard;
    StreamGuard sg;
    g::Stream s = sg.s;
    g::metal::set_optimize(true);

    int bad = 0;
    int n_cases = 0;

    constexpr int kMaxCells = 1280;
    const size_t part_floats = size_t(16) * size_t(kNHead) * size_t(32) * size_t(kDim + 2);

    HostNvfp4Pool h_main = make_nvfp4_pool(kMaxCells, kNKv, rng, 0.65f);
    HostNvfp4Pool h_pfx  = make_nvfp4_pool(600, kNKv, rng, 0.55f);

    // Build 4 canonical branching Tree16 topologies.
    p::PolyTreeSpec16 trees[4]{};
    const char* tnames[4] = {"lin4", "br8_bs2", "br12_bs5", "br16_bs7"};
    p::fill_linear_poly_tree16(&trees[0], 4);
    {
        const int8_t par8[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
        p::rebuild_poly_tree16_dfs(par8, 8, &trees[1]);
    }
    {
        const int8_t par12[12] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
        p::rebuild_poly_tree16_dfs(par12, 12, &trees[2]);
    }
    {
        const int8_t par16[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
        p::rebuild_poly_tree16_dfs(par16, 16, &trees[3]);
    }

    // 1. Adversarial masked-poison Tree16 check at solo_600 (pos=600) and pos=1024.
    //    Inject extreme magnitude (0x77 / 0x7E) AND NaN-scale (0x7F) into every masked-out
    //    tree slot [pos + j] for row 0 (which only sees bit 0) and into tail slots beyond pos + n.
    for (int64_t pos : {int64_t(600), int64_t(1024)}) {
        HostNvfp4Pool h_poison = h_main;
        // Branching tree of 8 nodes: slot 0 sees {0}; slot 4 sees {0, 4}; slots 1..3 are masked for row 4,
        // slots 4..7 are masked for rows 1..3. Inject extreme/NaN-scale poison in slots 8..15 (past n=8)
        // AND high-amplitude values in branch-specific slots so any mask leakage fails immediately!
        for (int tail = 8; tail < 16; ++tail) {
            h_poison.poison_row(int(pos) + tail, 0x77u, (tail & 1) ? 0x7Fu : 0x7Eu);
        }
        // Make sibling branch slots 3 & 5 high-amplitude so cross-branch mask leakage explodes error!
        h_poison.poison_row(int(pos) + 3, 0x77u, 0x58u);
        h_poison.poison_row(int(pos) + 5, 0xFFu, 0x58u);

        DevNvfp4Pool d_poison(h_poison);
        const int rows = 8;
        const size_t n_out = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(n_out, rng, -0.55f, 0.55f);
        Buffer d_q(h_q), d_part(part_floats * sizeof(float));
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        d_tree.put(&trees[1], sizeof(p::PolyTreeSpec16));
        Buffer d_base(n_out * sizeof(float)), d_slut(n_out * sizeof(float));

        const auto ref_cpu = cpu_ref_dense_tree16(
            h_q, nullptr, &h_poison, 0, trees[1].mask, pos, rows, kNHead, kNKv, kScale);

        for (int nsp : {4, 8, 16}) {
            for (bool fexp : {false, true}) {
                ck(g::memset_device(d_base.ptr, 0xFF, n_out * sizeof(float)));
                ck(g::memset_device(d_slut.ptr, 0xFF, n_out * sizeof(float)));
                const bool ok_b = md::qsa_a10_dense_nvfp4_raw(
                    d_q.as<float>(), d_poison.k_buf.as<uint8_t>(), d_poison.v_buf.as<uint8_t>(),
                    pos, rows, d_base.as<float>(), d_part.as<float>(), part_floats,
                    kDim, kNHead, kNKv, kScale, s, false, nullptr, 0, 0, nullptr, nullptr,
                    fexp, nsp, d_tree.as<p::PolyTreeSpec16>()->mask, /*use_slut=*/false);
                const bool ok_s = md::qsa_a10_dense_nvfp4_raw(
                    d_q.as<float>(), d_poison.k_buf.as<uint8_t>(), d_poison.v_buf.as<uint8_t>(),
                    pos, rows, d_slut.as<float>(), d_part.as<float>(), part_floats,
                    kDim, kNHead, kNKv, kScale, s, false, nullptr, 0, 0, nullptr, nullptr,
                    fexp, nsp, d_tree.as<p::PolyTreeSpec16>()->mask, /*use_slut=*/true);
                ck(g::stream_synchronize(s));
                if (!ok_b || !ok_s) {
                    std::printf("FAIL dense_slut poison pos=%lld s=%d fexp=%d: ok_b=%d ok_s=%d\n",
                                (long long) pos, nsp, int(fexp), int(ok_b), int(ok_s));
                    ++bad;
                    continue;
                }
                auto v_b = d_base.read<float>(n_out);
                auto v_s = d_slut.read<float>(n_out);
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "dense_slut_poison_vs_base pos=%lld s=%d fexp=%d",
                              (long long) pos, nsp, int(fexp));
                bad += check_parity(v_s, v_b, lbl, 1e-3f, 0.99999);
                std::snprintf(lbl, sizeof lbl, "dense_slut_poison_vs_cpu pos=%lld s=%d fexp=%d",
                              (long long) pos, nsp, int(fexp));
                bad += check_parity(v_s, ref_cpu, lbl, 1e-3f, 0.99999);
                ++n_cases;
            }
        }
    }

    // 2. Full topology x CoW x G=4 x alignment fail-closed matrix.
    DevNvfp4Pool d_main(h_main), d_pfx(h_pfx);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_tree(sizeof(p::PolyTreeSpec16));

    for (int ti = 0; ti < 4; ++ti) {
        const int rows = int(trees[ti].n);
        d_tree.put(&trees[ti], sizeof(p::PolyTreeSpec16));
        for (int n_head : {8, 16}) {  // G=4 (tests 256-thread coop loader with sg_id >= G) and G=8
            const size_t n_out = size_t(rows) * size_t(n_head) * size_t(kDim);
            auto h_q = rand_vec(n_out, rng, -0.55f, 0.55f);
            Buffer d_q(h_q), d_base(n_out * sizeof(float)), d_slut(n_out * sizeof(float));
            for (int cow = 0; cow <= 2; ++cow) {
                // cow=0: non-CoW; cow=1: 2-seg CoW (pfx_len=37); cow=2: prefix-only null-suffix CoW (pfx_len=513)
                const int64_t pos = (cow == 2) ? 450 : 600;
                p::QsaKv2Seg pfx{};
                const p::QsaKv2Seg* pfx_p = nullptr;
                const uint8_t* kp = d_main.k_buf.as<uint8_t>();
                const uint8_t* vp = d_main.v_buf.as<uint8_t>();
                const HostNvfp4Pool* h_pfx_p = nullptr;
                const HostNvfp4Pool* h_sfx_p = &h_main;
                int pl = 0;
                if (cow == 1) {
                    pfx.k_nvfp4 = d_pfx.k_buf.as<uint8_t>();
                    pfx.v_nvfp4 = d_pfx.v_buf.as<uint8_t>();
                    pfx.pfx_len = 37;
                    pfx_p = &pfx;
                    h_pfx_p = &h_pfx;
                    pl = 37;
                } else if (cow == 2) {
                    pfx.k_nvfp4 = d_pfx.k_buf.as<uint8_t>();
                    pfx.v_nvfp4 = d_pfx.v_buf.as<uint8_t>();
                    pfx.pfx_len = 513;
                    pfx_p = &pfx;
                    kp = nullptr;
                    vp = nullptr;
                    h_pfx_p = &h_pfx;
                    h_sfx_p = nullptr;
                    pl = 513;
                }
                const auto ref_cpu = cpu_ref_dense_tree16(
                    h_q, h_pfx_p, h_sfx_p, pl, trees[ti].mask, pos, rows, n_head, kNKv, kScale);
                for (bool fexp : {false, true}) {
                    ck(g::memset_device(d_slut.ptr, 0xFF, n_out * sizeof(float)));
                    const bool ok = md::qsa_a10_dense_nvfp4_raw(
                        d_q.as<float>(), kp, vp, pos, rows, d_slut.as<float>(),
                        d_part.as<float>(), part_floats, kDim, n_head, kNKv, kScale, s,
                        false, nullptr, 0, 0, nullptr, pfx_p, fexp, /*force_splits=*/8,
                        d_tree.as<p::PolyTreeSpec16>()->mask, /*use_slut=*/true);
                    ck(g::stream_synchronize(s));
                    if (!ok) {
                        std::printf("FAIL dense_slut %s G=%d cow=%d fexp=%d\n",
                                    tnames[ti], n_head / kNKv, cow, int(fexp));
                        ++bad;
                        continue;
                    }
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "dense_slut %s G=%d cow=%d fexp=%d",
                                  tnames[ti], n_head / kNKv, cow, int(fexp));
                    bad += check_parity(d_slut.read<float>(n_out), ref_cpu, lbl, 1e-3f, 0.99999);
                    ++n_cases;
                }
            }
        }
    }

    // 3. Unaligned (+4 B) KV pointer with use_slut=true must fail closed to baseline 0-TGSM cleanly.
    {
        const int rows = 8;
        const size_t n_out = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(n_out, rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_out(n_out * sizeof(float));
        Buffer d_k_pad(h_main.k_data.size() + 16), d_v_pad(h_main.v_data.size() + 16);
        std::vector<uint8_t> kpad(h_main.k_data.size() + 16, 0u);
        std::vector<uint8_t> vpad(h_main.v_data.size() + 16, 0u);
        std::memcpy(kpad.data() + 4, h_main.k_data.data(), h_main.k_data.size());
        std::memcpy(vpad.data() + 4, h_main.v_data.data(), h_main.v_data.size());
        d_k_pad.put(kpad.data(), kpad.size());
        d_v_pad.put(vpad.data(), vpad.size());
        d_tree.put(&trees[1], sizeof(p::PolyTreeSpec16));

        const auto ref_cpu = cpu_ref_dense_tree16(
            h_q, nullptr, &h_main, 0, trees[1].mask, 600, rows, kNHead, kNKv, kScale);
        ck(g::memset_device(d_out.ptr, 0xFF, n_out * sizeof(float)));
        const bool ok = md::qsa_a10_dense_nvfp4_raw(
            d_q.as<float>(), d_k_pad.as<uint8_t>() + 4, d_v_pad.as<uint8_t>() + 4,
            600, rows, d_out.as<float>(), d_part.as<float>(), part_floats,
            kDim, kNHead, kNKv, kScale, s, false, nullptr, 0, 0, nullptr, nullptr,
            /*fexp=*/true, /*force_splits=*/8, d_tree.as<p::PolyTreeSpec16>()->mask, /*use_slut=*/true);
        ck(g::stream_synchronize(s));
        if (!ok) {
            std::printf("FAIL dense_slut unaligned +4 B fail-closed returned false\n");
            ++bad;
        } else {
            bad += check_parity(d_out.read<float>(n_out), ref_cpu, "dense_slut_unaligned_fallback", 1e-3f, 0.99999);
        }
    }

    // 4. Metal ICB capture & 3x replay via public q4_qsa_a10_dense_nvfp4_tree16_try with V4 enabled
    //    and live d_tree16_->mask + *at mutation between replays (0 B allocated inside capture).
    {
        const int rows = 8;
        const size_t n_out = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(n_out, rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_out(n_out * sizeof(float)), d_at(sizeof(long long));

        md::MetalHwTopo a10u{};
        a10u.is_apple10 = true;
        a10u.gpu_gen = 17;
        a10u.gpu_cores = 64;
        a10u.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&a10u);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_qsa_decode_v4_override_for_test(1);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_dense_nvfp4_set_override(1);
        p::q4_qsa_a10_dense_nvfp4_warm_pipelines();

        long long cur_at = 600;
        d_at.put(&cur_at, sizeof(cur_at));
        d_tree.put(&trees[1], sizeof(p::PolyTreeSpec16));

        const size_t alloc0 = g::metal::current_allocated_bytes();
        g::Graph graph = nullptr;
        ck(g::begin_capture(s));
        const bool cap_ok = p::q4_qsa_a10_dense_nvfp4_tree16_try(
            d_q.as<float>(), d_main.k_buf.as<uint8_t>(), d_main.v_buf.as<uint8_t>(),
            777, rows, d_out.as<float>(), d_part.as<float>(), part_floats,
            kDim, kNHead, kNKv, kScale, s, d_at.as<long long>(), kMaxCells, 0, nullptr,
            d_tree.as<p::PolyTreeSpec16>()->mask);
        ck(g::end_capture(s, &graph));
        const size_t alloc1 = g::metal::current_allocated_bytes();
        if (!cap_ok || !graph || alloc1 != alloc0) {
            std::printf("FAIL dense_slut ICB capture: cap_ok=%d graph=%p alloc %zu->%zu\n",
                        int(cap_ok), (void*) graph, alloc0, alloc1);
            ++bad;
            if (graph) (void) g::graph_destroy(graph);
        } else {
            g::GraphExec exec = nullptr;
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            p::PolyTreeSpec16 alt8{};
            p::fill_linear_poly_tree16(&alt8, 8);
            const p::PolyTreeSpec16* mtrees[2] = {&trees[1], &alt8};
            const long long mpos[2] = {600, 1024};
            for (int mi = 0; mi < 2; ++mi) {
                d_tree.put(mtrees[mi], sizeof(p::PolyTreeSpec16));
                d_at.put(&mpos[mi], sizeof(long long));
                const auto ref_cpu = cpu_ref_dense_tree16(
                    h_q, nullptr, &h_main, 0, mtrees[mi]->mask, mpos[mi], rows, kNHead, kNKv, kScale);
                std::vector<float> first_rep;
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_device(d_out.ptr, 0xFF, n_out * sizeof(float)));
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read<float>(n_out);
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "dense_slut_icb mi=%d rep=%d", mi, rep);
                    if (rep == 0) {
                        bad += check_parity(got, ref_cpu, lbl, 1e-3f, 0.99999);
                        first_rep = std::move(got);
                    } else if (std::memcmp(got.data(), first_rep.data(), n_out * sizeof(float)) != 0) {
                        std::printf("FAIL %s: replay not bit-exact\n", lbl);
                        ++bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(exec));
        }
    }

    std::printf("[%s] Part B Solo Dense Tree16 s_lut (%d matrix cases + poison + ICB)\n",
                bad ? "FAIL" : "PASS", n_cases);
    return bad;
}

// ============================================================================
// Part A: CoW & Non-CoW Decode V4 Parity, Adversarial Poison/Isolation, & ICB
// ============================================================================

int test_part_a_cow_decode_v4(std::mt19937& rng) {
    PolicyRestoreGuard guard;
    StreamGuard sg;
    g::Stream s = sg.s;
    g::metal::set_optimize(true);

    int bad = 0;

    // 1. Adversarial Suite 1: sorted_poison_cow (R=24, 4 seqs x 6 rows, pfx_len=4096, sfx_len=64,
    //    K_sel=2048..2051 odd tails, poisoned unselected prefix/suffix rows, empty row, even_contam==0.0,
    //    across splits s1, s4, s8, s12, s16).
    {
        constexpr int kPfxLen = 4096;
        constexpr int kSfxLen = 64;
        constexpr int kNSeqs  = 4;
        constexpr int kM      = 6;
        constexpr int kRows   = kNSeqs * kM;  // 24
        constexpr int kSelCap = 2051;
        const size_t out_n    = size_t(kRows) * size_t(kDInner);

        HostNvfp4Pool h_pfx = make_nvfp4_pool(kPfxLen, kNKv, rng, 0.55f);
        // Poison odd-numbered unselected blocks in prefix & suffix with extreme magnitude + NaN scale.
        for (int b = 1; b < kPfxLen / 4; b += 4) {
            for (int c = 0; c < 4; ++c) h_pfx.poison_row(b * 4 + c, 0x77u, (c & 1) ? 0x7Fu : 0x7Eu);
        }
        std::vector<HostNvfp4Pool> h_sfx;
        std::vector<std::unique_ptr<DevNvfp4Pool>> d_sfx;
        for (int sq = 0; sq < kNSeqs; ++sq) {
            h_sfx.push_back(make_nvfp4_pool(kSfxLen, kNKv, rng, 0.55f));
            for (int t = 48; t < kSfxLen; ++t) {
                h_sfx.back().poison_row(t, 0x77u, (t & 1) ? 0x7Fu : 0x7Eu);
            }
            d_sfx.push_back(std::make_unique<DevNvfp4Pool>(h_sfx.back()));
        }
        DevNvfp4Pool d_pfx(h_pfx);

        // Build clean block pool (excluding poisoned blocks b % 4 == 1).
        std::vector<int> clean_blks;
        for (int b = 0; b < kPfxLen / 4; ++b) {
            if ((b & 3) != 1) clean_blks.push_back(b);
        }
        for (int b = 0; b < 48 / 4; ++b) {
            clean_blks.push_back((kPfxLen / 4) + b);
        }

        auto h_q = rand_vec(out_n, rng, -0.55f, 0.55f);
        std::vector<int32_t> h_ids(size_t(kRows) * size_t(kSelCap), -1);
        std::vector<int32_t> h_cnt(size_t(kRows), 0);
        std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(kRows));
        std::vector<const void*> kv_refs = {d_pfx.k_buf.ptr, d_pfx.v_buf.ptr};
        for (int sq = 0; sq < kNSeqs; ++sq) {
            kv_refs.push_back(d_sfx[size_t(sq)]->k_buf.ptr);
            kv_refs.push_back(d_sfx[size_t(sq)]->v_buf.ptr);
        }

        for (int sq = 0; sq < kNSeqs; ++sq) {
            for (int m = 0; m < kM; ++m) {
                const int r = sq * kM + m;
                h_descs[size_t(r)].k_data     = d_sfx[size_t(sq)]->k_buf.ptr;
                h_descs[size_t(r)].v_data     = d_sfx[size_t(sq)]->v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = d_pfx.k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = d_pfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_len    = kPfxLen;

                int32_t* dst = h_ids.data() + size_t(r) * size_t(kSelCap);
                if (r == 5) {
                    // Empty row: must output exact 0.0f without affecting sibling row 4.
                    h_cnt[size_t(r)] = 0;
                    continue;
                }
                if (r == 0) {
                    // Row 0 (even) selects a clean subset of 512 blocks (2048 tokens) strictly disjoint
                    // from high-amplitude blocks selected ONLY by row 1 (odd) to test even_contam == 0.0!
                    int w = 0;
                    for (int i = 0; i < 512 && i < int(clean_blks.size()); ++i) {
                        const int t0 = clean_blks[size_t(i)] * 4;
                        for (int c = 0; c < 4; ++c) dst[w++] = t0 + c;
                    }
                    h_cnt[size_t(r)] = w;
                } else {
                    int w = 0;
                    const int off = (r * 13) % int(clean_blks.size() - 512);
                    for (int i = 0; i < 512; ++i) {
                        const int t0 = clean_blks[size_t(off + i)] * 4;
                        for (int c = 0; c < 4; ++c) dst[w++] = t0 + c;
                    }
                    // Add 0..3 odd tail tokens (4096+44 .. 4096+46) to stress blk4 -> pmerge handoff!
                    const int tail = r % 4;
                    for (int c = 0; c < tail; ++c) dst[w++] = kPfxLen + 44 + c;
                    // Sort & deduplicate to keep strictly increasing.
                    std::sort(dst, dst + w);
                    w = int(std::unique(dst, dst + w) - dst);
                    h_cnt[size_t(r)] = w;
                }
            }
        }
        auto h_groups = build_groups(h_descs);

        // Single-row qt=1 descriptor for row 0 isolation check (even_contam == 0.0!).
        md::QsaA10SeqsGroupDesc solo_g0 = h_groups[0];
        solo_g0.qt = 1;

        const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(kRows, kNKv);
        const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(kRows);
        const size_t part_fl = size_t(kRows) * size_t(kNHead) * 16u * size_t(kDim + 2);
        Buffer d_q(h_q), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_v3(out_n * sizeof(float)), d_v4(out_n * sizeof(float)), d_solo(size_t(kDInner) * sizeof(float));

        for (int nsp : {1, 4, 8, 12, 16}) {
            ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_v4.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_solo.ptr, 0xFF, size_t(kDInner) * sizeof(float)));

            const bool ok3 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                kv_refs.data(), kv_refs.size(), kRows, /*use_cow=*/true,
                d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v3.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
            const bool ok4 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                h_groups.data(), int(h_groups.size()), kv_refs.data(), kv_refs.size(),
                kRows, /*use_cow=*/true, d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v4.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
            // Solo row 0 with identical split count & row 0's own ids (qt=1).
            const bool ok_solo = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                &solo_g0, 1, kv_refs.data(), kv_refs.size(),
                1, /*use_cow=*/true, d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_solo.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
            ck(g::stream_synchronize(s));
            if (!ok3 || !ok4 || !ok_solo) {
                std::printf("FAIL sorted_poison_cow s=%d: ok3=%d ok4=%d ok_solo=%d\n",
                            nsp, int(ok3), int(ok4), int(ok_solo));
                ++bad;
                continue;
            }
            auto v3 = d_v3.read<float>(out_n);
            auto v4 = d_v4.read<float>(out_n);
            auto vs = d_solo.read<float>(kDInner);

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "sorted_poison_cow_vs_v3 s=%d", nsp);
            bad += check_parity(v4, v3, lbl, 5e-4f, 0.99999);

            // Empty row 5 must be exact 0.0f.
            float empty_ma = 0.0f;
            for (int i = 0; i < kDInner; ++i) {
                empty_ma = std::max(empty_ma, std::fabs(v4[size_t(5) * size_t(kDInner) + size_t(i)]));
            }
            if (empty_ma != 0.0f) {
                std::printf("FAIL sorted_poison_cow s=%d: empty_row_max_abs=%.3e (expect 0.0)\n", nsp, empty_ma);
                ++bad;
            }

            // Even-row isolation check (row 0 paired with row 1 vs solo row 0): must match cleanly.
            // Note: when n1 == n0 with identical split boundaries, paired row 0 vs solo row 0 has
            // max_abs == 0.0 for s1; for multi-split with differing row1 boundaries, compare against V3 row0
            // (identical split boundaries!) to verify zero cross-row contamination (even_contam == 0.0).
            if (nsp == 1) {
                const MetricResult ec = compute_metrics(v4.data(), vs.data(), kDInner);
                if (ec.nonfin > 0 || ec.max_abs > 1e-6f) {
                    std::printf("FAIL sorted_poison_cow s=1 even_contam=%.3e\n", ec.max_abs);
                    ++bad;
                }
            }
        }

        // Exact even_contam == 0.0 check: pair row 0 (clean) with row 1 (clean vs poisoned 0x77/0x7E/0x7F
        // blocks strictly above max(ids0), keeping row 0's split boundaries identical) -> verify row 0 is
        // bit-identical (even_contam == 0.0f) across splits s8, s12, s16!
        {
            std::vector<int32_t> iso_ids(size_t(2) * size_t(kSelCap), -1);
            std::vector<int32_t> iso_ids2(size_t(2) * size_t(kSelCap), -1);
            std::vector<int32_t> iso_cnt = {128, 128};
            for (int i = 0; i < 128; ++i) {
                const int r0_tok = clean_blks[size_t(i / 4)] * 4 + (i & 3);
                iso_ids[size_t(i)] = r0_tok;
                iso_ids2[size_t(i)] = r0_tok;
                iso_ids[size_t(kSelCap) + size_t(i)] = clean_blks[size_t(100 + i / 4)] * 4 + (i & 3);
                // Blocks b = 201 + 4*(i/4) all satisfy (b & 3) == 1 -> poisoned with 0x77 / 0x7E / 0x7F.
                const int pb = 201 + 4 * (i / 4);
                iso_ids2[size_t(kSelCap) + size_t(i)] = pb * 4 + (i & 3);
            }
            Buffer di_ids(iso_ids.size() * sizeof(int32_t));
            Buffer di_cnt(iso_cnt.size() * sizeof(int32_t));
            di_cnt.put(iso_cnt.data(), iso_cnt.size() * sizeof(int32_t));
            Buffer d_pair(size_t(2) * size_t(kDInner) * sizeof(float));
            Buffer d_pair2(size_t(2) * size_t(kDInner) * sizeof(float));
            Buffer d_pair_v3(size_t(2) * size_t(kDInner) * sizeof(float));
            for (int nsp : {8, 12, 16}) {
                di_ids.put(iso_ids.data(), iso_ids.size() * sizeof(int32_t));
                ck(g::memset_device(d_pair.ptr, 0xFF, size_t(2) * size_t(kDInner) * sizeof(float)));
                ck(g::memset_device(d_pair_v3.ptr, 0xFF, size_t(2) * size_t(kDInner) * sizeof(float)));
                md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                    &h_groups[0], 1, kv_refs.data(), kv_refs.size(),
                    2, true, di_ids.as<int32_t>(), kSelCap, di_cnt.as<int32_t>(),
                    nullptr, nullptr, d_pair.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b,
                    &h_groups[0], 1, kv_refs.data(), kv_refs.size(),
                    2, true, di_ids.as<int32_t>(), kSelCap, di_cnt.as<int32_t>(),
                    nullptr, nullptr, d_pair_v3.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                ck(g::stream_synchronize(s));
                auto vp4 = d_pair.read<float>(2 * kDInner);
                auto vp3 = d_pair_v3.read<float>(2 * kDInner);

                // Re-run with row 1 pointing at poisoned 0x77/0x7E/0x7F blocks while row 0 stays unchanged;
                // confirm row 0 is BIT-EXACT (even_contam == 0.0f) with zero NaN/Inf!
                di_ids.put(iso_ids2.data(), iso_ids2.size() * sizeof(int32_t));
                ck(g::memset_device(d_pair2.ptr, 0xFF, size_t(2) * size_t(kDInner) * sizeof(float)));
                md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                    &h_groups[0], 1, kv_refs.data(), kv_refs.size(),
                    2, true, di_ids.as<int32_t>(), kSelCap, di_cnt.as<int32_t>(),
                    nullptr, nullptr, d_pair2.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                ck(g::stream_synchronize(s));
                auto vp4_2 = d_pair2.read<float>(2 * kDInner);
                const MetricResult ec = compute_metrics(vp4_2.data(), vp4.data(), kDInner);
                if (ec.nonfin > 0 || ec.max_abs != 0.0f) {
                    std::printf("FAIL even_contam s=%d: max_abs=%.3e nonfin=%d (expect 0.0)\n",
                                nsp, ec.max_abs, ec.nonfin);
                    ++bad;
                }
                const MetricResult v3c = compute_metrics(vp4.data(), vp3.data(), 2 * kDInner);
                if (v3c.nonfin > 0 || v3c.max_abs > 5e-4f || v3c.cos_sim < 0.99999) {
                    std::printf("FAIL even_contam vs v3 s=%d: max_abs=%.3e cos=%.8f\n",
                                nsp, v3c.max_abs, v3c.cos_sim);
                    ++bad;
                }
            }
        }
    }

    // 2. Adversarial Suite 2: unsorted_dup_neg (R=1,3,16,25 odd qt=1 tail, unsorted, duplicates,
    //    negative -1/-7/INT_MIN, all-invalid row, non-aligned sorted rows, splits s8/s12/s16)
    //    + Suite 2b: prefix-only null-suffix CoW INT_MAX contract vs V3 and exact CPU FP64.
    {
        constexpr int kPfxLen = 512;
        constexpr int kSfxLen = 128;
        constexpr int kSelCap = 300;
        HostNvfp4Pool h_pfx = make_nvfp4_pool(kPfxLen, kNKv, rng, 0.55f);
        HostNvfp4Pool h_sfx = make_nvfp4_pool(kSfxLen, kNKv, rng, 0.55f);
        DevNvfp4Pool d_pfx(h_pfx), d_sfx(h_sfx);
        const void* kv_refs[4] = {d_pfx.k_buf.ptr, d_pfx.v_buf.ptr, d_sfx.k_buf.ptr, d_sfx.v_buf.ptr};

        for (int rows : {1, 3, 16, 25}) {
            const size_t out_n = size_t(rows) * size_t(kDInner);
            auto h_q = rand_vec(out_n, rng, -0.55f, 0.55f);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(kSelCap), -1);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            std::uniform_int_distribution<int> id_dist(0, kPfxLen + kSfxLen - 1);

            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)] = {d_sfx.k_buf.ptr, d_sfx.v_buf.ptr, d_pfx.k_buf.ptr, d_pfx.v_buf.ptr, kPfxLen, 0};
                int32_t* dst = h_ids.data() + size_t(r) * size_t(kSelCap);
                const int mode = r % 6;
                if (mode == 0) {
                    // Unsorted + duplicates + negative sentinels (-1, INT_MIN)
                    const int cnt = 73;
                    for (int j = 0; j < cnt; ++j) {
                        if (j % 11 == 0) dst[j] = -1;
                        else if (j % 17 == 0) dst[j] = INT_MIN;
                        else if (j % 7 == 0 && j > 0) dst[j] = dst[j - 1];
                        else dst[j] = id_dist(rng);
                    }
                    h_cnt[size_t(r)] = cnt;
                } else if (mode == 1) {
                    // Strictly sorted but NOT block-4 aligned (odd length 65)
                    std::vector<int32_t> tmp(65);
                    for (int j = 0; j < 65; ++j) tmp[size_t(j)] = id_dist(rng);
                    std::sort(tmp.begin(), tmp.end());
                    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                    h_cnt[size_t(r)] = int32_t(tmp.size());
                    std::memcpy(dst, tmp.data(), tmp.size() * sizeof(int32_t));
                } else if (mode == 2) {
                    // All-invalid negative non-empty row (must output exact 0.0f)
                    for (int j = 0; j < 37; ++j) dst[j] = (j & 1) ? -7 : INT_MIN;
                    h_cnt[size_t(r)] = 37;
                } else if (mode == 3) {
                    // Tiny odd row (cnt=3)
                    dst[0] = 5; dst[1] = 17; dst[2] = kPfxLen + 3;
                    h_cnt[size_t(r)] = 3;
                } else if (mode == 4) {
                    // Empty row (cnt=0)
                    h_cnt[size_t(r)] = 0;
                } else {
                    // Sorted block-4 + 1 tail token (cnt=129)
                    for (int b = 0; b < 32; ++b) {
                        const int t0 = b * 8;
                        for (int c = 0; c < 4; ++c) dst[b * 4 + c] = t0 + c;
                    }
                    dst[128] = kPfxLen + 11;
                    h_cnt[size_t(r)] = 129;
                }
            }
            auto h_groups = build_groups(h_descs);
            const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
            const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(rows);
            const size_t part_fl = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_q(h_q), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_v3(out_n * sizeof(float)), d_v4(out_n * sizeof(float));

            for (int nsp : {8, 12, 16}) {
                ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_v4.ptr, 0xFF, out_n * sizeof(float)));
                const bool ok3 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                    kv_refs, 4u, rows, true, d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v3.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                const bool ok4 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                    h_groups.data(), int(h_groups.size()), kv_refs, 4u, rows, true,
                    d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v4.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                ck(g::stream_synchronize(s));
                if (!ok3 || !ok4) {
                    std::printf("FAIL unsorted_dup_neg R=%d s=%d: ok3=%d ok4=%d\n",
                                rows, nsp, int(ok3), int(ok4));
                    ++bad;
                    continue;
                }
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "unsorted_dup_neg R=%d s=%d", rows, nsp);
                bad += check_parity(d_v4.read<float>(out_n), d_v3.read<float>(out_n), lbl, 5e-4f, 0.99999);
            }
        }

        // 2b. Prefix-only null-suffix CoW (k_sfx == v_sfx == nullptr) INT_MAX contract:
        //     INT_MAX must bypass sorted merge into sequential fallback and contribute active zero K/V
        //     (matching V3 qdev, qsa_a10.metal, and exact CPU FP64).
        {
            constexpr int kImRows   = 6;
            constexpr int kImSelCap = 64;
            const size_t out_n      = size_t(kImRows) * size_t(kDInner);
            auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> h_cnt = {2, 4, 40, 40, 17, 3};
            std::vector<int32_t> h_ids(size_t(kImRows) * size_t(kImSelCap), -1);

            // Group 0 (r=0,1): r=0 strictly sorted {0, INT_MAX}; r=1 strictly sorted {0, 3, 7, 15}
            h_ids[0 * kImSelCap + 0] = 0;
            h_ids[0 * kImSelCap + 1] = INT_MAX;
            h_ids[1 * kImSelCap + 0] = 0;
            h_ids[1 * kImSelCap + 1] = 3;
            h_ids[1 * kImSelCap + 2] = 7;
            h_ids[1 * kImSelCap + 3] = 15;
            // Group 1 (r=2,3): both rows strictly sorted with INT_MAX at slot 39
            for (int r = 2; r < 4; ++r) {
                for (int j = 0; j < 39; ++j) {
                    h_ids[size_t(r) * size_t(kImSelCap) + size_t(j)] = j * 11 + (r - 2);
                }
                h_ids[size_t(r) * size_t(kImSelCap) + 39] = INT_MAX;
            }
            // Group 2 (r=4,5): r=4 unsorted + negative + INT_MAX; r=5 all INT_MAX
            for (int j = 0; j < 17; ++j) {
                int32_t v = (j * 29) % kPfxLen;
                if (j == 3) v = -1;
                else if (j == 7) v = INT_MIN;
                else if (j == 11) v = INT_MAX;
                h_ids[4 * kImSelCap + j] = v;
            }
            h_ids[5 * kImSelCap + 0] = INT_MAX;
            h_ids[5 * kImSelCap + 1] = INT_MAX;
            h_ids[5 * kImSelCap + 2] = INT_MAX;

            std::vector<md::QsaA10SeqsDevDesc> h_descs(kImRows);
            for (int r = 0; r < kImRows; ++r) {
                h_descs[size_t(r)] = {nullptr, nullptr, d_pfx.k_buf.ptr, d_pfx.v_buf.ptr, kPfxLen, 0};
            }
            const void* pfx_only_refs[2] = {d_pfx.k_buf.ptr, d_pfx.v_buf.ptr};
            auto h_groups = build_groups(h_descs);

            // Exact FP64 CPU reference where cell >= pfx_len with null suffix contributes zero K and zero V.
            std::vector<float> ref_cpu(out_n, 0.0f);
            const int G = kNHead / kNKv;
            for (int r = 0; r < kImRows; ++r) {
                const float* q_row  = h_q.data() + size_t(r) * size_t(kDInner);
                const int32_t* rids = h_ids.data() + size_t(r) * size_t(kImSelCap);
                const int cnt       = h_cnt[size_t(r)];
                for (int h = 0; h < kNHead; ++h) {
                    const int kh = h / G;
                    const float* qp = q_row + size_t(h) * size_t(kDim);
                    std::vector<double> scores(size_t(cnt), -std::numeric_limits<double>::infinity());
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = rids[j];
                        if (cell < 0) continue;
                        double dot = 0.0;
                        if (cell < kPfxLen) {
                            for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * h_pfx.get_k(cell, kh, d);
                        }
                        scores[size_t(j)] = dot * double(kScale);
                        mx = std::max(mx, scores[size_t(j)]);
                    }
                    if (!std::isfinite(mx)) continue;
                    double denom = 0.0;
                    std::array<double, kDim> acc{};
                    acc.fill(0.0);
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = rids[j];
                        if (cell < 0) continue;
                        const double w = std::exp(scores[size_t(j)] - mx);
                        denom += w;
                        if (cell < kPfxLen) {
                            for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * h_pfx.get_v(cell, kh, d);
                        }
                    }
                    float* dst = ref_cpu.data() + (size_t(r) * size_t(kNHead) + size_t(h)) * size_t(kDim);
                    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                    for (int d = 0; d < kDim; ++d) dst[d] = float(acc[size_t(d)] * inv);
                }
            }

            const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(kImRows, kNKv);
            const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(kImRows);
            const size_t part_fl = size_t(kImRows) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_q(h_q), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_v3(out_n * sizeof(float)), d_v4(out_n * sizeof(float));

            for (int nsp : {1, 4, 8, 12, 16}) {
                ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_v4.ptr, 0xFF, out_n * sizeof(float)));
                const bool ok3 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                    pfx_only_refs, 2u, kImRows, true, d_ids.as<int32_t>(), kImSelCap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v3.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                const bool ok4 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                    h_groups.data(), int(h_groups.size()), pfx_only_refs, 2u, kImRows, true,
                    d_ids.as<int32_t>(), kImSelCap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v4.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, nsp, true);
                ck(g::stream_synchronize(s));
                if (!ok3 || !ok4) {
                    std::printf("FAIL null_sfx_intmax s=%d: ok3=%d ok4=%d\n", nsp, int(ok3), int(ok4));
                    ++bad;
                    continue;
                }
                auto v3 = d_v3.read<float>(out_n);
                auto v4 = d_v4.read<float>(out_n);
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "null_sfx_intmax_vs_v3 s=%d", nsp);
                bad += check_parity(v4, v3, lbl, 5e-4f, 0.99999);
                std::snprintf(lbl, sizeof lbl, "null_sfx_intmax_vs_cpu s=%d", nsp);
                bad += check_parity(v4, ref_cpu, lbl, 2e-3f, 0.99999);
            }
        }
    }

    // 3. Non-CoW (pfx==nullptr), null-suffix CoW, G=4, large R=140 (non-inline d_groups > 64) +
    //    K_sel=3072 (> 2048), all 3 merge output modes (out_f32, out_xh, q8_out), and +4 B alignment guard.
    {
        constexpr int kCells = 3200;
        HostNvfp4Pool h_kv = make_nvfp4_pool(kCells, kNKv, rng, 0.55f);
        DevNvfp4Pool d_kv(h_kv);
        const void* kv_refs[2] = {d_kv.k_buf.ptr, d_kv.v_buf.ptr};

        // 3a. Non-CoW + K_sel=3072 + all 3 output modes (out_f32, out_xh, q8_out).
        {
            const int rows = 16;
            const int sel_cap = 3075;
            const size_t out_n = size_t(rows) * size_t(kDInner);
            const size_t q8_b  = size_t(rows) * q8_1_row_bytes(kDInner);
            auto h_q  = rand_vec(out_n, rng, -0.5f, 0.5f);
            auto h_qg = rand_vec(size_t(rows) * size_t(2 * kDInner), rng, -1.2f, 1.2f);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
            std::vector<int32_t> h_cnt(size_t(rows), 3072);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)] = {d_kv.k_buf.ptr, d_kv.v_buf.ptr, nullptr, nullptr, 0, 0};
                int32_t* dst = h_ids.data() + size_t(r) * size_t(sel_cap);
                for (int j = 0; j < 3072; ++j) dst[j] = j;
                if (r & 1) { dst[3072] = 3072; h_cnt[size_t(r)] = 3073; }
            }
            auto h_groups = build_groups(h_descs);
            const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
            const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(rows);
            const size_t part_fl = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_q(h_q), d_qg(h_qg), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_v3_f(out_n * sizeof(float)), d_v4_f(out_n * sizeof(float));
            Buffer d_v3_xh(out_n * sizeof(uint16_t)), d_v4_xh(out_n * sizeof(uint16_t));
            Buffer d_v3_q8(q8_b), d_v4_q8(q8_b);

            const bool ok3f = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                kv_refs, 2u, rows, /*use_cow=*/false, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v3_f.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            const bool ok4f = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                h_groups.data(), int(h_groups.size()), kv_refs, 2u, rows, /*use_cow=*/false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v4_f.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            const bool ok3x = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                kv_refs, 2u, rows, /*use_cow=*/false, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_v3_xh.ptr, nullptr, nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            const bool ok4x = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                h_groups.data(), int(h_groups.size()), kv_refs, 2u, rows, /*use_cow=*/false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_v4_xh.ptr, nullptr, nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            const bool ok3q = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, h_groups.data(), int(h_groups.size()),
                kv_refs, 2u, rows, /*use_cow=*/false, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), nullptr, nullptr, d_v3_q8.ptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            const bool ok4q = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                h_groups.data(), int(h_groups.size()), kv_refs, 2u, rows, /*use_cow=*/false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), nullptr, nullptr, d_v4_q8.ptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 16, true);
            ck(g::stream_synchronize(s));
            if (!ok3f || !ok4f || !ok3x || !ok4x || !ok3q || !ok4q) {
                std::printf("FAIL non_cow_ksel3072 launch failed\n");
                ++bad;
            } else {
                bad += check_parity(d_v4_f.read<float>(out_n), d_v3_f.read<float>(out_n),
                                    "non_cow_ksel3072_f32", 5e-4f, 0.99999);
                auto x3u = d_v3_xh.read<uint16_t>(out_n);
                auto x4u = d_v4_xh.read<uint16_t>(out_n);
                std::vector<float> x3(out_n), x4(out_n);
                for (size_t i = 0; i < out_n; ++i) {
                    x3[i] = ggml_fp16_to_fp32(x3u[i]);
                    x4[i] = ggml_fp16_to_fp32(x4u[i]);
                }
                bad += check_parity(x4, x3, "non_cow_ksel3072_xh", 1e-3f, 0.99999);
                auto q3 = decode_q8_1_rows(d_v3_q8.read<uint8_t>(q8_b), rows, kDInner);
                auto q4 = decode_q8_1_rows(d_v4_q8.read<uint8_t>(q8_b), rows, kDInner);
                bad += check_parity(q4, q3, "non_cow_ksel3072_q8", 2e-2f, 0.9999);
            }
        }

        // 3b. Non-inline large batch (R=140 -> n_groups=70 > 64) + R=256 (n_groups=128) + G=4 spot-check.
        for (int rows : {140, 256}) {
            const int n_head = (rows == 140) ? 8 : 16;  // test G=4 at R=140, G=8 at R=256
            const int d_in = n_head * kDim;
            const int sel_cap = 256;
            const size_t out_n = size_t(rows) * size_t(d_in);
            auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
            std::vector<int32_t> h_cnt(size_t(rows), 128);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                // Even groups use prefix-only null-suffix CoW; odd groups use full 2-seg CoW.
                const bool null_sfx = ((r / 2) & 1) == 0;
                h_descs[size_t(r)] = {
                    null_sfx ? nullptr : d_kv.k_buf.ptr,
                    null_sfx ? nullptr : d_kv.v_buf.ptr,
                    d_kv.k_buf.ptr, d_kv.v_buf.ptr, 512, 0
                };
                int32_t* dst = h_ids.data() + size_t(r) * size_t(sel_cap);
                const int b0 = (r % 16) * 4;
                for (int j = 0; j < 128; ++j) dst[j] = b0 + j;
            }
            auto h_groups = build_groups(h_descs);
            const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
            const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(rows);
            const size_t part_fl = size_t(rows) * size_t(n_head) * 4u * size_t(kDim + 2);
            Buffer d_q(h_q), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_grp(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_grp.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            Buffer d_v3(out_n * sizeof(float)), d_v4(out_n * sizeof(float));
            ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_v4.ptr, 0xFF, out_n * sizeof(float)));

            const bool ok3 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_grp.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs, 2u, rows, true, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v3.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, n_head, kNKv, kScale, s, 2, true);
            const bool ok4 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                d_grp.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs, 2u, rows, true, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_v4.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, n_head, kNKv, kScale, s, 2, true);
            ck(g::stream_synchronize(s));
            if (!ok3 || !ok4) {
                std::printf("FAIL non_inline R=%d G=%d: ok3=%d ok4=%d\n", rows, n_head / kNKv, int(ok3), int(ok4));
                ++bad;
            } else {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "non_inline R=%d G=%d ng=%zu", rows, n_head / kNKv, h_groups.size());
                bad += check_parity(d_v4.read<float>(out_n), d_v3.read<float>(out_n), lbl, 5e-4f, 0.99999);
            }
        }
        // 3c. Unaligned (+4 B) KV pointer must fail closed in raw V4 and fall back cleanly to V3 in try().
        {
            const int rows = 4;
            const int sel_cap = 64;
            const size_t out_n = size_t(rows) * size_t(kDInner);
            auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
            std::vector<int32_t> h_cnt(size_t(rows), 32);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < 32; ++j) h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = j;
            }
            std::vector<uint8_t> kpad(h_kv.k_data.size() + 16, 0u);
            std::vector<uint8_t> vpad(h_kv.v_data.size() + 16, 0u);
            std::memcpy(kpad.data() + 4, h_kv.k_data.data(), h_kv.k_data.size());
            std::memcpy(vpad.data() + 4, h_kv.v_data.data(), h_kv.v_data.size());
            Buffer dk_pad(kpad.size()), dv_pad(vpad.size());
            dk_pad.put(kpad.data(), kpad.size());
            dv_pad.put(vpad.data(), vpad.size());
            const void* ku = static_cast<const uint8_t*>(dk_pad.ptr) + 4;
            const void* vu = static_cast<const uint8_t*>(dv_pad.ptr) + 4;
            const void* urefs[2] = {ku, vu};
            std::vector<md::QsaA10SeqsDevDesc> udescs(size_t(rows), {ku, vu, nullptr, nullptr, 0, 0});
            auto ugroups = build_groups(udescs);
            const size_t qh_b    = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
            const size_t flags_b = md::qsa_a10_nvfp4_mpp_row_flags_bytes(rows);
            const size_t part_fl = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_q(h_q), d_qh(qh_b), d_flags(flags_b), d_part(part_fl * sizeof(float));
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_out(out_n * sizeof(float));
            Buffer d_out_ref(out_n * sizeof(float));
            ck(g::memset_device(d_out.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_ref.ptr, 0xFF, out_n * sizeof(float)));

            const bool raw_v4_ok = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_flags.ptr, flags_b,
                ugroups.data(), int(ugroups.size()), urefs, 2u, rows, false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s, 4, true);
            if (raw_v4_ok) {
                std::printf("FAIL raw V4 accepted +4 B misaligned KV pointer\n");
                ++bad;
            }
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            md::set_metal_qsa_decode_v4_override_for_test(0);
            const bool ref_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), udescs.data(), rows, false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out_ref.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s);
            md::set_metal_qsa_decode_v4_override_for_test(1);
            const bool try_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), udescs.data(), rows, false,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out.as<float>(), nullptr,
                d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s);
            ck(g::stream_synchronize(s));
            if (!ref_ok || !try_ok) {
                std::printf("FAIL try() did not fail closed to V3 on +4 B misaligned KV pointer\n");
                ++bad;
            } else {
                auto v_got = d_out.read<float>(out_n);
                auto v_ref = d_out_ref.read<float>(out_n);
                if (std::memcmp(v_got.data(), v_ref.data(), out_n * sizeof(float)) != 0) {
                    std::printf("FAIL +4 B misaligned KV fallback was not bit-exact vs V3\n");
                    ++bad;
                }
            }
        }
    }

    // 4. Public q4_qsa_a10_attend_seqs_nvfp4_mpp_try ICB capture & 3x bit-exact replay + zero leak on release
    //    at R=16 (s16), R=24 (s12), and R=32 (s8, heterogeneous prefixes -> routes to V4!).
    {
        StreamGuard icb_sg;
        g::Stream s_icb = icb_sg.s;
        HostNvfp4Pool h_pfx0 = make_nvfp4_pool(256, kNKv, rng, 0.5f);
        HostNvfp4Pool h_pfx1 = make_nvfp4_pool(320, kNKv, rng, 0.5f);
        HostNvfp4Pool h_sfx  = make_nvfp4_pool(64,  kNKv, rng, 0.5f);
        DevNvfp4Pool d_pfx0(h_pfx0), d_pfx1(h_pfx1), d_sfx(h_sfx);

        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);
        md::set_metal_qsa_decode_v4_override_for_test(1);
        p::q4_qsa_a10_nvfp4_mpp_warm_pipelines();

        const size_t alloc_init = g::metal::current_allocated_bytes();
        p::q4_qsa_a10_nvfp4_mpp_warm_stream(s_icb, 64, kNKv);
        if (md::qsa_a10_nvfp4_mpp_stream_row_flags_bytes_for_test(s_icb) == 0ULL) {
            std::printf("FAIL V4 warm_stream did not pre-allocate row_flags_buf\n");
            ++bad;
        }

        {
            const int sel_cap = 256;
            const size_t part_fl = size_t(32) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_part(part_fl * sizeof(float));

            for (int rows : {16, 24, 32}) {
                const size_t out_n = size_t(rows) * size_t(kDInner);
                auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
                std::vector<int32_t> h_cnt(size_t(rows), 128);
                std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    const bool p1 = ((r / 4) & 1) != 0;  // heterogeneous prefixes across seqs -> routes to V4!
                    h_descs[size_t(r)] = {
                        d_sfx.k_buf.ptr, d_sfx.v_buf.ptr,
                        p1 ? d_pfx1.k_buf.ptr : d_pfx0.k_buf.ptr,
                        p1 ? d_pfx1.v_buf.ptr : d_pfx0.v_buf.ptr,
                        p1 ? 320 : 256, 0,
                    };
                    int32_t* dst = h_ids.data() + size_t(r) * size_t(sel_cap);
                    for (int j = 0; j < 128; ++j) dst[j] = j * 2;
                }
                Buffer d_q(h_q), d_v3(out_n * sizeof(float)), d_v4(out_n * sizeof(float));
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

                // Baseline V3 reference via public try with V4 disabled.
                md::set_metal_qsa_decode_v4_override_for_test(0);
                ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
                const bool ok_ref = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs.data(), rows, true,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v3.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s);
                ck(g::stream_synchronize(s));
                auto v3 = d_v3.read<float>(out_n);

                // Capture V4 on pre-warmed s_icb: must allocate 0 B during capture.
                md::set_metal_qsa_decode_v4_override_for_test(1);
                const size_t alloc_before = g::metal::current_allocated_bytes();
                g::Graph graph = nullptr;
                ck(g::begin_capture(s_icb));
                const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs.data(), rows, true,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v4.as<float>(), nullptr,
                    d_part.as<float>(), part_fl, kDim, kNHead, kNKv, kScale, s_icb);
                ck(g::end_capture(s_icb, &graph));
                const size_t alloc_after = g::metal::current_allocated_bytes();

                if (!ok_ref || !cap_ok || !graph || alloc_after != alloc_before) {
                    std::printf("FAIL V4 ICB R=%d: ok_ref=%d cap_ok=%d alloc %zu->%zu\n",
                                rows, int(ok_ref), int(cap_ok), alloc_before, alloc_after);
                    ++bad;
                    if (graph) (void) g::graph_destroy(graph);
                    continue;
                }
                g::GraphExec exec = nullptr;
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                std::vector<float> first_rep;
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_device(d_v4.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::graph_launch(exec, s_icb));
                    ck(g::stream_synchronize(s_icb));
                    auto got = d_v4.read<float>(out_n);
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "v4_try_icb R=%d rep=%d", rows, rep);
                    if (rep == 0) {
                        bad += check_parity(got, v3, lbl, 5e-4f, 0.99999);
                        first_rep = std::move(got);
                    } else if (std::memcmp(got.data(), first_rep.data(), out_n * sizeof(float)) != 0) {
                        std::printf("FAIL %s: replay not bit-exact\n", lbl);
                        ++bad;
                    }
                }
                ck(g::graph_exec_destroy(exec));
            }

            // Tight part_buf ICB fallback: warm stream with V4 OFF (no row_flags_buf), then enable V4
            // and capture at R=24, sel_cap=2048 with part_buf sized strictly for V3 splits (< V4 s12).
            // Capture must recompute V3 want_splits/need_floats and fall back cleanly with 0 B alloc.
            {
                StreamGuard tight_sg;
                g::Stream s_tight = tight_sg.s;
                const int rows = 24;
                const int tight_cap = 2048;
                const int cores = std::max(1, md::hw_topo().gpu_cores);
                const int v3_sp = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(12, kNKv, tight_cap, cores, true);
                const size_t tight_fl = size_t(rows) * size_t(kNHead) * size_t(v3_sp) * size_t(kDim + 2);
                const size_t out_n = size_t(rows) * size_t(kDInner);
                auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(tight_cap), -1);
                std::vector<int32_t> h_cnt(size_t(rows), 128);
                std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    const bool p1 = ((r / 4) & 1) != 0;
                    h_descs[size_t(r)] = {
                        d_sfx.k_buf.ptr, d_sfx.v_buf.ptr,
                        p1 ? d_pfx1.k_buf.ptr : d_pfx0.k_buf.ptr,
                        p1 ? d_pfx1.v_buf.ptr : d_pfx0.v_buf.ptr,
                        p1 ? 320 : 256, 0,
                    };
                    int32_t* dst = h_ids.data() + size_t(r) * size_t(tight_cap);
                    for (int j = 0; j < 128; ++j) dst[j] = j * 2;
                }
                Buffer d_q(h_q), d_v3(out_n * sizeof(float)), d_fb(out_n * sizeof(float));
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                Buffer d_tight_part(tight_fl * sizeof(float));

                md::set_metal_qsa_decode_v4_override_for_test(0);
                p::q4_qsa_a10_nvfp4_mpp_warm_stream(s_tight, rows, kNKv);
                ck(g::memset_device(d_v3.ptr, 0xFF, out_n * sizeof(float)));
                const bool ok_ref = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs.data(), rows, true,
                    d_ids.as<int32_t>(), tight_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_v3.as<float>(), nullptr,
                    d_tight_part.as<float>(), tight_fl, kDim, kNHead, kNKv, kScale, s);
                ck(g::stream_synchronize(s));
                auto v3 = d_v3.read<float>(out_n);

                md::set_metal_qsa_decode_v4_override_for_test(1);
                const size_t alloc_before = g::metal::current_allocated_bytes();
                g::Graph graph = nullptr;
                ck(g::begin_capture(s_tight));
                const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    d_q.as<float>(), h_descs.data(), rows, true,
                    d_ids.as<int32_t>(), tight_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_fb.as<float>(), nullptr,
                    d_tight_part.as<float>(), tight_fl, kDim, kNHead, kNKv, kScale, s_tight);
                ck(g::end_capture(s_tight, &graph));
                const size_t alloc_after = g::metal::current_allocated_bytes();
                if (!ok_ref || !cap_ok || !graph || alloc_after != alloc_before) {
                    std::printf("FAIL V4 tight_part_buf ICB fallback: ok_ref=%d cap_ok=%d alloc %zu->%zu\n",
                                int(ok_ref), int(cap_ok), alloc_before, alloc_after);
                    ++bad;
                    if (graph) (void) g::graph_destroy(graph);
                } else {
                    g::GraphExec exec = nullptr;
                    ck(g::graph_instantiate(&exec, graph));
                    ck(g::graph_destroy(graph));
                    ck(g::memset_device(d_fb.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::graph_launch(exec, s_tight));
                    ck(g::stream_synchronize(s_tight));
                    auto got = d_fb.read<float>(out_n);
                    if (std::memcmp(got.data(), v3.data(), out_n * sizeof(float)) != 0) {
                        std::printf("FAIL V4 tight_part_buf ICB fallback: output not bit-exact vs V3\n");
                        ++bad;
                    }
                    ck(g::graph_exec_destroy(exec));
                }
            }
        }

        // Release stream and confirm 100% zero leak (including row_flags_buf).
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s_icb);
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
        const size_t alloc_final = g::metal::current_allocated_bytes();
        if (md::qsa_a10_nvfp4_mpp_stream_row_flags_bytes_for_test(s_icb) != 0ULL || alloc_final > alloc_init) {
            std::printf("FAIL V4 release_stream leak: row_flags=%zu alloc %zu -> %zu\n",
                        md::qsa_a10_nvfp4_mpp_stream_row_flags_bytes_for_test(s_icb), alloc_init, alloc_final);
            ++bad;
        }
    }

    std::printf("[%s] Part A CoW Decode V4 (sorted_poison_cow, unsorted_dup_neg, even_contam==0, non-inline, ICB)\n",
                bad ? "FAIL" : "PASS");
    return bad;
}

}  // namespace

int main() {
    std::mt19937 rng(0x2026A104u);
    const bool is_a10 = md::hw_topo().is_apple10;
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);

    int bad = 0;
    bad += test_policy_and_compile(is_a10, has_m4);
    bad += test_part_b_solo_dense_slut(rng);
    if (is_a10 && has_m4) {
        bad += test_part_a_cow_decode_v4(rng);
    } else {
        std::printf("[SKIP] Part A CoW Decode V4 GPU parity requires Apple10 Metal 4\n");
    }

    if (bad != 0) {
        std::printf("qsa_decode_v4_parity: FAILED (%d failure(s))\n", bad);
        return 1;
    }
    std::printf("qsa_decode_v4_parity: ALL PASSED\n");
    return 0;
}
