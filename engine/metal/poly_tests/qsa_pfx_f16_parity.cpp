// metal/poly_tests/qsa_pfx_f16_parity.cpp - L1 parity, edge-case, multi-room fallback,
// and zero-allocation OFF verification for Apple10 Metal 4 NVFP4 QSA homogeneous <=4K
// shared-prefix SLC-hot FP16 pre-dequant + calibrated split-K (STRATA_METAL_QSA_NVFP4_PFX_F16).
//
// Runs on ALL Macs:
//  - Non-Apple10 / non-Metal4Mpp: verifies Default-OFF, fail-closed policy, calibrated split
//    math, and 0 B allocation without compiling Metal 4 pipelines.
//  - Apple10 Metal 4: runs full bit-exact (max_abs == 0.0) parity vs prod_qdev_cow and CPU
//    FP64 reference across 64x4k (R=256, R=192, and R=384 when kMaxRows >= 384), 16x4k (R=64),
//    all output modes (out_f32, out_xh, out_xh+out_f32, q8_out, q8_out+out_f32), edge cases,
//    multi-room mixed-prefix fallback, and zero-allocation OFF verification.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_nvfp4_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include "ggml.h"

#include <algorithm>
#include <array>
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
namespace q = strata::quant;

namespace {

constexpr int kDim = 256;
constexpr int kNHead = 16;
constexpr int kNKv = 2;
constexpr int kDInner = kNHead * kDim;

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

inline size_t q8_1_row_bytes(int cols) noexcept {
    return size_t(cols >> 5) * 36ULL;
}

inline float sigmoidf_ref(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct HostNvfp4Pool {
    int n_cells = 0;
    int n_kv = 0;
    size_t rb = 0;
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
};

HostNvfp4Pool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng,
                              float val_scale = 0.7f, bool inject_edge_scales = false) {
    HostNvfp4Pool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    kv.rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    kv.k_data.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    kv.v_data.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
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
    if (inject_edge_scales && n_cells > 0) {
        // Zero, min/max subnormal, min/mid/max normal (0x7E), NaN (0x7F), negative (0x80).
        const uint8_t edge_sc[8] = {0x00u, 0x01u, 0x07u, 0x08u, 0x38u, 0x7Eu, 0x7Fu, 0x80u};
        const int inject_rows[2] = {0, n_cells - 1};
        for (int ri : inject_rows) {
            for (int h = 0; h < n_kv; ++h) {
                uint8_t* kp = kv.k_data.data() + size_t(ri) * kv.rb + size_t(h) * hb;
                uint8_t* vp = kv.v_data.data() + size_t(ri) * kv.rb + size_t(h) * hb;
                for (int sc_i = 0; sc_i < 8; ++sc_i) {
                    kp[128u + size_t(sc_i)] = edge_sc[sc_i];
                    vp[128u + size_t(sc_i)] = edge_sc[7 - sc_i];
                }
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

std::vector<float> cpu_ref_attend_nvfp4_row(const float* q_row,
                                            const HostNvfp4Pool* pfx, const HostNvfp4Pool* sfx,
                                            int pfx_len, const int32_t* sel_ids, int cnt,
                                            int n_head, int n_kv, float scale) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(n_head) * size_t(kDim), 0.0f);
    if (cnt <= 0) return out;
    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        const float* qp = q_row + size_t(h) * size_t(kDim);
        std::vector<double> scores(size_t(cnt), -std::numeric_limits<double>::infinity());
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
            double dot = 0.0;
            if (kv != nullptr) {
                for (int d = 0; d < kDim; ++d) {
                    const float qh = q::fp16_to_fp32(
                        q::fp32_to_fp16(std::clamp(qp[d], -65504.0f, 65504.0f)));
                    dot += double(qh) * kv->get_k(row, kvh, d);
                }
            }
            scores[size_t(j)] = dot * double(scale);
            mx = std::max(mx, scores[size_t(j)]);
        }
        if (!std::isfinite(mx)) continue;
        double denom = 0.0;
        std::vector<double> acc(kDim, 0.0);
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
            const double w = std::exp(scores[size_t(j)] - mx);
            denom += w;
            if (kv != nullptr) {
                for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * kv->get_v(row, kvh, d);
            }
        }
        const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* op = out.data() + size_t(h) * size_t(kDim);
        for (int d = 0; d < kDim; ++d) op[d] = float(acc[size_t(d)] * inv);
    }
    return out;
}

std::vector<float> apply_gate_ref(const std::vector<float>& att, const std::vector<float>& qg,
                                  int rows, int n_head) {
    const int d_inner = n_head * kDim;
    std::vector<float> out(size_t(rows) * size_t(d_inner));
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const size_t base = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            const size_t gbase = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(2 * kDim) + size_t(kDim);
            for (int d = 0; d < kDim; ++d) {
                out[base + size_t(d)] = att[base + size_t(d)] * sigmoidf_ref(qg[gbase + size_t(d)]);
            }
        }
    }
    return out;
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
        g.k_data = d0.k_data;
        g.v_data = d0.v_data;
        g.pfx_k_data = (d0.pfx_len > 0) ? d0.pfx_k_data : nullptr;
        g.pfx_v_data = (d0.pfx_len > 0) ? d0.pfx_v_data : nullptr;
        g.pfx_len = d0.pfx_len;
        g.row0 = r;
        g.qt = qt;
        g.pad = 0;
        gs.push_back(g);
        r += qt;
    }
    return gs;
}

int check_bit_exact_f32(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    double max_abs = 0.0;
    size_t nonfin = 0;
    size_t diff_cnt = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++nonfin;
            continue;
        }
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        if (d != 0.0) {
            ++diff_cnt;
            max_abs = std::max(max_abs, d);
        }
    }
    if (nonfin > 0 || diff_cnt > 0) {
        std::printf("FAIL %s: bit-exact mismatch nonfin=%zu diff_cnt=%zu max_abs=%.6e\n",
                    label, nonfin, diff_cnt, max_abs);
        return 1;
    }
    return 0;
}

int check_bit_exact_u16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t diff_cnt = 0;
    size_t nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ggml_fp16_to_fp32(got[i]))) ++nonfin;
        if (got[i] != ref[i]) ++diff_cnt;
    }
    if (nonfin > 0 || diff_cnt > 0) {
        std::printf("FAIL %s: u16 bit-exact mismatch nonfin=%zu diff_cnt=%zu\n", label, nonfin, diff_cnt);
        return 1;
    }
    return 0;
}

int check_bit_exact_bytes(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: byte size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    if (std::memcmp(got.data(), ref.data(), got.size()) != 0) {
        size_t first_diff = 0;
        while (first_diff < got.size() && got[first_diff] == ref[first_diff]) ++first_diff;
        std::printf("FAIL %s: raw byte mismatch at offset %zu (got=0x%02x ref=0x%02x)\n",
                    label, first_diff, unsigned(got[first_diff]), unsigned(ref[first_diff]));
        return 1;
    }
    return 0;
}

int check_vs_cpu(const std::vector<float>& got, const std::vector<float>& ref,
                 double max_rel_l2, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_abs = 0.0;
    size_t nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++nonfin;
            continue;
        }
        const double gv = got[i], rv = ref[i], d = gv - rv;
        max_abs = std::max(max_abs, std::fabs(d));
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        diff2 += d * d;
    }
    const double den = std::sqrt(ng) * std::sqrt(nr);
    const double cos_v = (den > 0.0) ? (dot / den) : ((diff2 == 0.0) ? 1.0 : 0.0);
    const double rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    if (nonfin > 0 || !std::isfinite(cos_v) || cos_v < 0.9999 || rel_l2 > max_rel_l2) {
        std::printf("FAIL %s: nonfin=%zu cos=%.7f rel_l2=%.3e (tol=%.3e) max_abs=%.3e\n",
                    label, nonfin, cos_v, rel_l2, max_rel_l2, max_abs);
        return 1;
    }
    return 0;
}

// Realistic sorted block-4 selection covering [0, pfx_len) + [pfx_len, pfx_len + sfx_len).
std::vector<int32_t> make_sorted_sel_ids(int rows, int rows_per_seq, int pfx_len, int sfx_len,
                                         int sel_cap, std::mt19937& rng) {
    std::vector<int32_t> ids(size_t(rows) * size_t(sel_cap), -1);
    const int n_pfx_blocks = pfx_len / 4;
    const int want_pfx_toks = std::min(pfx_len, std::max(0, sel_cap - sfx_len));
    const int want_pfx_blocks = want_pfx_toks / 4;

    std::vector<int> all_blocks(static_cast<size_t>(n_pfx_blocks));
    for (int b = 0; b < n_pfx_blocks; ++b) all_blocks[size_t(b)] = b;

    const int n_seqs = (rows + rows_per_seq - 1) / rows_per_seq;
    for (int si = 0; si < n_seqs; ++si) {
        std::vector<int> seq_pool = all_blocks;
        std::shuffle(seq_pool.begin(), seq_pool.end(), rng);
        const int shared_cnt = std::max(0, (want_pfx_blocks * 9) / 10);

        for (int rr = 0; rr < rows_per_seq && si * rows_per_seq + rr < rows; ++rr) {
            const int r = si * rows_per_seq + rr;
            std::vector<int> pick(seq_pool.begin(), seq_pool.begin() + shared_cnt);
            if (want_pfx_blocks > shared_cnt) {
                std::vector<int> tail(seq_pool.begin() + shared_cnt, seq_pool.end());
                std::shuffle(tail.begin(), tail.end(), rng);
                pick.insert(pick.end(), tail.begin(), tail.begin() + (want_pfx_blocks - shared_cnt));
            }
            // Pin first and last prefix block to cover UE4M3 edge scales and boundary cells.
            if (n_pfx_blocks > 0 && !pick.empty()) pick[0] = 0;
            if (n_pfx_blocks > 1 && pick.size() > 1) pick.back() = n_pfx_blocks - 1;
            std::sort(pick.begin(), pick.end());
            pick.erase(std::unique(pick.begin(), pick.end()), pick.end());

            int32_t* rids = ids.data() + size_t(r) * size_t(sel_cap);
            int pos = 0;
            for (int b : pick) {
                for (int t = 0; t < 4 && pos < sel_cap - sfx_len; ++t) {
                    const int cell = b * 4 + t;
                    if (cell < pfx_len) rids[pos++] = cell;
                }
            }
            for (int t = 0; t < sfx_len && pos < sel_cap; ++t) {
                rids[pos++] = pfx_len + t;
            }
        }
    }
    return ids;
}

// Compare all 5 output modes between prod_qdev_cow and f16pfx at identical n_splits (bit-exact max_abs == 0.0).
int verify_all_output_modes_bit_exact(
    g::Stream s,
    const Buffer& d_q, const Buffer& d_qg,
    const Buffer& d_qh, size_t qh_bytes,
    const Buffer& d_pfx_f16, size_t pfx_f16_bytes,
    const void* pfx_k, const void* pfx_v, int pfx_len,
    const Buffer& d_groups, int n_groups,
    const std::vector<const void*>& kv_refs,
    int rows,
    const Buffer& d_ids, int sel_cap, const Buffer& d_cnt,
    const Buffer& d_part, size_t part_floats,
    float scale, int n_splits, const char* tag,
    const std::vector<float>* cpu_ref_f32 = nullptr,
    const std::vector<float>* cpu_ref_gated = nullptr) {
    int bad = 0;
    const size_t out_n = size_t(rows) * size_t(kDInner);
    const size_t q8_b = size_t(rows) * q8_1_row_bytes(kDInner);

    Buffer ref_f32_d(out_n * sizeof(float)), got_f32_d(out_n * sizeof(float));
    Buffer ref_xh_d(out_n * sizeof(uint16_t)), got_xh_d(out_n * sizeof(uint16_t));
    Buffer ref_q8_d(q8_b), got_q8_d(q8_b);

    auto run_pair = [&](const float* qg_ptr, void* ref_xh, float* ref_f32, void* ref_q8,
                        void* got_xh, float* got_f32, void* got_q8, const char* mode_tag) -> bool {
        if (ref_f32) ck(g::memset_device(ref_f32, 0xFF, out_n * sizeof(float)));
        if (got_f32) ck(g::memset_device(got_f32, 0xFF, out_n * sizeof(float)));
        if (ref_xh)  ck(g::memset_device(ref_xh,  0xFF, out_n * sizeof(uint16_t)));
        if (got_xh)  ck(g::memset_device(got_xh,  0xFF, out_n * sizeof(uint16_t)));
        if (ref_q8)  ck(g::memset_device(ref_q8,  0xFF, q8_b));
        if (got_q8)  ck(g::memset_device(got_q8,  0xFF, q8_b));

        const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
            d_q.as<float>(), d_qh.ptr, qh_bytes,
            d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
            kv_refs.data(), kv_refs.size(), rows, /*use_cow=*/true,
            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            qg_ptr, ref_xh, ref_f32, ref_q8,
            d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
            /*force_splits=*/n_splits, /*merge_v2=*/true);
        const bool ok_got = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
            d_q.as<float>(), d_qh.ptr, qh_bytes,
            d_pfx_f16.ptr, pfx_f16_bytes, pfx_k, pfx_v, pfx_len,
            d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
            kv_refs.data(), kv_refs.size(), rows,
            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            qg_ptr, got_xh, got_f32, got_q8,
            d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
            /*force_splits=*/n_splits, /*merge_v2=*/true);
        if (!ok_ref || !ok_got) {
            std::printf("FAIL %s [%s s=%d]: launch failed (ok_ref=%d ok_got=%d)\n",
                        tag, mode_tag, n_splits, int(ok_ref), int(ok_got));
            ++bad;
            return false;
        }
        ck(g::stream_synchronize(s));
        return true;
    };

    char lbl[160];

    // Mode 1: out_f32 only (ungated, qg == nullptr)
    if (run_pair(nullptr, nullptr, ref_f32_d.as<float>(), nullptr,
                 nullptr, got_f32_d.as<float>(), nullptr, "out_f32")) {
        auto rf = ref_f32_d.read<float>(out_n);
        auto gf = got_f32_d.read<float>(out_n);
        std::snprintf(lbl, sizeof lbl, "%s[out_f32,s=%d]", tag, n_splits);
        bad += check_bit_exact_f32(gf, rf, lbl);
        if (cpu_ref_f32) {
            std::snprintf(lbl, sizeof lbl, "%s[out_f32_vs_cpu,s=%d]", tag, n_splits);
            bad += check_vs_cpu(gf, *cpu_ref_f32, 2e-3, lbl);
        }
    }

    // Mode 2: out_xh only (with qg sigmoid gating)
    if (run_pair(d_qg.as<float>(), ref_xh_d.ptr, nullptr, nullptr,
                 got_xh_d.ptr, nullptr, nullptr, "out_xh")) {
        auto rx = ref_xh_d.read<uint16_t>(out_n);
        auto gx = got_xh_d.read<uint16_t>(out_n);
        std::snprintf(lbl, sizeof lbl, "%s[out_xh,s=%d]", tag, n_splits);
        bad += check_bit_exact_u16(gx, rx, lbl);
        if (cpu_ref_gated) {
            std::vector<float> gx_f(out_n);
            for (size_t i = 0; i < out_n; ++i) gx_f[i] = ggml_fp16_to_fp32(gx[i]);
            std::snprintf(lbl, sizeof lbl, "%s[out_xh_vs_cpu,s=%d]", tag, n_splits);
            bad += check_vs_cpu(gx_f, *cpu_ref_gated, 5e-3, lbl);
        }
    }

    // Mode 3: out_xh + out_f32 (gated out_xh + ungated out_f32)
    if (run_pair(d_qg.as<float>(), ref_xh_d.ptr, ref_f32_d.as<float>(), nullptr,
                 got_xh_d.ptr, got_f32_d.as<float>(), nullptr, "out_xh+out_f32")) {
        auto rx = ref_xh_d.read<uint16_t>(out_n);
        auto gx = got_xh_d.read<uint16_t>(out_n);
        auto rf = ref_f32_d.read<float>(out_n);
        auto gf = got_f32_d.read<float>(out_n);
        std::snprintf(lbl, sizeof lbl, "%s[out_xh+f32.xh,s=%d]", tag, n_splits);
        bad += check_bit_exact_u16(gx, rx, lbl);
        std::snprintf(lbl, sizeof lbl, "%s[out_xh+f32.f32,s=%d]", tag, n_splits);
        bad += check_bit_exact_f32(gf, rf, lbl);
    }

    // Mode 4: q8_out only (with qg sigmoid gating)
    if (run_pair(d_qg.as<float>(), nullptr, nullptr, ref_q8_d.ptr,
                 nullptr, nullptr, got_q8_d.ptr, "q8_out")) {
        auto rq = ref_q8_d.read<uint8_t>(q8_b);
        auto gq = got_q8_d.read<uint8_t>(q8_b);
        std::snprintf(lbl, sizeof lbl, "%s[q8_out,s=%d]", tag, n_splits);
        bad += check_bit_exact_bytes(gq, rq, lbl);
        if (cpu_ref_gated) {
            auto gq_f = decode_q8_1_rows(gq, rows, kDInner);
            std::snprintf(lbl, sizeof lbl, "%s[q8_out_vs_cpu,s=%d]", tag, n_splits);
            bad += check_vs_cpu(gq_f, *cpu_ref_gated, 2e-2, lbl);
        }
    }

    // Mode 5: q8_out + out_f32 (gated q8_out + ungated out_f32)
    if (run_pair(d_qg.as<float>(), nullptr, ref_f32_d.as<float>(), ref_q8_d.ptr,
                 nullptr, got_f32_d.as<float>(), got_q8_d.ptr, "q8_out+out_f32")) {
        auto rq = ref_q8_d.read<uint8_t>(q8_b);
        auto gq = got_q8_d.read<uint8_t>(q8_b);
        auto rf = ref_f32_d.read<float>(out_n);
        auto gf = got_f32_d.read<float>(out_n);
        std::snprintf(lbl, sizeof lbl, "%s[q8_out+f32.q8,s=%d]", tag, n_splits);
        bad += check_bit_exact_bytes(gq, rq, lbl);
        std::snprintf(lbl, sizeof lbl, "%s[q8_out+f32.f32,s=%d]", tag, n_splits);
        bad += check_bit_exact_f32(gf, rf, lbl);
    }

    return bad;
}

int test_policy_and_splits(bool is_a10, bool has_m4) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * kGiB;
        return t;
    };
    const md::MetalHwTopo a9_m4_16g      = make_topo(false, false, 16, 10,  16);
    const md::MetalHwTopo a10_m5_16g     = make_topo(true,  false, 17,  8,  16);
    const md::MetalHwTopo a10_pro_64g    = make_topo(true,  false, 17, 20,  64);
    const md::MetalHwTopo a10_max_128g   = make_topo(true,  false, 17, 40, 128);
    const md::MetalHwTopo a10_ultra_256g = make_topo(true,  false, 17, 64, 256);
    const md::MetalHwTopo a11_256g       = make_topo(true,  true,  18, 64, 256);

    struct PolicyResetGuard {
        ~PolicyResetGuard() {
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        }
    } policy_guard;

    g::metal::set_optimize(true);
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);

    // Pure synthetic tier-default checks (independent of live host GPU/RAM).
    for (const md::MetalHwTopo& t : {a9_m4_16g, a10_m5_16g, a10_pro_64g, a10_max_128g, a11_256g}) {
        expect(!md::metal_tier_defaults(t, true).qsa_nvfp4_pfx_f16, "non-Ultra tier default must be OFF");
        expect(!md::metal_tier_defaults(t, false).qsa_nvfp4_pfx_f16, "non-Ultra AUTOTUNE=0 default must be OFF");
    }
    expect(md::metal_tier_defaults(a10_ultra_256g, true).qsa_nvfp4_pfx_f16, "apple10-ultra-96g+ default must be ON");
    expect(!md::metal_tier_defaults(a10_ultra_256g, false).qsa_nvfp4_pfx_f16, "apple10-ultra-96g+ AUTOTUNE=0 must be OFF");

    if (md::parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16") < 0) {
        // Non-Ultra synthetic tiers stay OFF under autotune=1 (0 PSO compilation).
        md::set_metal_autotune_override_for_test(1);
        for (const md::MetalHwTopo& t : {a9_m4_16g, a10_m5_16g, a10_pro_64g, a10_max_128g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::qsa_a10_nvfp4_pfx_f16_flag_on(), "non-Ultra tier must keep QSA_NVFP4_PFX_F16 flag OFF");
            expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "non-Ultra tier must keep QSA_NVFP4_PFX_F16 OFF");
        }
        // apple10-ultra-96g+ defaults ON under autotune=1 and rolls back cleanly under AUTOTUNE=0 / force_m3 / override=0.
        md::set_hw_topo_override_for_test(&a10_ultra_256g);
        expect(md::qsa_a10_nvfp4_pfx_f16_flag_on(), "apple10-ultra-96g+ must default QSA_NVFP4_PFX_F16 flag ON");
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "STRATA_METAL_FORCE_M3=1 must disable QSA_NVFP4_PFX_F16");
        md::set_metal_force_m3_override_for_test(-1);
        if (is_a10 && has_m4 && !md::metal_force_m3_enabled() &&
            md::parse_optional_bool_env("STRATA_METAL_QSA_A10_NVFP4_MPP") != 0) {
            expect(p::metal_qsa_a10_nvfp4_pfx_f16_enabled(),
                   "apple10-ultra-96g+ must enable QSA_NVFP4_PFX_F16 by default on Apple10 Metal 4");
        }
        md::set_metal_autotune_override_for_test(0);
        expect(!md::qsa_a10_nvfp4_pfx_f16_flag_on(), "AUTOTUNE=0 must keep QSA_NVFP4_PFX_F16 flag OFF on Ultra");
        expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "AUTOTUNE=0 must keep QSA_NVFP4_PFX_F16 OFF on Ultra");
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }

    // Calibrated vs baseline split-K verification
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 64, false) == 2, "64c 64x4k baseline splits == 2");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 64, true)  == 1, "64c 64x4k calibrated splits == 1");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test(192, 2, 2048, 64, true)  == 1, "64c 64x4k_r384 calibrated splits == 1");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 64, false) == 8, "64c 16x4k baseline splits == 8");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 64, true)  == 4, "64c 16x4k calibrated splits == 4");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test( 32, 2, 2048, 20, true)  == 2, "20c 16x4k calibrated splits == 2");
    expect(md::qsa_a10_nvfp4_mpp_pick_splits_for_test(128, 2, 2048, 20, true)  == 1, "20c 64x4k calibrated splits == 1");

    // Verify gpu::metal::optimize() and nvfp4_mpp_flag_on() gating + non-Apple10 fail-closed.
    p::metal_qsa_a10_nvfp4_mpp_set_override(0);
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);
    expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "nvfp4_mpp=0 must disable QSA_NVFP4_PFX_F16");
    p::metal_qsa_a10_nvfp4_mpp_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "optimize=false must keep QSA_NVFP4_PFX_F16 OFF");
    g::metal::set_optimize(true);
    if (!is_a10 || !has_m4) {
        expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "non-Apple10/non-Metal4 must stay OFF even with override=1");
        expect(!md::qsa_a10_nvfp4_mpp_pfx_f16_ready(), "non-Apple10/non-Metal4 must not compile pfx_f16 PSOs");
    } else {
        expect(p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "Apple10 Metal 4 + optimize=true + override=1 must be ON");
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(0);
        expect(!p::metal_qsa_a10_nvfp4_pfx_f16_enabled(), "override=0 must force QSA_NVFP4_PFX_F16 OFF");
    }
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

    std::printf("policy_and_splits: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_main_regimes(std::mt19937& rng) {
    int bad = 0;
    StreamGuard sg;
    g::Stream s = sg.s;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int pfx_len = 4080;
    const int sfx_len = 16;
    const int sel_cap = 2048;

    HostNvfp4Pool hpfx = make_nvfp4_pool(pfx_len, kNKv, rng, 0.7f, /*inject_edge_scales=*/true);
    DevNvfp4Pool dpfx(hpfx);

    // 4 distinct per-sequence suffix pools rotated across sequences
    std::vector<HostNvfp4Pool> hsfx;
    std::vector<std::unique_ptr<DevNvfp4Pool>> dsfx;
    for (int i = 0; i < 4; ++i) {
        hsfx.push_back(make_nvfp4_pool(sfx_len, kNKv, rng, 0.5f + 0.1f * float(i), i == 0));
        dsfx.push_back(std::make_unique<DevNvfp4Pool>(hsfx.back()));
    }

    const size_t pfx_f16_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, kNKv);
    Buffer d_pfx_f16(pfx_f16_b);

    struct Regime {
        const char* name;
        int n_seqs;
        int rows_per_seq;
        int n_splits;
        bool check_public_try;
    };
    std::vector<Regime> regimes = {
        {"64x4k_r256", 64, 4, 1, true},
        {"64x4k_r192", 64, 3, 1, true},  // exercises odd rows_per_seq (qt=2 + qt=1) at n_splits=1
        {"16x4k_r64",  16, 4, 4, true},
    };
    if constexpr (md::QsaA10SeqsDevDesc::kMaxRows >= 384) {
        regimes.push_back({"64x4k_r384", 64, 6, 1, true});
    } else {
        std::printf("regime 64x4k_r384: deferred (QsaA10SeqsDevDesc::kMaxRows=%d < 384)\n",
                    md::QsaA10SeqsDevDesc::kMaxRows);
    }

    const int max_rows = std::max(256, md::QsaA10SeqsDevDesc::kMaxRows >= 384 ? 384 : 256);
    const size_t max_qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(max_rows, kNKv);
    const size_t max_part_floats = size_t(max_rows) * size_t(kNHead) * 8u * size_t(kDim + 2);
    Buffer d_qh(max_qh_b);
    Buffer d_part(max_part_floats * sizeof(float));

    for (const Regime& reg : regimes) {
        const int rows = reg.n_seqs * reg.rows_per_seq;
        const size_t out_n = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        auto h_qg = rand_vec(size_t(rows) * size_t(2 * kDInner), rng, -1.5f, 1.5f);
        auto h_ids = make_sorted_sel_ids(rows, reg.rows_per_seq, pfx_len, sfx_len, sel_cap, rng);
        std::vector<int32_t> h_cnt(size_t(rows), 0);
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            const int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
            while (c < sel_cap && rids[c] >= 0) ++c;
            h_cnt[size_t(r)] = c;
        }

        std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const int si = r / reg.rows_per_seq;
            const int pool_i = si & 3;
            h_descs[size_t(r)].k_data = dsfx[size_t(pool_i)]->k_buf.ptr;
            h_descs[size_t(r)].v_data = dsfx[size_t(pool_i)]->v_buf.ptr;
            h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
            h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
            h_descs[size_t(r)].pfx_len = pfx_len;
        }
        auto h_groups = build_groups(h_descs);
        const int n_groups = int(h_groups.size());

        std::vector<const void*> kv_refs = {dpfx.k_buf.ptr, dpfx.v_buf.ptr};
        for (const auto& sp : dsfx) {
            kv_refs.push_back(sp->k_buf.ptr);
            kv_refs.push_back(sp->v_buf.ptr);
        }

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

        // 1. Direct raw bit-exact check across ALL 5 output modes at reg.n_splits
        const int r_bad = verify_all_output_modes_bit_exact(
            s, d_q, d_qg, d_qh, max_qh_b, d_pfx_f16, pfx_f16_b,
            dpfx.k_buf.ptr, dpfx.v_buf.ptr, pfx_len,
            d_groups, n_groups, kv_refs, rows,
            d_ids, sel_cap, d_cnt, d_part, max_part_floats,
            scale, reg.n_splits, reg.name);
        bad += r_bad;

        // 2. Public q4_qsa_a10_attend_seqs_nvfp4_mpp_try end-to-end check with override=1
        if (reg.check_public_try) {
            StreamGuard s_try_g;
            g::Stream s_try = s_try_g.s;
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);

            const int gpu_cores = std::max(1, md::hw_topo().gpu_cores);
            const int cal_splits = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(
                n_groups, kNKv, sel_cap, gpu_cores, /*calibrated=*/true);

            Buffer d_ref_xh(out_n * sizeof(uint16_t)), d_got_xh(out_n * sizeof(uint16_t));
            ck(g::memset_device(d_ref_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(d_got_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));

            const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, max_qh_b,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                kv_refs.data(), kv_refs.size(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_ref_xh.ptr, nullptr, nullptr,
                d_part.as<float>(), max_part_floats, kDim, kNHead, kNKv, scale, s_try,
                /*force_splits=*/cal_splits, /*merge_v2=*/true);
            const bool ok_try = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_got_xh.ptr, nullptr, nullptr,
                d_part.as<float>(), max_part_floats, kDim, kNHead, kNKv, scale, s_try);
            ck(g::stream_synchronize(s_try));

            const size_t scratch_b = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_try);
            if (!ok_ref || !ok_try || scratch_b != pfx_f16_b) {
                std::printf("FAIL %s[public_try]: ok_ref=%d ok_try=%d scratch_b=%zu (expect %zu)\n",
                            reg.name, int(ok_ref), int(ok_try), scratch_b, pfx_f16_b);
                ++bad;
            } else {
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "%s[public_try_xh,s=%d]", reg.name, cal_splits);
                bad += check_bit_exact_u16(d_got_xh.read<uint16_t>(out_n),
                                           d_ref_xh.read<uint16_t>(out_n), lbl);
            }
            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        }

        std::printf("regime %-12s (R=%3d, G=%3d, s=%d, all 5 output modes): %s\n",
                    reg.name, rows, n_groups, reg.n_splits, r_bad ? "FAIL" : "OK");
    }
    return bad;
}

int test_edge_cases(std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));

    // Part A: Non-32-aligned pfx_len=4077 with qt=1/qt=2, empty sel_count=0, all-negative row,
    // prefix-only (with nullptr suffix!), suffix-only, unsorted + duplicate sel_ids, UE4M3 edge scales,
    // and split counts s = 1, 2, 4, 8 (covering both base merge and w8 merge) + CPU FP64 check.
    {
        StreamGuard sg;
        g::Stream s = sg.s;
        const int pfx_len = 4077;  // non-32-aligned -> pfx_stride = 4096
        const int sfx_len = 24;
        const int sel_cap = 160;
        const int rows = 10;

        HostNvfp4Pool hpfx = make_nvfp4_pool(pfx_len, kNKv, rng, 0.7f, /*inject_edge_scales=*/true);
        HostNvfp4Pool hsfx0 = make_nvfp4_pool(sfx_len, kNKv, rng, 0.6f, /*inject_edge_scales=*/true);
        HostNvfp4Pool hsfx1 = make_nvfp4_pool(sfx_len, kNKv, rng, 0.5f, false);
        DevNvfp4Pool dpfx(hpfx), dsfx0(hsfx0), dsfx1(hsfx1);

        // Groups layout (10 rows -> 6 groups):
        //   r=0,1 (qt=2): sorted prefix+suffix (incl. cells 0, 4076, 4077)
        //   r=2   (qt=1): suffix-only (cells >= 4077)
        //   r=3,4 (qt=2): prefix-only with k_data == nullptr, v_data == nullptr!
        //   r=5,6 (qt=2): r=5 empty (sel_count=0), r=6 all negative (-1) sentinels
        //   r=7,8 (qt=2): unsorted + duplicate + negative sentinels (!sorted_ok fallback!)
        //   r=9   (qt=1): single-row unsorted with duplicates
        std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
        std::vector<const HostNvfp4Pool*> sfx_host(size_t(rows), nullptr);
        auto set_row = [&](int r, const DevNvfp4Pool* ds, const HostNvfp4Pool* hs) {
            h_descs[size_t(r)].k_data = ds ? ds->k_buf.ptr : nullptr;
            h_descs[size_t(r)].v_data = ds ? ds->v_buf.ptr : nullptr;
            h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
            h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
            h_descs[size_t(r)].pfx_len = pfx_len;
            sfx_host[size_t(r)] = hs;
        };
        set_row(0, &dsfx0, &hsfx0);
        set_row(1, &dsfx0, &hsfx0);
        set_row(2, &dsfx1, &hsfx1);
        set_row(3, nullptr, nullptr);  // prefix-only null suffix!
        set_row(4, nullptr, nullptr);
        set_row(5, &dsfx0, &hsfx0);
        set_row(6, &dsfx0, &hsfx0);
        set_row(7, &dsfx1, &hsfx1);
        set_row(8, &dsfx1, &hsfx1);
        set_row(9, &dsfx0, &hsfx0);

        auto h_groups = build_groups(h_descs);
        const int n_groups = int(h_groups.size());

        std::vector<int32_t> h_cnt(size_t(rows), 0);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        auto row_ids = [&](int r) { return h_ids.data() + size_t(r) * size_t(sel_cap); };

        // r=0,1: strictly increasing, overlapping prefix + suffix + exact boundary cells
        {
            int32_t* p0 = row_ids(0);
            int c = 0;
            p0[c++] = 0;
            for (int i = 1; i < 60; ++i) p0[c++] = i * 67;
            p0[c++] = pfx_len - 1;  // 4076 (last valid prefix token)
            for (int t = 0; t < 12; ++t) p0[c++] = pfx_len + t;
            h_cnt[0] = c;

            int32_t* p1 = row_ids(1);
            c = 0;
            p1[c++] = 0;
            for (int i = 1; i < 55; ++i) p1[c++] = i * 67 + (i & 1);
            p1[c++] = pfx_len - 1;
            for (int t = 4; t < 16; ++t) p1[c++] = pfx_len + t;
            h_cnt[1] = c;
        }
        // r=2: suffix-only
        {
            int32_t* p2 = row_ids(2);
            for (int t = 0; t < 16; ++t) p2[t] = pfx_len + t;
            h_cnt[2] = 16;
        }
        // r=3,4: prefix-only (null suffix)
        {
            int32_t* p3 = row_ids(3);
            int32_t* p4 = row_ids(4);
            for (int i = 0; i < 64; ++i) {
                p3[i] = i * 63;
                p4[i] = i * 63 + 1;
            }
            p3[63] = pfx_len - 1;
            p4[63] = pfx_len - 1;
            h_cnt[3] = 64;
            h_cnt[4] = 64;
        }
        // r=5: empty (sel_count == 0); r=6: all -1 sentinels
        h_cnt[5] = 0;
        h_cnt[6] = 20;
        for (int j = 0; j < 20; ++j) row_ids(6)[j] = -1;
        // r=7,8: unsorted + duplicate + negative sentinels
        {
            const int32_t pat7[] = {
                4076, 0, 128, 128, -1, 4077, 4080, 5, 5, 4076, 4077, -1, 2000, 1999, 4090, 0};
            const int32_t pat8[] = {
                4095, 4076, 4076, -1, 17, 3, 4077, 4077, 1024, 512, 0, -1, 3000, 4082};
            std::memcpy(row_ids(7), pat7, sizeof(pat7));
            h_cnt[7] = int(sizeof(pat7) / sizeof(pat7[0]));
            std::memcpy(row_ids(8), pat8, sizeof(pat8));
            h_cnt[8] = int(sizeof(pat8) / sizeof(pat8[0]));
        }
        // r=9 (qt=1): unsorted + duplicate + sentinel
        {
            const int32_t pat9[] = {4076, 4077, 0, 4076, -1, 4088, 100, 100, 4077};
            std::memcpy(row_ids(9), pat9, sizeof(pat9));
            h_cnt[9] = int(sizeof(pat9) / sizeof(pat9[0]));
        }

        const size_t out_n = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        auto h_qg = rand_vec(size_t(rows) * size_t(2 * kDInner), rng, -1.5f, 1.5f);

        // Exact CPU FP64 reference across all 10 edge rows
        std::vector<float> cpu_f32(out_n, 0.0f);
        for (int r = 0; r < rows; ++r) {
            auto rr = cpu_ref_attend_nvfp4_row(
                h_q.data() + size_t(r) * size_t(kDInner),
                &hpfx, sfx_host[size_t(r)], pfx_len,
                row_ids(r), h_cnt[size_t(r)], kNHead, kNKv, scale);
            std::memcpy(cpu_f32.data() + size_t(r) * size_t(kDInner),
                        rr.data(), size_t(kDInner) * sizeof(float));
        }
        auto cpu_gated = apply_gate_ref(cpu_f32, h_qg, rows, kNHead);

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

        const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
        const size_t pfx_f16_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, kNKv);
        const size_t part_floats = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
        Buffer d_qh(qh_b), d_pfx_f16(pfx_f16_b), d_part(part_floats * sizeof(float));
        std::vector<const void*> kv_refs = {
            dpfx.k_buf.ptr, dpfx.v_buf.ptr,
            dsfx0.k_buf.ptr, dsfx0.v_buf.ptr,
            dsfx1.k_buf.ptr, dsfx1.v_buf.ptr,
        };

        for (int nsp : {1, 2, 4, 8}) {
            bad += verify_all_output_modes_bit_exact(
                s, d_q, d_qg, d_qh, qh_b, d_pfx_f16, pfx_f16_b,
                dpfx.k_buf.ptr, dpfx.v_buf.ptr, pfx_len,
                d_groups, n_groups, kv_refs, rows,
                d_ids, sel_cap, d_cnt, d_part, part_floats,
                scale, nsp, "edge_4077",
                (nsp == 1) ? &cpu_f32 : nullptr,
                (nsp == 1) ? &cpu_gated : nullptr);
        }
        std::printf("edge_cases (pfx=4077, qt=1/2, empty, pfx/sfx-only, unsorted/dup, s=1/2/4/8): %s\n",
                    bad ? "FAIL" : "OK");
    }

    // Part B: Exact pfx_len=4096 boundary (triggers f16pfx) vs pfx_len=4097 fallback (0 B pfx_f16)
    // and n_groups=15 < 16 fallback (0 B pfx_f16).
    {
        const int max_pfx = 4097;
        const int sfx_len = 8;
        const int sel_cap = 128;
        HostNvfp4Pool hpfx = make_nvfp4_pool(max_pfx, kNKv, rng, 0.7f, /*inject_edge_scales=*/true);
        HostNvfp4Pool hsfx = make_nvfp4_pool(sfx_len, kNKv, rng, 0.6f, false);
        DevNvfp4Pool dpfx(hpfx), dsfx(hsfx);

        auto run_boundary = [&](int pfx_len, int n_seqs, bool expect_f16_alloc, const char* tag) {
            StreamGuard sg;
            g::Stream s = sg.s;
            const int rows = n_seqs * 2;  // each seq has 2 rows -> n_groups == n_seqs
            const size_t out_n = size_t(rows) * size_t(kDInner);
            auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            auto h_ids = make_sorted_sel_ids(rows, 2, pfx_len, sfx_len, sel_cap, rng);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            for (int r = 0; r < rows; ++r) {
                int c = 0;
                const int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                while (c < sel_cap && rids[c] >= 0) ++c;
                h_cnt[size_t(r)] = c;
            }
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)].k_data = dsfx.k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_len = pfx_len;
            }
            auto h_groups = build_groups(h_descs);
            const int n_groups = int(h_groups.size());

            Buffer d_q(h_q);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

            const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
            const size_t part_floats = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
            Buffer d_qh(qh_b), d_part(part_floats * sizeof(float));
            Buffer d_ref(out_n * sizeof(float)), d_got(out_n * sizeof(float));
            ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));

            const int gpu_cores = std::max(1, md::hw_topo().gpu_cores);
            const int cal_splits = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(
                n_groups, kNKv, sel_cap, gpu_cores, /*calibrated=*/true);

            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);

            const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};
            const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_b,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                kv_refs, 4u, rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_ref.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
                /*force_splits=*/cal_splits, /*merge_v2=*/true);
            const bool ok_try = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_got.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s);
            ck(g::stream_synchronize(s));

            const size_t scratch_b = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s);
            const size_t want_b = expect_f16_alloc ? md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, kNKv) : 0ULL;

            // Raw pfx_f16 launcher must also reject pfx_len=4097 cleanly.
            if (pfx_len > md::kQsaNvfp4PfxF16MaxLen) {
                Buffer dummy_f16(64);
                const bool raw_ok = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b,
                    dummy_f16.ptr, 64, dpfx.k_buf.ptr, dpfx.v_buf.ptr, pfx_len,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                    kv_refs, 4u, rows, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_got.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s, cal_splits, true);
                if (raw_ok) {
                    std::printf("FAIL %s: raw pfx_f16 accepted pfx_len=%d > 4096\n", tag, pfx_len);
                    ++bad;
                }
            }

            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

            if (!ok_ref || !ok_try || scratch_b != want_b) {
                std::printf("FAIL %s: ok_ref=%d ok_try=%d scratch_b=%zu (expect %zu)\n",
                            tag, int(ok_ref), int(ok_try), scratch_b, want_b);
                ++bad;
                return;
            }
            bad += check_bit_exact_f32(d_got.read<float>(out_n), d_ref.read<float>(out_n), tag);
        };

        run_boundary(4096, 16, true,  "boundary_pfx4096_g16");
        run_boundary(4097, 16, false, "boundary_pfx4097_fallback");
        run_boundary(4096, 15, false, "boundary_g15_fallback");
        std::printf("boundary_tests (pfx=4096, pfx=4097 fallback, g=15 fallback): %s\n", bad ? "FAIL" : "OK");
    }

    return bad;
}

int test_multi_room_mixed_prefix_fallback(std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int pfx_len_a = 1024;
    const int pfx_len_b = 1024;
    const int sfx_len = 16;
    const int sel_cap = 128;
    const int n_groups = 32;  // groups 0..15 -> Room A, groups 16..31 -> Room B
    const int rows = n_groups * 2;

    // Deliberately distinct distributions for Prefix A vs Prefix B so any cross-room mix is obvious!
    HostNvfp4Pool hpfx_a = make_nvfp4_pool(pfx_len_a, kNKv, rng, 0.85f, true);
    HostNvfp4Pool hpfx_b = make_nvfp4_pool(pfx_len_b, kNKv, rng, 0.40f, false);
    HostNvfp4Pool hsfx_a = make_nvfp4_pool(sfx_len, kNKv, rng, 0.65f, false);
    HostNvfp4Pool hsfx_b = make_nvfp4_pool(sfx_len, kNKv, rng, 0.55f, false);
    DevNvfp4Pool dpfx_a(hpfx_a), dpfx_b(hpfx_b), dsfx_a(hsfx_a), dsfx_b(hsfx_b);

    const size_t out_n = size_t(rows) * size_t(kDInner);
    auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
    auto h_qg = rand_vec(size_t(rows) * size_t(2 * kDInner), rng, -1.5f, 1.5f);
    auto h_ids = make_sorted_sel_ids(rows, 2, pfx_len_a, sfx_len, sel_cap, rng);
    std::vector<int32_t> h_cnt(size_t(rows), 0);
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        const int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
        while (c < sel_cap && rids[c] >= 0) ++c;
        h_cnt[size_t(r)] = c;
    }

    auto run_mixed_case = [&](bool diff_ptrs, int room_b_pfx_len, const char* tag) {
        StreamGuard sg;
        g::Stream s = sg.s;
        std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
        std::vector<float> cpu_f32(out_n, 0.0f);
        std::vector<int32_t> case_ids = h_ids;
        std::vector<int32_t> case_cnt = h_cnt;

        for (int r = 0; r < rows; ++r) {
            const bool is_b = (r >= 32);
            const int pl = is_b ? room_b_pfx_len : pfx_len_a;
            const HostNvfp4Pool* hp = (pl > 0) ? ((is_b && diff_ptrs) ? &hpfx_b : &hpfx_a) : nullptr;
            const HostNvfp4Pool* hs = is_b ? &hsfx_b : &hsfx_a;
            const DevNvfp4Pool* dp = (pl > 0) ? ((is_b && diff_ptrs) ? &dpfx_b : &dpfx_a) : nullptr;
            const DevNvfp4Pool* ds = is_b ? &dsfx_b : &dsfx_a;

            h_descs[size_t(r)].k_data = ds->k_buf.ptr;
            h_descs[size_t(r)].v_data = ds->v_buf.ptr;
            h_descs[size_t(r)].pfx_k_data = dp ? dp->k_buf.ptr : nullptr;
            h_descs[size_t(r)].pfx_v_data = dp ? dp->v_buf.ptr : nullptr;
            h_descs[size_t(r)].pfx_len = pl;

            if (is_b && pl != pfx_len_a) {
                int32_t* rids = case_ids.data() + size_t(r) * size_t(sel_cap);
                int c = 0;
                for (int j = 0; j < sfx_len && c < sel_cap; ++j) rids[c++] = pl + j;
                if (pl > 0) {
                    c = 0;
                    for (int j = 0; j < 32 && j < pl; ++j) rids[c++] = (j * 13) % pl;
                    std::sort(rids, rids + c);
                    c = int(std::unique(rids, rids + c) - rids);
                    for (int j = 0; j < sfx_len && c < sel_cap; ++j) rids[c++] = pl + j;
                }
                case_cnt[size_t(r)] = c;
            }

            auto rr = cpu_ref_attend_nvfp4_row(
                h_q.data() + size_t(r) * size_t(kDInner),
                hp, hs, pl, case_ids.data() + size_t(r) * size_t(sel_cap),
                case_cnt[size_t(r)], kNHead, kNKv, scale);
            std::memcpy(cpu_f32.data() + size_t(r) * size_t(kDInner),
                        rr.data(), size_t(kDInner) * sizeof(float));
        }
        auto h_groups = build_groups(h_descs);

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(case_ids.size() * sizeof(int32_t));
        d_ids.put(case_ids.data(), case_ids.size() * sizeof(int32_t));
        Buffer d_cnt(case_cnt.size() * sizeof(int32_t));
        d_cnt.put(case_cnt.data(), case_cnt.size() * sizeof(int32_t));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

        const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
        const size_t part_floats = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
        Buffer d_qh(qh_b), d_part(part_floats * sizeof(float));
        Buffer d_ref(out_n * sizeof(float)), d_got(out_n * sizeof(float));
        ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
        ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));

        const int gpu_cores = std::max(1, md::hw_topo().gpu_cores);
        const int cal_splits = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(
            int(h_groups.size()), kNKv, sel_cap, gpu_cores, /*calibrated=*/true);

        const void* kv_refs[8] = {
            dpfx_a.k_buf.ptr, dpfx_a.v_buf.ptr, dpfx_b.k_buf.ptr, dpfx_b.v_buf.ptr,
            dsfx_a.k_buf.ptr, dsfx_a.v_buf.ptr, dsfx_b.k_buf.ptr, dsfx_b.v_buf.ptr,
        };

        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);

        const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
            d_q.as<float>(), d_qh.ptr, qh_b,
            d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
            kv_refs, 8u, rows, /*use_cow=*/true,
            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, nullptr, d_ref.as<float>(), nullptr,
            d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
            /*force_splits=*/cal_splits, /*merge_v2=*/true);
        const bool ok_try = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
            d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, nullptr, d_got.as<float>(), nullptr,
            d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s);
        ck(g::stream_synchronize(s));

        const size_t scratch_b = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s);
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

        if (!ok_ref || !ok_try || scratch_b != 0ULL) {
            std::printf("FAIL %s: ok_ref=%d ok_try=%d scratch_b=%zu (expect 0)\n",
                        tag, int(ok_ref), int(ok_try), scratch_b);
            ++bad;
            return;
        }
        auto got_f32 = d_got.read<float>(out_n);
        auto ref_f32 = d_ref.read<float>(out_n);
        bad += check_bit_exact_f32(got_f32, ref_f32, tag);
        char lbl[128];
        std::snprintf(lbl, sizeof lbl, "%s_vs_cpu", tag);
        bad += check_vs_cpu(got_f32, cpu_f32, 2e-3, lbl);
    };

    run_mixed_case(/*diff_ptrs=*/true,  pfx_len_b, "mixed_rooms_A_vs_B");
    run_mixed_case(/*diff_ptrs=*/false, 512,       "mixed_pfx_len_1024_vs_512");
    run_mixed_case(/*diff_ptrs=*/false, 0,         "mixed_pfx_len_1024_vs_0");

    std::printf("multi_room_mixed_prefix_fallback: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_zero_alloc_off_and_release(std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int pfx_len = 4080;
    const int sfx_len = 16;
    const int sel_cap = 2048;
    const int n_seqs = 64;
    const int rows = n_seqs * 4;  // 256 rows, 128 groups
    const size_t out_n = size_t(rows) * size_t(kDInner);

    HostNvfp4Pool hpfx = make_nvfp4_pool(pfx_len, kNKv, rng, 0.7f, true);
    HostNvfp4Pool hsfx = make_nvfp4_pool(sfx_len, kNKv, rng, 0.6f, false);
    DevNvfp4Pool dpfx(hpfx), dsfx(hsfx);

    auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
    auto h_ids = make_sorted_sel_ids(rows, 4, pfx_len, sfx_len, sel_cap, rng);
    std::vector<int32_t> h_cnt(size_t(rows), 0);
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        const int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
        while (c < sel_cap && rids[c] >= 0) ++c;
        h_cnt[size_t(r)] = c;
    }
    std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        h_descs[size_t(r)].k_data = dsfx.k_buf.ptr;
        h_descs[size_t(r)].v_data = dsfx.v_buf.ptr;
        h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
        h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
        h_descs[size_t(r)].pfx_len = pfx_len;
    }
    auto h_groups = build_groups(h_descs);
    const int n_groups = int(h_groups.size());

    Buffer d_q(h_q);
    Buffer d_ids(h_ids.size() * sizeof(int32_t));
    d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
    Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
    d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
    Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
    d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

    const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
    const size_t part_floats = size_t(rows) * size_t(kNHead) * 8u * size_t(kDim + 2);
    Buffer d_qh(qh_b), d_part(part_floats * sizeof(float));
    Buffer d_ref(out_n * sizeof(float)), d_got(out_n * sizeof(float));

    const int gpu_cores = std::max(1, md::hw_topo().gpu_cores);
    const int base_splits = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(
        n_groups, kNKv, sel_cap, gpu_cores, /*calibrated=*/false);
    const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};

    // 1. OFF path: 0 B pfx_f16 allocated + byte-identical to baseline raw dispatch.
    g::Stream s_off = nullptr;
    ck(g::stream_create(&s_off));
    const size_t alloc_before_off = g::metal::current_allocated_bytes();

    p::metal_qsa_a10_nvfp4_mpp_set_override(1);
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(0);
    ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
    ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));

    const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
        d_q.as<float>(), d_qh.ptr, qh_b,
        d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
        kv_refs, 4u, rows, /*use_cow=*/true,
        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
        nullptr, nullptr, d_ref.as<float>(), nullptr,
        d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s_off,
        /*force_splits=*/base_splits, /*merge_v2=*/true);
    const bool ok_off = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
        d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
        nullptr, nullptr, d_got.as<float>(), nullptr,
        d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s_off);
    ck(g::stream_synchronize(s_off));

    const size_t pfx_b_off = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_off);
    if (!ok_ref || !ok_off || pfx_b_off != 0ULL) {
        std::printf("FAIL zero_alloc_off: ok_ref=%d ok_off=%d pfx_b_off=%zu (expect 0)\n",
                    int(ok_ref), int(ok_off), pfx_b_off);
        ++bad;
    } else {
        bad += check_bit_exact_f32(d_got.read<float>(out_n), d_ref.read<float>(out_n), "zero_alloc_off_vs_base");
    }
    p::q4_qsa_a10_nvfp4_mpp_release_stream(s_off);
    const size_t alloc_after_off = g::metal::current_allocated_bytes();
    if (alloc_after_off != alloc_before_off) {
        std::printf("FAIL zero_alloc_off leak: before=%zu after=%zu\n", alloc_before_off, alloc_after_off);
        ++bad;
    }
    (void) g::stream_destroy(s_off);

    // 2. ON path + release_stream: allocates exact 8 MiB (<= 16 MiB) and frees 100% cleanly on release.
    g::Stream s_on = nullptr;
    ck(g::stream_create(&s_on));
    const size_t alloc_before_on = g::metal::current_allocated_bytes();
    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);
    const bool ok_on = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
        d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
        nullptr, nullptr, d_got.as<float>(), nullptr,
        d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s_on);
    ck(g::stream_synchronize(s_on));
    const size_t pfx_b_on = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_on);
    const size_t expect_on_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, kNKv);
    if (!ok_on || pfx_b_on != expect_on_b || pfx_b_on > md::kQsaNvfp4PfxF16MaxBytes) {
        std::printf("FAIL pfx_f16_on alloc: ok_on=%d pfx_b_on=%zu (expect %zu)\n",
                    int(ok_on), pfx_b_on, expect_on_b);
        ++bad;
    }
    p::q4_qsa_a10_nvfp4_mpp_release_stream(s_on);
    const size_t pfx_b_released = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_on);
    const size_t alloc_after_on = g::metal::current_allocated_bytes();
    if (pfx_b_released != 0ULL || alloc_after_on != alloc_before_on) {
        std::printf("FAIL pfx_f16_on release: pfx_b=%zu alloc_before=%zu alloc_after=%zu\n",
                    pfx_b_released, alloc_before_on, alloc_after_on);
        ++bad;
    }
    (void) g::stream_destroy(s_on);

    p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

    std::printf("zero_alloc_off_and_release: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_extra_coverage(std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));

    // (a) Partial head group G=4 (n_head=8, n_kv=2) with pfx_len=1 and pfx_len=15.
    {
        StreamGuard sg;
        g::Stream s = sg.s;
        constexpr int kPartHead = 8;
        constexpr int kPartKv = 2;
        constexpr int kPartInner = kPartHead * kDim;
        const int rows = 32;  // 16 groups of qt=2
        const int sfx_len = 8;
        const int sel_cap = 32;

        HostNvfp4Pool hsfx = make_nvfp4_pool(sfx_len, kPartKv, rng, 0.55f, false);
        DevNvfp4Pool dsfx(hsfx);

        for (int pfx_len : {1, 15}) {
            HostNvfp4Pool hpfx = make_nvfp4_pool(pfx_len, kPartKv, rng, 0.75f, true);
            DevNvfp4Pool dpfx(hpfx);

            const size_t out_n = size_t(rows) * size_t(kPartInner);
            auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            auto h_qg = rand_vec(size_t(rows) * size_t(2 * kPartInner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            for (int r = 0; r < rows; ++r) {
                int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                int c = 0;
                for (int t = 0; t < pfx_len; ++t) rids[c++] = t;
                for (int t = 0; t < sfx_len; ++t) rids[c++] = pfx_len + t;
                h_cnt[size_t(r)] = c;
            }
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)].k_data = dsfx.k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_len = pfx_len;
            }
            auto h_groups = build_groups(h_descs);
            const int n_groups = int(h_groups.size());

            Buffer d_q(h_q), d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

            const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kPartKv);
            const size_t pfx_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, kPartKv);
            const size_t part_floats = size_t(rows) * size_t(kPartHead) * 4u * size_t(kDim + 2);
            Buffer d_qh(qh_b), d_pfx_f16(pfx_b), d_part(part_floats * sizeof(float));
            Buffer d_ref_f32(out_n * sizeof(float)), d_got_f32(out_n * sizeof(float));
            Buffer d_ref_xh(out_n * sizeof(uint16_t)), d_got_xh(out_n * sizeof(uint16_t));
            const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};

            for (int nsp : {1, 2}) {
                ck(g::memset_device(d_ref_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_got_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_ref_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_got_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));

                const bool ok_r1 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                    kv_refs, 4u, rows, /*use_cow=*/true,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_ref_f32.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, kPartHead, kPartKv, scale, s, nsp, true);
                const bool ok_g1 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_pfx_f16.ptr, pfx_b,
                    dpfx.k_buf.ptr, dpfx.v_buf.ptr, pfx_len,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                    kv_refs, 4u, rows, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_got_f32.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, kPartHead, kPartKv, scale, s, nsp, true);
                const bool ok_r2 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                    kv_refs, 4u, rows, /*use_cow=*/true,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_ref_xh.ptr, nullptr, nullptr,
                    d_part.as<float>(), part_floats, kDim, kPartHead, kPartKv, scale, s, nsp, true);
                const bool ok_g2 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
                    d_q.as<float>(), d_qh.ptr, qh_b, d_pfx_f16.ptr, pfx_b,
                    dpfx.k_buf.ptr, dpfx.v_buf.ptr, pfx_len,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), n_groups,
                    kv_refs, 4u, rows, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_got_xh.ptr, nullptr, nullptr,
                    d_part.as<float>(), part_floats, kDim, kPartHead, kPartKv, scale, s, nsp, true);
                ck(g::stream_synchronize(s));
                if (!ok_r1 || !ok_g1 || !ok_r2 || !ok_g2) {
                    std::printf("FAIL partial_G4(pfx=%d,s=%d): launch failed\n", pfx_len, nsp);
                    ++bad;
                    continue;
                }
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "partial_G4_f32(pfx=%d,s=%d)", pfx_len, nsp);
                bad += check_bit_exact_f32(d_got_f32.read<float>(out_n), d_ref_f32.read<float>(out_n), lbl);
                std::snprintf(lbl, sizeof lbl, "partial_G4_xh(pfx=%d,s=%d)", pfx_len, nsp);
                bad += check_bit_exact_u16(d_got_xh.read<uint16_t>(out_n), d_ref_xh.read<uint16_t>(out_n), lbl);
            }
        }
    }

    // (b) Consecutive same-stream regrow + shrink + distinct prefix buffers (1024 -> 4080 -> 512)
    //     without intermediate release_stream().
    {
        StreamGuard sg;
        g::Stream s = sg.s;
        const int rows = 32;  // 16 groups of qt=2
        const int sfx_len = 8;
        const int sel_cap = 128;
        const size_t out_n = size_t(rows) * size_t(kDInner);
        auto h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        Buffer d_q(h_q);

        HostNvfp4Pool hsfx = make_nvfp4_pool(sfx_len, kNKv, rng, 0.5f, false);
        DevNvfp4Pool dsfx(hsfx);

        const int lens[3] = {1024, 4080, 512};
        const size_t expect_cap[3] = {
            md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(1024, kNKv),
            md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(4080, kNKv),
            md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(4080, kNKv),  // high-water reuse on shrink
        };
        const size_t qh_b = md::qsa_a10_nvfp4_mpp_qh_bytes(rows, kNKv);
        const size_t part_floats = size_t(rows) * size_t(kNHead) * 16u * size_t(kDim + 2);
        Buffer d_qh(qh_b), d_part(part_floats * sizeof(float));
        Buffer d_ref(out_n * sizeof(float)), d_got(out_n * sizeof(float));

        const int gpu_cores = std::max(1, md::hw_topo().gpu_cores);
        const int cal_splits = md::qsa_a10_nvfp4_mpp_pick_splits_for_test(
            16, kNKv, sel_cap, gpu_cores, /*calibrated=*/true);

        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(1);

        for (int step = 0; step < 3; ++step) {
            const int pl = lens[step];
            HostNvfp4Pool hpfx = make_nvfp4_pool(pl, kNKv, rng, 0.4f + 0.2f * float(step), true);
            DevNvfp4Pool dpfx(hpfx);

            auto h_ids = make_sorted_sel_ids(rows, 2, pl, sfx_len, sel_cap, rng);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            for (int r = 0; r < rows; ++r) {
                int c = 0;
                const int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                while (c < sel_cap && rids[c] >= 0) ++c;
                h_cnt[size_t(r)] = c;
            }
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)].k_data = dsfx.k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_len = pl;
            }
            auto h_groups = build_groups(h_descs);

            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};

            ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));

            const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_b,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs, 4u, rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_ref.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
                /*force_splits=*/cal_splits, /*merge_v2=*/true);
            const bool ok_try = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_got.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s);
            ck(g::stream_synchronize(s));

            const size_t cap_now = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s);
            if (!ok_ref || !ok_try || cap_now != expect_cap[step]) {
                std::printf("FAIL regrow_shrink step=%d (pfx=%d): ok_ref=%d ok_try=%d cap=%zu (expect %zu)\n",
                            step, pl, int(ok_ref), int(ok_try), cap_now, expect_cap[step]);
                ++bad;
                continue;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "regrow_shrink_step%d_pfx%d", step, pl);
            bad += check_bit_exact_f32(d_got.read<float>(out_n), d_ref.read<float>(out_n), lbl);
        }

        // (c) Stream capture rejection on try(): must fail closed with 0 new pfx_f16 allocations.
        {
            StreamGuard cap_sg;
            g::Stream s_cap = cap_sg.s;
            HostNvfp4Pool hpfx = make_nvfp4_pool(64, kNKv, rng, 0.5f, false);
            DevNvfp4Pool dpfx(hpfx);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                h_descs[size_t(r)].k_data = dsfx.k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
                h_descs[size_t(r)].pfx_len = 64;
            }
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
            std::vector<int32_t> h_cnt(size_t(rows), 8);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

            g::Graph graph = nullptr;
            ck(g::begin_capture(s_cap));
            const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_got.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s_cap);
            ck(g::end_capture(s_cap, &graph));
            if (graph) (void) g::graph_destroy(graph);
            const size_t cap_pfx_b = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_cap);
            if (cap_ok || cap_pfx_b != 0ULL) {
                std::printf("FAIL stream_capturing guard: cap_ok=%d cap_pfx_b=%zu (expect false, 0)\n",
                            int(cap_ok), cap_pfx_b);
                ++bad;
            }

            // (d) Warmed stream ICB capture + 3x replay on f16pfx inline path (0 allocs inside capture).
            auto h_ids_d = make_sorted_sel_ids(rows, 2, 64, sfx_len, sel_cap, rng);
            std::vector<int32_t> h_cnt_d(static_cast<size_t>(rows), 0);
            for (int r = 0; r < rows; ++r) {
                int c = 0;
                const int32_t* rids = h_ids_d.data() + size_t(r) * size_t(sel_cap);
                while (c < sel_cap && rids[c] >= 0) ++c;
                h_cnt_d[size_t(r)] = c;
            }
            d_ids.put(h_ids_d.data(), h_ids_d.size() * sizeof(int32_t));
            d_cnt.put(h_cnt_d.data(), h_cnt_d.size() * sizeof(int32_t));
            auto h_groups = build_groups(h_descs);
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            const size_t f16_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(64, kNKv);
            Buffer d_f16(f16_b);
            const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};
            ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
            const bool ok_f16_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
                d_q.as<float>(), d_qh.ptr, qh_b, d_f16.ptr, f16_b,
                dpfx.k_buf.ptr, dpfx.v_buf.ptr, 64,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs, 4u, rows,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_ref.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s,
                /*force_splits=*/cal_splits, /*merge_v2=*/true);
            ck(g::stream_synchronize(s));
            auto v_ref = d_ref.read<float>(out_n);

            p::q4_qsa_a10_nvfp4_mpp_warm_stream(s_cap, rows, kNKv, 64);
            const size_t warm_pfx_b = md::qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(s_cap);
            const size_t alloc_before = g::metal::current_allocated_bytes();
            g::Graph graph2 = nullptr;
            ck(g::begin_capture(s_cap));
            const bool cap2_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_got.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, kNHead, kNKv, scale, s_cap);
            ck(g::end_capture(s_cap, &graph2));
            const size_t alloc_after = g::metal::current_allocated_bytes();
            if (!ok_f16_ref || warm_pfx_b != f16_b || !cap2_ok || !graph2 || alloc_after != alloc_before) {
                std::printf("FAIL warmed f16pfx ICB capture: ref=%d warm=%zu/%zu cap=%d alloc %zu->%zu\n",
                            int(ok_f16_ref), warm_pfx_b, f16_b, int(cap2_ok), alloc_before, alloc_after);
                ++bad;
                if (graph2) (void) g::graph_destroy(graph2);
            } else {
                g::GraphExec exec2 = nullptr;
                ck(g::graph_instantiate(&exec2, graph2));
                ck(g::graph_destroy(graph2));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::graph_launch(exec2, s_cap));
                    ck(g::stream_synchronize(s_cap));
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "warmed_f16pfx_icb_rep%d", rep);
                    bad += check_bit_exact_f32(d_got.read<float>(out_n), v_ref, lbl);
                }
                ck(g::graph_exec_destroy(exec2));
            }
        }

        // (e) Inline setBytes bit-exact parity for qdev_cow_f16pfx_inline across n_groups in {16, 24, 32, 64}.
        {
            HostNvfp4Pool hpfx = make_nvfp4_pool(256, kNKv, rng, 0.55f, false);
            DevNvfp4Pool dpfx(hpfx);
            const size_t f16_b = md::qsa_a10_nvfp4_mpp_pfx_f16_bytes(256, kNKv);
            Buffer d_f16(f16_b);
            const void* kv_refs[4] = {dpfx.k_buf.ptr, dpfx.v_buf.ptr, dsfx.k_buf.ptr, dsfx.v_buf.ptr};
            for (int ng : {16, 24, 32, 64}) {
                const int r_n = ng * 2;
                const size_t o_n = size_t(r_n) * size_t(kNHead * kDim);
                std::vector<float> hq = rand_vec(o_n, rng, -0.5f, 0.5f);
                std::vector<md::QsaA10SeqsDevDesc> hd(static_cast<size_t>(r_n));
                auto hids = make_sorted_sel_ids(r_n, 2, 256, sfx_len, sel_cap, rng);
                std::vector<int32_t> hcnt(static_cast<size_t>(r_n), 0);
                for (int r = 0; r < r_n; ++r) {
                    hd[size_t(r)].k_data = dsfx.k_buf.ptr;
                    hd[size_t(r)].v_data = dsfx.v_buf.ptr;
                    hd[size_t(r)].pfx_k_data = dpfx.k_buf.ptr;
                    hd[size_t(r)].pfx_v_data = dpfx.v_buf.ptr;
                    hd[size_t(r)].pfx_len = 256;
                    int c = 0;
                    const int32_t* rp = hids.data() + size_t(r) * size_t(sel_cap);
                    while (c < sel_cap && rp[c] >= 0) ++c;
                    hcnt[size_t(r)] = c;
                }
                auto hg = build_groups(hd);
                Buffer dq(hq);
                Buffer dids(hids.size() * sizeof(int32_t));
                dids.put(hids.data(), hids.size() * sizeof(int32_t));
                Buffer dcnt(hcnt.size() * sizeof(int32_t));
                dcnt.put(hcnt.data(), hcnt.size() * sizeof(int32_t));
                Buffer dgrp(hg.size() * sizeof(md::QsaA10SeqsGroupDesc));
                dgrp.put(hg.data(), hg.size() * sizeof(md::QsaA10SeqsGroupDesc));
                const size_t qhb = md::qsa_a10_nvfp4_mpp_qh_bytes(r_n, kNKv);
                Buffer dqh(qhb);
                const size_t pf = size_t(r_n) * size_t(kNHead) * 4u * size_t(kDim + 2);
                Buffer dp(pf * sizeof(float));
                Buffer dr(o_n * sizeof(float)), di(o_n * sizeof(float));
                ck(g::memset_device(dr.ptr, 0xFF, o_n * sizeof(float)));
                ck(g::memset_device(di.ptr, 0xFF, o_n * sizeof(float)));

                const bool ok_r = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
                    dq.as<float>(), dqh.ptr, qhb, d_f16.ptr, f16_b,
                    dpfx.k_buf.ptr, dpfx.v_buf.ptr, 256,
                    dgrp.as<md::QsaA10SeqsGroupDesc>(), ng, kv_refs, 4u, r_n,
                    dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                    nullptr, nullptr, dr.as<float>(), nullptr,
                    dp.as<float>(), pf, kDim, kNHead, kNKv, scale, s, 4, true);
                const bool ok_i = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_inline_raw(
                    dq.as<float>(), dqh.ptr, qhb, d_f16.ptr, f16_b,
                    dpfx.k_buf.ptr, dpfx.v_buf.ptr, 256,
                    hg.data(), ng, kv_refs, 4u, r_n,
                    dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                    nullptr, nullptr, di.as<float>(), nullptr,
                    dp.as<float>(), pf, kDim, kNHead, kNKv, scale, s, 4, true);
                ck(g::stream_synchronize(s));
                if (!ok_r || !ok_i) {
                    std::printf("FAIL f16pfx inline_raw ng=%d: ok_r=%d ok_i=%d\n", ng, int(ok_r), int(ok_i));
                    ++bad;
                    continue;
                }
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "f16pfx_inline_ng%d", ng);
                bad += check_bit_exact_f32(di.read<float>(o_n), dr.read<float>(o_n), lbl);
            }
        }

        p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    }

    std::printf("extra_coverage (G=4 pfx=1/15, regrow/shrink 1024->4080->512, stream_capturing, f16pfx inline<=64 + warmed ICB): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    std::mt19937 rng(0xC900F16u);
    const bool is_a10 = md::hw_topo().is_apple10;
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);

    int bad = 0;
    bad += test_policy_and_splits(is_a10, has_m4);
    if (!is_a10 || !has_m4) {
        std::printf("qsa_pfx_f16_parity (non-Apple10/non-Metal4 fail-closed 0 B): %s\n",
                    bad ? "FAIL" : "OK");
        return bad ? 1 : 0;
    }

    if (!md::qsa_a10_nvfp4_mpp_pfx_f16_ready()) {
        std::printf("FAIL: Apple10 Metal 4 pfx_f16 PSOs failed to compile\n");
        return 1;
    }

    // Isolate pfx_f16-vs-V3 bit-exact fallback assertions from Decode V4 routing on Apple10 Ultra.
    struct DecodeV4OffGuard {
        DecodeV4OffGuard() { md::set_metal_qsa_decode_v4_override_for_test(0); }
        ~DecodeV4OffGuard() { md::set_metal_qsa_decode_v4_override_for_test(-1); }
    } v4_off_guard;

    g::metal::set_optimize(true);
    bad += test_main_regimes(rng);
    bad += test_edge_cases(rng);
    bad += test_multi_room_mixed_prefix_fallback(rng);
    bad += test_zero_alloc_off_and_release(rng);
    bad += test_extra_coverage(rng);

    std::printf("qsa_pfx_f16_parity: %s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}
