// metal/poly_tests/qsa_a10_parity.cpp - Unit parity, policy/zero-VRAM checks,
// and Metal ICB Graph capture/replay for Apple10 QSA Attend (qsa_a10.*) and
// shared-prefix QSA scoring (STRATA_METAL_QSA_DECODE_SHARED_PFX).
//
// Runs live GPU parity of all SIMT kernels on BOTH Apple9 (M4) and Apple10 via
// metal_detail raw launchers while keeping QsaMppStore at 0 bytes when disabled.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_nvfp4_mpp.hpp"
#include "../src/poly/quantized.hpp"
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

namespace strata::poly::metal_detail {
size_t q4_qsa_mpp_store_bytes() noexcept;
}

namespace {

constexpr int kDim = 256;

constexpr const char* kSimtPipelines[] = {
    "q4_qsa_a10_attend_split_q8_full4",
    "q4_qsa_a10_attend_split_q8_gen",
    "q4_qsa_a10_attend_split_f16_full4",
    "q4_qsa_a10_attend_split_f16_gen",
    "q4_qsa_a10_attend_split_nvfp4_full4",
    "q4_qsa_a10_attend_split_nvfp4_gen",
    "q4_qsa_a10_attend_seqs_split_q8_full4",
    "q4_qsa_a10_attend_seqs_split_q8_gen",
    "q4_qsa_a10_attend_seqs_split_f16_full4",
    "q4_qsa_a10_attend_seqs_split_f16_gen",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
    "q4_qsa_a10_attend_split_q8_full4_fexp",
    "q4_qsa_a10_attend_split_nvfp4_full4_fexp",
    "q4_qsa_a10_attend_seqs_split_q8_full4_fexp",
    "q4_qsa_a10_merge_f32_w8",
    "q4_qsa_a10_merge_gate_half_w8",
    "q4_qsa_a10_merge_gate_q8_w8",
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow",
    "q4_qsa_a10_attend_seqs_split_q8_gen_cow",
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow_fexp",
};

inline size_t q8_1_row_bytes(int cols) {
    return size_t(cols >> 5) * 36ULL;
}

inline float sigmoidf_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct HostKvPool {
    int n_cells = 0;
    int n_kv = 0;
    bool is_q8 = true;
    bool is_nvfp4 = false;
    size_t k_cs = 0;
    size_t v_cs = 0;
    size_t nvfp4_rb = 0;
    std::vector<int8_t> k_codes;
    std::vector<uint16_t> k_scales;
    std::vector<int8_t> v_codes;
    std::vector<uint16_t> v_scales;
    std::vector<uint16_t> k_f16;
    std::vector<uint16_t> v_f16;
    std::vector<uint8_t> k_nvfp4;
    std::vector<uint8_t> v_nvfp4;

    double get_k(int row, int kvh, int d) const {
        if (is_nvfp4) {
            const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
            const uint8_t* base = k_nvfp4.data() + size_t(row) * nvfp4_rb + size_t(kvh) * hb;
            const uint8_t byte = base[size_t(d >> 1)];
            const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
            const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
            return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
        }
        if (is_q8) {
            const size_t k_ss = k_cs >> 5;
            const int8_t c = k_codes[size_t(row) * k_cs + size_t(kvh * kDim + d)];
            const float sc = ggml_fp16_to_fp32(k_scales[size_t(row) * k_ss + size_t(kvh * 8 + (d >> 5))]);
            return double(c) * double(sc);
        }
        return double(ggml_fp16_to_fp32(k_f16[(size_t(row) * size_t(n_kv) + size_t(kvh)) * size_t(kDim) + size_t(d)]));
    }

    double get_v(int row, int kvh, int d) const {
        if (is_nvfp4) {
            const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
            const uint8_t* base = v_nvfp4.data() + size_t(row) * nvfp4_rb + size_t(kvh) * hb;
            const uint8_t byte = base[size_t(d >> 1)];
            const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
            const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
            return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
        }
        if (is_q8) {
            const size_t v_ss = v_cs >> 5;
            const int8_t c = v_codes[size_t(row) * v_cs + size_t(kvh * kDim + d)];
            const float sc = ggml_fp16_to_fp32(v_scales[size_t(row) * v_ss + size_t(kvh * 8 + (d >> 5))]);
            return double(c) * double(sc);
        }
        return double(ggml_fp16_to_fp32(v_f16[(size_t(row) * size_t(n_kv) + size_t(kvh)) * size_t(kDim) + size_t(d)]));
    }
};

HostKvPool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng, float val_scale = 0.7f) {
    HostKvPool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    kv.is_q8 = false;
    kv.is_nvfp4 = true;
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    kv.nvfp4_rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    kv.k_nvfp4.assign(size_t(n_cells) * kv.nvfp4_rb, uint8_t(0));
    kv.v_nvfp4.assign(size_t(n_cells) * kv.nvfp4_rb, uint8_t(0));
    std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
    std::vector<float> tmp(kDim, 0.0f);
    for (int r = 0; r < n_cells; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.k_nvfp4.data() + size_t(r) * kv.nvfp4_rb + size_t(h) * hb);
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.v_nvfp4.data() + size_t(r) * kv.nvfp4_rb + size_t(h) * hb);
        }
    }
    // Inject edge-case UE4M3 scale bytes into cell 0 (zero, min subnormal, max subnormal, min normal, NaN, negative).
    if (n_cells > 0) {
        const uint8_t edge_sc[6] = {0x00u, 0x01u, 0x07u, 0x08u, 0x7Fu, 0x80u};
        for (int h = 0; h < n_kv; ++h) {
            uint8_t* kp = kv.k_nvfp4.data() + size_t(h) * hb;
            uint8_t* vp = kv.v_nvfp4.data() + size_t(h) * hb;
            for (int g = 0; g < 6; ++g) {
                kp[128u + size_t(g)] = edge_sc[g];
                vp[128u + size_t(g)] = edge_sc[5 - g];
            }
        }
    }
    return kv;
}

HostKvPool make_kv_pool(int n_cells, int n_kv, bool is_q8, std::mt19937& rng,
                        size_t extra_k_stride = 0, size_t extra_v_stride = 0, float val_scale = 0.7f) {
    HostKvPool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    kv.is_q8 = is_q8;
    if (is_q8) {
        kv.k_cs = size_t(n_kv) * size_t(kDim) + extra_k_stride;
        kv.v_cs = size_t(n_kv) * size_t(kDim) + extra_v_stride;
        const size_t k_ss = kv.k_cs >> 5;
        const size_t v_ss = kv.v_cs >> 5;
        kv.k_codes.assign(size_t(n_cells) * kv.k_cs, int8_t(0));
        kv.k_scales.assign(size_t(n_cells) * k_ss, uint16_t(0));
        kv.v_codes.assign(size_t(n_cells) * kv.v_cs, int8_t(0));
        kv.v_scales.assign(size_t(n_cells) * v_ss, uint16_t(0));
        std::uniform_int_distribution<int> cdist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.002f * val_scale, 0.015f * val_scale);
        for (int r = 0; r < n_cells; ++r) {
            for (int h = 0; h < n_kv; ++h) {
                for (int sb = 0; sb < 8; ++sb) {
                    kv.k_scales[size_t(r) * k_ss + size_t(h * 8 + sb)] = ggml_fp32_to_fp16(sdist(rng));
                    kv.v_scales[size_t(r) * v_ss + size_t(h * 8 + sb)] = ggml_fp32_to_fp16(sdist(rng));
                }
                for (int d = 0; d < kDim; ++d) {
                    kv.k_codes[size_t(r) * kv.k_cs + size_t(h * kDim + d)] = int8_t(cdist(rng));
                    kv.v_codes[size_t(r) * kv.v_cs + size_t(h * kDim + d)] = int8_t(cdist(rng));
                }
            }
        }
    } else {
        kv.k_f16.resize(size_t(n_cells) * size_t(n_kv) * size_t(kDim));
        kv.v_f16.resize(size_t(n_cells) * size_t(n_kv) * size_t(kDim));
        std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
        for (size_t i = 0; i < kv.k_f16.size(); ++i) {
            kv.k_f16[i] = ggml_fp32_to_fp16(fdist(rng));
            kv.v_f16[i] = ggml_fp32_to_fp16(fdist(rng));
        }
    }
    return kv;
}

struct DevKvPool {
    bool is_q8 = true;
    size_t k_cs = 0;
    size_t v_cs = 0;
    Buffer k_buf;
    Buffer k_sc;
    Buffer v_buf;
    Buffer v_sc;

    explicit DevKvPool(const HostKvPool& h)
        : is_q8(h.is_q8),
          k_cs(h.k_cs),
          v_cs(h.v_cs),
          k_buf(std::max<size_t>(64, h.is_q8 ? h.k_codes.size() : h.k_f16.size() * 2u)),
          k_sc(std::max<size_t>(64, h.is_q8 ? h.k_scales.size() * 2u : 64u)),
          v_buf(std::max<size_t>(64, h.is_q8 ? h.v_codes.size() : h.v_f16.size() * 2u)),
          v_sc(std::max<size_t>(64, h.is_q8 ? h.v_scales.size() * 2u : 64u)) {
        if (h.is_q8) {
            k_buf.put(h.k_codes.data(), h.k_codes.size());
            k_sc.put(h.k_scales.data(), h.k_scales.size() * 2u);
            v_buf.put(h.v_codes.data(), h.v_codes.size());
            v_sc.put(h.v_scales.data(), h.v_scales.size() * 2u);
        } else {
            k_buf.put(h.k_f16.data(), h.k_f16.size() * 2u);
            v_buf.put(h.v_f16.data(), h.v_f16.size() * 2u);
        }
    }

    const uint16_t* keys_f16() const { return is_q8 ? nullptr : k_buf.as<uint16_t>(); }
    const uint16_t* vals_f16() const { return is_q8 ? nullptr : v_buf.as<uint16_t>(); }
    p::Kvq8 kq8() const {
        if (!is_q8) return {};
        return {k_buf.as<int8_t>(), k_sc.as<uint16_t>(), k_cs};
    }
    p::Kvq8 vq8() const {
        if (!is_q8) return {};
        return {v_buf.as<int8_t>(), v_sc.as<uint16_t>(), v_cs};
    }
};

std::vector<float> cpu_ref_attend(const std::vector<float>& q, const HostKvPool& kv,
                                  const std::vector<int32_t>& sel_ids, int sel_cap,
                                  const std::vector<int32_t>& sel_count,
                                  int n_head, int n_kv, int rows, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(kDim), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int cnt = sel_count[r];
        if (cnt <= 0) continue;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            std::vector<double> scores(static_cast<size_t>(cnt), 0.0);
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < cnt; ++j) {
                int cell = sel_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv.get_k(cell, kvh, d);
                scores[j] = dot * double(scale);
                mx = std::max(mx, scores[j]);
            }
            if (!std::isfinite(mx)) continue;
            double denom = 0.0;
            std::vector<double> acc(kDim, 0.0);
            for (int j = 0; j < cnt; ++j) {
                int cell = sel_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                const double w = std::exp(scores[j] - mx);
                denom += w;
                for (int d = 0; d < kDim; ++d) acc[d] += w * kv.get_v(cell, kvh, d);
            }
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            float* op = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            for (int d = 0; d < kDim; ++d) op[d] = float(acc[d] * inv);
        }
    }
    return out;
}

std::vector<float> cpu_ref_attend_cow_row(const float* q_row, const HostKvPool* pfx, const HostKvPool& sfx,
                                          int pfx_len, const int32_t* sel_ids, int cnt,
                                          int n_head, int n_kv, float scale) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(n_head) * size_t(kDim), 0.0f);
    if (cnt <= 0) return out;
    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        const float* qp = q_row + size_t(h) * size_t(kDim);
        std::vector<double> scores(static_cast<size_t>(cnt), -std::numeric_limits<double>::infinity());
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostKvPool& kv = in_pfx ? *pfx : sfx;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv.get_k(row, kvh, d);
            scores[j] = dot * double(scale);
            mx = std::max(mx, scores[j]);
        }
        if (!std::isfinite(mx)) continue;
        double denom = 0.0;
        std::vector<double> acc(kDim, 0.0);
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostKvPool& kv = in_pfx ? *pfx : sfx;
            const double w = std::exp(scores[j] - mx);
            denom += w;
            for (int d = 0; d < kDim; ++d) acc[d] += w * kv.get_v(row, kvh, d);
        }
        const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* op = out.data() + size_t(h) * size_t(kDim);
        for (int d = 0; d < kDim; ++d) op[d] = float(acc[d] * inv);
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

std::vector<float> apply_gate_ref(const std::vector<float>& att, const std::vector<float>& qg,
                                  int rows, int n_head) {
    const int d_inner = n_head * kDim;
    std::vector<float> out(size_t(rows) * size_t(d_inner));
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const size_t base = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            const size_t gbase = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(2 * kDim) + size_t(kDim);
            for (int d = 0; d < kDim; ++d) {
                out[base + d] = att[base + d] * sigmoidf_ref(qg[gbase + d]);
            }
        }
    }
    return out;
}

int check_rel(const std::vector<float>& got, const std::vector<float>& ref,
              float tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const float rel = max_abs / (1e-5f + max_ref);
    if (nonfin > 0 || rel > tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g (tol=%g)\n", label, nonfin, max_abs, rel, tol);
        return 1;
    }
    return 0;
}

int test_policy_and_guards(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Tier-aware default check (with overrides cleared to -1) + autotune=0 rollback
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_a10_solo_cow_set_override(-1);
    p::metal_qsa_seqs_split_boost_set_override(-1);
    p::metal_qsa_decode_shared_pfx_set_override(-1);

    const auto td = md::metal_tier_defaults_now();
    const auto& topo = md::hw_topo();
    const bool a10_opt = is_a10 && g::metal::optimize();
    const bool m3_ops_on = !is_a10 && !topo.is_apple11 && md::metal_m3_ops_opt_enabled();
    if (!std::getenv("STRATA_METAL_QSA_A10_FAST")) {
        expect(p::metal_qsa_a10_fast_enabled() == (g::metal::optimize() && ((is_a10 && td.qsa_a10_fast) || m3_ops_on)),
               "QSA_A10_FAST default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_FEXP")) {
        expect(p::metal_qsa_a10_fexp_enabled() == (p::metal_qsa_a10_fast_enabled() && td.qsa_a10_fexp),
               "QSA_A10_FEXP default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_MERGE_V2")) {
        expect(p::metal_qsa_a10_merge_v2_enabled() ==
                   (p::metal_qsa_a10_fast_enabled() && (td.qsa_a10_merge_v2 || m3_ops_on)),
               "QSA_A10_MERGE_V2 default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_COW")) {
        expect(p::metal_qsa_a10_cow_enabled() == (p::metal_qsa_a10_fast_enabled() && td.qsa_a10_cow),
               "QSA_A10_COW default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_SOLO_COW")) {
        expect(p::metal_qsa_a10_solo_cow_enabled() ==
                   (p::metal_qsa_a10_fast_enabled() && p::metal_qsa_a10_cow_enabled() && td.qsa_a10_solo_cow),
               "QSA_A10_SOLO_COW default must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_SEQS_SPLIT_BOOST")) {
        const int want_boost = (p::metal_qsa_a10_fast_enabled() && p::metal_qsa_a10_merge_v2_enabled())
                                   ? td.qsa_seqs_split_boost
                                   : 0;
        expect(p::metal_qsa_seqs_split_boost() == want_boost, "seqs_split_boost default must match tier default");
        expect(p::metal_qsa_seqs_split_boost_enabled() == (want_boost > 0),
               "QSA_SEQS_SPLIT_BOOST default enabled must match tier default");
    }
    if (!std::getenv("STRATA_METAL_QSA_DECODE_SHARED_PFX")) {
        expect(p::metal_qsa_decode_shared_pfx_enabled() == (a10_opt && td.qsa_decode_shared_pfx),
               "QSA_DECODE_SHARED_PFX default must match tier default");
    }
    md::set_metal_autotune_override_for_test(0);
    if (!std::getenv("STRATA_METAL_QSA_A10_FAST")) expect(!p::metal_qsa_a10_fast_enabled(), "QSA_A10_FAST autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_QSA_A10_FEXP")) expect(!p::metal_qsa_a10_fexp_enabled(), "QSA_A10_FEXP autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_QSA_A10_MERGE_V2")) expect(!p::metal_qsa_a10_merge_v2_enabled(), "QSA_A10_MERGE_V2 autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_QSA_A10_COW")) expect(!p::metal_qsa_a10_cow_enabled(), "QSA_A10_COW autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_QSA_A10_SOLO_COW")) expect(!p::metal_qsa_a10_solo_cow_enabled(), "QSA_A10_SOLO_COW autotune=0 OFF");
    if (!std::getenv("STRATA_METAL_QSA_SEQS_SPLIT_BOOST")) expect(p::metal_qsa_seqs_split_boost() == 0, "QSA_SEQS_SPLIT_BOOST autotune=0 -> 0");
    if (!std::getenv("STRATA_METAL_QSA_DECODE_SHARED_PFX")) expect(!p::metal_qsa_decode_shared_pfx_enabled(), "QSA_DECODE_SHARED_PFX autotune=0 OFF");
    md::set_metal_autotune_override_for_test(-1);

    // parse_qsa_seqs_split_boost_env checks
    expect(md::parse_qsa_seqs_split_boost_env(nullptr) == 0, "boost null -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("") == 0, "boost empty -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("0") == 0, "boost 0 -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("off") == 0, "boost off -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("1") == 1, "boost 1 -> 1");
    expect(md::parse_qsa_seqs_split_boost_env("true") == 1, "boost true -> 1");
    expect(md::parse_qsa_seqs_split_boost_env("16") == 16, "boost 16 -> 16");
    expect(md::parse_qsa_seqs_split_boost_env("64") == 64, "boost 64 -> 64");
    expect(md::parse_qsa_seqs_split_boost_env("65") == 0, "boost 65 out-of-range -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("bogus") == 0, "boost bogus -> 0");

    // Adaptive split policy checks
    expect(p::qsa_a10_pick_splits(1, 16, 2, 256, 2048, size_t(16) << 20, 40) >= 8, "pick_splits M=1 >= 8");
    expect(p::qsa_a10_pick_splits(8, 16, 2, 256, 2048, size_t(16) << 20, 40) >= 1, "pick_splits M=8 >= 1");
    expect(p::qsa_a10_pick_splits(1, 16, 4, 256, 2048, size_t(16) << 20, 40) >= 1, "pick_splits G=4 supported via _gen");
    expect(p::qsa_a10_pick_splits(0, 16, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits rows=0 -> 0");
    expect(p::qsa_a10_pick_splits(1, 16, 2, 128, 2048, size_t(16) << 20, 40) == 0, "pick_splits dim=128 -> 0");
    expect(p::qsa_a10_pick_splits(1, 34, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits G=17 -> 0");
    expect(p::qsa_a10_pick_splits(1, 15, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits n_head%n_kv!=0 -> 0");
    expect(p::qsa_a10_pick_splits(1, 16, 2, 256, 2048, 100, 40) == 0, "pick_splits tiny part_buf -> 0");
    expect(p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, true, 1) >= 16,
           "pick_splits_seqs boost=1 >= 16");
    expect(p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, false, 32) ==
               p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, false, 0),
           "pick_splits_seqs merge_v2=false ignores boost");

    if (!is_a10) {
        md::set_metal_m3_ops_opt_for_test(0);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);
        p::metal_qsa_seqs_split_boost_set_override(16);
        p::metal_qsa_decode_shared_pfx_set_override(1);
        expect(!p::metal_qsa_a10_fast_enabled(), "non-Apple10: fast must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_fexp_enabled(), "non-Apple10: fexp must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_merge_v2_enabled(), "non-Apple10: merge_v2 must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_cow_enabled(), "non-Apple10: cow must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "non-Apple10: solo_cow must stay OFF even with override=1");
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "non-Apple10: boost must stay OFF even with override=1");
        expect(!p::metal_qsa_decode_shared_pfx_enabled(), "non-Apple10: shared_pfx must stay OFF even with override=1");
        expect(md::q4_qsa_mpp_store_bytes() == 0, "non-Apple10: QsaMppStore must remain 0 bytes");
        md::set_metal_m3_ops_opt_for_test(-1);
    } else {
        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);
        p::metal_qsa_seqs_split_boost_set_override(16);
        expect(!p::metal_qsa_a10_fast_enabled(), "Apple10: fast=0 disables fast");
        expect(!p::metal_qsa_a10_fexp_enabled(), "Apple10: fast=0 disables fexp");
        expect(!p::metal_qsa_a10_merge_v2_enabled(), "Apple10: fast=0 disables merge_v2");
        expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: fast=0 disables cow");
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "Apple10: fast=0 disables solo_cow");
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "Apple10: fast=0 disables seqs_split_boost");

        p::metal_qsa_a10_fast_set_override(1);
        expect(p::metal_qsa_a10_fast_enabled(), "Apple10: fast=1 enables fast");
        expect(p::metal_qsa_a10_fexp_enabled(), "Apple10: fast=1+fexp=1 enables fexp");
        expect(p::metal_qsa_a10_merge_v2_enabled(), "Apple10: fast=1+merge_v2=1 enables merge_v2");
        expect(p::metal_qsa_a10_cow_enabled(), "Apple10: fast=1+cow=1 enables cow");
        expect(p::metal_qsa_a10_solo_cow_enabled(), "Apple10: fast=1+cow=1+solo_cow=1 enables solo_cow");
        expect(p::metal_qsa_seqs_split_boost_enabled(), "Apple10: fast=1+merge_v2=1+boost=16 enables boost");
        expect(p::metal_qsa_seqs_split_boost() == 16, "Apple10: boost value == 16");

        p::metal_qsa_a10_solo_cow_set_override(0);
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "Apple10: solo_cow=0 disables solo_cow");
        p::metal_qsa_a10_solo_cow_set_override(1);
        p::metal_qsa_a10_cow_set_override(0);
        expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: cow=0 disables cow");
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "Apple10: cow=0 disables solo_cow");

        p::metal_qsa_a10_merge_v2_set_override(0);
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "Apple10: merge_v2=0 disables seqs_split_boost");
    }

    // Reset overrides cleanly
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_a10_solo_cow_set_override(-1);
    p::metal_qsa_seqs_split_boost_set_override(-1);
    p::metal_qsa_decode_shared_pfx_set_override(-1);

    // Policy matrix for metal_qsa_nvfp4_fast_enabled() (STRATA_METAL_QSA_NVFP4_FAST)
    {
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const bool env_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_FAST") < 0);
        p::metal_qsa_nvfp4_fast_set_override(-1);
        if (env_unset) {
            md::set_metal_autotune_override_for_test(1);
            const md::MetalHwTopo on_tiers[] = {
                make_topo(false, 16, 8, 16),
                make_topo(false, 16, 10, 16),
                make_topo(false, 16, 16, 24),
                make_topo(false, 16, 20, 48),  // Apple9 M4 Pro (apple9-base)
                make_topo(false, 15, 8, 24),   // Apple9 M3 8c 24 GiB
                make_topo(false, 15, 10, 24),  // Apple9 M3 10c 24 GiB
                make_topo(false, 15, 10, 16),  // Apple9 M3 16 GiB (apple9-base)
                make_topo(false, 15, 14, 18),  // Apple9 M3 Pro 14c (apple9-base)
                make_topo(false, 15, 40, 128), // Apple9 M3 Max (apple9-base)
            };
            for (const auto& t : on_tiers) {
                md::set_hw_topo_override_for_test(&t);
                expect(p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: Apple9 base tier must default ON");
            }
            const md::MetalHwTopo off_tiers[] = {
                make_topo(false, 15, 7, 24),   // M3 < 8 cores
                make_topo(false, 14, 10, 24),  // M2 24 GiB (gen == 14)
                make_topo(false, 13, 32, 64),  // M1 Max (gen == 13)
                make_topo(false, 16, 7, 16),   // M4 < 8 cores
                make_topo(true, 17, 10, 16),   // Apple10
                make_topo(true, 17, 40, 64),   // Apple10 Max
                make_topo(true, 18, 20, 64),   // Apple11
            };
            for (const auto& t : off_tiers) {
                md::set_hw_topo_override_for_test(&t);
                expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: non-Apple9 / <8c / Apple10 / Apple11 must default OFF");
            }
            const md::MetalHwTopo m4_16g = make_topo(false, 16, 10, 16);
            const md::MetalHwTopo m3_24g = make_topo(false, 15, 10, 24);
            md::set_metal_autotune_override_for_test(0);
            md::set_hw_topo_override_for_test(&m4_16g);
            expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: autotune=0 must disable on M4");
            md::set_hw_topo_override_for_test(&m3_24g);
            expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: autotune=0 must disable on M3 24 GiB");
        }
        const md::MetalHwTopo m4_16g = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo m3_24g = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m3_16g = make_topo(false, 15, 10, 16);
        const md::MetalHwTopo a10_64g = make_topo(true, 17, 40, 64);
        md::set_metal_autotune_override_for_test(1);
        md::set_hw_topo_override_for_test(&m4_16g);
        p::metal_qsa_nvfp4_fast_set_override(0);
        expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: override=0 must disable on verified M4");
        md::set_hw_topo_override_for_test(&m3_24g);
        expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: override=0 must disable on verified M3 24 GiB");
        md::set_hw_topo_override_for_test(&m3_16g);
        p::metal_qsa_nvfp4_fast_set_override(1);
        expect(p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: override=1 must enable on M3 16 GiB");
        md::set_hw_topo_override_for_test(&a10_64g);
        expect(p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: override=1 must enable on Apple10");
        g::metal::set_optimize(false);
        expect(!p::metal_qsa_nvfp4_fast_enabled(), "nvfp4_fast: optimize=false must disable");
        g::metal::set_optimize(true);

        p::metal_qsa_nvfp4_fast_set_override(-1);
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }

    // Policy matrix for metal_qsa_a9_cow_fast_enabled() (STRATA_METAL_QSA_A9_COW_FAST, default OFF)
    {
        const bool env_unset = (md::parse_optional_bool_env("STRATA_METAL_QSA_A9_COW_FAST") < 0);
        p::metal_qsa_a9_cow_fast_set_override(-1);
        if (env_unset) {
            md::set_metal_autotune_override_for_test(1);
            expect(!p::metal_qsa_a9_cow_fast_enabled(), "a9_cow_fast: default must be OFF even with autotune=1");
            md::set_metal_autotune_override_for_test(0);
            expect(!p::metal_qsa_a9_cow_fast_enabled(), "a9_cow_fast: autotune=0 must be OFF");
            md::set_metal_autotune_override_for_test(-1);
        }
        p::metal_qsa_a9_cow_fast_set_override(1);
        expect(p::metal_qsa_a9_cow_fast_enabled(), "a9_cow_fast: override=1 must enable");
        g::metal::set_optimize(false);
        expect(!p::metal_qsa_a9_cow_fast_enabled(), "a9_cow_fast: optimize=false must disable");
        g::metal::set_optimize(true);
        p::metal_qsa_a9_cow_fast_set_override(0);
        expect(!p::metal_qsa_a9_cow_fast_enabled(), "a9_cow_fast: override=0 must disable");
        p::metal_qsa_a9_cow_fast_set_override(-1);
    }

    // Negative guards on raw launchers
    expect(!md::qsa_a10_attend_raw(nullptr, nullptr, nullptr, {}, {}, nullptr, 64, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                   256, 16, 2, 1, 1.0f, 0, s),
           "attend_raw null pointers must return false");
    expect(!md::qsa_a10_attend_nvfp4_raw(nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                         256, 16, 2, 1, 1.0f, 0, s),
           "attend_nvfp4_raw null pointers must return false");
    p::metal_qsa_a9_cow_fast_set_override(1);
    expect(!p::q4_qsa_a10_attend_nvfp4_cow_try(nullptr, nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                                               nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                               256, 16, 2, 1, 1.0f, 0, s),
           "attend_nvfp4_cow_try null pointers must return false");
    p::metal_qsa_a9_cow_fast_set_override(-1);
    p::Q4MetalKvSeqs empty_seqs{};
    expect(!md::qsa_a10_attend_seqs_raw(nullptr, empty_seqs, nullptr, 64, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        256, 16, 2, 1.0f, s),
           "attend_seqs_raw empty seqs must return false");

    std::printf("policy_and_guards: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_pipeline_compile() {
    int bad = 0;
    const auto& src = md::qsa_a10_source();
    for (const char* name : kSimtPipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_qsa_a10", src.c_str(), name, err);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", name, err.c_str());
            ++bad;
        }
    }
    if (!md::qsa_a10_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_fexp_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_fexp_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_merge_v2_ready()) {
        std::printf("FAIL compile: qsa_a10_merge_v2_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_cow_ready()) {
        std::printf("FAIL compile: qsa_a10_cow_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_cow_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_cow_fexp_ready() returned false\n");
        ++bad;
    }
    p::metal_qsa_nvfp4_fast_set_override(1);
    p::metal_qsa_a9_cow_fast_set_override(1);
    p::q4_qsa_a10_warm_pipelines();
    p::metal_qsa_a9_cow_fast_set_override(-1);
    p::metal_qsa_nvfp4_fast_set_override(-1);
    std::printf("pipeline_compile (%zu SIMT kernels): %s\n",
                sizeof(kSimtPipelines) / sizeof(kSimtPipelines[0]), bad ? "FAIL" : "OK");
    return bad;
}

int test_single_seq_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 2200;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    const int row_cases[] = {1, 4, 8, 12, 16};
    const int ring_cases[] = {0, 1024};

    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool is_q8 = (kv_mode == 0);
        const size_t pad = is_q8 ? 64u : 0u;
        HostKvPool hkv = make_kv_pool(n_cells, n_kv, is_q8, rng, pad, pad);
        DevKvPool dkv(hkv);

        for (int ring : ring_cases) {
            for (int rows : row_cases) {
                std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
                const int edge_cnts[] = {0, 1, 7, 64, 2052, 513, 128, 255};
                const int max_id = (ring > 0) ? (ring * 2 - 1) : (n_cells - 1);
                std::uniform_int_distribution<int> id_dist(0, max_id);
                for (int r = 0; r < rows; ++r) {
                    h_cnt[r] = edge_cnts[(r + rows) % 8];
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                    }
                }

                Buffer d_q(h_q);
                Buffer d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

                const std::vector<float> ref_f32 =
                    cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, ring);
                const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                // Poison buffers with 0xFF before launch
                const size_t out_n = size_t(rows) * size_t(d_inner);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                Buffer d_out_f32(out_n * sizeof(float));
                Buffer d_out_xh(out_n * sizeof(uint16_t));
                Buffer d_out_q8(q8_b);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));

                // 1) out_f32 only
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), nullptr, nullptr, d_out_f32.as<float>(),
                                            nullptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq f32 launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                // 2) out_xh + qg
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), d_qg.as<float>(), d_out_xh.ptr,
                                            nullptr, nullptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq xh launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                // 3) q8_out + qg
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), d_qg.as<float>(), nullptr,
                                            nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq q8_out launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_f32 = d_out_f32.read<float>(out_n);
                auto got_xh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> got_xh(out_n);
                for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                auto got_q8_raw = d_out_q8.read<uint8_t>(q8_b);
                auto got_q8 = decode_q8_1_rows(got_q8_raw, rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "single_f32(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "single_xh(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_xh, ref_gated, 2e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "single_q8(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_q8, ref_gated, 2.5e-2f, lbl);

                // 4) QSA_A10_FEXP + QSA_A10_MERGE_V2 (_w8) with high splits (32 / 64) on Q8_0
                if (is_q8 && ring == 0 && (rows == 1 || rows == 8)) {
                    const int split_cases[] = {16, 32, 64};
                    for (int ns : split_cases) {
                        if (size_t(rows) * size_t(n_head) * size_t(ns) * size_t(kDim + 2) > part_floats) continue;
                        ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                        ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                        ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                        bool ok1 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), nullptr,
                            nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        bool ok2 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_qg.as<float>(),
                            d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        bool ok3 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_qg.as<float>(),
                            nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        if (!ok1 || !ok2 || !ok3) {
                            std::printf("FAIL fexp+merge_v2 launch (M=%d ns=%d)\n", rows, ns);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        auto gf = d_out_f32.read<float>(out_n);
                        auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                        std::vector<float> gxh(out_n);
                        for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                        auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_f32(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gf, ref_f32, 1.5e-3f, lbl);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_xh(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_q8(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
                    }
                }
            }
        }
    }
    std::printf("single_seq_parity (+fexp +merge_v2): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_parity_and_guards(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 320;
    const size_t part_floats = size_t(16) * 16u * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    // Negative guards: misaligned k_nvfp4 / v_nvfp4 (2B offset) and part_floats too small.
    {
        const int n_head = 16, n_kv = 2, rows = 1;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
        Buffer d_k(rb * 8u + 16u), d_v(rb * 8u + 16u);
        Buffer d_q(size_t(n_head) * size_t(kDim) * sizeof(float));
        Buffer d_out(size_t(n_head) * size_t(kDim) * sizeof(float));
        Buffer d_ids(size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(sizeof(int32_t));
        const size_t per_split = size_t(rows) * size_t(n_head) * size_t(kDim + 2);
        auto* k_mis = d_k.as<uint8_t>() + 2;
        auto* v_mis = d_v.as<uint8_t>() + 2;
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), k_mis, d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: 2B-misaligned k_nvfp4 must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), v_mis,
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: 2B-misaligned v_nvfp4 must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), per_split - 1u,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: part_floats < per_split must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), 0u,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: part_floats == 0 must return false\n");
            ++bad;
        }
    }

    struct GeomCase {
        int n_head;
        int n_kv;
        bool full_rows;
    };
    const GeomCase geoms[] = {
        {16, 2, true},   // G=8 (Qwen4, full4)
        {8, 2, false},   // G=4 (full4)
        {12, 2, false},  // G=6 (gen)
        {2, 2, false},   // G=1 (gen)
    };
    const int ring_cases[] = {0, 200};
    const int q4_rows[] = {1, 2, 4, 8, 16};
    const int gen_rows[] = {1, 4};

    for (const GeomCase& gc : geoms) {
        const int n_head = gc.n_head;
        const int n_kv = gc.n_kv;
        const int G = n_head / n_kv;
        const int d_inner = n_head * kDim;
        HostKvPool hkv = make_nvfp4_pool(n_cells, n_kv, rng);
        Buffer d_k(hkv.k_nvfp4.size());
        d_k.put(hkv.k_nvfp4.data(), hkv.k_nvfp4.size());
        Buffer d_v(hkv.v_nvfp4.size());
        d_v.put(hkv.v_nvfp4.data(), hkv.v_nvfp4.size());

        const int* row_ptr = gc.full_rows ? q4_rows : gen_rows;
        const int n_row_cases = gc.full_rows ? 5 : 2;

        for (int ring : ring_cases) {
            for (int ri = 0; ri < n_row_cases; ++ri) {
                const int rows = row_ptr[ri];
                std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
                const int edge_cnts[] = {0, 1, 3, 4, 5, 7, 64, 255, 513, 2052};
                const int max_id = (ring > 0) ? (ring * 2 - 1) : (n_cells - 1);
                std::uniform_int_distribution<int> id_dist(0, max_id);

                for (int r = 0; r < rows; ++r) {
                    const int cnt = edge_cnts[(r + rows + ring) % 10];
                    h_cnt[r] = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                    }
                    // Ensure cell 0 (edge-case UE4M3 scales) is exercised.
                    if (cnt >= 1 && r == 0) {
                        h_ids[0] = 0;
                    }
                    // Inject negative sentinels: all-neg block of 4, mixed single neg, and tail neg.
                    if (cnt >= 16) {
                        h_ids[size_t(r) * size_t(sel_cap) + 4u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 5u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 6u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 7u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 9u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(cnt - 1)] = -1;
                    }
                }
                // Make one row entirely negative sentinels when rows >= 4 (must yield exact zeros).
                if (rows >= 4) {
                    h_cnt[rows - 1] = 11;
                    for (int j = 0; j < 11; ++j) {
                        h_ids[size_t(rows - 1) * size_t(sel_cap) + size_t(j)] = -1;
                    }
                }

                Buffer d_q(h_q);
                Buffer d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

                const std::vector<float> ref_f32 =
                    cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, ring);
                const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                const size_t out_n = size_t(rows) * size_t(d_inner);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                Buffer d_out_f32(out_n * sizeof(float));
                Buffer d_out_xh(out_n * sizeof(uint16_t));
                Buffer d_out_q8(q8_b);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));

                bool ok1 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_f32.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                bool ok2 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                bool ok3 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                if (!ok1 || !ok2 || !ok3) {
                    std::printf("FAIL nvfp4 launch (G=%d ring=%d M=%d)\n", G, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_f32 = d_out_f32.read<float>(out_n);
                auto got_xh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> got_xh(out_n);
                for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                auto got_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "nvfp4_f32(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_xh(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_xh, ref_gated, 2e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_q8(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_q8, ref_gated, 2.5e-2f, lbl);

                // Fused gate_q8 + out_f32 path
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                if (!md::qsa_a10_attend_nvfp4_raw(
                        d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                        d_qg.as<float>(), nullptr, d_out_f32.as<float>(), d_out_q8.ptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL nvfp4 fused q8+f32 launch (G=%d ring=%d M=%d)\n", G, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto fused_f32 = d_out_f32.read<float>(out_n);
                auto fused_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                std::snprintf(lbl, sizeof lbl, "nvfp4_fused_f32(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(fused_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_fused_q8(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(fused_q8, ref_gated, 2.5e-2f, lbl);

                // Check exact zeros for all-negative-sentinel row.
                if (rows >= 4) {
                    const size_t r0 = size_t(rows - 1) * size_t(d_inner);
                    for (size_t i = 0; i < size_t(d_inner); ++i) {
                        if (got_f32[r0 + i] != 0.0f || got_xh[r0 + i] != 0.0f || fused_q8[r0 + i] != 0.0f) {
                            std::printf("FAIL nvfp4 all-neg row not zero (G=%d ring=%d M=%d idx=%zu)\n",
                                        G, ring, rows, i);
                            ++bad;
                            break;
                        }
                    }
                }

                // merge_v2 (_w8) + optional fexp with high splits (16 / 32 / 64) on G=8 ring=0.
                if (G == 8 && ring == 0 && (rows == 1 || rows == 4 || rows == 16)) {
                    const int split_cases[] = {16, 32, 64};
                    for (int fexp_i = 0; fexp_i < 2; ++fexp_i) {
                        const bool use_fexp = (fexp_i != 0);
                        for (int ns : split_cases) {
                            if (size_t(rows) * size_t(n_head) * size_t(ns) * size_t(kDim + 2) > part_floats) continue;
                            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                            ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                            ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                            bool m1 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                nullptr, nullptr, d_out_f32.as<float>(), nullptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            bool m2 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), d_out_xh.ptr, d_out_f32.as<float>(), nullptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            bool m3 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            if (!m1 || !m2 || !m3) {
                                std::printf("FAIL nvfp4 w8 launch (fexp=%d M=%d ns=%d)\n", int(use_fexp), rows, ns);
                                ++bad;
                                continue;
                            }
                            ck(g::stream_synchronize(s));
                            auto gf = d_out_f32.read<float>(out_n);
                            auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                            std::vector<float> gxh(out_n);
                            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                            auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                            const float ftol = use_fexp ? 1.5e-3f : 3e-4f;
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_f32(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gf, ref_f32, ftol, lbl);
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_xh(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gxh, ref_gated, use_fexp ? 2.5e-3f : 2e-3f, lbl);
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_q8(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
                        }
                    }
                }
            }
        }
    }
    std::printf("nvfp4_parity_and_guards (full4+gen+ring+sentinel+w8+fexp): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_cow_fail_closed(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    p::metal_qsa_a9_cow_fast_set_override(0);
    p::metal_qsa_a10_solo_cow_set_override(0);
    const int n_head = 16, n_kv = 2, d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 256;
    const int pfx_len = 64;
    const int sfx_cells = 64;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    HostKvPool hpfx = make_nvfp4_pool(pfx_len, n_kv, rng, 0.9f);
    HostKvPool hsfx = make_nvfp4_pool(sfx_cells, n_kv, rng, 0.35f);
    Buffer d_k_pfx(hpfx.k_nvfp4.size());
    d_k_pfx.put(hpfx.k_nvfp4.data(), hpfx.k_nvfp4.size());
    Buffer d_v_pfx(hpfx.v_nvfp4.size());
    d_v_pfx.put(hpfx.v_nvfp4.data(), hpfx.v_nvfp4.size());
    Buffer d_k_sfx(hsfx.k_nvfp4.size());
    d_k_sfx.put(hsfx.k_nvfp4.data(), hsfx.k_nvfp4.size());
    Buffer d_v_sfx(hsfx.v_nvfp4.size());
    d_v_sfx.put(hsfx.v_nvfp4.data(), hsfx.v_nvfp4.size());

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = d_k_pfx.as<uint8_t>();
    pfx.v_nvfp4 = d_v_pfx.as<uint8_t>();
    pfx.pfx_len = pfx_len;

    const int row_cases[] = {1, 4};
    for (int rows : row_cases) {
        const size_t out_n = size_t(rows) * size_t(d_inner);
        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 37);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        std::vector<int32_t> h_ids_pfx_only(size_t(rows) * size_t(sel_cap), -1);

        std::uniform_int_distribution<int> id_dist(0, pfx_len + sfx_cells - 1);
        std::uniform_int_distribution<int> pfx_dist(0, pfx_len - 1);
        std::vector<float> ref_f32(out_n, 0.0f);
        std::vector<float> ref_pfx_only(out_n, 0.0f);
        for (int r = 0; r < rows; ++r) {
            int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
            int32_t* row_pfx_ids = h_ids_pfx_only.data() + size_t(r) * size_t(sel_cap);
            for (int j = 0; j < h_cnt[r]; ++j) {
                row_ids[j] = (j % 11 == 5) ? -1 : id_dist(rng);
                row_pfx_ids[j] = (j % 11 == 5) ? -1 : pfx_dist(rng);
            }
            // Pin prefix, exact boundary, and suffix indices.
            row_ids[0] = 0;
            row_ids[1] = pfx_len - 1;
            row_ids[2] = pfx_len;
            row_ids[3] = pfx_len + 1;
            row_ids[4] = pfx_len + sfx_cells - 1;
            row_pfx_ids[0] = 0;
            row_pfx_ids[1] = pfx_len - 1;

            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_len, row_ids, h_cnt[r],
                                             n_head, n_kv, scale);
            std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
            auto r2 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_len, row_pfx_ids, h_cnt[r],
                                             n_head, n_kv, scale);
            std::memcpy(ref_pfx_only.data() + size_t(r) * size_t(d_inner), r2.data(), size_t(d_inner) * sizeof(float));
        }
        const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);
        const std::vector<float> ref_pfx_gated = apply_gate_ref(ref_pfx_only, h_qg, rows, n_head);

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_ids_pfx(h_ids_pfx_only.size() * sizeof(int32_t));
        d_ids_pfx.put(h_ids_pfx_only.data(), h_ids_pfx_only.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out_base(out_n * sizeof(float)), d_out_fast(out_n * sizeof(float));
        Buffer d_q8_base(q8_b), d_q8_fast(q8_b);

        auto run_case = [&](const char* tag, const uint8_t* k_sfx_ptr, const uint8_t* v_sfx_ptr,
                            const int32_t* ids_ptr, const std::vector<float>& ref_u,
                            const std::vector<float>& ref_g) {
            // 1) q4_qsa_attend_nvfp4(..., &pfx): FAST=0 vs FAST=1 must be bit-exact and match CoW ref.
            ck(g::memset_device(d_out_base.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_fast.ptr, 0xFF, out_n * sizeof(float)));
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_nvfp4_fast_set_override(0);
            p::metal_qsa_a10_merge_v2_set_override(0);
            p::metal_qsa_a10_fexp_set_override(0);
            p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                                   ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                                   d_out_base.as<float>(), d_part.as<float>(), part_floats,
                                   kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_nvfp4_fast_set_override(1);
            p::metal_qsa_a10_merge_v2_set_override(1);
            p::metal_qsa_a10_fexp_set_override(1);
            p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                                   ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                                   d_out_fast.as<float>(), d_part.as<float>(), part_floats,
                                   kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            auto got_base = d_out_base.read<float>(out_n);
            auto got_fast = d_out_fast.read<float>(out_n);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "nvfp4_cow_attend_%s(M=%d)", tag, rows);
            bad += check_rel(got_fast, ref_u, 3e-4f, lbl);
            if (std::memcmp(got_base.data(), got_fast.data(), out_n * sizeof(float)) != 0) {
                std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW output\n", lbl);
                ++bad;
            }

            // 2) q4_qsa_attend_nvfp4_gated_try(..., &pfx): FAST=0 vs FAST=1 must be bit-exact and match CoW ref.
            ck(g::memset_device(d_out_base.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_fast.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_q8_base.ptr, 0xFF, q8_b));
            ck(g::memset_device(d_q8_fast.ptr, 0xFF, q8_b));
            p::set_qsa_merge_gate_q8_for_test(1);
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_nvfp4_fast_set_override(0);
            p::metal_qsa_a10_merge_v2_set_override(0);
            p::metal_qsa_a10_fexp_set_override(0);
            const bool ok_base = p::q4_qsa_attend_nvfp4_gated_try(
                d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                d_out_base.as<float>(), d_qg.as<float>(), d_q8_base.ptr,
                d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_nvfp4_fast_set_override(1);
            p::metal_qsa_a10_merge_v2_set_override(1);
            p::metal_qsa_a10_fexp_set_override(1);
            const bool ok_fast = p::q4_qsa_attend_nvfp4_gated_try(
                d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                d_out_fast.as<float>(), d_qg.as<float>(), d_q8_fast.ptr,
                d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));
            p::set_qsa_merge_gate_q8_for_test(-1);

            if (ok_fast != ok_base) {
                std::printf("FAIL nvfp4_cow_gated_%s(M=%d): FAST=1 return %d != FAST=0 return %d\n",
                            tag, rows, int(ok_fast), int(ok_base));
                ++bad;
            } else if (ok_base) {
                auto g_base = d_out_base.read<float>(out_n);
                auto g_fast = d_out_fast.read<float>(out_n);
                auto q8_base_raw = d_q8_base.read<uint8_t>(q8_b);
                auto q8_fast_raw = d_q8_fast.read<uint8_t>(q8_b);
                std::snprintf(lbl, sizeof lbl, "nvfp4_cow_gated_f32_%s(M=%d)", tag, rows);
                bad += check_rel(g_fast, ref_u, 3e-4f, lbl);
                if (std::memcmp(g_base.data(), g_fast.data(), out_n * sizeof(float)) != 0) {
                    std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW f32\n", lbl);
                    ++bad;
                }
                auto q8_fast = decode_q8_1_rows(q8_fast_raw, rows, d_inner);
                std::snprintf(lbl, sizeof lbl, "nvfp4_cow_gated_q8_%s(M=%d)", tag, rows);
                bad += check_rel(q8_fast, ref_g, 2.5e-2f, lbl);
                if (std::memcmp(q8_base_raw.data(), q8_fast_raw.data(), q8_b) != 0) {
                    std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW q8\n", lbl);
                    ++bad;
                }
            }
        };

        run_case("2seg", d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                 d_ids.as<int32_t>(), ref_f32, ref_gated);
        run_case("pfx_only_null_sfx", nullptr, nullptr,
                 d_ids_pfx.as<int32_t>(), ref_pfx_only, ref_pfx_gated);
    }

    // Also verify multi-seq qsa_a10_attend_seqs_raw rejects is_nvfp4 != 0 (defers to #982 native batch NVFP4).
    {
        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = 2;
        seqs.is_nvfp4 = 1;
        seqs.k_data[0] = d_k_sfx.ptr;
        seqs.v_data[0] = d_v_sfx.ptr;
        seqs.k_data[1] = d_k_sfx.ptr;
        seqs.v_data[1] = d_v_sfx.ptr;
        Buffer d_q(size_t(2) * size_t(d_inner) * sizeof(float));
        Buffer d_ids(size_t(2) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(2) * sizeof(int32_t));
        Buffer d_out(size_t(2) * size_t(d_inner) * sizeof(float));
        if (md::qsa_a10_attend_seqs_raw(d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap,
                                        d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s)) {
            std::printf("FAIL nvfp4_cow_fail_closed: qsa_a10_attend_seqs_raw must reject is_nvfp4 != 0\n");
            ++bad;
        }
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_nvfp4_fast_set_override(-1);
    p::metal_qsa_a9_cow_fast_set_override(-1);
    p::metal_qsa_a10_solo_cow_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::set_qsa_merge_gate_q8_for_test(-1);
    std::printf("nvfp4_cow_fail_closed (has_cow + FAST=1 bit-exact): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_256k_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    const int n_head = 16, n_kv = 2, sel_cap = 2051, n_cells = 262144;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    const size_t pool_bytes = size_t(n_cells) * rb;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);

    // Tile a 1024-row quantized pattern into 262144 rows for realistic 256K DRAM locality with fast setup.
    const int tile_rows = 1024;
    HostKvPool tile = make_nvfp4_pool(tile_rows, n_kv, rng);
    std::vector<uint8_t> h_k(pool_bytes), h_v(pool_bytes);
    const size_t tile_bytes = size_t(tile_rows) * rb;
    for (size_t off = 0; off < pool_bytes; off += tile_bytes) {
        const size_t chunk = std::min(tile_bytes, pool_bytes - off);
        std::memcpy(h_k.data() + off, tile.k_nvfp4.data(), chunk);
        std::memcpy(h_v.data() + off, tile.v_nvfp4.data(), chunk);
    }
    Buffer d_k(pool_bytes);
    d_k.put(h_k.data(), pool_bytes);
    Buffer d_v(pool_bytes);
    d_v.put(h_v.data(), pool_bytes);
    Buffer d_part(part_floats * sizeof(float));

    const int row_cases[] = {1, 2, 4};
    int bad = 0;

    struct Cfg {
        const char* name;
        int fast;
        int nvfp4_fast;
        int mv2;
        int fexp;
        bool a10_only;
    };
    const Cfg cfgs[] = {
        {"legacy_split",     0, 0, 0, 0, false},
        {"qsa_nvfp4_fast",   0, 1, 0, 0, false},
        {"a10(FAST=1,MV2=0)",1, 0, 0, 0, true},
        {"a10+mv2(FEXP=0)",  1, 0, 1, 0, true},
        {"a10+mv2+fexp",     1, 0, 1, 1, true},
    };

    p::set_qsa_merge_gate_q8_for_test(1);
    for (int rows : row_cases) {
        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(static_cast<size_t>(rows), sel_cap);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        // Bucketed random draws yield strictly ascending unique IDs across [0, n_cells - 1] (matches Top-K output).
        const int bucket = n_cells / sel_cap;
        std::uniform_int_distribution<int> off_dist(0, bucket - 1);
        for (int r = 0; r < rows; ++r) {
            int32_t* row_p = h_ids.data() + size_t(r) * size_t(sel_cap);
            for (int j = 0; j < sel_cap; ++j) row_p[j] = j * bucket + off_dist(rng);
        }

        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_q8(q8_b);

        std::vector<float> base_q8;
        bool skipped = false;
        for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
            const Cfg& cfg = cfgs[ci];
            if (cfg.a10_only && !is_a10) continue;
            p::metal_qsa_a10_fast_set_override(cfg.fast);
            p::metal_qsa_nvfp4_fast_set_override(cfg.nvfp4_fast);
            p::metal_qsa_a10_merge_v2_set_override(cfg.mv2);
            p::metal_qsa_a10_fexp_set_override(cfg.fexp);
            ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));

            const bool ok = p::q4_qsa_attend_nvfp4_gated_try(
                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, d_qg.as<float>(), d_q8.ptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                if (ci == 0) {
                    std::printf("nvfp4_256k_parity(M=%d): SKIP (gated_try disabled)\n", rows);
                    skipped = true;
                    break;
                }
                std::printf("FAIL nvfp4_256k_parity %s M=%d returned false\n", cfg.name, rows);
                ++bad;
                continue;
            }
            if (ci == 0) {
                base_q8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
            } else {
                auto cand_q8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "nvfp4_256k_vs_base(M=%d,%s)", rows, cfg.name);
                bad += check_rel(cand_q8, base_q8, 2.5e-2f, lbl);
            }
        }
        if (skipped) break;
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_nvfp4_fast_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::set_qsa_merge_gate_q8_for_test(-1);
    return bad;
}

int test_multi_seq_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 1024;
    const size_t part_floats = size_t(32) * size_t(n_head) * 32u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    const int row_cases[] = {4, 8, 16, 32};

    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool is_q8 = (kv_mode == 0);
        // 4 distinct pools assigned round-robin across sequences
        std::vector<HostKvPool> hpools;
        std::vector<std::unique_ptr<DevKvPool>> dpools;
        hpools.reserve(4);
        dpools.reserve(4);
        for (int p_idx = 0; p_idx < 4; ++p_idx) {
            hpools.push_back(make_kv_pool(n_cells, n_kv, is_q8, rng));
            dpools.push_back(std::make_unique<DevKvPool>(hpools.back()));
        }

        for (int rows : row_cases) {
            std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
            p::Q4MetalKvSeqs seqs{};
            seqs.n_rows = rows;
            seqs.is_q8 = is_q8 ? 1 : 0;

            const int cnt_pat[] = {0, 1, 7, 64, 513, 1024, 2052, 128};
            std::uniform_int_distribution<int> id_dist(0, n_cells - 1);
            std::vector<float> ref_f32(size_t(rows) * size_t(d_inner), 0.0f);

            for (int r = 0; r < rows; ++r) {
                const int pidx = r % 4;
                if (is_q8) {
                    seqs.k_data[r] = dpools[pidx]->k_buf.ptr;
                    seqs.k_scales[r] = dpools[pidx]->k_sc.ptr;
                    seqs.v_data[r] = dpools[pidx]->v_buf.ptr;
                    seqs.v_scales[r] = dpools[pidx]->v_sc.ptr;
                } else {
                    seqs.k_data[r] = dpools[pidx]->k_buf.ptr;
                    seqs.v_data[r] = dpools[pidx]->v_buf.ptr;
                }
                h_cnt[r] = cnt_pat[r % 8];
                for (int j = 0; j < h_cnt[r]; ++j) {
                    h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                }
                std::vector<float> q1(h_q.begin() + ptrdiff_t(r * d_inner),
                                      h_q.begin() + ptrdiff_t((r + 1) * d_inner));
                std::vector<int32_t> ids1(h_ids.begin() + ptrdiff_t(size_t(r) * size_t(sel_cap)),
                                          h_ids.begin() + ptrdiff_t(size_t(r + 1) * size_t(sel_cap)));
                std::vector<int32_t> cnt1{h_cnt[r]};
                auto r1 = cpu_ref_attend(q1, hpools[pidx], ids1, sel_cap, cnt1, n_head, n_kv, 1, scale, 0);
                std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
            }
            const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

            Buffer d_q(h_q);
            Buffer d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
            Buffer d_out_f32(out_n * sizeof(float));
            Buffer d_out_xh(out_n * sizeof(uint16_t));
            Buffer d_out_q8(q8_b);

            const int boost_cases[] = {0, 1, 16};
            for (int boost : boost_cases) {
                if (boost > 0 && rows > 16) continue;
                const int m_v2 = (boost > 0) ? 1 : 0;
                const bool use_fexp = is_q8 && (boost == 16);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                bool ok1 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                bool ok2 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                bool ok3 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                if (!ok1 || !ok2 || !ok3) {
                    std::printf("FAIL seqs launch (q8=%d B=%d boost=%d)\n", is_q8, rows, boost);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto gf = d_out_f32.read<float>(out_n);
                auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> gxh(out_n);
                for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "seqs_f32(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gf, ref_f32, use_fexp ? 1.5e-3f : 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "seqs_xh(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "seqs_q8(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
            }
        }
    }
    std::printf("multi_seq_parity (+split_boost): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_multi_seq_cow_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL cow: %s\n", msg);
            ++bad;
        }
    };

    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 1024;
    const int pfx_cells = 256;
    const int sfx_cells = 512;
    const size_t part_floats = size_t(32) * size_t(16) * 32u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    // 1. Policy/override + hostile/invalid input guards (G=8, rows=4)
    {
        const int n_head = 16, n_kv = 2, rows = 4;
        const int d_inner = n_head * kDim;
        HostKvPool hpfx = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f);
        HostKvPool hsfx = make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.5f);
        HostKvPool hf16 = make_kv_pool(sfx_cells, n_kv, /*is_q8=*/false, rng);
        DevKvPool dpfx(hpfx), dsfx(hsfx), df16(hf16);

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_cnt = {16, 16, 16, 16};
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < 16; ++j) h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = j;
        }
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

        const int pfx_lens[4] = {0, 64, 128, 256};
        p::Q4MetalKvSeqs valid_cow{};
        valid_cow.n_rows = rows;
        valid_cow.is_q8 = 1;
        for (int r = 0; r < rows; ++r) {
            valid_cow.k_data[r] = dsfx.k_buf.ptr;
            valid_cow.k_scales[r] = dsfx.k_sc.ptr;
            valid_cow.v_data[r] = dsfx.v_buf.ptr;
            valid_cow.v_scales[r] = dsfx.v_sc.ptr;
            valid_cow.pfx_len[r] = pfx_lens[r];
            if (pfx_lens[r] > 0) {
                valid_cow.pfx_k_data[r] = dpfx.k_buf.ptr;
                valid_cow.pfx_k_scales[r] = dpfx.k_sc.ptr;
                valid_cow.pfx_v_data[r] = dpfx.v_buf.ptr;
                valid_cow.pfx_v_scales[r] = dpfx.v_sc.ptr;
            }
        }

        // Public gate tests
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a9_cow_fast_set_override(0);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_merge_v2_set_override(-1);
        p::metal_qsa_a10_cow_set_override(-1);
        if (!std::getenv("STRATA_METAL_QSA_A10_COW")) {
            const bool want_cow = p::metal_qsa_a10_fast_enabled() && md::metal_tier_defaults_now().qsa_a10_cow;
            expect(p::metal_qsa_a10_cow_enabled() == want_cow, "cow default must match tier default");
            md::set_metal_autotune_override_for_test(0);
            expect(!p::metal_qsa_a10_cow_enabled(), "cow autotune=0 must roll back to OFF");
            md::set_metal_autotune_override_for_test(-1);
        }
        if (!is_a10) {
            md::set_metal_m3_ops_opt_for_test(0);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(1);
            expect(!p::metal_qsa_a10_cow_enabled(), "non-Apple10: cow stays OFF");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "non-Apple10: public attend_seqs fails closed for CoW");
            md::set_metal_m3_ops_opt_for_test(-1);
        } else {
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_a10_cow_set_override(1);
            expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: fast=0 blocks cow");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: fast=0 blocks public attend_seqs CoW");

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(0);
            expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: cow=0 disables cow");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: cow=0 blocks public attend_seqs CoW");

            p::metal_qsa_a10_cow_set_override(1);
            expect(p::metal_qsa_a10_cow_enabled(), "Apple10: fast=1+cow=1 enables cow");
            expect(p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                             d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                             d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: fast=1+cow=1 launches public attend_seqs CoW");
            ck(g::stream_synchronize(s));

            p::Q4MetalKvSeqs neg_pub = valid_cow;
            neg_pub.pfx_len[2] = -4;
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), neg_pub, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: public attend_seqs rejects negative pfx_len");
        }
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a9_cow_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_merge_v2_set_override(-1);
        p::metal_qsa_a10_cow_set_override(-1);

        // Hostile/invalid guards on raw launcher
        auto raw_call = [&](const p::Q4MetalKvSeqs& sq) {
            return md::qsa_a10_attend_seqs_raw(d_q.as<float>(), sq, d_ids.as<int32_t>(), sel_cap,
                                               d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                               d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
        };
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_len[1] = -1;
            expect(!raw_call(sq), "raw guard: pfx_len < 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_data[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_k_data with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_scales[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_k_scales with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_v_data[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_v_data with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_v_scales[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_v_scales with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_data[1] = static_cast<const uint8_t*>(dpfx.k_buf.ptr) + 4;
            expect(!raw_call(sq), "raw guard: misaligned pfx_k_data returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_scales[1] = static_cast<const uint8_t*>(dpfx.k_sc.ptr) + 1;
            expect(!raw_call(sq), "raw guard: misaligned pfx_k_scales returns false");
        }
        {
            p::Q4MetalKvSeqs sq{};
            sq.n_rows = rows;
            sq.is_q8 = 0;
            for (int r = 0; r < rows; ++r) {
                sq.k_data[r] = df16.k_buf.ptr;
                sq.v_data[r] = df16.v_buf.ptr;
                sq.pfx_len[r] = pfx_lens[r];
                if (pfx_lens[r] > 0) {
                    sq.pfx_k_data[r] = df16.k_buf.ptr;
                    sq.pfx_k_scales[r] = dpfx.k_sc.ptr;
                    sq.pfx_v_data[r] = df16.v_buf.ptr;
                    sq.pfx_v_scales[r] = dpfx.v_sc.ptr;
                }
            }
            expect(!raw_call(sq), "raw guard: is_q8 == false with pfx_len > 0 returns false");
        }
    }

    // 2. Numerical parity on mixed CoW + non-CoW rows across G=8 (full4_cow, full4_cow_fexp) and G=6 (gen_cow)
    const int n_head_cases[] = {16, 12};  // G=8 (full4) and G=6 (gen)
    const int n_kv = 2;
    for (int n_head : n_head_cases) {
        const int G = n_head / n_kv;
        const int d_inner = n_head * kDim;
        const int rows = 8;

        // 2 distinct prefix pools (shared across multiple rows) + 4 distinct suffix pools
        std::vector<HostKvPool> hpfx_pools;
        std::vector<std::unique_ptr<DevKvPool>> dpfx_pools;
        for (int i = 0; i < 2; ++i) {
            hpfx_pools.push_back(make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.95f - 0.15f * float(i)));
            dpfx_pools.push_back(std::make_unique<DevKvPool>(hpfx_pools.back()));
        }
        std::vector<HostKvPool> hsfx_pools;
        std::vector<std::unique_ptr<DevKvPool>> dsfx_pools;
        for (int i = 0; i < 4; ++i) {
            hsfx_pools.push_back(make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.45f + 0.08f * float(i)));
            dsfx_pools.push_back(std::make_unique<DevKvPool>(hsfx_pools.back()));
        }

        const int pfx_lens[8] = {0, 64, 128, 256, 0, 64, 128, 256};
        const int pfx_idx[8]  = {-1, 0, 1, 0, -1, 0, 1, 0};
        const int cnt_arr[8]  = {259, 0, 13, 515, 3, 7, 1024, 10};

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(cnt_arr, cnt_arr + rows);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = rows;
        seqs.is_q8 = 1;
        std::vector<float> ref_f32(size_t(rows) * size_t(d_inner), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const int sidx = r % 4;
            const int pl = pfx_lens[r];
            seqs.k_data[r] = dsfx_pools[sidx]->k_buf.ptr;
            seqs.k_scales[r] = dsfx_pools[sidx]->k_sc.ptr;
            seqs.v_data[r] = dsfx_pools[sidx]->v_buf.ptr;
            seqs.v_scales[r] = dsfx_pools[sidx]->v_sc.ptr;
            seqs.pfx_len[r] = pl;
            const HostKvPool* hpfx_ptr = nullptr;
            if (pl > 0) {
                const int pi = pfx_idx[r];
                hpfx_ptr = &hpfx_pools[pi];
                seqs.pfx_k_data[r] = dpfx_pools[pi]->k_buf.ptr;
                seqs.pfx_k_scales[r] = dpfx_pools[pi]->k_sc.ptr;
                seqs.pfx_v_data[r] = dpfx_pools[pi]->v_buf.ptr;
                seqs.pfx_v_scales[r] = dpfx_pools[pi]->v_sc.ptr;
            } else {
                // Explicitly leave prefix pointers nullptr when pfx_len == 0
                seqs.pfx_k_data[r] = nullptr;
                seqs.pfx_k_scales[r] = nullptr;
                seqs.pfx_v_data[r] = nullptr;
                seqs.pfx_v_scales[r] = nullptr;
            }

            int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
            const int cnt = h_cnt[r];
            const int max_logical = pl + sfx_cells - 1;
            std::uniform_int_distribution<int> id_dist(0, max_logical);

            if (r == 7) {
                // All negative sentinels row
                for (int j = 0; j < cnt; ++j) row_ids[j] = -1;
            } else if (r == 4) {
                // Scalar-tail-only (cnt = 3, pfx_len = 0)
                row_ids[0] = 0;
                row_ids[1] = -1;
                row_ids[2] = 17;
            } else if (r == 5) {
                // 1 main loop (4) + 3 scalar tail spanning prefix, boundary, suffix, sentinel
                row_ids[0] = 0;
                row_ids[1] = pl - 1;
                row_ids[2] = pl;
                row_ids[3] = pl + 1;
                row_ids[4] = -1;
                row_ids[5] = pl - 1;
                row_ids[6] = pl + 42;
            } else if (cnt > 0) {
                for (int j = 0; j < cnt; ++j) {
                    row_ids[j] = (j % 17 == 11) ? -1 : id_dist(rng);
                }
                if (pl > 0 && cnt >= 13) {
                    // Explicit prefix, exact boundary, suffix, and aligned 4x sentinel skip
                    row_ids[0] = 0;
                    row_ids[1] = pl - 1;
                    row_ids[2] = pl;
                    row_ids[3] = pl + 1;
                    row_ids[4] = -1;
                    row_ids[5] = -1;
                    row_ids[6] = -1;
                    row_ids[7] = -1;
                    row_ids[8] = pl + 37;
                    row_ids[9] = -1;
                    row_ids[10] = pl / 2;
                    row_ids[11] = pl + sfx_cells - 1;
                    // Exercise exact boundary / prefix / sentinel in scalar tail when cnt % 4 != 0
                    row_ids[cnt - 1] = pl;
                    if (cnt >= 15) {
                        row_ids[cnt - 2] = pl - 1;
                        row_ids[cnt - 3] = -1;
                    }
                }
            }

            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             hpfx_ptr, hsfx_pools[sidx], pl,
                                             row_ids, cnt, n_head, n_kv, scale);
            std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
        }
        const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

        Buffer d_q(h_q);
        Buffer d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

        const size_t out_n = size_t(rows) * size_t(d_inner);
        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        Buffer d_out_f32(out_n * sizeof(float));
        Buffer d_out_xh(out_n * sizeof(uint16_t));
        Buffer d_out_q8(q8_b);

        struct Cfg { bool fexp; int merge_v2; int boost; };
        const Cfg cfgs[] = {
            {false, 0, 0},
            {false, 1, 16},
            {true,  0, 0},
            {true,  1, 16},
        };
        for (const Cfg& cfg : cfgs) {
            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
            bool ok1 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            bool ok2 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            bool ok3 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            if (!ok1 || !ok2 || !ok3) {
                std::printf("FAIL cow launch (G=%d fexp=%d mv2=%d boost=%d)\n",
                            G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto gf = d_out_f32.read<float>(out_n);
            auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
            std::vector<float> gxh(out_n);
            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
            auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

            const bool fexp_active = cfg.fexp && ((G & 3) == 0);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "cow_f32(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gf, ref_f32, fexp_active ? 1.5e-3f : 3e-4f, lbl);
            std::snprintf(lbl, sizeof lbl, "cow_xh(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
            std::snprintf(lbl, sizeof lbl, "cow_q8(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
        }
    }

    // 3. Metal Graph capture + 3x mutated replay with 2-segment CoW buffers (verifying prefix buffer residency)
    {
        const int n_head = 16, rows = 4;
        const int d_inner = n_head * kDim;
        HostKvPool hpfx0 = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f);
        HostKvPool hpfx1 = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.8f);
        DevKvPool dpfx0(hpfx0), dpfx1(hpfx1);
        std::vector<HostKvPool> hsfx;
        std::vector<std::unique_ptr<DevKvPool>> dsfx;
        for (int r = 0; r < rows; ++r) {
            hsfx.push_back(make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.5f));
            dsfx.push_back(std::make_unique<DevKvPool>(hsfx.back()));
        }

        const int pfx_lens[4] = {0, 64, 128, 256};
        const HostKvPool* hpfx_ptrs[4] = {nullptr, &hpfx0, &hpfx1, &hpfx0};
        const DevKvPool* dpfx_ptrs[4]  = {nullptr, &dpfx0, &dpfx1, &dpfx0};

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = rows;
        seqs.is_q8 = 1;
        for (int r = 0; r < rows; ++r) {
            seqs.k_data[r] = dsfx[r]->k_buf.ptr;
            seqs.k_scales[r] = dsfx[r]->k_sc.ptr;
            seqs.v_data[r] = dsfx[r]->v_buf.ptr;
            seqs.v_scales[r] = dsfx[r]->v_sc.ptr;
            seqs.pfx_len[r] = pfx_lens[r];
            if (pfx_lens[r] > 0) {
                seqs.pfx_k_data[r] = dpfx_ptrs[r]->k_buf.ptr;
                seqs.pfx_k_scales[r] = dpfx_ptrs[r]->k_sc.ptr;
                seqs.pfx_v_data[r] = dpfx_ptrs[r]->v_buf.ptr;
                seqs.pfx_v_scales[r] = dpfx_ptrs[r]->v_sc.ptr;
            }
        }

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        std::vector<int32_t> h_cnt = {32, 64, 128, 256};
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool launched = md::qsa_a10_attend_seqs_raw(
            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, nullptr, d_out.as<float>(), nullptr, d_part.as<float>(), part_floats,
            kDim, n_head, n_kv, scale, s, /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/16);
        ck(g::end_capture(s, &graph));
        if (!launched || !graph) {
            std::printf("FAIL cow graph_replay: capture failed\n");
            ++bad;
        } else {
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            const int cnt_iters[3][4] = {{0, 17, 259, 515}, {129, 0, 5, 1024}, {3, 131, 513, 9}};
            for (int it = 0; it < 3; ++it) {
                std::vector<float> ref(size_t(rows) * size_t(d_inner), 0.0f);
                for (int r = 0; r < rows; ++r) {
                    h_cnt[r] = cnt_iters[it][r];
                    const int pl = pfx_lens[r];
                    int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    std::uniform_int_distribution<int> id_dist(0, pl + sfx_cells - 1);
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        row_ids[j] = (j % 19 == 5) ? -1 : id_dist(rng);
                    }
                    if (pl > 0 && h_cnt[r] >= 5) {
                        row_ids[0] = 0;
                        row_ids[1] = pl - 1;
                        row_ids[2] = pl;
                        row_ids[3] = pl + 1;
                        row_ids[h_cnt[r] - 1] = (it == 0) ? (pl - 1) : ((it == 1) ? pl : -1);
                    }
                    auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                     hpfx_ptrs[r], hsfx[r], pl,
                                                     row_ids, h_cnt[r], n_head, n_kv, scale);
                    std::memcpy(ref.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
                }
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                auto got = d_out.read<float>(size_t(rows) * size_t(d_inner));
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "cow_graph_replay_iter%d", it);
                bad += check_rel(got, ref, 1.5e-3f, lbl);
            }
            ck(g::graph_exec_destroy(exec));
        }
    }

    std::printf("multi_seq_cow_parity (+G=8/G=6 +fexp +mv2 +ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_graph_capture_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16, n_kv = 2, rows = 4, sel_cap = 512, n_cells = 1024;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(rows) * size_t(n_head) * 32u * size_t(kDim + 2);
    HostKvPool hkv = make_kv_pool(n_cells, n_kv, /*is_q8=*/true, rng);
    DevKvPool dkv(hkv);

    std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
    std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
    std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
    std::vector<int32_t> h_cnt = {32, 64, 128, 256};
    Buffer d_q(h_q), d_qg(h_qg);
    Buffer d_ids(h_ids.size() * sizeof(int32_t));
    Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

    g::Graph graph = nullptr;
    g::GraphExec exec = nullptr;
    ck(g::begin_capture(s));
    const bool launched = md::qsa_a10_attend_splits_for_test(
        d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), nullptr,
        nullptr, d_out.as<float>(), nullptr, d_part.as<float>(), part_floats,
        kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, /*force_splits=*/16, /*merge_v2=*/true);
    ck(g::end_capture(s, &graph));
    if (!launched || !graph) {
        std::printf("FAIL graph_replay: capture failed\n");
        return 1;
    }
    ck(g::graph_instantiate(&exec, graph));
    ck(g::graph_destroy(graph));

    std::uniform_int_distribution<int> id_dist(0, n_cells - 1);
    const int cnt_iters[3][4] = {{0, 1, 7, 130}, {256, 512, 3, 64}, {17, 511, 0, 200}};
    for (int it = 0; it < 3; ++it) {
        for (int r = 0; r < rows; ++r) {
            h_cnt[r] = cnt_iters[it][r];
            for (int j = 0; j < h_cnt[r]; ++j) {
                h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
            }
        }
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        ck(g::graph_launch(exec, s));
        ck(g::stream_synchronize(s));
        auto got = d_out.read<float>(size_t(rows) * size_t(d_inner));
        auto ref = cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, 0);
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "graph_replay_iter%d", it);
        bad += check_rel(got, ref, 1.5e-3f, lbl);
    }
    ck(g::graph_exec_destroy(exec));
    std::printf("graph_capture_replay (3x mutated ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_shared_pfx_score(g::Stream s, std::mt19937& rng, bool is_a10) {
    if (!is_a10 || !md::qsa_a10_shared_pfx_ready()) {
        std::printf("shared_pfx_score: SKIP live MPP on non-Apple10 (policy/zero-VRAM verified)\n");
        return 0;
    }
    int bad = 0;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4;
    const int n_segs = 4;
    const int pfx_blocks = 128;
    const int sfx_cases[] = {0, 32};

    for (int f16_idx = 0; f16_idx < 2; ++f16_idx) {
        for (int sfx_blocks : sfx_cases) {
            const int max_blocks = pfx_blocks + sfx_blocks;
            const int score_stride = max_blocks + 8;
            const int rows = 8;
            std::vector<float> h_q = rand_vec(size_t(rows) * size_t(idx_heads) * size_t(idx_dim), rng, -0.8f, 0.8f);
            std::vector<float> h_pfx_f32 = rand_vec(size_t(pfx_blocks) * size_t(idx_dim), rng, -0.8f, 0.8f);
            std::vector<uint16_t> h_pfx_f16(h_pfx_f32.size());
            for (size_t i = 0; i < h_pfx_f32.size(); ++i) {
                h_pfx_f16[i] = ggml_fp32_to_fp16(h_pfx_f32[i]);
                if (f16_idx) h_pfx_f32[i] = ggml_fp16_to_fp32(h_pfx_f16[i]);
            }

            Buffer d_q(h_q);
            Buffer d_pfx(f16_idx ? h_pfx_f16.size() * 2u : h_pfx_f32.size() * 4u);
            if (f16_idx) d_pfx.put(h_pfx_f16.data(), h_pfx_f16.size() * 2u);
            else d_pfx.put(h_pfx_f32.data(), h_pfx_f32.size() * 4u);

            std::vector<std::vector<float>> h_sfx_f32(n_segs);
            std::vector<std::unique_ptr<Buffer>> d_sfx;
            d_sfx.reserve(n_segs);
            for (int seg = 0; seg < n_segs; ++seg) {
                h_sfx_f32[seg] = rand_vec(size_t(std::max(1, sfx_blocks)) * size_t(idx_dim), rng, -0.8f, 0.8f);
                if (f16_idx) {
                    std::vector<uint16_t> tmp(h_sfx_f32[seg].size());
                    for (size_t i = 0; i < tmp.size(); ++i) {
                        tmp[i] = ggml_fp32_to_fp16(h_sfx_f32[seg][i]);
                        h_sfx_f32[seg][i] = ggml_fp16_to_fp32(tmp[i]);
                    }
                    d_sfx.push_back(std::make_unique<Buffer>(tmp.size() * 2u));
                    d_sfx.back()->put(tmp.data(), tmp.size() * 2u);
                } else {
                    d_sfx.push_back(std::make_unique<Buffer>(h_sfx_f32[seg]));
                }
            }

            p::QsaA10SharedPfxScoreDesc desc{};
            desc.pfx_idx_pool = d_pfx.ptr;
            desc.pfx_blocks = pfx_blocks;
            desc.n_segs = n_segs;
            desc.total_rows = rows;
            desc.uniform_committed = 0;
            for (int seg = 0; seg < n_segs; ++seg) {
                desc.sfx_idx_pool[seg] = (sfx_blocks > 0) ? d_sfx[seg]->ptr : nullptr;
                desc.seg_at[seg] = nullptr;
                desc.seg_pos[seg] = int64_t((pfx_blocks - 4 + seg + sfx_blocks) * idx_block + 3);
                desc.seg_first[seg] = seg * 2;
                desc.seg_rows[seg] = 2;
            }

            auto verify_scores = [&](const std::vector<float>& got, const int64_t* seg_pos_arr,
                                     const char* tag) {
                const double sc = 1.0 / std::sqrt(double(idx_dim));
                for (int seg = 0; seg < n_segs; ++seg) {
                    for (int sr = 0; sr < desc.seg_rows[seg]; ++sr) {
                        const int r = desc.seg_first[seg] + sr;
                        const int64_t row_pos = seg_pos_arr[seg] + sr;
                        const int nb = int((row_pos + 1) / idx_block);
                        for (int b = 0; b < max_blocks; ++b) {
                            const float gval = got[size_t(r) * size_t(score_stride) + size_t(b)];
                            if (b >= nb) {
                                if (gval != -std::numeric_limits<float>::infinity()) {
                                    std::printf("FAIL shared_pfx %s mask r=%d b=%d got=%g\n", tag, r, b, gval);
                                    ++bad;
                                    break;
                                }
                                continue;
                            }
                            const float* kp = (b < pfx_blocks)
                                                  ? (h_pfx_f32.data() + size_t(b) * size_t(idx_dim))
                                                  : (h_sfx_f32[seg].data() + size_t(b - pfx_blocks) * size_t(idx_dim));
                            double sum = 0.0;
                            for (int h = 0; h < idx_heads; ++h) {
                                const float* qp = h_q.data() + (size_t(r) * size_t(idx_heads) + size_t(h)) * size_t(idx_dim);
                                double dot = 0.0;
                                for (int d = 0; d < idx_dim; ++d) dot += double(qp[d]) * double(kp[d]);
                                if (dot > 0.0) sum += dot;
                            }
                            const float ref = float(sum * sc);
                            if (std::fabs(gval - ref) > 2e-2f * (1.0f + std::fabs(ref))) {
                                std::printf("FAIL shared_pfx %s val r=%d b=%d got=%g ref=%g\n",
                                            tag, r, b, gval, ref);
                                ++bad;
                                break;
                            }
                        }
                    }
                }
            };

            const int dev_k_max = f16_idx ? 2 : 1;
            for (int dk = 0; dk < dev_k_max; ++dk) {
                const bool dev_k = (dk != 0);
                Buffer d_score(size_t(rows) * size_t(score_stride) * sizeof(float));
                ck(g::memset_device(d_score.ptr, 0, size_t(rows) * size_t(score_stride) * sizeof(float)));
                if (!md::qsa_a10_score_shared_pfx_raw(d_q.as<float>(), desc, d_score.as<float>(), score_stride,
                                                      max_blocks, idx_heads, idx_dim, idx_block,
                                                      f16_idx != 0, s, dev_k)) {
                    std::printf("FAIL shared_pfx launch (f16=%d sfx=%d dev_k=%d)\n", f16_idx, sfx_blocks, int(dev_k));
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                char tag[64];
                std::snprintf(tag, sizeof tag, "f16=%d,sfx=%d,devk=%d", f16_idx, sfx_blocks, int(dev_k));
                verify_scores(d_score.read<float>(size_t(rows) * size_t(score_stride)), desc.seg_pos, tag);

                // Device-side seg_at != nullptr + 2x Metal ICB Graph capture & mutated replay
                std::vector<std::unique_ptr<Buffer>> d_at_bufs;
                p::QsaA10SharedPfxScoreDesc gdesc = desc;
                for (int seg = 0; seg < n_segs; ++seg) {
                    d_at_bufs.push_back(std::make_unique<Buffer>(2u * sizeof(long long)));
                    gdesc.seg_at[seg] = d_at_bufs.back()->as<long long>();
                    gdesc.seg_pos[seg] = 0;
                }
                g::Graph graph = nullptr;
                g::GraphExec exec = nullptr;
                ck(g::begin_capture(s));
                const bool gok = md::qsa_a10_score_shared_pfx_raw(
                    d_q.as<float>(), gdesc, d_score.as<float>(), score_stride,
                    max_blocks, idx_heads, idx_dim, idx_block, f16_idx != 0, s, dev_k);
                ck(g::end_capture(s, &graph));
                if (!gok || !graph) {
                    std::printf("FAIL shared_pfx graph capture (%s)\n", tag);
                    ++bad;
                    continue;
                }
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                for (int it = 0; it < 2; ++it) {
                    int64_t iter_pos[p::QsaA10SharedPfxScoreDesc::kMaxSegs]{};
                    for (int seg = 0; seg < n_segs; ++seg) {
                        iter_pos[seg] = int64_t((pfx_blocks - 12 + seg * 2 + it * 4 + sfx_blocks) * idx_block + (it + 1));
                        const long long at_val[2] = {iter_pos[seg], 0};
                        d_at_bufs[seg]->put(at_val, sizeof(at_val));
                    }
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    char gtag[80];
                    std::snprintf(gtag, sizeof gtag, "%s,icb_it=%d", tag, it);
                    verify_scores(d_score.read<float>(size_t(rows) * size_t(score_stride)), iter_pos, gtag);
                }
                ck(g::graph_exec_destroy(exec));
            }
        }
    }
    std::printf("shared_pfx_score (Apple10 MPP): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_qsa_a10_solo_cow_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL solo_cow: %s\n", msg);
            ++bad;
        }
    };

    struct SoloCowRestore {
        ~SoloCowRestore() {
            p::metal_qsa_a10_fast_set_override(-1);
            p::metal_qsa_a10_fexp_set_override(-1);
            p::metal_qsa_a10_merge_v2_set_override(-1);
            p::metal_qsa_a10_cow_set_override(-1);
            p::metal_qsa_a10_solo_cow_set_override(-1);
            p::metal_qsa_seqs_split_boost_set_override(-1);
            p::set_qsa_merge_gate_q8_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } restore;

    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 1024;
    const int pfx_cells = 256;
    const int sfx_cells = 512;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    HostKvPool hpfx = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f);
    HostKvPool hsfx = make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.45f);
    DevKvPool dpfx(hpfx), dsfx(hsfx);

    p::QsaKv2Seg pfx{};
    pfx.k = {dpfx.k_buf.as<int8_t>(), dpfx.k_sc.as<uint16_t>()};
    pfx.v = {dpfx.v_buf.as<int8_t>(), dpfx.v_sc.as<uint16_t>()};
    pfx.pfx_len = pfx_cells;

    // 1. Default-OFF rollback & dependency gate checks (before any topo override)
    {
        std::vector<float> h_q = rand_vec(size_t(4) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_ids(size_t(4) * size_t(sel_cap), 0);
        std::vector<int32_t> h_cnt = {16, 16, 16, 16};
        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < 16; ++j) h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = pfx_cells - 8 + j;
        }
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(4) * size_t(d_inner) * sizeof(float));

        if (!is_a10) {
            md::set_metal_m3_ops_opt_for_test(0);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(1);
            p::metal_qsa_a10_solo_cow_set_override(1);
            expect(!p::metal_qsa_a10_solo_cow_enabled(), "non-Apple10: solo_cow stays OFF");
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "non-Apple10: solo_cow_try returns false");
            md::set_metal_m3_ops_opt_for_test(-1);
        }

        // Activate Apple10 topo (no-op on real Apple10; enables full SIMT guard & live parity on Apple9 M4).
        md::MetalHwTopo a10_topo{};
        a10_topo.is_apple10 = true;
        a10_topo.gpu_gen = 17;
        a10_topo.gpu_cores = 40;
        a10_topo.host_ram_bytes = uint64_t(64) << 30;
        if (!is_a10) md::set_hw_topo_override_for_test(&a10_topo);

        // Toggle rollback checks
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(0);
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "solo_cow=0 disables");
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "solo_cow=0 returns false");

        p::metal_qsa_a10_cow_set_override(0);
        p::metal_qsa_a10_solo_cow_set_override(1);
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "cow=0 disables solo_cow");
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "cow=0 blocks solo_cow_try");

        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);
        expect(!p::metal_qsa_a10_solo_cow_enabled(), "fast=0 disables solo_cow");

        // 2. Guard rejection tests with all toggles ON
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);
        expect(p::metal_qsa_a10_solo_cow_enabled(), "all 3 toggles ON enables solo_cow");

        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, /*ring=*/64, s),
               "guard: ring > 0 returns false");
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, /*ring=*/-1, s),
               "guard: ring < 0 returns false");
        {
            p::Kvq8 bad_k = dsfx.kq8();
            bad_k.rs = size_t(n_kv) * 256ULL + 64ULL;
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), bad_k, dsfx.vq8(), &pfx,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "guard: non-contiguous kq8.rs returns false");
        }
        {
            p::Kvq8 bad_v = dsfx.vq8();
            bad_v.rs = size_t(n_kv) * 256ULL + 64ULL;
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), dsfx.kq8(), bad_v, &pfx,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "guard: non-contiguous vq8.rs returns false");
        }
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, /*rows=*/17, scale, 0, s),
               "guard: rows > 16 returns false");
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, /*rows=*/0, scale, 0, s),
               "guard: rows == 0 returns false");
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, /*dim=*/128, n_head, n_kv, 4, scale, 0, s),
               "guard: dim != 256 returns false");
        {
            p::QsaKv2Seg pfx0 = pfx;
            pfx0.pfx_len = 0;
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx0,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "guard: pfx_len == 0 returns false");
            pfx0.pfx_len = -8;
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx0,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "guard: pfx_len < 0 returns false");
        }
        expect(!p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), nullptr,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "guard: null pfx returns false");
        {
            p::QsaKv2Seg bad_pfx = pfx;
            bad_pfx.k.codes = nullptr;
            expect(!p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &bad_pfx,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "guard: null pfx.k.codes returns false");
        }
        // kq8.rs == 0 (default contiguous) must succeed
        {
            p::Kvq8 k0 = dsfx.kq8();
            p::Kvq8 v0 = dsfx.vq8();
            k0.rs = 0;
            v0.rs = 0;
            expect(p::q4_qsa_a10_attend_solo_cow_try(
                       d_q.as<float>(), k0, v0, &pfx,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
                   "kq8.rs == 0 default contiguous must succeed");
            ck(g::stream_synchronize(s));
        }

        if (!is_a10) md::set_hw_topo_override_for_test(nullptr);
    }

    // 3. Numerical parity across rows = 1, 4, 6, 8, 16 via BOTH public hooks
    //    (q4_qsa_attend and q4_qsa_attend_gated_try with out==nullptr & out!=nullptr) vs reference (SOLO_COW=0) & CPU.
    md::MetalHwTopo a10_topo{};
    a10_topo.is_apple10 = true;
    a10_topo.gpu_gen = 17;
    a10_topo.gpu_cores = 40;
    a10_topo.host_ram_bytes = uint64_t(64) << 30;

    const int row_cases[] = {1, 4, 6, 8, 16};
    const int cnt_pat[8] = {259, 0, 13, 515, 7, 1024, 65, 3};
    p::set_qsa_merge_gate_q8_for_test(1);

    for (int rows : row_cases) {
        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(size_t(rows), 0);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        std::vector<float> ref_cpu(size_t(rows) * size_t(d_inner), 0.0f);
        std::uniform_int_distribution<int> id_dist(0, pfx_cells + sfx_cells - 1);

        for (int r = 0; r < rows; ++r) {
            const int cnt = (rows == 1) ? 317 : cnt_pat[r % 8];
            h_cnt[size_t(r)] = cnt;
            int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
            for (int j = 0; j < cnt; ++j) {
                row_ids[j] = id_dist(rng);
            }
            if (cnt >= 6) {
                row_ids[0] = 0;
                row_ids[1] = pfx_cells - 1;
                row_ids[2] = pfx_cells;
                row_ids[3] = pfx_cells + 1;
                row_ids[4] = pfx_cells / 2;
                row_ids[cnt - 1] = pfx_cells;
            } else if (cnt >= 3) {
                row_ids[0] = pfx_cells - 1;
                row_ids[1] = pfx_cells;
                row_ids[2] = pfx_cells + 11;
            }
            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_cells,
                                             row_ids, cnt, n_head, n_kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
        }
        const std::vector<float> ref_gated = apply_gate_ref(ref_cpu, h_qg, rows, n_head);

        const size_t out_n = size_t(rows) * size_t(d_inner);
        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out_ref(out_n * sizeof(float));
        Buffer d_out_got(out_n * sizeof(float));
        Buffer d_q8_ref(q8_b);
        Buffer d_q8_got(q8_b);

        // Reference runs on real host hardware with SOLO_COW=0
        if (!is_a10) md::set_hw_topo_override_for_test(nullptr);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(0);
        p::metal_qsa_a10_fexp_set_override(0);
        p::metal_qsa_a10_merge_v2_set_override(0);
        p::metal_qsa_seqs_split_boost_set_override(0);

        ck(g::memset_device(d_out_ref.ptr, 0xFF, out_n * sizeof(float)));
        p::q4_qsa_attend(d_q.as<float>(), nullptr, nullptr, dsfx.kq8(), dsfx.vq8(),
                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_out_ref.as<float>(), d_part.as<float>(), part_floats,
                         kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
        ck(g::memset_device(d_q8_ref.ptr, 0xFF, q8_b));
        const bool ref_g_ok = p::q4_qsa_attend_gated_try(
            d_q.as<float>(), nullptr, nullptr, dsfx.kq8(), dsfx.vq8(),
            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, d_qg.as<float>(), d_q8_ref.ptr, d_part.as<float>(), part_floats,
            kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
        expect(ref_g_ok, "reference gated_try(SOLO_COW=0) launched");
        ck(g::stream_synchronize(s));
        const auto gpu_ref_f32 = d_out_ref.read<float>(out_n);
        const auto gpu_ref_q8 = decode_q8_1_rows(d_q8_ref.read<uint8_t>(q8_b), rows, d_inner);

        // Solo-CoW runs (mode 0: standard; mode 1: fexp + merge_v2 + boost=16)
        if (!is_a10) md::set_hw_topo_override_for_test(&a10_topo);
        for (int cfg = 0; cfg < 2; ++cfg) {
            const bool fexp = (cfg == 1);
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(1);
            p::metal_qsa_a10_solo_cow_set_override(1);
            p::metal_qsa_a10_fexp_set_override(fexp ? 1 : 0);
            p::metal_qsa_a10_merge_v2_set_override(fexp ? 1 : 0);
            p::metal_qsa_seqs_split_boost_set_override(fexp ? 16 : 0);

            auto check_solo_route = [&](uint64_t d0, size_t sb0, const char* tag) {
                const uint64_t dd = g::metal::stats().dispatches - d0;
                const size_t sb1 = md::q4_qsa_mpp_store_bytes();
                if (dd != 2ULL || sb1 != sb0) {
                    std::printf("FAIL solo_cow routing %s(R=%d,cfg=%d): dispatches=%llu (exp 2) store_delta=%zd (exp 0)\n",
                                tag, rows, cfg, (unsigned long long) dd,
                                static_cast<ptrdiff_t>(sb1) - static_cast<ptrdiff_t>(sb0));
                    ++bad;
                }
            };

            // (a) Ungated q4_qsa_attend(..., &pfx) — must route via 2-dispatch Solo CoW (not 3-dispatch union_split_mpp)
            ck(g::memset_device(d_out_got.ptr, 0xFF, out_n * sizeof(float)));
            const uint64_t d_a0 = g::metal::stats().dispatches;
            const size_t sb_a0 = md::q4_qsa_mpp_store_bytes();
            p::q4_qsa_attend(d_q.as<float>(), nullptr, nullptr, dsfx.kq8(), dsfx.vq8(),
                             d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                             d_out_got.as<float>(), d_part.as<float>(), part_floats,
                             kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));
            check_solo_route(d_a0, sb_a0, "ungated");
            auto got_f32 = d_out_got.read<float>(out_n);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "solo_cow_ungated_cpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_f32, ref_cpu, fexp ? 1.5e-3f : 3e-4f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_cow_ungated_gpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_f32, gpu_ref_f32, fexp ? 1.5e-3f : 5e-4f, lbl);

            // (b) Gated q4_qsa_attend_gated_try(..., out == nullptr, &pfx)
            ck(g::memset_device(d_q8_got.ptr, 0xFF, q8_b));
            const uint64_t d_b0 = g::metal::stats().dispatches;
            const size_t sb_b0 = md::q4_qsa_mpp_store_bytes();
            const bool g1 = p::q4_qsa_attend_gated_try(
                d_q.as<float>(), nullptr, nullptr, dsfx.kq8(), dsfx.vq8(),
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, d_qg.as<float>(), d_q8_got.ptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            expect(g1, "solo_cow gated_try(out==nullptr) launched");
            ck(g::stream_synchronize(s));
            check_solo_route(d_b0, sb_b0, "gated_q8only");
            auto got_q8_a = decode_q8_1_rows(d_q8_got.read<uint8_t>(q8_b), rows, d_inner);
            std::snprintf(lbl, sizeof lbl, "solo_cow_gated_q8only_cpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_q8_a, ref_gated, 2.5e-2f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_cow_gated_q8only_gpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_q8_a, gpu_ref_q8, 2.5e-2f, lbl);

            // (c) Gated q4_qsa_attend_gated_try(..., out != nullptr, &pfx) — writes BOTH out_f32 and q8_out
            ck(g::memset_device(d_out_got.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_q8_got.ptr, 0xFF, q8_b));
            const uint64_t d_c0 = g::metal::stats().dispatches;
            const size_t sb_c0 = md::q4_qsa_mpp_store_bytes();
            const bool g2 = p::q4_qsa_attend_gated_try(
                d_q.as<float>(), nullptr, nullptr, dsfx.kq8(), dsfx.vq8(),
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_out_got.as<float>(), d_qg.as<float>(), d_q8_got.ptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            expect(g2, "solo_cow gated_try(out!=nullptr) launched");
            ck(g::stream_synchronize(s));
            check_solo_route(d_c0, sb_c0, "gated_both");
            auto got_f32_b = d_out_got.read<float>(out_n);
            auto got_q8_b = decode_q8_1_rows(d_q8_got.read<uint8_t>(q8_b), rows, d_inner);
            std::snprintf(lbl, sizeof lbl, "solo_cow_gated_both_f32_cpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_f32_b, ref_cpu, fexp ? 1.5e-3f : 3e-4f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_cow_gated_both_q8_cpu(R=%d,cfg=%d)", rows, cfg);
            bad += check_rel(got_q8_b, ref_gated, 2.5e-2f, lbl);

            // (d) For rows == 1 (where legacy split also uses 2 dispatches), confirm direct solo_cow_try returns true + 2 dispatches.
            if (rows == 1) {
                ck(g::memset_device(d_out_got.ptr, 0xFF, out_n * sizeof(float)));
                const uint64_t d_r1 = g::metal::stats().dispatches;
                const size_t sb_r1 = md::q4_qsa_mpp_store_bytes();
                const bool direct_ok = p::q4_qsa_a10_attend_solo_cow_try(
                    d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_got.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s);
                expect(direct_ok, "solo_cow direct try(R=1) returned true");
                ck(g::stream_synchronize(s));
                check_solo_route(d_r1, sb_r1, "direct_r1");
            }
        }
    }

    // 4. Negative-sentinel & all-negative row parity directly through q4_qsa_a10_attend_solo_cow_try vs CPU FP64
    {
        if (!is_a10) md::set_hw_topo_override_for_test(&a10_topo);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::metal_qsa_seqs_split_boost_set_override(16);

        constexpr int kNegRows = 4;
        std::vector<float> h_q = rand_vec(size_t(kNegRows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(kNegRows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt = {11, 8, 5, 0};
        std::vector<int32_t> h_ids(size_t(kNegRows) * size_t(sel_cap), -1);
        // row 0: mixed prefix/suffix + sentinels + 4x aligned sentinel skip
        const int32_t r0[11] = {0, pfx_cells - 1, pfx_cells, -1, -1, -1, -1, -1, pfx_cells + 3, -1, pfx_cells - 2};
        for (int j = 0; j < 11; ++j) h_ids[size_t(j)] = r0[j];
        // row 1: all negative sentinels
        for (int j = 0; j < 8; ++j) h_ids[size_t(sel_cap) + size_t(j)] = -1;
        // row 2: boundary + tail sentinel
        const int32_t r2[5] = {-1, pfx_cells - 1, pfx_cells, pfx_cells + 1, -1};
        for (int j = 0; j < 5; ++j) h_ids[2u * size_t(sel_cap) + size_t(j)] = r2[j];

        std::vector<float> ref_cpu(size_t(kNegRows) * size_t(d_inner), 0.0f);
        for (int r = 0; r < kNegRows; ++r) {
            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_cells,
                                             h_ids.data() + size_t(r) * size_t(sel_cap),
                                             h_cnt[size_t(r)], n_head, n_kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
        }
        const auto ref_gated = apply_gate_ref(ref_cpu, h_qg, kNegRows, n_head);

        const size_t out_n = size_t(kNegRows) * size_t(d_inner);
        const size_t q8_b = size_t(kNegRows) * q8_1_row_bytes(d_inner);
        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(out_n * sizeof(float));
        Buffer d_xh(out_n * sizeof(uint16_t));
        Buffer d_q8(q8_b);

        ck(g::memset_device(d_out.ptr, 0xFF, out_n * sizeof(float)));
        ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
        ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
        expect(p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   d_qg.as<float>(), d_xh.ptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, kNegRows, scale, 0, s),
               "solo_cow negative-sentinel out_xh+out_f32 launch");
        expect(p::q4_qsa_a10_attend_solo_cow_try(
                   d_q.as<float>(), dsfx.kq8(), dsfx.vq8(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, kNegRows, scale, 0, s),
               "solo_cow negative-sentinel q8_out launch");
        ck(g::stream_synchronize(s));
        auto got_f = d_out.read<float>(out_n);
        auto got_xh_u16 = d_xh.read<uint16_t>(out_n);
        std::vector<float> got_xh(out_n);
        for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
        auto got_q8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), kNegRows, d_inner);
        bad += check_rel(got_f, ref_cpu, 1.5e-3f, "solo_cow_neg_f32");
        bad += check_rel(got_xh, ref_gated, 2.5e-3f, "solo_cow_neg_xh");
        bad += check_rel(got_q8, ref_gated, 2.5e-2f, "solo_cow_neg_q8");
    }

    std::printf("qsa_a10_solo_cow_parity (R=1/4/6/8/16, ungated+gated, guards, rollback): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_qsa_a10_solo_nvfp4_cow_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL solo_nvfp4_cow: %s\n", msg);
            ++bad;
        }
    };

    struct SoloNv4Restore {
        ~SoloNv4Restore() {
            p::metal_qsa_a10_fast_set_override(-1);
            p::metal_qsa_a10_fexp_set_override(-1);
            p::metal_qsa_a10_merge_v2_set_override(-1);
            p::metal_qsa_a10_cow_set_override(-1);
            p::metal_qsa_a10_solo_cow_set_override(-1);
            p::metal_qsa_a10_nvfp4_seqs_set_override(-1);
            p::metal_qsa_a9_cow_fast_set_override(-1);
            p::set_qsa_merge_gate_q8_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } restore;

    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 1024;
    const int pfx_cells = 256;
    const int sfx_cells = 512;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    HostKvPool hpfx = make_nvfp4_pool(pfx_cells, n_kv, rng, 0.9f);
    HostKvPool hsfx = make_nvfp4_pool(sfx_cells, n_kv, rng, 0.45f);
    Buffer d_k_pfx(hpfx.k_nvfp4.size());
    d_k_pfx.put(hpfx.k_nvfp4.data(), hpfx.k_nvfp4.size());
    Buffer d_v_pfx(hpfx.v_nvfp4.size());
    d_v_pfx.put(hpfx.v_nvfp4.data(), hpfx.v_nvfp4.size());
    Buffer d_k_sfx(hsfx.k_nvfp4.size());
    d_k_sfx.put(hsfx.k_nvfp4.data(), hsfx.k_nvfp4.size());
    Buffer d_v_sfx(hsfx.v_nvfp4.size());
    d_v_sfx.put(hsfx.v_nvfp4.data(), hsfx.v_nvfp4.size());

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = d_k_pfx.as<uint8_t>();
    pfx.v_nvfp4 = d_v_pfx.as<uint8_t>();
    pfx.pfx_len = pfx_cells;

    // 1. Toggle rollback & guard checks (activate synthetic Apple10 topo when running on Apple9).
    {
        md::MetalHwTopo a10_topo{};
        a10_topo.is_apple10 = true;
        a10_topo.gpu_gen = 17;
        a10_topo.gpu_cores = 64;
        a10_topo.host_ram_bytes = uint64_t(128) << 30;
        if (!is_a10) md::set_hw_topo_override_for_test(&a10_topo);

        std::vector<float> h_q = rand_vec(size_t(4) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_ids(size_t(4) * size_t(sel_cap), 0);
        std::vector<int32_t> h_cnt = {16, 16, 16, 16};
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(4) * size_t(d_inner) * sizeof(float));

        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(0);
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "STRATA_METAL_QSA_A10_SOLO_COW=0 must return false");

        p::metal_qsa_a10_solo_cow_set_override(1);
        p::metal_qsa_a10_nvfp4_seqs_set_override(0);
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "nvfp4_seqs=0 must return false");

        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_cow_set_override(0);
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "cow=0 must return false");

        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_fast_set_override(0);
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "fast=0 must return false");

        // All 4 toggles ON: check parameter/alignment guards.
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_solo_cow_set_override(1);

        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, /*ring=*/64, s),
               "guard: ring!=0 must return false");
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, /*rows=*/17, scale, 0, s),
               "guard: rows>16 must return false");
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), nullptr, &pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "guard: mismatched k/v nullness must return false");
        p::QsaKv2Seg mis_pfx = pfx;
        mis_pfx.k_nvfp4 = d_k_pfx.as<uint8_t>() + 2;
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &mis_pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "guard: misaligned pfx->k_nvfp4 must return false");
        p::QsaKv2Seg zero_pfx = pfx;
        zero_pfx.pfx_len = 0;
        expect(!p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                   d_q.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &zero_pfx,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_out.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 4, scale, 0, s),
               "guard: pfx_len==0 must return false");

        // 2. Live parity across rows in {1, 4, 8, 12, 16} for direct try (f32, xh, q8, null-suffix)
        //    AND through public q4_qsa_attend_nvfp4 / q4_qsa_attend_nvfp4_gated_try with a9_cow_fast=0.
        p::metal_qsa_a9_cow_fast_set_override(0);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::set_qsa_merge_gate_q8_for_test(1);

        const int row_cases[] = {1, 4, 8, 12, 16};
        for (int rows : row_cases) {
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 67);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
            std::vector<int32_t> h_ids_pfx(size_t(rows) * size_t(sel_cap), -1);
            std::uniform_int_distribution<int> id_dist(0, pfx_cells + sfx_cells - 1);
            std::uniform_int_distribution<int> pfx_dist(0, pfx_cells - 1);
            std::vector<float> ref_f32(out_n, 0.0f);
            std::vector<float> ref_pfx(out_n, 0.0f);

            for (int r = 0; r < rows; ++r) {
                if (rows >= 8 && r == rows - 1) h_cnt[r] = 0;
                int32_t* row_p = h_ids.data() + size_t(r) * size_t(sel_cap);
                int32_t* pfx_p = h_ids_pfx.data() + size_t(r) * size_t(sel_cap);
                for (int j = 0; j < h_cnt[r]; ++j) {
                    row_p[j] = (j % 13 == 5) ? -1 : id_dist(rng);
                    pfx_p[j] = (j % 13 == 5) ? -1 : pfx_dist(rng);
                }
                if (h_cnt[r] >= 6) {
                    row_p[0] = 0;
                    row_p[1] = pfx_cells - 1;
                    row_p[2] = pfx_cells;
                    row_p[3] = pfx_cells + 1;
                    row_p[4] = pfx_cells + sfx_cells - 1;
                    pfx_p[0] = 0;
                    pfx_p[1] = pfx_cells - 1;
                }
                auto rm = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                 &hpfx, hsfx, pfx_cells, row_p, h_cnt[r],
                                                 n_head, n_kv, scale);
                std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), rm.data(), size_t(d_inner) * sizeof(float));
                auto rp = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                 &hpfx, hsfx, pfx_cells, pfx_p, h_cnt[r],
                                                 n_head, n_kv, scale);
                std::memcpy(ref_pfx.data() + size_t(r) * size_t(d_inner), rp.data(), size_t(d_inner) * sizeof(float));
            }
            const std::vector<float> ref_g = apply_gate_ref(ref_f32, h_qg, rows, n_head);

            Buffer dq(h_q), dqg(h_qg);
            Buffer dids(h_ids.size() * sizeof(int32_t));
            dids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer dids_pfx(h_ids_pfx.size() * sizeof(int32_t));
            dids_pfx.put(h_ids_pfx.data(), h_ids_pfx.size() * sizeof(int32_t));
            Buffer dcnt(h_cnt.size() * sizeof(int32_t));
            dcnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer dout_f32(out_n * sizeof(float));
            Buffer dout_xh(out_n * sizeof(uint16_t));
            Buffer dout_q8(q8_b);
            Buffer dout_pub(out_n * sizeof(float));
            Buffer dq8_pub(q8_b);

            ck(g::memset_device(dout_f32.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(dout_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(dout_q8.ptr, 0xFF, q8_b));
            ck(g::memset_device(dout_pub.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(dq8_pub.ptr, 0xFF, q8_b));

            expect(p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                       dq.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                       dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       nullptr, nullptr, dout_f32.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s),
                   "solo_nvfp4_cow_try f32 must launch");
            expect(p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                       dq.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                       dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       dqg.as<float>(), dout_xh.ptr, nullptr, nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s),
                   "solo_nvfp4_cow_try xh must launch");
            expect(p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                       dq.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(), &pfx,
                       dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       dqg.as<float>(), nullptr, nullptr, dout_q8.ptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s),
                   "solo_nvfp4_cow_try q8 must launch");
            p::q4_qsa_attend_nvfp4(dq.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                                   dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                   dout_pub.as<float>(), d_part.as<float>(), part_floats,
                                   kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            expect(p::q4_qsa_attend_nvfp4_gated_try(
                       dq.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                       dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       nullptr, dqg.as<float>(), dq8_pub.ptr, d_part.as<float>(), part_floats,
                       kDim, n_head, n_kv, rows, scale, 0, s, &pfx),
                   "q4_qsa_attend_nvfp4_gated_try must route to solo_nvfp4_cow");
            ck(g::stream_synchronize(s));

            char lbl[128];
            auto got_f32 = dout_f32.read<float>(out_n);
            auto got_pub = dout_pub.read<float>(out_n);
            auto got_xh_u16 = dout_xh.read<uint16_t>(out_n);
            std::vector<float> got_xh(out_n);
            for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
            auto got_q8 = decode_q8_1_rows(dout_q8.read<uint8_t>(q8_b), rows, d_inner);
            auto got_q8_pub = decode_q8_1_rows(dq8_pub.read<uint8_t>(q8_b), rows, d_inner);

            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_f32(M=%d)", rows);
            bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_pub_f32(M=%d)", rows);
            bad += check_rel(got_pub, ref_f32, 3e-4f, lbl);
            expect(std::memcmp(got_f32.data(), got_pub.data(), out_n * sizeof(float)) == 0,
                   "q4_qsa_attend_nvfp4 must match solo_nvfp4_cow_try bit-exact");
            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_xh(M=%d)", rows);
            bad += check_rel(got_xh, ref_g, 3e-3f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_q8(M=%d)", rows);
            bad += check_rel(got_q8, ref_g, 2.5e-2f, lbl);
            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_pub_q8(M=%d)", rows);
            bad += check_rel(got_q8_pub, ref_g, 2.5e-2f, lbl);

            // Prefix-only with null suffix pools
            ck(g::memset_device(dout_f32.ptr, 0xFF, out_n * sizeof(float)));
            expect(p::q4_qsa_a10_attend_solo_nvfp4_cow_try(
                       dq.as<float>(), nullptr, nullptr, &pfx,
                       dids_pfx.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       nullptr, nullptr, dout_f32.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s),
                   "solo_nvfp4_cow_try null-suffix pfx-only must launch");
            ck(g::stream_synchronize(s));
            std::snprintf(lbl, sizeof lbl, "solo_nvfp4_cow_pfx_only(M=%d)", rows);
            bad += check_rel(dout_f32.read<float>(out_n), ref_pfx, 3e-4f, lbl);
        }
    }

    std::printf("qsa_a10_solo_nvfp4_cow_parity (M=1/4/8/12/16, toggle/guard checks, f32/xh/q8/null-sfx): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

struct DevNvfp4KvPool {
    Buffer k_buf;
    Buffer v_buf;
    explicit DevNvfp4KvPool(const HostKvPool& h)
        : k_buf(std::max<size_t>(64, h.k_nvfp4.size())),
          v_buf(std::max<size_t>(64, h.v_nvfp4.size())) {
        k_buf.put(h.k_nvfp4.data(), h.k_nvfp4.size());
        v_buf.put(h.v_nvfp4.data(), h.v_nvfp4.size());
    }
};

struct ErrStats {
    float max_abs = 0.0f;
    float rel = 0.0f;
    int nonfin = 0;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st{};
    if (got.size() != ref.size()) {
        st.nonfin = -1;
        st.max_abs = std::numeric_limits<float>::infinity();
        return st;
    }
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++st.nonfin;
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    st.rel = st.max_abs / (1e-5f + max_ref);
    return st;
}

int test_nvfp4_mpp_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL nvfp4_mpp_parity: %s\n", msg);
            ++bad;
        }
    };

    // Policy check: STRATA_METAL_QSA_A10_NVFP4_MPP matches tier default, rolls back on autotune=0,
    // and fails closed with 0 B alloc on non-Apple10.
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
    if (!std::getenv("STRATA_METAL_QSA_A10_NVFP4_MPP")) {
        const bool expect_on = is_a10 && md::mm_backend() == md::MmBackend::Metal4Mpp &&
                               g::metal::optimize() && md::metal_tier_defaults_now().qsa_a10_nvfp4_mpp;
        expect(p::metal_qsa_a10_nvfp4_mpp_enabled() == expect_on,
               "STRATA_METAL_QSA_A10_NVFP4_MPP default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_qsa_a10_nvfp4_mpp_enabled(),
               "STRATA_METAL_QSA_A10_NVFP4_MPP autotune=0 must roll back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }
    if (!is_a10) {
        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        expect(!p::metal_qsa_a10_nvfp4_mpp_enabled(), "non-Apple10: NVFP4 MPP must stay OFF even with override=1");
        expect(!md::qsa_a10_nvfp4_mpp_qdev_ready(), "non-Apple10: qdev MPP must not compile");
        md::QsaA10SeqsDevDesc dummy_desc{};
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   nullptr, &dummy_desc, 1, false, nullptr, 16, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                   kDim, 16, 2, 1.0f / std::sqrt(float(kDim)), s),
               "non-Apple10: host try must fail closed");
        const size_t before_w = g::metal::current_allocated_bytes();
        p::q4_qsa_a10_nvfp4_mpp_warm_stream(s, 32, 2, 64);
        expect(g::metal::current_allocated_bytes() == before_w, "non-Apple10: warm_stream must allocate 0 B");
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        std::printf("nvfp4_mpp_parity (non-Apple10 fail-closed 0 B): %s\n", bad ? "FAIL" : "OK");
        return bad;
    }

    const bool mpp_qdev_ok = md::qsa_a10_nvfp4_mpp_qdev_ready();
    expect(mpp_qdev_ok, "Apple10: production qdev KQT<=2 MPP library must compile");
    p::metal_qsa_a10_nvfp4_mpp_set_override(0);
    expect(!p::metal_qsa_a10_nvfp4_mpp_enabled(), "NVFP4 MPP override=0 must be OFF");
    p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int pfx_cells = 1536;
    const int sfx_cells = 1024;
    const int sel_cap = 2048;

    // 2 prefix pools + 4 suffix pools (shared across rows up to R=256)
    std::vector<HostKvPool> hpfx, hsfx;
    std::vector<std::unique_ptr<DevNvfp4KvPool>> dpfx, dsfx;
    for (int i = 0; i < 2; ++i) {
        hpfx.push_back(make_nvfp4_pool(pfx_cells, n_kv, rng, 0.9f - 0.15f * float(i)));
        dpfx.push_back(std::make_unique<DevNvfp4KvPool>(hpfx.back()));
    }
    for (int i = 0; i < 4; ++i) {
        hsfx.push_back(make_nvfp4_pool(sfx_cells, n_kv, rng, 0.5f + 0.1f * float(i)));
        dsfx.push_back(std::make_unique<DevNvfp4KvPool>(hsfx.back()));
    }

    const size_t part_floats = size_t(256) * size_t(n_head) * 16u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));
    const size_t qh_bytes = md::qsa_a10_nvfp4_mpp_qh_bytes(256, n_kv);
    Buffer d_qh(qh_bytes);

    auto build_groups = [](const std::vector<md::QsaA10SeqsDevDesc>& hd) {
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
            g.pfx_k_data = d0.pfx_k_data;
            g.pfx_v_data = d0.pfx_v_data;
            g.pfx_len = d0.pfx_len;
            g.row0 = r;
            g.qt = qt;
            gs.push_back(g);
            r += qt;
        }
        return gs;
    };

    struct Cand {
        const char* name;
        int splits;
    };
    const Cand cands[] = {
        {"nvfp4_mpp_qdev_s2", 2},
        {"nvfp4_mpp_qdev_s8", 8},
    };

    float global_worst_abs = 0.0f;
    float global_worst_outlier_abs = 0.0f;
    const int row_cases[] = {1, 8, 32, 64, 192, 256};
    const int cnt_matrix[] = {0, 1, 7, 16, 33, 256, 2048};

    // 1. Matrix across rows in {1, 8, 32, 64, 192, 256}, sel_count in {0, 1, 7, 16, 33, 256, 2048}, cow in {0, 1}
    for (int cow = 0; cow <= 1; ++cow) {
        for (int rows : row_cases) {
            std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            std::vector<const void*> kv_refs;
            std::vector<int> row_sidx(static_cast<size_t>(rows)), row_pidx(static_cast<size_t>(rows));

            for (int r = 0; r < rows; ++r) {
                const int sidx = r % 4;
                const int pidx = (r / 4) % 2;
                row_sidx[size_t(r)] = sidx;
                row_pidx[size_t(r)] = pidx;
                const int pl = (cow == 0) ? 0 : ((r % 5 == 0) ? 0 : ((r % 3 == 0) ? 512 : pfx_cells));
                h_descs[size_t(r)].k_data = dsfx[size_t(sidx)]->k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx[size_t(sidx)]->v_buf.ptr;
                h_descs[size_t(r)].pfx_len = pl;
                kv_refs.push_back(dsfx[size_t(sidx)]->k_buf.ptr);
                kv_refs.push_back(dsfx[size_t(sidx)]->v_buf.ptr);
                if (pl > 0) {
                    h_descs[size_t(r)].pfx_k_data = dpfx[size_t(pidx)]->k_buf.ptr;
                    h_descs[size_t(r)].pfx_v_data = dpfx[size_t(pidx)]->v_buf.ptr;
                    kv_refs.push_back(dpfx[size_t(pidx)]->k_buf.ptr);
                    kv_refs.push_back(dpfx[size_t(pidx)]->v_buf.ptr);
                }

                const int cnt = (rows == 1) ? 33 : cnt_matrix[r % 7];
                h_cnt[size_t(r)] = cnt;
                int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                const int max_cell = pl + sfx_cells - 1;
                std::uniform_int_distribution<int> id_dist(0, max_cell);
                for (int j = 0; j < cnt; ++j) {
                    rids[j] = (j % 29 == 13) ? -1 : id_dist(rng);
                }
                if (pl > 0 && cnt >= 7) {
                    rids[0] = 0;
                    rids[1] = pl - 1;
                    rids[2] = pl;
                    rids[3] = pl + 1;
                    rids[4] = -1;
                    rids[cnt - 1] = pl;
                }
                // Exercise prefix-only row with nullptr suffix on r == 7 when cow == 1 and rows >= 8
                if (cow == 1 && rows >= 8 && r == 7 && pl > 0) {
                    h_descs[size_t(r)].k_data = nullptr;
                    h_descs[size_t(r)].v_data = nullptr;
                    std::uniform_int_distribution<int> pdist(0, pl - 1);
                    for (int j = 0; j < cnt; ++j) rids[j] = pdist(rng);
                }
                // Exercise all-negative sentinels on r == 6 when rows >= 8
                if (rows >= 8 && r == 6) {
                    h_cnt[size_t(r)] = 16;
                    for (int j = 0; j < 16; ++j) rids[j] = -1;
                }
            }

            Buffer d_q(h_q), d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_descs(h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
            d_descs.put(h_descs.data(), h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
            const auto h_groups = build_groups(h_descs);
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

            const size_t out_n = size_t(rows) * size_t(d_inner);
            Buffer d_ref(out_n * sizeof(float));
            Buffer d_got(out_n * sizeof(float));
            ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));

            // Baseline GPU reference (chunked kMax=32 via existing qsa_a10_attend_seqs_nvfp4_raw)
            for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
                const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
                p::Q4MetalKvSeqs sq{};
                sq.n_rows = m;
                sq.is_nvfp4 = 1;
                for (int r = 0; r < m; ++r) {
                    const auto& dd = h_descs[size_t(off + r)];
                    sq.k_data[r] = const_cast<void*>(dd.k_data);
                    sq.v_data[r] = const_cast<void*>(dd.v_data);
                    sq.pfx_k_data[r] = dd.pfx_k_data;
                    sq.pfx_v_data[r] = dd.pfx_v_data;
                    sq.pfx_len[r] = dd.pfx_len;
                }
                const bool ok_ref = md::qsa_a10_attend_seqs_nvfp4_raw(
                    d_q.as<float>() + size_t(off) * size_t(d_inner), sq,
                    d_ids.as<int32_t>() + size_t(off) * size_t(sel_cap), sel_cap,
                    d_cnt.as<int32_t>() + off,
                    nullptr, nullptr, d_ref.as<float>() + size_t(off) * size_t(d_inner), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                    /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/16);
                expect(ok_ref, "baseline chunked nvfp4 ref launch");
            }
            ck(g::stream_synchronize(s));
            const auto gpu_ref = d_ref.read<float>(out_n);

            // Spot-check CPU FP64 reference on key rows (all rows if rows <= 8, else 8 representative rows)
            std::vector<int> cpu_rows;
            if (rows <= 8) {
                for (int r = 0; r < rows; ++r) cpu_rows.push_back(r);
            } else {
                const int cand_r[] = {0, 1, 2, 3, 6, 7, 31, 32, rows / 2, rows - 1};
                for (int r : cand_r) {
                    if (r >= 0 && r < rows && std::find(cpu_rows.begin(), cpu_rows.end(), r) == cpu_rows.end()) {
                        cpu_rows.push_back(r);
                    }
                }
            }
            std::vector<std::vector<float>> cpu_ref_rows;
            cpu_ref_rows.reserve(cpu_rows.size());
            for (int r : cpu_rows) {
                const auto& dd = h_descs[size_t(r)];
                const HostKvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(row_pidx[size_t(r)])] : nullptr;
                cpu_ref_rows.push_back(cpu_ref_attend_cow_row(
                    h_q.data() + size_t(r) * size_t(d_inner),
                    pfx_p, hsfx[size_t(row_sidx[size_t(r)])], dd.pfx_len,
                    h_ids.data() + size_t(r) * size_t(sel_cap), h_cnt[size_t(r)],
                    n_head, n_kv, scale));
            }

            for (const auto& c : cands) {
                ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                const bool ok = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                    d_q.as<float>(), d_qh.ptr, qh_bytes,
                    d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                    kv_refs.data(), kv_refs.size(), rows, cow != 0,
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_got.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                    c.splits, /*merge_v2=*/true);
                if (!ok) {
                    std::printf("FAIL launch %s (R=%d, cow=%d)\n", c.name, rows, cow);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                const auto got = d_got.read<float>(out_n);
                const ErrStats es_gpu = compute_err(got, gpu_ref);
                global_worst_abs = std::max(global_worst_abs, es_gpu.max_abs);
                if (es_gpu.nonfin > 0 || es_gpu.max_abs > 2e-3f) {
                    std::printf("FAIL %s vs gpu_ref (R=%d,cow=%d): nonfin=%d max_abs=%g rel=%g\n",
                                c.name, rows, cow, es_gpu.nonfin, es_gpu.max_abs, es_gpu.rel);
                    ++bad;
                }
                for (size_t ci = 0; ci < cpu_rows.size(); ++ci) {
                    const int r = cpu_rows[ci];
                    std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                             got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                    const ErrStats es_cpu = compute_err(got_r, cpu_ref_rows[ci]);
                    global_worst_abs = std::max(global_worst_abs, es_cpu.max_abs);
                    if (es_cpu.nonfin > 0 || es_cpu.max_abs > 2e-3f) {
                        std::printf("FAIL %s vs cpu_ref (R=%d,cow=%d,r=%d,cnt=%d): nonfin=%d max_abs=%g rel=%g\n",
                                    c.name, rows, cow, r, h_cnt[size_t(r)], es_cpu.nonfin, es_cpu.max_abs, es_cpu.rel);
                        ++bad;
                    }
                }
            }

            // Also test gated out_xh + q8_out on R=32 cow=1
            if (rows == 32 && cow == 1) {
                const auto ref_gated = apply_gate_ref(gpu_ref, h_qg, rows, n_head);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                Buffer d_xh(out_n * sizeof(uint16_t));
                Buffer d_q8(q8_b);
                for (const auto& c : cands) {
                    ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                    ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
                    const bool ok1 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                        d_q.as<float>(), d_qh.ptr, qh_bytes,
                        d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                        kv_refs.data(), kv_refs.size(), rows, true,
                        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                        d_qg.as<float>(), d_xh.ptr, nullptr, nullptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                        c.splits, true);
                    const bool ok2 = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                        d_q.as<float>(), d_qh.ptr, qh_bytes,
                        d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                        kv_refs.data(), kv_refs.size(), rows, true,
                        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                        d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                        c.splits, true);
                    expect(ok1 && ok2, "gated out_xh / q8_out launch");
                    ck(g::stream_synchronize(s));
                    auto gxh_u16 = d_xh.read<uint16_t>(out_n);
                    std::vector<float> gxh(out_n);
                    for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                    auto gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "%s_xh(R=32,cow=1)", c.name);
                    bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
                    std::snprintf(lbl, sizeof lbl, "%s_q8(R=32,cow=1)", c.name);
                    bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
                }
            }
        }
    }

    // 2. Dedicated single-count sweep sel_count in {0, 1, 7, 16, 33, 256, 2048} + Outlier +/-64 Q/K test!
    {
        constexpr int kOutRows = 8;
        // Realistic Q/K outlier pool: normal [-0.7, 0.7] K/V with +/-64 outliers injected into K dims
        HostKvPool h_qko = make_nvfp4_pool(256, n_kv, rng, 0.7f);
        {
            const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
            std::vector<float> tmp(kDim, 0.0f);
            std::uniform_real_distribution<float> fdist(-0.7f, 0.7f);
            for (int cell = 0; cell < 256; ++cell) {
                for (int h = 0; h < n_kv; ++h) {
                    for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = fdist(rng);
                    // Inject +/-64 K outlier on specific dimensions (same 16-elem group gets large UE4M3 scale)
                    tmp[size_t((cell * 13 + h * 7) % kDim)] = ((cell + h) & 1) ? 64.0f : -64.0f;
                    p::kv_nvfp4_quantize_head_host(
                        tmp.data(), kDim, h_qko.k_nvfp4.data() + size_t(cell) * h_qko.nvfp4_rb + size_t(h) * hb);
                }
            }
        }
        DevNvfp4KvPool d_qko(h_qko);

        std::vector<float> h_q = rand_vec(size_t(kOutRows) * size_t(d_inner), rng, -0.5f, 0.5f);
        for (int r = 0; r < kOutRows; ++r) {
            for (int h = 0; h < n_head; ++h) {
                float* qp = h_q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
                qp[size_t((r * 17 + h * 7) % kDim)] = ((r + h) & 1) ? 64.0f : -64.0f;
                qp[size_t((r * 31 + h * 13 + 5) % kDim)] = ((r + h) & 1) ? -64.0f : 64.0f;
            }
        }
        std::vector<int32_t> h_cnt = {0, 1, 7, 16, 33, 256, 128, 64};
        std::vector<int32_t> h_ids(size_t(kOutRows) * size_t(sel_cap), -1);
        std::vector<md::QsaA10SeqsDevDesc> h_descs(kOutRows);
        std::vector<const void*> kv_refs = {d_qko.k_buf.ptr, d_qko.v_buf.ptr, dpfx[0]->k_buf.ptr, dpfx[0]->v_buf.ptr};
        std::vector<float> ref_cpu(size_t(kOutRows) * size_t(d_inner), 0.0f);
        p::Q4MetalKvSeqs sq_out{};
        sq_out.n_rows = kOutRows;
        sq_out.is_nvfp4 = 1;
        for (int r = 0; r < kOutRows; ++r) {
            const int pl = (r & 1) ? 64 : 0;
            h_descs[size_t(r)].k_data = d_qko.k_buf.ptr;
            h_descs[size_t(r)].v_data = d_qko.v_buf.ptr;
            h_descs[size_t(r)].pfx_k_data = (pl > 0) ? dpfx[0]->k_buf.ptr : nullptr;
            h_descs[size_t(r)].pfx_v_data = (pl > 0) ? dpfx[0]->v_buf.ptr : nullptr;
            h_descs[size_t(r)].pfx_len = pl;
            sq_out.k_data[r] = d_qko.k_buf.ptr;
            sq_out.v_data[r] = d_qko.v_buf.ptr;
            sq_out.pfx_k_data[r] = (pl > 0) ? dpfx[0]->k_buf.ptr : nullptr;
            sq_out.pfx_v_data[r] = (pl > 0) ? dpfx[0]->v_buf.ptr : nullptr;
            sq_out.pfx_len[r] = pl;
            int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
            std::uniform_int_distribution<int> id_dist(0, pl + 255);
            for (int j = 0; j < h_cnt[size_t(r)]; ++j) rids[j] = id_dist(rng);
            auto rr = cpu_ref_attend_cow_row(
                h_q.data() + size_t(r) * size_t(d_inner),
                (pl > 0) ? &hpfx[0] : nullptr, h_qko, pl,
                rids, h_cnt[size_t(r)], n_head, n_kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), rr.data(), size_t(d_inner) * sizeof(float));
        }
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_descs(h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
        d_descs.put(h_descs.data(), h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
        const auto h_groups = build_groups(h_descs);
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        const size_t out_n = size_t(kOutRows) * size_t(d_inner);
        Buffer d_base(out_n * sizeof(float));
        Buffer d_got(out_n * sizeof(float));

        expect(md::qsa_a10_attend_seqs_nvfp4_raw(
                   d_q.as<float>(), sq_out, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_base.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                   /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/4),
               "outlier64 baseline launch");
        ck(g::stream_synchronize(s));
        const auto base_out = d_base.read<float>(out_n);
        const ErrStats es_base_cpu = compute_err(base_out, ref_cpu);
        std::printf("  outlier64 baseline vs cpu_ref: max_abs=%.3e rel=%.3e\n",
                    es_base_cpu.max_abs, es_base_cpu.rel);

        for (const auto& c : cands) {
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            const bool ok = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_bytes,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs.data(), kv_refs.size(), kOutRows, true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_got.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                4, true);
            expect(ok, "outlier +/-64 launch");
            ck(g::stream_synchronize(s));
            const auto got = d_got.read<float>(out_n);
            const ErrStats es_cpu = compute_err(got, ref_cpu);
            const ErrStats es_gpu = compute_err(got, base_out);
            global_worst_outlier_abs = std::max(global_worst_outlier_abs, es_cpu.max_abs);
            std::printf("  outlier64 %-20s: vs_cpu max_abs=%.3e rel=%.3e | vs_base max_abs=%.3e\n",
                        c.name, es_cpu.max_abs, es_cpu.rel, es_gpu.max_abs);
            if (es_cpu.nonfin > 0 || es_cpu.max_abs > 2e-3f) {
                std::printf("FAIL outlier64 %s: nonfin=%d max_abs=%g rel=%g (vs_base=%g)\n",
                            c.name, es_cpu.nonfin, es_cpu.max_abs, es_cpu.rel, es_gpu.max_abs);
                ++bad;
            }
        }
    }

    // 3. 3x Metal ICB Graph Capture & Mutated Replay (R=64, cow=1, paired M=3/M=4 runs)
    {
        constexpr int kIcbRows = 64;
        std::vector<md::QsaA10SeqsDevDesc> h_descs(kIcbRows);
        std::vector<const void*> kv_refs;
        for (int r = 0; r < kIcbRows; ++r) {
            // Contiguous 3-row runs (exercises both qt=2 paired groups and odd qt=1 singleton groups!)
            const int seq = r / 3;
            const int sidx = seq % 4;
            const int pidx = (seq / 4) % 2;
            h_descs[size_t(r)].k_data = dsfx[size_t(sidx)]->k_buf.ptr;
            h_descs[size_t(r)].v_data = dsfx[size_t(sidx)]->v_buf.ptr;
            h_descs[size_t(r)].pfx_k_data = dpfx[size_t(pidx)]->k_buf.ptr;
            h_descs[size_t(r)].pfx_v_data = dpfx[size_t(pidx)]->v_buf.ptr;
            h_descs[size_t(r)].pfx_len = 512;
            kv_refs.push_back(dsfx[size_t(sidx)]->k_buf.ptr);
            kv_refs.push_back(dsfx[size_t(sidx)]->v_buf.ptr);
            kv_refs.push_back(dpfx[size_t(pidx)]->k_buf.ptr);
            kv_refs.push_back(dpfx[size_t(pidx)]->v_buf.ptr);
        }
        const auto h_groups = build_groups(h_descs);
        const size_t out_n = size_t(kIcbRows) * size_t(d_inner);
        Buffer d_q(out_n * sizeof(float));
        Buffer d_ids(size_t(kIcbRows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(kIcbRows) * sizeof(int32_t));
        Buffer d_descs(h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
        d_descs.put(h_descs.data(), h_descs.size() * sizeof(md::QsaA10SeqsDevDesc));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        Buffer d_out(out_n * sizeof(float));

        for (const auto& c : cands) {
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            // Verify host-descriptor launcher fails closed inside stream_capturing (zero ring/Q_h alloc).
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), kIcbRows, true,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "host try must fail closed during stream_capturing");
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            const bool ok = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_bytes,
                d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs.data(), kv_refs.size(), kIcbRows, true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                c.splits, true);
            ck(g::end_capture(s, &graph));
            if (!ok || !graph) {
                std::printf("FAIL icb capture %s\n", c.name);
                ++bad;
                continue;
            }
            ck(g::graph_instantiate(&exec, graph));
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<int32_t> h_cnt(kIcbRows, 0);
                std::vector<int32_t> h_ids(size_t(kIcbRows) * size_t(sel_cap), -1);
                std::uniform_int_distribution<int> id_dist(0, 512 + sfx_cells - 1);
                // Mutate between strictly sorted unique IDs (rep 0, 2 -> fast merge2 path)
                // and unsorted/duplicate/negative IDs (rep 1 -> exact sequential fallback)!
                for (int r = 0; r < kIcbRows; ++r) {
                    const int cnt = 32 + ((r * 19 + rep * 37) % 256);
                    h_cnt[size_t(r)] = cnt;
                    int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    if (rep != 1) {
                        std::vector<int> vals;
                        vals.reserve(size_t(cnt));
                        for (int j = 0; j < cnt; ++j) vals.push_back(id_dist(rng));
                        std::sort(vals.begin(), vals.end());
                        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
                        h_cnt[size_t(r)] = int(vals.size());
                        for (size_t j = 0; j < vals.size(); ++j) rids[j] = vals[j];
                    } else {
                        for (int j = 0; j < cnt; ++j) rids[j] = (j % 17 == 3) ? -1 : id_dist(rng);
                    }
                }
                d_q.put(h_q.data(), out_n * sizeof(float));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                ck(g::memset_device(d_out.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                const auto got = d_out.read<float>(out_n);
                for (int check_r : {0, 1, 2, 17, 63}) {
                    const int seq = check_r / 3;
                    auto ref_r = cpu_ref_attend_cow_row(
                        h_q.data() + size_t(check_r) * size_t(d_inner),
                        &hpfx[size_t((seq / 4) % 2)], hsfx[size_t(seq % 4)], 512,
                        h_ids.data() + size_t(check_r) * size_t(sel_cap), h_cnt[size_t(check_r)],
                        n_head, n_kv, scale);
                    std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(check_r) * size_t(d_inner)),
                                             got.begin() + ptrdiff_t(size_t(check_r + 1) * size_t(d_inner)));
                    const ErrStats es = compute_err(got_r, ref_r);
                    if (es.nonfin > 0 || es.max_abs > 2e-3f) {
                        std::printf("FAIL icb replay %s (rep=%d,r=%d): nonfin=%d max_abs=%g\n",
                                    c.name, rep, check_r, es.nonfin, es.max_abs);
                        ++bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(exec));
            ck(g::graph_destroy(graph));
        }
    }

    // 4. Dedicated production host-API & paired-sorted edge cases:
    //    - M=3 (R=192=64x3 odd per-seq runs) & M=4 (R=256=64x4) with odd sel_cap=2051 (matching Qwen4!)
    //    - Asymmetric pairs: (n0=0, n1=2048), (n0=2048, n1=0), (n0=1, n1=1 @ id=0) with n_splits=4
    //    - Duplicate / negative / unsorted pair inside same batch alongside sorted pairs
    //    - Host q4_qsa_a10_attend_seqs_nvfp4_mpp_try across out_f32, out_xh, q8_out, plus Default-OFF rejection
    if (mpp_qdev_ok) {
        constexpr int kOddCap = 2051;
        const int prod_cases[] = {192, 256};
        for (int rows : prod_cases) {
            const int m_per_seq = (rows == 192) ? 3 : 4;
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(size_t(rows), 0);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(kOddCap), -1);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
            std::vector<int> row_sidx(static_cast<size_t>(rows)), row_pidx(static_cast<size_t>(rows));

            for (int r = 0; r < rows; ++r) {
                const int seq = r / m_per_seq;
                const int sidx = seq % 4;
                const int pidx = (seq / 4) % 2;
                row_sidx[size_t(r)] = sidx;
                row_pidx[size_t(r)] = pidx;
                const int pl = (seq % 5 == 0) ? 0 : 1024;
                h_descs[size_t(r)].k_data = dsfx[size_t(sidx)]->k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx[size_t(sidx)]->v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = (pl > 0) ? dpfx[size_t(pidx)]->k_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_v_data = (pl > 0) ? dpfx[size_t(pidx)]->v_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_len = pl;

                int32_t* rids = h_ids.data() + size_t(r) * size_t(kOddCap);
                const int max_cell = pl + sfx_cells - 1;
                if (r == 0) {
                    // Asymmetric pair (row0=0, row1=1000)
                    h_cnt[size_t(r)] = 0;
                } else if (r == 1) {
                    std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                    for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    perm.resize(std::min<size_t>(1000u, perm.size()));
                    std::sort(perm.begin(), perm.end());
                    h_cnt[size_t(r)] = int(perm.size());
                    for (size_t j = 0; j < perm.size(); ++j) rids[j] = perm[j];
                } else if (r == m_per_seq) {
                    // Asymmetric pair (row0=1000, row1=0)
                    std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                    for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    perm.resize(std::min<size_t>(1000u, perm.size()));
                    std::sort(perm.begin(), perm.end());
                    h_cnt[size_t(r)] = int(perm.size());
                    for (size_t j = 0; j < perm.size(); ++j) rids[j] = perm[j];
                } else if (r == m_per_seq + 1) {
                    h_cnt[size_t(r)] = 0;
                } else if (r == 2 * m_per_seq || r == 2 * m_per_seq + 1) {
                    // Minimal 1-element pair at id=0 (exercises Split-K [0,0) vs [0,INT_MAX)!)
                    h_cnt[size_t(r)] = 1;
                    rids[0] = (r == 2 * m_per_seq) ? 0 : 1;
                } else if (r == 3 * m_per_seq || r == 3 * m_per_seq + 1) {
                    // Duplicate / unsorted / negative pair (forces !sorted_ok fallback inside paired group!)
                    h_cnt[size_t(r)] = 35;
                    for (int j = 0; j < 35; ++j) rids[j] = (j == 10) ? -1 : ((j * 7) % 13);
                } else {
                    // Correlated strictly-sorted unique IDs across rows of the same sequence
                    const int target = std::min(kOddCap, std::min(max_cell + 1, 512 + ((r * 131) % 1500)));
                    std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                    for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    perm.resize(size_t(target));
                    std::sort(perm.begin(), perm.end());
                    h_cnt[size_t(r)] = target;
                    for (int j = 0; j < target; ++j) rids[j] = perm[size_t(j)];
                }
            }

            Buffer d_q(h_q), d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_ref(out_n * sizeof(float));
            Buffer d_got(out_n * sizeof(float));
            Buffer d_xh(out_n * sizeof(uint16_t));
            Buffer d_q8(q8_b);

            // Baseline reference
            for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
                const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
                p::Q4MetalKvSeqs sq{};
                sq.n_rows = m;
                sq.is_nvfp4 = 1;
                for (int r = 0; r < m; ++r) {
                    const auto& dd = h_descs[size_t(off + r)];
                    sq.k_data[r] = const_cast<void*>(dd.k_data);
                    sq.v_data[r] = const_cast<void*>(dd.v_data);
                    sq.pfx_k_data[r] = dd.pfx_k_data;
                    sq.pfx_v_data[r] = dd.pfx_v_data;
                    sq.pfx_len[r] = dd.pfx_len;
                }
                expect(md::qsa_a10_attend_seqs_nvfp4_raw(
                           d_q.as<float>() + size_t(off) * size_t(d_inner), sq,
                           d_ids.as<int32_t>() + size_t(off) * size_t(kOddCap), kOddCap,
                           d_cnt.as<int32_t>() + off,
                           nullptr, nullptr, d_ref.as<float>() + size_t(off) * size_t(d_inner), nullptr,
                           d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                           true, 1, 8),
                       "prod_cases baseline ref");
            }
            ck(g::stream_synchronize(s));
            const auto gpu_ref = d_ref.read<float>(out_n);
            const auto ref_gated = apply_gate_ref(gpu_ref, h_qg, rows, n_head);

            // Default-OFF must return false without launching
            p::metal_qsa_a10_nvfp4_mpp_set_override(0);
            expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "host try must return false when disabled");

            // Enabled: test out_f32, out_xh, and q8_out with realistic Qwen4 score_floats_ (2,179,584 floats!)
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            const size_t qwen4_score_floats = 2179584u;
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), qwen4_score_floats, kDim, n_head, n_kv, scale, s),
                   "host try f32 launch");
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                       d_qg.as<float>(), d_xh.ptr, nullptr, nullptr,
                       d_part.as<float>(), qwen4_score_floats, kDim, n_head, n_kv, scale, s),
                   "host try xh launch");
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                       d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                       d_part.as<float>(), qwen4_score_floats, kDim, n_head, n_kv, scale, s),
                   "host try q8 launch");
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            ck(g::stream_synchronize(s));

            const auto got_f32 = d_got.read<float>(out_n);
            const ErrStats es = compute_err(got_f32, gpu_ref);
            global_worst_abs = std::max(global_worst_abs, es.max_abs);
            if (es.nonfin > 0 || es.max_abs > 2e-3f) {
                std::printf("FAIL host_try f32 (R=%d,M=%d,oddCap=%d): nonfin=%d max_abs=%g rel=%g\n",
                            rows, m_per_seq, kOddCap, es.nonfin, es.max_abs, es.rel);
                ++bad;
            }
            // Spot-check CPU FP64 on all special edge-case rows (0,1, m,m+1, 2m,2m+1, 3m,3m+1, rows-1)
            const int edge_rows[] = {0, 1, 2, m_per_seq, m_per_seq + 1, 2 * m_per_seq, 2 * m_per_seq + 1,
                                     3 * m_per_seq, 3 * m_per_seq + 1, rows - 1};
            for (int r : edge_rows) {
                const auto& dd = h_descs[size_t(r)];
                const HostKvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(row_pidx[size_t(r)])] : nullptr;
                auto cpu_r = cpu_ref_attend_cow_row(
                    h_q.data() + size_t(r) * size_t(d_inner), pfx_p, hsfx[size_t(row_sidx[size_t(r)])],
                    dd.pfx_len, h_ids.data() + size_t(r) * size_t(kOddCap), h_cnt[size_t(r)],
                    n_head, n_kv, scale);
                std::vector<float> got_r(got_f32.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                         got_f32.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                    std::printf("FAIL host_try cpu_edge (R=%d,r=%d,cnt=%d): nonfin=%d max_abs=%g\n",
                                rows, r, h_cnt[size_t(r)], ec.nonfin, ec.max_abs);
                    ++bad;
                }
            }
            auto gxh_u16 = d_xh.read<uint16_t>(out_n);
            std::vector<float> gxh(out_n);
            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
            auto gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "host_try_xh(R=%d,M=%d)", rows, m_per_seq);
            bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
            std::snprintf(lbl, sizeof lbl, "host_try_q8(R=%d,M=%d)", rows, m_per_seq);
            bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
        }
        // Exercise per-stream resource teardown.
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
    }

    // 5. Apple10 0-byte guard failures + kv_refs non-truncation / overflow fail-closed
    if (mpp_qdev_ok) {
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
        g::Stream s_guard = nullptr;
        ck(g::stream_create(&s_guard));

        constexpr int kGRows = 4;
        constexpr int kGSelCap = 64;
        const size_t g_out_n = size_t(kGRows) * size_t(d_inner);
        const size_t g_q8_b = size_t(kGRows) * q8_1_row_bytes(d_inner);
        std::vector<float> g_q = rand_vec(g_out_n, rng, -0.5f, 0.5f);
        std::vector<int32_t> g_cnt(kGRows, 16);
        std::vector<int32_t> g_ids(size_t(kGRows) * size_t(kGSelCap), -1);
        for (int r = 0; r < kGRows; ++r) {
            for (int j = 0; j < 16; ++j) g_ids[size_t(r) * size_t(kGSelCap) + size_t(j)] = j * 3;
        }
        Buffer d_gq(g_q);
        Buffer d_gids(g_ids.size() * sizeof(int32_t));
        d_gids.put(g_ids.data(), g_ids.size() * sizeof(int32_t));
        Buffer d_gcnt(g_cnt.size() * sizeof(int32_t));
        d_gcnt.put(g_cnt.data(), g_cnt.size() * sizeof(int32_t));
        Buffer d_gout(g_out_n * sizeof(float));
        Buffer d_gxh(g_out_n * sizeof(uint16_t));
        Buffer d_gq8(g_q8_b);

        std::vector<md::QsaA10SeqsDevDesc> good_descs(kGRows);
        for (int r = 0; r < kGRows; ++r) {
            good_descs[size_t(r)].k_data = dsfx[0]->k_buf.ptr;
            good_descs[size_t(r)].v_data = dsfx[0]->v_buf.ptr;
            good_descs[size_t(r)].pfx_k_data = dpfx[0]->k_buf.ptr;
            good_descs[size_t(r)].pfx_v_data = dpfx[0]->v_buf.ptr;
            good_descs[size_t(r)].pfx_len = 32;
        }
        const auto good_groups = build_groups(good_descs);
        Buffer d_ggrp(good_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
        d_ggrp.put(good_groups.data(), good_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));

        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        const size_t before_b = g::metal::current_allocated_bytes();

        // Invalid sel_cap == 0
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), 0, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: sel_cap=0 must fail closed");
        // Unaligned q (+4 B)
        const auto* unaligned_q = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_gq.ptr) + 4u);
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   unaligned_q, good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: unaligned q must fail closed");
        // Null qg with out_xh / q8_out
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, d_gxh.ptr, nullptr, nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: null qg with out_xh must fail closed");
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, nullptr, d_gq8.ptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: null qg with q8_out must fail closed");
        // All outputs null
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, nullptr, nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: all outputs null must fail closed");
        // Unaligned non-null part_buf (+4 B)
        auto* unaligned_part = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_part.ptr) + 4u);
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   unaligned_part, part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: unaligned part_buf must fail closed");
        // Invalid descriptor (pfx_len > 0 with use_cow = false, and pfx_len < 0)
        expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, false,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: pfx_len>0 with use_cow=false must fail closed");
        {
            auto bad_descs = good_descs;
            bad_descs[2].pfx_len = -1;
            expect(!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_gq.as<float>(), bad_descs.data(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: negative pfx_len must fail closed");
        }
        // Raw launcher kv_refs guard: > kMaxKvRefs unique pointers must fail closed without allocating/launching
        {
            std::vector<const void*> too_many_refs(1025u);
            for (size_t i = 0; i < too_many_refs.size(); ++i) {
                too_many_refs[i] = reinterpret_cast<const void*>(uintptr_t(0x10000u + i * 64u));
            }
            expect(!md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                       d_gq.as<float>(), d_qh.ptr, qh_bytes,
                       d_ggrp.as<md::QsaA10SeqsGroupDesc>(), int(good_groups.size()),
                       too_many_refs.data(), too_many_refs.size(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                   "guard: >kMaxKvRefs unique kv_refs must fail closed");
            expect(!md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                       d_gq.as<float>(), d_qh.ptr, qh_bytes,
                       d_ggrp.as<md::QsaA10SeqsGroupDesc>(), int(good_groups.size()),
                       nullptr, 4u, kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                   "guard: null kv_refs with n_kv_refs>0 must fail closed");
        }

        const size_t after_b = g::metal::current_allocated_bytes();
        expect(after_b == before_b, "Apple10 guard failures must allocate 0 GPU bytes");

        // >kMaxKvRefs input array with duplicates (unique suffix pointers placed past index 1024) must deduplicate
        // without pre-dedup truncation and match CPU FP64 reference.
        {
            std::vector<const void*> dup_refs(1500u);
            for (size_t i = 0; i < 1498u; ++i) {
                dup_refs[i] = (i & 1u) ? dpfx[0]->v_buf.ptr : dpfx[0]->k_buf.ptr;
            }
            dup_refs[1498u] = dsfx[0]->k_buf.ptr;
            dup_refs[1499u] = dsfx[0]->v_buf.ptr;
            ck(g::memset_device(d_gout.ptr, 0xFF, g_out_n * sizeof(float)));
            expect(md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                       d_gq.as<float>(), d_qh.ptr, qh_bytes,
                       d_ggrp.as<md::QsaA10SeqsGroupDesc>(), int(good_groups.size()),
                       dup_refs.data(), dup_refs.size(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                   "dedup: >1024 kv_refs with <=1024 unique pointers must succeed");
            ck(g::stream_synchronize(s_guard));
            const auto got = d_gout.read<float>(g_out_n);
            for (int r = 0; r < kGRows; ++r) {
                auto cpu_r = cpu_ref_attend_cow_row(
                    g_q.data() + size_t(r) * size_t(d_inner), &hpfx[0], hsfx[0], 32,
                    g_ids.data() + size_t(r) * size_t(kGSelCap), g_cnt[size_t(r)],
                    n_head, n_kv, scale);
                std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                         got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                    std::printf("FAIL kv_refs_dedup_gt1024 (r=%d): nonfin=%d max_abs=%g\n",
                                r, ec.nonfin, ec.max_abs);
                    ++bad;
                }
            }
        }

        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s_guard);
        ck(g::stream_destroy(s_guard));
    }

    // 6. >64 unsynchronized async calls (80 calls on one stream before single stream_synchronize):
    //    Verifies contiguous 64-slot descriptor ring + per-slot completion event prevents wrap-around clobbering.
    if (mpp_qdev_ok) {
        constexpr int kAsyncCalls = 80;
        constexpr int kAsyncRows = 8;
        constexpr int kAsyncSelCap = 512;
        const size_t call_out_n = size_t(kAsyncRows) * size_t(d_inner);
        const size_t call_ids_n = size_t(kAsyncRows) * size_t(kAsyncSelCap);

        std::vector<float> all_q = rand_vec(size_t(kAsyncCalls) * call_out_n, rng, -0.5f, 0.5f);
        std::vector<int32_t> all_ids(size_t(kAsyncCalls) * call_ids_n, -1);
        std::vector<int32_t> all_cnt(size_t(kAsyncCalls) * size_t(kAsyncRows), 0);
        std::vector<std::vector<md::QsaA10SeqsDevDesc>> all_descs(kAsyncCalls);
        std::vector<std::vector<int>> all_sidx(kAsyncCalls), all_pidx(kAsyncCalls);

        for (int c = 0; c < kAsyncCalls; ++c) {
            all_descs[size_t(c)].resize(kAsyncRows);
            all_sidx[size_t(c)].resize(kAsyncRows);
            all_pidx[size_t(c)].resize(kAsyncRows);
            for (int r = 0; r < kAsyncRows; ++r) {
                const int seq = r / 2;
                // Distinct KV pool & pfx_len between slot c and wrap-around slot c+64.
                const int sidx = (c + seq + ((c >= 64) ? 2 : 0)) % 4;
                const int pidx = (c + seq + ((c >= 64) ? 1 : 0)) % 2;
                const int pl = 128 + ((c * 37 + seq * 53) % 768);
                all_sidx[size_t(c)][size_t(r)] = sidx;
                all_pidx[size_t(c)][size_t(r)] = pidx;
                auto& dd = all_descs[size_t(c)][size_t(r)];
                dd.k_data = dsfx[size_t(sidx)]->k_buf.ptr;
                dd.v_data = dsfx[size_t(sidx)]->v_buf.ptr;
                dd.pfx_k_data = dpfx[size_t(pidx)]->k_buf.ptr;
                dd.pfx_v_data = dpfx[size_t(pidx)]->v_buf.ptr;
                dd.pfx_len = pl;

                const int cnt = 256 + ((c * 13 + r * 29) % 256);
                const int max_cell = pl + sfx_cells - 1;
                std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                std::shuffle(perm.begin(), perm.end(), rng);
                perm.resize(size_t(cnt));
                std::sort(perm.begin(), perm.end());
                all_cnt[size_t(c) * size_t(kAsyncRows) + size_t(r)] = cnt;
                int32_t* rids = all_ids.data() + size_t(c) * call_ids_n + size_t(r) * size_t(kAsyncSelCap);
                for (int j = 0; j < cnt; ++j) rids[j] = perm[size_t(j)];
            }
        }

        Buffer d_aq(all_q);
        Buffer d_aids(all_ids.size() * sizeof(int32_t));
        d_aids.put(all_ids.data(), all_ids.size() * sizeof(int32_t));
        Buffer d_acnt(all_cnt.size() * sizeof(int32_t));
        d_acnt.put(all_cnt.data(), all_cnt.size() * sizeof(int32_t));
        Buffer d_aout(size_t(kAsyncCalls) * call_out_n * sizeof(float));
        ck(g::memset_device(d_aout.ptr, 0xFF, size_t(kAsyncCalls) * call_out_n * sizeof(float)));
        ck(g::stream_synchronize(s));

        p::metal_qsa_a10_nvfp4_mpp_set_override(1);
        for (int c = 0; c < kAsyncCalls; ++c) {
            const bool ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                d_aq.as<float>() + size_t(c) * call_out_n,
                all_descs[size_t(c)].data(), kAsyncRows, /*use_cow=*/true,
                d_aids.as<int32_t>() + size_t(c) * call_ids_n, kAsyncSelCap,
                d_acnt.as<int32_t>() + size_t(c) * size_t(kAsyncRows),
                nullptr, nullptr, d_aout.as<float>() + size_t(c) * call_out_n, nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
            if (!ok) {
                std::printf("FAIL async80 launch c=%d\n", c);
                ++bad;
                break;
            }
        }
        p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
        ck(g::stream_synchronize(s));

        const auto got_all = d_aout.read<float>(size_t(kAsyncCalls) * call_out_n);
        for (int c = 0; c < kAsyncCalls; ++c) {
            const bool full_check = (c < 16 || c >= 64);
            for (int r = 0; r < kAsyncRows; ++r) {
                if (!full_check && r != 0 && r != 7) continue;
                const auto& dd = all_descs[size_t(c)][size_t(r)];
                const size_t q_off = size_t(c) * call_out_n + size_t(r) * size_t(d_inner);
                const size_t id_off = size_t(c) * call_ids_n + size_t(r) * size_t(kAsyncSelCap);
                const int cnt = all_cnt[size_t(c) * size_t(kAsyncRows) + size_t(r)];
                auto cpu_r = cpu_ref_attend_cow_row(
                    all_q.data() + q_off,
                    &hpfx[size_t(all_pidx[size_t(c)][size_t(r)])],
                    hsfx[size_t(all_sidx[size_t(c)][size_t(r)])],
                    dd.pfx_len, all_ids.data() + id_off, cnt, n_head, n_kv, scale);
                std::vector<float> got_r(got_all.begin() + ptrdiff_t(q_off),
                                         got_all.begin() + ptrdiff_t(q_off + size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                    std::printf("FAIL async80 parity (c=%d,r=%d): nonfin=%d max_abs=%g\n",
                                c, r, ec.nonfin, ec.max_abs);
                    ++bad;
                    break;
                }
            }
        }
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
    }

    // 7. G < 8 (n_head=12, n_kv=2 -> G=6), force_splits=1, and INT_MAX in sel_ids (sortedness fallback)
    if (mpp_qdev_ok) {
        // 7a. G = 6 (n_head=12, n_kv=2), paired + singleton groups, cow=1, force_splits=1 & 4 & host_try
        {
            constexpr int kG6Head = 12;
            constexpr int kG6Kv = 2;
            constexpr int kG6Inner = kG6Head * kDim;
            constexpr int kG6Rows = 10;
            constexpr int kG6SelCap = 256;
            const size_t out_n = size_t(kG6Rows) * size_t(kG6Inner);
            const size_t q8_b = size_t(kG6Rows) * q8_1_row_bytes(kG6Inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(kG6Rows) * size_t(2 * kG6Inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(kG6Rows, 0);
            std::vector<int32_t> h_ids(size_t(kG6Rows) * size_t(kG6SelCap), -1);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(kG6Rows);
            std::vector<const void*> kv_refs;
            std::vector<int> rsidx(kG6Rows), rpidx(kG6Rows);

            for (int r = 0; r < kG6Rows; ++r) {
                const int seq = r / 3;
                const int sidx = seq % 4;
                const int pidx = seq % 2;
                const int pl = (seq == 0) ? 0 : 256;
                rsidx[size_t(r)] = sidx;
                rpidx[size_t(r)] = pidx;
                h_descs[size_t(r)].k_data = dsfx[size_t(sidx)]->k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx[size_t(sidx)]->v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = (pl > 0) ? dpfx[size_t(pidx)]->k_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_v_data = (pl > 0) ? dpfx[size_t(pidx)]->v_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_len = pl;
                kv_refs.push_back(dsfx[size_t(sidx)]->k_buf.ptr);
                kv_refs.push_back(dsfx[size_t(sidx)]->v_buf.ptr);
                if (pl > 0) {
                    kv_refs.push_back(dpfx[size_t(pidx)]->k_buf.ptr);
                    kv_refs.push_back(dpfx[size_t(pidx)]->v_buf.ptr);
                }
                int32_t* rids = h_ids.data() + size_t(r) * size_t(kG6SelCap);
                const int max_cell = pl + sfx_cells - 1;
                if (r == 9) {
                    h_cnt[size_t(r)] = 0;
                } else if (r == 6 || r == 7) {
                    // Unsorted / negative fallback pair
                    h_cnt[size_t(r)] = 41;
                    std::uniform_int_distribution<int> d(0, max_cell);
                    for (int j = 0; j < 41; ++j) rids[j] = (j == 11) ? -1 : d(rng);
                } else {
                    const int cnt = 48 + r * 17;
                    std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                    for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    perm.resize(size_t(cnt));
                    std::sort(perm.begin(), perm.end());
                    h_cnt[size_t(r)] = cnt;
                    for (int j = 0; j < cnt; ++j) rids[j] = perm[size_t(j)];
                }
            }
            std::vector<float> ref_cpu(out_n, 0.0f);
            for (int r = 0; r < kG6Rows; ++r) {
                const auto& dd = h_descs[size_t(r)];
                const HostKvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(rpidx[size_t(r)])] : nullptr;
                auto rr = cpu_ref_attend_cow_row(
                    h_q.data() + size_t(r) * size_t(kG6Inner), pfx_p, hsfx[size_t(rsidx[size_t(r)])],
                    dd.pfx_len, h_ids.data() + size_t(r) * size_t(kG6SelCap), h_cnt[size_t(r)],
                    kG6Head, kG6Kv, scale);
                std::memcpy(ref_cpu.data() + size_t(r) * size_t(kG6Inner), rr.data(), size_t(kG6Inner) * sizeof(float));
            }
            const auto ref_gated = apply_gate_ref(ref_cpu, h_qg, kG6Rows, kG6Head);

            Buffer d_q(h_q), d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            const auto h_groups = build_groups(h_descs);
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            Buffer d_got(out_n * sizeof(float));
            Buffer d_xh(out_n * sizeof(uint16_t));
            Buffer d_q8(q8_b);

            for (int sp : {1, 4}) {
                ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                expect(md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                           d_q.as<float>(), d_qh.ptr, qh_bytes,
                           d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                           kv_refs.data(), kv_refs.size(), kG6Rows, true,
                           d_ids.as<int32_t>(), kG6SelCap, d_cnt.as<int32_t>(),
                           nullptr, nullptr, d_got.as<float>(), nullptr,
                           d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s, sp, true),
                       "G=6 raw launch");
                ck(g::stream_synchronize(s));
                const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                    std::printf("FAIL G=6 raw (splits=%d): nonfin=%d max_abs=%g\n", sp, ec.nonfin, ec.max_abs);
                    ++bad;
                }
            }
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), kG6Rows, true,
                       d_ids.as<int32_t>(), kG6SelCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
                   "G=6 host_try f32");
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), kG6Rows, true,
                       d_ids.as<int32_t>(), kG6SelCap, d_cnt.as<int32_t>(),
                       d_qg.as<float>(), d_xh.ptr, nullptr, nullptr,
                       d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
                   "G=6 host_try xh");
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), kG6Rows, true,
                       d_ids.as<int32_t>(), kG6SelCap, d_cnt.as<int32_t>(),
                       d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                       d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
                   "G=6 host_try q8");
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            ck(g::stream_synchronize(s));
            const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
            global_worst_abs = std::max(global_worst_abs, ec.max_abs);
            if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                std::printf("FAIL G=6 host_try f32: nonfin=%d max_abs=%g\n", ec.nonfin, ec.max_abs);
                ++bad;
            }
            auto gxh_u16 = d_xh.read<uint16_t>(out_n);
            std::vector<float> gxh(out_n);
            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
            auto gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), kG6Rows, kG6Inner);
            bad += check_rel(gxh, ref_gated, 2.5e-3f, "G=6 host_try_xh");
            bad += check_rel(gq8, ref_gated, 2.5e-2f, "G=6 host_try_q8");
            p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
        }

        // 7b. force_splits = 1 with G = 8 (R=16, cow=1, sel_count up to 2048, sorted paired + unsorted + empty)
        {
            constexpr int kS1Rows = 16;
            const size_t out_n = size_t(kS1Rows) * size_t(d_inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> h_cnt(kS1Rows, 0);
            std::vector<int32_t> h_ids(size_t(kS1Rows) * size_t(sel_cap), -1);
            std::vector<md::QsaA10SeqsDevDesc> h_descs(kS1Rows);
            std::vector<const void*> kv_refs;
            std::vector<int> rsidx(kS1Rows), rpidx(kS1Rows);
            for (int r = 0; r < kS1Rows; ++r) {
                const int seq = r / 4;
                const int sidx = seq % 4;
                const int pidx = seq % 2;
                const int pl = (seq == 0) ? 0 : 1024;
                rsidx[size_t(r)] = sidx;
                rpidx[size_t(r)] = pidx;
                h_descs[size_t(r)].k_data = dsfx[size_t(sidx)]->k_buf.ptr;
                h_descs[size_t(r)].v_data = dsfx[size_t(sidx)]->v_buf.ptr;
                h_descs[size_t(r)].pfx_k_data = (pl > 0) ? dpfx[size_t(pidx)]->k_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_v_data = (pl > 0) ? dpfx[size_t(pidx)]->v_buf.ptr : nullptr;
                h_descs[size_t(r)].pfx_len = pl;
                kv_refs.push_back(dsfx[size_t(sidx)]->k_buf.ptr);
                kv_refs.push_back(dsfx[size_t(sidx)]->v_buf.ptr);
                if (pl > 0) {
                    kv_refs.push_back(dpfx[size_t(pidx)]->k_buf.ptr);
                    kv_refs.push_back(dpfx[size_t(pidx)]->v_buf.ptr);
                }
                int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                const int max_cell = pl + sfx_cells - 1;
                if (r == 0) {
                    h_cnt[size_t(r)] = 0;
                } else if (r == 14 || r == 15) {
                    h_cnt[size_t(r)] = 65;
                    std::uniform_int_distribution<int> d(0, max_cell);
                    for (int j = 0; j < 65; ++j) rids[j] = (j == 20) ? -1 : d(rng);
                } else {
                    const int cnt = std::min(sel_cap, std::min(max_cell + 1, (r == 7) ? 2048 : (100 + r * 97)));
                    std::vector<int> perm(static_cast<size_t>(max_cell + 1));
                    for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    perm.resize(size_t(cnt));
                    std::sort(perm.begin(), perm.end());
                    h_cnt[size_t(r)] = cnt;
                    for (int j = 0; j < cnt; ++j) rids[j] = perm[size_t(j)];
                }
            }
            Buffer d_q(h_q);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            const auto h_groups = build_groups(h_descs);
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            Buffer d_got(out_n * sizeof(float));
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            expect(md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                       d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                       kv_refs.data(), kv_refs.size(), kS1Rows, true,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, 1, true),
                   "force_splits=1 G=8 launch");
            ck(g::stream_synchronize(s));
            const auto got = d_got.read<float>(out_n);
            for (int r = 0; r < kS1Rows; ++r) {
                const auto& dd = h_descs[size_t(r)];
                const HostKvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(rpidx[size_t(r)])] : nullptr;
                auto cpu_r = cpu_ref_attend_cow_row(
                    h_q.data() + size_t(r) * size_t(d_inner), pfx_p, hsfx[size_t(rsidx[size_t(r)])],
                    dd.pfx_len, h_ids.data() + size_t(r) * size_t(sel_cap), h_cnt[size_t(r)],
                    n_head, n_kv, scale);
                std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                         got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                    std::printf("FAIL force_splits=1 G=8 (r=%d): nonfin=%d max_abs=%g\n", r, ec.nonfin, ec.max_abs);
                    ++bad;
                }
            }
        }

        // 7c. INT_MAX in sel_ids on paired prefix-only CoW groups (must reject sorted_ok -> exact sequential fallback)
        {
            constexpr int kImRows = 4;
            constexpr int kImSelCap = 64;
            constexpr int kImPfxLen = 512;
            const int32_t kIntMax = std::numeric_limits<int32_t>::max();
            const size_t out_n = size_t(kImRows) * size_t(d_inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> h_cnt = {2, 4, 40, 40};
            std::vector<int32_t> h_ids(size_t(kImRows) * size_t(kImSelCap), -1);
            // Group 0 (r=0,1): r=0 strictly sorted {0, INT_MAX}; r=1 strictly sorted {0, 3, 7, 15}
            h_ids[0 * kImSelCap + 0] = 0;
            h_ids[0 * kImSelCap + 1] = kIntMax;
            h_ids[1 * kImSelCap + 0] = 0;
            h_ids[1 * kImSelCap + 1] = 3;
            h_ids[1 * kImSelCap + 2] = 7;
            h_ids[1 * kImSelCap + 3] = 15;
            // Group 1 (r=2,3): both rows strictly sorted with INT_MAX at slot 39
            for (int r = 2; r < 4; ++r) {
                for (int j = 0; j < 39; ++j) h_ids[size_t(r) * size_t(kImSelCap) + size_t(j)] = j * 11 + (r - 2);
                h_ids[size_t(r) * size_t(kImSelCap) + 39] = kIntMax;
            }

            std::vector<md::QsaA10SeqsDevDesc> h_descs(kImRows);
            p::Q4MetalKvSeqs sq_im{};
            sq_im.n_rows = kImRows;
            sq_im.is_nvfp4 = 1;
            for (int r = 0; r < kImRows; ++r) {
                h_descs[size_t(r)].k_data = nullptr;
                h_descs[size_t(r)].v_data = nullptr;
                h_descs[size_t(r)].pfx_k_data = dpfx[0]->k_buf.ptr;
                h_descs[size_t(r)].pfx_v_data = dpfx[0]->v_buf.ptr;
                h_descs[size_t(r)].pfx_len = kImPfxLen;
                sq_im.k_data[r] = nullptr;
                sq_im.v_data[r] = nullptr;
                sq_im.pfx_k_data[r] = dpfx[0]->k_buf.ptr;
                sq_im.pfx_v_data[r] = dpfx[0]->v_buf.ptr;
                sq_im.pfx_len[r] = kImPfxLen;
            }
            const std::vector<const void*> kv_refs = {dpfx[0]->k_buf.ptr, dpfx[0]->v_buf.ptr};
            const auto h_groups = build_groups(h_descs);

            // Exact FP64 reference where cid >= pfx_len with null suffix contributes zero K and zero V.
            auto cpu_ref_null_sfx_row = [&](int r) {
                const int G = n_head / n_kv;
                const float* q_row = h_q.data() + size_t(r) * size_t(d_inner);
                const int32_t* rids = h_ids.data() + size_t(r) * size_t(kImSelCap);
                const int cnt = h_cnt[size_t(r)];
                std::vector<float> out(size_t(d_inner), 0.0f);
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / G;
                    const float* qp = q_row + size_t(h) * size_t(kDim);
                    std::vector<double> scores(size_t(cnt), -std::numeric_limits<double>::infinity());
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = rids[j];
                        if (cell < 0) continue;
                        double dot = 0.0;
                        if (cell < kImPfxLen) {
                            for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * hpfx[0].get_k(cell, kvh, d);
                        }
                        scores[size_t(j)] = dot * double(scale);
                        mx = std::max(mx, scores[size_t(j)]);
                    }
                    if (!std::isfinite(mx)) continue;
                    double denom = 0.0;
                    std::vector<double> acc(kDim, 0.0);
                    for (int j = 0; j < cnt; ++j) {
                        const int cell = rids[j];
                        if (cell < 0) continue;
                        const double w = std::exp(scores[size_t(j)] - mx);
                        denom += w;
                        if (cell < kImPfxLen) {
                            for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * hpfx[0].get_v(cell, kvh, d);
                        }
                    }
                    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                    for (int d = 0; d < kDim; ++d) out[size_t(h) * size_t(kDim) + size_t(d)] = float(acc[size_t(d)] * inv);
                }
                return out;
            };
            std::vector<float> ref_cpu(out_n, 0.0f);
            for (int r = 0; r < kImRows; ++r) {
                auto rr = cpu_ref_null_sfx_row(r);
                std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), rr.data(), size_t(d_inner) * sizeof(float));
            }

            Buffer d_q(h_q);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_groups(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
            Buffer d_base(out_n * sizeof(float));
            Buffer d_got(out_n * sizeof(float));

            expect(md::qsa_a10_attend_seqs_nvfp4_raw(
                       d_q.as<float>(), sq_im, d_ids.as<int32_t>(), kImSelCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_base.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, true, 1, 4),
                   "INT_MAX baseline launch");
            ck(g::stream_synchronize(s));
            const auto gpu_base = d_base.read<float>(out_n);

            for (int sp : {1, 4}) {
                ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                expect(md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                           d_q.as<float>(), d_qh.ptr, qh_bytes,
                           d_groups.as<md::QsaA10SeqsGroupDesc>(), int(h_groups.size()),
                           kv_refs.data(), kv_refs.size(), kImRows, true,
                           d_ids.as<int32_t>(), kImSelCap, d_cnt.as<int32_t>(),
                           nullptr, nullptr, d_got.as<float>(), nullptr,
                           d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                       "INT_MAX qdev launch");
                ck(g::stream_synchronize(s));
                const auto got = d_got.read<float>(out_n);
                const ErrStats ec = compute_err(got, ref_cpu);
                const ErrStats eg = compute_err(got, gpu_base);
                global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0 || ec.max_abs > 2e-3f || eg.max_abs > 2e-3f) {
                    std::printf("FAIL INT_MAX sel_ids (splits=%d): vs_cpu=%.3e vs_base=%.3e nonfin=%d\n",
                                sp, ec.max_abs, eg.max_abs, ec.nonfin);
                    ++bad;
                }
            }
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            expect(p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                       d_q.as<float>(), h_descs.data(), kImRows, true,
                       d_ids.as<int32_t>(), kImSelCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "INT_MAX host_try launch");
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            ck(g::stream_synchronize(s));
            const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
            global_worst_abs = std::max(global_worst_abs, ec.max_abs);
            if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                std::printf("FAIL INT_MAX host_try: nonfin=%d max_abs=%g\n", ec.nonfin, ec.max_abs);
                ++bad;
            }
            p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
        }

        // 10. Inline setBytes parity (n_groups in {1, 4, 12, 24, 32, 64}, cow in {0, 1}) +
        //     Metal ICB capture & 3x replay of q4_qsa_a10_attend_seqs_nvfp4_mpp_try (rows=24 [4x4k_m6] & rows=31)
        //     + fail-closed capture rejection when unwarmed or n_groups > 64.
        {
            const int inline_ng_cases[] = {1, 4, 12, 24, 32, 64};
            constexpr int kInlSelCap = 256;
            for (int cow = 0; cow <= 1; ++cow) {
                for (int ng : inline_ng_cases) {
                    const int rows = ng * 2;
                    const size_t out_n = size_t(rows) * size_t(d_inner);
                    std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                    std::vector<int32_t> h_ids(size_t(rows) * size_t(kInlSelCap), -1);
                    std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                    std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
                    std::vector<const void*> kv_refs;
                    for (int g = 0; g < ng; ++g) {
                        const int sidx = g % 4;
                        const int pidx = g % 2;
                        const int pl = cow ? ((g & 1) ? 128 : 256) : 0;
                        kv_refs.push_back(dsfx[sidx]->k_buf.ptr);
                        kv_refs.push_back(dsfx[sidx]->v_buf.ptr);
                        if (pl > 0) {
                            kv_refs.push_back(dpfx[pidx]->k_buf.ptr);
                            kv_refs.push_back(dpfx[pidx]->v_buf.ptr);
                        }
                        for (int q = 0; q < 2; ++q) {
                            const int r = g * 2 + q;
                            h_descs[size_t(r)].k_data = dsfx[sidx]->k_buf.ptr;
                            h_descs[size_t(r)].v_data = dsfx[sidx]->v_buf.ptr;
                            h_descs[size_t(r)].pfx_k_data = (pl > 0) ? dpfx[pidx]->k_buf.ptr : nullptr;
                            h_descs[size_t(r)].pfx_v_data = (pl > 0) ? dpfx[pidx]->v_buf.ptr : nullptr;
                            h_descs[size_t(r)].pfx_len = pl;
                            const int cnt = 48 + ((r * 7) % 64);
                            h_cnt[size_t(r)] = cnt;
                            int32_t* rp = h_ids.data() + size_t(r) * size_t(kInlSelCap);
                            std::uniform_int_distribution<int> id_d(0, pl + sfx_cells - 1);
                            std::vector<int32_t> tmp(static_cast<size_t>(cnt));
                            for (int j = 0; j < cnt; ++j) tmp[size_t(j)] = id_d(rng);
                            std::sort(tmp.begin(), tmp.end());
                            tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                            h_cnt[size_t(r)] = int32_t(tmp.size());
                            for (size_t j = 0; j < tmp.size(); ++j) rp[j] = tmp[j];
                        }
                    }
                    const auto h_groups = build_groups(h_descs);
                    expect(int(h_groups.size()) == ng, "inline parity: group count mismatch");

                    Buffer dq(h_q);
                    Buffer dids(h_ids.size() * sizeof(int32_t));
                    dids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                    Buffer dcnt(h_cnt.size() * sizeof(int32_t));
                    dcnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                    Buffer dgrp(h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
                    dgrp.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10SeqsGroupDesc));
                    Buffer d_ref(out_n * sizeof(float)), d_inl(out_n * sizeof(float));
                    ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::memset_device(d_inl.ptr, 0xFF, out_n * sizeof(float)));

                    const bool ok_ref = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(
                        dq.as<float>(), d_qh.ptr, qh_bytes,
                        dgrp.as<md::QsaA10SeqsGroupDesc>(), ng, kv_refs.data(), kv_refs.size(),
                        rows, cow != 0, dids.as<int32_t>(), kInlSelCap, dcnt.as<int32_t>(),
                        nullptr, nullptr, d_ref.as<float>(), nullptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, 4, true);
                    const bool ok_inl = md::qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
                        dq.as<float>(), d_qh.ptr, qh_bytes,
                        h_groups.data(), ng, kv_refs.data(), kv_refs.size(),
                        rows, cow != 0, dids.as<int32_t>(), kInlSelCap, dcnt.as<int32_t>(),
                        nullptr, nullptr, d_inl.as<float>(), nullptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, 4, true);
                    ck(g::stream_synchronize(s));
                    if (!ok_ref || !ok_inl) {
                        std::printf("FAIL inline_raw (cow=%d ng=%d): ok_ref=%d ok_inl=%d\n",
                                    cow, ng, int(ok_ref), int(ok_inl));
                        ++bad;
                        continue;
                    }
                    auto v_ref = d_ref.read<float>(out_n);
                    auto v_inl = d_inl.read<float>(out_n);
                    if (std::memcmp(v_ref.data(), v_inl.data(), out_n * sizeof(float)) != 0) {
                        std::printf("FAIL inline_raw bit-exact (cow=%d ng=%d)\n", cow, ng);
                        ++bad;
                    }
                }
            }

            // 10b. Metal ICB capture & 3x replay of public q4_qsa_a10_attend_seqs_nvfp4_mpp_try
            g::Stream s_icb = nullptr;
            ck(g::stream_create(&s_icb));
            p::metal_qsa_a10_nvfp4_mpp_set_override(1);
            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(0);

            auto run_try_icb_case = [&](int rows, int expect_ng, bool prewarm, bool expect_cap_ok, const char* tag) {
                const size_t out_n = size_t(rows) * size_t(d_inner);
                std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(kInlSelCap), -1);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<md::QsaA10SeqsDevDesc> h_descs(static_cast<size_t>(rows));
                std::vector<float> ref_cpu(out_n, 0.0f);
                for (int r = 0; r < rows; ++r) {
                    const int sidx = (expect_ng > 64) ? (r % 4) : ((r / 6) % 4);
                    const int pidx = (expect_ng > 64) ? (r & 1) : 0;
                    const int pl = (expect_ng > 64) ? (64 + (r % 3) * 32) : 256;
                    h_descs[size_t(r)].k_data = dsfx[sidx]->k_buf.ptr;
                    h_descs[size_t(r)].v_data = dsfx[sidx]->v_buf.ptr;
                    h_descs[size_t(r)].pfx_k_data = dpfx[pidx]->k_buf.ptr;
                    h_descs[size_t(r)].pfx_v_data = dpfx[pidx]->v_buf.ptr;
                    h_descs[size_t(r)].pfx_len = pl;
                    int32_t* rp = h_ids.data() + size_t(r) * size_t(kInlSelCap);
                    std::uniform_int_distribution<int> id_d(0, pl + sfx_cells - 1);
                    std::vector<int32_t> tmp(64u);
                    for (int j = 0; j < 64; ++j) tmp[size_t(j)] = id_d(rng);
                    std::sort(tmp.begin(), tmp.end());
                    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                    h_cnt[size_t(r)] = int32_t(tmp.size());
                    for (size_t j = 0; j < tmp.size(); ++j) rp[j] = tmp[j];
                    if (expect_cap_ok) {
                        auto rr = cpu_ref_attend_cow_row(
                            h_q.data() + size_t(r) * size_t(d_inner), &hpfx[pidx], hsfx[sidx], pl,
                            rp, h_cnt[size_t(r)], n_head, n_kv, scale);
                        std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), rr.data(),
                                    size_t(d_inner) * sizeof(float));
                    }
                }
                const auto h_groups = build_groups(h_descs);
                if (expect_ng > 64) {
                    expect(int(h_groups.size()) > md::kQsaMppInlineMaxGroups, "icb >64 test must exceed inline max");
                } else {
                    expect(int(h_groups.size()) == expect_ng, "icb inline group count mismatch");
                }

                Buffer dq(h_q);
                Buffer dids(h_ids.size() * sizeof(int32_t));
                dids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer dcnt(h_cnt.size() * sizeof(int32_t));
                dcnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                Buffer dout(out_n * sizeof(float));

                if (prewarm) {
                    p::q4_qsa_a10_nvfp4_mpp_warm_stream(s_icb, std::max(32, rows), n_kv);
                }

                const size_t alloc_before = g::metal::current_allocated_bytes();
                g::Graph graph = nullptr;
                ck(g::begin_capture(s_icb));
                const bool cap_ok = p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                    dq.as<float>(), h_descs.data(), rows, /*use_cow=*/true,
                    dids.as<int32_t>(), kInlSelCap, dcnt.as<int32_t>(),
                    nullptr, nullptr, dout.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_icb);
                ck(g::end_capture(s_icb, &graph));
                const size_t alloc_after = g::metal::current_allocated_bytes();

                if (cap_ok != expect_cap_ok || alloc_after != alloc_before) {
                    std::printf("FAIL icb %s: cap_ok=%d (expect %d) alloc %zu->%zu\n",
                                tag, int(cap_ok), int(expect_cap_ok), alloc_before, alloc_after);
                    ++bad;
                    if (graph) (void) g::graph_destroy(graph);
                    return;
                }
                if (!expect_cap_ok) {
                    if (graph) (void) g::graph_destroy(graph);
                    return;
                }
                g::GraphExec exec = nullptr;
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));

                std::vector<float> first_rep;
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_device(dout.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::graph_launch(exec, s_icb));
                    ck(g::stream_synchronize(s_icb));
                    auto got = dout.read<float>(out_n);
                    if (rep == 0) {
                        const ErrStats ec = compute_err(got, ref_cpu);
                        global_worst_abs = std::max(global_worst_abs, ec.max_abs);
                        if (ec.nonfin > 0 || ec.max_abs > 2e-3f) {
                            std::printf("FAIL icb %s parity: nonfin=%d max_abs=%g\n", tag, ec.nonfin, ec.max_abs);
                            ++bad;
                        }
                        first_rep = std::move(got);
                    } else if (std::memcmp(got.data(), first_rep.data(), out_n * sizeof(float)) != 0) {
                        std::printf("FAIL icb %s rep=%d bit-exact mismatch\n", tag, rep);
                        ++bad;
                    }
                }
                ck(g::graph_exec_destroy(exec));
            };

            // (i) Unwarmed stream during capture -> must fail closed with 0 B allocated.
            run_try_icb_case(/*rows=*/24, /*expect_ng=*/12, /*prewarm=*/false, /*expect_cap_ok=*/false, "unwarmed_r24");
            // (ii) Warmed 4x4k_m6 shape (rows=24, n_groups=12) -> capture succeeds (0 B alloc) + 3x bit-exact replay.
            run_try_icb_case(/*rows=*/24, /*expect_ng=*/12, /*prewarm=*/true,  /*expect_cap_ok=*/true,  "warmed_4x4k_m6_r24");
            // (iii) Warmed rows=31 (n_groups=16) -> capture succeeds (0 B alloc) + 3x bit-exact replay.
            run_try_icb_case(/*rows=*/31, /*expect_ng=*/16, /*prewarm=*/true,  /*expect_cap_ok=*/true,  "warmed_r31");
            // (iv) Warmed but n_groups > 64 (rows=65 distinct alternating seqs -> 65 groups) -> must fail closed.
            run_try_icb_case(/*rows=*/65, /*expect_ng=*/65, /*prewarm=*/true,  /*expect_cap_ok=*/false, "ng65_gt64_fail_closed");

            p::metal_qsa_a10_nvfp4_pfx_f16_set_override(-1);
            p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            p::q4_qsa_a10_nvfp4_mpp_release_stream(s_icb);
            ck(g::stream_destroy(s_icb));
        }
    }

    std::printf("nvfp4_mpp_parity (R=1..256, M=3/4, G=6/8, splits=1/2/4/8, INT_MAX, async80, 0B-guards, oddCap=2051, cow=0/1, outlier64, inline<=64, 3x ICB try, release_stream): %s (worst_abs=%.3e, outlier_abs=%.3e)\n",
                bad ? "FAIL" : "OK", global_worst_abs, global_worst_outlier_abs);
    return bad;
}

int test_a9_cow_fast_solo_and_seqs(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    // 1. Solo NVFP4 CoW parity + 0-ULP bit-exactness vs solo non-CoW on concatenated KV buffer
    {
        const int sel_cap = 256;
        const int pfx_len = 64;
        const int sfx_cells = 64;
        HostKvPool hpfx = make_nvfp4_pool(pfx_len, n_kv, rng, 0.9f);
        HostKvPool hsfx = make_nvfp4_pool(sfx_cells, n_kv, rng, 0.4f);

        std::vector<uint8_t> h_k_cat = hpfx.k_nvfp4;
        h_k_cat.insert(h_k_cat.end(), hsfx.k_nvfp4.begin(), hsfx.k_nvfp4.end());
        std::vector<uint8_t> h_v_cat = hpfx.v_nvfp4;
        h_v_cat.insert(h_v_cat.end(), hsfx.v_nvfp4.begin(), hsfx.v_nvfp4.end());

        Buffer d_k_pfx(hpfx.k_nvfp4.size());
        d_k_pfx.put(hpfx.k_nvfp4.data(), hpfx.k_nvfp4.size());
        Buffer d_v_pfx(hpfx.v_nvfp4.size());
        d_v_pfx.put(hpfx.v_nvfp4.data(), hpfx.v_nvfp4.size());
        Buffer d_k_sfx(hsfx.k_nvfp4.size());
        d_k_sfx.put(hsfx.k_nvfp4.data(), hsfx.k_nvfp4.size());
        Buffer d_v_sfx(hsfx.v_nvfp4.size());
        d_v_sfx.put(hsfx.v_nvfp4.data(), hsfx.v_nvfp4.size());
        Buffer d_k_cat(h_k_cat.size());
        d_k_cat.put(h_k_cat.data(), h_k_cat.size());
        Buffer d_v_cat(h_v_cat.size());
        d_v_cat.put(h_v_cat.data(), h_v_cat.size());

        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = d_k_pfx.as<uint8_t>();
        pfx.v_nvfp4 = d_v_pfx.as<uint8_t>();
        pfx.pfx_len = pfx_len;

        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a10_merge_v2_set_override(0);
        p::metal_qsa_a10_fexp_set_override(0);
        p::metal_qsa_nvfp4_fast_set_override(1);
        p::metal_qsa_a9_cow_fast_set_override(1);
        p::set_qsa_merge_gate_q8_for_test(1);

        // Guard checks on q4_qsa_a10_attend_nvfp4_cow_try
        {
            Buffer d_q1(size_t(d_inner) * sizeof(float));
            Buffer d_out1(size_t(d_inner) * sizeof(float));
            Buffer d_ids1(size_t(sel_cap) * sizeof(int32_t));
            Buffer d_cnt1(sizeof(int32_t));
            p::QsaKv2Seg zero_pfx = pfx;
            zero_pfx.pfx_len = 0;
            if (p::q4_qsa_a10_attend_nvfp4_cow_try(d_q1.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                                                   &zero_pfx, d_ids1.as<int32_t>(), sel_cap, d_cnt1.as<int32_t>(),
                                                   nullptr, nullptr, d_out1.as<float>(), nullptr,
                                                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 1, scale, 0, s)) {
                std::printf("FAIL a9_cow_fast guard: pfx_len==0 must return false\n");
                ++bad;
            }
            if (p::q4_qsa_a10_attend_nvfp4_cow_try(d_q1.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                                                   &pfx, d_ids1.as<int32_t>(), sel_cap, d_cnt1.as<int32_t>(),
                                                   nullptr, nullptr, d_out1.as<float>(), nullptr,
                                                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 1, scale, 32, s)) {
                std::printf("FAIL a9_cow_fast guard: ring!=0 must return false\n");
                ++bad;
            }
            if (p::q4_qsa_a10_attend_nvfp4_cow_try(d_q1.as<float>(), d_k_sfx.as<uint8_t>(), nullptr,
                                                   &pfx, d_ids1.as<int32_t>(), sel_cap, d_cnt1.as<int32_t>(),
                                                   nullptr, nullptr, d_out1.as<float>(), nullptr,
                                                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 1, scale, 0, s)) {
                std::printf("FAIL a9_cow_fast guard: mismatched k/v nullness must return false\n");
                ++bad;
            }
            p::QsaKv2Seg mis_pfx = pfx;
            mis_pfx.k_nvfp4 = d_k_pfx.as<uint8_t>() + 2;
            if (p::q4_qsa_a10_attend_nvfp4_cow_try(d_q1.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                                                   &mis_pfx, d_ids1.as<int32_t>(), sel_cap, d_cnt1.as<int32_t>(),
                                                   nullptr, nullptr, d_out1.as<float>(), nullptr,
                                                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, 1, scale, 0, s)) {
                std::printf("FAIL a9_cow_fast guard: 2B-misaligned pfx->k_nvfp4 must return false\n");
                ++bad;
            }
            // Apple10 ownership guard: when metal_qsa_a10_fast_enabled() is active (Apple10 + a10_fast=1),
            // Apple9 solo CoW helper must return false so Apple10 gating stays symmetric and never bypasses
            // STRATA_METAL_QSA_A10_COW=0; on Apple9 (where a10_fast stays false) it must still launch cleanly.
            p::metal_qsa_a10_fast_set_override(1);
            const bool launched_with_a10_ov = p::q4_qsa_a10_attend_nvfp4_cow_try(
                d_q1.as<float>(), d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                &pfx, d_ids1.as<int32_t>(), sel_cap, d_cnt1.as<int32_t>(),
                nullptr, nullptr, d_out1.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, 1, scale, 0, s);
            ck(g::stream_synchronize(s));
            const bool a10_owns_cow = md::hw_topo().is_apple10 && p::metal_qsa_a10_fast_enabled();
            if (a10_owns_cow && launched_with_a10_ov) {
                std::printf("FAIL a9_cow_fast guard: Apple10 a10_fast=1 + a9_cow_fast=1 must return false\n");
                ++bad;
            } else if (!a10_owns_cow && !launched_with_a10_ov) {
                std::printf("FAIL a9_cow_fast guard: non-Apple10 must still launch with a9_cow_fast=1\n");
                ++bad;
            }
            p::metal_qsa_a10_fast_set_override(0);
        }

        const int row_cases[] = {1, 4};
        for (int rows : row_cases) {
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
            std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 41);
            if (rows == 4) {
                h_cnt = {41, 13, 67, 11};
            }
            std::vector<int32_t> h_ids_mix(size_t(rows) * size_t(sel_cap), -1);
            std::vector<int32_t> h_ids_pfx(size_t(rows) * size_t(sel_cap), -1);
            std::uniform_int_distribution<int> mix_dist(0, pfx_len + sfx_cells - 1);
            std::uniform_int_distribution<int> pfx_dist(0, pfx_len - 1);

            std::vector<float> ref_mix(out_n, 0.0f);
            std::vector<float> ref_pfx(out_n, 0.0f);
            for (int r = 0; r < rows; ++r) {
                int32_t* mix_p = h_ids_mix.data() + size_t(r) * size_t(sel_cap);
                int32_t* pfx_p = h_ids_pfx.data() + size_t(r) * size_t(sel_cap);
                if (rows == 4 && r == rows - 1) {
                    // All-negative sentinel row: must yield exact zeros.
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        mix_p[j] = -1;
                        pfx_p[j] = -1;
                    }
                } else {
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        mix_p[j] = (j % 11 == 5) ? -1 : mix_dist(rng);
                        pfx_p[j] = (j % 11 == 5) ? -1 : pfx_dist(rng);
                    }
                    mix_p[0] = 0;
                    mix_p[1] = pfx_len - 1;
                    mix_p[2] = pfx_len;
                    mix_p[3] = pfx_len + 1;
                    mix_p[4] = -1;
                    mix_p[5] = -1;
                    mix_p[6] = -1;
                    mix_p[7] = -1;
                    mix_p[8] = pfx_len + sfx_cells - 1;
                    mix_p[h_cnt[r] - 1] = -1;

                    pfx_p[0] = 0;
                    pfx_p[1] = pfx_len - 1;
                    pfx_p[4] = -1;
                    pfx_p[5] = -1;
                    pfx_p[6] = -1;
                    pfx_p[7] = -1;
                    pfx_p[h_cnt[r] - 1] = -1;
                }
                auto rm = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                 &hpfx, hsfx, pfx_len, mix_p, h_cnt[r],
                                                 n_head, n_kv, scale);
                std::memcpy(ref_mix.data() + size_t(r) * size_t(d_inner), rm.data(), size_t(d_inner) * sizeof(float));
                auto rp = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                 &hpfx, hsfx, pfx_len, pfx_p, h_cnt[r],
                                                 n_head, n_kv, scale);
                std::memcpy(ref_pfx.data() + size_t(r) * size_t(d_inner), rp.data(), size_t(d_inner) * sizeof(float));
            }
            const std::vector<float> ref_mix_g = apply_gate_ref(ref_mix, h_qg, rows, n_head);
            const std::vector<float> ref_pfx_g = apply_gate_ref(ref_pfx, h_qg, rows, n_head);

            Buffer d_q(h_q), d_qg(h_qg);
            Buffer d_ids_mix(h_ids_mix.size() * sizeof(int32_t));
            d_ids_mix.put(h_ids_mix.data(), h_ids_mix.size() * sizeof(int32_t));
            Buffer d_ids_pfx(h_ids_pfx.size() * sizeof(int32_t));
            d_ids_pfx.put(h_ids_pfx.data(), h_ids_pfx.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            Buffer d_out_cat(out_n * sizeof(float)), d_out_cow(out_n * sizeof(float));
            Buffer d_q8_cat(q8_b), d_q8_cow(q8_b);

            auto check_solo = [&](const char* tag, const uint8_t* k_sfx_p, const uint8_t* v_sfx_p,
                                  const int32_t* ids_p, const std::vector<float>& ref_u,
                                  const std::vector<float>& ref_g) {
                // Ungated q4_qsa_attend_nvfp4
                ck(g::memset_device(d_out_cat.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_cow.ptr, 0xFF, out_n * sizeof(float)));
                p::q4_qsa_attend_nvfp4(d_q.as<float>(), d_k_cat.as<uint8_t>(), d_v_cat.as<uint8_t>(),
                                       ids_p, sel_cap, d_cnt.as<int32_t>(),
                                       d_out_cat.as<float>(), d_part.as<float>(), part_floats,
                                       kDim, n_head, n_kv, rows, scale, 0, s, nullptr);
                p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_sfx_p, v_sfx_p,
                                       ids_p, sel_cap, d_cnt.as<int32_t>(),
                                       d_out_cow.as<float>(), d_part.as<float>(), part_floats,
                                       kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
                ck(g::stream_synchronize(s));
                auto got_cat = d_out_cat.read<float>(out_n);
                auto got_cow = d_out_cow.read<float>(out_n);
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "a9_cow_solo_f32_%s(M=%d)", tag, rows);
                bad += check_rel(got_cow, ref_u, 3e-4f, lbl);
                if (std::memcmp(got_cow.data(), got_cat.data(), out_n * sizeof(float)) != 0) {
                    std::printf("FAIL %s: CoW output is not 0-ULP bit-exact vs concatenated non-CoW\n", lbl);
                    ++bad;
                }

                // Gated q4_qsa_attend_nvfp4_gated_try (out_f32 + q8)
                ck(g::memset_device(d_out_cat.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_cow.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_q8_cat.ptr, 0xFF, q8_b));
                ck(g::memset_device(d_q8_cow.ptr, 0xFF, q8_b));
                const bool ok_cat = p::q4_qsa_attend_nvfp4_gated_try(
                    d_q.as<float>(), d_k_cat.as<uint8_t>(), d_v_cat.as<uint8_t>(),
                    ids_p, sel_cap, d_cnt.as<int32_t>(),
                    d_out_cat.as<float>(), d_qg.as<float>(), d_q8_cat.ptr,
                    d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, rows, scale, 0, s, nullptr);
                const bool ok_cow = p::q4_qsa_attend_nvfp4_gated_try(
                    d_q.as<float>(), k_sfx_p, v_sfx_p,
                    ids_p, sel_cap, d_cnt.as<int32_t>(),
                    d_out_cow.as<float>(), d_qg.as<float>(), d_q8_cow.ptr,
                    d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
                ck(g::stream_synchronize(s));
                if (!ok_cat || !ok_cow) {
                    std::printf("FAIL a9_cow_solo_gated_%s(M=%d): launch returned false (cat=%d cow=%d)\n",
                                tag, rows, int(ok_cat), int(ok_cow));
                    ++bad;
                    return;
                }
                auto gf_cat = d_out_cat.read<float>(out_n);
                auto gf_cow = d_out_cow.read<float>(out_n);
                auto q8_cat_raw = d_q8_cat.read<uint8_t>(q8_b);
                auto q8_cow_raw = d_q8_cow.read<uint8_t>(q8_b);
                std::snprintf(lbl, sizeof lbl, "a9_cow_solo_gated_f32_%s(M=%d)", tag, rows);
                bad += check_rel(gf_cow, ref_u, 3e-4f, lbl);
                if (std::memcmp(gf_cow.data(), gf_cat.data(), out_n * sizeof(float)) != 0) {
                    std::printf("FAIL %s: gated f32 is not 0-ULP bit-exact vs non-CoW\n", lbl);
                    ++bad;
                }
                auto q8_cow_dec = decode_q8_1_rows(q8_cow_raw, rows, d_inner);
                std::snprintf(lbl, sizeof lbl, "a9_cow_solo_gated_q8_%s(M=%d)", tag, rows);
                bad += check_rel(q8_cow_dec, ref_g, 2.5e-2f, lbl);
                if (std::memcmp(q8_cow_raw.data(), q8_cat_raw.data(), q8_b) != 0) {
                    std::printf("FAIL %s: gated q8_1 is not 0-ULP bit-exact vs non-CoW\n", lbl);
                    ++bad;
                }
                if (rows == 4) {
                    const size_t r0 = size_t(rows - 1) * size_t(d_inner);
                    for (size_t i = 0; i < size_t(d_inner); ++i) {
                        if (got_cow[r0 + i] != 0.0f || gf_cow[r0 + i] != 0.0f || q8_cow_dec[r0 + i] != 0.0f) {
                            std::printf("FAIL a9_cow_solo_%s all-neg sentinel row not zero at %zu\n", tag, i);
                            ++bad;
                            break;
                        }
                    }
                }
            };

            check_solo("mix", d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                       d_ids_mix.as<int32_t>(), ref_mix, ref_mix_g);
            check_solo("pfx_only", nullptr, nullptr,
                       d_ids_pfx.as<int32_t>(), ref_pfx, ref_pfx_g);
        }
    }

    // 2. Multi-seq NVFP4 & Q8_0 CoW via q4_qsa_a10_attend_seqs with A9_COW_FAST=1 and A10_FAST=0
    {
        const int sel_cap = 256;
        const int pfx_cells = 128;
        const int sfx_cells = 128;

        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a9_cow_fast_set_override(1);

        // Guard: F16 (!is_nvfp4 && !is_q8) and negative pfx_len must return false on Apple9 path.
        {
            HostKvPool hf16 = make_kv_pool(64, n_kv, /*is_q8=*/false, rng);
            DevKvPool df16(hf16);
            p::Q4MetalKvSeqs f16_seqs{};
            f16_seqs.n_rows = 2;
            f16_seqs.is_nvfp4 = 0;
            f16_seqs.is_q8 = 0;
            f16_seqs.k_data[0] = f16_seqs.k_data[1] = df16.k_buf.ptr;
            f16_seqs.v_data[0] = f16_seqs.v_data[1] = df16.v_buf.ptr;
            Buffer d_q2(size_t(2) * size_t(d_inner) * sizeof(float));
            Buffer d_ids2(size_t(2) * size_t(sel_cap) * sizeof(int32_t));
            Buffer d_cnt2(size_t(2) * sizeof(int32_t));
            Buffer d_out2(size_t(2) * size_t(d_inner) * sizeof(float));
            if (p::q4_qsa_a10_attend_seqs(d_q2.as<float>(), f16_seqs, d_ids2.as<int32_t>(), sel_cap,
                                          d_cnt2.as<int32_t>(), nullptr, nullptr, d_out2.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s)) {
                std::printf("FAIL a9_cow_seqs guard: F16 must return false when A10_FAST=0\n");
                ++bad;
            }
            p::Q4MetalKvSeqs both_seqs = f16_seqs;
            both_seqs.is_nvfp4 = 1;
            both_seqs.is_q8 = 1;
            if (p::q4_qsa_a10_attend_seqs(d_q2.as<float>(), both_seqs, d_ids2.as<int32_t>(), sel_cap,
                                          d_cnt2.as<int32_t>(), nullptr, nullptr, d_out2.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s)) {
                std::printf("FAIL a9_cow_seqs guard: is_nvfp4 && is_q8 must return false\n");
                ++bad;
            }
            p::Q4MetalKvSeqs neg_seqs = f16_seqs;
            neg_seqs.is_nvfp4 = 1;
            neg_seqs.pfx_len[1] = -4;
            if (p::q4_qsa_a10_attend_seqs(d_q2.as<float>(), neg_seqs, d_ids2.as<int32_t>(), sel_cap,
                                          d_cnt2.as<int32_t>(), nullptr, nullptr, d_out2.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s)) {
                std::printf("FAIL a9_cow_seqs guard: negative pfx_len must return false\n");
                ++bad;
            }
        }

        const int seq_rows_cases[] = {2, 4, 8};
        for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
            const bool is_nv4 = (kv_mode == 0);
            std::vector<HostKvPool> hpfx_pools, hsfx_pools;
            std::vector<std::unique_ptr<Buffer>> dpfx_k_nv4, dpfx_v_nv4, dsfx_k_nv4, dsfx_v_nv4;
            std::vector<std::unique_ptr<DevKvPool>> dpfx_q8, dsfx_q8;

            for (int i = 0; i < 2; ++i) {
                if (is_nv4) {
                    hpfx_pools.push_back(make_nvfp4_pool(pfx_cells, n_kv, rng, 0.9f - 0.15f * float(i)));
                    dpfx_k_nv4.push_back(std::make_unique<Buffer>(hpfx_pools.back().k_nvfp4.size()));
                    dpfx_k_nv4.back()->put(hpfx_pools.back().k_nvfp4.data(), hpfx_pools.back().k_nvfp4.size());
                    dpfx_v_nv4.push_back(std::make_unique<Buffer>(hpfx_pools.back().v_nvfp4.size()));
                    dpfx_v_nv4.back()->put(hpfx_pools.back().v_nvfp4.data(), hpfx_pools.back().v_nvfp4.size());
                } else {
                    hpfx_pools.push_back(make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f - 0.15f * float(i)));
                    dpfx_q8.push_back(std::make_unique<DevKvPool>(hpfx_pools.back()));
                }
            }
            for (int i = 0; i < 4; ++i) {
                if (is_nv4) {
                    hsfx_pools.push_back(make_nvfp4_pool(sfx_cells, n_kv, rng, 0.45f + 0.08f * float(i)));
                    dsfx_k_nv4.push_back(std::make_unique<Buffer>(hsfx_pools.back().k_nvfp4.size()));
                    dsfx_k_nv4.back()->put(hsfx_pools.back().k_nvfp4.data(), hsfx_pools.back().k_nvfp4.size());
                    dsfx_v_nv4.push_back(std::make_unique<Buffer>(hsfx_pools.back().v_nvfp4.size()));
                    dsfx_v_nv4.back()->put(hsfx_pools.back().v_nvfp4.data(), hsfx_pools.back().v_nvfp4.size());
                } else {
                    hsfx_pools.push_back(make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.45f + 0.08f * float(i)));
                    dsfx_q8.push_back(std::make_unique<DevKvPool>(hsfx_pools.back()));
                }
            }

            const int pfx_pat[8] = {0, 64, 128, 64, 0, 128, 64, 128};
            const int cnt_pat[8] = {37, 53, 19, 29, 0, 127, 7, 9};

            for (int rows : seq_rows_cases) {
                const size_t out_n = size_t(rows) * size_t(d_inner);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
                std::vector<float> ref_f32(out_n, 0.0f);

                p::Q4MetalKvSeqs seqs{};
                seqs.n_rows = rows;
                seqs.is_nvfp4 = is_nv4 ? 1 : 0;
                seqs.is_q8 = is_nv4 ? 0 : 1;

                for (int r = 0; r < rows; ++r) {
                    const int sidx = r % 4;
                    const int pl = pfx_pat[r];
                    const bool pfx_only_row = is_nv4 && (rows >= 4) && (r == 3) && (pl > 0);
                    seqs.pfx_len[r] = pl;
                    if (is_nv4) {
                        seqs.k_data[r] = pfx_only_row ? nullptr : dsfx_k_nv4[sidx]->ptr;
                        seqs.v_data[r] = pfx_only_row ? nullptr : dsfx_v_nv4[sidx]->ptr;
                        if (pl > 0) {
                            const int pi = r & 1;
                            seqs.pfx_k_data[r] = dpfx_k_nv4[pi]->ptr;
                            seqs.pfx_v_data[r] = dpfx_v_nv4[pi]->ptr;
                        }
                    } else {
                        seqs.k_data[r] = dsfx_q8[sidx]->k_buf.ptr;
                        seqs.k_scales[r] = dsfx_q8[sidx]->k_sc.ptr;
                        seqs.v_data[r] = dsfx_q8[sidx]->v_buf.ptr;
                        seqs.v_scales[r] = dsfx_q8[sidx]->v_sc.ptr;
                        if (pl > 0) {
                            const int pi = r & 1;
                            seqs.pfx_k_data[r] = dpfx_q8[pi]->k_buf.ptr;
                            seqs.pfx_k_scales[r] = dpfx_q8[pi]->k_sc.ptr;
                            seqs.pfx_v_data[r] = dpfx_q8[pi]->v_buf.ptr;
                            seqs.pfx_v_scales[r] = dpfx_q8[pi]->v_sc.ptr;
                        }
                    }

                    h_cnt[r] = cnt_pat[r];
                    int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    if (rows >= 4 && r == rows - 1) {
                        h_cnt[r] = 9;
                        for (int j = 0; j < 9; ++j) row_ids[j] = -1;
                    } else if (h_cnt[r] > 0) {
                        const int max_id = pfx_only_row ? (pl - 1) : (pl + sfx_cells - 1);
                        std::uniform_int_distribution<int> id_dist(0, max_id);
                        for (int j = 0; j < h_cnt[r]; ++j) {
                            row_ids[j] = (j % 13 == 6) ? -1 : id_dist(rng);
                        }
                        if (pl > 0 && !pfx_only_row && h_cnt[r] >= 6) {
                            row_ids[0] = 0;
                            row_ids[1] = pl - 1;
                            row_ids[2] = pl;
                            row_ids[3] = pl + 1;
                            row_ids[h_cnt[r] - 1] = pl;
                        }
                    }
                    const HostKvPool* hpfx_ptr = (pl > 0) ? &hpfx_pools[r & 1] : nullptr;
                    auto rr = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                     hpfx_ptr, hsfx_pools[sidx], pl,
                                                     row_ids, h_cnt[r], n_head, n_kv, scale);
                    std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), rr.data(), size_t(d_inner) * sizeof(float));
                }
                const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                Buffer d_q(h_q), d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                Buffer d_out_f32(out_n * sizeof(float));
                Buffer d_out_q8(q8_b);

                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                const bool ok_f32 = p::q4_qsa_a10_attend_seqs(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_f32.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
                const bool ok_q8 = p::q4_qsa_a10_attend_seqs(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
                ck(g::stream_synchronize(s));
                if (!ok_f32 || !ok_q8) {
                    std::printf("FAIL a9_cow_seqs launch (nv4=%d B=%d ok_f32=%d ok_q8=%d)\n",
                                int(is_nv4), rows, int(ok_f32), int(ok_q8));
                    ++bad;
                    continue;
                }
                auto got_f32 = d_out_f32.read<float>(out_n);
                auto got_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "a9_cow_seqs_f32(nv4=%d,B=%d)", int(is_nv4), rows);
                bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "a9_cow_seqs_q8(nv4=%d,B=%d)", int(is_nv4), rows);
                bad += check_rel(got_q8, ref_gated, 2.5e-2f, lbl);
            }
        }
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_nvfp4_fast_set_override(-1);
    p::metal_qsa_a9_cow_fast_set_override(-1);
    p::set_qsa_merge_gate_q8_for_test(-1);
    std::printf("a9_cow_fast_solo_and_seqs (0-ULP solo + multi-seq NVFP4/Q8): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::hw_topo().is_apple10;
    std::mt19937 rng(0x51A10u);

    int bad = 0;
    bad += test_policy_and_guards(s, is_a10);
    bad += test_pipeline_compile();
    bad += test_single_seq_parity(s, rng);
    bad += test_nvfp4_parity_and_guards(s, rng);
    bad += test_nvfp4_cow_fail_closed(s, rng);
    bad += test_nvfp4_256k_parity(s, rng, is_a10);
    bad += test_multi_seq_parity(s, rng);
    bad += test_multi_seq_cow_parity(s, rng, is_a10);
    bad += test_qsa_a10_solo_cow_parity(s, rng, is_a10);
    bad += test_qsa_a10_solo_nvfp4_cow_parity(s, rng, is_a10);
    bad += test_graph_capture_replay(s, rng);
    bad += test_shared_pfx_score(s, rng, is_a10);
    bad += test_nvfp4_mpp_parity(s, rng, is_a10);
    bad += test_a9_cow_fast_solo_and_seqs(s, rng);

    ck(g::stream_destroy(s));
    std::printf("poly_qsa_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
