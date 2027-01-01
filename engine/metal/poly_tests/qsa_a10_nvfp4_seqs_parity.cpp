// metal/poly_tests/qsa_a10_nvfp4_seqs_parity.cpp - Unit parity, policy/guard checks,
// and Metal Graph capture/replay for opt-in Apple10 0-TGSM 0-barrier multi-sequence
// NVFP4-G16 QSA split+merge attention (both 1-segment and 2-segment KV Copy-on-Write).
//
// Runs on ALL Macs (Apple9 M4 and Apple10):
//  - Verifies Default-OFF gate, hostile/invalid guard rejections, and non-Apple10 stay-OFF.
//  - Runs full raw SIMT GPU parity via metal_detail::qsa_a10_attend_seqs_nvfp4_raw against
//    both exact CPU FP32 reference and q4_attend_seqs_256_qsa_metal.
//  - On Apple10, additionally verifies the public q4_qsa_a10_attend_seqs gate matrix.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/qsa_a10.hpp"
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

namespace {

constexpr int kDim = 256;

constexpr const char* kNvfp4SeqsPipelines[] = {
    "q4_qsa_a10_attend_seqs_split_nvfp4_full4",
    "q4_qsa_a10_attend_seqs_split_nvfp4_gen",
    "q4_qsa_a10_attend_seqs_split_nvfp4_full4_fexp",
    "q4_qsa_a10_attend_seqs_split_nvfp4_full4_cow",
    "q4_qsa_a10_attend_seqs_split_nvfp4_gen_cow",
    "q4_qsa_a10_attend_seqs_split_nvfp4_full4_cow_fexp",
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

struct HostNvfp4Pool {
    int n_cells = 0;
    int n_kv = 0;
    size_t rb = 0;
    std::vector<uint8_t> k_nvfp4;
    std::vector<uint8_t> v_nvfp4;

    double get_k(int row, int kvh, int d) const {
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        const uint8_t* base = k_nvfp4.data() + size_t(row) * rb + size_t(kvh) * hb;
        const uint8_t byte = base[size_t(d >> 1)];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
        return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
    }

    double get_v(int row, int kvh, int d) const {
        const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
        const uint8_t* base = v_nvfp4.data() + size_t(row) * rb + size_t(kvh) * hb;
        const uint8_t byte = base[size_t(d >> 1)];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
        return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
    }
};

HostNvfp4Pool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng, float val_scale = 0.7f) {
    HostNvfp4Pool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    kv.rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    kv.k_nvfp4.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    kv.v_nvfp4.assign(size_t(n_cells) * kv.rb, uint8_t(0));
    std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
    std::vector<float> tmp(kDim, 0.0f);
    for (int r = 0; r < n_cells; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.k_nvfp4.data() + size_t(r) * kv.rb + size_t(h) * hb);
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.v_nvfp4.data() + size_t(r) * kv.rb + size_t(h) * hb);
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

struct DevNvfp4Pool {
    Buffer k_buf;
    Buffer v_buf;

    explicit DevNvfp4Pool(const HostNvfp4Pool& h)
        : k_buf(std::max<size_t>(64, h.k_nvfp4.size())),
          v_buf(std::max<size_t>(64, h.v_nvfp4.size())) {
        k_buf.put(h.k_nvfp4.data(), h.k_nvfp4.size());
        v_buf.put(h.v_nvfp4.data(), h.v_nvfp4.size());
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
        std::vector<double> scores(static_cast<size_t>(cnt), -std::numeric_limits<double>::infinity());
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
            double dot = 0.0;
            if (kv != nullptr) {
                for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv->get_k(row, kvh, d);
            }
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
            const HostNvfp4Pool* kv = in_pfx ? pfx : sfx;
            const double w = std::exp(scores[j] - mx);
            denom += w;
            if (kv != nullptr) {
                for (int d = 0; d < kDim; ++d) acc[d] += w * kv->get_v(row, kvh, d);
            }
        }
        const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* op = out.data() + size_t(h) * size_t(kDim);
        for (int d = 0; d < kDim; ++d) op[d] = float(acc[d] * inv);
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

int check_abs(const std::vector<float>& got, const std::vector<float>& ref,
              float max_abs_tol, const char* label, float* worst_seen = nullptr) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    }
    if (worst_seen) *worst_seen = std::max(*worst_seen, max_abs);
    if (nonfin > 0 || max_abs > max_abs_tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g (tol=%g)\n", label, nonfin, max_abs, max_abs_tol);
        return 1;
    }
    return 0;
}

int test_pipeline_compile() {
    int bad = 0;
    const auto& src = md::qsa_a10_source();
    for (const char* name : kNvfp4SeqsPipelines) {
        std::string err;
        auto* pipe = md::pipeline("poly_qsa_a10", src.c_str(), name, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", name, err.c_str());
            ++bad;
        }
    }
    if (!md::qsa_a10_nvfp4_seqs_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_seqs_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_seqs_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_seqs_fexp_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_seqs_cow_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_seqs_cow_fexp_ready() returned false\n");
        ++bad;
    }
    std::printf("pipeline_compile (%zu NVFP4 seqs kernels): %s\n",
                sizeof(kNvfp4SeqsPipelines) / sizeof(kNvfp4SeqsPipelines[0]), bad ? "FAIL" : "OK");
    return bad;
}

int test_policy_and_guards(g::Stream s, bool is_a10, std::mt19937& rng) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy/guard: %s\n", msg);
            ++bad;
        }
    };

    const int n_head = 16, n_kv = 2, rows = 4, sel_cap = 128;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(32) * size_t(n_head) * 32u * size_t(kDim + 2);

    HostNvfp4Pool hpfx = make_nvfp4_pool(64, n_kv, rng, 0.8f);
    HostNvfp4Pool hsfx = make_nvfp4_pool(64, n_kv, rng, 0.5f);
    DevNvfp4Pool dpfx(hpfx), dsfx(hsfx);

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
    Buffer d_part(part_floats * sizeof(float));

    p::Q4MetalKvSeqs valid_1seg{};
    valid_1seg.n_rows = rows;
    valid_1seg.is_nvfp4 = 1;
    for (int r = 0; r < rows; ++r) {
        valid_1seg.k_data[r] = dsfx.k_buf.ptr;
        valid_1seg.v_data[r] = dsfx.v_buf.ptr;
    }

    p::Q4MetalKvSeqs valid_cow{};
    valid_cow.n_rows = rows;
    valid_cow.is_nvfp4 = 1;
    for (int r = 0; r < rows; ++r) {
        valid_cow.k_data[r] = dsfx.k_buf.ptr;
        valid_cow.v_data[r] = dsfx.v_buf.ptr;
        valid_cow.pfx_len[r] = (r == 0) ? 0 : 32;
        if (valid_cow.pfx_len[r] > 0) {
            valid_cow.pfx_k_data[r] = dpfx.k_buf.ptr;
            valid_cow.pfx_v_data[r] = dpfx.v_buf.ptr;
        }
    }

    // 1. Default-OFF check
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_a10_nvfp4_seqs_set_override(-1);

    if (!std::getenv("STRATA_METAL_QSA_A10_NVFP4_SEQS")) {
        const bool expect_on = p::metal_qsa_a10_fast_enabled() &&
                               md::metal_tier_defaults_now().qsa_a10_nvfp4_seqs;
        expect(p::metal_qsa_a10_nvfp4_seqs_enabled() == expect_on,
               "QSA_A10_NVFP4_SEQS default must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_qsa_a10_nvfp4_seqs_enabled(), "QSA_A10_NVFP4_SEQS autotune=0 must roll back to OFF");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "public attend_seqs 1-seg NVFP4 must return false under autotune=0 rollback");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "public attend_seqs CoW NVFP4 must return false under autotune=0 rollback");
        md::set_metal_autotune_override_for_test(-1);
    }

    // 2. Raw launcher contract & format guards
    expect(!md::qsa_a10_attend_seqs_raw(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                        d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
           "qsa_a10_attend_seqs_raw must continue rejecting is_nvfp4 != 0");

    {
        p::Q4MetalKvSeqs non_nv4 = valid_1seg;
        non_nv4.is_nvfp4 = 0;
        expect(!md::qsa_a10_attend_seqs_nvfp4_raw(d_q.as<float>(), non_nv4, d_ids.as<int32_t>(), sel_cap,
                                                  d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                                  d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "nvfp4_raw must reject is_nvfp4 == 0");

        p::Q4MetalKvSeqs both_fmt = valid_1seg;
        both_fmt.is_q8 = 1;
        expect(!md::qsa_a10_attend_seqs_nvfp4_raw(d_q.as<float>(), both_fmt, d_ids.as<int32_t>(), sel_cap,
                                                  d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                                  d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "nvfp4_raw must reject mutually exclusive is_q8 && is_nvfp4");
    }

    // 3. Hostile / invalid guard rejections
    auto call_raw = [&](const p::Q4MetalKvSeqs& sq, int dim_arg = kDim, size_t pf = part_floats) {
        return md::qsa_a10_attend_seqs_nvfp4_raw(d_q.as<float>(), sq, d_ids.as<int32_t>(), sel_cap,
                                                 d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                                 d_part.as<float>(), pf, dim_arg, n_head, n_kv, scale, s);
    };

    expect(!call_raw(valid_1seg, 128), "guard: dim != 256 must return false");
    {
        p::Q4MetalKvSeqs sq = valid_1seg;
        sq.n_rows = 0;
        expect(!call_raw(sq), "guard: rows == 0 must return false");
        sq.n_rows = 33;
        expect(!call_raw(sq), "guard: rows > 32 must return false");
    }
    {
        p::Q4MetalKvSeqs sq = valid_1seg;
        sq.pfx_len[2] = -1;
        expect(!call_raw(sq), "guard: pfx_len < 0 must return false");
    }
    {
        p::Q4MetalKvSeqs sq = valid_cow;
        sq.pfx_k_data[1] = nullptr;
        expect(!call_raw(sq), "guard: null pfx_k_data with pfx_len > 0 must return false");
        sq = valid_cow;
        sq.pfx_v_data[1] = nullptr;
        expect(!call_raw(sq), "guard: null pfx_v_data with pfx_len > 0 must return false");
        sq = valid_cow;
        sq.k_data[1] = nullptr;
        expect(!call_raw(sq), "guard: half-null suffix (k_data=nullptr, v_data!=nullptr) with pfx_len > 0 must return false");
        sq = valid_cow;
        sq.v_data[1] = nullptr;
        expect(!call_raw(sq), "guard: half-null suffix (k_data!=nullptr, v_data=nullptr) with pfx_len > 0 must return false");
    }
    {
        p::Q4MetalKvSeqs sq = valid_1seg;
        sq.k_data[0] = nullptr;
        expect(!call_raw(sq), "guard: null k_data with pfx_len == 0 must return false");
        sq = valid_1seg;
        sq.v_data[0] = nullptr;
        expect(!call_raw(sq), "guard: null v_data with pfx_len == 0 must return false");
    }
    for (uintptr_t mis : {uintptr_t(1), uintptr_t(2)}) {
        p::Q4MetalKvSeqs sq = valid_1seg;
        sq.k_data[0] = static_cast<uint8_t*>(dsfx.k_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned 1-seg k_data must return false");
        sq = valid_1seg;
        sq.v_data[0] = static_cast<uint8_t*>(dsfx.v_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned 1-seg v_data must return false");

        sq = valid_cow;
        sq.pfx_k_data[1] = static_cast<const uint8_t*>(dpfx.k_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned pfx_k_data must return false");
        sq = valid_cow;
        sq.pfx_v_data[1] = static_cast<const uint8_t*>(dpfx.v_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned pfx_v_data must return false");

        sq = valid_cow;
        sq.k_data[1] = static_cast<uint8_t*>(dsfx.k_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned non-null suffix k_data with pfx_len > 0 must return false");
        sq = valid_cow;
        sq.v_data[1] = static_cast<uint8_t*>(dsfx.v_buf.ptr) + mis;
        expect(!call_raw(sq), "guard: misaligned non-null suffix v_data with pfx_len > 0 must return false");
    }
    {
        const size_t per_split = size_t(rows) * size_t(n_head) * size_t(kDim + 2);
        expect(!call_raw(valid_1seg, kDim, per_split - 1u), "guard: part_floats < per_split must return false");
    }

    // Verify scale pointers are completely ignored (never dereferenced or validated) for NVFP4.
    {
        p::Q4MetalKvSeqs sq = valid_cow;
        void* bogus = reinterpret_cast<void*>(uintptr_t(0x1));
        for (int r = 0; r < rows; ++r) {
            sq.k_scales[r] = bogus;
            sq.v_scales[r] = bogus;
            sq.pfx_k_scales[r] = bogus;
            sq.pfx_v_scales[r] = bogus;
        }
        expect(call_raw(sq), "NVFP4 must ignore k_scales/v_scales/pfx_k_scales/pfx_v_scales");
        ck(g::stream_synchronize(s));
    }

    // 4. Non-Apple10 stay-OFF vs Apple10 public gate matrix
    if (!is_a10) {
        md::set_metal_m3_ops_opt_for_test(0);
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        expect(!p::metal_qsa_a10_nvfp4_seqs_enabled(), "non-Apple10: nvfp4_seqs must stay OFF even with overrides");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "non-Apple10: public attend_seqs must return false for 1-seg NVFP4");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "non-Apple10: public attend_seqs must return false for CoW NVFP4");
        md::set_metal_m3_ops_opt_for_test(-1);
        std::printf("non-Apple10 gate stay-OFF verified (SKIP Apple10 public-gate launch; running raw SIMT GPU parity)\n");
    } else {
        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        expect(!p::metal_qsa_a10_nvfp4_seqs_enabled(), "Apple10: fast=0 must disable nvfp4_seqs");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "Apple10: fast=0 blocks public attend_seqs NVFP4");

        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_nvfp4_seqs_set_override(0);
        expect(!p::metal_qsa_a10_nvfp4_seqs_enabled(), "Apple10: nvfp4_seqs=0 must disable");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "Apple10: nvfp4_seqs=0 blocks public attend_seqs NVFP4");

        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
        p::metal_qsa_a10_cow_set_override(0);
        expect(p::metal_qsa_a10_nvfp4_seqs_enabled(), "Apple10: fast=1+nvfp4_seqs=1 enables");
        expect(p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_1seg, d_ids.as<int32_t>(), sel_cap,
                                         d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "Apple10: fast=1+nvfp4_seqs=1 launches 1-seg NVFP4");
        expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                          d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                          d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "Apple10: cow=0 blocks 2-seg CoW NVFP4");

        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::q4_qsa_a10_warm_pipelines();
        expect(p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                         d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "Apple10: fast=1+nvfp4_seqs=1+cow=1 launches 2-seg CoW NVFP4");
        ck(g::stream_synchronize(s));

        g::metal::set_optimize(false);
        expect(!p::metal_qsa_a10_nvfp4_seqs_enabled(), "Apple10: optimize=false disables nvfp4_seqs");
        g::metal::set_optimize(true);
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_a10_nvfp4_seqs_set_override(-1);

    std::printf("policy_and_guards: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_seqs_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 520;
    const int pfx_cells = 192;
    const int sfx_cells = 384;
    const size_t part_floats = size_t(32) * size_t(16) * 32u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    struct GeomCase {
        int n_head;
        int n_kv;
        const char* tag;
    };
    const GeomCase geoms[] = {
        {16, 2, "full4_G8"},
        {6, 2, "gen_G3"},
    };
    const int row_cases[] = {1, 4, 16, 32};
    const int sel_cnt_cases[] = {1, 7, 15, 16, 65, 66, 259, 513};

    float worst_f32_exact = 0.0f;
    float worst_f32_fexp = 0.0f;
    float worst_f32_vs_base = 0.0f;
    float worst_xh = 0.0f;
    float worst_q8 = 0.0f;

    for (const GeomCase& gc : geoms) {
        const int n_head = gc.n_head;
        const int n_kv = gc.n_kv;
        const int d_inner = n_head * kDim;

        // 2 shared prefix pools + 4 distinct suffix pools
        HostNvfp4Pool hpfx0 = make_nvfp4_pool(pfx_cells, n_kv, rng, 0.85f);
        HostNvfp4Pool hpfx1 = make_nvfp4_pool(pfx_cells, n_kv, rng, 0.70f);
        DevNvfp4Pool dpfx0(hpfx0), dpfx1(hpfx1);

        std::vector<HostNvfp4Pool> hsfx;
        std::vector<std::unique_ptr<DevNvfp4Pool>> dsfx;
        for (int p_idx = 0; p_idx < 4; ++p_idx) {
            hsfx.push_back(make_nvfp4_pool(sfx_cells, n_kv, rng, 0.45f + 0.1f * float(p_idx)));
            dsfx.push_back(std::make_unique<DevNvfp4Pool>(hsfx.back()));
        }

        for (int cow_mode = 0; cow_mode < 2; ++cow_mode) {
            const bool is_cow = (cow_mode != 0);

            for (int rows : row_cases) {
                // For rows == 1, iterate across all remainder sel_counts; for larger rows, spread them across rows.
                const int n_passes = (rows == 1) ? int(sizeof(sel_cnt_cases) / sizeof(sel_cnt_cases[0])) : 1;
                for (int pass = 0; pass < n_passes; ++pass) {
                    const size_t out_n = size_t(rows) * size_t(d_inner);
                    const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                    std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                    std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                    std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                    std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
                    // Compacted valid-only IDs for q4_attend_seqs_256_qsa_metal baseline
                    // (which assumes non-negative sel_ids, whereas qsa_a10 skips < 0 sentinels).
                    std::vector<int32_t> h_cnt_base(static_cast<size_t>(rows), 0);
                    std::vector<int32_t> h_ids_base(size_t(rows) * size_t(sel_cap), 0);

                    p::Q4MetalKvSeqs seqs{};
                    seqs.n_rows = rows;
                    seqs.is_nvfp4 = 1;

                    std::vector<float> ref_f32(out_n, 0.0f);
                    int max_sel_base = 1;

                    for (int r = 0; r < rows; ++r) {
                        const int sidx = r % 4;
                        const HostNvfp4Pool* row_pfx = nullptr;
                        const HostNvfp4Pool* row_sfx = &hsfx[sidx];
                        int pl = 0;
                        bool prefix_only_null_sfx = false;

                        if (is_cow) {
                            if (rows == 1) {
                                // Alternate full 2-seg and prefix-only null-suffix across passes.
                                pl = (pass % 2 == 0) ? 96 : 128;
                                prefix_only_null_sfx = (pass == 1 || pass == 4);
                                row_pfx = (pass % 2 == 0) ? &hpfx0 : &hpfx1;
                                seqs.pfx_k_data[r] = (pass % 2 == 0) ? dpfx0.k_buf.ptr : dpfx1.k_buf.ptr;
                                seqs.pfx_v_data[r] = (pass % 2 == 0) ? dpfx0.v_buf.ptr : dpfx1.v_buf.ptr;
                            } else {
                                // Heterogeneous pfx_len across rows:
                                // r % 4 == 0: pfx_len == 0 (1-seg row inside CoW batch!)
                                // r % 4 == 1: pfx_len == 64 + mixed suffix
                                // r % 4 == 2: pfx_len == 128, prefix-only with k_data == nullptr, v_data == nullptr!
                                // r % 4 == 3: pfx_len == 192 + mixed suffix
                                const int mod = r % 4;
                                if (mod == 0) {
                                    pl = 0;
                                } else if (mod == 1) {
                                    pl = 64;
                                    row_pfx = &hpfx0;
                                    seqs.pfx_k_data[r] = dpfx0.k_buf.ptr;
                                    seqs.pfx_v_data[r] = dpfx0.v_buf.ptr;
                                } else if (mod == 2) {
                                    pl = 128;
                                    prefix_only_null_sfx = true;
                                    row_pfx = &hpfx1;
                                    seqs.pfx_k_data[r] = dpfx1.k_buf.ptr;
                                    seqs.pfx_v_data[r] = dpfx1.v_buf.ptr;
                                } else {
                                    pl = 192;
                                    row_pfx = &hpfx0;
                                    seqs.pfx_k_data[r] = dpfx0.k_buf.ptr;
                                    seqs.pfx_v_data[r] = dpfx0.v_buf.ptr;
                                }
                            }
                        }

                        seqs.pfx_len[r] = pl;
                        if (prefix_only_null_sfx) {
                            seqs.k_data[r] = nullptr;
                            seqs.v_data[r] = nullptr;
                            row_sfx = nullptr;
                        } else {
                            seqs.k_data[r] = dsfx[sidx]->k_buf.ptr;
                            seqs.v_data[r] = dsfx[sidx]->v_buf.ptr;
                        }

                        int cnt = (rows == 1) ? sel_cnt_cases[pass]
                                              : sel_cnt_cases[(r + cow_mode) % 8];
                        if (rows >= 4 && r == rows - 1) {
                            // Dedicated all-negative-sentinel row (must output exact 0.0f).
                            cnt = 15;
                        } else if (rows >= 16 && r == rows - 2) {
                            // Dedicated zero-count row (must output exact 0.0f).
                            cnt = 0;
                        }
                        h_cnt[r] = cnt;

                        int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
                        if (rows >= 4 && r == rows - 1) {
                            for (int j = 0; j < cnt; ++j) row_ids[j] = -1;
                        } else if (cnt > 0) {
                            const int max_cell = prefix_only_null_sfx ? (pl - 1) : (pl + sfx_cells - 1);
                            std::uniform_int_distribution<int> id_dist(0, max_cell);
                            for (int j = 0; j < cnt; ++j) row_ids[j] = id_dist(rng);

                            // Pin cell 0 (edge-case UE4M3 scales) and exact CoW boundary cells.
                            row_ids[0] = 0;
                            if (pl > 0 && cnt >= 2) row_ids[1] = pl - 1;
                            if (pl > 0 && !prefix_only_null_sfx && cnt >= 3) row_ids[2] = pl;
                            if (pl > 0 && !prefix_only_null_sfx && cnt >= 4) row_ids[3] = pl + sfx_cells - 1;

                            // Inject negative sentinels: aligned 4-slot skip block [4..7], single mid, and tail.
                            if (cnt >= 15) {
                                row_ids[4] = -1;
                                row_ids[5] = -1;
                                row_ids[6] = -1;
                                row_ids[7] = -1;
                                row_ids[9] = -1;
                                row_ids[cnt - 1] = -1;
                            }
                        }

                        int32_t* base_row_ids = h_ids_base.data() + size_t(r) * size_t(sel_cap);
                        int bcnt = 0;
                        for (int j = 0; j < cnt; ++j) {
                            if (row_ids[j] >= 0) base_row_ids[bcnt++] = row_ids[j];
                        }
                        h_cnt_base[r] = bcnt;
                        max_sel_base = std::max(max_sel_base, bcnt);

                        auto r1 = cpu_ref_attend_nvfp4_row(
                            h_q.data() + size_t(r) * size_t(d_inner),
                            row_pfx, row_sfx, pl, row_ids, cnt, n_head, n_kv, scale);
                        std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner),
                                    r1.data(), size_t(d_inner) * sizeof(float));
                    }

                    const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                    Buffer d_q(h_q), d_qg(h_qg);
                    Buffer d_ids(h_ids.size() * sizeof(int32_t));
                    d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                    Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                    d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                    Buffer d_ids_base(h_ids_base.size() * sizeof(int32_t));
                    d_ids_base.put(h_ids_base.data(), h_ids_base.size() * sizeof(int32_t));
                    Buffer d_cnt_base(h_cnt_base.size() * sizeof(int32_t));
                    d_cnt_base.put(h_cnt_base.data(), h_cnt_base.size() * sizeof(int32_t));

                    Buffer d_out_f32(out_n * sizeof(float));
                    Buffer d_out_xh(out_n * sizeof(uint16_t));
                    Buffer d_out_q8(q8_b);

                    // Reference GPU baseline via q4_attend_seqs_256_qsa_metal (ungated f32, gated f32, gated q8_1).
                    Buffer d_base_f32(out_n * sizeof(float));
                    Buffer d_base_gated(out_n * sizeof(float));
                    Buffer d_base_q8(q8_b);
                    ck(g::memset_device(d_base_f32.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::memset_device(d_base_gated.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::memset_device(d_base_q8.ptr, 0xFF, q8_b));
                    const bool b1 = p::q4_attend_seqs_256_qsa_metal(
                        d_q.as<float>(), seqs, d_ids_base.as<int32_t>(), sel_cap, d_cnt_base.as<int32_t>(),
                        max_sel_base, d_base_f32.as<float>(), nullptr, nullptr, n_head, n_kv, scale, s);
                    const bool b2 = p::q4_attend_seqs_256_qsa_metal(
                        d_q.as<float>(), seqs, d_ids_base.as<int32_t>(), sel_cap, d_cnt_base.as<int32_t>(),
                        max_sel_base, d_base_gated.as<float>(), d_qg.as<float>(), nullptr, n_head, n_kv, scale, s);
                    const bool b3 = p::q4_attend_seqs_256_qsa_metal(
                        d_q.as<float>(), seqs, d_ids_base.as<int32_t>(), sel_cap, d_cnt_base.as<int32_t>(),
                        max_sel_base, nullptr, d_qg.as<float>(), d_base_q8.ptr, n_head, n_kv, scale, s);
                    if (!b1 || !b2 || !b3) {
                        std::printf("FAIL baseline q4_attend_seqs_256_qsa_metal (%s cow=%d B=%d pass=%d)\n",
                                    gc.tag, cow_mode, rows, pass);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto base_f32 = d_base_f32.read<float>(out_n);
                    auto base_gated = d_base_gated.read<float>(out_n);
                    auto base_q8 = decode_q8_1_rows(d_base_q8.read<uint8_t>(q8_b), rows, d_inner);

                    struct Cfg {
                        bool fexp;
                        int merge_v2;
                        int boost;
                    };
                    const Cfg cfgs[] = {
                        {false, 0, 0},
                        {false, 1, 0},
                        {true, 0, 0},
                        {true, 1, (rows <= 16 ? 16 : 0)},
                    };

                    for (const Cfg& cfg : cfgs) {
                        ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                        ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                        ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));

                        const bool ok1 = md::qsa_a10_attend_seqs_nvfp4_raw(
                            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                            nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
                        const bool ok2 = md::qsa_a10_attend_seqs_nvfp4_raw(
                            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                            d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
                        const bool ok3 = md::qsa_a10_attend_seqs_nvfp4_raw(
                            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                            d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
                        if (!ok1 || !ok2 || !ok3) {
                            std::printf("FAIL nvfp4_seqs launch (%s cow=%d B=%d pass=%d fexp=%d mv2=%d)\n",
                                        gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));

                        auto got_f32 = d_out_f32.read<float>(out_n);
                        auto got_xh_u16 = d_out_xh.read<uint16_t>(out_n);
                        std::vector<float> got_xh(out_n);
                        for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                        auto got_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

                        const bool fexp_active = cfg.fexp && ((n_head / n_kv) % 4 == 0);
                        const float f32_tol = fexp_active ? 5e-3f : 1e-4f;
                        char lbl[160];
                        std::snprintf(lbl, sizeof lbl, "f32_cpu(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_f32, ref_f32, f32_tol, lbl,
                                         fexp_active ? &worst_f32_fexp : &worst_f32_exact);

                        std::snprintf(lbl, sizeof lbl, "f32_vs_base(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_f32, base_f32, 5e-3f, lbl, &worst_f32_vs_base);

                        std::snprintf(lbl, sizeof lbl, "xh_cpu(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_xh, ref_gated, 5e-3f, lbl, &worst_xh);

                        std::snprintf(lbl, sizeof lbl, "xh_vs_base(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_xh, base_gated, 5e-3f, lbl, &worst_xh);

                        std::snprintf(lbl, sizeof lbl, "q8_cpu(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_q8, ref_gated, 2e-2f, lbl, &worst_q8);

                        std::snprintf(lbl, sizeof lbl, "q8_vs_base(%s,cow=%d,B=%d,p=%d,fexp=%d,mv2=%d)",
                                      gc.tag, cow_mode, rows, pass, int(cfg.fexp), cfg.merge_v2);
                        bad += check_abs(got_q8, base_q8, 2e-2f, lbl, &worst_q8);

                        // Verify exact 0.0f on dedicated all-negative-sentinel row and zero-count row.
                        if (rows >= 4) {
                            const size_t r0 = size_t(rows - 1) * size_t(d_inner);
                            for (size_t i = 0; i < size_t(d_inner); ++i) {
                                if (got_f32[r0 + i] != 0.0f || got_xh[r0 + i] != 0.0f || got_q8[r0 + i] != 0.0f) {
                                    std::printf("FAIL all-neg row not zero (%s cow=%d B=%d idx=%zu)\n",
                                                gc.tag, cow_mode, rows, i);
                                    ++bad;
                                    break;
                                }
                            }
                        }
                        if (rows >= 16) {
                            const size_t r0 = size_t(rows - 2) * size_t(d_inner);
                            for (size_t i = 0; i < size_t(d_inner); ++i) {
                                if (got_f32[r0 + i] != 0.0f || got_xh[r0 + i] != 0.0f || got_q8[r0 + i] != 0.0f) {
                                    std::printf("FAIL zero-cnt row not zero (%s cow=%d B=%d idx=%zu)\n",
                                                gc.tag, cow_mode, rows, i);
                                    ++bad;
                                    break;
                                }
                            }
                        }

                        // Fused dual-output check (out_xh + out_f32 and q8_out + out_f32) on representative rows.
                        if (!cfg.fexp && cfg.merge_v2 == 0 && (rows == 4 || rows == 32)) {
                            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                            ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                            bool d1 = md::qsa_a10_attend_seqs_nvfp4_raw(
                                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), d_out_xh.ptr, d_out_f32.as<float>(), nullptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, false, 0, 0);
                            ck(g::stream_synchronize(s));
                            if (!d1) {
                                std::printf("FAIL fused xh+f32 launch\n");
                                ++bad;
                            } else {
                                auto ff = d_out_f32.read<float>(out_n);
                                auto fxh_u16 = d_out_xh.read<uint16_t>(out_n);
                                std::vector<float> fxh(out_n);
                                for (size_t i = 0; i < out_n; ++i) fxh[i] = ggml_fp16_to_fp32(fxh_u16[i]);
                                std::snprintf(lbl, sizeof lbl, "fused_xh_f32(%s,cow=%d,B=%d)", gc.tag, cow_mode, rows);
                                bad += check_abs(ff, ref_f32, 1e-4f, lbl, &worst_f32_exact);
                                bad += check_abs(fxh, ref_gated, 5e-3f, lbl, &worst_xh);
                            }

                            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                            ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                            bool d2 = md::qsa_a10_attend_seqs_nvfp4_raw(
                                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), nullptr, d_out_f32.as<float>(), d_out_q8.ptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, false, 1, 0);
                            ck(g::stream_synchronize(s));
                            if (!d2) {
                                std::printf("FAIL fused q8+f32 launch\n");
                                ++bad;
                            } else {
                                auto ff = d_out_f32.read<float>(out_n);
                                auto fq = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                                std::snprintf(lbl, sizeof lbl, "fused_q8_f32(%s,cow=%d,B=%d)", gc.tag, cow_mode, rows);
                                bad += check_abs(ff, ref_f32, 1e-4f, lbl, &worst_f32_exact);
                                bad += check_abs(fq, ref_gated, 2e-2f, lbl, &worst_q8);
                            }
                        }
                    }

                    // On Apple10, also verify public q4_qsa_a10_attend_seqs end-to-end parity for both 1-seg & CoW.
                    if (is_a10 && rows == 4 && pass == 0) {
                        p::metal_qsa_a10_fast_set_override(1);
                        p::metal_qsa_a10_nvfp4_seqs_set_override(1);
                        p::metal_qsa_a10_cow_set_override(is_cow ? 1 : 0);
                        p::metal_qsa_a10_fexp_set_override(0);
                        p::metal_qsa_a10_merge_v2_set_override(1);
                        ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                        const bool pub_ok = p::q4_qsa_a10_attend_seqs(
                            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                            nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, scale, s);
                        ck(g::stream_synchronize(s));
                        p::metal_qsa_a10_fast_set_override(-1);
                        p::metal_qsa_a10_nvfp4_seqs_set_override(-1);
                        p::metal_qsa_a10_cow_set_override(-1);
                        p::metal_qsa_a10_fexp_set_override(-1);
                        p::metal_qsa_a10_merge_v2_set_override(-1);
                        if (!pub_ok) {
                            std::printf("FAIL public attend_seqs Apple10 (%s cow=%d)\n", gc.tag, cow_mode);
                            ++bad;
                        } else {
                            auto gp = d_out_f32.read<float>(out_n);
                            char lbl[96];
                            std::snprintf(lbl, sizeof lbl, "public_a10(%s,cow=%d)", gc.tag, cow_mode);
                            bad += check_abs(gp, ref_f32, 1e-4f, lbl, &worst_f32_exact);
                        }
                    }
                }
            }
        }
    }

    // Metal Graph (ICB) capture + 3x mutated replay for 2-segment NVFP4 CoW (heterogeneous + null suffix row).
    {
        const int n_head = 16, n_kv = 2, rows = 4;
        const int d_inner = n_head * kDim;
        HostNvfp4Pool hpfx0 = make_nvfp4_pool(pfx_cells, n_kv, rng, 0.9f);
        HostNvfp4Pool hpfx1 = make_nvfp4_pool(pfx_cells, n_kv, rng, 0.7f);
        DevNvfp4Pool dpfx0(hpfx0), dpfx1(hpfx1);
        std::vector<HostNvfp4Pool> hsfx;
        std::vector<std::unique_ptr<DevNvfp4Pool>> dsfx;
        for (int r = 0; r < rows; ++r) {
            hsfx.push_back(make_nvfp4_pool(sfx_cells, n_kv, rng, 0.5f));
            dsfx.push_back(std::make_unique<DevNvfp4Pool>(hsfx.back()));
        }

        const int pfx_lens[4] = {0, 64, 128, 192};
        const HostNvfp4Pool* hpfx_ptrs[4] = {nullptr, &hpfx0, &hpfx1, &hpfx0};
        const HostNvfp4Pool* hsfx_ptrs[4] = {&hsfx[0], &hsfx[1], nullptr, &hsfx[3]};

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = rows;
        seqs.is_nvfp4 = 1;
        for (int r = 0; r < rows; ++r) {
            seqs.k_data[r] = (r == 2) ? nullptr : dsfx[r]->k_buf.ptr;
            seqs.v_data[r] = (r == 2) ? nullptr : dsfx[r]->v_buf.ptr;
            seqs.pfx_len[r] = pfx_lens[r];
            if (pfx_lens[r] > 0) {
                seqs.pfx_k_data[r] = (r == 2) ? dpfx1.k_buf.ptr : dpfx0.k_buf.ptr;
                seqs.pfx_v_data[r] = (r == 2) ? dpfx1.v_buf.ptr : dpfx0.v_buf.ptr;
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
        const bool launched = md::qsa_a10_attend_seqs_nvfp4_raw(
            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, nullptr, d_out.as<float>(), nullptr, d_part.as<float>(), part_floats,
            kDim, n_head, n_kv, scale, s, /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/16);
        ck(g::end_capture(s, &graph));
        if (!launched || !graph) {
            std::printf("FAIL nvfp4_cow graph_replay: capture failed\n");
            ++bad;
        } else {
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            const int cnt_iters[3][4] = {{0, 17, 65, 513}, {129, 0, 7, 259}, {3, 131, 15, 1}};
            for (int it = 0; it < 3; ++it) {
                h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
                d_q.put(h_q.data(), h_q.size() * sizeof(float));
                std::vector<float> ref(size_t(rows) * size_t(d_inner), 0.0f);
                for (int r = 0; r < rows; ++r) {
                    h_cnt[r] = cnt_iters[it][r];
                    const int pl = pfx_lens[r];
                    const int max_cell = (hsfx_ptrs[r] == nullptr) ? (pl - 1) : (pl + sfx_cells - 1);
                    int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    std::uniform_int_distribution<int> id_dist(0, max_cell);
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        row_ids[j] = (j % 17 == 5) ? -1 : id_dist(rng);
                    }
                    if (pl > 0 && h_cnt[r] >= 4) {
                        row_ids[0] = 0;
                        row_ids[1] = pl - 1;
                        if (hsfx_ptrs[r] != nullptr) {
                            row_ids[2] = pl;
                            row_ids[3] = pl + 1;
                        }
                    }
                    auto r1 = cpu_ref_attend_nvfp4_row(
                        h_q.data() + size_t(r) * size_t(d_inner),
                        hpfx_ptrs[r], hsfx_ptrs[r], pl, row_ids, h_cnt[r], n_head, n_kv, scale);
                    std::memcpy(ref.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
                }
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                auto got = d_out.read<float>(size_t(rows) * size_t(d_inner));
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "nvfp4_cow_graph_replay_iter%d", it);
                bad += check_abs(got, ref, 5e-3f, lbl, &worst_f32_fexp);
            }
            ck(g::graph_exec_destroy(exec));
        }
    }

    std::printf("nvfp4_seqs_parity (1-seg+CoW+full4+gen+fexp+mv2+graph): %s "
                "(worst_f32_exact=%g worst_f32_fexp=%g worst_vs_base=%g worst_xh=%g worst_q8=%g)\n",
                bad ? "FAIL" : "OK", worst_f32_exact, worst_f32_fexp, worst_f32_vs_base, worst_xh, worst_q8);
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const auto& topo = md::hw_topo();
    std::printf("qsa_a10_nvfp4_seqs_parity: gpu=%s gen=%d cores=%d is_apple10=%d\n",
                topo.device_name.c_str(), topo.gpu_gen, topo.gpu_cores, int(topo.is_apple10));

    std::mt19937 rng(0x5A17BEEFu);
    int bad = 0;
    bad += test_pipeline_compile();
    bad += test_policy_and_guards(s, topo.is_apple10, rng);
    bad += test_nvfp4_seqs_parity(s, rng, topo.is_apple10);

    ck(g::stream_destroy(s));
    std::printf("qsa_a10_nvfp4_seqs_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
