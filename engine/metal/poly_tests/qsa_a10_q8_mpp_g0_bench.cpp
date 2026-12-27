// metal/poly_tests/qsa_a10_q8_mpp_g0_bench.cpp - Stage 1 (Gate 0 Probe) parity suite
// and cold-pool (>= 4x SLC flush) 10-layer performance matrix for Apple10 Metal 4
// matmul2d FP16 MPP multi-sequence Q8_0 QSA decode attention (qsa_a10_q8_mpp).
//
// Usage:
//   poly_qsa_a10_q8_mpp_g0_bench               (runs parity only; fast CTest default)
//   poly_qsa_a10_q8_mpp_g0_bench --parity-only (runs parity only)
//   poly_qsa_a10_q8_mpp_g0_bench --bench-only  (runs cold-pool bench only)
//   poly_qsa_a10_q8_mpp_g0_bench --bench       (runs BOTH parity and full cold-pool bench)
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "../src/poly/qsa_a10_nvfp4_mpp.hpp"
#include "../src/poly/qsa_a10_q8_mpp.hpp"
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
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 256;
constexpr size_t kQwen4ScoreFloats = 2179584u;  // 8.31 MiB production Qwen4::score_floats_
constexpr size_t kSlcFlushBytes = size_t(1) << 30;  // 1.0 GiB (>= 4x SLC flush)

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

int check_rel(const std::vector<float>& got, const std::vector<float>& ref,
              float tol, const char* label, int* nonfin_out = nullptr) {
    const ErrStats es = compute_err(got, ref);
    if (nonfin_out && es.nonfin > 0) *nonfin_out += es.nonfin;
    if (es.nonfin != 0 || es.rel > tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g (tol=%g)\n",
                    label, es.nonfin, es.max_abs, es.rel, tol);
        return 1;
    }
    return 0;
}

void quantize_q8_0_head(const float* src, int8_t* dst_codes, uint16_t* dst_scales) {
    for (int sb = 0; sb < 8; ++sb) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(src[sb * 32 + i]));
        }
        const uint16_t sc_h = ggml_fp32_to_fp16(amax / 127.0f);
        const float sc_f = ggml_fp16_to_fp32(sc_h);
        dst_scales[sb] = sc_h;
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float q = std::round(src[sb * 32 + i] * inv);
            dst_codes[sb * 32 + i] = int8_t(std::clamp(int(q), -127, 127));
        }
    }
}

struct HostQ8KvPool {
    int n_cells = 0;
    int n_kv = 0;
    size_t k_cs = 0;
    size_t v_cs = 0;
    std::vector<int8_t> k_codes;
    std::vector<uint16_t> k_scales;
    std::vector<int8_t> v_codes;
    std::vector<uint16_t> v_scales;

    double get_k(int row, int kvh, int d) const {
        const size_t k_ss = k_cs >> 5;
        const int8_t c = k_codes[size_t(row) * k_cs + size_t(kvh * kDim + d)];
        const float sc = ggml_fp16_to_fp32(k_scales[size_t(row) * k_ss + size_t(kvh * 8 + (d >> 5))]);
        return double(c) * double(sc);
    }

    double get_v(int row, int kvh, int d) const {
        const size_t v_ss = v_cs >> 5;
        const int8_t c = v_codes[size_t(row) * v_cs + size_t(kvh * kDim + d)];
        const float sc = ggml_fp16_to_fp32(v_scales[size_t(row) * v_ss + size_t(kvh * 8 + (d >> 5))]);
        return double(c) * double(sc);
    }
};

HostQ8KvPool make_q8_pool(int n_cells, int n_kv, std::mt19937& rng, float val_scale = 0.7f) {
    HostQ8KvPool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    kv.k_cs = size_t(n_kv) * size_t(kDim);
    kv.v_cs = size_t(n_kv) * size_t(kDim);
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
    return kv;
}

struct DevQ8KvPool {
    Buffer k_buf;
    Buffer k_sc;
    Buffer v_buf;
    Buffer v_sc;

    explicit DevQ8KvPool(const HostQ8KvPool& h)
        : k_buf(std::max<size_t>(64, h.k_codes.size())),
          k_sc(std::max<size_t>(64, h.k_scales.size() * sizeof(uint16_t))),
          v_buf(std::max<size_t>(64, h.v_codes.size())),
          v_sc(std::max<size_t>(64, h.v_scales.size() * sizeof(uint16_t))) {
        k_buf.put(h.k_codes.data(), h.k_codes.size());
        k_sc.put(h.k_scales.data(), h.k_scales.size() * sizeof(uint16_t));
        v_buf.put(h.v_codes.data(), h.v_codes.size());
        v_sc.put(h.v_scales.data(), h.v_scales.size() * sizeof(uint16_t));
    }
};

struct HostNvfp4Pool {
    int n_cells = 0;
    int n_kv = 0;
    size_t rb = 0;
    std::vector<uint8_t> k_data;
    std::vector<uint8_t> v_data;
};

HostNvfp4Pool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng, float val_scale = 0.7f) {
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
    return kv;
}

// Exact FP64 CPU reference supporting 1-seg, 2-seg CoW, and null-suffix prefix-only CoW (sfx == nullptr).
std::vector<float> cpu_ref_attend_q8_row(const float* q_row,
                                         const HostQ8KvPool* pfx, const HostQ8KvPool* sfx,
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
            const HostQ8KvPool* kv = in_pfx ? pfx : sfx;
            double dot = 0.0;
            if (kv != nullptr) {
                for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv->get_k(row, kvh, d);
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
            const HostQ8KvPool* kv = in_pfx ? pfx : sfx;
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
                out[base + size_t(d)] = att[base + size_t(d)] * sigmoidf_ref(qg[gbase + size_t(d)]);
            }
        }
    }
    return out;
}

std::vector<md::QsaA10Q8SeqsGroupDesc> build_q8_groups(const std::vector<md::QsaA10Q8SeqsDevDesc>& hd) {
    std::vector<md::QsaA10Q8SeqsGroupDesc> gs;
    const int n = int(hd.size());
    for (int r = 0; r < n; ) {
        const auto& d0 = hd[size_t(r)];
        int qt = 1;
        if (r + 1 < n) {
            const auto& d1 = hd[size_t(r + 1)];
            if (d1.k_data == d0.k_data && d1.k_scales == d0.k_scales &&
                d1.v_data == d0.v_data && d1.v_scales == d0.v_scales &&
                d1.pfx_k_data == d0.pfx_k_data && d1.pfx_k_scales == d0.pfx_k_scales &&
                d1.pfx_v_data == d0.pfx_v_data && d1.pfx_v_scales == d0.pfx_v_scales &&
                d1.pfx_len == d0.pfx_len) {
                qt = 2;
            }
        }
        md::QsaA10Q8SeqsGroupDesc g{};
        g.k_data       = d0.k_data;
        g.k_scales     = d0.k_scales;
        g.v_data       = d0.v_data;
        g.v_scales     = d0.v_scales;
        g.pfx_k_data   = d0.pfx_len > 0 ? d0.pfx_k_data   : nullptr;
        g.pfx_k_scales = d0.pfx_len > 0 ? d0.pfx_k_scales : nullptr;
        g.pfx_v_data   = d0.pfx_len > 0 ? d0.pfx_v_data   : nullptr;
        g.pfx_v_scales = d0.pfx_len > 0 ? d0.pfx_v_scales : nullptr;
        g.pfx_len      = d0.pfx_len;
        g.row0         = r;
        g.qt           = qt;
        g.pad          = 0;
        gs.push_back(g);
        r += qt;
    }
    return gs;
}

bool launch_baseline_q8_chunked(const float* d_q,
                                const std::vector<md::QsaA10Q8SeqsDevDesc>& h_descs,
                                const DevQ8KvPool& fallback_sfx,
                                const int32_t* d_ids, int sel_cap, const int32_t* d_cnt,
                                float* d_out_f32, float* d_part, size_t part_floats,
                                int rows, int n_head, int n_kv, float scale, g::Stream s) {
    const int d_inner = n_head * kDim;
    for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
        const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
        p::Q4MetalKvSeqs sq{};
        sq.n_rows = m;
        sq.is_q8 = 1;
        sq.is_nvfp4 = 0;
        for (int r = 0; r < m; ++r) {
            const auto& dd = h_descs[size_t(off + r)];
            // qsa_a10_attend_seqs_raw requires non-null suffix pointers for Q8_0 even on prefix-only rows.
            sq.k_data[r]       = const_cast<void*>(dd.k_data   ? dd.k_data   : fallback_sfx.k_buf.ptr);
            sq.k_scales[r]     = const_cast<void*>(dd.k_scales ? dd.k_scales : fallback_sfx.k_sc.ptr);
            sq.v_data[r]       = const_cast<void*>(dd.v_data   ? dd.v_data   : fallback_sfx.v_buf.ptr);
            sq.v_scales[r]     = const_cast<void*>(dd.v_scales ? dd.v_scales : fallback_sfx.v_sc.ptr);
            sq.pfx_k_data[r]   = dd.pfx_k_data;
            sq.pfx_k_scales[r] = dd.pfx_k_scales;
            sq.pfx_v_data[r]   = dd.pfx_v_data;
            sq.pfx_v_scales[r] = dd.pfx_v_scales;
            sq.pfx_len[r]      = dd.pfx_len;
        }
        if (!md::qsa_a10_attend_seqs_raw(
                d_q + size_t(off) * size_t(d_inner), sq,
                d_ids + size_t(off) * size_t(sel_cap), sel_cap,
                d_cnt + off,
                nullptr, nullptr, d_out_f32 + size_t(off) * size_t(d_inner), nullptr,
                d_part, part_floats, kDim, n_head, n_kv, scale, s,
                /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/1)) {
            return false;
        }
    }
    return true;
}

struct ParityReport {
    int bad = 0;
    float global_worst_abs = 0.0f;
    float outlier_worst_abs = 0.0f;
    int total_nonfin = 0;
};

ParityReport run_parity_suite(g::Stream s, std::mt19937& rng, bool is_a10) {
    ParityReport rep{};
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL q8_mpp_parity: %s\n", msg);
            ++rep.bad;
        }
    };

    std::printf("\n====================================================================\n");
    std::printf("Part 1: Apple10 Q8_0 Metal 4 MPP QSA Parity & Guard Suite\n");
    std::printf("====================================================================\n");

    // 1. Tier-aware default, autotune=0 rollback, synthetic topo matrix & 0-byte allocation checks
    p::metal_qsa_a10_q8_mpp_set_override(-1);
    const size_t init_alloc_b = g::metal::current_allocated_bytes();
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const int env_q8 = md::parse_optional_bool_env("STRATA_METAL_QSA_A10_Q8_MPP");
    const bool want_flag =
        (env_q8 >= 0) ? (env_q8 != 0) : md::metal_tier_defaults_now().qsa_a10_q8_mpp;
    expect(md::qsa_a10_q8_mpp_flag_on() == want_flag,
           "STRATA_METAL_QSA_A10_Q8_MPP flag must match explicit env or metal_tier_defaults_now().qsa_a10_q8_mpp");

    // Disabled via override(0) must always fail closed and allocate 0 GPU bytes.
    {
        p::metal_qsa_a10_q8_mpp_set_override(0);
        expect(!md::qsa_a10_q8_mpp_flag_on(), "override=0 must clear flag");
        expect(!p::metal_qsa_a10_q8_mpp_enabled(), "override=0 must disable enabled()");
        p::q4_qsa_a10_q8_mpp_warm_pipelines();
        md::QsaA10Q8SeqsDevDesc dummy_desc{};
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   nullptr, &dummy_desc, 1, false, nullptr, 16, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                   kDim, 16, 2, 1.0f / std::sqrt(float(kDim)), s),
               "override=0: host try must fail closed");
        expect(g::metal::current_allocated_bytes() == init_alloc_b,
               "override=0: must allocate 0 GPU bytes");
        p::metal_qsa_a10_q8_mpp_set_override(-1);
    }

    if (env_q8 < 0) {
        struct ScopedTopoOverride {
            ~ScopedTopoOverride() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
            }
        } topo_guard;
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g  = make_topo(true,  17, 64, 256);
        const auto pro_64g     = make_topo(true,  17, 20,  64);
        const auto max_40c_64g = make_topo(true,  17, 40,  64);
        const auto m5_16g      = make_topo(true,  17,  8,  16);
        const auto m4_16g      = make_topo(false, 16, 10,  16);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        // autotune=0 on active host must roll back to OFF with 0 GPU bytes allocated.
        md::set_metal_autotune_override_for_test(0);
        expect(!md::qsa_a10_q8_mpp_flag_on(), "autotune=0 must roll flag back to OFF");
        expect(!p::metal_qsa_a10_q8_mpp_enabled(), "autotune=0 must disable enabled()");
        p::q4_qsa_a10_q8_mpp_warm_pipelines();
        md::QsaA10Q8SeqsDevDesc dummy_desc{};
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   nullptr, &dummy_desc, 1, false, nullptr, 16, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                   kDim, 16, 2, 1.0f / std::sqrt(float(kDim)), s),
               "autotune=0: host try must fail closed");
        expect(g::metal::current_allocated_bytes() == init_alloc_b,
               "autotune=0: must allocate 0 GPU bytes");

        // Synthetic tier matrix: Ultra+autotune=1 ON; Ultra+autotune=0 and all non-Ultra tiers OFF.
        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::qsa_a10_q8_mpp_flag_on(), "apple10-ultra-96g+ autotune=1 must enable flag");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::qsa_a10_q8_mpp_flag_on(), "apple10-ultra-96g+ autotune=0 must roll flag back to OFF");
        expect(!p::metal_qsa_a10_q8_mpp_enabled(), "apple10-ultra-96g+ autotune=0 must disable enabled()");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::qsa_a10_q8_mpp_flag_on(), "non-Ultra tier must keep qsa_a10_q8_mpp flag OFF");
            expect(!p::metal_qsa_a10_q8_mpp_enabled(), "non-Ultra tier must keep qsa_a10_q8_mpp disabled");
        }
    }

    if (!want_flag) {
        expect(!p::metal_qsa_a10_q8_mpp_enabled(),
               "STRATA_METAL_QSA_A10_Q8_MPP must be OFF when flag is OFF");
        p::q4_qsa_a10_q8_mpp_warm_pipelines();
        md::QsaA10Q8SeqsDevDesc dummy_desc{};
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   nullptr, &dummy_desc, 1, false, nullptr, 16, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                   kDim, 16, 2, 1.0f / std::sqrt(float(kDim)), s),
               "Default-OFF: host try must fail closed");
        expect(g::metal::current_allocated_bytes() == init_alloc_b,
               "Default-OFF: must allocate 0 GPU bytes");
    } else if (is_a10 && has_m4 && g::metal::optimize()) {
        expect(p::metal_qsa_a10_q8_mpp_enabled(),
               "Apple10 Metal4Mpp with active flag must enable qsa_a10_q8_mpp");
        expect(g::metal::current_allocated_bytes() == init_alloc_b,
               "Pipeline probe must allocate 0 GPU buffer bytes");
    }

    if (!is_a10 || md::mm_backend() != md::MmBackend::Metal4Mpp) {
        p::metal_qsa_a10_q8_mpp_set_override(1);
        expect(!p::metal_qsa_a10_q8_mpp_enabled(),
               "non-Apple10/non-M4: Q8 MPP must stay OFF even with override=1");
        expect(!md::qsa_a10_q8_mpp_qdev_ready(),
               "non-Apple10/non-M4: qdev MPP must not compile");
        md::QsaA10Q8SeqsDevDesc dummy_desc{};
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   nullptr, &dummy_desc, 1, false, nullptr, 16, nullptr,
                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                   kDim, 16, 2, 1.0f / std::sqrt(float(kDim)), s),
               "non-Apple10/non-M4: host try must fail closed");
        p::q4_qsa_a10_q8_mpp_release_stream(s);
        p::metal_qsa_a10_q8_mpp_set_override(-1);
        expect(g::metal::current_allocated_bytes() == init_alloc_b,
               "non-Apple10/non-M4: must allocate 0 GPU bytes");
        std::printf("PARITY_SUMMARY global_worst_abs=0.000e+00 outlier_worst_abs=0.000e+00 nonfin=0 (non-Apple10 fail-closed 0 B)\n");
        std::printf("PARITY_VERDICT=%s\n", rep.bad == 0 ? "PASS" : "FAIL");
        return rep;
    }

    const bool mpp_qdev_ok = md::qsa_a10_q8_mpp_qdev_ready();
    expect(mpp_qdev_ok, "Apple10 Metal4Mpp: qsa_a10_q8_mpp_qdev_ready() must compile");
    p::metal_qsa_a10_q8_mpp_set_override(0);
    expect(!p::metal_qsa_a10_q8_mpp_enabled(), "override=0 must be OFF");
    p::metal_qsa_a10_q8_mpp_set_override(1);
    expect(p::metal_qsa_a10_q8_mpp_enabled(), "override=1 on Apple10 Metal4Mpp must be ON");
    p::metal_qsa_a10_q8_mpp_set_override(-1);
    if (!mpp_qdev_ok) {
        std::printf("PARITY_SUMMARY global_worst_abs=inf outlier_worst_abs=inf nonfin=0\n");
        std::printf("PARITY_VERDICT=FAIL\n");
        return rep;
    }

    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int pfx_cells = 1536;
    const int sfx_cells = 1024;
    const int sel_cap = 2048;

    // 2 prefix pools + 4 suffix pools (shared across rows up to R=512)
    std::vector<HostQ8KvPool> hpfx, hsfx;
    std::vector<std::unique_ptr<DevQ8KvPool>> dpfx, dsfx;
    for (int i = 0; i < 2; ++i) {
        hpfx.push_back(make_q8_pool(pfx_cells, n_kv, rng, 0.9f - 0.15f * float(i)));
        dpfx.push_back(std::make_unique<DevQ8KvPool>(hpfx.back()));
    }
    for (int i = 0; i < 4; ++i) {
        hsfx.push_back(make_q8_pool(sfx_cells, n_kv, rng, 0.5f + 0.1f * float(i)));
        dsfx.push_back(std::make_unique<DevQ8KvPool>(hsfx.back()));
    }

    const size_t part_floats = size_t(512) * size_t(n_head) * 16u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));
    const size_t qh_bytes = md::qsa_a10_q8_mpp_qh_bytes(512, n_kv);
    Buffer d_qh(qh_bytes);

    // 2. Invalid arg / alignment / >kMaxKvRefs overflow fail-closed (0 GPU bytes allocated) + >512 dedup/heap path
    {
        p::q4_qsa_a10_q8_mpp_release_stream(s);
        g::Stream s_guard = nullptr;
        ck(g::stream_create(&s_guard));

        constexpr int kGRows = 4;
        constexpr int kGSelCap = 64;
        const size_t g_out_n = size_t(kGRows) * size_t(d_inner);
        const size_t g_q8_b = size_t(kGRows) * q8_1_row_bytes(d_inner);
        std::vector<float> g_q = rand_vec(g_out_n, rng, -0.5f, 0.5f);
        std::vector<float> g_qg = rand_vec(size_t(kGRows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> g_cnt(kGRows, 16);
        std::vector<int32_t> g_ids(size_t(kGRows) * size_t(kGSelCap), -1);
        for (int r = 0; r < kGRows; ++r) {
            for (int j = 0; j < 16; ++j) g_ids[size_t(r) * size_t(kGSelCap) + size_t(j)] = j * 3;
        }
        Buffer d_gq(g_q), d_gqg(g_qg);
        Buffer d_gids(g_ids.size() * sizeof(int32_t));
        d_gids.put(g_ids.data(), g_ids.size() * sizeof(int32_t));
        Buffer d_gcnt(g_cnt.size() * sizeof(int32_t));
        d_gcnt.put(g_cnt.data(), g_cnt.size() * sizeof(int32_t));
        Buffer d_gout(g_out_n * sizeof(float));
        Buffer d_gxh(g_out_n * sizeof(uint16_t));
        Buffer d_gq8(g_q8_b);

        std::vector<md::QsaA10Q8SeqsDevDesc> good_descs(kGRows);
        for (int r = 0; r < kGRows; ++r) {
            good_descs[size_t(r)].k_data       = dsfx[0]->k_buf.ptr;
            good_descs[size_t(r)].k_scales     = dsfx[0]->k_sc.ptr;
            good_descs[size_t(r)].v_data       = dsfx[0]->v_buf.ptr;
            good_descs[size_t(r)].v_scales     = dsfx[0]->v_sc.ptr;
            good_descs[size_t(r)].pfx_k_data   = dpfx[0]->k_buf.ptr;
            good_descs[size_t(r)].pfx_k_scales = dpfx[0]->k_sc.ptr;
            good_descs[size_t(r)].pfx_v_data   = dpfx[0]->v_buf.ptr;
            good_descs[size_t(r)].pfx_v_scales = dpfx[0]->v_sc.ptr;
            good_descs[size_t(r)].pfx_len      = 32;
        }
        const auto good_groups = build_q8_groups(good_descs);
        Buffer d_ggrp(good_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_ggrp.put(good_groups.data(), good_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));

        p::metal_qsa_a10_q8_mpp_set_override(1);
        const size_t before_b = g::metal::current_allocated_bytes();

        // Dimension / range guards
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), nullptr, kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: null h_descs");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), 0, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: rows=0");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), 513, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: rows=513");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), 0, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: sel_cap=0");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, 128, n_head, n_kv, scale, s_guard),
               "guard: dim!=256");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, 18, 2, scale, s_guard),
               "guard: G=9 > 8");

        // Alignment & output guards
        const auto* unal_q = reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(d_gq.ptr) + 4u);
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   unal_q, good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: unaligned q");
        auto* unal_part = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(d_part.ptr) + 4u);
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   unal_part, part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: unaligned part_buf");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, d_gxh.ptr, nullptr, nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: null qg with out_xh");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, nullptr, d_gq8.ptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: null qg with q8_out");
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, true,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, nullptr, nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: all outputs null");

        // Descriptor guards
        expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_gq.as<float>(), good_descs.data(), kGRows, false,
                   d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                   nullptr, nullptr, d_gout.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
               "guard: pfx_len>0 with use_cow=false");
        {
            auto bd = good_descs;
            bd[1].pfx_len = -1;
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_gq.as<float>(), bd.data(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: negative pfx_len");
        }
        {
            auto bd = good_descs;
            bd[0].k_scales = nullptr;  // partial-null suffix when pfx_len > 0
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_gq.as<float>(), bd.data(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: partial-null suffix in CoW desc");
        }
        {
            auto bd = good_descs;
            bd[0].k_data = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(dsfx[0]->k_buf.ptr) + 4u);
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_gq.as<float>(), bd.data(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: 4B-misaligned k_data (requires 8B)");
        }
        {
            auto bd = good_descs;
            bd[0].pfx_k_scales = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(dpfx[0]->k_sc.ptr) + 1u);
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_gq.as<float>(), bd.data(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: 1B-misaligned pfx_k_scales (requires 2B)");
        }
        {
            auto bd = good_descs;
            for (auto& d : bd) { d.pfx_len = 0; }
            bd[2].v_scales = nullptr;
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_gq.as<float>(), bd.data(), kGRows, false,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "guard: pfx_len==0 with null v_scales");
        }

        // Raw launcher >kMaxKvRefs (4097 unique) overflow fail-closed
        {
            std::vector<const void*> too_many(4097u);
            for (size_t i = 0; i < too_many.size(); ++i) {
                too_many[i] = reinterpret_cast<const void*>(uintptr_t(0x10000u + i * 64u));
            }
            expect(!md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_gq.as<float>(), d_qh.ptr, qh_bytes,
                       d_ggrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(good_groups.size()),
                       too_many.data(), too_many.size(), kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                   "guard: >4096 unique kv_refs must fail closed");
            expect(!md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_gq.as<float>(), d_qh.ptr, qh_bytes,
                       d_ggrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(good_groups.size()),
                       nullptr, 4u, kGRows, true,
                       d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                       nullptr, nullptr, d_gout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                   "guard: null kv_refs with n_kv_refs>0 must fail closed");
        }

        expect(g::metal::current_allocated_bytes() == before_b,
               "guard: all invalid-arg/alignment/overflow rejections must allocate 0 GPU bytes");

        // >4096 input kv_refs with duplicates (unique suffix ptrs placed at tail) + 600 unique offsets (>512 vector fallback)
        {
            std::vector<const void*> dup_refs(5000u);
            for (size_t i = 0; i < 4996u; ++i) {
                const size_t m = i & 3u;
                dup_refs[i] = (m == 0) ? dpfx[0]->k_buf.ptr
                            : (m == 1) ? dpfx[0]->k_sc.ptr
                            : (m == 2) ? dpfx[0]->v_buf.ptr
                                       : dpfx[0]->v_sc.ptr;
            }
            dup_refs[4996u] = dsfx[0]->k_buf.ptr;
            dup_refs[4997u] = dsfx[0]->k_sc.ptr;
            dup_refs[4998u] = dsfx[0]->v_buf.ptr;
            dup_refs[4999u] = dsfx[0]->v_sc.ptr;

            std::vector<const void*> heap_600_refs;
            heap_600_refs.reserve(608u);
            for (size_t i = 0; i < 600u; ++i) {
                heap_600_refs.push_back(static_cast<const uint8_t*>(dpfx[0]->k_buf.ptr) + i * 64u);
            }
            heap_600_refs.push_back(dpfx[0]->k_sc.ptr);
            heap_600_refs.push_back(dpfx[0]->v_buf.ptr);
            heap_600_refs.push_back(dpfx[0]->v_sc.ptr);
            heap_600_refs.push_back(dsfx[0]->k_buf.ptr);
            heap_600_refs.push_back(dsfx[0]->k_sc.ptr);
            heap_600_refs.push_back(dsfx[0]->v_buf.ptr);
            heap_600_refs.push_back(dsfx[0]->v_sc.ptr);

            for (const auto* rv : {&dup_refs, &heap_600_refs}) {
                ck(g::memset_device(d_gout.ptr, 0xFF, g_out_n * sizeof(float)));
                expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                           d_gq.as<float>(), d_qh.ptr, qh_bytes,
                           d_ggrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(good_groups.size()),
                           rv->data(), rv->size(), kGRows, true,
                           d_gids.as<int32_t>(), kGSelCap, d_gcnt.as<int32_t>(),
                           nullptr, nullptr, d_gout.as<float>(), nullptr,
                           d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard, 2, true),
                       "kv_refs >512 dedup/vector fallback must succeed");
                ck(g::stream_synchronize(s_guard));
                const auto got = d_gout.read<float>(g_out_n);
                for (int r = 0; r < kGRows; ++r) {
                    auto cpu_r = cpu_ref_attend_q8_row(
                        g_q.data() + size_t(r) * size_t(d_inner), &hpfx[0], &hsfx[0], 32,
                        g_ids.data() + size_t(r) * size_t(kGSelCap), g_cnt[size_t(r)],
                        n_head, n_kv, scale);
                    std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                             got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                    const ErrStats ec = compute_err(got_r, cpu_r);
                    rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
                    if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
                    if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
                        std::printf("FAIL kv_refs_large (sz=%zu,r=%d): nonfin=%d max_abs=%g\n",
                                    rv->size(), r, ec.nonfin, ec.max_abs);
                        ++rep.bad;
                    }
                }
            }
        }

        // host_try >512 unique kv_refs test: 66 distinct CoW sub-offset rows = 528 unique pointers
        // (exercises push_kv heap-spill dedup AND launch_qdev_impl kv_refs_unique=true && n_kv_refs>512).
        {
            constexpr int kSpillRows = 66;
            constexpr int kSpillCap = 64;
            constexpr int kSpillPfx = 64;
            const size_t spill_out_n = size_t(kSpillRows) * size_t(d_inner);
            const size_t row_kc_b = size_t(n_kv) * size_t(kDim);
            const size_t row_ks_b = size_t(n_kv) * 8u * sizeof(uint16_t);
            std::vector<float> sq = rand_vec(spill_out_n, rng, -0.5f, 0.5f);
            std::vector<int32_t> scnt(kSpillRows, 32);
            std::vector<int32_t> sids(size_t(kSpillRows) * size_t(kSpillCap), -1);
            std::vector<md::QsaA10Q8SeqsDevDesc> sdescs(kSpillRows);
            for (int r = 0; r < kSpillRows; ++r) {
                auto& dd = sdescs[size_t(r)];
                dd.k_data       = static_cast<const uint8_t*>(dsfx[0]->k_buf.ptr) + size_t(r) * row_kc_b;
                dd.k_scales     = static_cast<const uint8_t*>(dsfx[0]->k_sc.ptr)  + size_t(r) * row_ks_b;
                dd.v_data       = static_cast<const uint8_t*>(dsfx[0]->v_buf.ptr) + size_t(r) * row_kc_b;
                dd.v_scales     = static_cast<const uint8_t*>(dsfx[0]->v_sc.ptr)  + size_t(r) * row_ks_b;
                dd.pfx_k_data   = static_cast<const uint8_t*>(dpfx[0]->k_buf.ptr) + size_t(r) * row_kc_b;
                dd.pfx_k_scales = static_cast<const uint8_t*>(dpfx[0]->k_sc.ptr)  + size_t(r) * row_ks_b;
                dd.pfx_v_data   = static_cast<const uint8_t*>(dpfx[0]->v_buf.ptr) + size_t(r) * row_kc_b;
                dd.pfx_v_scales = static_cast<const uint8_t*>(dpfx[0]->v_sc.ptr)  + size_t(r) * row_ks_b;
                dd.pfx_len      = kSpillPfx;
                int32_t* rids = sids.data() + size_t(r) * size_t(kSpillCap);
                for (int j = 0; j < 16; ++j) rids[j]      = j * 3;               // prefix [0, 45]
                for (int j = 0; j < 16; ++j) rids[16 + j] = kSpillPfx + j * 3;   // suffix [64, 109]
            }
            Buffer d_sq(sq);
            Buffer d_sids(sids.size() * sizeof(int32_t));
            d_sids.put(sids.data(), sids.size() * sizeof(int32_t));
            Buffer d_scnt(scnt.size() * sizeof(int32_t));
            d_scnt.put(scnt.data(), scnt.size() * sizeof(int32_t));
            Buffer d_sout(spill_out_n * sizeof(float));
            ck(g::memset_device(d_sout.ptr, 0xFF, spill_out_n * sizeof(float)));
            expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_sq.as<float>(), sdescs.data(), kSpillRows, true,
                       d_sids.as<int32_t>(), kSpillCap, d_scnt.as<int32_t>(),
                       nullptr, nullptr, d_sout.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s_guard),
                   "host_try >512 unique kv_refs (528 ptrs) must succeed");
            ck(g::stream_synchronize(s_guard));
            const auto got = d_sout.read<float>(spill_out_n);
            for (int r : {0, 1, 31, 32, 64, 65}) {
                std::vector<int32_t> shifted_ids(32);
                const int32_t* rids = sids.data() + size_t(r) * size_t(kSpillCap);
                for (int j = 0; j < 32; ++j) {
                    const int cid = rids[j];
                    shifted_ids[size_t(j)] = (cid < kSpillPfx) ? (r + cid) : (200 + r + (cid - kSpillPfx));
                }
                auto cpu_r = cpu_ref_attend_q8_row(
                    sq.data() + size_t(r) * size_t(d_inner), &hpfx[0], &hsfx[0], 200,
                    shifted_ids.data(), 32, n_head, n_kv, scale);
                std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                         got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
                if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
                    std::printf("FAIL host_try_kv_refs_528 (r=%d): nonfin=%d max_abs=%g\n",
                                r, ec.nonfin, ec.max_abs);
                    ++rep.bad;
                }
            }
        }

        p::metal_qsa_a10_q8_mpp_set_override(-1);
        p::q4_qsa_a10_q8_mpp_release_stream(s_guard);
        ck(g::stream_destroy(s_guard));
    }

    // 3. Full row sweep: R in {1, 7, 32, 192 (64x3), 256 (64x4), 344 (43x8), 384 (64x6), 512 (64x8)},
    //    cow in {0, 1}, force_splits in {1, 2, 4, 8, 16}, odd sel_cap = 2051,
    //    sel_count in {0, 1, 7, 16, 33, 256, 2048}, asymmetric pairs, null-suffix CoW, all 3 outputs!
    {
        constexpr int kOddCap = 2051;
        const int row_cases[] = {1, 7, 32, 192, 256, 344, 384, 512};
        const int cnt_matrix[] = {0, 1, 7, 16, 33, 256, 2048};
        const int split_sweep[] = {1, 2, 4, 8, 16};

        for (int cow = 0; cow <= 1; ++cow) {
            for (int rows : row_cases) {
                const int m_per_seq = (rows == 192) ? 3 : (rows == 256) ? 4
                                    : (rows == 344 || rows == 512) ? 8
                                    : (rows == 384) ? 6 : 2;
                const size_t out_n = size_t(rows) * size_t(d_inner);
                std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(size_t(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(kOddCap), -1);
                std::vector<md::QsaA10Q8SeqsDevDesc> h_descs(static_cast<size_t>(rows));
                std::vector<const void*> kv_refs;
                std::vector<int> row_sidx(static_cast<size_t>(rows)), row_pidx(static_cast<size_t>(rows));
                std::vector<bool> row_null_sfx(size_t(rows), false);

                for (int r = 0; r < rows; ++r) {
                    const int seq = r / m_per_seq;
                    const int sidx = seq % 4;
                    const int pidx = (seq / 4) % 2;
                    row_sidx[size_t(r)] = sidx;
                    row_pidx[size_t(r)] = pidx;
                    const int pl = (cow == 0) ? 0 : ((seq % 5 == 0) ? 0 : ((seq % 3 == 0) ? 512 : pfx_cells));
                    auto& dd = h_descs[size_t(r)];
                    dd.k_data   = dsfx[size_t(sidx)]->k_buf.ptr;
                    dd.k_scales = dsfx[size_t(sidx)]->k_sc.ptr;
                    dd.v_data   = dsfx[size_t(sidx)]->v_buf.ptr;
                    dd.v_scales = dsfx[size_t(sidx)]->v_sc.ptr;
                    dd.pfx_len  = pl;
                    if (pl > 0) {
                        dd.pfx_k_data   = dpfx[size_t(pidx)]->k_buf.ptr;
                        dd.pfx_k_scales = dpfx[size_t(pidx)]->k_sc.ptr;
                        dd.pfx_v_data   = dpfx[size_t(pidx)]->v_buf.ptr;
                        dd.pfx_v_scales = dpfx[size_t(pidx)]->v_sc.ptr;
                    }

                    int32_t* rids = h_ids.data() + size_t(r) * size_t(kOddCap);
                    const int max_cell = pl + sfx_cells - 1;

                    // Inject special edge cases on rows >= 32
                    if (rows >= 32 && r == 0) {
                        // Asymmetric pair (0, 1000)
                        h_cnt[size_t(r)] = 0;
                    } else if (rows >= 32 && r == 1) {
                        std::vector<int> perm(size_t(max_cell + 1));
                        for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                        std::shuffle(perm.begin(), perm.end(), rng);
                        perm.resize(std::min<size_t>(1000u, perm.size()));
                        std::sort(perm.begin(), perm.end());
                        h_cnt[size_t(r)] = int(perm.size());
                        for (size_t j = 0; j < perm.size(); ++j) rids[j] = perm[j];
                    } else if (rows >= 32 && r == m_per_seq) {
                        // Asymmetric pair (1000, 0)
                        std::vector<int> perm(size_t(max_cell + 1));
                        for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                        std::shuffle(perm.begin(), perm.end(), rng);
                        perm.resize(std::min<size_t>(1000u, perm.size()));
                        std::sort(perm.begin(), perm.end());
                        h_cnt[size_t(r)] = int(perm.size());
                        for (size_t j = 0; j < perm.size(); ++j) rids[j] = perm[j];
                    } else if (rows >= 32 && r == m_per_seq + 1) {
                        h_cnt[size_t(r)] = 0;
                    } else if (rows >= 32 && (r == 2 * m_per_seq || r == 2 * m_per_seq + 1)) {
                        // Minimal 1-element pair at id=0
                        h_cnt[size_t(r)] = 1;
                        rids[0] = (r == 2 * m_per_seq) ? 0 : 1;
                    } else if (rows >= 32 && (r == 3 * m_per_seq || r == 3 * m_per_seq + 1)) {
                        // Unsorted / duplicate / -1 fallback inside paired group
                        h_cnt[size_t(r)] = 35;
                        for (int j = 0; j < 35; ++j) rids[j] = (j == 10) ? -1 : ((j * 7) % 13);
                    } else if (rows >= 32 && r == 4 * m_per_seq) {
                        // All-negative sentinels
                        h_cnt[size_t(r)] = 16;
                        for (int j = 0; j < 16; ++j) rids[j] = -1;
                    } else if (cow == 1 && rows >= 32 &&
                               (r == 6 * m_per_seq || r == 7 * m_per_seq || r == 7 * m_per_seq + 1) && pl > 0) {
                        // Prefix-only CoW with null suffix pointers (r==6*m exercises qt=1; 7*m..7*m+1 exercises qt=2)
                        dd.k_data = dd.k_scales = dd.v_data = dd.v_scales = nullptr;
                        row_null_sfx[size_t(r)] = true;
                        const int cnt = std::min(pl, 256);
                        std::vector<int> perm(static_cast<size_t>(pl));
                        for (int i = 0; i < pl; ++i) perm[size_t(i)] = i;
                        std::shuffle(perm.begin(), perm.end(), rng);
                        perm.resize(size_t(cnt));
                        std::sort(perm.begin(), perm.end());
                        h_cnt[size_t(r)] = cnt;
                        for (int j = 0; j < cnt; ++j) rids[j] = perm[size_t(j)];
                    } else {
                        const int target_cnt = (rows == 1) ? 33 : cnt_matrix[r % 7];
                        const int cnt = std::min(target_cnt, std::min(kOddCap, max_cell + 1));
                        h_cnt[size_t(r)] = cnt;
                        if (r % 4 == 3) {
                            // Unsorted + occasional -1
                            std::uniform_int_distribution<int> id_dist(0, max_cell);
                            for (int j = 0; j < cnt; ++j) {
                                rids[j] = (j % 29 == 13) ? -1 : id_dist(rng);
                            }
                        } else if (cnt > 0) {
                            // Strictly sorted unique IDs (exercises branchless merge2 path)
                            std::vector<int> perm(size_t(max_cell + 1));
                            for (int i = 0; i <= max_cell; ++i) perm[size_t(i)] = i;
                            std::shuffle(perm.begin(), perm.end(), rng);
                            perm.resize(size_t(cnt));
                            std::sort(perm.begin(), perm.end());
                            for (int j = 0; j < cnt; ++j) rids[j] = perm[size_t(j)];
                        }
                    }

                    if (dd.k_data)       kv_refs.push_back(dd.k_data);
                    if (dd.k_scales)     kv_refs.push_back(dd.k_scales);
                    if (dd.v_data)       kv_refs.push_back(dd.v_data);
                    if (dd.v_scales)     kv_refs.push_back(dd.v_scales);
                    if (dd.pfx_k_data)   kv_refs.push_back(dd.pfx_k_data);
                    if (dd.pfx_k_scales) kv_refs.push_back(dd.pfx_k_scales);
                    if (dd.pfx_v_data)   kv_refs.push_back(dd.pfx_v_data);
                    if (dd.pfx_v_scales) kv_refs.push_back(dd.pfx_v_scales);
                }

                Buffer d_q(h_q), d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                const auto h_groups = build_q8_groups(h_descs);
                Buffer d_groups(h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
                d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));

                Buffer d_ref(out_n * sizeof(float));
                Buffer d_got(out_n * sizeof(float));
                ck(g::memset_device(d_ref.ptr, 0xFF, out_n * sizeof(float)));
                expect(launch_baseline_q8_chunked(
                           d_q.as<float>(), h_descs, *dsfx[0],
                           d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                           d_ref.as<float>(), d_part.as<float>(), kQwen4ScoreFloats,
                           rows, n_head, n_kv, scale, s),
                       "row sweep baseline launch");
                ck(g::stream_synchronize(s));
                const auto gpu_ref = d_ref.read<float>(out_n);

                // Select representative + all special rows for FP64 CPU reference check
                std::vector<int> cpu_rows;
                if (rows <= 8) {
                    for (int r = 0; r < rows; ++r) cpu_rows.push_back(r);
                } else {
                    const int cand[] = {
                        0, 1, m_per_seq, m_per_seq + 1, 2 * m_per_seq, 2 * m_per_seq + 1,
                        3 * m_per_seq, 3 * m_per_seq + 1, 4 * m_per_seq,
                        6 * m_per_seq, 7 * m_per_seq, 7 * m_per_seq + 1,
                        rows / 2, rows - 1
                    };
                    for (int r : cand) {
                        if (r >= 0 && r < rows &&
                            std::find(cpu_rows.begin(), cpu_rows.end(), r) == cpu_rows.end()) {
                            cpu_rows.push_back(r);
                        }
                    }
                }
                std::vector<std::vector<float>> cpu_ref_rows;
                cpu_ref_rows.reserve(cpu_rows.size());
                for (int r : cpu_rows) {
                    const auto& dd = h_descs[size_t(r)];
                    const HostQ8KvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(row_pidx[size_t(r)])] : nullptr;
                    const HostQ8KvPool* sfx_p = row_null_sfx[size_t(r)] ? nullptr : &hsfx[size_t(row_sidx[size_t(r)])];
                    cpu_ref_rows.push_back(cpu_ref_attend_q8_row(
                        h_q.data() + size_t(r) * size_t(d_inner), pfx_p, sfx_p, dd.pfx_len,
                        h_ids.data() + size_t(r) * size_t(kOddCap), h_cnt[size_t(r)],
                        n_head, n_kv, scale));
                }

                // Sweep force_splits in {1, 2, 4, 8, 16}
                for (int sp : split_sweep) {
                    ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                    const bool ok = md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                        d_q.as<float>(), d_qh.ptr, qh_bytes,
                        d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                        kv_refs.data(), kv_refs.size(), rows, cow != 0,
                        d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                        nullptr, nullptr, d_got.as<float>(), nullptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s,
                        sp, /*merge_v2=*/true);
                    if (!ok) {
                        std::printf("FAIL qdev_raw launch (R=%d,cow=%d,splits=%d)\n", rows, cow, sp);
                        ++rep.bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    const auto got = d_got.read<float>(out_n);
                    const ErrStats es_gpu = compute_err(got, gpu_ref);
                    rep.global_worst_abs = std::max(rep.global_worst_abs, es_gpu.max_abs);
                    if (es_gpu.nonfin > 0) rep.total_nonfin += es_gpu.nonfin;
                    if (es_gpu.nonfin != 0 || es_gpu.max_abs >= 2e-3f) {
                        std::printf("FAIL qdev_raw vs gpu_ref (R=%d,cow=%d,s=%d): nonfin=%d max_abs=%g rel=%g\n",
                                    rows, cow, sp, es_gpu.nonfin, es_gpu.max_abs, es_gpu.rel);
                        ++rep.bad;
                    }
                    for (size_t ci = 0; ci < cpu_rows.size(); ++ci) {
                        const int r = cpu_rows[ci];
                        std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(r) * size_t(d_inner)),
                                                 got.begin() + ptrdiff_t(size_t(r + 1) * size_t(d_inner)));
                        const ErrStats es_cpu = compute_err(got_r, cpu_ref_rows[ci]);
                        rep.global_worst_abs = std::max(rep.global_worst_abs, es_cpu.max_abs);
                        if (es_cpu.nonfin > 0) rep.total_nonfin += es_cpu.nonfin;
                        if (es_cpu.nonfin != 0 || es_cpu.max_abs >= 2e-3f) {
                            std::printf("FAIL qdev_raw vs cpu_ref (R=%d,cow=%d,s=%d,r=%d,cnt=%d): nonfin=%d max_abs=%g\n",
                                        rows, cow, sp, r, h_cnt[size_t(r)], es_cpu.nonfin, es_cpu.max_abs);
                            ++rep.bad;
                        }
                    }
                }

                // Test host_try across all 3 output paths (out_f32, out_xh, q8_out) + both merge paths (s<8 & s>=8)
                if (cow == 1 && (rows == 32 || rows == 192 || rows == 256 || rows == 344 || rows == 512)) {
                    const auto ref_gated = apply_gate_ref(gpu_ref, h_qg, rows, n_head);
                    const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                    Buffer d_xh(out_n * sizeof(uint16_t));
                    Buffer d_q8(q8_b);
                    Buffer d_f32_extra(out_n * sizeof(float));

                    p::metal_qsa_a10_q8_mpp_set_override(1);
                    ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
                    ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                    ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
                    ck(g::memset_device(d_f32_extra.ptr, 0xFF, out_n * sizeof(float)));

                    expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                               d_q.as<float>(), h_descs.data(), rows, true,
                               d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                               nullptr, nullptr, d_got.as<float>(), nullptr,
                               d_part.as<float>(), kQwen4ScoreFloats, kDim, n_head, n_kv, scale, s),
                           "host_try out_f32 launch");
                    expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                               d_q.as<float>(), h_descs.data(), rows, true,
                               d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                               d_qg.as<float>(), d_xh.ptr, d_f32_extra.as<float>(), nullptr,
                               d_part.as<float>(), kQwen4ScoreFloats, kDim, n_head, n_kv, scale, s),
                           "host_try out_xh+out_f32 launch");
                    expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                               d_q.as<float>(), h_descs.data(), rows, true,
                               d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                               d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                               d_part.as<float>(), kQwen4ScoreFloats, kDim, n_head, n_kv, scale, s),
                           "host_try q8_out launch");
                    p::metal_qsa_a10_q8_mpp_set_override(-1);
                    ck(g::stream_synchronize(s));

                    const auto got_f32 = d_got.read<float>(out_n);
                    const ErrStats es_f32 = compute_err(got_f32, gpu_ref);
                    rep.global_worst_abs = std::max(rep.global_worst_abs, es_f32.max_abs);
                    if (es_f32.nonfin > 0) rep.total_nonfin += es_f32.nonfin;
                    if (es_f32.nonfin != 0 || es_f32.max_abs >= 2e-3f) {
                        std::printf("FAIL host_try f32 (R=%d): nonfin=%d max_abs=%g\n",
                                    rows, es_f32.nonfin, es_f32.max_abs);
                        ++rep.bad;
                    }
                    const ErrStats es_extra = compute_err(d_f32_extra.read<float>(out_n), gpu_ref);
                    rep.global_worst_abs = std::max(rep.global_worst_abs, es_extra.max_abs);
                    if (es_extra.nonfin > 0) rep.total_nonfin += es_extra.nonfin;
                    if (es_extra.nonfin != 0 || es_extra.max_abs >= 2e-3f) {
                        std::printf("FAIL host_try xh+f32 (R=%d): nonfin=%d max_abs=%g\n",
                                    rows, es_extra.nonfin, es_extra.max_abs);
                        ++rep.bad;
                    }

                    auto gxh_u16 = d_xh.read<uint16_t>(out_n);
                    std::vector<float> gxh(out_n);
                    for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                    auto gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "host_try_xh(R=%d)", rows);
                    rep.bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl, &rep.total_nonfin);
                    std::snprintf(lbl, sizeof lbl, "host_try_q8(R=%d)", rows);
                    rep.bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl, &rep.total_nonfin);

                    // Explicitly cover both base merge (s=2) and 8-warp w8 merge (s=8) for out_xh and q8_out on R=32
                    if (rows == 32) {
                        for (int sp : {2, 8}) {
                            ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                            ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
                            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                                       d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                                       kv_refs.data(), kv_refs.size(), rows, true,
                                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                                       d_qg.as<float>(), d_xh.ptr, nullptr, nullptr,
                                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                                   "qdev_raw out_xh merge path");
                            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                                       d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                                       kv_refs.data(), kv_refs.size(), rows, true,
                                       d_ids.as<int32_t>(), kOddCap, d_cnt.as<int32_t>(),
                                       d_qg.as<float>(), nullptr, d_f32_extra.as<float>(), d_q8.ptr,
                                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                                   "qdev_raw q8_out+f32 merge path");
                            ck(g::stream_synchronize(s));
                            gxh_u16 = d_xh.read<uint16_t>(out_n);
                            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                            gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                            std::snprintf(lbl, sizeof lbl, "qdev_xh(R=32,s=%d)", sp);
                            rep.bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl, &rep.total_nonfin);
                            std::snprintf(lbl, sizeof lbl, "qdev_q8(R=32,s=%d)", sp);
                            rep.bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl, &rep.total_nonfin);
                        }
                    }
                }
            }
        }
        p::q4_qsa_a10_q8_mpp_release_stream(s);
    }

    // 4. G = 6 (n_head = 12, n_kv = 2), paired + singleton groups, splits in {1, 2, 4, 8, 16}, all 3 outputs
    {
        constexpr int kG6Head = 12;
        constexpr int kG6Kv = 2;
        constexpr int kG6Inner = kG6Head * kDim;
        constexpr int kG6Rows = 10;
        constexpr int kG6Cap = 259;
        const size_t out_n = size_t(kG6Rows) * size_t(kG6Inner);
        const size_t q8_b = size_t(kG6Rows) * q8_1_row_bytes(kG6Inner);
        std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(kG6Rows) * size_t(2 * kG6Inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(kG6Rows, 0);
        std::vector<int32_t> h_ids(size_t(kG6Rows) * size_t(kG6Cap), -1);
        std::vector<md::QsaA10Q8SeqsDevDesc> h_descs(kG6Rows);
        std::vector<const void*> kv_refs;
        std::vector<int> rsidx(kG6Rows), rpidx(kG6Rows);

        for (int r = 0; r < kG6Rows; ++r) {
            const int seq = r / 3;
            const int sidx = seq % 4;
            const int pidx = seq % 2;
            const int pl = (seq == 0) ? 0 : 256;
            rsidx[size_t(r)] = sidx;
            rpidx[size_t(r)] = pidx;
            auto& dd = h_descs[size_t(r)];
            dd.k_data   = dsfx[size_t(sidx)]->k_buf.ptr;
            dd.k_scales = dsfx[size_t(sidx)]->k_sc.ptr;
            dd.v_data   = dsfx[size_t(sidx)]->v_buf.ptr;
            dd.v_scales = dsfx[size_t(sidx)]->v_sc.ptr;
            dd.pfx_len  = pl;
            kv_refs.push_back(dd.k_data);
            kv_refs.push_back(dd.k_scales);
            kv_refs.push_back(dd.v_data);
            kv_refs.push_back(dd.v_scales);
            if (pl > 0) {
                dd.pfx_k_data   = dpfx[size_t(pidx)]->k_buf.ptr;
                dd.pfx_k_scales = dpfx[size_t(pidx)]->k_sc.ptr;
                dd.pfx_v_data   = dpfx[size_t(pidx)]->v_buf.ptr;
                dd.pfx_v_scales = dpfx[size_t(pidx)]->v_sc.ptr;
                kv_refs.push_back(dd.pfx_k_data);
                kv_refs.push_back(dd.pfx_k_scales);
                kv_refs.push_back(dd.pfx_v_data);
                kv_refs.push_back(dd.pfx_v_scales);
            }
            int32_t* rids = h_ids.data() + size_t(r) * size_t(kG6Cap);
            const int max_cell = pl + sfx_cells - 1;
            if (r == 9) {
                h_cnt[size_t(r)] = 0;
            } else if (r == 6 || r == 7) {
                h_cnt[size_t(r)] = 41;
                std::uniform_int_distribution<int> d(0, max_cell);
                for (int j = 0; j < 41; ++j) rids[j] = (j == 11) ? -1 : d(rng);
            } else {
                const int cnt = 48 + r * 17;
                std::vector<int> perm(size_t(max_cell + 1));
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
            const HostQ8KvPool* pfx_p = (dd.pfx_len > 0) ? &hpfx[size_t(rpidx[size_t(r)])] : nullptr;
            auto rr = cpu_ref_attend_q8_row(
                h_q.data() + size_t(r) * size_t(kG6Inner), pfx_p, &hsfx[size_t(rsidx[size_t(r)])],
                dd.pfx_len, h_ids.data() + size_t(r) * size_t(kG6Cap), h_cnt[size_t(r)],
                kG6Head, kG6Kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(kG6Inner), rr.data(), size_t(kG6Inner) * sizeof(float));
        }
        const auto ref_gated = apply_gate_ref(ref_cpu, h_qg, kG6Rows, kG6Head);

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        const auto h_groups = build_q8_groups(h_descs);
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        Buffer d_got(out_n * sizeof(float));
        Buffer d_xh(out_n * sizeof(uint16_t));
        Buffer d_q8(q8_b);

        for (int sp : {1, 2, 4, 8, 16}) {
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                       d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                       kv_refs.data(), kv_refs.size(), kG6Rows, true,
                       d_ids.as<int32_t>(), kG6Cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s, sp, true),
                   "G=6 raw launch");
            ck(g::stream_synchronize(s));
            const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
            rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
            if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
            if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
                std::printf("FAIL G=6 raw (s=%d): nonfin=%d max_abs=%g\n", sp, ec.nonfin, ec.max_abs);
                ++rep.bad;
            }
        }

        p::metal_qsa_a10_q8_mpp_set_override(1);
        ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
        ck(g::memset_device(d_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
        ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));
        expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_q.as<float>(), h_descs.data(), kG6Rows, true,
                   d_ids.as<int32_t>(), kG6Cap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_got.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
               "G=6 host_try f32");
        expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_q.as<float>(), h_descs.data(), kG6Rows, true,
                   d_ids.as<int32_t>(), kG6Cap, d_cnt.as<int32_t>(),
                   d_qg.as<float>(), d_xh.ptr, nullptr, nullptr,
                   d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
               "G=6 host_try xh");
        expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_q.as<float>(), h_descs.data(), kG6Rows, true,
                   d_ids.as<int32_t>(), kG6Cap, d_cnt.as<int32_t>(),
                   d_qg.as<float>(), nullptr, nullptr, d_q8.ptr,
                   d_part.as<float>(), part_floats, kDim, kG6Head, kG6Kv, scale, s),
               "G=6 host_try q8");
        p::metal_qsa_a10_q8_mpp_set_override(-1);
        ck(g::stream_synchronize(s));

        const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
        rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
        if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
        if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
            std::printf("FAIL G=6 host_try f32: nonfin=%d max_abs=%g\n", ec.nonfin, ec.max_abs);
            ++rep.bad;
        }
        auto gxh_u16 = d_xh.read<uint16_t>(out_n);
        std::vector<float> gxh(out_n);
        for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
        auto gq8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), kG6Rows, kG6Inner);
        rep.bad += check_rel(gxh, ref_gated, 2.5e-3f, "G=6 host_try_xh", &rep.total_nonfin);
        rep.bad += check_rel(gq8, ref_gated, 2.5e-2f, "G=6 host_try_q8", &rep.total_nonfin);
        p::q4_qsa_a10_q8_mpp_release_stream(s);
    }

    // 5. INT_MAX in sel_ids on paired null-suffix prefix-only CoW groups (exact sequential fallback + safe zero K/V)
    {
        constexpr int kImRows = 4;
        constexpr int kImCap = 64;
        constexpr int kImPfxLen = 512;
        const int32_t kIntMax = std::numeric_limits<int32_t>::max();
        const size_t out_n = size_t(kImRows) * size_t(d_inner);
        std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        std::vector<int32_t> h_cnt = {2, 4, 40, 40};
        std::vector<int32_t> h_ids(size_t(kImRows) * size_t(kImCap), -1);
        h_ids[0 * kImCap + 0] = 0;
        h_ids[0 * kImCap + 1] = kIntMax;
        h_ids[1 * kImCap + 0] = 0;
        h_ids[1 * kImCap + 1] = 3;
        h_ids[1 * kImCap + 2] = 7;
        h_ids[1 * kImCap + 3] = 15;
        for (int r = 2; r < 4; ++r) {
            for (int j = 0; j < 39; ++j) h_ids[size_t(r) * size_t(kImCap) + size_t(j)] = j * 11 + (r - 2);
            h_ids[size_t(r) * size_t(kImCap) + 39] = kIntMax;
        }

        std::vector<md::QsaA10Q8SeqsDevDesc> h_descs(kImRows);
        for (int r = 0; r < kImRows; ++r) {
            h_descs[size_t(r)].k_data       = nullptr;
            h_descs[size_t(r)].k_scales     = nullptr;
            h_descs[size_t(r)].v_data       = nullptr;
            h_descs[size_t(r)].v_scales     = nullptr;
            h_descs[size_t(r)].pfx_k_data   = dpfx[0]->k_buf.ptr;
            h_descs[size_t(r)].pfx_k_scales = dpfx[0]->k_sc.ptr;
            h_descs[size_t(r)].pfx_v_data   = dpfx[0]->v_buf.ptr;
            h_descs[size_t(r)].pfx_v_scales = dpfx[0]->v_sc.ptr;
            h_descs[size_t(r)].pfx_len      = kImPfxLen;
        }
        const std::vector<const void*> kv_refs = {
            dpfx[0]->k_buf.ptr, dpfx[0]->k_sc.ptr, dpfx[0]->v_buf.ptr, dpfx[0]->v_sc.ptr
        };
        const auto h_groups = build_q8_groups(h_descs);

        std::vector<float> ref_cpu(out_n, 0.0f);
        for (int r = 0; r < kImRows; ++r) {
            auto rr = cpu_ref_attend_q8_row(
                h_q.data() + size_t(r) * size_t(d_inner), &hpfx[0], nullptr, kImPfxLen,
                h_ids.data() + size_t(r) * size_t(kImCap), h_cnt[size_t(r)],
                n_head, n_kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), rr.data(), size_t(d_inner) * sizeof(float));
        }

        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        Buffer d_got(out_n * sizeof(float));

        for (int sp : {1, 4, 8}) {
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                       d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                       kv_refs.data(), kv_refs.size(), kImRows, true,
                       d_ids.as<int32_t>(), kImCap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                   "INT_MAX null-suffix qdev launch");
            ck(g::stream_synchronize(s));
            const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
            rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
            if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
            if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
                std::printf("FAIL INT_MAX null-suffix (s=%d): nonfin=%d max_abs=%g\n",
                            sp, ec.nonfin, ec.max_abs);
                ++rep.bad;
            }
        }
        p::metal_qsa_a10_q8_mpp_set_override(1);
        ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
        expect(p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                   d_q.as<float>(), h_descs.data(), kImRows, true,
                   d_ids.as<int32_t>(), kImCap, d_cnt.as<int32_t>(),
                   nullptr, nullptr, d_got.as<float>(), nullptr,
                   d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
               "INT_MAX null-suffix host_try launch");
        p::metal_qsa_a10_q8_mpp_set_override(-1);
        ck(g::stream_synchronize(s));
        const ErrStats ec = compute_err(d_got.read<float>(out_n), ref_cpu);
        rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
        if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
        if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
            std::printf("FAIL INT_MAX null-suffix host_try: nonfin=%d max_abs=%g\n", ec.nonfin, ec.max_abs);
            ++rep.bad;
        }
        p::q4_qsa_a10_q8_mpp_release_stream(s);
    }

    // 6. Large-value outlier checks:
    //    (a) +/-64.0f Q & K outliers (Q8_0 quantized with exact amax/127 scale): 0 NaN/Inf & max_abs < 2e-3
    //        vs FP64 CPU reference AND vs qsa_a10 (q8_0) GPU baseline!
    //    (b) Extreme borderline scale stress (scale = 516.0h where 127 * 516.0h > 65504.0h): 0 NaN/Inf!
    {
        // 6a. +/-64.0f Q & K outliers
        constexpr int kOutRows = 8;
        constexpr int kOutCells = 256;
        HostQ8KvPool h_qko;
        h_qko.n_cells = kOutCells;
        h_qko.n_kv = n_kv;
        h_qko.k_cs = size_t(n_kv) * size_t(kDim);
        h_qko.v_cs = size_t(n_kv) * size_t(kDim);
        const size_t k_ss = h_qko.k_cs >> 5;
        h_qko.k_codes.assign(size_t(kOutCells) * h_qko.k_cs, int8_t(0));
        h_qko.k_scales.assign(size_t(kOutCells) * k_ss, uint16_t(0));
        h_qko.v_codes.assign(size_t(kOutCells) * h_qko.v_cs, int8_t(0));
        h_qko.v_scales.assign(size_t(kOutCells) * k_ss, uint16_t(0));

        std::uniform_real_distribution<float> fdist(-0.7f, 0.7f);
        std::vector<float> tmp(kDim, 0.0f);
        for (int cell = 0; cell < kOutCells; ++cell) {
            for (int h = 0; h < n_kv; ++h) {
                for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = fdist(rng);
                tmp[size_t((cell * 13 + h * 7) % kDim)] = ((cell + h) & 1) ? 64.0f : -64.0f;
                quantize_q8_0_head(
                    tmp.data(),
                    h_qko.k_codes.data() + size_t(cell) * h_qko.k_cs + size_t(h * kDim),
                    h_qko.k_scales.data() + size_t(cell) * k_ss + size_t(h * 8));
                for (int d = 0; d < kDim; ++d) tmp[size_t(d)] = fdist(rng);
                quantize_q8_0_head(
                    tmp.data(),
                    h_qko.v_codes.data() + size_t(cell) * h_qko.v_cs + size_t(h * kDim),
                    h_qko.v_scales.data() + size_t(cell) * k_ss + size_t(h * 8));
            }
        }
        DevQ8KvPool d_qko(h_qko);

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
        std::vector<md::QsaA10Q8SeqsDevDesc> h_descs(kOutRows);
        std::vector<const void*> kv_refs = {
            d_qko.k_buf.ptr, d_qko.k_sc.ptr, d_qko.v_buf.ptr, d_qko.v_sc.ptr,
            dpfx[0]->k_buf.ptr, dpfx[0]->k_sc.ptr, dpfx[0]->v_buf.ptr, dpfx[0]->v_sc.ptr
        };
        std::vector<float> ref_cpu(size_t(kOutRows) * size_t(d_inner), 0.0f);
        for (int r = 0; r < kOutRows; ++r) {
            const int pl = (r & 1) ? 64 : 0;
            auto& dd = h_descs[size_t(r)];
            dd.k_data       = d_qko.k_buf.ptr;
            dd.k_scales     = d_qko.k_sc.ptr;
            dd.v_data       = d_qko.v_buf.ptr;
            dd.v_scales     = d_qko.v_sc.ptr;
            dd.pfx_k_data   = (pl > 0) ? dpfx[0]->k_buf.ptr : nullptr;
            dd.pfx_k_scales = (pl > 0) ? dpfx[0]->k_sc.ptr  : nullptr;
            dd.pfx_v_data   = (pl > 0) ? dpfx[0]->v_buf.ptr : nullptr;
            dd.pfx_v_scales = (pl > 0) ? dpfx[0]->v_sc.ptr  : nullptr;
            dd.pfx_len      = pl;
            int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
            std::uniform_int_distribution<int> id_dist(0, pl + kOutCells - 1);
            for (int j = 0; j < h_cnt[size_t(r)]; ++j) rids[j] = id_dist(rng);
            auto rr = cpu_ref_attend_q8_row(
                h_q.data() + size_t(r) * size_t(d_inner),
                (pl > 0) ? &hpfx[0] : nullptr, &h_qko, pl,
                rids, h_cnt[size_t(r)], n_head, n_kv, scale);
            std::memcpy(ref_cpu.data() + size_t(r) * size_t(d_inner), rr.data(), size_t(d_inner) * sizeof(float));
        }

        const size_t out_n = size_t(kOutRows) * size_t(d_inner);
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        const auto h_groups = build_q8_groups(h_descs);
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        Buffer d_base(out_n * sizeof(float));
        Buffer d_got(out_n * sizeof(float));

        expect(launch_baseline_q8_chunked(
                   d_q.as<float>(), h_descs, d_qko,
                   d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                   d_base.as<float>(), d_part.as<float>(), kQwen4ScoreFloats,
                   kOutRows, n_head, n_kv, scale, s),
               "outlier64 baseline launch");
        ck(g::stream_synchronize(s));
        const auto base_out = d_base.read<float>(out_n);
        const ErrStats es_base_cpu = compute_err(base_out, ref_cpu);
        std::printf("  outlier64 q8 baseline vs cpu_ref : max_abs=%.3e rel=%.3e nonfin=%d\n",
                    es_base_cpu.max_abs, es_base_cpu.rel, es_base_cpu.nonfin);

        for (int sp : {1, 4, 8}) {
            ck(g::memset_device(d_got.ptr, 0xFF, out_n * sizeof(float)));
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_q.as<float>(), d_qh.ptr, qh_bytes,
                       d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                       kv_refs.data(), kv_refs.size(), kOutRows, true,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_got.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                   "outlier64 qdev launch");
            ck(g::stream_synchronize(s));
            const auto got = d_got.read<float>(out_n);
            const ErrStats es_cpu = compute_err(got, ref_cpu);
            const ErrStats es_gpu = compute_err(got, base_out);
            rep.outlier_worst_abs = std::max({rep.outlier_worst_abs, es_cpu.max_abs, es_gpu.max_abs});
            rep.global_worst_abs = std::max(rep.global_worst_abs, rep.outlier_worst_abs);
            if (es_cpu.nonfin > 0) rep.total_nonfin += es_cpu.nonfin;
            std::printf("  outlier64 q8_mpp_qdev_s%-2d       : vs_cpu=%.3e vs_base=%.3e nonfin=%d\n",
                        sp, es_cpu.max_abs, es_gpu.max_abs, es_cpu.nonfin);
            if (es_cpu.nonfin != 0 || es_cpu.max_abs >= 2e-3f || es_gpu.max_abs >= 2e-3f) {
                std::printf("FAIL outlier64 qdev s=%d: nonfin=%d vs_cpu=%g vs_base=%g\n",
                            sp, es_cpu.nonfin, es_cpu.max_abs, es_gpu.max_abs);
                ++rep.bad;
            }
        }

        // 6b. Extreme borderline scale stress (scale = 516.0h where 127 * 516.0h > 65504.0h) -> 0 NaN/Inf
        constexpr int kExtRows = 4;
        constexpr int kExtCells = 32;
        HostQ8KvPool h_ext;
        h_ext.n_cells = kExtCells;
        h_ext.n_kv = n_kv;
        h_ext.k_cs = size_t(n_kv) * size_t(kDim);
        h_ext.v_cs = size_t(n_kv) * size_t(kDim);
        const size_t ext_ss = h_ext.k_cs >> 5;
        h_ext.k_codes.assign(size_t(kExtCells) * h_ext.k_cs, int8_t(0));
        h_ext.k_scales.assign(size_t(kExtCells) * ext_ss, ggml_fp32_to_fp16(516.0f));
        h_ext.v_codes.assign(size_t(kExtCells) * h_ext.v_cs, int8_t(0));
        h_ext.v_scales.assign(size_t(kExtCells) * ext_ss, ggml_fp32_to_fp16(516.0f));
        const int8_t ext_pattern[8] = {127, -127, -128, 0, 1, -1, 126, -126};
        for (size_t i = 0; i < h_ext.k_codes.size(); ++i) {
            h_ext.k_codes[i] = ext_pattern[i & 7u];
            h_ext.v_codes[i] = ext_pattern[(i + 3u) & 7u];
        }
        DevQ8KvPool d_ext(h_ext);

        const size_t ext_out_n = size_t(kExtRows) * size_t(d_inner);
        const size_t ext_q8_b = size_t(kExtRows) * q8_1_row_bytes(d_inner);
        std::vector<float> ext_q = rand_vec(ext_out_n, rng, -2.0f, 2.0f);
        std::vector<float> ext_qg = rand_vec(size_t(kExtRows) * size_t(2 * d_inner), rng, -2.0f, 2.0f);
        std::vector<int32_t> ext_cnt(kExtRows, kExtCells);
        std::vector<int32_t> ext_ids(size_t(kExtRows) * size_t(kExtCells), 0);
        for (int r = 0; r < kExtRows; ++r) {
            for (int j = 0; j < kExtCells; ++j) ext_ids[size_t(r) * size_t(kExtCells) + size_t(j)] = j;
        }
        std::vector<md::QsaA10Q8SeqsDevDesc> ext_descs(kExtRows);
        for (int r = 0; r < kExtRows; ++r) {
            ext_descs[size_t(r)].k_data   = d_ext.k_buf.ptr;
            ext_descs[size_t(r)].k_scales = d_ext.k_sc.ptr;
            ext_descs[size_t(r)].v_data   = d_ext.v_buf.ptr;
            ext_descs[size_t(r)].v_scales = d_ext.v_sc.ptr;
            ext_descs[size_t(r)].pfx_len  = 0;
        }
        const auto ext_groups = build_q8_groups(ext_descs);
        const std::vector<const void*> ext_refs = {d_ext.k_buf.ptr, d_ext.k_sc.ptr, d_ext.v_buf.ptr, d_ext.v_sc.ptr};

        Buffer d_eq(ext_q), d_eqg(ext_qg);
        Buffer d_eids(ext_ids.size() * sizeof(int32_t));
        d_eids.put(ext_ids.data(), ext_ids.size() * sizeof(int32_t));
        Buffer d_ecnt(ext_cnt.size() * sizeof(int32_t));
        d_ecnt.put(ext_cnt.data(), ext_cnt.size() * sizeof(int32_t));
        Buffer d_egrp(ext_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_egrp.put(ext_groups.data(), ext_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        Buffer d_ef32(ext_out_n * sizeof(float));
        Buffer d_exh(ext_out_n * sizeof(uint16_t));
        Buffer d_eq8(ext_q8_b);

        int ext_nonfin = 0;
        for (int sp : {2, 8}) {
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_eq.as<float>(), d_qh.ptr, qh_bytes,
                       d_egrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(ext_groups.size()),
                       ext_refs.data(), ext_refs.size(), kExtRows, false,
                       d_eids.as<int32_t>(), kExtCells, d_ecnt.as<int32_t>(),
                       nullptr, nullptr, d_ef32.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                   "extreme scale=516h f32 launch");
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_eq.as<float>(), d_qh.ptr, qh_bytes,
                       d_egrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(ext_groups.size()),
                       ext_refs.data(), ext_refs.size(), kExtRows, false,
                       d_eids.as<int32_t>(), kExtCells, d_ecnt.as<int32_t>(),
                       d_eqg.as<float>(), d_exh.ptr, nullptr, nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                   "extreme scale=516h xh launch");
            expect(md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                       d_eq.as<float>(), d_qh.ptr, qh_bytes,
                       d_egrp.as<md::QsaA10Q8SeqsGroupDesc>(), int(ext_groups.size()),
                       ext_refs.data(), ext_refs.size(), kExtRows, false,
                       d_eids.as<int32_t>(), kExtCells, d_ecnt.as<int32_t>(),
                       d_eqg.as<float>(), nullptr, nullptr, d_eq8.ptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true),
                   "extreme scale=516h q8 launch");
            ck(g::stream_synchronize(s));
            for (float v : d_ef32.read<float>(ext_out_n)) {
                if (!std::isfinite(v)) ++ext_nonfin;
            }
            for (uint16_t h : d_exh.read<uint16_t>(ext_out_n)) {
                if (!std::isfinite(ggml_fp16_to_fp32(h))) ++ext_nonfin;
            }
            for (float v : decode_q8_1_rows(d_eq8.read<uint8_t>(ext_q8_b), kExtRows, d_inner)) {
                if (!std::isfinite(v)) ++ext_nonfin;
            }
        }
        rep.total_nonfin += ext_nonfin;
        std::printf("  extreme scale=516.0h stress      : nonfin=%d (out_f32/out_xh/q8_out, s=2/8)\n", ext_nonfin);
        expect(ext_nonfin == 0, "extreme scale=516.0h must produce 0 NaN/Inf");
    }

    // 7. 80-call unsynchronized async ring wrap test (validates 64-slot ring + per-slot completion event)
    {
        constexpr int kAsyncCalls = 80;
        constexpr int kAsyncRows = 8;
        constexpr int kAsyncSelCap = 512;
        const size_t call_out_n = size_t(kAsyncRows) * size_t(d_inner);
        const size_t call_ids_n = size_t(kAsyncRows) * size_t(kAsyncSelCap);

        std::vector<float> all_q = rand_vec(size_t(kAsyncCalls) * call_out_n, rng, -0.5f, 0.5f);
        std::vector<int32_t> all_ids(size_t(kAsyncCalls) * call_ids_n, -1);
        std::vector<int32_t> all_cnt(size_t(kAsyncCalls) * size_t(kAsyncRows), 0);
        std::vector<std::vector<md::QsaA10Q8SeqsDevDesc>> all_descs(kAsyncCalls);
        std::vector<std::vector<int>> all_sidx(kAsyncCalls), all_pidx(kAsyncCalls);

        for (int c = 0; c < kAsyncCalls; ++c) {
            all_descs[size_t(c)].resize(kAsyncRows);
            all_sidx[size_t(c)].resize(kAsyncRows);
            all_pidx[size_t(c)].resize(kAsyncRows);
            for (int r = 0; r < kAsyncRows; ++r) {
                const int seq = r / 2;
                const int sidx = (c + seq + ((c >= 64) ? 2 : 0)) % 4;
                const int pidx = (c + seq + ((c >= 64) ? 1 : 0)) % 2;
                const int pl = 128 + ((c * 37 + seq * 53) % 768);
                all_sidx[size_t(c)][size_t(r)] = sidx;
                all_pidx[size_t(c)][size_t(r)] = pidx;
                auto& dd = all_descs[size_t(c)][size_t(r)];
                dd.k_data       = dsfx[size_t(sidx)]->k_buf.ptr;
                dd.k_scales     = dsfx[size_t(sidx)]->k_sc.ptr;
                dd.v_data       = dsfx[size_t(sidx)]->v_buf.ptr;
                dd.v_scales     = dsfx[size_t(sidx)]->v_sc.ptr;
                dd.pfx_k_data   = dpfx[size_t(pidx)]->k_buf.ptr;
                dd.pfx_k_scales = dpfx[size_t(pidx)]->k_sc.ptr;
                dd.pfx_v_data   = dpfx[size_t(pidx)]->v_buf.ptr;
                dd.pfx_v_scales = dpfx[size_t(pidx)]->v_sc.ptr;
                dd.pfx_len      = pl;

                const int cnt = 256 + ((c * 13 + r * 29) % 256);
                const int max_cell = pl + sfx_cells - 1;
                std::vector<int> perm(size_t(max_cell + 1));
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

        p::metal_qsa_a10_q8_mpp_set_override(1);
        for (int c = 0; c < kAsyncCalls; ++c) {
            const bool ok = p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                d_aq.as<float>() + size_t(c) * call_out_n,
                all_descs[size_t(c)].data(), kAsyncRows, /*use_cow=*/true,
                d_aids.as<int32_t>() + size_t(c) * call_ids_n, kAsyncSelCap,
                d_acnt.as<int32_t>() + size_t(c) * size_t(kAsyncRows),
                nullptr, nullptr, d_aout.as<float>() + size_t(c) * call_out_n, nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
            if (!ok) {
                std::printf("FAIL async80 launch c=%d\n", c);
                ++rep.bad;
                break;
            }
        }
        p::metal_qsa_a10_q8_mpp_set_override(-1);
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
                auto cpu_r = cpu_ref_attend_q8_row(
                    all_q.data() + q_off,
                    &hpfx[size_t(all_pidx[size_t(c)][size_t(r)])],
                    &hsfx[size_t(all_sidx[size_t(c)][size_t(r)])],
                    dd.pfx_len, all_ids.data() + id_off, cnt, n_head, n_kv, scale);
                std::vector<float> got_r(got_all.begin() + ptrdiff_t(q_off),
                                         got_all.begin() + ptrdiff_t(q_off + size_t(d_inner)));
                const ErrStats ec = compute_err(got_r, cpu_r);
                rep.global_worst_abs = std::max(rep.global_worst_abs, ec.max_abs);
                if (ec.nonfin > 0) rep.total_nonfin += ec.nonfin;
                if (ec.nonfin != 0 || ec.max_abs >= 2e-3f) {
                    std::printf("FAIL async80 parity (c=%d,r=%d): nonfin=%d max_abs=%g\n",
                                c, r, ec.nonfin, ec.max_abs);
                    ++rep.bad;
                    break;
                }
            }
        }
        p::q4_qsa_a10_q8_mpp_release_stream(s);
    }

    // 8. 3x Metal ICB Graph capture + mutated replay (sorted -> unsorted/negative -> sorted)
    //    and stream_capturing fail-closed verification for host_try
    {
        constexpr int kIcbRows = 64;
        std::vector<md::QsaA10Q8SeqsDevDesc> h_descs(kIcbRows);
        std::vector<const void*> kv_refs;
        for (int r = 0; r < kIcbRows; ++r) {
            const int seq = r / 3;  // exercises both qt=2 paired and qt=1 singleton groups
            const int sidx = seq % 4;
            const int pidx = (seq / 4) % 2;
            auto& dd = h_descs[size_t(r)];
            dd.k_data       = dsfx[size_t(sidx)]->k_buf.ptr;
            dd.k_scales     = dsfx[size_t(sidx)]->k_sc.ptr;
            dd.v_data       = dsfx[size_t(sidx)]->v_buf.ptr;
            dd.v_scales     = dsfx[size_t(sidx)]->v_sc.ptr;
            dd.pfx_k_data   = dpfx[size_t(pidx)]->k_buf.ptr;
            dd.pfx_k_scales = dpfx[size_t(pidx)]->k_sc.ptr;
            dd.pfx_v_data   = dpfx[size_t(pidx)]->v_buf.ptr;
            dd.pfx_v_scales = dpfx[size_t(pidx)]->v_sc.ptr;
            dd.pfx_len      = 512;
            kv_refs.push_back(dd.k_data);
            kv_refs.push_back(dd.k_scales);
            kv_refs.push_back(dd.v_data);
            kv_refs.push_back(dd.v_scales);
            kv_refs.push_back(dd.pfx_k_data);
            kv_refs.push_back(dd.pfx_k_scales);
            kv_refs.push_back(dd.pfx_v_data);
            kv_refs.push_back(dd.pfx_v_scales);
        }
        const auto h_groups = build_q8_groups(h_descs);
        const size_t out_n = size_t(kIcbRows) * size_t(d_inner);
        Buffer d_q(out_n * sizeof(float));
        Buffer d_ids(size_t(kIcbRows) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(kIcbRows) * sizeof(int32_t));
        Buffer d_groups(h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        d_groups.put(h_groups.data(), h_groups.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
        Buffer d_out(out_n * sizeof(float));

        for (int sp : {2, 8}) {
            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(s));
            p::metal_qsa_a10_q8_mpp_set_override(1);
            expect(!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                       d_q.as<float>(), h_descs.data(), kIcbRows, true,
                       d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                       nullptr, nullptr, d_out.as<float>(), nullptr,
                       d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "host_try must fail closed during stream_capturing");
            p::metal_qsa_a10_q8_mpp_set_override(-1);
            const bool ok = md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                d_q.as<float>(), d_qh.ptr, qh_bytes,
                d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), int(h_groups.size()),
                kv_refs.data(), kv_refs.size(), kIcbRows, true,
                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out.as<float>(), nullptr,
                d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s, sp, true);
            ck(g::end_capture(s, &graph));
            if (!ok || !graph) {
                std::printf("FAIL icb capture (s=%d)\n", sp);
                ++rep.bad;
                continue;
            }
            ck(g::graph_instantiate(&exec, graph));
            for (int iter = 0; iter < 3; ++iter) {
                std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
                std::vector<int32_t> h_cnt(kIcbRows, 0);
                std::vector<int32_t> h_ids(size_t(kIcbRows) * size_t(sel_cap), -1);
                std::uniform_int_distribution<int> id_dist(0, 512 + sfx_cells - 1);
                for (int r = 0; r < kIcbRows; ++r) {
                    const int cnt = 32 + ((r * 19 + iter * 37) % 256);
                    int32_t* rids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    if (iter != 1) {
                        std::vector<int> vals;
                        vals.reserve(size_t(cnt));
                        for (int j = 0; j < cnt; ++j) vals.push_back(id_dist(rng));
                        std::sort(vals.begin(), vals.end());
                        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
                        h_cnt[size_t(r)] = int(vals.size());
                        for (size_t j = 0; j < vals.size(); ++j) rids[j] = vals[j];
                    } else {
                        h_cnt[size_t(r)] = cnt;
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
                    auto ref_r = cpu_ref_attend_q8_row(
                        h_q.data() + size_t(check_r) * size_t(d_inner),
                        &hpfx[size_t((seq / 4) % 2)], &hsfx[size_t(seq % 4)], 512,
                        h_ids.data() + size_t(check_r) * size_t(sel_cap), h_cnt[size_t(check_r)],
                        n_head, n_kv, scale);
                    std::vector<float> got_r(got.begin() + ptrdiff_t(size_t(check_r) * size_t(d_inner)),
                                             got.begin() + ptrdiff_t(size_t(check_r + 1) * size_t(d_inner)));
                    const ErrStats es = compute_err(got_r, ref_r);
                    rep.global_worst_abs = std::max(rep.global_worst_abs, es.max_abs);
                    if (es.nonfin > 0) rep.total_nonfin += es.nonfin;
                    if (es.nonfin != 0 || es.max_abs >= 2e-3f) {
                        std::printf("FAIL icb replay (s=%d,iter=%d,r=%d): nonfin=%d max_abs=%g\n",
                                    sp, iter, check_r, es.nonfin, es.max_abs);
                        ++rep.bad;
                    }
                }
            }
            ck(g::graph_exec_destroy(exec));
            ck(g::graph_destroy(graph));
        }
    }

    p::q4_qsa_a10_q8_mpp_release_stream(s);
    std::printf("PARITY_SUMMARY global_worst_abs=%.3e outlier_worst_abs=%.3e nonfin=%d\n",
                rep.global_worst_abs, rep.outlier_worst_abs, rep.total_nonfin);
    std::printf("PARITY_VERDICT=%s\n",
                (rep.bad == 0 && rep.total_nonfin == 0 && rep.global_worst_abs < 2e-3f) ? "PASS" : "FAIL");
    return rep;
}

// =================================================================================================
// Part 2: Cold-Pool (>= 4x SLC Flush) 10-Layer Performance Matrix
// =================================================================================================

struct BenchSummaryRow {
    std::string pole;
    int rows = 0;
    double kv_gib = 0.0;
    double base_avg_ms = 0.0;
    double drift_pct = 0.0;
    double q8_auto_ms = 0.0;
    double q8_auto_xh_ms = 0.0;
    double q8_best_qdev_ms = 0.0;
    std::string q8_best_qdev_name;
    double nvfp4_auto_ms = -1.0;
    double speedup_auto = 0.0;
    double speedup_best = 0.0;
    float worst_abs = 0.0f;
};

struct BenchReport {
    int bad = 0;
    float worst_abs = 0.0f;
    int nonfin = 0;
    std::vector<BenchSummaryRow> rows;
};

void flush_slc(g::Stream s, Buffer& d_flush, int& byte_val) {
    ck(g::stream_synchronize(s));
    ck(g::memset_device(d_flush.ptr, (byte_val++ & 0x7F) + 1, kSlcFlushBytes));
    ck(g::stream_synchronize(s));
}

// Generates `n_slices` sets of 90%-overlapping 4-token block selections for `n_seqs x rows_per_seq` rows.
// Each slice `sl` picks from prefix token range `[sl * slice_len, (sl + 1) * slice_len)` (requires slice_len >= 4096).
std::vector<int32_t> make_sliced_ids_corr90(int n_slices, int slice_len, int pfx_len,
                                            int n_seqs, int rows_per_seq, int sel_cap,
                                            std::mt19937& rng) {
    const int rows = n_seqs * rows_per_seq;
    const int slice_blocks = slice_len / 4;
    std::vector<int32_t> ids(size_t(n_slices) * size_t(rows) * size_t(sel_cap), 0);
    for (int sl = 0; sl < n_slices; ++sl) {
        const int blk_base = sl * slice_blocks;
        for (int si = 0; si < n_seqs; ++si) {
            std::vector<int> base(static_cast<size_t>(slice_blocks));
            for (int b = 0; b < slice_blocks; ++b) base[size_t(b)] = blk_base + b;
            std::shuffle(base.begin(), base.end(), rng);
            for (int rr = 0; rr < rows_per_seq; ++rr) {
                std::vector<int> pick(base.begin(), base.begin() + 454);
                std::vector<int> pool(base.begin() + 454, base.end());
                std::shuffle(pool.begin(), pool.end(), rng);
                pick.insert(pick.end(), pool.begin(), pool.begin() + 50);
                std::sort(pick.begin(), pick.end());
                int32_t* rids = ids.data() + (size_t(sl) * size_t(rows) + size_t(si * rows_per_seq + rr)) * size_t(sel_cap);
                int pos = 0;
                for (int b : pick) {
                    for (int t = 0; t < 4; ++t) rids[pos++] = b * 4 + t;
                }
                for (int t = 0; t < 32; ++t) rids[pos++] = pfx_len + t;
            }
        }
    }
    return ids;
}

BenchReport run_cold_pool_bench(g::Stream s, std::mt19937& rng, bool is_a10) {
    BenchReport br{};
    if (!is_a10 || !md::qsa_a10_q8_mpp_qdev_ready()) {
        std::printf("\nbench_q8_mpp: SKIP (requires Apple10 Metal 4 MPP)\n");
        return br;
    }

    std::printf("\n====================================================================\n");
    std::printf("Part 2: Cold-Pool (1.0 GiB >= 4x SLC Flush) 10-Layer Q8_0 QSA Matrix\n");
    std::printf("Device: %s (gpu_cores=%d, mm_backend=%s)\n",
                md::hw_topo().device_name.c_str(), md::hw_topo().gpu_cores, md::mm_backend_name());
    std::printf("====================================================================\n");

    constexpr int kLayers = 10;
    constexpr int kHead = 16;
    constexpr int kKv = 2;
    constexpr int kDInner = kHead * kDim;
    constexpr int kSelCap = 2048;
    constexpr int kSfxLen = 64;
    constexpr int kTmplLen = 4096;
    const float scale = 1.0f / std::sqrt(float(kDim));

    // Shared 1.0 GiB SLC flush buffer + Q8_0 / NVFP4 4K templates
    Buffer d_flush(kSlcFlushBytes);
    int flush_val = 1;
    const HostQ8KvPool h_q8_tmpl = make_q8_pool(kTmplLen, kKv, rng, 0.7f);
    const HostQ8KvPool h_q8_sfx  = make_q8_pool(kSfxLen,  kKv, rng, 0.7f);

    struct BenchArm {
        const char* name;
        int kind;    // 0=baseline_q8_chunk32, 1=q8_mpp_qdev, 2=q8_host_try_f32, 3=q8_host_try_xh, 4=nvfp4_host_try_f32
        int splits;
    };

    auto run_pole = [&](const char* pole_name,
                        int n_seqs, int rows_per_seq,
                        int pfx_len, int n_pfx_per_layer,
                        int n_slices, int slice_len, int n_reps,
                        const std::vector<BenchArm>& arms,
                        bool include_nvfp4) {
        const int rows = n_seqs * rows_per_seq;
        const size_t out_n = size_t(rows) * size_t(kDInner);
        const size_t q_bytes = out_n * sizeof(float);
        const size_t qh_bytes = md::qsa_a10_q8_mpp_qh_bytes(rows, kKv);
        const size_t max_part_floats = std::max<size_t>(
            kQwen4ScoreFloats,
            size_t(rows) * size_t(kHead) * size_t(rows <= 32 ? 32 : 8) * size_t(kDim + 2));

        std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * kDInner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(size_t(rows), kSelCap);
        std::vector<int32_t> h_ids_all = make_sliced_ids_corr90(
            n_slices, slice_len, pfx_len, n_seqs, rows_per_seq, kSelCap, rng);

        Buffer d_q(h_q);
        Buffer d_qg(h_qg);
        Buffer d_ids_all(h_ids_all.size() * sizeof(int32_t));
        d_ids_all.put(h_ids_all.data(), h_ids_all.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(q_bytes);
        Buffer d_out_ref(q_bytes);
        Buffer d_xh(out_n * sizeof(uint16_t));
        Buffer d_part(max_part_floats * sizeof(float));
        Buffer d_qh(qh_bytes);

        const size_t q8_kc_one = size_t(pfx_len) * size_t(kKv) * size_t(kDim);
        const size_t q8_ks_one = size_t(pfx_len) * size_t(kKv) * 8u * sizeof(uint16_t);
        const size_t q8_skc_one = size_t(kSfxLen) * size_t(kKv) * size_t(kDim);
        const size_t q8_sks_one = size_t(kSfxLen) * size_t(kKv) * 8u * sizeof(uint16_t);
        const size_t pfx_kc_layer_b = size_t(n_pfx_per_layer) * q8_kc_one;
        const size_t pfx_ks_layer_b = size_t(n_pfx_per_layer) * q8_ks_one;
        const size_t sfx_kc_layer_b = size_t(n_seqs) * q8_skc_one;
        const size_t sfx_ks_layer_b = size_t(n_seqs) * q8_sks_one;
        const double total_kv_bytes = double(kLayers) * 2.0 *
            double(pfx_kc_layer_b + pfx_ks_layer_b + sfx_kc_layer_b + sfx_ks_layer_b);
        const double total_kv_gib = total_kv_bytes / double(1ULL << 30);
        const double total_kv_mib = total_kv_bytes / double(1ULL << 20);

        struct LayerQ8Kv {
            Buffer pfx_kc, pfx_ks, pfx_vc, pfx_vs;
            Buffer sfx_kc, sfx_ks, sfx_vc, sfx_vs;
            Buffer d_groups;
            std::vector<md::QsaA10Q8SeqsDevDesc> h_descs;
            int n_groups = 0;
            std::vector<const void*> kv_refs;

            LayerQ8Kv(size_t pkc, size_t pks, size_t skc, size_t sks, int r)
                : pfx_kc(pkc), pfx_ks(pks), pfx_vc(pkc), pfx_vs(pks),
                  sfx_kc(skc), sfx_ks(sks), sfx_vc(skc), sfx_vs(sks),
                  d_groups(size_t(r) * sizeof(md::QsaA10Q8SeqsGroupDesc)),
                  h_descs(size_t(r)) {}
        };

        std::vector<std::unique_ptr<LayerQ8Kv>> layers;
        layers.reserve(kLayers);
        const int tiles_per_pfx = pfx_len / kTmplLen;
        const size_t tmpl_kc_b = h_q8_tmpl.k_codes.size();
        const size_t tmpl_ks_b = h_q8_tmpl.k_scales.size() * sizeof(uint16_t);
        const size_t sfx_kc_b  = h_q8_sfx.k_codes.size();
        const size_t sfx_ks_b  = h_q8_sfx.k_scales.size() * sizeof(uint16_t);

        for (int L = 0; L < kLayers; ++L) {
            auto lk = std::make_unique<LayerQ8Kv>(
                pfx_kc_layer_b, pfx_ks_layer_b, sfx_kc_layer_b, sfx_ks_layer_b, rows);
            if (L == 0) {
                for (int pi = 0; pi < n_pfx_per_layer; ++pi) {
                    for (int t = 0; t < tiles_per_pfx; ++t) {
                        const size_t kc_off = size_t(pi) * q8_kc_one + size_t(t) * tmpl_kc_b;
                        const size_t ks_off = size_t(pi) * q8_ks_one + size_t(t) * tmpl_ks_b;
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_kc.ptr) + kc_off,
                                           h_q8_tmpl.k_codes.data(), tmpl_kc_b, g::kHostToDevice, s));
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_ks.ptr) + ks_off,
                                           h_q8_tmpl.k_scales.data(), tmpl_ks_b, g::kHostToDevice, s));
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_vc.ptr) + kc_off,
                                           h_q8_tmpl.v_codes.data(), tmpl_kc_b, g::kHostToDevice, s));
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_vs.ptr) + ks_off,
                                           h_q8_tmpl.v_scales.data(), tmpl_ks_b, g::kHostToDevice, s));
                    }
                }
                for (int si = 0; si < n_seqs; ++si) {
                    ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_kc.ptr) + size_t(si) * sfx_kc_b,
                                       h_q8_sfx.k_codes.data(), sfx_kc_b, g::kHostToDevice, s));
                    ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_ks.ptr) + size_t(si) * sfx_ks_b,
                                       h_q8_sfx.k_scales.data(), sfx_ks_b, g::kHostToDevice, s));
                    ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_vc.ptr) + size_t(si) * sfx_kc_b,
                                       h_q8_sfx.v_codes.data(), sfx_kc_b, g::kHostToDevice, s));
                    ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_vs.ptr) + size_t(si) * sfx_ks_b,
                                       h_q8_sfx.v_scales.data(), sfx_ks_b, g::kHostToDevice, s));
                }
            } else {
                const auto& l0 = *layers[0];
                ck(g::memcpy_async(lk->pfx_kc.ptr, l0.pfx_kc.ptr, pfx_kc_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->pfx_ks.ptr, l0.pfx_ks.ptr, pfx_ks_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->pfx_vc.ptr, l0.pfx_vc.ptr, pfx_kc_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->pfx_vs.ptr, l0.pfx_vs.ptr, pfx_ks_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->sfx_kc.ptr, l0.sfx_kc.ptr, sfx_kc_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->sfx_ks.ptr, l0.sfx_ks.ptr, sfx_ks_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->sfx_vc.ptr, l0.sfx_vc.ptr, sfx_kc_layer_b, g::kDeviceToDevice, s));
                ck(g::memcpy_async(lk->sfx_vs.ptr, l0.sfx_vs.ptr, sfx_ks_layer_b, g::kDeviceToDevice, s));
            }

            lk->kv_refs = {
                lk->pfx_kc.ptr, lk->pfx_ks.ptr, lk->pfx_vc.ptr, lk->pfx_vs.ptr,
                lk->sfx_kc.ptr, lk->sfx_ks.ptr, lk->sfx_vc.ptr, lk->sfx_vs.ptr
            };
            for (int r = 0; r < rows; ++r) {
                const int si = r / rows_per_seq;
                const int pi = (n_pfx_per_layer > 1) ? si : 0;
                auto& dd = lk->h_descs[size_t(r)];
                dd.k_data       = static_cast<uint8_t*>(lk->sfx_kc.ptr) + size_t(si) * q8_skc_one;
                dd.k_scales     = static_cast<uint8_t*>(lk->sfx_ks.ptr) + size_t(si) * q8_sks_one;
                dd.v_data       = static_cast<uint8_t*>(lk->sfx_vc.ptr) + size_t(si) * q8_skc_one;
                dd.v_scales     = static_cast<uint8_t*>(lk->sfx_vs.ptr) + size_t(si) * q8_sks_one;
                dd.pfx_k_data   = static_cast<uint8_t*>(lk->pfx_kc.ptr) + size_t(pi) * q8_kc_one;
                dd.pfx_k_scales = static_cast<uint8_t*>(lk->pfx_ks.ptr) + size_t(pi) * q8_ks_one;
                dd.pfx_v_data   = static_cast<uint8_t*>(lk->pfx_vc.ptr) + size_t(pi) * q8_kc_one;
                dd.pfx_v_scales = static_cast<uint8_t*>(lk->pfx_vs.ptr) + size_t(pi) * q8_ks_one;
                dd.pfx_len      = pfx_len;
            }
            const auto hg = build_q8_groups(lk->h_descs);
            lk->n_groups = int(hg.size());
            lk->d_groups.put(hg.data(), hg.size() * sizeof(md::QsaA10Q8SeqsGroupDesc));
            layers.push_back(std::move(lk));
        }

        // Optional NVFP4 10-layer pool on exact same slices (Pole 1 direct Q8 vs NVFP4 delta)
        struct LayerNv4Kv {
            Buffer pfx_k, pfx_v, sfx_k, sfx_v;
            std::vector<md::QsaA10SeqsDevDesc> h_descs;
            LayerNv4Kv(size_t pk_b, size_t sk_b, int r)
                : pfx_k(pk_b), pfx_v(pk_b), sfx_k(sk_b), sfx_v(sk_b), h_descs(size_t(r)) {}
        };
        std::vector<std::unique_ptr<LayerNv4Kv>> nv4_layers;
        std::vector<float> nv4_ref_out;
        const size_t nv4_rb = p::kv_nvfp4_bytes_per_row(kKv, kDim);  // 288 B/tok
        if (include_nvfp4 && md::qsa_a10_nvfp4_mpp_qdev_ready()) {
            const HostNvfp4Pool h_nv4_tmpl = make_nvfp4_pool(kTmplLen, kKv, rng, 0.7f);
            const HostNvfp4Pool h_nv4_sfx  = make_nvfp4_pool(kSfxLen,  kKv, rng, 0.7f);
            const size_t nv4_pfx_one = size_t(pfx_len) * nv4_rb;
            const size_t nv4_sfx_one = size_t(kSfxLen) * nv4_rb;
            const size_t nv4_pfx_b = size_t(n_pfx_per_layer) * nv4_pfx_one;
            const size_t nv4_sfx_b = size_t(n_seqs) * nv4_sfx_one;
            const size_t tmpl_b = h_nv4_tmpl.k_data.size();
            const size_t sfx_b  = h_nv4_sfx.k_data.size();
            nv4_layers.reserve(kLayers);
            for (int L = 0; L < kLayers; ++L) {
                auto lk = std::make_unique<LayerNv4Kv>(nv4_pfx_b, nv4_sfx_b, rows);
                if (L == 0) {
                    for (int pi = 0; pi < n_pfx_per_layer; ++pi) {
                        for (int t = 0; t < tiles_per_pfx; ++t) {
                            const size_t off = size_t(pi) * nv4_pfx_one + size_t(t) * tmpl_b;
                            ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_k.ptr) + off,
                                               h_nv4_tmpl.k_data.data(), tmpl_b, g::kHostToDevice, s));
                            ck(g::memcpy_async(static_cast<uint8_t*>(lk->pfx_v.ptr) + off,
                                               h_nv4_tmpl.v_data.data(), tmpl_b, g::kHostToDevice, s));
                        }
                    }
                    for (int si = 0; si < n_seqs; ++si) {
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_k.ptr) + size_t(si) * sfx_b,
                                           h_nv4_sfx.k_data.data(), sfx_b, g::kHostToDevice, s));
                        ck(g::memcpy_async(static_cast<uint8_t*>(lk->sfx_v.ptr) + size_t(si) * sfx_b,
                                           h_nv4_sfx.v_data.data(), sfx_b, g::kHostToDevice, s));
                    }
                } else {
                    const auto& l0 = *nv4_layers[0];
                    ck(g::memcpy_async(lk->pfx_k.ptr, l0.pfx_k.ptr, nv4_pfx_b, g::kDeviceToDevice, s));
                    ck(g::memcpy_async(lk->pfx_v.ptr, l0.pfx_v.ptr, nv4_pfx_b, g::kDeviceToDevice, s));
                    ck(g::memcpy_async(lk->sfx_k.ptr, l0.sfx_k.ptr, nv4_sfx_b, g::kDeviceToDevice, s));
                    ck(g::memcpy_async(lk->sfx_v.ptr, l0.sfx_v.ptr, nv4_sfx_b, g::kDeviceToDevice, s));
                }
                for (int r = 0; r < rows; ++r) {
                    const int si = r / rows_per_seq;
                    const int pi = (n_pfx_per_layer > 1) ? si : 0;
                    auto& dd = lk->h_descs[size_t(r)];
                    dd.k_data     = static_cast<uint8_t*>(lk->sfx_k.ptr) + size_t(si) * nv4_sfx_one;
                    dd.v_data     = static_cast<uint8_t*>(lk->sfx_v.ptr) + size_t(si) * nv4_sfx_one;
                    dd.pfx_k_data = static_cast<uint8_t*>(lk->pfx_k.ptr) + size_t(pi) * nv4_pfx_one;
                    dd.pfx_v_data = static_cast<uint8_t*>(lk->pfx_v.ptr) + size_t(pi) * nv4_pfx_one;
                    dd.pfx_len    = pfx_len;
                }
                nv4_layers.push_back(std::move(lk));
            }
        }
        ck(g::stream_synchronize(s));

        auto run_one_step = [&](const BenchArm& arm, int slice_idx, float* out_f32, void* out_xh) {
            const int32_t* d_ids_sl = d_ids_all.as<int32_t>() + size_t(slice_idx) * size_t(rows) * size_t(kSelCap);
            for (int L = 0; L < kLayers; ++L) {
                if (arm.kind == 0) {
                    const auto& lk = *layers[size_t(L)];
                    for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
                        const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
                        p::Q4MetalKvSeqs sq{};
                        sq.n_rows = m;
                        sq.is_q8 = 1;
                        sq.is_nvfp4 = 0;
                        for (int r = 0; r < m; ++r) {
                            const auto& dd = lk.h_descs[size_t(off + r)];
                            sq.k_data[r]       = const_cast<void*>(dd.k_data);
                            sq.k_scales[r]     = const_cast<void*>(dd.k_scales);
                            sq.v_data[r]       = const_cast<void*>(dd.v_data);
                            sq.v_scales[r]     = const_cast<void*>(dd.v_scales);
                            sq.pfx_k_data[r]   = dd.pfx_k_data;
                            sq.pfx_k_scales[r] = dd.pfx_k_scales;
                            sq.pfx_v_data[r]   = dd.pfx_v_data;
                            sq.pfx_v_scales[r] = dd.pfx_v_scales;
                            sq.pfx_len[r]      = dd.pfx_len;
                        }
                        if (!md::qsa_a10_attend_seqs_raw(
                                d_q.as<float>() + size_t(off) * size_t(kDInner), sq,
                                d_ids_sl + size_t(off) * size_t(kSelCap), kSelCap,
                                d_cnt.as<int32_t>() + off,
                                nullptr, nullptr, out_f32 + size_t(off) * size_t(kDInner), nullptr,
                                d_part.as<float>(), kQwen4ScoreFloats, kDim, kHead, kKv, scale, s,
                                /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/1)) {
                            std::printf("FAIL bench baseline launch (%s)\n", pole_name);
                            ++br.bad;
                            return;
                        }
                    }
                } else if (arm.kind == 1) {
                    const auto& lk = *layers[size_t(L)];
                    if (!md::qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(
                            d_q.as<float>(), d_qh.ptr, qh_bytes,
                            lk.d_groups.as<md::QsaA10Q8SeqsGroupDesc>(), lk.n_groups,
                            lk.kv_refs.data(), lk.kv_refs.size(), rows, true,
                            d_ids_sl, kSelCap, d_cnt.as<int32_t>(),
                            nullptr, nullptr, out_f32, nullptr,
                            d_part.as<float>(), max_part_floats, kDim, kHead, kKv, scale, s,
                            arm.splits, /*merge_v2=*/true)) {
                        std::printf("FAIL bench %s launch (%s)\n", arm.name, pole_name);
                        ++br.bad;
                        return;
                    }
                } else if (arm.kind == 2) {
                    const auto& lk = *layers[size_t(L)];
                    if (!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                            d_q.as<float>(), lk.h_descs.data(), rows, true,
                            d_ids_sl, kSelCap, d_cnt.as<int32_t>(),
                            nullptr, nullptr, out_f32, nullptr,
                            d_part.as<float>(), kQwen4ScoreFloats, kDim, kHead, kKv, scale, s)) {
                        std::printf("FAIL bench %s launch (%s)\n", arm.name, pole_name);
                        ++br.bad;
                        return;
                    }
                } else if (arm.kind == 3) {
                    const auto& lk = *layers[size_t(L)];
                    if (!p::q4_qsa_a10_attend_seqs_q8_mpp_try(
                            d_q.as<float>(), lk.h_descs.data(), rows, true,
                            d_ids_sl, kSelCap, d_cnt.as<int32_t>(),
                            d_qg.as<float>(), out_xh, nullptr, nullptr,
                            d_part.as<float>(), kQwen4ScoreFloats, kDim, kHead, kKv, scale, s)) {
                        std::printf("FAIL bench %s launch (%s)\n", arm.name, pole_name);
                        ++br.bad;
                        return;
                    }
                } else if (arm.kind == 4) {
                    const auto& lk = *nv4_layers[size_t(L)];
                    if (!p::q4_qsa_a10_attend_seqs_nvfp4_mpp_try(
                            d_q.as<float>(), lk.h_descs.data(), rows, true,
                            d_ids_sl, kSelCap, d_cnt.as<int32_t>(),
                            nullptr, nullptr, out_f32, nullptr,
                            d_part.as<float>(), kQwen4ScoreFloats, kDim, kHead, kKv, scale, s)) {
                        std::printf("FAIL bench %s launch (%s)\n", arm.name, pole_name);
                        ++br.bad;
                        return;
                    }
                }
            }
        };

        // Pre-fault entire KV pool via 2 throwaway GPU passes across slices before timing!
        for (int pf = 0; pf < 2; ++pf) {
            for (int sl = 0; sl < n_slices; ++sl) {
                run_one_step(arms[0], sl, d_out_ref.as<float>(), nullptr);
            }
            if (!nv4_layers.empty()) {
                p::metal_qsa_a10_nvfp4_mpp_set_override(1);
                const BenchArm nv4_pf{"nv4_pf", 4, 0};
                for (int sl = 0; sl < n_slices; ++sl) {
                    run_one_step(nv4_pf, sl, d_out.as<float>(), nullptr);
                }
                p::metal_qsa_a10_nvfp4_mpp_set_override(-1);
            }
        }
        ck(g::stream_synchronize(s));

        // Reference output on final slice (rep = n_reps - 1 -> slice = (n_reps - 1) % n_slices, layer = kLayers - 1)
        const int last_slice = (n_reps - 1) % n_slices;
        run_one_step(arms[0], last_slice, d_out_ref.as<float>(), nullptr);
        ck(g::stream_synchronize(s));
        const auto ref_f32 = d_out_ref.read<float>(out_n);
        const auto ref_gated = apply_gate_ref(ref_f32, h_qg, rows, kHead);

        // NVFP4 reference on last_slice (layer kLayers - 1) if included
        if (!nv4_layers.empty()) {
            const auto& lk = *nv4_layers[size_t(kLayers - 1)];
            const int32_t* d_ids_last = d_ids_all.as<int32_t>() + size_t(last_slice) * size_t(rows) * size_t(kSelCap);
            Buffer d_nv4_ref(q_bytes);
            for (int off = 0; off < rows; off += p::Q4MetalKvSeqs::kMax) {
                const int m = std::min(p::Q4MetalKvSeqs::kMax, rows - off);
                p::Q4MetalKvSeqs sq{};
                sq.n_rows = m;
                sq.is_nvfp4 = 1;
                for (int r = 0; r < m; ++r) {
                    const auto& dd = lk.h_descs[size_t(off + r)];
                    sq.k_data[r]     = const_cast<void*>(dd.k_data);
                    sq.v_data[r]     = const_cast<void*>(dd.v_data);
                    sq.pfx_k_data[r] = dd.pfx_k_data;
                    sq.pfx_v_data[r] = dd.pfx_v_data;
                    sq.pfx_len[r]    = dd.pfx_len;
                }
                if (!md::qsa_a10_attend_seqs_nvfp4_raw(
                        d_q.as<float>() + size_t(off) * size_t(kDInner), sq,
                        d_ids_last + size_t(off) * size_t(kSelCap), kSelCap,
                        d_cnt.as<int32_t>() + off,
                        nullptr, nullptr, d_nv4_ref.as<float>() + size_t(off) * size_t(kDInner), nullptr,
                        d_part.as<float>(), kQwen4ScoreFloats, kDim, kHead, kKv, scale, s,
                        /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/1)) {
                    std::printf("FAIL nvfp4 ref launch (%s)\n", pole_name);
                    ++br.bad;
                }
            }
            ck(g::stream_synchronize(s));
            nv4_ref_out = d_nv4_ref.read<float>(out_n);
        }

        std::printf("\n=== 10L Q8_0 QSA Bench: %s ===\n", pole_name);
        std::printf("  shape: R=%d (%dx%d), G=%d, n_kv=%d, D=%d, sel=%d, pfx=%d x %d/L, slices=%dx%d, reps=%d, KV=%.1f MiB (%.2f GiB)\n",
                    rows, n_seqs, rows_per_seq, kHead / kKv, kKv, kDim, kSelCap,
                    pfx_len, n_pfx_per_layer, n_slices, slice_len, n_reps, total_kv_mib, total_kv_gib);

        const double logical_q8_gb  = double(kLayers) * double(rows) * double(kSelCap) * double(2 * kKv * 272) / 1e9;
        const double logical_nv4_gb = double(kLayers) * double(rows) * double(kSelCap) * double(2 * kKv * 144) / 1e9;
        const double logical_gflops = double(kLayers) * 4.0 * double(rows) * double(kHead) * double(kSelCap) * double(kDim) / 1e9;

        std::vector<double> arm_ms(arms.size(), 0.0);
        std::vector<float> arm_err(arms.size(), 0.0f);
        std::vector<int> arm_nonfin(arms.size(), 0);

        constexpr int kWarm = 2;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            if (arm.kind == 4 && nv4_layers.empty()) continue;

            if (arm.kind == 2 || arm.kind == 3) p::metal_qsa_a10_q8_mpp_set_override(1);
            if (arm.kind == 4) p::metal_qsa_a10_nvfp4_mpp_set_override(1);

            // Warmup compiles pipelines & populates lazy rings BEFORE the SLC flush
            for (int w = 0; w < kWarm; ++w) {
                run_one_step(arm, w % n_slices, d_out.as<float>(), d_xh.ptr);
            }
            ck(g::stream_synchronize(s));

            // Explicit 1.0 GiB SLC flush before EVERY timed arm
            flush_slc(s, d_flush, flush_val);

            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < n_reps; ++rep) {
                run_one_step(arm, rep % n_slices, d_out.as<float>(), d_xh.ptr);
            }
            ck(g::stream_synchronize(s));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count() / double(n_reps);

            if (arm.kind == 2 || arm.kind == 3) p::metal_qsa_a10_q8_mpp_set_override(-1);
            if (arm.kind == 4) p::metal_qsa_a10_nvfp4_mpp_set_override(-1);

            arm_ms[ai] = ms;

            // Parity check on last_slice output
            if (arm.kind == 3) {
                auto gxh_u16 = d_xh.read<uint16_t>(out_n);
                std::vector<float> gxh(out_n);
                for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                const ErrStats es = compute_err(gxh, ref_gated);
                arm_err[ai] = es.max_abs;
                arm_nonfin[ai] = es.nonfin;
                if (es.nonfin > 0) br.nonfin += es.nonfin;
                if (es.nonfin != 0 || es.rel > 2.5e-3f) {
                    std::printf("  FAIL bench parity %s: nonfin=%d max_abs=%.3e rel=%.3e\n",
                                arm.name, es.nonfin, es.max_abs, es.rel);
                    ++br.bad;
                }
            } else if (arm.kind == 4) {
                const auto got = d_out.read<float>(out_n);
                const ErrStats es = compute_err(got, nv4_ref_out);
                arm_err[ai] = es.max_abs;
                arm_nonfin[ai] = es.nonfin;
                if (es.nonfin > 0) br.nonfin += es.nonfin;
                if (es.nonfin != 0 || es.max_abs >= 2e-3f) {
                    std::printf("  FAIL bench parity %s: nonfin=%d max_abs=%.3e\n",
                                arm.name, es.nonfin, es.max_abs);
                    ++br.bad;
                }
            } else {
                const auto got = d_out.read<float>(out_n);
                const ErrStats es = compute_err(got, ref_f32);
                arm_err[ai] = es.max_abs;
                arm_nonfin[ai] = es.nonfin;
                br.worst_abs = std::max(br.worst_abs, es.max_abs);
                if (es.nonfin > 0) br.nonfin += es.nonfin;
                if (es.nonfin != 0 || es.max_abs >= 2e-3f) {
                    std::printf("  FAIL bench parity %s: nonfin=%d max_abs=%.3e\n",
                                arm.name, es.nonfin, es.max_abs);
                    ++br.bad;
                }
            }
        }

        const double a1_ms = arm_ms.front();
        const double a2_ms = arm_ms.back();
        const double base_avg = 0.5 * (a1_ms + a2_ms);
        const double drift_pct = (base_avg > 0.0) ? (100.0 * std::fabs(a1_ms - a2_ms) / base_avg) : 0.0;

        BenchSummaryRow srow{};
        srow.pole = pole_name;
        srow.rows = rows;
        srow.kv_gib = total_kv_gib;
        srow.base_avg_ms = base_avg;
        srow.drift_pct = drift_pct;
        srow.q8_best_qdev_ms = 1e30;

        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            if (arm.kind == 4 && nv4_layers.empty()) continue;
            const double ms = arm_ms[ai];
            const double kv_gb = (arm.kind == 4) ? logical_nv4_gb : logical_q8_gb;
            const double gbps = kv_gb / (ms * 1e-3);
            const double tflops = (logical_gflops * 1e-3) / (ms * 1e-3);
            const double sp = base_avg / ms;
            std::printf("  %-26s : %7.3f ms/step | %6.1f GB/s | %5.2f TF/s | %5.2fx vs (A1+A2)/2 | max_abs=%.2e%s\n",
                        arm.name, ms, gbps, tflops, sp, arm_err[ai],
                        (arm.kind == 3) ? " (xh)" : (arm.kind == 4) ? " (nvfp4)" : "");
            if (arm.kind == 1) {
                srow.worst_abs = std::max(srow.worst_abs, arm_err[ai]);
                if (ms < srow.q8_best_qdev_ms) {
                    srow.q8_best_qdev_ms = ms;
                    srow.q8_best_qdev_name = arm.name;
                }
            } else if (arm.kind == 2) {
                srow.worst_abs = std::max(srow.worst_abs, arm_err[ai]);
                srow.q8_auto_ms = ms;
            } else if (arm.kind == 3) {
                srow.q8_auto_xh_ms = ms;
            } else if (arm.kind == 4) {
                srow.nvfp4_auto_ms = ms;
            }
        }
        srow.speedup_auto = (srow.q8_auto_ms > 0.0) ? (base_avg / srow.q8_auto_ms) : 0.0;
        srow.speedup_best = (srow.q8_best_qdev_ms < 1e20) ? (base_avg / srow.q8_best_qdev_ms) : 0.0;
        std::printf("  --> Baseline A1=%.3f ms, A2=%.3f ms, Avg=%.3f ms, A1/A2 drift=%.2f%%\n",
                    a1_ms, a2_ms, base_avg, drift_pct);
        if (srow.nvfp4_auto_ms > 0.0) {
            std::printf("  --> Direct Q8 vs NVFP4 delta (same 16 disjoint slices): q8_auto=%.3f ms, nvfp4_auto=%.3f ms, delta=%+.3f ms\n",
                        srow.q8_auto_ms, srow.nvfp4_auto_ms, srow.q8_auto_ms - srow.nvfp4_auto_ms);
        }

        br.rows.push_back(srow);
        p::q4_qsa_a10_q8_mpp_release_stream(s);
        p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
    };

    // Pole 1: 4x128K R=32 Shared-128K CoW DRAM-COLD (16 disjoint 8K slices across 128K prefix, 0% inter-rep SLC reuse)
    run_pole("P1: 4x128K R=32 Shared-128K CoW (DRAM-COLD)",
             /*n_seqs=*/4, /*rows_per_seq=*/8,
             /*pfx_len=*/131072, /*n_pfx_per_layer=*/1,
             /*n_slices=*/16, /*slice_len=*/8192, /*n_reps=*/16,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_qdev_s8",          1,  8},
                 {"q8_mpp_qdev_s16",         1, 16},
                 {"q8_mpp_qdev_s32",         1, 32},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"nvfp4_mpp_host_try_auto", 4,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/true);

    // Pole 2: 4x128K R=32 Cold-Indep CoW DRAM-COLD (4 distinct 32K prefixes/layer x 10L = 1.33 GiB, 8x4K slices x 2 sweeps = 16 reps)
    run_pole("P2: 4x128K R=32 Cold-Indep-32K CoW (DRAM-COLD)",
             /*n_seqs=*/4, /*rows_per_seq=*/8,
             /*pfx_len=*/32768, /*n_pfx_per_layer=*/4,
             /*n_slices=*/8, /*slice_len=*/4096, /*n_reps=*/16,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_qdev_s8",          1,  8},
                 {"q8_mpp_qdev_s16",         1, 16},
                 {"q8_mpp_qdev_s32",         1, 32},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/false);

    // Pole 3a: 64x4K R=256 Shared-4K CoW (SLC-warm realistic shared-prefix)
    run_pole("P3a: 64x4K R=256 Shared-4K CoW (SLC-warm)",
             /*n_seqs=*/64, /*rows_per_seq=*/4,
             /*pfx_len=*/4096, /*n_pfx_per_layer=*/1,
             /*n_slices=*/1, /*slice_len=*/4096, /*n_reps=*/12,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s1",          1,  1},
                 {"q8_mpp_qdev_s2",          1,  2},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/false);

    // Pole 3b: 64x4K R=256 Cold-Indep-4K DRAM-COLD (64 independent 4K prefixes x 10L = 2.70 GiB > 14x SLC)
    run_pole("P3b: 64x4K R=256 Cold-Indep-4K CoW (DRAM-COLD)",
             /*n_seqs=*/64, /*rows_per_seq=*/4,
             /*pfx_len=*/4096, /*n_pfx_per_layer=*/64,
             /*n_slices=*/1, /*slice_len=*/4096, /*n_reps=*/12,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s1",          1,  1},
                 {"q8_mpp_qdev_s2",          1,  2},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/false);

    // Pole 4a: R=344 (43x8) Shared-4K CoW
    run_pole("P4a: 43x8 R=344 Shared-4K CoW (SLC-warm)",
             /*n_seqs=*/43, /*rows_per_seq=*/8,
             /*pfx_len=*/4096, /*n_pfx_per_layer=*/1,
             /*n_slices=*/1, /*slice_len=*/4096, /*n_reps=*/12,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s1",          1,  1},
                 {"q8_mpp_qdev_s2",          1,  2},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/false);

    // Pole 4b: R=344 (43x8) Cold-Indep-4K DRAM-COLD (43 independent 4K prefixes x 10L = 1.81 GiB > 9x SLC)
    run_pole("P4b: 43x8 R=344 Cold-Indep-4K CoW (DRAM-COLD)",
             /*n_seqs=*/43, /*rows_per_seq=*/8,
             /*pfx_len=*/4096, /*n_pfx_per_layer=*/43,
             /*n_slices=*/1, /*slice_len=*/4096, /*n_reps=*/12,
             {
                 {"baseline_q8_chunk32_A1",  0,  0},
                 {"q8_mpp_qdev_s1",          1,  1},
                 {"q8_mpp_qdev_s2",          1,  2},
                 {"q8_mpp_qdev_s4",          1,  4},
                 {"q8_mpp_host_try_auto",    2,  0},
                 {"q8_mpp_host_try_xh_auto", 3,  0},
                 {"baseline_q8_chunk32_A2",  0,  0},
             },
             /*include_nvfp4=*/false);

    return br;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_parity = true;
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) {
            run_parity = true;
            run_bench = false;
        } else if (std::strcmp(argv[i], "--bench-only") == 0) {
            run_parity = false;
            run_bench = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            run_parity = true;
            run_bench = true;
        } else {
            std::printf("Usage: %s [--parity-only | --bench-only | --bench]\n", argv[0]);
            return 2;
        }
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::hw_topo().is_apple10;
    std::mt19937 rng(0x51A108u);

    ParityReport prep{};
    if (run_parity) {
        prep = run_parity_suite(s, rng, is_a10);
    }

    BenchReport brep{};
    if (run_bench) {
        brep = run_cold_pool_bench(s, rng, is_a10);
    }

    if (run_bench && !brep.rows.empty()) {
        std::printf("\n========================================================================================================\n");
        std::printf("GATE 0 SUMMARY TABLE (10-Layer Q8_0 QSA Attend, M5 / Apple10 Metal 4 MPP)\n");
        std::printf("========================================================================================================\n");
        std::printf("%-46s | %6s | %7s | %7s | %7s | %6s | %6s | %8s\n",
                    "Pole", "KV GiB", "Base ms", "Auto ms", "Best ms", "Auto x", "Drift%", "MaxAbs");
        std::printf("--------------------------------------------------------------------------------------------------------\n");
        for (const auto& r : brep.rows) {
            std::printf("%-46s | %6.2f | %7.3f | %7.3f | %7.3f | %5.2fx | %5.2f%% | %.2e\n",
                        r.pole.c_str(), r.kv_gib, r.base_avg_ms, r.q8_auto_ms,
                        r.q8_best_qdev_ms, r.speedup_auto, r.drift_pct, r.worst_abs);
        }
        std::printf("========================================================================================================\n");

        // Evaluate the 3 hard Gate 0 kill thresholds
        const auto& p1  = brep.rows[0];  // 4x128K R=32 Shared-128K DRAM-COLD
        const auto& p2  = brep.rows[1];  // 4x128K R=32 Cold-Indep-32K DRAM-COLD
        const auto& p3a = brep.rows[2];  // 64x4K R=256 Shared-4K
        const auto& p3b = brep.rows[3];  // 64x4K R=256 Cold-Indep-4K DRAM-COLD

        const double q8_nv4_delta_ms = (p1.nvfp4_auto_ms > 0.0) ? (p1.q8_auto_ms - p1.nvfp4_auto_ms) : 1e9;
        const bool t1_shared_ok = (p1.speedup_auto >= 1.40) || (q8_nv4_delta_ms <= 0.35);
        const bool t1_indep_ok  = (p2.speedup_auto >= 1.40);
        const bool t1_ok        = t1_shared_ok;
        const bool t2_shared_ok = (p3a.speedup_auto >= 1.80);
        const bool t2_indep_ok  = (p3b.speedup_auto >= 1.80);
        const bool t2_ok        = t2_shared_ok && t2_indep_ok;
        const float overall_max_abs = std::max(prep.global_worst_abs, brep.worst_abs);
        const int overall_nonfin = prep.total_nonfin + brep.nonfin;
        const bool t3_ok = (prep.bad == 0) && (brep.bad == 0) && (overall_nonfin == 0) && (overall_max_abs < 2e-3f);
        const bool gate0_pass = t1_ok && t2_ok && t3_ok;

        std::printf("Kill Threshold 1 (4x128K R=32 >= 1.40x OR q8-nvfp4 <= 0.35 ms) : %s "
                    "(P1 Shared=%.2fx, q8-nvfp4=%+.3f ms | P2 Indep=%.2fx [%s])\n",
                    t1_ok ? "PASS" : "FAIL", p1.speedup_auto, q8_nv4_delta_ms,
                    p2.speedup_auto, t1_indep_ok ? "PASS" : "INFO");
        std::printf("Kill Threshold 2 (64x4K R=256 >= 1.80x)                        : %s "
                    "(P3a Shared=%.2fx [%s], P3b Cold-Indep=%.2fx [%s])\n",
                    t2_ok ? "PASS" : "FAIL",
                    p3a.speedup_auto, t2_shared_ok ? "PASS" : "FAIL",
                    p3b.speedup_auto, t2_indep_ok ? "PASS" : "FAIL");
        std::printf("Kill Threshold 3 (FP32 parity < 2e-3 & 0 NaN/Inf)              : %s "
                    "(max_abs=%.3e, nonfin=%d%s)\n",
                    t3_ok ? "PASS" : "FAIL", overall_max_abs, overall_nonfin,
                    run_parity ? "" : ", bench-only");
        std::printf("GATE0_VERDICT=%s\n", gate0_pass ? "PASS" : "FAIL");
    }

    p::q4_qsa_a10_q8_mpp_release_stream(s);
    p::q4_qsa_a10_nvfp4_mpp_release_stream(s);
    ck(g::stream_destroy(s));

    const int total_bad = prep.bad + brep.bad;
    return total_bad ? 1 : 0;
}
