// metal/poly_tests/muse_q4k_parity_common.hpp - Shared helpers for Apple10 Metal 4
// MuseGlimmer Q4_K Wide-M and TileQ4K_N16 parity & microbenchmark tests.
#pragma once

#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/df2_batch_a10.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "mmq.hpp"
#include "muse_state_fingerprint.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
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
#include <utility>
#include <vector>

namespace strata::poly::muse_q4k_test {

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

inline constexpr int kQ4kType = 12;
inline constexpr int kHd = 128;
inline constexpr int kAttnChunk = 64;
inline constexpr int kMaxAttnChunks = 33;

struct ResetAllOverrides {
    ~ResetAllOverrides() {
        p::metal_dense_a10_q4k_wide_set_override(-1);
        p::metal_dense_a10_q4k_hoist_set_override(-1);
        p::metal_dense_a10_set_override(-1);
        p::set_muse_planar_q4k_n16_for_test(-1);
        p::set_muse_planar_q4k_n16_head_for_test(-1);
        p::metal_muse_q4k_w4_set_override(-1);
        p::metal_df2_batch_a10_mpp_set_override(-1);
        md::df2_a10_set_override(-1);
        md::df2_a10_q4_set_override(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
        g::metal::set_optimize(true);
    }
};

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nonfin = 0;
};

inline ErrorStats compute_stats(const float* got, const double* ref, size_t n) {
    ErrorStats st{};
    double err2 = 0.0;
    double ref2 = 0.0;
    double got2 = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float gv = got[i];
        if (!std::isfinite(gv)) {
            ++st.nonfin;
            continue;
        }
        const double g = double(gv);
        const double r = ref[i];
        const double d = std::fabs(g - r);
        st.max_abs = std::max(st.max_abs, d);
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    st.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    if (got2 > 0.0 && ref2 > 0.0) st.cos_sim = dot / (std::sqrt(got2) * std::sqrt(ref2));
    else if (got2 == 0.0 && ref2 == 0.0) st.cos_sim = 1.0;
    else st.cos_sim = 0.0;
    return st;
}

inline ErrorStats compute_stats_f32(const float* got, const float* ref, size_t n) {
    std::vector<double> rd(n);
    for (size_t i = 0; i < n; ++i) rd[i] = double(ref[i]);
    return compute_stats(got, rd.data(), n);
}

inline std::vector<float> rand_f32(size_t n, std::mt19937& rng, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

inline std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = ggml_fp32_to_fp16(std::clamp(src[i], -65504.0f, 65504.0f));
    }
    return dst;
}

inline std::vector<float> f16_to_f32_vec(const std::vector<uint16_t>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
    return dst;
}

// Quantize up to `unique_rows` distinct Q4_K rows and tile cyclically to `no` rows.
// Using a prime unique_rows (e.g. 1021) for very large matrices (no >= 19968) keeps every
// 16-col and 32-col tile distinct while enabling 100% full-matrix exact FP64 verification in ms.
struct QuantMatrixQ4k {
    int ni = 0;
    int no = 0;
    int unique_rows = 0;
    size_t row_b = 0;
    std::vector<uint8_t> raw;
    std::vector<float> deq_unique;  // [unique_rows, ni]
    std::unique_ptr<Buffer> d_w;

    void init(int n_in, int n_out, int max_unique, std::mt19937& rng) {
        ni = n_in;
        no = n_out;
        unique_rows = std::min(n_out, max_unique);
        row_b = q::row_bytes(kQ4kType, ni);
        ggml_quantize_init(GGML_TYPE_Q4_K);
        std::vector<uint8_t> uniq_raw(size_t(unique_rows) * row_b);
        std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
        std::vector<float> chunk(size_t(std::min(unique_rows, 256)) * size_t(ni));
        std::vector<float> imp(size_t(ni), 1.0f);
        for (int r0 = 0; r0 < unique_rows; r0 += 256) {
            const int rc = std::min(256, unique_rows - r0);
            for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, chunk.data(),
                                uniq_raw.data() + size_t(r0) * row_b, 0, rc, ni, imp.data());
        }
        const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
        deq_unique.resize(size_t(unique_rows) * size_t(ni));
        for (int r = 0; r < unique_rows; ++r) {
            traits->to_float(uniq_raw.data() + size_t(r) * row_b,
                             deq_unique.data() + size_t(r) * size_t(ni), ni);
        }
        raw.resize(size_t(no) * row_b);
        for (int o = 0; o < no; ++o) {
            const int src_r = o % unique_rows;
            std::memcpy(raw.data() + size_t(o) * row_b,
                        uniq_raw.data() + size_t(src_r) * row_b, row_b);
        }
        d_w = std::make_unique<Buffer>(raw.size());
        d_w->put(raw.data(), raw.size());
    }

    // Exact FP64 reference over FP16-rounded activations (matches pure-FP16 activation contract).
    std::vector<double> ref_gemm_f64(const std::vector<float>& x_f16_as_f32, int rows, float scale = 1.0f) const {
        std::vector<double> uniq_y(size_t(rows) * size_t(unique_rows), 0.0);
        for (int u = 0; u < unique_rows; ++u) {
            const float* wu = deq_unique.data() + size_t(u) * size_t(ni);
            for (int r = 0; r < rows; ++r) {
                const float* xr = x_f16_as_f32.data() + size_t(r) * size_t(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) acc += double(wu[k]) * double(xr[k]);
                uniq_y[size_t(r) * size_t(unique_rows) + size_t(u)] = acc * double(scale);
            }
        }
        std::vector<double> out(size_t(rows) * size_t(no), 0.0);
        for (int r = 0; r < rows; ++r) {
            const double* uy = uniq_y.data() + size_t(r) * size_t(unique_rows);
            double* oy = out.data() + size_t(r) * size_t(no);
            for (int o = 0; o < no; ++o) oy[o] = uy[o % unique_rows];
        }
        return out;
    }
};

}  // namespace strata::poly::muse_q4k_test
