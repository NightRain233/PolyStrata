// terminal/tools/omni/t2w_dit.mm - MiniCPM-o 5.5 Token2Wav DiT Flow Matching estimator.
//
// Compiles as Objective-C++ on Apple platforms (Metal FP16/FP32 MPSMatrixMultiplication + MSL + Accelerate)
// and as plain C++17 on non-Apple platforms (portable CPU fallback). Zero ggml runtime dependency.
#include "t2w_dit.hpp"

#include "gguf_lite.h"
#include "vit_f16.h"

#if defined(STRATA_OMNI_CUDA)
#include "t2w_dit_cuda.hpp"
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

#if defined(__APPLE__) && defined(__OBJC__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata_omni {

namespace {

constexpr int kMelDim = 80;
constexpr int kInProjDim = 320;
constexpr int kHiddenDim = 512;
constexpr int kNumLayers = 16;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kKvDim = 128;         // 2 * head_dim (K[0..63], V[64..127])
constexpr int kQkvDim = 1536;       // 3 * hidden_dim
constexpr int kConvKernel = 3;
constexpr int kConvPad = 2;         // kConvKernel - 1
constexpr int kConvInDim = 1536;    // kConvKernel * hidden_dim
constexpr int kMlpDim = 2048;
constexpr int kAdaBlockDim = 4608;  // 9 * hidden_dim
constexpr int kAdaFinalDim = 1024;  // 2 * hidden_dim
constexpr int kTimeFreqDim = 256;
constexpr int kHistoryFrames = 100;
constexpr int kMaxChunkT = 64;
constexpr int kMaxPromptFrames = 4096;
constexpr int kMaxTimesteps = 64;
constexpr int kBatch = 2;

constexpr float kCfgRate = 0.7f;
constexpr float kDitLnEps = 1e-6f;
constexpr float kSubLnEps = 1e-5f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kSqrt2OverPi = 0.7978845608028654f;

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float mish_cpu(float z) {
    if (z > 20.0f) return z;
    if (z < -20.0f) return z * std::exp(z);
    return z * std::tanh(std::log1p(std::exp(z)));
}

inline float gelu_tanh_cpu(float z) {
    if (z > 10.0f) return z;
    if (z < -10.0f) return 0.0f;
    const float arg = kSqrt2OverPi * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + std::tanh(arg));
}

// Y[M, N] = X[M, K] @ W[N, K]^T (all row-major FP32).
void cpu_gemm_nt(int M, int N, int K, const float* X, const float* W, float* Y) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, X, K, W, K, 0.0f, Y, N);
#else
    for (int m = 0; m < M; ++m) {
        const float* xrow = X + static_cast<size_t>(m) * K;
        float* yrow = Y + static_cast<size_t>(m) * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float* w0 = W + static_cast<size_t>(n + 0) * K;
            const float* w1 = W + static_cast<size_t>(n + 1) * K;
            const float* w2 = W + static_cast<size_t>(n + 2) * K;
            const float* w3 = W + static_cast<size_t>(n + 3) * K;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = xrow[k];
                s0 += xv * w0[k];
                s1 += xv * w1[k];
                s2 += xv * w2[k];
                s3 += xv * w3[k];
            }
            yrow[n + 0] = s0;
            yrow[n + 1] = s1;
            yrow[n + 2] = s2;
            yrow[n + 3] = s3;
        }
        for (; n < N; ++n) {
            const float* wn = W + static_cast<size_t>(n) * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += xrow[k] * wn[k];
            yrow[n] = s;
        }
    }
#endif
}

void add_gated_res_cpu(float* h, const float* y, const float* bias, const float* gate, int M, int D) {
    for (int m = 0; m < M; ++m) {
        float* hr = h + static_cast<size_t>(m) * D;
        const float* yr = y + static_cast<size_t>(m) * D;
        for (int c = 0; c < D; ++c) hr[c] += gate[c] * (yr[c] + bias[c]);
    }
}

void layernorm_mod_cpu(const float* x, const float* shift, const float* scale,
                       float* out, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = out + static_cast<size_t>(m) * D;
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += xr[i];
        const double mean = sum / D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / D) + eps);
        for (int i = 0; i < D; ++i) {
            yr[i] = (xr[i] - mean_f) * inv_std * (1.0f + scale[i]) + shift[i];
        }
    }
}

void qkv_bias_norm_cpu(const float* qkv, const float* qkv_b,
                       const float* q_nw, const float* q_nb,
                       const float* k_nw, const float* k_nb,
                       float* q_out, float* k_out, float* v_out, int M) {
    for (int m = 0; m < M; ++m) {
        const float* qr = qkv + static_cast<size_t>(m) * kQkvDim;
        const float* kr = qr + kHiddenDim;
        const float* vr = qr + 2 * kHiddenDim;
        float* qo = q_out + static_cast<size_t>(m) * kHiddenDim;
        float* ko = k_out + static_cast<size_t>(m) * kHiddenDim;
        float* vo = v_out + static_cast<size_t>(m) * kHiddenDim;
        for (int h = 0; h < kNumHeads; ++h) {
            const int cb = h * kHeadDim;
            double qsum = 0.0, ksum = 0.0;
            float qtmp[kHeadDim], ktmp[kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) {
                qtmp[d] = qr[cb + d] + qkv_b[cb + d];
                ktmp[d] = kr[cb + d] + qkv_b[kHiddenDim + cb + d];
                qsum += qtmp[d];
                ksum += ktmp[d];
                vo[cb + d] = vr[cb + d] + qkv_b[2 * kHiddenDim + cb + d];
            }
            const double qmean = qsum / kHeadDim, kmean = ksum / kHeadDim;
            double qvar = 0.0, kvar = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const double qd = qtmp[d] - qmean, kd = ktmp[d] - kmean;
                qvar += qd * qd;
                kvar += kd * kd;
            }
            const float qm = static_cast<float>(qmean), km = static_cast<float>(kmean);
            const float qi = 1.0f / std::sqrt(static_cast<float>(qvar / kHeadDim) + kSubLnEps);
            const float ki = 1.0f / std::sqrt(static_cast<float>(kvar / kHeadDim) + kSubLnEps);
            for (int d = 0; d < kHeadDim; ++d) {
                qo[cb + d] = (qtmp[d] - qm) * qi * q_nw[d] + q_nb[d];
                ko[cb + d] = (ktmp[d] - km) * ki * k_nw[d] + k_nb[d];
            }
        }
    }
}

void bias_ln_mish_cpu(const float* in_buf, const float* conv_b,
                      const float* ln_w, const float* ln_b, float* out_buf, int M) {
    float tmp[kHiddenDim];
    for (int m = 0; m < M; ++m) {
        const float* xr = in_buf + static_cast<size_t>(m) * kHiddenDim;
        float* yr = out_buf + static_cast<size_t>(m) * kHiddenDim;
        double sum = 0.0;
        for (int c = 0; c < kHiddenDim; ++c) {
            tmp[c] = xr[c] + conv_b[c];
            sum += tmp[c];
        }
        const double mean = sum / kHiddenDim;
        double var = 0.0;
        for (int c = 0; c < kHiddenDim; ++c) {
            const double d = tmp[c] - mean;
            var += d * d;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / kHiddenDim) + kSubLnEps);
        for (int c = 0; c < kHiddenDim; ++c) {
            yr[c] = mish_cpu((tmp[c] - mean_f) * inv_std * ln_w[c] + ln_b[c]);
        }
    }
}

void conv_im2col_and_update_cpu(const float* x, float* cache, float* col, int T) {
    const size_t row_bytes = static_cast<size_t>(kHiddenDim) * sizeof(float);
    for (int b = 0; b < kBatch; ++b) {
        float* cb = cache + static_cast<size_t>(b * kConvPad) * kHiddenDim;
        const float* xb = x + static_cast<size_t>(b * T) * kHiddenDim;
        for (int t = 0; t < T; ++t) {
            float* col_row = col + static_cast<size_t>(b * T + t) * kConvInDim;
            const float* s0 = (t == 0) ? (cb + 0 * kHiddenDim)
                            : ((t == 1) ? (cb + 1 * kHiddenDim)
                                        : (xb + static_cast<size_t>(t - 2) * kHiddenDim));
            const float* s1 = (t == 0) ? (cb + 1 * kHiddenDim)
                                       : (xb + static_cast<size_t>(t - 1) * kHiddenDim);
            std::memcpy(col_row + 0 * kHiddenDim, s0, row_bytes);
            std::memcpy(col_row + 1 * kHiddenDim, s1, row_bytes);
            std::memcpy(col_row + 2 * kHiddenDim, xb + static_cast<size_t>(t) * kHiddenDim, row_bytes);
        }
        if (T >= 2) {
            std::memcpy(cb + 0 * kHiddenDim, xb + static_cast<size_t>(T - 2) * kHiddenDim, row_bytes);
            std::memcpy(cb + 1 * kHiddenDim, xb + static_cast<size_t>(T - 1) * kHiddenDim, row_bytes);
        } else {
            std::memcpy(cb + 0 * kHiddenDim, cb + 1 * kHiddenDim, row_bytes);
            std::memcpy(cb + 1 * kHiddenDim, xb, row_bytes);
        }
    }
}

void attn_and_update_cpu(const float* q, const float* k_new, const float* v_new,
                         float* att_cache_layer, float* out, std::vector<float>& scores,
                         int T, int T_cache, int hist_len, int cache_cap) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const int T_tot = T + T_cache;
    const int start_f = cache_cap - T_cache;
    if (static_cast<int>(scores.size()) < T_tot) scores.resize(static_cast<size_t>(T_tot));

    for (int b = 0; b < kBatch; ++b) {
        const float* qb = q + static_cast<size_t>(b * T) * kHiddenDim;
        const float* kb = k_new + static_cast<size_t>(b * T) * kHiddenDim;
        const float* vb = v_new + static_cast<size_t>(b * T) * kHiddenDim;
        float* ob = out + static_cast<size_t>(b * T) * kHiddenDim;

        for (int h = 0; h < kNumHeads; ++h) {
            const int cb = h * kHeadDim;
            float* plane = att_cache_layer +
                           static_cast<size_t>(b * kNumHeads + h) * static_cast<size_t>(cache_cap) * kKvDim;

            for (int tq = 0; tq < T; ++tq) {
                const float* qh = qb + static_cast<size_t>(tq) * kHiddenDim + cb;
                float smax = -std::numeric_limits<float>::infinity();
                for (int tk = 0; tk < T; ++tk) {
                    const float* kh = kb + static_cast<size_t>(tk) * kHiddenDim + cb;
                    float dot = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kh[d];
                    const float s = dot * scale;
                    scores[static_cast<size_t>(tk)] = s;
                    if (s > smax) smax = s;
                }
                for (int c = 0; c < T_cache; ++c) {
                    const float* kh = plane + static_cast<size_t>(start_f + c) * kKvDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kh[d];
                    const float s = dot * scale;
                    scores[static_cast<size_t>(T + c)] = s;
                    if (s > smax) smax = s;
                }
                float ssum = 0.0f;
                for (int i = 0; i < T_tot; ++i) {
                    const float p = std::exp(scores[static_cast<size_t>(i)] - smax);
                    scores[static_cast<size_t>(i)] = p;
                    ssum += p;
                }
                const float inv_s = (ssum > 0.0f) ? (1.0f / ssum) : 0.0f;
                float* oh = ob + static_cast<size_t>(tq) * kHiddenDim + cb;
                std::memset(oh, 0, static_cast<size_t>(kHeadDim) * sizeof(float));
                for (int tk = 0; tk < T; ++tk) {
                    const float w = scores[static_cast<size_t>(tk)] * inv_s;
                    const float* vh = vb + static_cast<size_t>(tk) * kHiddenDim + cb;
                    for (int d = 0; d < kHeadDim; ++d) oh[d] += w * vh[d];
                }
                for (int c = 0; c < T_cache; ++c) {
                    const float w = scores[static_cast<size_t>(T + c)] * inv_s;
                    const float* vh = plane + static_cast<size_t>(start_f + c) * kKvDim + kHeadDim;
                    for (int d = 0; d < kHeadDim; ++d) oh[d] += w * vh[d];
                }
            }

            // O5 preserve_prompt=true cache update: keep pinned prompt in [100 .. cache_cap-1],
            // store [new(T), newest_old(keep_old)] right-aligned inside [0 .. 99].
            const int new_hist = std::min(hist_len + T, kHistoryFrames);
            const int keep_old = new_hist - T;
            const int src_old = kHistoryFrames - hist_len;
            const int dst_old = kHistoryFrames - new_hist + T;
            const int dst_new = kHistoryFrames - new_hist;
            if (dst_old > src_old && keep_old > 0) {
                std::memmove(plane + static_cast<size_t>(dst_old) * kKvDim,
                             plane + static_cast<size_t>(src_old) * kKvDim,
                             static_cast<size_t>(keep_old) * kKvDim * sizeof(float));
            }
            for (int tk = 0; tk < T; ++tk) {
                float* dst_row = plane + static_cast<size_t>(dst_new + tk) * kKvDim;
                std::memcpy(dst_row, kb + static_cast<size_t>(tk) * kHiddenDim + cb,
                            static_cast<size_t>(kHeadDim) * sizeof(float));
                std::memcpy(dst_row + kHeadDim, vb + static_cast<size_t>(tk) * kHiddenDim + cb,
                            static_cast<size_t>(kHeadDim) * sizeof(float));
            }
        }
    }
}

std::string sample_tensor_names(const strata_vit::Gguf& gg) {
    std::string out;
    const auto& ts = gg.tensors();
    const size_t n = std::min<size_t>(ts.size(), 8);
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) out += ", ";
        out += ts[i].name;
    }
    return out;
}

bool dims_all_positive(const strata_vit::GgufTensorInfo& t) {
    if (t.ne.empty()) return false;
    for (int64_t d : t.ne) {
        if (d <= 0) return false;
    }
    return true;
}

bool read_vec_f32(const strata_vit::Gguf& gg, const std::string& name, int expected_n,
                  std::vector<float>& dst, std::string& err) {
    const auto* t = gg.tensor(name);
    if (!t) {
        err = "T2wDit gguf missing tensor: " + name + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (!dims_all_positive(*t) || t->ne[0] != expected_n || t->nelem() != expected_n) {
        err = "T2wDit gguf tensor " + name + " shape mismatch (expected [" + std::to_string(expected_n) + "])";
        return false;
    }
    dst.resize(static_cast<size_t>(expected_n));
    return gg.read_f32(*t, dst.data(), err);
}

bool read_mat_f32(const strata_vit::Gguf& gg, const std::string& name, int expected_in, int expected_out,
                  std::vector<float>& dst, std::string& err) {
    const auto* t = gg.tensor(name);
    if (!t) {
        err = "T2wDit gguf missing matrix: " + name + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (!dims_all_positive(*t) || t->ne.size() != 2 ||
        t->ne[0] != expected_in || t->ne[1] != expected_out) {
        err = "T2wDit gguf matrix " + name + " shape mismatch (expected [" +
              std::to_string(expected_in) + ", " + std::to_string(expected_out) + "])";
        return false;
    }
    dst.resize(static_cast<size_t>(expected_out) * static_cast<size_t>(expected_in));
    return gg.read_f32(*t, dst.data(), err);
}

// Reads GGML Conv1d weight [K=3, Cin, Cout] and reorders [oc, ic, k] -> [oc, k, ic].
bool read_conv3_kic_f32(const strata_vit::Gguf& gg, const std::string& name, int expected_in, int expected_out,
                        std::vector<float>& dst, std::string& err) {
    const auto* t = gg.tensor(name);
    if (!t) {
        err = "T2wDit gguf missing conv weight: " + name + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (!dims_all_positive(*t) || t->ne.size() != 3 ||
        t->ne[0] != kConvKernel || t->ne[1] != expected_in || t->ne[2] != expected_out) {
        err = "T2wDit gguf conv weight " + name + " shape mismatch (expected [3, " +
              std::to_string(expected_in) + ", " + std::to_string(expected_out) + "])";
        return false;
    }
    const size_t total = static_cast<size_t>(expected_out) * expected_in * kConvKernel;
    std::vector<float> raw(total);
    if (!gg.read_f32(*t, raw.data(), err)) return false;
    dst.resize(total);
    for (int oc = 0; oc < expected_out; ++oc) {
        const size_t oc_off = static_cast<size_t>(oc) * expected_in * kConvKernel;
        for (int ic = 0; ic < expected_in; ++ic) {
            for (int k = 0; k < kConvKernel; ++k) {
                dst[oc_off + static_cast<size_t>(k) * expected_in + ic] =
                    raw[oc_off + static_cast<size_t>(ic) * kConvKernel + k];
            }
        }
    }
    return true;
}

struct BlockWeightsHost {
    std::vector<float> qkv_w, qkv_b;
    std::vector<float> q_nw, q_nb, k_nw, k_nb;
    std::vector<float> proj_w, proj_b;
    std::vector<float> conv1_w, conv1_b;
    std::vector<float> conv_ln_w, conv_ln_b;
    std::vector<float> conv2_w, conv2_b;
    std::vector<float> fc1_w, fc1_b;
    std::vector<float> fc2_w, fc2_b;
};

bool load_block_weights(const strata_vit::Gguf& gg, int layer, BlockWeightsHost& blk, std::string& err) {
    const std::string lp = "estimator.blocks." + std::to_string(layer) + ".";
    std::vector<float> qw, kw, vw, qb, kb, vb;
    if (!read_mat_f32(gg, lp + "attn.to_q.weight", kHiddenDim, kHiddenDim, qw, err) ||
        !read_vec_f32(gg, lp + "attn.to_q.bias", kHiddenDim, qb, err) ||
        !read_mat_f32(gg, lp + "attn.to_k.weight", kHiddenDim, kHiddenDim, kw, err) ||
        !read_vec_f32(gg, lp + "attn.to_k.bias", kHiddenDim, kb, err) ||
        !read_mat_f32(gg, lp + "attn.to_v.weight", kHiddenDim, kHiddenDim, vw, err) ||
        !read_vec_f32(gg, lp + "attn.to_v.bias", kHiddenDim, vb, err)) {
        return false;
    }
    const size_t mat_n = static_cast<size_t>(kHiddenDim) * kHiddenDim;
    blk.qkv_w.resize(3 * mat_n);
    std::memcpy(blk.qkv_w.data() + 0 * mat_n, qw.data(), mat_n * sizeof(float));
    std::memcpy(blk.qkv_w.data() + 1 * mat_n, kw.data(), mat_n * sizeof(float));
    std::memcpy(blk.qkv_w.data() + 2 * mat_n, vw.data(), mat_n * sizeof(float));
    blk.qkv_b.resize(kQkvDim);
    std::memcpy(blk.qkv_b.data() + 0 * kHiddenDim, qb.data(), kHiddenDim * sizeof(float));
    std::memcpy(blk.qkv_b.data() + 1 * kHiddenDim, kb.data(), kHiddenDim * sizeof(float));
    std::memcpy(blk.qkv_b.data() + 2 * kHiddenDim, vb.data(), kHiddenDim * sizeof(float));

    return read_vec_f32(gg, lp + "attn.q_norm.weight", kHeadDim, blk.q_nw, err) &&
           read_vec_f32(gg, lp + "attn.q_norm.bias", kHeadDim, blk.q_nb, err) &&
           read_vec_f32(gg, lp + "attn.k_norm.weight", kHeadDim, blk.k_nw, err) &&
           read_vec_f32(gg, lp + "attn.k_norm.bias", kHeadDim, blk.k_nb, err) &&
           read_mat_f32(gg, lp + "attn.proj.weight", kHiddenDim, kHiddenDim, blk.proj_w, err) &&
           read_vec_f32(gg, lp + "attn.proj.bias", kHiddenDim, blk.proj_b, err) &&
           read_conv3_kic_f32(gg, lp + "conv.block.1.weight", kHiddenDim, kHiddenDim, blk.conv1_w, err) &&
           read_vec_f32(gg, lp + "conv.block.1.bias", kHiddenDim, blk.conv1_b, err) &&
           read_vec_f32(gg, lp + "conv.block.3.weight", kHiddenDim, blk.conv_ln_w, err) &&
           read_vec_f32(gg, lp + "conv.block.3.bias", kHiddenDim, blk.conv_ln_b, err) &&
           read_conv3_kic_f32(gg, lp + "conv.block.6.weight", kHiddenDim, kHiddenDim, blk.conv2_w, err) &&
           read_vec_f32(gg, lp + "conv.block.6.bias", kHiddenDim, blk.conv2_b, err) &&
           read_mat_f32(gg, lp + "mlp.fc1.weight", kHiddenDim, kMlpDim, blk.fc1_w, err) &&
           read_vec_f32(gg, lp + "mlp.fc1.bias", kMlpDim, blk.fc1_b, err) &&
           read_mat_f32(gg, lp + "mlp.fc2.weight", kMlpDim, kHiddenDim, blk.fc2_w, err) &&
           read_vec_f32(gg, lp + "mlp.fc2.bias", kHiddenDim, blk.fc2_b, err);
}

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

inline uint16_t f32_to_f16_ieee(float f) {
    f = strata_vit::f16_clamp(f);
#if defined(__aarch64__) && defined(__clang__)
    const __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof u);
    return u;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x7f800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u | ((abs_x & 0x007fffffu) ? 0x0200u : 0u));
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = (abs_x >> 23) & 0xffu;
        const uint32_t man = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113u - exp;
        const uint32_t round_bit = 1u << (shift + 12u);
        const uint32_t sticky = (man & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t mant = man >> (shift + 13u);
        if ((man & round_bit) && (sticky || (mant & 1u))) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    const uint32_t exp = ((abs_x >> 23) - 127u + 15u);
    const uint32_t man = abs_x & 0x007fffffu;
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (man & 0x00000fffu) != 0u ? 1u : 0u;
    uint32_t mant = man >> 13;
    if ((man & round_bit) && (sticky || (mant & 1u))) {
        ++mant;
        if (mant == 0x0400u) {
            mant = 0;
            return static_cast<uint16_t>(sign | ((exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
#endif
}

struct PackedDitMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct PackedDitBlock {
    PackedDitMat qkv_w, proj_w, conv1_w, conv2_w, fc1_w, fc2_w;
    size_t qkv_b = 0, q_nw = 0, q_nb = 0, k_nw = 0, k_nb = 0, proj_b = 0;
    size_t conv1_b = 0, conv_ln_w = 0, conv_ln_b = 0, conv2_b = 0, fc1_b = 0, fc2_b = 0;
};

struct PackedDitLayout {
    PackedDitMat in_proj_w, final_w;
    size_t in_proj_b = 0, final_b = 0;
    std::vector<PackedDitBlock> blocks;
};

bool pack_dit_arenas(const strata_vit::Gguf& gg,
                     const std::vector<float>& in_w,
                     const std::vector<float>& in_b,
                     const std::vector<float>& fin_w,
                     const std::vector<float>& fin_b,
                     std::vector<uint8_t>& mat_f32_arena,
                     std::vector<uint8_t>& mat_f16_arena,
                     std::vector<uint8_t>& vec_arena,
                     PackedDitLayout& layout,
                     std::string& err) {
    // Pre-reserve exact FP16 block weight arena (~144 MiB) to avoid doubling reallocations.
    const size_t f16_block_bytes =
        (static_cast<size_t>(kQkvDim) * kHiddenDim +
         static_cast<size_t>(kHiddenDim) * kHiddenDim +
         2u * static_cast<size_t>(kHiddenDim) * kConvInDim +
         2u * static_cast<size_t>(kMlpDim) * kHiddenDim) * sizeof(uint16_t);
    mat_f16_arena.reserve(static_cast<size_t>(kNumLayers) * f16_block_bytes + 4096u);

    auto push_mat_f32 = [&](const std::vector<float>& w, int rows, int cols, PackedDitMat& dst) {
        const size_t off = align256(mat_f32_arena.size());
        const size_t bytes = w.size() * sizeof(float);
        mat_f32_arena.resize(off + bytes, 0);
        std::memcpy(mat_f32_arena.data() + off, w.data(), bytes);
        dst.offset = off;
        dst.rows = rows;
        dst.cols = cols;
    };
    auto push_mat_f16 = [&](const std::vector<float>& w, int rows, int cols, PackedDitMat& dst) {
        const size_t off = align256(mat_f16_arena.size());
        const size_t n = w.size();
        mat_f16_arena.resize(off + n * sizeof(uint16_t), 0);
        uint16_t* out = reinterpret_cast<uint16_t*>(mat_f16_arena.data() + off);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_ieee(w[i]);
        dst.offset = off;
        dst.rows = rows;
        dst.cols = cols;
    };
    auto push_vec = [&](const std::vector<float>& v, size_t& off_out) {
        const size_t off = align256(vec_arena.size());
        const size_t bytes = v.size() * sizeof(float);
        vec_arena.resize(off + bytes, 0);
        std::memcpy(vec_arena.data() + off, v.data(), bytes);
        off_out = off;
    };

    push_mat_f32(in_w, kHiddenDim, kInProjDim, layout.in_proj_w);
    push_vec(in_b, layout.in_proj_b);

    layout.blocks.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        BlockWeightsHost host_blk;
        if (!load_block_weights(gg, l, host_blk, err)) return false;
        PackedDitBlock& pblk = layout.blocks[static_cast<size_t>(l)];
        push_mat_f16(host_blk.qkv_w, kQkvDim, kHiddenDim, pblk.qkv_w);
        push_vec(host_blk.qkv_b, pblk.qkv_b);
        push_vec(host_blk.q_nw, pblk.q_nw);
        push_vec(host_blk.q_nb, pblk.q_nb);
        push_vec(host_blk.k_nw, pblk.k_nw);
        push_vec(host_blk.k_nb, pblk.k_nb);
        push_mat_f16(host_blk.proj_w, kHiddenDim, kHiddenDim, pblk.proj_w);
        push_vec(host_blk.proj_b, pblk.proj_b);
        push_mat_f16(host_blk.conv1_w, kHiddenDim, kConvInDim, pblk.conv1_w);
        push_vec(host_blk.conv1_b, pblk.conv1_b);
        push_vec(host_blk.conv_ln_w, pblk.conv_ln_w);
        push_vec(host_blk.conv_ln_b, pblk.conv_ln_b);
        push_mat_f16(host_blk.conv2_w, kHiddenDim, kConvInDim, pblk.conv2_w);
        push_vec(host_blk.conv2_b, pblk.conv2_b);
        push_mat_f16(host_blk.fc1_w, kMlpDim, kHiddenDim, pblk.fc1_w);
        push_vec(host_blk.fc1_b, pblk.fc1_b);
        push_mat_f16(host_blk.fc2_w, kHiddenDim, kMlpDim, pblk.fc2_w);
        push_vec(host_blk.fc2_b, pblk.fc2_b);
    }

    push_mat_f32(fin_w, kMelDim, kHiddenDim, layout.final_w);
    push_vec(fin_b, layout.final_b);
    return true;
}
#endif  // (__APPLE__ && __OBJC__) || STRATA_OMNI_CUDA

#if defined(__APPLE__) && defined(__OBJC__)

static const char* kDitMslSource = R"DITMSL(
#include <metal_stdlib>
using namespace metal;

struct DitCatArgs   { uint T; };
struct DitBiasArgs  { uint M; uint D; };
struct DitLnModArgs { uint M; uint D; float eps; };
struct DitQkvArgs   { uint M; uint H; uint HD; float eps; };
struct DitAttnArgs  { uint T; uint H; uint HD; uint T_cache; uint cache_cap; float scale; };
struct DitAttUpArgs { uint T; uint H; uint HD; uint hist_len; uint cache_cap; };
struct DitResArgs   { uint M; uint D; };
struct DitConvArgs  { uint T; uint D; };
struct DitLnActArgs { uint M; uint D; float eps; };
struct DitEulerArgs { uint T; uint C; float dt; float cfg; };

inline float mish_f32(float z) {
    if (z > 20.0f) return z;
    if (z < -20.0f) return z * metal::precise::exp(z);
    const float e = metal::precise::exp(z);
    const float sp = (z < -10.0f) ? (e - 0.5f * e * e) : metal::precise::log(1.0f + e);
    return z * metal::precise::tanh(sp);
}

inline float gelu_tanh_f32(float z) {
    if (z > 10.0f) return z;
    if (z < -10.0f) return 0.0f;
    const float arg = 0.7978845608028654f * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + metal::precise::tanh(arg));
}

inline float tg_reduce_sum(float val, uint lane, uint sg, uint nsg,
                           threadgroup float* sm, threadgroup float& s_out) {
    val = simd_sum(val);
    if (lane == 0u) sm[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < nsg) ? sm[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) s_out = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_out;
}

kernel void dit_build_in_cat_f32(
    device const float* x_tc [[buffer(0)]], device const float* mu_tc [[buffer(1)]],
    device const float* spk  [[buffer(2)]], device float*       x_cat [[buffer(3)]],
    constant DitCatArgs& a   [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint total = 2u * a.T * 320u;
    if (gid >= total) return;
    const uint row = gid / 320u;
    const uint col = gid - row * 320u;
    const uint b = row / a.T;
    const uint t = row - b * a.T;
    float v = 0.0f;
    if (col < 80u) {
        v = x_tc[t * 80u + col];
    } else if (b == 0u) {
        if (col < 160u) v = mu_tc[t * 80u + (col - 80u)];
        else if (col < 240u) v = spk[col - 160u];
    }
    x_cat[gid] = v;
}

kernel void dit_add_bias_f32(
    device float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
    constant DitBiasArgs& a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < a.M * a.D) y[gid] += bias[gid % a.D];
}

kernel void dit_ln_mod_f32(
    device const float* x [[buffer(0)]], device const float* shift [[buffer(1)]],
    device const float* scale [[buffer(2)]], device float* out [[buffer(3)]],
    constant DitLnModArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= a.M) return;
    threadgroup float sm[32];
    threadgroup float s_out;
    const ulong base = (ulong)row * a.D;
    float sum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) sum += x[base + i];
    const float mean = tg_reduce_sum(sum, lane, sg, nsg, sm, s_out) / float(a.D);
    float vsum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) {
        const float d = x[base + i] - mean;
        vsum += d * d;
    }
    const float inv = rsqrt(tg_reduce_sum(vsum, lane, sg, nsg, sm, s_out) / float(a.D) + a.eps);
    for (uint i = tid; i < a.D; i += nt) {
        out[base + i] = (x[base + i] - mean) * inv * (1.0f + scale[i]) + shift[i];
    }
}

kernel void dit_ln_mod_f32_to_f16(
    device const float* x [[buffer(0)]], device const float* shift [[buffer(1)]],
    device const float* scale [[buffer(2)]], device half* out_h [[buffer(3)]],
    constant DitLnModArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= a.M) return;
    threadgroup float sm[32];
    threadgroup float s_out;
    const ulong base = (ulong)row * a.D;
    float sum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) sum += x[base + i];
    const float mean = tg_reduce_sum(sum, lane, sg, nsg, sm, s_out) / float(a.D);
    float vsum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) {
        const float d = x[base + i] - mean;
        vsum += d * d;
    }
    const float inv = rsqrt(tg_reduce_sum(vsum, lane, sg, nsg, sm, s_out) / float(a.D) + a.eps);
    for (uint i = tid; i < a.D; i += nt) {
        const float v = (x[base + i] - mean) * inv * (1.0f + scale[i]) + shift[i];
        out_h[base + i] = half(clamp(v, -65504.0f, 65504.0f));
    }
}

kernel void dit_qkv_bias_norm_f32(
    device const float* qkv [[buffer(0)]], device const float* qkv_b [[buffer(1)]],
    device const float* q_nw [[buffer(2)]], device const float* q_nb [[buffer(3)]],
    device const float* k_nw [[buffer(4)]], device const float* k_nb [[buffer(5)]],
    device float* q_out [[buffer(6)]], device float* k_out [[buffer(7)]],
    device float* v_out [[buffer(8)]], constant DitQkvArgs& a [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= a.M * a.H) return;
    const uint row = tgid / a.H;
    const uint h = tgid - row * a.H;
    const uint D = a.H * a.HD;
    const ulong qkv_row = (ulong)row * (3u * D);
    const ulong out_row = (ulong)row * D + (ulong)h * a.HD;
    const uint c0 = h * a.HD + lane, c1 = c0 + 32u;

    const float q0 = qkv[qkv_row + c0] + qkv_b[c0], q1 = qkv[qkv_row + c1] + qkv_b[c1];
    const float qm = simd_sum(q0 + q1) / float(a.HD);
    const float qd0 = q0 - qm, qd1 = q1 - qm;
    const float qi = rsqrt(simd_sum(qd0 * qd0 + qd1 * qd1) / float(a.HD) + a.eps);
    q_out[out_row + lane]       = qd0 * qi * q_nw[lane]       + q_nb[lane];
    q_out[out_row + lane + 32u] = qd1 * qi * q_nw[lane + 32u] + q_nb[lane + 32u];

    const float k0 = qkv[qkv_row + D + c0] + qkv_b[D + c0];
    const float k1 = qkv[qkv_row + D + c1] + qkv_b[D + c1];
    const float km = simd_sum(k0 + k1) / float(a.HD);
    const float kd0 = k0 - km, kd1 = k1 - km;
    const float ki = rsqrt(simd_sum(kd0 * kd0 + kd1 * kd1) / float(a.HD) + a.eps);
    k_out[out_row + lane]       = kd0 * ki * k_nw[lane]       + k_nb[lane];
    k_out[out_row + lane + 32u] = kd1 * ki * k_nw[lane + 32u] + k_nb[lane + 32u];

    v_out[out_row + lane]       = qkv[qkv_row + 2u * D + c0] + qkv_b[2u * D + c0];
    v_out[out_row + lane + 32u] = qkv[qkv_row + 2u * D + c1] + qkv_b[2u * D + c1];
}

kernel void dit_attn_f32_to_f16(
    device const float* q_buf [[buffer(0)]], device const float* k_new [[buffer(1)]],
    device const float* v_new [[buffer(2)]], device const half* att_cache [[buffer(3)]],
    device half* out_h [[buffer(4)]], constant DitAttnArgs& a [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint M = 2u * a.T;
    if (tgid >= M * a.H) return;
    const uint row = tgid / a.H, h = tgid - row * a.H, b = row / a.T;
    const uint D = a.H * a.HD, d0 = lane, d1 = lane + 32u;
    const ulong q_base = (ulong)row * D + (ulong)h * a.HD;
    const float qr0 = q_buf[q_base + d0] * a.scale, qr1 = q_buf[q_base + d1] * a.scale;

    float m_val = -INFINITY, l_val = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    const ulong b_row_base = (ulong)(b * a.T) * D + (ulong)h * a.HD;
    for (uint k = 0u; k < a.T; ++k) {
        const ulong kv_off = b_row_base + (ulong)k * D;
        const float s = simd_sum(qr0 * k_new[kv_off + d0] + qr1 * k_new[kv_off + d1]);
        const float m_new = (k == 0u) ? s : max(m_val, s);
        const float alpha = (k == 0u) ? 0.0f : metal::precise::exp(m_val - m_new);
        const float p = metal::precise::exp(s - m_new);
        l_val = l_val * alpha + p;
        acc0 = acc0 * alpha + p * v_new[kv_off + d0];
        acc1 = acc1 * alpha + p * v_new[kv_off + d1];
        m_val = m_new;
    }
    const ulong plane_base = (ulong)(b * a.H + h) * (ulong)a.cache_cap * 128ul;
    const uint start_f = a.cache_cap - a.T_cache;
    for (uint f = start_f; f < a.cache_cap; ++f) {
        const ulong c_off = plane_base + (ulong)f * 128ul;
        const float s = simd_sum(qr0 * float(att_cache[c_off + d0]) + qr1 * float(att_cache[c_off + d1]));
        const float m_new = max(m_val, s);
        const float alpha = metal::precise::exp(m_val - m_new);
        const float p = metal::precise::exp(s - m_new);
        l_val = l_val * alpha + p;
        acc0 = acc0 * alpha + p * float(att_cache[c_off + 64ul + d0]);
        acc1 = acc1 * alpha + p * float(att_cache[c_off + 64ul + d1]);
        m_val = m_new;
    }
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    out_h[q_base + d0] = half(clamp(acc0 * inv_l, -65504.0f, 65504.0f));
    out_h[q_base + d1] = half(clamp(acc1 * inv_l, -65504.0f, 65504.0f));
}

kernel void dit_update_att_cache_f32(
    device const float* k_new [[buffer(0)]], device const float* v_new [[buffer(1)]],
    device half* att_cache [[buffer(2)]], constant DitAttUpArgs& a [[buffer(3)]],
    uint bh [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    if (bh >= 2u * a.H || d >= 128u) return;
    const uint b = bh / a.H, h = bh - b * a.H, D = a.H * a.HD, kHist = 100u;
    const uint new_hist = min(a.hist_len + a.T, kHist);
    const uint keep_old = new_hist - a.T;
    const uint src_old = kHist - a.hist_len;
    const uint dst_old = kHist - new_hist + a.T;
    const uint dst_new = kHist - new_hist;

    device half* plane = att_cache + (ulong)bh * (ulong)a.cache_cap * 128ul;
    if (dst_old > src_old && keep_old > 0u) {
        for (uint step_i = 0u; step_i < keep_old; ++step_i) {
            const uint i = keep_old - 1u - step_i;
            plane[(ulong)(dst_old + i) * 128ul + d] = plane[(ulong)(src_old + i) * 128ul + d];
        }
    }
    const bool is_v = (d >= 64u);
    const uint hd = is_v ? (d - 64u) : d;
    const ulong src_base = (ulong)(b * a.T) * D + (ulong)h * a.HD + hd;
    for (uint t = 0u; t < a.T; ++t) {
        const float val = is_v ? v_new[src_base + (ulong)t * D] : k_new[src_base + (ulong)t * D];
        plane[(ulong)(dst_new + t) * 128ul + d] = half(clamp(val, -65504.0f, 65504.0f));
    }
}

kernel void dit_gated_res_f32(
    device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
    device const float* bias [[buffer(2)]], device const float* gate [[buffer(3)]],
    constant DitResArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= a.M * a.D) return;
    const uint c = gid % a.D;
    h[gid] += gate[c] * (y[gid] + bias[c]);
}

kernel void dit_conv_im2col_f32_to_f16(
    device const float* x [[buffer(0)]], device const float* cache [[buffer(1)]],
    device half* col_h [[buffer(2)]], constant DitConvArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]) {
    if (row >= 2u * a.T) return;
    const uint b = row / a.T, t = row - b * a.T;
    const ulong col_base = (ulong)row * (3u * a.D);
    const ulong cache_b = (ulong)(b * 2u) * a.D, x_b = (ulong)(b * a.T) * a.D;
    for (uint c = tid; c < a.D; c += nt) {
        const float v0 = (t == 0u) ? cache[cache_b + c]
                       : ((t == 1u) ? cache[cache_b + a.D + c]
                                    : x[x_b + (ulong)(t - 2u) * a.D + c]);
        const float v1 = (t == 0u) ? cache[cache_b + a.D + c]
                                   : x[x_b + (ulong)(t - 1u) * a.D + c];
        const float v2 = x[x_b + (ulong)t * a.D + c];
        col_h[col_base + c]            = half(clamp(v0, -65504.0f, 65504.0f));
        col_h[col_base + a.D + c]      = half(clamp(v1, -65504.0f, 65504.0f));
        col_h[col_base + 2u * a.D + c] = half(clamp(v2, -65504.0f, 65504.0f));
    }
}

kernel void dit_conv_update_cache_f32(
    device const float* x [[buffer(0)]], device float* cache [[buffer(1)]],
    constant DitConvArgs& a [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    if (b >= 2u) return;
    const ulong cache_b = (ulong)(b * 2u) * a.D, x_b = (ulong)(b * a.T) * a.D;
    for (uint c = tid; c < a.D; c += nt) {
        const float old_c1 = cache[cache_b + a.D + c];
        cache[cache_b + c]       = (a.T >= 2u) ? x[x_b + (ulong)(a.T - 2u) * a.D + c] : old_c1;
        cache[cache_b + a.D + c] = x[x_b + (ulong)(a.T - 1u) * a.D + c];
    }
}

kernel void dit_bias_ln_mish_f32(
    device const float* in_buf [[buffer(0)]], device const float* conv_b [[buffer(1)]],
    device const float* ln_w [[buffer(2)]], device const float* ln_b [[buffer(3)]],
    device float* out [[buffer(4)]], constant DitLnActArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= a.M) return;
    threadgroup float sm[32];
    threadgroup float s_out;
    const ulong base = (ulong)row * a.D;
    float sum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) sum += in_buf[base + i] + conv_b[i];
    const float mean = tg_reduce_sum(sum, lane, sg, nsg, sm, s_out) / float(a.D);
    float vsum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) {
        const float d = (in_buf[base + i] + conv_b[i]) - mean;
        vsum += d * d;
    }
    const float inv = rsqrt(tg_reduce_sum(vsum, lane, sg, nsg, sm, s_out) / float(a.D) + a.eps);
    for (uint i = tid; i < a.D; i += nt) {
        out[base + i] = mish_f32(((in_buf[base + i] + conv_b[i]) - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

kernel void dit_bias_gelu_f32_to_f16(
    device const float* in_buf [[buffer(0)]], device const float* bias [[buffer(1)]],
    device half* out_h [[buffer(2)]], constant DitBiasArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < a.M * a.D) {
        const float g = gelu_tanh_f32(in_buf[gid] + bias[gid % a.D]);
        out_h[gid] = half(clamp(g, -65504.0f, 65504.0f));
    }
}

kernel void dit_cfg_euler_f32(
    device float* x_tc [[buffer(0)]], device const float* dphi_all [[buffer(1)]],
    device const float* final_b [[buffer(2)]], constant DitEulerArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = a.T * a.C;
    if (gid >= total) return;
    const float fb = final_b[gid % a.C];
    const float dm = dphi_all[gid] + fb;
    const float dc = dphi_all[total + gid] + fb;
    x_tc[gid] += a.dt * ((1.0f + a.cfg) * dm - a.cfg * dc);
}
)DITMSL";

struct DitCatArgs   { uint32_t T; };
struct DitBiasArgs  { uint32_t M; uint32_t D; };
struct DitLnModArgs { uint32_t M; uint32_t D; float eps; };
struct DitQkvArgs   { uint32_t M; uint32_t H; uint32_t HD; float eps; };
struct DitAttnArgs  { uint32_t T; uint32_t H; uint32_t HD; uint32_t T_cache; uint32_t cache_cap; float scale; };
struct DitAttUpArgs { uint32_t T; uint32_t H; uint32_t HD; uint32_t hist_len; uint32_t cache_cap; };
struct DitResArgs   { uint32_t M; uint32_t D; };
struct DitConvArgs  { uint32_t T; uint32_t D; };
struct DitLnActArgs { uint32_t M; uint32_t D; float eps; };
struct DitEulerArgs { uint32_t T; uint32_t C; float dt; float cfg; };

struct MetalMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
    MPSMatrix* mps = nil;
};

struct MetalBlock {
    MetalMat qkv_w, proj_w, conv1_w, conv2_w, fc1_w, fc2_w;
    size_t qkv_b = 0, q_nw = 0, q_nb = 0, k_nw = 0, k_nb = 0, proj_b = 0;
    size_t conv1_b = 0, conv_ln_w = 0, conv_ln_b = 0, conv2_b = 0, fc1_b = 0, fc2_b = 0;
};
#endif  // __APPLE__ && __OBJC__

}  // namespace

struct T2wDit::Impl {
    bool loaded = false;
    bool use_metal = false;
    bool use_cuda = false;
    bool cache_ready = false;
    bool cache_dirty = false;

#if defined(STRATA_OMNI_CUDA)
    T2wDitCuda* cuda = nullptr;
    ~Impl() {
        if (cuda) {
            t2w_dit_cuda_destroy(cuda);
            cuda = nullptr;
        }
    }
#endif

    int prompt_frames = 0;
    int n_timesteps = 0;
    int precomputed_n_timesteps = 0;
    int est_frames = 0;
    int cache_cap = 0;  // prompt_frames + kHistoryFrames
    std::mt19937 rng{42};

    // Host weights released right after first precompute_ada_conditions() (~153 MB saved).
    std::vector<float> t_mlp0_w, t_mlp0_b, t_mlp2_w, t_mlp2_b;
    std::vector<std::vector<float>> ada_w, ada_b;  // [16]
    std::vector<float> final_ada_w, final_ada_b;

    // Precomputed cosine schedule & adaLN modulation vectors for current n_timesteps.
    std::vector<float> t_span, ada_blocks, ada_finals;

    // Snapshot of initial prompt CNN cache for fast reset_to_prompt().
    // Prompt frames in att_cache sit at [100 .. cache_cap-1] and are never overwritten.
    std::vector<float> base_cnn_cache;

    // CPU-only weights and persistent caches (populated only when !use_metal).
    std::vector<float> in_proj_w, in_proj_b, final_w, final_b;
    std::vector<BlockWeightsHost> cpu_blocks;
    std::vector<float> cpu_cnn_cache;  // [n_timesteps * 16, 2, 2, 2, 512]
    std::vector<float> cpu_att_cache;  // [n_timesteps * 16, 16, cache_cap, 128]

    bool load_impl(const std::string& flow_matching_gguf, bool req_metal, bool req_cuda, std::string& err);

#if defined(__APPLE__) && defined(__OBJC__)
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_in_cat = nil, pso_add_bias = nil, pso_ln_mod = nil, pso_ln_mod_f16 = nil;
    id<MTLComputePipelineState> pso_qkv_bn = nil, pso_attn_f16 = nil, pso_att_up = nil;
    id<MTLComputePipelineState> pso_gated_res = nil, pso_im2col_f16 = nil, pso_conv_up = nil;
    id<MTLComputePipelineState> pso_ln_mish = nil, pso_gelu_f16 = nil, pso_euler = nil;

    id<MTLBuffer> w_mat_f32_buf = nil, w_mat_f16_buf = nil, w_vec_buf = nil;
    MetalMat in_proj_m, final_m;
    size_t in_proj_b_off = 0, final_b_off = 0;
    std::vector<MetalBlock> m_blocks;

    // Fixed scratch buffers sized for kMaxChunkT (M <= 128).
    id<MTLBuffer> s_x = nil, s_mu = nil, s_spk = nil, s_xcat = nil;
    id<MTLBuffer> s_h = nil, s_hnorm = nil, s_qkv = nil;
    id<MTLBuffer> s_q = nil, s_k = nil, s_v = nil, s_proj = nil;
    id<MTLBuffer> s_mlp = nil, s_dphi = nil;
    id<MTLBuffer> s_hnorm_h = nil, s_attn_h = nil, s_col_h = nil, s_mlp_h = nil;

    // Prompt-dependent GPU buffers (created in init_prompt_cache).
    id<MTLBuffer> m_ada_buf = nil, m_cnn_cache = nil, m_att_cache = nil;
    size_t ada_final_base_bytes = 0;
    std::map<std::tuple<int, int, int>, MPSMatrixMultiplication*> mps_cache;

    bool init_metal_pipelines(std::string& err) {
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) { err = "T2wDit: no Metal device available"; return false; }
            queue = [dev newCommandQueue];
            if (!queue) { err = "T2wDit: failed to create Metal command queue"; return false; }
            NSString* src = [NSString stringWithUTF8String:kDitMslSource];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            NSError* ns_err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
            if (!lib) {
                err = std::string("T2wDit: Metal shader compile failed: ") +
                      (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            auto make_pso = [&](const char* name, id<MTLComputePipelineState> __strong & out_pso) -> bool {
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                if (!fn) { err = std::string("T2wDit: missing Metal function ") + name; return false; }
                NSError* pe = nil;
                out_pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
                if (!out_pso) {
                    err = std::string("T2wDit: pipeline failed for ") + name + ": " +
                          (pe ? [[pe localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                return true;
            };
            if (!(make_pso("dit_build_in_cat_f32", pso_in_cat) &&
                  make_pso("dit_add_bias_f32", pso_add_bias) &&
                  make_pso("dit_ln_mod_f32", pso_ln_mod) &&
                  make_pso("dit_ln_mod_f32_to_f16", pso_ln_mod_f16) &&
                  make_pso("dit_qkv_bias_norm_f32", pso_qkv_bn) &&
                  make_pso("dit_attn_f32_to_f16", pso_attn_f16) &&
                  make_pso("dit_update_att_cache_f32", pso_att_up) &&
                  make_pso("dit_gated_res_f32", pso_gated_res) &&
                  make_pso("dit_conv_im2col_f32_to_f16", pso_im2col_f16) &&
                  make_pso("dit_conv_update_cache_f32", pso_conv_up) &&
                  make_pso("dit_bias_ln_mish_f32", pso_ln_mish) &&
                  make_pso("dit_bias_gelu_f32_to_f16", pso_gelu_f16) &&
                  make_pso("dit_cfg_euler_f32", pso_euler))) {
                return false;
            }
            if (pso_qkv_bn.threadExecutionWidth != 32 || pso_attn_f16.threadExecutionWidth != 32) {
                err = "T2wDit: Metal GPU requires 32-wide SIMD execution (got qkv_bn=" +
                      std::to_string(static_cast<unsigned long>(pso_qkv_bn.threadExecutionWidth)) +
                      ", attn=" +
                      std::to_string(static_cast<unsigned long>(pso_attn_f16.threadExecutionWidth)) + ")";
                return false;
            }
            return true;
        }
    }

    MPSMatrixMultiplication* get_mps_mm(int M, int N, int K) {
        const auto key = std::make_tuple(M, N, K);
        auto it = mps_cache.find(key);
        if (it != mps_cache.end()) return it->second;
        if (mps_cache.size() >= 64) mps_cache.clear();
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev transposeLeft:NO transposeRight:YES
                resultRows:static_cast<NSUInteger>(M)
             resultColumns:static_cast<NSUInteger>(N)
           interiorColumns:static_cast<NSUInteger>(K)
                     alpha:1.0 beta:0.0];
        mps_cache[key] = mm;
        return mm;
    }

    bool alloc_metal_scratch(std::string& err) {
        auto alloc_buf = [&](size_t nbytes, id<MTLBuffer> __strong & buf) -> bool {
            buf = [dev newBufferWithLength:std::max<size_t>(align256(nbytes), 256)
                                   options:MTLResourceStorageModeShared];
            if (!buf) { err = "T2wDit: Metal scratch buffer allocation failed"; return false; }
            return true;
        };
        const size_t max_t = static_cast<size_t>(kMaxChunkT);
        const size_t max_m = static_cast<size_t>(kBatch * kMaxChunkT);
        return alloc_buf(max_t * kMelDim * sizeof(float), s_x) &&
               alloc_buf(max_t * kMelDim * sizeof(float), s_mu) &&
               alloc_buf(kMelDim * sizeof(float), s_spk) &&
               alloc_buf(max_m * kInProjDim * sizeof(float), s_xcat) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_h) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_hnorm) &&
               alloc_buf(max_m * kQkvDim * sizeof(float), s_qkv) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_q) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_k) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_v) &&
               alloc_buf(max_m * kHiddenDim * sizeof(float), s_proj) &&
               alloc_buf(max_m * kMlpDim * sizeof(float), s_mlp) &&
               alloc_buf(max_m * kMelDim * sizeof(float), s_dphi) &&
               alloc_buf(max_m * kHiddenDim * sizeof(uint16_t), s_hnorm_h) &&
               alloc_buf(max_m * kHiddenDim * sizeof(uint16_t), s_attn_h) &&
               alloc_buf(max_m * kConvInDim * sizeof(uint16_t), s_col_h) &&
               alloc_buf(max_m * kMlpDim * sizeof(uint16_t), s_mlp_h);
    }

    size_t metal_alloc_bytes() const {
        auto blen = [](id<MTLBuffer> b) -> size_t { return b ? static_cast<size_t>([b length]) : 0u; };
        return blen(w_mat_f32_buf) + blen(w_mat_f16_buf) + blen(w_vec_buf) +
               blen(s_x) + blen(s_mu) + blen(s_spk) + blen(s_xcat) +
               blen(s_h) + blen(s_hnorm) + blen(s_qkv) +
               blen(s_q) + blen(s_k) + blen(s_v) + blen(s_proj) +
               blen(s_mlp) + blen(s_dphi) +
               blen(s_hnorm_h) + blen(s_attn_h) + blen(s_col_h) + blen(s_mlp_h) +
               blen(m_ada_buf) + blen(m_cnn_cache) + blen(m_att_cache);
    }

    bool bind_metal_weights(const std::vector<uint8_t>& mat_f32_arena,
                            const std::vector<uint8_t>& mat_f16_arena,
                            const std::vector<uint8_t>& vec_arena, std::string& err) {
        @autoreleasepool {
            w_mat_f32_buf = [dev newBufferWithLength:std::max<size_t>(align256(mat_f32_arena.size()), 256)
                                             options:MTLResourceStorageModeShared];
            w_mat_f16_buf = [dev newBufferWithLength:std::max<size_t>(align256(mat_f16_arena.size()), 256)
                                             options:MTLResourceStorageModeShared];
            w_vec_buf = [dev newBufferWithLength:std::max<size_t>(align256(vec_arena.size()), 256)
                                         options:MTLResourceStorageModeShared];
            if (!w_mat_f32_buf || !w_mat_f16_buf || !w_vec_buf) {
                err = "T2wDit: Metal weight buffer allocation failed";
                return false;
            }
            if (!mat_f32_arena.empty()) std::memcpy([w_mat_f32_buf contents], mat_f32_arena.data(), mat_f32_arena.size());
            if (!mat_f16_arena.empty()) std::memcpy([w_mat_f16_buf contents], mat_f16_arena.data(), mat_f16_arena.size());
            if (!vec_arena.empty()) std::memcpy([w_vec_buf contents], vec_arena.data(), vec_arena.size());

            auto bind_mat_f32 = [&](MetalMat& m) {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(m.rows)
                                     columns:static_cast<NSUInteger>(m.cols)
                                    rowBytes:static_cast<NSUInteger>(m.cols) * sizeof(float)
                                    dataType:MPSDataTypeFloat32];
                m.mps = [[MPSMatrix alloc] initWithBuffer:w_mat_f32_buf offset:m.offset descriptor:d];
            };
            auto bind_mat_f16 = [&](MetalMat& m) {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(m.rows)
                                     columns:static_cast<NSUInteger>(m.cols)
                                    rowBytes:static_cast<NSUInteger>(m.cols) * sizeof(uint16_t)
                                    dataType:MPSDataTypeFloat16];
                m.mps = [[MPSMatrix alloc] initWithBuffer:w_mat_f16_buf offset:m.offset descriptor:d];
            };
            bind_mat_f32(in_proj_m);
            for (auto& blk : m_blocks) {
                bind_mat_f16(blk.qkv_w); bind_mat_f16(blk.proj_w);
                bind_mat_f16(blk.conv1_w); bind_mat_f16(blk.conv2_w);
                bind_mat_f16(blk.fc1_w); bind_mat_f16(blk.fc2_w);
            }
            bind_mat_f32(final_m);
            return alloc_metal_scratch(err);
        }
    }

    bool run_chunk_metal(const float* x_init_tc, const float* mu_tc, const float* spk_proj,
                         int T, std::vector<float>& x_out_tc, std::string& err) {
        @autoreleasepool {
            const int M = kBatch * T;
            const int T_cache = est_frames;
            const int hist_len = est_frames - prompt_frames;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

            std::memcpy([s_x contents], x_init_tc, static_cast<size_t>(T) * kMelDim * sizeof(float));
            std::memcpy([s_mu contents], mu_tc, static_cast<size_t>(T) * kMelDim * sizeof(float));
            std::memcpy([s_spk contents], spk_proj, static_cast<size_t>(kMelDim) * sizeof(float));

            auto make_mat_f32 = [&](id<MTLBuffer> buf, int rows, int cols) -> MPSMatrix* {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                     columns:static_cast<NSUInteger>(cols)
                                    rowBytes:static_cast<NSUInteger>(cols) * sizeof(float)
                                    dataType:MPSDataTypeFloat32];
                return [[MPSMatrix alloc] initWithBuffer:buf offset:0 descriptor:d];
            };
            auto make_mat_f16 = [&](id<MTLBuffer> buf, int rows, int cols) -> MPSMatrix* {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                     columns:static_cast<NSUInteger>(cols)
                                    rowBytes:static_cast<NSUInteger>(cols) * sizeof(uint16_t)
                                    dataType:MPSDataTypeFloat16];
                return [[MPSMatrix alloc] initWithBuffer:buf offset:0 descriptor:d];
            };

            MPSMatrix* m_xcat     = make_mat_f32(s_xcat, M, kInProjDim);
            MPSMatrix* m_h        = make_mat_f32(s_h, M, kHiddenDim);
            MPSMatrix* m_hn_f32   = make_mat_f32(s_hnorm, M, kHiddenDim);
            MPSMatrix* m_qkv      = make_mat_f32(s_qkv, M, kQkvDim);
            MPSMatrix* m_proj     = make_mat_f32(s_proj, M, kHiddenDim);
            MPSMatrix* m_mlp      = make_mat_f32(s_mlp, M, kMlpDim);
            MPSMatrix* m_dphi     = make_mat_f32(s_dphi, M, kMelDim);
            MPSMatrix* m_hn_f16   = make_mat_f16(s_hnorm_h, M, kHiddenDim);
            MPSMatrix* m_attn_f16 = make_mat_f16(s_attn_h, M, kHiddenDim);
            MPSMatrix* m_col_f16  = make_mat_f16(s_col_h, M, kConvInDim);
            MPSMatrix* m_mlp_f16  = make_mat_f16(s_mlp_h, M, kMlpDim);

            MPSMatrixMultiplication* mm_in    = get_mps_mm(M, kHiddenDim, kInProjDim);
            MPSMatrixMultiplication* mm_qkv   = get_mps_mm(M, kQkvDim, kHiddenDim);
            MPSMatrixMultiplication* mm_dd    = get_mps_mm(M, kHiddenDim, kHiddenDim);
            MPSMatrixMultiplication* mm_conv  = get_mps_mm(M, kHiddenDim, kConvInDim);
            MPSMatrixMultiplication* mm_fc1   = get_mps_mm(M, kMlpDim, kHiddenDim);
            MPSMatrixMultiplication* mm_fc2   = get_mps_mm(M, kHiddenDim, kMlpDim);
            MPSMatrixMultiplication* mm_final = get_mps_mm(M, kMelDim, kHiddenDim);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) { err = "T2wDit: failed to allocate Metal command buffer"; return false; }

            const NSUInteger m_u = static_cast<NSUInteger>(M);
            const NSUInteger tg_cat = (static_cast<NSUInteger>(M) * kInProjDim + 255u) / 256u;
            const NSUInteger tg_md = (static_cast<NSUInteger>(M) * kHiddenDim + 255u) / 256u;
            const NSUInteger tg_mlp = (static_cast<NSUInteger>(M) * kMlpDim + 255u) / 256u;
            const NSUInteger tg_eul = (static_cast<NSUInteger>(T) * kMelDim + 255u) / 256u;
            const NSUInteger mh_u = static_cast<NSUInteger>(M) * kNumHeads;
            const NSUInteger bh_u = static_cast<NSUInteger>(kBatch * kNumHeads);
            const size_t slice_bytes = static_cast<size_t>(kHiddenDim) * sizeof(float);
            const size_t cnn_slot_bytes = static_cast<size_t>(kBatch * kConvPad * kHiddenDim) * sizeof(float);
            const size_t att_layer_bytes = static_cast<size_t>(kBatch * kNumHeads) *
                                           static_cast<size_t>(cache_cap) * kKvDim * sizeof(uint16_t);

            auto enc_ln_mod_f32 = [&](id<MTLComputeCommandEncoder> enc, size_t shift_off, size_t scale_off) {
                DitLnModArgs a{static_cast<uint32_t>(M), static_cast<uint32_t>(kHiddenDim), kDitLnEps};
                [enc setComputePipelineState:pso_ln_mod];
                [enc setBuffer:s_h offset:0 atIndex:0];
                [enc setBuffer:m_ada_buf offset:shift_off atIndex:1];
                [enc setBuffer:m_ada_buf offset:scale_off atIndex:2];
                [enc setBuffer:s_hnorm offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_ln_mod_f16 = [&](id<MTLComputeCommandEncoder> enc, size_t shift_off, size_t scale_off) {
                DitLnModArgs a{static_cast<uint32_t>(M), static_cast<uint32_t>(kHiddenDim), kDitLnEps};
                [enc setComputePipelineState:pso_ln_mod_f16];
                [enc setBuffer:s_h offset:0 atIndex:0];
                [enc setBuffer:m_ada_buf offset:shift_off atIndex:1];
                [enc setBuffer:m_ada_buf offset:scale_off atIndex:2];
                [enc setBuffer:s_hnorm_h offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_gated_res = [&](id<MTLComputeCommandEncoder> enc, size_t bias_off, size_t gate_off) {
                DitResArgs a{static_cast<uint32_t>(M), static_cast<uint32_t>(kHiddenDim)};
                [enc setComputePipelineState:pso_gated_res];
                [enc setBuffer:s_h offset:0 atIndex:0];
                [enc setBuffer:s_proj offset:0 atIndex:1];
                [enc setBuffer:w_vec_buf offset:bias_off atIndex:2];
                [enc setBuffer:m_ada_buf offset:gate_off atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tg_md, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            auto enc_conv_prep = [&](id<MTLComputeCommandEncoder> enc, size_t cnn_off) {
                DitConvArgs ca{static_cast<uint32_t>(T), static_cast<uint32_t>(kHiddenDim)};
                [enc setComputePipelineState:pso_im2col_f16];
                [enc setBuffer:s_hnorm offset:0 atIndex:0];
                [enc setBuffer:m_cnn_cache offset:cnn_off atIndex:1];
                [enc setBuffer:s_col_h offset:0 atIndex:2];
                [enc setBytes:&ca length:sizeof(ca) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pso_conv_up];
                [enc setBuffer:s_hnorm offset:0 atIndex:0];
                [enc setBuffer:m_cnn_cache offset:cnn_off atIndex:1];
                [enc setBytes:&ca length:sizeof(ca) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(kBatch, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            for (int step = 0; step < n_timesteps; ++step) {
                const float dt = t_span[static_cast<size_t>(step) + 1] - t_span[static_cast<size_t>(step)];
                const size_t ada_step_base = static_cast<size_t>(step) * kNumLayers * kAdaBlockDim * sizeof(float);

                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    DitCatArgs ca{static_cast<uint32_t>(T)};
                    [enc setComputePipelineState:pso_in_cat];
                    [enc setBuffer:s_x offset:0 atIndex:0];
                    [enc setBuffer:s_mu offset:0 atIndex:1];
                    [enc setBuffer:s_spk offset:0 atIndex:2];
                    [enc setBuffer:s_xcat offset:0 atIndex:3];
                    [enc setBytes:&ca length:sizeof(ca) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_cat, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                [mm_in encodeToCommandBuffer:cb leftMatrix:m_xcat rightMatrix:in_proj_m.mps resultMatrix:m_h];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    DitBiasArgs ba{static_cast<uint32_t>(M), static_cast<uint32_t>(kHiddenDim)};
                    [enc setComputePipelineState:pso_add_bias];
                    [enc setBuffer:s_h offset:0 atIndex:0];
                    [enc setBuffer:w_vec_buf offset:in_proj_b_off atIndex:1];
                    [enc setBytes:&ba length:sizeof(ba) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_md, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_ln_mod_f16(enc, ada_step_base + 0 * slice_bytes, ada_step_base + 1 * slice_bytes);
                    [enc endEncoding];
                }

                for (int l = 0; l < kNumLayers; ++l) {
                    const MetalBlock& blk = m_blocks[static_cast<size_t>(l)];
                    const size_t slot = static_cast<size_t>(step * kNumLayers + l);
                    const size_t ada_l = ada_step_base + static_cast<size_t>(l) * kAdaBlockDim * sizeof(float);
                    const size_t att_off = slot * att_layer_bytes;
                    const size_t cnn1_off = (slot * 2 + 0) * cnn_slot_bytes;
                    const size_t cnn2_off = (slot * 2 + 1) * cnn_slot_bytes;

                    // Sub-block 1: MSA
                    [mm_qkv encodeToCommandBuffer:cb leftMatrix:m_hn_f16 rightMatrix:blk.qkv_w.mps resultMatrix:m_qkv];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        DitQkvArgs qa{static_cast<uint32_t>(M), static_cast<uint32_t>(kNumHeads),
                                      static_cast<uint32_t>(kHeadDim), kSubLnEps};
                        [enc setComputePipelineState:pso_qkv_bn];
                        [enc setBuffer:s_qkv offset:0 atIndex:0];
                        [enc setBuffer:w_vec_buf offset:blk.qkv_b atIndex:1];
                        [enc setBuffer:w_vec_buf offset:blk.q_nw atIndex:2];
                        [enc setBuffer:w_vec_buf offset:blk.q_nb atIndex:3];
                        [enc setBuffer:w_vec_buf offset:blk.k_nw atIndex:4];
                        [enc setBuffer:w_vec_buf offset:blk.k_nb atIndex:5];
                        [enc setBuffer:s_q offset:0 atIndex:6];
                        [enc setBuffer:s_k offset:0 atIndex:7];
                        [enc setBuffer:s_v offset:0 atIndex:8];
                        [enc setBytes:&qa length:sizeof(qa) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(mh_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        DitAttnArgs aa{static_cast<uint32_t>(T), static_cast<uint32_t>(kNumHeads),
                                       static_cast<uint32_t>(kHeadDim), static_cast<uint32_t>(T_cache),
                                       static_cast<uint32_t>(cache_cap), attn_scale};
                        [enc setComputePipelineState:pso_attn_f16];
                        [enc setBuffer:s_q offset:0 atIndex:0];
                        [enc setBuffer:s_k offset:0 atIndex:1];
                        [enc setBuffer:s_v offset:0 atIndex:2];
                        [enc setBuffer:m_att_cache offset:att_off atIndex:3];
                        [enc setBuffer:s_attn_h offset:0 atIndex:4];
                        [enc setBytes:&aa length:sizeof(aa) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(mh_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        DitAttUpArgs ua{static_cast<uint32_t>(T), static_cast<uint32_t>(kNumHeads),
                                        static_cast<uint32_t>(kHeadDim), static_cast<uint32_t>(hist_len),
                                        static_cast<uint32_t>(cache_cap)};
                        [enc setComputePipelineState:pso_att_up];
                        [enc setBuffer:s_k offset:0 atIndex:0];
                        [enc setBuffer:s_v offset:0 atIndex:1];
                        [enc setBuffer:m_att_cache offset:att_off atIndex:2];
                        [enc setBytes:&ua length:sizeof(ua) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(bh_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                    }
                    [mm_dd encodeToCommandBuffer:cb leftMatrix:m_attn_f16 rightMatrix:blk.proj_w.mps resultMatrix:m_proj];

                    // Sub-block 2: CausalConvBlock
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        enc_gated_res(enc, blk.proj_b, ada_l + 2 * slice_bytes);
                        enc_ln_mod_f32(enc, ada_l + 6 * slice_bytes, ada_l + 7 * slice_bytes);
                        enc_conv_prep(enc, cnn1_off);
                        [enc endEncoding];
                    }
                    [mm_conv encodeToCommandBuffer:cb leftMatrix:m_col_f16 rightMatrix:blk.conv1_w.mps resultMatrix:m_proj];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        DitLnActArgs la{static_cast<uint32_t>(M), static_cast<uint32_t>(kHiddenDim), kSubLnEps};
                        [enc setComputePipelineState:pso_ln_mish];
                        [enc setBuffer:s_proj offset:0 atIndex:0];
                        [enc setBuffer:w_vec_buf offset:blk.conv1_b atIndex:1];
                        [enc setBuffer:w_vec_buf offset:blk.conv_ln_w atIndex:2];
                        [enc setBuffer:w_vec_buf offset:blk.conv_ln_b atIndex:3];
                        [enc setBuffer:s_hnorm offset:0 atIndex:4];
                        [enc setBytes:&la length:sizeof(la) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_conv_prep(enc, cnn2_off);
                        [enc endEncoding];
                    }
                    [mm_conv encodeToCommandBuffer:cb leftMatrix:m_col_f16 rightMatrix:blk.conv2_w.mps resultMatrix:m_proj];

                    // Sub-block 3: MLP
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        enc_gated_res(enc, blk.conv2_b, ada_l + 8 * slice_bytes);
                        enc_ln_mod_f16(enc, ada_l + 3 * slice_bytes, ada_l + 4 * slice_bytes);
                        [enc endEncoding];
                    }
                    [mm_fc1 encodeToCommandBuffer:cb leftMatrix:m_hn_f16 rightMatrix:blk.fc1_w.mps resultMatrix:m_mlp];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        DitBiasArgs ba{static_cast<uint32_t>(M), static_cast<uint32_t>(kMlpDim)};
                        [enc setComputePipelineState:pso_gelu_f16];
                        [enc setBuffer:s_mlp offset:0 atIndex:0];
                        [enc setBuffer:w_vec_buf offset:blk.fc1_b atIndex:1];
                        [enc setBuffer:s_mlp_h offset:0 atIndex:2];
                        [enc setBytes:&ba length:sizeof(ba) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(tg_mlp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    [mm_fc2 encodeToCommandBuffer:cb leftMatrix:m_mlp_f16 rightMatrix:blk.fc2_w.mps resultMatrix:m_proj];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        enc_gated_res(enc, blk.fc2_b, ada_l + 5 * slice_bytes);
                        if (l + 1 < kNumLayers) {
                            const size_t ada_next = ada_step_base +
                                                    static_cast<size_t>(l + 1) * kAdaBlockDim * sizeof(float);
                            enc_ln_mod_f16(enc, ada_next + 0 * slice_bytes, ada_next + 1 * slice_bytes);
                        } else {
                            const size_t ada_f = ada_final_base_bytes +
                                                 static_cast<size_t>(step) * kAdaFinalDim * sizeof(float);
                            enc_ln_mod_f32(enc, ada_f + 0 * slice_bytes, ada_f + 1 * slice_bytes);
                        }
                        [enc endEncoding];
                    }
                }

                // Final projection + CFG Euler integration
                [mm_final encodeToCommandBuffer:cb leftMatrix:m_hn_f32 rightMatrix:final_m.mps resultMatrix:m_dphi];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    DitEulerArgs ea{static_cast<uint32_t>(T), static_cast<uint32_t>(kMelDim), dt, kCfgRate};
                    [enc setComputePipelineState:pso_euler];
                    [enc setBuffer:s_x offset:0 atIndex:0];
                    [enc setBuffer:s_dphi offset:0 atIndex:1];
                    [enc setBuffer:w_vec_buf offset:final_b_off atIndex:2];
                    [enc setBytes:&ea length:sizeof(ea) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_eul, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
            }

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("T2wDit: Metal command buffer error: ") +
                      (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return false;
            }
            x_out_tc.resize(static_cast<size_t>(T) * kMelDim);
            std::memcpy(x_out_tc.data(), [s_x contents], x_out_tc.size() * sizeof(float));
            return true;
        }
    }
#endif  // __APPLE__ && __OBJC__

    void release_ada_host_weights() {
        std::vector<float>().swap(t_mlp0_w);
        std::vector<float>().swap(t_mlp0_b);
        std::vector<float>().swap(t_mlp2_w);
        std::vector<float>().swap(t_mlp2_b);
        std::vector<std::vector<float>>().swap(ada_w);
        std::vector<std::vector<float>>().swap(ada_b);
        std::vector<float>().swap(final_ada_w);
        std::vector<float>().swap(final_ada_b);
    }

    void precompute_ada_conditions() {
        t_span.resize(static_cast<size_t>(n_timesteps) + 1);
        for (int i = 0; i <= n_timesteps; ++i) {
            const float u = static_cast<float>(i) / static_cast<float>(n_timesteps);
            t_span[static_cast<size_t>(i)] = 1.0f - std::cos(u * 0.5f * kPi);
        }
        ada_blocks.resize(static_cast<size_t>(n_timesteps) * kNumLayers * kAdaBlockDim);
        ada_finals.resize(static_cast<size_t>(n_timesteps) * kAdaFinalDim);

        constexpr int half = kTimeFreqDim / 2;
        const float neg_log_max = -std::log(10000.0f);
        float freqs[half];
        for (int j = 0; j < half; ++j) {
            freqs[j] = std::exp(neg_log_max * static_cast<float>(j) / static_cast<float>(half));
        }

        std::vector<float> emb(kTimeFreqDim), h0(kHiddenDim), c_silu(kHiddenDim);
        for (int step = 0; step < n_timesteps; ++step) {
            const float t_scaled = t_span[static_cast<size_t>(step)] * 1000.0f;
            for (int j = 0; j < half; ++j) {
                const float ang = t_scaled * freqs[j];
                emb[static_cast<size_t>(j)] = std::cos(ang);
                emb[static_cast<size_t>(j + half)] = std::sin(ang);
            }
            cpu_gemm_nt(1, kHiddenDim, kTimeFreqDim, emb.data(), t_mlp0_w.data(), h0.data());
            for (int i = 0; i < kHiddenDim; ++i) {
                const size_t idx = static_cast<size_t>(i);
                h0[idx] = silu_f32(h0[idx] + t_mlp0_b[idx]);
            }
            cpu_gemm_nt(1, kHiddenDim, kHiddenDim, h0.data(), t_mlp2_w.data(), c_silu.data());
            for (int i = 0; i < kHiddenDim; ++i) {
                const size_t idx = static_cast<size_t>(i);
                c_silu[idx] = silu_f32(c_silu[idx] + t_mlp2_b[idx]);
            }

            for (int l = 0; l < kNumLayers; ++l) {
                float* dst = ada_blocks.data() + static_cast<size_t>(step * kNumLayers + l) * kAdaBlockDim;
                cpu_gemm_nt(1, kAdaBlockDim, kHiddenDim, c_silu.data(), ada_w[static_cast<size_t>(l)].data(), dst);
                const float* ab = ada_b[static_cast<size_t>(l)].data();
                for (int i = 0; i < kAdaBlockDim; ++i) dst[i] += ab[i];
            }
            float* fdst = ada_finals.data() + static_cast<size_t>(step) * kAdaFinalDim;
            cpu_gemm_nt(1, kAdaFinalDim, kHiddenDim, c_silu.data(), final_ada_w.data(), fdst);
            for (int i = 0; i < kAdaFinalDim; ++i) fdst[i] += final_ada_b[static_cast<size_t>(i)];
        }
    }

    void pack_prompt_cnn_cache(const float* est_cnn_cache, float* dst_cnn) const {
        const size_t num_slots = static_cast<size_t>(n_timesteps) * kNumLayers;

        // est_cnn_cache GGML [1024, 2, num_slots, 2] -> [num_slots, 2 (which), 2 (b), 2 (pad), 512]
        for (size_t slot = 0; slot < num_slots; ++slot) {
            for (size_t which = 0; which < 2; ++which) {
                for (size_t b = 0; b < kBatch; ++b) {
                    for (size_t p = 0; p < kConvPad; ++p) {
                        const float* src = est_cnn_cache +
                                           (((b * num_slots + slot) * kConvPad + p) * 1024u) +
                                           which * kHiddenDim;
                        float* dst = dst_cnn +
                                     ((((slot * 2u + which) * kBatch + b) * kConvPad + p) * kHiddenDim);
                        std::memcpy(dst, src, static_cast<size_t>(kHiddenDim) * sizeof(float));
                    }
                }
            }
        }
    }

    void pack_prompt_caches(const float* est_cnn_cache, const float* est_att_cache,
                            float* dst_cnn, float* dst_att) const {
        pack_prompt_cnn_cache(est_cnn_cache, dst_cnn);
        const size_t num_slots = static_cast<size_t>(n_timesteps) * kNumLayers;
        const size_t num_planes = num_slots * kNumHeads;

        // est_att_cache GGML [128, prompt_frames, num_slots * 8, 2] ->
        // [num_slots, 16 (b * 8 + h), cache_cap, 128] with prompt right-aligned at [100 .. cache_cap-1].
        const size_t pf = static_cast<size_t>(prompt_frames);
        const size_t cap = static_cast<size_t>(cache_cap);
        const size_t prompt_bytes = pf * kKvDim * sizeof(float);
        const size_t hist_bytes = static_cast<size_t>(kHistoryFrames) * kKvDim * sizeof(float);
        for (size_t slot = 0; slot < num_slots; ++slot) {
            for (size_t b = 0; b < kBatch; ++b) {
                for (size_t h = 0; h < kNumHeads; ++h) {
                    const size_t src_plane = b * num_planes + (slot * kNumHeads + h);
                    const float* src = est_att_cache + src_plane * pf * kKvDim;
                    float* dst_plane = dst_att +
                                       (slot * (kBatch * kNumHeads) + (b * kNumHeads + h)) * cap * kKvDim;
                    std::memset(dst_plane, 0, hist_bytes);
                    std::memcpy(dst_plane + static_cast<size_t>(kHistoryFrames) * kKvDim, src, prompt_bytes);
                }
            }
        }
    }

#if defined(__APPLE__) && defined(__OBJC__)
    void pack_prompt_caches_metal_f16(const float* est_cnn_cache, const float* est_att_cache,
                                      float* dst_cnn, uint16_t* dst_att) const {
        pack_prompt_cnn_cache(est_cnn_cache, dst_cnn);
        const size_t num_slots = static_cast<size_t>(n_timesteps) * kNumLayers;
        const size_t num_planes = num_slots * kNumHeads;

        // Pack prompt attention cache directly into clamped FP16 with zero temporary FP32 staging copy.
        const size_t pf = static_cast<size_t>(prompt_frames);
        const size_t cap = static_cast<size_t>(cache_cap);
        const size_t prompt_elems = pf * kKvDim;
        const size_t hist_bytes = static_cast<size_t>(kHistoryFrames) * kKvDim * sizeof(uint16_t);
        for (size_t slot = 0; slot < num_slots; ++slot) {
            for (size_t b = 0; b < kBatch; ++b) {
                for (size_t h = 0; h < kNumHeads; ++h) {
                    const size_t src_plane = b * num_planes + (slot * kNumHeads + h);
                    const float* src = est_att_cache + src_plane * prompt_elems;
                    uint16_t* dst_plane = dst_att +
                                          (slot * (kBatch * kNumHeads) + (b * kNumHeads + h)) * cap * kKvDim;
                    std::memset(dst_plane, 0, hist_bytes);
                    uint16_t* dst_prompt = dst_plane + static_cast<size_t>(kHistoryFrames) * kKvDim;
                    for (size_t i = 0; i < prompt_elems; ++i) {
                        dst_prompt[i] = f32_to_f16_ieee(src[i]);
                    }
                }
            }
        }
    }
#endif

    void run_chunk_cpu(const float* x_init_tc, const float* mu_tc, const float* spk_proj,
                       int T, std::vector<float>& x_tc) {
        const int M = kBatch * T;
        const int T_cache = est_frames;
        const int hist_len = est_frames - prompt_frames;
        x_tc.assign(x_init_tc, x_init_tc + static_cast<size_t>(T) * kMelDim);

        std::vector<float> x_cat(static_cast<size_t>(M) * kInProjDim, 0.0f);
        std::vector<float> h(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> hnorm(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> qkv(static_cast<size_t>(M) * kQkvDim);
        std::vector<float> q(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> k_new(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> v_new(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> attn_out(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> proj_out(static_cast<size_t>(M) * kHiddenDim);
        std::vector<float> col(static_cast<size_t>(M) * kConvInDim);
        std::vector<float> mlp_h(static_cast<size_t>(M) * kMlpDim);
        std::vector<float> dphi_all(static_cast<size_t>(M) * kMelDim);
        std::vector<float> attn_scores(static_cast<size_t>(T + T_cache));

        const size_t cnn_slot_elems = static_cast<size_t>(kBatch * kConvPad * kHiddenDim);
        const size_t att_layer_elems = static_cast<size_t>(kBatch * kNumHeads) *
                                       static_cast<size_t>(cache_cap) * kKvDim;

        for (int step = 0; step < n_timesteps; ++step) {
            const float dt = t_span[static_cast<size_t>(step) + 1] - t_span[static_cast<size_t>(step)];

            std::fill(x_cat.begin(), x_cat.end(), 0.0f);
            for (int t = 0; t < T; ++t) {
                float* r0 = x_cat.data() + static_cast<size_t>(t) * kInProjDim;
                float* r1 = x_cat.data() + static_cast<size_t>(T + t) * kInProjDim;
                const float* xt = x_tc.data() + static_cast<size_t>(t) * kMelDim;
                std::memcpy(r0 + 0 * kMelDim, xt, kMelDim * sizeof(float));
                std::memcpy(r0 + 1 * kMelDim, mu_tc + static_cast<size_t>(t) * kMelDim, kMelDim * sizeof(float));
                std::memcpy(r0 + 2 * kMelDim, spk_proj, kMelDim * sizeof(float));
                std::memcpy(r1 + 0 * kMelDim, xt, kMelDim * sizeof(float));
            }
            cpu_gemm_nt(M, kHiddenDim, kInProjDim, x_cat.data(), in_proj_w.data(), h.data());
            for (int m = 0; m < M; ++m) {
                float* hr = h.data() + static_cast<size_t>(m) * kHiddenDim;
                for (int c = 0; c < kHiddenDim; ++c) hr[c] += in_proj_b[static_cast<size_t>(c)];
            }

            for (int l = 0; l < kNumLayers; ++l) {
                const BlockWeightsHost& blk = cpu_blocks[static_cast<size_t>(l)];
                const size_t slot = static_cast<size_t>(step * kNumLayers + l);
                const float* ada = ada_blocks.data() + slot * kAdaBlockDim;

                // Sub-block 1: MSA
                layernorm_mod_cpu(h.data(), ada + 0 * kHiddenDim, ada + 1 * kHiddenDim,
                                  hnorm.data(), M, kHiddenDim, kDitLnEps);
                cpu_gemm_nt(M, kQkvDim, kHiddenDim, hnorm.data(), blk.qkv_w.data(), qkv.data());
                qkv_bias_norm_cpu(qkv.data(), blk.qkv_b.data(), blk.q_nw.data(), blk.q_nb.data(),
                                  blk.k_nw.data(), blk.k_nb.data(), q.data(), k_new.data(), v_new.data(), M);
                attn_and_update_cpu(q.data(), k_new.data(), v_new.data(),
                                    cpu_att_cache.data() + slot * att_layer_elems,
                                    attn_out.data(), attn_scores, T, T_cache, hist_len, cache_cap);
                cpu_gemm_nt(M, kHiddenDim, kHiddenDim, attn_out.data(), blk.proj_w.data(), proj_out.data());
                add_gated_res_cpu(h.data(), proj_out.data(), blk.proj_b.data(), ada + 2 * kHiddenDim, M, kHiddenDim);

                // Sub-block 2: CausalConvBlock
                layernorm_mod_cpu(h.data(), ada + 6 * kHiddenDim, ada + 7 * kHiddenDim,
                                  hnorm.data(), M, kHiddenDim, kDitLnEps);
                conv_im2col_and_update_cpu(hnorm.data(),
                                           cpu_cnn_cache.data() + (slot * 2 + 0) * cnn_slot_elems, col.data(), T);
                cpu_gemm_nt(M, kHiddenDim, kConvInDim, col.data(), blk.conv1_w.data(), proj_out.data());
                bias_ln_mish_cpu(proj_out.data(), blk.conv1_b.data(),
                                 blk.conv_ln_w.data(), blk.conv_ln_b.data(), hnorm.data(), M);
                conv_im2col_and_update_cpu(hnorm.data(),
                                           cpu_cnn_cache.data() + (slot * 2 + 1) * cnn_slot_elems, col.data(), T);
                cpu_gemm_nt(M, kHiddenDim, kConvInDim, col.data(), blk.conv2_w.data(), proj_out.data());
                add_gated_res_cpu(h.data(), proj_out.data(), blk.conv2_b.data(), ada + 8 * kHiddenDim, M, kHiddenDim);

                // Sub-block 3: MLP
                layernorm_mod_cpu(h.data(), ada + 3 * kHiddenDim, ada + 4 * kHiddenDim,
                                  hnorm.data(), M, kHiddenDim, kDitLnEps);
                cpu_gemm_nt(M, kMlpDim, kHiddenDim, hnorm.data(), blk.fc1_w.data(), mlp_h.data());
                for (int m = 0; m < M; ++m) {
                    float* mr = mlp_h.data() + static_cast<size_t>(m) * kMlpDim;
                    for (int c = 0; c < kMlpDim; ++c) mr[c] = gelu_tanh_cpu(mr[c] + blk.fc1_b[static_cast<size_t>(c)]);
                }
                cpu_gemm_nt(M, kHiddenDim, kMlpDim, mlp_h.data(), blk.fc2_w.data(), proj_out.data());
                add_gated_res_cpu(h.data(), proj_out.data(), blk.fc2_b.data(), ada + 5 * kHiddenDim, M, kHiddenDim);
            }

            // Final layer + CFG Euler update
            const float* ada_f = ada_finals.data() + static_cast<size_t>(step) * kAdaFinalDim;
            layernorm_mod_cpu(h.data(), ada_f, ada_f + kHiddenDim, hnorm.data(), M, kHiddenDim, kDitLnEps);
            cpu_gemm_nt(M, kMelDim, kHiddenDim, hnorm.data(), final_w.data(), dphi_all.data());
            for (int t = 0; t < T; ++t) {
                float* xt = x_tc.data() + static_cast<size_t>(t) * kMelDim;
                const float* d0 = dphi_all.data() + static_cast<size_t>(t) * kMelDim;
                const float* d1 = dphi_all.data() + static_cast<size_t>(T + t) * kMelDim;
                for (int c = 0; c < kMelDim; ++c) {
                    const float fb = final_b[static_cast<size_t>(c)];
                    xt[c] += dt * ((1.0f + kCfgRate) * (d0[c] + fb) - kCfgRate * (d1[c] + fb));
                }
            }
        }
    }
};

T2wDit::T2wDit() : impl_(new Impl()) {}
T2wDit::~T2wDit() = default;

bool T2wDit::metal_available() {
#if defined(__APPLE__) && defined(__OBJC__)
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil;
    }
#else
    return false;
#endif
}

bool T2wDit::cuda_available() {
#if defined(STRATA_OMNI_CUDA)
    return t2w_dit_cuda_is_available();
#else
    return false;
#endif
}

bool T2wDit::is_loaded() const { return impl_->loaded; }
bool T2wDit::using_metal() const { return impl_->use_metal; }
bool T2wDit::using_cuda() const { return impl_->use_cuda; }
size_t T2wDit::gpu_alloc_bytes() const {
#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) return impl_->metal_alloc_bytes();
#endif
#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda && impl_->cuda) return t2w_dit_cuda_alloc_bytes(impl_->cuda);
#endif
    return 0u;
}
void T2wDit::set_cuda_graph_enabled(bool enabled) {
#if defined(STRATA_OMNI_CUDA)
    if (impl_->cuda) t2w_dit_cuda_set_graph_enabled(impl_->cuda, enabled);
#else
    (void)enabled;
#endif
}
int T2wDit::n_timesteps() const { return impl_->n_timesteps; }
int T2wDit::prompt_frames() const { return impl_->prompt_frames; }
int T2wDit::current_cache_frames() const { return impl_->est_frames; }

bool T2wDit::Impl::load_impl(const std::string& flow_matching_gguf,
                             bool req_metal,
                             bool req_cuda,
                             std::string& err) {
#if !defined(STRATA_OMNI_CUDA)
    if (req_cuda) {
        err = "T2wDit: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
        return false;
    }
#endif
#if !(defined(__APPLE__) && defined(__OBJC__))
    if (req_metal) {
        err = "T2wDit: Metal backend is only available on Apple platforms";
        return false;
    }
#endif

    strata_vit::Gguf gg;
    if (!gg.open(flow_matching_gguf, err)) return false;

    if (!read_mat_f32(gg, "estimator.t_embedder.mlp.0.weight", kTimeFreqDim, kHiddenDim, t_mlp0_w, err) ||
        !read_vec_f32(gg, "estimator.t_embedder.mlp.0.bias", kHiddenDim, t_mlp0_b, err) ||
        !read_mat_f32(gg, "estimator.t_embedder.mlp.2.weight", kHiddenDim, kHiddenDim, t_mlp2_w, err) ||
        !read_vec_f32(gg, "estimator.t_embedder.mlp.2.bias", kHiddenDim, t_mlp2_b, err)) {
        return false;
    }
    ada_w.resize(kNumLayers);
    ada_b.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string lp = "estimator.blocks." + std::to_string(l) + ".";
        if (!read_mat_f32(gg, lp + "adaLN_modulation.1.weight", kHiddenDim, kAdaBlockDim,
                          ada_w[static_cast<size_t>(l)], err) ||
            !read_vec_f32(gg, lp + "adaLN_modulation.1.bias", kAdaBlockDim,
                          ada_b[static_cast<size_t>(l)], err)) {
            return false;
        }
    }
    if (!read_mat_f32(gg, "estimator.final_layer.adaLN_modulation.1.weight", kHiddenDim, kAdaFinalDim,
                      final_ada_w, err) ||
        !read_vec_f32(gg, "estimator.final_layer.adaLN_modulation.1.bias", kAdaFinalDim,
                      final_ada_b, err)) {
        return false;
    }

    std::vector<float> in_w, in_b, fin_w, fin_b;
    if (!read_mat_f32(gg, "estimator.in_proj.weight", kInProjDim, kHiddenDim, in_w, err) ||
        !read_vec_f32(gg, "estimator.in_proj.bias", kHiddenDim, in_b, err) ||
        !read_mat_f32(gg, "estimator.final_layer.linear.weight", kHiddenDim, kMelDim, fin_w, err) ||
        !read_vec_f32(gg, "estimator.final_layer.linear.bias", kMelDim, fin_b, err)) {
        return false;
    }

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
    if (req_metal || req_cuda) {
        std::vector<uint8_t> mat_f32_arena, mat_f16_arena, vec_arena;
        PackedDitLayout layout;
        if (!pack_dit_arenas(gg, in_w, in_b, fin_w, fin_b,
                             mat_f32_arena, mat_f16_arena, vec_arena, layout, err)) {
            return false;
        }
#if defined(__APPLE__) && defined(__OBJC__)
        if (req_metal) {
            if (!init_metal_pipelines(err)) return false;
            auto to_m = [](const PackedDitMat& m) { return MetalMat{m.offset, m.rows, m.cols, nil}; };
            in_proj_m = to_m(layout.in_proj_w);
            in_proj_b_off = layout.in_proj_b;
            final_m = to_m(layout.final_w);
            final_b_off = layout.final_b;
            m_blocks.resize(kNumLayers);
            for (int l = 0; l < kNumLayers; ++l) {
                const auto& src = layout.blocks[static_cast<size_t>(l)];
                auto& dst = m_blocks[static_cast<size_t>(l)];
                dst.qkv_w = to_m(src.qkv_w);
                dst.qkv_b = src.qkv_b;
                dst.q_nw = src.q_nw;
                dst.q_nb = src.q_nb;
                dst.k_nw = src.k_nw;
                dst.k_nb = src.k_nb;
                dst.proj_w = to_m(src.proj_w);
                dst.proj_b = src.proj_b;
                dst.conv1_w = to_m(src.conv1_w);
                dst.conv1_b = src.conv1_b;
                dst.conv_ln_w = src.conv_ln_w;
                dst.conv_ln_b = src.conv_ln_b;
                dst.conv2_w = to_m(src.conv2_w);
                dst.conv2_b = src.conv2_b;
                dst.fc1_w = to_m(src.fc1_w);
                dst.fc1_b = src.fc1_b;
                dst.fc2_w = to_m(src.fc2_w);
                dst.fc2_b = src.fc2_b;
            }
            if (!bind_metal_weights(mat_f32_arena, mat_f16_arena, vec_arena, err)) return false;
            use_metal = true;
            loaded = true;
            return true;
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (req_cuda) {
            auto to_c = [](const PackedDitMat& m) { return T2wDitCudaMat{m.offset, m.rows, m.cols}; };
            T2wDitCudaLayout cl;
            cl.in_proj_w = to_c(layout.in_proj_w);
            cl.in_proj_b = layout.in_proj_b;
            cl.final_w = to_c(layout.final_w);
            cl.final_b = layout.final_b;
            cl.blocks.resize(kNumLayers);
            for (int l = 0; l < kNumLayers; ++l) {
                const auto& src = layout.blocks[static_cast<size_t>(l)];
                auto& dst = cl.blocks[static_cast<size_t>(l)];
                dst.qkv_w = to_c(src.qkv_w);
                dst.qkv_b = src.qkv_b;
                dst.q_nw = src.q_nw;
                dst.q_nb = src.q_nb;
                dst.k_nw = src.k_nw;
                dst.k_nb = src.k_nb;
                dst.proj_w = to_c(src.proj_w);
                dst.proj_b = src.proj_b;
                dst.conv1_w = to_c(src.conv1_w);
                dst.conv1_b = src.conv1_b;
                dst.conv_ln_w = src.conv_ln_w;
                dst.conv_ln_b = src.conv_ln_b;
                dst.conv2_w = to_c(src.conv2_w);
                dst.conv2_b = src.conv2_b;
                dst.fc1_w = to_c(src.fc1_w);
                dst.fc1_b = src.fc1_b;
                dst.fc2_w = to_c(src.fc2_w);
                dst.fc2_b = src.fc2_b;
            }
            cuda = t2w_dit_cuda_create(mat_f32_arena, mat_f16_arena, vec_arena, cl, err);
            if (!cuda) return false;
            use_cuda = true;
            loaded = true;
            return true;
        }
#endif
    }
#endif

    in_proj_w = std::move(in_w);
    in_proj_b = std::move(in_b);
    final_w = std::move(fin_w);
    final_b = std::move(fin_b);
    cpu_blocks.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        if (!load_block_weights(gg, l, cpu_blocks[static_cast<size_t>(l)], err)) return false;
    }
    use_metal = false;
    use_cuda = false;
    loaded = true;
    return true;
}

bool T2wDit::load(const std::string& flow_matching_gguf, bool use_metal, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_impl(flow_matching_gguf, use_metal, /*req_cuda=*/false, err);
}

bool T2wDit::load_cuda(const std::string& flow_matching_gguf, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_impl(flow_matching_gguf, /*req_metal=*/false, /*req_cuda=*/true, err);
}

bool T2wDit::init_prompt_cache(const float* est_cnn_cache, size_t est_cnn_floats,
                               const float* est_att_cache, size_t est_att_floats,
                               int prompt_frames, int n_timesteps, std::string& err) {
    if (!impl_->loaded) { err = "T2wDit: model not loaded"; return false; }
    if (prompt_frames < 1 || prompt_frames > kMaxPromptFrames) {
        err = "T2wDit: invalid prompt_frames=" + std::to_string(prompt_frames) +
              " (expected [1, " + std::to_string(kMaxPromptFrames) + "])";
        return false;
    }
    if (n_timesteps < 1 || n_timesteps > kMaxTimesteps) {
        err = "T2wDit: invalid n_timesteps=" + std::to_string(n_timesteps) +
              " (expected [1, " + std::to_string(kMaxTimesteps) + "])";
        return false;
    }
    if (!est_cnn_cache || !est_att_cache) { err = "T2wDit: null prompt cache pointer"; return false; }

    const uint64_t num_slots = static_cast<uint64_t>(n_timesteps) * kNumLayers;
    const uint64_t expected_cnn = 1024ull * kConvPad * num_slots * kBatch;
    const uint64_t expected_att = static_cast<uint64_t>(kKvDim) * static_cast<uint64_t>(prompt_frames) *
                                  (num_slots * kNumHeads) * kBatch;
    if (static_cast<uint64_t>(est_cnn_floats) != expected_cnn) {
        err = "T2wDit: est_cnn_cache size mismatch (got " + std::to_string(est_cnn_floats) +
              ", expected " + std::to_string(expected_cnn) + ")";
        return false;
    }
    if (static_cast<uint64_t>(est_att_floats) != expected_att) {
        err = "T2wDit: est_att_cache size mismatch (got " + std::to_string(est_att_floats) +
              ", expected " + std::to_string(expected_att) + ")";
        return false;
    }

    const bool reuse_ada = (impl_->precomputed_n_timesteps == n_timesteps &&
                            !impl_->ada_blocks.empty() && !impl_->ada_finals.empty());
    if (!reuse_ada && impl_->ada_w.empty()) {
        err = "T2wDit: cannot re-initialize with a different n_timesteps after adaLN weights were released";
        return false;
    }

    impl_->cache_ready = false;
    impl_->cache_dirty = false;
    impl_->prompt_frames = prompt_frames;
    impl_->n_timesteps = n_timesteps;
    impl_->est_frames = prompt_frames;
    impl_->cache_cap = prompt_frames + kHistoryFrames;
    impl_->rng.seed(42u);

    if (!reuse_ada) {
        impl_->precompute_ada_conditions();
        impl_->precomputed_n_timesteps = n_timesteps;
        impl_->release_ada_host_weights();
    }

    const size_t cnn_floats = static_cast<size_t>(expected_cnn);
    const size_t att_floats = static_cast<size_t>(num_slots) * (kBatch * kNumHeads) *
                              static_cast<size_t>(impl_->cache_cap) * kKvDim;

#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) {
        @autoreleasepool {
            if (!impl_->m_ada_buf || !reuse_ada) {
                const size_t ada_blk_bytes = impl_->ada_blocks.size() * sizeof(float);
                const size_t ada_fin_bytes = impl_->ada_finals.size() * sizeof(float);
                impl_->ada_final_base_bytes = align256(ada_blk_bytes);
                const size_t ada_total = impl_->ada_final_base_bytes + ada_fin_bytes;
                impl_->m_ada_buf = [impl_->dev newBufferWithLength:std::max<size_t>(align256(ada_total), 256)
                                                           options:MTLResourceStorageModeShared];
                if (!impl_->m_ada_buf) {
                    err = "T2wDit: Metal adaLN buffer allocation failed";
                    return false;
                }
                uint8_t* ada_ptr = static_cast<uint8_t*>([impl_->m_ada_buf contents]);
                std::memcpy(ada_ptr, impl_->ada_blocks.data(), ada_blk_bytes);
                std::memcpy(ada_ptr + impl_->ada_final_base_bytes, impl_->ada_finals.data(), ada_fin_bytes);
            }

            impl_->m_cnn_cache = [impl_->dev newBufferWithLength:std::max<size_t>(align256(cnn_floats * sizeof(float)), 256)
                                                         options:MTLResourceStorageModeShared];
            impl_->m_att_cache = [impl_->dev newBufferWithLength:std::max<size_t>(align256(att_floats * sizeof(uint16_t)), 256)
                                                         options:MTLResourceStorageModeShared];
            if (!impl_->m_cnn_cache || !impl_->m_att_cache) {
                err = "T2wDit: Metal prompt cache buffer allocation failed";
                return false;
            }

            float* dst_cnn = static_cast<float*>([impl_->m_cnn_cache contents]);
            uint16_t* dst_att = static_cast<uint16_t*>([impl_->m_att_cache contents]);
            impl_->pack_prompt_caches_metal_f16(est_cnn_cache, est_att_cache, dst_cnn, dst_att);
            impl_->base_cnn_cache.assign(dst_cnn, dst_cnn + cnn_floats);
            impl_->cache_ready = true;
            return true;
        }
    }
#endif

#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda) {
        std::vector<float> host_cnn(cnn_floats);
        std::vector<float> host_att(att_floats);
        impl_->pack_prompt_caches(est_cnn_cache, est_att_cache, host_cnn.data(), host_att.data());
        if (!t2w_dit_cuda_init_prompt_cache(impl_->cuda, impl_->t_span,
                                            impl_->ada_blocks, impl_->ada_finals,
                                            /*upload_ada=*/!reuse_ada,
                                            host_cnn.data(), cnn_floats,
                                            host_att.data(), att_floats,
                                            prompt_frames, n_timesteps, err)) {
            impl_->cache_ready = false;
            return false;
        }
        impl_->cache_ready = true;
        return true;
    }
#endif

    impl_->cpu_cnn_cache.resize(cnn_floats);
    impl_->cpu_att_cache.resize(att_floats);
    impl_->pack_prompt_caches(est_cnn_cache, est_att_cache,
                              impl_->cpu_cnn_cache.data(), impl_->cpu_att_cache.data());
    impl_->base_cnn_cache = impl_->cpu_cnn_cache;
    impl_->cache_ready = true;
    return true;
}

void T2wDit::unload() {
    impl_.reset(new Impl());
}

void T2wDit::reset_to_prompt(uint32_t seed) {
    impl_->rng.seed(seed);
    if (!impl_->cache_ready) return;

#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal && impl_->m_cnn_cache) {
        std::memcpy([impl_->m_cnn_cache contents],
                    impl_->base_cnn_cache.data(),
                    impl_->base_cnn_cache.size() * sizeof(float));
        impl_->est_frames = impl_->prompt_frames;
        impl_->cache_dirty = false;
        return;
    }
#endif
#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda && impl_->cuda) {
        std::string rerr;
        if (!t2w_dit_cuda_reset_to_prompt(impl_->cuda, rerr)) {
            std::fprintf(stderr, "T2wDit: CUDA reset_to_prompt failed: %s\n", rerr.c_str());
            impl_->cache_dirty = true;
            return;
        }
        impl_->est_frames = impl_->prompt_frames;
        impl_->cache_dirty = false;
        return;
    }
#endif
    impl_->cpu_cnn_cache = impl_->base_cnn_cache;
    impl_->est_frames = impl_->prompt_frames;
    impl_->cache_dirty = false;
}

bool T2wDit::run_chunk(const float* mu_tc, int T, const float* spk_proj,
                       float temperature, std::vector<float>& mel_out_ct, std::string& err,
                       const float* noise_override) {
    mel_out_ct.clear();
    if (!impl_->loaded) { err = "T2wDit: model not loaded"; return false; }
    if (!impl_->cache_ready) { err = "T2wDit: prompt cache not initialized"; return false; }
    if (impl_->cache_dirty) {
        err = "T2wDit: cache is dirty after prior CUDA error; call reset_to_prompt()";
        return false;
    }
    if (!mu_tc || !spk_proj) { err = "T2wDit: null input pointer"; return false; }
    if (T < 1 || T > kMaxChunkT) {
        err = "T2wDit: invalid chunk length T=" + std::to_string(T) +
              " (expected [1, " + std::to_string(kMaxChunkT) + "])";
        return false;
    }
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        err = "T2wDit: invalid temperature";
        return false;
    }

    // Initial noise x in [T, 80] time-major (matches GGML [C=80, T] fastest-dim-first order: c + 80*t).
    const size_t n_mel_elems = static_cast<size_t>(T) * kMelDim;
    std::vector<float> x_init_tc(n_mel_elems);
    if (noise_override) {
        std::memcpy(x_init_tc.data(), noise_override, n_mel_elems * sizeof(float));
    } else {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < n_mel_elems; ++i) {
            x_init_tc[i] = temperature * dist(impl_->rng);
        }
    }

    std::vector<float> x_out_tc;
#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) {
        if (!impl_->run_chunk_metal(x_init_tc.data(), mu_tc, spk_proj, T, x_out_tc, err)) return false;
    } else
#endif
#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda) {
        if (!t2w_dit_cuda_run_chunk(impl_->cuda, x_init_tc.data(), mu_tc, spk_proj,
                                    T, impl_->est_frames, x_out_tc, err)) {
            impl_->cache_dirty = true;
            return false;
        }
    } else
#endif
    {
        impl_->run_chunk_cpu(x_init_tc.data(), mu_tc, spk_proj, T, x_out_tc);
    }

    impl_->est_frames = std::min(impl_->est_frames + T, impl_->prompt_frames + kHistoryFrames);

    // Output channel-major [80, T]: mel_out_ct[c * T + t] = x_out_tc[t * 80 + c].
    mel_out_ct.resize(n_mel_elems);
    for (int t = 0; t < T; ++t) {
        const float* xt = x_out_tc.data() + static_cast<size_t>(t) * kMelDim;
        for (int c = 0; c < kMelDim; ++c) {
            mel_out_ct[static_cast<size_t>(c) * T + t] = xt[c];
        }
    }
    return true;
}

}  // namespace strata_omni
