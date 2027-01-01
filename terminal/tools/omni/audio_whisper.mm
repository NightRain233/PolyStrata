// terminal/tools/omni/audio_whisper.mm - MiniCPM-o 5.5 Whisper audio encoder + projector + AvgPool.
//
// Compiles as Objective-C++ on Apple platforms (Metal + MPSMatrixMultiplication + Accelerate)
// and as plain C++17 on non-Apple platforms (portable CPU fallback).
#include "audio_whisper.hpp"

#include "gguf_lite.h"
#include "vit_f16.h"

#if defined(STRATA_OMNI_CUDA)
#include "audio_whisper_cuda.hpp"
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
#include <vector>

namespace strata_omni {

namespace {

constexpr int kWhisperNfft = 400;
constexpr int kWhisperHop = 160;
constexpr int kWhisperHalf = 200;
constexpr int kWhisperFreqBins = 201;
constexpr double kPi = 3.14159265358979323846;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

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
        // Subnormal or zero in FP16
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

inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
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

struct DftTables {
    float hann[kWhisperNfft];
    std::vector<float> cos_mat;  // [201, 400]
    std::vector<float> sin_mat;  // [201, 400]

    DftTables() : cos_mat(kWhisperFreqBins * kWhisperNfft), sin_mat(kWhisperFreqBins * kWhisperNfft) {
        for (int n = 0; n < kWhisperNfft; ++n) {
            hann[n] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * n / kWhisperNfft)));
        }
        for (int k = 0; k < kWhisperFreqBins; ++k) {
            const double freq = 2.0 * kPi * k / kWhisperNfft;
            for (int n = 0; n < kWhisperNfft; ++n) {
                const double ang = freq * n;
                cos_mat[static_cast<size_t>(k) * kWhisperNfft + n] = static_cast<float>(std::cos(ang));
                sin_mat[static_cast<size_t>(k) * kWhisperNfft + n] = static_cast<float>(std::sin(ang));
            }
        }
    }
};

const DftTables& dft_tables() {
    static const DftTables tables;
    return tables;
}

void layernorm_cpu(const float* x, float* y, int T, int D, const float* w, const float* b, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        double sum = 0.0;
        for (int i = 0; i < D; ++i) sum += xr[i];
        const double mean = sum / D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / D) + eps);
        const float mean_f = static_cast<float>(mean);
        for (int i = 0; i < D; ++i) {
            yr[i] = (xr[i] - mean_f) * inv_std * w[i] + b[i];
        }
    }
}

void run_conv1d_gelu(const float* x,
                     int T_in,
                     int in_c,
                     const float* w_perm,  // [out_c, 3, in_c]
                     const float* bias,    // [out_c]
                     int out_c,
                     int stride,
                     std::vector<float>& y_out,
                     int& T_out) {
    T_out = (T_in + 2 - 3) / stride + 1;
    const int K = 3 * in_c;
    std::vector<float> col(static_cast<size_t>(T_out) * K, 0.0f);
    for (int t = 0; t < T_out; ++t) {
        const int base = t * stride - 1;
        for (int kk = 0; kk < 3; ++kk) {
            const int ti = base + kk;
            if (ti >= 0 && ti < T_in) {
                std::memcpy(col.data() + (static_cast<size_t>(t) * 3 + kk) * in_c,
                            x + static_cast<size_t>(ti) * in_c,
                            static_cast<size_t>(in_c) * sizeof(float));
            }
        }
    }
    y_out.resize(static_cast<size_t>(T_out) * out_c);
    cpu_gemm_nt(T_out, out_c, K, col.data(), w_perm, y_out.data());
    for (int t = 0; t < T_out; ++t) {
        float* row = y_out.data() + static_cast<size_t>(t) * out_c;
        for (int c = 0; c < out_c; ++c) {
            row[c] = gelu_erf(row[c] + bias[c]);
        }
    }
}

bool get_u32_any(const strata_vit::Gguf& gg, const std::vector<std::string>& keys, uint32_t& out) {
    for (const auto& k : keys) {
        if (gg.get_u32(k, out)) return true;
    }
    return false;
}

bool read_u32_bounded(const strata_vit::Gguf& gg,
                      const std::vector<std::string>& keys,
                      uint32_t min_v,
                      uint32_t max_v,
                      const char* label,
                      int& out,
                      std::string& err) {
    uint32_t u = 0;
    if (!get_u32_any(gg, keys, u)) return true;
    if (u < min_v || u > max_v) {
        err = std::string("audio gguf invalid ") + label + "=" + std::to_string(u) +
              " (expected [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])";
        return false;
    }
    out = static_cast<int>(u);
    return true;
}

bool get_f32_array_any(const strata_vit::Gguf& gg, const std::vector<std::string>& keys, std::vector<float>& out) {
    for (const auto& k : keys) {
        if (gg.get_f32_array(k, out)) return true;
    }
    return false;
}

const strata_vit::GgufTensorInfo* find_tensor_any(const strata_vit::Gguf& gg,
                                                  const std::vector<std::string>& names) {
    for (const auto& n : names) {
        if (const auto* t = gg.tensor(n)) return t;
    }
    return nullptr;
}

const strata_vit::GgufTensorInfo* find_block_tensor(const strata_vit::Gguf& gg,
                                                    int layer,
                                                    const std::vector<std::string>& suffixes) {
    const std::string p0 = "encoder.blocks." + std::to_string(layer) + ".";
    const std::string p1 = "encoder.layers." + std::to_string(layer) + ".";
    for (const auto& s : suffixes) {
        if (const auto* t = gg.tensor(p0 + s)) return t;
        if (const auto* t = gg.tensor(p1 + s)) return t;
    }
    return nullptr;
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

bool read_tensor_f32_checked(const strata_vit::Gguf& gg,
                             const strata_vit::GgufTensorInfo* t,
                             int64_t expected_nelem,
                             const std::string& label,
                             std::vector<float>& dst,
                             std::string& err) {
    if (!t) {
        err = "audio gguf missing tensor: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (expected_nelem > 0 && t->nelem() != expected_nelem) {
        err = "audio gguf tensor " + t->name + " has " + std::to_string(t->nelem()) +
              " elements, expected " + std::to_string(expected_nelem);
        return false;
    }
    dst.resize(static_cast<size_t>(t->nelem()));
    return gg.read_f32(*t, dst.data(), err);
}

bool read_matrix_f16_raw(const strata_vit::Gguf& gg,
                         const strata_vit::GgufTensorInfo* t,
                         int expected_in,
                         int expected_out,
                         const std::string& label,
                         std::vector<uint16_t>& dst,
                         std::string& err) {
    if (!t) {
        err = "audio gguf missing matrix: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (t->ne.size() != 2 || t->ne[0] != expected_in || t->ne[1] != expected_out) {
        err = "audio gguf matrix " + t->name + " shape mismatch (expected [" +
              std::to_string(expected_in) + ", " + std::to_string(expected_out) + "])";
        return false;
    }
    const size_t n = static_cast<size_t>(t->nelem());
    dst.resize(n);
    if (t->type == strata_vit::GT_F16) {
        return gg.read_raw(*t, dst.data(), err);
    }
    std::vector<float> tmp(n);
    if (!gg.read_f32(*t, tmp.data(), err)) return false;
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16_ieee(tmp[i]);
    return true;
}

bool read_matrix_f32(const strata_vit::Gguf& gg,
                     const strata_vit::GgufTensorInfo* t,
                     int expected_in,
                     int expected_out,
                     const std::string& label,
                     std::vector<float>& dst,
                     std::string& err) {
    if (!t) {
        err = "audio gguf missing matrix: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (t->ne.size() != 2 || t->ne[0] != expected_in || t->ne[1] != expected_out) {
        err = "audio gguf matrix " + t->name + " shape mismatch (expected [" +
              std::to_string(expected_in) + ", " + std::to_string(expected_out) + "])";
        return false;
    }
    dst.resize(static_cast<size_t>(t->nelem()));
    return gg.read_f32(*t, dst.data(), err);
}

// Build a clean synthetic Whisper-like triangular mel filterbank [n_mel, n_fft] for unit tests.
std::vector<float> build_synthetic_mel_filters(int n_mel, int n_fft) {
    std::vector<float> f(static_cast<size_t>(n_mel) * n_fft, 0.0f);
    auto hz_to_mel = [](double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); };
    auto mel_to_hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    const double sr = 16000.0;
    const double m_min = hz_to_mel(0.0);
    const double m_max = hz_to_mel(sr * 0.5);
    std::vector<double> pts(static_cast<size_t>(n_mel) + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        pts[static_cast<size_t>(i)] = mel_to_hz(m_min + (m_max - m_min) * i / (n_mel + 1));
    }
    for (int m = 0; m < n_mel; ++m) {
        const double f_l = pts[static_cast<size_t>(m)];
        const double f_c = pts[static_cast<size_t>(m) + 1];
        const double f_r = pts[static_cast<size_t>(m) + 2];
        const double norm = 2.0 / std::max(f_r - f_l, 1e-6);
        for (int k = 0; k < n_fft; ++k) {
            const double fk = (sr * 0.5) * k / (n_fft - 1);
            double w = 0.0;
            if (fk >= f_l && fk <= f_c && f_c > f_l) {
                w = (fk - f_l) / (f_c - f_l);
            } else if (fk > f_c && fk <= f_r && f_r > f_c) {
                w = (f_r - fk) / (f_r - f_c);
            }
            f[static_cast<size_t>(m) * n_fft + k] = static_cast<float>(w * norm * 100.0);
        }
    }
    return f;
}

#if defined(__APPLE__) && defined(__OBJC__)
static const char* kWhisperMslSource = R"WHMSL(
#include <metal_stdlib>
using namespace metal;

struct WhPosArgs  { uint T; uint D; uint kv_len; };
struct WhLnArgs   { uint T; uint D; float eps; };
struct WhQkvArgs  { uint T; uint D; uint H; uint HD; uint kv_len; uint n_ctx; uint has_kb; };
struct WhAttnArgs { uint T; uint D; uint H; uint HD; uint total_len; uint n_ctx; float scale; };
struct WhBiasArgs { uint T; uint D; };
struct WhPoolArgs { uint out_toks; uint out_dim; uint pool_step; };

inline float erf_as(float x) {
    const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                            - 0.284496736f) * t + 0.254829592f) * t * metal::precise::exp(-x * x);
    return copysign(y, x);
}

kernel void wh_add_pos_f32(
    device float*       x_f32   [[buffer(0)]],
    device const float* pos_f32 [[buffer(1)]],
    constant WhPosArgs& a       [[buffer(2)]],
    uint row                    [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort nt                   [[threads_per_threadgroup]]) {
    if (row >= a.T) return;
    const ulong xb = (ulong)row * a.D;
    const ulong pb = (ulong)(a.kv_len + row) * a.D;
    for (uint i = tid; i < a.D; i += nt) {
        x_f32[xb + i] += pos_f32[pb + i];
    }
}

kernel void wh_layernorm_f32_to_f16(
    device const float* x_f32   [[buffer(0)]],
    device const float* w_f32   [[buffer(1)]],
    device const float* b_f32   [[buffer(2)]],
    device half*        out_f16 [[buffer(3)]],
    constant WhLnArgs&  a       [[buffer(4)]],
    uint row                    [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort nt                   [[threads_per_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort nsg                  [[simdgroups_per_threadgroup]]) {
    if (row >= a.T) return;
    threadgroup float sm[32];
    threadgroup float s_scalar;
    const ulong base = (ulong)row * a.D;

    float sum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) sum += x_f32[base + i];
    sum = simd_sum(sum);
    if (lane == 0) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = (lane < nsg) ? sm[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) s_scalar = total / float(a.D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_scalar;

    float var_sum = 0.0f;
    for (uint i = tid; i < a.D; i += nt) {
        const float d = x_f32[base + i] - mean;
        var_sum += d * d;
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0) sm[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float vtot = (lane < nsg) ? sm[lane] : 0.0f;
        vtot = simd_sum(vtot);
        if (lane == 0) s_scalar = rsqrt(vtot / float(a.D) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = s_scalar;

    for (uint i = tid; i < a.D; i += nt) {
        const float v = (x_f32[base + i] - mean) * inv_std * w_f32[i] + b_f32[i];
        out_f16[base + i] = half(clamp(v, -65504.0f, 65504.0f));
    }
}

kernel void wh_qkv_to_kvcache(
    device float*       q_f32   [[buffer(0)]],
    device const float* k_f32   [[buffer(1)]],
    device const float* v_f32   [[buffer(2)]],
    device const float* qb_f32  [[buffer(3)]],
    device const float* kb_f32  [[buffer(4)]],
    device const float* vb_f32  [[buffer(5)]],
    device half*        k_cache [[buffer(6)]],
    device half*        v_cache [[buffer(7)]],
    constant WhQkvArgs& a       [[buffer(8)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    uint2 lid                   [[thread_position_in_threadgroup]],
    uint2 nt                    [[threads_per_threadgroup]]) {
    const uint t = gid.x;
    const uint h = gid.y;
    if (t >= a.T || h >= a.H) return;
    const ulong src_base = (ulong)t * a.D + (ulong)h * a.HD;
    const ulong dst_base = ((ulong)h * a.n_ctx + (a.kv_len + t)) * a.HD;
    const uint c_base = h * a.HD;
    for (uint d = lid.x; d < a.HD; d += nt.x) {
        const uint c = c_base + d;
        q_f32[src_base + d] += qb_f32[c];
        const float kb = a.has_kb ? kb_f32[c] : 0.0f;
        k_cache[dst_base + d] = half(clamp(k_f32[src_base + d] + kb, -65504.0f, 65504.0f));
        v_cache[dst_base + d] = half(clamp(v_f32[src_base + d] + vb_f32[c], -65504.0f, 65504.0f));
    }
}

kernel void wh_bidir_attn_f32_to_f16(
    device const float* q_f32   [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device half*        out_f16 [[buffer(3)]],
    constant WhAttnArgs& a      [[buffer(4)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]]) {
    const uint t = gid.x;
    const uint h = gid.y;
    if (t >= a.T || h >= a.H) return;

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_base = (ulong)t * a.D + (ulong)h * a.HD;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32u;
        if (d < a.HD) qr[i] = q_f32[q_base + d] * a.scale;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    const ulong kv_head_base = (ulong)h * a.n_ctx * a.HD;
    for (uint k = 0; k < a.total_len; ++k) {
        const device half* kp = k_cache + kv_head_base + (ulong)k * a.HD;
        float dot_part = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint d = lane + i * 32u;
            if (d < a.HD) dot_part += qr[i] * float(kp[d]);
        }
        const float s = simd_sum(dot_part);
        const float m_new = (k == 0) ? s : max(m_val, s);
        const float alpha = (k == 0) ? 0.0f : metal::precise::exp(m_val - m_new);
        const float p = metal::precise::exp(s - m_new);
        l_val = l_val * alpha + p;
        const device half* vp = v_cache + kv_head_base + (ulong)k * a.HD;
        for (uint i = 0; i < 4; ++i) {
            const uint d = lane + i * 32u;
            if (d < a.HD) acc[i] = acc[i] * alpha + p * float(vp[d]);
        }
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32u;
        if (d < a.HD) {
            out_f16[q_base + d] = half(clamp(acc[i] * inv_l, -65504.0f, 65504.0f));
        }
    }
}

kernel void wh_add_res_bias_f32(
    device float*       x_f32  [[buffer(0)]],
    device const float* y_f32  [[buffer(1)]],
    device const float* b_f32  [[buffer(2)]],
    constant WhBiasArgs& a     [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]) {
    const ulong total = (ulong)a.T * a.D;
    if ((ulong)gid >= total) return;
    const uint c = gid % a.D;
    x_f32[gid] += y_f32[gid] + b_f32[c];
}

kernel void wh_bias_gelu_erf_f32_to_f16(
    device const float* in_f32  [[buffer(0)]],
    device const float* b_f32   [[buffer(1)]],
    device half*        out_f16 [[buffer(2)]],
    constant WhBiasArgs& a      [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]) {
    const ulong total = (ulong)a.T * a.D;
    if ((ulong)gid >= total) return;
    const uint c = gid % a.D;
    const float v = in_f32[gid] + b_f32[c];
    const float g = 0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f));
    out_f16[gid] = half(clamp(g, -65504.0f, 65504.0f));
}

kernel void wh_bias_relu_f32_to_f16(
    device const float* in_f32  [[buffer(0)]],
    device const float* b_f32   [[buffer(1)]],
    device half*        out_f16 [[buffer(2)]],
    constant WhBiasArgs& a      [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]) {
    const ulong total = (ulong)a.T * a.D;
    if ((ulong)gid >= total) return;
    const uint c = gid % a.D;
    const float v = in_f32[gid] + b_f32[c];
    out_f16[gid] = half(clamp(max(v, 0.0f), -65504.0f, 65504.0f));
}

kernel void wh_bias_avgpool_f32(
    device const float* in_f32  [[buffer(0)]],
    device const float* b_f32   [[buffer(1)]],
    device float*       out_f32 [[buffer(2)]],
    constant WhPoolArgs& a      [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint o = gid.y;
    if (c >= a.out_dim || o >= a.out_toks) return;
    float sum = 0.0f;
    const uint t0 = o * a.pool_step;
    const float bv = b_f32[c];
    for (uint j = 0; j < a.pool_step; ++j) {
        sum += in_f32[(ulong)(t0 + j) * a.out_dim + c] + bv;
    }
    out_f32[(ulong)o * a.out_dim + c] = sum / float(a.pool_step);
}
)WHMSL";

struct WhPosArgs  { uint32_t T; uint32_t D; uint32_t kv_len; };
struct WhLnArgs   { uint32_t T; uint32_t D; float eps; };
struct WhQkvArgs  { uint32_t T; uint32_t D; uint32_t H; uint32_t HD; uint32_t kv_len; uint32_t n_ctx; uint32_t has_kb; };
struct WhAttnArgs { uint32_t T; uint32_t D; uint32_t H; uint32_t HD; uint32_t total_len; uint32_t n_ctx; float scale; };
struct WhBiasArgs { uint32_t T; uint32_t D; };
struct WhPoolArgs { uint32_t out_toks; uint32_t out_dim; uint32_t pool_step; };

struct MetalWeightMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
    MPSMatrix* mps = nil;
};

struct MetalBlock {
    size_t attn_ln_w = 0, attn_ln_b = 0;
    size_t q_b = 0, k_b = 0, v_b = 0, out_b = 0;
    bool has_k_bias = false;
    size_t mlp_ln_w = 0, mlp_ln_b = 0;
    size_t mlp0_b = 0, mlp2_b = 0;
    MetalWeightMat q_w, k_w, v_w, out_w, mlp0_w, mlp2_w;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
};
#endif  // __APPLE__ && __OBJC__

struct CpuBlock {
    std::vector<float> attn_ln_w, attn_ln_b;
    std::vector<float> q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    bool has_k_bias = false;
    std::vector<float> mlp_ln_w, mlp_ln_b;
    std::vector<float> mlp0_w, mlp0_b, mlp2_w, mlp2_b;
    // [n_heads, n_audio_ctx, head_dim]
    std::vector<float> k_cache, v_cache;
};

enum class AudioBackend { Cpu, Metal, Cuda };

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
struct PackedMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct PackedBlock {
    size_t attn_ln_w = 0, attn_ln_b = 0;
    size_t q_b = 0, k_b = 0, v_b = 0, out_b = 0;
    bool has_k_bias = false;
    size_t mlp_ln_w = 0, mlp_ln_b = 0;
    size_t mlp0_b = 0, mlp2_b = 0;
    PackedMat q_w, k_w, v_w, out_w, mlp0_w, mlp2_w;
};

struct PackedLayout {
    PackedMat conv1_w, conv2_w;
    size_t conv1_b = 0, conv2_b = 0;
    size_t pos_embd = 0;
    size_t ln_post_w = 0, ln_post_b = 0;
    PackedMat proj1_w, proj2_w;
    size_t proj1_b = 0, proj2_b = 0;
    std::vector<PackedBlock> blocks;
};

void push_arena_f16_from_f32(std::vector<uint8_t>& f16_arena,
                             const std::vector<float>& src,
                             int rows,
                             int cols,
                             PackedMat& dst) {
    const size_t off = align256(f16_arena.size());
    const size_t bytes = src.size() * sizeof(uint16_t);
    f16_arena.resize(off + bytes, 0);
    uint16_t* dstp = reinterpret_cast<uint16_t*>(f16_arena.data() + off);
    for (size_t i = 0; i < src.size(); ++i) dstp[i] = f32_to_f16_ieee(src[i]);
    dst.offset = off;
    dst.rows = rows;
    dst.cols = cols;
}

void push_arena_f32_vec(std::vector<uint8_t>& f32_arena,
                        const std::vector<float>& src,
                        size_t& off_out) {
    const size_t off = align256(f32_arena.size());
    const size_t bytes = src.size() * sizeof(float);
    f32_arena.resize(off + bytes, 0);
    if (bytes > 0) std::memcpy(f32_arena.data() + off, src.data(), bytes);
    off_out = off;
}

bool pack_whisper_gguf_arenas(const strata_vit::Gguf& gg,
                              const AudioWhisperConfig& cfg,
                              const strata_vit::GgufTensorInfo* t_pos,
                              const strata_vit::GgufTensorInfo* t_lnp_w,
                              const strata_vit::GgufTensorInfo* t_lnp_b,
                              const strata_vit::GgufTensorInfo* t_p1_w,
                              const strata_vit::GgufTensorInfo* t_p1_b,
                              const strata_vit::GgufTensorInfo* t_p2_w,
                              const strata_vit::GgufTensorInfo* t_p2_b,
                              std::vector<uint8_t>& f16_arena,
                              std::vector<uint8_t>& f32_arena,
                              PackedLayout& layout,
                              std::string& err) {
    auto push_f16 = [&](const strata_vit::GgufTensorInfo* t, int in_d, int out_d,
                        const std::string& label, PackedMat& dst) -> bool {
        std::vector<uint16_t> raw;
        if (!read_matrix_f16_raw(gg, t, in_d, out_d, label, raw, err)) return false;
        const size_t off = align256(f16_arena.size());
        const size_t bytes = raw.size() * sizeof(uint16_t);
        f16_arena.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(f16_arena.data() + off, raw.data(), bytes);
        dst.offset = off;
        dst.rows = out_d;
        dst.cols = in_d;
        return true;
    };
    auto push_f32 = [&](const strata_vit::GgufTensorInfo* t, int64_t expected_n,
                        const std::string& label, size_t& off_out) -> bool {
        std::vector<float> v;
        if (!read_tensor_f32_checked(gg, t, expected_n, label, v, err)) return false;
        push_arena_f32_vec(f32_arena, v, off_out);
        return true;
    };

    if (!push_f32(t_pos, static_cast<int64_t>(cfg.n_audio_ctx) * cfg.d_model,
                  "encoder.positional_embedding", layout.pos_embd)) return false;

    layout.blocks.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        PackedBlock& b = layout.blocks[static_cast<size_t>(l)];
        const std::string lp = "encoder.blocks." + std::to_string(l) + ".";
        if (!push_f32(find_block_tensor(gg, l, {"attn_ln.weight", "self_attn_layer_norm.weight"}),
                      cfg.d_model, lp + "attn_ln.weight", b.attn_ln_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"attn_ln.bias", "self_attn_layer_norm.bias"}),
                      cfg.d_model, lp + "attn_ln.bias", b.attn_ln_b)) return false;
        if (!push_f16(find_block_tensor(gg, l, {"attn.query.weight", "attn.q_proj.weight", "self_attn.q_proj.weight", "self_attn.query.weight"}),
                      cfg.d_model, cfg.d_model, lp + "attn.query.weight", b.q_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"attn.query.bias", "attn.q_proj.bias", "self_attn.q_proj.bias", "self_attn.query.bias"}),
                      cfg.d_model, lp + "attn.query.bias", b.q_b)) return false;
        if (!push_f16(find_block_tensor(gg, l, {"attn.key.weight", "attn.k_proj.weight", "self_attn.k_proj.weight", "self_attn.key.weight"}),
                      cfg.d_model, cfg.d_model, lp + "attn.key.weight", b.k_w)) return false;
        if (const auto* tkb = find_block_tensor(gg, l, {"attn.key.bias", "attn.k_proj.bias", "self_attn.k_proj.bias", "self_attn.key.bias"})) {
            b.has_k_bias = true;
            if (!push_f32(tkb, cfg.d_model, lp + "attn.key.bias", b.k_b)) return false;
        }
        if (!push_f16(find_block_tensor(gg, l, {"attn.value.weight", "attn.v_proj.weight", "self_attn.v_proj.weight", "self_attn.value.weight"}),
                      cfg.d_model, cfg.d_model, lp + "attn.value.weight", b.v_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"attn.value.bias", "attn.v_proj.bias", "self_attn.v_proj.bias", "self_attn.value.bias"}),
                      cfg.d_model, lp + "attn.value.bias", b.v_b)) return false;
        if (!push_f16(find_block_tensor(gg, l, {"attn.out.weight", "attn.out_proj.weight", "self_attn.out_proj.weight", "self_attn.out.weight"}),
                      cfg.d_model, cfg.d_model, lp + "attn.out.weight", b.out_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"attn.out.bias", "attn.out_proj.bias", "self_attn.out_proj.bias", "self_attn.out.bias"}),
                      cfg.d_model, lp + "attn.out.bias", b.out_b)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"mlp_ln.weight", "final_layer_norm.weight"}),
                      cfg.d_model, lp + "mlp_ln.weight", b.mlp_ln_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"mlp_ln.bias", "final_layer_norm.bias"}),
                      cfg.d_model, lp + "mlp_ln.bias", b.mlp_ln_b)) return false;
        if (!push_f16(find_block_tensor(gg, l, {"mlp.0.weight", "fc1.weight"}),
                      cfg.d_model, cfg.ffn_dim, lp + "mlp.0.weight", b.mlp0_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"mlp.0.bias", "fc1.bias"}),
                      cfg.ffn_dim, lp + "mlp.0.bias", b.mlp0_b)) return false;
        if (!push_f16(find_block_tensor(gg, l, {"mlp.2.weight", "fc2.weight"}),
                      cfg.ffn_dim, cfg.d_model, lp + "mlp.2.weight", b.mlp2_w)) return false;
        if (!push_f32(find_block_tensor(gg, l, {"mlp.2.bias", "fc2.bias"}),
                      cfg.d_model, lp + "mlp.2.bias", b.mlp2_b)) return false;
    }
    if (!push_f32(t_lnp_w, cfg.d_model, "encoder.ln_post.weight", layout.ln_post_w)) return false;
    if (!push_f32(t_lnp_b, cfg.d_model, "encoder.ln_post.bias", layout.ln_post_b)) return false;
    if (!push_f16(t_p1_w, cfg.d_model, cfg.proj_hidden, "audio_projector.linear1.weight", layout.proj1_w)) return false;
    if (!push_f32(t_p1_b, cfg.proj_hidden, "audio_projector.linear1.bias", layout.proj1_b)) return false;
    if (!push_f16(t_p2_w, cfg.proj_hidden, cfg.out_dim, "audio_projector.linear2.weight", layout.proj2_w)) return false;
    if (!push_f32(t_p2_b, cfg.out_dim, "audio_projector.linear2.bias", layout.proj2_b)) return false;
    return true;
}

void pack_whisper_synthetic_arenas(const AudioWhisperConfig& cfg,
                                   const std::vector<float>& pos,
                                   const std::vector<CpuBlock>& blocks,
                                   const std::vector<float>& lnp_w,
                                   const std::vector<float>& lnp_b,
                                   const std::vector<float>& p1_w,
                                   const std::vector<float>& p1_b,
                                   const std::vector<float>& p2_w,
                                   const std::vector<float>& p2_b,
                                   std::vector<uint8_t>& f16_arena,
                                   std::vector<uint8_t>& f32_arena,
                                   PackedLayout& layout) {
    push_arena_f32_vec(f32_arena, pos, layout.pos_embd);
    layout.blocks.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        const CpuBlock& sb = blocks[static_cast<size_t>(l)];
        PackedBlock& mb = layout.blocks[static_cast<size_t>(l)];
        push_arena_f32_vec(f32_arena, sb.attn_ln_w, mb.attn_ln_w);
        push_arena_f32_vec(f32_arena, sb.attn_ln_b, mb.attn_ln_b);
        push_arena_f16_from_f32(f16_arena, sb.q_w, cfg.d_model, cfg.d_model, mb.q_w);
        push_arena_f32_vec(f32_arena, sb.q_b, mb.q_b);
        push_arena_f16_from_f32(f16_arena, sb.k_w, cfg.d_model, cfg.d_model, mb.k_w);
        mb.has_k_bias = false;
        push_arena_f16_from_f32(f16_arena, sb.v_w, cfg.d_model, cfg.d_model, mb.v_w);
        push_arena_f32_vec(f32_arena, sb.v_b, mb.v_b);
        push_arena_f16_from_f32(f16_arena, sb.out_w, cfg.d_model, cfg.d_model, mb.out_w);
        push_arena_f32_vec(f32_arena, sb.out_b, mb.out_b);
        push_arena_f32_vec(f32_arena, sb.mlp_ln_w, mb.mlp_ln_w);
        push_arena_f32_vec(f32_arena, sb.mlp_ln_b, mb.mlp_ln_b);
        push_arena_f16_from_f32(f16_arena, sb.mlp0_w, cfg.ffn_dim, cfg.d_model, mb.mlp0_w);
        push_arena_f32_vec(f32_arena, sb.mlp0_b, mb.mlp0_b);
        push_arena_f16_from_f32(f16_arena, sb.mlp2_w, cfg.d_model, cfg.ffn_dim, mb.mlp2_w);
        push_arena_f32_vec(f32_arena, sb.mlp2_b, mb.mlp2_b);
    }
    push_arena_f32_vec(f32_arena, lnp_w, layout.ln_post_w);
    push_arena_f32_vec(f32_arena, lnp_b, layout.ln_post_b);
    push_arena_f16_from_f32(f16_arena, p1_w, cfg.proj_hidden, cfg.d_model, layout.proj1_w);
    push_arena_f32_vec(f32_arena, p1_b, layout.proj1_b);
    push_arena_f16_from_f32(f16_arena, p2_w, cfg.out_dim, cfg.proj_hidden, layout.proj2_w);
    push_arena_f32_vec(f32_arena, p2_b, layout.proj2_b);
}
#endif

#if defined(STRATA_OMNI_CUDA)
AudioWhisperCudaLayout to_cuda_layout(const PackedLayout& src) {
    auto cvt_mat = [](const PackedMat& m) { return AudioWhisperCudaMat{m.offset, m.rows, m.cols}; };
    AudioWhisperCudaLayout dst;
    dst.conv1_w = cvt_mat(src.conv1_w);
    dst.conv2_w = cvt_mat(src.conv2_w);
    dst.conv1_b = src.conv1_b;
    dst.conv2_b = src.conv2_b;
    dst.pos_embd = src.pos_embd;
    dst.ln_post_w = src.ln_post_w;
    dst.ln_post_b = src.ln_post_b;
    dst.proj1_w = cvt_mat(src.proj1_w);
    dst.proj1_b = src.proj1_b;
    dst.proj2_w = cvt_mat(src.proj2_w);
    dst.proj2_b = src.proj2_b;
    dst.blocks.resize(src.blocks.size());
    for (size_t i = 0; i < src.blocks.size(); ++i) {
        const auto& s = src.blocks[i];
        auto& d = dst.blocks[i];
        d.attn_ln_w = s.attn_ln_w;
        d.attn_ln_b = s.attn_ln_b;
        d.q_b = s.q_b;
        d.k_b = s.k_b;
        d.v_b = s.v_b;
        d.out_b = s.out_b;
        d.has_k_bias = s.has_k_bias;
        d.mlp_ln_w = s.mlp_ln_w;
        d.mlp_ln_b = s.mlp_ln_b;
        d.mlp0_b = s.mlp0_b;
        d.mlp2_b = s.mlp2_b;
        d.q_w = cvt_mat(s.q_w);
        d.k_w = cvt_mat(s.k_w);
        d.v_w = cvt_mat(s.v_w);
        d.out_w = cvt_mat(s.out_w);
        d.mlp0_w = cvt_mat(s.mlp0_w);
        d.mlp2_w = cvt_mat(s.mlp2_w);
    }
    return dst;
}
#endif

}  // namespace

bool compute_log_mel_spectrogram(const float* samples,
                                 int n_samples,
                                 const float* filters,
                                 int n_mel,
                                 int n_fft,
                                 const MelOptions& opts,
                                 std::vector<float>& mel_out,
                                 int& n_frames_out,
                                 std::string& err) {
    mel_out.clear();
    n_frames_out = 0;
    if (!samples || !filters) {
        err = "log-mel: null samples or filters pointer";
        return false;
    }
    if (n_mel <= 0 || n_fft != kWhisperFreqBins) {
        err = "log-mel: unsupported mel shape (expected n_fft=201, got " + std::to_string(n_fft) + ")";
        return false;
    }
    if (n_samples < 1600) {
        err = "log-mel: audio too short (need >= 1600 samples at 16 kHz, got " + std::to_string(n_samples) + ")";
        return false;
    }

    const int n_len = n_samples / kWhisperHop;
    if (n_len <= 0) {
        err = "log-mel: computed 0 mel frames";
        return false;
    }

    // Left reflect pad of 200 samples (samples[200..1]), right zero pad.
    std::vector<float> padded(static_cast<size_t>(kWhisperHalf) + n_samples + kWhisperNfft, 0.0f);
    for (int i = 0; i < kWhisperHalf; ++i) {
        const int src_idx = std::min(kWhisperHalf - i, n_samples - 1);
        padded[static_cast<size_t>(i)] = samples[src_idx];
    }
    std::memcpy(padded.data() + kWhisperHalf, samples, static_cast<size_t>(n_samples) * sizeof(float));

    const DftTables& tab = dft_tables();
    std::vector<float> frames(static_cast<size_t>(n_len) * kWhisperNfft);
    for (int t = 0; t < n_len; ++t) {
        const float* src = padded.data() + static_cast<size_t>(t) * kWhisperHop;
        float* dst = frames.data() + static_cast<size_t>(t) * kWhisperNfft;
        for (int j = 0; j < kWhisperNfft; ++j) {
            dst[j] = src[j] * tab.hann[j];
        }
    }

    std::vector<float> re(static_cast<size_t>(n_len) * kWhisperFreqBins);
    std::vector<float> im(static_cast<size_t>(n_len) * kWhisperFreqBins);
    cpu_gemm_nt(n_len, kWhisperFreqBins, kWhisperNfft, frames.data(), tab.cos_mat.data(), re.data());
    cpu_gemm_nt(n_len, kWhisperFreqBins, kWhisperNfft, frames.data(), tab.sin_mat.data(), im.data());

    std::vector<float> power(static_cast<size_t>(n_len) * kWhisperFreqBins);
    for (size_t i = 0; i < power.size(); ++i) {
        power[i] = re[i] * re[i] + im[i] * im[i];
    }

    mel_out.resize(static_cast<size_t>(n_len) * n_mel);
    cpu_gemm_nt(n_len, n_mel, kWhisperFreqBins, power.data(), filters, mel_out.data());

    float vmax = -std::numeric_limits<float>::infinity();
    for (float& v : mel_out) {
        v = std::log10(std::max(v, 1e-10f));
        if (v > vmax) vmax = v;
    }
    const float floor_v = opts.fixed_floor ? opts.floor_val : (vmax - 8.0f);
    for (float& v : mel_out) {
        v = (std::max(v, floor_v) + 4.0f) * 0.25f;
    }
    n_frames_out = n_len;
    return true;
}

bool write_sve1_file(const std::string& path,
                     int n_tokens,
                     int grid_w,
                     int grid_h,
                     int n_embd,
                     const float* data,
                     std::string& err) {
    if (n_tokens < 1 || grid_w < 1 || grid_h < 1 || n_embd < 1 ||
        static_cast<int64_t>(grid_w) * grid_h != n_tokens || !data) {
        err = "invalid SVE1 record dimensions";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot open output SVE1 file: " + path;
        return false;
    }
    const int32_t hdr[5] = {0x31455653, n_tokens, grid_w, grid_h, n_embd};
    const size_t n_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd);
    const bool ok = (std::fwrite(hdr, sizeof(hdr), 1, f) == 1) &&
                    (std::fwrite(data, sizeof(float), n_floats, f) == n_floats);
    const int rc = std::fclose(f);
    if (!ok || rc != 0) {
        err = "short write to SVE1 file: " + path;
        return false;
    }
    return true;
}

bool read_wav_16k_mono(const std::string& path, std::vector<float>& pcm_out, std::string& err) {
    pcm_out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open WAV file: " + path;
        return false;
    }
    auto close_f = [&]() {
        if (f) {
            std::fclose(f);
            f = nullptr;
        }
    };
    unsigned char riff[12];
    if (std::fread(riff, 1, 12, f) != 12 ||
        std::memcmp(riff, "RIFF", 4) != 0 ||
        std::memcmp(riff + 8, "WAVE", 4) != 0) {
        close_f();
        err = "not a RIFF/WAVE file: " + path;
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t audio_fmt = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<unsigned char> data_bytes;

    while (true) {
        unsigned char chdr[8];
        if (std::fread(chdr, 1, 8, f) != 8) break;
        uint32_t csize = 0;
        std::memcpy(&csize, chdr + 4, 4);
        if (csize > (1u << 30)) {
            close_f();
            err = "WAV chunk size too large: " + path;
            return false;
        }
        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (csize < 16) {
                close_f();
                err = "WAV fmt chunk too small: " + path;
                return false;
            }
            std::vector<unsigned char> buf(csize);
            if (std::fread(buf.data(), 1, csize, f) != csize) {
                close_f();
                err = "truncated WAV fmt chunk: " + path;
                return false;
            }
            std::memcpy(&audio_fmt, buf.data() + 0, 2);
            std::memcpy(&num_channels, buf.data() + 2, 2);
            std::memcpy(&sample_rate, buf.data() + 4, 4);
            std::memcpy(&bits_per_sample, buf.data() + 14, 2);
            have_fmt = true;
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            data_bytes.resize(csize);
            if (csize > 0 && std::fread(data_bytes.data(), 1, csize, f) != csize) {
                close_f();
                err = "truncated WAV data chunk: " + path;
                return false;
            }
            have_data = true;
        } else {
            if (std::fseek(f, static_cast<long>(csize), SEEK_CUR) != 0) break;
        }
        if (csize & 1u) {
            if (std::fseek(f, 1, SEEK_CUR) != 0) break;
        }
        if (have_fmt && have_data) break;
    }
    close_f();

    if (!have_fmt || !have_data) {
        err = "WAV missing fmt or data chunk: " + path;
        return false;
    }
    if (num_channels != 1) {
        err = "WAV must be mono (got " + std::to_string(num_channels) + " channels): " + path;
        return false;
    }
    if (sample_rate != 16000) {
        err = "WAV must be 16000 Hz (got " + std::to_string(sample_rate) + " Hz): " + path;
        return false;
    }
    if (audio_fmt == 1 && bits_per_sample == 16) {
        const size_t n = data_bytes.size() / 2;
        pcm_out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            int16_t s = 0;
            std::memcpy(&s, data_bytes.data() + i * 2, 2);
            pcm_out[i] = static_cast<float>(s) / 32768.0f;
        }
        return true;
    }
    if (audio_fmt == 3 && bits_per_sample == 32) {
        const size_t n = data_bytes.size() / 4;
        pcm_out.resize(n);
        if (n > 0) std::memcpy(pcm_out.data(), data_bytes.data(), n * sizeof(float));
        return true;
    }
    err = "WAV must be 16-bit PCM or 32-bit IEEE float (got format=" + std::to_string(audio_fmt) +
          ", bits=" + std::to_string(bits_per_sample) + ")";
    return false;
}

struct AudioWhisper::Impl {
    AudioWhisperConfig cfg;
    bool loaded = false;
    bool use_metal = false;
    bool use_cuda = false;
    int kv_len = 0;

    // Shared front-end (mel filterbank + conv1 + conv2 run fast in FP32 via cblas_sgemm on Apple/CPU)
    std::vector<float> filters;     // [n_mel, n_fft]
    std::vector<float> conv1_w;     // [d_model, 3, n_mel]
    std::vector<float> conv1_b;     // [d_model]
    std::vector<float> conv2_w;     // [d_model, 3, d_model]
    std::vector<float> conv2_b;     // [d_model]

    // CPU backend weights & KV cache (allocated only when !use_metal && !use_cuda)
    std::vector<float> pos_embd;    // [n_audio_ctx, d_model]
    std::vector<CpuBlock> cpu_blocks;
    std::vector<float> ln_post_w, ln_post_b;
    std::vector<float> proj1_w, proj1_b;
    std::vector<float> proj2_w, proj2_b;

#if defined(STRATA_OMNI_CUDA)
    AudioWhisperCuda* cuda = nullptr;
#endif

    ~Impl() {
#if defined(STRATA_OMNI_CUDA)
        if (cuda) {
            audio_whisper_cuda_destroy(cuda);
            cuda = nullptr;
        }
#endif
    }

#if defined(__APPLE__) && defined(__OBJC__)
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_add_pos = nil;
    id<MTLComputePipelineState> pso_ln = nil;
    id<MTLComputePipelineState> pso_qkv_kv = nil;
    id<MTLComputePipelineState> pso_attn = nil;
    id<MTLComputePipelineState> pso_add_res_b = nil;
    id<MTLComputePipelineState> pso_gelu = nil;
    id<MTLComputePipelineState> pso_relu = nil;
    id<MTLComputePipelineState> pso_pool = nil;

    id<MTLBuffer> w_f16_buf = nil;
    id<MTLBuffer> w_f32_buf = nil;
    size_t pos_off = 0;
    size_t ln_post_w_off = 0, ln_post_b_off = 0;
    size_t proj1_b_off = 0, proj2_b_off = 0;
    MetalWeightMat proj1_w_m, proj2_w_m;
    std::vector<MetalBlock> m_blocks;

    // Reusable scratch buffers grown on demand up to n_audio_ctx (MPS GEMM outputs stay FP32!)
    int scratch_cap = 0;
    id<MTLBuffer> s_x_f32 = nil;       // [cap, d_model] F32
    id<MTLBuffer> s_ln_f16 = nil;      // [cap, d_model] F16
    id<MTLBuffer> s_q_f32 = nil;       // [cap, d_model] F32
    id<MTLBuffer> s_k_f32 = nil;       // [cap, d_model] F32
    id<MTLBuffer> s_v_f32 = nil;       // [cap, d_model] F32
    id<MTLBuffer> s_attn_f16 = nil;    // [cap, d_model] F16
    id<MTLBuffer> s_o_f32 = nil;       // [cap, d_model] F32
    id<MTLBuffer> s_ff1_f32 = nil;     // [cap, ffn_dim] F32
    id<MTLBuffer> s_ff1_act_f16 = nil; // [cap, ffn_dim] F16
    id<MTLBuffer> s_p1_f32 = nil;      // [cap, proj_hidden] F32
    id<MTLBuffer> s_p1_act_f16 = nil;  // [cap, proj_hidden] F16
    id<MTLBuffer> s_p2_f32 = nil;      // [cap, out_dim] F32
    id<MTLBuffer> s_out_f32 = nil;     // [cap / pool_step + 1, out_dim] F32

    std::map<std::tuple<int, int, int>, MPSMatrixMultiplication*> mps_cache;

    bool init_metal_pipelines(std::string& err) {
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                err = "AudioWhisper: no Metal device available";
                return false;
            }
            queue = [dev newCommandQueue];
            if (!queue) {
                err = "AudioWhisper: failed to create Metal command queue";
                return false;
            }
            NSString* src = [NSString stringWithUTF8String:kWhisperMslSource];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            NSError* ns_err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
            if (!lib) {
                err = std::string("AudioWhisper: Metal shader compile failed: ") +
                      (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            auto make_pso = [&](const char* name, __strong id<MTLComputePipelineState>& out_pso) -> bool {
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                if (!fn) {
                    err = std::string("AudioWhisper: missing Metal function ") + name;
                    return false;
                }
                NSError* pe = nil;
                out_pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
                if (!out_pso) {
                    err = std::string("AudioWhisper: pipeline failed for ") + name + ": " +
                          (pe ? [[pe localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                return true;
            };
            return make_pso("wh_add_pos_f32", pso_add_pos) &&
                   make_pso("wh_layernorm_f32_to_f16", pso_ln) &&
                   make_pso("wh_qkv_to_kvcache", pso_qkv_kv) &&
                   make_pso("wh_bidir_attn_f32_to_f16", pso_attn) &&
                   make_pso("wh_add_res_bias_f32", pso_add_res_b) &&
                   make_pso("wh_bias_gelu_erf_f32_to_f16", pso_gelu) &&
                   make_pso("wh_bias_relu_f32_to_f16", pso_relu) &&
                   make_pso("wh_bias_avgpool_f32", pso_pool);
        }
    }

    MPSMatrixMultiplication* get_mps_mm(int M, int N, int K) {
        const auto key = std::make_tuple(M, N, K);
        auto it = mps_cache.find(key);
        if (it != mps_cache.end()) return it->second;
        if (mps_cache.size() >= 64) mps_cache.clear();
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:dev
             transposeLeft:NO
            transposeRight:YES
                resultRows:static_cast<NSUInteger>(M)
             resultColumns:static_cast<NSUInteger>(N)
           interiorColumns:static_cast<NSUInteger>(K)
                     alpha:1.0
                      beta:0.0];
        mps_cache[key] = mm;
        return mm;
    }

    bool ensure_metal_scratch(int rows, std::string& err) {
        if (rows <= scratch_cap) return true;
        const int cap = std::min(cfg.n_audio_ctx, std::max(rows, 128));
        auto alloc = [&](size_t nbytes, __strong id<MTLBuffer>& buf) -> bool {
            buf = [dev newBufferWithLength:std::max<size_t>(nbytes, 256)
                                   options:MTLResourceStorageModeShared];
            if (!buf) {
                err = "AudioWhisper: Metal scratch buffer allocation failed";
                return false;
            }
            return true;
        };
        const size_t c = static_cast<size_t>(cap);
        const size_t out_rows = c / static_cast<size_t>(cfg.pool_step) + 1;
        if (!alloc(c * cfg.d_model * sizeof(float), s_x_f32) ||
            !alloc(c * cfg.d_model * sizeof(uint16_t), s_ln_f16) ||
            !alloc(c * cfg.d_model * sizeof(float), s_q_f32) ||
            !alloc(c * cfg.d_model * sizeof(float), s_k_f32) ||
            !alloc(c * cfg.d_model * sizeof(float), s_v_f32) ||
            !alloc(c * cfg.d_model * sizeof(uint16_t), s_attn_f16) ||
            !alloc(c * cfg.d_model * sizeof(float), s_o_f32) ||
            !alloc(c * cfg.ffn_dim * sizeof(float), s_ff1_f32) ||
            !alloc(c * cfg.ffn_dim * sizeof(uint16_t), s_ff1_act_f16) ||
            !alloc(c * cfg.proj_hidden * sizeof(float), s_p1_f32) ||
            !alloc(c * cfg.proj_hidden * sizeof(uint16_t), s_p1_act_f16) ||
            !alloc(c * cfg.out_dim * sizeof(float), s_p2_f32) ||
            !alloc(out_rows * cfg.out_dim * sizeof(float), s_out_f32)) {
            return false;
        }
        scratch_cap = cap;
        return true;
    }

    size_t metal_alloc_bytes() const {
        auto blen = [](id<MTLBuffer> b) -> size_t { return b ? static_cast<size_t>([b length]) : 0u; };
        size_t tot = blen(w_f16_buf) + blen(w_f32_buf) +
                     blen(s_x_f32) + blen(s_ln_f16) + blen(s_q_f32) + blen(s_k_f32) + blen(s_v_f32) +
                     blen(s_attn_f16) + blen(s_o_f32) + blen(s_ff1_f32) + blen(s_ff1_act_f16) +
                     blen(s_p1_f32) + blen(s_p1_act_f16) + blen(s_p2_f32) + blen(s_out_f32);
        for (const auto& blk : m_blocks) {
            tot += blen(blk.k_cache) + blen(blk.v_cache);
        }
        return tot;
    }

    bool bind_metal_weights(const std::vector<uint8_t>& f16_arena,
                            const std::vector<uint8_t>& f32_arena,
                            std::string& err) {
        @autoreleasepool {
            const size_t f16_len = std::max<size_t>(align256(f16_arena.size()), 256);
            const size_t f32_len = std::max<size_t>(align256(f32_arena.size()), 256);
            w_f16_buf = [dev newBufferWithLength:f16_len options:MTLResourceStorageModeShared];
            w_f32_buf = [dev newBufferWithLength:f32_len options:MTLResourceStorageModeShared];
            if (!w_f16_buf || !w_f32_buf) {
                err = "AudioWhisper: Metal weight buffer allocation failed";
                return false;
            }
            if (!f16_arena.empty()) {
                std::memcpy([w_f16_buf contents], f16_arena.data(), f16_arena.size());
            }
            if (!f32_arena.empty()) {
                std::memcpy([w_f32_buf contents], f32_arena.data(), f32_arena.size());
            }
            auto bind_mat = [&](MetalWeightMat& m) {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(m.rows)
                                     columns:static_cast<NSUInteger>(m.cols)
                                    rowBytes:static_cast<NSUInteger>(m.cols) * sizeof(uint16_t)
                                    dataType:MPSDataTypeFloat16];
                m.mps = [[MPSMatrix alloc] initWithBuffer:w_f16_buf offset:m.offset descriptor:d];
            };
            const size_t kv_bytes = static_cast<size_t>(cfg.n_heads) * cfg.n_audio_ctx * cfg.head_dim * sizeof(uint16_t);
            for (auto& blk : m_blocks) {
                bind_mat(blk.q_w);
                bind_mat(blk.k_w);
                bind_mat(blk.v_w);
                bind_mat(blk.out_w);
                bind_mat(blk.mlp0_w);
                bind_mat(blk.mlp2_w);
                blk.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                blk.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                if (!blk.k_cache || !blk.v_cache) {
                    err = "AudioWhisper: Metal KV cache allocation failed";
                    return false;
                }
            }
            bind_mat(proj1_w_m);
            bind_mat(proj2_w_m);
            return ensure_metal_scratch(128, err);
        }
    }

    bool encode_metal_transformer(const std::vector<float>& conv_out,
                                  int T_tok,
                                  std::vector<float>& out_embd,
                                  int out_toks,
                                  std::string& err) {
        @autoreleasepool {
            if (!ensure_metal_scratch(T_tok, err)) return false;

            const int D = cfg.d_model;
            const int H = cfg.n_heads;
            const int HD = cfg.head_dim;
            const int FF = cfg.ffn_dim;
            const int PH = cfg.proj_hidden;
            const int OD = cfg.out_dim;
            const int total_len = kv_len + T_tok;

            std::memcpy([s_x_f32 contents], conv_out.data(),
                        static_cast<size_t>(T_tok) * D * sizeof(float));

            auto make_mat_f16 = [&](id<MTLBuffer> buf, int rows, int cols) -> MPSMatrix* {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                     columns:static_cast<NSUInteger>(cols)
                                    rowBytes:static_cast<NSUInteger>(cols) * sizeof(uint16_t)
                                    dataType:MPSDataTypeFloat16];
                return [[MPSMatrix alloc] initWithBuffer:buf offset:0 descriptor:d];
            };
            auto make_mat_f32 = [&](id<MTLBuffer> buf, int rows, int cols) -> MPSMatrix* {
                MPSMatrixDescriptor* d = [MPSMatrixDescriptor
                    matrixDescriptorWithRows:static_cast<NSUInteger>(rows)
                                     columns:static_cast<NSUInteger>(cols)
                                    rowBytes:static_cast<NSUInteger>(cols) * sizeof(float)
                                    dataType:MPSDataTypeFloat32];
                return [[MPSMatrix alloc] initWithBuffer:buf offset:0 descriptor:d];
            };

            MPSMatrix* m_ln   = make_mat_f16(s_ln_f16, T_tok, D);
            MPSMatrix* m_q    = make_mat_f32(s_q_f32, T_tok, D);
            MPSMatrix* m_k    = make_mat_f32(s_k_f32, T_tok, D);
            MPSMatrix* m_v    = make_mat_f32(s_v_f32, T_tok, D);
            MPSMatrix* m_attn = make_mat_f16(s_attn_f16, T_tok, D);
            MPSMatrix* m_o    = make_mat_f32(s_o_f32, T_tok, D);
            MPSMatrix* m_ff1  = make_mat_f32(s_ff1_f32, T_tok, FF);
            MPSMatrix* m_ff1a = make_mat_f16(s_ff1_act_f16, T_tok, FF);
            MPSMatrix* m_p1   = make_mat_f32(s_p1_f32, T_tok, PH);
            MPSMatrix* m_p1a  = make_mat_f16(s_p1_act_f16, T_tok, PH);
            MPSMatrix* m_p2   = make_mat_f32(s_p2_f32, T_tok, OD);

            MPSMatrixMultiplication* mm_dd = get_mps_mm(T_tok, D, D);
            MPSMatrixMultiplication* mm_df = get_mps_mm(T_tok, FF, D);
            MPSMatrixMultiplication* mm_fd = get_mps_mm(T_tok, D, FF);
            MPSMatrixMultiplication* mm_p1 = get_mps_mm(T_tok, PH, D);
            MPSMatrixMultiplication* mm_p2 = get_mps_mm(T_tok, OD, PH);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                err = "AudioWhisper: failed to allocate Metal command buffer";
                return false;
            }

            // 1. Add positional embeddings
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                WhPosArgs pa{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D),
                             static_cast<uint32_t>(kv_len)};
                [enc setComputePipelineState:pso_add_pos];
                [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:pos_off atIndex:1];
                [enc setBytes:&pa length:sizeof(pa) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            const NSUInteger total_td = static_cast<NSUInteger>(T_tok) * static_cast<NSUInteger>(D);
            const NSUInteger tg_td = (total_td + 255u) / 256u;
            const NSUInteger total_tf = static_cast<NSUInteger>(T_tok) * static_cast<NSUInteger>(FF);
            const NSUInteger tg_tf = (total_tf + 255u) / 256u;

            // 2. 24 Transformer layers
            for (int l = 0; l < cfg.n_layers; ++l) {
                const MetalBlock& blk = m_blocks[static_cast<size_t>(l)];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    WhLnArgs la{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D), cfg.ln_eps};
                    [enc setComputePipelineState:pso_ln];
                    [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                    [enc setBuffer:w_f32_buf offset:blk.attn_ln_w atIndex:1];
                    [enc setBuffer:w_f32_buf offset:blk.attn_ln_b atIndex:2];
                    [enc setBuffer:s_ln_f16 offset:0 atIndex:3];
                    [enc setBytes:&la length:sizeof(la) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }

                [mm_dd encodeToCommandBuffer:cb leftMatrix:m_ln rightMatrix:blk.q_w.mps resultMatrix:m_q];
                [mm_dd encodeToCommandBuffer:cb leftMatrix:m_ln rightMatrix:blk.k_w.mps resultMatrix:m_k];
                [mm_dd encodeToCommandBuffer:cb leftMatrix:m_ln rightMatrix:blk.v_w.mps resultMatrix:m_v];

                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    WhQkvArgs qa{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D),
                                 static_cast<uint32_t>(H), static_cast<uint32_t>(HD),
                                 static_cast<uint32_t>(kv_len), static_cast<uint32_t>(cfg.n_audio_ctx),
                                 blk.has_k_bias ? 1u : 0u};
                    [enc setComputePipelineState:pso_qkv_kv];
                    [enc setBuffer:s_q_f32 offset:0 atIndex:0];
                    [enc setBuffer:s_k_f32 offset:0 atIndex:1];
                    [enc setBuffer:s_v_f32 offset:0 atIndex:2];
                    [enc setBuffer:w_f32_buf offset:blk.q_b atIndex:3];
                    [enc setBuffer:w_f32_buf offset:(blk.has_k_bias ? blk.k_b : blk.q_b) atIndex:4];
                    [enc setBuffer:w_f32_buf offset:blk.v_b atIndex:5];
                    [enc setBuffer:blk.k_cache offset:0 atIndex:6];
                    [enc setBuffer:blk.v_cache offset:0 atIndex:7];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok),
                                                          static_cast<NSUInteger>(H), 1)
                        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(std::min(HD, 256)), 1, 1)];

                    WhAttnArgs aa{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D),
                                  static_cast<uint32_t>(H), static_cast<uint32_t>(HD),
                                  static_cast<uint32_t>(total_len), static_cast<uint32_t>(cfg.n_audio_ctx),
                                  1.0f / std::sqrt(static_cast<float>(HD))};
                    [enc setComputePipelineState:pso_attn];
                    [enc setBuffer:s_q_f32 offset:0 atIndex:0];
                    [enc setBuffer:blk.k_cache offset:0 atIndex:1];
                    [enc setBuffer:blk.v_cache offset:0 atIndex:2];
                    [enc setBuffer:s_attn_f16 offset:0 atIndex:3];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok),
                                                          static_cast<NSUInteger>(H), 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                }

                [mm_dd encodeToCommandBuffer:cb leftMatrix:m_attn rightMatrix:blk.out_w.mps resultMatrix:m_o];

                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    WhBiasArgs ba{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D)};
                    [enc setComputePipelineState:pso_add_res_b];
                    [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                    [enc setBuffer:s_o_f32 offset:0 atIndex:1];
                    [enc setBuffer:w_f32_buf offset:blk.out_b atIndex:2];
                    [enc setBytes:&ba length:sizeof(ba) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_td, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    WhLnArgs la{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D), cfg.ln_eps};
                    [enc setComputePipelineState:pso_ln];
                    [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                    [enc setBuffer:w_f32_buf offset:blk.mlp_ln_w atIndex:1];
                    [enc setBuffer:w_f32_buf offset:blk.mlp_ln_b atIndex:2];
                    [enc setBuffer:s_ln_f16 offset:0 atIndex:3];
                    [enc setBytes:&la length:sizeof(la) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }

                [mm_df encodeToCommandBuffer:cb leftMatrix:m_ln rightMatrix:blk.mlp0_w.mps resultMatrix:m_ff1];

                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    WhBiasArgs ba{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(FF)};
                    [enc setComputePipelineState:pso_gelu];
                    [enc setBuffer:s_ff1_f32 offset:0 atIndex:0];
                    [enc setBuffer:w_f32_buf offset:blk.mlp0_b atIndex:1];
                    [enc setBuffer:s_ff1_act_f16 offset:0 atIndex:2];
                    [enc setBytes:&ba length:sizeof(ba) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_tf, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }

                [mm_fd encodeToCommandBuffer:cb leftMatrix:m_ff1a rightMatrix:blk.mlp2_w.mps resultMatrix:m_o];

                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    WhBiasArgs ba{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D)};
                    [enc setComputePipelineState:pso_add_res_b];
                    [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                    [enc setBuffer:s_o_f32 offset:0 atIndex:1];
                    [enc setBuffer:w_f32_buf offset:blk.mlp2_b atIndex:2];
                    [enc setBytes:&ba length:sizeof(ba) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tg_td, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
            }

            // 3. ln_post -> projector linear1 + ReLU -> projector linear2 -> avg_pool_1d
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                WhLnArgs la{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(D), cfg.ln_eps};
                [enc setComputePipelineState:pso_ln];
                [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:ln_post_w_off atIndex:1];
                [enc setBuffer:w_f32_buf offset:ln_post_b_off atIndex:2];
                [enc setBuffer:s_ln_f16 offset:0 atIndex:3];
                [enc setBytes:&la length:sizeof(la) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T_tok), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            [mm_p1 encodeToCommandBuffer:cb leftMatrix:m_ln rightMatrix:proj1_w_m.mps resultMatrix:m_p1];

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                const NSUInteger total_tp = static_cast<NSUInteger>(T_tok) * static_cast<NSUInteger>(PH);
                const NSUInteger tg_tp = (total_tp + 255u) / 256u;
                WhBiasArgs ba{static_cast<uint32_t>(T_tok), static_cast<uint32_t>(PH)};
                [enc setComputePipelineState:pso_relu];
                [enc setBuffer:s_p1_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:proj1_b_off atIndex:1];
                [enc setBuffer:s_p1_act_f16 offset:0 atIndex:2];
                [enc setBytes:&ba length:sizeof(ba) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(tg_tp, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            [mm_p2 encodeToCommandBuffer:cb leftMatrix:m_p1a rightMatrix:proj2_w_m.mps resultMatrix:m_p2];

            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                WhPoolArgs pa{static_cast<uint32_t>(out_toks), static_cast<uint32_t>(OD),
                              static_cast<uint32_t>(cfg.pool_step)};
                [enc setComputePipelineState:pso_pool];
                [enc setBuffer:s_p2_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:proj2_b_off atIndex:1];
                [enc setBuffer:s_out_f32 offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                const NSUInteger gx = (static_cast<NSUInteger>(OD) + 255u) / 256u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(out_toks), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("AudioWhisper: Metal command buffer error: ") +
                      (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return false;
            }

            out_embd.resize(static_cast<size_t>(out_toks) * OD);
            std::memcpy(out_embd.data(), [s_out_f32 contents], out_embd.size() * sizeof(float));
            return true;
        }
    }
#endif  // __APPLE__ && __OBJC__

    void encode_cpu_transformer(std::vector<float>& x,
                                int T_tok,
                                std::vector<float>& out_embd,
                                int out_toks) {
        const int D = cfg.d_model;
        const int H = cfg.n_heads;
        const int HD = cfg.head_dim;
        const int FF = cfg.ffn_dim;
        const int total_len = kv_len + T_tok;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        // 1. Add positional embeddings [kv_len .. kv_len + T_tok)
        for (int t = 0; t < T_tok; ++t) {
            float* xr = x.data() + static_cast<size_t>(t) * D;
            const float* pr = pos_embd.data() + static_cast<size_t>(kv_len + t) * D;
            for (int d = 0; d < D; ++d) xr[d] += pr[d];
        }

        std::vector<float> ln(static_cast<size_t>(T_tok) * D);
        std::vector<float> q(static_cast<size_t>(T_tok) * D);
        std::vector<float> k(static_cast<size_t>(T_tok) * D);
        std::vector<float> v(static_cast<size_t>(T_tok) * D);
        std::vector<float> attn_out(static_cast<size_t>(T_tok) * D);
        std::vector<float> proj_out(static_cast<size_t>(T_tok) * D);
        std::vector<float> ff1(static_cast<size_t>(T_tok) * FF);
        std::vector<float> scores(static_cast<size_t>(total_len));

        for (int l = 0; l < cfg.n_layers; ++l) {
            CpuBlock& blk = cpu_blocks[static_cast<size_t>(l)];

            layernorm_cpu(x.data(), ln.data(), T_tok, D, blk.attn_ln_w.data(), blk.attn_ln_b.data(), cfg.ln_eps);
            cpu_gemm_nt(T_tok, D, D, ln.data(), blk.q_w.data(), q.data());
            cpu_gemm_nt(T_tok, D, D, ln.data(), blk.k_w.data(), k.data());
            cpu_gemm_nt(T_tok, D, D, ln.data(), blk.v_w.data(), v.data());

            // Add Q/K/V bias and append K, V to [H, n_audio_ctx, HD] cache
            for (int t = 0; t < T_tok; ++t) {
                for (int h = 0; h < H; ++h) {
                    const size_t src_off = static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    const size_t dst_off = (static_cast<size_t>(h) * cfg.n_audio_ctx + (kv_len + t)) * HD;
                    const int c0 = h * HD;
                    for (int d = 0; d < HD; ++d) {
                        q[src_off + d] += blk.q_b[static_cast<size_t>(c0 + d)];
                        const float kb = blk.has_k_bias ? blk.k_b[static_cast<size_t>(c0 + d)] : 0.0f;
                        blk.k_cache[dst_off + d] = k[src_off + d] + kb;
                        blk.v_cache[dst_off + d] = v[src_off + d] + blk.v_b[static_cast<size_t>(c0 + d)];
                    }
                }
            }

            // Bidirectional multi-head attention over [0 .. total_len)
            for (int h = 0; h < H; ++h) {
                const float* kc_h = blk.k_cache.data() + static_cast<size_t>(h) * cfg.n_audio_ctx * HD;
                const float* vc_h = blk.v_cache.data() + static_cast<size_t>(h) * cfg.n_audio_ctx * HD;
                for (int t = 0; t < T_tok; ++t) {
                    const float* qh = q.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    float smax = -std::numeric_limits<float>::infinity();
                    for (int kk = 0; kk < total_len; ++kk) {
                        const float* kh = kc_h + static_cast<size_t>(kk) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
                        const float s = dot * scale;
                        scores[static_cast<size_t>(kk)] = s;
                        if (s > smax) smax = s;
                    }
                    float ssum = 0.0f;
                    for (int kk = 0; kk < total_len; ++kk) {
                        const float p = std::exp(scores[static_cast<size_t>(kk)] - smax);
                        scores[static_cast<size_t>(kk)] = p;
                        ssum += p;
                    }
                    const float inv_s = 1.0f / ssum;
                    float* oh = attn_out.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int kk = 0; kk < total_len; ++kk) {
                        const float w = scores[static_cast<size_t>(kk)] * inv_s;
                        const float* vh = vc_h + static_cast<size_t>(kk) * HD;
                        for (int d = 0; d < HD; ++d) oh[d] += w * vh[d];
                    }
                }
            }

            cpu_gemm_nt(T_tok, D, D, attn_out.data(), blk.out_w.data(), proj_out.data());
            for (int t = 0; t < T_tok; ++t) {
                float* xr = x.data() + static_cast<size_t>(t) * D;
                const float* pr = proj_out.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) xr[d] += pr[d] + blk.out_b[static_cast<size_t>(d)];
            }

            // MLP: mlp_ln -> mlp.0 + GELU -> mlp.2 + residual
            layernorm_cpu(x.data(), ln.data(), T_tok, D, blk.mlp_ln_w.data(), blk.mlp_ln_b.data(), cfg.ln_eps);
            cpu_gemm_nt(T_tok, FF, D, ln.data(), blk.mlp0_w.data(), ff1.data());
            for (int t = 0; t < T_tok; ++t) {
                float* fr = ff1.data() + static_cast<size_t>(t) * FF;
                for (int j = 0; j < FF; ++j) fr[j] = gelu_erf(fr[j] + blk.mlp0_b[static_cast<size_t>(j)]);
            }
            cpu_gemm_nt(T_tok, D, FF, ff1.data(), blk.mlp2_w.data(), proj_out.data());
            for (int t = 0; t < T_tok; ++t) {
                float* xr = x.data() + static_cast<size_t>(t) * D;
                const float* pr = proj_out.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) xr[d] += pr[d] + blk.mlp2_b[static_cast<size_t>(d)];
            }
        }

        // ln_post -> audio_projector.linear1 + ReLU -> audio_projector.linear2 -> avg_pool_1d
        layernorm_cpu(x.data(), ln.data(), T_tok, D, ln_post_w.data(), ln_post_b.data(), cfg.ln_eps);

        std::vector<float> p1(static_cast<size_t>(T_tok) * cfg.proj_hidden);
        cpu_gemm_nt(T_tok, cfg.proj_hidden, D, ln.data(), proj1_w.data(), p1.data());
        for (int t = 0; t < T_tok; ++t) {
            float* r = p1.data() + static_cast<size_t>(t) * cfg.proj_hidden;
            for (int c = 0; c < cfg.proj_hidden; ++c) {
                r[c] = std::max(0.0f, r[c] + proj1_b[static_cast<size_t>(c)]);
            }
        }

        std::vector<float> p2(static_cast<size_t>(T_tok) * cfg.out_dim);
        cpu_gemm_nt(T_tok, cfg.out_dim, cfg.proj_hidden, p1.data(), proj2_w.data(), p2.data());
        for (int t = 0; t < T_tok; ++t) {
            float* r = p2.data() + static_cast<size_t>(t) * cfg.out_dim;
            for (int c = 0; c < cfg.out_dim; ++c) r[c] += proj2_b[static_cast<size_t>(c)];
        }

        out_embd.assign(static_cast<size_t>(out_toks) * cfg.out_dim, 0.0f);
        const float inv_pool = 1.0f / static_cast<float>(cfg.pool_step);
        for (int o = 0; o < out_toks; ++o) {
            float* dst = out_embd.data() + static_cast<size_t>(o) * cfg.out_dim;
            for (int j = 0; j < cfg.pool_step; ++j) {
                const float* src = p2.data() + static_cast<size_t>(o * cfg.pool_step + j) * cfg.out_dim;
                for (int c = 0; c < cfg.out_dim; ++c) dst[c] += src[c];
            }
            for (int c = 0; c < cfg.out_dim; ++c) dst[c] *= inv_pool;
        }
    }
    bool load_from_gguf(const std::string& gguf_path, AudioBackend backend, std::string& err);
    bool load_from_synthetic(const AudioWhisperConfig& cfg_in, AudioBackend backend, uint64_t seed, std::string& err);

#if defined(__APPLE__) && defined(__OBJC__)
    void apply_packed_layout_metal(const PackedLayout& layout) {
        auto cvt = [](const PackedMat& m) {
            MetalWeightMat d;
            d.offset = m.offset;
            d.rows = m.rows;
            d.cols = m.cols;
            return d;
        };
        pos_off = layout.pos_embd;
        ln_post_w_off = layout.ln_post_w;
        ln_post_b_off = layout.ln_post_b;
        proj1_w_m = cvt(layout.proj1_w);
        proj1_b_off = layout.proj1_b;
        proj2_w_m = cvt(layout.proj2_w);
        proj2_b_off = layout.proj2_b;
        m_blocks.resize(layout.blocks.size());
        for (size_t i = 0; i < layout.blocks.size(); ++i) {
            const PackedBlock& s = layout.blocks[i];
            MetalBlock& d = m_blocks[i];
            d.attn_ln_w = s.attn_ln_w;
            d.attn_ln_b = s.attn_ln_b;
            d.q_b = s.q_b;
            d.k_b = s.k_b;
            d.v_b = s.v_b;
            d.out_b = s.out_b;
            d.has_k_bias = s.has_k_bias;
            d.mlp_ln_w = s.mlp_ln_w;
            d.mlp_ln_b = s.mlp_ln_b;
            d.mlp0_b = s.mlp0_b;
            d.mlp2_b = s.mlp2_b;
            d.q_w = cvt(s.q_w);
            d.k_w = cvt(s.k_w);
            d.v_w = cvt(s.v_w);
            d.out_w = cvt(s.out_w);
            d.mlp0_w = cvt(s.mlp0_w);
            d.mlp2_w = cvt(s.mlp2_w);
        }
    }
#endif
};

bool omni_cuda_mem_info(size_t& free_b, size_t& total_b) {
#if defined(STRATA_OMNI_CUDA)
    return audio_whisper_cuda_mem_info(free_b, total_b);
#else
    free_b = 0;
    total_b = 0;
    return false;
#endif
}

AudioWhisper::AudioWhisper() : impl_(new Impl()) {}
AudioWhisper::~AudioWhisper() = default;

bool AudioWhisper::metal_available() {
#if defined(__APPLE__) && defined(__OBJC__)
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil;
    }
#else
    return false;
#endif
}

bool AudioWhisper::cuda_available() {
#if defined(STRATA_OMNI_CUDA)
    return audio_whisper_cuda_is_available();
#else
    return false;
#endif
}

bool AudioWhisper::is_loaded() const { return impl_->loaded; }
bool AudioWhisper::using_metal() const { return impl_->use_metal; }
bool AudioWhisper::using_cuda() const { return impl_->use_cuda; }
size_t AudioWhisper::gpu_alloc_bytes() const {
#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) return impl_->metal_alloc_bytes();
#endif
#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda && impl_->cuda) return audio_whisper_cuda_alloc_bytes(impl_->cuda);
#endif
    return 0u;
}
const AudioWhisperConfig& AudioWhisper::config() const { return impl_->cfg; }
int AudioWhisper::kv_len() const { return impl_->kv_len; }
void AudioWhisper::reset() { impl_->kv_len = 0; }

bool AudioWhisper::load(const std::string& gguf_path, bool use_metal, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_gguf(gguf_path, use_metal ? AudioBackend::Metal : AudioBackend::Cpu, err);
}

bool AudioWhisper::load_cuda(const std::string& gguf_path, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_gguf(gguf_path, AudioBackend::Cuda, err);
}

bool AudioWhisper::Impl::load_from_gguf(const std::string& gguf_path, AudioBackend backend, std::string& err) {
#if !defined(__APPLE__) || !defined(__OBJC__)
    if (backend == AudioBackend::Metal) {
        err = "AudioWhisper: Metal backend is only available on Apple platforms";
        return false;
    }
#endif
#if !defined(STRATA_OMNI_CUDA)
    if (backend == AudioBackend::Cuda) {
        err = "AudioWhisper: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
        return false;
    }
#endif

    strata_vit::Gguf gg;
    if (!gg.open(gguf_path, err)) return false;

    AudioWhisperConfig cfg_local;
    if (!read_u32_bounded(gg, {"d_model", "audio.d_model", "whisper.d_model"}, 1u, 16384u, "d_model", cfg_local.d_model, err)) return false;
    uint32_t u_layers = 0;
    if (get_u32_any(gg, {"encoder_layers", "audio.encoder_layers", "whisper.encoder_layers"}, u_layers)) {
        if (u_layers < 1u || u_layers > 128u) {
            err = "audio gguf invalid encoder_layers=" + std::to_string(u_layers) + " (expected [1, 128])";
            return false;
        }
        cfg_local.n_layers = static_cast<int>(u_layers);
    } else {
        int counted = 0;
        while (counted < 129 && find_block_tensor(gg, counted, {"attn_ln.weight", "self_attn_layer_norm.weight"}) != nullptr) {
            ++counted;
        }
        if (counted > 0) cfg_local.n_layers = counted;
    }
    if (cfg_local.n_layers < 1 || cfg_local.n_layers > 128) {
        err = "audio gguf invalid encoder_layers=" + std::to_string(cfg_local.n_layers) + " (expected [1, 128])";
        return false;
    }
    if (!read_u32_bounded(gg, {"encoder_attention_heads", "audio.encoder_attention_heads", "whisper.encoder_attention_heads"},
                          1u, 256u, "encoder_attention_heads", cfg_local.n_heads, err)) return false;
    if (!read_u32_bounded(gg, {"encoder_ffn_dim", "audio.encoder_ffn_dim", "whisper.encoder_ffn_dim"},
                          1u, 65536u, "encoder_ffn_dim", cfg_local.ffn_dim, err)) return false;
    if (!read_u32_bounded(gg, {"n_mel", "audio.n_mel", "whisper.n_mel"}, 1u, 1024u, "n_mel", cfg_local.n_mel, err)) return false;
    if (!read_u32_bounded(gg, {"n_fft", "audio.n_fft", "whisper.n_fft"}, 1u, 4096u, "n_fft", cfg_local.n_fft, err)) return false;
    if (!read_u32_bounded(gg, {"audio_pool_step", "audio.pool_step", "pool_step"}, 1u, 64u, "audio_pool_step", cfg_local.pool_step, err)) return false;

    if (!get_f32_array_any(gg, {"filters", "audio.filters", "whisper.filters"}, filters)) {
        err = "audio gguf missing metadata key 'filters'";
        return false;
    }

    const auto* t_conv1_w = find_tensor_any(gg, {"encoder.conv1.weight"});
    const auto* t_conv1_b = find_tensor_any(gg, {"encoder.conv1.bias"});
    const auto* t_conv2_w = find_tensor_any(gg, {"encoder.conv2.weight"});
    const auto* t_conv2_b = find_tensor_any(gg, {"encoder.conv2.bias"});
    const auto* t_pos     = find_tensor_any(gg, {"encoder.positional_embedding", "encoder.embed_positions.weight"});
    const auto* t_lnp_w   = find_tensor_any(gg, {"encoder.ln_post.weight", "encoder.layer_norm.weight"});
    const auto* t_lnp_b   = find_tensor_any(gg, {"encoder.ln_post.bias", "encoder.layer_norm.bias"});
    const auto* t_p1_w    = find_tensor_any(gg, {"audio_projector.linear1.weight", "audio_projection.linear1.weight", "audio_projector.0.weight"});
    const auto* t_p1_b    = find_tensor_any(gg, {"audio_projector.linear1.bias", "audio_projection.linear1.bias", "audio_projector.0.bias"});
    const auto* t_p2_w    = find_tensor_any(gg, {"audio_projector.linear2.weight", "audio_projection.linear2.weight", "audio_projector.2.weight"});
    const auto* t_p2_b    = find_tensor_any(gg, {"audio_projector.linear2.bias", "audio_projection.linear2.bias", "audio_projector.2.bias"});

    if (!t_conv1_w || t_conv1_w->ne.size() != 3 || t_conv1_w->ne[0] != 3 ||
        t_conv1_w->ne[1] < 1 || t_conv1_w->ne[1] > 1024 ||
        t_conv1_w->ne[2] < 1 || t_conv1_w->ne[2] > 16384) {
        err = "audio gguf missing or invalid encoder.conv1.weight";
        return false;
    }
    cfg_local.n_mel = static_cast<int>(t_conv1_w->ne[1]);
    cfg_local.d_model = static_cast<int>(t_conv1_w->ne[2]);

    // Validate filters size AFTER cfg.n_mel is finalized from encoder.conv1.weight
    if (filters.size() != static_cast<size_t>(cfg_local.n_mel) * static_cast<size_t>(cfg_local.n_fft)) {
        err = "audio gguf 'filters' size mismatch (got " + std::to_string(filters.size()) +
              ", expected " + std::to_string(static_cast<size_t>(cfg_local.n_mel) * static_cast<size_t>(cfg_local.n_fft)) + ")";
        return false;
    }
    if (cfg_local.d_model < 1 || cfg_local.d_model > 16384 || cfg_local.n_heads < 1 || cfg_local.n_heads > 256 ||
        (cfg_local.d_model % cfg_local.n_heads) != 0) {
        err = "audio gguf invalid d_model / encoder_attention_heads (" +
              std::to_string(cfg_local.d_model) + " / " + std::to_string(cfg_local.n_heads) + ")";
        return false;
    }
    cfg_local.head_dim = cfg_local.d_model / cfg_local.n_heads;
    if (cfg_local.head_dim < 1 || cfg_local.head_dim > 128) {
        err = "audio gguf head_dim out of supported range [1, 128]: " + std::to_string(cfg_local.head_dim);
        return false;
    }
    if (!t_pos || t_pos->ne.size() != 2 || t_pos->ne[0] != cfg_local.d_model ||
        t_pos->ne[1] < 1 || t_pos->ne[1] > 65536) {
        err = "audio gguf missing or invalid encoder.positional_embedding";
        return false;
    }
    cfg_local.n_audio_ctx = static_cast<int>(t_pos->ne[1]);
    if (!t_p1_w || t_p1_w->ne.size() != 2 || !t_p2_w || t_p2_w->ne.size() != 2 ||
        t_p1_w->ne[0] != cfg_local.d_model || t_p1_w->ne[1] < 1 || t_p1_w->ne[1] > 65536 ||
        t_p2_w->ne[0] != t_p1_w->ne[1] || t_p2_w->ne[1] < 1 || t_p2_w->ne[1] > 65536) {
        err = "audio gguf missing or invalid audio_projector.linear{1,2}.weight";
        return false;
    }
    cfg_local.proj_hidden = static_cast<int>(t_p1_w->ne[1]);
    cfg_local.out_dim = static_cast<int>(t_p2_w->ne[1]);
    cfg = cfg_local;

    // Load and permute conv1 [out_c, in_c, 3] -> [out_c, 3, in_c]
    {
        std::vector<float> raw(static_cast<size_t>(t_conv1_w->nelem()));
        if (!gg.read_f32(*t_conv1_w, raw.data(), err)) return false;
        conv1_w.resize(raw.size());
        for (int oc = 0; oc < cfg.d_model; ++oc) {
            for (int ic = 0; ic < cfg.n_mel; ++ic) {
                for (int kk = 0; kk < 3; ++kk) {
                    conv1_w[(static_cast<size_t>(oc) * 3 + kk) * cfg.n_mel + ic] =
                        raw[(static_cast<size_t>(oc) * cfg.n_mel + ic) * 3 + kk];
                }
            }
        }
        if (!read_tensor_f32_checked(gg, t_conv1_b, cfg.d_model, "encoder.conv1.bias", conv1_b, err)) return false;
    }

    // Load and permute conv2 [out_c, in_c, 3] -> [out_c, 3, in_c]
    {
        if (!t_conv2_w || t_conv2_w->ne.size() != 3 ||
            t_conv2_w->ne[0] != 3 || t_conv2_w->ne[1] != cfg.d_model || t_conv2_w->ne[2] != cfg.d_model) {
            err = "audio gguf missing or invalid encoder.conv2.weight";
            return false;
        }
        std::vector<float> raw(static_cast<size_t>(t_conv2_w->nelem()));
        if (!gg.read_f32(*t_conv2_w, raw.data(), err)) return false;
        conv2_w.resize(raw.size());
        for (int oc = 0; oc < cfg.d_model; ++oc) {
            for (int ic = 0; ic < cfg.d_model; ++ic) {
                for (int kk = 0; kk < 3; ++kk) {
                    conv2_w[(static_cast<size_t>(oc) * 3 + kk) * cfg.d_model + ic] =
                        raw[(static_cast<size_t>(oc) * cfg.d_model + ic) * 3 + kk];
                }
            }
        }
        if (!read_tensor_f32_checked(gg, t_conv2_b, cfg.d_model, "encoder.conv2.bias", conv2_b, err)) return false;
    }

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
    if (backend == AudioBackend::Metal || backend == AudioBackend::Cuda) {
        std::vector<uint8_t> f16_arena;
        std::vector<uint8_t> f32_arena;
        PackedLayout layout;
        if (backend == AudioBackend::Cuda) {
            push_arena_f16_from_f32(f16_arena, conv1_w, cfg.d_model, 3 * cfg.n_mel, layout.conv1_w);
            push_arena_f32_vec(f32_arena, conv1_b, layout.conv1_b);
            push_arena_f16_from_f32(f16_arena, conv2_w, cfg.d_model, 3 * cfg.d_model, layout.conv2_w);
            push_arena_f32_vec(f32_arena, conv2_b, layout.conv2_b);
        }
        if (!pack_whisper_gguf_arenas(gg, cfg, t_pos, t_lnp_w, t_lnp_b, t_p1_w, t_p1_b, t_p2_w, t_p2_b,
                                      f16_arena, f32_arena, layout, err)) {
            return false;
        }
#if defined(__APPLE__) && defined(__OBJC__)
        if (backend == AudioBackend::Metal) {
            if (!init_metal_pipelines(err)) return false;
            apply_packed_layout_metal(layout);
            if (!bind_metal_weights(f16_arena, f32_arena, err)) return false;
            use_metal = true;
            loaded = true;
            return true;
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (backend == AudioBackend::Cuda) {
            cuda = audio_whisper_cuda_create(cfg, f16_arena, f32_arena, to_cuda_layout(layout), err);
            if (!cuda) return false;
            std::vector<float>().swap(conv1_w);
            std::vector<float>().swap(conv1_b);
            std::vector<float>().swap(conv2_w);
            std::vector<float>().swap(conv2_b);
            use_cuda = true;
            loaded = true;
            return true;
        }
#endif
    }
#endif

    // CPU backend
    if (!read_tensor_f32_checked(gg, t_pos, static_cast<int64_t>(cfg.n_audio_ctx) * cfg.d_model,
                                 "encoder.positional_embedding", pos_embd, err)) return false;
    cpu_blocks.resize(static_cast<size_t>(cfg.n_layers));
    const size_t kv_nelem = static_cast<size_t>(cfg.n_heads) * cfg.n_audio_ctx * cfg.head_dim;
    for (int l = 0; l < cfg.n_layers; ++l) {
        CpuBlock& b = cpu_blocks[static_cast<size_t>(l)];
        const std::string lp = "encoder.blocks." + std::to_string(l) + ".";
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"attn_ln.weight", "self_attn_layer_norm.weight"}),
                                     cfg.d_model, lp + "attn_ln.weight", b.attn_ln_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"attn_ln.bias", "self_attn_layer_norm.bias"}),
                                     cfg.d_model, lp + "attn_ln.bias", b.attn_ln_b, err)) return false;
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"attn.query.weight", "attn.q_proj.weight", "self_attn.q_proj.weight", "self_attn.query.weight"}),
                             cfg.d_model, cfg.d_model, lp + "attn.query.weight", b.q_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"attn.query.bias", "attn.q_proj.bias", "self_attn.q_proj.bias", "self_attn.query.bias"}),
                                     cfg.d_model, lp + "attn.query.bias", b.q_b, err)) return false;
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"attn.key.weight", "attn.k_proj.weight", "self_attn.k_proj.weight", "self_attn.key.weight"}),
                             cfg.d_model, cfg.d_model, lp + "attn.key.weight", b.k_w, err)) return false;
        if (const auto* tkb = find_block_tensor(gg, l, {"attn.key.bias", "attn.k_proj.bias", "self_attn.k_proj.bias", "self_attn.key.bias"})) {
            b.has_k_bias = true;
            if (!read_tensor_f32_checked(gg, tkb, cfg.d_model, lp + "attn.key.bias", b.k_b, err)) return false;
        }
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"attn.value.weight", "attn.v_proj.weight", "self_attn.v_proj.weight", "self_attn.value.weight"}),
                             cfg.d_model, cfg.d_model, lp + "attn.value.weight", b.v_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"attn.value.bias", "attn.v_proj.bias", "self_attn.v_proj.bias", "self_attn.value.bias"}),
                                     cfg.d_model, lp + "attn.value.bias", b.v_b, err)) return false;
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"attn.out.weight", "attn.out_proj.weight", "self_attn.out_proj.weight", "self_attn.out.weight"}),
                             cfg.d_model, cfg.d_model, lp + "attn.out.weight", b.out_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"attn.out.bias", "attn.out_proj.bias", "self_attn.out_proj.bias", "self_attn.out.bias"}),
                                     cfg.d_model, lp + "attn.out.bias", b.out_b, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"mlp_ln.weight", "final_layer_norm.weight"}),
                                     cfg.d_model, lp + "mlp_ln.weight", b.mlp_ln_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"mlp_ln.bias", "final_layer_norm.bias"}),
                                     cfg.d_model, lp + "mlp_ln.bias", b.mlp_ln_b, err)) return false;
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"mlp.0.weight", "fc1.weight"}),
                             cfg.d_model, cfg.ffn_dim, lp + "mlp.0.weight", b.mlp0_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"mlp.0.bias", "fc1.bias"}),
                                     cfg.ffn_dim, lp + "mlp.0.bias", b.mlp0_b, err)) return false;
        if (!read_matrix_f32(gg, find_block_tensor(gg, l, {"mlp.2.weight", "fc2.weight"}),
                             cfg.ffn_dim, cfg.d_model, lp + "mlp.2.weight", b.mlp2_w, err)) return false;
        if (!read_tensor_f32_checked(gg, find_block_tensor(gg, l, {"mlp.2.bias", "fc2.bias"}),
                                     cfg.d_model, lp + "mlp.2.bias", b.mlp2_b, err)) return false;
        b.k_cache.assign(kv_nelem, 0.0f);
        b.v_cache.assign(kv_nelem, 0.0f);
    }
    if (!read_tensor_f32_checked(gg, t_lnp_w, cfg.d_model, "encoder.ln_post.weight", ln_post_w, err)) return false;
    if (!read_tensor_f32_checked(gg, t_lnp_b, cfg.d_model, "encoder.ln_post.bias", ln_post_b, err)) return false;
    if (!read_matrix_f32(gg, t_p1_w, cfg.d_model, cfg.proj_hidden, "audio_projector.linear1.weight", proj1_w, err)) return false;
    if (!read_tensor_f32_checked(gg, t_p1_b, cfg.proj_hidden, "audio_projector.linear1.bias", proj1_b, err)) return false;
    if (!read_matrix_f32(gg, t_p2_w, cfg.proj_hidden, cfg.out_dim, "audio_projector.linear2.weight", proj2_w, err)) return false;
    if (!read_tensor_f32_checked(gg, t_p2_b, cfg.out_dim, "audio_projector.linear2.bias", proj2_b, err)) return false;

    use_metal = false;
    use_cuda = false;
    loaded = true;
    return true;
}

bool AudioWhisper::load_synthetic(const AudioWhisperConfig& cfg_in, bool use_metal, uint64_t seed, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_synthetic(cfg_in, use_metal ? AudioBackend::Metal : AudioBackend::Cpu, seed, err);
}

bool AudioWhisper::load_synthetic_cuda(const AudioWhisperConfig& cfg_in, uint64_t seed, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_synthetic(cfg_in, AudioBackend::Cuda, seed, err);
}

bool AudioWhisper::Impl::load_from_synthetic(const AudioWhisperConfig& cfg_in,
                                             AudioBackend backend,
                                             uint64_t seed,
                                             std::string& err) {
#if !defined(__APPLE__) || !defined(__OBJC__)
    if (backend == AudioBackend::Metal) {
        err = "AudioWhisper: Metal backend is only available on Apple platforms";
        return false;
    }
#endif
#if !defined(STRATA_OMNI_CUDA)
    if (backend == AudioBackend::Cuda) {
        err = "AudioWhisper: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
        return false;
    }
#endif

    AudioWhisperConfig cfg_local = cfg_in;
    if (cfg_local.d_model <= 0 || cfg_local.n_heads <= 0 || cfg_local.d_model % cfg_local.n_heads != 0) {
        err = "synthetic audio config: invalid d_model / n_heads";
        return false;
    }
    cfg_local.head_dim = cfg_local.d_model / cfg_local.n_heads;
    cfg = cfg_local;
    filters = build_synthetic_mel_filters(cfg.n_mel, cfg.n_fft);

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill_rand = [&](std::vector<float>& v, size_t n, float scale) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            // Quantize through F16 so CPU, Metal, and CUDA see identical weights in parity tests
            const uint16_t h = f32_to_f16_ieee(nd(rng) * scale);
            v[i] = strata_vit::gguf_f16_to_f32(h);
        }
    };
    auto fill_vec = [&](std::vector<float>& v, size_t n, float base, float scale) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = base + nd(rng) * scale;
    };

    const float s_c1 = 1.0f / std::sqrt(static_cast<float>(3 * cfg.n_mel));
    const float s_d  = 1.0f / std::sqrt(static_cast<float>(cfg.d_model));
    const float s_ff = 1.0f / std::sqrt(static_cast<float>(cfg.ffn_dim));
    const float s_ph = 1.0f / std::sqrt(static_cast<float>(cfg.proj_hidden));

    fill_rand(conv1_w, static_cast<size_t>(cfg.d_model) * 3 * cfg.n_mel, s_c1);
    fill_vec(conv1_b, static_cast<size_t>(cfg.d_model), 0.0f, 0.05f);
    fill_rand(conv2_w, static_cast<size_t>(cfg.d_model) * 3 * cfg.d_model, s_d * 0.5f);
    fill_vec(conv2_b, static_cast<size_t>(cfg.d_model), 0.0f, 0.05f);

    std::vector<float> pos;
    fill_vec(pos, static_cast<size_t>(cfg.n_audio_ctx) * cfg.d_model, 0.0f, 0.1f);

    std::vector<CpuBlock> blocks(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        CpuBlock& b = blocks[static_cast<size_t>(l)];
        fill_vec(b.attn_ln_w, cfg.d_model, 1.0f, 0.05f);
        fill_vec(b.attn_ln_b, cfg.d_model, 0.0f, 0.02f);
        fill_rand(b.q_w, static_cast<size_t>(cfg.d_model) * cfg.d_model, s_d);
        fill_vec(b.q_b, cfg.d_model, 0.0f, 0.02f);
        fill_rand(b.k_w, static_cast<size_t>(cfg.d_model) * cfg.d_model, s_d);
        b.has_k_bias = false;
        fill_rand(b.v_w, static_cast<size_t>(cfg.d_model) * cfg.d_model, s_d);
        fill_vec(b.v_b, cfg.d_model, 0.0f, 0.02f);
        fill_rand(b.out_w, static_cast<size_t>(cfg.d_model) * cfg.d_model, s_d);
        fill_vec(b.out_b, cfg.d_model, 0.0f, 0.02f);
        fill_vec(b.mlp_ln_w, cfg.d_model, 1.0f, 0.05f);
        fill_vec(b.mlp_ln_b, cfg.d_model, 0.0f, 0.02f);
        fill_rand(b.mlp0_w, static_cast<size_t>(cfg.ffn_dim) * cfg.d_model, s_d);
        fill_vec(b.mlp0_b, cfg.ffn_dim, 0.0f, 0.02f);
        fill_rand(b.mlp2_w, static_cast<size_t>(cfg.d_model) * cfg.ffn_dim, s_ff);
        fill_vec(b.mlp2_b, cfg.d_model, 0.0f, 0.02f);
    }

    std::vector<float> lnp_w, lnp_b, p1_w, p1_b, p2_w, p2_b;
    fill_vec(lnp_w, cfg.d_model, 1.0f, 0.05f);
    fill_vec(lnp_b, cfg.d_model, 0.0f, 0.02f);
    fill_rand(p1_w, static_cast<size_t>(cfg.proj_hidden) * cfg.d_model, s_d);
    fill_vec(p1_b, cfg.proj_hidden, 0.0f, 0.02f);
    fill_rand(p2_w, static_cast<size_t>(cfg.out_dim) * cfg.proj_hidden, s_ph);
    fill_vec(p2_b, cfg.out_dim, 0.0f, 0.02f);

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
    if (backend == AudioBackend::Metal || backend == AudioBackend::Cuda) {
        std::vector<uint8_t> f16_arena;
        std::vector<uint8_t> f32_arena;
        PackedLayout layout;
        if (backend == AudioBackend::Cuda) {
            push_arena_f16_from_f32(f16_arena, conv1_w, cfg.d_model, 3 * cfg.n_mel, layout.conv1_w);
            push_arena_f32_vec(f32_arena, conv1_b, layout.conv1_b);
            push_arena_f16_from_f32(f16_arena, conv2_w, cfg.d_model, 3 * cfg.d_model, layout.conv2_w);
            push_arena_f32_vec(f32_arena, conv2_b, layout.conv2_b);
        }
        pack_whisper_synthetic_arenas(cfg, pos, blocks, lnp_w, lnp_b, p1_w, p1_b, p2_w, p2_b,
                                      f16_arena, f32_arena, layout);
#if defined(__APPLE__) && defined(__OBJC__)
        if (backend == AudioBackend::Metal) {
            if (!init_metal_pipelines(err)) return false;
            apply_packed_layout_metal(layout);
            if (!bind_metal_weights(f16_arena, f32_arena, err)) return false;
            use_metal = true;
            loaded = true;
            return true;
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (backend == AudioBackend::Cuda) {
            cuda = audio_whisper_cuda_create(cfg, f16_arena, f32_arena, to_cuda_layout(layout), err);
            if (!cuda) return false;
            std::vector<float>().swap(conv1_w);
            std::vector<float>().swap(conv1_b);
            std::vector<float>().swap(conv2_w);
            std::vector<float>().swap(conv2_b);
            use_cuda = true;
            loaded = true;
            return true;
        }
#endif
    }
#endif

    pos_embd = std::move(pos);
    cpu_blocks = std::move(blocks);
    const size_t kv_nelem = static_cast<size_t>(cfg.n_heads) * cfg.n_audio_ctx * cfg.head_dim;
    for (auto& b : cpu_blocks) {
        b.k_cache.assign(kv_nelem, 0.0f);
        b.v_cache.assign(kv_nelem, 0.0f);
    }
    ln_post_w = std::move(lnp_w);
    ln_post_b = std::move(lnp_b);
    proj1_w = std::move(p1_w);
    proj1_b = std::move(p1_b);
    proj2_w = std::move(p2_w);
    proj2_b = std::move(p2_b);
    use_metal = false;
    use_cuda = false;
    loaded = true;
    return true;
}

bool AudioWhisper::encode(const float* pcm,
                          int n_samples,
                          std::vector<float>& out_embd,
                          int& n_tokens_out,
                          std::string& err,
                          const MelOptions& mel_opts) {
    out_embd.clear();
    n_tokens_out = 0;
    if (!impl_->loaded) {
        err = "AudioWhisper is not loaded";
        return false;
    }

    const AudioWhisperConfig& cfg = impl_->cfg;
    std::vector<float> mel;
    int n_frames = 0;
    if (!compute_log_mel_spectrogram(pcm, n_samples, impl_->filters.data(),
                                     cfg.n_mel, cfg.n_fft, mel_opts, mel, n_frames, err)) {
        return false;
    }
    if (n_frames < 1) {
        err = "audio chunk produced 0 mel frames";
        return false;
    }

#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda) {
        const int T_tok = (n_frames + 2 - 3) / 2 + 1;
        if (T_tok > cfg.n_audio_ctx) {
            err = "audio chunk exceeds encoder context (" + std::to_string(T_tok) +
                  " > " + std::to_string(cfg.n_audio_ctx) + " frames)";
            return false;
        }
        const int out_toks = T_tok / cfg.pool_step;
        if (out_toks <= 0) {
            err = "audio chunk produced 0 pooled tokens (T_tok=" + std::to_string(T_tok) +
                  ", pool_step=" + std::to_string(cfg.pool_step) + ")";
            return false;
        }
        const int use_kv_len = (impl_->kv_len + T_tok > cfg.n_audio_ctx) ? 0 : impl_->kv_len;
        if (!audio_whisper_cuda_encode(impl_->cuda, mel.data(), n_frames, use_kv_len, out_toks, out_embd, err)) {
            return false;
        }
        impl_->kv_len = use_kv_len + T_tok;
        n_tokens_out = out_toks;
        return true;
    }
#endif

    std::vector<float> c1_out, c2_out;
    int T1 = 0, T_tok = 0;
    run_conv1d_gelu(mel.data(), n_frames, cfg.n_mel,
                    impl_->conv1_w.data(), impl_->conv1_b.data(), cfg.d_model, 1, c1_out, T1);
    run_conv1d_gelu(c1_out.data(), T1, cfg.d_model,
                    impl_->conv2_w.data(), impl_->conv2_b.data(), cfg.d_model, 2, c2_out, T_tok);

    if (T_tok > cfg.n_audio_ctx) {
        err = "audio chunk exceeds encoder context (" + std::to_string(T_tok) +
              " > " + std::to_string(cfg.n_audio_ctx) + " frames)";
        return false;
    }
    const int out_toks = T_tok / cfg.pool_step;
    if (out_toks <= 0) {
        err = "audio chunk produced 0 pooled tokens (T_tok=" + std::to_string(T_tok) +
              ", pool_step=" + std::to_string(cfg.pool_step) + ")";
        return false;
    }

    // Bounded 30s streaming KV cache: automatically wrap-reset before overflow.
    if (impl_->kv_len + T_tok > cfg.n_audio_ctx) {
        impl_->kv_len = 0;
    }

#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) {
        if (!impl_->encode_metal_transformer(c2_out, T_tok, out_embd, out_toks, err)) {
            return false;
        }
        impl_->kv_len += T_tok;
        n_tokens_out = out_toks;
        return true;
    }
#endif

    impl_->encode_cpu_transformer(c2_out, T_tok, out_embd, out_toks);
    impl_->kv_len += T_tok;
    n_tokens_out = out_toks;
    return true;
}

}  // namespace strata_omni
