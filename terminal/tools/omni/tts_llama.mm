// terminal/tools/omni/tts_llama.mm - MiniCPM-o 5.5 20L Llama TTS semantic-to-S3 code generator.
//
// Compiles as Objective-C++ on Apple platforms (Metal + MPSMatrixMultiplication + Accelerate)
// and as plain C++17 on non-Apple platforms (portable CPU fallback).
#include "tts_llama.hpp"

#include "gguf_lite.h"
#include "vit_f16.h"

#if defined(STRATA_OMNI_CUDA)
#include "audio_whisper.hpp"
#include "tts_llama_cuda.hpp"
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
#include "vit_metal_compat.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata_omni {

namespace {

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

// Y[M, N] = X[M, K] @ W[N, K]^T (row-major FP32).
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

void rmsnorm_cpu(const float* x, float* y, int M, int D, const float* w, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * D;
        float* yr = y + static_cast<size_t>(m) * D;
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
        for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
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
                      bool& found,
                      std::string& err) {
    uint32_t u = 0;
    found = get_u32_any(gg, keys, u);
    if (!found) return true;
    if (u < min_v || u > max_v) {
        err = std::string("tts gguf invalid ") + label + "=" + std::to_string(u) +
              " (expected [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "])";
        return false;
    }
    out = static_cast<int>(u);
    return true;
}

bool get_f32_any(const strata_vit::Gguf& gg, const std::vector<std::string>& keys, float& out) {
    for (const auto& k : keys) {
        if (gg.get_f32(k, out)) return true;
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

bool read_vec_f32(const strata_vit::Gguf& gg,
                  const strata_vit::GgufTensorInfo* t,
                  int64_t expected_n,
                  const std::string& label,
                  std::vector<float>& dst,
                  std::string& err) {
    if (!t) {
        err = "tts gguf missing tensor: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (expected_n > 0 && t->nelem() != expected_n) {
        err = "tts gguf tensor " + t->name + " size mismatch (got " + std::to_string(t->nelem()) +
              ", expected " + std::to_string(expected_n) + ")";
        return false;
    }
    dst.resize(static_cast<size_t>(t->nelem()));
    return gg.read_f32(*t, dst.data(), err);
}

bool read_mat_f32(const strata_vit::Gguf& gg,
                  const strata_vit::GgufTensorInfo* t,
                  int expected_in,
                  int expected_out,
                  const std::string& label,
                  std::vector<float>& dst,
                  std::string& err) {
    if (!t) {
        err = "tts gguf missing matrix: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (t->ne.size() != 2 || t->ne[0] != expected_in || t->ne[1] != expected_out) {
        err = "tts gguf matrix " + t->name + " shape mismatch (expected [" +
              std::to_string(expected_in) + ", " + std::to_string(expected_out) + "])";
        return false;
    }
    dst.resize(static_cast<size_t>(t->nelem()));
    return gg.read_f32(*t, dst.data(), err);
}

bool read_mat_f16_raw(const strata_vit::Gguf& gg,
                      const strata_vit::GgufTensorInfo* t,
                      int expected_in,
                      int expected_out,
                      const std::string& label,
                      std::vector<uint16_t>& dst,
                      std::string& err) {
    if (!t) {
        err = "tts gguf missing matrix: " + label + " (sample tensors: " + sample_tensor_names(gg) + ")";
        return false;
    }
    if (t->ne.size() != 2 || t->ne[0] != expected_in || t->ne[1] != expected_out) {
        err = "tts gguf matrix " + t->name + " shape mismatch (expected [" +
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

#if defined(__APPLE__) && defined(__OBJC__)
static const char* kTtsMslSource = R"TTSMSL(
#include <metal_stdlib>
using namespace metal;

struct TtsRmsArgs    { uint M; uint D; uint row_offset; float eps; };
struct TtsMatvecArgs { uint M; uint N; uint K; uint add_res; uint has_bias; };
struct TtsRopeArgs   { uint M; uint n_head; uint n_kv_head; uint HD; uint n_past; uint n_ctx; };
struct TtsAttnArgs   { uint M; uint n_head; uint n_kv_head; uint HD; uint n_past; uint n_ctx; float scale; };
struct TtsEltArgs    { uint count; };

kernel void tts_rmsnorm_f32(
    device const float* x_f32   [[buffer(0)]],
    device const float* w_f32   [[buffer(1)]],
    device float*       out_f32 [[buffer(2)]],
    constant TtsRmsArgs& a      [[buffer(3)]],
    uint row                    [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort nt                   [[threads_per_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort nsg                  [[simdgroups_per_threadgroup]]) {
    if (row >= a.M) return;
    threadgroup float sm[32];
    threadgroup float s_scalar;
    const ulong src_base = (ulong)(a.row_offset + row) * a.D;
    const ulong dst_base = (ulong)row * a.D;

    float ss = 0.0f;
    for (uint i = tid; i < a.D; i += nt) {
        const float v = x_f32[src_base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float total = (lane < nsg) ? sm[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) s_scalar = rsqrt(total / float(a.D) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = s_scalar;

    for (uint i = tid; i < a.D; i += nt) {
        out_f32[dst_base + i] = x_f32[src_base + i] * inv * w_f32[i];
    }
}

// 4 simdgroups (128 threads) per threadgroup; handles arbitrary M >= 1 (gid.y = token, gid.x * 4 + sg = output row).
kernel void tts_matvec_f16_f32(
    device const float*  x_f32  [[buffer(0)]],
    device const half*   w_f16  [[buffer(1)]],
    device const float*  b_f32  [[buffer(2)]],
    device float*        y_f32  [[buffer(3)]],
    constant TtsMatvecArgs& a   [[buffer(4)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]],
    ushort sg                   [[simdgroup_index_in_threadgroup]]) {
    const uint row = gid.x * 4u + sg;
    const uint m = gid.y;
    if (row >= a.N || m >= a.M) return;

    const device float* xrow = x_f32 + (ulong)m * a.K;
    const device half*  wrow = w_f16 + (ulong)row * a.K;
    float sum = 0.0f;
    if ((a.K & 3u) == 0u) {
        const uint k4_end = a.K >> 2;
        const device float4* x4 = (const device float4*)xrow;
        const device half4*  w4 = (const device half4*)wrow;
        for (uint i = lane; i < k4_end; i += 32u) {
            sum += dot(x4[i], float4(w4[i]));
        }
    } else {
        for (uint k = lane; k < a.K; k += 32u) {
            sum += xrow[k] * float(wrow[k]);
        }
    }
    const float acc = simd_sum(sum);
    if (lane == 0) {
        const ulong out_idx = (ulong)m * a.N + row;
        const float bv = a.has_bias ? b_f32[row] : 0.0f;
        if (a.add_res) {
            y_f32[out_idx] += acc + bv;
        } else {
            y_f32[out_idx] = acc + bv;
        }
    }
}

// Pairwise (GGML_ROPE_TYPE_NORMAL) RoPE on adjacent pairs (2p, 2p+1) + FP16 KV cache store (FP32 inputs).
kernel void tts_rope_kv_f32(
    device float*       q_f32    [[buffer(0)]],
    device const float* k_f32    [[buffer(1)]],
    device const float* v_f32    [[buffer(2)]],
    device const float* inv_freq [[buffer(3)]],
    device half*        k_cache  [[buffer(4)]],
    device half*        v_cache  [[buffer(5)]],
    constant TtsRopeArgs& a      [[buffer(6)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    uint2 lid                    [[thread_position_in_threadgroup]],
    uint2 nt                     [[threads_per_threadgroup]]) {
    const uint t = gid.x;
    const uint h = gid.y;
    if (t >= a.M) return;
    const uint pos = a.n_past + t;
    const uint half_hd = a.HD >> 1;
    const uint q_dim = a.n_head * a.HD;
    const uint kv_dim = a.n_kv_head * a.HD;

    for (uint p = lid.x; p < half_hd; p += nt.x) {
        const float ang = float(pos) * inv_freq[p];
        const float c = cos(ang);
        const float s = sin(ang);
        if (h < a.n_head) {
            const ulong qb = (ulong)t * q_dim + (ulong)h * a.HD + (ulong)(2u * p);
            const float q0 = q_f32[qb];
            const float q1 = q_f32[qb + 1u];
            q_f32[qb]      = q0 * c - q1 * s;
            q_f32[qb + 1u] = q0 * s + q1 * c;
        }
        if (h < a.n_kv_head) {
            const ulong kb = (ulong)t * kv_dim + (ulong)h * a.HD + (ulong)(2u * p);
            const ulong dst = ((ulong)h * a.n_ctx + pos) * a.HD + (ulong)(2u * p);
            const float k0 = k_f32[kb];
            const float k1 = k_f32[kb + 1u];
            k_cache[dst]      = half(clamp(k0 * c - k1 * s, -65504.0f, 65504.0f));
            k_cache[dst + 1u] = half(clamp(k0 * s + k1 * c, -65504.0f, 65504.0f));
            v_cache[dst]      = half(clamp(v_f32[kb], -65504.0f, 65504.0f));
            v_cache[dst + 1u] = half(clamp(v_f32[kb + 1u], -65504.0f, 65504.0f));
        }
    }
}

kernel void tts_causal_attn_f32(
    device const float* q_f32   [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out_f32 [[buffer(3)]],
    constant TtsAttnArgs& a     [[buffer(4)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]]) {
    const uint t = gid.x;
    const uint h = gid.y;
    if (t >= a.M || h >= a.n_head) return;

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint q_dim = a.n_head * a.HD;
    const ulong q_base = (ulong)t * q_dim + (ulong)h * a.HD;
    for (uint i = 0; i < 4; ++i) {
        const uint d = lane + i * 32u;
        if (d < a.HD) qr[i] = q_f32[q_base + d] * a.scale;
    }

    const uint kv_h = (h * a.n_kv_head) / a.n_head;
    const ulong kv_head_base = (ulong)kv_h * a.n_ctx * a.HD;
    const uint k_end = a.n_past + t + 1u;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint k = 0; k < k_end; ++k) {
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
        if (d < a.HD) out_f32[q_base + d] = acc[i] * inv_l;
    }
}

kernel void tts_swiglu_f32(
    device float*       gate_f32 [[buffer(0)]],
    device const float* up_f32   [[buffer(1)]],
    constant TtsEltArgs& a       [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]) {
    if (gid >= a.count) return;
    const float g = gate_f32[gid];
    const float silu = g / (1.0f + metal::precise::exp(-g));
    gate_f32[gid] = silu * up_f32[gid];
}
)TTSMSL";

struct TtsRmsArgs    { uint32_t M; uint32_t D; uint32_t row_offset; float eps; };
struct TtsMatvecArgs { uint32_t M; uint32_t N; uint32_t K; uint32_t add_res; uint32_t has_bias; };
struct TtsRopeArgs   { uint32_t M; uint32_t n_head; uint32_t n_kv_head; uint32_t HD; uint32_t n_past; uint32_t n_ctx; };
struct TtsAttnArgs   { uint32_t M; uint32_t n_head; uint32_t n_kv_head; uint32_t HD; uint32_t n_past; uint32_t n_ctx; float scale; };
struct TtsEltArgs    { uint32_t count; };

struct TtsMetalMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct TtsMetalLayer {
    size_t attn_norm_off = 0;
    size_t ffn_norm_off = 0;
    TtsMetalMat q_w, k_w, v_w, o_w;
    TtsMetalMat gate_w, up_w, down_w;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
};
#endif  // __APPLE__ && __OBJC__

struct TtsCpuLayer {
    std::vector<float> attn_norm, ffn_norm;
    std::vector<float> q_w, k_w, v_w, o_w;
    std::vector<float> gate_w, up_w, down_w;
    // [n_kv_head, n_ctx, head_dim]
    std::vector<float> k_cache, v_cache;
};

enum class TtsBackend { Cpu, Metal, Cuda };

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
struct TtsPackedMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct TtsPackedLayer {
    size_t attn_norm_off = 0;
    size_t ffn_norm_off = 0;
    TtsPackedMat q_w, k_w, v_w, o_w;
    TtsPackedMat gate_w, up_w, down_w;
};

struct TtsPackedLayout {
    size_t inv_freq_off = 0;
    size_t output_norm_off = 0;
    TtsPackedMat head_code_w;
    std::vector<TtsPackedLayer> layers;
};

void push_tts_f16_from_f32(std::vector<uint8_t>& f16_arena,
                           const std::vector<float>& src,
                           int rows,
                           int cols,
                           TtsPackedMat& dst) {
    const size_t off = align256(f16_arena.size());
    const size_t bytes = src.size() * sizeof(uint16_t);
    f16_arena.resize(off + bytes, 0);
    uint16_t* dstp = reinterpret_cast<uint16_t*>(f16_arena.data() + off);
    for (size_t i = 0; i < src.size(); ++i) dstp[i] = f32_to_f16_ieee(src[i]);
    dst.offset = off;
    dst.rows = rows;
    dst.cols = cols;
}

void push_tts_f32_vec(std::vector<uint8_t>& f32_arena,
                      const std::vector<float>& src,
                      size_t& off_out) {
    const size_t off = align256(f32_arena.size());
    const size_t bytes = src.size() * sizeof(float);
    f32_arena.resize(off + bytes, 0);
    if (bytes > 0) std::memcpy(f32_arena.data() + off, src.data(), bytes);
    off_out = off;
}

bool pack_tts_gguf_arenas(const strata_vit::Gguf& gg,
                          const TtsLlamaConfig& cfg,
                          const std::vector<float>& rope_inv_freq,
                          const strata_vit::GgufTensorInfo* t_out_norm,
                          const strata_vit::GgufTensorInfo* t_head,
                          std::vector<uint8_t>& f16_arena,
                          std::vector<uint8_t>& f32_arena,
                          TtsPackedLayout& layout,
                          std::string& err) {
    const int kv_dim = cfg.n_kv_head * cfg.head_dim;
    auto push_f16 = [&](const strata_vit::GgufTensorInfo* t, int in_d, int out_d,
                        const std::string& label, TtsPackedMat& dst) -> bool {
        std::vector<uint16_t> raw;
        if (!read_mat_f16_raw(gg, t, in_d, out_d, label, raw, err)) return false;
        const size_t off = align256(f16_arena.size());
        const size_t bytes = raw.size() * sizeof(uint16_t);
        f16_arena.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(f16_arena.data() + off, raw.data(), bytes);
        dst.offset = off;
        dst.rows = out_d;
        dst.cols = in_d;
        return true;
    };
    auto push_f32_tensor = [&](const strata_vit::GgufTensorInfo* t, int64_t expected_n,
                               const std::string& label, size_t& off_out) -> bool {
        std::vector<float> v;
        if (!read_vec_f32(gg, t, expected_n, label, v, err)) return false;
        push_tts_f32_vec(f32_arena, v, off_out);
        return true;
    };

    push_tts_f32_vec(f32_arena, rope_inv_freq, layout.inv_freq_off);
    layout.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        TtsPackedLayer& L = layout.layers[static_cast<size_t>(l)];
        const std::string lp = "blk." + std::to_string(l) + ".";
        if (!push_f32_tensor(gg.tensor(lp + "attn_norm.weight"), cfg.n_embd, lp + "attn_norm.weight", L.attn_norm_off)) return false;
        if (!push_f16(gg.tensor(lp + "attn_q.weight"), cfg.n_embd, cfg.n_embd, lp + "attn_q.weight", L.q_w)) return false;
        if (!push_f16(gg.tensor(lp + "attn_k.weight"), cfg.n_embd, kv_dim, lp + "attn_k.weight", L.k_w)) return false;
        if (!push_f16(gg.tensor(lp + "attn_v.weight"), cfg.n_embd, kv_dim, lp + "attn_v.weight", L.v_w)) return false;
        if (!push_f16(gg.tensor(lp + "attn_output.weight"), cfg.n_embd, cfg.n_embd, lp + "attn_output.weight", L.o_w)) return false;
        if (!push_f32_tensor(gg.tensor(lp + "ffn_norm.weight"), cfg.n_embd, lp + "ffn_norm.weight", L.ffn_norm_off)) return false;
        if (!push_f16(gg.tensor(lp + "ffn_gate.weight"), cfg.n_embd, cfg.n_ff, lp + "ffn_gate.weight", L.gate_w)) return false;
        if (!push_f16(gg.tensor(lp + "ffn_up.weight"), cfg.n_embd, cfg.n_ff, lp + "ffn_up.weight", L.up_w)) return false;
        if (!push_f16(gg.tensor(lp + "ffn_down.weight"), cfg.n_ff, cfg.n_embd, lp + "ffn_down.weight", L.down_w)) return false;
    }
    if (!push_f32_tensor(t_out_norm, cfg.n_embd, "output_norm.weight", layout.output_norm_off)) return false;
    if (!push_f16(t_head, cfg.n_embd, cfg.audio_vocab, "head_code.0.weight", layout.head_code_w)) return false;
    return true;
}

void pack_tts_synthetic_arenas(const TtsLlamaConfig& cfg,
                               const std::vector<float>& rope_inv_freq,
                               const std::vector<TtsCpuLayer>& layers,
                               const std::vector<float>& out_norm,
                               const std::vector<float>& head_w,
                               std::vector<uint8_t>& f16_arena,
                               std::vector<uint8_t>& f32_arena,
                               TtsPackedLayout& layout) {
    const int kv_dim = cfg.n_kv_head * cfg.head_dim;
    push_tts_f32_vec(f32_arena, rope_inv_freq, layout.inv_freq_off);
    layout.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        const TtsCpuLayer& sl = layers[static_cast<size_t>(l)];
        TtsPackedLayer& ml = layout.layers[static_cast<size_t>(l)];
        push_tts_f32_vec(f32_arena, sl.attn_norm, ml.attn_norm_off);
        push_tts_f16_from_f32(f16_arena, sl.q_w, cfg.n_embd, cfg.n_embd, ml.q_w);
        push_tts_f16_from_f32(f16_arena, sl.k_w, kv_dim, cfg.n_embd, ml.k_w);
        push_tts_f16_from_f32(f16_arena, sl.v_w, kv_dim, cfg.n_embd, ml.v_w);
        push_tts_f16_from_f32(f16_arena, sl.o_w, cfg.n_embd, cfg.n_embd, ml.o_w);
        push_tts_f32_vec(f32_arena, sl.ffn_norm, ml.ffn_norm_off);
        push_tts_f16_from_f32(f16_arena, sl.gate_w, cfg.n_ff, cfg.n_embd, ml.gate_w);
        push_tts_f16_from_f32(f16_arena, sl.up_w, cfg.n_ff, cfg.n_embd, ml.up_w);
        push_tts_f16_from_f32(f16_arena, sl.down_w, cfg.n_embd, cfg.n_ff, ml.down_w);
    }
    push_tts_f32_vec(f32_arena, out_norm, layout.output_norm_off);
    push_tts_f16_from_f32(f16_arena, head_w, cfg.audio_vocab, cfg.n_embd, layout.head_code_w);
}
#endif

#if defined(STRATA_OMNI_CUDA)
TtsLlamaCudaLayout to_cuda_layout(const TtsPackedLayout& src) {
    auto cvt = [](const TtsPackedMat& m) { return TtsLlamaCudaMat{m.offset, m.rows, m.cols}; };
    TtsLlamaCudaLayout dst;
    dst.inv_freq_off = src.inv_freq_off;
    dst.output_norm_off = src.output_norm_off;
    dst.head_code_w = cvt(src.head_code_w);
    dst.layers.resize(src.layers.size());
    for (size_t i = 0; i < src.layers.size(); ++i) {
        const auto& s = src.layers[i];
        auto& d = dst.layers[i];
        d.attn_norm_off = s.attn_norm_off;
        d.ffn_norm_off = s.ffn_norm_off;
        d.q_w = cvt(s.q_w);
        d.k_w = cvt(s.k_w);
        d.v_w = cvt(s.v_w);
        d.o_w = cvt(s.o_w);
        d.gate_w = cvt(s.gate_w);
        d.up_w = cvt(s.up_w);
        d.down_w = cvt(s.down_w);
    }
    return dst;
}
#endif

}  // namespace

void tts_project_and_l2norm(const float* llm_hidden,
                            int n_tok,
                            int llm_dim,
                            int proj_dim,
                            int out_dim,
                            const float* w1,
                            const float* b1,
                            const float* w2,
                            const float* b2,
                            float* out) {
    if (n_tok <= 0) return;
    std::vector<float> h1(static_cast<size_t>(n_tok) * proj_dim);
    cpu_gemm_nt(n_tok, proj_dim, llm_dim, llm_hidden, w1, h1.data());
    for (int t = 0; t < n_tok; ++t) {
        float* r = h1.data() + static_cast<size_t>(t) * proj_dim;
        for (int j = 0; j < proj_dim; ++j) {
            r[j] = std::max(0.0f, r[j] + b1[j]);
        }
    }
    cpu_gemm_nt(n_tok, out_dim, proj_dim, h1.data(), w2, out);
    for (int t = 0; t < n_tok; ++t) {
        float* r = out + static_cast<size_t>(t) * out_dim;
        double sq = 0.0;
        for (int j = 0; j < out_dim; ++j) {
            const float v = r[j] + b2[j];
            r[j] = v;
            sq += static_cast<double>(v) * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-8f);
        for (int j = 0; j < out_dim; ++j) r[j] *= inv;
    }
}

void tts_apply_rep_penalty(float* logits,
                           int vocab_size,
                           const std::vector<int32_t>& history,
                           float rep_penalty,
                           int penalty_last_n) {
    if (!logits || vocab_size <= 0 || history.empty() || penalty_last_n <= 0 || rep_penalty == 1.0f) {
        return;
    }
    const size_t start = history.size() > static_cast<size_t>(penalty_last_n)
                             ? history.size() - static_cast<size_t>(penalty_last_n)
                             : 0;
    std::unordered_set<int32_t> seen;
    seen.reserve(static_cast<size_t>(penalty_last_n));
    for (size_t i = start; i < history.size(); ++i) {
        const int32_t tok = history[i];
        if (tok >= 0 && tok < vocab_size && seen.insert(tok).second) {
            float& lv = logits[tok];
            lv = (lv > 0.0f) ? (lv / rep_penalty) : (lv * rep_penalty);
        }
    }
}

int32_t tts_sample_logits(const float* logits,
                          int vocab_size,
                          const TtsSampleParams& params,
                          const std::vector<int32_t>& history,
                          std::mt19937_64& rng) {
    if (!logits || vocab_size <= 0) return 0;

    // Strict greedy argmax when temp <= 0
    if (params.temp <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    std::vector<float> work(logits, logits + vocab_size);
    tts_apply_rep_penalty(work.data(), vocab_size, history, params.rep_penalty, params.penalty_last_n);

    std::vector<std::pair<float, int32_t>> cands(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) {
        cands[static_cast<size_t>(i)] = {work[static_cast<size_t>(i)], i};
    }

    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    const int k = (params.top_k > 0 && params.top_k < vocab_size) ? params.top_k : vocab_size;
    if (k < vocab_size) {
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(), cmp);
        cands.resize(static_cast<size_t>(k));
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    if (params.min_p > 0.0f && params.min_p < 1.0f && cands.size() > 1) {
        const float max_l = cands[0].first;
        size_t keep = 1;
        for (size_t i = 1; i < cands.size(); ++i) {
            if (std::exp(cands[i].first - max_l) >= params.min_p) {
                keep = i + 1;
            } else {
                break;
            }
        }
        cands.resize(keep);
    }

    if (cands.size() == 1) return cands[0].second;

    const double inv_temp = 1.0 / static_cast<double>(params.temp);
    const double max_l = static_cast<double>(cands[0].first);
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double p = std::exp((static_cast<double>(cands[i].first) - max_l) * inv_temp);
        probs[i] = p;
        sum_p += p;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) return cands[0].second;

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    const double target = udist(rng) * sum_p;
    double cdf = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        cdf += probs[i];
        if (target <= cdf) return cands[i].second;
    }
    return cands.back().second;
}

struct TtsLlama::Impl {
    TtsLlamaConfig cfg;
    bool loaded = false;
    bool use_metal = false;
    bool use_cuda = false;
    bool synthetic = false;
    int n_past = 0;
    std::vector<int32_t> rep_history;
    std::mt19937_64 rng{42};

    // Kept open for on-demand single-row lookup of emb_text.weight (avoids 762 MB FP32 expansion)
    strata_vit::Gguf tts_gguf;
    const strata_vit::GgufTensorInfo* emb_text_info = nullptr;
    std::vector<float> synth_emb_text;   // used only when synthetic == true
    std::vector<uint16_t> emb_code_f16;  // [audio_vocab, n_embd] F16 (~10 MB)

    // Semantic projector (small: ~2.16M params, runs on CPU Accelerate in < 0.05 ms)
    std::vector<float> proj_w1, proj_b1;
    std::vector<float> proj_w2, proj_b2;

    // Precomputed pairwise RoPE inverse frequencies [head_dim / 2]
    std::vector<float> rope_inv_freq;

    // CPU backend weights & KV cache (allocated only when !use_metal && !use_cuda)
    std::vector<TtsCpuLayer> cpu_layers;
    std::vector<float> output_norm;
    std::vector<float> head_code_w;  // [audio_vocab, n_embd]

#if defined(STRATA_OMNI_CUDA)
    TtsLlamaCuda* cuda = nullptr;
#endif

    ~Impl() {
#if defined(STRATA_OMNI_CUDA)
        if (cuda) {
            tts_llama_cuda_destroy(cuda);
            cuda = nullptr;
        }
#endif
    }

#if defined(__APPLE__) && defined(__OBJC__)
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_rms_f32 = nil;
    id<MTLComputePipelineState> pso_matvec = nil;
    id<MTLComputePipelineState> pso_rope_f32 = nil;
    id<MTLComputePipelineState> pso_attn_f32 = nil;
    id<MTLComputePipelineState> pso_swiglu_f32 = nil;

    id<MTLBuffer> w_f16_buf = nil;
    id<MTLBuffer> w_f32_buf = nil;
    size_t inv_freq_off = 0;
    size_t output_norm_off = 0;
    TtsMetalMat head_code_m;
    std::vector<TtsMetalLayer> m_layers;

    // Reusable full-FP32 activation scratch buffers grown on demand for arbitrary M >= 1
    int scratch_cap = 0;
    id<MTLBuffer> s_x_f32 = nil;          // [cap, n_embd] F32
    id<MTLBuffer> s_xn_f32 = nil;         // [cap, n_embd] F32
    id<MTLBuffer> s_q_f32 = nil;          // [cap, n_embd] F32
    id<MTLBuffer> s_k_f32 = nil;          // [cap, kv_dim] F32
    id<MTLBuffer> s_v_f32 = nil;          // [cap, kv_dim] F32
    id<MTLBuffer> s_attn_f32 = nil;       // [cap, n_embd] F32
    id<MTLBuffer> s_gate_f32 = nil;       // [cap, n_ff] F32
    id<MTLBuffer> s_up_f32 = nil;         // [cap, n_ff] F32
    id<MTLBuffer> s_logits_f32 = nil;     // [audio_vocab] F32

    bool init_metal_pipelines(std::string& err) {
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                err = "TtsLlama: no Metal device available";
                return false;
            }
            queue = [dev newCommandQueue];
            if (!queue) {
                err = "TtsLlama: failed to create Metal command queue";
                return false;
            }
            NSString* src = [NSString stringWithUTF8String:kTtsMslSource];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            NSError* ns_err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
            if (!lib) {
                err = std::string("TtsLlama: Metal shader compile failed: ") +
                      (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            auto make_pso = [&](const char* name, __strong id<MTLComputePipelineState>& out_pso) -> bool {
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                if (!fn) {
                    err = std::string("TtsLlama: missing Metal function ") + name;
                    return false;
                }
                NSError* pe = nil;
                out_pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
                if (!out_pso) {
                    err = std::string("TtsLlama: pipeline failed for ") + name + ": " +
                          (pe ? [[pe localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                return true;
            };
            return make_pso("tts_rmsnorm_f32", pso_rms_f32) &&
                   make_pso("tts_matvec_f16_f32", pso_matvec) &&
                   make_pso("tts_rope_kv_f32", pso_rope_f32) &&
                   make_pso("tts_causal_attn_f32", pso_attn_f32) &&
                   make_pso("tts_swiglu_f32", pso_swiglu_f32);
        }
    }

    bool ensure_metal_scratch(int rows, std::string& err) {
        if (rows <= scratch_cap) return true;
        const int cap = std::min(cfg.n_ctx, std::max(rows, 64));
        const size_t c = static_cast<size_t>(cap);
        const size_t kv_dim = static_cast<size_t>(cfg.n_kv_head) * cfg.head_dim;
        auto alloc = [&](size_t nbytes, __strong id<MTLBuffer>& buf) -> bool {
            buf = [dev newBufferWithLength:std::max<size_t>(nbytes, 256)
                                   options:MTLResourceStorageModeShared];
            if (!buf) {
                err = "TtsLlama: Metal scratch buffer allocation failed";
                return false;
            }
            return true;
        };
        if (!alloc(c * cfg.n_embd * sizeof(float), s_x_f32) ||
            !alloc(c * cfg.n_embd * sizeof(float), s_xn_f32) ||
            !alloc(c * cfg.n_embd * sizeof(float), s_q_f32) ||
            !alloc(c * kv_dim * sizeof(float), s_k_f32) ||
            !alloc(c * kv_dim * sizeof(float), s_v_f32) ||
            !alloc(c * cfg.n_embd * sizeof(float), s_attn_f32) ||
            !alloc(c * cfg.n_ff * sizeof(float), s_gate_f32) ||
            !alloc(c * cfg.n_ff * sizeof(float), s_up_f32) ||
            !alloc(static_cast<size_t>(cfg.audio_vocab) * sizeof(float), s_logits_f32)) {
            return false;
        }
        scratch_cap = cap;
        return true;
    }

    size_t metal_alloc_bytes() const {
        auto blen = [](id<MTLBuffer> b) -> size_t { return b ? static_cast<size_t>([b length]) : 0u; };
        size_t tot = blen(w_f16_buf) + blen(w_f32_buf) +
                     blen(s_x_f32) + blen(s_xn_f32) + blen(s_q_f32) + blen(s_k_f32) + blen(s_v_f32) +
                     blen(s_attn_f32) + blen(s_gate_f32) + blen(s_up_f32) + blen(s_logits_f32);
        for (const auto& layer : m_layers) {
            tot += blen(layer.k_cache) + blen(layer.v_cache);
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
                err = "TtsLlama: Metal weight buffer allocation failed";
                return false;
            }
            if (!f16_arena.empty()) std::memcpy([w_f16_buf contents], f16_arena.data(), f16_arena.size());
            if (!f32_arena.empty()) std::memcpy([w_f32_buf contents], f32_arena.data(), f32_arena.size());

            const size_t kv_bytes = static_cast<size_t>(cfg.n_kv_head) * cfg.n_ctx * cfg.head_dim * sizeof(uint16_t);
            for (auto& layer : m_layers) {
                layer.k_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                layer.v_cache = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];
                if (!layer.k_cache || !layer.v_cache) {
                    err = "TtsLlama: Metal KV cache allocation failed";
                    return false;
                }
            }
            return ensure_metal_scratch(64, err);
        }
    }

    bool forward_metal(const float* x_in,
                       int M,
                       bool compute_logits,
                       float* logits_out,
                       std::string& err) {
        @autoreleasepool {
            if (!ensure_metal_scratch(M, err)) return false;
            const int D = cfg.n_embd;
            const int FF = cfg.n_ff;
            const int H = cfg.n_head;
            const int KVH = cfg.n_kv_head;
            const int HD = cfg.head_dim;
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

            std::memcpy([s_x_f32 contents], x_in, static_cast<size_t>(M) * D * sizeof(float));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                err = "TtsLlama: failed to create Metal command buffer";
                return false;
            }

            // Unified single-encoder full-FP32-activation path for both M > 1 prefill and M == 1 decode:
            // eliminates FP16 activation truncation and all inter-layer encoder switches!
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            auto enc_matvec = [&](id<MTLBuffer> in_buf, const TtsMetalMat& wm,
                                  id<MTLBuffer> out_buf, int rows_m, bool add_res) {
                TtsMatvecArgs ma{static_cast<uint32_t>(rows_m), static_cast<uint32_t>(wm.rows),
                                 static_cast<uint32_t>(wm.cols), add_res ? 1u : 0u, 0u};
                [enc setComputePipelineState:pso_matvec];
                [enc setBuffer:in_buf offset:0 atIndex:0];
                [enc setBuffer:w_f16_buf offset:wm.offset atIndex:1];
                [enc setBuffer:w_f32_buf offset:0 atIndex:2];
                [enc setBuffer:out_buf offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                const NSUInteger tgs_x = (static_cast<NSUInteger>(wm.rows) + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(tgs_x, static_cast<NSUInteger>(rows_m), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            const NSUInteger m_u = static_cast<NSUInteger>(M);
            const NSUInteger max_heads = static_cast<NSUInteger>(std::max(H, KVH));
            const NSUInteger half_hd = static_cast<NSUInteger>(std::max(1, HD / 2));
            const uint32_t mf = static_cast<uint32_t>(M * FF);
            const NSUInteger tg_mf = (static_cast<NSUInteger>(mf) + 255u) / 256u;

            for (int l = 0; l < cfg.n_layers; ++l) {
                const TtsMetalLayer& L = m_layers[static_cast<size_t>(l)];

                TtsRmsArgs ra{static_cast<uint32_t>(M), static_cast<uint32_t>(D), 0u, cfg.rms_eps};
                [enc setComputePipelineState:pso_rms_f32];
                [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:L.attn_norm_off atIndex:1];
                [enc setBuffer:s_xn_f32 offset:0 atIndex:2];
                [enc setBytes:&ra length:sizeof(ra) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_matvec(s_xn_f32, L.q_w, s_q_f32, M, false);
                enc_matvec(s_xn_f32, L.k_w, s_k_f32, M, false);
                enc_matvec(s_xn_f32, L.v_w, s_v_f32, M, false);

                TtsRopeArgs rpa{static_cast<uint32_t>(M), static_cast<uint32_t>(H),
                                static_cast<uint32_t>(KVH), static_cast<uint32_t>(HD),
                                static_cast<uint32_t>(n_past), static_cast<uint32_t>(cfg.n_ctx)};
                [enc setComputePipelineState:pso_rope_f32];
                [enc setBuffer:s_q_f32 offset:0 atIndex:0];
                [enc setBuffer:s_k_f32 offset:0 atIndex:1];
                [enc setBuffer:s_v_f32 offset:0 atIndex:2];
                [enc setBuffer:w_f32_buf offset:inv_freq_off atIndex:3];
                [enc setBuffer:L.k_cache offset:0 atIndex:4];
                [enc setBuffer:L.v_cache offset:0 atIndex:5];
                [enc setBytes:&rpa length:sizeof(rpa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, max_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(half_hd, 1, 1)];

                TtsAttnArgs aa{static_cast<uint32_t>(M), static_cast<uint32_t>(H),
                               static_cast<uint32_t>(KVH), static_cast<uint32_t>(HD),
                               static_cast<uint32_t>(n_past), static_cast<uint32_t>(cfg.n_ctx), scale};
                [enc setComputePipelineState:pso_attn_f32];
                [enc setBuffer:s_q_f32 offset:0 atIndex:0];
                [enc setBuffer:L.k_cache offset:0 atIndex:1];
                [enc setBuffer:L.v_cache offset:0 atIndex:2];
                [enc setBuffer:s_attn_f32 offset:0 atIndex:3];
                [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, static_cast<NSUInteger>(H), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                enc_matvec(s_attn_f32, L.o_w, s_x_f32, M, true);

                [enc setComputePipelineState:pso_rms_f32];
                [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:L.ffn_norm_off atIndex:1];
                [enc setBuffer:s_xn_f32 offset:0 atIndex:2];
                [enc setBytes:&ra length:sizeof(ra) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_matvec(s_xn_f32, L.gate_w, s_gate_f32, M, false);
                enc_matvec(s_xn_f32, L.up_w, s_up_f32, M, false);

                TtsEltArgs ea{mf};
                [enc setComputePipelineState:pso_swiglu_f32];
                [enc setBuffer:s_gate_f32 offset:0 atIndex:0];
                [enc setBuffer:s_up_f32 offset:0 atIndex:1];
                [enc setBytes:&ea length:sizeof(ea) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(tg_mf, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_matvec(s_gate_f32, L.down_w, s_x_f32, M, true);
            }

            if (compute_logits) {
                TtsRmsArgs ra_last{1u, static_cast<uint32_t>(D), static_cast<uint32_t>(M - 1), cfg.rms_eps};
                [enc setComputePipelineState:pso_rms_f32];
                [enc setBuffer:s_x_f32 offset:0 atIndex:0];
                [enc setBuffer:w_f32_buf offset:output_norm_off atIndex:1];
                [enc setBuffer:s_xn_f32 offset:0 atIndex:2];
                [enc setBytes:&ra_last length:sizeof(ra_last) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_matvec(s_xn_f32, head_code_m, s_logits_f32, 1, false);
            }
            [enc endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                err = std::string("TtsLlama: Metal command buffer error: ") +
                      (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return false;
            }

            n_past += M;
            if (compute_logits && logits_out) {
                std::memcpy(logits_out, [s_logits_f32 contents],
                            static_cast<size_t>(cfg.audio_vocab) * sizeof(float));
            }
            return true;
        }
    }
#endif  // __APPLE__ && __OBJC__

    void init_rope_table() {
        const int half_hd = cfg.head_dim / 2;
        rope_inv_freq.resize(static_cast<size_t>(half_hd));
        for (int p = 0; p < half_hd; ++p) {
            rope_inv_freq[static_cast<size_t>(p)] =
                static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
                                            -2.0 * p / static_cast<double>(cfg.head_dim)));
        }
    }

    bool lookup_emb_text(int32_t tok_id, float* dst, std::string& err) const {
        if (tok_id < 0 || tok_id >= cfg.text_vocab) {
            err = "TTS text token id out of range: " + std::to_string(tok_id) +
                  " (vocab=" + std::to_string(cfg.text_vocab) + ")";
            return false;
        }
        if (synthetic) {
            std::memcpy(dst, synth_emb_text.data() + static_cast<size_t>(tok_id) * cfg.n_embd,
                        static_cast<size_t>(cfg.n_embd) * sizeof(float));
            return true;
        }
        if (!emb_text_info) {
            err = "TTS emb_text tensor not initialized";
            return false;
        }
        const size_t D = static_cast<size_t>(cfg.n_embd);
        if (emb_text_info->type == strata_vit::GT_F16) {
            const uint64_t off = static_cast<uint64_t>(tok_id) * D * 2ull;
            if (const uint8_t* base = tts_gguf.tensor_ptr(*emb_text_info)) {
                const uint8_t* row = base + off;
                for (size_t i = 0; i < D; ++i) {
                    uint16_t h = 0;
                    std::memcpy(&h, row + i * 2, 2);
                    dst[i] = strata_vit::gguf_f16_to_f32(h);
                }
                return true;
            }
            std::vector<uint16_t> raw(D);
            if (!tts_gguf.read_raw_slice(*emb_text_info, off, raw.data(), D * 2ull, err)) return false;
            for (size_t i = 0; i < D; ++i) dst[i] = strata_vit::gguf_f16_to_f32(raw[i]);
            return true;
        }
        if (emb_text_info->type == strata_vit::GT_BF16) {
            const uint64_t off = static_cast<uint64_t>(tok_id) * D * 2ull;
            if (const uint8_t* base = tts_gguf.tensor_ptr(*emb_text_info)) {
                const uint8_t* row = base + off;
                for (size_t i = 0; i < D; ++i) {
                    uint16_t h = 0;
                    std::memcpy(&h, row + i * 2, 2);
                    dst[i] = strata_vit::gguf_bf16_to_f32(h);
                }
                return true;
            }
            std::vector<uint16_t> raw(D);
            if (!tts_gguf.read_raw_slice(*emb_text_info, off, raw.data(), D * 2ull, err)) return false;
            for (size_t i = 0; i < D; ++i) dst[i] = strata_vit::gguf_bf16_to_f32(raw[i]);
            return true;
        }
        if (emb_text_info->type == strata_vit::GT_F32) {
            const uint64_t off = static_cast<uint64_t>(tok_id) * D * 4ull;
            return tts_gguf.read_raw_slice(*emb_text_info, off, dst, D * 4ull, err);
        }
        err = "TTS emb_text.weight has unsupported tensor type " + std::to_string(emb_text_info->type);
        return false;
    }

    void lookup_emb_code(int32_t code, float* dst) const {
        const size_t D = static_cast<size_t>(cfg.n_embd);
        const uint16_t* row = emb_code_f16.data() + static_cast<size_t>(code) * D;
        for (size_t i = 0; i < D; ++i) {
            dst[i] = strata_vit::gguf_f16_to_f32(row[i]);
        }
    }

    void forward_cpu(const float* x_in, int M, bool compute_logits, float* logits_out) {
        const int D = cfg.n_embd;
        const int FF = cfg.n_ff;
        const int H = cfg.n_head;
        const int KVH = cfg.n_kv_head;
        const int HD = cfg.head_dim;
        const int KVD = KVH * HD;
        const int half_hd = HD / 2;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

        std::vector<float> x(x_in, x_in + static_cast<size_t>(M) * D);
        std::vector<float> xn(static_cast<size_t>(M) * D);
        std::vector<float> q(static_cast<size_t>(M) * D);
        std::vector<float> k(static_cast<size_t>(M) * KVD);
        std::vector<float> v(static_cast<size_t>(M) * KVD);
        std::vector<float> attn_out(static_cast<size_t>(M) * D);
        std::vector<float> proj_out(static_cast<size_t>(M) * D);
        std::vector<float> gate(static_cast<size_t>(M) * FF);
        std::vector<float> up(static_cast<size_t>(M) * FF);
        std::vector<float> scores(static_cast<size_t>(n_past + M));

        for (int l = 0; l < cfg.n_layers; ++l) {
            TtsCpuLayer& L = cpu_layers[static_cast<size_t>(l)];

            rmsnorm_cpu(x.data(), xn.data(), M, D, L.attn_norm.data(), cfg.rms_eps);
            cpu_gemm_nt(M, D, D, xn.data(), L.q_w.data(), q.data());
            cpu_gemm_nt(M, KVD, D, xn.data(), L.k_w.data(), k.data());
            cpu_gemm_nt(M, KVD, D, xn.data(), L.v_w.data(), v.data());

            // Pairwise RoPE (GGML_ROPE_TYPE_NORMAL) + KV cache store
            for (int t = 0; t < M; ++t) {
                const int pos = n_past + t;
                for (int h = 0; h < H; ++h) {
                    float* qh = q.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    for (int p = 0; p < half_hd; ++p) {
                        const float ang = static_cast<float>(pos) * rope_inv_freq[static_cast<size_t>(p)];
                        const float c = std::cos(ang);
                        const float s = std::sin(ang);
                        const float x0 = qh[2 * p];
                        const float x1 = qh[2 * p + 1];
                        qh[2 * p]     = x0 * c - x1 * s;
                        qh[2 * p + 1] = x0 * s + x1 * c;
                    }
                }
                for (int h = 0; h < KVH; ++h) {
                    const float* kh = k.data() + static_cast<size_t>(t) * KVD + static_cast<size_t>(h) * HD;
                    const float* vh = v.data() + static_cast<size_t>(t) * KVD + static_cast<size_t>(h) * HD;
                    float* kdst = L.k_cache.data() + (static_cast<size_t>(h) * cfg.n_ctx + pos) * HD;
                    float* vdst = L.v_cache.data() + (static_cast<size_t>(h) * cfg.n_ctx + pos) * HD;
                    for (int p = 0; p < half_hd; ++p) {
                        const float ang = static_cast<float>(pos) * rope_inv_freq[static_cast<size_t>(p)];
                        const float c = std::cos(ang);
                        const float s = std::sin(ang);
                        const float x0 = kh[2 * p];
                        const float x1 = kh[2 * p + 1];
                        kdst[2 * p]     = x0 * c - x1 * s;
                        kdst[2 * p + 1] = x0 * s + x1 * c;
                    }
                    std::memcpy(vdst, vh, static_cast<size_t>(HD) * sizeof(float));
                }
            }

            // Causal multi-head attention
            for (int h = 0; h < H; ++h) {
                const int kv_h = (h * KVH) / H;
                const float* kc_h = L.k_cache.data() + static_cast<size_t>(kv_h) * cfg.n_ctx * HD;
                const float* vc_h = L.v_cache.data() + static_cast<size_t>(kv_h) * cfg.n_ctx * HD;
                for (int t = 0; t < M; ++t) {
                    const int k_end = n_past + t + 1;
                    const float* qh = q.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    float smax = -std::numeric_limits<float>::infinity();
                    for (int kk = 0; kk < k_end; ++kk) {
                        const float* kh = kc_h + static_cast<size_t>(kk) * HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) dot += qh[d] * kh[d];
                        const float s = dot * scale;
                        scores[static_cast<size_t>(kk)] = s;
                        if (s > smax) smax = s;
                    }
                    float ssum = 0.0f;
                    for (int kk = 0; kk < k_end; ++kk) {
                        const float p = std::exp(scores[static_cast<size_t>(kk)] - smax);
                        scores[static_cast<size_t>(kk)] = p;
                        ssum += p;
                    }
                    const float inv_s = 1.0f / ssum;
                    float* oh = attn_out.data() + static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int kk = 0; kk < k_end; ++kk) {
                        const float w = scores[static_cast<size_t>(kk)] * inv_s;
                        const float* vh = vc_h + static_cast<size_t>(kk) * HD;
                        for (int d = 0; d < HD; ++d) oh[d] += w * vh[d];
                    }
                }
            }

            cpu_gemm_nt(M, D, D, attn_out.data(), L.o_w.data(), proj_out.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

            // SwiGLU FFN
            rmsnorm_cpu(x.data(), xn.data(), M, D, L.ffn_norm.data(), cfg.rms_eps);
            cpu_gemm_nt(M, FF, D, xn.data(), L.gate_w.data(), gate.data());
            cpu_gemm_nt(M, FF, D, xn.data(), L.up_w.data(), up.data());
            for (size_t i = 0; i < gate.size(); ++i) {
                const float g = gate[i];
                gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            cpu_gemm_nt(M, D, FF, gate.data(), L.down_w.data(), proj_out.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
        }

        n_past += M;
        if (compute_logits && logits_out) {
            std::vector<float> last_norm(static_cast<size_t>(D));
            rmsnorm_cpu(x.data() + static_cast<size_t>(M - 1) * D, last_norm.data(), 1, D,
                        output_norm.data(), cfg.rms_eps);
            cpu_gemm_nt(1, cfg.audio_vocab, D, last_norm.data(), head_code_w.data(), logits_out);
        }
    }
    bool load_from_gguf(const std::string& tts_gguf_path,
                        const std::string& projector_gguf_path,
                        TtsBackend backend,
                        std::string& err);
    bool load_from_synthetic(const TtsLlamaConfig& cfg_in,
                             TtsBackend backend,
                             uint64_t seed,
                             std::string& err);

#if defined(__APPLE__) && defined(__OBJC__)
    void apply_packed_layout_metal(const TtsPackedLayout& layout) {
        auto cvt = [](const TtsPackedMat& m) { return TtsMetalMat{m.offset, m.rows, m.cols}; };
        inv_freq_off = layout.inv_freq_off;
        output_norm_off = layout.output_norm_off;
        head_code_m = cvt(layout.head_code_w);
        m_layers.resize(layout.layers.size());
        for (size_t i = 0; i < layout.layers.size(); ++i) {
            const auto& s = layout.layers[i];
            auto& d = m_layers[i];
            d.attn_norm_off = s.attn_norm_off;
            d.ffn_norm_off = s.ffn_norm_off;
            d.q_w = cvt(s.q_w);
            d.k_w = cvt(s.k_w);
            d.v_w = cvt(s.v_w);
            d.o_w = cvt(s.o_w);
            d.gate_w = cvt(s.gate_w);
            d.up_w = cvt(s.up_w);
            d.down_w = cvt(s.down_w);
        }
    }
#endif
};

TtsLlama::TtsLlama() : impl_(new Impl()) {}
TtsLlama::~TtsLlama() = default;

bool TtsLlama::metal_available() {
#if defined(__APPLE__) && defined(__OBJC__)
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil;
    }
#else
    return false;
#endif
}

bool TtsLlama::cuda_available() {
#if defined(STRATA_OMNI_CUDA)
    return tts_llama_cuda_is_available();
#else
    return false;
#endif
}

bool TtsLlama::is_loaded() const { return impl_->loaded; }
bool TtsLlama::using_metal() const { return impl_->use_metal; }
bool TtsLlama::using_cuda() const { return impl_->use_cuda; }
size_t TtsLlama::gpu_alloc_bytes() const {
#if defined(__APPLE__) && defined(__OBJC__)
    if (impl_->use_metal) return impl_->metal_alloc_bytes();
#endif
#if defined(STRATA_OMNI_CUDA)
    if (impl_->use_cuda && impl_->cuda) return tts_llama_cuda_alloc_bytes(impl_->cuda);
#endif
    return 0u;
}
const TtsLlamaConfig& TtsLlama::config() const { return impl_->cfg; }
int TtsLlama::n_past() const { return impl_->n_past; }

void TtsLlama::reset() {
    impl_->n_past = 0;
    impl_->rep_history.clear();
}

bool TtsLlama::load(const std::string& tts_gguf_path,
                    const std::string& projector_gguf_path,
                    bool use_metal,
                    std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_gguf(tts_gguf_path, projector_gguf_path,
                                 use_metal ? TtsBackend::Metal : TtsBackend::Cpu, err);
}

bool tts_metal_autotune_enabled_str(const char* raw) noexcept {
    if (!raw || !*raw) return true;
    auto ieq = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(raw[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    return !(ieq("0") || ieq("off") || ieq("false") || ieq("no"));
}

bool tts_metal_autotune_enabled() noexcept {
    return tts_metal_autotune_enabled_str(std::getenv("STRATA_METAL_AUTOTUNE"));
}

int cap_apple_tight_uma_tts_ctx(int gguf_n_ctx,
                                uint64_t total_mem_bytes,
                                bool has_unified_memory,
                                bool is_apple10,
                                bool autotune_enabled) noexcept {
    constexpr uint64_t kTightUmaCapBytes = 18ULL << 30;
    constexpr int kTightUmaMaxCtx = 1024;
    if (has_unified_memory && is_apple10 && autotune_enabled &&
        total_mem_bytes > 0 && total_mem_bytes <= kTightUmaCapBytes &&
        gguf_n_ctx > kTightUmaMaxCtx) {
        return kTightUmaMaxCtx;
    }
    return gguf_n_ctx;
}

bool TtsLlama::load_cuda(const std::string& tts_gguf_path,
                         const std::string& projector_gguf_path,
                         std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_gguf(tts_gguf_path, projector_gguf_path, TtsBackend::Cuda, err);
}

bool TtsLlama::Impl::load_from_gguf(const std::string& tts_gguf_path,
                                    const std::string& projector_gguf_path,
                                    TtsBackend backend,
                                    std::string& err) {
#if !defined(__APPLE__) || !defined(__OBJC__)
    if (backend == TtsBackend::Metal) {
        err = "TtsLlama: Metal backend is only available on Apple platforms";
        return false;
    }
#endif
#if !defined(STRATA_OMNI_CUDA)
    if (backend == TtsBackend::Cuda) {
        err = "TtsLlama: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
        return false;
    }
#endif

    if (!tts_gguf.open(tts_gguf_path, err)) return false;
    const strata_vit::Gguf& gg = tts_gguf;

    TtsLlamaConfig cfg_local;
    bool has_layers = false, has_embd = false, has_ff = false, has_head = false, has_kv_head = false, has_ctx = false;
    bool has_text_eos = false;
    if (!read_u32_bounded(gg, {"llama.block_count", "tts.block_count", "block_count"},
                          1u, 128u, "block_count", cfg_local.n_layers, has_layers, err)) return false;
    if (!read_u32_bounded(gg, {"llama.embedding_length", "tts.embedding_length"},
                          1u, 16384u, "embedding_length", cfg_local.n_embd, has_embd, err)) return false;
    if (!read_u32_bounded(gg, {"llama.feed_forward_length", "tts.feed_forward_length"},
                          1u, 65536u, "feed_forward_length", cfg_local.n_ff, has_ff, err)) return false;
    if (!read_u32_bounded(gg, {"llama.attention.head_count", "tts.attention.head_count"},
                          1u, 256u, "attention.head_count", cfg_local.n_head, has_head, err)) return false;
    if (!read_u32_bounded(gg, {"llama.attention.head_count_kv", "tts.attention.head_count_kv"},
                          1u, 256u, "attention.head_count_kv", cfg_local.n_kv_head, has_kv_head, err)) return false;
    if (!has_kv_head) cfg_local.n_kv_head = cfg_local.n_head;
    if (!read_u32_bounded(gg, {"llama.context_length", "tts.context_length"},
                          1u, 65536u, "context_length", cfg_local.n_ctx, has_ctx, err)) return false;
    if (has_ctx && cfg_local.n_ctx > 4096) cfg_local.n_ctx = 4096;
#if defined(STRATA_OMNI_CUDA)
    if (backend == TtsBackend::Cuda && cfg_local.n_ctx > 2048) {
        size_t free_b = 0;
        size_t total_b = 0;
        if (omni_cuda_mem_info(free_b, total_b)) {
            const bool low_free = (free_b > 0 && free_b < (3ULL << 30));
            // Windows WDDM cudaMemGetInfo can over-report free VRAM held by other processes; also cap 8 GB cards.
            const bool small_card = (total_b > 0 && total_b < (9ULL << 30));
            if (low_free || small_card) {
                std::fprintf(stderr,
                             "strata-omni: tight VRAM (free=%.1f MiB, total=%.1f MiB), capping TTS n_ctx to 2048\n",
                             static_cast<double>(free_b) / (1024.0 * 1024.0),
                             static_cast<double>(total_b) / (1024.0 * 1024.0));
                std::fflush(stderr);
                cfg_local.n_ctx = 2048;
            }
        }
    }
#elif defined(__APPLE__) && defined(__OBJC__)
    if (backend == TtsBackend::Metal && cfg_local.n_ctx > 0) {
        @autoreleasepool {
            id<MTLDevice> probe_dev = MTLCreateSystemDefaultDevice();
            if (probe_dev) {
                const uint64_t phys_b = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
                const bool has_uma = ([probe_dev hasUnifiedMemory] == YES);
                const bool is_a10 = strata_vit::vit_dev_supports_apple10(probe_dev);
                const bool autotune_on = tts_metal_autotune_enabled();
                const int old_ctx = cfg_local.n_ctx;
                const int capped = cap_apple_tight_uma_tts_ctx(old_ctx, phys_b, has_uma, is_a10, autotune_on);
                if (capped != old_ctx) {
                    std::fprintf(stderr,
                                 "strata-omni: tight Apple10 UMA (total=%.1f GiB), capping TTS n_ctx from %d to %d "
                                 "(set STRATA_METAL_AUTOTUNE=0 to keep %d)\n",
                                 static_cast<double>(phys_b) / (1024.0 * 1024.0 * 1024.0),
                                 old_ctx, capped, old_ctx);
                    std::fflush(stderr);
                    cfg_local.n_ctx = capped;
                }
            }
        }
    }
#endif
    if (!read_u32_bounded(gg, {"minicpmtts.text_eos_token_id", "tts.text_eos_token_id"},
                          0u, (1u << 24) - 1u, "text_eos_token_id", cfg_local.text_eos_token_id, has_text_eos, err)) {
        return false;
    }
    float fv = 0.0f;
    if (get_f32_any(gg, {"llama.rope.freq_base", "tts.rope.freq_base", "rope.freq_base"}, fv)) {
        if (!std::isfinite(fv) || fv <= 0.0f) {
            err = "tts gguf invalid rope.freq_base";
            return false;
        }
        cfg_local.rope_theta = fv;
    }
    if (get_f32_any(gg, {"llama.attention.layer_norm_rms_epsilon", "tts.attention.layer_norm_rms_epsilon"}, fv)) {
        if (!std::isfinite(fv) || fv <= 0.0f) {
            err = "tts gguf invalid rms_epsilon";
            return false;
        }
        cfg_local.rms_eps = fv;
    }
    (void) has_embd;
    (void) has_ff;
    (void) has_head;

    const auto* t_emb_text = find_tensor_any(gg, {"emb_text.weight", "token_embd.weight"});
    const auto* t_emb_code = find_tensor_any(gg, {"emb_code.0.weight", "emb_code.weight"});
    const auto* t_head     = find_tensor_any(gg, {"head_code.0.weight", "head_code.weight", "output.weight"});
    const auto* t_out_norm = find_tensor_any(gg, {"output_norm.weight", "norm.weight"});

    if (!t_emb_text || t_emb_text->ne.size() != 2 ||
        t_emb_text->ne[0] < 1 || t_emb_text->ne[0] > 16384 ||
        t_emb_text->ne[1] < 1 || t_emb_text->ne[1] > (1LL << 24)) {
        err = "tts gguf missing or invalid emb_text.weight";
        return false;
    }
    if (!t_emb_code || t_emb_code->ne.size() != 2) {
        err = "tts gguf missing emb_code.0.weight";
        return false;
    }
    if (!t_head || t_head->ne.size() != 2 ||
        t_head->ne[0] != t_emb_text->ne[0] ||
        t_head->ne[1] <= 1 || t_head->ne[1] > 262144) {
        err = "tts gguf missing or invalid head_code.0.weight";
        return false;
    }
    cfg_local.n_embd = static_cast<int>(t_emb_text->ne[0]);
    cfg_local.text_vocab = static_cast<int>(t_emb_text->ne[1]);
    cfg_local.audio_vocab = static_cast<int>(t_head->ne[1]);
    cfg_local.audio_eos_token_id = cfg_local.audio_vocab - 1;
    if (cfg_local.n_head < 1 || cfg_local.n_head > 256 || (cfg_local.n_embd % cfg_local.n_head) != 0) {
        err = "tts gguf invalid n_embd / n_head (" +
              std::to_string(cfg_local.n_embd) + " / " + std::to_string(cfg_local.n_head) + ")";
        return false;
    }
    cfg_local.head_dim = cfg_local.n_embd / cfg_local.n_head;
    if (cfg_local.head_dim < 2 || cfg_local.head_dim > 128 || (cfg_local.head_dim & 1) != 0) {
        err = "tts gguf head_dim must be even and in [2, 128]";
        return false;
    }

    // Infer n_layers, n_kv_head, and n_ff from actual blk.* tensors when metadata omits them
    if (!has_kv_head) {
        if (const auto* t_k0 = gg.tensor("blk.0.attn_k.weight")) {
            if (t_k0->ne.size() == 2 && t_k0->ne[1] > 0 && t_k0->ne[1] % cfg_local.head_dim == 0) {
                const int64_t inferred_kv = t_k0->ne[1] / cfg_local.head_dim;
                if (inferred_kv < 1 || inferred_kv > cfg_local.n_head) {
                    err = "tts gguf invalid inferred n_kv_head=" + std::to_string(inferred_kv);
                    return false;
                }
                cfg_local.n_kv_head = static_cast<int>(inferred_kv);
            }
        }
    }
    if (cfg_local.n_kv_head < 1 || cfg_local.n_kv_head > cfg_local.n_head || (cfg_local.n_head % cfg_local.n_kv_head) != 0) {
        err = "tts gguf invalid n_kv_head=" + std::to_string(cfg_local.n_kv_head) +
              " for n_head=" + std::to_string(cfg_local.n_head);
        return false;
    }
    if (const auto* t_g0 = gg.tensor("blk.0.ffn_gate.weight")) {
        if (t_g0->ne.size() != 2 || t_g0->ne[1] < 1 || t_g0->ne[1] > 65536) {
            err = "tts gguf invalid blk.0.ffn_gate.weight shape";
            return false;
        }
        cfg_local.n_ff = static_cast<int>(t_g0->ne[1]);
    }
    if (cfg_local.n_ff < 1 || cfg_local.n_ff > 65536) {
        err = "tts gguf invalid n_ff=" + std::to_string(cfg_local.n_ff);
        return false;
    }
    if (!has_layers) {
        int counted = 0;
        while (counted < 129 && gg.tensor("blk." + std::to_string(counted) + ".attn_norm.weight") != nullptr) {
            ++counted;
        }
        if (counted > 0) cfg_local.n_layers = counted;
    }
    if (cfg_local.n_layers < 1 || cfg_local.n_layers > 128) {
        err = "tts gguf invalid n_layers=" + std::to_string(cfg_local.n_layers);
        return false;
    }
    if (cfg_local.n_ctx < 1 || cfg_local.n_ctx > 65536) {
        err = "tts gguf invalid n_ctx=" + std::to_string(cfg_local.n_ctx);
        return false;
    }

    if (cfg_local.audio_bos_token_id >= cfg_local.text_vocab) {
        err = "tts gguf text_vocab (" + std::to_string(cfg_local.text_vocab) + ") smaller than audio_bos_token_id";
        return false;
    }
    if (has_text_eos && cfg_local.text_eos_token_id >= cfg_local.text_vocab) {
        err = "tts gguf text_vocab (" + std::to_string(cfg_local.text_vocab) + ") smaller than text_eos_token_id";
        return false;
    }

    // Load semantic projector (prefer separate projector GGUF, fallback to projector_semantic.* in tts GGUF)
    strata_vit::Gguf proj_gg_holder;
    const strata_vit::Gguf* proj_gg = &gg;
    if (!projector_gguf_path.empty()) {
        if (!proj_gg_holder.open(projector_gguf_path, err)) return false;
        proj_gg = &proj_gg_holder;
    }
    const auto* t_p1_w = find_tensor_any(*proj_gg, {
        "linear1.weight", "projector.linear1.weight", "projector_semantic.linear1.weight",
        "semantic_projector.linear1.weight", "llm_to_tts.linear1.weight", "0.weight"});
    const auto* t_p1_b = find_tensor_any(*proj_gg, {
        "linear1.bias", "projector.linear1.bias", "projector_semantic.linear1.bias",
        "semantic_projector.linear1.bias", "llm_to_tts.linear1.bias", "0.bias"});
    const auto* t_p2_w = find_tensor_any(*proj_gg, {
        "linear2.weight", "projector.linear2.weight", "projector_semantic.linear2.weight",
        "semantic_projector.linear2.weight", "llm_to_tts.linear2.weight", "2.weight"});
    const auto* t_p2_b = find_tensor_any(*proj_gg, {
        "linear2.bias", "projector.linear2.bias", "projector_semantic.linear2.bias",
        "semantic_projector.linear2.bias", "llm_to_tts.linear2.bias", "2.bias"});
    if (!t_p1_w || t_p1_w->ne.size() != 2 || !t_p2_w || t_p2_w->ne.size() != 2 ||
        t_p1_w->ne[0] < 1 || t_p1_w->ne[0] > 16384 ||
        t_p1_w->ne[1] < 1 || t_p1_w->ne[1] > 65536) {
        err = "projector gguf missing or invalid linear1.weight / linear2.weight (sample tensors: " +
              sample_tensor_names(*proj_gg) + ")";
        return false;
    }
    cfg_local.llm_hidden_dim = static_cast<int>(t_p1_w->ne[0]);
    cfg_local.proj_hidden_dim = static_cast<int>(t_p1_w->ne[1]);
    if (t_p2_w->ne[0] != cfg_local.proj_hidden_dim || t_p2_w->ne[1] != cfg_local.n_embd) {
        err = "projector linear2.weight shape does not match TTS n_embd";
        return false;
    }
    cfg = cfg_local;
    emb_text_info = t_emb_text;
    init_rope_table();

    if (!read_mat_f32(*proj_gg, t_p1_w, cfg.llm_hidden_dim, cfg.proj_hidden_dim, "projector.linear1.weight", proj_w1, err)) return false;
    if (!read_vec_f32(*proj_gg, t_p1_b, cfg.proj_hidden_dim, "projector.linear1.bias", proj_b1, err)) return false;
    if (!read_mat_f32(*proj_gg, t_p2_w, cfg.proj_hidden_dim, cfg.n_embd, "projector.linear2.weight", proj_w2, err)) return false;
    if (!read_vec_f32(*proj_gg, t_p2_b, cfg.n_embd, "projector.linear2.bias", proj_b2, err)) return false;

    if (t_emb_code->ne[0] != cfg.n_embd || t_emb_code->ne[1] < cfg.audio_vocab) {
        err = "tts gguf emb_code.0.weight shape mismatch";
        return false;
    }
    if (!read_mat_f16_raw(gg, t_emb_code, cfg.n_embd, static_cast<int>(t_emb_code->ne[1]),
                          "emb_code.0.weight", emb_code_f16, err)) {
        return false;
    }

    const int kv_dim = cfg.n_kv_head * cfg.head_dim;

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
    if (backend == TtsBackend::Metal || backend == TtsBackend::Cuda) {
        std::vector<uint8_t> f16_arena;
        std::vector<uint8_t> f32_arena;
        TtsPackedLayout layout;
        if (!pack_tts_gguf_arenas(gg, cfg, rope_inv_freq, t_out_norm, t_head,
                                  f16_arena, f32_arena, layout, err)) {
            return false;
        }
#if defined(__APPLE__) && defined(__OBJC__)
        if (backend == TtsBackend::Metal) {
            if (!init_metal_pipelines(err)) return false;
            apply_packed_layout_metal(layout);
            if (!bind_metal_weights(f16_arena, f32_arena, err)) return false;
            use_metal = true;
            loaded = true;
            return true;
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (backend == TtsBackend::Cuda) {
            cuda = tts_llama_cuda_create(cfg, f16_arena, f32_arena, to_cuda_layout(layout), err);
            if (!cuda) return false;
            use_cuda = true;
            loaded = true;
            return true;
        }
#endif
    }
#endif

    // CPU backend
    cpu_layers.resize(static_cast<size_t>(cfg.n_layers));
    const size_t kv_nelem = static_cast<size_t>(cfg.n_kv_head) * cfg.n_ctx * cfg.head_dim;
    for (int l = 0; l < cfg.n_layers; ++l) {
        TtsCpuLayer& L = cpu_layers[static_cast<size_t>(l)];
        const std::string lp = "blk." + std::to_string(l) + ".";
        if (!read_vec_f32(gg, gg.tensor(lp + "attn_norm.weight"), cfg.n_embd, lp + "attn_norm.weight", L.attn_norm, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "attn_q.weight"), cfg.n_embd, cfg.n_embd, lp + "attn_q.weight", L.q_w, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "attn_k.weight"), cfg.n_embd, kv_dim, lp + "attn_k.weight", L.k_w, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "attn_v.weight"), cfg.n_embd, kv_dim, lp + "attn_v.weight", L.v_w, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "attn_output.weight"), cfg.n_embd, cfg.n_embd, lp + "attn_output.weight", L.o_w, err)) return false;
        if (!read_vec_f32(gg, gg.tensor(lp + "ffn_norm.weight"), cfg.n_embd, lp + "ffn_norm.weight", L.ffn_norm, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "ffn_gate.weight"), cfg.n_embd, cfg.n_ff, lp + "ffn_gate.weight", L.gate_w, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "ffn_up.weight"), cfg.n_embd, cfg.n_ff, lp + "ffn_up.weight", L.up_w, err)) return false;
        if (!read_mat_f32(gg, gg.tensor(lp + "ffn_down.weight"), cfg.n_ff, cfg.n_embd, lp + "ffn_down.weight", L.down_w, err)) return false;
        L.k_cache.assign(kv_nelem, 0.0f);
        L.v_cache.assign(kv_nelem, 0.0f);
    }
    if (!read_vec_f32(gg, t_out_norm, cfg.n_embd, "output_norm.weight", output_norm, err)) return false;
    if (!read_mat_f32(gg, t_head, cfg.n_embd, cfg.audio_vocab, "head_code.0.weight", head_code_w, err)) return false;

    use_metal = false;
    use_cuda = false;
    loaded = true;
    return true;
}

bool TtsLlama::load_synthetic(const TtsLlamaConfig& cfg_in, bool use_metal, uint64_t seed, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_synthetic(cfg_in, use_metal ? TtsBackend::Metal : TtsBackend::Cpu, seed, err);
}

bool TtsLlama::load_synthetic_cuda(const TtsLlamaConfig& cfg_in, uint64_t seed, std::string& err) {
    impl_.reset(new Impl());
    return impl_->load_from_synthetic(cfg_in, TtsBackend::Cuda, seed, err);
}

bool TtsLlama::Impl::load_from_synthetic(const TtsLlamaConfig& cfg_in,
                                         TtsBackend backend,
                                         uint64_t seed,
                                         std::string& err) {
#if !defined(__APPLE__) || !defined(__OBJC__)
    if (backend == TtsBackend::Metal) {
        err = "TtsLlama: Metal backend is only available on Apple platforms";
        return false;
    }
#endif
#if !defined(STRATA_OMNI_CUDA)
    if (backend == TtsBackend::Cuda) {
        err = "TtsLlama: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
        return false;
    }
#endif

    TtsLlamaConfig cfg_local = cfg_in;
    if (cfg_local.n_embd <= 0 || cfg_local.n_head <= 0 || cfg_local.n_embd % cfg_local.n_head != 0) {
        err = "synthetic tts config: invalid n_embd / n_head";
        return false;
    }
    cfg_local.head_dim = cfg_local.n_embd / cfg_local.n_head;
    cfg_local.audio_eos_token_id = cfg_local.audio_vocab - 1;
    cfg = cfg_local;
    synthetic = true;
    init_rope_table();

    std::mt19937_64 rng_local(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill_f16_mat = [&](std::vector<float>& dst, size_t n, float scale) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = f32_to_f16_ieee(nd(rng_local) * scale);
            dst[i] = strata_vit::gguf_f16_to_f32(h);
        }
    };
    auto fill_vec = [&](std::vector<float>& dst, size_t n, float base, float scale) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = base + nd(rng_local) * scale;
    };

    const float s_d = 1.0f / std::sqrt(static_cast<float>(cfg.n_embd));
    const float s_ff = 1.0f / std::sqrt(static_cast<float>(cfg.n_ff));
    const float s_llm = 1.0f / std::sqrt(static_cast<float>(cfg.llm_hidden_dim));
    const float s_ph = 1.0f / std::sqrt(static_cast<float>(cfg.proj_hidden_dim));
    const int kv_dim = cfg.n_kv_head * cfg.head_dim;

    fill_f16_mat(synth_emb_text, static_cast<size_t>(cfg.text_vocab) * cfg.n_embd, 0.25f);
    {
        std::vector<float> tmp;
        fill_f16_mat(tmp, static_cast<size_t>(cfg.audio_vocab) * cfg.n_embd, 0.25f);
        emb_code_f16.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) emb_code_f16[i] = f32_to_f16_ieee(tmp[i]);
    }
    fill_f16_mat(proj_w1, static_cast<size_t>(cfg.proj_hidden_dim) * cfg.llm_hidden_dim, s_llm);
    fill_vec(proj_b1, static_cast<size_t>(cfg.proj_hidden_dim), 0.0f, 0.05f);
    fill_f16_mat(proj_w2, static_cast<size_t>(cfg.n_embd) * cfg.proj_hidden_dim, s_ph);
    fill_vec(proj_b2, static_cast<size_t>(cfg.n_embd), 0.0f, 0.05f);

    std::vector<TtsCpuLayer> layers(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        TtsCpuLayer& L = layers[static_cast<size_t>(l)];
        fill_vec(L.attn_norm, cfg.n_embd, 1.0f, 0.05f);
        fill_f16_mat(L.q_w, static_cast<size_t>(cfg.n_embd) * cfg.n_embd, s_d);
        fill_f16_mat(L.k_w, static_cast<size_t>(kv_dim) * cfg.n_embd, s_d);
        fill_f16_mat(L.v_w, static_cast<size_t>(kv_dim) * cfg.n_embd, s_d);
        fill_f16_mat(L.o_w, static_cast<size_t>(cfg.n_embd) * cfg.n_embd, s_d);
        fill_vec(L.ffn_norm, cfg.n_embd, 1.0f, 0.05f);
        fill_f16_mat(L.gate_w, static_cast<size_t>(cfg.n_ff) * cfg.n_embd, s_d);
        fill_f16_mat(L.up_w, static_cast<size_t>(cfg.n_ff) * cfg.n_embd, s_d);
        fill_f16_mat(L.down_w, static_cast<size_t>(cfg.n_embd) * cfg.n_ff, s_ff);
    }
    std::vector<float> out_norm, head_w;
    fill_vec(out_norm, cfg.n_embd, 1.0f, 0.05f);
    fill_f16_mat(head_w, static_cast<size_t>(cfg.audio_vocab) * cfg.n_embd, s_d);

#if (defined(__APPLE__) && defined(__OBJC__)) || defined(STRATA_OMNI_CUDA)
    if (backend == TtsBackend::Metal || backend == TtsBackend::Cuda) {
        std::vector<uint8_t> f16_arena;
        std::vector<uint8_t> f32_arena;
        TtsPackedLayout layout;
        pack_tts_synthetic_arenas(cfg, rope_inv_freq, layers, out_norm, head_w,
                                  f16_arena, f32_arena, layout);
#if defined(__APPLE__) && defined(__OBJC__)
        if (backend == TtsBackend::Metal) {
            if (!init_metal_pipelines(err)) return false;
            apply_packed_layout_metal(layout);
            if (!bind_metal_weights(f16_arena, f32_arena, err)) return false;
            use_metal = true;
            loaded = true;
            return true;
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (backend == TtsBackend::Cuda) {
            cuda = tts_llama_cuda_create(cfg, f16_arena, f32_arena, to_cuda_layout(layout), err);
            if (!cuda) return false;
            use_cuda = true;
            loaded = true;
            return true;
        }
#endif
    }
#endif

    cpu_layers = std::move(layers);
    const size_t kv_nelem = static_cast<size_t>(cfg.n_kv_head) * cfg.n_ctx * cfg.head_dim;
    for (auto& L : cpu_layers) {
        L.k_cache.assign(kv_nelem, 0.0f);
        L.v_cache.assign(kv_nelem, 0.0f);
    }
    output_norm = std::move(out_norm);
    head_code_w = std::move(head_w);
    use_metal = false;
    use_cuda = false;
    loaded = true;
    return true;
}

bool TtsLlama::step(const int32_t* tok_ids,
                    const float* llm_hidden,
                    int n_tok,
                    int max_audio_toks,
                    const TtsSampleParams& sample_params,
                    TtsStepResult& result,
                    std::string& err,
                    bool record_logits,
                    bool append_text_eos) {
    result.codes.clear();
    result.hit_eos = false;
    result.step_logits.clear();

    if (!impl_->loaded) {
        err = "TtsLlama is not loaded";
        return false;
    }
    if (n_tok < 0 || (n_tok > 0 && (!tok_ids || !llm_hidden))) {
        err = "TTS step: invalid tok_ids or llm_hidden";
        return false;
    }
    if (max_audio_toks <= 0) {
        err = "TTS step: max_audio_toks must be positive";
        return false;
    }

    const TtsLlamaConfig& cfg = impl_->cfg;
    const int n_cond = n_tok + (append_text_eos ? 2 : 1);  // n_tok merged + optional Text EOS + Audio BOS
    if (n_cond >= cfg.n_ctx) {
        err = "TTS step: condition length (" + std::to_string(n_cond) +
              ") exceeds n_ctx (" + std::to_string(cfg.n_ctx) + ")";
        return false;
    }

    // 1. Condition Merge: emb_text[tok_id] + L2Norm(linear2(ReLU(linear1(llm_hidden))))
    std::vector<float> cond(static_cast<size_t>(n_cond) * cfg.n_embd);
    if (n_tok > 0) {
        std::vector<float> proj_out(static_cast<size_t>(n_tok) * cfg.n_embd);
        tts_project_and_l2norm(llm_hidden, n_tok, cfg.llm_hidden_dim, cfg.proj_hidden_dim, cfg.n_embd,
                               impl_->proj_w1.data(), impl_->proj_b1.data(),
                               impl_->proj_w2.data(), impl_->proj_b2.data(),
                               proj_out.data());
        std::vector<float> emb_row(static_cast<size_t>(cfg.n_embd));
        for (int i = 0; i < n_tok; ++i) {
            if (!impl_->lookup_emb_text(tok_ids[i], emb_row.data(), err)) return false;
            float* dst = cond.data() + static_cast<size_t>(i) * cfg.n_embd;
            const float* pr = proj_out.data() + static_cast<size_t>(i) * cfg.n_embd;
            for (int d = 0; d < cfg.n_embd; ++d) dst[d] = emb_row[d] + pr[d];
        }
    }

    // 2. Append optional Text EOS (token 248101) and Audio BOS (token 248100)
    int tail_slot = n_tok;
    if (append_text_eos) {
        if (!impl_->lookup_emb_text(cfg.text_eos_token_id,
                                    cond.data() + static_cast<size_t>(tail_slot) * cfg.n_embd, err)) {
            return false;
        }
        ++tail_slot;
    }
    if (!impl_->lookup_emb_text(cfg.audio_bos_token_id,
                                cond.data() + static_cast<size_t>(tail_slot) * cfg.n_embd, err)) {
        return false;
    }

    // Auto-reset KV cache if appending condition + generated audio tokens would exceed n_ctx (4096)
    if (static_cast<int64_t>(impl_->n_past) + n_cond + max_audio_toks > cfg.n_ctx) {
        reset();
    }
    const int eff_max = std::min(max_audio_toks, cfg.n_ctx - impl_->n_past - n_cond);
    if (eff_max <= 0) {
        err = "TTS step: no KV cache budget remaining";
        return false;
    }

    if (sample_params.has_seed) {
        impl_->rng.seed(sample_params.seed);
    }

    // 3. Prefill condition sequence -> first S3 logits
    std::vector<float> logits(static_cast<size_t>(cfg.audio_vocab));
    auto run_forward = [&](const float* x_in, int M, bool want_logits) -> bool {
#if defined(__APPLE__) && defined(__OBJC__)
        if (impl_->use_metal) {
            return impl_->forward_metal(x_in, M, want_logits, want_logits ? logits.data() : nullptr, err);
        }
#endif
#if defined(STRATA_OMNI_CUDA)
        if (impl_->use_cuda) {
            if (!tts_llama_cuda_forward(impl_->cuda, x_in, M, impl_->n_past, want_logits,
                                        want_logits ? logits.data() : nullptr, err)) {
                return false;
            }
            impl_->n_past += M;
            return true;
        }
#endif
        impl_->forward_cpu(x_in, M, want_logits, want_logits ? logits.data() : nullptr);
        return true;
    };

    if (!run_forward(cond.data(), n_cond, true)) return false;

    // 4. Autoregressive S3 audio code generation loop
    std::vector<float> code_emb(static_cast<size_t>(cfg.n_embd));
    result.codes.reserve(static_cast<size_t>(eff_max));
    if (record_logits) result.step_logits.reserve(static_cast<size_t>(eff_max));

    for (int t = 0; t < eff_max; ++t) {
        if (record_logits) result.step_logits.push_back(logits);
        const int32_t code = tts_sample_logits(logits.data(), cfg.audio_vocab, sample_params,
                                               impl_->rep_history, impl_->rng);
        if (code == cfg.audio_eos_token_id) {
            result.hit_eos = true;
            break;
        }
        result.codes.push_back(code);
        impl_->rep_history.push_back(code);

        // Feed generated S3 code back into 20L Llama KV cache (also commits final token for streaming)
        if (impl_->n_past < cfg.n_ctx) {
            impl_->lookup_emb_code(code, code_emb.data());
            const bool need_next_logits = (t + 1 < eff_max);
            if (!run_forward(code_emb.data(), 1, need_next_logits)) return false;
        }
    }
    return true;
}

}  // namespace strata_omni
