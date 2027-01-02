// tools/vision/own/vit_sycl.cpp - the VitGpu class (vit_gpu.h) on an Intel GPU: SYCL kernels and oneMKL products (own-stack phase 3, OWN-3V part B).
//
// A line-for-line counterpart of vit_gpu.cu (CUDA / HIP): the same host flow, weights as stored (BF16 / F16; F32 matrices become BF16, Q8_0 becomes F16), the same
// row chunking, the same 16-bit types (F16 q, k, v with 1/sqrt(head size) in q, F16 scores turned into F16 probabilities in place, float32 residual stream,
// 16-bit product inputs with float32 results) and the same diagnostics (STRATA_VIT_REF_ROUND, STRATA_VIT_ROWS, STRATA_VIT_SCORES, STRATA_VIT_PROF).
// Two differences, both forced by oneMKL on the Arc (RESULTS-OWN-3V.md 11):
//   - the P*V product writes the attention context head by head, ctx[h][token][j] (oneMKL refuses batched outputs that interleave), and the o-projection's
//     cast reads it back into the token-major 16-bit input (the same numbers);
//   - the score chunk is larger than on CUDA (oneMKL's batched products with an inner size of 72 are slow on small chunks), sized so the reader's device memory
//     stays at or below mtmd-SYCL's.
// No atomics: every reduction is a work-group reduction of a fixed work-group size, and oneMKL gave one result in eight launches on every shape used here.
#include "vit_gpu.h"

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata_vit {

namespace {

namespace blas = oneapi::mkl::blas::column_major;
using oneapi::mkl::transpose;
using half = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

enum Kind { K_F32 = 0, K_F16 = 1, K_BF16 = 2 };   // the 16-bit kind a product's input takes (its weight's)

struct DevW {            // a weight matrix [rows = out][cols = in] on the device
    void* p = nullptr;
    Kind kind = K_BF16;
    int rows = 0, cols = 0;
    bool is_q8 = false;
};

struct DevLayer {
    float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr, *qkv_b = nullptr, *o_b = nullptr, *up_b = nullptr, *down_b = nullptr;
    DevW qkv, o, up, down;
};

inline uint16_t f_to_bf16(float f) {          // round to nearest even
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint16_t f_to_f16bits(float f) { return sycl::bit_cast<uint16_t>(half(f)); }
inline float f16bits_to_f(uint16_t u) { return (float) sycl::bit_cast<half>(u); }

inline void store_kind(void* out, size_t i, float v, int kind) {
    if (kind == K_F32) ((float*) out)[i] = v;
    else if (kind == K_F16) ((uint16_t*) out)[i] = f_to_f16bits(v);
    else ((uint16_t*) out)[i] = f_to_bf16(v);
}

constexpr int kSoftmaxThreads = 256, kSoftmaxPer = 64;

uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint16_t host_f32_to_f16(float f) {
    const half h(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// ---- kernels (the CUDA kernels of vit_gpu.cu; one work-group of `T` items per row unless said otherwise) ----

// x[t] += patch bias + the position table resized (bilinear, align corners) to the token's grid position
void k_patch_post(sycl::queue& q, float* x, const float* bias, const float* pos, int G, int pw, int ph, int nbx, int D, int N) {
    q.parallel_for(sycl::nd_range<1>((size_t) N * 256, 256), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_group(0), b = t / 4, r = t % 4;
        const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
        float sfx = (float) pw / G, sfy = (float) ph / G;
        if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
        if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
        const float fy = (float) ty / sfy, fx = (float) tx / sfx;
        int y0 = (int) sycl::floor(fy), x0 = (int) sycl::floor(fx), y1 = y0 + 1, x1 = x0 + 1;
        y0 = sycl::max(0, sycl::min(y0, G - 1)); y1 = sycl::max(0, sycl::min(y1, G - 1));
        x0 = sycl::max(0, sycl::min(x0, G - 1)); x1 = sycl::max(0, sycl::min(x1, G - 1));
        const float dy = sycl::fmax(0.0f, sycl::fmin(fy - (float) y0, 1.0f)), dx = sycl::fmax(0.0f, sycl::fmin(fx - (float) x0, 1.0f));
        const float* a = pos + ((size_t) y0 * G + x0) * D;
        const float* bb = pos + ((size_t) y0 * G + x1) * D;
        const float* c = pos + ((size_t) y1 * G + x0) * D;
        const float* d = pos + ((size_t) y1 * G + x1) * D;
        float* xr = x + (size_t) t * D;
        for (int i = (int) it.get_local_id(0); i < D; i += 256)
            xr[i] += bias[i] + (a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy);
    });
}

// out = LayerNorm(x) * w + b, into `kind`; rows rows of D
void k_layernorm(sycl::queue& q, const float* x, const float* w, const float* b, float eps, int D, void* out, int kind, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const float* xr = x + row * D;
        float s = 0.0f;
        for (int i = lid; i < D; i += 256) s += xr[i];
        const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) D;
        float v = 0.0f;
        for (int i = lid; i < D; i += 256) { const float d = xr[i] - mean; v += d * d; }
        const float scale = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) / (float) D + eps);
        for (int i = lid; i < D; i += 256) store_kind(out, row * D + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
    });
}

// y [rows][3D] (the fused qkv product of the tokens row0 ..) + bias -> q, k (rotary applied), v, each [N][D] in F16
void k_qkv_rope(sycl::queue& q, const float* y, const float* bias, int row0, int nbx, int heads, int hd, float theta_scale, float qscale, uint16_t* qo, uint16_t* ko,
                uint16_t* vo, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int t = row0 + (int) it.get_group(0), D = heads * hd, half_ = hd / 2, quarter = hd / 4;
        const int b = t / 4, r = t % 4;
        const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
        const float* yr = y + it.get_group(0) * 3 * (size_t) D;
        const int lid = (int) it.get_local_id(0);
        for (int i = lid; i < 2 * heads * half_; i += 256) {
            const int part = i / (heads * half_), rem = i % (heads * half_), h = rem / half_, j = rem % half_;
            const int base = part * D + h * hd;
            const float a = yr[base + j] + bias[base + j], c = yr[base + j + half_] + bias[base + j + half_];
            const float freq = sycl::pow(theta_scale, (float) (j % quarter));
            const float ang = (float) (j < quarter ? ty : tx) * freq;
            const float sn = sycl::sin(ang), cs = sycl::cos(ang);
            uint16_t* dst = (part == 0 ? qo : ko) + (size_t) t * D + h * hd;
            const float sc = part == 0 ? qscale : 1.0f;
            dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
            dst[j + half_] = f_to_f16bits((a * sn + c * cs) * sc);
        }
        for (int e = lid; e < D; e += 256) vo[(size_t) t * D + e] = f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
    });
}

// In place: rows of n F16 scores become F16 probabilities.  T items and PER scores per item (T * PER >= n), the row held in registers.
template <int T, int PER>
void k_softmax_rows(sycl::queue& q, uint16_t* S, int n, int ld, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * T, T), [=](sycl::nd_item<1> it) {
        uint16_t* s = S + it.get_group(0) * (size_t) ld;
        const int lid = (int) it.get_local_id(0);
        float v[PER];
        float m = -FLT_MAX;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int j = lid + k * T;
            v[k] = j < n ? f16bits_to_f(s[j]) : -FLT_MAX;
            m = sycl::fmax(m, v[k]);
        }
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int j = lid + k * T;
            v[k] = j < n ? sycl::exp(v[k] - m) : 0.0f;
            sum += v[k];
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sum;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int j = lid + k * T;
            if (j < n) s[j] = f_to_f16bits(v[k] * inv);
        }
    });
}

void softmax_rows(sycl::queue& q, uint16_t* S, int n, int ld, int rows) {
    if (n <= 128) k_softmax_rows<64, 2>(q, S, n, ld, rows);
    else if (n <= 512) k_softmax_rows<64, 8>(q, S, n, ld, rows);
    else if (n <= 1024) k_softmax_rows<128, 8>(q, S, n, ld, rows);
    else if (n <= 4096) k_softmax_rows<256, 16>(q, S, n, ld, rows);
    else k_softmax_rows<256, 64>(q, S, n, ld, rows);
}

// a row too long for registers (more than 16,384 patches): three passes over the row in memory
void k_softmax_rows_long(sycl::queue& q, uint16_t* S, int n, int ld, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * kSoftmaxThreads, kSoftmaxThreads), [=](sycl::nd_item<1> it) {
        uint16_t* s = S + it.get_group(0) * (size_t) ld;
        const int lid = (int) it.get_local_id(0);
        float m = -FLT_MAX;
        for (int j = lid; j < n; j += kSoftmaxThreads) m = sycl::fmax(m, f16bits_to_f(s[j]));
        m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
        float sum = 0.0f;
        for (int j = lid; j < n; j += kSoftmaxThreads) sum += sycl::exp(f16bits_to_f(s[j]) - m);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sum;
        for (int j = lid; j < n; j += kSoftmaxThreads) s[j] = f_to_f16bits(sycl::exp(f16bits_to_f(s[j]) - m) * inv);
    });
}

size_t grid_for(size_t n) { return std::min<size_t>((n + 255) / 256, 65535) * 256; }

// y[i] rounded to the 16-bit kind and back (STRATA_VIT_REF_ROUND)
void k_round(sycl::queue& q, float* y, size_t n, int kind) {
    const size_t g = grid_for(n);
    q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) {
        for (size_t i = it.get_global_id(0); i < n; i += g) {
            const float v = y[i];
            y[i] = kind == K_F16 ? (float) half(v) : sycl::bit_cast<float>((uint32_t) f_to_bf16(v) << 16);
        }
    });
}

// the head-major attention context ctx[h][token][j] (N tokens) of rows r0 .. r0 + rows to the token-major 16-bit input out[r][h * hd + j]
void k_cast_ctx(sycl::queue& q, const float* ctx, int N, int heads, int hd, int r0, int rows, void* out, int kind) {
    const int D = heads * hd;
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int r = (int) it.get_group(0);
        for (int e = (int) it.get_local_id(0); e < D; e += 256) {
            const int h = e / hd, j = e % hd;
            store_kind(out, (size_t) r * D + e, ctx[((size_t) h * N + (size_t) (r0 + r)) * hd + j], kind);
        }
    });
}

// x[r] += y[r] + bias
void k_add_bias_res(sycl::queue& q, float* x, const float* y, const float* bias, int D, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t base = it.get_group(0) * (size_t) D;
        for (int i = (int) it.get_local_id(0); i < D; i += 256) x[base + i] += y[base + i] + bias[i];
    });
}

// out = gelu_tanh(y + bias) into `kind`
void k_bias_gelu_cast(sycl::queue& q, const float* y, const float* bias, int n, void* out, int kind, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t base = it.get_group(0) * (size_t) n;
        for (int i = (int) it.get_local_id(0); i < n; i += 256) {
            const float x = y[base + i] + bias[i];
            const float g = 0.5f * x * (1.0f + sycl::tanh(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
            store_kind(out, base + i, g, kind);
        }
    });
}

// y[r] += bias
void k_add_bias(sycl::queue& q, float* y, const float* bias, int n, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t base = it.get_group(0) * (size_t) n;
        for (int i = (int) it.get_local_id(0); i < n; i += 256) y[base + i] += bias[i];
    });
}

// Q8_0 block (34 bytes: IEEE fp16 scale d + 32 int8_t qs) -> 32 F16 values.
void k_dequant_q8_0_f16(sycl::queue& q, const uint8_t* src, uint16_t* dst, size_t n_blocks) {
    const size_t total = n_blocks * 32;
    if (total == 0) return;
    const size_t g = grid_for(total);
    q.parallel_for(sycl::nd_range<1>(g, 256), [=](sycl::nd_item<1> it) {
        for (size_t idx = it.get_global_id(0); idx < total; idx += g) {
            const size_t blk = idx >> 5;
            const int lane = (int) (idx & 31);
            const uint8_t* p = src + blk * 34;
            const uint16_t d_bits = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
            const float d = f16bits_to_f(d_bits);
            const int8_t qv = (int8_t) p[2 + lane];
            dst[idx] = f_to_f16bits(d * (float) qv);
        }
    });
}

// ---- Meta Muse Glimmer 1.5 / 1.0 kernels ----

void k_muse_pos(sycl::queue& q, float* x, const float* pos, int G, int pw, int ph, int swap_pos_wh, int D, int N) {
    q.parallel_for(sycl::nd_range<1>((size_t) N * 256, 256), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_group(0);
        const int lid = (int) it.get_local_id(0);
        const int pos_w = swap_pos_wh ? ph : pw;
        const int pos_h = swap_pos_wh ? pw : ph;
        float* xr = x + (size_t) t * D;
        if (pos_w == G && pos_h == G) {
            for (int i = lid; i < D; i += 256) xr[i] += pos[(size_t) t * D + i];
            return;
        }
        const int i0 = t % pos_w, i1 = t / pos_w;
        const float sf0 = (float) pos_w / (float) G, sf1 = (float) pos_h / (float) G;
        const float y = ((float) i1 + 0.5f) / sf1 - 0.5f, xx = ((float) i0 + 0.5f) / sf0 - 0.5f;
        int y0 = (int) sycl::floor(y), x0 = (int) sycl::floor(xx), y1 = y0 + 1, x1 = x0 + 1;
        y0 = sycl::max(0, sycl::min(y0, G - 1)); y1 = sycl::max(0, sycl::min(y1, G - 1));
        x0 = sycl::max(0, sycl::min(x0, G - 1)); x1 = sycl::max(0, sycl::min(x1, G - 1));
        const float dy = sycl::fmax(0.0f, sycl::fmin(y - (float) y0, 1.0f));
        const float dx = sycl::fmax(0.0f, sycl::fmin(xx - (float) x0, 1.0f));
        const float* a = pos + ((size_t) y0 * G + x0) * D;
        const float* bb = pos + ((size_t) y0 * G + x1) * D;
        const float* c = pos + ((size_t) y1 * G + x0) * D;
        const float* d = pos + ((size_t) y1 * G + x1) * D;
        for (int i = lid; i < D; i += 256)
            xr[i] += a[i] * (1.0f - dx) * (1.0f - dy) + bb[i] * dx * (1.0f - dy) + c[i] * (1.0f - dx) * dy + d[i] * dx * dy;
    });
}

void k_muse_gather_rows(sycl::queue& q, const float* src, const int32_t* perm, int D, float* dst, int N) {
    q.parallel_for(sycl::nd_range<1>((size_t) N * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0);
        const size_t srow = (size_t) perm[row];
        const float* sr = src + srow * (size_t) D;
        float* dr = dst + row * (size_t) D;
        for (int i = (int) it.get_local_id(0); i < D; i += 256) dr[i] = sr[i];
    });
}

void k_muse_qkv(sycl::queue& q, const float* y, const float* bias, const int32_t* pos_w, const int32_t* pos_h,
                int row0, int heads, int hd, float theta_scale, float qscale,
                uint16_t* qo, uint16_t* ko, uint16_t* vo, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int gr = (int) it.get_group(0);
        const int t = row0 + gr, D = heads * hd, half_ = hd / 2;
        const int px = pos_w[t], py = pos_h[t];
        const float* yr = y + (size_t) gr * 3 * (size_t) D;
        const size_t out = (size_t) t * (size_t) D;
        const int lid = (int) it.get_local_id(0);
        for (int i = lid; i < D; i += 256) {
            const int j = i % hd, part = j / half_, jj = j % half_, pair = jj >> 1, e0 = i - (jj & 1);
            const float f = sycl::pow(theta_scale, (float) pair);
            const float ang = (float) (part ? py : px) * f;
            const float c = sycl::cos(ang), s = sycl::sin(ang);
            const float q0 = yr[e0] + bias[e0], q1 = yr[e0 + 1] + bias[e0 + 1];
            const float k0 = yr[D + e0] + bias[D + e0], k1 = yr[D + e0 + 1] + bias[D + e0 + 1];
            const float qv = (jj & 1) ? q0 * s + q1 * c : q0 * c - q1 * s;
            const float kv = (jj & 1) ? k0 * s + k1 * c : k0 * c - k1 * s;
            qo[out + i] = f_to_f16bits(qv * qscale);
            ko[out + i] = f_to_f16bits(kv);
            vo[out + i] = f_to_f16bits(yr[2 * D + i] + bias[2 * D + i]);
        }
    });
}

void k_bias_gelu_erf_cast(sycl::queue& q, const float* y, const float* bias, int n, void* out, int kind, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t base = it.get_group(0) * (size_t) n;
        for (int i = (int) it.get_local_id(0); i < n; i += 256) {
            const float x = y[base + i] + bias[i];
            const float g = 0.5f * x * (1.0f + sycl::erf(x * 0.70710678118654752f));
            store_kind(out, base + i, g, kind);
        }
    });
}

void k_gelu_erf_cast(sycl::queue& q, const float* y, int n, void* out, int kind, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t base = it.get_group(0) * (size_t) n;
        for (int i = (int) it.get_local_id(0); i < n; i += 256) {
            const float x = y[base + i];
            const float g = 0.5f * x * (1.0f + sycl::erf(x * 0.70710678118654752f));
            store_kind(out, base + i, g, kind);
        }
    });
}

void k_muse_pixel_shuffle(sycl::queue& q, const float* x, int pw, int K, int D, int r0, void* out, int kind, int rows) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int ox = pw / K, gr = (int) it.get_group(0), m = r0 + gr;
        const int oy_i = m / ox, ox_i = m % ox;
        const int K2 = K * K, Kin = D * K2;
        const size_t dstbase = (size_t) gr * (size_t) Kin;
        for (int e = (int) it.get_local_id(0); e < Kin; e += 256) {
            const int c = e / K2, s = e % K2, ry = s / K, rx = s % K;
            const int p = (oy_i * K + ry) * pw + (ox_i * K + rx);
            store_kind(out, dstbase + (size_t) e, x[(size_t) p * (size_t) D + (size_t) c], kind);
        }
    });
}

// the GPU this reader uses: the Level Zero (else any) GPU with the most memory; ONEAPI_DEVICE_SELECTOR filters the list
bool pick_gpu(sycl::device& out, std::string& why) {
    try {
        std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.empty()) { why = "no GPU found"; return false; }
        auto score = [](const sycl::device& d) {
            const bool l0 = d.get_backend() == sycl::backend::ext_oneapi_level_zero;
            return std::make_pair(l0 ? 1 : 0, (unsigned long long) d.get_info<sycl::info::device::global_mem_size>());
        };
        out = *std::max_element(gpus.begin(), gpus.end(), [&](const sycl::device& a, const sycl::device& b) { return score(a) < score(b); });
        if (!out.has(sycl::aspect::fp16)) { why = "the GPU has no 16-bit float support"; return false; }
        return true;
    } catch (const sycl::exception& e) {
        why = std::string("no GPU runtime: ") + e.what();
        return false;
    }
}

}  // namespace

struct VitGpuImpl {
    VitGeometry g;
    sycl::queue q;
    std::string async_err;              // the first asynchronous error the queue reported
    std::vector<void*> allocs;          // every device allocation (weights and work buffers), freed in the destructor
    size_t bytes = 0, work_bytes = 0;
    size_t n_weight_allocs = 0;

    float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr, *pre_w = nullptr, *pre_b = nullptr,
          *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
    DevW mm0, mm1, mm2;
    std::vector<DevLayer> layers;
    bool q8_expand = false;           // STRATA_VIT_Q8_EXPAND=1: opt out of compact Q8_0 weight storage
    uint16_t* d_q8_f16 = nullptr;     // shared F16 dequant scratch for compact Q8_0 weight matrices
    size_t q8_scratch_elems = 0;

    int cap_patches = 0;
    float *d_x = nullptr, *d_ctx = nullptr, *d_y = nullptr, *d_out = nullptr;   // as vit_gpu.cu; d_ctx holds the context HEAD-MAJOR [H][N][HD]
    uint16_t *d_a = nullptr, *d_f16 = nullptr;
    uint16_t *d_q16 = nullptr, *d_k16 = nullptr, *d_v16 = nullptr;
    uint16_t* d_S = nullptr;
    int32_t *d_perm = nullptr, *d_inv_perm = nullptr, *d_pos_w = nullptr, *d_pos_h = nullptr;
    size_t sp_elems = 0;
    int kRows = 512;
    // scores per attention chunk: 32M elements = 64 MB of F16 (CUDA: 8M).  oneMKL's batched products with an inner size of 72 need wide chunks to be fast
    // on the Arc (RESULTS-OWN-3V.md 11.1); 64 MB keeps the reader at or below mtmd-SYCL's memory at 1,024 tokens.  STRATA_VIT_SCORES (M elements) overrides.
    size_t kScoreElems = (size_t) 32 << 20;
    size_t kScoreElemsLarge = (size_t) 256 << 20;   // above 16,384 patches: 256M scores (512 MB); A750, 16,384 tokens: 147.9 s at the 64-query floor, 118.3 s with 256M, 117.0 s with 512M
    bool scores_env = false;                        // STRATA_VIT_SCORES given: one size for every picture
    bool round_out = false;

    ~VitGpuImpl() {
        try {
            q.wait();
        } catch (...) {
        }
        for (void* p : allocs) sycl::free(p, q);
    }
    template <class T> bool alloc(T*& p, size_t n, std::string& err, bool weight) {
        void* m = nullptr;
        try {
            m = sycl::malloc_device(n * sizeof(T), q);
        } catch (const sycl::exception& e) {
            err = std::string("GPU memory: ") + e.what();
            return false;
        }
        if (!m) { err = "GPU memory: out of device memory"; return false; }
        p = (T*) m;
        allocs.push_back(m);
        bytes += n * sizeof(T);
        if (!weight) work_bytes += n * sizeof(T);
        return true;
    }
    bool upload_f32(float*& dst, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
        std::vector<float> h;
        for (const std::string& name : names) {
            const GgufTensorInfo* t = gg.tensor(name);
            if (!t) { err = "the mmproj file lacks the tensor " + name; return false; }
            const size_t at = h.size();
            h.resize(at + (size_t) t->nelem());
            if (!gg.read_f32(*t, h.data() + at, err)) return false;
        }
        if (!alloc(dst, h.size(), err, true)) return false;
        q.memcpy(dst, h.data(), h.size() * 4).wait();
        return true;
    }
    bool upload_f32(float*& dst, const Gguf& gg, const std::string& name, std::string& err) {
        return upload_f32(dst, gg, std::vector<std::string>{name}, err);
    }
    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
        if (names.empty()) { err = "no matrix tensor names given"; return false; }
        std::vector<const GgufTensorInfo*> ts;
        bool all_f16 = true;
        bool all_bf16 = true;
        bool all_q8_0 = true;
        bool wide = false;
        for (const std::string& nm : names) {
            const GgufTensorInfo* t = gg.tensor(nm);
            if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + nm; return false; }
            if (!ts.empty() && t->ne[0] != ts[0]->ne[0]) { err = "the matrices " + names[0] + " and " + nm + " differ in width"; return false; }
            all_f16 = all_f16 && t->type == GT_F16 && t->nbytes == (uint64_t) t->nelem() * 2ULL;
            all_bf16 = all_bf16 && t->type == GT_BF16 && t->nbytes == (uint64_t) t->nelem() * 2ULL;
            all_q8_0 = all_q8_0 && t->type == GT_Q8_0 && (t->nelem() % 32 == 0) &&
                       t->nbytes == (uint64_t) (t->nelem() / 32) * 34ULL;
            wide = wide || t->type == GT_F32 || t->type == GT_BF16;
            ts.push_back(t);
        }
        w.cols = (int) ts[0]->ne[0];
        w.rows = 0;
        w.is_q8 = false;
        size_t n = 0;
        for (const GgufTensorInfo* t : ts) { w.rows += (int) t->ne[1]; n += (size_t) t->nelem(); }
        if (all_q8_0 && !q8_expand && (w.cols % 32 == 0)) {
            w.kind = K_F16;
            w.is_q8 = true;
            if (n > q8_scratch_elems) q8_scratch_elems = n;
            size_t total_q8_bytes = 0;
            for (const GgufTensorInfo* t : ts) total_q8_bytes += (size_t) t->nbytes;
            std::vector<uint8_t> raw(total_q8_bytes);
            size_t at = 0;
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                at += (size_t) t->nbytes;
            }
            uint8_t* dev = nullptr;
            if (!alloc(dev, total_q8_bytes, err, true)) return false;
            w.p = dev;
            q.memcpy(w.p, raw.data(), total_q8_bytes).wait();
            return true;
        }
        std::vector<unsigned char> raw(n * 2);
        if (all_f16 || all_bf16) {                             // as stored
            size_t at = 0;
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                at += (size_t) t->nelem() * 2;
            }
            w.kind = all_f16 ? K_F16 : K_BF16;
        } else {                                                 // F32 -> BF16, expanded Q8_0 / quantized -> F16 (or BF16 if out of range / mixed wide)
            std::vector<float> f(n);
            size_t at = 0;
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_f32(*t, f.data() + at, err)) return false;
                at += (size_t) t->nelem();
            }
            float most = 0.0f;
            for (float x : f) most = std::max(most, std::fabs(x));
            const bool bf = wide || most > 65504.0f;
            w.kind = bf ? K_BF16 : K_F16;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = bf ? host_f32_to_bf16(f[i]) : host_f32_to_f16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        }
        uint16_t* dev = nullptr;
        if (!alloc(dev, n, err, true)) return false;
        w.p = dev;
        q.memcpy(w.p, raw.data(), n * 2).wait();
        return true;
    }
    bool upload_matrix(DevW& w, const Gguf& gg, const std::string& name, std::string& err) {
        return upload_matrix(w, gg, std::vector<std::string>{name}, err);
    }

    // y[M][w.rows] (float32) = A[M][w.cols] (kind of w) * w^T
    void gemm(const DevW& w, const void* A, int M, float* y) {
        const int m = w.rows, k = w.cols;
        const void* wp = w.p;
        if (w.is_q8) {
            const size_t n = (size_t) m * (size_t) k;
            k_dequant_q8_0_f16(q, (const uint8_t*) w.p, d_q8_f16, n / 32);
            wp = d_q8_f16;
        }
        if (w.kind == K_F32)
            blas::gemm(q, transpose::trans, transpose::nontrans, m, M, k, 1.0f, (const float*) wp, k, (const float*) A, k, 0.0f, y, m);
        else if (w.kind == K_F16)
            blas::gemm(q, transpose::trans, transpose::nontrans, m, M, k, 1.0f, (const half*) wp, k, (const half*) A, k, 0.0f, y, m);
        else
            blas::gemm(q, transpose::trans, transpose::nontrans, m, M, k, 1.0f, (const bf16*) wp, k, (const bf16*) A, k, 0.0f, y, m);
        if (round_out && w.kind != K_F32) k_round(q, y, (size_t) M * w.rows, (int) w.kind);
    }

    void attend_range(int off, int s, int N_total) {
        const int D = g.width, H = g.heads, HD = g.head_dim;
        const int Np = (s + 7) / 8 * 8;
        const int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) s, sp_elems / ((size_t) H * Np)));
        const half* k_base = (const half*) (d_k16 + (size_t) off * D);
        const half* v_base = (const half*) (d_v16 + (size_t) off * D);
        for (int q0 = 0; q0 < s; q0 += QC) {
            const int qc = std::min(QC, s - q0);
            const half* q_base = (const half*) (d_q16 + (size_t) (off + q0) * D);
            blas::gemm_batch(q, transpose::trans, transpose::nontrans, s, qc, HD, half(1.0f), k_base, D, HD, q_base, D, HD,
                             half(0.0f), (half*) d_S, Np, (int64_t) qc * Np, H);
            if (s <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(q, d_S, s, Np, H * qc);
            else k_softmax_rows_long(q, d_S, s, Np, H * qc);
            blas::gemm_batch(q, transpose::nontrans, transpose::nontrans, HD, qc, s, 1.0f, v_base, D, HD, (const half*) d_S, Np,
                             (int64_t) qc * Np, 0.0f, d_ctx + (size_t) (off + q0) * HD, HD, (int64_t) N_total * HD, H);
        }
    }

    bool size_buffers(int patches, std::string& err) {
        if (patches <= cap_patches) return true;
        q.wait();
        for (size_t i = allocs.size(); i > n_weight_allocs; --i) sycl::free(allocs[i - 1], q);
        bytes -= work_bytes;
        work_bytes = 0;
        allocs.resize(n_weight_allocs);
        const size_t N = (size_t) patches, D = (size_t) g.width, F = (size_t) std::max({g.ffn, g.merger_hidden, g.mm1_hidden});
        const size_t K0 = (size_t) 3 * g.patch * g.patch;
        const size_t K2 = (size_t) std::max(1, g.merge * g.merge);
        const size_t M_max = (N + K2 - 1) / K2;
        d_x = d_y = d_ctx = d_out = nullptr;
        d_a = d_f16 = d_q16 = d_k16 = d_v16 = nullptr;
        d_S = nullptr;
        d_perm = d_inv_perm = d_pos_w = d_pos_h = nullptr;
        const size_t Np = (N + 7) / 8 * 8;
        const size_t budget = (N > 16384 && !scores_env) ? kScoreElemsLarge : kScoreElems;
        sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
        const size_t R = std::min<size_t>(N, (size_t) kRows);
        const size_t ctx_elems = std::max({N * D, N * K0, M_max * (size_t) g.out_dim});
        const size_t a_elems = std::max(R * D, (size_t) g.merger_in);
        bool ok = alloc(d_x, N * D, err, false) && alloc(d_ctx, ctx_elems, err, false) && alloc(d_y, R * std::max<size_t>(3 * D, F), err, false) &&
                  alloc(d_a, a_elems, err, false) && alloc(d_f16, R * F, err, false) &&
                  alloc(d_q16, N * D, err, false) && alloc(d_k16, N * D, err, false) && alloc(d_v16, N * D, err, false);
        if (ok && g.muse_glimmer()) {
            ok = alloc(d_perm, N, err, false) && alloc(d_inv_perm, N, err, false) &&
                 alloc(d_pos_w, N, err, false) && alloc(d_pos_h, N, err, false);
        }
        if (ok && !alloc(d_S, sp_elems, err, false)) {
            // no room for the large chunk: the default chunk instead, slower, never an error
            ok = false;
            if (budget != kScoreElems) {
                err.clear();
                sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                ok = alloc(d_S, sp_elems, err, false);
            }
        }
        d_out = d_ctx;
        if (!ok) { cap_patches = 0; return false; }
        cap_patches = patches;
        return true;
    }

    bool load_muse_glimmer(const Gguf& gg, std::string& err) {
        {   // patch embedding: 1 or 2 temporal taps summed for still images, float32, no bias
            const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
            if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
            std::vector<float> w0((size_t) t0->nelem()), w1;
            if (!gg.read_f32(*t0, w0.data(), err)) return false;
            if (g.patch_taps == 2) {
                const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                w1.resize(w0.size());
                if (!t1 || !gg.read_f32(*t1, w1.data(), err)) {
                    if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1";
                    return false;
                }
                for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
            }
            if (!alloc(patch_w, w0.size(), err, true)) return false;
            q.memcpy(patch_w, w0.data(), w0.size() * 4).wait();
        }
        if (!upload_f32(pos, gg, "v.position_embd.weight", err) ||
            !upload_f32(pre_w, gg, "v.pre_ln.weight", err) || !upload_f32(pre_b, gg, "v.pre_ln.bias", err) ||
            !upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err) ||
            !upload_matrix(mm0, gg, "mm.0.weight", err) || !upload_matrix(mm1, gg, "mm.1.weight", err) ||
            !upload_matrix(mm2, gg, "mm.2.weight", err))
            return false;
        layers.assign((size_t) g.layers, DevLayer{});
        for (int il = 0; il < g.layers; ++il) {
            DevLayer& L = layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
                !upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) ||
                !upload_matrix(L.o, gg, p + "attn_out.weight", err) || !upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                !upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                !upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
                return false;
        }
        return true;
    }

    bool encode_muse_glimmer(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
        if (layers.empty()) { err = "the tower is not loaded"; return false; }
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
        if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) {
            err = "the picture size is not a multiple of patch * merge";
            return false;
        }
        if (HD > 128 || HD % 4 != 0) { err = "this tower's heads are not handled by the GPU kernels"; return false; }
        const int pw = img.w / P, ph = img.h / P, N = pw * ph;
        try {
            if (!size_buffers(N, err)) return false;
            auto sync_err = [&](const char* what) {
                q.wait_and_throw();
                if (!async_err.empty()) { err = std::string(what) + ": " + async_err; async_err.clear(); return false; }
                return true;
            };
            const MuseWindowPlan plan = muse_glimmer_window_plan(pw, ph, G);
            q.memcpy(d_pos_w, plan.pos_w.data(), (size_t) N * sizeof(int32_t)).wait();
            q.memcpy(d_pos_h, plan.pos_h.data(), (size_t) N * sizeof(int32_t)).wait();
            if (!plan.identity) {
                q.memcpy(d_perm, plan.sp_perm.data(), (size_t) N * sizeof(int32_t)).wait();
                q.memcpy(d_inv_perm, plan.inv_perm.data(), (size_t) N * sizeof(int32_t)).wait();
            }

            const int K0 = 3 * P * P;
            {   // raster-order patch matrix [N][K0], channel-major per patch
                std::vector<float> pm((size_t) N * K0);
                const size_t plane = (size_t) img.w * img.h;
                for (int t = 0; t < N; ++t) {
                    const int py = t / pw, px = t % pw;
                    float* a = &pm[(size_t) t * K0];
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            std::memcpy(a + (size_t) c * P * P + (size_t) ky * P,
                                        &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P],
                                        (size_t) P * sizeof(float));
                }
                q.memcpy(d_ctx, pm.data(), pm.size() * 4).wait();
            }
            DevW pw_w;
            pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
            gemm(pw_w, d_ctx, N, d_x);
            k_muse_pos(q, d_x, pos, G, pw, ph, g.muse_swap_pos_wh ? 1 : 0, D, N);
            if (plan.identity) {
                k_layernorm(q, d_x, pre_w, pre_b, g.eps, D, d_x, (int) K_F32, N);
            } else {
                k_layernorm(q, d_x, pre_w, pre_b, g.eps, D, d_ctx, (int) K_F32, N);
                k_muse_gather_rows(q, d_ctx, d_perm, D, d_x, N);
            }
            if (!sync_err("patch embedding")) return false;

            const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
            const float qscale = 1.0f / std::sqrt((float) HD);
            const int R = std::min(N, kRows);
            uint16_t* const a16 = d_a;
            for (int il = 0; il < g.layers; ++il) {
                const DevLayer& L = layers[(size_t) il];
                for (int r0 = 0; r0 < N; r0 += R) {
                    const int rows_ = std::min(R, N - r0);
                    k_layernorm(q, d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind, rows_);
                    gemm(L.qkv, a16, rows_, d_y);
                    k_muse_qkv(q, d_y, L.qkv_b, d_pos_w, d_pos_h, r0, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16, rows_);
                }
                const bool is_global = muse_glimmer_is_global_layer(il, g.layers, g.sparse_factor) || plan.identity;
                if (is_global) {
                    attend_range(0, N, N);
                } else {
                    int off = 0;
                    for (int s : plan.sp_slens) {
                        attend_range(off, s, N);
                        off += s;
                    }
                }
                for (int r0 = 0; r0 < N; r0 += R) {
                    const int rows_ = std::min(R, N - r0);
                    k_cast_ctx(q, d_ctx, N, H, HD, r0, rows_, a16, (int) L.o.kind);
                    gemm(L.o, a16, rows_, d_y);
                    k_add_bias_res(q, d_x + (size_t) r0 * D, d_y, L.o_b, D, rows_);
                    k_layernorm(q, d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind, rows_);
                    gemm(L.up, a16, rows_, d_y);
                    k_bias_gelu_erf_cast(q, d_y, L.up_b, F, d_f16, (int) L.down.kind, rows_);
                    gemm(L.down, d_f16, rows_, d_y);
                    k_add_bias_res(q, d_x + (size_t) r0 * D, d_y, L.down_b, D, rows_);
                }
            }
            if (plan.identity) {
                k_layernorm(q, d_x, post_w, post_b, g.eps, D, d_x, (int) K_F32, N);
            } else {
                k_layernorm(q, d_x, post_w, post_b, g.eps, D, d_ctx, (int) K_F32, N);
                k_muse_gather_rows(q, d_ctx, d_inv_perm, D, d_x, N);
            }
            if (!sync_err("the layers")) return false;

            const int ox = pw / K, oy = ph / K, M = ox * oy, RM = std::max(1, R / (K * K));
            for (int r0 = 0; r0 < M; r0 += RM) {
                const int rn = std::min(RM, M - r0);
                k_muse_pixel_shuffle(q, d_x, pw, K, D, r0, a16, (int) mm0.kind, rn);
                gemm(mm0, a16, rn, d_y);
                k_gelu_erf_cast(q, d_y, g.merger_hidden, d_f16, (int) mm1.kind, rn);
                gemm(mm1, d_f16, rn, d_y);
                k_gelu_erf_cast(q, d_y, g.mm1_hidden, d_f16, (int) mm2.kind, rn);
                gemm(mm2, d_f16, rn, d_out + (size_t) r0 * g.out_dim);
            }
            if (!sync_err("the projector")) return false;
            rows.resize((size_t) M * g.out_dim);
            q.memcpy(rows.data(), d_out, rows.size() * 4).wait();
            nx = ox;
            ny = oy;
            return true;
        } catch (const std::exception& e) {
            err = std::string("the GPU failed: ") + e.what();
            return false;
        }
    }
};

VitGpu::VitGpu() : impl_(new VitGpuImpl()) {}
VitGpu::~VitGpu() = default;
size_t VitGpu::device_bytes() const { return impl_->bytes; }

bool VitGpu::available(std::string& why) {
    sycl::device d;
    return pick_gpu(d, why);
}

std::string VitGpu::arch_name() { return ""; }      // (only the HIP reader checks its build's architectures)

bool VitGpu::load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err) {
    VitGpuImpl& m = *impl_;
    (void) device;          // one GPU: the one pick_gpu chooses
    std::string why;
    if (!vit_geometry_supported(g, why) || (!g.muse_glimmer() && !vit_geometry_qwen(g, why))) { err = "this tower is not supported: " + why; return false; }
    m.g = g;
    if (const char* e = std::getenv("STRATA_VIT_Q8_EXPAND")) m.q8_expand = std::atoi(e) != 0;
    sycl::device dev;
    if (!pick_gpu(dev, why)) { err = "cannot use the GPU: " + why; return false; }
    try {
        std::string* sink = &m.async_err;
        m.q = sycl::queue(dev, [sink](sycl::exception_list l) {
            for (auto& e : l) {
                try {
                    std::rethrow_exception(e);
                } catch (const std::exception& x) {
                    if (sink->empty()) *sink = x.what();
                }
            }
        }, sycl::property::queue::in_order());
        if (g.muse_glimmer()) {
            if (!m.load_muse_glimmer(gg, err)) return false;
        } else {
            {   // the patch embedding: the two temporal taps summed, kept in float32 (a small matrix)
                const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
                if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
                std::vector<float> w0((size_t) t0->nelem()), w1;
                if (!gg.read_f32(*t0, w0.data(), err)) return false;
                if (g.patch_taps == 2) {
                    const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                    w1.resize(w0.size());
                    if (!t1 || !gg.read_f32(*t1, w1.data(), err)) { if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1"; return false; }
                    for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
                }
                if (!m.alloc(m.patch_w, w0.size(), err, true)) return false;
                m.q.memcpy(m.patch_w, w0.data(), w0.size() * 4).wait();
            }
            if (!m.upload_f32(m.patch_b, gg, "v.patch_embd.bias", err) || !m.upload_f32(m.pos, gg, "v.position_embd.weight", err) ||
                !m.upload_f32(m.post_w, gg, "v.post_ln.weight", err) || !m.upload_f32(m.post_b, gg, "v.post_ln.bias", err) ||
                !m.upload_matrix(m.mm0, gg, "mm.0.weight", err) || !m.upload_f32(m.mm0_b, gg, "mm.0.bias", err) ||
                !m.upload_matrix(m.mm2, gg, "mm.2.weight", err) || !m.upload_f32(m.mm2_b, gg, "mm.2.bias", err))
                return false;
            m.layers.assign((size_t) g.layers, DevLayer{});
            for (int il = 0; il < g.layers; ++il) {
                DevLayer& L = m.layers[(size_t) il];
                const std::string p = "v.blk." + std::to_string(il) + ".";
                if (!m.upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !m.upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                    !m.upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !m.upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                    !m.upload_matrix(L.qkv, gg, p + "attn_qkv.weight", err) || !m.upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) ||
                    !m.upload_matrix(L.o, gg, p + "attn_out.weight", err) || !m.upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                    !m.upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !m.upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                    !m.upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !m.upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
                    return false;
            }
        }
        if (m.q8_scratch_elems > 0 && !m.alloc(m.d_q8_f16, m.q8_scratch_elems, err, true)) return false;
        m.n_weight_allocs = m.allocs.size();
        if (const char* e = std::getenv("STRATA_VIT_REF_ROUND")) m.round_out = std::atoi(e) != 0;
        if (const char* e = std::getenv("STRATA_VIT_ROWS")) { const int v = std::atoi(e); if (v >= 16) m.kRows = v; }
        if (const char* e = std::getenv("STRATA_VIT_SCORES")) { const int v = std::atoi(e); if (v >= 1) { m.kScoreElems = (size_t) v << 20; m.scores_env = true; } }
        if (const char* e = std::getenv("STRATA_VIT_SCORES_LARGE")) { const long v = std::atol(e); if (v >= 1) m.kScoreElemsLarge = (size_t) v << 20; }   // a diagnostic, as in vit_gpu.cu
        return m.size_buffers(std::max(max_patches, 16), err);
    } catch (const std::exception& e) {
        err = std::string("the GPU failed while loading the vision encoder: ") + e.what();
        return false;
    }
}

bool VitGpu::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (g.muse_glimmer()) return m.encode_muse_glimmer(img, rows, nx, ny, err);
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
    if (g.head_dim > 128 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
    nx = pw / 2;
    ny = ph / 2;
    sycl::queue& q = m.q;
    try {
        if (!m.size_buffers(N, err)) return false;
        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;
        auto stage = [&](int i) {
            if (!prof) return;
            q.wait();
            const double now = pclock();
            pt[i] += now - pmark;
            pmark = now;
        };
        auto sync_err = [&](const char* what) {
            q.wait_and_throw();
            if (!m.async_err.empty()) { err = std::string(what) + ": " + m.async_err; m.async_err.clear(); return false; }
            return true;
        };
        const int K0 = 3 * P * P;
        {   // the patch matrix [N][K0], channel-major per patch, tokens in 2x2-merge order, built on the host; it lives in the context buffer
            std::vector<float> pm((size_t) N * K0);
            const size_t plane = (size_t) img.w * img.h;
            for (int t = 0; t < N; ++t) {
                const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
                float* a = &pm[(size_t) t * K0];
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < P; ++ky)
                        std::memcpy(a + (size_t) c * P * P + (size_t) ky * P, &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P], (size_t) P * sizeof(float));
            }
            q.memcpy(m.d_ctx, pm.data(), pm.size() * 4).wait();
        }
        stage(0);
        DevW pw_w;
        pw_w.p = m.patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
        m.gemm(pw_w, m.d_ctx, N, m.d_x);
        k_patch_post(q, m.d_x, m.patch_b, m.pos, g.pos_grid, pw, ph, nbx, D, N);
        if (!sync_err("patch embedding")) return false;
        stage(1);

        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
        const float kq_scale = 1.0f / std::sqrt((float) HD);
        const int R = m.kRows;
        uint16_t* const a16 = m.d_a;
        for (const DevLayer& L : m.layers) {
            for (int r0 = 0; r0 < N; r0 += R) {
                const int rows_ = std::min(R, N - r0);
                k_layernorm(q, m.d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind, rows_);
                m.gemm(L.qkv, a16, rows_, m.d_y);
                k_qkv_rope(q, m.d_y, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, m.d_q16, m.d_k16, m.d_v16, rows_);
            }
            stage(2);
            // per chunk of queries: S = K Q^T (one batched product over the heads), softmax, O = V P written head-major (ctx[h][token][j])
            const int Np = (N + 7) / 8 * 8;
            const int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, m.sp_elems / ((size_t) H * Np)));
            for (int q0 = 0; q0 < N; q0 += QC) {
                const int qc = std::min(QC, N - q0);
                blas::gemm_batch(q, transpose::trans, transpose::nontrans, N, qc, HD, half(1.0f), (const half*) m.d_k16, D, HD, (const half*) (m.d_q16 + (size_t) q0 * D), D,
                                 HD, half(0.0f), (half*) m.d_S, Np, (int64_t) qc * Np, H);
                stage(8);
                if (N <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(q, m.d_S, N, Np, H * qc);
                else k_softmax_rows_long(q, m.d_S, N, Np, H * qc);
                stage(9);
                blas::gemm_batch(q, transpose::nontrans, transpose::nontrans, HD, qc, N, 1.0f, (const half*) m.d_v16, D, HD, (const half*) m.d_S, Np, (int64_t) qc * Np, 0.0f,
                                 m.d_ctx + (size_t) q0 * HD, HD, (int64_t) N * HD, H);
                stage(10);
            }
            stage(3);
            for (int r0 = 0; r0 < N; r0 += R) {      // the output projection in chunks: the head-major context rows to the 16-bit input, the product, the residual
                const int rows_ = std::min(R, N - r0);
                k_cast_ctx(q, m.d_ctx, N, H, HD, r0, rows_, a16, (int) L.o.kind);
                m.gemm(L.o, a16, rows_, m.d_y);
                k_add_bias_res(q, m.d_x + (size_t) r0 * D, m.d_y, L.o_b, D, rows_);
            }
            stage(4);
            for (int r0 = 0; r0 < N; r0 += R) {      // the feed-forward block in chunks
                const int rows_ = std::min(R, N - r0);
                k_layernorm(q, m.d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind, rows_);
                m.gemm(L.up, a16, rows_, m.d_y);
                k_bias_gelu_cast(q, m.d_y, L.up_b, F, m.d_f16, (int) L.down.kind, rows_);
                m.gemm(L.down, m.d_f16, rows_, m.d_y);
                k_add_bias_res(q, m.d_x + (size_t) r0 * D, m.d_y, L.down_b, D, rows_);
            }
            stage(5);
        }
        if (!sync_err("the layers")) return false;
        const int M = N / 4, RM = std::max(1, R / 4);
        for (int r0 = 0; r0 < M; r0 += RM) {
            const int rows_ = std::min(RM, M - r0);
            k_layernorm(q, m.d_x + (size_t) r0 * 4 * D, m.post_w, m.post_b, g.eps, D, a16, (int) m.mm0.kind, rows_ * 4);
            m.gemm(m.mm0, a16, rows_, m.d_y);
            k_bias_gelu_cast(q, m.d_y, m.mm0_b, g.merger_hidden, m.d_f16, (int) m.mm2.kind, rows_);
            m.gemm(m.mm2, m.d_f16, rows_, m.d_out + (size_t) r0 * g.out_dim);
            k_add_bias(q, m.d_out + (size_t) r0 * g.out_dim, m.mm2_b, g.out_dim, rows_);
        }
        if (!sync_err("the projector")) return false;
        stage(6);
        rows.resize((size_t) M * g.out_dim);
        q.memcpy(rows.data(), m.d_out, rows.size() * 4).wait();
        stage(7);
        if (prof)
            std::fprintf(stderr, "vit-prof N=%d: patch-matrix %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f, PV product %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                         N, pt[0], pt[1], pt[2], pt[3] + pt[8] + pt[9] + pt[10], pt[8], pt[9], pt[10], pt[4], pt[5], pt[6], pt[7]);
        return true;
    } catch (const std::exception& e) {
        err = std::string("the GPU failed: ") + e.what();
        return false;
    }
}

}  // namespace strata_vit
