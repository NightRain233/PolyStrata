// terminal/tools/omni/t2w_dit_cuda.cu - NVIDIA CUDA/cuBLAS backend for T2wDit (FP16-block/FP32-io + CUDA Graph).
#include "t2w_dit_cuda.hpp"
#include "omni_cuda_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace strata_omni {

namespace {

using cuda_detail::align256;
using cuda_detail::checked_mul_size;
using cuda_detail::cublas_check;
using cuda_detail::cuda_check;
using cuda_detail::float_to_half_clamped;
using cuda_detail::gemm_f16_f32;
using cuda_detail::gemm_f32_nt;
using cuda_detail::validate_mat_f16;
using cuda_detail::validate_mat_f32;
using cuda_detail::validate_vec_f32;
using cuda_detail::warp_sum_f32;

constexpr int kMelDim = 80;
constexpr int kInProjDim = 320;
constexpr int kHiddenDim = 512;
constexpr int kNumLayers = 16;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kKvDim = 128;         // 2 * head_dim (K[0..63], V[64..127])
constexpr int kQkvDim = 1536;       // 3 * hidden_dim
constexpr int kConvPad = 2;
constexpr int kConvInDim = 1536;    // 3 * hidden_dim
constexpr int kMlpDim = 2048;
constexpr int kAdaBlockDim = 4608;  // 9 * hidden_dim
constexpr int kAdaFinalDim = 1024;  // 2 * hidden_dim
constexpr int kHistoryFrames = 100;
constexpr int kMaxChunkT = 64;
constexpr int kMaxPromptFrames = 4096;
constexpr int kMaxTimesteps = 64;
constexpr int kBatch = 2;
constexpr size_t kMaxCachedGraphs = 8u;

constexpr float kCfgRate = 0.7f;
constexpr float kDitLnEps = 1e-6f;
constexpr float kSubLnEps = 1e-5f;

__device__ __forceinline__ float mish_f32(float z) {
    if (z > 20.0f) return z;
    if (z < -20.0f) return z * expf(z);
    const float e = expf(z);
    const float sp = (z < -10.0f) ? (e - 0.5f * e * e) : log1pf(e);
    return z * tanhf(sp);
}

__device__ __forceinline__ float gelu_tanh_f32(float z) {
    if (z > 10.0f) return z;
    if (z < -10.0f) return 0.0f;
    const float arg = 0.7978845608028654f * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + tanhf(arg));
}

__global__ void dit_build_in_cat_f32_kernel(const float* __restrict__ x_tc,
                                            const float* __restrict__ mu_tc,
                                            const float* __restrict__ spk,
                                            float* __restrict__ x_cat,
                                            uint32_t T) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = 2u * T * 320u;
    if (gid >= total) return;
    const uint32_t row = gid / 320u;
    const uint32_t col = gid - row * 320u;
    const uint32_t b = row / T;
    const uint32_t t = row - b * T;
    float v = 0.0f;
    if (col < 80u) {
        v = x_tc[t * 80u + col];
    } else if (b == 0u) {
        if (col < 160u) v = mu_tc[t * 80u + (col - 80u)];
        else if (col < 240u) v = spk[col - 160u];
    }
    x_cat[gid] = v;
}

__global__ void dit_add_bias_f32_kernel(float* __restrict__ y,
                                        const float* __restrict__ bias,
                                        uint32_t M,
                                        uint32_t D) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= M * D) return;
    y[gid] += bias[gid % D];
}

__global__ void dit_ln_mod_f32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ shift,
                                      const float* __restrict__ scale,
                                      float* __restrict__ out,
                                      uint32_t M,
                                      uint32_t D,
                                      float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float red[8];
    __shared__ float s_scalar;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        sum += x[base + i];
    }
    sum = warp_sum_f32(sum);
    if (lane == 0u) red[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0u) s_scalar = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_scalar;

    float vsum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float d = x[base + i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum_f32(vsum);
    if (lane == 0u) red[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float vtot = (lane < 8u) ? red[lane] : 0.0f;
        vtot = warp_sum_f32(vtot);
        if (lane == 0u) s_scalar = rsqrtf(vtot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_scalar;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        out[base + i] = (x[base + i] - mean) * inv * (1.0f + scale[i]) + shift[i];
    }
}

__global__ void dit_ln_mod_f32_to_f16_kernel(const float* __restrict__ x,
                                             const float* __restrict__ shift,
                                             const float* __restrict__ scale,
                                             __half* __restrict__ out_h,
                                             uint32_t M,
                                             uint32_t D,
                                             float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float red[8];
    __shared__ float s_scalar;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        sum += x[base + i];
    }
    sum = warp_sum_f32(sum);
    if (lane == 0u) red[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0u) s_scalar = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_scalar;

    float vsum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float d = x[base + i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum_f32(vsum);
    if (lane == 0u) red[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float vtot = (lane < 8u) ? red[lane] : 0.0f;
        vtot = warp_sum_f32(vtot);
        if (lane == 0u) s_scalar = rsqrtf(vtot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_scalar;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float v = (x[base + i] - mean) * inv * (1.0f + scale[i]) + shift[i];
        out_h[base + i] = float_to_half_clamped(v);
    }
}

// 1 warp (32 threads) per (row, head); requires HD == 64.
__global__ void dit_qkv_bias_norm_f32_kernel(const float* __restrict__ qkv,
                                             const float* __restrict__ qkv_b,
                                             const float* __restrict__ q_nw,
                                             const float* __restrict__ q_nb,
                                             const float* __restrict__ k_nw,
                                             const float* __restrict__ k_nb,
                                             float* __restrict__ q_out,
                                             float* __restrict__ k_out,
                                             float* __restrict__ v_out,
                                             uint32_t M,
                                             uint32_t H,
                                             uint32_t HD,
                                             float eps) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= M * H) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = tgid / H;
    const uint32_t h = tgid - row * H;
    const uint32_t D = H * HD;
    const size_t qkv_row = static_cast<size_t>(row) * (3u * D);
    const size_t out_row = static_cast<size_t>(row) * D + static_cast<size_t>(h) * HD;
    const uint32_t c0 = h * HD + lane;
    const uint32_t c1 = c0 + 32u;

    const float q0 = qkv[qkv_row + c0] + qkv_b[c0];
    const float q1 = qkv[qkv_row + c1] + qkv_b[c1];
    const float qm = warp_sum_f32(q0 + q1) / static_cast<float>(HD);
    const float qd0 = q0 - qm;
    const float qd1 = q1 - qm;
    const float qi = rsqrtf(warp_sum_f32(qd0 * qd0 + qd1 * qd1) / static_cast<float>(HD) + eps);
    q_out[out_row + lane]       = qd0 * qi * q_nw[lane]       + q_nb[lane];
    q_out[out_row + lane + 32u] = qd1 * qi * q_nw[lane + 32u] + q_nb[lane + 32u];

    const float k0 = qkv[qkv_row + D + c0] + qkv_b[D + c0];
    const float k1 = qkv[qkv_row + D + c1] + qkv_b[D + c1];
    const float km = warp_sum_f32(k0 + k1) / static_cast<float>(HD);
    const float kd0 = k0 - km;
    const float kd1 = k1 - km;
    const float ki = rsqrtf(warp_sum_f32(kd0 * kd0 + kd1 * kd1) / static_cast<float>(HD) + eps);
    k_out[out_row + lane]       = kd0 * ki * k_nw[lane]       + k_nb[lane];
    k_out[out_row + lane + 32u] = kd1 * ki * k_nw[lane + 32u] + k_nb[lane + 32u];

    v_out[out_row + lane]       = qkv[qkv_row + 2u * D + c0] + qkv_b[2u * D + c0];
    v_out[out_row + lane + 32u] = qkv[qkv_row + 2u * D + c1] + qkv_b[2u * D + c1];
}

// 1 warp (32 threads) per (row, head); requires HD == 64.
__global__ void dit_attn_f32_to_f16_kernel(const float* __restrict__ q_buf,
                                           const float* __restrict__ k_new,
                                           const float* __restrict__ v_new,
                                           const __half* __restrict__ att_cache,
                                           __half* __restrict__ out_h,
                                           uint32_t T,
                                           uint32_t H,
                                           uint32_t HD,
                                           uint32_t T_cache,
                                           uint32_t cache_cap,
                                           float scale) {
    const uint32_t tgid = blockIdx.x;
    const uint32_t M = 2u * T;
    if (tgid >= M * H) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = tgid / H;
    const uint32_t h = tgid - row * H;
    const uint32_t b = row / T;
    const uint32_t D = H * HD;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const size_t q_base = static_cast<size_t>(row) * D + static_cast<size_t>(h) * HD;
    const float qr0 = q_buf[q_base + d0] * scale;
    const float qr1 = q_buf[q_base + d1] * scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const size_t b_row_base = static_cast<size_t>(b * T) * D + static_cast<size_t>(h) * HD;
    for (uint32_t k = 0u; k < T; ++k) {
        const size_t kv_off = b_row_base + static_cast<size_t>(k) * D;
        const float s = warp_sum_f32(qr0 * k_new[kv_off + d0] + qr1 * k_new[kv_off + d1]);
        const float m_new = (k == 0u) ? s : fmaxf(m_val, s);
        const float alpha = (k == 0u) ? 0.0f : expf(m_val - m_new);
        const float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        acc0 = acc0 * alpha + p * v_new[kv_off + d0];
        acc1 = acc1 * alpha + p * v_new[kv_off + d1];
        m_val = m_new;
    }

    const size_t plane_base = static_cast<size_t>(b * H + h) * static_cast<size_t>(cache_cap) * 128u;
    const uint32_t start_f = cache_cap - T_cache;
    for (uint32_t f = start_f; f < cache_cap; ++f) {
        const size_t c_off = plane_base + static_cast<size_t>(f) * 128u;
        const float s = warp_sum_f32(qr0 * __half2float(att_cache[c_off + d0]) +
                                     qr1 * __half2float(att_cache[c_off + d1]));
        const float m_new = fmaxf(m_val, s);
        const float alpha = expf(m_val - m_new);
        const float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        acc0 = acc0 * alpha + p * __half2float(att_cache[c_off + 64u + d0]);
        acc1 = acc1 * alpha + p * __half2float(att_cache[c_off + 64u + d1]);
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    out_h[q_base + d0] = float_to_half_clamped(acc0 * inv_l);
    out_h[q_base + d1] = float_to_half_clamped(acc1 * inv_l);
}

// 1 block per (b, h), 128 threads (each thread owns independent column d in [0, 128)).
__global__ void dit_update_att_cache_f32_kernel(const float* __restrict__ k_new,
                                                const float* __restrict__ v_new,
                                                __half* __restrict__ att_cache,
                                                uint32_t T,
                                                uint32_t H,
                                                uint32_t HD,
                                                uint32_t hist_len,
                                                uint32_t cache_cap) {
    const uint32_t bh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (bh >= 2u * H || d >= 128u) return;
    const uint32_t b = bh / H;
    const uint32_t h = bh - b * H;
    const uint32_t D = H * HD;
    const uint32_t kHist = 100u;
    const uint32_t new_hist = (hist_len + T < kHist) ? (hist_len + T) : kHist;
    const uint32_t keep_old = new_hist - T;
    const uint32_t src_old = kHist - hist_len;
    const uint32_t dst_old = kHist - new_hist + T;
    const uint32_t dst_new = kHist - new_hist;

    __half* plane = att_cache + static_cast<size_t>(bh) * static_cast<size_t>(cache_cap) * 128u;
    if (dst_old > src_old && keep_old > 0u) {
        for (uint32_t step_i = 0u; step_i < keep_old; ++step_i) {
            const uint32_t i = keep_old - 1u - step_i;
            plane[static_cast<size_t>(dst_old + i) * 128u + d] =
                plane[static_cast<size_t>(src_old + i) * 128u + d];
        }
    }
    const bool is_v = (d >= 64u);
    const uint32_t hd = is_v ? (d - 64u) : d;
    const size_t src_base = static_cast<size_t>(b * T) * D + static_cast<size_t>(h) * HD + hd;
    for (uint32_t t = 0u; t < T; ++t) {
        const float val = is_v ? v_new[src_base + static_cast<size_t>(t) * D]
                               : k_new[src_base + static_cast<size_t>(t) * D];
        plane[static_cast<size_t>(dst_new + t) * 128u + d] = float_to_half_clamped(val);
    }
}

__global__ void dit_gated_res_f32_kernel(float* __restrict__ h,
                                         const float* __restrict__ y,
                                         const float* __restrict__ bias,
                                         const float* __restrict__ gate,
                                         uint32_t M,
                                         uint32_t D) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= M * D) return;
    const uint32_t c = gid % D;
    h[gid] += gate[c] * (y[gid] + bias[c]);
}

__global__ void dit_conv_im2col_f32_to_f16_kernel(const float* __restrict__ x,
                                                  const float* __restrict__ cache,
                                                  __half* __restrict__ col_h,
                                                  uint32_t T,
                                                  uint32_t D) {
    const uint32_t row = blockIdx.x;
    if (row >= 2u * T) return;
    const uint32_t b = row / T;
    const uint32_t t = row - b * T;
    const size_t col_base = static_cast<size_t>(row) * (3u * D);
    const size_t cache_b = static_cast<size_t>(b * 2u) * D;
    const size_t x_b = static_cast<size_t>(b * T) * D;
    for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) {
        const float v0 = (t == 0u) ? cache[cache_b + c]
                       : ((t == 1u) ? cache[cache_b + D + c]
                                    : x[x_b + static_cast<size_t>(t - 2u) * D + c]);
        const float v1 = (t == 0u) ? cache[cache_b + D + c]
                                   : x[x_b + static_cast<size_t>(t - 1u) * D + c];
        const float v2 = x[x_b + static_cast<size_t>(t) * D + c];
        col_h[col_base + c]          = float_to_half_clamped(v0);
        col_h[col_base + D + c]      = float_to_half_clamped(v1);
        col_h[col_base + 2u * D + c] = float_to_half_clamped(v2);
    }
}

__global__ void dit_conv_update_cache_f32_kernel(const float* __restrict__ x,
                                                 float* __restrict__ cache,
                                                 uint32_t T,
                                                 uint32_t D) {
    const uint32_t b = blockIdx.x;
    if (b >= 2u) return;
    const size_t cache_b = static_cast<size_t>(b * 2u) * D;
    const size_t x_b = static_cast<size_t>(b * T) * D;
    for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) {
        const float old_c1 = cache[cache_b + D + c];
        cache[cache_b + c]     = (T >= 2u) ? x[x_b + static_cast<size_t>(T - 2u) * D + c] : old_c1;
        cache[cache_b + D + c] = x[x_b + static_cast<size_t>(T - 1u) * D + c];
    }
}

__global__ void dit_bias_ln_mish_f32_kernel(const float* __restrict__ in_buf,
                                            const float* __restrict__ conv_b,
                                            const float* __restrict__ ln_w,
                                            const float* __restrict__ ln_b,
                                            float* __restrict__ out,
                                            uint32_t M,
                                            uint32_t D,
                                            float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float red[8];
    __shared__ float s_scalar;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        sum += in_buf[base + i] + conv_b[i];
    }
    sum = warp_sum_f32(sum);
    if (lane == 0u) red[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0u) s_scalar = tot / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_scalar;

    float vsum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float d = (in_buf[base + i] + conv_b[i]) - mean;
        vsum += d * d;
    }
    vsum = warp_sum_f32(vsum);
    if (lane == 0u) red[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float vtot = (lane < 8u) ? red[lane] : 0.0f;
        vtot = warp_sum_f32(vtot);
        if (lane == 0u) s_scalar = rsqrtf(vtot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_scalar;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        out[base + i] = mish_f32(((in_buf[base + i] + conv_b[i]) - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

__global__ void dit_bias_gelu_f32_to_f16_kernel(const float* __restrict__ in_buf,
                                                const float* __restrict__ bias,
                                                __half* __restrict__ out_h,
                                                uint32_t M,
                                                uint32_t D) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= M * D) return;
    const float g = gelu_tanh_f32(in_buf[gid] + bias[gid % D]);
    out_h[gid] = float_to_half_clamped(g);
}

__global__ void dit_cfg_euler_f32_kernel(float* __restrict__ x_tc,
                                         const float* __restrict__ dphi_all,
                                         const float* __restrict__ final_b,
                                         uint32_t T,
                                         uint32_t C,
                                         float dt,
                                         float cfg) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = T * C;
    if (gid >= total) return;
    const float fb = final_b[gid % C];
    const float dm = dphi_all[gid] + fb;
    const float dc = dphi_all[total + gid] + fb;
    x_tc[gid] += dt * ((1.0f + cfg) * dm - cfg * dc);
}

struct DeviceBlock {
    const __half* qkv_w = nullptr;
    const __half* proj_w = nullptr;
    const __half* conv1_w = nullptr;
    const __half* conv2_w = nullptr;
    const __half* fc1_w = nullptr;
    const __half* fc2_w = nullptr;
    const float* qkv_b = nullptr;
    const float* q_nw = nullptr;
    const float* q_nb = nullptr;
    const float* k_nw = nullptr;
    const float* k_nb = nullptr;
    const float* proj_b = nullptr;
    const float* conv1_b = nullptr;
    const float* conv_ln_w = nullptr;
    const float* conv_ln_b = nullptr;
    const float* conv2_b = nullptr;
    const float* fc1_b = nullptr;
    const float* fc2_b = nullptr;
};

using GraphKey = std::tuple<int, int, int>;  // (T, T_cache, hist_len)

}  // namespace

class T2wDitCuda {
public:
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    int cuda_dev = -1;
    bool owns_shared_cuda = false;
    size_t alloc_bytes = 0;

    // Weight arenas
    uint8_t* d_mat_f32_buf = nullptr;
    size_t mat_f32_bytes = 0;
    uint8_t* d_mat_f16_buf = nullptr;
    size_t mat_f16_bytes = 0;
    uint8_t* d_vec_buf = nullptr;
    size_t vec_bytes = 0;

    const float* in_proj_w = nullptr;
    const float* in_proj_b = nullptr;
    const float* final_w = nullptr;
    const float* final_b = nullptr;
    std::vector<DeviceBlock> blocks;

    // Fixed scratch buffers sized for kMaxChunkT (M <= 128)
    float* s_x = nullptr;
    float* s_mu = nullptr;
    float* s_spk = nullptr;
    float* s_xcat = nullptr;
    float* s_h = nullptr;
    float* s_hnorm = nullptr;
    float* s_qkv = nullptr;
    float* s_q = nullptr;
    float* s_k = nullptr;
    float* s_v = nullptr;
    float* s_proj = nullptr;
    float* s_mlp = nullptr;
    float* s_dphi = nullptr;
    __half* s_hnorm_h = nullptr;
    __half* s_attn_h = nullptr;
    __half* s_col_h = nullptr;
    __half* s_mlp_h = nullptr;

    // Prompt-dependent buffers
    float* d_ada_buf = nullptr;
    size_t ada_buf_bytes = 0;
    size_t ada_final_base_bytes = 0;
    int ada_n_timesteps = 0;
    std::vector<float> t_span;

    float* d_cnn_cache = nullptr;
    float* d_base_cnn_cache = nullptr;
    size_t cnn_cache_bytes = 0;
    __half* d_att_cache = nullptr;
    size_t att_cache_bytes = 0;

    int prompt_frames = 0;
    int n_timesteps = 0;
    int cache_cap = 0;
    bool cache_ready = false;

    // CUDA Graph cache keyed by (T, T_cache, hist_len)
    bool graph_enabled = true;
    std::map<GraphKey, cudaGraphExec_t> graph_cache;
    std::deque<GraphKey> graph_order;

    ~T2wDitCuda() {
        destroy_graphs();
        free_prompt_buffers();
        auto drop = [](auto*& p) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        drop(s_x);
        drop(s_mu);
        drop(s_spk);
        drop(s_xcat);
        drop(s_h);
        drop(s_hnorm);
        drop(s_qkv);
        drop(s_q);
        drop(s_k);
        drop(s_v);
        drop(s_proj);
        drop(s_mlp);
        drop(s_dphi);
        drop(s_hnorm_h);
        drop(s_attn_h);
        drop(s_col_h);
        drop(s_mlp_h);
        drop(d_mat_f32_buf);
        drop(d_mat_f16_buf);
        drop(d_vec_buf);
        if (owns_shared_cuda) {
            cuda_detail::release_shared_cuda(cuda_dev);
            owns_shared_cuda = false;
            cuda_dev = -1;
            blas = nullptr;
            stream = nullptr;
        }
    }

    template <typename T>
    bool alloc_buf(T*& ptr, size_t nbytes, const char* what, std::string& err) {
        const size_t rb = std::max<size_t>(nbytes, 256u);
        void* raw = nullptr;
        if (!cuda_check(cudaMalloc(&raw, rb), what, err)) {
            ptr = nullptr;
            return false;
        }
        ptr = static_cast<T*>(raw);
        alloc_bytes += rb;
        return true;
    }

    template <typename T>
    void free_tracked(T*& ptr, size_t& tracked_bytes) {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
        if (tracked_bytes > 0) {
            if (alloc_bytes >= tracked_bytes) alloc_bytes -= tracked_bytes;
            else alloc_bytes = 0;
            tracked_bytes = 0;
        }
    }

    void destroy_graphs() {
        for (auto& kv : graph_cache) {
            if (kv.second) {
                (void)cudaGraphExecDestroy(kv.second);
            }
        }
        graph_cache.clear();
        graph_order.clear();
    }

    void free_prompt_buffers(bool keep_ada = false) {
        destroy_graphs();
        if (!keep_ada) {
            free_tracked(d_ada_buf, ada_buf_bytes);
            ada_final_base_bytes = 0;
            ada_n_timesteps = 0;
        }
        if (d_cnn_cache) {
            (void)cudaFree(d_cnn_cache);
            d_cnn_cache = nullptr;
            if (alloc_bytes >= cnn_cache_bytes) alloc_bytes -= cnn_cache_bytes;
            else alloc_bytes = 0;
        }
        if (d_base_cnn_cache) {
            (void)cudaFree(d_base_cnn_cache);
            d_base_cnn_cache = nullptr;
            if (alloc_bytes >= cnn_cache_bytes) alloc_bytes -= cnn_cache_bytes;
            else alloc_bytes = 0;
        }
        cnn_cache_bytes = 0;
        free_tracked(d_att_cache, att_cache_bytes);
        cache_ready = false;
    }

    bool alloc_scratch(std::string& err) {
        const size_t max_t = static_cast<size_t>(kMaxChunkT);
        const size_t max_m = static_cast<size_t>(kBatch * kMaxChunkT);
        return alloc_buf(s_x, max_t * kMelDim * sizeof(float), "cudaMalloc(dit_x)", err) &&
               alloc_buf(s_mu, max_t * kMelDim * sizeof(float), "cudaMalloc(dit_mu)", err) &&
               alloc_buf(s_spk, kMelDim * sizeof(float), "cudaMalloc(dit_spk)", err) &&
               alloc_buf(s_xcat, max_m * kInProjDim * sizeof(float), "cudaMalloc(dit_xcat)", err) &&
               alloc_buf(s_h, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_h)", err) &&
               alloc_buf(s_hnorm, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_hnorm)", err) &&
               alloc_buf(s_qkv, max_m * kQkvDim * sizeof(float), "cudaMalloc(dit_qkv)", err) &&
               alloc_buf(s_q, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_q)", err) &&
               alloc_buf(s_k, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_k)", err) &&
               alloc_buf(s_v, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_v)", err) &&
               alloc_buf(s_proj, max_m * kHiddenDim * sizeof(float), "cudaMalloc(dit_proj)", err) &&
               alloc_buf(s_mlp, max_m * kMlpDim * sizeof(float), "cudaMalloc(dit_mlp)", err) &&
               alloc_buf(s_dphi, max_m * kMelDim * sizeof(float), "cudaMalloc(dit_dphi)", err) &&
               alloc_buf(s_hnorm_h, max_m * kHiddenDim * sizeof(__half), "cudaMalloc(dit_hnorm_h)", err) &&
               alloc_buf(s_attn_h, max_m * kHiddenDim * sizeof(__half), "cudaMalloc(dit_attn_h)", err) &&
               alloc_buf(s_col_h, max_m * kConvInDim * sizeof(__half), "cudaMalloc(dit_col_h)", err) &&
               alloc_buf(s_mlp_h, max_m * kMlpDim * sizeof(__half), "cudaMalloc(dit_mlp_h)", err);
    }

    bool warmup_gemms(int M, std::string& err) {
        const size_t max_m = static_cast<size_t>(kBatch * kMaxChunkT);
        if (!cuda_check(cudaMemsetAsync(s_xcat, 0, max_m * kInProjDim * sizeof(float), stream),
                        "cudaMemsetAsync(dit_xcat)", err) ||
            !cuda_check(cudaMemsetAsync(s_hnorm, 0, max_m * kHiddenDim * sizeof(float), stream),
                        "cudaMemsetAsync(dit_hnorm)", err) ||
            !cuda_check(cudaMemsetAsync(s_hnorm_h, 0, max_m * kHiddenDim * sizeof(__half), stream),
                        "cudaMemsetAsync(dit_hnorm_h)", err) ||
            !cuda_check(cudaMemsetAsync(s_attn_h, 0, max_m * kHiddenDim * sizeof(__half), stream),
                        "cudaMemsetAsync(dit_attn_h)", err) ||
            !cuda_check(cudaMemsetAsync(s_col_h, 0, max_m * kConvInDim * sizeof(__half), stream),
                        "cudaMemsetAsync(dit_col_h)", err) ||
            !cuda_check(cudaMemsetAsync(s_mlp_h, 0, max_m * kMlpDim * sizeof(__half), stream),
                        "cudaMemsetAsync(dit_mlp_h)", err)) {
            return false;
        }
        const DeviceBlock& blk0 = blocks[0];
        return gemm_f32_nt(blas, M, kHiddenDim, kInProjDim, s_xcat, in_proj_w, s_h, 0.0f, err) &&
               gemm_f16_f32(blas, M, kQkvDim, kHiddenDim, s_hnorm_h, blk0.qkv_w, s_qkv, 0.0f, err) &&
               gemm_f16_f32(blas, M, kHiddenDim, kHiddenDim, s_attn_h, blk0.proj_w, s_proj, 0.0f, err) &&
               gemm_f16_f32(blas, M, kHiddenDim, kConvInDim, s_col_h, blk0.conv1_w, s_proj, 0.0f, err) &&
               gemm_f16_f32(blas, M, kMlpDim, kHiddenDim, s_hnorm_h, blk0.fc1_w, s_mlp, 0.0f, err) &&
               gemm_f16_f32(blas, M, kHiddenDim, kMlpDim, s_mlp_h, blk0.fc2_w, s_proj, 0.0f, err) &&
               gemm_f32_nt(blas, M, kMelDim, kHiddenDim, s_hnorm, final_w, s_dphi, 0.0f, err) &&
               cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(dit_warmup)", err);
    }

    bool enqueue_dit_compute(int T, int T_cache, int hist_len, std::string& err) {
        const int M = kBatch * T;
        const uint32_t m_u = static_cast<uint32_t>(M);
        const uint32_t t_u = static_cast<uint32_t>(T);
        const uint32_t tg_cat = (m_u * kInProjDim + 255u) / 256u;
        const uint32_t tg_md = (m_u * kHiddenDim + 255u) / 256u;
        const uint32_t tg_mlp = (m_u * kMlpDim + 255u) / 256u;
        const uint32_t tg_eul = (t_u * kMelDim + 255u) / 256u;
        const uint32_t mh_u = m_u * kNumHeads;
        const uint32_t bh_u = static_cast<uint32_t>(kBatch * kNumHeads);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        const size_t cnn_slot_elems = static_cast<size_t>(kBatch * kConvPad * kHiddenDim);
        const size_t att_layer_elems = static_cast<size_t>(kBatch * kNumHeads) *
                                       static_cast<size_t>(cache_cap) * kKvDim;
        const float* ada_finals_base =
            reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(d_ada_buf) + ada_final_base_bytes);

        for (int step = 0; step < n_timesteps; ++step) {
            const float dt = t_span[static_cast<size_t>(step) + 1] - t_span[static_cast<size_t>(step)];
            const float* ada_step = d_ada_buf + static_cast<size_t>(step) * kNumLayers * kAdaBlockDim;
            const float* ada_f = ada_finals_base + static_cast<size_t>(step) * kAdaFinalDim;

            dit_build_in_cat_f32_kernel<<<tg_cat, 256, 0, stream>>>(s_x, s_mu, s_spk, s_xcat, t_u);
            if (!gemm_f32_nt(blas, M, kHiddenDim, kInProjDim, s_xcat, in_proj_w, s_h, 0.0f, err)) {
                return false;
            }
            dit_add_bias_f32_kernel<<<tg_md, 256, 0, stream>>>(s_h, in_proj_b, m_u, kHiddenDim);
            dit_ln_mod_f32_to_f16_kernel<<<m_u, 256, 0, stream>>>(
                s_h, ada_step + 0 * kHiddenDim, ada_step + 1 * kHiddenDim, s_hnorm_h, m_u, kHiddenDim, kDitLnEps);

            for (int l = 0; l < kNumLayers; ++l) {
                const DeviceBlock& blk = blocks[static_cast<size_t>(l)];
                const size_t slot = static_cast<size_t>(step * kNumLayers + l);
                const float* ada_l = ada_step + static_cast<size_t>(l) * kAdaBlockDim;
                __half* att_ptr = d_att_cache + slot * att_layer_elems;
                float* cnn1_ptr = d_cnn_cache + (slot * 2u + 0u) * cnn_slot_elems;
                float* cnn2_ptr = d_cnn_cache + (slot * 2u + 1u) * cnn_slot_elems;

                // Sub-block 1: MSA
                if (!gemm_f16_f32(blas, M, kQkvDim, kHiddenDim, s_hnorm_h, blk.qkv_w, s_qkv, 0.0f, err)) {
                    return false;
                }
                dit_qkv_bias_norm_f32_kernel<<<mh_u, 32, 0, stream>>>(
                    s_qkv, blk.qkv_b, blk.q_nw, blk.q_nb, blk.k_nw, blk.k_nb,
                    s_q, s_k, s_v, m_u, kNumHeads, kHeadDim, kSubLnEps);
                dit_attn_f32_to_f16_kernel<<<mh_u, 32, 0, stream>>>(
                    s_q, s_k, s_v, att_ptr, s_attn_h,
                    t_u, kNumHeads, kHeadDim, static_cast<uint32_t>(T_cache),
                    static_cast<uint32_t>(cache_cap), attn_scale);
                dit_update_att_cache_f32_kernel<<<bh_u, 128, 0, stream>>>(
                    s_k, s_v, att_ptr, t_u, kNumHeads, kHeadDim,
                    static_cast<uint32_t>(hist_len), static_cast<uint32_t>(cache_cap));
                if (!gemm_f16_f32(blas, M, kHiddenDim, kHiddenDim, s_attn_h, blk.proj_w, s_proj, 0.0f, err)) {
                    return false;
                }

                // Sub-block 2: CausalConvBlock
                dit_gated_res_f32_kernel<<<tg_md, 256, 0, stream>>>(
                    s_h, s_proj, blk.proj_b, ada_l + 2 * kHiddenDim, m_u, kHiddenDim);
                dit_ln_mod_f32_kernel<<<m_u, 256, 0, stream>>>(
                    s_h, ada_l + 6 * kHiddenDim, ada_l + 7 * kHiddenDim, s_hnorm, m_u, kHiddenDim, kDitLnEps);
                dit_conv_im2col_f32_to_f16_kernel<<<m_u, 256, 0, stream>>>(
                    s_hnorm, cnn1_ptr, s_col_h, t_u, kHiddenDim);
                dit_conv_update_cache_f32_kernel<<<kBatch, 256, 0, stream>>>(
                    s_hnorm, cnn1_ptr, t_u, kHiddenDim);
                if (!gemm_f16_f32(blas, M, kHiddenDim, kConvInDim, s_col_h, blk.conv1_w, s_proj, 0.0f, err)) {
                    return false;
                }
                dit_bias_ln_mish_f32_kernel<<<m_u, 256, 0, stream>>>(
                    s_proj, blk.conv1_b, blk.conv_ln_w, blk.conv_ln_b, s_hnorm, m_u, kHiddenDim, kSubLnEps);
                dit_conv_im2col_f32_to_f16_kernel<<<m_u, 256, 0, stream>>>(
                    s_hnorm, cnn2_ptr, s_col_h, t_u, kHiddenDim);
                dit_conv_update_cache_f32_kernel<<<kBatch, 256, 0, stream>>>(
                    s_hnorm, cnn2_ptr, t_u, kHiddenDim);
                if (!gemm_f16_f32(blas, M, kHiddenDim, kConvInDim, s_col_h, blk.conv2_w, s_proj, 0.0f, err)) {
                    return false;
                }

                // Sub-block 3: MLP
                dit_gated_res_f32_kernel<<<tg_md, 256, 0, stream>>>(
                    s_h, s_proj, blk.conv2_b, ada_l + 8 * kHiddenDim, m_u, kHiddenDim);
                dit_ln_mod_f32_to_f16_kernel<<<m_u, 256, 0, stream>>>(
                    s_h, ada_l + 3 * kHiddenDim, ada_l + 4 * kHiddenDim, s_hnorm_h, m_u, kHiddenDim, kDitLnEps);
                if (!gemm_f16_f32(blas, M, kMlpDim, kHiddenDim, s_hnorm_h, blk.fc1_w, s_mlp, 0.0f, err)) {
                    return false;
                }
                dit_bias_gelu_f32_to_f16_kernel<<<tg_mlp, 256, 0, stream>>>(
                    s_mlp, blk.fc1_b, s_mlp_h, m_u, kMlpDim);
                if (!gemm_f16_f32(blas, M, kHiddenDim, kMlpDim, s_mlp_h, blk.fc2_w, s_proj, 0.0f, err)) {
                    return false;
                }
                dit_gated_res_f32_kernel<<<tg_md, 256, 0, stream>>>(
                    s_h, s_proj, blk.fc2_b, ada_l + 5 * kHiddenDim, m_u, kHiddenDim);
                if (l + 1 < kNumLayers) {
                    const float* ada_next = ada_step + static_cast<size_t>(l + 1) * kAdaBlockDim;
                    dit_ln_mod_f32_to_f16_kernel<<<m_u, 256, 0, stream>>>(
                        s_h, ada_next + 0 * kHiddenDim, ada_next + 1 * kHiddenDim,
                        s_hnorm_h, m_u, kHiddenDim, kDitLnEps);
                } else {
                    dit_ln_mod_f32_kernel<<<m_u, 256, 0, stream>>>(
                        s_h, ada_f + 0 * kHiddenDim, ada_f + 1 * kHiddenDim,
                        s_hnorm, m_u, kHiddenDim, kDitLnEps);
                }
            }

            // Final projection + CFG Euler integration
            if (!gemm_f32_nt(blas, M, kMelDim, kHiddenDim, s_hnorm, final_w, s_dphi, 0.0f, err)) {
                return false;
            }
            dit_cfg_euler_f32_kernel<<<tg_eul, 256, 0, stream>>>(
                s_x, s_dphi, final_b, t_u, kMelDim, dt, kCfgRate);
        }
        return cuda_check(cudaPeekAtLastError(), "T2wDitCuda kernel launch", err);
    }

    cudaGraphExec_t try_capture_graph(const GraphKey& key, int T, int T_cache, int hist_len) {
        std::string cap_err;
        if (!warmup_gemms(kBatch * T, cap_err)) {
            std::fprintf(stderr, "T2wDitCuda: warmup before graph capture failed (%s); falling back to eager\n",
                         cap_err.c_str());
            return nullptr;
        }
        cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "T2wDitCuda: cudaStreamBeginCapture failed (%s); falling back to eager\n",
                         cudaGetErrorString(ce));
            return nullptr;
        }
        const bool enq_ok = enqueue_dit_compute(T, T_cache, hist_len, cap_err);
        cudaGraph_t graph = nullptr;
        const cudaError_t end_e = cudaStreamEndCapture(stream, &graph);
        if (!enq_ok || end_e != cudaSuccess || !graph) {
            if (graph) (void)cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            std::fprintf(stderr, "T2wDitCuda: graph capture failed (enq=%d, end=%s, err=%s); falling back to eager\n",
                         enq_ok ? 1 : 0, cudaGetErrorString(end_e), cap_err.c_str());
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(graph);
        if (inst_e != cudaSuccess || !exec) {
            if (exec) (void)cudaGraphExecDestroy(exec);
            (void)cudaGetLastError();
            std::fprintf(stderr, "T2wDitCuda: cudaGraphInstantiate failed (%s); falling back to eager\n",
                         cudaGetErrorString(inst_e));
            return nullptr;
        }
        if (graph_cache.size() >= kMaxCachedGraphs && !graph_order.empty()) {
            const GraphKey old_key = graph_order.front();
            graph_order.pop_front();
            auto old_it = graph_cache.find(old_key);
            if (old_it != graph_cache.end()) {
                if (old_it->second) (void)cudaGraphExecDestroy(old_it->second);
                graph_cache.erase(old_it);
            }
        }
        graph_cache[key] = exec;
        graph_order.push_back(key);
        return exec;
    }
};

bool t2w_dit_cuda_is_available() {
    return cuda_detail::cuda_available();
}

T2wDitCuda* t2w_dit_cuda_create(const std::vector<uint8_t>& mat_f32_arena,
                                const std::vector<uint8_t>& mat_f16_arena,
                                const std::vector<uint8_t>& vec_arena,
                                const T2wDitCudaLayout& layout,
                                std::string& err) {
    if (!t2w_dit_cuda_is_available()) {
        err = "T2wDitCuda: no CUDA device available";
        return nullptr;
    }
    if (layout.blocks.size() != static_cast<size_t>(kNumLayers)) {
        err = "T2wDitCuda: invalid block count (expected 16)";
        return nullptr;
    }

    const size_t f32_sz = mat_f32_arena.size();
    const size_t f16_sz = mat_f16_arena.size();
    const size_t vec_sz = vec_arena.size();
    if (!validate_mat_f32(layout.in_proj_w.offset, layout.in_proj_w.rows, layout.in_proj_w.cols,
                          kHiddenDim, kInProjDim, f32_sz, "in_proj.weight", err) ||
        !validate_vec_f32(layout.in_proj_b, kHiddenDim, vec_sz, "in_proj.bias", err) ||
        !validate_mat_f32(layout.final_w.offset, layout.final_w.rows, layout.final_w.cols,
                          kMelDim, kHiddenDim, f32_sz, "final.weight", err) ||
        !validate_vec_f32(layout.final_b, kMelDim, vec_sz, "final.bias", err)) {
        return nullptr;
    }
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& b = layout.blocks[static_cast<size_t>(l)];
        if (!validate_mat_f16(b.qkv_w.offset, b.qkv_w.rows, b.qkv_w.cols, kQkvDim, kHiddenDim, f16_sz, "qkv_w", err) ||
            !validate_vec_f32(b.qkv_b, kQkvDim, vec_sz, "qkv_b", err) ||
            !validate_vec_f32(b.q_nw, kHeadDim, vec_sz, "q_nw", err) ||
            !validate_vec_f32(b.q_nb, kHeadDim, vec_sz, "q_nb", err) ||
            !validate_vec_f32(b.k_nw, kHeadDim, vec_sz, "k_nw", err) ||
            !validate_vec_f32(b.k_nb, kHeadDim, vec_sz, "k_nb", err) ||
            !validate_mat_f16(b.proj_w.offset, b.proj_w.rows, b.proj_w.cols, kHiddenDim, kHiddenDim, f16_sz, "proj_w", err) ||
            !validate_vec_f32(b.proj_b, kHiddenDim, vec_sz, "proj_b", err) ||
            !validate_mat_f16(b.conv1_w.offset, b.conv1_w.rows, b.conv1_w.cols, kHiddenDim, kConvInDim, f16_sz, "conv1_w", err) ||
            !validate_vec_f32(b.conv1_b, kHiddenDim, vec_sz, "conv1_b", err) ||
            !validate_vec_f32(b.conv_ln_w, kHiddenDim, vec_sz, "conv_ln_w", err) ||
            !validate_vec_f32(b.conv_ln_b, kHiddenDim, vec_sz, "conv_ln_b", err) ||
            !validate_mat_f16(b.conv2_w.offset, b.conv2_w.rows, b.conv2_w.cols, kHiddenDim, kConvInDim, f16_sz, "conv2_w", err) ||
            !validate_vec_f32(b.conv2_b, kHiddenDim, vec_sz, "conv2_b", err) ||
            !validate_mat_f16(b.fc1_w.offset, b.fc1_w.rows, b.fc1_w.cols, kMlpDim, kHiddenDim, f16_sz, "fc1_w", err) ||
            !validate_vec_f32(b.fc1_b, kMlpDim, vec_sz, "fc1_b", err) ||
            !validate_mat_f16(b.fc2_w.offset, b.fc2_w.rows, b.fc2_w.cols, kHiddenDim, kMlpDim, f16_sz, "fc2_w", err) ||
            !validate_vec_f32(b.fc2_b, kHiddenDim, vec_sz, "fc2_b", err)) {
            return nullptr;
        }
    }

    auto* st = new T2wDitCuda();
    if (!cuda_detail::acquire_shared_cuda(st->stream, st->blas, st->cuda_dev, err)) {
        delete st;
        return nullptr;
    }
    st->owns_shared_cuda = true;

    st->mat_f32_bytes = std::max<size_t>(f32_sz, 256u);
    st->mat_f16_bytes = std::max<size_t>(f16_sz, 256u);
    st->vec_bytes = std::max<size_t>(vec_sz, 256u);
    if (!st->alloc_buf(st->d_mat_f32_buf, st->mat_f32_bytes, "cudaMalloc(dit_mat_f32)", err) ||
        !st->alloc_buf(st->d_mat_f16_buf, st->mat_f16_bytes, "cudaMalloc(dit_mat_f16)", err) ||
        !st->alloc_buf(st->d_vec_buf, st->vec_bytes, "cudaMalloc(dit_vec)", err) ||
        (f32_sz > 0 && !cuda_check(cudaMemcpyAsync(st->d_mat_f32_buf, mat_f32_arena.data(), f32_sz,
                                                   cudaMemcpyHostToDevice, st->stream),
                                   "cudaMemcpyAsync(dit_mat_f32)", err)) ||
        (f16_sz > 0 && !cuda_check(cudaMemcpyAsync(st->d_mat_f16_buf, mat_f16_arena.data(), f16_sz,
                                                   cudaMemcpyHostToDevice, st->stream),
                                   "cudaMemcpyAsync(dit_mat_f16)", err)) ||
        (vec_sz > 0 && !cuda_check(cudaMemcpyAsync(st->d_vec_buf, vec_arena.data(), vec_sz,
                                                   cudaMemcpyHostToDevice, st->stream),
                                   "cudaMemcpyAsync(dit_vec)", err)) ||
        !st->alloc_scratch(err) ||
        !cuda_check(cudaStreamSynchronize(st->stream), "cudaStreamSynchronize(dit_init)", err)) {
        delete st;
        return nullptr;
    }

    auto f32_mat_ptr = [&](size_t off) { return reinterpret_cast<const float*>(st->d_mat_f32_buf + off); };
    auto f16_mat_ptr = [&](size_t off) { return reinterpret_cast<const __half*>(st->d_mat_f16_buf + off); };
    auto vec_ptr = [&](size_t off) { return reinterpret_cast<const float*>(st->d_vec_buf + off); };

    st->in_proj_w = f32_mat_ptr(layout.in_proj_w.offset);
    st->in_proj_b = vec_ptr(layout.in_proj_b);
    st->final_w = f32_mat_ptr(layout.final_w.offset);
    st->final_b = vec_ptr(layout.final_b);
    st->blocks.resize(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        const auto& src = layout.blocks[static_cast<size_t>(l)];
        auto& dst = st->blocks[static_cast<size_t>(l)];
        dst.qkv_w = f16_mat_ptr(src.qkv_w.offset);
        dst.qkv_b = vec_ptr(src.qkv_b);
        dst.q_nw = vec_ptr(src.q_nw);
        dst.q_nb = vec_ptr(src.q_nb);
        dst.k_nw = vec_ptr(src.k_nw);
        dst.k_nb = vec_ptr(src.k_nb);
        dst.proj_w = f16_mat_ptr(src.proj_w.offset);
        dst.proj_b = vec_ptr(src.proj_b);
        dst.conv1_w = f16_mat_ptr(src.conv1_w.offset);
        dst.conv1_b = vec_ptr(src.conv1_b);
        dst.conv_ln_w = vec_ptr(src.conv_ln_w);
        dst.conv_ln_b = vec_ptr(src.conv_ln_b);
        dst.conv2_w = f16_mat_ptr(src.conv2_w.offset);
        dst.conv2_b = vec_ptr(src.conv2_b);
        dst.fc1_w = f16_mat_ptr(src.fc1_w.offset);
        dst.fc1_b = vec_ptr(src.fc1_b);
        dst.fc2_w = f16_mat_ptr(src.fc2_w.offset);
        dst.fc2_b = vec_ptr(src.fc2_b);
    }
    return st;
}

void t2w_dit_cuda_destroy(T2wDitCuda* state) {
    delete state;
}

size_t t2w_dit_cuda_alloc_bytes(const T2wDitCuda* state) {
    return state ? state->alloc_bytes : 0u;
}

void t2w_dit_cuda_set_graph_enabled(T2wDitCuda* state, bool enabled) {
    if (state) state->graph_enabled = enabled;
}

bool t2w_dit_cuda_init_prompt_cache(T2wDitCuda* state,
                                    const std::vector<float>& t_span,
                                    const std::vector<float>& ada_blocks,
                                    const std::vector<float>& ada_finals,
                                    bool upload_ada,
                                    const float* packed_cnn_cache,
                                    size_t cnn_floats,
                                    const float* packed_att_cache,
                                    size_t att_floats,
                                    int prompt_frames,
                                    int n_timesteps,
                                    std::string& err) {
    if (!state || !packed_cnn_cache || !packed_att_cache) {
        err = "T2wDitCuda: null state or prompt cache pointer";
        return false;
    }
    if (prompt_frames < 1 || prompt_frames > kMaxPromptFrames ||
        n_timesteps < 1 || n_timesteps > kMaxTimesteps) {
        err = "T2wDitCuda: prompt_frames or n_timesteps out of range";
        return false;
    }

    size_t num_slots = 0, exp_cnn_floats = 0, att_planes = 0, att_cap_dim = 0, exp_att_floats = 0;
    size_t exp_ada_blk = 0, exp_ada_fin = 0;
    const size_t cache_cap = static_cast<size_t>(prompt_frames) + kHistoryFrames;
    if (!checked_mul_size(static_cast<size_t>(n_timesteps), kNumLayers, num_slots) ||
        !checked_mul_size(num_slots, static_cast<size_t>(2 * kBatch * kConvPad * kHiddenDim), exp_cnn_floats) ||
        !checked_mul_size(num_slots, static_cast<size_t>(kBatch * kNumHeads), att_planes) ||
        !checked_mul_size(cache_cap, kKvDim, att_cap_dim) ||
        !checked_mul_size(att_planes, att_cap_dim, exp_att_floats) ||
        !checked_mul_size(num_slots, kAdaBlockDim, exp_ada_blk) ||
        !checked_mul_size(static_cast<size_t>(n_timesteps), kAdaFinalDim, exp_ada_fin)) {
        err = "T2wDitCuda: prompt cache size overflow";
        return false;
    }
    if (cnn_floats != exp_cnn_floats || att_floats != exp_att_floats ||
        t_span.size() != static_cast<size_t>(n_timesteps) + 1u ||
        ada_blocks.size() != exp_ada_blk || ada_finals.size() != exp_ada_fin) {
        err = "T2wDitCuda: prompt cache or adaLN buffer size mismatch";
        return false;
    }

    size_t cnn_bytes = 0, att_bytes = 0;
    if (!checked_mul_size(cnn_floats, sizeof(float), cnn_bytes) ||
        !checked_mul_size(att_floats, sizeof(__half), att_bytes)) {
        err = "T2wDitCuda: prompt cache byte size overflow";
        return false;
    }

    const bool need_ada_upload = upload_ada || !state->d_ada_buf || state->ada_n_timesteps != n_timesteps;
    state->free_prompt_buffers(/*keep_ada=*/!need_ada_upload);

    if (need_ada_upload) {
        size_t ada_blk_bytes = 0, ada_fin_bytes = 0;
        if (!checked_mul_size(ada_blocks.size(), sizeof(float), ada_blk_bytes) ||
            !checked_mul_size(ada_finals.size(), sizeof(float), ada_fin_bytes)) {
            err = "T2wDitCuda: adaLN byte size overflow";
            return false;
        }
        const size_t fin_off = align256(ada_blk_bytes);
        if (fin_off > std::numeric_limits<size_t>::max() - ada_fin_bytes) {
            err = "T2wDitCuda: adaLN arena size overflow";
            return false;
        }
        const size_t ada_total = std::max<size_t>(align256(fin_off + ada_fin_bytes), 256u);
        if (!state->alloc_buf(state->d_ada_buf, ada_total, "cudaMalloc(dit_ada)", err) ||
            !cuda_check(cudaMemcpyAsync(state->d_ada_buf, ada_blocks.data(), ada_blk_bytes,
                                        cudaMemcpyHostToDevice, state->stream),
                        "cudaMemcpyAsync(dit_ada_blocks)", err) ||
            !cuda_check(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(state->d_ada_buf) + fin_off,
                                        ada_finals.data(), ada_fin_bytes,
                                        cudaMemcpyHostToDevice, state->stream),
                        "cudaMemcpyAsync(dit_ada_finals)", err)) {
            state->ada_buf_bytes = state->d_ada_buf ? ada_total : 0u;
            state->free_prompt_buffers(/*keep_ada=*/false);
            return false;
        }
        state->ada_buf_bytes = ada_total;
        state->ada_final_base_bytes = fin_off;
        state->ada_n_timesteps = n_timesteps;
    }

    const size_t cnn_alloc = std::max<size_t>(align256(cnn_bytes), 256u);
    const size_t att_alloc = std::max<size_t>(align256(att_bytes), 256u);
    if (!state->alloc_buf(state->d_cnn_cache, cnn_alloc, "cudaMalloc(dit_cnn_cache)", err)) {
        state->free_prompt_buffers(/*keep_ada=*/false);
        return false;
    }
    if (!state->alloc_buf(state->d_base_cnn_cache, cnn_alloc, "cudaMalloc(dit_base_cnn_cache)", err)) {
        (void)cudaFree(state->d_cnn_cache);
        state->d_cnn_cache = nullptr;
        if (state->alloc_bytes >= cnn_alloc) state->alloc_bytes -= cnn_alloc;
        state->free_prompt_buffers(/*keep_ada=*/false);
        return false;
    }
    state->cnn_cache_bytes = cnn_alloc;

    if (!state->alloc_buf(state->d_att_cache, att_alloc, "cudaMalloc(dit_att_cache)", err)) {
        state->free_prompt_buffers(/*keep_ada=*/false);
        return false;
    }
    state->att_cache_bytes = att_alloc;

    if (!cuda_check(cudaMemcpyAsync(state->d_cnn_cache, packed_cnn_cache, cnn_bytes,
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(dit_cnn_cache)", err) ||
        !cuda_check(cudaMemcpyAsync(state->d_base_cnn_cache, state->d_cnn_cache, cnn_bytes,
                                    cudaMemcpyDeviceToDevice, state->stream),
                    "cudaMemcpyAsync(dit_base_cnn_cache)", err)) {
        state->free_prompt_buffers(/*keep_ada=*/false);
        return false;
    }

    constexpr size_t kAttUploadChunkElems = 4u * 1024u * 1024u;  // 8 MiB host staging buffer
    std::vector<__half> att_chunk;
    att_chunk.reserve(std::min(att_floats, kAttUploadChunkElems));
    for (size_t off = 0; off < att_floats; off += kAttUploadChunkElems) {
        const size_t n = std::min(kAttUploadChunkElems, att_floats - off);
        att_chunk.resize(n);
        for (size_t i = 0; i < n; ++i) {
            att_chunk[i] = cuda_detail::float_to_half_clamped(packed_att_cache[off + i]);
        }
        if (!cuda_check(cudaMemcpyAsync(state->d_att_cache + off, att_chunk.data(),
                                        n * sizeof(__half),
                                        cudaMemcpyHostToDevice, state->stream),
                        "cudaMemcpyAsync(dit_att_cache)", err) ||
            !cuda_check(cudaStreamSynchronize(state->stream),
                        "cudaStreamSynchronize(dit_att_cache_chunk)", err)) {
            state->free_prompt_buffers(/*keep_ada=*/false);
            return false;
        }
    }

    if (!cuda_check(cudaStreamSynchronize(state->stream), "cudaStreamSynchronize(dit_prompt_init)", err)) {
        state->free_prompt_buffers(/*keep_ada=*/false);
        return false;
    }

    state->t_span = t_span;
    state->prompt_frames = prompt_frames;
    state->n_timesteps = n_timesteps;
    state->cache_cap = static_cast<int>(cache_cap);
    state->cache_ready = true;
    return true;
}

bool t2w_dit_cuda_reset_to_prompt(T2wDitCuda* state, std::string& err) {
    if (!state || !state->cache_ready) return true;
    const size_t cnn_bytes = static_cast<size_t>(state->n_timesteps) * kNumLayers *
                             2u * kBatch * kConvPad * kHiddenDim * sizeof(float);
    if (!cuda_check(cudaMemcpyAsync(state->d_cnn_cache, state->d_base_cnn_cache, cnn_bytes,
                                    cudaMemcpyDeviceToDevice, state->stream),
                    "cudaMemcpyAsync(dit_reset_cnn)", err) ||
        !cuda_check(cudaStreamSynchronize(state->stream), "cudaStreamSynchronize(dit_reset_cnn)", err)) {
        return false;
    }
    return true;
}

bool t2w_dit_cuda_run_chunk(T2wDitCuda* state,
                            const float* x_init_tc,
                            const float* mu_tc,
                            const float* spk_proj,
                            int T,
                            int est_frames,
                            std::vector<float>& x_out_tc,
                            std::string& err) {
    if (!state || !state->cache_ready) {
        err = "T2wDitCuda: prompt cache not initialized";
        return false;
    }
    if (!x_init_tc || !mu_tc || !spk_proj) {
        err = "T2wDitCuda: null input pointer";
        return false;
    }
    if (T < 1 || T > kMaxChunkT) {
        err = "T2wDitCuda: invalid chunk length T=" + std::to_string(T);
        return false;
    }
    const int T_cache = est_frames;
    const int hist_len = est_frames - state->prompt_frames;
    if (T_cache < state->prompt_frames || T_cache > state->cache_cap ||
        hist_len < 0 || hist_len > kHistoryFrames) {
        err = "T2wDitCuda: invalid est_frames=" + std::to_string(est_frames);
        return false;
    }

    const size_t mel_bytes = static_cast<size_t>(T) * kMelDim * sizeof(float);
    if (!cuda_check(cudaMemcpyAsync(state->s_x, x_init_tc, mel_bytes,
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(dit_x_in)", err) ||
        !cuda_check(cudaMemcpyAsync(state->s_mu, mu_tc, mel_bytes,
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(dit_mu_in)", err) ||
        !cuda_check(cudaMemcpyAsync(state->s_spk, spk_proj, kMelDim * sizeof(float),
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(dit_spk_in)", err)) {
        return false;
    }

    bool ran_graph = false;
    if (state->graph_enabled) {
        const GraphKey key = std::make_tuple(T, T_cache, hist_len);
        cudaGraphExec_t exec = nullptr;
        auto it = state->graph_cache.find(key);
        if (it != state->graph_cache.end()) {
            exec = it->second;
        } else {
            exec = state->try_capture_graph(key, T, T_cache, hist_len);
        }
        if (exec) {
            if (!cuda_check(cudaGraphLaunch(exec, state->stream), "cudaGraphLaunch(dit)", err)) {
                return false;
            }
            ran_graph = true;
        }
    }
    if (!ran_graph) {
        if (!state->enqueue_dit_compute(T, T_cache, hist_len, err)) {
            return false;
        }
    }

    x_out_tc.resize(static_cast<size_t>(T) * kMelDim);
    if (!cuda_check(cudaMemcpyAsync(x_out_tc.data(), state->s_x, mel_bytes,
                                    cudaMemcpyDeviceToHost, state->stream),
                    "cudaMemcpyAsync(dit_x_out)", err) ||
        !cuda_check(cudaStreamSynchronize(state->stream), "cudaStreamSynchronize(dit_run)", err)) {
        return false;
    }
    return true;
}

}  // namespace strata_omni
