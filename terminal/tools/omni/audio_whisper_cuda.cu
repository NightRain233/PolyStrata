// terminal/tools/omni/audio_whisper_cuda.cu - NVIDIA CUDA/cuBLAS backend for AudioWhisper.
#include "audio_whisper_cuda.hpp"
#include "omni_cuda_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata_omni {

namespace {

using cuda_detail::align256;
using cuda_detail::checked_mul_size;
using cuda_detail::cublas_check;
using cuda_detail::cuda_check;
using cuda_detail::float_to_half_clamped;
using cuda_detail::gemm_f16_f32;
using cuda_detail::validate_mat_f16;
using cuda_detail::validate_vec_f32;
using cuda_detail::warp_sum_f32;

constexpr float kInvSqrt2 = 0.70710678118654752440f;

__global__ void wh_im2col_f32_to_f16_kernel(const float* __restrict__ in_f32,
                                            __half* __restrict__ out_f16,
                                            uint32_t T_in,
                                            uint32_t in_c,
                                            uint32_t T_out,
                                            uint32_t stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t kk = blockIdx.z;
    if (c >= in_c || t >= T_out || kk >= 3u) return;
    const int ti = static_cast<int>(t * stride + kk) - 1;
    const float v = (ti >= 0 && ti < static_cast<int>(T_in))
                        ? in_f32[static_cast<size_t>(ti) * in_c + c]
                        : 0.0f;
    out_f16[(static_cast<size_t>(t) * 3u + kk) * in_c + c] = float_to_half_clamped(v);
}

__global__ void wh_im2col_f16_to_f16_kernel(const __half* __restrict__ in_f16,
                                            __half* __restrict__ out_f16,
                                            uint32_t T_in,
                                            uint32_t in_c,
                                            uint32_t T_out,
                                            uint32_t stride) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t kk = blockIdx.z;
    if (c >= in_c || t >= T_out || kk >= 3u) return;
    const int ti = static_cast<int>(t * stride + kk) - 1;
    const __half v = (ti >= 0 && ti < static_cast<int>(T_in))
                         ? in_f16[static_cast<size_t>(ti) * in_c + c]
                         : __float2half_rn(0.0f);
    out_f16[(static_cast<size_t>(t) * 3u + kk) * in_c + c] = v;
}

__global__ void wh_add_pos_f32_kernel(float* __restrict__ x_f32,
                                      const float* __restrict__ pos_f32,
                                      uint32_t T,
                                      uint32_t D,
                                      uint32_t kv_len) {
    const uint32_t row = blockIdx.x;
    if (row >= T) return;
    const size_t xb = static_cast<size_t>(row) * D;
    const size_t pb = static_cast<size_t>(kv_len + row) * D;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        x_f32[xb + i] += pos_f32[pb + i];
    }
}

// 256 threads/block (8 warps); double-pass FP32 mean and variance matching Metal/CPU.
__global__ void wh_layernorm_f32_to_f16_kernel(const float* __restrict__ x_f32,
                                               const float* __restrict__ w_f32,
                                               const float* __restrict__ b_f32,
                                               __half* __restrict__ out_f16,
                                               uint32_t T,
                                               uint32_t D,
                                               float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= T) return;
    __shared__ float red[8];
    __shared__ float s_scalar;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * D;

    float sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        sum += x_f32[base + i];
    }
    sum = warp_sum_f32(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8u) ? red[lane] : 0.0f;
        total = warp_sum_f32(total);
        if (lane == 0) s_scalar = total / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_scalar;

    float var_sum = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float d = x_f32[base + i] - mean;
        var_sum += d * d;
    }
    var_sum = warp_sum_f32(var_sum);
    if (lane == 0) red[warp] = var_sum;
    __syncthreads();
    if (warp == 0) {
        float vtot = (lane < 8u) ? red[lane] : 0.0f;
        vtot = warp_sum_f32(vtot);
        if (lane == 0) s_scalar = rsqrtf(vtot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_scalar;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float v = (x_f32[base + i] - mean) * inv_std * w_f32[i] + b_f32[i];
        out_f16[base + i] = float_to_half_clamped(v);
    }
}

__global__ void wh_qkv_to_kvcache_kernel(float* __restrict__ q_f32,
                                         const float* __restrict__ k_f32,
                                         const float* __restrict__ v_f32,
                                         const float* __restrict__ qb_f32,
                                         const float* __restrict__ kb_f32,
                                         const float* __restrict__ vb_f32,
                                         __half* __restrict__ k_cache,
                                         __half* __restrict__ v_cache,
                                         uint32_t T,
                                         uint32_t D,
                                         uint32_t H,
                                         uint32_t HD,
                                         uint32_t kv_len,
                                         uint32_t n_ctx,
                                         uint32_t has_kb) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (t >= T || h >= H) return;
    const size_t src_base = static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
    const size_t dst_base = (static_cast<size_t>(h) * n_ctx + (kv_len + t)) * HD;
    const uint32_t c_base = h * HD;
    for (uint32_t d = threadIdx.x; d < HD; d += blockDim.x) {
        const uint32_t c = c_base + d;
        q_f32[src_base + d] += qb_f32[c];
        const float kb = (has_kb && kb_f32) ? kb_f32[c] : 0.0f;
        k_cache[dst_base + d] = float_to_half_clamped(k_f32[src_base + d] + kb);
        v_cache[dst_base + d] = float_to_half_clamped(v_f32[src_base + d] + vb_f32[c]);
    }
}

// 1 warp (32 threads) per (t, h), HD <= 128. Scalar registers prevent local-memory spills.
__global__ void wh_bidir_attn_f32_to_f16_kernel(const float* __restrict__ q_f32,
                                                const __half* __restrict__ k_cache,
                                                const __half* __restrict__ v_cache,
                                                __half* __restrict__ out_f16,
                                                uint32_t T,
                                                uint32_t D,
                                                uint32_t H,
                                                uint32_t HD,
                                                uint32_t total_len,
                                                uint32_t n_ctx,
                                                float scale) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (t >= T || h >= H) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const uint32_t d2 = lane + 64u;
    const uint32_t d3 = lane + 96u;
    const bool m0 = (d0 < HD);
    const bool m1 = (d1 < HD);
    const bool m2 = (d2 < HD);
    const bool m3 = (d3 < HD);

    const size_t q_base = static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD;
    const float q0 = m0 ? q_f32[q_base + d0] * scale : 0.0f;
    const float q1 = m1 ? q_f32[q_base + d1] * scale : 0.0f;
    const float q2 = m2 ? q_f32[q_base + d2] * scale : 0.0f;
    const float q3 = m3 ? q_f32[q_base + d3] * scale : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;
    const size_t kv_head_base = static_cast<size_t>(h) * n_ctx * HD;

    for (uint32_t k = 0; k < total_len; ++k) {
        const __half* kp = k_cache + kv_head_base + static_cast<size_t>(k) * HD;
        float dot_part = 0.0f;
        if (m0) dot_part += q0 * __half2float(kp[d0]);
        if (m1) dot_part += q1 * __half2float(kp[d1]);
        if (m2) dot_part += q2 * __half2float(kp[d2]);
        if (m3) dot_part += q3 * __half2float(kp[d3]);
        const float s = warp_sum_f32(dot_part);
        const float m_new = (k == 0u) ? s : fmaxf(m_val, s);
        const float alpha = (k == 0u) ? 0.0f : expf(m_val - m_new);
        const float p = expf(s - m_new);
        l_val = l_val * alpha + p;
        const __half* vp = v_cache + kv_head_base + static_cast<size_t>(k) * HD;
        if (m0) a0 = a0 * alpha + p * __half2float(vp[d0]);
        if (m1) a1 = a1 * alpha + p * __half2float(vp[d1]);
        if (m2) a2 = a2 * alpha + p * __half2float(vp[d2]);
        if (m3) a3 = a3 * alpha + p * __half2float(vp[d3]);
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    if (m0) out_f16[q_base + d0] = float_to_half_clamped(a0 * inv_l);
    if (m1) out_f16[q_base + d1] = float_to_half_clamped(a1 * inv_l);
    if (m2) out_f16[q_base + d2] = float_to_half_clamped(a2 * inv_l);
    if (m3) out_f16[q_base + d3] = float_to_half_clamped(a3 * inv_l);
}

__global__ void wh_add_res_bias_f32_kernel(float* __restrict__ x_f32,
                                           const float* __restrict__ y_f32,
                                           const float* __restrict__ b_f32,
                                           uint32_t T,
                                           uint32_t D) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= D || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * D + c;
    x_f32[idx] += y_f32[idx] + b_f32[c];
}

__global__ void wh_bias_gelu_erf_f32_to_f16_kernel(const float* __restrict__ in_f32,
                                                   const float* __restrict__ b_f32,
                                                   __half* __restrict__ out_f16,
                                                   uint32_t T,
                                                   uint32_t D) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= D || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * D + c;
    const float v = in_f32[idx] + b_f32[c];
    const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    out_f16[idx] = float_to_half_clamped(g);
}

__global__ void wh_bias_gelu_erf_f32_kernel(const float* __restrict__ in_f32,
                                            const float* __restrict__ b_f32,
                                            float* __restrict__ out_f32,
                                            uint32_t T,
                                            uint32_t D) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= D || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * D + c;
    const float v = in_f32[idx] + b_f32[c];
    out_f32[idx] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
}

__global__ void wh_bias_relu_f32_to_f16_kernel(const float* __restrict__ in_f32,
                                               const float* __restrict__ b_f32,
                                               __half* __restrict__ out_f16,
                                               uint32_t T,
                                               uint32_t D) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= D || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * D + c;
    const float v = in_f32[idx] + b_f32[c];
    out_f16[idx] = float_to_half_clamped(fmaxf(v, 0.0f));
}

__global__ void wh_bias_avgpool_f32_kernel(const float* __restrict__ in_f32,
                                           const float* __restrict__ b_f32,
                                           float* __restrict__ out_f32,
                                           uint32_t out_toks,
                                           uint32_t out_dim,
                                           uint32_t pool_step) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t o = blockIdx.y;
    if (c >= out_dim || o >= out_toks) return;
    const uint32_t t0 = o * pool_step;
    const float bv = b_f32[c];
    float sum = 0.0f;
    for (uint32_t j = 0; j < pool_step; ++j) {
        sum += in_f32[static_cast<size_t>(t0 + j) * out_dim + c] + bv;
    }
    out_f32[static_cast<size_t>(o) * out_dim + c] = sum / static_cast<float>(pool_step);
}

}  // namespace

class AudioWhisperCuda {
public:
    AudioWhisperConfig cfg;
    AudioWhisperCudaLayout layout;

    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int cuda_dev = -1;
    bool owns_shared_cuda = false;

    uint8_t* d_w_f16 = nullptr;
    uint8_t* d_w_f32 = nullptr;
    __half* d_kv_arena = nullptr;
    size_t kv_tensor_elems = 0;

    // Grow-only conv1/conv2 scratch (capacity in frames / halfs)
    int mel_cap = 0;
    size_t col_cap = 0;
    float* d_mel_f32 = nullptr;
    float* d_c1_f32 = nullptr;
    __half* d_c1_f16 = nullptr;
    __half* d_col_f16 = nullptr;

    // Grow-only transformer/projector scratch (capacity in tokens <= n_audio_ctx)
    int tok_cap = 0;
    float* d_x_f32 = nullptr;
    __half* d_ln_f16 = nullptr;
    float* d_q_f32 = nullptr;
    float* d_k_f32 = nullptr;
    float* d_v_f32 = nullptr;
    __half* d_attn_f16 = nullptr;
    float* d_o_f32 = nullptr;
    float* d_ff1_f32 = nullptr;
    __half* d_ff1_act_f16 = nullptr;
    float* d_p1_f32 = nullptr;
    __half* d_p1_act_f16 = nullptr;
    float* d_p2_f32 = nullptr;
    float* d_out_f32 = nullptr;

    size_t alloc_bytes = 0;

    ~AudioWhisperCuda() {
        free_mel_scratch();
        free_tok_scratch();
        if (d_kv_arena) { (void)cudaFree(d_kv_arena); d_kv_arena = nullptr; }
        if (d_w_f32) { (void)cudaFree(d_w_f32); d_w_f32 = nullptr; }
        if (d_w_f16) { (void)cudaFree(d_w_f16); d_w_f16 = nullptr; }
        if (owns_shared_cuda) {
            cuda_detail::release_shared_cuda(cuda_dev);
            owns_shared_cuda = false;
            cuda_dev = -1;
            blas = nullptr;
            stream = nullptr;
        }
        alloc_bytes = 0;
    }

    const __half* f16_ptr(size_t off) const {
        return reinterpret_cast<const __half*>(d_w_f16 + off);
    }

    const float* f32_ptr(size_t off) const {
        return reinterpret_cast<const float*>(d_w_f32 + off);
    }

    __half* k_cache(int layer) const {
        return d_kv_arena + static_cast<size_t>(layer) * 2u * kv_tensor_elems;
    }

    __half* v_cache(int layer) const {
        return d_kv_arena + (static_cast<size_t>(layer) * 2u + 1u) * kv_tensor_elems;
    }

    template <typename T>
    bool alloc_buf(T*& ptr, size_t bytes, const char* what, std::string& err) {
        const size_t real_bytes = std::max<size_t>(bytes, 256u);
        void* raw = nullptr;
        if (!cuda_check(cudaMalloc(&raw, real_bytes), what, err)) {
            ptr = nullptr;
            return false;
        }
        ptr = static_cast<T*>(raw);
        alloc_bytes += real_bytes;
        return true;
    }

    void free_mel_scratch() {
        auto drop = [&](auto*& p, size_t bytes) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
                const size_t real_bytes = std::max<size_t>(bytes, 256u);
                if (alloc_bytes >= real_bytes) alloc_bytes -= real_bytes;
            }
        };
        if (mel_cap > 0) {
            const size_t mc = static_cast<size_t>(mel_cap);
            drop(d_mel_f32, mc * cfg.n_mel * sizeof(float));
            drop(d_c1_f32, mc * cfg.d_model * sizeof(float));
            drop(d_c1_f16, mc * cfg.d_model * sizeof(__half));
            mel_cap = 0;
        }
        if (col_cap > 0) {
            drop(d_col_f16, col_cap * sizeof(__half));
            col_cap = 0;
        }
    }

    void free_tok_scratch() {
        auto drop = [&](auto*& p, size_t bytes) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
                const size_t real_bytes = std::max<size_t>(bytes, 256u);
                if (alloc_bytes >= real_bytes) alloc_bytes -= real_bytes;
            }
        };
        if (tok_cap > 0) {
            const size_t c = static_cast<size_t>(tok_cap);
            const size_t out_rows = c / static_cast<size_t>(cfg.pool_step) + 1u;
            drop(d_x_f32, c * cfg.d_model * sizeof(float));
            drop(d_ln_f16, c * cfg.d_model * sizeof(__half));
            drop(d_q_f32, c * cfg.d_model * sizeof(float));
            drop(d_k_f32, c * cfg.d_model * sizeof(float));
            drop(d_v_f32, c * cfg.d_model * sizeof(float));
            drop(d_attn_f16, c * cfg.d_model * sizeof(__half));
            drop(d_o_f32, c * cfg.d_model * sizeof(float));
            drop(d_ff1_f32, c * cfg.ffn_dim * sizeof(float));
            drop(d_ff1_act_f16, c * cfg.ffn_dim * sizeof(__half));
            drop(d_p1_f32, c * cfg.proj_hidden * sizeof(float));
            drop(d_p1_act_f16, c * cfg.proj_hidden * sizeof(__half));
            drop(d_p2_f32, c * cfg.out_dim * sizeof(float));
            drop(d_out_f32, out_rows * cfg.out_dim * sizeof(float));
            tok_cap = 0;
        }
    }

    bool ensure_mel_scratch(int n_frames, int T_tok, std::string& err) {
        size_t col1 = 0, col2 = 0, k1 = 0, k2 = 0;
        if (!checked_mul_size(3u, static_cast<size_t>(cfg.n_mel), k1) ||
            !checked_mul_size(3u, static_cast<size_t>(cfg.d_model), k2) ||
            !checked_mul_size(static_cast<size_t>(n_frames), k1, col1) ||
            !checked_mul_size(static_cast<size_t>(T_tok), k2, col2)) {
            err = "AudioWhisperCuda: im2col scratch size overflow";
            return false;
        }
        const size_t need_col = std::max(col1, col2);

        if (n_frames > mel_cap) {
            const size_t old_col = col_cap;
            free_mel_scratch();
            const int cap = std::max(n_frames, 256);
            const size_t mc = static_cast<size_t>(cap);
            size_t b_mel = 0, b_c1f = 0, b_c1h = 0;
            if (!checked_mul_size(mc, static_cast<size_t>(cfg.n_mel) * sizeof(float), b_mel) ||
                !checked_mul_size(mc, static_cast<size_t>(cfg.d_model) * sizeof(float), b_c1f) ||
                !checked_mul_size(mc, static_cast<size_t>(cfg.d_model) * sizeof(__half), b_c1h)) {
                err = "AudioWhisperCuda: mel scratch size overflow";
                return false;
            }
            const size_t target_col = std::max(need_col, old_col);
            size_t b_col = 0;
            if (!checked_mul_size(target_col, sizeof(__half), b_col)) {
                err = "AudioWhisperCuda: col scratch byte size overflow";
                return false;
            }
            mel_cap = cap;
            col_cap = target_col;
            if (!alloc_buf(d_mel_f32, b_mel, "cudaMalloc(wh_mel_f32)", err) ||
                !alloc_buf(d_c1_f32, b_c1f, "cudaMalloc(wh_c1_f32)", err) ||
                !alloc_buf(d_c1_f16, b_c1h, "cudaMalloc(wh_c1_f16)", err) ||
                !alloc_buf(d_col_f16, b_col, "cudaMalloc(wh_col_f16)", err)) {
                // Free any buffers that succeeded before failure without double-subtracting unset ptrs.
                auto safe_drop = [&](auto*& p, size_t bytes) {
                    if (p) {
                        (void)cudaFree(p);
                        p = nullptr;
                        const size_t rb = std::max<size_t>(bytes, 256u);
                        if (alloc_bytes >= rb) alloc_bytes -= rb;
                    }
                };
                safe_drop(d_mel_f32, b_mel);
                safe_drop(d_c1_f32, b_c1f);
                safe_drop(d_c1_f16, b_c1h);
                safe_drop(d_col_f16, b_col);
                mel_cap = 0;
                col_cap = 0;
                return false;
            }
            return true;
        }

        if (need_col > col_cap) {
            if (d_col_f16) {
                (void)cudaFree(d_col_f16);
                d_col_f16 = nullptr;
                const size_t rb = std::max<size_t>(col_cap * sizeof(__half), 256u);
                if (alloc_bytes >= rb) alloc_bytes -= rb;
                col_cap = 0;
            }
            size_t b_col = 0;
            if (!checked_mul_size(need_col, sizeof(__half), b_col)) {
                err = "AudioWhisperCuda: col scratch byte size overflow";
                return false;
            }
            if (!alloc_buf(d_col_f16, b_col, "cudaMalloc(wh_col_f16)", err)) {
                return false;
            }
            col_cap = need_col;
        }
        return true;
    }

    bool ensure_tok_scratch(int rows, std::string& err) {
        if (rows <= tok_cap) return true;
        free_tok_scratch();
        const int cap = std::min(cfg.n_audio_ctx, std::max(rows, 128));
        const size_t c = static_cast<size_t>(cap);
        const size_t out_rows = c / static_cast<size_t>(cfg.pool_step) + 1u;

        size_t b_x = 0, b_lnh = 0, b_ff = 0, b_ffh = 0, b_p1 = 0, b_p1h = 0, b_p2 = 0, b_out = 0;
        if (!checked_mul_size(c, static_cast<size_t>(cfg.d_model) * sizeof(float), b_x) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.d_model) * sizeof(__half), b_lnh) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.ffn_dim) * sizeof(float), b_ff) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.ffn_dim) * sizeof(__half), b_ffh) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.proj_hidden) * sizeof(float), b_p1) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.proj_hidden) * sizeof(__half), b_p1h) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.out_dim) * sizeof(float), b_p2) ||
            !checked_mul_size(out_rows, static_cast<size_t>(cfg.out_dim) * sizeof(float), b_out)) {
            err = "AudioWhisperCuda: token scratch size overflow";
            return false;
        }

        tok_cap = cap;
        if (!alloc_buf(d_x_f32, b_x, "cudaMalloc(wh_x_f32)", err) ||
            !alloc_buf(d_ln_f16, b_lnh, "cudaMalloc(wh_ln_f16)", err) ||
            !alloc_buf(d_q_f32, b_x, "cudaMalloc(wh_q_f32)", err) ||
            !alloc_buf(d_k_f32, b_x, "cudaMalloc(wh_k_f32)", err) ||
            !alloc_buf(d_v_f32, b_x, "cudaMalloc(wh_v_f32)", err) ||
            !alloc_buf(d_attn_f16, b_lnh, "cudaMalloc(wh_attn_f16)", err) ||
            !alloc_buf(d_o_f32, b_x, "cudaMalloc(wh_o_f32)", err) ||
            !alloc_buf(d_ff1_f32, b_ff, "cudaMalloc(wh_ff1_f32)", err) ||
            !alloc_buf(d_ff1_act_f16, b_ffh, "cudaMalloc(wh_ff1_act_f16)", err) ||
            !alloc_buf(d_p1_f32, b_p1, "cudaMalloc(wh_p1_f32)", err) ||
            !alloc_buf(d_p1_act_f16, b_p1h, "cudaMalloc(wh_p1_act_f16)", err) ||
            !alloc_buf(d_p2_f32, b_p2, "cudaMalloc(wh_p2_f32)", err) ||
            !alloc_buf(d_out_f32, b_out, "cudaMalloc(wh_out_f32)", err)) {
            free_tok_scratch();
            return false;
        }
        return true;
    }

    bool init(const AudioWhisperConfig& cfg_in,
              const std::vector<uint8_t>& f16_arena,
              const std::vector<uint8_t>& f32_arena,
              const AudioWhisperCudaLayout& layout_in,
              std::string& err) {
        cfg = cfg_in;
        layout = layout_in;

        if (cfg.d_model < 1 || cfg.n_layers < 1 || cfg.n_heads < 1 || cfg.head_dim < 1 ||
            cfg.head_dim > 128 || static_cast<int64_t>(cfg.n_heads) * cfg.head_dim != cfg.d_model ||
            cfg.ffn_dim < 1 || cfg.n_mel < 1 || cfg.n_audio_ctx < 1 || cfg.pool_step < 1 ||
            cfg.proj_hidden < 1 || cfg.out_dim < 1 ||
            cfg.n_mel > std::numeric_limits<int>::max() / 3 ||
            cfg.d_model > std::numeric_limits<int>::max() / 3) {
            err = "AudioWhisperCuda: invalid configuration dimensions";
            return false;
        }
        if (layout.blocks.size() != static_cast<size_t>(cfg.n_layers)) {
            err = "AudioWhisperCuda: block layout count mismatch";
            return false;
        }

        const size_t f16_sz = f16_arena.size();
        const size_t f32_sz = f32_arena.size();
        const int conv1_k = 3 * cfg.n_mel;
        const int conv2_k = 3 * cfg.d_model;
        if (!validate_mat_f16(layout.conv1_w.offset, layout.conv1_w.rows, layout.conv1_w.cols,
                              cfg.d_model, conv1_k, f16_sz, "conv1_w", err) ||
            !validate_mat_f16(layout.conv2_w.offset, layout.conv2_w.rows, layout.conv2_w.cols,
                              cfg.d_model, conv2_k, f16_sz, "conv2_w", err) ||
            !validate_vec_f32(layout.conv1_b, cfg.d_model, f32_sz, "conv1_b", err) ||
            !validate_vec_f32(layout.conv2_b, cfg.d_model, f32_sz, "conv2_b", err) ||
            !validate_vec_f32(layout.pos_embd, static_cast<size_t>(cfg.n_audio_ctx) * cfg.d_model, f32_sz, "pos_embd", err) ||
            !validate_vec_f32(layout.ln_post_w, cfg.d_model, f32_sz, "ln_post_w", err) ||
            !validate_vec_f32(layout.ln_post_b, cfg.d_model, f32_sz, "ln_post_b", err) ||
            !validate_mat_f16(layout.proj1_w.offset, layout.proj1_w.rows, layout.proj1_w.cols,
                              cfg.proj_hidden, cfg.d_model, f16_sz, "proj1_w", err) ||
            !validate_vec_f32(layout.proj1_b, cfg.proj_hidden, f32_sz, "proj1_b", err) ||
            !validate_mat_f16(layout.proj2_w.offset, layout.proj2_w.rows, layout.proj2_w.cols,
                              cfg.out_dim, cfg.proj_hidden, f16_sz, "proj2_w", err) ||
            !validate_vec_f32(layout.proj2_b, cfg.out_dim, f32_sz, "proj2_b", err)) {
            return false;
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& b = layout.blocks[static_cast<size_t>(l)];
            if (!validate_vec_f32(b.attn_ln_w, cfg.d_model, f32_sz, "attn_ln_w", err) ||
                !validate_vec_f32(b.attn_ln_b, cfg.d_model, f32_sz, "attn_ln_b", err) ||
                !validate_mat_f16(b.q_w.offset, b.q_w.rows, b.q_w.cols, cfg.d_model, cfg.d_model, f16_sz, "q_w", err) ||
                !validate_vec_f32(b.q_b, cfg.d_model, f32_sz, "q_b", err) ||
                !validate_mat_f16(b.k_w.offset, b.k_w.rows, b.k_w.cols, cfg.d_model, cfg.d_model, f16_sz, "k_w", err) ||
                (b.has_k_bias && !validate_vec_f32(b.k_b, cfg.d_model, f32_sz, "k_b", err)) ||
                !validate_mat_f16(b.v_w.offset, b.v_w.rows, b.v_w.cols, cfg.d_model, cfg.d_model, f16_sz, "v_w", err) ||
                !validate_vec_f32(b.v_b, cfg.d_model, f32_sz, "v_b", err) ||
                !validate_mat_f16(b.out_w.offset, b.out_w.rows, b.out_w.cols, cfg.d_model, cfg.d_model, f16_sz, "out_w", err) ||
                !validate_vec_f32(b.out_b, cfg.d_model, f32_sz, "out_b", err) ||
                !validate_vec_f32(b.mlp_ln_w, cfg.d_model, f32_sz, "mlp_ln_w", err) ||
                !validate_vec_f32(b.mlp_ln_b, cfg.d_model, f32_sz, "mlp_ln_b", err) ||
                !validate_mat_f16(b.mlp0_w.offset, b.mlp0_w.rows, b.mlp0_w.cols, cfg.ffn_dim, cfg.d_model, f16_sz, "mlp0_w", err) ||
                !validate_vec_f32(b.mlp0_b, cfg.ffn_dim, f32_sz, "mlp0_b", err) ||
                !validate_mat_f16(b.mlp2_w.offset, b.mlp2_w.rows, b.mlp2_w.cols, cfg.d_model, cfg.ffn_dim, f16_sz, "mlp2_w", err) ||
                !validate_vec_f32(b.mlp2_b, cfg.d_model, f32_sz, "mlp2_b", err)) {
                return false;
            }
        }

        if (!cuda_detail::acquire_shared_cuda(stream, blas, cuda_dev, err)) {
            return false;
        }
        owns_shared_cuda = true;

        const size_t f16_len = std::max<size_t>(align256(f16_arena.size()), 256u);
        const size_t f32_len = std::max<size_t>(align256(f32_arena.size()), 256u);
        if (!alloc_buf(d_w_f16, f16_len, "cudaMalloc(wh_w_f16)", err) ||
            !alloc_buf(d_w_f32, f32_len, "cudaMalloc(wh_w_f32)", err)) {
            return false;
        }
        if (!f16_arena.empty() &&
            !cuda_check(cudaMemcpyAsync(d_w_f16, f16_arena.data(), f16_arena.size(),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(wh_w_f16)", err)) {
            return false;
        }
        if (!f32_arena.empty() &&
            !cuda_check(cudaMemcpyAsync(d_w_f32, f32_arena.data(), f32_arena.size(),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(wh_w_f32)", err)) {
            return false;
        }

        size_t kv_hc = 0, kv_bytes = 0, kv_total_tensors = 0;
        if (!checked_mul_size(static_cast<size_t>(cfg.n_heads), static_cast<size_t>(cfg.n_audio_ctx), kv_hc) ||
            !checked_mul_size(kv_hc, static_cast<size_t>(cfg.head_dim), kv_tensor_elems) ||
            !checked_mul_size(static_cast<size_t>(cfg.n_layers), 2u, kv_total_tensors) ||
            !checked_mul_size(kv_total_tensors, kv_tensor_elems, kv_hc) ||
            !checked_mul_size(kv_hc, sizeof(__half), kv_bytes)) {
            err = "AudioWhisperCuda: KV cache size overflow";
            return false;
        }
        if (!alloc_buf(d_kv_arena, kv_bytes, "cudaMalloc(wh_kv_arena)", err)) {
            return false;
        }

        const int init_mel_frames = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(cfg.n_audio_ctx) * 2, 256));
        if (!ensure_tok_scratch(std::min(cfg.n_audio_ctx, 128), err) ||
            !ensure_mel_scratch(init_mel_frames, std::min(cfg.n_audio_ctx, 128), err)) {
            return false;
        }

        return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(wh_init)", err);
    }

    bool encode(const float* mel_f32,
                int n_frames,
                int kv_len,
                int out_toks,
                std::vector<float>& out_embd,
                std::string& err) {
        out_embd.clear();
        if (!mel_f32 || n_frames < 1) {
            err = "AudioWhisperCuda: invalid mel input";
            return false;
        }
        const int64_t T1_64 = n_frames;
        const int64_t T_tok_64 = (T1_64 + 2 - 3) / 2 + 1;
        if (T_tok_64 < 1 || T_tok_64 > cfg.n_audio_ctx) {
            err = "AudioWhisperCuda: T_tok out of range (" + std::to_string(T_tok_64) + ")";
            return false;
        }
        if (kv_len < 0 || static_cast<int64_t>(kv_len) + T_tok_64 > cfg.n_audio_ctx) {
            err = "AudioWhisperCuda: kv_len + T_tok exceeds n_audio_ctx";
            return false;
        }
        if (out_toks <= 0 || static_cast<int64_t>(out_toks) * cfg.pool_step > T_tok_64) {
            err = "AudioWhisperCuda: invalid out_toks (" + std::to_string(out_toks) + ")";
            return false;
        }
        const int T1 = static_cast<int>(T1_64);
        const int T_tok = static_cast<int>(T_tok_64);
        if (T1 > 65535 || T_tok > 65535 || out_toks > 65535 || cfg.n_heads > 65535) {
            err = "AudioWhisperCuda: grid Y dimension exceeds CUDA limit";
            return false;
        }
        if (!ensure_mel_scratch(n_frames, T_tok, err) || !ensure_tok_scratch(T_tok, err)) {
            return false;
        }

        const uint32_t D = static_cast<uint32_t>(cfg.d_model);
        const uint32_t H = static_cast<uint32_t>(cfg.n_heads);
        const uint32_t HD = static_cast<uint32_t>(cfg.head_dim);
        const uint32_t FF = static_cast<uint32_t>(cfg.ffn_dim);
        const uint32_t PH = static_cast<uint32_t>(cfg.proj_hidden);
        const uint32_t OD = static_cast<uint32_t>(cfg.out_dim);
        const uint32_t NM = static_cast<uint32_t>(cfg.n_mel);
        const uint32_t T1_u = static_cast<uint32_t>(T1);
        const uint32_t T_u = static_cast<uint32_t>(T_tok);
        const uint32_t n_ctx_u = static_cast<uint32_t>(cfg.n_audio_ctx);
        const uint32_t kv_u = static_cast<uint32_t>(kv_len);
        const uint32_t total_len_u = kv_u + T_u;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        const size_t mel_bytes = static_cast<size_t>(n_frames) * cfg.n_mel * sizeof(float);
        if (!cuda_check(cudaMemcpyAsync(d_mel_f32, mel_f32, mel_bytes, cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(wh_mel_h2d)", err)) {
            return false;
        }

        // 1. Conv1 (k=3, pad=1, stride=1) -> bias + GELU(erf) -> F16 [T1, d_model]
        {
            const dim3 grid_i1((NM + 255u) / 256u, T1_u, 3u);
            wh_im2col_f32_to_f16_kernel<<<grid_i1, 256, 0, stream>>>(
                d_mel_f32, d_col_f16, T1_u, NM, T1_u, 1u);
            if (!cuda_check(cudaGetLastError(), "wh_im2col_f32_to_f16", err)) return false;

            if (!gemm_f16_f32(blas, T1, cfg.d_model, 3 * cfg.n_mel,
                              d_col_f16, f16_ptr(layout.conv1_w.offset), d_c1_f32, 0.0f, err)) {
                return false;
            }

            const dim3 grid_g1((D + 255u) / 256u, T1_u, 1u);
            wh_bias_gelu_erf_f32_to_f16_kernel<<<grid_g1, 256, 0, stream>>>(
                d_c1_f32, f32_ptr(layout.conv1_b), d_c1_f16, T1_u, D);
            if (!cuda_check(cudaGetLastError(), "wh_bias_gelu_erf_f32_to_f16(conv1)", err)) return false;
        }

        // 2. Conv2 (k=3, pad=1, stride=2) -> bias + GELU(erf) -> FP32 [T_tok, d_model] + pos_embd
        {
            const dim3 grid_i2((D + 255u) / 256u, T_u, 3u);
            wh_im2col_f16_to_f16_kernel<<<grid_i2, 256, 0, stream>>>(
                d_c1_f16, d_col_f16, T1_u, D, T_u, 2u);
            if (!cuda_check(cudaGetLastError(), "wh_im2col_f16_to_f16", err)) return false;

            if (!gemm_f16_f32(blas, T_tok, cfg.d_model, 3 * cfg.d_model,
                              d_col_f16, f16_ptr(layout.conv2_w.offset), d_x_f32, 0.0f, err)) {
                return false;
            }

            const dim3 grid_g2((D + 255u) / 256u, T_u, 1u);
            wh_bias_gelu_erf_f32_kernel<<<grid_g2, 256, 0, stream>>>(
                d_x_f32, f32_ptr(layout.conv2_b), d_x_f32, T_u, D);
            if (!cuda_check(cudaGetLastError(), "wh_bias_gelu_erf_f32(conv2)", err)) return false;

            wh_add_pos_f32_kernel<<<T_u, 256, 0, stream>>>(
                d_x_f32, f32_ptr(layout.pos_embd), T_u, D, kv_u);
            if (!cuda_check(cudaGetLastError(), "wh_add_pos_f32", err)) return false;
        }

        const dim3 grid_td((D + 255u) / 256u, T_u, 1u);
        const dim3 grid_tf((FF + 255u) / 256u, T_u, 1u);
        const dim3 grid_th(T_u, H, 1u);
        const uint32_t qkv_blk = std::max(1u, std::min(HD, 256u));

        // 3. Transformer layers
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& blk = layout.blocks[static_cast<size_t>(l)];
            __half* kc = k_cache(l);
            __half* vc = v_cache(l);

            wh_layernorm_f32_to_f16_kernel<<<T_u, 256, 0, stream>>>(
                d_x_f32, f32_ptr(blk.attn_ln_w), f32_ptr(blk.attn_ln_b), d_ln_f16, T_u, D, cfg.ln_eps);
            if (!cuda_check(cudaGetLastError(), "wh_layernorm(attn)", err)) return false;

            if (!gemm_f16_f32(blas, T_tok, cfg.d_model, cfg.d_model,
                              d_ln_f16, f16_ptr(blk.q_w.offset), d_q_f32, 0.0f, err) ||
                !gemm_f16_f32(blas, T_tok, cfg.d_model, cfg.d_model,
                              d_ln_f16, f16_ptr(blk.k_w.offset), d_k_f32, 0.0f, err) ||
                !gemm_f16_f32(blas, T_tok, cfg.d_model, cfg.d_model,
                              d_ln_f16, f16_ptr(blk.v_w.offset), d_v_f32, 0.0f, err)) {
                return false;
            }

            wh_qkv_to_kvcache_kernel<<<grid_th, qkv_blk, 0, stream>>>(
                d_q_f32, d_k_f32, d_v_f32,
                f32_ptr(blk.q_b), blk.has_k_bias ? f32_ptr(blk.k_b) : nullptr, f32_ptr(blk.v_b),
                kc, vc, T_u, D, H, HD, kv_u, n_ctx_u, blk.has_k_bias ? 1u : 0u);
            if (!cuda_check(cudaGetLastError(), "wh_qkv_to_kvcache", err)) return false;

            wh_bidir_attn_f32_to_f16_kernel<<<grid_th, 32, 0, stream>>>(
                d_q_f32, kc, vc, d_attn_f16, T_u, D, H, HD, total_len_u, n_ctx_u, attn_scale);
            if (!cuda_check(cudaGetLastError(), "wh_bidir_attn_f32_to_f16", err)) return false;

            if (!gemm_f16_f32(blas, T_tok, cfg.d_model, cfg.d_model,
                              d_attn_f16, f16_ptr(blk.out_w.offset), d_o_f32, 0.0f, err)) {
                return false;
            }

            wh_add_res_bias_f32_kernel<<<grid_td, 256, 0, stream>>>(
                d_x_f32, d_o_f32, f32_ptr(blk.out_b), T_u, D);
            if (!cuda_check(cudaGetLastError(), "wh_add_res_bias(attn)", err)) return false;

            wh_layernorm_f32_to_f16_kernel<<<T_u, 256, 0, stream>>>(
                d_x_f32, f32_ptr(blk.mlp_ln_w), f32_ptr(blk.mlp_ln_b), d_ln_f16, T_u, D, cfg.ln_eps);
            if (!cuda_check(cudaGetLastError(), "wh_layernorm(mlp)", err)) return false;

            if (!gemm_f16_f32(blas, T_tok, cfg.ffn_dim, cfg.d_model,
                              d_ln_f16, f16_ptr(blk.mlp0_w.offset), d_ff1_f32, 0.0f, err)) {
                return false;
            }

            wh_bias_gelu_erf_f32_to_f16_kernel<<<grid_tf, 256, 0, stream>>>(
                d_ff1_f32, f32_ptr(blk.mlp0_b), d_ff1_act_f16, T_u, FF);
            if (!cuda_check(cudaGetLastError(), "wh_bias_gelu_erf_f32_to_f16(mlp)", err)) return false;

            if (!gemm_f16_f32(blas, T_tok, cfg.d_model, cfg.ffn_dim,
                              d_ff1_act_f16, f16_ptr(blk.mlp2_w.offset), d_o_f32, 0.0f, err)) {
                return false;
            }

            wh_add_res_bias_f32_kernel<<<grid_td, 256, 0, stream>>>(
                d_x_f32, d_o_f32, f32_ptr(blk.mlp2_b), T_u, D);
            if (!cuda_check(cudaGetLastError(), "wh_add_res_bias(mlp)", err)) return false;
        }

        // 4. ln_post -> proj1 + ReLU -> proj2 -> bias + avg_pool_1d
        wh_layernorm_f32_to_f16_kernel<<<T_u, 256, 0, stream>>>(
            d_x_f32, f32_ptr(layout.ln_post_w), f32_ptr(layout.ln_post_b), d_ln_f16, T_u, D, cfg.ln_eps);
        if (!cuda_check(cudaGetLastError(), "wh_layernorm(post)", err)) return false;

        if (!gemm_f16_f32(blas, T_tok, cfg.proj_hidden, cfg.d_model,
                          d_ln_f16, f16_ptr(layout.proj1_w.offset), d_p1_f32, 0.0f, err)) {
            return false;
        }

        const dim3 grid_tp((PH + 255u) / 256u, T_u, 1u);
        wh_bias_relu_f32_to_f16_kernel<<<grid_tp, 256, 0, stream>>>(
            d_p1_f32, f32_ptr(layout.proj1_b), d_p1_act_f16, T_u, PH);
        if (!cuda_check(cudaGetLastError(), "wh_bias_relu_f32_to_f16", err)) return false;

        if (!gemm_f16_f32(blas, T_tok, cfg.out_dim, cfg.proj_hidden,
                          d_p1_act_f16, f16_ptr(layout.proj2_w.offset), d_p2_f32, 0.0f, err)) {
            return false;
        }

        const dim3 grid_pool((OD + 255u) / 256u, static_cast<uint32_t>(out_toks), 1u);
        wh_bias_avgpool_f32_kernel<<<grid_pool, 256, 0, stream>>>(
            d_p2_f32, f32_ptr(layout.proj2_b), d_out_f32,
            static_cast<uint32_t>(out_toks), OD, static_cast<uint32_t>(cfg.pool_step));
        if (!cuda_check(cudaGetLastError(), "wh_bias_avgpool_f32", err)) return false;

        // 5. Async D2H + synchronize
        const size_t out_elems = static_cast<size_t>(out_toks) * cfg.out_dim;
        out_embd.resize(out_elems);
        if (!cuda_check(cudaMemcpyAsync(out_embd.data(), d_out_f32, out_elems * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync(wh_out_d2h)", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(wh_encode)", err)) {
            out_embd.clear();
            return false;
        }
        return true;
    }
};

bool audio_whisper_cuda_is_available() {
    return cuda_detail::cuda_available();
}

bool audio_whisper_cuda_mem_info(size_t& free_b, size_t& total_b) {
    return cuda_detail::query_vram_bytes(free_b, total_b);
}

AudioWhisperCuda* audio_whisper_cuda_create(const AudioWhisperConfig& cfg,
                                            const std::vector<uint8_t>& f16_arena,
                                            const std::vector<uint8_t>& f32_arena,
                                            const AudioWhisperCudaLayout& layout,
                                            std::string& err) {
    auto* state = new AudioWhisperCuda();
    if (!state->init(cfg, f16_arena, f32_arena, layout, err)) {
        delete state;
        return nullptr;
    }
    return state;
}

void audio_whisper_cuda_destroy(AudioWhisperCuda* state) {
    delete state;
}

size_t audio_whisper_cuda_alloc_bytes(const AudioWhisperCuda* state) {
    return state ? state->alloc_bytes : 0u;
}

bool audio_whisper_cuda_encode(AudioWhisperCuda* state,
                               const float* mel_f32,
                               int n_frames,
                               int kv_len,
                               int out_toks,
                               std::vector<float>& out_embd,
                               std::string& err) {
    if (!state) {
        err = "AudioWhisperCuda: null state";
        return false;
    }
    return state->encode(mel_f32, n_frames, kv_len, out_toks, out_embd, err);
}

}  // namespace strata_omni
