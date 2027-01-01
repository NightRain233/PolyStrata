// terminal/tools/omni/tts_llama_cuda.cu - NVIDIA CUDA/cuBLAS backend for TtsLlama (20L Llama).
#include "omni_cuda_internal.hpp"
#include "tts_llama_cuda.hpp"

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

// 256 threads/block (8 warps); supports row_offset so final-token norm needs no copy.
__global__ void tts_rmsnorm_f32_kernel(const float* __restrict__ x_f32,
                                       const float* __restrict__ w_f32,
                                       float* __restrict__ out_f32,
                                       uint32_t M,
                                       uint32_t D,
                                       uint32_t row_offset,
                                       float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= M) return;
    __shared__ float red[8];
    __shared__ float s_inv;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const size_t src_base = static_cast<size_t>(row_offset + row) * D;
    const size_t dst_base = static_cast<size_t>(row) * D;

    float ss = 0.0f;
    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float v = x_f32[src_base + i];
        ss += v * v;
    }
    ss = warp_sum_f32(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8u) ? red[lane] : 0.0f;
        total = warp_sum_f32(total);
        if (lane == 0) s_inv = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        out_f32[dst_base + i] = x_f32[src_base + i] * inv * w_f32[i];
    }
}

__global__ void tts_f32_to_f16_clamped_kernel(const float* __restrict__ in_f32,
                                              __half* __restrict__ out_f16,
                                              uint32_t rows,
                                              uint32_t cols) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= cols || r >= rows) return;
    const size_t idx = static_cast<size_t>(r) * cols + c;
    out_f16[idx] = float_to_half_clamped(in_f32[idx]);
}

// 4 warps (128 threads) per block, 1 warp per output row.
// Full FP32-activation matvec matching Metal/CPU 1:1 for M <= 16 and logits head.
__global__ void tts_matvec_f16_f32_kernel(const float* __restrict__ x_f32,
                                          const __half* __restrict__ w_f16,
                                          float* __restrict__ y_f32,
                                          uint32_t M,
                                          uint32_t N,
                                          uint32_t K,
                                          uint32_t add_res) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;

    const float* xrow = x_f32 + static_cast<size_t>(m) * K;
    const __half* wrow = w_f16 + static_cast<size_t>(row) * K;
    float sum = 0.0f;

    if ((K & 3u) == 0u) {
        const uint32_t k4_end = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xrow);
        const uint2* w4 = reinterpret_cast<const uint2*>(wrow);
        for (uint32_t i = lane; i < k4_end; i += 32u) {
            const float4 xv = x4[i];
            const uint2 wr = w4[i];
            __half2 h01, h23;
            std::memcpy(&h01, &wr.x, sizeof(h01));
            std::memcpy(&h23, &wr.y, sizeof(h23));
            const float2 w01 = __half22float2(h01);
            const float2 w23 = __half22float2(h23);
            sum += xv.x * w01.x + xv.y * w01.y + xv.z * w23.x + xv.w * w23.y;
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            sum += xrow[k] * __half2float(wrow[k]);
        }
    }

    const float acc = warp_sum_f32(sum);
    if (lane == 0) {
        const size_t out_idx = static_cast<size_t>(m) * N + row;
        if (add_res) {
            y_f32[out_idx] += acc;
        } else {
            y_f32[out_idx] = acc;
        }
    }
}

// Pairwise (GGML_ROPE_TYPE_NORMAL) RoPE on (2p, 2p+1) + KV cache store (supports GQA KVH <= H).
__global__ void tts_rope_kv_f32_kernel(float* __restrict__ q_f32,
                                       const float* __restrict__ k_f32,
                                       const float* __restrict__ v_f32,
                                       const float* __restrict__ inv_freq,
                                       __half* __restrict__ k_cache,
                                       __half* __restrict__ v_cache,
                                       uint32_t M,
                                       uint32_t n_head,
                                       uint32_t n_kv_head,
                                       uint32_t HD,
                                       uint32_t n_past,
                                       uint32_t n_ctx) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (t >= M) return;
    const uint32_t pos = n_past + t;
    const uint32_t half_hd = HD >> 1;
    const uint32_t q_dim = n_head * HD;
    const uint32_t kv_dim = n_kv_head * HD;

    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (uint32_t p = threadIdx.x; p < half_hd; p += blockDim.x) {
        const double ang_d = static_cast<double>(pos) * static_cast<double>(inv_freq[p]);
        const float ang_r = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
        float s = 0.0f;
        float c = 0.0f;
        __sincosf(ang_r, &s, &c);
        if (h < n_head) {
            const size_t qb = static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * HD + 2u * p;
            const float q0 = q_f32[qb];
            const float q1 = q_f32[qb + 1u];
            q_f32[qb] = q0 * c - q1 * s;
            q_f32[qb + 1u] = q0 * s + q1 * c;
        }
        if (h < n_kv_head) {
            const size_t kb = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(h) * HD + 2u * p;
            const size_t dst = (static_cast<size_t>(h) * n_ctx + pos) * HD + 2u * p;
            const float k0 = k_f32[kb];
            const float k1 = k_f32[kb + 1u];
            k_cache[dst] = float_to_half_clamped(k0 * c - k1 * s);
            k_cache[dst + 1u] = float_to_half_clamped(k0 * s + k1 * c);
            v_cache[dst] = float_to_half_clamped(v_f32[kb]);
            v_cache[dst + 1u] = float_to_half_clamped(v_f32[kb + 1u]);
        }
    }
}

// 1 warp (32 threads) per (t, h), HD <= 128, GQA kv_h = (h * KVH) / H.
// Scalar registers prevent local-memory spills.
__global__ void tts_causal_attn_f32_kernel(const float* __restrict__ q_f32,
                                           const __half* __restrict__ k_cache,
                                           const __half* __restrict__ v_cache,
                                           float* __restrict__ out_f32,
                                           uint32_t M,
                                           uint32_t n_head,
                                           uint32_t n_kv_head,
                                           uint32_t HD,
                                           uint32_t n_past,
                                           uint32_t n_ctx,
                                           float scale) {
    const uint32_t t = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (t >= M || h >= n_head) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const uint32_t d2 = lane + 64u;
    const uint32_t d3 = lane + 96u;
    const bool m0 = (d0 < HD);
    const bool m1 = (d1 < HD);
    const bool m2 = (d2 < HD);
    const bool m3 = (d3 < HD);

    const uint32_t q_dim = n_head * HD;
    const size_t q_base = static_cast<size_t>(t) * q_dim + static_cast<size_t>(h) * HD;
    const float q0 = m0 ? q_f32[q_base + d0] * scale : 0.0f;
    const float q1 = m1 ? q_f32[q_base + d1] * scale : 0.0f;
    const float q2 = m2 ? q_f32[q_base + d2] * scale : 0.0f;
    const float q3 = m3 ? q_f32[q_base + d3] * scale : 0.0f;

    const uint32_t kv_h = (h * n_kv_head) / n_head;
    const size_t kv_head_base = static_cast<size_t>(kv_h) * n_ctx * HD;
    const uint32_t k_end = n_past + t + 1u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t k = 0; k < k_end; ++k) {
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
    if (m0) out_f32[q_base + d0] = a0 * inv_l;
    if (m1) out_f32[q_base + d1] = a1 * inv_l;
    if (m2) out_f32[q_base + d2] = a2 * inv_l;
    if (m3) out_f32[q_base + d3] = a3 * inv_l;
}

__global__ void tts_swiglu_f32_kernel(float* __restrict__ gate_f32,
                                      const float* __restrict__ up_f32,
                                      uint32_t M,
                                      uint32_t FF) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (c >= FF || m >= M) return;
    const size_t idx = static_cast<size_t>(m) * FF + c;
    const float g = gate_f32[idx];
    const float silu = g / (1.0f + expf(-g));
    gate_f32[idx] = silu * up_f32[idx];
}

}  // namespace

class TtsLlamaCuda {
public:
    TtsLlamaConfig cfg;
    TtsLlamaCudaLayout layout;

    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int cuda_dev = -1;
    bool owns_shared_cuda = false;

    uint8_t* d_w_f16 = nullptr;
    uint8_t* d_w_f32 = nullptr;
    __half* d_kv_arena = nullptr;
    size_t kv_tensor_elems = 0;

    int scratch_cap = 0;
    float* d_x_f32 = nullptr;
    float* d_xn_f32 = nullptr;
    float* d_q_f32 = nullptr;
    float* d_k_f32 = nullptr;
    float* d_v_f32 = nullptr;
    float* d_attn_f32 = nullptr;
    float* d_gate_f32 = nullptr;
    float* d_up_f32 = nullptr;
    __half* d_act_f16 = nullptr;  // [cap, max(n_embd, n_ff)] shared for M > 16 cuBLAS prefill
    float* d_logits_f32 = nullptr;

    size_t alloc_bytes = 0;

    ~TtsLlamaCuda() {
        free_scratch();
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

    void free_scratch() {
        auto drop = [&](auto*& p, size_t bytes) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
                const size_t rb = std::max<size_t>(bytes, 256u);
                if (alloc_bytes >= rb) alloc_bytes -= rb;
            }
        };
        if (scratch_cap > 0) {
            const size_t c = static_cast<size_t>(scratch_cap);
            const size_t kv_dim = static_cast<size_t>(cfg.n_kv_head) * cfg.head_dim;
            const size_t act_cols = static_cast<size_t>(std::max(cfg.n_embd, cfg.n_ff));
            drop(d_x_f32, c * cfg.n_embd * sizeof(float));
            drop(d_xn_f32, c * cfg.n_embd * sizeof(float));
            drop(d_q_f32, c * cfg.n_embd * sizeof(float));
            drop(d_k_f32, c * kv_dim * sizeof(float));
            drop(d_v_f32, c * kv_dim * sizeof(float));
            drop(d_attn_f32, c * cfg.n_embd * sizeof(float));
            drop(d_gate_f32, c * cfg.n_ff * sizeof(float));
            drop(d_up_f32, c * cfg.n_ff * sizeof(float));
            drop(d_act_f16, c * act_cols * sizeof(__half));
            drop(d_logits_f32, static_cast<size_t>(cfg.audio_vocab) * sizeof(float));
            scratch_cap = 0;
        }
    }

    bool ensure_scratch(int rows, std::string& err) {
        if (rows <= scratch_cap) return true;
        free_scratch();
        const int cap = std::min(cfg.n_ctx, std::max(rows, 64));
        const size_t c = static_cast<size_t>(cap);
        const size_t kv_dim = static_cast<size_t>(cfg.n_kv_head) * cfg.head_dim;
        const size_t act_cols = static_cast<size_t>(std::max(cfg.n_embd, cfg.n_ff));

        size_t b_d = 0, b_kv = 0, b_ff = 0, b_act = 0, b_log = 0;
        if (!checked_mul_size(c, static_cast<size_t>(cfg.n_embd) * sizeof(float), b_d) ||
            !checked_mul_size(c, kv_dim * sizeof(float), b_kv) ||
            !checked_mul_size(c, static_cast<size_t>(cfg.n_ff) * sizeof(float), b_ff) ||
            !checked_mul_size(c, act_cols * sizeof(__half), b_act) ||
            !checked_mul_size(static_cast<size_t>(cfg.audio_vocab), sizeof(float), b_log)) {
            err = "TtsLlamaCuda: scratch buffer size overflow";
            return false;
        }

        scratch_cap = cap;
        if (!alloc_buf(d_x_f32, b_d, "cudaMalloc(tts_x_f32)", err) ||
            !alloc_buf(d_xn_f32, b_d, "cudaMalloc(tts_xn_f32)", err) ||
            !alloc_buf(d_q_f32, b_d, "cudaMalloc(tts_q_f32)", err) ||
            !alloc_buf(d_k_f32, b_kv, "cudaMalloc(tts_k_f32)", err) ||
            !alloc_buf(d_v_f32, b_kv, "cudaMalloc(tts_v_f32)", err) ||
            !alloc_buf(d_attn_f32, b_d, "cudaMalloc(tts_attn_f32)", err) ||
            !alloc_buf(d_gate_f32, b_ff, "cudaMalloc(tts_gate_f32)", err) ||
            !alloc_buf(d_up_f32, b_ff, "cudaMalloc(tts_up_f32)", err) ||
            !alloc_buf(d_act_f16, b_act, "cudaMalloc(tts_act_f16)", err) ||
            !alloc_buf(d_logits_f32, b_log, "cudaMalloc(tts_logits_f32)", err)) {
            free_scratch();
            return false;
        }
        return true;
    }

    bool init(const TtsLlamaConfig& cfg_in,
              const std::vector<uint8_t>& f16_arena,
              const std::vector<uint8_t>& f32_arena,
              const TtsLlamaCudaLayout& layout_in,
              std::string& err) {
        cfg = cfg_in;
        layout = layout_in;

        if (cfg.n_layers < 1 || cfg.n_embd < 1 || cfg.n_ff < 1 || cfg.n_head < 1 ||
            cfg.n_kv_head < 1 || cfg.n_kv_head > cfg.n_head || (cfg.n_head % cfg.n_kv_head) != 0 ||
            cfg.head_dim < 2 || cfg.head_dim > 128 || (cfg.head_dim & 1) != 0 ||
            static_cast<int64_t>(cfg.n_head) * cfg.head_dim != cfg.n_embd ||
            cfg.n_ctx < 1 || cfg.audio_vocab < 2) {
            err = "TtsLlamaCuda: invalid configuration dimensions";
            return false;
        }
        if (layout.layers.size() != static_cast<size_t>(cfg.n_layers)) {
            err = "TtsLlamaCuda: layer layout count mismatch";
            return false;
        }

        const size_t f16_sz = f16_arena.size();
        const size_t f32_sz = f32_arena.size();
        const int kv_dim = cfg.n_kv_head * cfg.head_dim;
        if (!validate_vec_f32(layout.inv_freq_off, static_cast<size_t>(cfg.head_dim / 2), f32_sz, "inv_freq", err) ||
            !validate_vec_f32(layout.output_norm_off, cfg.n_embd, f32_sz, "output_norm", err) ||
            !validate_mat_f16(layout.head_code_w.offset, layout.head_code_w.rows, layout.head_code_w.cols,
                              cfg.audio_vocab, cfg.n_embd, f16_sz, "head_code_w", err)) {
            return false;
        }
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& L = layout.layers[static_cast<size_t>(l)];
            if (!validate_vec_f32(L.attn_norm_off, cfg.n_embd, f32_sz, "attn_norm", err) ||
                !validate_mat_f16(L.q_w.offset, L.q_w.rows, L.q_w.cols, cfg.n_embd, cfg.n_embd, f16_sz, "q_w", err) ||
                !validate_mat_f16(L.k_w.offset, L.k_w.rows, L.k_w.cols, kv_dim, cfg.n_embd, f16_sz, "k_w", err) ||
                !validate_mat_f16(L.v_w.offset, L.v_w.rows, L.v_w.cols, kv_dim, cfg.n_embd, f16_sz, "v_w", err) ||
                !validate_mat_f16(L.o_w.offset, L.o_w.rows, L.o_w.cols, cfg.n_embd, cfg.n_embd, f16_sz, "o_w", err) ||
                !validate_vec_f32(L.ffn_norm_off, cfg.n_embd, f32_sz, "ffn_norm", err) ||
                !validate_mat_f16(L.gate_w.offset, L.gate_w.rows, L.gate_w.cols, cfg.n_ff, cfg.n_embd, f16_sz, "gate_w", err) ||
                !validate_mat_f16(L.up_w.offset, L.up_w.rows, L.up_w.cols, cfg.n_ff, cfg.n_embd, f16_sz, "up_w", err) ||
                !validate_mat_f16(L.down_w.offset, L.down_w.rows, L.down_w.cols, cfg.n_embd, cfg.n_ff, f16_sz, "down_w", err)) {
                return false;
            }
        }

        if (!cuda_detail::acquire_shared_cuda(stream, blas, cuda_dev, err)) {
            return false;
        }
        owns_shared_cuda = true;

        const size_t f16_len = std::max<size_t>(align256(f16_arena.size()), 256u);
        const size_t f32_len = std::max<size_t>(align256(f32_arena.size()), 256u);
        if (!alloc_buf(d_w_f16, f16_len, "cudaMalloc(tts_w_f16)", err) ||
            !alloc_buf(d_w_f32, f32_len, "cudaMalloc(tts_w_f32)", err)) {
            return false;
        }
        if (!f16_arena.empty() &&
            !cuda_check(cudaMemcpyAsync(d_w_f16, f16_arena.data(), f16_arena.size(),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(tts_w_f16)", err)) {
            return false;
        }
        if (!f32_arena.empty() &&
            !cuda_check(cudaMemcpyAsync(d_w_f32, f32_arena.data(), f32_arena.size(),
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(tts_w_f32)", err)) {
            return false;
        }

        size_t kv_hc = 0, kv_total_tensors = 0, kv_total_elems = 0, kv_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(cfg.n_kv_head), static_cast<size_t>(cfg.n_ctx), kv_hc) ||
            !checked_mul_size(kv_hc, static_cast<size_t>(cfg.head_dim), kv_tensor_elems) ||
            !checked_mul_size(static_cast<size_t>(cfg.n_layers), 2u, kv_total_tensors) ||
            !checked_mul_size(kv_total_tensors, kv_tensor_elems, kv_total_elems) ||
            !checked_mul_size(kv_total_elems, sizeof(__half), kv_bytes)) {
            err = "TtsLlamaCuda: KV cache size overflow";
            return false;
        }
        if (!alloc_buf(d_kv_arena, kv_bytes, "cudaMalloc(tts_kv_arena)", err)) {
            return false;
        }

        if (!ensure_scratch(std::min(cfg.n_ctx, 64), err)) {
            return false;
        }

        return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(tts_init)", err);
    }

    bool launch_matvec(const float* in_f32,
                       const TtsLlamaCudaMat& wm,
                       float* out_f32,
                       int M,
                       bool add_res,
                       const char* label,
                       std::string& err) {
        const uint32_t gx = (static_cast<uint32_t>(wm.rows) + 3u) / 4u;
        const dim3 grid(gx, static_cast<uint32_t>(M), 1u);
        tts_matvec_f16_f32_kernel<<<grid, 128, 0, stream>>>(
            in_f32, f16_ptr(wm.offset), out_f32,
            static_cast<uint32_t>(M), static_cast<uint32_t>(wm.rows), static_cast<uint32_t>(wm.cols),
            add_res ? 1u : 0u);
        return cuda_check(cudaGetLastError(), label, err);
    }

    bool launch_cast_f16(const float* in_f32, int M, int cols, std::string& err) {
        const dim3 grid((static_cast<uint32_t>(cols) + 255u) / 256u, static_cast<uint32_t>(M), 1u);
        tts_f32_to_f16_clamped_kernel<<<grid, 256, 0, stream>>>(
            in_f32, d_act_f16, static_cast<uint32_t>(M), static_cast<uint32_t>(cols));
        return cuda_check(cudaGetLastError(), "tts_f32_to_f16_clamped", err);
    }

    bool forward(const float* x_in,
                 int M,
                 int n_past,
                 bool compute_logits,
                 float* logits_out,
                 std::string& err) {
        if (!x_in || M < 1 || n_past < 0 || static_cast<int64_t>(n_past) + M > cfg.n_ctx) {
            err = "TtsLlamaCuda: invalid forward dimensions";
            return false;
        }
        if (compute_logits && !logits_out) {
            err = "TtsLlamaCuda: null logits_out";
            return false;
        }
        if (M > 65535 || cfg.n_head > 65535 || cfg.n_kv_head > 65535) {
            err = "TtsLlamaCuda: grid Y dimension exceeds CUDA limit";
            return false;
        }
        if (!ensure_scratch(M, err)) return false;

        const int D = cfg.n_embd;
        const int FF = cfg.n_ff;
        const int H = cfg.n_head;
        const int KVH = cfg.n_kv_head;
        const int HD = cfg.head_dim;
        const uint32_t M_u = static_cast<uint32_t>(M);
        const uint32_t D_u = static_cast<uint32_t>(D);
        const uint32_t FF_u = static_cast<uint32_t>(FF);
        const uint32_t H_u = static_cast<uint32_t>(H);
        const uint32_t KVH_u = static_cast<uint32_t>(KVH);
        const uint32_t HD_u = static_cast<uint32_t>(HD);
        const uint32_t n_past_u = static_cast<uint32_t>(n_past);
        const uint32_t n_ctx_u = static_cast<uint32_t>(cfg.n_ctx);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool use_gemm = (M > 16);

        const size_t x_bytes = static_cast<size_t>(M) * D * sizeof(float);
        if (!cuda_check(cudaMemcpyAsync(d_x_f32, x_in, x_bytes, cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(tts_x_h2d)", err)) {
            return false;
        }

        const uint32_t max_heads = static_cast<uint32_t>(std::max(H, KVH));
        const uint32_t rope_blk = std::max(1u, std::min(static_cast<uint32_t>(HD / 2), 256u));
        const dim3 grid_rope(M_u, max_heads, 1u);
        const dim3 grid_attn(M_u, H_u, 1u);
        const dim3 grid_swiglu((FF_u + 255u) / 256u, M_u, 1u);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& L = layout.layers[static_cast<size_t>(l)];
            __half* kc = k_cache(l);
            __half* vc = v_cache(l);

            tts_rmsnorm_f32_kernel<<<M_u, 256, 0, stream>>>(
                d_x_f32, f32_ptr(L.attn_norm_off), d_xn_f32, M_u, D_u, 0u, cfg.rms_eps);
            if (!cuda_check(cudaGetLastError(), "tts_rmsnorm(attn)", err)) return false;

            if (!use_gemm) {
                if (!launch_matvec(d_xn_f32, L.q_w, d_q_f32, M, false, "tts_matvec(q)", err) ||
                    !launch_matvec(d_xn_f32, L.k_w, d_k_f32, M, false, "tts_matvec(k)", err) ||
                    !launch_matvec(d_xn_f32, L.v_w, d_v_f32, M, false, "tts_matvec(v)", err)) {
                    return false;
                }
            } else {
                if (!launch_cast_f16(d_xn_f32, M, D, err) ||
                    !gemm_f16_f32(blas, M, L.q_w.rows, L.q_w.cols, d_act_f16, f16_ptr(L.q_w.offset), d_q_f32, 0.0f, err) ||
                    !gemm_f16_f32(blas, M, L.k_w.rows, L.k_w.cols, d_act_f16, f16_ptr(L.k_w.offset), d_k_f32, 0.0f, err) ||
                    !gemm_f16_f32(blas, M, L.v_w.rows, L.v_w.cols, d_act_f16, f16_ptr(L.v_w.offset), d_v_f32, 0.0f, err)) {
                    return false;
                }
            }

            tts_rope_kv_f32_kernel<<<grid_rope, rope_blk, 0, stream>>>(
                d_q_f32, d_k_f32, d_v_f32, f32_ptr(layout.inv_freq_off),
                kc, vc, M_u, H_u, KVH_u, HD_u, n_past_u, n_ctx_u);
            if (!cuda_check(cudaGetLastError(), "tts_rope_kv_f32", err)) return false;

            tts_causal_attn_f32_kernel<<<grid_attn, 32, 0, stream>>>(
                d_q_f32, kc, vc, d_attn_f32, M_u, H_u, KVH_u, HD_u, n_past_u, n_ctx_u, attn_scale);
            if (!cuda_check(cudaGetLastError(), "tts_causal_attn_f32", err)) return false;

            if (!use_gemm) {
                if (!launch_matvec(d_attn_f32, L.o_w, d_x_f32, M, true, "tts_matvec(o)", err)) {
                    return false;
                }
            } else {
                if (!launch_cast_f16(d_attn_f32, M, D, err) ||
                    !gemm_f16_f32(blas, M, L.o_w.rows, L.o_w.cols, d_act_f16, f16_ptr(L.o_w.offset), d_x_f32, 1.0f, err)) {
                    return false;
                }
            }

            tts_rmsnorm_f32_kernel<<<M_u, 256, 0, stream>>>(
                d_x_f32, f32_ptr(L.ffn_norm_off), d_xn_f32, M_u, D_u, 0u, cfg.rms_eps);
            if (!cuda_check(cudaGetLastError(), "tts_rmsnorm(ffn)", err)) return false;

            if (!use_gemm) {
                if (!launch_matvec(d_xn_f32, L.gate_w, d_gate_f32, M, false, "tts_matvec(gate)", err) ||
                    !launch_matvec(d_xn_f32, L.up_w, d_up_f32, M, false, "tts_matvec(up)", err)) {
                    return false;
                }
            } else {
                if (!launch_cast_f16(d_xn_f32, M, D, err) ||
                    !gemm_f16_f32(blas, M, L.gate_w.rows, L.gate_w.cols, d_act_f16, f16_ptr(L.gate_w.offset), d_gate_f32, 0.0f, err) ||
                    !gemm_f16_f32(blas, M, L.up_w.rows, L.up_w.cols, d_act_f16, f16_ptr(L.up_w.offset), d_up_f32, 0.0f, err)) {
                    return false;
                }
            }

            tts_swiglu_f32_kernel<<<grid_swiglu, 256, 0, stream>>>(
                d_gate_f32, d_up_f32, M_u, FF_u);
            if (!cuda_check(cudaGetLastError(), "tts_swiglu_f32", err)) return false;

            if (!use_gemm) {
                if (!launch_matvec(d_gate_f32, L.down_w, d_x_f32, M, true, "tts_matvec(down)", err)) {
                    return false;
                }
            } else {
                if (!launch_cast_f16(d_gate_f32, M, FF, err) ||
                    !gemm_f16_f32(blas, M, L.down_w.rows, L.down_w.cols, d_act_f16, f16_ptr(L.down_w.offset), d_x_f32, 1.0f, err)) {
                    return false;
                }
            }
        }

        if (compute_logits) {
            tts_rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(
                d_x_f32, f32_ptr(layout.output_norm_off), d_xn_f32,
                1u, D_u, static_cast<uint32_t>(M - 1), cfg.rms_eps);
            if (!cuda_check(cudaGetLastError(), "tts_rmsnorm(output)", err)) return false;

            if (!launch_matvec(d_xn_f32, layout.head_code_w, d_logits_f32, 1, false, "tts_matvec(head)", err)) {
                return false;
            }
            if (!cuda_check(cudaMemcpyAsync(logits_out, d_logits_f32,
                                            static_cast<size_t>(cfg.audio_vocab) * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream),
                            "cudaMemcpyAsync(tts_logits_d2h)", err)) {
                return false;
            }
        }

        return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(tts_forward)", err);
    }
};

bool tts_llama_cuda_is_available() {
    return cuda_detail::cuda_available();
}

TtsLlamaCuda* tts_llama_cuda_create(const TtsLlamaConfig& cfg,
                                    const std::vector<uint8_t>& f16_arena,
                                    const std::vector<uint8_t>& f32_arena,
                                    const TtsLlamaCudaLayout& layout,
                                    std::string& err) {
    auto* state = new TtsLlamaCuda();
    if (!state->init(cfg, f16_arena, f32_arena, layout, err)) {
        delete state;
        return nullptr;
    }
    return state;
}

void tts_llama_cuda_destroy(TtsLlamaCuda* state) {
    delete state;
}

size_t tts_llama_cuda_alloc_bytes(const TtsLlamaCuda* state) {
    return state ? state->alloc_bytes : 0u;
}

bool tts_llama_cuda_forward(TtsLlamaCuda* state,
                            const float* x_in,
                            int M,
                            int n_past,
                            bool compute_logits,
                            float* logits_out,
                            std::string& err) {
    if (!state) {
        err = "TtsLlamaCuda: null state";
        return false;
    }
    return state->forward(x_in, M, n_past, compute_logits, logits_out, err);
}

}  // namespace strata_omni
