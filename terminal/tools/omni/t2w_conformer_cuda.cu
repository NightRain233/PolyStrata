// terminal/tools/omni/t2w_conformer_cuda.cu - NVIDIA CUDA/cuBLAS backend for T2wConformer (FP32).
#include "t2w_conformer_cuda.hpp"
#include "omni_cuda_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

namespace {

using cuda_detail::align256;
using cuda_detail::checked_mul_size;
using cuda_detail::cublas_check;
using cuda_detail::cuda_check;
using cuda_detail::gemm_f32_nt;
using cuda_detail::validate_mat_f32;
using cuda_detail::validate_vec_f32;
using cuda_detail::warp_sum_f32;

constexpr int kDModel = 512;
constexpr int kFfnDim = 2048;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kNumEncLayers = 6;
constexpr int kNumUpEncLayers = 4;
constexpr int kTotalLayers = kNumEncLayers + kNumUpEncLayers;

constexpr int kPreLookaheadLen = 3;
constexpr int kPreConv1Kernel = 4;
constexpr int kPreConv2Kernel = 3;
constexpr int kCnnCache1Frames = 2;
constexpr int kUpFactor = 2;
constexpr int kUpConvKernel = 5;
constexpr int kCnnCache2Frames = 4;
constexpr int kMelDim = 80;

constexpr float kEmbedNormEps = 1e-5f;
constexpr float kConformerNormEps = 1e-12f;
constexpr float kLeakyReluSlope = 0.01f;

constexpr int kO5MelHistoryFrames = 100;
constexpr int kO5TokHistoryFrames = kO5MelHistoryFrames / 2;
constexpr int kKvCapSlack = 128;

constexpr int kMaxChunkTokens = 16384;
constexpr int kMaxPromptFrames = 16384;
constexpr int kMaxPeExtent = 1 << 20;
constexpr int kInitialTokCap = 64;

// ActMode: 0 = none, 1 = LeakyReLU(0.01), 2 = SiLU.
template <int ActMode>
__global__ void conf_add_bias_act_f32_kernel(float* __restrict__ y,
                                             const float* __restrict__ bias,
                                             uint32_t M,
                                             uint32_t D) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= D || row >= M) return;
    const size_t idx = static_cast<size_t>(row) * D + col;
    float v = y[idx] + bias[col];
    if constexpr (ActMode == 1) {
        v = (v >= 0.0f) ? v : (kLeakyReluSlope * v);
    } else if constexpr (ActMode == 2) {
        v = v / (1.0f + expf(-v));
    }
    y[idx] = v;
}

__global__ void conf_add_bias_res_f32_kernel(float* __restrict__ dst,
                                             const float* __restrict__ add,
                                             const float* __restrict__ bias,
                                             uint32_t M,
                                             uint32_t D) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= D || row >= M) return;
    const size_t idx = static_cast<size_t>(row) * D + col;
    dst[idx] += add[idx] + bias[col];
}

// 1 block (256 threads) per row. Safe when x == y (in-place).
// Matches layernorm_cpu with optional trailing scalar multiply (sqrt(512) for embed norms).
__global__ void conf_layernorm_f32_kernel(const float* x,
                                          float* y,
                                          const float* __restrict__ w,
                                          const float* __restrict__ b,
                                          uint32_t M,
                                          uint32_t D,
                                          float eps,
                                          float scale) {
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
    const float inv_std = s_scalar;

    for (uint32_t i = tid; i < D; i += blockDim.x) {
        const float v = (x[base + i] - mean) * inv_std * w[i] + b[i];
        y[base + i] = v * scale;
    }
}

__global__ void conf_upsample2x_cat_f32_kernel(const float* __restrict__ cache2,
                                               const float* __restrict__ y2,
                                               float* __restrict__ x_up_cat,
                                               uint32_t t1,
                                               uint32_t D) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t out_rows = static_cast<uint32_t>(kCnnCache2Frames) + 2u * t1;
    if (col >= D || row >= out_rows) return;
    const size_t dst = static_cast<size_t>(row) * D + col;
    if (row < static_cast<uint32_t>(kCnnCache2Frames)) {
        x_up_cat[dst] = cache2[dst];
    } else {
        const uint32_t src_t = (row - static_cast<uint32_t>(kCnnCache2Frames)) >> 1;
        x_up_cat[dst] = y2[static_cast<size_t>(src_t) * D + col];
    }
}

__global__ void conf_store_kv_f32_kernel(const float* __restrict__ k_new,
                                         const float* __restrict__ v_new,
                                         float* __restrict__ k_cache,
                                         float* __restrict__ v_cache,
                                         uint32_t Tq,
                                         uint32_t T_cache,
                                         uint32_t cap) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (col >= static_cast<uint32_t>(kDModel) || t >= Tq) return;
    const uint32_t h = col >> 6;
    const uint32_t d = col & 63u;
    const size_t src = static_cast<size_t>(t) * kDModel + col;
    const size_t dst = (static_cast<size_t>(h) * cap + (T_cache + t)) * kHeadDim + d;
    k_cache[dst] = k_new[src];
    v_cache[dst] = v_new[src];
}

// Fused RelPos Multi-Head Attention with online FP32 softmax.
// 1 warp (32 threads) per (tq, h); HD=64 so each lane holds exactly 2 floats (lane, lane + 32).
// Block size = 128 (4 warps per block), zero shared memory, zero __syncthreads(), zero ac/bd buffers.
__global__ void conf_relpos_attn_f32_kernel(const float* __restrict__ q,
                                            const float* __restrict__ pos_bias_u,
                                            const float* __restrict__ pos_bias_v,
                                            const float* __restrict__ k_cache,
                                            const float* __restrict__ v_cache,
                                            const float* __restrict__ p_proj,
                                            float* __restrict__ merged,
                                            uint32_t Tq,
                                            uint32_t L,
                                            uint32_t cap,
                                            float attn_scale) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= Tq * static_cast<uint32_t>(kNumHeads)) return;

    const uint32_t tq = warp_id >> 3;
    const uint32_t h = warp_id & 7u;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;

    const size_t q_base = static_cast<size_t>(tq) * kDModel + static_cast<size_t>(h) * kHeadDim;
    const size_t b_base = static_cast<size_t>(h) * kHeadDim;
    const float q0 = q[q_base + d0];
    const float q1 = q[q_base + d1];
    const float qu0 = q0 + pos_bias_u[b_base + d0];
    const float qu1 = q1 + pos_bias_u[b_base + d1];
    const float qv0 = q0 + pos_bias_v[b_base + d0];
    const float qv1 = q1 + pos_bias_v[b_base + d1];

    const float* kh = k_cache + static_cast<size_t>(h) * cap * kHeadDim;
    const float* vh = v_cache + static_cast<size_t>(h) * cap * kHeadDim;
    const uint32_t p_off = Tq - 1u - tq;
    const float* p_base = p_proj + static_cast<size_t>(h) * kHeadDim;

    float m_val = 0.0f;
    float l_val = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint32_t tk = 0u; tk < L; ++tk) {
        const float* k_row = kh + static_cast<size_t>(tk) * kHeadDim;
        const float* v_row = vh + static_cast<size_t>(tk) * kHeadDim;
        const float* p_row = p_base + static_cast<size_t>(p_off + tk) * kDModel;
        const float dot_part = qu0 * k_row[d0] + qu1 * k_row[d1] +
                               qv0 * p_row[d0] + qv1 * p_row[d1];
        const float score = warp_sum_f32(dot_part) * attn_scale;
        if (tk == 0u) {
            m_val = score;
            l_val = 1.0f;
            acc0 = v_row[d0];
            acc1 = v_row[d1];
        } else {
            const float m_new = fmaxf(m_val, score);
            const float alpha = expf(m_val - m_new);
            const float beta = expf(score - m_new);
            l_val = l_val * alpha + beta;
            acc0 = acc0 * alpha + beta * v_row[d0];
            acc1 = acc1 * alpha + beta * v_row[d1];
            m_val = m_new;
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    merged[q_base + d0] = acc0 * inv_l;
    merged[q_base + d1] = acc1 * inv_l;
}

struct DeviceConv {
    int kernel_size = 0;
    int in_ch = 0;
    int out_ch = 0;
    const float* w_by_k = nullptr;  // [K, Cout, Cin]
    const float* bias = nullptr;    // [Cout]
};

struct DeviceLayer {
    const float* norm_mha_w = nullptr;
    const float* norm_mha_b = nullptr;
    const float* q_w = nullptr;
    const float* q_b = nullptr;
    const float* k_w = nullptr;
    const float* k_b = nullptr;
    const float* v_w = nullptr;
    const float* v_b = nullptr;
    const float* out_w = nullptr;
    const float* out_b = nullptr;
    const float* pos_w = nullptr;
    const float* pos_bias_u = nullptr;
    const float* pos_bias_v = nullptr;
    const float* norm_ff_w = nullptr;
    const float* norm_ff_b = nullptr;
    const float* ff_w1_w = nullptr;
    const float* ff_w1_b = nullptr;
    const float* ff_w2_w = nullptr;
    const float* ff_w2_b = nullptr;
};

bool bind_conv_layout(const float* base,
                      size_t arena_bytes,
                      const T2wConfCudaConvLayout& l,
                      int exp_k,
                      int exp_cin,
                      int exp_cout,
                      const char* what,
                      DeviceConv& out,
                      std::string& err) {
    if (l.kernel_size != exp_k || l.in_ch != exp_cin || l.out_ch != exp_cout) {
        err = std::string("T2wConformerCuda: invalid conv geometry for ") + what;
        return false;
    }
    size_t w_rows = 0;
    if (!checked_mul_size(static_cast<size_t>(exp_k), static_cast<size_t>(exp_cout), w_rows) ||
        w_rows > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = std::string("T2wConformerCuda: conv weight size overflow for ") + what;
        return false;
    }
    if (!validate_mat_f32(l.w_by_k, static_cast<int>(w_rows), exp_cin,
                          static_cast<int>(w_rows), exp_cin, arena_bytes, what, err) ||
        !validate_vec_f32(l.bias, static_cast<size_t>(exp_cout), arena_bytes, what, err)) {
        return false;
    }
    out.kernel_size = exp_k;
    out.in_ch = exp_cin;
    out.out_ch = exp_cout;
    out.w_by_k = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(base) + l.w_by_k);
    out.bias = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(base) + l.bias);
    return true;
}

bool bind_layer_layout(const uint8_t* base,
                       size_t arena_bytes,
                       const T2wConfCudaLayerLayout& l,
                       const char* what,
                       DeviceLayer& out,
                       std::string& err) {
    auto p = [&](size_t off) -> const float* {
        return reinterpret_cast<const float*>(base + off);
    };
    if (!validate_vec_f32(l.norm_mha_w, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.norm_mha_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.q_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.q_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.k_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.k_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.v_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.v_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.out_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.out_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.pos_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.pos_bias_u, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.pos_bias_v, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.norm_ff_w, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.norm_ff_b, kDModel, arena_bytes, what, err) ||
        !validate_mat_f32(l.ff_w1_w, kFfnDim, kDModel, kFfnDim, kDModel, arena_bytes, what, err) ||
        !validate_vec_f32(l.ff_w1_b, kFfnDim, arena_bytes, what, err) ||
        !validate_mat_f32(l.ff_w2_w, kDModel, kFfnDim, kDModel, kFfnDim, arena_bytes, what, err) ||
        !validate_vec_f32(l.ff_w2_b, kDModel, arena_bytes, what, err)) {
        return false;
    }
    out.norm_mha_w = p(l.norm_mha_w);
    out.norm_mha_b = p(l.norm_mha_b);
    out.q_w = p(l.q_w);
    out.q_b = p(l.q_b);
    out.k_w = p(l.k_w);
    out.k_b = p(l.k_b);
    out.v_w = p(l.v_w);
    out.v_b = p(l.v_b);
    out.out_w = p(l.out_w);
    out.out_b = p(l.out_b);
    out.pos_w = p(l.pos_w);
    out.pos_bias_u = p(l.pos_bias_u);
    out.pos_bias_v = p(l.pos_bias_v);
    out.norm_ff_w = p(l.norm_ff_w);
    out.norm_ff_b = p(l.norm_ff_b);
    out.ff_w1_w = p(l.ff_w1_w);
    out.ff_w1_b = p(l.ff_w1_b);
    out.ff_w2_w = p(l.ff_w2_w);
    out.ff_w2_b = p(l.ff_w2_b);
    return true;
}

}  // namespace

class T2wConformerCuda {
public:
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    size_t alloc_bytes = 0;

    // Single FP32 weight arena (~151 MB)
    uint8_t* d_weights = nullptr;
    size_t weights_bytes = 0;

    const float* embed_lin_w = nullptr;
    const float* embed_lin_b = nullptr;
    const float* embed_ln_w = nullptr;
    const float* embed_ln_b = nullptr;
    DeviceConv pre_conv1;
    DeviceConv pre_conv2;
    std::array<DeviceLayer, kNumEncLayers> enc_layers;
    DeviceConv up_conv;
    const float* up_embed_lin_w = nullptr;
    const float* up_embed_lin_b = nullptr;
    const float* up_embed_ln_w = nullptr;
    const float* up_embed_ln_b = nullptr;
    std::array<DeviceLayer, kNumUpEncLayers> up_enc_layers;
    const float* after_norm_w = nullptr;
    const float* after_norm_b = nullptr;
    const float* encoder_proj_w = nullptr;
    const float* encoder_proj_b = nullptr;

    // Immutable prompt baseline caches
    bool cache_ready = false;
    int prompt_mel = 0;
    int prompt_tok = 0;
    float* d_prompt_cnn1 = nullptr;
    float* d_prompt_cnn2 = nullptr;
    std::array<float*, kTotalLayers> d_prompt_k{};
    std::array<float*, kTotalLayers> d_prompt_v{};
    size_t prompt_cnn1_bytes = 0;
    size_t prompt_cnn2_bytes = 0;
    std::array<size_t, kTotalLayers> prompt_kv_bytes{};

    // Active streaming caches: [8, cap, 64] per layer
    int tok_cap = 0;
    int mel_cap = 0;
    float* d_cnn1 = nullptr;
    float* d_cnn2 = nullptr;
    std::array<float*, kTotalLayers> d_k_cache{};
    std::array<float*, kTotalLayers> d_v_cache{};
    std::array<size_t, kTotalLayers> kv_cache_bytes{};

    // Dynamic positional encoding table [(2 * pe_extent - 1), 512]
    int pe_extent = 0;
    float* d_pe_table = nullptr;
    size_t pe_bytes = 0;

    // Dynamic per-chunk scratch buffers
    size_t cap_xs = 0, cap_x = 0, cap_y1 = 0, cap_y1_cat = 0, cap_y2 = 0;
    size_t cap_x_up_cat = 0, cap_x_up = 0, cap_x2 = 0;
    size_t cap_norm = 0, cap_q = 0, cap_k = 0, cap_v = 0, cap_p = 0;
    size_t cap_merged = 0, cap_proj = 0, cap_ff = 0, cap_mu = 0;
    float* s_xs = nullptr;
    float* s_x = nullptr;
    float* s_y1 = nullptr;
    float* s_y1_cat = nullptr;
    float* s_y2 = nullptr;
    float* s_x_up_cat = nullptr;
    float* s_x_up = nullptr;
    float* s_x2 = nullptr;
    float* s_norm = nullptr;
    float* s_q = nullptr;
    float* s_k = nullptr;
    float* s_v = nullptr;
    float* s_p = nullptr;
    float* s_merged = nullptr;
    float* s_proj = nullptr;
    float* s_ff = nullptr;
    float* s_mu = nullptr;

    // Fixed scratch for non-overlapping O5 KV cache trim: [8, kO5MelHistoryFrames, 64]
    float* s_trim_kv = nullptr;
    size_t trim_kv_bytes = 0;

    ~T2wConformerCuda() {
        free_prompt_buffers();
        free_tracked(s_trim_kv, trim_kv_bytes);
        free_tracked_elems(s_xs, cap_xs);
        free_tracked_elems(s_x, cap_x);
        free_tracked_elems(s_y1, cap_y1);
        free_tracked_elems(s_y1_cat, cap_y1_cat);
        free_tracked_elems(s_y2, cap_y2);
        free_tracked_elems(s_x_up_cat, cap_x_up_cat);
        free_tracked_elems(s_x_up, cap_x_up);
        free_tracked_elems(s_x2, cap_x2);
        free_tracked_elems(s_norm, cap_norm);
        free_tracked_elems(s_q, cap_q);
        free_tracked_elems(s_k, cap_k);
        free_tracked_elems(s_v, cap_v);
        free_tracked_elems(s_p, cap_p);
        free_tracked_elems(s_merged, cap_merged);
        free_tracked_elems(s_proj, cap_proj);
        free_tracked_elems(s_ff, cap_ff);
        free_tracked_elems(s_mu, cap_mu);
        free_tracked(d_pe_table, pe_bytes);
        pe_extent = 0;
        free_tracked(d_weights, weights_bytes);
        if (blas) {
            (void)cublasDestroy(blas);
            blas = nullptr;
        }
        if (stream) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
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

    void free_tracked_elems(float*& ptr, size_t& cap_elems) {
        size_t nb = cap_elems * sizeof(float);
        free_tracked(ptr, nb);
        cap_elems = 0;
    }

    void free_prompt_buffers() {
        free_tracked(d_prompt_cnn1, prompt_cnn1_bytes);
        size_t cnn1_act = static_cast<size_t>(kCnnCache1Frames) * kDModel * sizeof(float);
        if (d_cnn1) {
            (void)cudaFree(d_cnn1);
            d_cnn1 = nullptr;
            const size_t rb = std::max<size_t>(align256(cnn1_act), 256u);
            if (alloc_bytes >= rb) alloc_bytes -= rb;
            else alloc_bytes = 0;
        }
        free_tracked(d_prompt_cnn2, prompt_cnn2_bytes);
        size_t cnn2_act = static_cast<size_t>(kCnnCache2Frames) * kDModel * sizeof(float);
        if (d_cnn2) {
            (void)cudaFree(d_cnn2);
            d_cnn2 = nullptr;
            const size_t rb = std::max<size_t>(align256(cnn2_act), 256u);
            if (alloc_bytes >= rb) alloc_bytes -= rb;
            else alloc_bytes = 0;
        }
        for (int l = 0; l < kTotalLayers; ++l) {
            const size_t li = static_cast<size_t>(l);
            free_tracked(d_prompt_k[li], prompt_kv_bytes[li]);
            if (d_prompt_v[li]) {
                (void)cudaFree(d_prompt_v[li]);
                d_prompt_v[li] = nullptr;
                const int valid_t = (l < kNumEncLayers) ? prompt_tok : prompt_mel;
                const size_t rb = std::max<size_t>(
                    align256(static_cast<size_t>(kNumHeads) * static_cast<size_t>(valid_t) * kHeadDim * sizeof(float)),
                    256u);
                if (alloc_bytes >= rb) alloc_bytes -= rb;
                else alloc_bytes = 0;
            }
            size_t kb = kv_cache_bytes[li];
            free_tracked(d_k_cache[li], kb);
            if (d_v_cache[li]) {
                (void)cudaFree(d_v_cache[li]);
                d_v_cache[li] = nullptr;
                if (alloc_bytes >= kv_cache_bytes[li]) alloc_bytes -= kv_cache_bytes[li];
                else alloc_bytes = 0;
            }
            kv_cache_bytes[li] = 0;
        }
        prompt_mel = 0;
        prompt_tok = 0;
        tok_cap = 0;
        mel_cap = 0;
        cache_ready = false;
    }

    bool alloc_raw(void*& ptr, size_t nbytes, size_t& out_alloc, const char* what, std::string& err) {
        const size_t rb = std::max<size_t>(align256(nbytes), 256u);
        void* raw = nullptr;
        if (!cuda_check(cudaMalloc(&raw, rb), what, err)) {
            ptr = nullptr;
            out_alloc = 0;
            return false;
        }
        ptr = raw;
        out_alloc = rb;
        alloc_bytes += rb;
        return true;
    }

    bool ensure_float_buf(float*& ptr, size_t& cap_elems, size_t need_elems,
                          const char* what, std::string& err) {
        if (need_elems <= cap_elems && ptr) return true;
        const size_t doubled = (cap_elems > 0 && cap_elems <= (size_t(1) << 28)) ? (cap_elems * 2u) : 0u;
        const size_t new_cap = std::max(need_elems, std::max(doubled, size_t(64u)));
        size_t nbytes = 0;
        if (!checked_mul_size(new_cap, sizeof(float), nbytes)) {
            err = std::string("T2wConformerCuda: buffer size overflow for ") + what;
            return false;
        }
        void* raw = nullptr;
        size_t rb = 0;
        if (!alloc_raw(raw, nbytes, rb, what, err)) return false;
        if (ptr) {
            const size_t old_rb = std::max<size_t>(align256(cap_elems * sizeof(float)), 256u);
            (void)cudaFree(ptr);
            if (alloc_bytes >= old_rb) alloc_bytes -= old_rb;
            else alloc_bytes = 0;
        }
        ptr = static_cast<float*>(raw);
        cap_elems = rb / sizeof(float);
        return true;
    }

    bool ensure_pe(int needed_size, std::string& err) {
        if (needed_size <= pe_extent && d_pe_table) return true;
        if (needed_size <= 0 || needed_size > kMaxPeExtent) {
            err = "T2wConformerCuda: pe extent out of bounds (" + std::to_string(needed_size) + ")";
            return false;
        }
        const int doubled = (pe_extent > 0 && pe_extent <= (kMaxPeExtent / 2)) ? (pe_extent * 2) : 512;
        const int extent = std::min(kMaxPeExtent, std::max(needed_size, doubled));
        const size_t rows = static_cast<size_t>(2 * extent - 1);
        size_t floats = 0;
        size_t bytes = 0;
        if (!checked_mul_size(rows, static_cast<size_t>(kDModel), floats) ||
            !checked_mul_size(floats, sizeof(float), bytes)) {
            err = "T2wConformerCuda: pe_table size overflow";
            return false;
        }

        // Exact formula matching t2w_conformer.cpp::Impl::ensure_pe.
        std::vector<float> host_pe(floats, 0.0f);
        float* center = host_pe.data() + static_cast<size_t>(extent - 1) * kDModel;
        const float log_10000 = std::log(10000.0f);
        constexpr int kHalf = kDModel / 2;
        float div_term[kHalf];
        for (int k = 0; k < kHalf; ++k) {
            div_term[k] = std::exp(-(log_10000 / static_cast<float>(kDModel)) * static_cast<float>(2 * k));
        }
        for (int pos = 0; pos < extent; ++pos) {
            const size_t offset = static_cast<size_t>(pos) * kDModel;
            float* neg_row = center - offset;
            float* pos_row = center + offset;
            for (int k = 0; k < kHalf; ++k) {
                const float angle = static_cast<float>(pos) * div_term[k];
                const float s = std::sin(angle);
                const float c = std::cos(angle);
                neg_row[2 * k] = s;
                neg_row[2 * k + 1] = c;
                if (pos > 0) {
                    pos_row[2 * k] = -s;
                    pos_row[2 * k + 1] = c;
                }
            }
        }

        void* raw = nullptr;
        size_t new_rb = 0;
        if (!alloc_raw(raw, bytes, new_rb, "cudaMalloc(conf_pe)", err)) return false;
        if (!cuda_check(cudaMemcpyAsync(raw, host_pe.data(), bytes, cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(conf_pe)", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(conf_pe)", err)) {
            (void)cudaFree(raw);
            if (alloc_bytes >= new_rb) alloc_bytes -= new_rb;
            else alloc_bytes = 0;
            return false;
        }
        free_tracked(d_pe_table, pe_bytes);
        d_pe_table = static_cast<float*>(raw);
        pe_bytes = new_rb;
        pe_extent = extent;
        return true;
    }

    bool ensure_kv_cap(bool is_mel, int needed_len, int cur_len, std::string& err) {
        int& cap_ref = is_mel ? mel_cap : tok_cap;
        if (needed_len <= cap_ref) return true;
        const int max_allowed = is_mel
                                    ? (prompt_mel + kO5MelHistoryFrames + 2 * kMaxChunkTokens)
                                    : (prompt_tok + kO5TokHistoryFrames + kMaxChunkTokens);
        if (needed_len <= 0 || needed_len > max_allowed) {
            err = "T2wConformerCuda: KV cache length out of bounds (" + std::to_string(needed_len) + ")";
            return false;
        }
        const int doubled = (cap_ref > 0 && cap_ref <= max_allowed / 2) ? (cap_ref * 2) : max_allowed;
        const int new_cap = std::min(max_allowed, std::max(needed_len, doubled));
        const int l_begin = is_mel ? kNumEncLayers : 0;
        const int l_end = is_mel ? kTotalLayers : kNumEncLayers;
        const int n_layers = l_end - l_begin;

        size_t new_elems = 0;
        size_t new_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(kNumHeads), static_cast<size_t>(new_cap), new_elems) ||
            !checked_mul_size(new_elems, static_cast<size_t>(kHeadDim), new_elems) ||
            !checked_mul_size(new_elems, sizeof(float), new_bytes)) {
            err = "T2wConformerCuda: KV cache allocation overflow";
            return false;
        }

        std::vector<float*> new_k(static_cast<size_t>(n_layers), nullptr);
        std::vector<float*> new_v(static_cast<size_t>(n_layers), nullptr);
        std::vector<size_t> new_rb(static_cast<size_t>(n_layers), 0u);
        auto cleanup_temps = [&]() {
            for (int i = 0; i < n_layers; ++i) {
                const size_t ii = static_cast<size_t>(i);
                if (new_k[ii]) {
                    (void)cudaFree(new_k[ii]);
                    if (alloc_bytes >= new_rb[ii]) alloc_bytes -= new_rb[ii];
                    else alloc_bytes = 0;
                }
                if (new_v[ii]) {
                    (void)cudaFree(new_v[ii]);
                    if (alloc_bytes >= new_rb[ii]) alloc_bytes -= new_rb[ii];
                    else alloc_bytes = 0;
                }
            }
        };

        const size_t dpitch = static_cast<size_t>(new_cap) * kHeadDim * sizeof(float);
        const size_t spitch = static_cast<size_t>(cap_ref) * kHeadDim * sizeof(float);
        const size_t copy_w = static_cast<size_t>(cur_len) * kHeadDim * sizeof(float);

        for (int i = 0; i < n_layers; ++i) {
            const size_t ii = static_cast<size_t>(i);
            const size_t li = static_cast<size_t>(l_begin + i);
            void* rk = nullptr;
            void* rv = nullptr;
            size_t rbk = 0, rbv = 0;
            if (!alloc_raw(rk, new_bytes, rbk, "cudaMalloc(conf_kv_grow_k)", err)) {
                cleanup_temps();
                return false;
            }
            new_k[ii] = static_cast<float*>(rk);
            new_rb[ii] = rbk;
            if (!alloc_raw(rv, new_bytes, rbv, "cudaMalloc(conf_kv_grow_v)", err)) {
                cleanup_temps();
                return false;
            }
            new_v[ii] = static_cast<float*>(rv);
            if (cur_len > 0) {
                if (!cuda_check(cudaMemcpy2DAsync(new_k[ii], dpitch, d_k_cache[li], spitch,
                                                  copy_w, kNumHeads, cudaMemcpyDeviceToDevice, stream),
                                "cudaMemcpy2DAsync(conf_kv_grow_k)", err) ||
                    !cuda_check(cudaMemcpy2DAsync(new_v[ii], dpitch, d_v_cache[li], spitch,
                                                  copy_w, kNumHeads, cudaMemcpyDeviceToDevice, stream),
                                "cudaMemcpy2DAsync(conf_kv_grow_v)", err)) {
                    cleanup_temps();
                    return false;
                }
            }
        }
        if (!cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(conf_kv_grow)", err)) {
            cleanup_temps();
            return false;
        }
        for (int i = 0; i < n_layers; ++i) {
            const size_t ii = static_cast<size_t>(i);
            const size_t li = static_cast<size_t>(l_begin + i);
            const size_t old_rb = kv_cache_bytes[li];
            if (d_k_cache[li]) {
                (void)cudaFree(d_k_cache[li]);
                if (alloc_bytes >= old_rb) alloc_bytes -= old_rb;
                else alloc_bytes = 0;
            }
            if (d_v_cache[li]) {
                (void)cudaFree(d_v_cache[li]);
                if (alloc_bytes >= old_rb) alloc_bytes -= old_rb;
                else alloc_bytes = 0;
            }
            d_k_cache[li] = new_k[ii];
            d_v_cache[li] = new_v[ii];
            kv_cache_bytes[li] = new_rb[ii];
        }
        cap_ref = new_cap;
        return true;
    }

    bool ensure_scratch(int T_in, int max_L, std::string& err) {
        const size_t t_in_s = static_cast<size_t>(T_in);
        const size_t t_c1_s = t_in_s + kPreLookaheadLen;  // covers both final and non-final
        const size_t t1_s = t_in_s;                       // max(T_in, T_in - 3)
        const size_t y1_cat_s = static_cast<size_t>(kCnnCache1Frames) + t1_s;
        const size_t t2_s = static_cast<size_t>(kUpFactor) * t1_s;
        const size_t x_up_cat_s = static_cast<size_t>(kCnnCache2Frames) + t2_s;
        const size_t tp_s = static_cast<size_t>(2 * max_L - 1);

        auto req_dim = [](size_t rows, int cols, size_t& out) -> bool {
            return checked_mul_size(rows, static_cast<size_t>(cols), out);
        };
        size_t e_xs = 0, e_x = 0, e_y1 = 0, e_y1_cat = 0, e_y2 = 0;
        size_t e_x_up_cat = 0, e_x_up = 0, e_x2 = 0, e_p = 0, e_ff = 0, e_mu = 0;
        if (!req_dim(t_in_s, kDModel, e_xs) ||
            !req_dim(t_c1_s, kDModel, e_x) ||
            !req_dim(t1_s, kDModel, e_y1) ||
            !req_dim(y1_cat_s, kDModel, e_y1_cat) ||
            !req_dim(t1_s, kDModel, e_y2) ||
            !req_dim(x_up_cat_s, kDModel, e_x_up_cat) ||
            !req_dim(t2_s, kDModel, e_x_up) ||
            !req_dim(t2_s, kDModel, e_x2) ||
            !req_dim(tp_s, kDModel, e_p) ||
            !req_dim(t2_s, kFfnDim, e_ff) ||
            !req_dim(t2_s, kMelDim, e_mu)) {
            err = "T2wConformerCuda: scratch size overflow";
            return false;
        }
        return ensure_float_buf(s_xs, cap_xs, e_xs, "cudaMalloc(conf_s_xs)", err) &&
               ensure_float_buf(s_x, cap_x, e_x, "cudaMalloc(conf_s_x)", err) &&
               ensure_float_buf(s_y1, cap_y1, e_y1, "cudaMalloc(conf_s_y1)", err) &&
               ensure_float_buf(s_y1_cat, cap_y1_cat, e_y1_cat, "cudaMalloc(conf_s_y1_cat)", err) &&
               ensure_float_buf(s_y2, cap_y2, e_y2, "cudaMalloc(conf_s_y2)", err) &&
               ensure_float_buf(s_x_up_cat, cap_x_up_cat, e_x_up_cat, "cudaMalloc(conf_s_x_up_cat)", err) &&
               ensure_float_buf(s_x_up, cap_x_up, e_x_up, "cudaMalloc(conf_s_x_up)", err) &&
               ensure_float_buf(s_x2, cap_x2, e_x2, "cudaMalloc(conf_s_x2)", err) &&
               ensure_float_buf(s_norm, cap_norm, e_x2, "cudaMalloc(conf_s_norm)", err) &&
               ensure_float_buf(s_q, cap_q, e_x2, "cudaMalloc(conf_s_q)", err) &&
               ensure_float_buf(s_k, cap_k, e_x2, "cudaMalloc(conf_s_k)", err) &&
               ensure_float_buf(s_v, cap_v, e_x2, "cudaMalloc(conf_s_v)", err) &&
               ensure_float_buf(s_p, cap_p, e_p, "cudaMalloc(conf_s_p)", err) &&
               ensure_float_buf(s_merged, cap_merged, e_x2, "cudaMalloc(conf_s_merged)", err) &&
               ensure_float_buf(s_proj, cap_proj, e_x2, "cudaMalloc(conf_s_proj)", err) &&
               ensure_float_buf(s_ff, cap_ff, e_ff, "cudaMalloc(conf_s_ff)", err) &&
               ensure_float_buf(s_mu, cap_mu, e_mu, "cudaMalloc(conf_s_mu)", err);
    }

    bool enqueue_conv1d_valid(const DeviceConv& conv, const float* x, int T_in, float* y,
                              std::string& err) {
        const int K = conv.kernel_size;
        const int Cin = conv.in_ch;
        const int Cout = conv.out_ch;
        const int T_out = T_in - K + 1;
        if (T_out <= 0) {
            err = "T2wConformerCuda: invalid conv1d T_out <= 0";
            return false;
        }
        for (int k = 0; k < K; ++k) {
            const float* xk = x + static_cast<size_t>(k) * Cin;
            const float* wk = conv.w_by_k + static_cast<size_t>(k) * Cout * Cin;
            if (!gemm_f32_nt(blas, T_out, Cout, Cin, xk, wk, y, (k == 0) ? 0.0f : 1.0f, err)) {
                return false;
            }
        }
        return true;
    }

    bool enqueue_conformer_layer(const DeviceLayer& w,
                                 float* x,
                                 int Tq,
                                 int T_cache,
                                 int cache_cap,
                                 const float* pe_slice,
                                 float* k_cache,
                                 float* v_cache,
                                 std::string& err) {
        const int L = T_cache + Tq;
        const int Tp = 2 * L - 1;
        const uint32_t tq_u = static_cast<uint32_t>(Tq);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        const dim3 grid_d(static_cast<uint32_t>((kDModel + 255) / 256), tq_u);
        const dim3 grid_ff(static_cast<uint32_t>((kFfnDim + 255) / 256), tq_u);

        // 1. Pre-norm for MHA (eps = 1e-12)
        conf_layernorm_f32_kernel<<<tq_u, 256, 0, stream>>>(
            x, s_norm, w.norm_mha_w, w.norm_mha_b, tq_u, kDModel, kConformerNormEps, 1.0f);

        // 2. Q, K_new, V_new projections + bias
        if (!gemm_f32_nt(blas, Tq, kDModel, kDModel, s_norm, w.q_w, s_q, 0.0f, err) ||
            !gemm_f32_nt(blas, Tq, kDModel, kDModel, s_norm, w.k_w, s_k, 0.0f, err) ||
            !gemm_f32_nt(blas, Tq, kDModel, kDModel, s_norm, w.v_w, s_v, 0.0f, err)) {
            return false;
        }
        conf_add_bias_act_f32_kernel<0><<<grid_d, 256, 0, stream>>>(s_q, w.q_b, tq_u, kDModel);
        conf_add_bias_act_f32_kernel<0><<<grid_d, 256, 0, stream>>>(s_k, w.k_b, tq_u, kDModel);
        conf_add_bias_act_f32_kernel<0><<<grid_d, 256, 0, stream>>>(s_v, w.v_b, tq_u, kDModel);

        // 3. Append K_new, V_new into [8, cache_cap, 64]
        conf_store_kv_f32_kernel<<<grid_d, 256, 0, stream>>>(
            s_k, s_v, k_cache, v_cache, tq_u, static_cast<uint32_t>(T_cache),
            static_cast<uint32_t>(cache_cap));

        // 4. Relative positional projection: P[Tp, 512] = pe_slice @ pos_w^T (no bias)
        if (!gemm_f32_nt(blas, Tp, kDModel, kDModel, pe_slice, w.pos_w, s_p, 0.0f, err)) {
            return false;
        }

        // 5. Fused Multi-head RelPos attention (online FP32 softmax, 4 warps/block)
        const uint32_t n_warps = tq_u * static_cast<uint32_t>(kNumHeads);
        const uint32_t attn_blocks = (n_warps + 3u) / 4u;
        conf_relpos_attn_f32_kernel<<<attn_blocks, 128, 0, stream>>>(
            s_q, w.pos_bias_u, w.pos_bias_v, k_cache, v_cache, s_p, s_merged,
            tq_u, static_cast<uint32_t>(L), static_cast<uint32_t>(cache_cap), attn_scale);

        // 6. Output linear projection + bias + residual
        if (!gemm_f32_nt(blas, Tq, kDModel, kDModel, s_merged, w.out_w, s_proj, 0.0f, err)) {
            return false;
        }
        conf_add_bias_res_f32_kernel<<<grid_d, 256, 0, stream>>>(x, s_proj, w.out_b, tq_u, kDModel);

        // 7. Pre-norm for FFN (eps = 1e-12)
        conf_layernorm_f32_kernel<<<tq_u, 256, 0, stream>>>(
            x, s_norm, w.norm_ff_w, w.norm_ff_b, tq_u, kDModel, kConformerNormEps, 1.0f);

        // 8. Positionwise FFN: w_2(SiLU(w_1(h))) + bias + residual
        if (!gemm_f32_nt(blas, Tq, kFfnDim, kDModel, s_norm, w.ff_w1_w, s_ff, 0.0f, err)) {
            return false;
        }
        conf_add_bias_act_f32_kernel<2><<<grid_ff, 256, 0, stream>>>(s_ff, w.ff_w1_b, tq_u, kFfnDim);
        if (!gemm_f32_nt(blas, Tq, kDModel, kFfnDim, s_ff, w.ff_w2_w, s_proj, 0.0f, err)) {
            return false;
        }
        conf_add_bias_res_f32_kernel<<<grid_d, 256, 0, stream>>>(x, s_proj, w.ff_w2_b, tq_u, kDModel);

        return cuda_check(cudaPeekAtLastError(), "T2wConformerCuda layer kernel launch", err);
    }

    bool bind_weights(const uint8_t* base, size_t arena_bytes, const T2wConfCudaLayout& layout,
                      std::string& err) {
        const float* base_f = reinterpret_cast<const float*>(base);
        auto ptr = [&](size_t off) -> const float* {
            return reinterpret_cast<const float*>(base + off);
        };
        if (!validate_mat_f32(layout.embed_lin_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, "embed_lin_w", err) ||
            !validate_vec_f32(layout.embed_lin_b, kDModel, arena_bytes, "embed_lin_b", err) ||
            !validate_vec_f32(layout.embed_ln_w, kDModel, arena_bytes, "embed_ln_w", err) ||
            !validate_vec_f32(layout.embed_ln_b, kDModel, arena_bytes, "embed_ln_b", err) ||
            !bind_conv_layout(base_f, arena_bytes, layout.pre_conv1, kPreConv1Kernel, kDModel, kDModel, "pre_conv1", pre_conv1, err) ||
            !bind_conv_layout(base_f, arena_bytes, layout.pre_conv2, kPreConv2Kernel, kDModel, kDModel, "pre_conv2", pre_conv2, err) ||
            !bind_conv_layout(base_f, arena_bytes, layout.up_conv, kUpConvKernel, kDModel, kDModel, "up_conv", up_conv, err) ||
            !validate_mat_f32(layout.up_embed_lin_w, kDModel, kDModel, kDModel, kDModel, arena_bytes, "up_embed_lin_w", err) ||
            !validate_vec_f32(layout.up_embed_lin_b, kDModel, arena_bytes, "up_embed_lin_b", err) ||
            !validate_vec_f32(layout.up_embed_ln_w, kDModel, arena_bytes, "up_embed_ln_w", err) ||
            !validate_vec_f32(layout.up_embed_ln_b, kDModel, arena_bytes, "up_embed_ln_b", err) ||
            !validate_vec_f32(layout.after_norm_w, kDModel, arena_bytes, "after_norm_w", err) ||
            !validate_vec_f32(layout.after_norm_b, kDModel, arena_bytes, "after_norm_b", err) ||
            !validate_mat_f32(layout.encoder_proj_w, kMelDim, kDModel, kMelDim, kDModel, arena_bytes, "encoder_proj_w", err) ||
            !validate_vec_f32(layout.encoder_proj_b, kMelDim, arena_bytes, "encoder_proj_b", err)) {
            return false;
        }
        embed_lin_w = ptr(layout.embed_lin_w);
        embed_lin_b = ptr(layout.embed_lin_b);
        embed_ln_w = ptr(layout.embed_ln_w);
        embed_ln_b = ptr(layout.embed_ln_b);
        up_embed_lin_w = ptr(layout.up_embed_lin_w);
        up_embed_lin_b = ptr(layout.up_embed_lin_b);
        up_embed_ln_w = ptr(layout.up_embed_ln_w);
        up_embed_ln_b = ptr(layout.up_embed_ln_b);
        after_norm_w = ptr(layout.after_norm_w);
        after_norm_b = ptr(layout.after_norm_b);
        encoder_proj_w = ptr(layout.encoder_proj_w);
        encoder_proj_b = ptr(layout.encoder_proj_b);

        for (int l = 0; l < kNumEncLayers; ++l) {
            const std::string tag = "enc_layers." + std::to_string(l);
            if (!bind_layer_layout(base, arena_bytes, layout.enc_layers_layout[static_cast<size_t>(l)],
                                   tag.c_str(), enc_layers[static_cast<size_t>(l)], err)) {
                return false;
            }
        }
        for (int l = 0; l < kNumUpEncLayers; ++l) {
            const std::string tag = "up_enc_layers." + std::to_string(l);
            if (!bind_layer_layout(base, arena_bytes, layout.up_enc_layers_layout[static_cast<size_t>(l)],
                                   tag.c_str(), up_enc_layers[static_cast<size_t>(l)], err)) {
                return false;
            }
        }
        return true;
    }

    bool trim_kv_layer(float* d_kv, int cache_cap, int prompt_len, int cur_len, int keep_tail,
                       std::string& err) {
        const size_t dst_off = static_cast<size_t>(prompt_len) * kHeadDim;
        const size_t src_off = static_cast<size_t>(cur_len - keep_tail) * kHeadDim;
        const size_t row_bytes = static_cast<size_t>(keep_tail) * kHeadDim * sizeof(float);
        const size_t cap_pitch = static_cast<size_t>(cache_cap) * kHeadDim * sizeof(float);
        // Non-overlapping two-stage copy via dedicated s_trim_kv buffer.
        return cuda_check(cudaMemcpy2DAsync(s_trim_kv, row_bytes,
                                            d_kv + src_off, cap_pitch,
                                            row_bytes, kNumHeads,
                                            cudaMemcpyDeviceToDevice, stream),
                          "cudaMemcpy2DAsync(conf_trim_stage1)", err) &&
               cuda_check(cudaMemcpy2DAsync(d_kv + dst_off, cap_pitch,
                                            s_trim_kv, row_bytes,
                                            row_bytes, kNumHeads,
                                            cudaMemcpyDeviceToDevice, stream),
                          "cudaMemcpy2DAsync(conf_trim_stage2)", err);
    }
};

bool t2w_conformer_cuda_is_available() {
    return cuda_detail::cuda_available();
}

T2wConformerCuda* t2w_conformer_cuda_create(const std::vector<uint8_t>& weight_arena,
                                            const T2wConfCudaLayout& layout,
                                            std::string& err) {
    if (!cuda_detail::cuda_available()) {
        err = "T2wConformerCuda: no CUDA device available";
        return nullptr;
    }
    if (layout.d_model != kDModel || layout.ffn_dim != kFfnDim ||
        layout.n_heads != kNumHeads || layout.head_dim != kHeadDim ||
        layout.enc_layers != kNumEncLayers || layout.up_enc_layers != kNumUpEncLayers ||
        layout.mel_dim != kMelDim ||
        layout.enc_layers_layout.size() != static_cast<size_t>(kNumEncLayers) ||
        layout.up_enc_layers_layout.size() != static_cast<size_t>(kNumUpEncLayers)) {
        err = "T2wConformerCuda: unsupported model geometry";
        return nullptr;
    }
    if (weight_arena.empty()) {
        err = "T2wConformerCuda: empty weight arena";
        return nullptr;
    }

    const size_t arena_bytes = weight_arena.size();
    std::unique_ptr<T2wConformerCuda> st(new T2wConformerCuda());
    // Validate all layout shapes and offsets against weight_arena before allocating GPU memory.
    if (!st->bind_weights(weight_arena.data(), arena_bytes, layout, err)) {
        return nullptr;
    }

    if (!cuda_check(cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags(conf)", err) ||
        !cublas_check(cublasCreate(&st->blas), "cublasCreate(conf)", err) ||
        !cublas_check(cublasSetStream(st->blas, st->stream), "cublasSetStream(conf)", err)) {
        return nullptr;
    }

    void* raw_w = nullptr;
    if (!st->alloc_raw(raw_w, arena_bytes, st->weights_bytes, "cudaMalloc(conf_weights)", err)) {
        return nullptr;
    }
    st->d_weights = static_cast<uint8_t*>(raw_w);
    if (!cuda_check(cudaMemcpyAsync(st->d_weights, weight_arena.data(), arena_bytes,
                                    cudaMemcpyHostToDevice, st->stream),
                    "cudaMemcpyAsync(conf_weights)", err)) {
        return nullptr;
    }
    if (!st->bind_weights(st->d_weights, arena_bytes, layout, err)) {
        return nullptr;
    }

    const size_t trim_bytes =
        static_cast<size_t>(kNumHeads) * static_cast<size_t>(kO5MelHistoryFrames) * kHeadDim * sizeof(float);
    void* raw_trim = nullptr;
    if (!st->alloc_raw(raw_trim, trim_bytes, st->trim_kv_bytes, "cudaMalloc(conf_trim_kv)", err)) {
        return nullptr;
    }
    st->s_trim_kv = static_cast<float*>(raw_trim);

    if (!cuda_check(cudaStreamSynchronize(st->stream), "cudaStreamSynchronize(conf_create)", err)) {
        return nullptr;
    }
    return st.release();
}

void t2w_conformer_cuda_destroy(T2wConformerCuda* state) {
    delete state;
}

size_t t2w_conformer_cuda_alloc_bytes(const T2wConformerCuda* state) {
    return state ? state->alloc_bytes : 0u;
}

bool t2w_conformer_cuda_init_prompt_cache(T2wConformerCuda* state,
                                          const float* cnn_cache1,
                                          size_t cnn1_floats,
                                          const float* cnn_cache2,
                                          size_t cnn2_floats,
                                          const std::vector<std::vector<float>>& prompt_k_packed,
                                          const std::vector<std::vector<float>>& prompt_v_packed,
                                          int prompt_frames,
                                          std::string& err) {
    if (!state) {
        err = "T2wConformerCuda: null state";
        return false;
    }
    if (!cnn_cache1 || !cnn_cache2 ||
        cnn1_floats != static_cast<size_t>(kCnnCache1Frames) * kDModel ||
        cnn2_floats != static_cast<size_t>(kCnnCache2Frames) * kDModel) {
        err = "T2wConformerCuda: invalid CNN prompt cache dimensions";
        return false;
    }
    if (prompt_frames <= 0 || prompt_frames > kMaxPromptFrames || (prompt_frames % 2) != 0) {
        err = "T2wConformerCuda: invalid prompt_frames (" + std::to_string(prompt_frames) + ")";
        return false;
    }
    if (prompt_k_packed.size() != static_cast<size_t>(kTotalLayers) ||
        prompt_v_packed.size() != static_cast<size_t>(kTotalLayers)) {
        err = "T2wConformerCuda: prompt KV cache layer count mismatch";
        return false;
    }
    const int prompt_tok = prompt_frames / 2;
    for (int l = 0; l < kTotalLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        const int valid_t = (l < kNumEncLayers) ? prompt_tok : prompt_frames;
        const size_t exp_floats = static_cast<size_t>(kNumHeads) * static_cast<size_t>(valid_t) * kHeadDim;
        if (prompt_k_packed[li].size() != exp_floats || prompt_v_packed[li].size() != exp_floats) {
            err = "T2wConformerCuda: prompt KV cache size mismatch at layer " + std::to_string(l);
            return false;
        }
    }

    state->free_prompt_buffers();
    state->prompt_mel = prompt_frames;
    state->prompt_tok = prompt_tok;
    state->tok_cap = prompt_tok + kO5TokHistoryFrames + kKvCapSlack;
    state->mel_cap = prompt_frames + kO5MelHistoryFrames + kKvCapSlack;

    const size_t cnn1_bytes = cnn1_floats * sizeof(float);
    const size_t cnn2_bytes = cnn2_floats * sizeof(float);
    void* raw = nullptr;
    size_t rb = 0;
    if (!state->alloc_raw(raw, cnn1_bytes, state->prompt_cnn1_bytes, "cudaMalloc(conf_p_cnn1)", err)) {
        state->free_prompt_buffers();
        return false;
    }
    state->d_prompt_cnn1 = static_cast<float*>(raw);
    if (!state->alloc_raw(raw, cnn1_bytes, rb, "cudaMalloc(conf_cnn1)", err)) {
        state->free_prompt_buffers();
        return false;
    }
    state->d_cnn1 = static_cast<float*>(raw);
    if (!state->alloc_raw(raw, cnn2_bytes, state->prompt_cnn2_bytes, "cudaMalloc(conf_p_cnn2)", err)) {
        state->free_prompt_buffers();
        return false;
    }
    state->d_prompt_cnn2 = static_cast<float*>(raw);
    if (!state->alloc_raw(raw, cnn2_bytes, rb, "cudaMalloc(conf_cnn2)", err)) {
        state->free_prompt_buffers();
        return false;
    }
    state->d_cnn2 = static_cast<float*>(raw);

    if (!cuda_check(cudaMemcpyAsync(state->d_prompt_cnn1, cnn_cache1, cnn1_bytes,
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(conf_p_cnn1)", err) ||
        !cuda_check(cudaMemcpyAsync(state->d_prompt_cnn2, cnn_cache2, cnn2_bytes,
                                    cudaMemcpyHostToDevice, state->stream),
                    "cudaMemcpyAsync(conf_p_cnn2)", err)) {
        state->free_prompt_buffers();
        return false;
    }

    for (int l = 0; l < kTotalLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        const int valid_t = (l < kNumEncLayers) ? prompt_tok : prompt_frames;
        const int cap = (l < kNumEncLayers) ? state->tok_cap : state->mel_cap;
        const size_t p_bytes =
            static_cast<size_t>(kNumHeads) * static_cast<size_t>(valid_t) * kHeadDim * sizeof(float);
        const size_t c_bytes =
            static_cast<size_t>(kNumHeads) * static_cast<size_t>(cap) * kHeadDim * sizeof(float);

        if (!state->alloc_raw(raw, p_bytes, state->prompt_kv_bytes[li], "cudaMalloc(conf_pk)", err)) {
            state->free_prompt_buffers();
            return false;
        }
        state->d_prompt_k[li] = static_cast<float*>(raw);
        if (!state->alloc_raw(raw, p_bytes, rb, "cudaMalloc(conf_pv)", err)) {
            state->free_prompt_buffers();
            return false;
        }
        state->d_prompt_v[li] = static_cast<float*>(raw);
        if (!state->alloc_raw(raw, c_bytes, state->kv_cache_bytes[li], "cudaMalloc(conf_kc)", err)) {
            state->free_prompt_buffers();
            return false;
        }
        state->d_k_cache[li] = static_cast<float*>(raw);
        if (!state->alloc_raw(raw, c_bytes, rb, "cudaMalloc(conf_vc)", err)) {
            state->free_prompt_buffers();
            return false;
        }
        state->d_v_cache[li] = static_cast<float*>(raw);

        if (!cuda_check(cudaMemcpyAsync(state->d_prompt_k[li], prompt_k_packed[li].data(), p_bytes,
                                        cudaMemcpyHostToDevice, state->stream),
                        "cudaMemcpyAsync(conf_pk)", err) ||
            !cuda_check(cudaMemcpyAsync(state->d_prompt_v[li], prompt_v_packed[li].data(), p_bytes,
                                        cudaMemcpyHostToDevice, state->stream),
                        "cudaMemcpyAsync(conf_pv)", err)) {
            state->free_prompt_buffers();
            return false;
        }
    }

    if (!state->ensure_pe(state->mel_cap, err) ||
        !state->ensure_scratch(kInitialTokCap, state->mel_cap, err)) {
        state->free_prompt_buffers();
        return false;
    }

    state->cache_ready = true;
    if (!t2w_conformer_cuda_reset_to_prompt(state, err)) {
        state->free_prompt_buffers();
        return false;
    }
    return true;
}

bool t2w_conformer_cuda_reset_to_prompt(T2wConformerCuda* state, std::string& err) {
    if (!state || !state->cache_ready) {
        err = "T2wConformerCuda: prompt cache not initialized";
        return false;
    }
    const size_t cnn1_bytes = static_cast<size_t>(kCnnCache1Frames) * kDModel * sizeof(float);
    const size_t cnn2_bytes = static_cast<size_t>(kCnnCache2Frames) * kDModel * sizeof(float);
    if (!cuda_check(cudaMemcpyAsync(state->d_cnn1, state->d_prompt_cnn1, cnn1_bytes,
                                    cudaMemcpyDeviceToDevice, state->stream),
                    "cudaMemcpyAsync(conf_reset_cnn1)", err) ||
        !cuda_check(cudaMemcpyAsync(state->d_cnn2, state->d_prompt_cnn2, cnn2_bytes,
                                    cudaMemcpyDeviceToDevice, state->stream),
                    "cudaMemcpyAsync(conf_reset_cnn2)", err)) {
        return false;
    }
    for (int l = 0; l < kTotalLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        const int valid_t = (l < kNumEncLayers) ? state->prompt_tok : state->prompt_mel;
        const int cap = (l < kNumEncLayers) ? state->tok_cap : state->mel_cap;
        const size_t row_bytes = static_cast<size_t>(valid_t) * kHeadDim * sizeof(float);
        const size_t cap_pitch = static_cast<size_t>(cap) * kHeadDim * sizeof(float);
        if (!cuda_check(cudaMemcpy2DAsync(state->d_k_cache[li], cap_pitch,
                                          state->d_prompt_k[li], row_bytes,
                                          row_bytes, kNumHeads,
                                          cudaMemcpyDeviceToDevice, state->stream),
                        "cudaMemcpy2DAsync(conf_reset_k)", err) ||
            !cuda_check(cudaMemcpy2DAsync(state->d_v_cache[li], cap_pitch,
                                          state->d_prompt_v[li], row_bytes,
                                          row_bytes, kNumHeads,
                                          cudaMemcpyDeviceToDevice, state->stream),
                        "cudaMemcpy2DAsync(conf_reset_v)", err)) {
            return false;
        }
    }
    return cuda_check(cudaStreamSynchronize(state->stream), "cudaStreamSynchronize(conf_reset)", err);
}

bool t2w_conformer_cuda_encode_chunk(T2wConformerCuda* state,
                                     const float* xs_f32,
                                     int T_in,
                                     bool is_final,
                                     int& token_cache_len,
                                     int& mel_cache_len,
                                     std::vector<float>& mu_out,
                                     int& out_frames,
                                     std::string& err) {
    mu_out.clear();
    out_frames = 0;
    if (!state || !state->cache_ready) {
        err = "T2wConformerCuda: prompt cache not initialized";
        return false;
    }
    if (!xs_f32 || T_in <= 0 || T_in > kMaxChunkTokens) {
        err = "T2wConformerCuda: invalid chunk input (T_in=" + std::to_string(T_in) + ")";
        return false;
    }
    if (!is_final && T_in < kPreConv1Kernel) {
        err = "T2wConformerCuda: non-final chunk requires T_in >= 4, got " + std::to_string(T_in);
        return false;
    }
    if (token_cache_len < state->prompt_tok || mel_cache_len < state->prompt_mel ||
        token_cache_len > state->tok_cap || mel_cache_len > state->mel_cap) {
        err = "T2wConformerCuda: invalid cache lengths";
        return false;
    }

    const int T_conv1_in = is_final ? (T_in + kPreLookaheadLen) : T_in;
    const int t1 = T_conv1_in - kPreLookaheadLen;
    const int y1_cat_len = kCnnCache1Frames + t1;
    const int T2 = kUpFactor * t1;
    const int x_up_cat_len = kCnnCache2Frames + T2;

    const int64_t L_tok_64 = static_cast<int64_t>(token_cache_len) + t1;
    const int64_t L_mel_64 = static_cast<int64_t>(mel_cache_len) + T2;
    const int64_t max_L_64 = std::max(L_tok_64, L_mel_64);
    if (L_tok_64 <= 0 || L_mel_64 <= 0 || max_L_64 > kMaxPeExtent) {
        err = "T2wConformerCuda: total sequence length exceeds PE limit";
        return false;
    }
    const int L_tok = static_cast<int>(L_tok_64);
    const int L_mel = static_cast<int>(L_mel_64);
    const int max_L = static_cast<int>(max_L_64);

    // Ensure capacities before modifying any device caches.
    if (!state->ensure_kv_cap(/*is_mel=*/false, L_tok, token_cache_len, err) ||
        !state->ensure_kv_cap(/*is_mel=*/true, L_mel, mel_cache_len, err) ||
        !state->ensure_pe(max_L, err) ||
        !state->ensure_scratch(T_in, max_L, err)) {
        return false;
    }

    size_t xs_bytes = 0, mu_floats = 0, mu_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(T_in) * kDModel, sizeof(float), xs_bytes) ||
        !checked_mul_size(static_cast<size_t>(T2), static_cast<size_t>(kMelDim), mu_floats) ||
        !checked_mul_size(mu_floats, sizeof(float), mu_bytes)) {
        err = "T2wConformerCuda: chunk byte size overflow";
        return false;
    }

    // Pre-allocate host output before mutating GPU KV/CNN caches so host OOM cannot leave dirty caches.
    mu_out.resize(mu_floats);
    struct MuClearGuard {
        std::vector<float>& vec;
        bool committed = false;
        ~MuClearGuard() {
            if (!committed) vec.clear();
        }
    } mu_guard{mu_out};

    const float emb_scale = std::sqrt(static_cast<float>(kDModel));
    const uint32_t t_in_u = static_cast<uint32_t>(T_in);
    const uint32_t t1_u = static_cast<uint32_t>(t1);
    const uint32_t t2_u = static_cast<uint32_t>(T2);
    const dim3 grid_d_in(static_cast<uint32_t>((kDModel + 255) / 256), t_in_u);
    const dim3 grid_d_t1(static_cast<uint32_t>((kDModel + 255) / 256), t1_u);
    const dim3 grid_d_t2(static_cast<uint32_t>((kDModel + 255) / 256), t2_u);
    const dim3 grid_mel_t2(static_cast<uint32_t>((kMelDim + 255) / 256), t2_u);
    const dim3 grid_up_cat(static_cast<uint32_t>((kDModel + 255) / 256), static_cast<uint32_t>(x_up_cat_len));

    cudaStream_t stream = state->stream;
    cublasHandle_t blas = state->blas;

    // 1. Single H2D upload of token embeddings xs [T_in, 512]
    if (!cuda_check(cudaMemcpyAsync(state->s_xs, xs_f32, xs_bytes, cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync(conf_xs)", err)) {
        return false;
    }

    // 2. Embed: LayerNorm(Linear(xs, embed.out.0), embed.out.1, eps=1e-5) * sqrt(512)
    //    If is_final, right-pad 3 zero frames for pre_lookahead conv1.
    if (!gemm_f32_nt(blas, T_in, kDModel, kDModel, state->s_xs, state->embed_lin_w, state->s_x, 0.0f, err)) {
        return false;
    }
    conf_add_bias_act_f32_kernel<0><<<grid_d_in, 256, 0, stream>>>(
        state->s_x, state->embed_lin_b, t_in_u, kDModel);
    conf_layernorm_f32_kernel<<<t_in_u, 256, 0, stream>>>(
        state->s_x, state->s_x, state->embed_ln_w, state->embed_ln_b,
        t_in_u, kDModel, kEmbedNormEps, emb_scale);
    if (is_final) {
        if (!cuda_check(cudaMemsetAsync(state->s_x + static_cast<size_t>(T_in) * kDModel, 0,
                                        static_cast<size_t>(kPreLookaheadLen) * kDModel * sizeof(float), stream),
                        "cudaMemsetAsync(conf_final_pad)", err)) {
            return false;
        }
    }

    // 3. Pre-Lookahead: conv1 (K=4) + LeakyReLU(0.01) -> concat(cnn1[2], y1) -> conv2 (K=3) + x[0..t1)
    if (!state->enqueue_conv1d_valid(state->pre_conv1, state->s_x, T_conv1_in, state->s_y1, err)) {
        return false;
    }
    conf_add_bias_act_f32_kernel<1><<<grid_d_t1, 256, 0, stream>>>(
        state->s_y1, state->pre_conv1.bias, t1_u, kDModel);

    const size_t c1_bytes = static_cast<size_t>(kCnnCache1Frames) * kDModel * sizeof(float);
    const size_t t1_bytes = static_cast<size_t>(t1) * kDModel * sizeof(float);
    if (!cuda_check(cudaMemcpyAsync(state->s_y1_cat, state->d_cnn1, c1_bytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    "cudaMemcpyAsync(conf_y1_cat_c1)", err) ||
        !cuda_check(cudaMemcpyAsync(state->s_y1_cat + static_cast<size_t>(kCnnCache1Frames) * kDModel,
                                    state->s_y1, t1_bytes, cudaMemcpyDeviceToDevice, stream),
                    "cudaMemcpyAsync(conf_y1_cat_y1)", err) ||
        !cuda_check(cudaMemcpyAsync(state->d_cnn1,
                                    state->s_y1_cat + static_cast<size_t>(t1) * kDModel,
                                    c1_bytes, cudaMemcpyDeviceToDevice, stream),
                    "cudaMemcpyAsync(conf_cnn1_upd)", err)) {
        return false;
    }

    if (!state->enqueue_conv1d_valid(state->pre_conv2, state->s_y1_cat, y1_cat_len, state->s_y2, err)) {
        return false;
    }
    conf_add_bias_res_f32_kernel<<<grid_d_t1, 256, 0, stream>>>(
        state->s_y2, state->s_x, state->pre_conv2.bias, t1_u, kDModel);

    // 4. 6 Token-Rate RelPos Conformer layers (encoders.0..5)
    const float* pe_tok = state->d_pe_table + static_cast<size_t>(state->pe_extent - L_tok) * kDModel;
    for (int l = 0; l < kNumEncLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        if (!state->enqueue_conformer_layer(state->enc_layers[li], state->s_y2,
                                            t1, token_cache_len, state->tok_cap, pe_tok,
                                            state->d_k_cache[li], state->d_v_cache[li], err)) {
            return false;
        }
    }

    // 5. 2x Upsample1D: concat(cnn2[4], repeat2x(y2)) -> update cnn2 -> conv (K=5)
    conf_upsample2x_cat_f32_kernel<<<grid_up_cat, 256, 0, stream>>>(
        state->d_cnn2, state->s_y2, state->s_x_up_cat, t1_u, kDModel);
    const size_t c2_bytes = static_cast<size_t>(kCnnCache2Frames) * kDModel * sizeof(float);
    if (!cuda_check(cudaMemcpyAsync(state->d_cnn2,
                                    state->s_x_up_cat + static_cast<size_t>(T2) * kDModel,
                                    c2_bytes, cudaMemcpyDeviceToDevice, stream),
                    "cudaMemcpyAsync(conf_cnn2_upd)", err)) {
        return false;
    }
    if (!state->enqueue_conv1d_valid(state->up_conv, state->s_x_up_cat, x_up_cat_len, state->s_x_up, err)) {
        return false;
    }
    conf_add_bias_act_f32_kernel<0><<<grid_d_t2, 256, 0, stream>>>(
        state->s_x_up, state->up_conv.bias, t2_u, kDModel);

    // 6. Up-Embed: LayerNorm(Linear(x_up, up_embed.out.0), up_embed.out.1, eps=1e-5) * sqrt(512)
    if (!gemm_f32_nt(blas, T2, kDModel, kDModel, state->s_x_up, state->up_embed_lin_w, state->s_x2, 0.0f, err)) {
        return false;
    }
    conf_add_bias_act_f32_kernel<0><<<grid_d_t2, 256, 0, stream>>>(
        state->s_x2, state->up_embed_lin_b, t2_u, kDModel);
    conf_layernorm_f32_kernel<<<t2_u, 256, 0, stream>>>(
        state->s_x2, state->s_x2, state->up_embed_ln_w, state->up_embed_ln_b,
        t2_u, kDModel, kEmbedNormEps, emb_scale);

    // 7. 4 Mel-Rate RelPos Conformer layers (up_encoders.0..3)
    const float* pe_mel = state->d_pe_table + static_cast<size_t>(state->pe_extent - L_mel) * kDModel;
    for (int l = 0; l < kNumUpEncLayers; ++l) {
        const size_t li = static_cast<size_t>(kNumEncLayers + l);
        if (!state->enqueue_conformer_layer(state->up_enc_layers[static_cast<size_t>(l)], state->s_x2,
                                            T2, mel_cache_len, state->mel_cap, pe_mel,
                                            state->d_k_cache[li], state->d_v_cache[li], err)) {
            return false;
        }
    }

    // 8. After-Norm (eps=1e-5) + encoder_proj -> mu [T2, 80]
    conf_layernorm_f32_kernel<<<t2_u, 256, 0, stream>>>(
        state->s_x2, state->s_x2, state->after_norm_w, state->after_norm_b,
        t2_u, kDModel, kEmbedNormEps, 1.0f);
    if (!gemm_f32_nt(blas, T2, kMelDim, kDModel, state->s_x2, state->encoder_proj_w, state->s_mu, 0.0f, err)) {
        return false;
    }
    conf_add_bias_act_f32_kernel<0><<<grid_mel_t2, 256, 0, stream>>>(
        state->s_mu, state->encoder_proj_b, t2_u, kMelDim);

    if (!cuda_check(cudaPeekAtLastError(), "T2wConformerCuda post-proj kernel launch", err)) {
        return false;
    }

    // 9. O5 streaming attention cache trim (non-overlapping via s_trim_kv)
    int next_tok_len = L_tok;
    int next_mel_len = L_mel;
    if (next_mel_len > state->prompt_mel + kO5MelHistoryFrames) {
        for (int l = 0; l < kNumEncLayers; ++l) {
            const size_t li = static_cast<size_t>(l);
            if (!state->trim_kv_layer(state->d_k_cache[li], state->tok_cap,
                                      state->prompt_tok, next_tok_len, kO5TokHistoryFrames, err) ||
                !state->trim_kv_layer(state->d_v_cache[li], state->tok_cap,
                                      state->prompt_tok, next_tok_len, kO5TokHistoryFrames, err)) {
                return false;
            }
        }
        next_tok_len = state->prompt_tok + kO5TokHistoryFrames;
        for (int l = kNumEncLayers; l < kTotalLayers; ++l) {
            const size_t li = static_cast<size_t>(l);
            if (!state->trim_kv_layer(state->d_k_cache[li], state->mel_cap,
                                      state->prompt_mel, next_mel_len, kO5MelHistoryFrames, err) ||
                !state->trim_kv_layer(state->d_v_cache[li], state->mel_cap,
                                      state->prompt_mel, next_mel_len, kO5MelHistoryFrames, err)) {
                return false;
            }
        }
        next_mel_len = state->prompt_mel + kO5MelHistoryFrames;
    }

    // Single D2H copy of mu_out [T2, 80] and sync; advance host cache lengths only on success.
    if (!cuda_check(cudaMemcpyAsync(mu_out.data(), state->s_mu, mu_bytes,
                                    cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync(conf_mu_d2h)", err) ||
        !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(conf_encode)", err)) {
        return false;
    }

    mu_guard.committed = true;
    token_cache_len = next_tok_len;
    mel_cache_len = next_mel_len;
    out_frames = T2;
    return true;
}

}  // namespace strata_omni
