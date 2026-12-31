// terminal/tools/omni/t2w_hift_cuda.cu - NVIDIA CUDA/cuBLAS backend for O5 Causal HiFT (F0 + Decoder).
// FP32 weights + FP32 activations, single reusable GPU weight arena, zero per-layer H2D/D2H round-trips.
#include "t2w_hift_cuda.hpp"
#include "omni_cuda_internal.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

namespace {

using cuda_detail::align256;
using cuda_detail::checked_mul_size;
using cuda_detail::cublas_check;
using cuda_detail::cuda_check;
using cuda_detail::gemm_f32_nn;
using cuda_detail::warp_sum_f32;

constexpr int kMelChannels = 80;
constexpr int kSpecChannels = 18;
constexpr int kF0Layers = HiftF0WeightsView::kLayers;
constexpr int64_t kF0Channels = 512;
constexpr int kScales = HiftDecoderWeightsView::kScales;
constexpr int kBranches = HiftDecoderScaleView::kBranches;
constexpr int kPairs = HiftResBlockView::kPairs;
constexpr float kSnakeEps = 1e-9f;

inline int residual_dilation(int p) {
    return 2 * p + 1;
}

inline bool fits_i32_pos(int64_t v) {
    return v > 0 && v <= static_cast<int64_t>(INT_MAX);
}

inline bool checked_mul_i64_pos(int64_t a, int64_t b, size_t& out) {
    if (a <= 0 || b <= 0) return false;
    return checked_mul_size(static_cast<size_t>(a), static_cast<size_t>(b), out);
}

__global__ void hift_im2col_stride1_f32_kernel(const float* __restrict__ x,
                                               float* __restrict__ col,
                                               uint32_t c_in,
                                               uint32_t k,
                                               uint32_t T_in,
                                               uint32_t x_stride,
                                               uint32_t x_off,
                                               uint32_t T_out,
                                               uint32_t dilation,
                                               int32_t pad_left) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T_out || row >= c_in * k) return;
    const uint32_t ic = row / k;
    const uint32_t kk = row - ic * k;
    const int32_t shift = pad_left - static_cast<int32_t>(kk * dilation);
    const int32_t ti = static_cast<int32_t>(t) - shift;
    col[static_cast<size_t>(row) * T_out + t] =
        (ti >= 0 && ti < static_cast<int32_t>(T_in))
            ? x[static_cast<size_t>(ic) * x_stride + x_off + static_cast<uint32_t>(ti)]
            : 0.0f;
}

__global__ void hift_im2col_strided_f32_kernel(const float* __restrict__ x,
                                               float* __restrict__ col,
                                               uint32_t c_in,
                                               uint32_t k,
                                               uint32_t T_in,
                                               uint32_t x_stride,
                                               uint32_t x_off,
                                               uint32_t T_out,
                                               uint32_t stride,
                                               uint32_t dilation,
                                               int32_t pad_left) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T_out || row >= c_in * k) return;
    const uint32_t ic = row / k;
    const uint32_t kk = row - ic * k;
    const int32_t k_off = static_cast<int32_t>(kk * dilation) - pad_left;
    const int32_t ti = static_cast<int32_t>(t * stride) + k_off;
    col[static_cast<size_t>(row) * T_out + t] =
        (ti >= 0 && ti < static_cast<int32_t>(T_in))
            ? x[static_cast<size_t>(ic) * x_stride + x_off + static_cast<uint32_t>(ti)]
            : 0.0f;
}

__global__ void hift_add_bias_f32_kernel(float* __restrict__ y,
                                         const float* __restrict__ bias,
                                         uint32_t C,
                                         uint32_t T) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || c >= C) return;
    y[static_cast<size_t>(c) * T + t] += bias[c];
}

__global__ void hift_add_bias_elu_f32_kernel(float* __restrict__ y,
                                             const float* __restrict__ bias,
                                             uint32_t C,
                                             uint32_t T) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || c >= C) return;
    const size_t idx = static_cast<size_t>(c) * T + t;
    const float v = y[idx] + bias[c];
    y[idx] = (v <= 0.0f) ? (expf(v) - 1.0f) : v;
}

__global__ void hift_snake_f32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ alpha,
                                      float* __restrict__ y,
                                      uint32_t C,
                                      uint32_t T,
                                      uint32_t x_stride,
                                      uint32_t x_off) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || c >= C) return;
    const float xv = x[static_cast<size_t>(c) * x_stride + x_off + t];
    const float a = alpha[c];
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647692;
    const double ang_d = static_cast<double>(xv) * static_cast<double>(a);
    const float ang_r = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
    const float s = __sinf(ang_r);
    y[static_cast<size_t>(c) * T + t] = xv + (s * s) / (a + kSnakeEps);
}

__global__ void hift_leaky_relu_f32_kernel(float* __restrict__ x,
                                           uint32_t total,
                                           float slope) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    const float v = x[gid];
    if (v < 0.0f) x[gid] = v * slope;
}

__global__ void hift_upsample_nearest_f32_kernel(const float* __restrict__ x,
                                                 float* __restrict__ y,
                                                 uint32_t C,
                                                 uint32_t T_in,
                                                 uint32_t x_stride,
                                                 uint32_t rate) {
    const uint32_t T_out = T_in * rate;
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T_out || c >= C) return;
    y[static_cast<size_t>(c) * T_out + t] = x[static_cast<size_t>(c) * x_stride + (t / rate)];
}

__global__ void hift_reflect_left1_f32_kernel(const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t C,
                                              uint32_t T_in,
                                              uint32_t x_stride) {
    const uint32_t T_out = T_in + 1u;
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T_out || c >= C) return;
    const uint32_t src_t = (t == 0u) ? 1u : (t - 1u);
    y[static_cast<size_t>(c) * T_out + t] = x[static_cast<size_t>(c) * x_stride + src_t];
}

__global__ void hift_add_inplace_f32_kernel(float* __restrict__ y,
                                            const float* __restrict__ x,
                                            uint32_t C,
                                            uint32_t T,
                                            uint32_t y_stride,
                                            uint32_t x_stride,
                                            uint32_t x_off) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || c >= C) return;
    y[static_cast<size_t>(c) * y_stride + t] +=
        x[static_cast<size_t>(c) * x_stride + x_off + t];
}

__global__ void hift_scale_inplace_f32_kernel(float* __restrict__ x,
                                              uint32_t total,
                                              float scale) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    x[gid] *= scale;
}

// 1 block per time frame t (256 threads = 8 warps).
__global__ void hift_f0_classify_f32_kernel(const float* __restrict__ feat,
                                            const float* __restrict__ cls_w,
                                            float cls_b,
                                            float* __restrict__ f0_out,
                                            uint32_t C,
                                            uint32_t T) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float red[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    float sum = 0.0f;
    for (uint32_t c = tid; c < C; c += blockDim.x) {
        sum += feat[static_cast<size_t>(c) * T + t] * cls_w[c];
    }
    sum = warp_sum_f32(sum);
    if (lane == 0u) red[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < 8u) ? red[lane] : 0.0f;
        total = warp_sum_f32(total);
        if (lane == 0u) f0_out[t] = fabsf(total + cls_b);
    }
}

struct CudaConv {
    int64_t k = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    const float* weight = nullptr;
    const float* bias = nullptr;
};

struct CudaResBlock {
    std::array<const float*, kPairs> alpha1{};
    std::array<CudaConv, kPairs> conv1;
    std::array<const float*, kPairs> alpha2{};
    std::array<CudaConv, kPairs> conv2;
};

struct CudaScale {
    int rate = 0;
    int stride = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    CudaConv up;
    CudaConv source_down;
    CudaResBlock source_resblock;
    std::array<CudaResBlock, kBranches> resblocks;
    HiftResidualHistory source_hist{};
    std::array<HiftResidualHistory, kBranches> branch_hist{};
    int64_t max_sr_k = 1;
    int64_t max_rb_k = 1;
};

struct DeviceTensor {
    float* ptr = nullptr;
    int64_t C = 0;
    int64_t T = 0;
    int64_t stride = 0;
    int64_t offset = 0;
};

struct ScratchBuf {
    float* ptr = nullptr;
    size_t cap = 0;
};

inline void launch_2d(dim3& grid, dim3& block, uint32_t width, uint32_t height) {
    block = dim3(32u, 8u, 1u);
    grid = dim3((width + 31u) / 32u, (height + 7u) / 8u, 1u);
}

}  // namespace

struct T2wHiftCudaDecoder::Impl {
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    size_t alloc_bytes = 0;

    float lrelu_slope = 0.1f;
    float post_lrelu_slope = 0.01f;

    uint8_t* d_w_arena = nullptr;
    size_t w_arena_bytes = 0;

    std::array<CudaConv, kF0Layers> f0_condnet;
    const float* f0_cls_w = nullptr;
    int64_t f0_cls_c = 0;
    float f0_cls_b = 0.0f;

    CudaConv conv_pre;
    std::array<CudaScale, kScales> scales;
    CudaConv conv_post;

    // Reusable grow-on-demand device activation & im2col buffers
    ScratchBuf s_mel;
    ScratchBuf s_spec;
    ScratchBuf s_im2col;
    ScratchBuf s_x;
    ScratchBuf s_up;
    ScratchBuf s_src_down;
    ScratchBuf s_src_res;
    ScratchBuf s_res_act;
    ScratchBuf s_res_cur;
    ScratchBuf s_res_h;
    ScratchBuf s_branch_tmp;
    ScratchBuf s_post;
    ScratchBuf s_f0;

    // Reusable host staging buffer for packed mel rows
    std::vector<float> h_mel_pack;

    ~Impl() {
        auto drop_sb = [](ScratchBuf& sb) {
            if (sb.ptr) {
                (void)cudaFree(sb.ptr);
                sb.ptr = nullptr;
            }
            sb.cap = 0;
        };
        drop_sb(s_mel);
        drop_sb(s_spec);
        drop_sb(s_im2col);
        drop_sb(s_x);
        drop_sb(s_up);
        drop_sb(s_src_down);
        drop_sb(s_src_res);
        drop_sb(s_res_act);
        drop_sb(s_res_cur);
        drop_sb(s_res_h);
        drop_sb(s_branch_tmp);
        drop_sb(s_post);
        drop_sb(s_f0);
        if (d_w_arena) {
            (void)cudaFree(d_w_arena);
            d_w_arena = nullptr;
        }
        if (blas) {
            (void)cublasDestroy(blas);
            blas = nullptr;
        }
        if (stream) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    bool ensure_buf(ScratchBuf& sb, size_t need_bytes, const char* what, std::string& err) {
        const size_t aligned = std::max<size_t>(align256(need_bytes), 256u);
        if (sb.ptr && sb.cap >= aligned) return true;
        void* raw = nullptr;
        if (!cuda_check(cudaMalloc(&raw, aligned), what, err)) {
            return false;
        }
        if (sb.ptr) {
            (void)cudaFree(sb.ptr);
            if (alloc_bytes >= sb.cap) alloc_bytes -= sb.cap;
            else alloc_bytes = 0;
        }
        sb.ptr = static_cast<float*>(raw);
        sb.cap = aligned;
        alloc_bytes += aligned;
        return true;
    }

    bool init(const HiftF0WeightsView& f0v, const HiftDecoderWeightsView& wv, std::string& err) {
        if (!cuda_detail::cuda_available()) {
            err = "T2wHiftCuda: no CUDA device available";
            return false;
        }
        if (f0v.cls_channels != kF0Channels || !f0v.cls_weight) {
            err = "T2wHiftCuda: invalid F0 classifier weights";
            return false;
        }
        if (wv.conv_pre.c_in != kMelChannels || wv.conv_pre.c_out != wv.scales[0].c_in) {
            err = "T2wHiftCuda: conv_pre channel mismatch";
            return false;
        }
        if (wv.conv_post.c_in != wv.scales[kScales - 1].c_out || wv.conv_post.c_out != kSpecChannels) {
            err = "T2wHiftCuda: conv_post channel mismatch";
            return false;
        }

        lrelu_slope = wv.lrelu_slope;
        post_lrelu_slope = wv.post_lrelu_slope;

        std::vector<uint8_t> arena;
        struct PendingConv {
            CudaConv* dst = nullptr;
            int64_t k = 0, c_in = 0, c_out = 0;
            size_t w_off = 0, b_off = 0;
        };
        struct PendingPtr {
            const float** dst = nullptr;
            size_t off = 0;
        };
        std::vector<PendingConv> p_convs;
        std::vector<PendingPtr> p_ptrs;

        auto push_vec = [&](const float* ptr, int64_t len, size_t& off_out) -> bool {
            if (!ptr || len <= 0) {
                err = "T2wHiftCuda: null or empty vector weight";
                return false;
            }
            size_t bytes = 0;
            if (!checked_mul_size(static_cast<size_t>(len), sizeof(float), bytes)) {
                err = "T2wHiftCuda: vector weight size overflow";
                return false;
            }
            const size_t off = align256(arena.size());
            if (off > arena.max_size() - bytes) {
                err = "T2wHiftCuda: arena overflow";
                return false;
            }
            arena.resize(off + bytes, 0);
            std::memcpy(arena.data() + off, ptr, bytes);
            off_out = off;
            return true;
        };

        auto push_conv = [&](const HiftConv1dView& src, CudaConv& dst) -> bool {
            if (!src.weight || !src.bias || !fits_i32_pos(src.k) ||
                !fits_i32_pos(src.c_in) || !fits_i32_pos(src.c_out)) {
                err = "T2wHiftCuda: invalid conv1d weight view";
                return false;
            }
            size_t k_cin = 0, elems = 0, w_bytes = 0;
            if (!checked_mul_i64_pos(src.c_in, src.k, k_cin) ||
                !checked_mul_size(static_cast<size_t>(src.c_out), k_cin, elems) ||
                !checked_mul_size(elems, sizeof(float), w_bytes)) {
                err = "T2wHiftCuda: conv1d weight size overflow";
                return false;
            }
            const size_t w_off = align256(arena.size());
            if (w_off > arena.max_size() - w_bytes) {
                err = "T2wHiftCuda: arena overflow";
                return false;
            }
            arena.resize(w_off + w_bytes, 0);
            std::memcpy(arena.data() + w_off, src.weight, w_bytes);
            size_t b_off = 0;
            if (!push_vec(src.bias, src.c_out, b_off)) return false;
            p_convs.push_back(PendingConv{&dst, src.k, src.c_in, src.c_out, w_off, b_off});
            return true;
        };

        auto push_rb = [&](const HiftResBlockView& src, const HiftResidualHistory& hist,
                           int64_t channels, CudaResBlock& dst, int64_t& max_k) -> bool {
            int64_t exp_total = 0;
            for (int p = 0; p < kPairs; ++p) {
                const size_t pi = static_cast<size_t>(p);
                if (src.conv1[pi].c_in != channels || src.conv1[pi].c_out != channels ||
                    src.conv2[pi].c_in != channels || src.conv2[pi].c_out != channels) {
                    err = "T2wHiftCuda: resblock conv channel mismatch";
                    return false;
                }
                size_t a1_off = 0, a2_off = 0;
                if (!push_vec(src.alpha1[pi], channels, a1_off) ||
                    !push_conv(src.conv1[pi], dst.conv1[pi]) ||
                    !push_vec(src.alpha2[pi], channels, a2_off) ||
                    !push_conv(src.conv2[pi], dst.conv2[pi])) {
                    return false;
                }
                p_ptrs.push_back(PendingPtr{&dst.alpha1[pi], a1_off});
                p_ptrs.push_back(PendingPtr{&dst.alpha2[pi], a2_off});
                const int64_t exp_first = (src.conv1[pi].k - 1) * static_cast<int64_t>(residual_dilation(p));
                const int64_t exp_second = src.conv2[pi].k - 1;
                if (hist.first[pi] != exp_first || hist.second[pi] != exp_second) {
                    err = "T2wHiftCuda: residual history mismatch";
                    return false;
                }
                exp_total += exp_first + exp_second;
                max_k = std::max(max_k, std::max(src.conv1[pi].k, src.conv2[pi].k));
            }
            if (hist.total != exp_total) {
                err = "T2wHiftCuda: residual history total mismatch";
                return false;
            }
            return true;
        };

        // Pack F0 weights
        for (int i = 0; i < kF0Layers; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const int64_t exp_cin = (i == 0) ? kMelChannels : kF0Channels;
            if (f0v.condnet[idx].c_in != exp_cin || f0v.condnet[idx].c_out != kF0Channels) {
                err = "T2wHiftCuda: F0 condnet channel mismatch";
                return false;
            }
            if (!push_conv(f0v.condnet[idx], f0_condnet[idx])) return false;
        }
        size_t f0_cls_off = 0;
        if (!push_vec(f0v.cls_weight, f0v.cls_channels, f0_cls_off)) return false;
        p_ptrs.push_back(PendingPtr{&f0_cls_w, f0_cls_off});
        f0_cls_c = f0v.cls_channels;
        f0_cls_b = f0v.cls_bias;

        // Pack decoder weights
        if (!push_conv(wv.conv_pre, conv_pre)) return false;
        for (int i = 0; i < kScales; ++i) {
            const size_t si = static_cast<size_t>(i);
            const auto& sv = wv.scales[si];
            auto& dst = scales[si];
            if (sv.rate <= 0 || sv.stride <= 0 || sv.c_in <= 0 || sv.c_out <= 0) {
                err = "T2wHiftCuda: invalid decoder scale config";
                return false;
            }
            if (i > 0 && sv.c_in != wv.scales[si - 1].c_out) {
                err = "T2wHiftCuda: decoder scale channel chain mismatch";
                return false;
            }
            if (sv.up.c_in != sv.c_in || sv.up.c_out != sv.c_out ||
                sv.source_down.c_in != kSpecChannels || sv.source_down.c_out != sv.c_out) {
                err = "T2wHiftCuda: decoder scale conv channel mismatch";
                return false;
            }
            dst.rate = sv.rate;
            dst.stride = sv.stride;
            dst.c_in = sv.c_in;
            dst.c_out = sv.c_out;
            dst.source_hist = sv.source_hist;
            dst.branch_hist = sv.branch_hist;
            dst.max_sr_k = 1;
            dst.max_rb_k = 1;
            if (!push_conv(sv.up, dst.up) ||
                !push_conv(sv.source_down, dst.source_down) ||
                !push_rb(sv.source_resblock, sv.source_hist, sv.c_out, dst.source_resblock, dst.max_sr_k)) {
                return false;
            }
            for (int j = 0; j < kBranches; ++j) {
                const size_t bi = static_cast<size_t>(j);
                if (!push_rb(sv.resblocks[bi], sv.branch_hist[bi], sv.c_out,
                             dst.resblocks[bi], dst.max_rb_k)) {
                    return false;
                }
            }
        }
        if (!push_conv(wv.conv_post, conv_post)) return false;

        if (!cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                        "cudaStreamCreateWithFlags(hift)", err) ||
            !cublas_check(cublasCreate(&blas), "cublasCreate(hift)", err) ||
            !cublas_check(cublasSetStream(blas, stream), "cublasSetStream(hift)", err) ||
            !cublas_check(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST),
                          "cublasSetPointerMode(hift)", err)) {
            return false;
        }

        const size_t upload_bytes = arena.size();
        w_arena_bytes = std::max<size_t>(align256(upload_bytes), 256u);
        void* raw = nullptr;
        if (!cuda_check(cudaMalloc(&raw, w_arena_bytes), "cudaMalloc(hift_weights)", err)) {
            w_arena_bytes = 0;
            return false;
        }
        d_w_arena = static_cast<uint8_t*>(raw);
        alloc_bytes += w_arena_bytes;
        if (upload_bytes > 0 &&
            (!cuda_check(cudaMemcpyAsync(d_w_arena, arena.data(), upload_bytes,
                                         cudaMemcpyHostToDevice, stream),
                         "cudaMemcpyAsync(hift_weights)", err) ||
             !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(hift_weights)", err))) {
            return false;
        }

        for (const auto& pc : p_convs) {
            pc.dst->k = pc.k;
            pc.dst->c_in = pc.c_in;
            pc.dst->c_out = pc.c_out;
            pc.dst->weight = reinterpret_cast<const float*>(d_w_arena + pc.w_off);
            pc.dst->bias = reinterpret_cast<const float*>(d_w_arena + pc.b_off);
        }
        for (const auto& pp : p_ptrs) {
            *pp.dst = reinterpret_cast<const float*>(d_w_arena + pp.off);
        }
        return true;
    }

    void pack_mel_to_host(const float* mel_ct, int64_t frames, int64_t mel_stride) {
        const size_t n = static_cast<size_t>(kMelChannels) * static_cast<size_t>(frames);
        if (h_mel_pack.size() < n) h_mel_pack.resize(n);
        for (int c = 0; c < kMelChannels; ++c) {
            std::memcpy(h_mel_pack.data() + static_cast<size_t>(c) * static_cast<size_t>(frames),
                        mel_ct + static_cast<size_t>(c) * static_cast<size_t>(mel_stride),
                        static_cast<size_t>(frames) * sizeof(float));
        }
    }

    bool enqueue_conv1d(const DeviceTensor& in,
                        const CudaConv& w,
                        int stride,
                        int dilation,
                        int64_t pad_left,
                        int64_t pad_right,
                        bool fuse_elu,
                        float* dst_ptr,
                        DeviceTensor& out,
                        std::string& err) {
        if (in.T <= 0 || in.stride < in.T || stride <= 0 || dilation <= 0 ||
            pad_left < 0 || pad_right < 0) {
            err = "T2wHiftCuda: invalid conv1d parameters";
            return false;
        }
        const int64_t eff_k = (w.k - 1) * static_cast<int64_t>(dilation) + 1;
        const int64_t T_pad = in.T + pad_left + pad_right;
        if (T_pad < eff_k) {
            err = "T2wHiftCuda: conv1d input shorter than effective kernel";
            return false;
        }
        const int64_t T_out = (T_pad - eff_k) / static_cast<int64_t>(stride) + 1;
        const int64_t k_gemm = w.c_in * w.k;
        if (!fits_i32_pos(T_out) || !fits_i32_pos(k_gemm) || !fits_i32_pos(in.T) ||
            !fits_i32_pos(in.stride) || in.offset < 0 || in.offset > INT_MAX ||
            pad_left > INT_MAX) {
            err = "T2wHiftCuda: conv1d dimension out of int32 range";
            return false;
        }

        if (w.k == 1 && stride == 1 && pad_left == 0 && pad_right == 0) {
            if (!gemm_f32_nn(blas, static_cast<int>(w.c_out), static_cast<int>(T_out),
                             static_cast<int>(w.c_in), w.weight, static_cast<int>(w.c_in),
                             in.ptr + in.offset, static_cast<int>(in.stride),
                             dst_ptr, static_cast<int>(T_out), 0.0f, err)) {
                return false;
            }
        } else {
            dim3 grid, block;
            launch_2d(grid, block, static_cast<uint32_t>(T_out), static_cast<uint32_t>(k_gemm));
            if (grid.y > 65535u) {
                err = "T2wHiftCuda: im2col grid.y exceeds CUDA limit";
                return false;
            }
            if (stride == 1) {
                hift_im2col_stride1_f32_kernel<<<grid, block, 0, stream>>>(
                    in.ptr, s_im2col.ptr,
                    static_cast<uint32_t>(w.c_in), static_cast<uint32_t>(w.k),
                    static_cast<uint32_t>(in.T), static_cast<uint32_t>(in.stride),
                    static_cast<uint32_t>(in.offset), static_cast<uint32_t>(T_out),
                    static_cast<uint32_t>(dilation), static_cast<int32_t>(pad_left));
            } else {
                hift_im2col_strided_f32_kernel<<<grid, block, 0, stream>>>(
                    in.ptr, s_im2col.ptr,
                    static_cast<uint32_t>(w.c_in), static_cast<uint32_t>(w.k),
                    static_cast<uint32_t>(in.T), static_cast<uint32_t>(in.stride),
                    static_cast<uint32_t>(in.offset), static_cast<uint32_t>(T_out),
                    static_cast<uint32_t>(stride), static_cast<uint32_t>(dilation),
                    static_cast<int32_t>(pad_left));
            }
            if (!gemm_f32_nn(blas, static_cast<int>(w.c_out), static_cast<int>(T_out),
                             static_cast<int>(k_gemm), w.weight, static_cast<int>(k_gemm),
                             s_im2col.ptr, static_cast<int>(T_out),
                             dst_ptr, static_cast<int>(T_out), 0.0f, err)) {
                return false;
            }
        }

        dim3 bgrid, bblock;
        launch_2d(bgrid, bblock, static_cast<uint32_t>(T_out), static_cast<uint32_t>(w.c_out));
        if (fuse_elu) {
            hift_add_bias_elu_f32_kernel<<<bgrid, bblock, 0, stream>>>(
                dst_ptr, w.bias, static_cast<uint32_t>(w.c_out), static_cast<uint32_t>(T_out));
        } else {
            hift_add_bias_f32_kernel<<<bgrid, bblock, 0, stream>>>(
                dst_ptr, w.bias, static_cast<uint32_t>(w.c_out), static_cast<uint32_t>(T_out));
        }
        out = DeviceTensor{dst_ptr, w.c_out, T_out, T_out, 0};
        return true;
    }

    bool enqueue_residual(const DeviceTensor& x_in,
                          const CudaResBlock& rb,
                          const HiftResidualHistory& hist,
                          int64_t skip,
                          float* dst_ptr,
                          DeviceTensor& y_out,
                          std::string& err) {
        if (skip < 0 || skip >= x_in.T) {
            err = "T2wHiftCuda: residual skip out of range";
            return false;
        }
        std::array<int64_t, kPairs + 1> start{};
        std::array<int64_t, kPairs> middle{};
        start.back() = skip;
        for (int p = kPairs - 1; p >= 0; --p) {
            const size_t pi = static_cast<size_t>(p);
            middle[pi] = std::max<int64_t>(0, start[pi + 1] - hist.second[pi]);
            start[pi] = std::max<int64_t>(0, middle[pi] - hist.first[pi]);
        }

        DeviceTensor cur{x_in.ptr, x_in.C, x_in.T - start.front(), x_in.stride,
                         x_in.offset + start.front()};

        for (int p = 0; p < kPairs; ++p) {
            const size_t pi = static_cast<size_t>(p);
            // Pair 0: cur=x_in,      conv1->s_res_h,   conv2->s_res_cur
            // Pair 1: cur=s_res_cur, conv1->s_res_h,   conv2->s_res_h
            // Pair 2: cur=s_res_h,   conv1->s_res_cur, conv2->dst_ptr
            float* c1_ptr = (p == 2) ? s_res_cur.ptr : s_res_h.ptr;
            float* c2_ptr = (p == 2) ? dst_ptr : ((p == 0) ? s_res_cur.ptr : s_res_h.ptr);

            dim3 sgrid, sblock;
            launch_2d(sgrid, sblock, static_cast<uint32_t>(cur.T), static_cast<uint32_t>(cur.C));
            hift_snake_f32_kernel<<<sgrid, sblock, 0, stream>>>(
                cur.ptr, rb.alpha1[pi], s_res_act.ptr,
                static_cast<uint32_t>(cur.C), static_cast<uint32_t>(cur.T),
                static_cast<uint32_t>(cur.stride), static_cast<uint32_t>(cur.offset));
            DeviceTensor act1{s_res_act.ptr, cur.C, cur.T, cur.T, 0};

            const int64_t left1 = hist.first[pi] - (middle[pi] - start[pi]);
            DeviceTensor h1;
            if (!enqueue_conv1d(act1, rb.conv1[pi], 1, residual_dilation(p), left1, 0,
                                /*fuse_elu=*/false, c1_ptr, h1, err)) {
                return false;
            }

            launch_2d(sgrid, sblock, static_cast<uint32_t>(h1.T), static_cast<uint32_t>(h1.C));
            hift_snake_f32_kernel<<<sgrid, sblock, 0, stream>>>(
                h1.ptr, rb.alpha2[pi], s_res_act.ptr,
                static_cast<uint32_t>(h1.C), static_cast<uint32_t>(h1.T),
                static_cast<uint32_t>(h1.stride), 0u);
            DeviceTensor act2{s_res_act.ptr, h1.C, h1.T, h1.T, 0};

            const int64_t left2 = hist.second[pi] - (start[pi + 1] - middle[pi]);
            DeviceTensor next_t;
            if (!enqueue_conv1d(act2, rb.conv2[pi], 1, 1, left2, 0,
                                /*fuse_elu=*/false, c2_ptr, next_t, err)) {
                return false;
            }

            const int64_t res_shift = start[pi + 1] - start[pi];
            if (cur.T - res_shift != next_t.T) {
                err = "T2wHiftCuda: residual addition length mismatch";
                return false;
            }
            launch_2d(sgrid, sblock, static_cast<uint32_t>(next_t.T), static_cast<uint32_t>(cur.C));
            hift_add_inplace_f32_kernel<<<sgrid, sblock, 0, stream>>>(
                next_t.ptr, cur.ptr,
                static_cast<uint32_t>(cur.C), static_cast<uint32_t>(next_t.T),
                static_cast<uint32_t>(next_t.stride), static_cast<uint32_t>(cur.stride),
                static_cast<uint32_t>(cur.offset + res_shift));
            cur = next_t;
        }
        y_out = cur;
        return true;
    }

    bool presize_f0(int64_t frames, bool final, int64_t skip_f0, int64_t& out_t, std::string& err) {
        size_t need_mel_elems = 0, need_mel_bytes = 0;
        if (!checked_mul_i64_pos(kMelChannels, frames, need_mel_elems) ||
            !checked_mul_size(need_mel_elems, sizeof(float), need_mel_bytes)) {
            err = "T2wHiftCuda: F0 mel size overflow";
            return false;
        }

        size_t need_act_bytes = 256u;
        size_t need_col_bytes = 256u;
        int64_t sim_t = frames;
        for (int layer = 0; layer < kF0Layers; ++layer) {
            const CudaConv& conv = f0_condnet[static_cast<size_t>(layer)];
            const int64_t left = (layer == 0) ? 0 : (conv.k - 1);
            const int64_t rem_left = static_cast<int64_t>(kF0Layers - 1 - layer) * left;
            const int64_t discard = std::clamp<int64_t>(skip_f0 - rem_left, 0, left);
            const int64_t pad_left = left - discard;
            const int64_t pad_right = (layer == 0 && final) ? 3 : 0;
            const int64_t next_t = sim_t + pad_left + pad_right - conv.k + 1;
            if (next_t <= 0) {
                err = "T2wHiftCuda: F0 layer produced empty output";
                return false;
            }
            size_t act_elems = 0, act_b = 0, k_gemm = 0, col_elems = 0, col_b = 0;
            if (!checked_mul_i64_pos(conv.c_out, next_t, act_elems) ||
                !checked_mul_size(act_elems, sizeof(float), act_b) ||
                !checked_mul_i64_pos(conv.c_in, conv.k, k_gemm) ||
                !checked_mul_size(k_gemm, static_cast<size_t>(next_t), col_elems) ||
                !checked_mul_size(col_elems, sizeof(float), col_b)) {
                err = "T2wHiftCuda: F0 scratch size overflow";
                return false;
            }
            need_act_bytes = std::max(need_act_bytes, act_b);
            need_col_bytes = std::max(need_col_bytes, col_b);
            sim_t = next_t;
        }
        size_t need_f0_bytes = 0;
        if (!checked_mul_size(static_cast<size_t>(sim_t), sizeof(float), need_f0_bytes)) {
            err = "T2wHiftCuda: F0 output size overflow";
            return false;
        }
        out_t = sim_t;
        return ensure_buf(s_mel, need_mel_bytes, "cudaMalloc(hift_mel)", err) &&
               ensure_buf(s_x, need_act_bytes, "cudaMalloc(hift_x)", err) &&
               ensure_buf(s_res_h, need_act_bytes, "cudaMalloc(hift_res_h)", err) &&
               ensure_buf(s_im2col, need_col_bytes, "cudaMalloc(hift_im2col)", err) &&
               ensure_buf(s_f0, need_f0_bytes, "cudaMalloc(hift_f0)", err);
    }

    bool presize_decoder(int64_t mel_frames,
                         int64_t prev_start_in,
                         bool final,
                         int64_t T_spec,
                         const std::array<HiftStageStart, kScales>& starts,
                         int64_t& expected_TT,
                         std::string& err) {
        const int64_t t_pre = mel_frames + (final ? 4 : 0) - conv_pre.k + 1;
        if (t_pre <= 0) {
            err = "T2wHiftCuda: conv_pre output length <= 0";
            return false;
        }

        auto mul_f32_bytes = [](int64_t a, int64_t b, size_t& out) -> bool {
            size_t elems = 0;
            return checked_mul_i64_pos(a, b, elems) && checked_mul_size(elems, sizeof(float), out);
        };
        auto mul3_f32_bytes = [](int64_t a, int64_t b, int64_t c, size_t& out) -> bool {
            size_t ab = 0, abc = 0;
            return checked_mul_i64_pos(a, b, ab) &&
                   c > 0 && checked_mul_size(ab, static_cast<size_t>(c), abc) &&
                   checked_mul_size(abc, sizeof(float), out);
        };

        size_t need_mel = 0, need_spec = 0, need_col = 0, need_x = 0;
        size_t need_up = 256u, need_src_down = 256u, need_src_res = 256u, need_res = 256u, need_b = 256u;
        if (!mul_f32_bytes(kMelChannels, mel_frames, need_mel) ||
            !mul_f32_bytes(kSpecChannels, T_spec, need_spec) ||
            !mul3_f32_bytes(conv_pre.c_in, conv_pre.k, t_pre, need_col) ||
            !mul_f32_bytes(conv_pre.c_out, t_pre, need_x)) {
            err = "T2wHiftCuda: decoder scratch size overflow (pre)";
            return false;
        }

        int64_t sim_x_t = t_pre;
        int64_t sim_prev = prev_start_in;
        for (int i = 0; i < kScales; ++i) {
            const auto& sc = scales[static_cast<size_t>(i)];
            const auto& st = starts[static_cast<size_t>(i)];

            size_t up_t_sz = 0;
            if (!checked_mul_i64_pos(sim_x_t, sc.rate, up_t_sz) || up_t_sz > static_cast<size_t>(INT_MAX)) {
                err = "T2wHiftCuda: upsample length overflow";
                return false;
            }
            const int64_t up_t = static_cast<int64_t>(up_t_sz);
            if (i + 1 == kScales && up_t < 2) {
                err = "T2wHiftCuda: reflect pad left-1 requires T >= 2";
                return false;
            }
            const int64_t x_after = up_t + (i + 1 == kScales ? 1 : 0);

            const int64_t spec_off = st.source * static_cast<int64_t>(sc.stride);
            if (spec_off < 0 || spec_off >= T_spec) {
                err = "T2wHiftCuda: decoder source spectrum offset out of range";
                return false;
            }
            const int64_t sd_pad = (T_spec - spec_off) + (sc.stride - 1);
            if (sd_pad < sc.source_down.k) {
                err = "T2wHiftCuda: source_down input shorter than kernel";
                return false;
            }
            const int64_t sd_t = (sd_pad - sc.source_down.k) / static_cast<int64_t>(sc.stride) + 1;
            const int64_t sr_skip = st.input - st.source;
            if (sr_skip < 0 || sr_skip >= sd_t) {
                err = "T2wHiftCuda: source_resblock skip out of range";
                return false;
            }
            const int64_t sr_t = sd_t - sr_skip;

            const int64_t x_shift = st.input - sim_prev * static_cast<int64_t>(sc.rate);
            if (x_shift < 0 || x_after - x_shift != sr_t) {
                err = "T2wHiftCuda: decoder stage main/source length mismatch";
                return false;
            }
            const int64_t b_skip = st.output - st.input;
            if (b_skip < 0 || b_skip >= sr_t) {
                err = "T2wHiftCuda: resblock branch skip out of range";
                return false;
            }
            const int64_t stage_out_t = sr_t - b_skip;

            size_t b_up1 = 0, b_up2 = 0, b_x1 = 0, b_x2 = 0, b_sd = 0, b_sr = 0, b_r = 0, b_br = 0;
            size_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
            const int64_t max_rt = std::max(sd_t, sr_t);
            if (!mul_f32_bytes(sc.c_in, up_t, b_up1) ||
                !mul_f32_bytes(sc.c_out, x_after, b_up2) ||
                !mul_f32_bytes(sc.c_out, up_t, b_x1) ||
                !mul_f32_bytes(sc.c_out, stage_out_t, b_x2) ||
                !mul_f32_bytes(sc.c_out, sd_t, b_sd) ||
                !mul_f32_bytes(sc.c_out, sr_t, b_sr) ||
                !mul_f32_bytes(sc.c_out, max_rt, b_r) ||
                !mul_f32_bytes(sc.c_out, stage_out_t, b_br) ||
                !mul3_f32_bytes(sc.c_in, sc.up.k, up_t, c1) ||
                !mul3_f32_bytes(kSpecChannels, sc.source_down.k, sd_t, c2) ||
                !mul3_f32_bytes(sc.c_out, sc.max_sr_k, sd_t, c3) ||
                !mul3_f32_bytes(sc.c_out, sc.max_rb_k, sr_t, c4)) {
                err = "T2wHiftCuda: decoder scratch size overflow";
                return false;
            }

            need_up = std::max(need_up, std::max(b_up1, b_up2));
            need_x = std::max(need_x, std::max(b_x1, b_x2));
            need_src_down = std::max(need_src_down, b_sd);
            need_src_res = std::max(need_src_res, b_sr);
            need_res = std::max(need_res, b_r);
            need_b = std::max(need_b, b_br);
            need_col = std::max(need_col, std::max(std::max(c1, c2), std::max(c3, c4)));

            sim_x_t = stage_out_t;
            sim_prev = st.output;
        }

        if (sim_x_t <= 1) {
            err = "T2wHiftCuda: conv_post output too short for ISTFT";
            return false;
        }
        expected_TT = sim_x_t;
        size_t need_col_post = 0, need_post = 0;
        if (!mul3_f32_bytes(conv_post.c_in, conv_post.k, sim_x_t, need_col_post) ||
            !mul_f32_bytes(conv_post.c_out, sim_x_t, need_post)) {
            err = "T2wHiftCuda: decoder scratch size overflow (post)";
            return false;
        }
        need_col = std::max(need_col, need_col_post);

        return ensure_buf(s_mel, need_mel, "cudaMalloc(hift_mel)", err) &&
               ensure_buf(s_spec, need_spec, "cudaMalloc(hift_spec)", err) &&
               ensure_buf(s_im2col, need_col, "cudaMalloc(hift_im2col)", err) &&
               ensure_buf(s_x, need_x, "cudaMalloc(hift_x)", err) &&
               ensure_buf(s_up, need_up, "cudaMalloc(hift_up)", err) &&
               ensure_buf(s_src_down, need_src_down, "cudaMalloc(hift_src_down)", err) &&
               ensure_buf(s_src_res, need_src_res, "cudaMalloc(hift_src_res)", err) &&
               ensure_buf(s_res_act, need_res, "cudaMalloc(hift_res_act)", err) &&
               ensure_buf(s_res_cur, need_res, "cudaMalloc(hift_res_cur)", err) &&
               ensure_buf(s_res_h, need_res, "cudaMalloc(hift_res_h)", err) &&
               ensure_buf(s_branch_tmp, need_b, "cudaMalloc(hift_branch_tmp)", err) &&
               ensure_buf(s_post, need_post, "cudaMalloc(hift_post)", err);
    }

    bool run_f0(const float* mel_ct,
                int64_t frames,
                int64_t mel_stride,
                bool final,
                int64_t skip_f0,
                std::vector<float>& f0_out,
                std::string& err) {
        if (!mel_ct || frames <= 0 || mel_stride < frames) {
            err = "T2wHiftCuda: invalid F0 mel input";
            return false;
        }
        int64_t expected_t = 0;
        if (!presize_f0(frames, final, skip_f0, expected_t, err)) {
            return false;
        }
        pack_mel_to_host(mel_ct, frames, mel_stride);
        const size_t mel_bytes = static_cast<size_t>(kMelChannels) * static_cast<size_t>(frames) * sizeof(float);
        if (!cuda_check(cudaMemcpyAsync(s_mel.ptr, h_mel_pack.data(), mel_bytes,
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(hift_f0_mel)", err)) {
            return false;
        }

        DeviceTensor cur{s_mel.ptr, kMelChannels, frames, frames, 0};
        for (int layer = 0; layer < kF0Layers; ++layer) {
            const CudaConv& conv = f0_condnet[static_cast<size_t>(layer)];
            const int64_t left = (layer == 0) ? 0 : (conv.k - 1);
            const int64_t rem_left = static_cast<int64_t>(kF0Layers - 1 - layer) * left;
            const int64_t discard = std::clamp<int64_t>(skip_f0 - rem_left, 0, left);
            const int64_t pad_left = left - discard;
            const int64_t pad_right = (layer == 0 && final) ? 3 : 0;

            float* dst = ((layer & 1) == 0) ? s_x.ptr : s_res_h.ptr;
            DeviceTensor next;
            if (!enqueue_conv1d(cur, conv, 1, 1, pad_left, pad_right,
                                /*fuse_elu=*/true, dst, next, err)) {
                return false;
            }
            cur = next;
        }
        if (cur.T != expected_t) {
            err = "T2wHiftCuda: unexpected F0 output length";
            return false;
        }

        hift_f0_classify_f32_kernel<<<static_cast<uint32_t>(cur.T), 256, 0, stream>>>(
            cur.ptr, f0_cls_w, f0_cls_b, s_f0.ptr,
            static_cast<uint32_t>(f0_cls_c), static_cast<uint32_t>(cur.T));
        if (!cuda_check(cudaPeekAtLastError(), "T2wHiftCuda F0 kernel launch", err)) {
            return false;
        }

        f0_out.resize(static_cast<size_t>(cur.T));
        if (!cuda_check(cudaMemcpyAsync(f0_out.data(), s_f0.ptr,
                                        static_cast<size_t>(cur.T) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync(hift_f0_out)", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(hift_f0)", err)) {
            return false;
        }
        return true;
    }

    bool run_decoder_block(const float* mel_ct,
                           int64_t mel_frames,
                           int64_t mel_stride,
                           int64_t prev_start_in,
                           bool final,
                           const float* spectrum_ct,
                           int64_t T_spec,
                           const std::array<HiftStageStart, kScales>& starts,
                           std::vector<float>& post_out,
                           int64_t& TT_out,
                           std::string& err) {
        if (!mel_ct || !spectrum_ct || mel_frames <= 0 || mel_stride < mel_frames || T_spec <= 0) {
            err = "T2wHiftCuda: invalid decoder block inputs";
            return false;
        }
        int64_t expected_TT = 0;
        if (!presize_decoder(mel_frames, prev_start_in, final, T_spec, starts, expected_TT, err)) {
            return false;
        }

        pack_mel_to_host(mel_ct, mel_frames, mel_stride);
        const size_t mel_bytes = static_cast<size_t>(kMelChannels) * static_cast<size_t>(mel_frames) * sizeof(float);
        const size_t spec_bytes = static_cast<size_t>(kSpecChannels) * static_cast<size_t>(T_spec) * sizeof(float);
        if (!cuda_check(cudaMemcpyAsync(s_mel.ptr, h_mel_pack.data(), mel_bytes,
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(hift_dec_mel)", err) ||
            !cuda_check(cudaMemcpyAsync(s_spec.ptr, spectrum_ct, spec_bytes,
                                        cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync(hift_dec_spec)", err)) {
            return false;
        }

        // 1. conv_pre
        DeviceTensor mel_t{s_mel.ptr, kMelChannels, mel_frames, mel_frames, 0};
        DeviceTensor x_t;
        if (!enqueue_conv1d(mel_t, conv_pre, 1, 1, 0, final ? 4 : 0,
                            /*fuse_elu=*/false, s_x.ptr, x_t, err)) {
            return false;
        }

        // 2. Three upsampling + source-fusion + 3-branch MRF stages
        int64_t prev_start = prev_start_in;
        for (int i = 0; i < kScales; ++i) {
            const auto& sc = scales[static_cast<size_t>(i)];
            const auto& st = starts[static_cast<size_t>(i)];

            const uint32_t x_total = static_cast<uint32_t>(x_t.C * x_t.T);
            hift_leaky_relu_f32_kernel<<<(x_total + 255u) / 256u, 256, 0, stream>>>(
                x_t.ptr, x_total, lrelu_slope);

            const int64_t up_in_t = x_t.T * static_cast<int64_t>(sc.rate);
            dim3 grid, block;
            launch_2d(grid, block, static_cast<uint32_t>(up_in_t), static_cast<uint32_t>(sc.c_in));
            hift_upsample_nearest_f32_kernel<<<grid, block, 0, stream>>>(
                x_t.ptr, s_up.ptr,
                static_cast<uint32_t>(sc.c_in), static_cast<uint32_t>(x_t.T),
                static_cast<uint32_t>(x_t.stride), static_cast<uint32_t>(sc.rate));
            DeviceTensor up_in{s_up.ptr, sc.c_in, up_in_t, up_in_t, 0};

            DeviceTensor x_main;
            if (!enqueue_conv1d(up_in, sc.up, 1, 1, sc.up.k - 1, 0,
                                /*fuse_elu=*/false, s_x.ptr, x_main, err)) {
                return false;
            }
            if (i + 1 == kScales) {
                launch_2d(grid, block, static_cast<uint32_t>(x_main.T + 1), static_cast<uint32_t>(sc.c_out));
                hift_reflect_left1_f32_kernel<<<grid, block, 0, stream>>>(
                    x_main.ptr, s_up.ptr,
                    static_cast<uint32_t>(sc.c_out), static_cast<uint32_t>(x_main.T),
                    static_cast<uint32_t>(x_main.stride));
                x_main = DeviceTensor{s_up.ptr, sc.c_out, x_main.T + 1, x_main.T + 1, 0};
            }

            const int64_t spec_off = st.source * static_cast<int64_t>(sc.stride);
            DeviceTensor spec_slice{s_spec.ptr, kSpecChannels, T_spec - spec_off, T_spec, spec_off};
            DeviceTensor sd_t;
            if (!enqueue_conv1d(spec_slice, sc.source_down, sc.stride, 1, sc.stride - 1, 0,
                                /*fuse_elu=*/false, s_src_down.ptr, sd_t, err)) {
                return false;
            }

            DeviceTensor sr_t;
            if (!enqueue_residual(sd_t, sc.source_resblock, sc.source_hist,
                                  st.input - st.source, s_src_res.ptr, sr_t, err)) {
                return false;
            }

            const int64_t x_shift = st.input - prev_start * static_cast<int64_t>(sc.rate);
            if (x_shift < 0 || x_main.T - x_shift != sr_t.T) {
                err = "T2wHiftCuda: decoder stage main/source length mismatch";
                return false;
            }
            launch_2d(grid, block, static_cast<uint32_t>(sr_t.T), static_cast<uint32_t>(sc.c_out));
            hift_add_inplace_f32_kernel<<<grid, block, 0, stream>>>(
                sr_t.ptr, x_main.ptr,
                static_cast<uint32_t>(sc.c_out), static_cast<uint32_t>(sr_t.T),
                static_cast<uint32_t>(sr_t.stride), static_cast<uint32_t>(x_main.stride),
                static_cast<uint32_t>(x_shift));

            // x_main is dead now; accumulate branch 0 directly in s_x and branches 1..2 via s_branch_tmp.
            const int64_t branch_skip = st.output - st.input;
            DeviceTensor b_sum;
            for (int j = 0; j < kBranches; ++j) {
                const size_t bi = static_cast<size_t>(j);
                float* b_dst = (j == 0) ? s_x.ptr : s_branch_tmp.ptr;
                DeviceTensor bt;
                if (!enqueue_residual(sr_t, sc.resblocks[bi], sc.branch_hist[bi],
                                      branch_skip, b_dst, bt, err)) {
                    return false;
                }
                if (j == 0) {
                    b_sum = bt;
                } else {
                    if (bt.T != b_sum.T || bt.C != b_sum.C) {
                        err = "T2wHiftCuda: decoder resblock branch shape mismatch";
                        return false;
                    }
                    launch_2d(grid, block, static_cast<uint32_t>(b_sum.T), static_cast<uint32_t>(sc.c_out));
                    hift_add_inplace_f32_kernel<<<grid, block, 0, stream>>>(
                        b_sum.ptr, bt.ptr,
                        static_cast<uint32_t>(sc.c_out), static_cast<uint32_t>(b_sum.T),
                        static_cast<uint32_t>(b_sum.stride), static_cast<uint32_t>(bt.stride),
                        0u);
                }
            }
            const uint32_t b_total = static_cast<uint32_t>(b_sum.C * b_sum.T);
            hift_scale_inplace_f32_kernel<<<(b_total + 255u) / 256u, 256, 0, stream>>>(
                b_sum.ptr, b_total, 1.0f / static_cast<float>(kBranches));
            x_t = b_sum;
            prev_start = st.output;
        }

        // 3. LeakyReLU(0.01) + conv_post
        const uint32_t post_in_total = static_cast<uint32_t>(x_t.C * x_t.T);
        hift_leaky_relu_f32_kernel<<<(post_in_total + 255u) / 256u, 256, 0, stream>>>(
            x_t.ptr, post_in_total, post_lrelu_slope);
        DeviceTensor post_t;
        if (!enqueue_conv1d(x_t, conv_post, 1, 1, conv_post.k - 1, 0,
                            /*fuse_elu=*/false, s_post.ptr, post_t, err)) {
            return false;
        }
        if (!cuda_check(cudaPeekAtLastError(), "T2wHiftCuda decoder kernel launch", err)) {
            return false;
        }
        if (post_t.T != expected_TT || post_t.T <= 1) {
            err = "T2wHiftCuda: unexpected conv_post output length";
            return false;
        }

        TT_out = post_t.T;
        const size_t out_elems = static_cast<size_t>(kSpecChannels) * static_cast<size_t>(TT_out);
        post_out.resize(out_elems);
        if (!cuda_check(cudaMemcpyAsync(post_out.data(), post_t.ptr,
                                        out_elems * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream),
                        "cudaMemcpyAsync(hift_post_out)", err) ||
            !cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(hift_dec)", err)) {
            return false;
        }
        return true;
    }
};

bool T2wHiftCudaDecoder::cuda_available() {
    return cuda_detail::cuda_available();
}

T2wHiftCudaDecoder::T2wHiftCudaDecoder() = default;
T2wHiftCudaDecoder::~T2wHiftCudaDecoder() = default;

bool T2wHiftCudaDecoder::init(const HiftF0WeightsView& f0_weights,
                              const HiftDecoderWeightsView& dec_weights,
                              std::string& err) {
    err.clear();
    auto next = std::make_unique<Impl>();
    if (!next->init(f0_weights, dec_weights, err)) {
        return false;
    }
    impl_ = std::move(next);
    return true;
}

size_t T2wHiftCudaDecoder::gpu_alloc_bytes() const {
    return impl_ ? impl_->alloc_bytes : 0u;
}

bool T2wHiftCudaDecoder::run_f0(const float* mel_ct,
                                int64_t frames,
                                int64_t mel_stride,
                                bool final,
                                int64_t skip_f0,
                                std::vector<float>& f0_out,
                                std::string& err) {
    if (!impl_) {
        err = "T2wHiftCuda: decoder not initialized";
        return false;
    }
    return impl_->run_f0(mel_ct, frames, mel_stride, final, skip_f0, f0_out, err);
}

bool T2wHiftCudaDecoder::run_decoder_block(
    const float* mel_ct,
    int64_t mel_frames,
    int64_t mel_stride,
    int64_t prev_start,
    bool final,
    const float* spectrum_ct,
    int64_t T_spec,
    const std::array<HiftStageStart, HiftDecoderWeightsView::kScales>& starts,
    std::vector<float>& post_out,
    int64_t& TT_out,
    std::string& err) {
    if (!impl_) {
        err = "T2wHiftCuda: decoder not initialized";
        return false;
    }
    return impl_->run_decoder_block(mel_ct, mel_frames, mel_stride, prev_start, final,
                                    spectrum_ct, T_spec, starts, post_out, TT_out, err);
}

}  // namespace strata_omni
