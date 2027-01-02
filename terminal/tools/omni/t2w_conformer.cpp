// terminal/tools/omni/t2w_conformer.cpp - MiniCPM-o 5.5 Token2Wav UpsampleConformerEncoderV2 + Prompt Cache.
//
// Pure C++17 implementation with zero ggml dependency. Reuses ../vision/own/gguf_lite.h for GGUF
// loading, Accelerate cblas_sgemm on Apple platforms, and a portable C++17 GEMM fallback elsewhere.
#include "t2w_conformer.hpp"

#include "gguf_lite.h"

#if defined(STRATA_OMNI_CUDA)
#include "t2w_conformer_cuda.hpp"
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata_omni {

namespace {

constexpr int kDModel = 512;
constexpr int kFfnDim = 2048;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kNumEncLayers = 6;
constexpr int kNumUpEncLayers = 4;
constexpr int kTotalConformerLayers = kNumEncLayers + kNumUpEncLayers;

constexpr int kPreLookaheadLen = 3;
constexpr int kPreConv1Kernel = 4;
constexpr int kPreConv2Kernel = 3;
constexpr int kCnnCache1Frames = 2;
constexpr int kUpFactor = 2;
constexpr int kUpConvKernel = 5;
constexpr int kCnnCache2Frames = 4;
constexpr int kCnnCacheTotalFrames = kCnnCache1Frames + kCnnCache2Frames;

constexpr int kMelDim = 80;
constexpr int kSpkDim = 192;

constexpr int kDitLayers = 16;
constexpr int kDitHeads = 8;
constexpr int kDitHeadDim = 64;
constexpr int kEstCnnDim = 1024;
constexpr int kEstCnnFrames = 2;
constexpr int kEstBatch = 2;

constexpr float kEmbedNormEps = 1e-5f;
constexpr float kConformerNormEps = 1e-12f;
constexpr float kSpkNormEps = 1e-12f;
constexpr float kLeakyReluSlope = 0.01f;

constexpr int kO5MelHistoryFrames = 100;
constexpr int kO5TokHistoryFrames = kO5MelHistoryFrames / 2;

// Defensive bounds for malformed GGUF files and chunk inputs.
constexpr int64_t kMaxVocabSize = 1048576;
constexpr int64_t kMaxPromptFrames = 16384;
constexpr int64_t kMaxTimesteps = 64;
constexpr uint64_t kMaxEstAttFloats = 536870912ull;  // 512M floats (~2 GiB)
constexpr int kMaxChunkTokens = 16384;

static_assert(kNumHeads * kHeadDim == kDModel, "head geometry mismatch");
static_assert(kO5MelHistoryFrames > 0 && kO5MelHistoryFrames % 2 == 0,
              "O5 conformer history must be positive and even");

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float leaky_relu_f32(float x, float slope) {
    return x >= 0.0f ? x : slope * x;
}

// Y[M, N] = beta * Y[M, N] + X[M, K] @ W[N, K]^T (all row-major FP32).
void cpu_gemm_nt_accum(int M, int N, int K,
                       const float* X, const float* W, float* Y, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, X, K, W, K, beta, Y, N);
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
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = xrow[k];
                s0 += xv * w0[k];
                s1 += xv * w1[k];
                s2 += xv * w2[k];
                s3 += xv * w3[k];
            }
            if (beta == 0.0f) {
                yrow[n + 0] = s0;
                yrow[n + 1] = s1;
                yrow[n + 2] = s2;
                yrow[n + 3] = s3;
            } else {
                yrow[n + 0] = beta * yrow[n + 0] + s0;
                yrow[n + 1] = beta * yrow[n + 1] + s1;
                yrow[n + 2] = beta * yrow[n + 2] + s2;
                yrow[n + 3] = beta * yrow[n + 3] + s3;
            }
        }
        for (; n < N; ++n) {
            const float* wn = W + static_cast<size_t>(n) * K;
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += xrow[k] * wn[k];
            yrow[n] = (beta == 0.0f) ? s : (beta * yrow[n] + s);
        }
    }
#endif
}

inline void cpu_gemm_nt(int M, int N, int K, const float* X, const float* W, float* Y) {
    cpu_gemm_nt_accum(M, N, K, X, W, Y, 0.0f);
}

// C[M, N] = A[M, K] @ B[K, N] (all row-major FP32).
void cpu_gemm_nn(int M, int N, int K, const float* A, const float* B, float* C) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
#else
    std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
    for (int m = 0; m < M; ++m) {
        const float* arow = A + static_cast<size_t>(m) * K;
        float* crow = C + static_cast<size_t>(m) * N;
        for (int k = 0; k < K; ++k) {
            const float av = arow[k];
            const float* brow = B + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) {
                crow[n] += av * brow[n];
            }
        }
    }
#endif
}

// Y[M, out_dim] = X[M, in_dim] @ W[out_dim, in_dim]^T + b[out_dim].
void linear_cpu(const float* x, int M, int in_dim, int out_dim,
                const float* w, const float* b, float* y) {
    cpu_gemm_nt(M, out_dim, in_dim, x, w, y);
    if (b) {
        for (int m = 0; m < M; ++m) {
            float* yrow = y + static_cast<size_t>(m) * out_dim;
            for (int o = 0; o < out_dim; ++o) {
                yrow[o] += b[o];
            }
        }
    }
}

// LayerNorm along last dimension D. Safe when x == y (in-place).
void layernorm_cpu(const float* x, float* y, int T, int D,
                   const float* w, const float* b, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += static_cast<double>(xr[d]);
        const double mean = sum / static_cast<double>(D);
        double var_sum = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(xr[d]) - mean;
            var_sum += diff * diff;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(D)) + eps);
        for (int d = 0; d < D; ++d) {
            yr[d] = (xr[d] - mean_f) * inv_std * w[d] + b[d];
        }
    }
}

struct Conv1dLayer {
    int kernel_size = 0;
    int in_ch = 0;
    int out_ch = 0;
    // Repacked from GGUF [K, Cin, Cout] into K contiguous [Cout, Cin] row-major matrices
    // so valid Conv1d on time-major [T, Cin] executes as K zero-copy SGEMMs.
    std::vector<float> w_by_k;
    std::vector<float> bias;
};

// Valid 1D convolution (stride=1, padding=0, dilation=1) on time-major x[T_in, Cin] -> y[T_in-K+1, Cout].
void conv1d_valid(const Conv1dLayer& conv, const float* x, int T_in, float* y) {
    const int K = conv.kernel_size;
    const int Cin = conv.in_ch;
    const int Cout = conv.out_ch;
    const int T_out = T_in - K + 1;
    if (T_out <= 0) return;

    for (int k = 0; k < K; ++k) {
        const float* xk = x + static_cast<size_t>(k) * Cin;
        const float* wk = conv.w_by_k.data() + static_cast<size_t>(k) * Cout * Cin;
        cpu_gemm_nt_accum(T_out, Cout, Cin, xk, wk, y, (k == 0) ? 0.0f : 1.0f);
    }
    for (int t = 0; t < T_out; ++t) {
        float* yrow = y + static_cast<size_t>(t) * Cout;
        for (int oc = 0; oc < Cout; ++oc) {
            yrow[oc] += conv.bias[static_cast<size_t>(oc)];
        }
    }
}

struct ConformerLayerWeights {
    std::vector<float> norm_mha_w;  // [512]
    std::vector<float> norm_mha_b;  // [512]
    std::vector<float> q_w;         // [512, 512]
    std::vector<float> q_b;         // [512]
    std::vector<float> k_w;         // [512, 512]
    std::vector<float> k_b;         // [512]
    std::vector<float> v_w;         // [512, 512]
    std::vector<float> v_b;         // [512]
    std::vector<float> out_w;       // [512, 512]
    std::vector<float> out_b;       // [512]
    std::vector<float> pos_w;       // [512, 512] (no bias)
    std::vector<float> pos_bias_u;  // [8, 64] (GGML [64, 8])
    std::vector<float> pos_bias_v;  // [8, 64] (GGML [64, 8])
    std::vector<float> norm_ff_w;   // [512]
    std::vector<float> norm_ff_b;   // [512]
    std::vector<float> ff_w1_w;     // [2048, 512] (GGML [512, 2048])
    std::vector<float> ff_w1_b;     // [2048]
    std::vector<float> ff_w2_w;     // [512, 2048] (GGML [2048, 512])
    std::vector<float> ff_w2_b;     // [512]
};

struct LayerScratch {
    std::vector<float> norm;
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> p;
    std::vector<float> q_u_h;
    std::vector<float> q_v_h;
    std::vector<float> p_h;
    std::vector<float> ac;
    std::vector<float> bd;
    std::vector<float> ctx_h;
    std::vector<float> merged;
    std::vector<float> proj;
    std::vector<float> ff;
};

using HeadCache = std::array<std::vector<float>, kNumHeads>;

void run_conformer_layer(const ConformerLayerWeights& w,
                         float* x,
                         int Tq,
                         int T_cache,
                         const float* pe_slice,
                         HeadCache& k_cache,
                         HeadCache& v_cache,
                         LayerScratch& sc) {
    const int L = T_cache + Tq;
    const int Tp = 2 * L - 1;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    // 1. Pre-norm for MHA (eps = 1e-12)
    sc.norm.resize(static_cast<size_t>(Tq) * kDModel);
    layernorm_cpu(x, sc.norm.data(), Tq, kDModel,
                  w.norm_mha_w.data(), w.norm_mha_b.data(), kConformerNormEps);

    // 2. Q, K_new, V_new linear projections
    sc.q.resize(static_cast<size_t>(Tq) * kDModel);
    sc.k.resize(static_cast<size_t>(Tq) * kDModel);
    sc.v.resize(static_cast<size_t>(Tq) * kDModel);
    linear_cpu(sc.norm.data(), Tq, kDModel, kDModel, w.q_w.data(), w.q_b.data(), sc.q.data());
    linear_cpu(sc.norm.data(), Tq, kDModel, kDModel, w.k_w.data(), w.k_b.data(), sc.k.data());
    linear_cpu(sc.norm.data(), Tq, kDModel, kDModel, w.v_w.data(), w.v_b.data(), sc.v.data());

    // 3. Append K_new, V_new after cached K, V (oldest first, newest last -> [L, 64] per head)
    for (int h = 0; h < kNumHeads; ++h) {
        auto& kc = k_cache[static_cast<size_t>(h)];
        auto& vc = v_cache[static_cast<size_t>(h)];
        kc.resize(static_cast<size_t>(L) * kHeadDim);
        vc.resize(static_cast<size_t>(L) * kHeadDim);
        float* kdst = kc.data() + static_cast<size_t>(T_cache) * kHeadDim;
        float* vdst = vc.data() + static_cast<size_t>(T_cache) * kHeadDim;
        for (int t = 0; t < Tq; ++t) {
            const float* ksrc = sc.k.data() + static_cast<size_t>(t) * kDModel + static_cast<size_t>(h) * kHeadDim;
            const float* vsrc = sc.v.data() + static_cast<size_t>(t) * kDModel + static_cast<size_t>(h) * kHeadDim;
            std::memcpy(kdst + static_cast<size_t>(t) * kHeadDim, ksrc, static_cast<size_t>(kHeadDim) * sizeof(float));
            std::memcpy(vdst + static_cast<size_t>(t) * kHeadDim, vsrc, static_cast<size_t>(kHeadDim) * sizeof(float));
        }
    }

    // 4. Relative positional projection: P = PE @ linear_pos.weight^T (no bias), shape [Tp, 512]
    sc.p.resize(static_cast<size_t>(Tp) * kDModel);
    cpu_gemm_nt(Tp, kDModel, kDModel, pe_slice, w.pos_w.data(), sc.p.data());

    // 5. Multi-head RelPos attention (unmasked streaming attention)
    sc.q_u_h.resize(static_cast<size_t>(Tq) * kHeadDim);
    sc.q_v_h.resize(static_cast<size_t>(Tq) * kHeadDim);
    sc.p_h.resize(static_cast<size_t>(Tp) * kHeadDim);
    sc.ac.resize(static_cast<size_t>(Tq) * L);
    sc.bd.resize(static_cast<size_t>(Tq) * Tp);
    sc.ctx_h.resize(static_cast<size_t>(Tq) * kHeadDim);
    sc.merged.resize(static_cast<size_t>(Tq) * kDModel);

    for (int h = 0; h < kNumHeads; ++h) {
        const float* bu = w.pos_bias_u.data() + static_cast<size_t>(h) * kHeadDim;
        const float* bv = w.pos_bias_v.data() + static_cast<size_t>(h) * kHeadDim;
        for (int tq = 0; tq < Tq; ++tq) {
            const float* qsrc = sc.q.data() + static_cast<size_t>(tq) * kDModel + static_cast<size_t>(h) * kHeadDim;
            float* qu = sc.q_u_h.data() + static_cast<size_t>(tq) * kHeadDim;
            float* qv = sc.q_v_h.data() + static_cast<size_t>(tq) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                qu[d] = qsrc[d] + bu[d];
                qv[d] = qsrc[d] + bv[d];
            }
        }
        for (int p = 0; p < Tp; ++p) {
            const float* psrc = sc.p.data() + static_cast<size_t>(p) * kDModel + static_cast<size_t>(h) * kHeadDim;
            std::memcpy(sc.p_h.data() + static_cast<size_t>(p) * kHeadDim,
                        psrc, static_cast<size_t>(kHeadDim) * sizeof(float));
        }

        // Content score ac[Tq, L] = (Q + u) @ K_tot^T
        cpu_gemm_nt(Tq, L, kHeadDim, sc.q_u_h.data(), k_cache[static_cast<size_t>(h)].data(), sc.ac.data());
        // Position score bd[Tq, Tp] = (Q + v) @ P^T
        cpu_gemm_nt(Tq, Tp, kHeadDim, sc.q_v_h.data(), sc.p_h.data(), sc.bd.data());

        // Relative shift index p = (Tq - 1 - tq) + tk, scale by 1/sqrt(64), row-wise softmax in-place
        for (int tq = 0; tq < Tq; ++tq) {
            float* srow = sc.ac.data() + static_cast<size_t>(tq) * L;
            const float* bdrow = sc.bd.data() + static_cast<size_t>(tq) * Tp;
            const int p_off = Tq - 1 - tq;
            float smax = -std::numeric_limits<float>::infinity();
            for (int tk = 0; tk < L; ++tk) {
                const float s = (srow[tk] + bdrow[p_off + tk]) * attn_scale;
                srow[tk] = s;
                if (s > smax) smax = s;
            }
            double ssum = 0.0;
            for (int tk = 0; tk < L; ++tk) {
                const float e = std::exp(srow[tk] - smax);
                srow[tk] = e;
                ssum += static_cast<double>(e);
            }
            const float inv_s = ssum > 0.0 ? static_cast<float>(1.0 / ssum) : 0.0f;
            for (int tk = 0; tk < L; ++tk) {
                srow[tk] *= inv_s;
            }
        }

        // Context ctx_h[Tq, 64] = probs[Tq, L] @ V_tot[L, 64]
        cpu_gemm_nn(Tq, kHeadDim, L, sc.ac.data(), v_cache[static_cast<size_t>(h)].data(), sc.ctx_h.data());

        for (int tq = 0; tq < Tq; ++tq) {
            float* mdst = sc.merged.data() + static_cast<size_t>(tq) * kDModel + static_cast<size_t>(h) * kHeadDim;
            const float* csrc = sc.ctx_h.data() + static_cast<size_t>(tq) * kHeadDim;
            std::memcpy(mdst, csrc, static_cast<size_t>(kHeadDim) * sizeof(float));
        }
    }

    // 6. Output linear projection + residual
    sc.proj.resize(static_cast<size_t>(Tq) * kDModel);
    linear_cpu(sc.merged.data(), Tq, kDModel, kDModel, w.out_w.data(), w.out_b.data(), sc.proj.data());
    const size_t n_elem = static_cast<size_t>(Tq) * kDModel;
    for (size_t i = 0; i < n_elem; ++i) x[i] += sc.proj[i];

    // 7. Pre-norm for FFN (eps = 1e-12)
    layernorm_cpu(x, sc.norm.data(), Tq, kDModel,
                  w.norm_ff_w.data(), w.norm_ff_b.data(), kConformerNormEps);

    // 8. Positionwise FFN: w_2(SiLU(w_1(h))) + residual
    sc.ff.resize(static_cast<size_t>(Tq) * kFfnDim);
    linear_cpu(sc.norm.data(), Tq, kDModel, kFfnDim, w.ff_w1_w.data(), w.ff_w1_b.data(), sc.ff.data());
    const size_t n_ff = static_cast<size_t>(Tq) * kFfnDim;
    for (size_t i = 0; i < n_ff; ++i) {
        sc.ff[i] = silu_f32(sc.ff[i]);
    }
    linear_cpu(sc.ff.data(), Tq, kFfnDim, kDModel, w.ff_w2_w.data(), w.ff_w2_b.data(), sc.proj.data());
    for (size_t i = 0; i < n_elem; ++i) x[i] += sc.proj[i];
}

inline int64_t dim_at(const strata_vit::GgufTensorInfo& t, size_t idx) {
    return idx < t.ne.size() ? t.ne[idx] : 1;
}

bool validate_tensor_4d(const strata_vit::Gguf& gg,
                        const std::string& name,
                        int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                        const strata_vit::GgufTensorInfo*& out_info,
                        std::string& err) {
    const strata_vit::GgufTensorInfo* t = gg.tensor(name);
    if (!t) {
        err = "T2wConformer: missing tensor '" + name + "' in " + gg.path();
        return false;
    }
    if (t->ne.empty() || t->ne.size() > 4 || t->nbytes == 0) {
        err = "T2wConformer: invalid tensor metadata for '" + name + "' in " + gg.path();
        return false;
    }
    for (int64_t d : t->ne) {
        if (d <= 0) {
            err = "T2wConformer: non-positive dimension in tensor '" + name + "'";
            return false;
        }
    }
    const int64_t n0 = dim_at(*t, 0);
    const int64_t n1 = dim_at(*t, 1);
    const int64_t n2 = dim_at(*t, 2);
    const int64_t n3 = dim_at(*t, 3);
    if (n0 != d0 || n1 != d1 || n2 != d2 || n3 != d3) {
        err = "T2wConformer: shape mismatch for '" + name + "': expected [" +
              std::to_string(d0) + "," + std::to_string(d1) + "," +
              std::to_string(d2) + "," + std::to_string(d3) + "], got [" +
              std::to_string(n0) + "," + std::to_string(n1) + "," +
              std::to_string(n2) + "," + std::to_string(n3) + "]";
        return false;
    }
    out_info = t;
    return true;
}

bool read_tensor_4d(const strata_vit::Gguf& gg,
                    const std::string& name,
                    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                    std::vector<float>& dst,
                    std::string& err) {
    const strata_vit::GgufTensorInfo* t = nullptr;
    if (!validate_tensor_4d(gg, name, d0, d1, d2, d3, t, err)) return false;
    const uint64_t expected = static_cast<uint64_t>(d0) * static_cast<uint64_t>(d1) *
                              static_cast<uint64_t>(d2) * static_cast<uint64_t>(d3);
    if (static_cast<uint64_t>(t->nelem()) != expected) {
        err = "T2wConformer: element count mismatch for '" + name + "'";
        return false;
    }
    dst.resize(static_cast<size_t>(expected));
    if (!gg.read_f32(*t, dst.data(), err)) {
        err = "T2wConformer: failed reading '" + name + "': " + err;
        return false;
    }
    return true;
}

bool load_conv1d(const strata_vit::Gguf& gg,
                 const std::string& w_name,
                 const std::string& b_name,
                 int K, int Cin, int Cout,
                 Conv1dLayer& out,
                 std::string& err) {
    std::vector<float> raw_w;
    if (!read_tensor_4d(gg, w_name, K, Cin, Cout, 1, raw_w, err)) return false;
    if (!read_tensor_4d(gg, b_name, Cout, 1, 1, 1, out.bias, err)) return false;

    out.kernel_size = K;
    out.in_ch = Cin;
    out.out_ch = Cout;
    out.w_by_k.resize(static_cast<size_t>(K) * Cout * Cin);
    // Raw GGUF layout [K, Cin, Cout]: index = (oc * Cin + ic) * K + k
    // Repacked layout [K, Cout, Cin]: index = (k * Cout + oc) * Cin + ic
    for (int oc = 0; oc < Cout; ++oc) {
        for (int ic = 0; ic < Cin; ++ic) {
            const size_t src_base = (static_cast<size_t>(oc) * Cin + ic) * K;
            for (int k = 0; k < K; ++k) {
                const size_t dst_idx = (static_cast<size_t>(k) * Cout + oc) * Cin + ic;
                out.w_by_k[dst_idx] = raw_w[src_base + k];
            }
        }
    }
    return true;
}

bool load_conformer_layer(const strata_vit::Gguf& gg,
                          const std::string& prefix,
                          ConformerLayerWeights& out,
                          std::string& err) {
    return read_tensor_4d(gg, prefix + "norm_mha.weight", kDModel, 1, 1, 1, out.norm_mha_w, err) &&
           read_tensor_4d(gg, prefix + "norm_mha.bias", kDModel, 1, 1, 1, out.norm_mha_b, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_q.weight", kDModel, kDModel, 1, 1, out.q_w, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_q.bias", kDModel, 1, 1, 1, out.q_b, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_k.weight", kDModel, kDModel, 1, 1, out.k_w, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_k.bias", kDModel, 1, 1, 1, out.k_b, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_v.weight", kDModel, kDModel, 1, 1, out.v_w, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_v.bias", kDModel, 1, 1, 1, out.v_b, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_out.weight", kDModel, kDModel, 1, 1, out.out_w, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_out.bias", kDModel, 1, 1, 1, out.out_b, err) &&
           read_tensor_4d(gg, prefix + "self_attn.linear_pos.weight", kDModel, kDModel, 1, 1, out.pos_w, err) &&
           read_tensor_4d(gg, prefix + "self_attn.pos_bias_u", kHeadDim, kNumHeads, 1, 1, out.pos_bias_u, err) &&
           read_tensor_4d(gg, prefix + "self_attn.pos_bias_v", kHeadDim, kNumHeads, 1, 1, out.pos_bias_v, err) &&
           read_tensor_4d(gg, prefix + "norm_ff.weight", kDModel, 1, 1, 1, out.norm_ff_w, err) &&
           read_tensor_4d(gg, prefix + "norm_ff.bias", kDModel, 1, 1, 1, out.norm_ff_b, err) &&
           read_tensor_4d(gg, prefix + "feed_forward.w_1.weight", kDModel, kFfnDim, 1, 1, out.ff_w1_w, err) &&
           read_tensor_4d(gg, prefix + "feed_forward.w_1.bias", kFfnDim, 1, 1, 1, out.ff_w1_b, err) &&
           read_tensor_4d(gg, prefix + "feed_forward.w_2.weight", kFfnDim, kDModel, 1, 1, out.ff_w2_w, err) &&
           read_tensor_4d(gg, prefix + "feed_forward.w_2.bias", kDModel, 1, 1, 1, out.ff_w2_b, err);
}

void trim_head_cache(HeadCache& cache, int prompt_len, int cur_len, int keep_tail) {
    const size_t dst_off = static_cast<size_t>(prompt_len) * kHeadDim;
    const size_t src_off = static_cast<size_t>(cur_len - keep_tail) * kHeadDim;
    const size_t move_floats = static_cast<size_t>(keep_tail) * kHeadDim;
    const size_t new_floats = static_cast<size_t>(prompt_len + keep_tail) * kHeadDim;
    for (int h = 0; h < kNumHeads; ++h) {
        auto& buf = cache[static_cast<size_t>(h)];
        std::memmove(buf.data() + dst_off, buf.data() + src_off, move_floats * sizeof(float));
        buf.resize(new_floats);
    }
}

#if defined(STRATA_OMNI_CUDA)
inline size_t align256_conf(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

size_t append_f32_arena(std::vector<uint8_t>& arena, const std::vector<float>& src) {
    const size_t off = align256_conf(arena.size());
    const size_t bytes = src.size() * sizeof(float);
    arena.resize(off + bytes, 0u);
    if (bytes > 0) std::memcpy(arena.data() + off, src.data(), bytes);
    return off;
}

T2wConfCudaConvLayout append_conv_arena(std::vector<uint8_t>& arena, const Conv1dLayer& conv) {
    T2wConfCudaConvLayout out;
    out.kernel_size = conv.kernel_size;
    out.in_ch = conv.in_ch;
    out.out_ch = conv.out_ch;
    out.w_by_k = append_f32_arena(arena, conv.w_by_k);
    out.bias = append_f32_arena(arena, conv.bias);
    return out;
}

T2wConfCudaLayerLayout append_layer_arena(std::vector<uint8_t>& arena, const ConformerLayerWeights& w) {
    T2wConfCudaLayerLayout out;
    out.norm_mha_w = append_f32_arena(arena, w.norm_mha_w);
    out.norm_mha_b = append_f32_arena(arena, w.norm_mha_b);
    out.q_w = append_f32_arena(arena, w.q_w);
    out.q_b = append_f32_arena(arena, w.q_b);
    out.k_w = append_f32_arena(arena, w.k_w);
    out.k_b = append_f32_arena(arena, w.k_b);
    out.v_w = append_f32_arena(arena, w.v_w);
    out.v_b = append_f32_arena(arena, w.v_b);
    out.out_w = append_f32_arena(arena, w.out_w);
    out.out_b = append_f32_arena(arena, w.out_b);
    out.pos_w = append_f32_arena(arena, w.pos_w);
    out.pos_bias_u = append_f32_arena(arena, w.pos_bias_u);
    out.pos_bias_v = append_f32_arena(arena, w.pos_bias_v);
    out.norm_ff_w = append_f32_arena(arena, w.norm_ff_w);
    out.norm_ff_b = append_f32_arena(arena, w.norm_ff_b);
    out.ff_w1_w = append_f32_arena(arena, w.ff_w1_w);
    out.ff_w1_b = append_f32_arena(arena, w.ff_w1_b);
    out.ff_w2_w = append_f32_arena(arena, w.ff_w2_w);
    out.ff_w2_b = append_f32_arena(arena, w.ff_w2_b);
    return out;
}

std::vector<float> pack_head_cache(const HeadCache& hc) {
    size_t total = 0;
    for (int h = 0; h < kNumHeads; ++h) total += hc[static_cast<size_t>(h)].size();
    std::vector<float> out;
    out.reserve(total);
    for (int h = 0; h < kNumHeads; ++h) {
        const auto& v = hc[static_cast<size_t>(h)];
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

void clear_vec(std::vector<float>& v) {
    std::vector<float>().swap(v);
}

void clear_conv(Conv1dLayer& c) {
    clear_vec(c.w_by_k);
    clear_vec(c.bias);
}

void clear_layer(ConformerLayerWeights& w) {
    clear_vec(w.norm_mha_w);
    clear_vec(w.norm_mha_b);
    clear_vec(w.q_w);
    clear_vec(w.q_b);
    clear_vec(w.k_w);
    clear_vec(w.k_b);
    clear_vec(w.v_w);
    clear_vec(w.v_b);
    clear_vec(w.out_w);
    clear_vec(w.out_b);
    clear_vec(w.pos_w);
    clear_vec(w.pos_bias_u);
    clear_vec(w.pos_bias_v);
    clear_vec(w.norm_ff_w);
    clear_vec(w.norm_ff_b);
    clear_vec(w.ff_w1_w);
    clear_vec(w.ff_w1_b);
    clear_vec(w.ff_w2_w);
    clear_vec(w.ff_w2_b);
}
#endif

}  // namespace

struct T2wConformer::Impl {
    bool loaded = false;
    bool use_cuda = false;
    bool cache_dirty = false;
#if defined(STRATA_OMNI_CUDA)
    T2wConformerCuda* cuda = nullptr;
    ~Impl() {
        if (cuda) {
            t2w_conformer_cuda_destroy(cuda);
            cuda = nullptr;
        }
    }
#endif
    int vocab_size = 0;
    T2wPromptCacheInfo prompt_info;

    // flow_extra.gguf weights
    std::vector<float> input_emb_w;     // [vocab_size, 512]
    std::vector<float> encoder_proj_w;  // [80, 512]
    std::vector<float> encoder_proj_b;  // [80]

    // encoder.gguf weights
    std::vector<float> embed_lin_w;     // [512, 512]
    std::vector<float> embed_lin_b;     // [512]
    std::vector<float> embed_ln_w;      // [512]
    std::vector<float> embed_ln_b;      // [512]
    Conv1dLayer pre_conv1;
    Conv1dLayer pre_conv2;
    std::array<ConformerLayerWeights, kNumEncLayers> enc_layers;
    Conv1dLayer up_conv;
    std::vector<float> up_embed_lin_w;  // [512, 512]
    std::vector<float> up_embed_lin_b;  // [512]
    std::vector<float> up_embed_ln_w;   // [512]
    std::vector<float> up_embed_ln_b;   // [512]
    std::array<ConformerLayerWeights, kNumUpEncLayers> up_enc_layers;
    std::vector<float> after_norm_w;    // [512]
    std::vector<float> after_norm_b;    // [512]

    // Immutable prompt baseline caches (for fast reset_to_prompt())
    std::vector<float> prompt_cnn_cache1;  // [2, 512]
    std::vector<float> prompt_cnn_cache2;  // [4, 512]
    std::array<HeadCache, kTotalConformerLayers> prompt_k;
    std::array<HeadCache, kTotalConformerLayers> prompt_v;

    // Active streaming caches
    std::vector<float> cnn_cache1;         // [2, 512]
    std::vector<float> cnn_cache2;         // [4, 512]
    std::array<HeadCache, kTotalConformerLayers> k_cache;
    std::array<HeadCache, kTotalConformerLayers> v_cache;
    int token_cache_len = 0;
    int mel_cache_len = 0;

    // Cached ESPnet relative positional encoding table centered at row (pe_extent - 1)
    int pe_extent = 0;
    std::vector<float> pe_table;

    // Reusable per-chunk scratch buffers
    std::vector<float> sc_xs;
    std::vector<float> sc_x;
    std::vector<float> sc_y1;
    std::vector<float> sc_y1_cat;
    std::vector<float> sc_y2;
    std::vector<float> sc_x_up_cat;
    std::vector<float> sc_x_up;
    std::vector<float> sc_x2;
    LayerScratch layer_sc;

    void ensure_pe(int needed_size) {
        if (needed_size <= pe_extent) return;
        const int doubled = (pe_extent > 0 && pe_extent <= (1 << 20)) ? pe_extent * 2 : 512;
        const int extent = std::max(needed_size, doubled);
        pe_table.assign(static_cast<size_t>(2 * extent - 1) * kDModel, 0.0f);
        float* center = pe_table.data() + static_cast<size_t>(extent - 1) * kDModel;
        const float log_10000 = std::log(10000.0f);
        constexpr int kHalf = kDModel / 2;
        float div_term[kHalf];
        for (int k = 0; k < kHalf; ++k) {
            div_term[k] = std::exp(-(log_10000 / static_cast<float>(kDModel)) * static_cast<float>(2 * k));
        }
        for (int pos = 0; pos < extent; ++pos) {
            const size_t offset = static_cast<size_t>(pos) * kDModel;
            float* neg_row = center - offset;  // index (extent - 1 - pos): +pos -> +sin, cos
            float* pos_row = center + offset;  // index (extent - 1 + pos): -pos -> -sin, cos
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
        pe_extent = extent;
    }

#if defined(STRATA_OMNI_CUDA)
    void release_cpu_after_cuda_upload() {
        // Keep input_emb_w (for token row lookup), sc_xs, vocab_size, and prompt_info on CPU.
        clear_vec(encoder_proj_w);
        clear_vec(encoder_proj_b);
        clear_vec(embed_lin_w);
        clear_vec(embed_lin_b);
        clear_vec(embed_ln_w);
        clear_vec(embed_ln_b);
        clear_conv(pre_conv1);
        clear_conv(pre_conv2);
        for (auto& l : enc_layers) clear_layer(l);
        clear_conv(up_conv);
        clear_vec(up_embed_lin_w);
        clear_vec(up_embed_lin_b);
        clear_vec(up_embed_ln_w);
        clear_vec(up_embed_ln_b);
        for (auto& l : up_enc_layers) clear_layer(l);
        clear_vec(after_norm_w);
        clear_vec(after_norm_b);
        clear_vec(prompt_cnn_cache1);
        clear_vec(prompt_cnn_cache2);
        clear_vec(cnn_cache1);
        clear_vec(cnn_cache2);
        for (int l = 0; l < kTotalConformerLayers; ++l) {
            const size_t li = static_cast<size_t>(l);
            for (int h = 0; h < kNumHeads; ++h) {
                const size_t hi = static_cast<size_t>(h);
                clear_vec(prompt_k[li][hi]);
                clear_vec(prompt_v[li][hi]);
                clear_vec(k_cache[li][hi]);
                clear_vec(v_cache[li][hi]);
            }
        }
        clear_vec(pe_table);
        pe_extent = 0;
        clear_vec(sc_x);
        clear_vec(sc_y1);
        clear_vec(sc_y1_cat);
        clear_vec(sc_y2);
        clear_vec(sc_x_up_cat);
        clear_vec(sc_x_up);
        clear_vec(sc_x2);
        clear_vec(layer_sc.norm);
        clear_vec(layer_sc.q);
        clear_vec(layer_sc.k);
        clear_vec(layer_sc.v);
        clear_vec(layer_sc.p);
        clear_vec(layer_sc.q_u_h);
        clear_vec(layer_sc.q_v_h);
        clear_vec(layer_sc.p_h);
        clear_vec(layer_sc.ac);
        clear_vec(layer_sc.bd);
        clear_vec(layer_sc.ctx_h);
        clear_vec(layer_sc.merged);
        clear_vec(layer_sc.proj);
        clear_vec(layer_sc.ff);
    }
#endif

    void reset_to_prompt() {
        if (!loaded) return;
#if defined(STRATA_OMNI_CUDA)
        if (use_cuda && cuda) {
            std::string rerr;
            if (!t2w_conformer_cuda_reset_to_prompt(cuda, rerr)) {
                std::fprintf(stderr, "T2wConformer: CUDA reset_to_prompt failed: %s\n", rerr.c_str());
                cache_dirty = true;
                return;
            }
            token_cache_len = prompt_info.prompt_frames / 2;
            mel_cache_len = prompt_info.prompt_frames;
            cache_dirty = false;
            return;
        }
#endif
        cnn_cache1 = prompt_cnn_cache1;
        cnn_cache2 = prompt_cnn_cache2;
        for (int l = 0; l < kTotalConformerLayers; ++l) {
            k_cache[static_cast<size_t>(l)] = prompt_k[static_cast<size_t>(l)];
            v_cache[static_cast<size_t>(l)] = prompt_v[static_cast<size_t>(l)];
        }
        token_cache_len = prompt_info.prompt_frames / 2;
        mel_cache_len = prompt_info.prompt_frames;
        cache_dirty = false;
    }

    void maybe_trim_o5_cache() {
        const int prompt_mel = prompt_info.prompt_frames;
        if (mel_cache_len <= prompt_mel + kO5MelHistoryFrames) return;
        const int prompt_tok = prompt_mel / 2;
        for (int l = 0; l < kNumEncLayers; ++l) {
            trim_head_cache(k_cache[static_cast<size_t>(l)], prompt_tok, token_cache_len, kO5TokHistoryFrames);
            trim_head_cache(v_cache[static_cast<size_t>(l)], prompt_tok, token_cache_len, kO5TokHistoryFrames);
        }
        token_cache_len = prompt_tok + kO5TokHistoryFrames;
        for (int l = kNumEncLayers; l < kTotalConformerLayers; ++l) {
            trim_head_cache(k_cache[static_cast<size_t>(l)], prompt_mel, mel_cache_len, kO5MelHistoryFrames);
            trim_head_cache(v_cache[static_cast<size_t>(l)], prompt_mel, mel_cache_len, kO5MelHistoryFrames);
        }
        mel_cache_len = prompt_mel + kO5MelHistoryFrames;
    }
};

T2wConformer::T2wConformer() : impl_(new Impl()) {}
T2wConformer::~T2wConformer() = default;

bool T2wConformer::cuda_available() {
#if defined(STRATA_OMNI_CUDA)
    return t2w_conformer_cuda_is_available();
#else
    return false;
#endif
}

bool T2wConformer::is_loaded() const {
    return impl_->loaded;
}

bool T2wConformer::using_cuda() const {
    return impl_->loaded && impl_->use_cuda;
}

size_t T2wConformer::gpu_alloc_bytes() const {
#if defined(STRATA_OMNI_CUDA)
    return (impl_->loaded && impl_->use_cuda && impl_->cuda)
               ? t2w_conformer_cuda_alloc_bytes(impl_->cuda)
               : 0u;
#else
    return 0u;
#endif
}

void T2wConformer::set_cuda_graph_enabled(bool enabled) {
#if defined(STRATA_OMNI_CUDA)
    if (impl_->cuda) {
        t2w_conformer_cuda_set_graph_enabled(impl_->cuda, enabled);
    }
#else
    (void)enabled;
#endif
}

size_t T2wConformer::cuda_graph_cache_size() const {
#if defined(STRATA_OMNI_CUDA)
    return (impl_->loaded && impl_->use_cuda && impl_->cuda)
               ? t2w_conformer_cuda_graph_cache_size(impl_->cuda)
               : 0u;
#else
    return 0u;
#endif
}

void T2wConformer::unload() {
    impl_.reset(new Impl());
}

void T2wConformer::release_estimator_caches() {
    std::vector<float>().swap(impl_->prompt_info.est_cnn_cache);
    std::vector<float>().swap(impl_->prompt_info.est_att_cache);
}

const T2wPromptCacheInfo& T2wConformer::prompt_info() const {
    return impl_->prompt_info;
}

int T2wConformer::vocab_size() const {
    return impl_->vocab_size;
}

int T2wConformer::current_mel_cache_frames() const {
    return impl_->mel_cache_len;
}

void T2wConformer::reset_to_prompt() {
    impl_->reset_to_prompt();
}

bool T2wConformer::load(const std::string& encoder_gguf,
                        const std::string& flow_extra_gguf,
                        const std::string& prompt_cache_gguf,
                        std::string& err) {
    impl_.reset(new Impl());
    std::unique_ptr<Impl> next(new Impl());

    // 1. Load flow_extra.gguf
    std::vector<float> spk_affine_w;
    std::vector<float> spk_affine_b;
    {
        strata_vit::Gguf gg;
        if (!gg.open(flow_extra_gguf, err)) {
            err = "T2wConformer: failed to open flow_extra gguf: " + err;
            return false;
        }
        const strata_vit::GgufTensorInfo* t_emb = gg.tensor("input_embedding.weight");
        if (!t_emb || t_emb->ne.size() != 2 || t_emb->nbytes == 0 ||
            t_emb->ne[0] != kDModel || t_emb->ne[1] <= 0 || t_emb->ne[1] > kMaxVocabSize) {
            err = "T2wConformer: missing or invalid 'input_embedding.weight' in " + flow_extra_gguf;
            return false;
        }
        next->vocab_size = static_cast<int>(t_emb->ne[1]);
        if (!read_tensor_4d(gg, "input_embedding.weight", kDModel, next->vocab_size, 1, 1,
                            next->input_emb_w, err)) {
            return false;
        }
        if (!read_tensor_4d(gg, "spk_embed_affine_layer.weight", kSpkDim, kMelDim, 1, 1,
                            spk_affine_w, err) ||
            !read_tensor_4d(gg, "spk_embed_affine_layer.bias", kMelDim, 1, 1, 1,
                            spk_affine_b, err) ||
            !read_tensor_4d(gg, "encoder_proj.weight", kDModel, kMelDim, 1, 1,
                            next->encoder_proj_w, err) ||
            !read_tensor_4d(gg, "encoder_proj.bias", kMelDim, 1, 1, 1,
                            next->encoder_proj_b, err)) {
            return false;
        }
    }

    // 2. Load encoder.gguf (upsample_encoder_v2)
    {
        strata_vit::Gguf gg;
        if (!gg.open(encoder_gguf, err)) {
            err = "T2wConformer: failed to open encoder gguf: " + err;
            return false;
        }
        if (!read_tensor_4d(gg, "embed.out.0.weight", kDModel, kDModel, 1, 1, next->embed_lin_w, err) ||
            !read_tensor_4d(gg, "embed.out.0.bias", kDModel, 1, 1, 1, next->embed_lin_b, err) ||
            !read_tensor_4d(gg, "embed.out.1.weight", kDModel, 1, 1, 1, next->embed_ln_w, err) ||
            !read_tensor_4d(gg, "embed.out.1.bias", kDModel, 1, 1, 1, next->embed_ln_b, err)) {
            return false;
        }
        if (!load_conv1d(gg, "pre_lookahead_layer.conv1.weight", "pre_lookahead_layer.conv1.bias",
                         kPreConv1Kernel, kDModel, kDModel, next->pre_conv1, err) ||
            !load_conv1d(gg, "pre_lookahead_layer.conv2.weight", "pre_lookahead_layer.conv2.bias",
                         kPreConv2Kernel, kDModel, kDModel, next->pre_conv2, err)) {
            return false;
        }
        for (int i = 0; i < kNumEncLayers; ++i) {
            const std::string prefix = "encoders." + std::to_string(i) + ".";
            if (!load_conformer_layer(gg, prefix, next->enc_layers[static_cast<size_t>(i)], err)) {
                return false;
            }
        }
        if (!load_conv1d(gg, "up_layer.conv.weight", "up_layer.conv.bias",
                         kUpConvKernel, kDModel, kDModel, next->up_conv, err)) {
            return false;
        }
        if (!read_tensor_4d(gg, "up_embed.out.0.weight", kDModel, kDModel, 1, 1, next->up_embed_lin_w, err) ||
            !read_tensor_4d(gg, "up_embed.out.0.bias", kDModel, 1, 1, 1, next->up_embed_lin_b, err) ||
            !read_tensor_4d(gg, "up_embed.out.1.weight", kDModel, 1, 1, 1, next->up_embed_ln_w, err) ||
            !read_tensor_4d(gg, "up_embed.out.1.bias", kDModel, 1, 1, 1, next->up_embed_ln_b, err)) {
            return false;
        }
        for (int i = 0; i < kNumUpEncLayers; ++i) {
            const std::string prefix = "up_encoders." + std::to_string(i) + ".";
            if (!load_conformer_layer(gg, prefix, next->up_enc_layers[static_cast<size_t>(i)], err)) {
                return false;
            }
        }
        if (!read_tensor_4d(gg, "after_norm.weight", kDModel, 1, 1, 1, next->after_norm_w, err) ||
            !read_tensor_4d(gg, "after_norm.bias", kDModel, 1, 1, 1, next->after_norm_b, err)) {
            return false;
        }
    }

    // 3. Load prompt_cache.gguf
    {
        strata_vit::Gguf gg;
        if (!gg.open(prompt_cache_gguf, err)) {
            err = "T2wConformer: failed to open prompt_cache gguf: " + err;
            return false;
        }

        // Speaker embedding: L2 normalize + affine project -> [80]
        std::vector<float> spk_cb;
        if (!read_tensor_4d(gg, "prompt_cache.spk_cb", kSpkDim, 1, 1, 1, spk_cb, err)) {
            return false;
        }
        double sum_sq = 0.0;
        for (int i = 0; i < kSpkDim; ++i) {
            const double v = static_cast<double>(spk_cb[static_cast<size_t>(i)]);
            sum_sq += v * v;
        }
        const float inv_norm = 1.0f / std::sqrt(static_cast<float>(sum_sq) + kSpkNormEps);
        std::vector<float> spk_norm(kSpkDim);
        for (int i = 0; i < kSpkDim; ++i) {
            spk_norm[static_cast<size_t>(i)] = spk_cb[static_cast<size_t>(i)] * inv_norm;
        }
        next->prompt_info.spk_proj.resize(kMelDim);
        linear_cpu(spk_norm.data(), 1, kSpkDim, kMelDim,
                   spk_affine_w.data(), spk_affine_b.data(),
                   next->prompt_info.spk_proj.data());

        // Conformer CNN caches: [512, 6, 1] -> [2, 512] + [4, 512]
        std::vector<float> cnn_raw;
        if (!read_tensor_4d(gg, "prompt_cache.conformer_cnn_cache",
                            kDModel, kCnnCacheTotalFrames, 1, 1, cnn_raw, err)) {
            return false;
        }
        const size_t c1_floats = static_cast<size_t>(kCnnCache1Frames) * kDModel;
        const size_t c2_floats = static_cast<size_t>(kCnnCache2Frames) * kDModel;
        next->prompt_cnn_cache1.assign(cnn_raw.begin(), cnn_raw.begin() + static_cast<std::ptrdiff_t>(c1_floats));
        next->prompt_cnn_cache2.assign(cnn_raw.begin() + static_cast<std::ptrdiff_t>(c1_floats),
                                       cnn_raw.begin() + static_cast<std::ptrdiff_t>(c1_floats + c2_floats));

        // Conformer attention cache: [128, T_prompt, 8, 10]
        const strata_vit::GgufTensorInfo* t_conf_att = gg.tensor("prompt_cache.conformer_att_cache");
        if (!t_conf_att || t_conf_att->ne.size() != 4 || t_conf_att->nbytes == 0 ||
            t_conf_att->ne[0] != 2 * kHeadDim ||
            t_conf_att->ne[1] <= 0 || t_conf_att->ne[1] > kMaxPromptFrames || (t_conf_att->ne[1] % 2) != 0 ||
            t_conf_att->ne[2] != kNumHeads ||
            t_conf_att->ne[3] != kTotalConformerLayers) {
            err = "T2wConformer: missing or invalid 'prompt_cache.conformer_att_cache' in " + prompt_cache_gguf;
            return false;
        }
        const int prompt_frames = static_cast<int>(t_conf_att->ne[1]);
        const int prompt_tok_frames = prompt_frames / 2;

        std::vector<float> conf_att_raw;
        if (!read_tensor_4d(gg, "prompt_cache.conformer_att_cache",
                            2 * kHeadDim, prompt_frames, kNumHeads, kTotalConformerLayers,
                            conf_att_raw, err)) {
            return false;
        }
        for (int l = 0; l < kTotalConformerLayers; ++l) {
            const int valid_t = (l < kNumEncLayers) ? prompt_tok_frames : prompt_frames;
            for (int h = 0; h < kNumHeads; ++h) {
                auto& pk = next->prompt_k[static_cast<size_t>(l)][static_cast<size_t>(h)];
                auto& pv = next->prompt_v[static_cast<size_t>(l)][static_cast<size_t>(h)];
                pk.resize(static_cast<size_t>(valid_t) * kHeadDim);
                pv.resize(static_cast<size_t>(valid_t) * kHeadDim);
                const size_t hl_base = static_cast<size_t>(h + kNumHeads * l) * prompt_frames;
                for (int t = 0; t < valid_t; ++t) {
                    const size_t src = (hl_base + static_cast<size_t>(t)) * (2 * kHeadDim);
                    const size_t dst = static_cast<size_t>(t) * kHeadDim;
                    std::memcpy(pk.data() + dst, conf_att_raw.data() + src,
                                static_cast<size_t>(kHeadDim) * sizeof(float));
                    std::memcpy(pv.data() + dst, conf_att_raw.data() + src + kHeadDim,
                                static_cast<size_t>(kHeadDim) * sizeof(float));
                }
            }
        }

        // Estimator CNN cache: [1024, 2, n_timesteps * 16, 2]
        const strata_vit::GgufTensorInfo* t_est_cnn = gg.tensor("prompt_cache.estimator_cnn_cache");
        if (!t_est_cnn || t_est_cnn->ne.size() != 4 || t_est_cnn->nbytes == 0 ||
            t_est_cnn->ne[0] != kEstCnnDim || t_est_cnn->ne[1] != kEstCnnFrames ||
            t_est_cnn->ne[2] <= 0 || (t_est_cnn->ne[2] % kDitLayers) != 0 ||
            t_est_cnn->ne[3] != kEstBatch) {
            err = "T2wConformer: missing or invalid 'prompt_cache.estimator_cnn_cache' in " + prompt_cache_gguf;
            return false;
        }
        const int64_t n_steps_64 = t_est_cnn->ne[2] / kDitLayers;
        if (n_steps_64 <= 0 || n_steps_64 > kMaxTimesteps) {
            err = "T2wConformer: implausible n_timesteps in 'prompt_cache.estimator_cnn_cache'";
            return false;
        }
        const int n_timesteps = static_cast<int>(n_steps_64);
        if (!read_tensor_4d(gg, "prompt_cache.estimator_cnn_cache",
                            kEstCnnDim, kEstCnnFrames, static_cast<int64_t>(n_timesteps) * kDitLayers, kEstBatch,
                            next->prompt_info.est_cnn_cache, err)) {
            return false;
        }

        // Estimator attention cache: [128, prompt_frames, n_timesteps * 16 * 8, 2]
        const int64_t est_att_heads = static_cast<int64_t>(n_timesteps) * kDitLayers * kDitHeads;
        const uint64_t est_att_elems = static_cast<uint64_t>(2 * kDitHeadDim) *
                                       static_cast<uint64_t>(prompt_frames) *
                                       static_cast<uint64_t>(est_att_heads) *
                                       static_cast<uint64_t>(kEstBatch);
        if (est_att_elems > kMaxEstAttFloats) {
            err = "T2wConformer: 'prompt_cache.estimator_att_cache' exceeds safety limit";
            return false;
        }
        if (!read_tensor_4d(gg, "prompt_cache.estimator_att_cache",
                            2 * kDitHeadDim, prompt_frames, est_att_heads, kEstBatch,
                            next->prompt_info.est_att_cache, err)) {
            return false;
        }

        next->prompt_info.prompt_frames = prompt_frames;
        next->prompt_info.n_timesteps = n_timesteps;
        next->prompt_info.n_dit_layers = kDitLayers;
        next->prompt_info.n_dit_heads = kDitHeads;
        next->prompt_info.dit_head_dim = kDitHeadDim;
    }

    next->loaded = true;
    next->ensure_pe(next->prompt_info.prompt_frames + kO5MelHistoryFrames + 128);
    next->reset_to_prompt();
    impl_ = std::move(next);
    return true;
}

bool T2wConformer::load_cuda(const std::string& encoder_gguf,
                             const std::string& flow_extra_gguf,
                             const std::string& prompt_cache_gguf,
                             std::string& err) {
#if !defined(STRATA_OMNI_CUDA)
    (void)encoder_gguf;
    (void)flow_extra_gguf;
    (void)prompt_cache_gguf;
    impl_.reset(new Impl());
    err = "T2wConformer: built without STRATA_OMNI_CUDA support";
    return false;
#else
    if (!cuda_available()) {
        impl_.reset(new Impl());
        err = "T2wConformer: CUDA backend requested but no CUDA device available";
        return false;
    }
    if (!load(encoder_gguf, flow_extra_gguf, prompt_cache_gguf, err)) {
        return false;
    }

    Impl& st = *impl_;
    std::vector<uint8_t> arena;
    arena.reserve(160u * 1024u * 1024u);

    T2wConfCudaLayout layout;
    layout.d_model = kDModel;
    layout.ffn_dim = kFfnDim;
    layout.n_heads = kNumHeads;
    layout.head_dim = kHeadDim;
    layout.enc_layers = kNumEncLayers;
    layout.up_enc_layers = kNumUpEncLayers;
    layout.mel_dim = kMelDim;

    layout.embed_lin_w = append_f32_arena(arena, st.embed_lin_w);
    layout.embed_lin_b = append_f32_arena(arena, st.embed_lin_b);
    layout.embed_ln_w = append_f32_arena(arena, st.embed_ln_w);
    layout.embed_ln_b = append_f32_arena(arena, st.embed_ln_b);
    layout.pre_conv1 = append_conv_arena(arena, st.pre_conv1);
    layout.pre_conv2 = append_conv_arena(arena, st.pre_conv2);
    layout.enc_layers_layout.reserve(kNumEncLayers);
    for (int l = 0; l < kNumEncLayers; ++l) {
        layout.enc_layers_layout.push_back(append_layer_arena(arena, st.enc_layers[static_cast<size_t>(l)]));
    }
    layout.up_conv = append_conv_arena(arena, st.up_conv);
    layout.up_embed_lin_w = append_f32_arena(arena, st.up_embed_lin_w);
    layout.up_embed_lin_b = append_f32_arena(arena, st.up_embed_lin_b);
    layout.up_embed_ln_w = append_f32_arena(arena, st.up_embed_ln_w);
    layout.up_embed_ln_b = append_f32_arena(arena, st.up_embed_ln_b);
    layout.up_enc_layers_layout.reserve(kNumUpEncLayers);
    for (int l = 0; l < kNumUpEncLayers; ++l) {
        layout.up_enc_layers_layout.push_back(append_layer_arena(arena, st.up_enc_layers[static_cast<size_t>(l)]));
    }
    layout.after_norm_w = append_f32_arena(arena, st.after_norm_w);
    layout.after_norm_b = append_f32_arena(arena, st.after_norm_b);
    layout.encoder_proj_w = append_f32_arena(arena, st.encoder_proj_w);
    layout.encoder_proj_b = append_f32_arena(arena, st.encoder_proj_b);

    st.cuda = t2w_conformer_cuda_create(arena, layout, err);
    if (!st.cuda) {
        impl_.reset(new Impl());
        return false;
    }

    std::vector<std::vector<float>> pk_packed(kTotalConformerLayers);
    std::vector<std::vector<float>> pv_packed(kTotalConformerLayers);
    for (int l = 0; l < kTotalConformerLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        pk_packed[li] = pack_head_cache(st.prompt_k[li]);
        pv_packed[li] = pack_head_cache(st.prompt_v[li]);
    }

    if (!t2w_conformer_cuda_init_prompt_cache(st.cuda,
                                              st.prompt_cnn_cache1.data(), st.prompt_cnn_cache1.size(),
                                              st.prompt_cnn_cache2.data(), st.prompt_cnn_cache2.size(),
                                              pk_packed, pv_packed,
                                              st.prompt_info.prompt_frames, err)) {
        impl_.reset(new Impl());
        return false;
    }

    st.token_cache_len = st.prompt_info.prompt_frames / 2;
    st.mel_cache_len = st.prompt_info.prompt_frames;
    st.use_cuda = true;
    st.cache_dirty = false;
    st.release_cpu_after_cuda_upload();
    return true;
#endif
}

bool T2wConformer::encode_chunk(const int32_t* tokens,
                                int n_tokens,
                                bool is_final,
                                std::vector<float>& mu_out,
                                int& out_frames,
                                std::string& err) {
    mu_out.clear();
    out_frames = 0;

    if (!impl_->loaded) {
        err = "T2wConformer: model is not loaded";
        return false;
    }
    if (impl_->cache_dirty) {
        err = "T2wConformer: cache is dirty after prior CUDA error; call reset_to_prompt()";
        return false;
    }
    if (n_tokens < 0 || n_tokens > kMaxChunkTokens) {
        err = "T2wConformer: invalid n_tokens (" + std::to_string(n_tokens) + ")";
        return false;
    }
    if (n_tokens == 0) {
        if (is_final) return true;
        err = "T2wConformer: non-final chunk requires n_tokens >= 4";
        return false;
    }
    if (!tokens) {
        err = "T2wConformer: tokens pointer is null";
        return false;
    }
    if (!is_final && n_tokens < kPreConv1Kernel) {
        err = "T2wConformer: non-final chunk requires n_tokens >= 4, got " + std::to_string(n_tokens);
        return false;
    }

    // Validate all token ids up front so invalid input never mutates streaming caches.
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= impl_->vocab_size) {
            err = "T2wConformer: token id " + std::to_string(tokens[i]) +
                  " out of range [0, " + std::to_string(impl_->vocab_size) + ")";
            return false;
        }
    }

    Impl& st = *impl_;
    const int T_in = n_tokens;
    const float emb_scale = std::sqrt(static_cast<float>(kDModel));

    // 1. Token embedding lookup -> sc_xs [T_in, 512]
    st.sc_xs.resize(static_cast<size_t>(T_in) * kDModel);
    for (int t = 0; t < T_in; ++t) {
        const float* src = st.input_emb_w.data() + static_cast<size_t>(tokens[t]) * kDModel;
        float* dst = st.sc_xs.data() + static_cast<size_t>(t) * kDModel;
        std::memcpy(dst, src, static_cast<size_t>(kDModel) * sizeof(float));
    }

#if defined(STRATA_OMNI_CUDA)
    if (st.use_cuda && st.cuda) {
        if (!t2w_conformer_cuda_encode_chunk(st.cuda, st.sc_xs.data(), T_in, is_final,
                                             st.token_cache_len, st.mel_cache_len,
                                             mu_out, out_frames, err)) {
            st.cache_dirty = true;
            return false;
        }
        return true;
    }
#endif

    // 2. Embed: LayerNorm(Linear(xs, embed.out.0), embed.out.1, eps=1e-5) * sqrt(512)
    //    If is_final, right-pad 3 zero frames for pre_lookahead conv1.
    const int T_conv1_in = is_final ? (T_in + kPreLookaheadLen) : T_in;
    st.sc_x.resize(static_cast<size_t>(T_conv1_in) * kDModel);
    linear_cpu(st.sc_xs.data(), T_in, kDModel, kDModel,
               st.embed_lin_w.data(), st.embed_lin_b.data(), st.sc_x.data());
    layernorm_cpu(st.sc_x.data(), st.sc_x.data(), T_in, kDModel,
                  st.embed_ln_w.data(), st.embed_ln_b.data(), kEmbedNormEps);
    const size_t x_in_elems = static_cast<size_t>(T_in) * kDModel;
    for (size_t i = 0; i < x_in_elems; ++i) {
        st.sc_x[i] *= emb_scale;
    }
    if (is_final) {
        std::memset(st.sc_x.data() + x_in_elems, 0,
                    static_cast<size_t>(kPreLookaheadLen) * kDModel * sizeof(float));
    }

    // 3. Pre-Lookahead: conv1 (K=4) + LeakyReLU(0.01) -> concat(cnn_cache1 [2], y1) -> conv2 (K=3) + x[0..t1)
    const int t1 = T_conv1_in - kPreLookaheadLen;  // is_final ? T_in : (T_in - 3)
    st.sc_y1.resize(static_cast<size_t>(t1) * kDModel);
    conv1d_valid(st.pre_conv1, st.sc_x.data(), T_conv1_in, st.sc_y1.data());
    const size_t t1_elems = static_cast<size_t>(t1) * kDModel;
    for (size_t i = 0; i < t1_elems; ++i) {
        st.sc_y1[i] = leaky_relu_f32(st.sc_y1[i], kLeakyReluSlope);
    }

    const int y1_cat_len = kCnnCache1Frames + t1;
    st.sc_y1_cat.resize(static_cast<size_t>(y1_cat_len) * kDModel);
    const size_t c1_elems = static_cast<size_t>(kCnnCache1Frames) * kDModel;
    std::memcpy(st.sc_y1_cat.data(), st.cnn_cache1.data(), c1_elems * sizeof(float));
    std::memcpy(st.sc_y1_cat.data() + c1_elems, st.sc_y1.data(), t1_elems * sizeof(float));
    // Update cnn_cache1 to last 2 frames of y1_cat
    std::memcpy(st.cnn_cache1.data(), st.sc_y1_cat.data() + t1_elems, c1_elems * sizeof(float));

    st.sc_y2.resize(t1_elems);
    conv1d_valid(st.pre_conv2, st.sc_y1_cat.data(), y1_cat_len, st.sc_y2.data());
    for (size_t i = 0; i < t1_elems; ++i) {
        st.sc_y2[i] += st.sc_x[i];
    }

    // 4. 6 Token-Rate RelPos Conformer layers (encoders.0..5)
    const int L_tok = st.token_cache_len + t1;
    st.ensure_pe(L_tok);
    const float* pe_tok = st.pe_table.data() + static_cast<size_t>(st.pe_extent - L_tok) * kDModel;
    for (int l = 0; l < kNumEncLayers; ++l) {
        run_conformer_layer(st.enc_layers[static_cast<size_t>(l)],
                            st.sc_y2.data(), t1, st.token_cache_len, pe_tok,
                            st.k_cache[static_cast<size_t>(l)],
                            st.v_cache[static_cast<size_t>(l)],
                            st.layer_sc);
    }
    st.token_cache_len = L_tok;

    // 5. 2x Upsample1D: repeat 2x -> left-concat cnn_cache2 [4] -> conv (K=5)
    const int T2 = kUpFactor * t1;
    const int x_up_cat_len = kCnnCache2Frames + T2;
    const size_t c2_elems = static_cast<size_t>(kCnnCache2Frames) * kDModel;
    const size_t t2_elems = static_cast<size_t>(T2) * kDModel;
    st.sc_x_up_cat.resize(static_cast<size_t>(x_up_cat_len) * kDModel);
    std::memcpy(st.sc_x_up_cat.data(), st.cnn_cache2.data(), c2_elems * sizeof(float));
    float* up_dst = st.sc_x_up_cat.data() + c2_elems;
    for (int t = 0; t < t1; ++t) {
        const float* src = st.sc_y2.data() + static_cast<size_t>(t) * kDModel;
        std::memcpy(up_dst + static_cast<size_t>(2 * t) * kDModel, src,
                    static_cast<size_t>(kDModel) * sizeof(float));
        std::memcpy(up_dst + static_cast<size_t>(2 * t + 1) * kDModel, src,
                    static_cast<size_t>(kDModel) * sizeof(float));
    }
    // Update cnn_cache2 to last 4 frames of x_up_cat
    std::memcpy(st.cnn_cache2.data(), st.sc_x_up_cat.data() + t2_elems, c2_elems * sizeof(float));

    st.sc_x_up.resize(t2_elems);
    conv1d_valid(st.up_conv, st.sc_x_up_cat.data(), x_up_cat_len, st.sc_x_up.data());

    // 6. Up-Embed: LayerNorm(Linear(x_up, up_embed.out.0), up_embed.out.1, eps=1e-5) * sqrt(512)
    st.sc_x2.resize(t2_elems);
    linear_cpu(st.sc_x_up.data(), T2, kDModel, kDModel,
               st.up_embed_lin_w.data(), st.up_embed_lin_b.data(), st.sc_x2.data());
    layernorm_cpu(st.sc_x2.data(), st.sc_x2.data(), T2, kDModel,
                  st.up_embed_ln_w.data(), st.up_embed_ln_b.data(), kEmbedNormEps);
    for (size_t i = 0; i < t2_elems; ++i) {
        st.sc_x2[i] *= emb_scale;
    }

    // 7. 4 Mel-Rate RelPos Conformer layers (up_encoders.0..3)
    const int L_mel = st.mel_cache_len + T2;
    st.ensure_pe(L_mel);
    const float* pe_mel = st.pe_table.data() + static_cast<size_t>(st.pe_extent - L_mel) * kDModel;
    for (int l = 0; l < kNumUpEncLayers; ++l) {
        const size_t cache_idx = static_cast<size_t>(kNumEncLayers + l);
        run_conformer_layer(st.up_enc_layers[static_cast<size_t>(l)],
                            st.sc_x2.data(), T2, st.mel_cache_len, pe_mel,
                            st.k_cache[cache_idx],
                            st.v_cache[cache_idx],
                            st.layer_sc);
    }
    st.mel_cache_len = L_mel;

    // 8. After-Norm (eps=1e-5) + encoder_proj -> mu_out [T2, 80] (time-major)
    layernorm_cpu(st.sc_x2.data(), st.sc_x2.data(), T2, kDModel,
                  st.after_norm_w.data(), st.after_norm_b.data(), kEmbedNormEps);
    mu_out.resize(static_cast<size_t>(T2) * kMelDim);
    linear_cpu(st.sc_x2.data(), T2, kDModel, kMelDim,
               st.encoder_proj_w.data(), st.encoder_proj_b.data(), mu_out.data());
    out_frames = T2;

    // 9. O5 streaming attention cache trim
    st.maybe_trim_o5_cache();
    return true;
}

}  // namespace strata_omni
