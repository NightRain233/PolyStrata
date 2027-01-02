// terminal/tools/omni/t2w_hift.cpp - MiniCPM-o 5.5 O5 Causal HiFT 24 kHz neural vocoder.
//
// Zero-ggml C++17 implementation aligned with the O5 Causal HiFT streaming spec:
//   - Loads 246 FP32 tensors and 5 scalar metadata keys via ../vision/own/gguf_lite.h.
//   - Maintains bounded streaming state (<= 39 mel frames, <= 36 source frames, 9 FP32 phases,
//     std::mt19937 RNG) and processes fresh mel in <= 16-frame blocks.
//   - Uses Apple Accelerate (cblas_sgemm + vvsinf) on Apple platforms and a clean C++17 CPU
//     fallback elsewhere.
#include "t2w_hift.hpp"

#include "gguf_lite.h"
#include "t2w_hift_metal.hpp"

#if defined(STRATA_OMNI_CUDA)
#include "t2w_hift_cuda.hpp"
#endif

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace strata_omni {

namespace {

constexpr int kMelChannels = T2wHift::kMelChannels;  // 80
constexpr int kHop = T2wHift::kHop;                  // 480
constexpr int kSampleRate = T2wHift::kSampleRate;    // 24000
constexpr int kHarmonics = 9;

// Bounded streaming window constants.
constexpr int64_t kBlockFrames = 16;
constexpr int64_t kF0Left = 8;
constexpr int64_t kF0Right = 3;
constexpr int64_t kDecoderHistory = 31;
constexpr int64_t kDecoderRight = 5;
constexpr int64_t kMaxMelRetain = 39;
constexpr int64_t kMaxMelCap = kMaxMelRetain + kBlockFrames;        // 55
constexpr int64_t kMaxSourceRetain = 36;
constexpr int64_t kMaxSourceCap = kMaxSourceRetain + kBlockFrames;  // 52
constexpr int64_t kMaxF0Frames = kF0Left + kBlockFrames + kF0Right; // 27

// Model architecture constants.
constexpr int kF0Layers = 5;
constexpr int64_t kF0Channels = 512;
constexpr int kScaleCount = 3;
constexpr int kBranchesPerScale = 3;
constexpr int kResidualPairs = 3;
constexpr int64_t kMaxKernel = 128;

// 16-point STFT / ISTFT constants.
constexpr int kStftNfft = 16;
constexpr int kStftHop = 4;
constexpr int kStftFreqs = 9;
constexpr int kStftPad = 8;
constexpr int kSpecChannels = 2 * kStftFreqs;  // 18

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kSnakeEps = 1e-9f;
constexpr float kPostLreluSlope = 0.01f;

inline int residual_dilation(int pair_idx) {
    return 2 * pair_idx + 1;
}

struct Conv1dWeights {
    int64_t k = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    // Stored as GGML [K, Cin, Cout] -> flat [Cout, Cin, K] row-major,
    // which is already [Cout, Cin * K] for direct GEMM.
    std::vector<float> weight;
    std::vector<float> bias;
};

struct ResBlockWeights {
    std::array<std::vector<float>, kResidualPairs> alpha1;
    std::array<Conv1dWeights, kResidualPairs> conv1;
    std::array<std::vector<float>, kResidualPairs> alpha2;
    std::array<Conv1dWeights, kResidualPairs> conv2;
};

using ResidualHistory = HiftResidualHistory;

struct DecoderScale {
    int rate = 0;
    int stride = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    Conv1dWeights up;
    Conv1dWeights source_down;
    ResBlockWeights source_resblock;
    std::array<ResBlockWeights, kBranchesPerScale> resblocks;
    ResidualHistory source_hist{};
    std::array<ResidualHistory, kBranchesPerScale> branch_hist{};
    int64_t longest = 0;
    int64_t up_left = 0;
};

struct Stft16Tables {
    std::array<float, kStftNfft> window{};
    std::array<float, kStftNfft> window_sq{};
    std::array<float, kStftNfft> nyq_sign{};
    std::array<std::array<float, kStftNfft>, kStftFreqs> dft_cos{};
    std::array<std::array<float, kStftNfft>, kStftFreqs> dft_sin{};
    // Row-major [18, 16]: rows 0..8 = +dft_cos, rows 9..17 = -dft_sin.
    std::array<float, kSpecChannels * kStftNfft> stft_mat{};

    Stft16Tables() {
        for (int n = 0; n < kStftNfft; ++n) {
            const float w =
                0.5f - 0.5f * std::cos(2.0f * kPiF * static_cast<float>(n) / static_cast<float>(kStftNfft));
            window[static_cast<size_t>(n)] = w;
            window_sq[static_cast<size_t>(n)] = w * w;
            nyq_sign[static_cast<size_t>(n)] = std::cos(kPiF * static_cast<float>(n));
        }
        for (int k = 0; k < kStftFreqs; ++k) {
            for (int n = 0; n < kStftNfft; ++n) {
                const float ang = (2.0f * kPiF / static_cast<float>(kStftNfft)) *
                                  static_cast<float>(k) * static_cast<float>(n);
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                dft_cos[static_cast<size_t>(k)][static_cast<size_t>(n)] = c;
                dft_sin[static_cast<size_t>(k)][static_cast<size_t>(n)] = s;
                stft_mat[static_cast<size_t>(k) * kStftNfft + static_cast<size_t>(n)] = c;
                stft_mat[static_cast<size_t>(kStftFreqs + k) * kStftNfft + static_cast<size_t>(n)] = -s;
            }
        }
    }
};

const Stft16Tables& stft16_tables() {
    static const Stft16Tables tables;
    return tables;
}

// Row-major GEMM: C[M, N] = A[M, K] @ B[K, N] with explicit leading dimensions.
bool sgemm_nn(int64_t M, int64_t N, int64_t K,
              const float* A, int64_t lda,
              const float* B, int64_t ldb,
              float* C, int64_t ldc,
              std::string& err) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    if (lda < K || ldb < N || ldc < N ||
        M > INT_MAX || N > INT_MAX || K > INT_MAX ||
        lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX) {
        err = "T2wHift: GEMM dimension out of range";
        return false;
    }
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                1.0f, A, static_cast<int>(lda), B, static_cast<int>(ldb),
                0.0f, C, static_cast<int>(ldc));
#else
    for (int64_t m = 0; m < M; ++m) {
        const float* arow = A + static_cast<size_t>(m) * static_cast<size_t>(lda);
        float* crow = C + static_cast<size_t>(m) * static_cast<size_t>(ldc);
        std::memset(crow, 0, static_cast<size_t>(N) * sizeof(float));
        for (int64_t k = 0; k < K; ++k) {
            const float av = arow[k];
            const float* brow = B + static_cast<size_t>(k) * static_cast<size_t>(ldb);
            for (int64_t n = 0; n < N; ++n) {
                crow[n] += av * brow[n];
            }
        }
    }
#endif
    return true;
}

bool load_meta_f32(const strata_vit::Gguf& gg, const std::string& key, float& out,
                   bool require_nonneg, bool require_pos, std::string& err) {
    float v = 0.0f;
    if (!gg.get_f32(key, v)) {
        err = "T2wHift: missing or invalid GGUF metadata key: " + key;
        return false;
    }
    if (!std::isfinite(v) || (require_nonneg && v < 0.0f) || (require_pos && v <= 0.0f)) {
        err = "T2wHift: out-of-range GGUF metadata value for key: " + key;
        return false;
    }
    out = v;
    return true;
}

bool load_vec_f32(const strata_vit::Gguf& gg, const std::string& name, int64_t expected_len,
                  std::vector<float>& out, std::string& err) {
    const strata_vit::GgufTensorInfo* ti = gg.tensor(name);
    if (!ti) {
        err = "T2wHift: missing tensor: " + name;
        return false;
    }
    if (ti->type != strata_vit::GT_F32) {
        err = "T2wHift: tensor " + name + " must be FP32";
        return false;
    }
    if (ti->ne.empty() || ti->ne[0] != expected_len || ti->nelem() != expected_len) {
        err = "T2wHift: unexpected shape for tensor: " + name;
        return false;
    }
    if (ti->nbytes != static_cast<uint64_t>(expected_len) * sizeof(float)) {
        err = "T2wHift: unexpected byte size for tensor: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(expected_len));
    if (!gg.read_f32(*ti, out.data(), err)) {
        err = "T2wHift: failed reading tensor " + name + ": " + err;
        return false;
    }
    return true;
}

bool load_conv1d(const strata_vit::Gguf& gg, const std::string& prefix,
                 int64_t expected_k, int64_t expected_cin, int64_t expected_cout,
                 Conv1dWeights& out, std::string& err) {
    const std::string w_name = prefix + ".weight";
    const std::string b_name = prefix + ".bias";
    const strata_vit::GgufTensorInfo* wi = gg.tensor(w_name);
    if (!wi) {
        err = "T2wHift: missing tensor: " + w_name;
        return false;
    }
    if (wi->type != strata_vit::GT_F32) {
        err = "T2wHift: tensor " + w_name + " must be FP32";
        return false;
    }
    const bool valid_nd = (wi->ne.size() == 3) || (wi->ne.size() == 4 && wi->ne[3] == 1);
    if (!valid_nd) {
        err = "T2wHift: unexpected rank for tensor: " + w_name;
        return false;
    }
    const int64_t k = wi->ne[0];
    const int64_t c_in = wi->ne[1];
    const int64_t c_out = wi->ne[2];
    if (k < 1 || k > kMaxKernel || (expected_k > 0 && k != expected_k) ||
        c_in != expected_cin || c_out != expected_cout) {
        err = "T2wHift: unexpected shape for tensor: " + w_name;
        return false;
    }
    const int64_t nelem = k * c_in * c_out;
    if (nelem <= 0 || wi->nelem() != nelem ||
        wi->nbytes != static_cast<uint64_t>(nelem) * sizeof(float)) {
        err = "T2wHift: unexpected byte size for tensor: " + w_name;
        return false;
    }
    out.k = k;
    out.c_in = c_in;
    out.c_out = c_out;
    out.weight.resize(static_cast<size_t>(nelem));
    if (!gg.read_f32(*wi, out.weight.data(), err)) {
        err = "T2wHift: failed reading tensor " + w_name + ": " + err;
        return false;
    }
    if (!load_vec_f32(gg, b_name, c_out, out.bias, err)) {
        return false;
    }
    return true;
}

bool load_resblock(const strata_vit::Gguf& gg, const std::string& prefix, int64_t channels,
                   ResBlockWeights& out, ResidualHistory& hist, std::string& err) {
    hist = ResidualHistory{};
    for (int p = 0; p < kResidualPairs; ++p) {
        const std::string idx = std::to_string(p);
        if (!load_vec_f32(gg, prefix + ".activations1." + idx + ".alpha", channels,
                          out.alpha1[static_cast<size_t>(p)], err)) {
            return false;
        }
        if (!load_conv1d(gg, prefix + ".convs1." + idx, 0, channels, channels,
                         out.conv1[static_cast<size_t>(p)], err)) {
            return false;
        }
        if (!load_vec_f32(gg, prefix + ".activations2." + idx + ".alpha", channels,
                          out.alpha2[static_cast<size_t>(p)], err)) {
            return false;
        }
        if (!load_conv1d(gg, prefix + ".convs2." + idx, 0, channels, channels,
                         out.conv2[static_cast<size_t>(p)], err)) {
            return false;
        }
        hist.first[static_cast<size_t>(p)] =
            (out.conv1[static_cast<size_t>(p)].k - 1) * static_cast<int64_t>(residual_dilation(p));
        hist.second[static_cast<size_t>(p)] = out.conv2[static_cast<size_t>(p)].k - 1;
        hist.total += hist.first[static_cast<size_t>(p)] + hist.second[static_cast<size_t>(p)];
    }
    return true;
}

void apply_leaky_relu(float* x, size_t n, float slope) {
    for (size_t i = 0; i < n; ++i) {
        if (x[i] < 0.0f) {
            x[i] *= slope;
        }
    }
}

void apply_snake(const float* x, int64_t x_stride, const float* alpha,
                 int64_t C, int64_t T, float* y, std::vector<float>& scratch) {
    if (C <= 0 || T <= 0) return;
#if defined(__APPLE__)
    const size_t need = static_cast<size_t>(T) * 2u;
    if (scratch.size() < need) {
        scratch.resize(need);
    }
    float* xa = scratch.data();
    float* sv = xa + static_cast<size_t>(T);
    for (int64_t c = 0; c < C; ++c) {
        const float a = alpha[c];
        const float denom = a + kSnakeEps;
        const float* xr = x + static_cast<size_t>(c) * static_cast<size_t>(x_stride);
        float* yr = y + static_cast<size_t>(c) * static_cast<size_t>(T);
        for (int64_t t = 0; t < T; ++t) {
            xa[t] = xr[t] * a;
        }
        int64_t rem = T;
        int64_t off = 0;
        while (rem > 0) {
            const int chunk = static_cast<int>(std::min<int64_t>(rem, INT_MAX));
            vvsinf(sv + off, xa + off, &chunk);
            off += chunk;
            rem -= chunk;
        }
        for (int64_t t = 0; t < T; ++t) {
            const float s = sv[t];
            yr[t] = xr[t] + (s * s) / denom;
        }
    }
#else
    (void) scratch;
    for (int64_t c = 0; c < C; ++c) {
        const float a = alpha[c];
        const float denom = a + kSnakeEps;
        const float* xr = x + static_cast<size_t>(c) * static_cast<size_t>(x_stride);
        float* yr = y + static_cast<size_t>(c) * static_cast<size_t>(T);
        for (int64_t t = 0; t < T; ++t) {
            const float s = std::sin(xr[t] * a);
            yr[t] = xr[t] + (s * s) / denom;
        }
    }
#endif
}

void upsample_nearest(const float* x, int64_t C, int64_t T, int rate, std::vector<float>& y) {
    const int64_t T_out = T * static_cast<int64_t>(rate);
    y.resize(static_cast<size_t>(C) * static_cast<size_t>(T_out));
    for (int64_t c = 0; c < C; ++c) {
        const float* xr = x + static_cast<size_t>(c) * static_cast<size_t>(T);
        float* yr = y.data() + static_cast<size_t>(c) * static_cast<size_t>(T_out);
        for (int64_t t = 0; t < T; ++t) {
            const float v = xr[t];
            float* dst = yr + static_cast<size_t>(t) * static_cast<size_t>(rate);
            for (int r = 0; r < rate; ++r) {
                dst[r] = v;
            }
        }
    }
}

bool pad_reflect_left1(const float* x, int64_t C, int64_t T, std::vector<float>& y, std::string& err) {
    if (T < 2) {
        err = "T2wHift: reflect pad left-1 requires T >= 2";
        return false;
    }
    const int64_t T_out = T + 1;
    y.resize(static_cast<size_t>(C) * static_cast<size_t>(T_out));
    for (int64_t c = 0; c < C; ++c) {
        const float* xr = x + static_cast<size_t>(c) * static_cast<size_t>(T);
        float* yr = y.data() + static_cast<size_t>(c) * static_cast<size_t>(T_out);
        yr[0] = xr[1];
        std::memcpy(yr + 1, xr, static_cast<size_t>(T) * sizeof(float));
    }
    return true;
}

}  // namespace

struct T2wHift::Impl {
    // Metadata scalars from causal_hift.* GGUF KV entries.
    float sine_amp = 0.1f;
    float noise_std = 0.003f;
    float voiced_threshold = 10.0f;
    float slope = 0.1f;
    float audio_limit = 0.99f;

    // F0 predictor weights.
    std::array<Conv1dWeights, kF0Layers> f0_condnet;
    std::vector<float> f0_cls_weight;  // [512]
    float f0_cls_bias = 0.0f;

    // NSF source weights.
    std::array<float, kHarmonics> source_weight{};
    float source_bias = 0.0f;

    // Causal HiFT decoder weights & receptive-field history.
    Conv1dWeights conv_pre;
    std::array<DecoderScale, kScaleCount> scales;
    Conv1dWeights conv_post;
    int64_t post_history = 0;
    std::unique_ptr<T2wHiftMetalDecoder> metal_dec;
#if defined(STRATA_OMNI_CUDA)
    std::unique_ptr<T2wHiftCudaDecoder> cuda_dec;
#endif

    // Bounded streaming state.
    std::vector<float> mel_buf;     // [80, kMaxMelCap], channel-major with stride kMaxMelCap
    std::vector<float> source_buf;  // [kMaxSourceCap * kHop]
    std::array<float, kHarmonics> phase{};
    int64_t mel_frames = 0;
    int64_t source_frames = 0;
    int64_t mel_offset = 0;
    int64_t source_offset = 0;
    int64_t source_end = 0;
    int64_t speech_offset = 0;
    bool finalized = false;
    std::mt19937 rng{42};

    // Reusable scratch workspaces.
    std::vector<float> im2col_buf;
    std::vector<float> snake_buf;
    std::vector<float> stft_pad_buf;
    std::vector<float> stft_frames_buf;
    std::vector<float> spectrum_buf;
    std::vector<float> istft_y_buf;
    std::vector<float> istft_w_buf;
    std::vector<float> f0_buf;

    Impl()
        : mel_buf(static_cast<size_t>(kMelChannels) * static_cast<size_t>(kMaxMelCap), 0.0f),
          source_buf(static_cast<size_t>(kMaxSourceCap) * static_cast<size_t>(kHop), 0.0f) {
        scales[0].rate = 8;
        scales[0].stride = 15;
        scales[0].c_in = 512;
        scales[0].c_out = 256;

        scales[1].rate = 5;
        scales[1].stride = 3;
        scales[1].c_in = 256;
        scales[1].c_out = 128;

        scales[2].rate = 3;
        scales[2].stride = 1;
        scales[2].c_in = 128;
        scales[2].c_out = 64;
    }

    void reset(uint32_t seed) {
        std::fill(mel_buf.begin(), mel_buf.end(), 0.0f);
        std::fill(source_buf.begin(), source_buf.end(), 0.0f);
        phase.fill(0.0f);
        mel_frames = 0;
        source_frames = 0;
        mel_offset = 0;
        source_offset = 0;
        source_end = 0;
        speech_offset = 0;
        finalized = false;
        rng.seed(seed);
    }

    void build_decoder_weights_view(HiftDecoderWeightsView& view) const {
        auto make_conv_view = [](const Conv1dWeights& cw) -> HiftConv1dView {
            return HiftConv1dView{cw.k, cw.c_in, cw.c_out, cw.weight.data(), cw.bias.data()};
        };
        auto make_rb_view = [&](const ResBlockWeights& rb) -> HiftResBlockView {
            HiftResBlockView rv;
            for (int p = 0; p < kResidualPairs; ++p) {
                const size_t pi = static_cast<size_t>(p);
                rv.alpha1[pi] = rb.alpha1[pi].data();
                rv.conv1[pi] = make_conv_view(rb.conv1[pi]);
                rv.alpha2[pi] = rb.alpha2[pi].data();
                rv.conv2[pi] = make_conv_view(rb.conv2[pi]);
            }
            return rv;
        };

        view.lrelu_slope = slope;
        view.post_lrelu_slope = kPostLreluSlope;
        view.conv_pre = make_conv_view(conv_pre);
        for (int i = 0; i < kScaleCount; ++i) {
            const size_t si = static_cast<size_t>(i);
            const auto& sc = scales[si];
            auto& sv = view.scales[si];
            sv.rate = sc.rate;
            sv.stride = sc.stride;
            sv.c_in = sc.c_in;
            sv.c_out = sc.c_out;
            sv.up = make_conv_view(sc.up);
            sv.source_down = make_conv_view(sc.source_down);
            sv.source_resblock = make_rb_view(sc.source_resblock);
            sv.source_hist = sc.source_hist;
            for (int j = 0; j < kBranchesPerScale; ++j) {
                const size_t bi = static_cast<size_t>(j);
                sv.resblocks[bi] = make_rb_view(sc.resblocks[bi]);
                sv.branch_hist[bi] = sc.branch_hist[bi];
            }
        }
        view.conv_post = make_conv_view(conv_post);
    }

    void release_cpu_decoder_weights(bool release_f0 = false) {
        auto free_conv = [](Conv1dWeights& cw) {
            std::vector<float>().swap(cw.weight);
            std::vector<float>().swap(cw.bias);
        };
        auto free_rb = [&](ResBlockWeights& rb) {
            for (int p = 0; p < kResidualPairs; ++p) {
                const size_t pi = static_cast<size_t>(p);
                std::vector<float>().swap(rb.alpha1[pi]);
                free_conv(rb.conv1[pi]);
                std::vector<float>().swap(rb.alpha2[pi]);
                free_conv(rb.conv2[pi]);
            }
        };
        if (release_f0) {
            for (auto& cw : f0_condnet) free_conv(cw);
            std::vector<float>().swap(f0_cls_weight);
        }
        free_conv(conv_pre);
        for (auto& sc : scales) {
            free_conv(sc.up);
            free_conv(sc.source_down);
            free_rb(sc.source_resblock);
            for (auto& rb : sc.resblocks) {
                free_rb(rb);
            }
        }
        free_conv(conv_post);
    }

    bool init_metal_decoder(std::string& err) {
        HiftDecoderWeightsView view;
        build_decoder_weights_view(view);
        auto mdec = std::make_unique<T2wHiftMetalDecoder>();
        if (!mdec->init(view, err)) {
            return false;
        }
        metal_dec = std::move(mdec);
        // Release CPU decoder weights now that GPU buffers own them (keep all shape/history metadata).
        release_cpu_decoder_weights(/*release_f0=*/false);
        return true;
    }

#if defined(STRATA_OMNI_CUDA)
    bool init_cuda_decoder(std::string& err) {
        HiftF0WeightsView f0_view;
        for (int i = 0; i < kF0Layers; ++i) {
            const auto& cw = f0_condnet[static_cast<size_t>(i)];
            f0_view.condnet[static_cast<size_t>(i)] =
                HiftConv1dView{cw.k, cw.c_in, cw.c_out, cw.weight.data(), cw.bias.data()};
        }
        f0_view.cls_weight = f0_cls_weight.data();
        f0_view.cls_channels = static_cast<int64_t>(f0_cls_weight.size());
        f0_view.cls_bias = f0_cls_bias;

        HiftDecoderWeightsView dec_view;
        build_decoder_weights_view(dec_view);
        auto cdec = std::make_unique<T2wHiftCudaDecoder>();
        if (!cdec->init(f0_view, dec_view, err)) {
            return false;
        }
        cuda_dec = std::move(cdec);
        release_cpu_decoder_weights(/*release_f0=*/true);
        return true;
    }
#endif

    bool load_from_gguf(const std::string& path, bool use_metal, bool use_cuda, std::string& err) {
#if !defined(STRATA_OMNI_CUDA)
        if (use_cuda) {
            err = "T2wHift: CUDA backend is not built (enable STRATA_OMNI_CUDA)";
            return false;
        }
#endif
        if (use_metal && use_cuda) {
            err = "T2wHift: cannot enable Metal and CUDA simultaneously";
            return false;
        }
        strata_vit::Gguf gg;
        if (!gg.open(path, err)) {
            err = "T2wHift: " + err;
            return false;
        }
        if (!load_meta_f32(gg, "causal_hift.nsf_alpha", sine_amp, true, false, err) ||
            !load_meta_f32(gg, "causal_hift.nsf_sigma", noise_std, true, false, err) ||
            !load_meta_f32(gg, "causal_hift.nsf_voiced_threshold", voiced_threshold, false, false, err) ||
            !load_meta_f32(gg, "causal_hift.lrelu_slope", slope, false, false, err) ||
            !load_meta_f32(gg, "causal_hift.audio_limit", audio_limit, false, true, err)) {
            return false;
        }

        // F0 predictor.
        for (int i = 0; i < kF0Layers; ++i) {
            const std::string prefix = "f0_predictor.condnet." + std::to_string(i * 2);
            const int64_t exp_k = (i == 0) ? 4 : 3;
            const int64_t exp_cin = (i == 0) ? kMelChannels : kF0Channels;
            if (!load_conv1d(gg, prefix, exp_k, exp_cin, kF0Channels,
                             f0_condnet[static_cast<size_t>(i)], err)) {
                return false;
            }
        }
        std::vector<float> scalar_buf;
        if (!load_vec_f32(gg, "f0_predictor.classifier.weight", kF0Channels, f0_cls_weight, err) ||
            !load_vec_f32(gg, "f0_predictor.classifier.bias", 1, scalar_buf, err)) {
            return false;
        }
        f0_cls_bias = scalar_buf[0];

        // NSF harmonic source linear projection.
        std::vector<float> src_w;
        if (!load_vec_f32(gg, "m_source.l_linear.weight", kHarmonics, src_w, err) ||
            !load_vec_f32(gg, "m_source.l_linear.bias", 1, scalar_buf, err)) {
            return false;
        }
        for (int h = 0; h < kHarmonics; ++h) {
            source_weight[static_cast<size_t>(h)] = src_w[static_cast<size_t>(h)];
        }
        source_bias = scalar_buf[0];

        // Decoder pre-conv.
        if (!load_conv1d(gg, "conv_pre", 5, kMelChannels, kF0Channels, conv_pre, err)) {
            return false;
        }

        // Decoder 3 upsampling stages + source downsamplers/resblocks + 9 MRF resblocks.
        for (int i = 0; i < kScaleCount; ++i) {
            auto& sc = scales[static_cast<size_t>(i)];
            const std::string stage = std::to_string(i);
            if (!load_conv1d(gg, "ups." + stage, 0, sc.c_in, sc.c_out, sc.up, err)) {
                return false;
            }
            const int64_t exp_sd_k = (sc.stride > 1) ? static_cast<int64_t>(2 * sc.stride) : 1;
            if (!load_conv1d(gg, "source_downs." + stage, exp_sd_k, kSpecChannels, sc.c_out,
                             sc.source_down, err)) {
                return false;
            }
            if (!load_resblock(gg, "source_resblocks." + stage, sc.c_out,
                               sc.source_resblock, sc.source_hist, err)) {
                return false;
            }
            sc.up_left = (sc.up.k - 1) + (i + 1 == kScaleCount ? 1 : 0);
            sc.longest = 0;
            for (int j = 0; j < kBranchesPerScale; ++j) {
                const std::string blk = std::to_string(i * kBranchesPerScale + j);
                if (!load_resblock(gg, "resblocks." + blk, sc.c_out,
                                   sc.resblocks[static_cast<size_t>(j)],
                                   sc.branch_hist[static_cast<size_t>(j)], err)) {
                    return false;
                }
                sc.longest = std::max(sc.longest, sc.branch_hist[static_cast<size_t>(j)].total);
            }
        }

        // Decoder post-conv.
        if (!load_conv1d(gg, "conv_post", 0, scales.back().c_out, kSpecChannels, conv_post, err)) {
            return false;
        }
        post_history = (kStftNfft + kStftHop - 1) / kStftHop + (conv_post.k - 1);
        if (use_metal) {
            if (!init_metal_decoder(err)) {
                return false;
            }
        }
#if defined(STRATA_OMNI_CUDA)
        if (use_cuda) {
            if (!init_cuda_decoder(err)) {
                return false;
            }
        }
#endif
        reset(42);
        return true;
    }

    // Channel-major Conv1d: x is [c_in, T_in] with row stride x_stride, y is [c_out, T_out].
    bool run_conv1d(const float* x, int64_t T_in, int64_t x_stride,
                    const Conv1dWeights& w, int stride, int dilation,
                    int64_t pad_left, int64_t pad_right,
                    std::vector<float>& y, int64_t& T_out, std::string& err) {
        if (T_in <= 0 || x_stride < T_in || stride <= 0 || dilation <= 0 ||
            pad_left < 0 || pad_right < 0) {
            err = "T2wHift: invalid conv1d parameters";
            return false;
        }
        const int64_t eff_k = (w.k - 1) * static_cast<int64_t>(dilation) + 1;
        const int64_t T_pad = T_in + pad_left + pad_right;
        if (T_pad < eff_k) {
            err = "T2wHift: conv1d input shorter than effective kernel";
            return false;
        }
        T_out = (T_pad - eff_k) / static_cast<int64_t>(stride) + 1;
        if (T_out <= 0) {
            err = "T2wHift: conv1d produced empty output";
            return false;
        }

        y.resize(static_cast<size_t>(w.c_out) * static_cast<size_t>(T_out));
        const int64_t k_gemm = w.c_in * w.k;

        if (w.k == 1 && stride == 1 && pad_left == 0 && pad_right == 0) {
            if (!sgemm_nn(w.c_out, T_out, w.c_in,
                          w.weight.data(), w.c_in,
                          x, x_stride,
                          y.data(), T_out, err)) {
                return false;
            }
        } else {
            const size_t col_elems = static_cast<size_t>(k_gemm) * static_cast<size_t>(T_out);
            if (im2col_buf.size() < col_elems) {
                im2col_buf.resize(col_elems);
            }
            float* col = im2col_buf.data();
            if (stride == 1) {
                for (int64_t ic = 0; ic < w.c_in; ++ic) {
                    const float* src = x + static_cast<size_t>(ic) * static_cast<size_t>(x_stride);
                    for (int64_t kk = 0; kk < w.k; ++kk) {
                        float* dst =
                            col + static_cast<size_t>(ic * w.k + kk) * static_cast<size_t>(T_out);
                        const int64_t shift = pad_left - kk * static_cast<int64_t>(dilation);
                        const int64_t lead = std::clamp<int64_t>(shift, 0, T_out);
                        if (lead > 0) {
                            std::memset(dst, 0, static_cast<size_t>(lead) * sizeof(float));
                        }
                        const int64_t copy_end = std::clamp<int64_t>(shift + T_in, lead, T_out);
                        const int64_t copy_len = copy_end - lead;
                        if (copy_len > 0) {
                            std::memcpy(dst + lead, src + (lead - shift),
                                        static_cast<size_t>(copy_len) * sizeof(float));
                        }
                        const int64_t trail = T_out - copy_end;
                        if (trail > 0) {
                            std::memset(dst + copy_end, 0, static_cast<size_t>(trail) * sizeof(float));
                        }
                    }
                }
            } else {
                for (int64_t ic = 0; ic < w.c_in; ++ic) {
                    const float* src = x + static_cast<size_t>(ic) * static_cast<size_t>(x_stride);
                    for (int64_t kk = 0; kk < w.k; ++kk) {
                        float* dst =
                            col + static_cast<size_t>(ic * w.k + kk) * static_cast<size_t>(T_out);
                        const int64_t k_off = kk * static_cast<int64_t>(dilation) - pad_left;
                        for (int64_t t = 0; t < T_out; ++t) {
                            const int64_t ti = t * static_cast<int64_t>(stride) + k_off;
                            dst[t] = (ti >= 0 && ti < T_in) ? src[ti] : 0.0f;
                        }
                    }
                }
            }
            if (!sgemm_nn(w.c_out, T_out, k_gemm,
                          w.weight.data(), k_gemm,
                          col, T_out,
                          y.data(), T_out, err)) {
                return false;
            }
        }

        for (int64_t oc = 0; oc < w.c_out; ++oc) {
            const float bv = w.bias[static_cast<size_t>(oc)];
            float* row = y.data() + static_cast<size_t>(oc) * static_cast<size_t>(T_out);
            for (int64_t t = 0; t < T_out; ++t) {
                row[t] += bv;
            }
        }
        return true;
    }

    // Residual block with exact backward receptive-field slicing matching causal-vocoder.cpp.
    bool run_residual(const float* x_in, int64_t C, int64_t T_in,
                      const ResBlockWeights& rb, const ResidualHistory& hist,
                      int64_t skip, std::vector<float>& y_out, int64_t& T_out,
                      std::string& err) {
        if (skip < 0 || skip >= T_in) {
            err = "T2wHift: residual skip out of range";
            return false;
        }
        std::array<int64_t, kResidualPairs + 1> start{};
        std::array<int64_t, kResidualPairs> middle{};
        start.back() = skip;
        for (int p = kResidualPairs - 1; p >= 0; --p) {
            middle[static_cast<size_t>(p)] =
                std::max<int64_t>(0, start[static_cast<size_t>(p + 1)] - hist.second[static_cast<size_t>(p)]);
            start[static_cast<size_t>(p)] =
                std::max<int64_t>(0, middle[static_cast<size_t>(p)] - hist.first[static_cast<size_t>(p)]);
        }

        // First pair can read directly from x_in + start[0] with row stride T_in.
        std::vector<float> cur;
        const float* cur_ptr = x_in + start.front();
        int64_t cur_t = T_in - start.front();
        int64_t cur_stride = T_in;

        std::vector<float> act;
        std::vector<float> h;
        for (int p = 0; p < kResidualPairs; ++p) {
            const size_t idx = static_cast<size_t>(p);
            act.resize(static_cast<size_t>(C) * static_cast<size_t>(cur_t));
            apply_snake(cur_ptr, cur_stride, rb.alpha1[idx].data(), C, cur_t, act.data(), snake_buf);

            const int64_t left1 = hist.first[idx] - (middle[idx] - start[idx]);
            int64_t h_t = 0;
            if (!run_conv1d(act.data(), cur_t, cur_t, rb.conv1[idx],
                            1, residual_dilation(p), left1, 0, h, h_t, err)) {
                return false;
            }

            act.resize(static_cast<size_t>(C) * static_cast<size_t>(h_t));
            apply_snake(h.data(), h_t, rb.alpha2[idx].data(), C, h_t, act.data(), snake_buf);

            const int64_t left2 = hist.second[idx] - (start[idx + 1] - middle[idx]);
            int64_t next_t = 0;
            if (!run_conv1d(act.data(), h_t, h_t, rb.conv2[idx],
                            1, 1, left2, 0, h, next_t, err)) {
                return false;
            }

            const int64_t res_shift = start[idx + 1] - start[idx];
            if (cur_t - res_shift != next_t) {
                err = "T2wHift: residual addition length mismatch";
                return false;
            }
            for (int64_t c = 0; c < C; ++c) {
                const float* xr = cur_ptr + static_cast<size_t>(c) * static_cast<size_t>(cur_stride) + res_shift;
                float* hr = h.data() + static_cast<size_t>(c) * static_cast<size_t>(next_t);
                for (int64_t t = 0; t < next_t; ++t) {
                    hr[t] += xr[t];
                }
            }
            cur.swap(h);
            cur_ptr = cur.data();
            cur_t = next_t;
            cur_stride = next_t;
        }

        y_out.swap(cur);
        T_out = cur_t;
        return true;
    }

    bool run_f0(const float* mel_ct, int64_t frames, int64_t mel_stride,
                bool final, int64_t skip_f0, std::vector<float>& f0_out, std::string& err) {
        if (frames <= 0) {
            err = "T2wHift: empty F0 mel input";
            return false;
        }
#if defined(STRATA_OMNI_CUDA)
        if (cuda_dec) {
            return cuda_dec->run_f0(mel_ct, frames, mel_stride, final, skip_f0, f0_out, err);
        }
#endif
        const float* cur_ptr = mel_ct;
        int64_t cur_t = frames;
        int64_t cur_stride = mel_stride;
        std::vector<float> cur;
        std::vector<float> next;

        for (int layer = 0; layer < kF0Layers; ++layer) {
            const Conv1dWeights& conv = f0_condnet[static_cast<size_t>(layer)];
            const int64_t left = (layer == 0) ? 0 : (conv.k - 1);
            const int64_t remaining_left = static_cast<int64_t>(kF0Layers - 1 - layer) * left;
            const int64_t discard = std::clamp<int64_t>(skip_f0 - remaining_left, 0, left);
            const int64_t pad_left = left - discard;
            const int64_t pad_right = (layer == 0 && final) ? 3 : 0;

            int64_t next_t = 0;
            if (!run_conv1d(cur_ptr, cur_t, cur_stride, conv, 1, 1, pad_left, pad_right,
                            next, next_t, err)) {
                return false;
            }
            for (float& v : next) {
                if (v <= 0.0f) {
                    v = std::exp(v) - 1.0f;
                }
            }
            cur.swap(next);
            cur_ptr = cur.data();
            cur_t = next_t;
            cur_stride = next_t;
        }

        f0_out.assign(static_cast<size_t>(cur_t), 0.0f);
        for (int64_t c = 0; c < kF0Channels; ++c) {
            const float wc = f0_cls_weight[static_cast<size_t>(c)];
            const float* row = cur.data() + static_cast<size_t>(c) * static_cast<size_t>(cur_t);
            for (int64_t t = 0; t < cur_t; ++t) {
                f0_out[static_cast<size_t>(t)] += row[t] * wc;
            }
        }
        for (int64_t t = 0; t < cur_t; ++t) {
            f0_out[static_cast<size_t>(t)] = std::fabs(f0_out[static_cast<size_t>(t)] + f0_cls_bias);
        }
        return true;
    }

    // Generates 9-harmonic sine + voiced/unvoiced noise excitation for 1 <= count <= 16 frames.
    void run_source_block(const float* f0, int64_t count,
                          std::array<float, kHarmonics>& cur_phase,
                          std::mt19937& cur_rng,
                          float* source_out) const {
        // Precompute per-frame sine harmonics [count][9] and update phase to last frame.
        float sine_vals[kBlockFrames][kHarmonics];
        std::array<float, kHarmonics> next_phase = cur_phase;
        for (int h = 0; h < kHarmonics; ++h) {
            const float harm = static_cast<float>(h + 1);
            const float ph0 = cur_phase[static_cast<size_t>(h)];
            float cum = 0.0f;
            for (int64_t t = 0; t < count; ++t) {
                float inc = (f0[t] * harm) * (1.0f / static_cast<float>(kSampleRate));
                inc -= std::floor(inc);
                cum += inc;
                const float cyc = cum * static_cast<float>(kHop) + ph0;
                const float frac = cyc - std::floor(cyc);
                sine_vals[t][h] = std::sin(frac * (2.0f * kPiF));
                if (t == count - 1) {
                    next_phase[static_cast<size_t>(h)] = frac;
                }
            }
        }
        cur_phase = next_phase;

        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float unvoiced_amp = sine_amp / 3.0f;
        for (int64_t t = 0; t < count; ++t) {
            const bool voiced = (f0[t] - voiced_threshold) > 0.0f;
            const float amp = voiced ? noise_std : unvoiced_amp;
            float base_harm[kHarmonics];
            for (int h = 0; h < kHarmonics; ++h) {
                base_harm[h] = voiced ? (sine_vals[t][h] * sine_amp) : 0.0f;
            }
            float* dst = source_out + static_cast<size_t>(t) * static_cast<size_t>(kHop);
            for (int sub = 0; sub < kHop; ++sub) {
                float sum = 0.0f;
                for (int h = 0; h < kHarmonics; ++h) {
                    const float n_sh = uniform(cur_rng);
                    const float exc = base_harm[h] + n_sh * amp;
                    sum += exc * source_weight[static_cast<size_t>(h)];
                }
                dst[sub] = std::tanh(sum + source_bias);
            }
        }
    }

    bool run_stft16(const float* source, int64_t n_samples, bool final,
                    int64_t& T_spec, std::string& err) {
        if (n_samples <= kStftPad) {
            err = "T2wHift: STFT input too short for reflect padding";
            return false;
        }
        const int64_t T_stft = n_samples / kStftHop + 1;
        T_spec = final ? T_stft : (T_stft - kHop);
        if (T_spec <= 0) {
            err = "T2wHift: STFT produced empty spectrum";
            return false;
        }

        const int64_t pad_len = n_samples + 2 * kStftPad;
        if (static_cast<int64_t>(stft_pad_buf.size()) < pad_len) {
            stft_pad_buf.resize(static_cast<size_t>(pad_len));
        }
        float* xpad = stft_pad_buf.data();
        for (int i = 0; i < kStftPad; ++i) {
            xpad[i] = source[kStftPad - i];
        }
        std::memcpy(xpad + kStftPad, source, static_cast<size_t>(n_samples) * sizeof(float));
        for (int i = 0; i < kStftPad; ++i) {
            xpad[kStftPad + n_samples + i] = source[n_samples - 2 - i];
        }

        const auto& tbl = stft16_tables();
        const size_t frames_elems = static_cast<size_t>(kStftNfft) * static_cast<size_t>(T_spec);
        if (stft_frames_buf.size() < frames_elems) {
            stft_frames_buf.resize(frames_elems);
        }
        for (int n = 0; n < kStftNfft; ++n) {
            const float wn = tbl.window[static_cast<size_t>(n)];
            float* dst = stft_frames_buf.data() + static_cast<size_t>(n) * static_cast<size_t>(T_spec);
            for (int64_t t = 0; t < T_spec; ++t) {
                dst[t] = xpad[t * kStftHop + n] * wn;
            }
        }

        spectrum_buf.resize(static_cast<size_t>(kSpecChannels) * static_cast<size_t>(T_spec));
        return sgemm_nn(kSpecChannels, T_spec, kStftNfft,
                        tbl.stft_mat.data(), kStftNfft,
                        stft_frames_buf.data(), T_spec,
                        spectrum_buf.data(), T_spec, err);
    }

    bool run_decoder(const float* mel_ct, int64_t mel_stride, const float* source,
                     int64_t frames, bool final, int64_t skip_samples,
                     std::vector<float>& pcm_out, std::string& err) {
        const int64_t n_samples = frames * kHop;
        if (n_samples <= kStftPad) {
            err = "T2wHift: STFT input too short for reflect padding";
            return false;
        }
        const int64_t T_stft = n_samples / kStftHop + 1;
        const int64_t T_spec_expected = final ? T_stft : (T_stft - kHop);
        if (T_spec_expected <= 0) {
            err = "T2wHift: STFT produced empty spectrum";
            return false;
        }

        std::array<HiftStageStart, kScaleCount> starts{};
        int64_t needed = std::max<int64_t>(0, skip_samples / kStftHop - post_history);
        for (int i = kScaleCount - 1; i >= 0; --i) {
            const auto& sc = scales[static_cast<size_t>(i)];
            auto& st = starts[static_cast<size_t>(i)];
            st.output = needed;
            st.input = std::max<int64_t>(0, needed - sc.longest);
            st.source = std::max<int64_t>(0, st.input - sc.source_hist.total - (sc.stride > 1 ? 1 : 0));
            needed = std::max<int64_t>(0, st.input - sc.up_left) / static_cast<int64_t>(sc.rate);
        }
        const int64_t rem_skip = skip_samples - starts.back().output * kStftHop;
        if (needed >= frames) {
            err = "T2wHift: decoder mel slice start out of range";
            return false;
        }

#if defined(STRATA_OMNI_CUDA)
        if (cuda_dec) {
            const int64_t expected_TT = T_spec_expected - starts.back().output;
            if (expected_TT <= 1) {
                err = "T2wHift: conv_post output too short for ISTFT";
                return false;
            }
            const int64_t out_len = (expected_TT - 1) * kStftHop + kStftNfft;
            int64_t t_trim = out_len - 2 * kStftPad;
            if (t_trim <= 0) {
                err = "T2wHift: ISTFT output too short to trim";
                return false;
            }
            if (!final) {
                if (t_trim <= kHop) {
                    err = "T2wHift: non-final ISTFT output too short for lookahead trim";
                    return false;
                }
                t_trim -= kHop;
            }
            if (rem_skip < 0 || rem_skip >= t_trim) {
                err = "T2wHift: decoder skip_samples out of range";
                return false;
            }
            const int64_t out_n = t_trim - rem_skip;
            return cuda_dec->run_decoder_pcm(mel_ct + needed, frames - needed, mel_stride,
                                             needed, final, source, n_samples, T_spec_expected,
                                             starts, rem_skip, out_n, audio_limit, pcm_out, err);
        }
#endif

        int64_t T_spec = 0;
        if (!run_stft16(source, n_samples, final, T_spec, err)) {
            return false;
        }

        std::vector<float> post;
        int64_t TT = 0;
        if (metal_dec) {
            if (!metal_dec->run_decoder_block(mel_ct + needed, frames - needed, mel_stride,
                                              needed, final, spectrum_buf.data(), T_spec,
                                              starts, post, TT, err)) {
                return false;
            }
        } else {
            std::vector<float> x;
            int64_t x_t = 0;
            if (!run_conv1d(mel_ct + needed, frames - needed, mel_stride, conv_pre,
                            1, 1, 0, final ? 4 : 0, x, x_t, err)) {
                return false;
            }

            int64_t prev_start = needed;
            std::vector<float> up_buf;
            std::vector<float> refl_buf;
            std::vector<float> src_down;
            std::vector<float> src_res;
            std::vector<float> branch_out;
            std::vector<float> branch_sum;

            for (int i = 0; i < kScaleCount; ++i) {
                const auto& sc = scales[static_cast<size_t>(i)];
                const auto& st = starts[static_cast<size_t>(i)];

                apply_leaky_relu(x.data(), x.size(), slope);
                upsample_nearest(x.data(), sc.c_in, x_t, sc.rate, up_buf);
                const int64_t up_in_t = x_t * static_cast<int64_t>(sc.rate);

                if (!run_conv1d(up_buf.data(), up_in_t, up_in_t, sc.up,
                                1, 1, sc.up.k - 1, 0, x, x_t, err)) {
                    return false;
                }
                if (i + 1 == kScaleCount) {
                    if (!pad_reflect_left1(x.data(), sc.c_out, x_t, refl_buf, err)) {
                        return false;
                    }
                    x.swap(refl_buf);
                    x_t += 1;
                }

                const int64_t spec_off = st.source * static_cast<int64_t>(sc.stride);
                if (spec_off < 0 || spec_off >= T_spec) {
                    err = "T2wHift: decoder source spectrum offset out of range";
                    return false;
                }
                int64_t sd_t = 0;
                if (!run_conv1d(spectrum_buf.data() + spec_off, T_spec - spec_off, T_spec,
                                sc.source_down, sc.stride, 1, sc.stride - 1, 0, src_down, sd_t, err)) {
                    return false;
                }
                int64_t sr_t = 0;
                if (!run_residual(src_down.data(), sc.c_out, sd_t, sc.source_resblock,
                                  sc.source_hist, st.input - st.source, src_res, sr_t, err)) {
                    return false;
                }

                const int64_t x_shift = st.input - prev_start * static_cast<int64_t>(sc.rate);
                if (x_shift < 0 || x_t - x_shift != sr_t) {
                    err = "T2wHift: decoder stage main/source length mismatch";
                    return false;
                }
                // Add main path suffix into src_res in place so src_res becomes the stage input [c_out, sr_t].
                for (int64_t c = 0; c < sc.c_out; ++c) {
                    const float* xr = x.data() + static_cast<size_t>(c) * static_cast<size_t>(x_t) + x_shift;
                    float* sr = src_res.data() + static_cast<size_t>(c) * static_cast<size_t>(sr_t);
                    for (int64_t t = 0; t < sr_t; ++t) {
                        sr[t] += xr[t];
                    }
                }

                const int64_t branch_skip = st.output - st.input;
                int64_t stage_out_t = 0;
                for (int j = 0; j < kBranchesPerScale; ++j) {
                    int64_t bt = 0;
                    if (!run_residual(src_res.data(), sc.c_out, sr_t,
                                      sc.resblocks[static_cast<size_t>(j)],
                                      sc.branch_hist[static_cast<size_t>(j)],
                                      branch_skip, branch_out, bt, err)) {
                        return false;
                    }
                    if (j == 0) {
                        branch_sum.swap(branch_out);
                        stage_out_t = bt;
                    } else {
                        if (bt != stage_out_t) {
                            err = "T2wHift: decoder resblock branch length mismatch";
                            return false;
                        }
                        const size_t n = branch_sum.size();
                        for (size_t k = 0; k < n; ++k) {
                            branch_sum[k] += branch_out[k];
                        }
                    }
                }
                const float inv_branches = 1.0f / static_cast<float>(kBranchesPerScale);
                for (float& v : branch_sum) {
                    v *= inv_branches;
                }
                x.swap(branch_sum);
                x_t = stage_out_t;
                prev_start = st.output;
            }

            // Post-activation and conv_post.
            apply_leaky_relu(x.data(), x.size(), kPostLreluSlope);
            if (!run_conv1d(x.data(), x_t, x_t, conv_post, 1, 1, conv_post.k - 1, 0, post, TT, err)) {
                return false;
            }
        }
        if (TT <= 1) {
            err = "T2wHift: conv_post output too short for ISTFT";
            return false;
        }

        // 16-point ISTFT overlap-add + Hann^2 normalization.
        const int64_t out_len = (TT - 1) * kStftHop + kStftNfft;
        istft_y_buf.assign(static_cast<size_t>(out_len), 0.0f);
        istft_w_buf.assign(static_cast<size_t>(out_len), 0.0f);

        const auto& tbl = stft16_tables();
        const float inv_nfft = 1.0f / static_cast<float>(kStftNfft);
        for (int64_t t = 0; t < TT; ++t) {
            float re[kStftFreqs];
            float im[kStftFreqs];
            for (int k = 0; k < kStftFreqs; ++k) {
                const float raw_mag =
                    post[static_cast<size_t>(k) * static_cast<size_t>(TT) + static_cast<size_t>(t)];
                const float mag = (raw_mag > 10.0f) ? 100.0f : std::clamp(std::exp(raw_mag), 0.0f, 100.0f);
                const float ang = std::sin(
                    post[static_cast<size_t>(kStftFreqs + k) * static_cast<size_t>(TT) + static_cast<size_t>(t)]);
                re[k] = mag * std::cos(ang);
                im[k] = mag * std::sin(ang);
            }
            const int64_t base = t * kStftHop;
            for (int n = 0; n < kStftNfft; ++n) {
                float sum_k = 0.0f;
                for (int k = 1; k < kStftFreqs - 1; ++k) {
                    sum_k += re[k] * tbl.dft_cos[static_cast<size_t>(k)][static_cast<size_t>(n)] -
                             im[k] * tbl.dft_sin[static_cast<size_t>(k)][static_cast<size_t>(n)];
                }
                const float td = (re[0] + re[kStftFreqs - 1] * tbl.nyq_sign[static_cast<size_t>(n)] +
                                  2.0f * sum_k) * inv_nfft;
                istft_y_buf[static_cast<size_t>(base + n)] += td * tbl.window[static_cast<size_t>(n)];
                istft_w_buf[static_cast<size_t>(base + n)] += tbl.window_sq[static_cast<size_t>(n)];
            }
        }

        int64_t t_trim = out_len - 2 * kStftPad;
        if (t_trim <= 0) {
            err = "T2wHift: ISTFT output too short to trim";
            return false;
        }
        if (!final) {
            if (t_trim <= kHop) {
                err = "T2wHift: non-final ISTFT output too short for lookahead trim";
                return false;
            }
            t_trim -= kHop;
        }
        if (rem_skip < 0 || rem_skip >= t_trim) {
            err = "T2wHift: decoder skip_samples out of range";
            return false;
        }
        const int64_t out_n = t_trim - rem_skip;
        pcm_out.resize(static_cast<size_t>(out_n));
        for (int64_t i = 0; i < out_n; ++i) {
            const size_t idx = static_cast<size_t>(kStftPad + rem_skip + i);
            const float denom = std::clamp(istft_w_buf[idx], 1e-8f, 1e30f);
            pcm_out[static_cast<size_t>(i)] = std::clamp(istft_y_buf[idx] / denom, -audio_limit, audio_limit);
        }
        return true;
    }

    bool process(const float* fresh_ptr, int64_t fresh_stride, int64_t fresh_frames,
                 bool final, std::vector<float>& pcm_out, std::string& err) {
        const int64_t next_mel_frames = mel_frames + fresh_frames;
        const int64_t received = mel_offset + next_mel_frames;
        const int64_t next_source_end =
            std::max(source_end, std::max<int64_t>(0, received - (final ? 0 : kF0Right)));
        const int64_t source_new = next_source_end - source_end;
        const int64_t next_source_frames = source_frames + source_new;
        const int64_t emitted = speech_offset / kHop;
        const int64_t emit_end =
            std::max(emitted, std::max<int64_t>(0, next_source_end - (final ? 0 : kDecoderRight)));
        const int64_t output_samples = (emit_end - emitted) * kHop;
        const int64_t f0_start = std::max<int64_t>(0, source_end - kF0Left);
        const int64_t decoder_start = std::max<int64_t>(0, emitted - kDecoderHistory);
        const int64_t keep_mel =
            std::max<int64_t>(0, std::min(emit_end - kDecoderHistory, next_source_end - kF0Left));
        const int64_t keep_source = std::max<int64_t>(0, emit_end - kDecoderHistory);

        if (next_mel_frames > kMaxMelCap || next_source_frames > kMaxSourceCap ||
            received - keep_mel > kMaxMelRetain || next_source_end - keep_source > kMaxSourceRetain ||
            (source_new > 0 && (received - f0_start > kMaxF0Frames || f0_start < mel_offset)) ||
            (output_samples > 0 && (decoder_start < mel_offset || decoder_start < source_offset))) {
            err = "T2wHift: bounded streaming buffer invariant violated";
            return false;
        }
        if (fresh_frames == 0 && source_new == 0 && output_samples == 0) {
            return true;
        }

        // Append fresh mel frames into the unused tail [mel_frames .. mel_frames + fresh_frames).
        if (fresh_frames > 0) {
            for (int c = 0; c < kMelChannels; ++c) {
                std::memcpy(mel_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(kMaxMelCap) + mel_frames,
                            fresh_ptr + static_cast<size_t>(c) * static_cast<size_t>(fresh_stride),
                            static_cast<size_t>(fresh_frames) * sizeof(float));
            }
        }

        // Predict F0 and synthesize new NSF source samples into [source_frames .. next_source_frames).
        std::array<float, kHarmonics> next_phase = phase;
        std::mt19937 next_rng = rng;
        if (source_new > 0) {
            const int64_t f0_mel_frames = received - f0_start;
            const int64_t skip_f0 = source_end - f0_start;
            const float* f0_mel_ptr = mel_buf.data() + (f0_start - mel_offset);
            if (!run_f0(f0_mel_ptr, f0_mel_frames, kMaxMelCap, final, skip_f0, f0_buf, err)) {
                return false;
            }
            if (static_cast<int64_t>(f0_buf.size()) != source_new) {
                err = "T2wHift: F0 output length mismatch";
                return false;
            }
            for (int64_t part = 0; part < source_new; part += kBlockFrames) {
                const int64_t count = std::min<int64_t>(kBlockFrames, source_new - part);
                float* dst_src =
                    source_buf.data() + static_cast<size_t>(source_frames + part) * static_cast<size_t>(kHop);
                run_source_block(f0_buf.data() + part, count, next_phase, next_rng, dst_src);
            }
        }

        // Decode newly ready PCM samples.
        if (output_samples > 0) {
            const int64_t dec_frames = next_source_end - decoder_start;
            const float* dec_mel_ptr = mel_buf.data() + (decoder_start - mel_offset);
            const float* dec_src_ptr =
                source_buf.data() + static_cast<size_t>(decoder_start - source_offset) * static_cast<size_t>(kHop);
            const int64_t skip_samples = (emitted - decoder_start) * kHop;
            std::vector<float> chunk_pcm;
            if (!run_decoder(dec_mel_ptr, kMaxMelCap, dec_src_ptr, dec_frames, final,
                             skip_samples, chunk_pcm, err)) {
                return false;
            }
            if (static_cast<int64_t>(chunk_pcm.size()) != output_samples) {
                err = "T2wHift: decoder PCM output length mismatch";
                return false;
            }
            pcm_out.insert(pcm_out.end(), chunk_pcm.begin(), chunk_pcm.end());
        }

        // Compact retained sliding windows and commit streaming counters atomically.
        if (keep_mel > mel_offset) {
            const int64_t shift = keep_mel - mel_offset;
            const int64_t remain = received - keep_mel;
            if (remain > 0) {
                for (int c = 0; c < kMelChannels; ++c) {
                    float* row = mel_buf.data() + static_cast<size_t>(c) * static_cast<size_t>(kMaxMelCap);
                    std::memmove(row, row + shift, static_cast<size_t>(remain) * sizeof(float));
                }
            }
        }
        if (keep_source > source_offset) {
            const int64_t shift_s = (keep_source - source_offset) * kHop;
            const int64_t remain_s = (next_source_end - keep_source) * kHop;
            if (remain_s > 0) {
                std::memmove(source_buf.data(), source_buf.data() + shift_s,
                             static_cast<size_t>(remain_s) * sizeof(float));
            }
        }

        mel_frames = received - keep_mel;
        source_frames = next_source_end - keep_source;
        phase = next_phase;
        source_end = next_source_end;
        speech_offset = emit_end * kHop;
        mel_offset = keep_mel;
        source_offset = keep_source;
        rng = next_rng;
        return true;
    }
};

T2wHift::T2wHift() = default;
T2wHift::~T2wHift() = default;

bool T2wHift::metal_available() {
    return T2wHiftMetalDecoder::metal_available();
}

bool T2wHift::cuda_available() {
#if defined(STRATA_OMNI_CUDA)
    return T2wHiftCudaDecoder::cuda_available();
#else
    return false;
#endif
}

bool T2wHift::load(const std::string& causal_hift_gguf, std::string& err) {
    return load(causal_hift_gguf, metal_available(), err);
}

bool T2wHift::load(const std::string& causal_hift_gguf, bool use_metal, std::string& err) {
    err.clear();
    auto next = std::make_unique<Impl>();
    if (!next->load_from_gguf(causal_hift_gguf, use_metal, /*use_cuda=*/false, err)) {
        return false;
    }
    impl_ = std::move(next);
    return true;
}

bool T2wHift::load_cuda(const std::string& causal_hift_gguf, std::string& err) {
    err.clear();
    auto next = std::make_unique<Impl>();
    if (!next->load_from_gguf(causal_hift_gguf, /*use_metal=*/false, /*use_cuda=*/true, err)) {
        return false;
    }
    impl_ = std::move(next);
    return true;
}

bool T2wHift::is_loaded() const {
    return impl_ != nullptr;
}

bool T2wHift::using_metal() const {
    return impl_ != nullptr && impl_->metal_dec != nullptr;
}

bool T2wHift::using_cuda() const {
#if defined(STRATA_OMNI_CUDA)
    return impl_ != nullptr && impl_->cuda_dec != nullptr;
#else
    return false;
#endif
}

size_t T2wHift::gpu_alloc_bytes() const {
#if defined(STRATA_OMNI_CUDA)
    if (impl_ && impl_->cuda_dec) return impl_->cuda_dec->gpu_alloc_bytes();
#endif
    return 0u;
}

void T2wHift::set_cuda_graph_enabled(bool enabled) {
#if defined(STRATA_OMNI_CUDA)
    if (impl_ && impl_->cuda_dec) {
        impl_->cuda_dec->set_graph_enabled(enabled);
    }
#else
    (void)enabled;
#endif
}

size_t T2wHift::cuda_graph_cache_size() const {
#if defined(STRATA_OMNI_CUDA)
    if (impl_ && impl_->cuda_dec) {
        return impl_->cuda_dec->graph_cache_size();
    }
#endif
    return 0u;
}

bool T2wHift::finalized() const {
    return impl_ != nullptr && impl_->finalized;
}

void T2wHift::reset(uint32_t seed) {
    if (impl_) {
        impl_->reset(seed);
    }
}

void T2wHift::unload() {
    impl_.reset();
}

bool T2wHift::stream(const float* fresh_mel_ct, int n_frames, bool final,
                     std::vector<float>& pcm_out, std::string& err) {
    err.clear();
    pcm_out.clear();
    if (!impl_) {
        err = "T2wHift: model not loaded";
        return false;
    }
    if (n_frames < 0 || (n_frames > 0 && fresh_mel_ct == nullptr)) {
        err = "T2wHift: invalid mel input pointer or frame count";
        return false;
    }
    if (impl_->finalized && (n_frames > 0 || !final)) {
        err = "T2wHift: stream already finalized; call reset() before streaming again";
        return false;
    }
    const size_t total_elems = static_cast<size_t>(kMelChannels) * static_cast<size_t>(n_frames);
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(fresh_mel_ct[i])) {
            err = "T2wHift: non-finite value in mel input";
            return false;
        }
    }
    if (impl_->finalized) {
        return true;
    }

    const int64_t frames = static_cast<int64_t>(n_frames);
    for (int64_t pos = 0; pos < frames; pos += kBlockFrames) {
        const int64_t count = std::min<int64_t>(kBlockFrames, frames - pos);
        if (!impl_->process(fresh_mel_ct + pos, frames, count, false, pcm_out, err)) {
            return false;
        }
    }
    if (final) {
        if (!impl_->process(nullptr, 0, 0, true, pcm_out, err)) {
            return false;
        }
        impl_->finalized = true;
    }
    return true;
}

}  // namespace strata_omni
