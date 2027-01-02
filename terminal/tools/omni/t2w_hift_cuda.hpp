// terminal/tools/omni/t2w_hift_cuda.hpp - Pure C++ opaque bridge for Causal HiFT CUDA backend.
// Reuses HiftDecoderWeightsView & helpers from t2w_hift_metal.hpp; zero CUDA headers.
#pragma once

#include "t2w_hift_metal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

struct HiftF0WeightsView {
    static constexpr int kLayers = 5;
    std::array<HiftConv1dView, kLayers> condnet;
    const float* cls_weight = nullptr;  // [512] FP32
    int64_t cls_channels = 0;
    float cls_bias = 0.0f;
};

class T2wHiftCudaDecoder {
public:
    T2wHiftCudaDecoder();
    ~T2wHiftCudaDecoder();
    T2wHiftCudaDecoder(const T2wHiftCudaDecoder&) = delete;
    T2wHiftCudaDecoder& operator=(const T2wHiftCudaDecoder&) = delete;

    static bool cuda_available();

    bool init(const HiftF0WeightsView& f0_weights,
              const HiftDecoderWeightsView& dec_weights,
              std::string& err);

    size_t gpu_alloc_bytes() const;

    void set_graph_enabled(bool enabled);
    size_t graph_cache_size() const;

    bool run_f0(const float* mel_ct,
                int64_t frames,
                int64_t mel_stride,
                bool final,
                int64_t skip_f0,
                std::vector<float>& f0_out,
                std::string& err);

    bool run_decoder_block(const float* mel_ct,
                           int64_t mel_frames,
                           int64_t mel_stride,
                           int64_t prev_start,
                           bool final,
                           const float* spectrum_ct,
                           int64_t T_spec,
                           const std::array<HiftStageStart, HiftDecoderWeightsView::kScales>& starts,
                           std::vector<float>& post_out,
                           int64_t& TT_out,
                           std::string& err);

    bool run_decoder_pcm(const float* mel_ct,
                         int64_t mel_frames,
                         int64_t mel_stride,
                         int64_t prev_start,
                         bool final,
                         const float* source_wav,
                         int64_t n_samples,
                         int64_t T_spec,
                         const std::array<HiftStageStart, HiftDecoderWeightsView::kScales>& starts,
                         int64_t rem_skip,
                         int64_t out_n,
                         float audio_limit,
                         std::vector<float>& pcm_out,
                         std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
