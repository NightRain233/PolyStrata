// terminal/tools/omni/t2w_hift_metal.hpp - Single-CommandBuffer Metal GPU decoder for Causal HiFT.
//
// Pure C++17 header (no Objective-C or ggml types). Implementation in t2w_hift_metal.mm compiles
// as Objective-C++ on Apple platforms (Metal + MPSMatrixMultiplication) and as a clean stub on
// non-Apple platforms (metal_available() == false).
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

struct HiftConv1dView {
    int64_t k = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    const float* weight = nullptr;  // [c_out, c_in * k] row-major FP32
    const float* bias = nullptr;    // [c_out] FP32
};

struct HiftResidualHistory {
    static constexpr int kPairs = 3;
    std::array<int64_t, kPairs> first{};
    std::array<int64_t, kPairs> second{};
    int64_t total = 0;
};

struct HiftResBlockView {
    static constexpr int kPairs = 3;
    std::array<const float*, kPairs> alpha1{};
    std::array<HiftConv1dView, kPairs> conv1{};
    std::array<const float*, kPairs> alpha2{};
    std::array<HiftConv1dView, kPairs> conv2{};
};

struct HiftDecoderScaleView {
    static constexpr int kBranches = 3;
    int rate = 0;
    int stride = 0;
    int64_t c_in = 0;
    int64_t c_out = 0;
    HiftConv1dView up;
    HiftConv1dView source_down;
    HiftResBlockView source_resblock;
    std::array<HiftResBlockView, kBranches> resblocks;
    HiftResidualHistory source_hist{};
    std::array<HiftResidualHistory, kBranches> branch_hist{};
};

struct HiftDecoderWeightsView {
    static constexpr int kScales = 3;
    float lrelu_slope = 0.1f;
    float post_lrelu_slope = 0.01f;
    HiftConv1dView conv_pre;
    std::array<HiftDecoderScaleView, kScales> scales;
    HiftConv1dView conv_post;
};

struct HiftStageStart {
    int64_t input = 0;
    int64_t source = 0;
    int64_t output = 0;
};

class T2wHiftMetalDecoder {
public:
    T2wHiftMetalDecoder();
    ~T2wHiftMetalDecoder();
    T2wHiftMetalDecoder(const T2wHiftMetalDecoder&) = delete;
    T2wHiftMetalDecoder& operator=(const T2wHiftMetalDecoder&) = delete;

    static bool metal_available();

    bool init(const HiftDecoderWeightsView& weights, std::string& err);

    // Executes conv_pre -> 3 upsampling/MRF stages -> LeakyReLU(0.01) -> conv_post
    // inside a single Metal CommandBuffer and reads back post_out [18, TT] channel-major FP32.
    // mel_ct points to the first needed mel frame (mel_buf + prev_start) with row stride
    // mel_stride and valid length mel_frames.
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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
