// terminal/tools/omni/t2w_hift.hpp - MiniCPM-o 5.5 O5 Causal HiFT 24 kHz neural vocoder.
//
// Pure C++17 header (no Objective-C or ggml types). Implementation in t2w_hift.cpp provides:
//   - Zero-ggml FP32 GGUF weight loader (reuses ../vision/own/gguf_lite.h)
//   - Bounded streaming state machine (mel/source sliding windows, 9 harmonic phases, RNG)
//   - F0 predictor (5-layer causal Conv1d + ELU + linear classifier)
//   - Neural Source Filter (NSF) 9-harmonic sine + voiced/unvoiced noise excitation
//   - Causal HiFT decoder with exact backward receptive-field slicing, Snake1d, and 16-pt STFT/ISTFT
//   - Apple Metal single-CommandBuffer GPU decoder + Accelerate CPU path with C++17 fallback
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

class T2wHift {
public:
    static constexpr int kMelChannels = 80;
    static constexpr int kHop = 480;
    static constexpr int kSampleRate = 24000;

    T2wHift();
    ~T2wHift();
    T2wHift(const T2wHift&) = delete;
    T2wHift& operator=(const T2wHift&) = delete;

    // Returns true if a Metal GPU device is available on this host.
    static bool metal_available();

    // Returns true if an NVIDIA CUDA device is available in this build.
    static bool cuda_available();

    bool load(const std::string& causal_hift_gguf, std::string& err);
    bool load(const std::string& causal_hift_gguf, bool use_metal, std::string& err);
    bool load_cuda(const std::string& causal_hift_gguf, std::string& err);
    bool is_loaded() const;
    bool using_metal() const;
    bool using_cuda() const;
    size_t gpu_alloc_bytes() const;
    void set_cuda_graph_enabled(bool enabled);
    size_t cuda_graph_cache_size() const;
    bool finalized() const;

    // Resets streaming mel/source/phase buffers and RNG seed for a new utterance/turn.
    void reset(uint32_t seed = 42);

    // Releases loaded weights and GPU allocations.
    void unload();

    // Streams `n_frames` mel frames (channel-major [80, n_frames]) into 24 kHz mono FP32 PCM (`pcm_out`).
    bool stream(const float* fresh_mel_ct, int n_frames, bool final,
                std::vector<float>& pcm_out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
