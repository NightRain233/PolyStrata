// terminal/tools/omni/token2wav.hpp - MiniCPM-o 5.5 O5 streaming Token2Wav pipeline
// (T2wConformer + T2wDit Flow Matching + T2wHift 24 kHz causal vocoder).
//
// Pure C++17 header (no Objective-C or ggml types).
#pragma once

#include "t2w_conformer.hpp"
#include "t2w_dit.hpp"
#include "t2w_hift.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct Token2WavStepStats {
    double conformer_ms = 0.0;
    double dit_ms = 0.0;
    double hift_ms = 0.0;
    int mel_frames = 0;
    int pcm_samples = 0;
};

// Writes 24 kHz mono signed 16-bit little-endian raw PCM file from FP32 [-1, 1] samples.
// Non-finite samples are clamped to 0.0f. Always creates the file (0 bytes when pcm_f32 is empty).
bool write_pcm16_file(const std::string& path,
                      const std::vector<float>& pcm_f32,
                      std::string& err);

// Writes a standard 24 kHz mono 16-bit PCM RIFF/WAVE file from FP32 [-1, 1] samples.
bool write_wav_24k_mono_i16(const std::string& path,
                            const std::vector<float>& pcm_f32,
                            std::string& err);

class Token2Wav {
public:
    static constexpr int kSampleRate = T2wHift::kSampleRate;  // 24000
    using StepStats = Token2WavStepStats;

    Token2Wav() = default;
    ~Token2Wav() = default;
    Token2Wav(const Token2Wav&) = delete;
    Token2Wav& operator=(const Token2Wav&) = delete;

    // Loads encoder.gguf, flow_extra.gguf, prompt_cache.gguf, flow_matching.gguf, and causal_hift.gguf
    // from `t2w_dir`, and initializes streaming prompt caches.
    bool load(const std::string& t2w_dir, bool use_metal, std::string& err);

    // Loads Token2Wav with Conformer + DiT + HiFT on NVIDIA CUDA/cuBLAS.
    bool load_cuda(const std::string& t2w_dir, std::string& err);

    bool is_loaded() const { return loaded_; }
    bool using_metal() const { return loaded_ && dit_.using_metal(); }
    bool using_cuda() const {
        return loaded_ && (conformer_.using_cuda() || dit_.using_cuda() || hift_.using_cuda());
    }
    size_t gpu_alloc_bytes() const {
        return loaded_ ? (conformer_.gpu_alloc_bytes() + dit_.gpu_alloc_bytes() + hift_.gpu_alloc_bytes()) : 0u;
    }
    int sample_rate() const { return kSampleRate; }
    bool finalized() const { return hift_.finalized(); }

    // Resets streaming state and restores prompt caches for a new turn / barge-in.
    void reset(uint32_t seed = 42);

    // Feeds S3 acoustic tokens into the O5 streaming window state machine:
    //   - minimum = force_flush ? 10 : 28
    //   - emits 28-token (or >= minimum) windows keeping 3 lookahead tokens (consumes min(25, count-3))
    //   - prepends 3840 zero samples to the first non-final audio chunk (O5 alignment)
    //   - when final=true, flushes remaining tokens and finalizes HiFT (no 3840 zero pad if pure final)
    bool feed_unit(const int32_t* tokens,
                   int n_tokens,
                   bool force_flush,
                   bool final,
                   std::vector<float>& pcm_out,
                   std::string& err,
                   StepStats* stats = nullptr,
                   float temperature = 1.0f);

private:
    bool run_window(const int32_t* tokens,
                    int n_tokens,
                    bool is_final,
                    float temperature,
                    std::vector<float>& pcm_out,
                    StepStats* stats,
                    std::string& err);

    T2wConformer conformer_;
    T2wDit dit_;
    T2wHift hift_;
    std::vector<int32_t> pending_;
    bool first_chunk_ = true;
    bool loaded_ = false;
};

}  // namespace strata_omni
