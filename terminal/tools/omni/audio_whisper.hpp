// terminal/tools/omni/audio_whisper.hpp - MiniCPM-o 5.5 Whisper audio encoder + projector + AvgPool.
//
// Pure C++17 header (no Objective-C types). Implementation in audio_whisper.mm provides:
//   - Apple Silicon Metal + MPSMatrixMultiplication FP16 path (with Accelerate STFT/Conv1d)
//   - CPU FP32 reference path (Accelerate cblas_sgemm on Apple, portable C++ fallback elsewhere)
//   - Bounded 30s (n_audio_ctx = 1500) streaming KV cache with automatic wrap-reset
//   - SVE1 binary writer and 16 kHz mono WAV loader shared by strata-omni and test_omni.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

struct AudioWhisperConfig {
    int d_model = 1024;
    int n_layers = 24;
    int n_heads = 16;
    int head_dim = 64;
    int ffn_dim = 4096;
    int n_mel = 80;
    int n_fft = 201;         // rfft bins = N_FFT/2 + 1 = 400/2 + 1
    int n_audio_ctx = 1500;  // 30s at 50 Hz after conv2(stride=2)
    int pool_step = 5;       // avg_pool_1d(k=5, s=5) -> 10 Hz output tokens
    int proj_hidden = 2048;
    int out_dim = 2048;
    float ln_eps = 1e-5f;
};

struct MelOptions {
    bool fixed_floor = false;
    float floor_val = -10.0f;
};

// Computes Whisper log-mel spectrogram in time-major [n_frames, n_mel] row-major order.
// Exact audition.cpp / Whisper semantics:
//   - N_FFT = 400, HOP = 160, periodic Hann window
//   - Left reflection pad of 200 samples (samples[200..1]), right zero pad
//   - Power spectrum (201 bins) projected by filters [n_mel, n_fft]
//   - log10(max(v, 1e-10)), dynamic floor max(mel)-8 (or fixed_floor), (v + 4) / 4
bool compute_log_mel_spectrogram(const float* samples,
                                 int n_samples,
                                 const float* filters,
                                 int n_mel,
                                 int n_fft,
                                 const MelOptions& opts,
                                 std::vector<float>& mel_out,
                                 int& n_frames_out,
                                 std::string& err);

// Writes a single-record SVE1 binary file matching engine/src/poly/vision_pictures.hpp:
//   int32_t hdr[5] = {0x31455653 ('SVE1'), n_tokens, grid_w, grid_h, n_embd}
//   followed by n_tokens * n_embd little-endian float32 values.
bool write_sve1_file(const std::string& path,
                     int n_tokens,
                     int grid_w,
                     int grid_h,
                     int n_embd,
                     const float* data,
                     std::string& err);

// Reads a 16 kHz mono 16-bit PCM (or 32-bit IEEE float) WAV file into float32 [-1, 1].
bool read_wav_16k_mono(const std::string& path, std::vector<float>& pcm_out, std::string& err);

// Queries free/total CUDA VRAM bytes when built with STRATA_OMNI_CUDA; returns false otherwise.
bool omni_cuda_mem_info(size_t& free_b, size_t& total_b);

class AudioWhisper {
public:
    AudioWhisper();
    ~AudioWhisper();
    AudioWhisper(const AudioWhisper&) = delete;
    AudioWhisper& operator=(const AudioWhisper&) = delete;

    // Returns true if Metal + MPS device is available on this host.
    static bool metal_available();

    // Returns true if an NVIDIA CUDA device is available in this build.
    static bool cuda_available();

    // Loads weights and mel filterbank from a MiniCPM-o audio GGUF file.
    bool load(const std::string& gguf_path, bool use_metal, std::string& err);

    // Loads weights and mel filterbank from a MiniCPM-o audio GGUF file onto CUDA.
    bool load_cuda(const std::string& gguf_path, std::string& err);

    // Builds a deterministic small synthetic model for L1 unit testing (no GGUF needed).
    bool load_synthetic(const AudioWhisperConfig& cfg, bool use_metal, uint64_t seed, std::string& err);

    // Builds a deterministic small synthetic model on CUDA for L1 unit testing.
    bool load_synthetic_cuda(const AudioWhisperConfig& cfg, uint64_t seed, std::string& err);

    bool is_loaded() const;
    bool using_metal() const;
    bool using_cuda() const;
    size_t gpu_alloc_bytes() const;
    const AudioWhisperConfig& config() const;
    int kv_len() const;

    // Resets the streaming Whisper KV cache offset to 0.
    void reset();

    // Encodes 16 kHz mono float32 PCM (`n_samples >= 1600`) into [n_tokens_out, out_dim] FP32 embeddings.
    // Automatically resets kv_len to 0 when kv_len + T_tok > n_audio_ctx (30s boundary).
    bool encode(const float* pcm,
                int n_samples,
                std::vector<float>& out_embd,
                int& n_tokens_out,
                std::string& err,
                const MelOptions& mel_opts = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
