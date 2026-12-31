// terminal/tools/omni/audio_whisper_cuda.hpp - Pure C++ opaque bridge for AudioWhisper CUDA backend.
// Intentionally free of CUDA headers so audio_whisper.mm stays Objective-C++/C++17 clean.
#pragma once

#include "audio_whisper.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct AudioWhisperCudaMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct AudioWhisperCudaBlockLayout {
    size_t attn_ln_w = 0, attn_ln_b = 0;
    size_t q_b = 0, k_b = 0, v_b = 0, out_b = 0;
    bool has_k_bias = false;
    size_t mlp_ln_w = 0, mlp_ln_b = 0;
    size_t mlp0_b = 0, mlp2_b = 0;
    AudioWhisperCudaMat q_w, k_w, v_w, out_w, mlp0_w, mlp2_w;
};

struct AudioWhisperCudaLayout {
    AudioWhisperCudaMat conv1_w, conv2_w;
    size_t conv1_b = 0, conv2_b = 0;
    size_t pos_embd = 0;
    size_t ln_post_w = 0, ln_post_b = 0;
    AudioWhisperCudaMat proj1_w, proj2_w;
    size_t proj1_b = 0, proj2_b = 0;
    std::vector<AudioWhisperCudaBlockLayout> blocks;
};

class AudioWhisperCuda;

bool audio_whisper_cuda_is_available();
bool audio_whisper_cuda_mem_info(size_t& free_b, size_t& total_b);

AudioWhisperCuda* audio_whisper_cuda_create(const AudioWhisperConfig& cfg,
                                            const std::vector<uint8_t>& f16_arena,
                                            const std::vector<uint8_t>& f32_arena,
                                            const AudioWhisperCudaLayout& layout,
                                            std::string& err);

void audio_whisper_cuda_destroy(AudioWhisperCuda* state);

size_t audio_whisper_cuda_alloc_bytes(const AudioWhisperCuda* state);

bool audio_whisper_cuda_encode(AudioWhisperCuda* state,
                               const float* mel_f32,
                               int n_frames,
                               int kv_len,
                               int out_toks,
                               std::vector<float>& out_embd,
                               std::string& err);

}  // namespace strata_omni
