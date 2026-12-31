// terminal/tools/omni/tts_llama_cuda.hpp - Pure C++ opaque bridge for TtsLlama CUDA backend.
// Intentionally free of CUDA headers so tts_llama.mm stays Objective-C++/C++17 clean.
#pragma once

#include "tts_llama.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct TtsLlamaCudaMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct TtsLlamaCudaLayerLayout {
    size_t attn_norm_off = 0;
    size_t ffn_norm_off = 0;
    TtsLlamaCudaMat q_w, k_w, v_w, o_w;
    TtsLlamaCudaMat gate_w, up_w, down_w;
};

struct TtsLlamaCudaLayout {
    size_t inv_freq_off = 0;
    size_t output_norm_off = 0;
    TtsLlamaCudaMat head_code_w;
    std::vector<TtsLlamaCudaLayerLayout> layers;
};

class TtsLlamaCuda;

bool tts_llama_cuda_is_available();

TtsLlamaCuda* tts_llama_cuda_create(const TtsLlamaConfig& cfg,
                                    const std::vector<uint8_t>& f16_arena,
                                    const std::vector<uint8_t>& f32_arena,
                                    const TtsLlamaCudaLayout& layout,
                                    std::string& err);

void tts_llama_cuda_destroy(TtsLlamaCuda* state);

size_t tts_llama_cuda_alloc_bytes(const TtsLlamaCuda* state);

bool tts_llama_cuda_forward(TtsLlamaCuda* state,
                            const float* x_in,
                            int M,
                            int n_past,
                            bool compute_logits,
                            float* logits_out,
                            std::string& err);

}  // namespace strata_omni
