// terminal/tools/omni/t2w_conformer_cuda.hpp - Pure C++ opaque bridge for T2wConformer CUDA backend.
// Intentionally free of CUDA headers so t2w_conformer.cpp stays plain C++17 clean.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct T2wConfCudaConvLayout {
    int kernel_size = 0;
    int in_ch = 0;
    int out_ch = 0;
    size_t w_by_k = 0;  // [K, Cout, Cin]
    size_t bias = 0;    // [Cout]
};

struct T2wConfCudaLayerLayout {
    size_t norm_mha_w = 0;  // [512]
    size_t norm_mha_b = 0;  // [512]
    size_t q_w = 0;         // [512, 512]
    size_t q_b = 0;         // [512]
    size_t k_w = 0;         // [512, 512]
    size_t k_b = 0;         // [512]
    size_t v_w = 0;         // [512, 512]
    size_t v_b = 0;         // [512]
    size_t out_w = 0;       // [512, 512]
    size_t out_b = 0;       // [512]
    size_t pos_w = 0;       // [512, 512]
    size_t pos_bias_u = 0;  // [8, 64]
    size_t pos_bias_v = 0;  // [8, 64]
    size_t norm_ff_w = 0;   // [512]
    size_t norm_ff_b = 0;   // [512]
    size_t ff_w1_w = 0;     // [2048, 512]
    size_t ff_w1_b = 0;     // [2048]
    size_t ff_w2_w = 0;     // [512, 2048]
    size_t ff_w2_b = 0;     // [512]
};

struct T2wConfCudaLayout {
    int d_model = 0;
    int ffn_dim = 0;
    int n_heads = 0;
    int head_dim = 0;
    int enc_layers = 0;
    int up_enc_layers = 0;
    int mel_dim = 0;

    size_t embed_lin_w = 0;     // [512, 512]
    size_t embed_lin_b = 0;     // [512]
    size_t embed_ln_w = 0;      // [512]
    size_t embed_ln_b = 0;      // [512]
    T2wConfCudaConvLayout pre_conv1;  // K=4, 512->512
    T2wConfCudaConvLayout pre_conv2;  // K=3, 512->512
    std::vector<T2wConfCudaLayerLayout> enc_layers_layout;
    T2wConfCudaConvLayout up_conv;    // K=5, 512->512
    size_t up_embed_lin_w = 0;  // [512, 512]
    size_t up_embed_lin_b = 0;  // [512]
    size_t up_embed_ln_w = 0;   // [512]
    size_t up_embed_ln_b = 0;   // [512]
    std::vector<T2wConfCudaLayerLayout> up_enc_layers_layout;
    size_t after_norm_w = 0;    // [512]
    size_t after_norm_b = 0;    // [512]
    size_t encoder_proj_w = 0;  // [80, 512]
    size_t encoder_proj_b = 0;  // [80]
};

class T2wConformerCuda;

bool t2w_conformer_cuda_is_available();

T2wConformerCuda* t2w_conformer_cuda_create(const std::vector<uint8_t>& weight_arena,
                                            const T2wConfCudaLayout& layout,
                                            std::string& err);

void t2w_conformer_cuda_destroy(T2wConformerCuda* state);

size_t t2w_conformer_cuda_alloc_bytes(const T2wConformerCuda* state);

void t2w_conformer_cuda_set_graph_enabled(T2wConformerCuda* state, bool enabled);

size_t t2w_conformer_cuda_graph_cache_size(const T2wConformerCuda* state);

// prompt_k_packed / prompt_v_packed have size 10 (6 token-rate + 4 mel-rate).
// Each layer is head-major [H=8, valid_t, HD=64] with valid_t = prompt_frames/2 (l < 6) or prompt_frames (l >= 6).
bool t2w_conformer_cuda_init_prompt_cache(T2wConformerCuda* state,
                                          const float* cnn_cache1,
                                          size_t cnn1_floats,
                                          const float* cnn_cache2,
                                          size_t cnn2_floats,
                                          const std::vector<std::vector<float>>& prompt_k_packed,
                                          const std::vector<std::vector<float>>& prompt_v_packed,
                                          int prompt_frames,
                                          std::string& err);

bool t2w_conformer_cuda_reset_to_prompt(T2wConformerCuda* state, std::string& err);

bool t2w_conformer_cuda_encode_chunk(T2wConformerCuda* state,
                                     const float* xs_f32,
                                     int T_in,
                                     bool is_final,
                                     int& token_cache_len,
                                     int& mel_cache_len,
                                     std::vector<float>& mu_out,
                                     int& out_frames,
                                     std::string& err);

}  // namespace strata_omni
