// terminal/tools/omni/t2w_conformer.hpp - MiniCPM-o 5.5 Token2Wav UpsampleConformerEncoderV2 + Prompt Cache.
//
// Pure C++17 header (zero ggml dependency, zero Objective-C types). Implementation in
// t2w_conformer.cpp provides:
//   - GGUF weight loading for encoder.gguf (upsample_encoder_v2), flow_extra.gguf, and prompt_cache.gguf
//   - Pre-computed L2-normalized + affine-projected speaker embedding [80]
//   - Streaming Pre-Lookahead Conv1d, 6L token-rate RelPos Conformer, 2x Upsample1D, 4L mel-rate
//     RelPos Conformer, after_norm, and encoder_proj -> mu [T_mel, 80] (time-major)
//   - Bounded streaming O5 attention cache trimming (prompt + 100 mel / prompt/2 + 50 token frames)
//   - Apple Accelerate cblas_sgemm acceleration with portable C++17 fallback on non-Apple platforms.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

struct T2wPromptCacheInfo {
    int prompt_frames = 0;         // e.g. 302 (even mel-rate frame count)
    int n_timesteps = 0;           // e.g. 5 (inferred from estimator_cnn_cache.ne[2] / 16)
    int n_dit_layers = 16;
    int n_dit_heads = 8;
    int dit_head_dim = 64;
    std::vector<float> spk_proj;   // [80] L2-normalized + affine projected speaker embedding
    // Raw FP32 estimator caches from prompt_cache.gguf (GGML ne layout preserved):
    //   est_cnn_cache: [1024, 2, n_timesteps * 16, 2]
    //   est_att_cache: [128, prompt_frames, n_timesteps * 16 * 8, 2]
    std::vector<float> est_cnn_cache;
    std::vector<float> est_att_cache;
};

class T2wConformer {
public:
    T2wConformer();
    ~T2wConformer();
    T2wConformer(const T2wConformer&) = delete;
    T2wConformer& operator=(const T2wConformer&) = delete;

    // Loads encoder.gguf, flow_extra.gguf, and prompt_cache.gguf, precomputes speaker projection,
    // and initializes streaming caches from prompt_cache.gguf.
    bool load(const std::string& encoder_gguf,
              const std::string& flow_extra_gguf,
              const std::string& prompt_cache_gguf,
              std::string& err);

    static bool cuda_available();

    // Loads weights and initializes streaming caches on NVIDIA CUDA/cuBLAS (keeping token
    // embedding lookup and precomputed speaker projection on CPU).
    bool load_cuda(const std::string& encoder_gguf,
                   const std::string& flow_extra_gguf,
                   const std::string& prompt_cache_gguf,
                   std::string& err);

    bool is_loaded() const;
    bool using_cuda() const;
    size_t gpu_alloc_bytes() const;
    void set_cuda_graph_enabled(bool enabled);
    size_t cuda_graph_cache_size() const;
    void unload();
    // Frees host-side DiT estimator prompt caches after transferring them to T2wDit.
    void release_estimator_caches();
    const T2wPromptCacheInfo& prompt_info() const;
    int vocab_size() const;
    int current_mel_cache_frames() const;

    // Restores streaming CNN + Attention caches back to the loaded prompt_cache.gguf state.
    void reset_to_prompt();

    // Encodes `n_tokens` audio S3 tokens into `mu_out` in time-major [T_mel, 80] layout
    // (`mu_out[t * 80 + c]` for frame t in [0, T_mel) and mel channel c in [0, 80)), where:
    //   T_mel = is_final ? 2 * n_tokens : 2 * (n_tokens - 3).
    // Non-final chunks require n_tokens >= 4.
    // When is_final && n_tokens == 0, clears mu_out, sets out_frames = 0, and returns true (no-op).
    bool encode_chunk(const int32_t* tokens,
                      int n_tokens,
                      bool is_final,
                      std::vector<float>& mu_out,
                      int& out_frames,
                      std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
