// terminal/tools/omni/t2w_dit.hpp - MiniCPM-o 5.5 Token2Wav DiT Flow Matching estimator.
//
// Pure C++17 header (no Objective-C types, zero ggml dependency). Implementation in t2w_dit.mm provides:
//   - Apple Silicon Metal + FP32 MPSMatrixMultiplication + single-command-buffer MSL compute kernels
//   - Portable CPU FP32 reference backend (Accelerate cblas_sgemm on Apple, C++17 fallback elsewhere)
//   - CFG dual-batch Euler CFM with persistent O5 preserve_prompt=true attention & causal conv caches.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata_omni {

class T2wDit {
public:
    T2wDit();
    ~T2wDit();
    T2wDit(const T2wDit&) = delete;
    T2wDit& operator=(const T2wDit&) = delete;

    // Returns true if Metal + MPS device is available on this host.
    static bool metal_available();

    // Returns true if an NVIDIA CUDA device is available in this build.
    static bool cuda_available();

    // Loads flow_matching.gguf weights; if use_metal is true on Apple Silicon, prepares Metal MPS/MSL pipelines.
    bool load(const std::string& flow_matching_gguf, bool use_metal, std::string& err);

    // Loads flow_matching.gguf weights onto NVIDIA CUDA/cuBLAS (FP16 blocks, FP32 in_proj/final & IO).
    bool load_cuda(const std::string& flow_matching_gguf, std::string& err);

    // Initializes persistent prompt caches from prompt_cache.gguf tensors (GGML layout from T2wConformer::prompt_info()).
    // est_cnn_cache: [1024, 2, n_timesteps * 16, 2]
    // est_att_cache: [128, prompt_frames, n_timesteps * 16 * 8, 2]
    bool init_prompt_cache(const float* est_cnn_cache, size_t est_cnn_floats,
                           const float* est_att_cache, size_t est_att_floats,
                           int prompt_frames, int n_timesteps, std::string& err);

    bool is_loaded() const;
    bool using_metal() const;
    bool using_cuda() const;
    size_t gpu_alloc_bytes() const;
    void set_cuda_graph_enabled(bool enabled);
    int n_timesteps() const;
    int prompt_frames() const;
    int current_cache_frames() const;

    // Restores estimator CNN & Attention caches back to the initial prompt_cache state and resets RNG seed.
    void reset_to_prompt(uint32_t seed = 42);

    // Releases loaded weights and GPU allocations.
    void unload();

    // Runs CFG Euler CFM on mu_tc ([T, 80] time-major) + spk_proj ([80]) -> mel_out_ct ([80, T] channel-major).
    // If noise_override is non-null (length T*80, GGML [C=80, T] layout i.e. noise[c + 80*t]), uses it directly
    // as initial x instead of sampling from RNG.
    bool run_chunk(const float* mu_tc, int T, const float* spk_proj,
                   float temperature, std::vector<float>& mel_out_ct, std::string& err,
                   const float* noise_override = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
