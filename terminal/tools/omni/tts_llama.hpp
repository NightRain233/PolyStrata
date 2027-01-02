// terminal/tools/omni/tts_llama.hpp - MiniCPM-o 5.5 20L Llama TTS semantic-to-S3 code generator.
//
// Pure C++17 header (no Objective-C types). Implementation in tts_llama.mm provides:
//   - Semantic projector (Linear1 + ReLU + Linear2 + L2Norm) + on-demand emb_text merge + Audio BOS
//   - Apple Silicon Metal + MPSMatrixMultiplication (prefill) + simdgroup F16xF32 matvec (decode)
//   - CPU FP32 reference backend (Accelerate cblas_sgemm on Apple, portable C++ fallback elsewhere)
//   - Persistent turn KV cache (n_ctx = 4096) with auto-reset and explicit reset() for barge-in.
#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata_omni {

struct TtsLlamaConfig {
    int n_layers = 20;
    int n_embd = 768;
    int n_ff = 3072;
    int n_head = 12;
    int n_kv_head = 12;
    int head_dim = 64;
    int n_ctx = 4096;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;
    int audio_vocab = 6562;         // 0..6560 valid S3 acoustic tokens, 6561 = Audio EOS
    int audio_eos_token_id = 6561;
    int audio_bos_token_id = 248100;
    int text_eos_token_id = 248101;
    int text_vocab = 248144;
    int llm_hidden_dim = 2048;
    int proj_hidden_dim = 768;
};

struct TtsSampleParams {
    float temp = 0.8f;
    int top_k = 25;
    float min_p = 0.01f;
    float rep_penalty = 1.05f;
    int penalty_last_n = 16;
    bool has_seed = false;
    uint64_t seed = 0;
};

struct TtsStepResult {
    std::vector<int32_t> codes;
    bool hit_eos = false;
    // Populated only when record_logits=true (used by L1 parity tests).
    std::vector<std::vector<float>> step_logits;
};

// Projects n_tok LLM hidden vectors [n_tok, llm_dim] through Linear1 + ReLU + Linear2 + L2Norm:
//   p = linear2(ReLU(linear1(h)))
//   out = p / sqrt(sum(p^2) + 1e-8)
void tts_project_and_l2norm(const float* llm_hidden,
                            int n_tok,
                            int llm_dim,
                            int proj_dim,
                            int out_dim,
                            const float* w1,
                            const float* b1,
                            const float* w2,
                            const float* b2,
                            float* out);

// Applies Keskar/llama.cpp repetition penalty once per unique token in the last `penalty_last_n`
// history entries (logit > 0 ? logit / p : logit * p).
void tts_apply_rep_penalty(float* logits,
                           int vocab_size,
                           const std::vector<int32_t>& history,
                           float rep_penalty,
                           int penalty_last_n);

// Samples one S3 token from logits[0..vocab_size-1].
//   - temp <= 0: strict greedy argmax of raw logits.
//   - temp > 0: rep_penalty -> top_k -> min_p -> temperature softmax -> categorical draw.
int32_t tts_sample_logits(const float* logits,
                          int vocab_size,
                          const TtsSampleParams& params,
                          const std::vector<int32_t>& history,
                          std::mt19937_64& rng);

// Parses STRATA_METAL_AUTOTUNE (nullptr/empty/non-falsy -> true; ASCII case-insensitive 0/off/false/no -> false).
bool tts_metal_autotune_enabled_str(const char* raw) noexcept;

// Queries STRATA_METAL_AUTOTUNE from the process environment (false iff explicitly falsy).
bool tts_metal_autotune_enabled() noexcept;

// Caps Metal KV cache n_ctx to 1024 strictly on <= 18 GiB Apple10 unified memory Macs with autotune enabled
// (frees 180 MiB Metal KV on 16 GiB Apple10 Macs while keeping all other Macs and STRATA_METAL_AUTOTUNE=0 unchanged).
int cap_apple_tight_uma_tts_ctx(int gguf_n_ctx,
                                uint64_t total_mem_bytes,
                                bool has_unified_memory,
                                bool is_apple10,
                                bool autotune_enabled) noexcept;

class TtsLlama {
public:
    TtsLlama();
    ~TtsLlama();
    TtsLlama(const TtsLlama&) = delete;
    TtsLlama& operator=(const TtsLlama&) = delete;

    // Returns true if Metal + MPS device is available on this host.
    static bool metal_available();

    // Returns true if an NVIDIA CUDA device is available in this build.
    static bool cuda_available();

    // Loads TTS 20L Llama GGUF and semantic projector GGUF (if projector_path is empty, falls back
    // to projector_semantic.* inside tts_gguf_path).
    bool load(const std::string& tts_gguf_path,
              const std::string& projector_gguf_path,
              bool use_metal,
              std::string& err);

    // Loads TTS 20L Llama GGUF and semantic projector GGUF onto CUDA.
    bool load_cuda(const std::string& tts_gguf_path,
                   const std::string& projector_gguf_path,
                   std::string& err);

    // Builds a deterministic small synthetic model for L1 unit testing (no GGUF needed).
    bool load_synthetic(const TtsLlamaConfig& cfg, bool use_metal, uint64_t seed, std::string& err);

    // Builds a deterministic small synthetic model on CUDA for L1 unit testing.
    bool load_synthetic_cuda(const TtsLlamaConfig& cfg, uint64_t seed, std::string& err);

    bool is_loaded() const;
    bool using_metal() const;
    bool using_cuda() const;
    size_t gpu_alloc_bytes() const;
    const TtsLlamaConfig& config() const;
    int n_past() const;

    // Clears KV cache (n_past = 0) and repetition penalty history (new turn / barge-in).
    void reset();

    // Runs condition merge (tokens + projected LLM hidden states + optional Text EOS + Audio BOS),
    // prefills the 20L Llama KV cache, and autoregressively generates up to `max_audio_toks` S3 codes
    // (stopping on Audio EOS = 6561 without emitting EOS into result.codes).
    bool step(const int32_t* tok_ids,
              const float* llm_hidden,  // [n_tok, llm_hidden_dim] row-major FP32
              int n_tok,
              int max_audio_toks,
              const TtsSampleParams& sample_params,
              TtsStepResult& result,
              std::string& err,
              bool record_logits = false,
              bool append_text_eos = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata_omni
