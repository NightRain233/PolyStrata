// src/poly/muse_glimmer_test_common.hpp - Shared synthetic GGUF / DFlash2 fixtures,
// CPU FP64 reference, RAII guards, and common helpers for split Muse-Glimmer test suites.
// Keep this shared header strictly free of heavy standard headers (<chrono>, <regex>,
// <filesystem>, <iostream>, nvtx3/*); all filesystem and heavy helpers live in .cpp.
#pragma once

#include "cuda_hw_topo.hpp"
#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "gguf_types.hpp"
#include "muse_glimmer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace strata::poly {

struct SaveExtraOnlyTestAccess {
    static size_t extra_bytes(const MuseGlimmer& m) { return m.extra_bytes(); }
    static void save_extra_only(MuseGlimmer& m, uint8_t* dst) { m.save_extra_only(dst); }
    static void restore_extra_only(MuseGlimmer& m, const uint8_t* src, int64_t pos) {
        m.restore_extra_only(src, pos);
    }
    static bool burst_needs_extra(const MuseGlimmer& m, int t) { return m.burst_needs_extra(t); }
    static int ring(const MuseGlimmer& m) { return m.ring_; }
    static int keep(const MuseGlimmer& m) { return m.keep_; }
    static int n_swa(const MuseGlimmer& m) { return m.n_swa_; }
    static int n_full(const MuseGlimmer& m) { return m.n_full_; }
    static bool kv_cow_on() noexcept { return MuseGlimmer::kv_cow_on(); }
    static bool pack_prefill_enabled() noexcept { return MuseGlimmer::pack_prefill_enabled(); }
    static bool nvfp4_prefill_dirty(const MuseGlimmer& m) noexcept { return m.nvfp4_prefill_dirty_; }
    static bool flash128_v2_dirty(const MuseGlimmer& m) noexcept { return m.flash128_v2_dirty_; }
    static const void* d_tok_embd(const MuseGlimmer& m) noexcept { return m.d_tok_embd_; }
    static bool step_captures_taps(const MuseGlimmer& m) noexcept { return m.step_captures_taps(); }
#if defined(STRATA_POLY_MUSE_CUDA_CO_DF2)
    static const float* co_df2_dev_buf(const MuseGlimmer& m) noexcept { return m.co_df2_dev_buf_; }
    static size_t co_df2_dev_cap_rows(const MuseGlimmer& m) noexcept { return m.co_df2_dev_cap_rows_; }
    static void call_on_co_read_begin(MuseGlimmer& m, int lead, int64_t lead_pos0, int lead_n,
                                      const Engine::CoRead* co, int n_co) {
        m.on_co_read_begin(lead, lead_pos0, lead_n, co, n_co);
    }
    static void call_on_co_read_abort(MuseGlimmer& m) { m.on_co_read_abort(); }
#endif
    static const int32_t* d_tok_ids(const MuseGlimmer& m) noexcept { return m.d_tok_ids_; }
    static const int32_t* h_tok_ids(const MuseGlimmer& m) noexcept { return m.h_tok_ids_; }
    static int tok_ids_cap(const MuseGlimmer& m) noexcept { return m.tok_ids_cap_; }
    static float embed_scale(const MuseGlimmer& m) noexcept { return m.embed_scale(); }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    static void eval_attn_rows_contig(MuseGlimmer& m, int seq, const int32_t* tokens, int count,
                                      std::vector<float>& last_logits);
#endif
};

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
namespace cuda_detail {
struct CudaHwTopo;
}  // namespace cuda_detail
#endif

namespace muse_test {

#define CHECK(cond, msg)                                                                                            \
    do {                                                                                                            \
        if (!(cond)) {                                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                  \
            throw std::runtime_error(msg);                                                                          \
        }                                                                                                           \
    } while (0)

// Pageable H2D cudaMemcpy returns before DMA finishes on legacy stream 0; sync stream 0 so non-blocking streams
// (e.g. DFlash2Drafter::stream()) never race with in-flight uploads.
inline bool h2d_sync(void* dst, const void* src, size_t bytes) {
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaStreamSynchronize(nullptr) == cudaSuccess;
}

std::string join_path(const std::string& dir, const std::string& name);
void ensure_dir(const std::string& dir);

class TempDir {
public:
    explicit TempDir(const char* name);
    ~TempDir();
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const std::string& path() const noexcept { return path_; }
    std::string child(const std::string& rel) const { return join_path(path_, rel); }

private:
    std::string path_;
};

struct ScopedEnvVar {
    std::string key;
    std::string old_val;
    bool had = false;
    static void put(const char* k, const char* v);
    ScopedEnvVar(const char* k, const char* v);
    ~ScopedEnvVar();
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
struct ScopedCudaAutotuneOverride {
    explicit ScopedCudaAutotuneOverride(int mode);
    ~ScopedCudaAutotuneOverride();
    ScopedCudaAutotuneOverride(const ScopedCudaAutotuneOverride&) = delete;
    ScopedCudaAutotuneOverride& operator=(const ScopedCudaAutotuneOverride&) = delete;
};

struct ScopedCudaTopoOverride {
    explicit ScopedCudaTopoOverride(const cuda_detail::CudaHwTopo* topo);
    ~ScopedCudaTopoOverride();
    ScopedCudaTopoOverride(const ScopedCudaTopoOverride&) = delete;
    ScopedCudaTopoOverride& operator=(const ScopedCudaTopoOverride&) = delete;
};

struct MuseP15OverrideGuard {
    MuseP15OverrideGuard() = default;
    ~MuseP15OverrideGuard();
    MuseP15OverrideGuard(const MuseP15OverrideGuard&) = delete;
    MuseP15OverrideGuard& operator=(const MuseP15OverrideGuard&) = delete;
};

bool p15_cuda_sm80_ok();
#endif

class MiniGguf {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;
    static constexpr uint32_t kTypeQ4_K = 12;
    static constexpr uint32_t kTypeBF16 = 30;

    void add_u32(const std::string& k, uint32_t v);
    void add_f32(const std::string& k, float v);
    void add_str(const std::string& k, const std::string& v);
    void add_bool_arr(const std::string& k, const std::vector<uint8_t>& v);
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals);
    void add_bf16_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals);
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals);
    void add_q4_k_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals);
    void add_raw_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type, std::vector<uint8_t> raw);
    void write(const std::string& path) const;

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;
};

std::vector<float> make_weights(size_t n, uint32_t seed, float scale, float bias = 0.f);

struct MuseSpec {
    std::string arch = "muse-glimmer";
    int n_layer = 4;
    int n_embd = 192;
    int n_ff = 384;
    int n_head = 16;
    int n_kv = 1;       // 16:1 GQA
    int head_dim = 64;  // q_dim = 1024 != n_embd = 192
    int n_rot = 64;
    int n_vocab = 64;
    int window = 8;
    float freq_base = 500000.f;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float logit_scale = 0.2f;
    float softcap = 20.0f;
    std::vector<uint8_t> swa_pattern = {1, 1, 1, 0};
    bool fused_qkv = false;
    bool omit_swa_pattern = false;
    bool q8_weights = false;
    bool q4_k_weights = false;
};

struct MuseWeights {
    MuseSpec sp;
    std::vector<float> tok_embd;   // [n_vocab, n_embd]
    std::vector<float> out_norm;   // [n_embd]
    std::vector<float> output;     // [n_vocab, n_embd]
    struct LayerW {
        std::vector<float> attn_norm, post_attn, ffn_norm, post_ffn;
        std::vector<float> q_norm, k_norm;
        std::vector<float> wq, wk, wv, wgate, wo;
        std::vector<float> ffn_gate, ffn_up, ffn_down;
    };
    std::vector<LayerW> layers;
};

MuseWeights generate_muse_weights(const MuseSpec& sp, uint32_t seed);
void write_muse_gguf(const std::string& path, const MuseWeights& w);
MuseSpec make_p15_muse_spec();

struct CpuRef {
    static std::vector<double> rms_norm(const std::vector<double>& x, const std::vector<float>* w, double eps);
    static std::vector<double> matvec(const std::vector<float>& W, int n_in, int n_out,
                                      const std::vector<double>& x);
    static void head_norm_and_rope(std::vector<double>& v, int n_heads, int dim, const std::vector<float>& wn,
                                   bool apply_rope, int n_rot, double freq_base, int pos, double eps);
    static std::vector<std::vector<double>> run(const MuseWeights& w, const std::vector<int32_t>& tokens,
                                                const Image* img = nullptr);
};

float max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref);
float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b);
int32_t argmax_of(const std::vector<float>& v);
std::vector<float> read_logits(Engine& e);
std::vector<float> read_logits_of(Engine& e, int i);
void read_chunked(Engine& e, const int32_t* toks, int n);

void write_safetensors_bf16(
    const std::string& path,
    const std::vector<std::tuple<std::string, std::vector<int64_t>, std::vector<uint16_t>>>& ts);

void build_synthetic_df2_dir(const std::string& dir, int n_embd, int n_vocab, int block_size,
                             const std::vector<int>& taps, uint32_t seed,
                             std::unordered_map<std::string, std::vector<double>>* ref_weights = nullptr,
                             int num_heads = 4, int num_kv_heads = 2, int inter = 512, int grp = 32,
                             int sliding_window = 128);

std::vector<double> df2_wide_cpu_ref_final_hidden(
    const std::unordered_map<std::string, std::vector<double>>& w,
    int H, int I, int NH, int NKV, int B, int grp, int win, double theta, double eps,
    const std::vector<float>& ctx_taps, int n_ctx, int pos0,
    const std::vector<float>& emb_anchor, const std::vector<float>& emb_mask);

std::vector<uint8_t> make_kquant_bytes(int type, int n_rows, int n_in, uint32_t seed);
float f16_to_f32_cpu(uint16_t h);
void dequant_row_cpu(int type, const uint8_t* base, int row, int n_in, std::vector<float>& out);

struct SliceStats {
    double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    size_t n = 0;
    void add(double a, double b) {
        const double d = a - b;
        mse += d * d;
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_abs = std::max(max_abs, std::fabs(d));
        ++n;
    }
    double rmse() const { return std::sqrt(mse / std::max<size_t>(n, 1)); }
    double cos() const { return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12); }
};

struct WideB16Fixture {
    static constexpr int H = 3584;
    static constexpr int I = 512;
    static constexpr int NH = 8;
    static constexpr int NKV = 2;
    static constexpr int B = 16;
    static constexpr int V = 64;
    static constexpr int GRP = 32;
    static constexpr int n_ctx = 12;
    static constexpr int32_t anchor_tok = 7;

    std::vector<int> taps = {0, 1};
    std::string df2_dir;
    std::string gguf;
    MuseWeights w;
    std::unordered_map<std::string, std::vector<double>> ref_w;
    std::vector<float> ctx_taps;
    std::vector<float> emb_table;
    std::vector<float> head_f32;
    std::vector<int32_t> prompt;
    float* d_head = nullptr;
    float* d_taps = nullptr;

    explicit WideB16Fixture(const std::string& tmp, bool build_gguf = true);
    ~WideB16Fixture();
    WideB16Fixture(const WideB16Fixture&) = delete;
    WideB16Fixture& operator=(const WideB16Fixture&) = delete;
};

int run_muse_test_main(const char* suite_name, void (*fn)(const std::string& tmp));

}  // namespace muse_test
}  // namespace strata::poly
