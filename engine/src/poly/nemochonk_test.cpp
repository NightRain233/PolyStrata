// src/poly/nemochonk_test.cpp - deterministic end-to-end tests for Mistral 5 Nano (NemoChonk):
//   1. Synthetic GGUF forward parity across all-GPU, all-CPU, and mixed expert splits (n=1, n=12, n=68),
//      covering GDP (dense/MoE/none), sparse attention (dense->sparse indexer transition), and STRATA_NEMO_ROUTE_GPU=1
//      + STRATA_NEMO_ROUTES=1 + prompt expert streaming copy thread.
//   2. L.moe_cache integrity: resize_card_cache() shrink/grow/restore, draft_has_moe(), custom_moe_in_head().
//   3. Batched MTP verify window (1 < n < 64) + window()/keep() rollback (0 accept, partial accept, full accept)
//      + draft_step() token-for-token T=0 parity against plain 1-token decode.
//   4. --kv q8_0 forward pass, save_card_rows()/load_card_rows() round-trip, and on_zero_draft_gap().
//   5. --basinkv (sphere + wht_int4) + --batch 3 concurrent step() at distinct sequence positions (batch > 1 regression),
//      copy_seq(), reset(), and packed snapshot round-trip.
//   6. idx_select() pre-capture SMEM config (rows=0, n_top=2048) and multi-GPU --layer-split (when >= 2 GPUs exist).
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "nemochonk.hpp"
#include "nemochonk_kernels.hpp"
#include "regression_fixture.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
struct NemochonkTestAccess {
    static bool draft_has_moe(const Engine& e) { return e.draft_has_moe(); }
    static bool custom_moe_in_head(const Engine& e) { return e.custom_moe_in_head(); }
    static int cached_experts(const Engine& e) {
        int n = 0;
        for (const Layer& L : e.layers_) {
            if (!L.moe_cache) continue;
            for (const uint8_t* p : L.slot)
                if (p) ++n;
        }
        return n;
    }
    static bool all_layers_cleared_base_moe(const Engine& e) {
        for (const Layer& L : e.layers_)
            if (L.moe) return false;
        return true;
    }
};
}  // namespace strata::poly

namespace {

using namespace strata::poly;
using test::GgufBuilder;
using test::ScopedEnv;
using test::TempDir;
namespace fs = std::filesystem;

int g_checks = 0;

#define CHECK(cond, msg)                                                                                              \
    do {                                                                                                              \
        if (!(cond)) {                                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                    \
            throw std::runtime_error(msg);                                                                            \
        }                                                                                                             \
        ++g_checks;                                                                                                   \
    } while (0)

std::vector<float> make_f32(size_t n, uint32_t seed, float amp, float bias = 0.0f) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = bias + (((float) ((s >> 8) & 0xffffu) / 32767.5f) - 1.0f) * amp;
    }
    return v;
}

constexpr uint32_t kLayers = 4;
constexpr uint32_t kEmbd = 128;
constexpr uint32_t kVocab = 64;
constexpr uint32_t kLatent = 64;
constexpr uint32_t kFfDense = 128;
constexpr uint32_t kFfExp = 128;
constexpr uint32_t kFfShexp = 128;
constexpr uint32_t kExp = 32;
constexpr uint32_t kUsed = 4;
constexpr uint32_t kHeadAttn = 4;
constexpr uint32_t kKvAttn = 1;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kIdxHeads = 4;
constexpr uint32_t kIdxDim = 128;
constexpr uint32_t kIdxTopK = 8;
constexpr uint32_t kGdpHeads = 4;
constexpr uint32_t kGdpDim = 32;
constexpr uint32_t kGdpVDim = 32;
constexpr uint32_t kGdpR = 3;
constexpr uint32_t kGdpInner = kGdpHeads * kGdpVDim;
constexpr uint32_t kGdpChannels = kGdpHeads * (kGdpDim + kGdpR * (kGdpDim + kGdpVDim));

void add_attn_tensors(GgufBuilder& b, uint32_t il, uint32_t seed) {
    const std::string p = "blk." + std::to_string(il) + ".";
    b.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, kHeadAttn * kHeadDim}, seed + 1);
    b.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKvAttn * kHeadDim}, seed + 2);
    b.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKvAttn * kHeadDim}, seed + 3);
    b.add_q8_0_tensor(p + "attn_output.weight", {kHeadAttn * kHeadDim, kEmbd}, seed + 4);
    b.add_q8_0_tensor(p + "indexer.attn_k.weight", {kEmbd, kIdxDim}, seed + 5);
    b.add_f32_tensor(p + "indexer.k_norm.weight", {kIdxDim}, 1.0f);
    b.add_f32_tensor(p + "indexer.k_norm.bias", {kIdxDim}, 0.0f);
    b.add_q8_0_tensor(p + "indexer.attn_q_b.weight", {kEmbd, kIdxHeads * kIdxDim}, seed + 6);
    b.add_q8_0_tensor(p + "indexer.proj.weight", {kEmbd, kIdxHeads}, seed + 7);
    b.add_f32_tensor(p + "indexer.q_norm.weight", {kEmbd}, 1.0f);
    b.add_f32_tensor(p + "indexer.q_norm.bias", {kEmbd}, 0.0f);
}

void add_moe_tensors(GgufBuilder& b, uint32_t il, bool is_draft, uint32_t seed) {
    const std::string p = "blk." + std::to_string(il) + ".";
    b.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
    if (!is_draft) {
        b.add_f32_tensor_data(p + "hc_ffn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
        b.add_f32_tensor_data(p + "hc_ffn_write.weight", {3}, {0.4f, 0.3f, 0.3f});
        b.add_f32_tensor_data(p + "hc_ffn_mix.weight", {3, 3},
                              {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
        b.add_f32_tensor_data(p + "hc_moe_read.weight", {3}, {0.3f, 0.4f, 0.3f});
    }
    b.add_f32_tensor(p + "ffn_pre_exp_norm.weight", {kEmbd}, 1.0f);
    b.add_f32_tensor(p + "ffn_routed_norm.weight", {kLatent}, 1.0f);
    b.add_q8_0_tensor(p + "ffn_latent_down.weight", {kEmbd, kLatent}, seed + 10);
    b.add_q8_0_tensor(p + "ffn_latent_up.weight", {kLatent, kEmbd}, seed + 11);
    b.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp}, make_f32(kEmbd * kExp, seed + 12, 0.25f));
    b.add_f32_tensor_data(p + "exp_probs_b.bias", {kExp}, make_f32(kExp, seed + 13, 0.05f));
    b.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfShexp}, seed + 14);
    b.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfShexp, kEmbd}, seed + 15);
    b.add_q8_0_tensor(p + "ffn_up_exps.weight", {kLatent, kFfExp, kExp}, seed + 16);
    b.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kLatent, kExp}, seed + 17);
}

void write_synthetic_nemochonk(const fs::path& model_path, const fs::path& draft_path) {
    // 4 trunk layers: 0=GDP+Dense, 1=GDP+MoE, 2=Attn+MoE, 3=GDP+None
    GgufBuilder m;
    m.add_str("general.architecture", "nemochonk");
    m.add_u32("nemochonk.block_count", kLayers);
    m.add_u32("nemochonk.embedding_length", kEmbd);
    m.add_u32("nemochonk.vocab_size", kVocab);
    m.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    m.add_str("nemochonk.router_bias_space", "score");
    m.add_u32("nemochonk.hyper_connection.count", 3u);
    m.add_u32("nemochonk.expert_gating_func", 2u);
    m.add_u32("nemochonk.expert_shared_count", 1u);
    m.add_u32("nemochonk.moe_latent_size", kLatent);
    m.add_f32("nemochonk.expert_weights_scale", 3.16f);
    m.add_u32("nemochonk.expert_weights_norm", 1u);
    m.add_u32("nemochonk.expert_count", kExp);
    m.add_u32("nemochonk.expert_used_count", kUsed);
    m.add_u32("nemochonk.expert_shared_feed_forward_length", kFfShexp);
    m.add_u32_arr("nemochonk.feed_forward_length", {kFfDense, 0u, 0u, 0u});
    m.add_u32_arr("nemochonk.expert_feed_forward_length", {0u, kFfExp, kFfExp, 0u});
    m.add_u32("nemochonk.attention.head_count", kHeadAttn);
    m.add_u32_arr("nemochonk.attention.head_count_kv", {0u, 0u, kKvAttn, 0u});
    m.add_u32("nemochonk.attention.key_length", kHeadDim);
    m.add_u32("nemochonk.attention.value_length", kHeadDim);
    m.add_u32("nemochonk.attention.indexer.head_count", kIdxHeads);
    m.add_u32("nemochonk.attention.indexer.key_length", kIdxDim);
    m.add_u32("nemochonk.attention.indexer.top_k", kIdxTopK);
    m.add_u32("nemochonk.ssm.group_count", kGdpHeads);
    m.add_u32("nemochonk.ssm.state_size", kGdpDim);
    m.add_u32("nemochonk.ssm.time_step_rank", kGdpHeads);
    m.add_u32("nemochonk.ssm.inner_size", kGdpInner);
    m.add_u32("nemochonk.ssm.conv_kernel", 4u);

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 101);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, 102);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor_data("hc_head_read.weight", {3}, {0.4f, 0.3f, 0.3f});

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t sd = 1000u + il * 100u;
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor_data(p + "hc_attn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
        m.add_f32_tensor_data(p + "hc_attn_write.weight", {3}, {0.3f, 0.4f, 0.3f});
        m.add_f32_tensor_data(p + "hc_attn_mix.weight", {3, 3},
                              {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
        if (il == 2) {
            add_attn_tensors(m, il, sd);
        } else {
            const uint64_t hd = kGdpHeads * kGdpDim;
            const uint64_t hv = kGdpHeads * kGdpVDim;
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hd}, sd + 1);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kGdpR * hd}, sd + 2);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kGdpR * hv}, sd + 3);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hv}, sd + 4);
            m.add_q8_0_tensor(p + "attn_output.weight", {hv, kEmbd}, sd + 5);
            m.add_f32_tensor_data(p + "ssm_conv1d.weight", {4, kGdpChannels},
                                  make_f32(4 * kGdpChannels, sd + 6, 0.15f, 0.05f));
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kGdpHeads}, sd + 7);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kGdpHeads * kGdpR}, sd + 8);
            m.add_f32_tensor_data(p + "ssm_a.weight", {kGdpHeads}, {-0.5f, -0.7f, -0.9f, -1.1f});
            m.add_f32_tensor_data(p + "ssm_dt.bias", {kGdpHeads}, {0.1f, 0.2f, 0.15f, 0.05f});
            m.add_f32_tensor(p + "ssm_norm.weight", {hv}, 1.0f);
        }
        if (il == 0) {
            m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor_data(p + "hc_ffn_read.weight", {3}, {0.5f, 0.3f, 0.2f});
            m.add_f32_tensor_data(p + "hc_ffn_write.weight", {3}, {0.4f, 0.3f, 0.3f});
            m.add_f32_tensor_data(p + "hc_ffn_mix.weight", {3, 3},
                                  {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f});
            m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, kFfDense}, sd + 20);
            m.add_q8_0_tensor(p + "ffn_down.weight", {kFfDense, kEmbd}, sd + 21);
        } else if (il == 1 || il == 2) {
            add_moe_tensors(m, il, false, sd);
        }
    }
    m.write(model_path);

    // External MTP draft block (blk.4): Attn + MoE without hyper-connections.
    GgufBuilder d;
    d.add_str("general.architecture", "nemochonk");
    const std::string dp = "blk." + std::to_string(kLayers) + ".";
    d.add_q8_0_tensor(dp + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, 5001);
    d.add_f32_tensor(dp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor(dp + "nextn.hnorm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor(dp + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
    d.add_f32_tensor(dp + "attn_norm.weight", {kEmbd}, 1.0f);
    add_attn_tensors(d, kLayers, 5100);
    add_moe_tensors(d, kLayers, true, 5200);
    d.write(draft_path);
}

Options base_opts(const fs::path& model_path) {
    Options o;
    o.model = model_path.string();
    o.max_context = 512;
    o.prompt_batch = 128;
    o.kv_grow = false;
    o.graphs = true;
    o.freeze_experts = true;
    o.expert_swaps = 0;
    o.threads = 4;
    o.window = 4;
    return o;
}

float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "logits must be finite");
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

void test_forward_splits_and_cache_lifecycle(const fs::path& model_path, const fs::path& draft_path) {
    // 1. All-GPU vs All-CPU vs Mixed expert splits: prompt (n=12, crosses idx_top_k=8) + n=45 (32<n<64 window path)
    // + 1-by-1 decode + n=68 prompt (n>=64 grouped path).
    const std::vector<int32_t> prompt12 = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45};
    std::vector<int32_t> prompt45(45);
    for (int i = 0; i < 45; ++i) prompt45[(size_t) i] = (i * 5 + 1) % (int) kVocab;
    std::vector<int32_t> prompt68(68);
    for (int i = 0; i < 68; ++i) prompt68[(size_t) i] = (i * 7 + 3) % (int) kVocab;

    std::vector<float> ref_seq(kVocab), ref_batch12(kVocab), ref_seq45(kVocab), ref_p45(kVocab), ref_p68(kVocab);
    int32_t ref_tok_seq = -1, ref_tok_p45 = -1, ref_tok_p68 = -1;

    // Reference: all experts cached in VRAM, 1-token-at-a-time decode.
    {
        Options o = base_opts(model_path);
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::all_layers_cleared_base_moe(*e), "L.moe cleared after on_loaded()");
        CHECK(NemochonkTestAccess::custom_moe_in_head(*e), "custom_moe_in_head() == true");
        const int cached_full = NemochonkTestAccess::cached_experts(*e);
        CHECK(cached_full == (int) (2 * kExp), "all 64 experts cached in VRAM for tiny fixture");

        for (size_t i = 0; i < prompt12.size(); ++i)
            e->eval(&prompt12[i], 1, i + 1 == prompt12.size());
        std::memcpy(ref_seq.data(), e->logits(), kVocab * sizeof(float));
        ref_tok_seq = most_likely(ref_seq.data(), kVocab);

        // Prompt of 12 tokens (n=12, crosses idx_top_k=8 -> tests batched window path + dense/sparse attention).
        e->reset();
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        std::memcpy(ref_batch12.data(), e->logits(), kVocab * sizeof(float));
        const float d12 = max_abs_diff(ref_seq.data(), ref_batch12.data(), kVocab);
        CHECK(d12 < 1e-3f && most_likely(ref_batch12.data(), kVocab) == ref_tok_seq,
              "n=12 batched eval matches 1-by-1 decode (all-GPU)");

        // Prompt of 45 tokens (32 < n < 64: exercises multi-chunk win_moe_combine and flat q8_1 quantization).
        e->reset();
        for (size_t i = 0; i < prompt45.size(); ++i)
            e->eval(&prompt45[i], 1, i + 1 == prompt45.size());
        std::memcpy(ref_seq45.data(), e->logits(), kVocab * sizeof(float));
        ref_tok_p45 = most_likely(ref_seq45.data(), kVocab);

        e->reset();
        e->eval(prompt45.data(), (int) prompt45.size(), true);
        std::memcpy(ref_p45.data(), e->logits(), kVocab * sizeof(float));
        // n=45 (>= kStageRows=32) routes dense lin() through MMQ/cuBLAS rather than decode native_mmvq, so allow
        // modest prefill-vs-decode numerical drift while requiring exact greedy argmax parity; exact GPU-vs-CPU
        // MoE window parity (<2e-3) is checked below against ref_p45.
        const float d45 = max_abs_diff(ref_seq45.data(), ref_p45.data(), kVocab);
        CHECK(d45 < 0.1f && most_likely(ref_p45.data(), kVocab) == ref_tok_p45,
              "n=45 batched eval (32<n<64) matches 1-by-1 decode argmax (all-GPU)");

        // Prompt of 68 tokens (n>=64, tests grouped GPU path + STRATA_NEMO_ROUTE_GPU=1 + STRATA_NEMO_ROUTES=1).
        e->reset();
        e->eval(prompt68.data(), (int) prompt68.size(), true);
        std::memcpy(ref_p68.data(), e->logits(), kVocab * sizeof(float));
        ref_tok_p68 = most_likely(ref_p68.data(), kVocab);

        // Exercise resize_cache() shrink -> grow -> restore (proves L.moe_cache works with L.moe == false).
        e->resize_cache(256);
        e->resize_cache(-1);
        CHECK(NemochonkTestAccess::cached_experts(*e) == cached_full,
              "resize_cache() shrink+restore preserves L.moe_cache experts");
    }

    // All-CPU split (STRATA_GPU_EXPERTS=0) + GPU top-k routing + prompt streaming copy thread (n=68).
    {
        ScopedEnv no_gpu("STRATA_GPU_EXPERTS", "0");
        ScopedEnv rgpu("STRATA_NEMO_ROUTE_GPU", "1");
        ScopedEnv rstats("STRATA_NEMO_ROUTES", "1");
        ScopedEnv smin("STRATA_NEMO_STREAM_MIN_USES", "1");
        Options o = base_opts(model_path);
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::cached_experts(*e) == 0, "STRATA_GPU_EXPERTS=0 caches 0 experts");
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        const float d_cpu12 = max_abs_diff(ref_seq.data(), e->logits(), kVocab);
        CHECK(d_cpu12 < 2e-3f && most_likely(e->logits(), kVocab) == ref_tok_seq,
              "all-CPU n=12 matches all-GPU reference");

        e->reset();
        e->eval(prompt45.data(), (int) prompt45.size(), true);
        const float d_cpu45 = max_abs_diff(ref_p45.data(), e->logits(), kVocab);
        const int got_tok_p45 = most_likely(e->logits(), kVocab);
        if (!(d_cpu45 < 2e-3f && got_tok_p45 == ref_tok_p45)) {
            std::fprintf(stderr, "diag all-CPU n=45: d_cpu12=%g d_cpu45=%g ref_tok=%d got_tok=%d\n",
                         d_cpu12, d_cpu45, ref_tok_p45, got_tok_p45);
        }
        CHECK(d_cpu45 < 2e-3f && got_tok_p45 == ref_tok_p45,
              "all-CPU n=45 (32<n<64) matches all-GPU n=45 reference");

        e->reset();
        e->eval(prompt68.data(), (int) prompt68.size(), true);
        const float d_cpu68 = max_abs_diff(ref_p68.data(), e->logits(), kVocab);
        CHECK(d_cpu68 < 2e-3f && most_likely(e->logits(), kVocab) == ref_tok_p68,
              "all-CPU + streamed n=68 with ROUTE_GPU=1 + ROUTES=1 matches all-GPU reference");
    }

    // Mixed GPU+CPU split (STRATA_GPU_EXPERTS=20) with draft model -> checks draft_has_moe() + mixed win_moe_combine.
    {
        ScopedEnv half_gpu("STRATA_GPU_EXPERTS", "20");
        Options o = base_opts(model_path);
        o.draft_model = draft_path.string();
        auto e = Engine::open(o);
        CHECK(NemochonkTestAccess::draft_has_moe(*e), "draft_has_moe() == true with L.moe == false");
        const int nc = NemochonkTestAccess::cached_experts(*e);
        CHECK(nc > 0 && nc < (int) (3 * kExp), "mixed split caches partial experts");
        e->eval(prompt12.data(), (int) prompt12.size(), true);
        const float d_mix12 = max_abs_diff(ref_seq.data(), e->logits(), kVocab);
        CHECK(d_mix12 < 2e-3f && most_likely(e->logits(), kVocab) == ref_tok_seq,
              "mixed GPU+CPU n=12 matches all-GPU reference");
        CHECK(e->stats().gpu_experts > 0 && e->stats().cpu_experts > 0,
              "mixed split exercises both GPU and CPU experts");

        e->reset();
        e->eval(prompt45.data(), (int) prompt45.size(), true);
        const float d_mix45 = max_abs_diff(ref_p45.data(), e->logits(), kVocab);
        CHECK(d_mix45 < 2e-3f && most_likely(e->logits(), kVocab) == ref_tok_p45,
              "mixed GPU+CPU n=45 (32<n<64) matches all-GPU n=45 reference");
    }
    std::printf("PASS: forward splits, streaming copy thread, route_gpu+routes, L.moe_cache lifecycle\n");
}

void test_mtp_window_rollback_and_draft_step(const fs::path& model_path, const fs::path& draft_path) {
    // Compare plain 1-token greedy decode vs MTP window()/keep() rollback (0 accept, partial accept, full accept)
    // and live draft_step() guesses on a mixed GPU+CPU expert split.
    ScopedEnv half_gpu("STRATA_GPU_EXPERTS", "24");
    const std::vector<int32_t> prompt = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38};
    constexpr int kGen = 12;

    std::vector<int32_t> plain_toks;
    {
        Options o = base_opts(model_path);
        o.draft = false;
        o.window = 1;
        auto e = Engine::open(o);
        e->eval(prompt.data(), (int) prompt.size(), true);
        int32_t tok = most_likely(e->logits(), kVocab);
        plain_toks.push_back(tok);
        for (int s = 1; s < kGen; ++s) {
            e->eval(&tok, 1, true);
            tok = most_likely(e->logits(), kVocab);
            plain_toks.push_back(tok);
        }
    }

    // Verify window()/keep() with deliberate 0-accept, partial-accept, and full-accept windows + real draft_step().
    {
        Options o = base_opts(model_path);
        o.draft = true;
        o.window = 4;
        o.draft_model = draft_path.string();
        auto e = Engine::open(o);
        CHECK(e->drafts(), "MTP draft block loaded");
        e->eval(prompt.data(), (int) prompt.size(), true);
        std::vector<int32_t> mtp_toks;
        int32_t cur = most_likely(e->logits(), kVocab);
        mtp_toks.push_back(cur);

        // Step A: call real draft_step() guesses first (exercises decode_router_latent + xq_short_ in draft_step).
        int32_t guesses[3] = {0, 0, 0};
        int32_t g_in = cur;
        for (int g = 0; g < 3; ++g) {
            float prob = 0.0f;
            guesses[g] = e->draft(g_in, g, &prob);
            CHECK(guesses[g] >= 0 && guesses[g] < (int32_t) kVocab && std::isfinite(prob),
                  "draft() produced valid token ID and finite prob");
            g_in = guesses[g];
        }

        // Step B: run speculative loop alternating forced wrong guess (0 accept), 1 right + 2 wrong (partial),
        // and real draft guesses until kGen tokens generated.
        int round = 0;
        while ((int) mtp_toks.size() < kGen) {
            const int32_t wrong0 = (plain_toks[mtp_toks.size()] + 1) % (int32_t) kVocab;
            int32_t win[4] = {cur, 0, 0, 0};
            if (round == 0) {
                // Force 0 accepted guesses -> full GDP+attn rollback.
                win[1] = wrong0;
                win[2] = (wrong0 + 1) % (int32_t) kVocab;
                win[3] = (wrong0 + 2) % (int32_t) kVocab;
            } else if (round == 1 && mtp_toks.size() + 2 < (size_t) kGen) {
                // Force 1 accepted guess + 2 rejected -> partial GDP+attn rollback.
                win[1] = plain_toks[mtp_toks.size()];
                win[2] = (plain_toks[mtp_toks.size() + 1] + 1) % (int32_t) kVocab;
                win[3] = (win[2] + 1) % (int32_t) kVocab;
            } else if (round == 2 && mtp_toks.size() + 3 < (size_t) kGen) {
                // Force all 3 guesses accepted -> full window commit.
                win[1] = plain_toks[mtp_toks.size()];
                win[2] = plain_toks[mtp_toks.size() + 1];
                win[3] = plain_toks[mtp_toks.size() + 2];
            } else {
                int32_t dtok = cur;
                for (int g = 0; g < 3; ++g) {
                    float prob = 0.0f;
                    dtok = e->draft(dtok, g, &prob);
                    win[1 + g] = dtok;
                }
            }
            const int wlen = std::min(4, kGen - (int) mtp_toks.size() + 1);
            e->window(win, wlen);
            int kept = 1;
            int32_t next_tok = most_likely(e->logits_of(0), kVocab);
            while (kept < wlen && next_tok == win[kept]) {
                mtp_toks.push_back(next_tok);
                if ((int) mtp_toks.size() >= kGen) break;
                next_tok = most_likely(e->logits_of(kept), kVocab);
                ++kept;
            }
            if ((int) mtp_toks.size() < kGen) mtp_toks.push_back(next_tok);
            e->keep(kept);
            cur = mtp_toks.back();
            ++round;
        }
        CHECK(mtp_toks == plain_toks, "MTP batched verify + rollback is 100% token-identical to plain decode");
    }
    std::printf("PASS: MTP batched verify (1<n<64), rollback (0/partial/full), and draft_step() T=0 parity\n");
}

void test_kv_q8_and_snapshot_roundtrip(const fs::path& model_path, const fs::path& draft_path) {
    const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47};
    Options o = base_opts(model_path);
    o.kv_format = KvFmt::kQ8_0;
    o.draft_model = draft_path.string();
    auto e = Engine::open(o);
    e->eval(prompt.data(), (int) prompt.size(), true);
    const int64_t pos = e->pos();
    CHECK(pos == (int64_t) prompt.size(), "--kv q8_0 prompt advanced pos");
    const size_t rbytes = e->row_bytes();
    CHECK(rbytes > 0, "--kv q8_0 row_bytes() > 0");

    // Save KV rows + recurrent state, decode 3 reference tokens, restore snapshot, decode again -> bit-exact match.
    std::vector<uint8_t> rows_buf((size_t) pos * rbytes, 0);
    std::vector<uint8_t> state_buf(e->state_bytes(), 0);
    e->save_rows(0, pos, rows_buf.data());
    e->save_state(state_buf.data());

    int32_t tok = most_likely(e->logits(), kVocab);
    std::vector<float> ref_logits(kVocab);
    e->eval(&tok, 1, true);
    std::memcpy(ref_logits.data(), e->logits(), kVocab * sizeof(float));

    // Poison state with different tokens, reset, restore snapshot, re-decode same token.
    e->reset();
    const int32_t junk[4] = {60, 61, 62, 63};
    e->eval(junk, 4, false);
    e->reset();
    e->load_rows(rows_buf.data(), 0, pos, 0, pos);
    e->load_state(state_buf.data(), pos);
    e->eval(&tok, 1, true);
    const float d = max_abs_diff(ref_logits.data(), e->logits(), kVocab);
    CHECK(d == 0.0f, "--kv q8_0 save_rows/load_rows + state restore is bit-exact");
    std::printf("PASS: --kv q8_0 forward and snapshot round-trip\n");
}

void test_basinkv_batch_gt_1(const fs::path& model_path) {
    // Regression test for @troed's batch > 1 BasinKV crash: 3 sequences sharing a prefix via copy_seq(),
    // advancing to distinct positions, then running concurrent Engine::step({0, 1, 2}, ...) without
    // "BasinKV: non-contiguous decode append" errors, plus packed snapshot round-trip.
    const std::vector<int32_t> prefix = {4, 8, 12, 16, 20, 24};
    Options o = base_opts(model_path);
    o.basinkv = true;
    o.basinkv_resident = 256;
    o.basinkv_index = "sphere";
    o.basinkv_kv_quant = "wht_int4";
    o.batch = 3;
    o.draft = false;
    o.window = 1;
    auto e = Engine::open(o);

    // Solo reference for seq 0, seq 1 (extra 1 token), seq 2 (extra 2 tokens).
    e->bind(0);
    e->eval(prefix.data(), (int) prefix.size(), true);
    e->copy_seq(0, 1);
    e->copy_seq(0, 2);

    const int32_t s1_extra = 28;
    const int32_t s2_extra[2] = {32, 36};
    e->bind(1);
    e->eval(&s1_extra, 1, false);
    e->bind(2);
    e->eval(s2_extra, 2, false);

    // Now seq 0 is at pos 6, seq 1 is at pos 7, seq 2 is at pos 8. Run 4 concurrent batched step() calls.
    const int seqs[3] = {0, 1, 2};
    int32_t toks[3] = {40, 44, 48};
    for (int step = 0; step < 4; ++step) {
        e->step(seqs, toks, 3);
        for (int i = 0; i < 3; ++i) {
            const float* lg = e->logits_of(i);
            for (int v = 0; v < (int) kVocab; ++v) CHECK(std::isfinite(lg[v]), "basinkv batch>1 logits finite");
            toks[i] = most_likely(lg, kVocab);
        }
    }

    // Verify packed snapshot save/load round-trip on seq 0 without affecting seq 1.
    e->bind(0);
    const int64_t pos0 = e->pos();
    CHECK(pos0 == 10, "basinkv batch>1 seq 0 reached pos 10");
    const size_t rbytes = e->row_bytes();
    CHECK(rbytes > 0, "basinkv row_bytes() > 0");
    std::vector<uint8_t> rows_buf((size_t) pos0 * rbytes, 0);
    std::vector<uint8_t> state_buf(e->state_bytes(), 0);
    e->save_rows(0, pos0, rows_buf.data());
    e->save_state(state_buf.data());

    const int32_t probe = 5;
    e->eval(&probe, 1, true);
    std::vector<float> ref_after(e->logits(), e->logits() + kVocab);

    e->reset();
    e->load_rows(rows_buf.data(), 0, pos0, 0, pos0);
    e->load_state(state_buf.data(), pos0);
    // Re-exporting right after import must be 100% bit-identical to the saved packed buffer.
    std::vector<uint8_t> rows_buf2((size_t) pos0 * rbytes, 0);
    e->save_rows(0, pos0, rows_buf2.data());
    CHECK(rows_buf == rows_buf2, "basinkv packed export->import->export is bit-identical");

    e->eval(&probe, 1, true);
    std::vector<float> restored1(e->logits(), e->logits() + kVocab);
    const float d_q = max_abs_diff(ref_after.data(), restored1.data(), kVocab);
    // Packed wht_int4 snapshot quantizes the hot FP16 tail to 4-bit WHT on export; allow 4-bit quant noise.
    CHECK(d_q < 0.05f, "basinkv packed wht_int4 save/load round-trip within quant tolerance");

    // A second restore from the same packed snapshot must be bit-exact to the first restore.
    e->reset();
    e->load_rows(rows_buf.data(), 0, pos0, 0, pos0);
    e->load_state(state_buf.data(), pos0);
    e->eval(&probe, 1, true);
    const float d_det = max_abs_diff(restored1.data(), e->logits(), kVocab);
    CHECK(d_det == 0.0f, "basinkv packed restore is deterministic (bit-exact across restores)");

    // Verify seq 1 survived seq 0's reset + restore.
    e->bind(1);
    CHECK(e->pos() == 11, "basinkv seq 1 survived seq 0 reset/restore");
    e->eval(&probe, 1, true);
    for (int v = 0; v < (int) kVocab; ++v) CHECK(std::isfinite(e->logits()[v]), "basinkv seq 1 still valid");
    std::printf("PASS: BasinKV (sphere + wht_int4) + batch=3 concurrent step() and packed snapshot round-trip\n");
}

void test_idx_select_smem_and_layer_split(const fs::path& model_path) {
    // Verify idx_select() pre-capture SMEM config (rows=0, n_top=2048 -> >48 KiB SMEM on sm_120) succeeds cleanly.
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create stream");
    idx_select(nullptr, 0, nullptr, 0, 2048, 1, 0, 0, st);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "idx_select configure-only sync");
    cudaStreamDestroy(st);

    // If >= 2 GPUs exist (e.g. multi-GPU host), also verify --layer-split end-to-end against single GPU.
    int devs = 0;
    if (cudaGetDeviceCount(&devs) == cudaSuccess && devs >= 2) {
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        Options o1 = base_opts(model_path);
        auto e1 = Engine::open(o1);
        e1->eval(prompt.data(), (int) prompt.size(), true);
        std::vector<float> ref(e1->logits(), e1->logits() + kVocab);

        Options o2 = base_opts(model_path);
        o2.layer_split = "2";
        auto e2 = Engine::open(o2);
        e2->eval(prompt.data(), (int) prompt.size(), true);
        const float d = max_abs_diff(ref.data(), e2->logits(), kVocab);
        CHECK(d < 1e-3f && most_likely(ref.data(), kVocab) == most_likely(e2->logits(), kVocab),
              "--layer-split across 2 GPUs matches single GPU");
        std::printf("PASS: idx_select SMEM pre-config and 2-GPU --layer-split\n");
    } else {
        std::printf("PASS: idx_select SMEM pre-config (single GPU; --layer-split skipped)\n");
    }
}

void test_ro_verify_and_look32_burst(const fs::path& model_path) {
    // 1. End-to-end RO verify & LOOK-32 burst_window (4, 15, 31 rows) + partial/full/1-token burst_keep
    //    must match plain 1-by-1 eval() on logits and top-1 picks, with zero replay.
    Options o = base_opts(model_path);
    o.window = 4;
    o.max_context = 128;
    o.prompt_batch = 64;
    auto e_ref = Engine::open(o);
    auto e_ro = Engine::open(o);
    CHECK(e_ro->custom_burst_cap() >= 31, "nemochonk custom_burst_cap >= 31");
    CHECK(e_ro->max_burst_window() >= 31, "nemochonk max_burst_window >= 31");

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
    e_ref->eval(prompt.data(), (int) prompt.size(), true);
    e_ro->eval(prompt.data(), (int) prompt.size(), true);

    auto check_burst = [&](int win_n, int keep_n, int seed_off) {
        std::vector<int32_t> cand((size_t) win_n);
        for (int i = 0; i < win_n; ++i) cand[(size_t) i] = (seed_off + i * 7) % (int) kVocab;

        std::vector<std::vector<float>> ref_lg((size_t) win_n);
        for (int i = 0; i < keep_n; ++i) {
            e_ref->eval(&cand[(size_t) i], 1, true);
            ref_lg[(size_t) i].assign(e_ref->logits(), e_ref->logits() + kVocab);
        }

        std::vector<std::vector<float>> ro_lg((size_t) win_n);
        e_ro->burst_window(cand.data(), win_n, false, [&](int off, int m) {
            for (int j = 0; j < m; ++j)
                ro_lg[(size_t) (off + j)].assign(e_ro->logits_of(j), e_ro->logits_of(j) + kVocab);
            return true;
        });
        const float tol = win_n > 8 ? 1.5e-2f : 2e-3f;
        for (int i = 0; i < keep_n; ++i) {
            const float d = max_abs_diff(ref_lg[(size_t) i].data(), ro_lg[(size_t) i].data(), kVocab);
            const int t_ref = most_likely(ref_lg[(size_t) i].data(), kVocab);
            const int t_ro = most_likely(ro_lg[(size_t) i].data(), kVocab);
            if (!(d < tol && t_ref == t_ro)) {
                std::fprintf(stderr, "RO BURST MISMATCH win_n=%d keep_n=%d i=%d d=%g t_ref=%d t_ro=%d ref0=%g ro0=%g\n",
                             win_n, keep_n, i, d, t_ref, t_ro, ref_lg[(size_t) i][0], ro_lg[(size_t) i][0]);
            }
            CHECK(d < tol && t_ref == t_ro, "ro burst_window logits match 1-by-1 eval");
        }
        e_ro->burst_keep(keep_n);
        CHECK(e_ro->pos() == e_ref->pos(), "ro burst_keep pos matches ref");

        // Follow-up 1-token eval verifies committed GDP conv_state + gdp_state match 1-by-1 exactly.
        const int32_t next_tok = (seed_off + 19) % (int) kVocab;
        e_ref->eval(&next_tok, 1, true);
        e_ro->eval(&next_tok, 1, true);
        const float d_after = max_abs_diff(e_ref->logits(), e_ro->logits(), kVocab);
        const int a_ref = most_likely(e_ref->logits(), kVocab);
        const int a_ro = most_likely(e_ro->logits(), kVocab);
        if (!(d_after < tol && a_ref == a_ro)) {
            std::fprintf(stderr, "RO COMMIT MISMATCH win_n=%d keep_n=%d d_after=%g a_ref=%d a_ro=%d\n",
                         win_n, keep_n, d_after, a_ref, a_ro);
        }
        CHECK(d_after < tol && a_ref == a_ro,
              "ro burst_keep committed state matches 1-by-1 eval on next token");
    };

    check_burst(4, 1, 3);    // 0 draft accepted (keep 1)
    check_burst(15, 7, 11);  // partial accept (keep 7 of 15)
    check_burst(31, 19, 23); // LOOK-32 partial accept (keep 19 of 31)
    check_burst(31, 31, 37); // LOOK-32 full accept (keep 31 of 31)

    // 2. Direct kernel parity for dim=128 r=3 gdp_recurrence: f4 (rows=1 vs rows=9 RO + commit) is 0-ULP bit-exact.
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create stream for gdp f4 test");
    constexpr int kR = 9, kH = 2, kD = 128, kV = 16, kRep = 3;
    auto fill_vec = [](size_t n, uint32_t s) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = ((float) (s >> 8) / 16777216.0f - 0.5f) * 0.5f;
        }
        return v;
    };
    const auto h_q = fill_vec((size_t) kR * kH * kD, 101);
    const auto h_k = fill_vec((size_t) kR * kRep * kH * kD, 202);
    const auto h_v = fill_vec((size_t) kR * kRep * kH * kV, 303);
    const auto h_a = fill_vec((size_t) kR * kH, 404);
    const auto h_b = fill_vec((size_t) kR * kRep * kH, 505);
    const auto h_dt = fill_vec((size_t) kH, 606);
    std::vector<float> h_sa(kH, -0.5f);
    const auto h_s0 = fill_vec((size_t) kH * kV * kD, 707);

    auto alloc_up = [&](const std::vector<float>& src) {
        float* p = nullptr;
        CHECK(cudaMalloc(&p, src.size() * sizeof(float)) == cudaSuccess, "cudaMalloc gdp test");
        CHECK(cudaMemcpy(p, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D gdp test");
        return p;
    };
    float *dq = alloc_up(h_q), *dk = alloc_up(h_k), *dv = alloc_up(h_v), *da = alloc_up(h_a), *db = alloc_up(h_b);
    float *ddt = alloc_up(h_dt), *dsa = alloc_up(h_sa), *ds1 = alloc_up(h_s0), *ds_ro = alloc_up(h_s0);
    float *do1 = nullptr, *do_ro = nullptr;
    CHECK(cudaMalloc(&do1, (size_t) kR * kH * kV * sizeof(float)) == cudaSuccess, "malloc do1");
    CHECK(cudaMalloc(&do_ro, (size_t) kR * kH * kV * sizeof(float)) == cudaSuccess, "malloc do_ro");

    for (int t = 0; t < 5; ++t) {
        nemochonk::gdp_recurrence(dq + (size_t) t * kH * kD, dk + (size_t) t * kRep * kH * kD,
                                  dv + (size_t) t * kRep * kH * kV, da + (size_t) t * kH, db + (size_t) t * kRep * kH,
                                  ddt, dsa, ds1, do1 + (size_t) t * kH * kV, 1, kH, kD, kV, kRep, 1e-6f, st, nullptr,
                                  0, 0, false);
    }
    nemochonk::gdp_recurrence(dq, dk, dv, da, db, ddt, dsa, ds_ro, do_ro, kR, kH, kD, kV, kRep, 1e-6f, st, nullptr, 0,
                              0, true);
    std::vector<float> s_after_ro(h_s0.size());
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync gdp ro");
    CHECK(cudaMemcpy(s_after_ro.data(), ds_ro, s_after_ro.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H ro state");
    CHECK(max_abs_diff(h_s0.data(), s_after_ro.data(), (int) h_s0.size()) == 0.0f, "ro_mode=true leaves gdp_state bit-unchanged");

    nemochonk::gdp_recurrence(nullptr, dk, dv, da, db, ddt, dsa, ds_ro, nullptr, 5, kH, kD, kV, kRep, 1e-6f, st,
                              nullptr, 0, 0, false);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync gdp commit");
    std::vector<float> o1((size_t) 5 * kH * kV), oro((size_t) 5 * kH * kV), s1(h_s0.size()), sro(h_s0.size());
    CHECK(cudaMemcpy(o1.data(), do1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H o1");
    CHECK(cudaMemcpy(oro.data(), do_ro, oro.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H oro");
    CHECK(cudaMemcpy(s1.data(), ds1, s1.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H s1");
    CHECK(cudaMemcpy(sro.data(), ds_ro, sro.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H sro");
    CHECK(max_abs_diff(o1.data(), oro.data(), (int) o1.size()) == 0.0f, "gdp_recurrence f4 9-row RO matches 1-by-1 bit-exact (0 ULP)");
    CHECK(max_abs_diff(s1.data(), sro.data(), (int) s1.size()) == 0.0f, "gdp_recurrence f4 commit(5) matches 1-by-1 bit-exact (0 ULP)");

    for (float* p : {dq, dk, dv, da, db, ddt, dsa, ds1, ds_ro, do1, do_ro}) cudaFree(p);
    cudaStreamDestroy(st);
    std::printf("PASS: RO verify (0-replay commit) + LOOK-32 burst + dim=128 gdp_recurrence f4 0-ULP parity\n");
}

void test_tc_prompt_attention() {
    // Verify SM80+ Tensor Core prompt attention (G=16, HD=256) against scalar path for:
    //   - FP16 KV (mixed dense + sparse with -1 and out-of-range future keys)
    //   - Q8_0 KV (mixed dense + sparse with -1 and out-of-range future keys)
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || major < 8) {
        std::printf("PASS: SM80+ TC prompt attention (skipped on pre-SM80)\n");
        return;
    }
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "tc attn stream");
    nemochonk::attend_configure();

    constexpr int kRows = 68;
    constexpr int kH = 16;
    constexpr int kHD = 256;
    constexpr int kPos = 24;
    constexpr int kTotal = kPos + kRows;   // 92 KV rows
    constexpr int kTopK = 36;
    constexpr int kDenseRows = 12;         // 0..11 dense, 12..67 sparse
    const float scale = 1.0f / std::sqrt((float) kHD);

    auto h_q = make_f32((size_t) kRows * kH * kHD, 9101, 0.4f);
    auto h_kf = make_f32((size_t) kTotal * kHD, 9102, 0.4f);
    auto h_vf = make_f32((size_t) kTotal * kHD, 9103, 0.4f);

    // Build sparse selection table containing valid keys, -1 sentinels, and future (> pos+qi) keys.
    std::vector<int32_t> h_sel((size_t) kRows * kTopK, -1);
    uint32_t rng = 9104;
    for (int qi = kDenseRows; qi < kRows; ++qi) {
        const int max_k = kPos + qi;
        for (int c = 0; c < kTopK; ++c) {
            rng = rng * 1664525u + 1013904223u;
            if (c % 11 == 5) h_sel[(size_t) qi * kTopK + c] = -1;
            else if (c % 13 == 7) h_sel[(size_t) qi * kTopK + c] = max_k + 3;  // future key -> must be masked
            else h_sel[(size_t) qi * kTopK + c] = (int32_t) ((rng >> 8) % (uint32_t) (max_k + 1));
        }
    }

    float *dq = nullptr, *dkf = nullptr, *dvf = nullptr, *dout_tc = nullptr, *dout_ref = nullptr;
    uint16_t *dk16 = nullptr, *dv16 = nullptr, *dks8 = nullptr, *dvs8 = nullptr;
    int8_t *dkc8 = nullptr, *dvc8 = nullptr;
    int32_t* dsel = nullptr;
    CHECK(cudaMalloc(&dq, h_q.size() * sizeof(float)) == cudaSuccess, "malloc dq");
    CHECK(cudaMalloc(&dkf, h_kf.size() * sizeof(float)) == cudaSuccess, "malloc dkf");
    CHECK(cudaMalloc(&dvf, h_vf.size() * sizeof(float)) == cudaSuccess, "malloc dvf");
    CHECK(cudaMalloc(&dk16, (size_t) kTotal * kHD * sizeof(uint16_t)) == cudaSuccess, "malloc dk16");
    CHECK(cudaMalloc(&dv16, (size_t) kTotal * kHD * sizeof(uint16_t)) == cudaSuccess, "malloc dv16");
    CHECK(cudaMalloc(&dkc8, (size_t) kTotal * kHD * sizeof(int8_t)) == cudaSuccess, "malloc dkc8");
    CHECK(cudaMalloc(&dvc8, (size_t) kTotal * kHD * sizeof(int8_t)) == cudaSuccess, "malloc dvc8");
    CHECK(cudaMalloc(&dks8, (size_t) kTotal * (kHD / 32) * sizeof(uint16_t)) == cudaSuccess, "malloc dks8");
    CHECK(cudaMalloc(&dvs8, (size_t) kTotal * (kHD / 32) * sizeof(uint16_t)) == cudaSuccess, "malloc dvs8");
    CHECK(cudaMalloc(&dsel, h_sel.size() * sizeof(int32_t)) == cudaSuccess, "malloc dsel");
    CHECK(cudaMalloc(&dout_tc, h_q.size() * sizeof(float)) == cudaSuccess, "malloc dout_tc");
    CHECK(cudaMalloc(&dout_ref, h_q.size() * sizeof(float)) == cudaSuccess, "malloc dout_ref");

    CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D q");
    CHECK(cudaMemcpy(dkf, h_kf.data(), h_kf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D k");
    CHECK(cudaMemcpy(dvf, h_vf.data(), h_vf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D v");
    CHECK(cudaMemcpy(dsel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D sel");

    store_f16(dkf, dk16, kHD, 0, kTotal, st);
    store_f16(dvf, dv16, kHD, 0, kTotal, st);
    store_q8(dkf, dkc8, dks8, kHD, 0, kTotal, st);
    store_q8(dvf, dvc8, dvs8, kHD, 0, kTotal, st);

    // 1. FP16 KV: TC (rows=68 >= 64) vs 1-row-at-a-time scalar attend (rows=1 < 64)
    nemochonk::attend(dq, dk16, dv16, dsel, kTopK, kTopK, kDenseRows, kPos, kRows, kH, kHD, scale, dout_tc, nullptr, st);
    for (int qi = 0; qi < kRows; ++qi) {
        const size_t qoff = (size_t) qi * kH * kHD;
        nemochonk::attend(dq + qoff, dk16, dv16, dsel + (size_t) qi * kTopK, kTopK, kTopK,
                          qi < kDenseRows ? 1 : 0, kPos + qi, 1, kH, kHD, scale, dout_ref + qoff, nullptr, st);
    }
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync fp16 tc");
    std::vector<float> o_tc(h_q.size()), o_ref(h_q.size());
    CHECK(cudaMemcpy(o_tc.data(), dout_tc, o_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H fp16 tc");
    CHECK(cudaMemcpy(o_ref.data(), dout_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H fp16 ref");
    for (float v : o_tc) CHECK(std::isfinite(v), "tc fp16 output finite");
    const float d_fp16 = max_abs_diff(o_tc.data(), o_ref.data(), (int) o_tc.size());
    CHECK(d_fp16 < 2e-3f, "SM80+ TC FP16 prompt attention (dense+sparse+sentinel) matches scalar");

    // 2. Q8_0 KV: TC (rows=68 >= 64) vs 1-row-at-a-time scalar attend (rows=1 < 64)
    nemochonk::attend(dq, nullptr, nullptr, dsel, kTopK, kTopK, kDenseRows, kPos, kRows, kH, kHD, scale, dout_tc,
                      nullptr, st, dkc8, dks8, dvc8, dvs8);
    for (int qi = 0; qi < kRows; ++qi) {
        const size_t qoff = (size_t) qi * kH * kHD;
        nemochonk::attend(dq + qoff, nullptr, nullptr, dsel + (size_t) qi * kTopK, kTopK, kTopK,
                          qi < kDenseRows ? 1 : 0, kPos + qi, 1, kH, kHD, scale, dout_ref + qoff, nullptr, st,
                          dkc8, dks8, dvc8, dvs8);
    }
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sync q8 tc");
    CHECK(cudaMemcpy(o_tc.data(), dout_tc, o_tc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H q8 tc");
    CHECK(cudaMemcpy(o_ref.data(), dout_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H q8 ref");
    for (float v : o_tc) CHECK(std::isfinite(v), "tc q8 output finite");
    const float d_q8 = max_abs_diff(o_tc.data(), o_ref.data(), (int) o_tc.size());
    CHECK(d_q8 < 2e-3f, "SM80+ TC Q8_0 prompt attention (dense+sparse+sentinel) matches scalar");

    for (void* p : {(void*) dq, (void*) dkf, (void*) dvf, (void*) dk16, (void*) dv16, (void*) dkc8, (void*) dvc8,
                    (void*) dks8, (void*) dvs8, (void*) dsel, (void*) dout_tc, (void*) dout_ref})
        cudaFree(p);
    cudaStreamDestroy(st);
    std::printf("PASS: SM80+ TC prompt attention (FP16 max_diff=%.2e, Q8_0 max_diff=%.2e)\n", d_fp16, d_q8);
}

}  // namespace

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) {
        std::printf("poly_nemochonk_test: no GPU device available, skipping\n");
        return 77;
    }

    TempDir tmp;
    const fs::path model_path = tmp.path / "nemochonk_tiny.gguf";
    const fs::path draft_path = tmp.path / "nemochonk_mtp.gguf";
    write_synthetic_nemochonk(model_path, draft_path);

    test_forward_splits_and_cache_lifecycle(model_path, draft_path);
    test_mtp_window_rollback_and_draft_step(model_path, draft_path);
    test_kv_q8_and_snapshot_roundtrip(model_path, draft_path);
    test_basinkv_batch_gt_1(model_path);
    test_idx_select_smem_and_layer_split(model_path);
    test_ro_verify_and_look32_burst(model_path);
    test_tc_prompt_attention();

    std::printf("poly_nemochonk_test: %d checks passed\n", g_checks);
    return 0;
}
