// src/poly/dflash2_batch_wide_test.cu - Standalone unit, parity, graph-cache, and micro-timing tests for
// opt-in CUDA graphed wide batched DFlash2 (STRATA_POLY_CUDA_BATCH_DF2_WIDE).
//
// Modes:
//   1. No arguments (CTest): runs policy checks + CUDA SM80+ kernel parity (attn_part_tc_batch,
//      kv_ring_slots_indirect, single-launch native_quantize_q8_1) + synthetic-weight DFlash2Drafter::draft_slots
//      ON vs OFF parity, dynamic cap_slots allocation checks, and slot-permutation zero-recapture graph hit checks.
//      Returns 77 if no CUDA SM80+ GPU is available.
//   2. --bench [--model-dir DIR] [--iters N]: runs draft_slots micro-timing at C=8 and C=16 (W=3, W=7) comparing
//      wide=OFF vs wide=ON with real weights (if --model-dir is given) or a full-sized synthetic fixture.
#include "batch_df2_policy.hpp"
#include "dflash2_poly.hpp"

#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using strata::poly::DFlash2Drafter;
using Clock = std::chrono::steady_clock;

int g_fail = 0;
int g_pass = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL dflash2_batch_wide_test.cu:%d: %s\n", line, msg);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0));
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> bf16;
};

void write_safetensors(const std::string& path, const std::vector<StTensor>& list) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& t = list[i];
        const uint64_t bytes = (uint64_t) t.bf16.size() * 2u;
        if (i) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
    const uint64_t hlen = (uint64_t) hs.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), (std::streamsize) hs.size());
    for (const auto& t : list) {
        f.write(reinterpret_cast<const char*>(t.bf16.data()), (std::streamsize) (t.bf16.size() * 2u));
    }
}

struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

struct Q80Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34, "Q8_0 block must be 34 bytes");

std::vector<Q80Block> quantize_q8_0_host(const std::vector<float>& src, int n_rows, int n_in) {
    const int nb = n_in / 32;
    std::vector<Q80Block> out((size_t) n_rows * (size_t) nb);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* x = src.data() + (size_t) r * (size_t) n_in + (size_t) b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 127.0f;
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            Q80Block blk{};
            const __half dh = __float2half(d);
            std::memcpy(&blk.d, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::lrintf(x[i] * inv);
                blk.qs[i] = (int8_t) std::clamp(q, -127, 127);
            }
            out[(size_t) r * (size_t) nb + (size_t) b] = blk;
        }
    }
    return out;
}

void build_synthetic_model(const std::filesystem::path& dir, int N, int L, int NH, int NKV, int I, int V, int B,
                           bool is_causal, const std::vector<int>& taps, uint64_t seed) {
    std::filesystem::create_directories(dir);
    Rng rng(seed);
    std::vector<StTensor> tensors;
    auto add_t = [&](const std::string& name, std::vector<int64_t> shape, float scale, float bias = 0.0f) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        StTensor t;
        t.name = name;
        t.shape = std::move(shape);
        t.bf16.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            t.bf16[(size_t) i] = f32_to_bf16(bias + rng.uniform(-scale, scale));
        }
        tensors.push_back(std::move(t));
    };

    const int HD = 128;
    const int HQ = NH * HD;
    const int KV = NKV * HD;
    const int TAP_N = (int) taps.size() * N;
    const int DYN_R = 2 * 2 * (N / 16);
    const int rank = 256;

    add_t("fc.weight", {N, TAP_N}, 0.04f);
    add_t("hidden_norm.weight", {N}, 0.1f, 1.0f);
    add_t("norm.weight", {N}, 0.1f, 1.0f);
    add_t("candidate_selector.hidden_projection.weight", {rank, N}, 0.04f);
    add_t("candidate_selector.predecessor_codebook", {V, rank}, 0.08f);
    add_t("candidate_selector.successor_codebook", {V, rank}, 0.08f);
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_t(p + "input_layernorm.weight", {N}, 0.1f, 1.0f);
        add_t(p + "post_attention_layernorm.weight", {N}, 0.1f, 1.0f);
        add_t(p + "self_attn.q_norm.weight", {HD}, 0.1f, 1.0f);
        add_t(p + "self_attn.k_norm.weight", {HD}, 0.1f, 1.0f);
        add_t(p + "attention_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
        add_t(p + "mlp_conv.base_kernel", {2, 2, N}, 0.05f, 0.5f);
        add_t(p + "attention_conv.kernel_projection.weight", {DYN_R, N}, 0.04f);
        add_t(p + "mlp_conv.kernel_projection.weight", {DYN_R, N}, 0.04f);
        add_t(p + "self_attn.q_proj.weight", {HQ, N}, 0.04f);
        add_t(p + "self_attn.k_proj.weight", {KV, N}, 0.04f);
        add_t(p + "self_attn.v_proj.weight", {KV, N}, 0.04f);
        add_t(p + "self_attn.o_proj.weight", {N, HQ}, 0.04f);
        add_t(p + "mlp.gate_proj.weight", {I, N}, 0.04f);
        add_t(p + "mlp.up_proj.weight", {I, N}, 0.04f);
        add_t(p + "mlp.down_proj.weight", {N, I}, 0.04f);
    }

    write_safetensors((dir / "model.safetensors").string(), tensors);
    std::ofstream cf(dir / "config.json");
    cf << "{\n"
       << "  \"hidden_size\": " << N << ",\n"
       << "  \"vocab_size\": " << V << ",\n"
       << "  \"draft_vocab_size\": " << V << ",\n"
       << "  \"num_hidden_layers\": " << L << ",\n"
       << "  \"intermediate_size\": " << I << ",\n"
       << "  \"rms_norm_eps\": 1e-6,\n"
       << "  \"num_attention_heads\": " << NH << ",\n"
       << "  \"num_key_value_heads\": " << NKV << ",\n"
       << "  \"head_dim\": " << HD << ",\n"
       << "  \"is_causal\": " << (is_causal ? "true" : "false") << ",\n"
       << "  \"sliding_window\": 2048,\n"
       << "  \"use_sliding_window\": true,\n"
       << "  \"rope_theta\": 10000000.0,\n"
       << "  \"block_size\": " << B << ",\n"
       << "  \"dflash_config\": {\n"
       << "    \"block_size\": " << B << ",\n"
       << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < taps.size(); ++i) cf << (i ? ", " : "") << taps[i];
    cf << "],\n"
       << "    \"mask_token_id\": " << (V - 1) << ",\n"
       << "    \"conv_kernel_size\": 2,\n"
       << "    \"conv_group_size\": 16,\n"
       << "    \"selector_rank\": " << rank << ",\n"
       << "    \"selector_top_k\": 16,\n"
       << "    \"output_multiplier\": 1.0,\n"
       << "    \"final_logit_softcapping\": null\n"
       << "  }\n"
       << "}\n";
}

// ============================================================================
// 0. Pure Policy Tests
// ============================================================================

void test_policy() {
    using strata::poly::cuda_batch_df2_wide_enabled;
    using strata::poly::cuda_batch_df2_wide_override;
    using strata::poly::cuda_batch_df2_wide_ro_rows;
    using strata::poly::cuda_batch_df2_wide_slots;
    using strata::poly::parse_cuda_batch_df2_wide_env;

    CHECK(parse_cuda_batch_df2_wide_env(nullptr) == 0);
    CHECK(parse_cuda_batch_df2_wide_env("") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("0") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("off") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("false") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("no") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("1") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("true") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("on") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("yes") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("8") == 8);
    CHECK(parse_cuda_batch_df2_wide_env("16") == 16);
    CHECK(parse_cuda_batch_df2_wide_env("32") == 32);
    CHECK(parse_cuda_batch_df2_wide_env("64") == 64);
    CHECK(parse_cuda_batch_df2_wide_env("99") == 64);
    CHECK(parse_cuda_batch_df2_wide_env("-4") == 0);
    CHECK(parse_cuda_batch_df2_wide_env("16x") == 0);

    CHECK(cuda_batch_df2_wide_ro_rows(0) == 31);
    CHECK(cuda_batch_df2_wide_ro_rows(16) == 64);
    CHECK(cuda_batch_df2_wide_ro_rows(32) == 128);
    CHECK(cuda_batch_df2_wide_ro_rows(64) == 256);

    cuda_batch_df2_wide_override(0);
    CHECK(!cuda_batch_df2_wide_enabled());
    CHECK(cuda_batch_df2_wide_slots() == 0);
    CHECK(DFlash2Drafter::effective_max_batch_slots() == 8);

    cuda_batch_df2_wide_override(16);
    CHECK(cuda_batch_df2_wide_enabled());
    CHECK(cuda_batch_df2_wide_slots() == 16);
    CHECK(DFlash2Drafter::effective_max_batch_slots() == 16);
    {
        DFlash2Drafter unloaded;
        CHECK(!unloaded.wide_batch_supported());
        CHECK(unloaded.max_batch_slots() == 8);
    }

    cuda_batch_df2_wide_override(64);
    CHECK(cuda_batch_df2_wide_slots() == 64);
    CHECK(DFlash2Drafter::effective_max_batch_slots() == 64);

    cuda_batch_df2_wide_override(-1);
    std::printf("[PASS] policy & env parser checks\n");
}

// ============================================================================
// 1. Batched BF16 TC Attention Kernel Parity vs Single-Item Loop
// ============================================================================

void test_attn_tc_batch_parity(int sm_count, cudaStream_t st) {
    using namespace strata::poly::cuda_df2_test;
    constexpr int kRing = 256;
    constexpr int kNH = 16;
    constexpr int kNKV = 2;
    constexpr int kHd = 128;
    constexpr int kTiles = kNKV * ((kNH / kNKV) / 4);  // 4
    constexpr int kMaxChunks = 33;

    Rng rng(0x1122334455667788ull);
    const int n_item_cases[] = {1, 4, 8, 16, 32};
    double worst_same_chunk = 0.0;
    double worst_rechunk = 0.0;

    for (bool kv_bf16 : {true, false}) {
        for (int is_causal : {1, 0}) {
            for (int window : {128, 0}) {
                for (int n_items : n_item_cases) {
                    const int n_blk = (n_items % 2 == 0) ? 4 : 8;
                    const size_t ring_elems = (size_t) kNKV * (size_t) kRing * (size_t) kHd;
                    const size_t q_elems = (size_t) n_items * (size_t) n_blk * (size_t) kNH * (size_t) kHd;
                    const size_t kv_blk_elems = (size_t) n_items * (size_t) n_blk * (size_t) kNKV * (size_t) kHd;
                    const size_t part_single_floats = (size_t) kMaxChunks * (size_t) kTiles * 32u * 130u;
                    const size_t part_batch_floats = (size_t) n_items * part_single_floats;

                    std::vector<float> h_q(q_elems), h_kblk(kv_blk_elems), h_vblk(kv_blk_elems);
                    for (float& x : h_q) x = rng.uniform(-0.8f, 0.8f);
                    for (float& x : h_kblk) x = rng.uniform(-0.8f, 0.8f);
                    for (float& x : h_vblk) x = rng.uniform(-0.8f, 0.8f);

                    std::vector<int32_t> h_pos(n_items), h_ep(n_items);
                    std::vector<void*> d_kring(n_items, nullptr), d_vring(n_items, nullptr);
                    std::vector<int64_t*> d_tag(n_items, nullptr);
                    std::vector<const void*> kring_c(n_items), vring_c(n_items);
                    std::vector<const int64_t*> tag_c(n_items);

                    for (int i = 0; i < n_items; ++i) {
                        // Vary anchor positions across short, mid, and wrap-around regimes.
                        h_pos[i] = (window > 0) ? ((i * 19 + 5) % 240) : ((i * 13 + 3) % 200);
                        h_ep[i] = 1 + (i % 5);
                        std::vector<int64_t> tags(kRing, -1);
                        const int s = h_pos[i];
                        const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
                        for (int p = lo; p < s; ++p) {
                            // Inject a couple of stale-epoch entries to prove tag epoch filtering parity.
                            const int32_t ep_w = ((p - lo) == 7 && (i & 1)) ? (h_ep[i] + 1) : h_ep[i];
                            tags[(size_t) (p % kRing)] = ((int64_t) ep_w << 32) | (int64_t) p;
                        }
                        CHECK(cudaMalloc(&d_tag[i], (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
                        CHECK(cudaMemcpy(d_tag[i], tags.data(), (size_t) kRing * sizeof(int64_t),
                                         cudaMemcpyHostToDevice) == cudaSuccess);
                        if (kv_bf16) {
                            std::vector<uint16_t> kr(ring_elems), vr(ring_elems);
                            for (size_t k = 0; k < ring_elems; ++k) {
                                kr[k] = f32_to_bf16(rng.uniform(-0.8f, 0.8f));
                                vr[k] = f32_to_bf16(rng.uniform(-0.8f, 0.8f));
                            }
                            CHECK(cudaMalloc(&d_kring[i], ring_elems * sizeof(uint16_t)) == cudaSuccess);
                            CHECK(cudaMalloc(&d_vring[i], ring_elems * sizeof(uint16_t)) == cudaSuccess);
                            CHECK(cudaMemcpy(d_kring[i], kr.data(), ring_elems * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess);
                            CHECK(cudaMemcpy(d_vring[i], vr.data(), ring_elems * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice) == cudaSuccess);
                        } else {
                            std::vector<float> kr(ring_elems), vr(ring_elems);
                            for (size_t k = 0; k < ring_elems; ++k) {
                                kr[k] = rng.uniform(-0.8f, 0.8f);
                                vr[k] = rng.uniform(-0.8f, 0.8f);
                            }
                            CHECK(cudaMalloc(&d_kring[i], ring_elems * sizeof(float)) == cudaSuccess);
                            CHECK(cudaMalloc(&d_vring[i], ring_elems * sizeof(float)) == cudaSuccess);
                            CHECK(cudaMemcpy(d_kring[i], kr.data(), ring_elems * sizeof(float),
                                             cudaMemcpyHostToDevice) == cudaSuccess);
                            CHECK(cudaMemcpy(d_vring[i], vr.data(), ring_elems * sizeof(float),
                                             cudaMemcpyHostToDevice) == cudaSuccess);
                        }
                        kring_c[i] = d_kring[i];
                        vring_c[i] = d_vring[i];
                        tag_c[i] = d_tag[i];
                    }

                    float *d_q = nullptr, *d_kblk = nullptr, *d_vblk = nullptr;
                    float *d_part = nullptr, *d_ao_ref = nullptr, *d_ao_bat = nullptr;
                    int32_t *d_pos = nullptr, *d_ep = nullptr;
                    CHECK(cudaMalloc(&d_q, q_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_kblk, kv_blk_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_vblk, kv_blk_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_part, part_batch_floats * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_ao_ref, q_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_ao_bat, q_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_pos, (size_t) n_items * sizeof(int32_t)) == cudaSuccess);
                    CHECK(cudaMalloc(&d_ep, (size_t) n_items * sizeof(int32_t)) == cudaSuccess);

                    CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    CHECK(cudaMemcpy(d_kblk, h_kblk.data(), kv_blk_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    CHECK(cudaMemcpy(d_vblk, h_vblk.data(), kv_blk_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t) n_items * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    CHECK(cudaMemcpy(d_ep, h_ep.data(), (size_t) n_items * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    CHECK(cudaMemset(d_ao_ref, 0, q_elems * sizeof(float)) == cudaSuccess);
                    CHECK(cudaMemset(d_ao_bat, 0, q_elems * sizeof(float)) == cudaSuccess);

                    std::string err;
                    for (int i = 0; i < n_items; ++i) {
                        const size_t q_off = (size_t) i * (size_t) n_blk * (size_t) kNH * (size_t) kHd;
                        const size_t kv_off = (size_t) i * (size_t) n_blk * (size_t) kNKV * (size_t) kHd;
                        CHECK(dispatch_attn_tc_single(kv_bf16, d_q + q_off, kring_c[i], vring_c[i],
                                                      d_kblk + kv_off, d_vblk + kv_off, d_pos + i, tag_c[i], d_ep + i,
                                                      kRing, window, kNH, kNKV, n_blk, is_causal, d_part,
                                                      d_ao_ref + q_off, st, err));
                    }
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

                    CHECK(dispatch_attn_tc_batch(kv_bf16, d_q, kring_c.data(), vring_c.data(), tag_c.data(),
                                                 d_kblk, d_vblk, d_pos, d_ep, n_items, kRing, window,
                                                 kNH, kNKV, n_blk, is_causal, sm_count, d_part, part_batch_floats,
                                                 d_ao_bat, st, err));

                    std::vector<float> h_ref(q_elems), h_bat(q_elems);
                    CHECK(cudaMemcpy(h_ref.data(), d_ao_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    CHECK(cudaMemcpy(h_bat.data(), d_ao_bat, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

                    // Compute whether batched chunk_tokens matched single-item's 64-token chunk boundary.
                    const int max_keys = ((window > 0) ? std::min(window, kRing) : kRing) + n_blk;
                    const int target_ctas = std::max(96, sm_count > 0 ? 2 * sm_count : 128);
                    const int denom = std::max(1, kTiles * n_items);
                    const int nc_est = std::clamp((target_ctas + denom - 1) / denom, 1, kMaxChunks);
                    const int ct_est = std::max(64, ((max_keys + nc_est - 1) / nc_est + 31) & ~31);
                    const bool same_chunk = (ct_est == 64);

                    double max_err = 0.0;
                    for (size_t k = 0; k < q_elems; ++k) {
                        const double d = std::fabs((double) h_ref[k] - (double) h_bat[k]);
                        if (std::isnan(d) || std::isinf(d)) max_err = 1e9;
                        else max_err = std::max(max_err, d);
                    }
                    if (same_chunk) worst_same_chunk = std::max(worst_same_chunk, max_err);
                    else worst_rechunk = std::max(worst_rechunk, max_err);
                    // Same 64-token chunks must be bit-exact (< 1e-6); wider chunks differ only by BF16 P softmax
                    // quantization scale across chunk boundaries (~3e-4, strictly < 1e-3).
                    const double lim = same_chunk ? 1e-6 : 1e-3;
                    if (max_err >= lim) {
                        std::fprintf(stderr, "FAIL attn_tc_batch kv_bf16=%d causal=%d win=%d n_items=%d ct=%d max_err=%g (lim=%g)\n",
                                     (int) kv_bf16, is_causal, window, n_items, ct_est, max_err, lim);
                        ++g_fail;
                    } else {
                        ++g_pass;
                    }

                    cudaFree(d_q);
                    cudaFree(d_kblk);
                    cudaFree(d_vblk);
                    cudaFree(d_part);
                    cudaFree(d_ao_ref);
                    cudaFree(d_ao_bat);
                    cudaFree(d_pos);
                    cudaFree(d_ep);
                    for (int i = 0; i < n_items; ++i) {
                        cudaFree(d_kring[i]);
                        cudaFree(d_vring[i]);
                        cudaFree(d_tag[i]);
                    }
                }
            }
        }
    }

    // Full 2048-token sliding window test at n_items=16 (exercises multi-tile chunk_tokens > 64 + ring wrap).
    {
        constexpr int kFullRing = DFlash2Drafter::kRing;
        constexpr int kFullWin = 2048;
        constexpr int kItems = 16;
        constexpr int kBlk = 4;
        const size_t ring_elems = (size_t) kNKV * (size_t) kFullRing * (size_t) kHd;
        const size_t q_elems = (size_t) kItems * (size_t) kBlk * (size_t) kNH * (size_t) kHd;
        const size_t kv_blk_elems = (size_t) kItems * (size_t) kBlk * (size_t) kNKV * (size_t) kHd;
        const size_t part_single_floats = (size_t) kMaxChunks * (size_t) kTiles * 32u * 130u;
        const size_t part_batch_floats = (size_t) kItems * part_single_floats;

        std::vector<float> h_q(q_elems), h_kblk(kv_blk_elems), h_vblk(kv_blk_elems);
        for (float& x : h_q) x = rng.uniform(-0.8f, 0.8f);
        for (float& x : h_kblk) x = rng.uniform(-0.8f, 0.8f);
        for (float& x : h_vblk) x = rng.uniform(-0.8f, 0.8f);

        std::vector<int32_t> h_pos(kItems), h_ep(kItems);
        std::vector<void*> d_kr(kItems, nullptr), d_vr(kItems, nullptr);
        std::vector<int64_t*> d_tg(kItems, nullptr);
        std::vector<const void*> kr_c(kItems), vr_c(kItems);
        std::vector<const int64_t*> tg_c(kItems);
        for (int i = 0; i < kItems; ++i) {
            h_pos[i] = 1800 + i * 37;  // spans ring wrap past 2064!
            h_ep[i] = 2 + (i % 3);
            std::vector<int64_t> tags(kFullRing, -1);
            const int s = h_pos[i];
            const int lo = std::max(0, s - (kFullWin - 1));
            for (int p = lo; p < s; ++p) {
                tags[(size_t) (p % kFullRing)] = ((int64_t) h_ep[i] << 32) | (int64_t) p;
            }
            std::vector<uint16_t> kr(ring_elems), vr(ring_elems);
            for (size_t k = 0; k < ring_elems; ++k) {
                kr[k] = f32_to_bf16(rng.uniform(-0.6f, 0.6f));
                vr[k] = f32_to_bf16(rng.uniform(-0.6f, 0.6f));
            }
            CHECK(cudaMalloc(&d_kr[i], ring_elems * sizeof(uint16_t)) == cudaSuccess);
            CHECK(cudaMalloc(&d_vr[i], ring_elems * sizeof(uint16_t)) == cudaSuccess);
            CHECK(cudaMalloc(&d_tg[i], (size_t) kFullRing * sizeof(int64_t)) == cudaSuccess);
            CHECK(cudaMemcpy(d_kr[i], kr.data(), ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_vr[i], vr.data(), ring_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_tg[i], tags.data(), (size_t) kFullRing * sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
            kr_c[i] = d_kr[i];
            vr_c[i] = d_vr[i];
            tg_c[i] = d_tg[i];
        }
        float *d_q = nullptr, *d_kblk = nullptr, *d_vblk = nullptr, *d_part = nullptr, *d_ao_ref = nullptr, *d_ao_bat = nullptr;
        int32_t *d_pos = nullptr, *d_ep = nullptr;
        CHECK(cudaMalloc(&d_q, q_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_kblk, kv_blk_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_vblk, kv_blk_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_part, part_batch_floats * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_ao_ref, q_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_ao_bat, q_elems * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_pos, (size_t) kItems * sizeof(int32_t)) == cudaSuccess);
        CHECK(cudaMalloc(&d_ep, (size_t) kItems * sizeof(int32_t)) == cudaSuccess);
        CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_kblk, h_kblk.data(), kv_blk_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_vblk, h_vblk.data(), kv_blk_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t) kItems * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(d_ep, h_ep.data(), (size_t) kItems * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        std::string err;
        for (int i = 0; i < kItems; ++i) {
            const size_t q_off = (size_t) i * (size_t) kBlk * (size_t) kNH * (size_t) kHd;
            const size_t kv_off = (size_t) i * (size_t) kBlk * (size_t) kNKV * (size_t) kHd;
            CHECK(dispatch_attn_tc_single(true, d_q + q_off, kr_c[i], vr_c[i],
                                          d_kblk + kv_off, d_vblk + kv_off, d_pos + i, tg_c[i], d_ep + i,
                                          kFullRing, kFullWin, kNH, kNKV, kBlk, 1, d_part, d_ao_ref + q_off, st, err));
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(dispatch_attn_tc_batch(true, d_q, kr_c.data(), vr_c.data(), tg_c.data(),
                                     d_kblk, d_vblk, d_pos, d_ep, kItems, kFullRing, kFullWin,
                                     kNH, kNKV, kBlk, 1, sm_count, d_part, part_batch_floats, d_ao_bat, st, err));

        std::vector<float> h_ref(q_elems), h_bat(q_elems);
        CHECK(cudaMemcpy(h_ref.data(), d_ao_ref, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_bat.data(), d_ao_bat, q_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        double max_full = 0.0;
        for (size_t k = 0; k < q_elems; ++k) {
            const double d = std::fabs((double) h_ref[k] - (double) h_bat[k]);
            if (std::isnan(d) || std::isinf(d)) max_full = 1e9;
            else max_full = std::max(max_full, d);
        }
        worst_rechunk = std::max(worst_rechunk, max_full);
        CHECK(max_full < 1e-3);

        cudaFree(d_q); cudaFree(d_kblk); cudaFree(d_vblk); cudaFree(d_part);
        cudaFree(d_ao_ref); cudaFree(d_ao_bat); cudaFree(d_pos); cudaFree(d_ep);
        for (int i = 0; i < kItems; ++i) { cudaFree(d_kr[i]); cudaFree(d_vr[i]); cudaFree(d_tg[i]); }
    }
    std::printf("[PASS] attn_part_tc_batch + attn_merge_batch parity (n_items=1..32, BF16/F32, causal/non-causal, win=0/128/2048): same_chunk_err=%.3e rechunk_bf16_err=%.3e\n",
                worst_same_chunk, worst_rechunk);
}

// ============================================================================
// 2. Indirect KV Ring Scatter Bit-Exact Parity
// ============================================================================

void test_kv_ring_slots_indirect_parity(cudaStream_t st) {
    using namespace strata::poly::cuda_df2_test;
    constexpr int kRing = 256;
    constexpr int kNKV = 2;
    constexpr int kHd = 128;
    const float eps = 1e-6f;
    Rng rng(0x2233445566778899ull);

    const int n_item_cases[] = {1, 8, 16, 32};
    for (bool kv_bf16 : {true, false}) {
        const size_t ring_elems = (size_t) kNKV * (size_t) kRing * (size_t) kHd;
        const size_t ring_bytes = ring_elems * (kv_bf16 ? sizeof(uint16_t) : sizeof(float));

        for (int n_items : n_item_cases) {
            std::vector<int32_t> h_pos, h_epochs(n_items);
            std::vector<uint8_t> h_row_slot;
            for (int i = 0; i < n_items; ++i) {
                h_epochs[i] = 3 + i;
                const int rows_i = 1 + (i % 4);
                const int p0 = (i * 17 + 11) % (kRing - 8);
                for (int r = 0; r < rows_i; ++r) {
                    h_pos.push_back(p0 + r);
                    h_row_slot.push_back((uint8_t) i);
                }
            }
            const int total_ctx = (int) h_pos.size();
            std::vector<float> h_kin((size_t) total_ctx * kNKV * kHd);
            std::vector<float> h_vin((size_t) total_ctx * kNKV * kHd);
            std::vector<float> h_gk(kHd), h_tab((size_t) total_ctx * 128u);
            for (float& x : h_kin) x = rng.uniform(-1.0f, 1.0f);
            for (float& x : h_vin) x = rng.uniform(-1.0f, 1.0f);
            for (float& x : h_gk) x = rng.uniform(0.5f, 1.5f);
            for (int r = 0; r < total_ctx; ++r) {
                for (int i = 0; i < 64; ++i) {
                    const double ang = (double) h_pos[r] * std::pow(10000000.0, -2.0 * i / 128.0);
                    h_tab[(size_t) (r * 2 + 0) * 64u + (size_t) i] = (float) std::cos(ang);
                    h_tab[(size_t) (r * 2 + 1) * 64u + (size_t) i] = (float) std::sin(ang);
                }
            }

            float *d_kin = nullptr, *d_vin = nullptr, *d_gk = nullptr, *d_tab = nullptr;
            int32_t *d_pos = nullptr, *d_ep = nullptr;
            uint8_t* d_rs = nullptr;
            CHECK(cudaMalloc(&d_kin, h_kin.size() * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&d_vin, h_vin.size() * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&d_gk, h_gk.size() * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&d_tab, h_tab.size() * sizeof(float)) == cudaSuccess);
            CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int32_t)) == cudaSuccess);
            CHECK(cudaMalloc(&d_ep, h_epochs.size() * sizeof(int32_t)) == cudaSuccess);
            CHECK(cudaMalloc(&d_rs, h_row_slot.size()) == cudaSuccess);
            CHECK(cudaMemcpy(d_kin, h_kin.data(), h_kin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_vin, h_vin.data(), h_vin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_gk, h_gk.data(), h_gk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_ep, h_epochs.data(), h_epochs.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemcpy(d_rs, h_row_slot.data(), h_row_slot.size(), cudaMemcpyHostToDevice) == cudaSuccess);

            std::vector<void*> dk_ind(n_items), dv_ind(n_items), dk_ref(n_items), dv_ref(n_items);
            std::vector<int64_t*> dt_ind(n_items), dt_ref(n_items);
            for (int i = 0; i < n_items; ++i) {
                CHECK(cudaMalloc(&dk_ind[i], ring_bytes) == cudaSuccess);
                CHECK(cudaMalloc(&dv_ind[i], ring_bytes) == cudaSuccess);
                CHECK(cudaMalloc(&dt_ind[i], (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
                CHECK(cudaMalloc(&dk_ref[i], ring_bytes) == cudaSuccess);
                CHECK(cudaMalloc(&dv_ref[i], ring_bytes) == cudaSuccess);
                CHECK(cudaMalloc(&dt_ref[i], (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
                CHECK(cudaMemset(dk_ind[i], 0, ring_bytes) == cudaSuccess);
                CHECK(cudaMemset(dv_ind[i], 0, ring_bytes) == cudaSuccess);
                CHECK(cudaMemset(dt_ind[i], 0xff, (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
                CHECK(cudaMemset(dk_ref[i], 0, ring_bytes) == cudaSuccess);
                CHECK(cudaMemset(dv_ref[i], 0, ring_bytes) == cudaSuccess);
                CHECK(cudaMemset(dt_ref[i], 0xff, (size_t) kRing * sizeof(int64_t)) == cudaSuccess);
            }

            std::string err;
            CHECK(dispatch_kv_ring_slots(kv_bf16, /*indirect=*/true, d_kin, d_vin, d_gk, d_pos, d_tab,
                                         dk_ind.data(), dv_ind.data(), dt_ind.data(), d_rs, d_ep,
                                         n_items, total_ctx, kRing, kNKV, eps, st, err));

            // Reference: legacy by-value kernel (for <= 8 items directly, or chunked per 1 item for 16/32 items).
            if (n_items <= 8) {
                CHECK(dispatch_kv_ring_slots(kv_bf16, /*indirect=*/false, d_kin, d_vin, d_gk, d_pos, d_tab,
                                             dk_ref.data(), dv_ref.data(), dt_ref.data(), d_rs, d_ep,
                                             n_items, total_ctx, kRing, kNKV, eps, st, err));
            } else {
                // Run legacy 1-item kernel per slot slice (row_slot == 0) to establish exact 0-ULP reference.
                int r_off = 0;
                std::vector<uint8_t> zeros(8, 0);
                uint8_t* d_zero_rs = nullptr;
                CHECK(cudaMalloc(&d_zero_rs, 8) == cudaSuccess);
                CHECK(cudaMemcpy(d_zero_rs, zeros.data(), 8, cudaMemcpyHostToDevice) == cudaSuccess);
                for (int i = 0; i < n_items; ++i) {
                    const int rows_i = 1 + (i % 4);
                    void* k1[1] = {dk_ref[i]};
                    void* v1[1] = {dv_ref[i]};
                    int64_t* t1[1] = {dt_ref[i]};
                    CHECK(dispatch_kv_ring_slots(kv_bf16, /*indirect=*/false,
                                                 d_kin + (size_t) r_off * kNKV * kHd,
                                                 d_vin + (size_t) r_off * kNKV * kHd,
                                                 d_gk, d_pos + r_off, d_tab + (size_t) r_off * 128u,
                                                 k1, v1, t1, d_zero_rs, d_ep + i,
                                                 1, rows_i, kRing, kNKV, eps, st, err));
                    r_off += rows_i;
                }
                cudaFree(d_zero_rs);
            }

            std::vector<uint8_t> hk_a(ring_bytes), hk_b(ring_bytes), hv_a(ring_bytes), hv_b(ring_bytes);
            std::vector<int64_t> ht_a(kRing), ht_b(kRing);
            bool exact = true;
            for (int i = 0; i < n_items; ++i) {
                CHECK(cudaMemcpy(hk_a.data(), dk_ind[i], ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(hk_b.data(), dk_ref[i], ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(hv_a.data(), dv_ind[i], ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(hv_b.data(), dv_ref[i], ring_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(ht_a.data(), dt_ind[i], (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(cudaMemcpy(ht_b.data(), dt_ref[i], (size_t) kRing * sizeof(int64_t), cudaMemcpyDeviceToHost) == cudaSuccess);
                if (std::memcmp(hk_a.data(), hk_b.data(), ring_bytes) != 0 ||
                    std::memcmp(hv_a.data(), hv_b.data(), ring_bytes) != 0 ||
                    std::memcmp(ht_a.data(), ht_b.data(), (size_t) kRing * sizeof(int64_t)) != 0) {
                    exact = false;
                    break;
                }
            }
            CHECK(exact);

            for (int i = 0; i < n_items; ++i) {
                cudaFree(dk_ind[i]);
                cudaFree(dv_ind[i]);
                cudaFree(dt_ind[i]);
                cudaFree(dk_ref[i]);
                cudaFree(dv_ref[i]);
                cudaFree(dt_ref[i]);
            }
            cudaFree(d_kin);
            cudaFree(d_vin);
            cudaFree(d_gk);
            cudaFree(d_tab);
            cudaFree(d_pos);
            cudaFree(d_ep);
            cudaFree(d_rs);
        }
    }
    std::printf("[PASS] kv_ring_slots_indirect_kernel<true/false> vs legacy: 0-ULP bit-exact (n_items=1,8,16,32)\n");
}

// ============================================================================
// 3. Single-Launch Batched Q8_1 Head Quantization Bit-Exact Parity
// ============================================================================

void test_q8_1_single_launch_parity(cudaStream_t st) {
    constexpr int N = 2048;
    const size_t xq_col_bytes = (size_t) (N / 32) * 36u;
    const int col_cases[] = {1, 12, 48, 112};
    Rng rng(0x33445566778899aaull);

    for (int cols : col_cases) {
        std::vector<float> h_src((size_t) cols * N);
        for (float& x : h_src) x = rng.uniform(-3.0f, 3.0f);
        const size_t q_bytes = (size_t) cols * xq_col_bytes;

        float* d_src = nullptr;
        uint8_t *d_ref = nullptr, *d_one = nullptr;
        CHECK(cudaMalloc(&d_src, h_src.size() * sizeof(float)) == cudaSuccess);
        CHECK(cudaMalloc(&d_ref, q_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&d_one, q_bytes) == cudaSuccess);
        CHECK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemset(d_ref, 0, q_bytes) == cudaSuccess);
        CHECK(cudaMemset(d_one, 0, q_bytes) == cudaSuccess);

        for (int c0 = 0; c0 < cols; c0 += 8) {
            const int nc = std::min(8, cols - c0);
            strata::kernels::native_quantize_q8_1(d_src + (size_t) c0 * N, d_ref + (size_t) c0 * xq_col_bytes, N, nc,
                                                  st);
        }
        strata::kernels::native_quantize_q8_1(d_src, d_one, N * cols, 1, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        std::vector<uint8_t> h_ref(q_bytes), h_one(q_bytes);
        CHECK(cudaMemcpy(h_ref.data(), d_ref, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(h_one.data(), d_one, q_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(h_ref.data(), h_one.data(), q_bytes) == 0);

        cudaFree(d_src);
        cudaFree(d_ref);
        cudaFree(d_one);
    }
    std::printf("[PASS] native_quantize_q8_1 single-launch vs 8-col loop: 0-byte bit-exact (cols=1,12,48,112)\n");
}

// ============================================================================
// 4. End-to-End Synthetic DFlash2Drafter::draft_slots Parity & Zero-Recapture Test
// ============================================================================

void test_e2e_draft_slots_parity_and_graph_cache() {
    using strata::poly::cuda_batch_df2_wide_override;
    namespace fs = std::filesystem;

    TempDirGuard guard;
    guard.dir = fs::temp_directory_path() / ("poly_df2_wide_test_" + std::to_string((uint64_t) Clock::now().time_since_epoch().count()));
    constexpr int N = 512, L = 2, NH = 8, NKV = 2, I = 512, V = 256, B = 8;
    const std::vector<int> taps{1, 3};
    const int TAP_N = (int) taps.size() * N;
    build_synthetic_model(guard.dir, N, L, NH, NKV, I, V, B, /*is_causal=*/true, taps, 0x42424242ull);

    Rng rng(0x9988776655443322ull);
    std::vector<float> h_emb((size_t) V * N), h_head_f32((size_t) V * N);
    for (float& x : h_emb) x = rng.uniform(-0.3f, 0.3f);
    for (float& x : h_head_f32) x = rng.uniform(-0.3f, 0.3f);
    const std::vector<Q80Block> h_head_q8 = quantize_q8_0_host(h_head_f32, V, N);

    float* d_emb = nullptr;
    void* d_head_q8 = nullptr;
    CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_head_q8, h_head_q8.size() * sizeof(Q80Block)) == cudaSuccess);
    CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_head_q8, h_head_q8.data(), h_head_q8.size() * sizeof(Q80Block), cudaMemcpyHostToDevice) == cudaSuccess);

    // Pre-generate 33 slots of context taps (8 pre-ingested + 4 per-round taps).
    constexpr int kTotalSlots = 33;
    constexpr int kPreRows = 6;
    constexpr int kNewRows = 4;
    std::vector<float> h_taps((size_t) kTotalSlots * (size_t) (kPreRows + kNewRows) * (size_t) TAP_N);
    for (float& x : h_taps) x = rng.uniform(-0.4f, 0.4f);
    float* d_taps = nullptr;
    CHECK(cudaMalloc(&d_taps, h_taps.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    auto slot_taps_ptr = [&](int slot, int row_off) -> const float* {
        return d_taps + ((size_t) slot * (size_t) (kPreRows + kNewRows) + (size_t) row_off) * (size_t) TAP_N;
    };

    // --- 4a. ON vs OFF parity for n_items = 1, 4, 8 (with Q8_0 head + Q4_0 drafter weights) ---
    {
        DFlash2Drafter df;
        std::string err;
        DFlash2Drafter::LoadOptions opt;
        opt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        opt.target_n_layer = 4;
        opt.target_n_embd = N;
        opt.target_n_vocab = V;
        CHECK(df.load(guard.dir.string(), 0, err, opt));
        CHECK(df.bind_device_embed(d_emb, 0u, V, err));
        CHECK(df.bind_head(d_head_q8, 8u /*Q8_0*/, V, {}, err));
        CHECK(df.ensure_slot_rings(9, err));

        for (int n_items : {1, 4, 8}) {
            for (int add_ctx : {0, 2}) {
                // Reset rings 1..8 and seed with identical pre-context.
                auto seed_rings = [&]() {
                    for (int s = 1; s <= 8; ++s) {
                        df.reset_slot(s);
                        CHECK(df.context_slot(s, slot_taps_ptr(s, 0), kPreRows, 0, err));
                    }
                };

                std::vector<int32_t> tok_off((size_t) n_items * 7u, 0), tok_on((size_t) n_items * 7u, 0);
                std::vector<float> pr_off((size_t) n_items * 7u, 0.f), pr_on((size_t) n_items * 7u, 0.f);
                std::vector<DFlash2Drafter::BatchSlotItem> items(n_items);
                for (int i = 0; i < n_items; ++i) {
                    const int s = i + 1;
                    items[i].slot = s;
                    items[i].taps_dev = (add_ctx > 0) ? slot_taps_ptr(s, kPreRows) : nullptr;
                    items[i].n_new = add_ctx;
                    items[i].pos0 = kPreRows;
                    items[i].anchor = (s * 17) % (V - 1);
                    items[i].taps_in_batch = false;
                }

                // Baseline OFF
                cuda_batch_df2_wide_override(0);
                seed_rings();
                for (int i = 0; i < n_items; ++i) {
                    items[i].out_drafts = tok_off.data() + (size_t) i * 7u;
                    items[i].out_probs = pr_off.data() + (size_t) i * 7u;
                }
                CHECK(df.draft_slots(items.data(), n_items, 3, err));
                CHECK(df.batch_work_cap_slots() == 8);

                // Wide ON (16)
                cuda_batch_df2_wide_override(16);
                seed_rings();
                for (int i = 0; i < n_items; ++i) {
                    items[i].out_drafts = tok_on.data() + (size_t) i * 7u;
                    items[i].out_probs = pr_on.data() + (size_t) i * 7u;
                }
                CHECK(df.draft_slots(items.data(), n_items, 3, err));
                CHECK(df.batch_work_cap_slots() == 9);  // dynamically sized to num_slot_rings()==9, NOT 16 or 64!

                double max_pdiff = 0.0;
                for (int i = 0; i < n_items; ++i) {
                    for (int j = 0; j < 7; ++j) {
                        CHECK(tok_off[(size_t) i * 7u + j] == tok_on[(size_t) i * 7u + j]);
                        max_pdiff = std::max(max_pdiff,
                                             std::fabs((double) pr_off[(size_t) i * 7u + j] - (double) pr_on[(size_t) i * 7u + j]));
                    }
                }
                CHECK(max_pdiff < 1e-4);
            }
        }
        std::printf("[PASS] E2E draft_slots ON vs OFF parity (n_items=1,4,8; ctx=0,2; Q4_0+Q8_0 head)\n");
    }

    // --- 4b. Wide C=16 and C=32 dynamic cap_slots + permutation replay ZERO-RECAPTURE graph hit ---
    for (int test_c : {16, 32}) {
        cuda_batch_df2_wide_override(test_c);
        DFlash2Drafter df;
        std::string err;
        DFlash2Drafter::LoadOptions opt;
        opt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        opt.target_n_layer = 4;
        opt.target_n_embd = N;
        opt.target_n_vocab = V;
        CHECK(df.load(guard.dir.string(), 0, err, opt));
        CHECK(df.bind_device_embed(d_emb, 0u, V, err));
        CHECK(df.bind_head(d_head_q8, 8u /*Q8_0*/, V, {}, err));
        CHECK(df.ensure_slot_rings(test_c + 1, err));

        // Seed slots 1..test_c with distinct lengths and distinct context vectors.
        std::vector<int> slot_pos(test_c + 1, 0);
        for (int s = 1; s <= test_c; ++s) {
            const int pre = 2 + (s % 5);
            slot_pos[s] = pre;
            CHECK(df.context_slot(s, slot_taps_ptr(s, 0), pre, 0, err));
        }

        // First: total_ctx == 0 permutation replay (forward -> reversed -> cyclic shift).
        auto run_order_ctx0 = [&](const std::vector<int>& order, int nd, std::vector<int32_t>& out_by_slot,
                                  std::vector<float>& prob_by_slot) {
            std::vector<DFlash2Drafter::BatchSlotItem> items(order.size());
            std::vector<int32_t> tmp_d(order.size() * 7u, 0);
            std::vector<float> tmp_p(order.size() * 7u, 0.f);
            for (size_t i = 0; i < order.size(); ++i) {
                const int s = order[i];
                items[i].slot = s;
                items[i].taps_dev = nullptr;
                items[i].n_new = 0;
                items[i].pos0 = slot_pos[s];
                items[i].anchor = (s * 13 + 7) % (V - 1);
                items[i].out_drafts = tmp_d.data() + i * 7u;
                items[i].out_probs = tmp_p.data() + i * 7u;
                items[i].taps_in_batch = false;
            }
            CHECK(df.draft_slots(items.data(), (int) order.size(), nd, err));
            out_by_slot.assign((size_t) (test_c + 1) * 7u, 0);
            prob_by_slot.assign((size_t) (test_c + 1) * 7u, 0.f);
            for (size_t i = 0; i < order.size(); ++i) {
                const int s = order[i];
                std::memcpy(out_by_slot.data() + (size_t) s * 7u, tmp_d.data() + i * 7u, 7u * sizeof(int32_t));
                std::memcpy(prob_by_slot.data() + (size_t) s * 7u, tmp_p.data() + i * 7u, 7u * sizeof(float));
            }
        };

        std::vector<int> ord_fwd(test_c), ord_rev(test_c), ord_cyc(test_c);
        for (int i = 0; i < test_c; ++i) {
            ord_fwd[i] = i + 1;
            ord_rev[i] = test_c - i;
            ord_cyc[i] = ((i + 5) % test_c) + 1;
        }

        std::vector<int32_t> d_fwd, d_rev, d_cyc;
        std::vector<float> p_fwd, p_rev, p_cyc;
        const int64_t cap0 = df.batch_slot_graph_captures;
        const int64_t hit0 = df.batch_slot_graph_hits;
        run_order_ctx0(ord_fwd, 3, d_fwd, p_fwd);
        CHECK(df.batch_work_cap_slots() == test_c);
        CHECK(df.batch_slot_graph_captures == cap0 + 1);
        CHECK(df.batch_slot_graph_hits == hit0);

        run_order_ctx0(ord_rev, 3, d_rev, p_rev);
        CHECK(df.batch_slot_graph_captures == cap0 + 1);  // ZERO recapture on reversed slot order!
        CHECK(df.batch_slot_graph_hits == hit0 + 1);

        run_order_ctx0(ord_cyc, 3, d_cyc, p_cyc);
        CHECK(df.batch_slot_graph_captures == cap0 + 1);  // ZERO recapture on cyclic slot order!
        CHECK(df.batch_slot_graph_hits == hit0 + 2);

        CHECK(d_fwd == d_rev);
        CHECK(d_fwd == d_cyc);
        CHECK(std::memcmp(p_fwd.data(), p_rev.data(), p_fwd.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(p_fwd.data(), p_cyc.data(), p_fwd.size() * sizeof(float)) == 0);

        // Second: fused ctx + block graph (total_ctx > 0) with permutation replay!
        const int64_t cap1 = df.batch_slot_graph_captures;
        const int64_t hit1 = df.batch_slot_graph_hits;
        auto run_fused_ctx = [&](const std::vector<int>& order, int add_each, std::vector<int32_t>& out_by_slot) {
            std::vector<DFlash2Drafter::BatchSlotItem> items(order.size());
            std::vector<int32_t> tmp_d(order.size() * 7u, 0);
            for (size_t i = 0; i < order.size(); ++i) {
                const int s = order[i];
                items[i].slot = s;
                items[i].taps_dev = slot_taps_ptr(s, slot_pos[s]);
                items[i].n_new = add_each;
                items[i].pos0 = slot_pos[s];
                items[i].anchor = (s * 19 + 3) % (V - 1);
                items[i].out_drafts = tmp_d.data() + i * 7u;
                items[i].out_probs = nullptr;
                items[i].taps_in_batch = false;
            }
            CHECK(df.draft_slots(items.data(), (int) order.size(), 3, err));
            out_by_slot.assign((size_t) (test_c + 1) * 7u, 0);
            for (size_t i = 0; i < order.size(); ++i) {
                const int s = order[i];
                std::memcpy(out_by_slot.data() + (size_t) s * 7u, tmp_d.data() + i * 7u, 7u * sizeof(int32_t));
            }
        };

        std::vector<int32_t> df_ctx1, df_ctx2;
        run_fused_ctx(ord_fwd, 2, df_ctx1);
        CHECK(df.batch_slot_graph_captures == cap1 + 1);
        CHECK(df.batch_slot_graph_hits == hit1);

        // Re-seed identical pre-state and replay the SAME fused ctx+block shape with reversed slot IDs!
        for (int s = 1; s <= test_c; ++s) {
            df.reset_slot(s);
            CHECK(df.context_slot(s, slot_taps_ptr(s, 0), slot_pos[s], 0, err));
        }
        run_fused_ctx(ord_rev, 2, df_ctx2);
        CHECK(df.batch_slot_graph_captures == cap1 + 1);  // ZERO recapture for fused ctx+block!
        CHECK(df.batch_slot_graph_hits == hit1 + 1);
        CHECK(df_ctx1 == df_ctx2);

        std::printf("[PASS] E2E C=%d dynamic cap_slots=%d (%.1f MiB work), slot-perm replay 0 recaptures, bit-exact (ctx=0 & fused ctx+block)\n",
                    test_c, df.batch_work_cap_slots(), (double) df.batch_work_vram_bytes() / 1048576.0);
    }

    cuda_batch_df2_wide_override(-1);
    cudaFree(d_emb);
    cudaFree(d_head_q8);
    cudaFree(d_taps);
}

// ============================================================================
// 5. Optional Micro-Timing Mode (--bench [--model-dir DIR] [--iters N])
// ============================================================================

int run_bench(const std::string& model_dir, int iters) {
    using strata::poly::cuda_batch_df2_wide_override;
    namespace fs = std::filesystem;

    TempDirGuard guard;
    std::string dir = model_dir;
    if (dir.empty()) {
        guard.dir = fs::temp_directory_path() / ("poly_df2_wide_bench_" + std::to_string((uint64_t) Clock::now().time_since_epoch().count()));
        // Qwen4 DFlash2 exact shape: N=2048, L=5, NH=16, NKV=2, I=6144, V=248320, 5 taps.
        build_synthetic_model(guard.dir, 2048, 5, 16, 2, 6144, 248320, 8, /*is_causal=*/true, {20, 24, 28, 32, 36},
                              0x12345678ull);
        dir = guard.dir.string();
    }

    DFlash2Drafter probe;
    std::string err;
    DFlash2Drafter::LoadOptions opt;
    opt.quant = DFlash2Drafter::WeightQuant::kQ4_0;
    if (!probe.load(dir, 0, err, opt)) {
        std::fprintf(stderr, "bench load failed: %s\n", err.c_str());
        return 1;
    }
    const int N = probe.hidden_size();
    const int64_t V = probe.config().vocab_size;
    const int TAP_N = probe.n_taps() * N;

    // Allocate device BF16 embeddings & Q8_0 LM head (mirrors target model head binding).
    void* d_emb = nullptr;
    void* d_head = nullptr;
    const size_t emb_bytes = (size_t) V * (size_t) N * sizeof(uint16_t);
    const size_t head_bytes = (size_t) V * (size_t) (N / 32) * sizeof(Q80Block);
    if (cudaMalloc(&d_emb, emb_bytes) != cudaSuccess || cudaMalloc(&d_head, head_bytes) != cudaSuccess) {
        std::fprintf(stderr, "bench alloc failed\n");
        return 1;
    }
    cudaMemset(d_emb, 0x3c, emb_bytes);
    cudaMemset(d_head, 0x11, head_bytes);

    if (!probe.bind_device_embed(d_emb, 30u /*BF16*/, V, err) ||
        !probe.bind_head(d_head, 8u /*Q8_0*/, V, {}, err)) {
        std::fprintf(stderr, "bench bind failed: %s\n", err.c_str());
        cudaFree(d_emb);
        cudaFree(d_head);
        return 1;
    }
    if (!probe.ensure_slot_rings(17, err)) {
        std::fprintf(stderr, "bench ensure_slot_rings failed: %s\n", err.c_str());
        cudaFree(d_emb);
        cudaFree(d_head);
        return 1;
    }

    // Seed 256 tokens of KV ring context per slot 1..16.
    constexpr int kCtxSeed = 256;
    float* d_seed = nullptr;
    cudaMalloc(&d_seed, (size_t) kCtxSeed * (size_t) TAP_N * sizeof(float));
    cudaMemset(d_seed, 0, (size_t) kCtxSeed * (size_t) TAP_N * sizeof(float));
    for (int s = 1; s <= 16; ++s) {
        if (!probe.context_slot(s, d_seed, kCtxSeed, 0, err)) {
            std::fprintf(stderr, "bench context_slot failed: %s\n", err.c_str());
            return 1;
        }
    }

    struct BenchCfg {
        const char* label;
        int wide_override;
        int C;
        int W;
        int n_new;
    };
    const BenchCfg cfgs[] = {
        {"OFF  C=8  W=3 ctx=2", 0,  8,  3, 2},
        {"ON   C=8  W=3 ctx=2", 16, 8,  3, 2},
        {"OFF  C=8  W=7 ctx=2", 0,  8,  7, 2},
        {"ON   C=8  W=7 ctx=2", 16, 8,  7, 2},
        {"ON   C=16 W=3 ctx=2", 16, 16, 3, 2},
        {"ON   C=16 W=7 ctx=2", 16, 16, 7, 2},
    };

    std::printf("draft_slots micro-timing (%s, N=%d L=%d V=%lld, iters=%d, ctx_seed=%d):\n",
                model_dir.empty() ? "synthetic-qwen4-shape" : model_dir.c_str(),
                N, probe.config().num_layers, (long long) V, iters, kCtxSeed);
    for (const auto& c : cfgs) {
        cuda_batch_df2_wide_override(c.wide_override);
        float* btaps = probe.batch_taps(err);
        if (!btaps) {
            std::fprintf(stderr, "bench batch_taps failed: %s\n", err.c_str());
            return 1;
        }
        const size_t btaps_bytes =
            (size_t) probe.batch_work_cap_slots() * (size_t) DFlash2Drafter::kMaxRows * (size_t) TAP_N * sizeof(float);
        cudaMemset(btaps, 0, btaps_bytes);
        std::vector<DFlash2Drafter::BatchSlotItem> items(c.C);
        std::vector<int32_t> out_d((size_t) c.C * 7u, 0);
        for (int i = 0; i < c.C; ++i) {
            items[i].slot = i + 1;
            items[i].taps_dev = nullptr;
            items[i].n_new = c.n_new;
            items[i].pos0 = kCtxSeed;
            items[i].anchor = 10 + i;
            items[i].out_drafts = out_d.data() + (size_t) i * 7u;
            items[i].out_probs = nullptr;
            items[i].taps_in_batch = true;
        }
        // Warmup (captures graph)
        for (int w = 0; w < 5; ++w) {
            if (!probe.draft_slots(items.data(), c.C, c.W, err)) {
                std::fprintf(stderr, "bench warmup failed (%s): %s\n", c.label, err.c_str());
                return 1;
            }
        }
        const int64_t cap_before = probe.batch_slot_graph_captures;
        const int64_t hit_before = probe.batch_slot_graph_hits;
        const auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            // Rotate slot order every iteration to simulate real active-set churn!
            for (int i = 0; i < c.C; ++i) items[i].slot = ((i + it) % c.C) + 1;
            if (!probe.draft_slots(items.data(), c.C, c.W, err)) {
                std::fprintf(stderr, "bench iter failed (%s): %s\n", c.label, err.c_str());
                return 1;
            }
        }
        const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const int64_t d_cap = probe.batch_slot_graph_captures - cap_before;
        const int64_t d_hit = probe.batch_slot_graph_hits - hit_before;
        std::printf("  %-22s  %.3f ms/round  (cap_slots=%d, work=%.1f MiB, captures=%lld, hits=%lld)\n",
                    c.label, total_ms / (double) iters, probe.batch_work_cap_slots(),
                    (double) probe.batch_work_vram_bytes() / 1048576.0,
                    (long long) d_cap, (long long) d_hit);
    }

    cuda_batch_df2_wide_override(-1);
    cudaFree(d_seed);
    cudaFree(d_emb);
    cudaFree(d_head);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    std::string model_dir;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
    }

    test_policy();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
        std::printf("SKIP: no CUDA GPU available\n");
        return g_fail ? 1 : 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 8) {
        std::printf("SKIP: requires CUDA SM80+ GPU\n");
        return g_fail ? 1 : 77;
    }

    if (bench) {
        return run_bench(model_dir, iters);
    }

    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);
    test_attn_tc_batch_parity(prop.multiProcessorCount, st);
    test_kv_ring_slots_indirect_parity(st);
    test_q8_1_single_launch_parity(st);
    cudaStreamDestroy(st);

    test_e2e_draft_slots_parity_and_graph_cache();

    if (g_fail != 0) {
        std::fprintf(stderr, "dflash2_batch_wide_test: FAILED (%d failures, %d passed)\n", g_fail, g_pass);
        return 1;
    }
    std::printf("dflash2_batch_wide_test: ALL PASSED (%d checks)\n", g_pass);
    return 0;
}
