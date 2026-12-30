// src/poly/gdn_ro_wide_test.cu - Unit, parity, alignment fallback, autotune rollback, and bucketed
// CUDA Graph replay tests for opt-in float4 + streaming GDN RO & Commit (STRATA_POLY_CUDA_GDN_RO_WIDE=1).
#include "gdn_ro_wide_cuda.cuh"
#include "cuda_hw_topo.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "gdn_ro_wide_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_policy_and_buckets() {
    using namespace strata::poly;

    static_assert(!parse_cuda_gdn_ro_wide_env(nullptr));
    static_assert(!parse_cuda_gdn_ro_wide_env(""));
    static_assert(!parse_cuda_gdn_ro_wide_env("0"));
    static_assert(parse_cuda_gdn_ro_wide_env("1"));
    static_assert(!parse_cuda_gdn_ro_wide_env("10"));
    static_assert(!parse_cuda_gdn_ro_wide_env("true"));
    static_assert(!resolve_cuda_gdn_ro_wide_env("1", false));
    static_assert(resolve_cuda_gdn_ro_wide_env("1", true));
    static_assert(resolve_cuda_gdn_ro_wide_env(nullptr, true, true));
    static_assert(resolve_cuda_gdn_ro_wide_env("", true, true));
    static_assert(!resolve_cuda_gdn_ro_wide_env("0", true, true));
    static_assert(!resolve_cuda_gdn_ro_wide_env(nullptr, false, true));

    static_assert(cuda_gdn_ro_wide_segs_bucket(0, 64) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(-1, 64) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(65, 64) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(1, 1) == 1);
    static_assert(cuda_gdn_ro_wide_segs_bucket(1, 3) == 3);
    static_assert(cuda_gdn_ro_wide_segs_bucket(1, 4) == 4);
    static_assert(cuda_gdn_ro_wide_segs_bucket(4, 16) == 4);
    static_assert(cuda_gdn_ro_wide_segs_bucket(5, 15) == 8);
    static_assert(cuda_gdn_ro_wide_segs_bucket(16, 48) == 16);
    static_assert(cuda_gdn_ro_wide_segs_bucket(16, 64) == 16);
    static_assert(cuda_gdn_ro_wide_segs_bucket(17, 51) == 32);
    static_assert(cuda_gdn_ro_wide_segs_bucket(32, 128) == 32);
    static_assert(cuda_gdn_ro_wide_segs_bucket(33, 99) == 48);
    static_assert(cuda_gdn_ro_wide_segs_bucket(48, 192) == 48);
    static_assert(cuda_gdn_ro_wide_segs_bucket(49, 147) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(64, 192) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(64, 256) == 64);
    static_assert(cuda_gdn_ro_wide_segs_bucket(65, 256) == 128);
    static_assert(cuda_gdn_ro_wide_segs_bucket(129, 256) == 256);

    for (int R = 1; R <= 256; ++R) {
        for (int ns : {1, 2, 4, 5, 8, 16, 17, 32, 48, 64, 96, 128, 256}) {
            if (ns > R) continue;
            const int b = cuda_gdn_ro_wide_segs_bucket(ns, R);
            CHECK(b >= ns && b <= R && b <= 256);
        }
    }
}

void run_ro_and_commit_parity(int n_layers, const std::vector<int>& seg_rows, const std::vector<int>& seg_keeps,
                              std::mt19937& rng, cudaStream_t st, bool test_graph_replay) {
    using namespace strata::poly;
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    constexpr int v_heads = 32;
    constexpr int conv_heads = 2 * k_heads + v_heads;  // 64
    constexpr int conv_dim = conv_heads * s_dim;       // 8192
    constexpr int d_inner = v_heads * s_dim;           // 4096
    constexpr int qg_stride = conv_dim + d_inner;      // 12288
    constexpr float eps = 1e-6f;

    const int n_segs = static_cast<int>(seg_rows.size());
    int total_rows = 0;
    std::vector<int> seg_first(static_cast<size_t>(n_segs));
    for (int s = 0; s < n_segs; ++s) {
        seg_first[static_cast<size_t>(s)] = total_rows;
        total_rows += seg_rows[static_cast<size_t>(s)];
    }

    const size_t past_n = static_cast<size_t>(3) * conv_dim;
    const size_t s_n = static_cast<size_t>(v_heads) * s_dim * s_dim;
    const size_t layer_n = past_n + s_n;
    const size_t seq_n = static_cast<size_t>(n_layers) * layer_n;

    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> neg_dist(-0.3f, -0.02f);

    std::vector<float> h_states(static_cast<size_t>(n_segs) * seq_n);
    for (float& v : h_states) v = dist(rng);

    std::vector<float> h_qg(static_cast<size_t>(n_layers) * static_cast<size_t>(total_rows) * qg_stride);
    std::vector<float> h_ba(static_cast<size_t>(n_layers) * static_cast<size_t>(total_rows) * (2 * v_heads));
    std::vector<float> h_cw(static_cast<size_t>(n_layers) * conv_dim * 4u);
    std::vector<float> h_dt(static_cast<size_t>(n_layers) * v_heads);
    std::vector<float> h_a(static_cast<size_t>(n_layers) * v_heads);
    std::vector<float> h_onorm(static_cast<size_t>(n_layers) * s_dim);
    for (float& v : h_qg) v = dist(rng);
    for (float& v : h_ba) v = dist(rng);
    for (float& v : h_cw) v = dist(rng);
    for (float& v : h_dt) v = dist(rng);
    for (float& v : h_a) v = neg_dist(rng);
    for (float& v : h_onorm) v = 1.0f + dist(rng);

    float *d_st_base = nullptr, *d_st_wide = nullptr;
    float *d_qg = nullptr, *d_ba = nullptr, *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_onorm = nullptr;
    float *d_out_base = nullptr, *d_out_wide = nullptr;
    float *d_ro_raw_b = nullptr, *d_ro_qkv_b = nullptr, *d_ro_alp_b = nullptr, *d_ro_bet_b = nullptr;
    float *d_ro_raw_w = nullptr, *d_ro_qkv_w = nullptr, *d_ro_alp_w = nullptr, *d_ro_bet_w = nullptr;
    Q4StepIndirectMeta *d_meta_b = nullptr, *d_meta_w = nullptr;
    Q4BatchGdnRoLayer *d_layers_b = nullptr, *d_layers_w = nullptr;

    const size_t st_bytes = h_states.size() * sizeof(float);
    const size_t ro_qkv_layer = static_cast<size_t>(total_rows) * conv_dim;
    const size_t ro_ab_layer = static_cast<size_t>(total_rows) * v_heads;
    const size_t out_floats = static_cast<size_t>(total_rows) * d_inner;

    ck(cudaMalloc(&d_st_base, st_bytes), "st_base");
    ck(cudaMalloc(&d_st_wide, st_bytes), "st_wide");
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(float)), "qg");
    ck(cudaMalloc(&d_ba, h_ba.size() * sizeof(float)), "ba");
    ck(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "cw");
    ck(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "dt");
    ck(cudaMalloc(&d_a, h_a.size() * sizeof(float)), "a");
    ck(cudaMalloc(&d_onorm, h_onorm.size() * sizeof(float)), "onorm");
    ck(cudaMalloc(&d_out_base, out_floats * sizeof(float)), "out_base");
    ck(cudaMalloc(&d_out_wide, out_floats * sizeof(float)), "out_wide");
    ck(cudaMalloc(&d_ro_raw_b, static_cast<size_t>(n_layers) * ro_qkv_layer * sizeof(float)), "ro_raw_b");
    ck(cudaMalloc(&d_ro_qkv_b, static_cast<size_t>(n_layers) * ro_qkv_layer * sizeof(float)), "ro_qkv_b");
    ck(cudaMalloc(&d_ro_alp_b, static_cast<size_t>(n_layers) * ro_ab_layer * sizeof(float)), "ro_alp_b");
    ck(cudaMalloc(&d_ro_bet_b, static_cast<size_t>(n_layers) * ro_ab_layer * sizeof(float)), "ro_bet_b");
    ck(cudaMalloc(&d_ro_raw_w, static_cast<size_t>(n_layers) * ro_qkv_layer * sizeof(float)), "ro_raw_w");
    ck(cudaMalloc(&d_ro_qkv_w, static_cast<size_t>(n_layers) * ro_qkv_layer * sizeof(float)), "ro_qkv_w");
    ck(cudaMalloc(&d_ro_alp_w, static_cast<size_t>(n_layers) * ro_ab_layer * sizeof(float)), "ro_alp_w");
    ck(cudaMalloc(&d_ro_bet_w, static_cast<size_t>(n_layers) * ro_ab_layer * sizeof(float)), "ro_bet_w");
    ck(cudaMalloc(&d_meta_b, sizeof(Q4StepIndirectMeta)), "meta_b");
    ck(cudaMalloc(&d_meta_w, sizeof(Q4StepIndirectMeta)), "meta_w");
    ck(cudaMalloc(&d_layers_b, static_cast<size_t>(n_layers) * sizeof(Q4BatchGdnRoLayer)), "layers_b");
    ck(cudaMalloc(&d_layers_w, static_cast<size_t>(n_layers) * sizeof(Q4BatchGdnRoLayer)), "layers_w");

    ck(cudaMemcpyAsync(d_st_base, h_states.data(), st_bytes, cudaMemcpyHostToDevice, st), "h2d st_b");
    ck(cudaMemcpyAsync(d_st_wide, h_states.data(), st_bytes, cudaMemcpyHostToDevice, st), "h2d st_w");
    ck(cudaMemcpyAsync(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d qg");
    ck(cudaMemcpyAsync(d_ba, h_ba.data(), h_ba.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d ba");
    ck(cudaMemcpyAsync(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d cw");
    ck(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d dt");
    ck(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d a");
    ck(cudaMemcpyAsync(d_onorm, h_onorm.data(), h_onorm.size() * sizeof(float), cudaMemcpyHostToDevice, st), "h2d onorm");

    Q4StepIndirectMeta hm_b{}, hm_w{};
    hm_b.n_gdn_segs = n_segs;
    hm_w.n_gdn_segs = n_segs;
    for (int s = 0; s < n_segs; ++s) {
        hm_b.gdn_first[s] = static_cast<uint16_t>(seg_first[static_cast<size_t>(s)]);
        hm_b.gdn_rows[s] = static_cast<uint8_t>(seg_rows[static_cast<size_t>(s)]);
        hm_b.gdn_state_base[s] = d_st_base + static_cast<size_t>(s) * seq_n;
        hm_w.gdn_first[s] = hm_b.gdn_first[s];
        hm_w.gdn_rows[s] = hm_b.gdn_rows[s];
        hm_w.gdn_state_base[s] = d_st_wide + static_cast<size_t>(s) * seq_n;
    }
    ck(cudaMemcpyAsync(d_meta_b, &hm_b, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "h2d meta_b");
    ck(cudaMemcpyAsync(d_meta_w, &hm_w, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "h2d meta_w");

    std::vector<Q4BatchGdnRoLayer> hl_b(static_cast<size_t>(n_layers)), hl_w(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        const size_t base_off = static_cast<size_t>(l) * layer_n;
        hl_b[static_cast<size_t>(l)] = {base_off, base_off + past_n,
                                        d_ro_raw_b + static_cast<size_t>(l) * ro_qkv_layer,
                                        d_ro_qkv_b + static_cast<size_t>(l) * ro_qkv_layer,
                                        d_ro_alp_b + static_cast<size_t>(l) * ro_ab_layer,
                                        d_ro_bet_b + static_cast<size_t>(l) * ro_ab_layer};
        hl_w[static_cast<size_t>(l)] = {base_off, base_off + past_n,
                                        d_ro_raw_w + static_cast<size_t>(l) * ro_qkv_layer,
                                        d_ro_qkv_w + static_cast<size_t>(l) * ro_qkv_layer,
                                        d_ro_alp_w + static_cast<size_t>(l) * ro_ab_layer,
                                        d_ro_bet_w + static_cast<size_t>(l) * ro_ab_layer};
    }
    ck(cudaMemcpyAsync(d_layers_b, hl_b.data(), hl_b.size() * sizeof(Q4BatchGdnRoLayer), cudaMemcpyHostToDevice, st), "h2d lb");
    ck(cudaMemcpyAsync(d_layers_w, hl_w.data(), hl_w.size() * sizeof(Q4BatchGdnRoLayer), cudaMemcpyHostToDevice, st), "h2d lw");

    const int bucket = cuda_gdn_ro_wide_segs_bucket(n_segs, total_rows);

    float max_ro_err = 0.0f;
    for (int l = 0; l < n_layers; ++l) {
        const float* qg_l = d_qg + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * qg_stride;
        const float* ba_l = d_ba + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * (2 * v_heads);
        const float* cw_l = d_cw + static_cast<size_t>(l) * conv_dim * 4u;
        const float* dt_l = d_dt + static_cast<size_t>(l) * v_heads;
        const float* a_l = d_a + static_cast<size_t>(l) * v_heads;
        const float* on_l = d_onorm + static_cast<size_t>(l) * s_dim;

        // Baseline RO indirect (GDN_RO_WIDE=0, max_segs=0).
        cuda_gdn_ro_wide_override(0);
        q4_gdn_decode_fused_seqs_ro_indirect(qg_l, ba_l, cw_l, d_meta_b,
                                             static_cast<ptrdiff_t>(hl_b[l].past_off),
                                             static_cast<ptrdiff_t>(hl_b[l].state_off),
                                             hl_b[l].raw_qkv, hl_b[l].qkv, hl_b[l].alpha, hl_b[l].beta,
                                             dt_l, a_l, on_l, d_out_base, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, 0);

        // Wide RO indirect (GDN_RO_WIDE=1, max_segs=bucket).
        cuda_gdn_ro_wide_override(1);
        q4_gdn_decode_fused_seqs_ro_indirect(qg_l, ba_l, cw_l, d_meta_w,
                                             static_cast<ptrdiff_t>(hl_w[l].past_off),
                                             static_cast<ptrdiff_t>(hl_w[l].state_off),
                                             hl_w[l].raw_qkv, hl_w[l].qkv, hl_w[l].alpha, hl_w[l].beta,
                                             dt_l, a_l, on_l, d_out_wide, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, bucket);

        std::vector<float> ob(out_floats), ow(out_floats);
        ck(cudaMemcpyAsync(ob.data(), d_out_base, out_floats * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h ob");
        ck(cudaMemcpyAsync(ow.data(), d_out_wide, out_floats * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h ow");
        ck(cudaStreamSynchronize(st), "sync ro layer");
        for (size_t i = 0; i < out_floats; ++i) {
            max_ro_err = std::max(max_ro_err, std::fabs(ob[i] - ow[i]));
        }
    }

    // Verify RO never mutated states!
    std::vector<float> st_after_ro(h_states.size());
    ck(cudaMemcpy(st_after_ro.data(), d_st_wide, st_bytes, cudaMemcpyDeviceToHost), "d2h st after ro");
    CHECK(std::memcmp(st_after_ro.data(), h_states.data(), st_bytes) == 0);

    // Optional CUDA Graph capture with `bucket` and replay with smaller `n_segs` (half segments active).
    if (test_graph_replay && n_segs >= 4) {
        cuda_gdn_ro_wide_override(1);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap begin");
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta_w,
                                             static_cast<ptrdiff_t>(hl_w[0].past_off),
                                             static_cast<ptrdiff_t>(hl_w[0].state_off),
                                             hl_w[0].raw_qkv, hl_w[0].qkv, hl_w[0].alpha, hl_w[0].beta,
                                             d_dt, d_a, d_onorm, d_out_wide, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, bucket);
        ck(cudaStreamEndCapture(st, &graph), "cap end");
        ck(cudaGraphInstantiate(&exec, graph, 0), "cap inst");

        // Replay with fewer active segments (n_segs / 2) and one zero-row segment to prove early exit!
        Q4StepIndirectMeta hm_sub = hm_w;
        hm_sub.n_gdn_segs = n_segs / 2;
        if (hm_sub.n_gdn_segs >= 2) hm_sub.gdn_rows[1] = 0;
        ck(cudaMemcpyAsync(d_meta_w, &hm_sub, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "h2d meta sub");
        ck(cudaMemsetAsync(d_out_wide, 0, out_floats * sizeof(float), st), "zero out sub");
        ck(cudaGraphLaunch(exec, st), "graph replay");

        Q4StepIndirectMeta hm_sub_b = hm_b;
        hm_sub_b.n_gdn_segs = hm_sub.n_gdn_segs;
        if (hm_sub_b.n_gdn_segs >= 2) hm_sub_b.gdn_rows[1] = 0;
        ck(cudaMemcpyAsync(d_meta_b, &hm_sub_b, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "h2d meta sub b");
        ck(cudaMemsetAsync(d_out_base, 0, out_floats * sizeof(float), st), "zero out sub b");
        cuda_gdn_ro_wide_override(0);
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta_b,
                                             static_cast<ptrdiff_t>(hl_b[0].past_off),
                                             static_cast<ptrdiff_t>(hl_b[0].state_off),
                                             hl_b[0].raw_qkv, hl_b[0].qkv, hl_b[0].alpha, hl_b[0].beta,
                                             d_dt, d_a, d_onorm, d_out_base, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, 0);

        std::vector<float> ob(out_floats), ow(out_floats);
        ck(cudaMemcpyAsync(ob.data(), d_out_base, out_floats * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h sub b");
        ck(cudaMemcpyAsync(ow.data(), d_out_wide, out_floats * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h sub w");
        ck(cudaStreamSynchronize(st), "sync graph replay");

        float sub_err = 0.0f;
        for (int s = 0; s < hm_sub.n_gdn_segs; ++s) {
            const int r0 = hm_sub.gdn_first[s];
            const int rm = hm_sub.gdn_rows[s];
            for (int r = r0; r < r0 + rm; ++r) {
                for (int d = 0; d < d_inner; ++d) {
                    const size_t idx = static_cast<size_t>(r) * d_inner + static_cast<size_t>(d);
                    sub_err = std::max(sub_err, std::fabs(ob[idx] - ow[idx]));
                }
            }
        }
        CHECK(sub_err < 1e-5f);

        // Restore full meta & layer-0 RO buffers for commit parity below.
        ck(cudaMemcpyAsync(d_meta_b, &hm_b, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "restore mb");
        ck(cudaMemcpyAsync(d_meta_w, &hm_w, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "restore mw");
        cuda_gdn_ro_wide_override(0);
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta_b,
                                             static_cast<ptrdiff_t>(hl_b[0].past_off),
                                             static_cast<ptrdiff_t>(hl_b[0].state_off),
                                             hl_b[0].raw_qkv, hl_b[0].qkv, hl_b[0].alpha, hl_b[0].beta,
                                             d_dt, d_a, d_onorm, d_out_base, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, 0);
        cuda_gdn_ro_wide_override(1);
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_meta_w,
                                             static_cast<ptrdiff_t>(hl_w[0].past_off),
                                             static_cast<ptrdiff_t>(hl_w[0].state_off),
                                             hl_w[0].raw_qkv, hl_w[0].qkv, hl_w[0].alpha, hl_w[0].beta,
                                             d_dt, d_a, d_onorm, d_out_wide, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, bucket);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // Commit parity across all layers in chunks of Q4BatchCommitSegs::kMax (32).
    for (int base = 0; base < n_segs; base += Q4BatchCommitSegs::kMax) {
        Q4BatchCommitSegs cb{}, cw{};
        const int end = std::min(n_segs, base + Q4BatchCommitSegs::kMax);
        for (int s = base; s < end; ++s) {
            const int idx = cb.n_segs++;
            cw.n_segs++;
            cb.first[idx] = cw.first[idx] = seg_first[static_cast<size_t>(s)];
            cb.keep[idx] = cw.keep[idx] = seg_keeps[static_cast<size_t>(s)];
            cb.state_base[idx] = d_st_base + static_cast<size_t>(s) * seq_n;
            cw.state_base[idx] = d_st_wide + static_cast<size_t>(s) * seq_n;
        }
        cuda_gdn_ro_wide_override(0);
        q4_gdn_commit_segs_all_layers(d_layers_b, n_layers, cb, s_dim, v_heads, k_heads, st, false);
        cuda_gdn_ro_wide_override(1);
        q4_gdn_commit_segs_all_layers(d_layers_w, n_layers, cw, s_dim, v_heads, k_heads, st, false);
    }

    std::vector<float> fin_b(h_states.size()), fin_w(h_states.size());
    ck(cudaMemcpyAsync(fin_b.data(), d_st_base, st_bytes, cudaMemcpyDeviceToHost, st), "d2h fin_b");
    ck(cudaMemcpyAsync(fin_w.data(), d_st_wide, st_bytes, cudaMemcpyDeviceToHost, st), "d2h fin_w");
    ck(cudaStreamSynchronize(st), "sync commit");

    float max_cm_err = 0.0f;
    for (size_t i = 0; i < fin_b.size(); ++i) {
        max_cm_err = std::max(max_cm_err, std::fabs(fin_b[i] - fin_w[i]));
    }
    std::printf("[gdn_ro_wide] layers=%d segs=%2d R=%3d bucket=%2d: ro_err=%.2e commit_err=%.2e\n",
                n_layers, n_segs, total_rows, bucket, max_ro_err, max_cm_err);
    CHECK(max_ro_err < 1e-5f && max_cm_err < 1e-5f);

    cudaFree(d_st_base);
    cudaFree(d_st_wide);
    cudaFree(d_qg);
    cudaFree(d_ba);
    cudaFree(d_cw);
    cudaFree(d_dt);
    cudaFree(d_a);
    cudaFree(d_onorm);
    cudaFree(d_out_base);
    cudaFree(d_out_wide);
    cudaFree(d_ro_raw_b);
    cudaFree(d_ro_qkv_b);
    cudaFree(d_ro_alp_b);
    cudaFree(d_ro_bet_b);
    cudaFree(d_ro_raw_w);
    cudaFree(d_ro_qkv_w);
    cudaFree(d_ro_alp_w);
    cudaFree(d_ro_bet_w);
    cudaFree(d_meta_b);
    cudaFree(d_meta_w);
    cudaFree(d_layers_b);
    cudaFree(d_layers_w);
}

void test_ple_and_scatter_max_segs(cudaStream_t st) {
    using namespace strata::poly;
    constexpr int C = 16;
    constexpr int M = 3;
    constexpr int R = C * M;
    constexpr int channels = 512;
    constexpr int conv_k = 4;
    constexpr int dil = 1;
    constexpr int hlen = (conv_k - 1) * dil;
    constexpr size_t dh = 512;
    const size_t seq_floats = static_cast<size_t>(channels) * hlen + static_cast<size_t>(M + 1) * dh;
    const int bucket = cuda_gdn_ro_wide_segs_bucket(C, R);
    CHECK(bucket == 16);

    float *d_st_a = nullptr, *d_st_b = nullptr;
    float *d_ci = nullptr, *d_gt = nullptr, *d_w = nullptr, *d_ro_a = nullptr, *d_ro_b = nullptr;
    float *d_hid_a = nullptr, *d_hid_b = nullptr, *d_src = nullptr;
    Q4StepIndirectMeta *d_ma = nullptr, *d_mb = nullptr;

    ck(cudaMalloc(&d_st_a, C * seq_floats * sizeof(float)), "st_a");
    ck(cudaMalloc(&d_st_b, C * seq_floats * sizeof(float)), "st_b");
    ck(cudaMemset(d_st_a, 0x3d, C * seq_floats * sizeof(float)), "init st_a");
    ck(cudaMemcpy(d_st_b, d_st_a, C * seq_floats * sizeof(float), cudaMemcpyDeviceToDevice), "cp st");
    ck(cudaMalloc(&d_ci, R * channels * sizeof(float)), "ci");
    ck(cudaMalloc(&d_gt, R * channels * sizeof(float)), "gt");
    ck(cudaMalloc(&d_w, channels * conv_k * sizeof(float)), "w");
    ck(cudaMalloc(&d_ro_a, R * channels * sizeof(float)), "ro_a");
    ck(cudaMalloc(&d_ro_b, R * channels * sizeof(float)), "ro_b");
    ck(cudaMalloc(&d_hid_a, R * channels * sizeof(float)), "hid_a");
    ck(cudaMalloc(&d_hid_b, R * channels * sizeof(float)), "hid_b");
    ck(cudaMalloc(&d_src, R * dh * sizeof(float)), "src");
    ck(cudaMalloc(&d_ma, sizeof(Q4StepIndirectMeta)), "ma");
    ck(cudaMalloc(&d_mb, sizeof(Q4StepIndirectMeta)), "mb");

    ck(cudaMemset(d_ci, 0x3e, R * channels * sizeof(float)), "init ci");
    ck(cudaMemset(d_gt, 0x3d, R * channels * sizeof(float)), "init gt");
    ck(cudaMemset(d_w, 0x3e, channels * conv_k * sizeof(float)), "init w");
    ck(cudaMemset(d_hid_a, 0, R * channels * sizeof(float)), "z hid_a");
    ck(cudaMemset(d_hid_b, 0, R * channels * sizeof(float)), "z hid_b");
    ck(cudaMemset(d_src, 0x3f, R * dh * sizeof(float)), "init src");

    Q4StepIndirectMeta hma{}, hmb{};
    hma.n_gdn_segs = hmb.n_gdn_segs = C;
    for (int s = 0; s < C; ++s) {
        hma.gdn_first[s] = hmb.gdn_first[s] = static_cast<uint16_t>(s * M);
        hma.gdn_rows[s] = hmb.gdn_rows[s] = static_cast<uint8_t>(M);
        hma.gdn_state_base[s] = d_st_a + static_cast<size_t>(s) * seq_floats;
        hmb.gdn_state_base[s] = d_st_b + static_cast<size_t>(s) * seq_floats;
    }
    ck(cudaMemcpy(d_ma, &hma, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice), "h2d ma");
    ck(cudaMemcpy(d_mb, &hmb, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice), "h2d mb");

    q4_ple_conv_res_segs_ro_indirect(d_ci, d_gt, d_w, d_ma, 0, d_ro_a, d_hid_a, channels, conv_k, dil, R, st, 0);
    q4_ple_conv_res_segs_ro_indirect(d_ci, d_gt, d_w, d_mb, 0, d_ro_b, d_hid_b, channels, conv_k, dil, R, st, bucket);

    const ptrdiff_t hn_off = static_cast<ptrdiff_t>(channels * hlen);
    q4_scatter_draft_h_indirect(d_src, d_ma, hn_off, dh, R, st, 0);
    q4_scatter_draft_h_indirect(d_src, d_mb, hn_off, dh, R, st, bucket);
    ck(cudaStreamSynchronize(st), "sync ple/scatter");

    std::vector<float> ha(R * channels), hb(R * channels);
    ck(cudaMemcpy(ha.data(), d_hid_a, ha.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ha");
    ck(cudaMemcpy(hb.data(), d_hid_b, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hb");
    CHECK(std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0);

    std::vector<float> sa(C * seq_floats), sb(C * seq_floats);
    ck(cudaMemcpy(sa.data(), d_st_a, sa.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sa");
    ck(cudaMemcpy(sb.data(), d_st_b, sb.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sb");
    CHECK(std::memcmp(sa.data(), sb.data(), sa.size() * sizeof(float)) == 0);

    cudaFree(d_st_a);
    cudaFree(d_st_b);
    cudaFree(d_ci);
    cudaFree(d_gt);
    cudaFree(d_w);
    cudaFree(d_ro_a);
    cudaFree(d_ro_b);
    cudaFree(d_hid_a);
    cudaFree(d_hid_b);
    cudaFree(d_src);
    cudaFree(d_ma);
    cudaFree(d_mb);
}

void test_misaligned_fallbacks(std::mt19937& rng, cudaStream_t st) {
    using namespace strata::poly;
    constexpr int s_dim = 128;
    constexpr int k_heads = 16;
    constexpr int v_heads = 32;
    constexpr int conv_heads = 2 * k_heads + v_heads;
    constexpr int conv_dim = conv_heads * s_dim;
    constexpr int d_inner = v_heads * s_dim;
    constexpr int qg_stride = conv_dim + d_inner;
    constexpr int n_segs = 4;
    constexpr int seg_m = 3;
    constexpr int total_rows = n_segs * seg_m;
    constexpr float eps = 1e-6f;

    const size_t past_n = static_cast<size_t>(3) * conv_dim;
    const size_t s_n = static_cast<size_t>(v_heads) * s_dim * s_dim;
    // Extra +16 floats padding per segment so +1 float (4-byte) misalignment stays strictly in-bounds.
    const size_t seq_stride = past_n + s_n + 16u;

    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> neg_dist(-0.3f, -0.02f);
    std::vector<float> h_st_init(static_cast<size_t>(n_segs) * seq_stride, 0.0f);
    std::vector<float> h_qg(static_cast<size_t>(total_rows) * qg_stride);
    std::vector<float> h_ba(static_cast<size_t>(total_rows) * (2 * v_heads));
    std::vector<float> h_cw(static_cast<size_t>(conv_dim) * 4u);
    std::vector<float> h_dt(v_heads);
    std::vector<float> h_a(v_heads);
    std::vector<float> h_onorm(s_dim);
    for (float& v : h_st_init) v = dist(rng);
    for (float& v : h_qg) v = dist(rng);
    for (float& v : h_ba) v = dist(rng);
    for (float& v : h_cw) v = dist(rng);
    for (float& v : h_dt) v = dist(rng);
    for (float& v : h_a) v = neg_dist(rng);
    for (float& v : h_onorm) v = 1.0f + dist(rng);

    float *d_st_ref = nullptr, *d_st_tst = nullptr;
    float *d_qg = nullptr, *d_ba = nullptr, *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_onorm = nullptr;
    float *d_raw_ref = nullptr, *d_qkv_ref = nullptr, *d_alp_ref = nullptr, *d_bet_ref = nullptr, *d_out_ref = nullptr;
    float *d_raw_tst = nullptr, *d_qkv_tst = nullptr, *d_alp_tst = nullptr, *d_bet_tst = nullptr, *d_out_tst = nullptr;
    Q4StepIndirectMeta *d_mref = nullptr, *d_mtst = nullptr;
    Q4BatchGdnRoLayer *d_lref = nullptr, *d_ltst = nullptr;

    const size_t st_bytes = h_st_init.size() * sizeof(float);
    const size_t qkv_floats = static_cast<size_t>(total_rows) * conv_dim + 16u;
    const size_t ab_floats = static_cast<size_t>(total_rows) * v_heads;
    const size_t out_floats = static_cast<size_t>(total_rows) * d_inner;

    ck(cudaMalloc(&d_st_ref, st_bytes), "ma st_ref");
    ck(cudaMalloc(&d_st_tst, st_bytes), "ma st_tst");
    ck(cudaMalloc(&d_qg, h_qg.size() * sizeof(float)), "ma qg");
    ck(cudaMalloc(&d_ba, h_ba.size() * sizeof(float)), "ma ba");
    ck(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "ma cw");
    ck(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "ma dt");
    ck(cudaMalloc(&d_a, h_a.size() * sizeof(float)), "ma a");
    ck(cudaMalloc(&d_onorm, h_onorm.size() * sizeof(float)), "ma onorm");
    ck(cudaMalloc(&d_raw_ref, qkv_floats * sizeof(float)), "ma raw_ref");
    ck(cudaMalloc(&d_qkv_ref, qkv_floats * sizeof(float)), "ma qkv_ref");
    ck(cudaMalloc(&d_alp_ref, ab_floats * sizeof(float)), "ma alp_ref");
    ck(cudaMalloc(&d_bet_ref, ab_floats * sizeof(float)), "ma bet_ref");
    ck(cudaMalloc(&d_out_ref, out_floats * sizeof(float)), "ma out_ref");
    ck(cudaMalloc(&d_raw_tst, qkv_floats * sizeof(float)), "ma raw_tst");
    ck(cudaMalloc(&d_qkv_tst, qkv_floats * sizeof(float)), "ma qkv_tst");
    ck(cudaMalloc(&d_alp_tst, ab_floats * sizeof(float)), "ma alp_tst");
    ck(cudaMalloc(&d_bet_tst, ab_floats * sizeof(float)), "ma bet_tst");
    ck(cudaMalloc(&d_out_tst, out_floats * sizeof(float)), "ma out_tst");
    ck(cudaMalloc(&d_mref, sizeof(Q4StepIndirectMeta)), "ma mref");
    ck(cudaMalloc(&d_mtst, sizeof(Q4StepIndirectMeta)), "ma mtst");
    ck(cudaMalloc(&d_lref, sizeof(Q4BatchGdnRoLayer)), "ma lref");
    ck(cudaMalloc(&d_ltst, sizeof(Q4BatchGdnRoLayer)), "ma ltst");

    ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qg");
    ck(cudaMemcpy(d_ba, h_ba.data(), h_ba.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d ba");
    ck(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d cw");
    ck(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d dt");
    ck(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d a");
    ck(cudaMemcpy(d_onorm, h_onorm.data(), h_onorm.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d onorm");

    const auto run_case = [&](const char* label, size_t base_shift, size_t state_off_shift, size_t qkv_shift,
                              bool direct_ro_wide_kernel) {
        ck(cudaMemcpy(d_st_ref, h_st_init.data(), st_bytes, cudaMemcpyHostToDevice), "init st_ref");
        ck(cudaMemcpy(d_st_tst, h_st_init.data(), st_bytes, cudaMemcpyHostToDevice), "init st_tst");
        ck(cudaMemsetAsync(d_out_ref, 0, out_floats * sizeof(float), st), "z out_ref");
        ck(cudaMemsetAsync(d_out_tst, 0, out_floats * sizeof(float), st), "z out_tst");

        Q4StepIndirectMeta mref{}, mtst{};
        mref.n_gdn_segs = n_segs;
        mtst.n_gdn_segs = n_segs;
        for (int sg = 0; sg < n_segs; ++sg) {
            mref.gdn_first[sg] = static_cast<uint16_t>(sg * seg_m);
            mref.gdn_rows[sg] = static_cast<uint16_t>(seg_m);
            mref.gdn_state_base[sg] = d_st_ref + static_cast<size_t>(sg) * seq_stride + base_shift;
            mtst.gdn_first[sg] = static_cast<uint16_t>(sg * seg_m);
            mtst.gdn_rows[sg] = static_cast<uint16_t>(seg_m);
            mtst.gdn_state_base[sg] = d_st_tst + static_cast<size_t>(sg) * seq_stride + base_shift;
        }
        ck(cudaMemcpy(d_mref, &mref, sizeof(mref), cudaMemcpyHostToDevice), "h2d mref");
        ck(cudaMemcpy(d_mtst, &mtst, sizeof(mtst), cudaMemcpyHostToDevice), "h2d mtst");

        const ptrdiff_t state_off = static_cast<ptrdiff_t>(past_n + state_off_shift);
        float* qkv_ref_p = d_qkv_ref + qkv_shift;
        float* qkv_tst_p = d_qkv_tst + qkv_shift;

        // Baseline scalar RO + Commit.
        cuda_gdn_ro_wide_override(0);
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_mref, 0, state_off,
                                             d_raw_ref, qkv_ref_p, d_alp_ref, d_bet_ref,
                                             d_dt, d_a, d_onorm, d_out_ref, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, 0);

        // Candidate (either through launcher with wide override ON, or direct wide kernel for device-side guard).
        cuda_gdn_ro_wide_override(1);
        q4_gdn_decode_fused_seqs_ro_indirect(d_qg, d_ba, d_cw, d_mtst, 0, state_off,
                                             d_raw_tst, qkv_tst_p, d_alp_tst, d_bet_tst,
                                             d_dt, d_a, d_onorm, d_out_tst, nullptr,
                                             s_dim, v_heads, k_heads, total_rows, eps, st, false, n_segs);
        ck(cudaGetLastError(), label);
        ck(cudaStreamSynchronize(st), label);

        std::vector<float> ho_ref(out_floats), ho_tst(out_floats);
        ck(cudaMemcpy(ho_ref.data(), d_out_ref, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h oref");
        ck(cudaMemcpy(ho_tst.data(), d_out_tst, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h otst");
        float ro_err = 0.0f;
        for (size_t i = 0; i < out_floats; ++i) ro_err = std::max(ro_err, std::fabs(ho_ref[i] - ho_tst[i]));
        CHECK(ro_err < 1e-5f);

        if (direct_ro_wide_kernel) {
            // Directly invoke the wide RO kernel on the misaligned inputs and verify 0-ULP bit-exact parity
            // against a 16-byte aligned copy of the exact same state & qkv inputs.
            std::vector<float> h_st_aligned(static_cast<size_t>(n_segs) * seq_stride, 0.0f);
            for (int sg = 0; sg < n_segs; ++sg) {
                const size_t src_off = static_cast<size_t>(sg) * seq_stride + base_shift + state_off_shift;
                const size_t dst_off = static_cast<size_t>(sg) * seq_stride;
                std::memcpy(h_st_aligned.data() + dst_off + past_n, h_st_init.data() + src_off + past_n,
                            s_n * sizeof(float));
            }
            ck(cudaMemcpy(d_st_ref, h_st_aligned.data(), st_bytes, cudaMemcpyHostToDevice), "aligned st");
            ck(cudaMemcpyAsync(d_qkv_ref, qkv_tst_p, static_cast<size_t>(total_rows) * conv_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, st), "aligned qkv");
            Q4StepIndirectMeta malign = mref;
            for (int sg = 0; sg < n_segs; ++sg) {
                malign.gdn_state_base[sg] = d_st_ref + static_cast<size_t>(sg) * seq_stride;
            }
            ck(cudaMemcpy(d_mref, &malign, sizeof(malign), cudaMemcpyHostToDevice), "h2d malign");
            ck(cudaMemsetAsync(d_out_ref, 0, out_floats * sizeof(float), st), "z direct ref");
            ck(cudaMemsetAsync(d_out_tst, 0, out_floats * sizeof(float), st), "z direct tst");
            q4_gdn_state_reg_segs_ro_wide_kernel<128><<<dim3(v_heads * (s_dim >> 3), n_segs), dim3(256), 0, st>>>(
                d_qkv_ref, d_alp_tst, d_bet_tst, d_mref, static_cast<ptrdiff_t>(past_n), d_out_ref, v_heads, k_heads);
            q4_gdn_state_reg_segs_ro_wide_kernel<128><<<dim3(v_heads * (s_dim >> 3), n_segs), dim3(256), 0, st>>>(
                qkv_tst_p, d_alp_tst, d_bet_tst, d_mtst, state_off, d_out_tst, v_heads, k_heads);
            ck(cudaGetLastError(), "direct misaligned ro_wide");
            ck(cudaStreamSynchronize(st), "sync direct misaligned ro_wide");
            std::vector<float> h_al(out_floats), h_mis(out_floats);
            ck(cudaMemcpy(h_al.data(), d_out_ref, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h direct ref");
            ck(cudaMemcpy(h_mis.data(), d_out_tst, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h direct tst");
            CHECK(std::memcmp(h_al.data(), h_mis.data(), out_floats * sizeof(float)) == 0);
            // Restore d_st_ref & d_qkv_ref & d_mref for the commit check below.
            ck(cudaMemcpy(d_st_ref, h_st_init.data(), st_bytes, cudaMemcpyHostToDevice), "restore st_ref");
            ck(cudaMemcpyAsync(qkv_ref_p, qkv_tst_p, static_cast<size_t>(total_rows) * conv_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, st), "restore qkv_ref");
        }

        // Commit parity (device-side info.state_off / info.qkv misalignment while segs.state_base may be aligned!).
        Q4BatchGdnRoLayer lref{}, ltst{};
        lref.past_off = 0;
        lref.state_off = static_cast<size_t>(state_off);
        lref.raw_qkv = d_raw_ref;
        lref.qkv = qkv_ref_p;
        lref.alpha = d_alp_ref;
        lref.beta = d_bet_ref;

        ltst.past_off = 0;
        ltst.state_off = static_cast<size_t>(state_off);
        ltst.raw_qkv = d_raw_tst;
        ltst.qkv = qkv_tst_p;
        ltst.alpha = d_alp_tst;
        ltst.beta = d_bet_tst;
        ck(cudaMemcpy(d_lref, &lref, sizeof(lref), cudaMemcpyHostToDevice), "h2d lref");
        ck(cudaMemcpy(d_ltst, &ltst, sizeof(ltst), cudaMemcpyHostToDevice), "h2d ltst");

        Q4BatchCommitSegs sref{}, stst{};
        sref.n_segs = n_segs;
        stst.n_segs = n_segs;
        for (int sg = 0; sg < n_segs; ++sg) {
            sref.first[sg] = sg * seg_m;
            sref.keep[sg] = (sg == 1) ? 0 : 2;
            sref.state_base[sg] = d_st_ref + static_cast<size_t>(sg) * seq_stride + base_shift;
            stst.first[sg] = sg * seg_m;
            stst.keep[sg] = (sg == 1) ? 0 : 2;
            stst.state_base[sg] = d_st_tst + static_cast<size_t>(sg) * seq_stride + base_shift;
        }

        cuda_gdn_ro_wide_override(0);
        q4_gdn_commit_segs_all_layers(d_lref, 1, sref, s_dim, v_heads, k_heads, st, false);
        cuda_gdn_ro_wide_override(1);
        q4_gdn_commit_segs_all_layers(d_ltst, 1, stst, s_dim, v_heads, k_heads, st, false);
        ck(cudaGetLastError(), label);
        ck(cudaStreamSynchronize(st), label);

        std::vector<float> hs_ref(h_st_init.size()), hs_tst(h_st_init.size());
        ck(cudaMemcpy(hs_ref.data(), d_st_ref, st_bytes, cudaMemcpyDeviceToHost), "d2h sref");
        ck(cudaMemcpy(hs_tst.data(), d_st_tst, st_bytes, cudaMemcpyDeviceToHost), "d2h stst");
        float c_err = 0.0f;
        for (size_t i = 0; i < hs_ref.size(); ++i) c_err = std::max(c_err, std::fabs(hs_ref[i] - hs_tst[i]));
        CHECK(c_err < 1e-5f);
        std::printf("[gdn_ro_wide] misaligned %-22s: ro_err=%.2e commit_err=%.2e\n", label, ro_err, c_err);
    };

    // 1. Misaligned ro_qkv (+1 float = +4B)
    run_case("ro_qkv+4B", 0u, 0u, 1u, true);
    // 2. Misaligned state_off (+1 float = +4B)
    run_case("state_off+4B", 0u, 1u, 0u, true);
    // 3. Misaligned device-side state_base (+1 float = +4B; host state_off & ro_qkv are 16B-aligned!)
    run_case("dev_state_base+4B", 1u, 0u, 0u, false);
    // 4. Both device-side state_off & d_layers.qkv misaligned (+1 float; host segs.state_base is 16B-aligned!)
    run_case("dev_state_off+qkv+4B", 0u, 1u, 1u, true);

    cudaFree(d_st_ref);
    cudaFree(d_st_tst);
    cudaFree(d_qg);
    cudaFree(d_ba);
    cudaFree(d_cw);
    cudaFree(d_dt);
    cudaFree(d_a);
    cudaFree(d_onorm);
    cudaFree(d_raw_ref);
    cudaFree(d_qkv_ref);
    cudaFree(d_alp_ref);
    cudaFree(d_bet_ref);
    cudaFree(d_out_ref);
    cudaFree(d_raw_tst);
    cudaFree(d_qkv_tst);
    cudaFree(d_alp_tst);
    cudaFree(d_bet_tst);
    cudaFree(d_out_tst);
    cudaFree(d_mref);
    cudaFree(d_mtst);
    cudaFree(d_lref);
    cudaFree(d_ltst);
}

void test_lazy_commit_pingpong_zero_ulp(std::mt19937& rng, cudaStream_t st) {
    using namespace strata::poly;
    constexpr int n_layers = 2;
    constexpr int n_segs = 16;
    constexpr int m_ro = 3;
    constexpr int total_rows = n_segs * m_ro;  // 48
    constexpr int s_dim = 128, k_heads = 16, v_heads = 32;
    constexpr int conv_heads = 2 * k_heads + v_heads;
    constexpr int conv_dim = conv_heads * s_dim;
    constexpr int d_inner = v_heads * s_dim;
    constexpr int qg_stride = conv_dim + d_inner;
    constexpr float eps = 1e-6f;
    constexpr int n_steps = 3;  // step 0 (slot 0) -> step 1 (slot 1, graph) -> step 2 (slot 0, SAME graph)

    const size_t past_n = static_cast<size_t>(3) * conv_dim;
    const size_t s_n = static_cast<size_t>(v_heads) * s_dim * s_dim;
    const size_t layer_n = past_n + s_n;
    const size_t seq_n = static_cast<size_t>(n_layers) * layer_n;
    const size_t st_floats = static_cast<size_t>(n_segs) * seq_n;
    const size_t st_bytes = st_floats * sizeof(float);

    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t raw_f = up64(static_cast<size_t>(total_rows) * conv_dim);
    const size_t qkv_f = up64(static_cast<size_t>(total_rows) * conv_dim);
    const size_t ab_f = up64(static_cast<size_t>(total_rows) * v_heads);
    const size_t per_layer_f = raw_f + qkv_f + 2u * ab_f;
    const size_t stride_f = static_cast<size_t>(n_layers) * per_layer_f;

    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> neg_dist(-0.3f, -0.02f);

    std::vector<float> h_st0(st_floats);
    for (float& v : h_st0) v = dist(rng);
    std::vector<float> h_cw(static_cast<size_t>(n_layers) * conv_dim * 4u);
    std::vector<float> h_dt(static_cast<size_t>(n_layers) * v_heads);
    std::vector<float> h_a(static_cast<size_t>(n_layers) * v_heads);
    std::vector<float> h_onorm(static_cast<size_t>(n_layers) * s_dim);
    for (float& v : h_cw) v = dist(rng);
    for (float& v : h_dt) v = dist(rng);
    for (float& v : h_a) v = neg_dist(rng);
    for (float& v : h_onorm) v = 1.0f + dist(rng);

    const size_t step_qg_n = static_cast<size_t>(n_layers) * static_cast<size_t>(total_rows) * qg_stride;
    const size_t step_ba_n = static_cast<size_t>(n_layers) * static_cast<size_t>(total_rows) * (2 * v_heads);
    const size_t out_n = static_cast<size_t>(total_rows) * d_inner;

    std::vector<std::vector<float>> h_qg(n_steps), h_ba(n_steps);
    for (int t = 0; t < n_steps; ++t) {
        h_qg[t].resize(step_qg_n);
        h_ba[t].resize(step_ba_n);
        for (float& v : h_qg[t]) v = dist(rng);
        for (float& v : h_ba[t]) v = dist(rng);
    }

    // Heterogeneous keeps per step including 0, 1, 2, 3.
    const int keeps[n_steps][n_segs] = {
        {0, 1, 2, 3, 1, 0, 3, 2, 2, 1, 0, 3, 3, 2, 1, 0},
        {3, 2, 1, 0, 2, 3, 0, 1, 1, 3, 2, 0, 0, 1, 3, 2},
        {2, 0, 3, 1, 3, 1, 2, 0, 3, 2, 1, 2, 1, 0, 2, 3},
    };

    float *d_st_ref = nullptr, *d_st_lazy = nullptr;
    float *d_qg = nullptr, *d_ba = nullptr, *d_cw = nullptr, *d_dt = nullptr, *d_a = nullptr, *d_onorm = nullptr;
    float *d_out_ref = nullptr, *d_out_lazy = nullptr;
    float *d_ro_ref = nullptr, *d_ro_lazy = nullptr;
    Q4StepIndirectMeta *d_mref = nullptr, *d_mlazy = nullptr;
    Q4BatchGdnRoLayer *d_lref = nullptr, *d_llazy0 = nullptr, *d_llazy1 = nullptr;

    ck(cudaMalloc(&d_st_ref, st_bytes), "lz st_ref");
    ck(cudaMalloc(&d_st_lazy, st_bytes), "lz st_lazy");
    ck(cudaMalloc(&d_qg, step_qg_n * sizeof(float)), "lz qg");
    ck(cudaMalloc(&d_ba, step_ba_n * sizeof(float)), "lz ba");
    ck(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "lz cw");
    ck(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "lz dt");
    ck(cudaMalloc(&d_a, h_a.size() * sizeof(float)), "lz a");
    ck(cudaMalloc(&d_onorm, h_onorm.size() * sizeof(float)), "lz onorm");
    ck(cudaMalloc(&d_out_ref, static_cast<size_t>(n_layers) * out_n * sizeof(float)), "lz out_ref");
    ck(cudaMalloc(&d_out_lazy, static_cast<size_t>(n_layers) * out_n * sizeof(float)), "lz out_lazy");
    ck(cudaMalloc(&d_ro_ref, stride_f * sizeof(float)), "lz ro_ref");
    ck(cudaMalloc(&d_ro_lazy, 2u * stride_f * sizeof(float)), "lz ro_lazy");
    ck(cudaMalloc(&d_mref, sizeof(Q4StepIndirectMeta)), "lz mref");
    ck(cudaMalloc(&d_mlazy, sizeof(Q4StepIndirectMeta)), "lz mlazy");
    ck(cudaMalloc(&d_lref, static_cast<size_t>(n_layers) * sizeof(Q4BatchGdnRoLayer)), "lz lref");
    ck(cudaMalloc(&d_llazy0, static_cast<size_t>(n_layers) * sizeof(Q4BatchGdnRoLayer)), "lz llazy0");
    ck(cudaMalloc(&d_llazy1, static_cast<size_t>(n_layers) * sizeof(Q4BatchGdnRoLayer)), "lz llazy1");

    ck(cudaMemcpyAsync(d_st_ref, h_st0.data(), st_bytes, cudaMemcpyHostToDevice, st), "lz h2d sr");
    ck(cudaMemcpyAsync(d_st_lazy, h_st0.data(), st_bytes, cudaMemcpyHostToDevice, st), "lz h2d sl");
    ck(cudaMemcpyAsync(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d cw");
    ck(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d dt");
    ck(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d a");
    ck(cudaMemcpyAsync(d_onorm, h_onorm.data(), h_onorm.size() * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d on");

    std::vector<Q4BatchGdnRoLayer> hl_ref(n_layers), hl_lz0(n_layers), hl_lz1(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        const size_t base_off = static_cast<size_t>(l) * layer_n;
        float* r0 = d_ro_ref + static_cast<size_t>(l) * per_layer_f;
        float* z0 = d_ro_lazy + static_cast<size_t>(l) * per_layer_f;
        hl_ref[l] = {base_off, base_off + past_n, r0, r0 + raw_f, r0 + raw_f + qkv_f, r0 + raw_f + qkv_f + ab_f};
        hl_lz0[l] = {base_off, base_off + past_n, z0, z0 + raw_f, z0 + raw_f + qkv_f, z0 + raw_f + qkv_f + ab_f};
        hl_lz1[l] = {base_off, base_off + past_n, z0 + stride_f, z0 + raw_f + stride_f,
                     z0 + raw_f + qkv_f + stride_f, z0 + raw_f + qkv_f + ab_f + stride_f};
    }
    ck(cudaMemcpyAsync(d_lref, hl_ref.data(), hl_ref.size() * sizeof(Q4BatchGdnRoLayer), cudaMemcpyHostToDevice, st), "lz h2d lref");
    ck(cudaMemcpyAsync(d_llazy0, hl_lz0.data(), hl_lz0.size() * sizeof(Q4BatchGdnRoLayer), cudaMemcpyHostToDevice, st), "lz h2d lz0");
    ck(cudaMemcpyAsync(d_llazy1, hl_lz1.data(), hl_lz1.size() * sizeof(Q4BatchGdnRoLayer), cudaMemcpyHostToDevice, st), "lz h2d lz1");

    cuda_gdn_ro_wide_override(1);
    const int bucket = cuda_gdn_ro_wide_segs_bucket(n_segs, total_rows);

    // Capture ONE CUDA Graph for the lazy-commit RO step and replay it across step 0 (slot 0),
    // step 1 (prev=0 -> cur=1), and step 2 (prev=1 -> cur=0)!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "lz cap begin");
    for (int l = 0; l < n_layers; ++l) {
        q4_gdn_decode_fused_seqs_ro_indirect(
            d_qg + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * qg_stride,
            d_ba + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * (2 * v_heads),
            d_cw + static_cast<size_t>(l) * conv_dim * 4u, d_mlazy,
            static_cast<ptrdiff_t>(hl_lz0[l].past_off), static_cast<ptrdiff_t>(hl_lz0[l].state_off),
            hl_lz0[l].raw_qkv, hl_lz0[l].qkv, hl_lz0[l].alpha, hl_lz0[l].beta,
            d_dt + static_cast<size_t>(l) * v_heads, d_a + static_cast<size_t>(l) * v_heads,
            d_onorm + static_cast<size_t>(l) * s_dim,
            d_out_lazy + static_cast<size_t>(l) * out_n, nullptr,
            s_dim, v_heads, k_heads, total_rows, eps, st, false, bucket, stride_f);
    }
    ck(cudaStreamEndCapture(st, &graph), "lz cap end");
    ck(cudaGraphInstantiate(&exec, graph, 0), "lz cap inst");

    for (int step = 0; step < n_steps; ++step) {
        ck(cudaMemcpyAsync(d_qg, h_qg[step].data(), step_qg_n * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d qg");
        ck(cudaMemcpyAsync(d_ba, h_ba[step].data(), step_ba_n * sizeof(float), cudaMemcpyHostToDevice, st), "lz h2d ba");

        Q4StepIndirectMeta mref{}, mlazy{};
        mref.n_gdn_segs = n_segs;
        mlazy.n_gdn_segs = n_segs;
        const uint8_t cur_slot = static_cast<uint8_t>(step & 1);
        const uint8_t prev_slot = static_cast<uint8_t>((step - 1) & 1);
        mlazy.gdn_ro_slot = cur_slot;
        mlazy.gdn_prev_ro_slot = (step > 0) ? prev_slot : 0u;
        for (int s = 0; s < n_segs; ++s) {
            mref.gdn_first[s] = mlazy.gdn_first[s] = static_cast<uint16_t>(s * m_ro);
            mref.gdn_rows[s] = mlazy.gdn_rows[s] = m_ro;
            mref.gdn_state_base[s] = d_st_ref + static_cast<size_t>(s) * seq_n;
            mlazy.gdn_state_base[s] = d_st_lazy + static_cast<size_t>(s) * seq_n;
            if (step > 0) {
                mlazy.gdn_prev_first[s] = static_cast<uint16_t>(s * m_ro);
                mlazy.gdn_prev_keep[s] = static_cast<uint8_t>(keeps[step - 1][s]);
            }
        }
        ck(cudaMemcpyAsync(d_mref, &mref, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "lz h2d mref");
        ck(cudaMemcpyAsync(d_mlazy, &mlazy, sizeof(Q4StepIndirectMeta), cudaMemcpyHostToDevice, st), "lz h2d mlazy");

        // Reference: standard wide RO (no lazy) -> full commit (do_state=true, do_conv=true).
        for (int l = 0; l < n_layers; ++l) {
            q4_gdn_decode_fused_seqs_ro_indirect(
                d_qg + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * qg_stride,
                d_ba + static_cast<size_t>(l) * static_cast<size_t>(total_rows) * (2 * v_heads),
                d_cw + static_cast<size_t>(l) * conv_dim * 4u, d_mref,
                static_cast<ptrdiff_t>(hl_ref[l].past_off), static_cast<ptrdiff_t>(hl_ref[l].state_off),
                hl_ref[l].raw_qkv, hl_ref[l].qkv, hl_ref[l].alpha, hl_ref[l].beta,
                d_dt + static_cast<size_t>(l) * v_heads, d_a + static_cast<size_t>(l) * v_heads,
                d_onorm + static_cast<size_t>(l) * s_dim,
                d_out_ref + static_cast<size_t>(l) * out_n, nullptr,
                s_dim, v_heads, k_heads, total_rows, eps, st, false, bucket, 0u);
        }

        // Candidate P6: replay the ONE captured ping-pong lazy-commit graph!
        ck(cudaGraphLaunch(exec, st), "lz graph launch");

        // Verify 0-ULP bit-exact output parity on step `step` across all layers!
        std::vector<float> oref(static_cast<size_t>(n_layers) * out_n), olz(static_cast<size_t>(n_layers) * out_n);
        ck(cudaMemcpyAsync(oref.data(), d_out_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "lz d2h oref");
        ck(cudaMemcpyAsync(olz.data(), d_out_lazy, olz.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "lz d2h olz");
        ck(cudaStreamSynchronize(st), "lz sync step");
        CHECK(std::memcmp(oref.data(), olz.data(), oref.size() * sizeof(float)) == 0);

        // Commit step `step`:
        // - Ref: full commit (do_state=true, do_conv=true).
        // - Lazy: conv_only (do_state=false, do_conv=true) on cur_slot; after final step, also flush state_only!
        Q4BatchCommitSegs cref{}, clazy{};
        for (int s = 0; s < n_segs; ++s) {
            cref.first[s] = clazy.first[s] = s * m_ro;
            cref.keep[s] = clazy.keep[s] = keeps[step][s];
            cref.state_base[s] = d_st_ref + static_cast<size_t>(s) * seq_n;
            clazy.state_base[s] = d_st_lazy + static_cast<size_t>(s) * seq_n;
        }
        cref.n_segs = clazy.n_segs = n_segs;
        q4_gdn_commit_segs_all_layers(d_lref, n_layers, cref, s_dim, v_heads, k_heads, st, false, true, true);
        const Q4BatchGdnRoLayer* d_lz_cur = cur_slot ? d_llazy1 : d_llazy0;
        q4_gdn_commit_segs_all_layers(d_lz_cur, n_layers, clazy, s_dim, v_heads, k_heads, st, false, false, true);
        if (step == n_steps - 1) {
            // Eager state_only flush (same path as flush_pending_lazy_gdn_commit()).
            q4_gdn_commit_segs_all_layers(d_lz_cur, n_layers, clazy, s_dim, v_heads, k_heads, st, false, true, false);
        }
    }

    // Verify 0-ULP bit-exact parity across the ENTIRE final committed state (past + S)!
    std::vector<float> sref(st_floats), slz(st_floats);
    ck(cudaMemcpyAsync(sref.data(), d_st_ref, st_bytes, cudaMemcpyDeviceToHost, st), "lz d2h sref");
    ck(cudaMemcpyAsync(slz.data(), d_st_lazy, st_bytes, cudaMemcpyDeviceToHost, st), "lz d2h slz");
    ck(cudaStreamSynchronize(st), "lz sync final");
    CHECK(std::memcmp(sref.data(), slz.data(), st_bytes) == 0);
    std::printf("[gdn_lazy_commit] 3-step ping-pong (1 graph, 0-ULP FP32): bit_exact=%d\n",
                std::memcmp(sref.data(), slz.data(), st_bytes) == 0 ? 1 : 0);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaFree(d_st_ref);
    cudaFree(d_st_lazy);
    cudaFree(d_qg);
    cudaFree(d_ba);
    cudaFree(d_cw);
    cudaFree(d_dt);
    cudaFree(d_a);
    cudaFree(d_onorm);
    cudaFree(d_out_ref);
    cudaFree(d_out_lazy);
    cudaFree(d_ro_ref);
    cudaFree(d_ro_lazy);
    cudaFree(d_mref);
    cudaFree(d_mlazy);
    cudaFree(d_lref);
    cudaFree(d_llazy0);
    cudaFree(d_llazy1);
}

}  // namespace

int main() {
    test_policy_and_buckets();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("poly_gdn_ro_wide_test: no CUDA device (host checks %d/%d PASS, GPU skipped)\n",
                    g_checks - g_failed, g_checks);
        return g_failed ? 1 : 77;
    }

    if (std::getenv("STRATA_POLY_CUDA_GDN_RO_WIDE") == nullptr) {
        CHECK(!strata::poly::cuda_gdn_ro_wide_enabled());
    }
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
    strata::poly::cuda_gdn_ro_wide_override(-1);
    CHECK(!strata::poly::cuda_gdn_ro_wide_enabled());
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(424242u);

    // 1. Small mixed segments + zero-keep + partial-keep + graph replay.
    run_ro_and_commit_parity(2, {1, 2, 3, 4}, {1, 0, 2, 4}, rng, st, true);
    // 2. C=16, M=3 (R=48) and C=16, M=4 (R=64) with graph replay.
    run_ro_and_commit_parity(2, std::vector<int>(16, 3), {1, 2, 3, 0, 1, 3, 2, 1, 3, 2, 1, 3, 0, 2, 3, 1}, rng, st, true);
    run_ro_and_commit_parity(2, std::vector<int>(16, 4), std::vector<int>(16, 3), rng, st, false);
    // 3. C=48, M=3 (R=144) and C=64, M=3 (R=192) and C=64, M=4 (R=256) spanning >32 commit chunks!
    run_ro_and_commit_parity(2, std::vector<int>(48, 3), std::vector<int>(48, 2), rng, st, true);
    run_ro_and_commit_parity(1, std::vector<int>(64, 3), std::vector<int>(64, 2), rng, st, false);
    run_ro_and_commit_parity(1, std::vector<int>(64, 4), std::vector<int>(64, 3), rng, st, false);

    // 4. Bucketed max_segs parity on PLE RO indirect + draft_h scatter indirect.
    test_ple_and_scatter_max_segs(st);

    // 5. Misaligned pointer fallback safety (both host-launcher and device-side scalar fallbacks).
    test_misaligned_fallbacks(rng, st);

    // 6. P6: 0-ULP bit-exact ping-pong lazy GDN commit + conv_only/state_only split + 1-graph replay.
    test_lazy_commit_pingpong_zero_ulp(rng, st);

    strata::poly::cuda_gdn_ro_wide_override(-1);
    cudaStreamDestroy(st);

    if (g_failed != 0) {
        std::fprintf(stderr, "poly_gdn_ro_wide_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_gdn_ro_wide_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
