// src/poly/qwen4_lm_head_sm120_test.cu - 0-ULP exact argmax parity for opt-in
// STRATA_POLY_LM_HEAD_SM120=1 4-bit bit-plane LM head (Q8_0, Q4_K, Q5_K, Q6_K) against native_mmvq + likeliest_rows.
//
// Usage:
//   poly_qwen4_lm_head_sm120_test          (parity + CUDA Graph replay; exit 0 pass, 77 skip on <sm_80 / no GPU)
#include "qwen4_lm_head_sm120.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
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

using namespace strata::poly;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

size_t row_bytes_for_type(int ggml_type, int n_in) {
    switch (ggml_type) {
        case 8:  return (size_t) (n_in / 32) * 34u;
        case 12: return (size_t) (n_in / 256) * 144u;
        case 13: return (size_t) (n_in / 256) * 176u;
        case 14: return (size_t) (n_in / 256) * 210u;
        default: return 0;
    }
}

const char* type_name(int ggml_type) {
    switch (ggml_type) {
        case 8:  return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        default: return "?";
    }
}

// Fill realistic random valid GGUF blocks for Q8_0 / Q4_K / Q5_K / Q6_K (all finite FP16 scales, realistic magnitudes).
void fill_random_weights(int ggml_type, int n_in, int n_out, std::vector<uint8_t>& out, std::mt19937& rng) {
    const size_t rb = row_bytes_for_type(ggml_type, n_in);
    out.assign((size_t) n_out * rb, 0);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sbyte_d(-120, 120);
    std::uniform_int_distribution<int> sc_d(-32, 32);
    std::uniform_real_distribution<float> scale_d(0.0005f, 0.015f);

    if (ggml_type == 8) {
        const int nb32 = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb32; ++b) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) b * 34u;
                const uint16_t d = f32_to_f16_bits(scale_d(rng));
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) sbyte_d(rng);
            }
        }
    } else if (ggml_type == 12 || ggml_type == 13) {
        const int nsb = n_in / 256;
        const size_t bbytes = (ggml_type == 13) ? 176u : 144u;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) sb * bbytes;
                const uint16_t d = f32_to_f16_bits(scale_d(rng));
                const uint16_t m = f32_to_f16_bits(scale_d(rng));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &m, 2);
                for (size_t k = 4; k < bbytes; ++k) blk[k] = (uint8_t) byte_d(rng);
            }
        }
    } else if (ggml_type == 14) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = out.data() + (size_t) r * rb + (size_t) sb * 210u;
                for (int k = 0; k < 192; ++k) blk[k] = (uint8_t) byte_d(rng);
                for (int k = 0; k < 16; ++k) blk[192 + k] = (uint8_t) (int8_t) sc_d(rng);
                const uint16_t d = f32_to_f16_bits(scale_d(rng) * 0.25f);
                std::memcpy(blk + 208, &d, 2);
            }
        }
    }
}

void ref_mmvq_chunked(int ggml_type, const void* d_w, const void* d_xq, float* d_logits, int n_in, int n_out, int T,
                      cudaStream_t st) {
    const size_t xq_stride = strata::kernels::native_q8_1_bytes(n_in);
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        strata::kernels::native_mmvq(ggml_type, d_w,
                                     static_cast<const uint8_t*>(d_xq) + (size_t) t0 * xq_stride,
                                     d_logits + (size_t) t0 * (size_t) n_out, n_in, n_out, tc, st);
    }
}

void run_parity_case(int ggml_type, int n_in, int n_out, cudaStream_t st, std::mt19937& rng, bool test_graph) {
    std::vector<uint8_t> h_w;
    fill_random_weights(ggml_type, n_in, n_out, h_w, rng);

    // Duplicate one winning-candidate row verbatim at a higher index to verify lowest-index tie-breaking too.
    const size_t rb = row_bytes_for_type(ggml_type, n_in);
    if (n_out > 73) {
        std::memcpy(h_w.data() + (size_t) 73 * rb, h_w.data() + (size_t) 17 * rb, rb);
    }

    void* d_w = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "malloc d_w");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "h2d d_w");

    const size_t est = q4_lm_head_sm120_estimate_bytes(ggml_type, n_in, n_out);
    Q4BitplaneHead* head = q4_lm_head_sm120_create(ggml_type, d_w, n_in, n_out);
    if (!head) {
        std::fprintf(stderr, "FAIL: q4_lm_head_sm120_create returned nullptr for %s %dx%d\n",
                     type_name(ggml_type), n_out, n_in);
        std::exit(1);
    }
    if (q4_lm_head_sm120_bytes(head) != est) {
        std::fprintf(stderr, "FAIL: estimate_bytes=%zu != actual=%zu for %s %dx%d\n",
                     est, q4_lm_head_sm120_bytes(head), type_name(ggml_type), n_out, n_in);
        std::exit(1);
    }

#if defined(STRATA_USE_HIP)
    constexpr int kMaxT = 64;
#else
    constexpr int kMaxT = 16;
#endif
    const size_t xq_bytes = (size_t) kMaxT * strata::kernels::native_q8_1_bytes(n_in);
    float* d_x = nullptr;
    void* d_xq = nullptr;
    float* d_logits = nullptr;
    Likeliest* d_ref_picks = nullptr;
    Likeliest* d_bp_picks = nullptr;
    int32_t* d_bp_toks = nullptr;
    ck(cudaMalloc(&d_x, (size_t) kMaxT * (size_t) n_in * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc d_xq");
    ck(cudaMalloc(&d_logits, (size_t) kMaxT * (size_t) n_out * sizeof(float)), "malloc d_logits");
    ck(cudaMalloc(&d_ref_picks, kMaxT * sizeof(Likeliest)), "malloc d_ref_picks");
    ck(cudaMalloc(&d_bp_picks, kMaxT * sizeof(Likeliest)), "malloc d_bp_picks");
    ck(cudaMalloc(&d_bp_toks, kMaxT * sizeof(int32_t)), "malloc d_bp_toks");

    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::vector<float> h_x((size_t) kMaxT * (size_t) n_in);
    for (float& v : h_x) v = xdist(rng);
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d d_x");

#if defined(STRATA_USE_HIP)
    const int Ts[] = {1, 4, 8, 16, 24, 32, 48, 64};
#else
    const int Ts[] = {1, 4, 8, 16};
#endif
    for (int T : Ts) {
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * T, 1, st);
        ref_mmvq_chunked(ggml_type, d_w, d_xq, d_logits, n_in, n_out, T, st);
        ck(cudaGetLastError(), "native_mmvq");
        likeliest_rows(d_logits, n_out, T, d_ref_picks, st);

        if (!q4_lm_head_sm120_argmax(head, d_xq, T, d_bp_toks, st) ||
            !q4_lm_head_sm120_pick_likeliest(head, d_xq, T, d_bp_picks, st)) {
            std::fprintf(stderr, "FAIL: bitplane launch failed for %s %dx%d T=%d\n",
                         type_name(ggml_type), n_out, n_in, T);
            std::exit(1);
        }

        std::vector<Likeliest> h_ref(T), h_bp(T);
        std::vector<int32_t> h_tok(T);
        std::vector<float> h_lg((size_t) T * (size_t) n_out);
        ck(cudaMemcpyAsync(h_ref.data(), d_ref_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "d2h ref");
        ck(cudaMemcpyAsync(h_bp.data(), d_bp_picks, (size_t) T * sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "d2h bp");
        ck(cudaMemcpyAsync(h_tok.data(), d_bp_toks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, st), "d2h tok");
        ck(cudaMemcpyAsync(h_lg.data(), d_logits, h_lg.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h lg");
        ck(cudaStreamSynchronize(st), "sync parity");

        for (int t = 0; t < T; ++t) {
            if (h_tok[t] != h_bp[t].token || h_bp[t].prob != 1.0f) {
                std::fprintf(stderr, "FAIL: argmax vs pick_likeliest mismatch for %s %dx%d T=%d t=%d: tok=%d pick=%d prob=%.3f\n",
                             type_name(ggml_type), n_out, n_in, T, t, h_tok[t], h_bp[t].token, h_bp[t].prob);
                std::exit(1);
            }
            if (h_bp[t].token != h_ref[t].token) {
                const float l_ref = h_lg[(size_t) t * n_out + h_ref[t].token];
                const float l_bp = h_lg[(size_t) t * n_out + h_bp[t].token];
                std::fprintf(stderr, "FAIL: %s %dx%d T=%d t=%d ref=%d (%.7f) != bp=%d (%.7f), diff=%.3e\n",
                             type_name(ggml_type), n_out, n_in, T, t,
                             h_ref[t].token, l_ref, h_bp[t].token, l_bp, std::fabs(l_ref - l_bp));
                std::exit(1);
            }
        }
    }

    if (test_graph) {
        // Verify CUDA Graph capture + replay produces identical argmax as eager run (Engine::eval tail_picks_ path).
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        ck(cudaStreamSynchronize(st), "pre-graph sync");
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
#if defined(STRATA_USE_HIP)
        ck(cudaStreamBeginCapture(st, hipStreamCaptureModeGlobal), "begin capture");
#else
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin capture");
#endif
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        if (!q4_lm_head_sm120_pick_likeliest(head, d_xq, 1, d_bp_picks, st)) {
            std::fprintf(stderr, "FAIL: bitplane graph capture returned false\n");
            std::exit(1);
        }
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate graph");
        ck(cudaGraphDestroy(g), "destroy graph");

        // Re-seed with fresh vector and replay captured graph
        for (int i = 0; i < n_in; ++i) h_x[i] = xdist(rng);
        ck(cudaMemcpyAsync(d_x, h_x.data(), (size_t) n_in * sizeof(float), cudaMemcpyHostToDevice, st), "graph h2d x");
        ck(cudaGraphLaunch(ge, st), "graph launch");
        Likeliest got{};
        ck(cudaMemcpyAsync(&got, d_bp_picks, sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "graph d2h");
        // Reference
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in, 1, st);
        strata::kernels::native_mmvq(ggml_type, d_w, d_xq, d_logits, n_in, n_out, 1, st);
        likeliest_rows(d_logits, n_out, 1, d_ref_picks, st);
        Likeliest ref{};
        ck(cudaMemcpyAsync(&ref, d_ref_picks, sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "graph ref d2h");
        ck(cudaStreamSynchronize(st), "graph sync");
        ck(cudaGraphExecDestroy(ge), "destroy graph exec");
        if (got.token != ref.token) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay mismatch for %s: got=%d ref=%d\n",
                         type_name(ggml_type), got.token, ref.token);
            std::exit(1);
        }
    }

    q4_lm_head_sm120_destroy(head);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_logits); cudaFree(d_ref_picks); cudaFree(d_bp_picks); cudaFree(d_bp_toks);
    std::printf("PASS bitplane_lm_head %s %dx%d (T=1,4,8,16%s, exact 0-ULP argmax)\n",
                type_name(ggml_type), n_out, n_in, test_graph ? " + CUDA Graph" : "");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    if (!q4_lm_head_sm120_supported()) {
        std::printf("SKIP poly_qwen4_lm_head_sm120_test: device < sm_80\n");
        return 77;
    }

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(20261207);

    const int types[] = {8, 12, 13, 14};
    for (int t : types) {
        run_parity_case(t, 2048, 4096, st, rng, /*test_graph=*/(t == 14 || t == 8));
        run_parity_case(t, 2048, 1003, st, rng, /*test_graph=*/false);   // non-multiple of 64 (n_tiles % 4 != 0)
    }

    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("ALL poly_qwen4_lm_head_sm120_test checks PASSED\n");
    return 0;
}
