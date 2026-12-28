// src/poly/dense_q8_requant_test.cu - GPU unit, accuracy, edge-case & microbench suite for DenseTc q8_requant:
//   On-the-fly quantized dense weight -> q8_planes INT8 Tensor Core prefill GEMM
//   (STRATA_POLY_DENSE_Q8_REQUANT=1, Q4_K(12), Q5_K(13), Q6_K(14), IQ4_XS(23)).
#include "dense_q8_requant.hpp"
#include "dense_tc.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;
namespace q8 = strata::poly::prefill_q8;
namespace req = strata::poly::dense_q8_requant;

namespace {

constexpr int kReqTypes[4] = {12, 13, 14, 23};

const char* type_name(int t) noexcept {
    switch (t) {
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        case 1002: return "q8_planes";
        default: return "UNKNOWN";
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void ck_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error (%s): %d\n", what, static_cast<int>(st));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

template <typename T>
T* d_alloc(size_t count) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

uint16_t f2h_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float h_bits_to_f(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

float randn(std::mt19937& rng, float sd = 1.0f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.7f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
}

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

std::vector<BlockQ8_0> make_q8_0(const std::vector<float>& wf, int64_t rows, int64_t cols) {
    const int64_t nb = cols / 32;
    std::vector<BlockQ8_0> out(static_cast<size_t>(rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const uint16_t dbits = f2h_bits(amax / 127.0f);
            const float d_eff = h_bits_to_f(dbits);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            BlockQ8_0 blk{};
            blk.d = dbits;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = static_cast<int8_t>(q);
            }
            out[static_cast<size_t>(r * nb + b)] = blk;
        }
    }
    return out;
}

std::vector<uint8_t> make_synth_blocks(int ggml_type, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t rb = req::row_bytes(ggml_type, cols);
    if (rb == 0) fail("make_synth_blocks: invalid type or cols");
    const int64_t nsb = cols >> 8;
    const size_t sb_bytes = rb / static_cast<size_t>(nsb);
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0u);
    auto rand_byte = [&]() -> uint8_t { return static_cast<uint8_t>(rng() & 0xffu); };
    auto put_u16 = [](uint8_t* p, uint16_t v) {
        p[0] = static_cast<uint8_t>(v & 0xffu);
        p[1] = static_cast<uint8_t>(v >> 8);
    };

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t sb = 0; sb < nsb; ++sb) {
            uint8_t* b = out.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * sb_bytes;
            // Leave ~1.5% of superblocks all-zero to cover zero-scale edge cases.
            if (((r * 131 + sb * 17) & 63) == 7) continue;

            if (ggml_type == 12) {  // Q4_K: 144 B
                const float d = 0.002f + 0.004f * static_cast<float>(u01(rng));
                const float dmin = d * (6.5f + 2.0f * static_cast<float>(u01(rng)));
                put_u16(b + 0, f2h_bits(d));
                put_u16(b + 2, f2h_bits(dmin));
                for (size_t i = 4; i < 144; ++i) b[i] = rand_byte();
            } else if (ggml_type == 13) {  // Q5_K: 176 B
                const float d = 0.001f + 0.002f * static_cast<float>(u01(rng));
                const float dmin = d * (14.5f + 2.0f * static_cast<float>(u01(rng)));
                put_u16(b + 0, f2h_bits(d));
                put_u16(b + 2, f2h_bits(dmin));
                for (size_t i = 4; i < 176; ++i) b[i] = rand_byte();
            } else if (ggml_type == 14) {  // Q6_K: 210 B
                for (size_t i = 0; i < 192; ++i) b[i] = rand_byte();
                for (size_t i = 0; i < 16; ++i) {
                    const int sc = static_cast<int>(rng() % 129u) - 64;
                    b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                }
                const float d = 0.0005f + 0.0015f * static_cast<float>(u01(rng));
                put_u16(b + 208, f2h_bits(d));
            } else if (ggml_type == 23) {  // IQ4_XS: 136 B
                const float d = 0.0004f + 0.0012f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 136; ++i) b[i] = rand_byte();
            }
        }
    }
    return out;
}

struct DiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double max_rel = 0.0;
    double cosine = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("compare_vec size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++s.nans;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::fabs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        const double ar = std::fabs(r);
        if (ar > s.max_ref) s.max_ref = ar;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    s.max_rel = s.max_ref > 0.0 ? (s.max_abs / s.max_ref) : s.max_abs;
    if (ng > 0.0 && nr > 0.0) s.cosine = dot / std::sqrt(ng * nr);
    return s;
}

// Reference FP32 GEMM: Y[n_tok, n_out] = scale * (X[n_tok, n_in] * dequant_f32(W)[n_out, n_in]^T), chunked over n_out.
void ref_gemm_f32_from_blocks(cublasHandle_t blas, int ggml_type, const void* d_w,
                              int n_in, int n_out, const float* d_x, int n_tok,
                              float scale, float* d_y_ref, cudaStream_t st) {
    const int chunk = std::min(n_out, 4096);
    float* d_wf = d_alloc<float>(static_cast<size_t>(chunk) * static_cast<size_t>(n_in));
    const float zero = 0.0f;
    for (int row0 = 0; row0 < n_out; row0 += chunk) {
        const int m = std::min(chunk, n_out - row0);
        strata::kernels::dequant_f32(ggml_type, d_w, row0, m, n_in, d_wf, st);
        ck_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                            m, n_tok, n_in,
                            &scale, d_wf, n_in,
                            d_x, n_in,
                            &zero, d_y_ref + row0, n_out),
                "cublasSgemm ref");
    }
    ck(cudaStreamSynchronize(st), "sync ref_gemm");
    cudaFree(d_wf);
}

void check_gemm_accuracy(const char* tag, int ggml_type, const std::vector<float>& got, const std::vector<float>& ref) {
    const DiffStats s = compare_vec(got, ref);
    const double rel_lim = (ggml_type == 12 || ggml_type == 13 || ggml_type == 14) ? 3e-2 : 2e-2;
    const double cos_lim = 0.9995;
    if (s.nans != 0 || s.max_rel > rel_lim || s.cosine < cos_lim) {
        std::fprintf(stderr,
                     "FAIL %s (%s): nans=%d max_rel=%.4e (lim=%.1e) cos=%.6f (lim=%.4f) max_abs=%.4e max_ref=%.4e\n",
                     tag, type_name(ggml_type), s.nans, s.max_rel, rel_lim, s.cosine, cos_lim, s.max_abs, s.max_ref);
        std::exit(1);
    }
}

// ============================================================================
// Test 1: Direct dequant_to_q8_planes accuracy, tail zeroing, row0 slice, NaN/Inf/overflow guards
// ============================================================================
void test_dequant_to_q8_planes_unit(std::mt19937& rng, cudaStream_t st) {
    if (req::supported_type(8) || req::supported_type(30) || req::supported_type(11))
        fail("supported_type returned true for unsupported type");
    if (req::row_bytes(12, 128) != 0 || req::row_bytes(14, 256) != 210 || req::row_bytes(23, 512) != 272)
        fail("row_bytes mismatch");

    for (int ty : kReqTypes) {
        if (!req::supported_type(ty)) fail("supported_type false for valid type");
        const int64_t total_rows = 300;
        const int64_t row0 = 37;
        const int64_t rows = 260;  // non-multiple of 128 -> sc_ld = 384, pad = 124
        const int64_t cols = 512;
        const int64_t nb = cols >> 5;
        const int64_t sc_ld = q8::scale_plane_ld(rows);

        const auto hw = make_synth_blocks(ty, total_rows, cols, rng);
        uint8_t* d_w = d_upload(hw);
        int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
        uint16_t* d_sc = d_alloc<uint16_t>(q8::scale_plane_bytes(rows, cols) / sizeof(uint16_t));
        float* d_ref = d_alloc<float>(static_cast<size_t>(rows * cols));

        // Poison scales buffer with 0x7e00 (NaN) to prove kernel zeros every tail slot [rows, sc_ld).
        ck(cudaMemsetAsync(d_sc, 0x7e, q8::scale_plane_bytes(rows, cols), st), "poison sc");
        req::dequant_to_q8_planes(ty, d_w, row0, rows, cols, d_codes, d_sc, st);
        strata::kernels::dequant_f32(ty, d_w, row0, rows, cols, d_ref, st);
        ck(cudaStreamSynchronize(st), "sync unit dequant");

        const auto h_codes = d_download(d_codes, static_cast<size_t>(rows * cols));
        const auto h_sc = d_download(d_sc, static_cast<size_t>(nb * sc_ld));
        const auto h_ref = d_download(d_ref, static_cast<size_t>(rows * cols));

        // Check tail padding is strictly zero.
        for (int64_t gi = 0; gi < nb; ++gi) {
            for (int64_t r = rows; r < sc_ld; ++r) {
                if (h_sc[static_cast<size_t>(gi * sc_ld + r)] != 0u) {
                    std::fprintf(stderr, "FAIL tail zero (%s): gi=%lld r=%lld val=0x%04x\n",
                                 type_name(ty), (long long) gi, (long long) r, h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                    std::exit(1);
                }
            }
        }

        // Reconstruct and compare against dequant_f32.
        std::vector<float> h_got(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t gi = 0; gi < nb; ++gi) {
                const float d = h_bits_to_f(h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                if (!std::isfinite(d)) fail("non-finite scale in dequant_to_q8_planes");
                for (int j = 0; j < 32; ++j) {
                    const size_t idx = static_cast<size_t>(r * cols + gi * 32 + j);
                    h_got[idx] = d * static_cast<float>(h_codes[idx]);
                }
            }
        }
        const DiffStats s = compare_vec(h_got, h_ref);
        const double rel_lim = (ty == 23) ? 2e-3 : 1.5e-2;
        if (s.nans != 0 || s.max_rel > rel_lim || s.cosine < 0.9998) {
            std::fprintf(stderr, "FAIL unit dequant (%s): nans=%d rel=%.4e cos=%.6f\n",
                         type_name(ty), s.nans, s.max_rel, s.cosine);
            std::exit(1);
        }

        // 2-byte-only aligned input (blocks + 2, forces aligned4 == false): must match 4-byte aligned output bit-for-bit.
        uint8_t* d_w_off = d_alloc<uint8_t>(hw.size() + 4);
        ck(cudaMemcpy(d_w_off + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D blocks+2");
        int8_t* d_codes2 = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
        uint16_t* d_sc2 = d_alloc<uint16_t>(q8::scale_plane_bytes(rows, cols) / sizeof(uint16_t));
        ck(cudaMemsetAsync(d_sc2, 0x7e, q8::scale_plane_bytes(rows, cols), st), "poison sc2");
        req::dequant_to_q8_planes(ty, d_w_off + 2, row0, rows, cols, d_codes2, d_sc2, st);
        ck(cudaStreamSynchronize(st), "sync unit dequant +2");
        const auto h_codes2 = d_download(d_codes2, static_cast<size_t>(rows * cols));
        const auto h_sc2 = d_download(d_sc2, static_cast<size_t>(nb * sc_ld));
        if (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) != 0 ||
            std::memcmp(h_sc.data(), h_sc2.data(), h_sc.size() * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "FAIL 2-byte aligned parity (%s): blocks+2 != blocks\n", type_name(ty));
            std::exit(1);
        }
        cudaFree(d_w_off);
        cudaFree(d_codes2);
        cudaFree(d_sc2);

        cudaFree(d_w);
        cudaFree(d_codes);
        cudaFree(d_sc);
        cudaFree(d_ref);

        // Edge / corrupted blocks: all-zero, NaN d, +Inf d, overflow d=65504.
        const int64_t ec = 1024;
        const size_t erb = req::row_bytes(ty, ec);
        const size_t sb_b = erb / 4;
        std::vector<uint8_t> h_edge(erb, 0u);
        auto set_d = [&](size_t sb_idx, uint16_t dbits) {
            uint8_t* b = h_edge.data() + sb_idx * sb_b;
            std::memset(b, 0x5a, sb_b);
            if (ty == 14) {
                b[208] = static_cast<uint8_t>(dbits & 0xffu);
                b[209] = static_cast<uint8_t>(dbits >> 8);
            } else {
                b[0] = static_cast<uint8_t>(dbits & 0xffu);
                b[1] = static_cast<uint8_t>(dbits >> 8);
                if (ty == 12 || ty == 13) {
                    b[2] = static_cast<uint8_t>(dbits & 0xffu);
                    b[3] = static_cast<uint8_t>(dbits >> 8);
                }
            }
        };
        set_d(1, 0x7e00u);  // NaN
        set_d(2, 0x7c00u);  // +Inf
        set_d(3, 0x7bffu);  // 65504 (max finite FP16 -> overflows when multiplied by sub-block scale)

        uint8_t* d_ew = d_upload(h_edge);
        int8_t* d_ec = d_alloc<int8_t>(static_cast<size_t>(ec));
        const size_t esc_n = q8::scale_plane_bytes(1, ec) / sizeof(uint16_t);
        uint16_t* d_esc = d_alloc<uint16_t>(esc_n);
        ck(cudaMemsetAsync(d_esc, 0xff, esc_n * sizeof(uint16_t), st), "poison edge sc");
        req::dequant_to_q8_planes(ty, d_ew, 0, 1, ec, d_ec, d_esc, st);
        ck(cudaStreamSynchronize(st), "sync edge");
        const auto h_esc = d_download(d_esc, esc_n);
        for (size_t i = 0; i < h_esc.size(); ++i) {
            if (!std::isfinite(h_bits_to_f(h_esc[i]))) {
                std::fprintf(stderr, "FAIL edge finite guard (%s): idx=%zu bits=0x%04x\n",
                             type_name(ty), i, h_esc[i]);
                std::exit(1);
            }
        }
        cudaFree(d_ew);
        cudaFree(d_ec);
        cudaFree(d_esc);
    }

    std::printf("[PASS] (1) dequant_to_q8_planes unit parity, 2B-aligned parity, row0 slice, tail zero & NaN/Inf/overflow guards\n");
}

// ============================================================================
// Test 2: DenseTc::mul across all 4 types & Qwen4 trunk shapes (including blas==nullptr)
// ============================================================================
void test_dense_tc_mul_shapes(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    struct Shape {
        const char* name;
        int n, n_out, n_in;
    };
    const Shape shapes[] = {
        {"hc_down_inject [160x 260x8192]", 160, 260, 8192},
        {"hc_up          [160x8192x 256]", 160, 8192, 256},
        {"qkv_gate       [256x8192x2048]", 256, 8192, 2048},
    };

    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    for (const auto& s : shapes) {
        const auto hx = make_randn(static_cast<size_t>(s.n) * s.n_in, rng, 0.7f);
        float* d_x = d_upload(hx);
        float* d_y = d_alloc<float>(static_cast<size_t>(s.n) * s.n_out);
        float* d_ref = d_alloc<float>(static_cast<size_t>(s.n) * s.n_out);

        for (int ty : kReqTypes) {
            const auto hw = make_synth_blocks(ty, s.n_out, s.n_in, rng);
            uint8_t* d_w = d_upload(hw);

            // Pass blas=nullptr to verify q8_requant runs without cuBLAS.
            if (!dtc.mul(nullptr, ty, d_w, s.n_in, s.n_out, d_x, d_y, s.n, st)) {
                std::fprintf(stderr, "FAIL DenseTc::mul returned false for %s (%s)\n", s.name, type_name(ty));
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync mul");
            ref_gemm_f32_from_blocks(blas, ty, d_w, s.n_in, s.n_out, d_x, s.n, 1.0f, d_ref, st);

            const auto h_got = d_download(d_y, static_cast<size_t>(s.n) * s.n_out);
            const auto h_ref = d_download(d_ref, static_cast<size_t>(s.n) * s.n_out);
            check_gemm_accuracy(s.name, ty, h_got, h_ref);

            cudaFree(d_w);
        }
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_ref);
    }
    dtc.release();
    DenseTc::q8_requant_override(-1);
    std::printf("[PASS] (2) DenseTc::mul across Q4_K/Q5_K/Q6_K/IQ4_XS (hc_down_inject/hc_up/qkv_gate)\n");
}

// ============================================================================
// Test 3: Multi-tile n_out exceeding tile cap (32 MiB) + non-multiple-of-128 tail tile
// ============================================================================
void test_multi_tile_exceeding_cap(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    // 16516 * 2048 = 33,824,768 B (~32.26 MiB) > 32 MiB (wide cap) and > 16 MiB (tight cap),
    // with non-multiple-of-128 remainder tile (132 rows) on both caps.
    const int n = 128, n_in = 2048, n_out = 16516;
    const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.6f);
    float* d_x = d_upload(hx);
    float* d_y = d_alloc<float>(static_cast<size_t>(n) * n_out);
    float* d_ref = d_alloc<float>(static_cast<size_t>(n) * n_out);

    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    for (int ty : {12, 14}) {  // Q4_K + Q6_K (tests 210B unaligned-4B non-zero row0 tile offsets)
        const auto hw = make_synth_blocks(ty, n_out, n_in, rng);
        uint8_t* d_w = d_upload(hw);
        if (!dtc.mul(nullptr, ty, d_w, n_in, n_out, d_x, d_y, n, st)) fail("multi-tile DenseTc::mul failed");
        ck(cudaStreamSynchronize(st), "sync multi-tile");
        ref_gemm_f32_from_blocks(blas, ty, d_w, n_in, n_out, d_x, n, 1.0f, d_ref, st);
        check_gemm_accuracy("multi_tile [128x16516x2048]", ty,
                            d_download(d_y, static_cast<size_t>(n) * n_out),
                            d_download(d_ref, static_cast<size_t>(n) * n_out));
        cudaFree(d_w);
    }
    dtc.release();
    DenseTc::q8_requant_override(-1);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ref);
    std::printf("[PASS] (3) Multi-tile n_out=16516 (>32 MiB cap, non-mult-128 tail, Q4_K & Q6_K)\n");
}

// ============================================================================
// Test 4: DenseTc::mul_pair - Case A (fused 2-seg & non-fused), Case B (mixed Q8-TC), Case C (mixed BF16)
// ============================================================================
void test_mul_pair_cases(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    DenseTc::q8_requant_override(1);
    DenseTc dtc;

    // Case A1: Fused 2-segment fast path ([512+512 x 2048] sh_gate/up), non-unit scale1/scale2.
    {
        const int n = 256, n_in = 2048, n_out1 = 512, n_out2 = 512;
        const float s1 = 0.75f, s2 = 1.25f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
        float* d_x = d_upload(hx);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        const int pairs[3][2] = {{13, 13}, {23, 23}, {12, 14}};
        for (const auto& pr : pairs) {
            const auto hw1 = make_synth_blocks(pr[0], n_out1, n_in, rng);
            const auto hw2 = make_synth_blocks(pr[1], n_out2, n_in, rng);
            uint8_t* d_w1 = d_upload(hw1);
            uint8_t* d_w2 = d_upload(hw2);
            if (!dtc.mul_pair(nullptr, pr[0], d_w1, s1, n_out1, pr[1], d_w2, s2, n_out2,
                              n_in, d_x, d_y1, d_y2, n, st)) {
                fail("Case A1 fused mul_pair returned false");
            }
            ck(cudaStreamSynchronize(st), "sync A1");
            ref_gemm_f32_from_blocks(blas, pr[0], d_w1, n_in, n_out1, d_x, n, s1, d_r1, st);
            ref_gemm_f32_from_blocks(blas, pr[1], d_w2, n_in, n_out2, d_x, n, s2, d_r2, st);
            check_gemm_accuracy("Case A1 fused w1", pr[0],
                                d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                d_download(d_r1, static_cast<size_t>(n) * n_out1));
            check_gemm_accuracy("Case A1 fused w2", pr[1],
                                d_download(d_y2, static_cast<size_t>(n) * n_out2),
                                d_download(d_r2, static_cast<size_t>(n) * n_out2));
            cudaFree(d_w1);
            cudaFree(d_w2);
        }
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }

    // Case A2: Non-fused multi-tile pair fallback ((10240+10240)*2048 = 40 MiB > 32 MiB cap) with non-unit scales.
    {
        const int n = 128, n_in = 2048, n_out1 = 10240, n_out2 = 10240;
        const float s1 = 0.6f, s2 = 1.4f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.6f);
        const auto hw1 = make_synth_blocks(13, n_out1, n_in, rng);
        const auto hw2 = make_synth_blocks(23, n_out2, n_in, rng);
        float* d_x = d_upload(hx);
        uint8_t* d_w1 = d_upload(hw1);
        uint8_t* d_w2 = d_upload(hw2);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        if (!dtc.mul_pair(nullptr, 13, d_w1, s1, n_out1, 23, d_w2, s2, n_out2,
                          n_in, d_x, d_y1, d_y2, n, st)) {
            fail("Case A2 non-fused mul_pair returned false");
        }
        ck(cudaStreamSynchronize(st), "sync A2");
        ref_gemm_f32_from_blocks(blas, 13, d_w1, n_in, n_out1, d_x, n, s1, d_r1, st);
        ref_gemm_f32_from_blocks(blas, 23, d_w2, n_in, n_out2, d_x, n, s2, d_r2, st);
        check_gemm_accuracy("Case A2 non-fused w1", 13,
                            d_download(d_y1, static_cast<size_t>(n) * n_out1),
                            d_download(d_r1, static_cast<size_t>(n) * n_out1));
        check_gemm_accuracy("Case A2 non-fused w2", 23,
                            d_download(d_y2, static_cast<size_t>(n) * n_out2),
                            d_download(d_r2, static_cast<size_t>(n) * n_out2));

        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }

    // Case B: Mixed Q8-TC pair (Q8_0 + Q5_K and q8_planes + IQ4_XS and reversed order), non-unit scales.
    {
        const int n = 160, n_in = 2048, n_out1 = 512, n_out2 = 260;
        const float s1 = 0.8f, s2 = 1.2f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
        const auto hq8 = make_q8_0(make_randn(static_cast<size_t>(n_out1) * n_in, rng, 0.5f), n_out1, n_in);
        const auto hreq = make_synth_blocks(13, n_out2, n_in, rng);
        float* d_x = d_upload(hx);
        BlockQ8_0* d_q8 = d_upload(hq8);
        uint8_t* d_q8p = d_alloc<uint8_t>(q8::q8_planes_bytes(n_out1, n_in));
        q8::repack_q8_0_to_planes(d_q8, n_out1, n_in, d_q8p, st);
        uint8_t* d_req = d_upload(hreq);

        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        ref_gemm_f32_from_blocks(blas, 8, d_q8, n_in, n_out1, d_x, n, s1, d_r1, st);
        ref_gemm_f32_from_blocks(blas, 13, d_req, n_in, n_out2, d_x, n, s2, d_r2, st);
        const auto h_r1 = d_download(d_r1, static_cast<size_t>(n) * n_out1);
        const auto h_r2 = d_download(d_r2, static_cast<size_t>(n) * n_out2);

        // Q8_0 + Q5_K
        if (!dtc.mul_pair(nullptr, 8, d_q8, s1, n_out1, 13, d_req, s2, n_out2,
                          n_in, d_x, d_y1, d_y2, n, st)) {
            fail("Case B (Q8_0 + Q5_K) mul_pair failed");
        }
        ck(cudaStreamSynchronize(st), "sync B1");
        check_gemm_accuracy("Case B Q8_0", 8, d_download(d_y1, static_cast<size_t>(n) * n_out1), h_r1);
        check_gemm_accuracy("Case B Q5_K", 13, d_download(d_y2, static_cast<size_t>(n) * n_out2), h_r2);

        // Reversed: Q5_K + q8_planes
        if (!dtc.mul_pair(nullptr, 13, d_req, s2, n_out2,
                          static_cast<int>(q8::kTypeQ8Planes), d_q8p, s1, n_out1,
                          n_in, d_x, d_y2, d_y1, n, st)) {
            fail("Case B (Q5_K + q8_planes) mul_pair failed");
        }
        ck(cudaStreamSynchronize(st), "sync B2");
        check_gemm_accuracy("Case B q8_planes", static_cast<int>(q8::kTypeQ8Planes),
                            d_download(d_y1, static_cast<size_t>(n) * n_out1), h_r1);
        check_gemm_accuracy("Case B Q5_K rev", 13, d_download(d_y2, static_cast<size_t>(n) * n_out2), h_r2);

        cudaFree(d_x);
        cudaFree(d_q8);
        cudaFree(d_q8p);
        cudaFree(d_req);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }

    // Case C: Mixed q8_requant + BF16 (wqkv_gate + beta_alpha pattern).
    {
        const int n = 160, n_in = 2048, n_out1 = 512, n_out2 = 64;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
        const auto hreq = make_synth_blocks(13, n_out1, n_in, rng);
        const auto hbf_f = make_randn(static_cast<size_t>(n_out2) * n_in, rng, 0.5f);
        std::vector<uint16_t> hbf(hbf_f.size());
        std::vector<float> hbf_q(hbf_f.size());
        for (size_t i = 0; i < hbf_f.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16_rn(hbf_f[i]);
            std::memcpy(&hbf[i], &b, 2);
            hbf_q[i] = __bfloat162float(b);
        }

        float* d_x = d_upload(hx);
        uint8_t* d_req = d_upload(hreq);
        uint16_t* d_bf = d_upload(hbf);
        float* d_bf_f = d_upload(hbf_q);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        // Non-unit scale on Case C must cleanly decline without modifying outputs.
        if (dtc.mul_pair(blas, 13, d_req, 0.5f, n_out1, 30, d_bf, 1.0f, n_out2,
                         n_in, d_x, d_y1, d_y2, n, st)) {
            fail("Case C with scale != 1.0 should return false");
        }
        if (!dtc.mul_pair(blas, 13, d_req, 1.0f, n_out1, 30, d_bf, 1.0f, n_out2,
                          n_in, d_x, d_y1, d_y2, n, st)) {
            fail("Case C (Q5_K + BF16) mul_pair failed");
        }
        ck(cudaStreamSynchronize(st), "sync C");
        ref_gemm_f32_from_blocks(blas, 13, d_req, n_in, n_out1, d_x, n, 1.0f, d_r1, st);
        const float one = 1.0f, zero = 0.0f;
        ck_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out2, n, n_in,
                            &one, d_bf_f, n_in, d_x, n_in, &zero, d_r2, n_out2),
                "Case C BF16 ref");
        ck(cudaStreamSynchronize(st), "sync C ref");
        check_gemm_accuracy("Case C Q5_K", 13,
                            d_download(d_y1, static_cast<size_t>(n) * n_out1),
                            d_download(d_r1, static_cast<size_t>(n) * n_out1));
        check_gemm_accuracy("Case C BF16", 30,
                            d_download(d_y2, static_cast<size_t>(n) * n_out2),
                            d_download(d_r2, static_cast<size_t>(n) * n_out2));

        cudaFree(d_x);
        cudaFree(d_req);
        cudaFree(d_bf);
        cudaFree(d_bf_f);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }

    dtc.release();
    DenseTc::q8_requant_override(-1);
    std::printf("[PASS] (4) DenseTc::mul_pair Cases A (fused & multi-tile), B (mixed Q8-TC), C (mixed BF16)\n");
}

// ============================================================================
// Test 5: Default-OFF opt-in toggle & Zero permanent Decode VRAM even when kept_ == true
// ============================================================================
void test_default_off_and_zero_decode_vram(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    DenseTc dtc_default;
    // Default-OFF check via override(0).
    DenseTc::q8_requant_override(0);
    for (int ty : kReqTypes) {
        if (dtc_default.supported(ty, 2048, 512, 256)) {
            std::fprintf(stderr, "FAIL: DenseTc::supported(%s) should be false when override=0\n", type_name(ty));
            std::exit(1);
        }
    }
    // ON check + boundary rejection.
    DenseTc::q8_requant_override(1);
    for (int ty : kReqTypes) {
        if (!dtc_default.supported(ty, 2048, 512, 256)) {
            std::fprintf(stderr, "FAIL: DenseTc::supported(%s) should be true when override=1\n", type_name(ty));
            std::exit(1);
        }
        if (dtc_default.supported(ty, 2048, 512, 16)) fail("should reject n < min_rows");
        if (dtc_default.supported(ty, 2048, 16, 256)) fail("should reject n_out < 32");
        if (dtc_default.supported(ty, 128, 512, 256)) fail("should reject n_in < 256");
    }

    // (5a) Zero permanent Decode VRAM when DenseTc(keep_scratch=true) only notes q8_requant types (kept_q8_act_bytes_ == 0):
    // both with kept_ == false (only Q4_K/Q5_K noted) and with kept_ == true (BF16 kept alongside Q4_K/Q5_K).
    const int n = 160, n_in = 2048, n_out = 512;
    const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
    const auto hw = make_synth_blocks(13, n_out, n_in, rng);
    float* d_x = d_upload(hx);
    uint8_t* d_w = d_upload(hw);
    float* d_y = d_alloc<float>(static_cast<size_t>(n) * n_out);

    for (bool with_bf16 : {false, true}) {
        DenseTc dtc_kept(true);
        if (with_bf16) dtc_kept.note(30, 2048, 256);
        dtc_kept.note(13, 8192, 260);
        dtc_kept.note(12, 2048, 8192);
        dtc_kept.reserve(256);
        if (dtc_kept.has_scratch() || dtc_kept.q8_act_bytes() != 0 || dtc_kept.q8_req_bytes() != 0)
            fail("reserve() must allocate 0 q8_act/q8_req bytes when only q8_requant types are noted");

        for (int round = 0; round < 2; ++round) {
            if (!dtc_kept.mul(nullptr, 13, d_w, n_in, n_out, d_x, d_y, n, st))
                fail("dtc_kept.mul failed");
            ck(cudaStreamSynchronize(st), "sync kept mul");
            if (!dtc_kept.has_scratch() || dtc_kept.q8_act_bytes() == 0 || dtc_kept.q8_req_bytes() == 0)
                fail("q8_act/q8_req scratch must be active after q8_requant mul");
            dtc_kept.release();
            if (dtc_kept.has_scratch() || dtc_kept.q8_act_bytes() != 0 || dtc_kept.q8_req_bytes() != 0)
                fail("release() must free both q8_req and temporary q8_act when kept_q8_act_bytes_ == 0");
        }
    }

    // (5b) Zero net Decode VRAM overhead when DenseTc(keep_scratch=true) reserves Q8_0 (n_in=2048) and
    // prefill temporarily grows q8_act_ for a wider Q6_K (n_in=8192) matrix.
    {
        const int n_wide = 256, k_wide = 8192, m_wide = 260;
        const auto hx_wide = make_randn(static_cast<size_t>(n_wide) * k_wide, rng, 0.7f);
        const auto hw_q6 = make_synth_blocks(14, m_wide, k_wide, rng);
        const auto hw_q8 = make_q8_0(make_randn(static_cast<size_t>(n_out) * n_in, rng, 0.5f), n_out, n_in);
        float* d_xw = d_upload(hx_wide);
        uint8_t* d_wq6 = d_upload(hw_q6);
        BlockQ8_0* d_wq8 = d_upload(hw_q8);
        float* d_yw = d_alloc<float>(static_cast<size_t>(n_wide) * m_wide);

        DenseTc dtc_mixed(true);
        dtc_mixed.note(8, n_in, n_out);      // native Q8_0 (2048) -> baseline reservation
        dtc_mixed.note(14, k_wide, m_wide);  // q8_requant Q6_K (8192) -> must NOT inflate reservation
        dtc_mixed.reserve(n_wide);
        const size_t base_act = q8::act_bytes(n_wide, n_in);
        if (dtc_mixed.has_scratch() || dtc_mixed.q8_act_bytes() != base_act || dtc_mixed.q8_req_bytes() != 0)
            fail("reserve() must keep only baseline Q8_0 (2048) q8_act_bytes");

        for (int round = 0; round < 2; ++round) {
            if (!dtc_mixed.mul(nullptr, 14, d_wq6, k_wide, m_wide, d_xw, d_yw, n_wide, st))
                fail("dtc_mixed.mul Q6_K (8192) failed");
            ck(cudaStreamSynchronize(st), "sync mixed Q6_K");
            if (!dtc_mixed.has_scratch() || dtc_mixed.q8_act_bytes() <= base_act || dtc_mixed.q8_req_bytes() == 0)
                fail("q8_act_ must grow during wide Q6_K prefill and report has_scratch()");

            dtc_mixed.release();
            if (dtc_mixed.has_scratch() || dtc_mixed.q8_req_bytes() != 0 || dtc_mixed.q8_act_bytes() > base_act)
                fail("release() must free q8_req and cap q8_act_bytes <= baseline kept_q8_act_bytes_");

            // Baseline Q8_0 (2048) prefill continues working cleanly with zero extra scratch.
            if (!dtc_mixed.mul(blas, 8, d_wq8, n_in, n_out, d_x, d_y, n, st))
                fail("dtc_mixed.mul Q8_0 (2048) after release failed");
            ck(cudaStreamSynchronize(st), "sync mixed Q8_0");
            if (dtc_mixed.has_scratch() || dtc_mixed.q8_act_bytes() > base_act)
                fail("Q8_0 (2048) after release should stay within baseline kept_q8_act_bytes_");
        }

        cudaFree(d_xw);
        cudaFree(d_wq6);
        cudaFree(d_wq8);
        cudaFree(d_yw);
    }

    DenseTc::q8_requant_override(-1);
    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);
    std::printf("[PASS] (5) Default-OFF toggle & 0-byte net Decode VRAM lifecycle (kept_ == true, Q4_K/Q6_K & Q8_0+Q6_K)\n");
}

// ============================================================================
// Test 6: Block-grouped G128/G256 dequant_to_q8_planes_grp, DenseTc mul/mul_pair & dynamic-cap 50 MiB pair
// ============================================================================
void test_block_grouped_g128_g256(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    // (6a) dequant_to_q8_planes_grp across G128 & G256 and all 4 quant types (row0 slice, tail zeroing, +2B align).
    for (int gsize : {128, 256}) {
        for (int ty : kReqTypes) {
            const int64_t total_rows = 300;
            const int64_t row0 = 37;
            const int64_t rows = 260;  // non-multiple of 128 -> sc_ld = 384
            const int64_t cols = 512;
            const int64_t ng = cols / gsize;
            const int64_t sc_ld = q8::scale_plane_ld(rows);

            const auto hw = make_synth_blocks(ty, total_rows, cols, rng);
            uint8_t* d_w = d_upload(hw);
            int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
            const size_t sc_bytes = q8::scale_plane_bytes_grp(rows, cols, gsize);
            uint16_t* d_sc = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
            float* d_ref = d_alloc<float>(static_cast<size_t>(rows * cols));

            ck(cudaMemsetAsync(d_sc, 0x7e, sc_bytes, st), "poison grp sc");
            req::dequant_to_q8_planes_grp(ty, d_w, row0, rows, cols, gsize, d_codes, d_sc, st);
            strata::kernels::dequant_f32(ty, d_w, row0, rows, cols, d_ref, st);
            ck(cudaStreamSynchronize(st), "sync grp dequant");

            const auto h_codes = d_download(d_codes, static_cast<size_t>(rows * cols));
            const auto h_sc = d_download(d_sc, static_cast<size_t>(ng * sc_ld));
            const auto h_ref = d_download(d_ref, static_cast<size_t>(rows * cols));

            for (int64_t gi = 0; gi < ng; ++gi) {
                for (int64_t r = rows; r < sc_ld; ++r) {
                    if (h_sc[static_cast<size_t>(gi * sc_ld + r)] != 0u) {
                        std::fprintf(stderr, "FAIL grp tail zero (G%d %s): gi=%lld r=%lld val=0x%04x\n",
                                     gsize, type_name(ty), (long long) gi, (long long) r,
                                     h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                        std::exit(1);
                    }
                }
            }

            std::vector<float> h_got(static_cast<size_t>(rows * cols));
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t gi = 0; gi < ng; ++gi) {
                    const float d = h_bits_to_f(h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                    if (!std::isfinite(d)) fail("non-finite scale in dequant_to_q8_planes_grp");
                    for (int j = 0; j < gsize; ++j) {
                        const size_t idx = static_cast<size_t>(r * cols + gi * gsize + j);
                        h_got[idx] = d * static_cast<float>(h_codes[idx]);
                    }
                }
            }
            const DiffStats s = compare_vec(h_got, h_ref);
            if (s.nans != 0 || s.max_rel > 2.5e-2 || s.cosine < 0.9995) {
                std::fprintf(stderr, "FAIL grp unit dequant (G%d %s): nans=%d rel=%.4e cos=%.6f\n",
                             gsize, type_name(ty), s.nans, s.max_rel, s.cosine);
                std::exit(1);
            }

            // 2-byte aligned offset parity.
            uint8_t* d_w_off = d_alloc<uint8_t>(hw.size() + 4);
            ck(cudaMemcpy(d_w_off + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D grp blocks+2");
            int8_t* d_codes2 = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
            uint16_t* d_sc2 = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
            ck(cudaMemsetAsync(d_sc2, 0x7e, sc_bytes, st), "poison grp sc2");
            req::dequant_to_q8_planes_grp(ty, d_w_off + 2, row0, rows, cols, gsize, d_codes2, d_sc2, st);
            ck(cudaStreamSynchronize(st), "sync grp dequant +2");
            const auto h_codes2 = d_download(d_codes2, static_cast<size_t>(rows * cols));
            const auto h_sc2 = d_download(d_sc2, static_cast<size_t>(ng * sc_ld));
            if (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) != 0 ||
                std::memcmp(h_sc.data(), h_sc2.data(), h_sc.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL grp 2-byte aligned parity (G%d %s)\n", gsize, type_name(ty));
                std::exit(1);
            }
            cudaFree(d_w_off);
            cudaFree(d_codes2);
            cudaFree(d_sc2);
            cudaFree(d_w);
            cudaFree(d_codes);
            cudaFree(d_sc);
            cudaFree(d_ref);
        }
    }

    // (6b) DenseTc G32/G128/G256 mul + mul_pair + >32 MiB fused pair + release() zero VRAM.
    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    for (int gsize : {32, 128, 256}) {
        q8::q8_prefill_grp_override(gsize);
        const int n = 133, n_in = 512, n_out1 = 260, n_out2 = 388;
        const float s1 = 0.8f, s2 = 1.25f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
        float* d_x = d_upload(hx);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        const auto hw1 = make_synth_blocks(12, n_out1, n_in, rng);
        const auto hw2 = make_synth_blocks(14, n_out2, n_in, rng);
        uint8_t* d_w1 = d_upload(hw1);
        uint8_t* d_w2 = d_upload(hw2);

        if (DenseTc::effective_q8_requant_grp(12, n_in, n) != gsize) fail("effective_q8_requant_grp mismatch");

        if (!dtc.mul(nullptr, 12, d_w1, n_in, n_out1, d_x, d_y1, n, st)) fail("DenseTc::mul grp failed");
        ck(cudaStreamSynchronize(st), "sync mul grp");
        ref_gemm_f32_from_blocks(blas, 12, d_w1, n_in, n_out1, d_x, n, 1.0f, d_r1, st);
        {
            const DiffStats s = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                            d_download(d_r1, static_cast<size_t>(n) * n_out1));
            if (s.nans != 0 || s.max_rel > 4.5e-2 || s.cosine < 0.9990) {
                std::fprintf(stderr, "FAIL DenseTc::mul G%d: rel=%.4e cos=%.6f\n", gsize, s.max_rel, s.cosine);
                std::exit(1);
            }
        }

        if (!dtc.mul_pair(nullptr, 12, d_w1, s1, n_out1, 14, d_w2, s2, n_out2,
                          n_in, d_x, d_y1, d_y2, n, st)) {
            fail("DenseTc::mul_pair grp failed");
        }
        ck(cudaStreamSynchronize(st), "sync mul_pair grp");
        ref_gemm_f32_from_blocks(blas, 12, d_w1, n_in, n_out1, d_x, n, s1, d_r1, st);
        ref_gemm_f32_from_blocks(blas, 14, d_w2, n_in, n_out2, d_x, n, s2, d_r2, st);
        {
            const DiffStats s_a = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                              d_download(d_r1, static_cast<size_t>(n) * n_out1));
            const DiffStats s_b = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2),
                                              d_download(d_r2, static_cast<size_t>(n) * n_out2));
            if (s_a.nans != 0 || s_a.max_rel > 4.5e-2 || s_a.cosine < 0.9990 ||
                s_b.nans != 0 || s_b.max_rel > 4.5e-2 || s_b.cosine < 0.9990) {
                std::fprintf(stderr, "FAIL DenseTc::mul_pair G%d: rel=(%.4e,%.4e) cos=(%.6f,%.6f)\n",
                             gsize, s_a.max_rel, s_b.max_rel, s_a.cosine, s_b.cosine);
                std::exit(1);
            }
        }

        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
        cudaFree(d_w1);
        cudaFree(d_w2);
    }

    // Verify dynamic cap handles > 32 MiB fused pair (e.g., 2 * 5120 * 5120 = 50 MiB) cleanly and release() frees 100%.
    {
        q8::q8_prefill_grp_override(256);
        const int n = 128, n_in = 5120, n_out1 = 5120, n_out2 = 5120;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.5f);
        const auto hw1 = make_synth_blocks(12, n_out1, n_in, rng);
        const auto hw2 = make_synth_blocks(12, n_out2, n_in, rng);
        float* d_x = d_upload(hx);
        uint8_t* d_w1 = d_upload(hw1);
        uint8_t* d_w2 = d_upload(hw2);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        if (!dtc.mul_pair(nullptr, 12, d_w1, 1.0f, n_out1, 12, d_w2, 1.0f, n_out2,
                          n_in, d_x, d_y1, d_y2, n, st)) {
            fail("dynamic-cap 50 MiB G256 mul_pair failed");
        }
        ck(cudaStreamSynchronize(st), "sync dyn cap 50M");
        ref_gemm_f32_from_blocks(blas, 12, d_w1, n_in, n_out1, d_x, n, 1.0f, d_r1, st);
        ref_gemm_f32_from_blocks(blas, 12, d_w2, n_in, n_out2, d_x, n, 1.0f, d_r2, st);
        const DiffStats s1 = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                         d_download(d_r1, static_cast<size_t>(n) * n_out1));
        const DiffStats s2 = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2),
                                         d_download(d_r2, static_cast<size_t>(n) * n_out2));
        if (s1.nans != 0 || s1.cosine < 0.9990 || s2.nans != 0 || s2.cosine < 0.9990) {
            std::fprintf(stderr, "FAIL dyn cap 50M G256: cos=(%.6f, %.6f)\n", s1.cosine, s2.cosine);
            std::exit(1);
        }
        dtc.release();
        if (dtc.has_scratch() || dtc.q8_req_bytes() != 0 || dtc.q8_act_bytes() != 0)
            fail("release() must free 100% of dynamic-cap q8_req_w_/q8_req_sc_/q8_act_");
        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }
    q8::q8_prefill_grp_override(-1);
    DenseTc::q8_requant_override(-1);
    std::printf("[PASS] (6) Block-grouped G128/G256 dequant_to_q8_planes_grp, DenseTc mul/mul_pair & dynamic-cap 50 MiB pair\n");
}

// ============================================================================
// Optional --bench: DenseTc q8_requant vs i8m_kernel (gemm_iq_i8_grouped)
// ============================================================================
void run_bench(std::mt19937& rng, cudaStream_t st) {
    struct BenchShape {
        const char* name;
        int m, n, k;
    };
    const BenchShape shapes[] = {
        {"[1024x2048x8192] wo/down", 1024, 2048, 8192},
        {"[1024x8192x2048] qkv_gate", 1024, 8192, 2048},
        {"[1024x 260x8192] hc_down ", 1024, 260, 8192},
    };

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    constexpr int WARM = 10, ITERS = 40;

    auto time_us = [&](auto fn) -> float {
        for (int i = 0; i < WARM; ++i) fn();
        ck(cudaEventRecord(e0, st), "rec0");
        for (int i = 0; i < ITERS; ++i) fn();
        ck(cudaEventRecord(e1, st), "rec1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return (ms * 1000.0f) / ITERS;
    };

    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    std::printf("\n--- DenseTc q8_requant Microbench vs i8m_kernel (us/call, incl. quantize) ---\n");
    for (const auto& s : shapes) {
        float* d_x = d_upload(make_randn(static_cast<size_t>(s.m) * s.k, rng, 0.7f));
        float* d_y = d_alloc<float>(static_cast<size_t>(s.m) * s.n);
        void* d_i8x = d_alloc<uint8_t>((static_cast<size_t>(s.m) * s.k * 5u) / 4u + 4096u);
        int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(s.n) * s.k);
        uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes(s.n, s.k) / sizeof(uint16_t));
        int32_t h_b[2] = {0, s.m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "bounds");

        for (int ty : kReqTypes) {
            const auto hw = make_synth_blocks(ty, s.n, s.k, rng);
            uint8_t* d_w = d_upload(hw);
            const size_t w_bytes = hw.size();

            float us_i8m = 0.0f;
            if (strata::kernels::gemm_iq_i8_takes(ty, s.k)) {
                us_i8m = time_us([&]() {
                    strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, s.k, s.m, s.k, d_i8x, st);
                    strata::kernels::gemm_iq_i8_grouped(ty, d_w, w_bytes, s.n, s.k, d_i8x, s.m, d_b, 1, s.m,
                                                        nullptr, d_y, s.n, st, nullptr, nullptr);
                });
            }
            const float us_dq = time_us([&]() {
                req::dequant_to_q8_planes(ty, d_w, 0, s.n, s.k, d_wc, d_ws, st);
            });
            const float us_req = time_us([&]() {
                if (!dtc.mul(nullptr, ty, d_w, s.k, s.n, d_x, d_y, s.m, st)) fail("bench mul failed");
            });

            const double ops = 2.0 * static_cast<double>(s.m) * s.n * s.k;
            const double tops_i8m = us_i8m > 0.0f ? (ops / (us_i8m * 1e6)) : 0.0;
            const double tops_req = ops / (us_req * 1e6);
            std::printf("  %s %-6s: i8m=%7.1f us (%5.1f TOP/s) | dq=%5.1f us | q8_req=%7.1f us (%5.1f TOP/s) | %.2fx\n",
                        s.name, type_name(ty), us_i8m, tops_i8m, us_dq, us_req, tops_req,
                        us_i8m > 0.0f ? (us_i8m / us_req) : 0.0f);
            cudaFree(d_w);
        }
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_i8x);
        cudaFree(d_wc);
        cudaFree(d_ws);
        cudaFree(d_b);
    }

    // Fused 2-segment sh_gate + sh_up pair bench.
    {
        const int m = 1024, n1 = 512, n2 = 512, k = 2048;
        float* d_x = d_upload(make_randn(static_cast<size_t>(m) * k, rng, 0.7f));
        float* d_y1 = d_alloc<float>(static_cast<size_t>(m) * n1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(m) * n2);
        void* d_i8x = d_alloc<uint8_t>((static_cast<size_t>(m) * k * 5u) / 4u + 4096u);
        int32_t h_b[2] = {0, m};
        int32_t* d_b = d_alloc<int32_t>(2);
        ck(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice), "pbounds");
        for (int ty : kReqTypes) {
            const auto hw1 = make_synth_blocks(ty, n1, k, rng);
            const auto hw2 = make_synth_blocks(ty, n2, k, rng);
            uint8_t* d_w1 = d_upload(hw1);
            uint8_t* d_w2 = d_upload(hw2);
            const float us_i8m2 = time_us([&]() {
                strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, k, m, k, d_i8x, st);
                strata::kernels::gemm_iq_i8_grouped(ty, d_w1, hw1.size(), n1, k, d_i8x, m, d_b, 1, m,
                                                    nullptr, d_y1, n1, st, nullptr, nullptr);
                strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, k, m, k, d_i8x, st);
                strata::kernels::gemm_iq_i8_grouped(ty, d_w2, hw2.size(), n2, k, d_i8x, m, d_b, 1, m,
                                                    nullptr, d_y2, n2, st, nullptr, nullptr);
            });
            const float us_pair = time_us([&]() {
                if (!dtc.mul_pair(nullptr, ty, d_w1, 1.0f, n1, ty, d_w2, 1.0f, n2, k, d_x, d_y1, d_y2, m, st))
                    fail("bench mul_pair failed");
            });
            std::printf("  [1024x(512+512)x2048] sh_pair %-6s: 2x_i8m=%7.1f us | fused_q8_req=%7.1f us | %.2fx\n",
                        type_name(ty), us_i8m2, us_pair, us_i8m2 / us_pair);
            cudaFree(d_w1);
            cudaFree(d_w2);
        }
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_i8x);
        cudaFree(d_b);
    }

    dtc.release();
    DenseTc::q8_requant_override(-1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("dense_q8_requant_test: no CUDA GPU (SKIP)\n");
        return 77;
    }
    if (!q8::q8_tc_device_supported()) {
        std::printf("dense_q8_requant_test: GPU < SM80 (SKIP)\n");
        return 77;
    }

    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    cublasHandle_t blas = nullptr;
    ck_blas(cublasCreate(&blas), "cublasCreate");
    ck_blas(cublasSetStream(blas, st), "cublasSetStream");

    std::mt19937 rng(20261224u);
    test_dequant_to_q8_planes_unit(rng, st);
    test_dense_tc_mul_shapes(blas, rng, st);
    test_multi_tile_exceeding_cap(blas, rng, st);
    test_mul_pair_cases(blas, rng, st);
    test_default_off_and_zero_decode_vram(blas, rng, st);
    test_block_grouped_g128_g256(blas, rng, st);
    if (do_bench) run_bench(rng, st);

    cublasDestroy(blas);
    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("dense_q8_requant_test: ALL PASS\n");
    return 0;
}
