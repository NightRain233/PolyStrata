// src/poly/dense_q8_requant_test.cu - GPU unit, accuracy & edge-case suite for DenseTc q8_requant:
//   On-the-fly quantized dense weight -> q8_planes INT8 Tensor Core prefill GEMM
//   (STRATA_POLY_DENSE_Q8_REQUANT=1, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ1_S/IQ3_S/IQ2_S/IQ4_XS/IQ1_M/NVFP4).
#include "dense_q8_requant.hpp"
#include "dense_tc.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/dequant.hpp"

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
constexpr int kReqTypes32Bit[7] = {10, 11, 16, 17, 18, 21, 22};
constexpr int kReqTypes1Bit[2] = {19, 29};
constexpr int kAllReqTypes[13] = {10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29};

const char* type_name(int t) noexcept {
    switch (t) {
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 40: return "NVFP4";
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

            if (ggml_type == 10) {  // Q2_K: 84 B
                for (size_t i = 0; i < 80; ++i) b[i] = rand_byte();
                const float d = 0.005f + 0.01f * static_cast<float>(u01(rng));
                const float dmin = d * (1.2f + 1.0f * static_cast<float>(u01(rng)));
                put_u16(b + 80, f2h_bits(d));
                put_u16(b + 82, f2h_bits(dmin));
            } else if (ggml_type == 11) {  // Q3_K: 110 B
                for (size_t i = 0; i < 108; ++i) b[i] = rand_byte();
                const float d = 0.002f + 0.005f * static_cast<float>(u01(rng));
                put_u16(b + 108, f2h_bits(d));
            } else if (ggml_type == 12) {  // Q4_K: 144 B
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
            } else if (ggml_type == 16) {  // IQ2_XXS: 66 B
                const float d = 0.002f + 0.006f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 66; ++i) b[i] = rand_byte();
            } else if (ggml_type == 17) {  // IQ2_XS: 74 B
                const float d = 0.002f + 0.006f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 74; ++i) b[i] = rand_byte();
            } else if (ggml_type == 18) {  // IQ3_XXS: 98 B
                const float d = 0.001f + 0.004f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 98; ++i) b[i] = rand_byte();
            } else if (ggml_type == 19) {  // IQ1_S: 50 B (d f16, qs[32], qh[8] u16)
                const float d = 0.004f + 0.012f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 50; ++i) b[i] = rand_byte();
            } else if (ggml_type == 21) {  // IQ3_S: 110 B
                const float d = 0.0005f + 0.002f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 110; ++i) b[i] = rand_byte();
            } else if (ggml_type == 22) {  // IQ2_S: 82 B
                const float d = 0.002f + 0.006f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 82; ++i) b[i] = rand_byte();
            } else if (ggml_type == 23) {  // IQ4_XS: 136 B
                const float d = 0.0004f + 0.0012f * static_cast<float>(u01(rng));
                put_u16(b + 0, f2h_bits(d));
                for (size_t i = 2; i < 136; ++i) b[i] = rand_byte();
            } else if (ggml_type == 29) {  // IQ1_M: 56 B (qs[32], qh[16], scales[8] with packed f16 d)
                for (size_t i = 0; i < 48; ++i) b[i] = rand_byte();
                const float d = 0.004f + 0.012f * static_cast<float>(u01(rng));
                const uint16_t db = f2h_bits(d);
                const uint16_t sc0 = static_cast<uint16_t>((rng() & 0x0FFFu) | ((db & 0x000Fu) << 12));
                const uint16_t sc1 = static_cast<uint16_t>((rng() & 0x0FFFu) | ((db & 0x00F0u) << 8));
                const uint16_t sc2 = static_cast<uint16_t>((rng() & 0x0FFFu) | ((db & 0x0F00u) << 4));
                const uint16_t sc3 = static_cast<uint16_t>((rng() & 0x0FFFu) | (db & 0xF000u));
                put_u16(b + 48, sc0);
                put_u16(b + 50, sc1);
                put_u16(b + 52, sc2);
                put_u16(b + 54, sc3);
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

std::vector<float> ref_dequant_cpu_rows(int ggml_type, const std::vector<uint8_t>& hw,
                                        int64_t row0, int64_t rows, int64_t cols) {
    const size_t rb = req::row_bytes(ggml_type, cols);
    if (rb == 0) fail("ref_dequant_cpu_rows: invalid type or cols");
    std::vector<float> out(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* src = hw.data() + static_cast<size_t>(row0 + r) * rb;
        float* dst = out.data() + static_cast<size_t>(r * cols);
        if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(ggml_type), src, dst, cols)) {
            std::fprintf(stderr, "FAIL strata::quant::dequant_row unsupported type %d\n", ggml_type);
            std::exit(1);
        }
    }
    return out;
}

// Reference FP32 GEMM from host blocks via authoritative CPU strata::quant::dequant_row (covers all types incl. Q2_K).
void ref_gemm_f32_from_host_blocks(cublasHandle_t blas, int ggml_type, const std::vector<uint8_t>& hw,
                                   int n_in, int n_out, const float* d_x, int n_tok,
                                   float scale, float* d_y_ref, cudaStream_t st) {
    const int chunk = std::min(n_out, 2048);
    float* d_wf = d_alloc<float>(static_cast<size_t>(chunk) * static_cast<size_t>(n_in));
    const float zero = 0.0f;
    for (int row0 = 0; row0 < n_out; row0 += chunk) {
        const int m = std::min(chunk, n_out - row0);
        const auto h_wf = ref_dequant_cpu_rows(ggml_type, hw, row0, m, n_in);
        ck(cudaMemcpyAsync(d_wf, h_wf.data(), h_wf.size() * sizeof(float), cudaMemcpyHostToDevice, st), "H2D wf ref");
        ck_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                            m, n_tok, n_in,
                            &scale, d_wf, n_in,
                            d_x, n_in,
                            &zero, d_y_ref + row0, n_out),
                "cublasSgemm host ref");
        ck(cudaStreamSynchronize(st), "sync host ref_gemm");
    }
    cudaFree(d_wf);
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
    if (req::supported_type(8) || req::supported_type(30) || req::supported_type(2) || req::supported_type(39))
        fail("supported_type returned true for unsupported type");
    if (!req::supported_type(19) || !req::supported_type(29))
        fail("supported_type returned false for IQ1_S(19) or IQ1_M(29)");
    if (!req::supported_type(40) || req::row_bytes(40, 256) != 144 || req::row_bytes(40, 128) != 0)
        fail("NVFP4 supported_type/row_bytes mismatch");
    if (req::row_bytes(12, 128) != 0 || req::row_bytes(14, 256) != 210 || req::row_bytes(23, 512) != 272 ||
        req::row_bytes(10, 256) != 84 || req::row_bytes(11, 256) != 110 || req::row_bytes(16, 256) != 66 ||
        req::row_bytes(17, 256) != 74 || req::row_bytes(18, 256) != 98 || req::row_bytes(19, 256) != 50 ||
        req::row_bytes(21, 256) != 110 || req::row_bytes(22, 256) != 82 || req::row_bytes(29, 256) != 56 ||
        req::row_bytes(21, 0) != 0 || req::row_bytes(18, 128) != 0 || req::row_bytes(19, 128) != 0 ||
        req::row_bytes(29, 128) != 0)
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
// Test 7: 3-bit & 2-bit formats (Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S)
//   Unit CPU-ref parity across gsize={32,128,256}, Muse-Glimmer non-pow2 shapes (768 & 6656),
//   row0>0, tail zeroing, 2B-misaligned parity, zero-requant exact & subnormal-scale guard, NaN/Inf/overflow.
// ============================================================================
void test_3bit_2bit_formats_unit(std::mt19937& rng, cudaStream_t st) {
    auto run_dequant_case = [&](int ty, int gsize, int64_t total_rows, int64_t row0, int64_t rows, int64_t cols) {
        if (!req::supported_type(ty)) fail("supported_type false for 3-bit/2-bit type");
        const int64_t ng = cols / gsize;
        const int64_t sc_ld = q8::scale_plane_ld(rows);
        const size_t sc_bytes = q8::scale_plane_bytes_grp(rows, cols, gsize);

        const auto hw = make_synth_blocks(ty, total_rows, cols, rng);
        const auto h_ref = ref_dequant_cpu_rows(ty, hw, row0, rows, cols);

        uint8_t* d_w = d_upload(hw);
        int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
        uint16_t* d_sc = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));

        ck(cudaMemsetAsync(d_sc, 0x7e, sc_bytes, st), "poison 3b2b sc");
        req::dequant_to_q8_planes_grp(ty, d_w, row0, rows, cols, gsize, d_codes, d_sc, st);
        ck(cudaStreamSynchronize(st), "sync 3b2b dequant");

        const auto h_codes = d_download(d_codes, static_cast<size_t>(rows * cols));
        const auto h_sc = d_download(d_sc, static_cast<size_t>(ng * sc_ld));

        // Verify tail padding [rows, sc_ld) is strictly zero.
        for (int64_t gi = 0; gi < ng; ++gi) {
            for (int64_t r = rows; r < sc_ld; ++r) {
                if (h_sc[static_cast<size_t>(gi * sc_ld + r)] != 0u) {
                    std::fprintf(stderr, "FAIL 3b2b tail zero (G%d %s): gi=%lld r=%lld val=0x%04x\n",
                                 gsize, type_name(ty), (long long) gi, (long long) r,
                                 h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                    std::exit(1);
                }
            }
        }

        // Reconstruct and compare against authoritative CPU strata::quant::dequant_row.
        std::vector<float> h_got(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t gi = 0; gi < ng; ++gi) {
                const float d = h_bits_to_f(h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                if (!std::isfinite(d)) fail("non-finite scale in 3b2b dequant");
                for (int j = 0; j < gsize; ++j) {
                    const size_t idx = static_cast<size_t>(r * cols + gi * gsize + j);
                    h_got[idx] = d * static_cast<float>(h_codes[idx]);
                }
            }
        }
        const DiffStats s = compare_vec(h_got, h_ref);
        const bool is_zero_req = (gsize == 32) && (ty == 16 || ty == 18 || ty == 21);
        const double rel_lim = is_zero_req ? 1.5e-3 : ((gsize == 32) ? 1.5e-2 : 2.5e-2);
        const double cos_lim = is_zero_req ? 0.9999 : ((gsize == 32) ? 0.9995 : 0.9990);
        if (s.nans != 0 || s.max_rel > rel_lim || s.cosine < cos_lim) {
            std::fprintf(stderr,
                         "FAIL 3b2b unit (G%d %s %lldx%lld): nans=%d max_rel=%.4e (lim=%.1e) cos=%.6f (lim=%.4f)\n",
                         gsize, type_name(ty), (long long) rows, (long long) cols,
                         s.nans, s.max_rel, rel_lim, s.cosine, cos_lim);
            std::exit(1);
        }

        // 2-byte misaligned blocks offset (+2): must match aligned output bit-for-bit.
        uint8_t* d_w_off = d_alloc<uint8_t>(hw.size() + 4);
        ck(cudaMemcpy(d_w_off + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D 3b2b blocks+2");
        int8_t* d_codes2 = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
        uint16_t* d_sc2 = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
        ck(cudaMemsetAsync(d_sc2, 0x7e, sc_bytes, st), "poison 3b2b sc2");
        req::dequant_to_q8_planes_grp(ty, d_w_off + 2, row0, rows, cols, gsize, d_codes2, d_sc2, st);
        ck(cudaStreamSynchronize(st), "sync 3b2b +2");
        const auto h_codes2 = d_download(d_codes2, static_cast<size_t>(rows * cols));
        const auto h_sc2 = d_download(d_sc2, static_cast<size_t>(ng * sc_ld));
        if (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) != 0 ||
            std::memcmp(h_sc.data(), h_sc2.data(), h_sc.size() * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "FAIL 3b2b 2-byte aligned parity (G%d %s)\n", gsize, type_name(ty));
            std::exit(1);
        }

        cudaFree(d_w_off);
        cudaFree(d_codes2);
        cudaFree(d_sc2);
        cudaFree(d_w);
        cudaFree(d_codes);
        cudaFree(d_sc);
    };

    // (7a) All 7 new types across gsize = 32, 128, 256 on non-power-of-2 shape (cols=768, rows=131, row0=5).
    for (int gsize : {32, 128, 256}) {
        for (int ty : kReqTypes32Bit) {
            run_dequant_case(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/768);
        }
    }

    // (7b) Exact Muse-Glimmer dimension cols = 6656 (26 * 256), rows = 131, row0 = 5 across key 3-bit/2-bit types.
    for (int gsize : {32, 128, 256}) {
        for (int ty : {10, 11, 18, 21}) {
            run_dequant_case(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/6656);
        }
    }

    // (7c) Zero-requant exact parity + tiny/subnormal & negative scale guard on IQ2_XXS(16), IQ3_XXS(18), IQ3_S(21) G32.
    for (int ty : {16, 18, 21}) {
        const float test_ds[5] = {2.0e-3f, 8.0e-5f, 2.0e-5f, -2.0e-3f, -8.0e-5f};
        const int64_t cols = 5 * 256;
        const size_t rb = req::row_bytes(ty, cols);
        const size_t sb_b = rb / 5;
        std::vector<uint8_t> hw(rb, 0u);
        for (size_t sbi = 0; sbi < 5; ++sbi) {
            uint8_t* b = hw.data() + sbi * sb_b;
            for (size_t k = 2; k < sb_b; ++k) b[k] = static_cast<uint8_t>(rng() & 0xffu);
            // Force ls=0 on sub-group 0 so dl hits the smallest scale (below kNormalThresh for tiny d).
            if (ty == 21) b[106] &= 0xf0u;
            else if (ty == 18) b[69] &= 0x0fu;
            else if (ty == 16) b[9] &= 0x0fu;
            const uint16_t dbits = f2h_bits(test_ds[sbi]);
            b[0] = static_cast<uint8_t>(dbits & 0xffu);
            b[1] = static_cast<uint8_t>(dbits >> 8);
        }
        const auto h_ref = ref_dequant_cpu_rows(ty, hw, 0, 1, cols);
        uint8_t* d_w = d_upload(hw);
        int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(cols));
        const size_t sc_bytes = q8::scale_plane_bytes(1, cols);
        uint16_t* d_sc = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
        req::dequant_to_q8_planes(ty, d_w, 0, 1, cols, d_codes, d_sc, st);
        ck(cudaStreamSynchronize(st), "sync zero-req tiny d");

        const auto h_codes = d_download(d_codes, static_cast<size_t>(cols));
        const auto h_sc = d_download(d_sc, sc_bytes / sizeof(uint16_t));
        const int64_t sc_ld = q8::scale_plane_ld(1);
        const int64_t nb = cols >> 5;
        std::vector<float> h_got(static_cast<size_t>(cols));
        for (int64_t gi = 0; gi < nb; ++gi) {
            const float d = h_bits_to_f(h_sc[static_cast<size_t>(gi * sc_ld)]);
            if (!std::isfinite(d)) fail("non-finite scale in zero-requant tiny-d test");
            for (int j = 0; j < 32; ++j) {
                const size_t idx = static_cast<size_t>(gi * 32 + j);
                h_got[idx] = d * static_cast<float>(h_codes[idx]);
            }
        }
        // Verify shifted vs unshifted branch selection on sub-group 0 (ls=0):
        //   sbi=0 (d=2e-3): |dl| >= kNormalThresh -> codes shifted by kShift (multiples of 1 << kShift)
        //   sbi=1 (d=8e-5): |dl| <  kNormalThresh -> unshifted exact grid codes (|code| <= max_grid)
        const int kShift = (ty == 21) ? 3 : 1;
        const int max_unshifted = (ty == 21) ? 15 : ((ty == 18) ? 62 : 43);
        for (int j = 0; j < 32; ++j) {
            if ((static_cast<int>(h_codes[j]) & ((1 << kShift) - 1)) != 0) {
                std::fprintf(stderr, "FAIL zero-req shift check (%s): j=%d code=%d not multiple of %d\n",
                             type_name(ty), j, (int) h_codes[j], 1 << kShift);
                std::exit(1);
            }
            if (std::abs(static_cast<int>(h_codes[256 + j])) > max_unshifted) {
                std::fprintf(stderr, "FAIL zero-req subnormal-guard unshifted check (%s): j=%d code=%d > %d\n",
                             type_name(ty), j, (int) h_codes[256 + j], max_unshifted);
                std::exit(1);
            }
        }
        // Check each superblock independently so tiny-d blocks aren't masked by larger-d blocks.
        for (size_t sbi = 0; sbi < 5; ++sbi) {
            std::vector<float> g_sb(h_got.begin() + sbi * 256, h_got.begin() + (sbi + 1) * 256);
            std::vector<float> r_sb(h_ref.begin() + sbi * 256, h_ref.begin() + (sbi + 1) * 256);
            const DiffStats s = compare_vec(g_sb, r_sb);
            const double rel_lim = (std::fabs(test_ds[sbi]) < 5.0e-4f) ? 3.0e-3 : 1.0e-3;
            if (s.nans != 0 || s.max_rel > rel_lim || s.cosine < 0.99995) {
                std::fprintf(stderr,
                             "FAIL zero-req scale guard (%s d=%.1e): nans=%d max_rel=%.4e (lim=%.1e) cos=%.6f\n",
                             type_name(ty), test_ds[sbi], s.nans, s.max_rel, rel_lim, s.cosine);
                std::exit(1);
            }
        }
        cudaFree(d_w);
        cudaFree(d_codes);
        cudaFree(d_sc);
    }

    // (7d) Corrupted / edge blocks: all-zero, NaN d, +Inf d, -Inf d, overflow d=65504 (+ Q2_K dmin NaN/Inf)
    // across ALL 7 new types and ALL 3 gsize (32, 128, 256).
    for (int gsize : {32, 128, 256}) {
        for (int ty : kReqTypes32Bit) {
            const int64_t nsb_e = 6;
            const int64_t ec = nsb_e * 256;
            const size_t erb = req::row_bytes(ty, ec);
            const size_t sb_b = erb / static_cast<size_t>(nsb_e);
            std::vector<uint8_t> h_edge(erb, 0u);
            auto set_d = [&](size_t sb_idx, uint16_t d_bits, uint16_t dmin_bits) {
                uint8_t* b = h_edge.data() + sb_idx * sb_b;
                std::memset(b, 0x5a, sb_b);
                if (ty == 10) {
                    b[80] = static_cast<uint8_t>(d_bits & 0xffu);
                    b[81] = static_cast<uint8_t>(d_bits >> 8);
                    b[82] = static_cast<uint8_t>(dmin_bits & 0xffu);
                    b[83] = static_cast<uint8_t>(dmin_bits >> 8);
                } else if (ty == 11) {
                    b[108] = static_cast<uint8_t>(d_bits & 0xffu);
                    b[109] = static_cast<uint8_t>(d_bits >> 8);
                } else {
                    b[0] = static_cast<uint8_t>(d_bits & 0xffu);
                    b[1] = static_cast<uint8_t>(d_bits >> 8);
                }
            };
            // sb 0: all-zero
            set_d(1, 0x7e00u, 0x3c00u);  // NaN d
            set_d(2, 0x7c00u, 0x3c00u);  // +Inf d
            set_d(3, 0xfc00u, 0x3c00u);  // -Inf d
            set_d(4, 0x3c00u, 0x7e00u);  // Q2_K NaN dmin (normal d=1.0 for others)
            set_d(5, 0x7bffu, 0x7bffu);  // 65504 overflow test

            uint8_t* d_ew = d_upload(h_edge);
            int8_t* d_ec = d_alloc<int8_t>(static_cast<size_t>(ec));
            const size_t esc_bytes = q8::scale_plane_bytes_grp(1, ec, gsize);
            const size_t esc_n = esc_bytes / sizeof(uint16_t);
            uint16_t* d_esc = d_alloc<uint16_t>(esc_n);
            ck(cudaMemsetAsync(d_esc, 0xff, esc_bytes, st), "poison 3b2b edge sc");
            req::dequant_to_q8_planes_grp(ty, d_ew, 0, 1, ec, gsize, d_ec, d_esc, st);
            ck(cudaStreamSynchronize(st), "sync 3b2b edge");

            const auto h_ec = d_download(d_ec, static_cast<size_t>(ec));
            const auto h_esc = d_download(d_esc, esc_n);
            const int64_t sc_ld = q8::scale_plane_ld(1);
            const int64_t ng = ec / gsize;
            for (size_t i = 0; i < h_esc.size(); ++i) {
                if (!std::isfinite(h_bits_to_f(h_esc[i]))) {
                    std::fprintf(stderr, "FAIL 3b2b edge finite guard (G%d %s): idx=%zu bits=0x%04x\n",
                                 gsize, type_name(ty), i, h_esc[i]);
                    std::exit(1);
                }
            }
            // Superblocks 1, 2, 3 (NaN/+Inf/-Inf d) — and sb 4 (NaN dmin) for Q2_K — must emit zero codes & scales.
            const int64_t grps_per_sb = 256 / gsize;
            const int64_t max_zero_sb = (ty == 10) ? 4 : 3;
            for (int64_t sbi = 1; sbi <= max_zero_sb; ++sbi) {
                for (int64_t k = sbi * 256; k < (sbi + 1) * 256; ++k) {
                    if (h_ec[static_cast<size_t>(k)] != 0) {
                        std::fprintf(stderr, "FAIL 3b2b NaN/Inf code != 0 (G%d %s sb=%lld k=%lld val=%d)\n",
                                     gsize, type_name(ty), (long long) sbi, (long long) k, (int) h_ec[static_cast<size_t>(k)]);
                        std::exit(1);
                    }
                }
                for (int64_t j = 0; j < grps_per_sb; ++j) {
                    const int64_t gi = sbi * grps_per_sb + j;
                    if (gi < ng && h_esc[static_cast<size_t>(gi * sc_ld)] != 0u) {
                        std::fprintf(stderr, "FAIL 3b2b NaN/Inf scale != 0 (G%d %s gi=%lld bits=0x%04x)\n",
                                     gsize, type_name(ty), (long long) gi, h_esc[static_cast<size_t>(gi * sc_ld)]);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_ew);
            cudaFree(d_ec);
            cudaFree(d_esc);
        }
    }

    std::printf("[PASS] (7) 3-bit & 2-bit formats (Q2_K/Q3_K/IQ2_*/IQ3_*) G32/G128/G256 parity, Muse-Glimmer cols=6656, 2B-align, subnormal & NaN/Inf guards\n");
}

// ============================================================================
// Test 8: End-to-end DenseTc GEMM on 3-bit & 2-bit formats (IQ3_S & IQ3_XXS G32/G256 + all 7 types)
// ============================================================================
void test_3bit_2bit_dense_tc_gemm(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    DenseTc::q8_requant_override(0);
    for (int ty : kReqTypes32Bit) {
        if (DenseTc::is_q8_requant_type(ty)) {
            std::fprintf(stderr, "FAIL: is_q8_requant_type(%s) should be false when override=0\n", type_name(ty));
            std::exit(1);
        }
    }

    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    for (int ty : kReqTypes32Bit) {
        if (!DenseTc::is_q8_requant_type(ty) || !dtc.supported(ty, 6656, 512, 131)) {
            std::fprintf(stderr, "FAIL: DenseTc::supported(%s, 6656, 512, 131) false when override=1\n", type_name(ty));
            std::exit(1);
        }
    }

    // (8a) IQ3_S (21) and IQ3_XXS (18) end-to-end DenseTc::mul at G32 and G256 on Muse-Glimmer cols=6656.
    for (int gsize : {32, 256}) {
        q8::q8_prefill_grp_override(gsize);
        const int n = 131, n_in = 6656, n_out = 512;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.5f);
        float* d_x = d_upload(hx);
        float* d_y = d_alloc<float>(static_cast<size_t>(n) * n_out);
        float* d_ref = d_alloc<float>(static_cast<size_t>(n) * n_out);

        for (int ty : {21, 18}) {
            if (DenseTc::effective_q8_requant_grp(ty, n_in, n) != gsize) {
                std::fprintf(stderr, "FAIL effective_q8_requant_grp(%s, %d, %d) != %d\n",
                             type_name(ty), n_in, n, gsize);
                std::exit(1);
            }
            const auto hw = make_synth_blocks(ty, n_out, n_in, rng);
            uint8_t* d_w = d_upload(hw);
            if (!dtc.mul(nullptr, ty, d_w, n_in, n_out, d_x, d_y, n, st)) {
                std::fprintf(stderr, "FAIL DenseTc::mul G%d (%s)\n", gsize, type_name(ty));
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync 3b mul");
            ref_gemm_f32_from_host_blocks(blas, ty, hw, n_in, n_out, d_x, n, 1.0f, d_ref, st);
            const DiffStats s = compare_vec(d_download(d_y, static_cast<size_t>(n) * n_out),
                                            d_download(d_ref, static_cast<size_t>(n) * n_out));
            if (s.nans != 0 || s.cosine < 0.9995) {
                std::fprintf(stderr, "FAIL DenseTc::mul G%d (%s 6656): nans=%d max_rel=%.4e cos=%.6f\n",
                             gsize, type_name(ty), s.nans, s.max_rel, s.cosine);
                std::exit(1);
            }
            cudaFree(d_w);
        }
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_ref);
    }

    // (8b) DenseTc::mul & mul_pair across all 7 new types (including Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S).
    {
        q8::q8_prefill_grp_override(32);
        const int n = 133, n_in = 768, n_out1 = 260, n_out2 = 388;
        const float s1 = 0.75f, s2 = 1.25f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.6f);
        float* d_x = d_upload(hx);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        const int pairs[4][2] = {{21, 18}, {11, 22}, {10, 17}, {16, 21}};
        for (const auto& pr : pairs) {
            const auto hw1 = make_synth_blocks(pr[0], n_out1, n_in, rng);
            const auto hw2 = make_synth_blocks(pr[1], n_out2, n_in, rng);
            uint8_t* d_w1 = d_upload(hw1);
            uint8_t* d_w2 = d_upload(hw2);
            if (!dtc.mul_pair(nullptr, pr[0], d_w1, s1, n_out1, pr[1], d_w2, s2, n_out2,
                              n_in, d_x, d_y1, d_y2, n, st)) {
                std::fprintf(stderr, "FAIL 3b2b mul_pair (%s + %s)\n", type_name(pr[0]), type_name(pr[1]));
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync 3b2b mul_pair");
            ref_gemm_f32_from_host_blocks(blas, pr[0], hw1, n_in, n_out1, d_x, n, s1, d_r1, st);
            ref_gemm_f32_from_host_blocks(blas, pr[1], hw2, n_in, n_out2, d_x, n, s2, d_r2, st);
            const DiffStats sa = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                             d_download(d_r1, static_cast<size_t>(n) * n_out1));
            const DiffStats sb = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2),
                                             d_download(d_r2, static_cast<size_t>(n) * n_out2));
            if (sa.nans != 0 || sa.cosine < 0.9995 || sb.nans != 0 || sb.cosine < 0.9995) {
                std::fprintf(stderr, "FAIL 3b2b mul_pair (%s + %s): cos=(%.6f, %.6f) nans=(%d, %d)\n",
                             type_name(pr[0]), type_name(pr[1]), sa.cosine, sb.cosine, sa.nans, sb.nans);
                std::exit(1);
            }
            cudaFree(d_w1);
            cudaFree(d_w2);
        }
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }

    dtc.release();
    q8::q8_prefill_grp_override(-1);
    DenseTc::q8_requant_override(-1);
    std::printf("[PASS] (8) End-to-end DenseTc GEMM & mul_pair across IQ3_S/IQ3_XXS (G32 & G256, cols=6656) & all 3-bit/2-bit types\n");
}

// ============================================================================
// Test 9: NVFP4 (type=40) G32/G128/G256 unit parity, edge guards, DenseTc mul/mul_pair & precedence
// ============================================================================
void test_set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnvVar {
    std::string name;
    bool had = false;
    std::string prev;

    explicit ScopedEnvVar(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnvVar() {
        test_set_env_var(name.c_str(), had ? prev.c_str() : nullptr);
    }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

// Realistic NVFP4 weight generator (4 x 36 B block_nvfp4 per 256-value superblock,
// intra-group UE4M3 scale ratio <= ~3.5x matching real Muse-Glimmer-1.5-30B-NVFP4 layers).
std::vector<uint8_t> make_synth_nvfp4(int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t rb = req::row_bytes(40, cols);
    if (rb == 0) fail("make_synth_nvfp4: invalid cols");
    const int64_t nsb = cols >> 8;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * rb, 0u);
    auto rand_byte = [&]() -> uint8_t { return static_cast<uint8_t>(rng() & 0xffu); };

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t sb = 0; sb < nsb; ++sb) {
            uint8_t* sb_p = out.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * 144u;
            // Leave ~1.5% of superblocks all-zero to cover zero-scale edge cases.
            if (((r * 131 + sb * 17) & 63) == 7) continue;
            const int base_exp = 5 + static_cast<int>(rng() % 6u);  // [5, 10]
            for (int blk = 0; blk < 4; ++blk) {
                uint8_t* b = sb_p + static_cast<size_t>(blk) * 36u;
                for (int s = 0; s < 4; ++s) {
                    if (((r + sb * 5 + blk * 3 + s) & 63) == 19) {
                        b[s] = 0u;  // occasional zero sub-block mixed with active sub-blocks
                    } else {
                        const int exp = base_exp + static_cast<int>(rng() & 1u);
                        const int man = static_cast<int>(rng() & 7u);
                        b[s] = static_cast<uint8_t>((exp << 3) | man);
                    }
                }
                for (int i = 0; i < 32; ++i) b[4 + i] = rand_byte();
            }
        }
    }
    return out;
}

std::vector<float> cpu_dequant_nvfp4_rows(const std::vector<uint8_t>& hw, int64_t row0, int64_t rows, int64_t cols) {
    const size_t rb = req::row_bytes(40, cols);
    std::vector<float> ref(static_cast<size_t>(rows * cols), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        if (!strata::quant::dequant_row(strata::quant::Type::NVFP4,
                                        hw.data() + static_cast<size_t>(row0 + r) * rb,
                                        ref.data() + static_cast<size_t>(r * cols), cols)) {
            fail("strata::quant::dequant_row(Type::NVFP4) returned false");
        }
    }
    return ref;
}

void ref_gemm_f32_from_nvfp4_host(cublasHandle_t blas, const std::vector<uint8_t>& hw,
                                  int n_in, int n_out, const float* d_x, int n_tok,
                                  float scale, float* d_y_ref, cudaStream_t st) {
    const auto h_wf = cpu_dequant_nvfp4_rows(hw, 0, n_out, n_in);
    float* d_wf = d_upload(h_wf);
    const float zero = 0.0f;
    ck_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_out, n_tok, n_in,
                        &scale, d_wf, n_in,
                        d_x, n_in,
                        &zero, d_y_ref, n_out),
            "cublasSgemm nvfp4 ref");
    ck(cudaStreamSynchronize(st), "sync nvfp4 ref gemm");
    cudaFree(d_wf);
}

void test_nvfp4_q8_requant(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    // (9a) Shape/row_bytes contract.
    if (!req::supported_type(40)) fail("NVFP4 supported_type(40) must be true");
    if (req::row_bytes(40, 256) != 144u || req::row_bytes(40, 768) != 432u ||
        req::row_bytes(40, 6656) != 26u * 144u || req::row_bytes(40, 64) != 0u || req::row_bytes(40, 0) != 0u) {
        fail("NVFP4 row_bytes contract mismatch");
    }

    // (9b) Direct dequant_to_q8_planes[_grp] across G32, G128, G256 on non-power-of-2 (cols=768, rows=131, row0=5)
    //      and Muse-Glimmer cols=6656 against authoritative CPU strata::quant::dequant_row(Type::NVFP4).
    struct NvShape {
        const char* name;
        int64_t total_rows;
        int64_t row0;
        int64_t rows;
        int64_t cols;
    };
    const NvShape nv_shapes[] = {
        {"np2_768", 140, 5, 131, 768},
        {"muse_6656", 40, 3, 35, 6656},
    };
    for (const auto& sh : nv_shapes) {
        const auto hw = make_synth_nvfp4(sh.total_rows, sh.cols, rng);
        const auto h_ref = cpu_dequant_nvfp4_rows(hw, sh.row0, sh.rows, sh.cols);
        uint8_t* d_w = d_upload(hw);
        uint8_t* d_w_off = d_alloc<uint8_t>(hw.size() + 4);
        ck(cudaMemcpy(d_w_off + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D nvfp4 blocks+2");

        for (int gsize : {32, 128, 256}) {
            const int64_t ng = sh.cols / gsize;
            const int64_t sc_ld = q8::scale_plane_ld(sh.rows);
            const size_t sc_bytes = q8::scale_plane_bytes_grp(sh.rows, sh.cols, gsize);
            int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(sh.rows * sh.cols));
            uint16_t* d_sc = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));

            // Poison scales buffer with 0x7e (NaN) to verify tail-padding zeroing [rows, sc_ld).
            ck(cudaMemsetAsync(d_sc, 0x7e, sc_bytes, st), "poison nvfp4 sc");
            req::dequant_to_q8_planes_grp(40, d_w, sh.row0, sh.rows, sh.cols, gsize, d_codes, d_sc, st);
            ck(cudaStreamSynchronize(st), "sync nvfp4 dequant");

            const auto h_codes = d_download(d_codes, static_cast<size_t>(sh.rows * sh.cols));
            const auto h_sc = d_download(d_sc, static_cast<size_t>(ng * sc_ld));

            for (int64_t gi = 0; gi < ng; ++gi) {
                for (int64_t r = sh.rows; r < sc_ld; ++r) {
                    if (h_sc[static_cast<size_t>(gi * sc_ld + r)] != 0u) {
                        std::fprintf(stderr, "FAIL NVFP4 tail zero (%s G%d): gi=%lld r=%lld val=0x%04x\n",
                                     sh.name, gsize, (long long) gi, (long long) r,
                                     h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                        std::exit(1);
                    }
                }
            }

            std::vector<float> h_got(static_cast<size_t>(sh.rows * sh.cols));
            for (int64_t r = 0; r < sh.rows; ++r) {
                for (int64_t gi = 0; gi < ng; ++gi) {
                    const float d = h_bits_to_f(h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                    if (!std::isfinite(d)) fail("non-finite scale in NVFP4 dequant_to_q8_planes_grp");
                    for (int j = 0; j < gsize; ++j) {
                        const size_t idx = static_cast<size_t>(r * sh.cols + gi * gsize + j);
                        h_got[idx] = d * static_cast<float>(h_codes[idx]);
                    }
                }
            }
            const DiffStats s = compare_vec(h_got, h_ref);
            if (s.nans != 0 || s.cosine < 0.9999) {
                std::fprintf(stderr, "FAIL NVFP4 dequant (%s G%d): nans=%d rel=%.4e cos=%.6f (<0.9999)\n",
                             sh.name, gsize, s.nans, s.max_rel, s.cosine);
                std::exit(1);
            }

            // 2-byte misaligned input (blocks + 2, aligned4 == false): must match 4-byte aligned bit-for-bit.
            int8_t* d_codes2 = d_alloc<int8_t>(static_cast<size_t>(sh.rows * sh.cols));
            uint16_t* d_sc2 = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
            ck(cudaMemsetAsync(d_sc2, 0x7e, sc_bytes, st), "poison nvfp4 sc2");
            req::dequant_to_q8_planes_grp(40, d_w_off + 2, sh.row0, sh.rows, sh.cols, gsize, d_codes2, d_sc2, st);
            ck(cudaStreamSynchronize(st), "sync nvfp4 dequant +2");
            const auto h_codes2 = d_download(d_codes2, static_cast<size_t>(sh.rows * sh.cols));
            const auto h_sc2 = d_download(d_sc2, static_cast<size_t>(ng * sc_ld));
            if (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) != 0 ||
                std::memcmp(h_sc.data(), h_sc2.data(), h_sc.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL NVFP4 2-byte aligned parity (%s G%d)\n", sh.name, gsize);
                std::exit(1);
            }

            cudaFree(d_codes);
            cudaFree(d_sc);
            cudaFree(d_codes2);
            cudaFree(d_sc2);
        }
        cudaFree(d_w);
        cudaFree(d_w_off);
    }

    // (9c) NVFP4 edge-case scale guards (zero, subnormal 0x01..0x07, max finite 0x7E, NaN 0x7F/0xFF)
    //      plus exact deterministic 0..15 nibble ramp (verifies low/high split-half lane ordering).
    {
        const int64_t ec = 1280;  // 5 superblocks (20 block_nvfp4)
        std::vector<uint8_t> h_edge(req::row_bytes(40, ec), 0u);
        auto fill_ramp = [](uint8_t* sb_p, uint8_t d0, uint8_t d1, uint8_t d2, uint8_t d3) {
            const uint8_t ds[4] = {d0, d1, d2, d3};
            for (int blk = 0; blk < 4; ++blk) {
                uint8_t* b = sb_p + static_cast<size_t>(blk) * 36u;
                for (int s = 0; s < 4; ++s) {
                    b[s] = ds[s];
                    for (int j = 0; j < 8; ++j) {
                        // Low nibble -> position j (0..7), high nibble -> position j+8 (8..15).
                        b[4 + s * 8 + j] = static_cast<uint8_t>((j & 0x0Fu) | (((8 + j) & 0x0Fu) << 4));
                    }
                }
            }
        };
        // sb 0: all-zero (0x00)
        // sb 1: subnormal UE4M3 scales (0x01, 0x03, 0x05, 0x07) with full 0..15 E2M1 ramp
        fill_ramp(h_edge.data() + 1u * 144u, 0x01u, 0x03u, 0x05u, 0x07u);
        // sb 2: unit scale 0x38 (1.0 * 0.5) with full 0..15 E2M1 ramp
        fill_ramp(h_edge.data() + 2u * 144u, 0x38u, 0x38u, 0x38u, 0x38u);
        // sb 3: max finite UE4M3 scale 0x7E (224.0, max |val| = 2688.0)
        fill_ramp(h_edge.data() + 3u * 144u, 0x7Eu, 0x7Eu, 0x7Eu, 0x7Eu);
        // sb 4: NaN UE4M3 scales (0x7F and 0xFF) -> must decode cleanly to exact 0.0f / code 0
        fill_ramp(h_edge.data() + 4u * 144u, 0x7Fu, 0xFFu, 0x7Fu, 0xFFu);

        // Authoritative CPU reference for superblocks 0..3 (0..1023).
        const auto h_ref_valid = cpu_dequant_nvfp4_rows(h_edge, 0, 1, 1024);

        uint8_t* d_ew = d_upload(h_edge);
        int8_t* d_ec = d_alloc<int8_t>(static_cast<size_t>(ec));
        for (int gsize : {32, 128, 256}) {
            const int64_t ng = ec / gsize;
            const int64_t sc_ld = q8::scale_plane_ld(1);
            const size_t esc_bytes = q8::scale_plane_bytes_grp(1, ec, gsize);
            uint16_t* d_esc = d_alloc<uint16_t>(esc_bytes / sizeof(uint16_t));
            ck(cudaMemsetAsync(d_esc, 0xff, esc_bytes, st), "poison nvfp4 edge sc");
            req::dequant_to_q8_planes_grp(40, d_ew, 0, 1, ec, gsize, d_ec, d_esc, st);
            ck(cudaStreamSynchronize(st), "sync nvfp4 edge");

            const auto h_ec = d_download(d_ec, static_cast<size_t>(ec));
            const auto h_esc = d_download(d_esc, static_cast<size_t>(ng * sc_ld));

            std::vector<float> h_got_valid(1024, 0.0f);
            for (int64_t gi = 0; gi < ng; ++gi) {
                const uint16_t sb_bits = h_esc[static_cast<size_t>(gi * sc_ld)];
                const float d = h_bits_to_f(sb_bits);
                if (!std::isfinite(d)) {
                    std::fprintf(stderr, "FAIL NVFP4 edge finite scale (G%d): gi=%lld bits=0x%04x\n",
                                 gsize, (long long) gi, sb_bits);
                    std::exit(1);
                }
                const int64_t c0 = gi * gsize;
                if (c0 < 256 || c0 >= 1024) {
                    // sb 0 (zero) and sb 4 (0x7F/0xFF NaN) must both produce exact 0 scale and 0 codes.
                    if (sb_bits != 0u) {
                        std::fprintf(stderr, "FAIL NVFP4 zero/NaN scale not 0 (G%d): c0=%lld bits=0x%04x\n",
                                     gsize, (long long) c0, sb_bits);
                        std::exit(1);
                    }
                    for (int j = 0; j < gsize; ++j) {
                        if (h_ec[static_cast<size_t>(c0 + j)] != 0) {
                            std::fprintf(stderr, "FAIL NVFP4 zero/NaN code not 0 (G%d): idx=%lld code=%d\n",
                                         gsize, (long long) (c0 + j), (int) h_ec[static_cast<size_t>(c0 + j)]);
                            std::exit(1);
                        }
                    }
                }
                if (c0 < 1024) {
                    for (int j = 0; j < gsize; ++j) {
                        h_got_valid[static_cast<size_t>(c0 + j)] = d * static_cast<float>(h_ec[static_cast<size_t>(c0 + j)]);
                    }
                }
            }
            // Check each valid superblock (subnormal sb1, unit-ramp sb2, max-UE4M3 sb3) independently
            // so a 2688.0 magnitude in sb3 cannot mask an error in subnormal sb1 or ramp sb2.
            for (int sb_i = 1; sb_i <= 3; ++sb_i) {
                std::vector<float> sub_got(h_got_valid.begin() + sb_i * 256, h_got_valid.begin() + (sb_i + 1) * 256);
                std::vector<float> sub_ref(h_ref_valid.begin() + sb_i * 256, h_ref_valid.begin() + (sb_i + 1) * 256);
                const DiffStats st_sb = compare_vec(sub_got, sub_ref);
                if (st_sb.nans != 0 || st_sb.cosine < 0.9999 || st_sb.max_rel > 1.5e-2) {
                    std::fprintf(stderr, "FAIL NVFP4 edge sb=%d (G%d): nans=%d rel=%.4e cos=%.6f\n",
                                 sb_i, gsize, st_sb.nans, st_sb.max_rel, st_sb.cosine);
                    std::exit(1);
                }
            }
            cudaFree(d_esc);
        }
        cudaFree(d_ew);
        cudaFree(d_ec);
    }

    // (9d) Precedence guards + end-to-end GEMM (scale = 0.00125f) across G32 and G256.
    int cur_dev = 0, cc_major = 0;
    ck(cudaGetDevice(&cur_dev), "cudaGetDevice");
    ck(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cur_dev), "cc_major");

    {
        ScopedEnvVar env_guard("STRATA_PREFILL_NVFP4");
        DenseTc dtc;

        // Default-OFF check via override(0).
        test_set_env_var("STRATA_PREFILL_NVFP4", nullptr);
        nvfp4_ada::set_override(0);
        DenseTc::q8_requant_override(0);
        if (DenseTc::is_q8_requant_type(40) || dtc.supported(40, 768, 256, 256)) {
            fail("NVFP4 q8_requant must be OFF when q8_requant_override(0)");
        }

        // Explicit STRATA_PREFILL_NVFP4 overrides must defer NVFP4 while leaving K-quants untouched.
        DenseTc::q8_requant_override(1);
        for (const char* mode : {"fp16", "w4a4", "w4a4x2", "w4a16", "w4a8"}) {
            test_set_env_var("STRATA_PREFILL_NVFP4", mode);
            if (DenseTc::is_q8_requant_type(40) || dtc.supported(40, 768, 256, 256)) {
                std::fprintf(stderr, "FAIL NVFP4 q8_requant did not defer to STRATA_PREFILL_NVFP4=%s\n", mode);
                std::exit(1);
            }
            if (!DenseTc::is_q8_requant_type(12) || !dtc.supported(12, 768, 256, 256)) {
                std::fprintf(stderr, "FAIL Q4_K q8_requant affected by STRATA_PREFILL_NVFP4=%s\n", mode);
                std::exit(1);
            }
        }
        test_set_env_var("STRATA_PREFILL_NVFP4", nullptr);

        // nvfp4_prefill::takes(40, ...) precedence invariant.
        if (nvfp4_prefill::takes(40, 768, 256, 256) && dtc.supported(40, 768, 256, 256)) {
            fail("DenseTc::supported(40) must defer when nvfp4_prefill::takes(40) is true");
        }

        // Ada sm_89 nvfp4_ada::active() precedence check.
        if (nvfp4_ada::device_supported()) {
            nvfp4_ada::set_override(1);
            if (!nvfp4_ada::active()) fail("nvfp4_ada::active() expected true on sm_89 with override(1)");
            if (DenseTc::is_q8_requant_type(40) || dtc.supported(40, 768, 256, 256)) {
                fail("DenseTc must defer type=40 when nvfp4_ada::active() is true");
            }
            if (!dtc.supported(12, 768, 256, 256)) {
                fail("DenseTc::supported(Q4_K) must remain true when nvfp4_ada::active() is true");
            }
            nvfp4_ada::set_override(0);
        }

        const int n = 160, n_in = 768, n_out1 = 260, n_out2 = 388;
        const float s1 = 0.00125f, s2 = 0.0025f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.7f);
        const auto hw1 = make_synth_nvfp4(n_out1, n_in, rng);
        const auto hw2 = make_synth_nvfp4(n_out2, n_in, rng);
        float* d_x = d_upload(hx);
        uint8_t* d_w1 = d_upload(hw1);
        uint8_t* d_w2 = d_upload(hw2);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        ref_gemm_f32_from_nvfp4_host(blas, hw1, n_in, n_out1, d_x, n, s1, d_r1, st);
        ref_gemm_f32_from_nvfp4_host(blas, hw2, n_in, n_out2, d_x, n, s2, d_r2, st);
        const auto h_r1 = d_download(d_r1, static_cast<size_t>(n) * n_out1);
        const auto h_r2 = d_download(d_r2, static_cast<size_t>(n) * n_out2);

        if (cc_major >= 12) {
            // Blackwell SM120+: DenseTc must defer type=40 to native Blackwell FP4 TC.
            if (DenseTc::is_q8_requant_type(40) || dtc.supported(40, n_in, n_out1, n)) {
                fail("Blackwell SM120+ must defer DenseTc::supported(40) to native FP4 TC");
            }
            // Still verify full dequant_to_q8_planes_grp(40) + prefill_q8 INT8 TC GEMM with scale=0.00125f.
            for (int gsize : {32, 256}) {
                void* d_act = d_alloc<uint8_t>(q8::act_bytes_grp(n, n_in, gsize));
                int8_t* d_wc = d_alloc<int8_t>(static_cast<size_t>(n_out1) * n_in);
                uint16_t* d_ws = d_alloc<uint16_t>(q8::scale_plane_bytes_grp(n_out1, n_in, gsize) / sizeof(uint16_t));
                q8::quantize_f32_grp(d_x, n, n_in, n_in, gsize, d_act, st);
                req::dequant_to_q8_planes_grp(40, d_w1, 0, n_out1, n_in, gsize, d_wc, d_ws, st);
                bool ok = false;
                if (gsize == 32) {
                    ok = q8::gemm(d_wc, d_ws, n_out1, n_in, d_act, n, d_y1, n_out1, q8::Epilogue::Store, st, s1);
                } else {
                    const q8::Segment seg{d_wc, n_out1, d_ws, d_y1, n_out1, s1};
                    ok = q8::gemm_grp_segmented(&seg, 1, n_in, d_act, n, gsize, q8::Epilogue::Store, st);
                }
                if (!ok) fail("NVFP4 direct prefill_q8 GEMM failed on SM120+");
                ck(cudaStreamSynchronize(st), "sync nvfp4 sm120 gemm");
                const DiffStats st1 = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1), h_r1);
                if (st1.nans != 0 || st1.max_rel > 3.5e-2 || st1.cosine < 0.9995) {
                    std::fprintf(stderr, "FAIL NVFP4 SM120 direct GEMM G%d: rel=%.4e cos=%.6f\n",
                                 gsize, st1.max_rel, st1.cosine);
                    std::exit(1);
                }
                cudaFree(d_act);
                cudaFree(d_wc);
                cudaFree(d_ws);
            }
        } else {
            // SM80..SM89 (Ampere / Ada): full DenseTc::mul, DenseTc::mul_pair, prepared_act & 0 B Decode VRAM.
            if (!DenseTc::is_q8_requant_type(40) || !dtc.supported(40, n_in, n_out1, n)) {
                fail("DenseTc::supported(40) expected true on SM80..SM89 with override(1) & nvfp4_ada OFF");
            }
            if (dtc.supported(40, 128, n_out1, n) || dtc.supported(40, n_in, 16, n) || dtc.supported(40, n_in, n_out1, 16)) {
                fail("DenseTc::supported(40) boundary rejection failed");
            }

            // 0 B permanent Decode VRAM via note(40) + reserve().
            {
                DenseTc dtc_kept(true);
                dtc_kept.note(40, 6656, 4096);
                dtc_kept.reserve(256);
                if (dtc_kept.has_scratch() || dtc_kept.q8_act_bytes() != 0 || dtc_kept.q8_req_bytes() != 0) {
                    fail("DenseTc::note(40) + reserve() must allocate 0 permanent VRAM");
                }
            }

            for (int gsize : {32, 256}) {
                q8::q8_prefill_grp_override(gsize);
                if (DenseTc::effective_q8_requant_grp(40, n_in, n) != gsize) {
                    fail("DenseTc::effective_q8_requant_grp(40) mismatch");
                }

                // (1) DenseTc::mul (unscaled; caller applies scale = s1, matching Engine::lin_raw + Engine::lin).
                if (!dtc.mul(nullptr, 40, d_w1, n_in, n_out1, d_x, d_y1, n, st)) {
                    fail("DenseTc::mul(40) failed");
                }
                ck(cudaStreamSynchronize(st), "sync nvfp4 mul");
                auto h_got1 = d_download(d_y1, static_cast<size_t>(n) * n_out1);
                for (float& v : h_got1) v *= s1;
                const DiffStats st_m = compare_vec(h_got1, h_r1);
                if (st_m.nans != 0 || st_m.max_rel > 3.5e-2 || st_m.cosine < 0.9995) {
                    std::fprintf(stderr, "FAIL DenseTc::mul(NVFP4 G%d): rel=%.4e cos=%.6f\n",
                                 gsize, st_m.max_rel, st_m.cosine);
                    std::exit(1);
                }

                // (2) DenseTc::mul_pair with non-unit scales (s1 = 0.00125f, s2 = 0.0025f).
                if (!dtc.mul_pair(nullptr, 40, d_w1, s1, n_out1, 40, d_w2, s2, n_out2,
                                  n_in, d_x, d_y1, d_y2, n, st)) {
                    fail("DenseTc::mul_pair(40, 40) failed");
                }
                ck(cudaStreamSynchronize(st), "sync nvfp4 mul_pair");
                const DiffStats st_p1 = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1), h_r1);
                const DiffStats st_p2 = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2), h_r2);
                if (st_p1.nans != 0 || st_p1.max_rel > 3.5e-2 || st_p1.cosine < 0.9995 ||
                    st_p2.nans != 0 || st_p2.max_rel > 3.5e-2 || st_p2.cosine < 0.9995) {
                    std::fprintf(stderr, "FAIL DenseTc::mul_pair(NVFP4 G%d): rel=(%.4e,%.4e) cos=(%.6f,%.6f)\n",
                                 gsize, st_p1.max_rel, st_p2.max_rel, st_p1.cosine, st_p2.cosine);
                    std::exit(1);
                }

                // (3) MuseGlimmer prepared_act path (prepare_q8_requant_act + mul_pair_q8_requant_prepared_act
                //     + mul_q8_requant_prepared_act with scale = 0.00125f).
                void* q8_act = dtc.prepare_q8_requant_act(n, n_in, gsize, st);
                if (!q8_act) fail("prepare_q8_requant_act for NVFP4 returned nullptr");
                q8::quantize_f32_grp(d_x, n, n_in, n_in, gsize, q8_act, st);
                if (!dtc.mul_pair_q8_requant_prepared_act(40, d_w1, s1, n_out1, 40, d_w2, s2, n_out2,
                                                          n_in, d_y1, d_y2, n, gsize, st)) {
                    fail("mul_pair_q8_requant_prepared_act(NVFP4) failed");
                }
                if (!dtc.mul_q8_requant_prepared_act(40, d_w1, s1, n_in, n_out1, d_y1, n, gsize, st)) {
                    fail("mul_q8_requant_prepared_act(NVFP4) failed");
                }
                ck(cudaStreamSynchronize(st), "sync nvfp4 prepared_act");
                const DiffStats st_pa1 = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1), h_r1);
                const DiffStats st_pa2 = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2), h_r2);
                if (st_pa1.nans != 0 || st_pa1.max_rel > 3.5e-2 || st_pa1.cosine < 0.9995 ||
                    st_pa2.nans != 0 || st_pa2.max_rel > 3.5e-2 || st_pa2.cosine < 0.9995) {
                    std::fprintf(stderr, "FAIL prepared_act(NVFP4 G%d): rel=(%.4e,%.4e) cos=(%.6f,%.6f)\n",
                                 gsize, st_pa1.max_rel, st_pa2.max_rel, st_pa1.cosine, st_pa2.cosine);
                    std::exit(1);
                }

                dtc.release();
                if (dtc.has_scratch() || dtc.q8_req_bytes() != 0 || dtc.q8_act_bytes() != 0) {
                    fail("DenseTc::release() must free 100% of NVFP4 q8_requant scratch");
                }
            }
        }

        cudaFree(d_x);
        cudaFree(d_w1);
        cudaFree(d_w2);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);

        q8::q8_prefill_grp_override(-1);
        nvfp4_ada::set_override(-1);
        DenseTc::q8_requant_override(-1);
    }

    std::printf("[PASS] (9) NVFP4 (type=40) G32/G128/G256 parity (cols=768/6656), edge guards, GEMM & precedence\n");
}

// ============================================================================
// Test 10: IQ1_S (19) & IQ1_M (29) full parity + SMEM/FastDiv 0-ULP parity across all 13 types
//          (ng = 1, 16, 26, 78 -> cols = 256, 4096, 6656, 19968; G32/G128/G256; NaN/Inf/0; DenseTc GEMM)
// ============================================================================
void test_iq1_and_fastdiv_smem_parity(cublasHandle_t blas, std::mt19937& rng, cudaStream_t st) {
    auto verify_cpu_quant_parity = [&](int ty, int gsize, int64_t total_rows, int64_t row0, int64_t rows,
                                       int64_t cols, bool check_2b_offset) {
        const int64_t ng = cols / gsize;
        const int64_t sc_ld = q8::scale_plane_ld(rows);
        const size_t sc_bytes = q8::scale_plane_bytes_grp(rows, cols, gsize);

        const auto hw = make_synth_blocks(ty, total_rows, cols, rng);
        const auto h_ref = ref_dequant_cpu_rows(ty, hw, row0, rows, cols);

        uint8_t* d_w = d_upload(hw);
        int8_t* d_codes = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
        uint16_t* d_sc = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));

        ck(cudaMemsetAsync(d_sc, 0x7e, sc_bytes, st), "poison t10 sc");
        req::dequant_to_q8_planes_grp(ty, d_w, row0, rows, cols, gsize, d_codes, d_sc, st);
        ck(cudaStreamSynchronize(st), "sync t10 dequant");

        const auto h_codes = d_download(d_codes, static_cast<size_t>(rows * cols));
        const auto h_sc = d_download(d_sc, static_cast<size_t>(ng * sc_ld));

        // Verify tail padding [rows, sc_ld) is strictly zero.
        for (int64_t gi = 0; gi < ng; ++gi) {
            for (int64_t r = rows; r < sc_ld; ++r) {
                if (h_sc[static_cast<size_t>(gi * sc_ld + r)] != 0u) {
                    std::fprintf(stderr, "FAIL t10 tail zero (G%d %s cols=%lld): gi=%lld r=%lld val=0x%04x\n",
                                 gsize, type_name(ty), (long long) cols, (long long) gi, (long long) r,
                                 h_sc[static_cast<size_t>(gi * sc_ld + r)]);
                    std::exit(1);
                }
            }
        }

        // Exact scale & code parity against CPU dequant + quantize for requantized paths,
        // and reconstructed FP32 parity for all paths (including G32 zero-requant types 16/18/21/23).
        const bool is_zero_req = (gsize == 32) && (ty == 16 || ty == 18 || ty == 21 || ty == 23);
        std::vector<float> h_got(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t gi = 0; gi < ng; ++gi) {
                const uint16_t got_sc_bits = h_sc[static_cast<size_t>(gi * sc_ld + r)];
                const float d = h_bits_to_f(got_sc_bits);
                if (!std::isfinite(d)) fail("non-finite scale in t10");
                if (!is_zero_req) {
                    float amax = 0.0f;
                    for (int j = 0; j < gsize; ++j) {
                        const float v = h_ref[static_cast<size_t>(r * cols + gi * gsize + j)];
                        amax = std::max(amax, std::isfinite(v) ? std::fabs(v) : 0.0f);
                    }
                    const float scale_f = std::min(amax * (1.0f / 127.0f), 65504.0f);
                    const uint16_t exp_sc_bits = f2h_bits(scale_f);
                    if (got_sc_bits != exp_sc_bits) {
                        std::fprintf(stderr,
                                     "FAIL t10 scale bit mismatch (G%d %s cols=%lld r=%lld gi=%lld): got=0x%04x exp=0x%04x\n",
                                     gsize, type_name(ty), (long long) cols, (long long) r, (long long) gi,
                                     got_sc_bits, exp_sc_bits);
                        std::exit(1);
                    }
                    const float df = h_bits_to_f(exp_sc_bits);
                    const float id = (df > 0.0f && std::isfinite(df)) ? (1.0f / df) : 0.0f;
                    for (int j = 0; j < gsize; ++j) {
                        const size_t idx = static_cast<size_t>(r * cols + gi * gsize + j);
                        const float v = std::isfinite(h_ref[idx]) ? h_ref[idx] : 0.0f;
                        const float qf = std::min(std::max(std::rintf(v * id), -127.0f), 127.0f);
                        const int exp_q = static_cast<int>(qf);
                        const int got_q = static_cast<int>(h_codes[idx]);
                        if (std::abs(got_q - exp_q) > 1) {
                            std::fprintf(stderr,
                                         "FAIL t10 code mismatch (G%d %s cols=%lld r=%lld gi=%lld j=%d): got=%d exp=%d\n",
                                         gsize, type_name(ty), (long long) cols, (long long) r, (long long) gi, j,
                                         got_q, exp_q);
                            std::exit(1);
                        }
                        h_got[idx] = d * static_cast<float>(h_codes[idx]);
                    }
                } else {
                    for (int j = 0; j < gsize; ++j) {
                        const size_t idx = static_cast<size_t>(r * cols + gi * gsize + j);
                        h_got[idx] = d * static_cast<float>(h_codes[idx]);
                    }
                }
            }
        }
        const DiffStats s = compare_vec(h_got, h_ref);
        const double rel_lim = is_zero_req ? 2.0e-3 : ((gsize == 32) ? 1.5e-2 : 2.5e-2);
        const double cos_lim = is_zero_req ? 0.9999 : ((gsize == 32) ? 0.9995 : 0.9990);
        if (s.nans != 0 || s.max_rel > rel_lim || s.cosine < cos_lim) {
            std::fprintf(stderr, "FAIL t10 reconstruct (G%d %s %lldx%lld): nans=%d rel=%.4e cos=%.6f\n",
                         gsize, type_name(ty), (long long) rows, (long long) cols, s.nans, s.max_rel, s.cosine);
            std::exit(1);
        }

        if (check_2b_offset) {
            uint8_t* d_w_off = d_alloc<uint8_t>(hw.size() + 4);
            ck(cudaMemcpy(d_w_off + 2, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D t10 blocks+2");
            int8_t* d_codes2 = d_alloc<int8_t>(static_cast<size_t>(rows * cols));
            uint16_t* d_sc2 = d_alloc<uint16_t>(sc_bytes / sizeof(uint16_t));
            ck(cudaMemsetAsync(d_sc2, 0x7e, sc_bytes, st), "poison t10 sc2");
            req::dequant_to_q8_planes_grp(ty, d_w_off + 2, row0, rows, cols, gsize, d_codes2, d_sc2, st);
            ck(cudaStreamSynchronize(st), "sync t10 +2");
            const auto h_codes2 = d_download(d_codes2, static_cast<size_t>(rows * cols));
            const auto h_sc2 = d_download(d_sc2, static_cast<size_t>(ng * sc_ld));
            if (std::memcmp(h_codes.data(), h_codes2.data(), h_codes.size()) != 0 ||
                std::memcmp(h_sc.data(), h_sc2.data(), h_sc.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL t10 2-byte aligned parity (G%d %s cols=%lld)\n",
                             gsize, type_name(ty), (long long) cols);
                std::exit(1);
            }
            cudaFree(d_w_off);
            cudaFree(d_codes2);
            cudaFree(d_sc2);
        }

        cudaFree(d_w);
        cudaFree(d_codes);
        cudaFree(d_sc);
    };

    // (10a) IQ1_S (19) & IQ1_M (29) across G32, G128, G256 and power-of-2 + non-power-of-2 cols (ng=1, 16, 26, 78).
    for (int ty : kReqTypes1Bit) {
        for (int gsize : {32, 128, 256}) {
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/256, true);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/40, /*row0=*/3, /*rows=*/35, /*cols=*/4096, false);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/6656, true);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/20, /*row0=*/2, /*rows=*/17, /*cols=*/19968, false);
        }
    }

    // (10b) SMEM-staged IQ3_S (21), IQ3_XXS (18), hoisted Q3_K (11) & all 13 types across ng=1, 16, 26, 78.
    for (int ty : {11, 18, 21}) {
        for (int gsize : {32, 128, 256}) {
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/256, true);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/40, /*row0=*/3, /*rows=*/35, /*cols=*/4096, false);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/140, /*row0=*/5, /*rows=*/131, /*cols=*/6656, true);
            verify_cpu_quant_parity(ty, gsize, /*total_rows=*/24, /*row0=*/3, /*rows=*/19, /*cols=*/19968, true);
        }
    }
    for (int ty : kAllReqTypes) {
        verify_cpu_quant_parity(ty, 256, /*total_rows=*/20, /*row0=*/1, /*rows=*/17, /*cols=*/6656, false);
        verify_cpu_quant_parity(ty, 128, /*total_rows=*/20, /*row0=*/1, /*rows=*/17, /*cols=*/256, false);
    }

    // (10c) NaN / +Inf / -Inf / 0 / overflow (65504) scale guards on IQ1_S (19) & IQ1_M (29) across G32/G128/G256.
    for (int gsize : {32, 128, 256}) {
        for (int ty : kReqTypes1Bit) {
            const int64_t nsb_e = 5;
            const int64_t ec = nsb_e * 256;
            const size_t erb = req::row_bytes(ty, ec);
            const size_t sb_b = erb / static_cast<size_t>(nsb_e);
            std::vector<uint8_t> h_edge(erb, 0u);
            auto set_d_iq1 = [&](size_t sb_idx, uint16_t d_bits) {
                uint8_t* b = h_edge.data() + sb_idx * sb_b;
                std::memset(b, 0x5a, sb_b);
                if (ty == 19) {
                    b[0] = static_cast<uint8_t>(d_bits & 0xffu);
                    b[1] = static_cast<uint8_t>(d_bits >> 8);
                } else {
                    const uint16_t sc0 = static_cast<uint16_t>(0x05a5u | ((d_bits & 0x000Fu) << 12));
                    const uint16_t sc1 = static_cast<uint16_t>(0x05a5u | ((d_bits & 0x00F0u) << 8));
                    const uint16_t sc2 = static_cast<uint16_t>(0x05a5u | ((d_bits & 0x0F00u) << 4));
                    const uint16_t sc3 = static_cast<uint16_t>(0x05a5u | (d_bits & 0xF000u));
                    b[48] = static_cast<uint8_t>(sc0 & 0xffu); b[49] = static_cast<uint8_t>(sc0 >> 8);
                    b[50] = static_cast<uint8_t>(sc1 & 0xffu); b[51] = static_cast<uint8_t>(sc1 >> 8);
                    b[52] = static_cast<uint8_t>(sc2 & 0xffu); b[53] = static_cast<uint8_t>(sc2 >> 8);
                    b[54] = static_cast<uint8_t>(sc3 & 0xffu); b[55] = static_cast<uint8_t>(sc3 >> 8);
                }
            };
            // sb 0: all-zero (d == 0)
            set_d_iq1(1, 0x7e00u);  // NaN
            set_d_iq1(2, 0x7c00u);  // +Inf
            set_d_iq1(3, 0xfc00u);  // -Inf
            set_d_iq1(4, 0x7bffu);  // 65504 overflow

            uint8_t* d_ew = d_upload(h_edge);
            int8_t* d_ec = d_alloc<int8_t>(static_cast<size_t>(ec));
            const size_t esc_bytes = q8::scale_plane_bytes_grp(1, ec, gsize);
            const size_t esc_n = esc_bytes / sizeof(uint16_t);
            uint16_t* d_esc = d_alloc<uint16_t>(esc_n);
            ck(cudaMemsetAsync(d_esc, 0xff, esc_bytes, st), "poison iq1 edge sc");
            req::dequant_to_q8_planes_grp(ty, d_ew, 0, 1, ec, gsize, d_ec, d_esc, st);
            ck(cudaStreamSynchronize(st), "sync iq1 edge");

            const auto h_ec = d_download(d_ec, static_cast<size_t>(ec));
            const auto h_esc = d_download(d_esc, esc_n);
            const int64_t sc_ld = q8::scale_plane_ld(1);
            const int64_t ng = ec / gsize;
            for (size_t i = 0; i < h_esc.size(); ++i) {
                if (!std::isfinite(h_bits_to_f(h_esc[i]))) {
                    std::fprintf(stderr, "FAIL iq1 edge finite guard (G%d %s): idx=%zu bits=0x%04x\n",
                                 gsize, type_name(ty), i, h_esc[i]);
                    std::exit(1);
                }
            }
            const int64_t grps_per_sb = 256 / gsize;
            for (int64_t sbi = 0; sbi <= 3; ++sbi) {
                for (int64_t k = sbi * 256; k < (sbi + 1) * 256; ++k) {
                    if (h_ec[static_cast<size_t>(k)] != 0) {
                        std::fprintf(stderr, "FAIL iq1 zero/NaN/Inf code != 0 (G%d %s sb=%lld k=%lld val=%d)\n",
                                     gsize, type_name(ty), (long long) sbi, (long long) k, (int) h_ec[static_cast<size_t>(k)]);
                        std::exit(1);
                    }
                }
                for (int64_t j = 0; j < grps_per_sb; ++j) {
                    const int64_t gi = sbi * grps_per_sb + j;
                    if (gi < ng && h_esc[static_cast<size_t>(gi * sc_ld)] != 0u) {
                        std::fprintf(stderr, "FAIL iq1 zero/NaN/Inf scale != 0 (G%d %s gi=%lld bits=0x%04x)\n",
                                     gsize, type_name(ty), (long long) gi, h_esc[static_cast<size_t>(gi * sc_ld)]);
                        std::exit(1);
                    }
                }
            }
            cudaFree(d_ew);
            cudaFree(d_ec);
            cudaFree(d_esc);
        }
    }

    // (10d) IQ1_S (19) & IQ1_M (29) G=32 policy pin + end-to-end DenseTc::mul & mixed mul_pair under G=256.
    DenseTc::q8_requant_override(1);
    DenseTc dtc;
    for (int gsize : {32, 128, 256}) {
        q8::q8_prefill_grp_override(gsize);
        const int n = 131, n_in = 6656, n_out = 512;
        for (int ty : kReqTypes1Bit) {
            if (!DenseTc::is_q8_requant_type(ty) || !dtc.supported(ty, n_in, n_out, n) ||
                DenseTc::effective_q8_requant_grp(ty, n_in, n) != 32) {
                std::fprintf(stderr,
                             "FAIL DenseTc G=32 pin check under grp=%d (%s): got=%d\n",
                             gsize, type_name(ty), DenseTc::effective_q8_requant_grp(ty, n_in, n));
                std::exit(1);
            }
        }
        if (gsize == 128) continue;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.5f);
        float* d_x = d_upload(hx);
        float* d_y = d_alloc<float>(static_cast<size_t>(n) * n_out);
        float* d_ref = d_alloc<float>(static_cast<size_t>(n) * n_out);
        for (int ty : kReqTypes1Bit) {
            const auto hw = make_synth_blocks(ty, n_out, n_in, rng);
            uint8_t* d_w = d_upload(hw);
            if (!dtc.mul(nullptr, ty, d_w, n_in, n_out, d_x, d_y, n, st)) {
                std::fprintf(stderr, "FAIL DenseTc::mul grp=%d (%s)\n", gsize, type_name(ty));
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync iq1 mul");
            ref_gemm_f32_from_host_blocks(blas, ty, hw, n_in, n_out, d_x, n, 1.0f, d_ref, st);
            const DiffStats s = compare_vec(d_download(d_y, static_cast<size_t>(n) * n_out),
                                            d_download(d_ref, static_cast<size_t>(n) * n_out));
            if (s.nans != 0 || s.cosine < 0.9995 || s.max_rel > 2.5e-2) {
                std::fprintf(stderr, "FAIL DenseTc::mul grp=%d (%s 6656): nans=%d rel=%.4e cos=%.6f\n",
                             gsize, type_name(ty), s.nans, s.max_rel, s.cosine);
                std::exit(1);
            }
            cudaFree(d_w);
        }
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(d_ref);
    }

    // Mixed mul_pair under explicit G=256: IQ3_S(21)+IQ1_S(19) and Q3_K(11)+IQ1_M(29) in both orders
    // must keep G=32 activation layout (never silently upgrading IQ1_S/IQ1_M into G=256).
    {
        q8::q8_prefill_grp_override(256);
        const int n = 131, n_in = 6656, n_out1 = 260, n_out2 = 388;
        const float s1 = 0.75f, s2 = 1.25f;
        const auto hx = make_randn(static_cast<size_t>(n) * n_in, rng, 0.5f);
        float* d_x = d_upload(hx);
        float* d_y1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_y2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);
        float* d_r1 = d_alloc<float>(static_cast<size_t>(n) * n_out1);
        float* d_r2 = d_alloc<float>(static_cast<size_t>(n) * n_out2);

        const int mixed_pairs[4][2] = {{21, 19}, {19, 21}, {11, 29}, {29, 11}};
        const size_t expect_g32_act = q8::act_bytes_grp(n, n_in, 32);
        for (const auto& pr : mixed_pairs) {
            DenseTc dtc_pair;
            const auto hw1 = make_synth_blocks(pr[0], n_out1, n_in, rng);
            const auto hw2 = make_synth_blocks(pr[1], n_out2, n_in, rng);
            uint8_t* d_w1 = d_upload(hw1);
            uint8_t* d_w2 = d_upload(hw2);
            if (!dtc_pair.mul_pair(nullptr, pr[0], d_w1, s1, n_out1, pr[1], d_w2, s2, n_out2,
                                   n_in, d_x, d_y1, d_y2, n, st)) {
                std::fprintf(stderr, "FAIL mixed IQ1 mul_pair (%s + %s)\n", type_name(pr[0]), type_name(pr[1]));
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync mixed iq1 mul_pair");
            if (dtc_pair.q8_act_bytes() != expect_g32_act) {
                std::fprintf(stderr,
                             "FAIL mixed IQ1 mul_pair (%s + %s) did not pin G=32 act bytes: got=%zu exp=%zu\n",
                             type_name(pr[0]), type_name(pr[1]), dtc_pair.q8_act_bytes(), expect_g32_act);
                std::exit(1);
            }
            ref_gemm_f32_from_host_blocks(blas, pr[0], hw1, n_in, n_out1, d_x, n, s1, d_r1, st);
            ref_gemm_f32_from_host_blocks(blas, pr[1], hw2, n_in, n_out2, d_x, n, s2, d_r2, st);
            const DiffStats sa = compare_vec(d_download(d_y1, static_cast<size_t>(n) * n_out1),
                                             d_download(d_r1, static_cast<size_t>(n) * n_out1));
            const DiffStats sb = compare_vec(d_download(d_y2, static_cast<size_t>(n) * n_out2),
                                             d_download(d_r2, static_cast<size_t>(n) * n_out2));
            if (sa.nans != 0 || sa.cosine < 0.9995 || sa.max_rel > 2.5e-2 ||
                sb.nans != 0 || sb.cosine < 0.9995 || sb.max_rel > 2.5e-2) {
                std::fprintf(stderr,
                             "FAIL mixed IQ1 mul_pair (%s + %s): rel=(%.4e,%.4e) cos=(%.6f,%.6f) nans=(%d,%d)\n",
                             type_name(pr[0]), type_name(pr[1]), sa.max_rel, sb.max_rel,
                             sa.cosine, sb.cosine, sa.nans, sb.nans);
                std::exit(1);
            }
            dtc_pair.release();
            cudaFree(d_w1);
            cudaFree(d_w2);
        }
        cudaFree(d_x);
        cudaFree(d_y1);
        cudaFree(d_y2);
        cudaFree(d_r1);
        cudaFree(d_r2);
    }
    dtc.release();
    q8::q8_prefill_grp_override(-1);
    DenseTc::q8_requant_override(-1);
    std::printf("[PASS] (10) IQ1_S(19)/IQ1_M(29) G=32 pin, mixed mul_pair, parity & guards + SMEM/FastDiv 0-ULP parity across all 13 types (ng=1,16,26,78)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("dense_q8_requant_test: no CUDA GPU (SKIP)\n");
        return 77;
    }
    if (!q8::q8_tc_device_supported()) {
        std::printf("dense_q8_requant_test: GPU < SM80 (SKIP)\n");
        return 77;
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
    test_3bit_2bit_formats_unit(rng, st);
    test_3bit_2bit_dense_tc_gemm(blas, rng, st);
    test_nvfp4_q8_requant(blas, rng, st);
    test_iq1_and_fastdiv_smem_parity(blas, rng, st);

    cublasDestroy(blas);
    ck(cudaStreamDestroy(st), "destroy stream");
    std::printf("dense_q8_requant_test: ALL PASS\n");
    return 0;
}
