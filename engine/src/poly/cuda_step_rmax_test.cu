// src/poly/cuda_step_rmax_test.cu - Real-GPU parity & CUDA Graph test suite for opt-in wide
// R=128/256 batch width (STRATA_POLY_CUDA_STEP_RMAX):
//   1. prefill_q8::mmvq_multi & mmvq_swiglu_q8_1 at ncols = 65, 128, 192, 256: 0-ULP bit-exact vs 64-col chunked baseline
//   2. q4_gr_planes_down_silu_q8 + q4_gr_planes_up_gate_mean_q8 at rows = 128, 256 vs 64-row reference
//   3. q4_gdn_decode_fused_seqs_indirect, q4_ple_conv_res_seqs_indirect, q4_scatter_draft_h_indirect at
//      R = 128 (64 seqs x 2 rows, 128 seqs x 1 row) and R = 256 (64 seqs x 4 rows, 128 seqs x 2 rows)
//      vs per-seq reference + CUDA Graph 3x replay bit-exact with swapped Q4StepIndirectMeta.
#include "cuda_step_r64.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gr_planes_mma.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace poly = strata::poly;
namespace q8 = strata::poly::prefill_q8;

namespace {

struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

struct alignas(4) BlockQ8_1 {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "Q8_1 block size");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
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

double u01(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }

float randn(std::mt19937& rng, float sd = 0.5f) {
    const double u = u01(rng), v = u01(rng);
    return static_cast<float>(sd * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 0.5f) {
    std::vector<float> out(n);
    for (float& x : out) x = randn(rng, sd);
    return out;
}

void make_q8_0(const std::vector<float>& wf, int64_t rows, int64_t cols, std::vector<BlockQ8_0>& out) {
    const int64_t nb = cols / 32;
    out.resize(static_cast<size_t>(rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &wf[static_cast<size_t>(r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax / 127.0f;
            const __half dh = __float2half(d);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            BlockQ8_0 blk{};
            std::memcpy(&blk.d, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = static_cast<int8_t>(q);
            }
            out[static_cast<size_t>(r * nb + b)] = blk;
        }
    }
}

uint8_t* make_device_q8_planes(int n_out, int n_in, std::mt19937& rng, cudaStream_t st) {
    std::vector<BlockQ8_0> wb;
    make_q8_0(make_randn(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), rng, 0.4f), n_out, n_in, wb);
    const size_t bytes = q8::q8_planes_bytes(n_out, n_in);
    uint8_t* d_pln = d_alloc<uint8_t>(bytes);
    uint8_t* d_tmp = d_alloc<uint8_t>(bytes);
    ck(cudaMemcpy(d_pln, wb.data(), bytes, cudaMemcpyHostToDevice), "q8_0 upload");
    if (!q8::repack_q8_0_to_planes_inplace(d_pln, n_out, n_in, d_tmp, bytes, st)) {
        fail("repack_q8_0_to_planes_inplace failed");
    }
    ck(cudaStreamSynchronize(st), "sync repack");
    cudaFree(d_tmp);
    return d_pln;
}

void check_bit_exact_f32(const std::vector<float>& ref, const std::vector<float>& got, const char* tag) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL (%s): size mismatch %zu vs %zu\n", tag, ref.size(), got.size());
        std::exit(1);
    }
    size_t diffs = 0;
    float worst = 0.0f;
    size_t first_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (a != b) {
            if (diffs == 0) first_idx = i;
            ++diffs;
            worst = std::max(worst, std::fabs(ref[i] - got[i]));
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL (%s): %zu bit diffs (first idx=%zu ref=%.9g got=%.9g worst=%.3e)\n",
                     tag, diffs, first_idx, ref[first_idx], got[first_idx], worst);
        std::exit(1);
    }
}

void check_bit_exact_bytes(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, const char* tag) {
    if (ref.size() != got.size() || std::memcmp(ref.data(), got.data(), ref.size()) != 0) {
        size_t first = 0;
        const size_t n = std::min(ref.size(), got.size());
        while (first < n && ref[first] == got[first]) ++first;
        std::fprintf(stderr, "FAIL (%s): byte mismatch at offset %zu (sizes %zu vs %zu)\n",
                     tag, first, ref.size(), got.size());
        std::exit(1);
    }
}

// ---- Test 1: 1-pass wide prefill_q8::mmvq_multi & mmvq_swiglu_q8_1 (ncols = 65, 128, 192, 256) ----
void test_q8p_wide_1pass(int dev, std::mt19937& rng, cudaStream_t st) {
    q8::q8p_wide_tc_override(1);
    q8::warmup_wide_tc(dev);

    constexpr int kIn = 2048;
    constexpr int kMaxCols = 256;
    constexpr int kOuts[3] = {260, 384, 512};
    constexpr float kScales[3] = {1.0f, 0.75f, 1.25f};

    std::vector<float> h_x = make_randn(static_cast<size_t>(kMaxCols) * kIn, rng, 0.6f);
    float* d_x = d_upload(h_x);
    const size_t xq_row_b = strata::kernels::native_q8_1_bytes(kIn);
    uint8_t* d_xq = d_alloc<uint8_t>(static_cast<size_t>(kMaxCols) * xq_row_b);
    strata::kernels::native_quantize_q8_1(d_x, d_xq, kIn * kMaxCols, 1, st);
    ck(cudaStreamSynchronize(st), "quantize x");

    uint8_t* d_w[3] = {
        make_device_q8_planes(kOuts[0], kIn, rng, st),
        make_device_q8_planes(kOuts[1], kIn, rng, st),
        make_device_q8_planes(kOuts[2], kIn, rng, st),
    };
    float* d_y_ref[3] = {};
    float* d_y_got[3] = {};
    for (int m = 0; m < 3; ++m) {
        d_y_ref[m] = d_alloc<float>(static_cast<size_t>(kMaxCols) * kOuts[m]);
        d_y_got[m] = d_alloc<float>(static_cast<size_t>(kMaxCols) * kOuts[m]);
    }

    const int ncols_list[] = {65, 128, 192, 256};
    for (int nc : ncols_list) {
        q8::DecodeMat m_ref[3], m_got[3];
        for (int m = 0; m < 3; ++m) {
            m_ref[m] = {d_w[m], d_y_ref[m], kOuts[m], kScales[m]};
            m_got[m] = {d_w[m], d_y_got[m], kOuts[m], kScales[m]};
            ck(cudaMemsetAsync(d_y_ref[m], 0, static_cast<size_t>(nc) * kOuts[m] * sizeof(float), st), "zero ref");
            ck(cudaMemsetAsync(d_y_got[m], 0, static_cast<size_t>(nc) * kOuts[m] * sizeof(float), st), "zero got");
        }

        // Baseline: rmax=64 -> chunked 64-col calls
        poly::cuda_step_rmax_override(64);
        q8::mmvq_multi(m_ref, 3, d_xq, kIn, nc, st);
        // 1-pass wide: rmax=256 -> single multi-CTA-x launch
        poly::cuda_step_rmax_override(256);
        q8::mmvq_multi(m_got, 3, d_xq, kIn, nc, st);
        ck(cudaStreamSynchronize(st), "sync mmvq_multi");

        for (int m = 0; m < 3; ++m) {
            char tag[128];
            std::snprintf(tag, sizeof(tag), "mmvq_multi[mat=%d,nc=%d]", m, nc);
            check_bit_exact_f32(d_download(d_y_ref[m], static_cast<size_t>(nc) * kOuts[m]),
                                d_download(d_y_got[m], static_cast<size_t>(nc) * kOuts[m]), tag);
        }
    }

    // SwiGLU + Q8_1 fused kernel parity at ncols = 65, 128, 192, 256
    constexpr int kSwiOut = 512;
    const size_t swi_row_b = strata::kernels::native_q8_1_bytes(kSwiOut);
    uint8_t* d_gate = make_device_q8_planes(kSwiOut, kIn, rng, st);
    uint8_t* d_up = make_device_q8_planes(kSwiOut, kIn, rng, st);
    uint8_t* d_swi_ref = d_alloc<uint8_t>(static_cast<size_t>(kMaxCols) * swi_row_b);
    uint8_t* d_swi_got = d_alloc<uint8_t>(static_cast<size_t>(kMaxCols) * swi_row_b);

    // Default-OFF (rmax=64) must refuse ncols=65
    poly::cuda_step_rmax_override(64);
    if (q8::mmvq_swiglu_q8_1(d_gate, 1.0f, d_up, 1.0f, d_xq, d_swi_got, kIn, kSwiOut, 65, 7.0f, st)) {
        fail("mmvq_swiglu_q8_1 must return false at ncols=65 when rmax=64");
    }

    for (int nc : ncols_list) {
        const float g_sc = (nc == 192) ? 0.85f : 1.0f;
        const float u_sc = (nc == 192) ? 1.15f : 1.0f;
        ck(cudaMemsetAsync(d_swi_ref, 0, static_cast<size_t>(nc) * swi_row_b, st), "zero swi ref");
        ck(cudaMemsetAsync(d_swi_got, 0, static_cast<size_t>(nc) * swi_row_b, st), "zero swi got");

        // Reference: explicit 64-col chunks at rmax=64
        poly::cuda_step_rmax_override(64);
        for (int c0 = 0; c0 < nc; c0 += 64) {
            const int cm = std::min(64, nc - c0);
            if (!q8::mmvq_swiglu_q8_1(d_gate, g_sc, d_up, u_sc,
                                      d_xq + static_cast<size_t>(c0) * xq_row_b,
                                      d_swi_ref + static_cast<size_t>(c0) * swi_row_b,
                                      kIn, kSwiOut, cm, 7.0f, st)) {
                fail("chunked-64 reference mmvq_swiglu_q8_1 failed");
            }
        }
        // 1-pass wide at rmax=256
        poly::cuda_step_rmax_override(256);
        if (!q8::mmvq_swiglu_q8_1(d_gate, g_sc, d_up, u_sc, d_xq, d_swi_got, kIn, kSwiOut, nc, 7.0f, st)) {
            fail("1-pass wide mmvq_swiglu_q8_1 returned false");
        }
        ck(cudaStreamSynchronize(st), "sync mmvq_swiglu_q8_1");

        char tag[128];
        std::snprintf(tag, sizeof(tag), "mmvq_swiglu_q8_1[nc=%d]", nc);
        check_bit_exact_bytes(d_download(d_swi_ref, static_cast<size_t>(nc) * swi_row_b),
                              d_download(d_swi_got, static_cast<size_t>(nc) * swi_row_b), tag);
    }

    poly::cuda_step_rmax_override(-1);
    q8::q8p_wide_tc_override(-1);
    for (int m = 0; m < 3; ++m) {
        cudaFree(d_w[m]);
        cudaFree(d_y_ref[m]);
        cudaFree(d_y_got[m]);
    }
    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_swi_ref);
    cudaFree(d_swi_got);
    cudaFree(d_x);
    cudaFree(d_xq);
    std::printf("[PASS] (1) prefill_q8::mmvq_multi & mmvq_swiglu_q8_1 wide 1-pass (ncols=65,128,192,256): 0-ULP bit-exact\n");
}

// ---- Test 2: Wide GR Planes MMA (rows = 128, 256 vs 64-row reference) ----
void test_gr_planes_mma_wide(int dev, std::mt19937& rng, cudaStream_t st) {
    if (!poly::q4_gr_planes_mma_warmup(dev)) {
        fail("q4_gr_planes_mma_warmup failed on SM80+");
    }

    constexpr int kEmbd = 2048;
    constexpr int kHc = 4;
    constexpr int kHcDim = kEmbd * kHc;  // 8192
    constexpr int kHcLr = 256;
    constexpr int kDownOut = kHcLr + kHc;  // 260
    constexpr int kMaxRows = 256;

    const size_t xn_q8_row = strata::kernels::native_q8_1_bytes(kHcDim);
    const size_t lo_q8_row = strata::kernels::native_q8_1_bytes(kHcLr);
    const size_t mix_q8_row = strata::kernels::native_q8_1_bytes(kEmbd);

    uint8_t* d_w_down = make_device_q8_planes(kDownOut, kHcDim, rng, st);
    uint8_t* d_w_up = make_device_q8_planes(kHcDim, kHcLr, rng, st);
    std::vector<float> h_xn = make_randn(static_cast<size_t>(kMaxRows) * kHcDim, rng, 0.45f);
    float* d_xn = d_upload(h_xn);
    uint8_t* d_xn_xq = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * xn_q8_row);
    strata::kernels::native_quantize_q8_1(d_xn, d_xn_xq, kHcDim * kMaxRows, 1, st);
    ck(cudaStreamSynchronize(st), "quantize gr_xn");

    const size_t scratch_floats = static_cast<size_t>(kMaxRows) * kHcDim;
    float* d_scratch = d_alloc<float>(scratch_floats);
    float* d_lo_ref = d_alloc<float>(static_cast<size_t>(kMaxRows) * kHcLr);
    float* d_lo_got = d_alloc<float>(static_cast<size_t>(kMaxRows) * kHcLr);
    uint8_t* d_lo_q8_ref = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * lo_q8_row);
    uint8_t* d_lo_q8_got = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * lo_q8_row);
    float* d_inj_ref = d_alloc<float>(static_cast<size_t>(kMaxRows) * kHc);
    float* d_inj_got = d_alloc<float>(static_cast<size_t>(kMaxRows) * kHc);
    float* d_mix_ref = d_alloc<float>(static_cast<size_t>(kMaxRows) * kEmbd);
    float* d_mix_got = d_alloc<float>(static_cast<size_t>(kMaxRows) * kEmbd);
    uint8_t* d_mix_q8_ref = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * mix_q8_row);
    uint8_t* d_mix_q8_got = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * mix_q8_row);

    for (int rows : {128, 256}) {
        // 64-row chunked reference
        for (int c0 = 0; c0 < rows; c0 += 64) {
            const int cm = std::min(64, rows - c0);
            if (!poly::q4_gr_planes_down_silu_q8(
                    d_w_down, d_xn_xq + static_cast<size_t>(c0) * xn_q8_row,
                    d_lo_ref + static_cast<size_t>(c0) * kHcLr,
                    d_lo_q8_ref + static_cast<size_t>(c0) * lo_q8_row,
                    d_inj_ref + static_cast<size_t>(c0) * kHc,
                    d_scratch, static_cast<size_t>(cm) * kHcDim,
                    kHcDim, kHcLr, kHc, true, cm, st)) {
                fail("64-row ref q4_gr_planes_down_silu_q8 failed");
            }
            if (!poly::q4_gr_planes_up_gate_mean_q8(
                    d_w_up, d_lo_q8_ref + static_cast<size_t>(c0) * lo_q8_row,
                    d_xn + static_cast<size_t>(c0) * kHcDim,
                    d_mix_ref + static_cast<size_t>(c0) * kEmbd,
                    d_mix_q8_ref + static_cast<size_t>(c0) * mix_q8_row,
                    kEmbd, kHc, kHcLr, cm, st)) {
                fail("64-row ref q4_gr_planes_up_gate_mean_q8 failed");
            }
        }

        // Wide single call (rows = 128 or 256)
        if (!poly::q4_gr_planes_down_silu_q8(
                d_w_down, d_xn_xq, d_lo_got, d_lo_q8_got, d_inj_got,
                d_scratch, static_cast<size_t>(rows) * kHcDim,
                kHcDim, kHcLr, kHc, true, rows, st)) {
            fail("wide q4_gr_planes_down_silu_q8 failed");
        }
        if (!poly::q4_gr_planes_up_gate_mean_q8(
                d_w_up, d_lo_q8_got, d_xn, d_mix_got, d_mix_q8_got,
                kEmbd, kHc, kHcLr, rows, st)) {
            fail("wide q4_gr_planes_up_gate_mean_q8 failed");
        }
        ck(cudaStreamSynchronize(st), "sync gr_planes_mma wide");

        char tag[128];
        std::snprintf(tag, sizeof(tag), "gr_down_lo[rows=%d]", rows);
        check_bit_exact_f32(d_download(d_lo_ref, static_cast<size_t>(rows) * kHcLr),
                            d_download(d_lo_got, static_cast<size_t>(rows) * kHcLr), tag);
        std::snprintf(tag, sizeof(tag), "gr_down_lo_q8[rows=%d]", rows);
        check_bit_exact_bytes(d_download(d_lo_q8_ref, static_cast<size_t>(rows) * lo_q8_row),
                              d_download(d_lo_q8_got, static_cast<size_t>(rows) * lo_q8_row), tag);
        std::snprintf(tag, sizeof(tag), "gr_down_inj[rows=%d]", rows);
        check_bit_exact_f32(d_download(d_inj_ref, static_cast<size_t>(rows) * kHc),
                            d_download(d_inj_got, static_cast<size_t>(rows) * kHc), tag);
        std::snprintf(tag, sizeof(tag), "gr_up_mixed[rows=%d]", rows);
        check_bit_exact_f32(d_download(d_mix_ref, static_cast<size_t>(rows) * kEmbd),
                            d_download(d_mix_got, static_cast<size_t>(rows) * kEmbd), tag);
        std::snprintf(tag, sizeof(tag), "gr_up_mixed_q8[rows=%d]", rows);
        check_bit_exact_bytes(d_download(d_mix_q8_ref, static_cast<size_t>(rows) * mix_q8_row),
                              d_download(d_mix_q8_got, static_cast<size_t>(rows) * mix_q8_row), tag);
    }

    cudaFree(d_w_down);
    cudaFree(d_w_up);
    cudaFree(d_xn);
    cudaFree(d_xn_xq);
    cudaFree(d_scratch);
    cudaFree(d_lo_ref);
    cudaFree(d_lo_got);
    cudaFree(d_lo_q8_ref);
    cudaFree(d_lo_q8_got);
    cudaFree(d_inj_ref);
    cudaFree(d_inj_got);
    cudaFree(d_mix_ref);
    cudaFree(d_mix_got);
    cudaFree(d_mix_q8_ref);
    cudaFree(d_mix_q8_got);
    std::printf("[PASS] (2) q4_gr_planes_down_silu_q8 + q4_gr_planes_up_gate_mean_q8 (rows=128,256): 0-ULP bit-exact\n");
}

// ---- Test 3: Wide Device-Indirect GDN / PLE / Scatter (R=128 & R=256) + 3x CUDA Graph Replay ----
struct SegSpec {
    int seq;
    int rows;
    int snap_slot;  // -1 = no snapshot
};

void test_indirect_wide_and_graph(std::mt19937& rng, cudaStream_t st) {
    constexpr int kMaxSeqs = 128;
    constexpr int kMaxRows = 256;
    constexpr int kSDim = 128;
    constexpr int kKHeads = 4;
    constexpr int kVHeads = 8;
    constexpr int kConvDim = (2 * kKHeads + kVHeads) * kSDim;  // 2048
    constexpr int kDInner = kVHeads * kSDim;                    // 1024
    constexpr int kQgStride = kConvDim + kDInner;               // 3072
    constexpr int kPleCh = 512;
    constexpr int kPleK = 4;
    constexpr int kPleDil = 2;
    constexpr int kPleHistLen = (kPleK - 1) * kPleDil;  // 6
    constexpr size_t kDh = 1024;                        // draft hidden floats/row
    constexpr int kHnSlots = 6;                         // 1 + up to 4 draft rows + spare
    constexpr float kEps = 1e-6f;

    const size_t past_floats = static_cast<size_t>(kConvDim) * 3;
    const size_t state_floats = static_cast<size_t>(kVHeads) * kSDim * kSDim;
    const size_t ple_hist_floats = static_cast<size_t>(kPleCh) * kPleHistLen;
    const size_t hn_floats = static_cast<size_t>(kHnSlots) * kDh;

    const ptrdiff_t past_off = 0;
    const ptrdiff_t state_off = static_cast<ptrdiff_t>(past_floats);
    const ptrdiff_t ple_off = state_off + static_cast<ptrdiff_t>(state_floats);
    const ptrdiff_t hn_off = ple_off + static_cast<ptrdiff_t>(ple_hist_floats);
    const size_t seq_stride = static_cast<size_t>(hn_off) + hn_floats;
    const size_t snap_stride = static_cast<size_t>(hn_off);  // past + state + ple_hist

    const size_t xq_row_b = strata::kernels::native_q8_1_bytes(kDInner);

    // Shared layer weights & inputs
    const std::vector<float> h_qg = make_randn(static_cast<size_t>(kMaxRows) * kQgStride, rng, 0.35f);
    const std::vector<float> h_ba = make_randn(static_cast<size_t>(kMaxRows) * (2 * kVHeads), rng, 0.3f);
    const std::vector<float> h_cw = make_randn(static_cast<size_t>(kConvDim) * 4, rng, 0.25f);
    const std::vector<float> h_dt = make_randn(kVHeads, rng, 0.2f);
    std::vector<float> h_a(kVHeads);
    for (float& v : h_a) v = -0.15f - 0.1f * static_cast<float>(u01(rng));
    const std::vector<float> h_on = make_randn(kSDim, rng, 0.5f);
    const std::vector<float> h_ple_in = make_randn(static_cast<size_t>(kMaxRows) * kPleCh, rng, 0.4f);
    const std::vector<float> h_ple_g = make_randn(static_cast<size_t>(kMaxRows) * kPleCh, rng, 0.4f);
    const std::vector<float> h_ple_w = make_randn(static_cast<size_t>(kPleCh) * kPleK, rng, 0.25f);
    const std::vector<float> h_ple_h0 = make_randn(static_cast<size_t>(kMaxRows) * kPleCh, rng, 0.4f);
    const std::vector<float> h_src_h = make_randn(static_cast<size_t>(kMaxRows) * kDh, rng, 0.5f);

    // Initial per-sequence states (128 sequences)
    const std::vector<float> h_seq_init = make_randn(static_cast<size_t>(kMaxSeqs) * seq_stride, rng, 0.2f);

    float* d_qg = d_upload(h_qg);
    float* d_ba = d_upload(h_ba);
    float* d_cw = d_upload(h_cw);
    float* d_dt = d_upload(h_dt);
    float* d_a = d_upload(h_a);
    float* d_on = d_upload(h_on);
    float* d_ple_in = d_upload(h_ple_in);
    float* d_ple_g = d_upload(h_ple_g);
    float* d_ple_w = d_upload(h_ple_w);
    float* d_src_h = d_upload(h_src_h);

    float* d_qkv_tmp = d_alloc<float>(static_cast<size_t>(kMaxRows) * kConvDim);
    float* d_alpha_tmp = d_alloc<float>(static_cast<size_t>(kMaxRows) * kVHeads);
    float* d_beta_tmp = d_alloc<float>(static_cast<size_t>(kMaxRows) * kVHeads);

    float* d_seq_ref = d_alloc<float>(h_seq_init.size());
    float* d_seq_ind = d_alloc<float>(h_seq_init.size());
    float* d_snap_ref = d_alloc<float>(static_cast<size_t>(kMaxSeqs) * snap_stride);
    float* d_snap_ind = d_alloc<float>(static_cast<size_t>(kMaxSeqs) * snap_stride);

    float* d_gdn_ref = d_alloc<float>(static_cast<size_t>(kMaxRows) * kDInner);
    float* d_gdn_ind = d_alloc<float>(static_cast<size_t>(kMaxRows) * kDInner);
    uint8_t* d_xq_ref = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * xq_row_b);
    uint8_t* d_xq_ind = d_alloc<uint8_t>(static_cast<size_t>(kMaxRows) * xq_row_b);
    float* d_ple_ref = d_alloc<float>(static_cast<size_t>(kMaxRows) * kPleCh);
    float* d_ple_ind = d_alloc<float>(static_cast<size_t>(kMaxRows) * kPleCh);

    poly::Q4StepIndirectMeta* d_meta = d_alloc<poly::Q4StepIndirectMeta>(1);

    auto build_meta = [&](const std::vector<SegSpec>& segs, float* seq_base, float* snap_base) {
        poly::Q4StepIndirectMeta m{};
        m.n_gdn_segs = static_cast<int32_t>(segs.size());
        int r_cur = 0;
        for (size_t sg = 0; sg < segs.size(); ++sg) {
            m.gdn_first[sg] = static_cast<uint16_t>(r_cur);
            m.gdn_rows[sg] = static_cast<uint8_t>(segs[sg].rows);
            m.gdn_state_base[sg] = seq_base + static_cast<size_t>(segs[sg].seq) * seq_stride;
            m.gdn_snap_base[sg] = (segs[sg].snap_slot >= 0)
                                      ? (snap_base + static_cast<size_t>(segs[sg].snap_slot) * snap_stride)
                                      : nullptr;
            for (int j = 0; j < segs[sg].rows; ++j) {
                const int r = r_cur + j;
                if (r < poly::kQsaSegMaxRows) m.row_map.slot[r] = static_cast<uint8_t>(segs[sg].seq);
                m.row_chunks[r >> 6].slot[r & 63] = static_cast<uint8_t>(segs[sg].seq);
            }
            r_cur += segs[sg].rows;
        }
        return m;
    };

    auto reset_buffers = [&](int R) {
        ck(cudaMemcpyAsync(d_seq_ref, h_seq_init.data(), h_seq_init.size() * sizeof(float),
                           cudaMemcpyHostToDevice, st), "reset seq ref");
        ck(cudaMemcpyAsync(d_seq_ind, h_seq_init.data(), h_seq_init.size() * sizeof(float),
                           cudaMemcpyHostToDevice, st), "reset seq ind");
        ck(cudaMemsetAsync(d_snap_ref, 0, static_cast<size_t>(kMaxSeqs) * snap_stride * sizeof(float), st), "zero snap ref");
        ck(cudaMemsetAsync(d_snap_ind, 0, static_cast<size_t>(kMaxSeqs) * snap_stride * sizeof(float), st), "zero snap ind");
        ck(cudaMemsetAsync(d_gdn_ref, 0, static_cast<size_t>(R) * kDInner * sizeof(float), st), "zero gdn ref");
        ck(cudaMemsetAsync(d_gdn_ind, 0, static_cast<size_t>(R) * kDInner * sizeof(float), st), "zero gdn ind");
        ck(cudaMemsetAsync(d_xq_ref, 0, static_cast<size_t>(R) * xq_row_b, st), "zero xq ref");
        ck(cudaMemsetAsync(d_xq_ind, 0, static_cast<size_t>(R) * xq_row_b, st), "zero xq ind");
        ck(cudaMemcpyAsync(d_ple_ref, h_ple_h0.data(), static_cast<size_t>(R) * kPleCh * sizeof(float),
                           cudaMemcpyHostToDevice, st), "reset ple ref");
        ck(cudaMemcpyAsync(d_ple_ind, h_ple_h0.data(), static_cast<size_t>(R) * kPleCh * sizeof(float),
                           cudaMemcpyHostToDevice, st), "reset ple ind");
    };

    auto run_per_seq_ref = [&](const std::vector<SegSpec>& segs) {
        int r_cur = 0;
        for (const SegSpec& sg : segs) {
            float* sbase = d_seq_ref + static_cast<size_t>(sg.seq) * seq_stride;
            float* snbase = (sg.snap_slot >= 0)
                                ? (d_snap_ref + static_cast<size_t>(sg.snap_slot) * snap_stride)
                                : nullptr;
            const unsigned snaps = snbase ? 1u : 0u;
            poly::q4_gdn_decode_fused(
                d_qg + static_cast<size_t>(r_cur) * kQgStride,
                d_ba + static_cast<size_t>(r_cur) * (2 * kVHeads),
                d_cw,
                sbase + past_off,
                d_qkv_tmp + static_cast<size_t>(r_cur) * kConvDim,
                d_alpha_tmp + static_cast<size_t>(r_cur) * kVHeads,
                d_beta_tmp + static_cast<size_t>(r_cur) * kVHeads,
                d_dt, d_a,
                sbase + state_off,
                d_on,
                d_gdn_ref + static_cast<size_t>(r_cur) * kDInner,
                d_xq_ref + static_cast<size_t>(r_cur) * xq_row_b,
                kSDim, kVHeads, kKHeads, sg.rows, kEps, st,
                snbase ? (snbase + past_off) : nullptr,
                snbase ? (snbase + state_off) : nullptr,
                0, snaps, 0, nullptr, /*state_bf16=*/false);
            poly::q4_ple_conv_res(
                d_ple_in + static_cast<size_t>(r_cur) * kPleCh,
                d_ple_g + static_cast<size_t>(r_cur) * kPleCh,
                d_ple_w,
                sbase + ple_off,
                d_ple_ref + static_cast<size_t>(r_cur) * kPleCh,
                kPleCh, kPleK, kPleDil, sg.rows, st,
                snbase ? (snbase + ple_off) : nullptr, 0, snaps, 0, nullptr);
            for (int j = 0; j < sg.rows; ++j) {
                ck(cudaMemcpyAsync(sbase + hn_off + static_cast<size_t>(1 + j) * kDh,
                                   d_src_h + static_cast<size_t>(r_cur + j) * kDh,
                                   kDh * sizeof(float), cudaMemcpyDeviceToDevice, st), "ref hn scatter");
            }
            r_cur += sg.rows;
        }
    };

    auto verify_case = [&](int R, const char* label) {
        ck(cudaStreamSynchronize(st), label);
        char tag[160];
        std::snprintf(tag, sizeof(tag), "%s/gdn_out", label);
        check_bit_exact_f32(d_download(d_gdn_ref, static_cast<size_t>(R) * kDInner),
                            d_download(d_gdn_ind, static_cast<size_t>(R) * kDInner), tag);
        std::snprintf(tag, sizeof(tag), "%s/gdn_xq", label);
        check_bit_exact_bytes(d_download(d_xq_ref, static_cast<size_t>(R) * xq_row_b),
                              d_download(d_xq_ind, static_cast<size_t>(R) * xq_row_b), tag);
        std::snprintf(tag, sizeof(tag), "%s/ple_hidden", label);
        check_bit_exact_f32(d_download(d_ple_ref, static_cast<size_t>(R) * kPleCh),
                            d_download(d_ple_ind, static_cast<size_t>(R) * kPleCh), tag);
        std::snprintf(tag, sizeof(tag), "%s/seq_states_and_hn", label);
        check_bit_exact_f32(d_download(d_seq_ref, h_seq_init.size()),
                            d_download(d_seq_ind, h_seq_init.size()), tag);
        std::snprintf(tag, sizeof(tag), "%s/snaps", label);
        check_bit_exact_f32(d_download(d_snap_ref, static_cast<size_t>(kMaxSeqs) * snap_stride),
                            d_download(d_snap_ind, static_cast<size_t>(kMaxSeqs) * snap_stride), tag);
    };

    // Case A: R = 128 (64 seqs x 2 rows)
    {
        std::vector<SegSpec> segs;
        for (int i = 0; i < 64; ++i) segs.push_back({(i * 2 + 1) % kMaxSeqs, 2, (i & 1) ? -1 : i});
        const int R = 128;
        reset_buffers(R);
        run_per_seq_ref(segs);
        const poly::Q4StepIndirectMeta hm = build_meta(segs, d_seq_ind, d_snap_ind);
        ck(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, st), "meta R128 64x2");
        poly::q4_gdn_decode_fused_seqs_indirect(
            d_qg, d_ba, d_cw, d_meta, past_off, state_off, d_qkv_tmp, d_alpha_tmp, d_beta_tmp,
            d_dt, d_a, d_on, d_gdn_ind, d_xq_ind, kSDim, kVHeads, kKHeads, R, kEps, st, false);
        poly::q4_ple_conv_res_seqs_indirect(
            d_ple_in, d_ple_g, d_ple_w, d_meta, ple_off, d_ple_ind, kPleCh, kPleK, kPleDil, R, st);
        poly::q4_scatter_draft_h_indirect(d_src_h, d_meta, hn_off, kDh, R, st);
        verify_case(R, "eager_R128_64x2");
    }

    // Case B: R = 128 (128 seqs x 1 row)
    {
        std::vector<SegSpec> segs;
        for (int i = 0; i < 128; ++i) segs.push_back({127 - i, 1, (i % 3 == 0) ? i : -1});
        const int R = 128;
        reset_buffers(R);
        run_per_seq_ref(segs);
        const poly::Q4StepIndirectMeta hm = build_meta(segs, d_seq_ind, d_snap_ind);
        ck(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, st), "meta R128 128x1");
        poly::q4_gdn_decode_fused_seqs_indirect(
            d_qg, d_ba, d_cw, d_meta, past_off, state_off, d_qkv_tmp, d_alpha_tmp, d_beta_tmp,
            d_dt, d_a, d_on, d_gdn_ind, d_xq_ind, kSDim, kVHeads, kKHeads, R, kEps, st, false);
        poly::q4_ple_conv_res_seqs_indirect(
            d_ple_in, d_ple_g, d_ple_w, d_meta, ple_off, d_ple_ind, kPleCh, kPleK, kPleDil, R, st);
        poly::q4_scatter_draft_h_indirect(d_src_h, d_meta, hn_off, kDh, R, st);
        verify_case(R, "eager_R128_128x1");
    }

    // Case C: R = 256 (64 seqs x 4 rows) + CUDA Graph 3x replay with 3 distinct layouts
    std::vector<std::vector<SegSpec>> replay_cases(3);
    // Replay 0: 64 seqs x 4 rows
    for (int i = 0; i < 64; ++i) replay_cases[0].push_back({i * 2, 4, i});
    // Replay 1: 128 seqs x 2 rows (exercises n_segs=128 > 64 and gdn_first[127]=254 > 127)
    for (int i = 0; i < 128; ++i) replay_cases[1].push_back({(i * 5 + 7) % 128, 2, (i & 1) ? i : -1});
    // Replay 2: mixed rows/seq (32 x 4 + 32 x 2 + 64 x 1 = 128 + 64 + 64 = 256, 128 seqs total)
    for (int i = 0; i < 32; ++i) replay_cases[2].push_back({127 - i, 4, i});
    for (int i = 0; i < 32; ++i) replay_cases[2].push_back({95 - i, 2, -1});
    for (int i = 0; i < 64; ++i) replay_cases[2].push_back({63 - i, 1, (i % 4 == 0) ? (64 + i) : -1});

    // Capture ONE CUDA Graph for R = 256
    const int kGraphR = 256;
    const poly::Q4StepIndirectMeta cap_meta = build_meta(replay_cases[0], d_seq_ind, d_snap_ind);
    ck(cudaMemcpyAsync(d_meta, &cap_meta, sizeof(cap_meta), cudaMemcpyHostToDevice, st), "cap meta");
    ck(cudaStreamSynchronize(st), "pre-capture sync");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    poly::q4_gdn_decode_fused_seqs_indirect(
        d_qg, d_ba, d_cw, d_meta, past_off, state_off, d_qkv_tmp, d_alpha_tmp, d_beta_tmp,
        d_dt, d_a, d_on, d_gdn_ind, d_xq_ind, kSDim, kVHeads, kKHeads, kGraphR, kEps, st, false);
    poly::q4_ple_conv_res_seqs_indirect(
        d_ple_in, d_ple_g, d_ple_w, d_meta, ple_off, d_ple_ind, kPleCh, kPleK, kPleDil, kGraphR, st);
    poly::q4_scatter_draft_h_indirect(d_src_h, d_meta, hn_off, kDh, kGraphR, st);
    ck(cudaStreamEndCapture(st, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate graph");

    const char* replay_names[3] = {
        "graph_replay0_R256_64x4",
        "graph_replay1_R256_128x2",
        "graph_replay2_R256_mixed128",
    };
    for (int rp = 0; rp < 3; ++rp) {
        reset_buffers(kGraphR);
        run_per_seq_ref(replay_cases[rp]);
        const poly::Q4StepIndirectMeta hm = build_meta(replay_cases[rp], d_seq_ind, d_snap_ind);
        ck(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, st), "replay meta H2D");
        ck(cudaGraphLaunch(exec, st), "graph launch");
        verify_case(kGraphR, replay_names[rp]);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    cudaFree(d_meta);
    cudaFree(d_qg);
    cudaFree(d_ba);
    cudaFree(d_cw);
    cudaFree(d_dt);
    cudaFree(d_a);
    cudaFree(d_on);
    cudaFree(d_ple_in);
    cudaFree(d_ple_g);
    cudaFree(d_ple_w);
    cudaFree(d_src_h);
    cudaFree(d_qkv_tmp);
    cudaFree(d_alpha_tmp);
    cudaFree(d_beta_tmp);
    cudaFree(d_seq_ref);
    cudaFree(d_seq_ind);
    cudaFree(d_snap_ref);
    cudaFree(d_snap_ind);
    cudaFree(d_gdn_ref);
    cudaFree(d_gdn_ind);
    cudaFree(d_xq_ref);
    cudaFree(d_xq_ind);
    cudaFree(d_ple_ref);
    cudaFree(d_ple_ind);
    std::printf("[PASS] (3) indirect GDN/PLE/scatter (R=128 64x2 & 128x1, R=256 64x4 & 128x2 & mixed + 3x CUDA Graph): 0-ULP bit-exact\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("poly_cuda_step_rmax_test: no CUDA device available (skip)\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_cuda_step_rmax_test: GPU %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    if (prop.major < 8) {
        std::printf("poly_cuda_step_rmax_test: requires SM80+ (skip)\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261227u);

    test_q8p_wide_1pass(dev, rng, st);
    test_gr_planes_mma_wide(dev, rng, st);
    test_indirect_wide_and_graph(rng, st);

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_cuda_step_rmax_test: ALL PASS\n");
    return 0;
}
