// src/poly/wide_mmvq_iq_test.cu - Standalone unit parity, edge-case, CUDA Graph, and Gate 0 --bench
// suite for single-pass SM80+ INT8 Tensor Core wide_mmvq_iq kernels across all 8 256-value superblocks:
//   Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).
//
// Default (ctest): runs full parity + hostile edge cases + run_many + run_fast_wide + CUDA Graph replay.
// Gate 0 bench:    wide_mmvq_iq_test --bench [--type <id>] [--iters <N>]
#include "wide_mmvq.hpp"
#include "wide_mmvq_iq.cuh"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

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

constexpr int kIqTypes[8] = {10, 11, 16, 17, 18, 21, 22, 23};

struct PdlScopeGuard {
    bool prev;
    explicit PdlScopeGuard(bool enable) : prev(strata::kernels::pdl_scope()) {
        strata::kernels::pdl_scope() = enable;
    }
    ~PdlScopeGuard() { strata::kernels::pdl_scope() = prev; }
};

struct FastWideGuard {
    explicit FastWideGuard(int mode) { strata::poly::wide_mmvq::set_fast_wide_override(mode); }
    ~FastWideGuard() { strata::poly::wide_mmvq::set_fast_wide_override(-1); }
};

struct HostQ81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(HostQ81Block) == 36, "HostQ81Block must be 36 bytes");

int g_checks = 0;
int g_failed = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

const char* type_name(int t) noexcept {
    switch (t) {
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        default: return "?";
    }
}

// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS native_mmvq (iq_kernels.cu) uses integer /4 or /8 truncation,
// whereas wide_mmvq_iq computes exact FP32 sub-block scaling matching CPU strata::quant::dequant_row.
bool native_has_int_div_trunc(int t) noexcept {
    return t == 16 || t == 17 || t == 18 || t == 22;
}

void put_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

void set_block_d_bits(int type, uint8_t* blk, uint16_t d_bits, uint16_t dmin_bits = 0u) noexcept {
    if (type == 10) {
        put_u16(blk + 80, d_bits);
        put_u16(blk + 82, dmin_bits);
    } else if (type == 11) {
        put_u16(blk + 108, d_bits);
    } else {
        put_u16(blk + 0, d_bits);
    }
}

double u01(std::mt19937& rng) {
    return (static_cast<double>(rng()) + 0.5) / 4294967296.0;
}

std::vector<uint8_t> make_synth_blocks(int type, int n_out, int n_in, std::mt19937& rng) {
    const size_t rb = strata::quant::row_bytes(type, n_in);
    if (rb == 0) {
        std::fprintf(stderr, "invalid row_bytes for type=%d n_in=%d\n", type, n_in);
        std::exit(1);
    }
    const int nsb = n_in / 256;
    const size_t sb_bytes = rb / static_cast<size_t>(nsb);
    std::vector<uint8_t> out(static_cast<size_t>(n_out) * rb, 0u);
    auto rand_byte = [&]() -> uint8_t { return static_cast<uint8_t>(rng() & 0xFFu); };

    for (int r = 0; r < n_out; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* b = out.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * sb_bytes;
            // ~1.5% all-zero blocks to exercise zero-scale paths.
            if (((r * 131 + sb * 17) & 63) == 7) continue;
            const float sign = (((r * 7 + sb * 13) & 15) == 3) ? -1.0f : 1.0f;

            if (type == 10) {  // Q2_K: 84 B
                for (size_t i = 0; i < 80; ++i) b[i] = rand_byte();
                const float d = sign * (0.004f + 0.010f * static_cast<float>(u01(rng)));
                const float dmin = sign * (0.005f + 0.012f * static_cast<float>(u01(rng)));
                put_u16(b + 80, strata::quant::fp32_to_fp16(d));
                put_u16(b + 82, strata::quant::fp32_to_fp16(dmin));
            } else if (type == 11) {  // Q3_K: 110 B
                for (size_t i = 0; i < 108; ++i) b[i] = rand_byte();
                const float d = sign * (0.002f + 0.005f * static_cast<float>(u01(rng)));
                put_u16(b + 108, strata::quant::fp32_to_fp16(d));
            } else if (type == 16 || type == 17 || type == 22) {  // IQ2_XXS / IQ2_XS / IQ2_S
                const float d = sign * (0.002f + 0.006f * static_cast<float>(u01(rng)));
                put_u16(b + 0, strata::quant::fp32_to_fp16(d));
                for (size_t i = 2; i < sb_bytes; ++i) b[i] = rand_byte();
            } else if (type == 18) {  // IQ3_XXS: 98 B
                const float d = sign * (0.001f + 0.004f * static_cast<float>(u01(rng)));
                put_u16(b + 0, strata::quant::fp32_to_fp16(d));
                for (size_t i = 2; i < sb_bytes; ++i) b[i] = rand_byte();
            } else if (type == 21) {  // IQ3_S: 110 B
                const float d = sign * (0.0005f + 0.002f * static_cast<float>(u01(rng)));
                put_u16(b + 0, strata::quant::fp32_to_fp16(d));
                for (size_t i = 2; i < sb_bytes; ++i) b[i] = rand_byte();
            } else if (type == 23) {  // IQ4_XS: 136 B
                const float d = sign * (0.0004f + 0.0012f * static_cast<float>(u01(rng)));
                put_u16(b + 0, strata::quant::fp32_to_fp16(d));
                for (size_t i = 2; i < sb_bytes; ++i) b[i] = rand_byte();
            }
        }
    }
    return out;
}

void run_native_step8(int type, const void* d_w, const void* d_xq, float* d_y,
                      int n_in, int n_out, int ncols, cudaStream_t st) {
    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    for (int at = 0; at < ncols; at += 8) {
        const int sub = std::min(8, ncols - at);
        strata::kernels::native_mmvq(
            type, d_w, static_cast<const uint8_t*>(d_xq) + static_cast<size_t>(at) * xq_row,
            d_y + static_cast<size_t>(at) * static_cast<size_t>(n_out), n_in, n_out, sub, st);
    }
}

std::vector<float> compute_cpu_ref_from_q8_1(int type, const std::vector<uint8_t>& hw,
                                             const std::vector<HostQ81Block>& hxq,
                                             int n_in, int n_out, int ncols, float out_scale) {
    const int nb32 = n_in / 32;
    std::vector<float> x_hat(static_cast<size_t>(ncols) * static_cast<size_t>(n_in));
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < nb32; ++b) {
            const HostQ81Block& blk = hxq[static_cast<size_t>(c) * nb32 + b];
            const float dx = strata::quant::fp16_to_fp32(blk.d);
            float* dst = x_hat.data() + static_cast<size_t>(c) * n_in + static_cast<size_t>(b) * 32;
            for (int i = 0; i < 32; ++i) dst[i] = dx * static_cast<float>(blk.qs[i]);
        }
    }

    const size_t rb = strata::quant::row_bytes(type, n_in);
    std::vector<float> w_row(static_cast<size_t>(n_in));
    std::vector<float> y_cpu(static_cast<size_t>(ncols) * static_cast<size_t>(n_out), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* src = hw.data() + static_cast<size_t>(r) * rb;
        if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(type), src, w_row.data(), n_in)) {
            std::fprintf(stderr, "dequant_row failed for type=%d\n", type);
            std::exit(1);
        }
        for (int c = 0; c < ncols; ++c) {
            const float* xp = x_hat.data() + static_cast<size_t>(c) * n_in;
            double acc = 0.0;
            for (int k = 0; k < n_in; ++k) {
                acc += static_cast<double>(w_row[k]) * static_cast<double>(xp[k]);
            }
            y_cpu[static_cast<size_t>(c) * n_out + r] = static_cast<float>(acc * static_cast<double>(out_scale));
        }
    }
    return y_cpu;
}

struct ErrMetrics {
    double max_abs = 0.0;
    double scale_norm = 1.0;
    double rel_l2 = 0.0;
    int non_finite = 0;
};

ErrMetrics compare_outputs(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrMetrics m{};
    double diff_l2 = 0.0, ref_l2 = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++m.non_finite;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        const double ar = std::fabs(r);
        if (ar > max_ref) max_ref = ar;
        diff_l2 += d * d;
        ref_l2 += r * r;
    }
    m.scale_norm = std::max(1.0, max_ref);
    m.rel_l2 = (ref_l2 > 0.0) ? std::sqrt(diff_l2 / ref_l2) : std::sqrt(diff_l2);
    return m;
}

void run_parity_case(int type, int n_in, int n_out, const std::vector<int>& cols_list,
                     const std::vector<float>& scales, bool check_cpu_ref, bool check_graph,
                     size_t w_off, size_t x_off, cudaStream_t st) {
    int max_ncols = 2;
    for (int nc : cols_list) max_ncols = std::max(max_ncols, nc);

    std::mt19937 rng(4200 + type * 97 + n_in * 3 + n_out * 11 + int(w_off) * 19 + int(x_off) * 29);
    std::normal_distribution<float> x_dist(0.25f, 0.75f);

    const std::vector<uint8_t> hw = make_synth_blocks(type, n_out, n_in, rng);
    std::vector<float> hx(static_cast<size_t>(max_ncols) * static_cast<size_t>(n_in));
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = x_dist(rng);
        if ((i % 131u) == 0u) hx[i] *= 5.0f;  // mild activation outlier stress
    }

    const size_t w_bytes = hw.size();
    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(max_ncols) * xq_row;
    const size_t max_y_bytes = static_cast<size_t>(max_ncols) * static_cast<size_t>(n_out) * sizeof(float);

    void *d_w_aligned = nullptr, *d_w_raw = nullptr, *d_xq_aligned = nullptr, *d_xq_raw = nullptr;
    float *d_x = nullptr, *d_y_nat = nullptr, *d_y_got = nullptr;
    ck(cudaMalloc(&d_w_aligned, w_bytes), "d_w_aligned");
    ck(cudaMalloc(&d_w_raw, w_bytes + w_off), "d_w_raw");
    void* d_w = static_cast<uint8_t*>(d_w_raw) + w_off;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_xq_aligned, xq_bytes), "d_xq_aligned");
    ck(cudaMalloc(&d_xq_raw, xq_bytes + x_off), "d_xq_raw");
    void* d_xq = static_cast<uint8_t*>(d_xq_raw) + x_off;
    ck(cudaMalloc(&d_y_nat, max_y_bytes), "d_y_nat");
    ck(cudaMalloc(&d_y_got, max_y_bytes), "d_y_got");

    ck(cudaMemcpy(d_w_aligned, hw.data(), w_bytes, cudaMemcpyHostToDevice), "h2d w aligned");
    ck(cudaMemcpy(d_w, hw.data(), w_bytes, cudaMemcpyHostToDevice), "h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq_aligned, n_in * max_ncols, 1, st);
    ck(cudaMemcpyAsync(d_xq, d_xq_aligned, xq_bytes, cudaMemcpyDeviceToDevice, st), "copy xq");
    ck(cudaStreamSynchronize(st), "sync setup");

    std::vector<HostQ81Block> hxq;
    if (check_cpu_ref) {
        hxq.resize(static_cast<size_t>(max_ncols) * static_cast<size_t>(n_in / 32));
        ck(cudaMemcpy(hxq.data(), d_xq_aligned, xq_bytes, cudaMemcpyDeviceToHost), "d2h xq");
    }

    for (int ncols : cols_list) {
        const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(n_out);
        const size_t y_bytes = n_elem * sizeof(float);
        ck(cudaMemsetAsync(d_y_nat, 0, y_bytes, st), "zero nat");
        // native_mmvq requires 4-byte aligned pointers; keep shifted d_w/d_xq strictly for wide_mmvq_iq.
        run_native_step8(type, d_w_aligned, d_xq_aligned, d_y_nat, n_in, n_out, ncols, st);
        ck(cudaStreamSynchronize(st), "sync nat");
        std::vector<float> y_nat_base(n_elem);
        ck(cudaMemcpy(y_nat_base.data(), d_y_nat, y_bytes, cudaMemcpyDeviceToHost), "d2h nat");

        std::vector<float> y_cpu_base;
        if (check_cpu_ref) {
            y_cpu_base = compute_cpu_ref_from_q8_1(type, hw, hxq, n_in, n_out, ncols, 1.0f);
        }

        for (float sc : scales) {
            ck(cudaMemsetAsync(d_y_got, 0, y_bytes, st), "zero got");
            const bool launched = (sc == 1.0f)
                                      ? strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st)
                                      : strata::poly::wide_mmvq::run_iq(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st, sc);
            ck(cudaStreamSynchronize(st), "sync got");
            expect(launched, "wide_mmvq_iq launched");
            if (!launched) continue;

            std::vector<float> y_got(n_elem);
            ck(cudaMemcpy(y_got.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h got");

            std::vector<float> y_nat = y_nat_base;
            if (sc != 1.0f) {
                for (float& v : y_nat) v *= sc;
            }
            const ErrMetrics en = compare_outputs(y_got, y_nat);
            const double nat_rel_tol = native_has_int_div_trunc(type) ? 5e-4 : 1e-4;
            const double nat_abs_tol = 1e-3 * en.scale_norm;
            if (en.non_finite != 0 || en.rel_l2 > nat_rel_tol || en.max_abs > nat_abs_tol) {
                std::fprintf(stderr,
                             "DIFF vs native %-7s %4dx%-4d nc=%2d sc=%.3f woff=%zu xoff=%zu: "
                             "nonfin=%d max_abs=%.3e (tol=%.3e) rel_l2=%.3e (tol=%.3e)\n",
                             type_name(type), n_out, n_in, ncols, sc, w_off, x_off,
                             en.non_finite, en.max_abs, nat_abs_tol, en.rel_l2, nat_rel_tol);
            }
            expect(en.non_finite == 0 && en.rel_l2 <= nat_rel_tol && en.max_abs <= nat_abs_tol,
                   "wide_mmvq_iq matches native_mmvq");

            if (check_cpu_ref) {
                std::vector<float> y_cpu = y_cpu_base;
                if (sc != 1.0f) {
                    for (float& v : y_cpu) v *= sc;
                }
                const ErrMetrics ec = compare_outputs(y_got, y_cpu);
                const double cpu_rel_tol = 1e-5;
                const double cpu_abs_tol = 1e-4 * ec.scale_norm;
                if (ec.non_finite != 0 || ec.rel_l2 > cpu_rel_tol || ec.max_abs > cpu_abs_tol) {
                    std::fprintf(stderr,
                                 "DIFF vs CPU %-7s %4dx%-4d nc=%2d sc=%.3f woff=%zu xoff=%zu: "
                                 "nonfin=%d max_abs=%.3e (tol=%.3e) rel_l2=%.3e (tol=%.3e)\n",
                                 type_name(type), n_out, n_in, ncols, sc, w_off, x_off,
                                 ec.non_finite, ec.max_abs, cpu_abs_tol, ec.rel_l2, cpu_rel_tol);
                }
                expect(ec.non_finite == 0 && ec.rel_l2 <= cpu_rel_tol && ec.max_abs <= cpu_abs_tol,
                       "wide_mmvq_iq matches exact CPU FP32 reference");
            }

            // Verify run_fast_wide() delegation for ncols >= 9 at scale == 1.0f.
            if (sc == 1.0f && ncols >= 9 && (ncols == 9 || ncols == 16 || ncols == 32 || ncols == 64)) {
                ck(cudaMemsetAsync(d_y_got, 0, y_bytes, st), "zero fw");
                const bool fw_ok = strata::poly::wide_mmvq::run_fast_wide(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st);
                ck(cudaStreamSynchronize(st), "sync fw");
                std::vector<float> y_fw(n_elem);
                ck(cudaMemcpy(y_fw.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h fw");
                expect(fw_ok && std::memcmp(y_fw.data(), y_got.data(), y_bytes) == 0,
                       "run_fast_wide delegates identically to run_iq");
            }

            // Verify CUDA Graph capture + replay (with active upstream quantize_q8_1 PDL predecessor) is bit-exact vs eager.
            if (check_graph && sc == 1.0f && (ncols == 8 || ncols == 16 || ncols == 32 || ncols == 64)) {
                const size_t xq_sub_bytes = static_cast<size_t>(ncols) * xq_row;
                ck(cudaMemsetAsync(d_xq, 0, xq_sub_bytes, st), "zero graph xq");
                ck(cudaMemsetAsync(d_y_got, 0, y_bytes, st), "zero graph");
                cudaGraph_t g = nullptr;
                cudaGraphExec_t exec = nullptr;
                bool gl = false;
                {
                    PdlScopeGuard pdl_guard(true);
                    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture");
                    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);
                    gl = strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y_got, n_in, n_out, ncols, st);
                    ck(cudaStreamEndCapture(st, &g), "end capture");
                }
                expect(gl, "wide_mmvq_iq captured in CUDA Graph");
                ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "instantiate");
                ck(cudaGraphLaunch(exec, st), "graph launch");
                ck(cudaStreamSynchronize(st), "graph sync");
                std::vector<float> y_gr(n_elem);
                ck(cudaMemcpy(y_gr.data(), d_y_got, y_bytes, cudaMemcpyDeviceToHost), "d2h graph");
                expect(std::memcmp(y_gr.data(), y_got.data(), y_bytes) == 0,
                       "wide_mmvq_iq CUDA Graph replay is bit-exact vs eager");
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(g);
            }
        }
    }

    cudaFree(d_w_aligned);
    cudaFree(d_w_raw);
    cudaFree(d_x);
    cudaFree(d_xq_aligned);
    cudaFree(d_xq_raw);
    cudaFree(d_y_nat);
    cudaFree(d_y_got);
}

void run_many_parity_case(int type, int n_in, int n_segs, const int* seg_outs,
                          const std::vector<int>& cols_list, size_t w_off, bool check_guards,
                          cudaStream_t st) {
    FastWideGuard fw_on(1);
    int max_ncols = 2;
    for (int nc : cols_list) max_ncols = std::max(max_ncols, nc);

    std::mt19937 rng(8800 + type * 53 + n_in * 7 + n_segs * 19 + int(w_off) * 31);
    std::normal_distribution<float> x_dist(0.0f, 0.6f);
    std::vector<float> hx(static_cast<size_t>(max_ncols) * static_cast<size_t>(n_in));
    for (float& v : hx) v = x_dist(rng);

    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t xq_bytes = static_cast<size_t>(max_ncols) * xq_row;
    float* d_x = nullptr;
    void* d_xq = nullptr;
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "many d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "many d_xq");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "many h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * max_ncols, 1, st);
    ck(cudaStreamSynchronize(st), "many sync quant");

    std::vector<HostQ81Block> hxq(static_cast<size_t>(max_ncols) * static_cast<size_t>(n_in / 32));
    ck(cudaMemcpy(hxq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "many d2h xq");

    void* d_w_aligned[4]{};
    void* d_w_raw[4]{};
    void* d_w[4]{};
    float* d_y_many[4]{};
    float* d_y_ref[4]{};
    std::vector<uint8_t> hw[4];
    for (int s = 0; s < n_segs; ++s) {
        hw[s] = make_synth_blocks(type, seg_outs[s], n_in, rng);
        ck(cudaMalloc(&d_w_aligned[s], hw[s].size()), "many d_w_aligned");
        ck(cudaMemcpy(d_w_aligned[s], hw[s].data(), hw[s].size(), cudaMemcpyHostToDevice), "many h2d w aligned");
        ck(cudaMalloc(&d_w_raw[s], hw[s].size() + w_off), "many d_w_raw");
        d_w[s] = static_cast<uint8_t*>(d_w_raw[s]) + w_off;
        ck(cudaMemcpy(d_w[s], hw[s].data(), hw[s].size(), cudaMemcpyHostToDevice), "many h2d w");
        const size_t yb = static_cast<size_t>(max_ncols) * static_cast<size_t>(seg_outs[s]) * sizeof(float);
        ck(cudaMalloc(&d_y_many[s], yb), "many d_y_many");
        ck(cudaMalloc(&d_y_ref[s], yb), "many d_y_ref");
    }

    if (check_guards) {
        strata::poly::wide_mmvq::ManySeg gsegs[4]{};
        for (int s = 0; s < n_segs; ++s) gsegs[s] = {d_w[s], d_y_many[s], seg_outs[s]};
        expect(!strata::poly::wide_mmvq::run_many(type, gsegs, n_segs, d_xq, n_in, 1, st),
               "run_many rejects ncols=1");
        expect(!strata::poly::wide_mmvq::run_many(type, gsegs, 0, d_xq, n_in, 16, st),
               "run_many rejects n_segs=0");
        expect(!strata::poly::wide_mmvq::run_many(type, gsegs, 5, d_xq, n_in, 16, st),
               "run_many rejects n_segs=5");
        strata::poly::wide_mmvq::ManySeg odd_segs[4] = {gsegs[0], gsegs[1], gsegs[2], gsegs[3]};
        odd_segs[n_segs - 1].w = static_cast<const uint8_t*>(d_w_aligned[n_segs - 1]) + 1;
        expect(!strata::poly::wide_mmvq::run_many(type, odd_segs, n_segs, d_xq, n_in, 16, st),
               "run_many rejects odd-aligned segment weight pointer");
        {
            FastWideGuard fw_off(0);
            expect(!strata::poly::wide_mmvq::run_many(type, gsegs, n_segs, d_xq, n_in, 16, st),
                   "run_many rejects when fast_wide_explicit_enabled() is false");
        }
        // Restore override(1) because nested FastWideGuard destructor resets override to -1.
        strata::poly::wide_mmvq::set_fast_wide_override(1);
    }

    for (int ncols : cols_list) {
        strata::poly::wide_mmvq::ManySeg segs[4]{};
        for (int s = 0; s < n_segs; ++s) {
            const size_t yb = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]) * sizeof(float);
            ck(cudaMemsetAsync(d_y_many[s], 0, yb, st), "many zero");
            ck(cudaMemsetAsync(d_y_ref[s], 0, yb, st), "many zero ref");
            segs[s] = {d_w[s], d_y_many[s], seg_outs[s]};
            run_native_step8(type, d_w_aligned[s], d_xq, d_y_ref[s], n_in, seg_outs[s], ncols, st);
        }
        const bool ok = strata::poly::wide_mmvq::run_many(type, segs, n_segs, d_xq, n_in, ncols, st);
        ck(cudaStreamSynchronize(st), "many sync");
        expect(ok, "wide_mmvq::run_many launched for IQ/K type");
        if (!ok) continue;

        for (int s = 0; s < n_segs; ++s) {
            const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]);
            const size_t yb = n_elem * sizeof(float);
            std::vector<float> ym(n_elem), yr(n_elem);
            ck(cudaMemcpy(ym.data(), d_y_many[s], yb, cudaMemcpyDeviceToHost), "many d2h got");
            ck(cudaMemcpy(yr.data(), d_y_ref[s], yb, cudaMemcpyDeviceToHost), "many d2h ref");
            const ErrMetrics en = compare_outputs(ym, yr);
            const double nat_rel_tol = native_has_int_div_trunc(type) ? 5e-4 : 1e-4;
            expect(en.non_finite == 0 && en.rel_l2 <= nat_rel_tol && en.max_abs <= 1e-3 * en.scale_norm,
                   "wide_mmvq::run_many matches native_mmvq");

            const auto y_cpu = compute_cpu_ref_from_q8_1(type, hw[s], hxq, n_in, seg_outs[s], ncols, 1.0f);
            const ErrMetrics ec = compare_outputs(ym, y_cpu);
            expect(ec.non_finite == 0 && ec.rel_l2 <= 1e-5 && ec.max_abs <= 1e-4 * ec.scale_norm,
                   "wide_mmvq::run_many matches CPU FP32 reference");
        }

        if (ncols == 16) {
            for (int s = 0; s < n_segs; ++s) {
                const size_t yb = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]) * sizeof(float);
                ck(cudaMemsetAsync(d_y_many[s], 0, yb, st), "many scaled zero");
            }
            const bool ok_sc = strata::poly::wide_mmvq::run_many_iq(type, segs, n_segs, d_xq, n_in, ncols, st, 0.375f);
            ck(cudaStreamSynchronize(st), "many scaled sync");
            expect(ok_sc, "wide_mmvq::run_many_iq(out_scale=0.375) launched");
            if (ok_sc) {
                for (int s = 0; s < n_segs; ++s) {
                    const size_t n_elem = static_cast<size_t>(ncols) * static_cast<size_t>(seg_outs[s]);
                    std::vector<float> ym(n_elem);
                    ck(cudaMemcpy(ym.data(), d_y_many[s], n_elem * sizeof(float), cudaMemcpyDeviceToHost),
                       "many scaled d2h");
                    const auto y_cpu_sc = compute_cpu_ref_from_q8_1(type, hw[s], hxq, n_in, seg_outs[s], ncols, 0.375f);
                    const ErrMetrics esc = compare_outputs(ym, y_cpu_sc);
                    expect(esc.non_finite == 0 && esc.rel_l2 <= 1e-5 && esc.max_abs <= 1e-4 * esc.scale_norm,
                           "wide_mmvq::run_many_iq(out_scale=0.375) matches CPU FP32 reference");
                }
            }
        }
    }

    for (int s = 0; s < n_segs; ++s) {
        cudaFree(d_w_aligned[s]);
        cudaFree(d_w_raw[s]);
        cudaFree(d_y_many[s]);
        cudaFree(d_y_ref[s]);
    }
    cudaFree(d_x);
    cudaFree(d_xq);
}

void run_hostile_edge_cases(int type, cudaStream_t st) {
    constexpr int n_in = 512;
    constexpr int n_out = 32;
    constexpr int ncols = 16;
    const size_t rb = strata::quant::row_bytes(type, n_in);
    const size_t sb_bytes = rb / 2;

    std::mt19937 rng(12345 + type * 17);
    std::vector<uint8_t> hw = make_synth_blocks(type, n_out, n_in, rng);
    std::vector<uint8_t> hw_sanitized = hw;

    const uint16_t kZero = 0x0000u;
    const uint16_t kPos = strata::quant::fp32_to_fp16(0.01f);
    const uint16_t kNeg = strata::quant::fp32_to_fp16(-0.005f);
    const uint16_t kNaN = 0x7E00u;
    const uint16_t kPosInf = 0x7C00u;
    const uint16_t kNegInf = 0xFC00u;

    auto row_sb = [&](std::vector<uint8_t>& buf, int r, int sb) -> uint8_t* {
        return buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * sb_bytes;
    };

    // Row 0: d = 0 (and dmin = 0) across all superblocks -> exact 0.0f.
    for (int sb = 0; sb < 2; ++sb) {
        set_block_d_bits(type, row_sb(hw, 0, sb), kZero, kZero);
        set_block_d_bits(type, row_sb(hw_sanitized, 0, sb), kZero, kZero);
    }
    // Row 1: negative scale -> valid finite output matching CPU FP32.
    for (int sb = 0; sb < 2; ++sb) {
        set_block_d_bits(type, row_sb(hw, 1, sb), kNeg, kNeg);
        set_block_d_bits(type, row_sb(hw_sanitized, 1, sb), kNeg, kNeg);
    }
    // Row 2: max codes (0xFF everywhere) with finite positive scale.
    for (int sb = 0; sb < 2; ++sb) {
        std::memset(row_sb(hw, 2, sb), 0xFF, sb_bytes);
        set_block_d_bits(type, row_sb(hw, 2, sb), kPos, kPos);
        std::memcpy(row_sb(hw_sanitized, 2, sb), row_sb(hw, 2, sb), sb_bytes);
    }
    // Rows 3, 4, 5: NaN, +Inf, -Inf in d (and dmin for Q2_K) -> guarded to 0.0f with zero cross-row bleed.
    for (int sb = 0; sb < 2; ++sb) {
        set_block_d_bits(type, row_sb(hw, 3, sb), kNaN, kNaN);
        set_block_d_bits(type, row_sb(hw_sanitized, 3, sb), kZero, kZero);
        set_block_d_bits(type, row_sb(hw, 4, sb), kPosInf, kPosInf);
        set_block_d_bits(type, row_sb(hw_sanitized, 4, sb), kZero, kZero);
        set_block_d_bits(type, row_sb(hw, 5, sb), kNegInf, kNegInf);
        set_block_d_bits(type, row_sb(hw_sanitized, 5, sb), kZero, kZero);
    }
    // Rows 6 & 7 for Q2_K: half-corrupted (finite d + NaN dmin, and NaN d + finite dmin).
    if (type == 10) {
        for (int sb = 0; sb < 2; ++sb) {
            set_block_d_bits(type, row_sb(hw, 6, sb), kPos, kNaN);
            set_block_d_bits(type, row_sb(hw_sanitized, 6, sb), kPos, kZero);
            set_block_d_bits(type, row_sb(hw, 7, sb), kNaN, kPos);
            set_block_d_bits(type, row_sb(hw_sanitized, 7, sb), kZero, kPos);
        }
    }

    std::normal_distribution<float> x_dist(0.5f, 1.0f);
    std::vector<float> hx(static_cast<size_t>(ncols) * n_in);
    for (float& v : hx) v = x_dist(rng);

    const size_t xq_bytes = static_cast<size_t>(ncols) * strata::kernels::native_q8_1_bytes(n_in);
    const size_t y_bytes = static_cast<size_t>(ncols) * n_out * sizeof(float);

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    ck(cudaMalloc(&d_w, hw.size()), "hostile d_w");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "hostile d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "hostile d_xq");
    ck(cudaMalloc(&d_y, y_bytes), "hostile d_y");
    ck(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "hostile h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "hostile h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * ncols, 1, st);
    ck(cudaStreamSynchronize(st), "hostile sync quant");

    std::vector<HostQ81Block> hxq(static_cast<size_t>(ncols) * (n_in / 32));
    ck(cudaMemcpy(hxq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "hostile d2h xq");

    // Verify guard rejections: ncols=1, n_in not multiple of 256, odd-byte w, non-4B-aligned x.
    expect(!strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y, n_in, n_out, 1, st),
           "ncols=1 returns false (keeps M=1 on native_mmvq)");
    expect(!strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y, 128, n_out, ncols, st),
           "n_in not multiple of 256 returns false");
    expect(!strata::poly::wide_mmvq::run(type, static_cast<const uint8_t*>(d_w) + 1, d_xq, d_y, n_in, n_out, ncols, st),
           "1-byte unaligned weights pointer returns false");
    expect(!strata::poly::wide_mmvq::run(type, d_w, static_cast<const uint8_t*>(d_xq) + 2, d_y, n_in, n_out, ncols, st),
           "2-byte unaligned x_q8_1 pointer returns false");

    ck(cudaMemsetAsync(d_y, 0, y_bytes, st), "hostile zero y");
    const bool ok = strata::poly::wide_mmvq::run_iq(type, d_w, d_xq, d_y, n_in, n_out, ncols, st, 0.375f);
    ck(cudaStreamSynchronize(st), "hostile sync");
    expect(ok, "hostile edge-case run_iq launched");

    std::vector<float> y_got(static_cast<size_t>(ncols) * n_out);
    ck(cudaMemcpy(y_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost), "hostile d2h");
    const auto y_expected = compute_cpu_ref_from_q8_1(type, hw_sanitized, hxq, n_in, n_out, ncols, 0.375f);

    const ErrMetrics e = compare_outputs(y_got, y_expected);
    if (e.non_finite != 0 || e.rel_l2 > 1e-5 || e.max_abs > 1e-4 * e.scale_norm) {
        std::fprintf(stderr, "HOSTILE FAIL %-7s: nonfin=%d max_abs=%.3e rel_l2=%.3e\n",
                     type_name(type), e.non_finite, e.max_abs, e.rel_l2);
    }
    expect(e.non_finite == 0 && e.rel_l2 <= 1e-5 && e.max_abs <= 1e-4 * e.scale_norm,
           "hostile blocks sanitize NaN/Inf to 0 with exact neighboring rows");
    for (int c = 0; c < ncols; ++c) {
        for (int r : {0, 3, 4, 5}) {
            expect(y_got[static_cast<size_t>(c) * n_out + r] == 0.0f,
                   "d=0/NaN/+Inf/-Inf row produces exact 0.0f");
        }
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y);
}

void pack_q3_k_scales(uint8_t scales[12], const int sc16[16]) noexcept {
    std::memset(scales, 0, 12);
    for (int is = 0; is < 16; ++is) {
        const uint8_t us = static_cast<uint8_t>(std::max(0, std::min(63, sc16[is] + 32)));
        const uint8_t lo = us & 0x0Fu;
        const uint8_t hi = (us >> 4) & 0x03u;
        const int is0 = is & 7;
        if (is < 8) scales[is0] |= lo;
        else        scales[is0] |= static_cast<uint8_t>(lo << 4);
        scales[8 + (is0 & 3)] |= static_cast<uint8_t>(hi << (((is >> 2) & 3) * 2));
    }
}

void fill_q3_k_block(uint8_t* blk, uint16_t d_bits, const int sc16[16], int u_mode, std::mt19937& rng) noexcept {
    std::memset(blk, 0, 110);
    if (u_mode == 0) {
        // u = 0 everywhere (q = -4): qs = 0, hmask = 0.
    } else if (u_mode == 7) {
        // u = 7 everywhere (q = +3): qs = 0xFF, hmask = 0xFF.
        std::memset(blk, 0xFF, 96);
    } else if (u_mode == -1) {
        // Deterministic sweep across all u in [0..7] for every byte/bit position.
        for (int i = 0; i < 96; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
    } else {
        const uint8_t q2 = static_cast<uint8_t>(u_mode & 3);
        const uint8_t q2_rep = static_cast<uint8_t>(q2 | (q2 << 2) | (q2 << 4) | (q2 << 6));
        const uint8_t hm_rep = (u_mode & 4) ? 0xFFu : 0x00u;
        std::memset(blk + 0, hm_rep, 32);
        std::memset(blk + 32, q2_rep, 64);
    }
    pack_q3_k_scales(blk + 96, sc16);
    put_u16(blk + 108, d_bits);
}

void run_q3_k_adversarial_tests(cudaStream_t st) {
    constexpr int kTypeQ3K = 11;
    constexpr int n_in = 512;   // 2 superblocks
    constexpr int n_out = 48;   // 3 CTAs of 16 rows
    constexpr int kMaxCols = 32;
    const size_t rb = strata::quant::row_bytes(kTypeQ3K, n_in);
    const size_t sb_bytes = rb / 2;

    std::mt19937 rng(20270102u);
    std::vector<uint8_t> hw(static_cast<size_t>(n_out) * rb, 0u);
    std::vector<uint8_t> hw_sanitized(static_cast<size_t>(n_out) * rb, 0u);

    const uint16_t kZero = 0x0000u;
    const uint16_t kPos = strata::quant::fp32_to_fp16(0.0125f);
    const uint16_t kNeg = strata::quant::fp32_to_fp16(-0.0075f);
    const uint16_t kNaN = 0x7E00u;
    const uint16_t kPosInf = 0x7C00u;
    const uint16_t kNegInf = 0xFC00u;

    auto row_sb = [&](std::vector<uint8_t>& buf, int r, int sb) -> uint8_t* {
        return buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(sb) * sb_bytes;
    };
    auto set_uniform = [](int sc16[16], int v) {
        for (int i = 0; i < 16; ++i) sc16[i] = v;
    };

    int sc[16];
    // CTA 0 (rows 0..15): extreme sc == -32 with q == -4 (+128 int8 overflow boundary!),
    // sc == -31/0/+31 extremes, and d = 0 / NaN / +Inf / -Inf paired with valid partner rows.
    for (int sb = 0; sb < 2; ++sb) {
        // Row 0: sc = -32, u = 0 (q = -4 => q*sc = +128 everywhere).
        set_uniform(sc, -32);
        fill_q3_k_block(row_sb(hw, 0, sb), kPos, sc, 0, rng);
        // Row 1: sc = -32, u = 7 (q = +3 => q*sc = -96 everywhere).
        fill_q3_k_block(row_sb(hw, 1, sb), kNeg, sc, 7, rng);
        // Row 2: sc = -31, u = 0 (q*sc = +124, max positive in q3_k_mul4_exact).
        set_uniform(sc, -31);
        fill_q3_k_block(row_sb(hw, 2, sb), kPos, sc, 0, rng);
        // Row 3: sc = +31, u = 0 (q*sc = -124, max negative in q3_k_mul4_exact).
        set_uniform(sc, +31);
        fill_q3_k_block(row_sb(hw, 3, sb), kPos, sc, 0, rng);
        // Row 4: sc = +31, u = 7 (q*sc = +93).
        fill_q3_k_block(row_sb(hw, 4, sb), kPos, sc, 7, rng);
        // Row 5: sc = -31, u = 7 (q*sc = -93).
        set_uniform(sc, -31);
        fill_q3_k_block(row_sb(hw, 5, sb), kPos, sc, 7, rng);
        // Row 6: sc = 0, full random u -> exact 0.
        set_uniform(sc, 0);
        fill_q3_k_block(row_sb(hw, 6, sb), kPos, sc, -1, rng);
        // Row 7: mixed {-32, -31, 0, +31} with random u.
        const int pat7[4] = {-32, -31, 0, +31};
        for (int i = 0; i < 16; ++i) sc[i] = pat7[(i + sb) & 3];
        fill_q3_k_block(row_sb(hw, 7, sb), kPos, sc, -1, rng);
        // Row 8 (partner of row 0): finite +31 with full u sweep.
        set_uniform(sc, +31);
        fill_q3_k_block(row_sb(hw, 8, sb), kPos, sc, -1, rng);
        // Rows 9..12 (partners of rows 1..4): d = 0, NaN, +Inf, -Inf with sc = -32 / +31.
        set_uniform(sc, -32);
        fill_q3_k_block(row_sb(hw, 9, sb), kZero, sc, 0, rng);
        fill_q3_k_block(row_sb(hw, 10, sb), kNaN, sc, 0, rng);
        set_uniform(sc, +31);
        fill_q3_k_block(row_sb(hw, 11, sb), kPosInf, sc, 0, rng);
        set_uniform(sc, -32);
        fill_q3_k_block(row_sb(hw, 12, sb), kNegInf, sc, 0, rng);
        // Rows 13..15: mixed boundary scales.
        for (int r = 13; r < 16; ++r) {
            for (int i = 0; i < 16; ++i) sc[i] = ((i + r + sb) % 3 == 0) ? -32 : (((i + r) & 1) ? -31 : 31);
            fill_q3_k_block(row_sb(hw, r, sb), (r & 1) ? kNeg : kPos, sc, -1, rng);
        }
    }

    // CTA 1 (rows 16..31): strictly NO -32 anywhere (guarantees warp-uniform no_m32 == true SWAR fast path)
    // exercising every boundary scale in {-31, -16, -1, 0, +1, +16, +31} and all u in [0..7].
    const int fast_scales[7] = {-31, -16, -1, 0, +1, +16, +31};
    for (int r = 16; r < 32; ++r) {
        for (int sb = 0; sb < 2; ++sb) {
            for (int i = 0; i < 16; ++i) sc[i] = fast_scales[(r * 5 + sb * 3 + i) % 7];
            const int um = (r < 24) ? (r - 16) : -1;  // rows 16..23 test uniform u=0..7, rows 24..31 random
            fill_q3_k_block(row_sb(hw, r, sb), (r & 1) ? kNeg : kPos, sc, um, rng);
        }
    }

    // CTA 2 (rows 32..47): single-lane -32 triggers in otherwise-clean warp (tests __all_sync):
    //   row 35 (g=3, pa), sb=0, is=7 (wp=1, s=1, sha=-32, u=0)
    //   row 42 (g=2, pb), sb=1, is=12 (wp=3, s=0, slb=-32, u=0)
    for (int r = 32; r < 48; ++r) {
        for (int sb = 0; sb < 2; ++sb) {
            for (int i = 0; i < 16; ++i) sc[i] = fast_scales[(r * 3 + sb * 7 + i) % 7];
            int um = -1;
            if (r == 35 && sb == 0) { sc[7] = -32; um = 0; }
            if (r == 42 && sb == 1) { sc[12] = -32; um = 0; }
            fill_q3_k_block(row_sb(hw, r, sb), kPos, sc, um, rng);
        }
    }

    hw_sanitized = hw;
    for (int sb = 0; sb < 2; ++sb) {
        set_block_d_bits(kTypeQ3K, row_sb(hw_sanitized, 10, sb), kZero);
        set_block_d_bits(kTypeQ3K, row_sb(hw_sanitized, 11, sb), kZero);
        set_block_d_bits(kTypeQ3K, row_sb(hw_sanitized, 12, sb), kZero);
    }

    std::normal_distribution<float> x_dist(0.35f, 0.9f);
    std::vector<float> hx(static_cast<size_t>(kMaxCols) * n_in);
    for (float& v : hx) v = x_dist(rng);

    const size_t xq_bytes = static_cast<size_t>(kMaxCols) * strata::kernels::native_q8_1_bytes(n_in);
    const size_t max_y_bytes = static_cast<size_t>(kMaxCols) * n_out * sizeof(float);

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    ck(cudaMalloc(&d_w, hw.size()), "q3k adv d_w");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "q3k adv d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "q3k adv d_xq");
    ck(cudaMalloc(&d_y, max_y_bytes), "q3k adv d_y");
    ck(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "q3k adv h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "q3k adv h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * kMaxCols, 1, st);
    ck(cudaStreamSynchronize(st), "q3k adv sync quant");

    std::vector<HostQ81Block> hxq(static_cast<size_t>(kMaxCols) * (n_in / 32));
    ck(cudaMemcpy(hxq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "q3k adv d2h xq");

    // ncols=1 must cleanly decline.
    expect(!strata::poly::wide_mmvq::run_iq(kTypeQ3K, d_w, d_xq, d_y, n_in, n_out, 1, st, 1.0f),
           "Q3_K adversarial ncols=1 declines");

    const std::vector<int> adv_cols = {2, 7, 8, 9, 15, 16, 32};
    const std::vector<float> adv_scales = {1.0f, 0.375f, -1.5f};
    for (int ncols : adv_cols) {
        const size_t n_elem = static_cast<size_t>(ncols) * n_out;
        const size_t y_bytes = n_elem * sizeof(float);
        for (float sc_out : adv_scales) {
            ck(cudaMemsetAsync(d_y, 0, y_bytes, st), "q3k adv zero y");
            const bool ok = strata::poly::wide_mmvq::run_iq(kTypeQ3K, d_w, d_xq, d_y, n_in, n_out, ncols, st, sc_out);
            ck(cudaStreamSynchronize(st), "q3k adv sync");
            expect(ok, "Q3_K adversarial run_iq launched");
            std::vector<float> y_got(n_elem);
            ck(cudaMemcpy(y_got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost), "q3k adv d2h");
            const auto y_exp = compute_cpu_ref_from_q8_1(kTypeQ3K, hw_sanitized, hxq, n_in, n_out, ncols, sc_out);
            const ErrMetrics e = compare_outputs(y_got, y_exp);
            if (e.non_finite != 0 || e.rel_l2 > 1e-5 || e.max_abs > 1e-4 * e.scale_norm) {
                std::fprintf(stderr, "Q3_K ADV FAIL nc=%d sc=%.3f: nonfin=%d max_abs=%.3e rel_l2=%.3e\n",
                             ncols, sc_out, e.non_finite, e.max_abs, e.rel_l2);
            }
            expect(e.non_finite == 0 && e.rel_l2 <= 1e-5 && e.max_abs <= 1e-4 * e.scale_norm,
                   "Q3_K adversarial matches exact CPU FP32 reference");
            for (int c = 0; c < ncols; ++c) {
                for (int r : {6, 9, 10, 11, 12}) {
                    expect(y_got[static_cast<size_t>(c) * n_out + r] == 0.0f,
                           "Q3_K adversarial zero/NaN/Inf row equals exact 0.0f");
                }
            }
        }
    }

    // run_many_iq (n_segs = 2, 3, 4) slicing the adversarial 3-CTA weight buffer into separate segments.
    const uint8_t* const d_w_bytes = static_cast<const uint8_t*>(d_w);
    const void* seg_ws[4] = {
        d_w_bytes + 0 * 16 * rb,   // CTA 0: sc=-32 + NaN/Inf
        d_w_bytes + 1 * 16 * rb,   // CTA 1: pure no_m32 SWAR fast path
        d_w_bytes + 2 * 16 * rb,   // CTA 2: single-lane -32 __all_sync trigger
        d_w_bytes + 0 * 16 * rb,   // CTA 0 repeated as 4th segment
    };
    const int seg_row0[4] = {0, 16, 32, 0};
    float* d_ys[4]{};
    for (int s = 0; s < 4; ++s) {
        ck(cudaMalloc(&d_ys[s], static_cast<size_t>(kMaxCols) * 16 * sizeof(float)), "q3k adv many y");
    }
    for (int n_segs : {2, 3, 4}) {
        for (int ncols : {2, 7, 8, 9, 15, 16, 32}) {
            for (float sc_out : {1.0f, 0.375f}) {
                strata::poly::wide_mmvq::ManySeg segs[4]{};
                for (int s = 0; s < n_segs; ++s) {
                    ck(cudaMemsetAsync(d_ys[s], 0, static_cast<size_t>(ncols) * 16 * sizeof(float), st),
                       "q3k adv many zero");
                    segs[s] = {seg_ws[s], d_ys[s], 16};
                }
                const bool ok = strata::poly::wide_mmvq::run_many_iq(kTypeQ3K, segs, n_segs, d_xq, n_in, ncols, st, sc_out);
                ck(cudaStreamSynchronize(st), "q3k adv many sync");
                expect(ok, "Q3_K adversarial run_many_iq launched");
                const auto y_all_exp = compute_cpu_ref_from_q8_1(kTypeQ3K, hw_sanitized, hxq, n_in, n_out, ncols, sc_out);
                for (int s = 0; s < n_segs; ++s) {
                    const size_t ne = static_cast<size_t>(ncols) * 16;
                    std::vector<float> y_got(ne), y_exp(ne);
                    ck(cudaMemcpy(y_got.data(), d_ys[s], ne * sizeof(float), cudaMemcpyDeviceToHost), "q3k adv many d2h");
                    for (int c = 0; c < ncols; ++c) {
                        for (int r = 0; r < 16; ++r) {
                            y_exp[static_cast<size_t>(c) * 16 + r] =
                                y_all_exp[static_cast<size_t>(c) * n_out + (seg_row0[s] + r)];
                        }
                    }
                    const ErrMetrics e = compare_outputs(y_got, y_exp);
                    expect(e.non_finite == 0 && e.rel_l2 <= 1e-5 && e.max_abs <= 1e-4 * e.scale_norm,
                           "Q3_K adversarial run_many_iq matches exact CPU FP32 reference");
                }
            }
        }
    }

    for (int s = 0; s < 4; ++s) cudaFree(d_ys[s]);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y);
    std::printf("[wide_mmvq_iq] Q3_K    ADVERSARIAL PASS (sc=-32/+128 boundary, -31/0/+31, NaN/Inf, ncols=1..32, run_many 2..4)\n");
}

void bench_one_shape(int type, int n_out, int n_in, int iters, cudaStream_t st) {
    constexpr int kMs[6] = {2, 4, 8, 16, 32, 60};
    constexpr int kMaxM = 60;
    const size_t w_bytes = strata::quant::row_bytes(type, n_in) * static_cast<size_t>(n_out);
    const size_t xq_row = strata::kernels::native_q8_1_bytes(n_in);
    const size_t max_xq_bytes = static_cast<size_t>(kMaxM) * xq_row;
    const size_t max_y_bytes = static_cast<size_t>(kMaxM) * static_cast<size_t>(n_out) * sizeof(float);

    std::mt19937 rng(700 + type * 13 + n_out);
    const auto hw = make_synth_blocks(type, n_out, n_in, rng);
    std::vector<float> hx(static_cast<size_t>(kMaxM) * static_cast<size_t>(n_in), 0.25f);

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    ck(cudaMalloc(&d_w, w_bytes), "bench d_w");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "bench d_x");
    ck(cudaMalloc(&d_xq, max_xq_bytes), "bench d_xq");
    ck(cudaMalloc(&d_y, max_y_bytes), "bench d_y");
    ck(cudaMemcpy(d_w, hw.data(), w_bytes, cudaMemcpyHostToDevice), "bench h2d w");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d x");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, n_in * kMaxM, 1, st);
    ck(cudaStreamSynchronize(st), "bench setup sync");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    for (int m : kMs) {
        const size_t total_bytes =
            w_bytes + static_cast<size_t>(m) * xq_row + static_cast<size_t>(m) * static_cast<size_t>(n_out) * sizeof(float);

        for (int i = 0; i < 6; ++i) run_native_step8(type, d_w, d_xq, d_y, n_in, n_out, m, st);
        ck(cudaEventRecord(ev0, st), "rec nat 0");
        for (int i = 0; i < iters; ++i) run_native_step8(type, d_w, d_xq, d_y, n_in, n_out, m, st);
        ck(cudaEventRecord(ev1, st), "rec nat 1");
        ck(cudaEventSynchronize(ev1), "sync nat");
        float nat_ms_tot = 0.0f;
        ck(cudaEventElapsedTime(&nat_ms_tot, ev0, ev1), "elapsed nat");
        const double nat_ms = static_cast<double>(nat_ms_tot) / iters;

        for (int i = 0; i < 6; ++i) {
            if (!strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y, n_in, n_out, m, st)) {
                std::fprintf(stderr, "bench: wide_mmvq::run returned false for type=%d m=%d\n", type, m);
                std::exit(1);
            }
        }
        ck(cudaEventRecord(ev0, st), "rec wide 0");
        for (int i = 0; i < iters; ++i) {
            (void) strata::poly::wide_mmvq::run(type, d_w, d_xq, d_y, n_in, n_out, m, st);
        }
        ck(cudaEventRecord(ev1, st), "rec wide 1");
        ck(cudaEventSynchronize(ev1), "sync wide");
        float wide_ms_tot = 0.0f;
        ck(cudaEventElapsedTime(&wide_ms_tot, ev0, ev1), "elapsed wide");
        const double wide_ms = static_cast<double>(wide_ms_tot) / iters;

        const double nat_gbs = static_cast<double>(total_bytes) / (nat_ms * 1e6);
        const double wide_gbs = static_cast<double>(total_bytes) / (wide_ms * 1e6);
        const double speedup = nat_ms / wide_ms;
        std::printf("%-7s %6dx%-4d M=%2d | native=%7.3f ms (%6.1f GB/s) | wide=%7.3f ms (%6.1f GB/s) | %5.2fx\n",
                    type_name(type), n_out, n_in, m, nat_ms, nat_gbs, wide_ms, wide_gbs, speedup);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_y);
}

int run_bench(int filter_type, int iters, cudaStream_t st) {
    std::printf("=== wide_mmvq_iq Gate 0 Benchmark (iters=%d) ===\n", iters);
    for (int tp : kIqTypes) {
        if (filter_type >= 0 && tp != filter_type) continue;
        bench_one_shape(tp, 19968, 6656, iters, st);
        if (tp == 23) {
            bench_one_shape(tp, 202048, 6656, iters, st);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int filter_type = -1;
    int bench_iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--type") == 0 && i + 1 < argc) {
            filter_type = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = std::max(1, std::atoi(argv[++i]));
        }
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("wide_mmvq_iq_test: no CUDA device; skipping (77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    std::printf("wide_mmvq_iq_test: GPU %s (sm_%d%d, SMs=%d), supported=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                strata::poly::wide_mmvq::device_supported() ? 1 : 0);
    if (!strata::poly::wide_mmvq::device_supported()) {
        std::printf("wide_mmvq_iq_test: device < sm_80; skipping (77)\n");
        return 77;
    }

    strata::poly::wide_mmvq::warm();
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    if (do_bench) {
        const int rc = run_bench(filter_type, bench_iters, st);
        cudaStreamDestroy(st);
        return rc;
    }

    // 0. Compile-time / host type_supported sanity checks.
    for (int tp : kIqTypes) {
        expect(strata::poly::wide_mmvq::iq_type_supported(tp), "iq_type_supported accepts all 8 IQ/K types");
        expect(strata::poly::wide_mmvq::type_supported(tp), "type_supported accepts all 8 IQ/K types");
    }
    expect(!strata::poly::wide_mmvq::iq_type_supported(8) && !strata::poly::wide_mmvq::iq_type_supported(12) &&
               !strata::poly::wide_mmvq::iq_type_supported(13) && !strata::poly::wide_mmvq::iq_type_supported(14),
           "iq_type_supported leaves Q8_0/Q4_K/Q5_K/Q6_K to wide_mmvq.cu");

    const std::vector<int> full_cols = {2, 3, 4, 8, 9, 15, 16, 17, 32, 33, 48, 60, 64};
    const std::vector<int> muse_cols = {2, 8, 16, 32, 60, 64};
    const std::vector<int> many_cols = {2, 8, 15, 16, 17, 32, 48, 64};
    const std::vector<float> both_scales = {1.0f, 0.375f};
    const std::vector<float> unit_scale = {1.0f};

    for (int tp : kIqTypes) {
        // 1. Hostile edge cases (d=0, negative scale, max codes, d=NaN/+Inf/-Inf, guard rejections).
        run_hostile_edge_cases(tp, st);

        // 2. Full ncols sweep (2..64) + both scales (1.0, 0.375) + exact CPU FP32 + native_mmvq parity
        //    across n_in={256, 2048} and n_out={16, 17, 256}.
        run_parity_case(tp, 256, 16, full_cols, both_scales, /*check_cpu_ref=*/true, /*check_graph=*/false, 0u, 0u, st);
        run_parity_case(tp, 256, 17, full_cols, both_scales, /*check_cpu_ref=*/true, /*check_graph=*/true, 2u, 4u, st);
        run_parity_case(tp, 2048, 256, full_cols, both_scales, /*check_cpu_ref=*/true, /*check_graph=*/true, 0u, 0u, st);

        // 3. Large Muse-scale K (n_in=6656, odd/non-power-of-2 nb=26) + large n_out=1024 (hits NTILES=4/8)
        //    + CPU FP32 spot-check at n_in=6656, n_out=17.
        run_parity_case(tp, 6656, 17, muse_cols, both_scales, /*check_cpu_ref=*/true, /*check_graph=*/false, 2u, 0u, st);
        run_parity_case(tp, 6656, 1024, muse_cols, unit_scale, /*check_cpu_ref=*/false, /*check_graph=*/true, 0u, 0u, st);

        // 4. Fused run_many (n_segs=1,2,3,4; aligned + 2B-shifted segment weights; guard rejections)
        //    across NTILES=1/2/4/8 boundaries.
        const int segs1[1] = {33};
        const int segs2[2] = {17, 256};
        const int segs3[3] = {16, 33, 129};
        const int segs4[4] = {16, 17, 64, 128};
        run_many_parity_case(tp, 512, 1, segs1, {2, 16, 64}, /*w_off=*/2u, /*check_guards=*/false, st);
        run_many_parity_case(tp, 2048, 2, segs2, many_cols, /*w_off=*/0u, /*check_guards=*/true, st);
        run_many_parity_case(tp, 512, 3, segs3, {2, 15, 16, 33, 64}, /*w_off=*/2u, /*check_guards=*/false, st);
        run_many_parity_case(tp, 512, 4, segs4, many_cols, /*w_off=*/0u, /*check_guards=*/false, st);

        std::printf("[wide_mmvq_iq] %-7s PASS (all shapes, scales, hostile blocks, run_many, graph)\n", type_name(tp));
    }

    // 5. Explicit Q3_K (11) adversarial full-K SWAR & sc==-32 fallback tests.
    run_q3_k_adversarial_tests(st);

    cudaStreamDestroy(st);
    std::printf("wide_mmvq_iq_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
