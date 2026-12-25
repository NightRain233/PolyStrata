// src/poly/bf16_wide_gemv_test.cu - Unit & parity test suite for opt-in wide BF16 multi-row GEMV
// (STRATA_POLY_CUDA_BF16_WIDE_GEMV=1, 1 <= rows <= 64, single gemv_bf16 & paired gemv_pair).
//
// Verifies:
//  1. Default-OFF behavior when STRATA_POLY_CUDA_BF16_WIDE_GEMV is unset, plus override toggle.
//  2. FP32 parity (max_abs_err < 1e-5) vs host FP64 reference across:
//     - n_in = 256, 264, 512, 2048 (covers nw = 1, 2, 8 and partial-warp tid < n8)
//     - single n_out = 128, 257, 1024, 1027, 10240 (covers vec8_wide and 4out with odd tails)
//     - pairs (257, 257), (10240, 2048), (128, 257), (257, 1025), (256, 1) (no w1/w2 mixing)
//     - rows = 1, 7, 16, 17, 31, 32, 33, 63, 64 (plus sentinel checks against OOB writes)
//  3. Parity between wide-ON and default-OFF paths.
//  4. Bit-exact CUDA Graph capture + replay parity vs eager execution.
//  5. Clean fallback for unaligned pointers, rows > 64, and grouped rows_per_x != n_out.
#include "bf16_wide_gemv.hpp"
#include "strata/poly/kernels.hpp"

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

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + rounding) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void compute_ref_plain(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows) {
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + static_cast<size_t>(t) * n_in;
        float* yr = y + static_cast<size_t>(t) * n_out;
        for (int o = 0; o < n_out; ++o) {
            const uint16_t* wr = w + static_cast<size_t>(o) * n_in;
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) {
                acc += static_cast<double>(bf16_to_f32(wr[i])) * static_cast<double>(xr[i]);
            }
            yr[o] = static_cast<float>(acc);
        }
    }
}

void compute_ref_grouped(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    const int groups = n_out / rows_per_x;
    for (int t = 0; t < rows; ++t) {
        const float* xt = x + static_cast<size_t>(t) * groups * n_in;
        float* yt = y + static_cast<size_t>(t) * n_out;
        for (int o = 0; o < n_out; ++o) {
            const uint16_t* wr = w + static_cast<size_t>(o) * n_in;
            const float* xr = xt + static_cast<size_t>(o / rows_per_x) * n_in;
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) {
                acc += static_cast<double>(bf16_to_f32(wr[i])) * static_cast<double>(xr[i]);
            }
            yt[o] = static_cast<float>(acc);
        }
    }
}

bool check_sentinel(const std::vector<float>& buf, size_t offset_floats, size_t count_floats) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf.data() + offset_floats);
    const size_t nbytes = count_floats * sizeof(float);
    for (size_t i = 0; i < nbytes; ++i) {
        if (p[i] != 0xA5u) return false;
    }
    return true;
}

double max_abs_diff(const float* got, const float* ref, size_t n, int* nonfinite) {
    double mx = 0.0;
    int nf = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++nf;
            continue;
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > mx) mx = d;
    }
    if (nonfinite) *nonfinite = nf;
    return mx;
}

struct OverrideGuard {
    ~OverrideGuard() {
        strata::poly::cuda_bf16_wide_gemv_override(-1);
        strata::poly::cuda_fuse_sh_gate_wide_override(-1);
    }
};

}  // namespace

int main() {
    OverrideGuard override_guard;

    // 1. Default-OFF & override contract check.
    const char* env_raw = std::getenv("STRATA_POLY_CUDA_BF16_WIDE_GEMV");
    if (env_raw == nullptr) {
        expect(!strata::poly::cuda_bf16_wide_gemv_enabled(),
               "STRATA_POLY_CUDA_BF16_WIDE_GEMV is default OFF when unset");
    }
    const bool env_state = strata::poly::cuda_bf16_wide_gemv_enabled();
    strata::poly::cuda_bf16_wide_gemv_override(1);
    expect(strata::poly::cuda_bf16_wide_gemv_enabled(), "override(1) enables wide BF16 GEMV");
    strata::poly::cuda_bf16_wide_gemv_override(0);
    expect(!strata::poly::cuda_bf16_wide_gemv_enabled(), "override(0) disables wide BF16 GEMV");
    strata::poly::cuda_bf16_wide_gemv_override(-1);
    expect(strata::poly::cuda_bf16_wide_gemv_enabled() == env_state, "override(-1) restores env state");

    const char* sh_env_raw = std::getenv("STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE");
    if (sh_env_raw == nullptr) {
        expect(!strata::poly::cuda_fuse_sh_gate_wide_enabled(),
               "STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE is default OFF when unset");
    }
    const bool sh_env_state = strata::poly::cuda_fuse_sh_gate_wide_enabled();
    strata::poly::cuda_fuse_sh_gate_wide_override(1);
    expect(strata::poly::cuda_fuse_sh_gate_wide_enabled(), "override(1) enables wide sh_gate fuse");
    strata::poly::cuda_fuse_sh_gate_wide_override(0);
    expect(!strata::poly::cuda_fuse_sh_gate_wide_enabled(), "override(0) disables wide sh_gate fuse");
    strata::poly::cuda_fuse_sh_gate_wide_override(-1);
    expect(strata::poly::cuda_fuse_sh_gate_wide_enabled() == sh_env_state, "override(-1) restores sh_gate env state");

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("bf16_wide_gemv_test: no CUDA device; skipping (checked default-OFF=%d)\n",
                    g_failed == 0 ? 1 : 0);
        return g_failed ? 1 : 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("bf16_wide_gemv_test: GPU %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");

    constexpr int kMaxIn = 2048;
    constexpr int kMaxOut1 = 10240;
    constexpr int kMaxOut2 = 2048;
    constexpr int kMaxRows = 65;  // includes fallback rows=65 test
    constexpr double kTol = 1e-5;

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    std::vector<uint16_t> h_w1(static_cast<size_t>(kMaxOut1) * kMaxIn);
    std::vector<uint16_t> h_w2(static_cast<size_t>(kMaxOut2) * kMaxIn);
    std::vector<float> h_x(static_cast<size_t>(kMaxRows) * kMaxIn * 4u);  // *4 for grouped rows_per_x test
    for (uint16_t& v : h_w1) v = f32_to_bf16(w_dist(rng));
    for (uint16_t& v : h_w2) v = f32_to_bf16(w_dist(rng));
    for (float& v : h_x) v = x_dist(rng);

    uint16_t *d_w1 = nullptr, *d_w2 = nullptr;
    float *d_x = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    ck(cudaMalloc(&d_w1, (h_w1.size() + 16u) * sizeof(uint16_t)), "malloc d_w1");
    ck(cudaMalloc(&d_w2, (h_w2.size() + 16u) * sizeof(uint16_t)), "malloc d_w2");
    ck(cudaMalloc(&d_x, (h_x.size() + 16u) * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_y1, static_cast<size_t>(kMaxRows + 1) * kMaxOut1 * sizeof(float)), "malloc d_y1");
    ck(cudaMalloc(&d_y2, static_cast<size_t>(kMaxRows + 1) * kMaxOut2 * sizeof(float)), "malloc d_y2");

    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    std::vector<float> h_ref1(static_cast<size_t>(kMaxRows) * kMaxOut1);
    std::vector<float> h_ref2(static_cast<size_t>(kMaxRows) * kMaxOut2);
    std::vector<float> h_got1(static_cast<size_t>(kMaxRows + 1) * kMaxOut1);
    std::vector<float> h_got2(static_cast<size_t>(kMaxRows + 1) * kMaxOut2);

    const int n_ins[] = {256, 264, 512, 2048};
    const int single_outs[] = {128, 257, 1024, 1027, 10240};
    const int pair_outs[][2] = {
        {257, 257},
        {10240, 2048},
        {128, 257},
        {257, 1025},
        {256, 1},
    };
    const int rows_list[] = {1, 7, 16, 17, 31, 32, 33, 63, 64};

    double worst_single = 0.0;
    double worst_pair = 0.0;

    // 2. Single gemv_bf16 & paired gemv_pair(1, ...) parity across all shapes and row counts.
    for (int n_in : n_ins) {
        const size_t w1_elems = static_cast<size_t>(kMaxOut1) * n_in;
        const size_t w2_elems = static_cast<size_t>(kMaxOut2) * n_in;
        ck(cudaMemcpy(d_w1, h_w1.data(), w1_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w1");
        ck(cudaMemcpy(d_w2, h_w2.data(), w2_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d w2");

        // Compute host FP64 reference ONCE for all 64 rows at max n_out for this n_in.
        compute_ref_plain(h_w1.data(), h_x.data(), h_ref1.data(), n_in, kMaxOut1, 64);
        compute_ref_plain(h_w2.data(), h_x.data(), h_ref2.data(), n_in, kMaxOut2, 64);

        auto ref_slice = [](const std::vector<float>& full, int full_out, int n_out, int rows,
                            std::vector<float>& dst) {
            dst.resize(static_cast<size_t>(rows) * n_out);
            for (int t = 0; t < rows; ++t) {
                std::memcpy(dst.data() + static_cast<size_t>(t) * n_out,
                            full.data() + static_cast<size_t>(t) * full_out,
                            static_cast<size_t>(n_out) * sizeof(float));
            }
        };

        std::vector<float> ref_sub1, ref_sub2;

        // 2a. Single gemv_bf16
        for (int n_out : single_outs) {
            if (n_in == 264 && n_out == 10240) continue;  // keep partial-warp sweep concise; 1027 still hits 4out
            ref_slice(h_ref1, kMaxOut1, n_out, 64, ref_sub1);
            for (int rows : rows_list) {
                const size_t out_n = static_cast<size_t>(rows) * n_out;
                const size_t sentinel_n = static_cast<size_t>(n_out);
                ck(cudaMemsetAsync(d_y1, 0xA5, (out_n + sentinel_n) * sizeof(float), st), "poison y1");
                strata::poly::cuda_bf16_wide_gemv_override(1);
                strata::poly::gemv_bf16(d_w1, d_x, d_y1, n_in, n_out, n_out, rows, st);
                ck(cudaStreamSynchronize(st), "sync single");
                ck(cudaMemcpy(h_got1.data(), d_y1, (out_n + sentinel_n) * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h single");
                int nf = 0;
                const double err = max_abs_diff(h_got1.data(), ref_sub1.data(), out_n, &nf);
                if (err > worst_single) worst_single = err;
                const bool sent_ok = check_sentinel(h_got1, out_n, sentinel_n);
                if (nf != 0 || err >= kTol || !sent_ok) {
                    std::fprintf(stderr,
                                 "SINGLE FAIL n_in=%d n_out=%d rows=%d: max_abs=%.3e nonfinite=%d sentinel=%d\n",
                                 n_in, n_out, rows, err, nf, sent_ok ? 1 : 0);
                }
                expect(nf == 0 && err < kTol, "gemv_bf16 wide matches FP64 reference < 1e-5");
                expect(sent_ok, "gemv_bf16 wide does not overwrite past rows*n_out");
            }
        }

        // 2b. Paired gemv_pair(1, ...)
        for (const auto& po : pair_outs) {
            const int n_out1 = po[0], n_out2 = po[1];
            if (n_in == 264 && n_out1 == 10240) continue;
            ref_slice(h_ref1, kMaxOut1, n_out1, 64, ref_sub1);
            ref_slice(h_ref2, kMaxOut2, n_out2, 64, ref_sub2);
            for (int rows : rows_list) {
                const size_t out1_n = static_cast<size_t>(rows) * n_out1;
                const size_t out2_n = static_cast<size_t>(rows) * n_out2;
                ck(cudaMemsetAsync(d_y1, 0xA5, (out1_n + n_out1) * sizeof(float), st), "poison pair y1");
                ck(cudaMemsetAsync(d_y2, 0xA5, (out2_n + n_out2) * sizeof(float), st), "poison pair y2");
                strata::poly::cuda_bf16_wide_gemv_override(1);
                strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
                ck(cudaStreamSynchronize(st), "sync pair");
                ck(cudaMemcpy(h_got1.data(), d_y1, (out1_n + n_out1) * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h pair y1");
                ck(cudaMemcpy(h_got2.data(), d_y2, (out2_n + n_out2) * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h pair y2");
                int nf1 = 0, nf2 = 0;
                const double e1 = max_abs_diff(h_got1.data(), ref_sub1.data(), out1_n, &nf1);
                const double e2 = max_abs_diff(h_got2.data(), ref_sub2.data(), out2_n, &nf2);
                const double err = std::max(e1, e2);
                if (err > worst_pair) worst_pair = err;
                const bool s1 = check_sentinel(h_got1, out1_n, static_cast<size_t>(n_out1));
                const bool s2 = check_sentinel(h_got2, out2_n, static_cast<size_t>(n_out2));
                if (nf1 != 0 || nf2 != 0 || err >= kTol || !s1 || !s2) {
                    std::fprintf(stderr,
                                 "PAIR FAIL n_in=%d n_out=(%d,%d) rows=%d: e1=%.3e e2=%.3e nf=%d/%d sent=%d/%d\n",
                                 n_in, n_out1, n_out2, rows, e1, e2, nf1, nf2, s1 ? 1 : 0, s2 ? 1 : 0);
                }
                expect(nf1 == 0 && nf2 == 0 && err < kTol, "gemv_pair wide matches FP64 reference < 1e-5");
                expect(s1 && s2, "gemv_pair wide does not overwrite past rows*n_out");
            }
        }
    }

    // 3. Default-OFF vs Wide-ON parity check on Qwen4 shapes (n_in = 2048 is currently loaded in d_w1/d_w2).
    {
        std::vector<float> h_off1(static_cast<size_t>(64) * kMaxOut1);
        std::vector<float> h_off2(static_cast<size_t>(64) * kMaxOut2);
        for (int rows : {16, 31, 64}) {
            const int n_in = 2048, n_out1 = 10240, n_out2 = 2048;
            const size_t out1_n = static_cast<size_t>(rows) * n_out1;
            const size_t out2_n = static_cast<size_t>(rows) * n_out2;

            strata::poly::cuda_bf16_wide_gemv_override(0);
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
            ck(cudaStreamSynchronize(st), "sync off");
            ck(cudaMemcpy(h_off1.data(), d_y1, out1_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h off1");
            ck(cudaMemcpy(h_off2.data(), d_y2, out2_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h off2");

            strata::poly::cuda_bf16_wide_gemv_override(1);
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
            ck(cudaStreamSynchronize(st), "sync on");
            ck(cudaMemcpy(h_got1.data(), d_y1, out1_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h on1");
            ck(cudaMemcpy(h_got2.data(), d_y2, out2_n * sizeof(float), cudaMemcpyDeviceToHost), "d2h on2");

            int nf1 = 0, nf2 = 0;
            const double d1 = max_abs_diff(h_got1.data(), h_off1.data(), out1_n, &nf1);
            const double d2 = max_abs_diff(h_got2.data(), h_off2.data(), out2_n, &nf2);
            expect(nf1 == 0 && nf2 == 0 && std::max(d1, d2) < kTol,
                   "wide-ON matches default-OFF gemv_pair < 1e-5");
        }
    }

    // 4. CUDA Graph capture + replay parity (bit-exact vs eager) for both vec8_wide and 4out.
    {
        strata::poly::cuda_bf16_wide_gemv_override(1);
        auto check_graph_single = [&](int n_in, int n_out, int rows) {
            ck(cudaMemcpy(d_w1, h_w1.data(), static_cast<size_t>(n_out) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d graph single w1");
            const size_t nbytes = static_cast<size_t>(rows) * n_out * sizeof(float);
            std::vector<float> eager(static_cast<size_t>(rows) * n_out);
            std::vector<float> replay(static_cast<size_t>(rows) * n_out);

            ck(cudaMemsetAsync(d_y1, 0xA5, nbytes, st), "poison eager single");
            strata::poly::gemv_bf16(d_w1, d_x, d_y1, n_in, n_out, n_out, rows, st);
            ck(cudaStreamSynchronize(st), "sync eager single");
            ck(cudaMemcpy(eager.data(), d_y1, nbytes, cudaMemcpyDeviceToHost), "d2h eager single");

            ck(cudaMemsetAsync(d_y1, 0x5A, nbytes, st), "poison graph single");
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture single");
            strata::poly::gemv_bf16(d_w1, d_x, d_y1, n_in, n_out, n_out, rows, st);
            ck(cudaStreamEndCapture(st, &g), "end capture single");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate single");
            ck(cudaGraphLaunch(ge, st), "launch single");
            ck(cudaStreamSynchronize(st), "sync graph single");
            ck(cudaMemcpy(replay.data(), d_y1, nbytes, cudaMemcpyDeviceToHost), "d2h graph single");
            expect(std::memcmp(eager.data(), replay.data(), nbytes) == 0,
                   "CUDA Graph replay matches eager gemv_bf16 bit-for-bit");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        };

        auto check_graph_pair = [&](int n_in, int n_out1, int n_out2, int rows) {
            ck(cudaMemcpy(d_w1, h_w1.data(), static_cast<size_t>(n_out1) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d graph pair w1");
            ck(cudaMemcpy(d_w2, h_w2.data(), static_cast<size_t>(n_out2) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d graph pair w2");
            const size_t nb1 = static_cast<size_t>(rows) * n_out1 * sizeof(float);
            const size_t nb2 = static_cast<size_t>(rows) * n_out2 * sizeof(float);
            std::vector<float> e1(static_cast<size_t>(rows) * n_out1), e2(static_cast<size_t>(rows) * n_out2);
            std::vector<float> r1(static_cast<size_t>(rows) * n_out1), r2(static_cast<size_t>(rows) * n_out2);

            ck(cudaMemsetAsync(d_y1, 0xA5, nb1, st), "poison eager pair y1");
            ck(cudaMemsetAsync(d_y2, 0xA5, nb2, st), "poison eager pair y2");
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
            ck(cudaStreamSynchronize(st), "sync eager pair");
            ck(cudaMemcpy(e1.data(), d_y1, nb1, cudaMemcpyDeviceToHost), "d2h eager pair y1");
            ck(cudaMemcpy(e2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h eager pair y2");

            ck(cudaMemsetAsync(d_y1, 0x5A, nb1, st), "poison graph pair y1");
            ck(cudaMemsetAsync(d_y2, 0x5A, nb2, st), "poison graph pair y2");
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture pair");
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, n_in, n_out1, n_out2, rows, st);
            ck(cudaStreamEndCapture(st, &g), "end capture pair");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate pair");
            ck(cudaGraphLaunch(ge, st), "launch pair");
            ck(cudaStreamSynchronize(st), "sync graph pair");
            ck(cudaMemcpy(r1.data(), d_y1, nb1, cudaMemcpyDeviceToHost), "d2h graph pair y1");
            ck(cudaMemcpy(r2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h graph pair y2");
            expect(std::memcmp(e1.data(), r1.data(), nb1) == 0 && std::memcmp(e2.data(), r2.data(), nb2) == 0,
                   "CUDA Graph replay matches eager gemv_pair bit-for-bit");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        };

        check_graph_single(2048, 10240, 31);
        check_graph_single(2048, 10240, 64);
        check_graph_single(2048, 257, 31);
        check_graph_single(256, 1027, 64);
        check_graph_pair(2048, 257, 257, 31);
        check_graph_pair(2048, 10240, 2048, 64);
        check_graph_pair(256, 257, 1025, 64);
    }

    // 5. Fallback safety checks with wide-ON enabled: unaligned pointers, rows=65, grouped rows_per_x.
    {
        strata::poly::cuda_bf16_wide_gemv_override(1);
        const int n_in = 512, n_out = 256;
        // 5a. Unaligned x (+1 float = +4 B) and w (+1 uint16_t = +2 B).
        {
            const int rows = 33;
            ck(cudaMemcpy(d_w1 + 1, h_w1.data(), static_cast<size_t>(n_out) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d unaligned w");
            ck(cudaMemcpy(d_x + 1, h_x.data(), static_cast<size_t>(rows) * n_in * sizeof(float),
                          cudaMemcpyHostToDevice),
               "h2d unaligned x");
            std::vector<float> ref(static_cast<size_t>(rows) * n_out);
            compute_ref_plain(h_w1.data(), h_x.data(), ref.data(), n_in, n_out, rows);
            strata::poly::gemv_bf16(d_w1 + 1, d_x + 1, d_y1, n_in, n_out, n_out, rows, st);
            ck(cudaStreamSynchronize(st), "sync unaligned");
            ck(cudaMemcpy(h_got1.data(), d_y1, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h unaligned");
            int nf = 0;
            const double err = max_abs_diff(h_got1.data(), ref.data(), ref.size(), &nf);
            expect(nf == 0 && err < kTol, "unaligned pointer fallback matches FP64 reference < 1e-5");
        }
        // 5b. rows = 65 (> GEMV_WIDE_ROWS) fallback.
        {
            const int rows = 65;
            ck(cudaMemcpy(d_w1, h_w1.data(), static_cast<size_t>(n_out) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d rows65 w");
            ck(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(rows) * n_in * sizeof(float),
                          cudaMemcpyHostToDevice),
               "h2d rows65 x");
            std::vector<float> ref(static_cast<size_t>(rows) * n_out);
            compute_ref_plain(h_w1.data(), h_x.data(), ref.data(), n_in, n_out, rows);
            strata::poly::gemv_bf16(d_w1, d_x, d_y1, n_in, n_out, n_out, rows, st);
            ck(cudaStreamSynchronize(st), "sync rows65");
            ck(cudaMemcpy(h_got1.data(), d_y1, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rows65");
            int nf = 0;
            const double err = max_abs_diff(h_got1.data(), ref.data(), ref.size(), &nf);
            expect(nf == 0 && err < kTol, "rows=65 fallback matches FP64 reference < 1e-5");
        }
        // 5c. Grouped GEMV (rows_per_x = 64 != n_out = 256) fallback.
        {
            const int rows = 32, rows_per_x = 64, groups = n_out / rows_per_x;
            ck(cudaMemcpy(d_w1, h_w1.data(), static_cast<size_t>(n_out) * n_in * sizeof(uint16_t),
                          cudaMemcpyHostToDevice),
               "h2d grouped w");
            ck(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(rows) * groups * n_in * sizeof(float),
                          cudaMemcpyHostToDevice),
               "h2d grouped x");
            std::vector<float> ref(static_cast<size_t>(rows) * n_out);
            compute_ref_grouped(h_w1.data(), h_x.data(), ref.data(), n_in, n_out, rows_per_x, rows);
            strata::poly::gemv_bf16(d_w1, d_x, d_y1, n_in, n_out, rows_per_x, rows, st);
            ck(cudaStreamSynchronize(st), "sync grouped");
            ck(cudaMemcpy(h_got1.data(), d_y1, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h grouped");
            int nf = 0;
            const double err = max_abs_diff(h_got1.data(), ref.data(), ref.size(), &nf);
            expect(nf == 0 && err < kTol, "grouped rows_per_x fallback matches FP64 reference < 1e-5");
        }
    }

    // 6. Opt-in STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE=1 checks:
    //    (a) standalone n_out=1 GEMV (BF16 and F32) at rows=32, 33, 64 -> gemv_vec1_kernel
    //    (b) paired (256, 1) BF16 gemv_pair at rows=32, 33, 64 with BF16_WIDE_GEMV forced OFF
    //    (c) CUDA Graph replay bit-exact parity
    {
        OverrideGuard section_guard;
        constexpr int kShIn = 2048;
        constexpr int kShOut1 = 256;
        constexpr int kShOut2 = 1;
        constexpr double kShTol = 1e-4;

        ck(cudaMemcpy(d_w1, h_w1.data(), static_cast<size_t>(kShOut1) * kShIn * sizeof(uint16_t),
                      cudaMemcpyHostToDevice),
           "h2d sh_gate w1");
        ck(cudaMemcpy(d_w2, h_w2.data(), static_cast<size_t>(kShOut2) * kShIn * sizeof(uint16_t),
                      cudaMemcpyHostToDevice),
           "h2d sh_gate w2");
        ck(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(64) * kShIn * sizeof(float),
                      cudaMemcpyHostToDevice),
           "h2d sh_gate x");

        std::vector<float> ref_r1(static_cast<size_t>(64) * kShOut1);
        std::vector<float> ref_r2(static_cast<size_t>(64) * kShOut2);
        compute_ref_plain(h_w1.data(), h_x.data(), ref_r1.data(), kShIn, kShOut1, 64);
        compute_ref_plain(h_w2.data(), h_x.data(), ref_r2.data(), kShIn, kShOut2, 64);

        // 6a. Standalone gemv_bf16 (n_out=1, n_in=2048, rows=32, 33, 64) with fuse_sh_gate_wide=1
        //     both standalone (bf16_wide=0) and composed (bf16_wide=1).
        for (int wide_mode : {0, 1}) {
            strata::poly::cuda_bf16_wide_gemv_override(wide_mode);
            strata::poly::cuda_fuse_sh_gate_wide_override(1);
            for (int rows : {32, 33, 64}) {
                const size_t out_n = static_cast<size_t>(rows) * kShOut2;
                const size_t sent_n = 16;
                ck(cudaMemsetAsync(d_y2, 0xA5, (out_n + sent_n) * sizeof(float), st), "poison sh_gate vec1");
                strata::poly::gemv_bf16(d_w2, d_x, d_y2, kShIn, kShOut2, kShOut2, rows, st);
                ck(cudaStreamSynchronize(st), "sync sh_gate vec1");
                ck(cudaMemcpy(h_got2.data(), d_y2, (out_n + sent_n) * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h sh_gate vec1");
                int nf = 0;
                const double err = max_abs_diff(h_got2.data(), ref_r2.data(), out_n, &nf);
                const bool sent_ok = check_sentinel(h_got2, out_n, sent_n);
                if (nf != 0 || err >= kShTol || !sent_ok) {
                    std::fprintf(stderr,
                                 "SH_GATE VEC1 BF16 FAIL wide=%d rows=%d: max_abs=%.3e nf=%d sent=%d\n",
                                 wide_mode, rows, err, nf, sent_ok ? 1 : 0);
                }
                expect(nf == 0 && err < kShTol, "gemv_bf16 n_out=1 wide sh_gate matches FP64 reference < 1e-4");
                expect(sent_ok, "gemv_bf16 n_out=1 wide sh_gate does not overwrite past rows");
            }
        }

        // 6b. Standalone gemv_f32 (n_out=1, n_in=2048, rows=32, 33, 64) with fuse_sh_gate_wide=1.
        {
            std::vector<float> h_wf32(kShIn);
            for (int i = 0; i < kShIn; ++i) h_wf32[static_cast<size_t>(i)] = bf16_to_f32(h_w2[static_cast<size_t>(i)]);
            float* d_wf32 = nullptr;
            ck(cudaMalloc(&d_wf32, static_cast<size_t>(kShIn) * sizeof(float)), "malloc d_wf32");
            ck(cudaMemcpy(d_wf32, h_wf32.data(), static_cast<size_t>(kShIn) * sizeof(float),
                          cudaMemcpyHostToDevice),
               "h2d d_wf32");
            strata::poly::cuda_bf16_wide_gemv_override(0);
            strata::poly::cuda_fuse_sh_gate_wide_override(1);
            for (int rows : {32, 33, 64}) {
                const size_t out_n = static_cast<size_t>(rows) * kShOut2;
                const size_t sent_n = 16;
                ck(cudaMemsetAsync(d_y2, 0xA5, (out_n + sent_n) * sizeof(float), st), "poison sh_gate f32");
                strata::poly::gemv_f32(d_wf32, d_x, d_y2, kShIn, kShOut2, kShOut2, rows, st);
                ck(cudaStreamSynchronize(st), "sync sh_gate f32");
                ck(cudaMemcpy(h_got2.data(), d_y2, (out_n + sent_n) * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h sh_gate f32");
                int nf = 0;
                const double err = max_abs_diff(h_got2.data(), ref_r2.data(), out_n, &nf);
                const bool sent_ok = check_sentinel(h_got2, out_n, sent_n);
                expect(nf == 0 && err < kShTol, "gemv_f32 n_out=1 wide sh_gate matches FP64 reference < 1e-4");
                expect(sent_ok, "gemv_f32 n_out=1 wide sh_gate does not overwrite past rows");
            }
            cudaFree(d_wf32);
        }

        // 6c. Paired gemv_pair(1, 256, 1) with fuse_sh_gate_wide=1 and bf16_wide_gemv=0 (standalone mode).
        strata::poly::cuda_bf16_wide_gemv_override(0);
        strata::poly::cuda_fuse_sh_gate_wide_override(1);
        for (int rows : {32, 33, 64}) {
            const size_t out1_n = static_cast<size_t>(rows) * kShOut1;
            const size_t out2_n = static_cast<size_t>(rows) * kShOut2;
            const size_t sent2_n = 16;
            ck(cudaMemsetAsync(d_y1, 0xA5, (out1_n + kShOut1) * sizeof(float), st), "poison sh_gate pair y1");
            ck(cudaMemsetAsync(d_y2, 0xA5, (out2_n + sent2_n) * sizeof(float), st), "poison sh_gate pair y2");
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, kShIn, kShOut1, kShOut2, rows, st);
            ck(cudaStreamSynchronize(st), "sync sh_gate pair");
            ck(cudaMemcpy(h_got1.data(), d_y1, (out1_n + kShOut1) * sizeof(float), cudaMemcpyDeviceToHost),
               "d2h sh_gate pair y1");
            ck(cudaMemcpy(h_got2.data(), d_y2, (out2_n + sent2_n) * sizeof(float), cudaMemcpyDeviceToHost),
               "d2h sh_gate pair y2");
            int nf1 = 0, nf2 = 0;
            const double e1 = max_abs_diff(h_got1.data(), ref_r1.data(), out1_n, &nf1);
            const double e2 = max_abs_diff(h_got2.data(), ref_r2.data(), out2_n, &nf2);
            const bool s1 = check_sentinel(h_got1, out1_n, static_cast<size_t>(kShOut1));
            const bool s2 = check_sentinel(h_got2, out2_n, sent2_n);
            if (nf1 != 0 || nf2 != 0 || std::max(e1, e2) >= kShTol || !s1 || !s2) {
                std::fprintf(stderr,
                             "SH_GATE PAIR FAIL rows=%d: e1=%.3e e2=%.3e nf=%d/%d sent=%d/%d\n",
                             rows, e1, e2, nf1, nf2, s1 ? 1 : 0, s2 ? 1 : 0);
            }
            expect(nf1 == 0 && nf2 == 0 && std::max(e1, e2) < kShTol,
                   "gemv_pair (256,1) wide sh_gate standalone matches FP64 reference < 1e-4");
            expect(s1 && s2, "gemv_pair (256,1) wide sh_gate standalone does not overwrite past rows*n_out");
        }

        // 6d. CUDA Graph capture + replay parity for both standalone vec1 and fused (256, 1) pair.
        for (int rows : {32, 64}) {
            const size_t nb1 = static_cast<size_t>(rows) * kShOut1 * sizeof(float);
            const size_t nb2 = static_cast<size_t>(rows) * kShOut2 * sizeof(float);
            std::vector<float> e1(static_cast<size_t>(rows) * kShOut1), e2(static_cast<size_t>(rows) * kShOut2);
            std::vector<float> r1(static_cast<size_t>(rows) * kShOut1), r2(static_cast<size_t>(rows) * kShOut2);

            // Standalone vec1 graph parity
            ck(cudaMemsetAsync(d_y2, 0xA5, nb2, st), "poison eager sh_gate vec1 graph");
            strata::poly::gemv_bf16(d_w2, d_x, d_y2, kShIn, kShOut2, kShOut2, rows, st);
            ck(cudaStreamSynchronize(st), "sync eager sh_gate vec1 graph");
            ck(cudaMemcpy(e2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h eager sh_gate vec1 graph");

            ck(cudaMemsetAsync(d_y2, 0x5A, nb2, st), "poison replay sh_gate vec1 graph");
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture sh_gate vec1");
            strata::poly::gemv_bf16(d_w2, d_x, d_y2, kShIn, kShOut2, kShOut2, rows, st);
            ck(cudaStreamEndCapture(st, &g), "end capture sh_gate vec1");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate sh_gate vec1");
            ck(cudaGraphLaunch(ge, st), "launch sh_gate vec1");
            ck(cudaStreamSynchronize(st), "sync replay sh_gate vec1");
            ck(cudaMemcpy(r2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h replay sh_gate vec1");
            expect(std::memcmp(e2.data(), r2.data(), nb2) == 0,
                   "CUDA Graph replay matches eager gemv_bf16 n_out=1 bit-for-bit");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);

            // Fused (256, 1) pair graph parity
            ck(cudaMemsetAsync(d_y1, 0xA5, nb1, st), "poison eager sh_gate pair graph y1");
            ck(cudaMemsetAsync(d_y2, 0xA5, nb2, st), "poison eager sh_gate pair graph y2");
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, kShIn, kShOut1, kShOut2, rows, st);
            ck(cudaStreamSynchronize(st), "sync eager sh_gate pair graph");
            ck(cudaMemcpy(e1.data(), d_y1, nb1, cudaMemcpyDeviceToHost), "d2h eager sh_gate pair graph y1");
            ck(cudaMemcpy(e2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h eager sh_gate pair graph y2");

            ck(cudaMemsetAsync(d_y1, 0x5A, nb1, st), "poison replay sh_gate pair graph y1");
            ck(cudaMemsetAsync(d_y2, 0x5A, nb2, st), "poison replay sh_gate pair graph y2");
            g = nullptr;
            ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture sh_gate pair");
            strata::poly::gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, kShIn, kShOut1, kShOut2, rows, st);
            ck(cudaStreamEndCapture(st, &g), "end capture sh_gate pair");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate sh_gate pair");
            ck(cudaGraphLaunch(ge, st), "launch sh_gate pair");
            ck(cudaStreamSynchronize(st), "sync replay sh_gate pair");
            ck(cudaMemcpy(r1.data(), d_y1, nb1, cudaMemcpyDeviceToHost), "d2h replay sh_gate pair y1");
            ck(cudaMemcpy(r2.data(), d_y2, nb2, cudaMemcpyDeviceToHost), "d2h replay sh_gate pair y2");
            expect(std::memcmp(e1.data(), r1.data(), nb1) == 0 && std::memcmp(e2.data(), r2.data(), nb2) == 0,
                   "CUDA Graph replay matches eager gemv_pair (256,1) wide sh_gate bit-for-bit");
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        }
    }

    cudaFree(d_w1);
    cudaFree(d_w2);
    cudaFree(d_x);
    cudaFree(d_y1);
    cudaFree(d_y2);
    cudaStreamDestroy(st);

    std::printf("bf16_wide_gemv_test: %d checks, %d failed (worst_single=%.3e, worst_pair=%.3e)\n",
                g_checks, g_failed, worst_single, worst_pair);
    return g_failed ? 1 : 0;
}
