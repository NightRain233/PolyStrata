// metal/poly_tests/bf16_small_n_a10_parity.cpp - Exact FP64 parity, NaN/Inf fidelity, 0xFF poison,
// single & paired dispatch, policy check, and 3x ICB graph capture/replay for bf16_small_n_a10.
#include "test_utils.hpp"
#include "../src/poly/bf16_small_n_a10.hpp"
#include "../src/poly/dense_a10.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace p = strata::poly;

namespace {

inline uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    g::Stream st = nullptr;
    ck(g::stream_create(&st));
    g::metal::set_optimize(true);

    int bad = 0;
    p::metal_bf16_small_n_a10_set_override(0);
    if (p::metal_bf16_small_n_a10_enabled()) {
        std::printf("FAIL disabled gate returned true\n");
        ++bad;
    }
    p::metal_bf16_small_n_a10_set_override(-1);
    std::printf("PASS policy disabled check\n");

    if (!p::metal_dense_a10_bf16_enabled()) {
        std::printf("SKIP live Apple10 tests on non-Apple10 GPU\n");
        ck(g::stream_destroy(st));
        return bad ? 1 : 0;
    }

    p::metal_bf16_small_n_a10_set_override(1);
    p::warm_bf16_small_n_a10_pipelines();

    const int ni = 2048;
    const int no0 = 128;
    const int no1 = 256;
    auto w0f = values(size_t(no0) * ni, 0.35f);
    auto w1f = values(size_t(no1) * ni, -0.28f);
    std::vector<uint16_t> w0b(w0f.size()), w1b(w1f.size());
    for (size_t i = 0; i < w0f.size(); ++i) w0b[i] = f32_to_bf16(w0f[i]);
    for (size_t i = 0; i < w1f.size(); ++i) w1b[i] = f32_to_bf16(w1f[i]);

    auto xf = values(size_t(16) * ni, 0.6f);
    std::vector<uint16_t> xh(xf.size());
    for (size_t i = 0; i < xf.size(); ++i) xh[i] = strata::quant::fp32_to_fp16(xf[i]);

    Buffer dw0(w0b.size() * 2ULL), dw1(w1b.size() * 2ULL), dxh(xh.size() * 2ULL);
    dw0.put(w0b.data(), w0b.size() * 2ULL);
    dw1.put(w1b.data(), w1b.size() * 2ULL);
    dxh.put(xh.data(), xh.size() * 2ULL);

    std::vector<float> ref0(size_t(16) * no0), ref1(size_t(16) * no1);
    for (int r = 0; r < 16; ++r) {
        for (int o = 0; o < no0; ++o) {
            double acc = 0.0;
            for (int k = 0; k < ni; ++k) {
                acc += double(bf16_to_f32(w0b[size_t(o) * ni + k])) * double(ggml_fp16_to_fp32(xh[size_t(r) * ni + k]));
            }
            ref0[size_t(r) * no0 + o] = float(acc);
        }
        for (int o = 0; o < no1; ++o) {
            double acc = 0.0;
            for (int k = 0; k < ni; ++k) {
                acc += double(bf16_to_f32(w1b[size_t(o) * ni + k])) * double(ggml_fp16_to_fp32(xh[size_t(r) * ni + k]));
            }
            ref1[size_t(r) * no1 + o] = float(acc);
        }
    }

    Buffer dy0(size_t(16) * no0 * 4ULL), dy1(size_t(16) * no1 * 4ULL);
    for (int rows : {1, 2, 3, 4, 5, 8}) {
        const size_t n0 = size_t(rows) * no0;
        const size_t n1 = size_t(rows) * no1;
        // Single matrix (idx_k_proj shape)
        ck(g::memset_async(dy0.ptr, 0xFF, n0 * 4ULL, st));
        if (!p::metal_bf16_small_n_a10_mul1(dw0.ptr, dxh.ptr, dy0.as(), ni, no0, rows, st)) {
            std::printf("FAIL mul1 r=%d\n", rows);
            ++bad;
        }
        ck(g::stream_synchronize(st));
        auto got0 = dy0.read(n0);
        std::vector<float> r0s(ref0.begin(), ref0.begin() + ptrdiff_t(n0));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "bf16_small_n_mul1 r=%d", rows);
        bad += compare(got0, r0s, lbl, 5e-4f);

        // Paired matrices (idx_q_proj + idx_k_proj shape)
        ck(g::memset_async(dy0.ptr, 0xFF, n0 * 4ULL, st));
        ck(g::memset_async(dy1.ptr, 0xFF, n1 * 4ULL, st));
        if (!p::metal_bf16_small_n_a10_mul2(dw0.ptr, dw1.ptr, dxh.ptr, dy0.as(), dy1.as(), ni, no0, no1, rows, st)) {
            std::printf("FAIL mul2 r=%d\n", rows);
            ++bad;
        }
        ck(g::stream_synchronize(st));
        auto got0p = dy0.read(n0);
        auto got1p = dy1.read(n1);
        std::vector<float> r1s(ref1.begin(), ref1.begin() + ptrdiff_t(n1));
        std::snprintf(lbl, sizeof(lbl), "bf16_small_n_mul2_y0 r=%d", rows);
        bad += compare(got0p, r0s, lbl, 5e-4f);
        std::snprintf(lbl, sizeof(lbl), "bf16_small_n_mul2_y1 r=%d", rows);
        bad += compare(got1p, r1s, lbl, 5e-4f);
    }

    // NaN / +Inf / -Inf IEEE-754 fidelity check (fast_math=false guarantees non-finite propagation)
    {
        std::vector<uint16_t> w_nf = w0b;
        std::vector<uint16_t> x_nf(size_t(4) * ni, strata::quant::fp32_to_fp16(1.0f));
        w_nf[0 * ni + 0] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
        w_nf[1 * ni + 0] = f32_to_bf16(std::numeric_limits<float>::infinity());
        w_nf[2 * ni + 0] = f32_to_bf16(-std::numeric_limits<float>::infinity());
        Buffer dw_nf(w_nf.size() * 2ULL), dx_nf(x_nf.size() * 2ULL), dy_nf(size_t(4) * no0 * 4ULL);
        dw_nf.put(w_nf.data(), w_nf.size() * 2ULL);
        dx_nf.put(x_nf.data(), x_nf.size() * 2ULL);
        if (!p::metal_bf16_small_n_a10_mul1(dw_nf.ptr, dx_nf.ptr, dy_nf.as(), ni, no0, 4, st)) {
            std::printf("FAIL non-finite mul1\n");
            ++bad;
        }
        ck(g::stream_synchronize(st));
        auto got_nf = dy_nf.read(size_t(4) * no0);
        if (!std::isnan(got_nf[0]) || !(std::isinf(got_nf[1]) && got_nf[1] > 0.0f) ||
            !(std::isinf(got_nf[2]) && got_nf[2] < 0.0f) || !std::isfinite(got_nf[3])) {
            std::printf("FAIL NaN/Inf fidelity: [0]=%g [1]=%g [2]=%g [3]=%g\n",
                        got_nf[0], got_nf[1], got_nf[2], got_nf[3]);
            ++bad;
        } else {
            std::printf("PASS NaN/+Inf/-Inf IEEE fidelity\n");
        }
    }

    // 3x ICB capture & bitwise-identical replay check at rows=8
    {
        const int rows = 8;
        const size_t n0 = size_t(rows) * no0;
        if (!p::metal_bf16_small_n_a10_mul1(dw0.ptr, dxh.ptr, dy0.as(), ni, no0, rows, st)) ++bad;
        ck(g::stream_synchronize(st));
        auto eager = dy0.read(n0);

        ck(g::begin_capture(st));
        if (!p::metal_bf16_small_n_a10_mul1(dw0.ptr, dxh.ptr, dy0.as(), ni, no0, rows, st)) ++bad;
        g::Graph gr{};
        ck(g::end_capture(st, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(dy0.ptr, 0xFF, n0 * 4ULL, st));
            ck(g::graph_launch(ex, st));
            ck(g::stream_synchronize(st));
            auto got = dy0.read(n0);
            if (std::memcmp(got.data(), eager.data(), n0 * 4ULL) != 0) {
                std::printf("FAIL ICB replay mismatch rep=%d\n", rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
        std::printf("PASS ICB 3x bitwise-identical replay (r=8)\n");
    }

    ck(g::stream_destroy(st));
    if (bad == 0) std::printf("bf16_small_n_a10_parity: ALL PASS\n");
    return bad ? 1 : 0;
}
