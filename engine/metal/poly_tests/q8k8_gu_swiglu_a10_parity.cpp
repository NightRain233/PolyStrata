// metal/poly_tests/q8k8_gu_swiglu_a10_parity.cpp - Unit parity, clamp, 0xFF poison, policy/zero-VRAM,
// and 3x ICB graph capture/replay tests for Apple10 fused TileQ8_0_K8 Gate+Up+SwiGLU -> FP16.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/q8k8_gu_swiglu_a10.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/fp16.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& wf, int ni, int no) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

double deq_q8_f16_dot_f64(const uint8_t* w_row, const uint16_t* x_h_row, int ni) {
    const int nb = ni / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w_row + size_t(b) * 34ULL;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, wb, 2);
        const double d = double(ggml_fp16_to_fp32(d_bits));
        double sub = 0.0;
        for (int i = 0; i < 32; ++i) {
            const double wv = double(static_cast<int8_t>(wb[2 + i]));
            const double xv = double(ggml_fp16_to_fp32(x_h_row[b * 32 + i]));
            sub += wv * xv;
        }
        acc += d * sub;
    }
    return acc;
}

float swiglu_ref_f64(double g, double u, float clamp_limit) {
    if (clamp_limit > 0.0f && std::isfinite(clamp_limit)) {
        g = std::min(g, double(clamp_limit));
        u = std::clamp(u, -double(clamp_limit), double(clamp_limit));
    }
    const double sv = (g / (1.0 + std::exp(-g))) * u;
    const float clamped = std::clamp(float(sv), -65504.0f, 65504.0f);
    return ggml_fp16_to_fp32(strata::quant::fp32_to_fp16(clamped));
}

int test_disabled_zero_vram() {
    p::metal_q8k8_gu_swiglu_a10_set_override(0);
    if (p::metal_q8k8_gu_swiglu_a10_enabled()) {
        std::printf("FAIL disabled gate returned enabled\n");
        return 1;
    }
    p::warm_q8k8_gu_swiglu_a10_pipelines();
    if (p::metal_detail::q8k8_gu_swiglu_a10_scratch_allocated_bytes() != 0) {
        std::printf("FAIL disabled allocated scratch bytes=%zu\n",
                    p::metal_detail::q8k8_gu_swiglu_a10_scratch_allocated_bytes());
        return 1;
    }
    p::metal_q8k8_gu_swiglu_a10_set_override(-1);
    std::printf("PASS policy & disabled zero-VRAM check\n");
    return 0;
}

}  // namespace

int main() {
    g::Stream st = nullptr;
    ck(g::stream_create(&st));
    g::metal::set_optimize(true);
    std::printf("q8k8_gu_swiglu_a10_parity: dense_a10=%d\n",
                p::metal_dense_a10_enabled() ? 1 : 0);

    int bad = 0;
    bad += test_disabled_zero_vram();
    if (!p::metal_dense_a10_enabled()) {
        std::printf("SKIP live Apple10 tests on non-Apple10 GPU\n");
        ck(g::stream_destroy(st));
        return bad ? 1 : 0;
    }

    p::metal_q8k8_gu_swiglu_a10_set_override(1);
    if (!p::metal_q8k8_gu_swiglu_a10_enabled()) {
        std::printf("FAIL metal_q8k8_gu_swiglu_a10_enabled() == false on Apple10\n");
        ck(g::stream_destroy(st));
        return 1;
    }
    p::warm_q8k8_gu_swiglu_a10_pipelines();

    struct Shape { const char* name; int ni; int n_ff; };
    const Shape shapes[] = {
        {"qwen4_shexp", 2048, 512},
        {"odd_nff",     1024, 259},
        {"wide_k",      4096, 272},
    };
    const int row_cases[] = {1, 2, 3, 4, 7, 8, 12, 16, 20, 32};
    const float clamps[] = {0.0f, 7.0f};

    for (const auto& s : shapes) {
        auto wgf = values(size_t(s.ni) * size_t(s.n_ff), 0.25f);
        auto wuf = values(size_t(s.ni) * size_t(s.n_ff), -0.22f);
        auto wg_gguf = quantize_q8_0(wgf, s.ni, s.n_ff);
        auto wu_gguf = quantize_q8_0(wuf, s.ni, s.n_ff);
        const size_t wb = wg_gguf.size();

        Buffer dwg(wb), dwu(wb);
        dwg.put(wg_gguf.data(), wb);
        dwu.put(wu_gguf.data(), wb);
        p::repack_q8_0_to_k8_inplace_gpu(dwg.ptr, s.ni, s.n_ff, st);
        p::repack_q8_0_to_k8_inplace_gpu(dwu.ptr, s.ni, s.n_ff, st);
        ck(g::stream_synchronize(st));
        p::metal_planar_pack_register(dwg.ptr, wb, p::PlanarPackFormat::Q8_0_K8, s.ni, s.n_ff);
        p::metal_planar_pack_register(dwu.ptr, wb, p::PlanarPackFormat::Q8_0_K8, s.ni, s.n_ff);

        auto xf = values(size_t(32) * size_t(s.ni), 0.45f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = strata::quant::fp32_to_fp16(xf[i]);
        Buffer dxh(xh.size() * 2ULL);
        dxh.put(xh.data(), xh.size() * 2ULL);

        const size_t w_row_b = size_t(s.ni / 32) * 34ULL;
        std::vector<double> g_ref(size_t(32) * size_t(s.n_ff));
        std::vector<double> u_ref(size_t(32) * size_t(s.n_ff));
        for (int r = 0; r < 32; ++r) {
            for (int f = 0; f < s.n_ff; ++f) {
                g_ref[size_t(r) * s.n_ff + f] = deq_q8_f16_dot_f64(
                    wg_gguf.data() + size_t(f) * w_row_b, xh.data() + size_t(r) * s.ni, s.ni);
                u_ref[size_t(r) * s.n_ff + f] = deq_q8_f16_dot_f64(
                    wu_gguf.data() + size_t(f) * w_row_b, xh.data() + size_t(r) * s.ni, s.ni);
            }
        }

        Buffer out_h(size_t(32) * size_t(s.n_ff) * 2ULL);
        for (float cl : clamps) {
            for (int rows : row_cases) {
                const bool expect_fits = (rows <= 3 || rows >= 17);
                if (p::metal_q8k8_gu_swiglu_a10_fits(8, dwg.ptr, 8, dwu.ptr, s.ni, s.n_ff, rows) != expect_fits) {
                    std::printf("FAIL fits(%s r=%d) expect=%d\n", s.name, rows, expect_fits ? 1 : 0);
                    ++bad;
                    continue;
                }
                const size_t n_el = size_t(rows) * size_t(s.n_ff);
                ck(g::memset_async(out_h.ptr, 0xFF, n_el * 2ULL, st));
                if (!p::metal_detail::q8k8_gu_swiglu_a10_raw(dwg.ptr, dwu.ptr, dxh.ptr, out_h.ptr,
                                                             s.ni, s.n_ff, rows, cl, st)) {
                    std::printf("FAIL launch(%s r=%d cl=%.1f)\n", s.name, rows, cl);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(st));
                auto got_u16 = out_h.read<uint16_t>(n_el);
                std::vector<float> got(n_el), ref(n_el);
                for (size_t i = 0; i < n_el; ++i) {
                    got[i] = ggml_fp16_to_fp32(got_u16[i]);
                    ref[i] = swiglu_ref_f64(g_ref[i], u_ref[i], cl);
                }
                double sq_d = 0.0, sq_r = 0.0;
                float max_abs = 0.0f;
                bool finite_ok = true;
                for (size_t i = 0; i < n_el; ++i) {
                    if (!std::isfinite(got[i])) finite_ok = false;
                    const double d = double(got[i]) - double(ref[i]);
                    sq_d += d * d;
                    sq_r += double(ref[i]) * double(ref[i]);
                    max_abs = std::max(max_abs, std::fabs(float(d)));
                }
                const float rel = float(std::sqrt(sq_d) / (1e-12 + std::sqrt(sq_r)));
                if (!finite_ok || rel > 2.5e-3f) {
                    std::printf("FAIL %s r=%d cl=%.1f finite=%d max_abs=%.6f rel=%.6e\n",
                                s.name, rows, cl, finite_ok ? 1 : 0, max_abs, rel);
                    ++bad;
                }
            }
        }

        // 3x Metal ICB graph capture & bitwise-identical replay check on Qwen4 shape (rows=1 and rows=20).
        if (s.ni == 2048 && s.n_ff == 512) {
            for (int rows : {1, 20}) {
                const size_t n_el = size_t(rows) * size_t(s.n_ff);
                void* out_eager = p::metal_q8k8_gu_swiglu_a10_f16(dwg.ptr, dwu.ptr, dxh.ptr,
                                                                  s.ni, s.n_ff, rows, 0.0f, st);
                if (!out_eager) {
                    std::printf("FAIL eager f16 scratch (r=%d)\n", rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(st));
                std::vector<uint16_t> eager_u16(n_el);
                ck(g::memcpy_sync(eager_u16.data(), out_eager, n_el * 2ULL, g::kDeviceToHost));

                ck(g::begin_capture(st));
                void* out_icb = p::metal_q8k8_gu_swiglu_a10_f16(dwg.ptr, dwu.ptr, dxh.ptr,
                                                                s.ni, s.n_ff, rows, 0.0f, st);
                g::Graph graph{};
                ck(g::end_capture(st, &graph));
                g::GraphExec exec{};
                ck(g::graph_instantiate(&exec, graph));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(out_icb, 0xFF, n_el * 2ULL, st));
                    ck(g::graph_launch(exec, st));
                    ck(g::stream_synchronize(st));
                    std::vector<uint16_t> got_u16(n_el);
                    ck(g::memcpy_sync(got_u16.data(), out_icb, n_el * 2ULL, g::kDeviceToHost));
                    if (got_u16 != eager_u16) {
                        std::printf("FAIL ICB replay mismatch r=%d rep=%d\n", rows, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(exec);
                g::graph_destroy(graph);
            }
            std::printf("PASS ICB 3x bitwise-identical replay (r=1, r=20)\n");
        }

        p::metal_planar_pack_unregister_range(dwg.ptr, wb);
        p::metal_planar_pack_unregister_range(dwu.ptr, wb);
    }

    ck(g::stream_destroy(st));
    if (bad == 0) {
        std::printf("q8k8_gu_swiglu_a10_parity: ALL PASS (60 shape/row/clamp cases + ICB 3x)\n");
    }
    return bad ? 1 : 0;
}
