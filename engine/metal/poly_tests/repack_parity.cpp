// engine/metal/poly_tests/repack_parity.cpp
// Parity, policy, fast-math safety, and hard-abort guard tests for load-time TileQ8_0_K8 /
// TileQ6K_N8 repack (STRATA_METAL_PLANAR_Q8_K8 / STRATA_METAL_PLANAR_Q6K) and selective MTL::MathModeFast.

#include "test_utils.hpp"
#include "mmq.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

extern char** environ;

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& wf, int ni, int no) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

std::vector<uint8_t> quantize_q6_k(const std::vector<float>& wf, int ni, int no) {
    ggml_quantize_init(GGML_TYPE_Q6_K);
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q6_K), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, wf.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

int spawn_expect_sigabrt(const char* exe, const char* flag) {
    char* argv_child[] = {const_cast<char*>(exe), const_cast<char*>(flag), nullptr};
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, exe, nullptr, nullptr, argv_child, environ);
    if (rc != 0) {
        std::printf("FAIL posix_spawn(%s): rc=%d\n", flag, rc);
        return 1;
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        std::printf("FAIL waitpid(%s)\n", flag);
        return 1;
    }
    const bool aborted = WIFSIGNALED(status) && (WTERMSIG(status) == SIGABRT);
    std::printf("%s hard_abort_guard (%s): signaled=%d sig=%d\n",
                aborted ? "PASS" : "FAIL", flag,
                WIFSIGNALED(status) ? 1 : 0,
                WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    return aborted ? 0 : 1;
}

double deq_q8_dot_f64(const uint8_t* w_gguf_row, const uint8_t* x_q8_1_row, int ni) {
    const int nb = ni / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w_gguf_row + size_t(b) * 34ULL;
        const uint8_t* xb = x_q8_1_row + size_t(b) * 36ULL;
        uint16_t dw_bits = 0, dx_bits = 0;
        std::memcpy(&dw_bits, wb, 2);
        std::memcpy(&dx_bits, xb, 2);
        const double dw = double(ggml_fp16_to_fp32(dw_bits));
        const double dx = double(ggml_fp16_to_fp32(dx_bits));
        int32_t sumi = 0;
        for (int i = 0; i < 32; ++i) {
            sumi += int32_t(static_cast<int8_t>(wb[2 + i])) * int32_t(static_cast<int8_t>(xb[4 + i]));
        }
        acc += (dw * dx) * double(sumi);
    }
    return acc;
}

int test_q8_k8_mmvq_and_many_parity(g::Stream stream) {
    int bad = 0;
    g::metal::set_optimize(true);

    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"odd_no",     512, 259},
        {"sh_down",    512, 2048},
        {"beta_alpha", 2048, 64},
        {"med",        1024, 512},
    };
    const int row_counts[] = {1, 2, 3, 4, 5, 6, 7, 8};

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.35f);
        auto gguf = quantize_q8_0(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_ref(wb), dw_k8(wb);
        dw_ref.put(gguf.data(), wb);
        dw_k8.put(gguf.data(), wb);
        p::repack_q8_0_to_k8_inplace_gpu(dw_k8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register(dw_k8.ptr, wb, p::PlanarPackFormat::Q8_0_K8, s.ni, s.no);

        auto x = values(size_t(8) * size_t(s.ni), 0.75f);
        Buffer dx(x);
        const size_t qx_bytes = k::native_q8_1_bytes(s.ni, 8);
        Buffer qx(qx_bytes);
        k::native_quantize_q8_1(dx.as(), qx.ptr, s.ni, 8, stream);
        ck(g::stream_synchronize(stream));
        auto qx_host = qx.read<uint8_t>(qx_bytes);
        const size_t qx_row_b = k::native_q8_1_bytes(s.ni);
        const size_t w_row_b = size_t(s.ni / 32) * 34ULL;

        std::vector<float> ref_f64(size_t(8) * size_t(s.no), 0.0f);
        for (int t = 0; t < 8; ++t) {
            for (int r = 0; r < s.no; ++r) {
                ref_f64[size_t(t) * size_t(s.no) + size_t(r)] = float(deq_q8_dot_f64(
                    gguf.data() + size_t(r) * w_row_b,
                    qx_host.data() + size_t(t) * qx_row_b, s.ni));
            }
        }

        Buffer y_ref(size_t(8) * size_t(s.no) * sizeof(float));
        Buffer y_k8(size_t(8) * size_t(s.no) * sizeof(float));
        for (int rows : row_counts) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_k8.ptr, 0xFF, n * sizeof(float), stream));
            k::native_mmvq(int(GGML_TYPE_Q8_0), dw_ref.ptr, qx.ptr, y_ref.as(), s.ni, s.no, rows, stream);
            k::native_mmvq(int(GGML_TYPE_Q8_0), dw_k8.ptr, qx.ptr, y_k8.as(), s.ni, s.no, rows, stream);
            ck(g::stream_synchronize(stream));
            auto got = y_k8.read(n);
            auto raw = y_ref.read(n);
            char lbl1[128], lbl2[128];
            std::snprintf(lbl1, sizeof(lbl1), "q8_k8_mmvq_vs_raw %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            std::snprintf(lbl2, sizeof(lbl2), "q8_k8_mmvq_vs_f64 %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            bad += compare(got, raw, lbl1, 1e-4f);
            std::vector<float> ref_slice(ref_f64.begin(), ref_f64.begin() + ptrdiff_t(n));
            bad += compare(got, ref_slice, lbl2, 1e-4f);
        }
        p::metal_planar_pack_unregister_range(dw_k8.ptr, wb);
    }

    // Multi-matrix count=1,2,3,5 (including odd no=259) + mixed fallback check.
    {
        const int ni = 512;
        const int nos[5] = {259, 64, 129, 32, 256};
        std::vector<std::vector<uint8_t>> ggufs(5);
        std::vector<std::unique_ptr<Buffer>> refs, k8s, yr, yk;
        for (int j = 0; j < 5; ++j) {
            ggufs[j] = quantize_q8_0(values(size_t(ni) * size_t(nos[j]), 0.35f + 0.05f * float(j)), ni, nos[j]);
            refs.push_back(std::make_unique<Buffer>(ggufs[j].size()));
            k8s.push_back(std::make_unique<Buffer>(ggufs[j].size()));
            refs[j]->put(ggufs[j].data(), ggufs[j].size());
            k8s[j]->put(ggufs[j].data(), ggufs[j].size());
            p::repack_q8_0_to_k8_inplace_gpu(k8s[j]->ptr, ni, nos[j], stream);
            yr.push_back(std::make_unique<Buffer>(size_t(8) * size_t(nos[j]) * sizeof(float)));
            yk.push_back(std::make_unique<Buffer>(size_t(8) * size_t(nos[j]) * sizeof(float)));
        }
        ck(g::stream_synchronize(stream));
        for (int j = 0; j < 5; ++j) {
            p::metal_planar_pack_register(k8s[j]->ptr, ggufs[j].size(), p::PlanarPackFormat::Q8_0_K8, ni, nos[j]);
        }

        auto x = values(size_t(8) * size_t(ni), 0.7f);
        Buffer dx(x), qx(k::native_q8_1_bytes(ni, 8));
        k::native_quantize_q8_1(dx.as(), qx.ptr, ni, 8, stream);

        for (int count : {1, 2, 3, 5}) {
            for (int rows : {1, 2, 3, 4, 5, 6, 7, 8}) {
                k::NativeMmvqMany m_ref{}, m_k8{};
                m_ref.count = count;
                m_k8.count = count;
                for (int j = 0; j < count; ++j) {
                    m_ref.w[j] = refs[j]->ptr; m_ref.x_q8_1[j] = qx.ptr; m_ref.y[j] = yr[j]->as(); m_ref.n_out[j] = nos[j];
                    m_k8.w[j] = k8s[j]->ptr;   m_k8.x_q8_1[j] = qx.ptr;  m_k8.y[j] = yk[j]->as();  m_k8.n_out[j] = nos[j];
                    ck(g::memset_async(yk[j]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), stream));
                }
                if (rows == 1) {
                    k::native_mmvq_many(int(GGML_TYPE_Q8_0), m_ref, ni, stream);
                    k::native_mmvq_many(int(GGML_TYPE_Q8_0), m_k8, ni, stream);
                } else {
                    k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_ref, ni, rows, stream);
                    k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_k8, ni, rows, stream);
                }
                ck(g::stream_synchronize(stream));
                for (int j = 0; j < count; ++j) {
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "q8_k8_many c=%d j=%d r=%d no=%d", count, j, rows, nos[j]);
                    bad += compare(yk[j]->read(size_t(rows) * size_t(nos[j])),
                                   yr[j]->read(size_t(rows) * size_t(nos[j])), lbl, 1e-4f);
                }
            }
        }

        // Mixed K8 + raw fallback (j=0 K8, j=1 raw).
        for (int rows : {1, 4}) {
            k::NativeMmvqMany m_ref{}, m_mix{};
            m_ref.count = 2; m_mix.count = 2;
            m_ref.w[0] = refs[0]->ptr; m_ref.x_q8_1[0] = qx.ptr; m_ref.y[0] = yr[0]->as(); m_ref.n_out[0] = nos[0];
            m_ref.w[1] = refs[1]->ptr; m_ref.x_q8_1[1] = qx.ptr; m_ref.y[1] = yr[1]->as(); m_ref.n_out[1] = nos[1];
            m_mix.w[0] = k8s[0]->ptr;  m_mix.x_q8_1[0] = qx.ptr; m_mix.y[0] = yk[0]->as(); m_mix.n_out[0] = nos[0];
            m_mix.w[1] = refs[1]->ptr; m_mix.x_q8_1[1] = qx.ptr; m_mix.y[1] = yk[1]->as(); m_mix.n_out[1] = nos[1];
            ck(g::memset_async(yk[0]->ptr, 0xFF, size_t(rows) * size_t(nos[0]) * sizeof(float), stream));
            ck(g::memset_async(yk[1]->ptr, 0xFF, size_t(rows) * size_t(nos[1]) * sizeof(float), stream));
            if (rows == 1) {
                k::native_mmvq_many(int(GGML_TYPE_Q8_0), m_ref, ni, stream);
                k::native_mmvq_many(int(GGML_TYPE_Q8_0), m_mix, ni, stream);
            } else {
                k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_ref, ni, rows, stream);
                k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_mix, ni, rows, stream);
            }
            ck(g::stream_synchronize(stream));
            char lbl0[96], lbl1[96];
            std::snprintf(lbl0, sizeof(lbl0), "q8_k8_mixed j=0 r=%d", rows);
            std::snprintf(lbl1, sizeof(lbl1), "q8_k8_mixed j=1 r=%d", rows);
            bad += compare(yk[0]->read(size_t(rows) * size_t(nos[0])),
                           yr[0]->read(size_t(rows) * size_t(nos[0])), lbl0, 1e-4f);
            bad += compare(yk[1]->read(size_t(rows) * size_t(nos[1])),
                           yr[1]->read(size_t(rows) * size_t(nos[1])), lbl1, 1e-4f);
        }

        for (int j = 0; j < 5; ++j) {
            p::metal_planar_pack_unregister_range(k8s[j]->ptr, ggufs[j].size());
        }
    }
    return bad;
}

int test_q8_k8_prefill_mmq_parity(g::Stream stream) {
    int bad = 0;
    // Pin DenseI8 OFF so this test verifies FP16 MMQ parity cleanly; test_q8_k8_prefill_i8_parity tests INT8 modes 2 & 1.
    p::metal_detail::set_dense_i8_mode(0, false, -1, -1, -1);
    const int ni = 1024;
    const int no = 512;
    auto wf = values(size_t(ni) * size_t(no), 0.3f);
    auto gguf = quantize_q8_0(wf, ni, no);
    const size_t wb = gguf.size();

    Buffer dw_ref(wb), dw_k8(wb);
    dw_ref.put(gguf.data(), wb);
    dw_k8.put(gguf.data(), wb);
    p::repack_q8_0_to_k8_inplace_gpu(dw_k8.ptr, ni, no, stream);
    ck(g::stream_synchronize(stream));
    p::metal_planar_pack_register(dw_k8.ptr, wb, p::PlanarPackFormat::Q8_0_K8, ni, no);

    for (bool allow_mm : {true, false}) {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(allow_mm);
        for (int total : {16, 64, 128, 256}) {
            auto x = values(size_t(total) * size_t(ni), 0.6f);
            Buffer dx(x);
            Buffer qx(p::Mmq::q8_bytes(total, ni));
            Buffer y_ref(size_t(total) * size_t(no) * sizeof(float));
            Buffer y_k8(size_t(total) * size_t(no) * sizeof(float));
            ck(g::memset_async(y_k8.ptr, 0xFF, size_t(total) * size_t(no) * sizeof(float), stream));

            p::Mmq mmq;
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, int(GGML_TYPE_Q8_0), ni, ni, total, stream);
            mmq.mul(dw_ref.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_ref.as(), no, stream);
            mmq.mul(dw_k8.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_k8.as(), no, stream);
            ck(g::stream_synchronize(stream));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q8_k8_Mmq_mul (total=%d, mm=%d)", total, int(allow_mm));
            bad += compare(y_k8.read(size_t(total) * no), y_ref.read(size_t(total) * no), lbl, 1e-3f);
        }
    }
    p::metal_detail::allow_mm_rows(true);
    p::metal_detail::set_dense_i8_mode(-1, false, -1, -1, -1);
    p::metal_planar_pack_unregister_range(dw_k8.ptr, wb);
    return bad;
}

int test_q8_k8_prefill_i8_parity(g::Stream stream) {
    if (p::metal_detail::mm_backend() != p::metal_detail::MmBackend::Metal4Mpp) {
        std::printf("SKIP q8_k8_Mmq_i8 (requires Metal 4 MPP backend, current=%s)\n",
                    p::metal_detail::mm_backend_name());
        return 0;
    }
    int bad = 0;
    g::metal::set_optimize(true);
    p::metal_detail::allow_mm_rows(true);
    p::set_dense_i8_x_epoch(0);
    constexpr int total = 128;  // >= kDqRows (128) so try_dense_i8_mul actually executes!

    auto check_case = [&](int mode, const char* tag, int ni, int no, const std::vector<uint8_t>& gguf) {
        const size_t wb = gguf.size();
        Buffer dw_ref(wb), dw_k8(wb);
        dw_ref.put(gguf.data(), wb);
        dw_k8.put(gguf.data(), wb);
        p::repack_q8_0_to_k8_inplace_gpu(dw_k8.ptr, ni, no, stream);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register(dw_k8.ptr, wb, p::PlanarPackFormat::Q8_0_K8, ni, no);

        auto x = values(size_t(total) * size_t(ni), 0.6f);
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(total, ni));
        Buffer y_ref(size_t(total) * size_t(no) * sizeof(float));
        Buffer y_k8(size_t(total) * size_t(no) * sizeof(float));
        ck(g::memset_async(y_ref.ptr, 0xFF, size_t(total) * size_t(no) * sizeof(float), stream));
        ck(g::memset_async(y_k8.ptr, 0xFF, size_t(total) * size_t(no) * sizeof(float), stream));

        p::Mmq mmq;
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, int(GGML_TYPE_Q8_0), ni, ni, total, stream);
        const uint64_t m_before = p::metal_detail::dense_i8_x_cache_misses();
        mmq.mul(dw_ref.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_ref.as(), no, stream);
        mmq.mul(dw_k8.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_k8.as(), no, stream);
        const uint64_t m_after = p::metal_detail::dense_i8_x_cache_misses();
        ck(g::stream_synchronize(stream));

        if (m_after - m_before != 2) {
            std::printf("FAIL q8_k8_Mmq_i8 (mode=%s, %s, ni=%d, no=%d, total=%d): expected 2 i8 dispatches, got %llu\n",
                        mode == 2 ? "row" : "k256", tag, ni, no, total, (unsigned long long)(m_after - m_before));
            ++bad;
        }
        auto gr = y_ref.read(size_t(total) * size_t(no));
        auto gk = y_k8.read(size_t(total) * size_t(no));
        bool nonfinite = false;
        for (size_t i = 0; i < gr.size(); ++i) {
            if (!std::isfinite(gr[i]) || !std::isfinite(gk[i])) {
                nonfinite = true;
                break;
            }
        }
        const int cmp = std::memcmp(gr.data(), gk.data(), gr.size() * sizeof(float));
        if (nonfinite || cmp != 0) {
            float max_abs = 0.0f;
            size_t diffs = 0;
            for (size_t i = 0; i < gr.size(); ++i) {
                const float e = std::fabs(gr[i] - gk[i]);
                if (e > 0.0f || !std::isfinite(gk[i])) {
                    ++diffs;
                    if (std::isfinite(e)) max_abs = std::max(max_abs, e);
                }
            }
            std::printf("FAIL q8_k8_Mmq_i8 (mode=%s, %s, ni=%d, no=%d, total=%d): nonfinite=%d diffs=%zu max_abs=%.4e\n",
                        mode == 2 ? "row" : "k256", tag, ni, no, total, int(nonfinite), diffs, max_abs);
            ++bad;
        } else {
            std::printf("PASS q8_k8_Mmq_i8 (mode=%s, %s, ni=%d, no=%d, total=%d, i8_runs=2): bit-exact\n",
                        mode == 2 ? "row" : "k256", tag, ni, no, total);
        }
        p::metal_planar_pack_unregister_range(dw_k8.ptr, wb);
    };

    for (int mode : {2, 1}) {  // 2 = Row, 1 = K256
        p::metal_detail::set_dense_i8_mode(mode, /*force_non_a10=*/true, /*min_n=*/1, /*min_k=*/256, /*max_k=*/0);
        for (int ni : {256, 2048, 4096, 5120, 8192}) {
            auto wf = values(size_t(ni) * 512ULL, 0.3f);
            check_case(mode, "std", ni, 512, quantize_q8_0(wf, ni, 512));
        }
        // Odd no=259 (covers partial simdgroup early return in k256) with edge scales & int8_t(-128).
        {
            constexpr int ni = 512, no = 259;
            auto wf = values(size_t(ni) * size_t(no), 0.3f);
            auto gguf = quantize_q8_0(wf, ni, no);
            const uint16_t edge_d[] = {
                0x0001u,  // smallest FP16 subnormal
                0x0000u,  // +0.0h
                0x8000u,  // -0.0h
                0x7E00u,  // NaN
                0x7C00u,  // +Inf
                0xFC00u,  // -Inf
                0x3C00u,  // 1.0h (with int8_t(-128))
            };
            const int nb = ni / 32;
            for (int r = 0; r < 7 && r < no; ++r) {
                uint8_t* blk = gguf.data() + size_t(r) * size_t(nb) * 34ULL;
                std::memcpy(blk, &edge_d[r], 2);
                blk[2] = static_cast<uint8_t>(int8_t(-128));
                blk[18] = static_cast<uint8_t>(int8_t(-128));
            }
            check_case(mode, "odd_edge", ni, no, gguf);
        }
    }
    p::metal_detail::set_dense_i8_mode(-1, false, -1, -1, -1);
    return bad;
}

int test_q8_k8_policy() {
    int bad = 0;
    const int mode = p::metal_planar_q8_k8_mode();
    if (p::metal_planar_q8_k8_allowed(false, false, false)) {
        std::printf("FAIL q8_k8_policy: allowed when metal_optimize=false\n");
        ++bad;
    }
    if (p::metal_planar_q8_k8_allowed(true, true, false)) {
        std::printf("FAIL q8_k8_policy: allowed when has_dense_requant=true\n");
        ++bad;
    }
    const bool got = p::metal_planar_q8_k8_allowed(true, false, false);
    const bool want = (mode != p::kPlanarQ8K8Off);
    if (got != want) {
        std::printf("FAIL q8_k8_policy: got=%d want=%d (mode=%d)\n", int(got), int(want), mode);
        ++bad;
    } else {
        std::printf("PASS q8_k8_policy (mode=%d -> allowed=%d)\n", mode, int(got));
    }

    const char* prev_env = std::getenv("STRATA_METAL_PLANAR_Q8_K8");
    const std::string saved = prev_env ? prev_env : "";
    const bool had_env = (prev_env != nullptr);
    struct ParseCase { const char* val; int want; };
    const ParseCase cases[] = {
        {"0", p::kPlanarQ8K8Off},
        {"off", p::kPlanarQ8K8Off},
        {"false", p::kPlanarQ8K8Off},
        {"no", p::kPlanarQ8K8Off},
        {"hc", p::kPlanarQ8K8Hc},
        {"dense", p::kPlanarQ8K8Dense},
        {"dense_narrow", p::kPlanarQ8K8DenseNarrow},
        {"narrow", p::kPlanarQ8K8DenseNarrow},
        {"DENSE_NARROW", p::kPlanarQ8K8DenseNarrow},
        {"1", p::kPlanarQ8K8All},
        {"all", p::kPlanarQ8K8All},
        {"bogus", p::kPlanarQ8K8Off},
    };
    unsetenv("STRATA_METAL_PLANAR_Q8_K8");
    const int unset_k8 = p::metal_planar_q8_k8_mode();
    const int want_unset_k8 =
        (p::metal_detail::mm_backend() == p::metal_detail::MmBackend::Metal4Mpp)
            ? p::metal_detail::metal_tier_defaults_now().planar_q8_k8_mode
            : p::kPlanarQ8K8Off;
    if (unset_k8 != want_unset_k8) {
        std::printf("FAIL q8_k8_mode unset: got=%d want=%d\n", unset_k8, want_unset_k8);
        ++bad;
    }
    p::metal_detail::set_metal_autotune_override_for_test(0);
    if (p::metal_planar_q8_k8_mode() != p::kPlanarQ8K8Off) {
        std::printf("FAIL q8_k8_mode autotune=0 rollback: got=%d\n", p::metal_planar_q8_k8_mode());
        ++bad;
    }
    p::metal_detail::set_metal_autotune_override_for_test(-1);
    for (const auto& tc : cases) {
        setenv("STRATA_METAL_PLANAR_Q8_K8", tc.val, 1);
        const int pm = p::metal_planar_q8_k8_mode();
        if (pm != tc.want) {
            std::printf("FAIL q8_k8_mode_parse('%s'): got=%d want=%d\n", tc.val, pm, tc.want);
            ++bad;
        }
    }
    if (had_env) setenv("STRATA_METAL_PLANAR_Q8_K8", saved.c_str(), 1);
    else unsetenv("STRATA_METAL_PLANAR_Q8_K8");
    if (bad == 0) {
        std::printf("PASS q8_k8_mode_parse (12 cases incl. dense_narrow/narrow)\n");
    }
    return bad;
}

int test_q8_k8_dq_to_half_cached_parity(g::Stream stream) {
    int bad = 0;
    const int ni = 512, no = 96;
    const size_t wb = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    const size_t n_elems = size_t(no) * size_t(ni);
    auto wf = values(n_elems, 0.35f);
    const auto w_raw_h = quantize_q8_0(wf, ni, no);

    Buffer d_raw(wb);
    Buffer d_k8(wb);
    d_raw.put(w_raw_h.data(), wb);
    d_k8.put(w_raw_h.data(), wb);
    p::repack_q8_0_to_k8_inplace_gpu(d_k8.ptr, ni, no, stream);
    ck(g::stream_synchronize(stream));
    p::metal_planar_pack_register(d_k8.ptr, wb, p::PlanarPackFormat::Q8_0_K8, ni, no);

    const void* raw_dq = p::metal_detail::dq_to_half_cached(d_raw.ptr, int(GGML_TYPE_Q8_0), no, ni, stream);
    ck(g::stream_synchronize(stream));
    if (!raw_dq) {
        std::printf("FAIL q8_k8_dq_to_half_cached: raw dq_to_half_cached returned nullptr\n");
        p::metal_planar_pack_unregister_range(d_k8.ptr, wb);
        return 1;
    }
    std::vector<uint16_t> ref_h(n_elems, 0u);
    ck(g::memcpy_sync(ref_h.data(), raw_dq, n_elems * sizeof(uint16_t), g::kDeviceToHost));

    const void* k8_dq = p::metal_detail::dq_to_half_cached(d_k8.ptr, int(GGML_TYPE_Q8_0), no, ni, stream);
    ck(g::stream_synchronize(stream));
    if (!k8_dq) {
        std::printf("FAIL q8_k8_dq_to_half_cached: Q8_0_K8 dq_to_half_cached returned nullptr\n");
        p::metal_planar_pack_unregister_range(d_k8.ptr, wb);
        return 1;
    }
    std::vector<uint16_t> got_h(n_elems, 0u);
    ck(g::memcpy_sync(got_h.data(), k8_dq, n_elems * sizeof(uint16_t), g::kDeviceToHost));

    size_t diffs = 0;
    for (size_t i = 0; i < n_elems; ++i) {
        if (got_h[i] != ref_h[i]) ++diffs;
    }
    if (diffs != 0) {
        std::printf("FAIL q8_k8_dq_to_half_cached: %zu / %zu FP16 elements differ from raw Q8_0\n",
                    diffs, n_elems);
        ++bad;
    } else {
        std::printf("PASS q8_k8_dq_to_half_cached: bit-exact FP16 parity (%dx%d, 0/%zu diffs)\n",
                    no, ni, n_elems);
    }

    p::metal_planar_pack_unregister_range(d_k8.ptr, wb);
    return bad;
}

int test_q6_n8_mmvq_and_slots_parity(g::Stream stream) {
    int bad = 0;
    g::metal::set_optimize(true);

    // 1. native_mmvq on registered TileQ6K_N8 for rows={1, 4, 16}, multiple-of-8 and non-multiple-of-8 no.
    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"nb1_small", 256,   64},
        {"tail_lt8",  256,    7},
        {"tail_odd",  512,   67},
        {"mult8_256", 512,  256},
        {"moe_down",  512, 2048},
    };
    const int row_counts[] = {1, 4, 16};

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_ref(wb), dw_n8(wb);
        dw_ref.put(gguf.data(), wb);
        dw_n8.put(gguf.data(), wb);
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register(dw_n8.ptr, wb, p::PlanarPackFormat::Q6_K_N8, s.ni, s.no);

        auto x = values(size_t(16) * size_t(s.ni), 0.7f);
        Buffer dx(x);
        Buffer qx(k::native_q8_1_bytes(s.ni, 16));
        k::native_quantize_q8_1(dx.as(), qx.ptr, s.ni, 16, stream);
        Buffer y_ref(size_t(16) * size_t(s.no) * sizeof(float));
        Buffer y_n8(size_t(16) * size_t(s.no) * sizeof(float));

        for (int rows : row_counts) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_n8.ptr, 0xFF, n * sizeof(float), stream));
            k::native_mmvq(int(GGML_TYPE_Q6_K), dw_ref.ptr, qx.ptr, y_ref.as(), s.ni, s.no, rows, stream);
            k::native_mmvq(int(GGML_TYPE_Q6_K), dw_n8.ptr, qx.ptr, y_n8.as(), s.ni, s.no, rows, stream);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_mmvq %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            bad += compare(y_n8.read(n), y_ref.read(n), lbl, 1e-4f);
        }

        if (s.no == 67 || s.no == 256) {
            for (int rows : row_counts) {
                const size_t n = size_t(rows) * size_t(s.no);
                ck(g::memset_async(y_n8.ptr, 0xFF, n * sizeof(float), stream));
                k::native_mmvq(int(GGML_TYPE_Q6_K), dw_ref.ptr, qx.ptr, y_ref.as(), s.ni, s.no, rows, stream);
                p::planar_q6_n8_mmvq(dw_n8.ptr, qx.ptr, y_n8.as(), s.ni, s.no, rows, stream, /*fast_math=*/true);
                ck(g::stream_synchronize(stream));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_mmvq_fm %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
                bad += compare(y_n8.read(n), y_ref.read(n), lbl, 2e-4f);
            }
        }
        p::metal_planar_pack_unregister_range(dw_n8.ptr, wb);
    }

    // 2. native_mmvq_slots on all-planar TileQ6K_N8 (strided expert layout, count={1, 4, 8},
    //    repeated weights across slots, plus ICB graph capture) and MIXED planar + raw slots.
    for (int no : {2048, 67}) {
        const int ni = 512;
        const int n_exp = 6;
        const size_t d_bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q6_K), ni, no);
        const size_t gu2_off = 4096ULL;
        const size_t slot_bytes = (gu2_off + d_bytes + 15ULL) & ~15ULL;

        std::vector<uint8_t> raw_pool(size_t(n_exp) * slot_bytes, 0x5Au);
        std::vector<uint8_t> n8_pool = raw_pool;
        for (int e = 0; e < n_exp; ++e) {
            auto wf = values(size_t(ni) * size_t(no), 0.2f + 0.04f * float(e));
            auto gguf = quantize_q6_k(wf, ni, no);
            std::memcpy(raw_pool.data() + size_t(e) * slot_bytes + gu2_off, gguf.data(), d_bytes);
            std::memcpy(n8_pool.data() + size_t(e) * slot_bytes + gu2_off, gguf.data(), d_bytes);
        }
        Buffer d_raw(raw_pool.size()), d_n8(n8_pool.size());
        d_raw.put(raw_pool.data(), raw_pool.size());
        d_n8.put(n8_pool.data(), n8_pool.size());
        uint8_t* n8_d0 = static_cast<uint8_t*>(d_n8.ptr) + gu2_off;
        p::repack_q6_k_to_n8_inplace_gpu(n8_d0, ni, no, stream, n_exp, slot_bytes);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register_strided(n8_d0, d_bytes, slot_bytes, n_exp,
                                              p::PlanarPackFormat::Q6_K_N8, ni, no);

        const size_t x_row_b = k::native_q8_1_bytes(ni);
        auto x_all = values(size_t(8) * size_t(ni), 0.65f);
        Buffer dx(x_all);
        Buffer qx(x_row_b * 8ULL);
        k::native_quantize_q8_1(dx.as(), qx.ptr, ni, 8, stream);

        std::vector<std::unique_ptr<Buffer>> y_ref, y_got;
        for (int i = 0; i < 8; ++i) {
            y_ref.push_back(std::make_unique<Buffer>(size_t(no) * sizeof(float)));
            y_got.push_back(std::make_unique<Buffer>(size_t(no) * sizeof(float)));
        }

        auto raw_w_ptr = [&](int e) -> const void* {
            return static_cast<const uint8_t*>(d_raw.ptr) + size_t(e) * slot_bytes + gu2_off;
        };
        auto n8_w_ptr = [&](int e) -> const void* {
            return static_cast<const uint8_t*>(d_n8.ptr) + size_t(e) * slot_bytes + gu2_off;
        };
        auto x_ptr = [&](int i) -> const void* {
            return static_cast<const uint8_t*>(qx.ptr) + size_t(i) * x_row_b;
        };

        // 2a. All-planar slots: count={1, 4, 8} (count=8 repeats experts 0 and 1 across slots 6 and 7).
        for (int count : {1, 4, 8}) {
            k::MmvqSlots s_ref{}, s_n8{};
            for (int i = 0; i < count; ++i) {
                const int e = i % n_exp;
                s_ref.w[i] = raw_w_ptr(e); s_ref.x[i] = x_ptr(i); s_ref.y[i] = y_ref[i]->as();
                s_n8.w[i]  = n8_w_ptr(e);  s_n8.x[i]  = x_ptr(i); s_n8.y[i]  = y_got[i]->as();
                ck(g::memset_async(y_got[i]->ptr, 0xFF, size_t(no) * sizeof(float), stream));
            }
            const bool ok_ref = k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_ref, count, ni, no, stream);
            const bool ok_n8  = k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_n8,  count, ni, no, stream);
            ck(g::stream_synchronize(stream));
            if (!ok_ref || !ok_n8) {
                std::printf("FAIL q6_n8_mmvq_slots (no=%d count=%d): ok_ref=%d ok_n8=%d\n",
                            no, count, int(ok_ref), int(ok_n8));
                ++bad;
            }
            for (int i = 0; i < count; ++i) {
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_mmvq_slots (no=%d c=%d slot=%d)", no, count, i);
                bad += compare(y_got[i]->read(size_t(no)), y_ref[i]->read(size_t(no)), lbl, 1e-4f);
            }
        }

        // 2b. Mixed slots (half TileQ6K_N8, half raw Q6_K): count={4, 8}.
        for (int count : {4, 8}) {
            k::MmvqSlots s_ref{}, s_mix{};
            for (int i = 0; i < count; ++i) {
                const int e = i % n_exp;
                s_ref.w[i] = raw_w_ptr(e); s_ref.x[i] = x_ptr(i); s_ref.y[i] = y_ref[i]->as();
                s_mix.w[i] = ((i & 1) == 0) ? n8_w_ptr(e) : raw_w_ptr(e);
                s_mix.x[i] = x_ptr(i);
                s_mix.y[i] = y_got[i]->as();
                ck(g::memset_async(y_got[i]->ptr, 0xFF, size_t(no) * sizeof(float), stream));
            }
            const bool ok_ref = k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_ref, count, ni, no, stream);
            const bool ok_mix = k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_mix, count, ni, no, stream);
            ck(g::stream_synchronize(stream));
            if (!ok_ref || !ok_mix) {
                std::printf("FAIL q6_n8_mmvq_slots_mixed (no=%d count=%d): ok_ref=%d ok_mix=%d\n",
                            no, count, int(ok_ref), int(ok_mix));
                ++bad;
            }
            for (int i = 0; i < count; ++i) {
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_mmvq_slots_mixed (no=%d c=%d slot=%d %s)",
                              no, count, i, ((i & 1) == 0) ? "planar" : "raw");
                bad += compare(y_got[i]->read(size_t(no)), y_ref[i]->read(size_t(no)), lbl, 1e-4f);
            }
        }

        // 2c. Graph capture / ICB replay check on 8-slot TileQ6K_N8 dispatch (verifies 3*count residency refs).
        if (no == 2048) {
            k::MmvqSlots s_ref{}, s_n8{};
            for (int i = 0; i < 8; ++i) {
                const int e = i % n_exp;
                s_ref.w[i] = raw_w_ptr(e); s_ref.x[i] = x_ptr(i); s_ref.y[i] = y_ref[i]->as();
                s_n8.w[i]  = n8_w_ptr(e);  s_n8.x[i]  = x_ptr(i); s_n8.y[i]  = y_got[i]->as();
                ck(g::memset_async(y_got[i]->ptr, 0xFF, size_t(no) * sizeof(float), stream));
            }
            k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_ref, 8, ni, no, stream);
            ck(g::stream_synchronize(stream));

            g::Graph graph = nullptr;
            g::GraphExec exec = nullptr;
            ck(g::begin_capture(stream));
            const bool cap_ok = k::native_mmvq_slots(int(GGML_TYPE_Q6_K), s_n8, 8, ni, no, stream);
            ck(g::end_capture(stream, &graph));
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_launch(exec, stream));
            ck(g::stream_synchronize(stream));
            ck(g::graph_exec_destroy(exec));
            ck(g::graph_destroy(graph));
            if (!cap_ok) {
                std::printf("FAIL q6_n8_mmvq_slots_graph: capture returned false\n");
                ++bad;
            }
            for (int i = 0; i < 8; ++i) {
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_mmvq_slots_graph (no=%d slot=%d)", no, i);
                bad += compare(y_got[i]->read(size_t(no)), y_ref[i]->read(size_t(no)), lbl, 1e-4f);
            }
        }

        p::metal_planar_pack_unregister_range(d_n8.ptr, n8_pool.size());
    }

    // 3. Argument validation checks for planar_q6_n8_mmvq and planar_q6_n8_mmvq_slots.
    {
        auto expect_invalid = [&](const char* name, auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::printf("FAIL arg_check (%s): did not throw std::invalid_argument\n", name);
                ++bad;
            }
        };
        k::MmvqSlots dummy{};
        const void* aligned_w = reinterpret_cast<const void*>(uintptr_t(0x10000ULL));
        const void* aligned_x = reinterpret_cast<const void*>(uintptr_t(0x20000ULL));
        float* aligned_y = reinterpret_cast<float*>(uintptr_t(0x30000ULL));
        for (int i = 0; i < 9; ++i) {
            dummy.w[i] = aligned_w;
            dummy.x[i] = aligned_x;
            dummy.y[i] = aligned_y;
        }
        // count <= 0 must be a clean no-op.
        p::planar_q6_n8_mmvq_slots(dummy, 0, 256, 64, stream);
        p::planar_q6_n8_mmvq_slots(dummy, -3, 0, 0, stream);

        expect_invalid("slots count>8",   [&] { p::planar_q6_n8_mmvq_slots(dummy, 9, 256, 64, stream); });
        expect_invalid("slots ni<=0",     [&] { p::planar_q6_n8_mmvq_slots(dummy, 1, 0, 64, stream); });
        expect_invalid("slots ni%256!=0", [&] { p::planar_q6_n8_mmvq_slots(dummy, 1, 128, 64, stream); });
        expect_invalid("slots no<=0",     [&] { p::planar_q6_n8_mmvq_slots(dummy, 1, 256, 0, stream); });
        k::MmvqSlots null_slot = dummy;
        null_slot.w[1] = nullptr;
        expect_invalid("slots null ptr",  [&] { p::planar_q6_n8_mmvq_slots(null_slot, 2, 256, 64, stream); });
        expect_invalid("mmvq ni<=0",      [&] { p::planar_q6_n8_mmvq(aligned_w, aligned_x, aligned_y, 0, 64, 1, stream); });
        expect_invalid("mmvq ni%256!=0",  [&] { p::planar_q6_n8_mmvq(aligned_w, aligned_x, aligned_y, 128, 64, 1, stream); });
        expect_invalid("mmvq no<=0",      [&] { p::planar_q6_n8_mmvq(aligned_w, aligned_x, aligned_y, 256, 0, 1, stream); });
        expect_invalid("mmvq rows<=0",    [&] { p::planar_q6_n8_mmvq(aligned_w, aligned_x, aligned_y, 256, 64, 0, stream); });
        if (bad == 0) {
            std::printf("PASS q6_n8_mmvq_and_slots arg validation\n");
        }
    }

    return bad;
}

int test_q6_n8_tm64_parity(g::Stream stream) {
    if (!p::metal_planar_pack_a10_available() ||
        p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP q6_n8_tm64_parity (requires Apple10 and >= 96 GiB RAM)\n");
        return 0;
    }
    struct OverrideGuard {
        OverrideGuard() {
            p::metal_step_r64_set_override(1);
            p::metal_step_r256_set_override(0);
            p::metal_q6n8_wide_head_set_override(0);
            p::metal_q6n8_wide_head_r256_set_override(0);
        }
        ~OverrideGuard() {
            p::metal_q6n8_wide_head_r256_set_override(-1);
            p::metal_q6n8_wide_head_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } r64_guard;

    int bad = 0;
    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"nb1_64",     256,     64},
        {"tail_5",     512,      5},
        {"tail_13",    512,     13},
        {"tail_259",   512,    259},
        {"df2_32k",   2048,  32768},
        {"head_248k", 2048, 248320},
    };
    const int row_cases[] = {33, 48, 49, 63, 64};

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_n8(wb);
        dw_n8.put(gguf.data(), wb);
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));

        auto xf = values(size_t(64) * size_t(s.ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        // 2-row A10 reference input for rows == 33 (so row 32 uses Apple10 matmul2d rather than scalar GEMV).
        std::vector<uint16_t> xh_tail2(size_t(2) * size_t(s.ni));
        std::memcpy(xh_tail2.data(), xh.data() + size_t(32) * size_t(s.ni), size_t(s.ni) * sizeof(uint16_t));
        std::memcpy(xh_tail2.data() + size_t(s.ni), xh.data() + size_t(32) * size_t(s.ni),
                    size_t(s.ni) * sizeof(uint16_t));
        Buffer dx_tail2(xh_tail2.size() * sizeof(uint16_t));
        dx_tail2.put(xh_tail2.data(), xh_tail2.size() * sizeof(uint16_t));
        Buffer y_tail2(size_t(2) * size_t(s.no) * sizeof(float));

        Buffer y_ref(size_t(64) * size_t(s.no) * sizeof(float));
        Buffer y_got(size_t(64) * size_t(s.no) * sizeof(float));
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        for (int rows : row_cases) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            // Reference: two <= 32-row Apple10 calls (tm32/tm32_ft1 + ksg/tm32).
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), s.ni, s.no, 32, stream, false);
            if (rows == 33) {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_tail2.ptr, y_tail2.as(), s.ni, s.no, 2, stream, false);
                ck(g::memcpy_async(y_ref.as() + size_t(32) * size_t(s.no), y_tail2.as(),
                                   size_t(s.no) * sizeof(float), g::kDeviceToDevice, stream));
            } else {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr + size_t(32) * size_t(s.ni),
                                         y_ref.as() + size_t(32) * size_t(s.no), s.ni, s.no, rows - 32, stream, false);
            }
            // Candidate: single-pass TM=64 kernel (poly_a10_q6_k_n8_gemm_tm64_k2).
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_tm64 %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            const float tol = (rows == 48) ? 2e-4f : 1e-4f;
            bad += compare(y_got.read(n), y_ref.read(n), lbl, tol);
        }
    }

    // Unaligned y_got (4B-aligned, not 16B-aligned) with no % 4 == 0 forces the scalar epilogue store path.
    {
        const int ni = 512, no = 64;
        auto wf = values(size_t(ni) * size_t(no), 0.25f);
        auto gguf = quantize_q6_k(wf, ni, no);
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no, stream);
        ck(g::stream_synchronize(stream));

        auto xf = values(size_t(64) * size_t(ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        std::vector<uint16_t> xh_tail2(size_t(2) * size_t(ni));
        std::memcpy(xh_tail2.data(), xh.data() + size_t(32) * size_t(ni), size_t(ni) * sizeof(uint16_t));
        std::memcpy(xh_tail2.data() + size_t(ni), xh.data() + size_t(32) * size_t(ni), size_t(ni) * sizeof(uint16_t));
        Buffer dx_tail2(xh_tail2.size() * sizeof(uint16_t));
        dx_tail2.put(xh_tail2.data(), xh_tail2.size() * sizeof(uint16_t));
        Buffer y_tail2(size_t(2) * size_t(no) * sizeof(float));

        Buffer y_ref(size_t(64) * size_t(no) * sizeof(float));
        Buffer y_unaligned_buf((size_t(64) * size_t(no) + 4u) * sizeof(float));
        float* y_unaligned = y_unaligned_buf.as() + 1;
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        for (int rows : row_cases) {
            const size_t n = size_t(rows) * size_t(no);
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_unaligned_buf.ptr, 0xFF, (n + 4u) * sizeof(float), stream));
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, 32, stream, false);
            if (rows == 33) {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_tail2.ptr, y_tail2.as(), ni, no, 2, stream, false);
                ck(g::memcpy_async(y_ref.as() + size_t(32) * size_t(no), y_tail2.as(),
                                   size_t(no) * sizeof(float), g::kDeviceToDevice, stream));
            } else {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr + size_t(32) * size_t(ni),
                                         y_ref.as() + size_t(32) * size_t(no), ni, no, rows - 32, stream, false);
            }
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_unaligned, ni, no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            std::vector<float> got(n);
            ck(g::memcpy_sync(got.data(), y_unaligned, n * sizeof(float), g::kDeviceToHost));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_tm64 unaligned_y (%dx%d r=%d)", ni, no, rows);
            const float tol = (rows == 48) ? 2e-4f : 1e-4f;
            bad += compare(got, y_ref.read(n), lbl, tol);
        }

        // Default-OFF gate: override(0) must reject rows > 32 with std::invalid_argument.
        p::metal_step_r64_set_override(0);
        for (int bad_rows : {33, 64}) {
            bool threw = false;
            try {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, bad_rows, stream, false);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::printf("FAIL q6_n8_tm64 override(0) accepted rows=%d\n", bad_rows);
                ++bad;
            }
        }
        if (bad == 0) {
            std::printf("PASS q6_n8_tm64 override(0) rejects rows=33,64\n");
        }
    }
    return bad;
}

int test_q6_n8_tm64_gy_parity(g::Stream stream) {
    if (!p::metal_planar_pack_a10_available() ||
        p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP q6_n8_tm64_gy_parity (requires Apple10 and >= 96 GiB RAM)\n");
        return 0;
    }
    struct OverrideGuard {
        OverrideGuard() {
            p::metal_step_r64_set_override(0);
            p::metal_step_r256_set_override(1);
            p::metal_q6n8_wide_head_set_override(0);
            p::metal_q6n8_wide_head_r256_set_override(0);
        }
        ~OverrideGuard() {
            p::metal_q6n8_wide_head_r256_set_override(-1);
            p::metal_q6n8_wide_head_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } r256_guard;

    int bad = 0;
    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"nb1_64",     256,     64},
        {"tail_5",     512,      5},
        {"tail_13",    512,     13},
        {"tail_259",   512,    259},
        {"df2_32k",   2048,  32768},
        {"head_248k", 2048, 248320},
    };
    const int row_cases[] = {65, 81, 96, 97, 113, 127, 128, 129, 130, 191, 192, 200, 255, 256};

    auto run_seq_ref = [&](const void* w_ptr, const uint16_t* x_ptr, float* y_ptr, int ni, int no, int rows) {
        for (int r0 = 0; r0 < rows; r0 += 32) {
            const int chunk = std::min(32, rows - r0);
            if (chunk == 1 && (rows % 64) == 33) {
                // Match test_q6_n8_tm64_parity: row 32 of rem=33 runs on A10 matmul2d rather than scalar GEMV.
                std::vector<uint16_t> x2(size_t(2) * size_t(ni));
                ck(g::memcpy_async(x2.data(), x_ptr + size_t(r0) * size_t(ni), size_t(ni) * sizeof(uint16_t),
                                   g::kDeviceToHost, stream));
                ck(g::stream_synchronize(stream));
                std::memcpy(x2.data() + size_t(ni), x2.data(), size_t(ni) * sizeof(uint16_t));
                Buffer dx2(x2.size() * sizeof(uint16_t));
                Buffer dy2(size_t(2) * size_t(no) * sizeof(float));
                dx2.put(x2.data(), x2.size() * sizeof(uint16_t));
                p::planar_q6_n8_gemm_f16(w_ptr, dx2.ptr, dy2.as(), ni, no, 2, stream, false);
                ck(g::memcpy_async(y_ptr + size_t(r0) * size_t(no), dy2.as(), size_t(no) * sizeof(float),
                                   g::kDeviceToDevice, stream));
            } else {
                p::planar_q6_n8_gemm_f16(w_ptr, x_ptr + size_t(r0) * size_t(ni),
                                         y_ptr + size_t(r0) * size_t(no), ni, no, chunk, stream, false);
            }
        }
    };

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_n8(wb);
        dw_n8.put(gguf.data(), wb);
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));

        auto xf = values(size_t(256) * size_t(s.ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer y_ref(size_t(256) * size_t(s.no) * sizeof(float));
        Buffer y_got(size_t(256) * size_t(s.no) * sizeof(float));
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        for (int rows : row_cases) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            run_seq_ref(dw_n8.ptr, dx_ptr, y_ref.as(), s.ni, s.no, rows);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_tm64_gy %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            bad += compare(y_got.read(n), y_ref.read(n), lbl, 1e-4f);
        }

        if (s.ni == 2048 && s.no == 248320) {
            constexpr int kWarm = 5;
            constexpr int kIter = 20;
            constexpr int kBenchRows = 192;
            auto bench_median_ms = [&](auto&& fn) -> double {
                for (int i = 0; i < kWarm; ++i) fn();
                ck(g::stream_synchronize(stream));
                std::vector<double> samples;
                samples.reserve(kIter);
                for (int i = 0; i < kIter; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    ck(g::stream_synchronize(stream));
                    const auto t1 = std::chrono::steady_clock::now();
                    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const double ms_tm32 = bench_median_ms([&]() {
                for (int r0 = 0; r0 < kBenchRows; r0 += 32) {
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr + size_t(r0) * size_t(s.ni),
                                             y_got.as() + size_t(r0) * size_t(s.no), s.ni, s.no, 32, stream, false);
                }
            });
            p::metal_step_r64_set_override(1);
            p::metal_step_r256_set_override(0);
            const double ms_tm64 = bench_median_ms([&]() {
                for (int r0 = 0; r0 < kBenchRows; r0 += 64) {
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr + size_t(r0) * size_t(s.ni),
                                             y_got.as() + size_t(r0) * size_t(s.no), s.ni, s.no, 64, stream, false);
                }
            });
            p::metal_step_r64_set_override(0);
            p::metal_step_r256_set_override(1);
            const double ms_tm64_gy = bench_median_ms([&]() {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, kBenchRows, stream, false);
            });
            std::printf("BENCH q6_n8 head 2048x248320 R=192: 6x_seq_TM32=%.3f ms  3x_seq_TM64=%.3f ms  1x_gy3_TM64_GY=%.3f ms\n",
                        ms_tm32, ms_tm64, ms_tm64_gy);
        }
    }

    // Unaligned y_got (4B-aligned, not 16B-aligned) with no % 4 == 0 forces the scalar epilogue store path.
    {
        const int ni = 512, no = 64;
        auto wf = values(size_t(ni) * size_t(no), 0.25f);
        auto gguf = quantize_q6_k(wf, ni, no);
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no, stream);
        ck(g::stream_synchronize(stream));

        auto xf = values(size_t(256) * size_t(ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer y_ref(size_t(256) * size_t(no) * sizeof(float));
        Buffer y_unaligned_buf((size_t(256) * size_t(no) + 4u) * sizeof(float));
        float* y_unaligned = y_unaligned_buf.as() + 1;
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        const int unaligned_cases[] = {65, 97, 128, 129, 130, 192, 200, 256};
        for (int rows : unaligned_cases) {
            const size_t n = size_t(rows) * size_t(no);
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_unaligned_buf.ptr, 0xFF, (n + 4u) * sizeof(float), stream));
            run_seq_ref(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, rows);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_unaligned, ni, no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            std::vector<float> got(n);
            ck(g::memcpy_sync(got.data(), y_unaligned, n * sizeof(float), g::kDeviceToHost));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_tm64_gy unaligned_y (%dx%d r=%d)", ni, no, rows);
            bad += compare(got, y_ref.read(n), lbl, 1e-4f);
        }

        // Verify r256=1 with r64=0 also handles 33..64 rows cleanly (for tail recursion and direct calls).
        {
            std::vector<uint16_t> xh_tail2(size_t(2) * size_t(ni));
            std::memcpy(xh_tail2.data(), xh.data() + size_t(32) * size_t(ni), size_t(ni) * sizeof(uint16_t));
            std::memcpy(xh_tail2.data() + size_t(ni), xh.data() + size_t(32) * size_t(ni),
                        size_t(ni) * sizeof(uint16_t));
            Buffer dx_tail2(xh_tail2.size() * sizeof(uint16_t));
            dx_tail2.put(xh_tail2.data(), xh_tail2.size() * sizeof(uint16_t));
            Buffer y_tail2(size_t(2) * size_t(no) * sizeof(float));
            Buffer y_got64(size_t(64) * size_t(no) * sizeof(float));
            for (int rows : {33, 49, 64}) {
                const size_t n = size_t(rows) * size_t(no);
                ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
                ck(g::memset_async(y_got64.ptr, 0xFF, n * sizeof(float), stream));
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, 32, stream, false);
                if (rows == 33) {
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_tail2.ptr, y_tail2.as(), ni, no, 2, stream, false);
                    ck(g::memcpy_async(y_ref.as() + size_t(32) * size_t(no), y_tail2.as(),
                                       size_t(no) * sizeof(float), g::kDeviceToDevice, stream));
                } else {
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr + size_t(32) * size_t(ni),
                                             y_ref.as() + size_t(32) * size_t(no), ni, no, rows - 32, stream, false);
                }
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got64.as(), ni, no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_tm64_r256_only (%dx%d r=%d)", ni, no, rows);
                bad += compare(y_got64.read(n), y_ref.read(n), lbl, 1e-4f);
            }
        }

        // Default-OFF gate: both off rejects rows > 32; r64=1,r256=0 rejects rows > 64.
        p::metal_step_r64_set_override(0);
        p::metal_step_r256_set_override(0);
        for (int bad_rows : {128, 256}) {
            bool threw = false;
            try {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, bad_rows, stream, false);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::printf("FAIL q6_n8_tm64_gy override(0,0) accepted rows=%d\n", bad_rows);
                ++bad;
            }
        }
        p::metal_step_r64_set_override(1);
        p::metal_step_r256_set_override(0);
        for (int bad_rows : {65, 128}) {
            bool threw = false;
            try {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, bad_rows, stream, false);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::printf("FAIL q6_n8_tm64_gy override(1,0) accepted rows=%d\n", bad_rows);
                ++bad;
            }
        }
        if (bad == 0) {
            std::printf("PASS q6_n8_tm64_gy override gates reject rows=128,256 (0,0) and 65,128 (1,0)\n");
        }
    }
    return bad;
}

int test_q6_n8_wide_head_parity(g::Stream stream) {
    int bad = 0;
    // Unconditional tier-aware policy check (runs on all Macs including non-Apple10).
    p::metal_q6n8_wide_head_set_override(-1);
    const int env_wh = p::metal_detail::parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD");
    const bool expect_wh =
        (env_wh >= 0) ? (env_wh != 0) : p::metal_detail::metal_tier_defaults_now().q6n8_wide_head;
    if (p::metal_detail::q6n8_wide_head_flag_on() != expect_wh) {
        std::printf("FAIL q6_n8_wide_head default flag must match env or metal_tier_defaults_now().q6n8_wide_head\n");
        ++bad;
    }
    if (!p::metal_planar_pack_a10_available() ||
        p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP q6_n8_wide_head_parity GPU cases (requires Apple10 and >= 96 GiB RAM)\n");
        return bad;
    }

    struct OverrideGuard {
        OverrideGuard() {
            p::metal_step_r64_set_override(1);
            p::metal_step_r256_set_override(1);
            p::metal_q6n8_wide_head_set_override(0);
            p::metal_q6n8_wide_head_r256_set_override(0);
        }
        ~OverrideGuard() {
            p::metal_q6n8_wide_head_r256_set_override(-1);
            p::metal_q6n8_wide_head_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } guard;

    auto check_cos_top1 = [&](const std::vector<float>& got, const std::vector<float>& ref,
                              int rows, int no, const char* lbl) -> int {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        float max_abs = 0.0f;
        int ok_top1 = 0;
        bool finite = true;
        for (int r = 0; r < rows; ++r) {
            const size_t base = size_t(r) * size_t(no);
            float bg = -INFINITY, br = -INFINITY;
            int ig = 0, ir = 0;
            for (int c = 0; c < no; ++c) {
                const float gv = got[base + size_t(c)];
                const float rv = ref[base + size_t(c)];
                if (!std::isfinite(gv) || !std::isfinite(rv)) {
                    finite = false;
                    continue;
                }
                const float diff = std::fabs(gv - rv);
                if (diff > max_abs) max_abs = diff;
                dot += double(gv) * double(rv);
                ng += double(gv) * double(gv);
                nr += double(rv) * double(rv);
                if (gv > bg) { bg = gv; ig = c; }
                if (rv > br) { br = rv; ir = c; }
            }
            if (ig == ir) ++ok_top1;
        }
        const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
        const bool pass = finite && cos_sim >= 0.999999 && ok_top1 == rows && max_abs <= 5e-4f;
        if (!pass) {
            std::printf("FAIL %s: finite=%d cos=%.7f top1=%d/%d max_abs=%.6g\n",
                        lbl, int(finite), cos_sim, ok_top1, rows, double(max_abs));
            return 1;
        }
        std::printf("PASS %s: cos=%.6f top1=%d/%d max_abs=%.6g\n",
                    lbl, cos_sim, ok_top1, rows, double(max_abs));
        return 0;
    };

    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"nb1_64",      256,     64},
        {"tail_5",      512,      5},
        {"tail_13",     512,     13},
        {"tail_259",    512,    259},
        {"tail_4112",  2048,   4112},
        {"df2_106k",   2048, 106304},
        {"head_248k",  2048, 248320},
    };
    const int row_cases[] = {33, 48, 56, 63, 64, 65, 96, 112, 127, 128};

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));

        const int max_r = 176;
        auto xf = values(size_t(max_r) * size_t(s.ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer y_ref(size_t(max_r) * size_t(s.no) * sizeof(float));
        Buffer y_got(size_t(max_r) * size_t(s.no) * sizeof(float));
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        for (int rows : row_cases) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
            p::metal_q6n8_wide_head_set_override(0);
            if (rows == 65) {
                // Match test_q6_n8_tm64_gy_parity: evaluate row 64 with 2-row A10 matmul2d rather than scalar GEMV.
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), s.ni, s.no, 64, stream, false);
                std::vector<uint16_t> x2(size_t(2) * size_t(s.ni));
                std::memcpy(x2.data(), xh.data() + size_t(64) * size_t(s.ni), size_t(s.ni) * sizeof(uint16_t));
                std::memcpy(x2.data() + size_t(s.ni), xh.data() + size_t(64) * size_t(s.ni),
                            size_t(s.ni) * sizeof(uint16_t));
                Buffer dx2(x2.size() * sizeof(uint16_t));
                Buffer dy2(size_t(2) * size_t(s.no) * sizeof(float));
                dx2.put(x2.data(), x2.size() * sizeof(uint16_t));
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx2.ptr, dy2.as(), s.ni, s.no, 2, stream, false);
                ck(g::memcpy_async(y_ref.as() + size_t(64) * size_t(s.no), dy2.as(),
                                   size_t(s.no) * sizeof(float), g::kDeviceToDevice, stream));
            } else {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), s.ni, s.no, rows, stream, false);
            }
            p::metal_q6n8_wide_head_set_override(1);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            bad += check_cos_top1(y_got.read(n), y_ref.read(n), rows, s.no, lbl);
        }

        if (s.no == 4112) {
            const int rows = 176;
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
            p::metal_q6n8_wide_head_set_override(0);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), s.ni, s.no, rows, stream, false);
            p::metal_q6n8_wide_head_set_override(1);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            bad += check_cos_top1(y_got.read(n), y_ref.read(n), rows, s.no, "q6_n8_wide_head fallback_176 (2048x4112)");
        }
    }

    // Unaligned y_got (4B-aligned, not 16B-aligned) exercises cooperative element store fallback.
    for (int no : {64, 4112}) {
        const int ni = 2048;
        auto wf = values(size_t(ni) * size_t(no), 0.25f);
        auto gguf = quantize_q6_k(wf, ni, no);
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no, stream);
        ck(g::stream_synchronize(stream));

        auto xf = values(size_t(128) * size_t(ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer y_ref(size_t(128) * size_t(no) * sizeof(float));
        Buffer y_unaligned_buf((size_t(128) * size_t(no) + 4u) * sizeof(float));
        float* y_unaligned = y_unaligned_buf.as() + 1;
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);
        for (int rows : {33, 48, 64, 65, 112, 128}) {
            const size_t n = size_t(rows) * size_t(no);
            ck(g::memset_async(y_ref.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_unaligned_buf.ptr, 0xFF, (n + 4u) * sizeof(float), stream));
            p::metal_q6n8_wide_head_set_override(0);
            if (rows == 65) {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, 64, stream, false);
                std::vector<uint16_t> x2(size_t(2) * size_t(ni));
                std::memcpy(x2.data(), xh.data() + size_t(64) * size_t(ni), size_t(ni) * sizeof(uint16_t));
                std::memcpy(x2.data() + size_t(ni), xh.data() + size_t(64) * size_t(ni),
                            size_t(ni) * sizeof(uint16_t));
                Buffer dx2(x2.size() * sizeof(uint16_t));
                Buffer dy2(size_t(2) * size_t(no) * sizeof(float));
                dx2.put(x2.data(), x2.size() * sizeof(uint16_t));
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx2.ptr, dy2.as(), ni, no, 2, stream, false);
                ck(g::memcpy_async(y_ref.as() + size_t(64) * size_t(no), dy2.as(),
                                   size_t(no) * sizeof(float), g::kDeviceToDevice, stream));
            } else {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, rows, stream, false);
            }
            p::metal_q6n8_wide_head_set_override(1);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_unaligned, ni, no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            std::vector<float> got(n);
            ck(g::memcpy_sync(got.data(), y_unaligned, n * sizeof(float), g::kDeviceToHost));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head unaligned_y (%dx%d r=%d)", ni, no, rows);
            bad += check_cos_top1(got, y_ref.read(n), rows, no, lbl);
        }

        // Verify r64=0, r256=0 still rejects rows > 32 even when wide_head=1.
        p::metal_step_r64_set_override(0);
        p::metal_step_r256_set_override(0);
        p::metal_q6n8_wide_head_set_override(1);
        for (int bad_rows : {48, 128}) {
            bool threw = false;
            try {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_ref.as(), ni, no, bad_rows, stream, false);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) {
                std::printf("FAIL q6_n8_wide_head accepted rows=%d with r64=0,r256=0\n", bad_rows);
                ++bad;
            }
        }
        p::metal_step_r64_set_override(1);
        p::metal_step_r256_set_override(1);
    }

    return bad;
}

int test_q6_n8_wide_head_r256_parity(g::Stream stream) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL q6_n8_wide_head_r256 policy: %s\n", msg);
            ++bad;
        }
    };

    // Unconditional tier-aware policy checks (run on all Macs, including non-Apple10 M1-M4).
    const int env_wh = p::metal_detail::parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD");
    const int env_r256 = p::metal_detail::parse_optional_bool_env("STRATA_METAL_Q6N8_WIDE_HEAD_R256");
    const auto td = p::metal_detail::metal_tier_defaults_now();
    const bool expect_wh = (env_wh >= 0) ? (env_wh != 0) : td.q6n8_wide_head;
    const bool expect_r256 = (env_r256 >= 0) ? (env_r256 != 0) : td.q6n8_wide_head_r256;
    p::metal_q6n8_wide_head_set_override(-1);
    p::metal_q6n8_wide_head_r256_set_override(-1);
    expect(p::metal_detail::q6n8_wide_head_flag_on() == expect_wh,
           "default wide_head flag must match env or metal_tier_defaults_now().q6n8_wide_head");
    expect(p::metal_detail::q6n8_wide_head_r256_flag_on() == expect_r256,
           "default R256 flag must match env or metal_tier_defaults_now().q6n8_wide_head_r256");
    if (!expect_r256) {
        expect(!p::metal_q6n8_wide_head_r256_enabled(),
               "metal_q6n8_wide_head_r256_enabled() must be OFF when flag is OFF");
    }

    // Synthetic hw_topo tier matrix checks when env vars are unset.
    if (env_wh < 0 && env_r256 < 0) {
        struct ScopedTopoOverride {
            ~ScopedTopoOverride() {
                p::metal_detail::set_hw_topo_override_for_test(nullptr);
                p::metal_detail::set_metal_autotune_override_for_test(-1);
            }
        } topo_guard;
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            p::metal_detail::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g  = make_topo(true,  17, 64, 256);
        const auto pro_64g     = make_topo(true,  17, 20,  64);
        const auto max_40c_64g = make_topo(true,  17, 40,  64);
        const auto m5_16g      = make_topo(true,  17,  8,  16);
        const auto m4_16g      = make_topo(false, 16, 10,  16);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        p::metal_detail::set_hw_topo_override_for_test(&ultra_256g);
        p::metal_detail::set_metal_autotune_override_for_test(1);
        expect(p::metal_detail::q6n8_wide_head_flag_on(),
               "apple10-ultra-96g+ autotune=1 must enable wide_head flag");
        expect(p::metal_detail::q6n8_wide_head_r256_flag_on(),
               "apple10-ultra-96g+ autotune=1 must enable wide_head_r256 flag");

        p::metal_detail::set_metal_autotune_override_for_test(0);
        expect(!p::metal_detail::q6n8_wide_head_flag_on(),
               "apple10-ultra-96g+ autotune=0 must roll wide_head flag back to OFF");
        expect(!p::metal_detail::q6n8_wide_head_r256_flag_on(),
               "apple10-ultra-96g+ autotune=0 must roll wide_head_r256 flag back to OFF");

        p::metal_detail::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            p::metal_detail::set_hw_topo_override_for_test(&t);
            expect(!p::metal_detail::q6n8_wide_head_flag_on(),
                   "non-Ultra tier must keep wide_head flag OFF");
            expect(!p::metal_detail::q6n8_wide_head_r256_flag_on(),
                   "non-Ultra tier must keep wide_head_r256 flag OFF");
        }
    }

    // Override toggle 0/1/-1 and strict dependency on metal_q6n8_wide_head_enabled().
    p::metal_q6n8_wide_head_r256_set_override(0);
    expect(!p::metal_detail::q6n8_wide_head_r256_flag_on(), "override(0) must clear R256 flag");
    expect(!p::metal_q6n8_wide_head_r256_enabled(), "override(0) must disable wide_head_r256");

    p::metal_q6n8_wide_head_set_override(0);
    p::metal_q6n8_wide_head_r256_set_override(1);
    expect(p::metal_detail::q6n8_wide_head_r256_flag_on(), "override(1) must set R256 flag");
    expect(!p::metal_q6n8_wide_head_r256_enabled(),
           "wide_head=0 + wide_head_r256=1 must keep metal_q6n8_wide_head_r256_enabled() false");

    p::metal_q6n8_wide_head_set_override(1);
    const bool a10_avail = p::metal_planar_pack_a10_available();
    expect(p::metal_q6n8_wide_head_r256_enabled() == a10_avail,
           "wide_head=1 + wide_head_r256=1 must match metal_planar_pack_a10_available()");

    p::metal_q6n8_wide_head_set_override(-1);
    p::metal_q6n8_wide_head_r256_set_override(-1);
    expect(p::metal_detail::q6n8_wide_head_flag_on() == expect_wh,
           "wide_head override(-1) must restore env default");
    expect(p::metal_detail::q6n8_wide_head_r256_flag_on() == expect_r256,
           "wide_head_r256 override(-1) must restore env default");

    if (bad == 0) {
        std::printf("PASS q6_n8_wide_head_r256 policy (default-OFF, requires wide_head, override 0/1/-1, a10_avail=%d)\n",
                    int(a10_avail));
    }

    if (!a10_avail || p::metal_detail::hw_topo().host_ram_bytes < (uint64_t(96) << 30)) {
        std::printf("SKIP q6_n8_wide_head_r256_parity GPU cases (requires Apple10 and >= 96 GiB RAM)\n");
        return bad;
    }

    struct R256OverrideGuard {
        R256OverrideGuard() {
            p::metal_step_r64_set_override(1);
            p::metal_step_r256_set_override(1);
            p::metal_q6n8_wide_head_set_override(1);
            p::metal_q6n8_wide_head_r256_set_override(0);
        }
        ~R256OverrideGuard() {
            p::metal_q6n8_wide_head_r256_set_override(-1);
            p::metal_q6n8_wide_head_set_override(-1);
            p::metal_step_r256_set_override(-1);
            p::metal_step_r64_set_override(-1);
        }
    } guard;

    auto cpu_ref_q6_f16 = [](const std::vector<float>& w_deq, const std::vector<uint16_t>& xh,
                             int rows, int ni, int no) -> std::vector<float> {
        std::vector<float> xf(size_t(rows) * size_t(ni));
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = ggml_fp16_to_fp32(xh[i]);
        std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float* xr = xf.data() + size_t(r) * size_t(ni);
            float* yr = y.data() + size_t(r) * size_t(no);
            for (int c = 0; c < no; ++c) {
                const float* wc = w_deq.data() + size_t(c) * size_t(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) acc += double(xr[k]) * double(wc[k]);
                yr[c] = float(acc);
            }
        }
        return y;
    };

    auto check_vs_ref = [&](const std::vector<float>& got, const std::vector<float>& ref,
                            int rows, int no, bool require_top1, double min_cos, float max_abs_tol,
                            float rel_tol, const char* lbl) -> int {
        double dot = 0.0, ng = 0.0, nr = 0.0, sq_diff = 0.0;
        float max_abs = 0.0f;
        int ok_top1 = 0;
        int non_finite = 0;
        for (int r = 0; r < rows; ++r) {
            const size_t base = size_t(r) * size_t(no);
            float bg = -INFINITY, br = -INFINITY;
            int ig = 0, ir = 0;
            for (int c = 0; c < no; ++c) {
                const float gv = got[base + size_t(c)];
                const float rv = ref[base + size_t(c)];
                if (!std::isfinite(gv) || !std::isfinite(rv)) {
                    ++non_finite;
                    continue;
                }
                const double d = double(gv) - double(rv);
                const float diff = float(std::fabs(d));
                if (diff > max_abs) max_abs = diff;
                sq_diff += d * d;
                dot += double(gv) * double(rv);
                ng += double(gv) * double(gv);
                nr += double(rv) * double(rv);
                if (gv > bg) { bg = gv; ig = c; }
                if (rv > br) { br = rv; ir = c; }
            }
            if (ig == ir) ++ok_top1;
        }
        const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
        const float rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(nr)));
        const bool pass = (non_finite == 0) && cos_sim >= min_cos &&
                          (!require_top1 || ok_top1 == rows) &&
                          (max_abs_tol <= 0.0f || max_abs <= max_abs_tol) &&
                          (rel_tol <= 0.0f || rel_err <= rel_tol);
        if (!pass) {
            std::printf("FAIL %s: non_finite=%d cos=%.7f top1=%d/%d max_abs=%.6g rel=%.3e\n",
                        lbl, non_finite, cos_sim, ok_top1, rows, double(max_abs), double(rel_err));
            return 1;
        }
        std::printf("PASS %s: cos=%.6f top1=%d/%d max_abs=%.6g rel=%.3e\n",
                    lbl, cos_sim, ok_top1, rows, double(max_abs), double(rel_err));
        return 0;
    };

    const struct Shape { const char* name; int ni; int no; bool full_cpu; } shapes[] = {
        {"fast128_256",   2048,  256, true},
        {"tail_no70",     2048,   70, true},
        {"fast128_4096",  2048, 4096, false},
    };
    // Covers Chunk-2 paths: 1 (gemv), 8 (tm16+SK), 32 (tm32), 48 (partial wt64), 64 (wt64),
    // 75/112 (partial sm128), and 128 (full sm128[_fast]).
    const int row_cases[] = {129, 136, 160, 176, 192, 203, 240, 256};

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        std::vector<float> w_deq;
        if (s.full_cpu) {
            w_deq.resize(size_t(s.ni) * size_t(s.no));
            ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(gguf.data(), w_deq.data(), w_deq.size());
        }
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));

        constexpr int kMaxR = 256;
        auto xf = values(size_t(kMaxR) * size_t(s.ni), 0.7f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer y_base(size_t(kMaxR) * size_t(s.no) * sizeof(float));
        Buffer y_got(size_t(kMaxR) * size_t(s.no) * sizeof(float));
        const uint16_t* dx_ptr = static_cast<const uint16_t*>(dx_h.ptr);

        for (int rows : row_cases) {
            const size_t n = size_t(rows) * size_t(s.no);
            ck(g::memset_async(y_base.ptr, 0xFF, n * sizeof(float), stream));
            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));

            p::metal_q6n8_wide_head_r256_set_override(0);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_base.as(), s.ni, s.no, rows, stream, false);

            p::metal_q6n8_wide_head_r256_set_override(1);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));

            auto got = y_got.read(n);
            auto base = y_base.read(n);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head_r256 vs_r256_off %s (%dx%d r=%d)",
                          s.name, s.ni, s.no, rows);
            bad += check_vs_ref(got, base, rows, s.no, /*require_top1=*/true, 0.999999, 5e-4f, 1e-3f, lbl);

            if (s.full_cpu) {
                auto cpu_ref = cpu_ref_q6_f16(w_deq, xh, rows, s.ni, s.no);
                std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head_r256 vs_cpu %s (%dx%d r=%d)",
                              s.name, s.ni, s.no, rows);
                // GPU FP16 dequant vs FP64 CPU reference: check tight numerical parity without
                // requiring exact top1 on random near-tie rows (exact top1 parity vs r256=0 is above).
                bad += check_vs_ref(got, cpu_ref, rows, s.no, /*require_top1=*/false, 0.99999, 5e-2f, 3e-3f, lbl);
            }
        }

        // 4B-aligned non-16B-aligned y_f32 (+1 float offset) at rows={240, 256}: exercises fast128
        // 16B alignment guard on both [0, 128) and [128, rows) chunks.
        if (s.full_cpu) {
            Buffer y_unaligned_buf((size_t(kMaxR) * size_t(s.no) + 4u) * sizeof(float));
            float* y_unaligned = y_unaligned_buf.as() + 1;
            for (int rows : {240, 256}) {
                const size_t n = size_t(rows) * size_t(s.no);
                ck(g::memset_async(y_base.ptr, 0xFF, n * sizeof(float), stream));
                ck(g::memset_async(y_unaligned_buf.ptr, 0xFF, (n + 4u) * sizeof(float), stream));
                p::metal_q6n8_wide_head_r256_set_override(0);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_base.as(), s.ni, s.no, rows, stream, false);
                p::metal_q6n8_wide_head_r256_set_override(1);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_ptr, y_unaligned, s.ni, s.no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                std::vector<float> got(n);
                ck(g::memcpy_sync(got.data(), y_unaligned, n * sizeof(float), g::kDeviceToHost));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head_r256 unaligned_y %s (%dx%d r=%d)",
                              s.name, s.ni, s.no, rows);
                bad += check_vs_ref(got, y_base.read(n), rows, s.no, /*require_top1=*/true,
                                    0.999999, 5e-4f, 1e-3f, lbl);
            }
        }

        // Outlier |x|=1000 stress at rows=240 and rows=256: 0 NaN/Inf + tight parity vs baseline & CPU ref.
        if (s.full_cpu) {
            std::vector<uint16_t> xh_out = xh;
            for (size_t i = 0; i < xh_out.size(); i += 31) {
                xh_out[i] = ggml_fp32_to_fp16((i & 1) ? 1000.0f : -1000.0f);
            }
            Buffer dx_out(xh_out.size() * sizeof(uint16_t));
            dx_out.put(xh_out.data(), xh_out.size() * sizeof(uint16_t));
            for (int rows : {240, 256}) {
                const size_t n = size_t(rows) * size_t(s.no);
                ck(g::memset_async(y_base.ptr, 0xFF, n * sizeof(float), stream));
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                p::metal_q6n8_wide_head_r256_set_override(0);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_out.ptr, y_base.as(), s.ni, s.no, rows, stream, false);
                p::metal_q6n8_wide_head_r256_set_override(1);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_out.ptr, y_got.as(), s.ni, s.no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                auto got = y_got.read(n);
                auto base = y_base.read(n);
                auto cpu_ref = cpu_ref_q6_f16(w_deq, xh_out, rows, s.ni, s.no);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head_r256 outlier_vs_base %s (%dx%d r=%d)",
                              s.name, s.ni, s.no, rows);
                bad += check_vs_ref(got, base, rows, s.no, /*require_top1=*/true, 0.999999, 0.0f, 1e-3f, lbl);
                std::snprintf(lbl, sizeof(lbl), "q6_n8_wide_head_r256 outlier_vs_cpu %s (%dx%d r=%d)",
                              s.name, s.ni, s.no, rows);
                bad += check_vs_ref(got, cpu_ref, rows, s.no, /*require_top1=*/false, 0.99999, 2.0f, 3e-3f, lbl);
            }
        }
    }

    // Verify rows > 256 (prefill) and step_r256=0 for rows in [129, 256] are rejected cleanly even
    // when wide_head=1 and wide_head_r256=1.
    {
        const int ni = 256, no = 64;
        auto wf = values(size_t(ni) * size_t(no), 0.25f);
        auto gguf = quantize_q6_k(wf, ni, no);
        Buffer dw_n8(gguf.size());
        dw_n8.put(gguf.data(), gguf.size());
        Buffer dx(size_t(257) * size_t(ni) * sizeof(uint16_t));
        Buffer dy(size_t(257) * size_t(no) * sizeof(float));
        p::metal_q6n8_wide_head_r256_set_override(1);
        bool threw = false;
        try {
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx.ptr, dy.as(), ni, no, 257, stream, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL q6_n8_wide_head_r256 accepted rows=257\n");
            ++bad;
        }

        p::metal_step_r256_set_override(0);
        for (int bad_rows : {129, 176, 240, 256}) {
            bool threw_step = false;
            try {
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx.ptr, dy.as(), ni, no, bad_rows, stream, false);
            } catch (const std::invalid_argument&) {
                threw_step = true;
            }
            if (!threw_step) {
                std::printf("FAIL q6_n8_wide_head_r256 accepted rows=%d with step_r256=0\n", bad_rows);
                ++bad;
            }
        }
        p::metal_step_r256_set_override(1);
    }

    return bad;
}

int test_q6_n16_head_policy() {
    int bad = 0;
    namespace md = p::metal_detail;
    struct EnvRestore {
        const char* name;
        bool had = false;
        std::string val;
        explicit EnvRestore(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                val = v;
            }
        }
        ~EnvRestore() {
            if (had) setenv(name, val.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct Guard {
        ~Guard() {
            p::metal_head_q6k_n16_set_override(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    EnvRestore g_n16("STRATA_METAL_HEAD_Q6K_N16");
    EnvRestore g_q6k("STRATA_METAL_PLANAR_Q6K");
    unsetenv("STRATA_METAL_HEAD_Q6K_N16");
    unsetenv("STRATA_METAL_PLANAR_Q6K");
    p::metal_head_q6k_n16_set_override(-1);

    if (p::metal_head_q6k_n16_flag_on() || p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: must be Default-OFF when unset\n");
        ++bad;
    }
    setenv("STRATA_METAL_HEAD_Q6K_N16", "0", 1);
    if (p::metal_head_q6k_n16_flag_on() || p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: must be OFF when =0\n");
        ++bad;
    }
    setenv("STRATA_METAL_HEAD_Q6K_N16", "1", 1);
    if (!p::metal_head_q6k_n16_flag_on()) {
        std::printf("FAIL q6_n16_policy: flag_on must be true when =1\n");
        ++bad;
    }
    md::set_metal_autotune_override_for_test(0);
    if (p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: STRATA_METAL_AUTOTUNE=0 must disable metal_head_q6k_n16_enabled()\n");
        ++bad;
    }
    md::set_metal_autotune_override_for_test(1);
    setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
    if (p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: STRATA_METAL_PLANAR_Q6K=moe must disable metal_head_q6k_n16_enabled()\n");
        ++bad;
    }
    setenv("STRATA_METAL_PLANAR_Q6K", "head", 1);
    md::set_metal_force_m3_override_for_test(1);
    if (p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: STRATA_METAL_FORCE_M3=1 must disable metal_head_q6k_n16_enabled()\n");
        ++bad;
    }
    md::set_metal_force_m3_override_for_test(0);
    md::MetalHwTopo fake_m4 = md::hw_topo();
    fake_m4.is_apple10 = false;
    fake_m4.is_apple11 = false;
    fake_m4.gpu_gen = 16;
    md::set_hw_topo_override_for_test(&fake_m4);
    if (p::metal_head_q6k_n16_enabled()) {
        std::printf("FAIL q6_n16_policy: non-Apple10 must disable metal_head_q6k_n16_enabled()\n");
        ++bad;
    }
    md::set_hw_topo_override_for_test(nullptr);

    const bool expect_a10 = md::hw_topo().is_apple10 &&
                            md::mm_backend() == md::MmBackend::Metal4Mpp &&
                            p::metal_planar_pack_a10_available();
    if (p::metal_head_q6k_n16_enabled() != expect_a10) {
        std::printf("FAIL q6_n16_policy: enabled=%d != expect_a10=%d\n",
                    int(p::metal_head_q6k_n16_enabled()), int(expect_a10));
        ++bad;
    }

    auto expect_invalid = [&](const char* name, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL q6_n16 arg_check (%s): did not throw std::invalid_argument\n", name);
            ++bad;
        }
    };
    const void* aw = reinterpret_cast<const void*>(uintptr_t(0x10000ULL));
    const void* ax = reinterpret_cast<const void*>(uintptr_t(0x20000ULL));
    float* ay = reinterpret_cast<float*>(uintptr_t(0x30000ULL));
    const int32_t* aids = reinterpret_cast<const int32_t*>(uintptr_t(0x40000ULL));
    expect_invalid("no%16!=0",       [&] { p::planar_q6_n16_gemm_f16(aw, ax, ay, 256, 24, 4, nullptr); });
    expect_invalid("ni%256!=0",      [&] { p::planar_q6_n16_gemm_f16(aw, ax, ay, 128, 32, 4, nullptr); });
    expect_invalid("rows<=0",        [&] { p::planar_q6_n16_gemm_f16(aw, ax, ay, 256, 32, 0, nullptr); });
    expect_invalid("w_unaligned",    [&] { p::planar_q6_n16_gemm_f16(static_cast<const uint8_t*>(aw) + 8, ax, ay, 256, 32, 4, nullptr); });
    expect_invalid("x_unaligned",    [&] { p::planar_q6_n16_gemm_f16(aw, static_cast<const uint8_t*>(ax) + 2, ay, 256, 32, 4, nullptr); });
    expect_invalid("idx_null_ids",   [&] { p::planar_q6_n16_gemm_f16_indexed(aw, nullptr, 37, 256, ax, ay, 256, 4, nullptr); });
    expect_invalid("idx_nofull%16",  [&] { p::planar_q6_n16_gemm_f16_indexed(aw, aids, 37, 248, ax, ay, 256, 4, nullptr); });
    expect_invalid("f32_no%16!=0",   [&] { p::planar_q6_n16_gemm_f32(aw, static_cast<const float*>(ax), ay, 256, 24, 4, nullptr); });

    if (bad == 0) {
        std::printf("PASS q6_n16_head_policy & arg validation\n");
    }
    return bad;
}

int test_q6_n16_head_parity(g::Stream stream) {
    if (!p::metal_planar_pack_a10_available()) {
        std::printf("SKIP q6_n16_head_parity (requires Apple10 Metal 4 MPP)\n");
        return 0;
    }
    int bad = 0;
    g::metal::set_optimize(true);

    std::string comp_err;
    if (!p::metal_detail::verify_planar_pack_a10_pipelines_compile(&comp_err)) {
        std::printf("FAIL verify_planar_pack_a10_pipelines_compile: %s\n", comp_err.c_str());
        ++bad;
    }
    if (!p::metal_head_q6k_n16_ready()) {
        std::printf("FAIL metal_head_q6k_n16_ready() returned false on Apple10\n");
        return bad + 1;
    }

    auto check_max_rel = [&](const std::vector<float>& got, const std::vector<float>& ref,
                             const char* label, float tol) -> int {
        int errs = 0;
        float max_rel = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float d = std::abs(got[i] - ref[i]);
            const float denom = std::max(1.0f, std::abs(ref[i]));
            const float rel = d / denom;
            if (rel > max_rel) max_rel = rel;
            if (!std::isfinite(got[i]) || rel > tol) ++errs;
        }
        if (errs > 0) {
            std::printf("FAIL %s: %d mismatches, max_rel=%.3e (tol=%.1e)\n", label, errs, max_rel, tol);
        }
        return errs;
    };

    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"nb1_256",   256,  256},
        {"nb2_512",   512,  256},
        {"nb3_768",   768,  256},
        {"nb8_256",  2048,  256},
        {"nb8_4096", 2048, 4096},
    };
    const int row_counts[] = {1, 5, 8, 10, 12, 16, 20, 32, 40};
    constexpr int kMaxRows = 40;
    constexpr float kTol = 1.5e-3f;

    for (const auto& s : shapes) {
        auto wf = values(size_t(s.ni) * size_t(s.no), 0.25f);
        auto gguf = quantize_q6_k(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_raw(wb), dw_n16(wb);
        dw_raw.put(gguf.data(), wb);
        dw_n16.put(gguf.data(), wb);
        p::repack_q6_k_to_n16_inplace_gpu(dw_n16.ptr, s.ni, s.no, stream, 1, 0);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register(dw_n16.ptr, wb, p::PlanarPackFormat::Q6_K_N16, s.ni, s.no);

        auto xf = values(size_t(kMaxRows) * size_t(s.ni), 0.65f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_f(xf);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        // Raw GGML GPU reference for all kMaxRows rows (chunked by 16).
        Buffer y_ref_all(size_t(kMaxRows) * size_t(s.no) * sizeof(float));
        for (int r0 = 0; r0 < kMaxRows; r0 += 16) {
            const int rc = std::min(16, kMaxRows - r0);
            p::raw_ggml_q6_k_gemm_f16_ref(
                dw_raw.ptr, static_cast<const uint16_t*>(dx_h.ptr) + size_t(r0) * size_t(s.ni),
                y_ref_all.as() + size_t(r0) * size_t(s.no), s.ni, s.no, rc, stream, false);
        }
        ck(g::stream_synchronize(stream));
        const auto ref_all = y_ref_all.read(size_t(kMaxRows) * size_t(s.no));

        Buffer y_got(size_t(kMaxRows) * size_t(s.no) * sizeof(float));

        // 1. Non-indexed FP16 & FP32 across all row counts (including multi-chunk M=40 and M=1 modes).
        for (int rows : row_counts) {
            const size_t n = size_t(rows) * size_t(s.no);
            std::vector<float> ref_slice(ref_all.begin(), ref_all.begin() + ptrdiff_t(n));

            ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
            p::planar_q6_n16_gemm_f16(dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n16_f16 %s (%dx%d M=%d)", s.name, s.ni, s.no, rows);
            bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);

            if (rows == 1) {
                for (int m1_mode : {1, 2, 3}) {
                    p::metal_detail::planar_q6_n16_m1_mode_set_override(m1_mode);
                    ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                    p::planar_q6_n16_gemm_f16(dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, 1, stream, false);
                    ck(g::stream_synchronize(stream));
                    std::snprintf(lbl, sizeof(lbl), "q6_n16_f16_m1_mode%d %s (%dx%d)", m1_mode, s.name, s.ni, s.no);
                    bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);
                }
                p::metal_detail::planar_q6_n16_m1_mode_set_override(0);
            }

            if (rows == 1 || rows == 5 || rows == 16 || rows == 20 || rows == 40) {
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                p::planar_q6_n16_gemm_f32(dw_n16.ptr, dx_f.as(), y_got.as(), s.ni, s.no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                std::snprintf(lbl, sizeof(lbl), "q6_n16_f32 %s (%dx%d M=%d)", s.name, s.ni, s.no, rows);
                bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);
            }
        }

        // 2. Indexed FP16 & FP32 (including non-multiple-of-16 n_sel=37, OOB row_ids {-1, no_full}, and large n_sel).
        const int n_sel = (s.no >= 4096) ? 517 : 37;
        std::vector<int32_t> h_ids(static_cast<size_t>(n_sel));
        for (int j = 0; j < n_sel; ++j) {
            h_ids[size_t(j)] = (j * 73 + 11) % s.no;
        }
        if (s.ni == 768) {
            h_ids[0] = -1;
            h_ids[7] = s.no;
            h_ids[16] = -1;
            h_ids[size_t(n_sel - 1)] = s.no;
        }
        Buffer d_ids(size_t(n_sel) * sizeof(int32_t));
        d_ids.put(h_ids.data(), size_t(n_sel) * sizeof(int32_t));
        Buffer y_idx(size_t(kMaxRows) * size_t(n_sel) * sizeof(float));

        for (int rows : {1, 5, 12, 16, 20, 32, 40}) {
            const size_t n = size_t(rows) * size_t(n_sel);
            std::vector<float> ref_idx(n, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < n_sel; ++j) {
                    const int32_t id = h_ids[size_t(j)];
                    ref_idx[size_t(r) * size_t(n_sel) + size_t(j)] =
                        (id >= 0 && id < s.no)
                            ? ref_all[size_t(r) * size_t(s.no) + size_t(id)]
                            : 0.0f;
                }
            }
            ck(g::memset_async(y_idx.ptr, 0xFF, n * sizeof(float), stream));
            p::planar_q6_n16_gemm_f16_indexed(dw_n16.ptr, static_cast<const int32_t*>(d_ids.ptr),
                                              n_sel, s.no, dx_h.ptr, y_idx.as(), s.ni, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "q6_n16_f16_idx %s (sel=%d M=%d)", s.name, n_sel, rows);
            bad += check_max_rel(y_idx.read(n), ref_idx, lbl, kTol);

            if (rows == 5 || rows == 20 || rows == 40) {
                ck(g::memset_async(y_idx.ptr, 0xFF, n * sizeof(float), stream));
                p::planar_q6_n16_gemm_f32_indexed(dw_n16.ptr, static_cast<const int32_t*>(d_ids.ptr),
                                                  n_sel, s.no, dx_f.as(), y_idx.as(), s.ni, rows, stream, false);
                ck(g::stream_synchronize(stream));
                std::snprintf(lbl, sizeof(lbl), "q6_n16_f32_idx %s (sel=%d M=%d)", s.name, n_sel, rows);
                bad += check_max_rel(y_idx.read(n), ref_idx, lbl, kTol);
            }
        }

        // 3. Transparent dispatch via metal_dense_a10_mul_f16_head & Mmq::mul + unaligned slice reject.
        if (s.ni == 2048 && s.no == 4096) {
            for (int rows : {1, 10, 20, 40}) {
                const size_t n = size_t(rows) * size_t(s.no);
                std::vector<float> ref_slice(ref_all.begin(), ref_all.begin() + ptrdiff_t(n));
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                const bool ok_h = p::metal_dense_a10_mul_f16_head(
                    int(GGML_TYPE_Q6_K), dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, rows, stream);
                ck(g::stream_synchronize(stream));
                if (!ok_h) {
                    std::printf("FAIL metal_dense_a10_mul_f16_head(Q6_K_N16 M=%d) returned false\n", rows);
                    ++bad;
                } else {
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "q6_n16_dense_a10_head (M=%d)", rows);
                    bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);
                }
            }
            // Reject unaligned slice (no % 16 != 0) cleanly.
            if (p::metal_dense_a10_mul_f16_head(int(GGML_TYPE_Q6_K), dw_n16.ptr, dx_h.ptr,
                                                y_got.as(), s.ni, s.no - 8, 8, stream)) {
                std::printf("FAIL metal_dense_a10_mul_f16_head(Q6_K_N16) accepted no%%16!=0\n");
                ++bad;
            }
            // Mmq::mul transparent dispatch (prefill path on registered Q6_K_N16).
            {
                p::Mmq mmq;
                const int rows = 40;
                const size_t n = size_t(rows) * size_t(s.no);
                std::vector<float> ref_slice(ref_all.begin(), ref_all.begin() + ptrdiff_t(n));
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                mmq.mul(dw_n16.ptr, int(GGML_TYPE_Q6_K), s.no, s.ni, 0, 1, dx_h.ptr,
                        nullptr, nullptr, rows, rows, y_got.as(), s.no, stream);
                ck(g::stream_synchronize(stream));
                bad += check_max_rel(y_got.read(n), ref_slice, "q6_n16_mmq_mul (M=40)", kTol);
            }

            // 4. 3x ICB replay bit-exactness (non-indexed M=1, M=10, M=20 + f32 M=10 + indexed M=10).
            if (!p::metal_planar_q6_n8_ensure_f16_scratch(stream, size_t(32) * size_t(s.ni))) {
                std::printf("FAIL q6_n16 ICB: failed to ensure FP16 scratch\n");
                ++bad;
            }
            auto check_icb = [&](const char* name, size_t n_out_el, Buffer& ybuf, auto&& record_fn) {
                ck(g::memset_async(ybuf.ptr, 0xFF, n_out_el * sizeof(float), stream));
                record_fn();
                ck(g::stream_synchronize(stream));
                const auto eager = ybuf.read(n_out_el);

                g::Graph graph = nullptr;
                g::GraphExec exec = nullptr;
                ck(g::begin_capture(stream));
                record_fn();
                ck(g::end_capture(stream, &graph));
                ck(g::graph_instantiate(&exec, graph));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(ybuf.ptr, 0xA5, n_out_el * sizeof(float), stream));
                    ck(g::graph_launch(exec, stream));
                    ck(g::stream_synchronize(stream));
                    const auto got = ybuf.read(n_out_el);
                    if (std::memcmp(got.data(), eager.data(), n_out_el * sizeof(float)) != 0) {
                        std::printf("FAIL q6_n16 ICB %s rep=%d: not bit-exact with eager\n", name, rep);
                        ++bad;
                    }
                }
                ck(g::graph_exec_destroy(exec));
                ck(g::graph_destroy(graph));
            };
            check_icb("f16_m1", size_t(1) * size_t(s.no), y_got, [&] {
                p::planar_q6_n16_gemm_f16(dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, 1, stream, false);
            });
            check_icb("f16_m10", size_t(10) * size_t(s.no), y_got, [&] {
                p::planar_q6_n16_gemm_f16(dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, 10, stream, false);
            });
            check_icb("f16_m20_tm32", size_t(20) * size_t(s.no), y_got, [&] {
                p::planar_q6_n16_gemm_f16(dw_n16.ptr, dx_h.ptr, y_got.as(), s.ni, s.no, 20, stream, false);
            });
            check_icb("f32_m10", size_t(10) * size_t(s.no), y_got, [&] {
                p::planar_q6_n16_gemm_f32(dw_n16.ptr, dx_f.as(), y_got.as(), s.ni, s.no, 10, stream, false);
            });
            check_icb("f16_idx_m10", size_t(10) * size_t(n_sel), y_idx, [&] {
                p::planar_q6_n16_gemm_f16_indexed(dw_n16.ptr, static_cast<const int32_t*>(d_ids.ptr),
                                                  n_sel, s.no, dx_h.ptr, y_idx.as(), s.ni, 10, stream, false);
            });
        }

        p::metal_planar_pack_unregister_range(dw_n16.ptr, wb);
    }

    if (bad == 0) {
        std::printf("PASS q6_n16_head_parity (all shapes, M=1..40, f16/f32, indexed, dense_a10/Mmq, 3x ICB)\n");
    }
    return bad;
}

int test_q6_n8_smallm_parity(g::Stream stream) {
    int bad = 0;
    struct Guard {
        ~Guard() {
            p::metal_q6n8_smallm_set_override(-1);
            p::metal_detail::set_metal_force_m3_override_for_test(-1);
            p::metal_detail::set_metal_autotune_override_for_test(-1);
            p::metal_detail::set_metal_muse_glimmer_override_for_test(-1);
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    // 1. Policy & override checks on all Macs.
    p::metal_q6n8_smallm_set_override(0);
    if (p::metal_detail::q6n8_smallm_flag_on() || p::metal_q6n8_smallm_enabled()) {
        std::printf("FAIL q6_n8_smallm policy: override=0 must disable\n");
        ++bad;
    }
    p::metal_q6n8_smallm_set_override(1);
    if (!p::metal_detail::q6n8_smallm_flag_on()) {
        std::printf("FAIL q6_n8_smallm policy: override=1 must enable flag_on\n");
        ++bad;
    }
    const bool expect_en = p::metal_planar_pack_a10_available() && !p::metal_detail::metal_force_m3_enabled();
    if (p::metal_q6n8_smallm_enabled() != expect_en) {
        std::printf("FAIL q6_n8_smallm policy: enabled=%d (expected %d)\n",
                    int(p::metal_q6n8_smallm_enabled()), int(expect_en));
        ++bad;
    }
    p::metal_detail::set_metal_force_m3_override_for_test(1);
    if (p::metal_q6n8_smallm_enabled()) {
        std::printf("FAIL q6_n8_smallm policy: FORCE_M3=1 must disable enabled() even with override=1\n");
        ++bad;
    }
    p::metal_detail::set_metal_force_m3_override_for_test(-1);
    p::metal_q6n8_smallm_set_override(-1);
    p::warm_repack_pipelines();

    if (!p::metal_planar_pack_a10_available()) {
        std::printf("SKIP q6_n8_smallm_parity GPU execution (requires Apple10 Metal 4 MPP)\n");
        return bad;
    }

    g::metal::set_optimize(true);
    p::metal_q6n8_smallm_set_override(1);
    p::warm_repack_pipelines();

    std::string comp_err;
    if (!p::metal_detail::verify_planar_pack_a10_pipelines_compile(&comp_err)) {
        std::printf("FAIL q6_n8_smallm compile check: %s\n", comp_err.c_str());
        ++bad;
    }

    auto check_max_rel = [&](const std::vector<float>& got, const std::vector<float>& ref,
                             const char* label, float tol) -> int {
        int errs = 0;
        float max_rel = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float d = std::abs(got[i] - ref[i]);
            const float denom = std::max(1.0f, std::abs(ref[i]));
            const float rel = d / denom;
            if (rel > max_rel) max_rel = rel;
            if (!std::isfinite(got[i]) || rel > tol) ++errs;
        }
        if (errs > 0) {
            std::printf("FAIL %s: %d mismatches, max_rel=%.3e (tol=%.1e)\n", label, errs, max_rel, tol);
        }
        return errs;
    };

    constexpr int kMaxRows = 9;
    constexpr float kTol = 1.5e-3f;
    const int nis[] = {256, 512, 2048};
    const int nos[] = {17, 37, 64, 250, 256};
    const int small_rows[] = {1, 2, 3, 4, 5, 6, 8};

    // 2. Direct 4-kernel matrix (simt_m1, simt_m2, tm8_k2, tm8_k4) across ni={256,512,2048},
    //    aligned (no=64,256) and unaligned tail (no=17,37,250) shapes, rows={1,2,3,4,5,6,8},
    //    plus public planar_q6_n8_gemm_f16 routing verification.
    for (int ni : nis) {
        auto xf = values(size_t(kMaxRows) * size_t(ni), 0.65f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        for (int no : nos) {
            auto wf = values(size_t(ni) * size_t(no), 0.25f);
            auto gguf = quantize_q6_k(wf, ni, no);
            const size_t wb = gguf.size();
            Buffer dw_raw(wb), dw_n8(wb);
            dw_raw.put(gguf.data(), wb);
            dw_n8.put(gguf.data(), wb);
            p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no, stream, 1, 0);
            ck(g::stream_synchronize(stream));

            Buffer y_ref_all(size_t(kMaxRows) * size_t(no) * sizeof(float));
            p::raw_ggml_q6_k_gemm_f16_ref(dw_raw.ptr, dx_h.ptr, y_ref_all.as(), ni, no, kMaxRows, stream, false);
            ck(g::stream_synchronize(stream));
            const auto ref_all = y_ref_all.read(size_t(kMaxRows) * size_t(no));

            Buffer y_got(size_t(kMaxRows) * size_t(no) * sizeof(float));
            const bool expect_public_sk1 = !(no <= 512 && ni >= 2048);

            for (int rows : small_rows) {
                const size_t n = size_t(rows) * size_t(no);
                std::vector<float> ref_slice(ref_all.begin(), ref_all.begin() + ptrdiff_t(n));

                // (a) Direct auto selection (simt_m1 / simt_m2 / tm8_k2 / tm8_k4)
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                if (!p::metal_detail::planar_q6_n8_smallm_raw(
                        dw_n8.ptr, dx_h.ptr, y_got.as(), ni, no, rows, stream, /*force_k_sg=*/0)) {
                    std::printf("FAIL q6_n8_smallm_raw (%dx%d M=%d) returned false\n", ni, no, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(stream));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_smallm_raw (%dx%d M=%d)", ni, no, rows);
                bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);

                // (b) Explicit tm8_k2 and tm8_k4 tail-safety parity for rows={1,2,5,8}
                if (rows == 1 || rows == 2 || rows == 5 || rows == 8) {
                    for (int ksg : {2, 4}) {
                        ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                        if (!p::metal_detail::planar_q6_n8_smallm_raw(
                                dw_n8.ptr, dx_h.ptr, y_got.as(), ni, no, rows, stream, ksg)) {
                            std::printf("FAIL q6_n8_smallm_raw ksg=%d (%dx%d M=%d) returned false\n",
                                        ksg, ni, no, rows);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(stream));
                        std::snprintf(lbl, sizeof(lbl), "q6_n8_smallm_tm8_k%d (%dx%d M=%d)", ksg, ni, no, rows);
                        bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);
                    }
                }

                // (c) Public planar_q6_n8_gemm_f16 routing & parity
                const uint64_t cnt_before = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), ni, no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                const uint64_t cnt_after = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                const uint64_t expect_delta = expect_public_sk1 ? 1u : 0u;
                if (cnt_after - cnt_before != expect_delta) {
                    std::printf("FAIL q6_n8_smallm public count (%dx%d M=%d): delta=%llu (expected %llu)\n",
                                ni, no, rows,
                                static_cast<unsigned long long>(cnt_after - cnt_before),
                                static_cast<unsigned long long>(expect_delta));
                    ++bad;
                }
                std::snprintf(lbl, sizeof(lbl), "q6_n8_smallm_pub (%dx%d M=%d)", ni, no, rows);
                bad += check_max_rel(y_got.read(n), ref_slice, lbl, kTol);
            }

            // 3x Metal graph capture/replay on unaligned tail (ni=512, no=37)
            if (ni == 512 && no == 37) {
                for (int rows : {1, 2, 4, 8}) {
                    const size_t n = size_t(rows) * size_t(no);
                    ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), ni, no, rows, stream, false);
                    ck(g::stream_synchronize(stream));
                    const auto eager = y_got.read(n);

                    g::Graph gr = nullptr;
                    g::GraphExec ex = nullptr;
                    ck(g::begin_capture(stream));
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), ni, no, rows, stream, false);
                    ck(g::end_capture(stream, &gr));
                    ck(g::graph_instantiate(&ex, gr));
                    for (int rep = 0; rep < 3; ++rep) {
                        ck(g::memset_async(y_got.ptr, 0xA5, n * sizeof(float), stream));
                        ck(g::graph_launch(ex, stream));
                        ck(g::stream_synchronize(stream));
                        const auto got = y_got.read(n);
                        if (std::memcmp(got.data(), eager.data(), n * sizeof(float)) != 0) {
                            std::printf("FAIL q6_n8_smallm graph (%dx%d M=%d rep=%d): mismatch vs eager\n",
                                        ni, no, rows, rep);
                            ++bad;
                        }
                    }
                    ck(g::graph_exec_destroy(ex));
                    ck(g::graph_destroy(gr));
                }
            }
        }
    }

    // 3. Large-N LM-head-like shapes (ni=2048, no=529 unaligned tail & no=1024 aligned -> sk==1):
    //    verifies ALL 4 kernels (simt_m1, simt_m2, tm8_k2, tm8_k4) via public planar_q6_n8_gemm_f16,
    //    override=0 rollback, rows=9 non-trigger, and 3x Metal graph capture/replay!
    {
        constexpr int kNi = 2048;
        auto xf = values(size_t(kMaxRows) * size_t(kNi), 0.65f);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        Buffer dx_h(xh.size() * sizeof(uint16_t));
        dx_h.put(xh.data(), xh.size() * sizeof(uint16_t));

        for (int no : {529, 1024}) {
            auto wf = values(size_t(kNi) * size_t(no), 0.25f);
            auto gguf = quantize_q6_k(wf, kNi, no);
            const size_t wb = gguf.size();
            Buffer dw_raw(wb), dw_n8(wb);
            dw_raw.put(gguf.data(), wb);
            dw_n8.put(gguf.data(), wb);
            p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, kNi, no, stream, 1, 0);
            ck(g::stream_synchronize(stream));

            Buffer y_ref_all(size_t(kMaxRows) * size_t(no) * sizeof(float));
            p::raw_ggml_q6_k_gemm_f16_ref(dw_raw.ptr, dx_h.ptr, y_ref_all.as(), kNi, no, kMaxRows, stream, false);
            ck(g::stream_synchronize(stream));
            const auto ref_all = y_ref_all.read(size_t(kMaxRows) * size_t(no));
            Buffer y_got(size_t(kMaxRows) * size_t(no) * sizeof(float));

            for (int rows : small_rows) {
                const size_t n = size_t(rows) * size_t(no);
                std::vector<float> ref_slice(ref_all.begin(), ref_all.begin() + ptrdiff_t(n));
                const uint64_t cnt_before = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                ck(g::memset_async(y_got.ptr, 0xFF, n * sizeof(float), stream));
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), kNi, no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                const uint64_t cnt_after = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                if (cnt_after - cnt_before != 1u) {
                    std::printf("FAIL q6_n8_smallm head (%dx%d M=%d): dispatch delta=%llu (expected 1)\n",
                                kNi, no, rows, static_cast<unsigned long long>(cnt_after - cnt_before));
                    ++bad;
                }
                const auto eager = y_got.read(n);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "q6_n8_smallm_head (%dx%d M=%d)", kNi, no, rows);
                bad += check_max_rel(eager, ref_slice, lbl, kTol);

                // 3x Metal graph capture/replay covering simt_m1 (1), simt_m2 (2), tm8_k2 (4), tm8_k4 (8).
                if (rows == 1 || rows == 2 || rows == 4 || rows == 8) {
                    g::Graph gr = nullptr;
                    g::GraphExec ex = nullptr;
                    ck(g::begin_capture(stream));
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), kNi, no, rows, stream, false);
                    ck(g::end_capture(stream, &gr));
                    ck(g::graph_instantiate(&ex, gr));
                    for (int rep = 0; rep < 3; ++rep) {
                        ck(g::memset_async(y_got.ptr, 0xA5, n * sizeof(float), stream));
                        ck(g::graph_launch(ex, stream));
                        ck(g::stream_synchronize(stream));
                        const auto got = y_got.read(n);
                        if (std::memcmp(got.data(), eager.data(), n * sizeof(float)) != 0) {
                            std::printf("FAIL q6_n8_smallm head graph (%dx%d M=%d rep=%d): mismatch vs eager\n",
                                        kNi, no, rows, rep);
                            ++bad;
                        }
                    }
                    ck(g::graph_exec_destroy(ex));
                    ck(g::graph_destroy(gr));
                }
            }

            // Reject invalid force_k_sg outside {0, 2, 4}.
            if (p::metal_detail::planar_q6_n8_smallm_raw(
                    dw_n8.ptr, dx_h.ptr, y_got.as(), kNi, no, 4, stream, /*force_k_sg=*/3)) {
                std::printf("FAIL q6_n8_smallm_raw (%dx%d): unexpectedly accepted force_k_sg=3\n", kNi, no);
                ++bad;
            }
            // rows=9 (> 8) and override=0 must cleanly bypass q6_n8_smallm.
            {
                const uint64_t cnt_b = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), kNi, no, 9, stream, false);
                ck(g::stream_synchronize(stream));
                if (p::metal_detail::q6n8_smallm_dispatch_count_for_test() != cnt_b) {
                    std::printf("FAIL q6_n8_smallm head (%dx%d M=9): unexpectedly hit smallm\n", kNi, no);
                    ++bad;
                }
            }
            {
                p::metal_q6n8_smallm_set_override(0);
                const uint64_t cnt_b = p::metal_detail::q6n8_smallm_dispatch_count_for_test();
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y_got.as(), kNi, no, 4, stream, false);
                ck(g::stream_synchronize(stream));
                if (p::metal_detail::q6n8_smallm_dispatch_count_for_test() != cnt_b) {
                    std::printf("FAIL q6_n8_smallm head (%dx%d M=4 override=0): unexpectedly hit smallm\n", kNi, no);
                    ++bad;
                }
                p::metal_q6n8_smallm_set_override(1);
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS q6_n8_smallm_parity (simt_m1/m2 + tm8_k2/k4, ni=256/512/2048, no=17/37/64/250/256/529/1024, M=1..8, 3x graph replay)\n");
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    // Subprocess entry modes for testing unbypassable hard-abort guards cleanly (fresh process, no post-fork Metal).
    if (argc > 1 && std::strcmp(argv[1], "--test-abort-q8k8-slots") == 0) {
        const size_t wb = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), 256, 64);
        const void* fake_ptr = reinterpret_cast<const void*>(uintptr_t(0x10000000ULL));
        p::metal_planar_pack_register(fake_ptr, wb, p::PlanarPackFormat::Q8_0_K8, 256, 64);
        k::MmvqSlots slots{};
        slots.w[0] = fake_ptr;
        slots.x[0] = reinterpret_cast<const void*>(uintptr_t(0x20000000ULL));
        slots.y[0] = reinterpret_cast<float*>(uintptr_t(0x30000000ULL));
        k::native_mmvq_slots(int(GGML_TYPE_Q8_0), slots, 1, 256, 64, nullptr);
        return 0;  // Must not reach here!
    }
    if (argc > 1 && std::strcmp(argv[1], "--test-abort-q6n8-dq-cached") == 0) {
        const size_t wb = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q6_K), 256, 64);
        const void* fake_ptr = reinterpret_cast<const void*>(uintptr_t(0x10000000ULL));
        p::metal_planar_pack_register(fake_ptr, wb, p::PlanarPackFormat::Q6_K_N8, 256, 64);
        (void)p::metal_detail::dq_to_half_cached(fake_ptr, int(GGML_TYPE_Q6_K), 64, 256, nullptr);
        return 0;  // Must not reach here!
    }

    int bad = 0;
    g::Stream stream;
    ck(g::stream_create(&stream));

    bad += test_q8_k8_mmvq_and_many_parity(stream);
    bad += test_q8_k8_prefill_mmq_parity(stream);
    bad += test_q8_k8_prefill_i8_parity(stream);
    bad += test_q8_k8_dq_to_half_cached_parity(stream);
    bad += test_q6_n8_mmvq_and_slots_parity(stream);
    bad += test_q6_n8_tm64_parity(stream);
    bad += test_q6_n8_tm64_gy_parity(stream);
    bad += test_q6_n8_wide_head_parity(stream);
    bad += test_q6_n8_wide_head_r256_parity(stream);
    bad += test_q6_n8_smallm_parity(stream);
    bad += test_q6_n16_head_policy();
    bad += test_q6_n16_head_parity(stream);
    bad += test_q8_k8_policy();
    bad += spawn_expect_sigabrt(argv[0], "--test-abort-q8k8-slots");
    bad += spawn_expect_sigabrt(argv[0], "--test-abort-q6n8-dq-cached");

    ck(g::stream_destroy(stream));
    std::printf("\npoly_repack_parity: %s (%d failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
