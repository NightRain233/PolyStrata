#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

std::vector<float> cpu_ref(const std::vector<float>& dwf, const std::vector<float>& x, int m, int n, int kk) {
    std::vector<float> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = float(_Float16(x[i]));
    std::vector<float> ref(size_t(m) * size_t(n));
    for (int r = 0; r < m; ++r) {
        const float* xr = xh.data() + size_t(r) * size_t(kk);
        for (int o = 0; o < n; ++o) {
            const float* wo = dwf.data() + size_t(o) * size_t(kk);
            double sum = 0.0;
            for (int i = 0; i < kk; ++i) sum += double(wo[i]) * double(xr[i]);
            ref[size_t(r) * size_t(n) + size_t(o)] = float(sum);
        }
    }
    return ref;
}

int check_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                   double min_cos = 0.998, double max_rel_l2 = 0.025) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = double(ref[i]);
        const double d = gv - rv;
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const bool ok = (non_finite == 0) && (cos_sim > min_cos) && (rel_l2 < max_rel_l2);
    std::printf("%s %s: non_finite=%zu cos=%.6f rel_l2=%.3f%% max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, cos_sim, rel_l2 * 100.0, max_abs);
    return ok ? 0 : 1;
}

int check_bit_exact(const std::vector<float>& got, const std::vector<float>& want, const char* label) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), want.size());
        return 1;
    }
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) ++diff;
    }
    std::printf("%s %s: %zu bit diffs\n", diff == 0 ? "PASS" : "FAIL", label, diff);
    return diff == 0 ? 0 : 1;
}

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t diffs = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

struct QuantMatrix {
    int type = 0;
    int nr = 0, nc = 0;
    std::vector<uint8_t> packed;
    std::vector<float> dwf;
};

QuantMatrix make_quant_matrix(int type, int nr, int nc, std::vector<float> wf) {
    auto gt = ggml_type(type);
    ggml_quantize_init(gt);
    const size_t wb = k::native_mmvq_weight_bytes(type, nc, nr);
    std::vector<uint8_t> packed(wb);
    std::vector<float> imp(size_t(nc), 1.0f);
    ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, nr, nc, imp.data());
    std::vector<float> dwf(wf.size());
    ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), int64_t(dwf.size()));
    return {type, nr, nc, std::move(packed), std::move(dwf)};
}

std::vector<float> run_mmq(p::Mmq& mmq, const QuantMatrix& qm, const std::vector<float>& x, int m,
                           int mode, bool force, g::Stream stream,
                           int min_n = 1, int min_k = 512, int max_k = 0) {
    Buffer dw(qm.packed.size());
    dw.put(qm.packed.data(), qm.packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(m, qm.nc));
    Buffer out(size_t(m) * size_t(qm.nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, qm.type, qm.nc, qm.nc, m, stream);
    p::metal_detail::set_dense_i8_mode(mode, force, min_n, min_k, max_k);
    mmq.mul(dw.ptr, qm.type, qm.nr, qm.nc, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), qm.nr, stream);
    ck(g::stream_synchronize(stream));
    return out.read(size_t(m) * size_t(qm.nr));
}

}  // namespace

int main() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    g::metal::set_optimize(true);
    p::metal_detail::allow_mm_rows(true);
    if (!p::metal_detail::mm_rows(512)) {
        std::printf("SKIP poly_int8_prefill_parity: Metal 4 matmul2d unavailable on this device\n");
        g::stream_destroy(stream);
        return 0;
    }

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a10 = std::string_view(prop.gcnArchName) == "apple10";
    std::printf("Device: %s (gcnArchName=%s, is_apple10=%d)\n", prop.name, prop.gcnArchName, is_a10 ? 1 : 0);

    p::Mmq mmq;
    const std::vector<int> key_types = {8, 12, 13, 14, 23, 18, 21, 2, 20};  // Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, Q4_0, IQ4_NL

    // 1. Core shapes across ALL 9 key formats in both k256 and row modes (force=true, min_n=1, min_k=512).
    struct Shape { int m, n, k; const char* tag; };
    const std::vector<Shape> core_shapes = {
        {128, 260, 512,  "128x260x512(qwen4-tail)"},
        {129, 513, 1024, "129x513x1024(unaligned-MN)"},
        {128, 64,  4608, "128x64x4608(2pass-K>4096)"},
    };
    for (const auto& sh : core_shapes) {
        const auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x1000ULL + uint64_t(sh.m) * 31 + uint64_t(sh.k));
        const auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x2000ULL + uint64_t(sh.n) * 17 + uint64_t(sh.k));
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(sh.m, sh.k));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, sh.k, sh.k, sh.m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : key_types) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(sh.m) * size_t(sh.n) * sizeof(float));

            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, /*force_non_a10=*/true, /*min_n=*/1, /*min_k=*/512, /*max_k=*/0);
                mmq.mul(dw.ptr, type, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, out.as(), sh.n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                bad += check_accuracy(out.read(size_t(sh.m) * size_t(sh.n)), ref, label);
            }
        }
    }

    // 1b. Odd ngrp (K=768 -> ngrp=3; N*ngrp=1539 odd, M*ngrp=387 odd) exercises half-simdgroup
    //     early-return in poly_dq_i8_k256 and poly_half_to_i8_k256.
    {
        const int m = 129, n = 513, kk = 768;
        const auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0x1768ULL);
        const auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x2768ULL);
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(m) * size_t(n) * sizeof(float));
            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s 129x513x768(odd-ngrp)",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)));
                bad += check_accuracy(out.read(size_t(m) * size_t(n)), ref, label);
            }
        }
    }

    // 1c. Remaining GGML-quantizable formats instantiated in mm.metal (128x128x512).
    {
        const int m = 128, n = 128, kk = 512;
        const auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0x1999ULL);
        const auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x2999ULL);
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));

        const std::vector<int> extra_types = {3, 6, 7, 10, 11, 16, 17, 19, 22, 29, 39, 42};
        for (int type : extra_types) {
            if (!p::Mmq::fits(type, n, kk)) continue;
            auto gt = ggml_type(type);
            const auto* traits = ggml_get_type_traits(gt);
            if (!traits || !traits->to_float) continue;
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(m) * size_t(n) * sizeof(float));
            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s 128x128x512(extra-fmt)",
                              mode == 1 ? "k256" : "row", ggml_type_name(gt));
                bad += check_accuracy(out.read(size_t(m) * size_t(n)), ref, label);
            }
        }
    }

    // 2. Large tile selectors:
    //    - 256x1024x1024 -> k256_32_128 and row_64_64_4 (nr <= 1024)
    //    - 256x2048x2048 -> k256_32_128 and row_128_64_4 (nr > 1024, total >= 256)
    //    - 256x2052x512  -> k256_64_64  and row_128_64_4 (nr > 2048, non-aligned tail)
    const std::vector<Shape> wide_shapes = {
        {256, 1024, 1024, "256x1024x1024(32_128/64_64)"},
        {256, 2048, 2048, "256x2048x2048(32_128/128_64)"},
        {256, 2052, 512,  "256x2052x512(64_64/128_64)"},
    };
    for (const auto& sh : wide_shapes) {
        const auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x3000ULL + uint64_t(sh.n));
        const auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x4000ULL + uint64_t(sh.n));
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(sh.m, sh.k));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, sh.k, sh.k, sh.m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : {8, 12, 14, 23}) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(sh.m) * size_t(sh.n) * sizeof(float));

            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, out.as(), sh.n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                bad += check_accuracy(out.read(size_t(sh.m) * size_t(sh.n)), ref, label);
            }
        }
    }

    // 3. Fallback shapes: total < kDqRows (M=64), K < 512 (K=256), and K % 256 != 0 (K=576 for k256).
    {
        struct FallbackCase { int m, n, k; bool k256_falls_back; bool row_falls_back; const char* tag; };
        const std::vector<FallbackCase> fb_cases = {
            {64,  256, 512, true, true,  "fallback M=64<128"},
            {128, 256, 256, true, true,  "fallback K=256<512"},
            {128, 256, 576, true, false, "fallback K=576(non-256-mult)"},
        };
        for (const auto& fc : fb_cases) {
            const int type = 8;  // Q8_0 (block size 32 -> fits K=576)
            const auto x = rand_values(size_t(fc.m) * size_t(fc.k), 0.7f, 0x5000ULL + uint64_t(fc.m + fc.k));
            const auto wf = rand_values(size_t(fc.n) * size_t(fc.k), 0.5f, 0x6000ULL + uint64_t(fc.m + fc.k));
            auto qm = make_quant_matrix(type, fc.n, fc.k, wf);
            auto y_off = run_mmq(mmq, qm, x, fc.m, 0, false, stream, 1, 512, 0);
            auto y_k256 = run_mmq(mmq, qm, x, fc.m, 1, true, stream, 1, 512, 0);
            auto y_row = run_mmq(mmq, qm, x, fc.m, 2, true, stream, 1, 512, 0);

            char lbl[128];
            if (fc.k256_falls_back) {
                std::snprintf(lbl, sizeof(lbl), "k256 %s bit-exact OFF", fc.tag);
                bad += check_bit_exact(y_k256, y_off, lbl);
            }
            if (fc.row_falls_back) {
                std::snprintf(lbl, sizeof(lbl), "row %s bit-exact OFF", fc.tag);
                bad += check_bit_exact(y_row, y_off, lbl);
            } else {
                auto ref = cpu_ref(qm.dwf, x, fc.m, fc.n, fc.k);
                std::snprintf(lbl, sizeof(lbl), "row %s accuracy", fc.tag);
                bad += check_accuracy(y_row, ref, lbl);
            }
        }
    }

    // 3b. row-mode int32 overflow guard regression: K=133184 (133184 * 127 * 127 > INT32_MAX)
    //     must fall back bit-exact to OFF instead of saturating/wrapping int32_t accumulator.
    {
        const int m = 128, n = 64, kk = 133184;
        std::vector<float> wf(size_t(n) * size_t(kk), 1.0f);
        std::vector<float> x(size_t(m) * size_t(kk), 1.0f);
        auto qm = make_quant_matrix(8, n, kk, std::move(wf));
        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, 1, 512, 0);
        auto y_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1, 512, 0);
        bad += check_bit_exact(y_row, y_off, "row K=133184 int32-overflow-guard bit-exact OFF");
        size_t wrong_val = 0;
        for (float v : y_row) {
            if (!std::isfinite(v) || std::abs(v - float(kk)) > 1.0f) ++wrong_val;
        }
        std::printf("%s row K=133184 exact-value check (~%d.0): %zu bad elements\n",
                    wrong_val == 0 ? "PASS" : "FAIL", kk, wrong_val);
        if (wrong_val != 0) ++bad;
    }

    // 4. All-zero weight rows and all-zero activation rows (both 1-pass K=512 and 2-pass K=4608)
    //    must produce exact 0.0f with ZERO NaN/Inf.
    for (const auto& sh : std::vector<Shape>{{128, 260, 512, "zero-rows-1pass"}, {128, 64, 4608, "zero-rows-2pass"}}) {
        auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x7000ULL + uint64_t(sh.k));
        auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x8000ULL + uint64_t(sh.k));
        const std::vector<int> zero_x_rows = {0, 31, sh.m - 1};
        const std::vector<int> zero_w_rows = {0, 17, sh.n - 1};
        for (int r : zero_x_rows) std::fill(x.begin() + size_t(r) * sh.k, x.begin() + size_t(r + 1) * sh.k, 0.0f);
        for (int o : zero_w_rows) std::fill(wf.begin() + size_t(o) * sh.k, wf.begin() + size_t(o + 1) * sh.k, 0.0f);

        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            for (int mode : {1, 2}) {
                auto got = run_mmq(mmq, qm, x, sh.m, mode, true, stream, 1, 512, 0);
                size_t zero_err = 0, nf = 0;
                for (int r = 0; r < sh.m; ++r) {
                    const bool zx = (r == 0 || r == 31 || r == sh.m - 1);
                    for (int o = 0; o < sh.n; ++o) {
                        const bool zw = (o == 0 || o == 17 || o == sh.n - 1);
                        const float v = got[size_t(r) * size_t(sh.n) + size_t(o)];
                        if (!std::isfinite(v)) ++nf;
                        if ((zx || zw) && v != 0.0f) ++zero_err;
                    }
                }
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                if (nf != 0 || zero_err != 0) {
                    std::printf("FAIL %s: non_finite=%zu non_zero_on_zero_rows=%zu\n", lbl, nf, zero_err);
                    ++bad;
                } else {
                    bad += check_accuracy(got, ref, lbl);
                }
            }
        }
    }

    // 4b. Non-finite activation sanitization: NaN / +Inf / -Inf in half X must never poison output.
    {
        const int m = 128, n = 128, kk = 512;
        auto x = rand_values(size_t(m) * size_t(kk), 0.5f, 0x9100ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x9200ULL);
        auto qm = make_quant_matrix(8, n, kk, wf);
        std::vector<_Float16> xh(size_t(m) * size_t(kk));
        for (size_t i = 0; i < x.size(); ++i) xh[i] = _Float16(x[i]);
        xh[0] = _Float16(std::numeric_limits<float>::quiet_NaN());
        xh[37 * size_t(kk) + 257] = _Float16(std::numeric_limits<float>::infinity());
        xh[127 * size_t(kk) + 511] = _Float16(-std::numeric_limits<float>::infinity());
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer qx(xh.size() * sizeof(_Float16));
        qx.put(xh.data(), xh.size() * sizeof(_Float16));
        Buffer out(size_t(m) * size_t(n) * sizeof(float));
        for (int mode : {1, 2}) {
            p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
            mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
            ck(g::stream_synchronize(stream));
            auto got = out.read(size_t(m) * size_t(n));
            size_t nf = 0;
            for (float v : got) if (!std::isfinite(v)) ++nf;
            std::printf("%s %s non-finite X sanitization: non_finite=%zu\n",
                        nf == 0 ? "PASS" : "FAIL", mode == 1 ? "k256" : "row", nf);
            if (nf != 0) ++bad;
        }
    }

    // 5. Channel outlier test: inject a 25.0f spike in 2 channels of X while other channels are ~0.5f
    //    (uniform [-1, 1] -> E[|x|]=0.5f, K=2048). k256 must isolate the outlier block and preserve
    //    cos_sim > 0.998 and rel_l2 < 2.5%, while strictly outperforming full-row INT8 quantization.
    {
        const int m = 128, n = 256, kk = 2048;
        std::vector<float> x(size_t(m) * size_t(kk));
        uint64_t st = 0xA100ULL;
        for (size_t i = 0; i < x.size(); ++i) {
            const float u = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            x[i] = 2.0f * u - 1.0f;  // E[|x|] = 0.5f
        }
        for (int r = 0; r < m; ++r) {
            x[size_t(r) * size_t(kk) + 37]  = (r & 1) ? 25.0f : -25.0f;
            x[size_t(r) * size_t(kk) + 199] = (r & 2) ? -25.0f : 25.0f;
        }
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xA200ULL);
        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            auto got_k256 = run_mmq(mmq, qm, x, m, 1, true, stream, 1, 512, 0);
            auto got_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1, 512, 0);
            auto rel_l2_of = [&](const std::vector<float>& g) {
                double nd = 0.0, nr = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double d = double(g[i]) - double(ref[i]);
                    nd += d * d;
                    nr += double(ref[i]) * double(ref[i]);
                }
                return std::sqrt(nd / nr);
            };
            const double l2_k256 = rel_l2_of(got_k256);
            const double l2_row = rel_l2_of(got_row);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "k256 outlier-25.0 %s 128x256x2048 (vs row rel_l2=%.3f%%)",
                          ggml_type_name(ggml_type(type)), l2_row * 100.0);
            bad += check_accuracy(got_k256, ref, lbl, 0.998, 0.025);
            if (!(l2_k256 < 0.5 * l2_row)) {
                std::printf("FAIL %s: expected k256 (%.3f%%) < 0.5 * row (%.3f%%)\n",
                            lbl, l2_k256 * 100.0, l2_row * 100.0);
                ++bad;
            }
        }
    }

    // 6. OFF mode bit-exact parity, Generational Gate (Apple10 vs non-Apple10),
    //    and default (min_n=1024, min_k=1024, max_k=0) shape gate + max_k override.
    {
        const int m = 128, n = 1024, kk = 1024, type = 12;  // Q4_K, meets default min_n=1024 & min_k=1024
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xB100ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xB200ULL);
        auto qm = make_quant_matrix(type, n, kk, wf);
        auto ref = cpu_ref(qm.dwf, x, m, n, kk);

        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, -1, -1, -1);
        auto y_off_force = run_mmq(mmq, qm, x, m, 0, true, stream, -1, -1, -1);
        bad += check_bit_exact(y_off_force, y_off, "mode=0(OFF) bit-exact baseline");
        bad += check_accuracy(y_off, ref, "FP16 OFF baseline sanity", 0.9999, 0.005);

        auto y_k256_noforce = run_mmq(mmq, qm, x, m, 1, false, stream, -1, -1, -1);
        auto y_row_noforce = run_mmq(mmq, qm, x, m, 2, false, stream, -1, -1, -1);
        if (!is_a10) {
            bad += check_bit_exact(y_k256_noforce, y_off, "generational-gate non-A10 k256 bit-exact FP16");
            bad += check_bit_exact(y_row_noforce, y_off, "generational-gate non-A10 row bit-exact FP16");
        } else {
            auto y_k256_force = run_mmq(mmq, qm, x, m, 1, true, stream, -1, -1, -1);
            auto y_row_force = run_mmq(mmq, qm, x, m, 2, true, stream, -1, -1, -1);
            bad += check_bit_exact(y_k256_noforce, y_k256_force, "generational-gate A10 k256 active");
            bad += check_bit_exact(y_row_noforce, y_row_force, "generational-gate A10 row active");
            const size_t diffs = count_bit_diffs(y_off, y_k256_noforce);
            const bool active_ok = diffs > 0;
            std::printf("%s generational-gate A10 k256 distinct from FP16 (%zu/%zu elements differ)\n",
                        active_ok ? "PASS" : "FAIL", diffs, y_off.size());
            if (!active_ok) ++bad;
        }
    }

    // 6b. Default shape gates (min_n=1024, min_k=1024) + max_k override verification:
    //     N=260, K=8192 (hc_down_inject) and N=2048, K=512 (ffn_down_shexp) must fall back bit-exact to FP16.
    if (!std::getenv("STRATA_METAL_DENSE_I8_MIN_N") &&
        !std::getenv("STRATA_METAL_DENSE_I8_MIN_K") &&
        !std::getenv("STRATA_METAL_DENSE_I8_MAX_K")) {
        for (const auto& sh : std::vector<Shape>{{128, 260, 8192, "default-gate N=260<1024,K=8192"},
                                                 {128, 2048, 512, "default-gate N=2048,K=512<1024"}}) {
            auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0xB300ULL + uint64_t(sh.n));
            auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0xB400ULL + uint64_t(sh.n));
            auto qm = make_quant_matrix(12, sh.n, sh.k, std::move(wf));
            auto y_off = run_mmq(mmq, qm, x, sh.m, 0, false, stream, -1, -1, -1);
            auto y_k256 = run_mmq(mmq, qm, x, sh.m, 1, true, stream, -1, -1, -1);
            auto y_row = run_mmq(mmq, qm, x, sh.m, 2, true, stream, -1, -1, -1);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "k256 %s bit-exact OFF", sh.tag);
            bad += check_bit_exact(y_k256, y_off, lbl);
            std::snprintf(lbl, sizeof(lbl), "row %s bit-exact OFF", sh.tag);
            bad += check_bit_exact(y_row, y_off, lbl);
        }
    }
    {
        // max_k gate: K=2048 > max_k=1024 must fall back bit-exact to FP16.
        const int m = 128, n = 1024, kk = 2048;
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xB500ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xB600ULL);
        auto qm = make_quant_matrix(12, n, kk, std::move(wf));
        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, 1024, 1024, 1024);
        auto y_k256 = run_mmq(mmq, qm, x, m, 1, true, stream, 1024, 1024, 1024);
        auto y_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1024, 1024, 1024);
        bad += check_bit_exact(y_k256, y_off, "k256 max_k=1024 gate (K=2048) bit-exact OFF");
        bad += check_bit_exact(y_row, y_off, "row max_k=1024 gate (K=2048) bit-exact OFF");
    }

    // 7. Real Metal ICB (>=4 dispatches: 2 consecutive Mmq::mul = 6 dispatches) + DqStore growth
    //    + consecutive no-sync stream dq_store WAR barrier under both k256 and row.
    for (int mode : {1, 2}) {
        const int m1a = 128, n1a = 260, k1a = 512;
        const int m1b = 132, n1b = 292, k1b = 512;
        const int m2  = 256, n2  = 2048, k2 = 1024;
        auto qm1a = make_quant_matrix(12, n1a, k1a, rand_values(size_t(n1a) * size_t(k1a), 0.5f, 0xC100ULL + uint64_t(mode)));
        auto qm1b = make_quant_matrix(8,  n1b, k1b, rand_values(size_t(n1b) * size_t(k1b), 0.45f, 0xC150ULL + uint64_t(mode)));
        auto qm2  = make_quant_matrix(12, n2,  k2,  rand_values(size_t(n2)  * size_t(k2),  0.5f, 0xC200ULL + uint64_t(mode)));
        auto x1a  = rand_values(size_t(m1a) * size_t(k1a), 0.7f, 0xC300ULL + uint64_t(mode));
        auto x1b  = rand_values(size_t(m1b) * size_t(k1b), 0.65f, 0xC350ULL + uint64_t(mode));
        auto x2   = rand_values(size_t(m2)  * size_t(k2),  0.7f, 0xC400ULL + uint64_t(mode));
        auto ref1a = cpu_ref(qm1a.dwf, x1a, m1a, n1a, k1a);
        auto ref1b = cpu_ref(qm1b.dwf, x1b, m1b, n1b, k1b);

        Buffer dw1a(qm1a.packed.size()), dw1b(qm1b.packed.size()), dw2(qm2.packed.size());
        dw1a.put(qm1a.packed.data(), qm1a.packed.size());
        dw1b.put(qm1b.packed.data(), qm1b.packed.size());
        dw2.put(qm2.packed.data(), qm2.packed.size());
        Buffer dx1a(x1a), dx1b(x1b), dx2(x2);
        Buffer qx1a(p::Mmq::q8_bytes(m1a, k1a)), qx1b(p::Mmq::q8_bytes(m1b, k1b)), qx2(p::Mmq::q8_bytes(m2, k2));
        Buffer y1a(size_t(m1a) * size_t(n1a) * sizeof(float));
        Buffer y1b(size_t(m1b) * size_t(n1b) * sizeof(float));
        Buffer y2(size_t(m2) * size_t(n2) * sizeof(float));
        p::Mmq::quantize(dx1a.as(), nullptr, qx1a.ptr, 12, k1a, k1a, m1a, stream);
        p::Mmq::quantize(dx1b.as(), nullptr, qx1b.ptr, 8,  k1b, k1b, m1b, stream);
        p::Mmq::quantize(dx2.as(),  nullptr, qx2.ptr,  12, k2,  k2,  m2,  stream);
        ck(g::stream_synchronize(stream));

        p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);

        // Single-call references (synchronized between calls).
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        ck(g::stream_synchronize(stream));
        auto solo_a = y1a.read(size_t(m1a) * size_t(n1a));

        mmq.mul(dw1b.ptr, 8, n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        ck(g::stream_synchronize(stream));
        auto solo_b = y1b.read(size_t(m1b) * size_t(n1b));

        // Direct stream back-to-back without intervening stream_synchronize (dq_store WAR barrier check).
        std::vector<float> za(size_t(m1a) * size_t(n1a), 0.0f), zb(size_t(m1b) * size_t(n1b), 0.0f);
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        mmq.mul(dw1b.ptr, 8,  n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        ck(g::stream_synchronize(stream));
        auto stream_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto stream_b = y1b.read(size_t(m1b) * size_t(n1b));

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "%s no-sync WAR stream call-A bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(stream_a, solo_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s no-sync WAR stream call-B bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(stream_b, solo_b, lbl);

        // Capture 2 consecutive Mmq::mul calls (6 dispatches >= 4 -> real Metal ICB + WAR inside ICB).
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        ck(g::begin_capture(stream));
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        mmq.mul(dw1b.ptr, 8,  n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        g::Graph gr = nullptr;
        ck(g::end_capture(stream, &gr));
        g::GraphExec ex = nullptr;
        ck(g::graph_instantiate(&ex, gr));
        g::graph_destroy(gr);
        ck(g::graph_launch(ex, stream));
        ck(g::stream_synchronize(stream));
        auto first_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto first_b = y1b.read(size_t(m1b) * size_t(n1b));

        // Grow dq_store via larger call, then zero y1a/y1b and relaunch captured ICB GraphExec.
        mmq.mul(dw2.ptr, 12, n2, k2, 0, 1, qx2.ptr, nullptr, nullptr, m2, m2, y2.as(), n2, stream);
        ck(g::stream_synchronize(stream));
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        ck(g::graph_launch(ex, stream));
        ck(g::stream_synchronize(stream));
        ck(g::graph_exec_destroy(ex));
        auto second_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto second_b = y1b.read(size_t(m1b) * size_t(n1b));

        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op) first call-A vs solo", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(first_a, solo_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op) first call-B vs solo", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(first_b, solo_b, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore relaunch call-A bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(second_a, first_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore relaunch call-B bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(second_b, first_b, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore call-A accuracy", mode == 1 ? "k256" : "row");
        bad += check_accuracy(second_a, ref1a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore call-B accuracy", mode == 1 ? "k256" : "row");
        bad += check_accuracy(second_b, ref1b, lbl);
    }

    p::metal_detail::set_dense_i8_mode(-1, false, -1, -1, -1);
    g::stream_destroy(stream);
    std::printf(bad ? "FAILED (%d failures)\n" : "ALL PASSED\n", bad);
    return bad ? 1 : 0;
}
