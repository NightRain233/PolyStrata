// src/poly/cpu_x4_test.cpp - the four-row dot products cpu_experts() takes (cpu_dot_x4), and the several-activation-rows
// ones (cpu_dot_rows()), give, bit for bit, the one-row products they stand in for: random weight rows with real
// scales against activation rows quantized by the layer's own quantizer, several row lengths.  Exit 0 = pass (a type this
// CPU has no such kernel for is skipped), 1 = a value differs, a four-row kernel has a type this test does not know
// how to fill, or the IQ2_XS several-rows dispatch is missing on an AVX2 CPU.
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;

namespace {

// a finite half in +/- [2^-7, 2): a block scale
uint16_t scale_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
}

// Random bytes, then each block's scale fields made finite: where they sit in each type's block.
bool fill(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (auto& b : w) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* b = w.data() + (size_t) i * ti->bytes;
        auto put = [&](size_t at) { const uint16_t h = scale_half(rng); std::memcpy(b + at, &h, 2); };
        switch (t) {
            case Q::Type::Q4_0: case Q::Type::Q8_0: case Q::Type::IQ4_XS: case Q::Type::IQ3_XXS:
            case Q::Type::IQ3_S: case Q::Type::IQ2_XXS: case Q::Type::IQ2_XS: case Q::Type::IQ2_S: put(0); break;
            case Q::Type::Q4_K: case Q::Type::Q5_K: put(0); put(2); break;
            case Q::Type::Q6_K: put(208); break;
            case Q::Type::MXFP4: b[0] = (uint8_t) (118 + rng() % 18); break;
            case Q::Type::NVFP4: break;   // any UE4M3 scale byte decodes to a finite value (0x7F and bit 7 included)
            default: return false;
        }
    }
    return true;
}

struct CpuIq8OverrideGuard {
    explicit CpuIq8OverrideGuard(int mode) noexcept { strata::poly::cpu_iq8_override(mode); }
    ~CpuIq8OverrideGuard() noexcept { strata::poly::cpu_iq8_override(-1); }
    CpuIq8OverrideGuard(const CpuIq8OverrideGuard&) = delete;
    CpuIq8OverrideGuard& operator=(const CpuIq8OverrideGuard&) = delete;
};

// Build 4 synthetic experts and 4 rows with m=4,3,2,1 runs (Row 0: e0..e3; Row 1: e0..e2; Row 2: e0..e1; Row 3: e0),
// then run cpu_experts() once on the 4-row batch and once per row solo.
bool run_e2e_batch_vs_solo(strata::poly::Workers& workers, Q::Type t, std::vector<float>& out_batch,
                           std::vector<float>& out_solo_all) {
    const int n_embd = 512, n_ff = 256, n_rows = 4, n_exp = 4;
    const Q::TypeInfo* ti = Q::type_info((int) t);
    const size_t gu_row = Q::row_bytes((int) t, n_embd);
    const size_t d_row = Q::row_bytes((int) t, n_ff);
    const size_t gu_bytes = (size_t) n_ff * gu_row;
    const size_t d_bytes = (size_t) n_embd * d_row;
    std::mt19937 rng(0xC0DEu + (uint32_t) t);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<uint8_t> wg((size_t) n_exp * gu_bytes), wu((size_t) n_exp * gu_bytes), wd((size_t) n_exp * d_bytes);
    if (!fill(t, wg, n_exp * n_ff * (n_embd / ti->blck), rng) ||
        !fill(t, wu, n_exp * n_ff * (n_embd / ti->blck), rng) ||
        !fill(t, wd, n_exp * n_embd * (n_ff / ti->blck), rng)) {
        return false;
    }
    std::vector<float> x((size_t) n_rows * n_embd);
    for (float& v : x) v = nd(rng);

    std::vector<strata::poly::CpuExpert> batch;
    const float wts[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    for (int r = 0; r < n_rows; ++r) {
        for (int e = 0; e < n_exp - r; ++e) {
            strata::poly::CpuExpert ce{};
            ce.gate = wg.data() + (size_t) e * gu_bytes;
            ce.up = wu.data() + (size_t) e * gu_bytes;
            ce.down = wd.data() + (size_t) e * d_bytes;
            ce.weight = wts[e];
            ce.row = r;
            batch.push_back(ce);
        }
    }
    out_batch.assign((size_t) n_rows * n_embd, 0.f);
    strata::poly::cpu_experts(workers, batch.data(), (int) batch.size(), n_rows, (int) t, (int) t, (int) t,
                              n_embd, n_ff, x.data(), 10.f, false, out_batch.data());

    out_solo_all.assign((size_t) n_rows * n_embd, 0.f);
    for (int r = 0; r < n_rows; ++r) {
        std::vector<strata::poly::CpuExpert> solo;
        for (const auto& ce : batch) {
            if (ce.row == r) {
                auto c = ce;
                c.row = 0;
                solo.push_back(c);
            }
        }
        strata::poly::cpu_experts(workers, solo.data(), (int) solo.size(), 1, (int) t, (int) t, (int) t,
                                  n_embd, n_ff, x.data() + (size_t) r * n_embd, 10.f, false,
                                  out_solo_all.data() + (size_t) r * n_embd);
    }
    return true;
}

}  // namespace

int main() {
    const Q::Type types[] = {Q::Type::Q4_0, Q::Type::Q8_0, Q::Type::MXFP4, Q::Type::Q4_K, Q::Type::Q5_K,
                             Q::Type::Q6_K, Q::Type::IQ4_XS, Q::Type::IQ3_XXS, Q::Type::IQ2_XXS, Q::Type::IQ2_XS,
                             Q::Type::IQ4_NL, Q::Type::Q3_K, Q::Type::Q2_K, Q::Type::IQ2_S, Q::Type::IQ3_S,
                             Q::Type::NVFP4};
    int failed = 0, checked = 0;
    for (const Q::Type t : types) {
        const strata::poly::CpuDotX4 k = strata::poly::cpu_dot_x4((int) t);
        const Q::TypeInfo* ti = Q::type_info((int) t);
        if (k.four == nullptr) {
            std::printf("cpu_x4_test: %-8s one row at a time\n", ti->name);
            continue;
        }
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::mt19937 rng(0x5eedu + (uint32_t) t);
        std::normal_distribution<float> nd(0.f, 1.f);
        int differ = 0, values = 0;
        for (const int n : {256, 512, 1024, 2048, 2304, 4096}) {
            const int blocks = n / ti->blck;
            const size_t row = Q::row_bytes((int) t, n);
            std::vector<uint8_t> w(4 * row), a(Q::row_bytes((int) ti->act, n));
            std::vector<float> x((size_t) n);
            for (int trial = 0; trial < 64; ++trial) {
                if (!fill(t, w, 4 * blocks, rng)) {
                    std::printf("cpu_x4_test: %s has a four-row kernel; fill() does not know its blocks\n", ti->name);
                    return 1;
                }
                for (auto& v : x) v = nd(rng) * (trial % 4 == 0 ? 8.f : 1.f);
                act->fn(x.data(), a.data(), n);
                float four[4], one[4];
                k.four(n, four, w.data(), row, a.data());
                for (int r = 0; r < 4; ++r) k.one(n, one + r, w.data() + (size_t) r * row, a.data());
                for (int r = 0; r < 4; ++r, ++values) differ += std::memcmp(four + r, one + r, sizeof(float)) != 0;
            }
        }
        ++checked;
        failed += differ != 0;
        std::printf("cpu_x4_test: %-8s four rows a call: %d of %d values differ from the one-row kernel\n", ti->name,
                    differ, values);
    }
    std::printf("cpu_x4_test: %d types with a four-row kernel, %s\n", checked, failed ? "FAIL" : "PASS");
    // one weight row against 1 to 8 activation rows at once, where the layer has a several-rows kernel
    int rows_checked = 0, rows_failed = 0;
    for (const Q::Type t : types) {
        const Q::TypeInfo* ti = Q::type_info((int) t);
        const Q::DotRowsFn rows = strata::poly::cpu_dot_rows(t, Q::default_arith());
        const Q::DotKernel* one = Q::dot_kernel(t, Q::default_arith());
        if (t == Q::Type::IQ2_XS && Q::isa_ok(Q::Isa::Avx2) && (rows == nullptr || one == nullptr)) {
            std::fprintf(stderr, "cpu_x4_test: iq2_xs AVX2 dot kernel missing: %s\n",
                         rows == nullptr ? "several activation rows" : "one activation row");
            return 1;
        }
        if (rows == nullptr || one == nullptr) continue;
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::mt19937 rng(0x7005u + (uint32_t) t);
        std::normal_distribution<float> nd(0.f, 1.f);
        int differ = 0, values = 0;
        bool known = true;
        for (const int n : {256, 512, 1024, 2048, 4096}) {
            const int blocks = n / ti->blck;
            const size_t arow = Q::row_bytes((int) ti->act, n);
            std::vector<uint8_t> w(Q::row_bytes((int) t, n)), a(8 * arow);
            std::vector<float> x((size_t) n);
            for (int trial = 0; trial < 32 && known; ++trial) {
                known = fill(t, w, blocks, rng);
                for (int k = 0; k < 8; ++k) {
                    for (auto& v : x) v = nd(rng) * (k % 4 == 0 ? 8.f : 1.f);
                    act->fn(x.data(), a.data() + (size_t) k * arow, n);
                }
                const void* ap[8];
                for (int k = 0; k < 8; ++k) ap[k] = a.data() + (size_t) k * arow;
                for (int m = 1; m <= 8; ++m) {
                    float s[8], o;
                    rows(n, m, s, w.data(), ap);
                    for (int k = 0; k < m; ++k, ++values) {
                        one->fn(n, &o, w.data(), ap[k]);
                        differ += std::memcmp(&o, s + k, sizeof(float)) != 0;
                    }
                }
            }
        }
        if (!known) {
            std::printf("cpu_x4_test: %-8s has a several-rows kernel; fill() does not know its blocks (not checked)\n",
                        ti->name);
            continue;
        }
        ++rows_checked;
        rows_failed += differ != 0;
        std::printf("cpu_x4_test: %-8s 1 to 8 activation rows a call: %d of %d values differ from the one-row kernel\n",
                    ti->name, differ, values);
    }
    std::printf("cpu_x4_test: %d types with a several-rows kernel, %s\n", rows_checked, rows_failed ? "FAIL" : "PASS");

    // End-to-end cpu_experts() multi-row bit-exactness (tests dot_rows + dot_x4 + multirow_down together).
    // Expert 0 used by all 4 rows (m=4), Expert 1 by 3 rows (m=3), Expert 2 by 2 rows (m=2), Expert 3 by 1 row (m=1).
    // Force cpu_iq8 OFF here so default-ON 8-row AVX2/AVX-512 reduction order does not break strict memcmp == 0.
    {
        CpuIq8OverrideGuard guard(0);
        strata::poly::Workers workers(2);
        int e2e_checked = 0, e2e_failed = 0;
        for (const Q::Type t : {Q::Type::IQ2_XXS, Q::Type::IQ2_XS, Q::Type::IQ2_S, Q::Type::IQ3_XXS, Q::Type::IQ3_S}) {
            const Q::TypeInfo* ti = Q::type_info((int) t);
            std::vector<float> out_batch, out_solo;
            run_e2e_batch_vs_solo(workers, t, out_batch, out_solo);
            int differ = 0;
            for (size_t i = 0; i < out_batch.size(); ++i)
                differ += std::memcmp(&out_batch[i], &out_solo[i], sizeof(float)) != 0;
            ++e2e_checked;
            e2e_failed += differ != 0;
            std::printf("cpu_x4_test: %-8s cpu_experts(rows=4, m=1..4) vs solo: %d of %zu floats differ\n", ti->name,
                        differ, out_batch.size());
        }
        failed += e2e_failed;
        std::printf("cpu_x4_test: %d types with cpu_experts bit-exact parity, %s\n", e2e_checked,
                    e2e_failed ? "FAIL" : "PASS");
    }

    // End-to-end cpu_experts() multi-row tolerance parity with 8-row cpu_iq8 enabled (different FP32 reduction order
    // than 1-row strata_quant).  Skipped on builds/CPUs without x86 AVX2 cpu_iq8 support.
    {
        CpuIq8OverrideGuard guard(1);
        strata::poly::Workers workers(2);
        int iq8_checked = 0, iq8_failed = 0;
        for (const Q::Type t : {Q::Type::IQ2_XXS, Q::Type::IQ2_XS, Q::Type::IQ2_S, Q::Type::IQ3_XXS, Q::Type::IQ3_S,
                                Q::Type::Q4_K, Q::Type::Q5_K, Q::Type::Q6_K, Q::Type::IQ4_XS}) {
            if (!strata::poly::cpu_iq8_supported((int) t)) continue;
            const Q::TypeInfo* ti = Q::type_info((int) t);
            std::vector<float> out_batch, out_solo;
            if (!run_e2e_batch_vs_solo(workers, t, out_batch, out_solo)) continue;
            int non_finite = 0;
            double max_abs = 0.0, sq_diff = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < out_batch.size(); ++i) {
                const float b = out_batch[i];
                const float s = out_solo[i];
                if (!std::isfinite(b) || !std::isfinite(s)) {
                    ++non_finite;
                    continue;
                }
                const double err = std::fabs((double) b - (double) s);
                max_abs = std::max(max_abs, err);
                sq_diff += err * err;
                sq_ref += (double) s * (double) s;
            }
            const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
            const double rms_ref = out_solo.empty() ? 0.0 : std::sqrt(sq_ref / (double) out_solo.size());
            const double max_over_rms = max_abs / std::max(1.0, rms_ref);
            const bool bad = (non_finite != 0) || (l2_rel > 1e-5) || (max_over_rms > 1e-4);
            ++iq8_checked;
            iq8_failed += bad;
            std::printf(
                "cpu_x4_test: %-8s cpu_experts(rows=4, m=1..4, cpu_iq8) vs solo: non_finite=%d max_over_rms=%.3e "
                "l2_rel=%.3e %s\n",
                ti->name, non_finite, max_over_rms, l2_rel, bad ? "FAIL" : "PASS");
        }
        failed += iq8_failed;
        if (iq8_checked > 0) {
            std::printf("cpu_x4_test: %d types with cpu_iq8 end-to-end parity, %s\n", iq8_checked,
                        iq8_failed ? "FAIL" : "PASS");
        } else {
            std::printf("cpu_x4_test: cpu_iq8 end-to-end parity skipped (not supported on this CPU/build)\n");
        }
    }
    return failed || rows_failed ? 1 : 0;
}
