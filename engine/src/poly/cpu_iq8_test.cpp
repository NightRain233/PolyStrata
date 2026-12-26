// src/poly/cpu_iq8_test.cpp - Parity and microbenchmark for 8-row AVX2 / AVX-VNNI / AVX-512 VNNI+VBMI CPU kernels.
//
// Verifies tight FP32 parity against the CPU experts' several-rows dot and the quant layer's single-row dot across
// m in {1, 2, 3, 4, 5, 7, 8, 9, 13, 16} for all 10 supported formats:
//   Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22),
//   IQ4_XS (23),
// bitwise parity between AVX2, active dispatch, and AVX-512 VNNI+VBMI (when available), plus end-to-end cpu_experts()
// parity for m = 8.
//
// Usage: poly_cpu_iq8_test [--bench]   (exit 0: pass; 77: no AVX2; 1: failure)
#include "cpu_experts.hpp"
#include "cpu_iq3_fast_avx512.hpp"
#include "cpu_iq_avx2_8row.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;

namespace {

uint16_t scale_half(std::mt19937& rng) {
    // Finite FP16 scale in +/- [2^-7, 2^-2]
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((8u + (rng() % 6u)) << 10) | (rng() & 0x3ffu));
}

void fill_iq_blocks(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (uint8_t& b : w) b = static_cast<uint8_t>(rng());
    const Q::TypeInfo* ti = Q::type_info(static_cast<int>(t));
    for (int i = 0; i < blocks; ++i) {
        uint8_t* ptr = w.data() + static_cast<size_t>(i) * ti->bytes;
        const uint16_t h = scale_half(rng);
        if (t == Q::Type::Q3_K) {
            std::memcpy(ptr + 108, &h, 2);  // block_q3_K stores fp16 d at offset 108
        } else if (t == Q::Type::Q4_K || t == Q::Type::Q5_K) {
            const uint16_t hmin = scale_half(rng);
            std::memcpy(ptr + 0, &h, 2);
            std::memcpy(ptr + 2, &hmin, 2);
        } else if (t == Q::Type::Q6_K) {
            std::memcpy(ptr + 208, &h, 2);  // block_q6_K stores fp16 d at offset 208
        } else {
            std::memcpy(ptr, &h, 2);  // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS store fp16 d at offset 0
        }
    }
}

const char* active_backend_name() noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
    if (P::cpu_iq8_has_avx512vnni()) return "avx512vnni_vbmi";
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    if (Q::isa_ok(Q::Isa::AvxVnni)) return "avxvnni";
#endif
    return "avx2";
#else
    return "none";
#endif
}

int test_iq3_fast_vbmi(P::Workers& workers) {
    int failures = 0;

    // 1. Env parser, default/override restoration, and STRATA_POLY_CPU_IQ8=0 interaction.
    {
        bool env_ok = true;
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("1");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("true");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("TRUE");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("on");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("On");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("yes");
        env_ok &= P::parse_cpu_iq3_fast_vbmi_env("YeS");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("0");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("off");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("false");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("no");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env(nullptr);
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("2");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("true1");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("yes ");
        env_ok &= !P::parse_cpu_iq3_fast_vbmi_env("garbage");

        const bool expected_env = P::parse_cpu_iq3_fast_vbmi_env(std::getenv("STRATA_POLY_CPU_IQ3_FAST_VBMI"));
        P::cpu_iq8_override(1);
        P::cpu_iq3_fast_vbmi_override(-1);
        bool ov_ok = (P::cpu_iq3_fast_vbmi_enabled() == expected_env);
        P::cpu_iq3_fast_vbmi_override(1);
        ov_ok &= P::cpu_iq3_fast_vbmi_enabled();
        P::cpu_iq3_fast_vbmi_override(0);
        ov_ok &= !P::cpu_iq3_fast_vbmi_enabled();
        // STRATA_POLY_CPU_IQ8=0 must disable fast VBMI even when FAST_VBMI override is 1.
        P::cpu_iq3_fast_vbmi_override(1);
        P::cpu_iq8_override(0);
        ov_ok &= !P::cpu_iq3_fast_vbmi_enabled();
        P::cpu_iq8_override(1);
        ov_ok &= P::cpu_iq3_fast_vbmi_enabled();
        P::cpu_iq3_fast_vbmi_override(-1);
        P::cpu_iq8_override(-1);

        const bool ok = env_ok && ov_ok;
        std::printf("cpu_iq3_fast_env: env_ok=%d ov_ok=%d  %s\n", env_ok ? 1 : 0, ov_ok ? 1 : 0, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    const bool avail = P::cpu_iq3_fast_vbmi_available();
    const bool expect_avail =
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
        Q::isa_ok(Q::Isa::Avx2) && Q::isa_ok(Q::Isa::Avx512Vbmi);
#else
        false;
#endif
    if (avail != expect_avail) {
        std::printf("cpu_iq3_fast_avail: got=%d expected=%d  FAIL\n", avail ? 1 : 0, expect_avail ? 1 : 0);
        ++failures;
    }
    if (avail) {
        const bool sup_ok = P::cpu_iq3_fast_vbmi_supported(18, 1) && !P::cpu_iq3_fast_vbmi_supported(18, 0) &&
                            !P::cpu_iq3_fast_vbmi_supported(21, 1) && P::cpu_iq3_fast_vbmi_supported(21, 2) &&
                            !P::cpu_iq3_fast_vbmi_supported(16, 8);
        if (!sup_ok) {
            std::printf("cpu_iq3_fast_supported: FAIL\n");
            ++failures;
        }
    } else if (P::cpu_iq3_fast_vbmi_supported(18, 4) || P::cpu_iq3_fast_vbmi_supported(21, 4)) {
        std::printf("cpu_iq3_fast_supported: expected false when unavailable  FAIL\n");
        ++failures;
    }

    auto fill_sentinel = [](std::vector<float>& buf, uint32_t bits) {
        float sv = 0.0f;
        std::memcpy(&sv, &bits, sizeof(float));
        std::fill(buf.begin(), buf.end(), sv);
    };
    auto is_sentinel = [](float v, uint32_t bits) noexcept {
        uint32_t got = 0;
        std::memcpy(&got, &v, sizeof(float));
        return got == bits;
    };
    constexpr uint32_t kSentinel = 0x7FC01234u;

    // 2. Fallback / invalid-arg safety (runs on BOTH AVX2 fallback and AVX-512 builds).
    {
        const int n = 512, blocks = n / QK_K, nr = 2, m = 10, stride = 12;
        const size_t rb18 = Q::row_bytes(18, n);
        const size_t rb21 = Q::row_bytes(21, n);
        std::vector<uint8_t> w(static_cast<size_t>(nr) * rb21, 0);
        std::vector<block_q8_K> q8(static_cast<size_t>(m * blocks));
        std::memset(q8.data(), 0, q8.size() * sizeof(block_q8_K));
        const void* ap_ok[10];
        const void* ap_null_tail[10];
        for (int k = 0; k < m; ++k) {
            ap_ok[k] = q8.data() + static_cast<size_t>(k * blocks);
            ap_null_tail[k] = (k == 9) ? nullptr : ap_ok[k];
        }
        std::vector<float> out(static_cast<size_t>(nr * stride));
        fill_sentinel(out, kSentinel);

        P::cpu_iq3_fast_vbmi_override(1);
        for (const int tid : {18, 21}) {
            const size_t rb = (tid == 18) ? rb18 : rb21;
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, m, nullptr, stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, m, out.data(), stride, nullptr, rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, m, out.data(), stride, w.data(), rb, nullptr);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, m, out.data(), stride, w.data(), rb, ap_null_tail);
            P::cpu_iq3_fast_vbmi_rows(tid, n, 0, m, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, -1, m, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, 0, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, -1, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, 0, nr, m, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, -256, nr, m, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, 128, nr, m, out.data(), stride, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, 4, out.data(), 3, w.data(), rb, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, 4, out.data(), -1, w.data(), rb, ap_ok);
            // Nonzero truncated row_bytes with nr > 1 must be rejected without touching out.
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, 4, out.data(), stride, w.data(), rb - 1, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(tid, n, nr, 4, out.data(), stride, w.data(), 1, ap_ok);
        }
        P::cpu_iq3_fast_vbmi_rows(16, n, nr, 4, out.data(), stride, w.data(), Q::row_bytes(16, n), ap_ok);
        if (!avail) {
            // Under STRATA_FORCE_ISA=avx2 or non-AVX-512 build, direct call must remain a safe no-op.
            P::cpu_iq3_fast_vbmi_rows(18, n, nr, 4, out.data(), stride, w.data(), rb18, ap_ok);
            P::cpu_iq3_fast_vbmi_rows(21, n, nr, 4, out.data(), stride, w.data(), rb21, ap_ok);
        }
        P::cpu_iq3_fast_vbmi_override(-1);

        size_t touched = 0;
        for (float v : out) {
            if (!is_sentinel(v, kSentinel)) ++touched;
        }
        std::printf("cpu_iq3_fast_guards: avail=%d touched=%zu  %s\n", avail ? 1 : 0, touched,
                    touched == 0 ? "ok" : "FAIL");
        if (touched != 0) ++failures;
    }

    // 3. Fallback end-to-end check (and exact E2E parity when AVX-512 is available).
    {
        int e2e_fails = 0;
        const int env_min_m = [] {
            const char* v = std::getenv("STRATA_POLY_CPU_IQ8_MIN_M");
            if (v && *v) {
                const int parsed = std::atoi(v);
                if (parsed >= 1 && parsed <= 16) return parsed;
            }
            return 0;
        }();
        auto iq8_active_for = [&](int tid, int rows) noexcept {
            const Q::DotRowsFn dot_rows = P::cpu_dot_rows(static_cast<Q::Type>(tid), Q::default_arith());
            const int min_m = (env_min_m > 0) ? env_min_m
                : ((!dot_rows || tid == 21 || (tid == 18 && P::cpu_iq8_has_avx512vnni())) ? 2 : 5);
            return rows >= min_m;
        };
        auto run_e2e_case = [&](int tid, int rows, int n_embd, int n_ff, bool ungated_sqrelu, bool zero_x,
                                bool force_iq8_off) {
            const char* tname = Q::type_info(tid)->name;
            std::mt19937 rng(0x7300u + static_cast<uint32_t>(tid * 131 + rows * 17 + n_embd + n_ff * 3 +
                                                             (ungated_sqrelu ? 7 : 0) + (zero_x ? 11 : 0)));
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<uint8_t> wg(static_cast<size_t>(n_ff) * Q::row_bytes(tid, n_embd));
            std::vector<uint8_t> wu(static_cast<size_t>(n_ff) * Q::row_bytes(tid, n_embd));
            std::vector<uint8_t> wd(static_cast<size_t>(n_embd) * Q::row_bytes(tid, n_ff));
            fill_iq_blocks(static_cast<Q::Type>(tid), wg, n_ff * (n_embd / QK_K), rng);
            fill_iq_blocks(static_cast<Q::Type>(tid), wu, n_ff * (n_embd / QK_K), rng);
            fill_iq_blocks(static_cast<Q::Type>(tid), wd, n_embd * (n_ff / QK_K), rng);
            std::vector<float> x(static_cast<size_t>(rows) * n_embd, 0.0f);
            if (!zero_x) {
                for (float& v : x) v = nd(rng);
            }
            std::vector<P::CpuExpert> exps(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                exps[static_cast<size_t>(r)].gate = wg.data();
                exps[static_cast<size_t>(r)].up = wu.data();
                exps[static_cast<size_t>(r)].down = wd.data();
                exps[static_cast<size_t>(r)].weight = 0.7f;
                exps[static_cast<size_t>(r)].row = r;
            }
            std::vector<float> out_ref(static_cast<size_t>(rows) * n_embd, 0.0f);
            std::vector<float> out_fast(static_cast<size_t>(rows) * n_embd, 0.0f);
            const float inf = std::numeric_limits<float>::infinity();

            P::cpu_iq8_override(force_iq8_off ? 0 : 1);
            P::cpu_iq8_nr_override(0);
            P::cpu_iq3_fast_vbmi_override(0);
            P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false,
                           out_ref.data(), nullptr, nullptr, nullptr, 0.0f, 0.0f, ungated_sqrelu);
            P::cpu_iq3_fast_vbmi_override(1);
            P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false,
                           out_fast.data(), nullptr, nullptr, nullptr, 0.0f, 0.0f, ungated_sqrelu);
            P::cpu_iq3_fast_vbmi_override(-1);
            P::cpu_iq8_nr_override(-1);
            P::cpu_iq8_override(-1);

            size_t diffs = 0;
            double sq_diff = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                if (std::memcmp(&out_ref[i], &out_fast[i], sizeof(float)) != 0) ++diffs;
                const double d = static_cast<double>(out_fast[i]) - static_cast<double>(out_ref[i]);
                sq_diff += d * d;
                sq_ref += static_cast<double>(out_ref[i]) * static_cast<double>(out_ref[i]);
            }
            const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
            const bool expect_exact = force_iq8_off || !avail || (tid == 21 && rows == 1) ||
                                      iq8_active_for(tid, rows);
            const bool bad = expect_exact ? (diffs != 0) : (l2_rel > 2e-3);
            if (bad) {
                std::printf(
                    "cpu_iq3_fast_e2e: %-8s rows=%d n=%d/%d sqrelu=%d zero=%d iq8off=%d diffs=%zu l2=%.2e avail=%d  "
                    "FAIL\n",
                    tname, rows, n_embd, n_ff, ungated_sqrelu ? 1 : 0, zero_x ? 1 : 0, force_iq8_off ? 1 : 0, diffs,
                    l2_rel, avail ? 1 : 0);
                ++e2e_fails;
            }
        };

        for (const int tid : {18, 21}) {
            for (const int rows : {1, 2, 4, 8, 9, 17}) {
                run_e2e_case(tid, rows, 512, 256, false, false, false);
            }
            // Boundary nblocks = 1 (n=256), 3 (n=768), and 9 (n=2304, > kPackMaxBlocks=8).
            run_e2e_case(tid, 1, 256, 256, false, false, false);
            run_e2e_case(tid, 2, 768, 256, false, false, false);
            run_e2e_case(tid, 9, 2304, 256, false, false, false);
            // STRATA_POLY_CPU_IQ8=0 + FAST_VBMI=1 through cpu_experts() must match IQ8=0 bit-for-bit.
            run_e2e_case(tid, 4, 512, 256, false, false, true);
        }
        // ungated_sqrelu with d_type == 18, rows == 1 (dense and zeroed activation).
        // Note: cpu_nemo_x4_supported(18) is currently false, so hmaskp stays null while covering ungated_sqrelu.
        run_e2e_case(18, 1, 512, 256, true, false, false);
        run_e2e_case(18, 1, 512, 256, true, true, false);

#ifdef STRATA_POLY_HAVE_CPU_IQ8
        // Independent of STRATA_POLY_CPU_IQ8_MIN_M: verify tid==18, rows==1 cpu_experts() matches direct AVX2 0-ULP.
        if (avail) {
            const int tid = 18, n_embd = 512, n_ff = 256;
            const Q::TypeInfo* ti = Q::type_info(tid);
            const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
            std::mt19937 rng(0x7399u);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            const size_t gu_rb = Q::row_bytes(tid, n_embd);
            const size_t d_rb = Q::row_bytes(tid, n_ff);
            std::vector<uint8_t> wg(static_cast<size_t>(n_ff) * gu_rb);
            std::vector<uint8_t> wu(static_cast<size_t>(n_ff) * gu_rb);
            std::vector<uint8_t> wd(static_cast<size_t>(n_embd) * d_rb);
            fill_iq_blocks(static_cast<Q::Type>(tid), wg, n_ff * (n_embd / QK_K), rng);
            fill_iq_blocks(static_cast<Q::Type>(tid), wu, n_ff * (n_embd / QK_K), rng);
            fill_iq_blocks(static_cast<Q::Type>(tid), wd, n_embd * (n_ff / QK_K), rng);
            std::vector<float> x(static_cast<size_t>(n_embd));
            for (float& v : x) v = nd(rng);
            std::vector<uint8_t> ax(Q::row_bytes(static_cast<int>(ti->act), n_embd));
            act->fn(x.data(), ax.data(), n_embd);
            const void* apx[1] = {ax.data()};
            std::vector<float> h(static_cast<size_t>(n_ff));
            for (int r = 0; r < n_ff; ++r) {
                float gv = 0.0f, uv = 0.0f;
                P::detail::cpu_iq8_dot_rows_avx2(tid, n_embd, 1, &gv, wg.data() + static_cast<size_t>(r) * gu_rb, apx);
                P::detail::cpu_iq8_dot_rows_avx2(tid, n_embd, 1, &uv, wu.data() + static_cast<size_t>(r) * gu_rb, apx);
                h[static_cast<size_t>(r)] = gv / (1.0f + std::exp(-gv)) * uv;
            }
            std::vector<uint8_t> ah(Q::row_bytes(static_cast<int>(ti->act), n_ff));
            act->fn(h.data(), ah.data(), n_ff);
            const void* aph[1] = {ah.data()};
            std::vector<float> out_avx2(static_cast<size_t>(n_embd), 0.0f);
            for (int r = 0; r < n_embd; ++r) {
                float dv = 0.0f;
                P::detail::cpu_iq8_dot_rows_avx2(tid, n_ff, 1, &dv, wd.data() + static_cast<size_t>(r) * d_rb, aph);
                out_avx2[static_cast<size_t>(r)] = 0.7f * dv;
            }
            P::CpuExpert exp{};
            exp.gate = wg.data();
            exp.up = wu.data();
            exp.down = wd.data();
            exp.weight = 0.7f;
            exp.row = 0;
            std::vector<float> out_fast(static_cast<size_t>(n_embd), 0.0f);
            const float inf = std::numeric_limits<float>::infinity();
            P::cpu_iq8_override(1);
            P::cpu_iq8_nr_override(0);
            P::cpu_iq3_fast_vbmi_override(1);
            P::cpu_experts(workers, &exp, 1, 1, tid, tid, tid, n_embd, n_ff, x.data(), inf, false, out_fast.data());
            P::cpu_iq3_fast_vbmi_override(-1);
            P::cpu_iq8_nr_override(-1);
            P::cpu_iq8_override(-1);
            size_t diffs = 0;
            for (size_t i = 0; i < out_avx2.size(); ++i) {
                if (std::memcmp(&out_avx2[i], &out_fast[i], sizeof(float)) != 0) ++diffs;
            }
            if (diffs != 0) {
                std::printf("cpu_iq3_fast_e2e_avx2_ref: IQ3_XXS rows=1 diffs=%zu  FAIL\n", diffs);
                ++e2e_fails;
            }
        }
#endif
        failures += e2e_fails;
        std::printf("cpu_iq3_fast_e2e: avail=%d fails=%d  %s\n", avail ? 1 : 0, e2e_fails,
                    e2e_fails == 0 ? "ok" : "FAIL");
    }

#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
    if (!avail) {
        std::printf("cpu_iq3_fast_parity: AVX-512 VBMI+VNNI unavailable (fallback verified, skip SIMD parity)\n");
        return failures;
    }
    const bool has_gfni = P::detail::cpu_iq3_fast_vbmi_has_gfni();
    std::printf("cpu_iq3_fast_parity: gfni=%d\n", has_gfni ? 1 : 0);

    // 4. Exhaustive grid-entry + q8_K qs==-128 + full matrix parity (n=512,2048,4096; nr=1,3,16,32; m=1..16;
    //    out_stride>m sentinel; unaligned row_bytes).
    for (const int tid : {18, 21}) {
        const char* tname = Q::type_info(tid)->name;
        const size_t blk_bytes = (tid == 18) ? 98u : 110u;
        size_t diffs_pub = 0, diffs_vpm = 0, diffs_gfni = 0, sentinel_bad = 0;

        auto run_case = [&](int n, int nr, int m, size_t rb, bool exhaustive_grid) {
            const int blocks = n / QK_K;
            const int stride = m + 3;
            std::mt19937 rng(0x5500u + static_cast<uint32_t>(tid * 1009 + n + nr * 7 + m * 13 + rb));
            std::vector<uint8_t> w(static_cast<size_t>(nr) * rb, 0);
            for (int r = 0; r < nr; ++r) {
                uint8_t* row = w.data() + static_cast<size_t>(r) * rb;
                for (int b = 0; b < blocks; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * blk_bytes;
                    for (size_t j = 0; j < blk_bytes; ++j) blk[j] = static_cast<uint8_t>(rng());
                    const uint16_t h = scale_half(rng);
                    std::memcpy(blk, &h, 2);
                    if (exhaustive_grid) {
                        uint64_t qh = 0;
                        for (int j = 0; j < 64; ++j) {
                            const int idx = (r * blocks * 64 + b * 64 + j) % ((tid == 18) ? 256 : 512);
                            blk[2 + j] = static_cast<uint8_t>(idx & 255);
                            if (idx >= 256) qh |= (1ull << j);
                        }
                        if (tid == 21) std::memcpy(blk + 66, &qh, 8);
                    }
                }
            }
            std::vector<block_q8_K> q8(static_cast<size_t>(16 * blocks));
            for (int k = 0; k < 16; ++k) {
                for (int b = 0; b < blocks; ++b) {
                    block_q8_K& blk = q8[static_cast<size_t>(k * blocks + b)];
                    blk.d = 0.01f * static_cast<float>((k % 5) + 1) * ((k & 1) ? -1.0f : 1.0f);
                    for (int j = 0; j < QK_K; ++j) {
                        if (k == 0 || k == 8) {
                            blk.qs[j] = static_cast<int8_t>(-128);
                        } else if (k == 1) {
                            const int sel = (j + b) % 4;
                            blk.qs[j] = static_cast<int8_t>(sel == 0 ? -128 : (sel == 1 ? 127 : (sel == 2 ? -127 : 0)));
                        } else {
                            blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng() % 256u) - 128);
                        }
                    }
                    for (int g = 0; g < QK_K / 16; ++g) {
                        int s = 0;
                        for (int j = 0; j < 16; ++j) s += blk.qs[16 * g + j];
                        blk.bsums[g] = static_cast<int16_t>(s);
                    }
                }
            }
            const void* ap[16];
            for (int k = 0; k < 16; ++k) ap[k] = q8.data() + static_cast<size_t>(k * blocks);

            std::vector<float> ref(static_cast<size_t>(nr * stride), 0.0f);
            for (int r = 0; r < nr; ++r) {
                P::detail::cpu_iq8_dot_rows_avx2(tid, n, m, ref.data() + static_cast<size_t>(r * stride),
                                                 w.data() + static_cast<size_t>(r) * rb, ap);
            }

            std::vector<float> got(static_cast<size_t>(nr * stride));
            auto check_mode = [&](int mode, size_t& diff_cnt) {
                fill_sentinel(got, kSentinel);
                if (mode == 0) {
                    P::cpu_iq3_fast_vbmi_rows(tid, n, nr, m, got.data(), stride, w.data(), rb, ap);
                } else {
                    P::detail::cpu_iq3_fast_vbmi_rows_mode_impl(tid, n, nr, m, got.data(), stride, w.data(), rb, ap,
                                                                mode == 2);
                }
                for (int r = 0; r < nr; ++r) {
                    for (int k = 0; k < m; ++k) {
                        const size_t idx = static_cast<size_t>(r * stride + k);
                        if (std::memcmp(&got[idx], &ref[idx], sizeof(float)) != 0) ++diff_cnt;
                    }
                    for (int k = m; k < stride; ++k) {
                        if (!is_sentinel(got[static_cast<size_t>(r * stride + k)], kSentinel)) ++sentinel_bad;
                    }
                }
            };
            check_mode(0, diffs_pub);
            check_mode(1, diffs_vpm);
            if (has_gfni) check_mode(2, diffs_gfni);
        };

        // Full (n, nr, m) sweep including nblocks=2, 8, and 16 (>8 non-packed path).
        for (const int n : {512, 2048, 4096}) {
            const size_t base_rb = Q::row_bytes(tid, n);
            for (const int nr : {1, 3, 16, 32}) {
                for (const int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16}) {
                    if (n == 4096 && nr == 32 && (m != 1 && m != 4 && m != 8 && m != 9 && m != 16)) continue;
                    run_case(n, nr, m, base_rb, (n == 512 && nr == 16 && (m == 1 || m == 2 || m == 8)));
                }
            }
            // Unaligned padded row stride (base_rb + 3) keeps subsequent rows at odd byte addresses.
            if (n == 512 || n == 2048) {
                run_case(n, 3, 5, base_rb + 3, false);
                run_case(n, 3, 9, base_rb + 3, false);
            }
        }

        const bool bad = (diffs_pub != 0) || (diffs_vpm != 0) || (diffs_gfni != 0) || (sentinel_bad != 0);
        std::printf("cpu_iq3_fast_parity: %-8s pub_diff=%zu vpm_diff=%zu gfni_diff=%zu sentinel_bad=%zu  %s\n",
                    tname, diffs_pub, diffs_vpm, diffs_gfni, sentinel_bad, bad ? "FAIL" : "ok");
        if (bad) ++failures;
    }
#endif
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (!P::cpu_iq8_supported(17)) {
        std::printf("poly_cpu_iq8_test: AVX2 8-row IQ kernels unavailable on this CPU/build (skip)\n");
        return 77;
    }
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }

    const bool has_avx512 = P::cpu_iq8_has_avx512vnni();
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_VNNI)
    const bool has_avxvnni = Q::isa_ok(Q::Isa::AvxVnni);
#else
    const bool has_avxvnni = false;
#endif
    std::printf("poly_cpu_iq8_test: active_backend=%s avx512vnni=%d avxvnni=%d dot_isa=%s\n",
                active_backend_name(), has_avx512 ? 1 : 0, has_avxvnni ? 1 : 0, Q::isa_name(Q::best_isa()));

    const Q::Type kTypes[] = {
        Q::Type::Q3_K,    Q::Type::Q4_K,    Q::Type::Q5_K,   Q::Type::Q6_K,
        Q::Type::IQ2_XXS, Q::Type::IQ2_XS,  Q::Type::IQ2_S,
        Q::Type::IQ3_XXS, Q::Type::IQ3_S,   Q::Type::IQ4_XS,
    };

    int failures = 0;
    const Q::Arith arith = Q::default_arith();

    for (const Q::Type t : kTypes) {
        const int tid = static_cast<int>(t);
        const Q::TypeInfo* ti = Q::type_info(tid);
        const Q::DotKernel* dot1 = Q::dot_kernel(t, arith);
        const Q::DotRowsFn dot_rows = P::cpu_dot_rows(t, arith);
        const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
        if (!dot1 || !act) {
            std::fprintf(stderr, "FAIL missing dot/act kernel for %s\n", ti->name);
            return 1;
        }

        std::mt19937 rng(0x8800u + static_cast<uint32_t>(tid));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        double max_abs_1 = 0.0, sq_diff_1 = 0.0, sq_ref_1 = 0.0;
        double max_abs_r = 0.0, sq_diff_r = 0.0, sq_ref_r = 0.0;
        double max_abs_512 = 0.0, sq_diff_512 = 0.0, sq_ref_512 = 0.0;
        double max_abs_vnni = 0.0, sq_diff_vnni = 0.0, sq_ref_vnni = 0.0;
        size_t dispatch_diff = 0;
        size_t avx512_diff = 0;
        size_t avxvnni_diff = 0;
        size_t total_vals = 0;

        for (const int n : {256, 512, 2048}) {
            const int blocks = n / ti->blck;
            const size_t wrow = Q::row_bytes(tid, n);
            const size_t arow = Q::row_bytes(static_cast<int>(ti->act), n);
            std::vector<uint8_t> w(wrow);
            std::vector<uint8_t> a(16 * arow);
            std::vector<float> x(static_cast<size_t>(n));

            for (int trial = 0; trial < 16; ++trial) {
                fill_iq_blocks(t, w, blocks, rng);
                for (int k = 0; k < 16; ++k) {
                    if (trial == 0 && (k & 1) == 0) {
                        // Extreme alternating spikes stress +/-127 saturation in both even and odd lanes.
                        for (int j = 0; j < n; ++j) {
                            x[static_cast<size_t>(j)] = ((j + (k >> 1)) & 1) ? -100.0f : 100.0f;
                        }
                    } else {
                        for (float& v : x) v = nd(rng) * (k % 4 == 0 ? 4.0f : 1.0f);
                    }
                    act->fn(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
                }
                const void* ap[16];
                for (int k = 0; k < 16; ++k) ap[k] = a.data() + static_cast<size_t>(k) * arow;

                for (const int m : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
                    float got[16] = {};
                    float got_avx2[16] = {};
                    float got_avx512[16] = {};
                    float got_avxvnni[16] = {};
                    float ref1[16] = {};
                    float refr[16] = {};
                    P::cpu_iq8_dot_rows(tid, n, m, got, w.data(), ap);
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                    P::detail::cpu_iq8_dot_rows_avx2(tid, n, m, got_avx2, w.data(), ap);
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
                    if (has_avx512) {
                        P::detail::cpu_iq8_dot_rows_avx512vnni(tid, n, m, got_avx512, w.data(), ap);
                    }
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
                    if (has_avxvnni) {
                        P::detail::cpu_iq8_dot_rows_avxvnni(tid, n, m, got_avxvnni, w.data(), ap);
                    }
#endif
#endif
                    if (dot_rows) dot_rows(n, m, refr, w.data(), ap);
                    for (int k = 0; k < m; ++k) {
                        dot1->fn(n, ref1 + k, w.data(), ap[k]);
                        ++total_vals;
                        const double r1 = static_cast<double>(ref1[k]);
                        const double g = static_cast<double>(got[k]);
                        const double ad1 = std::fabs(g - r1);
                        max_abs_1 = std::max(max_abs_1, ad1);
                        sq_diff_1 += ad1 * ad1;
                        sq_ref_1 += r1 * r1;
                        if (dot_rows) {
                            const double rr = static_cast<double>(refr[k]);
                            const double adr = std::fabs(g - rr);
                            max_abs_r = std::max(max_abs_r, adr);
                            sq_diff_r += adr * adr;
                            sq_ref_r += rr * rr;
                        }
                        if (std::memcmp(&got[k], &got_avx2[k], sizeof(float)) != 0) ++dispatch_diff;
                        if (has_avx512) {
                            const double g512 = static_cast<double>(got_avx512[k]);
                            const double ad512 = std::fabs(g512 - r1);
                            max_abs_512 = std::max(max_abs_512, ad512);
                            sq_diff_512 += ad512 * ad512;
                            sq_ref_512 += r1 * r1;
                            if (std::memcmp(&got_avx512[k], &got_avx2[k], sizeof(float)) != 0) ++avx512_diff;
                        }
                        if (has_avxvnni) {
                            const double gv = static_cast<double>(got_avxvnni[k]);
                            const double adv = std::fabs(gv - r1);
                            max_abs_vnni = std::max(max_abs_vnni, adv);
                            sq_diff_vnni += adv * adv;
                            sq_ref_vnni += r1 * r1;
                            if (std::memcmp(&got_avxvnni[k], &got_avx2[k], sizeof(float)) != 0) ++avxvnni_diff;
                        }
                    }
                }
            }
        }
        const double l2_1 = (sq_ref_1 > 0.0) ? std::sqrt(sq_diff_1 / sq_ref_1) : std::sqrt(sq_diff_1);
        const double l2_r = (sq_ref_r > 0.0) ? std::sqrt(sq_diff_r / sq_ref_r) : std::sqrt(sq_diff_r);
        const double l2_512 = (sq_ref_512 > 0.0) ? std::sqrt(sq_diff_512 / sq_ref_512) : std::sqrt(sq_diff_512);
        const double l2_vnni = (sq_ref_vnni > 0.0) ? std::sqrt(sq_diff_vnni / sq_ref_vnni) : std::sqrt(sq_diff_vnni);
        const bool bad = (l2_1 > 1e-5) || (max_abs_1 > 2e-2) ||
                         (dot_rows && (l2_r > 1e-5 || max_abs_r > 2e-2)) ||
                         (dispatch_diff != 0) ||
                         (has_avx512 && (l2_512 > 1e-5 || max_abs_512 > 2e-2 || avx512_diff != 0)) ||
                         (has_avxvnni && (l2_vnni > 1e-5 || max_abs_vnni > 2e-2 || avxvnni_diff != 0));
        std::printf(
            "cpu_iq8_test: %-8s vals=%-5zu vs_1row(abs=%.2e l2=%.2e) vs_rows(abs=%.2e l2=%.2e) "
            "avx512(abs=%.2e l2=%.2e diff=%zu) avxvnni(diff=%zu) disp_diff=%zu  %s\n",
            ti->name, total_vals, max_abs_1, l2_1, max_abs_r, l2_r, max_abs_512, l2_512, avx512_diff, avxvnni_diff,
            dispatch_diff, bad ? "FAIL" : "ok");
        if (bad) ++failures;
    }

    // Direct synthetic block_q8_K qs == -128 edge-case test (matching bsums): bitwise parity vs AVX2 across all 10 types.
    for (const Q::Type t : kTypes) {
        const int tid = static_cast<int>(t);
        const Q::TypeInfo* ti = Q::type_info(tid);
        const int n = 512;
        const int blocks = n / QK_K;
        std::mt19937 rng(0x1280u + static_cast<uint32_t>(tid));
        std::vector<uint8_t> w(Q::row_bytes(tid, n));
        fill_iq_blocks(t, w, blocks, rng);

        std::vector<block_q8_K> q8(static_cast<size_t>(16 * blocks));
        for (int k = 0; k < 16; ++k) {
            for (int b = 0; b < blocks; ++b) {
                block_q8_K& blk = q8[static_cast<size_t>(k * blocks + b)];
                blk.d = 0.01f * static_cast<float>((k % 5) + 1) * ((k & 1) ? -1.0f : 1.0f);
                for (int j = 0; j < QK_K; ++j) {
                    if (k < 8) {
                        blk.qs[j] = static_cast<int8_t>(-128);
                    } else {
                        const int sel = (j + k + b) % 4;
                        blk.qs[j] = static_cast<int8_t>(sel == 0 ? -128 : (sel == 1 ? 127 : (sel == 2 ? -127 : 0)));
                    }
                }
                for (int g = 0; g < QK_K / 16; ++g) {
                    int s = 0;
                    for (int j = 0; j < 16; ++j) s += blk.qs[16 * g + j];
                    blk.bsums[g] = static_cast<int16_t>(s);
                }
            }
        }
        const void* ap[16];
        for (int k = 0; k < 16; ++k) ap[k] = q8.data() + static_cast<size_t>(k * blocks);

        size_t diff_disp = 0, diff_512 = 0, diff_vnni = 0, non_finite = 0;
        for (const int m : {1, 2, 4, 8, 16}) {
            float got[16] = {};
            float got_avx2[16] = {};
            float got_avx512[16] = {};
            float got_avxvnni[16] = {};
            P::cpu_iq8_dot_rows(tid, n, m, got, w.data(), ap);
#ifdef STRATA_POLY_HAVE_CPU_IQ8
            P::detail::cpu_iq8_dot_rows_avx2(tid, n, m, got_avx2, w.data(), ap);
#ifdef STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI
            if (has_avx512) {
                P::detail::cpu_iq8_dot_rows_avx512vnni(tid, n, m, got_avx512, w.data(), ap);
            }
#endif
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
            if (has_avxvnni) {
                P::detail::cpu_iq8_dot_rows_avxvnni(tid, n, m, got_avxvnni, w.data(), ap);
            }
#endif
#endif
            for (int k = 0; k < m; ++k) {
                if (!std::isfinite(got[k]) || !std::isfinite(got_avx2[k])) ++non_finite;
                if (std::memcmp(&got[k], &got_avx2[k], sizeof(float)) != 0) ++diff_disp;
                if (has_avx512 && std::memcmp(&got_avx512[k], &got_avx2[k], sizeof(float)) != 0) ++diff_512;
                if (has_avxvnni && std::memcmp(&got_avxvnni[k], &got_avx2[k], sizeof(float)) != 0) ++diff_vnni;
            }
        }
        const bool bad = (non_finite != 0) || (diff_disp != 0) || (diff_512 != 0) || (diff_vnni != 0);
        std::printf("cpu_iq8_i8min: %-8s disp_diff=%zu avx512_diff=%zu avxvnni_diff=%zu non_finite=%zu  %s\n",
                    ti->name, diff_disp, diff_512, diff_vnni, non_finite, bad ? "FAIL" : "ok");
        if (bad) ++failures;
    }

    // End-to-end cpu_experts() parity at m=8 (all 8 tokens routed to the same expert -> triggers m=8 in gate/up & down)
    P::Workers workers(4);
    for (const Q::Type t : kTypes) {
        const int tid = static_cast<int>(t);
        const Q::TypeInfo* ti = Q::type_info(tid);
        const int n_embd = 512, n_ff = 256, rows = 8;
        std::mt19937 rng(0x9900u + static_cast<uint32_t>(tid));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<uint8_t> wg(static_cast<size_t>(n_ff) * Q::row_bytes(tid, n_embd));
        std::vector<uint8_t> wu(static_cast<size_t>(n_ff) * Q::row_bytes(tid, n_embd));
        std::vector<uint8_t> wd(static_cast<size_t>(n_embd) * Q::row_bytes(tid, n_ff));
        fill_iq_blocks(t, wg, n_ff * (n_embd / 256), rng);
        fill_iq_blocks(t, wu, n_ff * (n_embd / 256), rng);
        fill_iq_blocks(t, wd, n_embd * (n_ff / 256), rng);
        std::vector<float> x(static_cast<size_t>(rows) * n_embd);
        for (float& v : x) v = nd(rng);
        std::vector<P::CpuExpert> exps(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            exps[static_cast<size_t>(r)].gate = wg.data();
            exps[static_cast<size_t>(r)].up = wu.data();
            exps[static_cast<size_t>(r)].down = wd.data();
            exps[static_cast<size_t>(r)].weight = 0.7f;
            exps[static_cast<size_t>(r)].row = r;
        }
        std::vector<float> out_ref(static_cast<size_t>(rows) * n_embd, 0.0f);
        std::vector<float> out_iq8(static_cast<size_t>(rows) * n_embd, 0.0f);
        const float inf = std::numeric_limits<float>::infinity();

        P::cpu_iq8_nr_override(0);
        P::cpu_iq3_fast_vbmi_override(0);
        P::cpu_iq8_override(0);
        P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false, out_ref.data());
        P::cpu_iq8_override(1);
        P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false, out_iq8.data());
        P::cpu_iq8_override(-1);
        P::cpu_iq3_fast_vbmi_override(-1);
        P::cpu_iq8_nr_override(-1);

        double max_abs = 0.0, sq_diff = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const double r = static_cast<double>(out_ref[i]);
            const double g = static_cast<double>(out_iq8[i]);
            const double ad = std::fabs(r - g);
            max_abs = std::max(max_abs, ad);
            sq_diff += ad * ad;
            sq_ref += r * r;
        }
        const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
        const bool bad = (l2_rel > 2e-3);
        std::printf("cpu_iq8_e2e:  %-8s rows=8 max_abs=%.2e l2_rel=%.2e  %s\n", ti->name, max_abs, l2_rel,
                    bad ? "FAIL" : "ok");
        if (bad) ++failures;
    }

    // Opt-in nr-row L1-packed kernel (STRATA_POLY_CPU_IQ8_NR): 0-ULP parity, sentinel bounds, fallback, and e2e checks.
    {
        constexpr uint32_t kSentinelBits = 0x7FC01234u;
        auto fill_sentinel = [&](std::vector<float>& buf) {
            for (float& v : buf) std::memcpy(&v, &kSentinelBits, sizeof(float));
        };
        auto check_sentinel_range = [&](const float* p, size_t count) -> size_t {
            size_t bad = 0;
            for (size_t i = 0; i < count; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, p + i, sizeof(uint32_t));
                if (bits != kSentinelBits) ++bad;
            }
            return bad;
        };

        const Q::Type kNrTypes[] = {Q::Type::IQ3_S, Q::Type::IQ3_XXS};
        for (const Q::Type t : kNrTypes) {
            const int tid = static_cast<int>(t);
            const Q::TypeInfo* ti = Q::type_info(tid);
            const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
            std::mt19937 rng(0xA500u + static_cast<uint32_t>(tid));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            size_t diff_nr = 0, diff_direct = 0, sentinel_bad = 0, non_finite = 0;

            for (const int n : {256, 512, 1024, 2048, 2304, 2560}) {
                const int blocks = n / QK_K;
                const size_t wrow = Q::row_bytes(tid, n);
                const size_t arow = Q::row_bytes(static_cast<int>(ti->act), n);
                const int max_nr = 32;
                constexpr int kMaxM = 17;
                std::vector<uint8_t> w(static_cast<size_t>(max_nr) * wrow);
                std::vector<uint8_t> a(static_cast<size_t>(kMaxM) * arow);
                std::vector<float> x(static_cast<size_t>(n));
                fill_iq_blocks(t, w, max_nr * blocks, rng);
                for (int k = 0; k < kMaxM; ++k) {
                    if (k == 0 || k == 1) {
                        for (int j = 0; j < n; ++j) {
                            x[static_cast<size_t>(j)] = ((j + k) & 1) ? -100.0f : 100.0f;
                        }
                    } else {
                        for (float& v : x) v = nd(rng) * (k % 3 == 0 ? 4.0f : 1.0f);
                    }
                    act->fn(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
                }
                const void* ap[kMaxM];
                for (int k = 0; k < kMaxM; ++k) ap[k] = a.data() + static_cast<size_t>(k) * arow;

                for (const int nr : {1, 4, 15, 16, 31, 32}) {
                    for (const int m : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
                        constexpr int kStride = 16;
                        std::vector<float> got(static_cast<size_t>(nr) * kStride);
                        std::vector<float> got_direct(static_cast<size_t>(nr) * kStride);
                        std::vector<float> ref_avx2(static_cast<size_t>(nr) * kStride, 0.0f);
                        fill_sentinel(got);
                        fill_sentinel(got_direct);

                        P::cpu_iq8_nr_override(1);
                        P::cpu_iq8_dot_nr_rows(tid, n, nr, m, got.data(), kStride, w.data(), wrow, ap);
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
                        if (has_avx512) {
                            P::detail::cpu_iq8_dot_nr_rows_avx512vnni(tid, n, nr, m, got_direct.data(), kStride,
                                                                      w.data(), wrow, ap);
                        }
#endif
                        P::cpu_iq8_nr_override(-1);

                        for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                            P::detail::cpu_iq8_dot_rows_avx2(
                                tid, n, m, ref_avx2.data() + static_cast<size_t>(q) * kStride,
                                w.data() + static_cast<size_t>(q) * wrow, ap);
#endif
                            const float* g_row = got.data() + static_cast<size_t>(q) * kStride;
                            const float* d_row = got_direct.data() + static_cast<size_t>(q) * kStride;
                            const float* r_row = ref_avx2.data() + static_cast<size_t>(q) * kStride;
                            for (int k = 0; k < m; ++k) {
                                if (!std::isfinite(g_row[k]) || !std::isfinite(r_row[k])) ++non_finite;
                                if (std::memcmp(&g_row[k], &r_row[k], sizeof(float)) != 0) ++diff_nr;
                                if (has_avx512 && std::memcmp(&d_row[k], &r_row[k], sizeof(float)) != 0) ++diff_direct;
                            }
                            sentinel_bad += check_sentinel_range(g_row + m, static_cast<size_t>(kStride - m));
                            if (has_avx512) {
                                sentinel_bad += check_sentinel_range(d_row + m, static_cast<size_t>(kStride - m));
                            }
                        }
                    }
                }

                // Tight out_stride == m check across m in {7, 9, 13, 17} (no padding between output rows).
                for (const int m : {7, 9, 13, 17}) {
                    const int nr = 17;
                    std::vector<float> got(static_cast<size_t>(nr) * m);
                    std::vector<float> got_direct(static_cast<size_t>(nr) * m);
                    std::vector<float> ref_avx2(static_cast<size_t>(nr) * m, 0.0f);
                    fill_sentinel(got);
                    fill_sentinel(got_direct);

                    P::cpu_iq8_nr_override(1);
                    P::cpu_iq8_dot_nr_rows(tid, n, nr, m, got.data(), m, w.data(), wrow, ap);
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
                    if (has_avx512) {
                        P::detail::cpu_iq8_dot_nr_rows_avx512vnni(tid, n, nr, m, got_direct.data(), m,
                                                                  w.data(), wrow, ap);
                    }
#endif
                    P::cpu_iq8_nr_override(-1);

                    for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                        P::detail::cpu_iq8_dot_rows_avx2(
                            tid, n, m, ref_avx2.data() + static_cast<size_t>(q) * m,
                            w.data() + static_cast<size_t>(q) * wrow, ap);
#endif
                        const float* g_row = got.data() + static_cast<size_t>(q) * m;
                        const float* d_row = got_direct.data() + static_cast<size_t>(q) * m;
                        const float* r_row = ref_avx2.data() + static_cast<size_t>(q) * m;
                        for (int k = 0; k < m; ++k) {
                            if (!std::isfinite(g_row[k]) || !std::isfinite(r_row[k])) ++non_finite;
                            if (std::memcmp(&g_row[k], &r_row[k], sizeof(float)) != 0) ++diff_nr;
                            if (has_avx512 && std::memcmp(&d_row[k], &r_row[k], sizeof(float)) != 0) ++diff_direct;
                        }
                    }
                }

                // Padded weight row_bytes (+64 poisoned bytes between rows) check.
                {
                    const size_t pad_wrow = wrow + 64;
                    std::vector<uint8_t> wp(static_cast<size_t>(max_nr) * pad_wrow, 0xA5u);
                    for (int q = 0; q < max_nr; ++q) {
                        std::memcpy(wp.data() + static_cast<size_t>(q) * pad_wrow,
                                    w.data() + static_cast<size_t>(q) * wrow, wrow);
                    }
                    for (const int nr : {1, 16, 32}) {
                        for (const int m : {1, 8, 13}) {
                            constexpr int kStride = 16;
                            std::vector<float> got(static_cast<size_t>(nr) * kStride);
                            std::vector<float> got_direct(static_cast<size_t>(nr) * kStride);
                            std::vector<float> ref_avx2(static_cast<size_t>(nr) * kStride, 0.0f);
                            fill_sentinel(got);
                            fill_sentinel(got_direct);

                            P::cpu_iq8_nr_override(1);
                            P::cpu_iq8_dot_nr_rows(tid, n, nr, m, got.data(), kStride, wp.data(), pad_wrow, ap);
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
                            if (has_avx512) {
                                P::detail::cpu_iq8_dot_nr_rows_avx512vnni(tid, n, nr, m, got_direct.data(), kStride,
                                                                          wp.data(), pad_wrow, ap);
                            }
#endif
                            P::cpu_iq8_nr_override(-1);

                            for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                                P::detail::cpu_iq8_dot_rows_avx2(
                                    tid, n, m, ref_avx2.data() + static_cast<size_t>(q) * kStride,
                                    wp.data() + static_cast<size_t>(q) * pad_wrow, ap);
#endif
                                const float* g_row = got.data() + static_cast<size_t>(q) * kStride;
                                const float* d_row = got_direct.data() + static_cast<size_t>(q) * kStride;
                                const float* r_row = ref_avx2.data() + static_cast<size_t>(q) * kStride;
                                for (int k = 0; k < m; ++k) {
                                    if (!std::isfinite(g_row[k]) || !std::isfinite(r_row[k])) ++non_finite;
                                    if (std::memcmp(&g_row[k], &r_row[k], sizeof(float)) != 0) ++diff_nr;
                                    if (has_avx512 && std::memcmp(&d_row[k], &r_row[k], sizeof(float)) != 0) {
                                        ++diff_direct;
                                    }
                                }
                                sentinel_bad += check_sentinel_range(g_row + m, static_cast<size_t>(kStride - m));
                                if (has_avx512) {
                                    sentinel_bad += check_sentinel_range(d_row + m, static_cast<size_t>(kStride - m));
                                }
                            }
                        }
                    }
                }

                // Extreme synthetic block_q8_K qs == -128 saturation test (wrapper + direct AVX-512 entry).
                std::vector<block_q8_K> q8(static_cast<size_t>(16 * blocks));
                for (int k = 0; k < 16; ++k) {
                    for (int b = 0; b < blocks; ++b) {
                        block_q8_K& blk = q8[static_cast<size_t>(k * blocks + b)];
                        blk.d = 0.01f * static_cast<float>((k % 5) + 1) * ((k & 1) ? -1.0f : 1.0f);
                        for (int j = 0; j < QK_K; ++j) {
                            if (k < 8) {
                                blk.qs[j] = static_cast<int8_t>(-128);
                            } else {
                                const int sel = (j + k + b) % 4;
                                blk.qs[j] = static_cast<int8_t>(sel == 0 ? -128 : (sel == 1 ? 127 : (sel == 2 ? -127 : 0)));
                            }
                        }
                        for (int g = 0; g < QK_K / 16; ++g) {
                            int s = 0;
                            for (int j = 0; j < 16; ++j) s += blk.qs[16 * g + j];
                            blk.bsums[g] = static_cast<int16_t>(s);
                        }
                    }
                }
                for (int k = 0; k < 16; ++k) ap[k] = q8.data() + static_cast<size_t>(k * blocks);
                for (const int nr : {1, 16, 32}) {
                    for (const int m : {1, 2, 4, 8, 13, 16}) {
                        constexpr int kStride = 16;
                        std::vector<float> got(static_cast<size_t>(nr) * kStride);
                        std::vector<float> got_direct(static_cast<size_t>(nr) * kStride);
                        std::vector<float> ref_avx2(static_cast<size_t>(nr) * kStride, 0.0f);
                        fill_sentinel(got);
                        fill_sentinel(got_direct);
                        P::cpu_iq8_nr_override(1);
                        P::cpu_iq8_dot_nr_rows(tid, n, nr, m, got.data(), kStride, w.data(), wrow, ap);
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
                        if (has_avx512) {
                            P::detail::cpu_iq8_dot_nr_rows_avx512vnni(tid, n, nr, m, got_direct.data(), kStride,
                                                                      w.data(), wrow, ap);
                        }
#endif
                        P::cpu_iq8_nr_override(-1);
                        for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                            P::detail::cpu_iq8_dot_rows_avx2(
                                tid, n, m, ref_avx2.data() + static_cast<size_t>(q) * kStride,
                                w.data() + static_cast<size_t>(q) * wrow, ap);
#endif
                            const float* g_row = got.data() + static_cast<size_t>(q) * kStride;
                            const float* d_row = got_direct.data() + static_cast<size_t>(q) * kStride;
                            const float* r_row = ref_avx2.data() + static_cast<size_t>(q) * kStride;
                            for (int k = 0; k < m; ++k) {
                                if (!std::isfinite(g_row[k]) || !std::isfinite(r_row[k])) ++non_finite;
                                if (std::memcmp(&g_row[k], &r_row[k], sizeof(float)) != 0) ++diff_nr;
                                if (has_avx512 && std::memcmp(&d_row[k], &r_row[k], sizeof(float)) != 0) ++diff_direct;
                            }
                            sentinel_bad += check_sentinel_range(g_row + m, static_cast<size_t>(kStride - m));
                            if (has_avx512) {
                                sentinel_bad += check_sentinel_range(d_row + m, static_cast<size_t>(kStride - m));
                            }
                        }
                    }
                }
            }
            const bool bad = (diff_nr != 0) || (diff_direct != 0) || (sentinel_bad != 0) || (non_finite != 0);
            std::printf("cpu_iq8_nr:   %-8s diff=%zu direct_diff=%zu sentinel_bad=%zu non_finite=%zu  %s\n",
                        ti->name, diff_nr, diff_direct, sentinel_bad, non_finite, bad ? "FAIL" : "ok");
            if (bad) ++failures;
        }

        // Fallback test on non-21/18 type (Q4_K = 12) + invalid/no-op arg guards.
        {
            const Q::Type t = Q::Type::Q4_K;
            const int tid = static_cast<int>(t);
            const Q::TypeInfo* ti = Q::type_info(tid);
            const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
            const int n = 512, nr = 5, m = 9, kStride = 16;
            const size_t wrow = Q::row_bytes(tid, n);
            const size_t arow = Q::row_bytes(static_cast<int>(ti->act), n);
            std::mt19937 rng(0xB400u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<uint8_t> w(static_cast<size_t>(nr) * wrow);
            std::vector<uint8_t> a(static_cast<size_t>(m) * arow);
            std::vector<float> x(static_cast<size_t>(n));
            fill_iq_blocks(t, w, nr * (n / QK_K), rng);
            const void* ap[16] = {};
            for (int k = 0; k < m; ++k) {
                for (float& v : x) v = nd(rng);
                act->fn(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
                ap[k] = a.data() + static_cast<size_t>(k) * arow;
            }
            std::vector<float> got(static_cast<size_t>(nr) * kStride);
            std::vector<float> ref(static_cast<size_t>(nr) * kStride, 0.0f);
            fill_sentinel(got);
            P::cpu_iq8_nr_override(1);
            P::cpu_iq8_dot_nr_rows(tid, n, nr, m, got.data(), kStride, w.data(), wrow, ap);
            P::cpu_iq8_nr_override(-1);
            size_t diff_q4k = 0, sentinel_bad = 0;
            for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                P::detail::cpu_iq8_dot_rows_avx2(tid, n, m, ref.data() + static_cast<size_t>(q) * kStride,
                                                 w.data() + static_cast<size_t>(q) * wrow, ap);
#endif
                for (int k = 0; k < m; ++k) {
                    if (std::memcmp(&got[static_cast<size_t>(q) * kStride + k],
                                    &ref[static_cast<size_t>(q) * kStride + k], sizeof(float)) != 0) ++diff_q4k;
                }
                sentinel_bad += check_sentinel_range(got.data() + static_cast<size_t>(q) * kStride + m,
                                                     static_cast<size_t>(kStride - m));
            }
            // No-op guard checks with sentinel buffer (must stay completely untouched).
            std::vector<float> guard(32);
            fill_sentinel(guard);
            P::cpu_iq8_nr_override(1);
            P::cpu_iq8_dot_nr_rows(21, 0, 4, 4, guard.data(), 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, -256, 4, 4, guard.data(), 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 300, 4, 4, guard.data(), 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 0, 4, guard.data(), 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 4, 0, guard.data(), 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 4, 8, guard.data(), 7, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 4, 8, nullptr, 16, w.data(), wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 4, 8, guard.data(), 16, nullptr, wrow, ap);
            P::cpu_iq8_dot_nr_rows(21, 512, 4, 8, guard.data(), 16, w.data(), wrow, nullptr);
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
            if (has_avx512) {
                P::detail::cpu_iq8_dot_nr_rows_avx512vnni(12, 512, 4, 4, guard.data(), 16, w.data(), wrow, ap);
                P::detail::cpu_iq8_dot_nr_rows_avx512vnni(21, 300, 4, 4, guard.data(), 16, w.data(), wrow, ap);
                P::detail::cpu_iq8_dot_nr_rows_avx512vnni(21, 512, 4, 8, guard.data(), 7, w.data(), wrow, ap);
            }
#endif
            // Wrapper bypass check: cpu_iq8_override(0) + cpu_iq8_nr_override(1) falls back cleanly to cpu_iq8_dot_rows.
            size_t wrap_bypass_diff = 0;
            {
                const Q::Type bt = Q::Type::IQ3_S;
                const int btid = static_cast<int>(bt);
                const Q::TypeInfo* bti = Q::type_info(btid);
                const Q::ActKernel* bact = Q::act_kernel(bti->act, arith);
                const size_t bwrow = Q::row_bytes(btid, n);
                const size_t barow = Q::row_bytes(static_cast<int>(bti->act), n);
                std::vector<uint8_t> bw(static_cast<size_t>(nr) * bwrow);
                std::vector<uint8_t> ba(static_cast<size_t>(m) * barow);
                fill_iq_blocks(bt, bw, nr * (n / QK_K), rng);
                const void* bap[16] = {};
                for (int k = 0; k < m; ++k) {
                    for (float& v : x) v = nd(rng);
                    bact->fn(x.data(), ba.data() + static_cast<size_t>(k) * barow, n);
                    bap[k] = ba.data() + static_cast<size_t>(k) * barow;
                }
                std::vector<float> bgot(static_cast<size_t>(nr) * kStride);
                std::vector<float> bref(static_cast<size_t>(nr) * kStride, 0.0f);
                fill_sentinel(bgot);
                P::cpu_iq8_override(0);
                P::cpu_iq8_nr_override(1);
                P::cpu_iq8_dot_nr_rows(btid, n, nr, m, bgot.data(), kStride, bw.data(), bwrow, bap);
                P::cpu_iq8_nr_override(-1);
                P::cpu_iq8_override(-1);
                for (int q = 0; q < nr; ++q) {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                    P::detail::cpu_iq8_dot_rows_avx2(btid, n, m, bref.data() + static_cast<size_t>(q) * kStride,
                                                     bw.data() + static_cast<size_t>(q) * bwrow, bap);
#endif
                    for (int k = 0; k < m; ++k) {
                        if (std::memcmp(&bgot[static_cast<size_t>(q) * kStride + k],
                                        &bref[static_cast<size_t>(q) * kStride + k], sizeof(float)) != 0) {
                            ++wrap_bypass_diff;
                        }
                    }
                    sentinel_bad += check_sentinel_range(bgot.data() + static_cast<size_t>(q) * kStride + m,
                                                         static_cast<size_t>(kStride - m));
                }
            }
            P::cpu_iq8_nr_override(-1);
            const size_t guard_bad = check_sentinel_range(guard.data(), guard.size());
            const bool bad = (diff_q4k != 0) || (sentinel_bad != 0) || (guard_bad != 0) || (wrap_bypass_diff != 0);
            std::printf("cpu_iq8_nr_fb: Q4_K diff=%zu sentinel_bad=%zu guard_bad=%zu wrap_bypass_diff=%zu  %s\n",
                        diff_q4k, sentinel_bad, guard_bad, wrap_bypass_diff, bad ? "FAIL" : "ok");
            if (bad) ++failures;
        }

        // End-to-end cpu_experts() parity across rows={1,8,12,17}, n_embd=2048/n_ff=512, and mixed gu/u/d types.
        struct NrE2eCase {
            int gu_tid;
            int u_tid;
            int d_tid;
            int n_embd;
            int n_ff;
            int rows;
        };
        const NrE2eCase kNrE2eCases[] = {
            {21, 21, 21, 512,  256, 1},
            {21, 21, 21, 512,  256, 8},
            {21, 21, 21, 512,  256, 12},
            {21, 21, 21, 512,  256, 17},
            {21, 21, 21, 2048, 512, 12},
            {18, 18, 18, 512,  256, 1},
            {18, 18, 18, 512,  256, 8},
            {18, 18, 18, 512,  256, 12},
            {18, 18, 18, 512,  256, 17},
            {18, 18, 18, 2048, 512, 12},
            {21, 21, 18, 512,  256, 12},
            {18, 18, 21, 512,  256, 12},
        };
        for (const NrE2eCase& tc : kNrE2eCases) {
            const int n_embd = tc.n_embd, n_ff = tc.n_ff, rows = tc.rows;
            const Q::Type gu_t = static_cast<Q::Type>(tc.gu_tid);
            const Q::Type u_t = static_cast<Q::Type>(tc.u_tid);
            const Q::Type d_t = static_cast<Q::Type>(tc.d_tid);
            std::mt19937 rng(0xC600u + static_cast<uint32_t>(tc.gu_tid * 1009 + tc.d_tid * 37 + n_embd + rows));
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<uint8_t> wg(static_cast<size_t>(n_ff) * Q::row_bytes(tc.gu_tid, n_embd));
            std::vector<uint8_t> wu(static_cast<size_t>(n_ff) * Q::row_bytes(tc.u_tid, n_embd));
            std::vector<uint8_t> wd(static_cast<size_t>(n_embd) * Q::row_bytes(tc.d_tid, n_ff));
            fill_iq_blocks(gu_t, wg, n_ff * (n_embd / 256), rng);
            fill_iq_blocks(u_t, wu, n_ff * (n_embd / 256), rng);
            fill_iq_blocks(d_t, wd, n_embd * (n_ff / 256), rng);
            std::vector<float> x(static_cast<size_t>(rows) * n_embd);
            for (float& v : x) v = nd(rng);
            std::vector<P::CpuExpert> exps(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                exps[static_cast<size_t>(r)].gate = wg.data();
                exps[static_cast<size_t>(r)].up = wu.data();
                exps[static_cast<size_t>(r)].down = wd.data();
                exps[static_cast<size_t>(r)].weight = 0.7f;
                exps[static_cast<size_t>(r)].row = r;
            }
            std::vector<float> out_base(static_cast<size_t>(rows) * n_embd, 0.0f);
            std::vector<float> out_base_nr(static_cast<size_t>(rows) * n_embd, 0.0f);
            std::vector<float> out_iq8(static_cast<size_t>(rows) * n_embd, 0.0f);
            std::vector<float> out_nr(static_cast<size_t>(rows) * n_embd, 0.0f);
            const float inf = std::numeric_limits<float>::infinity();

            P::cpu_iq3_fast_vbmi_override(0);
            P::cpu_iq8_override(0);
            P::cpu_iq8_nr_override(0);
            P::cpu_experts(workers, exps.data(), rows, rows, tc.gu_tid, tc.u_tid, tc.d_tid, n_embd, n_ff, x.data(),
                           inf, false, out_base.data());
            P::cpu_iq8_nr_override(1);
            P::cpu_experts(workers, exps.data(), rows, rows, tc.gu_tid, tc.u_tid, tc.d_tid, n_embd, n_ff, x.data(),
                           inf, false, out_base_nr.data());
            P::cpu_iq8_override(1);
            P::cpu_iq8_nr_override(0);
            P::cpu_experts(workers, exps.data(), rows, rows, tc.gu_tid, tc.u_tid, tc.d_tid, n_embd, n_ff, x.data(),
                           inf, false, out_iq8.data());
            P::cpu_iq8_nr_override(1);
            P::cpu_experts(workers, exps.data(), rows, rows, tc.gu_tid, tc.u_tid, tc.d_tid, n_embd, n_ff, x.data(),
                           inf, false, out_nr.data());
            P::cpu_iq8_nr_override(-1);
            P::cpu_iq8_override(-1);
            P::cpu_iq3_fast_vbmi_override(-1);

            size_t bypass_diff = 0, iq8_vs_nr_diff = 0;
            double max_abs = 0.0, sq_diff = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < out_base.size(); ++i) {
                if (std::memcmp(&out_base[i], &out_base_nr[i], sizeof(float)) != 0) ++bypass_diff;
                if (std::memcmp(&out_iq8[i], &out_nr[i], sizeof(float)) != 0) ++iq8_vs_nr_diff;
                const double r = static_cast<double>(out_base[i]);
                const double g = static_cast<double>(out_nr[i]);
                const double ad = std::fabs(r - g);
                max_abs = std::max(max_abs, ad);
                sq_diff += ad * ad;
                sq_ref += r * r;
            }
            const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
            const bool bad = (l2_rel > 2e-3) || (bypass_diff != 0) || (iq8_vs_nr_diff != 0);
            std::printf("cpu_iq8_nr_e2e: %s/%s %dx%d rows=%-2d max_abs=%.2e l2_rel=%.2e bypass_diff=%zu iq8_diff=%zu  %s\n",
                        Q::type_info(tc.gu_tid)->name, Q::type_info(tc.d_tid)->name, n_embd, n_ff, rows, max_abs,
                        l2_rel, bypass_diff, iq8_vs_nr_diff, bad ? "FAIL" : "ok");
            if (bad) ++failures;
        }
    }

    failures += test_iq3_fast_vbmi(workers);

    if (bench) {
        std::printf("\n--- Single-thread microbenchmark (n=2048, m=8 tokens, 512 rows) ---\n");
        const int n = 2048, nrows = 512, m = 8, iters = 40;
        for (const Q::Type t : kTypes) {
            const int tid = static_cast<int>(t);
            const Q::TypeInfo* ti = Q::type_info(tid);
            const Q::DotKernel* dot1 = Q::dot_kernel(t, arith);
            const Q::DotRowsFn dot_rows = P::cpu_dot_rows(t, arith);
            const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
            std::mt19937 rng(1234u + static_cast<uint32_t>(tid));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            const size_t wrow = Q::row_bytes(tid, n);
            const size_t arow = Q::row_bytes(static_cast<int>(ti->act), n);
            std::vector<uint8_t> w(static_cast<size_t>(nrows) * wrow);
            std::vector<uint8_t> a(static_cast<size_t>(m) * arow);
            std::vector<float> x(static_cast<size_t>(n));
            fill_iq_blocks(t, w, nrows * (n / 256), rng);
            for (int k = 0; k < m; ++k) {
                for (float& v : x) v = nd(rng);
                act->fn(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
            }
            const void* ap[8];
            for (int k = 0; k < m; ++k) ap[k] = a.data() + static_cast<size_t>(k) * arow;
            volatile float sink = 0.0f;

            auto time_us = [&](auto&& fn) {
                fn();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) fn();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            };

            const double us_base = time_us([&] {
                float o[8];
                float acc = 0.0f;
                for (int r = 0; r < nrows; ++r) {
                    const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
                    if (dot_rows) dot_rows(n, m, o, row, ap);
                    else for (int k = 0; k < m; ++k) dot1->fn(n, o + k, row, ap[k]);
                    acc += o[0];
                }
                sink = acc;
            });

            const double us_avx2 = time_us([&] {
                float o[8];
                float acc = 0.0f;
                for (int r = 0; r < nrows; ++r) {
                    const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                    P::detail::cpu_iq8_dot_rows_avx2(tid, n, m, o, row, ap);
#else
                    P::cpu_iq8_dot_rows(tid, n, m, o, row, ap);
#endif
                    acc += o[0];
                }
                sink = acc;
            });

            double us_avx512 = 0.0;
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
            if (has_avx512) {
                us_avx512 = time_us([&] {
                    float o[8];
                    float acc = 0.0f;
                    for (int r = 0; r < nrows; ++r) {
                        const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
                        P::detail::cpu_iq8_dot_rows_avx512vnni(tid, n, m, o, row, ap);
                        acc += o[0];
                    }
                    sink = acc;
                });
            }
#endif
            (void) sink;
            if (us_avx512 > 0.0) {
                std::printf(
                    "BENCH %-8s base=%7.1f us (%s)  avx2_8r=%7.1f us  avx512_8r=%7.1f us  "
                    "vs_base=%.2fx  vs_avx2=%.2fx\n",
                    ti->name, us_base, dot_rows ? "4row" : "1row", us_avx2, us_avx512, us_base / us_avx512,
                    us_avx2 / us_avx512);
            } else {
                std::printf("BENCH %-8s base=%7.1f us (%s)  avx2_8r=%7.1f us  vs_base=%.2fx\n",
                            ti->name, us_base, dot_rows ? "4row" : "1row", us_avx2, us_base / us_avx2);
            }
        }

        // Token-count crossover sweep m = 1..8 on key MoE quant formats.
        std::printf("\n--- Token-count sweep m=1..8 (n=2048, 512 rows) ---\n");
        const Q::Type kSweepTypes[] = {Q::Type::IQ3_S, Q::Type::IQ3_XXS, Q::Type::IQ4_XS, Q::Type::Q4_K};
        for (const Q::Type t : kSweepTypes) {
            const int tid = static_cast<int>(t);
            const Q::TypeInfo* ti = Q::type_info(tid);
            const Q::DotKernel* dot1 = Q::dot_kernel(t, arith);
            const Q::DotRowsFn dot_rows = P::cpu_dot_rows(t, arith);
            const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
            std::mt19937 rng(5678u + static_cast<uint32_t>(tid));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            const size_t wrow = Q::row_bytes(tid, n);
            const size_t arow = Q::row_bytes(static_cast<int>(ti->act), n);
            std::vector<uint8_t> w(static_cast<size_t>(nrows) * wrow);
            std::vector<uint8_t> a(8 * arow);
            std::vector<float> x(static_cast<size_t>(n));
            fill_iq_blocks(t, w, nrows * (n / 256), rng);
            for (int k = 0; k < 8; ++k) {
                for (float& v : x) v = nd(rng);
                act->fn(x.data(), a.data() + static_cast<size_t>(k) * arow, n);
            }
            const void* ap[8];
            for (int k = 0; k < 8; ++k) ap[k] = a.data() + static_cast<size_t>(k) * arow;
            volatile float sink = 0.0f;

            auto time_us = [&](auto&& fn) {
                fn();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 25; ++it) fn();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(t1 - t0).count() / 25;
            };

            for (int ms = 1; ms <= 8; ++ms) {
                const double us_base = time_us([&] {
                    float o[8];
                    float acc = 0.0f;
                    for (int r = 0; r < nrows; ++r) {
                        const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
                        if (ms > 1 && dot_rows) dot_rows(n, ms, o, row, ap);
                        else for (int k = 0; k < ms; ++k) dot1->fn(n, o + k, row, ap[k]);
                        acc += o[0];
                    }
                    sink = acc;
                });
                const double us_avx2 = time_us([&] {
                    float o[8];
                    float acc = 0.0f;
                    for (int r = 0; r < nrows; ++r) {
                        const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
#ifdef STRATA_POLY_HAVE_CPU_IQ8
                        P::detail::cpu_iq8_dot_rows_avx2(tid, n, ms, o, row, ap);
#else
                        P::cpu_iq8_dot_rows(tid, n, ms, o, row, ap);
#endif
                        acc += o[0];
                    }
                    sink = acc;
                });
                double us_avx512 = 0.0;
#if defined(STRATA_POLY_HAVE_CPU_IQ8) && defined(STRATA_POLY_HAVE_CPU_IQ8_AVX512VNNI)
                if (has_avx512) {
                    us_avx512 = time_us([&] {
                        float o[8];
                        float acc = 0.0f;
                        for (int r = 0; r < nrows; ++r) {
                            const uint8_t* row = w.data() + static_cast<size_t>(r) * wrow;
                            P::detail::cpu_iq8_dot_rows_avx512vnni(tid, n, ms, o, row, ap);
                            acc += o[0];
                        }
                        sink = acc;
                    });
                }
#endif
                (void) sink;
                if (us_avx512 > 0.0) {
                    std::printf("SWEEP %-8s m=%d  base=%7.1f us  avx2=%7.1f us  avx512=%7.1f us  vs_base=%.2fx  vs_avx2=%.2fx\n",
                                ti->name, ms, us_base, us_avx2, us_avx512, us_base / us_avx512, us_avx2 / us_avx512);
                } else {
                    std::printf("SWEEP %-8s m=%d  base=%7.1f us  avx2=%7.1f us  vs_base=%.2fx\n",
                                ti->name, ms, us_base, us_avx2, us_base / us_avx2);
                }
            }
        }
    }

    std::printf("poly_cpu_iq8_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
