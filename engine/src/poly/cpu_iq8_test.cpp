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

        P::cpu_iq8_override(0);
        P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false, out_ref.data());
        P::cpu_iq8_override(1);
        P::cpu_experts(workers, exps.data(), rows, rows, tid, tid, tid, n_embd, n_ff, x.data(), inf, false, out_iq8.data());
        P::cpu_iq8_override(-1);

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
