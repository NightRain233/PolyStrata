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
