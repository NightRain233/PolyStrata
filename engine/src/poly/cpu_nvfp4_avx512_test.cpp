// src/poly/cpu_nvfp4_avx512_test.cpp - Unit and parity tests for opt-in AVX-512 VNNI multi-token NVFP4 CPU expert dots.
//
// Always verifies env parsing, default-OFF behavior, override(-1/0/1), and bitwise UE4M3 table parity for all 256
// byte values (including on non-AVX-512 / ARM64 hosts and under STRATA_FORCE_ISA=avx2).
// When cpu_nvfp4_avx512_available() is true, verifies cpu_nvfp4_avx512_rows() against both
// strata::quant::dot_kernel(Type::NVFP4) and an independent scalar reference across shapes, edge values (including
// y_s8 == -128, special UE4M3 scale bytes, and all 16 E2M1 codes), and end-to-end cpu_experts() parity.
#include "cpu_experts.hpp"
#include "cpu_nvfp4_avx512.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#define GGML_COMMON_DECL_C
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/types.hpp"

#include <algorithm>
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

constexpr int8_t kFp4Codebook[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

float ref_ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw =
        (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                   : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return raw * 0.5f;
}

float scalar_dot_nvfp4_q8_0(int n, const block_nvfp4* x, const block_q8_0* y, double* out_sum_abs = nullptr) {
    const int nb = n / QK_NVFP4;
    double sum = 0.0;
    double sum_abs = 0.0;
    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ref_ue4m3_half(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = Q::fp16_to_fp32(y[2 * ib + q8_block].d);
            int sumi = 0;
            for (int j = 0; j < QK_NVFP4_SUB / 2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx * (QK_NVFP4_SUB / 2) + j];
                sumi += static_cast<int>(y[2 * ib + q8_block].qs[q8_off + j]) * kFp4Codebook[qv & 0x0F];
                sumi += static_cast<int>(y[2 * ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB / 2]) *
                        kFp4Codebook[qv >> 4];
            }
            const double term = static_cast<double>(dy * d) * static_cast<double>(sumi);
            sum += term;
            sum_abs += std::fabs(term);
        }
    }
    if (out_sum_abs != nullptr) *out_sum_abs = sum_abs;
    return static_cast<float>(sum);
}

uint8_t random_ue4m3_scale(std::mt19937& rng) {
    // Cover subnormal, normal, zero, 0x7F, and high-bit scales in reasonable dynamic range.
    const uint32_t r = rng();
    if ((r & 0x1Fu) == 0) {
        static constexpr uint8_t kSpecial[7] = {0x00, 0x01, 0x38, 0x40, 0x7F, 0x80, 0xFF};
        return kSpecial[(r >> 5) % 7];
    }
    // Exponents 2..10 (~2^-5..2^3) keep float dot sums well-conditioned.
    const uint8_t exp = static_cast<uint8_t>(2 + (r % 9));
    const uint8_t man = static_cast<uint8_t>((r >> 8) & 0x7u);
    return static_cast<uint8_t>((exp << 3) | man);
}

void fill_nvfp4_blocks(std::vector<uint8_t>& buf, int total_blocks, std::mt19937& rng) {
    buf.resize(static_cast<size_t>(total_blocks) * sizeof(block_nvfp4));
    auto* blks = reinterpret_cast<block_nvfp4*>(buf.data());
    for (int i = 0; i < total_blocks; ++i) {
        for (int s = 0; s < 4; ++s) blks[i].d[s] = random_ue4m3_scale(rng);
        for (int j = 0; j < QK_NVFP4 / 2; ++j) blks[i].qs[j] = static_cast<uint8_t>(rng());
    }
}

void fill_q8_0_blocks(std::vector<uint8_t>& buf, int total_blocks, std::mt19937& rng) {
    buf.resize(static_cast<size_t>(total_blocks) * sizeof(block_q8_0));
    auto* blks = reinterpret_cast<block_q8_0*>(buf.data());
    for (int i = 0; i < total_blocks; ++i) {
        const float scale = (static_cast<float>((rng() % 7u) + 1u) * 0.005f) * ((rng() & 1u) ? -1.0f : 1.0f);
        blks[i].d = Q::fp32_to_fp16(scale);
        for (int j = 0; j < QK8_0; ++j) {
            blks[i].qs[j] = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
        }
    }
}

void fill_matrix_blocks(int type, int nrows, int cols, std::vector<uint8_t>& buf, std::mt19937& rng) {
    if (type == 40) {
        fill_nvfp4_blocks(buf, nrows * (cols / QK_NVFP4), rng);
    } else {
        fill_q8_0_blocks(buf, nrows * (cols / QK8_0), rng);
    }
}

bool test_env_and_override() {
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) {
        if (!P::parse_cpu_nvfp4_avx512_env(s)) {
            std::fprintf(stderr, "FAIL parse_cpu_nvfp4_avx512_env(\"%s\") returned false\n", s);
            return false;
        }
    }
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "off", "OFF", "no", "NO", "2", "-1",
        " 1", "1 ", "true ", " true", "truee", "yes!", "y", "t", "on ", "01",
    };
    for (const char* s : falsy) {
        if (P::parse_cpu_nvfp4_avx512_env(s)) {
            std::fprintf(stderr, "FAIL parse_cpu_nvfp4_avx512_env(\"%s\") returned true\n", s ? s : "(null)");
            return false;
        }
    }

    const char* cur_env = std::getenv("STRATA_POLY_CPU_NVFP4_AVX512");
    const bool expect_env = P::parse_cpu_nvfp4_avx512_env(cur_env);
    P::cpu_nvfp4_avx512_override(-1);
    if (P::cpu_nvfp4_avx512_enabled() != expect_env) {
        std::fprintf(stderr, "FAIL default cpu_nvfp4_avx512_enabled() mismatch\n");
        return false;
    }
    if (cur_env == nullptr && P::cpu_nvfp4_avx512_enabled()) {
        std::fprintf(stderr, "FAIL cpu_nvfp4_avx512_enabled() must default to false when env is unset\n");
        return false;
    }
    P::cpu_nvfp4_avx512_override(1);
    if (!P::cpu_nvfp4_avx512_enabled()) {
        std::fprintf(stderr, "FAIL override(1) did not enable\n");
        return false;
    }
    P::cpu_nvfp4_avx512_override(0);
    if (P::cpu_nvfp4_avx512_enabled()) {
        std::fprintf(stderr, "FAIL override(0) did not disable\n");
        return false;
    }
    P::cpu_nvfp4_avx512_override(-1);
    if (P::cpu_nvfp4_avx512_enabled() != expect_env) {
        std::fprintf(stderr, "FAIL override(-1) did not restore env state\n");
        return false;
    }
    std::printf("cpu_nvfp4_avx512_test: env & override checks ok\n");
    return true;
}

bool test_ue4m3_table() {
    const Q::TypeInfo* ti = Q::type_info(40);
    if (ti == nullptr || ti->type != Q::Type::NVFP4 || ti->blck != QK_NVFP4 || ti->bytes != sizeof(block_nvfp4) ||
        ti->act != Q::Type::Q8_0) {
        std::fprintf(stderr, "FAIL strata::quant::type_info(40) layout mismatch\n");
        return false;
    }

    // Check all 256 byte values against std::ldexp formula (bitwise) and against strata::quant::dequant_row(NVFP4).
    std::vector<block_nvfp4> blks(64);
    for (int i = 0; i < 64; ++i) {
        for (int s = 0; s < 4; ++s) {
            blks[static_cast<size_t>(i)].d[s] = static_cast<uint8_t>(i * 4 + s);
        }
        // Code 1 in every low nibble (kFp4Codebook[1] == 1) so dequantized element 0 of each sub-block equals ue4m3/2.
        std::memset(blks[static_cast<size_t>(i)].qs, 0x11, sizeof(blks[static_cast<size_t>(i)].qs));
    }
    std::vector<float> deq(64 * QK_NVFP4, 0.0f);
    if (!Q::dequant_row(Q::Type::NVFP4, blks.data(), deq.data(), static_cast<int64_t>(deq.size()))) {
        std::fprintf(stderr, "FAIL strata::quant::dequant_row(NVFP4) returned false\n");
        return false;
    }

    for (int x = 0; x < 256; ++x) {
        const float got = P::nvfp4_ue4m3_half_constexpr(static_cast<uint8_t>(x));
        const float ref = ref_ue4m3_half(static_cast<uint8_t>(x));
        const float dq = deq[static_cast<size_t>(x) * QK_NVFP4_SUB];
        if (std::memcmp(&got, &ref, sizeof(float)) != 0 || std::memcmp(&got, &dq, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL ue4m3[0x%02X]: constexpr=%.9g ldexp=%.9g dequant=%.9g\n", x, got, ref, dq);
            return false;
        }
    }
    std::printf("cpu_nvfp4_avx512_test: ue4m3 256-entry bitwise parity ok\n");
    return true;
}

bool test_rows_parity() {
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot1 = Q::dot_kernel(Q::Type::NVFP4, arith);
    const Q::ActKernel* act = Q::act_kernel(Q::Type::Q8_0, arith);
    if (!dot1 || !act) {
        std::fprintf(stderr, "FAIL missing NVFP4 dot or Q8_0 act kernel\n");
        return false;
    }

    std::mt19937 rng(0x4F504634u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double worst_rel_dot = 0.0;
    double worst_rel_scalar = 0.0;
    size_t total_checks = 0;

    for (const int n : {64, 512, 2048, 2112, 4096, 8192}) {
        const int max_nr = 32;
        const int max_m = 16;
        const size_t w_row = Q::row_bytes(40, n);
        const size_t a_row = Q::row_bytes(static_cast<int>(Q::Type::Q8_0), n);

        std::vector<uint8_t> w;
        fill_nvfp4_blocks(w, max_nr * (n / QK_NVFP4), rng);

        std::vector<uint8_t> a(static_cast<size_t>(max_m) * a_row);
        std::vector<float> xf(static_cast<size_t>(n));
        const void* ap[16];
        for (int k = 0; k < max_m; ++k) {
            for (float& v : xf) v = nd(rng) * ((k % 3 == 0) ? 3.0f : 1.0f);
            act->fn(xf.data(), a.data() + static_cast<size_t>(k) * a_row, n);
            ap[k] = a.data() + static_cast<size_t>(k) * a_row;
        }

        // Precompute references for all (max_nr, max_m) pairs at this n.
        std::vector<float> ref_dot(static_cast<size_t>(max_nr * max_m));
        std::vector<float> ref_sca(static_cast<size_t>(max_nr * max_m));
        std::vector<double> ref_sabs(static_cast<size_t>(max_nr * max_m));
        for (int r = 0; r < max_nr; ++r) {
            const uint8_t* wr = w.data() + static_cast<size_t>(r) * w_row;
            for (int k = 0; k < max_m; ++k) {
                float s1 = 0.0f;
                dot1->fn(n, &s1, wr, ap[k]);
                ref_dot[static_cast<size_t>(r * max_m + k)] = s1;
                double sabs = 0.0;
                ref_sca[static_cast<size_t>(r * max_m + k)] = scalar_dot_nvfp4_q8_0(
                    n, reinterpret_cast<const block_nvfp4*>(wr), reinterpret_cast<const block_q8_0*>(ap[k]), &sabs);
                ref_sabs[static_cast<size_t>(r * max_m + k)] = sabs;
            }
        }

        for (const int nr : {1, 3, 4, 32}) {
            for (const int m : {1, 2, 3, 4, 7, 8, 15, 16}) {
                // Test both padded stride (16) with guard canaries and tight stride (m).
                for (const int stride : {16, m}) {
                    constexpr float kCanary = -123456.75f;
                    std::vector<float> out(static_cast<size_t>(nr * stride), kCanary);
                    P::cpu_nvfp4_avx512_rows(n, nr, m, out.data(), stride, w.data(), w_row, ap);
                    for (int r = 0; r < nr; ++r) {
                        for (int k = 0; k < m; ++k) {
                            const float got = out[static_cast<size_t>(r * stride + k)];
                            const float rd = ref_dot[static_cast<size_t>(r * max_m + k)];
                            const float rs = ref_sca[static_cast<size_t>(r * max_m + k)];
                            const double sabs = ref_sabs[static_cast<size_t>(r * max_m + k)];
                            const float tol = 1e-5f * std::max(1.0f, static_cast<float>(sabs)) + 1e-5f;
                            const float err_d = std::fabs(got - rd);
                            const float err_s = std::fabs(got - rs);
                            if (!std::isfinite(got) || err_d > tol || err_s > tol) {
                                std::fprintf(stderr,
                                             "FAIL rows parity n=%d nr=%d m=%d stride=%d (r=%d,k=%d): "
                                             "got=%.7g dot=%.7g scalar=%.7g sum_abs=%.7g tol=%.3e\n",
                                             n, nr, m, stride, r, k, got, rd, rs, sabs, tol);
                                return false;
                            }
                            const double denom = std::max(1.0, sabs);
                            worst_rel_dot = std::max(worst_rel_dot, static_cast<double>(err_d) / denom);
                            worst_rel_scalar = std::max(worst_rel_scalar, static_cast<double>(err_s) / denom);
                            ++total_checks;
                        }
                        for (int k = m; k < stride; ++k) {
                            if (out[static_cast<size_t>(r * stride + k)] != kCanary) {
                                std::fprintf(stderr, "FAIL stride overwrite n=%d nr=%d m=%d stride=%d (r=%d,k=%d)\n",
                                             n, nr, m, stride, r, k);
                                return false;
                            }
                        }
                    }
                    if (stride == m) break;
                }
            }
        }
    }
    std::printf("cpu_nvfp4_avx512_test: rows parity ok (checks=%zu worst_rel_dot=%.2e worst_rel_scalar=%.2e)\n",
                total_checks, worst_rel_dot, worst_rel_scalar);
    return true;
}

bool test_edge_values() {
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot1 = Q::dot_kernel(Q::Type::NVFP4, arith);
    if (!dot1) return false;

    // 4 blocks = 256 values covering all 16 codes 0..15 in both low & high nibbles and all special d bytes.
    const int n = 256;
    const int nb = n / QK_NVFP4;
    const int nr = 4;
    const int m = 8;
    const size_t w_row = static_cast<size_t>(nb) * sizeof(block_nvfp4);
    std::vector<block_nvfp4> w(static_cast<size_t>(nr * nb));
    static constexpr uint8_t kEdgeScales[8] = {0x00, 0x7F, 0x80, 0xFF, 0x01, 0x38, 0x40, 0x7E};

    for (int r = 0; r < nr; ++r) {
        for (int ib = 0; ib < nb; ++ib) {
            block_nvfp4& blk = w[static_cast<size_t>(r * nb + ib)];
            for (int s = 0; s < 4; ++s) {
                blk.d[s] = kEdgeScales[(r * 4 + ib * 3 + s) % 8];
            }
            for (int j = 0; j < QK_NVFP4 / 2; ++j) {
                const uint8_t lo = static_cast<uint8_t>((r + ib + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((15 - ((r + ib + j) & 0x0Fu)) & 0x0Fu);
                blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    // Build synthetic Q8_0 activations:
    //   k = 0..3: extreme [-127, 127] (valid for both stock dot_kernel and scalar reference)
    //   k = 4..7: includes y_s8 == -128 (bias-12 VNNI must match exact mathematical scalar reference without overflow)
    std::vector<block_q8_0> q8(static_cast<size_t>(m * 2 * nb));
    const void* ap[8];
    const uint16_t d_f16[4] = {
        Q::fp32_to_fp16(0.015625f),
        Q::fp32_to_fp16(-0.03125f),
        Q::fp32_to_fp16(0.0625f),
        Q::fp32_to_fp16(0.0f),
    };
    for (int k = 0; k < m; ++k) {
        ap[k] = q8.data() + static_cast<size_t>(k * 2 * nb);
        for (int b = 0; b < 2 * nb; ++b) {
            block_q8_0& blk = q8[static_cast<size_t>(k * 2 * nb + b)];
            blk.d = d_f16[(k + b) % 4];
            for (int j = 0; j < QK8_0; ++j) {
                if (k < 4) {
                    const int sel = (j + k + b) % 4;
                    blk.qs[j] = static_cast<int8_t>(sel == 0 ? 127 : (sel == 1 ? -127 : (sel == 2 ? 1 : 0)));
                } else if (k < 6) {
                    blk.qs[j] = static_cast<int8_t>(-128);
                } else {
                    const int sel = (j + k + b) % 4;
                    blk.qs[j] = static_cast<int8_t>(sel == 0 ? -128 : (sel == 1 ? 127 : (sel == 2 ? -127 : 0)));
                }
            }
        }
    }

    std::vector<float> out(static_cast<size_t>(nr * m), 0.0f);
    P::cpu_nvfp4_avx512_rows(n, nr, m, out.data(), m, reinterpret_cast<const uint8_t*>(w.data()), w_row, ap);
    for (int r = 0; r < nr; ++r) {
        const block_nvfp4* wr = w.data() + static_cast<size_t>(r * nb);
        for (int k = 0; k < m; ++k) {
            const float got = out[static_cast<size_t>(r * m + k)];
            double sabs = 0.0;
            const float rs = scalar_dot_nvfp4_q8_0(n, wr, reinterpret_cast<const block_q8_0*>(ap[k]), &sabs);
            const float tol = 1e-5f * std::max(1.0f, static_cast<float>(sabs)) + 1e-5f;
            if (!std::isfinite(got) || std::fabs(got - rs) > tol) {
                std::fprintf(stderr, "FAIL edge value (r=%d,k=%d): got=%.7g scalar=%.7g sum_abs=%.7g tol=%.3e\n",
                             r, k, got, rs, sabs, tol);
                return false;
            }
            if (k < 4) {
                float rd = 0.0f;
                dot1->fn(n, &rd, wr, ap[k]);
                if (std::fabs(got - rd) > tol) {
                    std::fprintf(stderr, "FAIL edge value vs dot_kernel (r=%d,k=%d): got=%.7g dot=%.7g tol=%.3e\n",
                                 r, k, got, rd, tol);
                    return false;
                }
            }
        }
    }
    std::printf("cpu_nvfp4_avx512_test: edge values (y=-128, d=0x00/0x7F/0x80/0xFF, 16 codes) ok\n");
    return true;
}

bool test_cpu_experts_e2e() {
    P::Workers workers(4);
    struct E2eCase {
        int n_embd;
        int n_ff;
        int gu_type;
        int u_type;
        int d_type;
    };
    const E2eCase cases[] = {
        {256, 128, 40, 40, 40},
        {2048, 512, 40, 40, 40},
        {4096, 128, 40, 40, 40},  // multi-K-tile (2 x 2048)
        {256, 128, 40, 8, 40},    // mixed quantization: NVFP4 gate + Q8_0 up + NVFP4 down
        {256, 128, 8, 40, 40},    // mixed quantization: Q8_0 gate + NVFP4 up + NVFP4 down
    };
    const float inf = std::numeric_limits<float>::infinity();

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const E2eCase c = cases[ci];
        std::mt19937 rng(0xE2E00000u + static_cast<uint32_t>(ci * 97 + c.n_embd));
        std::normal_distribution<float> nd(0.0f, 0.5f);

        // Two distinct experts so tokens exercise both shared-expert multi-token batches and split batches.
        std::vector<uint8_t> wg[2], wu[2], wd[2];
        for (int e = 0; e < 2; ++e) {
            fill_matrix_blocks(c.gu_type, c.n_ff, c.n_embd, wg[e], rng);
            fill_matrix_blocks(c.u_type, c.n_ff, c.n_embd, wu[e], rng);
            fill_matrix_blocks(c.d_type, c.n_embd, c.n_ff, wd[e], rng);
        }

        for (const int rows : {1, 3, 8}) {
            std::vector<float> x(static_cast<size_t>(rows * c.n_embd));
            for (float& v : x) v = nd(rng);

            std::vector<P::CpuExpert> exps;
            exps.reserve(static_cast<size_t>(rows * 2));
            for (int r = 0; r < rows; ++r) {
                P::CpuExpert e0{};
                e0.gate = wg[0].data();
                e0.up = wu[0].data();
                e0.down = wd[0].data();
                e0.weight = 0.6f;
                e0.row = r;
                // Keep gate/up products within realistic FFN dynamic range so intermediate Q8_0 FP16 scales never overflow.
                e0.gate_scale = (c.gu_type == 40) ? 0.005f : 0.75f;
                e0.up_scale = (c.u_type == 40) ? 0.008f : 1.25f;
                exps.push_back(e0);

                if (r % 2 == 0) {
                    P::CpuExpert e1{};
                    e1.gate = wg[1].data();
                    e1.up = wu[1].data();
                    e1.down = wd[1].data();
                    e1.weight = 0.4f;
                    e1.row = r;
                    e1.gate_scale = (c.gu_type == 40) ? 0.007f : 1.1f;
                    e1.up_scale = (c.u_type == 40) ? 0.006f : 0.9f;
                    exps.push_back(e1);
                }
            }

            std::vector<float> out_ref(static_cast<size_t>(rows * c.n_embd), 0.0f);
            std::vector<float> out_opt(static_cast<size_t>(rows * c.n_embd), 0.0f);

            P::cpu_nvfp4_avx512_override(0);
            P::cpu_experts(workers, exps.data(), static_cast<int>(exps.size()), rows, c.gu_type, c.u_type, c.d_type,
                           c.n_embd, c.n_ff, x.data(), inf, false, out_ref.data());
            P::cpu_nvfp4_avx512_override(1);
            P::cpu_experts(workers, exps.data(), static_cast<int>(exps.size()), rows, c.gu_type, c.u_type, c.d_type,
                           c.n_embd, c.n_ff, x.data(), inf, false, out_opt.data());
            P::cpu_nvfp4_avx512_override(-1);

            double max_abs = 0.0, sq_diff = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                const double r = static_cast<double>(out_ref[i]);
                const double g = static_cast<double>(out_opt[i]);
                if (!std::isfinite(r) || !std::isfinite(g)) {
                    std::fprintf(stderr,
                                 "FAIL cpu_experts e2e non-finite (%dx%d types=%d/%d/%d rows=%d idx=%zu ref=%.7g opt=%.7g)\n",
                                 c.n_embd, c.n_ff, c.gu_type, c.u_type, c.d_type, rows, i, r, g);
                    return false;
                }
                const double ad = std::fabs(r - g);
                max_abs = std::max(max_abs, ad);
                sq_diff += ad * ad;
                sq_ref += r * r;
            }
            const double l2_rel = (sq_ref > 0.0) ? std::sqrt(sq_diff / sq_ref) : std::sqrt(sq_diff);
            if (l2_rel > 1e-4) {
                std::fprintf(stderr,
                             "FAIL cpu_experts e2e (%dx%d types=%d/%d/%d rows=%d): max_abs=%.2e l2_rel=%.2e\n",
                             c.n_embd, c.n_ff, c.gu_type, c.u_type, c.d_type, rows, max_abs, l2_rel);
                return false;
            }
            std::printf(
                "cpu_nvfp4_avx512_test: cpu_experts e2e (%dx%d types=%d/%d/%d rows=%d) max_abs=%.2e l2_rel=%.2e ok\n",
                c.n_embd, c.n_ff, c.gu_type, c.u_type, c.d_type, rows, max_abs, l2_rel);
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!test_env_and_override()) return 1;
    if (!test_ue4m3_table()) return 1;

    const char* force_isa = std::getenv("STRATA_FORCE_ISA");
    if (force_isa && (std::strcmp(force_isa, "avx2") == 0 || std::strcmp(force_isa, "avx") == 0 ||
                      std::strcmp(force_isa, "sse") == 0)) {
        if (P::cpu_nvfp4_avx512_available()) {
            std::fprintf(stderr, "FAIL cpu_nvfp4_avx512_available() must be false under STRATA_FORCE_ISA=%s\n",
                         force_isa);
            return 1;
        }
    }

    if (!P::cpu_nvfp4_avx512_available()) {
        std::printf("cpu_nvfp4_avx512_test: AVX-512 VNNI kernel unavailable (isa=%s); pure-C++ checks passed\n",
                    Q::isa_name(Q::best_isa()));
        return 0;
    }

    std::printf("cpu_nvfp4_avx512_test: AVX-512 VNNI kernel available (isa=%s)\n", Q::isa_name(Q::best_isa()));
    if (!test_rows_parity()) return 1;
    if (!test_edge_values()) return 1;
    if (!test_cpu_experts_e2e()) return 1;
    std::printf("cpu_nvfp4_avx512_test: ALL PASS\n");
    return 0;
}
