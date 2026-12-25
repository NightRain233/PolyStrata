// src/poly/cpu_nemo_test.cpp - Deterministic unit tests for Poly-owned NemoChonk CPU kernels:
//   1. 0-ULP bit-identity of dense x4, exact zero-skipping sparse x4 (85% zeros, 100% zeros, 0% zeros),
//      and exact zero-skipping 1-row dot vs strata::quant::dot_kernel across IQ2_XXS, IQ1_S, IQ2_XS, IQ2_S,
//      Q2_K, and MXFP4 (including odd MXFP4 block counts).
//   2. Vectorized AVX2 sqrelu accuracy vs std::tanhf + exact 0.0f for negative/zero inputs.
//   3. Hybrid CPU slot discovery & worker_cpu_order() sanity (Linux & Windows).
#include "cpu_experts.hpp"
#include "cpu_nemo_avx2.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;
namespace P = strata::poly;

namespace {

uint16_t scale_half(std::mt19937& rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
}

void fill_blocks(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    const Q::TypeInfo* ti = Q::type_info(static_cast<int>(t));
    for (int i = 0; i < blocks; ++i) {
        uint8_t* b = w.data() + static_cast<size_t>(i) * ti->bytes;
        auto put = [&](size_t at) {
            const uint16_t h = scale_half(rng);
            std::memcpy(b + at, &h, 2);
        };
        switch (t) {
            case Q::Type::IQ2_XXS:
            case Q::Type::IQ1_S:
            case Q::Type::IQ2_XS:
            case Q::Type::IQ2_S:
                put(0);
                break;
            case Q::Type::Q2_K:
                put(80);
                put(82);
                break;
            case Q::Type::MXFP4:
                b[0] = static_cast<uint8_t>(118 + rng() % 18);
                break;
            default:
                break;
        }
    }
}

bool test_quant_types() {
    if (!Q::isa_ok(Q::Isa::Avx2)) {
        std::printf("cpu_nemo_test: no AVX2 on this CPU, skipping SIMD dot parity\n");
        return true;
    }
    const Q::Type types[] = {Q::Type::IQ2_XXS, Q::Type::IQ1_S, Q::Type::IQ2_XS,
                             Q::Type::IQ2_S,   Q::Type::Q2_K,  Q::Type::MXFP4};
    int failed = 0;
    for (Q::Type t : types) {
        const int tid = static_cast<int>(t);
        const Q::TypeInfo* ti = Q::type_info(tid);
        if (!P::cpu_nemo_x4_supported(tid)) {
            std::fprintf(stderr, "cpu_nemo_test: FAIL %s not supported by cpu_nemo_x4_supported\n", ti->name);
            return false;
        }
        const Q::DotKernel* ref = Q::dot_kernel(t, Q::default_arith());
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        if (!ref || !act) {
            std::fprintf(stderr, "cpu_nemo_test: FAIL missing ref/act for %s\n", ti->name);
            return false;
        }
        std::mt19937 rng(0x4E656Du + static_cast<uint32_t>(tid));
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<int> widths = (t == Q::Type::MXFP4) ? std::vector<int>{96, 256, 768, 4096}
                                                        : std::vector<int>{256, 768, 4096};
        int diff_dense = 0, diff_sp4 = 0, diff_sp1 = 0, total = 0;
        for (int n : widths) {
            const int blocks = n / ti->blck;
            const size_t row_b = Q::row_bytes(tid, n);
            const size_t arow_b = Q::row_bytes(static_cast<int>(ti->act), n);
            std::vector<uint8_t> w(4 * row_b), a(arow_b);
            std::vector<float> x(static_cast<size_t>(n));
            // Sparsity patterns: 0 = dense, 1 = 85% zero (sqrelu-like), 2 = 97% zero (whole blocks zero), 3 = 100% zero
            for (int mode = 0; mode < 4; ++mode) {
                for (int trial = 0; trial < 12; ++trial) {
                    fill_blocks(t, w, 4 * blocks, rng);
                    for (int i = 0; i < n; ++i) {
                        if (mode == 3) {
                            x[i] = 0.0f;
                        } else if (mode == 2) {
                            x[i] = ((i / 64) % 11 == (trial % 11) && (rng() % 4 == 0)) ? std::fabs(nd(rng)) : 0.0f;
                        } else if (mode == 1) {
                            x[i] = (rng() % 100 < 15) ? std::fabs(nd(rng)) : 0.0f;
                        } else {
                            x[i] = nd(rng);
                        }
                    }
                    act->fn(x.data(), a.data(), n);
                    P::ActSparseMask mask{};
                    if (ti->act == Q::Type::Q8_K) P::build_act_sparse_mask_q8_k(a.data(), n, mask);
                    else P::build_act_sparse_mask_q8_0(a.data(), n, mask);
                    if (!mask.valid) {
                        std::fprintf(stderr, "cpu_nemo_test: FAIL invalid mask for %s n=%d\n", ti->name, n);
                        return false;
                    }
                    float ref4[4], d4[4], sp4[4];
                    for (int r = 0; r < 4; ++r) ref->fn(n, &ref4[r], w.data() + static_cast<size_t>(r) * row_b, a.data());
                    P::cpu_nemo_dot_x4(tid, n, d4, w.data(), row_b, a.data(), nullptr);
                    P::cpu_nemo_dot_x4(tid, n, sp4, w.data(), row_b, a.data(), &mask);
                    for (int r = 0; r < 4; ++r, ++total) {
                        float sp1 = 0.0f;
                        P::cpu_nemo_dot_1_sparse(tid, n, &sp1, w.data() + static_cast<size_t>(r) * row_b, a.data(), mask);
                        auto eq = [](float u, float v) {
                            if (u == 0.0f && v == 0.0f) return true;  // allow +0.0 vs -0.0 when all-zero
                            return std::memcmp(&u, &v, sizeof(float)) == 0;
                        };
                        if (!eq(d4[r], ref4[r])) ++diff_dense;
                        if (!eq(sp4[r], ref4[r])) ++diff_sp4;
                        if (!eq(sp1, ref4[r])) ++diff_sp1;
                    }
                }
            }
        }
        const bool ok = (diff_dense == 0 && diff_sp4 == 0 && diff_sp1 == 0);
        std::printf("cpu_nemo_test: %-8s dense_x4=%d sparse_x4=%d sparse_1=%d / %d diffs (%s)\n",
                    ti->name, diff_dense, diff_sp4, diff_sp1, total, ok ? "PASS" : "FAIL");
        if (!ok) ++failed;
    }
    return failed == 0;
}

bool test_sqrelu() {
    std::mt19937 rng(0x517265u);
    std::uniform_real_distribution<float> ud(-40.0f, 40.0f);
    for (int span : {1, 7, 8, 15, 32, 64}) {
        std::vector<float> in(static_cast<size_t>(span)), got(static_cast<size_t>(span));
        for (int i = 0; i < span; ++i) in[i] = (i % 5 == 0) ? -std::fabs(ud(rng)) : ud(rng);
        in[0] = 0.0f;
        const float scale = 1.0f, limit = 16.0f;
        P::cpu_nemo_sqrelu(span, in.data(), scale, limit, got.data());
        float max_rel = 0.0f;
        for (int i = 0; i < span; ++i) {
            const float s = in[i] * scale;
            const float t = std::tanh(s / limit);
            const float z = t > 0.0f ? t * limit : 0.0f;
            const float want = z * z;
            if (s <= 0.0f && got[i] != 0.0f) {
                std::fprintf(stderr, "cpu_nemo_test: FAIL sqrelu non-zero for s=%g: got=%g\n", s, got[i]);
                return false;
            }
            const float err = std::fabs(got[i] - want);
            const float rel = want > 1e-6f ? err / want : err;
            if (rel > max_rel) max_rel = rel;
        }
        if (max_rel > 2e-5f) {
            std::fprintf(stderr, "cpu_nemo_test: FAIL sqrelu span=%d max_rel=%g\n", span, max_rel);
            return false;
        }
    }
    std::printf("cpu_nemo_test: sqrelu AVX2 parity PASS (max_rel <= 2e-5, exact 0 on <=0)\n");
    return true;
}

bool test_cpu_slots() {
    const auto slots = P::cpu_slots();
    const auto order = P::worker_cpu_order(slots);
    int n_p = 0, n_e = 0;
    for (const auto& s : slots) {
        if (s.efficient) ++n_e;
        else ++n_p;
    }
    std::printf("cpu_nemo_test: cpu_slots=%zu (P-threads=%d, E-threads=%d), worker_order=%zu\n",
                slots.size(), n_p, n_e, order.size());
#if defined(_WIN32) || defined(__linux__)
    if (slots.empty() || order.size() != slots.size()) {
        std::fprintf(stderr, "cpu_nemo_test: FAIL cpu_slots empty or worker_cpu_order mismatch\n");
        return false;
    }
#endif
    return true;
}

bool test_iq1_s_rows() {
    if (!Q::isa_ok(Q::Isa::Avx2)) return true;
    const Q::Type t = Q::Type::IQ1_S;
    const int tid = static_cast<int>(t);
    const Q::TypeInfo* ti = Q::type_info(tid);
    const Q::DotKernel* ref = Q::dot_kernel(t, Q::default_arith());
    const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
    if (!ref || !act) return false;
    std::mt19937 rng(0x1915u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    int diffs = 0, total = 0;
    for (int n : {256, 768, 4096}) {
        const int blocks = n / ti->blck;
        const size_t row_b = Q::row_bytes(tid, n);
        const size_t arow_b = Q::row_bytes(static_cast<int>(ti->act), n);
        std::vector<uint8_t> w(row_b);
        fill_blocks(t, w, blocks, rng);
        for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16}) {
            std::vector<uint8_t> acts(static_cast<size_t>(m) * arow_b);
            std::vector<const void*> aptrs(static_cast<size_t>(m));
            std::vector<float> x(static_cast<size_t>(n));
            for (int k = 0; k < m; ++k) {
                for (int i = 0; i < n; ++i) x[i] = (rng() % 100 < 20) ? std::fabs(nd(rng)) : 0.0f;
                act->fn(x.data(), acts.data() + static_cast<size_t>(k) * arow_b, n);
                aptrs[static_cast<size_t>(k)] = acts.data() + static_cast<size_t>(k) * arow_b;
            }
            std::vector<float> got(static_cast<size_t>(m), 0.0f), want(static_cast<size_t>(m), 0.0f);
            P::cpu_nemo_dot_iq1_s_rows(n, m, got.data(), w.data(), aptrs.data());
            for (int k = 0; k < m; ++k, ++total) {
                ref->fn(n, &want[static_cast<size_t>(k)], w.data(), aptrs[static_cast<size_t>(k)]);
                const float u = got[static_cast<size_t>(k)], v = want[static_cast<size_t>(k)];
                if (!(u == 0.0f && v == 0.0f) && std::memcmp(&u, &v, sizeof(float)) != 0) ++diffs;
            }
        }
    }
    std::printf("cpu_nemo_test: IQ1_S multi-row (m=1..16) diffs=%d / %d (%s)\n", diffs, total, diffs == 0 ? "PASS" : "FAIL");
    return diffs == 0;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_quant_types();
    ok &= test_iq1_s_rows();
    ok &= test_sqrelu();
    ok &= test_cpu_slots();
    std::printf("cpu_nemo_test: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
