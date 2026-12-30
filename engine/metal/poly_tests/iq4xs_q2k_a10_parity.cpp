// poly_tests/iq4xs_q2k_a10_parity.cpp - Numerical parity + same-window A/B microbenchmark for
// Apple10 Metal grouped MoE IQ4_XS (t==23) & Q2_K (t==10) kernels and CPU SME NEON Q2_K dequant.
#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#if defined(STRATA_HAS_METAL_SME)
#include "cpu_experts_sme.hpp"
#include <arm_neon.h>
#endif
#include "ggml.h"
#include "strata/gpu/metal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace q = strata::quant;
using Clock = std::chrono::steady_clock;

namespace {

struct ErrStats {
    float max_abs = 0.0f;
    double cos = 1.0;
    int non_finite = 0;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.non_finite;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > st.max_abs) st.max_abs = d;
        dot += double(got[i]) * double(ref[i]);
        ng += double(got[i]) * double(got[i]);
        nr += double(ref[i]) * double(ref[i]);
    }
    if (ng > 0.0 && nr > 0.0) st.cos = dot / (std::sqrt(ng) * std::sqrt(nr));
    else if (ng == 0.0 && nr == 0.0) st.cos = 1.0;
    else st.cos = 0.0;
    return st;
}

double median_val(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::vector<uint8_t> make_quant_experts(int type_id, int n_exp, int ni, int no, uint32_t seed,
                                        bool stress_q2k_dmin = false) {
    const ggml_type gt = static_cast<ggml_type>(type_id);
    ggml_quantize_init(gt);
    const size_t exp_bytes = k::native_mmvq_weight_bytes(type_id, ni, no);
    std::vector<uint8_t> buf(size_t(n_exp) * exp_bytes);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> imp(size_t(ni), 1.0f);
    // Generate 1 base expert per unique index (up to n_exp) with realistic asymmetric shifts for Q2_K dmin.
    std::vector<float> wf(size_t(no) * size_t(ni));
    for (int e = 0; e < n_exp; ++e) {
        const float bias = (type_id == (int) q::Type::Q2_K)
                               ? (stress_q2k_dmin ? (0.45f + 0.07f * float(e)) : (0.12f * std::sin(float(e + 1))))
                               : 0.0f;
        for (size_t i = 0; i < wf.size(); ++i) {
            wf[i] = nd(rng) + bias;
        }
        ggml_quantize_chunk(gt, wf.data(), buf.data() + size_t(e) * exp_bytes, 0, no, ni, imp.data());
    }
    if (type_id == (int) q::Type::Q2_K && stress_q2k_dmin) {
        // Explicitly stamp varied high/low scale nibbles and non-zero dmin on first 32 blocks of expert 0.
        const size_t nblk = std::min<size_t>(exp_bytes / 84, 32);
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = buf.data() + b * 84;
            for (int is = 0; is < 16; ++is) {
                const uint8_t sc = uint8_t(((b + is) % 15) + 1);
                const uint8_t mn = uint8_t(((b * 3 + is * 5) % 15) + 1);
                blk[is] = uint8_t((mn << 4) | sc);
            }
            const uint16_t d_h = q::fp32_to_fp16(0.08f + 0.01f * float(b % 7));
            const uint16_t dm_h = q::fp32_to_fp16(0.15f + 0.02f * float(b % 5));
            std::memcpy(blk + 80, &d_h, 2);
            std::memcpy(blk + 82, &dm_h, 2);
        }
    }
    return buf;
}

void verify_q2k_has_nonzero_dmin(const std::vector<uint8_t>& buf, int& nz_dmin, int& nz_min_nibble) {
    nz_dmin = 0;
    nz_min_nibble = 0;
    const size_t nblk = buf.size() / 84;
    for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = buf.data() + b * 84;
        uint16_t dm_h = 0;
        std::memcpy(&dm_h, blk + 82, 2);
        if (std::fabs(q::fp16_to_fp32(dm_h)) > 1e-6f) ++nz_dmin;
        for (int is = 0; is < 16; ++is) {
            if ((blk[is] >> 4) != 0) ++nz_min_nibble;
        }
    }
}

std::vector<float> decode_q8_1_rows(const std::vector<uint8_t>& qb, int ni, int rows) {
    std::vector<float> x(size_t(rows) * size_t(ni));
    const size_t row_b = k::native_q8_1_bytes(ni);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = qb.data() + size_t(r) * row_b;
        for (int b = 0; b < ni / 32; ++b) {
            uint16_t d_h = 0;
            std::memcpy(&d_h, rp + size_t(b) * 36, 2);
            const float d = q::fp16_to_fp32(d_h);
            const int8_t* qs = reinterpret_cast<const int8_t*>(rp + size_t(b) * 36 + 4);
            for (int j = 0; j < 32; ++j) {
                x[size_t(r) * size_t(ni) + size_t(b) * 32 + size_t(j)] = d * float(qs[j]);
            }
        }
    }
    return x;
}

std::vector<float> cpu_ref_mmvq_ids(int type_id, const std::vector<uint8_t>& w_all, int n_exp,
                                    const std::vector<float>& x_q8, const std::vector<int32_t>& ids,
                                    int ni, int no, int every) {
    const int count = int(ids.size());
    const size_t row_b = q::row_bytes(type_id, ni);
    const size_t exp_b = size_t(no) * row_b;
    // Dequantize each unique active expert once.
    std::vector<std::vector<float>> w_dec(static_cast<size_t>(n_exp));
    for (int id : ids) {
        if (id >= 0 && id < n_exp && w_dec[size_t(id)].empty()) {
            w_dec[size_t(id)].resize(size_t(no) * size_t(ni));
            const uint8_t* ep = w_all.data() + size_t(id) * exp_b;
            for (int o = 0; o < no; ++o) {
                q::dequant_row(static_cast<q::Type>(type_id), ep + size_t(o) * row_b,
                               w_dec[size_t(id)].data() + size_t(o) * size_t(ni), ni);
            }
        }
    }
    std::vector<float> y(size_t(count) * size_t(no), 0.0f);
    for (int s = 0; s < count; ++s) {
        const int id = ids[size_t(s)];
        if (id < 0) continue;
        const float* xr = x_q8.data() + size_t(s / every) * size_t(ni);
        const float* wd = w_dec[size_t(id)].data();
        float* yr = y.data() + size_t(s) * size_t(no);
        for (int o = 0; o < no; ++o) {
            const float* wr = wd + size_t(o) * size_t(ni);
            double acc = 0.0;
            for (int i = 0; i < ni; ++i) acc += double(wr[i]) * double(xr[i]);
            yr[o] = float(acc);
        }
    }
    return y;
}

int run_gpu_parity(g::Stream stream) {
    std::printf("=== Section 1: Metal GPU Parity (IQ4_XS & Q2_K poly_mul_*_k1g_mma vs Scalar GPU & CPU Ref) ===\n");
    int failures = 0;
    g::metal::set_optimize(true);

    const int dedup_max = p::metal_detail::metal_dedup_max_count();
    std::printf("  Host GPU: %s (apple10=%d, cores=%d, dedup_max=%d)\n",
                p::metal_detail::hw_topo().device_name.c_str(),
                int(p::metal_detail::hw_topo().is_apple10),
                p::metal_detail::hw_topo().gpu_cores, dedup_max);

    struct Shape { int ni, no; bool test_every_gt1; };
    const Shape shapes[] = {
        {2048,  512, true},
        { 512, 2048, true},
        {2048, 1024, false},
        {2048,  520, false},  // non-32-multiple edge
        {2048,  517, false},  // non-8-multiple edge
    };
    const int ms[] = {1, 2, 3, 4, 8, 12};

    for (int type_id : {(int) q::Type::IQ4_XS, (int) q::Type::Q2_K}) {
        const char* tname = (type_id == (int) q::Type::IQ4_XS) ? "IQ4_XS" : "Q2_K";
        float worst_vs_gpu = 0.0f, worst_vs_cpu = 0.0f;
        double min_cos_gpu = 1.0, min_cos_cpu = 1.0;
        int cases = 0;

        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
            const int ni = shapes[si].ni;
            const int no = shapes[si].no;
            const int max_exp = 10;
            const size_t exp_bytes = k::native_mmvq_weight_bytes(type_id, ni, no);
            const bool stress_dmin = (type_id == (int) q::Type::Q2_K) && (si == 0 || si == 3);
            auto w_host = make_quant_experts(type_id, max_exp, ni, no, 1000u + uint32_t(type_id * 31 + si * 7), stress_dmin);

            if (type_id == (int) q::Type::Q2_K && si == 0) {
                int nz_dm = 0, nz_mn = 0;
                verify_q2k_has_nonzero_dmin(w_host, nz_dm, nz_mn);
                std::printf("  Q2_K weights check (%dx%d): nonzero_dmin_blocks=%d, nonzero_min_nibbles=%d %s\n",
                            ni, no, nz_dm, nz_mn, (nz_dm > 0 && nz_mn > 0) ? "[OK]" : "[FAIL]");
                if (nz_dm == 0 || nz_mn == 0) ++failures;
            }

            Buffer dw(w_host.size());
            dw.put(w_host.data(), w_host.size());
            std::vector<const void*> table(static_cast<size_t>(max_exp));
            for (int e = 0; e < max_exp; ++e) {
                table[size_t(e)] = static_cast<const uint8_t*>(dw.ptr) + size_t(e) * exp_bytes;
            }
            Buffer dtab(table.size() * sizeof(void*));
            dtab.put(table.data(), table.size() * sizeof(void*));

            for (int m : ms) {
                const int n_exp = std::min(max_exp, std::max(1, dedup_max / m));
                const int count = n_exp * m;
                if (count < 2) continue;

                // Interleaved MoE routing: token t picks experts 0..n_exp-1 -> each expert gets m slots.
                std::vector<int32_t> ids(static_cast<size_t>(count));
                for (int t = 0; t < m; ++t) {
                    for (int e = 0; e < n_exp; ++e) ids[size_t(t * n_exp + e)] = e;
                }
                Buffer dids(size_t(count) * 4), dgrp(k::kMmvqIdsGroupBytes);
                dids.put(ids.data(), size_t(count) * 4);
                k::native_mmvq_ids_group(dids.as<int32_t>(), count, dgrp.ptr, stream);

                std::vector<int> everys = {1};
                if (shapes[si].test_every_gt1 && n_exp > 1) everys.push_back(n_exp);

                for (int every : everys) {
                    const int x_rows = (count + every - 1) / every;
                    std::mt19937 xrng(777u + uint32_t(m * 19 + every * 3 + si));
                    std::normal_distribution<float> xnd(0.0f, 0.45f);
                    std::vector<float> x_host(size_t(x_rows) * size_t(ni));
                    for (float& v : x_host) v = xnd(xrng);

                    Buffer dx(x_host);
                    Buffer dq(k::native_q8_1_bytes(ni, x_rows));
                    k::native_quantize_q8_1(dx.as(), dq.ptr, ni, x_rows, stream);
                    ck(g::stream_synchronize(stream));

                    auto q8_host = dq.read<uint8_t>(k::native_q8_1_bytes(ni, x_rows));
                    auto x_dec = decode_q8_1_rows(q8_host, ni, x_rows);

                    Buffer dy_base(size_t(count) * size_t(no) * 4);
                    Buffer dy_new(size_t(count) * size_t(no) * 4);

                    k::MmvqIds a_base{dtab.as<const void*>(), dids.as<int32_t>(), 0, dq.ptr,
                                      k::native_q8_1_bytes(ni), every, dy_base.as(), size_t(no), false, dgrp.ptr, true};
                    k::MmvqIds a_new = a_base;
                    a_new.y = dy_new.as();

                    // Baseline scalar (m5_decode=0)
                    p::metal_detail::set_m5_decode_for_test(0);
                    k::native_mmvq_ids(type_id, a_base, count, ni, no, stream);
                    // New grouped MMA (m5_decode=1)
                    p::metal_detail::set_m5_decode_for_test(1);
                    k::native_mmvq_ids(type_id, a_new, count, ni, no, stream);
                    // For m == 1, also test ungrouped k1_fast (group_ready = false) parity!
                    Buffer dy_ung(size_t(count) * size_t(no) * 4);
                    if (m == 1) {
                        k::MmvqIds a_ung = a_new;
                        a_ung.y = dy_ung.as();
                        a_ung.group_buf = nullptr;
                        a_ung.group_ready = false;
                        k::native_mmvq_ids(type_id, a_ung, count, ni, no, stream);
                    }
                    ck(g::stream_synchronize(stream));
                    p::metal_detail::set_m5_decode_for_test(-1);

                    auto y_base = dy_base.read(size_t(count) * size_t(no));
                    auto y_new = dy_new.read(size_t(count) * size_t(no));
                    const ErrStats st_gpu = compute_err(y_new, y_base);

                    worst_vs_gpu = std::max(worst_vs_gpu, st_gpu.max_abs);
                    min_cos_gpu = std::min(min_cos_gpu, st_gpu.cos);

                    if (m == 1) {
                        auto y_ung = dy_ung.read(size_t(count) * size_t(no));
                        const ErrStats st_ung = compute_err(y_ung, y_base);
                        worst_vs_gpu = std::max(worst_vs_gpu, st_ung.max_abs);
                        min_cos_gpu = std::min(min_cos_gpu, st_ung.cos);
                        ++cases;
                        if (st_ung.non_finite != 0 || st_ung.max_abs > 1e-3f || st_ung.cos < 0.999999) {
                            std::printf("  FAIL %-6s k1_fast %dx%d every=%2d | vs_gpu: max=%.3e cos=%.8f nf=%d\n",
                                        tname, ni, no, every, st_ung.max_abs, st_ung.cos, st_ung.non_finite);
                            ++failures;
                        }
                    }

                    // CPU FP32 reference check on representative m (all m for first two shapes, m={1,4,12} for others).
                    ErrStats st_cpu{};
                    bool checked_cpu = (si < 2 || m == 1 || m == 4 || m == 12);
                    if (checked_cpu) {
                        auto y_cpu = cpu_ref_mmvq_ids(type_id, w_host, max_exp, x_dec, ids, ni, no, every);
                        st_cpu = compute_err(y_new, y_cpu);
                        worst_vs_cpu = std::max(worst_vs_cpu, st_cpu.max_abs);
                        min_cos_cpu = std::min(min_cos_cpu, st_cpu.cos);
                    }

                    const bool ok_gpu = (st_gpu.non_finite == 0) && (st_gpu.max_abs <= 1e-3f) && (st_gpu.cos >= 0.999999);
                    const bool ok_cpu = !checked_cpu || ((st_cpu.non_finite == 0) && (st_cpu.max_abs <= 1e-3f) && (st_cpu.cos >= 0.999999));
                    ++cases;
                    if (!ok_gpu || !ok_cpu) {
                        std::printf("  FAIL %-6s %dx%d m=%2d exp=%2d every=%2d | vs_gpu: max=%.3e cos=%.8f nf=%d | vs_cpu: max=%.3e cos=%.8f nf=%d\n",
                                    tname, ni, no, m, n_exp, every,
                                    st_gpu.max_abs, st_gpu.cos, st_gpu.non_finite,
                                    st_cpu.max_abs, st_cpu.cos, st_cpu.non_finite);
                        ++failures;
                    }
                }
            }
        }

        // Pruned (-1) safety: mixed valid + -1 slots AND all -1 slots must leave -1 outputs untouched.
        {
            const int ni = 512, no = 520, n_exp = 4, count = 16;
            const size_t exp_bytes = k::native_mmvq_weight_bytes(type_id, ni, no);
            auto w_host = make_quant_experts(type_id, n_exp, ni, no, 9001u + uint32_t(type_id), type_id == (int) q::Type::Q2_K);
            Buffer dw(w_host.size());
            dw.put(w_host.data(), w_host.size());
            std::vector<const void*> table(static_cast<size_t>(n_exp));
            for (int e = 0; e < n_exp; ++e) table[size_t(e)] = static_cast<const uint8_t*>(dw.ptr) + size_t(e) * exp_bytes;
            Buffer dtab(table.size() * sizeof(void*));
            dtab.put(table.data(), table.size() * sizeof(void*));

            auto x_host = values(size_t(count) * size_t(ni), 0.3f);
            Buffer dx(x_host), dq(k::native_q8_1_bytes(ni, count));
            k::native_quantize_q8_1(dx.as(), dq.ptr, ni, count, stream);

            std::vector<int32_t> pids = {0, -1, 2, 0, -1, 2, 1, -1, 0, 2, -1, 1, 2, 0, -1, 3};
            std::vector<int32_t> allp(size_t(count), -1);
            Buffer dpids(size_t(count) * 4), dallp(size_t(count) * 4);
            Buffer dgrp_p(k::kMmvqIdsGroupBytes), dgrp_all(k::kMmvqIdsGroupBytes);
            dpids.put(pids.data(), size_t(count) * 4);
            dallp.put(allp.data(), size_t(count) * 4);
            k::native_mmvq_ids_group(dpids.as<int32_t>(), count, dgrp_p.ptr, stream);
            k::native_mmvq_ids_group(dallp.as<int32_t>(), count, dgrp_all.ptr, stream);

            const float sentinel = -12345.5f;
            std::vector<float> init_y(size_t(count) * size_t(no), sentinel);
            Buffer dy_base(init_y), dy_new(init_y), dy_all(init_y), dy_fast(init_y);

            k::MmvqIds a_p{dtab.as<const void*>(), dpids.as<int32_t>(), 0, dq.ptr,
                           k::native_q8_1_bytes(ni), 1, dy_base.as(), size_t(no), false, dgrp_p.ptr, true};
            p::metal_detail::set_m5_decode_for_test(0);
            k::native_mmvq_ids(type_id, a_p, count, ni, no, stream);
            a_p.y = dy_new.as();
            p::metal_detail::set_m5_decode_for_test(1);
            k::native_mmvq_ids(type_id, a_p, count, ni, no, stream);
            k::MmvqIds a_fast = a_p;
            a_fast.y = dy_fast.as();
            a_fast.group_buf = nullptr;
            a_fast.group_ready = false;
            k::native_mmvq_ids(type_id, a_fast, count, ni, no, stream);
            k::MmvqIds a_all{dtab.as<const void*>(), dallp.as<int32_t>(), 0, dq.ptr,
                             k::native_q8_1_bytes(ni), 1, dy_all.as(), size_t(no), false, dgrp_all.ptr, true};
            k::native_mmvq_ids(type_id, a_all, count, ni, no, stream);
            ck(g::stream_synchronize(stream));
            p::metal_detail::set_m5_decode_for_test(-1);

            auto rb = dy_base.read(init_y.size()), rn = dy_new.read(init_y.size()),
                 ra = dy_all.read(init_y.size()), rf = dy_fast.read(init_y.size());
            int pruned_bad = 0;
            for (int s = 0; s < count; ++s) {
                for (int o = 0; o < no; ++o) {
                    const size_t idx = size_t(s) * size_t(no) + size_t(o);
                    if (ra[idx] != sentinel) ++pruned_bad;
                    if (pids[size_t(s)] < 0) {
                        if (rn[idx] != sentinel || rf[idx] != sentinel) ++pruned_bad;
                    } else {
                        if (!std::isfinite(rn[idx]) || std::fabs(rn[idx] - rb[idx]) > 1e-3f) ++pruned_bad;
                        if (!std::isfinite(rf[idx]) || std::fabs(rf[idx] - rb[idx]) > 1e-3f) ++pruned_bad;
                    }
                }
            }
            if (pruned_bad > 0) {
                std::printf("  FAIL %-6s pruned(-1) safety: %d mismatches\n", tname, pruned_bad);
                ++failures;
            }
        }

        std::printf("  %-6s GPU parity (%2d cases + pruned): vs_gpu max_abs=%.3e min_cos=%.8f | vs_cpu max_abs=%.3e min_cos=%.8f [%s]\n",
                    tname, cases, worst_vs_gpu, min_cos_gpu, worst_vs_cpu, min_cos_cpu,
                    (failures == 0) ? "PASS" : "CHECK");
    }
    return failures;
}

void run_gpu_bench(g::Stream stream) {
    std::printf("\n=== Section 2: Metal GPU Same-Window Back-to-Back A/B Microbenchmark (Apple10, Captured Graph ICB) ===\n");
    std::printf("  (Warmup=20 launches, Timed=100 samples x 16 dispatches/graph rotating registered banks, median us/dispatch)\n");
    std::printf("  %-6s | %-18s | %2s | %8s | %8s | %8s | %8s | %9s\n",
                "Quant", "Shape (ni->no,E)", "m", "Base us", "New us", "Base GB/s", "New GB/s", "Speedup");
    std::printf("  -------+--------------------+----+----------+----------+----------+----------+----------\n");

    g::metal::set_optimize(true);
    const int dedup_max = p::metal_detail::metal_dedup_max_count();

    struct BenchShape { const char* tag; int ni, no; bool shared_x; };
    const BenchShape shapes[] = {
        {"2048->512", 2048,  512, true},   // Qwen4 MoE gate/up
        {"512->2048",  512, 2048, false},  // Qwen4 MoE down
    };
    struct BenchCase { int m; bool grouped; const char* mlbl; };
    const BenchCase bcases[] = {
        {1, false, "1"},
        {1, true,  "1g"},
        {2, true,  "2"},
        {4, true,  "4"},
        {8, true,  "8"},
    };

    for (int type_id : {(int) q::Type::IQ4_XS, (int) q::Type::Q2_K}) {
        const char* tname = (type_id == (int) q::Type::IQ4_XS) ? "IQ4_XS" : "Q2_K";
        for (const BenchShape& sh : shapes) {
            const int max_exp = 10;
            const size_t exp_bytes = k::native_mmvq_weight_bytes(type_id, sh.ni, sh.no);
            const size_t bank_bytes = size_t(max_exp) * exp_bytes;
            // Rotate across multiple weight banks (capped at 48 MiB) to reflect realistic L2/SLC/DRAM behavior.
            const int n_banks = std::clamp<int>(int((48ULL << 20) / std::max<size_t>(bank_bytes, 1)), 2, 8);
            auto one_bank = make_quant_experts(type_id, max_exp, sh.ni, sh.no, 2026u + uint32_t(type_id * 17 + sh.no));
            Buffer dw(bank_bytes * size_t(n_banks));
            for (int b = 0; b < n_banks; ++b) {
                ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + size_t(b) * bank_bytes,
                                  one_bank.data(), bank_bytes, g::kHostToDevice));
            }
            std::vector<std::unique_ptr<Buffer>> dtabs;
            dtabs.reserve(size_t(n_banks));
            for (int b = 0; b < n_banks; ++b) {
                std::vector<const void*> tab(static_cast<size_t>(max_exp));
                for (int e = 0; e < max_exp; ++e) {
                    tab[size_t(e)] = static_cast<const uint8_t*>(dw.ptr) + size_t(b) * bank_bytes + size_t(e) * exp_bytes;
                }
                auto buf = std::make_unique<Buffer>(tab.size() * sizeof(void*));
                buf->put(tab.data(), tab.size() * sizeof(void*));
                ck(g::metal::register_indirect(buf->ptr, tab.data(), tab.size()));
                dtabs.push_back(std::move(buf));
            }

            for (const BenchCase& bc : bcases) {
                const int m = bc.m;
                const int n_exp = std::min(max_exp, std::max(1, dedup_max / m));
                const int count = n_exp * m;
                const int every = sh.shared_x ? n_exp : 1;
                const int x_rows = (count + every - 1) / every;

                std::vector<int32_t> ids(static_cast<size_t>(count));
                for (int t = 0; t < m; ++t) {
                    for (int e = 0; e < n_exp; ++e) ids[size_t(t * n_exp + e)] = e;
                }
                Buffer dids(size_t(count) * 4), dgrp(k::kMmvqIdsGroupBytes);
                dids.put(ids.data(), size_t(count) * 4);
                k::native_mmvq_ids_group(dids.as<int32_t>(), count, dgrp.ptr, stream);

                auto x_host = values(size_t(x_rows) * size_t(sh.ni), 0.35f);
                Buffer dx(x_host), dq(k::native_q8_1_bytes(sh.ni, x_rows));
                Buffer dy(size_t(count) * size_t(sh.no) * 4);
                k::native_quantize_q8_1(dx.as(), dq.ptr, sh.ni, x_rows, stream);
                ck(g::stream_synchronize(stream));

                // Capture clean Metal Graphs (matching real strata-poly decode ICB execution) for Base (0) & New (1).
                constexpr int kBatch = 16;
                g::GraphExec execs[2]{};
                for (int mode = 0; mode < 2; ++mode) {
                    p::metal_detail::set_m5_decode_for_test(mode);
                    // Pre-compile pipeline outside capture
                    {
                        k::MmvqIds a{dtabs[0]->as<const void*>(), dids.as<int32_t>(), 0, dq.ptr,
                                     k::native_q8_1_bytes(sh.ni), every, dy.as(), size_t(sh.no), false,
                                     bc.grouped ? dgrp.ptr : nullptr, bc.grouped};
                        k::native_mmvq_ids(type_id, a, count, sh.ni, sh.no, stream);
                        ck(g::stream_synchronize(stream));
                    }
                    ck(g::begin_capture(stream));
                    for (int it = 0; it < kBatch; ++it) {
                        const int b = it % n_banks;
                        k::MmvqIds a{dtabs[size_t(b)]->as<const void*>(), dids.as<int32_t>(), 0, dq.ptr,
                                     k::native_q8_1_bytes(sh.ni), every, dy.as(), size_t(sh.no), false,
                                     bc.grouped ? dgrp.ptr : nullptr, bc.grouped};
                        k::native_mmvq_ids(type_id, a, count, sh.ni, sh.no, stream);
                    }
                    g::Graph gr = nullptr;
                    ck(g::end_capture(stream, &gr));
                    ck(g::graph_instantiate(&execs[mode], gr));
                    g::graph_destroy(gr);
                }
                p::metal_detail::set_m5_decode_for_test(-1);

                // Warmup 20 graph launches per arm
                for (int w = 0; w < 20; ++w) {
                    ck(g::graph_launch(execs[0], stream));
                    ck(g::graph_launch(execs[1], stream));
                }
                ck(g::stream_synchronize(stream));

                // Same-window interleaved A/B: 100 samples x 16 dispatches/graph
                constexpr int kSamples = 100;
                std::vector<double> base_samples, new_samples;
                base_samples.reserve(kSamples);
                new_samples.reserve(kSamples);
                for (int s = 0; s < kSamples; ++s) {
                    const int first = (s & 1);
                    for (int step = 0; step < 2; ++step) {
                        const int arm = first ^ step;
                        const auto t0 = Clock::now();
                        ck(g::graph_launch(execs[arm], stream));
                        ck(g::stream_synchronize(stream));
                        const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(kBatch);
                        if (arm == 0) base_samples.push_back(us);
                        else          new_samples.push_back(us);
                    }
                }
                g::graph_exec_destroy(execs[0]);
                g::graph_exec_destroy(execs[1]);

                const double base_us = median_val(base_samples);
                const double new_us = median_val(new_samples);
                const double eff_bytes = double(n_exp) * double(exp_bytes)
                                       + double(k::native_q8_1_bytes(sh.ni, x_rows))
                                       + 4.0 * double(sh.no) * double(count);
                const double base_gbs = eff_bytes / base_us / 1e3;
                const double new_gbs = eff_bytes / new_us / 1e3;
                const double sp_pct = (base_us / new_us - 1.0) * 100.0;

                char sbuf[32];
                std::snprintf(sbuf, sizeof(sbuf), "%s,E=%d", sh.tag, n_exp);
                std::printf("  %-6s | %-18s | %2s | %8.2f | %8.2f | %8.1f | %8.1f | %+8.1f%%\n",
                            tname, sbuf, bc.mlbl, base_us, new_us, base_gbs, new_gbs, sp_pct);
                std::fflush(stdout);
            }
        }
    }
}

#if defined(STRATA_HAS_METAL_SME)

void ref_f32_to_f16_row(const float* __restrict__ src, __fp16* __restrict__ dst, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const float32x4_t f0 = vld1q_f32(src + j + 0);
        const float32x4_t f1 = vld1q_f32(src + j + 4);
        vst1q_f16(dst + j, vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
    }
    for (; j < cols; ++j) dst[j] = static_cast<__fp16>(src[j]);
}

int run_sme_q2k_parity_and_bench(bool run_bench) {
    std::printf("\n=== Section 3: CPU SME Q2_K Direct NEON Dequant Parity & Microbenchmark ===\n");
    int failures = 0;

    // 1. Bit-exact parity across cols in {256, 512, 2048} + edge-case d/dmin/scales.
    for (int cols : {256, 512, 2048}) {
        for (int rows : {17, 130}) {
            const size_t row_b = q::row_bytes((int) q::Type::Q2_K, cols);
            auto raw = make_quant_experts((int) q::Type::Q2_K, 1, cols, rows, 5000u + uint32_t(cols + rows), true);
            // Inject edge-case d/dmin (0, -0, subnormal, negative, positive) on row 0 block 0..5 if cols >= 256.
            if (rows == 17) {
                const uint16_t edge_d[6]  = {0x0000, 0x8000, 0x0001, 0x8001, 0xBC00, 0x3C00};
                const uint16_t edge_dm[6] = {0x0000, 0x8000, 0x3800, 0xB800, 0x0001, 0xC000};
                for (int r = 0; r < 6; ++r) {
                    uint8_t* blk = raw.data() + size_t(r) * row_b;
                    std::memcpy(blk + 80, &edge_d[r], 2);
                    std::memcpy(blk + 82, &edge_dm[r], 2);
                }
            }
            std::vector<__fp16> got(size_t(rows) * size_t(cols));
            p::dequant_rows_f16((int) q::Type::Q2_K, raw.data(), row_b, got.data(), rows, cols);

            std::vector<float> ref_f(static_cast<size_t>(cols));
            std::vector<__fp16> ref_h(static_cast<size_t>(cols));
            int bit_mismatches = 0;
            int non_finite = 0;
            float max_abs = 0.0f;
            for (int r = 0; r < rows; ++r) {
                q::dequant_row(q::Type::Q2_K, raw.data() + size_t(r) * row_b, ref_f.data(), cols);
                ref_f32_to_f16_row(ref_f.data(), ref_h.data(), cols);
                const __fp16* gr = got.data() + size_t(r) * size_t(cols);
                for (int c = 0; c < cols; ++c) {
                    uint16_t bg = 0, bw = 0;
                    std::memcpy(&bg, &gr[c], 2);
                    std::memcpy(&bw, &ref_h[size_t(c)], 2);
                    const float fg = float(gr[c]), fw = float(ref_h[size_t(c)]);
                    if (!std::isfinite(fg)) ++non_finite;
                    else max_abs = std::max(max_abs, std::fabs(fg - fw));
                    if (bg != bw) {
                        if (bit_mismatches < 3) {
                            std::printf("  FAIL Q2_K dequant cols=%d rows=%d r=%d c=%d: got=0x%04x (%g) want=0x%04x (%g)\n",
                                        cols, rows, r, c, bg, double(fg), bw, double(fw));
                        }
                        ++bit_mismatches;
                    }
                }
            }
            const bool ok = (bit_mismatches == 0 && non_finite == 0);
            std::printf("  Q2_K dequant_rows_f16 (rows=%3d, cols=%4d): bit_mismatches=%d max_abs=%.3e nf=%d [%s]\n",
                        rows, cols, bit_mismatches, max_abs, non_finite, ok ? "PASS" : "FAIL");
            if (!ok) ++failures;
        }
    }

    if (!run_bench) return failures;

    // 2. Microbenchmark: 10,000 rows single-thread apples-to-apples (direct NEON vs baseline Q::dequant_row + f32_to_f16_row).
    std::printf("\n  --- SME Q2_K Dequant Microbenchmark (10,000 rows, single-thread apples-to-apples) ---\n");
    std::printf("  %-8s | %10s | %10s | %10s | %10s | %9s\n",
                "cols", "Base ms", "New ms", "Base GB/s", "New GB/s", "Speedup");
    std::printf("  ---------+------------+------------+------------+------------+----------\n");

    for (int cols : {2048, 512}) {
        constexpr int kChunk = 50;   // <= 64 so dequant_rows_f16 runs single-threaded dequant_chunk_f16
        constexpr int kLoops = 200;  // 50 * 200 = 10,000 rows
        constexpr int kSamples = 11;
        const size_t row_b = q::row_bytes((int) q::Type::Q2_K, cols);
        auto raw = make_quant_experts((int) q::Type::Q2_K, 1, cols, kChunk, 8888u + uint32_t(cols), true);
        std::vector<__fp16> dst(size_t(kChunk) * size_t(cols));
        std::vector<float> tmp(static_cast<size_t>(cols));

        auto run_base = [&]() {
            for (int it = 0; it < kLoops; ++it) {
                for (int r = 0; r < kChunk; ++r) {
                    q::dequant_row(q::Type::Q2_K, raw.data() + size_t(r) * row_b, tmp.data(), cols);
                    ref_f32_to_f16_row(tmp.data(), dst.data() + size_t(r) * size_t(cols), cols);
                }
            }
        };
        auto run_new = [&]() {
            for (int it = 0; it < kLoops; ++it) {
                p::dequant_rows_f16((int) q::Type::Q2_K, raw.data(), row_b, dst.data(), kChunk, cols);
            }
        };

        // Warmup
        for (int w = 0; w < 3; ++w) { run_base(); run_new(); }

        std::vector<double> base_ms_v, new_ms_v;
        for (int s = 0; s < kSamples; ++s) {
            const int first = (s & 1);
            for (int step = 0; step < 2; ++step) {
                const int arm = first ^ step;
                const auto t0 = Clock::now();
                if (arm == 0) run_base();
                else          run_new();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (arm == 0) base_ms_v.push_back(ms);
                else          new_ms_v.push_back(ms);
            }
        }
        const double base_ms = median_val(base_ms_v);
        const double new_ms = median_val(new_ms_v);
        const double total_bytes = 10000.0 * (double(row_b) + 2.0 * double(cols));
        const double base_gbs = total_bytes / (base_ms * 1e6);
        const double new_gbs = total_bytes / (new_ms * 1e6);
        const double sp_pct = (base_ms / new_ms - 1.0) * 100.0;
        std::printf("  %-8d | %10.3f | %10.3f | %10.2f | %10.2f | %+8.1f%%\n",
                    cols, base_ms, new_ms, base_gbs, new_gbs, sp_pct);
    }

    // 3. End-to-end SME Q2_K expert parity + matmul benchmark (m in {1, 4, 16, 64}, Qwen4 2048x512).
    std::printf("\n  --- End-to-End SME Q2_K Expert Parity & Timing (n_embd=2048, n_ff=512) ---\n");
    const int n_embd = 2048, n_ff = 512, n_tokens = 64;
    auto wg = make_quant_experts((int) q::Type::Q2_K, 1, n_embd, n_ff, 6101u, true);
    auto wu = make_quant_experts((int) q::Type::Q2_K, 1, n_embd, n_ff, 6102u, true);
    auto wd = make_quant_experts((int) q::Type::Q2_K, 1, n_ff, n_embd, 6103u, true);

    std::mt19937 rng(6104u);
    std::normal_distribution<float> xnd(0.0f, 0.35f);
    std::vector<float> xn(size_t(n_tokens) * size_t(n_embd));
    for (float& v : xn) v = xnd(rng);

    // FP32 CPU reference at m=4 for parity check.
    auto deq_mat = [&](const std::vector<uint8_t>& raw, int rows, int cols) {
        const size_t rb = q::row_bytes((int) q::Type::Q2_K, cols);
        std::vector<float> out(size_t(rows) * size_t(cols));
        for (int r = 0; r < rows; ++r) q::dequant_row(q::Type::Q2_K, raw.data() + size_t(r) * rb, out.data() + size_t(r) * size_t(cols), cols);
        return out;
    };
    auto wg_f = deq_mat(wg, n_ff, n_embd);
    auto wu_f = deq_mat(wu, n_ff, n_embd);
    auto wd_f = deq_mat(wd, n_embd, n_ff);

    std::vector<int32_t> tr4 = {0, 1, 2, 3};
    std::vector<float> tw4 = {0.4f, 0.3f, 0.2f, 0.5f};
    std::vector<float> ref_out(size_t(n_tokens) * size_t(n_embd), 0.0f);
    {
        std::vector<float> act(static_cast<size_t>(n_ff));
        for (int r = 0; r < 4; ++r) {
            const float* xr = xn.data() + size_t(tr4[size_t(r)]) * size_t(n_embd);
            for (int c = 0; c < n_ff; ++c) {
                double sg = 0.0, su = 0.0;
                for (int i = 0; i < n_embd; ++i) {
                    sg += double(xr[i]) * double(wg_f[size_t(c) * size_t(n_embd) + size_t(i)]);
                    su += double(xr[i]) * double(wu_f[size_t(c) * size_t(n_embd) + size_t(i)]);
                }
                const float g_v = float(sg), u_v = float(su);
                act[size_t(c)] = (g_v / (1.0f + std::exp(-g_v))) * u_v;
            }
            float* dst = ref_out.data() + size_t(tr4[size_t(r)]) * size_t(n_embd);
            for (int o = 0; o < n_embd; ++o) {
                double sd = 0.0;
                for (int c = 0; c < n_ff; ++c) sd += double(act[size_t(c)]) * double(wd_f[size_t(o) * size_t(n_ff) + size_t(c)]);
                dst[o] += tw4[size_t(r)] * float(sd);
            }
        }
    }

    p::SmePrefillRunner runner;
    for (int fmopa_mode : {0, 1}) {
        if (fmopa_mode == 1 && !p::sme_fmopa_supported()) continue;
        p::sme_set_fmopa_override_for_test(fmopa_mode);
        const char* mode_lbl = fmopa_mode ? "FMOPA" : "BNNS";

        // Parity at m=4
        {
            p::SmeExpertJob job{};
            job.w_gate = wg.data(); job.w_up = wu.data(); job.w_down = wd.data();
            job.gu_type = job.u_type = job.d_type = (int) q::Type::Q2_K;
            job.gu_row_bytes = job.u_row_bytes = q::row_bytes((int) q::Type::Q2_K, n_embd);
            job.d_row_bytes = q::row_bytes((int) q::Type::Q2_K, n_ff);
            job.tok_rows = tr4.data(); job.tok_weights = tw4.data(); job.m_rows = 4;
            std::vector<float> got_out(size_t(n_tokens) * size_t(n_embd), 0.0f);
            runner.run_experts(&job, 1, xn.data(), n_tokens, n_embd, n_ff, INFINITY, false, 0.0f, 0.0f, got_out.data());
            const ErrStats st = compute_err(got_out, ref_out);
            const bool ok = (st.non_finite == 0 && st.cos >= 0.9999);
            std::printf("  SME Q2_K e2e parity (%s, m=4): max_abs=%.3e cos=%.8f nf=%d [%s]\n",
                        mode_lbl, st.max_abs, st.cos, st.non_finite, ok ? "PASS" : "FAIL");
            if (!ok) ++failures;
        }

        // Timing at m in {1, 4, 16, 64}
        std::printf("  %-10s | %3s | %8s | %8s | %8s | %8s\n", "Mode", "m", "Total ms", "Dq ms", "MM ms", "Eff GF/s");
        for (int m_e : {1, 4, 16, 64}) {
            std::vector<int32_t> tr(static_cast<size_t>(m_e));
            std::vector<float> tw(size_t(m_e), 0.25f);
            for (int r = 0; r < m_e; ++r) tr[size_t(r)] = r % n_tokens;
            p::SmeExpertJob job{};
            job.w_gate = wg.data(); job.w_up = wu.data(); job.w_down = wd.data();
            job.gu_type = job.u_type = job.d_type = (int) q::Type::Q2_K;
            job.gu_row_bytes = job.u_row_bytes = q::row_bytes((int) q::Type::Q2_K, n_embd);
            job.d_row_bytes = q::row_bytes((int) q::Type::Q2_K, n_ff);
            job.tok_rows = tr.data(); job.tok_weights = tw.data(); job.m_rows = m_e;
            std::vector<float> out(size_t(n_tokens) * size_t(n_embd), 0.0f);

            for (int w = 0; w < 5; ++w)
                runner.run_experts(&job, 1, xn.data(), n_tokens, n_embd, n_ff, INFINITY, false, 0.0f, 0.0f, out.data());

            constexpr int kIters = 20;
            p::SmeTimings tm{};
            const auto t0 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                std::memset(out.data(), 0, size_t(m_e) * size_t(n_embd) * sizeof(float));
                runner.run_experts(&job, 1, xn.data(), n_tokens, n_embd, n_ff, INFINITY, false, 0.0f, 0.0f,
                                   out.data(), false, &tm);
            }
            const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / double(kIters);
            const double dq_ms = tm.dequant_ms / double(kIters);
            const double mm_ms = tm.matmul_ms / double(kIters);
            const double flops = 6.0 * double(m_e) * double(n_embd) * double(n_ff);
            std::printf("  Mode=%-5s | %3d | %8.3f | %8.3f | %8.3f | %8.1f\n",
                        mode_lbl, m_e, tot_ms, dq_ms, mm_ms, flops / (tot_ms * 1e6));
        }
    }
    p::sme_set_fmopa_override_for_test(-1);
    return failures;
}

#endif  // defined(STRATA_HAS_METAL_SME)

}  // namespace

int main(int argc, char** argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--parity-only") parity_only = true;
    }

    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    int failures = 0;
    failures += run_gpu_parity(stream);
    if (!parity_only) {
        run_gpu_bench(stream);
    }
#if defined(STRATA_HAS_METAL_SME)
    failures += run_sme_q2k_parity_and_bench(!parity_only);
#endif

    ck(g::stream_destroy(stream));
    if (failures != 0) {
        std::printf("\nFAILED: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("\nALL IQ4_XS / Q2_K A10 PARITY CHECKS PASSED\n");
    return 0;
}
