// metal/poly_tests/moe_a10_parity.cpp - Unit parity, Metal ICB Graph capture/replay, and A/B
// micro-benchmark for Apple10 Metal 4 Routed MoE (moe_a10: Q4_K, Q5_K, Q6_K; opt-in Q3_K,
// IQ3_XXS, IQ3_S, IQ4_XS via STRATA_METAL_MOE_A10_Q3=1).
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. M4): verifies metal_moe_a10_enabled() == false, metal_moe_a10_q3_enabled() == false,
//    0 GPU bytes allocated, live GPU parity for poly_a10_moe_group_sort_desc, and compile-checks all 16
//    moe_a10.metal pipelines (8 core + 8 Q3).
//  - On Apple10: runs disabled zero-VRAM gate check, Q3 default-OFF gate check, 512 KiB mid_h scratch check,
//    policy & geometry guards, isolated direct-gu & down (16 cols/TG + non-multiple-of-16/4 tails) parity,
//    end-to-end live GPU parity vs exact FP32 CPU reference across Q4_K/Q6_K, Q5_K/Q5_K, Q4_K/Q4_K,
//    Q6_K/Q6_K, Q6_K/Q4_K, plus opt-in Q3 formats (Q3_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ3_S/Q4_K, Q3_K/IQ4_XS)
//    over M in {1, 4, 8, 16, 24, 32}, 0xFF NaN output poisoning, ICB Graph capture & 3x bitwise-identical
//    replay, and optional --bench / --bench-q3 SLC-cold A/B tables.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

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
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

constexpr const char* kAllPipelines[] = {
    "poly_a10_moe_group_sort_desc",
    "poly_a10_moe_gu_direct_q4_K",
    "poly_a10_moe_gu_direct_q5_K",
    "poly_a10_moe_gu_direct_q6_K",
    "poly_a10_moe_dn_q4_K",
    "poly_a10_moe_dn_q5_K",
    "poly_a10_moe_dn_q6_K",
    "poly_a10_moe_dn_n8_q6_K",
    "poly_a10_moe_gu_direct_q3_K",
    "poly_a10_moe_gu_direct_iq3_xxs",
    "poly_a10_moe_gu_direct_iq3_s",
    "poly_a10_moe_gu_direct_iq4_xs",
    "poly_a10_moe_dn_q3_K",
    "poly_a10_moe_dn_iq3_xxs",
    "poly_a10_moe_dn_iq3_s",
    "poly_a10_moe_dn_iq4_xs",
};

constexpr size_t kExpectedMidBytes = 128ULL * 2048ULL * 2ULL;  // 512 KiB

struct HostMmvqIdsGroup {
    int32_t n_groups = 0;
    int32_t expert_id[256]{};
    int32_t start[257]{};
    int32_t member[256]{};
};
static_assert(sizeof(HostMmvqIdsGroup) == 3080);
static_assert(sizeof(HostMmvqIdsGroup) <= k::kMmvqIdsGroupBytes);

int check_compile_all_pipelines() {
    const auto& src = md::moe_a10_source();
    int bad = 0;
    for (const char* fn : kAllPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10", src.c_str(), fn, err)) {
            std::printf("FAIL compile %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    const auto& n16_src = md::moe_a10_n16_source();
    constexpr const char* kN16Pipelines[] = {
        "poly_a10_moe_gu_direct_n16_q4_K",
        "poly_a10_moe_gu_direct_n16_q5_K",
        "poly_a10_moe_dn_n16_q5_K",
        "poly_a10_moe_dn_n16_q6_K",
    };
    for (const char* fn : kN16Pipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10_n16", n16_src.c_str(), fn, err)) {
            std::printf("FAIL compile n16 %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu moe_a10 + %zu/%zu moe_a10_n16 pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllPipelines),
                    std::size(kN16Pipelines), std::size(kN16Pipelines));
    }
    return bad;
}

std::string verify_group_sort_desc(const HostMmvqIdsGroup& got, const std::vector<int32_t>& ids) {
    const int count = int(ids.size());
    std::vector<int32_t> uniq;
    int valid_cnt = 0;
    for (int i = 0; i < count; ++i) {
        if (ids[size_t(i)] >= 0) {
            uniq.push_back(ids[size_t(i)]);
            ++valid_cnt;
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (got.n_groups != int(uniq.size())) return "n_groups_mismatch";
    if (got.start[got.n_groups] != valid_cnt) return "total_valid_mismatch";

    std::vector<int> seen(size_t(count), 0);
    for (int grp = 0; grp < got.n_groups; ++grp) {
        const int s0 = got.start[grp];
        const int s1 = got.start[grp + 1];
        const int m = s1 - s0;
        if (m <= 0) return "nonpos_group_size";
        if (grp > 0) {
            const int pm = got.start[grp] - got.start[grp - 1];
            if (m > pm) return "not_descending_m";
            if (m == pm && got.expert_id[grp] <= got.expert_id[grp - 1]) return "bad_tiebreak";
        }
        int prev_slot = -1;
        for (int c = s0; c < s1; ++c) {
            const int slot = got.member[c];
            if (slot < 0 || slot >= count) return "slot_oob";
            if (slot <= prev_slot) return "member_not_ascending";
            prev_slot = slot;
            if (ids[size_t(slot)] != got.expert_id[grp]) return "slot_expert_mismatch";
            if (seen[size_t(slot)]++) return "duplicate_slot";
        }
    }
    for (int i = 0; i < count; ++i) {
        const int want = (ids[size_t(i)] >= 0) ? 1 : 0;
        if (seen[size_t(i)] != want) return "valid_slot_coverage_mismatch";
    }
    return "OK";
}

std::vector<int32_t> gen_routing(int n_exp, int n_used, int M, double zipf_alpha, uint32_t seed) {
    std::vector<double> cdf(static_cast<size_t>(n_exp));
    double csum = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        csum += (zipf_alpha > 0.0) ? (1.0 / std::pow(double(e + 1), zipf_alpha)) : 1.0;
        cdf[size_t(e)] = csum;
    }
    for (double& v : cdf) v /= csum;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> out(size_t(M * n_used));
    for (int t = 0; t < M; ++t) {
        std::vector<int> picked;
        picked.reserve(size_t(n_used));
        for (int slot = 0; slot < n_used; ++slot) {
            int e = -1;
            for (int tries = 0; tries < 256; ++tries) {
                const double u = u01(rng);
                int cand = int(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (cand >= n_exp) cand = n_exp - 1;
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                    e = cand;
                    break;
                }
            }
            if (e < 0) {
                for (int cand = 0; cand < n_exp; ++cand) {
                    if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                        e = cand;
                        break;
                    }
                }
            }
            picked.push_back(e);
            out[size_t(t * n_used + slot)] = int32_t(e);
        }
    }
    return out;
}

int test_group_sort_parity(g::Stream s) {
    int bad = 0;
    struct Case {
        const char* name;
        std::vector<int32_t> ids;
    };
    std::vector<Case> cases;

    // 1) All unique (all m == 1) in reverse order -> must sort ascending by expert_id
    {
        std::vector<int32_t> ids(32);
        for (int i = 0; i < 32; ++i) ids[size_t(i)] = 100 - i;
        cases.push_back({"all_m1_reverse_tiebreak", ids});
    }
    // 2) Tie-breaks with mixed m in {1, 2, 3, 4} and n_used = 4 (verifies non-8 n_used)
    {
        std::vector<int32_t> ids = {
            9, 2, 5, 1,
            2, 9, 7, 5,
            5, 1, 2, 8,
            7, 5, 9, 3,
            3, 9, 8, 1,
            6, 2, 4, 0,
        };
        cases.push_back({"mixed_ties_nused4", ids});
    }
    // 3) Skewed Zipf M=16, n_used=8 (count=128)
    cases.push_back({"zipf_m16_nused8", gen_routing(256, 8, 16, 1.2, 101)});
    // 4) Uniform M=15, n_used=8 (count=120)
    cases.push_back({"uniform_m15_nused8", gen_routing(256, 8, 15, 0.0, 202)});
    // 5) Duplicate-expert stress with m > 16 (m=37, 17, 9, 1)
    {
        std::vector<int32_t> ids(64, 0);
        for (int i = 37; i < 54; ++i) ids[size_t(i)] = 1;
        for (int i = 54; i < 63; ++i) ids[size_t(i)] = 2;
        ids[63] = 3;
        cases.push_back({"dup_m_gt_16", ids});
    }
    // 6) Max count=256 with negative/skipped slots (-1)
    {
        auto ids = gen_routing(64, 16, 16, 1.1, 303);
        for (int i = 0; i < 256; i += 19) ids[size_t(i)] = -1;
        cases.push_back({"max256_with_negatives", ids});
    }

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (const auto& c : cases) {
        const int count = int(c.ids.size());
        Buffer d_ids(size_t(count) * sizeof(int32_t));
        d_ids.put(c.ids.data(), size_t(count) * sizeof(int32_t));
        ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
        md::moe_a10_group_sort_desc_raw(d_ids.as<int32_t>(), count, d_grp.ptr, s);
        ck(g::stream_synchronize(s));

        HostMmvqIdsGroup got{};
        ck(g::memcpy_sync(&got, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        const std::string inv = verify_group_sort_desc(got, c.ids);
        if (inv != "OK") {
            std::printf("FAIL group_sort_desc(%s): %s\n", c.name, inv.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_moe_group_sort_desc parity (%zu cases)\n", cases.size());
    }
    return bad;
}

std::vector<uint8_t> make_quant_weights(int type, int ni, int no, std::mt19937& rng) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const size_t row_b = q::row_bytes(type, ni);
    std::vector<uint8_t> raw(size_t(no) * row_b);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> chunk(size_t(std::min(no, 256)) * size_t(ni));
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += 256) {
        const int rc = std::min(256, no - r0);
        for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
        ggml_quantize_chunk(gt, chunk.data(), raw.data() + size_t(r0) * row_b, 0, rc, ni, imp.data());
    }
    return raw;
}

std::vector<float> make_unit_rms_x(int M, int ni, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(size_t(M) * size_t(ni));
    for (int r = 0; r < M; ++r) {
        double sq = 0.0;
        for (int c = 0; c < ni; ++c) {
            const float v = std::clamp(dist(rng), -3.0f, 3.0f);
            x[size_t(r) * size_t(ni) + size_t(c)] = v;
            sq += double(v) * double(v);
        }
        const float inv_rms = float(1.0 / std::sqrt(sq / double(ni) + 1e-12));
        for (int c = 0; c < ni; ++c) {
            x[size_t(r) * size_t(ni) + size_t(c)] *= inv_rms;
        }
    }
    return x;
}

// Unified [gate | up | down] expert slots matching Qwen4/Engine's d_slots_ layout.
struct ExpertBank {
    int gu_type = 0;
    int d_type = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_exp = 0;
    int n_tpl = 0;
    size_t gu_bytes = 0;
    size_t down_off = 0;
    size_t d_bytes = 0;
    size_t slot_stride = 0;

    std::vector<std::vector<uint8_t>> host_slots;  // [n_tpl][slot_bytes]
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static ExpertBank build(int gu_t, int d_t, int ni, int nf, int n_exp_, int n_tpl_, uint32_t seed,
                            bool planar_moe_n16 = false) {
        ExpertBank b;
        b.gu_type = gu_t;
        b.d_type = d_t;
        b.n_embd = ni;
        b.n_ff = nf;
        b.n_exp = n_exp_;
        b.n_tpl = n_tpl_;
        b.gu_bytes = q::row_bytes(gu_t, ni) * size_t(nf);
        const size_t up_off = planar_moe_n16 ? ((b.gu_bytes + 15ULL) & ~15ULL) : b.gu_bytes;
        b.down_off = planar_moe_n16 ? ((up_off + b.gu_bytes + 15ULL) & ~15ULL) : (2ULL * b.gu_bytes);
        b.d_bytes = q::row_bytes(d_t, nf) * size_t(ni);
        b.slot_stride = (b.down_off + b.d_bytes + 63ULL) & ~63ULL;

        auto repack_n16 = [](int t, const void* src, void* dst, int r_ni, int r_no) {
            if (t == 12)      p::repack_q4_k_to_n16_cpu(src, dst, r_ni, r_no);
            else if (t == 13) p::repack_q5_k_to_n16_cpu(src, dst, r_ni, r_no);
            else              p::repack_q6_k_to_n16_cpu(src, dst, r_ni, r_no);
        };

        std::mt19937 rng(seed);
        b.host_slots.resize(size_t(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        std::vector<uint8_t> dev_slot(b.down_off + b.d_bytes, 0);
        for (int t = 0; t < n_tpl_; ++t) {
            auto wg = make_quant_weights(gu_t, ni, nf, rng);
            auto wu = make_quant_weights(gu_t, ni, nf, rng);
            auto wd = make_quant_weights(d_t, nf, ni, rng);
            b.host_slots[size_t(t)].assign(b.down_off + b.d_bytes, 0);
            std::memcpy(b.host_slots[size_t(t)].data(), wg.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.gu_bytes, wu.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.down_off, wd.data(), b.d_bytes);
            if (planar_moe_n16) {
                std::fill(dev_slot.begin(), dev_slot.end(), uint8_t(0));
                repack_n16(gu_t, wg.data(), dev_slot.data(), ni, nf);
                repack_n16(gu_t, wu.data(), dev_slot.data() + up_off, ni, nf);
                repack_n16(d_t,  wd.data(), dev_slot.data() + b.down_off, nf, ni);
                ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                                  dev_slot.data(), dev_slot.size(), g::kHostToDevice));
            } else {
                ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                                  b.host_slots[size_t(t)].data(), b.down_off + b.d_bytes, g::kHostToDevice));
            }
        }

        std::vector<const void*> h_tab(static_cast<size_t>(n_exp_));
        for (int e = 0; e < n_exp_; ++e) {
            h_tab[size_t(e)] = static_cast<const uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(e % n_tpl_);
        }
        b.d_table = std::make_unique<Buffer>(size_t(n_exp_) * sizeof(void*));
        b.d_table->put(h_tab.data(), size_t(n_exp_) * sizeof(void*));
        ck(g::metal::register_indirect(b.d_table->ptr, h_tab.data(), size_t(n_exp_)));
        return b;
    }

    const void* const* table_ptr() const { return static_cast<const void* const*>(d_table->ptr); }
};

// Exact FP32 CPU reference for routed MoE: d_out[slot] = W_down[eid] * (silu(W_gate[eid] * x[tok]) * (W_up[eid] * x[tok]))
std::vector<float> ref_moe_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                               const std::vector<int32_t>& ids, int n_used) {
    const int count = int(ids.size());
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const auto* d_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.d_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);
    const size_t d_rb = q::row_bytes(bank.d_type, bank.n_ff);

    // Pre-dequantize the small template bank (<= 8 templates) once in FP32 for fast exact reference.
    std::vector<std::vector<float>> wg_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wu_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wd_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_embd) * size_t(bank.n_ff)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.n_ff; ++o) {
            gu_tr->to_float(slot + size_t(o) * gu_rb, wg_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
            gu_tr->to_float(slot + bank.gu_bytes + size_t(o) * gu_rb, wu_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
        }
        for (int o = 0; o < bank.n_embd; ++o) {
            d_tr->to_float(slot + bank.down_off + size_t(o) * d_rb, wd_f[size_t(t)].data() + size_t(o) * size_t(bank.n_ff), bank.n_ff);
        }
    }

    std::vector<float> out(size_t(count) * size_t(bank.n_embd), 0.0f);
    std::vector<float> mid(size_t(bank.n_ff));
    for (int c = 0; c < count; ++c) {
        const int eid = ids[size_t(c)];
        if (eid < 0) continue;
        const int tpl = eid % bank.n_tpl;
        const int tok = c / n_used;
        const float* xr = x_f32.data() + size_t(tok) * size_t(bank.n_embd);
        for (int f = 0; f < bank.n_ff; ++f) {
            const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
            const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
            double ag = 0.0, au = 0.0;
            for (int j = 0; j < bank.n_embd; ++j) {
                ag += double(gr[j]) * double(xr[j]);
                au += double(ur[j]) * double(xr[j]);
            }
            const double gv = ag;
            mid[size_t(f)] = float((gv / (1.0 + std::exp(-gv))) * au);
        }
        float* yr = out.data() + size_t(c) * size_t(bank.n_embd);
        for (int o = 0; o < bank.n_embd; ++o) {
            const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(bank.n_ff);
            double acc = 0.0;
            for (int f = 0; f < bank.n_ff; ++f) acc += double(dr[f]) * double(mid[size_t(f)]);
            yr[o] = float(acc);
        }
    }
    return out;
}

struct L2Err {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool finite = true;
};

L2Err eval_l2_err(const std::vector<float>& got, const std::vector<float>& ref) {
    L2Err r;
    double sq_diff = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            r.finite = false;
            r.max_abs = std::numeric_limits<float>::infinity();
            r.rel_err = std::numeric_limits<float>::infinity();
            return r;
        }
        const double d = double(got[i]) - double(ref[i]);
        sq_diff += d * d;
        sq_ref += double(ref[i]) * double(ref[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(float(d)));
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
    return r;
}

// Exact FP32 CPU reference for grouped gate+up+SwiGLU output matching grp->member order.
std::vector<float> ref_moe_gu_grouped_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                                          const HostMmvqIdsGroup& grp, int n_used) {
    const int total = grp.start[grp.n_groups];
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);

    std::vector<std::vector<float>> wg_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wu_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.n_ff; ++o) {
            gu_tr->to_float(slot + size_t(o) * gu_rb, wg_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
            gu_tr->to_float(slot + bank.gu_bytes + size_t(o) * gu_rb, wu_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
        }
    }

    std::vector<float> mid(size_t(total) * size_t(bank.n_ff), 0.0f);
    for (int grp_i = 0; grp_i < grp.n_groups; ++grp_i) {
        const int eid = grp.expert_id[grp_i];
        const int tpl = eid % bank.n_tpl;
        for (int c = grp.start[grp_i]; c < grp.start[grp_i + 1]; ++c) {
            const int tok = grp.member[c] / n_used;
            const float* xr = x_f32.data() + size_t(tok) * size_t(bank.n_embd);
            float* mr = mid.data() + size_t(c) * size_t(bank.n_ff);
            for (int f = 0; f < bank.n_ff; ++f) {
                const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                double ag = 0.0, au = 0.0;
                for (int j = 0; j < bank.n_embd; ++j) {
                    ag += double(gr[j]) * double(xr[j]);
                    au += double(ur[j]) * double(xr[j]);
                }
                mr[f] = std::clamp(float((ag / (1.0 + std::exp(-ag))) * au), -65504.0f, 65504.0f);
            }
        }
    }
    return mid;
}

// Standalone W_down bank supporting arbitrary output dimension `no` (including non-multiple-of-64 tails).
struct DownBank {
    int d_type = 0;
    int ni = 0;
    int no = 0;
    int n_exp = 0;
    int n_tpl = 0;
    size_t d_bytes = 0;
    size_t slot_stride = 0;

    std::vector<std::vector<uint8_t>> host_slots;
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static DownBank build(int d_t, int ni_, int no_, int n_exp_, int n_tpl_, uint32_t seed) {
        DownBank b;
        b.d_type = d_t;
        b.ni = ni_;
        b.no = no_;
        b.n_exp = n_exp_;
        b.n_tpl = n_tpl_;
        b.d_bytes = q::row_bytes(d_t, ni_) * size_t(no_);
        b.slot_stride = (b.d_bytes + 63ULL) & ~63ULL;

        std::mt19937 rng(seed);
        b.host_slots.resize(size_t(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        for (int t = 0; t < n_tpl_; ++t) {
            b.host_slots[size_t(t)] = make_quant_weights(d_t, ni_, no_, rng);
            ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                              b.host_slots[size_t(t)].data(), b.d_bytes, g::kHostToDevice));
        }
        std::vector<const void*> h_tab(static_cast<size_t>(n_exp_));
        for (int e = 0; e < n_exp_; ++e) {
            h_tab[size_t(e)] = static_cast<const uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(e % n_tpl_);
        }
        b.d_table = std::make_unique<Buffer>(size_t(n_exp_) * sizeof(void*));
        b.d_table->put(h_tab.data(), size_t(n_exp_) * sizeof(void*));
        ck(g::metal::register_indirect(b.d_table->ptr, h_tab.data(), size_t(n_exp_)));
        return b;
    }

    const void* const* table_ptr() const { return static_cast<const void* const*>(d_table->ptr); }
};

std::vector<float> ref_moe_dn_f32(const DownBank& bank, const std::vector<float>& mid_f32,
                                  const HostMmvqIdsGroup& grp, int count) {
    const auto* d_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.d_type));
    const size_t d_rb = q::row_bytes(bank.d_type, bank.ni);
    std::vector<std::vector<float>> wd_f(size_t(bank.n_tpl), std::vector<float>(size_t(bank.no) * size_t(bank.ni)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.no; ++o) {
            d_tr->to_float(slot + size_t(o) * d_rb, wd_f[size_t(t)].data() + size_t(o) * size_t(bank.ni), bank.ni);
        }
    }
    std::vector<float> out(size_t(count) * size_t(bank.no), 0.0f);
    for (int grp_i = 0; grp_i < grp.n_groups; ++grp_i) {
        const int tpl = grp.expert_id[grp_i] % bank.n_tpl;
        for (int c = grp.start[grp_i]; c < grp.start[grp_i + 1]; ++c) {
            const int slot = grp.member[c];
            const float* mr = mid_f32.data() + size_t(c) * size_t(bank.ni);
            float* yr = out.data() + size_t(slot) * size_t(bank.no);
            for (int o = 0; o < bank.no; ++o) {
                const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(bank.ni);
                double acc = 0.0;
                for (int f = 0; f < bank.ni; ++f) acc += double(dr[f]) * double(mr[f]);
                yr[o] = float(acc);
            }
        }
    }
    return out;
}

int test_apple10_policy() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Must allocate 0 scratch bytes when disabled (before enabling override).
    p::metal_dense_a10_set_override(0);
    expect(!p::metal_moe_a10_enabled(), "override(0) must disable moe_a10");
    expect(!p::metal_moe_a10_q3_enabled(), "moe_a10_q3 must be false when moe_a10 is disabled");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 8), "fits must be false when disabled");
    expect(!p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "Q3 fits must be false when disabled");
    p::metal_moe_a10_set_q3_override(1);
    expect(!p::metal_moe_a10_q3_enabled(), "moe_a10_q3 override(1) must stay false when dense_a10 is disabled");
    expect(!p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "Q3 fits must stay false when dense_a10 is disabled");
    p::metal_moe_a10_set_q3_override(-1);
    p::warm_moe_a10_pipelines();
    expect(md::moe_a10_scratch_allocated_bytes() == 0, "disabled warm_moe_a10_pipelines must allocate 0 bytes");

    p::metal_dense_a10_set_override(1);
    expect(p::metal_moe_a10_enabled(), "override(1) must enable moe_a10 on Apple10");
    g::metal::set_optimize(false);
    expect(!p::metal_moe_a10_enabled(), "optimize=false must disable moe_a10");
    g::metal::set_optimize(true);
    expect(p::metal_moe_a10_enabled(), "optimize=true must re-enable moe_a10");

    // Valid Q4_K / Q5_K / Q6_K combinations (A10_BATCH_R32=1 allows M=4..32 with rr<=256)
    p::metal_a10_batch_r32_set_override(1);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 4, 8), "Q4_K/Q6_K M=4 must fit");
    expect(p::metal_moe_a10_fits(13, 13, 2048, 512, 16, 8), "Q5_K/Q5_K M=16 must fit");
    expect(p::metal_moe_a10_fits(14, 12, 4096, 2048, 16, 8), "Q6_K/Q4_K 4096/2048 M=16 must fit");
    expect(p::metal_moe_a10_fits(12, 12, 256, 256, 4, 4), "min 256/256 n_used=4 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 20, 8), "Q4_K/Q6_K M=20 must fit under A10_BATCH_R32");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 24, 8), "Q4_K/Q6_K M=24 must fit under A10_BATCH_R32");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 8), "Q4_K/Q6_K M=32 (rr=256) must fit under A10_BATCH_R32");

    // Default-OFF (mode 0) + STRATA_METAL_A10_SMALL_N mode 0/1/2/3 eligibility checks.
    p::metal_a10_small_n_set_override(0);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 0: M=1 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 0: M=2 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 0: M=3 must be rejected");
    p::metal_a10_small_n_set_override(1);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 1: M=1 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 1: M=2 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 1: M=3 must be rejected");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 4, 8), "mode 1: M=4 must fit");
    p::metal_a10_small_n_set_override(2);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 2: M=1 must be rejected");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 2: M=2 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 2: M=3 must fit");
    p::metal_a10_small_n_set_override(3);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8), "mode 3: M=1 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 2, 8), "mode 3: M=2 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "mode 3: M=3 must fit");
    p::metal_a10_small_n_set_override(0);

    // Rejected cases
    expect(!p::metal_moe_a10_fits(8, 14, 2048, 512, 8, 8), "Q8_0 gu must be rejected");
    expect(!p::metal_moe_a10_fits(12, 8, 2048, 512, 8, 8), "Q8_0 down must be rejected");
    expect(!p::metal_moe_a10_fits(17, 14, 2048, 512, 8, 8), "IQ2_XS must be rejected");
    // Q3 opt-in gate (STRATA_METAL_MOE_A10_Q3): strictly default OFF when unset.
    if (std::getenv("STRATA_METAL_MOE_A10_Q3") == nullptr) {
        expect(!p::metal_moe_a10_q3_enabled(), "moe_a10_q3 must default OFF when STRATA_METAL_MOE_A10_Q3 is unset");
        expect(!p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "IQ3_S/IQ3_S must be rejected by default");
        expect(!p::metal_moe_a10_fits(11, 23, 2048, 512, 8, 8), "Q3_K/IQ4_XS must be rejected by default");
        expect(!p::metal_moe_a10_fits(18, 18, 2048, 512, 8, 8), "IQ3_XXS/IQ3_XXS must be rejected by default");
        expect(!p::metal_moe_a10_fits(23, 23, 2048, 512, 8, 8), "IQ4_XS/IQ4_XS must be rejected by default");
    }
    p::metal_moe_a10_set_q3_override(0);
    expect(!p::metal_moe_a10_q3_enabled(), "q3 override(0) must disable moe_a10_q3");
    expect(!p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "q3 override(0) must reject IQ3_S/IQ3_S");
    expect(!p::metal_moe_a10_fits(21, 12, 2048, 512, 8, 8), "q3 override(0) must reject IQ3_S/Q4_K");
    expect(!p::metal_moe_a10_fits(12, 23, 2048, 512, 8, 8), "q3 override(0) must reject Q4_K/IQ4_XS");
    p::metal_moe_a10_set_q3_override(1);
    expect(p::metal_moe_a10_q3_enabled(), "q3 override(1) must enable moe_a10_q3 on Apple10");
    expect(p::metal_moe_a10_fits(11, 11, 2048, 512, 8, 8), "q3 override(1): Q3_K/Q3_K must fit");
    expect(p::metal_moe_a10_fits(18, 18, 2048, 512, 8, 8), "q3 override(1): IQ3_XXS/IQ3_XXS must fit");
    expect(p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "q3 override(1): IQ3_S/IQ3_S must fit");
    expect(p::metal_moe_a10_fits(23, 23, 2048, 512, 8, 8), "q3 override(1): IQ4_XS/IQ4_XS must fit");
    expect(p::metal_moe_a10_fits(21, 12, 2048, 512, 8, 8), "q3 override(1): IQ3_S/Q4_K must fit");
    expect(p::metal_moe_a10_fits(11, 23, 2048, 512, 8, 8), "q3 override(1): Q3_K/IQ4_XS must fit");
    expect(!p::metal_moe_a10_fits(17, 14, 2048, 512, 8, 8), "q3 override(1): IQ2_XS must stay rejected");
    expect(!p::metal_moe_a10_fits(10, 14, 2048, 512, 8, 8), "q3 override(1): Q2_K must stay rejected");
    // Explicit offset-alignment contract: 2B for Q3_K/IQ3_XXS/IQ3_S, 8B for IQ4_XS.
    // Rejection calls return false before scratch allocation or pipeline compilation.
    {
        const auto* dummy_tab = reinterpret_cast<const void* const*>(uintptr_t(0x1000));
        const auto* dummy_grp = reinterpret_cast<const void*>(uintptr_t(0x2000));
        const auto* dummy_x   = reinterpret_cast<const void*>(uintptr_t(0x3000));
        auto* dummy_mid       = reinterpret_cast<void*>(uintptr_t(0x4000));
        auto* dummy_out       = reinterpret_cast<float*>(uintptr_t(0x5000));
        for (int t : {11, 18, 21}) {
            expect(md::moe_a10_offset_aligned(t, 0ULL), "2B-aligned Q3 type must accept off=0");
            expect(md::moe_a10_offset_aligned(t, 2ULL), "2B-aligned Q3 type must accept 2B-only off=2");
            expect(md::moe_a10_offset_aligned(t, 4ULL), "2B-aligned Q3 type must accept off=4");
            expect(md::moe_a10_offset_aligned(t, 8ULL), "2B-aligned Q3 type must accept off=8");
            for (uint64_t bad_off : {1ULL, 3ULL}) {
                expect(!md::moe_a10_offset_aligned(t, bad_off), "2B-aligned Q3 type must reject 1B-misaligned offset");
                expect(!p::metal_moe_a10_gu(t, dummy_tab, bad_off, dummy_grp, dummy_x, 256, 256, 4, 8, nullptr),
                       "metal_moe_a10_gu must reject 1B-misaligned offset for Q3_K/IQ3_XXS/IQ3_S");
                expect(!p::metal_moe_a10_down(t, dummy_tab, bad_off, dummy_grp, dummy_out, 256, 256, 4, 8, nullptr),
                       "metal_moe_a10_down must reject 1B-misaligned offset for Q3_K/IQ3_XXS/IQ3_S");
                expect(!md::moe_a10_gu_direct_raw(t, dummy_tab, 0ULL, bad_off, dummy_grp, dummy_x, dummy_mid, 256, 256, 4, 32, 8, nullptr),
                       "moe_a10_gu_direct_raw must reject 1B-misaligned up_off for Q3_K/IQ3_XXS/IQ3_S");
                expect(!md::moe_a10_down_raw(t, dummy_tab, bad_off, dummy_grp, dummy_mid, dummy_out, 256, 256, 32, 8, nullptr),
                       "moe_a10_down_raw must reject 1B-misaligned down_off for Q3_K/IQ3_XXS/IQ3_S");
            }
        }
        expect(md::moe_a10_offset_aligned(23, 0ULL), "IQ4_XS must accept off=0");
        expect(md::moe_a10_offset_aligned(23, 8ULL), "IQ4_XS must accept 8B-only off=8");
        expect(md::moe_a10_offset_aligned(23, 16ULL), "IQ4_XS must accept off=16");
        for (uint64_t bad_off : {1ULL, 2ULL, 4ULL, 6ULL}) {
            expect(!md::moe_a10_offset_aligned(23, bad_off), "IQ4_XS must reject non-8B offset");
            expect(!p::metal_moe_a10_gu(23, dummy_tab, bad_off, dummy_grp, dummy_x, 256, 256, 4, 8, nullptr),
                   "metal_moe_a10_gu must reject 1B/2B/4B-only offset for IQ4_XS");
            expect(!p::metal_moe_a10_down(23, dummy_tab, bad_off, dummy_grp, dummy_out, 256, 256, 4, 8, nullptr),
                   "metal_moe_a10_down must reject 1B/2B/4B-only offset for IQ4_XS");
            expect(!md::moe_a10_gu_direct_raw(23, dummy_tab, 0ULL, bad_off, dummy_grp, dummy_x, dummy_mid, 256, 256, 4, 32, 8, nullptr),
                   "moe_a10_gu_direct_raw must reject 1B/2B/4B-only up_off for IQ4_XS");
            expect(!md::moe_a10_down_raw(23, dummy_tab, bad_off, dummy_grp, dummy_mid, dummy_out, 256, 256, 32, 8, nullptr),
                   "moe_a10_down_raw must reject 1B/2B/4B-only down_off for IQ4_XS");
        }
    }
    p::metal_moe_a10_set_q3_override(-1);
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 3, 8), "M=3 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 33, 8), "M=33 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 9), "M=32 n_used=9 (rr=288 > 256) must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 0), "n_used=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 384, 512, 8, 8), "ni%256!=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 384, 8, 8), "n_ff%256!=0 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 4096, 16, 8), "mid_h > 512 KiB must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 256, 256, 16, 17), "rr > 256 must be rejected");
    expect(p::metal_moe_a10_fits(12, 14, 4096, 512, 16, 16), "direct read must not require x_grp_h");

    // A10_BATCH_R32=0 rollback must revert max decode rows to Checkpoint #4 (<=16).
    p::metal_a10_batch_r32_set_override(0);
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 16, 8), "A10_BATCH_R32=0: M=16 must still fit");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 17, 8), "A10_BATCH_R32=0: M=17 must be rejected");
    expect(!p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 8), "A10_BATCH_R32=0: M=32 must be rejected");
    p::metal_a10_batch_r32_set_override(-1);

    p::metal_a10_small_n_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) std::printf("PASS Apple10 moe_a10 policy, disabled zero-VRAM, & eligibility checks\n");
    return bad;
}

std::vector<int32_t> make_multi_regime_ids(int M, int n_used) {
    // Construct deterministic routing covering m=1, m=2..4, m=8..16, and m>16 (when rr permits).
    const int rr = M * n_used;
    std::vector<int32_t> ids(size_t(rr), 0);
    if (rr >= 256) {
        // M=32, n_used=8 (rr=256): m=48, 33, 24, 17, 16, 12, 8, 4, 3, 2, rest m=1
        const int sizes[] = {48, 33, 24, 17, 16, 12, 8, 4, 3, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else if (rr >= 192) {
        // M=24, n_used=8 (rr=192): m=37, 24, 17, 16, 12, 8, 4, 3, 2, rest m=1
        const int sizes[] = {37, 24, 17, 16, 12, 8, 4, 3, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else if (rr >= 64) {
        // m=21, 16, 11, 8, 4, 2, rest m=1
        const int sizes[] = {21, 16, 11, 8, 4, 2};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
        while (pos < rr) ids[size_t(pos++)] = eid++;
    } else {
        // M=4, n_used=8 (rr=32): m=17, 8, 4, 2, 1
        const int sizes[] = {17, 8, 4, 2, 1};
        int pos = 0, eid = 0;
        for (int sz : sizes) {
            for (int k = 0; k < sz && pos < rr; ++k) ids[size_t(pos++)] = eid;
            ++eid;
        }
    }
    return ids;
}

int test_apple10_gu_direct_parity(g::Stream s) {
    struct GuFmt {
        const char* name;
        int gu_type;
    };
    const GuFmt fmts[] = {
        {"Q4_K", 12},
        {"Q5_K", 13},
        {"Q6_K", 14},
    };
    constexpr int kNi = 1024, kNFf = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.gu_type, kNi, kNFf, 128, 8, uint32_t(11000 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
            runs.push_back({"zipf", M, gen_routing(64, kNUsed, M, 1.2, uint32_t(12000 + fi * 31 + M))});
            runs.push_back({"unif", M, gen_routing(64, kNUsed, M, 0.0, uint32_t(13000 + fi * 31 + M))});
        }
        runs.push_back({"regime_m4", 4, make_multi_regime_ids(4, kNUsed)});
        runs.push_back({"regime_m12", 12, make_multi_regime_ids(12, kNUsed)});
        runs.push_back({"regime_m24", 24, make_multi_regime_ids(24, kNUsed)});
        runs.push_back({"regime_m32", 32, make_multi_regime_ids(32, kNUsed)});

        for (const auto& rs : runs) {
            const int rr = rs.M * kNUsed;
            auto x_host = make_unit_rms_x(rs.M, kNi, uint32_t(14000 + total_checks));
            Buffer d_x(x_host);
            Buffer d_xh(size_t(rs.M) * size_t(kNi) * sizeof(uint16_t));
            md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, rs.M * kNi, s);

            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            ck(g::memset_async(d_grp.ptr, 0xFF, k::kMmvqIdsGroupBytes, s));
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            Buffer d_mid(size_t(rr) * size_t(kNFf) * sizeof(uint16_t));
            ck(g::memset_async(d_mid.ptr, 0xFF, size_t(rr) * size_t(kNFf) * sizeof(uint16_t), s));
            const bool ok = md::moe_a10_gu_direct_raw(
                fc.gu_type, bank.table_ptr(), 0ULL, bank.gu_bytes, d_grp.ptr, d_xh.ptr, d_mid.ptr,
                kNi, kNFf, rs.M, rr, kNUsed, s);
            if (!ok) {
                std::printf("FAIL gu_direct %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));

            HostMmvqIdsGroup got_grp{};
            ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
            auto ref = ref_moe_gu_grouped_f32(bank, x_host, got_grp, kNUsed);
            auto got_h = d_mid.read<uint16_t>(size_t(rr) * size_t(kNFf));
            std::vector<float> got_f(got_h.size());
            for (size_t i = 0; i < got_h.size(); ++i) got_f[i] = ggml_fp16_to_fp32(got_h[i]);

            auto st = eval_l2_err(got_f, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL gu_direct %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 NOGATHER=1 gu_direct isolated parity: %d/%d cases (Q4_K/Q5_K/Q6_K, M=4..32, all m regimes), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_dn_parity(g::Stream s) {
    struct DnFmt {
        const char* name;
        int d_type;
    };
    const DnFmt fmts[] = {
        {"Q6_K", 14},
        {"Q5_K", 13},
        {"Q4_K", 12},
    };
    constexpr int kNi = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    // Standard aligned width + non-multiple-of-16 / non-multiple-of-4 tail widths.
    const int tail_nos[] = {272, 288, 304, 276, 275};
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];

        // 1) Standard width (no=1024) across M in {4, 8, 12, 15, 16, 20, 24, 32}
        {
            const int no = 1024;
            auto bank = DownBank::build(fc.d_type, kNi, no, 128, 8, uint32_t(21000 + fi * 97));
            for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
                const int rr = M * kNUsed;
                std::vector<std::pair<const char*, std::vector<int32_t>>> routings = {
                    {"zipf", gen_routing(64, kNUsed, M, 1.2, uint32_t(22000 + fi * 31 + M))},
                    {"unif", gen_routing(64, kNUsed, M, 0.0, uint32_t(23000 + fi * 31 + M))},
                };
                if (M == 24 || M == 32) routings.push_back({"regime", make_multi_regime_ids(M, kNUsed)});

                for (const auto& [tag, ids] : routings) {
                    auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(24000 + total_checks));
                    Buffer d_mid_f(mid_f);
                    Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
                    md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

                    Buffer d_ids(size_t(rr) * sizeof(int32_t));
                    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                    ck(g::stream_synchronize(s));

                    HostMmvqIdsGroup got_grp{};
                    ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                    auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

                    Buffer d_out(size_t(rr) * size_t(no) * sizeof(float));
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(no) * sizeof(float), s));
                    const bool ok = md::moe_a10_down_raw(
                        fc.d_type, bank.table_ptr(), 0ULL, d_grp.ptr, d_mid_h.ptr, d_out.as(),
                        kNi, no, rr, kNUsed, s);
                    if (!ok) {
                        std::printf("FAIL dn %s %s M=%d no=%d: dispatch returned false\n", fc.name, tag, M, no);
                        ++bad;
                        ++total_checks;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(no));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL dn %s %s M=%d no=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    fc.name, tag, M, no, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }

        // 2) Non-multiple-of-16/4 `no` tail checks
        for (int no : tail_nos) {
            auto bank = DownBank::build(fc.d_type, kNi, no, 128, 4, uint32_t(25000 + fi * 1000 + no));
            for (int M : {4, 8, 24, 32}) {
                const int rr = M * kNUsed;
                const auto ids = (M >= 24) ? make_multi_regime_ids(M, kNUsed)
                                           : gen_routing(64, kNUsed, M, 1.2, uint32_t(26000 + fi * 100 + no + M));
                auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(27000 + total_checks));
                Buffer d_mid_f(mid_f);
                Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
                md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                ck(g::stream_synchronize(s));

                HostMmvqIdsGroup got_grp{};
                ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

                Buffer d_out(size_t(rr) * size_t(no) * sizeof(float));
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(no) * sizeof(float), s));
                const bool ok = md::moe_a10_down_raw(
                    fc.d_type, bank.table_ptr(), 0ULL, d_grp.ptr, d_mid_h.ptr, d_out.as(),
                    kNi, no, rr, kNUsed, s);
                if (!ok) {
                    std::printf("FAIL dn_tail %s M=%d no=%d: dispatch returned false\n", fc.name, M, no);
                    ++bad;
                    ++total_checks;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(no));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                ++total_checks;
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL dn_tail %s M=%d no=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                fc.name, M, no, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 down (16 cols/TG) isolated + tail parity: %d/%d cases, worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_moe_parity(g::Stream s) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q4_K/Q6_K", 12, 14, 1024, 512},
        {"Q5_K/Q5_K", 13, 13, 1024, 512},
        {"Q4_K/Q4_K", 12, 12, 1024, 512},
        {"Q6_K/Q6_K", 14, 14, 1024, 512},
        {"Q6_K/Q4_K", 14, 12, 1024, 512},
    };
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmt_cases); ++fi) {
        const auto& fc = fmt_cases[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, 64, 8, uint32_t(1000 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            int n_used;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {4, 8, 12, 15, 16, 20, 24, 32}) {
            runs.push_back({"zipf", M, 8, gen_routing(64, 8, M, 1.2, uint32_t(2000 + fi * 31 + M))});
            runs.push_back({"unif", M, 8, gen_routing(64, 8, M, 0.0, uint32_t(3000 + fi * 31 + M))});
        }
        // Non-8 n_used check (n_used = 4)
        runs.push_back({"nused4", 8, 4, gen_routing(32, 4, 8, 1.0, uint32_t(4000 + fi))});
        // m > 16 duplicate-expert stress test (m=37, 17, 9, 1 -> tiles 16+16+5, 16+1, 9, 1)
        {
            std::vector<int32_t> dup_ids(64, 0);
            for (int i = 37; i < 54; ++i) dup_ids[size_t(i)] = 1;
            for (int i = 54; i < 63; ++i) dup_ids[size_t(i)] = 2;
            dup_ids[63] = 3;
            runs.push_back({"dup_m_gt_16", 8, 8, dup_ids});
        }

        for (const auto& rs : runs) {
            if (rs.M > p::metal_a10_max_decode_rows()) continue;
            const int rr = rs.M * rs.n_used;
            auto x_host = make_unit_rms_x(rs.M, fc.ni, uint32_t(5000 + total_checks));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, rs.n_used);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(fc.ni) * sizeof(float));

            void* xh = p::metal_dense_a10_to_half(d_x.as(), fc.ni, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(fc.ni) * sizeof(float), s));
            const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu_type, bank.table_ptr(), bank.gu_bytes,
                                                         d_grp.ptr, xh, fc.ni, fc.n_ff, rs.M, rs.n_used, s);
            const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.d_type, bank.table_ptr(), bank.down_off,
                                                              d_grp.ptr, d_out.as(), fc.n_ff, fc.ni, rs.M, rs.n_used, s);
            if (!ok_dn) {
                std::printf("FAIL %s %s M=%d n_used=%d: dispatch returned false\n",
                            fc.name, rs.tag, rs.M, rs.n_used);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_out.read(size_t(rr) * size_t(fc.ni));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL %s %s M=%d n_used=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, rs.n_used,
                            int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 e2e parity: %d/%d cases (M=4..32), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_small_n_moe_parity(g::Stream s) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q4_K/Q6_K", 12, 14, 1024, 512},
        {"Q5_K/Q5_K", 13, 13, 1024, 512},
        {"Q6_K/Q6_K", 14, 14, 1024, 512},
    };
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    p::metal_a10_small_n_set_override(3);

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmt_cases); ++fi) {
        const auto& fc = fmt_cases[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, 32, 8, uint32_t(7100 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            int n_used;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        for (int M : {1, 2, 3}) {
            const int rr = M * 8;
            // All-distinct experts (pure m==1 0-TGSM path).
            std::vector<int32_t> distinct_ids(static_cast<size_t>(rr));
            for (int i = 0; i < rr; ++i) distinct_ids[size_t(i)] = i % 32;
            runs.push_back({"distinct_m1", M, 8, distinct_ids});
            // Shared experts across tokens (exercises m==2 and m==3 COOP_K4 paths alongside m==1).
            if (M >= 2) {
                std::vector<int32_t> shared_ids(static_cast<size_t>(rr));
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < 8; ++k) {
                        shared_ids[size_t(t * 8 + k)] = (k < 4) ? k : (4 + t * 4 + (k - 4));
                    }
                }
                runs.push_back({"shared_m23", M, 8, shared_ids});
            }
        }

        for (const auto& rs : runs) {
            if (!p::metal_moe_a10_fits(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, rs.M, rs.n_used)) {
                std::printf("FAIL small_n moe_a10_fits(%s %s M=%d): expected true in mode 3\n",
                            fc.name, rs.tag, rs.M);
                ++bad;
                continue;
            }
            const int rr = rs.M * rs.n_used;
            auto x_host = make_unit_rms_x(rs.M, fc.ni, uint32_t(7500 + total_checks));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, rs.n_used);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(fc.ni) * sizeof(float));

            void* xh = p::metal_dense_a10_to_half(d_x.as(), fc.ni, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(fc.ni) * sizeof(float), s));
            const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu_type, bank.table_ptr(), bank.gu_bytes,
                                                         d_grp.ptr, xh, fc.ni, fc.n_ff, rs.M, rs.n_used, s);
            const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.d_type, bank.table_ptr(), bank.down_off,
                                                              d_grp.ptr, d_out.as(), fc.n_ff, fc.ni, rs.M, rs.n_used, s);
            if (!ok_dn) {
                std::printf("FAIL small_n %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_out.read(size_t(rr) * size_t(fc.ni));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL small_n %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    p::metal_a10_small_n_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 small_n parity (M=1..3): %d/%d cases, worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_graph_replay(g::Stream s) {
    p::warm_moe_a10_pipelines();

    const int ni = 2048, n_ff = 512, M = 12, n_used = 8, rr = M * n_used;
    auto bank = ExpertBank::build(12, 14, ni, n_ff, 256, 8, 7777);
    auto ids = gen_routing(256, n_used, M, 1.2, 8888);
    auto x_host = make_unit_rms_x(M, ni, 9999);
    auto ref = ref_moe_f32(bank, x_host, ids, n_used);

    Buffer d_x(x_host);
    Buffer d_ids(size_t(rr) * sizeof(int32_t));
    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    Buffer d_out(size_t(rr) * size_t(ni) * sizeof(float));

    auto run_seq = [&]() -> bool {
        void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, M, s, false);
        if (!xh) return false;
        p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
        if (!p::metal_moe_a10_gu(12, bank.table_ptr(), bank.gu_bytes, d_grp.ptr, xh, ni, n_ff, M, n_used, s)) {
            return false;
        }
        return p::metal_moe_a10_down(14, bank.table_ptr(), bank.down_off, d_grp.ptr, d_out.as(), n_ff, ni, M, n_used, s);
    };

    // Eager baseline
    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
    if (!run_seq()) {
        std::printf("FAIL graph_replay: eager sequence failed\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto eager = d_out.read(size_t(rr) * size_t(ni));
    auto st = eval_l2_err(eager, ref);
    if (!st.finite || st.rel_err >= 3e-3f) {
        std::printf("FAIL graph_replay eager parity: finite=%d rel_err=%.3e\n", int(st.finite), st.rel_err);
        return 1;
    }

    // Capture into Metal ICB Graph
    ck(g::begin_capture(s));
    const bool cap_ok = run_seq();
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("FAIL graph_replay: capture sequence failed\n");
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        auto got = d_out.read(size_t(rr) * size_t(ni));
        if (std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
            std::printf("FAIL graph_replay rep=%d: output not bitwise identical to eager\n", rep);
            ++bad;
        }
    }
    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (bitwise identical, rel_err=%.3e)\n", st.rel_err);
    }
    return bad;
}

int test_apple10_q3_graph_replay_case(g::Stream s, const char* label, int gu_type, int d_type,
                                      bool capture_first) {
    p::metal_moe_a10_set_q3_override(1);
    p::warm_moe_a10_pipelines();

    constexpr int ni = 2048, n_ff = 512, M = 12, n_used = 8, rr = M * n_used;
    const uint32_t seed_base = uint32_t(51000 + gu_type * 131 + d_type * 17);
    auto bank = ExpertBank::build(gu_type, d_type, ni, n_ff, 256, 8, seed_base);
    auto ids = gen_routing(256, n_used, M, 1.2, seed_base + 1u);
    auto x_host = make_unit_rms_x(M, ni, seed_base + 2u);
    auto ref = ref_moe_f32(bank, x_host, ids, n_used);

    Buffer d_x(x_host);
    Buffer d_ids(size_t(rr) * sizeof(int32_t));
    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    Buffer d_out(size_t(rr) * size_t(ni) * sizeof(float));

    auto run_seq = [&]() -> bool {
        void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, M, s, false);
        if (!xh) return false;
        p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
        if (!p::metal_moe_a10_gu(gu_type, bank.table_ptr(), bank.gu_bytes, d_grp.ptr, xh, ni, n_ff, M, n_used, s)) {
            return false;
        }
        return p::metal_moe_a10_down(d_type, bank.table_ptr(), bank.down_off, d_grp.ptr, d_out.as(), n_ff, ni, M, n_used, s);
    };

    auto restore = []() {
        p::metal_moe_a10_set_q3_override(-1);
    };

    g::Graph gr{};
    g::GraphExec ex{};
    std::vector<float> eager;
    L2Err st{};

    auto do_eager = [&]() -> bool {
        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
        if (!run_seq()) {
            std::printf("FAIL q3_graph_replay(%s): eager sequence failed\n", label);
            return false;
        }
        ck(g::stream_synchronize(s));
        eager = d_out.read(size_t(rr) * size_t(ni));
        st = eval_l2_err(eager, ref);
        if (!st.finite || st.rel_err >= 3e-3f) {
            std::printf("FAIL q3_graph_replay(%s) eager parity: finite=%d rel_err=%.3e\n",
                        label, int(st.finite), st.rel_err);
            return false;
        }
        return true;
    };

    auto do_capture = [&]() -> bool {
        ck(g::begin_capture(s));
        const bool cap_ok = run_seq();
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL q3_graph_replay(%s): capture sequence failed\n", label);
            return false;
        }
        ck(g::graph_instantiate(&ex, gr));
        return true;
    };

    if (capture_first) {
        if (!do_capture()) { restore(); return 1; }
        if (!do_eager()) {
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
            restore();
            return 1;
        }
    } else {
        if (!do_eager()) { restore(); return 1; }
        if (!do_capture()) { restore(); return 1; }
    }

    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(ni) * sizeof(float), s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        auto got = d_out.read(size_t(rr) * size_t(ni));
        if (std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
            std::printf("FAIL q3_graph_replay(%s) rep=%d: output not bitwise identical to eager\n", label, rep);
            ++bad;
        }
    }
    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    restore();
    if (bad == 0) {
        std::printf("PASS Apple10 Q3 ICB Graph capture & 3x replay (%s, lazy_first_cap=%d, bitwise identical, rel_err=%.3e)\n",
                    label, int(capture_first), st.rel_err);
    }
    return bad;
}

int test_apple10_q3_graph_replay(g::Stream s) {
    struct Case {
        const char* label;
        int type;
    };
    const Case cases[] = {
        {"Q3_K/Q3_K",       11},
        {"IQ3_XXS/IQ3_XXS", 18},
        {"IQ3_S/IQ3_S",     21},
        {"IQ4_XS/IQ4_XS",   23},
    };
    int bad = 0;
    for (const auto& c : cases) {
        bad += test_apple10_q3_graph_replay_case(s, c.label, c.type, c.type, /*capture_first=*/false);
    }
    return bad;
}

void run_apple10_bench(g::Stream s) {
    struct BenchFmt {
        const char* label;
        int gu_type;
        int d_type;
    };
    const BenchFmt fmts[] = {
        {"Q4_K/Q6_K", 12, 14},
        {"Q5_K/Q5_K", 13, 13},
    };
    constexpr int kNi = 2048, kNFf = 512, kNExp = 256, kNUsed = 8;
    constexpr int kCopies = 16;  // Rotate expert pools to stay cold in L2/SLC

    std::printf("\n=== Apple10 moe_a10 vs cur_k1g_mma A/B (ni=%d, n_ff=%d, n_exp=%d, n_used=%d) ===\n",
                kNi, kNFf, kNExp, kNUsed);
    for (const auto& f : fmts) {
        const size_t gu_b = q::row_bytes(f.gu_type, kNi) * size_t(kNFf);
        const size_t down_off = 2ULL * gu_b;
        const size_t d_b = q::row_bytes(f.d_type, kNFf) * size_t(kNi);
        const size_t slot_stride = (down_off + d_b + 63ULL) & ~63ULL;
        const size_t total_slots = size_t(kNExp);
        // Build one full 256-expert pool (~300 MB for Q4_K/Q6_K) rotated across different routings.
        std::mt19937 rng(4242 + uint32_t(f.gu_type));
        auto wg = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wu = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wd = make_quant_weights(f.d_type, kNFf, kNi, rng);
        std::vector<uint8_t> one_slot(down_off + d_b);
        std::memcpy(one_slot.data(), wg.data(), gu_b);
        std::memcpy(one_slot.data() + gu_b, wu.data(), gu_b);
        std::memcpy(one_slot.data() + down_off, wd.data(), d_b);

        Buffer d_pool(slot_stride * total_slots);
        std::vector<const void*> h_tab(total_slots);
        for (size_t e = 0; e < total_slots; ++e) {
            uint8_t* dst = static_cast<uint8_t*>(d_pool.ptr) + e * slot_stride;
            ck(g::memcpy_sync(dst, one_slot.data(), one_slot.size(), g::kHostToDevice));
            h_tab[e] = dst;
        }
        Buffer d_table(total_slots * sizeof(void*));
        d_table.put(h_tab.data(), total_slots * sizeof(void*));
        ck(g::metal::register_indirect(d_table.ptr, h_tab.data(), total_slots));
        const void* const* table = static_cast<const void* const*>(d_table.ptr);

        auto x_host = make_unit_rms_x(16, kNi, 1234);
        Buffer d_x(x_host);
        Buffer d_xq(16ULL * k::native_q8_1_bytes(kNi));
        Buffer d_q8(128ULL * k::native_q8_1_bytes(kNFf));
        Buffer d_grp(k::kMmvqIdsGroupBytes);
        Buffer d_out(128ULL * size_t(kNi) * sizeof(float));

        std::printf("\nFormat %s (slot=%.1f KiB)\n", f.label, double(down_off + d_b) / 1024.0);
        std::printf("%3s | %4s | %9s | %9s | %7s | %10s\n",
                    "M", "uniq", "cur_us", "a10_us", "speedup", "a10_GB/s");

        for (int M : {4, 8, 12, 15, 16}) {
            const int rr = M * kNUsed;
            std::vector<std::unique_ptr<Buffer>> d_ids_rot;
            int sum_uniq = 0;
            for (int r = 0; r < kCopies; ++r) {
                auto ids = gen_routing(kNExp, kNUsed, M, 1.2, uint32_t(7000 + M * 100 + r));
                std::vector<int32_t> u = ids;
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                sum_uniq += int(u.size());
                auto buf = std::make_unique<Buffer>(size_t(rr) * sizeof(int32_t));
                buf->put(ids.data(), size_t(rr) * sizeof(int32_t));
                d_ids_rot.push_back(std::move(buf));
            }
            const double avg_uniq = double(sum_uniq) / double(kCopies);
            const double dedup_bytes = avg_uniq * double(down_off + d_b);
            const size_t xq_row = k::native_q8_1_bytes(kNi);
            const size_t q8_row = k::native_q8_1_bytes(kNFf);

            auto run_cur = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                k::native_quantize_q8_1(d_x.as(), d_xq.ptr, kNi * M, 1, s);
                k::native_mmvq_ids_group(ids_p, rr, d_grp.ptr, s);
                const p::MmvqIdsGuSwiglu gu{table, ids_p, 0, gu_b, d_xq.ptr, xq_row, kNUsed, d_q8.ptr, d_grp.ptr, true};
                p::native_mmvq_ids_gu_swiglu_q8(f.gu_type, gu, rr, kNi, kNFf, s);
                const k::MmvqIds dn{table, ids_p, down_off, d_q8.ptr, q8_row, 1, d_out.as(), size_t(kNi), 0, d_grp.ptr, true};
                k::native_mmvq_ids(f.d_type, dn, rr, kNFf, kNi, s);
            };
            auto run_a10 = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                p::metal_moe_a10_group_sort_desc(ids_p, rr, d_grp.ptr, s);
                p::metal_moe_a10_gu(f.gu_type, table, gu_b, d_grp.ptr, xh, kNi, kNFf, M, kNUsed, s);
                p::metal_moe_a10_down(f.d_type, table, down_off, d_grp.ptr, d_out.as(), kNFf, kNi, M, kNUsed, s);
            };

            auto measure_us = [&](auto&& fn) {
                for (int w = 0; w < 4; ++w) fn(w);
                ck(g::stream_synchronize(s));
                double best = 1e30;
                const int reps = 48;
                for (int rd = 0; rd < 3; ++rd) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < reps; ++i) fn(i);
                    ck(g::stream_synchronize(s));
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0).count() / reps;
                    best = std::min(best, us);
                }
                return best;
            };

            const double cur_us = measure_us(run_cur);
            const double a10_us = measure_us(run_a10);
            std::printf("%3d | %4.1f | %9.1f | %9.1f | %6.2fx | %10.1f\n",
                        M, avg_uniq, cur_us, a10_us, cur_us / a10_us, dedup_bytes / a10_us / 1e3);
        }

        // Isolated SLC-cold tables for direct gu & 16-col dn
        Buffer d_xh(16ULL * size_t(kNi) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, 16 * kNi, s);
        auto mid_seed = make_unit_rms_x(128, kNFf, 5678);
        Buffer d_mid_f(mid_seed);
        Buffer d_mid_h(128ULL * size_t(kNFf) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, 128 * kNFf, s);
        ck(g::stream_synchronize(s));

        const char* gu_tag = (f.gu_type == 12) ? "Q4_K" : (f.gu_type == 13 ? "Q5_K" : "Q6_K");
        const char* dn_tag = (f.d_type == 14) ? "Q6_K" : (f.d_type == 13 ? "Q5_K" : "Q4_K");

        struct DistSpec {
            const char* name;
            double zipf;
        };
        const DistSpec dists[] = {
            {"skewed", 1.2},
            {"uniform", 0.0},
        };

        std::printf("\n--- Isolated SLC-cold GU (%s) & DN (%s, 16-col) (ni=%d, n_ff=%d) ---\n",
                    gu_tag, dn_tag, kNi, kNFf);
        std::printf("%7s | %3s | %4s | %9s | %9s | %9s | %9s\n",
                    "dist", "M", "uniq", "gu_us", "gu_GB/s", "dn_us", "dn_GB/s");

        for (const auto& ds : dists) {
            for (int M : {4, 8, 15}) {
                const int rr = M * kNUsed;
                std::vector<std::unique_ptr<Buffer>> d_grp_rot;
                int sum_uniq = 0;
                for (int r = 0; r < kCopies; ++r) {
                    auto ids = gen_routing(kNExp, kNUsed, M, ds.zipf,
                                           uint32_t(8000 + (ds.zipf > 0.0 ? 0 : 1000) + M * 50 + r));
                    std::vector<int32_t> u = ids;
                    std::sort(u.begin(), u.end());
                    u.erase(std::unique(u.begin(), u.end()), u.end());
                    sum_uniq += int(u.size());
                    Buffer d_ids_tmp(size_t(rr) * sizeof(int32_t));
                    d_ids_tmp.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    auto gb = std::make_unique<Buffer>(k::kMmvqIdsGroupBytes);
                    md::moe_a10_group_sort_desc_raw(d_ids_tmp.as<int32_t>(), rr, gb->ptr, s);
                    d_grp_rot.push_back(std::move(gb));
                }
                ck(g::stream_synchronize(s));
                const double avg_uniq = double(sum_uniq) / double(kCopies);
                const double gu_dedup_b = avg_uniq * 2.0 * double(gu_b);
                const double dn_dedup_b = avg_uniq * double(d_b);

                auto measure_us = [&](auto&& fn) {
                    for (int w = 0; w < 4; ++w) fn(w);
                    ck(g::stream_synchronize(s));
                    double best = 1e30;
                    const int reps = 48;
                    for (int rd = 0; rd < 3; ++rd) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < reps; ++i) fn(i);
                        ck(g::stream_synchronize(s));
                        const double us = std::chrono::duration<double, std::micro>(
                                              std::chrono::steady_clock::now() - t0).count() / reps;
                        best = std::min(best, us);
                    }
                    return best;
                };

                const double gu_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_gu_direct_raw(f.gu_type, table, 0ULL, gu_b, gp, d_xh.ptr, d_mid_h.ptr,
                                              kNi, kNFf, M, rr, kNUsed, s);
                });
                const double dn_us = measure_us([&](int r) {
                    void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                    md::moe_a10_down_raw(f.d_type, table, down_off, gp, d_mid_h.ptr, d_out.as(),
                                         kNFf, kNi, rr, kNUsed, s);
                });
                std::printf("%7s | %3d | %4.1f | %9.1f | %9.1f | %9.1f | %9.1f\n",
                            ds.name, M, avg_uniq,
                            gu_us, gu_dedup_b / gu_us / 1e3,
                            dn_us, dn_dedup_b / dn_us / 1e3);
            }
        }
    }
}

int test_apple10_q3_moe_parity(g::Stream s) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q3_K/Q3_K",       11, 11, 1024, 512},
        {"IQ3_XXS/IQ3_XXS", 18, 18, 1024, 512},
        {"IQ3_S/IQ3_S",     21, 21, 1024, 512},
        {"IQ4_XS/IQ4_XS",   23, 23, 1024, 512},
        {"IQ3_S/Q4_K",      21, 12, 1024, 512},
        {"Q3_K/IQ4_XS",     11, 23, 1024, 512},
    };
    constexpr float kRelTol = 3e-3f;
    int bad = 0;
    int total_checks = 0;
    float worst_rel = 0.0f;

    p::metal_moe_a10_set_q3_override(1);
    p::metal_a10_small_n_set_override(3);
    p::metal_a10_batch_r32_set_override(1);

    Buffer d_grp(k::kMmvqIdsGroupBytes);
    for (size_t fi = 0; fi < std::size(fmt_cases); ++fi) {
        const auto& fc = fmt_cases[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, 128, 8, uint32_t(41000 + fi * 97));

        struct RunSpec {
            const char* tag;
            int M;
            std::vector<int32_t> ids;
        };
        std::vector<RunSpec> runs;
        {
            std::vector<int32_t> m1_ids(8);
            for (int i = 0; i < 8; ++i) m1_ids[size_t(i)] = i * 3;
            runs.push_back({"m1_distinct", 1, std::move(m1_ids)});
        }
        for (int M : {4, 8, 16}) {
            runs.push_back({"zipf", M, gen_routing(64, 8, M, 1.2, uint32_t(42000 + fi * 31 + M))});
        }
        runs.push_back({"regime_m24", 24, make_multi_regime_ids(24, 8)});
        runs.push_back({"regime_m32", 32, make_multi_regime_ids(32, 8)});

        for (const auto& rs : runs) {
            constexpr int kNUsed = 8;
            const int rr = rs.M * kNUsed;
            if (!p::metal_moe_a10_fits(fc.gu_type, fc.d_type, fc.ni, fc.n_ff, rs.M, kNUsed)) {
                std::printf("FAIL q3_parity fits %s %s M=%d\n", fc.name, rs.tag, rs.M);
                ++bad;
                continue;
            }
            auto x_host = make_unit_rms_x(rs.M, fc.ni, uint32_t(43000 + total_checks));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(fc.ni) * sizeof(float));

            void* xh = p::metal_dense_a10_to_half(d_x.as(), fc.ni, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(fc.ni) * sizeof(float), s));
            const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu_type, bank.table_ptr(), bank.gu_bytes,
                                                         d_grp.ptr, xh, fc.ni, fc.n_ff, rs.M, kNUsed, s);
            const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.d_type, bank.table_ptr(), bank.down_off,
                                                              d_grp.ptr, d_out.as(), fc.n_ff, fc.ni, rs.M, kNUsed, s);
            if (!ok_dn) {
                std::printf("FAIL q3_parity %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_out.read(size_t(rr) * size_t(fc.ni));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL q3_parity %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                int shown = 0;
                for (size_t i = 0; i < ref.size() && shown < 5; ++i) {
                    const float ad = std::fabs(got[i] - ref[i]);
                    if (!std::isfinite(ad) || ad > 0.5f) {
                        const int slot = int(i / size_t(fc.ni));
                        const int col = int(i % size_t(fc.ni));
                        std::printf("   diff slot=%d eid=%d col=%d got=%g ref=%g ad=%g\n",
                                    slot, rs.ids[size_t(slot)], col, got[i], ref[i], ad);
                        ++shown;
                    }
                }
                ++bad;
            }
        }
    }

    // Odd-nb Q3 cases: (768, 768) and (768, 256) exercise odd-row 2B-only alignment for Q3_K/IQ3_XXS/IQ3_S,
    // 8B-only row alignment for IQ4_XS, unbalanced sb_start..sb_end SG skew, and 0-iteration SGs (nb < 4 / nb == 1).
    {
        const struct { const char* name; int type; } odd_fmts[] = {
            {"Q3_K", 11}, {"IQ3_XXS", 18}, {"IQ3_S", 21}, {"IQ4_XS", 23},
        };
        const struct { int ni; int n_ff; } odd_shapes[] = {
            {768, 768},
            {768, 256},
        };
        for (size_t si = 0; si < std::size(odd_shapes); ++si) {
            const int oni = odd_shapes[si].ni;
            const int onf = odd_shapes[si].n_ff;
            for (size_t fi = 0; fi < std::size(odd_fmts); ++fi) {
                const auto& of = odd_fmts[fi];
                auto bank = ExpertBank::build(of.type, of.type, oni, onf, 128, 4,
                                              uint32_t(44000 + si * 500 + fi * 97));
                for (int M : {1, 4, 24}) {
                    constexpr int kNUsed = 8;
                    const int rr = M * kNUsed;
                    std::vector<int32_t> ids;
                    if (M == 1) {
                        ids.resize(8);
                        for (int i = 0; i < 8; ++i) ids[size_t(i)] = i * 3 + 1;
                    } else if (M == 24) {
                        ids = make_multi_regime_ids(24, kNUsed);
                    } else {
                        ids = gen_routing(64, kNUsed, M, 1.2, uint32_t(44500 + si * 100 + fi * 17 + M));
                    }
                    auto x_host = make_unit_rms_x(M, oni, uint32_t(44800 + total_checks));
                    auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);

                    Buffer d_x(x_host);
                    Buffer d_ids(size_t(rr) * sizeof(int32_t));
                    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    Buffer d_out(size_t(rr) * size_t(oni) * sizeof(float));

                    void* xh = p::metal_dense_a10_to_half(d_x.as(), oni, M, s, false);
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);

                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(oni) * sizeof(float), s));
                    const bool ok_gu = xh && p::metal_moe_a10_gu(of.type, bank.table_ptr(), bank.gu_bytes,
                                                                 d_grp.ptr, xh, oni, onf, M, kNUsed, s);
                    const bool ok_dn = ok_gu && p::metal_moe_a10_down(of.type, bank.table_ptr(), bank.down_off,
                                                                      d_grp.ptr, d_out.as(), onf, oni, M, kNUsed, s);
                    if (!ok_dn) {
                        std::printf("FAIL q3_odd_nb %s (%dx%d) M=%d: dispatch returned false\n",
                                    of.name, oni, onf, M);
                        ++bad;
                        ++total_checks;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(oni));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL q3_odd_nb %s (%dx%d) M=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    of.name, oni, onf, M, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }
    }

    // Non-multiple-of-16/4 down-projection tail check (no in {275, 260}) for all 4 Q3 types across m==1 and m>=2.
    {
        const struct { const char* name; int type; } tail_fmts[] = {
            {"Q3_K", 11}, {"IQ3_XXS", 18}, {"IQ3_S", 21}, {"IQ4_XS", 23},
        };
        const int tail_nos[] = {275, 260};
        constexpr int kNi = 512, kNUsed = 8;
        for (int kNo : tail_nos) {
            for (size_t fi = 0; fi < std::size(tail_fmts); ++fi) {
                const auto& tf = tail_fmts[fi];
                auto bank = DownBank::build(tf.type, kNi, kNo, 128, 4, uint32_t(45000 + kNo * 13 + fi * 131));
                for (int M : {1, 4, 24}) {
                    const int rr = M * kNUsed;
                    std::vector<int32_t> ids;
                    if (M == 1) {
                        ids.resize(8);
                        for (int i = 0; i < 8; ++i) ids[size_t(i)] = i * 5;
                    } else if (M == 24) {
                        ids = make_multi_regime_ids(24, kNUsed);
                    } else {
                        ids = gen_routing(64, kNUsed, M, 1.2, uint32_t(46000 + kNo * 7 + fi * 17 + M));
                    }
                    auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(47000 + total_checks));
                    Buffer d_mid_f(mid_f);
                    Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
                    md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

                    Buffer d_ids(size_t(rr) * sizeof(int32_t));
                    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                    ck(g::stream_synchronize(s));

                    HostMmvqIdsGroup got_grp{};
                    ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
                    auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

                    Buffer d_out(size_t(rr) * size_t(kNo) * sizeof(float));
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNo) * sizeof(float), s));
                    const bool ok = md::moe_a10_down_raw(
                        tf.type, bank.table_ptr(), 0ULL, d_grp.ptr, d_mid_h.ptr, d_out.as(),
                        kNi, kNo, rr, kNUsed, s);
                    if (!ok) {
                        std::printf("FAIL q3_dn_tail %s M=%d no=%d: dispatch returned false\n", tf.name, M, kNo);
                        ++bad;
                        ++total_checks;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(kNo));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL q3_dn_tail %s M=%d no=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    tf.name, M, kNo, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }

        // Live GPU alignment acceptance + parity: literal off=2 for {Q3_K, IQ3_XXS, IQ3_S} and off=8 for IQ4_XS.
        {
            constexpr int kAliNi = 256, kAliNFf = 256, kAliM = 4, kAliNUsed = 8, kAliRR = kAliM * kAliNUsed;
            constexpr int kAliNExp = 32, kAliNTpl = 4;
            const auto ids = gen_routing(kAliNExp, kAliNUsed, kAliM, 1.2, 47900u);
            const auto x_host = make_unit_rms_x(kAliM, kAliNi, 47901u);
            Buffer d_x(x_host);
            Buffer d_ids(size_t(kAliRR) * sizeof(int32_t));
            d_ids.put(ids.data(), size_t(kAliRR) * sizeof(int32_t));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kAliNi, kAliM, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), kAliRR, d_grp.ptr, s);
            Buffer d_out(size_t(kAliRR) * size_t(kAliNi) * sizeof(float));

            const struct { const char* name; int type; uint64_t min_off; } ali_fmts[] = {
                {"Q3_K", 11, 2ULL}, {"IQ3_XXS", 18, 2ULL}, {"IQ3_S", 21, 2ULL}, {"IQ4_XS", 23, 8ULL},
            };
            for (size_t fi = 0; fi < std::size(ali_fmts); ++fi) {
                const auto& af = ali_fmts[fi];
                const size_t rb = q::row_bytes(af.type, kAliNi);
                const size_t mat_bytes = rb * size_t(kAliNFf);

                // 1) Literal up_off == min_off (2 or 8) on zeroed valid device buffer
                const size_t z_stride = (af.min_off + mat_bytes + 63ULL) & ~63ULL;
                Buffer d_zblob(z_stride);
                ck(g::memset_async(d_zblob.ptr, 0, z_stride, s));
                std::vector<const void*> h_ztab(size_t(kAliNExp), d_zblob.ptr);
                Buffer d_ztab(size_t(kAliNExp) * sizeof(void*));
                d_ztab.put(h_ztab.data(), size_t(kAliNExp) * sizeof(void*));
                ck(g::metal::register_indirect(d_ztab.ptr, h_ztab.data(), size_t(kAliNExp)));
                const bool ok_lit_gu = xh && p::metal_moe_a10_gu(
                    af.type, static_cast<const void* const*>(d_ztab.ptr), af.min_off,
                    d_grp.ptr, xh, kAliNi, kAliNFf, kAliM, kAliNUsed, s);
                ck(g::stream_synchronize(s));
                ++total_checks;
                if (!ok_lit_gu) {
                    std::printf("FAIL q3_align_accept %s: metal_moe_a10_gu rejected off=%llu\n",
                                af.name, static_cast<unsigned long long>(af.min_off));
                    ++bad;
                }

                // 2) Non-overlapping 2B-only (off%4==2) or 8B-only (off%16==8) up_off + literal down_off == min_off
                const uint64_t up_off = (af.type == 23)
                    ? (((mat_bytes + 15ULL) & ~15ULL) + 8ULL)
                    : (((mat_bytes + 3ULL) & ~3ULL) + 2ULL);
                const uint64_t down_off = af.min_off;
                const size_t gu_stride = (up_off + mat_bytes + 63ULL) & ~63ULL;
                const size_t dn_stride = (down_off + mat_bytes + 63ULL) & ~63ULL;

                std::mt19937 rng(uint32_t(47910 + fi * 37));
                Buffer d_gu_blob(gu_stride * size_t(kAliNTpl));
                Buffer d_dn_blob(dn_stride * size_t(kAliNTpl));
                const auto* tr = ggml_get_type_traits(static_cast<ggml_type>(af.type));
                std::vector<std::vector<float>> wg_f(size_t(kAliNTpl), std::vector<float>(size_t(kAliNFf) * size_t(kAliNi)));
                std::vector<std::vector<float>> wu_f(size_t(kAliNTpl), std::vector<float>(size_t(kAliNFf) * size_t(kAliNi)));
                std::vector<std::vector<float>> wd_f(size_t(kAliNTpl), std::vector<float>(size_t(kAliNi) * size_t(kAliNFf)));
                for (int t = 0; t < kAliNTpl; ++t) {
                    auto wg = make_quant_weights(af.type, kAliNi, kAliNFf, rng);
                    auto wu = make_quant_weights(af.type, kAliNi, kAliNFf, rng);
                    auto wd = make_quant_weights(af.type, kAliNFf, kAliNi, rng);
                    uint8_t* gu_dst = static_cast<uint8_t*>(d_gu_blob.ptr) + size_t(t) * gu_stride;
                    uint8_t* dn_dst = static_cast<uint8_t*>(d_dn_blob.ptr) + size_t(t) * dn_stride;
                    ck(g::memcpy_sync(gu_dst, wg.data(), mat_bytes, g::kHostToDevice));
                    ck(g::memcpy_sync(gu_dst + up_off, wu.data(), mat_bytes, g::kHostToDevice));
                    ck(g::memcpy_sync(dn_dst + down_off, wd.data(), mat_bytes, g::kHostToDevice));
                    for (int o = 0; o < kAliNFf; ++o) {
                        tr->to_float(wg.data() + size_t(o) * rb, wg_f[size_t(t)].data() + size_t(o) * size_t(kAliNi), kAliNi);
                        tr->to_float(wu.data() + size_t(o) * rb, wu_f[size_t(t)].data() + size_t(o) * size_t(kAliNi), kAliNi);
                    }
                    for (int o = 0; o < kAliNi; ++o) {
                        tr->to_float(wd.data() + size_t(o) * rb, wd_f[size_t(t)].data() + size_t(o) * size_t(kAliNFf), kAliNFf);
                    }
                }
                std::vector<const void*> h_gu_tab(static_cast<size_t>(kAliNExp), nullptr);
                std::vector<const void*> h_dn_tab(static_cast<size_t>(kAliNExp), nullptr);
                for (int e = 0; e < kAliNExp; ++e) {
                    h_gu_tab[size_t(e)] = static_cast<const uint8_t*>(d_gu_blob.ptr) + size_t(e % kAliNTpl) * gu_stride;
                    h_dn_tab[size_t(e)] = static_cast<const uint8_t*>(d_dn_blob.ptr) + size_t(e % kAliNTpl) * dn_stride;
                }
                Buffer d_gu_tab(size_t(kAliNExp) * sizeof(void*));
                Buffer d_dn_tab(size_t(kAliNExp) * sizeof(void*));
                d_gu_tab.put(h_gu_tab.data(), size_t(kAliNExp) * sizeof(void*));
                d_dn_tab.put(h_dn_tab.data(), size_t(kAliNExp) * sizeof(void*));
                ck(g::metal::register_indirect(d_gu_tab.ptr, h_gu_tab.data(), size_t(kAliNExp)));
                ck(g::metal::register_indirect(d_dn_tab.ptr, h_dn_tab.data(), size_t(kAliNExp)));

                std::vector<float> ref(size_t(kAliRR) * size_t(kAliNi), 0.0f);
                std::vector<float> mid(static_cast<size_t>(kAliNFf), 0.0f);
                for (int c = 0; c < kAliRR; ++c) {
                    const int tpl = ids[size_t(c)] % kAliNTpl;
                    const float* xr = x_host.data() + size_t(c / kAliNUsed) * size_t(kAliNi);
                    for (int f = 0; f < kAliNFf; ++f) {
                        const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(kAliNi);
                        const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(kAliNi);
                        double ag = 0.0, au = 0.0;
                        for (int j = 0; j < kAliNi; ++j) { ag += double(gr[j]) * double(xr[j]); au += double(ur[j]) * double(xr[j]); }
                        mid[size_t(f)] = float((ag / (1.0 + std::exp(-ag))) * au);
                    }
                    float* yr = ref.data() + size_t(c) * size_t(kAliNi);
                    for (int o = 0; o < kAliNi; ++o) {
                        const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(kAliNFf);
                        double acc = 0.0;
                        for (int f = 0; f < kAliNFf; ++f) acc += double(dr[f]) * double(mid[size_t(f)]);
                        yr[o] = float(acc);
                    }
                }

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(kAliRR) * size_t(kAliNi) * sizeof(float), s));
                const bool ok_gu = xh && p::metal_moe_a10_gu(
                    af.type, static_cast<const void* const*>(d_gu_tab.ptr), up_off,
                    d_grp.ptr, xh, kAliNi, kAliNFf, kAliM, kAliNUsed, s);
                const bool ok_dn = ok_gu && p::metal_moe_a10_down(
                    af.type, static_cast<const void* const*>(d_dn_tab.ptr), down_off,
                    d_grp.ptr, d_out.as(), kAliNFf, kAliNi, kAliM, kAliNUsed, s);
                ck(g::stream_synchronize(s));
                ++total_checks;
                if (!ok_dn) {
                    std::printf("FAIL q3_align_parity %s: rejected up_off=%llu down_off=%llu\n",
                                af.name, static_cast<unsigned long long>(up_off),
                                static_cast<unsigned long long>(down_off));
                    ++bad;
                    continue;
                }
                auto got = d_out.read(size_t(kAliRR) * size_t(kAliNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL q3_align_parity %s (up_off=%llu down_off=%llu): finite=%d max_abs=%g rel_err=%.3e\n",
                                af.name, static_cast<unsigned long long>(up_off),
                                static_cast<unsigned long long>(down_off),
                                int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }

    // Focused 5x back-to-back bitwise determinism regression check across ALL 4 Q3/IQ4 formats
    // at M=24 (multi-regime) and M=9 (speculative-verify regime).
    {
        constexpr int kDetNi = 2048, kDetNFf = 512, kDetNUsed = 8, kDetReps = 5;
        const struct { const char* name; int type; } det_fmts[] = {
            {"Q3_K", 11}, {"IQ3_XXS", 18}, {"IQ3_S", 21}, {"IQ4_XS", 23},
        };
        const struct { const char* tag; int M; bool multi_regime; } det_cfgs[] = {
            {"m24", 24, true},
            {"m9",   9, false},
        };
        for (size_t fi = 0; fi < std::size(det_fmts); ++fi) {
            const auto& df = det_fmts[fi];
            auto bank = ExpertBank::build(df.type, df.type, kDetNi, kDetNFf, 128, 4, uint32_t(48001 + fi * 97));
            for (size_t ci = 0; ci < std::size(det_cfgs); ++ci) {
                const auto& dc = det_cfgs[ci];
                const int rr = dc.M * kDetNUsed;
                const auto ids = dc.multi_regime
                    ? make_multi_regime_ids(dc.M, kDetNUsed)
                    : gen_routing(64, kDetNUsed, dc.M, 1.2, uint32_t(48200 + fi * 31 + ci));
                const auto x_host = make_unit_rms_x(dc.M, kDetNi, uint32_t(48400 + fi * 31 + ci));
                const auto ref = ref_moe_f32(bank, x_host, ids, kDetNUsed);

                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kDetNi) * sizeof(float));

                std::vector<float> first_out;
                for (int rep = 0; rep < kDetReps; ++rep) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kDetNi) * sizeof(float), s));
                    void* xh = p::metal_dense_a10_to_half(d_x.as(), kDetNi, dc.M, s, false);
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                    const bool ok_gu = xh && p::metal_moe_a10_gu(df.type, bank.table_ptr(), bank.gu_bytes,
                                                                 d_grp.ptr, xh, kDetNi, kDetNFf, dc.M, kDetNUsed, s);
                    const bool ok_dn = ok_gu && p::metal_moe_a10_down(df.type, bank.table_ptr(), bank.down_off,
                                                                      d_grp.ptr, d_out.as(), kDetNFf, kDetNi, dc.M, kDetNUsed, s);
                    if (!ok_dn) {
                        std::printf("FAIL q3_det %s %s rep=%d: dispatch returned false\n", df.name, dc.tag, rep);
                        ++bad;
                        ++total_checks;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(kDetNi));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL q3_det %s %s rep=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                                    df.name, dc.tag, rep, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                        ++bad;
                    }
                    if (rep == 0) {
                        first_out = std::move(got);
                    } else if (!first_out.empty() &&
                               std::memcmp(got.data(), first_out.data(), first_out.size() * sizeof(float)) != 0) {
                        std::printf("FAIL q3_det %s %s rep=%d: output not bitwise identical to rep 0\n",
                                    df.name, dc.tag, rep);
                        ++bad;
                    }
                }
            }
        }
    }

    p::metal_a10_batch_r32_set_override(-1);
    p::metal_a10_small_n_set_override(-1);
    p::metal_moe_a10_set_q3_override(-1);

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 Q3 parity: %d/%d cases (Q3_K/IQ3_XXS/IQ3_S/IQ4_XS/mixed, odd-nb, tails, align, M=1..32, 5x det), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

void run_apple10_q3_bench(g::Stream s) {
    struct BenchFmt {
        const char* label;
        int gu_type;
        int d_type;
    };
    const BenchFmt fmts[] = {
        {"IQ3_S/IQ3_S",     21, 21},
        {"IQ3_XXS/IQ3_XXS", 18, 18},
        {"Q3_K/Q3_K",       11, 11},
        {"IQ4_XS/IQ4_XS",   23, 23},
        {"IQ3_S/Q4_K",      21, 12},
        {"Q3_K/IQ4_XS",     11, 23},
    };
    constexpr int kNi = 2048, kNFf = 512, kNExp = 256, kNUsed = 8;
    constexpr int kMaxM = 32, kMaxRR = kMaxM * kNUsed;
    constexpr int kCopies = 16;  // Expert-ID rotated across 256 experts (~294-408 MiB) for SLC-cold A/B.

    p::metal_moe_a10_set_q3_override(1);
    p::metal_a10_small_n_set_override(3);
    p::metal_a10_batch_r32_set_override(1);

    std::printf("\n=== Apple10 moe_a10 Q3 Gate-0 SLC-cold A/B (ni=%d, n_ff=%d, n_exp=%d, n_used=%d) ===\n",
                kNi, kNFf, kNExp, kNUsed);

    for (const auto& f : fmts) {
        const size_t gu_b = q::row_bytes(f.gu_type, kNi) * size_t(kNFf);
        const size_t down_off = 2ULL * gu_b;
        const size_t d_b = q::row_bytes(f.d_type, kNFf) * size_t(kNi);
        const size_t slot_stride = (down_off + d_b + 63ULL) & ~63ULL;
        const size_t total_slots = size_t(kNExp);

        std::mt19937 rng(5100 + uint32_t(f.gu_type) * 31u + uint32_t(f.d_type));
        auto wg = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wu = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wd = make_quant_weights(f.d_type, kNFf, kNi, rng);
        std::vector<uint8_t> one_slot(down_off + d_b);
        std::memcpy(one_slot.data(), wg.data(), gu_b);
        std::memcpy(one_slot.data() + gu_b, wu.data(), gu_b);
        std::memcpy(one_slot.data() + down_off, wd.data(), d_b);

        Buffer d_pool(slot_stride * total_slots);
        std::vector<const void*> h_tab(total_slots);
        for (size_t e = 0; e < total_slots; ++e) {
            uint8_t* dst = static_cast<uint8_t*>(d_pool.ptr) + e * slot_stride;
            ck(g::memcpy_sync(dst, one_slot.data(), one_slot.size(), g::kHostToDevice));
            h_tab[e] = dst;
        }
        Buffer d_table(total_slots * sizeof(void*));
        d_table.put(h_tab.data(), total_slots * sizeof(void*));
        ck(g::metal::register_indirect(d_table.ptr, h_tab.data(), total_slots));
        const void* const* table = static_cast<const void* const*>(d_table.ptr);

        auto x_host = make_unit_rms_x(kMaxM, kNi, 5234);
        Buffer d_x(x_host);
        Buffer d_xh(size_t(kMaxM) * size_t(kNi) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_x.as(), d_xh.ptr, kMaxM * kNi, s);
        auto mid_seed = make_unit_rms_x(kMaxRR, kNFf, 5678);
        Buffer d_mid_f(mid_seed);
        Buffer d_mid_h(size_t(kMaxRR) * size_t(kNFf) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(d_mid_f.as(), d_mid_h.ptr, kMaxRR * kNFf, s);

        Buffer d_xq(size_t(kMaxM) * k::native_q8_1_bytes(kNi));
        Buffer d_g(size_t(kMaxRR) * 2ULL * size_t(kNFf) * sizeof(float));
        Buffer d_q8(size_t(kMaxRR) * k::native_q8_1_bytes(kNFf));
        Buffer d_grp(k::kMmvqIdsGroupBytes);
        Buffer d_out(size_t(kMaxRR) * size_t(kNi) * sizeof(float));
        ck(g::stream_synchronize(s));

        const bool fused_cur_gu = p::native_mmvq_ids_gu_swiglu_q8_supported(f.gu_type);
        std::printf("\nFormat %s (slot=%.1f KiB, pool=%.1f MiB, baseline_gu=%s)\n",
                    f.label, double(down_off + d_b) / 1024.0,
                    double(slot_stride * total_slots) / (1024.0 * 1024.0),
                    fused_cur_gu ? "k1g_gu_swiglu_q8" : "native_mmvq_ids+swiglu_q8");
        std::printf("%3s | %4s | %9s | %8s | %9s | %8s | %7s | %8s | %8s | %8s | %8s\n",
                    "M", "uniq", "cur_us", "cur_GB/s", "a10_us", "a10_GB/s", "speedup",
                    "gu_us", "gu_GB/s", "dn_us", "dn_GB/s");

        for (int M : {1, 4, 8, 16, 32}) {
            const int rr = M * kNUsed;
            std::vector<std::unique_ptr<Buffer>> d_ids_rot;
            std::vector<std::unique_ptr<Buffer>> d_grp_rot;
            int sum_uniq = 0;
            for (int r = 0; r < kCopies; ++r) {
                auto ids = gen_routing(kNExp, kNUsed, M, 1.2, uint32_t(61000 + M * 100 + r));
                // Rotate expert IDs per copy so hot Zipfian experts traverse the full 256-expert pool (SLC-cold).
                const int shift = (r * (kNExp / kCopies)) % kNExp;
                for (int32_t& eid : ids) eid = (eid + shift) % kNExp;
                std::vector<int32_t> u = ids;
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                sum_uniq += int(u.size());
                auto ibuf = std::make_unique<Buffer>(size_t(rr) * sizeof(int32_t));
                ibuf->put(ids.data(), size_t(rr) * sizeof(int32_t));
                auto gbuf = std::make_unique<Buffer>(k::kMmvqIdsGroupBytes);
                md::moe_a10_group_sort_desc_raw(ibuf->as<int32_t>(), rr, gbuf->ptr, s);
                d_ids_rot.push_back(std::move(ibuf));
                d_grp_rot.push_back(std::move(gbuf));
            }
            ck(g::stream_synchronize(s));

            const double avg_uniq = double(sum_uniq) / double(kCopies);
            const double dedup_bytes = avg_uniq * double(down_off + d_b);
            const double gu_dedup_bytes = avg_uniq * 2.0 * double(gu_b);
            const double dn_dedup_bytes = avg_uniq * double(d_b);
            const size_t xq_row = k::native_q8_1_bytes(kNi);
            const size_t q8_row = k::native_q8_1_bytes(kNFf);

            auto run_cur = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                k::native_quantize_q8_1(d_x.as(), d_xq.ptr, kNi * M, 1, s);
                void* grp_ptr = (M > 1) ? d_grp.ptr : nullptr;
                if (grp_ptr) k::native_mmvq_ids_group(ids_p, rr, grp_ptr, s);
                if (fused_cur_gu) {
                    const p::MmvqIdsGuSwiglu gu{table, ids_p, 0, gu_b, d_xq.ptr, xq_row, kNUsed,
                                                d_q8.ptr, grp_ptr, grp_ptr != nullptr};
                    p::native_mmvq_ids_gu_swiglu_q8(f.gu_type, gu, rr, kNi, kNFf, s);
                } else {
                    const k::MmvqIds gate_up{table, ids_p, 0, d_xq.ptr, xq_row, kNUsed,
                                             d_g.as(), 2ULL * size_t(kNFf), 0, grp_ptr, grp_ptr != nullptr};
                    k::native_mmvq_ids(f.gu_type, gate_up, rr, kNi, 2 * kNFf, s);
                    p::swiglu_rows_quantize_q8_1(d_g.as(), d_q8.ptr, kNFf, rr, s);
                }
                const k::MmvqIds dn{table, ids_p, down_off, d_q8.ptr, q8_row, 1, d_out.as(),
                                    size_t(kNi), 0, grp_ptr, grp_ptr != nullptr};
                k::native_mmvq_ids(f.d_type, dn, rr, kNFf, kNi, s);
            };

            bool a10_ok = true;
            auto run_a10 = [&](int r) {
                const int32_t* ids_p = d_ids_rot[size_t(r % kCopies)]->as<int32_t>();
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                p::metal_moe_a10_group_sort_desc(ids_p, rr, d_grp.ptr, s);
                const bool g_ok = xh && p::metal_moe_a10_gu(f.gu_type, table, gu_b, d_grp.ptr, xh,
                                                            kNi, kNFf, M, kNUsed, s);
                const bool d_ok = g_ok && p::metal_moe_a10_down(f.d_type, table, down_off, d_grp.ptr,
                                                                d_out.as(), kNFf, kNi, M, kNUsed, s);
                if (!d_ok) a10_ok = false;
            };

            auto measure_us = [&](auto&& fn) {
                for (int w = 0; w < 4; ++w) fn(w);
                ck(g::stream_synchronize(s));
                double best = 1e30;
                const int reps = 48;
                for (int rd = 0; rd < 3; ++rd) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < reps; ++i) fn(i);
                    ck(g::stream_synchronize(s));
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0).count() / reps;
                    best = std::min(best, us);
                }
                return best;
            };

            const double cur_us = measure_us(run_cur);
            const double a10_us = measure_us(run_a10);
            const double gu_us = measure_us([&](int r) {
                void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                md::moe_a10_gu_direct_raw(f.gu_type, table, 0ULL, gu_b, gp, d_xh.ptr, d_mid_h.ptr,
                                          kNi, kNFf, M, rr, kNUsed, s);
            });
            const double dn_us = measure_us([&](int r) {
                void* gp = d_grp_rot[size_t(r % kCopies)]->ptr;
                md::moe_a10_down_raw(f.d_type, table, down_off, gp, d_mid_h.ptr, d_out.as(),
                                     kNFf, kNi, rr, kNUsed, s);
            });
            if (!a10_ok) {
                std::printf("%3d | %4.1f | ERROR: moe_a10 dispatch returned false!\n", M, avg_uniq);
            } else {
                std::printf("%3d | %4.1f | %9.1f | %8.1f | %9.1f | %8.1f | %6.2fx | %8.1f | %8.1f | %8.1f | %8.1f\n",
                            M, avg_uniq,
                            cur_us, dedup_bytes / cur_us / 1e3,
                            a10_us, dedup_bytes / a10_us / 1e3,
                            cur_us / a10_us,
                            gu_us, gu_dedup_bytes / gu_us / 1e3,
                            dn_us, dn_dedup_bytes / dn_us / 1e3);
            }
        }
    }

    p::metal_a10_batch_r32_set_override(-1);
    p::metal_a10_small_n_set_override(-1);
    p::metal_moe_a10_set_q3_override(-1);
}

int test_apple10_planar_n16_parity_and_icb(g::Stream s) {
    int bad = 0;
    struct Guard {
        Guard() {
            p::metal_a10_small_n_set_override(3);
            p::metal_planar_moe_n16_set_override(1);
        }
        ~Guard() {
            p::metal_planar_moe_n16_set_override(-1);
            p::metal_a10_small_n_set_override(-1);
        }
    } guard;

    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL moe_a10_n16: %s\n", msg);
            ++bad;
        }
    };

    // Fail-closed fits & mutual-exclusion guards
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 1, 8, /*planar_moe_n16=*/true), "Q4_K+Q6_K M=1 must fit");
    expect(p::metal_moe_a10_fits(13, 13, 2048, 512, 15, 8, /*planar_moe_n16=*/true), "Q5_K+Q5_K M=15 must fit");
    expect(!p::metal_moe_a10_fits(14, 14, 2048, 512, 8, 8, /*planar_moe_n16=*/true), "Q6_K GU must be rejected");
    expect(!p::metal_moe_a10_fits(12, 12, 2048, 512, 8, 8, /*planar_moe_n16=*/true), "Q4_K Down must be rejected");
    {
        const auto* dummy_tab = reinterpret_cast<const void* const*>(uintptr_t(0x1000));
        const auto* dummy_grp = reinterpret_cast<const void*>(uintptr_t(0x2000));
        const auto* dummy_x   = reinterpret_cast<const void*>(uintptr_t(0x3000));
        auto* dummy_out       = reinterpret_cast<float*>(uintptr_t(0x5000));
        expect(!p::metal_moe_a10_down(14, dummy_tab, 0ULL, dummy_grp, dummy_out, 512, 2048, 4, 8, s,
                                      /*planar_q6_n8=*/true, /*planar_moe_n16=*/true),
               "planar_q6_n8 && planar_moe_n16 must fail closed");
        expect(!p::metal_moe_a10_gu(12, dummy_tab, 8ULL, dummy_grp, dummy_x, 2048, 512, 4, 8, s, true),
               "non-16B up_off must fail closed");
        expect(!p::metal_moe_a10_down(14, dummy_tab, 8ULL, dummy_grp, dummy_out, 512, 2048, 4, 8, s, false, true),
               "non-16B down_off must fail closed");
    }

    constexpr int kNi = 2048, kNFf = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    int total_checks = 0;
    float worst_rel = 0.0f;

    const struct { const char* name; int gu; int dn; uint32_t seed; } fmts[] = {
        {"Q4_K/Q6_K", 12, 14, 71001u},
        {"Q5_K/Q5_K", 13, 13, 72001u},
    };
    for (const auto& fc : fmts) {
        auto bank = ExpertBank::build(fc.gu, fc.dn, kNi, kNFf, 128, 8, fc.seed, /*planar_moe_n16=*/true);
        const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

        struct RunSpec { const char* tag; int M; std::vector<int32_t> ids; };
        std::vector<RunSpec> runs;
        // Solo M=1 (all m==1) + small batches M in {2, 3, 4, 8, 12, 15}
        {
            std::vector<int32_t> solo_ids(8);
            for (int i = 0; i < 8; ++i) solo_ids[size_t(i)] = i * 5 + 1;
            runs.push_back({"solo_m1", 1, std::move(solo_ids)});
        }
        // Forced explicit group sizes m in {1, 2, 3, 4, 8, 12, 16} (sum=46 -> M=6, n_used=8, rr=48, +2 singletons)
        {
            const int sizes[] = {16, 12, 8, 4, 3, 2, 1, 1, 1};
            std::vector<int32_t> fids;
            int eid = 0;
            for (int sz : sizes) {
                for (int k = 0; k < sz; ++k) fids.push_back(eid);
                ++eid;
            }
            runs.push_back({"forced_m_1_2_3_4_8_12_16", 6, std::move(fids)});
        }
        for (int M : {2, 3, 4, 8, 12, 15}) {
            runs.push_back({"zipf", M, gen_routing(64, kNUsed, M, 1.2, fc.seed + uint32_t(M * 31))});
        }

        for (const auto& rs : runs) {
            const int rr = rs.M * kNUsed;
            auto x_host = make_unit_rms_x(rs.M, kNi, fc.seed + uint32_t(total_checks * 17 + 3));
            auto ref = ref_moe_f32(bank, x_host, rs.ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

            auto run_once = [&]() -> bool {
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rs.M, s, false);
                if (!xh) return false;
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                if (!p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                         kNi, kNFf, rs.M, kNUsed, s, /*planar_moe_n16=*/true)) {
                    return false;
                }
                return p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                             d_out.as(), kNFf, kNi, rs.M, kNUsed, s,
                                             /*planar_q6_n8=*/false, /*planar_moe_n16=*/true);
            };

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            if (!run_once()) {
                std::printf("FAIL moe_a10_n16 %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto eager = d_out.read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(eager, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_n16 %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
                continue;
            }

            // ICB Graph capture & 3x bitwise-identical replay on solo M=1 and batched M=12
            if (rs.M == 1 || rs.M == 12) {
                ck(g::begin_capture(s));
                const bool cap_ok = run_once();
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL moe_a10_n16 ICB capture %s M=%d\n", fc.name, rs.M);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(kNi));
                    if (std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
                        std::printf("FAIL moe_a10_n16 ICB replay %s M=%d rep=%d: mismatch vs eager\n",
                                    fc.name, rs.M, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 planar_n16 parity & ICB replay: %d/%d cases (M=1..15 + m=1,2,3,4,8,12,16), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_q3 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
        if (std::string_view(argv[i]) == "--bench-q3") do_bench_q3 = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    std::printf("moe_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, moe_a10=%d, moe_a10_q3=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_moe_a10_enabled()), int(p::metal_moe_a10_q3_enabled()));

    if (!is_a10) {
        if (p::metal_moe_a10_enabled()) {
            std::printf("FAIL non-Apple10: metal_moe_a10_enabled() returned true\n");
            ++bad;
        }
        if (p::metal_moe_a10_q3_enabled()) {
            std::printf("FAIL non-Apple10: metal_moe_a10_q3_enabled() returned true by default\n");
            ++bad;
        }
        p::metal_moe_a10_set_q3_override(1);
        if (p::metal_moe_a10_q3_enabled() || p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8)) {
            std::printf("FAIL non-Apple10: Q3 override(1) must stay disabled on non-Apple10\n");
            ++bad;
        }
        p::metal_moe_a10_set_q3_override(-1);
        p::warm_moe_a10_pipelines();
        if (md::moe_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm_moe_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::moe_a10_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_moe_a10_fits(12, 14, 2048, 512, 8, 8)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_fits returned true\n");
            ++bad;
        }
        p::metal_a10_small_n_set_override(3);
        for (int m : {1, 2, 3}) {
            if (p::metal_moe_a10_fits(12, 14, 2048, 512, m, 8)) {
                std::printf("FAIL non-Apple10: metal_moe_a10_fits returned true at M=%d with small_n=3\n", m);
                ++bad;
            }
        }
        p::metal_a10_small_n_set_override(-1);
        if (p::metal_moe_a10_gu(12, nullptr, 0, nullptr, nullptr, 2048, 512, 8, 8, s)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_gu returned true\n");
            ++bad;
        }
        if (p::metal_moe_a10_down(14, nullptr, 0, nullptr, nullptr, 512, 2048, 8, 8, s)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_down returned true\n");
            ++bad;
        }
        // Live GPU parity for non-MPP utility kernel + compile-check all 16 MSL pipelines on M4 too.
        bad += test_group_sort_parity(s);
        bad += check_compile_all_pipelines();
        if (md::moe_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: scratch allocated %zu bytes (expected 0)\n",
                        md::moe_a10_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS non-Apple10 gate: disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else {
        bad += test_apple10_policy();
        if (!p::metal_dense_a10_enabled()) {
            std::printf("NOTE: STRATA_METAL_DENSE_A10 not enabled in env; forcing override=1 for Apple10 parity\n");
            p::metal_dense_a10_set_override(1);
        }
        // Verify warm scratch allocates ONLY mid_h (512 KiB).
        p::warm_dense_a10_pipelines();
        p::warm_moe_a10_pipelines();
        if (md::parse_optional_bool_env("STRATA_METAL_PLANAR_MOE_N16") <= 0 &&
            md::moe_a10_warmed_n16_pipelines_for_test() != 0) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_PLANAR_MOE_N16 OFF warmed %zu N16 pipelines (expected 0)\n",
                        md::moe_a10_warmed_n16_pipelines_for_test());
            ++bad;
        }
        const size_t warmed_bytes = md::moe_a10_scratch_allocated_bytes();
        if (warmed_bytes != kExpectedMidBytes) {
            std::printf("FAIL Apple10 warm scratch: got %zu bytes (expected %zu = 512 KiB)\n",
                        warmed_bytes, kExpectedMidBytes);
            ++bad;
        } else {
            std::printf("PASS Apple10 warm scratch: %zu bytes (512 KiB mid_h only)\n", warmed_bytes);
        }

        // Exercise lazy Q3 pipeline compilation on first ICB Graph capture BEFORE check_compile_all_pipelines().
        if (p::metal_moe_a10_enabled()) {
            bad += test_apple10_q3_graph_replay_case(s, "IQ3_S/IQ3_S", 21, 21, /*capture_first=*/true);
        }

        bad += check_compile_all_pipelines();
        bad += test_group_sort_parity(s);
        if (p::metal_moe_a10_enabled()) {
            bad += test_apple10_gu_direct_parity(s);
            bad += test_apple10_dn_parity(s);
            bad += test_apple10_moe_parity(s);
            bad += test_apple10_small_n_moe_parity(s);
            bad += test_apple10_q3_moe_parity(s);
            bad += test_apple10_graph_replay(s);
            bad += test_apple10_q3_graph_replay(s);
            bad += test_apple10_planar_n16_parity_and_icb(s);

            const size_t post_bytes = md::moe_a10_scratch_allocated_bytes();
            if (post_bytes != kExpectedMidBytes) {
                std::printf("FAIL Apple10 post-run scratch: got %zu bytes (expected %zu)\n",
                            post_bytes, kExpectedMidBytes);
                ++bad;
            } else {
                std::printf("PASS Apple10 post-run scratch: %zu bytes (512 KiB mid_h)\n", post_bytes);
            }

            if (do_bench) run_apple10_bench(s);
            if (do_bench_q3) run_apple10_q3_bench(s);
        } else {
            std::printf("FAIL Apple10: metal_moe_a10_enabled() remained false\n");
            ++bad;
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("moe_a10_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
