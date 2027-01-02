// metal/poly_tests/moe_a10_parity.cpp - Unit parity and Metal ICB Graph capture/replay
// for Apple10 Metal 4 Routed MoE (moe_a10: Q4_K, Q5_K, Q6_K; opt-in Q3_K,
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
//    over M in {1, 4, 8, 16, 24, 32}, 0xFF NaN output poisoning, and ICB Graph capture & 3x bitwise-identical
//    replay.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/mtl4_backend.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "../src/poly/router_a10.hpp"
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
#include <utility>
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
constexpr size_t kExpectedChainedSyncBytes = 164096ULL;        // 32 KiB sync + 128 KiB fb_mask + 128 B fb_ind + 128 B grid_ind
constexpr size_t kExpectedSepIndBytes = 64ULL;                 // 2x 16B separate GU/DN indirect grids + pad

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
    const auto& n16_opt_src = md::moe_a10_n16_opt_source();
    constexpr const char* kN16OptPipelines[] = {
        "poly_a10_moe_gu_direct_n16_opt_q4_K",
        "poly_a10_moe_gu_direct_n16_opt_q5_K",
        "poly_a10_moe_dn_n16_opt_q5_K",
        "poly_a10_moe_dn_n16_opt_q6_K",
    };
    for (const char* fn : kN16OptPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10_n16_opt", n16_opt_src.c_str(), fn, err)) {
            std::printf("FAIL compile n16_opt %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    const auto& n16_v2_src = md::moe_a10_n16_v2_source();
    constexpr const char* kN16V2Pipelines[] = {
        "poly_a10_moe_gu_n16_v2_q4_K",
        "poly_a10_moe_gu_n16_v2_q5_K",
        "poly_a10_moe_dn_n16_v2_q5_K",
        "poly_a10_moe_dn_n16_v2_q6_K",
    };
    for (const char* fn : kN16V2Pipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10_n16_v2", n16_v2_src.c_str(), fn, err, /*fast_math=*/false)) {
            std::printf("FAIL compile n16_v2 %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    const auto& n16_chained_src = md::moe_a10_n16_chained_source();
    constexpr struct { const char* fn; bool fast_math; } kN16ChainedPipelines[] = {
        {"poly_a10_moe_chained_n16_q4_K_q5_K_r8", false},
        {"poly_a10_moe_chained_n16_q4_K_q6_K_r8", false},
        {"poly_a10_moe_chained_n16_q5_K_q5_K_r8", false},
        {"poly_a10_moe_chained_n16_q5_K_q6_K_r8", false},
        {"poly_a10_moe_chained_n16_q4_K_q5_K_mb", true},
        {"poly_a10_moe_chained_n16_q4_K_q6_K_mb", true},
        {"poly_a10_moe_chained_n16_q5_K_q5_K_mb", true},
        {"poly_a10_moe_chained_n16_q5_K_q6_K_mb", true},
        {"poly_a10_moe_dn_fallback_n16_q5_K_r8", false},
        {"poly_a10_moe_dn_fallback_n16_q6_K_r8", false},
        {"poly_a10_moe_dn_fallback_n16_q5_K_mb", true},
        {"poly_a10_moe_dn_fallback_n16_q6_K_mb", true},
    };
    for (const auto& entry : kN16ChainedPipelines) {
        std::string err;
        if (!g::metal::pipeline("poly_moe_a10_n16_chained", n16_chained_src.c_str(),
                                entry.fn, err, entry.fast_math)) {
            std::printf("FAIL compile n16_chained %s (fm=%d): %s\n",
                        entry.fn, int(entry.fast_math), err.c_str());
            ++bad;
        }
    }
    constexpr int kIqFmts[] = {10, 11, 16, 17, 18, 21, 22, 23};
    constexpr const char* kIqKernels[] = {
        "poly_a10_moe_iq_gu_r1", "poly_a10_moe_iq_gu_r8", "poly_a10_moe_iq_gu_mb",
        "poly_a10_moe_iq_dn_r1", "poly_a10_moe_iq_dn_r8", "poly_a10_moe_iq_dn_mb",
    };
    for (int fmt : kIqFmts) {
        char lib[48];
        std::snprintf(lib, sizeof lib, "poly_moe_a10_iq_cc_%d", fmt);
        const std::string fsrc = md::moe_a10_iq_source(fmt);
        for (const char* fn : kIqKernels) {
            std::string err;
            if (!g::metal::pipeline(lib, fsrc.c_str(), fn, err, false)) {
                std::printf("FAIL compile iq fmt=%d %s: %s\n", fmt, fn, err.c_str());
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu moe_a10 + %zu/%zu moe_a10_n16 + %zu/%zu moe_a10_n16_opt + %zu/%zu moe_a10_n16_v2 + %zu/%zu moe_a10_n16_chained + 48/48 moe_a10_iq (8 fmts x 6 regimes) pipelines compiled\n",
                    std::size(kAllPipelines), std::size(kAllPipelines),
                    std::size(kN16Pipelines), std::size(kN16Pipelines),
                    std::size(kN16OptPipelines), std::size(kN16OptPipelines),
                    std::size(kN16V2Pipelines), std::size(kN16V2Pipelines),
                    std::size(kN16ChainedPipelines), std::size(kN16ChainedPipelines));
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

    // Valid Q4_K / Q5_K / Q6_K combinations (M=4..32 with rr<=256)
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 4, 8), "Q4_K/Q6_K M=4 must fit");
    expect(p::metal_moe_a10_fits(13, 13, 2048, 512, 16, 8), "Q5_K/Q5_K M=16 must fit");
    expect(p::metal_moe_a10_fits(14, 12, 4096, 2048, 16, 8), "Q6_K/Q4_K 4096/2048 M=16 must fit");
    expect(p::metal_moe_a10_fits(12, 12, 256, 256, 4, 4), "min 256/256 n_used=4 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 20, 8), "Q4_K/Q6_K M=20 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 24, 8), "Q4_K/Q6_K M=24 must fit");
    expect(p::metal_moe_a10_fits(12, 14, 2048, 512, 32, 8), "Q4_K/Q6_K M=32 (rr=256) must fit");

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
    // Q3/IQ2 gate (STRATA_METAL_MOE_A10_Q3): matches tier default when unset (ON on apple10-ultra-96g+, OFF elsewhere).
    if (std::getenv("STRATA_METAL_MOE_A10_Q3") == nullptr) {
        const bool expect_q3 = md::metal_tier_defaults_now().moe_a10_q3;
        expect(p::metal_moe_a10_q3_enabled() == expect_q3,
               "moe_a10_q3 must match hardware tier default when STRATA_METAL_MOE_A10_Q3 is unset");
        expect(p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8) == expect_q3, "IQ3_S/IQ3_S fits must match tier default");
        expect(p::metal_moe_a10_fits(17, 22, 2048, 512, 8, 8) == expect_q3, "IQ2_XS/IQ2_S fits must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_moe_a10_q3_enabled(), "AUTOTUNE=0 must atomically roll back moe_a10_q3 to OFF");
        expect(!p::metal_moe_a10_fits(17, 22, 2048, 512, 8, 8), "AUTOTUNE=0 must reject IQ2_XS/IQ2_S");
        md::set_metal_autotune_override_for_test(-1);
    }
    p::metal_moe_a10_set_q3_override(0);
    expect(!p::metal_moe_a10_q3_enabled(), "q3 override(0) must disable moe_a10_q3");
    expect(!p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "q3 override(0) must reject IQ3_S/IQ3_S");
    expect(!p::metal_moe_a10_fits(21, 12, 2048, 512, 8, 8), "q3 override(0) must reject IQ3_S/Q4_K");
    expect(!p::metal_moe_a10_fits(12, 23, 2048, 512, 8, 8), "q3 override(0) must reject Q4_K/IQ4_XS");
    expect(!p::metal_moe_a10_fits(17, 22, 2048, 512, 8, 8), "q3 override(0) must reject IQ2_XS/IQ2_S");
    p::metal_moe_a10_set_q3_override(1);
    expect(p::metal_moe_a10_q3_enabled(), "q3 override(1) must enable moe_a10_q3 on Apple10");
    expect(p::metal_moe_a10_fits(10, 10, 2048, 512, 8, 8), "q3 override(1): Q2_K/Q2_K must fit");
    expect(p::metal_moe_a10_fits(16, 21, 2048, 512, 8, 8), "q3 override(1): IQ2_XXS/IQ3_S must fit");
    expect(p::metal_moe_a10_fits(17, 22, 2048, 512, 8, 8), "q3 override(1): IQ2_XS/IQ2_S must fit");
    expect(p::metal_moe_a10_fits(22, 18, 2048, 512, 8, 8), "q3 override(1): IQ2_S/IQ3_XXS must fit");
    expect(p::metal_moe_a10_fits(11, 11, 2048, 512, 8, 8), "q3 override(1): Q3_K/Q3_K must fit");
    expect(p::metal_moe_a10_fits(18, 18, 2048, 512, 8, 8), "q3 override(1): IQ3_XXS/IQ3_XXS must fit");
    expect(p::metal_moe_a10_fits(21, 21, 2048, 512, 8, 8), "q3 override(1): IQ3_S/IQ3_S must fit");
    expect(p::metal_moe_a10_fits(23, 23, 2048, 512, 8, 8), "q3 override(1): IQ4_XS/IQ4_XS must fit");
    expect(p::metal_moe_a10_fits(21, 12, 2048, 512, 8, 8), "q3 override(1): IQ3_S/Q4_K must fit");
    expect(p::metal_moe_a10_fits(11, 23, 2048, 512, 8, 8), "q3 override(1): Q3_K/IQ4_XS must fit");
    expect(!p::metal_moe_a10_fits(29, 16, 2048, 512, 8, 8), "q3 override(1): IQ1_M must stay rejected");
    // Explicit offset-alignment contract: 2B for Q2_K/Q3_K/IQ2_*/IQ3_*, 8B for IQ4_XS.
    // Rejection calls return false before scratch allocation or pipeline compilation.
    {
        const auto* dummy_tab = reinterpret_cast<const void* const*>(uintptr_t(0x1000));
        const auto* dummy_grp = reinterpret_cast<const void*>(uintptr_t(0x2000));
        const auto* dummy_x   = reinterpret_cast<const void*>(uintptr_t(0x3000));
        auto* dummy_mid       = reinterpret_cast<void*>(uintptr_t(0x4000));
        auto* dummy_out       = reinterpret_cast<float*>(uintptr_t(0x5000));
        for (int t : {10, 11, 16, 17, 18, 21, 22}) {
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

int test_apple10_q3_moe_parity(g::Stream s) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        int ni;
        int n_ff;
    };
    const FmtCase fmt_cases[] = {
        {"Q2_K/Q2_K",       10, 10, 1024, 512},
        {"IQ2_XXS/IQ2_XXS", 16, 16, 1024, 512},
        {"IQ2_XS/IQ2_S",    17, 22, 1024, 512},
        {"IQ2_S/IQ3_XXS",   22, 18, 1024, 512},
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
        for (int M : {2, 3, 4, 8, 16}) {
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

    p::metal_a10_small_n_set_override(-1);
    p::metal_moe_a10_set_q3_override(-1);

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 Q3 parity: %d/%d cases (Q3_K/IQ3_XXS/IQ3_S/IQ4_XS/mixed, odd-nb, tails, align, M=1..32, 5x det), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_planar_n16_parity_and_icb(g::Stream s) {
    int bad = 0;
    struct Guard {
        Guard() {
            p::metal_a10_small_n_set_override(3);
            p::metal_planar_moe_n16_set_override(1);
            p::metal_moe_n16_v2_set_override(0);
        }
        ~Guard() {
            p::metal_moe_n16_v2_set_override(-1);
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

    // Minimum n_sb == 1 (ni=256, n_ff=256) edge-case parity for m==1 half-row and m>=2 K-split.
    {
        constexpr int kEdgeNi = 256, kEdgeNFf = 256;
        for (const auto& fc : fmts) {
            expect(p::metal_moe_a10_fits(fc.gu, fc.dn, kEdgeNi, kEdgeNFf, 1, kNUsed, /*planar_moe_n16=*/true),
                   "n_sb=1 M=1 must fit");
            expect(p::metal_moe_a10_fits(fc.gu, fc.dn, kEdgeNi, kEdgeNFf, 2, kNUsed, /*planar_moe_n16=*/true),
                   "n_sb=1 M=2 must fit");
            auto bank = ExpertBank::build(fc.gu, fc.dn, kEdgeNi, kEdgeNFf, 64, 8, fc.seed + 500u, /*planar_moe_n16=*/true);
            const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

            const struct { const char* tag; int M; std::vector<int32_t> ids; } edge_runs[] = {
                {"solo_m1_nsb1", 1, {1, 6, 11, 16, 21, 26, 31, 36}},
                {"mix_m2_nsb1",  2, {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11}},
            };
            for (const auto& rs : edge_runs) {
                const int rr = rs.M * kNUsed;
                auto x_host = make_unit_rms_x(rs.M, kEdgeNi, fc.seed + uint32_t(total_checks * 19 + 7));
                auto ref = ref_moe_f32(bank, x_host, rs.ids, kNUsed);

                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kEdgeNi) * sizeof(float));

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kEdgeNi) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kEdgeNi, rs.M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                                             kEdgeNi, kEdgeNFf, rs.M, kNUsed, s, /*planar_moe_n16=*/true);
                const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                                                  d_out.as(), kEdgeNFf, kEdgeNi, rs.M, kNUsed, s,
                                                                  /*planar_q6_n8=*/false, /*planar_moe_n16=*/true);
                if (!ok_dn) {
                    std::printf("FAIL moe_a10_n16 %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                    ++bad;
                    ++total_checks;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(kEdgeNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                ++total_checks;
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_n16 %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                                fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 planar_n16 parity & ICB replay: %d/%d cases (M=1..15 + m=1,2,3,4,8,12,16 + n_sb=1), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_planar_n16_adaptive_parity_and_icb(g::Stream s) {
    int bad = 0;
    struct Guard {
        Guard() {
            p::metal_a10_small_n_set_override(3);
            p::metal_planar_moe_n16_set_override(1);
            p::metal_moe_n16_adaptive_set_override(-1);
        }
        ~Guard() {
            md::set_metal_force_m3_override_for_test(-1);
            p::metal_moe_n16_adaptive_set_override(-1);
            p::metal_planar_moe_n16_set_override(-1);
            p::metal_a10_small_n_set_override(-1);
        }
    } guard;

    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL moe_a10_n16_adaptive: %s\n", msg);
            ++bad;
        }
    };

    // Policy gating: strictly Default-OFF, FORCE_M3=1 fails closed, override=0/1 toggles cleanly.
    if (std::getenv("STRATA_METAL_MOE_N16_ADAPTIVE") == nullptr) {
        expect(!p::metal_moe_n16_adaptive_flag_on(), "STRATA_METAL_MOE_N16_ADAPTIVE must default OFF");
        expect(!p::metal_moe_n16_adaptive_enabled(), "metal_moe_n16_adaptive_enabled() must default OFF");
    }
    p::metal_moe_n16_adaptive_set_override(0);
    expect(!p::metal_moe_n16_adaptive_flag_on(), "override=0 must disable flag_on()");
    expect(!p::metal_moe_n16_adaptive_enabled(), "override=0 must disable enabled()");

    p::metal_moe_n16_adaptive_set_override(1);
    expect(p::metal_moe_n16_adaptive_flag_on(), "override=1 must enable flag_on()");
    expect(p::metal_moe_n16_adaptive_enabled(), "override=1 must enable enabled() on Apple10");

    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_moe_n16_adaptive_enabled(), "FORCE_M3=1 must disable adaptive N16");
    md::set_metal_force_m3_override_for_test(-1);
    expect(p::metal_moe_n16_adaptive_enabled(), "clearing FORCE_M3 must re-enable adaptive N16");

    constexpr int kNi = 2048, kNFf = 512, kNUsed = 8;
    constexpr float kRelTol = 3e-3f;
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    int total_checks = 0;
    float worst_rel = 0.0f;

    const struct { const char* name; int gu; int dn; uint32_t seed; } fmts[] = {
        {"Q4_K/Q6_K", 12, 14, 81001u},
        {"Q5_K/Q5_K", 13, 13, 82001u},
    };
    for (const auto& fc : fmts) {
        auto bank = ExpertBank::build(fc.gu, fc.dn, kNi, kNFf, 128, 8, fc.seed, /*planar_moe_n16=*/true);
        const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

        struct RunSpec { const char* tag; int M; std::vector<int32_t> ids; bool check_icb; };
        std::vector<RunSpec> runs;
        // 1) Explicit m in {1, 2, 3, 4, 6, 8, 12, 16} (sum = 52 -> M=7, n_used=8, rr=56, +4 singletons)
        {
            const int sizes[] = {16, 12, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1};
            std::vector<int32_t> fids;
            int eid = 0;
            for (int sz : sizes) {
                for (int k = 0; k < sz; ++k) fids.push_back(eid);
                ++eid;
            }
            runs.push_back({"forced_m_1_2_3_4_6_8_12_16", 7, std::move(fids), true});
        }
        // 2) Persistent loop overflow (n_groups > grid_y): M=8, count=64, 64 unique experts (grid_y=48 -> 2nd iter!)
        {
            std::vector<int32_t> uids(64);
            for (int i = 0; i < 64; ++i) uids[size_t(i)] = i;
            runs.push_back({"overflow_m8_64uniq_gy48", 8, std::move(uids), true});
        }
        // 3) Mixed m>=2 / m=1 crossing grid_y=48 boundary (M=8, count=64: 9 groups of m=2 + 46 groups of m=1 = 55 groups)
        {
            std::vector<int32_t> mids;
            mids.reserve(64);
            for (int e = 0; e < 9; ++e) {
                mids.push_back(e);
                mids.push_back(e);
            }
            for (int e = 9; e < 55; ++e) mids.push_back(e);
            runs.push_back({"overflow_mixed_m2_to_m1_gy48", 8, std::move(mids), true});
        }
        // 4) Persistent loop overflow at small M<=5 (grid_y=28): M=5, count=40, 40 unique experts (n_groups=40 > 28)
        {
            std::vector<int32_t> uids(40);
            for (int i = 0; i < 40; ++i) uids[size_t(i)] = i + 3;
            runs.push_back({"overflow_m5_40uniq_gy28", 5, std::move(uids), false});
        }
        // 5) Mixed m=4,3,2,1 crossing grid_y=28 (M=5, count=40: m=4, 3, 2, 2, 2 + 27 singletons = 32 groups > 28)
        {
            const int sizes[] = {4, 3, 2, 2, 2};
            std::vector<int32_t> mids;
            int eid = 0;
            for (int sz : sizes) {
                for (int k = 0; k < sz; ++k) mids.push_back(eid);
                ++eid;
            }
            while (int(mids.size()) < 40) mids.push_back(eid++);
            runs.push_back({"overflow_mixed_m5_gy28", 5, std::move(mids), false});
        }
        // 6) Zipf decode batches M in {1, 4, 8, 12, 16}
        for (int M : {1, 4, 8, 12, 16}) {
            runs.push_back({"zipf", M, gen_routing(64, kNUsed, M, 1.2, fc.seed + uint32_t(M * 37)), M == 12});
        }

        for (const auto& rs : runs) {
            const int rr = rs.M * kNUsed;
            auto x_host = make_unit_rms_x(rs.M, kNi, fc.seed + uint32_t(total_checks * 19 + 5));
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
                std::printf("FAIL moe_a10_n16_adaptive %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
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
                std::printf("FAIL moe_a10_n16_adaptive %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
                continue;
            }

            if (rs.check_icb) {
                ck(g::begin_capture(s));
                const bool cap_ok = run_once();
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL moe_a10_n16_adaptive ICB capture %s %s M=%d\n", fc.name, rs.tag, rs.M);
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
                        std::printf("FAIL moe_a10_n16_adaptive ICB replay %s %s M=%d rep=%d: mismatch vs eager\n",
                                    fc.name, rs.tag, rs.M, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // Edge shape ni=256, n_ff=256 (n_sb == 1!) covering m=1, m=2, m=3, m=4, m=12!
    {
        constexpr int kEdgeNi = 256, kEdgeNFf = 256;
        for (const auto& fc : fmts) {
            auto bank = ExpertBank::build(fc.gu, fc.dn, kEdgeNi, kEdgeNFf, 64, 8, fc.seed + 700u, /*planar_moe_n16=*/true);
            const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

            const struct { const char* tag; int M; std::vector<int32_t> ids; } edge_runs[] = {
                {"nsb1_m1", 1, {1, 6, 11, 16, 21, 26, 31, 36}},
                {"nsb1_m1_2_3_4_12", 3, {0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1, 2,2,2, 3,3, 4, 5, 6}},
            };
            for (const auto& rs : edge_runs) {
                const int rr = rs.M * kNUsed;
                auto x_host = make_unit_rms_x(rs.M, kEdgeNi, fc.seed + uint32_t(total_checks * 23 + 11));
                auto ref = ref_moe_f32(bank, x_host, rs.ids, kNUsed);

                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kEdgeNi) * sizeof(float));

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kEdgeNi) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kEdgeNi, rs.M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                const bool ok_gu = xh && p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                                             kEdgeNi, kEdgeNFf, rs.M, kNUsed, s, /*planar_moe_n16=*/true);
                const bool ok_dn = ok_gu && p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                                                  d_out.as(), kEdgeNFf, kEdgeNi, rs.M, kNUsed, s,
                                                                  /*planar_q6_n8=*/false, /*planar_moe_n16=*/true);
                if (!ok_dn) {
                    std::printf("FAIL moe_a10_n16_adaptive %s %s M=%d: dispatch returned false\n", fc.name, rs.tag, rs.M);
                    ++bad;
                    ++total_checks;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(kEdgeNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                ++total_checks;
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_n16_adaptive %s %s M=%d: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                                fc.name, rs.tag, rs.M, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10 planar_n16 adaptive parity & ICB replay: %d/%d cases (m=1,2,3,4,6,8,12,16 + grid_y overflow + n_sb=1), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_chained_tier_whitelist_policy() {
    int bad = 0;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_topo = [&](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * kGiB;
        t.working_set_bytes = ram_gib * kGiB;
        t.from_iokit = true;
        return t;
    };

    const struct { const char* name; md::MetalHwTopo topo; bool expect_tier; } kTiers[] = {
        {"apple9-m4-16g",       make_topo(false, false, 16, 10,  16), false},
        {"apple10-base-16g",    make_topo(true,  false, 17, 10,  16), false},
        {"apple10-pro-48g",     make_topo(true,  false, 17, 20,  48), false},
        {"apple10-pro-64g",     make_topo(true,  false, 17, 20,  64), false},
        {"apple10-max-64g",     make_topo(true,  false, 17, 40,  64), false},
        {"apple10-ultra-64g",   make_topo(true,  false, 17, 64,  64), false},
        {"apple11-ultra-256g",  make_topo(true,  true,  18, 64, 256), false},
        {"apple10-ultra-96g",   make_topo(true,  false, 17, 48,  96), true},
        {"apple10-ultra-256g",  make_topo(true,  false, 17, 64, 256), true},
    };

    int total = 0;
    for (const auto& tc : kTiers) {
        for (int mask = 0; mask < 16; ++mask) {
            const bool autotune = (mask & 1) != 0;
            const bool force_m3 = (mask & 2) != 0;
            const bool mtl4_on  = (mask & 4) != 0;
            const bool adaptive = (mask & 8) != 0;
            const bool want = tc.expect_tier && autotune && !force_m3 && mtl4_on && !adaptive;
            const bool got  = md::moe_a10_chained_tier_allowed(tc.topo, autotune, force_m3, mtl4_on, adaptive);
            ++total;
            if (got != want) {
                std::printf("FAIL chained_tier_whitelist %s (auto=%d m3=%d mtl4=%d adapt=%d): got=%d want=%d\n",
                            tc.name, int(autotune), int(force_m3), int(mtl4_on), int(adaptive),
                            int(got), int(want));
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS chained_tier_whitelist_policy: %d/%d matrix checks (9 tiers x 16 rollback combos: apple10-ultra-96g+ only, zero extrapolation)\n",
                    total, total);
    }
    return bad;
}

int test_apple10_chained_moe_parity(g::Stream s, bool expect_prewarmed) {
    int bad = 0;
    struct Guard {
        Guard() {
            p::metal_a10_small_n_set_override(3);
            p::metal_planar_moe_n16_set_override(1);
            p::metal_moe_n16_adaptive_set_override(0);
        }
        ~Guard() {
            p::metal_moe_n16_adaptive_set_override(-1);
            p::metal_planar_moe_n16_set_override(-1);
            p::metal_a10_small_n_set_override(-1);
        }
    } guard;

    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL moe_a10_chained: %s\n", msg);
            ++bad;
        }
    };

    if (expect_prewarmed) {
        expect(md::moe_a10_chained_sync_scratch_bytes() == kExpectedChainedSyncBytes,
               "apple10-ultra-96g+ warm must pre-allocate exact 164096 B chained sync scratch");
    } else {
        expect(md::moe_a10_chained_sync_scratch_bytes() == 0u,
               "non-Ultra / rollback warm must keep chained sync scratch at 0 bytes before raw test");
    }
    expect(!p::metal_moe_a10_gu_dn_chained_fits(12, 14, 2048, 512, 8, 8, /*planar_moe_n16=*/false),
           "chained fits must reject planar_moe_n16=false");

    auto verify_sync_zeroed = [&](const char* tag) {
        size_t n_u32 = 0u;
        const uint32_t* hv = md::moe_a10_chained_sync_host_view_for_test(&n_u32);
        if (!hv || n_u32 == 0u) {
            std::printf("FAIL moe_a10_chained %s: chained sync host view unavailable\n", tag);
            ++bad;
            return;
        }
        for (size_t i = 0; i < n_u32; ++i) {
            if (hv[i] != 0u) {
                std::printf("FAIL moe_a10_chained %s: stale non-zero sync word[%zu]=0x%08x\n",
                            tag, i, hv[i]);
                ++bad;
                return;
            }
        }
    };

    auto verify_grid_ind = [&](const char* tag, const Buffer& grp_buf, uint32_t expected_slots,
                               int count, bool expect_lt_count) {
        HostMmvqIdsGroup got_grp{};
        ck(g::memcpy_sync(&got_grp, grp_buf.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        const uint32_t* gind = md::moe_a10_chained_grid_ind_host_view_for_test();
        if (!gind) {
            std::printf("FAIL moe_a10_chained %s: grid_ind host view unavailable\n", tag);
            ++bad;
            return;
        }
        if (gind[0] != uint32_t(got_grp.n_groups) || gind[1] != expected_slots || gind[2] != 1u) {
            std::printf("FAIL moe_a10_chained %s: grid_ind={%u,%u,%u} != {%d,%u,1}\n",
                        tag, gind[0], gind[1], gind[2], got_grp.n_groups, expected_slots);
            ++bad;
        }
        if (expect_lt_count && gind[0] >= uint32_t(count)) {
            std::printf("FAIL moe_a10_chained %s: expected n_groups (%u) < count (%d)\n",
                        tag, gind[0], count);
            ++bad;
        }
    };

    constexpr int kNi = 2048, kNFf = 512, kNUsed = 8;
    constexpr uint32_t kMainSlots = uint32_t(kNFf / 16 + kNi / 16);
    constexpr float kRelTol = 3e-3f;
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    Buffer d_mid(size_t(256) * size_t(kNFf) * 2ULL);
    int total_checks = 0;
    float worst_rel = 0.0f;

    // Fail-closed raw guards (invalid quant pairs, non-16B offsets, small dim).
    {
        const auto* dummy_tab = reinterpret_cast<const void* const*>(uintptr_t(0x1000));
        const auto* dummy_x   = reinterpret_cast<const void*>(uintptr_t(0x3000));
        auto* dummy_out       = reinterpret_cast<float*>(uintptr_t(0x5000));
        expect(!md::moe_a10_gu_dn_chained_raw(14, 14, dummy_tab, 0ULL, 0ULL, 0ULL, d_grp.ptr, dummy_x,
                                              d_mid.ptr, dummy_out, kNi, kNFf, 8, 64, kNUsed, s, false, true, 50000u, true),
               "Q6_K GU must fail closed");
        expect(!md::moe_a10_gu_dn_chained_raw(12, 12, dummy_tab, 0ULL, 0ULL, 0ULL, d_grp.ptr, dummy_x,
                                              d_mid.ptr, dummy_out, kNi, kNFf, 8, 64, kNUsed, s, false, true, 50000u, true),
               "Q4_K DN must fail closed");
        expect(!md::moe_a10_gu_dn_chained_raw(12, 13, dummy_tab, 0ULL, 8ULL, 0ULL, d_grp.ptr, dummy_x,
                                              d_mid.ptr, dummy_out, kNi, kNFf, 8, 64, kNUsed, s, false, true, 50000u, true),
               "non-16B up_off must fail closed");
        expect(!md::moe_a10_gu_dn_chained_raw(12, 13, dummy_tab, 0ULL, 0ULL, 8ULL, d_grp.ptr, dummy_x,
                                              d_mid.ptr, dummy_out, kNi, kNFf, 8, 64, kNUsed, s, false, true, 50000u, true),
               "non-16B down_off must fail closed");
    }

    uint32_t* const chained_ind = p::metal_moe_a10_chained_grid_ind_ptr(s);
    expect(chained_ind != nullptr, "metal_moe_a10_chained_grid_ind_ptr(s) must return non-null");
    expect(md::moe_a10_chained_sync_scratch_bytes() > 0u,
           "chained sync scratch must be allocated after metal_moe_a10_chained_grid_ind_ptr");
    const uint64_t ind_disp_before = g::metal::indirect_dispatches();

    const struct QuantPair { const char* name; int gu; int dn; uint32_t seed; } kPairs[] = {
        {"Q4_K/Q5_K", 12, 13, 91001u},
        {"Q4_K/Q6_K", 12, 14, 92001u},
        {"Q5_K/Q5_K", 13, 13, 93001u},
        {"Q5_K/Q6_K", 13, 14, 94001u},
    };
    std::vector<ExpertBank> banks;
    banks.reserve(std::size(kPairs));
    for (const auto& qp : kPairs) {
        banks.push_back(ExpertBank::build(qp.gu, qp.dn, kNi, kNFf, 128, 8, qp.seed, /*planar_moe_n16=*/true));
    }

    // 1) Full quant-pair x row-count matrix via indirect {n_groups, gu+dn, 1}:
    //    R in {1, 4, 8, 12, 16} + forced m in {1,2,3,4,8,12,16}
    for (size_t pi = 0; pi < std::size(kPairs); ++pi) {
        const auto& qp = kPairs[pi];
        const auto& bank = banks[pi];
        const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

        struct RunCfg { const char* tag; int M; std::vector<int32_t> ids; bool use_mb; bool expect_lt; };
        std::vector<RunCfg> runs;
        {
            std::vector<int32_t> solo_ids(8);
            for (int i = 0; i < 8; ++i) solo_ids[size_t(i)] = i * 7 + 2;
            runs.push_back({"R1_r8", 1, std::move(solo_ids), false, false});
        }
        runs.push_back({"R4_r8", 4, gen_routing(64, kNUsed, 4, 1.2, qp.seed + 41u), false, true});
        runs.push_back({"R8_r8", 8, gen_routing(64, kNUsed, 8, 1.2, qp.seed + 81u), false, true});
        runs.push_back({"R12_r8", 12, gen_routing(64, kNUsed, 12, 1.2, qp.seed + 121u), false, true});
        runs.push_back({"R12_mb", 12, gen_routing(64, kNUsed, 12, 1.2, qp.seed + 122u), true, true});
        runs.push_back({"R16_r8", 16, gen_routing(64, kNUsed, 16, 1.2, qp.seed + 161u), false, true});
        runs.push_back({"R16_mb", 16, gen_routing(64, kNUsed, 16, 1.2, qp.seed + 162u), true, true});
        {
            const int sizes[] = {16, 12, 8, 4, 3, 2, 1, 1, 1};
            std::vector<int32_t> fids;
            int eid = 0;
            for (int sz : sizes) {
                for (int k = 0; k < sz; ++k) fids.push_back(eid);
                ++eid;
            }
            runs.push_back({"forced_m_r8", 6, fids, false, true});
            runs.push_back({"forced_m_mb", 6, std::move(fids), true, true});
        }

        for (const auto& rc : runs) {
            const int rr = rc.M * kNUsed;
            auto x_host = make_unit_rms_x(rc.M, kNi, qp.seed + uint32_t(total_checks * 13 + 7));
            auto ref = ref_moe_f32(bank, x_host, rc.ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rc.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rc.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool ok = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                kNi, kNFf, rc.M, rr, kNUsed, s, rc.use_mb, /*run_fallback=*/true,
                /*max_poll=*/50000u, /*use_indirect_grid=*/true);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL moe_a10_chained %s %s: dispatch returned false\n", qp.name, rc.tag);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_out.read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_chained %s %s: finite=%d max_abs=%g rel_err=%.3e (tol=%.1e)\n",
                            qp.name, rc.tag, int(st.finite), st.max_abs, st.rel_err, kRelTol);
                ++bad;
            }
            verify_grid_ind(rc.tag, d_grp, kMainSlots, rr, rc.expect_lt);
            verify_sync_zeroed(rc.tag);
        }
    }
    expect(g::metal::indirect_dispatches() > ind_disp_before,
           "indirect chained parity must execute real GPU indirect dispatches");

    // 2) Minimum n_sb == 1 (ni=256, n_ff=256) edge parity on Q4_K/Q5_K and Q5_K/Q6_K
    {
        constexpr int kEdgeNi = 256, kEdgeNFf = 256;
        constexpr uint32_t kEdgeSlots = uint32_t(kEdgeNFf / 16 + kEdgeNi / 16);
        Buffer d_edge_mid(size_t(64) * size_t(kEdgeNFf) * 2ULL);
        for (size_t epi : {size_t(0), size_t(3)}) {
            const auto& qp = kPairs[epi];
            auto bank = ExpertBank::build(qp.gu, qp.dn, kEdgeNi, kEdgeNFf, 64, 8, qp.seed + 600u, /*planar_moe_n16=*/true);
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            const struct { const char* tag; int M; std::vector<int32_t> ids; bool use_mb; bool expect_lt; } edge_runs[] = {
                {"nsb1_R1_r8", 1, {1, 5, 9, 13, 17, 21, 25, 29}, false, false},
                {"nsb1_mix_mb", 3, {0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1, 2,2,2, 3,3, 4, 5, 6}, true, true},
            };
            for (const auto& er : edge_runs) {
                const int rr = er.M * kNUsed;
                auto x_host = make_unit_rms_x(er.M, kEdgeNi, qp.seed + uint32_t(total_checks * 19 + 5));
                auto ref = ref_moe_f32(bank, x_host, er.ids, kNUsed);
                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(er.ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kEdgeNi) * sizeof(float));

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kEdgeNi) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kEdgeNi, er.M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kEdgeSlots);
                const bool ok = xh && md::moe_a10_gu_dn_chained_raw(
                    qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                    d_grp.ptr, xh, d_edge_mid.ptr, d_out.as(),
                    kEdgeNi, kEdgeNFf, er.M, rr, kNUsed, s, er.use_mb, /*run_fallback=*/true,
                    /*max_poll=*/50000u, /*use_indirect_grid=*/true);
                ++total_checks;
                if (!ok) {
                    std::printf("FAIL moe_a10_chained %s %s: dispatch returned false\n", qp.name, er.tag);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(kEdgeNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_chained %s %s: finite=%d max_abs=%g rel_err=%.3e\n",
                                qp.name, er.tag, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
                verify_grid_ind(er.tag, d_grp, kEdgeSlots, rr, er.expect_lt);
                verify_sync_zeroed(er.tag);
            }
        }
    }

    // 3) Consecutive 4-layer (2x r8 + 2x mb) indirect self-reset reuse on ONE stream with ZERO host clears
    //    or syncs between layers, tested both with run_fallback=true (Mode 2) and run_fallback=false (Mode 1).
    for (bool run_fb : {true, false}) {
        struct LayerJob {
            size_t bank_idx;
            int M;
            bool use_mb;
            std::vector<int32_t> ids;
            std::vector<float> x_host;
            std::vector<float> ref;
            std::unique_ptr<Buffer> d_x;
            std::unique_ptr<Buffer> d_ids;
            std::unique_ptr<Buffer> d_out;
        };
        const struct { size_t bi; int M; bool mb; uint32_t seed; } specs[4] = {
            {0u,  8, false, 95101u},  // Q4_K/Q5_K R=8
            {3u,  8, false, 95201u},  // Q5_K/Q6_K R=8
            {1u, 16, true,  95301u},  // Q4_K/Q6_K R=16 mb
            {2u, 16, true,  95401u},  // Q5_K/Q5_K R=16 mb
        };
        std::vector<LayerJob> jobs;
        jobs.reserve(4);
        for (const auto& sp : specs) {
            LayerJob j;
            j.bank_idx = sp.bi;
            j.M = sp.M;
            j.use_mb = sp.mb;
            j.ids = gen_routing(64, kNUsed, sp.M, 1.2, sp.seed);
            j.x_host = make_unit_rms_x(sp.M, kNi, sp.seed + 17u);
            j.ref = ref_moe_f32(banks[sp.bi], j.x_host, j.ids, kNUsed);
            j.d_x = std::make_unique<Buffer>(j.x_host);
            j.d_ids = std::make_unique<Buffer>(size_t(sp.M * kNUsed) * sizeof(int32_t));
            j.d_ids->put(j.ids.data(), size_t(sp.M * kNUsed) * sizeof(int32_t));
            j.d_out = std::make_unique<Buffer>(size_t(sp.M * kNUsed) * size_t(kNi) * sizeof(float));
            ck(g::memset_async(j.d_out->ptr, 0xFF, size_t(sp.M * kNUsed) * size_t(kNi) * sizeof(float), s));
            jobs.push_back(std::move(j));
        }

        // Enqueue all 4 layers back-to-back without synchronizing or clearing sync scratch.
        bool all_ok = true;
        for (size_t li = 0; li < jobs.size(); ++li) {
            const auto& j = jobs[li];
            const auto& qp = kPairs[j.bank_idx];
            const auto& bank = banks[j.bank_idx];
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            const int rr = j.M * kNUsed;
            void* xh = p::metal_dense_a10_to_half(j.d_x->as(), kNi, j.M, s, false);
            p::metal_moe_a10_group_sort_desc(j.d_ids->as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            if (!xh || !md::moe_a10_gu_dn_chained_raw(
                    qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                    d_grp.ptr, xh, d_mid.ptr, j.d_out->as(),
                    kNi, kNFf, j.M, rr, kNUsed, s, j.use_mb, run_fb,
                    /*max_poll=*/50000u, /*use_indirect_grid=*/true)) {
                all_ok = false;
            }
        }
        ck(g::stream_synchronize(s));
        expect(all_ok, run_fb ? "4-layer reuse (fb=1) dispatch failed" : "4-layer reuse (fb=0) dispatch failed");
        for (size_t li = 0; li < jobs.size(); ++li) {
            const auto& j = jobs[li];
            const int rr = j.M * kNUsed;
            auto got = j.d_out->read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(got, j.ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            ++total_checks;
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_chained 4L_reuse(fb=%d) L%zu (%s M=%d): finite=%d max_abs=%g rel_err=%.3e\n",
                            int(run_fb), li, kPairs[j.bank_idx].name, j.M, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
        }
        verify_sync_zeroed(run_fb ? "4L_reuse_fb1" : "4L_reuse_fb0");
    }

    // 4) Forced low max_poll (max_poll=1 partial timeout AND max_poll=0 guaranteed 100% fallback)
    //    via indirect chained + indirect fallback, followed immediately by a normal max_poll=50000 run.
    for (uint32_t forced_poll : {1u, 0u}) {
        const struct { size_t bi; int M; bool mb; bool forced_m; const char* tag; } fb_cases[] = {
            {0u,  1, false, false, "fb_q4q5_R1_r8"},
            {1u,  8, false, false, "fb_q4q6_R8_r8"},
            {2u,  6, true,  true,  "fb_q5q5_forced_m_mb"},
            {3u, 16, true,  false, "fb_q5q6_R16_mb"},
        };
        for (const auto& fc : fb_cases) {
            const auto& qp = kPairs[fc.bi];
            const auto& bank = banks[fc.bi];
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            const int rr = fc.M * kNUsed;
            std::vector<int32_t> ids;
            if (fc.forced_m) {
                const int sizes[] = {16, 12, 8, 4, 3, 2, 1, 1, 1};
                int eid = 0;
                for (int sz : sizes) {
                    for (int k = 0; k < sz; ++k) ids.push_back(eid);
                    ++eid;
                }
            } else if (fc.M == 1) {
                ids = {2, 9, 16, 23, 30, 37, 44, 51};
            } else {
                ids = gen_routing(64, kNUsed, fc.M, 1.2, qp.seed + forced_poll * 97u + 503u);
            }
            auto x_host = make_unit_rms_x(fc.M, kNi, qp.seed + forced_poll * 31u + 607u);
            auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

            // (a) Forced low max_poll with run_fallback=true
            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, fc.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool ok_fb = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                kNi, kNFf, fc.M, rr, kNUsed, s, fc.mb, /*run_fallback=*/true,
                forced_poll, /*use_indirect_grid=*/true);
            ck(g::stream_synchronize(s));
            ++total_checks;
            if (!ok_fb) {
                std::printf("FAIL moe_a10_chained %s (max_poll=%u): dispatch returned false\n", fc.tag, forced_poll);
                ++bad;
                continue;
            }
            {
                auto got = d_out.read(size_t(rr) * size_t(kNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_chained %s (max_poll=%u): finite=%d max_abs=%g rel_err=%.3e\n",
                                fc.tag, forced_poll, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
                verify_sync_zeroed(fc.tag);
            }

            // (b) Immediate normal run (max_poll=50000, NO host clear) verifying clean post-fallback state
            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            xh = p::metal_dense_a10_to_half(d_x.as(), kNi, fc.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool ok_post = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                kNi, kNFf, fc.M, rr, kNUsed, s, fc.mb, /*run_fallback=*/true,
                /*max_poll=*/50000u, /*use_indirect_grid=*/true);
            ck(g::stream_synchronize(s));
            ++total_checks;
            if (!ok_post) {
                std::printf("FAIL moe_a10_chained %s post-fb normal: dispatch returned false\n", fc.tag);
                ++bad;
                continue;
            }
            {
                auto got = d_out.read(size_t(rr) * size_t(kNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_chained %s post-fb normal: finite=%d max_abs=%g rel_err=%.3e\n",
                                fc.tag, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
                verify_sync_zeroed("post_fb_normal");
            }
        }
    }

    // 5) Fused router_a10_route_group_desc (v2, v4_r1, v3_r8, v3_r16) -> chained_ind -> indirect chained GU->DN
    //    verifying zero-extra-dispatch RAW barrier across all route+group variants.
    {
        constexpr int kRouteExp = 64;
        const struct { const char* tag; int M; bool use_v3; bool use_mb; bool expect_lt; uint32_t seed; } r_cases[] = {
            {"route_v2_R8",     8, false, false, true,  96101u},
            {"route_v4_r1_R1",  1, true,  false, false, 96201u},
            {"route_v3_r8_R8",  8, true,  false, true,  96301u},
            {"route_v3_r16_R16",16, true, true,  true,  96401u},
        };
        const auto& qp = kPairs[0];
        const auto& bank = banks[0];
        const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
        for (const auto& rc : r_cases) {
            const int rr = rc.M * kNUsed;
            std::mt19937 rng(rc.seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> h_logits(size_t(rc.M) * size_t(kRouteExp));
            for (int r = 0; r < rc.M; ++r) {
                for (int e = 0; e < kRouteExp; ++e) {
                    // Add shared expert bias so rows collide on popular experts (n_groups < count for M > 1).
                    const float pop = (e < 16) ? 1.8f : 0.0f;
                    h_logits[size_t(r) * size_t(kRouteExp) + size_t(e)] = pop + nd(rng);
                }
            }
            auto x_host = make_unit_rms_x(rc.M, kNi, rc.seed + 37u);
            Buffer d_logits(h_logits);
            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            Buffer d_wts(size_t(rr) * sizeof(float));
            Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rc.M, s, false);
            const bool rg_ok = rc.use_v3
                ? md::router_a10_route_group_desc_v3_raw(
                      d_logits.as(), kRouteExp, kNUsed, rc.M, 1.0f, 0.0f,
                      d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s, /*force_max_c=*/0,
                      chained_ind, kMainSlots)
                : md::router_a10_route_group_desc_v2_raw(
                      d_logits.as(), kRouteExp, kNUsed, rc.M, 1.0f, 0.0f,
                      d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s,
                      chained_ind, kMainSlots);
            const bool ch_ok = rg_ok && xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                kNi, kNFf, rc.M, rr, kNUsed, s, rc.use_mb, /*run_fallback=*/true,
                /*max_poll=*/50000u, /*use_indirect_grid=*/true);
            ck(g::stream_synchronize(s));
            ++total_checks;
            if (!ch_ok) {
                std::printf("FAIL moe_a10_chained %s: route/chained dispatch returned false\n", rc.tag);
                ++bad;
                continue;
            }
            std::vector<int32_t> routed_ids(static_cast<size_t>(rr));
            ck(g::memcpy_sync(routed_ids.data(), d_ids.ptr, size_t(rr) * sizeof(int32_t), g::kDeviceToHost));
            auto ref = ref_moe_f32(bank, x_host, routed_ids, kNUsed);
            auto got = d_out.read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_chained %s: finite=%d max_abs=%g rel_err=%.3e\n",
                            rc.tag, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
            verify_grid_ind(rc.tag, d_grp, kMainSlots, rr, rc.expect_lt);
            verify_sync_zeroed(rc.tag);
        }
    }

    // 6) Native Metal 4 (MTL4) graph capture & 3x replay of full indirect chain
    //    (group_sort_desc -> indirect chained GU->DN -> indirect fallback; Mode 1, Mode 2, max_poll=1),
    //    plus Metal 3 ICB capture fail-closed check for use_indirect_grid=true.
    if (g::metal::mtl4_device_supported()) {
        const bool prev_mtl4 = g::metal::mtl4_active();
        struct Mtl4Guard {
            bool prev;
            ~Mtl4Guard() { (void) g::metal::enable_mtl4(prev); }
        } mtl4_guard{prev_mtl4};

        // (a) Metal 3 (mtl4_active=false) must disable public chained gate and fail closed on indirect capture.
        if (g::metal::enable_mtl4(false)) {
            expect(!p::metal_moe_a10_gu_dn_chained_enabled(),
                   "STRATA_METAL_MTL4=0 (mtl4_active=false) must disable chained");
            const auto& qp = kPairs[0];
            const auto& bank = banks[0];
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            auto ids = gen_routing(64, kNUsed, 8, 1.2, 97001u);
            auto x_host = make_unit_rms_x(8, kNi, 97002u);
            Buffer d_x(x_host);
            Buffer d_ids(size_t(64) * sizeof(int32_t));
            d_ids.put(ids.data(), size_t(64) * sizeof(int32_t));
            Buffer d_out(size_t(64) * size_t(kNi) * sizeof(float));
            ck(g::begin_capture(s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, 8, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), 64, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool m3_ok = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                kNi, kNFf, 8, 64, kNUsed, s, false, true, 50000u, /*use_indirect_grid=*/true);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            g::graph_destroy(gr);
            expect(!m3_ok, "Metal 3 capture must fail closed (return false) for use_indirect_grid=true");
        }

        // (b) Native MTL4 graph capture + 3x bitwise-identical replay with indirect chained grid!
        if (g::metal::enable_mtl4(true)) {
            const struct { size_t bi; int M; bool mb; bool run_fb; uint32_t max_poll; const char* tag; } g_cases[] = {
                {0u,  8, false, false, 50000u, "mtl4_graph_ind_mode1_R8"},
                {0u,  8, false, true,  50000u, "mtl4_graph_ind_mode2_R8"},
                {3u, 16, true,  true,  50000u, "mtl4_graph_ind_mode2_R16_mb"},
                {1u,  8, false, true,      1u, "mtl4_graph_ind_mode2_poll1_R8"},
            };
            for (const auto& gc : g_cases) {
                const auto& qp = kPairs[gc.bi];
                const auto& bank = banks[gc.bi];
                const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
                const int rr = gc.M * kNUsed;
                auto ids = gen_routing(64, kNUsed, gc.M, 1.2, qp.seed + 777u + gc.max_poll);
                auto x_host = make_unit_rms_x(gc.M, kNi, qp.seed + 888u + uint32_t(gc.M));
                auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);

                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

                ck(g::begin_capture(s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, gc.M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
                bool cap_ok = xh && md::moe_a10_gu_dn_chained_raw(
                    qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                    d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                    kNi, kNFf, gc.M, rr, kNUsed, s, gc.mb, gc.run_fb, gc.max_poll,
                    /*use_indirect_grid=*/true);
                if (!gc.run_fb) {
                    // Emit a second chained layer so disp_count >= 4 exercises Mtl4GraphSeg on Mode 1 too.
                    cap_ok = cap_ok && md::moe_a10_gu_dn_chained_raw(
                        qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                        d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                        kNi, kNFf, gc.M, rr, kNUsed, s, gc.mb, gc.run_fb, gc.max_poll,
                        /*use_indirect_grid=*/true);
                }
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL moe_a10_chained %s: capture failed\n", gc.tag);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                std::vector<float> first_out;
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got = d_out.read(size_t(rr) * size_t(kNi));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    ++total_checks;
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL moe_a10_chained %s rep=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    gc.tag, rep, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                    if (rep == 0) {
                        first_out = std::move(got);
                    } else if (gc.max_poll == 50000u &&
                               std::memcmp(got.data(), first_out.data(), first_out.size() * sizeof(float)) != 0) {
                        std::printf("FAIL moe_a10_chained %s rep=%d: replay not bitwise identical to rep 0\n",
                                    gc.tag, rep);
                        ++bad;
                    }
                    verify_grid_ind(gc.tag, d_grp, kMainSlots, rr, true);
                    verify_sync_zeroed(gc.tag);
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }

            // Exercise public metal_moe_a10_gu_dn_chained() gate, atomic rollback switches, & live indirect path
            // (active strictly on apple10-ultra-96g+ with MTL4 + autotune + !FORCE_M3 + !ADAPTIVE).
            if (p::metal_moe_a10_gu_dn_chained_enabled()) {
                // Verify all 3 runtime rollback overrides + adaptive disable chained cleanly.
                md::set_metal_autotune_override_for_test(0);
                expect(!p::metal_moe_a10_gu_dn_chained_enabled(),
                       "STRATA_METAL_AUTOTUNE=0 must disable chained");
                md::set_metal_autotune_override_for_test(-1);

                md::set_metal_force_m3_override_for_test(1);
                expect(!p::metal_moe_a10_gu_dn_chained_enabled(),
                       "STRATA_METAL_FORCE_M3=1 must disable chained");
                md::set_metal_force_m3_override_for_test(-1);

                p::metal_moe_n16_adaptive_set_override(1);
                expect(!p::metal_moe_a10_gu_dn_chained_enabled(),
                       "STRATA_METAL_MOE_N16_ADAPTIVE=1 must disable chained");
                p::metal_moe_n16_adaptive_set_override(0);
                expect(p::metal_moe_a10_gu_dn_chained_enabled(),
                       "chained must re-enable after restoring rollback overrides");
                expect(p::metal_moe_a10_gu_dn_chained_fits(12, 13, kNi, kNFf, 16, kNUsed, true),
                       "public chained fits must accept n_tok=16");
                expect(!p::metal_moe_a10_gu_dn_chained_fits(12, 13, kNi, kNFf, 17, kNUsed, true),
                       "public chained fits must reject n_tok=17 (above measured n_tok <= 16 cap)");
                expect(!p::metal_moe_a10_gu_dn_chained_fits(12, 13, kNi, kNFf, 32, kNUsed, true),
                       "public chained fits must reject n_tok=32 (above measured n_tok <= 16 cap)");

                const struct { size_t bi; int M; } pub_cases[] = {{0u, 8}, {3u, 16}};
                for (const auto& pc : pub_cases) {
                    const auto& qp = kPairs[pc.bi];
                    const auto& bank = banks[pc.bi];
                    const int M = pc.M;
                    const int rr = M * kNUsed;
                    const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
                    expect(p::metal_moe_a10_gu_dn_chained_fits(qp.gu, qp.dn, kNi, kNFf, M, kNUsed, true),
                           "public chained fits must return true when enabled");
                    auto ids = gen_routing(64, kNUsed, M, 1.2, qp.seed + 999u);
                    auto x_host = make_unit_rms_x(M, kNi, qp.seed + 1009u);
                    auto unrel_host = make_unit_rms_x(M, kNi, qp.seed + 1019u);
                    auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);
                    Buffer d_x(x_host);
                    Buffer d_unrel(unrel_host);
                    Buffer d_ids(size_t(rr) * sizeof(int32_t));
                    d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                    Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));
                    Buffer d_out_split(size_t(rr) * size_t(kNi) * sizeof(float));

                    // (i) Default combined call (run_fallback=true)
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
                    const bool ok = xh && p::metal_moe_a10_gu_dn_chained(
                        qp.gu, qp.dn, bank.table_ptr(), up_off, bank.down_off,
                        d_grp.ptr, xh, d_out.as(), kNi, kNFf, M, kNUsed, s, /*planar_moe_n16=*/true);
                    ck(g::stream_synchronize(s));
                    ++total_checks;
                    if (!ok) {
                        std::printf("FAIL moe_a10_chained public %s M=%d: returned false\n", qp.name, M);
                        ++bad;
                        continue;
                    }
                    auto got = d_out.read(size_t(rr) * size_t(kNi));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL moe_a10_chained public %s M=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    qp.name, M, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                    verify_grid_ind("public_chained", d_grp, kMainSlots, rr, true);
                    verify_sync_zeroed("public_chained");

                    // (ii) Split-wave call (run_fallback=false -> unrelated dispatch -> metal_moe_a10_gu_dn_chained_fallback)
                    ck(g::memset_async(d_out_split.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                    p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
                    const bool ok_split = xh && p::metal_moe_a10_gu_dn_chained(
                        qp.gu, qp.dn, bank.table_ptr(), up_off, bank.down_off,
                        d_grp.ptr, xh, d_out_split.as(), kNi, kNFf, M, kNUsed, s, /*planar_moe_n16=*/true,
                        /*run_fallback=*/false);
                    (void) p::metal_dense_a10_to_half(d_unrel.as(), kNi, M, s, /*use_sh_slot=*/true);
                    p::metal_moe_a10_gu_dn_chained_fallback(
                        qp.dn, bank.table_ptr(), bank.down_off, d_grp.ptr, d_out_split.as(),
                        kNi, kNFf, M, kNUsed, s, /*planar_moe_n16=*/true);
                    ck(g::stream_synchronize(s));
                    ++total_checks;
                    if (!ok_split) {
                        std::printf("FAIL moe_a10_chained public_split %s M=%d: returned false\n", qp.name, M);
                        ++bad;
                        continue;
                    }
                    auto got_split = d_out_split.read(size_t(rr) * size_t(kNi));
                    if (std::memcmp(got_split.data(), got.data(), got.size() * sizeof(float)) != 0) {
                        std::printf("FAIL moe_a10_chained public_split %s M=%d: not bitwise identical to combined call\n",
                                    qp.name, M);
                        ++bad;
                    }
                    verify_sync_zeroed("public_chained_split");
                }
            } else {
                expect(!p::metal_moe_a10_gu_dn_chained_fits(12, 13, kNi, kNFf, 8, kNUsed, true),
                       "public chained fits must return false when tier/rollback gate is OFF");
                // Safe no-op when disabled.
                p::metal_moe_a10_gu_dn_chained_fallback(13, nullptr, 0ULL, nullptr, nullptr, kNi, kNFf, 8, kNUsed, s, true);
            }
        }
    }

    // 7) Split-wave fallback parity (always runs on Apple10):
    //    Verifies chained(run_fallback=false) -> unrelated intervening dispatch -> fallback_raw()
    //    recovers 100% under forced max_poll in {1, 0} with full fb_ind/fb_mask/sync self-reset,
    //    and is bitwise identical to combined run_fallback=true under normal max_poll=50000.
    {
        const auto* dummy_tab = reinterpret_cast<const void* const*>(uintptr_t(0x1000));
        auto* dummy_out       = reinterpret_cast<float*>(uintptr_t(0x5000));
        expect(!md::moe_a10_gu_dn_chained_fallback_raw(12, dummy_tab, 0ULL, d_grp.ptr, d_mid.ptr, dummy_out,
                                                       kNi, kNFf, 64, kNUsed, s, false),
               "fallback_raw must reject Q4_K DN");
        expect(!md::moe_a10_gu_dn_chained_fallback_raw(13, dummy_tab, 8ULL, d_grp.ptr, d_mid.ptr, dummy_out,
                                                       kNi, kNFf, 64, kNUsed, s, false),
               "fallback_raw must reject non-16B down_off");

        const struct { size_t bi; int M; bool mb; const char* tag; } sp_cases[] = {
            {0u,  8, false, "split_q4q5_R8_r8"},
            {3u, 16, true,  "split_q5q6_R16_mb"},
        };
        for (const auto& sc_case : sp_cases) {
            const auto& qp = kPairs[sc_case.bi];
            const auto& bank = banks[sc_case.bi];
            const int M = sc_case.M;
            const int rr = M * kNUsed;
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            auto ids = gen_routing(64, kNUsed, M, 1.2, qp.seed + 1201u);
            auto x_host = make_unit_rms_x(M, kNi, qp.seed + 1217u);
            auto unrel_host = make_unit_rms_x(M, kNi, qp.seed + 1229u);
            auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_unrel(unrel_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out_comb(size_t(rr) * size_t(kNi) * sizeof(float));
            Buffer d_out_split(size_t(rr) * size_t(kNi) * sizeof(float));

            // (a) Forced low max_poll in {1, 0} with intervening unrelated dispatch before fallback_raw
            for (uint32_t forced_poll : {1u, 0u}) {
                ck(g::memset_async(d_out_split.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
                const bool ok_ch = xh && md::moe_a10_gu_dn_chained_raw(
                    qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                    d_grp.ptr, xh, d_mid.ptr, d_out_split.as(),
                    kNi, kNFf, M, rr, kNUsed, s, sc_case.mb, /*run_fallback=*/false,
                    forced_poll, /*use_indirect_grid=*/true);
                // Intervening unrelated dispatch on disjoint buffer (models Wave 3 sh_down overlap).
                void* unrel_xh = p::metal_dense_a10_to_half(d_unrel.as(), kNi, M, s, /*use_sh_slot=*/true);
                const bool ok_fb = ok_ch && (unrel_xh != nullptr) && md::moe_a10_gu_dn_chained_fallback_raw(
                    qp.dn, bank.table_ptr(), bank.down_off, d_grp.ptr, d_mid.ptr, d_out_split.as(),
                    kNi, kNFf, rr, kNUsed, s, sc_case.mb);
                ck(g::stream_synchronize(s));
                ++total_checks;
                if (!ok_fb) {
                    std::printf("FAIL moe_a10_chained %s (split poll=%u): dispatch failed\n", sc_case.tag, forced_poll);
                    ++bad;
                    continue;
                }
                auto got = d_out_split.read(size_t(rr) * size_t(kNi));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_chained %s (split poll=%u): finite=%d max_abs=%g rel_err=%.3e\n",
                                sc_case.tag, forced_poll, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
                verify_sync_zeroed(sc_case.tag);
            }

            // (b) Normal max_poll=50000: split (run_fallback=false -> unrelated dispatch -> fallback_raw)
            //     must be bitwise identical to combined run_fallback=true and leave 0 fallback state.
            ck(g::memset_async(d_out_comb.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool ok_comb = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out_comb.as(),
                kNi, kNFf, M, rr, kNUsed, s, sc_case.mb, /*run_fallback=*/true,
                /*max_poll=*/50000u, /*use_indirect_grid=*/true);
            ck(g::stream_synchronize(s));

            ck(g::memset_async(d_out_split.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s, chained_ind, kMainSlots);
            const bool ok_sp = xh && md::moe_a10_gu_dn_chained_raw(
                qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                d_grp.ptr, xh, d_mid.ptr, d_out_split.as(),
                kNi, kNFf, M, rr, kNUsed, s, sc_case.mb, /*run_fallback=*/false,
                /*max_poll=*/50000u, /*use_indirect_grid=*/true);
            void* unrel_xh = p::metal_dense_a10_to_half(d_unrel.as(), kNi, M, s, /*use_sh_slot=*/true);
            const bool ok_sp_fb = ok_sp && (unrel_xh != nullptr) && md::moe_a10_gu_dn_chained_fallback_raw(
                qp.dn, bank.table_ptr(), bank.down_off, d_grp.ptr, d_mid.ptr, d_out_split.as(),
                kNi, kNFf, rr, kNUsed, s, sc_case.mb);
            ck(g::stream_synchronize(s));
            ++total_checks;
            if (!ok_comb || !ok_sp_fb) {
                std::printf("FAIL moe_a10_chained %s (split normal): dispatch failed\n", sc_case.tag);
                ++bad;
                continue;
            }
            auto got_comb = d_out_comb.read(size_t(rr) * size_t(kNi));
            auto got_split = d_out_split.read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(got_split, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_chained %s (split normal): finite=%d max_abs=%g rel_err=%.3e\n",
                            sc_case.tag, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
            if (std::memcmp(got_split.data(), got_comb.data(), got_comb.size() * sizeof(float)) != 0) {
                std::printf("FAIL moe_a10_chained %s (split normal): not bitwise identical to combined call\n",
                            sc_case.tag);
                ++bad;
            }
            verify_sync_zeroed("split_normal");
        }
    }

    // 8) Production Stress Suite (always runs on Apple10):
    //    (8.1) Extreme oversubscription: E_uniq = 256 (grid = {256, 160, 1} = 40,960 TGs!), 50x runs
    //          verifying 0 hang, 100% accuracy, and 50/50 sync/fb_mask/fb_ind == 0.
    //    (8.2) Same-buffer mid_h 40-layer x 5-step = 200-dispatch zero-sync consecutive reuse (m in {2, 4, 8}),
    //          proving coh->sg_buf cross-layer determinism with zero L1 stale reads across adjacent groups.
    {
        using Clock = std::chrono::steady_clock;

        // (8.1) Extreme oversubscription: E_uniq = 256 (n_tok=32, n_used=8, count=256,
        //       grid = {256, 160, 1} = 40,960 TGs!), 50 runs verifying 0 hang, 100% parity, 50/50 sync/fb == 0.
        {
            constexpr int kOverM = 32;
            constexpr int kOverCount = kOverM * kNUsed;  // 256 distinct experts
            const auto& qp = kPairs[0];
            const auto& bank = banks[0];
            const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

            // Reuse the existing 8-template VRAM blob to populate a 256-entry indirect expert table (2 KiB).
            std::vector<const void*> h_tab256(static_cast<size_t>(kOverCount));
            for (int e = 0; e < kOverCount; ++e) {
                h_tab256[size_t(e)] = static_cast<const uint8_t*>(bank.d_slots_blob->ptr)
                                    + bank.slot_stride * size_t(e % bank.n_tpl);
            }
            Buffer d_tab256(size_t(kOverCount) * sizeof(void*));
            d_tab256.put(h_tab256.data(), size_t(kOverCount) * sizeof(void*));
            ck(g::metal::register_indirect(d_tab256.ptr, h_tab256.data(), size_t(kOverCount)));
            const auto* tab256_ptr = static_cast<const void* const*>(d_tab256.ptr);

            std::vector<int32_t> ids256(static_cast<size_t>(kOverCount));
            std::iota(ids256.begin(), ids256.end(), 0);
            auto x_host = make_unit_rms_x(kOverM, kNi, 98501u);
            auto ref = ref_moe_f32(bank, x_host, ids256, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(kOverCount) * sizeof(int32_t));
            d_ids.put(ids256.data(), size_t(kOverCount) * sizeof(int32_t));
            Buffer d_out(size_t(kOverCount) * size_t(kNi) * sizeof(float));

            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, kOverM, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), kOverCount, d_grp.ptr, s, chained_ind, kMainSlots);
            ck(g::stream_synchronize(s));
            verify_grid_ind("oversub_256", d_grp, kMainSlots, kOverCount, /*expect_lt_count=*/false);

            bool ok_over = (xh != nullptr);
            double sum_ms = 0.0, max_ms = 0.0;
            for (int rep = 0; rep < 50 && ok_over; ++rep) {
                if (rep == 0 || rep == 49) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(kOverCount) * size_t(kNi) * sizeof(float), s));
                }
                const auto ts = Clock::now();
                ok_over = md::moe_a10_gu_dn_chained_raw(
                    qp.gu, qp.dn, tab256_ptr, 0ULL, up_off, bank.down_off,
                    d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                    kNi, kNFf, kOverM, kOverCount, kNUsed, s, /*use_midbatch=*/true, /*run_fallback=*/true,
                    50000u, /*use_indirect_grid=*/true);
                ck(g::stream_synchronize(s));
                const double dt_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
                sum_ms += dt_ms;
                max_ms = std::max(max_ms, dt_ms);
                verify_sync_zeroed("oversub_256");
                if (rep == 0 || rep == 49) {
                    auto got = d_out.read(size_t(kOverCount) * size_t(kNi));
                    auto st = eval_l2_err(got, ref);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL moe_a10_chained oversub_256 rep=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                    rep, int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
            ++total_checks;
            expect(ok_over, "oversub_256 (40,960 TGs) 50x dispatch failed");
            std::printf("  chained oversub 256x160 (40,960 TGs): 50x avg=%.3f ms, max=%.3f ms, 50/50 sync+fb==0\n",
                        sum_ms / 50.0, max_ms);
        }

        // (8.2) Same-buffer mid_h 40-layer x 5-step = 200 zero-sync consecutive reuse (m in {2, 4, 8}),
        //       proving coh->sg_buf cross-layer determinism with zero L1 stale reads across adjacent groups.
        {
            constexpr int kL200M = 8;
            constexpr int kL200Count = kL200M * kNUsed;  // 64
            struct ReusePattern {
                size_t bi;
                bool use_mb;
                std::vector<int32_t> ids;
                std::vector<float> x_host;
                std::unique_ptr<Buffer> d_x;
                std::unique_ptr<Buffer> d_ids;
            };
            // 4 rotating patterns covering all 4 quant pairs with shifted group sizes (m in {8, 4, 2})
            // so adjacent groups overwrite overlapping mid_h row ranges across consecutive layers.
            const std::vector<int> m_patterns[4] = {
                {8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2},
                {4, 4, 4, 4, 8, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
                {8, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
                {8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2},
            };
            std::vector<ReusePattern> pats(4);
            for (size_t i = 0; i < 4; ++i) {
                pats[i].bi = i;
                pats[i].use_mb = (i >= 2);
                pats[i].ids.reserve(size_t(kL200Count));
                for (size_t gi = 0; gi < m_patterns[i].size(); ++gi) {
                    for (int k = 0; k < m_patterns[i][gi]; ++k) {
                        pats[i].ids.push_back(int32_t((gi * 3u + i) % 64u));
                    }
                }
                expect(int(pats[i].ids.size()) == kL200Count, "40L reuse pattern size mismatch");
                pats[i].x_host = make_unit_rms_x(kL200M, kNi, 99100u + uint32_t(i * 23u));
                pats[i].d_x = std::make_unique<Buffer>(pats[i].x_host);
                pats[i].d_ids = std::make_unique<Buffer>(size_t(kL200Count) * sizeof(int32_t));
                pats[i].d_ids->put(pats[i].ids.data(), size_t(kL200Count) * sizeof(int32_t));
            }
            const auto ref_last = ref_moe_f32(banks[3], pats[3].x_host, pats[3].ids, kNUsed);
            Buffer d_out(size_t(kL200Count) * size_t(kNi) * sizeof(float));

            std::vector<float> step0_out;
            bool ok_200 = true;
            for (int step = 0; step < 5 && ok_200; ++step) {
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(kL200Count) * size_t(kNi) * sizeof(float), s));
                // Enqueue 40 consecutive layers sharing the exact same d_mid & d_grp with ZERO host sync.
                for (int il = 0; il < 40 && ok_200; ++il) {
                    const auto& pat = pats[size_t(il & 3)];
                    const auto& qp = kPairs[pat.bi];
                    const auto& bank = banks[pat.bi];
                    const uint64_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
                    void* xh = p::metal_dense_a10_to_half(pat.d_x->as(), kNi, kL200M, s, false);
                    p::metal_moe_a10_group_sort_desc(pat.d_ids->as<int32_t>(), kL200Count, d_grp.ptr, s,
                                                     chained_ind, kMainSlots);
                    ok_200 = xh && md::moe_a10_gu_dn_chained_raw(
                        qp.gu, qp.dn, bank.table_ptr(), 0ULL, up_off, bank.down_off,
                        d_grp.ptr, xh, d_mid.ptr, d_out.as(),
                        kNi, kNFf, kL200M, kL200Count, kNUsed, s, pat.use_mb,
                        /*run_fallback=*/true, /*max_poll=*/50000u, /*use_indirect_grid=*/true);
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(kL200Count) * size_t(kNi));
                if (step == 0) {
                    auto st = eval_l2_err(got, ref_last);
                    worst_rel = std::max(worst_rel, st.rel_err);
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL moe_a10_chained 40Lx5 step=0: finite=%d max_abs=%g rel_err=%.3e\n",
                                    int(st.finite), st.max_abs, st.rel_err);
                        ++bad;
                    }
                    step0_out = std::move(got);
                } else if (std::memcmp(got.data(), step0_out.data(), step0_out.size() * sizeof(float)) != 0) {
                    std::printf("FAIL moe_a10_chained 40Lx5 step=%d: non-deterministic vs step 0 (L1 stale read?)\n",
                                step);
                    ++bad;
                }
                verify_sync_zeroed("40Lx5");
            }
            ++total_checks;
            expect(ok_200, "40Lx5 same-buffer mid_h reuse failed");
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10_chained parity: %d/%d cases (coh->sg_buf, indirect {n_groups,gu+dn,1}, 4 quant pairs, R=1..16, r8+mb, route_group_desc v2/v3/v4_r1, 4L+40Lx5 reuse, max_poll=1/0 + split-wave fallback, E_uniq=256 oversub 40960 TGs 50x, MTL4 graph), worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_planar_n16_v2_parity_and_icb(g::Stream s) {
    int bad = 0;
    const bool prev_mtl4 = g::metal::mtl4_active();
    struct Guard {
        bool prev_mtl4;
        Guard(bool m) : prev_mtl4(m) {
            p::metal_a10_small_n_set_override(3);
            p::metal_planar_moe_n16_set_override(1);
            p::metal_moe_n16_adaptive_set_override(0);
            p::metal_moe_n16_v2_set_override(1);
        }
        ~Guard() {
            md::set_metal_force_m3_override_for_test(-1);
            p::metal_moe_n16_v2_set_override(-1);
            p::metal_moe_n16_adaptive_set_override(-1);
            p::metal_planar_moe_n16_set_override(-1);
            p::metal_a10_small_n_set_override(-1);
            if (g::metal::mtl4_device_supported()) (void) g::metal::enable_mtl4(prev_mtl4);
        }
    } guard(prev_mtl4);

    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL moe_a10_n16_v2: %s\n", msg);
            ++bad;
        }
    };

    const bool mtl4_on = g::metal::mtl4_device_supported() && g::metal::enable_mtl4(true);
    expect(p::metal_moe_n16_v2_enabled(), "override=1 must enable metal_moe_n16_v2_enabled() on Apple10");
    if (mtl4_on) {
        expect(p::metal_moe_a10_n16_v2_fits(12, 14, 2048, 512, 1, 8, true), "Q4_K/Q6_K M=1 must fit");
        expect(p::metal_moe_a10_n16_v2_fits(13, 13, 2048, 512, 12, 8, true), "Q5_K/Q5_K M=12 must fit");
        expect(!p::metal_moe_a10_n16_v2_fits(14, 14, 2048, 512, 8, 8, true), "Q6_K GU must be rejected");
        expect(!p::metal_moe_a10_n16_v2_fits(12, 12, 2048, 512, 8, 8, true), "Q4_K DN must be rejected");
        expect(!p::metal_moe_a10_n16_v2_fits(12, 14, 2048, 512, 8, 8, false), "planar_moe_n16=false must be rejected");
    }

    uint32_t* const v2_ind = p::metal_moe_a10_v2_ind_ptr(s);
    expect(v2_ind != nullptr, "metal_moe_a10_v2_ind_ptr(s) must succeed");
    expect(md::moe_a10_v2_ind_scratch_bytes() == kExpectedSepIndBytes,
           "sep_ind scratch must be exactly 64 bytes");
    if (!v2_ind) return bad;

    auto verify_sep_ind = [&](const char* tag, const Buffer& d_grp, uint32_t gu_tiles, uint32_t dn_tiles,
                              int count, bool expect_lt_count) {
        HostMmvqIdsGroup got_grp{};
        ck(g::memcpy_sync(&got_grp, d_grp.ptr, sizeof(HostMmvqIdsGroup), g::kDeviceToHost));
        const uint32_t* hv = md::moe_a10_v2_ind_host_view_for_test();
        if (!hv) {
            std::printf("FAIL moe_a10_n16_v2(%s): sep_ind host_view is null\n", tag);
            ++bad;
            return;
        }
        const uint32_t ng = uint32_t(std::max(got_grp.n_groups, 0));
        if (hv[0] != gu_tiles || hv[1] != ng || hv[2] != 1u || hv[3] != 0u ||
            hv[4] != dn_tiles || hv[5] != ng || hv[6] != 1u || hv[7] != 0u) {
            std::printf("FAIL moe_a10_n16_v2(%s): sep_ind=[%u,%u,%u,%u | %u,%u,%u,%u] expected=[%u,%u,1,0 | %u,%u,1,0]\n",
                        tag, hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7],
                        gu_tiles, ng, dn_tiles, ng);
            ++bad;
        }
        if (expect_lt_count && !(ng > 0u && ng < uint32_t(count))) {
            std::printf("FAIL moe_a10_n16_v2(%s): expected 0 < n_groups (%u) < count (%d)\n",
                        tag, ng, count);
            ++bad;
        }
    };

    constexpr int kNi = 2048, kNFf = 512, kNUsed = 8;
    constexpr uint32_t kGuTiles = uint32_t(kNFf / 16);
    constexpr uint32_t kDnTiles = uint32_t(kNi / 16);
    constexpr float kRelTol = 3e-3f;
    Buffer d_grp(k::kMmvqIdsGroupBytes);
    int total_checks = 0;
    float worst_rel_cpu = 0.0f;
    float worst_rel_n16 = 0.0f;

    const struct { const char* name; int gu; int dn; uint32_t seed; } fmts[] = {
        {"Q4_K/Q6_K", 12, 14, 77101u},
        {"Q5_K/Q5_K", 13, 13, 77201u},
    };

    // 1) Parity vs BOTH CPU FP32 ref and moe_a10_n16 GPU ref across m = 1, 2, 3, 4, 6, 8, 12
    //    (both indirect dispatch with group_sort_desc -> sep_ind AND direct fallback use_ind_v2=false).
    for (const auto& fc : fmts) {
        auto bank = ExpertBank::build(fc.gu, fc.dn, kNi, kNFf, 128, 8, fc.seed, /*planar_moe_n16=*/true);
        const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;

        struct RunSpec { const char* tag; int M; std::vector<int32_t> ids; bool expect_lt; bool check_graph; };
        std::vector<RunSpec> runs;
        {
            std::vector<int32_t> solo_ids(8);
            for (int i = 0; i < 8; ++i) solo_ids[size_t(i)] = i * 5 + 1;
            runs.push_back({"solo_m1", 1, std::move(solo_ids), false, true});
        }
        // Forced exact group sizes m in {12, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1} -> sum = 40 (M=5, n_used=8)
        {
            const int sizes[] = {12, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1};
            std::vector<int32_t> fids;
            int eid = 0;
            for (int sz : sizes) {
                for (int c = 0; c < sz; ++c) fids.push_back(eid);
                ++eid;
            }
            runs.push_back({"forced_m_1_2_3_4_6_8_12", 5, std::move(fids), true, true});
        }
        for (int M : {2, 4, 8, 12}) {
            runs.push_back({"zipf", M, gen_routing(64, kNUsed, M, 1.2, fc.seed + uint32_t(M * 37)), M >= 4, M == 8});
        }

        for (const auto& rs : runs) {
            const int rr = rs.M * kNUsed;
            auto x_host = make_unit_rms_x(rs.M, kNi, fc.seed + uint32_t(total_checks * 19 + 5));
            auto ref_cpu = ref_moe_f32(bank, x_host, rs.ids, kNUsed);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_out_n16(size_t(rr) * size_t(kNi) * sizeof(float));
            Buffer d_out_dir(size_t(rr) * size_t(kNi) * sizeof(float));
            Buffer d_out_ind(size_t(rr) * size_t(kNi) * sizeof(float));

            // Reference moe_a10_n16 output (v2 override=0)
            p::metal_moe_n16_v2_set_override(0);
            ck(g::memset_async(d_out_n16.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
            const bool ok_ref = xh &&
                p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                    kNi, kNFf, rs.M, kNUsed, s, true, false) &&
                p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                      d_out_n16.as(), kNFf, kNi, rs.M, kNUsed, s, false, true, false);
            ck(g::stream_synchronize(s));
            p::metal_moe_n16_v2_set_override(1);
            if (!ok_ref) {
                std::printf("FAIL moe_a10_n16_v2 ref_n16 %s %s M=%d\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            auto ref_n16 = d_out_n16.read(size_t(rr) * size_t(kNi));

            // V2 direct fallback (use_ind_v2 = false)
            ck(g::memset_async(d_out_dir.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rs.M, s, false);
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
            const bool ok_dir = xh &&
                p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                    kNi, kNFf, rs.M, kNUsed, s, true, /*use_ind_v2=*/false) &&
                p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                      d_out_dir.as(), kNFf, kNi, rs.M, kNUsed, s, false, true, /*use_ind_v2=*/false);
            ck(g::stream_synchronize(s));
            if (!ok_dir) {
                std::printf("FAIL moe_a10_n16_v2 direct %s %s M=%d\n", fc.name, rs.tag, rs.M);
                ++bad;
                ++total_checks;
                continue;
            }
            auto got_dir = d_out_dir.read(size_t(rr) * size_t(kNi));

            // V2 indirect dispatch (group_sort_desc -> sep_ind -> gu/down with use_ind_v2 = true)
            auto run_ind = [&]() -> bool {
                void* xh_i = p::metal_dense_a10_to_half(d_x.as(), kNi, rs.M, s, false);
                if (!xh_i) return false;
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s,
                                                 v2_ind, 0u, kGuTiles, kDnTiles);
                if (!p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh_i,
                                         kNi, kNFf, rs.M, kNUsed, s, true, /*use_ind_v2=*/true)) {
                    return false;
                }
                return p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                             d_out_ind.as(), kNFf, kNi, rs.M, kNUsed, s, false, true,
                                             /*use_ind_v2=*/true);
            };
            ck(g::memset_async(d_out_ind.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            const uint64_t ind_before = g::metal::indirect_dispatches();
            const bool ok_ind = run_ind();
            ck(g::stream_synchronize(s));
            const uint64_t ind_after = g::metal::indirect_dispatches();
            ++total_checks;
            if (!ok_ind) {
                std::printf("FAIL moe_a10_n16_v2 indirect %s %s M=%d\n", fc.name, rs.tag, rs.M);
                ++bad;
                continue;
            }
            if (mtl4_on && ind_after != ind_before + 2u) {
                std::printf("FAIL moe_a10_n16_v2 indirect count %s %s M=%d: delta=%llu (expected 2)\n",
                            fc.name, rs.tag, rs.M, static_cast<unsigned long long>(ind_after - ind_before));
                ++bad;
            }
            verify_sep_ind(rs.tag, d_grp, kGuTiles, kDnTiles, rr, rs.expect_lt);

            auto got_ind = d_out_ind.read(size_t(rr) * size_t(kNi));
            if (std::memcmp(got_ind.data(), got_dir.data(), got_dir.size() * sizeof(float)) != 0) {
                std::printf("FAIL moe_a10_n16_v2 %s %s M=%d: indirect != direct fallback\n", fc.name, rs.tag, rs.M);
                ++bad;
            }
            auto st_cpu = eval_l2_err(got_ind, ref_cpu);
            auto st_n16 = eval_l2_err(got_ind, ref_n16);
            worst_rel_cpu = std::max(worst_rel_cpu, st_cpu.rel_err);
            worst_rel_n16 = std::max(worst_rel_n16, st_n16.rel_err);
            if (!st_cpu.finite || st_cpu.rel_err >= kRelTol || !st_n16.finite || st_n16.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_n16_v2 %s %s M=%d: cpu_rel=%.3e n16_rel=%.3e (tol=%.1e)\n",
                            fc.name, rs.tag, rs.M, st_cpu.rel_err, st_n16.rel_err, kRelTol);
                ++bad;
                continue;
            }

            // 3x Metal graph capture/replay (MTL4 indirect when mtl4_on)
            if (rs.check_graph) {
                ck(g::begin_capture(s));
                const bool cap_ok = run_ind();
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL moe_a10_n16_v2 graph capture %s %s M=%d\n", fc.name, rs.tag, rs.M);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_out_ind.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got_rep = d_out_ind.read(size_t(rr) * size_t(kNi));
                    if (std::memcmp(got_rep.data(), got_ind.data(), got_ind.size() * sizeof(float)) != 0) {
                        std::printf("FAIL moe_a10_n16_v2 graph replay %s %s M=%d rep=%d: mismatch vs eager\n",
                                    fc.name, rs.tag, rs.M, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // 2) Minimum n_sb == 1 (ni=256, n_ff=256) edge-case parity across m=1,2,3 (SIMT) and m=4,8,12 (NAX mid_sb==0).
    {
        constexpr int kEdgeNi = 256, kEdgeNFf = 256;
        constexpr uint32_t kEdgeTiles = 16u;
        for (const auto& fc : fmts) {
            auto bank = ExpertBank::build(fc.gu, fc.dn, kEdgeNi, kEdgeNFf, 64, 8, fc.seed + 600u, /*planar_moe_n16=*/true);
            const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
            // M=5, n_used=8 -> rr=40 with forced m in {12, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1}
            const int sizes[] = {12, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1};
            std::vector<int32_t> fids;
            int eid = 0;
            for (int sz : sizes) {
                for (int c = 0; c < sz; ++c) fids.push_back(eid);
                ++eid;
            }
            const struct { const char* tag; int M; std::vector<int32_t> ids; bool expect_lt; } edge_runs[] = {
                {"nsb1_solo_m1", 1, {1, 6, 11, 16, 21, 26, 31, 36}, false},
                {"nsb1_m_1_to_12", 5, fids, true},
            };
            for (const auto& rs : edge_runs) {
                const int rr = rs.M * kNUsed;
                auto x_host = make_unit_rms_x(rs.M, kEdgeNi, fc.seed + uint32_t(total_checks * 23 + 11));
                auto ref_cpu = ref_moe_f32(bank, x_host, rs.ids, kNUsed);
                Buffer d_x(x_host);
                Buffer d_ids(size_t(rr) * sizeof(int32_t));
                d_ids.put(rs.ids.data(), size_t(rr) * sizeof(int32_t));
                Buffer d_out(size_t(rr) * size_t(kEdgeNi) * sizeof(float));

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kEdgeNi) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kEdgeNi, rs.M, s, false);
                p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s,
                                                 v2_ind, 0u, kEdgeTiles, kEdgeTiles);
                const bool ok = xh &&
                    p::metal_moe_a10_gu(fc.gu, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                        kEdgeNi, kEdgeNFf, rs.M, kNUsed, s, true, /*use_ind_v2=*/true) &&
                    p::metal_moe_a10_down(fc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                          d_out.as(), kEdgeNFf, kEdgeNi, rs.M, kNUsed, s, false, true,
                                          /*use_ind_v2=*/true);
                ck(g::stream_synchronize(s));
                ++total_checks;
                if (!ok) {
                    std::printf("FAIL moe_a10_n16_v2 %s %s: dispatch returned false\n", fc.name, rs.tag);
                    ++bad;
                    continue;
                }
                verify_sep_ind(rs.tag, d_grp, kEdgeTiles, kEdgeTiles, rr, rs.expect_lt);
                auto got = d_out.read(size_t(rr) * size_t(kEdgeNi));
                auto st = eval_l2_err(got, ref_cpu);
                worst_rel_cpu = std::max(worst_rel_cpu, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol) {
                    std::printf("FAIL moe_a10_n16_v2 %s %s: finite=%d max_abs=%g rel_err=%.3e\n",
                                fc.name, rs.tag, int(st.finite), st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }

    // 3) Fused router_a10_route_group_desc (v2, v4_r1, v3_r8, v3_r16) -> sep_ind -> indirect V2 GU + DN
    //    + 3x MTL4 graph capture/replay on route_v3_r8.
    {
        constexpr int kRouteExp = 64;
        auto bank = ExpertBank::build(12, 14, kNi, kNFf, kRouteExp, 8, 77901u, /*planar_moe_n16=*/true);
        const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
        const struct { const char* tag; int M; bool use_v3; bool expect_lt; bool check_graph; uint32_t seed; } r_cases[] = {
            {"v2_route_v2_R8",     8, false, true,  false, 78101u},
            {"v2_route_v4_r1_R1",  1, true,  false, false, 78201u},
            {"v2_route_v3_r8_R8",  8, true,  true,  true,  78301u},
            {"v2_route_v3_r16_R12",12,true,  true,  false, 78401u},
        };
        for (const auto& rc : r_cases) {
            const int rr = rc.M * kNUsed;
            std::mt19937 rng(rc.seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> h_logits(size_t(rc.M) * size_t(kRouteExp));
            for (int r = 0; r < rc.M; ++r) {
                for (int e = 0; e < kRouteExp; ++e) {
                    const float pop = (e < 16) ? 1.8f : 0.0f;
                    h_logits[size_t(r) * size_t(kRouteExp) + size_t(e)] = pop + nd(rng);
                }
            }
            auto x_host = make_unit_rms_x(rc.M, kNi, rc.seed + 41u);
            Buffer d_logits(h_logits);
            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            Buffer d_wts(size_t(rr) * sizeof(float));
            Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

            auto run_route_v2 = [&]() -> bool {
                void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, rc.M, s, false);
                const bool rg_ok = rc.use_v3
                    ? md::router_a10_route_group_desc_v3_raw(
                          d_logits.as(), kRouteExp, kNUsed, rc.M, 1.0f, 0.0f,
                          d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s, /*force_max_c=*/0,
                          v2_ind, 0u, kGuTiles, kDnTiles)
                    : md::router_a10_route_group_desc_v2_raw(
                          d_logits.as(), kRouteExp, kNUsed, rc.M, 1.0f, 0.0f,
                          d_ids.as<int32_t>(), d_wts.as(), d_grp.ptr, s,
                          v2_ind, 0u, kGuTiles, kDnTiles);
                return rg_ok && xh &&
                    p::metal_moe_a10_gu(12, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                        kNi, kNFf, rc.M, kNUsed, s, true, /*use_ind_v2=*/true) &&
                    p::metal_moe_a10_down(14, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                          d_out.as(), kNFf, kNi, rc.M, kNUsed, s, false, true,
                                          /*use_ind_v2=*/true);
            };

            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
            const bool ok = run_route_v2();
            ck(g::stream_synchronize(s));
            ++total_checks;
            if (!ok) {
                std::printf("FAIL moe_a10_n16_v2 %s: dispatch returned false\n", rc.tag);
                ++bad;
                continue;
            }
            std::vector<int32_t> routed_ids(static_cast<size_t>(rr));
            ck(g::memcpy_sync(routed_ids.data(), d_ids.ptr, size_t(rr) * sizeof(int32_t), g::kDeviceToHost));
            auto ref_cpu = ref_moe_f32(bank, x_host, routed_ids, kNUsed);
            auto eager = d_out.read(size_t(rr) * size_t(kNi));
            auto st = eval_l2_err(eager, ref_cpu);
            worst_rel_cpu = std::max(worst_rel_cpu, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL moe_a10_n16_v2 %s: finite=%d max_abs=%g rel_err=%.3e\n",
                            rc.tag, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
            verify_sep_ind(rc.tag, d_grp, kGuTiles, kDnTiles, rr, rc.expect_lt);

            if (rc.check_graph) {
                ck(g::begin_capture(s));
                const bool cap_ok = run_route_v2();
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL moe_a10_n16_v2 %s graph capture\n", rc.tag);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got_rep = d_out.read(size_t(rr) * size_t(kNi));
                    if (std::memcmp(got_rep.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
                        std::printf("FAIL moe_a10_n16_v2 %s graph replay rep=%d: mismatch vs eager\n", rc.tag, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // 4) Metal 3 ICB capture fallback when use_ind_v2 == true (mtl4_active == false):
    //    try_dispatch_indirect returns kErrorUnsupported -> clean direct V2 fallback,
    //    zero stale gpu::peek_last_error(), and 3x bitwise-identical ICB replay!
    if (g::metal::mtl4_device_supported() && g::metal::enable_mtl4(false)) {
        expect(!p::metal_moe_a10_n16_v2_fits(12, 14, kNi, kNFf, 8, kNUsed, true),
               "metal_moe_a10_n16_v2_fits must be false when mtl4_active()==false");
        auto bank = ExpertBank::build(12, 14, kNi, kNFf, 64, 8, 78901u, /*planar_moe_n16=*/true);
        const size_t up_off = (bank.gu_bytes + 15ULL) & ~15ULL;
        const int M = 8;
        const int rr = M * kNUsed;
        auto ids = gen_routing(64, kNUsed, M, 1.2, 78902u);
        auto x_host = make_unit_rms_x(M, kNi, 78903u);
        auto ref_cpu = ref_moe_f32(bank, x_host, ids, kNUsed);
        Buffer d_x(x_host);
        Buffer d_ids(size_t(rr) * sizeof(int32_t));
        d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
        Buffer d_out(size_t(rr) * size_t(kNi) * sizeof(float));

        auto run_m3_fb = [&]() -> bool {
            void* xh = p::metal_dense_a10_to_half(d_x.as(), kNi, M, s, false);
            if (!xh) return false;
            p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s,
                                             v2_ind, 0u, kGuTiles, kDnTiles);
            return p::metal_moe_a10_gu(12, bank.table_ptr(), up_off, d_grp.ptr, xh,
                                       kNi, kNFf, M, kNUsed, s, true, /*use_ind_v2=*/true) &&
                   p::metal_moe_a10_down(14, bank.table_ptr(), bank.down_off, d_grp.ptr,
                                         d_out.as(), kNFf, kNi, M, kNUsed, s, false, true,
                                         /*use_ind_v2=*/true);
        };

        (void) g::get_last_error();
        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
        ck(g::begin_capture(s));
        const bool cap_ok = run_m3_fb();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        expect(cap_ok, "Metal 3 ICB capture with use_ind_v2=true must cleanly fall back to direct V2");
        expect(g::peek_last_error() == g::kSuccess,
               "Metal 3 ICB indirect->direct fallback must not leave stale gpu::peek_last_error()");
        if (cap_ok) {
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            std::vector<float> first_rep;
            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(kNi) * sizeof(float), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(rr) * size_t(kNi));
                if (rep == 0) {
                    auto st = eval_l2_err(got, ref_cpu);
                    worst_rel_cpu = std::max(worst_rel_cpu, st.rel_err);
                    if (!st.finite || st.rel_err >= kRelTol) {
                        std::printf("FAIL moe_a10_n16_v2 m3_icb_fallback: finite=%d rel_err=%.3e\n",
                                    int(st.finite), st.rel_err);
                        ++bad;
                    }
                    first_rep = std::move(got);
                } else if (std::memcmp(got.data(), first_rep.data(), first_rep.size() * sizeof(float)) != 0) {
                    std::printf("FAIL moe_a10_n16_v2 m3_icb_fallback rep=%d: mismatch vs rep 0\n", rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
        }
        g::graph_destroy(gr);
        ++total_checks;
    }

    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10_n16_v2 parity & graph replay: %d/%d cases (Q4_K/Q6_K + Q5_K/Q5_K, m=1..12, n_sb=1, group_sort+route_group_desc sep_ind, indirect+direct fallback+M3 ICB fallback, 3x graph replay), worst rel_err(cpu=%.3e, n16=%.3e)\n",
                    total_checks, total_checks, worst_rel_cpu, worst_rel_n16);
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    std::printf("moe_a10_parity: is_apple10=%d, optimize=%d, dense_a10=%d, moe_a10=%d, moe_a10_q3=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_moe_a10_enabled()), int(p::metal_moe_a10_q3_enabled()));

    // Always verify synthetic MetalHwTopo hardware-tier whitelist & 3 atomic rollback gates on ALL Macs (M4 & Apple10).
    bad += test_chained_tier_whitelist_policy();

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
        p::metal_moe_n16_adaptive_set_override(1);
        if (p::metal_moe_n16_adaptive_enabled()) {
            std::printf("FAIL non-Apple10: metal_moe_n16_adaptive_enabled() returned true with override(1)\n");
            ++bad;
        }
        p::metal_moe_n16_adaptive_set_override(-1);
        p::metal_moe_n16_v2_set_override(1);
        if (p::metal_moe_n16_v2_enabled() ||
            p::metal_moe_a10_n16_v2_fits(12, 14, 2048, 512, 8, 8, true)) {
            std::printf("FAIL non-Apple10: metal_moe_n16_v2 enabled/fits returned true with override(1)\n");
            ++bad;
        }
        p::metal_moe_n16_v2_set_override(-1);
        if (md::moe_a10_v2_ind_scratch_bytes() != 0u) {
            std::printf("FAIL non-Apple10: v2 sep_ind scratch allocated %zu bytes (expected 0)\n",
                        md::moe_a10_v2_ind_scratch_bytes());
            ++bad;
        }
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
        if (p::metal_moe_a10_gu_dn_chained_enabled() ||
            p::metal_moe_a10_gu_dn_chained_fits(12, 14, 2048, 512, 8, 8, true)) {
            std::printf("FAIL non-Apple10: metal_moe_a10_gu_dn_chained enabled/fits returned true\n");
            ++bad;
        }
        if (md::moe_a10_chained_sync_scratch_bytes() != 0u) {
            std::printf("FAIL non-Apple10: chained sync scratch allocated %zu bytes (expected 0)\n",
                        md::moe_a10_chained_sync_scratch_bytes());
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
        // Verify warm scratch allocates ONLY mid_h (512 KiB), and N16 pipelines are warmed
        // strictly iff metal_planar_moe_n16_enabled() is active (Default-ON on apple10-64g+ under autotune;
        // 0 pipelines when override=0 or on non-apple10-64g+ tiers).
        p::metal_planar_moe_n16_set_override(0);
        p::warm_dense_a10_pipelines();
        p::warm_moe_a10_pipelines();
        if (md::moe_a10_warmed_n16_pipelines_for_test() != 0) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_PLANAR_MOE_N16 override=0 warmed %zu N16 pipelines (expected 0)\n",
                        md::moe_a10_warmed_n16_pipelines_for_test());
            ++bad;
        }
        if (md::moe_a10_chained_sync_scratch_bytes() != 0u) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_PLANAR_MOE_N16 override=0 allocated %zu chained sync bytes (expected 0)\n",
                        md::moe_a10_chained_sync_scratch_bytes());
            ++bad;
        }
        if (md::moe_a10_warmed_n16_v2_pipelines_for_test() != 0u ||
            md::moe_a10_v2_ind_scratch_bytes() != 0u) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_PLANAR_MOE_N16 override=0 warmed %zu v2 pipes / %zu sep_ind bytes (expected 0/0)\n",
                        md::moe_a10_warmed_n16_v2_pipelines_for_test(), md::moe_a10_v2_ind_scratch_bytes());
            ++bad;
        }
        p::metal_planar_moe_n16_set_override(-1);
        const bool expect_n16_warm = p::metal_planar_moe_n16_enabled();
        p::warm_moe_a10_pipelines();
        const size_t warmed_n16 = md::moe_a10_warmed_n16_pipelines_for_test();
        if (warmed_n16 != (expect_n16_warm ? 4u : 0u)) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_PLANAR_MOE_N16=%d warmed %zu N16 pipelines (expected %u)\n",
                        int(expect_n16_warm), warmed_n16, expect_n16_warm ? 4u : 0u);
            ++bad;
        }
        const bool expect_v2_warm = expect_n16_warm && p::metal_moe_n16_v2_enabled();
        if (md::moe_a10_warmed_n16_v2_pipelines_for_test() != (expect_v2_warm ? 4u : 0u)) {
            std::printf("FAIL Apple10 warm: moe_n16_v2=%d warmed %zu v2 pipelines (expected %u)\n",
                        int(expect_v2_warm), md::moe_a10_warmed_n16_v2_pipelines_for_test(),
                        expect_v2_warm ? 4u : 0u);
            ++bad;
        }
        if (md::parse_optional_bool_env("STRATA_METAL_MOE_N16_ADAPTIVE") <= 0 &&
            md::moe_a10_warmed_n16_opt_pipelines_for_test() != 0) {
            std::printf("FAIL Apple10 warm: STRATA_METAL_MOE_N16_ADAPTIVE OFF warmed %zu N16 opt pipelines (expected 0)\n",
                        md::moe_a10_warmed_n16_opt_pipelines_for_test());
            ++bad;
        }
        const bool expect_chained_warm =
            expect_n16_warm &&
            md::moe_a10_chained_tier_allowed(
                md::hw_topo(),
                md::metal_autotune_enabled(),
                md::metal_force_m3_enabled(),
                g::metal::mtl4_active(),
                p::metal_moe_n16_adaptive_flag_on());
        const size_t expected_chained_bytes = expect_chained_warm ? kExpectedChainedSyncBytes : 0u;
        const size_t warmed_chained = md::moe_a10_chained_sync_scratch_bytes();
        if (warmed_chained != expected_chained_bytes) {
            std::printf("FAIL Apple10 warm chained scratch: got %zu bytes (expected %zu, ultra_warm=%d)\n",
                        warmed_chained, expected_chained_bytes, int(expect_chained_warm));
            ++bad;
        }
        const size_t expected_v2_ind_bytes =
            (expect_v2_warm && g::metal::mtl4_active()) ? kExpectedSepIndBytes : 0u;
        const size_t warmed_v2_ind = md::moe_a10_v2_ind_scratch_bytes();
        if (warmed_v2_ind != expected_v2_ind_bytes) {
            std::printf("FAIL Apple10 warm v2 sep_ind scratch: got %zu bytes (expected %zu, v2_warm=%d, mtl4=%d)\n",
                        warmed_v2_ind, expected_v2_ind_bytes, int(expect_v2_warm), int(g::metal::mtl4_active()));
            ++bad;
        }
        const size_t expected_warm_bytes = kExpectedMidBytes + expected_chained_bytes + expected_v2_ind_bytes;
        const size_t warmed_bytes = md::moe_a10_scratch_allocated_bytes();
        if (warmed_bytes != expected_warm_bytes) {
            std::printf("FAIL Apple10 warm scratch: got %zu bytes (expected %zu = 512 KiB mid_h + %zu chained + %zu sep_ind)\n",
                        warmed_bytes, expected_warm_bytes, expected_chained_bytes, expected_v2_ind_bytes);
            ++bad;
        } else {
            std::printf("PASS Apple10 warm scratch: %zu bytes (512 KiB mid_h + %zu chained + %zu sep_ind, ultra_warm=%d, v2_warm=%d)\n",
                        warmed_bytes, warmed_chained, warmed_v2_ind, int(expect_chained_warm), int(expect_v2_warm));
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
            bad += test_apple10_planar_n16_adaptive_parity_and_icb(s);

            const size_t post_chained = md::moe_a10_chained_sync_scratch_bytes();
            if (post_chained != expected_chained_bytes) {
                std::printf("FAIL Apple10 post-run chained scratch: got %zu bytes (expected %zu)\n",
                            post_chained, expected_chained_bytes);
                ++bad;
            }
            const size_t post_v2_ind = md::moe_a10_v2_ind_scratch_bytes();
            if (post_v2_ind != expected_v2_ind_bytes) {
                std::printf("FAIL Apple10 post-run v2 sep_ind scratch: got %zu bytes (expected %zu)\n",
                            post_v2_ind, expected_v2_ind_bytes);
                ++bad;
            }
            const size_t post_bytes = md::moe_a10_scratch_allocated_bytes();
            if (post_bytes != kExpectedMidBytes + expected_chained_bytes + expected_v2_ind_bytes) {
                std::printf("FAIL Apple10 post-run scratch: got %zu bytes (expected %zu)\n",
                            post_bytes, kExpectedMidBytes + expected_chained_bytes + expected_v2_ind_bytes);
                ++bad;
            } else {
                std::printf("PASS Apple10 post-run scratch: %zu bytes (512 KiB mid_h + %zu chained + %zu sep_ind)\n",
                            post_bytes, post_chained, post_v2_ind);
            }
            const bool was_mtl4 = g::metal::mtl4_active();
            const bool mtl4_ok = was_mtl4 || g::metal::enable_mtl4(true);
            bool expect_mtl4_chained_warm = expect_chained_warm;
            if (mtl4_ok) {
                p::warm_moe_a10_pipelines();
                expect_mtl4_chained_warm =
                    expect_n16_warm &&
                    md::moe_a10_chained_tier_allowed(
                        md::hw_topo(),
                        md::metal_autotune_enabled(),
                        md::metal_force_m3_enabled(),
                        g::metal::mtl4_active(),
                        p::metal_moe_n16_adaptive_flag_on());
                const size_t mtl4_expected_chained =
                    expect_mtl4_chained_warm ? kExpectedChainedSyncBytes : 0u;
                const size_t mtl4_warmed_chained = md::moe_a10_chained_sync_scratch_bytes();
                if (mtl4_warmed_chained != mtl4_expected_chained) {
                    std::printf("FAIL Apple10 MTL4 warm chained scratch: got %zu bytes (expected %zu, mtl4_warm=%d)\n",
                                mtl4_warmed_chained, mtl4_expected_chained, int(expect_mtl4_chained_warm));
                    ++bad;
                } else {
                    std::printf("PASS Apple10 MTL4 warm chained scratch: %zu bytes (mtl4_warm=%d)\n",
                                mtl4_warmed_chained, int(expect_mtl4_chained_warm));
                }
                const size_t mtl4_expected_v2_ind = expect_v2_warm ? kExpectedSepIndBytes : 0u;
                const size_t mtl4_warmed_v2_ind = md::moe_a10_v2_ind_scratch_bytes();
                if (mtl4_warmed_v2_ind != mtl4_expected_v2_ind) {
                    std::printf("FAIL Apple10 MTL4 warm v2 sep_ind scratch: got %zu bytes (expected %zu, v2_warm=%d)\n",
                                mtl4_warmed_v2_ind, mtl4_expected_v2_ind, int(expect_v2_warm));
                    ++bad;
                }
                if (!was_mtl4) (void) g::metal::enable_mtl4(false);
            }
            bad += test_apple10_planar_n16_v2_parity_and_icb(s);
            bad += test_apple10_chained_moe_parity(s, expect_mtl4_chained_warm);
            // Low-bit 3-regime (_r1/_r8/_mb) standalone GU -> 4-SG 32-col Down parity across all 8 formats
            {
                struct IqCase { const char* name; int gu; int dn; int ni; int nff; uint32_t seed; };
                const IqCase cases[] = {
                    {"IQ2_XS/IQ2_S",    17, 22, 1024, 512, 61001u},
                    {"IQ2_S/IQ3_XXS",   22, 18, 1024, 512, 61097u},
                    {"IQ2_XXS/IQ3_S",   16, 21, 1024, 512, 61153u},
                    {"Q2_K/Q3_K",       10, 11, 1024, 512, 61211u},
                    {"IQ3_S/IQ3_S",     21, 21, 1024, 512, 61291u},
                    {"IQ4_XS/IQ4_XS",   23, 23, 1024, 512, 61333u},
                    {"IQ2_XS/IQ2_S_t",  17, 22,  768, 512, 61409u},
                };
                constexpr int kNUsed = 8;
                constexpr float kRelTol = 3e-3f;
                p::metal_moe_a10_set_q3_override(1);
                p::metal_a10_small_n_set_override(3);
                p::warm_moe_a10_iq_types({10, 11, 16, 17, 18, 21, 22, 23});
                Buffer d_grp(k::kMmvqIdsGroupBytes);
                Buffer d_mid(kExpectedMidBytes);
                int iq_checks = 0;
                float iq_worst = 0.0f;
                for (const auto& cc : cases) {
                    auto bank = ExpertBank::build(cc.gu, cc.dn, cc.ni, cc.nff, 64, kNUsed, cc.seed);
                    for (int M : {1, 2, 3, 4, 8, 12, 16}) {
                        const int rr = M * kNUsed;
                        auto ids = (M == 1) ? std::vector<int32_t>{0, 3, 6, 9, 12, 15, 18, 21}
                                            : gen_routing(64, kNUsed, M, 1.2, cc.seed + uint32_t(M * 17));
                        auto x_host = make_unit_rms_x(M, cc.ni, cc.seed + uint32_t(M * 29));
                        auto ref = ref_moe_f32(bank, x_host, ids, kNUsed);
                        Buffer d_x(x_host);
                        Buffer d_ids(size_t(rr) * sizeof(int32_t));
                        d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
                        Buffer d_out(size_t(rr) * size_t(cc.ni) * sizeof(float));
                        ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(cc.ni) * sizeof(float), s));
                        void* xh = p::metal_dense_a10_to_half(d_x.as(), cc.ni, M, s, false);
                        p::metal_moe_a10_group_sort_desc(d_ids.as<int32_t>(), rr, d_grp.ptr, s);
                        const bool ok1 = xh && md::moe_a10_gu_direct_raw(
                            cc.gu, bank.table_ptr(), 0ULL, bank.gu_bytes, d_grp.ptr, xh, d_mid.ptr,
                            cc.ni, cc.nff, M, rr, kNUsed, s, false);
                        const bool ok2 = ok1 && md::moe_a10_down_raw(
                            cc.dn, bank.table_ptr(), bank.down_off, d_grp.ptr, d_mid.ptr, d_out.as(),
                            cc.nff, cc.ni, rr, kNUsed, s, false, false);
                        ck(g::stream_synchronize(s));
                        ++iq_checks;
                        if (!ok2) {
                            std::printf("FAIL iq_3regime %s M=%d: dispatch failed\n", cc.name, M);
                            ++bad;
                            continue;
                        }
                        auto got = d_out.read(size_t(rr) * size_t(cc.ni));
                        auto st = eval_l2_err(got, ref);
                        iq_worst = std::max(iq_worst, st.rel_err);
                        if (!st.finite || st.rel_err >= kRelTol) {
                            std::printf("FAIL iq_3regime %s M=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                                        cc.name, M, int(st.finite), st.max_abs, st.rel_err);
                            ++bad;
                        }
                    }
                }
                p::metal_a10_small_n_set_override(-1);
                p::metal_moe_a10_set_q3_override(-1);
                std::printf("%s Apple10 iq 3-regime (_r1/_r8/_mb) parity (%d checks, worst_rel=%.3e)\n",
                            bad == 0 ? "PASS" : "FAIL", iq_checks, iq_worst);
            }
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
