// metal/poly_tests/moe_a10_b64_parity.cpp - Unit parity, Metal ICB Graph capture/replay,
// and pre-faulted DRAM-cold A/B benchmark for Apple10 Metal 4 Unified Batched-64 Routed MoE
// (moe_a10_b64: n in [32, 64], Q4_K / Q5_K / Q6_K / TileQ6K_N8).
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. Apple9): verifies fail-closed gate (enabled=false, 0 scratch bytes),
//    override checks, 10/10 MSL pipeline compilation, and live GPU parity for pure-MSL utilities
//    (group512 incl. all-OOB ng==0, f32_to_f16, combine_f32), then skips Apple10 MPP runtime tests.
//  - On Apple10: verifies Default-OFF 0-byte scratch, policy/bounds, FP32 CPU reference parity across
//    Q4_K/Q6_K (raw & TileQ6K_N8), Q5_K/Q5_K, Q4_K/Q4_K, Q6_K/Q6_K, n_tok in {32,48,64}, add/set,
//    clamp {0,7,NaN,Inf}, OOB & all-OOB (ng==0), all multiplicity branches m in {1, 2..16, 17..32, 33, 64},
//    non-multiple-of-32 Down tails, Metal ICB Graph 3x bitwise-identical replay (M=32, 64), and optional
//    --bench pre-faulted cold UMA pool A/B vs moe_mpp_a10 at M={32,48,64} for alpha={1.25,1.65}.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/moe_a10_b64.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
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
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace q = strata::quant;

namespace {

struct PipelineSpec {
    const char* name;
    uint32_t min_threads;
};

constexpr PipelineSpec kAllPipelines[] = {
    {"poly_a10_moe_b64_gu_q4_K",            256u},
    {"poly_a10_moe_b64_gu_q5_K",            256u},
    {"poly_a10_moe_b64_gu_q6_K",            256u},
    {"poly_a10_moe_b64_dn_q4_K",             64u},
    {"poly_a10_moe_b64_dn_q5_K",             64u},
    {"poly_a10_moe_b64_dn_q6_K",             64u},
    {"poly_a10_moe_b64_dn_n8_q6_K",          64u},
    {"poly_a10_moe_b64_gu_q4_K_m2simt",     256u},
    {"poly_a10_moe_b64_gu_q5_K_m2simt",     256u},
    {"poly_a10_moe_b64_dn_q4_K_m2simt",      64u},
    {"poly_a10_moe_b64_dn_q5_K_m2simt",      64u},
    {"poly_a10_moe_b64_dn_n8_q6_K_m2simt",   64u},
    {"poly_a10_moe_b64_group512",           512u},
    {"poly_a10_moe_b64_f32_to_f16",         256u},
    {"poly_a10_moe_b64_combine_f32",        256u},
};

constexpr size_t kExpectedScratchBytes =
    512ULL * 512ULL * 2ULL + 6400ULL + 64ULL * 4096ULL * 2ULL + 512ULL * 2048ULL * 4ULL;

struct HostGroup512 {
    int32_t n_groups = 0;
    int32_t expert_id[512]{};
    int32_t start[513]{};
    int32_t member[512]{};
};
static_assert(sizeof(HostGroup512) == md::kMoeA10B64Group512Bytes);

int check_compile_all_pipelines() {
    const auto& src = md::moe_a10_b64_source();
    int bad = 0;
    uint32_t min_mt = std::numeric_limits<uint32_t>::max();
    for (const auto& sp : kAllPipelines) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_moe_a10_b64", src.c_str(), sp.name, err);
        if (!pso) {
            std::printf("FAIL compile %s: %s\n", sp.name, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pso);
        min_mt = std::min(min_mt, mt);
        if (mt < sp.min_threads) {
            std::printf("FAIL max_threads %s: got %u < required %u\n", sp.name, mt, sp.min_threads);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu moe_a10_b64.metal pipelines compiled (min maxTotalThreads=%u)\n",
                    std::size(kAllPipelines), std::size(kAllPipelines), min_mt);
    }
    return bad;
}

std::string verify_group512(const HostGroup512& got, const std::vector<int32_t>& ids, int n_expert) {
    const int count = int(ids.size());
    std::vector<int> exp_cnt(static_cast<size_t>(n_expert), 0);
    int valid_cnt = 0;
    for (int i = 0; i < count; ++i) {
        const int e = ids[size_t(i)];
        if (e >= 0 && e < n_expert) {
            ++exp_cnt[size_t(e)];
            ++valid_cnt;
        }
    }
    std::vector<std::pair<int, int>> expected_groups;
    for (int e = 0; e < n_expert; ++e) {
        if (exp_cnt[size_t(e)] > 0) expected_groups.emplace_back(exp_cnt[size_t(e)], e);
    }
    std::sort(expected_groups.begin(), expected_groups.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    if (got.n_groups != int(expected_groups.size())) return "n_groups_mismatch";
    if (got.start[got.n_groups] != valid_cnt) return "total_valid_mismatch";

    std::vector<int> seen(static_cast<size_t>(count), 0);
    int cur_off = 0;
    for (int grp = 0; grp < got.n_groups; ++grp) {
        const int want_m = expected_groups[size_t(grp)].first;
        const int want_e = expected_groups[size_t(grp)].second;
        if (got.expert_id[grp] != want_e) return "expert_id_or_tiebreak_mismatch";
        if (got.start[grp] != cur_off) return "start_offset_mismatch";
        const int s0 = got.start[grp];
        const int s1 = got.start[grp + 1];
        if (s1 - s0 != want_m) return "group_size_mismatch";
        for (int c = s0; c < s1; ++c) {
            const int slot = got.member[c];
            if (slot < 0 || slot >= count) return "slot_oob";
            if (ids[size_t(slot)] != want_e) return "slot_expert_mismatch";
            if (seen[size_t(slot)]++) return "duplicate_slot";
        }
        cur_off = s1;
    }
    for (int i = 0; i < count; ++i) {
        const int e = ids[size_t(i)];
        const int want = (e >= 0 && e < n_expert) ? 1 : 0;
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
    std::vector<int32_t> out(size_t(M) * size_t(n_used));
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

int test_utility_kernels_parity(g::Stream s) {
    int bad = 0;

    struct GrpCase {
        const char* name;
        int n_expert;
        std::vector<int32_t> ids;
    };
    std::vector<GrpCase> gcases;
    {
        std::vector<int32_t> ids(512);
        for (int i = 0; i < 512; ++i) ids[size_t(i)] = 511 - i;
        gcases.push_back({"all_unique_512_reverse", 512, std::move(ids)});
    }
    gcases.push_back({"all_same_512", 256, std::vector<int32_t>(512, 42)});
    {
        std::vector<int32_t> ids(512);
        const int sz[] = {64, 33, 32, 17, 16, 8, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1};
        int pos = 0;
        for (size_t gi = 0; gi < std::size(sz); ++gi) {
            const int eid = int((std::size(sz) - 1 - gi) * 7 + 3);
            for (int r = 0; r < sz[gi] && pos < 512; ++r) ids[size_t(pos++)] = eid;
        }
        int extra_e = 200;
        while (pos < 512) {
            if ((pos % 11) == 0)      ids[size_t(pos++)] = -1;
            else if ((pos % 13) == 0) ids[size_t(pos++)] = 256 + (pos % 17);
            else                      ids[size_t(pos++)] = (extra_e++) % 256;
        }
        gcases.push_back({"mixed_ties_neg_oob_512", 256, std::move(ids)});
    }
    {
        std::vector<int32_t> ids(256);
        for (int i = 0; i < 256; ++i) ids[size_t(i)] = (i & 1) ? -5 : (64 + i);
        gcases.push_back({"all_invalid_ng0", 64, std::move(ids)});
    }
    gcases.push_back({"zipf_m64_a165", 256, gen_routing(256, 8, 64, 1.65, 4242)});

    Buffer d_grp512(md::kMoeA10B64Group512Bytes);
    for (const auto& c : gcases) {
        const int count = int(c.ids.size());
        Buffer d_ids(size_t(count) * sizeof(int32_t));
        d_ids.put(c.ids.data(), size_t(count) * sizeof(int32_t));
        ck(g::memset_async(d_grp512.ptr, 0xFF, md::kMoeA10B64Group512Bytes, s));
        md::moe_a10_b64_group512_raw(d_ids.as<int32_t>(), count, c.n_expert, d_grp512.ptr, s);
        ck(g::stream_synchronize(s));

        HostGroup512 got{};
        ck(g::memcpy_sync(&got, d_grp512.ptr, sizeof(HostGroup512), g::kDeviceToHost));
        const std::string inv = verify_group512(got, c.ids, c.n_expert);
        if (inv != "OK") {
            std::printf("FAIL group512(%s): %s\n", c.name, inv.c_str());
            ++bad;
        }
    }

    // f32_to_f16 parity (finite, extremes clamped to +/-65504, zero, subnormals)
    {
        const int total = 64 * 2048;
        std::vector<float> src(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) {
            if (i % 997 == 0)      src[size_t(i)] = 1e6f;
            else if (i % 991 == 0) src[size_t(i)] = -1e6f;
            else if (i % 503 == 0) src[size_t(i)] = 0.0f;
            else if (i % 499 == 0) src[size_t(i)] = 1e-7f;
            else                   src[size_t(i)] = 3.5f * std::sin(float(i) * 0.13f + 0.7f);
        }
        Buffer d_src(src);
        Buffer d_dst(size_t(total) * sizeof(uint16_t));
        ck(g::memset_async(d_dst.ptr, 0xFF, size_t(total) * sizeof(uint16_t), s));
        md::moe_a10_b64_f32_to_f16_raw(d_src.as(), d_dst.ptr, total, s);
        ck(g::stream_synchronize(s));
        auto got_h = d_dst.read<uint16_t>(size_t(total));
        int f16_mis = 0;
        for (int i = 0; i < total; ++i) {
            const float clamped = std::clamp(src[size_t(i)], -65504.0f, 65504.0f);
            const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
            const float got = ggml_fp16_to_fp32(got_h[size_t(i)]);
            if (!std::isfinite(got) || std::fabs(got - ref) > 1e-3f * (1.0f + std::fabs(ref))) ++f16_mis;
        }
        if (f16_mis > 0) {
            std::printf("FAIL f32_to_f16: %d/%d mismatches\n", f16_mis, total);
            ++bad;
        }
    }

    // combine_f32 parity (add/set, k=4/8, neg & OOB IDs with NaN poison, all-OOB, non-256 tail)
    struct CombCase {
        const char* name;
        int n_tok;
        int no;
        int n_used;
        int n_expert;
        bool add_to_out;
        bool all_oob;
    };
    const CombCase ccases[] = {
        {"m64_no2048_k8_set",     64, 2048, 8, 256, false, false},
        {"m64_no2048_k8_add",     64, 2048, 8, 256, true,  false},
        {"m32_no275_k4_add",      32,  275, 4,  64, true,  false},
        {"m48_no513_k8_set",      48,  513, 8, 128, false, false},
        {"m32_all_oob_set",       32,  256, 8,  64, false, true},
        {"m32_all_oob_add",       32,  256, 8,  64, true,  true},
    };
    for (size_t ci = 0; ci < std::size(ccases); ++ci) {
        const auto& cc = ccases[ci];
        const int count = cc.n_tok * cc.n_used;
        std::mt19937 rng(uint32_t(9000 + ci * 131));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::uniform_real_distribution<float> wdist(0.0f, 0.5f);

        std::vector<int32_t> ids = gen_routing(cc.n_expert, cc.n_used, cc.n_tok, 1.1, uint32_t(9500 + ci));
        std::vector<float> wts(static_cast<size_t>(count));
        std::vector<float> d_out_h(size_t(count) * size_t(cc.no));
        for (int i = 0; i < count; ++i) {
            wts[size_t(i)] = (i % 19 == 0) ? 0.0f : wdist(rng);
            if (cc.all_oob)       ids[size_t(i)] = (i & 1) ? -1 : (cc.n_expert + (i % 5));
            else if (i % 23 == 0) ids[size_t(i)] = -1;
            else if (i % 29 == 0) ids[size_t(i)] = cc.n_expert + (i % 5);
            const bool valid = (ids[size_t(i)] >= 0 && ids[size_t(i)] < cc.n_expert);
            for (int c = 0; c < cc.no; ++c) {
                d_out_h[size_t(i) * size_t(cc.no) + size_t(c)] =
                    valid ? dist(rng) : std::numeric_limits<float>::quiet_NaN();
            }
        }
        std::vector<float> fo_init(size_t(cc.n_tok) * size_t(cc.no));
        for (float& v : fo_init) v = dist(rng);

        std::vector<float> ref(size_t(cc.n_tok) * size_t(cc.no), 0.0f);
        for (int t = 0; t < cc.n_tok; ++t) {
            for (int c = 0; c < cc.no; ++c) {
                double acc = 0.0;
                for (int slot = 0; slot < cc.n_used; ++slot) {
                    const int idx = t * cc.n_used + slot;
                    const int e = ids[size_t(idx)];
                    const float wk = wts[size_t(idx)];
                    if (e >= 0 && e < cc.n_expert && wk != 0.0f) {
                        acc += double(wk) * double(d_out_h[size_t(idx) * size_t(cc.no) + size_t(c)]);
                    }
                }
                const size_t oi = size_t(t) * size_t(cc.no) + size_t(c);
                ref[oi] = float(cc.add_to_out ? (double(fo_init[oi]) + acc) : acc);
            }
        }

        Buffer d_out(d_out_h);
        Buffer d_ids(size_t(count) * sizeof(int32_t));
        d_ids.put(ids.data(), size_t(count) * sizeof(int32_t));
        Buffer d_wts(wts);
        Buffer d_fo(fo_init.size() * sizeof(float));
        if (cc.add_to_out) {
            d_fo.put(fo_init.data(), fo_init.size() * sizeof(float));
        } else {
            ck(g::memset_async(d_fo.ptr, 0xFF, fo_init.size() * sizeof(float), s));
        }
        md::moe_a10_b64_combine_f32_raw(d_out.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(),
                                        cc.n_tok, cc.no, cc.n_used, cc.n_expert, cc.add_to_out, s);
        ck(g::stream_synchronize(s));
        auto got = d_fo.read(fo_init.size());
        int cmis = 0;
        float max_e = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float d = std::fabs(got[i] - ref[i]);
            max_e = std::max(max_e, d);
            if (!std::isfinite(got[i]) || d > 1e-5f * (1.0f + std::fabs(ref[i]))) ++cmis;
        }
        if (cmis > 0) {
            std::printf("FAIL combine_f32(%s): %d mismatches, max_err=%g\n", cc.name, cmis, max_e);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS utility GPU parity: group512 (%zu cases), f32_to_f16, combine_f32 (%zu cases)\n",
                    gcases.size(), std::size(ccases));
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
        for (int c = 0; c < ni; ++c) x[size_t(r) * size_t(ni) + size_t(c)] *= inv_rms;
    }
    return x;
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

struct ExpertBank {
    int gu_type = 0, d_type = 0, n_embd = 0, n_ff = 0, n_exp = 0, n_tpl = 0;
    bool planar_q6_n8 = false;
    size_t gu_bytes = 0, down_off = 0, d_bytes = 0, slot_stride = 0;
    std::vector<std::vector<uint8_t>> host_slots;
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static ExpertBank build(int gu_t, int d_t, int ni, int nf, int n_exp_, int n_tpl_,
                            bool repack_n8, g::Stream s, uint32_t seed) {
        ExpertBank b;
        b.gu_type = gu_t; b.d_type = d_t; b.n_embd = ni; b.n_ff = nf;
        b.n_exp = n_exp_; b.n_tpl = n_tpl_; b.planar_q6_n8 = repack_n8;
        b.gu_bytes = q::row_bytes(gu_t, ni) * size_t(nf);
        b.down_off = 2ULL * b.gu_bytes;
        b.d_bytes = q::row_bytes(d_t, nf) * size_t(ni);
        b.slot_stride = (b.down_off + b.d_bytes + 63ULL) & ~63ULL;

        std::mt19937 rng(seed);
        b.host_slots.resize(size_t(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        for (int t = 0; t < n_tpl_; ++t) {
            auto wg = make_quant_weights(gu_t, ni, nf, rng);
            auto wu = make_quant_weights(gu_t, ni, nf, rng);
            auto wd = make_quant_weights(d_t, nf, ni, rng);
            b.host_slots[size_t(t)].assign(b.down_off + b.d_bytes, 0);
            std::memcpy(b.host_slots[size_t(t)].data(), wg.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.gu_bytes, wu.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.down_off, wd.data(), b.d_bytes);
            ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                              b.host_slots[size_t(t)].data(), b.down_off + b.d_bytes, g::kHostToDevice));
        }
        if (repack_n8) {
            p::repack_q6_k_to_n8_inplace_gpu(
                static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.down_off,
                b.n_ff, b.n_embd, s, b.n_tpl, b.slot_stride);
            ck(g::stream_synchronize(s));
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

struct DownBank {
    int d_type = 0, ni = 0, no = 0, n_exp = 0, n_tpl = 0;
    bool planar_q6_n8 = false;
    size_t d_bytes = 0, slot_stride = 0;
    std::vector<std::vector<uint8_t>> host_slots;
    std::unique_ptr<Buffer> d_slots_blob;
    std::unique_ptr<Buffer> d_table;

    static DownBank build(int d_t, int ni_, int no_, int n_exp_, int n_tpl_,
                          bool repack_n8, g::Stream s, uint32_t seed) {
        DownBank b;
        b.d_type = d_t; b.ni = ni_; b.no = no_; b.n_exp = n_exp_; b.n_tpl = n_tpl_;
        b.planar_q6_n8 = repack_n8;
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
        if (repack_n8) {
            p::repack_q6_k_to_n8_inplace_gpu(b.d_slots_blob->ptr, b.ni, b.no, s, b.n_tpl, b.slot_stride);
            ck(g::stream_synchronize(s));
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

std::vector<float> ref_moe_combined_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                                        const std::vector<int32_t>& ids, const std::vector<float>& wts,
                                        const std::vector<float>& fo_init, int n_tok, int n_used,
                                        float clamp_limit, bool add_to_out) {
    const int count = int(ids.size());
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const auto* d_tr  = ggml_get_type_traits(static_cast<ggml_type>(bank.d_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);
    const size_t d_rb  = q::row_bytes(bank.d_type, bank.n_ff);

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

    const bool do_clamp = (std::isfinite(clamp_limit) && clamp_limit > 0.0f);
    std::vector<float> per_slot(size_t(count) * size_t(bank.n_embd), 0.0f);
    std::vector<float> mid(static_cast<size_t>(bank.n_ff));
    for (int c = 0; c < count; ++c) {
        const int eid = ids[size_t(c)];
        if (eid < 0 || eid >= bank.n_exp) continue;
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
            if (do_clamp) {
                ag = std::min(ag, double(clamp_limit));
                au = std::clamp(au, -double(clamp_limit), double(clamp_limit));
            }
            const double sig = (ag > -80.0) ? (ag / (1.0 + std::exp(-ag))) : 0.0;
            mid[size_t(f)] = std::clamp(float(sig * au), -65504.0f, 65504.0f);
        }
        float* yr = per_slot.data() + size_t(c) * size_t(bank.n_embd);
        for (int o = 0; o < bank.n_embd; ++o) {
            const float* dr = wd_f[size_t(tpl)].data() + size_t(o) * size_t(bank.n_ff);
            double acc = 0.0;
            for (int f = 0; f < bank.n_ff; ++f) acc += double(dr[f]) * double(mid[size_t(f)]);
            yr[o] = float(acc);
        }
    }

    std::vector<float> fo(size_t(n_tok) * size_t(bank.n_embd), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < bank.n_embd; ++c) {
            double acc = 0.0;
            for (int slot = 0; slot < n_used; ++slot) {
                const int idx = t * n_used + slot;
                const int e = ids[size_t(idx)];
                const float wk = wts[size_t(idx)];
                if (e >= 0 && e < bank.n_exp && wk != 0.0f) {
                    acc += double(wk) * double(per_slot[size_t(idx) * size_t(bank.n_embd) + size_t(c)]);
                }
            }
            const size_t oi = size_t(t) * size_t(bank.n_embd) + size_t(c);
            fo[oi] = float(add_to_out ? (double(fo_init[oi]) + acc) : acc);
        }
    }
    return fo;
}

std::vector<float> ref_moe_gu_f32(const ExpertBank& bank, const std::vector<float>& x_f32,
                                  const HostGroup512& grp, int count, int n_used,
                                  float clamp_limit) {
    const auto* gu_tr = ggml_get_type_traits(static_cast<ggml_type>(bank.gu_type));
    const size_t gu_rb = q::row_bytes(bank.gu_type, bank.n_embd);
    std::vector<std::vector<float>> wg_f(size_t(bank.n_tpl),
                                         std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    std::vector<std::vector<float>> wu_f(size_t(bank.n_tpl),
                                         std::vector<float>(size_t(bank.n_ff) * size_t(bank.n_embd)));
    for (int t = 0; t < bank.n_tpl; ++t) {
        const uint8_t* slot = bank.host_slots[size_t(t)].data();
        for (int o = 0; o < bank.n_ff; ++o) {
            gu_tr->to_float(slot + size_t(o) * gu_rb,
                            wg_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
            gu_tr->to_float(slot + bank.gu_bytes + size_t(o) * gu_rb,
                            wu_f[size_t(t)].data() + size_t(o) * size_t(bank.n_embd), bank.n_embd);
        }
    }

    const bool do_clamp = (std::isfinite(clamp_limit) && clamp_limit > 0.0f);
    std::vector<float> out(size_t(count) * size_t(bank.n_ff), 0.0f);
    for (int grp_i = 0; grp_i < grp.n_groups; ++grp_i) {
        const int tpl = grp.expert_id[grp_i] % bank.n_tpl;
        for (int c = grp.start[grp_i]; c < grp.start[grp_i + 1]; ++c) {
            const int tok = grp.member[c] / n_used;
            const float* xr = x_f32.data() + size_t(tok) * size_t(bank.n_embd);
            float* hr = out.data() + size_t(c) * size_t(bank.n_ff);
            for (int f = 0; f < bank.n_ff; ++f) {
                const float* gr = wg_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                const float* ur = wu_f[size_t(tpl)].data() + size_t(f) * size_t(bank.n_embd);
                double ag = 0.0, au = 0.0;
                for (int j = 0; j < bank.n_embd; ++j) {
                    ag += double(gr[j]) * double(xr[j]);
                    au += double(ur[j]) * double(xr[j]);
                }
                if (do_clamp) {
                    ag = std::min(ag, double(clamp_limit));
                    au = std::clamp(au, -double(clamp_limit), double(clamp_limit));
                }
                const double sig = (ag > -80.0) ? (ag / (1.0 + std::exp(-ag))) : 0.0;
                const float clamped = std::clamp(float(sig * au), -65504.0f, 65504.0f);
                hr[f] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
            }
        }
    }
    return out;
}

std::vector<float> ref_moe_dn_f32(const DownBank& bank, const std::vector<float>& mid_f32,
                                  const HostGroup512& grp, int count) {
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

std::vector<int32_t> make_pure_m_ids(int rr, int target_m, int n_exp) {
    std::vector<int32_t> ids(static_cast<size_t>(rr));
    int pos = 0, eid = 0;
    while (pos < rr) {
        const int take = std::min(target_m, rr - pos);
        for (int r = 0; r < take; ++r) ids[size_t(pos++)] = eid % n_exp;
        ++eid;
    }
    return ids;
}

std::vector<int32_t> make_mixed_m_ids(int rr, int n_exp) {
    // Explicitly covers m in {64, 33, 32, 17, 16, 8, 4, 3, 2, 1}.
    std::vector<int32_t> ids(static_cast<size_t>(rr), 0);
    const std::vector<int> sizes = (rr >= 256)
        ? std::vector<int>{64, 33, 32, 17, 16, 8, 4, 3, 2, 2, 1}
        : std::vector<int>{33, 17, 16, 8, 4, 3, 2, 1};
    int pos = 0, eid = 0;
    for (int sz : sizes) {
        if (pos + sz > rr) continue;
        for (int r = 0; r < sz; ++r) ids[size_t(pos++)] = eid % n_exp;
        ++eid;
    }
    while (pos < rr) ids[size_t(pos++)] = (eid++) % n_exp;
    return ids;
}

int test_override_controls(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL override: %s\n", msg);
            ++bad;
        }
    };
    const int env_b64 = md::parse_optional_bool_env("STRATA_METAL_MOE_A10_B64");
    const bool expect_b64 = (env_b64 >= 0) ? (env_b64 != 0) : md::metal_tier_defaults_now().moe_a10_b64;
    p::metal_moe_a10_b64_set_override(-1);
    expect(md::moe_a10_b64_flag_enabled() == expect_b64,
           "default flag must match explicit env or metal_tier_defaults_now().moe_a10_b64");
    if (env_b64 < 0) {
        md::set_metal_autotune_override_for_test(0);
        expect(!md::moe_a10_b64_flag_enabled(), "autotune=0 must roll flag back to OFF");
        expect(!p::metal_moe_a10_b64_enabled(), "autotune=0 must disable enabled()");
        md::set_metal_autotune_override_for_test(-1);
    }

    p::metal_moe_a10_b64_set_override(0);
    expect(!md::moe_a10_b64_flag_enabled(), "override=0 must disable flag");
    expect(!p::metal_moe_a10_b64_enabled(), "override=0 enabled must be false");

    p::metal_moe_a10_b64_set_override(1);
    expect(md::moe_a10_b64_flag_enabled(), "override=1 must enable flag");
    if (!is_a10) {
        expect(!p::metal_moe_a10_b64_enabled(), "non-Apple10 must always fail closed");
    }

    p::metal_moe_a10_b64_set_override(-1);

    // m==2 pure-SIMT opt-in flag policy checks.
    const int env_m2 = md::parse_optional_bool_env("STRATA_METAL_MOE_A10_B64_M2_SIMT");
    const bool expect_m2 = (env_m2 > 0);
    p::metal_moe_a10_b64_m2_simt_set_override(-1);
    expect(md::moe_a10_b64_m2_simt_flag_enabled() == expect_m2,
           "m2_simt default flag must be OFF unless env=1");
    p::metal_moe_a10_b64_m2_simt_set_override(0);
    expect(!md::moe_a10_b64_m2_simt_flag_enabled(), "m2_simt override=0 must disable flag");
    expect(!p::metal_moe_a10_b64_m2_simt_enabled(), "m2_simt override=0 enabled must be false");
    p::metal_moe_a10_b64_m2_simt_set_override(1);
    expect(md::moe_a10_b64_m2_simt_flag_enabled(), "m2_simt override=1 must enable flag");
    p::metal_moe_a10_b64_set_override(0);
    expect(!p::metal_moe_a10_b64_m2_simt_enabled(), "B64=0 must block m2_simt=1");
    p::metal_moe_a10_b64_set_override(1);
    if (!is_a10) {
        expect(!p::metal_moe_a10_b64_m2_simt_enabled(), "non-Apple10 must always fail closed for m2_simt");
    }
    p::metal_moe_a10_b64_m2_simt_set_override(-1);
    p::metal_moe_a10_b64_set_override(-1);

    if (bad == 0) {
        std::printf("PASS moe_a10_b64 override controls (is_apple10=%d)\n", int(is_a10));
    }
    return bad;
}

int test_apple10_policy_and_scratch(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // 1. Default-OFF 0-byte scratch check (before ever enabling).
    p::metal_moe_a10_b64_set_override(0);
    p::metal_dense_a10_set_override(1);
    expect(!p::metal_moe_a10_b64_enabled(), "override=0 must disable b64");
    expect(!p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 64, true), "override=0 fits must be false");
    expect(!p::metal_moe_a10_b64_run(nullptr, 12, 14, 0, 0, 256, 8, 2048, 512, 64,
                                     0.0f, nullptr, nullptr, nullptr, nullptr, s),
           "override=0 run must fail closed");
    p::warm_moe_a10_b64_pipelines();
    expect(md::moe_a10_b64_scratch_allocated_bytes() == 0, "disabled warm must allocate 0 bytes");

    // 2. Fail-closed when dense_a10=0 or optimize=false.
    p::metal_moe_a10_b64_set_override(1);
    p::metal_dense_a10_set_override(0);
    expect(!p::metal_moe_a10_b64_enabled(), "dense_a10=0 must fail closed");
    p::metal_dense_a10_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_moe_a10_b64_enabled(), "optimize=false must fail closed");
    g::metal::set_optimize(true);

    // 3. Enabled bounds & warm scratch sizing.
    expect(p::metal_moe_a10_b64_enabled(), "override=1 on Apple10 must enable");
    expect(p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 32, true), "fits n=32 n8");
    expect(p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 64, true), "fits n=64 n8");
    expect(!p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 31, false), "n=31 must reject");
    expect(!p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 65, false), "n=65 must reject");
    expect(!p::metal_moe_a10_b64_fits(12, 14, 513, 8, 2048, 512, 64, false), "n_exp=513 must reject");
    expect(!p::metal_moe_a10_b64_fits(8, 14, 256, 8, 2048, 512, 64, false), "Q8_0 must reject");
    expect(!p::metal_moe_a10_b64_fits(12, 13, 256, 8, 2048, 512, 64, true), "planar_q6_n8 on Q5_K must reject");

    p::warm_moe_a10_b64_pipelines();
    expect(md::moe_a10_b64_scratch_allocated_bytes() == kExpectedScratchBytes,
           "warm must allocate exact fixed scratch");

    p::metal_moe_a10_b64_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 moe_a10_b64 policy, default-OFF 0B gate, & scratch sizing\n");
    }
    return bad;
}

int test_apple10_batched_parity(g::Stream s) {
    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        bool planar_n8;
    };
    const FmtCase fmts[] = {
        {"Q4_K/Q6_K_raw", 12, 14, false},
        {"Q4_K/Q6_K_n8",  12, 14, true},
        {"Q5_K/Q5_K",     13, 13, false},
        {"Q4_K/Q4_K",     12, 12, false},
        {"Q6_K/Q6_K",     14, 14, false},
    };
    constexpr int kNi = 1024, kNFf = 512, kNExp = 256;
    constexpr float kRelTol = 3e-3f;
    int bad = 0, total_checks = 0;
    float worst_rel = 0.0f;

    p::metal_moe_a10_b64_set_override(1);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, kNi, kNFf, kNExp, 8,
                                      fc.planar_n8, s, uint32_t(5000 + fi * 101));

        struct Case {
            const char* tag;
            int n_tok;
            int n_used;
            float clamp_limit;
            bool add_to_out;
            bool inject_oob;
            std::vector<int32_t> ids;
        };
        std::vector<Case> cases;
        cases.push_back({"m32_zipf_set", 32, 8, 0.0f, false, false, gen_routing(kNExp, 8, 32, 1.25, uint32_t(6000 + fi))});
        cases.push_back({"m48_zipf_add_clamp7", 48, 8, 7.0f, true, true, gen_routing(kNExp, 8, 48, 1.65, uint32_t(6100 + fi))});
        cases.push_back({"m64_zipf_add_nanclamp", 64, 8, std::numeric_limits<float>::quiet_NaN(), true, false,
                         gen_routing(kNExp, 8, 64, 1.65, uint32_t(6200 + fi))});
        cases.push_back({"m64_mixed_all_m_infclamp", 64, 8, std::numeric_limits<float>::infinity(), false, true,
                         make_mixed_m_ids(64 * 8, kNExp)});
        cases.push_back({"m32_pure_m1", 32, 8, 0.0f, false, false, make_pure_m_ids(32 * 8, 1, kNExp)});
        cases.push_back({"m32_pure_m16", 32, 8, 0.0f, true, false, make_pure_m_ids(32 * 8, 16, kNExp)});
        cases.push_back({"m32_pure_m20", 32, 8, 0.0f, false, false, make_pure_m_ids(32 * 8, 20, kNExp)});
        cases.push_back({"m48_pure_m33", 48, 8, 0.0f, false, false, make_pure_m_ids(48 * 8, 33, kNExp)});
        cases.push_back({"m64_single_exp_m64_k1", 64, 1, 7.0f, false, false, std::vector<int32_t>(64, 3)});
        cases.push_back({"m64_groups_m64_k8", 64, 8, 0.0f, true, false, make_pure_m_ids(64 * 8, 64, kNExp)});
        // All-OOB (ng == 0) for both set (must write 0.0f over NaN poison) and add (must preserve fo_init).
        {
            std::vector<int32_t> oob(32 * 8);
            for (int i = 0; i < 32 * 8; ++i) oob[size_t(i)] = (i & 1) ? -1 : (kNExp + (i % 7));
            cases.push_back({"m32_all_oob_set", 32, 8, 0.0f, false, false, oob});
            cases.push_back({"m32_all_oob_add", 32, 8, 0.0f, true,  false, std::move(oob)});
        }

        for (auto& bc : cases) {
            const int rr = bc.n_tok * bc.n_used;
            if (bc.inject_oob) {
                for (int i = 0; i < rr; i += 29) bc.ids[size_t(i)] = -1;
                for (int i = 13; i < rr; i += 43) bc.ids[size_t(i)] = kNExp + (i % 7);
            }
            auto x_host = make_unit_rms_x(bc.n_tok, kNi, uint32_t(6500 + total_checks));
            std::mt19937 wrng(uint32_t(6800 + total_checks));
            std::uniform_real_distribution<float> wdist(0.05f, 0.4f);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::vector<float> wts(static_cast<size_t>(rr));
            for (float& w : wts) w = wdist(wrng);
            std::vector<float> fo_init(size_t(bc.n_tok) * size_t(kNi));
            for (float& v : fo_init) v = fdist(wrng);

            auto ref = ref_moe_combined_f32(bank, x_host, bc.ids, wts, fo_init,
                                            bc.n_tok, bc.n_used, bc.clamp_limit, bc.add_to_out);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(bc.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_wts(wts);
            Buffer d_fo(fo_init.size() * sizeof(float));
            if (bc.add_to_out) {
                d_fo.put(fo_init.data(), fo_init.size() * sizeof(float));
            } else {
                ck(g::memset_async(d_fo.ptr, 0xFF, fo_init.size() * sizeof(float), s));
            }

            const bool ok = p::metal_moe_a10_b64_run(
                bank.table_ptr(), fc.gu_type, fc.d_type, bank.gu_bytes, bank.down_off,
                kNExp, bc.n_used, kNi, kNFf, bc.n_tok, bc.clamp_limit,
                d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                bc.add_to_out, fc.planar_n8);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL batched %s %s: run returned false\n", fc.name, bc.tag);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_fo.read(fo_init.size());
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL batched %s %s: finite=%d max_abs=%g rel_err=%.3e\n",
                            fc.name, bc.tag, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    p::metal_moe_a10_b64_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 b64 batched parity (n=32/48/64, raw+n8, m=1..64, clamp/OOB/ng=0): %d/%d cases, worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_dn_tail_parity(g::Stream s) {
    struct DnFmt { const char* name; int d_type; bool planar_n8; };
    const DnFmt fmts[] = {{"Q6_K_raw", 14, false}, {"Q6_K_n8", 14, true}, {"Q5_K", 13, false}, {"Q4_K", 12, false}};
    constexpr int kNi = 512, kNExp = 128, kNUsed = 8;
    const int tail_nos[] = {272, 275, 288, 304};
    constexpr float kRelTol = 3e-3f;
    int bad = 0, total_checks = 0;
    float worst_rel = 0.0f;

    Buffer d_grp512(md::kMoeA10B64Group512Bytes);
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        for (int no : tail_nos) {
            auto bank = DownBank::build(fc.d_type, kNi, no, kNExp, 4,
                                        fc.planar_n8, s, uint32_t(8000 + fi * 1000 + no));
            const int rr = 128;
            auto ids = make_mixed_m_ids(rr, kNExp);  // covers m=33, 17, 16, 8, 4, 3, 2, 1
            auto mid_f = make_unit_rms_x(rr, kNi, uint32_t(8500 + total_checks));
            Buffer d_mid_f(mid_f);
            Buffer d_mid_h(size_t(rr) * size_t(kNi) * sizeof(uint16_t));
            md::moe_a10_b64_f32_to_f16_raw(d_mid_f.as(), d_mid_h.ptr, rr * kNi, s);

            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
            md::moe_a10_b64_group512_raw(d_ids.as<int32_t>(), rr, kNExp, d_grp512.ptr, s);
            ck(g::stream_synchronize(s));

            HostGroup512 got_grp{};
            ck(g::memcpy_sync(&got_grp, d_grp512.ptr, sizeof(HostGroup512), g::kDeviceToHost));
            auto ref = ref_moe_dn_f32(bank, mid_f, got_grp, rr);

            Buffer d_out(size_t(rr) * size_t(no) * sizeof(float));
            ck(g::memset_async(d_out.ptr, 0xFF, size_t(rr) * size_t(no) * sizeof(float), s));
            const bool ok = md::moe_a10_b64_down_raw(
                fc.d_type, bank.table_ptr(), 0ULL, d_grp512.ptr, d_mid_h.ptr, d_out.as(),
                kNi, no, rr, kNUsed, kNExp, s, fc.planar_n8);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL dn_tail %s no=%d: dispatch returned false\n", fc.name, no);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_out.read(size_t(rr) * size_t(no));
            auto st = eval_l2_err(got, ref);
            worst_rel = std::max(worst_rel, st.rel_err);
            if (!st.finite || st.rel_err >= kRelTol) {
                std::printf("FAIL dn_tail %s no=%d: finite=%d max_abs=%g rel_err=%.3e\n",
                            fc.name, no, int(st.finite), st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 non-multiple-of-32 Down tail parity (raw+n8, m=1..33): %d/%d cases, worst rel_err=%.3e\n",
                    total_checks, total_checks, worst_rel);
    }
    return bad;
}

int test_apple10_q5k_m1_outlier_parity(g::Stream s) {
    // Regression test for Q5_K (FMT==3) m==1 unscaled partial products overflowing half:
    // - GU b64_dot_k45_8lane_h4<3>: sums 4 terms (up to 124*|x|), overflows half at |x|>=529.
    // - Down b64_dn_m1_body<3>: sums 2 terms (up to 62*|x|), overflows half at |x|>=1057.
    constexpr int kGuNi = 1024, kGuNo = 512, kDnNi = 512, kDnNo = 512;
    constexpr int kNExp = 64, kCount = 32, kNUsed = 1;
    constexpr float kRelTol = 1e-2f;

    auto gu_bank = ExpertBank::build(13, 13, kGuNi, kGuNo, kNExp, 4, false, s, 9401);
    auto dn_bank = DownBank::build(13, kDnNi, kDnNo, kNExp, 4, false, s, 9402);

    auto make_m1234_ids = [&]() {
        const int sizes[] = {4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        std::vector<int32_t> ids;
        ids.reserve(size_t(kCount));
        int eid = 0;
        for (int sz : sizes) {
            for (int r = 0; r < sz; ++r) ids.push_back(eid % kNExp);
            ++eid;
        }
        return ids;
    };

    struct RouteCase {
        const char* name;
        std::vector<int32_t> ids;
    };
    const RouteCase routes[] = {
        {"pure_m1",     make_pure_m_ids(kCount, 1, kNExp)},
        {"mixed_m1234", make_m1234_ids()},
    };

    // GU input: 24 outlier rows (+/-1000.0f on 8 matching lanes inside p_{sub} -> +/-124,000 in half
    // while keeping total FP32 dot moderate so SwiGLU outputs stay largely non-saturated) + 8 pure 1e-3f rows.
    std::vector<float> gu_x(size_t(kCount) * size_t(kGuNi), 1e-3f);
    for (int t = 0; t < 24; ++t) {
        const int ib = t & 3;
        const int iq = (t >> 2) & 1;
        const int ir = (t >> 3) & 3;
        const int sub = t & 3;
        const int base = ib * 256 + ((sub >> 1) & 1) * 128 + iq * 64 + (sub & 1) * 32 + ir * 8;
        const size_t ro = size_t(t) * size_t(kGuNi);
        gu_x[ro + size_t(base + 0)] =  1000.0f;
        gu_x[ro + size_t(base + 1)] =  1000.0f;
        gu_x[ro + size_t(base + 4)] =  1000.0f;
        gu_x[ro + size_t(base + 5)] =  1000.0f;
        gu_x[ro + size_t(base + 2)] = -1000.0f;
        gu_x[ro + size_t(base + 3)] = -1000.0f;
        gu_x[ro + size_t(base + 6)] = -1000.0f;
        gu_x[ro + size_t(base + 7)] = -1000.0f;
    }

    // Down input: 16 rows with +/-2000.0f (up to +/-124,000 in half) + 8 rows with +/-1000.0f + 8 pure 1e-3f rows.
    std::vector<float> dn_mid(size_t(kCount) * size_t(kDnNi), 1e-3f);
    for (int c = 0; c < 24; ++c) {
        const int ib = c & 1;
        const int iq = (c >> 1) & 1;
        const int ir = (c >> 2) & 7;
        const int sub = c & 3;
        const int base = ib * 256 + ((sub >> 1) & 1) * 128 + iq * 64 + (sub & 1) * 32 + ir * 4;
        const float mag = ((c % 3) != 2) ? 2000.0f : 1000.0f;
        const size_t ro = size_t(c) * size_t(kDnNi);
        dn_mid[ro + size_t(base + 0)] =  mag;
        dn_mid[ro + size_t(base + 1)] =  mag;
        dn_mid[ro + size_t(base + 2)] = -mag;
        dn_mid[ro + size_t(base + 3)] = -mag;
    }

    Buffer d_grp512(md::kMoeA10B64Group512Bytes);
    Buffer d_gu_x(gu_x);
    Buffer d_gu_xh(size_t(kCount) * size_t(kGuNi) * sizeof(uint16_t));
    Buffer d_gu_out_h(size_t(kCount) * size_t(kGuNo) * sizeof(uint16_t));
    Buffer d_dn_mid_f(dn_mid);
    Buffer d_dn_mid_h(size_t(kCount) * size_t(kDnNi) * sizeof(uint16_t));
    Buffer d_dn_out(size_t(kCount) * size_t(kDnNo) * sizeof(float));

    md::moe_a10_b64_f32_to_f16_raw(d_gu_x.as(), d_gu_xh.ptr, kCount * kGuNi, s);
    md::moe_a10_b64_f32_to_f16_raw(d_dn_mid_f.as(), d_dn_mid_h.ptr, kCount * kDnNi, s);

    int bad = 0, total_checks = 0;
    float worst_rel = 0.0f;
    float min_gu_nonsat_pct = 100.0f;

    for (const auto& rc : routes) {
        Buffer d_ids(size_t(kCount) * sizeof(int32_t));
        d_ids.put(rc.ids.data(), size_t(kCount) * sizeof(int32_t));
        ck(g::memset_async(d_grp512.ptr, 0xFF, md::kMoeA10B64Group512Bytes, s));
        md::moe_a10_b64_group512_raw(d_ids.as<int32_t>(), kCount, kNExp, d_grp512.ptr, s);
        ck(g::stream_synchronize(s));

        HostGroup512 got_grp{};
        ck(g::memcpy_sync(&got_grp, d_grp512.ptr, sizeof(HostGroup512), g::kDeviceToHost));

        // GU Q5_K outlier parity (clamp_limit = 0.0f).
        {
            auto ref = ref_moe_gu_f32(gu_bank, gu_x, got_grp, kCount, kNUsed, 0.0f);
            size_t nonsat = 0;
            for (float v : ref) {
                if (std::fabs(v) > 1e-2f && std::fabs(v) < 60000.0f) ++nonsat;
            }
            const float nonsat_pct = 100.0f * float(nonsat) / float(ref.size());
            min_gu_nonsat_pct = std::min(min_gu_nonsat_pct, nonsat_pct);

            ck(g::memset_async(d_gu_out_h.ptr, 0xFF, size_t(kCount) * size_t(kGuNo) * sizeof(uint16_t), s));
            const bool ok = md::moe_a10_b64_gu_raw(
                13, gu_bank.table_ptr(), 0ULL, gu_bank.gu_bytes,
                d_grp512.ptr, d_gu_xh.ptr, d_gu_out_h.ptr,
                kGuNi, kGuNo, kCount, kCount, kNUsed, 0.0f, kNExp, s);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL q5k_m1_outlier GU %s: dispatch returned false\n", rc.name);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got_h = d_gu_out_h.read<uint16_t>(size_t(kCount) * size_t(kGuNo));
                std::vector<float> got(got_h.size());
                for (size_t i = 0; i < got_h.size(); ++i) got[i] = ggml_fp16_to_fp32(got_h[i]);
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol || nonsat_pct < 10.0f) {
                    std::printf("FAIL q5k_m1_outlier GU %s: finite=%d max_abs=%g rel_err=%.3e nonsat=%.1f%%\n",
                                rc.name, int(st.finite), st.max_abs, st.rel_err, nonsat_pct);
                    ++bad;
                }
            }
        }

        // Down Q5_K outlier parity.
        {
            auto ref = ref_moe_dn_f32(dn_bank, dn_mid, got_grp, kCount);
            float max_ref = 0.0f;
            for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));

            ck(g::memset_async(d_dn_out.ptr, 0xFF, size_t(kCount) * size_t(kDnNo) * sizeof(float), s));
            const bool ok = md::moe_a10_b64_down_raw(
                13, dn_bank.table_ptr(), 0ULL,
                d_grp512.ptr, d_dn_mid_h.ptr, d_dn_out.as(),
                kDnNi, kDnNo, kCount, kNUsed, kNExp, s, false);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL q5k_m1_outlier Down %s: dispatch returned false\n", rc.name);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got = d_dn_out.read(size_t(kCount) * size_t(kDnNo));
                auto st = eval_l2_err(got, ref);
                worst_rel = std::max(worst_rel, st.rel_err);
                if (!st.finite || st.rel_err >= kRelTol || max_ref <= 1e-2f) {
                    std::printf("FAIL q5k_m1_outlier Down %s: finite=%d max_abs=%g rel_err=%.3e max_ref=%g\n",
                                rc.name, int(st.finite), st.max_abs, st.rel_err, max_ref);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 Q5_K m==1 outlier FP32 parity (GU+Down, pure_m1+mixed_m1234): "
                    "%d/%d cases, worst rel_err=%.3e, min gu_nonsat=%.1f%%\n",
                    total_checks, total_checks, worst_rel, min_gu_nonsat_pct);
    }
    return bad;
}

double eval_cos(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 0.0;
        dot += double(got[i]) * double(ref[i]);
        ng += double(got[i]) * double(got[i]);
        nr += double(ref[i]) * double(ref[i]);
    }
    return (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
}

int test_apple10_m2_simt_parity(g::Stream s) {
    int bad = 0, total_checks = 0;
    float worst_rel = 0.0f;
    double min_cos = 1.0;

    p::metal_moe_a10_b64_set_override(1);
    p::metal_moe_a10_b64_m2_simt_set_override(1);
    p::warm_moe_a10_b64_pipelines();
    if (!p::metal_moe_a10_b64_m2_simt_enabled()) {
        std::printf("FAIL m2_simt: enabled() returned false on Apple10\n");
        p::metal_moe_a10_b64_m2_simt_set_override(-1);
        p::metal_moe_a10_b64_set_override(-1);
        return 1;
    }

    auto check_case = [&](const char* label, const std::vector<float>& got, const std::vector<float>& ref,
                          float rel_tol, double min_c, bool require_nz = false) {
        auto st = eval_l2_err(got, ref);
        const double cos = eval_cos(got, ref);
        float max_ref = 0.0f, max_gpu = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_ref = std::max(max_ref, std::fabs(ref[i]));
            if (std::isfinite(got[i])) max_gpu = std::max(max_gpu, std::fabs(got[i]));
        }
        worst_rel = std::max(worst_rel, st.rel_err);
        min_cos = std::min(min_cos, cos);
        const bool nz_ok = !require_nz || (max_ref > 1e-2f && max_gpu > 1e-2f);
        if (!st.finite || st.rel_err >= rel_tol || cos < min_c || !nz_ok) {
            std::printf("FAIL m2_simt %s: finite=%d cos=%.6f max_abs=%g max_ref=%g max_gpu=%g rel_err=%.3e\n",
                        label, int(st.finite), cos, st.max_abs, max_ref, max_gpu, st.rel_err);
            ++bad;
        }
    };

    auto make_mixed_m1234_16_32 = [](int rr, int n_exp) {
        std::vector<int32_t> ids;
        ids.reserve(size_t(rr));
        const int sizes[] = {32, 16, 4, 4, 3, 3, 2, 2, 2, 2};
        int eid = 0;
        for (int sz : sizes) {
            for (int r = 0; r < sz && int(ids.size()) < rr; ++r) ids.push_back(eid % n_exp);
            ++eid;
        }
        bool pair_next = true;
        while (int(ids.size()) < rr) {
            const int take = (pair_next && rr - int(ids.size()) >= 2) ? 2 : 1;
            for (int r = 0; r < take; ++r) ids.push_back(eid % n_exp);
            ++eid;
            pair_next = !pair_next;
        }
        return ids;
    };

    auto make_tail_mixed_ids = [](int rr, int n_exp) {
        std::vector<int32_t> ids;
        ids.reserve(size_t(rr));
        const int sizes[] = {4, 3, 2, 2, 1, 2, 1, 2};
        int eid = 0;
        for (int sz : sizes) {
            for (int r = 0; r < sz && int(ids.size()) < rr; ++r) ids.push_back(eid % n_exp);
            ++eid;
        }
        while (int(ids.size()) < rr) {
            const int take = (rr - int(ids.size()) >= 2) ? 2 : 1;
            for (int r = 0; r < take; ++r) ids.push_back(eid % n_exp);
            ++eid;
        }
        return ids;
    };

    auto make_outlier_1000_x = [](int n_tok, int ni) {
        std::vector<float> x(size_t(n_tok) * size_t(ni), 1e-3f);
        const int n_out = (n_tok * 3) / 4;
        for (int t = 0; t < n_out; ++t) {
            const int nb = ni >> 8;
            const int ib = t % nb;
            const int iq = (t >> 2) & 1;
            const int ir = (t >> 3) & 3;
            const int sub = t & 3;
            const int base = ib * 256 + ((sub >> 1) & 1) * 128 + iq * 64 + (sub & 1) * 32 + ir * 8;
            const size_t ro = size_t(t) * size_t(ni) + size_t(base);
            x[ro + 0] =  1000.0f;
            x[ro + 1] =  1000.0f;
            x[ro + 4] =  1000.0f;
            x[ro + 5] =  1000.0f;
            x[ro + 2] = -1000.0f;
            x[ro + 3] = -1000.0f;
            x[ro + 6] = -1000.0f;
            x[ro + 7] = -1000.0f;
        }
        return x;
    };

    struct FmtCase {
        const char* name;
        int gu_type;
        int d_type;
        bool planar_n8;
    };
    const FmtCase fmts[] = {
        {"Q4_K/Q6_K_n8", 12, 14, true},
        {"Q5_K/Q5_K",    13, 13, false},
        {"Q4_K/Q4_K",    12, 12, false},
    };

    // 1. Batched E2E parity (pure_m2_e256, mixed m=1,2,3,4,16,32) + outlier +/-1000.0f m==2 slice + ICB 3x mutated replay.
    constexpr int kNi = 1024, kNFf = 512, kNExp = 256, kNUsed = 8;
    for (size_t fi = 0; fi < std::size(fmts); ++fi) {
        const auto& fc = fmts[fi];
        auto bank = ExpertBank::build(fc.gu_type, fc.d_type, kNi, kNFf, kNExp, 8,
                                      fc.planar_n8, s, uint32_t(11000 + fi * 131));

        struct BatchedCase {
            const char* tag;
            int n_tok;
            int n_used;
            float clamp_limit;
            bool add_to_out;
            bool outlier_1000;
            std::vector<int32_t> ids;
        };
        std::vector<BatchedCase> cases;
        cases.push_back({"pure_m2_e256", 64, kNUsed, 0.0f, false, false,
                         make_pure_m_ids(64 * kNUsed, 2, kNExp)});
        cases.push_back({"mixed_m1_2_3_4_16_32", 32, kNUsed, 7.0f, true, false,
                         make_mixed_m1234_16_32(32 * kNUsed, kNExp)});
        cases.push_back({"outlier_1000_pure_m2", 64, 1, 0.0f, false, true,
                         make_pure_m_ids(64, 2, 64)});

        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& bc = cases[ci];
            const int rr = bc.n_tok * bc.n_used;
            auto x_host = bc.outlier_1000
                ? make_outlier_1000_x(bc.n_tok, kNi)
                : make_unit_rms_x(bc.n_tok, kNi, uint32_t(11200 + fi * 31 + ci));
            std::mt19937 wrng(uint32_t(11300 + fi * 31 + ci));
            std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::vector<float> wts(static_cast<size_t>(rr));
            for (float& w : wts) w = wdist(wrng);
            std::vector<float> fo_init(size_t(bc.n_tok) * size_t(kNi));
            for (float& v : fo_init) v = fdist(wrng);

            auto ref = ref_moe_combined_f32(bank, x_host, bc.ids, wts, fo_init,
                                            bc.n_tok, bc.n_used, bc.clamp_limit, bc.add_to_out);

            Buffer d_x(x_host);
            Buffer d_ids(size_t(rr) * sizeof(int32_t));
            d_ids.put(bc.ids.data(), size_t(rr) * sizeof(int32_t));
            Buffer d_wts(wts);
            Buffer d_fo(fo_init.size() * sizeof(float));
            if (bc.add_to_out) {
                d_fo.put(fo_init.data(), fo_init.size() * sizeof(float));
            } else {
                ck(g::memset_async(d_fo.ptr, 0xFF, fo_init.size() * sizeof(float), s));
            }

            const bool ok = p::metal_moe_a10_b64_run(
                bank.table_ptr(), fc.gu_type, fc.d_type, bank.gu_bytes, bank.down_off,
                kNExp, bc.n_used, kNi, kNFf, bc.n_tok, bc.clamp_limit,
                d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                bc.add_to_out, fc.planar_n8);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL m2_simt %s %s: run returned false\n", fc.name, bc.tag);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_fo.read(fo_init.size());
            char label[96];
            std::snprintf(label, sizeof(label), "%s %s", fc.name, bc.tag);
            check_case(label, got, ref, bc.outlier_1000 ? 1e-2f : 3e-3f, 0.9999, bc.outlier_1000);
        }

        // ICB Graph 3x mutated replay (M=64, n_used=8, mutating x, ids, and wts on every replay).
        {
            constexpr int kM = 64, kRR = kM * kNUsed;
            auto x0 = make_unit_rms_x(kM, kNi, uint32_t(11500 + fi));
            auto ids0 = make_pure_m_ids(kRR, 2, kNExp);
            std::vector<float> w0(size_t(kRR), 0.125f);

            Buffer d_x(x0);
            Buffer d_ids(size_t(kRR) * sizeof(int32_t));
            d_ids.put(ids0.data(), size_t(kRR) * sizeof(int32_t));
            Buffer d_wts(w0);
            Buffer d_fo(size_t(kM) * size_t(kNi) * sizeof(float));

            auto run_b64 = [&]() -> bool {
                return p::metal_moe_a10_b64_run(
                    bank.table_ptr(), fc.gu_type, fc.d_type, bank.gu_bytes, bank.down_off,
                    kNExp, kNUsed, kNi, kNFf, kM, 0.0f,
                    d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                    /*add_to_out=*/false, fc.planar_n8);
            };

            ck(g::begin_capture(s));
            const bool cap_ok = run_b64();
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            ++total_checks;
            if (!cap_ok) {
                g::graph_destroy(gr);
                std::printf("FAIL m2_simt ICB %s: capture failed\n", fc.name);
                ++bad;
            } else {
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                std::vector<std::vector<int32_t>> rep_ids = {
                    make_pure_m_ids(kRR, 2, kNExp),
                    make_mixed_m1234_16_32(kRR, kNExp),
                    gen_routing(kNExp, kNUsed, kM, 1.65, uint32_t(11600 + fi)),
                };
                std::vector<float> fo_zero(size_t(kM) * size_t(kNi), 0.0f);
                for (int rep = 0; rep < 3; ++rep) {
                    auto xr = make_unit_rms_x(kM, kNi, uint32_t(11700 + fi * 10 + rep));
                    std::mt19937 wrng(uint32_t(11800 + fi * 10 + rep));
                    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
                    std::vector<float> wr(static_cast<size_t>(kRR));
                    for (float& w : wr) w = wdist(wrng);

                    d_x.put(xr.data(), xr.size() * sizeof(float));
                    d_ids.put(rep_ids[size_t(rep)].data(), size_t(kRR) * sizeof(int32_t));
                    d_wts.put(wr.data(), wr.size() * sizeof(float));

                    ck(g::memset_async(d_fo.ptr, 0xFF, size_t(kM) * size_t(kNi) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got_graph = d_fo.read(size_t(kM) * size_t(kNi));

                    ck(g::memset_async(d_fo.ptr, 0xFF, size_t(kM) * size_t(kNi) * sizeof(float), s));
                    const bool e_ok = run_b64();
                    ck(g::stream_synchronize(s));
                    auto got_eager = d_fo.read(size_t(kM) * size_t(kNi));

                    if (!e_ok || std::memcmp(got_graph.data(), got_eager.data(), got_eager.size() * sizeof(float)) != 0) {
                        std::printf("FAIL m2_simt ICB %s rep=%d: mutated replay mismatch vs eager\n", fc.name, rep);
                        ++bad;
                    } else {
                        auto ref = ref_moe_combined_f32(bank, xr, rep_ids[size_t(rep)], wr, fo_zero, kM, kNUsed, 0.0f, false);
                        char label[96];
                        std::snprintf(label, sizeof(label), "%s ICB_rep%d", fc.name, rep);
                        check_case(label, got_graph, ref, 3e-3f, 0.9999);
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // 2. Direct tail no/ni & outlier +/-1000.0f / +/-65504.0h tests for GU & Down m==2 SIMT kernels.
    Buffer d_grp512(md::kMoeA10B64Group512Bytes);
    constexpr int kTailNi = 256, kTailCount = 64, kTailNExp = 64;
    const int gu_tail_types[] = {12, 13};
    auto build_gu_tail_bank = [&](int gu_t, int ni, int no, int n_exp_, int n_tpl_, uint32_t seed) {
        // Gate + Up only so we never pass non-256-aligned no=275 as ni to ggml_quantize_chunk for an unused Down matrix.
        ExpertBank b;
        b.gu_type = gu_t; b.d_type = gu_t; b.n_embd = ni; b.n_ff = no;
        b.n_exp = n_exp_; b.n_tpl = n_tpl_; b.planar_q6_n8 = false;
        b.gu_bytes = q::row_bytes(gu_t, ni) * size_t(no);
        b.down_off = 2ULL * b.gu_bytes;
        b.d_bytes = 0;
        b.slot_stride = (b.down_off + 63ULL) & ~63ULL;

        std::mt19937 rng(seed);
        b.host_slots.resize(static_cast<size_t>(n_tpl_));
        b.d_slots_blob = std::make_unique<Buffer>(b.slot_stride * size_t(n_tpl_));
        for (int t = 0; t < n_tpl_; ++t) {
            auto wg = make_quant_weights(gu_t, ni, no, rng);
            auto wu = make_quant_weights(gu_t, ni, no, rng);
            b.host_slots[size_t(t)].assign(b.down_off, 0);
            std::memcpy(b.host_slots[size_t(t)].data(), wg.data(), b.gu_bytes);
            std::memcpy(b.host_slots[size_t(t)].data() + b.gu_bytes, wu.data(), b.gu_bytes);
            ck(g::memcpy_sync(static_cast<uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(t),
                              b.host_slots[size_t(t)].data(), b.down_off, g::kHostToDevice));
        }
        std::vector<const void*> h_tab(static_cast<size_t>(n_exp_));
        for (int e = 0; e < n_exp_; ++e) {
            h_tab[size_t(e)] = static_cast<const uint8_t*>(b.d_slots_blob->ptr) + b.slot_stride * size_t(e % n_tpl_);
        }
        b.d_table = std::make_unique<Buffer>(size_t(n_exp_) * sizeof(void*));
        b.d_table->put(h_tab.data(), size_t(n_exp_) * sizeof(void*));
        ck(g::metal::register_indirect(b.d_table->ptr, h_tab.data(), static_cast<size_t>(n_exp_)));
        return b;
    };

    for (int gt : gu_tail_types) {
        const char* tname = (gt == 12) ? "Q4_K" : "Q5_K";
        auto bank = build_gu_tail_bank(gt, kTailNi, 275, kTailNExp, 4, uint32_t(12000 + gt));
        std::vector<std::pair<const char*, std::vector<int32_t>>> routes = {
            {"pure_m2", make_pure_m_ids(kTailCount, 2, kTailNExp)},
            {"mixed",   make_tail_mixed_ids(kTailCount, kTailNExp)},
        };
        auto x_tail = make_outlier_1000_x(kTailCount, kTailNi);
        Buffer d_x(x_tail);
        Buffer d_xh(size_t(kTailCount) * size_t(kTailNi) * sizeof(uint16_t));
        Buffer d_mid_h(size_t(kTailCount) * 275ULL * sizeof(uint16_t));
        md::moe_a10_b64_f32_to_f16_raw(d_x.as(), d_xh.ptr, kTailCount * kTailNi, s);

        for (const auto& rc : routes) {
            Buffer d_ids(size_t(kTailCount) * sizeof(int32_t));
            d_ids.put(rc.second.data(), size_t(kTailCount) * sizeof(int32_t));
            ck(g::memset_async(d_grp512.ptr, 0xFF, md::kMoeA10B64Group512Bytes, s));
            md::moe_a10_b64_group512_raw(d_ids.as<int32_t>(), kTailCount, kTailNExp, d_grp512.ptr, s);
            ck(g::stream_synchronize(s));
            HostGroup512 grp{};
            ck(g::memcpy_sync(&grp, d_grp512.ptr, sizeof(HostGroup512), g::kDeviceToHost));
            auto ref = ref_moe_gu_f32(bank, x_tail, grp, kTailCount, 1, 0.0f);

            ck(g::memset_async(d_mid_h.ptr, 0xFF, size_t(kTailCount) * 275ULL * sizeof(uint16_t), s));
            const bool ok = md::moe_a10_b64_gu_raw(
                gt, bank.table_ptr(), 0ULL, bank.gu_bytes, d_grp512.ptr, d_xh.ptr, d_mid_h.ptr,
                kTailNi, 275, kTailCount, kTailCount, 1, 0.0f, kTailNExp, s);
            ++total_checks;
            if (!ok) {
                std::printf("FAIL m2_simt GU_tail %s %s: dispatch returned false\n", tname, rc.first);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got_h = d_mid_h.read<uint16_t>(size_t(kTailCount) * 275ULL);
            std::vector<float> got(got_h.size());
            for (size_t i = 0; i < got_h.size(); ++i) got[i] = ggml_fp16_to_fp32(got_h[i]);
            char label[96];
            std::snprintf(label, sizeof(label), "GU_tail %s no=275 %s", tname, rc.first);
            check_case(label, got, ref, 1e-2f, 0.9999, true);
        }
    }

    struct DnTailFmt { const char* name; int type; bool planar_n8; };
    const DnTailFmt dn_fmts[] = {
        {"Q4_K",    12, false},
        {"Q5_K",    13, false},
        {"Q6_K_n8", 14, true},
    };
    const int dn_tail_nos[] = {275, 281};
    // Direct Down input mixes +/-65504.0f, +/-2000.0f, +/-1000.0f, and 1e-3f rows (all exact in half except 1e-3f).
    std::vector<float> dn_mid(size_t(kTailCount) * size_t(kTailNi), 1e-3f);
    for (int r = 0; r < 48; ++r) {
        const size_t ro = size_t(r) * size_t(kTailNi) + size_t((r & 7) * 32);
        if (r < 16) {
            dn_mid[ro + 0] =  65504.0f;
            dn_mid[ro + 1] =  65504.0f;
            dn_mid[ro + 2] = -65504.0f;
            dn_mid[ro + 3] = -65504.0f;
        } else {
            const float mag = (r < 32) ? 2000.0f : 1000.0f;
            dn_mid[ro + 0] =  mag;
            dn_mid[ro + 1] =  mag;
            dn_mid[ro + 2] = -mag;
            dn_mid[ro + 3] = -mag;
        }
    }
    Buffer d_dn_mid_f(dn_mid);
    Buffer d_dn_mid_h(size_t(kTailCount) * size_t(kTailNi) * sizeof(uint16_t));
    md::moe_a10_b64_f32_to_f16_raw(d_dn_mid_f.as(), d_dn_mid_h.ptr, kTailCount * kTailNi, s);

    for (const auto& df : dn_fmts) {
        for (int no : dn_tail_nos) {
            auto bank = DownBank::build(df.type, kTailNi, no, kTailNExp, 4,
                                        df.planar_n8, s, uint32_t(12500 + df.type * 100 + no));
            std::vector<std::pair<const char*, std::vector<int32_t>>> routes = {
                {"pure_m2", make_pure_m_ids(kTailCount, 2, kTailNExp)},
                {"mixed",   make_tail_mixed_ids(kTailCount, kTailNExp)},
            };
            Buffer d_out(size_t(kTailCount) * size_t(no) * sizeof(float));
            for (const auto& rc : routes) {
                Buffer d_ids(size_t(kTailCount) * sizeof(int32_t));
                d_ids.put(rc.second.data(), size_t(kTailCount) * sizeof(int32_t));
                ck(g::memset_async(d_grp512.ptr, 0xFF, md::kMoeA10B64Group512Bytes, s));
                md::moe_a10_b64_group512_raw(d_ids.as<int32_t>(), kTailCount, kTailNExp, d_grp512.ptr, s);
                ck(g::stream_synchronize(s));
                HostGroup512 grp{};
                ck(g::memcpy_sync(&grp, d_grp512.ptr, sizeof(HostGroup512), g::kDeviceToHost));
                auto ref = ref_moe_dn_f32(bank, dn_mid, grp, kTailCount);

                ck(g::memset_async(d_out.ptr, 0xFF, size_t(kTailCount) * size_t(no) * sizeof(float), s));
                const bool ok = md::moe_a10_b64_down_raw(
                    df.type, bank.table_ptr(), 0ULL, d_grp512.ptr, d_dn_mid_h.ptr, d_out.as(),
                    kTailNi, no, kTailCount, 1, kTailNExp, s, df.planar_n8);
                ++total_checks;
                if (!ok) {
                    std::printf("FAIL m2_simt DN_tail %s no=%d %s: dispatch returned false\n", df.name, no, rc.first);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_out.read(size_t(kTailCount) * size_t(no));
                char label[96];
                std::snprintf(label, sizeof(label), "DN_tail %s no=%d %s", df.name, no, rc.first);
                check_case(label, got, ref, 1e-2f, 0.9999, true);
            }
        }
    }

    p::metal_moe_a10_b64_m2_simt_set_override(-1);
    p::metal_moe_a10_b64_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 m==2 SIMT parity (Q4_K/Q6_K_n8, Q5_K/Q5_K, Q4_K/Q4_K, tails, +/-1000/+/-65504, ICB 3x mutated): "
                    "%d/%d cases, worst rel_err=%.3e, min cos=%.6f\n",
                    total_checks, total_checks, worst_rel, min_cos);
    }
    return bad;
}

int test_apple10_graph_replay(g::Stream s) {
    int bad = 0;
    p::metal_moe_a10_b64_set_override(1);
    p::warm_moe_a10_b64_pipelines();

    constexpr int kNi = 2048, kNFf = 512, kNExp = 256, kNUsed = 8;
    auto bank = ExpertBank::build(12, 14, kNi, kNFf, kNExp, 8, /*repack_n8=*/true, s, 7777);

    for (int M : {32, 64}) {
        const int rr = M * kNUsed;
        auto ids = gen_routing(kNExp, kNUsed, M, 1.65, uint32_t(9000 + M));
        auto x_host = make_unit_rms_x(M, kNi, uint32_t(9100 + M));
        std::mt19937 wrng(uint32_t(9200 + M));
        std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
        std::vector<float> wts(static_cast<size_t>(rr));
        for (float& w : wts) w = wdist(wrng);
        std::vector<float> fo_zero(size_t(M) * size_t(kNi), 0.0f);
        auto ref = ref_moe_combined_f32(bank, x_host, ids, wts, fo_zero, M, kNUsed, 0.0f, false);

        Buffer d_x(x_host);
        Buffer d_ids(size_t(rr) * sizeof(int32_t));
        d_ids.put(ids.data(), size_t(rr) * sizeof(int32_t));
        Buffer d_wts(wts);
        Buffer d_fo(size_t(M) * size_t(kNi) * sizeof(float));

        auto run_b64 = [&]() -> bool {
            return p::metal_moe_a10_b64_run(
                bank.table_ptr(), 12, 14, bank.gu_bytes, bank.down_off,
                kNExp, kNUsed, kNi, kNFf, M, 0.0f,
                d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                /*add_to_out=*/false, /*planar_q6_n8=*/true);
        };

        ck(g::memset_async(d_fo.ptr, 0xFF, size_t(M) * size_t(kNi) * sizeof(float), s));
        if (!run_b64()) {
            std::printf("FAIL ICB M=%d: eager failed\n", M);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto eager = d_fo.read(size_t(M) * size_t(kNi));
        auto st = eval_l2_err(eager, ref);
        if (!st.finite || st.rel_err >= 3e-3f) {
            std::printf("FAIL ICB M=%d eager parity: finite=%d rel_err=%.3e\n", M, int(st.finite), st.rel_err);
            ++bad;
            continue;
        }

        ck(g::begin_capture(s));
        const bool cap_ok = run_b64();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL ICB M=%d: capture failed\n", M);
            ++bad;
            continue;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(d_fo.ptr, 0xFF, size_t(M) * size_t(kNi) * sizeof(float), s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            auto got = d_fo.read(size_t(M) * size_t(kNi));
            if (std::memcmp(got.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
                std::printf("FAIL ICB M=%d rep=%d: output not bitwise identical to eager\n", M, rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    p::metal_moe_a10_b64_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 Metal ICB Graph capture & 3x bitwise-identical replay (M=32, 64)\n");
    }
    return bad;
}

void run_apple10_bench(g::Stream s) {
    struct BenchFmt { const char* label; int gu_type; int d_type; bool planar_n8; };
    const BenchFmt fmts[] = {
        {"Q4_K/Q6_K_n8", 12, 14, true},
        {"Q5_K/Q5_K",    13, 13, false},
    };
    constexpr int kNi = 2048, kNFf = 512, kNExp = 256, kNUsed = 8, kCopies = 16;

    p::metal_moe_a10_b64_set_override(1);
    p::warm_moe_a10_b64_pipelines();

    std::printf("\n=== Apple10 Batched-64 Cold UMA Bench vs moe_mpp_a10 (ni=%d, n_ff=%d, n_exp=%d, n_used=%d) ===\n",
                kNi, kNFf, kNExp, kNUsed);

    for (const auto& f : fmts) {
        const size_t gu_b = q::row_bytes(f.gu_type, kNi) * size_t(kNFf);
        const size_t down_off = 2ULL * gu_b;
        const size_t d_b = q::row_bytes(f.d_type, kNFf) * size_t(kNi);
        const size_t slot_stride = (down_off + d_b + 63ULL) & ~63ULL;
        const size_t pool_bytes = slot_stride * size_t(kNExp);

        std::mt19937 rng(uint32_t(4242 + f.gu_type * 17 + f.d_type));
        auto wg = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wu = make_quant_weights(f.gu_type, kNi, kNFf, rng);
        auto wd = make_quant_weights(f.d_type, kNFf, kNi, rng);
        std::vector<uint8_t> one_slot(down_off + d_b);
        std::memcpy(one_slot.data(), wg.data(), gu_b);
        std::memcpy(one_slot.data() + gu_b, wu.data(), gu_b);
        std::memcpy(one_slot.data() + down_off, wd.data(), d_b);

        Buffer d_pool(pool_bytes);
        std::vector<const void*> h_tab(static_cast<size_t>(kNExp));
        for (size_t e = 0; e < size_t(kNExp); ++e) {
            uint8_t* dst = static_cast<uint8_t*>(d_pool.ptr) + e * slot_stride;
            ck(g::memcpy_sync(dst, one_slot.data(), one_slot.size(), g::kHostToDevice));
            h_tab[e] = dst;
        }
        if (f.planar_n8) {
            p::repack_q6_k_to_n8_inplace_gpu(
                static_cast<uint8_t*>(d_pool.ptr) + down_off,
                kNFf, kNi, s, kNExp, slot_stride);
            ck(g::stream_synchronize(s));
        }
        Buffer d_table(size_t(kNExp) * sizeof(void*));
        d_table.put(h_tab.data(), size_t(kNExp) * sizeof(void*));
        ck(g::metal::register_indirect(d_table.ptr, h_tab.data(), size_t(kNExp)));
        const void* const* table = static_cast<const void* const*>(d_table.ptr);

        auto x_host = make_unit_rms_x(64, kNi, 1234);
        Buffer d_x(x_host);
        Buffer d_xh(64ULL * size_t(kNi) * sizeof(uint16_t));
        md::moe_a10_b64_f32_to_f16_raw(d_x.as(), d_xh.ptr, 64 * kNi, s);
        Buffer d_mid_h(512ULL * size_t(kNFf) * sizeof(uint16_t));
        Buffer d_out(512ULL * size_t(kNi) * sizeof(float));
        Buffer d_fo(64ULL * size_t(kNi) * sizeof(float));
        Buffer d_grp512(md::kMoeA10B64Group512Bytes);
        std::vector<float> h_wts(512, 0.125f);
        Buffer d_wts(h_wts);

        // Mandatory throwaway GPU pre-fault sweep over ALL 256 experts before timing any baseline.
        {
            std::vector<int32_t> all_ids(static_cast<size_t>(kNExp));
            for (int e = 0; e < kNExp; ++e) all_ids[size_t(e)] = e;
            Buffer d_pf_ids(size_t(kNExp) * sizeof(int32_t));
            d_pf_ids.put(all_ids.data(), size_t(kNExp) * sizeof(int32_t));
            for (int sweep = 0; sweep < 2; ++sweep) {
                md::moe_a10_b64_group512_raw(d_pf_ids.as<int32_t>(), kNExp, kNExp, d_grp512.ptr, s);
                md::moe_a10_b64_gu_raw(f.gu_type, table, 0ULL, gu_b, d_grp512.ptr, d_xh.ptr, d_mid_h.ptr,
                                       kNi, kNFf, kNExp / kNUsed, kNExp, kNUsed, 0.0f, kNExp, s);
                md::moe_a10_b64_down_raw(f.d_type, table, down_off, d_grp512.ptr, d_mid_h.ptr, d_out.as(),
                                         kNFf, kNi, kNExp, kNUsed, kNExp, s, f.planar_n8);
            }
            ck(g::stream_synchronize(s));
        }

        std::printf("\nFormat %s (pool=%.1f MiB, 1 expert=%.1f KiB)\n",
                    f.label, double(pool_bytes) / double(1ULL << 20), double(down_off + d_b) / 1024.0);
        std::printf("%3s %5s | %5s %5s | %7s %7s | %6s | %7s %7s %7s | %6s | %8s\n",
                    "M", "alpha", "euniq", "m==1%", "mpp_b1", "mpp_b2", "drift%",
                    "b64_gu", "b64_dn", "b64_tot", "speed", "b64_GB/s");

        auto measure_us = [&](auto&& fn, int reps) -> double {
            for (int w = 0; w < 4; ++w) fn(w);
            ck(g::stream_synchronize(s));
            double best = 1e30;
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

        for (int M : {32, 48, 64}) {
            const int rr = M * kNUsed;
            for (double alpha : {1.25, 1.65}) {
                std::vector<std::unique_ptr<Buffer>> d_ids_rot;
                std::vector<std::unique_ptr<Buffer>> d_grp_rot;
                int sum_uniq = 0, sum_m1 = 0;
                for (int r = 0; r < kCopies; ++r) {
                    auto ids = gen_routing(kNExp, kNUsed, M, alpha, uint32_t(9000 + M * 100 + int(alpha * 100.0) * 13 + r));
                    std::vector<int> cnt(size_t(kNExp), 0);
                    for (int32_t e : ids) ++cnt[size_t(e)];
                    for (int c : cnt) {
                        if (c > 0) {
                            ++sum_uniq;
                            if (c == 1) ++sum_m1;
                        }
                    }
                    auto buf = std::make_unique<Buffer>(size_t(rr) * sizeof(int32_t));
                    buf->put(ids.data(), size_t(rr) * sizeof(int32_t));
                    auto g512 = std::make_unique<Buffer>(md::kMoeA10B64Group512Bytes);
                    md::moe_a10_b64_group512_raw(buf->as<int32_t>(), rr, kNExp, g512->ptr, s);
                    d_ids_rot.push_back(std::move(buf));
                    d_grp_rot.push_back(std::move(g512));
                }
                ck(g::stream_synchronize(s));
                const double avg_uniq = double(sum_uniq) / double(kCopies);
                const double pct_m1 = sum_uniq > 0 ? (100.0 * double(sum_m1) / double(sum_uniq)) : 0.0;
                const double real_bytes = avg_uniq * double(down_off + d_b);
                const int reps = 32;

                // Warm moe_mpp_a10 before base_1.
                md::moe_mpp_a10_run_mode(2, table, f.gu_type, f.d_type, gu_b, down_off,
                                         kNExp, kNUsed, kNi, kNFf, M, 0.0f,
                                         d_x.as(), d_ids_rot[0]->as<int32_t>(), d_wts.as(), d_fo.as(),
                                         s, nullptr, /*add_to_out=*/false, /*unchunked=*/true, f.planar_n8);
                ck(g::stream_synchronize(s));

                auto run_mpp2 = [&](int r) {
                    md::moe_mpp_a10_run_mode(2, table, f.gu_type, f.d_type, gu_b, down_off,
                                             kNExp, kNUsed, kNi, kNFf, M, 0.0f,
                                             d_x.as(), d_ids_rot[size_t(r % kCopies)]->as<int32_t>(),
                                             d_wts.as(), d_fo.as(), s, nullptr,
                                             /*add_to_out=*/false, /*unchunked=*/true, f.planar_n8);
                };
                auto run_b64_gu = [&](int r) {
                    md::moe_a10_b64_gu_raw(f.gu_type, table, 0ULL, gu_b, d_grp_rot[size_t(r % kCopies)]->ptr,
                                           d_xh.ptr, d_mid_h.ptr, kNi, kNFf, M, rr, kNUsed, 0.0f, kNExp, s);
                };
                auto run_b64_dn = [&](int r) {
                    md::moe_a10_b64_down_raw(f.d_type, table, down_off, d_grp_rot[size_t(r % kCopies)]->ptr,
                                             d_mid_h.ptr, d_out.as(), kNFf, kNi, rr, kNUsed, kNExp, s, f.planar_n8);
                };
                auto run_b64_tot = [&](int r) {
                    p::metal_moe_a10_b64_run(
                        table, f.gu_type, f.d_type, gu_b, down_off,
                        kNExp, kNUsed, kNi, kNFf, M, 0.0f,
                        d_x.as(), d_ids_rot[size_t(r % kCopies)]->as<int32_t>(),
                        d_wts.as(), d_fo.as(), s, /*add_to_out=*/false, f.planar_n8);
                };

                // Strict A-B-A timing order: base_1 -> b64 -> base_2
                const double b1_us  = measure_us(run_mpp2, reps);
                const double gu_us  = measure_us(run_b64_gu, reps);
                const double dn_us  = measure_us(run_b64_dn, reps);
                const double tot_us = measure_us(run_b64_tot, reps);
                const double b2_us  = measure_us(run_mpp2, reps);
                const double drift_pct = (b2_us - b1_us) / b1_us * 100.0;
                const double base_mid = 0.5 * (b1_us + b2_us);

                std::printf("%3d %5.2f | %5.1f %4.1f%% | %7.1f %7.1f | %+5.2f%% | %7.1f %7.1f %7.1f | %5.2fx | %8.1f\n",
                            M, alpha, avg_uniq, pct_m1, b1_us, b2_us, drift_pct,
                            gu_us, dn_us, tot_us, base_mid / tot_us, real_bytes / tot_us / 1e3);
            }
        }
    }

    p::metal_moe_a10_b64_set_override(-1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    std::printf("moe_a10_b64_parity: is_apple10=%d, optimize=%d, dense_a10=%d, moe_a10=%d, moe_a10_b64_flag=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                int(p::metal_moe_a10_enabled()), int(md::moe_a10_b64_flag_enabled()));

    if (!is_a10) {
        if (p::metal_moe_a10_b64_enabled()) {
            std::printf("FAIL non-Apple10: b64 reported enabled\n");
            ++bad;
        }
        bad += test_override_controls(/*is_a10=*/false);
        p::warm_moe_a10_b64_pipelines();
        if (md::moe_a10_b64_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm allocated %zu bytes (expected 0)\n",
                        md::moe_a10_b64_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_moe_a10_b64_fits(12, 14, 256, 8, 2048, 512, 64) ||
            p::metal_moe_a10_b64_run(nullptr, 12, 14, 0, 0, 256, 8, 2048, 512, 64,
                                     0.0f, nullptr, nullptr, nullptr, nullptr, s)) {
            std::printf("FAIL non-Apple10: entry point did not fail closed\n");
            ++bad;
        }
        bad += check_compile_all_pipelines();
        bad += test_utility_kernels_parity(s);
        if (md::moe_a10_b64_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: final scratch %zu bytes (expected 0)\n",
                        md::moe_a10_b64_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS non-Apple10 gate: disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else {
        bad += test_override_controls(/*is_a10=*/true);
        bad += test_apple10_policy_and_scratch(s);
        bad += check_compile_all_pipelines();
        bad += test_utility_kernels_parity(s);
        p::metal_dense_a10_set_override(1);
        p::warm_dense_a10_pipelines();
        p::warm_moe_a10_pipelines();
        bad += test_apple10_batched_parity(s);
        bad += test_apple10_dn_tail_parity(s);
        bad += test_apple10_q5k_m1_outlier_parity(s);
        bad += test_apple10_m2_simt_parity(s);
        bad += test_apple10_graph_replay(s);
        if (do_bench) run_apple10_bench(s);
        p::metal_dense_a10_set_override(-1);
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("moe_a10_b64_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
