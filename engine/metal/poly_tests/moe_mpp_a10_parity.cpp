// metal/poly_tests/moe_mpp_a10_parity.cpp - Unit parity, gate/zero-VRAM checks,
// pipeline compile/occupancy checks, and A/B microbenchmarks (--bench / --bench-q3) for
// Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2 (STRATA_METAL_PREFILL_A10_MOE,
// opt-in STRATA_METAL_PREFILL_A10_MOE_Q3).
#include "test_utils.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/moe_mpp_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cctype>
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

constexpr int kT_Q8_0    = 8;
constexpr int kT_Q2_K    = 10;
constexpr int kT_Q3_K    = 11;
constexpr int kT_Q4_K    = 12;
constexpr int kT_Q5_K    = 13;
constexpr int kT_Q6_K    = 14;
constexpr int kT_IQ2_XXS = 16;
constexpr int kT_IQ2_XS  = 17;
constexpr int kT_IQ3_XXS = 18;
constexpr int kT_IQ3_S   = 21;
constexpr int kT_IQ2_S   = 22;
constexpr int kT_IQ4_XS  = 23;

uint64_t splitmix64(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_vec(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

const char* type_name(int t) {
    switch (t) {
    case kT_Q8_0:    return "q8_0";
    case kT_Q2_K:    return "q2_K";
    case kT_Q3_K:    return "q3_K";
    case kT_Q4_K:    return "q4_K";
    case kT_Q5_K:    return "q5_K";
    case kT_Q6_K:    return "q6_K";
    case kT_IQ2_XXS: return "iq2_xxs";
    case kT_IQ2_XS:  return "iq2_xs";
    case kT_IQ3_XXS: return "iq3_xxs";
    case kT_IQ3_S:   return "iq3_s";
    case kT_IQ2_S:   return "iq2_s";
    case kT_IQ4_XS:  return "iq4_xs";
    default: return "?";
    }
}

struct QuantMat {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
    size_t row_bytes = 0;
};

QuantMat make_quant_mat(int type, int rows, int cols, uint64_t seed, float scale = 0.30f) {
    QuantMat out;
    out.row_bytes = q::row_bytes(type, cols);
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    auto src = rand_vec(size_t(rows) * size_t(cols), scale, seed);
    std::vector<float> imp(size_t(cols), 1.0f);
    out.raw.resize(size_t(rows) * out.row_bytes);
    ggml_quantize_chunk(gt, src.data(), out.raw.data(), 0, rows, cols, imp.data());
    out.fp32.resize(src.size());
    ggml_get_type_traits(gt)->to_float(out.raw.data(), out.fp32.data(), int64_t(out.fp32.size()));
    return out;
}

struct AccMetrics {
    double cos = 1.0;
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    int non_finite = 0;
};

AccMetrics measure_accuracy(const std::vector<float>& got, const std::vector<float>& ref) {
    AccMetrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = got[i], b = ref[i];
        if (!std::isfinite(a)) {
            ++m.non_finite;
            continue;
        }
        const double da = double(a), db = double(b);
        dot += da * db;
        ng += da * da;
        nr += db * db;
        const double d = da - db;
        diff2 += d * d;
        m.max_abs = std::max(m.max_abs, std::abs(a - b));
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    m.cos = (denom > 0.0) ? (dot / denom) : (diff2 == 0.0 ? 1.0 : 0.0);
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    return m;
}

int check_metrics(const AccMetrics& m, const char* label, double min_cos, double max_rel_l2) {
    const bool ok = (m.non_finite == 0) && (m.cos >= min_cos) && (m.rel_l2 <= max_rel_l2);
    std::printf("%s %s: cos=%.6f rel_l2=%.5f max_abs=%.5f non_finite=%d\n",
                ok ? "PASS" : "FAIL", label, m.cos, m.rel_l2, m.max_abs, m.non_finite);
    return ok ? 0 : 1;
}

// Zipf-skewed routing covering empty experts (0), tiny (1..15), medium (16..63), 64, dual-acc (65..128), and hot (>128).
void make_zipf_routing(int n, int n_exp, int n_used, uint64_t seed,
                       std::vector<int32_t>& ids, std::vector<float>& wts,
                       bool include_invalid = false) {
    ids.assign(size_t(n) * size_t(n_used), 0);
    wts.assign(size_t(n) * size_t(n_used), 0.0f);
    // Build Zipf CDF over active subset (leaving ~20% experts strictly empty when n_exp >= 16).
    const int n_active = std::max(n_used, n_exp - std::max(1, n_exp / 5));
    std::vector<double> cdf(size_t(n_active), 0.0);
    double sum = 0.0;
    for (int i = 0; i < n_active; ++i) {
        sum += 1.0 / std::pow(double(i + 1), 1.05);
        cdf[size_t(i)] = sum;
    }
    for (double& c : cdf) c /= sum;

    // Permute expert indices so hot experts are scattered across expert IDs (not just 0..7).
    std::vector<int> perm(static_cast<size_t>(n_exp));
    for (int i = 0; i < n_exp; ++i) perm[size_t(i)] = (i * 37 + 5) % n_exp;

    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        std::vector<int> picked;
        picked.reserve(size_t(n_used));
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            int e = 0;
            // Ensure expert perm[0] gets >128 rows whenever n >= 256 (deterministic hot expert).
            if (k == 0 && n >= 256 && (t % 3 != 0)) {
                e = perm[0];
            } else if (k == 1 && n >= 128 && (t % 2 == 0)) {
                e = perm[1];  // ~64..1024 rows
            } else {
                for (int tries = 0; tries < 16; ++tries) {
                    const double u = double((splitmix64(st) >> 11) & 0x1FFFFFFFFFFFFFULL) * (1.0 / 9007199254740992.0);
                    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                    const int rank = std::min(n_active - 1, int(it - cdf.begin()));
                    e = perm[size_t(rank)];
                    if (std::find(picked.begin(), picked.end(), e) == picked.end()) break;
                }
            }
            picked.push_back(e);
            const float w = 0.05f + 0.30f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            ids[size_t(t) * size_t(n_used) + size_t(k)] = e;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        if (include_invalid && (t == n - 1)) {
            ids[size_t(t) * size_t(n_used) + size_t(n_used - 1)] = -1;
        }
    }
}

struct ExpertPool {
    int gu_type = kT_Q4_K;
    int d_type = kT_Q6_K;
    bool planar_q6_n8 = false;
    bool planar_moe_n16 = false;
    int n_exp = 256;
    int n_embd = 2048;
    int n_ff = 512;
    size_t gu_bytes = 0;
    size_t d_bytes = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t expert_bytes = 0;
    int n_distinct = 16;
    std::vector<QuantMat> g_mats, u_mats, d_mats;
    std::vector<std::unique_ptr<Buffer>> distinct_bufs;
    std::vector<const void*> h_table;
    std::unique_ptr<Buffer> d_table;

    void init(int gu_t, int d_t, int ne, int embd, int ff, int distinct, uint64_t seed,
              bool use_planar_q6_n8 = false, bool use_planar_moe_n16 = false) {
        gu_type = gu_t;
        d_type = d_t;
        planar_q6_n8 = use_planar_q6_n8;
        planar_moe_n16 = use_planar_moe_n16;
        n_exp = ne;
        n_embd = embd;
        n_ff = ff;
        n_distinct = std::min(distinct, ne);
        gu_bytes = q::row_bytes(gu_type, n_embd) * size_t(n_ff);
        d_bytes = q::row_bytes(d_type, n_ff) * size_t(n_embd);
        up_off = planar_moe_n16 ? ((gu_bytes + 15ULL) & ~15ULL) : gu_bytes;
        down_off = (planar_q6_n8 || planar_moe_n16) ? ((up_off + gu_bytes + 15ULL) & ~15ULL) : (2ULL * gu_bytes);
        expert_bytes = down_off + d_bytes;

        g_mats.resize(size_t(n_distinct));
        u_mats.resize(size_t(n_distinct));
        d_mats.resize(size_t(n_distinct));
        distinct_bufs.clear();
        distinct_bufs.reserve(size_t(n_distinct));
        std::vector<uint8_t> blob(expert_bytes, 0);
        auto repack_n16_one = [](int t, const void* src, void* dst, int ni, int no) {
            if (t == kT_Q4_K)      p::repack_q4_k_to_n16_cpu(src, dst, ni, no);
            else if (t == kT_Q5_K) p::repack_q5_k_to_n16_cpu(src, dst, ni, no);
            else                   p::repack_q6_k_to_n16_cpu(src, dst, ni, no);
        };
        for (int i = 0; i < n_distinct; ++i) {
            g_mats[size_t(i)] = make_quant_mat(gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 1ULL, 0.25f);
            u_mats[size_t(i)] = make_quant_mat(gu_type, n_ff, n_embd, seed + uint64_t(i) * 97ULL + 2ULL, 0.25f);
            d_mats[size_t(i)] = make_quant_mat(d_type, n_embd, n_ff, seed + uint64_t(i) * 97ULL + 3ULL, 0.25f);
            if (planar_moe_n16) {
                repack_n16_one(gu_type, g_mats[size_t(i)].raw.data(), blob.data(), n_embd, n_ff);
                repack_n16_one(gu_type, u_mats[size_t(i)].raw.data(), blob.data() + up_off, n_embd, n_ff);
                repack_n16_one(d_type,  d_mats[size_t(i)].raw.data(), blob.data() + down_off, n_ff, n_embd);
            } else {
                std::memcpy(blob.data(), g_mats[size_t(i)].raw.data(), gu_bytes);
                std::memcpy(blob.data() + up_off, u_mats[size_t(i)].raw.data(), gu_bytes);
                if (planar_q6_n8) {
                    p::repack_q6_k_to_n8_cpu(d_mats[size_t(i)].raw.data(), blob.data() + down_off, n_ff, n_embd);
                } else {
                    std::memcpy(blob.data() + down_off, d_mats[size_t(i)].raw.data(), d_bytes);
                }
            }
            distinct_bufs.push_back(std::make_unique<Buffer>(expert_bytes));
            distinct_bufs.back()->put(blob.data(), expert_bytes);
        }

        h_table.resize(size_t(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            h_table[size_t(e)] = distinct_bufs[size_t(e % n_distinct)]->ptr;
        }
        d_table = std::make_unique<Buffer>(size_t(n_exp) * sizeof(void*));
        d_table->put(h_table.data(), size_t(n_exp) * sizeof(void*));
        ck(g::metal::register_indirect(d_table->ptr, h_table.data(), h_table.size()));
    }

    int slot_for(int e) const { return e % n_distinct; }

    // Exact FP32 CPU reference on sampled tokens (exact FP16 rounding on x and hs).
    std::vector<float> cpu_ref_tokens(const std::vector<float>& xn, const std::vector<int32_t>& ids,
                                      const std::vector<float>& wts, const std::vector<float>& fo_init,
                                      int n_used, float clamp_limit, bool add_to_out,
                                      const std::vector<int>& tok_list) const {
        const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
        std::vector<float> out(tok_list.size() * size_t(n_embd), 0.0f);
        std::vector<float> xh(static_cast<size_t>(n_embd));
        std::vector<float> hs(static_cast<size_t>(n_ff));
        for (size_t ti = 0; ti < tok_list.size(); ++ti) {
            const int t = tok_list[ti];
            for (int d = 0; d < n_embd; ++d) {
                const float v = std::clamp(xn[size_t(t) * size_t(n_embd) + size_t(d)], -65504.0f, 65504.0f);
                xh[size_t(d)] = float(_Float16(v));
            }
            std::vector<double> acc(size_t(n_embd), 0.0);
            for (int k = 0; k < n_used; ++k) {
                const int e = ids[size_t(t) * size_t(n_used) + size_t(k)];
                const float w = wts[size_t(t) * size_t(n_used) + size_t(k)];
                if (e < 0 || e >= n_exp || w == 0.0f || !std::isfinite(w)) continue;
                const int s = slot_for(e);
                const auto& wg = g_mats[size_t(s)].fp32;
                const auto& wu = u_mats[size_t(s)].fp32;
                const auto& wd = d_mats[size_t(s)].fp32;
                for (int f = 0; f < n_ff; ++f) {
                    double dg = 0.0, du = 0.0;
                    const float* rg = wg.data() + size_t(f) * size_t(n_embd);
                    const float* ru = wu.data() + size_t(f) * size_t(n_embd);
                    for (int d = 0; d < n_embd; ++d) {
                        const double xd = double(xh[size_t(d)]);
                        dg += double(rg[d]) * xd;
                        du += double(ru[d]) * xd;
                    }
                    float g_v = float(dg), u_v = float(du);
                    if (do_clamp) {
                        g_v = std::min(g_v, clamp_limit);
                        u_v = std::clamp(u_v, -clamp_limit, clamp_limit);
                    }
                    const float sw = (g_v / (1.0f + std::exp(-g_v))) * u_v;
                    hs[size_t(f)] = float(_Float16(std::clamp(sw, -65504.0f, 65504.0f)));
                }
                for (int d = 0; d < n_embd; ++d) {
                    double dd = 0.0;
                    const float* rd = wd.data() + size_t(d) * size_t(n_ff);
                    for (int f = 0; f < n_ff; ++f) dd += double(rd[f]) * double(hs[size_t(f)]);
                    const float y_h = float(_Float16(std::clamp(float(dd), -65504.0f, 65504.0f)));
                    acc[size_t(d)] += double(w) * double(y_h);
                }
            }
            for (int d = 0; d < n_embd; ++d) {
                const float base = add_to_out ? fo_init[size_t(t) * size_t(n_embd) + size_t(d)] : 0.0f;
                out[ti * size_t(n_embd) + size_t(d)] = base + float(acc[size_t(d)]);
            }
        }
        return out;
    }
};

int test_resolve_slc4_chunk_limits() {
    int bad = 0;
    auto check_eq = [&](const md::MetalHwTopo& topo, bool autotune,
                        const char* ec_raw, const char* dk_raw,
                        int want_ec, int want_dk, const char* label) {
        const md::Slc4ChunkLimits got = md::resolve_slc4_chunk_limits(topo, autotune, ec_raw, dk_raw);
        if (got.max_ec_gu != want_ec || got.want_dn_k != want_dk) {
            std::printf("FAIL resolve_slc4_chunk_limits [%s]: ec=%s dk=%s at=%d -> {%d,%d}, want {%d,%d}\n",
                        label, ec_raw ? ec_raw : "(null)", dk_raw ? dk_raw : "(null)",
                        int(autotune), got.max_ec_gu, got.want_dn_k, want_ec, want_dk);
            ++bad;
        }
    };
    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const md::MetalHwTopo pro_16c_64g   = make_topo(true, 17, 16, 64);
    const md::MetalHwTopo pro_20c_64g   = make_topo(true, 17, 20, 64);
    const md::MetalHwTopo pro_24c_64g   = make_topo(true, 17, 24, 64);
    const md::MetalHwTopo pro_20c_32g   = make_topo(true, 17, 20, 32);
    const md::MetalHwTopo pro_20c_96g   = make_topo(true, 17, 20, 96);
    const md::MetalHwTopo ultra_64c_256 = make_topo(true, 17, 64, 256);
    const md::MetalHwTopo ultra_80c_256 = make_topo(true, 17, 80, 256);
    const md::MetalHwTopo max_32c_64g   = make_topo(true, 17, 32, 64);
    const md::MetalHwTopo pro_24c_96g   = make_topo(true, 17, 24, 96);
    const md::MetalHwTopo a11_20c_64g   = make_topo(true, 18, 20, 64);
    const md::MetalHwTopo m4_10c_16g    = make_topo(false, 16, 10, 16);
    const md::MetalHwTopo m3_10c_24g    = make_topo(false, 15, 10, 24);

    // Unset / empty follows metal_tier_defaults(topo, autotune).moe_slc4_echunk_auto:
    // {3, 2} (or {3, dn_k}) ONLY on Apple10 Pro 16..24c 64..<96 GiB with autotune=true; {16, 1} elsewhere.
    for (const char* unset_tok : {static_cast<const char*>(nullptr), ""}) {
        check_eq(pro_16c_64g, true, unset_tok, nullptr, 3, 2, "pro16-unset-auto");
        check_eq(pro_20c_64g, true, unset_tok, nullptr, 3, 2, "pro20-unset-auto");
        check_eq(pro_24c_64g, true, unset_tok, nullptr, 3, 2, "pro24-unset-auto");
        check_eq(pro_20c_64g, true, unset_tok, "3", 3, 3, "pro20-unset-dk3");
        check_eq(pro_20c_64g, true, unset_tok, "0", 3, 2, "pro20-unset-dk-zero");
        check_eq(pro_20c_64g, true, unset_tok, "17", 3, 2, "pro20-unset-dk-oob");
        check_eq(pro_20c_64g, true, unset_tok, "2x", 3, 2, "pro20-unset-dk-garbage");
        check_eq(pro_20c_64g, false, unset_tok, nullptr, 16, 1, "pro20-unset-autotune-off");
        check_eq(pro_20c_64g, false, unset_tok, "3", 16, 1, "pro20-unset-autotune-off-ignores-dk");
        check_eq(pro_20c_32g, true, unset_tok, nullptr, 16, 1, "pro-32g-unset-blocked");
        check_eq(pro_20c_96g, true, unset_tok, nullptr, 16, 1, "pro-20c-96g-unset-blocked");
        check_eq(pro_20c_96g, true, unset_tok, "3", 16, 1, "pro-20c-96g-unset-ignores-dk");
        check_eq(pro_24c_96g, true, unset_tok, nullptr, 16, 1, "pro-24c-96g-unset-blocked");
        check_eq(ultra_64c_256, true, unset_tok, nullptr, 16, 1, "ultra-64c-unset-blocked");
        check_eq(ultra_80c_256, true, unset_tok, nullptr, 16, 1, "ultra-80c-unset-blocked");
        check_eq(max_32c_64g, true, unset_tok, nullptr, 16, 1, "max-32c-unset-blocked");
        check_eq(a11_20c_64g, true, unset_tok, nullptr, 16, 1, "a11-20c-64g-unset-blocked");
        check_eq(m4_10c_16g, true, unset_tok, nullptr, 16, 1, "m4-unset-blocked");
        check_eq(m3_10c_24g, true, unset_tok, nullptr, 16, 1, "m3-24g-unset-blocked");
    }

    // Explicit falsy / invalid strings ALWAYS roll back to baseline {16, 1} even on apple10-64g+ and even if dn_k is set.
    for (const char* off : {"0", "off", "OFF", "false", "no",
                            "abc", "-2", "+3", " 3", "999", "65", "4x", "99999999999999999999999999"}) {
        check_eq(pro_20c_64g, true, off, nullptr, 16, 1, "pro-off-or-invalid");
        check_eq(pro_20c_64g, true, off, "2", 16, 1, "pro-off-ignores-dk");
    }

    // Symbolic auto/on/true/yes/slc enables {3, 2} ONLY on Pro 16..24c 64..<96 GiB with autotune=true.
    for (const char* tok : {"auto", "AUTO", "on", "true", "yes", "slc", "SLC"}) {
        check_eq(pro_20c_64g, true, tok, nullptr, 3, 2, "pro-auto-default");
        check_eq(pro_20c_64g, true, tok, "4", 3, 4, "pro-auto-dk-override");
        check_eq(pro_20c_64g, true, tok, "0", 3, 2, "pro-auto-dk-zero");
        check_eq(pro_20c_64g, true, tok, "17", 3, 2, "pro-auto-dk-oob");
        check_eq(pro_20c_64g, true, tok, "2x", 3, 2, "pro-auto-dk-garbage");
        check_eq(pro_20c_64g, false, tok, nullptr, 16, 1, "pro-autotune-off");
        check_eq(pro_20c_32g, true, tok, nullptr, 16, 1, "pro-32g-blocked");
        check_eq(pro_20c_96g, true, tok, nullptr, 16, 1, "pro-20c-96g-blocked");
        check_eq(ultra_64c_256, true, tok, nullptr, 16, 1, "ultra-64c-blocked");
        check_eq(ultra_80c_256, true, tok, nullptr, 16, 1, "ultra-80c-blocked");
        check_eq(max_32c_64g, true, tok, nullptr, 16, 1, "max-32c-blocked");
        check_eq(pro_24c_96g, true, tok, nullptr, 16, 1, "pro-96g-blocked");
        check_eq(a11_20c_64g, true, tok, nullptr, 16, 1, "a11-20c-64g-blocked");
        check_eq(m4_10c_16g, true, tok, nullptr, 16, 1, "m4-blocked");
        check_eq(m3_10c_24g, true, tok, nullptr, 16, 1, "m3-24g-blocked");
    }

    // Literal "1" means ec_gu=1 (NOT boolean true).
    check_eq(pro_20c_64g, true, "1", nullptr, 1, 1, "literal-1-pro");
    check_eq(pro_20c_64g, true, "1", "2", 1, 2, "literal-1-dk2");
    check_eq(ultra_64c_256, false, "1", nullptr, 1, 1, "literal-1-ultra-at0");

    // Explicit integer "3"/"4"/"64" applies directly with dn_k defaulting to 1.
    check_eq(pro_20c_64g, true, "3", nullptr, 3, 1, "explicit-3");
    check_eq(pro_20c_64g, true, "3", "2", 3, 2, "explicit-3-dk2");
    check_eq(ultra_64c_256, false, "4", nullptr, 4, 1, "explicit-4-ultra");
    check_eq(m4_10c_16g, true, "4", "3", 4, 3, "explicit-4-dk3-m4");
    check_eq(pro_20c_64g, true, "4", "abc", 4, 1, "explicit-4-bad-dk");
    check_eq(pro_20c_64g, true, "4", "-1", 4, 1, "explicit-4-neg-dk");
    check_eq(pro_20c_64g, true, "64", "16", 64, 16, "explicit-max-bounds");

    if (bad == 0) std::printf("PASS resolve_slc4_chunk_limits\n");
    return bad;
}

int test_policy_and_zero_vram(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Must start with 0 scratch bytes allocated and 0 Q3/TN16/K256 pipelines warmed.
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "initial scratch must be 0 bytes");
    expect(md::moe_mpp_a10_warmed_q3_pipelines_for_test() == 0, "initial warmed Q3 pipelines must be 0");
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == 0, "initial warmed TN16 pipelines must be 0");
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0, "initial warmed K256 pipelines must be 0");

    // 1. Non-Apple10 must always disable even with overrides set (including Q3, TN16 & K256 override=1).
    md::MetalHwTopo non_a10 = md::hw_topo();
    non_a10.is_apple10 = false;
    md::set_hw_topo_override_for_test(&non_a10);
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/false);
    p::metal_moe_mpp_a10_set_q3_override(1);
    md::set_metal_moe_gu_f16_tn16_for_test(1);
    md::set_metal_moe_gu_f16_k256_for_test(1);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=1");
    expect(!p::metal_moe_mpp_a10_enabled(), "non-Apple10 enabled() must be false");
    expect(!p::metal_moe_mpp_a10_q3_enabled(), "non-Apple10 q3_enabled() must be false even with override=1");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "non-Apple10 tn16_enabled() must be false even with override=1");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "non-Apple10 k256_enabled() must be false even with override=1");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q3_K, kT_Q3_K, 256, 2048, 512), "non-Apple10 Q3_K ready_for must be false");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ3_XXS, kT_IQ4_XS, 256, 2048, 512), "non-Apple10 IQ3_XXS+IQ4_XS ready_for must be false");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=2");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "non-Apple10 tn16_enabled() must be false in mode=2 override");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "non-Apple10 k256_enabled() must be false in mode=2 override");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "non-Apple10 must disable mode=4");
    expect(!p::metal_moe_mpp_a10_q3_enabled(), "non-Apple10 q3_enabled() must be false in mode=4 override");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "non-Apple10 tn16_enabled() must be false in mode=4 override");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "non-Apple10 k256_enabled() must be false in mode=4 override");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "non-Apple10 warm must allocate 0 bytes");
    expect(md::moe_mpp_a10_warmed_q3_pipelines_for_test() == 0, "non-Apple10 warm must compile 0 Q3 pipelines");
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == 0, "non-Apple10 warm must compile 0 TN16 pipelines");
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0, "non-Apple10 warm must compile 0 K256 pipelines");

    // Dummy buffers to ensure run() returns false without mutating fo or allocating scratch.
    Buffer dummy_table(16 * sizeof(void*)), dummy_x(16 * 256 * 4), dummy_ids(16 * 8 * 4),
        dummy_wts(16 * 8 * 4), dummy_fo(16 * 256 * 4);
    ck(g::memset_async(dummy_fo.ptr, 0xA5, 16 * 256 * 4, s));
    ck(g::stream_synchronize(s));
    const bool ran_non_a10 = p::metal_moe_mpp_a10_run(
        dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0, 16, 8, 256, 256, 16, 0.0f,
        dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s);
    expect(!ran_non_a10, "non-Apple10 run() must return false");
    const bool ran_non_a10_q3 = p::metal_moe_mpp_a10_run(
        dummy_table.as<const void*>(), kT_Q3_K, kT_IQ4_XS, 0, 0, 16, 8, 256, 256, 16, 0.0f,
        dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s);
    expect(!ran_non_a10_q3, "non-Apple10 Q3 run() must return false even with q3 override=1");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "non-Apple10 run() must allocate 0 bytes");
    auto fo_bytes = dummy_fo.read<uint8_t>(16 * 256 * 4);
    for (uint8_t b : fo_bytes) {
        if (b != 0xA5) {
            expect(false, "non-Apple10 run() must not touch fo");
            break;
        }
    }

    // 2. Master PREFILL_A10=0 must disable even on Apple10 (including Q3, TN16 & K256 gates).
    md::set_prefill_a10_for_test(0, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10");
    expect(!p::metal_moe_mpp_a10_q3_enabled(), "PREFILL_A10=0 must disable Q3 gate even with override=1");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "PREFILL_A10=0 must disable TN16 gate even with override=1");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "PREFILL_A10=0 must disable K256 gate even with override=1");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10 mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "PREFILL_A10=0 must disable moe_mpp_a10 mode=4");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "PREFILL_A10=0 must allocate 0 bytes");

    // 3. Explicit STRATA_METAL_PREFILL_A10_MOE=0 (override=0) must disable even when PREFILL_A10=1.
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(0);
    expect(p::metal_moe_mpp_a10_mode() == 0, "MOE=0 rollback must disable moe_mpp_a10");
    expect(!p::metal_moe_mpp_a10_q3_enabled(), "MOE=0 rollback must disable Q3 gate even with override=1");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "MOE=0 rollback must disable TN16 gate even with override=1");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "MOE=0 rollback must disable K256 gate even with override=1");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512), "MOE=0 ready_for must be false");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q3_K, kT_Q3_K, 256, 2048, 512), "MOE=0 Q3 ready_for must be false");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "MOE=0 must allocate 0 bytes");

    // 4. optimize=false must disable.
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(false);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10");
    expect(!p::metal_moe_mpp_a10_q3_enabled(), "optimize=false must disable Q3 gate");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "optimize=false must disable TN16 gate");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "optimize=false must disable K256 gate");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10 mode=3");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == 0, "optimize=false must disable moe_mpp_a10 mode=4");
    g::metal::set_optimize(prev_opt);

    // 5. Enabled (force_non_a10=true) + warm_moe_mpp_a10_pipelines() must allocate 0 scratch bytes (strictly lazy),
    //    must stay disabled (mode=0, ready_for=false) when Metal 4 MPP is unavailable,
    //    must keep Q3 Default-OFF (0 Q3 pipelines warmed), and planar_q6_n8=true must be supported on Q6_K and fail closed on non-Q6_K.
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
    p::metal_moe_mpp_a10_set_override(4);
    p::metal_moe_mpp_a10_set_q3_override(-1);
    if (!std::getenv("STRATA_METAL_PREFILL_A10_MOE_Q3")) {
        // Under active non_a10 override, tier default prefill_a10 is false -> Q2/Q3/IQ4 stays OFF.
        expect(!p::metal_moe_mpp_a10_q3_enabled(), "non-Apple10 STRATA_METAL_PREFILL_A10_MOE_Q3 must default OFF when unset");
        md::MetalHwTopo a10_q3{};
        a10_q3.is_apple10 = true;
        a10_q3.gpu_gen = 17;
        a10_q3.gpu_cores = 40;
        a10_q3.host_ram_bytes = uint64_t(128) << 30;
        md::set_hw_topo_override_for_test(&a10_q3);
        md::set_metal_autotune_override_for_test(1);
        expect(p::metal_moe_mpp_a10_q3_enabled() == has_m4,
               "apple10 prefill_a10 tier must default Q2/Q3/IQ4 ON iff Metal 4 MPP available");
        md::set_metal_moe_gu_f16_tn16_for_test(0);
        md::set_metal_moe_gu_f16_k256_for_test(0);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_q3_pipelines_for_test() == 0,
               "implicit default-ON Q2/Q3/IQ4 warm must remain lazy (0 Q3 pipelines eagerly warmed)");
        expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0,
               "implicit default-ON Q2/Q3/IQ4 warm must compile 0 K256 pipelines");
        md::set_metal_moe_gu_f16_tn16_for_test(-1);
        md::set_metal_moe_gu_f16_k256_for_test(-1);
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_moe_mpp_a10_q3_enabled(),
               "apple10 autotune=0 must roll back default Q2/Q3/IQ4 to OFF");
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(&non_a10);
    } else {
        std::string ev(std::getenv("STRATA_METAL_PREFILL_A10_MOE_Q3"));
        for (char& ch : ev) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const bool want_q3 = (ev == "1" || ev == "on" || ev == "true" || ev == "yes");
        expect(p::metal_moe_mpp_a10_q3_enabled() == (has_m4 && want_q3),
               "STRATA_METAL_PREFILL_A10_MOE_Q3 env must match has_m4 && parsed flag");
    }
    // Pin Q3, TN16 & K256 OFF for Sections 5 & 6 so default-OFF assertions are deterministic even if env is set.
    md::set_metal_moe_gu_f16_tn16_for_test(-1);
    const int env_tn16 = md::parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_TN16");
    if (env_tn16 < 0) {
        // Under active non_a10 override, tier default stays OFF.
        expect(md::moe_gu_f16_tn16_flag_on() == md::metal_tier_defaults_now().moe_gu_f16_tn16,
               "STRATA_METAL_MOE_GU_F16_TN16 flag must match metal_tier_defaults_now() when unset");
        expect(!md::moe_gu_f16_tn16_flag_on(), "non-Apple10 TN16 flag must default OFF when unset");
        expect(!p::metal_moe_gu_f16_tn16_enabled(), "non-Apple10 TN16 must default OFF when unset");

        // Real host tier default + synthetic hw_topo matrix (flag_on only on Ultra+autotune=1 to keep
        // TN16 pipelines cold until Section 8).
        md::set_hw_topo_override_for_test(nullptr);
        expect(md::moe_gu_f16_tn16_flag_on() == md::metal_tier_defaults_now().moe_gu_f16_tn16,
               "host STRATA_METAL_MOE_GU_F16_TN16 flag must match metal_tier_defaults_now() when unset");
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g  = make_topo(true,  17, 64, 256);
        const auto pro_64g     = make_topo(true,  17, 20,  64);
        const auto max_40c_64g = make_topo(true,  17, 40,  64);
        const auto m5_16g      = make_topo(true,  17,  8,  16);
        const auto m4_16g      = make_topo(false, 16, 10,  16);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(md::moe_gu_f16_tn16_flag_on(), "apple10-ultra-96g+ autotune=1 must enable TN16 flag");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::moe_gu_f16_tn16_flag_on(), "apple10-ultra-96g+ autotune=0 must roll TN16 flag back to OFF");
        expect(!p::metal_moe_gu_f16_tn16_enabled(), "apple10-ultra-96g+ autotune=0 must disable TN16");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::moe_gu_f16_tn16_flag_on(), "non-Ultra tier must keep TN16 flag OFF");
            expect(!p::metal_moe_gu_f16_tn16_enabled(), "non-Ultra tier must keep TN16 disabled");
        }
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(&non_a10);
    } else {
        const bool want_tn16 = (env_tn16 != 0);
        expect(md::moe_gu_f16_tn16_flag_on() == want_tn16,
               "STRATA_METAL_MOE_GU_F16_TN16 flag must match parse_optional_bool_env");
        expect(p::metal_moe_gu_f16_tn16_enabled() == (has_m4 && want_tn16),
               "STRATA_METAL_MOE_GU_F16_TN16 env must match has_m4 && parsed flag");
    }
    md::set_metal_moe_gu_f16_k256_for_test(-1);
    const int env_k256 = md::parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_K256");
    if (env_k256 < 0) {
        // Under active non_a10 override, tier default stays OFF.
        expect(md::moe_gu_f16_k256_flag_on() == md::metal_tier_defaults_now().moe_gu_f16_k256,
               "STRATA_METAL_MOE_GU_F16_K256 flag must match metal_tier_defaults_now() when unset");
        expect(!md::moe_gu_f16_k256_flag_on(), "non-Apple10 K256 flag must default OFF when unset");
        expect(!p::metal_moe_gu_f16_k256_enabled(), "non-Apple10 K256 must default OFF when unset");

        // Real host tier default + synthetic hw_topo matrix (flag_on only on Ultra+autotune=1 to keep
        // K256 pipelines cold until Section 9).
        md::set_hw_topo_override_for_test(nullptr);
        expect(md::moe_gu_f16_k256_flag_on() == md::metal_tier_defaults_now().moe_gu_f16_k256,
               "host STRATA_METAL_MOE_GU_F16_K256 flag must match metal_tier_defaults_now() when unset");
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g  = make_topo(true,  17, 64, 256);
        const auto pro_64g     = make_topo(true,  17, 20,  64);
        const auto max_40c_64g = make_topo(true,  17, 40,  64);
        const auto m5_16g      = make_topo(true,  17,  8,  16);
        const auto m4_16g      = make_topo(false, 16, 10,  16);
        const auto m3_24g      = make_topo(false, 15, 10,  24);
        const auto a11_256g    = make_topo(true,  18, 64, 256);

        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(1);
        expect(!md::moe_gu_f16_k256_flag_on(), "apple10-ultra-96g+ autotune=1 must keep K256 flag OFF by default");
        md::set_metal_autotune_override_for_test(0);
        expect(!md::moe_gu_f16_k256_flag_on(), "apple10-ultra-96g+ autotune=0 must roll K256 flag back to OFF");
        expect(!p::metal_moe_gu_f16_k256_enabled(), "apple10-ultra-96g+ autotune=0 must disable K256");

        md::set_metal_autotune_override_for_test(1);
        for (const auto& t : {pro_64g, max_40c_64g, m5_16g, m4_16g, m3_24g, a11_256g}) {
            md::set_hw_topo_override_for_test(&t);
            expect(!md::moe_gu_f16_k256_flag_on(), "non-Ultra tier must keep K256 flag OFF");
            expect(!p::metal_moe_gu_f16_k256_enabled(), "non-Ultra tier must keep K256 disabled");
        }
        expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0,
               "non-Ultra/autotune=0 K256 policy checks must compile 0 K256 pipelines");
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(&non_a10);
    } else {
        const bool want_k256 = (env_k256 != 0);
        expect(md::moe_gu_f16_k256_flag_on() == want_k256,
               "STRATA_METAL_MOE_GU_F16_K256 flag must match parse_optional_bool_env");
        expect(p::metal_moe_gu_f16_k256_enabled() == (has_m4 && want_k256),
               "STRATA_METAL_MOE_GU_F16_K256 env must match has_m4 && parsed flag");
    }
    p::metal_moe_mpp_a10_set_q3_override(0);
    md::set_metal_moe_gu_f16_tn16_for_test(0);
    md::set_metal_moe_gu_f16_k256_for_test(0);
    p::metal_moe_mpp_a10_set_override(1);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 1 : 0),
           has_m4 ? "override=1 must select mode 1" : "override=1 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=1 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=1 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=1) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 2 : 0),
           has_m4 ? "override=2 must select mode 2" : "override=2 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=2 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=2 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=2) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 3 : 0),
           has_m4 ? "override=3 must select mode 3" : "override=3 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=3 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=3 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    expect(!md::moe_mpp_a10_run_mode(3, dummy_table.as<const void*>(), kT_Q4_K, kT_Q4_K, 0, 0, 16, 8, 256, 256, 16,
                                     0.0f, dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s,
                                     nullptr, true, false, /*planar_q6_n8=*/true),
           "mode=3 run_mode(planar_q6_n8=true, non-Q6_K) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=3) must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 4 : 0),
           has_m4 ? "override=4 must select mode 4" : "override=4 must stay 0 without Metal 4 MPP");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "mode=4 ready_for(planar_q6_n8=true, Q6_K) must match has_m4");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, /*planar_q6_n8=*/true),
           "mode=4 ready_for(planar_q6_n8=true, non-Q6_K) must fail closed");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 8, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s,
                                     nullptr, true, /*planar_q6_n8=*/true),
           "mode=4 public run(planar_q6_n8=true, unaligned down_off) must fail closed");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "warm_moe_mpp_a10_pipelines(mode=4) must allocate 0 scratch");
    expect(md::moe_mpp_a10_warmed_q3_pipelines_for_test() == 0,
           "default-OFF warm_moe_mpp_a10_pipelines(modes 1..4) must compile 0 Q3 pipelines");
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == 0,
           "default-OFF warm_moe_mpp_a10_pipelines(modes 1..4) must compile 0 TN16 pipelines");
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0,
           "default-OFF warm_moe_mpp_a10_pipelines(modes 1..4) must compile 0 K256 pipelines");
    if (!std::getenv("STRATA_METAL_PREFILL_A10_MOE")) {
        p::metal_moe_mpp_a10_set_override(-1);
        // On non_a10 (forced PREFILL_A10=1), tier default stays 2.
        expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 2 : 0),
               has_m4 ? "non-Apple10 default active mode must remain 2"
                      : "non-Apple10 default active mode must stay 0 without Metal 4 MPP");
        // Simulate verified Apple10 >= 64 GiB tier: default active mode must be 4 and roll back to 2 under autotune=0!
        md::MetalHwTopo a10_64g = md::hw_topo();
        a10_64g.is_apple10 = true;
        a10_64g.gpu_gen = 17;
        a10_64g.gpu_cores = 64;
        a10_64g.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&a10_64g);
        md::set_metal_autotune_override_for_test(1);
        expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 4 : 0),
               has_m4 ? "apple10-64g+ default active mode must be 4"
                      : "apple10-64g+ mode must stay 0 without Metal 4 MPP");
        md::set_metal_autotune_override_for_test(0);
        expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 2 : 0),
               has_m4 ? "apple10-64g+ autotune=0 must roll back default active mode to 2"
                      : "apple10-64g+ autotune=0 mode must stay 0 without Metal 4 MPP");
        md::set_metal_autotune_override_for_test(-1);
        md::set_hw_topo_override_for_test(&non_a10);
    } else {
        std::string ev(std::getenv("STRATA_METAL_PREFILL_A10_MOE"));
        for (char& ch : ev) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (ev == "3" || ev == "i8" || ev == "int8") {
            p::metal_moe_mpp_a10_set_override(-1);
            expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 3 : 0),
                   "env STRATA_METAL_PREFILL_A10_MOE={3,i8,int8} must match has_m4 ? 3 : 0");
        } else if (ev == "4" || ev == "i8v4" || ev == "slc4") {
            p::metal_moe_mpp_a10_set_override(-1);
            expect(p::metal_moe_mpp_a10_mode() == (has_m4 ? 4 : 0),
                   "env STRATA_METAL_PREFILL_A10_MOE={4,i8v4,slc4} must match has_m4 ? 4 : 0");
        }
    }

    // 6. Shape/type/alignment rejections (including Q3/IQ4 while Default-OFF) must return false without allocating scratch.
    p::metal_moe_mpp_a10_set_override(4);
    expect(!p::metal_moe_mpp_a10_ready_for(2, kT_Q6_K, 256, 2048, 512), "Q4_0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q2_K, kT_Q2_K, 256, 2048, 512), "Q2_K must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ2_XXS, kT_IQ2_XXS, 256, 2048, 512), "IQ2_XXS must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ2_XS, kT_IQ2_S, 256, 2048, 512), "IQ2_XS+IQ2_S must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q3_K, kT_Q3_K, 256, 2048, 512), "Q3_K must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ3_XXS, kT_IQ3_XXS, 256, 2048, 512), "IQ3_XXS must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_IQ3_S, 256, 2048, 512), "IQ3_S must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ4_XS, kT_IQ4_XS, 256, 2048, 512), "IQ4_XS must be rejected when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q3_K, kT_IQ4_XS, 0, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "public run(Q3_K, IQ4_XS) must return false when Q3 gate OFF");
    expect(!md::moe_mpp_a10_run_mode(4, dummy_table.as<const void*>(), kT_Q3_K, kT_IQ4_XS, 0, 0, 16, 8, 256, 256, 16,
                                     0.0f, dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "run_mode(Q3_K, IQ4_XS) must return false when Q3 gate OFF");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 384, 512), "n_embd%256!=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 128), "n_ff%256!=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 0, 2048, 512), "n_expert=0 must be rejected");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 1025, 2048, 512), "n_expert=1025 must be rejected");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0, 16, 8, 256, 256, 15, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "n=15 (<16) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 8, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned Q4_K up_off=8 (<16B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 1, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned Q6_K down_off=1 (<2B aligned) must return false");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "rejected calls must allocate 0 scratch");

    // 7. Opt-in STRATA_METAL_PREFILL_A10_MOE_Q3=1: ready_for true for {Q3_K, IQ3_XXS, IQ3_S, IQ4_XS} and mixed pairs,
    //    strict alignment checks, lazy 0-scratch warming of Q3 pipelines.
    p::metal_moe_mpp_a10_set_q3_override(1);
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_mpp_a10_q3_enabled() == has_m4, "Q3 override=1 must match has_m4 when active");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q3_K,    kT_Q3_K,    256, 2048, 512) == has_m4, "Q3_K+Q3_K ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ3_XXS, kT_IQ3_XXS, 256, 2048, 512) == has_m4, "IQ3_XXS+IQ3_XXS ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ3_S,   kT_IQ3_S,   256, 2048, 512) == has_m4, "IQ3_S+IQ3_S ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ4_XS,  kT_IQ4_XS,  256, 2048, 512) == has_m4, "IQ4_XS+IQ4_XS ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q3_K,    kT_IQ4_XS,  256, 2048, 512) == has_m4, "Q3_K+IQ4_XS ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ3_S,   kT_Q4_K,    256, 2048, 512) == has_m4, "IQ3_S+Q4_K ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K,    kT_IQ3_S,   256, 2048, 512) == has_m4, "Q4_K+IQ3_S ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q3_K,    kT_Q6_K,    256, 2048, 512, /*planar_q6_n8=*/true) == has_m4,
           "Q3_K+Q6_K(planar_q6_n8=true) ready_for");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_Q3_K,   kT_IQ4_XS,  256, 2048, 512, /*planar_q6_n8=*/true),
           "Q3_K+IQ4_XS(planar_q6_n8=true) must fail closed");
    expect(p::metal_moe_mpp_a10_ready_for(kT_Q2_K,    kT_Q2_K,    256, 2048, 512) == has_m4, "Q2_K+Q2_K ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ2_XXS, kT_IQ2_XXS, 256, 2048, 512) == has_m4, "IQ2_XXS+IQ2_XXS ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ2_XS,  kT_IQ2_S,   256, 2048, 512) == has_m4, "IQ2_XS+IQ2_S ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ2_S,   kT_IQ3_XXS, 256, 2048, 512) == has_m4, "IQ2_S+IQ3_XXS ready_for");
    expect(p::metal_moe_mpp_a10_ready_for(kT_IQ2_XS,  kT_Q4_K,    256, 2048, 512) == has_m4, "IQ2_XS+Q4_K ready_for");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ2_XS, kT_IQ2_S,   256, 2048, 512, /*planar_q6_n8=*/true),
           "IQ2_XS+IQ2_S(planar_q6_n8=true) must fail closed");
    expect(!p::metal_moe_mpp_a10_ready_for(19, kT_Q3_K, 256, 2048, 512), "IQ1_S(19) must stay rejected when Q3 enabled");
    expect(!p::metal_moe_mpp_a10_ready_for(kT_IQ3_S, 3, 256, 2048, 512), "Q4_1(3) must stay rejected when Q3 enabled");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_Q4_K, 16) && !p::metal_moe_mpp_a10_off_aligned(kT_Q4_K, 8), "off_aligned Q4_K=16B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ4_XS, 8) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ4_XS, 4), "off_aligned IQ4_XS=8B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_Q3_K, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_Q3_K, 1), "off_aligned Q3_K=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ3_XXS, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ3_XXS, 1), "off_aligned IQ3_XXS=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ3_S, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ3_S, 1), "off_aligned IQ3_S=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_Q2_K, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_Q2_K, 1), "off_aligned Q2_K=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ2_XXS, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ2_XXS, 1), "off_aligned IQ2_XXS=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ2_XS, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ2_XS, 1), "off_aligned IQ2_XS=2B");
    expect(p::metal_moe_mpp_a10_off_aligned(kT_IQ2_S, 2) && !p::metal_moe_mpp_a10_off_aligned(kT_IQ2_S, 1), "off_aligned IQ2_S=2B");
    expect(!p::metal_moe_mpp_a10_off_aligned(19, 16), "off_aligned unsupported IQ1_S=false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_IQ2_XS, kT_IQ2_S, 1, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned IQ2_XS up_off=1 (<2B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_IQ2_XS, kT_IQ2_S, 0, 1, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned IQ2_S down_off=1 (<2B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_IQ4_XS, kT_IQ4_XS, 4, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned IQ4_XS up_off=4 (<8B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q3_K, kT_IQ4_XS, 0, 4, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned IQ4_XS down_off=4 (<8B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_Q3_K, kT_IQ3_XXS, 1, 0, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned Q3_K up_off=1 (<2B aligned) must return false");
    expect(!p::metal_moe_mpp_a10_run(dummy_table.as<const void*>(), kT_IQ3_XXS, kT_IQ3_S, 0, 1, 16, 8, 256, 256, 16, 0.0f,
                                     dummy_x.as(), dummy_ids.as<int32_t>(), dummy_wts.as(), dummy_fo.as(), s),
           "misaligned IQ3_S down_off=1 (<2B aligned) must return false");
    p::warm_moe_mpp_a10_pipelines();
    p::metal_moe_mpp_a10_set_override(2);
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "Q3 warm must allocate 0 scratch");
    expect(md::moe_mpp_a10_warmed_q3_pipelines_for_test() == (has_m4 ? 24u : 0u),
           "Q3 warm (mode=4 + mode=2) must compile 24 Q3 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == 0,
           "TN16 OFF must still compile 0 TN16 pipelines during Q3 warm");
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0,
           "K256 OFF must still compile 0 K256 pipelines during Q3 warm");

    // 8. Opt-in STRATA_METAL_MOE_GU_F16_TN16=1: mode=1 stays disabled (0 warmed), modes 2/3/4 enable when Metal 4 MPP available,
    //    warm compiles 4 TN16 pipelines with 0 scratch bytes, override 0/-1 toggles cleanly.
    p::metal_moe_mpp_a10_set_q3_override(0);
    md::set_metal_moe_gu_f16_tn16_for_test(1);
    expect(md::moe_gu_f16_tn16_flag_on(), "TN16 override=1 must set flag ON");
    p::metal_moe_mpp_a10_set_override(1);
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "TN16 must stay false in mode=1");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == 0, "mode=1 warm must compile 0 TN16 pipelines");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_gu_f16_tn16_enabled() == has_m4, "TN16 mode=2 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == (has_m4 ? 4u : 0u),
           "TN16 warm(mode=2) must compile 4 TN16 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "TN16 warm must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_gu_f16_tn16_enabled() == has_m4, "TN16 mode=3 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == (has_m4 ? 8u : 0u),
           "TN16 warm(mode=3) must compile +4 TN16 pipelines when Metal 4 MPP available");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_gu_f16_tn16_enabled() == has_m4, "TN16 mode=4 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == (has_m4 ? 12u : 0u),
           "TN16 warm(mode=4) must compile +4 TN16 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "TN16 warm(modes 2..4) must allocate 0 scratch");
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0,
           "K256 OFF must still compile 0 K256 pipelines during TN16 warm");
    md::set_metal_moe_gu_f16_tn16_for_test(0);
    expect(!md::moe_gu_f16_tn16_flag_on(), "TN16 override=0 must clear flag");
    expect(!p::metal_moe_gu_f16_tn16_enabled(), "TN16 override=0 must disable");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == (has_m4 ? 12u : 0u),
           "TN16 warm(mode=4, override=0) must compile +0 TN16 pipelines");

    // 9. Opt-in STRATA_METAL_MOE_GU_F16_K256=1: mode=1 stays disabled (0 warmed), modes 2/3/4 enable when Metal 4 MPP available,
    //    warm compiles 5 K256 pipelines (1 fused plan + 4 GU) with 0 scratch bytes, override 0/-1 toggles cleanly.
    md::set_metal_moe_gu_f16_k256_for_test(1);
    expect(md::moe_gu_f16_k256_flag_on(), "K256 override=1 must set flag ON");
    p::metal_moe_mpp_a10_set_override(1);
    expect(!p::metal_moe_gu_f16_k256_enabled(), "K256 must stay false in mode=1");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == 0, "mode=1 warm must compile 0 K256 pipelines");
    p::metal_moe_mpp_a10_set_override(2);
    expect(p::metal_moe_gu_f16_k256_enabled() == has_m4, "K256 mode=2 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == (has_m4 ? 5u : 0u),
           "K256 warm(mode=2) must compile 5 K256 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "K256 warm must allocate 0 scratch");
    p::metal_moe_mpp_a10_set_override(3);
    expect(p::metal_moe_gu_f16_k256_enabled() == has_m4, "K256 mode=3 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == (has_m4 ? 10u : 0u),
           "K256 warm(mode=3) must compile +5 K256 pipelines when Metal 4 MPP available");
    p::metal_moe_mpp_a10_set_override(4);
    expect(p::metal_moe_gu_f16_k256_enabled() == has_m4, "K256 mode=4 must match has_m4");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == (has_m4 ? 15u : 0u),
           "K256 warm(mode=4) must compile +5 K256 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0, "K256 warm(modes 2..4) must allocate 0 scratch");
    // When both K256 and TN16 are enabled in mode=2, warm only K256 (+5) and skip shadowed TN16 (+0).
    md::set_metal_moe_gu_f16_tn16_for_test(1);
    p::metal_moe_mpp_a10_set_override(2);
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == (has_m4 ? 20u : 0u),
           "K256+TN16 warm(mode=2) must compile +5 K256 pipelines when Metal 4 MPP available");
    expect(md::moe_mpp_a10_warmed_tn16_pipelines_for_test() == (has_m4 ? 12u : 0u),
           "K256+TN16 warm(mode=2) must compile +0 shadowed TN16 pipelines");
    md::set_metal_moe_gu_f16_tn16_for_test(0);
    p::metal_moe_mpp_a10_set_override(4);
    md::set_metal_moe_gu_f16_k256_for_test(0);
    expect(!md::moe_gu_f16_k256_flag_on(), "K256 override=0 must clear flag");
    expect(!p::metal_moe_gu_f16_k256_enabled(), "K256 override=0 must disable");
    p::warm_moe_mpp_a10_pipelines();
    expect(md::moe_mpp_a10_warmed_k256_pipelines_for_test() == (has_m4 ? 20u : 0u),
           "K256 warm(mode=4, override=0) must compile +0 K256 pipelines");

    // 10. Graduated STRATA_METAL_PLANAR_MOE_N16: Default-ON strictly on verified apple10-64g+
    //     under autotune + Metal4Mpp + !FORCE_M3; OFF on all other tiers and autotune=0;
    //     0 N16 pipelines warmed when OFF, mutually exclusive with planar_q6_n8, mode=1 fail-closed.
    {
        const int env_n16 = md::parse_optional_bool_env("STRATA_METAL_PLANAR_MOE_N16");
        if (env_n16 <= 0) {
            expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == 0,
                   "PLANAR_MOE_N16 OFF on non-Apple10 must compile 0 N16 pipelines during earlier warm calls");
        }
        if (env_n16 < 0) {
            auto make_n16_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
                md::MetalHwTopo t{};
                t.is_apple10 = a10;
                t.is_apple11 = a11;
                t.gpu_gen = gen;
                t.gpu_cores = cores;
                t.host_ram_bytes = ram_gib << 30;
                return t;
            };
            const auto pro_64g    = make_n16_topo(true,  false, 17, 20,  64);
            const auto ultra_256g = make_n16_topo(true,  false, 17, 64, 256);
            const auto max_128g   = make_n16_topo(true,  false, 17, 40, 128);
            const auto m5_16g     = make_n16_topo(true,  false, 17,  8,  16);
            const auto m4_16g     = make_n16_topo(false, false, 16, 10,  16);
            const auto a11_256g   = make_n16_topo(true,  true,  18, 64, 256);

            struct Q6kEnvGuard {
                bool had = false;
                std::string saved;
                Q6kEnvGuard() {
                    if (const char* v = std::getenv("STRATA_METAL_PLANAR_Q6K")) {
                        had = true;
                        saved = v;
                    }
                    unsetenv("STRATA_METAL_PLANAR_Q6K");
                }
                ~Q6kEnvGuard() {
                    if (had) setenv("STRATA_METAL_PLANAR_Q6K", saved.c_str(), 1);
                    else unsetenv("STRATA_METAL_PLANAR_Q6K");
                }
            } q6k_guard;

            p::metal_planar_moe_n16_set_override(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_hw_topo_override_for_test(&pro_64g);
            md::set_metal_autotune_override_for_test(1);
            expect(p::metal_planar_moe_n16_flag_on() == has_m4,
                   "apple10-64g+ autotune=1 must enable PLANAR_MOE_N16 flag iff Metal 4 MPP available");
            expect(p::metal_planar_moe_n16_enabled() == has_m4,
                   "apple10-64g+ autotune=1 must enable PLANAR_MOE_N16 iff Metal 4 MPP available");

            setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
            expect(!p::metal_planar_moe_n16_flag_on(),
                   "apple10-64g+ explicit STRATA_METAL_PLANAR_Q6K=moe must yield implicit PLANAR_MOE_N16 default");
            expect(!p::metal_planar_moe_n16_enabled(),
                   "apple10-64g+ explicit STRATA_METAL_PLANAR_Q6K=moe must disable implicit PLANAR_MOE_N16");
            unsetenv("STRATA_METAL_PLANAR_Q6K");

            md::set_metal_force_m3_override_for_test(1);
            expect(!p::metal_planar_moe_n16_flag_on(),
                   "apple10-64g+ FORCE_M3=1 must disable PLANAR_MOE_N16 flag");
            expect(!p::metal_planar_moe_n16_enabled(),
                   "apple10-64g+ FORCE_M3=1 must disable PLANAR_MOE_N16");
            md::set_metal_force_m3_override_for_test(-1);

            md::set_metal_autotune_override_for_test(0);
            expect(!p::metal_planar_moe_n16_flag_on(),
                   "apple10-64g+ autotune=0 must roll PLANAR_MOE_N16 flag back to OFF");
            expect(!p::metal_planar_moe_n16_enabled(),
                   "apple10-64g+ autotune=0 must disable PLANAR_MOE_N16");
            const size_t n16_before_rb = md::moe_mpp_a10_warmed_n16_pipelines_for_test();
            p::metal_moe_mpp_a10_set_override(4);
            p::warm_moe_mpp_a10_pipelines();
            expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_rb,
                   "apple10-64g+ autotune=0 warm must compile +0 N16 pipelines");

            md::set_metal_autotune_override_for_test(1);
            // apple10-ultra-96g+ graduates PLANAR_MOE_N16=2 (midbatch); Pro keeps mode=1.
            md::set_hw_topo_override_for_test(&ultra_256g);
            expect(p::metal_planar_moe_n16_mode() == (has_m4 ? 2 : 0),
                   "apple10-ultra-96g+ autotune=1 must enable PLANAR_MOE_N16 mode=2 iff Metal 4 MPP available");
            expect(p::metal_planar_moe_n16_midbatch_flag_on() == has_m4,
                   "apple10-ultra-96g+ autotune=1 must enable midbatch flag iff Metal 4 MPP available");
            expect(p::metal_planar_moe_n16_enabled() == has_m4,
                   "apple10-ultra-96g+ autotune=1 must enable PLANAR_MOE_N16 iff Metal 4 MPP available");

            for (const auto& t : {max_128g, m5_16g, m4_16g, a11_256g}) {
                md::set_hw_topo_override_for_test(&t);
                expect(p::metal_planar_moe_n16_mode() == 0, "unverified tier must keep PLANAR_MOE_N16 mode=0");
                expect(!p::metal_planar_moe_n16_flag_on(), "unverified tier must keep PLANAR_MOE_N16 flag OFF");
                expect(!p::metal_planar_moe_n16_enabled(), "unverified tier must keep PLANAR_MOE_N16 disabled");
            }
            md::set_hw_topo_override_for_test(&max_128g);
            p::warm_moe_mpp_a10_pipelines();
            expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_rb,
                   "unverified tier (Max 128G) warm must compile +0 N16 pipelines");

            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(&non_a10);
        }
        p::metal_planar_moe_n16_set_override(0);
        const size_t n16_before_off = md::moe_mpp_a10_warmed_n16_pipelines_for_test();
        p::metal_moe_mpp_a10_set_override(4);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_off,
               "PLANAR_MOE_N16 override=0 must compile +0 N16 pipelines");
        expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, true, true),
               "planar_q6_n8 && planar_moe_n16 must fail closed in ready_for");
        expect(!p::metal_moe_mpp_a10_ready_for(kT_Q6_K, kT_Q6_K, 256, 2048, 512, false, true),
               "planar_moe_n16 must reject Q6_K GU");
        expect(!p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q4_K, 256, 2048, 512, false, true),
               "planar_moe_n16 must reject Q4_K Down");
        expect(p::metal_moe_mpp_a10_ready_for(kT_Q4_K, kT_Q6_K, 256, 2048, 512, false, true) == has_m4,
               "planar_moe_n16 Q4_K+Q6_K ready_for must match has_m4");
        expect(p::metal_moe_mpp_a10_ready_for(kT_Q5_K, kT_Q5_K, 256, 2048, 512, false, true) == has_m4,
               "planar_moe_n16 Q5_K+Q5_K ready_for must match has_m4");
        expect(!md::moe_mpp_a10_run_mode(1, dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0,
                                         16, 8, 256, 256, 16, 0.0f, dummy_x.as(), dummy_ids.as<int32_t>(),
                                         dummy_wts.as(), dummy_fo.as(), s, nullptr, true, false, false, true),
               "planar_moe_n16 must reject mode=1 fail-closed");
        expect(!md::moe_mpp_a10_run_mode(2, dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 0, 0,
                                         16, 8, 256, 256, 16, 0.0f, dummy_x.as(), dummy_ids.as<int32_t>(),
                                         dummy_wts.as(), dummy_fo.as(), s, nullptr, true, false, true, true),
               "planar_q6_n8 && planar_moe_n16 must reject run_mode fail-closed");
        expect(!md::moe_mpp_a10_run_mode(2, dummy_table.as<const void*>(), kT_Q4_K, kT_Q6_K, 8, 0,
                                         16, 8, 256, 256, 16, 0.0f, dummy_x.as(), dummy_ids.as<int32_t>(),
                                         dummy_wts.as(), dummy_fo.as(), s, nullptr, true, false, false, true),
               "planar_moe_n16 must reject non-16B-aligned up_off fail-closed");
        p::metal_planar_moe_n16_set_override(1);
        const size_t n16_before_m1 = md::moe_mpp_a10_warmed_n16_pipelines_for_test();
        // On synthetic non-Apple10 topology (set earlier in this function), override=1 MUST still warm 0 N16 pipelines!
        p::metal_moe_mpp_a10_set_override(2);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_m1,
               "PLANAR_MOE_N16 warm on non-Apple10 must compile +0 N16 pipelines");
        // Now switch to synthetic Apple10 topology and verify mode=1 (+0), mode=2 (+10), mode=4 (+14).
        md::MetalHwTopo a10_n16{};
        a10_n16.is_apple10 = true;
        a10_n16.gpu_gen = 17;
        a10_n16.gpu_cores = 20;
        a10_n16.host_ram_bytes = uint64_t(64) << 30;
        md::set_hw_topo_override_for_test(&a10_n16);
        p::metal_moe_mpp_a10_set_override(1);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_m1,
               "PLANAR_MOE_N16 warm(mode=1) must compile +0 N16 pipelines");
        p::metal_moe_mpp_a10_set_override(2);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_m1 + (has_m4 ? 10u : 0u),
               "PLANAR_MOE_N16 warm(mode=2) must compile 10 N16 pipelines when Metal 4 MPP available");
        p::metal_moe_mpp_a10_set_override(4);
        p::warm_moe_mpp_a10_pipelines();
        expect(md::moe_mpp_a10_warmed_n16_pipelines_for_test() == n16_before_m1 + (has_m4 ? 24u : 0u),
               "PLANAR_MOE_N16 warm(mode=4) must compile +14 N16 pipelines when Metal 4 MPP available");
        expect(md::moe_mpp_a10_scratch_allocated_bytes() == 0,
               "PLANAR_MOE_N16 warm must allocate 0 scratch bytes");
        p::metal_planar_moe_n16_set_override(-1);
    }

    // Restore overrides.
    md::set_metal_moe_gu_f16_k256_for_test(-1);
    md::set_metal_moe_gu_f16_tn16_for_test(-1);
    p::metal_moe_mpp_a10_set_q3_override(-1);
    p::metal_moe_mpp_a10_set_override(-1);
    md::set_prefill_a10_for_test(-1, -1, false);
    md::set_hw_topo_override_for_test(nullptr);

    if (bad == 0) std::printf("PASS policy_and_zero_vram (0 bytes allocated when disabled/non-A10/rejected; 0 Q3/TN16/K256 pipelines when OFF)\n");
    return bad;
}

int test_compile_all_pipelines() {
    int bad = 0;
    const auto& src = md::moe_mpp_a10_source();
    std::string err;

    const char* safe_kernels[] = {
        "poly_a10_moe_plan_hist_v2",
        "poly_a10_moe_plan_scan_v2",
        "poly_a10_moe_plan_scan_slc",
        "poly_a10_moe_plan_scan_slc4",
        "poly_a10_moe_plan_place_v2",
        "poly_a10_moe_plan_fused_1tg",
        "poly_a10_moe_f32_to_f16",
        "poly_a10_moe_gather_unpadded_f16",
        "poly_a10_moe_gather_unpadded_h16",
        "poly_a10_moe_gather_unpadded_i8_row_f32",
        "poly_a10_moe_gather_unpadded_i8_row_h16",
        "poly_a10_moe_swiglu_i8_row",
        "poly_a10_moe_swiglu_i8_row_v4",
        "poly_a10_moe_combine_f16",
    };
    std::printf("Safe kernels compile & max_threads:\n");
    for (const char* k : safe_kernels) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), k, err, false);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", k, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            const std::string_view sv(k);
            const uint32_t need = (sv == "poly_a10_moe_plan_scan_slc" || sv == "poly_a10_moe_plan_scan_slc4")
                ? 1024u
                : ((sv == "poly_a10_moe_plan_hist_v2" || sv == "poly_a10_moe_plan_place_v2") ? 512u : 256u);
            std::printf("  %-42s: max_threads=%u\n", k, mt);
            if (mt < need) {
                std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", k, mt, need);
                ++bad;
            }
        }
    }

    const char* fmts[] = {"q4_K", "q5_K", "q6_K", "q8_0", "q3_K", "iq3_xxs", "iq3_s", "iq4_xs"};
    const char* dq_pfx[] = {"poly_a10_moe_dq_i8_row_gu_", "poly_a10_moe_dq_i8_row_dn_"};
    std::printf("SLC INT8 DQ kernels compile & max_threads (fast_math=false):\n");
    for (const char* pfx_name : dq_pfx) {
        std::printf("  %-26s:", pfx_name);
        for (const char* f : fmts) {
            const std::string kn = std::string(pfx_name) + f;
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn.c_str(), err, false);
            if (!pipe) {
                std::printf(" %s=FAIL(%s)", f, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                std::printf(" %s=%u", f, mt);
                if (mt < 256u) ++bad;
            }
        }
        std::printf("\n");
    }
    for (const char* kn : {"poly_a10_moe_dq_i8_row_dn_q6_K_n8",
                           "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4",
                           "poly_a10_moe_dq_i8_row_gu_q5_K_v4",
                           "poly_a10_moe_dq_i8_row_dn_q5_K_v4"}) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn, err, false);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            std::printf("  %-42s: max_threads=%u\n", kn, mt);
            if (mt < 256u) ++bad;
        }
    }

    const char* pfx[] = {
        "poly_a10_moe_gu_f16_tg_",
        "poly_a10_moe_gu_f16_dev_",
        "poly_a10_moe_down_f16_",
    };
    std::printf("Pipeline compile & max_threads (fast_math=true):\n");
    for (const char* pfx_name : pfx) {
        std::printf("  %-26s:", pfx_name);
        for (const char* f : fmts) {
            const std::string kn = std::string(pfx_name) + f;
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn.c_str(), err, true);
            if (!pipe) {
                std::printf(" %s=FAIL(%s)", f, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                std::printf(" %s=%u", f, mt);
                if (mt < 256u) ++bad;
            }
        }
        std::printf("\n");
    }
    for (const char* kn : {"poly_a10_moe_down_f16_q6_K_n8",
                           "poly_a10_moe_gu_f16_dev_tn16_q4_K",
                           "poly_a10_moe_gu_f16_dev_tn16_q5_K",
                           "poly_a10_moe_gu_f16_dev_tn16_q6_K",
                           "poly_a10_moe_gu_f16_dev_tn16_q8_0",
                           "poly_a10_moe_gu_f16_dev_tn16_k256_q4_K",
                           "poly_a10_moe_gu_f16_dev_tn16_k256_q5_K",
                           "poly_a10_moe_gu_f16_dev_tn16_k256_q6_K",
                           "poly_a10_moe_gu_f16_dev_tn16_k256_q8_0",
                           "poly_a10_moe_gemm_i8_slc_gu",
                           "poly_a10_moe_gemm_i8_slc_dn",
                           "poly_a10_moe_gemm_i8_slc4_k512",
                           "poly_a10_moe_gemm_i8_slc4_k2048",
                           "poly_a10_moe_gemm_i8_slc4_dyn"}) {
        auto* pipe = g::metal::pipeline("poly_moe_mpp_a10", src.c_str(), kn, err, true);
        if (!pipe) {
            std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            const std::string_view sv(kn);
            const uint32_t need = (sv == "poly_a10_moe_down_f16_q6_K_n8") ? 256u
                : (sv.rfind("poly_a10_moe_gu_f16_dev_tn16_k256_", 0) == 0 ? 128u
                : (sv.rfind("poly_a10_moe_gu_f16_dev_tn16_", 0) == 0 ? 64u
                : ((sv == "poly_a10_moe_gemm_i8_slc_gu" || sv == "poly_a10_moe_gemm_i8_slc_dn") ? 512u : 128u)));
            std::printf("  %-42s: max_threads=%u\n", kn, mt);
            if (mt < need) {
                std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", kn, mt, need);
                ++bad;
            }
        }
    }
    // Planar N=16 library (14 kernels: 2 m32 plans + 8 NAX decode + 4 dq_i8_row_n16 prefill)
    {
        const auto& n16_src = md::moe_mpp_a10_n16_source();
        const bool is_a10 = md::is_apple10();
        for (const char* kn : {"poly_a10_moe_plan_fused_1tg_m32",
                               "poly_a10_moe_plan_scan_v2_m32",
                               "poly_a10_moe_dq_i8_row_gu_q4_K_n16",
                               "poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4",
                               "poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4",
                               "poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4"}) {
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10_n16", n16_src.c_str(), kn, err, false);
            if (!pipe) {
                std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                const uint32_t need = (std::string_view(kn) == "poly_a10_moe_plan_scan_v2_m32") ? 1024u : 256u;
                std::printf("  %-42s: max_threads=%u\n", kn, mt);
                if (mt < need) {
                    std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", kn, mt, need);
                    ++bad;
                }
            }
        }
        for (const char* kn : {"poly_a10_moe_gu_f16_n16_ks_q4_K",
                               "poly_a10_moe_gu_f16_n16_ks_q5_K",
                               "poly_a10_moe_gu_f16_n16_n32_q4_K",
                               "poly_a10_moe_gu_f16_n16_n32_q5_K",
                               "poly_a10_moe_dn_f16_n16_2sg_q5_K",
                               "poly_a10_moe_dn_f16_n16_2sg_q6_K",
                               "poly_a10_moe_dn_f16_n16_4sg_q5_K",
                               "poly_a10_moe_dn_f16_n16_4sg_q6_K"}) {
            auto* pipe = g::metal::pipeline("poly_moe_mpp_a10_n16", n16_src.c_str(), kn, err, true);
            if (!pipe) {
                std::printf("  FAIL compile [%s]: %s\n", kn, err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                const uint32_t need = is_a10 ? 1024u : 128u;
                std::printf("  %-42s: max_threads=%u\n", kn, mt);
                if (mt < need) {
                    std::printf("FAIL occupancy [%s]: max_threads=%u < %u\n", kn, mt, need);
                    ++bad;
                }
            }
        }
    }
    // Q2_K / IQ2_XXS / IQ2_XS / IQ2_S library (28 kernels: 8 SLC INT8 DQ + 12 FP16 MPP + 8 TN16/K256 GU)
    {
        const auto& q2_src = md::moe_mpp_a10_q2_source();
        const char* q2_fmts[] = {"q2_K", "iq2_xxs", "iq2_xs", "iq2_s"};
        std::printf("Q2/IQ2 SLC INT8 DQ kernels compile & max_threads (fast_math=false):\n");
        for (const char* pfx_name : dq_pfx) {
            std::printf("  %-26s:", pfx_name);
            for (const char* f : q2_fmts) {
                const std::string kn = std::string(pfx_name) + f;
                auto* pipe = g::metal::pipeline("poly_moe_mpp_a10_q2", q2_src.c_str(), kn.c_str(), err, false);
                if (!pipe) {
                    std::printf(" %s=FAIL(%s)", f, err.c_str());
                    ++bad;
                } else {
                    const uint32_t mt = g::metal::max_threads(pipe);
                    std::printf(" %s=%u", f, mt);
                    if (mt < 256u) ++bad;
                }
            }
            std::printf("\n");
        }
        std::printf("Q2/IQ2 FP16 MPP kernels compile & max_threads (fast_math=true):\n");
        for (const char* pfx_name : pfx) {
            std::printf("  %-26s:", pfx_name);
            for (const char* f : q2_fmts) {
                const std::string kn = std::string(pfx_name) + f;
                auto* pipe = g::metal::pipeline("poly_moe_mpp_a10_q2", q2_src.c_str(), kn.c_str(), err, true);
                if (!pipe) {
                    std::printf(" %s=FAIL(%s)", f, err.c_str());
                    ++bad;
                } else {
                    const uint32_t mt = g::metal::max_threads(pipe);
                    std::printf(" %s=%u", f, mt);
                    if (mt < 256u) ++bad;
                }
            }
            std::printf("\n");
        }
        const struct { const char* pfx; uint32_t need; } q2_tn16_pfx[] = {
            {"poly_a10_moe_gu_f16_dev_tn16_",      64u},
            {"poly_a10_moe_gu_f16_dev_tn16_k256_", 128u},
        };
        for (const auto& qp : q2_tn16_pfx) {
            std::printf("  %-34s:", qp.pfx);
            for (const char* f : q2_fmts) {
                const std::string kn = std::string(qp.pfx) + f;
                auto* pipe = g::metal::pipeline("poly_moe_mpp_a10_q2", q2_src.c_str(), kn.c_str(), err, true);
                if (!pipe) {
                    std::printf(" %s=FAIL(%s)", f, err.c_str());
                    ++bad;
                } else {
                    const uint32_t mt = g::metal::max_threads(pipe);
                    std::printf(" %s=%u", f, mt);
                    if (mt < qp.need) ++bad;
                }
            }
            std::printf("\n");
        }
    }
    if (bad == 0) std::printf("PASS compile_all_pipelines (72 core + 14 n16 + 28 q2 kernels, all >= required th/TG)\n");
    return bad;
}

int run_parity_case_routing(g::Stream s, const ExpertPool& pool, int n, int n_used,
                            const std::vector<int32_t>& ids, const std::vector<float>& wts,
                            float clamp_limit, bool add_to_out, bool use_xn_h_pre,
                            uint64_t seed, const char* tag, bool unchunked = false) {
    int bad = 0;
    const int n_embd = pool.n_embd;
    auto xn = rand_vec(size_t(n) * size_t(n_embd), 0.75f, seed + 11ULL);
    auto fo_init = rand_vec(size_t(n) * size_t(n_embd), 0.50f, seed + 29ULL);

    // Sample tokens spread across the batch (including first, middle, and last/invalid token).
    // For unchunked exact-boundary tests, also include the first and last token of every active expert
    // so every single bucket/partial-SG/M_CAP split tile is verified against the CPU reference.
    std::vector<int> sample_toks;
    std::vector<uint8_t> seen_tok(size_t(n), 0);
    auto add_tok = [&](int t) {
        if (t >= 0 && t < n && !seen_tok[size_t(t)]) {
            seen_tok[size_t(t)] = 1;
            sample_toks.push_back(t);
        }
    };
    const int stride = std::max(1, n / 12);
    for (int t = 0; t < n; t += stride) add_tok(t);
    add_tok(n - 1);
    if (unchunked) {
        std::vector<int> first_t(size_t(pool.n_exp), -1);
        std::vector<int> last_t(size_t(pool.n_exp), -1);
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int e = ids[size_t(t) * size_t(n_used) + size_t(k)];
                if (e >= 0 && e < pool.n_exp) {
                    if (first_t[size_t(e)] < 0) first_t[size_t(e)] = t;
                    last_t[size_t(e)] = t;
                }
            }
        }
        for (int e = 0; e < pool.n_exp; ++e) {
            if (first_t[size_t(e)] >= 0) {
                add_tok(first_t[size_t(e)]);
                add_tok(last_t[size_t(e)]);
            }
        }
        std::sort(sample_toks.begin(), sample_toks.end());
    }

    auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, n_used, clamp_limit, add_to_out, sample_toks);

    // Guard-poisoned buffers (0xFF before and after fo).
    constexpr size_t kGuardFloats = 1024;
    const size_t fo_elems = size_t(n) * size_t(n_embd);
    Buffer d_xn(xn);
    Buffer d_ids(ids.size() * sizeof(int32_t));
    d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
    Buffer d_wts(wts);
    Buffer d_fo_guarded((fo_elems + 2 * kGuardFloats) * sizeof(float));

    std::unique_ptr<Buffer> d_xnh;
    if (use_xn_h_pre) {
        std::vector<uint16_t> xnh(xn.size());
        for (size_t i = 0; i < xn.size(); ++i) {
            const _Float16 h = static_cast<_Float16>(std::clamp(xn[i], -65504.0f, 65504.0f));
            std::memcpy(&xnh[i], &h, 2);
        }
        d_xnh = std::make_unique<Buffer>(xnh.size() * 2ULL);
        d_xnh->put(xnh.data(), xnh.size() * 2ULL);
    }

    std::vector<float> got_m1;
    std::vector<float> got_m3;
    bool m3_expect_fp16_fb = false;
    const int modes[4] = {1, 2, 3, 4};
    for (int mode : modes) {
        // Poison entire guarded fo buffer with 0xFF, then write fo_init into interior.
        ck(g::memset_async(d_fo_guarded.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
        float* fo_ptr = d_fo_guarded.as<float>() + kGuardFloats;
        ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
        ck(g::stream_synchronize(s));

        const size_t scratch_before = md::moe_mpp_a10_scratch_allocated_bytes();
        const uint64_t syncs_before = g::metal::stats().host_syncs;
        const bool ok = md::moe_mpp_a10_run_mode(
            mode, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, n_used, pool.n_embd, pool.n_ff,
            n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
            d_wts.as(), fo_ptr, s, use_xn_h_pre ? d_xnh->ptr : nullptr, add_to_out,
            unchunked, pool.planar_q6_n8);
        const uint64_t syncs_after = g::metal::stats().host_syncs;
        const size_t scratch_after = md::moe_mpp_a10_scratch_allocated_bytes();
        if (!ok) {
            std::printf("FAIL %s mode=%d: run returned false\n", tag, mode);
            ++bad;
            continue;
        }
        // Steady-state dispatch (no scratch slab growth) must perform 0 host syncs;
        // growing from an existing smaller slab calls gpu::free_device() once to immediately free
        // the retired slab, which synchronizes active streams.
        if (scratch_after == scratch_before && syncs_after != syncs_before) {
            std::printf("FAIL %s mode=%d: unexpected host syncs (%llu -> %llu, scratch %zu -> %zu)\n",
                        tag, mode, (unsigned long long) syncs_before, (unsigned long long) syncs_after,
                        scratch_before, scratch_after);
            ++bad;
        }
        ck(g::stream_synchronize(s));

        // Check guard zones untouched (still 0xFF).
        auto full_u8 = d_fo_guarded.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
        bool guard_ok = true;
        for (size_t i = 0; i < kGuardFloats * 4; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        const size_t tail_off = (kGuardFloats + fo_elems) * 4;
        for (size_t i = tail_off; i < full_u8.size() && guard_ok; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        if (!guard_ok) {
            std::printf("FAIL %s mode=%d: 0xFF guard zone corrupted!\n", tag, mode);
            ++bad;
        }

        // Extract sampled tokens.
        std::vector<float> got(sample_toks.size() * size_t(n_embd));
        const float* full_f = reinterpret_cast<const float*>(full_u8.data()) + kGuardFloats;
        for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
            const int t = sample_toks[ti];
            std::memcpy(got.data() + ti * size_t(n_embd), full_f + size_t(t) * size_t(n_embd),
                        size_t(n_embd) * sizeof(float));
        }
        const char* mtag = (mode == 1) ? "tg" : (mode == 2) ? "dev" : (mode == 3) ? "slc_i8" : "slc4_i8";
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "%s mode=%d (%s)", tag, mode, mtag);
        if (mode == 3) {
            // Small batches (n <= 128 for Qwen4 shape) or (2*n_ff >= n_embd) auto-fallback cleanly to mode=2 FP16.
            m3_expect_fp16_fb = ((2 * pool.n_ff) >= pool.n_embd) ||
                                (n <= 128 && pool.n_embd == 2048 && pool.n_ff == 512 && n_used == 8);
            const double min_c = m3_expect_fp16_fb ? 0.9999 : 0.9985;
            const double max_l = m3_expect_fp16_fb ? 5e-3   : 0.055;
            bad += check_metrics(measure_accuracy(got, ref), lbl, min_c, max_l);
            got_m3 = std::move(got);
        } else if (mode == 4) {
            // mode=4 aliases hs+hs_s+(ye_h-gu_h) -> fits ec=1 at n=128 on Qwen4 shape; falls back for n <= 64 or 2*n_ff >= n_embd.
            const bool m4_expect_fp16_fb = ((2 * pool.n_ff) >= pool.n_embd) ||
                                           (n <= 64 && pool.n_embd == 2048 && pool.n_ff == 512 && n_used == 8);
            const double min_c = m4_expect_fp16_fb ? 0.9999 : 0.9985;
            const double max_l = m4_expect_fp16_fb ? 5e-3   : 0.055;
            bad += check_metrics(measure_accuracy(got, ref), lbl, min_c, max_l);
            if (!got_m3.empty() && m4_expect_fp16_fb == m3_expect_fp16_fb) {
                const AccMetrics m34 = measure_accuracy(got, got_m3);
                if (m34.non_finite != 0 || m34.cos < 0.9995 || m34.rel_l2 > 1e-2) {
                    std::printf("FAIL %s mode4-vs-mode3 mismatch: cos=%.6f rel_l2=%.5f max_abs=%.5f non_finite=%d\n",
                                tag, m34.cos, m34.rel_l2, m34.max_abs, m34.non_finite);
                    ++bad;
                }
            }
        } else {
            // Both mode=1 and mode=2 are pure FP16 on-the-fly MPP: strict FP16 tolerance vs CPU ref.
            bad += check_metrics(measure_accuracy(got, ref), lbl, 0.99995, 5e-3);
            if (mode == 1) {
                got_m1 = std::move(got);
            } else if (!got_m1.empty()) {
                const AccMetrics m12 = measure_accuracy(got, got_m1);
                if (m12.non_finite != 0 || m12.cos < 0.99999 || m12.rel_l2 > 1e-3) {
                    std::printf("FAIL %s mode1-vs-mode2 mismatch: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                                tag, m12.cos, m12.rel_l2, m12.max_abs);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

int run_parity_case(g::Stream s, const ExpertPool& pool, int n, int n_used,
                    float clamp_limit, bool add_to_out, bool use_xn_h_pre,
                    bool include_invalid, uint64_t seed, const char* tag, bool unchunked = false) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_zipf_routing(n, pool.n_exp, n_used, seed + 47ULL, ids, wts, include_invalid);
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, clamp_limit, add_to_out, use_xn_h_pre, seed, tag, unchunked);
}

// Deterministic routing hitting every exact M_CAP=128 bucket & partial-SG boundary in a single chunk:
// {0, 1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 127, 128, 129, 193, 256}.
int run_exact_boundary_case(g::Stream s, const ExpertPool& pool, uint64_t seed) {
    const int counts[] = {1, 15, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 127, 128, 129, 193, 256, 2};
    std::vector<int32_t> flat;
    int eid = 3;  // leave experts 0..2 strictly empty
    for (int c : counts) {
        for (int i = 0; i < c; ++i) flat.push_back(eid);
        eid += 7;
    }
    // flat.size() == 1368 == 171 * 8 (fits in single chunk <= 256 on all Macs)
    const int n_used = 8;
    const int n = int(flat.size()) / n_used;
    std::vector<int32_t> ids(flat.size());
    std::vector<float> wts(flat.size(), 1.0f / float(n_used));
    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
    }
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, 0.0f, true, false, seed + 99ULL,
                                   "Q4K+Q6K exact_buckets(1..256)");
}

// Deterministic routing hitting EVERY SLC-tiled M_CAP=128 / TM=32/64/96/128 boundary & 4-bucket sort in ONE dispatch:
// n=256 (ec=1, n_slots=1): m_rows = {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 80, 96, 97, 127, 128, 129, 193, 256} + empty + (-1).
// n=512 (ec=1, n_slots=2) / n=2048 (ec=7, n_slots=2, 256%7=4): adds m_rows=300 + multi-expert chunk descending sort.
int run_exact_boundary_slc_case(g::Stream s, const ExpertPool& pool, int n, uint64_t seed, const char* tag) {
    std::vector<int> counts = {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 80, 96, 97, 127, 128, 129, 193, 256};
    if (n >= 512) counts.push_back(300);
    constexpr int n_used = 8;
    const size_t total_ent = size_t(n) * size_t(n_used);
    std::vector<int32_t> flat;
    flat.reserve(total_ent);
    int eid = 3;  // leave experts 0..2 strictly empty (chunk 0 partial/all-empty test)
    for (int c : counts) {
        for (int i = 0; i < c; ++i) flat.push_back(eid);
        // Place adjacent counts closely when n>=2048 (ec=7) so a single chunk exercises all 4 descending sort buckets.
        eid = (eid + ((n >= 2048) ? 2 : 7)) % pool.n_exp;
        if (eid < 3) eid += 3;
    }
    // Leave at least one full SLC chunk strictly empty (experts 240..254) and put an active expert at 255 (tail chunk!).
    for (int i = 0; i < std::min(73, int(total_ent - flat.size())); ++i) flat.push_back(pool.n_exp - 1);
    int fill_e = 180;
    while (flat.size() + 3 < total_ent) {
        const int take = std::min(110, int(total_ent - 3 - flat.size()));
        for (int i = 0; i < take; ++i) flat.push_back(fill_e);
        ++fill_e;
        if (fill_e >= 238) fill_e = 120;
    }
    while (flat.size() < total_ent) flat.push_back(-1);

    std::vector<int32_t> ids(total_ent);
    std::vector<float> wts(total_ent, 1.0f / float(n_used));
    uint64_t st = seed;
    for (int t = 0; t < n; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
            wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
            wsum += w;
        }
        for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
    }
    return run_parity_case_routing(s, pool, n, n_used, ids, wts, 0.0f, true, false, seed + 199ULL,
                                   tag, /*unchunked=*/true);
}

int test_tail_fallback_zero_growth(g::Stream s) {
    int bad = 0;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/8, 75001ULL);
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);  // enforce default min_n=2560
    p::metal_moe_mpp_a10_release_scratch(s);

    // 1. Allocate mode=3 slab via n=4096 (unchunked=true, 4096 >= 2560 -> SLC i8 e_chunk=12, n_slots=2 -> ~208.76 MiB).
    {
        const int n = 4096;
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 75100ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 75200ULL, ids, wts, false);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);
        const bool ok = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, /*unchunked=*/true, false);
        ck(g::stream_synchronize(s));
        if (!ok) { std::printf("FAIL tail_fallback: n=4096 run failed\n"); return 1; }
    }
    const size_t slab_4096 = md::moe_mpp_a10_scratch_allocated_bytes();
    if (slab_4096 == 0 || slab_4096 >= (size_t(230) << 20)) {
        std::printf("FAIL tail_fallback: expected mode=3 SLC slab (~208.76 MiB), got %zu B\n", slab_4096);
        ++bad;
    }

    // 2. Under default min_n=2560: n=320 (conc suffix), n=2048, n=270, n=16 MUST auto-fallback to mode=2 FP16
    //    (cos >= 0.9999) AND reuse existing n=4096 mode=3 slab with 0 bytes growth & 0 host syncs!
    for (const auto& tc : {std::pair<int, bool>{320, true}, std::pair<int, bool>{2048, true},
                           std::pair<int, bool>{270, false}, std::pair<int, bool>{16, false}}) {
        const int n = tc.first;
        const bool unchunked = tc.second;
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.65f, 75300ULL + uint64_t(n));
        auto fo_init = rand_vec(size_t(n) * size_t(pool.n_embd), 0.25f, 75400ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 75500ULL + uint64_t(n), ids, wts, true);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(fo_init);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        const uint64_t syncs_before = g::metal::stats().host_syncs;
        const bool ok = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, true, unchunked, false);
        const uint64_t syncs_after = g::metal::stats().host_syncs;
        const size_t slab_after = md::moe_mpp_a10_scratch_allocated_bytes();
        ck(g::stream_synchronize(s));

        std::vector<int> sample_toks = {0, n / 2, n - 1};
        if (n == 270) sample_toks.push_back(256);  // first token of the m=14 fallback tail chunk
        auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, 8, 0.0f, true, sample_toks);
        auto full_got = d_fo.read(size_t(n) * size_t(pool.n_embd));
        std::vector<float> got(sample_toks.size() * size_t(pool.n_embd));
        for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
            std::memcpy(got.data() + ti * size_t(pool.n_embd),
                        full_got.data() + size_t(sample_toks[ti]) * size_t(pool.n_embd),
                        size_t(pool.n_embd) * sizeof(float));
        }
        const AccMetrics acc = measure_accuracy(got, ref);
        const double min_c = 0.9999;  // all < min_n=2560 must auto-fallback to FP16 mode=2
        const bool pass = ok && (slab_after == slab_4096) && (syncs_after == syncs_before) &&
                          (acc.non_finite == 0) && (acc.cos >= min_c);
        std::printf("%s tail_fallback(min_n=2560, n=4096 -> n=%d, unc=%d): slab=%zu==%zu (0 growth), syncs=%llu->%llu, cos=%.6f rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", n, int(unchunked), slab_after, slab_4096,
                    (unsigned long long) syncs_before, (unsigned long long) syncs_after, acc.cos, acc.rel_l2);
        if (!pass) ++bad;
    }

    // 3. Verify metal_moe_mpp_a10_release_scratch(s) under mode=3 and mode=4 ALSO releases DqStore (0 B resident),
    //    and under default mode=2 (with opt-in release triggers OFF) leaves DqStore untouched.
    {
        md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/true);
        md::set_dense_i8_splitk_small_n_for_test(0);
        p::metal_gr_prefill_i8_set_override(0);

        for (int rel_m : {3, 4}) {
            p::metal_moe_mpp_a10_set_override(rel_m);
            const bool mode_ok = (p::metal_moe_mpp_a10_mode() == rel_m);
            void* dq_p = md::dq_store_ensure(size_t(2) << 20, s);
            const size_t dq_before = md::dq_store_cap_bytes();
            p::metal_moe_mpp_a10_release_scratch(s);
            const size_t scratch_after = md::moe_mpp_a10_scratch_allocated_bytes();
            const size_t dq_after = md::dq_store_cap_bytes();
            const size_t dq_ret = md::dq_store_retired_bytes();
            const bool pass_m = mode_ok && dq_p != nullptr && dq_before > 0 &&
                                scratch_after == 0 && dq_after == 0 && dq_ret == 0;
            std::printf("%s release_scratch(mode=%d): scratch=%zu, dq_store=%zu->%zu (retired=%zu)\n",
                        pass_m ? "PASS" : "FAIL", rel_m, scratch_after, dq_before, dq_after, dq_ret);
            if (!pass_m) ++bad;
        }

        p::metal_moe_mpp_a10_set_override(2);
        void* dq_p2 = md::dq_store_ensure(size_t(2) << 20, s);
        const size_t dq_before_m2 = md::dq_store_cap_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t dq_after_m2 = md::dq_store_cap_bytes();
        const bool pass_m2 = (p::metal_moe_mpp_a10_mode() == 2) && dq_p2 != nullptr &&
                             dq_before_m2 > 0 && dq_after_m2 == dq_before_m2;
        std::printf("%s release_scratch(mode=2 default-OFF): dq_store preserved=%zu->%zu\n",
                    pass_m2 ? "PASS" : "FAIL", dq_before_m2, dq_after_m2);
        if (!pass_m2) ++bad;

        // Clean up DqStore before restoring defaults.
        p::metal_moe_mpp_a10_set_override(3);
        p::metal_moe_mpp_a10_release_scratch(s);
        p::metal_moe_mpp_a10_set_override(-1);
        p::metal_gr_prefill_i8_set_override(-1);
        md::set_dense_i8_splitk_small_n_for_test(-1);
        md::set_prefill_a10_for_test(-1);
    }

    // 4. Repeat tail fallback zero-growth + zero-sync lifecycle check for mode=4 (min_n=2560).
    {
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);
        p::metal_moe_mpp_a10_release_scratch(s);
        {
            const int n = 4096;
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 76100ULL);
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 76200ULL, ids, wts, false);
            Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
            d_ids.put(ids.data(), ids.size() * 4ULL);
            const bool ok = md::moe_mpp_a10_run_mode(
                4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, false, /*unchunked=*/true, false);
            ck(g::stream_synchronize(s));
            if (!ok) { std::printf("FAIL tail_fallback(mode=4): n=4096 run failed\n"); return 1; }
        }
        const size_t slab4_4096 = md::moe_mpp_a10_scratch_allocated_bytes();
        if (slab4_4096 == 0 || slab4_4096 > slab_4096) {
            std::printf("FAIL tail_fallback(mode=4): expected slab <= mode=3 (%zu B), got %zu B\n",
                        slab_4096, slab4_4096);
            ++bad;
        }
        for (const auto& tc : {std::pair<int, bool>{320, true}, std::pair<int, bool>{2048, true},
                               std::pair<int, bool>{270, false}, std::pair<int, bool>{16, false}}) {
            const int n = tc.first;
            const bool unchunked = tc.second;
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.65f, 76300ULL + uint64_t(n));
            auto fo_init = rand_vec(size_t(n) * size_t(pool.n_embd), 0.25f, 76400ULL + uint64_t(n));
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 76500ULL + uint64_t(n), ids, wts, true);
            Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(fo_init);
            d_ids.put(ids.data(), ids.size() * 4ULL);

            const uint64_t syncs_before = g::metal::stats().host_syncs;
            const bool ok = md::moe_mpp_a10_run_mode(
                4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, true, unchunked, false);
            const uint64_t syncs_after = g::metal::stats().host_syncs;
            const size_t slab_after = md::moe_mpp_a10_scratch_allocated_bytes();
            ck(g::stream_synchronize(s));

            std::vector<int> sample_toks = {0, n / 2, n - 1};
            if (n == 270) sample_toks.push_back(256);
            auto ref = pool.cpu_ref_tokens(xn, ids, wts, fo_init, 8, 0.0f, true, sample_toks);
            auto full_got = d_fo.read(size_t(n) * size_t(pool.n_embd));
            std::vector<float> got(sample_toks.size() * size_t(pool.n_embd));
            for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
                std::memcpy(got.data() + ti * size_t(pool.n_embd),
                            full_got.data() + size_t(sample_toks[ti]) * size_t(pool.n_embd),
                            size_t(pool.n_embd) * sizeof(float));
            }
            const AccMetrics acc = measure_accuracy(got, ref);
            const bool pass = ok && (slab_after == slab4_4096) && (syncs_after == syncs_before) &&
                              (acc.non_finite == 0) && (acc.cos >= 0.9999);
            std::printf("%s tail_fallback_m4(min_n=2560, n=4096 -> n=%d, unc=%d): slab=%zu==%zu (0 growth), syncs=%llu->%llu, cos=%.6f rel_l2=%.5f\n",
                        pass ? "PASS" : "FAIL", n, int(unchunked), slab_after, slab4_4096,
                        (unsigned long long) syncs_before, (unsigned long long) syncs_after, acc.cos, acc.rel_l2);
            if (!pass) ++bad;
        }
        p::metal_moe_mpp_a10_release_scratch(s);
    }
    return bad;
}

int test_mode4_edge_cases(g::Stream s) {
    int bad = 0;
    auto build_skewed_routing = [](int n, int n_exp, int n_used, int hot_rows, uint64_t seed,
                                   std::vector<int32_t>& ids, std::vector<float>& wts) {
        const size_t total_ent = size_t(n) * size_t(n_used);
        std::vector<int32_t> flat;
        flat.reserve(total_ent);
        // Expert 0 strictly empty; experts 1..12 cover all 3 m_rows branches (<=16, 17..32, 33..64) + multi-tile splits.
        const int exact_counts[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 81, 97};
        for (int i = 0; i < 12; ++i) {
            const int eid = i + 1;
            for (int r = 0; r < exact_counts[i] && flat.size() < total_ent; ++r) flat.push_back(eid);
        }
        // Extreme skew on expert 13: > 64 rows and enough tiles to wrap persistent grid_y!
        for (int r = 0; r < hot_rows && flat.size() + 80 < total_ent; ++r) flat.push_back(13);
        // Leave experts 32..63 strictly empty (full empty chunk when e_chunk <= 32!).
        // Tail expert (n_exp - 1) in non-multiple-of-32 tail chunk gets 77 rows (64 + 13).
        for (int r = 0; r < 77 && flat.size() + 3 < total_ent; ++r) flat.push_back(n_exp - 1);
        int fill_e = 64;
        while (flat.size() + 3 < total_ent) {
            const int take = std::min(53, int(total_ent - 3 - flat.size()));
            for (int r = 0; r < take; ++r) flat.push_back(fill_e);
            ++fill_e;
            if (fill_e >= n_exp - 1) fill_e = 64;
        }
        while (flat.size() < total_ent) flat.push_back(-1);

        ids.resize(total_ent);
        wts.assign(total_ent, 1.0f / float(n_used));
        uint64_t st = seed;
        for (int t = 0; t < n; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
                const float w = 0.10f + 0.25f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                wsum += w;
            }
            for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        }
    };

    // A. Extreme skew + non-multiple e_chunk (n_exp=99, not divisible by 32 or 5) + all 3 m_rows branches + empty chunk.
    md::set_moe_mpp_a10_i8_min_n_for_test(1);
    {
        ExpertPool pool_99;
        pool_99.init(kT_Q4_K, kT_Q6_K, /*ne=*/99, 2048, 512, /*distinct=*/12, 81001ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        build_skewed_routing(512, 99, 8, /*hot_rows=*/2400, 81010ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_99, 512, 8, ids, wts, 0.0f, true, false, 81020ULL,
                                       "mode4_skew Q4K+Q6K ne=99 n=512", /*unchunked=*/true);

        // Default min_n=2560 with n=3328 -> e_chunk=32, 99 = 3*32 + 3 tail chunk, hot_rows=13000 (204 tiles > grid_y).
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);
        build_skewed_routing(3328, 99, 8, /*hot_rows=*/13000, 81030ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_99, 3328, 8, ids, wts, 3.5f, false, true, 81040ULL,
                                       "mode4_skew Q4K+Q6K ne=99 n=3328(ec=32,tail=3,h16,clamp)", /*unchunked=*/true);
        md::set_moe_mpp_a10_i8_min_n_for_test(1);
    }

    // B. Q5_K+Q5_K with xn_h_pre, clamp_limit=3.5, add_to_out=false (exercises both q5_K_v4 DQ kernels + swiglu_v4).
    {
        ExpertPool pool_55;
        pool_55.init(kT_Q5_K, kT_Q5_K, /*ne=*/99, 2048, 512, /*distinct=*/8, 82001ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        build_skewed_routing(512, 99, 8, /*hot_rows=*/1500, 82010ULL, ids, wts);
        bad += run_parity_case_routing(s, pool_55, 512, 8, ids, wts, 3.5f, false, true, 82020ULL,
                                       "mode4_skew Q5K+Q5K ne=99 n=512(h16,clamp,add=0)", /*unchunked=*/true);
    }

    // C. Generic K != 512/2048 shapes:
    //    1) (n_embd=512, n_ff=256): verifies (2*n_ff >= n_embd) graceful FP16 fallback.
    //    2) (n_embd=1024, n_ff=256, ne=37): executes real mode=4 SLC4 using poly_a10_moe_gemm_i8_slc4_dyn
    //       for BOTH GU (K=1024) and Down (K=256), generic n_sb!=8/n_sb!=2 v4 DQ paths, and generic swiglu_v4.
    {
        ExpertPool pool_512_256;
        pool_512_256.init(kT_Q5_K, kT_Q6_K, /*ne=*/37, /*embd=*/512, /*ff=*/256, /*distinct=*/8, 83001ULL);
        bad += run_parity_case(s, pool_512_256, 256, 8, 3.5f, true, false, true, 83010ULL,
                               "generic_K(512,256) Q5K+Q6K ne=37 n=256", /*unchunked=*/true);

        ExpertPool pool_1024_256_q6;
        pool_1024_256_q6.init(kT_Q5_K, kT_Q6_K, /*ne=*/37, /*embd=*/1024, /*ff=*/256, /*distinct=*/8, 83101ULL);
        bad += run_parity_case(s, pool_1024_256_q6, 256, 8, 0.0f, true, false, true, 83110ULL,
                               "generic_K(1024,256) slc4_dyn Q5K+Q6K ne=37 f32", /*unchunked=*/true);
        bad += run_parity_case(s, pool_1024_256_q6, 256, 8, 3.5f, false, true, false, 83120ULL,
                               "generic_K(1024,256) slc4_dyn Q5K+Q6K ne=37 h16+clamp+add0", /*unchunked=*/true);

        ExpertPool pool_1024_256_q5;
        pool_1024_256_q5.init(kT_Q4_K, kT_Q5_K, /*ne=*/37, /*embd=*/1024, /*ff=*/256, /*distinct=*/8, 83201ULL);
        bad += run_parity_case(s, pool_1024_256_q5, 256, 8, 0.0f, true, false, false, 83210ULL,
                               "generic_K(1024,256) slc4_dyn Q4K+Q5K ne=37 f32", /*unchunked=*/true);
    }

    md::set_moe_mpp_a10_i8_min_n_for_test(-1);
    p::metal_moe_mpp_a10_release_scratch(s);
    return bad;
}

int test_scratch_savings_mode3_vs_mode2(g::Stream s) {
    int bad = 0;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/4, 70001ULL);
    for (const auto& cfg : {std::pair<int, bool>{256, false}, std::pair<int, bool>{4096, true}}) {
        const int n = cfg.first;
        const bool unchunked = cfg.second;
        // n=4096 tests default min_n=2560; n=256 lowers min_n to 1 to verify single-slot SLC slab savings.
        md::set_moe_mpp_a10_i8_min_n_for_test(n < 2560 ? 1 : -1);
        auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.5f, 70100ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool.n_exp, 8, 70200ULL + uint64_t(n), ids, wts, false);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * size_t(pool.n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok2 = md::moe_mpp_a10_run_mode(
            2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b2 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok3 = md::moe_mpp_a10_run_mode(
            3, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b3 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        const bool ok4 = md::moe_mpp_a10_run_mode(
            4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
            pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, unchunked, false);
        ck(g::stream_synchronize(s));
        const size_t b4 = md::moe_mpp_a10_scratch_allocated_bytes();

        p::metal_moe_mpp_a10_release_scratch(s);
        md::set_moe_mpp_a10_i8_min_n_for_test(-1);

        const bool ok = ok2 && ok3 && ok4 && (b3 > 0) && (b4 > 0) && (b4 <= b3) && (b3 < b2);
        std::printf("%s scratch_vram(n=%d, unchunked=%d): mode2=%.2f MiB (%zu B) vs mode3=%.2f MiB (%zu B) vs mode4=%.2f MiB (%zu B), m4-m3=%+.1f KiB\n",
                    ok ? "PASS" : "FAIL", n, int(unchunked),
                    double(b2) / (1024.0 * 1024.0), b2,
                    double(b3) / (1024.0 * 1024.0), b3,
                    double(b4) / (1024.0 * 1024.0), b4,
                    (double(b4) - double(b3)) / 1024.0);
        if (!ok) ++bad;
    }
    return bad;
}

// Legacy moe_mpp_tg dispatcher for same-hardware M4/M5 A/B benchmarking without editing moe_mpp.cpp/.metal.
struct LegacyMoeBench {
    std::string src;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;

    ~LegacyMoeBench() {
        if (scratch) {
            g::device_synchronize();
            g::free_device(scratch);
        }
    }

    static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

    void init_source() {
        if (!src.empty()) return;
        const std::string p_a10 = __FILE__;
        const size_t pos = p_a10.rfind("/poly_tests/");
        const std::string metal_root = (pos != std::string::npos) ? p_a10.substr(0, pos) : ".";
        const size_t pos_e = metal_root.rfind("/metal");
        const std::string eng_root = (pos_e != std::string::npos) ? metal_root.substr(0, pos_e) : "..";
        src = "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
              md::read_source((eng_root + "/include/strata/quant/strata-quant-common.h").c_str()) +
              md::read_source((metal_root + "/src/poly/dequant.metal").c_str()) +
              md::read_source((metal_root + "/src/poly/moe_mpp.metal").c_str());
    }

    void run_chunk(const void* const* table, int gu_type, int d_type,
                   size_t up_off, size_t down_off, int n_expert, int n_used,
                   int n_embd, int n_ff, int n, float clamp_limit,
                   const float* xn, const int32_t* ids, const float* d_wts, float* fo, void* stream) {
        init_source();
        const uint32_t n_ent = uint32_t(n * n_used);
        const uint32_t ms = 4u;
        const uint32_t block_th = 256u;
        const uint32_t n_blocks = (n_ent + block_th - 1u) / block_th;
        const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), n_ent);
        const uint32_t max_rows = ((n_ent + 15u * act_exp_max + 15u) / 16u) * 16u;
        const uint32_t max_tiles = act_exp_max + n_ent / (16u * ms) + 1u;

        const size_t bcnt_b = align256(size_t(n_blocks) * size_t(n_expert) * 4ULL);
        const size_t boff_b = bcnt_b;
        const size_t eoff_b = align256(size_t(n_expert) * 4ULL);
        const size_t tiles_b = align256(size_t(max_tiles) * 8ULL);
        const size_t meta_b = 256ULL;
        const size_t stok_b = align256(size_t(max_rows) * 4ULL);
        const size_t sent_b = stok_b;
        const size_t pos_b = align256(size_t(n_ent) * 4ULL);
        const size_t xs_b = align256(size_t(max_rows) * size_t(n_embd) * 2ULL);
        const size_t hs_b = align256(size_t(max_rows) * size_t(n_ff) * 2ULL);
        const size_t ye_b = align256(size_t(max_rows) * size_t(n_embd) * 4ULL);
        const size_t total_b = bcnt_b + boff_b + eoff_b + tiles_b + meta_b + stok_b + sent_b + pos_b + xs_b + hs_b + ye_b;
        if (total_b > scratch_bytes) {
            if (scratch) { g::device_synchronize(); g::free_device(scratch); }
            ck(g::malloc_device_raw(&scratch, total_b));
            scratch_bytes = total_b;
        }
        uint8_t* base = static_cast<uint8_t*>(scratch);
        size_t off = 0;
        auto take = [&](size_t sz) -> void* { void* ptr = base + off; off += sz; return ptr; };
        void* bcnt = take(bcnt_b); void* boff = take(boff_b); void* eoff = take(eoff_b);
        void* tiles = take(tiles_b); void* meta = take(meta_b); void* srt_tok = take(stok_b);
        void* srt_ent = take(sent_b); void* pos = take(pos_b); void* xs = take(xs_b);
        void* hs = take(hs_b); void* ye = take(ye_b);

        struct PlanA { const void* p[11]{}; uint32_t n_ent, topk, n_expert, ms, n_blocks, block_th, n_embd, max_rows; } pa{};
        pa.p[0]=ids; pa.p[1]=bcnt; pa.p[2]=boff; pa.p[3]=eoff; pa.p[4]=tiles; pa.p[5]=meta;
        pa.p[6]=srt_tok; pa.p[7]=srt_ent; pa.p[8]=xn; pa.p[9]=xs; pa.p[10]=pos;
        pa.n_ent=n_ent; pa.topk=uint32_t(n_used); pa.n_expert=uint32_t(n_expert); pa.ms=ms;
        pa.n_blocks=n_blocks; pa.block_th=block_th; pa.n_embd=uint32_t(n_embd); pa.max_rows=max_rows;

        const size_t ids_b = size_t(n_ent) * 4ULL, xn_b = size_t(n) * size_t(n_embd) * 4ULL;
        const char* lib = "poly_moe_mpp_bench";
        {
            const void* r[2] = {ids, bcnt}; const g::metal::Access m[2] = {g::metal::Access::R, g::metal::Access::W};
            const size_t sz[2] = {ids_b, bcnt_b};
            md::dispatch(lib, src, "poly_moe_plan_hist", pa, stream, {n_blocks, 1, 1}, block_th, {r, 2, true, nullptr, m, sz});
        }
        {
            const uint32_t scan_th = std::min<uint32_t>(1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
            const void* r[5] = {bcnt, boff, eoff, tiles, meta};
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[5] = {bcnt_b, boff_b, eoff_b, tiles_b, meta_b};
            md::dispatch(lib, src, "poly_moe_plan_scan", pa, stream, {1, 1, 1}, scan_th, {r, 5, true, nullptr, m, sz});
        }
        {
            const void* r[3] = {meta, srt_tok, srt_ent};
            const g::metal::Access m[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[3] = {meta_b, stok_b, sent_b};
            md::dispatch(lib, src, "poly_moe_clear_tok", pa, stream, {(max_rows + 255u) / 256u, 1, 1}, 256u, {r, 3, true, nullptr, m, sz});
        }
        {
            const void* r[6] = {ids, boff, eoff, srt_tok, srt_ent, pos};
            const g::metal::Access m[6] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::W, g::metal::Access::W};
            const size_t sz[6] = {ids_b, boff_b, eoff_b, stok_b, sent_b, pos_b};
            md::dispatch(lib, src, "poly_moe_plan_place", pa, stream, {n_blocks, 1, 1}, block_th, {r, 6, true, nullptr, m, sz});
        }
        {
            const void* r[4] = {meta, srt_tok, xn, xs};
            const g::metal::Access m[4] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
            const size_t sz[4] = {meta_b, stok_b, xn_b, xs_b};
            md::dispatch(lib, src, "poly_moe_gather_f16", pa, stream, {max_rows, 1, 1}, 256u, {r, 4, true, nullptr, m, sz});
        }
        struct MppA { const void* p[6]{}; uint64_t up_off, down_off; uint32_t gu_row, d_row, n_embd, n_ff; float clamp_limit; uint32_t pad; } ma{};
        ma.p[0]=table; ma.p[1]=xs; ma.p[2]=hs; ma.p[3]=tiles; ma.p[4]=meta; ma.p[5]=srt_ent;
        ma.up_off=up_off; ma.down_off=down_off;
        ma.gu_row=uint32_t(q::row_bytes(gu_type, n_embd)); ma.d_row=uint32_t(q::row_bytes(d_type, n_ff));
        ma.n_embd=uint32_t(n_embd); ma.n_ff=uint32_t(n_ff); ma.clamp_limit=clamp_limit;
        {
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::R, g::metal::Access::R};
            const size_t sz[5] = {size_t(n_expert)*sizeof(void*), xs_b, hs_b, tiles_b, meta_b};
            const std::string kn = std::string("poly_moe_gu_tg_") + type_name(gu_type) + "_64_32_64_4";
            md::dispatch(lib, src, kn.c_str(), ma, stream, {uint32_t(n_ff / 32), max_tiles, 1}, 128u, {ma.p, 5, true, table, m, sz, true});
        }
        {
            ma.p[1]=hs; ma.p[2]=ye; ma.p[5]=nullptr;
            const g::metal::Access m[5] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::W, g::metal::Access::R, g::metal::Access::R};
            const size_t sz[5] = {size_t(n_expert)*sizeof(void*), hs_b, ye_b, tiles_b, meta_b};
            const std::string kn = std::string("poly_moe_down_tg_ye_") + type_name(d_type) + "_64_64_64_4";
            md::dispatch(lib, src, kn.c_str(), ma, stream, {uint32_t(n_embd / 64), max_tiles, 1}, 128u, {ma.p, 5, true, table, m, sz, true});
        }
        {
            struct CombA { const void* p[4]{}; uint32_t n_tok, n_embd, topk, pad; } ca{};
            ca.p[0]=ye; ca.p[1]=pos; ca.p[2]=d_wts; ca.p[3]=fo;
            ca.n_tok=uint32_t(n); ca.n_embd=uint32_t(n_embd); ca.topk=uint32_t(n_used);
            const g::metal::Access m[4] = {g::metal::Access::R, g::metal::Access::R, g::metal::Access::R, g::metal::Access::RW};
            const size_t sz[4] = {ye_b, pos_b, size_t(n_ent)*4ULL, size_t(n)*size_t(n_embd)*4ULL};
            const uint32_t gx = uint32_t((uint64_t(n) * uint64_t(n_embd) + 255ULL) / 256ULL);
            md::dispatch(lib, src, "poly_moe_combine", ca, stream, {gx, 1, 1}, 256u, {ca.p, 4, true, nullptr, m, sz});
        }
    }

    void run(const void* const* table, int gu_type, int d_type,
             size_t up_off, size_t down_off, int n_expert, int n_used,
             int n_embd, int n_ff, int n, float clamp_limit,
             const float* xn, const int32_t* ids, const float* d_wts, float* fo, void* stream,
             bool unchunked) {
        const int max_n = unchunked ? std::max(1, 65536 / n_used) : 256;
        for (int off = 0; off < n; off += max_n) {
            const int m = std::min(max_n, n - off);
            run_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used, n_embd, n_ff, m, clamp_limit,
                      xn + size_t(off) * size_t(n_embd), ids + size_t(off) * size_t(n_used),
                      d_wts + size_t(off) * size_t(n_used), fo + size_t(off) * size_t(n_embd), stream);
        }
    }
};

void run_bench(g::Stream s) {
    constexpr int n_embd = 2048, n_ff = 512, n_exp = 256, n_used = 8;
    ExpertPool pool;
    pool.init(kT_Q4_K, kT_Q6_K, n_exp, n_embd, n_ff, /*distinct=*/32, 20261217ULL);

    LegacyMoeBench legacy;
    struct BenchCase { int n; bool unchunked; const char* label; };
    const BenchCase cases[] = {
        {2048, true,  "Unchunked (n=2048 single call)"},
        {2048, false, "Chunked (n=2048, max_n=256 small-mem Mac shape)"},
        {4096, true,  "Unchunked (n=4096 single call, large-RAM Apple10 shape)"},
    };
    for (const auto& bc : cases) {
        const int n = bc.n;
        const bool unchunked = bc.unchunked;
        std::printf("\n=== Apple10 MoE Prefill Benchmark (n=%d, embd=%d, ff=%d, exp=%d, used=%d, %s) ===\n",
                    n, n_embd, n_ff, n_exp, n_used, bc.label);
        auto xn = rand_vec(size_t(n) * size_t(n_embd), 0.75f, 9001ULL + uint64_t(n));
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, n_exp, n_used, 9002ULL + uint64_t(n), ids, wts, false);

        std::vector<int> hist(size_t(n_exp), 0);
        for (int32_t e : ids) if (e >= 0 && e < n_exp) ++hist[size_t(e)];
        int n_empty = 0, n_gt64 = 0, n_gt128 = 0, n_gt256 = 0, max_g = 0;
        for (int c : hist) {
            if (c == 0) ++n_empty;
            if (c > 64) ++n_gt64;
            if (c > 128) ++n_gt128;
            if (c > 256) ++n_gt256;
            max_g = std::max(max_g, c);
        }
        std::printf("Zipf stats: empty=%d/%d, >64=%d, >128=%d, >256=%d, max_gsize=%d\n",
                    n_empty, n_exp, n_gt64, n_gt128, n_gt256, max_g);

        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts),
            d_fo_ref(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m1(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m2(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m3(size_t(n) * size_t(n_embd) * 4ULL),
            d_fo_m4(size_t(n) * size_t(n_embd) * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        if (unchunked) g::metal::prof_reset();
        auto time_fn = [&](auto&& fn, Buffer& out_buf) -> double {
            ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
            fn();
            ck(g::stream_synchronize(s));
            constexpr int kIters = 5;
            std::vector<double> ms_v;
            ms_v.reserve(kIters);
            for (int it = 0; it < kIters; ++it) {
                ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
                ck(g::stream_synchronize(s));
                auto t0 = std::chrono::steady_clock::now();
                fn();
                ck(g::stream_synchronize(s));
                auto t1 = std::chrono::steady_clock::now();
                ms_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms_v.begin(), ms_v.end());
            return ms_v[kIters / 2];
        };

        const double ms_leg = time_fn([&] {
            legacy.run(pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                       pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                       d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_ref.as(), s, unchunked);
        }, d_fo_ref);

        const double ms_m1 = time_fn([&] {
            md::moe_mpp_a10_run_mode(1, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m1.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m1);

        const double ms_m2 = time_fn([&] {
            md::moe_mpp_a10_run_mode(2, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m2.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m2);

        const double ms_m3 = time_fn([&] {
            md::moe_mpp_a10_run_mode(3, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m3.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m3);

        const double ms_m4 = time_fn([&] {
            md::moe_mpp_a10_run_mode(4, pool.d_table->as<const void*>(), kT_Q4_K, kT_Q6_K,
                                     pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                                     d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m4.as(), s,
                                     nullptr, true, unchunked, false);
        }, d_fo_m4);

        auto h_ref = d_fo_ref.read(size_t(n) * size_t(n_embd));
        auto h_m1  = d_fo_m1.read(size_t(n) * size_t(n_embd));
        auto h_m2  = d_fo_m2.read(size_t(n) * size_t(n_embd));
        auto h_m3  = d_fo_m3.read(size_t(n) * size_t(n_embd));
        auto h_m4  = d_fo_m4.read(size_t(n) * size_t(n_embd));
        auto acc1  = measure_accuracy(h_m1, h_ref);
        auto acc2  = measure_accuracy(h_m2, h_ref);
        auto acc3  = measure_accuracy(h_m3, h_ref);
        auto acc4  = measure_accuracy(h_m4, h_ref);
        std::printf("  legacy moe_mpp_tg        : %7.3f ms (1.00x)\n", ms_leg);
        std::printf("  mode=1 8xSG tg x tg      : %7.3f ms (%.2fx vs legacy) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m1, ms_leg / ms_m1, acc1.cos, acc1.rel_l2, acc1.max_abs);
        std::printf("  mode=2 8xSG dev x tg     : %7.3f ms (%.2fx vs legacy, %.2fx vs mode1) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m2, ms_leg / ms_m2, ms_m1 / ms_m2, acc2.cos, acc2.rel_l2, acc2.max_abs);
        std::printf("  mode=3 slc i8 (raw Q6_K) : %7.3f ms (%.2fx vs legacy, %.2fx vs mode2) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m3, ms_leg / ms_m3, ms_m2 / ms_m3, acc3.cos, acc3.rel_l2, acc3.max_abs);
        std::printf("  mode=4 slc4 i8 (raw Q6K) : %7.3f ms (%.2fx vs legacy, %.2fx vs mode3) | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m4, ms_leg / ms_m4, ms_m3 / ms_m4, acc4.cos, acc4.rel_l2, acc4.max_abs);
        if (unchunked && g::metal::prof_level() >= 1) {
            g::metal::prof_report(stderr);
            g::metal::prof_reset();
        }
        p::metal_moe_mpp_a10_release_scratch(s);
    }
}

int test_q3_iq4_parity(g::Stream s) {
    int bad = 0;
    p::metal_moe_mpp_a10_set_q3_override(1);
    md::set_moe_mpp_a10_i8_min_n_for_test(1);

    // A. Fast n_sb == 8 (GU) / n_sb == 2 (Down) shape (n_embd=2048, n_ff=512, n_exp=256, n_used=8):
    //    all 6 required pure + mixed pairs across ALL 4 modes (1=tg, 2=dev, 3=slc_i8, 4=slc4_i8),
    //    covering fallback small n=63 + invalid expert, single-slot SLC n=256 (add=0, xn_h_pre, clamp=7.0),
    //    and double-buffered SLC n=512 (add=1, fp32 xn).
    const struct { int gu; int dn; const char* name; } q3_pairs[] = {
        {kT_Q3_K,    kT_Q3_K,    "Q3K+Q3K"},
        {kT_IQ3_XXS, kT_IQ3_XXS, "IQ3XXS+IQ3XXS"},
        {kT_IQ3_S,   kT_IQ3_S,   "IQ3S+IQ3S"},
        {kT_IQ4_XS,  kT_IQ4_XS,  "IQ4XS+IQ4XS"},
        {kT_Q3_K,    kT_IQ4_XS,  "Q3K+IQ4XS"},
        {kT_IQ3_S,   kT_Q4_K,    "IQ3S+Q4K"},
    };
    for (int pi = 0; pi < 6; ++pi) {
        ExpertPool pool;
        pool.init(q3_pairs[pi].gu, q3_pairs[pi].dn, 256, 2048, 512, /*distinct=*/6,
                  91000ULL + uint64_t(pi) * 1000ULL);
        char tag63[96], tag256[96], tag512[96];
        std::snprintf(tag63,  sizeof(tag63),  "%s zipf n=63(inv)",             q3_pairs[pi].name);
        std::snprintf(tag256, sizeof(tag256), "%s zipf n=256(h16,clamp7,add0)", q3_pairs[pi].name);
        std::snprintf(tag512, sizeof(tag512), "%s zipf n=512(ec=1,2s)",         q3_pairs[pi].name);
        bad += run_parity_case(s, pool, 63,  8, 0.0f, true,  false, true,  92000ULL + uint64_t(pi) * 200ULL + 1ULL, tag63);
        bad += run_parity_case(s, pool, 256, 8, 7.0f, false, true,  true,  92000ULL + uint64_t(pi) * 200ULL + 2ULL, tag256);
        bad += run_parity_case(s, pool, 512, 8, 0.0f, true,  false, false, 92000ULL + uint64_t(pi) * 200ULL + 3ULL, tag512, /*unchunked=*/true);
    }

    // Q3_K GU + planar Q6_K_N8 Down interop across all 4 modes.
    {
        ExpertPool pool_q3_n8;
        pool_q3_n8.init(kT_Q3_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/4, 93500ULL, /*use_planar_q6_n8=*/true);
        bad += run_parity_case(s, pool_q3_n8, 256, 8, 7.0f, true, true, true, 93510ULL,
                               "Q3K+Q6K_N8 zipf n=256(h16,clamp7,inv)");
    }

    // B. Generic 2-pass n_sb != 8 / 2 shape (n_embd=768 [n_sb=3], n_ff=256 [n_sb=1], ne=37, n=256):
    //    2*n_ff < n_embd exercises a10_sb_amax_4th + a10_sb_quant_4th + slc4_dyn + 2B/8B non-16B-aligned row strides!
    const struct { int t; const char* name; bool add; bool h16; float clamp; } gen_cases[] = {
        {kT_Q3_K,    "Q3K+Q3K",       true,  false, 0.0f},
        {kT_IQ3_XXS, "IQ3XXS+IQ3XXS", false, true,  7.0f},
        {kT_IQ3_S,   "IQ3S+IQ3S",     true,  false, 0.0f},
        {kT_IQ4_XS,  "IQ4XS+IQ4XS",   false, true,  7.0f},
    };
    for (int gi = 0; gi < 4; ++gi) {
        ExpertPool pool;
        pool.init(gen_cases[gi].t, gen_cases[gi].t, /*ne=*/37, /*embd=*/768, /*ff=*/256, /*distinct=*/4,
                  94000ULL + uint64_t(gi) * 500ULL);
        char tag[112];
        std::snprintf(tag, sizeof(tag), "generic_2pass(768,256) %s add=%d h16=%d",
                      gen_cases[gi].name, int(gen_cases[gi].add), int(gen_cases[gi].h16));
        bad += run_parity_case(s, pool, 256, 8, gen_cases[gi].clamp, gen_cases[gi].add,
                               gen_cases[gi].h16, /*include_invalid=*/true,
                               94500ULL + uint64_t(gi) * 500ULL, tag, /*unchunked=*/true);
    }

    // C. Generic (2*n_ff >= n_embd) FP16 fallback shape (n_embd=1024 [n_sb=4], n_ff=768 [n_sb=3], ne=37, n=128):
    //    verifies FP16 modes 1/2 with odd Down n_sb=3 and clean mode 3/4 FP16 fallback.
    {
        ExpertPool pool_fb;
        pool_fb.init(kT_Q3_K, kT_IQ4_XS, /*ne=*/37, /*embd=*/1024, /*ff=*/768, /*distinct=*/4, 96000ULL);
        bad += run_parity_case(s, pool_fb, 128, 8, 7.0f, false, true, true, 96100ULL,
                               "generic_fb(1024,768) Q3K+IQ4XS", /*unchunked=*/true);
    }

    // D. Hostile superblock scale d check across {Q3_K, IQ3_XXS, IQ3_S, IQ4_XS} on BOTH mode=2 (FP16 fast_math)
    //    and mode=4 (INT8 SLC4, covering both fast 1-pass 2048x512 and generic 2-pass 768x256):
    //    qNaN (0x7E00), +Inf (0x7C00), -Inf (0xFC00), FP16 min-subnormal (0x0001), FP16 max-finite (0x7BFF),
    //    all-zero row, and mixed hostile/finite superblocks must produce 0 non-finite outputs.
    {
        const struct { int t; size_t sb_b; size_t d_off; const char* name; } hostile_fmts[] = {
            {kT_Q3_K,    110, 108, "Q3_K"},
            {kT_IQ3_XXS,  98,   0, "IQ3_XXS"},
            {kT_IQ3_S,   110,   0, "IQ3_S"},
            {kT_IQ4_XS,  136,   0, "IQ4_XS"},
        };
        const struct { int embd; int ff; const char* tag; } hostile_shapes[] = {
            {2048, 512, "1pass(2048,512)"},
            { 768, 256, "2pass(768,256)"},
        };
        constexpr int n = 256, n_exp = 8, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, n_exp, n_used, 96500ULL, ids, wts, false);
        Buffer d_ids(ids.size() * sizeof(int32_t));
        d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
        Buffer d_wts(wts);

        const uint16_t d_base = 0x2E66u;  // ~0.05 in FP16
        const uint16_t d_rows[5] = {0x7E00u, 0x7C00u, 0xFC00u, 0x0001u, 0x7BFFu};  // qNaN, +Inf, -Inf, subnorm, max-f16
        const uint16_t d_mix[5]  = {0x7E00u, 0x7C00u, 0xFC00u, 0x0001u, 0x2E66u};
        auto put_u16 = [](uint8_t* dst, uint16_t v) { std::memcpy(dst, &v, 2); };
        auto poison_mat = [&](uint8_t* mat, int rows, int cols, size_t sb_b, size_t d_off) {
            const int n_sb = cols / 256;
            const size_t rb = size_t(n_sb) * sb_b;
            std::memset(mat, 0x5A, size_t(rows) * rb);
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = mat + size_t(r) * rb;
                if (r == 5) {
                    std::memset(rp, 0, rb);  // all-zero row
                    continue;
                }
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint16_t dv = d_base;
                    if (r < 5)       dv = d_rows[r];
                    else if (r == 6) dv = d_mix[sb % 5];
                    put_u16(rp + size_t(sb) * sb_b + d_off, dv);
                }
            }
        };

        for (const auto& sh : hostile_shapes) {
            auto xn = rand_vec(size_t(n) * size_t(sh.embd), 0.75f, 96600ULL + uint64_t(sh.embd));
            Buffer d_xn(xn);
            Buffer d_fo(size_t(n) * size_t(sh.embd) * sizeof(float));
            for (const auto& hf : hostile_fmts) {
                const size_t gu_b = q::row_bytes(hf.t, sh.embd) * size_t(sh.ff);
                const size_t dn_b = q::row_bytes(hf.t, sh.ff) * size_t(sh.embd);
                const size_t up_off = gu_b;
                const size_t dn_off = 2ULL * gu_b;
                std::vector<uint8_t> blob(dn_off + dn_b, 0);
                poison_mat(blob.data(),          sh.ff,   sh.embd, hf.sb_b, hf.d_off);
                poison_mat(blob.data() + up_off, sh.ff,   sh.embd, hf.sb_b, hf.d_off);
                poison_mat(blob.data() + dn_off, sh.embd, sh.ff,   hf.sb_b, hf.d_off);
                Buffer d_blob(blob.size());
                d_blob.put(blob.data(), blob.size());
                std::vector<const void*> h_tab(size_t(n_exp), d_blob.ptr);
                Buffer d_tab(size_t(n_exp) * sizeof(void*));
                d_tab.put(h_tab.data(), size_t(n_exp) * sizeof(void*));
                ck(g::metal::register_indirect(d_tab.ptr, h_tab.data(), h_tab.size()));

                for (int mode : {2, 4}) {
                    ck(g::memset_async(d_fo.ptr, 0, size_t(n) * size_t(sh.embd) * sizeof(float), s));
                    const bool ok = md::moe_mpp_a10_run_mode(
                        mode, d_tab.as<const void*>(), hf.t, hf.t, up_off, dn_off, n_exp, n_used,
                        sh.embd, sh.ff, n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(),
                        s, nullptr, /*add_to_out=*/false, /*unchunked=*/true, false);
                    ck(g::stream_synchronize(s));
                    auto out = d_fo.read(size_t(n) * size_t(sh.embd));
                    int nf = 0;
                    for (float v : out) if (!std::isfinite(v)) ++nf;
                    const bool pass = ok && nf == 0;
                    std::printf("%s hostile_d %s %s mode=%d: ok=%d non_finite=%d\n",
                                pass ? "PASS" : "FAIL", hf.name, sh.tag, mode, int(ok), nf);
                    if (!pass) ++bad;
                }
            }
        }
    }

    md::set_moe_mpp_a10_i8_min_n_for_test(-1);
    p::metal_moe_mpp_a10_set_q3_override(-1);
    p::metal_moe_mpp_a10_release_scratch(s);
    return bad;
}

int test_q2_iq2_parity(g::Stream s) {
    int bad = 0;
    p::metal_moe_mpp_a10_set_q3_override(1);
    md::set_moe_mpp_a10_i8_min_n_for_test(1);

    // A. Qwen4 shape (n_embd=2048, n_ff=512, n_exp=256, n_used=8): pure + mixed Q2/IQ2/IQ3/Q4_K pairs across modes 1..4.
    const struct { int gu; int dn; const char* name; } q2_pairs[] = {
        {kT_Q2_K,    kT_Q2_K,    "Q2K+Q2K"},
        {kT_IQ2_XXS, kT_IQ2_XXS, "IQ2XXS+IQ2XXS"},
        {kT_IQ2_XS,  kT_IQ2_XS,  "IQ2XS+IQ2XS"},
        {kT_IQ2_S,   kT_IQ2_S,   "IQ2S+IQ2S"},
        {kT_IQ2_XS,  kT_IQ2_S,   "IQ2XS+IQ2S"},
        {kT_IQ2_S,   kT_IQ3_XXS, "IQ2S+IQ3XXS"},
        {kT_IQ2_XS,  kT_Q4_K,    "IQ2XS+Q4K"},
        {kT_Q4_K,    kT_IQ2_S,   "Q4K+IQ2S"},
    };
    for (int pi = 0; pi < 8; ++pi) {
        ExpertPool pool;
        pool.init(q2_pairs[pi].gu, q2_pairs[pi].dn, 256, 2048, 512, /*distinct=*/6,
                  191000ULL + uint64_t(pi) * 1000ULL);
        char tag63[96], tag256[96], tag512[96];
        std::snprintf(tag63,  sizeof(tag63),  "%s zipf n=63(inv)",             q2_pairs[pi].name);
        std::snprintf(tag256, sizeof(tag256), "%s zipf n=256(h16,clamp7,add0)", q2_pairs[pi].name);
        std::snprintf(tag512, sizeof(tag512), "%s zipf n=512(ec=1,2s)",         q2_pairs[pi].name);
        bad += run_parity_case(s, pool, 63,  8, 0.0f, true,  false, true,  192000ULL + uint64_t(pi) * 200ULL + 1ULL, tag63);
        bad += run_parity_case(s, pool, 256, 8, 7.0f, false, true,  true,  192000ULL + uint64_t(pi) * 200ULL + 2ULL, tag256);
        bad += run_parity_case(s, pool, 512, 8, 0.0f, true,  false, false, 192000ULL + uint64_t(pi) * 200ULL + 3ULL, tag512, /*unchunked=*/true);
    }

    // B. Generic 2-pass shape (n_embd=768 [n_sb=3], n_ff=256 [n_sb=1], ne=37, n=256): exercises a10_sb_amax_4th + slc4_dyn + 2B strides.
    const struct { int t; const char* name; bool add; bool h16; float clamp; } gen_q2[] = {
        {kT_Q2_K,    "Q2K+Q2K",       true,  false, 0.0f},
        {kT_IQ2_XXS, "IQ2XXS+IQ2XXS", false, true,  7.0f},
        {kT_IQ2_XS,  "IQ2XS+IQ2XS",   true,  false, 0.0f},
        {kT_IQ2_S,   "IQ2S+IQ2S",     false, true,  7.0f},
    };
    for (int gi = 0; gi < 4; ++gi) {
        ExpertPool pool;
        pool.init(gen_q2[gi].t, gen_q2[gi].t, /*ne=*/37, /*embd=*/768, /*ff=*/256, /*distinct=*/4,
                  194000ULL + uint64_t(gi) * 500ULL);
        char tag[112];
        std::snprintf(tag, sizeof(tag), "generic_2pass(768,256) %s add=%d h16=%d",
                      gen_q2[gi].name, int(gen_q2[gi].add), int(gen_q2[gi].h16));
        bad += run_parity_case(s, pool, 256, 8, gen_q2[gi].clamp, gen_q2[gi].add,
                               gen_q2[gi].h16, /*include_invalid=*/true,
                               194500ULL + uint64_t(gi) * 500ULL, tag, /*unchunked=*/true);
    }

    // C. Hostile superblock scale d/dmin (qNaN, +Inf, -Inf, subnormal, max-f16, all-zero) across Q2/IQ2 in mode=2 & mode=4.
    {
        const struct { int t; size_t sb_b; size_t d_off; bool has_dmin; const char* name; } hostile_fmts[] = {
            {kT_Q2_K,    84, 80, true,  "Q2_K"},
            {kT_IQ2_XXS, 66,  0, false, "IQ2_XXS"},
            {kT_IQ2_XS,  74,  0, false, "IQ2_XS"},
            {kT_IQ2_S,   82,  0, false, "IQ2_S"},
        };
        const struct { int embd; int ff; const char* tag; } hostile_shapes[] = {
            {2048, 512, "1pass(2048,512)"},
            { 768, 256, "2pass(768,256)"},
        };
        constexpr int n = 256, n_exp = 8, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, n_exp, n_used, 196500ULL, ids, wts, false);
        Buffer d_ids(ids.size() * sizeof(int32_t));
        d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
        Buffer d_wts(wts);

        const uint16_t d_base = 0x2E66u;
        const uint16_t d_rows[5] = {0x7E00u, 0x7C00u, 0xFC00u, 0x0001u, 0x7BFFu};
        const uint16_t d_mix[5]  = {0x7E00u, 0x7C00u, 0xFC00u, 0x0001u, 0x2E66u};
        auto put_u16 = [](uint8_t* dst, uint16_t v) { std::memcpy(dst, &v, 2); };
        auto poison_mat = [&](uint8_t* mat, int rows, int cols, size_t sb_b, size_t d_off, bool has_dmin) {
            const int n_sb = cols / 256;
            const size_t rb = size_t(n_sb) * sb_b;
            std::memset(mat, 0x5A, size_t(rows) * rb);
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = mat + size_t(r) * rb;
                if (r == 5) {
                    std::memset(rp, 0, rb);
                    continue;
                }
                for (int sb = 0; sb < n_sb; ++sb) {
                    uint16_t dv = d_base;
                    if (r < 5)       dv = d_rows[r];
                    else if (r == 6) dv = d_mix[sb % 5];
                    put_u16(rp + size_t(sb) * sb_b + d_off, dv);
                    if (has_dmin) put_u16(rp + size_t(sb) * sb_b + d_off + 2u, dv);
                }
            }
        };

        for (const auto& sh : hostile_shapes) {
            auto xn = rand_vec(size_t(n) * size_t(sh.embd), 0.75f, 196600ULL + uint64_t(sh.embd));
            Buffer d_xn(xn);
            Buffer d_fo(size_t(n) * size_t(sh.embd) * sizeof(float));
            for (const auto& hf : hostile_fmts) {
                const size_t gu_b = q::row_bytes(hf.t, sh.embd) * size_t(sh.ff);
                const size_t dn_b = q::row_bytes(hf.t, sh.ff) * size_t(sh.embd);
                const size_t up_off = gu_b;
                const size_t dn_off = 2ULL * gu_b;
                std::vector<uint8_t> blob(dn_off + dn_b, 0);
                poison_mat(blob.data(),          sh.ff,   sh.embd, hf.sb_b, hf.d_off, hf.has_dmin);
                poison_mat(blob.data() + up_off, sh.ff,   sh.embd, hf.sb_b, hf.d_off, hf.has_dmin);
                poison_mat(blob.data() + dn_off, sh.embd, sh.ff,   hf.sb_b, hf.d_off, hf.has_dmin);
                Buffer d_blob(blob.size());
                d_blob.put(blob.data(), blob.size());
                std::vector<const void*> h_tab(size_t(n_exp), d_blob.ptr);
                Buffer d_tab(size_t(n_exp) * sizeof(void*));
                d_tab.put(h_tab.data(), size_t(n_exp) * sizeof(void*));
                ck(g::metal::register_indirect(d_tab.ptr, h_tab.data(), h_tab.size()));

                for (int mode : {2, 4}) {
                    ck(g::memset_async(d_fo.ptr, 0, size_t(n) * size_t(sh.embd) * sizeof(float), s));
                    const bool ok = md::moe_mpp_a10_run_mode(
                        mode, d_tab.as<const void*>(), hf.t, hf.t, up_off, dn_off, n_exp, n_used,
                        sh.embd, sh.ff, n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(),
                        s, nullptr, /*add_to_out=*/false, /*unchunked=*/true, false);
                    ck(g::stream_synchronize(s));
                    auto out = d_fo.read(size_t(n) * size_t(sh.embd));
                    int nf = 0;
                    for (float v : out) if (!std::isfinite(v)) ++nf;
                    const bool pass = ok && nf == 0;
                    std::printf("%s hostile_d %s %s mode=%d: ok=%d non_finite=%d\n",
                                pass ? "PASS" : "FAIL", hf.name, sh.tag, mode, int(ok), nf);
                    if (!pass) ++bad;
                }
            }
        }
    }

    md::set_moe_mpp_a10_i8_min_n_for_test(-1);
    p::metal_moe_mpp_a10_set_q3_override(-1);
    p::metal_moe_mpp_a10_release_scratch(s);
    return bad;
}

int run_bench_q3(g::Stream s) {
    int bad = 0;
    constexpr int n = 4096, n_embd = 2048, n_ff = 512, n_exp = 256, n_used = 8;
    p::metal_moe_mpp_a10_set_q3_override(1);
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);

    auto xn = rand_vec(size_t(n) * size_t(n_embd), 0.75f, 97001ULL);
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_zipf_routing(n, n_exp, n_used, 97002ULL, ids, wts, false);

    Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts),
        d_fo_ref(size_t(n) * size_t(n_embd) * 4ULL),
        d_fo_m2(size_t(n) * size_t(n_embd) * 4ULL),
        d_fo_m4(size_t(n) * size_t(n_embd) * 4ULL);
    d_ids.put(ids.data(), ids.size() * 4ULL);

    LegacyMoeBench legacy;
    auto time_fn = [&](auto&& fn, Buffer& out_buf) -> double {
        ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
        fn();
        ck(g::stream_synchronize(s));
        constexpr int kIters = 5;
        std::vector<double> ms_v;
        ms_v.reserve(kIters);
        for (int it = 0; it < kIters; ++it) {
            ck(g::memset_async(out_buf.ptr, 0, size_t(n) * size_t(n_embd) * 4ULL, s));
            ck(g::stream_synchronize(s));
            auto t0 = std::chrono::steady_clock::now();
            fn();
            ck(g::stream_synchronize(s));
            auto t1 = std::chrono::steady_clock::now();
            ms_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms_v.begin(), ms_v.end());
        return ms_v[kIters / 2];
    };

    const struct { int gu; int dn; const char* name; } bench_pairs[] = {
        {kT_IQ3_XXS, kT_IQ3_XXS, "IQ3_XXS+IQ3_XXS"},
        {kT_IQ3_S,   kT_IQ3_S,   "IQ3_S+IQ3_S"},
        {kT_Q3_K,    kT_Q3_K,    "Q3_K+Q3_K"},
        {kT_Q3_K,    kT_IQ4_XS,  "Q3_K+IQ4_XS"},
    };
    for (int pi = 0; pi < 4; ++pi) {
        ExpertPool pool;
        pool.init(bench_pairs[pi].gu, bench_pairs[pi].dn, n_exp, n_embd, n_ff, /*distinct=*/32,
                  98000ULL + uint64_t(pi) * 100ULL);
        std::printf("\n=== Apple10 MoE Q3/IQ4 Prefill Benchmark [%s] (n=%d, embd=%d, ff=%d, exp=%d, used=%d) ===\n",
                    bench_pairs[pi].name, n, n_embd, n_ff, n_exp, n_used);
        g::metal::prof_reset();

        const double ms_leg = time_fn([&] {
            legacy.run(pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                       pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                       d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_ref.as(), s, /*unchunked=*/true);
        }, d_fo_ref);

        bool ok_m2 = true;
        const double ms_m2 = time_fn([&] {
            ok_m2 = ok_m2 && md::moe_mpp_a10_run_mode(
                2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m2.as(), s,
                nullptr, true, /*unchunked=*/true, false);
        }, d_fo_m2);

        bool ok_m4 = true;
        const double ms_m4 = time_fn([&] {
            ok_m4 = ok_m4 && md::moe_mpp_a10_run_mode(
                4, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, n_exp, n_used, n_embd, n_ff, n, 0.0f,
                d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo_m4.as(), s,
                nullptr, true, /*unchunked=*/true, false);
        }, d_fo_m4);

        auto h_ref = d_fo_ref.read(size_t(n) * size_t(n_embd));
        auto h_m2  = d_fo_m2.read(size_t(n) * size_t(n_embd));
        auto h_m4  = d_fo_m4.read(size_t(n) * size_t(n_embd));
        auto acc2  = measure_accuracy(h_m2, h_ref);
        auto acc4  = measure_accuracy(h_m4, h_ref);
        std::printf("  legacy moe_mpp_tg        : %7.3f ms (1.00x)\n", ms_leg);
        std::printf("  mode=2 8xSG dev x tg     : %7.3f ms (%.2fx vs legacy) [%s] | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m2, ms_leg / ms_m2, ok_m2 ? "OK" : "FAIL", acc2.cos, acc2.rel_l2, acc2.max_abs);
        std::printf("  mode=4 slc4 i8           : %7.3f ms (%.2fx vs legacy, %.2fx vs mode2) [%s] | vs legacy: cos=%.6f rel_l2=%.5f max_abs=%.5f\n",
                    ms_m4, ms_leg / ms_m4, ms_m2 / ms_m4, ok_m4 ? "OK" : "FAIL", acc4.cos, acc4.rel_l2, acc4.max_abs);
        if (!ok_m2 || !ok_m4) ++bad;
        if (g::metal::prof_level() >= 1) {
            g::metal::prof_report(stderr);
            g::metal::prof_reset();
        }
        p::metal_moe_mpp_a10_release_scratch(s);
    }

    p::metal_moe_mpp_a10_set_q3_override(-1);
    return bad;
}

int test_gu_f16_tn16_parity(g::Stream s) {
    struct Tn16Guard {
        ~Tn16Guard() {
            md::set_metal_moe_gu_f16_k256_for_test(-1);
            md::set_metal_moe_gu_f16_tn16_for_test(-1);
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            p::metal_moe_mpp_a10_set_q3_override(-1);
        }
    } guard;
    md::set_metal_moe_gu_f16_k256_for_test(0);

    g::DeviceProp prop{};
    const bool is_small_mem = (g::get_device_properties(&prop, 0) == g::kSuccess &&
                               prop.totalGlobalMem <= (size_t(24) << 30));
    auto expected_chunks_for = [&](int n, int n_used, bool unchunked) -> uint64_t {
        const int max_by_ent = std::max(1, 65536 / std::max(1, n_used));
        const int max_n = (!unchunked && is_small_mem) ? std::min(256, max_by_ent) : max_by_ent;
        return uint64_t((n + max_n - 1) / max_n);
    };
    auto gu_tn16_supported = [](int t) -> bool {
        return t == kT_Q4_K || t == kT_Q5_K || t == kT_Q6_K || t == kT_Q8_0;
    };

    int bad = 0;
    auto run_cmp = [&](const ExpertPool& pool, int mode, int n, int n_used,
                       const std::vector<float>& xn, const std::vector<int32_t>& ids,
                       const std::vector<float>& wts, float clamp_limit, bool add_to_out,
                       bool use_xn_h_pre, bool is_outlier, const char* tag) {
        const size_t fo_elems = size_t(n) * size_t(pool.n_embd);
        constexpr size_t kGuardFloats = 512;
        auto fo_init = rand_vec(fo_elems, 0.35f, 91000ULL + uint64_t(n));
        Buffer d_xn(xn);
        Buffer d_ids(ids.size() * sizeof(int32_t));
        d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
        Buffer d_wts(wts);
        Buffer d_fo_base((fo_elems + 2 * kGuardFloats) * sizeof(float));
        Buffer d_fo_tn16((fo_elems + 2 * kGuardFloats) * sizeof(float));

        std::unique_ptr<Buffer> d_xnh;
        if (use_xn_h_pre) {
            std::vector<uint16_t> xnh(xn.size());
            for (size_t i = 0; i < xn.size(); ++i) {
                const _Float16 h = static_cast<_Float16>(std::clamp(xn[i], -65504.0f, 65504.0f));
                std::memcpy(&xnh[i], &h, 2);
            }
            d_xnh = std::make_unique<Buffer>(xnh.size() * 2ULL);
            d_xnh->put(xnh.data(), xnh.size() * 2ULL);
        }

        const uint64_t exp_chunks = expected_chunks_for(n, n_used, /*unchunked=*/false);
        const bool expect_tn16_active = gu_tn16_supported(pool.gu_type);

        auto exec_one = [&](int tn16_ov, Buffer& dst_guarded, std::vector<float>& out_vals, const char* sub) -> bool {
            ck(g::memset_async(dst_guarded.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
            float* fo_ptr = dst_guarded.as<float>() + kGuardFloats;
            ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
            ck(g::stream_synchronize(s));
            md::set_metal_moe_gu_f16_tn16_for_test(tn16_ov);
            const size_t sc_before = md::moe_mpp_a10_scratch_allocated_bytes();
            const uint64_t sync_before = g::metal::stats().host_syncs;
            const uint64_t ind_before = g::metal::indirect_dispatches();
            const bool ok = md::moe_mpp_a10_run_mode(
                mode, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, n_used, pool.n_embd, pool.n_ff,
                n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
                d_wts.as(), fo_ptr, s, use_xn_h_pre ? d_xnh->ptr : nullptr, add_to_out,
                /*unchunked=*/false, pool.planar_q6_n8);
            const uint64_t ind_delta = g::metal::indirect_dispatches() - ind_before;
            const uint64_t sync_after = g::metal::stats().host_syncs;
            const size_t sc_after = md::moe_mpp_a10_scratch_allocated_bytes();
            if (!ok) {
                std::printf("FAIL tn16 %s (%s): run_mode returned false\n", tag, sub);
                ++bad;
                return false;
            }
            const uint64_t want_ind = (tn16_ov != 0 && expect_tn16_active) ? (2ULL * exp_chunks) : 0ULL;
            if (ind_delta != want_ind) {
                std::printf("FAIL tn16 %s (%s): indirect_dispatches delta=%llu, want=%llu (chunks=%llu)\n",
                            tag, sub, (unsigned long long) ind_delta, (unsigned long long) want_ind,
                            (unsigned long long) exp_chunks);
                ++bad;
            }
            if (sc_after == sc_before && sync_after != sync_before) {
                std::printf("FAIL tn16 %s (%s): unexpected host syncs (%llu -> %llu)\n",
                            tag, sub, (unsigned long long) sync_before, (unsigned long long) sync_after);
                ++bad;
            }
            ck(g::stream_synchronize(s));
            auto u8 = dst_guarded.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
            bool guard_ok = true;
            for (size_t i = 0; i < kGuardFloats * 4; ++i) {
                if (u8[i] != 0xFF) { guard_ok = false; break; }
            }
            const size_t tail_off = (kGuardFloats + fo_elems) * 4;
            for (size_t i = tail_off; i < u8.size() && guard_ok; ++i) {
                if (u8[i] != 0xFF) { guard_ok = false; break; }
            }
            if (!guard_ok) {
                std::printf("FAIL tn16 %s (%s): 0xFF guard zone corrupted\n", tag, sub);
                ++bad;
                return false;
            }
            out_vals.resize(fo_elems);
            std::memcpy(out_vals.data(), u8.data() + kGuardFloats * 4, fo_elems * sizeof(float));
            return true;
        };

        std::vector<float> base_v, tn16_v;
        if (!exec_one(0, d_fo_base, base_v, "tn16=0")) return;
        if (!exec_one(1, d_fo_tn16, tn16_v, "tn16=1")) return;

        const AccMetrics m = measure_accuracy(tn16_v, base_v);
        const double max_abs_lim = is_outlier ? 1.0 : 1e-3;
        const double max_rel_lim = is_outlier ? 1e-4 : 1e-4;
        if (m.non_finite != 0 || m.cos < 0.999999 || m.rel_l2 > max_rel_lim || m.max_abs > max_abs_lim) {
            std::printf("FAIL tn16 %s: cos=%.7f rel_l2=%.6f max_abs=%.6f non_finite=%d\n",
                        tag, m.cos, m.rel_l2, m.max_abs, m.non_finite);
            ++bad;
        } else {
            std::printf("PASS tn16 %-44s: cos=%.7f rel_l2=%.6f max_abs=%.6f ind=%llu nf=%d\n",
                        tag, m.cos, m.rel_l2, m.max_abs,
                        (unsigned long long) (expect_tn16_active ? (2ULL * exp_chunks) : 0ULL), m.non_finite);
        }
    };

    // Build deterministic routing hitting exact m_rows = {1, 5, 16, 17, 32, 33, 64, 65, 96, 128} + empty experts
    // in a single n=64 (512 entries) dispatch: sum = 457 <= 512, remainder padded with -1 (invalid).
    auto make_exact_m_routing = [&](int n_exp, int& out_n, std::vector<int32_t>& ids, std::vector<float>& wts,
                                    uint64_t seed) {
        const int counts[] = {1, 5, 16, 17, 32, 33, 64, 65, 96, 128};
        constexpr int n_used = 8;
        out_n = 64;  // 64 * 8 = 512 entries >= 457
        std::vector<int32_t> flat;
        flat.reserve(size_t(out_n) * size_t(n_used));
        int eid = 2;
        for (int c : counts) {
            for (int i = 0; i < c; ++i) flat.push_back(eid);
            eid = (eid + 9) % n_exp;
        }
        while (flat.size() < size_t(out_n) * size_t(n_used)) flat.push_back(-1);
        ids.resize(flat.size());
        wts.resize(flat.size());
        uint64_t st = seed;
        for (int t = 0; t < out_n; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(out_n) + size_t(t)];
                const float w = 0.1f + 0.3f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                wsum += w;
            }
            for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        }
    };

    // 1. All 4 formats (Q4_K, Q5_K, Q6_K, Q8_0): exact m_rows={1,5,16,17,32,33,64,65,96,128} + Zipf n={16,32,96,128,208}.
    const struct { int gu; int dn; bool n8; const char* name; } fmts[] = {
        {kT_Q4_K, kT_Q6_K, false, "Q4K+Q6K"},
        {kT_Q5_K, kT_Q5_K, false, "Q5K+Q5K"},
        {kT_Q6_K, kT_Q4_K, false, "Q6K+Q4K"},
        {kT_Q8_0, kT_Q5_K, false, "Q8_0+Q5K"},
        {kT_Q4_K, kT_Q6_K, true,  "Q4K+Q6K_N8"},
    };
    for (int fi = 0; fi < 5; ++fi) {
        ExpertPool pool;
        pool.init(fmts[fi].gu, fmts[fi].dn, 256, 2048, 512, /*distinct=*/8,
                  92000ULL + uint64_t(fi) * 1000ULL, fmts[fi].n8);
        int en = 0;
        std::vector<int32_t> eids;
        std::vector<float> ewts;
        make_exact_m_routing(pool.n_exp, en, eids, ewts, 93000ULL + uint64_t(fi));
        auto exn = rand_vec(size_t(en) * size_t(pool.n_embd), 0.75f, 93100ULL + uint64_t(fi));
        char tag[96];
        std::snprintf(tag, sizeof(tag), "%s exact_m(1..128) clamp=0", fmts[fi].name);
        run_cmp(pool, 2, en, 8, exn, eids, ewts, 0.0f, true, false, false, tag);

        std::snprintf(tag, sizeof(tag), "%s exact_m(1..128) clamp=7 add=0 h16", fmts[fi].name);
        run_cmp(pool, 2, en, 8, exn, eids, ewts, 7.0f, false, true, false, tag);

        const std::vector<int> ns = (fi == 0) ? std::vector<int>{16, 32, 96, 128, 208}
                                              : std::vector<int>{32, 128};
        for (int n : ns) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 94000ULL + uint64_t(fi) * 300ULL + uint64_t(n),
                              ids, wts, /*include_invalid=*/(n == 96));
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.75f, 94500ULL + uint64_t(fi) * 300ULL + uint64_t(n));
            std::snprintf(tag, sizeof(tag), "%s zipf n=%d", fmts[fi].name, n);
            run_cmp(pool, 2, n, 8, xn, ids, wts, 0.0f, true, false, false, tag);
        }

        if (fi == 0) {
            // Outlier stress |x| = 1000.0f (mixed normal + extreme magnitude rows): 0 NaN/Inf + tight parity.
            auto oxn = rand_vec(size_t(en) * size_t(pool.n_embd), 0.5f, 95001ULL);
            for (size_t i = 0; i < oxn.size(); i += 7) {
                oxn[i] = ((i & 1u) == 0u) ? 1000.0f : -1000.0f;
            }
            run_cmp(pool, 2, en, 8, oxn, eids, ewts, 0.0f, true, false, /*is_outlier=*/true,
                    "Q4K+Q6K outlier |x|=1000 clamp=0");
            run_cmp(pool, 2, en, 8, oxn, eids, ewts, 7.0f, false, true, /*is_outlier=*/true,
                    "Q4K+Q6K outlier |x|=1000 clamp=7 h16");

            // Mode=4 small-batch fallback (n=64 < default min_n=2560 -> eff_mode=2) must also match tightly!
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            run_cmp(pool, 4, en, 8, exn, eids, ewts, 0.0f, true, false, false,
                    "Q4K+Q6K mode4_fallback(n=64)");

            // Edge case: all_tiles == 0 (all expert IDs invalid: half -1, half >= n_expert).
            // Indirect dispatch gy=0 must succeed with 0 Metal error and leave fo zeroed (add=0) or unchanged (add=1).
            const int nz = 32;
            const size_t fo_elems = size_t(nz) * size_t(pool.n_embd);
            auto zxn = rand_vec(fo_elems, 0.75f, 96001ULL);
            auto zfo_init = rand_vec(fo_elems, 0.45f, 96002ULL);
            std::vector<int32_t> zids(size_t(nz) * 8ULL);
            for (size_t i = 0; i < zids.size(); ++i) zids[i] = ((i & 1u) == 0u) ? -1 : (pool.n_exp + 7);
            std::vector<float> zwts(size_t(nz) * 8ULL, 0.125f);
            Buffer d_zxn(zxn), d_zids(zids.size() * 4ULL), d_zwts(zwts), d_zfo(fo_elems * 4ULL);
            d_zids.put(zids.data(), zids.size() * 4ULL);
            md::set_metal_moe_gu_f16_tn16_for_test(1);
            for (bool add : {false, true}) {
                d_zfo.put(zfo_init.data(), fo_elems * 4ULL);
                const uint64_t ind_before = g::metal::indirect_dispatches();
                const bool ok = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    nz, 0.0f, d_zxn.as(), d_zids.as<int32_t>(), d_zwts.as(), d_zfo.as(), s,
                    nullptr, add, false, false);
                const uint64_t ind_delta = g::metal::indirect_dispatches() - ind_before;
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL tn16 all_tiles==0 (add=%d): run_mode returned false\n", int(add));
                    ++bad;
                    continue;
                }
                if (ind_delta != 2ULL) {
                    std::printf("FAIL tn16 all_tiles==0 (add=%d): indirect_dispatches delta=%llu, want=2\n",
                                int(add), (unsigned long long) ind_delta);
                    ++bad;
                }
                auto got = d_zfo.read<float>(fo_elems);
                float max_err = 0.0f;
                int nf = 0;
                for (size_t i = 0; i < fo_elems; ++i) {
                    const float exp_v = add ? zfo_init[i] : 0.0f;
                    if (!std::isfinite(got[i])) { ++nf; continue; }
                    max_err = std::max(max_err, std::fabs(got[i] - exp_v));
                }
                if (nf != 0 || max_err != 0.0f) {
                    std::printf("FAIL tn16 all_tiles==0 (add=%d): max_err=%.6f nf=%d\n", int(add), max_err, nf);
                    ++bad;
                } else {
                    std::printf("PASS tn16 all_tiles==0 (add=%d): exact zero-tile indirect no-op (ind=2)\n", int(add));
                }
            }

            // Back-to-back unsynchronized varying-n burst (n1=96 then n2=16 on the same stream, ZERO host sync
            // between calls): exercises varying meta buffer offsets within the shared scratch slab & RAW/WAW tracking.
            {
                const int n1 = 96, n2 = 16;
                std::vector<int32_t> ids1, ids2;
                std::vector<float> wts1, wts2;
                make_zipf_routing(n1, pool.n_exp, 8, 96501ULL, ids1, wts1, true);
                make_zipf_routing(n2, pool.n_exp, 8, 96502ULL, ids2, wts2, false);
                auto xn1 = rand_vec(size_t(n1) * size_t(pool.n_embd), 0.75f, 96503ULL);
                auto xn2 = rand_vec(size_t(n2) * size_t(pool.n_embd), 0.75f, 96504ULL);
                Buffer d_xn1(xn1), d_xn2(xn2);
                Buffer d_ids1(ids1.size() * 4ULL), d_ids2(ids2.size() * 4ULL);
                d_ids1.put(ids1.data(), ids1.size() * 4ULL);
                d_ids2.put(ids2.data(), ids2.size() * 4ULL);
                Buffer d_wts1(wts1), d_wts2(wts2);
                Buffer d_b1(size_t(n1) * size_t(pool.n_embd) * 4ULL), d_b2(size_t(n2) * size_t(pool.n_embd) * 4ULL);
                Buffer d_t1(size_t(n1) * size_t(pool.n_embd) * 4ULL), d_t2(size_t(n2) * size_t(pool.n_embd) * 4ULL);

                md::set_metal_moe_gu_f16_tn16_for_test(0);
                const uint64_t b_ind0 = g::metal::indirect_dispatches();
                const bool ok_b1 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n1, 0.0f, d_xn1.as(), d_ids1.as<int32_t>(), d_wts1.as(), d_b1.as(), s,
                    nullptr, false, false, false);
                const bool ok_b2 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n2, 0.0f, d_xn2.as(), d_ids2.as<int32_t>(), d_wts2.as(), d_b2.as(), s,
                    nullptr, false, false, false);
                const uint64_t b_ind = g::metal::indirect_dispatches() - b_ind0;
                ck(g::stream_synchronize(s));

                md::set_metal_moe_gu_f16_tn16_for_test(1);
                const size_t sc0 = md::moe_mpp_a10_scratch_allocated_bytes();
                const uint64_t sync0 = g::metal::stats().host_syncs;
                const uint64_t t_ind0 = g::metal::indirect_dispatches();
                const bool ok_t1 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n1, 0.0f, d_xn1.as(), d_ids1.as<int32_t>(), d_wts1.as(), d_t1.as(), s,
                    nullptr, false, false, false);
                const bool ok_t2 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n2, 0.0f, d_xn2.as(), d_ids2.as<int32_t>(), d_wts2.as(), d_t2.as(), s,
                    nullptr, false, false, false);
                const uint64_t t_ind = g::metal::indirect_dispatches() - t_ind0;
                const uint64_t sync1 = g::metal::stats().host_syncs;
                const size_t sc1 = md::moe_mpp_a10_scratch_allocated_bytes();
                ck(g::stream_synchronize(s));

                if (!ok_b1 || !ok_b2 || !ok_t1 || !ok_t2 || b_ind != 0ULL || t_ind != 4ULL ||
                    (sc1 == sc0 && sync1 != sync0)) {
                    std::printf("FAIL tn16 unsync_burst(96+16): ok=%d%d%d%d b_ind=%llu t_ind=%llu sync=%llu->%llu\n",
                                int(ok_b1), int(ok_b2), int(ok_t1), int(ok_t2),
                                (unsigned long long) b_ind, (unsigned long long) t_ind,
                                (unsigned long long) sync0, (unsigned long long) sync1);
                    ++bad;
                } else {
                    const AccMetrics m1 = measure_accuracy(d_t1.read(size_t(n1) * size_t(pool.n_embd)),
                                                           d_b1.read(size_t(n1) * size_t(pool.n_embd)));
                    const AccMetrics m2 = measure_accuracy(d_t2.read(size_t(n2) * size_t(pool.n_embd)),
                                                           d_b2.read(size_t(n2) * size_t(pool.n_embd)));
                    if (m1.non_finite != 0 || m1.cos < 0.999999 || m1.max_abs > 1e-3 ||
                        m2.non_finite != 0 || m2.cos < 0.999999 || m2.max_abs > 1e-3) {
                        std::printf("FAIL tn16 unsync_burst(96+16): m1(cos=%.7f max=%.6f) m2(cos=%.7f max=%.6f)\n",
                                    m1.cos, m1.max_abs, m2.cos, m2.max_abs);
                        ++bad;
                    } else {
                        std::printf("PASS tn16 %-44s: m1(cos=%.7f max=%.6f) m2(cos=%.7f max=%.6f) ind=4\n",
                                    "Q4K+Q6K unsync_burst(n=96+16)", m1.cos, m1.max_abs, m2.cos, m2.max_abs);
                    }
                }
            }
        }
    }

    // 2. Real multi-chunk splitting on BOTH <=24 GiB Macs (9 chunks) AND >24 GiB Apple10 (2 chunks: 2048 + 16):
    //    n_used=32 -> max_by_ent = 65536/32 = 2048 < n=2064, with varying tail chunk meta offset in shared scratch.
    {
        ExpertPool pool_mc;
        pool_mc.init(kT_Q4_K, kT_Q6_K, /*n_exp=*/64, /*n_embd=*/256, /*n_ff=*/256, /*distinct=*/8, 97001ULL);
        const int n = 2064, n_used = 32;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool_mc.n_exp, n_used, 97002ULL, ids, wts, /*include_invalid=*/true);
        auto xn = rand_vec(size_t(n) * size_t(pool_mc.n_embd), 0.75f, 97003ULL);
        run_cmp(pool_mc, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+Q6K multi_chunk(n=2064,k=32,256x256)");
    }

    // 3. Non-(2048, 512) shape (odd n_sb=3: n_embd=768, n_ff=256) with multi-tile m_rows=129 (128 + 1 split).
    {
        ExpertPool pool_odd;
        pool_odd.init(kT_Q4_K, kT_Q6_K, /*n_exp=*/64, /*n_embd=*/768, /*n_ff=*/256, /*distinct=*/8, 97101ULL);
        const int counts[] = {129, 65, 33, 17, 16, 5, 1};
        const int n = 64, n_used = 8;
        std::vector<int32_t> flat;
        flat.reserve(size_t(n) * size_t(n_used));
        int eid = 5;
        for (int c : counts) {
            for (int i = 0; i < c; ++i) flat.push_back(eid);
            eid = (eid + 6) % pool_odd.n_exp;
        }
        while (flat.size() < size_t(n) * size_t(n_used)) flat.push_back(-1);
        std::vector<int32_t> ids(flat.size());
        std::vector<float> wts(flat.size(), 1.0f / float(n_used));
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            }
        }
        auto xn = rand_vec(size_t(n) * size_t(pool_odd.n_embd), 0.75f, 97102ULL);
        run_cmp(pool_odd, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+Q6K non_qwen(768x256,m=129)");
    }

    // 4. Interaction with STRATA_METAL_PREFILL_A10_MOE_Q3=1:
    //    - Q3_K + Q5_K: gu_type unsupported by TN16 -> falls back to direct gu_f16_dev_q3_K (ind=0).
    //    - Q4_K + IQ3_S: gu_type supported -> TN16 GU + indirect IQ3_S Down (ind=2).
    {
        p::metal_moe_mpp_a10_set_q3_override(1);
        const int n = 64, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, 64, n_used, 97201ULL, ids, wts, /*include_invalid=*/true);
        auto xn = rand_vec(size_t(n) * 512ULL, 0.75f, 97202ULL);

        ExpertPool pool_q3_gu;
        pool_q3_gu.init(kT_Q3_K, kT_Q5_K, /*n_exp=*/64, /*n_embd=*/512, /*n_ff=*/256, /*distinct=*/4, 97210ULL);
        run_cmp(pool_q3_gu, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q3K+Q5K tn16_q3_fallback(ind=0)");

        ExpertPool pool_q3_dn;
        pool_q3_dn.init(kT_Q4_K, kT_IQ3_S, /*n_exp=*/64, /*n_embd=*/512, /*n_ff=*/256, /*distinct=*/4, 97220ULL);
        run_cmp(pool_q3_dn, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+IQ3S tn16_gu_q3_dn(ind=2)");
        p::metal_moe_mpp_a10_set_q3_override(-1);
    }
    return bad;
}

int test_gu_f16_k256_parity(g::Stream s) {
    struct K256Guard {
        ~K256Guard() {
            md::set_metal_moe_gu_f16_k256_for_test(-1);
            md::set_metal_moe_gu_f16_tn16_for_test(-1);
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            p::metal_moe_mpp_a10_set_q3_override(-1);
        }
    } guard;

    g::DeviceProp prop{};
    const bool is_small_mem = (g::get_device_properties(&prop, 0) == g::kSuccess &&
                               prop.totalGlobalMem <= (size_t(24) << 30));
    auto expected_chunks_for = [&](int n, int n_used, bool unchunked) -> uint64_t {
        const int max_by_ent = std::max(1, 65536 / std::max(1, n_used));
        const int max_n = (!unchunked && is_small_mem) ? std::min(256, max_by_ent) : max_by_ent;
        return uint64_t((n + max_n - 1) / max_n);
    };
    auto expected_dispatches_for = [&](int n, int n_used, int n_expert, bool unchunked,
                                       bool k256_active) -> uint64_t {
        const int max_by_ent = std::max(1, 65536 / std::max(1, n_used));
        const int max_n = (!unchunked && is_small_mem) ? std::min(256, max_by_ent) : max_by_ent;
        uint64_t total = 0;
        for (int off = 0; off < n; off += max_n) {
            const int m = std::min(max_n, n - off);
            const uint32_t chunk_ent = uint32_t(int64_t(m) * int64_t(n_used));
            const bool fused = k256_active && (n_expert <= 256) && (chunk_ent <= 2048u);
            total += fused ? 5ULL : 7ULL;
        }
        return total;
    };
    auto gu_k256_supported = [](int t) -> bool {
        return t == kT_Q4_K || t == kT_Q5_K || t == kT_Q6_K || t == kT_Q8_0;
    };

    int bad = 0;
    auto run_cmp = [&](const ExpertPool& pool, int mode, int n, int n_used,
                       const std::vector<float>& xn, const std::vector<int32_t>& ids,
                       const std::vector<float>& wts, float clamp_limit, bool add_to_out,
                       bool use_xn_h_pre, bool is_outlier, const char* tag,
                       bool unchunked = false, int tn16_with_k256 = 0) {
        const size_t fo_elems = size_t(n) * size_t(pool.n_embd);
        constexpr size_t kGuardFloats = 512;
        auto fo_init = rand_vec(fo_elems, 0.35f, 98100ULL + uint64_t(n));
        Buffer d_xn(xn);
        Buffer d_ids(ids.size() * sizeof(int32_t));
        d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
        Buffer d_wts(wts);
        Buffer d_fo_base((fo_elems + 2 * kGuardFloats) * sizeof(float));
        Buffer d_fo_k256((fo_elems + 2 * kGuardFloats) * sizeof(float));

        std::unique_ptr<Buffer> d_xnh;
        if (use_xn_h_pre) {
            std::vector<uint16_t> xnh(xn.size());
            for (size_t i = 0; i < xn.size(); ++i) {
                const _Float16 h = static_cast<_Float16>(std::clamp(xn[i], -65504.0f, 65504.0f));
                std::memcpy(&xnh[i], &h, 2);
            }
            d_xnh = std::make_unique<Buffer>(xnh.size() * 2ULL);
            d_xnh->put(xnh.data(), xnh.size() * 2ULL);
        }

        const uint64_t exp_chunks = expected_chunks_for(n, n_used, unchunked);
        const bool expect_k256_active = gu_k256_supported(pool.gu_type);

        auto exec_one = [&](int k256_ov, int tn16_ov, Buffer& dst_guarded,
                            std::vector<float>& out_vals, const char* sub) -> bool {
            ck(g::memset_async(dst_guarded.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
            float* fo_ptr = dst_guarded.as<float>() + kGuardFloats;
            ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
            ck(g::stream_synchronize(s));
            md::set_metal_moe_gu_f16_k256_for_test(k256_ov);
            md::set_metal_moe_gu_f16_tn16_for_test(tn16_ov);
            const size_t sc_before = md::moe_mpp_a10_scratch_allocated_bytes();
            const uint64_t sync_before = g::metal::stats().host_syncs;
            const uint64_t disp_before = g::metal::stats().dispatches;
            const uint64_t ind_before = g::metal::indirect_dispatches();
            const bool ok = md::moe_mpp_a10_run_mode(
                mode, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, n_used, pool.n_embd, pool.n_ff,
                n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
                d_wts.as(), fo_ptr, s, use_xn_h_pre ? d_xnh->ptr : nullptr, add_to_out,
                unchunked, pool.planar_q6_n8);
            const uint64_t ind_delta = g::metal::indirect_dispatches() - ind_before;
            const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
            const uint64_t sync_after = g::metal::stats().host_syncs;
            const size_t sc_after = md::moe_mpp_a10_scratch_allocated_bytes();
            if (!ok) {
                std::printf("FAIL k256 %s (%s): run_mode returned false\n", tag, sub);
                ++bad;
                return false;
            }
            const uint64_t want_ind = ((k256_ov != 0 || tn16_ov != 0) && expect_k256_active) ? (2ULL * exp_chunks) : 0ULL;
            if (ind_delta != want_ind) {
                std::printf("FAIL k256 %s (%s): indirect_dispatches delta=%llu, want=%llu (chunks=%llu)\n",
                            tag, sub, (unsigned long long) ind_delta, (unsigned long long) want_ind,
                            (unsigned long long) exp_chunks);
                ++bad;
            }
            const uint64_t want_disp = expected_dispatches_for(
                n, n_used, pool.n_exp, unchunked, (k256_ov != 0) && expect_k256_active);
            if (disp_delta != want_disp) {
                std::printf("FAIL k256 %s (%s): dispatches delta=%llu, want=%llu (chunks=%llu)\n",
                            tag, sub, (unsigned long long) disp_delta, (unsigned long long) want_disp,
                            (unsigned long long) exp_chunks);
                ++bad;
            }
            if (sc_after == sc_before && sync_after != sync_before) {
                std::printf("FAIL k256 %s (%s): unexpected host syncs (%llu -> %llu)\n",
                            tag, sub, (unsigned long long) sync_before, (unsigned long long) sync_after);
                ++bad;
            }
            ck(g::stream_synchronize(s));
            auto u8 = dst_guarded.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
            bool guard_ok = true;
            for (size_t i = 0; i < kGuardFloats * 4; ++i) {
                if (u8[i] != 0xFF) { guard_ok = false; break; }
            }
            const size_t tail_off = (kGuardFloats + fo_elems) * 4;
            for (size_t i = tail_off; i < u8.size() && guard_ok; ++i) {
                if (u8[i] != 0xFF) { guard_ok = false; break; }
            }
            if (!guard_ok) {
                std::printf("FAIL k256 %s (%s): 0xFF guard zone corrupted\n", tag, sub);
                ++bad;
                return false;
            }
            out_vals.resize(fo_elems);
            std::memcpy(out_vals.data(), u8.data() + kGuardFloats * 4, fo_elems * sizeof(float));
            return true;
        };

        std::vector<float> base_v, k256_v;
        if (!exec_one(0, 0, d_fo_base, base_v, "k256=0")) return;
        if (!exec_one(1, tn16_with_k256, d_fo_k256, k256_v, tn16_with_k256 ? "k256=1+tn16=1" : "k256=1")) return;

        const AccMetrics m = measure_accuracy(k256_v, base_v);
        // Sequential C0->C1->C2->C3 accumulation matches tn16 parity bounds against 8-SG TN=64 baseline.
        const double max_abs_lim = is_outlier ? 1.0 : 1e-3;
        const double max_rel_lim = 1e-4;
        if (m.non_finite != 0 || m.cos < 0.999999 || m.rel_l2 > max_rel_lim || m.max_abs > max_abs_lim) {
            std::printf("FAIL k256 %s: cos=%.7f rel_l2=%.6f max_abs=%.6f non_finite=%d\n",
                        tag, m.cos, m.rel_l2, m.max_abs, m.non_finite);
            ++bad;
        } else {
            const uint64_t disp_k256 = expected_dispatches_for(n, n_used, pool.n_exp, unchunked, expect_k256_active);
            std::printf("PASS k256 %-46s: cos=%.7f rel_l2=%.6f max_abs=%.6f disp=%llu ind=%llu nf=%d\n",
                        tag, m.cos, m.rel_l2, m.max_abs,
                        (unsigned long long) disp_k256,
                        (unsigned long long) (expect_k256_active ? (2ULL * exp_chunks) : 0ULL), m.non_finite);
        }
    };

    auto make_exact_m_routing = [&](int n_exp, int& out_n, std::vector<int32_t>& ids, std::vector<float>& wts,
                                    uint64_t seed) {
        const int counts[] = {1, 5, 16, 17, 32, 33, 64, 65, 96, 128};
        constexpr int n_used = 8;
        out_n = 64;  // 64 * 8 = 512 entries >= 457 (<= 2048 -> fused 1-TG plan)
        std::vector<int32_t> flat;
        flat.reserve(size_t(out_n) * size_t(n_used));
        int eid = 2;
        for (int c : counts) {
            for (int i = 0; i < c; ++i) flat.push_back(eid);
            eid = (eid + 9) % n_exp;
        }
        while (flat.size() < size_t(out_n) * size_t(n_used)) flat.push_back(-1);
        ids.resize(flat.size());
        wts.resize(flat.size());
        uint64_t st = seed;
        for (int t = 0; t < out_n; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(out_n) + size_t(t)];
                const float w = 0.1f + 0.3f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                wsum += w;
            }
            for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        }
    };

    // 1. All 5 format pairs: exact m_rows={1,5,16,17,32,33,64,65,96,128} + Zipf n={16,32,96,128,208} (fused 1-TG plan)
    //    + Zipf n=300 (unchunked n_ent=2400>2048 -> 3-dispatch plan fallback + k256 GU).
    const struct { int gu; int dn; bool n8; const char* name; } fmts[] = {
        {kT_Q4_K, kT_Q6_K, false, "Q4K+Q6K"},
        {kT_Q5_K, kT_Q5_K, false, "Q5K+Q5K"},
        {kT_Q6_K, kT_Q4_K, false, "Q6K+Q4K"},
        {kT_Q8_0, kT_Q5_K, false, "Q8_0+Q5K"},
        {kT_Q4_K, kT_Q6_K, true,  "Q4K+Q6K_N8"},
    };
    for (int fi = 0; fi < 5; ++fi) {
        ExpertPool pool;
        pool.init(fmts[fi].gu, fmts[fi].dn, 256, 2048, 512, /*distinct=*/8,
                  98200ULL + uint64_t(fi) * 1000ULL, fmts[fi].n8);
        int en = 0;
        std::vector<int32_t> eids;
        std::vector<float> ewts;
        make_exact_m_routing(pool.n_exp, en, eids, ewts, 98300ULL + uint64_t(fi));
        auto exn = rand_vec(size_t(en) * size_t(pool.n_embd), 0.75f, 98400ULL + uint64_t(fi));
        char tag[96];
        std::snprintf(tag, sizeof(tag), "%s exact_m(1..128) clamp=0", fmts[fi].name);
        run_cmp(pool, 2, en, 8, exn, eids, ewts, 0.0f, true, false, false, tag);

        std::snprintf(tag, sizeof(tag), "%s exact_m(1..128) clamp=7 add=0 h16", fmts[fi].name);
        run_cmp(pool, 2, en, 8, exn, eids, ewts, 7.0f, false, true, false, tag);

        const std::vector<int> ns = (fi == 0) ? std::vector<int>{16, 32, 96, 128, 208}
                                              : std::vector<int>{32, 128};
        for (int n : ns) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, pool.n_exp, 8, 98500ULL + uint64_t(fi) * 300ULL + uint64_t(n),
                              ids, wts, /*include_invalid=*/(n == 96));
            auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.75f, 98600ULL + uint64_t(fi) * 300ULL + uint64_t(n));
            std::snprintf(tag, sizeof(tag), "%s zipf n=%d (fused1tg)", fmts[fi].name, n);
            run_cmp(pool, 2, n, 8, xn, ids, wts, 0.0f, true, false, false, tag);
        }

        if (fi == 0) {
            // Exact clamp_limit = +inf check under fast_math (verifies isfinite(a.clamp_limit) guard).
            run_cmp(pool, 2, en, 8, exn, eids, ewts, std::numeric_limits<float>::infinity(),
                    false, false, false, "Q4K+Q6K exact_m(1..128) clamp=inf add=0");

            // Exact n_ent == 2048 upper boundary (n=256, n_used=8, unchunked=true): saturates all 8 loop
            // iterations my_e[0..7]/my_rk[0..7] up to i=2047 in poly_a10_moe_plan_fused_1tg (5 dispatches, ind=2).
            {
                const int n = 256;
                std::vector<int32_t> ids;
                std::vector<float> wts;
                make_zipf_routing(n, pool.n_exp, 8, 98681ULL, ids, wts, /*include_invalid=*/true);
                auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.75f, 98682ULL);
                run_cmp(pool, 2, n, 8, xn, ids, wts, 0.0f, true, false, false,
                        "Q4K+Q6K zipf n=256(n_ent=2048 fused1tg)", /*unchunked=*/true);
            }

            // Zipf n=300 (unchunked n_ent=2400 > 2048 -> 3-dispatch plan fallback + k256 GU).
            {
                const int n = 300;
                std::vector<int32_t> ids;
                std::vector<float> wts;
                make_zipf_routing(n, pool.n_exp, 8, 98701ULL, ids, wts, /*include_invalid=*/true);
                auto xn = rand_vec(size_t(n) * size_t(pool.n_embd), 0.75f, 98702ULL);
                run_cmp(pool, 2, n, 8, xn, ids, wts, 0.0f, true, false, false,
                        "Q4K+Q6K zipf n=300(n_ent=2400 plan_fb)", /*unchunked=*/true);
            }

            // Outlier stress |x| = 1000.0f (clamp=0 & clamp=7 h16): 0 NaN/Inf + tight parity.
            auto oxn = rand_vec(size_t(en) * size_t(pool.n_embd), 0.5f, 98801ULL);
            for (size_t i = 0; i < oxn.size(); i += 7) {
                oxn[i] = ((i & 1u) == 0u) ? 1000.0f : -1000.0f;
            }
            run_cmp(pool, 2, en, 8, oxn, eids, ewts, 0.0f, true, false, /*is_outlier=*/true,
                    "Q4K+Q6K outlier |x|=1000 clamp=0");
            run_cmp(pool, 2, en, 8, oxn, eids, ewts, 7.0f, false, true, /*is_outlier=*/true,
                    "Q4K+Q6K outlier |x|=1000 clamp=7 h16");

            // Mode=4 small-batch fallback (n=64 < default min_n=2560 -> eff_mode=2).
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            run_cmp(pool, 4, en, 8, exn, eids, ewts, 0.0f, true, false, false,
                    "Q4K+Q6K mode4_fallback(n=64)");

            // Precedence: tn16=1 AND k256=1 simultaneously matches baseline cleanly (ind=2, 0xFF guard intact).
            run_cmp(pool, 2, en, 8, exn, eids, ewts, 0.0f, true, false, false,
                    "Q4K+Q6K precedence(k256=1+tn16=1)", /*unchunked=*/false, /*tn16_with_k256=*/1);

            // Edge case: all_tiles == 0 (all expert IDs invalid; fused 1-TG plan -> meta[0]=0, all pos=-1, ind=2).
            const int nz = 32;
            const size_t fo_elems = size_t(nz) * size_t(pool.n_embd);
            auto zxn = rand_vec(fo_elems, 0.75f, 98901ULL);
            auto zfo_init = rand_vec(fo_elems, 0.45f, 98902ULL);
            std::vector<int32_t> zids(size_t(nz) * 8ULL);
            for (size_t i = 0; i < zids.size(); ++i) zids[i] = ((i & 1u) == 0u) ? -1 : (pool.n_exp + 7);
            std::vector<float> zwts(size_t(nz) * 8ULL, 0.125f);
            Buffer d_zxn(zxn), d_zids(zids.size() * 4ULL), d_zwts(zwts), d_zfo(fo_elems * 4ULL);
            d_zids.put(zids.data(), zids.size() * 4ULL);
            md::set_metal_moe_gu_f16_tn16_for_test(0);
            md::set_metal_moe_gu_f16_k256_for_test(1);
            for (bool add : {false, true}) {
                d_zfo.put(zfo_init.data(), fo_elems * 4ULL);
                const uint64_t disp_before = g::metal::stats().dispatches;
                const uint64_t ind_before = g::metal::indirect_dispatches();
                const bool ok = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    nz, 0.0f, d_zxn.as(), d_zids.as<int32_t>(), d_zwts.as(), d_zfo.as(), s,
                    nullptr, add, false, false);
                const uint64_t ind_delta = g::metal::indirect_dispatches() - ind_before;
                const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL k256 all_tiles==0 (add=%d): run_mode returned false\n", int(add));
                    ++bad;
                    continue;
                }
                if (ind_delta != 2ULL) {
                    std::printf("FAIL k256 all_tiles==0 (add=%d): indirect_dispatches delta=%llu, want=2\n",
                                int(add), (unsigned long long) ind_delta);
                    ++bad;
                }
                if (disp_delta != 5ULL) {
                    std::printf("FAIL k256 all_tiles==0 (add=%d): dispatches delta=%llu, want=5\n",
                                int(add), (unsigned long long) disp_delta);
                    ++bad;
                }
                auto got = d_zfo.read<float>(fo_elems);
                float max_err = 0.0f;
                int nf = 0;
                for (size_t i = 0; i < fo_elems; ++i) {
                    const float exp_v = add ? zfo_init[i] : 0.0f;
                    if (!std::isfinite(got[i])) { ++nf; continue; }
                    max_err = std::max(max_err, std::fabs(got[i] - exp_v));
                }
                if (nf != 0 || max_err != 0.0f) {
                    std::printf("FAIL k256 all_tiles==0 (add=%d): max_err=%.6f nf=%d\n", int(add), max_err, nf);
                    ++bad;
                } else {
                    std::printf("PASS k256 all_tiles==0 (add=%d): exact zero-tile indirect no-op (disp=5 ind=2)\n", int(add));
                }
            }

            // Back-to-back unsynchronized n=96 + n=16 burst (0 host syncs, disp=10, ind=4).
            {
                const int n1 = 96, n2 = 16;
                std::vector<int32_t> ids1, ids2;
                std::vector<float> wts1, wts2;
                make_zipf_routing(n1, pool.n_exp, 8, 99001ULL, ids1, wts1, true);
                make_zipf_routing(n2, pool.n_exp, 8, 99002ULL, ids2, wts2, false);
                auto xn1 = rand_vec(size_t(n1) * size_t(pool.n_embd), 0.75f, 99003ULL);
                auto xn2 = rand_vec(size_t(n2) * size_t(pool.n_embd), 0.75f, 99004ULL);
                Buffer d_xn1(xn1), d_xn2(xn2);
                Buffer d_ids1(ids1.size() * 4ULL), d_ids2(ids2.size() * 4ULL);
                d_ids1.put(ids1.data(), ids1.size() * 4ULL);
                d_ids2.put(ids2.data(), ids2.size() * 4ULL);
                Buffer d_wts1(wts1), d_wts2(wts2);
                Buffer d_b1(size_t(n1) * size_t(pool.n_embd) * 4ULL), d_b2(size_t(n2) * size_t(pool.n_embd) * 4ULL);
                Buffer d_k1(size_t(n1) * size_t(pool.n_embd) * 4ULL), d_k2(size_t(n2) * size_t(pool.n_embd) * 4ULL);

                md::set_metal_moe_gu_f16_tn16_for_test(0);
                md::set_metal_moe_gu_f16_k256_for_test(0);
                const uint64_t b_disp0 = g::metal::stats().dispatches;
                const uint64_t b_ind0 = g::metal::indirect_dispatches();
                const bool ok_b1 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n1, 0.0f, d_xn1.as(), d_ids1.as<int32_t>(), d_wts1.as(), d_b1.as(), s,
                    nullptr, false, false, false);
                const bool ok_b2 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n2, 0.0f, d_xn2.as(), d_ids2.as<int32_t>(), d_wts2.as(), d_b2.as(), s,
                    nullptr, false, false, false);
                const uint64_t b_ind = g::metal::indirect_dispatches() - b_ind0;
                const uint64_t b_disp = g::metal::stats().dispatches - b_disp0;
                ck(g::stream_synchronize(s));

                md::set_metal_moe_gu_f16_k256_for_test(1);
                const size_t sc0 = md::moe_mpp_a10_scratch_allocated_bytes();
                const uint64_t sync0 = g::metal::stats().host_syncs;
                const uint64_t k_disp0 = g::metal::stats().dispatches;
                const uint64_t k_ind0 = g::metal::indirect_dispatches();
                const bool ok_k1 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n1, 0.0f, d_xn1.as(), d_ids1.as<int32_t>(), d_wts1.as(), d_k1.as(), s,
                    nullptr, false, false, false);
                const bool ok_k2 = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                    n2, 0.0f, d_xn2.as(), d_ids2.as<int32_t>(), d_wts2.as(), d_k2.as(), s,
                    nullptr, false, false, false);
                const uint64_t k_ind = g::metal::indirect_dispatches() - k_ind0;
                const uint64_t k_disp = g::metal::stats().dispatches - k_disp0;
                const uint64_t sync1 = g::metal::stats().host_syncs;
                const size_t sc1 = md::moe_mpp_a10_scratch_allocated_bytes();
                ck(g::stream_synchronize(s));

                if (!ok_b1 || !ok_b2 || !ok_k1 || !ok_k2 || b_ind != 0ULL || k_ind != 4ULL ||
                    b_disp != 14ULL || k_disp != 10ULL || (sc1 == sc0 && sync1 != sync0)) {
                    std::printf("FAIL k256 unsync_burst(96+16): ok=%d%d%d%d b_disp=%llu k_disp=%llu b_ind=%llu k_ind=%llu sync=%llu->%llu\n",
                                int(ok_b1), int(ok_b2), int(ok_k1), int(ok_k2),
                                (unsigned long long) b_disp, (unsigned long long) k_disp,
                                (unsigned long long) b_ind, (unsigned long long) k_ind,
                                (unsigned long long) sync0, (unsigned long long) sync1);
                    ++bad;
                } else {
                    const AccMetrics m1 = measure_accuracy(d_k1.read(size_t(n1) * size_t(pool.n_embd)),
                                                           d_b1.read(size_t(n1) * size_t(pool.n_embd)));
                    const AccMetrics m2 = measure_accuracy(d_k2.read(size_t(n2) * size_t(pool.n_embd)),
                                                           d_b2.read(size_t(n2) * size_t(pool.n_embd)));
                    if (m1.non_finite != 0 || m1.cos < 0.999999 || m1.rel_l2 > 1e-4 || m1.max_abs > 1e-3 ||
                        m2.non_finite != 0 || m2.cos < 0.999999 || m2.rel_l2 > 1e-4 || m2.max_abs > 1e-3) {
                        std::printf("FAIL k256 unsync_burst(96+16): m1(cos=%.7f rel=%.6f max=%.6f) m2(cos=%.7f rel=%.6f max=%.6f)\n",
                                    m1.cos, m1.rel_l2, m1.max_abs, m2.cos, m2.rel_l2, m2.max_abs);
                        ++bad;
                    } else {
                        std::printf("PASS k256 %-46s: m1(cos=%.7f max=%.6f) m2(cos=%.7f max=%.6f) disp=10 ind=4\n",
                                    "Q4K+Q6K unsync_burst(n=96+16)", m1.cos, m1.max_abs, m2.cos, m2.max_abs);
                    }
                }
            }
        }
    }

    // 2. n_expert = 320 > 256 (n=32 -> 3-dispatch plan fallback + k256 GU).
    {
        ExpertPool pool_320;
        pool_320.init(kT_Q4_K, kT_Q6_K, /*n_exp=*/320, /*n_embd=*/2048, /*n_ff=*/512, /*distinct=*/8, 99101ULL);
        const int n = 32, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool_320.n_exp, n_used, 99102ULL, ids, wts, /*include_invalid=*/true);
        ids[0] = 256;
        ids[8] = 319;
        auto xn = rand_vec(size_t(n) * size_t(pool_320.n_embd), 0.75f, 99103ULL);
        run_cmp(pool_320, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+Q6K n_expert=320(plan_fb,n=32)");
    }

    // 3. Multi-chunk n=2064, k=32 (256x256): mixes 3-dispatch plan (n_ent>2048) & fused 1-TG plan (tail chunk) cleanly.
    {
        ExpertPool pool_mc;
        pool_mc.init(kT_Q4_K, kT_Q6_K, /*n_exp=*/64, /*n_embd=*/256, /*n_ff=*/256, /*distinct=*/8, 99201ULL);
        const int n = 2064, n_used = 32;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, pool_mc.n_exp, n_used, 99202ULL, ids, wts, /*include_invalid=*/true);
        auto xn = rand_vec(size_t(n) * size_t(pool_mc.n_embd), 0.75f, 99203ULL);
        run_cmp(pool_mc, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+Q6K multi_chunk(n=2064,k=32,256x256)");
    }

    // 4. Non-Qwen odd n_sb=3 (768x256) with m=129 (128+1 split & multi-tile boundaries).
    {
        ExpertPool pool_odd;
        pool_odd.init(kT_Q4_K, kT_Q6_K, /*n_exp=*/64, /*n_embd=*/768, /*n_ff=*/256, /*distinct=*/8, 99301ULL);
        const int counts[] = {129, 65, 33, 17, 16, 5, 1};
        const int n = 64, n_used = 8;
        std::vector<int32_t> flat;
        flat.reserve(size_t(n) * size_t(n_used));
        int eid = 5;
        for (int c : counts) {
            for (int i = 0; i < c; ++i) flat.push_back(eid);
            eid = (eid + 6) % pool_odd.n_exp;
        }
        while (flat.size() < size_t(n) * size_t(n_used)) flat.push_back(-1);
        std::vector<int32_t> ids(flat.size());
        std::vector<float> wts(flat.size(), 1.0f / float(n_used));
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
            }
        }
        auto xn = rand_vec(size_t(n) * size_t(pool_odd.n_embd), 0.75f, 99302ULL);
        run_cmp(pool_odd, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+Q6K non_qwen(768x256,m=129)");
    }

    // 5. Interaction with STRATA_METAL_PREFILL_A10_MOE_Q3=1:
    //    - Q3_K + Q5_K: gu_type unsupported by K256 -> falls back to 3-dispatch plan + direct gu_f16_dev_q3_K (ind=0).
    //    - Q4_K + IQ3_S: gu_type supported -> fused 1-TG plan + K256 GU + indirect IQ3_S Down (ind=2).
    {
        p::metal_moe_mpp_a10_set_q3_override(1);
        const int n = 64, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, 64, n_used, 99401ULL, ids, wts, /*include_invalid=*/true);
        auto xn = rand_vec(size_t(n) * 512ULL, 0.75f, 99402ULL);

        ExpertPool pool_q3_gu;
        pool_q3_gu.init(kT_Q3_K, kT_Q5_K, /*n_exp=*/64, /*n_embd=*/512, /*n_ff=*/256, /*distinct=*/4, 99410ULL);
        run_cmp(pool_q3_gu, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q3K+Q5K k256_q3_fallback(ind=0)");

        ExpertPool pool_q3_dn;
        pool_q3_dn.init(kT_Q4_K, kT_IQ3_S, /*n_exp=*/64, /*n_embd=*/512, /*n_ff=*/256, /*distinct=*/4, 99420ULL);
        run_cmp(pool_q3_dn, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                "Q4K+IQ3S k256_gu_q3_dn(ind=2)");
        p::metal_moe_mpp_a10_set_q3_override(-1);
    }

    // 6. Determinism & Row-Permutation Invariance across Q4_K+Q6_K, Q5_K+Q5_K, Q6_K+Q4_K, Q8_0+Q8_0
    //    with hot experts straddling M_CAP=128 (m_rows in {129, 145, 161, 192, 257}) under both
    //    plan_fused_1tg (n=200, n_ent=1600<=2048) and plan_place_v2 (n=264, n_ent=2112>2048):
    //      (a) 5x repeat bit-exactness (memcmp == 0, max_abs == 0.0f)
    //      (b) Token row-permutation invariance (permute xn/ids/wts/fo_init, unpermute fo -> memcmp == 0)
    //      (c) Bit-exactness vs TN16 (k256=0, tn16=1: identical C0..C3 order & a10_swiglu -> memcmp == 0)
    {
        auto make_hot_multi_tile_routing = [&](int n, int n_exp, int n_used, uint64_t seed,
                                               std::vector<int32_t>& ids, std::vector<float>& wts) {
            const size_t total_ent = size_t(n) * size_t(n_used);
            const int counts[] = {257, 192, 145, 129, 161, 65, 64, 32, 16, 5, 1};
            std::vector<int32_t> flat;
            flat.reserve(total_ent);
            int eid = 3;
            for (int c : counts) {
                for (int i = 0; i < c && flat.size() + 8 < total_ent; ++i) flat.push_back(eid);
                eid = (eid + 17) % n_exp;
            }
            while (flat.size() + 8 < total_ent) {
                const int take = std::min(23, int(total_ent - 8 - flat.size()));
                for (int i = 0; i < take; ++i) flat.push_back(eid);
                eid = (eid + 17) % n_exp;
            }
            while (flat.size() < total_ent) flat.push_back(-1);

            ids.resize(total_ent);
            wts.resize(total_ent);
            uint64_t st = seed;
            for (int t = 0; t < n; ++t) {
                float wsum = 0.0f;
                for (int k = 0; k < n_used; ++k) {
                    ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(n) + size_t(t)];
                    const float w = 0.1f + 0.3f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                    wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                    wsum += w;
                }
                for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
            }
        };

        auto check_bit_exact = [&](const std::vector<float>& got, const std::vector<float>& ref,
                                   const char* tag, const char* check_name) -> bool {
            const AccMetrics m = measure_accuracy(got, ref);
            const bool eq = (got.size() == ref.size()) &&
                            (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
            if (!eq || m.non_finite != 0 || m.max_abs != 0.0f) {
                size_t first_idx = 0;
                uint32_t g_bits = 0, r_bits = 0;
                for (size_t i = 0; i < std::min(got.size(), ref.size()); ++i) {
                    std::memcpy(&g_bits, &got[i], 4);
                    std::memcpy(&r_bits, &ref[i], 4);
                    if (g_bits != r_bits) { first_idx = i; break; }
                }
                std::printf("FAIL k256_det %s (%s): memcmp=%d max_abs=%.7g nf=%d first_diff[%zu]=0x%08x vs 0x%08x\n",
                            tag, check_name, int(eq), m.max_abs, m.non_finite, first_idx, g_bits, r_bits);
                ++bad;
                return false;
            }
            return true;
        };

        auto run_det_case = [&](const ExpertPool& pool, int n, int n_used, float clamp_limit,
                                bool add_to_out, bool unchunked, uint64_t seed, const char* tag) {
            const size_t fo_elems = size_t(n) * size_t(pool.n_embd);
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_hot_multi_tile_routing(n, pool.n_exp, n_used, seed + 1ULL, ids, wts);
            auto xn = rand_vec(fo_elems, 0.75f, seed + 2ULL);
            auto fo_init = rand_vec(fo_elems, 0.35f, seed + 3ULL);

            Buffer d_xn(xn);
            Buffer d_ids(ids.size() * sizeof(int32_t));
            d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
            Buffer d_wts(wts);
            Buffer d_fo(fo_elems * sizeof(float));

            auto run_once = [&](int k256_ov, int tn16_ov, Buffer& bx, Buffer& bi, Buffer& bw,
                                const std::vector<float>& init_v, std::vector<float>& out_v,
                                uint64_t want_disp, uint64_t want_ind, const char* sub) -> bool {
                d_fo.put(init_v.data(), fo_elems * sizeof(float));
                ck(g::stream_synchronize(s));
                md::set_metal_moe_gu_f16_k256_for_test(k256_ov);
                md::set_metal_moe_gu_f16_tn16_for_test(tn16_ov);
                const uint64_t disp0 = g::metal::stats().dispatches;
                const uint64_t ind0 = g::metal::indirect_dispatches();
                const bool ok = md::moe_mpp_a10_run_mode(
                    2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                    pool.up_off, pool.down_off, pool.n_exp, n_used, pool.n_embd, pool.n_ff,
                    n, clamp_limit, bx.as(), bi.as<int32_t>(), bw.as(), d_fo.as(), s,
                    nullptr, add_to_out, unchunked, pool.planar_q6_n8);
                const uint64_t disp_d = g::metal::stats().dispatches - disp0;
                const uint64_t ind_d = g::metal::indirect_dispatches() - ind0;
                ck(g::stream_synchronize(s));
                if (!ok || disp_d != want_disp || ind_d != want_ind) {
                    std::printf("FAIL k256_det %s (%s): ok=%d disp=%llu(want %llu) ind=%llu(want %llu)\n",
                                tag, sub, int(ok),
                                (unsigned long long) disp_d, (unsigned long long) want_disp,
                                (unsigned long long) ind_d, (unsigned long long) want_ind);
                    ++bad;
                    return false;
                }
                out_v = d_fo.read<float>(fo_elems);
                return true;
            };

            const uint64_t exp_chunks = expected_chunks_for(n, n_used, unchunked);
            const uint64_t disp_k256 = expected_dispatches_for(n, n_used, pool.n_exp, unchunked, true);
            const uint64_t disp_tn16 = expected_dispatches_for(n, n_used, pool.n_exp, unchunked, false);
            const uint64_t want_ind  = 2ULL * exp_chunks;

            // (a) 5x repeat bit-exactness with identical inputs.
            std::vector<float> ref_v;
            if (!run_once(1, 0, d_xn, d_ids, d_wts, fo_init, ref_v, disp_k256, want_ind, "rep0")) return;
            bool all_ok = true;
            for (int rep = 1; rep < 5; ++rep) {
                std::vector<float> rep_v;
                char sub[16];
                std::snprintf(sub, sizeof(sub), "rep%d", rep);
                if (!run_once(1, 0, d_xn, d_ids, d_wts, fo_init, rep_v, disp_k256, want_ind, sub)) return;
                all_ok = check_bit_exact(rep_v, ref_v, tag, sub) && all_ok;
            }

            // (b) Token row-permutation invariance: permute (xn, ids, wts, fo_init), run K256=1, unpermute fo.
            std::vector<int> perm(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) perm[size_t(i)] = i;
            uint64_t pst = seed + 777ULL;
            for (int i = n - 1; i > 0; --i) {
                const int j = int(splitmix64(pst) % uint64_t(i + 1));
                std::swap(perm[size_t(i)], perm[size_t(j)]);
            }
            std::vector<float> xn_p(fo_elems), fo_init_p(fo_elems);
            std::vector<int32_t> ids_p(ids.size());
            std::vector<float> wts_p(wts.size());
            for (int pt = 0; pt < n; ++pt) {
                const int orig_t = perm[size_t(pt)];
                std::memcpy(xn_p.data() + size_t(pt) * size_t(pool.n_embd),
                            xn.data() + size_t(orig_t) * size_t(pool.n_embd),
                            size_t(pool.n_embd) * sizeof(float));
                std::memcpy(fo_init_p.data() + size_t(pt) * size_t(pool.n_embd),
                            fo_init.data() + size_t(orig_t) * size_t(pool.n_embd),
                            size_t(pool.n_embd) * sizeof(float));
                std::memcpy(ids_p.data() + size_t(pt) * size_t(n_used),
                            ids.data() + size_t(orig_t) * size_t(n_used),
                            size_t(n_used) * sizeof(int32_t));
                std::memcpy(wts_p.data() + size_t(pt) * size_t(n_used),
                            wts.data() + size_t(orig_t) * size_t(n_used),
                            size_t(n_used) * sizeof(float));
            }
            Buffer d_xn_p(xn_p);
            Buffer d_ids_p(ids_p.size() * sizeof(int32_t));
            d_ids_p.put(ids_p.data(), ids_p.size() * sizeof(int32_t));
            Buffer d_wts_p(wts_p);
            std::vector<float> fo_p;
            if (run_once(1, 0, d_xn_p, d_ids_p, d_wts_p, fo_init_p, fo_p, disp_k256, want_ind, "perm")) {
                std::vector<float> fo_unperm(fo_elems);
                for (int pt = 0; pt < n; ++pt) {
                    const int orig_t = perm[size_t(pt)];
                    std::memcpy(fo_unperm.data() + size_t(orig_t) * size_t(pool.n_embd),
                                fo_p.data() + size_t(pt) * size_t(pool.n_embd),
                                size_t(pool.n_embd) * sizeof(float));
                }
                all_ok = check_bit_exact(fo_unperm, ref_v, tag, "perm") && all_ok;
            } else {
                all_ok = false;
            }

            // (c) Bit-exactness vs TN16 (k256=0, tn16=1): identical sequential C0..C3 accumulation & a10_swiglu.
            std::vector<float> tn16_v;
            if (run_once(0, 1, d_xn, d_ids, d_wts, fo_init, tn16_v, disp_tn16, want_ind, "vs_tn16")) {
                all_ok = check_bit_exact(tn16_v, ref_v, tag, "vs_tn16") && all_ok;
            } else {
                all_ok = false;
            }

            if (all_ok) {
                std::printf("PASS k256_det %-42s: 5x_rep=0 perm=0 vs_tn16=0 (disp=%llu/%llu ind=%llu)\n",
                            tag, (unsigned long long) disp_k256, (unsigned long long) disp_tn16,
                            (unsigned long long) want_ind);
            }
        };

        const struct { int gu; int dn; const char* name; } det_fmts[] = {
            {kT_Q4_K, kT_Q6_K, "Q4K+Q6K"},
            {kT_Q5_K, kT_Q5_K, "Q5K+Q5K"},
            {kT_Q6_K, kT_Q4_K, "Q6K+Q4K"},
            {kT_Q8_0, kT_Q8_0, "Q8_0+Q8_0"},
        };
        for (int fi = 0; fi < 4; ++fi) {
            ExpertPool pool;
            pool.init(det_fmts[fi].gu, det_fmts[fi].dn, 256, 2048, 512, /*distinct=*/8,
                      99500ULL + uint64_t(fi) * 100ULL);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s n=200(fused1tg,m=129..257)", det_fmts[fi].name);
            run_det_case(pool, /*n=*/200, /*n_used=*/8, /*clamp_limit=*/0.0f, /*add_to_out=*/true,
                         /*unchunked=*/false, 99600ULL + uint64_t(fi) * 50ULL, tag);
            if (fi == 0) {
                run_det_case(pool, /*n=*/264, /*n_used=*/8, /*clamp_limit=*/7.0f, /*add_to_out=*/false,
                             /*unchunked=*/true, 99900ULL, "Q4K+Q6K n=264(plan_place_v2,clamp=7)");
            }
        }
    }
    return bad;
}

int test_q2_gu_f16_tn16_k256_parity(g::Stream s) {
    struct Q2Tn16Guard {
        ~Q2Tn16Guard() {
            md::set_metal_moe_gu_f16_k256_for_test(-1);
            md::set_metal_moe_gu_f16_tn16_for_test(-1);
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            p::metal_moe_mpp_a10_set_q3_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    int bad = 0;
    p::metal_moe_mpp_a10_set_q3_override(1);

    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    const auto ultra_256g = make_topo(true, 17, 64, 256);
    const auto pro_64g    = make_topo(true, 17, 20,  64);

    // 1. Non-Ultra zero-extrapolation guard: on apple10-64g+ (Pro 20c), Q2/IQ2 GU must NOT activate
    //    tn16 or tn16_k256 (indirect_dispatches delta == 0, dispatches == 7) even when overrides are ON.
    {
        ExpertPool pool_guard;
        pool_guard.init(kT_IQ2_XS, kT_IQ2_S, /*n_exp=*/64, /*n_embd=*/512, /*n_ff=*/256, /*distinct=*/4, 108001ULL);
        const int n = 32, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, 64, n_used, 108002ULL, ids, wts, true);
        auto xn = rand_vec(size_t(n) * 512ULL, 0.75f, 108003ULL);
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts), d_fo(size_t(n) * 512ULL * 4ULL);
        d_ids.put(ids.data(), ids.size() * 4ULL);

        md::set_hw_topo_override_for_test(&pro_64g);
        md::set_metal_moe_gu_f16_k256_for_test(1);
        md::set_metal_moe_gu_f16_tn16_for_test(1);
        const uint64_t disp0 = g::metal::stats().dispatches;
        const uint64_t ind0  = g::metal::indirect_dispatches();
        const bool ok = md::moe_mpp_a10_run_mode(
            2, pool_guard.d_table->as<const void*>(), pool_guard.gu_type, pool_guard.d_type,
            pool_guard.up_off, pool_guard.down_off, pool_guard.n_exp, n_used, pool_guard.n_embd, pool_guard.n_ff,
            n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
            nullptr, false, false, false);
        const uint64_t disp_d = g::metal::stats().dispatches - disp0;
        const uint64_t ind_d  = g::metal::indirect_dispatches() - ind0;
        ck(g::stream_synchronize(s));
        if (!ok || ind_d != 0ULL || disp_d != 7ULL) {
            std::printf("FAIL q2_tn16 non_ultra_guard: ok=%d disp=%llu(want 7) ind=%llu(want 0)\n",
                        int(ok), (unsigned long long) disp_d, (unsigned long long) ind_d);
            ++bad;
        } else {
            std::printf("PASS q2_tn16 non_ultra_guard (Pro 20c: disp=7 ind=0, fail-closed)\n");
        }
    }

    // 2. Ultra tier GPU parity across all 4 Q2/IQ2 GU formats (Q2_K, IQ2_XXS, IQ2_XS, IQ2_S):
    //    covers every m_rows regime {1, 5, 16, 17, 32, 33, 64, 65, 96, 128} + hot multi-tile {129, 192},
    //    fused 1-TG plan (disp=5, ind=2), clamp=7, add=0, xn_h_pre, 0xFF OOB guards, and bit-exact
    //    repeatability + k256-vs-tn16 equivalence!
    md::set_hw_topo_override_for_test(&ultra_256g);

    auto make_q2_exact_m = [&](int n_exp, int& out_n, std::vector<int32_t>& ids, std::vector<float>& wts,
                               uint64_t seed) {
        const int counts[] = {1, 5, 16, 17, 32, 33, 64, 65, 96, 128, 129, 192};
        constexpr int n_used = 8;
        out_n = 128;  // 128 * 8 = 1024 <= 2048 -> fused 1-TG plan
        std::vector<int32_t> flat;
        flat.reserve(size_t(out_n) * size_t(n_used));
        int eid = 3;
        for (int c : counts) {
            for (int i = 0; i < c; ++i) flat.push_back(eid);
            eid = (eid + 11) % n_exp;
        }
        while (flat.size() < size_t(out_n) * size_t(n_used)) flat.push_back(-1);
        ids.resize(flat.size());
        wts.resize(flat.size());
        uint64_t st = seed;
        for (int t = 0; t < out_n; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                ids[size_t(t) * size_t(n_used) + size_t(k)] = flat[size_t(k) * size_t(out_n) + size_t(t)];
                const float w = 0.1f + 0.3f * float((splitmix64(st) >> 40) & 0xFFFFULL) / 65535.0f;
                wts[size_t(t) * size_t(n_used) + size_t(k)] = w;
                wsum += w;
            }
            for (int k = 0; k < n_used; ++k) wts[size_t(t) * size_t(n_used) + size_t(k)] /= wsum;
        }
    };

    const struct { int gu; int dn; const char* name; } q2_fmts[] = {
        {kT_Q2_K,    kT_Q2_K,    "Q2K+Q2K"},
        {kT_IQ2_XXS, kT_IQ2_XXS, "IQ2XXS+IQ2XXS"},
        {kT_IQ2_XS,  kT_IQ2_S,   "IQ2XS+IQ2S"},
        {kT_IQ2_S,   kT_IQ3_XXS, "IQ2S+IQ3XXS"},
    };
    for (int fi = 0; fi < 4; ++fi) {
        ExpertPool pool;
        pool.init(q2_fmts[fi].gu, q2_fmts[fi].dn, 256, 2048, 512, /*distinct=*/8,
                  108100ULL + uint64_t(fi) * 1000ULL);
        int en = 0;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_q2_exact_m(pool.n_exp, en, ids, wts, 108200ULL + uint64_t(fi));
        const size_t fo_elems = size_t(en) * size_t(pool.n_embd);
        constexpr size_t kGuardFloats = 512;
        auto xn = rand_vec(fo_elems, 0.75f, 108300ULL + uint64_t(fi));
        auto fo_init = rand_vec(fo_elems, 0.35f, 108400ULL + uint64_t(fi));
        Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts);
        d_ids.put(ids.data(), ids.size() * 4ULL);
        Buffer d_fo_g((fo_elems + 2 * kGuardFloats) * sizeof(float));

        auto run_variant = [&](int k256_ov, int tn16_ov, float clamp_lim, bool add_out,
                               uint64_t want_disp, uint64_t want_ind,
                               std::vector<float>& out_v, const char* sub) -> bool {
            ck(g::memset_async(d_fo_g.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
            float* fo_ptr = d_fo_g.as<float>() + kGuardFloats;
            ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
            ck(g::stream_synchronize(s));
            md::set_metal_moe_gu_f16_k256_for_test(k256_ov);
            md::set_metal_moe_gu_f16_tn16_for_test(tn16_ov);
            const uint64_t disp0 = g::metal::stats().dispatches;
            const uint64_t ind0  = g::metal::indirect_dispatches();
            const bool ok = md::moe_mpp_a10_run_mode(
                2, pool.d_table->as<const void*>(), pool.gu_type, pool.d_type,
                pool.up_off, pool.down_off, pool.n_exp, 8, pool.n_embd, pool.n_ff,
                en, clamp_lim, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(), fo_ptr, s,
                nullptr, add_out, false, false);
            const uint64_t disp_d = g::metal::stats().dispatches - disp0;
            const uint64_t ind_d  = g::metal::indirect_dispatches() - ind0;
            ck(g::stream_synchronize(s));
            if (!ok || disp_d != want_disp || ind_d != want_ind) {
                std::printf("FAIL q2_tn16 %s (%s): ok=%d disp=%llu(want %llu) ind=%llu(want %llu)\n",
                            q2_fmts[fi].name, sub, int(ok),
                            (unsigned long long) disp_d, (unsigned long long) want_disp,
                            (unsigned long long) ind_d, (unsigned long long) want_ind);
                ++bad;
                return false;
            }
            auto u8 = d_fo_g.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
            for (size_t i = 0; i < kGuardFloats * 4; ++i) {
                if (u8[i] != 0xFF) {
                    std::printf("FAIL q2_tn16 %s (%s): head 0xFF guard corrupted\n", q2_fmts[fi].name, sub);
                    ++bad;
                    return false;
                }
            }
            const size_t tail_off = (kGuardFloats + fo_elems) * 4;
            for (size_t i = tail_off; i < u8.size(); ++i) {
                if (u8[i] != 0xFF) {
                    std::printf("FAIL q2_tn16 %s (%s): tail 0xFF guard corrupted\n", q2_fmts[fi].name, sub);
                    ++bad;
                    return false;
                }
            }
            out_v.resize(fo_elems);
            std::memcpy(out_v.data(), u8.data() + kGuardFloats * 4, fo_elems * sizeof(float));
            return true;
        };

        std::vector<float> base_v, tn16_v, k256_v, k256_rep;
        if (!run_variant(0, 0, 0.0f, true, 7ULL, 0ULL, base_v, "base")) continue;
        if (!run_variant(0, 1, 0.0f, true, 7ULL, 2ULL, tn16_v, "tn16")) continue;
        if (!run_variant(1, 0, 0.0f, true, 5ULL, 2ULL, k256_v, "k256")) continue;
        if (!run_variant(1, 0, 0.0f, true, 5ULL, 2ULL, k256_rep, "k256_rep")) continue;

        const AccMetrics mt = measure_accuracy(tn16_v, base_v);
        const AccMetrics mk = measure_accuracy(k256_v, base_v);
        const bool rep_eq = (std::memcmp(k256_v.data(), k256_rep.data(), fo_elems * sizeof(float)) == 0);
        const bool tk_eq  = (std::memcmp(k256_v.data(), tn16_v.data(),   fo_elems * sizeof(float)) == 0);
        if (mt.non_finite != 0 || mt.cos < 0.999999 || mt.rel_l2 > 1e-4 || mt.max_abs > 1e-3 ||
            mk.non_finite != 0 || mk.cos < 0.999999 || mk.rel_l2 > 1e-4 || mk.max_abs > 1e-3 ||
            !rep_eq || !tk_eq) {
            std::printf("FAIL q2_tn16 %s: tn16(cos=%.7f max=%.6f) k256(cos=%.7f max=%.6f) rep_eq=%d tk_eq=%d\n",
                        q2_fmts[fi].name, mt.cos, mt.max_abs, mk.cos, mk.max_abs, int(rep_eq), int(tk_eq));
            ++bad;
        } else {
            std::printf("PASS q2_tn16 %-16s: tn16/k256 cos=%.7f max=%.6f rep_eq=1 vs_tn16_eq=1 (disp=5/7 ind=2)\n",
                        q2_fmts[fi].name, mk.cos, mk.max_abs);
        }

        // Clamp=7.0 + add_to_out=false check on IQ2_XS+IQ2_S.
        if (fi == 2) {
            std::vector<float> cb, ck_v;
            if (run_variant(0, 0, 7.0f, false, 7ULL, 0ULL, cb, "clamp7_base") &&
                run_variant(1, 0, 7.0f, false, 5ULL, 2ULL, ck_v, "clamp7_k256")) {
                const AccMetrics mc = measure_accuracy(ck_v, cb);
                if (mc.non_finite != 0 || mc.cos < 0.999999 || mc.rel_l2 > 1e-4 || mc.max_abs > 1e-3) {
                    std::printf("FAIL q2_tn16 %s clamp=7: cos=%.7f max=%.6f nf=%d\n",
                                q2_fmts[fi].name, mc.cos, mc.max_abs, mc.non_finite);
                    ++bad;
                } else {
                    std::printf("PASS q2_tn16 %-16s clamp=7 add=0: cos=%.7f max=%.6f\n",
                                q2_fmts[fi].name, mc.cos, mc.max_abs);
                }
            }
        }
    }
    return bad;
}

int test_planar_moe_n16_parity(g::Stream s) {
    int bad = 0;
    struct N16Guard {
        N16Guard() {
            p::metal_planar_moe_n16_set_override(1);
            md::set_moe_mpp_a10_i8_min_n_for_test(1);
        }
        ~N16Guard() {
            md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            p::metal_planar_moe_n16_set_override(-1);
        }
    } guard;

    auto run_n16_vs_raw = [&](const ExpertPool& pool_raw, const ExpertPool& pool_n16,
                              int mode, int n, int n_used,
                              const std::vector<float>& xn, const std::vector<int32_t>& ids,
                              const std::vector<float>& wts, float clamp_limit,
                              bool add_to_out, bool use_xn_h_pre, bool unchunked,
                              const char* tag, bool check_cpu_ref, double min_raw_cos) {
        const int n_embd = pool_n16.n_embd;
        const size_t fo_elems = size_t(n) * size_t(n_embd);
        constexpr size_t kGuardFloats = 1024;
        auto fo_init = rand_vec(fo_elems, 0.50f, uint64_t(n * 131 + mode * 17));
        Buffer d_xn(xn);
        Buffer d_ids(ids.size() * sizeof(int32_t));
        d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
        Buffer d_wts(wts);
        Buffer d_fo_raw(fo_elems * sizeof(float));
        Buffer d_fo_n16((fo_elems + 2 * kGuardFloats) * sizeof(float));
        std::unique_ptr<Buffer> d_xnh;
        if (use_xn_h_pre) {
            std::vector<uint16_t> xnh(xn.size());
            for (size_t i = 0; i < xn.size(); ++i) {
                const _Float16 h = static_cast<_Float16>(std::clamp(xn[i], -65504.0f, 65504.0f));
                std::memcpy(&xnh[i], &h, 2);
            }
            d_xnh = std::make_unique<Buffer>(xnh.size() * 2ULL);
            d_xnh->put(xnh.data(), xnh.size() * 2ULL);
        }

        d_fo_raw.put(fo_init.data(), fo_elems * sizeof(float));
        ck(g::memset_async(d_fo_n16.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
        float* fo_n16_ptr = d_fo_n16.as<float>() + kGuardFloats;
        ck(g::memcpy_async(fo_n16_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
        ck(g::stream_synchronize(s));

        const bool ok_raw = md::moe_mpp_a10_run_mode(
            mode, pool_raw.d_table->as<const void*>(), pool_raw.gu_type, pool_raw.d_type,
            pool_raw.up_off, pool_raw.down_off, pool_raw.n_exp, n_used, pool_raw.n_embd, pool_raw.n_ff,
            n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
            d_wts.as(), d_fo_raw.as<float>(), s, use_xn_h_pre ? d_xnh->ptr : nullptr,
            add_to_out, unchunked, false, false);
        const bool ok_n16 = md::moe_mpp_a10_run_mode(
            mode, pool_n16.d_table->as<const void*>(), pool_n16.gu_type, pool_n16.d_type,
            pool_n16.up_off, pool_n16.down_off, pool_n16.n_exp, n_used, pool_n16.n_embd, pool_n16.n_ff,
            n, clamp_limit, use_xn_h_pre ? nullptr : d_xn.as(), d_ids.as<int32_t>(),
            d_wts.as(), fo_n16_ptr, s, use_xn_h_pre ? d_xnh->ptr : nullptr,
            add_to_out, unchunked, false, true);
        if (!ok_raw || !ok_n16) {
            std::printf("FAIL planar_n16 %s mode=%d: ok_raw=%d ok_n16=%d\n",
                        tag, mode, int(ok_raw), int(ok_n16));
            ++bad;
            return;
        }
        ck(g::stream_synchronize(s));

        // Verify 0xFF OOB guard zones untouched.
        auto full_u8 = d_fo_n16.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
        bool guard_ok = true;
        for (size_t i = 0; i < kGuardFloats * 4; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        const size_t tail_off = (kGuardFloats + fo_elems) * 4;
        for (size_t i = tail_off; i < full_u8.size() && guard_ok; ++i) {
            if (full_u8[i] != 0xFF) { guard_ok = false; break; }
        }
        if (!guard_ok) {
            std::printf("FAIL planar_n16 %s mode=%d: 0xFF guard zone corrupted!\n", tag, mode);
            ++bad;
        }

        auto got_raw = d_fo_raw.read<float>(fo_elems);
        std::vector<float> got_n16(fo_elems);
        std::memcpy(got_n16.data(), full_u8.data() + kGuardFloats * 4, fo_elems * sizeof(float));

        char lbl[192];
        std::snprintf(lbl, sizeof(lbl), "planar_n16 %s mode=%d vs raw", tag, mode);
        const double max_l2_raw = (mode == 2) ? 2e-3 : 1.5e-2;
        bad += check_metrics(measure_accuracy(got_n16, got_raw), lbl, min_raw_cos, max_l2_raw);

        if (check_cpu_ref) {
            std::vector<int> sample_toks;
            const int stride = std::max(1, n / 8);
            for (int t = 0; t < n; t += stride) sample_toks.push_back(t);
            if (sample_toks.back() != n - 1) sample_toks.push_back(n - 1);
            auto ref = pool_n16.cpu_ref_tokens(xn, ids, wts, fo_init, n_used, clamp_limit, add_to_out, sample_toks);
            std::vector<float> got_s(sample_toks.size() * size_t(n_embd));
            for (size_t ti = 0; ti < sample_toks.size(); ++ti) {
                std::memcpy(got_s.data() + ti * size_t(n_embd),
                            got_n16.data() + size_t(sample_toks[ti]) * size_t(n_embd),
                            size_t(n_embd) * sizeof(float));
            }
            std::snprintf(lbl, sizeof(lbl), "planar_n16 %s mode=%d vs cpu_f32", tag, mode);
            const double min_c_cpu = (mode == 2) ? 0.99995 : 0.9985;
            const double max_l_cpu = (mode == 2) ? 5e-3 : 0.055;
            bad += check_metrics(measure_accuracy(got_s, ref), lbl, min_c_cpu, max_l_cpu);
        }
    };

    // 1. Qwen4 shape [256, 2048, 512] across both Q4_K+Q6_K and Q5_K+Q5_K
    const struct { int gu; int dn; const char* name; uint64_t seed; } pairs[] = {
        {kT_Q4_K, kT_Q6_K, "Q4K+Q6K", 101001ULL},
        {kT_Q5_K, kT_Q5_K, "Q5K+Q5K", 102001ULL},
    };
    for (const auto& pr : pairs) {
        ExpertPool pool_raw, pool_n16;
        pool_raw.init(pr.gu, pr.dn, 256, 2048, 512, /*distinct=*/8, pr.seed, false, false);
        pool_n16.init(pr.gu, pr.dn, 256, 2048, 512, /*distinct=*/8, pr.seed, false, true);

        // 1a0. Short prompt / co-read n in {1, 5, 15}: raw planar_moe_n16=false MUST still reject n<16,
        //      while planar_moe_n16=true MUST succeed in BOTH mode=2 and mode=4 (auto-fallback eff_mode=2)
        //      with cos >= 0.99995 vs CPU FP32 ref, 0 NaN/Inf, and 0xFF OOB guard zones untouched.
        for (int n : {1, 5, 15}) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, 256, 8, pr.seed + uint64_t(n) * 13ULL, ids, wts, /*include_invalid=*/(n == 5));
            auto xn = rand_vec(size_t(n) * 2048ULL, 0.75f, pr.seed + uint64_t(n) * 23ULL);
            const size_t fo_elems = size_t(n) * 2048ULL;
            constexpr size_t kGuardFloats = 1024;
            auto fo_init = rand_vec(fo_elems, 0.50f, pr.seed + uint64_t(n) * 37ULL);
            std::vector<int> all_toks(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) all_toks[size_t(t)] = t;
            auto ref = pool_n16.cpu_ref_tokens(xn, ids, wts, fo_init, 8, 0.0f, true, all_toks);

            Buffer d_xn(xn);
            Buffer d_ids(ids.size() * sizeof(int32_t));
            d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
            Buffer d_wts(wts);
            Buffer d_fo_guarded((fo_elems + 2 * kGuardFloats) * sizeof(float));

            for (int mode : {2, 4}) {
                // Verify raw planar_moe_n16=false still rejects n < 16.
                const bool ok_raw = md::moe_mpp_a10_run_mode(
                    mode, pool_raw.d_table->as<const void*>(), pool_raw.gu_type, pool_raw.d_type,
                    pool_raw.up_off, pool_raw.down_off, pool_raw.n_exp, 8, pool_raw.n_embd, pool_raw.n_ff,
                    n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(),
                    d_fo_guarded.as<float>() + kGuardFloats, s, nullptr, true, false, false, false);
                if (ok_raw) {
                    std::printf("FAIL planar_n16 %s short n=%d mode=%d: raw non-n16 unexpectedly accepted n<16\n",
                                pr.name, n, mode);
                    ++bad;
                }
                ck(g::memset_async(d_fo_guarded.ptr, 0xFF, (fo_elems + 2 * kGuardFloats) * sizeof(float), s));
                float* fo_ptr = d_fo_guarded.as<float>() + kGuardFloats;
                ck(g::memcpy_async(fo_ptr, fo_init.data(), fo_elems * sizeof(float), g::kHostToDevice, s));
                ck(g::stream_synchronize(s));
                const bool ok_n16 = md::moe_mpp_a10_run_mode(
                    mode, pool_n16.d_table->as<const void*>(), pool_n16.gu_type, pool_n16.d_type,
                    pool_n16.up_off, pool_n16.down_off, pool_n16.n_exp, 8, pool_n16.n_embd, pool_n16.n_ff,
                    n, 0.0f, d_xn.as(), d_ids.as<int32_t>(), d_wts.as(),
                    fo_ptr, s, nullptr, true, false, false, true);
                if (!ok_n16) {
                    std::printf("FAIL planar_n16 %s short n=%d mode=%d: run_mode returned false\n",
                                pr.name, n, mode);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto full_u8 = d_fo_guarded.read<uint8_t>((fo_elems + 2 * kGuardFloats) * sizeof(float));
                bool guard_ok = true;
                for (size_t i = 0; i < kGuardFloats * 4; ++i) {
                    if (full_u8[i] != 0xFF) { guard_ok = false; break; }
                }
                const size_t tail_off = (kGuardFloats + fo_elems) * 4;
                for (size_t i = tail_off; i < full_u8.size() && guard_ok; ++i) {
                    if (full_u8[i] != 0xFF) { guard_ok = false; break; }
                }
                if (!guard_ok) {
                    std::printf("FAIL planar_n16 %s short n=%d mode=%d: 0xFF guard zone corrupted\n",
                                pr.name, n, mode);
                    ++bad;
                }
                std::vector<float> got(fo_elems);
                std::memcpy(got.data(), full_u8.data() + kGuardFloats * 4, fo_elems * sizeof(float));
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "planar_n16 %s short n=%d mode=%d vs cpu_f32", pr.name, n, mode);
                bad += check_metrics(measure_accuracy(got, ref), lbl, 0.99999, 5e-3);
            }
        }

        // 1a. Mode=2 decode adaptive sweep: n in {16, 32, 64, 96, 128, 192, 256, 454}
        //     Exercises ks/n32 GU (threshold 128), 2sg/4sg DN (threshold 64), and plan_fused_1tg_m32 (n_ent<=4096).
        for (int n : {16, 32, 64, 96, 128, 192, 256, 454}) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, 256, 8, pr.seed + uint64_t(n) * 19ULL, ids, wts, /*include_invalid=*/(n == 64 || n == 192));
            auto xn = rand_vec(size_t(n) * 2048ULL, 0.75f, pr.seed + uint64_t(n) * 29ULL);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s n=%d", pr.name, n);
            run_n16_vs_raw(pool_raw, pool_n16, 2, n, 8, xn, ids, wts, 0.0f, true, false,
                           /*unchunked=*/(n == 454), tag, /*check_cpu_ref=*/(n <= 128 || n == 454), 0.999999);
        }

        // 1b. Clamp=7.0, add_to_out=false, xn_h_pre=true, and extreme |x|=1000.0 (0 NaN/Inf!)
        {
            const int n = 96;
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, 256, 8, pr.seed + 777ULL, ids, wts, true);
            auto xn = rand_vec(size_t(n) * 2048ULL, 0.75f, pr.seed + 778ULL);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s clamp=7 add=0 xnh", pr.name);
            run_n16_vs_raw(pool_raw, pool_n16, 2, n, 8, xn, ids, wts, 7.0f, false, true, false, tag, true, 0.999999);

            auto xn_big = rand_vec(size_t(n) * 2048ULL, 1000.0f, pr.seed + 779ULL);
            std::snprintf(tag, sizeof(tag), "%s |x|=1000 clamp=7", pr.name);
            run_n16_vs_raw(pool_raw, pool_n16, 2, n, 8, xn_big, ids, wts, 7.0f, true, false, false, tag, false, 0.99999);
        }

        // 1c. plan_scan_v2_m32 (> 4096 entries: n=544, n_used=8 -> n_ent=4352, unchunked=true)
        {
            const int n = 544;
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, 256, 8, pr.seed + 888ULL, ids, wts, true);
            auto xn = rand_vec(size_t(n) * 2048ULL, 0.75f, pr.seed + 889ULL);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s scan_v2_m32(n=544)", pr.name);
            run_n16_vs_raw(pool_raw, pool_n16, 2, n, 8, xn, ids, wts, 0.0f, true, false, true, tag, false, 0.999999);
        }

        // 1d. Mode=3 and Mode=4 Prefill (dq_i8_row_n16) at n in {256, 512, 2048}
        for (int n : {256, 512, 2048}) {
            std::vector<int32_t> ids;
            std::vector<float> wts;
            make_zipf_routing(n, 256, 8, pr.seed + uint64_t(n) * 41ULL, ids, wts, (n == 256));
            auto xn = rand_vec(size_t(n) * 2048ULL, 0.75f, pr.seed + uint64_t(n) * 43ULL);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s prefill n=%d", pr.name, n);
            run_n16_vs_raw(pool_raw, pool_n16, 3, n, 8, xn, ids, wts, 0.0f, true, false, true, tag, (n <= 512), 0.9999);
            run_n16_vs_raw(pool_raw, pool_n16, 4, n, 8, xn, ids, wts, 0.0f, true, false, true, tag, (n <= 512), 0.9999);
        }
    }

    // 2. plan_scan_v2_m32 via n_expert=288 (> 256) + odd n_sb=3 (768x256) K-split edge check
    {
        ExpertPool raw_288, n16_288;
        raw_288.init(kT_Q4_K, kT_Q6_K, 288, 768, 256, /*distinct=*/8, 103001ULL, false, false);
        n16_288.init(kT_Q4_K, kT_Q6_K, 288, 768, 256, /*distinct=*/8, 103001ULL, false, true);
        const int n = 64, n_used = 8;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(n, 288, n_used, 103010ULL, ids, wts, true);
        auto xn = rand_vec(size_t(n) * 768ULL, 0.75f, 103011ULL);
        run_n16_vs_raw(raw_288, n16_288, 2, n, n_used, xn, ids, wts, 0.0f, true, false, false,
                       "Q4K+Q6K ne=288 odd_nsb=3(768x256)", true, 0.999999);
    }

    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool bench_only = false;
    bool do_bench_q3 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
        if (std::string_view(argv[i]) == "--bench-only") { do_bench = true; bench_only = true; }
        if (std::string_view(argv[i]) == "--bench-q3") do_bench_q3 = true;
    }

    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    if (bench_only || (do_bench_q3 && !do_bench)) {
        if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
            std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        } else {
            if (bench_only) run_bench(s);
            if (do_bench_q3) bad += run_bench_q3(s);
        }
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    // 1. Policy & zero-VRAM gates MUST run first before any run() allocates MoeMppA10Scratch.
    bad += test_resolve_slc4_chunk_limits();
    bad += test_policy_and_zero_vram(s);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    // 2. Compile & occupancy check for all 72 native kernels.
    bad += test_compile_all_pipelines();

    // 3. Full GPU parity across Q4_K, Q5_K, Q6_K, Q8_0 on real Qwen4 shape (n_embd=2048, n_ff=512, n_exp=256, n_used=8).
    //    Lower mode=3 min_n to 1 here so n=256 (n_slots=1) and n=512/2048 (n_slots=2) exercise all SLC INT8 kernels;
    //    default min_n=2560 fallback behavior is verified in Sections 4 and 5 below.
    md::set_moe_mpp_a10_i8_min_n_for_test(1);
    {
        ExpertPool pool_46;
        pool_46.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/16, 10001ULL);
        // Small batches (auto-fallback to mode=2 on mode=3) + SLC-tiled single-buffered (n=256, ec=1, 1s).
        for (int n : {16, 63, 64, 128, 256, 300}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "Q4K+Q6K zipf n=%d", n);
            bad += run_parity_case(s, pool_46, n, 8, /*clamp=*/0.0f, /*add=*/true,
                                   /*xn_h_pre=*/false, /*invalid=*/(n == 63), 20000ULL + uint64_t(n), tag);
        }
        // Ping-pong double-buffered SLC (n_slots=2): n=512 (ec=1), n=2048 (ec=7, 256%7=4), n=4096 (ec=12, 256%12=4).
        bad += run_parity_case(s, pool_46, 512,  8, 0.0f, true, false, false, 20512ULL, "Q4K+Q6K zipf n=512(ec=1,2s)",  /*unchunked=*/true);
        bad += run_parity_case(s, pool_46, 2048, 8, 0.0f, true, false, false, 22048ULL, "Q4K+Q6K zipf n=2048(ec=7,2s)", /*unchunked=*/true);
        bad += run_parity_case(s, pool_46, 4096, 8, 0.0f, true, false, false, 24096ULL, "Q4K+Q6K zipf n=4096(ec=12,2s)",/*unchunked=*/true);
        // Finite clamp, +inf clamp, add_to_out=false, xn_h_pre on BOTH fallback (n<=128) and real SLC INT8 (n=256).
        bad += run_parity_case(s, pool_46, 128, 8, /*clamp=*/3.5f, /*add=*/true, false, false, 30001ULL, "Q4K+Q6K clamp=3.5 n=128");
        bad += run_parity_case(s, pool_46, 256, 8, /*clamp=*/3.5f, /*add=*/true, false, false, 30011ULL, "Q4K+Q6K clamp=3.5 n=256");
        bad += run_parity_case(s, pool_46, 256, 8, std::numeric_limits<float>::infinity(), /*add=*/false, false, false, 30002ULL, "Q4K+Q6K clamp=inf add=0 n=256");
        bad += run_parity_case(s, pool_46, 256, 8, 0.0f, /*add=*/true, /*xn_h_pre=*/true, false, 30003ULL, "Q4K+Q6K xn_h_pre n=256");
        bad += run_exact_boundary_case(s, pool_46, 30004ULL);
        bad += run_exact_boundary_slc_case(s, pool_46, 256,  30005ULL, "Q4K+Q6K exact_slc_buckets(n=256,ec=1,1s)");
        bad += run_exact_boundary_slc_case(s, pool_46, 512,  30006ULL, "Q4K+Q6K exact_slc_buckets(n=512,ec=1,2s)");
        bad += run_exact_boundary_slc_case(s, pool_46, 2048, 30007ULL, "Q4K+Q6K exact_slc_buckets(n=2048,ec=7,2s)");
    }

    // TileQ6K_N8 (planar_q6_n8=true) parity across fallback + SLC single/double-buffered Zipf + exact buckets + xn_h_pre + clamp.
    {
        ExpertPool pool_46_n8;
        pool_46_n8.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/16, 15001ULL, /*use_planar_q6_n8=*/true);
        for (int n : {16, 63, 128, 256}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "Q4K+Q6K_N8 zipf n=%d", n);
            bad += run_parity_case(s, pool_46_n8, n, 8, 0.0f, true, false, (n == 63), 25000ULL + uint64_t(n), tag);
        }
        bad += run_parity_case(s, pool_46_n8, 512,  8, 0.0f, true, false, false, 25512ULL, "Q4K+Q6K_N8 zipf n=512(ec=1,2s)",  /*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 2048, 8, 0.0f, true, false, false, 27048ULL, "Q4K+Q6K_N8 zipf n=2048(ec=7,2s)", /*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 4096, 8, 0.0f, true, false, false, 29096ULL, "Q4K+Q6K_N8 zipf n=4096(ec=12,2s)",/*unchunked=*/true);
        bad += run_parity_case(s, pool_46_n8, 256, 8, 3.5f, false, true, false, 35001ULL, "Q4K+Q6K_N8 clamp=3.5 add=0 xn_h_pre n=256");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 256,  35002ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=256,ec=1,1s)");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 512,  35003ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=512,ec=1,2s)");
        bad += run_exact_boundary_slc_case(s, pool_46_n8, 2048, 35004ULL, "Q4K+Q6K_N8 exact_slc_buckets(n=2048,ec=7,2s)");
    }

    // Remaining format pairs covering all 4 types in BOTH GU and Down roles (including Q5_K+Q5_K).
    const struct { int gu; int dn; const char* name; } pairs[] = {
        {kT_Q5_K, kT_Q5_K, "Q5K+Q5K"},
        {kT_Q5_K, kT_Q8_0, "Q5K+Q8_0"},
        {kT_Q6_K, kT_Q4_K, "Q6K+Q4K"},
        {kT_Q8_0, kT_Q5_K, "Q8_0+Q5K"},
    };
    for (int pi = 0; pi < 4; ++pi) {
        ExpertPool pool;
        pool.init(pairs[pi].gu, pairs[pi].dn, 256, 2048, 512, /*distinct=*/8, 40000ULL + uint64_t(pi) * 1000ULL);
        for (int n : {16, 128, 256, 300}) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "%s zipf n=%d", pairs[pi].name, n);
            bad += run_parity_case(s, pool, n, 8, 0.0f, true, false, false, 50000ULL + uint64_t(pi) * 500ULL + uint64_t(n), tag);
        }
        char tag512[96], tag2048[96];
        std::snprintf(tag512,  sizeof(tag512),  "%s zipf n=512(ec=1,2s)",  pairs[pi].name);
        std::snprintf(tag2048, sizeof(tag2048), "%s zipf n=2048(ec=7,2s)", pairs[pi].name);
        bad += run_parity_case(s, pool, 512,  8, 0.0f, true, false, false, 50512ULL + uint64_t(pi) * 500ULL, tag512,  /*unchunked=*/true);
        bad += run_parity_case(s, pool, 2048, 8, 0.0f, true, false, false, 52048ULL + uint64_t(pi) * 500ULL, tag2048, /*unchunked=*/true);
    }
    md::set_moe_mpp_a10_i8_min_n_for_test(-1);

    // 3b. Dedicated mode=4 edge cases (extreme skew, non-multiple e_chunk, all 3 m_rows branches, generic K!=512/2048).
    bad += test_mode4_edge_cases(s);

    // 3c. Q3_K / IQ3_XXS / IQ3_S / IQ4_XS and Q2_K / IQ2_XXS / IQ2_XS / IQ2_S parity across all 4 modes.
    bad += test_q3_iq4_parity(s);
    bad += test_q2_iq2_parity(s);

    // 3c2. Opt-in STRATA_METAL_MOE_GU_F16_TN16=1 (2-SG 4 KiB TN=16 GU + zero-VRAM indirect gy) parity across all 4 formats.
    bad += test_gu_f16_tn16_parity(s);

    // 3c3. Opt-in STRATA_METAL_MOE_GU_F16_K256=1 (fused 1-TG plan + 4-SG 16 KiB K=256 TN=16 GU + indirect gy) parity.
    bad += test_gu_f16_k256_parity(s);

    // 3c3b. Apple10 Ultra Q2_K/IQ2_* TN16 & K256 GU + indirect dispatch parity & non-Ultra fail-closed guard.
    bad += test_q2_gu_f16_tn16_k256_parity(s);

    // 3c4. Opt-in STRATA_METAL_PLANAR_MOE_N16=1 (0 B in-place Tile*K_N16 + M_CAP=32 adaptive NAX + dq_i8_row_n16 prefill).
    bad += test_planar_moe_n16_parity(s);

    // 3d. Focused mode=4 SLC4 decoupled-chunk parity (ec_gu=3, dn_k=2, ec_dn=6, n_slots=2,
    //     n_expert=256 -> uneven tail e_count=4, chunk_cnt=2 > 1).
    {
        struct Slc4TestGuard {
            ~Slc4TestGuard() {
                md::set_moe_mpp_a10_slc4_limits_for_test(0, 0);
                md::set_moe_mpp_a10_i8_min_n_for_test(-1);
            }
        } guard;
        md::set_moe_mpp_a10_i8_min_n_for_test(1);
        md::set_moe_mpp_a10_slc4_limits_for_test(3, 2);
        ExpertPool pool_slc4;
        pool_slc4.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/8, 84001ULL);
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_zipf_routing(1024, 256, 8, 84010ULL, ids, wts, /*include_invalid=*/true);
        // Guarantee chunk 0 (0..5) and tail dn chunk c=42 (252..254 in c_gu=84, 255 in c_gu=85) are active.
        const int forced[] = {0, 1, 2, 3, 4, 5, 252, 253, 254, 255};
        for (int fi = 0; fi < 10; ++fi) {
            for (int r = 0; r < 17; ++r) {
                ids[size_t(fi * 17 + r) * 8ULL] = forced[fi];
            }
        }
        bad += run_parity_case_routing(s, pool_slc4, 1024, 8, ids, wts, 0.0f, true, false, 84020ULL,
                                       "Q4K+Q6K slc4_decoupled(ec=3,dn_k=2,ne=256,n=1024)", /*unchunked=*/true);
    }

    // 4. Scratch VRAM savings check: mode=4 <= mode=3 < mode=2.
    bad += test_scratch_savings_mode3_vs_mode2(s);

    // 5. Multi-chunk tail fallback lifecycle check (n=4096 -> n=270 (m=14 tail) & n=16 reuse slab with 0 bytes growth).
    bad += test_tail_fallback_zero_growth(s);

    // 6. Scratch release & retired-slab non-leak check.
    {
        ExpertPool pool_rel;
        pool_rel.init(kT_Q4_K, kT_Q6_K, 256, 2048, 512, /*distinct=*/4, 60001ULL);
        p::metal_moe_mpp_a10_release_scratch(s);
        if (md::moe_mpp_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL release_scratch: expected 0 bytes after release, got %zu\n",
                        md::moe_mpp_a10_scratch_allocated_bytes());
            ++bad;
        }
        bad += run_parity_case(s, pool_rel, 16, 8, 0.0f, true, false, false, 60100ULL, "release_retest n=16");
        const size_t small_b = md::moe_mpp_a10_scratch_allocated_bytes();
        bad += run_parity_case(s, pool_rel, 256, 8, 0.0f, true, false, false, 60200ULL, "release_retest n=256");
        const size_t big_b = md::moe_mpp_a10_scratch_allocated_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t after_rel_b = md::moe_mpp_a10_scratch_allocated_bytes();
        // Run n=256 fresh from 0 bytes to verify growth safely retired small_b (counted in alloc_bytes)
        // and release() freed both active and retired slabs back to 0.
        bad += run_parity_case(s, pool_rel, 256, 8, 0.0f, true, false, false, 60300ULL, "release_fresh n=256");
        const size_t fresh_big_b = md::moe_mpp_a10_scratch_allocated_bytes();
        p::metal_moe_mpp_a10_release_scratch(s);
        const size_t final_b = md::moe_mpp_a10_scratch_allocated_bytes();
        if (small_b == 0 || big_b == 0 || after_rel_b != 0 || final_b != 0 || big_b != small_b + fresh_big_b) {
            std::printf("FAIL scratch_lifecycle: small=%zu grown=%zu fresh=%zu after_rel=%zu final=%zu\n",
                        small_b, big_b, fresh_big_b, after_rel_b, final_b);
            ++bad;
        } else {
            std::printf("PASS scratch_lifecycle (small=%zu + fresh=%zu == grown=%zu [retired accounted], released=0)\n",
                        small_b, fresh_big_b, big_b);
        }

        // 6b. Deferred-combine lease: no 2x geometric doubling on exact<=prev_bytes + fail-closed concurrent defer.
        {
            const int n = 64, n_used = 8;
            std::vector<float> h_x(size_t(n) * size_t(pool_rel.n_embd), 0.1f);
            std::vector<int32_t> h_ids(size_t(n) * size_t(n_used), 0);
            std::vector<float> h_wts(size_t(n) * size_t(n_used), 1.0f / float(n_used));
            for (int t = 0; t < n; ++t) {
                for (int k = 0; k < n_used; ++k) h_ids[size_t(t) * size_t(n_used) + size_t(k)] = k;
            }
            Buffer d_x(h_x), d_ids(h_ids.size() * sizeof(int32_t)), d_wts(h_wts), d_fo(h_x);
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            p::metal_moe_mpp_a10_release_scratch(s);

            p::MetalDeferredMoeCombine dmc1{}, dmc2{};
            const bool ok1 = md::moe_mpp_a10_run_mode(
                2, pool_rel.d_table->as<const void*>(), pool_rel.gu_type, pool_rel.d_type,
                pool_rel.up_off, pool_rel.down_off, pool_rel.n_exp, n_used, pool_rel.n_embd, pool_rel.n_ff,
                n, 0.0f, d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, /*add_to_out=*/true, /*unchunked=*/false, false, false, &dmc1);
            const bool dmc1_ok = dmc1.active && dmc1.ye_h != nullptr;
            const size_t b1 = md::moe_mpp_a10_scratch_allocated_bytes();

            // Second concurrent defer must fail closed without allocating or retiring any slab.
            const bool can_defer_while_held = p::metal_moe_mpp_a10_can_defer_combine(
                pool_rel.gu_type, pool_rel.d_type, pool_rel.up_off, pool_rel.down_off,
                pool_rel.n_exp, n_used, pool_rel.n_embd, pool_rel.n_ff, n, false, false, s);
            const bool ok2 = md::moe_mpp_a10_run_mode(
                2, pool_rel.d_table->as<const void*>(), pool_rel.gu_type, pool_rel.d_type,
                pool_rel.up_off, pool_rel.down_off, pool_rel.n_exp, n_used, pool_rel.n_embd, pool_rel.n_ff,
                n, 0.0f, d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, /*add_to_out=*/true, /*unchunked=*/false, false, false, &dmc2);
            const size_t b_after_reject = md::moe_mpp_a10_scratch_allocated_bytes();

            // Non-deferred same-size calls while dmc1 holds its lease must allocate exact (b1), NEVER 2*b1.
            const bool ok_nd1 = md::moe_mpp_a10_run_mode(
                2, pool_rel.d_table->as<const void*>(), pool_rel.gu_type, pool_rel.d_type,
                pool_rel.up_off, pool_rel.down_off, pool_rel.n_exp, n_used, pool_rel.n_embd, pool_rel.n_ff,
                n, 0.0f, d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, /*add_to_out=*/true, /*unchunked=*/false, false, false, nullptr);
            const size_t b2 = md::moe_mpp_a10_scratch_allocated_bytes();
            const bool ok_nd2 = md::moe_mpp_a10_run_mode(
                2, pool_rel.d_table->as<const void*>(), pool_rel.gu_type, pool_rel.d_type,
                pool_rel.up_off, pool_rel.down_off, pool_rel.n_exp, n_used, pool_rel.n_embd, pool_rel.n_ff,
                n, 0.0f, d_x.as(), d_ids.as<int32_t>(), d_wts.as(), d_fo.as(), s,
                nullptr, /*add_to_out=*/true, /*unchunked=*/false, false, false, nullptr);
            const size_t b3 = md::moe_mpp_a10_scratch_allocated_bytes();

            ck(g::stream_synchronize(s));
            dmc1.reset();
            p::metal_moe_mpp_a10_release_scratch(s);
            const size_t b_rel = md::moe_mpp_a10_scratch_allocated_bytes();

            if (!ok1 || !dmc1_ok || dmc1.active || can_defer_while_held || ok2 || dmc2.active ||
                b1 == 0 || b_after_reject != b1 || !ok_nd1 || !ok_nd2 ||
                b2 != 2u * b1 || b3 != 3u * b1 || b_rel != 0) {
                std::printf("FAIL deferred_lease_growth: ok1=%d can=%d ok2=%d nd=(%d,%d) b=(%zu,%zu,%zu,%zu,%zu)\n",
                            int(ok1), int(can_defer_while_held), int(ok2), int(ok_nd1), int(ok_nd2),
                            b1, b_after_reject, b2, b3, b_rel);
                ++bad;
            } else {
                std::printf("PASS deferred_lease_growth (exclusive fail-closed, linear exact b1=%zu b2=%zu b3=%zu rel=0)\n",
                            b1, b2, b3);
            }
        }

        // 6c. Seam check (#1730 x #1725): metal_moe_mpp_a10_can_defer_combine honors 131K slc4 cap at n=16384
        // on apple10-ultra-192g+ (mode=4) while staying fail-closed on <=128 GiB Ultra or FP16 mode=2.
        {
            struct SeamGuard {
                ~SeamGuard() {
                    p::metal_moe_mpp_a10_set_override(-1);
                    md::set_metal_muse_glimmer_override_for_test(-1);
                    md::set_metal_force_m3_override_for_test(-1);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_hw_topo_override_for_test(nullptr);
                }
            } seam_guard;
            md::MetalHwTopo t_u256{};
            t_u256.is_apple10 = true;
            t_u256.gpu_gen = 17;
            t_u256.gpu_cores = 64;
            t_u256.host_ram_bytes = uint64_t(256) << 30;
            md::MetalHwTopo t_u128 = t_u256;
            t_u128.host_ram_bytes = uint64_t(128) << 30;

            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            md::set_metal_muse_glimmer_override_for_test(0);
            md::set_hw_topo_override_for_test(&t_u256);
            p::metal_moe_mpp_a10_set_override(4);
            const bool can_u256_m4 = p::metal_moe_mpp_a10_can_defer_combine(
                pool_rel.gu_type, pool_rel.d_type, pool_rel.up_off, pool_rel.down_off,
                pool_rel.n_exp, /*n_used=*/8, pool_rel.n_embd, pool_rel.n_ff, /*n=*/16384, false, false, s);
            p::metal_moe_mpp_a10_set_override(2);
            const bool can_u256_m2 = p::metal_moe_mpp_a10_can_defer_combine(
                pool_rel.gu_type, pool_rel.d_type, pool_rel.up_off, pool_rel.down_off,
                pool_rel.n_exp, /*n_used=*/8, pool_rel.n_embd, pool_rel.n_ff, /*n=*/16384, false, false, s);
            md::set_hw_topo_override_for_test(&t_u128);
            p::metal_moe_mpp_a10_set_override(4);
            const bool can_u128_m4 = p::metal_moe_mpp_a10_can_defer_combine(
                pool_rel.gu_type, pool_rel.d_type, pool_rel.up_off, pool_rel.down_off,
                pool_rel.n_exp, /*n_used=*/8, pool_rel.n_embd, pool_rel.n_ff, /*n=*/16384, false, false, s);
            if (!can_u256_m4 || can_u256_m2 || can_u128_m4) {
                std::printf("FAIL can_defer_combine_16k_seam: u256_m4=%d u256_m2=%d u128_m4=%d\n",
                            int(can_u256_m4), int(can_u256_m2), int(can_u128_m4));
                ++bad;
            } else {
                std::printf("PASS can_defer_combine_16k_seam (u256_m4=1 u256_m2=0 u128_m4=0)\n");
            }
        }
    }

    if (do_bench) {
        run_bench(s);
    }
    if (do_bench_q3) {
        bad += run_bench_q3(s);
    }

    ck(g::stream_destroy(s));
    std::printf("\n%s poly_moe_mpp_a10_parity (bad=%d)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad ? 1 : 0;
}
