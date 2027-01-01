// metal/poly_tests/qsa_attend_a10_q8_f16_test.cpp - Policy/tier-whitelist, compile/layout-probe,
// parity vs V3 & FP64 CPU, adversarial edges (empty, sel_cap=0, blk4->pmerge tail handoff, invalid
// sel_ids/merge_keys, extreme Q8 +/-64000 & F16 +/-65504, v3_fast=0 bypass), ICB graph 3x replay,
// multi-chunk QsaMppStore lease, and cold 131K-token perf comparison for Apple10 Ultra & M5 16 GiB QSA Q8_0 & F16 V4.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "../src/poly/qsa_attend_a10_q8_f16.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 256;

inline uint16_t f32_to_f16_bits(float v) noexcept {
    const _Float16 h = _Float16(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) noexcept {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return float(h);
}

struct ScopedRestore {
    bool prev_opt = g::metal::optimize();
    ~ScopedRestore() {
        md::set_qsa_attend_a10_q8_f16_for_test(-1);
        md::set_qsa_prefill_v3_for_test(-1);
        md::set_qsa_prefill_v3_fast_for_test(-1);
        md::set_qsa_v3_cow_for_test(-1);
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_force_m3_override_for_test(-1);
        md::set_mm_backend_for_test(-1);
        g::metal::set_optimize(prev_opt);
    }
};

struct ParityStats {
    float max_abs = 0.0f;
    double cos_sim = 1.0;
    int non_finite = 0;
    int zero_row_errs = 0;
};

ParityStats compute_stats(const std::vector<float>& got, const std::vector<float>& ref,
                          const std::vector<int32_t>* ids, const std::vector<int32_t>* cnt,
                          int rows, int n_head, int sel_cap) {
    ParityStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    bool has_nz = false;
    for (int r = 0; r < rows; ++r) {
        bool any_valid = true;
        if (ids && cnt) {
            const int n = std::clamp((*cnt)[size_t(r)], 0, std::max(0, sel_cap));
            any_valid = false;
            for (int j = 0; j < n; ++j) {
                const int v = (*ids)[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (v >= 0 && v != std::numeric_limits<int32_t>::max()) {
                    any_valid = true;
                    break;
                }
            }
        }
        const size_t row_off = size_t(r) * size_t(n_head) * kDim;
        const size_t row_len = size_t(n_head) * kDim;
        for (size_t i = 0; i < row_len; ++i) {
            const float gv = got[row_off + i];
            const float rv = ref[row_off + i];
            if (!std::isfinite(gv) || !std::isfinite(rv)) {
                ++st.non_finite;
                continue;
            }
            if (!any_valid) {
                if (gv != 0.0f) ++st.zero_row_errs;
                continue;
            }
            has_nz = true;
            st.max_abs = std::max(st.max_abs, std::abs(gv - rv));
            dot += double(gv) * double(rv);
            ng += double(gv) * double(gv);
            nr += double(rv) * double(rv);
        }
    }
    if (has_nz) {
        st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    }
    return st;
}

int check_vs_ref(const std::vector<float>& got, const std::vector<float>& ref,
                 const std::vector<int32_t>* ids, const std::vector<int32_t>* cnt,
                 int rows, int n_head, int sel_cap, const char* label,
                 float max_tol, double min_cos) {
    const ParityStats st = compute_stats(got, ref, ids, cnt, rows, n_head, sel_cap);
    if (st.non_finite > 0 || st.zero_row_errs > 0 || st.max_abs > max_tol || st.cos_sim < min_cos) {
        std::printf("[FAIL] %s: max_abs=%g (tol=%g) cos=%.8f (min=%.8f) non_finite=%d zero_errs=%d\n",
                    label, st.max_abs, max_tol, st.cos_sim, min_cos, st.non_finite, st.zero_row_errs);
        return 1;
    }
    return 0;
}

struct HostQ8Pool {
    std::vector<int8_t> codes;
    std::vector<uint16_t> scales;
    size_t cs = 0;  // code row stride in bytes (>= n_kv * 256, multiple of 32)
    size_t ss = 0;  // scale row stride in uint16_t elements (cs >> 5)
};

void fill_random_q8(HostQ8Pool& pool, int n_rows, int n_kv, std::mt19937& rng,
                    size_t row_cs = 0, float scale_lo = 0.004f, float scale_hi = 0.025f) {
    pool.cs = row_cs ? row_cs : size_t(n_kv) * kDim;
    pool.ss = pool.cs >> 5;
    pool.codes.assign(size_t(n_rows) * pool.cs, int8_t(0));
    pool.scales.assign(size_t(n_rows) * pool.ss, uint16_t(0));
    std::uniform_int_distribution<int> cdist(-127, 127);
    std::uniform_real_distribution<float> sdist(scale_lo, scale_hi);
    for (int r = 0; r < n_rows; ++r) {
        int8_t* cr = pool.codes.data() + size_t(r) * pool.cs;
        uint16_t* sr = pool.scales.data() + size_t(r) * pool.ss;
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            for (int d = 0; d < kDim; ++d) cr[kvh * kDim + d] = int8_t(cdist(rng));
            for (int g = 0; g < 8; ++g) sr[kvh * 8 + g] = f32_to_f16_bits(sdist(rng));
        }
    }
}

void fill_random_f16(std::vector<uint16_t>& buf, int n_rows, int n_kv, std::mt19937& rng,
                     float lo = -1.5f, float hi = 1.5f) {
    buf.resize(size_t(n_rows) * size_t(n_kv) * kDim);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (uint16_t& x : buf) x = f32_to_f16_bits(dist(rng));
}

// Host FP64 reference matching Q8_0 (with optional 2-seg CoW and padded cs) dequantized K/V.
std::vector<float> cpu_attend_q8_ref(const std::vector<float>& q_h,
                                     const HostQ8Pool& k_sfx, const HostQ8Pool& v_sfx,
                                     const HostQ8Pool* k_pfx, const HostQ8Pool* v_pfx,
                                     int pfx_len,
                                     const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                                     int rows, int n_head, int n_kv, int sel_cap, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * kDim, 0.0f);
    std::vector<double> logits, acc(kDim);
    struct EffTok { bool in_pfx; int r_idx; };
    std::vector<EffTok> eff;
    for (int r = 0; r < rows; ++r) {
        const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
        if (n <= 0) continue;
        eff.clear();
        for (int j = 0; j < n; ++j) {
            int cell = ids[size_t(r) * size_t(sel_cap) + size_t(j)];
            if (cell < 0 || cell == std::numeric_limits<int32_t>::max()) continue;
            if (pfx_len > 0 && k_pfx && v_pfx) {
                const bool in_pfx = (cell < pfx_len);
                int r_idx = in_pfx ? cell : (cell - pfx_len);
                if (!in_pfx && ring > 0) r_idx %= ring;
                eff.push_back({in_pfx, r_idx});
            } else {
                if (ring > 0) cell %= ring;
                eff.push_back({false, cell});
            }
        }
        if (eff.empty()) continue;
        logits.resize(eff.size());
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = q_h.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
            double m = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < eff.size(); ++j) {
                const HostQ8Pool& ksrc = eff[j].in_pfx ? *k_pfx : k_sfx;
                const int8_t* kc = ksrc.codes.data() + size_t(eff[j].r_idx) * ksrc.cs + size_t(kvh) * kDim;
                const uint16_t* ks = ksrc.scales.data() + size_t(eff[j].r_idx) * ksrc.ss + size_t(kvh) * 8;
                double dot = 0.0;
                for (int g = 0; g < 8; ++g) {
                    const double sc = double(f16_bits_to_f32(ks[g]));
                    for (int d = 0; d < 32; ++d) {
                        const int idx = g * 32 + d;
                        dot += double(qh[idx]) * (double(kc[idx]) * sc);
                    }
                }
                logits[j] = dot * double(scale);
                if (logits[j] > m) m = logits[j];
            }
            double l = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t j = 0; j < eff.size(); ++j) {
                const double w = std::exp(logits[j] - m);
                l += w;
                const HostQ8Pool& vsrc = eff[j].in_pfx ? *v_pfx : v_sfx;
                const int8_t* vc = vsrc.codes.data() + size_t(eff[j].r_idx) * vsrc.cs + size_t(kvh) * kDim;
                const uint16_t* vs = vsrc.scales.data() + size_t(eff[j].r_idx) * vsrc.ss + size_t(kvh) * 8;
                for (int g = 0; g < 8; ++g) {
                    const double sc = double(f16_bits_to_f32(vs[g]));
                    for (int d = 0; d < 32; ++d) {
                        const int idx = g * 32 + d;
                        acc[size_t(idx)] += w * (double(vc[idx]) * sc);
                    }
                }
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            float* oh = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
            for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
        }
    }
    return out;
}

// Host FP64 reference matching FP16 K/V.
std::vector<float> cpu_attend_f16_ref(const std::vector<float>& q_h,
                                      const std::vector<uint16_t>& k_h, const std::vector<uint16_t>& v_h,
                                      const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                                      int rows, int n_head, int n_kv, int sel_cap, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * kDim, 0.0f);
    std::vector<double> logits, acc(kDim);
    std::vector<int> eff;
    for (int r = 0; r < rows; ++r) {
        const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
        if (n <= 0) continue;
        eff.clear();
        for (int j = 0; j < n; ++j) {
            int cell = ids[size_t(r) * size_t(sel_cap) + size_t(j)];
            if (cell < 0 || cell == std::numeric_limits<int32_t>::max()) continue;
            if (ring > 0) cell %= ring;
            eff.push_back(cell);
        }
        if (eff.empty()) continue;
        logits.resize(eff.size());
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qh = q_h.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
            double m = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < eff.size(); ++j) {
                const uint16_t* kp = k_h.data() + (size_t(eff[j]) * size_t(n_kv) + size_t(kvh)) * kDim;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += double(qh[d]) * double(f16_bits_to_f32(kp[d]));
                logits[j] = dot * double(scale);
                if (logits[j] > m) m = logits[j];
            }
            double l = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t j = 0; j < eff.size(); ++j) {
                const double w = std::exp(logits[j] - m);
                l += w;
                const uint16_t* vp = v_h.data() + (size_t(eff[j]) * size_t(n_kv) + size_t(kvh)) * kDim;
                for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * double(f16_bits_to_f32(vp[d]));
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            float* oh = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
            for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
        }
    }
    return out;
}

// ============================================================================
// Suite 0: Policy, strict apple10-ultra-96g+/64g+/m5-16g whitelist, autotune=0 & can_use guards
// ============================================================================
int test_suite0_policy_and_guards() {
    ScopedRestore guard;
    int bad = 0;

    // Live env check before any test overrides: when STRATA_METAL_AUTOTUNE=0, V4 must be disabled!
    if (!md::metal_autotune_enabled() && md::qsa_attend_a10_q8_f16_enabled()) {
        std::printf("[FAIL] live STRATA_METAL_AUTOTUNE=0 did not disable V4\n");
        ++bad;
    }

    g::metal::set_optimize(true);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_autotune_override_for_test(1);
    md::set_mm_backend_for_test(int(md::MmBackend::Metal4Mpp));
    md::set_qsa_attend_a10_q8_f16_for_test(-1);

    auto make_topo = [](bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gb) {
        md::MetalHwTopo t{};
        t.is_apple10 = is_a10;
        t.is_apple11 = is_a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gb << 30;
        t.working_set_bytes = (ram_gb * 3 / 4) << 30;
        return t;
    };

    const auto t_m3_24g     = make_topo(false, false, 15, 10, 24);
    const auto t_m4_16g     = make_topo(false, false, 16, 10, 16);
    const auto t_m5_16g     = make_topo(true,  false, 17,  8, 16);
    const auto t_m5_8c_24g  = make_topo(true,  false, 17,  8, 24);
    const auto t_m5_10c_16g = make_topo(true,  false, 17, 10, 16);
    const auto t_m5_10c_24g = make_topo(true,  false, 17, 10, 24);
    const auto t_m5_pro_24g = make_topo(true,  false, 17, 20, 24);
    const auto t_m5_pro_32g = make_topo(true,  false, 17, 20, 32);
    const auto t_m5_pro_48g = make_topo(true,  false, 17, 20, 48);
    const auto t_m5_pro_64g = make_topo(true,  false, 17, 20, 64);
    const auto t_m5_max_64g = make_topo(true,  false, 17, 40, 64);
    const auto t_m5_u_96g   = make_topo(true,  false, 17, 64, 96);
    const auto t_m5_u_256g  = make_topo(true,  false, 17, 64, 256);
    const auto t_m5_u_80c   = make_topo(true,  false, 17, 80, 256);
    const auto t_a11_u_128g = make_topo(true,  true,  18, 64, 128);

    auto expect_en = [&](const md::MetalHwTopo& t, bool want, const char* lbl) {
        md::set_hw_topo_override_for_test(&t);
        const bool got = md::qsa_attend_a10_q8_f16_enabled();
        if (got != want) {
            std::printf("[FAIL] policy %s: got=%d want=%d\n", lbl, int(got), int(want));
            ++bad;
        }
    };

    // Strict hardware-tier whitelist: ONLY apple10-ultra-96g+, apple10-64g+ (Pro 16..24c >= 64 GiB),
    // and apple10-m5-16g default ON (zero extrapolation to unmeasured RAM bands or core counts!).
    expect_en(t_m3_24g,     false, "apple9-m3-24g");
    expect_en(t_m4_16g,     false, "apple9-m4-16g");
    expect_en(t_m5_16g,     true,  "apple10-m5-16g");
    expect_en(t_m5_8c_24g,  false, "apple10-8c-24g");
    expect_en(t_m5_10c_16g, false, "apple10-10c-16g");
    expect_en(t_m5_10c_24g, false, "apple10-10c-24g");
    expect_en(t_m5_pro_24g, false, "apple10-pro-24g");
    expect_en(t_m5_pro_32g, false, "apple10-pro-32g");
    expect_en(t_m5_pro_48g, false, "apple10-pro-48g");
    expect_en(t_m5_pro_64g, true,  "apple10-pro-64g");
    expect_en(t_m5_max_64g, false, "apple10-40c-64g");
    expect_en(t_a11_u_128g, false, "apple11-128g");
    expect_en(t_m5_u_96g,   true,  "apple10-ultra-96g");
    expect_en(t_m5_u_256g,  true,  "apple10-ultra-64c-256g");
    expect_en(t_m5_u_80c,   true,  "apple10-ultra-80c-256g");

    // AUTOTUNE=0, FORCE_M3=1, Metal3 backend, optimize=false, override(0) all cleanly disable V4
    // on ALL 3 verified tiers (apple10-ultra-96g+, apple10-64g+, and apple10-m5-16g)!
    for (const auto& verified_topo : {t_m5_u_256g, t_m5_pro_64g, t_m5_16g}) {
        md::set_hw_topo_override_for_test(&verified_topo);
        md::set_metal_autotune_override_for_test(0);
        if (md::qsa_attend_a10_q8_f16_enabled()) { std::printf("[FAIL] autotune=0 did not disable V4\n"); ++bad; }
        md::set_metal_autotune_override_for_test(1);

        md::set_metal_force_m3_override_for_test(1);
        if (md::qsa_attend_a10_q8_f16_enabled()) { std::printf("[FAIL] force_m3=1 did not disable V4\n"); ++bad; }
        md::set_metal_force_m3_override_for_test(0);

        md::set_mm_backend_for_test(int(md::MmBackend::Metal3Simdgroup));
        if (md::qsa_attend_a10_q8_f16_enabled()) { std::printf("[FAIL] Metal3 backend did not disable V4\n"); ++bad; }
        if (md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::Q8, false) ||
            md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::Q8, true) ||
            md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::F16, false)) {
            std::printf("[FAIL] Metal3 backend (without FORCE_M3) did not block ready()/probe\n");
            ++bad;
        }
        md::set_mm_backend_for_test(int(md::MmBackend::Metal4Mpp));

        g::metal::set_optimize(false);
        if (md::qsa_attend_a10_q8_f16_enabled()) { std::printf("[FAIL] optimize=0 did not disable V4\n"); ++bad; }
        g::metal::set_optimize(true);

        md::set_qsa_attend_a10_q8_f16_for_test(0);
        if (md::qsa_attend_a10_q8_f16_enabled()) { std::printf("[FAIL] override(0) did not disable V4\n"); ++bad; }
        md::set_qsa_attend_a10_q8_f16_for_test(-1);
    }

    md::set_qsa_attend_a10_q8_f16_for_test(1);
    expect_en(t_m4_16g, false, "override(1) on apple9");
    md::set_qsa_attend_a10_q8_f16_for_test(-1);

    // F16 CoW ready() must always fail closed.
    md::set_hw_topo_override_for_test(&t_m5_u_256g);
    if (md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::F16, /*has_cow=*/true)) {
        std::printf("[FAIL] ready(F16, has_cow=true) did not return false\n");
        ++bad;
    }

    // can_use_q8 & can_use_f16 rejection checks (geometry, alignment, strides, negative pfx_len, F16 CoW).
    alignas(16) uint8_t d_qh[64]{}, d_kc[64]{}, d_vc[64]{}, d_pkc[64]{}, d_pvc[64]{};
    alignas(16) uint16_t d_ks[32]{}, d_vs[32]{}, d_pks[32]{}, d_pvs[32]{}, d_kf16[64]{}, d_vf16[64]{};
    alignas(16) float d_out[16]{};

    const p::Kvq8 kq8{reinterpret_cast<const int8_t*>(d_kc), d_ks, 0, 0};
    const p::Kvq8 vq8{reinterpret_cast<const int8_t*>(d_vc), d_vs, 0, 0};
    p::QsaKv2Seg pfx{};
    pfx.k.codes = reinterpret_cast<const int8_t*>(d_pkc);
    pfx.k.scales = d_pks;
    pfx.v.codes = reinterpret_cast<const int8_t*>(d_pvc);
    pfx.v.scales = d_pvs;
    pfx.pfx_len = 64;

    auto reject_q8 = [&](const void* qh, const p::Kvq8& kq, const p::Kvq8& vq, const float* out,
                         int dim, int nh, int nkv, int ring, const p::QsaKv2Seg* seg, const char* lbl) {
        if (md::qsa_attend_a10_q8_f16_can_use_q8(qh, kq, vq, out, dim, nh, nkv, ring, seg)) {
            std::printf("[FAIL] can_use_q8 did not reject: %s\n", lbl);
            ++bad;
        }
    };
    reject_q8(d_qh, kq8, vq8, d_out, 256, 16, 2, /*ring=*/64, nullptr, "ring > 0");
    reject_q8(d_qh, kq8, vq8, d_out, 128, 16, 2, 0, nullptr, "dim != 256");
    reject_q8(d_qh, kq8, vq8, d_out, 256, 0,  2, 0, nullptr, "G == 0 (n_head == 0)");
    reject_q8(d_qh, kq8, vq8, d_out, 256, 18, 2, 0, nullptr, "G == 9 (> 8)");
    reject_q8(d_qh, kq8, vq8, d_out, 256, 15, 2, 0, nullptr, "n_head % n_kv != 0");
    reject_q8(d_qh + 4, kq8, vq8, d_out, 256, 16, 2, 0, nullptr, "qh + 4");
    reject_q8(d_qh, kq8, vq8, d_out + 1, 256, 16, 2, 0, nullptr, "out + 1");
    {
        p::Kvq8 bad_k = kq8; bad_k.codes = reinterpret_cast<const int8_t*>(d_kc + 8);
        reject_q8(d_qh, bad_k, vq8, d_out, 256, 16, 2, 0, nullptr, "kq8.codes + 8 (not 16B aligned)");
    }
    {
        p::Kvq8 bad_v = vq8; bad_v.codes = reinterpret_cast<const int8_t*>(d_vc + 4);
        reject_q8(d_qh, kq8, bad_v, d_out, 256, 16, 2, 0, nullptr, "vq8.codes + 4");
    }
    {
        p::Kvq8 bad_ks = kq8; bad_ks.scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(d_ks) + 1);
        reject_q8(d_qh, bad_ks, vq8, d_out, 256, 16, 2, 0, nullptr, "kq8.scales + 1B");
    }
    {
        p::Kvq8 bad_vs = vq8; bad_vs.scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(d_vs) + 1);
        reject_q8(d_qh, kq8, bad_vs, d_out, 256, 16, 2, 0, nullptr, "vq8.scales + 1B");
    }
    {
        p::Kvq8 bad_rs = kq8; bad_rs.rs = 2 * 256 + 16;
        reject_q8(d_qh, bad_rs, vq8, d_out, 256, 16, 2, 0, nullptr, "k_cs not 32B aligned");
    }
    {
        p::Kvq8 bad_rs = vq8; bad_rs.rs = 256;
        reject_q8(d_qh, kq8, bad_rs, d_out, 256, 16, 2, 0, nullptr, "v_cs < n_kv * 256");
    }
    {
        p::Kvq8 bad_ss = kq8; bad_ss.ss = 7;
        reject_q8(d_qh, bad_ss, vq8, d_out, 256, 16, 2, 0, nullptr, "kq8.ss != k_cs >> 5");
    }
    {
        p::QsaKv2Seg bad_pfx = pfx; bad_pfx.pfx_len = -4;
        reject_q8(d_qh, kq8, vq8, d_out, 256, 16, 2, 0, &bad_pfx, "pfx_len < 0");
    }
    {
        p::QsaKv2Seg bad_pfx = pfx; bad_pfx.k.codes = reinterpret_cast<const int8_t*>(d_pkc + 8);
        reject_q8(d_qh, kq8, vq8, d_out, 256, 16, 2, 0, &bad_pfx, "pfx.k.codes + 8");
    }
    {
        p::QsaKv2Seg bad_pfx = pfx; bad_pfx.v.scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(d_pvs) + 1);
        reject_q8(d_qh, kq8, vq8, d_out, 256, 16, 2, 0, &bad_pfx, "pfx.v.scales + 1B");
    }
    {
        p::QsaKv2Seg bad_pfx = pfx; bad_pfx.v.codes = nullptr;
        reject_q8(d_qh, kq8, vq8, d_out, 256, 16, 2, 0, &bad_pfx, "pfx.v.codes == nullptr");
    }

    auto reject_f16 = [&](const void* qh, const void* ks, const void* vs, const float* out,
                          int dim, int nh, int nkv, int ring, const p::QsaKv2Seg* seg, const char* lbl) {
        if (md::qsa_attend_a10_q8_f16_can_use_f16(qh, ks, vs, out, dim, nh, nkv, ring, seg)) {
            std::printf("[FAIL] can_use_f16 did not reject: %s\n", lbl);
            ++bad;
        }
    };
    reject_f16(d_qh, d_kf16, d_vf16, d_out, 256, 16, 2, /*ring=*/64, nullptr, "ring > 0");
    reject_f16(d_qh, d_kf16, d_vf16, d_out, 128, 16, 2, 0, nullptr, "dim != 256");
    reject_f16(d_qh, d_kf16, d_vf16, d_out, 256, 0,  2, 0, nullptr, "G == 0");
    reject_f16(d_qh, d_kf16, d_vf16, d_out, 256, 18, 2, 0, nullptr, "G == 9");
    reject_f16(d_qh + 4, d_kf16, d_vf16, d_out, 256, 16, 2, 0, nullptr, "qh + 4");
    reject_f16(d_qh, reinterpret_cast<const uint8_t*>(d_kf16) + 8, d_vf16, d_out, 256, 16, 2, 0, nullptr, "keys + 8");
    reject_f16(d_qh, d_kf16, reinterpret_cast<const uint8_t*>(d_vf16) + 4, d_out, 256, 16, 2, 0, nullptr, "vals + 4");
    reject_f16(d_qh, d_kf16, d_vf16, d_out + 1, 256, 16, 2, 0, nullptr, "out + 1");
    reject_f16(d_qh, nullptr, d_vf16, d_out, 256, 16, 2, 0, nullptr, "keys == nullptr");
    reject_f16(d_qh, d_kf16, d_vf16, d_out, 256, 16, 2, 0, &pfx, "F16 rejects CoW (pfx_len > 0)");
    {
        p::QsaKv2Seg bad_pfx = pfx; bad_pfx.pfx_len = -1;
        reject_f16(d_qh, d_kf16, d_vf16, d_out, 256, 16, 2, 0, &bad_pfx, "F16 rejects pfx_len < 0");
    }

    // Direct-dispatch precondition guards must throw std::invalid_argument and dispatch 0 GPU kernels.
    {
        alignas(4) int32_t d_ids[4]{}, d_cnt[4]{};
        const uint64_t disp0 = g::metal::stats().dispatches;
        auto expect_throw = [&](auto&& fn, const char* lbl) {
            bool threw = false;
            try { fn(); } catch (const std::invalid_argument&) { threw = true; }
            if (!threw) {
                std::printf("[FAIL] direct dispatch did not reject: %s\n", lbl);
                ++bad;
            }
        };
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(nullptr, kq8, vq8, d_ids, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 null qh");
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(d_qh, kq8, vq8, nullptr, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 sel_cap>0 null sel_ids");
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(d_qh, kq8, vq8, d_ids, -1, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 sel_cap<0");
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(d_qh, kq8, vq8, d_ids, 4, nullptr, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 null sel_count");
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(d_qh, kq8, vq8, d_ids, 4, d_cnt, nullptr, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 null out");
        expect_throw([&] { md::qsa_attend_a10_q8_dispatch(d_qh, p::Kvq8{}, vq8, d_ids, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "q8 null kq8");
        expect_throw([&] {
            p::QsaKv2Seg bp = pfx; bp.v.codes = nullptr;
            md::qsa_attend_a10_q8_dispatch(d_qh, kq8, vq8, d_ids, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr, &bp);
        }, "q8 null pfx.v.codes");
        expect_throw([&] { md::qsa_attend_a10_f16_dispatch(d_qh, nullptr, d_vf16, d_ids, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "f16 null keys");
        expect_throw([&] { md::qsa_attend_a10_f16_dispatch(d_qh, d_kf16, d_vf16, nullptr, 4, d_cnt, d_out, 256, 16, 2, 4, 0.0625f, nullptr); }, "f16 sel_cap>0 null sel_ids");
        expect_throw([&] { md::qsa_attend_a10_f16_dispatch(d_qh, d_kf16, d_vf16, d_ids, 4, d_cnt, d_out, 128, 16, 2, 4, 0.0625f, nullptr); }, "f16 dim!=256");
        if (g::metal::stats().dispatches != disp0) {
            std::printf("[FAIL] rejected direct dispatch incremented GPU dispatch count\n");
            ++bad;
        }
    }

    std::printf("[%s] Suite 0: policy, strict apple10-ultra-96g+/64g+/m5-16g whitelist, autotune=0, mm_backend_is_m4 & dispatch guards (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Suite 1: 4/4 pipeline compile (max_threads=1024) + 1-TG layout probe (0 alloc/disp delta)
// ============================================================================
int test_suite1_compile_and_probe() {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    md::set_metal_force_m3_override_for_test(0);
    int bad = 0;

    const std::string& src = md::qsa_attend_a10_q8_f16_source();
    if (src.empty()) {
        std::printf("[FAIL] qsa_attend_a10_q8_f16_source() is empty\n");
        return 1;
    }
    const char* kNames[] = {
        "q4_qsa_attend_a10_q8_v4",
        "q4_qsa_attend_a10_q8_v4_cow",
        "q4_qsa_attend_a10_f16_v4",
        "q4_qsa_attend_a10_q8_f16_layout_probe",
    };
    for (const char* k : kNames) {
        std::string err;
        auto* pipe = md::pipeline("poly_qsa_attend_a10_q8_f16", src.c_str(), k, err, /*fast_math=*/false);
        if (!pipe) {
            std::printf("[FAIL] compile %s (fast_math=false): %s\n", k, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pipe);
        if (mt < 256u) {
            std::printf("[FAIL] %s max_threads=%u < 256\n", k, mt);
            ++bad;
        } else {
            std::printf("  [OK] %s: max_threads=%u\n", k, mt);
        }
    }

    const size_t alloc0 = g::metal::current_allocated_bytes();
    const uint64_t disp0 = g::metal::stats().dispatches;
    const bool r_q8  = md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::Q8,  false);
    const bool r_cow = md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::Q8,  true);
    const bool r_f16 = md::qsa_attend_a10_q8_f16_ready(md::QsaAttendA10KvFmt::F16, false);
    const size_t alloc1 = g::metal::current_allocated_bytes();
    const uint64_t disp1 = g::metal::stats().dispatches;
    if (!r_q8 || !r_cow || !r_f16) {
        std::printf("[FAIL] ready() failed: q8=%d q8_cow=%d f16=%d\n", int(r_q8), int(r_cow), int(r_f16));
        ++bad;
    }
    if (alloc1 != alloc0 || disp1 != disp0) {
        std::printf("[FAIL] layout probe leaked runtime state: alloc_delta=%zd disp_delta=%llu\n",
                    static_cast<ptrdiff_t>(alloc1) - static_cast<ptrdiff_t>(alloc0),
                    (unsigned long long) (disp1 - disp0));
        ++bad;
    }

    std::printf("[%s] Suite 1: compile-check (4/4 fast_math=false pipelines + 1-TG layout probe PASS, 0 B alloc & 0 disp delta)\n",
                bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// Helpers to compare V4 (override=1) vs V3 (override=0) & FP64 CPU through q4_qsa_attend_v3_raw.
int run_and_compare_q8(g::Stream s, const std::vector<float>& q_h,
                       const p::Kvq8& kq8, const p::Kvq8& vq8,
                       const HostQ8Pool& ks_h, const HostQ8Pool& vs_h,
                       const p::QsaKv2Seg* pfx,
                       const HostQ8Pool* kp_h, const HostQ8Pool* vp_h,
                       const std::vector<int32_t>& ids_h, const std::vector<int32_t>& cnt_h,
                       const std::vector<int32_t>* merge_keys_h,
                       int rows, int n_head, int n_kv, int sel_cap, float scale,
                       const char* label, float tol_vs_v3 = 1e-5f, float tol_vs_cpu = 5e-3f) {
    int bad = 0;
    const size_t n_out = size_t(rows) * size_t(n_head) * kDim;
    const size_t part_floats = p::q4_qsa_attend_nvfp4_v3_qh_floats(n_kv, std::max(8, rows));

    Buffer dq(q_h);
    Buffer dids(std::max<size_t>(1, ids_h.size()) * sizeof(int32_t));
    if (!ids_h.empty()) dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer dcnt(cnt_h.size() * sizeof(int32_t));
    dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer dmk(std::max<size_t>(1, merge_keys_h ? merge_keys_h->size() : 1) * sizeof(int32_t));
    if (merge_keys_h && !merge_keys_h->empty()) dmk.put(merge_keys_h->data(), merge_keys_h->size() * sizeof(int32_t));
    const int32_t* mk_ptr = (merge_keys_h && !merge_keys_h->empty()) ? dmk.as<int32_t>() : nullptr;

    Buffer dpart(part_floats * sizeof(float));
    Buffer dout_v3(n_out * sizeof(float)), dout_v4(n_out * sizeof(float));
    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    md::set_qsa_attend_a10_q8_f16_for_test(0);
    ck(g::memset_async(dout_v3.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq8, vq8,
                                  dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                  dout_v3.as(), dpart.as(), part_floats,
                                  kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, pfx, mk_ptr)) {
        std::printf("[FAIL] %s: V3 baseline Q8 raw returned false\n", label);
        return 1;
    }

    md::set_qsa_attend_a10_q8_f16_for_test(1);
    ck(g::memset_async(dout_v4.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq8, vq8,
                                  dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                  dout_v4.as(), dpart.as(), part_floats,
                                  kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, pfx, mk_ptr)) {
        std::printf("[FAIL] %s: V4 candidate Q8 raw returned false\n", label);
        return 1;
    }
    ck(g::stream_synchronize(s));

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (store_after != store_before) {
        std::printf("[FAIL] %s: qsa_mpp_store_bytes delta=%zd (expected 0)\n",
                    label, static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++bad;
    }

    const auto got_v3 = dout_v3.read(n_out);
    const auto got_v4 = dout_v4.read(n_out);
    const auto cpu_ref = cpu_attend_q8_ref(q_h, ks_h, vs_h, kp_h, vp_h, pfx ? pfx->pfx_len : 0,
                                           ids_h, cnt_h, rows, n_head, n_kv, sel_cap, scale, /*ring=*/0);
    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs V3)", label);
    bad += check_vs_ref(got_v4, got_v3, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_v3, 0.999999);
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs CPU)", label);
    bad += check_vs_ref(got_v4, cpu_ref, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_cpu, 0.99999);
    return bad;
}

int run_and_compare_f16(g::Stream s, const std::vector<float>& q_h,
                        const uint16_t* dk_ptr, const uint16_t* dv_ptr,
                        const std::vector<uint16_t>& k_h, const std::vector<uint16_t>& v_h,
                        const std::vector<int32_t>& ids_h, const std::vector<int32_t>& cnt_h,
                        const std::vector<int32_t>* merge_keys_h,
                        int rows, int n_head, int n_kv, int sel_cap, float scale,
                        const char* label, float tol_vs_v3 = 1e-5f, float tol_vs_cpu = 5e-3f) {
    int bad = 0;
    const size_t n_out = size_t(rows) * size_t(n_head) * kDim;
    const size_t part_floats = p::q4_qsa_attend_nvfp4_v3_qh_floats(n_kv, std::max(8, rows));

    Buffer dq(q_h);
    Buffer dids(std::max<size_t>(1, ids_h.size()) * sizeof(int32_t));
    if (!ids_h.empty()) dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer dcnt(cnt_h.size() * sizeof(int32_t));
    dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer dmk(std::max<size_t>(1, merge_keys_h ? merge_keys_h->size() : 1) * sizeof(int32_t));
    if (merge_keys_h && !merge_keys_h->empty()) dmk.put(merge_keys_h->data(), merge_keys_h->size() * sizeof(int32_t));
    const int32_t* mk_ptr = (merge_keys_h && !merge_keys_h->empty()) ? dmk.as<int32_t>() : nullptr;

    Buffer dpart(part_floats * sizeof(float));
    Buffer dout_v3(n_out * sizeof(float)), dout_v4(n_out * sizeof(float));
    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);

    md::set_qsa_attend_a10_q8_f16_for_test(0);
    ck(g::memset_async(dout_v3.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_raw(dq.as(), dk_ptr, dv_ptr, p::Kvq8{}, p::Kvq8{},
                                  dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                  dout_v3.as(), dpart.as(), part_floats,
                                  kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, nullptr, mk_ptr)) {
        std::printf("[FAIL] %s: V3 baseline F16 raw returned false\n", label);
        return 1;
    }

    md::set_qsa_attend_a10_q8_f16_for_test(1);
    ck(g::memset_async(dout_v4.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_raw(dq.as(), dk_ptr, dv_ptr, p::Kvq8{}, p::Kvq8{},
                                  dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                  dout_v4.as(), dpart.as(), part_floats,
                                  kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, nullptr, mk_ptr)) {
        std::printf("[FAIL] %s: V4 candidate F16 raw returned false\n", label);
        return 1;
    }
    ck(g::stream_synchronize(s));

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (store_after != store_before) {
        std::printf("[FAIL] %s: qsa_mpp_store_bytes delta=%zd (expected 0)\n",
                    label, static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++bad;
    }

    const auto got_v3 = dout_v3.read(n_out);
    const auto got_v4 = dout_v4.read(n_out);
    const auto cpu_ref = cpu_attend_f16_ref(q_h, k_h, v_h, ids_h, cnt_h, rows, n_head, n_kv, sel_cap, scale, /*ring=*/0);
    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs V3)", label);
    bad += check_vs_ref(got_v4, got_v3, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_v3, 0.999999);
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs CPU)", label);
    bad += check_vs_ref(got_v4, cpu_ref, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_cpu, 0.99999);
    return bad;
}

// ============================================================================
// Suite 2: Full parity vs V3 & FP64 CPU (rows=64, G in {1,4,8}, Q8 non-CoW +
//          2-seg CoW with unaligned pfx_len, F16, all 3 sel_ids regimes + merge_keys)
// ============================================================================
int test_suite2_full_parity(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2;
    constexpr int kCells = 4096;
    const float scale = 1.0f / std::sqrt(float(kDim));
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    // 2a) Q8_0 non-CoW (contiguous + padded rs) and F16 across rows=64, G in {1, 4, 8}
    HostQ8Pool kq8_h, vq8_h, kq8_pad_h, vq8_pad_h;
    fill_random_q8(kq8_h, kCells, kNKv, rng);
    fill_random_q8(vq8_h, kCells, kNKv, rng);
    fill_random_q8(kq8_pad_h, kCells, kNKv, rng, /*row_cs=*/size_t(kNKv) * kDim + 64ULL);
    fill_random_q8(vq8_pad_h, kCells, kNKv, rng, /*row_cs=*/size_t(kNKv) * kDim + 64ULL);

    Buffer dkc(kq8_h.codes.size()), dks(kq8_h.scales.size() * 2);
    Buffer dvc(vq8_h.codes.size()), dvs(vq8_h.scales.size() * 2);
    dkc.put(kq8_h.codes.data(), kq8_h.codes.size());
    dks.put(kq8_h.scales.data(), kq8_h.scales.size() * 2);
    dvc.put(vq8_h.codes.data(), vq8_h.codes.size());
    dvs.put(vq8_h.scales.data(), vq8_h.scales.size() * 2);
    const p::Kvq8 kq8{dkc.as<int8_t>(), dks.as<uint16_t>(), 0, 0};
    const p::Kvq8 vq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), 0, 0};

    Buffer dkc_p(kq8_pad_h.codes.size()), dks_p(kq8_pad_h.scales.size() * 2);
    Buffer dvc_p(vq8_pad_h.codes.size()), dvs_p(vq8_pad_h.scales.size() * 2);
    dkc_p.put(kq8_pad_h.codes.data(), kq8_pad_h.codes.size());
    dks_p.put(kq8_pad_h.scales.data(), kq8_pad_h.scales.size() * 2);
    dvc_p.put(vq8_pad_h.codes.data(), vq8_pad_h.codes.size());
    dvs_p.put(vq8_pad_h.scales.data(), vq8_pad_h.scales.size() * 2);
    const p::Kvq8 kq8_pad{dkc_p.as<int8_t>(), dks_p.as<uint16_t>(), kq8_pad_h.cs, 0};
    const p::Kvq8 vq8_pad{dvc_p.as<int8_t>(), dvs_p.as<uint16_t>(), vq8_pad_h.cs, 0};

    std::vector<uint16_t> kf16_h, vf16_h;
    fill_random_f16(kf16_h, kCells, kNKv, rng);
    fill_random_f16(vf16_h, kCells, kNKv, rng);
    Buffer dkf16(kf16_h.size() * 2), dvf16(vf16_h.size() * 2);
    dkf16.put(kf16_h.data(), kf16_h.size() * 2);
    dvf16.put(vf16_h.data(), vf16_h.size() * 2);

    // G in {1, 4, 8} at rows=64 with blk4 ~80% overlap + partial tails + merge_keys
    for (int G : {1, 4, 8}) {
        constexpr int kRows = 64, kCap = 260;
        const int n_head = kNKv * G;
        std::vector<float> q_h(size_t(kRows) * size_t(n_head) * kDim);
        for (float& x : q_h) x = qdist(rng);

        // Regime 1: blk4 ~80% overlap + partial tails
        std::vector<int32_t> ids_blk4(size_t(kRows) * kCap, 0), cnt_blk4(kRows, 0);
        for (int pair = 0; pair < kRows / 2; ++pair) {
            std::vector<int32_t> b0, b1;
            const int nb = 44 + (pair % 17);
            for (int b = 0; b < nb; ++b) {
                const int blk = 4 + b * 6 + ((b % 5 == 0) ? 2 : 0);
                b0.push_back(blk);
                b1.push_back((b % 5 != 0) ? blk : (blk + 1));
            }
            std::sort(b0.begin(), b0.end()); b0.erase(std::unique(b0.begin(), b0.end()), b0.end());
            std::sort(b1.begin(), b1.end()); b1.erase(std::unique(b1.begin(), b1.end()), b1.end());
            auto fill_b = [&](int r, const std::vector<int32_t>& bs, int tail_n) {
                int idx = 0;
                for (int b : bs) {
                    for (int k = 0; k < 4 && idx < kCap; ++k) ids_blk4[size_t(r) * kCap + size_t(idx++)] = b * 4 + k;
                }
                const int tbase = bs.empty() ? 0 : (bs.back() + 2) * 4;
                for (int t = 0; t < tail_n && idx < kCap; ++t) ids_blk4[size_t(r) * kCap + size_t(idx++)] = tbase + t;
                cnt_blk4[size_t(r)] = idx;
            };
            fill_b(pair * 2 + 0, b0, pair % 4);
            fill_b(pair * 2 + 1, b1, (pair + 1) % 4);
        }

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "q8_noncow_G%d_R64_blk4", G);
        bad += run_and_compare_q8(s, q_h, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                  ids_blk4, cnt_blk4, nullptr, kRows, n_head, kNKv, kCap, scale, lbl);
        if (G == 8) {
            bad += run_and_compare_q8(s, q_h, kq8_pad, vq8_pad, kq8_pad_h, vq8_pad_h, nullptr, nullptr, nullptr,
                                      ids_blk4, cnt_blk4, nullptr, kRows, n_head, kNKv, kCap, scale,
                                      "q8_noncow_G8_R64_padded_rs");
        }
        std::snprintf(lbl, sizeof(lbl), "f16_G%d_R64_blk4", G);
        bad += run_and_compare_f16(s, q_h, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                   ids_blk4, cnt_blk4, nullptr, kRows, n_head, kNKv, kCap, scale, lbl);

        // Regime 2 (sorted idx_block=1), Regime 3 (unsorted/dup/neg), Regime 4 (merge_keys) at G=8 and G=4
        if (G == 4 || G == 8) {
            std::vector<int32_t> ids_s1(size_t(kRows) * kCap, 0), cnt_s1(kRows, 0);
            for (int r = 0; r < kRows; ++r) {
                std::vector<int32_t> v;
                const int n = 19 + (r * 13) % 180;
                for (int j = 0; j < n; ++j) v.push_back((r * 7 + j * 5 + (j % 3)) % kCells);
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                cnt_s1[size_t(r)] = int(v.size());
                for (size_t j = 0; j < v.size(); ++j) ids_s1[size_t(r) * kCap + j] = v[j];
            }
            std::snprintf(lbl, sizeof(lbl), "q8_noncow_G%d_sorted_s1", G);
            bad += run_and_compare_q8(s, q_h, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                      ids_s1, cnt_s1, nullptr, kRows, n_head, kNKv, kCap, scale, lbl);
            std::snprintf(lbl, sizeof(lbl), "f16_G%d_sorted_s1", G);
            bad += run_and_compare_f16(s, q_h, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                       ids_s1, cnt_s1, nullptr, kRows, n_head, kNKv, kCap, scale, lbl);

            // Regime 4: non-null merge_keys (paged logical -> physical IDs)
            std::vector<int32_t> mk_h(size_t(kRows) * kCap, 0), pids_h(size_t(kRows) * kCap, 0), cnt_mk(kRows, 0);
            std::vector<int32_t> page_map(kCells);
            for (int i = 0; i < kCells; ++i) page_map[size_t(i)] = (i * 257 + 13) % kCells;
            for (int r = 0; r < kRows; ++r) {
                const int n = 40 + (r * 7) % 120;
                cnt_mk[size_t(r)] = n;
                for (int j = 0; j < n; ++j) {
                    const int lkey = (r & 1) ? (j * 2 + (j % 3 == 0 ? 1 : 0)) : (j * 2);
                    mk_h[size_t(r) * kCap + size_t(j)] = lkey;
                    pids_h[size_t(r) * kCap + size_t(j)] = page_map[size_t(lkey % kCells)];
                }
            }
            std::snprintf(lbl, sizeof(lbl), "q8_noncow_G%d_merge_keys", G);
            bad += run_and_compare_q8(s, q_h, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                      pids_h, cnt_mk, &mk_h, kRows, n_head, kNKv, kCap, scale, lbl);
            std::snprintf(lbl, sizeof(lbl), "f16_G%d_merge_keys", G);
            bad += run_and_compare_f16(s, q_h, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                       pids_h, cnt_mk, &mk_h, kRows, n_head, kNKv, kCap, scale, lbl);
        }
    }

    // 2b) 2-seg CoW Q8_0: aligned (pfx_len = 192) & unaligned large seam (pfx_len = 168971) across G in {1, 4, 8}
    for (int pfx_len : {192, 168971}) {
        const int sfx_cells = 1024;
        const size_t row_cs = (pfx_len == 192) ? (size_t(kNKv) * kDim + 64ULL) : (size_t(kNKv) * kDim);
        HostQ8Pool kp_h, vp_h, ks_h, vs_h;
        fill_random_q8(kp_h, pfx_len, kNKv, rng, row_cs);
        fill_random_q8(vp_h, pfx_len, kNKv, rng, row_cs);
        fill_random_q8(ks_h, sfx_cells, kNKv, rng, row_cs);
        fill_random_q8(vs_h, sfx_cells, kNKv, rng, row_cs);

        Buffer dkpc(kp_h.codes.size()), dkps(kp_h.scales.size() * 2);
        Buffer dvpc(vp_h.codes.size()), dvps(vp_h.scales.size() * 2);
        Buffer dksc(ks_h.codes.size()), dkss(ks_h.scales.size() * 2);
        Buffer dvsc(vs_h.codes.size()), dvss(vs_h.scales.size() * 2);
        dkpc.put(kp_h.codes.data(), kp_h.codes.size()); dkps.put(kp_h.scales.data(), kp_h.scales.size() * 2);
        dvpc.put(vp_h.codes.data(), vp_h.codes.size()); dvps.put(vp_h.scales.data(), vp_h.scales.size() * 2);
        dksc.put(ks_h.codes.data(), ks_h.codes.size()); dkss.put(ks_h.scales.data(), ks_h.scales.size() * 2);
        dvsc.put(vs_h.codes.data(), vs_h.codes.size()); dvss.put(vs_h.scales.data(), vs_h.scales.size() * 2);

        const p::Kvq8 kq_sfx{dksc.as<int8_t>(), dkss.as<uint16_t>(), row_cs, 0};
        const p::Kvq8 vq_sfx{dvsc.as<int8_t>(), dvss.as<uint16_t>(), row_cs, 0};
        p::QsaKv2Seg pfx{};
        pfx.k.codes = dkpc.as<int8_t>(); pfx.k.scales = dkps.as<uint16_t>();
        pfx.v.codes = dvpc.as<int8_t>(); pfx.v.scales = dvps.as<uint16_t>();
        pfx.pfx_len = pfx_len;

        const std::initializer_list<int> g_list = (pfx_len == 168971) ? std::initializer_list<int>{1, 4, 8}
                                                                      : std::initializer_list<int>{8};
        for (int G : g_list) {
            constexpr int kRows = 64, kCap = 128;
            const int n_head = kNKv * G;
            std::vector<float> q_h(size_t(kRows) * size_t(n_head) * kDim);
            for (float& x : q_h) x = qdist(rng);

            std::vector<int32_t> ids_c(size_t(kRows) * kCap, 0), cnt_c(kRows, 0);
            auto set_r = [&](int r, const std::vector<int32_t>& v) {
                const int n = std::min<int>(int(v.size()), kCap);
                cnt_c[size_t(r)] = n;
                for (int j = 0; j < n; ++j) ids_c[size_t(r) * kCap + size_t(j)] = v[size_t(j)];
            };
            auto rng_v = [&](int lo, int hi, int step = 1) {
                std::vector<int32_t> v;
                for (int x = lo; x < hi && int(v.size()) < kCap; x += step) v.push_back(x);
                return v;
            };
            const int seam_blk = (pfx_len - 32) & ~3;
            for (int r = 0; r < kRows; ++r) {
                const int pat = r % 16;
                if (pat == 0) set_r(r, rng_v(0, 64));
                else if (pat == 1) set_r(r, rng_v(std::max(0, pfx_len - 96) & ~3, pfx_len));
                else if (pat == 2) set_r(r, rng_v(pfx_len, pfx_len + 64));
                else if (pat == 3) set_r(r, rng_v(pfx_len + 128, pfx_len + 200));
                else if (pat == 4) set_r(r, rng_v(seam_blk, seam_blk + 100));
                else if (pat == 5) set_r(r, rng_v(seam_blk + 4, seam_blk + 103));
                else if (pat == 6) set_r(r, rng_v(pfx_len - 20, pfx_len + 45, 2));
                else if (pat == 7) set_r(r, rng_v(pfx_len - 19, pfx_len + 46, 2));
                else if (pat == 8) set_r(r, {pfx_len + 50, pfx_len - 1, pfx_len, pfx_len - 2, pfx_len + 1, 0, pfx_len + 50, -1});
                else if (pat == 9) set_r(r, {pfx_len, pfx_len - 1, pfx_len + 300, 12, pfx_len - 3});
                else if (pat == 10 || pat == 13) set_r(r, {});
                else if (pat == 11 || pat == 12) set_r(r, rng_v(seam_blk, seam_blk + 40));
                else if (pat == 14) set_r(r, rng_v(0, 128));
                else set_r(r, rng_v(pfx_len - 4, pfx_len + 124));
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "q8_cow_pfx%d_G%d_R64", pfx_len, G);
            bad += run_and_compare_q8(s, q_h, kq_sfx, vq_sfx, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                      ids_c, cnt_c, nullptr, kRows, n_head, kNKv, kCap, scale, lbl);
        }
    }

    std::printf("[%s] Suite 2: full parity vs V3 & FP64 CPU (rows=64, G in {1,4,8}, Q8 non-CoW/padded/CoW unaligned seam, F16, merge_keys; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Suite 3: Adversarial edges across Q8 non-CoW, Q8 CoW, and F16
// ============================================================================
int test_suite3_adversarial_edges(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kCells = 4096, kPfx = 512, kSfx = 3584;
    const float scale = 1.0f / std::sqrt(float(kDim));
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    HostQ8Pool kq8_h, vq8_h, kp_h, vp_h, ks_h, vs_h;
    fill_random_q8(kq8_h, kCells, kNKv, rng);
    fill_random_q8(vq8_h, kCells, kNKv, rng);
    fill_random_q8(kp_h, kPfx, kNKv, rng);
    fill_random_q8(vp_h, kPfx, kNKv, rng);
    fill_random_q8(ks_h, kSfx, kNKv, rng);
    fill_random_q8(vs_h, kSfx, kNKv, rng);
    std::vector<uint16_t> kf16_h, vf16_h;
    fill_random_f16(kf16_h, kCells, kNKv, rng);
    fill_random_f16(vf16_h, kCells, kNKv, rng);

    Buffer dkc(kq8_h.codes.size()), dks(kq8_h.scales.size() * 2);
    Buffer dvc(vq8_h.codes.size()), dvs(vq8_h.scales.size() * 2);
    dkc.put(kq8_h.codes.data(), kq8_h.codes.size()); dks.put(kq8_h.scales.data(), kq8_h.scales.size() * 2);
    dvc.put(vq8_h.codes.data(), vq8_h.codes.size()); dvs.put(vq8_h.scales.data(), vq8_h.scales.size() * 2);
    const p::Kvq8 kq8{dkc.as<int8_t>(), dks.as<uint16_t>(), 0, 0};
    const p::Kvq8 vq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), 0, 0};

    Buffer dkpc(kp_h.codes.size()), dkps(kp_h.scales.size() * 2);
    Buffer dvpc(vp_h.codes.size()), dvps(vp_h.scales.size() * 2);
    Buffer dksc(ks_h.codes.size()), dkss(ks_h.scales.size() * 2);
    Buffer dvsc(vs_h.codes.size()), dvss(vs_h.scales.size() * 2);
    dkpc.put(kp_h.codes.data(), kp_h.codes.size()); dkps.put(kp_h.scales.data(), kp_h.scales.size() * 2);
    dvpc.put(vp_h.codes.data(), vp_h.codes.size()); dvps.put(vp_h.scales.data(), vp_h.scales.size() * 2);
    dksc.put(ks_h.codes.data(), ks_h.codes.size()); dkss.put(ks_h.scales.data(), ks_h.scales.size() * 2);
    dvsc.put(vs_h.codes.data(), vs_h.codes.size()); dvss.put(vs_h.scales.data(), vs_h.scales.size() * 2);
    const p::Kvq8 kq_sfx{dksc.as<int8_t>(), dkss.as<uint16_t>(), 0, 0};
    const p::Kvq8 vq_sfx{dvsc.as<int8_t>(), dvss.as<uint16_t>(), 0, 0};
    p::QsaKv2Seg pfx{};
    pfx.k.codes = dkpc.as<int8_t>(); pfx.k.scales = dkps.as<uint16_t>();
    pfx.v.codes = dvpc.as<int8_t>(); pfx.v.scales = dvps.as<uint16_t>();
    pfx.pfx_len = kPfx;

    Buffer dkf16(kf16_h.size() * 2), dvf16(vf16_h.size() * 2);
    dkf16.put(kf16_h.data(), kf16_h.size() * 2);
    dvf16.put(vf16_h.data(), vf16_h.size() * 2);

    // 3a) Odd rows {1, 2, 3, 13} + 0/0 empty + half-empty + sel_count sweep {0..2048}
    {
        for (int rows : {1, 2, 3, 13}) {
            constexpr int kCap = 96;
            std::vector<float> q_h(size_t(rows) * kNHead * kDim);
            for (float& x : q_h) x = qdist(rng);
            std::vector<int32_t> ids_h(size_t(rows) * kCap, 0), cnt_h(rows, 0);
            for (int r = 0; r < rows; ++r) {
                int n = (r == 0 && rows >= 2) ? 0 : (1 + ((r * 19 + 7) % (kCap - 1)));
                if (rows == 13 && (r == 0 || r == 1 || r == 4)) n = 0;
                cnt_h[size_t(r)] = n;
                const int base = (r * 32) % (kCells - kCap);
                for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = base + j;
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "edge_q8_R%d", rows);
            bad += run_and_compare_q8(s, q_h, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                      ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, lbl);
            std::snprintf(lbl, sizeof(lbl), "edge_q8_cow_R%d", rows);
            bad += run_and_compare_q8(s, q_h, kq_sfx, vq_sfx, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                      ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, lbl);
            std::snprintf(lbl, sizeof(lbl), "edge_f16_R%d", rows);
            bad += run_and_compare_f16(s, q_h, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                       ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, lbl);
        }

        const int pair_cnts[][2] = {
            {0, 0}, {0, 33}, {33, 0}, {0, 1}, {1, 0},
            {1, 3}, {3, 4}, {4, 17}, {17, 31}, {31, 32},
            {32, 33}, {33, 65}, {65, 2047}, {2047, 2048},
        };
        constexpr int kCap = 2048;
        const int rows = int(std::size(pair_cnts)) * 2;
        std::vector<float> q_h(size_t(rows) * kNHead * kDim);
        for (float& x : q_h) x = qdist(rng);
        std::vector<int32_t> ids_h(size_t(rows) * kCap, 0), cnt_h(rows, 0);
        for (size_t pi = 0; pi < std::size(pair_cnts); ++pi) {
            for (int sub = 0; sub < 2; ++sub) {
                const int r = int(pi) * 2 + sub;
                const int n = pair_cnts[pi][sub];
                cnt_h[size_t(r)] = n;
                const int base = (sub == 0) ? 0 : 16;
                for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = base + j;
            }
        }
        bad += run_and_compare_q8(s, q_h, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                  ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, "edge_q8_cnt_0_2048");
        bad += run_and_compare_q8(s, q_h, kq_sfx, vq_sfx, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                  ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, "edge_q8_cow_cnt_0_2048");
        bad += run_and_compare_f16(s, q_h, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                   ids_h, cnt_h, nullptr, rows, kNHead, kNKv, kCap, scale, "edge_f16_cnt_0_2048");
    }

    // 3b) sel_cap == 0 && sel_ids == nullptr direct dispatch for Q8 non-CoW, Q8 CoW, and F16!
    {
        constexpr int rows = 10;
        const size_t n_out = size_t(rows) * kNHead * kDim;
        const size_t qh_f = p::q4_qsa_attend_nvfp4_v3_qh_floats(kNKv, rows);
        std::vector<float> q_h(n_out, 0.25f);
        std::vector<int32_t> zcnt(rows, 0);
        Buffer dq(q_h), dqh(qh_f * sizeof(float)), dzcnt(rows * sizeof(int32_t)), dout_z(n_out * sizeof(float));
        dzcnt.put(zcnt.data(), rows * sizeof(int32_t));
        p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dqh.ptr, kDim, kNHead, kNKv, rows, s);

        auto check_all_zero = [&](const char* lbl) {
            ck(g::stream_synchronize(s));
            const auto rz = dout_z.read(n_out);
            int nz = 0;
            for (float v : rz) if (v != 0.0f) ++nz;
            if (nz != 0) {
                std::printf("[FAIL] sel_cap=0 sel_ids=nullptr (%s): %d non-zero outputs\n", lbl, nz);
                ++bad;
            }
        };

        ck(g::memset_async(dout_z.ptr, 0xEF, n_out * sizeof(float), s));
        md::qsa_attend_a10_q8_dispatch(dqh.ptr, kq8, vq8, nullptr, 0, dzcnt.as<int32_t>(),
                                       dout_z.as(), kDim, kNHead, kNKv, rows, scale, s, nullptr);
        check_all_zero("q8_noncow");

        ck(g::memset_async(dout_z.ptr, 0xEF, n_out * sizeof(float), s));
        md::qsa_attend_a10_q8_dispatch(dqh.ptr, kq_sfx, vq_sfx, nullptr, 0, dzcnt.as<int32_t>(),
                                       dout_z.as(), kDim, kNHead, kNKv, rows, scale, s, &pfx);
        check_all_zero("q8_cow");

        ck(g::memset_async(dout_z.ptr, 0xEF, n_out * sizeof(float), s));
        md::qsa_attend_a10_f16_dispatch(dqh.ptr, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(),
                                        nullptr, 0, dzcnt.as<int32_t>(),
                                        dout_z.as(), kDim, kNHead, kNKv, rows, scale, s);
        check_all_zero("f16");
    }

    // 3c) Unaligned mid-block tail overlap blk4 -> pmerge handoff across all 3 kernels
    {
        constexpr int h_rows = 8, h_cap = 72;
        std::vector<float> h_q(size_t(h_rows) * kNHead * kDim);
        for (float& x : h_q) x = qdist(rng);
        std::vector<int32_t> h_ids(size_t(h_rows) * h_cap, 0), h_cnt(h_rows, 0);
        auto set_seq = [&](int r, const std::vector<int32_t>& seq) {
            h_cnt[size_t(r)] = int(seq.size());
            for (size_t j = 0; j < seq.size(); ++j) h_ids[size_t(r) * h_cap + j] = seq[j];
        };
        auto make_range = [](int lo, int hi, std::initializer_list<int32_t> extra) {
            std::vector<int32_t> v;
            for (int x = lo; x < hi; ++x) v.push_back(x);
            for (int32_t e : extra) v.push_back(e);
            return v;
        };
        set_seq(0, make_range(0, 32, {33}));
        set_seq(1, make_range(0, 36, {}));
        set_seq(2, make_range(0, 28, {29}));
        set_seq(3, make_range(0, 36, {}));
        set_seq(4, make_range(0, 64, {65}));
        set_seq(5, make_range(0, 68, {}));
        set_seq(6, make_range(0, 36, {}));
        set_seq(7, make_range(0, 32, {34, 35}));

        bad += run_and_compare_q8(s, h_q, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                  h_ids, h_cnt, nullptr, h_rows, kNHead, kNKv, h_cap, scale,
                                  "edge_q8_blk4_tail_handoff", /*tol_vs_v3=*/1e-6f);
        // Shift into seam around pfx_len=512 for CoW handoff test
        std::vector<int32_t> c_ids = h_ids;
        for (int r = 0; r < h_rows; ++r) {
            for (int j = 0; j < h_cnt[size_t(r)]; ++j) c_ids[size_t(r) * h_cap + size_t(j)] += (kPfx - 32);
        }
        bad += run_and_compare_q8(s, h_q, kq_sfx, vq_sfx, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                  c_ids, h_cnt, nullptr, h_rows, kNHead, kNKv, h_cap, scale,
                                  "edge_q8_cow_blk4_tail_handoff", /*tol_vs_v3=*/1e-6f);
        bad += run_and_compare_f16(s, h_q, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                   h_ids, h_cnt, nullptr, h_rows, kNHead, kNKv, h_cap, scale,
                                   "edge_f16_blk4_tail_handoff", /*tol_vs_v3=*/1e-6f);
    }

    // 3d) Invalid/unsorted/dup/neg/INT_MAX sel_ids & merge_keys fail-closed fallback
    {
        constexpr int m_rows = 10, m_cap = 48;
        std::vector<float> m_q(size_t(m_rows) * kNHead * kDim);
        for (float& x : m_q) x = qdist(rng);

        // Unsorted + dup + neg + INT_MAX + all-invalid sel_ids (no merge_keys)
        std::vector<int32_t> u_ids(size_t(m_rows) * m_cap, 0), u_cnt(m_rows, 0);
        for (int r = 0; r < m_rows; ++r) {
            if (r == 2) {
                u_cnt[size_t(r)] = 8;
                for (int j = 0; j < 8; ++j) u_ids[size_t(r) * m_cap + size_t(j)] = (j & 1) ? -5 : std::numeric_limits<int32_t>::max();
            } else {
                const int n = 16 + r * 3;
                u_cnt[size_t(r)] = n;
                for (int j = 0; j < n; ++j) {
                    int tok = (j % 7 == 0) ? -1
                            : ((j % 11 == 0) ? std::numeric_limits<int32_t>::max()
                            : ((j % 5 == 0) ? 77 : ((n - j) * 23 + r * 11) % kCells));
                    u_ids[size_t(r) * m_cap + size_t(j)] = tok;
                }
            }
        }
        bad += run_and_compare_q8(s, m_q, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                  u_ids, u_cnt, nullptr, m_rows, kNHead, kNKv, m_cap, scale, "edge_q8_invalid_sel_ids");
        bad += run_and_compare_q8(s, m_q, kq_sfx, vq_sfx, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                  u_ids, u_cnt, nullptr, m_rows, kNHead, kNKv, m_cap, scale, "edge_q8_cow_invalid_sel_ids");
        bad += run_and_compare_f16(s, m_q, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                   u_ids, u_cnt, nullptr, m_rows, kNHead, kNKv, m_cap, scale, "edge_f16_invalid_sel_ids");

        // Invalid merge_keys (descending, dup, negative, INT_MAX) + valid merge_keys with negative/INT_MAX sel_ids
        std::vector<int32_t> m_ids(size_t(m_rows) * m_cap, 0), m_mk(size_t(m_rows) * m_cap, 0), m_cnt(m_rows, 0);
        for (int r = 0; r < m_rows; ++r) {
            const int n = 20 + r * 2;
            m_cnt[size_t(r)] = n;
            for (int j = 0; j < n; ++j) {
                m_ids[size_t(r) * m_cap + size_t(j)] = (r * 17 + j * 5) % kCells;
                if (r < 2) m_mk[size_t(r) * m_cap + size_t(j)] = (n - j) * 2;                         // descending
                else if (r < 4) m_mk[size_t(r) * m_cap + size_t(j)] = (j / 2) * 4;                    // duplicate
                else if (r < 6) m_mk[size_t(r) * m_cap + size_t(j)] = (j == 7) ? -5 : j * 3;          // negative
                else if (r < 8) m_mk[size_t(r) * m_cap + size_t(j)] = (j == 5) ? std::numeric_limits<int32_t>::max() : j * 3;
                else {
                    m_mk[size_t(r) * m_cap + size_t(j)] = j * 3;                                       // valid keys
                    if (j == 4) m_ids[size_t(r) * m_cap + size_t(j)] = -2;                             // invalid sel_id
                    if (j == 9) m_ids[size_t(r) * m_cap + size_t(j)] = std::numeric_limits<int32_t>::max();
                }
            }
        }
        bad += run_and_compare_q8(s, m_q, kq8, vq8, kq8_h, vq8_h, nullptr, nullptr, nullptr,
                                  m_ids, m_cnt, &m_mk, m_rows, kNHead, kNKv, m_cap, scale, "edge_q8_invalid_merge_keys");
        bad += run_and_compare_f16(s, m_q, dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), kf16_h, vf16_h,
                                   m_ids, m_cnt, &m_mk, m_rows, kNHead, kNKv, m_cap, scale, "edge_f16_invalid_merge_keys");
    }

    // 3e) Extreme dynamic range stress: Q8 +/-64000 (code=+/-128, scale=500.0h) & F16 +/-65504 -> 0 NaN/Inf!
    {
        constexpr int e_rows = 16, e_cells = 128, e_pfx = 64, e_cap = 64;
        // Tiny Q (~1e-4) keeps Q.K moderate while V outputs reach O(6e4) without FP16 overflow!
        std::uniform_real_distribution<float> tiny_q(-1e-4f, 1e-4f);
        std::vector<float> e_q(size_t(e_rows) * kNHead * kDim);
        for (float& x : e_q) x = tiny_q(rng);

        auto make_extreme_q8 = [&](int n_rows) {
            HostQ8Pool pool;
            pool.cs = size_t(kNKv) * kDim;
            pool.ss = pool.cs >> 5;
            pool.codes.resize(size_t(n_rows) * pool.cs);
            pool.scales.resize(size_t(n_rows) * pool.ss);
            const int8_t cvals[4] = {int8_t(-128), int8_t(127), int8_t(-128), int8_t(0)};
            const uint16_t svals[4] = {f32_to_f16_bits(500.0f), f32_to_f16_bits(-500.0f),
                                       f32_to_f16_bits(0.0f), f32_to_f16_bits(496.0f)};
            for (int r = 0; r < n_rows; ++r) {
                for (int kvh = 0; kvh < kNKv; ++kvh) {
                    int8_t* cr = pool.codes.data() + size_t(r) * pool.cs + size_t(kvh) * kDim;
                    uint16_t* sr = pool.scales.data() + size_t(r) * pool.ss + size_t(kvh) * 8;
                    for (int d = 0; d < kDim; ++d) cr[d] = cvals[(r + kvh + d) & 3];
                    for (int g = 0; g < 8; ++g) sr[g] = svals[(r + kvh + g) & 3];
                }
            }
            return pool;
        };

        const HostQ8Pool ekp_h = make_extreme_q8(e_pfx), evp_h = make_extreme_q8(e_pfx);
        const HostQ8Pool eks_h = make_extreme_q8(e_cells), evs_h = make_extreme_q8(e_cells);
        Buffer edkpc(ekp_h.codes.size()), edkps(ekp_h.scales.size() * 2);
        Buffer edvpc(evp_h.codes.size()), edvps(evp_h.scales.size() * 2);
        Buffer edksc(eks_h.codes.size()), edkss(eks_h.scales.size() * 2);
        Buffer edvsc(evs_h.codes.size()), edvss(evs_h.scales.size() * 2);
        edkpc.put(ekp_h.codes.data(), ekp_h.codes.size()); edkps.put(ekp_h.scales.data(), ekp_h.scales.size() * 2);
        edvpc.put(evp_h.codes.data(), evp_h.codes.size()); edvps.put(evp_h.scales.data(), evp_h.scales.size() * 2);
        edksc.put(eks_h.codes.data(), eks_h.codes.size()); edkss.put(eks_h.scales.data(), eks_h.scales.size() * 2);
        edvsc.put(evs_h.codes.data(), evs_h.codes.size()); edvss.put(evs_h.scales.data(), evs_h.scales.size() * 2);
        const p::Kvq8 ekq{edksc.as<int8_t>(), edkss.as<uint16_t>(), 0, 0};
        const p::Kvq8 evq{edvsc.as<int8_t>(), edvss.as<uint16_t>(), 0, 0};
        p::QsaKv2Seg epfx{};
        epfx.k.codes = edkpc.as<int8_t>(); epfx.k.scales = edkps.as<uint16_t>();
        epfx.v.codes = edvpc.as<int8_t>(); epfx.v.scales = edvps.as<uint16_t>();
        epfx.pfx_len = e_pfx;

        std::vector<uint16_t> ekf16_h(size_t(e_cells) * kNKv * kDim), evf16_h(size_t(e_cells) * kNKv * kDim);
        const uint16_t f16_ext[6] = {0x7BFFu, 0xFBFFu, 0x0000u, 0x8000u, 0x0001u, 0x7BFFu};  // +/-65504, +/-0, subnormal
        for (size_t i = 0; i < ekf16_h.size(); ++i) {
            ekf16_h[i] = f16_ext[i % 6];
            evf16_h[i] = f16_ext[(i + 1) % 6];
        }
        Buffer edkf16(ekf16_h.size() * 2), edvf16(evf16_h.size() * 2);
        edkf16.put(ekf16_h.data(), ekf16_h.size() * 2);
        edvf16.put(evf16_h.data(), evf16_h.size() * 2);

        std::vector<int32_t> eids_nc(size_t(e_rows) * e_cap), eids_cow(size_t(e_rows) * e_cap), ecnt(e_rows, e_cap);
        for (int r = 0; r < e_rows; ++r) {
            for (int j = 0; j < e_cap; ++j) {
                eids_nc[size_t(r) * e_cap + size_t(j)] = j;
                eids_cow[size_t(r) * e_cap + size_t(j)] = 32 + j;  // straddles e_pfx=64
            }
        }
        // Output magnitude is O(6e4); relative error vs V3 is < 1e-6 (~0.05 abs), vs FP64 CPU ~1e-3 rel (~100 abs).
        bad += run_and_compare_q8(s, e_q, ekq, evq, eks_h, evs_h, nullptr, nullptr, nullptr,
                                  eids_nc, ecnt, nullptr, e_rows, kNHead, kNKv, e_cap, scale,
                                  "extreme_q8_64000_noncow", /*tol_vs_v3=*/0.1f, /*tol_vs_cpu=*/120.0f);
        bad += run_and_compare_q8(s, e_q, ekq, evq, eks_h, evs_h, &epfx, &ekp_h, &evp_h,
                                  eids_cow, ecnt, nullptr, e_rows, kNHead, kNKv, e_cap, scale,
                                  "extreme_q8_64000_cow", /*tol_vs_v3=*/0.1f, /*tol_vs_cpu=*/120.0f);
        bad += run_and_compare_f16(s, e_q, edkf16.as<uint16_t>(), edvf16.as<uint16_t>(), ekf16_h, evf16_h,
                                   eids_nc, ecnt, nullptr, e_rows, kNHead, kNKv, e_cap, scale,
                                   "extreme_f16_65504", /*tol_vs_v3=*/0.1f, /*tol_vs_cpu=*/120.0f);
    }

    // 3f) v3_fast=0 bit-exact memcmp==0 bypass & unaligned/ring>0 fallback across Q8 non-CoW, Q8 CoW, and F16!
    {
        constexpr int rows = 18, kCap = 64;
        const size_t n_out = size_t(rows) * kNHead * kDim;
        const size_t part_floats = p::q4_qsa_attend_nvfp4_v3_qh_floats(kNKv, rows);
        std::vector<float> q_h(n_out);
        for (float& x : q_h) x = qdist(rng);
        std::vector<int32_t> ids_h(size_t(rows) * kCap, 0), cnt_h(rows, kCap);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < kCap; ++j) ids_h[size_t(r) * kCap + size_t(j)] = (r * 16 + j) % kCells;
        }
        Buffer dq(q_h), dpart(part_floats * sizeof(float));
        Buffer dids(ids_h.size() * sizeof(int32_t)), dcnt(cnt_h.size() * sizeof(int32_t));
        dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
        dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));

        Buffer dout_v3((1 + n_out) * sizeof(float)), dout_v4((1 + n_out) * sizeof(float));

        // Unaligned +8B Q8 codes (valid for V3 which checks &7==0, rejected by V4 which needs &15==0)
        std::vector<int8_t> kc_pad(8 + kq8_h.codes.size(), 0);
        std::memcpy(kc_pad.data() + 8, kq8_h.codes.data(), kq8_h.codes.size());
        Buffer dkc_pad(kc_pad.size());
        dkc_pad.put(kc_pad.data(), kc_pad.size());
        const p::Kvq8 kq8_unaligned{dkc_pad.as<int8_t>() + 8, dks.as<uint16_t>(), 0, 0};

        auto check_exact = [&](const uint16_t* kf, const uint16_t* vf, const p::Kvq8& kq, const p::Kvq8& vq,
                               const p::QsaKv2Seg* seg, float* o3, float* o4, int ring, int v3_fast, const char* lbl) {
            md::set_qsa_prefill_v3_for_test(1);
            md::set_qsa_prefill_v3_fast_for_test(v3_fast);
            md::set_qsa_v3_cow_for_test(1);

            md::set_qsa_attend_a10_q8_f16_for_test(0);
            ck(g::memset_async(dout_v3.ptr, 0xEF, (1 + n_out) * sizeof(float), s));
            const bool ok3 = md::q4_qsa_attend_v3_raw(
                dq.as(), kf, vf, kq, vq, dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                o3, dpart.as(), part_floats, kDim, kNHead, kNKv, rows, scale, ring, s, seg);

            md::set_qsa_attend_a10_q8_f16_for_test(1);
            ck(g::memset_async(dout_v4.ptr, 0xEF, (1 + n_out) * sizeof(float), s));
            const bool ok4 = md::q4_qsa_attend_v3_raw(
                dq.as(), kf, vf, kq, vq, dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                o4, dpart.as(), part_floats, kDim, kNHead, kNKv, rows, scale, ring, s, seg);
            ck(g::stream_synchronize(s));
            if (!ok3 || !ok4) {
                std::printf("[FAIL] %s: raw call failed (ok3=%d ok4=%d)\n", lbl, int(ok3), int(ok4));
                ++bad;
                return;
            }
            const auto r3 = dout_v3.read(1 + n_out);
            const auto r4 = dout_v4.read(1 + n_out);
            const size_t off = (o3 == dout_v3.as() + 1) ? 1u : 0u;
            if (std::memcmp(r3.data() + off, r4.data() + off, n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] %s: did not match V3 bit-for-bit (memcmp != 0)\n", lbl);
                ++bad;
            }
        };

        // v3_fast=0 bypass for all 3 kernels
        check_exact(nullptr, nullptr, kq8, vq8, nullptr, dout_v3.as(), dout_v4.as(), 0, /*v3_fast=*/0, "v3_fast0_q8_noncow");
        check_exact(nullptr, nullptr, kq_sfx, vq_sfx, &pfx, dout_v3.as(), dout_v4.as(), 0, /*v3_fast=*/0, "v3_fast0_q8_cow");
        check_exact(dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), {}, {}, nullptr, dout_v3.as(), dout_v4.as(), 0, /*v3_fast=*/0, "v3_fast0_f16");
        // Unaligned pointers & ring > 0 fallback (v3_fast=1)
        check_exact(nullptr, nullptr, kq8_unaligned, vq8, nullptr, dout_v3.as(), dout_v4.as(), 0, 1, "fallback_q8_codes_plus8");
        check_exact(nullptr, nullptr, kq8, vq8, nullptr, dout_v3.as() + 1, dout_v4.as() + 1, 0, 1, "fallback_q8_out_plus1");
        check_exact(dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), {}, {}, nullptr, dout_v3.as() + 1, dout_v4.as() + 1, 0, 1, "fallback_f16_out_plus1");
        check_exact(nullptr, nullptr, kq8, vq8, nullptr, dout_v3.as(), dout_v4.as(), /*ring=*/256, 1, "fallback_q8_ring256");
        check_exact(dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), {}, {}, nullptr, dout_v3.as(), dout_v4.as(), /*ring=*/256, 1, "fallback_f16_ring256");
    }

    std::printf("[%s] Suite 3: adversarial edges (0/0 empty, sel_cap=0/nullptr, blk4->pmerge tail handoff, invalid sel_ids/merge_keys, extreme Q8 +/-64000 & F16 +/-65504, v3_fast=0 & fallback bit-exact; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Suite 4: Metal Graph / ICB capture + 3x replay bit-exact for q8_noncow, q8_cow, f16
// ============================================================================
int test_suite4_icb_graph_replay(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kPfx = 256, kSfx = 512, kRows = 32, kCap = 128;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t n_out = size_t(kRows) * kNHead * kDim;
    const size_t part_floats = p::q4_qsa_attend_nvfp4_v3_qh_floats(kNKv, kRows);
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    std::vector<float> q_h(n_out);
    for (float& x : q_h) x = qdist(rng);

    HostQ8Pool kp_h, vp_h, ks_h, vs_h;
    fill_random_q8(kp_h, kPfx, kNKv, rng); fill_random_q8(vp_h, kPfx, kNKv, rng);
    fill_random_q8(ks_h, kSfx, kNKv, rng); fill_random_q8(vs_h, kSfx, kNKv, rng);
    std::vector<uint16_t> kf16_h, vf16_h;
    fill_random_f16(kf16_h, kPfx + kSfx, kNKv, rng);
    fill_random_f16(vf16_h, kPfx + kSfx, kNKv, rng);

    Buffer dq(q_h), dpart(part_floats * sizeof(float));
    Buffer dkpc(kp_h.codes.size()), dkps(kp_h.scales.size() * 2);
    Buffer dvpc(vp_h.codes.size()), dvps(vp_h.scales.size() * 2);
    Buffer dksc(ks_h.codes.size()), dkss(ks_h.scales.size() * 2);
    Buffer dvsc(vs_h.codes.size()), dvss(vs_h.scales.size() * 2);
    dkpc.put(kp_h.codes.data(), kp_h.codes.size()); dkps.put(kp_h.scales.data(), kp_h.scales.size() * 2);
    dvpc.put(vp_h.codes.data(), vp_h.codes.size()); dvps.put(vp_h.scales.data(), vp_h.scales.size() * 2);
    dksc.put(ks_h.codes.data(), ks_h.codes.size()); dkss.put(ks_h.scales.data(), ks_h.scales.size() * 2);
    dvsc.put(vs_h.codes.data(), vs_h.codes.size()); dvss.put(vs_h.scales.data(), vs_h.scales.size() * 2);
    Buffer dkf16(kf16_h.size() * 2), dvf16(vf16_h.size() * 2);
    dkf16.put(kf16_h.data(), kf16_h.size() * 2); dvf16.put(vf16_h.data(), vf16_h.size() * 2);

    const p::Kvq8 kq_sfx{dksc.as<int8_t>(), dkss.as<uint16_t>(), 0, 0};
    const p::Kvq8 vq_sfx{dvsc.as<int8_t>(), dvss.as<uint16_t>(), 0, 0};
    p::QsaKv2Seg pfx{};
    pfx.k.codes = dkpc.as<int8_t>(); pfx.k.scales = dkps.as<uint16_t>();
    pfx.v.codes = dvpc.as<int8_t>(); pfx.v.scales = dvps.as<uint16_t>();
    pfx.pfx_len = kPfx;

    std::vector<int32_t> ids_nc(size_t(kRows) * kCap, 0), ids_cow(size_t(kRows) * kCap, 0), cnt_h(kRows, 0);
    for (int r = 0; r < kRows; ++r) {
        const int n = (r == 0) ? 0 : (64 + (r % 5) * 12 + (r % 4));
        cnt_h[size_t(r)] = std::min(n, kCap);
        const int base_nc = (r * 8) % (kSfx - kCap);
        const int base_cow = (r * 8) % (kPfx + kSfx - kCap);
        for (int j = 0; j < cnt_h[size_t(r)]; ++j) {
            ids_nc[size_t(r) * kCap + size_t(j)] = base_nc + j;
            ids_cow[size_t(r) * kCap + size_t(j)] = base_cow + j;
        }
    }
    Buffer dids_nc(ids_nc.size() * sizeof(int32_t)), dids_cow(ids_cow.size() * sizeof(int32_t));
    Buffer dcnt(cnt_h.size() * sizeof(int32_t));
    dids_nc.put(ids_nc.data(), ids_nc.size() * sizeof(int32_t));
    dids_cow.put(ids_cow.data(), ids_cow.size() * sizeof(int32_t));
    dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer dout_ref(n_out * sizeof(float)), dout_icb(n_out * sizeof(float));

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    auto run_graph = [&](const uint16_t* kf, const uint16_t* vf, const p::Kvq8& kq, const p::Kvq8& vq,
                         const p::QsaKv2Seg* seg, const Buffer& dids, const std::vector<int32_t>& h_ids,
                         const char* tag) {
        md::set_qsa_attend_a10_q8_f16_for_test(0);
        ck(g::memset_async(dout_ref.ptr, 0xEF, n_out * sizeof(float), s));
        if (!md::q4_qsa_attend_v3_raw(dq.as(), kf, vf, kq, vq, dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                      dout_ref.as(), dpart.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, s, seg)) {
            std::printf("[FAIL] icb %s: V3 baseline failed\n", tag);
            ++bad;
            return;
        }
        ck(g::stream_synchronize(s));
        const auto ref = dout_ref.read(n_out);

        md::set_qsa_attend_a10_q8_f16_for_test(1);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        (void) md::q4_qsa_attend_v3_raw(dq.as(), kf, vf, kq, vq, dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                        dout_icb.as(), dpart.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, s, seg);
        ck(g::end_capture(s, &graph));
        if (!graph) {
            std::printf("[FAIL] icb %s: null graph\n", tag);
            ++bad;
            return;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        std::vector<float> rep0;
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(dout_icb.ptr, 0xEF, n_out * sizeof(float), s));
            ck(g::graph_launch(exec, s));
            ck(g::stream_synchronize(s));
            const auto got = dout_icb.read(n_out);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "icb %s rep=%d", tag, rep);
            bad += check_vs_ref(got, ref, &h_ids, &cnt_h, kRows, kNHead, kCap, lbl, 1e-5f, 0.999999);
            if (rep == 0) rep0 = got;
            else if (std::memcmp(got.data(), rep0.data(), n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] icb %s rep=%d differed from rep=0\n", tag, rep);
                ++bad;
            }
        }
        ck(g::graph_exec_destroy(exec));
    };

    run_graph(nullptr, nullptr, kq_sfx, vq_sfx, nullptr, dids_nc, ids_nc, "q8_noncow");
    run_graph(nullptr, nullptr, kq_sfx, vq_sfx, &pfx, dids_cow, ids_cow, "q8_cow");
    run_graph(dkf16.as<uint16_t>(), dvf16.as<uint16_t>(), {}, {}, nullptr, dids_cow, ids_cow, "f16");

    std::printf("[%s] Suite 4: Metal Graph / ICB capture + 3x replay bit-exact (q8_noncow, q8_cow, f16; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Suite 5: Multi-chunk q4_qsa_attend_v3_impl (rows=300, part_buf=nullptr,
//          row_off=256 > 0, 0 B extra store delta) for Q8+merge_keys, Q8 CoW, F16
// ============================================================================
int test_suite5_multichunk_store_lease(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kRows = 300, kCap = 64, kPfx = 192, kSfx = 512;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t n_out = size_t(kRows) * kNHead * kDim;
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    std::vector<float> q_h(n_out);
    for (float& x : q_h) x = qdist(rng);

    HostQ8Pool kp_h, vp_h, ks_h, vs_h;
    fill_random_q8(kp_h, kPfx, kNKv, rng); fill_random_q8(vp_h, kPfx, kNKv, rng);
    fill_random_q8(ks_h, kSfx, kNKv, rng); fill_random_q8(vs_h, kSfx, kNKv, rng);
    std::vector<uint16_t> kf16_h, vf16_h;
    fill_random_f16(kf16_h, kSfx, kNKv, rng);
    fill_random_f16(vf16_h, kSfx, kNKv, rng);

    Buffer dq(q_h);
    Buffer dkpc(kp_h.codes.size()), dkps(kp_h.scales.size() * 2);
    Buffer dvpc(vp_h.codes.size()), dvps(vp_h.scales.size() * 2);
    Buffer dksc(ks_h.codes.size()), dkss(ks_h.scales.size() * 2);
    Buffer dvsc(vs_h.codes.size()), dvss(vs_h.scales.size() * 2);
    dkpc.put(kp_h.codes.data(), kp_h.codes.size()); dkps.put(kp_h.scales.data(), kp_h.scales.size() * 2);
    dvpc.put(vp_h.codes.data(), vp_h.codes.size()); dvps.put(vp_h.scales.data(), vp_h.scales.size() * 2);
    dksc.put(ks_h.codes.data(), ks_h.codes.size()); dkss.put(ks_h.scales.data(), ks_h.scales.size() * 2);
    dvsc.put(vs_h.codes.data(), vs_h.codes.size()); dvss.put(vs_h.scales.data(), vs_h.scales.size() * 2);
    Buffer dkf16(kf16_h.size() * 2), dvf16(vf16_h.size() * 2);
    dkf16.put(kf16_h.data(), kf16_h.size() * 2); dvf16.put(vf16_h.data(), vf16_h.size() * 2);

    const p::Kvq8 kq_sfx{dksc.as<int8_t>(), dkss.as<uint16_t>(), 0, 0};
    const p::Kvq8 vq_sfx{dvsc.as<int8_t>(), dvss.as<uint16_t>(), 0, 0};
    p::QsaKv2Seg pfx{};
    pfx.k.codes = dkpc.as<int8_t>(); pfx.k.scales = dkps.as<uint16_t>();
    pfx.v.codes = dvpc.as<int8_t>(); pfx.v.scales = dvps.as<uint16_t>();
    pfx.pfx_len = kPfx;

    std::vector<int32_t> page_map(kSfx);
    for (int i = 0; i < kSfx; ++i) page_map[size_t(i)] = (i * 197 + 11) % kSfx;
    std::vector<int32_t> ids_mk(size_t(kRows) * kCap, 0), mk_h(size_t(kRows) * kCap, 0), cnt_mk(kRows, 0);
    for (int r = 0; r < kRows; ++r) {
        const int n = (r == 256) ? 0 : (16 + (r % 48));
        cnt_mk[size_t(r)] = n;
        for (int j = 0; j < n; ++j) {
            const int lkey = j * 2 + (((r & 1) && (j & 1)) ? 1 : 0);
            mk_h[size_t(r) * kCap + size_t(j)] = lkey;
            ids_mk[size_t(r) * kCap + size_t(j)] = page_map[size_t(lkey % kSfx)];
        }
    }
    Buffer dids_mk(ids_mk.size() * sizeof(int32_t)), dmk(mk_h.size() * sizeof(int32_t)), dcnt_mk(cnt_mk.size() * sizeof(int32_t));
    dids_mk.put(ids_mk.data(), ids_mk.size() * sizeof(int32_t));
    dmk.put(mk_h.data(), mk_h.size() * sizeof(int32_t));
    dcnt_mk.put(cnt_mk.data(), cnt_mk.size() * sizeof(int32_t));

    std::vector<int32_t> cids_h(size_t(kRows) * kCap, 0), ccnt_h(kRows, 0);
    for (int r = 0; r < kRows; ++r) {
        const int n = (r == 257) ? 0 : (20 + (r % 44));
        ccnt_h[size_t(r)] = n;
        const int base = (r * 4) % (kPfx + kSfx - kCap);
        for (int j = 0; j < n; ++j) cids_h[size_t(r) * kCap + size_t(j)] = base + j;
    }
    Buffer dcids(cids_h.size() * sizeof(int32_t)), dccnt(ccnt_h.size() * sizeof(int32_t));
    dcids.put(cids_h.data(), cids_h.size() * sizeof(int32_t));
    dccnt.put(ccnt_h.data(), ccnt_h.size() * sizeof(int32_t));

    Buffer dout_v3(n_out * sizeof(float)), dout_v4(n_out * sizeof(float));
    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    auto run_mc = [&](bool is_f16, const p::QsaKv2Seg* cur_pfx,
                      const int32_t* ids_p, const int32_t* cnt_p, const int32_t* mk_p,
                      const std::vector<int32_t>& h_ids, const std::vector<int32_t>& h_cnt,
                      const char* lbl) {
        const uint16_t* kf = is_f16 ? dkf16.as<uint16_t>() : nullptr;
        const uint16_t* vf = is_f16 ? dvf16.as<uint16_t>() : nullptr;
        const p::Kvq8 kq = is_f16 ? p::Kvq8{} : kq_sfx;
        const p::Kvq8 vq = is_f16 ? p::Kvq8{} : vq_sfx;

        md::set_qsa_attend_a10_q8_f16_for_test(0);
        ck(g::memset_async(dout_v3.ptr, 0xEF, n_out * sizeof(float), s));
        const bool ok3 = md::q4_qsa_attend_v3_raw(
            dq.as(), kf, vf, kq, vq, ids_p, kCap, cnt_p,
            dout_v3.as(), /*part_buf=*/nullptr, /*part_floats=*/0,
            kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx, mk_p);
        const size_t store_after_v3 = md::q4_qsa_mpp_store_bytes();

        md::set_qsa_attend_a10_q8_f16_for_test(1);
        ck(g::memset_async(dout_v4.ptr, 0xEF, n_out * sizeof(float), s));
        const bool ok4 = md::q4_qsa_attend_v3_raw(
            dq.as(), kf, vf, kq, vq, ids_p, kCap, cnt_p,
            dout_v4.as(), /*part_buf=*/nullptr, /*part_floats=*/0,
            kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx, mk_p);
        ck(g::stream_synchronize(s));
        const size_t store_after_v4 = md::q4_qsa_mpp_store_bytes();

        if (!ok3 || !ok4) {
            std::printf("[FAIL] %s: multi-chunk raw returned false (ok3=%d ok4=%d)\n", lbl, int(ok3), int(ok4));
            ++bad;
            return;
        }
        if (store_after_v3 == 0 || store_after_v4 != store_after_v3) {
            std::printf("[FAIL] %s: store bytes v3=%zu v4=%zu\n", lbl, store_after_v3, store_after_v4);
            ++bad;
        }
        const auto o3 = dout_v3.read(n_out);
        const auto o4 = dout_v4.read(n_out);
        const auto cpu = is_f16
            ? cpu_attend_f16_ref(q_h, kf16_h, vf16_h, h_ids, h_cnt, kRows, kNHead, kNKv, kCap, scale, 0)
            : cpu_attend_q8_ref(q_h, ks_h, vs_h, cur_pfx ? &kp_h : nullptr, cur_pfx ? &vp_h : nullptr,
                                cur_pfx ? cur_pfx->pfx_len : 0, h_ids, h_cnt, kRows, kNHead, kNKv, kCap, scale, 0);
        char b1[96], b2[96];
        std::snprintf(b1, sizeof(b1), "%s (V4 vs V3)", lbl);
        std::snprintf(b2, sizeof(b2), "%s (V4 vs CPU)", lbl);
        bad += check_vs_ref(o4, o3, &h_ids, &h_cnt, kRows, kNHead, kCap, b1, 1e-5f, 0.999999);
        bad += check_vs_ref(o4, cpu, &h_ids, &h_cnt, kRows, kNHead, kCap, b2, 5e-3f, 0.99999);
    };

    run_mc(false, nullptr, dids_mk.as<int32_t>(), dcnt_mk.as<int32_t>(), dmk.as<int32_t>(), ids_mk, cnt_mk, "multichunk_r300_q8_merge_keys");
    run_mc(false, &pfx,    dcids.as<int32_t>(),   dccnt.as<int32_t>(),   nullptr,           cids_h, ccnt_h, "multichunk_r300_q8_cow");
    run_mc(true,  nullptr, dids_mk.as<int32_t>(), dcnt_mk.as<int32_t>(), dmk.as<int32_t>(), ids_mk, cnt_mk, "multichunk_r300_f16_merge_keys");

    std::printf("[%s] Suite 5: multi-chunk QsaMppStore lease (rows=300, part_buf=nullptr, row_off=256, Q8+merge_keys, Q8 CoW, F16; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Suite 6: Cold 131K-token perf sanity check (rows=2048/4096) for Q8 non-CoW, Q8 CoW, F16
// ============================================================================
int test_suite6_cold_pool_perf(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    static constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    static constexpr int kSelCap = 2048;
    static constexpr int kPoolCells = 131072;
    static constexpr int kPfxLen = 98304;
    const float scale = 1.0f / std::sqrt(float(kDim));

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    // Prepare reusable Q, ids, cnt for rows=2048 and rows=4096
    struct Workload {
        int rows;
        size_t part_floats;
        Buffer dq;
        Buffer dpart;
        Buffer dids;
        Buffer dcnt;
        Buffer dout_v3;
        Buffer dout_v4;
        std::vector<int32_t> ids_h;
        std::vector<int32_t> cnt_h;

        Workload(int r, std::mt19937& rng)
            : rows(r),
              part_floats(p::q4_qsa_attend_nvfp4_v3_qh_floats(kNKv, r)),
              dq(size_t(r) * kNHead * kDim * sizeof(float)),
              dpart(part_floats * sizeof(float)),
              dids(size_t(r) * kSelCap * sizeof(int32_t)),
              dcnt(size_t(r) * sizeof(int32_t)),
              dout_v3(size_t(r) * kNHead * kDim * sizeof(float)),
              dout_v4(size_t(r) * kNHead * kDim * sizeof(float)),
              ids_h(size_t(r) * kSelCap, 0),
              cnt_h(size_t(r), kSelCap) {
            std::uniform_real_distribution<float> qd(-0.5f, 0.5f);
            std::vector<float> q_h(size_t(r) * kNHead * kDim);
            for (float& x : q_h) x = qd(rng);
            dq.put(q_h.data(), q_h.size() * sizeof(float));
            const int n_blks_pool = kPoolCells / 4;
            constexpr int kTopBlks = kSelCap / 4;
            std::vector<int> cur(kTopBlks), used(size_t(n_blks_pool), 0);
            for (int i = 0; i < kTopBlks; ++i) {
                int b;
                do { b = int(rng() % uint32_t(n_blks_pool)); } while (used[size_t(b)]);
                used[size_t(b)] = 1;
                cur[size_t(i)] = b;
            }
            for (int row = 0; row < r; ++row) {
                if (row > 0) {
                    const int n_rep = (kTopBlks * 15) / 100;  // ~85% realistic adjacent-query QSA block overlap
                    for (int k = 0; k < n_rep; ++k) {
                        const int pos = int(rng() % uint32_t(kTopBlks));
                        int nb;
                        do { nb = int(rng() % uint32_t(n_blks_pool)); } while (used[size_t(nb)]);
                        used[size_t(cur[size_t(pos)])] = 0;
                        used[size_t(nb)] = 1;
                        cur[size_t(pos)] = nb;
                    }
                }
                auto sorted = cur;
                std::sort(sorted.begin(), sorted.end());
                int32_t* dst = ids_h.data() + size_t(row) * kSelCap;
                for (int b = 0; b < kTopBlks; ++b) {
                    const int tok = sorted[size_t(b)] * 4;
                    dst[b * 4 + 0] = tok;
                    dst[b * 4 + 1] = tok + 1;
                    dst[b * 4 + 2] = tok + 2;
                    dst[b * 4 + 3] = tok + 3;
                }
            }
            dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
            dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
        }
    };

    Workload wl2048(2048, rng);
    Workload wl4096(4096, rng);
    Workload* wls[2] = {&wl2048, &wl4096};

    // Q8_0 non-CoW & 2-seg CoW cold 131K pool
    {
        HostQ8Pool k_h, v_h;
        fill_random_q8(k_h, kPoolCells, kNKv, rng);
        fill_random_q8(v_h, kPoolCells, kNKv, rng);
        Buffer dkc(k_h.codes.size()), dks(k_h.scales.size() * 2);
        Buffer dvc(v_h.codes.size()), dvs(v_h.scales.size() * 2);
        dkc.put(k_h.codes.data(), k_h.codes.size()); dks.put(k_h.scales.data(), k_h.scales.size() * 2);
        dvc.put(v_h.codes.data(), v_h.codes.size()); dvs.put(v_h.scales.data(), v_h.scales.size() * 2);
        const p::Kvq8 kq_full{dkc.as<int8_t>(), dks.as<uint16_t>(), 0, 0};
        const p::Kvq8 vq_full{dvc.as<int8_t>(), dvs.as<uint16_t>(), 0, 0};

        const size_t pfx_cb = size_t(kPfxLen) * k_h.cs, pfx_sb = size_t(kPfxLen) * k_h.ss * 2;
        const size_t sfx_cb = size_t(kPoolCells - kPfxLen) * k_h.cs, sfx_sb = size_t(kPoolCells - kPfxLen) * k_h.ss * 2;
        Buffer dkpc(pfx_cb), dkps(pfx_sb), dvpc(pfx_cb), dvps(pfx_sb);
        Buffer dksc(sfx_cb), dkss(sfx_sb), dvsc(sfx_cb), dvss(sfx_sb);
        dkpc.put(k_h.codes.data(), pfx_cb); dkps.put(k_h.scales.data(), pfx_sb);
        dvpc.put(v_h.codes.data(), pfx_cb); dvps.put(v_h.scales.data(), pfx_sb);
        dksc.put(k_h.codes.data() + pfx_cb, sfx_cb); dkss.put(reinterpret_cast<const uint8_t*>(k_h.scales.data()) + pfx_sb, sfx_sb);
        dvsc.put(v_h.codes.data() + pfx_cb, sfx_cb); dvss.put(reinterpret_cast<const uint8_t*>(v_h.scales.data()) + pfx_sb, sfx_sb);
        const p::Kvq8 kq_sfx{dksc.as<int8_t>(), dkss.as<uint16_t>(), 0, 0};
        const p::Kvq8 vq_sfx{dvsc.as<int8_t>(), dvss.as<uint16_t>(), 0, 0};
        p::QsaKv2Seg pfx{};
        pfx.k.codes = dkpc.as<int8_t>(); pfx.k.scales = dkps.as<uint16_t>();
        pfx.v.codes = dvpc.as<int8_t>(); pfx.v.scales = dvps.as<uint16_t>();
        pfx.pfx_len = kPfxLen;

        for (Workload* w : wls) {
            const size_t n_q = size_t(w->rows) * kNHead * kDim;
            for (int cow = 0; cow < 2; ++cow) {
                const p::Kvq8& kq = cow ? kq_sfx : kq_full;
                const p::Kvq8& vq = cow ? vq_sfx : vq_full;
                const p::QsaKv2Seg* cpfx = cow ? &pfx : nullptr;
                auto bench = [&](int ov, Buffer& dout, int warmup, int iters) {
                    md::set_qsa_attend_a10_q8_f16_for_test(ov);
                    for (int i = 0; i < warmup; ++i) {
                        (void) md::q4_qsa_attend_v3_raw(w->dq.as(), nullptr, nullptr, kq, vq,
                                                        w->dids.as<int32_t>(), kSelCap, w->dcnt.as<int32_t>(),
                                                        dout.as(), w->dpart.as(), w->part_floats,
                                                        kDim, kNHead, kNKv, w->rows, scale, 0, s, cpfx);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) {
                        (void) md::q4_qsa_attend_v3_raw(w->dq.as(), nullptr, nullptr, kq, vq,
                                                        w->dids.as<int32_t>(), kSelCap, w->dcnt.as<int32_t>(),
                                                        dout.as(), w->dpart.as(), w->part_floats,
                                                        kDim, kNHead, kNKv, w->rows, scale, 0, s, cpfx);
                    }
                    ck(g::stream_synchronize(s));
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
                };
                const double ms_v3 = bench(0, w->dout_v3, /*warmup=*/3, /*iters=*/8);
                const double ms_v4 = bench(1, w->dout_v4, /*warmup=*/3, /*iters=*/8);
                const double flops = 4.0 * double(w->rows) * double(kNHead) * double(kSelCap) * double(kDim);
                const double tf_v3 = flops / (ms_v3 * 1e9);
                const double tf_v4 = flops / (ms_v4 * 1e9);
                if (w->rows == 2048) {
                    const auto o3 = w->dout_v3.read(n_q);
                    const auto o4 = w->dout_v4.read(n_q);
                    const ParityStats pst = compute_stats(o4, o3, &w->ids_h, &w->cnt_h, w->rows, kNHead, kSelCap);
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "perf_parity_q8_%s_R%d", cow ? "cow" : "noncow", w->rows);
                    bad += check_vs_ref(o4, o3, &w->ids_h, &w->cnt_h, w->rows, kNHead, kSelCap, lbl, 1e-5f, 0.999999);
                    std::printf("[PARITY] Q8  %-6s rows=%4d V4 vs V3: max_abs=%.3e cos=%.8f non_finite=%d\n",
                                cow ? "CoW" : "nonCoW", w->rows, pst.max_abs, pst.cos_sim, pst.non_finite);
                }
                std::printf("[PERF]   Q8  %-6s rows=%4d: V3=%.3f ms (%.2f TF/s) -> V4=%.3f ms (%.2f TF/s) | speedup=%.2fx\n",
                            cow ? "CoW" : "nonCoW", w->rows, ms_v3, tf_v3, ms_v4, tf_v4, ms_v3 / ms_v4);
            }
        }
    }

    // F16 cold 131K pool
    {
        std::vector<uint16_t> kf_h, vf_h;
        fill_random_f16(kf_h, kPoolCells, kNKv, rng);
        fill_random_f16(vf_h, kPoolCells, kNKv, rng);
        Buffer dkf(kf_h.size() * 2), dvf(vf_h.size() * 2);
        dkf.put(kf_h.data(), kf_h.size() * 2);
        dvf.put(vf_h.data(), vf_h.size() * 2);

        for (Workload* w : wls) {
            const size_t n_q = size_t(w->rows) * kNHead * kDim;
            auto bench = [&](int ov, Buffer& dout, int warmup, int iters) {
                md::set_qsa_attend_a10_q8_f16_for_test(ov);
                for (int i = 0; i < warmup; ++i) {
                    (void) md::q4_qsa_attend_v3_raw(w->dq.as(), dkf.as<uint16_t>(), dvf.as<uint16_t>(),
                                                    p::Kvq8{}, p::Kvq8{},
                                                    w->dids.as<int32_t>(), kSelCap, w->dcnt.as<int32_t>(),
                                                    dout.as(), w->dpart.as(), w->part_floats,
                                                    kDim, kNHead, kNKv, w->rows, scale, 0, s);
                }
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    (void) md::q4_qsa_attend_v3_raw(w->dq.as(), dkf.as<uint16_t>(), dvf.as<uint16_t>(),
                                                    p::Kvq8{}, p::Kvq8{},
                                                    w->dids.as<int32_t>(), kSelCap, w->dcnt.as<int32_t>(),
                                                    dout.as(), w->dpart.as(), w->part_floats,
                                                    kDim, kNHead, kNKv, w->rows, scale, 0, s);
                }
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };
            const double ms_v3 = bench(0, w->dout_v3, /*warmup=*/3, /*iters=*/8);
            const double ms_v4 = bench(1, w->dout_v4, /*warmup=*/3, /*iters=*/8);
            const double flops = 4.0 * double(w->rows) * double(kNHead) * double(kSelCap) * double(kDim);
            const double tf_v3 = flops / (ms_v3 * 1e9);
            const double tf_v4 = flops / (ms_v4 * 1e9);
            if (w->rows == 2048) {
                const auto o3 = w->dout_v3.read(n_q);
                const auto o4 = w->dout_v4.read(n_q);
                const ParityStats pst = compute_stats(o4, o3, &w->ids_h, &w->cnt_h, w->rows, kNHead, kSelCap);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "perf_parity_f16_R%d", w->rows);
                bad += check_vs_ref(o4, o3, &w->ids_h, &w->cnt_h, w->rows, kNHead, kSelCap, lbl, 1e-5f, 0.999999);
                std::printf("[PARITY] F16 nonCoW rows=%4d V4 vs V3: max_abs=%.3e cos=%.8f non_finite=%d\n",
                            w->rows, pst.max_abs, pst.cos_sim, pst.non_finite);
            }
            std::printf("[PERF]   F16 nonCoW rows=%4d: V3=%.3f ms (%.2f TF/s) -> V4=%.3f ms (%.2f TF/s) | speedup=%.2fx\n",
                        w->rows, ms_v3, tf_v3, ms_v4, tf_v4, ms_v3 / ms_v4);
        }
    }

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (store_after != store_before) {
        std::printf("[FAIL] Suite 6: qsa_mpp_store_bytes delta=%zd (expected 0)\n",
                    static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++bad;
    }
    std::printf("[%s] Suite 6: cold 131K-token perf & parity sanity check (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    bad += test_suite0_policy_and_guards();

    if (!md::hw_topo().is_apple10 || md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Apple10 Metal 4 MPP unavailable (is_apple10=%d mm_backend=%s)\n",
                    int(md::hw_topo().is_apple10), md::mm_backend_name());
        return bad == 0 ? 0 : 1;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(20261231u);

    bad += test_suite1_compile_and_probe();
    bad += test_suite2_full_parity(s, rng);
    bad += test_suite3_adversarial_edges(s, rng);
    bad += test_suite4_icb_graph_replay(s, rng);
    bad += test_suite5_multichunk_store_lease(s, rng);
    bad += test_suite6_cold_pool_perf(s, rng);

    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n",
                bad == 0 ? "ALL QSA ATTEND A10 Q8/F16 V4 TESTS PASSED" : "QSA ATTEND A10 Q8/F16 V4 TESTS FAILED",
                bad);
    return bad == 0 ? 0 : 1;
}
