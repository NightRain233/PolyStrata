// metal/poly_tests/qsa_attend_a10_nvfp4_test.cpp - Parity, edge-case, UE4M3 stress, ICB graph replay,
// policy/tier-whitelist, and cold-pool timing test for Apple10 Ultra & M5 16 GiB QSA NVFP4 Prefill V4.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "../src/poly/qsa_attend_a10_nvfp4.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 256;
constexpr size_t kNv4HeadBytes = 144;

struct ScopedRestore {
    bool prev_opt = g::metal::optimize();
    ~ScopedRestore() {
        md::set_qsa_attend_a10_nvfp4_for_test(-1);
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

// Host FP32/FP64 reference matching NVFP4 dequantized K/V (with optional 2-seg CoW and ring).
std::vector<float> cpu_attend_nvfp4_ref(const std::vector<float>& q_h,
                                        const std::vector<uint8_t>& k_sfx, const std::vector<uint8_t>& v_sfx,
                                        const std::vector<uint8_t>* k_pfx, const std::vector<uint8_t>* v_pfx,
                                        int pfx_len,
                                        const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                                        int rows, int n_head, int n_kv, int sel_cap, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * kDim, 0.0f);
    std::vector<double> logits, acc(kDim);
    float kh[kDim], vh[kDim];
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
                const auto& ksrc = eff[j].in_pfx ? *k_pfx : k_sfx;
                const size_t off = (size_t(eff[j].r_idx) * size_t(n_kv) + size_t(kvh)) * kNv4HeadBytes;
                p::kv_nvfp4_dequantize_head_host(ksrc.data() + off, kDim, kh);
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += double(qh[d]) * double(kh[d]);
                logits[j] = dot * double(scale);
                if (logits[j] > m) m = logits[j];
            }
            double l = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t j = 0; j < eff.size(); ++j) {
                const double w = std::exp(logits[j] - m);
                l += w;
                const auto& vsrc = eff[j].in_pfx ? *v_pfx : v_sfx;
                const size_t off = (size_t(eff[j].r_idx) * size_t(n_kv) + size_t(kvh)) * kNv4HeadBytes;
                p::kv_nvfp4_dequantize_head_host(vsrc.data() + off, kDim, vh);
                for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * double(vh[d]);
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            float* oh = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
            for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
        }
    }
    return out;
}

void fill_random_nvfp4(std::vector<uint8_t>& buf, int n_rows, int n_kv, std::mt19937& rng,
                       uint8_t sc_lo = 0x18u, uint8_t sc_hi = 0x2Au) {
    buf.resize(size_t(n_rows) * size_t(n_kv) * kNv4HeadBytes);
    std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
    std::uniform_int_distribution<uint32_t> sc_dist(sc_lo, sc_hi);
    for (int r = 0; r < n_rows; ++r) {
        for (int kvh = 0; kvh < n_kv; ++kvh) {
            uint8_t* hd = buf.data() + (size_t(r) * size_t(n_kv) + size_t(kvh)) * kNv4HeadBytes;
            for (size_t i = 0; i < 128; ++i) hd[i] = uint8_t(byte_dist(rng));
            for (size_t i = 128; i < 144; ++i) hd[i] = uint8_t(sc_dist(rng));
        }
    }
}

int test_policy_and_tier_whitelist() {
    ScopedRestore guard;
    int bad = 0;

    // Live env check before any test overrides: when STRATA_METAL_AUTOTUNE=0, V4 must be disabled!
    if (!md::metal_autotune_enabled() && md::qsa_attend_a10_nvfp4_enabled()) {
        std::printf("[FAIL] live STRATA_METAL_AUTOTUNE=0 did not disable V4\n");
        ++bad;
    }

    g::metal::set_optimize(true);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_autotune_override_for_test(1);
    md::set_mm_backend_for_test(int(md::MmBackend::Metal4Mpp));
    md::set_qsa_attend_a10_nvfp4_for_test(-1);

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
    const auto t_m5_10c_16g = make_topo(true,  false, 17, 10, 16);
    const auto t_m5_pro_24g = make_topo(true,  false, 17, 20, 24);
    const auto t_m5_pro_32g = make_topo(true,  false, 17, 20, 32);
    const auto t_m5_pro_48g = make_topo(true,  false, 17, 20, 48);
    const auto t_m5_pro_64g = make_topo(true,  false, 17, 20, 64);
    const auto t_m5_max_64g = make_topo(true,  false, 17, 40, 64);
    const auto t_m5_u_96g   = make_topo(true,  false, 17, 64, 96);
    const auto t_m5_u_256g  = make_topo(true,  false, 17, 80, 256);
    const auto t_a11_u_128g = make_topo(true,  true,  18, 64, 128);

    auto expect_en = [&](const md::MetalHwTopo& t, bool want, const char* lbl) {
        md::set_hw_topo_override_for_test(&t);
        const bool got = md::qsa_attend_a10_nvfp4_enabled();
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
    expect_en(t_m5_10c_16g, false, "apple10-10c-16g");
    expect_en(t_m5_pro_24g, false, "apple10-pro-24g");
    expect_en(t_m5_pro_32g, false, "apple10-pro-32g");
    expect_en(t_m5_pro_48g, false, "apple10-pro-48g");
    expect_en(t_m5_pro_64g, true,  "apple10-pro-64g");
    expect_en(t_m5_max_64g, false, "apple10-40c-64g");
    expect_en(t_a11_u_128g, false, "apple11-128g");
    expect_en(t_m5_u_96g,   true,  "apple10-ultra-96g");
    expect_en(t_m5_u_256g,  true,  "apple10-ultra-256g");

    // STRATA_METAL_AUTOTUNE=0, FORCE_M3=1, !optimize, non-M4 backend, and override(0) all cleanly disable V4
    // on ALL 3 verified tiers (apple10-ultra-96g+, apple10-64g+, and apple10-m5-16g)!
    for (const auto& verified_topo : {t_m5_u_256g, t_m5_pro_64g, t_m5_16g}) {
        md::set_hw_topo_override_for_test(&verified_topo);
        md::set_metal_autotune_override_for_test(0);
        if (md::qsa_attend_a10_nvfp4_enabled()) { std::printf("[FAIL] autotune=0 did not disable V4\n"); ++bad; }
        md::set_metal_autotune_override_for_test(1);

        md::set_metal_force_m3_override_for_test(1);
        if (md::qsa_attend_a10_nvfp4_enabled()) { std::printf("[FAIL] force_m3=1 did not disable V4\n"); ++bad; }
        md::set_metal_force_m3_override_for_test(0);

        md::set_mm_backend_for_test(int(md::MmBackend::Metal3Simdgroup));
        if (md::qsa_attend_a10_nvfp4_enabled() || md::qsa_attend_a10_nvfp4_ready(false)) {
            std::printf("[FAIL] Metal3 backend did not disable V4/ready\n");
            ++bad;
        }
        md::set_mm_backend_for_test(int(md::MmBackend::Metal4Mpp));

        g::metal::set_optimize(false);
        if (md::qsa_attend_a10_nvfp4_enabled()) { std::printf("[FAIL] optimize=0 did not disable V4\n"); ++bad; }
        g::metal::set_optimize(true);

        md::set_qsa_attend_a10_nvfp4_for_test(0);
        if (md::qsa_attend_a10_nvfp4_enabled()) { std::printf("[FAIL] override(0) did not disable V4\n"); ++bad; }
        md::set_qsa_attend_a10_nvfp4_for_test(-1);
    }

    // override(1) must still reject non-Apple10 topologies.
    md::set_qsa_attend_a10_nvfp4_for_test(1);
    expect_en(t_m4_16g, false, "override(1) on apple9");
    md::set_qsa_attend_a10_nvfp4_for_test(-1);

    // Alignment and geometry rejection checks on can_use().
    alignas(16) uint8_t dummy_qh[32]{}, dummy_k[32]{}, dummy_v[32]{}, dummy_pk[32]{}, dummy_pv[32]{};
    alignas(16) float dummy_out[16]{};
    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = dummy_pk;
    pfx.v_nvfp4 = dummy_pv;
    pfx.pfx_len = 64;
    md::set_hw_topo_override_for_test(&t_m5_u_256g);
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k, dummy_v, dummy_out, 256, 16, 2, /*ring=*/64, nullptr)) {
        std::printf("[FAIL] can_use did not reject ring > 0\n"); ++bad;
    }
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k, dummy_v, dummy_out, 128, 16, 2, 0, nullptr)) {
        std::printf("[FAIL] can_use did not reject dim != 256\n"); ++bad;
    }
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k, dummy_v, dummy_out, 256, 32, 2, 0, nullptr)) {
        std::printf("[FAIL] can_use did not reject G > 8\n"); ++bad;
    }
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k, dummy_v, dummy_out + 1, 256, 16, 2, 0, nullptr)) {
        std::printf("[FAIL] can_use did not reject out + 1\n"); ++bad;
    }
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k + 4, dummy_v, dummy_out, 256, 16, 2, 0, nullptr)) {
        std::printf("[FAIL] can_use did not reject k_nvfp4 + 4\n"); ++bad;
    }
    p::QsaKv2Seg bad_pfx = pfx;
    bad_pfx.k_nvfp4 = dummy_pk + 4;
    if (md::qsa_attend_a10_nvfp4_can_use(dummy_qh, dummy_k, dummy_v, dummy_out, 256, 16, 2, 0, &bad_pfx)) {
        std::printf("[FAIL] can_use did not reject pfx->k_nvfp4 + 4\n"); ++bad;
    }

    // Direct-dispatch precondition guards must throw std::invalid_argument without launching GPU work.
    alignas(16) int32_t dummy_ids[4]{}, dummy_cnt[4]{};
    auto expect_dispatch_throw = [&](const char* lbl, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            std::printf("[FAIL] dispatch did not throw std::invalid_argument for %s\n", lbl);
            ++bad;
        }
    };
    expect_dispatch_throw("null qh", [&] {
        md::qsa_attend_a10_nvfp4_dispatch(nullptr, dummy_k, dummy_v, dummy_ids, 4, dummy_cnt,
                                          dummy_out, 256, 16, 2, 2, 1.0f, nullptr);
    });
    expect_dispatch_throw("sel_cap>0 with null sel_ids", [&] {
        md::qsa_attend_a10_nvfp4_dispatch(dummy_qh, dummy_k, dummy_v, nullptr, 4, dummy_cnt,
                                          dummy_out, 256, 16, 2, 2, 1.0f, nullptr);
    });
    expect_dispatch_throw("dim != 256", [&] {
        md::qsa_attend_a10_nvfp4_dispatch(dummy_qh, dummy_k, dummy_v, dummy_ids, 4, dummy_cnt,
                                          dummy_out, 128, 16, 2, 2, 1.0f, nullptr);
    });
    expect_dispatch_throw("null CoW pfx pool", [&] {
        p::QsaKv2Seg null_pfx{};
        null_pfx.pfx_len = 64;
        md::qsa_attend_a10_nvfp4_dispatch(dummy_qh, dummy_k, dummy_v, dummy_ids, 4, dummy_cnt,
                                          dummy_out, 256, 16, 2, 2, 1.0f, nullptr, &null_pfx);
    });

    std::printf("[%s] Suite 0: policy, strict apple10-ultra-96g+/64g+/m5-16g whitelist, autotune=0/m3 rollback & dispatch guards (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_compile_pipelines() {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    md::set_metal_force_m3_override_for_test(0);
    int bad = 0;
    const std::string& src = md::qsa_attend_a10_nvfp4_source();
    if (src.empty()) {
        std::printf("[FAIL] qsa_attend_a10_nvfp4_source() is empty\n");
        return 1;
    }
    const char* kNames[] = {
        "q4_qsa_attend_a10_nvfp4_v4",
        "q4_qsa_attend_a10_nvfp4_v4_cow",
        "q4_qsa_attend_a10_nvfp4_layout_probe",
    };
    for (const char* k : kNames) {
        std::string err;
        auto* pipe = md::pipeline("poly_qsa_attend_a10_nvfp4", src.c_str(), k, err, /*fast_math=*/false);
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
    if (!md::qsa_attend_a10_nvfp4_ready(false) || !md::qsa_attend_a10_nvfp4_ready(true)) {
        std::printf("[FAIL] qsa_attend_a10_nvfp4_ready(false/true) or 1-TG layout probe returned false\n");
        ++bad;
    }
    const size_t alloc1 = g::metal::current_allocated_bytes();
    const uint64_t disp1 = g::metal::stats().dispatches;
    if (alloc1 != alloc0 || disp1 != disp0) {
        std::printf("[FAIL] layout probe leaked runtime state: alloc_delta=%zd disp_delta=%llu\n",
                    static_cast<ptrdiff_t>(alloc1) - static_cast<ptrdiff_t>(alloc0),
                    (unsigned long long) (disp1 - disp0));
        ++bad;
    }
    std::printf("[%s] Suite 1: compile-check (3/3 fast_math=false pipelines + 1-TG layout probe PASS, 0 B runtime delta)\n",
                bad == 0 ? "PASS" : "FAIL");
    return bad;
}

// Helper to run V4 (override=1) vs V3 (override=0) through q4_qsa_attend_v3_nvfp4_raw, plus optional packed entrypoint.
int run_and_compare_v4_vs_v3(g::Stream s, const std::vector<float>& q_h,
                             const Buffer& dk_sfx, const Buffer& dv_sfx,
                             const std::vector<uint8_t>& k_sfx_h, const std::vector<uint8_t>& v_sfx_h,
                             const p::QsaKv2Seg* pfx,
                             const std::vector<uint8_t>* k_pfx_h, const std::vector<uint8_t>* v_pfx_h,
                             const std::vector<int32_t>& ids_h, const std::vector<int32_t>& cnt_h,
                             const std::vector<int32_t>* merge_keys_h,
                             int rows, int n_head, int n_kv, int sel_cap, float scale,
                             const char* label, bool also_test_packed,
                             float tol_vs_v3 = 1e-5f, float tol_vs_cpu = 5e-3f) {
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
    Buffer dout_v3(n_out * sizeof(float));
    Buffer dout_v4(n_out * sizeof(float));

    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    // Baseline V3 (override=0 -> exact production q4_qsa_attend_batch_v3_mpp_nvfp4_8[_cow]_nopfx)
    md::set_qsa_attend_a10_nvfp4_for_test(0);
    ck(g::memset_async(dout_v3.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                                        dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                        dout_v3.as(), dpart.as(), part_floats,
                                        kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, pfx, mk_ptr)) {
        std::printf("[FAIL] %s: V3 baseline raw call returned false\n", label);
        return 1;
    }

    // Candidate V4 (override=1 -> q4_qsa_attend_a10_nvfp4_v4[_cow])
    md::set_qsa_attend_a10_nvfp4_for_test(1);
    ck(g::memset_async(dout_v4.ptr, 0xEF, n_out * sizeof(float), s));
    if (!md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                                        dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                        dout_v4.as(), dpart.as(), part_floats,
                                        kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, pfx, mk_ptr)) {
        std::printf("[FAIL] %s: V4 candidate raw call returned false\n", label);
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
    const auto cpu_ref = cpu_attend_nvfp4_ref(q_h, k_sfx_h, v_sfx_h, k_pfx_h, v_pfx_h,
                                              pfx ? pfx->pfx_len : 0,
                                              ids_h, cnt_h, rows, n_head, n_kv, sel_cap, scale, /*ring=*/0);
    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs V3)", label);
    bad += check_vs_ref(got_v4, got_v3, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_v3, 0.999999);
    std::snprintf(lbl, sizeof(lbl), "%s (V4 vs CPU)", label);
    bad += check_vs_ref(got_v4, cpu_ref, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, tol_vs_cpu, 0.99999);

    if (also_test_packed && !mk_ptr) {
        Buffer dout_pk(n_out * sizeof(float));
        md::set_qsa_attend_a10_nvfp4_for_test(1);
        ck(g::memset_async(dout_pk.ptr, 0xEF, n_out * sizeof(float), s));
        p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dpart.ptr, kDim, n_head, n_kv, rows, s);
        p::q4_qsa_attend_nvfp4_v3_run_packed(dpart.ptr, dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                                             dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                             dout_pk.as(), kDim, n_head, n_kv, rows, scale, /*ring=*/0, s, pfx);
        ck(g::stream_synchronize(s));
        const auto got_pk = dout_pk.read(n_out);
        if (std::memcmp(got_pk.data(), got_v4.data(), n_out * sizeof(float)) != 0) {
            std::snprintf(lbl, sizeof(lbl), "%s (packed V4 vs raw V4)", label);
            bad += check_vs_ref(got_pk, got_v4, &ids_h, &cnt_h, rows, n_head, sel_cap, lbl, 0.0f, 0.99999999);
            ++bad;
        }
    }
    return bad;
}

int test_regimes_and_cow_seam(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kCells = 4096;
    const float scale = 1.0f / std::sqrt(float(kDim));
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    std::vector<uint8_t> k_h, v_h;
    fill_random_nvfp4(k_h, kCells, kNKv, rng);
    fill_random_nvfp4(v_h, kCells, kNKv, rng);
    Buffer dk(k_h.size()), dv(v_h.size());
    dk.put(k_h.data(), k_h.size());
    dv.put(v_h.data(), v_h.size());

    // 2a) Non-CoW: all 3 sel_ids regimes (blk4 ~80% overlap + partial tails, arbitrary idx_block=1 sorted,
    //     unsorted + duplicates + negatives/INT_MAX) + non-null merge_keys!
    {
        constexpr int kRows = 24, kCap = 260;
        std::vector<float> q_h(size_t(kRows) * kNHead * kDim);
        for (float& x : q_h) x = qdist(rng);

        // Regime 1: Contiguous idx_block=4 sorted with ~80% overlap between paired rows + partial tails
        std::vector<int32_t> ids_blk4(size_t(kRows) * kCap, 0), cnt_blk4(kRows, 0);
        for (int pair = 0; pair < kRows / 2; ++pair) {
            std::vector<int32_t> blks0, blks1;
            const int n_blks = 48 + (pair % 15);
            for (int b = 0; b < n_blks; ++b) {
                const int blk = 4 + b * 6 + ((b % 5 == 0) ? 2 : 0);
                blks0.push_back(blk);
                if (b % 5 != 0) blks1.push_back(blk);
                else blks1.push_back(blk + 1);
            }
            std::sort(blks0.begin(), blks0.end());
            blks0.erase(std::unique(blks0.begin(), blks0.end()), blks0.end());
            std::sort(blks1.begin(), blks1.end());
            blks1.erase(std::unique(blks1.begin(), blks1.end()), blks1.end());

            auto fill_blk4 = [&](int r, const std::vector<int32_t>& bs, int tail_n) {
                int idx = 0;
                for (int b : bs) {
                    for (int k = 0; k < 4 && idx < kCap; ++k) ids_blk4[size_t(r) * kCap + size_t(idx++)] = b * 4 + k;
                }
                const int tail_base = (bs.empty() ? 0 : (bs.back() + 2) * 4);
                for (int t = 0; t < tail_n && idx < kCap; ++t) ids_blk4[size_t(r) * kCap + size_t(idx++)] = tail_base + t;
                cnt_blk4[size_t(r)] = idx;
            };
            fill_blk4(pair * 2 + 0, blks0, pair % 4);
            fill_blk4(pair * 2 + 1, blks1, (pair + 1) % 4);
        }
        bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                        ids_blk4, cnt_blk4, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                        "noncow_blk4_80pct_tails", /*also_test_packed=*/true);

        // Regime 2: Arbitrary sorted idx_block=1 (non-contiguous gaps, step 3 / prime strides)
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
        bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                        ids_s1, cnt_s1, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                        "noncow_sorted_idxblock1", /*also_test_packed=*/true);

        // Regime 3: Unsorted + duplicates + negative/INT_MAX sentinels (including all-negative row)
        std::vector<int32_t> ids_uns(size_t(kRows) * kCap, 0), cnt_uns(kRows, 0);
        for (int r = 0; r < kRows; ++r) {
            if (r == 2) {
                cnt_uns[size_t(r)] = 6;
                for (int j = 0; j < 6; ++j) ids_uns[size_t(r) * kCap + size_t(j)] = (j & 1) ? -3 : std::numeric_limits<int32_t>::max();
            } else {
                const int n = 15 + (r * 11) % 90;
                cnt_uns[size_t(r)] = n;
                for (int j = 0; j < n; ++j) {
                    int tok = (j % 7 == 0) ? -1 : ((j % 9 == 0) ? 77 : ((n - j) * 19 + r * 3) % kCells);
                    ids_uns[size_t(r) * kCap + size_t(j)] = tok;
                }
            }
        }
        bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                        ids_uns, cnt_uns, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                        "noncow_unsorted_dup_neg", /*also_test_packed=*/true);

        // Regime 4: Non-null merge_keys (paged-table style: strictly ascending logical keys -> permuted physical IDs)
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
        bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                        pids_h, cnt_mk, &mk_h, kRows, kNHead, kNKv, kCap, scale,
                                        "noncow_merge_keys", /*also_test_packed=*/false);
    }

    // 2b) CoW aligned (pfx_len = 192) & LARGE unaligned seam (pfx_len = 168971)!
    for (int pfx_len : {192, 168971}) {
        const int sfx_cells = 1024;
        std::vector<uint8_t> kp_h, vp_h, ks_h, vs_h;
        fill_random_nvfp4(kp_h, pfx_len, kNKv, rng, 0x1Cu, 0x28u);
        fill_random_nvfp4(vp_h, pfx_len, kNKv, rng, 0x1Cu, 0x28u);
        fill_random_nvfp4(ks_h, sfx_cells, kNKv, rng, 0x18u, 0x2Cu);
        fill_random_nvfp4(vs_h, sfx_cells, kNKv, rng, 0x18u, 0x2Cu);
        Buffer dkp(kp_h.size()), dvp(vp_h.size()), dks(ks_h.size()), dvs(vs_h.size());
        dkp.put(kp_h.data(), kp_h.size());
        dvp.put(vp_h.data(), vp_h.size());
        dks.put(ks_h.data(), ks_h.size());
        dvs.put(vs_h.data(), vs_h.size());

        p::QsaKv2Seg pfx{};
        pfx.k_nvfp4 = dkp.as<uint8_t>();
        pfx.v_nvfp4 = dvp.as<uint8_t>();
        pfx.pfx_len = pfx_len;

        constexpr int kRows = 16, kCap = 128;
        std::vector<float> q_h(size_t(kRows) * kNHead * kDim);
        for (float& x : q_h) x = qdist(rng);

        // Include strictly prefix, strictly suffix, straddling seam (pfx_len-8 .. pfx_len+16),
        // contiguous blk4 crossing unaligned pfx_len, arbitrary sorted, and unsorted crossing seam!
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
        set_r(0, rng_v(0, 64));                                    // strictly prefix (blk4)
        set_r(1, rng_v(std::max(0, pfx_len - 96) & ~3, pfx_len));  // strictly prefix ending at pfx_len-1
        set_r(2, rng_v(pfx_len, pfx_len + 64));                    // strictly suffix
        set_r(3, rng_v(pfx_len + 128, pfx_len + 200));             // strictly suffix
        set_r(4, rng_v(seam_blk, seam_blk + 100));                 // blk4 straddling unaligned seam!
        set_r(5, rng_v(seam_blk + 4, seam_blk + 103));             // blk4 straddling seam + tail 3!
        set_r(6, rng_v(pfx_len - 20, pfx_len + 45, 2));            // non-blk4 sorted straddling seam
        set_r(7, rng_v(pfx_len - 19, pfx_len + 46, 2));            // non-blk4 sorted straddling seam
        set_r(8, {pfx_len + 50, pfx_len - 1, pfx_len, pfx_len - 2, pfx_len + 1, 0, pfx_len + 50, -1}); // unsorted+dup+neg
        set_r(9, {pfx_len, pfx_len - 1, pfx_len + 300, 12, pfx_len - 3});
        set_r(10, {});
        set_r(11, rng_v(seam_blk, seam_blk + 40));                 // empty row 0 + seam-straddling row 1
        set_r(12, rng_v(seam_blk, seam_blk + 40));                 // seam-straddling row 0 + empty row 1
        set_r(13, {});
        set_r(14, rng_v(0, 128));
        set_r(15, rng_v(pfx_len - 4, pfx_len + 124));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "cow_pfxlen_%d", pfx_len);
        bad += run_and_compare_v4_vs_v3(s, q_h, dks, dvs, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                        ids_c, cnt_c, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                        lbl, /*also_test_packed=*/true);
    }

    std::printf("[%s] Suite 2: non-CoW + CoW (aligned 192 & unaligned 168971 seam) x all 3 regimes + merge_keys (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_edge_cases_and_fallbacks(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2;
    constexpr int kCells = 4096;
    const float scale = 1.0f / std::sqrt(float(kDim));
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    std::vector<uint8_t> k_h, v_h;
    fill_random_nvfp4(k_h, kCells, kNKv, rng);
    fill_random_nvfp4(v_h, kCells, kNKv, rng);
    Buffer dk(k_h.size()), dv(v_h.size());
    dk.put(k_h.data(), k_h.size());
    dv.put(v_h.data(), v_h.size());

    // 3a) rows in {1, 2, 3, 13, 64} x G in {1, 4, 8} + empty-row pairings
    for (int G : {1, 4, 8}) {
        const int n_head = kNKv * G;
        for (int rows : {1, 2, 3, 13, 64}) {
            constexpr int kCap = 96;
            std::vector<float> q_h(size_t(rows) * size_t(n_head) * kDim);
            for (float& x : q_h) x = qdist(rng);
            std::vector<int32_t> ids_h(size_t(rows) * kCap, 0), cnt_h(rows, 0);
            for (int r = 0; r < rows; ++r) {
                int n = 0;
                if (rows == 2 && r == 0) n = 0;
                else if (rows == 2 && r == 1) n = 33;
                else if (r == 0 && rows >= 13) n = 0;
                else if (r == 1 && rows >= 13) n = 0;
                else if (r == 2 && rows >= 13) n = 0;
                else if (r == 3 && rows >= 13) n = 45;
                else if (r == 4 && rows >= 13) n = 37;
                else if (r == 5 && rows >= 13) n = 0;
                else n = 1 + ((r * 19 + G * 7) % (kCap - 1));
                cnt_h[size_t(r)] = n;
                const int base = (r * 24) % (kCells - kCap);
                for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = base + j;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "edge_G%d_R%d", G, rows);
            bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                            ids_h, cnt_h, nullptr, rows, n_head, kNKv, kCap, scale,
                                            lbl, /*also_test_packed=*/true);
        }
    }

    // 3b) Specific sel_count sweep: {0+0, 0+33, 33+0, 1, 3, 4, 17, 31, 32, 33, 65, 2047, 2048}
    {
        const int n_head = kNKv * 8;
        const int pair_cnts[][2] = {
            {0, 0}, {0, 33}, {33, 0}, {0, 1}, {1, 0},
            {1, 3}, {3, 4}, {4, 17}, {17, 31}, {31, 32},
            {32, 33}, {33, 65}, {65, 2047}, {2047, 2048}, {2048, 2048},
        };
        constexpr int kCap = 2048;
        const int rows = int(std::size(pair_cnts)) * 2;
        std::vector<float> q_h(size_t(rows) * size_t(n_head) * kDim);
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
        bad += run_and_compare_v4_vs_v3(s, q_h, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                        ids_h, cnt_h, nullptr, rows, n_head, kNKv, kCap, scale,
                                        "edge_sel_count_0_to_2048", /*also_test_packed=*/true);
    }

    // 3c) Unaligned pointer fallback (out + 1, k_nvfp4 + 4) & ring > 0 fallback -> bit-exact V3 match!
    {
        constexpr int rows = 18, n_head = kNKv * 8, kCap = 64;
        const size_t n_out = size_t(rows) * size_t(n_head) * kDim;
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

        // Buffer with +4B prefix padding for k_nvfp4 + 4 and out + 1
        std::vector<uint8_t> k_pad(4 + k_h.size(), 0);
        std::memcpy(k_pad.data() + 4, k_h.data(), k_h.size());
        Buffer dk_pad(k_pad.size());
        dk_pad.put(k_pad.data(), k_pad.size());
        Buffer dout_pad_v3((1 + n_out) * sizeof(float));
        Buffer dout_pad_v4((1 + n_out) * sizeof(float));

        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);

        auto check_bit_exact_fallback = [&](const uint8_t* kp, float* o3, float* o4, int ring, const char* lbl) {
            md::set_qsa_attend_a10_nvfp4_for_test(0);
            ck(g::memset_async(dout_pad_v3.ptr, 0xEF, (1 + n_out) * sizeof(float), s));
            const bool ok3 = md::q4_qsa_attend_v3_nvfp4_raw(
                dq.as(), kp, dv.as<uint8_t>(), dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                o3, dpart.as(), part_floats, kDim, n_head, kNKv, rows, scale, ring, s);
            md::set_qsa_attend_a10_nvfp4_for_test(1);
            ck(g::memset_async(dout_pad_v4.ptr, 0xEF, (1 + n_out) * sizeof(float), s));
            const bool ok4 = md::q4_qsa_attend_v3_nvfp4_raw(
                dq.as(), kp, dv.as<uint8_t>(), dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                o4, dpart.as(), part_floats, kDim, n_head, kNKv, rows, scale, ring, s);
            ck(g::stream_synchronize(s));
            if (!ok3 || !ok4) {
                std::printf("[FAIL] %s: raw call failed (ok3=%d ok4=%d)\n", lbl, int(ok3), int(ok4));
                ++bad;
                return;
            }
            const auto r3 = dout_pad_v3.read(1 + n_out);
            const auto r4 = dout_pad_v4.read(1 + n_out);
            const size_t off = (o3 == dout_pad_v3.as() + 1) ? 1u : 0u;
            if (std::memcmp(r3.data() + off, r4.data() + off, n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] %s: fallback did not match V3 bit-for-bit\n", lbl);
                ++bad;
            }
        };

        check_bit_exact_fallback(dk.as<uint8_t>(), dout_pad_v3.as() + 1, dout_pad_v4.as() + 1, 0, "fallback_out_plus1");
        check_bit_exact_fallback(dk_pad.as<uint8_t>() + 4, dout_pad_v3.as(), dout_pad_v4.as(), 0, "fallback_knvfp4_plus4");
        check_bit_exact_fallback(dk.as<uint8_t>(), dout_pad_v3.as(), dout_pad_v4.as(), /*ring=*/256, "fallback_ring256");

        // 3d) Unaligned mid-block tail overlap in blk4 -> pmerge handoff (stresses blk4_lim = min_tail & ~3)!
        {
            constexpr int h_rows = 8, h_cap = 72;
            std::vector<float> h_q(size_t(h_rows) * n_head * kDim);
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
            // Pair 0..1: ids0=[0..31, 33] (min_tail=33 -> blk4_lim=32) paired with ids1=[0..35]
            set_seq(0, make_range(0, 32, {33}));
            set_seq(1, make_range(0, 36, {}));
            // Pair 2..3: ids0=[0..27, 29] (min_tail=29 -> blk4_lim=28, immediate handoff) paired with ids1=[0..35]
            set_seq(2, make_range(0, 28, {29}));
            set_seq(3, make_range(0, 36, {}));
            // Pair 4..5: ids0=[0..63, 65] (2 full blk4 tiles then handoff at 64) paired with ids1=[0..67]
            set_seq(4, make_range(0, 64, {65}));
            set_seq(5, make_range(0, 68, {}));
            // Pair 6..7: ids0=[0..35] paired with ids1=[0..31, 34, 35] (tail on row 1!)
            set_seq(6, make_range(0, 36, {}));
            set_seq(7, make_range(0, 32, {34, 35}));
            bad += run_and_compare_v4_vs_v3(s, h_q, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                            h_ids, h_cnt, nullptr, h_rows, n_head, kNKv, h_cap, scale,
                                            "edge_blk4_midblock_tail_handoff", /*also_test_packed=*/true,
                                            /*tol_vs_v3=*/1e-6f);
        }

        // 3e) Invalid / unsorted / duplicate / negative / INT_MAX merge_keys fail-closed fallback!
        {
            constexpr int m_rows = 8, m_cap = 48;
            std::vector<float> m_q(size_t(m_rows) * n_head * kDim);
            for (float& x : m_q) x = qdist(rng);
            std::vector<int32_t> m_ids(size_t(m_rows) * m_cap, 0), m_mk(size_t(m_rows) * m_cap, 0), m_cnt(m_rows, 0);
            for (int r = 0; r < m_rows; ++r) {
                const int n = 20 + r * 3;
                m_cnt[size_t(r)] = n;
                for (int j = 0; j < n; ++j) {
                    m_ids[size_t(r) * m_cap + size_t(j)] = (r * 17 + j * 5) % kCells;
                    if (r == 0 || r == 1) m_mk[size_t(r) * m_cap + size_t(j)] = (n - j) * 2;  // descending
                    else if (r == 2 || r == 3) m_mk[size_t(r) * m_cap + size_t(j)] = (j / 2) * 4;  // duplicate keys
                    else if (r == 4 || r == 5) m_mk[size_t(r) * m_cap + size_t(j)] = (j == 7) ? -5 : j * 3;  // negative key
                    else m_mk[size_t(r) * m_cap + size_t(j)] = (j == 5) ? std::numeric_limits<int32_t>::max() : j * 3;  // INT_MAX
                }
            }
            bad += run_and_compare_v4_vs_v3(s, m_q, dk, dv, k_h, v_h, nullptr, nullptr, nullptr,
                                            m_ids, m_cnt, &m_mk, m_rows, n_head, kNKv, m_cap, scale,
                                            "edge_invalid_merge_keys_fallback", /*also_test_packed=*/false);
        }

        // 3f) sel_cap == 0 && sel_ids == nullptr via q4_qsa_attend_nvfp4_v3_run_packed (non-CoW & CoW)
        {
            p::QsaKv2Seg pfx0{};
            pfx0.k_nvfp4 = dk.as<uint8_t>();
            pfx0.v_nvfp4 = dv.as<uint8_t>();
            pfx0.pfx_len = 64;
            std::vector<int32_t> zcnt(rows, 0);
            Buffer dzcnt(zcnt.size() * sizeof(int32_t));
            dzcnt.put(zcnt.data(), zcnt.size() * sizeof(int32_t));
            Buffer dout_z(n_out * sizeof(float));
            md::set_qsa_prefill_v3_for_test(1);
            md::set_qsa_prefill_v3_fast_for_test(1);
            md::set_qsa_v3_cow_for_test(1);
            md::set_qsa_attend_a10_nvfp4_for_test(1);
            p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dpart.ptr, kDim, n_head, kNKv, rows, s);
            const p::QsaKv2Seg* pfx_cases[2] = {nullptr, &pfx0};
            for (const p::QsaKv2Seg* cp : pfx_cases) {
                ck(g::memset_async(dout_z.ptr, 0xEF, n_out * sizeof(float), s));
                p::q4_qsa_attend_nvfp4_v3_run_packed(dpart.ptr, dk.as<uint8_t>(), dv.as<uint8_t>(),
                                                     /*sel_ids=*/nullptr, /*sel_cap=*/0, dzcnt.as<int32_t>(),
                                                     dout_z.as(), kDim, n_head, kNKv, rows, scale, 0, s, cp);
                ck(g::stream_synchronize(s));
                const auto rz = dout_z.read(n_out);
                int nz = 0;
                for (float v : rz) if (v != 0.0f) ++nz;
                if (nz != 0) {
                    std::printf("[FAIL] sel_cap=0 sel_ids=nullptr (%s): %d non-zero outputs\n",
                                cp ? "cow" : "noncow", nz);
                    ++bad;
                }
            }
        }

        // 3g) set_qsa_prefill_v3_fast_for_test(0) cleanly bypasses V4 (even with V4 override=1 -> bit-exact V3 match!)
        {
            md::set_qsa_prefill_v3_for_test(1);
            md::set_qsa_prefill_v3_fast_for_test(0);

            md::set_qsa_attend_a10_nvfp4_for_test(0);
            ck(g::memset_async(dout_pad_v3.ptr, 0xEF, n_out * sizeof(float), s));
            const bool ok3 = md::q4_qsa_attend_v3_nvfp4_raw(
                dq.as(), dk.as<uint8_t>(), dv.as<uint8_t>(), dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                dout_pad_v3.as(), dpart.as(), part_floats, kDim, n_head, kNKv, rows, scale, 0, s);
            md::set_qsa_attend_a10_nvfp4_for_test(1);
            ck(g::memset_async(dout_pad_v4.ptr, 0xEF, n_out * sizeof(float), s));
            const bool ok4 = md::q4_qsa_attend_v3_nvfp4_raw(
                dq.as(), dk.as<uint8_t>(), dv.as<uint8_t>(), dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                dout_pad_v4.as(), dpart.as(), part_floats, kDim, n_head, kNKv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            auto r3 = dout_pad_v3.read(n_out);
            auto r4 = dout_pad_v4.read(n_out);
            if (!ok3 || !ok4 || std::memcmp(r3.data(), r4.data(), n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] v3_fast=0 bypass (raw): did not match V3 bit-for-bit\n");
                ++bad;
            }

            // Also verify packed entrypoint bypasses V4 when v3_fast=0.
            p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dpart.ptr, kDim, n_head, kNKv, rows, s);
            md::set_qsa_attend_a10_nvfp4_for_test(0);
            ck(g::memset_async(dout_pad_v3.ptr, 0xEF, n_out * sizeof(float), s));
            p::q4_qsa_attend_nvfp4_v3_run_packed(dpart.ptr, dk.as<uint8_t>(), dv.as<uint8_t>(),
                                                 dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                 dout_pad_v3.as(), kDim, n_head, kNKv, rows, scale, 0, s);
            md::set_qsa_attend_a10_nvfp4_for_test(1);
            ck(g::memset_async(dout_pad_v4.ptr, 0xEF, n_out * sizeof(float), s));
            p::q4_qsa_attend_nvfp4_v3_run_packed(dpart.ptr, dk.as<uint8_t>(), dv.as<uint8_t>(),
                                                 dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                 dout_pad_v4.as(), kDim, n_head, kNKv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            r3 = dout_pad_v3.read(n_out);
            r4 = dout_pad_v4.read(n_out);
            if (std::memcmp(r3.data(), r4.data(), n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] v3_fast=0 bypass (packed): did not match V3 bit-for-bit\n");
                ++bad;
            }
        }
    }

    std::printf("[%s] Suite 3: edge cases (rows 1..64, G 1/4/8, sel_count 0..2048, mid-block tail handoff, invalid merge_keys, sel_cap=0, v3_fast=0 bypass, out+1/k+4/ring fallback; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_adversarial_ue4m3_stress(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kPfx = 64, kSfx = 64, kRows = 16, kCap = 64;
    const float scale = 1.0f / std::sqrt(float(kDim));
    // Small Q so Q.K stays within FP16/FP32 non-overflow range even at scale=448.0 * 6.0 = 2688.0!
    std::uniform_real_distribution<float> qdist(-1e-3f, 1e-3f);
    std::vector<float> q_h(size_t(kRows) * kNHead * kDim);
    for (float& x : q_h) x = qdist(rng);

    auto make_extreme_pool = [&](int n_rows) {
        std::vector<uint8_t> buf(size_t(n_rows) * kNKv * kNv4HeadBytes, 0u);
        const uint8_t extreme_scales[6] = {0x7Eu, 0xFEu, 0x7Fu, 0xFFu, 0x7Du, 0x7Eu};
        const uint8_t extreme_nibbles[4] = {0x77u, 0xFFu, 0x7Fu, 0xF7u};  // +/-6.0 combinations
        for (int r = 0; r < n_rows; ++r) {
            for (int kvh = 0; kvh < kNKv; ++kvh) {
                uint8_t* hd = buf.data() + (size_t(r) * kNKv + size_t(kvh)) * kNv4HeadBytes;
                for (size_t i = 0; i < 128; ++i) hd[i] = extreme_nibbles[(r + kvh + int(i)) & 3];
                for (size_t i = 0; i < 16; ++i) hd[128 + i] = extreme_scales[(r + kvh + int(i)) % 6];
            }
        }
        return buf;
    };

    const auto kp_h = make_extreme_pool(kPfx);
    const auto vp_h = make_extreme_pool(kPfx);
    const auto ks_h = make_extreme_pool(kSfx);
    const auto vs_h = make_extreme_pool(kSfx);
    Buffer dkp(kp_h.size()), dvp(vp_h.size()), dks(ks_h.size()), dvs(vs_h.size());
    dkp.put(kp_h.data(), kp_h.size());
    dvp.put(vp_h.data(), vp_h.size());
    dks.put(ks_h.data(), ks_h.size());
    dvs.put(vs_h.data(), vs_h.size());

    std::vector<int32_t> ids_nc(size_t(kRows) * kCap, 0), cnt_nc(kRows, kCap);
    std::vector<int32_t> ids_cow(size_t(kRows) * kCap, 0), cnt_cow(kRows, kCap);
    for (int r = 0; r < kRows; ++r) {
        for (int j = 0; j < kCap; ++j) {
            ids_nc[size_t(r) * kCap + size_t(j)] = j;
            ids_cow[size_t(r) * kCap + size_t(j)] = 32 + j;  // straddles pfx_len=64
        }
    }

    // Scale=448.0 * 6.0 = 2688.0 -> V outputs are O(10^3); allow relative tolerance vs CPU and tight vs V3.
    bad += run_and_compare_v4_vs_v3(s, q_h, dks, dvs, ks_h, vs_h, nullptr, nullptr, nullptr,
                                    ids_nc, cnt_nc, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                    "ue4m3_stress_noncow", /*also_test_packed=*/true,
                                    /*tol_vs_v3=*/5e-3f, /*tol_vs_cpu=*/5.0f);

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = dkp.as<uint8_t>();
    pfx.v_nvfp4 = dvp.as<uint8_t>();
    pfx.pfx_len = kPfx;
    bad += run_and_compare_v4_vs_v3(s, q_h, dks, dvs, ks_h, vs_h, &pfx, &kp_h, &vp_h,
                                    ids_cow, cnt_cow, nullptr, kRows, kNHead, kNKv, kCap, scale,
                                    "ue4m3_stress_cow", /*also_test_packed=*/true,
                                    /*tol_vs_v3=*/5e-3f, /*tol_vs_cpu=*/5.0f);

    std::printf("[%s] Suite 4: adversarial UE4M3 stress (scale=448.0 0x7E & invalid 0xFE/0x7F/0xFF -> 0 NaN/Inf; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_icb_graph_capture_replay(g::Stream s, std::mt19937& rng) {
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
    std::vector<uint8_t> kp_h, vp_h, ks_h, vs_h;
    fill_random_nvfp4(kp_h, kPfx, kNKv, rng);
    fill_random_nvfp4(vp_h, kPfx, kNKv, rng);
    fill_random_nvfp4(ks_h, kSfx, kNKv, rng);
    fill_random_nvfp4(vs_h, kSfx, kNKv, rng);

    Buffer dq(q_h), dpart(part_floats * sizeof(float));
    Buffer dkp(kp_h.size()), dvp(vp_h.size()), dks(ks_h.size()), dvs(vs_h.size());
    dkp.put(kp_h.data(), kp_h.size());
    dvp.put(vp_h.data(), vp_h.size());
    dks.put(ks_h.data(), ks_h.size());
    dvs.put(vs_h.data(), vs_h.size());

    std::vector<int32_t> ids_h(size_t(kRows) * kCap, 0), cnt_h(kRows, 0);
    for (int r = 0; r < kRows; ++r) {
        const int n = (r == 0) ? 0 : (64 + (r % 5) * 12 + (r % 4));
        cnt_h[size_t(r)] = std::min(n, kCap);
        const int base = (r * 8) % (kPfx + kSfx - kCap);
        for (int j = 0; j < cnt_h[size_t(r)]; ++j) ids_h[size_t(r) * kCap + size_t(j)] = base + j;
    }
    Buffer dids(ids_h.size() * sizeof(int32_t)), dcnt(cnt_h.size() * sizeof(int32_t));
    dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer dout_ref(n_out * sizeof(float)), dout_icb(n_out * sizeof(float));

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = dkp.as<uint8_t>();
    pfx.v_nvfp4 = dvp.as<uint8_t>();
    pfx.pfx_len = kPfx;

    auto run_graph_case = [&](const p::QsaKv2Seg* cur_pfx, bool use_packed, const char* tag) {
        // Compute V3 baseline reference first.
        md::set_qsa_attend_a10_nvfp4_for_test(0);
        ck(g::memset_async(dout_ref.ptr, 0xEF, n_out * sizeof(float), s));
        if (!md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dks.as<uint8_t>(), dvs.as<uint8_t>(),
                                            dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                            dout_ref.as(), dpart.as(), part_floats,
                                            kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx)) {
            std::printf("[FAIL] icb %s: baseline failed\n", tag);
            ++bad;
            return;
        }
        ck(g::stream_synchronize(s));
        const auto ref = dout_ref.read(n_out);

        // Capture V4 graph.
        md::set_qsa_attend_a10_nvfp4_for_test(1);
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        if (use_packed) {
            p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dpart.ptr, kDim, kNHead, kNKv, kRows, s);
            p::q4_qsa_attend_nvfp4_v3_run_packed(dpart.ptr, dks.as<uint8_t>(), dvs.as<uint8_t>(),
                                                 dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                 dout_icb.as(), kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx);
        } else {
            (void) md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dks.as<uint8_t>(), dvs.as<uint8_t>(),
                                                  dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                  dout_icb.as(), dpart.as(), part_floats,
                                                  kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx);
        }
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
            bad += check_vs_ref(got, ref, &ids_h, &cnt_h, kRows, kNHead, kCap, lbl, 1e-5f, 0.999999);
            if (rep == 0) rep0 = got;
            else if (std::memcmp(got.data(), rep0.data(), n_out * sizeof(float)) != 0) {
                std::printf("[FAIL] icb %s rep=%d differed from rep=0\n", tag, rep);
                ++bad;
            }
        }
        ck(g::graph_exec_destroy(exec));
    };

    run_graph_case(nullptr, false, "noncow_raw");
    run_graph_case(nullptr, true,  "noncow_packed");
    run_graph_case(&pfx,    false, "cow_raw");
    run_graph_case(&pfx,    true,  "cow_packed");

    std::printf("[%s] Suite 5: Metal Graph / ICB capture + 3x replay with 0xEF poison (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_cold_pool_perf_comparison(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kSelCap = 2048;
    constexpr int kPoolCells = 131072;
    constexpr int kPfxLen = 98304;
    const float scale = 1.0f / std::sqrt(float(kDim));
    std::uniform_real_distribution<float> qdist(-0.5f, 0.5f);

    std::vector<uint8_t> k_h, v_h;
    fill_random_nvfp4(k_h, kPoolCells, kNKv, rng);
    fill_random_nvfp4(v_h, kPoolCells, kNKv, rng);
    Buffer dk(k_h.size()), dv(v_h.size());
    dk.put(k_h.data(), k_h.size());
    dv.put(v_h.data(), v_h.size());

    const size_t pfx_bytes = size_t(kPfxLen) * kNKv * kNv4HeadBytes;
    const size_t sfx_bytes = size_t(kPoolCells - kPfxLen) * kNKv * kNv4HeadBytes;
    Buffer dkp(pfx_bytes), dvp(pfx_bytes), dks(sfx_bytes), dvs(sfx_bytes);
    dkp.put(k_h.data(), pfx_bytes);
    dvp.put(v_h.data(), pfx_bytes);
    dks.put(k_h.data() + pfx_bytes, sfx_bytes);
    dvs.put(v_h.data() + pfx_bytes, sfx_bytes);

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = dkp.as<uint8_t>();
    pfx.v_nvfp4 = dvp.as<uint8_t>();
    pfx.pfx_len = kPfxLen;

    md::set_qsa_prefill_v3_for_test(1);
    md::set_qsa_prefill_v3_fast_for_test(1);
    md::set_qsa_v3_cow_for_test(1);

    const size_t store_before = md::q4_qsa_mpp_store_bytes();

    for (int rows : {2048, 4096}) {
        const size_t n_q = size_t(rows) * kNHead * kDim;
        const size_t qh_bytes = p::q4_qsa_attend_nvfp4_v3_qh_floats(kNKv, rows) * sizeof(float);
        std::vector<float> q_h(n_q);
        for (float& x : q_h) x = qdist(rng);

        // Realistic QSA idx_block=4 top-512 blocks with ~80% overlap between paired adjacent rows.
        std::vector<int32_t> ids_h(size_t(rows) * kSelCap, 0), cnt_h(rows, kSelCap);
        const int n_blks_pool = kPoolCells / 4;
        for (int pair = 0; pair < rows / 2; ++pair) {
            const int stride = n_blks_pool / 512;
            const int base0 = (pair * 17) % stride;
            for (int b = 0; b < 512; ++b) {
                const int blk0 = (b * stride + base0) % n_blks_pool;
                const int blk1 = (b % 5 == 0) ? ((blk0 + 1) % n_blks_pool) : blk0;
                for (int k = 0; k < 4; ++k) {
                    ids_h[size_t(pair * 2 + 0) * kSelCap + size_t(b * 4 + k)] = blk0 * 4 + k;
                    ids_h[size_t(pair * 2 + 1) * kSelCap + size_t(b * 4 + k)] = blk1 * 4 + k;
                }
            }
        }
        Buffer dq(q_h), dqh(qh_bytes), dout_v3(n_q * sizeof(float)), dout_v4(n_q * sizeof(float));
        Buffer dids(ids_h.size() * sizeof(int32_t)), dcnt(cnt_h.size() * sizeof(int32_t));
        dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
        dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
        p::q4_qsa_attend_nvfp4_v3_pack_q(dq.as(), dqh.ptr, kDim, kNHead, kNKv, rows, s);
        ck(g::stream_synchronize(s));

        for (int cow = 0; cow < 2; ++cow) {
            const uint8_t* kp = cow ? dks.as<uint8_t>() : dk.as<uint8_t>();
            const uint8_t* vp = cow ? dvs.as<uint8_t>() : dv.as<uint8_t>();
            const p::QsaKv2Seg* cpfx = cow ? &pfx : nullptr;

            auto bench_mode = [&](int ov, Buffer& dout, int warmup, int iters) {
                md::set_qsa_attend_a10_nvfp4_for_test(ov);
                for (int i = 0; i < warmup; ++i) {
                    p::q4_qsa_attend_nvfp4_v3_run_packed(dqh.ptr, kp, vp, dids.as<int32_t>(), kSelCap,
                                                         dcnt.as<int32_t>(), dout.as(), kDim, kNHead, kNKv,
                                                         rows, scale, 0, s, cpfx);
                }
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    p::q4_qsa_attend_nvfp4_v3_run_packed(dqh.ptr, kp, vp, dids.as<int32_t>(), kSelCap,
                                                         dcnt.as<int32_t>(), dout.as(), kDim, kNHead, kNKv,
                                                         rows, scale, 0, s, cpfx);
                }
                ck(g::stream_synchronize(s));
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
            };

            const double ms_v3 = bench_mode(0, dout_v3, /*warmup=*/3, /*iters=*/8);
            const double ms_v4 = bench_mode(1, dout_v4, /*warmup=*/3, /*iters=*/8);
            const double flops = 4.0 * double(rows) * double(kNHead) * double(kSelCap) * double(kDim);
            const double tf_v3 = flops / (ms_v3 * 1e9);
            const double tf_v4 = flops / (ms_v4 * 1e9);

            if (rows == 2048) {
                const auto o3 = dout_v3.read(n_q);
                const auto o4 = dout_v4.read(n_q);
                const ParityStats pst = compute_stats(o4, o3, &ids_h, &cnt_h, rows, kNHead, kSelCap);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "perf_parity_R%d_%s", rows, cow ? "cow" : "noncow");
                bad += check_vs_ref(o4, o3, &ids_h, &cnt_h, rows, kNHead, kSelCap, lbl, 1e-5f, 0.999999);
                std::printf("[PARITY] rows=%4d %-6s V4 vs V3: max_abs=%.3e cos=%.8f non_finite=%d\n",
                            rows, cow ? "CoW" : "nonCoW", pst.max_abs, pst.cos_sim, pst.non_finite);
            }
            std::printf("[PERF] rows=%4d %-6s: V3=%.3f ms (%.2f TF/s) -> V4=%.3f ms (%.2f TF/s) | speedup=%.2fx\n",
                        rows, cow ? "CoW" : "nonCoW", ms_v3, tf_v3, ms_v4, tf_v4, ms_v3 / ms_v4);
        }
    }

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (store_after != store_before) {
        std::printf("[FAIL] Suite 6: qsa_mpp_store_bytes delta=%zd (expected 0)\n",
                    static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++bad;
    }
    return bad;
}

int test_multichunk_store_lease(g::Stream s, std::mt19937& rng) {
    ScopedRestore guard;
    g::metal::set_optimize(true);
    int bad = 0;

    // rows=300 with part_buf=nullptr forces QsaMppStore chunk_cap=256 (row_off=0 and row_off=256 > 0),
    // exercising out_sub, ids_sub, mkeys_sub, cnt_sub across chunk boundaries for both non-CoW (+merge_keys) and CoW.
    constexpr int kNKv = 2, kG = 8, kNHead = kNKv * kG;
    constexpr int kRows = 300, kCap = 64, kPfx = 192, kSfx = 512;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t n_out = size_t(kRows) * kNHead * kDim;
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);

    std::vector<float> q_h(n_out);
    for (float& x : q_h) x = qdist(rng);
    std::vector<uint8_t> kp_h, vp_h, ks_h, vs_h;
    fill_random_nvfp4(kp_h, kPfx, kNKv, rng, 0x1Cu, 0x28u);
    fill_random_nvfp4(vp_h, kPfx, kNKv, rng, 0x1Cu, 0x28u);
    fill_random_nvfp4(ks_h, kSfx, kNKv, rng, 0x18u, 0x2Cu);
    fill_random_nvfp4(vs_h, kSfx, kNKv, rng, 0x18u, 0x2Cu);
    Buffer dq(q_h), dkp(kp_h.size()), dvp(vp_h.size()), dks(ks_h.size()), dvs(vs_h.size());
    dkp.put(kp_h.data(), kp_h.size());
    dvp.put(vp_h.data(), vp_h.size());
    dks.put(ks_h.data(), ks_h.size());
    dvs.put(vs_h.data(), vs_h.size());

    std::vector<int32_t> page_map(kSfx);
    for (int i = 0; i < kSfx; ++i) page_map[size_t(i)] = (i * 197 + 11) % kSfx;
    std::vector<int32_t> ids_h(size_t(kRows) * kCap, 0), mk_h(size_t(kRows) * kCap, 0), cnt_h(kRows, 0);
    for (int r = 0; r < kRows; ++r) {
        const int n = (r == 256) ? 0 : (16 + (r % 48));
        cnt_h[size_t(r)] = n;
        for (int j = 0; j < n; ++j) {
            const int lkey = j * 2 + (((r & 1) && (j & 1)) ? 1 : 0);
            mk_h[size_t(r) * kCap + size_t(j)] = lkey;
            ids_h[size_t(r) * kCap + size_t(j)] = page_map[size_t(lkey % kSfx)];
        }
    }
    Buffer dids(ids_h.size() * sizeof(int32_t)), dmk(mk_h.size() * sizeof(int32_t)), dcnt(cnt_h.size() * sizeof(int32_t));
    dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    dmk.put(mk_h.data(), mk_h.size() * sizeof(int32_t));
    dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));

    // CoW selection table straddling pfx_len=192 across both chunks (including row 256..299!)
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

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = dkp.as<uint8_t>();
    pfx.v_nvfp4 = dvp.as<uint8_t>();
    pfx.pfx_len = kPfx;

    auto run_mc = [&](const int32_t* ids_p, const int32_t* cnt_p, const int32_t* mk_p,
                      const p::QsaKv2Seg* cur_pfx,
                      const std::vector<int32_t>& h_ids, const std::vector<int32_t>& h_cnt,
                      const char* lbl) {
        md::set_qsa_attend_a10_nvfp4_for_test(0);
        ck(g::memset_async(dout_v3.ptr, 0xEF, n_out * sizeof(float), s));
        const bool ok3 = md::q4_qsa_attend_v3_nvfp4_raw(
            dq.as(), dks.as<uint8_t>(), dvs.as<uint8_t>(), ids_p, kCap, cnt_p,
            dout_v3.as(), /*part_buf=*/nullptr, /*part_floats=*/0,
            kDim, kNHead, kNKv, kRows, scale, 0, s, cur_pfx, mk_p);
        const size_t store_after_v3 = md::q4_qsa_mpp_store_bytes();

        md::set_qsa_attend_a10_nvfp4_for_test(1);
        ck(g::memset_async(dout_v4.ptr, 0xEF, n_out * sizeof(float), s));
        const bool ok4 = md::q4_qsa_attend_v3_nvfp4_raw(
            dq.as(), dks.as<uint8_t>(), dvs.as<uint8_t>(), ids_p, kCap, cnt_p,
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
        const auto cpu = cpu_attend_nvfp4_ref(q_h, ks_h, vs_h,
                                              cur_pfx ? &kp_h : nullptr, cur_pfx ? &vp_h : nullptr,
                                              cur_pfx ? cur_pfx->pfx_len : 0,
                                              h_ids, h_cnt, kRows, kNHead, kNKv, kCap, scale, 0);
        char b1[96], b2[96];
        std::snprintf(b1, sizeof(b1), "%s (V4 vs V3)", lbl);
        std::snprintf(b2, sizeof(b2), "%s (V4 vs CPU)", lbl);
        bad += check_vs_ref(o4, o3, &h_ids, &h_cnt, kRows, kNHead, kCap, b1, 1e-5f, 0.999999);
        bad += check_vs_ref(o4, cpu, &h_ids, &h_cnt, kRows, kNHead, kCap, b2, 5e-3f, 0.99999);
    };

    run_mc(dids.as<int32_t>(), dcnt.as<int32_t>(), dmk.as<int32_t>(), nullptr, ids_h, cnt_h, "multichunk_r300_merge_keys");
    run_mc(dcids.as<int32_t>(), dccnt.as<int32_t>(), nullptr, &pfx, cids_h, ccnt_h, "multichunk_r300_cow");

    std::printf("[%s] Suite 7: multi-chunk QsaMppStore lease (rows=300, part_buf=nullptr, row_off=256, non-CoW+merge_keys & CoW; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    bad += test_policy_and_tier_whitelist();

    if (!md::hw_topo().is_apple10 || md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Apple10 Metal 4 MPP unavailable (is_apple10=%d mm_backend=%s)\n",
                    int(md::hw_topo().is_apple10), md::mm_backend_name());
        return bad == 0 ? 0 : 1;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(20261231u);

    bad += test_compile_pipelines();
    bad += test_regimes_and_cow_seam(s, rng);
    bad += test_edge_cases_and_fallbacks(s, rng);
    bad += test_adversarial_ue4m3_stress(s, rng);
    bad += test_icb_graph_capture_replay(s, rng);
    bad += test_cold_pool_perf_comparison(s, rng);
    bad += test_multichunk_store_lease(s, rng);

    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n",
                bad == 0 ? "ALL QSA ATTEND A10 NVFP4 V4 TESTS PASSED" : "QSA ATTEND A10 NVFP4 V4 TESTS FAILED",
                bad);
    return bad == 0 ? 0 : 1;
}
