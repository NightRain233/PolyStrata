// metal/poly_tests/gdn_a10_fused_parity.cpp - GPU parity, ICB replay, zero-leak head_done,
// policy whitelist, and fallback contract tests for Track 2 Sub-2C single-dispatch fused
// GDN Stage-1 (conv1d + SiLU + L2 + alpha/beta gates) + Stage-2 Adjoint Query Back-Propagation.
#include "dense_a10.hpp"
#include "gdn_a10.hpp"
#include "gdn_a10_fused.hpp"
#include "hw_topo.hpp"
#include "moe_mpp.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace g = strata::gpu;
namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kDim = 128;
constexpr float kEps = 1e-6f;
constexpr uint32_t kPadStride = 32u;
constexpr uint32_t kCanary = 0xA5A55A5Au;
constexpr uint32_t kPoisonHd = 0xDEADBEEFu;
constexpr float kPoisonF32 = -9999.0f;
constexpr uint16_t kPoisonF16Nan = 0x7E00u;

constexpr double kTolOutXh = 5e-3;
constexpr double kTolGatedIo = 2e-4;
constexpr double kTolCommitBuf = 1e-4;

void ck(g::Error e, const char* msg = "gpu error") {
    if (e != g::kSuccess) {
        std::fprintf(stderr, "FATAL %s: %s\n", msg, g::error_string(e));
        std::exit(1);
    }
}

struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    Buffer() = default;
    explicit Buffer(size_t n) : bytes(n) {
        if (n > 0) ck(g::malloc_device(&ptr, n), "malloc_device");
    }
    explicit Buffer(const std::vector<float>& v) : Buffer(v.size() * sizeof(float)) {
        put(v.data(), bytes);
    }
    ~Buffer() {
        if (ptr) g::free_device(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void put(const void* src, size_t n) {
        if (n > 0) ck(g::memcpy_sync(ptr, src, n, g::kHostToDevice), "H2D");
    }
    template <class T = float>
    T* as() { return static_cast<T*>(ptr); }
    template <class T = float>
    const T* as() const { return static_cast<const T*>(ptr); }
    template <class T = float>
    std::vector<T> read(size_t count) const {
        std::vector<T> out(count);
        if (count > 0) ck(g::memcpy_sync(out.data(), ptr, count * sizeof(T), g::kDeviceToHost), "D2H");
        return out;
    }
};

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t exp_i = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                --exp_i;
            }
            mant &= 0x03FFu;
            bits = sign | (uint32_t(exp_i + 127 - 15) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rtne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

std::vector<uint16_t> pack_bf16(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = f32_to_bf16_rtne(src[i]);
    return out;
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void poison_f32_buf(Buffer& buf, size_t count) {
    std::vector<float> v(count, kPoisonF32);
    buf.put(v.data(), count * sizeof(float));
}

void poison_f16_buf(Buffer& buf, size_t count) {
    std::vector<uint16_t> v(count, kPoisonF16Nan);
    buf.put(v.data(), count * sizeof(uint16_t));
}

double max_abs_f32(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

double max_abs_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = fp16_to_f32(a[i]);
        const float fb = fp16_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e30;
        m = std::max(m, std::fabs(double(fa) - double(fb)));
    }
    return m;
}

p::PolyTreeSpec make_tree8(const std::vector<int8_t>& raw_par) {
    p::PolyTreeSpec ts{};
    std::vector<int32_t> dummy_in(raw_par.size(), 0);
    std::vector<int32_t> dummy_out(raw_par.size(), 0);
    p::rebuild_poly_tree_dfs(int(raw_par.size()), raw_par.data(), dummy_in.data(), nullptr, ts, dummy_out.data());
    return ts;
}

p::PolyTreeSpec16 make_tree16(const std::vector<int8_t>& raw_par) {
    p::PolyTreeSpec16 ts{};
    p::rebuild_poly_tree16_dfs(raw_par.data(), int(raw_par.size()), &ts);
    return ts;
}

md::MetalHwTopo make_topo(bool is_a10, bool is_a11, int gen, int cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = is_a10;
    t.is_apple11 = is_a11;
    t.gpu_gen = gen;
    t.gpu_cores = cores;
    t.host_ram_bytes = ram_gib << 30;
    return t;
}

bool check_head_done_clean(const Buffer& buf, int n_slots, uint32_t stride, uint32_t canary, const char* tag) {
    const auto v = buf.read<uint32_t>(size_t(n_slots) * size_t(stride));
    for (int i = 0; i < n_slots; ++i) {
        const size_t base = size_t(i) * size_t(stride);
        if (v[base] != 0u) {
            std::printf("  FAIL %s: head_done[%d * %u] = %u != 0\n", tag, i, stride, v[base]);
            return false;
        }
        for (uint32_t k = 1u; k < stride; ++k) {
            if (v[base + k] != canary) {
                std::printf("  FAIL %s: head_done canary[%d * %u + %u] = 0x%08x != 0x%08x\n",
                            tag, i, stride, k, v[base + k], canary);
                return false;
            }
        }
    }
    return true;
}

void init_head_done(Buffer& buf, int n_slots, uint32_t stride, uint32_t canary) {
    std::vector<uint32_t> init(size_t(n_slots) * size_t(stride), canary);
    for (int i = 0; i < n_slots; ++i) init[size_t(i) * size_t(stride)] = 0u;
    buf.put(init.data(), init.size() * sizeof(uint32_t));
}

// ============================================================================
// 1. Hardware-tier whitelist, P-tile selection, and zero-compile-when-disabled
// ============================================================================
int test_policy_and_zero_compile() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    const bool prev_opt = g::metal::optimize();
    struct Guard {
        bool prev_opt;
        ~Guard() {
            p::metal_gdn_a10_fused_set_override(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_autotune_override_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } guard{prev_opt};

    const md::MetalHwTopo pro_64g    = make_topo(true,  false, 17, 20,  64);
    const md::MetalHwTopo ultra_256g = make_topo(true,  false, 17, 64, 256);
    const md::MetalHwTopo m5_16g     = make_topo(true,  false, 17,  8,  16);
    const md::MetalHwTopo max_64g    = make_topo(true,  false, 17, 32,  64);
    const md::MetalHwTopo m4_16g     = make_topo(false, false, 16, 10,  16);
    const md::MetalHwTopo m3_24g     = make_topo(false, false, 15, 10,  24);
    const md::MetalHwTopo a11_256g   = make_topo(true,  true,  18, 64, 256);

    // P-tile selectors: exact hardware-measured table
    expect(md::gdn_a10_fused_solo_select_p(pro_64g) == 4, "Pro solo P must be 4");
    expect(md::gdn_a10_fused_solo_select_p(ultra_256g) == 8, "Ultra solo P must be 8");
    expect(md::gdn_a10_fused_seqs_select_p(2, pro_64g) == 1, "Pro seqs C=2 P must be 1");
    expect(md::gdn_a10_fused_seqs_select_p(4, pro_64g) == 1, "Pro seqs C=4 P must be 1");
    expect(md::gdn_a10_fused_seqs_select_p(16, pro_64g) == 1, "Pro seqs C=16 P must be 1");
    expect(md::gdn_a10_fused_seqs_select_p(2, ultra_256g) == 4, "Ultra seqs C=2 P must be 4");
    expect(md::gdn_a10_fused_seqs_select_p(4, ultra_256g) == 4, "Ultra seqs C=4 P must be 4");
    expect(md::gdn_a10_fused_seqs_select_p(8, ultra_256g) == 4, "Ultra seqs C=8 P must be 4");
    expect(md::gdn_a10_fused_seqs_select_p(9, ultra_256g) == 1, "Ultra seqs C=9 P must be 1");
    expect(md::gdn_a10_fused_seqs_select_p(16, ultra_256g) == 1, "Ultra seqs C=16 P must be 1");

    // Non-whitelisted tiers and disabled modes must stay OFF with ZERO pipeline compilation!
    p::metal_gdn_a10_fused_set_override(-1);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    g::metal::set_optimize(true);

    for (const md::MetalHwTopo& t : {m5_16g, max_64g, m4_16g, m3_24g, a11_256g}) {
        md::set_hw_topo_override_for_test(&t);
        expect(!md::gdn_a10_fused_policy_enabled(), "non-whitelisted tier policy must be false");
        expect(!p::metal_gdn_a10_fused_enabled(false), "non-whitelisted tier must be disabled");
        p::warm_gdn_a10_fused_pipelines(false);
        p::warm_gdn_a10_fused_pipelines(true);
    }

    // Verified tiers with AUTOTUNE=0, FORCE_M3=1, optimize=false, or override=0 must compile 0 PSOs.
    for (const md::MetalHwTopo& t : {pro_64g, ultra_256g}) {
        md::set_hw_topo_override_for_test(&t);
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_gdn_a10_fused_enabled(false), "AUTOTUNE=0 must disable fused");
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(1);
        expect(!p::metal_gdn_a10_fused_enabled(false), "FORCE_M3=1 must disable fused");
        md::set_metal_force_m3_override_for_test(0);
        g::metal::set_optimize(false);
        expect(!p::metal_gdn_a10_fused_enabled(false), "optimize=false must disable fused");
        g::metal::set_optimize(true);
        p::metal_gdn_a10_fused_set_override(0);
        expect(!p::metal_gdn_a10_fused_enabled(false), "override=0 must disable fused");
        p::metal_gdn_a10_fused_set_override(-1);
    }

    expect(!md::gdn_a10_fused_ready_probed_for_test(false), "disabled gates must compile 0 FP32 fused PSOs");
    expect(!md::gdn_a10_fused_ready_probed_for_test(true), "disabled gates must compile 0 BF16 fused PSOs");

    if (bad == 0) {
        std::printf("[PASS] Policy whitelist, P-tile selectors, and 0-compile-when-disabled\n");
    }
    return bad;
}

// ============================================================================
// 2. Compile check for all 8 fused pipelines (FP32 + BF16)
// ============================================================================
int test_compile_all_pipelines(bool bf16_hw) {
    int bad = 0;
    const auto& src_f32 = md::gdn_a10_fused_source();
    static constexpr const char* kF32Names[4] = {
        "poly_a10_gdn_fused_conv_adjoint_solo_p4",
        "poly_a10_gdn_fused_conv_adjoint_solo_p8",
        "poly_a10_gdn_fused_conv_adjoint_seqs_p4",
        "poly_a10_gdn_fused_conv_adjoint_seqs_p1",
    };
    for (const char* fn : kF32Names) {
        std::string err;
        auto* pso = g::metal::pipeline("poly_gdn_a10_fused", src_f32.c_str(), fn, err, /*fast_math=*/true);
        if (!pso || g::metal::max_threads(pso) < 128u) {
            std::printf("FAIL compile FP32 %s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bf16_hw) {
        const auto& src_bf16 = md::gdn_a10_fused_bf16_source();
        static constexpr const char* kBf16Names[4] = {
            "poly_a10_gdn_fused_conv_adjoint_solo_p4_bf16",
            "poly_a10_gdn_fused_conv_adjoint_solo_p8_bf16",
            "poly_a10_gdn_fused_conv_adjoint_seqs_p4_bf16",
            "poly_a10_gdn_fused_conv_adjoint_seqs_p1_bf16",
        };
        for (const char* fn : kBf16Names) {
            std::string err;
            auto* pso = g::metal::pipeline("poly_gdn_a10_fused_bf16", src_bf16.c_str(), fn, err, /*fast_math=*/true);
            if (!pso || g::metal::max_threads(pso) < 128u) {
                std::printf("FAIL compile BF16 %s: %s\n", fn, err.c_str());
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("[PASS] Compile check: %d/%d fused Metal pipelines (fast_math=true, max_threads>=128)\n",
                    bf16_hw ? 8 : 4, bf16_hw ? 8 : 4);
    }
    return bad;
}

// ============================================================================
// 3. Solo parity (R in {1, 4, 6, 8}, linear & Tree16, P=4/8, FP32/BF16,
//    poisoned buffers, 3x back-to-back & 3x Metal ICB replay)
// ============================================================================
int test_solo_parity_and_icb(g::Stream s, std::mt19937& rng, bool bf16_hw) {
    int bad = 0;
    constexpr int vh = 32;
    constexpr int kh = 16;
    constexpr int conv_dim = (2 * kh + vh) * kDim;
    constexpr int d_inner = vh * kDim;
    constexpr int qg_cols = conv_dim + d_inner;

    struct SoloCase {
        const char* name;
        int rows;
        bool has_tree;
        p::PolyTreeSpec16 tree;
    };
    const std::vector<SoloCase> cases = {
        {"solo_lin_r1",      1, false, {}},
        {"solo_lin_r4",      4, false, {}},
        {"solo_lin_r6",      6, false, {}},
        {"solo_lin_r8",      8, false, {}},
        {"solo_tree_r4",     4, true,  make_tree16({-1, 0, 1, 0})},
        {"solo_tree_r6",     6, true,  make_tree16({-1, 0, 1, 2, 0, 1})},
        {"solo_tree2b_r8",   8, true,  make_tree16({-1, 0, 1, 2, 0, 4, 1, 6})},
        {"solo_trunc_r8_n5", 8, true,  make_tree16({-1, 0, 1, 0, 3})},
    };

    double worst_xh = 0.0, worst_g = 0.0, worst_qkv = 0.0, worst_ab = 0.0;
    int checks = 0;

    for (const SoloCase& sc : cases) {
        const int rows = sc.rows;
        const int n_valid = sc.has_tree ? std::min(rows, int(sc.tree.n)) : rows;
        const size_t qkv_el = size_t(rows) * size_t(conv_dim);
        const size_t ab_el = size_t(rows) * size_t(vh);
        const size_t out_el = size_t(rows) * size_t(d_inner);
        const size_t qkv_valid = size_t(n_valid) * size_t(conv_dim);
        const size_t ab_valid = size_t(n_valid) * size_t(vh);

        const auto qg = rand_vec(size_t(rows) * size_t(qg_cols), rng, -0.6f, 0.6f);
        const auto ba = rand_vec(size_t(rows) * size_t(2 * vh), rng, -0.5f, 0.5f);
        const auto cw = rand_vec(size_t(conv_dim) * 4u, rng, -0.35f, 0.35f);
        const auto past = rand_vec(size_t(conv_dim) * 3u, rng, -0.4f, 0.4f);
        const auto dt = rand_vec(size_t(vh), rng, -0.3f, 0.3f);
        const auto av = rand_vec(size_t(vh), rng, -0.5f, -0.05f);
        const auto onorm = rand_vec(size_t(kDim), rng, 0.5f, 1.5f);
        const auto st_f32 = rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f);
        const auto st_bf16 = pack_bf16(st_f32);

        Buffer d_qg(qg), d_ba(ba), d_cw(cw), d_past(past), d_dt(dt), d_av(av), d_on(onorm);
        Buffer d_st_f32(st_f32);
        Buffer d_st_bf16(st_bf16.size() * sizeof(uint16_t));
        d_st_bf16.put(st_bf16.data(), st_bf16.size() * sizeof(uint16_t));
        Buffer d_tree(sizeof(p::PolyTreeSpec16));
        if (sc.has_tree) d_tree.put(&sc.tree, sizeof(p::PolyTreeSpec16));
        const p::PolyTreeSpec16* tree_p = sc.has_tree ? d_tree.as<p::PolyTreeSpec16>() : nullptr;

        Buffer r_raw(qkv_el * 4u), r_qkv(qkv_el * 4u), r_al(ab_el * 4u), r_be(ab_el * 4u);
        Buffer r_g(out_el * 4u), r_xh(out_el * 2u), r_hd(size_t(vh) * 4u);
        Buffer f_raw(qkv_el * 4u), f_qkv(qkv_el * 4u), f_al(ab_el * 4u), f_be(ab_el * 4u);
        Buffer f_g(out_el * 4u), f_xh(out_el * 2u);
        Buffer f_hd1(size_t(vh) * 4u), f_hd32(size_t(vh) * size_t(kPadStride) * 4u);

        const std::vector<bool> bf16_modes = bf16_hw ? std::vector<bool>{false, true} : std::vector<bool>{false};
        for (bool state_bf16 : bf16_modes) {
            const float* st_ptr = state_bf16 ? reinterpret_cast<const float*>(d_st_bf16.ptr) : d_st_f32.as();

            // 2-dispatch reference (explicitly disable fused & nax_f32)
            p::metal_gdn_a10_fused_set_override(0);
            p::metal_gdn_a10_nax_f32_set_override(0);
            init_head_done(r_hd, vh, 1u, 0u);
            poison_f32_buf(r_raw, qkv_el);
            poison_f32_buf(r_qkv, qkv_el);
            poison_f32_buf(r_al, ab_el);
            poison_f32_buf(r_be, ab_el);
            poison_f32_buf(r_g, out_el);
            poison_f16_buf(r_xh, out_el);
            const bool ref_ok = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                r_raw.as(), r_qkv.as(), r_al.as(), r_be.as(),
                d_dt.as(), d_av.as(), st_ptr, d_on.as(),
                r_g.as(), r_xh.ptr, r_hd.as<uint32_t>(), tree_p,
                kDim, vh, kh, rows, kEps, s, 1u, state_bf16);
            ck(g::stream_synchronize(s), "solo ref sync");
            p::metal_gdn_a10_fused_set_override(-1);
            p::metal_gdn_a10_nax_f32_set_override(-1);
            if (!ref_ok) {
                std::printf("FAIL solo ref (%s bf16=%d) returned false\n", sc.name, int(state_bf16));
                ++bad;
                continue;
            }
            const auto ref_raw = r_raw.read(qkv_el);
            const auto ref_qkv = r_qkv.read(qkv_el);
            const auto ref_al = r_al.read(ab_el);
            const auto ref_be = r_be.read(ab_el);
            const auto ref_g = r_g.read(out_el);
            const auto ref_xh = r_xh.read<uint16_t>(out_el);

            for (int pt : {4, 8}) {
                for (uint32_t hd_stride : {1u, kPadStride}) {
                    Buffer& hd_buf = (hd_stride == 1u) ? f_hd1 : f_hd32;
                    init_head_done(hd_buf, vh, hd_stride, hd_stride == 1u ? 0u : kCanary);

                    std::vector<uint16_t> first_xh;
                    // 3 back-to-back dispatches without host clearing head_done
                    for (int rep = 0; rep < 3; ++rep) {
                        poison_f32_buf(f_raw, qkv_el);
                        poison_f32_buf(f_qkv, qkv_el);
                        poison_f32_buf(f_al, ab_el);
                        poison_f32_buf(f_be, ab_el);
                        poison_f32_buf(f_g, out_el);
                        poison_f16_buf(f_xh, out_el);
                        const bool ok = md::gdn_a10_fused_solo_raw(
                            pt, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                            f_raw.as(), f_qkv.as(), f_al.as(), f_be.as(),
                            d_dt.as(), d_av.as(), st_ptr, d_on.as(),
                            f_g.as(), f_xh.ptr, hd_buf.as<uint32_t>(), tree_p,
                            kDim, vh, kh, rows, kEps, s, hd_stride, state_bf16);
                        ck(g::stream_synchronize(s), "solo fused sync");
                        if (!ok) {
                            std::printf("FAIL solo fused (%s P=%d bf16=%d st=%u rep=%d) returned false\n",
                                        sc.name, pt, int(state_bf16), hd_stride, rep);
                            ++bad;
                            break;
                        }
                        if (!check_head_done_clean(hd_buf, vh, hd_stride, hd_stride == 1u ? 0u : kCanary, sc.name)) {
                            ++bad;
                            break;
                        }
                        const auto got_xh = f_xh.read<uint16_t>(out_el);
                        if (rep == 0) {
                            first_xh = got_xh;
                            const auto got_raw = f_raw.read(qkv_el);
                            const auto got_qkv = f_qkv.read(qkv_el);
                            const auto got_al = f_al.read(ab_el);
                            const auto got_be = f_be.read(ab_el);
                            const auto got_g = f_g.read(out_el);

                            const double e_raw = max_abs_f32(got_raw, ref_raw, qkv_valid);
                            const double e_qkv = max_abs_f32(got_qkv, ref_qkv, qkv_valid);
                            const double e_al = max_abs_f32(got_al, ref_al, ab_valid);
                            const double e_be = max_abs_f32(got_be, ref_be, ab_valid);
                            const double e_g = max_abs_f32(got_g, ref_g, out_el);
                            const double e_xh = max_abs_f16(got_xh, ref_xh, out_el);

                            bool pad0_ok = true;
                            for (size_t i = qkv_valid; i < qkv_el; ++i) {
                                if (got_raw[i] != 0.0f || got_qkv[i] != 0.0f) { pad0_ok = false; break; }
                            }
                            for (size_t i = ab_valid; i < ab_el; ++i) {
                                if (got_al[i] != 0.0f || got_be[i] != 0.0f) { pad0_ok = false; break; }
                            }
                            for (size_t i = size_t(n_valid) * size_t(d_inner); i < out_el; ++i) {
                                if (got_g[i] != 0.0f || got_xh[i] != 0u) { pad0_ok = false; break; }
                            }

                            worst_xh = std::max(worst_xh, e_xh);
                            worst_g = std::max(worst_g, e_g);
                            worst_qkv = std::max(worst_qkv, std::max(e_raw, e_qkv));
                            worst_ab = std::max(worst_ab, std::max(e_al, e_be));

                            if (e_xh > kTolOutXh || e_g > kTolGatedIo || e_raw > kTolCommitBuf ||
                                e_qkv > kTolCommitBuf || e_al > kTolCommitBuf || e_be > kTolCommitBuf || !pad0_ok) {
                                std::printf("FAIL solo parity (%s P=%d bf16=%d st=%u): xh=%.3e g=%.3e raw=%.3e "
                                            "qkv=%.3e al=%.3e be=%.3e pad0=%d\n",
                                            sc.name, pt, int(state_bf16), hd_stride,
                                            e_xh, e_g, e_raw, e_qkv, e_al, e_be, int(pad0_ok));
                                ++bad;
                            }
                        } else if (got_xh != first_xh) {
                            std::printf("FAIL solo repeat (%s P=%d bf16=%d st=%u rep=%d): non-deterministic\n",
                                        sc.name, pt, int(state_bf16), hd_stride, rep);
                            ++bad;
                        }
                    }
                    ++checks;
                }
            }

            // Verify read-only state & past untouched
            const auto past_after = d_past.read(past.size());
            if (std::memcmp(past_after.data(), past.data(), past.size() * sizeof(float)) != 0) {
                std::printf("FAIL solo RO (%s): past mutated\n", sc.name);
                ++bad;
            }
            if (state_bf16) {
                const auto st_after = d_st_bf16.read<uint16_t>(st_bf16.size());
                if (std::memcmp(st_after.data(), st_bf16.data(), st_bf16.size() * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL solo RO (%s): BF16 state mutated\n", sc.name);
                    ++bad;
                }
            } else {
                const auto st_after = d_st_f32.read(st_f32.size());
                if (std::memcmp(st_after.data(), st_f32.data(), st_f32.size() * sizeof(float)) != 0) {
                    std::printf("FAIL solo RO (%s): FP32 state mutated\n", sc.name);
                    ++bad;
                }
            }
        }
    }

    // Real Metal 3 ICB capture & 3x replay: record kIcbSlots = 4 (>= 4 threshold in runtime.cpp)
    // consecutive fused dispatches into 4 distinct input/output slots sharing one stride-32 head_done
    // buffer (testing real MTL::IndirectCommandBuffer concurrent-dispatch barrier insertion + dynamic
    // d_tree swap across 3 replays, both P=4/8 and FP32/BF16, without host clearing head_done).
    {
        constexpr int kIcbSlots = 4;
        constexpr int rows = 8;
        const size_t qkv_el = size_t(rows) * size_t(conv_dim);
        const size_t ab_el = size_t(rows) * size_t(vh);
        const size_t out_el = size_t(rows) * size_t(d_inner);

        Buffer d_cw(rand_vec(size_t(conv_dim) * 4u, rng, -0.3f, 0.3f));
        Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
        Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
        Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));

        std::vector<std::unique_ptr<Buffer>> s_qg, s_ba, s_past, s_st_f32, s_st_bf16;
        std::vector<std::unique_ptr<Buffer>> s_raw, s_qkv, s_al, s_be, s_g, s_xh;
        for (int k = 0; k < kIcbSlots; ++k) {
            s_qg.push_back(std::make_unique<Buffer>(rand_vec(size_t(rows) * size_t(qg_cols), rng, -0.5f, 0.5f)));
            s_ba.push_back(std::make_unique<Buffer>(rand_vec(size_t(rows) * size_t(2 * vh), rng, -0.5f, 0.5f)));
            s_past.push_back(std::make_unique<Buffer>(rand_vec(size_t(conv_dim) * 3u, rng, -0.3f, 0.3f)));
            const auto st_f = rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f);
            const auto st_b = pack_bf16(st_f);
            s_st_f32.push_back(std::make_unique<Buffer>(st_f));
            s_st_bf16.push_back(std::make_unique<Buffer>(st_b.size() * 2u));
            s_st_bf16.back()->put(st_b.data(), st_b.size() * 2u);
            s_raw.push_back(std::make_unique<Buffer>(qkv_el * 4u));
            s_qkv.push_back(std::make_unique<Buffer>(qkv_el * 4u));
            s_al.push_back(std::make_unique<Buffer>(ab_el * 4u));
            s_be.push_back(std::make_unique<Buffer>(ab_el * 4u));
            s_g.push_back(std::make_unique<Buffer>(out_el * 4u));
            s_xh.push_back(std::make_unique<Buffer>(out_el * 2u));
        }

        Buffer d_hd(size_t(vh) * size_t(kPadStride) * 4u);
        const p::PolyTreeSpec16 t0 = make_tree16({-1, 0, 1, 2, 0, 4, 1, 6});
        const p::PolyTreeSpec16 t1 = make_tree16({-1, 0, 1, 0, 3, 4, 1, 6});
        const p::PolyTreeSpec16 t2 = make_tree16({-1, 0, 1, 2, 3, 4, 5, 6});
        Buffer d_tree(sizeof(p::PolyTreeSpec16));

        const std::vector<bool> icb_bf16_modes = bf16_hw ? std::vector<bool>{false, true} : std::vector<bool>{false};
        for (bool state_bf16 : icb_bf16_modes) {
            for (int pt : {4, 8}) {
                init_head_done(d_hd, vh, kPadStride, kCanary);
                d_tree.put(&t0, sizeof(p::PolyTreeSpec16));

                g::Graph gr{};
                g::GraphExec ex{};
                ck(g::begin_capture(s), "solo icb begin");
                bool cap_ok = true;
                for (int k = 0; k < kIcbSlots; ++k) {
                    const float* st_p = state_bf16 ? reinterpret_cast<const float*>(s_st_bf16[size_t(k)]->ptr)
                                                   : s_st_f32[size_t(k)]->as();
                    cap_ok = cap_ok && md::gdn_a10_fused_solo_raw(
                        pt, s_qg[size_t(k)]->as(), s_ba[size_t(k)]->as(), d_cw.as(), s_past[size_t(k)]->as(),
                        s_raw[size_t(k)]->as(), s_qkv[size_t(k)]->as(), s_al[size_t(k)]->as(), s_be[size_t(k)]->as(),
                        d_dt.as(), d_av.as(), st_p, d_on.as(),
                        s_g[size_t(k)]->as(), s_xh[size_t(k)]->ptr, d_hd.as<uint32_t>(),
                        d_tree.as<p::PolyTreeSpec16>(),
                        kDim, vh, kh, rows, kEps, s, kPadStride, state_bf16);
                }
                ck(g::end_capture(s, &gr), "solo icb end");
                if (!cap_ok) {
                    std::printf("FAIL solo ICB capture P=%d bf16=%d returned false\n", pt, int(state_bf16));
                    ++bad;
                }
                ck(g::graph_instantiate(&ex, gr), "solo icb instantiate");

                const p::PolyTreeSpec16* reps[3] = {&t0, &t1, &t2};
                for (int rep = 0; rep < 3; ++rep) {
                    d_tree.put(reps[rep], sizeof(p::PolyTreeSpec16));
                    for (int k = 0; k < kIcbSlots; ++k) {
                        poison_f32_buf(*s_raw[size_t(k)], qkv_el);
                        poison_f32_buf(*s_qkv[size_t(k)], qkv_el);
                        poison_f32_buf(*s_al[size_t(k)], ab_el);
                        poison_f32_buf(*s_be[size_t(k)], ab_el);
                        poison_f32_buf(*s_g[size_t(k)], out_el);
                        poison_f16_buf(*s_xh[size_t(k)], out_el);
                    }
                    ck(g::graph_launch(ex, s), "solo icb launch");
                    ck(g::stream_synchronize(s), "solo icb sync");
                    if (!check_head_done_clean(d_hd, vh, kPadStride, kCanary, "solo_icb")) ++bad;

                    std::vector<std::vector<uint16_t>> icb_xh(kIcbSlots);
                    std::vector<std::vector<uint32_t>> icb_g(kIcbSlots), icb_qkv(kIcbSlots);
                    for (int k = 0; k < kIcbSlots; ++k) {
                        icb_xh[size_t(k)] = s_xh[size_t(k)]->read<uint16_t>(out_el);
                        icb_g[size_t(k)] = s_g[size_t(k)]->read<uint32_t>(out_el);
                        icb_qkv[size_t(k)] = s_qkv[size_t(k)]->read<uint32_t>(qkv_el);
                        poison_f32_buf(*s_raw[size_t(k)], qkv_el);
                        poison_f32_buf(*s_qkv[size_t(k)], qkv_el);
                        poison_f32_buf(*s_al[size_t(k)], ab_el);
                        poison_f32_buf(*s_be[size_t(k)], ab_el);
                        poison_f32_buf(*s_g[size_t(k)], out_el);
                        poison_f16_buf(*s_xh[size_t(k)], out_el);
                    }
                    bool eok = true;
                    for (int k = 0; k < kIcbSlots; ++k) {
                        const float* st_p = state_bf16 ? reinterpret_cast<const float*>(s_st_bf16[size_t(k)]->ptr)
                                                       : s_st_f32[size_t(k)]->as();
                        eok = eok && md::gdn_a10_fused_solo_raw(
                            pt, s_qg[size_t(k)]->as(), s_ba[size_t(k)]->as(), d_cw.as(), s_past[size_t(k)]->as(),
                            s_raw[size_t(k)]->as(), s_qkv[size_t(k)]->as(), s_al[size_t(k)]->as(), s_be[size_t(k)]->as(),
                            d_dt.as(), d_av.as(), st_p, d_on.as(),
                            s_g[size_t(k)]->as(), s_xh[size_t(k)]->ptr, d_hd.as<uint32_t>(),
                            d_tree.as<p::PolyTreeSpec16>(),
                            kDim, vh, kh, rows, kEps, s, kPadStride, state_bf16);
                    }
                    ck(g::stream_synchronize(s), "solo eager sync");
                    if (!check_head_done_clean(d_hd, vh, kPadStride, kCanary, "solo_icb_eager")) ++bad;
                    for (int k = 0; k < kIcbSlots; ++k) {
                        if (!eok || icb_xh[size_t(k)] != s_xh[size_t(k)]->read<uint16_t>(out_el) ||
                            icb_g[size_t(k)] != s_g[size_t(k)]->read<uint32_t>(out_el) ||
                            icb_qkv[size_t(k)] != s_qkv[size_t(k)]->read<uint32_t>(qkv_el)) {
                            std::printf("FAIL solo ICB replay P=%d bf16=%d rep=%d slot=%d diverged from eager\n",
                                        pt, int(state_bf16), rep, k);
                            ++bad;
                        }
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Solo fused parity + 3x back-to-back + 4-dispatch real Metal ICB 3x replay (%d configs, "
                    "max_xh=%.3e max_g=%.3e max_qkv=%.3e max_ab=%.3e)\n",
                    checks, worst_xh, worst_g, worst_qkv, worst_ab);
    }
    return bad;
}

// ============================================================================
// 4. Multi-seq parity (C=4 m=6 Tree, C=16 m=4 Linear, heterogeneous {1,3,6,8},
//    PolyTreeSpec16 stride=32, P=1/4, FP32/BF16, poisoned buffers, 3x ICB replay)
// ============================================================================
int test_seqs_parity_and_icb(g::Stream s, std::mt19937& rng, bool bf16_hw) {
    int bad = 0;
    constexpr int vh = 32;
    constexpr int kh = 16;
    constexpr int conv_dim = (2 * kh + vh) * kDim;
    constexpr int d_inner = vh * kDim;
    constexpr int qg_cols = conv_dim + d_inner;

    struct SeqsCase {
        const char* name;
        std::vector<int> seq_rows;
        bool is_tree;
        bool use_spec16;
        uint32_t hd_stride;
        std::vector<std::vector<int8_t>> raw_pars;
        std::vector<int> tree_slots;
    };

    std::vector<int> lin16_rows(16, 4);
    const std::vector<SeqsCase> cases = {
        {
            "seqs_c4_m6_tree",
            {6, 6, 6, 6}, true, false, 1u,
            {
                {-1, 0, 1, 2, 0, 1},
                {-1, 0, 1, 0, 3, 1},
                {-1, 0, 0, 1, 2, 3},
                {-1, 0, 1, 2, 3, 4},
            },
            {3, 1, 5, 2},
        },
        {
            "seqs_c16_m4_lin",
            lin16_rows, false, false, 1u, {}, {},
        },
        {
            "seqs_het_1368_lin",
            {1, 3, 6, 8}, false, false, 1u, {}, {},
        },
        {
            "seqs_het_1368_tree_trunc",
            {1, 3, 6, 8}, true, false, 1u,
            {
                {-1},
                {-1, 0, 0},
                {-1, 0, 1, 2, 0, 1},
                {-1, 0, 1, 0, 3},  // truncated n=5 < srows=8!
            },
            {0, 2, 1, 3},
        },
        {
            "seqs_c4_m6_spec16_st32",
            {6, 6, 6, 6}, true, true, kPadStride,
            {
                {-1, 0, 1, 2, 0, 1},
                {-1, 0, 1, 0, 3, 1},
                {-1, 0, 0, 1, 2, 3},
                {-1, 0, 1, 2, 3, 4},
            },
            {2, 0, 3, 1},
        },
    };

    double worst_xh = 0.0, worst_g = 0.0, worst_qkv = 0.0, worst_ab = 0.0;
    int checks = 0;

    for (const SeqsCase& sc : cases) {
        const int n_seqs = int(sc.seq_rows.size());
        int total_rows = 0;
        std::vector<int> firsts(size_t(n_seqs), 0);
        for (int si = 0; si < n_seqs; ++si) {
            firsts[size_t(si)] = total_rows;
            total_rows += sc.seq_rows[size_t(si)];
        }
        const size_t qkv_el = size_t(total_rows) * size_t(conv_dim);
        const size_t ab_el = size_t(total_rows) * size_t(vh);
        const size_t out_el = size_t(total_rows) * size_t(d_inner);

        Buffer d_qg(rand_vec(size_t(total_rows) * size_t(qg_cols), rng, -0.5f, 0.5f));
        Buffer d_ba(rand_vec(size_t(total_rows) * size_t(2 * vh), rng, -0.5f, 0.5f));
        Buffer d_cw(rand_vec(size_t(conv_dim) * 4u, rng, -0.35f, 0.35f));
        Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
        Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
        Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));

        std::vector<std::vector<float>> past_h(static_cast<size_t>(n_seqs)), st_f32_h(static_cast<size_t>(n_seqs));
        std::vector<std::vector<uint16_t>> st_bf16_h(static_cast<size_t>(n_seqs));
        std::vector<std::unique_ptr<Buffer>> d_past, d_st_f32, d_st_bf16;
        p::Q4GdnRoSeqs segs_f32{}, segs_bf16{};
        segs_f32.n = segs_bf16.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            past_h[size_t(si)] = rand_vec(size_t(conv_dim) * 3u, rng, -0.4f, 0.4f);
            st_f32_h[size_t(si)] = rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f);
            st_bf16_h[size_t(si)] = pack_bf16(st_f32_h[size_t(si)]);
            d_past.push_back(std::make_unique<Buffer>(past_h[size_t(si)]));
            d_st_f32.push_back(std::make_unique<Buffer>(st_f32_h[size_t(si)]));
            d_st_bf16.push_back(std::make_unique<Buffer>(st_bf16_h[size_t(si)].size() * 2u));
            d_st_bf16.back()->put(st_bf16_h[size_t(si)].data(), st_bf16_h[size_t(si)].size() * 2u);
            segs_f32.first[si] = segs_bf16.first[si] = firsts[size_t(si)];
            segs_f32.rows[si] = segs_bf16.rows[si] = sc.seq_rows[size_t(si)];
            segs_f32.past[si] = segs_bf16.past[si] = d_past.back()->as();
            segs_f32.state[si] = d_st_f32.back()->as();
            segs_bf16.state[si] = d_st_bf16.back()->as<float>();
        }

        constexpr int kSlots = 6;
        std::unique_ptr<Buffer> d_trees8, d_trees16;
        int tidx[p::Q4GdnRoSeqs::kMaxSeqs]{};
        if (sc.is_tree) {
            std::vector<p::PolyTreeSpec> h8(kSlots);
            std::vector<p::PolyTreeSpec16> h16(kSlots);
            for (int k = 0; k < kSlots; ++k) {
                p::fill_linear_poly_tree(h8[size_t(k)], 1);
                p::fill_linear_poly_tree16(&h16[size_t(k)], 1);
            }
            for (int si = 0; si < n_seqs; ++si) {
                const int sl = sc.tree_slots[size_t(si)];
                tidx[si] = sl;
                h8[size_t(sl)] = make_tree8(sc.raw_pars[size_t(si)]);
                h16[size_t(sl)] = make_tree16(sc.raw_pars[size_t(si)]);
            }
            d_trees8 = std::make_unique<Buffer>(size_t(kSlots) * sizeof(p::PolyTreeSpec));
            d_trees8->put(h8.data(), size_t(kSlots) * sizeof(p::PolyTreeSpec));
            d_trees16 = std::make_unique<Buffer>(size_t(kSlots) * sizeof(p::PolyTreeSpec16));
            d_trees16->put(h16.data(), size_t(kSlots) * sizeof(p::PolyTreeSpec16));
        }

        Buffer r_raw(qkv_el * 4u), r_qkv(qkv_el * 4u), r_al(ab_el * 4u), r_be(ab_el * 4u);
        Buffer r_g(out_el * 4u), r_xh(out_el * 2u), r_hd(size_t(n_seqs) * size_t(vh) * 4u);
        Buffer f_raw(qkv_el * 4u), f_qkv(qkv_el * 4u), f_al(ab_el * 4u), f_be(ab_el * 4u);
        Buffer f_g(out_el * 4u), f_xh(out_el * 2u);
        Buffer f_hd(size_t(n_seqs) * size_t(vh) * size_t(sc.hd_stride) * 4u);

        const std::vector<bool> bf16_modes = bf16_hw ? std::vector<bool>{false, true} : std::vector<bool>{false};
        for (bool state_bf16 : bf16_modes) {
            const p::Q4GdnRoSeqs& segs = state_bf16 ? segs_bf16 : segs_f32;

            // 2-dispatch reference via gdn_a10_adjoint_seqs_raw(P=16)
            init_head_done(r_hd, n_seqs * vh, 1u, 0u);
            poison_f32_buf(r_raw, qkv_el);
            poison_f32_buf(r_qkv, qkv_el);
            poison_f32_buf(r_al, ab_el);
            poison_f32_buf(r_be, ab_el);
            poison_f32_buf(r_g, out_el);
            poison_f16_buf(r_xh, out_el);
            const bool ref_ok = md::gdn_a10_adjoint_seqs_raw(
                16, state_bf16, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                r_raw.as(), r_qkv.as(), r_al.as(), r_be.as(),
                d_dt.as(), d_av.as(), d_on.as(), r_g.as(), r_xh.ptr, r_hd.as<uint32_t>(),
                sc.is_tree ? d_trees8->as<p::PolyTreeSpec>() : nullptr,
                sc.is_tree ? tidx : nullptr,
                kDim, vh, kh, total_rows, kEps, s);
            ck(g::stream_synchronize(s), "seqs ref sync");
            if (!ref_ok) {
                std::printf("FAIL seqs ref (%s bf16=%d) returned false\n", sc.name, int(state_bf16));
                ++bad;
                continue;
            }
            const auto ref_raw = r_raw.read(qkv_el);
            const auto ref_qkv = r_qkv.read(qkv_el);
            const auto ref_al = r_al.read(ab_el);
            const auto ref_be = r_be.read(ab_el);
            const auto ref_g = r_g.read(out_el);
            const auto ref_xh = r_xh.read<uint16_t>(out_el);

            const void* fused_trees = sc.is_tree
                                          ? (sc.use_spec16 ? d_trees16->ptr : d_trees8->ptr)
                                          : nullptr;

            for (int pt : {1, 4}) {
                if (pt == 1) {
                    std::vector<uint32_t> phd(size_t(n_seqs) * size_t(vh) * size_t(sc.hd_stride), kPoisonHd);
                    f_hd.put(phd.data(), phd.size() * sizeof(uint32_t));
                } else {
                    init_head_done(f_hd, n_seqs * vh, sc.hd_stride, sc.hd_stride == 1u ? 0u : kCanary);
                }

                std::vector<uint16_t> first_xh;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_f32_buf(f_raw, qkv_el);
                    poison_f32_buf(f_qkv, qkv_el);
                    poison_f32_buf(f_al, ab_el);
                    poison_f32_buf(f_be, ab_el);
                    poison_f32_buf(f_g, out_el);
                    poison_f16_buf(f_xh, out_el);
                    const bool ok = md::gdn_a10_fused_seqs_raw(
                        pt, state_bf16, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                        f_raw.as(), f_qkv.as(), f_al.as(), f_be.as(),
                        d_dt.as(), d_av.as(), d_on.as(),
                        f_g.as(), f_xh.ptr, f_hd.as<uint32_t>(), sc.hd_stride,
                        fused_trees, sc.use_spec16, sc.is_tree ? tidx : nullptr,
                        kDim, vh, kh, total_rows, kEps, s);
                    ck(g::stream_synchronize(s), "seqs fused sync");
                    if (!ok) {
                        std::printf("FAIL seqs fused (%s P=%d bf16=%d rep=%d) returned false\n",
                                    sc.name, pt, int(state_bf16), rep);
                        ++bad;
                        break;
                    }
                    const auto got_xh = f_xh.read<uint16_t>(out_el);
                    if (pt == 1) {
                        // P=1 must leave BOTH gated_io and head_done poison 100% untouched!
                        const auto got_g = f_g.read(out_el);
                        const auto got_hd = f_hd.read<uint32_t>(size_t(n_seqs) * size_t(vh) * size_t(sc.hd_stride));
                        bool untouched = true;
                        for (float v : got_g) if (v != kPoisonF32) { untouched = false; break; }
                        for (uint32_t v : got_hd) if (v != kPoisonHd) { untouched = false; break; }
                        if (!untouched) {
                            std::printf("FAIL seqs P=1 (%s bf16=%d rep=%d): touched gated_io or head_done\n",
                                        sc.name, int(state_bf16), rep);
                            ++bad;
                            break;
                        }
                    } else if (!check_head_done_clean(f_hd, n_seqs * vh, sc.hd_stride,
                                                      sc.hd_stride == 1u ? 0u : kCanary, sc.name)) {
                        ++bad;
                        break;
                    }
                    if (rep == 0) {
                        first_xh = got_xh;
                        const auto got_raw = f_raw.read(qkv_el);
                        const auto got_qkv = f_qkv.read(qkv_el);
                        const auto got_al = f_al.read(ab_el);
                        const auto got_be = f_be.read(ab_el);
                        const double e_raw = max_abs_f32(got_raw, ref_raw, qkv_el);
                        const double e_qkv = max_abs_f32(got_qkv, ref_qkv, qkv_el);
                        const double e_al = max_abs_f32(got_al, ref_al, ab_el);
                        const double e_be = max_abs_f32(got_be, ref_be, ab_el);
                        const double e_xh = max_abs_f16(got_xh, ref_xh, out_el);
                        double e_g = 0.0;
                        if (pt != 1) {
                            e_g = max_abs_f32(f_g.read(out_el), ref_g, out_el);
                            worst_g = std::max(worst_g, e_g);
                        }
                        worst_xh = std::max(worst_xh, e_xh);
                        worst_qkv = std::max(worst_qkv, std::max(e_raw, e_qkv));
                        worst_ab = std::max(worst_ab, std::max(e_al, e_be));
                        if (e_xh > kTolOutXh || e_g > kTolGatedIo || e_raw > kTolCommitBuf ||
                            e_qkv > kTolCommitBuf || e_al > kTolCommitBuf || e_be > kTolCommitBuf) {
                            std::printf("FAIL seqs parity (%s P=%d bf16=%d): xh=%.3e g=%.3e raw=%.3e "
                                        "qkv=%.3e al=%.3e be=%.3e\n",
                                        sc.name, pt, int(state_bf16), e_xh, e_g, e_raw, e_qkv, e_al, e_be);
                            ++bad;
                        }
                    } else if (got_xh != first_xh) {
                        std::printf("FAIL seqs repeat (%s P=%d bf16=%d rep=%d): non-deterministic\n",
                                    sc.name, pt, int(state_bf16), rep);
                        ++bad;
                    }
                }
                ++checks;
            }

            // Verify read-only state & past untouched across all sequences
            for (int si = 0; si < n_seqs; ++si) {
                const auto pa = d_past[size_t(si)]->read(past_h[size_t(si)].size());
                if (std::memcmp(pa.data(), past_h[size_t(si)].data(), past_h[size_t(si)].size() * 4u) != 0) {
                    std::printf("FAIL seqs RO (%s): seq %d past mutated\n", sc.name, si);
                    ++bad;
                }
                if (state_bf16) {
                    const auto sa = d_st_bf16[size_t(si)]->read<uint16_t>(st_bf16_h[size_t(si)].size());
                    if (std::memcmp(sa.data(), st_bf16_h[size_t(si)].data(), st_bf16_h[size_t(si)].size() * 2u) != 0) {
                        std::printf("FAIL seqs RO (%s): seq %d BF16 state mutated\n", sc.name, si);
                        ++bad;
                    }
                } else {
                    const auto sa = d_st_f32[size_t(si)]->read(st_f32_h[size_t(si)].size());
                    if (std::memcmp(sa.data(), st_f32_h[size_t(si)].data(), st_f32_h[size_t(si)].size() * 4u) != 0) {
                        std::printf("FAIL seqs RO (%s): seq %d FP32 state mutated\n", sc.name, si);
                        ++bad;
                    }
                }
            }
        }
    }

    // Real Metal 3 ICB capture & 3x replay for multi-seq: record kIcbSlots = 4 (>= 4 threshold in runtime.cpp)
    // consecutive fused dispatches into 4 distinct input/output slots (P=4 Tree C=4 m=6 sharing one stride-32
    // head_done buffer with dynamic d_trs swap across 3 replays, and P=1 Linear C=16 m=4; FP32 & BF16).
    {
        constexpr int kIcbSlots = 4;
        const std::vector<bool> icb_bf16_modes = bf16_hw ? std::vector<bool>{false, true} : std::vector<bool>{false};
        for (int pt : {1, 4}) {
            const int n_seqs = (pt == 1) ? 16 : 4;
            const int srows = (pt == 1) ? 4 : 6;
            const int total_rows = n_seqs * srows;
            const size_t qkv_el = size_t(total_rows) * size_t(conv_dim);
            const size_t ab_el = size_t(total_rows) * size_t(vh);
            const size_t out_el = size_t(total_rows) * size_t(d_inner);

            Buffer d_cw(rand_vec(size_t(conv_dim) * 4u, rng, -0.35f, 0.35f));
            Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
            Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
            Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));
            std::vector<std::unique_ptr<Buffer>> d_past, d_st_f32, d_st_bf16;
            p::Q4GdnRoSeqs segs_f32{}, segs_bf16{};
            segs_f32.n = segs_bf16.n = n_seqs;
            for (int si = 0; si < n_seqs; ++si) {
                d_past.push_back(std::make_unique<Buffer>(rand_vec(size_t(conv_dim) * 3u, rng, -0.3f, 0.3f)));
                const auto sf = rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f);
                const auto sb = pack_bf16(sf);
                d_st_f32.push_back(std::make_unique<Buffer>(sf));
                d_st_bf16.push_back(std::make_unique<Buffer>(sb.size() * 2u));
                d_st_bf16.back()->put(sb.data(), sb.size() * 2u);
                segs_f32.first[si] = segs_bf16.first[si] = si * srows;
                segs_f32.rows[si] = segs_bf16.rows[si] = srows;
                segs_f32.past[si] = segs_bf16.past[si] = d_past.back()->as();
                segs_f32.state[si] = d_st_f32.back()->as();
                segs_bf16.state[si] = d_st_bf16.back()->as<float>();
            }

            std::vector<std::unique_ptr<Buffer>> s_qg, s_ba, s_raw, s_qkv, s_al, s_be, s_g, s_xh;
            for (int k = 0; k < kIcbSlots; ++k) {
                s_qg.push_back(std::make_unique<Buffer>(rand_vec(size_t(total_rows) * size_t(qg_cols), rng, -0.5f, 0.5f)));
                s_ba.push_back(std::make_unique<Buffer>(rand_vec(size_t(total_rows) * size_t(2 * vh), rng, -0.5f, 0.5f)));
                s_raw.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                s_qkv.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                s_al.push_back(std::make_unique<Buffer>(ab_el * 4u));
                s_be.push_back(std::make_unique<Buffer>(ab_el * 4u));
                s_g.push_back(std::make_unique<Buffer>(out_el * 4u));
                s_xh.push_back(std::make_unique<Buffer>(out_el * 2u));
            }

            std::vector<p::PolyTreeSpec> h_rep[3];
            for (int r = 0; r < 3; ++r) {
                h_rep[r].resize(size_t(n_seqs));
                for (int si = 0; si < n_seqs; ++si) {
                    if (pt == 4) {
                        const int pat = (r + si) % 3;
                        h_rep[r][size_t(si)] = (pat == 0) ? make_tree8({-1, 0, 1, 2, 0, 1})
                                             : (pat == 1) ? make_tree8({-1, 0, 1, 0, 3, 1})
                                                          : make_tree8({-1, 0, 1, 2, 3, 4});
                    } else {
                        h_rep[r][size_t(si)] = make_tree8({-1, 0, 1, 2});
                    }
                }
            }
            Buffer d_trs(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
            Buffer d_hd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride) * 4u);

            for (bool state_bf16 : icb_bf16_modes) {
                const p::Q4GdnRoSeqs& segs = state_bf16 ? segs_bf16 : segs_f32;
                d_trs.put(h_rep[0].data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));
                init_head_done(d_hd, n_seqs * vh, kPadStride, kCanary);

                g::Graph gr{};
                g::GraphExec ex{};
                ck(g::begin_capture(s), "seqs icb begin");
                bool cap_ok = true;
                for (int k = 0; k < kIcbSlots; ++k) {
                    cap_ok = cap_ok && md::gdn_a10_fused_seqs_raw(
                        pt, state_bf16, s_qg[size_t(k)]->as(), s_ba[size_t(k)]->as(), d_cw.as(), segs,
                        s_raw[size_t(k)]->as(), s_qkv[size_t(k)]->as(), s_al[size_t(k)]->as(), s_be[size_t(k)]->as(),
                        d_dt.as(), d_av.as(), d_on.as(),
                        pt == 1 ? nullptr : s_g[size_t(k)]->as(), s_xh[size_t(k)]->ptr,
                        pt == 1 ? nullptr : d_hd.as<uint32_t>(), pt == 1 ? 1u : kPadStride,
                        pt == 4 ? d_trs.ptr : nullptr, false, nullptr,
                        kDim, vh, kh, total_rows, kEps, s);
                }
                ck(g::end_capture(s, &gr), "seqs icb end");
                if (!cap_ok) {
                    std::printf("FAIL seqs ICB capture P=%d bf16=%d returned false\n", pt, int(state_bf16));
                    ++bad;
                }
                ck(g::graph_instantiate(&ex, gr), "seqs icb instantiate");

                for (int rep = 0; rep < 3; ++rep) {
                    if (pt == 4) d_trs.put(h_rep[rep].data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));
                    for (int k = 0; k < kIcbSlots; ++k) {
                        poison_f32_buf(*s_raw[size_t(k)], qkv_el);
                        poison_f32_buf(*s_qkv[size_t(k)], qkv_el);
                        poison_f32_buf(*s_al[size_t(k)], ab_el);
                        poison_f32_buf(*s_be[size_t(k)], ab_el);
                        poison_f32_buf(*s_g[size_t(k)], out_el);
                        poison_f16_buf(*s_xh[size_t(k)], out_el);
                    }
                    ck(g::graph_launch(ex, s), "seqs icb launch");
                    ck(g::stream_synchronize(s), "seqs icb sync");
                    if (pt == 4 && !check_head_done_clean(d_hd, n_seqs * vh, kPadStride, kCanary, "seqs_icb_p4")) ++bad;

                    std::vector<std::vector<uint16_t>> icb_xh(kIcbSlots);
                    std::vector<std::vector<uint32_t>> icb_qkv(kIcbSlots), icb_g(kIcbSlots);
                    for (int k = 0; k < kIcbSlots; ++k) {
                        icb_xh[size_t(k)] = s_xh[size_t(k)]->read<uint16_t>(out_el);
                        icb_qkv[size_t(k)] = s_qkv[size_t(k)]->read<uint32_t>(qkv_el);
                        if (pt == 4) icb_g[size_t(k)] = s_g[size_t(k)]->read<uint32_t>(out_el);
                        poison_f32_buf(*s_raw[size_t(k)], qkv_el);
                        poison_f32_buf(*s_qkv[size_t(k)], qkv_el);
                        poison_f32_buf(*s_al[size_t(k)], ab_el);
                        poison_f32_buf(*s_be[size_t(k)], ab_el);
                        poison_f32_buf(*s_g[size_t(k)], out_el);
                        poison_f16_buf(*s_xh[size_t(k)], out_el);
                    }
                    bool eok = true;
                    for (int k = 0; k < kIcbSlots; ++k) {
                        eok = eok && md::gdn_a10_fused_seqs_raw(
                            pt, state_bf16, s_qg[size_t(k)]->as(), s_ba[size_t(k)]->as(), d_cw.as(), segs,
                            s_raw[size_t(k)]->as(), s_qkv[size_t(k)]->as(), s_al[size_t(k)]->as(), s_be[size_t(k)]->as(),
                            d_dt.as(), d_av.as(), d_on.as(),
                            pt == 1 ? nullptr : s_g[size_t(k)]->as(), s_xh[size_t(k)]->ptr,
                            pt == 1 ? nullptr : d_hd.as<uint32_t>(), pt == 1 ? 1u : kPadStride,
                            pt == 4 ? d_trs.ptr : nullptr, false, nullptr,
                            kDim, vh, kh, total_rows, kEps, s);
                    }
                    ck(g::stream_synchronize(s), "seqs eager sync");
                    if (pt == 4 && !check_head_done_clean(d_hd, n_seqs * vh, kPadStride, kCanary, "seqs_icb_p4_eager")) ++bad;
                    for (int k = 0; k < kIcbSlots; ++k) {
                        if (!eok || icb_xh[size_t(k)] != s_xh[size_t(k)]->read<uint16_t>(out_el) ||
                            icb_qkv[size_t(k)] != s_qkv[size_t(k)]->read<uint32_t>(qkv_el) ||
                            (pt == 4 && icb_g[size_t(k)] != s_g[size_t(k)]->read<uint32_t>(out_el))) {
                            std::printf("FAIL seqs ICB replay P=%d bf16=%d rep=%d slot=%d diverged from eager\n",
                                        pt, int(state_bf16), rep, k);
                            ++bad;
                        }
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Multi-seq fused parity + 3x back-to-back + 4-dispatch real Metal ICB 3x replay (%d configs, "
                    "max_xh=%.3e max_g=%.3e max_qkv=%.3e max_ab=%.3e)\n",
                    checks, worst_xh, worst_g, worst_qkv, worst_ab);
    }
    return bad;
}

// ============================================================================
// 5. Guard rejection, fallback to 2-dispatch, and use_nax_f32 precedence
// ============================================================================
int test_guards_and_fallbacks(g::Stream s, std::mt19937& rng, bool bf16_hw) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL guard/fallback: %s\n", msg);
            ++bad;
        }
    };

    constexpr int vh = 16;
    constexpr int kh = 8;
    constexpr int conv_dim = (2 * kh + vh) * kDim;
    constexpr int d_inner = vh * kDim;
    constexpr int qg_cols = conv_dim + d_inner;
    constexpr int max_r = 9;
    const size_t qkv_el = size_t(max_r) * size_t(conv_dim);
    const size_t ab_el = size_t(max_r) * size_t(vh);
    const size_t out_el = size_t(max_r) * size_t(d_inner);

    Buffer d_qg(rand_vec(size_t(max_r) * size_t(qg_cols) + 4u, rng, -0.5f, 0.5f));
    Buffer d_ba(rand_vec(size_t(max_r) * size_t(2 * vh), rng, -0.5f, 0.5f));
    Buffer d_cw(rand_vec(size_t(conv_dim) * 4u + 4u, rng, -0.35f, 0.35f));
    Buffer d_past(rand_vec(size_t(conv_dim) * 3u + 4u, rng, -0.35f, 0.35f));
    Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
    Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
    Buffer d_on(rand_vec(size_t(kDim) + 4u, rng, 0.5f, 1.5f));
    Buffer d_st(rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim) + 4u, rng, -0.2f, 0.2f));
    Buffer d_raw(qkv_el * 4u + 16u), d_qkv(qkv_el * 4u + 16u);
    Buffer d_al(ab_el * 4u), d_be(ab_el * 4u), d_g(out_el * 4u + 16u), d_xh(out_el * 2u + 16u);
    Buffer d_hd(size_t(vh) * 4u);
    init_head_done(d_hd, vh, 1u, 0u);

    // 5a. Direct raw guard rejections: rows=9, invalid P, unaligned pointers -> 0 GPU side effects
    poison_f32_buf(d_raw, qkv_el);
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 9, kEps, s, 1u, false),
           "solo_raw must reject rows=9");
    expect(!md::gdn_a10_fused_solo_raw(
               16, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject P=16");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as() + 1, d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned qkv_gate");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as() + 1, d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned conv_w");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as() + 1, d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned past");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as() + 1, d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned ro_raw_qkv");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as() + 1, d_on.as(),
               d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned state");
    expect(!md::gdn_a10_fused_solo_raw(
               4, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
               d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
               d_g.as(), static_cast<uint8_t*>(d_xh.ptr) + 2, d_hd.as<uint32_t>(), nullptr,
               kDim, vh, kh, 6, kEps, s, 1u, false),
           "solo_raw must reject unaligned out_xh");

    // Seqs raw guard rejections: srows=9, unaligned past/conv_w
    p::Q4GdnRoSeqs segs_bad{};
    segs_bad.n = 1;
    segs_bad.first[0] = 0;
    segs_bad.rows[0] = 9;
    segs_bad.past[0] = d_past.as();
    segs_bad.state[0] = d_st.as();
    expect(!md::gdn_a10_fused_seqs_raw(
               1, false, d_qg.as(), d_ba.as(), d_cw.as(), segs_bad,
               d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_on.as(),
               nullptr, d_xh.ptr, nullptr, 1u, nullptr, false, nullptr, kDim, vh, kh, 9, kEps, s),
           "seqs_raw must reject srows=9");
    segs_bad.rows[0] = 6;
    segs_bad.past[0] = d_past.as() + 1;
    expect(!md::gdn_a10_fused_seqs_raw(
               1, false, d_qg.as(), d_ba.as(), d_cw.as(), segs_bad,
               d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_on.as(),
               nullptr, d_xh.ptr, nullptr, 1u, nullptr, false, nullptr, kDim, vh, kh, 6, kEps, s),
           "seqs_raw must reject unaligned per-seq past");

    const auto raw_after_reject = d_raw.read(qkv_el);
    bool raw_untouched = true;
    for (float v : raw_after_reject) if (v != kPoisonF32) { raw_untouched = false; break; }
    expect(raw_untouched, "rejected fused guards must have 0 GPU side effects");

    // 5b. High-level gdn_a10_adjoint_tree16_raw fallbacks: rows=9, unaligned conv_w, override=0, AUTOTUNE=0
    p::metal_gdn_a10_nax_f32_set_override(0);
    // rows = 9 with fused override ON -> falls back cleanly to 2-dispatch
    {
        p::metal_gdn_a10_fused_set_override(1);
        const uint64_t f0 = md::gdn_a10_fused_solo_dispatch_count_for_test();
        const uint64_t a0 = md::gdn_a10_adjoint_dispatch_count_for_test();
        const bool ok = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 9, kEps, s, 1u, false);
        ck(g::stream_synchronize(s), "fallback rows=9 sync");
        expect(ok, "rows=9 fallback must succeed");
        expect(md::gdn_a10_fused_solo_dispatch_count_for_test() == f0, "rows=9 must not dispatch fused");
        expect(md::gdn_a10_adjoint_dispatch_count_for_test() == a0 + 1u, "rows=9 must dispatch 2-stage adjoint");
        expect(check_head_done_clean(d_hd, vh, 1u, 0u, "fallback_r9"), "rows=9 head_done clean");
        p::metal_gdn_a10_fused_set_override(-1);
    }
    // unaligned conv_w + 1 at rows=6 with fused override ON -> falls back cleanly to 2-dispatch
    {
        p::metal_gdn_a10_fused_set_override(1);
        const uint64_t f0 = md::gdn_a10_fused_solo_dispatch_count_for_test();
        const uint64_t a0 = md::gdn_a10_adjoint_dispatch_count_for_test();
        const bool ok = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as() + 1, d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false);
        ck(g::stream_synchronize(s), "fallback unaligned conv_w sync");
        expect(ok, "unaligned conv_w fallback must succeed");
        expect(md::gdn_a10_fused_solo_dispatch_count_for_test() == f0, "unaligned conv_w must not dispatch fused");
        expect(md::gdn_a10_adjoint_dispatch_count_for_test() == a0 + 1u, "unaligned conv_w must dispatch 2-stage");
        p::metal_gdn_a10_fused_set_override(-1);
    }
    // override=0 at rows=6 -> falls back cleanly to 2-dispatch, matches fused output
    {
        Buffer xh_ref(6u * size_t(d_inner) * 2u), xh_fused(6u * size_t(d_inner) * 2u);
        p::metal_gdn_a10_fused_set_override(0);
        const uint64_t f0 = md::gdn_a10_fused_solo_dispatch_count_for_test();
        const bool ok0 = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), xh_ref.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false);
        ck(g::stream_synchronize(s), "override=0 sync");
        expect(ok0 && md::gdn_a10_fused_solo_dispatch_count_for_test() == f0, "override=0 must not dispatch fused");

        p::metal_gdn_a10_fused_set_override(1);
        const bool ok1 = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), xh_fused.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false);
        ck(g::stream_synchronize(s), "override=1 sync");
        expect(ok1 && md::gdn_a10_fused_solo_dispatch_count_for_test() == f0 + 1u, "override=1 must dispatch fused");
        expect(max_abs_f16(xh_fused.read<uint16_t>(6u * size_t(d_inner)),
                           xh_ref.read<uint16_t>(6u * size_t(d_inner)), 6u * size_t(d_inner)) <= kTolOutXh,
               "override=1 vs override=0 output parity");

        // STRATA_METAL_AUTOTUNE=0 with override=-1 must also fall back to 2-dispatch
        p::metal_gdn_a10_fused_set_override(-1);
        md::set_metal_autotune_override_for_test(0);
        const uint64_t f1 = md::gdn_a10_fused_solo_dispatch_count_for_test();
        const bool ok2 = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), xh_ref.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 6, kEps, s, 1u, false);
        ck(g::stream_synchronize(s), "autotune=0 sync");
        expect(ok2 && md::gdn_a10_fused_solo_dispatch_count_for_test() == f1, "AUTOTUNE=0 must fall back to 2-dispatch");
        md::set_metal_autotune_override_for_test(-1);
    }

    // 5c. use_nax_f32 precedence on solo (Apple10 Metal 4 MPP only):
    //     FP32 rows=8 with NAX_F32=1 + fused=1 must dispatch NAX (NOT fused); BF16 rows=8 must dispatch fused!
    p::metal_dense_a10_set_override(1);
    p::metal_gdn_a10_set_override(1);
    p::metal_gdn_a10_set_tree_adjoint_override(1);
    p::metal_gdn_a10_nax_f32_set_override(1);
    p::metal_gdn_a10_fused_set_override(1);
    if (p::metal_gdn_a10_nax_f32_enabled()) {
        const uint64_t nax0 = md::gdn_a10_nax_f32_dispatch_count_for_test();
        const uint64_t fus0 = md::gdn_a10_fused_solo_dispatch_count_for_test();
        const bool ok_nax = md::gdn_a10_adjoint_tree16_raw(
            d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
            d_al.as(), d_be.as(), d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
            d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 8, kEps, s, 1u, /*state_bf16=*/false);
        ck(g::stream_synchronize(s), "nax precedence sync");
        expect(ok_nax, "NAX precedence call must succeed");
        expect(md::gdn_a10_nax_f32_dispatch_count_for_test() == nax0 + 1u,
               "NAX_F32=1 must take precedence over fused on FP32 solo rows=8");
        expect(md::gdn_a10_fused_solo_dispatch_count_for_test() == fus0,
               "fused solo must NOT shadow NAX_F32=1 on FP32 solo rows=8");

        if (bf16_hw) {
            const auto st_b = pack_bf16(d_st.read(size_t(vh) * size_t(kDim) * size_t(kDim)));
            Buffer d_stb(st_b.size() * 2u);
            d_stb.put(st_b.data(), st_b.size() * 2u);
            const uint64_t nax1 = md::gdn_a10_nax_f32_dispatch_count_for_test();
            const uint64_t fus1 = md::gdn_a10_fused_solo_dispatch_count_for_test();
            const bool ok_bf16 = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(), d_raw.as(), d_qkv.as(),
                d_al.as(), d_be.as(), d_dt.as(), d_av.as(), reinterpret_cast<const float*>(d_stb.ptr), d_on.as(),
                d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), nullptr, kDim, vh, kh, 8, kEps, s, 1u, /*state_bf16=*/true);
            ck(g::stream_synchronize(s), "nax bf16 fused sync");
            expect(ok_bf16, "BF16 solo with NAX_F32=1 must succeed");
            expect(md::gdn_a10_nax_f32_dispatch_count_for_test() == nax1, "NAX_F32 must not run on BF16");
            expect(md::gdn_a10_fused_solo_dispatch_count_for_test() == fus1 + 1u,
                   "fused solo must run on BF16 even when NAX_F32=1");
        }
    }
    p::metal_gdn_a10_fused_set_override(-1);
    p::metal_gdn_a10_nax_f32_set_override(-1);
    p::metal_gdn_a10_set_tree_adjoint_override(-1);
    p::metal_gdn_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);

    if (bad == 0) {
        std::printf("[PASS] Guard rejections, clean 2-dispatch fallbacks, and use_nax_f32 precedence\n");
    }
    return bad;
}

// ============================================================================
// 6. Negative t8->n / n_valid=0 clamp, fast_math=true extremes + padding qNaN,
//    and 100-iteration zero-host-sync back-to-back GPU wave stress test
// ============================================================================
int test_extremes_nan_and_stress(g::Stream s, std::mt19937& rng, bool bf16_hw) {
    int bad = 0;
    constexpr int vh = 32;
    constexpr int kh = 16;
    constexpr int conv_dim = (2 * kh + vh) * kDim;
    constexpr int d_inner = vh * kDim;
    constexpr int qg_cols = conv_dim + d_inner;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<bool> bf16_modes = bf16_hw ? std::vector<bool>{false, true} : std::vector<bool>{false};

    auto all_zero_u32 = [](const Buffer& b, size_t n) {
        const auto v = b.read<uint32_t>(n);
        for (uint32_t w : v) if (w != 0u) return false;
        return true;
    };
    auto all_zero_u16 = [](const Buffer& b, size_t n) {
        const auto v = b.read<uint16_t>(n);
        for (uint16_t w : v) if (w != 0u) return false;
        return true;
    };
    auto all_finite_f32 = [](const std::vector<float>& v, size_t off, size_t n) {
        for (size_t i = 0; i < n; ++i) if (!std::isfinite(v[off + i])) return false;
        return true;
    };
    auto all_finite_f16 = [](const std::vector<uint16_t>& v, size_t off, size_t n) {
        for (size_t i = 0; i < n; ++i) if (!std::isfinite(fp16_to_f32(v[off + i]))) return false;
        return true;
    };
    auto max_rel_f32 = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
        double m = 0.0, scale = 1.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
            m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
            scale = std::max(scale, std::fabs(double(b[i])));
        }
        return m / scale;
    };
    auto max_rel_f16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
        double m = 0.0, scale = 1.0;
        for (size_t i = 0; i < n; ++i) {
            const float fa = fp16_to_f32(a[i]);
            const float fb = fp16_to_f32(b[i]);
            if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e30;
            m = std::max(m, std::fabs(double(fa) - double(fb)));
            scale = std::max(scale, std::fabs(double(fb)));
        }
        return m / scale;
    };

    // 6a. Negative signed t8->n (-1, -128) & n_valid=0 with qNaN-filled qkv_gate / beta_alpha
    {
        constexpr int rows = 8;
        const size_t qkv_el = size_t(rows) * size_t(conv_dim);
        const size_t ab_el = size_t(rows) * size_t(vh);
        const size_t out_el = size_t(rows) * size_t(d_inner);

        Buffer d_qg(std::vector<float>(size_t(rows) * size_t(qg_cols), qnan));
        Buffer d_ba(std::vector<float>(size_t(rows) * size_t(2 * vh), qnan));
        Buffer d_cw(rand_vec(size_t(conv_dim) * 4u, rng, -0.35f, 0.35f));
        Buffer d_past(rand_vec(size_t(conv_dim) * 3u, rng, -0.35f, 0.35f));
        Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
        Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
        Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));
        const auto st_f = rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f);
        const auto st_b = pack_bf16(st_f);
        Buffer d_st_f(st_f);
        Buffer d_st_b(st_b.size() * 2u);
        d_st_b.put(st_b.data(), st_b.size() * 2u);

        p::PolyTreeSpec16 t0{};
        t0.n = 0;
        t0.is_linear = 0;
        Buffer d_t0(sizeof(t0));
        d_t0.put(&t0, sizeof(t0));

        Buffer d_raw(qkv_el * 4u), d_qkv(qkv_el * 4u), d_al(ab_el * 4u), d_be(ab_el * 4u);
        Buffer d_g(out_el * 4u), d_xh(out_el * 2u), d_hd(size_t(vh) * size_t(kPadStride) * 4u);

        for (bool state_bf16 : bf16_modes) {
            const float* st_p = state_bf16 ? reinterpret_cast<const float*>(d_st_b.ptr) : d_st_f.as();
            for (int pt : {4, 8}) {
                init_head_done(d_hd, vh, kPadStride, kCanary);
                poison_f32_buf(d_raw, qkv_el);
                poison_f32_buf(d_qkv, qkv_el);
                poison_f32_buf(d_al, ab_el);
                poison_f32_buf(d_be, ab_el);
                poison_f32_buf(d_g, out_el);
                poison_f16_buf(d_xh, out_el);
                const bool ok = md::gdn_a10_fused_solo_raw(
                    pt, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                    d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
                    d_dt.as(), d_av.as(), st_p, d_on.as(),
                    d_g.as(), d_xh.ptr, d_hd.as<uint32_t>(), d_t0.as<p::PolyTreeSpec16>(),
                    kDim, vh, kh, rows, kEps, s, kPadStride, state_bf16);
                ck(g::stream_synchronize(s), "solo n0 sync");
                const bool z_ok = ok && all_zero_u32(d_raw, qkv_el) && all_zero_u32(d_qkv, qkv_el) &&
                                  all_zero_u32(d_al, ab_el) && all_zero_u32(d_be, ab_el) &&
                                  all_zero_u32(d_g, out_el) && all_zero_u16(d_xh, out_el) &&
                                  check_head_done_clean(d_hd, vh, kPadStride, kCanary, "solo_n0");
                if (!z_ok) {
                    std::printf("FAIL solo n_valid=0 P=%d bf16=%d\n", pt, int(state_bf16));
                    ++bad;
                }
            }
        }

        // Multi-seq negative signed t8->n (-1, -128) & t16->n = 0 with qNaN-filled inputs
        constexpr int n_seqs = 4;
        constexpr int total_rows = n_seqs * rows;
        const size_t mqkv_el = size_t(total_rows) * size_t(conv_dim);
        const size_t mab_el = size_t(total_rows) * size_t(vh);
        const size_t mout_el = size_t(total_rows) * size_t(d_inner);

        Buffer m_qg(std::vector<float>(size_t(total_rows) * size_t(qg_cols), qnan));
        Buffer m_ba(std::vector<float>(size_t(total_rows) * size_t(2 * vh), qnan));
        p::Q4GdnRoSeqs segs_f{}, segs_b{};
        segs_f.n = segs_b.n = n_seqs;
        for (int si = 0; si < n_seqs; ++si) {
            segs_f.first[si] = segs_b.first[si] = si * rows;
            segs_f.rows[si] = segs_b.rows[si] = rows;
            segs_f.past[si] = segs_b.past[si] = d_past.as();
            segs_f.state[si] = d_st_f.as();
            segs_b.state[si] = d_st_b.as<float>();
        }

        std::vector<p::PolyTreeSpec> h8(n_seqs);
        h8[0].n = int8_t(-1);   h8[0].is_linear = 0;
        h8[1].n = int8_t(0);    h8[1].is_linear = 0;
        h8[2].n = int8_t(-128); h8[2].is_linear = 0;
        h8[3].n = int8_t(0);    h8[3].is_linear = 1;
        Buffer d_t8(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
        d_t8.put(h8.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));

        std::vector<p::PolyTreeSpec16> h16(n_seqs);
        for (int si = 0; si < n_seqs; ++si) { h16[size_t(si)].n = 0; h16[size_t(si)].is_linear = 0; }
        Buffer d_t16(size_t(n_seqs) * sizeof(p::PolyTreeSpec16));
        d_t16.put(h16.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec16));

        Buffer m_raw(mqkv_el * 4u), m_qkv(mqkv_el * 4u), m_al(mab_el * 4u), m_be(mab_el * 4u);
        Buffer m_g(mout_el * 4u), m_xh(mout_el * 2u), m_hd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride) * 4u);

        for (bool use_spec16 : {false, true}) {
            for (bool state_bf16 : bf16_modes) {
                const p::Q4GdnRoSeqs& segs = state_bf16 ? segs_b : segs_f;
                for (int pt : {1, 4}) {
                    if (pt == 1) {
                        std::vector<uint32_t> phd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride), kPoisonHd);
                        m_hd.put(phd.data(), phd.size() * 4u);
                    } else {
                        init_head_done(m_hd, n_seqs * vh, kPadStride, kCanary);
                    }
                    poison_f32_buf(m_raw, mqkv_el);
                    poison_f32_buf(m_qkv, mqkv_el);
                    poison_f32_buf(m_al, mab_el);
                    poison_f32_buf(m_be, mab_el);
                    poison_f32_buf(m_g, mout_el);
                    poison_f16_buf(m_xh, mout_el);
                    const bool ok = md::gdn_a10_fused_seqs_raw(
                        pt, state_bf16, m_qg.as(), m_ba.as(), d_cw.as(), segs,
                        m_raw.as(), m_qkv.as(), m_al.as(), m_be.as(),
                        d_dt.as(), d_av.as(), d_on.as(),
                        m_g.as(), m_xh.ptr, m_hd.as<uint32_t>(), kPadStride,
                        use_spec16 ? d_t16.ptr : d_t8.ptr, use_spec16, nullptr,
                        kDim, vh, kh, total_rows, kEps, s);
                    ck(g::stream_synchronize(s), "seqs neg/n0 sync");
                    bool p_ok = ok && all_zero_u32(m_raw, mqkv_el) && all_zero_u32(m_qkv, mqkv_el) &&
                                all_zero_u32(m_al, mab_el) && all_zero_u32(m_be, mab_el) &&
                                all_zero_u16(m_xh, mout_el);
                    if (pt == 1) {
                        for (float v : m_g.read(mout_el)) if (v != kPoisonF32) { p_ok = false; break; }
                        for (uint32_t v : m_hd.read<uint32_t>(size_t(n_seqs) * size_t(vh) * size_t(kPadStride))) {
                            if (v != kPoisonHd) { p_ok = false; break; }
                        }
                    } else {
                        p_ok = p_ok && all_zero_u32(m_g, mout_el) &&
                               check_head_done_clean(m_hd, n_seqs * vh, kPadStride, kCanary, "seqs_neg_n0");
                    }
                    if (!p_ok) {
                        std::printf("FAIL seqs neg/n0 spec16=%d P=%d bf16=%d\n",
                                    int(use_spec16), pt, int(state_bf16));
                        ++bad;
                    }
                }
            }
        }
    }

    // 6b. fast_math=true extreme values (+/-120, g in {-120, -90, 20.5, 40}) in valid rows [0..4]
    //     + qNaN poisoned in padding rows [5..7] (both Solo P=4/8 and Multi-Seq P=1/4)
    {
        constexpr int rows = 8;
        constexpr int n_valid = 5;
        std::uniform_real_distribution<float> d120(-120.0f, 120.0f);
        std::uniform_real_distribution<float> dga(-120.0f, 40.0f);

        auto fill_extreme_seq = [&](std::vector<float>& qg, std::vector<float>& ba, int base_row) {
            for (int t = 0; t < rows; ++t) {
                float* qg_row = qg.data() + size_t(base_row + t) * size_t(qg_cols);
                float* ba_row = ba.data() + size_t(base_row + t) * size_t(2 * vh);
                if (t < n_valid) {
                    for (int c = 0; c < conv_dim; ++c) qg_row[c] = (c & 1) ? -120.0f : 120.0f;
                    for (int c = 0; c < d_inner; ++c) qg_row[conv_dim + c] = d120(rng);
                    for (int h = 0; h < vh; ++h) {
                        ba_row[h] = (h & 1) ? -120.0f : 120.0f;
                        ba_row[vh + h] = dga(rng);
                    }
                    if (t == 0 && vh >= 4) {
                        ba_row[vh + 0] = -120.0f;
                        ba_row[vh + 1] = -90.0f;
                        ba_row[vh + 2] = 20.5f;
                        ba_row[vh + 3] = 40.0f;
                    }
                } else {
                    std::fill(qg_row, qg_row + qg_cols, qnan);
                    std::fill(ba_row, ba_row + 2 * vh, qnan);
                }
            }
        };

        std::vector<float> cw(size_t(conv_dim) * 4u, 0.25f);
        std::vector<float> dt(size_t(vh), 0.0f);
        std::vector<float> av(size_t(vh), -0.5f);
        Buffer d_cw(cw), d_dt(dt), d_av(av);
        Buffer d_past(rand_vec(size_t(conv_dim) * 3u, rng, -0.4f, 0.4f));
        Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));
        Buffer d_st(rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f));

        // Solo extreme_pm120_r8_n5
        {
            const size_t qkv_el = size_t(rows) * size_t(conv_dim);
            const size_t ab_el = size_t(rows) * size_t(vh);
            const size_t out_el = size_t(rows) * size_t(d_inner);
            const size_t qkv_v = size_t(n_valid) * size_t(conv_dim);
            const size_t ab_v = size_t(n_valid) * size_t(vh);
            const size_t out_v = size_t(n_valid) * size_t(d_inner);

            std::vector<float> qg(size_t(rows) * size_t(qg_cols)), ba(size_t(rows) * size_t(2 * vh));
            fill_extreme_seq(qg, ba, 0);
            Buffer d_qg(qg), d_ba(ba);

            const p::PolyTreeSpec16 t5 = make_tree16({-1, 0, 1, 0, 3});
            Buffer d_t5(sizeof(t5));
            d_t5.put(&t5, sizeof(t5));

            Buffer r_raw(qkv_el * 4u), r_qkv(qkv_el * 4u), r_al(ab_el * 4u), r_be(ab_el * 4u);
            Buffer r_g(out_el * 4u), r_xh(out_el * 2u), r_hd(size_t(vh) * 4u);
            p::metal_gdn_a10_fused_set_override(0);
            p::metal_gdn_a10_nax_f32_set_override(0);
            init_head_done(r_hd, vh, 1u, 0u);
            const bool ref_ok = md::gdn_a10_adjoint_tree16_raw(
                d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                r_raw.as(), r_qkv.as(), r_al.as(), r_be.as(),
                d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
                r_g.as(), r_xh.ptr, r_hd.as<uint32_t>(), d_t5.as<p::PolyTreeSpec16>(),
                kDim, vh, kh, rows, kEps, s, 1u, false);
            ck(g::stream_synchronize(s), "solo extreme ref sync");
            p::metal_gdn_a10_fused_set_override(-1);
            p::metal_gdn_a10_nax_f32_set_override(-1);
            if (!ref_ok) { std::printf("FAIL solo extreme ref returned false\n"); ++bad; }
            const auto ref_raw = r_raw.read(qkv_el), ref_qkv = r_qkv.read(qkv_el);
            const auto ref_al = r_al.read(ab_el), ref_be = r_be.read(ab_el);
            const auto ref_g = r_g.read(out_el);
            const auto ref_xh = r_xh.read<uint16_t>(out_el);

            Buffer f_raw(qkv_el * 4u), f_qkv(qkv_el * 4u), f_al(ab_el * 4u), f_be(ab_el * 4u);
            Buffer f_g(out_el * 4u), f_xh(out_el * 2u), f_hd(size_t(vh) * size_t(kPadStride) * 4u);
            for (int pt : {4, 8}) {
                init_head_done(f_hd, vh, kPadStride, kCanary);
                poison_f32_buf(f_raw, qkv_el);
                poison_f32_buf(f_qkv, qkv_el);
                poison_f32_buf(f_al, ab_el);
                poison_f32_buf(f_be, ab_el);
                poison_f32_buf(f_g, out_el);
                poison_f16_buf(f_xh, out_el);
                const bool ok = md::gdn_a10_fused_solo_raw(
                    pt, d_qg.as(), d_ba.as(), d_cw.as(), d_past.as(),
                    f_raw.as(), f_qkv.as(), f_al.as(), f_be.as(),
                    d_dt.as(), d_av.as(), d_st.as(), d_on.as(),
                    f_g.as(), f_xh.ptr, f_hd.as<uint32_t>(), d_t5.as<p::PolyTreeSpec16>(),
                    kDim, vh, kh, rows, kEps, s, kPadStride, false);
                ck(g::stream_synchronize(s), "solo extreme fused sync");
                const auto got_raw = f_raw.read(qkv_el), got_qkv = f_qkv.read(qkv_el);
                const auto got_al = f_al.read(ab_el), got_be = f_be.read(ab_el);
                const auto got_g = f_g.read(out_el);
                const auto got_xh = f_xh.read<uint16_t>(out_el);

                const bool fin_ok = all_finite_f32(got_raw, 0, qkv_v) && all_finite_f32(got_qkv, 0, qkv_v) &&
                                    all_finite_f32(got_al, 0, ab_v) && all_finite_f32(got_be, 0, ab_v) &&
                                    all_finite_f32(got_g, 0, out_v) && all_finite_f16(got_xh, 0, out_v);
                bool pad_ok = true;
                for (size_t i = qkv_v; i < qkv_el; ++i) {
                    uint32_t rw = 0, qw = 0;
                    std::memcpy(&rw, &got_raw[i], 4); std::memcpy(&qw, &got_qkv[i], 4);
                    if (rw != 0u || qw != 0u) { pad_ok = false; break; }
                }
                for (size_t i = ab_v; i < ab_el; ++i) {
                    uint32_t aw = 0, bw = 0;
                    std::memcpy(&aw, &got_al[i], 4); std::memcpy(&bw, &got_be[i], 4);
                    if (aw != 0u || bw != 0u) { pad_ok = false; break; }
                }
                for (size_t i = out_v; i < out_el; ++i) {
                    uint32_t gw = 0;
                    std::memcpy(&gw, &got_g[i], 4);
                    if (gw != 0u || got_xh[i] != 0u) { pad_ok = false; break; }
                }
                const double e_raw = max_rel_f32(got_raw, ref_raw, qkv_v);
                const double e_qkv = max_rel_f32(got_qkv, ref_qkv, qkv_v);
                const double e_al = max_rel_f32(got_al, ref_al, ab_v);
                const double e_be = max_rel_f32(got_be, ref_be, ab_v);
                const double e_g = max_rel_f32(got_g, ref_g, out_v);
                const double e_xh = max_rel_f16(got_xh, ref_xh, out_v);
                const bool hd_ok = check_head_done_clean(f_hd, vh, kPadStride, kCanary, "solo_extreme");
                if (!ok || !fin_ok || !pad_ok || !hd_ok || e_xh > kTolOutXh || e_g > kTolGatedIo ||
                    e_raw > kTolCommitBuf || e_qkv > kTolCommitBuf || e_al > kTolCommitBuf || e_be > kTolCommitBuf) {
                    std::printf("FAIL solo extreme P=%d: ok=%d fin=%d pad=%d hd=%d xh=%.3e g=%.3e qkv=%.3e ab=%.3e\n",
                                pt, int(ok), int(fin_ok), int(pad_ok), int(hd_ok),
                                e_xh, e_g, std::max(e_raw, e_qkv), std::max(e_al, e_be));
                    ++bad;
                }
            }
        }

        // Multi-seq extreme_pm120_c4_r8_n5
        {
            constexpr int n_seqs = 4;
            constexpr int total_rows = n_seqs * rows;
            const size_t qkv_el = size_t(total_rows) * size_t(conv_dim);
            const size_t ab_el = size_t(total_rows) * size_t(vh);
            const size_t out_el = size_t(total_rows) * size_t(d_inner);

            std::vector<float> qg(size_t(total_rows) * size_t(qg_cols)), ba(size_t(total_rows) * size_t(2 * vh));
            p::Q4GdnRoSeqs segs{};
            segs.n = n_seqs;
            std::vector<p::PolyTreeSpec> h8(n_seqs);
            for (int si = 0; si < n_seqs; ++si) {
                fill_extreme_seq(qg, ba, si * rows);
                segs.first[si] = si * rows;
                segs.rows[si] = rows;
                segs.past[si] = d_past.as();
                segs.state[si] = d_st.as();
                h8[size_t(si)] = make_tree8({-1, 0, 1, 0, 3});
            }
            Buffer d_qg(qg), d_ba(ba);
            Buffer d_t8(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
            d_t8.put(h8.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));

            Buffer r_raw(qkv_el * 4u), r_qkv(qkv_el * 4u), r_al(ab_el * 4u), r_be(ab_el * 4u);
            Buffer r_g(out_el * 4u), r_xh(out_el * 2u), r_hd(size_t(n_seqs) * size_t(vh) * 4u);
            init_head_done(r_hd, n_seqs * vh, 1u, 0u);
            const bool ref_ok = md::gdn_a10_adjoint_seqs_raw(
                16, false, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                r_raw.as(), r_qkv.as(), r_al.as(), r_be.as(),
                d_dt.as(), d_av.as(), d_on.as(), r_g.as(), r_xh.ptr, r_hd.as<uint32_t>(),
                d_t8.as<p::PolyTreeSpec>(), nullptr, kDim, vh, kh, total_rows, kEps, s);
            ck(g::stream_synchronize(s), "seqs extreme ref sync");
            if (!ref_ok) { std::printf("FAIL seqs extreme ref returned false\n"); ++bad; }
            const auto ref_raw = r_raw.read(qkv_el), ref_qkv = r_qkv.read(qkv_el);
            const auto ref_al = r_al.read(ab_el), ref_be = r_be.read(ab_el);
            const auto ref_g = r_g.read(out_el);
            const auto ref_xh = r_xh.read<uint16_t>(out_el);

            Buffer f_raw(qkv_el * 4u), f_qkv(qkv_el * 4u), f_al(ab_el * 4u), f_be(ab_el * 4u);
            Buffer f_g(out_el * 4u), f_xh(out_el * 2u), f_hd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride) * 4u);
            for (int pt : {1, 4}) {
                if (pt == 1) {
                    std::vector<uint32_t> phd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride), kPoisonHd);
                    f_hd.put(phd.data(), phd.size() * 4u);
                } else {
                    init_head_done(f_hd, n_seqs * vh, kPadStride, kCanary);
                }
                poison_f32_buf(f_raw, qkv_el);
                poison_f32_buf(f_qkv, qkv_el);
                poison_f32_buf(f_al, ab_el);
                poison_f32_buf(f_be, ab_el);
                poison_f32_buf(f_g, out_el);
                poison_f16_buf(f_xh, out_el);
                const bool ok = md::gdn_a10_fused_seqs_raw(
                    pt, false, d_qg.as(), d_ba.as(), d_cw.as(), segs,
                    f_raw.as(), f_qkv.as(), f_al.as(), f_be.as(),
                    d_dt.as(), d_av.as(), d_on.as(),
                    f_g.as(), f_xh.ptr, f_hd.as<uint32_t>(), kPadStride,
                    d_t8.ptr, false, nullptr, kDim, vh, kh, total_rows, kEps, s);
                ck(g::stream_synchronize(s), "seqs extreme fused sync");
                const auto got_raw = f_raw.read(qkv_el), got_qkv = f_qkv.read(qkv_el);
                const auto got_al = f_al.read(ab_el), got_be = f_be.read(ab_el);
                const auto got_g = f_g.read(out_el);
                const auto got_xh = f_xh.read<uint16_t>(out_el);

                const bool fin_ok = all_finite_f32(got_raw, 0, qkv_el) && all_finite_f32(got_qkv, 0, qkv_el) &&
                                    all_finite_f32(got_al, 0, ab_el) && all_finite_f32(got_be, 0, ab_el) &&
                                    all_finite_f16(got_xh, 0, out_el) &&
                                    (pt == 1 || all_finite_f32(got_g, 0, out_el));
                bool pad_ok = true;
                for (int si = 0; si < n_seqs && pad_ok; ++si) {
                    for (int r = n_valid; r < rows && pad_ok; ++r) {
                        const int t = si * rows + r;
                        for (int c = 0; c < conv_dim; ++c) {
                            uint32_t rw = 0, qw = 0;
                            std::memcpy(&rw, &got_raw[size_t(t) * conv_dim + size_t(c)], 4);
                            std::memcpy(&qw, &got_qkv[size_t(t) * conv_dim + size_t(c)], 4);
                            if (rw != 0u || qw != 0u) { pad_ok = false; break; }
                        }
                        for (int h = 0; h < vh; ++h) {
                            uint32_t aw = 0, bw = 0;
                            std::memcpy(&aw, &got_al[size_t(t) * vh + size_t(h)], 4);
                            std::memcpy(&bw, &got_be[size_t(t) * vh + size_t(h)], 4);
                            if (aw != 0u || bw != 0u) { pad_ok = false; break; }
                        }
                        for (int c = 0; c < d_inner; ++c) {
                            if (got_xh[size_t(t) * d_inner + size_t(c)] != 0u) { pad_ok = false; break; }
                            if (pt != 1) {
                                uint32_t gw = 0;
                                std::memcpy(&gw, &got_g[size_t(t) * d_inner + size_t(c)], 4);
                                if (gw != 0u) { pad_ok = false; break; }
                            }
                        }
                    }
                }
                bool hd_ok = true;
                if (pt == 1) {
                    for (float v : got_g) if (v != kPoisonF32) { hd_ok = false; break; }
                    for (uint32_t v : f_hd.read<uint32_t>(size_t(n_seqs) * size_t(vh) * size_t(kPadStride))) {
                        if (v != kPoisonHd) { hd_ok = false; break; }
                    }
                } else {
                    hd_ok = check_head_done_clean(f_hd, n_seqs * vh, kPadStride, kCanary, "seqs_extreme_p4");
                }
                const double e_raw = max_rel_f32(got_raw, ref_raw, qkv_el);
                const double e_qkv = max_rel_f32(got_qkv, ref_qkv, qkv_el);
                const double e_al = max_rel_f32(got_al, ref_al, ab_el);
                const double e_be = max_rel_f32(got_be, ref_be, ab_el);
                const double e_g = (pt == 1) ? 0.0 : max_rel_f32(got_g, ref_g, out_el);
                const double e_xh = max_rel_f16(got_xh, ref_xh, out_el);
                if (!ok || !fin_ok || !pad_ok || !hd_ok || e_xh > kTolOutXh || e_g > kTolGatedIo ||
                    e_raw > kTolCommitBuf || e_qkv > kTolCommitBuf || e_al > kTolCommitBuf || e_be > kTolCommitBuf) {
                    std::printf("FAIL seqs extreme P=%d: ok=%d fin=%d pad=%d hd=%d xh=%.3e g=%.3e qkv=%.3e ab=%.3e\n",
                                pt, int(ok), int(fin_ok), int(pad_ok), int(hd_ok),
                                e_xh, e_g, std::max(e_raw, e_qkv), std::max(e_al, e_be));
                    ++bad;
                }
            }
        }
    }

    // 6c. 100-iteration zero-host-sync back-to-back GPU wave stress test
    //     (Solo P=8 and Multi-Seq P=4 rotating 4 distinct slots sharing one stride-32 canary head_done)
    {
        constexpr int kSlots = 4;
        constexpr int kIters = 100;
        Buffer d_cw(rand_vec(size_t(conv_dim) * 4u, rng, -0.35f, 0.35f));
        Buffer d_dt(rand_vec(size_t(vh), rng, -0.3f, 0.3f));
        Buffer d_av(rand_vec(size_t(vh), rng, -0.5f, -0.05f));
        Buffer d_on(rand_vec(size_t(kDim), rng, 0.5f, 1.5f));

        // Solo P=8 zero-sync 100-iter wave stress
        {
            constexpr int rows = 8;
            const size_t qkv_el = size_t(rows) * size_t(conv_dim);
            const size_t ab_el = size_t(rows) * size_t(vh);
            const size_t out_el = size_t(rows) * size_t(d_inner);
            const p::PolyTreeSpec16 tr = make_tree16({-1, 0, 1, 2, 0, 4, 1, 6});
            Buffer d_tr(sizeof(tr));
            d_tr.put(&tr, sizeof(tr));
            Buffer d_hd(size_t(vh) * size_t(kPadStride) * 4u);

            std::vector<std::unique_ptr<Buffer>> qg, ba, past, st, raw, qkv, al, be, gbuf, xh;
            std::vector<std::vector<uint16_t>> ref_xh(kSlots);
            std::vector<std::vector<uint32_t>> ref_g(kSlots);
            for (int k = 0; k < kSlots; ++k) {
                qg.push_back(std::make_unique<Buffer>(rand_vec(size_t(rows) * size_t(qg_cols), rng, -0.5f, 0.5f)));
                ba.push_back(std::make_unique<Buffer>(rand_vec(size_t(rows) * size_t(2 * vh), rng, -0.5f, 0.5f)));
                past.push_back(std::make_unique<Buffer>(rand_vec(size_t(conv_dim) * 3u, rng, -0.3f, 0.3f)));
                st.push_back(std::make_unique<Buffer>(rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f)));
                raw.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                qkv.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                al.push_back(std::make_unique<Buffer>(ab_el * 4u));
                be.push_back(std::make_unique<Buffer>(ab_el * 4u));
                gbuf.push_back(std::make_unique<Buffer>(out_el * 4u));
                xh.push_back(std::make_unique<Buffer>(out_el * 2u));

                init_head_done(d_hd, vh, kPadStride, kCanary);
                const bool ok = md::gdn_a10_fused_solo_raw(
                    8, qg[size_t(k)]->as(), ba[size_t(k)]->as(), d_cw.as(), past[size_t(k)]->as(),
                    raw[size_t(k)]->as(), qkv[size_t(k)]->as(), al[size_t(k)]->as(), be[size_t(k)]->as(),
                    d_dt.as(), d_av.as(), st[size_t(k)]->as(), d_on.as(),
                    gbuf[size_t(k)]->as(), xh[size_t(k)]->ptr, d_hd.as<uint32_t>(), d_tr.as<p::PolyTreeSpec16>(),
                    kDim, vh, kh, rows, kEps, s, kPadStride, false);
                ck(g::stream_synchronize(s), "stress solo ref sync");
                if (!ok) { std::printf("FAIL stress solo ref slot=%d\n", k); ++bad; }
                ref_xh[size_t(k)] = xh[size_t(k)]->read<uint16_t>(out_el);
                ref_g[size_t(k)] = gbuf[size_t(k)]->read<uint32_t>(out_el);
                poison_f32_buf(*gbuf[size_t(k)], out_el);
                poison_f16_buf(*xh[size_t(k)], out_el);
            }

            init_head_done(d_hd, vh, kPadStride, kCanary);
            bool all_ok = true;
            for (int iter = 0; iter < kIters; ++iter) {
                const int k = iter % kSlots;
                all_ok = all_ok && md::gdn_a10_fused_solo_raw(
                    8, qg[size_t(k)]->as(), ba[size_t(k)]->as(), d_cw.as(), past[size_t(k)]->as(),
                    raw[size_t(k)]->as(), qkv[size_t(k)]->as(), al[size_t(k)]->as(), be[size_t(k)]->as(),
                    d_dt.as(), d_av.as(), st[size_t(k)]->as(), d_on.as(),
                    gbuf[size_t(k)]->as(), xh[size_t(k)]->ptr, d_hd.as<uint32_t>(), d_tr.as<p::PolyTreeSpec16>(),
                    kDim, vh, kh, rows, kEps, s, kPadStride, false);
            }
            ck(g::stream_synchronize(s), "stress solo 100-iter sync");
            if (!all_ok || !check_head_done_clean(d_hd, vh, kPadStride, kCanary, "stress100_solo_p8")) ++bad;
            for (int k = 0; k < kSlots; ++k) {
                if (xh[size_t(k)]->read<uint16_t>(out_el) != ref_xh[size_t(k)] ||
                    gbuf[size_t(k)]->read<uint32_t>(out_el) != ref_g[size_t(k)]) {
                    std::printf("FAIL stress100_solo_p8 slot=%d diverged after 100 zero-sync waves\n", k);
                    ++bad;
                }
            }
        }

        // Multi-seq P=4 zero-sync 100-iter wave stress
        {
            constexpr int n_seqs = 4;
            constexpr int srows = 6;
            constexpr int total_rows = n_seqs * srows;
            const size_t qkv_el = size_t(total_rows) * size_t(conv_dim);
            const size_t ab_el = size_t(total_rows) * size_t(vh);
            const size_t out_el = size_t(total_rows) * size_t(d_inner);

            std::vector<std::unique_ptr<Buffer>> past, st;
            p::Q4GdnRoSeqs segs{};
            segs.n = n_seqs;
            std::vector<p::PolyTreeSpec> htr(n_seqs);
            for (int si = 0; si < n_seqs; ++si) {
                past.push_back(std::make_unique<Buffer>(rand_vec(size_t(conv_dim) * 3u, rng, -0.3f, 0.3f)));
                st.push_back(std::make_unique<Buffer>(rand_vec(size_t(vh) * size_t(kDim) * size_t(kDim), rng, -0.2f, 0.2f)));
                segs.first[si] = si * srows;
                segs.rows[si] = srows;
                segs.past[si] = past.back()->as();
                segs.state[si] = st.back()->as();
                htr[size_t(si)] = make_tree8({-1, 0, 1, 2, 0, 1});
            }
            Buffer d_trs(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
            d_trs.put(htr.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));
            Buffer d_hd(size_t(n_seqs) * size_t(vh) * size_t(kPadStride) * 4u);

            std::vector<std::unique_ptr<Buffer>> qg, ba, raw, qkv, al, be, gbuf, xh;
            std::vector<std::vector<uint16_t>> ref_xh(kSlots);
            std::vector<std::vector<uint32_t>> ref_g(kSlots);
            for (int k = 0; k < kSlots; ++k) {
                qg.push_back(std::make_unique<Buffer>(rand_vec(size_t(total_rows) * size_t(qg_cols), rng, -0.5f, 0.5f)));
                ba.push_back(std::make_unique<Buffer>(rand_vec(size_t(total_rows) * size_t(2 * vh), rng, -0.5f, 0.5f)));
                raw.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                qkv.push_back(std::make_unique<Buffer>(qkv_el * 4u));
                al.push_back(std::make_unique<Buffer>(ab_el * 4u));
                be.push_back(std::make_unique<Buffer>(ab_el * 4u));
                gbuf.push_back(std::make_unique<Buffer>(out_el * 4u));
                xh.push_back(std::make_unique<Buffer>(out_el * 2u));

                init_head_done(d_hd, n_seqs * vh, kPadStride, kCanary);
                const bool ok = md::gdn_a10_fused_seqs_raw(
                    4, false, qg[size_t(k)]->as(), ba[size_t(k)]->as(), d_cw.as(), segs,
                    raw[size_t(k)]->as(), qkv[size_t(k)]->as(), al[size_t(k)]->as(), be[size_t(k)]->as(),
                    d_dt.as(), d_av.as(), d_on.as(),
                    gbuf[size_t(k)]->as(), xh[size_t(k)]->ptr, d_hd.as<uint32_t>(), kPadStride,
                    d_trs.ptr, false, nullptr, kDim, vh, kh, total_rows, kEps, s);
                ck(g::stream_synchronize(s), "stress seqs ref sync");
                if (!ok) { std::printf("FAIL stress seqs ref slot=%d\n", k); ++bad; }
                ref_xh[size_t(k)] = xh[size_t(k)]->read<uint16_t>(out_el);
                ref_g[size_t(k)] = gbuf[size_t(k)]->read<uint32_t>(out_el);
                poison_f32_buf(*gbuf[size_t(k)], out_el);
                poison_f16_buf(*xh[size_t(k)], out_el);
            }

            init_head_done(d_hd, n_seqs * vh, kPadStride, kCanary);
            bool all_ok = true;
            for (int iter = 0; iter < kIters; ++iter) {
                const int k = iter % kSlots;
                all_ok = all_ok && md::gdn_a10_fused_seqs_raw(
                    4, false, qg[size_t(k)]->as(), ba[size_t(k)]->as(), d_cw.as(), segs,
                    raw[size_t(k)]->as(), qkv[size_t(k)]->as(), al[size_t(k)]->as(), be[size_t(k)]->as(),
                    d_dt.as(), d_av.as(), d_on.as(),
                    gbuf[size_t(k)]->as(), xh[size_t(k)]->ptr, d_hd.as<uint32_t>(), kPadStride,
                    d_trs.ptr, false, nullptr, kDim, vh, kh, total_rows, kEps, s);
            }
            ck(g::stream_synchronize(s), "stress seqs 100-iter sync");
            if (!all_ok || !check_head_done_clean(d_hd, n_seqs * vh, kPadStride, kCanary, "stress100_seqs_p4")) ++bad;
            for (int k = 0; k < kSlots; ++k) {
                if (xh[size_t(k)]->read<uint16_t>(out_el) != ref_xh[size_t(k)] ||
                    gbuf[size_t(k)]->read<uint32_t>(out_el) != ref_g[size_t(k)]) {
                    std::printf("FAIL stress100_seqs_p4 slot=%d diverged after 100 zero-sync waves\n", k);
                    ++bad;
                }
            }
        }
    }

    if (bad == 0) {
        std::printf("[PASS] Negative t8->n / n_valid=0 clamp, fast_math extremes + padding qNaN, "
                    "and 100-iter zero-sync wave stress (Solo P=8 + Seqs P=4)\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s), "stream_create");
    g::metal::set_optimize(true);

    const auto& topo = md::hw_topo();
    const bool bf16_hw = p::metal_gdn_state_bf16_hw_supported(topo);
    std::printf("poly_gdn_a10_fused_parity: device='%s' is_apple10=%d gpu_cores=%d ram=%.1fGiB bf16_hw=%d\n",
                topo.device_name.c_str(), int(topo.is_apple10), topo.gpu_cores,
                double(topo.host_ram_bytes) / double(uint64_t(1) << 30), int(bf16_hw));

    int bad = 0;
    bad += test_policy_and_zero_compile();
    bad += test_compile_all_pipelines(bf16_hw);

    std::mt19937 rng(20260521u);
    bad += test_solo_parity_and_icb(s, rng, bf16_hw);
    bad += test_seqs_parity_and_icb(s, rng, bf16_hw);
    bad += test_guards_and_fallbacks(s, rng, bf16_hw);
    bad += test_extremes_nan_and_stress(s, rng, bf16_hw);

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s), "stream_destroy");
    std::printf("poly_gdn_a10_fused_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
