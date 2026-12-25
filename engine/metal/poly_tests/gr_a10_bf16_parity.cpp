// metal/poly_tests/gr_a10_bf16_parity.cpp - Unit parity, default-OFF / non-Apple10 policy guards,
// extreme-value safety, and 3x Metal ICB Graph capture/replay tests for opt-in Apple10 Metal 4
// Mixed Hyper-Connection GR (Q8_0 / TileQ8_0_K8 down + BF16 up, STRATA_METAL_GR_A10_BF16_UP=1).
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/gr_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/repack.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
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
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;

struct ScopedPlanarPackReg {
    const void* ptr = nullptr;
    size_t bytes = 0;
    ScopedPlanarPackReg() = default;
    ScopedPlanarPackReg(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        attach(p_dev, b, fmt, n_in, n_out);
    }
    void attach(const void* p_dev, size_t b, p::PlanarPackFormat fmt, int64_t n_in, int64_t n_out) {
        release();
        if (p_dev && b) {
            p::metal_planar_pack_register(p_dev, b, fmt, n_in, n_out);
            ptr = p_dev;
            bytes = b;
        }
    }
    void release() {
        if (ptr && bytes) {
            p::metal_planar_pack_unregister_range(ptr, bytes);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~ScopedPlanarPackReg() { release(); }
    ScopedPlanarPackReg(const ScopedPlanarPackReg&) = delete;
    ScopedPlanarPackReg& operator=(const ScopedPlanarPackReg&) = delete;
};

struct ErrStats {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    float rel_err = 0.0f;
    bool finite = true;
};

ErrStats eval_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats r;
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
        r.max_ref = std::max(r.max_ref, std::fabs(ref[i]));
    }
    r.rel_err = float(std::sqrt(sq_diff) / (1e-12 + std::sqrt(sq_ref)));
    return r;
}

inline bool inj_err_ok(const ErrStats& ei, float abs_floor = 5e-3f, float rel_tol = 2e-3f) {
    return ei.finite && ei.rel_err < rel_tol &&
           ei.max_abs < std::max(abs_floor, rel_tol * ei.max_ref);
}

inline double sig64(double x) {
    const double cx = std::clamp(-x, -80.0, 80.0);
    return 1.0 / (1.0 + std::exp(cx));
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

struct WeightQ8 {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
};

struct WeightBF16 {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
};

WeightQ8 make_q8_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
    WeightQ8 w;
    const size_t total = size_t(n_out) * size_t(n_in);
    auto src = rand_vec(total, rng, scale);
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t rb = q::row_bytes(kTypeQ8_0, n_in);
    w.raw.resize(size_t(n_out) * rb);
    w.fp32.resize(total);
    std::vector<float> imp(size_t(n_in), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), w.raw.data(), 0, n_out, n_in, imp.data());
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(w.raw.data(), w.fp32.data(), total);
    return w;
}

WeightBF16 make_bf16_weight_from_vec(const std::vector<float>& src) {
    WeightBF16 w;
    const size_t total = src.size();
    w.raw.resize(total * 2u);
    w.fp32.resize(total);
    uint16_t* dst = reinterpret_cast<uint16_t*>(w.raw.data());
    for (size_t i = 0; i < total; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &src[i], 4);
        // round-to-nearest-even to BF16
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = uint16_t(u >> 16);
        const uint32_t back = uint32_t(dst[i]) << 16;
        std::memcpy(&w.fp32[i], &back, 4);
    }
    return w;
}

WeightBF16 make_bf16_weight(int n_in, int n_out, std::mt19937& rng, float scale = 0.08f) {
    auto src = rand_vec(size_t(n_out) * size_t(n_in), rng, scale);
    return make_bf16_weight_from_vec(src);
}

// Dequantize Metal block_q8_1 (36 B / 32 elems: half d = max|x|/127, half s = sum(x), int8_t qs[32])
// matching poly_quantize (quantized.metal) and q8_put (qwen4.metal), verifying s against src_mixed's block sum.
std::vector<float> dequant_q8_1(const std::vector<uint8_t>& raw, const std::vector<float>& src_mixed, bool& sum_ok) {
    sum_ok = true;
    const size_t n_elems = src_mixed.size();
    std::vector<float> out(n_elems, 0.0f);
    const size_t n_blks = n_elems / 32u;
    for (size_t b = 0; b < n_blks; ++b) {
        const uint8_t* bp = raw.data() + b * 36u;
        uint16_t d_u16 = 0, s_u16 = 0;
        std::memcpy(&d_u16, bp + 0, 2);
        std::memcpy(&s_u16, bp + 2, 2);
        const float d = ggml_fp16_to_fp32(d_u16);
        const float s = ggml_fp16_to_fp32(s_u16);
        if (!std::isfinite(d) || !std::isfinite(s)) {
            sum_ok = false;
        }
        double blk_sum = 0.0;
        for (size_t j = 0; j < 32u; ++j) {
            const int8_t qv = static_cast<int8_t>(bp[4u + j]);
            const size_t idx = b * 32u + j;
            blk_sum += double(src_mixed[idx]);
            out[idx] = d * float(qv);
        }
        const float exp_s = float(blk_sum);
        if (std::fabs(exp_s) <= 65504.0f &&
            std::fabs(s - exp_s) > 2e-3f * (1.0f + std::fabs(exp_s))) {
            sum_ok = false;
        }
    }
    return out;
}

void run_fp64_gr_ref(const std::vector<float>& r0, const std::vector<float>& bo, const std::vector<float>& prev_inj,
                     const std::vector<float>& wnorm, const std::vector<float>& w_down, const std::vector<float>& w_inj,
                     const std::vector<float>& w_up, bool apply, bool has_inject, bool separate_inj,
                     int n_embd, int hc, int hc_lr, int rows, float eps,
                     std::vector<float>& r_ref, std::vector<float>& inj_ref, std::vector<float>& mix_ref) {
    const int hc_dim = hc * n_embd;
    r_ref = r0;
    inj_ref.assign(size_t(rows) * size_t(hc), 0.0f);
    mix_ref.assign(size_t(rows) * size_t(n_embd), 0.0f);

    std::vector<double> xn(static_cast<size_t>(hc_dim));
    std::vector<double> lo(static_cast<size_t>(hc_lr));

    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < hc; ++c) {
            const double gw = apply ? (2.0 * sig64(double(prev_inj[size_t(t) * size_t(hc) + size_t(c)]) / double(hc))) : 0.0;
            const size_t off = (size_t(t) * size_t(hc) + size_t(c)) * size_t(n_embd);
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double rv = double(r0[off + size_t(d)]);
                if (apply) {
                    rv = std::fma(double(bo[size_t(t) * size_t(n_embd) + size_t(d)]), gw, rv);
                    r_ref[off + size_t(d)] = float(rv);
                }
                ss += rv * rv;
            }
            const double rs = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
            for (int d = 0; d < n_embd; ++d) {
                const double rv = apply ? double(r_ref[off + size_t(d)]) : double(r0[off + size_t(d)]);
                const float x_clamped = std::clamp(float(rv * rs * double(wnorm[size_t(c) * size_t(n_embd) + size_t(d)])),
                                                   -65504.0f, 65504.0f);
                xn[size_t(c) * size_t(n_embd) + size_t(d)] = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(x_clamped)));
            }
        }

        for (int r = 0; r < hc_lr; ++r) {
            double dot = 0.0;
            const float* wr = w_down.data() + size_t(r) * size_t(hc_dim);
            for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
            const double v = dot / double(hc);
            const float lo_clamped = std::clamp(float(v * sig64(v)), -65504.0f, 65504.0f);
            lo[size_t(r)] = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(lo_clamped)));
        }

        if (has_inject) {
            for (int j = 0; j < hc; ++j) {
                double dot = 0.0;
                const float* wr = separate_inj
                                      ? (w_inj.data() + size_t(j) * size_t(hc_dim))
                                      : (w_down.data() + size_t(hc_lr + j) * size_t(hc_dim));
                for (int i = 0; i < hc_dim; ++i) dot += double(wr[i]) * xn[size_t(i)];
                inj_ref[size_t(t) * size_t(hc) + size_t(j)] = float(dot);
            }
        }

        for (int d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                const float* wu = w_up.data() + (size_t(c) * size_t(n_embd) + size_t(d)) * size_t(hc_lr);
                double g_val = 0.0;
                for (int r = 0; r < hc_lr; ++r) {
                    const float w_clamped = std::clamp(wu[r], -65504.0f, 65504.0f);
                    const double w_h = double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(w_clamped)));
                    g_val += w_h * lo[size_t(r)];
                }
                acc += xn[size_t(c) * size_t(n_embd) + size_t(d)] * sig64(g_val);
            }
            mix_ref[size_t(t) * size_t(n_embd) + size_t(d)] = float(acc / double(hc));
        }
    }
}

void reset_overrides() {
    p::metal_gr_a10_set_bf16_up_override(-1);
    p::metal_gr_a10_set_sk_fuse_override(-1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(-1);
    p::metal_gr_a10_set_v5_gz2_override(-1);
    p::metal_gr_a10_set_v5_override(-1);
    p::metal_gr_a10_v3_norm_set_override(-1);
    p::metal_gr_a10_v3_set_override(-1);
    p::metal_gr_a10_set_override(-1);
    p::metal_dense_a10_set_override(-1);
}

// 1) Policy, Default-OFF, non-Apple10 fail-closed, and zero-compile checks (MUST run BEFORE compiling BF16 up).
int check_policy_and_guards(bool is_a10, g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    Buffer dummy(4096);
    Buffer dummy_r(4096);
    Buffer dummy_mix(4096);
    Buffer dummy_inj(4096);
    Buffer dummy_xq(4096);

    // Default-OFF check when env var is unset
    if (std::getenv("STRATA_METAL_GR_A10_BF16_UP") == nullptr) {
        expect(!md::gr_a10_bf16_up_flag_on(), "default-OFF: gr_a10_bf16_up_flag_on() must be false");
        expect(!p::metal_gr_a10_bf16_up_enabled(), "default-OFF: metal_gr_a10_bf16_up_enabled() must be false");
        expect(!md::gr_a10_bf16_up_ready_probed(), "default-OFF: bf16_up PSO must not be compiled");
    }

    // Explicit override=0 must disable BF16 up and reject w_up_type==30 in fits() and read()
    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_set_bf16_up_override(0);
    expect(!md::gr_a10_bf16_up_flag_on(), "override=0: flag_on must be false");
    expect(!p::metal_gr_a10_bf16_up_enabled(), "override=0: metal_gr_a10_bf16_up_enabled() must be false");
    expect(!md::gr_a10_bf16_up_ready_probed(), "override=0: bf16_up PSO must not be probed");
    expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 8),
           "override=0: metal_gr_a10_fits must reject w_up_type=30");
    expect(!p::metal_gr_a10_read(kTypeQ8_0, dummy.ptr, 0, nullptr, true, kTypeBF16, dummy.ptr,
                                 dummy_r.as(), nullptr, nullptr, dummy.as(),
                                 dummy_mix.as(), dummy_inj.as(), nullptr,
                                 2048, 4, 256, 8, 1e-6f, s, false, dummy_xq.ptr),
           "override=0: metal_gr_a10_read must reject w_up_type=30");
    expect(!md::gr_a10_bf16_up_ready_probed(), "override=0 after fits/read: bf16_up PSO must still not be probed");

    // Non-Apple10 fail-closed check even with override=1
    if (!is_a10) {
        p::metal_gr_a10_set_bf16_up_override(1);
        expect(md::gr_a10_bf16_up_flag_on(), "non-Apple10 override=1: flag_on should reflect override");
        expect(!p::metal_gr_a10_bf16_up_enabled(), "non-Apple10 override=1: metal_gr_a10_bf16_up_enabled() must be false");
        expect(!md::gr_a10_bf16_up_ready_probed(), "non-Apple10 override=1: bf16_up PSO must never be probed");
        expect(md::gr_a10_scratch_allocated_bytes() == 0u, "non-Apple10 override=1: scratch must remain 0 B");
        expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 8),
               "non-Apple10 override=1: fits must be false");
        expect(!p::metal_gr_a10_read(kTypeQ8_0, dummy.ptr, 0, nullptr, true, kTypeBF16, dummy.ptr,
                                     dummy_r.as(), nullptr, nullptr, dummy.as(),
                                     dummy_mix.as(), dummy_inj.as(), nullptr,
                                     2048, 4, 256, 8, 1e-6f, s, false, dummy_xq.ptr),
               "non-Apple10 override=1: read must be false");
        expect(md::gr_a10_scratch_allocated_bytes() == 0u, "non-Apple10 after read: scratch must remain 0 B");
    } else {
        // Apple10: override=1 must fail closed when parent GR_A10=0 or optimize=false
        p::metal_gr_a10_set_bf16_up_override(1);
        p::metal_gr_a10_set_override(0);
        expect(!p::metal_gr_a10_bf16_up_enabled(), "GR_A10=0: bf16_up_enabled must be false");
        expect(!md::gr_a10_bf16_up_ready_probed(), "GR_A10=0: bf16_up PSO must not be probed");
        p::metal_gr_a10_set_override(1);

        g::metal::set_optimize(false);
        expect(!p::metal_gr_a10_bf16_up_enabled(), "optimize=false: bf16_up_enabled must be false");
        g::metal::set_optimize(true);

        // Now enable and verify alignment/shape/aliasing guards
        expect(p::metal_gr_a10_bf16_up_enabled(), "Apple10 override=1: bf16_up_enabled must be true");
        expect(md::gr_a10_bf16_up_ready_probed(), "Apple10 override=1: bf16_up PSO should be probed");
        expect(p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 8),
               "Apple10 override=1: valid Mixed GR shape must fit");
        expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 0),
               "Apple10: rows=0 must be rejected");
        expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 33),
               "Apple10: rows=33 must be rejected");
        expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2064, 4, 256, 8),
               "Apple10: n_embd%32!=0 must be rejected");
        expect(!p::metal_gr_a10_fits(kTypeQ8_0, 0, nullptr, true, kTypeBF16, 2048, 4, 320, 8),
               "Apple10: hc_lr>256 must be rejected");
        expect(!p::metal_gr_a10_fits(kTypeBF16, 0, nullptr, true, kTypeBF16, 2048, 4, 256, 8),
               "Apple10: w_down_type=BF16 must be rejected");

        // Unaligned BF16 w_up (2B aligned, not 8B aligned) must be rejected
        const void* unaligned_up = static_cast<const uint8_t*>(dummy.ptr) + 2u;
        expect(!p::metal_gr_a10_read(kTypeQ8_0, dummy.ptr, 0, nullptr, true, kTypeBF16, unaligned_up,
                                     dummy_r.as(), nullptr, nullptr, dummy.as(),
                                     dummy_mix.as(), dummy_inj.as(), nullptr,
                                     2048, 4, 256, 8, 1e-6f, s, false, nullptr),
               "Apple10: unaligned BF16 w_up must be rejected");

        // Aliasing out_xq == out_mixed must be rejected
        expect(!p::metal_gr_a10_read(kTypeQ8_0, dummy.ptr, 0, nullptr, true, kTypeBF16, dummy.ptr,
                                     dummy_r.as(), nullptr, nullptr, dummy.as(),
                                     dummy_mix.as(), dummy_inj.as(), nullptr,
                                     2048, 4, 256, 8, 1e-6f, s, false, dummy_mix.ptr),
               "Apple10: out_xq == out_mixed aliasing must be rejected");

        // BF16 w_up erroneously registered as Q8_0_K8 must be rejected
        {
            ScopedPlanarPackReg bad_up_reg(dummy.ptr, 4096u, p::PlanarPackFormat::Q8_0_K8, 256, 8);
            expect(!p::metal_gr_a10_read(kTypeQ8_0, dummy_r.ptr, 0, nullptr, true, kTypeBF16, dummy.ptr,
                                         dummy_mix.as(), nullptr, nullptr, dummy_inj.as(),
                                         dummy_xq.as(), nullptr, nullptr,
                                         2048, 4, 256, 8, 1e-6f, s, false, nullptr),
                   "Apple10: BF16 w_up with Q8_0_K8 planar tag must be rejected");
        }
    }

    reset_overrides();
    if (bad == 0) {
        std::printf("PASS policy & fail-closed guards (is_apple10=%d)\n", int(is_a10));
    }
    return bad;
}

int check_compile_bf16_up_pipeline() {
    std::string err;
    const auto& src = md::gr_a10_source();
    auto* pipe = md::pipeline("poly_gr_a10", src.c_str(), "poly_a10_gr_up_bf16_mpp", err, /*fast_math=*/true);
    if (!pipe || g::metal::max_threads(pipe) < 256u) {
        std::printf("FAIL compile poly_a10_gr_up_bf16_mpp: %s\n", err.c_str());
        return 1;
    }
    std::printf("PASS compile poly_a10_gr_up_bf16_mpp (max_threads=%u)\n", g::metal::max_threads(pipe));
    return 0;
}

// 2) Full Mixed GR parity matrix on Apple10:
//    Raw Q8_0 down + BF16 up AND repacked TileQ8_0_K8 down + BF16 up across:
//    rows in {1, 2, 3, 4, 6, 8, 12, 16, 24}, apply in {0, 1}, out_xq in {null, non-null},
//    separate_inject in {false, true}, compared against reference q4_gr_fused_read (flag OFF, raw Q8_0 down).
//    Also verifies q4_gr_fused_read rejects TileQ8_0_K8 w_down, has_inject=false (out_hc_),
//    out_xh exactness, use_cached_part_ss=true, DOWN_INJ_SIMT_K8=0 fallback, and SK_FUSE=1 coexistence.
int test_bf16_up_full_parity(g::Stream s) {
    int bad = 0;
    int checks = 0;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr float eps = 1e-6f;
    constexpr float kMaxAbsTol = 5e-3f;
    constexpr float kXqMaxAbsTol = 2e-2f;
    std::mt19937 rng(20261225u);

    auto wd_merged = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wd_only = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi_sep = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu_bf16 = make_bf16_weight(hc_lr, hc_dim, rng, 0.08f);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn) v += 1.0f;

    // Raw Q8_0 device buffers (unrepacked — used for reference q4_gr_fused_read AND raw Q8_0 gr_a10 tests)
    Buffer d_wd_m_raw(wd_merged.raw.size());
    Buffer d_wd_o_raw(wd_only.raw.size());
    Buffer d_wi_raw(wi_sep.raw.size());
    d_wd_m_raw.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_o_raw.put(wd_only.raw.data(), wd_only.raw.size());
    d_wi_raw.put(wi_sep.raw.data(), wi_sep.raw.size());

    // Repacked TileQ8_0_K8 device buffers (matching Qwen4::maybe_repack_planar_q8_k8: down/inj repacked, BF16 up untouched!)
    Buffer d_wd_m_k8(wd_merged.raw.size());
    Buffer d_wd_o_k8(wd_only.raw.size());
    Buffer d_wi_k8(wi_sep.raw.size());
    d_wd_m_k8.put(wd_merged.raw.data(), wd_merged.raw.size());
    d_wd_o_k8.put(wd_only.raw.data(), wd_only.raw.size());
    d_wi_k8.put(wi_sep.raw.data(), wi_sep.raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_wd_m_k8.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd_o_k8.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi_k8.ptr, hc_dim, hc, s);
    ck(g::stream_synchronize(s));

    ScopedPlanarPackReg reg_dm(d_wd_m_k8.ptr, wd_merged.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg reg_do(d_wd_o_k8.ptr, wd_only.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg reg_wi(d_wi_k8.ptr, wi_sep.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);

    // BF16 up weight (strictly untouched, PlanarPackFormat::None)
    Buffer d_wu(wu_bf16.raw.size());
    d_wu.put(wu_bf16.raw.data(), wu_bf16.raw.size());
    Buffer d_wn(wn);

    // Reference fused scratch
    const auto fsc = p::q4_gr_fused_scratch_size(n_embd, hc, hc_lr, 8);
    Buffer d_fpart(fsc.part_floats * sizeof(float));
    Buffer d_fssg(fsc.ssg_floats * sizeof(float));

    // Verify q4_gr_fused_read NEVER misreads TileQ8_0_K8 w_down (returns false safely)
    {
        Buffer d_r1(size_t(hc_dim) * sizeof(float));
        Buffer d_m1(size_t(n_embd) * sizeof(float));
        Buffer d_i1(size_t(hc) * sizeof(float));
        const bool rejected = !p::q4_gr_fused_read(
            kTypeQ8_0, d_wd_m_k8.ptr, 0, nullptr, true, kTypeBF16, d_wu.ptr,
            d_r1.as(), nullptr, nullptr, d_wn.as(),
            d_m1.as(), nullptr, d_i1.as(), d_fpart.as(), d_fssg.as(),
            n_embd, hc, hc_lr, 1, eps, s, nullptr);
        if (!rejected) {
            std::printf("FAIL safety: q4_gr_fused_read accepted TileQ8_0_K8 w_down!\n");
            ++bad;
        }
    }

    float worst_mix_abs = 0.0f;
    float worst_inj_abs = 0.0f;
    float worst_inj_rel = 0.0f;
    float worst_xq_abs = 0.0f;
    float worst_r_abs = 0.0f;

    constexpr int kRowList[] = {1, 2, 3, 4, 6, 8, 12, 16, 24};
    for (int rows : kRowList) {
        const size_t r_n = size_t(rows) * size_t(hc_dim);
        const size_t m_n = size_t(rows) * size_t(n_embd);
        const size_t i_n = size_t(rows) * size_t(hc);
        const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);

        auto r0 = rand_vec(r_n, rng, 0.9f);
        auto bo = rand_vec(m_n, rng, 0.5f);
        auto pinj = rand_vec(i_n, rng, 1.2f);
        Buffer d_bo(bo), d_pinj(pinj);

        for (bool apply : {false, true}) {
            for (bool sep_inj : {false, true}) {
                for (bool want_xq : {false, true}) {
                    // 1) Reference: q4_gr_fused_read with STRATA_METAL_GR_A10_BF16_UP=0 and raw Q8_0 down
                    p::metal_gr_a10_set_bf16_up_override(0);
                    Buffer d_r_ref(r0);
                    Buffer d_mix_ref(m_n * sizeof(float));
                    Buffer d_inj_ref(i_n * sizeof(float));
                    Buffer d_xq_ref(xq_b);
                    ck(g::memset_async(d_mix_ref.ptr, 0xFF, m_n * sizeof(float), s));
                    ck(g::memset_async(d_inj_ref.ptr, 0xA5, i_n * sizeof(float), s));
                    ck(g::memset_async(d_xq_ref.ptr, 0x5A, xq_b, s));

                    const bool ref_ok = p::q4_gr_fused_read(
                        kTypeQ8_0, sep_inj ? d_wd_o_raw.ptr : d_wd_m_raw.ptr,
                        sep_inj ? kTypeQ8_0 : 0, sep_inj ? d_wi_raw.ptr : nullptr,
                        /*has_inject=*/true,
                        kTypeBF16, d_wu.ptr,
                        d_r_ref.as(),
                        apply ? d_bo.as() : nullptr,
                        apply ? d_pinj.as() : nullptr,
                        d_wn.as(),
                        d_mix_ref.as(),
                        want_xq ? d_xq_ref.ptr : nullptr,
                        d_inj_ref.as(),
                        d_fpart.as(), d_fssg.as(),
                        n_embd, hc, hc_lr, rows, eps, s, nullptr);
                    if (!ref_ok) {
                        std::printf("FAIL ref q4_gr_fused_read returned false (rows=%d apply=%d sep=%d xq=%d)\n",
                                    rows, int(apply), int(sep_inj), int(want_xq));
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto ref_r = d_r_ref.read(r_n);
                    auto ref_mix = d_mix_ref.read(m_n);
                    auto ref_inj = d_inj_ref.read(i_n);
                    std::vector<float> ref_xq_f;
                    if (want_xq) {
                        auto ref_xq_raw = d_xq_ref.read<uint8_t>(xq_b);
                        bool ref_sum_ok = false;
                        ref_xq_f = dequant_q8_1(ref_xq_raw, ref_mix, ref_sum_ok);
                        if (!ref_sum_ok) {
                            std::printf("FAIL ref out_xq invalid Q8_1 block sum (rows=%d)\n", rows);
                            ++bad;
                        }
                    }

                    // 2) Candidate: metal_gr_a10_read with STRATA_METAL_GR_A10_BF16_UP=1 for BOTH raw Q8_0 & TileQ8_0_K8
                    for (bool use_k8 : {false, true}) {
                        p::metal_dense_a10_set_override(1);
                        p::metal_gr_a10_set_override(1);
                        p::metal_gr_a10_v3_set_override(1);
                        p::metal_gr_a10_v3_norm_set_override(1);
                        p::metal_gr_a10_set_v5_override(1);
                        p::metal_gr_a10_set_v5_gz2_override(1);
                        p::metal_gr_a10_set_down_inj_simt_k8_override(1);
                        p::metal_gr_a10_set_sk_fuse_override(1);  // verify SK_FUSE=1 + BF16_UP=1 coexist cleanly
                        p::metal_gr_a10_set_bf16_up_override(1);

                        Buffer d_r_got(r0);
                        Buffer d_mix_got(m_n * sizeof(float));
                        Buffer d_inj_got(i_n * sizeof(float));
                        Buffer d_xq_got(xq_b);
                        ck(g::memset_async(d_mix_got.ptr, 0xFF, m_n * sizeof(float), s));
                        ck(g::memset_async(d_inj_got.ptr, 0xA5, i_n * sizeof(float), s));
                        ck(g::memset_async(d_xq_got.ptr, 0x5A, xq_b, s));

                        const void* wd_ptr = use_k8 ? (sep_inj ? d_wd_o_k8.ptr : d_wd_m_k8.ptr)
                                                    : (sep_inj ? d_wd_o_raw.ptr : d_wd_m_raw.ptr);
                        const void* wi_ptr = sep_inj ? (use_k8 ? d_wi_k8.ptr : d_wi_raw.ptr) : nullptr;
                        void* xh_ptr = nullptr;
                        const bool want_xh = !want_xq;

                        const bool got_ok = p::metal_gr_a10_read(
                            kTypeQ8_0, wd_ptr,
                            sep_inj ? kTypeQ8_0 : 0, wi_ptr,
                            /*has_inject=*/true,
                            kTypeBF16, d_wu.ptr,
                            d_r_got.as(),
                            apply ? d_bo.as() : nullptr,
                            apply ? d_pinj.as() : nullptr,
                            d_wn.as(),
                            d_mix_got.as(),
                            d_inj_got.as(),
                            want_xh ? &xh_ptr : nullptr,
                            n_embd, hc, hc_lr, rows, eps, s,
                            /*use_cached_part_ss=*/false,
                            want_xq ? d_xq_got.ptr : nullptr);
                        if (!got_ok || (want_xh && xh_ptr == nullptr)) {
                            std::printf("FAIL got metal_gr_a10_read returned false (k8=%d rows=%d apply=%d sep=%d xq=%d)\n",
                                        int(use_k8), rows, int(apply), int(sep_inj), int(want_xq));
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));

                        auto got_r = d_r_got.read(r_n);
                        auto got_mix = d_mix_got.read(m_n);
                        auto got_inj = d_inj_got.read(i_n);

                        if (!apply) {
                            if (std::memcmp(got_r.data(), r0.data(), r_n * sizeof(float)) != 0) {
                                std::printf("FAIL r_io mutated when apply=0 (k8=%d rows=%d sep=%d xq=%d)\n",
                                            int(use_k8), rows, int(sep_inj), int(want_xq));
                                ++bad;
                            }
                        } else {
                            auto er = eval_err(got_r, ref_r);
                            worst_r_abs = std::max(worst_r_abs, er.max_abs);
                            if (!er.finite || er.max_abs >= kMaxAbsTol) {
                                std::printf("FAIL r_io mismatch (k8=%d rows=%d sep=%d xq=%d): max_abs=%.3e\n",
                                            int(use_k8), rows, int(sep_inj), int(want_xq), er.max_abs);
                                ++bad;
                            }
                        }

                        auto em = eval_err(got_mix, ref_mix);
                        auto ei = eval_err(got_inj, ref_inj);
                        worst_mix_abs = std::max(worst_mix_abs, em.max_abs);
                        worst_inj_abs = std::max(worst_inj_abs, ei.max_abs);
                        worst_inj_rel = std::max(worst_inj_rel, ei.rel_err);
                        if (!em.finite || em.max_abs >= kMaxAbsTol || em.rel_err >= 3e-3f) {
                            std::printf("FAIL out_mixed mismatch (k8=%d rows=%d apply=%d sep=%d xq=%d): max_abs=%.3e rel=%.3e\n",
                                        int(use_k8), rows, int(apply), int(sep_inj), int(want_xq), em.max_abs, em.rel_err);
                            ++bad;
                        }
                        if (!inj_err_ok(ei, kMaxAbsTol, 2e-3f)) {
                            std::printf("FAIL out_inj mismatch (k8=%d rows=%d apply=%d sep=%d xq=%d): max_abs=%.3e rel=%.3e max_ref=%.3e\n",
                                        int(use_k8), rows, int(apply), int(sep_inj), int(want_xq), ei.max_abs, ei.rel_err, ei.max_ref);
                            ++bad;
                        }

                        if (want_xh) {
                            std::vector<uint16_t> got_xh(m_n);
                            ck(g::memcpy_sync(got_xh.data(), xh_ptr, m_n * sizeof(uint16_t), g::kDeviceToHost));
                            for (size_t i = 0; i < m_n; ++i) {
                                const uint16_t exp_u16 = ggml_fp32_to_fp16(std::clamp(got_mix[i], -65504.0f, 65504.0f));
                                if (got_xh[i] != exp_u16) {
                                    std::printf("FAIL out_xh mismatch (k8=%d rows=%d apply=%d sep=%d) at %zu\n",
                                                int(use_k8), rows, int(apply), int(sep_inj), i);
                                    ++bad;
                                    break;
                                }
                            }
                        }

                        if (want_xq) {
                            auto got_xq_raw = d_xq_got.read<uint8_t>(xq_b);
                            bool got_sum_ok = false;
                            auto got_xq_f = dequant_q8_1(got_xq_raw, got_mix, got_sum_ok);
                            auto exq_ref = eval_err(got_xq_f, ref_xq_f);
                            auto exq_mix = eval_err(got_xq_f, ref_mix);
                            worst_xq_abs = std::max(worst_xq_abs, std::max(exq_ref.max_abs, exq_mix.max_abs));
                            if (!got_sum_ok || !exq_ref.finite || exq_ref.max_abs >= kXqMaxAbsTol ||
                                !exq_mix.finite || exq_mix.max_abs >= kXqMaxAbsTol) {
                                std::printf("FAIL out_xq mismatch (k8=%d rows=%d apply=%d sep=%d): sum_ok=%d vs_ref=%.3e vs_mix=%.3e\n",
                                            int(use_k8), rows, int(apply), int(sep_inj),
                                            int(got_sum_ok), exq_ref.max_abs, exq_mix.max_abs);
                                ++bad;
                            }
                        }

                        if (!md::gr_a10_down_arrive_all_zero()) {
                            std::printf("FAIL down_arrive non-zero (k8=%d rows=%d)\n", int(use_k8), rows);
                            ++bad;
                        }
                        ++checks;
                    }
                }
            }
        }
    }

    // 3) Extra coverage: has_inject=false (out_hc_), use_cached_part_ss=true, DOWN_INJ_SIMT_K8=0 (v5 down + bf16 up),
    //    and small hc_lr=32 (n_blks=1, where ks=0 has empty K-range).
    {
        p::metal_dense_a10_set_override(1);
        p::metal_gr_a10_set_override(1);
        p::metal_gr_a10_v3_set_override(1);
        p::metal_gr_a10_v3_norm_set_override(1);
        p::metal_gr_a10_set_v5_override(1);
        p::metal_gr_a10_set_v5_gz2_override(1);
        p::metal_gr_a10_set_bf16_up_override(1);

        for (int rows : {1, 8, 24}) {
            const size_t r_n = size_t(rows) * size_t(hc_dim);
            const size_t m_n = size_t(rows) * size_t(n_embd);
            const size_t i_n = size_t(rows) * size_t(hc);
            constexpr int n_used = 4;
            auto r0 = rand_vec(r_n, rng, 0.9f);
            auto sh_fo = rand_vec(m_n, rng, 0.4f);
            auto sg = rand_vec(size_t(rows), rng, 1.0f);
            auto moe_d = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.3f);
            auto moe_w = rand_vec(size_t(rows) * size_t(n_used), rng, 0.4f);
            auto pinj = rand_vec(i_n, rng, 1.1f);

            // (a) has_inject=false + DOWN_INJ_SIMT_K8=0 (v5_q8_k8 down + bf16_up_mpp)
            p::metal_gr_a10_set_down_inj_simt_k8_override(0);
            {
                Buffer d_r_ref(r0), d_r_got(r0);
                Buffer d_mix_ref(m_n * sizeof(float)), d_mix_got(m_n * sizeof(float));
                const bool ok_ref = p::q4_gr_fused_read(
                    kTypeQ8_0, d_wd_o_raw.ptr, 0, nullptr, /*has_inject=*/false,
                    kTypeBF16, d_wu.ptr, d_r_ref.as(), nullptr, nullptr, d_wn.as(),
                    d_mix_ref.as(), nullptr, nullptr, d_fpart.as(), d_fssg.as(),
                    n_embd, hc, hc_lr, rows, eps, s, nullptr);
                void* xh_ptr = nullptr;
                const bool ok_got = p::metal_gr_a10_read(
                    kTypeQ8_0, d_wd_o_k8.ptr, 0, nullptr, /*has_inject=*/false,
                    kTypeBF16, d_wu.ptr, d_r_got.as(), nullptr, nullptr, d_wn.as(),
                    d_mix_got.as(), nullptr, &xh_ptr,
                    n_embd, hc, hc_lr, rows, eps, s, false, nullptr);
                ck(g::stream_synchronize(s));
                auto em = eval_err(d_mix_got.read(m_n), d_mix_ref.read(m_n));
                if (!ok_ref || !ok_got || !xh_ptr || !em.finite || em.max_abs >= kMaxAbsTol ||
                    !md::gr_a10_down_arrive_all_zero()) {
                    std::printf("FAIL no_inj v5_k8+bf16_up (rows=%d): ok=%d/%d max_abs=%.3e\n",
                                rows, int(ok_ref), int(ok_got), em.max_abs);
                    ++bad;
                }
                ++checks;
            }

            // (b) use_cached_part_ss=true (metal_gr_a10_moe_combine_gr_write_ss -> metal_gr_a10_read)
            p::metal_gr_a10_set_down_inj_simt_k8_override(1);
            {
                Buffer d_sh(sh_fo), d_sg(sg), d_md(moe_d), d_mw(moe_w), d_pinj(pinj);
                Buffer d_r_got(r0);
                Buffer d_mix_got(m_n * sizeof(float)), d_inj_got(i_n * sizeof(float));
                const bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                    d_r_got.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), d_pinj.as(),
                    nullptr, 0, n_embd, n_used, hc, rows, s);
                ck(g::stream_synchronize(s));
                auto r_after = d_r_got.read(r_n);

                void* xh_ptr = nullptr;
                const bool ok_got = ok_ss && p::metal_gr_a10_read(
                    kTypeQ8_0, d_wd_m_k8.ptr, 0, nullptr, /*has_inject=*/true,
                    kTypeBF16, d_wu.ptr, d_r_got.as(), nullptr, nullptr, d_wn.as(),
                    d_mix_got.as(), d_inj_got.as(), &xh_ptr,
                    n_embd, hc, hc_lr, rows, eps, s, /*use_cached_part_ss=*/true, nullptr);

                Buffer d_r_ref(r_after);
                Buffer d_mix_ref(m_n * sizeof(float)), d_inj_ref(i_n * sizeof(float));
                const bool ok_ref = p::q4_gr_fused_read(
                    kTypeQ8_0, d_wd_m_raw.ptr, 0, nullptr, /*has_inject=*/true,
                    kTypeBF16, d_wu.ptr, d_r_ref.as(), nullptr, nullptr, d_wn.as(),
                    d_mix_ref.as(), nullptr, d_inj_ref.as(), d_fpart.as(), d_fssg.as(),
                    n_embd, hc, hc_lr, rows, eps, s, nullptr);
                ck(g::stream_synchronize(s));
                auto em = eval_err(d_mix_got.read(m_n), d_mix_ref.read(m_n));
                auto ei = eval_err(d_inj_got.read(i_n), d_inj_ref.read(i_n));
                if (!ok_got || !ok_ref || !xh_ptr || !em.finite || em.max_abs >= kMaxAbsTol ||
                    !inj_err_ok(ei, kMaxAbsTol, 2e-3f)) {
                    std::printf("FAIL cached_part_ss+bf16_up (rows=%d): ok=%d/%d mix=%.3e inj=%.3e (rel=%.3e)\n",
                                rows, int(ok_got), int(ok_ref), em.max_abs, ei.max_abs, ei.rel_err);
                    ++bad;
                }
                ++checks;
            }
        }

        // (c) Small hc_lr=32 (n_blks=1, where ks=0 has empty K-half) vs FP64 reference
        {
            constexpr int sm_embd = 512;
            constexpr int sm_hc_dim = hc * sm_embd;
            constexpr int sm_lr = 32;
            constexpr int sm_rows = 6;
            auto wd_sm = make_q8_weight(sm_hc_dim, sm_lr + hc, rng, 0.08f);
            auto wu_sm = make_bf16_weight(sm_lr, sm_hc_dim, rng, 0.08f);
            auto wn_sm = rand_vec(size_t(sm_hc_dim), rng, 0.25f);
            for (float& v : wn_sm) v += 1.0f;
            auto r_sm = rand_vec(size_t(sm_rows) * size_t(sm_hc_dim), rng, 0.8f);

            Buffer d_wd_sm(wd_sm.raw.size()), d_wu_sm(wu_sm.raw.size()), d_wn_sm(wn_sm), d_r_sm(r_sm);
            d_wd_sm.put(wd_sm.raw.data(), wd_sm.raw.size());
            d_wu_sm.put(wu_sm.raw.data(), wu_sm.raw.size());
            Buffer d_mix_sm(size_t(sm_rows) * size_t(sm_embd) * sizeof(float));
            Buffer d_inj_sm(size_t(sm_rows) * size_t(hc) * sizeof(float));

            const bool ok_sm = p::metal_gr_a10_read(
                kTypeQ8_0, d_wd_sm.ptr, 0, nullptr, true,
                kTypeBF16, d_wu_sm.ptr, d_r_sm.as(), nullptr, nullptr, d_wn_sm.as(),
                d_mix_sm.as(), d_inj_sm.as(), nullptr,
                sm_embd, hc, sm_lr, sm_rows, eps, s, false, nullptr);
            ck(g::stream_synchronize(s));

            std::vector<float> ref_r, ref_i, ref_m;
            run_fp64_gr_ref(r_sm, {}, {}, wn_sm, wd_sm.fp32, {}, wu_sm.fp32,
                            false, true, false, sm_embd, hc, sm_lr, sm_rows, eps,
                            ref_r, ref_i, ref_m);
            auto em = eval_err(d_mix_sm.read(ref_m.size()), ref_m);
            auto ei = eval_err(d_inj_sm.read(ref_i.size()), ref_i);
            if (!ok_sm || !em.finite || em.max_abs >= kMaxAbsTol || !inj_err_ok(ei, kMaxAbsTol, 2e-3f)) {
                std::printf("FAIL small hc_lr=32 bf16_up: ok=%d mix=%.3e inj=%.3e (rel=%.3e)\n",
                            int(ok_sm), em.max_abs, ei.max_abs, ei.rel_err);
                ++bad;
            }
            ++checks;
        }
    }

    reset_overrides();
    if (bad == 0) {
        std::printf("PASS Apple10 Mixed GR (Q8_0/TileQ8_0_K8 down + BF16 up) parity (%d cases, "
                    "worst_mix=%.3e worst_inj=%.3e/rel=%.3e worst_xq=%.3e worst_r=%.3e)\n",
                    checks, worst_mix_abs, worst_inj_abs, worst_inj_rel, worst_xq_abs, worst_r_abs);
    }
    return bad;
}

// 3) Extreme-value test: large BF16 weights (> FP16 max 65504), saturating sigmoid (+/-80),
//    and all-zero row in the same batch -> 0 NaNs, 0 Infs, matches clamped FP64 reference.
int test_bf16_up_extreme_values(g::Stream s) {
    int bad = 0;
    constexpr int n_embd = 512;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int rows = 8;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(77777u);

    auto wd = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.4f);
    auto wu_src = rand_vec(size_t(hc_dim) * size_t(hc_lr), rng, 2.0f);
    // Inject extreme BF16 weights exceeding FP16 max (+/-65504) to verify clamping produces 0 Infs/NaNs
    wu_src[0] = 1.0e10f;
    wu_src[1] = -1.0e10f;
    wu_src[hc_lr + 7] = 2.0e5f;
    wu_src[2 * hc_lr + 13] = -2.0e5f;
    auto wu = make_bf16_weight_from_vec(wu_src);
    auto wn = rand_vec(size_t(hc_dim), rng, 0.5f);
    for (float& v : wn) v += 1.0f;

    auto r0 = rand_vec(size_t(rows) * size_t(hc_dim), rng, 5.0f);
    // Row 0 all-zero, row 1 very large positive, row 2 very large negative
    std::fill(r0.begin(), r0.begin() + hc_dim, 0.0f);
    for (int i = 0; i < hc_dim; ++i) {
        r0[size_t(1) * size_t(hc_dim) + size_t(i)] = 200.0f;
        r0[size_t(2) * size_t(hc_dim) + size_t(i)] = -200.0f;
    }

    Buffer d_wd(wd.raw.size()), d_wu(wu.raw.size()), d_wn(wn), d_r(r0);
    d_wd.put(wd.raw.data(), wd.raw.size());
    d_wu.put(wu.raw.data(), wu.raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_wd.ptr, hc_dim, hc_lr + hc, s);
    ck(g::stream_synchronize(s));
    ScopedPlanarPackReg reg_wd(d_wd.ptr, wd.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);

    const size_t m_n = size_t(rows) * size_t(n_embd);
    const size_t i_n = size_t(rows) * size_t(hc);
    const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);
    Buffer d_mix(m_n * sizeof(float)), d_inj(i_n * sizeof(float)), d_xq(xq_b);

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(1);
    p::metal_gr_a10_set_bf16_up_override(1);

    void* xh_ptr = nullptr;
    const bool ok = p::metal_gr_a10_read(
        kTypeQ8_0, d_wd.ptr, 0, nullptr, true,
        kTypeBF16, d_wu.ptr, d_r.as(), nullptr, nullptr, d_wn.as(),
        d_mix.as(), d_inj.as(), &xh_ptr,
        n_embd, hc, hc_lr, rows, eps, s, false, d_xq.ptr);
    ck(g::stream_synchronize(s));

    std::vector<float> ref_r, ref_i, ref_m;
    run_fp64_gr_ref(r0, {}, {}, wn, wd.fp32, {}, wu.fp32,
                    false, true, false, n_embd, hc, hc_lr, rows, eps,
                    ref_r, ref_i, ref_m);

    auto got_m = d_mix.read(m_n);
    auto got_i = d_inj.read(i_n);
    auto got_xq_raw = d_xq.read<uint8_t>(xq_b);
    bool xq_sum_ok = false;
    auto got_xq_f = dequant_q8_1(got_xq_raw, got_m, xq_sum_ok);
    bool xq_finite = xq_sum_ok;
    for (float v : got_xq_f) {
        if (!std::isfinite(v)) {
            xq_finite = false;
            break;
        }
    }

    auto em = eval_err(got_m, ref_m);
    auto ei = eval_err(got_i, ref_i);
    if (!ok || !xh_ptr || !em.finite || em.rel_err >= 5e-3f || !ei.finite || ei.rel_err >= 5e-3f || !xq_finite) {
        std::printf("FAIL extreme values: ok=%d mix_fin=%d mix_rel=%.3e inj_fin=%d inj_rel=%.3e xq_ok=%d\n",
                    int(ok), int(em.finite), em.rel_err, int(ei.finite), ei.rel_err, int(xq_finite));
        ++bad;
    }

    reset_overrides();
    if (bad == 0) {
        std::printf("PASS Apple10 Mixed GR extreme values (0 NaNs/Infs, mix_rel=%.3e inj_rel=%.3e)\n",
                    em.rel_err, ei.rel_err);
    }
    return bad;
}

// 4) Metal ICB Graph capture & 3x bitwise-identical replay (TileQ8_0_K8 down + BF16 up, with out_xq & out_xh).
int test_bf16_up_icb_replay(g::Stream s, bool with_moe_ss, int rows) {
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int hc_dim = hc * n_embd;
    constexpr int n_used = 4;
    constexpr float eps = 1e-6f;

    p::metal_dense_a10_set_override(1);
    p::metal_gr_a10_set_override(1);
    p::metal_gr_a10_v3_set_override(1);
    p::metal_gr_a10_v3_norm_set_override(1);
    p::metal_gr_a10_set_v5_override(1);
    p::metal_gr_a10_set_v5_gz2_override(1);
    p::metal_gr_a10_set_down_inj_simt_k8_override(1);
    p::metal_gr_a10_set_bf16_up_override(1);
    p::warm_gr_a10_pipelines();

    std::mt19937 rng(98765u + uint32_t(with_moe_ss) * 101u + uint32_t(rows) * 17u);
    auto wd0 = make_q8_weight(hc_dim, hc_lr + hc, rng, 0.08f);
    auto wu0 = make_bf16_weight(hc_lr, hc_dim, rng, 0.08f);
    auto wd1 = make_q8_weight(hc_dim, hc_lr, rng, 0.08f);
    auto wi1 = make_q8_weight(hc_dim, hc, rng, 0.08f);
    auto wu1 = make_bf16_weight(hc_lr, hc_dim, rng, 0.08f);

    Buffer d_wd0(wd0.raw.size()), d_wu0(wu0.raw.size());
    Buffer d_wd1(wd1.raw.size()), d_wi1(wi1.raw.size()), d_wu1(wu1.raw.size());
    d_wd0.put(wd0.raw.data(), wd0.raw.size());
    d_wu0.put(wu0.raw.data(), wu0.raw.size());
    d_wd1.put(wd1.raw.data(), wd1.raw.size());
    d_wi1.put(wi1.raw.data(), wi1.raw.size());
    d_wu1.put(wu1.raw.data(), wu1.raw.size());

    p::repack_q8_0_to_k8_inplace_gpu(d_wd0.ptr, hc_dim, hc_lr + hc, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wd1.ptr, hc_dim, hc_lr, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_wi1.ptr, hc_dim, hc, s);
    ck(g::stream_synchronize(s));

    ScopedPlanarPackReg r0_reg(d_wd0.ptr, wd0.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr + hc);
    ScopedPlanarPackReg r2_reg(d_wd1.ptr, wd1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc_lr);
    ScopedPlanarPackReg r3_reg(d_wi1.ptr, wi1.raw.size(), p::PlanarPackFormat::Q8_0_K8, hc_dim, hc);

    auto wn0 = rand_vec(size_t(hc_dim), rng, 0.25f);
    auto wn1 = rand_vec(size_t(hc_dim), rng, 0.25f);
    for (float& v : wn0) v += 1.0f;
    for (float& v : wn1) v += 1.0f;
    Buffer d_wn0(wn0), d_wn1(wn1);

    const size_t r_elems = size_t(rows) * size_t(hc_dim);
    const size_t m_elems = size_t(rows) * size_t(n_embd);
    const size_t i_elems = size_t(rows) * size_t(hc);
    const size_t xq_b = k::native_q8_1_bytes(n_embd, rows);

    auto r0 = rand_vec(r_elems, rng, 0.9f);
    auto ao = rand_vec(m_elems, rng, 0.5f);
    auto sh = rand_vec(m_elems, rng, 0.4f);
    auto sg = rand_vec(size_t(rows), rng, 1.0f);
    auto md_v = rand_vec(size_t(rows) * size_t(n_used) * size_t(n_embd), rng, 0.3f);
    auto mw_v = rand_vec(size_t(rows) * size_t(n_used), rng, 0.4f);

    Buffer d_ao(ao), d_sh(sh), d_sg(sg), d_md(md_v), d_mw(mw_v);
    Buffer d_r_dir(r0), d_r_grp(r0);
    Buffer d_mix_dir(m_elems * sizeof(float)), d_mix_grp(m_elems * sizeof(float));
    Buffer d_inja_dir(i_elems * sizeof(float)), d_inja_grp(i_elems * sizeof(float));
    Buffer d_injf_dir(i_elems * sizeof(float)), d_injf_grp(i_elems * sizeof(float));
    Buffer d_xq_dir(xq_b), d_xq_grp(xq_b);

    void* xh_dir = nullptr;
    void* xh_grp = nullptr;
    auto run_chain = [&](Buffer& dr, Buffer& dmix, Buffer& dinja, Buffer& dinjf, Buffer& dxq, void** xh_out) -> bool {
        void* x0 = nullptr;
        void* x1 = nullptr;
        bool ok1 = p::metal_gr_a10_read(kTypeQ8_0, d_wd0.ptr, 0, nullptr, true, kTypeBF16, d_wu0.ptr,
                                        dr.as(), nullptr, nullptr, d_wn0.as(),
                                        dmix.as(), dinja.as(), &x0,
                                        n_embd, hc, hc_lr, rows, eps, s, false, nullptr);
        bool ok2 = p::metal_gr_a10_read(kTypeQ8_0, d_wd1.ptr, kTypeQ8_0, d_wi1.ptr, true, kTypeBF16, d_wu1.ptr,
                                        dr.as(), d_ao.as(), dinja.as(), d_wn1.as(),
                                        dmix.as(), dinjf.as(), &x1,
                                        n_embd, hc, hc_lr, rows, eps, s, false, dxq.ptr);
        bool ok3 = false;
        if (with_moe_ss) {
            bool ok_ss = p::metal_gr_a10_moe_combine_gr_write_ss(
                dr.as(), d_sh.as(), d_sg.as(), d_md.as(), d_mw.as(), dinjf.as(),
                nullptr, 0, n_embd, n_used, hc, rows, s);
            ok3 = ok_ss && p::metal_gr_a10_read(kTypeQ8_0, d_wd0.ptr, 0, nullptr, true, kTypeBF16, d_wu0.ptr,
                                                dr.as(), nullptr, nullptr, d_wn0.as(),
                                                dmix.as(), dinja.as(), xh_out,
                                                n_embd, hc, hc_lr, rows, eps, s, true, dxq.ptr);
        } else {
            ok3 = p::metal_gr_a10_read(kTypeQ8_0, d_wd0.ptr, 0, nullptr, true, kTypeBF16, d_wu0.ptr,
                                       dr.as(), d_sh.as(), dinjf.as(), d_wn0.as(),
                                       dmix.as(), dinja.as(), xh_out,
                                       n_embd, hc, hc_lr, rows, eps, s, false, dxq.ptr);
        }
        return ok1 && ok2 && ok3 && x0 != nullptr && x1 != nullptr && *xh_out != nullptr;
    };

    int bad = 0;
    ck(g::memset_async(d_mix_dir.ptr, 0xFF, m_elems * sizeof(float), s));
    ck(g::memset_async(d_xq_dir.ptr, 0x5A, xq_b, s));
    if (!run_chain(d_r_dir, d_mix_dir, d_inja_dir, d_injf_dir, d_xq_dir, &xh_dir)) {
        std::printf("FAIL ICB replay (bf16_up ss=%d rows=%d): eager failed\n", int(with_moe_ss), rows);
        bad = 1;
    } else {
        ck(g::stream_synchronize(s));
        auto eager_r = d_r_dir.read(r_elems);
        auto eager_mix = d_mix_dir.read(m_elems);
        auto eager_inja = d_inja_dir.read(i_elems);
        auto eager_injf = d_injf_dir.read(i_elems);
        auto eager_xq = d_xq_dir.read<uint8_t>(xq_b);
        std::vector<uint16_t> eager_xh(m_elems);
        ck(g::memcpy_sync(eager_xh.data(), xh_dir, m_elems * sizeof(uint16_t), g::kDeviceToHost));

        g::Graph gr{};
        ck(g::begin_capture(s));
        const bool cap_ok = run_chain(d_r_grp, d_mix_grp, d_inja_grp, d_injf_grp, d_xq_grp, &xh_grp);
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL ICB replay (bf16_up ss=%d rows=%d): capture failed\n", int(with_moe_ss), rows);
            bad = 1;
        } else {
            Buffer d_r_zero(with_moe_ss ? r_elems * sizeof(float) : 64u);
            Buffer d_sh_zero(with_moe_ss ? m_elems * sizeof(float) : 64u);
            Buffer d_sg_zero(with_moe_ss ? size_t(rows) * sizeof(float) : 64u);
            Buffer d_md_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float) : 64u);
            Buffer d_mw_zero(with_moe_ss ? size_t(rows) * size_t(n_used) * sizeof(float) : 64u);
            Buffer d_pinj_zero(with_moe_ss ? i_elems * sizeof(float) : 64u);
            if (with_moe_ss) {
                ck(g::memset_async(d_sh_zero.ptr, 0, m_elems * sizeof(float), s));
                ck(g::memset_async(d_sg_zero.ptr, 0, size_t(rows) * sizeof(float), s));
                ck(g::memset_async(d_md_zero.ptr, 0, size_t(rows) * size_t(n_used) * size_t(n_embd) * sizeof(float), s));
                ck(g::memset_async(d_mw_zero.ptr, 0, size_t(rows) * size_t(n_used) * sizeof(float), s));
                ck(g::memset_async(d_pinj_zero.ptr, 0, i_elems * sizeof(float), s));
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                if (with_moe_ss) {
                    ck(g::memset_async(d_r_zero.ptr, 0, r_elems * sizeof(float), s));
                    if (!p::metal_gr_a10_moe_combine_gr_write_ss(
                            d_r_zero.as(), d_sh_zero.as(), d_sg_zero.as(), d_md_zero.as(), d_mw_zero.as(),
                            d_pinj_zero.as(), nullptr, 0, n_embd, n_used, hc, rows, s)) {
                        std::printf("FAIL ICB replay (bf16_up ss=1 rows=%d) rep=%d: part_ss clobber failed\n",
                                    rows, rep);
                        ++bad;
                    }
                }
                d_r_grp.put(r0.data(), r_elems * sizeof(float));
                ck(g::memset_async(d_mix_grp.ptr, 0xFF, m_elems * sizeof(float), s));
                ck(g::memset_async(d_inja_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_injf_grp.ptr, 0xFF, i_elems * sizeof(float), s));
                ck(g::memset_async(d_xq_grp.ptr, 0x5A, xq_b, s));
                ck(g::memset_async(xh_grp, 0xFF, m_elems * sizeof(uint16_t), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));

                auto got_r = d_r_grp.read(r_elems);
                auto got_mix = d_mix_grp.read(m_elems);
                auto got_inja = d_inja_grp.read(i_elems);
                auto got_injf = d_injf_grp.read(i_elems);
                auto got_xq = d_xq_grp.read<uint8_t>(xq_b);
                std::vector<uint16_t> got_xh(m_elems);
                ck(g::memcpy_sync(got_xh.data(), xh_grp, m_elems * sizeof(uint16_t), g::kDeviceToHost));

                if (std::memcmp(got_r.data(), eager_r.data(), r_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_mix.data(), eager_mix.data(), m_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_inja.data(), eager_inja.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_injf.data(), eager_injf.data(), i_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_xq.data(), eager_xq.data(), xq_b) != 0 ||
                    std::memcmp(got_xh.data(), eager_xh.data(), m_elems * sizeof(uint16_t)) != 0) {
                    std::printf("FAIL ICB replay (bf16_up ss=%d rows=%d) rep=%d: not bitwise identical to eager\n",
                                int(with_moe_ss), rows, rep);
                    ++bad;
                }
            }
            if (!md::gr_a10_down_arrive_all_zero()) {
                std::printf("FAIL ICB replay (bf16_up ss=%d rows=%d): down_arrive non-zero\n",
                            int(with_moe_ss), rows);
                ++bad;
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    reset_overrides();
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay (bf16_up, ss=%d, rows=%d, bitwise identical)\n",
                    int(with_moe_ss), rows);
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("gr_a10_bf16_parity: is_apple10=%d, optimize=%d, bf16_up_flag=%d\n",
                int(is_a10), int(g::metal::optimize()), int(md::gr_a10_bf16_up_flag_on()));

    int bad = 0;
    // Run policy, Default-OFF, and fail-closed checks FIRST before compiling BF16 up pipelines.
    bad += check_policy_and_guards(is_a10, s);

    if (is_a10) {
        bad += check_compile_bf16_up_pipeline();
        bad += test_bf16_up_full_parity(s);
        bad += test_bf16_up_extreme_values(s);
        for (int rows : {4, 8, 16, 24}) {
            bad += test_bf16_up_icb_replay(s, /*with_moe_ss=*/false, rows);
            bad += test_bf16_up_icb_replay(s, /*with_moe_ss=*/true, rows);
        }
    }

    ck(g::stream_destroy(s));
    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
