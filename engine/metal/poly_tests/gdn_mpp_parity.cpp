// metal/poly_tests/gdn_mpp_parity.cpp - numerical parity, multi-chunk recurrence drift (4K/16K),
// adversarial scaling, snapshot fallback, and default-OFF bit-exactness checks for
// Apple10 Metal 4 tensor-core GDN prefill (recurrent_mpp.metal).
#include "test_utils.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"
#include "../../src/poly/qwen4_kernels.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"

#include <Metal/Metal.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::poly::metal_detail {
void set_gdn_mpp_mode(int mode, bool force);
void set_gdn_mpp_strip(int strip_rows);
void set_gdn_mpp_fuse_norm(int mode);
int get_gdn_mpp_strip();
bool get_gdn_mpp_fuse_norm();
}

namespace p = strata::poly;

namespace {

constexpr int kDim = 128;
constexpr float kEps = 1e-5f;

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    std::string s;
    for (const char* q = v; *q; ++q) s.push_back(char(std::tolower(static_cast<unsigned char>(*q))));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return uint32_t((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float uni() { return float(next_u32() & 0x00FFFFFFu) / float(0x01000000u); }
    float sym() { return uni() * 2.0f - 1.0f; }
};

struct ErrStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel_l2 = 0.0;
    double max_rel = 0.0;
    size_t nonfinite = 0;
};

ErrStats compute_err(const float* got, const float* ref, size_t n) {
    ErrStats e;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++e.nonfinite;
            continue;
        }
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        const double r = std::fabs(double(ref[i]));
        se += d * d;
        sr += double(ref[i]) * double(ref[i]);
        e.max_abs = std::max(e.max_abs, d);
        e.max_ref = std::max(e.max_ref, r);
    }
    e.rel_l2 = std::sqrt(se / std::max(sr, 1e-30));
    e.max_rel = e.max_abs / std::max(e.max_ref, 1e-30);
    return e;
}

ErrStats compute_err_d(const float* got, const double* ref, size_t n) {
    ErrStats e;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++e.nonfinite;
            continue;
        }
        const double d = std::fabs(double(got[i]) - ref[i]);
        const double r = std::fabs(ref[i]);
        se += d * d;
        sr += ref[i] * ref[i];
        e.max_abs = std::max(e.max_abs, d);
        e.max_ref = std::max(e.max_ref, r);
    }
    e.rel_l2 = std::sqrt(se / std::max(sr, 1e-30));
    e.max_rel = e.max_abs / std::max(e.max_ref, 1e-30);
    return e;
}

// CPU FP64 reference on a selected subset of heads; updates state_ref (size check_heads.size() * dim * dim)
// in place and writes out_ref (size rows * check_heads.size() * dim).
void cpu_gdn_ref_heads(const std::vector<float>& qkv_in, const std::vector<float>& alpha_in,
                       const std::vector<float>& beta_in, const std::vector<float>& dt,
                       const std::vector<float>& a_decay, const std::vector<float>& z,
                       const std::vector<float>& norm, int heads, int keys, int rows,
                       bool sigmoid_gate, const std::vector<int>& check_heads,
                       std::vector<double>& state_ref, std::vector<double>& out_ref) {
    const size_t row_n = size_t(2 * keys + heads) * kDim;
    const size_t nh = check_heads.size();
    out_ref.assign(size_t(rows) * nh * kDim, 0.0);

    std::vector<double> qn(size_t(keys) * kDim), kn(size_t(keys) * kDim);
    std::vector<double> o_tmp(kDim);

    for (int r = 0; r < rows; ++r) {
        const float* x = qkv_in.data() + size_t(r) * row_n;
        for (int hk = 0; hk < keys; ++hk) {
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < kDim; ++i) {
                const double qv = x[hk * kDim + i];
                const double kv = x[(keys + hk) * kDim + i];
                qs += qv * qv;
                ks += kv * kv;
            }
            const double qi = 1.0 / (std::sqrt(qs + double(kEps)) * std::sqrt(double(kDim)));
            const double ki = 1.0 / std::sqrt(ks + double(kEps));
            for (int i = 0; i < kDim; ++i) {
                qn[hk * kDim + i] = double(x[hk * kDim + i]) * qi;
                kn[hk * kDim + i] = double(x[(keys + hk) * kDim + i]) * ki;
            }
        }
        for (size_t hi = 0; hi < nh; ++hi) {
            const int h = check_heads[hi];
            const int hk = h % keys;
            const double g_arg = double(alpha_in[size_t(r) * heads + h]) + double(dt[h]);
            const double sp = g_arg > 20.0 ? g_arg : std::log1p(std::exp(g_arg));
            // Match float32 underflow of exp() to 0.0f when decay is driven to 0.
            const double decay = double(float(std::exp(sp * double(a_decay[h]))));
            const double bt = 1.0 / (1.0 + std::exp(-double(beta_in[size_t(r) * heads + h])));
            const float* v = x + size_t(2 * keys + h) * kDim;
            const double* q = qn.data() + size_t(hk) * kDim;
            const double* k = kn.data() + size_t(hk) * kDim;

            double ss = 0.0;
            for (int j = 0; j < kDim; ++j) {
                double* col = state_ref.data() + (hi * kDim + size_t(j)) * kDim;
                double sk = 0.0;
                for (int i = 0; i < kDim; ++i) sk += col[i] * decay * k[i];
                const double d = (double(v[j]) - sk) * bt;
                double o = 0.0;
                for (int i = 0; i < kDim; ++i) {
                    col[i] = col[i] * decay + k[i] * d;
                    o += col[i] * q[i];
                }
                o_tmp[j] = o;
                ss += o * o;
            }
            const double inv = 1.0 / std::sqrt(ss / double(kDim) + double(kEps));
            for (int j = 0; j < kDim; ++j) {
                const size_t z_at = (size_t(r) * heads + size_t(h)) * kDim + size_t(j);
                const double zv = double(z[z_at]);
                const double gate = sigmoid_gate ? (1.0 / (1.0 + std::exp(-zv)))
                                                 : (zv / (1.0 + std::exp(-zv)));
                out_ref[(size_t(r) * nh + hi) * kDim + size_t(j)] = o_tmp[j] * inv * double(norm[j]) * gate;
            }
        }
    }
}

void run_gpu_gdn(const std::vector<float>& qkv, const std::vector<float>& alpha,
                 const std::vector<float>& beta, const std::vector<float>& dt,
                 const std::vector<float>& a_decay, const std::vector<float>& state_in,
                 const std::vector<float>& z, const std::vector<float>& norm,
                 int heads, int keys, int rows, bool sigmoid_gate, g::Stream stream,
                 std::vector<float>& out_host, std::vector<float>& state_out,
                 std::vector<float>* qkv_out = nullptr, std::vector<float>* alpha_out = nullptr,
                 std::vector<float>* beta_out = nullptr) {
    Buffer dq(qkv), da(alpha), db(beta), ddt(dt), dad(a_decay), ds(state_in), dz(z), dn(norm);
    Buffer dout(size_t(rows) * size_t(heads) * kDim * sizeof(float));
    if (sigmoid_gate) {
        p::gdn_step_sigmoid(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(),
                            dout.as(), kDim, heads, keys, rows, kEps, stream);
    } else {
        p::gdn_step(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(),
                    dout.as(), kDim, heads, keys, rows, kEps, stream);
    }
    ck(g::stream_synchronize(stream));
    out_host = dout.read(size_t(rows) * size_t(heads) * kDim);
    state_out = ds.read(state_in.size());
    if (qkv_out) *qkv_out = dq.read(qkv.size());
    if (alpha_out) *alpha_out = da.read(alpha.size());
    if (beta_out) *beta_out = db.read(beta.size());
}

void fill_case(Rng& rng, int heads, int keys, int rows, float v_scale, float st_scale,
               std::vector<float>& qkv, std::vector<float>& alpha, std::vector<float>& beta,
               std::vector<float>& dt, std::vector<float>& a_decay, std::vector<float>& state,
               std::vector<float>& z, std::vector<float>& norm, bool realistic_mixed = false) {
    const size_t row_n = size_t(2 * keys + heads) * kDim;
    qkv.resize(size_t(rows) * row_n);
    for (int r = 0; r < rows; ++r) {
        float* row = qkv.data() + size_t(r) * row_n;
        for (int i = 0; i < 2 * keys * kDim; ++i) row[i] = rng.sym() * 1.2f;
        for (int i = 0; i < heads * kDim; ++i) row[size_t(2 * keys) * kDim + i] = rng.sym() * v_scale;
    }
    alpha.resize(size_t(rows) * heads);
    beta.resize(size_t(rows) * heads);
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = rng.sym() * 1.5f;
        beta[i] = rng.sym() * 2.0f;
    }
    dt.resize(heads);
    a_decay.resize(heads);
    const int n_zero_heads = (heads >= 8) ? 2 : 1;
    const int fast_begin = (heads == 4) ? 2 : (heads * 3) / 4;
    const int fast_end = std::max(fast_begin, heads - n_zero_heads);
    for (int h = 0; h < heads; ++h) {
        if (!realistic_mixed) {
            dt[h] = rng.sym() * 0.5f;
            a_decay[h] = -0.02f - rng.uni() * 0.5f;
        } else if (h < fast_begin) {
            // Slow-to-medium decay in [0.5, 0.999]
            dt[h] = -2.0f + rng.uni() * 1.5f;
            a_decay[h] = -0.002f - rng.uni() * 0.25f;
        } else if (h < fast_end) {
            // Fast decay ~ 1e-4 .. 0.3
            dt[h] = 1.0f + rng.uni() * 2.0f;
            a_decay[h] = -1.5f - rng.uni() * 2.5f;
        } else {
            // Mixed normal + exact zero-decay resets on selected tokens
            dt[h] = -0.5f;
            a_decay[h] = -0.2f;
        }
    }
    if (realistic_mixed && heads >= 2) {
        // Drive exact decay == 0.0f on a few tokens (including t=0, mid-chunk, chunk-end) for the zero-reset heads
        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == 17 || r == 63 || r == 64 || r == 191 || (r % 257 == 13)) {
                for (int h = heads - n_zero_heads; h < heads; ++h) {
                    alpha[size_t(r) * heads + h] = 600.0f; // softplus(599.5) * -0.2 = -119.9 -> exp == 0.0f
                }
            }
        }
    }
    state.resize(size_t(heads) * kDim * kDim);
    for (float& v : state) v = rng.sym() * st_scale;
    z.resize(size_t(rows) * heads * kDim);
    for (float& v : z) v = rng.sym() * 1.5f;
    norm.resize(kDim);
    for (float& v : norm) v = 0.8f + rng.uni() * 0.4f;
}

} // namespace

int main() {
    int fails = 0;
    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_apple10 = (std::strcmp(prop.gcnArchName, "apple10") == 0);
    std::printf("device: %s (arch=%s, apple10=%d, working_set=%.1f GiB, mpp_strip=%d, fuse_norm=%d)\n",
                prop.name, prop.gcnArchName, int(is_apple10),
                double(prop.totalGlobalMem) / double(1ULL << 30),
                p::metal_detail::get_gdn_mpp_strip(),
                int(p::metal_detail::get_gdn_mpp_fuse_norm()));

    g::Stream stream{};
    ck(g::stream_create(&stream));
    g::metal::set_optimize(true);

    // 1. Explicit-OFF rollback, --no-metal-optimize bypass, and default auto-promotion parity (every Apple Silicon GPU).
    {
        Rng rng(101);
        const int heads = 8, keys = 4, rows = 256;
        std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
        fill_case(rng, heads, keys, rows, 0.8f, 0.05f, qkv, alpha, beta, dt, a_decay, state, z, norm);

        p::metal_detail::set_gdn_mpp_mode(0, false); // explicit OFF baseline
        std::vector<float> out_off, st_off, qkv_off, a_off, b_off;
        run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                    out_off, st_off, &qkv_off, &a_off, &b_off);

        // --no-metal-optimize (set_optimize(false)) must bypass GDN_MPP even when forced/auto-promoted.
        {
            g::metal::set_optimize(false);
            p::metal_detail::set_gdn_mpp_mode(0, false);
            std::vector<float> out_noopt_off, st_noopt_off, qkv_noopt_off, a_noopt_off, b_noopt_off;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                        out_noopt_off, st_noopt_off, &qkv_noopt_off, &a_noopt_off, &b_noopt_off);
            p::metal_detail::set_gdn_mpp_mode(1, true);
            std::vector<float> out_noopt_mpp, st_noopt_mpp, qkv_noopt_mpp, a_noopt_mpp, b_noopt_mpp;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                        out_noopt_mpp, st_noopt_mpp, &qkv_noopt_mpp, &a_noopt_mpp, &b_noopt_mpp);
            g::metal::set_optimize(true);
            p::metal_detail::set_gdn_mpp_mode(-1, false);
            const bool eq_noopt =
                (std::memcmp(out_noopt_mpp.data(), out_noopt_off.data(), out_noopt_mpp.size() * 4) == 0) &&
                (std::memcmp(st_noopt_mpp.data(), st_noopt_off.data(), st_noopt_mpp.size() * 4) == 0) &&
                (std::memcmp(qkv_noopt_mpp.data(), qkv_noopt_off.data(), qkv_noopt_mpp.size() * 4) == 0) &&
                (std::memcmp(a_noopt_mpp.data(), a_noopt_off.data(), a_noopt_mpp.size() * 4) == 0) &&
                (std::memcmp(b_noopt_mpp.data(), b_noopt_off.data(), b_noopt_mpp.size() * 4) == 0);
            std::printf("[optimize=false] bypasses forced GDN_MPP bit-exact: %s\n", eq_noopt ? "PASS" : "FAIL");
            fails += !eq_noopt;
        }

        const bool env_is_set = env_truthy("STRATA_METAL_GDN_MPP");
        if (!env_is_set) {
            // STRATA_METAL_AUTOTUNE=0 rollback must stay bit-exact with explicit GDN_MPP=0 under autotune=0
            // (both disable auto-promoted GDN_MPP and GDN_CHUNK identically on every Apple Silicon GPU).
            p::metal_detail::set_metal_autotune_override_for_test(0);
            p::metal_detail::set_gdn_mpp_mode(0, false);
            std::vector<float> out_at0_off, st_at0_off, qkv_at0_off, a_at0_off, b_at0_off;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                        out_at0_off, st_at0_off, &qkv_at0_off, &a_at0_off, &b_at0_off);
            p::metal_detail::set_gdn_mpp_mode(-1, false);
            std::vector<float> out_at0, st_at0, qkv_at0, a_at0, b_at0;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                        out_at0, st_at0, &qkv_at0, &a_at0, &b_at0);
            p::metal_detail::set_metal_autotune_override_for_test(-1);

            const bool eq_at0 = (std::memcmp(out_at0.data(), out_at0_off.data(), out_at0.size() * 4) == 0) &&
                                (std::memcmp(st_at0.data(), st_at0_off.data(), st_at0.size() * 4) == 0) &&
                                (std::memcmp(qkv_at0.data(), qkv_at0_off.data(), qkv_at0.size() * 4) == 0) &&
                                (std::memcmp(a_at0.data(), a_at0_off.data(), a_at0.size() * 4) == 0) &&
                                (std::memcmp(b_at0.data(), b_at0_off.data(), b_at0.size() * 4) == 0);
            std::printf("[default-OFF/autotune=0] bit-exact vs baseline: %s\n", eq_at0 ? "PASS" : "FAIL");
            fails += !eq_at0;
        }

        // Default mode (-1): on Apple9 stays bit-exact with baseline; on Apple10 with autotune ON auto-promotes MPP.
        p::metal_detail::set_gdn_mpp_mode(-1, false);
        std::vector<float> out_def, st_def, qkv_def, a_def, b_def;
        run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream,
                    out_def, st_def, &qkv_def, &a_def, &b_def);

        const bool expect_mpp_default = is_apple10 &&
            (p::metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_MPP") != 0) &&
            (env_is_set || p::metal_detail::metal_autotune_enabled());
        if (!expect_mpp_default && !env_is_set) {
            const bool eq = (std::memcmp(out_def.data(), out_off.data(), out_def.size() * 4) == 0) &&
                            (std::memcmp(st_def.data(), st_off.data(), st_def.size() * 4) == 0) &&
                            (std::memcmp(qkv_def.data(), qkv_off.data(), qkv_def.size() * 4) == 0) &&
                            (std::memcmp(a_def.data(), a_off.data(), a_def.size() * 4) == 0) &&
                            (std::memcmp(b_def.data(), b_off.data(), b_def.size() * 4) == 0);
            std::printf("[default-OFF] bit-exact vs baseline: %s\n", eq ? "PASS" : "FAIL");
            fails += !eq;
        } else {
            const ErrStats eo = compute_err(out_def.data(), out_off.data(), out_def.size());
            const ErrStats es = compute_err(st_def.data(), st_off.data(), st_def.size());
            const bool ok = (eo.nonfinite == 0 && es.nonfinite == 0 &&
                             eo.rel_l2 < 5e-3 && es.rel_l2 < 5e-3 &&
                             eo.max_abs < 5e-2 && es.max_abs < 5e-2);
            std::printf("[default-auto-MPP] out(rel_l2=%.3e max_abs=%.3e) st(rel_l2=%.3e max_abs=%.3e): %s\n",
                        eo.rel_l2, eo.max_abs, es.rel_l2, es.max_abs, ok ? "PASS" : "FAIL");
            fails += !ok;
        }
    }

    // 2. Check pipeline compilation & TGSM budgets on Apple10 (or forced).
    const bool force_non_a10 = env_truthy("STRATA_METAL_GDN_MPP_FORCE");
    if (!is_apple10 && !force_non_a10) {
        std::printf("SKIP: device is not apple10 (set STRATA_METAL_GDN_MPP_FORCE=1 to force MPP checks)\n");
        ck(g::stream_destroy(stream));
        return fails ? 1 : 0;
    }

    {
        const std::string src = p::metal_detail::read_source(STRATA_POLY_RECURRENT_MPP_SOURCE);
        struct KSpec { const char* name; size_t max_tgsm; };
        const KSpec specs[3] = {
            {"poly_gdn_cprep_qk_64", 16384},
            {"poly_gdn_cprep_wu_64", 16384},
            {"poly_gdn_cstate_mpp_64", 12304},
        };
        for (const auto& sp : specs) {
            std::string err;
            auto* ps = g::metal::pipeline("poly_recurrent_mpp", src.c_str(), sp.name, err);
            if (!ps) {
                std::printf("[pipeline] %s FAILED to compile: %s\n", sp.name, err.c_str());
                ++fails;
                continue;
            }
            const size_t tgsm = size_t(ps->staticThreadgroupMemoryLength());
            const uint32_t max_th = g::metal::max_threads(ps);
            const bool ok = (tgsm <= sp.max_tgsm) && (max_th >= 128);
            std::printf("[pipeline] %-24s tgsm=%zu B (limit %zu B) max_threads=%u  %s\n",
                        sp.name, tgsm, sp.max_tgsm, max_th, ok ? "PASS" : "FAIL");
            fails += !ok;
        }
    }

    // 3. Snapshot fallback test: rows=256 with snap != nullptr && snaps != 0 MUST fall back to baseline bit-identically.
    {
        Rng rng(202);
        const int heads = 4, keys = 2, rows = 256;
        const size_t state_n = size_t(heads) * kDim * kDim;
        const size_t stride = state_n + 17;
        const unsigned snaps = 0x15u;
        std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
        fill_case(rng, heads, keys, rows, 0.8f, 0.05f, qkv, alpha, beta, dt, a_decay, state, z, norm);

        auto run_snap = [&](int mode) {
            p::metal_detail::set_gdn_mpp_mode(mode, true);
            Buffer dq(qkv), da(alpha), db(beta), ddt(dt), dad(a_decay), ds(state), dz(z), dn(norm);
            Buffer dout(size_t(rows) * heads * kDim * 4), dsnap(stride * 3 * 4);
            ck(g::memset_async(dsnap.ptr, 0, stride * 3 * 4, stream));
            p::gdn_step_sigmoid(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(),
                                dout.as(), kDim, heads, keys, rows, kEps, stream, dsnap.as(), stride, snaps);
            ck(g::stream_synchronize(stream));
            return std::tuple{dout.read(size_t(rows) * heads * kDim), ds.read(state_n), dsnap.read(stride * 3)};
        };
        auto [o0, s0, sn0] = run_snap(0);
        auto [o1, s1, sn1] = run_snap(1);
        const bool eq = (std::memcmp(o0.data(), o1.data(), o0.size() * 4) == 0) &&
                        (std::memcmp(s0.data(), s1.data(), s0.size() * 4) == 0) &&
                        (std::memcmp(sn0.data(), sn1.data(), sn0.size() * 4) == 0);
        std::printf("[snapshot-fallback] rows=%d snaps=0x%x bit-exact vs baseline: %s\n",
                    rows, snaps, eq ? "PASS" : "FAIL");
        fails += !eq;
    }

    // 3b. Shape fallback tests: dim != 128 (dim=64, rows=192) and rows < 128 (dim=128, rows=64) MUST stay bit-exact.
    {
        Rng rng(211);
        struct FbCase { const char* name; int dim, heads, keys, rows; };
        const FbCase fbs[] = {
            {"dim=64-rows=192",  64, 4, 2, 192},
            {"dim=128-rows=64", 128, 4, 2,  64},
        };
        for (const auto& fc : fbs) {
            const size_t row_n = size_t(2 * fc.keys + fc.heads) * fc.dim;
            const size_t state_n = size_t(fc.heads) * fc.dim * fc.dim;
            const size_t out_n = size_t(fc.rows) * fc.heads * fc.dim;
            std::vector<float> qkv(fc.rows * row_n), alpha(fc.rows * fc.heads), beta(fc.rows * fc.heads),
                dt(fc.heads), ad(fc.heads), st(state_n), z(out_n), norm(fc.dim);
            for (float& v : qkv) v = rng.sym() * 0.9f;
            for (float& v : alpha) v = rng.sym() * 1.2f;
            for (float& v : beta) v = rng.sym() * 1.5f;
            for (int h = 0; h < fc.heads; ++h) { dt[h] = rng.sym() * 0.4f; ad[h] = -0.1f - rng.uni() * 0.5f; }
            for (float& v : st) v = rng.sym() * 0.05f;
            for (float& v : z) v = rng.sym();
            for (float& v : norm) v = 0.8f + rng.uni() * 0.4f;

            auto run_fb = [&](int mode) {
                p::metal_detail::set_gdn_mpp_mode(mode, true);
                Buffer dq(qkv), da(alpha), db(beta), ddt(dt), dad(ad), ds(st), dz(z), dn(norm), dout(out_n * 4);
                p::gdn_step_sigmoid(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(),
                                    dout.as(), fc.dim, fc.heads, fc.keys, fc.rows, kEps, stream);
                ck(g::stream_synchronize(stream));
                return std::pair{dout.read(out_n), ds.read(state_n)};
            };
            auto [o0, s0] = run_fb(0);
            auto [o1, s1] = run_fb(1);
            const bool eq = (std::memcmp(o0.data(), o1.data(), o0.size() * 4) == 0) &&
                            (std::memcmp(s0.data(), s1.data(), s0.size() * 4) == 0);
            std::printf("[shape-fallback] %-16s bit-exact vs baseline: %s\n", fc.name, eq ? "PASS" : "FAIL");
            fails += !eq;
        }
    }

    // 4. Multi-size & partial-tail parity (SiLU & Sigmoid, ON vs OFF and vs CPU FP64).
    {
        struct Case { int rows, heads, keys; bool silu; bool sigmoid; };
        const Case cases[] = {
            {128,  8,  4, true,  true},
            {129,  8,  4, false, true}, // nb == 1 single-row tail chunk
            {197,  8,  4, true,  true},
            {512, 16,  8, false, true},
            {1024, 32, 16, true,  true},
            {1537, 8,  4, false, true},
        };
        Rng rng(303);
        for (const auto& tc : cases) {
            for (int gmode = 0; gmode < 2; ++gmode) {
                const bool sig = (gmode == 1);
                if (!sig && !tc.silu) continue;
                if (sig && !tc.sigmoid) continue;

                std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
                fill_case(rng, tc.heads, tc.keys, tc.rows, 0.9f, 0.08f, qkv, alpha, beta, dt, a_decay, state, z, norm);

                p::metal_detail::set_gdn_mpp_mode(0, false);
                std::vector<float> o_off, s_off, qkv_off, a_off, b_off;
                run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, tc.heads, tc.keys, tc.rows, sig, stream,
                            o_off, s_off, &qkv_off, &a_off, &b_off);

                p::metal_detail::set_gdn_mpp_mode(1, true);
                std::vector<float> o_on, s_on, qkv_on, a_on, b_on;
                run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, tc.heads, tc.keys, tc.rows, sig, stream,
                            o_on, s_on, &qkv_on, &a_on, &b_on);

                const bool fn_on = p::metal_detail::get_gdn_mpp_fuse_norm();
                const bool qkv_ok = fn_on
                    ? (std::memcmp(qkv_on.data(), qkv.data(), qkv_on.size() * 4) == 0)
                    : (std::memcmp(qkv_on.data(), qkv_off.data(), qkv_on.size() * 4) == 0);
                const bool inplace_eq =
                    qkv_ok &&
                    (std::memcmp(a_on.data(), a_off.data(), a_on.size() * 4) == 0) &&
                    (std::memcmp(b_on.data(), b_off.data(), b_on.size() * 4) == 0);
                const ErrStats eo = compute_err(o_on.data(), o_off.data(), o_on.size());
                const ErrStats es = compute_err(s_on.data(), s_off.data(), s_on.size());

                // CPU FP64 check on representative heads (0, mid, last)
                std::vector<int> chk = {0, tc.heads / 2, tc.heads - 1};
                std::vector<double> st_ref(chk.size() * kDim * kDim), o_ref;
                for (size_t hi = 0; hi < chk.size(); ++hi) {
                    const float* src = state.data() + size_t(chk[hi]) * kDim * kDim;
                    for (size_t i = 0; i < kDim * kDim; ++i) st_ref[hi * kDim * kDim + i] = double(src[i]);
                }
                cpu_gdn_ref_heads(qkv, alpha, beta, dt, a_decay, z, norm, tc.heads, tc.keys, tc.rows, sig, chk, st_ref, o_ref);

                std::vector<float> o_sub(size_t(tc.rows) * chk.size() * kDim), s_sub(chk.size() * kDim * kDim);
                for (int r = 0; r < tc.rows; ++r)
                    for (size_t hi = 0; hi < chk.size(); ++hi)
                        std::memcpy(&o_sub[(size_t(r) * chk.size() + hi) * kDim],
                                    &o_on[(size_t(r) * tc.heads + chk[hi]) * kDim], kDim * 4);
                for (size_t hi = 0; hi < chk.size(); ++hi)
                    std::memcpy(&s_sub[hi * kDim * kDim], &s_on[size_t(chk[hi]) * kDim * kDim], kDim * kDim * 4);

                const ErrStats eo64 = compute_err_d(o_sub.data(), o_ref.data(), o_sub.size());
                const ErrStats es64 = compute_err_d(s_sub.data(), st_ref.data(), s_sub.size());

                const bool ok = inplace_eq && eo.nonfinite == 0 && es.nonfinite == 0 &&
                                eo.rel_l2 < 3e-3 && es.rel_l2 < 3e-3 &&
                                eo64.rel_l2 < 3e-3 && es64.rel_l2 < 3e-3;
                std::printf("[parity] rows=%4d h=%2d k=%2d %-7s | vs-scan out(max=%.2e rel=%.2e) st(max=%.2e rel=%.2e) "
                            "| vs-f64 out(rel=%.2e) st(rel=%.2e) inplace=%d  %s\n",
                            tc.rows, tc.heads, tc.keys, sig ? "sigmoid" : "silu",
                            eo.max_abs, eo.rel_l2, es.max_abs, es.rel_l2, eo64.rel_l2, es64.rel_l2,
                            int(inplace_eq), ok ? "PASS" : "FAIL");
                fails += !ok;
            }
        }
    }

    // 4b. Wave2-B matrix: strip in {512, 1024} x fuse_norm in {0, 1} across single/multi-strip shapes.
    {
        struct MatrixCase { int rows, heads, keys; };
        const MatrixCase mcases[] = {
            { 128,  8,  4},
            { 513,  8,  4},
            {1024, 32, 16},
            {1537,  8,  4},
        };
        Rng rng(345);
        for (const auto& tc : mcases) {
            std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
            fill_case(rng, tc.heads, tc.keys, tc.rows, 0.9f, 0.08f, qkv, alpha, beta, dt, a_decay, state, z, norm, true);

            p::metal_detail::set_gdn_mpp_mode(0, false);
            std::vector<float> o_off, s_off, qkv_off, a_off, b_off;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, tc.heads, tc.keys, tc.rows, true, stream,
                        o_off, s_off, &qkv_off, &a_off, &b_off);

            for (int strip : {512, 1024}) {
                for (int fn : {0, 1}) {
                    p::metal_detail::set_gdn_mpp_strip(strip);
                    p::metal_detail::set_gdn_mpp_fuse_norm(fn);
                    p::metal_detail::set_gdn_mpp_mode(1, true);
                    std::vector<float> o_on, s_on, qkv_on, a_on, b_on;
                    run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, tc.heads, tc.keys, tc.rows, true, stream,
                                o_on, s_on, &qkv_on, &a_on, &b_on);

                    const bool qkv_ok = fn
                        ? (std::memcmp(qkv_on.data(), qkv.data(), qkv.size() * 4) == 0)
                        : (std::memcmp(qkv_on.data(), qkv_off.data(), qkv_off.size() * 4) == 0);
                    const bool gates_ok = (std::memcmp(a_on.data(), a_off.data(), a_off.size() * 4) == 0) &&
                                          (std::memcmp(b_on.data(), b_off.data(), b_off.size() * 4) == 0);
                    const ErrStats eo = compute_err(o_on.data(), o_off.data(), o_on.size());
                    const ErrStats es = compute_err(s_on.data(), s_off.data(), s_on.size());
                    const bool ok = qkv_ok && gates_ok && eo.nonfinite == 0 && es.nonfinite == 0 &&
                                    eo.rel_l2 < 3e-3 && es.rel_l2 < 3e-3;
                    std::printf("[w2b-matrix] rows=%4d h=%2d strip=%4d fn=%d | out(rel=%.2e) st(rel=%.2e) qkv_ok=%d  %s\n",
                                tc.rows, tc.heads, strip, fn, eo.rel_l2, es.rel_l2, int(qkv_ok), ok ? "PASS" : "FAIL");
                    fails += !ok;
                }
            }
        }
        p::metal_detail::set_gdn_mpp_strip(0);
        p::metal_detail::set_gdn_mpp_fuse_norm(-1);
    }

    // 4c. Wave2-B strided GDN + direct-FP16 output under MPP (strip in {512, 1024} x fuse_norm in {0, 1}).
    {
        struct StridedCase { int rows, heads, keys; };
        const StridedCase scases[] = {
            { 197,  8,  4},
            {1024, 32, 16},
        };
        Rng rng(379);
        for (const auto& tc : scases) {
            const int conv_dim = (2 * tc.keys + tc.heads) * kDim;
            const int d_inner = tc.heads * kDim;
            const int z_stride = conv_dim + d_inner;
            const int ba_stride = 2 * tc.heads;
            const size_t out_n = size_t(tc.rows) * size_t(d_inner);
            const size_t state_n = size_t(tc.heads) * kDim * kDim;

            std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
            fill_case(rng, tc.heads, tc.keys, tc.rows, 0.9f, 0.08f, qkv, alpha, beta, dt, a_decay, state, z, norm, true);

            // Pack strided qkv_gate [rows, conv_dim + d_inner] (z sits at +conv_dim) and
            // strided beta_alpha [rows, 2*heads] (beta FIRST [0..heads-1], alpha SECOND [heads..2*heads-1]).
            std::vector<float> qg_buf(size_t(tc.rows) * size_t(z_stride), 0.25f);
            std::vector<float> ba_buf(size_t(tc.rows) * size_t(ba_stride));
            for (int r = 0; r < tc.rows; ++r) {
                std::memcpy(&qg_buf[size_t(r) * size_t(z_stride) + size_t(conv_dim)],
                            &z[size_t(r) * size_t(d_inner)], size_t(d_inner) * 4);
                std::memcpy(&ba_buf[size_t(r) * size_t(ba_stride)],
                            &beta[size_t(r) * size_t(tc.heads)], size_t(tc.heads) * 4);
                std::memcpy(&ba_buf[size_t(r) * size_t(ba_stride) + size_t(tc.heads)],
                            &alpha[size_t(r) * size_t(tc.heads)], size_t(tc.heads) * 4);
            }

            // Reference: baseline scan gdn_step_sigmoid + to_half
            p::metal_detail::set_gdn_mpp_mode(0, false);
            Buffer dq_ref(qkv), da_ref(alpha), db_ref(beta), ddt(dt), dad(a_decay), ds_ref(state), dz_ref(z), dn(norm);
            Buffer dout_ref(out_n * 4), dout_h_ref(out_n * 2), dout_h_ref_f32(out_n * 4);
            p::gdn_step_sigmoid(dq_ref.as(), da_ref.as(), db_ref.as(), ddt.as(), dad.as(), ds_ref.as(),
                                dz_ref.as(), dn.as(), dout_ref.as(), kDim, tc.heads, tc.keys, tc.rows, kEps, stream);
            p::to_half(dout_ref.as(), dout_h_ref.ptr, d_inner, d_inner, tc.rows, stream);
            p::f16_to_f32(dout_h_ref.as<uint16_t>(), dout_h_ref_f32.as(), out_n, stream);
            ck(g::stream_synchronize(stream));
            auto ref_o = dout_h_ref_f32.read(out_n);
            auto ref_s = ds_ref.read(state_n);

            Buffer dqg(qg_buf), dba(ba_buf);
            for (int strip : {512, 1024}) {
                for (int fn : {0, 1}) {
                    p::metal_detail::set_gdn_mpp_strip(strip);
                    p::metal_detail::set_gdn_mpp_fuse_norm(fn);
                    p::metal_detail::set_gdn_mpp_mode(1, true);
                    Buffer dq(qkv), da(alpha.size() * 4), db(beta.size() * 4), ds(state);
                    Buffer dout_f32(out_n * 4), dout_f16(out_n * 2), dout_f16_f32(out_n * 4);
                    p::q4_gdn_step_sigmoid_strided(dq.as(), da.as(), db.as(), dba.as(), ba_stride,
                                                   ddt.as(), dad.as(), ds.as(),
                                                   dqg.as() + conv_dim, z_stride,
                                                   dn.as(), dout_f32.as(), dout_f16.ptr,
                                                   kDim, tc.heads, tc.keys, tc.rows, kEps, stream);
                    p::f16_to_f32(dout_f16.as<uint16_t>(), dout_f16_f32.as(), out_n, stream);
                    ck(g::stream_synchronize(stream));
                    auto got_o = dout_f16_f32.read(out_n);
                    auto got_s = ds.read(state_n);
                    auto got_q = dq.read(qkv.size());
                    const bool qkv_ok = fn ? (std::memcmp(got_q.data(), qkv.data(), qkv.size() * 4) == 0) : true;
                    const ErrStats eo = compute_err(got_o.data(), ref_o.data(), out_n);
                    const ErrStats es = compute_err(got_s.data(), ref_s.data(), state_n);
                    const bool ok = qkv_ok && eo.nonfinite == 0 && es.nonfinite == 0 &&
                                    eo.rel_l2 < 5e-3 && es.rel_l2 < 3e-3;
                    std::printf("[w2b-strided-f16] rows=%4d h=%2d strip=%4d fn=%d | out_f16(rel=%.2e) st(rel=%.2e) qkv_ok=%d  %s\n",
                                tc.rows, tc.heads, strip, fn, eo.rel_l2, es.rel_l2, int(qkv_ok), ok ? "PASS" : "FAIL");
                    fails += !ok;
                }
            }
        }
        p::metal_detail::set_gdn_mpp_strip(0);
        p::metal_detail::set_gdn_mpp_fuse_norm(-1);
    }

    // 5. Long-sequence recurrence drift test: 4K (4 x 1024), 16K (16 x 1024), and 64K (64 x 1024)
    // carrying state forward, Qwen4 shape (heads=32, keys=16, dim=128) with mixed slow/medium/fast/zero-reset decays.
    {
        Rng rng(404);
        const int heads = 32, keys = 16, chunk_rows = 1024, n_calls = 64;
        const size_t state_n = size_t(heads) * kDim * kDim;
        const size_t out_n = size_t(chunk_rows) * heads * kDim;

        std::vector<float> qkv, alpha, beta, dt, a_decay, st0, z, norm;
        fill_case(rng, heads, keys, chunk_rows, 0.9f, 0.1f, qkv, alpha, beta, dt, a_decay, st0, z, norm, true);

        Buffer ds_off(st0), ds_on(st0), ddt(dt), dad(a_decay), dn(norm);
        Buffer dout_off(out_n * 4), dout_on(out_n * 4);

        const std::vector<int> chk = {0, 31}; // slow-decay head 0, mixed zero-reset head 31
        std::vector<double> st_ref(chk.size() * kDim * kDim);
        for (size_t hi = 0; hi < chk.size(); ++hi) {
            for (size_t i = 0; i < kDim * kDim; ++i)
                st_ref[hi * kDim * kDim + i] = double(st0[size_t(chk[hi]) * kDim * kDim + i]);
        }

        double max_o_rel = 0.0, max_o_abs = 0.0;
        size_t total_nf = 0;

        for (int call = 0; call < n_calls; ++call) {
            // Generate fresh tokens each call (keeping dt, a_decay, norm fixed like a real layer).
            std::vector<float> cqkv, calpha, cbeta, cdt, cad, cst_unused, cz, cnorm;
            fill_case(rng, heads, keys, chunk_rows, 0.9f, 0.1f, cqkv, calpha, cbeta, cdt, cad, cst_unused, cz, cnorm, true);

            Buffer dq0(cqkv), da0(calpha), db0(cbeta), dz(cz);
            p::metal_detail::set_gdn_mpp_mode(0, false);
            p::gdn_step_sigmoid(dq0.as(), da0.as(), db0.as(), ddt.as(), dad.as(), ds_off.as(), dz.as(), dn.as(),
                                dout_off.as(), kDim, heads, keys, chunk_rows, kEps, stream);

            Buffer dq1(cqkv), da1(calpha), db1(cbeta);
            p::metal_detail::set_gdn_mpp_mode(1, true);
            p::gdn_step_sigmoid(dq1.as(), da1.as(), db1.as(), ddt.as(), dad.as(), ds_on.as(), dz.as(), dn.as(),
                                dout_on.as(), kDim, heads, keys, chunk_rows, kEps, stream);
            ck(g::stream_synchronize(stream));

            auto oo = dout_off.read(out_n);
            auto on = dout_on.read(out_n);
            const ErrStats eo = compute_err(on.data(), oo.data(), out_n);
            total_nf += eo.nonfinite;
            max_o_rel = std::max(max_o_rel, eo.rel_l2);
            max_o_abs = std::max(max_o_abs, eo.max_abs);

            std::vector<double> o_ref;
            cpu_gdn_ref_heads(cqkv, calpha, cbeta, dt, a_decay, cz, norm, heads, keys, chunk_rows, true, chk, st_ref, o_ref);

            if (call == 3 || call == 15 || call == 63) {
                const int toks = (call + 1) * chunk_rows;
                auto so = ds_off.read(state_n);
                auto sn = ds_on.read(state_n);
                const ErrStats es = compute_err(sn.data(), so.data(), state_n);
                total_nf += es.nonfinite;

                std::vector<float> o_sub(size_t(chunk_rows) * chk.size() * kDim), s_sub(chk.size() * kDim * kDim);
                for (int r = 0; r < chunk_rows; ++r)
                    for (size_t hi = 0; hi < chk.size(); ++hi)
                        std::memcpy(&o_sub[(size_t(r) * chk.size() + hi) * kDim],
                                    &on[(size_t(r) * heads + chk[hi]) * kDim], kDim * 4);
                for (size_t hi = 0; hi < chk.size(); ++hi)
                    std::memcpy(&s_sub[hi * kDim * kDim], &sn[size_t(chk[hi]) * kDim * kDim], kDim * kDim * 4);

                const ErrStats eo64 = compute_err_d(o_sub.data(), o_ref.data(), o_sub.size());
                const ErrStats es64 = compute_err_d(s_sub.data(), st_ref.data(), s_sub.size());
                total_nf += eo64.nonfinite + es64.nonfinite;

                const bool ok = (total_nf == 0) && max_o_rel < 5e-3 && es.rel_l2 < 5e-3 &&
                                eo64.rel_l2 < 5e-3 && es64.rel_l2 < 5e-3;
                std::printf("[drift-%2dK] toks=%5d | vs-scan peak_out(max=%.2e rel=%.2e) state(max=%.2e rel=%.2e) "
                            "| vs-f64 out(rel=%.2e) st(rel=%.2e) nf=%zu  %s\n",
                            toks / 1024, toks, max_o_abs, max_o_rel, es.max_abs, es.rel_l2,
                            eo64.rel_l2, es64.rel_l2, total_nf, ok ? "PASS" : "FAIL");
                fails += !ok;
            }
        }
    }

    // 6. Adversarial scale tests (large V ~ 5000, large state ~ 2000, tiny V ~ 1e-4, tiny state ~ 1e-4, mixed + zero decay).
    {
        struct AdvCase { const char* name; float v_scale; float st_scale; bool mixed_zero; };
        const AdvCase advs[] = {
            {"large-V-5000+state-2000", 5000.0f, 2000.0f, false},
            {"tiny-V-1e-4+state-1e-4",  1e-4f,   1e-4f,   false},
            {"mixed-state-2000+V-1e-4", 1e-4f,   2000.0f, true},
            {"mixed-V-5000+state-1e-4", 5000.0f, 1e-4f,   true},
        };
        Rng rng(505);
        for (const auto& ac : advs) {
            const int heads = 4, keys = 2, rows = 192;
            std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
            fill_case(rng, heads, keys, rows, ac.v_scale, ac.st_scale, qkv, alpha, beta, dt, a_decay, state, z, norm, ac.mixed_zero);

            p::metal_detail::set_gdn_mpp_mode(0, false);
            std::vector<float> o_off, s_off;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream, o_off, s_off);

            p::metal_detail::set_gdn_mpp_mode(1, true);
            std::vector<float> o_on, s_on;
            run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream, o_on, s_on);

            std::vector<int> chk = {0, 1, 2, 3};
            std::vector<double> st_ref(state.size()), o_ref;
            for (size_t i = 0; i < state.size(); ++i) st_ref[i] = double(state[i]);
            cpu_gdn_ref_heads(qkv, alpha, beta, dt, a_decay, z, norm, heads, keys, rows, true, chk, st_ref, o_ref);

            const ErrStats eo = compute_err(o_on.data(), o_off.data(), o_on.size());
            const ErrStats es = compute_err(s_on.data(), s_off.data(), s_on.size());
            const ErrStats eo64 = compute_err_d(o_on.data(), o_ref.data(), o_on.size());
            const ErrStats es64 = compute_err_d(s_on.data(), st_ref.data(), s_on.size());

            const bool ok = eo.nonfinite == 0 && es.nonfinite == 0 &&
                            eo.rel_l2 < 5e-3 && es.rel_l2 < 5e-3 &&
                            eo64.rel_l2 < 5e-3 && es64.rel_l2 < 5e-3;
            std::printf("[adversarial] %-24s | vs-scan out(max=%.2e rel=%.2e) st(max=%.2e rel=%.2e) "
                        "| vs-f64 out(rel=%.2e) st(rel=%.2e)  %s\n",
                        ac.name, eo.max_abs, eo.rel_l2, es.max_abs, es.rel_l2,
                        eo64.rel_l2, es64.rel_l2, ok ? "PASS" : "FAIL");
            fails += !ok;
        }
    }

    // 7. Metal graph capture & replay parity check (verifies monotonic scratch + exact Resources hazard tracking).
    {
        Rng rng(555);
        const int heads = 8, keys = 4, rows = 640; // spans 2 strips (512 + 128)
        std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
        fill_case(rng, heads, keys, rows, 0.9f, 0.08f, qkv, alpha, beta, dt, a_decay, state, z, norm);

        p::metal_detail::set_gdn_mpp_mode(1, true);
        std::vector<float> o_direct, s_direct;
        run_gpu_gdn(qkv, alpha, beta, dt, a_decay, state, z, norm, heads, keys, rows, true, stream, o_direct, s_direct);

        Buffer dq(qkv), da(alpha), db(beta), ddt(dt), dad(a_decay), ds(state), dz(z), dn(norm);
        Buffer dout(size_t(rows) * heads * kDim * 4);
        g::Graph gr{};
        g::GraphExec gexec{};
        ck(g::begin_capture(stream));
        p::gdn_step_sigmoid(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(),
                            dout.as(), kDim, heads, keys, rows, kEps, stream);
        ck(g::end_capture(stream, &gr));
        ck(g::graph_instantiate(&gexec, gr));
        ck(g::graph_destroy(gr));
        ck(g::graph_launch(gexec, stream));
        ck(g::stream_synchronize(stream));
        auto o_gr = dout.read(o_direct.size());
        auto s_gr = ds.read(s_direct.size());
        ck(g::graph_exec_destroy(gexec));

        const bool eq = (std::memcmp(o_gr.data(), o_direct.data(), o_direct.size() * 4) == 0) &&
                        (std::memcmp(s_gr.data(), s_direct.data(), s_direct.size() * 4) == 0);
        std::printf("[graph-replay] rows=%d (2 strips) bit-exact vs direct MPP: %s\n", rows, eq ? "PASS" : "FAIL");
        fails += !eq;
    }

    // 7b. Multi-sequence gdn_step_seqs_sigmoid test (mixed MPP+baseline seqs & dual-MPP seqs).
    {
        Rng rng(577);
        struct SeqCase { const char* name; int r0, r1; };
        const SeqCase scs[] = {
            {"mixed-192+64",  192,  64},
            {"dual-256+197",  256, 197},
        };
        for (const auto& sc : scs) {
            const int heads = 8, keys = 4, total_rows = sc.r0 + sc.r1;
            const size_t state_n = size_t(heads) * kDim * kDim;
            const size_t out_n = size_t(total_rows) * heads * kDim;
            std::vector<float> qkv, alpha, beta, dt, a_decay, st0, z, norm;
            fill_case(rng, heads, keys, total_rows, 0.9f, 0.08f, qkv, alpha, beta, dt, a_decay, st0, z, norm, true);
            std::vector<float> st1(state_n);
            for (float& v : st1) v = rng.sym() * 0.08f;

            auto run_seqs = [&](int mode) {
                p::metal_detail::set_gdn_mpp_mode(mode, true);
                Buffer dq(qkv), da(alpha), db(beta), ddt(dt), dad(a_decay), ds0(st0), ds1(st1), dz(z), dn(norm);
                Buffer dout(out_n * 4);
                p::SeqStates seqs{};
                seqs.n = 2;
                seqs.first[0] = 0;      seqs.rows[0] = sc.r0; seqs.state[0] = ds0.as(); seqs.snap[0] = nullptr;
                seqs.first[1] = sc.r0;  seqs.rows[1] = sc.r1; seqs.state[1] = ds1.as(); seqs.snap[1] = nullptr;
                p::gdn_step_seqs_sigmoid(dq.as(), da.as(), db.as(), ddt.as(), dad.as(), seqs, dz.as(), dn.as(),
                                         dout.as(), kDim, heads, keys, total_rows, kEps, stream);
                ck(g::stream_synchronize(stream));
                return std::tuple{dout.read(out_n), ds0.read(state_n), ds1.read(state_n)};
            };
            auto [o0, sa0, sb0] = run_seqs(0);
            auto [o1, sa1, sb1] = run_seqs(1);
            const ErrStats eo = compute_err(o1.data(), o0.data(), out_n);
            const ErrStats es0 = compute_err(sa1.data(), sa0.data(), state_n);
            const ErrStats es1 = compute_err(sb1.data(), sb0.data(), state_n);
            const bool seq1_exact = (sc.r1 < 128) ? (std::memcmp(sb1.data(), sb0.data(), state_n * 4) == 0) : true;
            const bool ok = eo.nonfinite == 0 && es0.nonfinite == 0 && es1.nonfinite == 0 &&
                            eo.rel_l2 < 3e-3 && es0.rel_l2 < 3e-3 && es1.rel_l2 < 3e-3 && seq1_exact;
            std::printf("[seqs] %-14s | out(rel=%.2e) st0(rel=%.2e) st1(rel=%.2e) seq1_exact=%d  %s\n",
                        sc.name, eo.rel_l2, es0.rel_l2, es1.rel_l2, int(seq1_exact), ok ? "PASS" : "FAIL");
            fails += !ok;
        }
    }

    // 8. Clean warm back-to-back GPU-only timing at Qwen4 prefill batch shape (rows=1024, heads=32, keys=16)
    // using n_batch distinct device input buffers so every call sees fresh un-mutated qkv/alpha/beta.
    {
        Rng rng(606);
        const int heads = 32, keys = 16, rows = 1024, n_batch = 10;
        std::vector<float> qkv, alpha, beta, dt, a_decay, state, z, norm;
        fill_case(rng, heads, keys, rows, 0.9f, 0.1f, qkv, alpha, beta, dt, a_decay, state, z, norm, true);
        const size_t qkv_n = qkv.size(), gate_n = alpha.size();
        std::vector<float> qkv_all(qkv_n * n_batch), alpha_all(gate_n * n_batch), beta_all(gate_n * n_batch);
        for (int b = 0; b < n_batch; ++b) {
            std::memcpy(qkv_all.data() + b * qkv_n, qkv.data(), qkv_n * 4);
            std::memcpy(alpha_all.data() + b * gate_n, alpha.data(), gate_n * 4);
            std::memcpy(beta_all.data() + b * gate_n, beta.data(), gate_n * 4);
        }
        Buffer dq_src(qkv_all), da_src(alpha_all), db_src(beta_all), ds_src(state);
        Buffer dq(qkv_all), da(alpha_all), db(beta_all), ds(state);
        Buffer ddt(dt), dad(a_decay), dz(z), dn(norm), dout(size_t(rows) * heads * kDim * 4);

        auto bench = [&](int mode) {
            p::metal_detail::set_gdn_mpp_mode(mode, true);
            for (int w = 0; w < 2; ++w) {
                ck(g::memcpy_async(dq.ptr, dq_src.ptr, qkv_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(da.ptr, da_src.ptr, alpha_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(db.ptr, db_src.ptr, beta_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(ds.ptr, ds_src.ptr, state.size() * 4, g::kDeviceToDevice, stream));
                for (int b = 0; b < n_batch; ++b) {
                    p::gdn_step_sigmoid(dq.as() + b * qkv_n, da.as() + b * gate_n, db.as() + b * gate_n,
                                        ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(), dout.as(),
                                        kDim, heads, keys, rows, kEps, stream);
                }
            }
            ck(g::stream_synchronize(stream));
            std::vector<double> ms;
            for (int rep = 0; rep < 5; ++rep) {
                ck(g::memcpy_async(dq.ptr, dq_src.ptr, qkv_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(da.ptr, da_src.ptr, alpha_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(db.ptr, db_src.ptr, beta_all.size() * 4, g::kDeviceToDevice, stream));
                ck(g::memcpy_async(ds.ptr, ds_src.ptr, state.size() * 4, g::kDeviceToDevice, stream));
                ck(g::stream_synchronize(stream));
                const auto t0 = std::chrono::steady_clock::now();
                for (int b = 0; b < n_batch; ++b) {
                    p::gdn_step_sigmoid(dq.as() + b * qkv_n, da.as() + b * gate_n, db.as() + b * gate_n,
                                        ddt.as(), dad.as(), ds.as(), dz.as(), dn.as(), dout.as(),
                                        kDim, heads, keys, rows, kEps, stream);
                }
                ck(g::stream_synchronize(stream));
                const auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / double(n_batch));
            }
            std::sort(ms.begin(), ms.end());
            return ms[ms.size() / 2];
        };
        const double t_off = bench(0);
        const double t_on = bench(1);
        std::printf("[timing] rows=%d h=%d k=%d full gdn_step_sigmoid (10x fresh warm): baseline=%.3f ms  mpp=%.3f ms  speedup=%.2fx\n",
                    rows, heads, keys, t_off, t_on, t_off / std::max(t_on, 1e-6));
    }

    p::metal_detail::set_gdn_mpp_strip(0);
    p::metal_detail::set_gdn_mpp_fuse_norm(-1);
    p::metal_detail::set_gdn_mpp_mode(-1, false);
    ck(g::stream_destroy(stream));
    std::printf("poly_gdn_mpp_parity: %s (%d failures)\n", fails ? "FAIL" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
