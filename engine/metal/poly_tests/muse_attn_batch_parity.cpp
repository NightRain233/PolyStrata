// metal/poly_tests/muse_attn_batch_parity.cpp - L1 Parity + Gate 0 G0-3 Microbench for
// Apple10 Metal 4 MPP Batched Multi-Slot Attention, Fused Batched K+V Store, and
// 13L Global 2-Segment CoW Cascade Attention (fp16 / q8_0 / nvfp4, head_dim == 128).
//
// Usage:
//   ./poly_muse_attn_batch_parity                   # Full L1 parity suite (CTest)
//   ./poly_muse_attn_batch_parity --v4-parity       # Standalone V4_regsm Gate 0 parity suite
//   ./poly_muse_attn_batch_parity --v5-parity       # Standalone V5_regcp Gate 0 parity suite
//   ./poly_muse_attn_batch_parity --bench           # Gate 0 G0-3 Muse 30B 52L microbenchmark
//   ./poly_muse_attn_batch_parity --bench-swa-wrap  # Wrapped-ring SWA Q8_0 Flash-128 DKV microbenchmark
//   ./poly_muse_attn_batch_parity --bench-v4-gate0  # Proposal 2 V4_regsm Gate 0 cold-pool A/B bench
#include "test_utils.hpp"
#include "../src/poly/attn_q8_mpp.hpp"
#include "../src/poly/attn_q8_mpp_msl.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/muse_attn_batch_a10.hpp"
#include "../src/poly/muse_attn_batch_a10_msl.hpp"
#include "../src/poly/muse_attn_q8_v3_msl.hpp"
#include "../src/poly/muse_attn_q8_v4_msl.hpp"
#include "../src/poly/muse_attn_q8_v5_msl.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "../src/poly/quantized.hpp"
#include "poly_tree.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kHd = 128;

const char* fmt_name(p::MuseKvFmt fmt) {
    if (fmt == p::MuseKvFmt::Fp16)  return "fp16";
    if (fmt == p::MuseKvFmt::Q8_0)  return "q8_0";
    return "nvfp4";
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo = -0.6f, float hi = 0.6f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct Metrics {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    int    nonfinite = 0;
};

Metrics eval_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    Metrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++m.nonfinite;
            continue;
        }
        const double g = double(got[i]);
        const double r = double(ref[i]);
        m.max_abs = std::max(m.max_abs, std::abs(g - r));
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    if (ng > 0.0 && nr > 0.0) m.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    else if (ng == 0.0 && nr == 0.0) m.cos_sim = 1.0;
    else m.cos_sim = 0.0;
    return m;
}

// Host-side KV pool supporting fp16, q8_0, and nvfp4 for exact CPU reference & device mirroring.
struct KvPool {
    p::MuseKvFmt fmt = p::MuseKvFmt::Fp16;
    int rows = 0;
    int n_kv = 0;

    // FP16
    std::vector<uint16_t> h_k16, h_v16;
    // Q8_0
    std::vector<int8_t>   h_kc, h_vc;
    std::vector<uint16_t> h_ks, h_vs;
    // NVFP4
    std::vector<uint8_t>  h_knv, h_vnv;

    std::unique_ptr<Buffer> d_k, d_ks, d_v, d_vs;

    KvPool(p::MuseKvFmt f, int n_rows, int kv) : fmt(f), rows(n_rows), n_kv(kv) {
        if (fmt == p::MuseKvFmt::Fp16) {
            const size_t el = size_t(rows) * size_t(n_kv) * size_t(kHd);
            h_k16.assign(el, 0);
            h_v16.assign(el, 0);
            d_k = std::make_unique<Buffer>(std::max<size_t>(64, el * sizeof(uint16_t)));
            d_v = std::make_unique<Buffer>(std::max<size_t>(64, el * sizeof(uint16_t)));
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            const size_t cel = size_t(rows) * size_t(n_kv) * size_t(kHd);
            const size_t sel = size_t(rows) * size_t(n_kv) * size_t(kHd / 32);
            h_kc.assign(cel, 0);
            h_vc.assign(cel, 0);
            h_ks.assign(sel, 0);
            h_vs.assign(sel, 0);
            d_k  = std::make_unique<Buffer>(std::max<size_t>(64, cel));
            d_v  = std::make_unique<Buffer>(std::max<size_t>(64, cel));
            d_ks = std::make_unique<Buffer>(std::max<size_t>(64, sel * sizeof(uint16_t)));
            d_vs = std::make_unique<Buffer>(std::max<size_t>(64, sel * sizeof(uint16_t)));
        } else {
            const size_t bytes = size_t(rows) * p::kv_nvfp4_bytes_per_row(n_kv, kHd);
            h_knv.assign(bytes, 0);
            h_vnv.assign(bytes, 0);
            d_k = std::make_unique<Buffer>(std::max<size_t>(64, bytes));
            d_v = std::make_unique<Buffer>(std::max<size_t>(64, bytes));
        }
    }

    void fill_random(std::mt19937& rng, float scale = 0.5f) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<float> tmp(size_t(n_kv) * size_t(kHd));
        for (int r = 0; r < rows; ++r) {
            for (float& x : tmp) x = dist(rng);
            store_host_row(r, tmp.data(), /*is_v=*/false);
            for (float& x : tmp) x = dist(rng);
            store_host_row(r, tmp.data(), /*is_v=*/true);
        }
        upload();
    }

    void fill_sentinel(uint8_t byte_val) {
        if (fmt == p::MuseKvFmt::Fp16) {
            std::memset(h_k16.data(), byte_val, h_k16.size() * sizeof(uint16_t));
            std::memset(h_v16.data(), byte_val ^ 0x5Au, h_v16.size() * sizeof(uint16_t));
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            std::memset(h_kc.data(), byte_val, h_kc.size());
            std::memset(h_vc.data(), byte_val ^ 0x5Au, h_vc.size());
            std::memset(h_ks.data(), byte_val ^ 0x33u, h_ks.size() * sizeof(uint16_t));
            std::memset(h_vs.data(), byte_val ^ 0xCCu, h_vs.size() * sizeof(uint16_t));
        } else {
            std::memset(h_knv.data(), byte_val, h_knv.size());
            std::memset(h_vnv.data(), byte_val ^ 0x5Au, h_vnv.size());
        }
        upload();
    }

    void store_host_row(int phys_row, const float* row_f32, bool is_v) {
        if (fmt == p::MuseKvFmt::Fp16) {
            auto& dst = is_v ? h_v16 : h_k16;
            const size_t base = size_t(phys_row) * size_t(n_kv) * size_t(kHd);
            for (int i = 0; i < n_kv * kHd; ++i) {
                dst[base + size_t(i)] = ggml_fp32_to_fp16(std::clamp(row_f32[i], -65504.0f, 65504.0f));
            }
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            auto& c = is_v ? h_vc : h_kc;
            auto& s = is_v ? h_vs : h_ks;
            const size_t cbase = size_t(phys_row) * size_t(n_kv) * size_t(kHd);
            const size_t sbase = size_t(phys_row) * size_t(n_kv) * size_t(kHd / 32);
            for (int blk = 0; blk < n_kv * (kHd / 32); ++blk) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(row_f32[blk * 32 + j]));
                const float d = amax / 127.0f;
                s[sbase + size_t(blk)] = ggml_fp32_to_fp16(d);
                for (int j = 0; j < 32; ++j) {
                    const float q = (d != 0.0f) ? std::clamp(std::roundf(row_f32[blk * 32 + j] / d), -127.0f, 127.0f) : 0.0f;
                    c[cbase + size_t(blk * 32 + j)] = int8_t(int(q));
                }
            }
        } else {
            auto& dst = is_v ? h_vnv : h_knv;
            const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kHd);
            const size_t hb = p::kv_nvfp4_bytes_per_head(kHd);
            for (int h = 0; h < n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(
                    row_f32 + size_t(h) * size_t(kHd), kHd,
                    dst.data() + size_t(phys_row) * rb + size_t(h) * hb);
            }
        }
    }

    void upload() {
        if (fmt == p::MuseKvFmt::Fp16) {
            d_k->put(h_k16.data(), h_k16.size() * sizeof(uint16_t));
            d_v->put(h_v16.data(), h_v16.size() * sizeof(uint16_t));
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            d_k->put(h_kc.data(), h_kc.size());
            d_v->put(h_vc.data(), h_vc.size());
            d_ks->put(h_ks.data(), h_ks.size() * sizeof(uint16_t));
            d_vs->put(h_vs.data(), h_vs.size() * sizeof(uint16_t));
        } else {
            d_k->put(h_knv.data(), h_knv.size());
            d_v->put(h_vnv.data(), h_vnv.size());
        }
    }

    void download() {
        if (fmt == p::MuseKvFmt::Fp16) {
            h_k16 = d_k->read<uint16_t>(h_k16.size());
            h_v16 = d_v->read<uint16_t>(h_v16.size());
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            h_kc = d_k->read<int8_t>(h_kc.size());
            h_vc = d_v->read<int8_t>(h_vc.size());
            h_ks = d_ks->read<uint16_t>(h_ks.size());
            h_vs = d_vs->read<uint16_t>(h_vs.size());
        } else {
            h_knv = d_k->read<uint8_t>(h_knv.size());
            h_vnv = d_v->read<uint8_t>(h_vnv.size());
        }
    }

    void dequant_head(int phys_row, int kvh, bool is_v, double* out128) const {
        if (fmt == p::MuseKvFmt::Fp16) {
            const auto& src = is_v ? h_v16 : h_k16;
            const size_t off = (size_t(phys_row) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
            for (int d = 0; d < kHd; ++d) out128[d] = double(ggml_fp16_to_fp32(src[off + size_t(d)]));
        } else if (fmt == p::MuseKvFmt::Q8_0) {
            const auto& c = is_v ? h_vc : h_kc;
            const auto& s = is_v ? h_vs : h_ks;
            const size_t coff = (size_t(phys_row) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
            const size_t soff = (size_t(phys_row) * size_t(n_kv) + size_t(kvh)) * size_t(kHd / 32);
            for (int d = 0; d < kHd; ++d) {
                const double sc = double(ggml_fp16_to_fp32(s[soff + size_t(d >> 5)]));
                out128[d] = double(c[coff + size_t(d)]) * sc;
            }
        } else {
            const auto& src = is_v ? h_vnv : h_knv;
            const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kHd);
            const size_t hb = p::kv_nvfp4_bytes_per_head(kHd);
            float tmp[kHd];
            p::kv_nvfp4_dequantize_head_host(
                src.data() + size_t(phys_row) * rb + size_t(kvh) * hb, kHd, tmp);
            for (int d = 0; d < kHd; ++d) out128[d] = double(tmp[d]);
        }
    }

    void* dev_k() const { return d_k->ptr; }
    void* dev_ks() const { return d_ks ? d_ks->ptr : nullptr; }
    void* dev_v() const { return d_v->ptr; }
    void* dev_vs() const { return d_vs ? d_vs->ptr : nullptr; }
};

void cpu_ref_attend_slot(const std::vector<float>& q_all,
                         const KvPool* pfx, const KvPool* sfx,
                         const p::MuseSlotKvDesc& slot,
                         int n_head, int n_kv, float scale, int window, int ring,
                         std::vector<float>& out_all, bool whole = false) {
    const int gqa = n_head / n_kv;
    double kv_k[kHd], kv_v[kHd];
    for (int t = 0; t < slot.n_tokens; ++t) {
        const int r = slot.row_off + t;
        const int64_t pos_q = slot.pos0 + int64_t(t);
        const int64_t lo = (window > 0) ? std::max<int64_t>(0, pos_q - int64_t(window) + 1) : 0;
        const int64_t hi = whole ? (slot.pos0 + int64_t(slot.n_tokens) - 1) : pos_q;
        const int64_t n_keys = hi - lo + 1;
        std::vector<double> scores(static_cast<size_t>(n_keys));
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / gqa;
            const float* qp = q_all.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t k = lo; k <= hi; ++k) {
                if (slot.pfx_len > 0 && k < slot.pfx_len) {
                    pfx->dequant_head(int(k), kvh, /*is_v=*/false, kv_k);
                } else {
                    const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k - slot.pfx_len);
                    sfx->dequant_head(phys, kvh, /*is_v=*/false, kv_k);
                }
                double dot = 0.0;
                for (int d = 0; d < kHd; ++d) dot += double(qp[d]) * kv_k[d];
                const double s = dot * double(scale);
                scores[size_t(k - lo)] = s;
                mx = std::max(mx, s);
            }
            double denom = 0.0;
            double acc[kHd]{};
            for (int64_t k = lo; k <= hi; ++k) {
                const double w = std::exp(scores[size_t(k - lo)] - mx);
                denom += w;
                if (slot.pfx_len > 0 && k < slot.pfx_len) {
                    pfx->dequant_head(int(k), kvh, /*is_v=*/true, kv_v);
                } else {
                    const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k - slot.pfx_len);
                    sfx->dequant_head(phys, kvh, /*is_v=*/true, kv_v);
                }
                for (int d = 0; d < kHd; ++d) acc[d] += w * kv_v[d];
            }
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            float* op = out_all.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
        }
    }
}

int test_default_off_contract(g::Stream s) {
    int bad = 0;
    struct RestoreGuard {
        ~RestoreGuard() {
            p::metal_muse_attn_batch_set_override(-1);
            p::metal_muse_kv_cow_set_override(-1);
            p::metal_muse_attn_batch_devq_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_muse_glimmer_override_for_test(-1);
        }
    } restore_guard;

    p::metal_muse_attn_batch_set_override(-1);
    p::metal_muse_kv_cow_set_override(-1);
    p::metal_muse_attn_batch_devq_set_override(-1);
    {
        // DEVQ graduates strictly to ON on apple10-ultra-96g+ && is_muse_glimmer && autotune=1,
        // and stays OFF (0 pipelines probed) on autotune=0, non-Muse, Pro 20c, Max 36c, M5 16G, and Apple9.
        auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t = md::hw_topo();
            t.is_apple10 = a10;
            t.is_apple11 = false;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib << 30;
            return t;
        };
        const auto ultra_256g = make_topo(true,  17, 64, 256);
        const auto pro_64g    = make_topo(true,  17, 20,  64);
        const auto max_36c    = make_topo(true,  17, 36, 128);
        const auto m5_16g     = make_topo(true,  17,  8,  16);
        const auto m4_16g     = make_topo(false, 16, 10,  16);

        // autotune=0 on Ultra+Muse -> OFF, 0 pipelines probed
        md::set_hw_topo_override_for_test(&ultra_256g);
        md::set_metal_autotune_override_for_test(0);
        md::set_metal_muse_glimmer_override_for_test(1);
        if (p::metal_muse_attn_batch_devq_flag_on() ||
            p::metal_muse_attn_batch_devq_enabled() ||
            p::muse_attn_batch_devq_pipelines_probed()) {
            std::printf("FAIL default_off(devq autotune=0): flag=%d enabled=%d probed=%d\n",
                        int(p::metal_muse_attn_batch_devq_flag_on()),
                        int(p::metal_muse_attn_batch_devq_enabled()),
                        int(p::muse_attn_batch_devq_pipelines_probed()));
            ++bad;
        }
        // non-Muse on Ultra autotune=1 -> OFF, 0 pipelines probed
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_muse_glimmer_override_for_test(0);
        if (p::metal_muse_attn_batch_devq_flag_on() ||
            p::metal_muse_attn_batch_devq_enabled() ||
            p::muse_attn_batch_devq_pipelines_probed()) {
            std::printf("FAIL default_off(devq non-Muse): flag=%d enabled=%d probed=%d\n",
                        int(p::metal_muse_attn_batch_devq_flag_on()),
                        int(p::metal_muse_attn_batch_devq_enabled()),
                        int(p::muse_attn_batch_devq_pipelines_probed()));
            ++bad;
        }
        // Unmeasured tiers with Muse + autotune=1 -> OFF, 0 pipelines probed
        md::set_metal_muse_glimmer_override_for_test(1);
        for (const auto& t : {max_36c, m5_16g, m4_16g}) {
            md::set_hw_topo_override_for_test(&t);
            if (p::metal_muse_attn_batch_devq_flag_on() ||
                p::metal_muse_attn_batch_devq_enabled() ||
                p::muse_attn_batch_devq_pipelines_probed()) {
                std::printf("FAIL default_off(devq unmeasured %dc/%lluG): flag=%d enabled=%d probed=%d\n",
                            t.gpu_cores, (unsigned long long) (t.host_ram_bytes >> 30),
                            int(p::metal_muse_attn_batch_devq_flag_on()),
                            int(p::metal_muse_attn_batch_devq_enabled()),
                            int(p::muse_attn_batch_devq_pipelines_probed()));
                ++bad;
            }
        }
        // Verified Apple10 (Pro 64G & Ultra 256G) + Muse + autotune=1 -> flag_on() == true (without probing yet),
        // override=0 -> false, autotune=0 -> false, non-Muse -> false
        for (const auto& t_ver : {pro_64g, ultra_256g}) {
            md::set_hw_topo_override_for_test(&t_ver);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_muse_glimmer_override_for_test(1);
            if (!p::metal_muse_attn_batch_devq_flag_on() || p::muse_attn_batch_devq_pipelines_probed()) {
                std::printf("FAIL tier_on(devq VerifiedA10+Muse %dc): flag=%d probed=%d\n",
                            t_ver.gpu_cores,
                            int(p::metal_muse_attn_batch_devq_flag_on()),
                            int(p::muse_attn_batch_devq_pipelines_probed()));
                ++bad;
            }
            p::metal_muse_attn_batch_devq_set_override(0);
            if (p::metal_muse_attn_batch_devq_flag_on() || p::muse_attn_batch_devq_pipelines_probed()) {
                std::printf("FAIL override_off(devq VerifiedA10+Muse %dc): flag=%d probed=%d\n",
                            t_ver.gpu_cores,
                            int(p::metal_muse_attn_batch_devq_flag_on()),
                            int(p::muse_attn_batch_devq_pipelines_probed()));
                ++bad;
            }
            p::metal_muse_attn_batch_devq_set_override(-1);
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);

        // Pure flag override check must not probe pipelines (host default non-Muse -> flag_on false).
        p::metal_muse_attn_batch_devq_set_override(1);
        const bool ov_on = p::metal_muse_attn_batch_devq_flag_on();
        p::metal_muse_attn_batch_devq_set_override(0);
        const bool ov_off = p::metal_muse_attn_batch_devq_flag_on();
        p::metal_muse_attn_batch_devq_set_override(-1);
        if (!ov_on || ov_off || p::metal_muse_attn_batch_devq_flag_on() ||
            p::muse_attn_batch_devq_pipelines_probed()) {
            std::printf("FAIL default_off(devq_override): ov_on=%d ov_off=%d env=%d probed=%d\n",
                        int(ov_on), int(ov_off), int(p::metal_muse_attn_batch_devq_flag_on()),
                        int(p::muse_attn_batch_devq_pipelines_probed()));
            ++bad;
        }
    }

    {
        // Pin autotune=0 (and Muse active) so rollback/OFF invariants are independent of host tier.
        md::set_metal_muse_glimmer_override_for_test(1);
        md::set_metal_autotune_override_for_test(0);
        if (p::metal_muse_attn_batch_enabled()) {
            std::printf("FAIL default_off: metal_muse_attn_batch_enabled() was true (autotune=0)\n");
            ++bad;
        }
        if (p::metal_muse_kv_cow_enabled()) {
            std::printf("FAIL default_off: metal_muse_kv_cow_enabled() was true (autotune=0)\n");
            ++bad;
        }
        if (p::muse_attn_batch_pipelines_probed() ||
            p::muse_attn_q8_v3_pipelines_probed() ||
            p::attn_q8_mpp_v3_pipelines_probed() ||
            p::muse_attn_q8_v4_pipelines_probed() ||
            p::muse_attn_q8_v5_pipelines_probed()) {
            std::printf("FAIL default_off: pipelines were probed while OFF (batch=%d cow_v3=%d solo_v3=%d v4=%d v5=%d)\n",
                        int(p::muse_attn_batch_pipelines_probed()),
                        int(p::muse_attn_q8_v3_pipelines_probed()),
                        int(p::attn_q8_mpp_v3_pipelines_probed()),
                        int(p::muse_attn_q8_v4_pipelines_probed()),
                        int(p::muse_attn_q8_v5_pipelines_probed()));
            ++bad;
        }
        // Capture-safe queries (allow_probe=false) before warmup MUST fail closed with 0 probe/compile!
        if (p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready || p::muse_attn_q8_v4_pipelines_probed() ||
            p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready || p::muse_attn_q8_v5_pipelines_probed()) {
            std::printf("FAIL default_off: muse_attn_q8_v4/v5_pipes(false) probed or returned ready before probe\n");
            ++bad;
        }
        if (p::muse_attn_batch_scratch_allocated_bytes() != 0) {
            std::printf("FAIL default_off: scratch_allocated_bytes=%zu != 0 while OFF\n",
                        p::muse_attn_batch_scratch_allocated_bytes());
            ++bad;
        }
        Buffer dummy(4096);
        p::MuseSlotKvDesc sl{};
        sl.row_off = 0; sl.n_tokens = 1; sl.pos0 = 0;
        sl.sfx_k = dummy.ptr; sl.sfx_v = dummy.ptr;
        const bool r1 = p::metal_muse_batch_store_and_attend(
            dummy.as<float>(), dummy.as<float>(), dummy.as<float>(), dummy.as<float>(),
            &sl, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128, 1.0f / std::sqrt(128.0f), 0, 0, s);
        const bool r2 = p::metal_muse_batch_kv_store(
            dummy.as<float>(), dummy.as<float>(), &sl, 1, 1, p::MuseKvFmt::Fp16, 2, 128, 0, s);
        const bool r3 = p::metal_muse_batch_attend_only(
            dummy.as<float>(), dummy.as<float>(), &sl, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128,
            1.0f / std::sqrt(128.0f), 0, 0, s);
        if (r1 || r2 || r3 || p::muse_attn_batch_pipelines_probed() ||
            p::muse_attn_q8_v3_pipelines_probed() ||
            p::attn_q8_mpp_v3_pipelines_probed() ||
            p::muse_attn_q8_v4_pipelines_probed() ||
            p::muse_attn_q8_v5_pipelines_probed() ||
            p::muse_attn_batch_scratch_allocated_bytes() != 0) {
            std::printf("FAIL default_off: calls while OFF triggered dispatch/probe/alloc (r=%d,%d,%d probed=%d,%d,%d,%d,%d bytes=%zu)\n",
                        int(r1), int(r2), int(r3), int(p::muse_attn_batch_pipelines_probed()),
                        int(p::muse_attn_q8_v3_pipelines_probed()), int(p::attn_q8_mpp_v3_pipelines_probed()),
                        int(p::muse_attn_q8_v4_pipelines_probed()), int(p::muse_attn_q8_v5_pipelines_probed()),
                        p::muse_attn_batch_scratch_allocated_bytes());
            ++bad;
        }

        // Verify non-Muse on apple10-64g+ and apple10-ultra-96g+ stays OFF under autotune=1 (0 pipelines probed, 0 bytes).
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_muse_glimmer_override_for_test(0);
        for (const auto& spec : {std::pair<int, int>{20, 64}, {64, 256}}) {
            md::MetalHwTopo fake_a10 = md::hw_topo();
            fake_a10.is_apple10 = true;
            fake_a10.gpu_gen = 17;
            fake_a10.gpu_cores = spec.first;
            fake_a10.host_ram_bytes = uint64_t(spec.second) << 30;
            md::set_hw_topo_override_for_test(&fake_a10);
            if (p::metal_muse_attn_batch_enabled() || p::metal_muse_kv_cow_enabled() ||
                p::muse_attn_batch_pipelines_probed() || p::muse_attn_q8_v4_pipelines_probed() ||
                p::muse_attn_q8_v5_pipelines_probed() ||
                p::muse_attn_batch_scratch_allocated_bytes() != 0) {
                std::printf("FAIL default_off: non-Muse on apple10 (%dc/%dG) enabled/probed\n",
                            spec.first, spec.second);
                ++bad;
            }
        }

        // Verify unmeasured / non-Pro-64G+ tiers (apple9-m4-16g, apple10-m5-16g, M5 Max 36c 128G) remain OFF even for MuseGlimmer.
        md::set_metal_muse_glimmer_override_for_test(1);
        struct TierSpec { bool a10; int gen; int cores; int ram_gib; };
        for (const TierSpec& spec : {TierSpec{false, 16, 10, 16}, TierSpec{true, 17, 8, 16}, TierSpec{true, 17, 36, 128}}) {
            md::MetalHwTopo fake = md::hw_topo();
            fake.is_apple10 = spec.a10;
            fake.gpu_gen = spec.gen;
            fake.gpu_cores = spec.cores;
            fake.host_ram_bytes = uint64_t(spec.ram_gib) << 30;
            md::set_hw_topo_override_for_test(&fake);
            if (p::metal_muse_attn_batch_enabled() || p::metal_muse_kv_cow_enabled() ||
                p::muse_attn_batch_pipelines_probed() || p::muse_attn_q8_v4_pipelines_probed() ||
                p::muse_attn_q8_v5_pipelines_probed() ||
                p::muse_attn_batch_scratch_allocated_bytes() != 0) {
                std::printf("FAIL default_off: unmeasured/non-64G+ tier (gen=%d %dc ram=%dG) enabled/probed\n",
                            spec.gen, spec.cores, spec.ram_gib);
                ++bad;
            }
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);

        if (bad == 0) {
            std::printf("PASS default_off: 0 pipelines probed, 0 bytes scratch\n");
        }
    }
    return bad;
}

int test_invalid_and_capture_guards(g::Stream s) {
    int bad = 0;
    Buffer q(4096 * 4), k(4096 * 4), v(4096 * 4), out(4096 * 4);
    Buffer kv_k(65536), kv_v(65536);
    p::MuseSlotKvDesc sl{};
    sl.row_off = 0; sl.n_tokens = 1; sl.pos0 = 1024;
    sl.sfx_k = kv_k.ptr; sl.sfx_v = kv_v.ptr;
    const float sc = 1.0f / std::sqrt(128.0f);

    auto expect_false = [&](bool r, const char* label) {
        if (r) {
            std::printf("FAIL guard(%s): expected false, got true\n", label);
            ++bad;
        }
    };
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &sl, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 64, sc, 0, 0, s),
                 "head_dim!=128");
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &sl, 1, 1, p::MuseKvFmt::Fp16, 6, 2, 128, sc, 0, 0, s),
                 "gqa=3");
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &sl, 0, 1, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 0, 0, s),
                 "n_slots=0");
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &sl, 65, 65, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 0, 0, s),
                 "n_slots=65");
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &sl, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 128, 0, s),
                 "window_without_ring");
    p::MuseSlotKvDesc bad_pfx = sl;
    bad_pfx.pfx_len = 100;
    bad_pfx.pfx_k = kv_k.ptr; bad_pfx.pfx_v = kv_v.ptr;
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &bad_pfx, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 0, 0, s),
                 "pfx_not_mult64");
    bad_pfx.pfx_len = 128; bad_pfx.pos0 = 64;
    expect_false(p::metal_muse_batch_store_and_attend(q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
                                                      &bad_pfx, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 0, 0, s),
                 "pos0<pfx_len");

    // Verify stream capture with unallocated scratch fails closed with 0 dispatches!
    g::Stream s_cap = nullptr;
    ck(g::stream_create(&s_cap));
    const uint64_t disp_before = g::metal::stats().dispatches;
    g::Graph graph = nullptr;
    ck(g::begin_capture(s_cap));
    // pos0 = 1024 -> needs split-K partial scratch on s_cap (which has never allocated scratch)
    const bool cap_r = p::metal_muse_batch_store_and_attend(
        q.as<float>(), k.as<float>(), v.as<float>(), out.as<float>(),
        &sl, 1, 1, p::MuseKvFmt::Fp16, 32, 2, 128, sc, 0, 0, s_cap);
    ck(g::end_capture(s_cap, &graph));
    if (graph) ck(g::graph_destroy(graph));
    ck(g::stream_destroy(s_cap));
    const uint64_t disp_after = g::metal::stats().dispatches;
    if (cap_r || disp_after != disp_before) {
        std::printf("FAIL guard(capture_unalloc_scratch): r=%d dispatches=%llu->%llu\n",
                    int(cap_r), (unsigned long long) disp_before, (unsigned long long) disp_after);
        ++bad;
    } else {
        std::printf("PASS guards: hostile args + capture-with-unallocated-scratch fail closed (0 dispatches)\n");
    }
    return bad;
}

int test_kv_store_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_kv = 2;
    const p::MuseKvFmt fmts[3] = {p::MuseKvFmt::Fp16, p::MuseKvFmt::Q8_0, p::MuseKvFmt::Nvfp4};

    // 1) SWA ring wrap-around store parity (ring = 6144, C = 16, mixed m = 1..4)
    for (p::MuseKvFmt fmt : fmts) {
        const int C = 16;
        const int ring = 6144;
        const int m_vals[16] = {1, 4, 3, 2, 4, 1, 3, 2, 4, 3, 1, 4, 2, 3, 1, 4};
        const int64_t pos_vals[16] = {
            0, 6142, 6143, 12287, 100, 6140, 12286, 3000,
            6141, 18430, 512, 6143, 4095, 12285, 6142, 24574
        };
        int total_rows = 0;
        std::vector<std::unique_ptr<KvPool>> gpu_pools, ref_pools;
        std::vector<p::MuseSlotKvDesc> slots(C);
        for (int i = 0; i < C; ++i) {
            gpu_pools.push_back(std::make_unique<KvPool>(fmt, ring, n_kv));
            ref_pools.push_back(std::make_unique<KvPool>(fmt, ring, n_kv));
            gpu_pools[i]->fill_sentinel(0xA5);
            ref_pools[i]->fill_sentinel(0xA5);
            slots[i].seq_id = i;
            slots[i].row_off = total_rows;
            slots[i].n_tokens = m_vals[i];
            slots[i].pos0 = pos_vals[i];
            slots[i].pfx_len = 0;
            slots[i].sfx_k = gpu_pools[i]->dev_k();
            slots[i].sfx_ks = gpu_pools[i]->dev_ks();
            slots[i].sfx_v = gpu_pools[i]->dev_v();
            slots[i].sfx_vs = gpu_pools[i]->dev_vs();
            total_rows += m_vals[i];
        }
        auto h_k = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -2.5f, 2.5f);
        auto h_v = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -2.5f, 2.5f);
        Buffer d_k(h_k), d_v(h_v);

        const bool ok = p::metal_muse_batch_kv_store(
            d_k.as<float>(), d_v.as<float>(), slots.data(), C, total_rows, fmt, n_kv, kHd, ring, s);
        ck(g::stream_synchronize(s));
        if (!ok) {
            std::printf("FAIL kv_store SWA(%s): dispatch returned false\n", fmt_name(fmt));
            ++bad;
            continue;
        }

        int mismatches = 0;
        for (int i = 0; i < C; ++i) {
            gpu_pools[i]->download();
            for (int t = 0; t < slots[i].n_tokens; ++t) {
                const int r = slots[i].row_off + t;
                const int phys = int((slots[i].pos0 + int64_t(t)) % int64_t(ring));
                ref_pools[i]->store_host_row(phys, h_k.data() + size_t(r) * size_t(n_kv * kHd), false);
                ref_pools[i]->store_host_row(phys, h_v.data() + size_t(r) * size_t(n_kv * kHd), true);
            }
            if (fmt == p::MuseKvFmt::Fp16) {
                if (gpu_pools[i]->h_k16 != ref_pools[i]->h_k16 || gpu_pools[i]->h_v16 != ref_pools[i]->h_v16) {
                    ++mismatches;
                }
            } else if (fmt == p::MuseKvFmt::Q8_0) {
                if (gpu_pools[i]->h_ks != ref_pools[i]->h_ks || gpu_pools[i]->h_vs != ref_pools[i]->h_vs) {
                    ++mismatches;
                }
                for (size_t j = 0; j < gpu_pools[i]->h_kc.size(); ++j) {
                    if (std::abs(int(gpu_pools[i]->h_kc[j]) - int(ref_pools[i]->h_kc[j])) > 1 ||
                        std::abs(int(gpu_pools[i]->h_vc[j]) - int(ref_pools[i]->h_vc[j])) > 1) {
                        ++mismatches;
                        break;
                    }
                }
            } else {
                if (gpu_pools[i]->h_knv != ref_pools[i]->h_knv || gpu_pools[i]->h_vnv != ref_pools[i]->h_vnv) {
                    ++mismatches;
                }
            }
        }
        if (mismatches > 0) {
            std::printf("FAIL kv_store SWA(%s): %d slot mismatches\n", fmt_name(fmt), mismatches);
            ++bad;
        } else {
            std::printf("PASS kv_store SWA(%s): C=%d ring=%d wrap-around exact\n", fmt_name(fmt), C, ring);
        }
    }

    // 2) Global CoW store parity (verifies immutable pfx untouched & sfx[pos - pfx_len] exact)
    for (p::MuseKvFmt fmt : fmts) {
        const int C = 8;
        const int pfx_len = 1024;
        const int sfx_cap = 64;
        KvPool pfx_gpu(fmt, pfx_len, n_kv), pfx_ref(fmt, pfx_len, n_kv);
        pfx_gpu.fill_sentinel(0x7E);
        pfx_ref.fill_sentinel(0x7E);

        int total_rows = 0;
        std::vector<std::unique_ptr<KvPool>> sfx_gpu, sfx_ref;
        std::vector<p::MuseSlotKvDesc> slots(C);
        for (int i = 0; i < C; ++i) {
            sfx_gpu.push_back(std::make_unique<KvPool>(fmt, sfx_cap, n_kv));
            sfx_ref.push_back(std::make_unique<KvPool>(fmt, sfx_cap, n_kv));
            sfx_gpu[i]->fill_sentinel(0x3C);
            sfx_ref[i]->fill_sentinel(0x3C);
            const int m = (i % 4) + 1;
            slots[i].seq_id = i;
            slots[i].row_off = total_rows;
            slots[i].n_tokens = m;
            slots[i].pos0 = pfx_len + i * 5;
            slots[i].pfx_len = pfx_len;
            slots[i].pfx_k = pfx_gpu.dev_k();
            slots[i].pfx_ks = pfx_gpu.dev_ks();
            slots[i].pfx_v = pfx_gpu.dev_v();
            slots[i].pfx_vs = pfx_gpu.dev_vs();
            slots[i].sfx_k = sfx_gpu[i]->dev_k();
            slots[i].sfx_ks = sfx_gpu[i]->dev_ks();
            slots[i].sfx_v = sfx_gpu[i]->dev_v();
            slots[i].sfx_vs = sfx_gpu[i]->dev_vs();
            total_rows += m;
        }
        auto h_k = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -2.5f, 2.5f);
        auto h_v = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -2.5f, 2.5f);
        Buffer d_k(h_k), d_v(h_v);

        const bool ok = p::metal_muse_batch_kv_store(
            d_k.as<float>(), d_v.as<float>(), slots.data(), C, total_rows, fmt, n_kv, kHd, /*ring=*/0, s);
        ck(g::stream_synchronize(s));
        if (!ok) {
            std::printf("FAIL kv_store CoW(%s): dispatch returned false\n", fmt_name(fmt));
            ++bad;
            continue;
        }

        pfx_gpu.download();
        bool pfx_intact = true;
        if (fmt == p::MuseKvFmt::Fp16)      pfx_intact = (pfx_gpu.h_k16 == pfx_ref.h_k16 && pfx_gpu.h_v16 == pfx_ref.h_v16);
        else if (fmt == p::MuseKvFmt::Q8_0) pfx_intact = (pfx_gpu.h_kc == pfx_ref.h_kc && pfx_gpu.h_vc == pfx_ref.h_vc &&
                                                          pfx_gpu.h_ks == pfx_ref.h_ks && pfx_gpu.h_vs == pfx_ref.h_vs);
        else                                pfx_intact = (pfx_gpu.h_knv == pfx_ref.h_knv && pfx_gpu.h_vnv == pfx_ref.h_vnv);

        int mismatches = pfx_intact ? 0 : 1000;
        for (int i = 0; i < C; ++i) {
            sfx_gpu[i]->download();
            for (int t = 0; t < slots[i].n_tokens; ++t) {
                const int r = slots[i].row_off + t;
                const int phys = int(slots[i].pos0 - pfx_len) + t;
                sfx_ref[i]->store_host_row(phys, h_k.data() + size_t(r) * size_t(n_kv * kHd), false);
                sfx_ref[i]->store_host_row(phys, h_v.data() + size_t(r) * size_t(n_kv * kHd), true);
            }
            if (fmt == p::MuseKvFmt::Fp16) {
                if (sfx_gpu[i]->h_k16 != sfx_ref[i]->h_k16 || sfx_gpu[i]->h_v16 != sfx_ref[i]->h_v16) ++mismatches;
            } else if (fmt == p::MuseKvFmt::Q8_0) {
                if (sfx_gpu[i]->h_ks != sfx_ref[i]->h_ks || sfx_gpu[i]->h_vs != sfx_ref[i]->h_vs) ++mismatches;
                for (size_t j = 0; j < sfx_gpu[i]->h_kc.size(); ++j) {
                    if (std::abs(int(sfx_gpu[i]->h_kc[j]) - int(sfx_ref[i]->h_kc[j])) > 1 ||
                        std::abs(int(sfx_gpu[i]->h_vc[j]) - int(sfx_ref[i]->h_vc[j])) > 1) {
                        ++mismatches;
                        break;
                    }
                }
            } else {
                if (sfx_gpu[i]->h_knv != sfx_ref[i]->h_knv || sfx_gpu[i]->h_vnv != sfx_ref[i]->h_vnv) ++mismatches;
            }
        }
        if (mismatches > 0) {
            std::printf("FAIL kv_store CoW(%s): pfx_intact=%d mismatches=%d\n", fmt_name(fmt), int(pfx_intact), mismatches);
            ++bad;
        } else {
            std::printf("PASS kv_store CoW(%s): C=%d pfx untouched, sfx exact\n", fmt_name(fmt), C);
        }
    }
    return bad;
}

int test_swa_attention_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kHd));
    const p::MuseKvFmt fmts[2] = {p::MuseKvFmt::Q8_0, p::MuseKvFmt::Fp16};

    struct Case {
        const char* name;
        int C;
        int m;
        int n_head;
        int n_kv;
        int window;
        int ring;
    };
    const Case cases[] = {
        {"C1_m1_W4096",    1,  1, 32, 2, 4096, 6144},
        {"C4_m3_W4096",    4,  3, 32, 2, 4096, 6144},
        {"C8_m33_W4096",   8, 33, 32, 2, 4096, 6144},
        {"C16_m1_W4096",  16,  1, 32, 2, 4096, 6144},
        {"C16_m4_W4096",  16,  4, 32, 2, 4096, 6144},
        {"C8_m4_small",    8,  4, 32, 2,  128,  192},
        {"C4_m2_gqa4",     4,  2,  8, 2,  256,  384},
        {"C4_m2_gqa8",     4,  2, 16, 2,  256,  384},
        {"C4_m2_gqa32",    4,  2, 64, 2,  256,  384},
    };

    for (p::MuseKvFmt fmt : fmts) {
        for (const Case& tc : cases) {
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(tc.C);
            int total_rows = 0;
            for (int i = 0; i < tc.C; ++i) {
                pools.push_back(std::make_unique<KvPool>(fmt, tc.ring, tc.n_kv));
                pools[i]->fill_random(rng, 0.45f);
                // Spread positions from short context (100) through ring wrap-around (6500 or 3*ring)
                int64_t pos0 = 0;
                if (tc.ring >= 6144) {
                    const int64_t spread[16] = {
                        100, 512, 1500, 4095, 4096, 5500, 6142, 6143,
                        6144, 6200, 6500, 200, 3900, 6141, 6400, 4800
                    };
                    pos0 = spread[i % 16];
                } else {
                    pos0 = 32 + int64_t(i) * (tc.ring / 2 + 17);
                }
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = tc.m;
                slots[i].pos0 = pos0;
                slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
                total_rows += tc.m;
            }
            auto h_q = rand_vec(size_t(total_rows) * size_t(tc.n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_k = rand_vec(size_t(total_rows) * size_t(tc.n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_v = rand_vec(size_t(total_rows) * size_t(tc.n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));

            const bool ok = p::metal_muse_batch_store_and_attend(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
                slots.data(), tc.C, total_rows, fmt, tc.n_head, tc.n_kv, kHd,
                scale, tc.window, tc.ring, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL SWA %s (%s): dispatch returned false\n", tc.name, fmt_name(fmt));
                ++bad;
                continue;
            }
            for (int i = 0; i < tc.C; ++i) pools[i]->download();
            auto got = d_out.read<float>(h_q.size());
            std::vector<float> ref(h_q.size(), 0.0f);
            for (int i = 0; i < tc.C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i],
                                    tc.n_head, tc.n_kv, scale, tc.window, tc.ring, ref);
            }
            const Metrics m = eval_metrics(got, ref);
            const bool pass = (m.nonfinite == 0 && m.max_abs <= 2e-3 && m.cos_sim >= 0.99999);
            std::printf("%s SWA %s (%s): max_abs=%.3e cos=%.7f nonfin=%d\n",
                        pass ? "PASS" : "FAIL", tc.name, fmt_name(fmt), m.max_abs, m.cos_sim, m.nonfinite);
            if (!pass) ++bad;
        }
    }
    return bad;
}

int test_cow_cascade_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 32, n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    const p::MuseKvFmt fmts[3] = {p::MuseKvFmt::Fp16, p::MuseKvFmt::Q8_0, p::MuseKvFmt::Nvfp4};

    for (p::MuseKvFmt fmt : fmts) {
        // Case A: Homogeneous shared prefix C=16, pfx_len=2048, sfx_len=1..128, m=1 and m=4
        for (int m : {1, 4}) {
            const int C = 16;
            const int pfx_len = 2048;
            const int sfx_cap = 160;
            KvPool pfx(fmt, pfx_len, n_kv);
            pfx.fill_random(rng, 0.45f);

            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<p::MuseSlotKvDesc> slots(C);
            int total_rows = 0;
            for (int i = 0; i < C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(fmt, sfx_cap, n_kv));
                sfx[i]->fill_random(rng, 0.45f);
                const int sfx_prior = (i * 8) % 125;  // 0..124 -> total sfx 1..128
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = m;
                slots[i].pos0 = int64_t(pfx_len + sfx_prior);
                slots[i].pfx_len = pfx_len;
                slots[i].pfx_k = pfx.dev_k();
                slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v = pfx.dev_v();
                slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k = sfx[i]->dev_k();
                slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v = sfx[i]->dev_v();
                slots[i].sfx_vs = sfx[i]->dev_vs();
                total_rows += m;
            }
            auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_k = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_v = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));

            const bool ok = p::metal_muse_batch_store_and_attend(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
                slots.data(), C, total_rows, fmt, n_head, n_kv, kHd, scale, 0, 0, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL CoW_Homo C16_m%d (%s): dispatch false\n", m, fmt_name(fmt));
                ++bad;
                continue;
            }
            for (int i = 0; i < C; ++i) sfx[i]->download();
            auto got = d_out.read<float>(h_q.size());
            std::vector<float> ref(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, &pfx, sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref);
            }
            const Metrics met = eval_metrics(got, ref);
            const bool pass = (met.nonfinite == 0 && met.max_abs <= 2e-3 && met.cos_sim >= 0.99999);
            std::printf("%s CoW_Homo C16_m%d_pfx2048 (%s): max_abs=%.3e cos=%.7f nonfin=%d\n",
                        pass ? "PASS" : "FAIL", m, fmt_name(fmt), met.max_abs, met.cos_sim, met.nonfinite);
            if (!pass) ++bad;
        }

        // Case B: Heterogeneous C=8 (4 slots slab A pfx=1024, 2 slots slab B pfx=512, 2 slots pfx=0)
        {
            const int C = 8;
            KvPool pfxA(fmt, 1024, n_kv); pfxA.fill_random(rng, 0.45f);
            KvPool pfxB(fmt,  512, n_kv); pfxB.fill_random(rng, 0.45f);
            std::vector<std::unique_ptr<KvPool>> sfx(C);
            std::vector<const KvPool*> pfx_ptrs(C, nullptr);
            std::vector<p::MuseSlotKvDesc> slots(C);
            const int m_arr[8] = {1, 3, 2, 4, 2, 1, 3, 4};
            int total_rows = 0;
            for (int i = 0; i < C; ++i) {
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = m_arr[i];
                if (i < 4) {
                    sfx[i] = std::make_unique<KvPool>(fmt, 128, n_kv);
                    sfx[i]->fill_random(rng, 0.45f);
                    pfx_ptrs[i] = &pfxA;
                    slots[i].pfx_len = 1024;
                    slots[i].pos0 = 1024 + i * 19;
                    slots[i].pfx_k = pfxA.dev_k(); slots[i].pfx_ks = pfxA.dev_ks();
                    slots[i].pfx_v = pfxA.dev_v(); slots[i].pfx_vs = pfxA.dev_vs();
                } else if (i < 6) {
                    sfx[i] = std::make_unique<KvPool>(fmt, 128, n_kv);
                    sfx[i]->fill_random(rng, 0.45f);
                    pfx_ptrs[i] = &pfxB;
                    slots[i].pfx_len = 512;
                    slots[i].pos0 = 512 + (i - 4) * 40;
                    slots[i].pfx_k = pfxB.dev_k(); slots[i].pfx_ks = pfxB.dev_ks();
                    slots[i].pfx_v = pfxB.dev_v(); slots[i].pfx_vs = pfxB.dev_vs();
                } else {
                    const int pos0 = (i == 6) ? 200 : 1500;
                    sfx[i] = std::make_unique<KvPool>(fmt, pos0 + 32, n_kv);
                    sfx[i]->fill_random(rng, 0.45f);
                    slots[i].pfx_len = 0;
                    slots[i].pos0 = pos0;
                }
                slots[i].sfx_k = sfx[i]->dev_k(); slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v = sfx[i]->dev_v(); slots[i].sfx_vs = sfx[i]->dev_vs();
                total_rows += m_arr[i];
            }
            auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_k = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_v = rand_vec(size_t(total_rows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));

            const bool ok = p::metal_muse_batch_store_and_attend(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
                slots.data(), C, total_rows, fmt, n_head, n_kv, kHd, scale, 0, 0, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL CoW_Hetero C8 (%s): dispatch false\n", fmt_name(fmt));
                ++bad;
            } else {
                for (int i = 0; i < C; ++i) sfx[i]->download();
                auto got = d_out.read<float>(h_q.size());
                std::vector<float> ref(h_q.size(), 0.0f);
                for (int i = 0; i < C; ++i) {
                    cpu_ref_attend_slot(h_q, pfx_ptrs[i], sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref);
                }
                const Metrics met = eval_metrics(got, ref);
                const bool pass = (met.nonfinite == 0 && met.max_abs <= 2e-3 && met.cos_sim >= 0.99999);
                std::printf("%s CoW_Hetero C8_4A_2B_2none (%s): max_abs=%.3e cos=%.7f nonfin=%d\n",
                            pass ? "PASS" : "FAIL", fmt_name(fmt), met.max_abs, met.cos_sim, met.nonfinite);
                if (!pass) ++bad;
            }
        }

        // Case C: Single-seq suffix prefill (n=64 single-chunk, n=300 multi-chunk 256+44)
        for (int n_tok : {64, 300}) {
            const int pfx_len = 1024;
            const int sfx_prior = 17;
            KvPool pfx(fmt, pfx_len, n_kv); pfx.fill_random(rng, 0.45f);
            KvPool sfx(fmt, sfx_prior + n_tok + 16, n_kv); sfx.fill_random(rng, 0.45f);
            p::MuseSlotKvDesc sl{};
            sl.seq_id = 0;
            sl.row_off = 0;
            sl.n_tokens = n_tok;
            sl.pos0 = int64_t(pfx_len + sfx_prior);
            sl.pfx_len = pfx_len;
            sl.pfx_k = pfx.dev_k(); sl.pfx_ks = pfx.dev_ks();
            sl.pfx_v = pfx.dev_v(); sl.pfx_vs = pfx.dev_vs();
            sl.sfx_k = sfx.dev_k(); sl.sfx_ks = sfx.dev_ks();
            sl.sfx_v = sfx.dev_v(); sl.sfx_vs = sfx.dev_vs();

            auto h_q = rand_vec(size_t(n_tok) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_k = rand_vec(size_t(n_tok) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            auto h_v = rand_vec(size_t(n_tok) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));

            const bool ok = p::metal_muse_batch_store_and_attend(
                d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
                &sl, 1, n_tok, fmt, n_head, n_kv, kHd, scale, 0, 0, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL CoW_SuffixPrefill n=%d (%s): dispatch false\n", n_tok, fmt_name(fmt));
                ++bad;
                continue;
            }
            sfx.download();
            auto got = d_out.read<float>(h_q.size());
            std::vector<float> ref(h_q.size(), 0.0f);
            cpu_ref_attend_slot(h_q, &pfx, &sfx, sl, n_head, n_kv, scale, 0, 0, ref);
            const Metrics met = eval_metrics(got, ref);
            const bool pass = (met.nonfinite == 0 && met.max_abs <= 2e-3 && met.cos_sim >= 0.99999);
            std::printf("%s CoW_SuffixPrefill C1_n%d (%s): max_abs=%.3e cos=%.7f nonfin=%d\n",
                        pass ? "PASS" : "FAIL", n_tok, fmt_name(fmt), met.max_abs, met.cos_sim, met.nonfinite);
            if (!pass) ++bad;
        }
    }

    // Case D: Standalone KV_COW=1 with ATTN_BATCH=0 (C=1 boundary sfx_len=1)
    {
        p::metal_muse_attn_batch_set_override(0);
        p::metal_muse_kv_cow_set_override(1);
        const int pfx_len = 1024;
        KvPool pfx(p::MuseKvFmt::Q8_0, pfx_len, n_kv); pfx.fill_random(rng, 0.45f);
        KvPool sfx(p::MuseKvFmt::Q8_0, 16, n_kv); sfx.fill_random(rng, 0.45f);
        p::MuseSlotKvDesc sl{};
        sl.seq_id = 0; sl.row_off = 0; sl.n_tokens = 1;
        sl.pos0 = pfx_len; sl.pfx_len = pfx_len;
        sl.pfx_k = pfx.dev_k(); sl.pfx_ks = pfx.dev_ks();
        sl.pfx_v = pfx.dev_v(); sl.pfx_vs = pfx.dev_vs();
        sl.sfx_k = sfx.dev_k(); sl.sfx_ks = sfx.dev_ks();
        sl.sfx_v = sfx.dev_v(); sl.sfx_vs = sfx.dev_vs();
        auto h_q = rand_vec(size_t(n_head * kHd), rng, -0.5f, 0.5f);
        auto h_k = rand_vec(size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_v = rand_vec(size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));

        const bool ok = p::metal_muse_batch_store_and_attend(
            d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
            &sl, 1, 1, p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
        ck(g::stream_synchronize(s));
        p::metal_muse_attn_batch_set_override(1);
        if (!ok) {
            std::printf("FAIL CoW_Standalone C1_m1 (q8_0): dispatch false\n");
            ++bad;
        } else {
            sfx.download();
            auto got = d_out.read<float>(h_q.size());
            std::vector<float> ref(h_q.size(), 0.0f);
            cpu_ref_attend_slot(h_q, &pfx, &sfx, sl, n_head, n_kv, scale, 0, 0, ref);
            const Metrics met = eval_metrics(got, ref);
            const bool pass = (met.nonfinite == 0 && met.max_abs <= 2e-3 && met.cos_sim >= 0.99999);
            std::printf("%s CoW_Standalone C1_m1_boundary (q8_0): max_abs=%.3e cos=%.7f\n",
                        pass ? "PASS" : "FAIL", met.max_abs, met.cos_sim);
            if (!pass) ++bad;
        }
    }
    return bad;
}

int test_flash128_gqa_dkv_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct RestoreGuard {
        ~RestoreGuard() {
            p::metal_flash128_gqa_dkv_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_metal_muse_glimmer_override_for_test(-1);
        }
    } guard;

    // Force-enable flash128_gqa_dkv under synthetic apple10-64g+ MuseGlimmer so DKV is ALWAYS tested
    // regardless of host tier or caller env vars.
    md::MetalHwTopo fake_pro = md::hw_topo();
    fake_pro.is_apple10 = true;
    fake_pro.is_apple11 = false;
    fake_pro.gpu_gen = 17;
    fake_pro.gpu_cores = 20;
    fake_pro.host_ram_bytes = uint64_t(64) << 30;
    md::set_hw_topo_override_for_test(&fake_pro);
    md::set_metal_force_m3_override_for_test(0);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_muse_glimmer_override_for_test(1);
    p::metal_flash128_gqa_dkv_set_override(1);
    if (!p::metal_flash128_gqa_dkv_flag_on()) {
        std::printf("FAIL Flash128_DKV: metal_flash128_gqa_dkv_flag_on() expected true with override=1\n");
        return 1;
    }

    const int n_head = 32, n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    struct DkvCase {
        const char* name;
        int pos;
        int rows;
        int window;
        int ring;
        int pool_rows;
        bool whole;
    };
    const DkvCase cases[] = {
        // Long-context global (k_len >= 8192 -> poly_flash_128_gqa16_32x64_dkv_f16):
        //   partial tile (m_tot=80) and exact 4x16K suffix (m_tot=320).
        {"dkv_32x64_global_tail",  8192,  5,    0,    0, 8224, false},
        {"dkv_32x64_global_sfx20", 8192, 20,    0,    0, 8224, false},
        // Non-causal whole=true bidirectional attention on linear DKV:
        {"dkv_32x64_whole_true",    256, 20,    0,    0,  320, true},
        // Non-wrapping SWA (pos + rows <= ring) including exact boundary pos + rows == ring:
        {"dkv_32x64_swa_linear",    320, 20,  128,  512,  512, false},
        {"dkv_32x64_swa_exact_end", 492, 20,  128,  512,  512, false},
        {"dkv_32x64_swa_long",     8192,  5, 4096, 8256, 8256, false},
        // Wrapping SWA (pos + rows == ring + 1 and pos + rows > ring):
        // FP16 bypasses linear DKV cleanly; Q8_0 uses wrapped-ring linearization in poly_q8_to_f16_kv_128.
        {"swa_ring_plus1_wrap",     493, 20,  128,  512,  512, false},
        {"swa_ring_wrap_fallback",  240, 32,  128,  256,  256, false},
    };

    for (const p::MuseKvFmt fmt : {p::MuseKvFmt::Fp16, p::MuseKvFmt::Q8_0}) {
        const bool is_q8 = (fmt == p::MuseKvFmt::Q8_0);
        const double abs_tol = is_q8 ? 3.5e-3 : 2.0e-3;
        for (const DkvCase& c : cases) {
            KvPool pool(fmt, c.pool_rows, n_kv);
            pool.fill_random(rng, 0.35f);
            auto h_q = rand_vec(size_t(c.rows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));

            const p::Kvq8 kq = is_q8
                ? p::Kvq8{static_cast<const int8_t*>(pool.dev_k()), static_cast<const uint16_t*>(pool.dev_ks())}
                : p::Kvq8{};
            const p::Kvq8 vq = is_q8
                ? p::Kvq8{static_cast<const int8_t*>(pool.dev_v()), static_cast<const uint16_t*>(pool.dev_vs())}
                : p::Kvq8{};
            p::attend_batch(nullptr, d_q.as<float>(),
                            is_q8 ? nullptr : static_cast<const uint16_t*>(pool.dev_k()),
                            is_q8 ? nullptr : static_cast<const uint16_t*>(pool.dev_v()),
                            int64_t(c.pos), c.rows, nullptr, 0, nullptr, d_out.as<float>(),
                            kHd, n_head, n_kv, scale, s, c.window, c.ring, c.whole, kq, vq);
            ck(g::stream_synchronize(s));

            auto got = d_out.read<float>(h_q.size());
            std::vector<float> ref(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{};
            sl.row_off = 0;
            sl.n_tokens = c.rows;
            sl.pos0 = int64_t(c.pos);
            sl.pfx_len = 0;
            cpu_ref_attend_slot(h_q, nullptr, &pool, sl, n_head, n_kv, scale, c.window, c.ring, ref, c.whole);
            const Metrics met = eval_metrics(got, ref);
            const bool pass = (met.nonfinite == 0 && met.max_abs <= abs_tol && met.cos_sim >= 0.99999);
            std::printf("%s Flash128_DKV %-23s (%s): max_abs=%.3e cos=%.7f\n",
                        pass ? "PASS" : "FAIL", c.name, fmt_name(fmt), met.max_abs, met.cos_sim);
            if (!pass) ++bad;
        }
    }

    // Wrapped-ring SWA Q8_0 parity (flash128_gqa_dkv ON vs OFF and vs CPU FP64)
    // across all ring-boundary, alignment, tail-row, and Muse-30B 32K prefill chunk shapes.
    {
        struct SwaWrapCase {
            const char* name;
            int pos;
            int rows;
            int window;
            int ring;
            bool whole;
        };
        const SwaWrapCase wrap_cases[] = {
            {"swa_pos0_r64_w128_ring256",           0,   64,  128,  256, false},
            {"swa_pos127_r64_w128_ring256",       127,   64,  128,  256, false},
            {"swa_pos192_r64_w128_ring256",       192,   64,  128,  256, false},
            {"swa_pos200_r128_w128_ring256",      200,  128,  128,  256, false},
            {"swa_pos200_r129_klen_eq_ring256",   200,  129,  128,  256, false},
            {"swa_pos4096_r512_w2048_ring6144",  4096,  512, 2048, 6144, false},
            {"swa_pos8192_r4096_w2048_ring6144", 8192, 4096, 2048, 6144, false},
            {"swa_pos12345_r13_w2048_ring6144", 12345,   13, 2048, 6144, false},
            {"global_pos2048_r64_linear",        2048,   64,    0,    0, false},
            {"swa_pos8191_r64_slot0_ring6144",   8191,   64, 2048, 6144, false},
            {"swa_pos200_r128_whole_ring256",     200,  128,  128,  256, true},
        };

        auto cpu_ref_rows = [&](const std::vector<float>& q_all, const KvPool& pool,
                                int64_t pos0, int total_rows, int window, int ring, bool whole,
                                const std::vector<int>& check_rows,
                                std::vector<float>& got_sub, std::vector<float>& ref_sub,
                                const std::vector<float>& got_all) {
            const int gqa = n_head / n_kv;
            const size_t row_el = size_t(n_head) * size_t(kHd);
            got_sub.resize(check_rows.size() * row_el);
            ref_sub.assign(check_rows.size() * row_el, 0.0f);
            double kv_k[kHd], kv_v[kHd];
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const int t = check_rows[ri];
                std::memcpy(got_sub.data() + ri * row_el, got_all.data() + size_t(t) * row_el,
                            row_el * sizeof(float));
                const int64_t pos_q = pos0 + int64_t(t);
                const int64_t lo = (window > 0) ? std::max<int64_t>(0, pos_q - int64_t(window) + 1) : 0;
                const int64_t hi = whole ? (pos0 + int64_t(total_rows) - 1) : pos_q;
                std::vector<double> scores(size_t(hi - lo + 1));
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / gqa;
                    const float* qp = q_all.data() + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(kHd);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int64_t k = lo; k <= hi; ++k) {
                        const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k);
                        pool.dequant_head(phys, kvh, /*is_v=*/false, kv_k);
                        double dot = 0.0;
                        for (int d = 0; d < kHd; ++d) dot += double(qp[d]) * kv_k[d];
                        const double sc_val = dot * double(scale);
                        scores[size_t(k - lo)] = sc_val;
                        mx = std::max(mx, sc_val);
                    }
                    double denom = 0.0;
                    double acc[kHd]{};
                    for (int64_t k = lo; k <= hi; ++k) {
                        const double w = std::exp(scores[size_t(k - lo)] - mx);
                        denom += w;
                        const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k);
                        pool.dequant_head(phys, kvh, /*is_v=*/true, kv_v);
                        for (int d = 0; d < kHd; ++d) acc[d] += w * kv_v[d];
                    }
                    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                    float* op = ref_sub.data() + (ri * size_t(n_head) + size_t(h)) * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
                }
            }
        };

        for (const SwaWrapCase& wc : wrap_cases) {
            const int pool_rows = (wc.ring > 0) ? wc.ring : (wc.pos + wc.rows);
            KvPool pool(p::MuseKvFmt::Q8_0, pool_rows, n_kv);
            pool.fill_random(rng, 0.35f);
            auto h_q = rand_vec(size_t(wc.rows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
            Buffer d_q(h_q), d_out_off(h_q.size() * sizeof(float)), d_out_on(h_q.size() * sizeof(float));
            const p::Kvq8 kq{static_cast<const int8_t*>(pool.dev_k()),
                             static_cast<const uint16_t*>(pool.dev_ks())};
            const p::Kvq8 vq{static_cast<const int8_t*>(pool.dev_v()),
                             static_cast<const uint16_t*>(pool.dev_vs())};

            // 1) Baseline OFF (old poly_flash_pack_q_128 + poly_flash_128_64x64_1 / 32x32d_1 path)
            p::metal_flash_kv16_release_stream(s);
            p::metal_flash128_gqa_dkv_set_override(0);
            ck(g::memset_async(d_out_off.ptr, 0xFF, h_q.size() * sizeof(float), s));
            p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                            int64_t(wc.pos), wc.rows, nullptr, 0, nullptr, d_out_off.as<float>(),
                            kHd, n_head, n_kv, scale, s, wc.window, wc.ring, wc.whole, kq, vq);
            ck(g::stream_synchronize(s));
            const size_t kv16_off = p::metal_flash_kv16_allocated_bytes();

            // 2) Wrapped-ring DKV ON (poly_q8_to_f16_kv_128 + poly_flash_128_gqa16_32x64_dkv_f16)
            p::metal_flash128_gqa_dkv_set_override(1);
            ck(g::memset_async(d_out_on.ptr, 0xFF, h_q.size() * sizeof(float), s));
            p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                            int64_t(wc.pos), wc.rows, nullptr, 0, nullptr, d_out_on.as<float>(),
                            kHd, n_head, n_kv, scale, s, wc.window, wc.ring, wc.whole, kq, vq);
            ck(g::stream_synchronize(s));
            const size_t kv16_on = p::metal_flash_kv16_allocated_bytes();

            const auto got_off = d_out_off.read<float>(h_q.size());
            const auto got_on  = d_out_on.read<float>(h_q.size());
            const Metrics vs_off = eval_metrics(got_on, got_off);

            std::vector<int> cpu_rows;
            if (wc.rows <= 256) {
                cpu_rows.resize(size_t(wc.rows));
                for (int t = 0; t < wc.rows; ++t) cpu_rows[size_t(t)] = t;
            } else {
                auto add_row = [&](int t) {
                    if (t >= 0 && t < wc.rows &&
                        std::find(cpu_rows.begin(), cpu_rows.end(), t) == cpu_rows.end()) {
                        cpu_rows.push_back(t);
                    }
                };
                for (int t = 0; t < 8; ++t) add_row(t);
                for (int t = wc.rows / 2 - 4; t < wc.rows / 2 + 4; ++t) add_row(t);
                for (int t = wc.rows - 8; t < wc.rows; ++t) add_row(t);
                if (wc.ring > 0) {
                    const int64_t rem = int64_t(wc.pos) % int64_t(wc.ring);
                    const int t_wrap = (rem == 0) ? 0 : int(int64_t(wc.ring) - rem);
                    for (int dt = -2; dt <= 2; ++dt) add_row(t_wrap + dt);
                }
            }
            std::vector<float> got_sub, ref_sub;
            cpu_ref_rows(h_q, pool, int64_t(wc.pos), wc.rows, wc.window, wc.ring, wc.whole,
                         cpu_rows, got_sub, ref_sub, got_on);
            const Metrics vs_cpu = eval_metrics(got_sub, ref_sub);

            const bool path_ok = (kv16_off == 0 && kv16_on > 0);
            const bool pass = path_ok &&
                              vs_off.nonfinite == 0 && vs_off.max_abs <= 3.5e-3 && vs_off.cos_sim >= 0.99999 &&
                              vs_cpu.nonfinite == 0 && vs_cpu.max_abs <= 3.5e-3 && vs_cpu.cos_sim >= 0.99999;
            std::printf("%s Flash128_DKV_SWA %-32s: vs_off(max=%.3e cos=%.7f) vs_cpu[%zu r](max=%.3e cos=%.7f) kv16=%zu->%zu\n",
                        pass ? "PASS" : "FAIL", wc.name,
                        vs_off.max_abs, vs_off.cos_sim,
                        cpu_rows.size(), vs_cpu.max_abs, vs_cpu.cos_sim,
                        kv16_off, kv16_on);
            if (!pass) ++bad;
        }
    }

    // Verify k_len > ring Q8_0 wrapped SWA bypasses linearized DKV cleanly (kv16 == 0) with exact parity.
    {
        constexpr int kPos = 200, kRows = 130, kWin = 128, kRing = 256;  // first_kv=73, k_len=257 > ring
        KvPool pool(p::MuseKvFmt::Q8_0, kRing, n_kv);
        pool.fill_random(rng, 0.35f);
        auto h_q = rand_vec(size_t(kRows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_out_off(h_q.size() * sizeof(float)), d_out_on(h_q.size() * sizeof(float));
        const p::Kvq8 kq{static_cast<const int8_t*>(pool.dev_k()),
                         static_cast<const uint16_t*>(pool.dev_ks())};
        const p::Kvq8 vq{static_cast<const int8_t*>(pool.dev_v()),
                         static_cast<const uint16_t*>(pool.dev_vs())};

        p::metal_flash_kv16_release_stream(s);
        p::metal_flash128_gqa_dkv_set_override(0);
        ck(g::memset_async(d_out_off.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        kPos, kRows, nullptr, 0, nullptr, d_out_off.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false, kq, vq);
        ck(g::stream_synchronize(s));

        p::metal_flash128_gqa_dkv_set_override(1);
        ck(g::memset_async(d_out_on.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        kPos, kRows, nullptr, 0, nullptr, d_out_on.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false, kq, vq);
        ck(g::stream_synchronize(s));
        const size_t kv16_gt = p::metal_flash_kv16_allocated_bytes();

        const auto got_off = d_out_off.read<float>(h_q.size());
        const auto got_on  = d_out_on.read<float>(h_q.size());
        std::vector<float> ref(h_q.size(), 0.0f);
        p::MuseSlotKvDesc sl{};
        sl.row_off = 0; sl.n_tokens = kRows; sl.pos0 = kPos; sl.pfx_len = 0;
        cpu_ref_attend_slot(h_q, nullptr, &pool, sl, n_head, n_kv, scale, kWin, kRing, ref, false);
        const Metrics vs_off = eval_metrics(got_on, got_off);
        const Metrics vs_cpu = eval_metrics(got_on, ref);
        const bool pass = (kv16_gt == 0 &&
                           vs_off.nonfinite == 0 && vs_off.max_abs <= 1e-6 &&
                           vs_cpu.nonfinite == 0 && vs_cpu.max_abs <= 3.5e-3 && vs_cpu.cos_sim >= 0.99999);
        std::printf("%s Flash128_DKV_SWA swa_pos200_r130_klen_gt_ring256_fallback: "
                    "kv16=%zu vs_off=%.3e vs_cpu(max=%.3e cos=%.7f)\n",
                    pass ? "PASS" : "FAIL", kv16_gt, vs_off.max_abs, vs_cpu.max_abs, vs_cpu.cos_sim);
        if (!pass) ++bad;
    }

    // Verify wrapped SWA FP16 (!is_q8) bypasses linearized DKV cleanly (kv16 == 0) with exact parity.
    {
        constexpr int kPos = 200, kRows = 128, kWin = 128, kRing = 256;
        KvPool pool(p::MuseKvFmt::Fp16, kRing, n_kv);
        pool.fill_random(rng, 0.35f);
        auto h_q = rand_vec(size_t(kRows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_out_off(h_q.size() * sizeof(float)), d_out_on(h_q.size() * sizeof(float));

        p::metal_flash_kv16_release_stream(s);
        p::metal_flash128_gqa_dkv_set_override(0);
        ck(g::memset_async(d_out_off.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(),
                        static_cast<const uint16_t*>(pool.dev_k()),
                        static_cast<const uint16_t*>(pool.dev_v()),
                        kPos, kRows, nullptr, 0, nullptr, d_out_off.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false);
        ck(g::stream_synchronize(s));

        p::metal_flash128_gqa_dkv_set_override(1);
        ck(g::memset_async(d_out_on.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(),
                        static_cast<const uint16_t*>(pool.dev_k()),
                        static_cast<const uint16_t*>(pool.dev_v()),
                        kPos, kRows, nullptr, 0, nullptr, d_out_on.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false);
        ck(g::stream_synchronize(s));
        const size_t kv16_fp16 = p::metal_flash_kv16_allocated_bytes();

        const auto got_off = d_out_off.read<float>(h_q.size());
        const auto got_on  = d_out_on.read<float>(h_q.size());
        std::vector<float> ref(h_q.size(), 0.0f);
        p::MuseSlotKvDesc sl{};
        sl.row_off = 0; sl.n_tokens = kRows; sl.pos0 = kPos; sl.pfx_len = 0;
        cpu_ref_attend_slot(h_q, nullptr, &pool, sl, n_head, n_kv, scale, kWin, kRing, ref, false);
        const Metrics vs_off = eval_metrics(got_on, got_off);
        const Metrics vs_cpu = eval_metrics(got_on, ref);
        const bool pass = (kv16_fp16 == 0 &&
                           vs_off.nonfinite == 0 && vs_off.max_abs <= 1e-6 &&
                           vs_cpu.nonfinite == 0 && vs_cpu.max_abs <= 2.0e-3 && vs_cpu.cos_sim >= 0.99999);
        std::printf("%s Flash128_DKV_SWA swa_pos200_r128_fp16_wrap_fallback: "
                    "kv16=%zu vs_off=%.3e vs_cpu(max=%.3e cos=%.7f)\n",
                    pass ? "PASS" : "FAIL", kv16_fp16, vs_off.max_abs, vs_cpu.max_abs, vs_cpu.cos_sim);
        if (!pass) ++bad;
    }

    // Verify wrapped SWA Q8_0 with non-null ml_out != nullptr (both out and [m, l] parity vs OFF & CPU FP64).
    {
        constexpr int kPos = 300, kRows = 96, kWin = 128, kRing = 256;  // first_kv=173, k_len=223 < ring
        KvPool pool(p::MuseKvFmt::Q8_0, kRing, n_kv);
        pool.fill_random(rng, 0.35f);
        auto h_q = rand_vec(size_t(kRows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
        const size_t ml_cnt = size_t(kRows) * size_t(n_head);
        Buffer d_q(h_q), d_out_off(h_q.size() * sizeof(float)), d_out_on(h_q.size() * sizeof(float));
        Buffer d_ml_off(ml_cnt * 2u * sizeof(float)), d_ml_on(ml_cnt * 2u * sizeof(float));
        const p::Kvq8 kq{static_cast<const int8_t*>(pool.dev_k()),
                         static_cast<const uint16_t*>(pool.dev_ks())};
        const p::Kvq8 vq{static_cast<const int8_t*>(pool.dev_v()),
                         static_cast<const uint16_t*>(pool.dev_vs())};

        p::metal_flash_kv16_release_stream(s);
        p::metal_flash128_gqa_dkv_set_override(0);
        ck(g::memset_async(d_out_off.ptr, 0xFF, h_q.size() * sizeof(float), s));
        ck(g::memset_async(d_ml_off.ptr, 0xFF, ml_cnt * 2u * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        kPos, kRows, nullptr, 0, nullptr, d_out_off.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false, kq, vq,
                        nullptr, nullptr, 0, nullptr, d_ml_off.as<float>());
        ck(g::stream_synchronize(s));
        const size_t kv16_off = p::metal_flash_kv16_allocated_bytes();

        p::metal_flash128_gqa_dkv_set_override(1);
        ck(g::memset_async(d_out_on.ptr, 0xFF, h_q.size() * sizeof(float), s));
        ck(g::memset_async(d_ml_on.ptr, 0xFF, ml_cnt * 2u * sizeof(float), s));
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        kPos, kRows, nullptr, 0, nullptr, d_out_on.as<float>(),
                        kHd, n_head, n_kv, scale, s, kWin, kRing, false, kq, vq,
                        nullptr, nullptr, 0, nullptr, d_ml_on.as<float>());
        ck(g::stream_synchronize(s));
        const size_t kv16_on = p::metal_flash_kv16_allocated_bytes();

        const auto got_off = d_out_off.read<float>(h_q.size());
        const auto got_on  = d_out_on.read<float>(h_q.size());
        const auto ml_off  = d_ml_off.read<float>(ml_cnt * 2u);
        const auto ml_on   = d_ml_on.read<float>(ml_cnt * 2u);

        std::vector<float> ref_out(h_q.size(), 0.0f);
        std::vector<float> ref_m(ml_cnt, 0.0f), ref_l(ml_cnt, 0.0f), ref_lse(ml_cnt, 0.0f);
        {
            const int gqa = n_head / n_kv;
            double kv_k[kHd], kv_v[kHd];
            for (int t = 0; t < kRows; ++t) {
                const int64_t pos_q = int64_t(kPos) + int64_t(t);
                const int64_t lo = std::max<int64_t>(0, pos_q - int64_t(kWin) + 1);
                const int64_t hi = pos_q;
                std::vector<double> scores(size_t(hi - lo + 1));
                for (int h = 0; h < n_head; ++h) {
                    const int kvh = h / gqa;
                    const float* qp = h_q.data() + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(kHd);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int64_t k = lo; k <= hi; ++k) {
                        pool.dequant_head(int(k % int64_t(kRing)), kvh, /*is_v=*/false, kv_k);
                        double dot = 0.0;
                        for (int d = 0; d < kHd; ++d) dot += double(qp[d]) * kv_k[d];
                        const double sc_val = dot * double(scale);
                        scores[size_t(k - lo)] = sc_val;
                        mx = std::max(mx, sc_val);
                    }
                    double denom = 0.0;
                    double acc[kHd]{};
                    for (int64_t k = lo; k <= hi; ++k) {
                        const double w = std::exp(scores[size_t(k - lo)] - mx);
                        denom += w;
                        pool.dequant_head(int(k % int64_t(kRing)), kvh, /*is_v=*/true, kv_v);
                        for (int d = 0; d < kHd; ++d) acc[d] += w * kv_v[d];
                    }
                    const size_t mi = size_t(t) * size_t(n_head) + size_t(h);
                    ref_m[mi] = float(mx);
                    ref_l[mi] = float(denom);
                    ref_lse[mi] = float(mx + std::log(denom));
                    const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                    float* op = ref_out.data() + mi * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
                }
            }
        }

        std::vector<float> on_m(ml_cnt), on_l(ml_cnt), on_lse(ml_cnt);
        std::vector<float> off_m(ml_cnt), off_l(ml_cnt), off_lse(ml_cnt);
        int ml_bad_vals = 0;
        double l_rel_cpu = 0.0, l_rel_off = 0.0;
        for (size_t i = 0; i < ml_cnt; ++i) {
            on_m[i]  = ml_on[2u * i];
            on_l[i]  = ml_on[2u * i + 1u];
            off_m[i] = ml_off[2u * i];
            off_l[i] = ml_off[2u * i + 1u];
            if (!std::isfinite(on_m[i]) || !std::isfinite(on_l[i]) || !(on_l[i] > 0.0f) ||
                !std::isfinite(off_m[i]) || !std::isfinite(off_l[i]) || !(off_l[i] > 0.0f)) {
                ++ml_bad_vals;
                on_lse[i] = 0.0f;
                off_lse[i] = 0.0f;
                continue;
            }
            on_lse[i]  = on_m[i] + std::log(on_l[i]);
            off_lse[i] = off_m[i] + std::log(off_l[i]);
            l_rel_cpu = std::max(l_rel_cpu, std::abs(double(on_l[i]) - double(ref_l[i])) / std::max(double(ref_l[i]), 1.0));
            l_rel_off = std::max(l_rel_off, std::abs(double(on_l[i]) - double(off_l[i])) / std::max(double(off_l[i]), 1.0));
        }

        const Metrics out_vs_off = eval_metrics(got_on, got_off);
        const Metrics out_vs_cpu = eval_metrics(got_on, ref_out);
        const Metrics m_vs_off   = eval_metrics(on_m, off_m);
        const Metrics m_vs_cpu   = eval_metrics(on_m, ref_m);
        const Metrics l_vs_off   = eval_metrics(on_l, off_l);
        const Metrics l_vs_cpu   = eval_metrics(on_l, ref_l);
        const Metrics lse_vs_off = eval_metrics(on_lse, off_lse);
        const Metrics lse_vs_cpu = eval_metrics(on_lse, ref_lse);

        const bool pass = (kv16_off == 0 && kv16_on > 0 && ml_bad_vals == 0) &&
                          (out_vs_off.nonfinite == 0 && out_vs_off.max_abs <= 3.5e-3 && out_vs_off.cos_sim >= 0.99999) &&
                          (out_vs_cpu.nonfinite == 0 && out_vs_cpu.max_abs <= 3.5e-3 && out_vs_cpu.cos_sim >= 0.99999) &&
                          (m_vs_off.max_abs <= 5.0e-3 && m_vs_cpu.max_abs <= 5.0e-3) &&
                          (l_rel_off <= 5.0e-3 && l_rel_cpu <= 5.0e-3 && l_vs_off.cos_sim >= 0.99999 && l_vs_cpu.cos_sim >= 0.99999) &&
                          (lse_vs_off.max_abs <= 3.5e-3 && lse_vs_cpu.max_abs <= 3.5e-3);
        std::printf("%s Flash128_DKV_SWA swa_pos300_r96_w128_ring256_ml_out: "
                    "out(cpu=%.2e off=%.2e) m(cpu=%.2e off=%.2e) l_rel(cpu=%.2e off=%.2e) lse(cpu=%.2e off=%.2e) kv16=%zu->%zu\n",
                    pass ? "PASS" : "FAIL",
                    out_vs_cpu.max_abs, out_vs_off.max_abs,
                    m_vs_cpu.max_abs, m_vs_off.max_abs,
                    l_rel_cpu, l_rel_off,
                    lse_vs_cpu.max_abs, lse_vs_off.max_abs,
                    kv16_off, kv16_on);
        if (!pass) ++bad;
    }

    // Verify FlashKv16Store scratch was used for Q8_0 DKV and releases cleanly to 0 B on end_read().
    const size_t before_rel = p::metal_flash_kv16_allocated_bytes();
    p::metal_flash_kv16_release_stream(s);
    const size_t after_rel = p::metal_flash_kv16_allocated_bytes();
    const bool rel_ok = (before_rel > 0 && after_rel == 0);
    std::printf("%s FlashKv16Store release_stream: before=%.1f MiB after=%zu B\n",
                rel_ok ? "PASS" : "FAIL", double(before_rel) / 1048576.0, after_rel);
    if (!rel_ok) ++bad;

    // Verify non-vacuous AUTOTUNE=1 -> AUTOTUNE=0 rollback under tier defaults (override=-1, force_m3=0):
    // fake_pro + MuseGlimmer enables flash128_gqa_dkv when autotune=1, and disables it (0 B FlashKv16Store)
    // when autotune=0 with exact CPU parity on wrapped SWA.
    {
        md::set_metal_force_m3_override_for_test(0);
        md::set_metal_muse_glimmer_override_for_test(1);
        p::metal_flash128_gqa_dkv_set_override(-1);

        md::set_metal_autotune_override_for_test(1);
        const bool flag_at1 = p::metal_flash128_gqa_dkv_flag_on();

        md::set_metal_autotune_override_for_test(0);
        const bool flag_at0 = p::metal_flash128_gqa_dkv_flag_on();

        p::metal_flash_kv16_release_stream(s);
        KvPool pool(p::MuseKvFmt::Q8_0, 256, n_kv);
        pool.fill_random(rng, 0.35f);
        auto h_q = rand_vec(size_t(128) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
        ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
        const p::Kvq8 kq{static_cast<const int8_t*>(pool.dev_k()),
                         static_cast<const uint16_t*>(pool.dev_ks())};
        const p::Kvq8 vq{static_cast<const int8_t*>(pool.dev_v()),
                         static_cast<const uint16_t*>(pool.dev_vs())};
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        200, 128, nullptr, 0, nullptr, d_out.as<float>(),
                        kHd, n_head, n_kv, scale, s, 128, 256, false, kq, vq);
        ck(g::stream_synchronize(s));
        const size_t kv16_at0 = p::metal_flash_kv16_allocated_bytes();
        std::vector<float> ref(h_q.size(), 0.0f);
        p::MuseSlotKvDesc sl{};
        sl.row_off = 0; sl.n_tokens = 128; sl.pos0 = 200; sl.pfx_len = 0;
        cpu_ref_attend_slot(h_q, nullptr, &pool, sl, n_head, n_kv, scale, 128, 256, ref, false);
        const Metrics met = eval_metrics(d_out.read<float>(h_q.size()), ref);
        const bool ok_at0 = (flag_at1 && !flag_at0 && kv16_at0 == 0 &&
                             met.nonfinite == 0 && met.max_abs <= 3.5e-3 && met.cos_sim >= 0.99999);
        std::printf("%s Flash128_DKV_SWA autotune0_rollback: flag_at1=%d flag_at0=%d kv16=%zu max=%.3e cos=%.7f\n",
                    ok_at0 ? "PASS" : "FAIL", int(flag_at1), int(flag_at0), kv16_at0, met.max_abs, met.cos_sim);
        if (!ok_at0) ++bad;
    }

    return bad;
}

// 4-slot packed suffix prefill matching MuseGlimmer::layer_head_pack (3 CoW slots sharing pfx_len=2048
// + 1 non-CoW slot, 20 suffix tokens each -> 80 packed rows) across fp16, q8_0, and nvfp4.
int test_cow_pack4_hetero_sfx20(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 32, n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    constexpr int kSlots = 4;
    constexpr int kM = 20;
    constexpr int kTotalRows = kSlots * kM;
    constexpr int kPfxLen = 2048;

    for (const p::MuseKvFmt fmt : {p::MuseKvFmt::Fp16, p::MuseKvFmt::Q8_0, p::MuseKvFmt::Nvfp4}) {
        KvPool pfx(fmt, kPfxLen, n_kv);
        pfx.fill_random(rng, 0.35f);

        std::vector<std::unique_ptr<KvPool>> sfx_pools;
        std::vector<p::MuseSlotKvDesc> slots(kSlots);
        const int64_t pfx_lens[kSlots] = {kPfxLen, kPfxLen, kPfxLen, 0};
        const int64_t pos0s[kSlots]    = {kPfxLen, kPfxLen + 12, kPfxLen + 37, 512};
        const int pool_caps[kSlots]    = {128, 128, 128, 600};

        for (int i = 0; i < kSlots; ++i) {
            sfx_pools.push_back(std::make_unique<KvPool>(fmt, pool_caps[i], n_kv));
            sfx_pools[i]->fill_random(rng, 0.35f);
            slots[i].seq_id = i;
            slots[i].row_off = i * kM;
            slots[i].n_tokens = kM;
            slots[i].pos0 = pos0s[i];
            slots[i].pfx_len = pfx_lens[i];
            if (pfx_lens[i] > 0) {
                slots[i].pfx_k = pfx.dev_k();
                slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v = pfx.dev_v();
                slots[i].pfx_vs = pfx.dev_vs();
            }
            slots[i].sfx_k = sfx_pools[i]->dev_k();
            slots[i].sfx_ks = sfx_pools[i]->dev_ks();
            slots[i].sfx_v = sfx_pools[i]->dev_v();
            slots[i].sfx_vs = sfx_pools[i]->dev_vs();
        }

        auto h_q = rand_vec(size_t(kTotalRows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
        auto h_k = rand_vec(size_t(kTotalRows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
        auto h_v = rand_vec(size_t(kTotalRows) * size_t(n_kv) * size_t(kHd), rng, -0.5f, 0.5f);
        Buffer d_q(h_q), d_k(h_k), d_v(h_v), d_out(h_q.size() * sizeof(float));
        ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));

        const bool ok = p::metal_muse_batch_store_and_attend(
            d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_out.as<float>(),
            slots.data(), kSlots, kTotalRows, fmt, n_head, n_kv, kHd, scale, 0, 0, s);
        ck(g::stream_synchronize(s));
        if (!ok) {
            std::printf("FAIL CoW_Pack4_Hetero_Sfx20 (%s): returned false\n", fmt_name(fmt));
            ++bad;
            continue;
        }

        auto got = d_out.read<float>(h_q.size());
        std::vector<float> ref(h_q.size(), 0.0f);
        for (int i = 0; i < kSlots; ++i) {
            sfx_pools[i]->download();
            cpu_ref_attend_slot(h_q, pfx_lens[i] > 0 ? &pfx : nullptr, sfx_pools[i].get(),
                                slots[i], n_head, n_kv, scale, 0, 0, ref);
        }
        const Metrics met = eval_metrics(got, ref);
        const double tol = (fmt == p::MuseKvFmt::Nvfp4) ? 5e-3 : 2.5e-3;
        const bool pass = (met.nonfinite == 0 && met.max_abs <= tol && met.cos_sim >= 0.99999);
        std::printf("%s CoW_Pack4_Hetero_Sfx20 (%-5s): max_abs=%.3e cos=%.7f\n",
                    pass ? "PASS" : "FAIL", fmt_name(fmt), met.max_abs, met.cos_sim);
        if (!pass) ++bad;
    }
    return bad;
}

int test_devq_split_selector() {
    int bad = 0;
    const int n_kv = 2;
    const int gqa = 16;
    const int max_buf = 32;

    for (int cores : {20, 64}) {
        for (int C : {4, 8, 16}) {
            for (int m : {3, 4, 8}) {
                const int q_tiles = (m * gqa + 31) / 32;
                for (int64_t klen : {int64_t(128), int64_t(256), int64_t(512), int64_t(1024), int64_t(6144)}) {
                    const int got = p::metal_muse_attn_batch_pick_devq_splits_for_test(
                        C, n_kv, q_tiles, klen, max_buf, cores);
                    int expected = 1;
                    if (klen <= 512) {
                        expected = 1;
                    } else if (klen == 1024) {
                        expected = 2;
                    } else {
                        expected = (C == 16 && m == 8) ? 2 : 4;
                    }
                    if (got != expected || (got != 1 && got != 2 && got != 4)) {
                        std::printf("FAIL devq_splits(cores=%d C=%d m=%d qt=%d klen=%lld): got=%d expected=%d\n",
                                    cores, C, m, q_tiles, (long long) klen, got, expected);
                        ++bad;
                    }
                }
            }
        }
    }

    // Verify cores >= 48 (target=4*cores) vs cores < 48 (target=8*cores) threshold + buffer/klen edge bounds.
    struct EdgeCase {
        const char* label;
        int C, n_kv, qt;
        int64_t klen;
        int max_buf, cores, expected;
    };
    const EdgeCase edges[] = {
        {"pro20_C24_m8_k6144",   24, 2, 4, 6144, 32, 20, 1},
        {"ultra64_C24_m8_k6144", 24, 2, 4, 6144, 32, 64, 2},
        {"ultra64_C32_m8_k6144", 32, 2, 4, 6144, 32, 64, 1},
        {"klen_513_by_k1",        4, 2, 2,  513, 32, 64, 1},
        {"klen_1023_by_k1",       4, 2, 2, 1023, 32, 64, 1},
        {"klen_1536_by_k3_snap2", 4, 2, 2, 1536, 32, 64, 2},
        {"klen_2048_ns4",         4, 2, 2, 2048, 32, 64, 4},
        {"buf_cap_1",             4, 2, 2, 6144,  1, 64, 1},
        {"buf_cap_2",             4, 2, 2, 6144,  2, 64, 2},
        {"buf_cap_3_snap2",       4, 2, 2, 4096,  3, 64, 2},
    };
    for (const EdgeCase& e : edges) {
        const int got = p::metal_muse_attn_batch_pick_devq_splits_for_test(
            e.C, e.n_kv, e.qt, e.klen, e.max_buf, e.cores);
        if (got != e.expected) {
            std::printf("FAIL devq_splits(%s): got=%d expected=%d\n", e.label, got, e.expected);
            ++bad;
        }
    }

    if (bad == 0) {
        std::printf("PASS devq_splits: 20c Pro & 64c Ultra selector exact across klen={128..6144}, C={4..32}, m={3,4,8}\n");
    }
    return bad;
}

int test_devq_attention_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct RestoreGuard {
        ~RestoreGuard() {
            p::metal_muse_attn_batch_devq_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_muse_glimmer_override_for_test(-1);
        }
    } restore_guard;

    // Confirm all preceding baseline Apple10 tests probed 0 devq pipelines while override was unset.
    if (p::muse_attn_batch_devq_pipelines_probed()) {
        std::printf("FAIL devq_parity: devq pipelines were probed before enabling DEVQ\n");
        ++bad;
    }

    // Verify both Pro 64G and Ultra 256G + Muse + autotune=1 auto-enable DEVQ on Apple10.
    {
        for (int cores : {20, 64}) {
            md::MetalHwTopo fake_ver = md::hw_topo();
            fake_ver.is_apple10 = true;
            fake_ver.is_apple11 = false;
            fake_ver.gpu_gen = 17;
            fake_ver.gpu_cores = cores;
            fake_ver.host_ram_bytes = uint64_t(cores == 64 ? 256 : 64) << 30;
            md::set_hw_topo_override_for_test(&fake_ver);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_muse_glimmer_override_for_test(1);
            p::metal_muse_attn_batch_devq_set_override(-1);
            if (!p::metal_muse_attn_batch_devq_enabled()) {
                std::printf("FAIL devq_parity: expected VerifiedA10(%dc)+Muse+autotune=1 to auto-enable DEVQ\n",
                            cores);
                ++bad;
            }
        }
        md::set_hw_topo_override_for_test(nullptr);
        md::set_metal_autotune_override_for_test(-1);
        md::set_metal_muse_glimmer_override_for_test(-1);
    }

    p::metal_muse_attn_batch_devq_set_override(1);
    if (!p::metal_muse_attn_batch_devq_flag_on() ||
        !p::metal_muse_attn_batch_devq_enabled() ||
        !p::muse_attn_batch_devq_pipelines_probed()) {
        std::printf("FAIL devq_parity: failed to enable DEVQ on Apple10 (flag=%d enabled=%d probed=%d)\n",
                    int(p::metal_muse_attn_batch_devq_flag_on()),
                    int(p::metal_muse_attn_batch_devq_enabled()),
                    int(p::muse_attn_batch_devq_pipelines_probed()));
        return bad + 1;
    }

    const int n_head = 32, n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    const p::MuseKvFmt fmt = p::MuseKvFmt::Q8_0;

    auto verify_case = [&](const char* label,
                           const std::vector<p::MuseSlotKvDesc>& slots,
                           int total_rows,
                           const KvPool* pfx,
                           const std::vector<const KvPool*>& sfx_ptrs,
                           int window, int ring,
                           int expected_devq_dispatches,
                           bool expect_exact_fallback) {
        auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
        Buffer d_q(h_q), d_out_base(h_q.size() * sizeof(float)), d_out_devq(h_q.size() * sizeof(float));

        // 1) Baseline (devq=0)
        p::metal_muse_attn_batch_devq_set_override(0);
        ck(g::memset_async(d_out_base.ptr, 0xFF, h_q.size() * sizeof(float), s));
        const bool ok_base = p::metal_muse_batch_attend_only(
            d_q.as<float>(), d_out_base.as<float>(), slots.data(), int(slots.size()), total_rows,
            fmt, n_head, n_kv, kHd, scale, window, ring, s);
        ck(g::stream_synchronize(s));

        // 2) Device-Q (devq=1)
        p::metal_muse_attn_batch_devq_set_override(1);
        ck(g::memset_async(d_out_devq.ptr, 0xFF, h_q.size() * sizeof(float), s));
        const uint64_t disp_before = g::metal::stats().dispatches;
        const bool ok_devq = p::metal_muse_batch_attend_only(
            d_q.as<float>(), d_out_devq.as<float>(), slots.data(), int(slots.size()), total_rows,
            fmt, n_head, n_kv, kHd, scale, window, ring, s);
        const uint64_t disp_delta = g::metal::stats().dispatches - disp_before;
        ck(g::stream_synchronize(s));

        if (!ok_base || !ok_devq) {
            std::printf("FAIL DEVQ %-28s: ok_base=%d ok_devq=%d\n", label, int(ok_base), int(ok_devq));
            ++bad;
            return;
        }

        auto base_out = d_out_base.read<float>(h_q.size());
        auto devq_out = d_out_devq.read<float>(h_q.size());
        std::vector<float> ref(h_q.size(), 0.0f);
        for (size_t i = 0; i < slots.size(); ++i) {
            const KvPool* slot_pfx = (slots[i].pfx_len > 0) ? pfx : nullptr;
            cpu_ref_attend_slot(h_q, slot_pfx, sfx_ptrs[i], slots[i], n_head, n_kv, scale, window, ring, ref);
        }

        const Metrics vs_base = eval_metrics(devq_out, base_out);
        const Metrics base_vs_cpu = eval_metrics(base_out, ref);
        const Metrics vs_cpu  = eval_metrics(devq_out, ref);
        const bool disp_ok = (expected_devq_dispatches <= 0) || (int(disp_delta) == expected_devq_dispatches);
        const bool base_ok = (vs_base.nonfinite == 0 &&
                              vs_base.max_abs <= (expect_exact_fallback ? 0.0 : 1e-3) &&
                              vs_base.cos_sim >= 0.999999);
        const bool cpu_ok  = (vs_cpu.nonfinite == 0 && vs_cpu.max_abs <= 2e-3 && vs_cpu.cos_sim >= 0.99999 &&
                              base_vs_cpu.nonfinite == 0 && base_vs_cpu.max_abs <= 2e-3 &&
                              base_vs_cpu.cos_sim >= 0.99999);
        const bool pass = disp_ok && base_ok && cpu_ok;
        std::printf("%s DEVQ %-28s: vs_base(max=%.3e cos=%.7f) vs_cpu(max=%.3e cos=%.7f) disp=%llu%s\n",
                    pass ? "PASS" : "FAIL", label,
                    vs_base.max_abs, vs_base.cos_sim, vs_cpu.max_abs, vs_cpu.cos_sim,
                    (unsigned long long) disp_delta, disp_ok ? "" : " [DISP MISMATCH]");
        if (!pass) ++bad;
    };

    // 1) SWA ring wrap-around (window=6144, ring=6144) across C={1,4,8,16}, m={3,4,8,16} + ragged {1,3,5,8}
    {
        constexpr int kSwaRing = 6144;
        std::vector<std::unique_ptr<KvPool>> swa_pools;
        for (int i = 0; i < 16; ++i) {
            swa_pools.push_back(std::make_unique<KvPool>(fmt, kSwaRing, n_kv));
            swa_pools[i]->fill_random(rng, 0.45f);
        }
        auto run_swa = [&](const char* label, const std::vector<int>& toks,
                           const std::vector<int64_t>& pos0s, int exp_disp, bool exact_fb = false) {
            const int C = int(toks.size());
            std::vector<p::MuseSlotKvDesc> slots(C);
            std::vector<const KvPool*> ptrs(C);
            int total_rows = 0;
            for (int i = 0; i < C; ++i) {
                ptrs[i] = swa_pools[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = toks[i];
                slots[i].pos0 = pos0s[i];
                slots[i].pfx_len = 0;
                slots[i].sfx_k  = swa_pools[i]->dev_k();
                slots[i].sfx_ks = swa_pools[i]->dev_ks();
                slots[i].sfx_v  = swa_pools[i]->dev_v();
                slots[i].sfx_vs = swa_pools[i]->dev_vs();
                total_rows += toks[i];
            }
            verify_case(label, slots, total_rows, nullptr, ptrs, kSwaRing, kSwaRing, exp_disp, exact_fb);
        };

        auto make_wrap_pos = [](int C, int64_t start, int64_t step) {
            std::vector<int64_t> v(C);
            for (int i = 0; i < C; ++i) v[i] = start + int64_t(i) * step;
            return v;
        };
        run_swa("SWA6144_wrap_C4_m4",       std::vector<int>(4, 4),  make_wrap_pos(4, 6142, 97),  3);
        run_swa("SWA6144_wrap_C8_m3",       std::vector<int>(8, 3),  make_wrap_pos(8, 6141, 89),  3);
        run_swa("SWA6144_wrap_C8_m4",       std::vector<int>(8, 4),  make_wrap_pos(8, 6142, 73),  3);
        run_swa("SWA6144_wrap_C4_m8",       std::vector<int>(4, 8),  make_wrap_pos(4, 6140, 113), 3);
        run_swa("SWA6144_wrap_C16_m4",      std::vector<int>(16, 4), make_wrap_pos(16, 6142, 67), 3);
        run_swa("SWA6144_wrap_Solo_C1_m16", {16},                    {6136},                      3);
        run_swa("SWA6144_wrap_ragged_1358", {1, 3, 5, 8},            {6143, 6142, 6140, 7000},    3);
        // m=1 decode fallback (max_m_tot=16 -> q16_k32, 0 pack_q dispatch -> disp=2: q16_k32 + join)
        run_swa("SWA6144_m1_fallback_C8",   std::vector<int>(8, 1),  make_wrap_pos(8, 6143, 59),  2, /*exact_fb=*/true);
    }

    // 2) Small SWA ring (window=32, ring=32 < K_TILE=64) testing the ring < K_TILE modulo branch!
    {
        for (int ring_sz : {32, 48}) {
            const int C = 4, m = 4;
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<const KvPool*> ptrs(C);
            std::vector<p::MuseSlotKvDesc> slots(C);
            const int64_t pos0s[4] = {
                int64_t(ring_sz - 2), int64_t(2 * ring_sz - 1),
                int64_t(3 * ring_sz - 3), int64_t(4 * ring_sz + 5)
            };
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(fmt, ring_sz, n_kv));
                pools[i]->fill_random(rng, 0.45f);
                ptrs[i] = pools[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i * m;
                slots[i].n_tokens = m;
                slots[i].pos0 = pos0s[i];
                slots[i].pfx_len = 0;
                slots[i].sfx_k  = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v  = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
            }
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "SWA_small_ring%d_C4_m4", ring_sz);
            // max_klen = ring_sz + m - 1 <= 512 -> direct_out (pack_q + devq = 2 dispatches)
            verify_case(lbl, slots, C * m, nullptr, ptrs, ring_sz, ring_sz, 2, false);
        }
    }

    // 3) Non-CoW short Global (klen=128, 256, 512 -> direct_out disp=2; klen=1024 -> split disp=3; m=1 fallback disp=1)
    {
        struct GlobalCase {
            const char* label;
            int C;
            int m;
            int max_klen;
            int exp_disp;
            bool exact_fb;
        };
        const GlobalCase gcases[] = {
            {"Global_direct_k128_C4_m4",  4, 4,  128, 2, false},
            {"Global_direct_k256_C8_m4",  8, 4,  256, 2, false},
            {"Global_direct_k512_C4_m4",  4, 4,  512, 2, false},
            {"Global_split_k1024_C4_m4",  4, 4, 1024, 3, false},
            {"Global_m1_fallback_k128",   4, 1,  128, 1, true},
        };
        for (const GlobalCase& gc : gcases) {
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<const KvPool*> ptrs(gc.C);
            std::vector<p::MuseSlotKvDesc> slots(gc.C);
            for (int i = 0; i < gc.C; ++i) {
                pools.push_back(std::make_unique<KvPool>(fmt, gc.max_klen + 16, n_kv));
                pools[i]->fill_random(rng, 0.45f);
                ptrs[i] = pools[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i * gc.m;
                slots[i].n_tokens = gc.m;
                // Keep slot 0 at exact max_klen and stagger others slightly shorter.
                slots[i].pos0 = int64_t(gc.max_klen - gc.m - (i % 4) * 3);
                slots[i].pfx_len = 0;
                slots[i].sfx_k  = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v  = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
            }
            verify_case(gc.label, slots, gc.C * gc.m, nullptr, ptrs, 0, 0, gc.exp_disp, gc.exact_fb);
        }

        // Ragged lengths with split-K (ns=2 from slot 3 klen=1024; slots 0..1 have n_kblocks=1 -> empty split_id=1)
        {
            const int C = 4, m = 4;
            const int64_t pos0s[4] = {2, 30, 500, 1020};
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<const KvPool*> ptrs(C);
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(fmt, int(pos0s[i]) + 16, n_kv));
                pools[i]->fill_random(rng, 0.45f);
                ptrs[i] = pools[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i * m;
                slots[i].n_tokens = m;
                slots[i].pos0 = pos0s[i];
                slots[i].pfx_len = 0;
                slots[i].sfx_k  = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v  = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
            }
            verify_case("Global_ragged_empty_split", slots, C * m, nullptr, ptrs, 0, 0, 3, false);
        }
    }

    // 4) 2-Segment Global CoW (pfx_len=256, short suffix klen=128 -> ns_sfx=1, longer suffix klen=1024 -> split suffix)
    {
        constexpr int kPfxLen = 256;
        KvPool pfx(fmt, kPfxLen, n_kv);
        pfx.fill_random(rng, 0.45f);

        for (int sfx_klen : {128, 1024}) {
            const int C = 4, m = 4;
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<const KvPool*> ptrs(C);
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(fmt, sfx_klen + 16, n_kv));
                sfx[i]->fill_random(rng, 0.45f);
                ptrs[i] = sfx[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i * m;
                slots[i].n_tokens = m;
                slots[i].pos0 = int64_t(kPfxLen + sfx_klen - m - i * 5);
                slots[i].pfx_len = kPfxLen;
                slots[i].pfx_k  = pfx.dev_k();
                slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v  = pfx.dev_v();
                slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k  = sfx[i]->dev_k();
                slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v  = sfx[i]->dev_v();
                slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "CoW_pfx256_sfx%d_C4_m4", sfx_klen);
            // Stage 1 (cow_pack_q + cow_q64_devq / cow_q8_q64_k64_devq_pv) + Stage 2a (pack_q_slots + devq) + Stage 3 (join) = 5 dispatches
            verify_case(lbl, slots, C * m, &pfx, ptrs, 0, 0, 5, false);
        }

        // Isolate CoW Q8_0 q64_k64 PREFETCH_V=true (devq=1) vs baseline PREFETCH_V=false (devq=0):
        // C=8, m=1 has cow_sfx_use_devq=false (m_tot=16) while cg.use_devq=true (group_rows*gqa=128 > 32).
        {
            const int C = 8, m = 1, sfx_klen = 128;
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<const KvPool*> ptrs(C);
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(fmt, sfx_klen + 16, n_kv));
                sfx[i]->fill_random(rng, 0.45f);
                ptrs[i] = sfx[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i;
                slots[i].n_tokens = m;
                slots[i].pos0 = int64_t(kPfxLen + sfx_klen - m - i * 3);
                slots[i].pfx_len = kPfxLen;
                slots[i].pfx_k  = pfx.dev_k();
                slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v  = pfx.dev_v();
                slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k  = sfx[i]->dev_k();
                slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v  = sfx[i]->dev_v();
                slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            // Stage 1 (cow_pack_q + cow_q8_q64_k64_devq_pv) + Stage 2a (batch_q8_q16_k32) + Stage 3 (join) = 4 dispatches
            verify_case("CoW_pfx256_q64pv_C8_m1", slots, C * m, &pfx, ptrs, 0, 0, 4, false);
        }

        // Mixed chunk: 2 CoW slots + 2 non-CoW slots reusing qpack_ptr across Stage 1 -> Stage 2a -> Stage 2b
        {
            const int C = 4, m = 4;
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<const KvPool*> ptrs(C);
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                const bool is_cow = (i < 2);
                const int cap = is_cow ? 160 : 300;
                sfx.push_back(std::make_unique<KvPool>(fmt, cap, n_kv));
                sfx[i]->fill_random(rng, 0.45f);
                ptrs[i] = sfx[i].get();
                slots[i].seq_id = i;
                slots[i].row_off = i * m;
                slots[i].n_tokens = m;
                if (is_cow) {
                    slots[i].pfx_len = kPfxLen;
                    slots[i].pos0 = int64_t(kPfxLen + 120 - i * 7);
                    slots[i].pfx_k  = pfx.dev_k();
                    slots[i].pfx_ks = pfx.dev_ks();
                    slots[i].pfx_v  = pfx.dev_v();
                    slots[i].pfx_vs = pfx.dev_vs();
                } else {
                    slots[i].pfx_len = 0;
                    slots[i].pos0 = int64_t(240 - (i - 2) * 11);
                }
                slots[i].sfx_k  = sfx[i]->dev_k();
                slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v  = sfx[i]->dev_v();
                slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            // Stage 1 (cow_pack_q + cow_q64_devq) + Stage 2a (pack_q + devq) + Stage 2b (pack_q + devq) + Stage 3 (join) = 7
            verify_case("CoW_mixed_qpack_reuse_C4_m4", slots, C * m, &pfx, ptrs, 0, 0, 7, false);
        }
    }

    return bad;
}

int test_q8_v3_v1_tier_routing_and_splits() {
    int bad = 0;
    auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const auto pro_20c_64g      = make_topo(true,  false, 17, 20,  64);
    const auto pro_20c_48g      = make_topo(true,  false, 17, 20,  48);
    const auto ultra_64c_256    = make_topo(true,  false, 17, 64, 256);
    const auto ultra_48c_64g    = make_topo(true,  false, 17, 48,  64);
    const auto m5_10c_16g       = make_topo(true,  false, 17, 10,  16);
    const auto m5_8c_16g        = make_topo(true,  false, 17,  8,  16);
    const auto max_32c_64g      = make_topo(true,  false, 17, 32,  64);
    const auto max_36c_128g     = make_topo(true,  false, 17, 36, 128);
    const auto apple11_20c      = make_topo(true,  true,  18, 20,  64);
    const auto apple11_64c_256g = make_topo(true,  true,  18, 64, 256);
    const auto m3_10c_24g       = make_topo(false, false, 15, 10,  24);
    const auto m4_10c_16g       = make_topo(false, false, 16, 10,  16);

    auto chk_cow_kv = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                          p::MuseKvFmt fmt, bool devq, int gqa, int n_kv, int m_tot, int64_t pfx_len, int max_s,
                          p::MuseCowPfxQ8Kernel exp_k, int exp_qt, int exp_th, int exp_s) {
        const auto got = p::plan_muse_cow_pfx_q8(topo, autotune, force_m3, fmt, devq, gqa,
                                                 n_kv, m_tot, pfx_len, max_s);
        if (got.kernel != exp_k || got.q_tile != exp_qt || got.threads != exp_th || got.splits != exp_s) {
            std::printf("FAIL cow_plan(%s): got(k=%d qt=%d th=%d s=%d) expected(k=%d qt=%d th=%d s=%d)\n",
                        lbl, int(got.kernel), got.q_tile, got.threads, got.splits,
                        int(exp_k), exp_qt, exp_th, exp_s);
            ++bad;
        }
    };
    auto chk_cow = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                       p::MuseKvFmt fmt, bool devq, int gqa, int m_tot, int64_t pfx_len, int max_s,
                       p::MuseCowPfxQ8Kernel exp_k, int exp_qt, int exp_th, int exp_s) {
        chk_cow_kv(lbl, topo, autotune, force_m3, fmt, devq, gqa, /*n_kv=*/2, m_tot, pfx_len, max_s,
                   exp_k, exp_qt, exp_th, exp_s);
    };

    auto chk_solo = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                        int m_tot, int gqa, int64_t keys, int max_buf,
                        p::SoloAttnQ8DevqKernel exp_k, int exp_qt, int exp_th, int exp_s) {
        const auto got = p::plan_solo_attn_q8_devq(topo, autotune, force_m3,
                                                   /*n_kv=*/2, m_tot, gqa, keys, max_buf);
        if (got.kernel != exp_k || got.q_tile != exp_qt || got.threads != exp_th || got.splits != exp_s) {
            std::printf("FAIL solo_plan(%s): got(k=%d qt=%d th=%d s=%d) expected(k=%d qt=%d th=%d s=%d)\n",
                        lbl, int(got.kernel), got.q_tile, got.threads, got.splits,
                        int(exp_k), exp_qt, exp_th, exp_s);
            ++bad;
        }
    };

    auto chk_swa = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                       p::MuseKvFmt fmt, bool devq, int gqa, int n_slots, int max_m, int64_t max_klen,
                       int max_buf, p::MuseBatchNonCowQ8Kernel exp_k, int exp_qt, int exp_stride, int exp_s) {
        const auto got = p::plan_muse_batch_swa_q8_noncow(
            topo, autotune, force_m3, fmt, devq, gqa, n_slots, /*n_kv=*/2, max_m, max_klen, max_buf);
        if (got.kernel != exp_k || got.q_tiles_max != exp_qt ||
            got.q_stride_m != exp_stride || got.splits != exp_s) {
            std::printf("FAIL swa_plan(%s): got(k=%d qt=%d st=%d s=%d) expected(k=%d qt=%d st=%d s=%d)\n",
                        lbl, int(got.kernel), got.q_tiles_max, got.q_stride_m, got.splits,
                        int(exp_k), exp_qt, exp_stride, exp_s);
            ++bad;
        }
    };

    constexpr auto kCowBase   = p::MuseCowPfxQ8Kernel::Baseline_64x64;
    constexpr auto kCowV4     = p::MuseCowPfxQ8Kernel::V4_64x32_RegSm;
    constexpr auto kCowV5_64  = p::MuseCowPfxQ8Kernel::V5_64x32_RegCp;
    constexpr auto kCowV5_128 = p::MuseCowPfxQ8Kernel::V5_128x32_RegCp;
    constexpr auto kSolBase   = p::SoloAttnQ8DevqKernel::Baseline_64x64;
    constexpr auto kSolV4     = p::SoloAttnQ8DevqKernel::V4_64x32_RegSm;
    constexpr auto kSolV5_64  = p::SoloAttnQ8DevqKernel::V5_64x32_RegCp;
    constexpr auto kSolV5_128 = p::SoloAttnQ8DevqKernel::V5_128x32_RegCp;
    constexpr auto kSwaBase   = p::MuseBatchNonCowQ8Kernel::Baseline;
    constexpr auto kSwaV4     = p::MuseBatchNonCowQ8Kernel::V4_64x32_RegSm;
    constexpr auto kSwaV5     = p::MuseBatchNonCowQ8Kernel::V5_64x32_RegCp;
    constexpr auto kQ8        = p::MuseKvFmt::Q8_0;

    // 1) Verified Apple10 Pro 20c/64G -> V5_128x32_RegCp / V5_64x32_RegCp + core-scaled splits
    //    (CoW R=4,8,12,16,24,32,119,237; Solo Global 128K/32K & SWA 4K; Batched SWA)
    chk_cow("pro20_cow_R4",        pro_20c_64g,   true,  false, kQ8, true,  16,   64,  32000, 32, kCowV5_64,   64, 128, 32);
    chk_cow("pro20_cow_R8",        pro_20c_64g,   true,  false, kQ8, true,  16,  128,  32000, 32, kCowV5_64,   64, 128, 20);
    chk_cow("pro20_cow_R12",       pro_20c_64g,   true,  false, kQ8, true,  16,  192,  32000, 32, kCowV5_64,   64, 128, 13);
    chk_cow("pro20_cow_R16",       pro_20c_64g,   true,  false, kQ8, true,  16,  256,  32000, 32, kCowV5_128, 128, 256, 10);
    chk_cow("pro20_cow_R24",       pro_20c_64g,   true,  false, kQ8, true,  16,  384,  32000, 32, kCowV5_128, 128, 256, 12);
    chk_cow("pro20_cow_R32",       pro_20c_64g,   true,  false, kQ8, true,  16,  512,  32000, 32, kCowV5_128, 128, 256, 10);
    chk_cow("pro20_cow_R119",      pro_20c_64g,   true,  false, kQ8, true,  16, 1904,  32000, 32, kCowV5_128, 128, 256,  4);
    chk_cow("pro20_cow_R237",      pro_20c_64g,   true,  false, kQ8, true,  16, 3792,  32000, 32, kCowV5_128, 128, 256,  2);
    chk_cow_kv("pro20_cow_qp128ov",pro_20c_64g,   true,  false, kQ8, true,  16,  5, 3264, 32000, 32, kCowV5_64, 64, 128, 1);

    chk_solo("pro20_solo128k_R8",  pro_20c_64g,   true,  false,                 128, 16, 128000, 94, kSolV5_128, 128, 256, 40);
    chk_solo("pro20_solo128k_R12", pro_20c_64g,   true,  false,                 192, 16, 128000, 63, kSolV5_64,   64, 128, 12);
    chk_solo("pro20_solo128k_R16", pro_20c_64g,   true,  false,                 256, 16, 128000, 47, kSolV5_128, 128, 256, 10);
    chk_solo("pro20_solo32k_R12",  pro_20c_64g,   true,  false,                 192, 16,  26410, 63, kSolV5_64,   64, 128, 12);
    chk_solo("pro20_solo32k_R16",  pro_20c_64g,   true,  false,                 256, 16,  26410, 63, kSolV5_128, 128, 256, 10);
    chk_solo("pro20_solo4k_R16",   pro_20c_64g,   true,  false,                 256, 16,   2048, 63, kSolV5_128, 128, 256, 16);
    chk_solo("pro20_solo4k_R4",    pro_20c_64g,   true,  false,                  64, 16,   2048, 63, kSolV5_64,   64, 128, 16);
    chk_swa("pro20_swa_8x32k",     pro_20c_64g,   true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaV5, 1,  64,  5);
    chk_swa("pro20_swa_4x32k",     pro_20c_64g,   true,  false, kQ8, true,  16,  4,  64, 2051, 32, kSwaV5, 1,  64, 10);
    chk_swa("pro20_swa_16x32k",    pro_20c_64g,   true,  false, kQ8, true,  16, 16,  64, 2051, 23, kSwaV5, 1,  64,  2);
    chk_swa("pro20_swa_4x_m8",     pro_20c_64g,   true,  false, kQ8, true,  16,  4, 128, 2051, 32, kSwaV5, 2, 128,  5);
    chk_swa("pro20_swa_k1024",     pro_20c_64g,   true,  false, kQ8, true,  16,  4,  64, 1024, 32, kSwaV5, 1,  64,  8);

    // 2) Verified Apple10 Ultra 64c/256G -> V4_64x32_RegSm (CoW, Solo Global, Batched SWA m_tot >= 32; m_tot < 32 stays Baseline)
    chk_cow("ultra64_4x32k",               ultra_64c_256, true,  false, kQ8, true,  16, 384, 26410, 32, kCowV4,   64, 128, 16);
    chk_cow("ultra64_8x32k",               ultra_64c_256, true,  false, kQ8, true,  16, 512, 26410, 32, kCowV4,   64, 128, 16);
    chk_cow("ultra64_16x32k_R16",          ultra_64c_256, true,  false, kQ8, true,  16, 256, 26410, 32, kCowV4,   64, 128, 32);
    chk_cow("ultra64_16x32k_R48",          ultra_64c_256, true,  false, kQ8, true,  16, 768, 26410, 32, kCowV4,   64, 128, 10);
    chk_cow("ultra64_small_qt2",           ultra_64c_256, true,  false, kQ8, true,  16, 128, 26410, 32, kCowV4,   64, 128, 32);
    chk_solo("ultra64_solo32k",            ultra_64c_256, true,  false,                192, 16, 26410, 63, kSolV4, 64, 128, 32);
    chk_solo("ultra64_solo32k_R16",        ultra_64c_256, true,  false,                256, 16, 26410, 63, kSolV4, 64, 128, 24);
    chk_solo("ultra64_solo32k_R8",         ultra_64c_256, true,  false,                128, 16, 26410, 63, kSolV4, 64, 128, 32);
    chk_solo("ultra64_solo128k16",         ultra_64c_256, true,  false,                256, 16,128000, 63, kSolV4, 64, 128, 24);
    chk_swa("ultra64_swa_4x32k",           ultra_64c_256, true,  false, kQ8, true,  16,  4,  96, 2051, 32, kSwaV4,   2, 128, 16);
    chk_swa("ultra64_swa_8x32k",           ultra_64c_256, true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaV4,   1,  64, 16);
    chk_swa("ultra64_swa_16x32k_w2",       ultra_64c_256, true,  false, kQ8, true,  16, 16,  32, 2051, 32, kSwaV4,   1,  64,  8);
    chk_swa("ultra64_swa_16x32k_w3",       ultra_64c_256, true,  false, kQ8, true,  16, 16,  48, 2051, 32, kSwaV4,   1,  64,  8);
    chk_swa("ultra64_swa_16x32k_w1_guard", ultra_64c_256, true,  false, kQ8, true,  16, 16,  16, 2051, 32, kSwaBase, 0,   0,  1);
    chk_swa("ultra64_swa_64x4k_guard",     ultra_64c_256, true,  false, kQ8, true,  16, 64,  16, 2051, 32, kSwaBase, 0,   0,  1);

    // 3) Unmeasured tiers (10c/16G, 8c/16G, 20c/48G, 48c/64G, 32c/64G, 36c/128G, Apple11, M3, M4) MUST stay byte-identical
    chk_cow("m5_10c_16g_4x32k",   m5_10c_16g,       true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("m5_10c_16g_8x32k",   m5_10c_16g,       true,  false, kQ8, true,  16, 512, 26410, 32, kCowBase, 64, 128, 16);
    chk_solo("m5_10c_16g_solo",   m5_10c_16g,       true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 7);
    chk_swa("m5_10c_16g_swa",     m5_10c_16g,       true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("m5_8c_16g_4x32k",    m5_8c_16g,        true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("m5_8c_16g_solo",    m5_8c_16g,        true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 6);
    chk_cow("pro20_48g_4x32k",    pro_20c_48g,      true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("pro20_48g_solo",    pro_20c_48g,      true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 14);
    chk_swa("pro20_48g_swa",      pro_20c_48g,      true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("ultra48_64g_4x32k",  ultra_48c_64g,    true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("ultra48_64g_solo",  ultra_48c_64g,    true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 32);
    chk_swa("ultra48_64g_swa",    ultra_48c_64g,    true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("max32c_64g_4x32k",   max_32c_64g,      true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("max32c_64g_solo",   max_32c_64g,      true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 22);
    chk_swa("max32c_64g_swa",     max_32c_64g,      true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("max36c_4x32k",       max_36c_128g,     true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("max36c_solo",       max_36c_128g,     true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 24);
    chk_swa("max36c_swa",         max_36c_128g,     true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("apple11_4x32k",      apple11_20c,      true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("apple11_solo",      apple11_20c,      true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 14);
    chk_swa("apple11_swa",        apple11_20c,      true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("apple11_64c_4x32k",  apple11_64c_256g, true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("apple11_64c_solo",  apple11_64c_256g, true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 40);
    chk_swa("apple11_64c_swa",    apple11_64c_256g, true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("m3_10c_24g_4x32k",   m3_10c_24g,       true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("m3_10c_24g_solo",   m3_10c_24g,       true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 7);
    chk_swa("m3_10c_24g_swa",     m3_10c_24g,       true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("m4_10c_16g_4x32k",   m4_10c_16g,       true,  false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("m4_10c_16g_solo",   m4_10c_16g,       true,  false,                 192, 16, 26410, 63, kSolBase, 64, 128, 7);
    chk_swa("m4_10c_16g_swa",     m4_10c_16g,       true,  false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);

    // 4) AUTOTUNE=0 and FORCE_M3=1 on verified tiers MUST revert to exact baseline
    chk_cow("pro20_auto0_4x32k",   pro_20c_64g,   false, false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("pro20_auto0_8x32k",   pro_20c_64g,   false, false, kQ8, true,  16, 512, 26410, 32, kCowBase, 64, 128, 16);
    chk_cow("pro20_fm3_4x32k",     pro_20c_64g,   true,  true,  kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("pro20_auto0_solo",   pro_20c_64g,   false, false,                 192, 16, 26410, 63, kSolBase, 64, 128, 14);
    chk_solo("pro20_fm3_solo",     pro_20c_64g,   true,  true,                  192, 16, 26410, 63, kSolBase, 64, 128, 14);
    chk_swa("pro20_auto0_swa",     pro_20c_64g,   false, false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_swa("pro20_fm3_swa",       pro_20c_64g,   true,  true,  kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_cow("ultra64_auto0_4x32k", ultra_64c_256, false, false, kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("ultra64_fm3_4x32k",   ultra_64c_256, true,  true,  kQ8, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("ultra64_auto0_solo", ultra_64c_256, false, false,                 192, 16, 26410, 63, kSolBase, 64, 128, 40);
    chk_solo("ultra64_fm3_solo",   ultra_64c_256, true,  true,                  192, 16, 26410, 63, kSolBase, 64, 128, 40);
    chk_swa("ultra64_auto0_swa",   ultra_64c_256, false, false, kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);
    chk_swa("ultra64_fm3_swa",     ultra_64c_256, true,  true,  kQ8, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0,  1);

    // 5) Non-GQA-16, non-Q8_0, !devq, and shape/qpack boundaries MUST stay baseline with zero leakage
    chk_cow("pro20_fp16",          pro_20c_64g,   true,  false, p::MuseKvFmt::Fp16,  true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("pro20_nvfp4",         pro_20c_64g,   true,  false, p::MuseKvFmt::Nvfp4, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("pro20_non_devq",      pro_20c_64g,   true,  false, kQ8,                 false, 16, 384, 26410, 32, kCowBase, 32, 128, 11);
    chk_cow("pro20_gqa8",          pro_20c_64g,   true,  false, kQ8,                 true,   8, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("pro20_gqa8_solo",    pro_20c_64g,   true,  false,                                192,  8, 26410, 63, kSolBase, 64, 128, 14);
    chk_swa("pro20_swa_fp16",      pro_20c_64g,   true,  false, p::MuseKvFmt::Fp16,  true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_nvfp4",     pro_20c_64g,   true,  false, p::MuseKvFmt::Nvfp4, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_nodevq",    pro_20c_64g,   true,  false, kQ8,                 false, 16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_gqa8",      pro_20c_64g,   true,  false, kQ8,                 true,   8,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_1slot",     pro_20c_64g,   true,  false, kQ8,                 true,  16,  1,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_m48",       pro_20c_64g,   true,  false, kQ8,                 true,  16,  8,  48, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_k1023",     pro_20c_64g,   true,  false, kQ8,                 true,  16,  8,  64, 1023, 32, kSwaBase, 0, 0, 1);
    chk_swa("pro20_swa_qpack_ov",  pro_20c_64g,   true,  false, kQ8,                 true,  16, 64, 256, 2051, 32, kSwaBase, 0, 0, 1);
    chk_cow("ultra64_fp16",        ultra_64c_256, true,  false, p::MuseKvFmt::Fp16,  true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("ultra64_nvfp4",       ultra_64c_256, true,  false, p::MuseKvFmt::Nvfp4, true,  16, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_cow("ultra64_non_devq",    ultra_64c_256, true,  false, kQ8,                 false, 16, 384, 26410, 32, kCowBase, 32, 128, 11);
    chk_cow("ultra64_gqa8",        ultra_64c_256, true,  false, kQ8,                 true,   8, 384, 26410, 32, kCowBase, 64, 128, 22);
    chk_solo("ultra64_gqa8_solo",  ultra_64c_256, true,  false,                                192,  8, 26410, 63, kSolBase, 64, 128, 40);
    chk_swa("ultra64_swa_fp16",    ultra_64c_256, true,  false, p::MuseKvFmt::Fp16,  true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_nvfp4",   ultra_64c_256, true,  false, p::MuseKvFmt::Nvfp4, true,  16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_nodevq",  ultra_64c_256, true,  false, kQ8,                 false, 16,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_gqa8",    ultra_64c_256, true,  false, kQ8,                 true,   8,  8,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_1slot",   ultra_64c_256, true,  false, kQ8,                 true,  16,  1,  64, 2051, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_k1023",   ultra_64c_256, true,  false, kQ8,                 true,  16,  8,  64, 1023, 32, kSwaBase, 0, 0, 1);
    chk_swa("ultra64_swa_qpack_ov",ultra_64c_256, true,  false, kQ8,                 true,  16, 64, 256, 2051, 32, kSwaBase, 0, 0, 1);

    if (p::muse_attn_q8_v3_pipelines_probed() || p::attn_q8_mpp_v3_pipelines_probed() ||
        p::muse_attn_q8_v4_pipelines_probed() || p::muse_attn_q8_v5_pipelines_probed()) {
        std::printf("FAIL tier_routing_and_splits: pure host check probed GPU pipelines\n");
        ++bad;
    }
    if (bad == 0) {
        std::printf("PASS q8_v3_v1_tier_routing_and_splits: Pro20(V5)/Ultra64(V4)/M5-16G/Pro48G/Max32/36/Apple11/M3/M4/AUTOTUNE=0/FORCE_M3=1 exact\n");
    }
    return bad;
}

int test_q8_v4_warm_preprobe_contract() {
    int bad = 0;
    struct RestoreGuard {
        ~RestoreGuard() {
            p::metal_attn_q8_mpp_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
            md::set_mm_backend_for_test(-1);
        }
    } guard;

    // Must run BEFORE any attention dispatch has lazily probed V4/V5 so this check is non-vacuous.
    const bool pre_probed = p::muse_attn_q8_v4_pipelines_probed() || p::muse_attn_q8_v5_pipelines_probed();
    const bool pre_ready  = p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready ||
                            p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready;
    const bool post_query_probed = p::muse_attn_q8_v4_pipelines_probed() || p::muse_attn_q8_v5_pipelines_probed();
    if (pre_probed || pre_ready || post_query_probed) {
        std::printf("FAIL Q8V4/V5 warm_preprobe: expected unprobed before warm (pre=%d ready=%d after_query=%d)\n",
                    int(pre_probed), int(pre_ready), int(post_query_probed));
        ++bad;
    }

    auto make_topo = [](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t = md::hw_topo();
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    const auto pro_20c_64g      = make_topo(true,  false, 17, 20,  64);
    const auto pro_20c_48g      = make_topo(true,  false, 17, 20,  48);
    const auto ultra_64c_256    = make_topo(true,  false, 17, 64, 256);
    const auto ultra_48c_64g    = make_topo(true,  false, 17, 48,  64);
    const auto m5_10c_16g       = make_topo(true,  false, 17, 10,  16);
    const auto max_32c_64g      = make_topo(true,  false, 17, 32,  64);
    const auto max_36c_128g     = make_topo(true,  false, 17, 36, 128);
    const auto apple11_64c_256g = make_topo(true,  true,  18, 64, 256);
    const auto m3_10c_24g       = make_topo(false, false, 15, 10,  24);
    const auto m4_10c_16g       = make_topo(false, false, 16, 10,  16);

    // Pure eligibility predicate contract across all positive & negative tiers/switches (0 probes).
    auto chk_warm_pred = [&](const char* lbl, const md::MetalHwTopo& topo,
                             bool autotune, bool force_m3, bool exp) {
        const bool got = p::should_warm_attn_q8_v4(topo, autotune, force_m3);
        if (got != exp) {
            std::printf("FAIL Q8V4 should_warm_attn_q8_v4(%s): got=%d expected=%d\n",
                        lbl, int(got), int(exp));
            ++bad;
        }
    };
    chk_warm_pred("pro_20c_64g",            pro_20c_64g,      true,  false, true);
    chk_warm_pred("ultra_64c_256",          ultra_64c_256,    true,  false, true);
    chk_warm_pred("pro_20c_64g_auto0",      pro_20c_64g,      false, false, false);
    chk_warm_pred("pro_20c_64g_fm3",        pro_20c_64g,      true,  true,  false);
    chk_warm_pred("ultra_64c_256_auto0",    ultra_64c_256,    false, false, false);
    chk_warm_pred("ultra_64c_256_fm3",      ultra_64c_256,    true,  true,  false);
    chk_warm_pred("m5_10c_16g",             m5_10c_16g,       true,  false, false);
    chk_warm_pred("pro_20c_48g",            pro_20c_48g,      true,  false, false);
    chk_warm_pred("ultra_48c_64g",          ultra_48c_64g,    true,  false, false);
    chk_warm_pred("max_32c_64g",            max_32c_64g,      true,  false, false);
    chk_warm_pred("max_36c_128g",           max_36c_128g,     true,  false, false);
    chk_warm_pred("apple11_64c_256g",       apple11_64c_256g, true,  false, false);
    chk_warm_pred("m3_10c_24g",             m3_10c_24g,       true,  false, false);
    chk_warm_pred("m4_10c_16g",             m4_10c_16g,       true,  false, false);

    p::metal_attn_q8_mpp_set_override(1);

    // Pre-probe negative guards: calling warm_attention_pipelines() under disabled switches or
    // unmeasured / non-Apple10-gen17 tiers MUST leave V4 completely unprobed.
    struct NegWarmCase {
        const char* name;
        const md::MetalHwTopo* topo;
        int autotune;
        int force_m3;
    };
    const NegWarmCase neg_warm_cases[] = {
        {"ultra_autotune0",  &ultra_64c_256,    0, 0},
        {"ultra_force_m3",   &ultra_64c_256,    1, 1},
        {"pro_20c_48g",      &pro_20c_48g,      1, 0},
        {"ultra_48c_64g",    &ultra_48c_64g,    1, 0},
        {"apple11_64c_256g", &apple11_64c_256g, 1, 0},
        {"m5_10c_16g",       &m5_10c_16g,       1, 0},
        {"max_36c_128g",     &max_36c_128g,     1, 0},
    };
    for (const auto& nc : neg_warm_cases) {
        md::set_hw_topo_override_for_test(nc.topo);
        md::set_metal_autotune_override_for_test(nc.autotune);
        md::set_metal_force_m3_override_for_test(nc.force_m3);
        p::warm_attention_pipelines();
        if (p::muse_attn_q8_v5_pipelines_probed() || p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready ||
            p::muse_attn_q8_v4_pipelines_probed() || p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready) {
            std::printf("FAIL Q8V4/V5 warm_preprobe: negative config '%s' probed V5/V4\n", nc.name);
            ++bad;
        }
    }

    // 1) Verified Apple10 Pro 64G+ FIRST: MUST pre-probe V5 (all 5 pipes) and leave V4 completely unprobed!
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    md::set_hw_topo_override_for_test(&pro_20c_64g);
    p::warm_attention_pipelines();

    const auto v5_pro = p::muse_attn_q8_v5_pipes(/*allow_probe=*/false);
    const auto v4_after_pro = p::muse_attn_q8_v4_pipes(/*allow_probe=*/false);
    const bool pro_warmed_ok = p::muse_attn_q8_v5_pipelines_probed() &&
                               v5_pro.ready && v5_pro.solo_64 != nullptr && v5_pro.solo_128 != nullptr &&
                               v5_pro.cow_64 != nullptr && v5_pro.cow_128 != nullptr && v5_pro.batch_64 != nullptr &&
                               !p::muse_attn_q8_v4_pipelines_probed() && !v4_after_pro.ready &&
                               !p::muse_attn_batch_devq_pipelines_probed();
    if (!pro_warmed_ok) {
        std::printf("FAIL Q8V5 warm_preprobe(pro): post-warm state invalid (v5=%d/%d s64=%d s128=%d c64=%d c128=%d b64=%d v4_probed=%d v4_ready=%d devq_probed=%d)\n",
                    int(p::muse_attn_q8_v5_pipelines_probed()), int(v5_pro.ready),
                    int(v5_pro.solo_64 != nullptr), int(v5_pro.solo_128 != nullptr),
                    int(v5_pro.cow_64 != nullptr), int(v5_pro.cow_128 != nullptr), int(v5_pro.batch_64 != nullptr),
                    int(p::muse_attn_q8_v4_pipelines_probed()), int(v4_after_pro.ready),
                    int(p::muse_attn_batch_devq_pipelines_probed()));
        ++bad;
    }

    // 2) Verified Apple10 Ultra 96G+ SECOND: MUST pre-probe V4 (cow/batch/solo) with devq untouched.
    md::set_hw_topo_override_for_test(&ultra_64c_256);
    p::warm_attention_pipelines();

    const auto v4_ultra = p::muse_attn_q8_v4_pipes(/*allow_probe=*/false);
    const bool ultra_warmed_ok = p::muse_attn_q8_v4_pipelines_probed() &&
                                 v4_ultra.ready && v4_ultra.cow != nullptr &&
                                 v4_ultra.batch != nullptr && v4_ultra.solo != nullptr &&
                                 !p::muse_attn_batch_devq_pipelines_probed();
    if (!ultra_warmed_ok) {
        std::printf("FAIL Q8V4 warm_preprobe(ultra): post-warm state invalid (probed=%d ready=%d cow=%d batch=%d solo=%d devq_probed=%d)\n",
                    int(p::muse_attn_q8_v4_pipelines_probed()), int(v4_ultra.ready),
                    int(v4_ultra.cow != nullptr), int(v4_ultra.batch != nullptr), int(v4_ultra.solo != nullptr),
                    int(p::muse_attn_batch_devq_pipelines_probed()));
        ++bad;
    }

    // Defense-in-depth gates MUST suppress both V5 and V4 even after warm caching.
    md::set_metal_force_m3_override_for_test(1);
    const bool fm3_suppressed = !p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready &&
                                !p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready;
    md::set_metal_force_m3_override_for_test(0);

    md::set_mm_backend_for_test(1);  // Metal3Simdgroup
    const bool m3_backend_suppressed = !p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready &&
                                       !p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready;
    md::set_mm_backend_for_test(-1);

    md::MetalHwTopo fake_a11 = pro_20c_64g;
    fake_a11.is_apple11 = true;
    fake_a11.gpu_gen = 18;
    md::set_hw_topo_override_for_test(&fake_a11);
    const bool a11_suppressed = !p::muse_attn_q8_v5_pipes(/*allow_probe=*/false).ready &&
                                !p::muse_attn_q8_v4_pipes(/*allow_probe=*/false).ready;
    md::set_hw_topo_override_for_test(nullptr);

    if (!fm3_suppressed || !m3_backend_suppressed || !a11_suppressed) {
        std::printf("FAIL Q8V5 warm_preprobe rollback gates: fm3=%d m3_backend=%d a11=%d\n",
                    int(fm3_suppressed), int(m3_backend_suppressed), int(a11_suppressed));
        ++bad;
    }

    if (bad == 0) {
        std::printf("PASS Q8V5/V4 warm_preprobe: unmeasured_unprobed=1, pro->v5_ready=1 v4_unprobed=1, ultra->v4_ready=1, force_m3/m3_backend/apple11 suppressed=1\n");
    }
    return bad;
}

void cpu_ref_attend_tree16(const std::vector<float>& q_all,
                           const KvPool& kv,
                           int64_t pos0, int rows,
                           const p::PolyTreeSpec16& ts,
                           int n_head, int n_kv, float scale,
                           int window, int ring,
                           std::vector<float>& out_all);

int test_q8_v3_v1_gpu_parity(g::Stream s) {
    int bad = 0;
    struct RestoreGuard {
        ~RestoreGuard() {
            p::metal_attn_q8_mpp_set_override(-1);
            p::metal_muse_attn_batch_set_override(1);
            p::metal_muse_kv_cow_set_override(1);
            p::metal_muse_attn_batch_devq_set_override(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
        }
    } guard;

    auto make_topo = [](int cores, uint64_t ram_gib) {
        md::MetalHwTopo t = md::hw_topo();
        t.is_apple10 = true;
        t.is_apple11 = false;
        t.gpu_gen = 17;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    const auto pro_20c_64g   = make_topo(20,  64);
    const auto ultra_64c_256 = make_topo(64, 256);

    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int gqa = n_head / n_kv;
    const float scale = 1.0f / std::sqrt(float(kHd));

    auto splitmix64 = [](uint64_t& st) -> uint64_t {
        uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto fill_spiky_q = [&](int rows, uint64_t seed) {
        std::vector<float> qv(size_t(rows) * size_t(n_head) * size_t(kHd));
        uint64_t st = seed;
        for (float& x : qv) {
            const float u = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            x = (2.0f * u - 1.0f) * 1.35f;
        }
        return qv;
    };
    auto fill_spiky_q8 = [&](KvPool& pool, uint64_t seed) {
        uint64_t st = seed;
        auto fill_codes = [&](std::vector<int8_t>& dst) {
            for (size_t i = 0; i < dst.size(); ++i) {
                int v = int(int8_t(splitmix64(st) & 0xFFu));
                if (v == -128) v = -127;
                dst[i] = int8_t(v);
            }
        };
        fill_codes(pool.h_kc);
        fill_codes(pool.h_vc);
        std::array<uint16_t, 64> k_lut{}, v_lut{};
        for (int i = 0; i < 64; ++i) {
            const float f = float(i) / 63.0f;
            k_lut[size_t(i)] = ggml_fp32_to_fp16(0.0045f + 0.0065f * f);
            v_lut[size_t(i)] = ggml_fp32_to_fp16(0.0035f + 0.0055f * f);
        }
        const uint16_t spike_k = ggml_fp32_to_fp16(0.028f);
        for (size_t i = 0; i < pool.h_ks.size(); ++i) {
            const uint64_t w = splitmix64(st);
            pool.h_ks[i] = k_lut[size_t(w & 63ULL)];
            pool.h_vs[i] = v_lut[size_t((w >> 6) & 63ULL)];
        }
        for (int tok = 95; tok < pool.rows; tok += 193) {
            const size_t base = size_t(tok) * size_t(n_kv) * 4u;
            for (size_t b = 0; b < size_t(n_kv) * 4u; ++b) pool.h_ks[base + b] = spike_k;
        }
        if (pool.rows > 16) {
            const size_t base = size_t(pool.rows - 7) * size_t(n_kv) * 4u;
            for (size_t b = 0; b < size_t(n_kv) * 4u; ++b) pool.h_ks[base + b] = spike_k;
        }
        pool.upload();
    };

    auto check_det3_and_metrics = [&](const char* label,
                                      const std::vector<float>& r0,
                                      const std::vector<float>& r1,
                                      const std::vector<float>& r2,
                                      const std::vector<float>& ref,
                                      const char* ref_tag) {
        const bool det_ok = (r0.size() == r1.size() && r0.size() == r2.size() &&
                             std::memcmp(r0.data(), r1.data(), r0.size() * sizeof(float)) == 0 &&
                             std::memcmp(r0.data(), r2.data(), r0.size() * sizeof(float)) == 0);
        const Metrics m = eval_metrics(r0, ref);
        const bool pass = det_ok && m.nonfinite == 0 && m.cos_sim >= 0.999999 && m.max_abs <= 2e-3;
        std::printf("%s Q8V3V1 %-38s vs %-4s: cos=%.8f max_abs=%.3e nonfin=%d det3=%d\n",
                    pass ? "PASS" : "FAIL", label, ref_tag, m.cos_sim, m.max_abs, m.nonfinite, int(det_ok));
        if (!pass) ++bad;
    };

    // ---- Part A: Direct kernel parity at exact odd-tail L = 1066 (1066 % 64 == 42, 1066 % 32 == 10) ----
    // Verifies both V3_64x32_16k and V1_64x64_prefetch_v (solo direct-out n_splits=1, solo split-K,
    // and cow_pfx non-causal) against CPU FP64 reference and B0_64x64 across R in {5, 12, 24, 32}.
    {
        struct DirectPackQArgs {
            const void* q_in; void* q_out;
            int32_t rows, n_head, n_kv, padded_m;
            float scale; int32_t pad;
        };
        static_assert(sizeof(DirectPackQArgs) == 40);
        struct DirectSoloArgs {
            const void* q; const void* kc; const void* ks; const void* vc; const void* vs;
            const void* at; void* out; void* po; void* pm; void* pl; const void* d_tree16;
            int64_t pos0; int32_t rows, n_head, n_kv, window, ring, n_splits;
            float scale; int32_t q_stride_m;
        };
        static_assert(sizeof(DirectSoloArgs) == 128);
        struct DirectSoloJoinArgs {
            const void* po; const void* pm; const void* pl; void* out;
            int32_t rows, n_head, n_splits, pad;
        };
        static_assert(sizeof(DirectSoloJoinArgs) == 48);
        struct DirectCowPackArgs {
            const void* q_in; void* q_out;
            int32_t group_src_rows[256];
            int32_t group_rows, n_head, n_kv, padded_m;
            float scale; int32_t pad;
        };
        static_assert(sizeof(DirectCowPackArgs) == 1064);
        struct DirectCowPfxArgs {
            const void* q; const void* pk; const void* pks; const void* pv; const void* pvs;
            void* po; void* pm; void* pl;
            int32_t group_src_rows[256];
            int32_t group_part_rows[256];
            int32_t group_rows, pfx_len, n_head, n_kv, n_splits, part_stride, q_stride_m;
            float scale;
        };
        static_assert(sizeof(DirectCowPfxArgs) == 2144);
        struct DirectCowJoinArgs {
            const void* po; const void* pm; const void* pl; void* out;
            int32_t row_out_idx[256];
            int32_t row_n_splits[256];
            int32_t chunk_rows, n_head, part_stride, pad;
        };
        static_assert(sizeof(DirectCowJoinArgs) == 2096);

        auto get_pipe = [&](const char* lib, const char* src, const char* fn, uint32_t min_th) {
            std::string err;
            auto* ps = md::pipeline(lib, src, fn, err, /*fast_math=*/false);
            if (!ps || g::metal::max_threads(ps) < min_th) {
                std::printf("FAIL Q8V3V1 compile %s: %s\n", fn, err.c_str());
                ++bad;
                return static_cast<MTL::ComputePipelineState*>(nullptr);
            }
            return ps;
        };
        auto* p_solo_pack = get_pipe(md::kAttnQ8MppLibName,     md::kAttnQ8MppMslSource,     "poly_attention_128_q8_mpp_pack_q", 128u);
        auto* p_solo_join = get_pipe(md::kAttnQ8MppLibName,     md::kAttnQ8MppMslSource,     "poly_attention_128_q8_mpp_join",    32u);
        auto* p_solo_v3   = get_pipe(md::kMuseAttnQ8V3LibName,  md::kMuseAttnQ8V3MslSource,  "poly_attention_128_q8_mpp_q64_k32_16k_devq", 128u);
        auto* p_solo_v1   = get_pipe(md::kMuseAttnQ8V3LibName,  md::kMuseAttnQ8V3MslSource,  "poly_attention_128_q8_mpp_q64_k64_devq_pv",  128u);
        auto* p_cow_pack  = get_pipe(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_cow_pack_q",                  128u);
        auto* p_cow_join  = get_pipe(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_batch_attn_join",              32u);
        auto* p_cow_v3    = get_pipe(md::kMuseAttnQ8V3LibName,  md::kMuseAttnQ8V3MslSource,  "muse_cow_pfx_q8_q64_k32_16k_devq", 128u);
        auto* p_cow_v1    = get_pipe(md::kMuseAttnQ8V3LibName,  md::kMuseAttnQ8V3MslSource,  "muse_cow_pfx_q8_q64_k64_devq_v1",  128u);

        if (p_solo_pack && p_solo_join && p_solo_v3 && p_solo_v1 && p_cow_pack && p_cow_join && p_cow_v3 && p_cow_v1) {
            constexpr int kL1066 = 1066;
            KvPool kv1066(p::MuseKvFmt::Q8_0, kL1066, n_kv);
            fill_spiky_q8(kv1066, 0x2026123101ULL);

            Buffer d_qpack(size_t(4) << 20);
            Buffer d_part(size_t(16) << 20);

            // Solo direct-out (n_splits=1) and split-K (V3@s12, V1@s24) at exact L = 1066, R in {5, 12}
            for (int rows : {5, 12}) {
                const auto h_q = fill_spiky_q(rows, 0xAA00ULL + uint64_t(rows));
                Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
                const int64_t pos0 = kL1066 - rows;
                std::vector<float> ref(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &kv1066, sl, n_head, n_kv, scale, 0, 0, ref);

                const int m_tot = rows * gqa;
                const int padded_m = ((m_tot + 63) / 64) * 64;
                const int q_tiles = padded_m / 64;

                auto run_solo_direct = [&](MTL::ComputePipelineState* pipe, int n_splits) {
                    ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    DirectPackQArgs pa{d_q.ptr, d_qpack.ptr, rows, n_head, n_kv, padded_m, scale, 0};
                    const void* rp[2] = {d_q.ptr, d_qpack.ptr};
                    const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
                    const uint32_t ptgs = uint32_t((size_t(n_kv) * size_t(padded_m) + 3u) / 4u);
                    ck(g::metal::dispatch(s, p_solo_pack, &pa, sizeof(pa), {ptgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                                          {rp, 2, true, nullptr, mp, nullptr}));

                    const size_t n_slots = size_t(rows) * size_t(n_head) * size_t(n_splits);
                    const size_t pm_off = (n_slots * 128u * sizeof(float) + 255u) & ~size_t(255u);
                    const size_t pl_off = (pm_off + n_slots * sizeof(float) + 255u) & ~size_t(255u);
                    auto* pb = static_cast<uint8_t*>(d_part.ptr);
                    DirectSoloArgs aa{};
                    aa.q = d_qpack.ptr; aa.kc = kv1066.dev_k(); aa.ks = kv1066.dev_ks();
                    aa.vc = kv1066.dev_v(); aa.vs = kv1066.dev_vs();
                    aa.out = d_out.ptr;
                    aa.po = (n_splits > 1) ? pb : nullptr;
                    aa.pm = (n_splits > 1) ? (pb + pm_off) : nullptr;
                    aa.pl = (n_splits > 1) ? (pb + pl_off) : nullptr;
                    aa.pos0 = pos0; aa.rows = rows; aa.n_head = n_head; aa.n_kv = n_kv;
                    aa.n_splits = n_splits; aa.scale = scale; aa.q_stride_m = padded_m;

                    const void* ra[6] = {aa.q, aa.kc, aa.ks, aa.vc, aa.vs, (n_splits > 1) ? d_part.ptr : d_out.ptr};
                    const g::metal::Access ma[6] = {
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
                    ck(g::metal::dispatch(s, pipe, &aa, sizeof(aa),
                                          {uint32_t(q_tiles), uint32_t(n_splits), uint32_t(n_kv)},
                                          {128u, 1u, 1u}, 0, {ra, 6, true, nullptr, ma, nullptr}));
                    if (n_splits > 1) {
                        DirectSoloJoinArgs ja{aa.po, aa.pm, aa.pl, d_out.ptr, rows, n_head, n_splits, 0};
                        const void* rj[2] = {d_part.ptr, d_out.ptr};
                        const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
                        ck(g::metal::dispatch(s, p_solo_join, &ja, sizeof(ja),
                                              {uint32_t(n_head), uint32_t(rows), 1u}, {32u, 1u, 1u}, 0,
                                              {rj, 2, true, nullptr, mj, nullptr}));
                    }
                    ck(g::stream_synchronize(s));
                    return d_out.read<float>(h_q.size());
                };

                struct DirectSoloCase { const char* name; MTL::ComputePipelineState* pipe; int splits; };
                const DirectSoloCase scases[] = {
                    {"direct_solo_V3_s1",  p_solo_v3,  1},
                    {"direct_solo_V3_s12", p_solo_v3, 12},
                    {"direct_solo_V1_s1",  p_solo_v1,  1},
                    {"direct_solo_V1_s24", p_solo_v1, 24},
                };
                for (const auto& sc : scases) {
                    const auto r0 = run_solo_direct(sc.pipe, sc.splits);
                    const auto r1 = run_solo_direct(sc.pipe, sc.splits);
                    const auto r2 = run_solo_direct(sc.pipe, sc.splits);
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "%s_L1066_R%d", sc.name, rows);
                    check_det3_and_metrics(lbl, r0, r1, r2, ref, "CPU");
                }
            }

            // CoW prefix non-causal direct kernel parity at exact odd-tail L = 1066, R in {5, 24, 32}
            for (int rows : {5, 24, 32}) {
                const auto h_q = fill_spiky_q(rows, 0xBB00ULL + uint64_t(rows));
                Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
                std::vector<float> ref(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = kL1066 - rows; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &kv1066, sl, n_head, n_kv, scale, 0, 0, ref, /*whole=*/true);

                const int m_tot = rows * gqa;
                const int padded_m = ((m_tot + 63) / 64) * 64;
                const int q_tiles = padded_m / 64;

                auto run_cow_direct = [&](MTL::ComputePipelineState* pipe, int n_splits) {
                    ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    DirectCowPackArgs pa{};
                    pa.q_in = d_q.ptr; pa.q_out = d_qpack.ptr;
                    for (int r = 0; r < rows; ++r) pa.group_src_rows[r] = r;
                    pa.group_rows = rows; pa.n_head = n_head; pa.n_kv = n_kv;
                    pa.padded_m = padded_m; pa.scale = scale;
                    const void* rp[2] = {d_q.ptr, d_qpack.ptr};
                    const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
                    const uint32_t ptgs = uint32_t((size_t(n_kv) * size_t(padded_m) + 3u) / 4u);
                    ck(g::metal::dispatch(s, p_cow_pack, &pa, sizeof(pa), {ptgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                                          {rp, 2, true, nullptr, mp, nullptr}));

                    const size_t n_slots = size_t(rows) * size_t(n_head) * size_t(n_splits);
                    const size_t pm_off = (n_slots * 128u * sizeof(float) + 255u) & ~size_t(255u);
                    const size_t pl_off = (pm_off + n_slots * sizeof(float) + 255u) & ~size_t(255u);
                    auto* pb = static_cast<uint8_t*>(d_part.ptr);
                    DirectCowPfxArgs ca{};
                    ca.q = d_qpack.ptr; ca.pk = kv1066.dev_k(); ca.pks = kv1066.dev_ks();
                    ca.pv = kv1066.dev_v(); ca.pvs = kv1066.dev_vs();
                    ca.po = pb; ca.pm = pb + pm_off; ca.pl = pb + pl_off;
                    for (int r = 0; r < rows; ++r) {
                        ca.group_src_rows[r] = r;
                        ca.group_part_rows[r] = (rows - 1) - r;  // reversed part-row map verifies group_part_rows!
                    }
                    ca.group_rows = rows; ca.pfx_len = kL1066; ca.n_head = n_head; ca.n_kv = n_kv;
                    ca.n_splits = n_splits; ca.part_stride = n_splits; ca.q_stride_m = padded_m; ca.scale = scale;

                    const void* ra[6] = {ca.q, ca.pk, ca.pks, ca.pv, ca.pvs, d_part.ptr};
                    const g::metal::Access ma[6] = {
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
                        g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
                    ck(g::metal::dispatch(s, pipe, &ca, sizeof(ca),
                                          {uint32_t(q_tiles), uint32_t(n_splits), uint32_t(n_kv)},
                                          {128u, 1u, 1u}, 0, {ra, 6, true, nullptr, ma, nullptr}));

                    DirectCowJoinArgs ja{};
                    ja.po = ca.po; ja.pm = ca.pm; ja.pl = ca.pl; ja.out = d_out.ptr;
                    for (int r = 0; r < rows; ++r) {
                        ja.row_out_idx[r] = (rows - 1) - r;
                        ja.row_n_splits[r] = n_splits;
                    }
                    ja.chunk_rows = rows; ja.n_head = n_head; ja.part_stride = n_splits;
                    const void* rj[2] = {d_part.ptr, d_out.ptr};
                    const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
                    ck(g::metal::dispatch(s, p_cow_join, &ja, sizeof(ja),
                                          {uint32_t(n_head), uint32_t(rows), 1u}, {32u, 1u, 1u}, 0,
                                          {rj, 2, true, nullptr, mj, nullptr}));
                    ck(g::stream_synchronize(s));
                    return d_out.read<float>(h_q.size());
                };

                const int s_v3 = (rows == 32) ? 5 : 6;
                const auto v3_0 = run_cow_direct(p_cow_v3, s_v3);
                const auto v3_1 = run_cow_direct(p_cow_v3, s_v3);
                const auto v3_2 = run_cow_direct(p_cow_v3, s_v3);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "direct_cow_V3_s%d_L1066_R%d", s_v3, rows);
                check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, ref, "CPU");

                const auto v1_0 = run_cow_direct(p_cow_v1, 16);
                const auto v1_1 = run_cow_direct(p_cow_v1, 16);
                const auto v1_2 = run_cow_direct(p_cow_v1, 16);
                std::snprintf(lbl, sizeof(lbl), "direct_cow_V1_s16_L1066_R%d", rows);
                check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, ref, "CPU");
            }
        }
    }

    // ---- Part B: Production try_attend_128_q8_mpp (Pro V4 vs Ultra V4 vs B0 Baseline vs CPU FP64) ----
    // Covers odd tail L=4266 (>4096), full Muse L=26410, SWA+ring wraparound (4K eager & captured `at` +
    // 4096), captured `at != nullptr`, branching Tree16 (`d_tree16 != nullptr` + sibling isolation), and
    // AUTOTUNE=0 / FORCE_M3=1 rollback.
    {
        p::metal_attn_q8_mpp_set_override(1);

        auto run_solo_prod = [&](const md::MetalHwTopo& topo, bool autotune,
                                 const Buffer& d_q, size_t q_el, const KvPool& kv,
                                 int64_t pos0, int rows, int window, int ring,
                                 const long long* d_at, int room, const void* d_tree16) {
            md::set_hw_topo_override_for_test(&topo);
            md::set_metal_autotune_override_for_test(autotune ? 1 : 0);
            Buffer d_out(q_el * sizeof(float));
            ck(g::memset_async(d_out.ptr, 0xFF, q_el * sizeof(float), s));
            p::Kvq8 kq{static_cast<const int8_t*>(kv.dev_k()), static_cast<const uint16_t*>(kv.dev_ks()), 0};
            p::Kvq8 vq{static_cast<const int8_t*>(kv.dev_v()), static_cast<const uint16_t*>(kv.dev_vs()), 0};
            const bool ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), d_at ? 0 : pos0, rows, d_out.as<float>(),
                kHd, n_head, n_kv, scale, s, window, ring, false, d_at, room,
                kq, vq, nullptr, nullptr, d_tree16);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL Q8V3V1 try_attend_128_q8_mpp returned false (rows=%d pos0=%lld)\n",
                            rows, (long long) pos0);
                ++bad;
            }
            return d_out.read<float>(q_el);
        };

        // B1) Odd-tail L = 4266 (eager + captured `at`), R in {5, 8, 12, 16} vs CPU FP64 & B0
        {
            constexpr int kL4266 = 4266;
            KvPool kv4266(p::MuseKvFmt::Q8_0, kL4266, n_kv);
            fill_spiky_q8(kv4266, 0x2026123102ULL);
            for (int rows : {5, 8, 12, 16}) {
                const auto h_q = fill_spiky_q(rows, 0xCC00ULL + uint64_t(rows));
                Buffer d_q(h_q);
                const int64_t pos0 = kL4266 - rows;
                Buffer d_at(sizeof(long long));
                long long h_at = (long long) pos0;
                d_at.put(&h_at, sizeof(h_at));

                std::vector<float> ref(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &kv4266, sl, n_head, n_kv, scale, 0, 0, ref);

                const auto b0 = run_solo_prod(pro_20c_64g, false, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, nullptr, 0, nullptr);
                for (int use_at : {0, 1}) {
                    const long long* atp = use_at ? d_at.as<long long>() : nullptr;
                    const int room = use_at ? 8532 : 0;  // room/2 == 4266 > 4096 triggers devq
                    const auto v3_0 = run_solo_prod(pro_20c_64g,   true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    const auto v3_1 = run_solo_prod(pro_20c_64g,   true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    const auto v3_2 = run_solo_prod(pro_20c_64g,   true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    const auto v1_0 = run_solo_prod(ultra_64c_256, true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    const auto v1_1 = run_solo_prod(ultra_64c_256, true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    const auto v1_2 = run_solo_prod(ultra_64c_256, true, d_q, h_q.size(), kv4266, pos0, rows, 0, 0, atp, room, nullptr);
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "solo_V4_L4266_R%d_%s", rows, use_at ? "at" : "eager");
                    check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, ref, "CPU");
                    check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0,  "B0");
                    std::snprintf(lbl, sizeof(lbl), "solo_ultra_V4_L4266_R%d_%s", rows, use_at ? "at" : "eager");
                    check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, ref, "CPU");
                    check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, b0,  "B0");
                }
            }
        }

        // B2) SWA + Ring wraparound (window=4096, ring=4096, pos0=8186, rows=12 -> keys=4108 > 4096 -> devq!)
        {
            constexpr int kRing = 4096;
            constexpr int rows = 12;
            constexpr int64_t pos0 = 8186;  // 8186 % 4096 == 4090: wraps across 8192 -> slot 0 on every Q-tile!
            KvPool kv_ring(p::MuseKvFmt::Q8_0, kRing, n_kv);
            fill_spiky_q8(kv_ring, 0x2026123103ULL);
            const auto h_q = fill_spiky_q(rows, 0xDD00ULL);
            Buffer d_q(h_q);

            std::vector<float> ref(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{};
            sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0; sl.pfx_len = 0;
            cpu_ref_attend_slot(h_q, nullptr, &kv_ring, sl, n_head, n_kv, scale, kRing, kRing, ref);

            const auto b0   = run_solo_prod(pro_20c_64g,   false, d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v3_0 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v3_1 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v3_2 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v1_0 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v1_1 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            const auto v1_2 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_ring, pos0, rows, kRing, kRing, nullptr, 0, nullptr);
            check_det3_and_metrics("solo_V4_SWA4096_wrap_R12", v3_0, v3_1, v3_2, ref, "CPU");
            check_det3_and_metrics("solo_V4_SWA4096_wrap_R12", v3_0, v3_1, v3_2, b0,  "B0");
            check_det3_and_metrics("solo_ultra_V4_SWA4096_wrap_R12", v1_0, v1_1, v1_2, ref, "CPU");
            check_det3_and_metrics("solo_ultra_V4_SWA4096_wrap_R12", v1_0, v1_1, v1_2, b0,  "B0");
        }

        // B3) Branching Tree16 (`d_tree16 != nullptr`, pos0=4200, rows=16 -> devq!) + sibling isolation
        {
            const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 1, 6, 7, 6, 0, 10, 11, 2, 13, 0};
            p::PolyTreeSpec16 ts{};
            p::rebuild_poly_tree16_dfs(raw_par, 16, &ts);
            Buffer d_tree(sizeof(ts));
            d_tree.put(&ts, sizeof(ts));

            constexpr int rows = 16;
            constexpr int64_t pos0 = 4200;
            KvPool kv_t(p::MuseKvFmt::Q8_0, int(pos0) + rows + 16, n_kv);
            fill_spiky_q8(kv_t, 0x2026123104ULL);
            const auto h_q = fill_spiky_q(rows, 0xEE00ULL);
            Buffer d_q(h_q);

            const auto b0   = run_solo_prod(pro_20c_64g,   false, d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v3_0 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v3_1 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v3_2 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v1_0 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v1_1 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v1_2 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            check_det3_and_metrics("solo_V4_tree16_pos4200_R16", v3_0, v3_1, v3_2, b0, "B0");
            check_det3_and_metrics("solo_ultra_V4_tree16_pos4200_R16", v1_0, v1_1, v1_2, b0, "B0");

            // Perturb sibling node_b (+10.0f K/V): disjoint sibling node_a MUST change by exact 0.0f!
            int node_a = -1, node_b = -1;
            for (int a = 1; a < rows && node_a < 0; ++a) {
                for (int b = a + 1; b < rows; ++b) {
                    if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                        node_a = a; node_b = b; break;
                    }
                }
            }
            std::vector<float> big_kv(size_t(n_kv) * size_t(kHd), 10.0f);
            kv_t.store_host_row(int(pos0) + node_b, big_kv.data(), false);
            kv_t.store_host_row(int(pos0) + node_b, big_kv.data(), true);
            kv_t.upload();

            const auto v3_pert = run_solo_prod(pro_20c_64g,   true, d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const auto v1_pert = run_solo_prod(ultra_64c_256, true, d_q, h_q.size(), kv_t, pos0, rows, 0, 0, nullptr, 0, d_tree.ptr);
            const size_t rf = size_t(n_head) * size_t(kHd);
            float max_a_v3 = 0.0f, max_a_v1 = 0.0f;
            float max_b_v3 = 0.0f, max_b_v1 = 0.0f;
            for (size_t i = 0; i < rf; ++i) {
                max_a_v3 = std::max(max_a_v3, std::fabs(v3_pert[size_t(node_a) * rf + i] - v3_0[size_t(node_a) * rf + i]));
                max_a_v1 = std::max(max_a_v1, std::fabs(v1_pert[size_t(node_a) * rf + i] - v1_0[size_t(node_a) * rf + i]));
                max_b_v3 = std::max(max_b_v3, std::fabs(v3_pert[size_t(node_b) * rf + i] - v3_0[size_t(node_b) * rf + i]));
                max_b_v1 = std::max(max_b_v1, std::fabs(v1_pert[size_t(node_b) * rf + i] - v1_0[size_t(node_b) * rf + i]));
            }
            const bool iso_ok = (node_a > 0 && node_b > 0 &&
                                 max_a_v3 == 0.0f && max_a_v1 == 0.0f &&
                                 max_b_v3 > 0.01f && max_b_v1 > 0.01f);
            std::printf("%s Q8V4 tree16 sibling isolation: ProV4(a=%.8f b=%.4f) UltraV4(a=%.8f b=%.4f)\n",
                        iso_ok ? "PASS" : "FAIL", max_a_v3, max_b_v3, max_a_v1, max_b_v1);
            if (!iso_ok) ++bad;
        }

        // B4) Full Muse 32K solo_32k L = 26410 (R in {5, 8, 12, 16}) vs B0 + 3x determinism
        {
            constexpr int kL26410 = 26410;
            KvPool kv26410(p::MuseKvFmt::Q8_0, kL26410, n_kv);
            fill_spiky_q8(kv26410, 0x2026123105ULL);
            for (int rows : {5, 8, 12, 16}) {
                const auto h_q = fill_spiky_q(rows, 0xFF00ULL + uint64_t(rows));
                Buffer d_q(h_q);
                const int64_t pos0 = kL26410 - rows;
                const auto b0   = run_solo_prod(pro_20c_64g,   false, d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v3_0 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v3_1 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v3_2 = run_solo_prod(pro_20c_64g,   true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v1_0 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v1_1 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                const auto v1_2 = run_solo_prod(ultra_64c_256, true,  d_q, h_q.size(), kv26410, pos0, rows, 0, 0, nullptr, 0, nullptr);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "solo_V4_L26410_R%d", rows);
                check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0, "B0");
                std::snprintf(lbl, sizeof(lbl), "solo_ultra_V4_L26410_R%d", rows);
                check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, b0, "B0");
            }
        }

        // B5) Production solo_4k SWA 39L (W=2048, ring=6144, R in {4, 16}, non-wrap & ring-wrap, Tree16 + FORCE_M3=1)
        {
            constexpr int kWin = 2048;
            constexpr int kRing = 6144;
            KvPool kv_swa(p::MuseKvFmt::Q8_0, kRing, n_kv);
            fill_spiky_q8(kv_swa, 0x2027010105ULL);

            struct Solo4kCase { const char* name; int64_t pos0; int rows; };
            const Solo4kCase s4_cases[] = {
                {"solo4k_swa_p5000_R4",  5000,  4},
                {"solo4k_swa_p5000_R16", 5000, 16},
                {"solo4k_swa_wrap_R16",  6136, 16},
            };
            for (const auto& sc : s4_cases) {
                const auto h_q = fill_spiky_q(sc.rows, 0x4400ULL + uint64_t(sc.pos0 + sc.rows));
                Buffer d_q(h_q);
                std::vector<float> ref(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = sc.rows; sl.pos0 = sc.pos0; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &kv_swa, sl, n_head, n_kv, scale, kWin, kRing, ref);

                // Both eager (`at == nullptr`) and MuseGlimmer captured/Tree16 shape (`at != nullptr, room = W + rows - 1`)
                // MUST route to V4_64x32_RegSm (3 dispatches: pack_q + v4_solo + join) on Pro 20c/64G.
                Buffer d_at(sizeof(long long));
                long long h_at = (long long) sc.pos0;
                d_at.put(&h_at, sizeof(h_at));
                for (int use_at : {0, 1}) {
                    const long long* atp = use_at ? d_at.as<long long>() : nullptr;
                    const int room = use_at ? (kWin + sc.rows - 1) : 0;

                    // AUTOTUNE=0 baseline (q32_k32 + join = 2 dispatches)
                    const uint64_t db0 = g::metal::stats().dispatches;
                    const auto b0 = run_solo_prod(pro_20c_64g, false, d_q, h_q.size(), kv_swa, sc.pos0, sc.rows, kWin, kRing, atp, room, nullptr);
                    const uint64_t disp_b0 = g::metal::stats().dispatches - db0;

                    // Pro 20c/64G V4_64x32_RegSm (pack_q + v4_solo + join = 3 dispatches)
                    const uint64_t dv4 = g::metal::stats().dispatches;
                    const auto v4_0 = run_solo_prod(pro_20c_64g, true, d_q, h_q.size(), kv_swa, sc.pos0, sc.rows, kWin, kRing, atp, room, nullptr);
                    const uint64_t disp_v4 = g::metal::stats().dispatches - dv4;
                    const auto v4_1 = run_solo_prod(pro_20c_64g, true, d_q, h_q.size(), kv_swa, sc.pos0, sc.rows, kWin, kRing, atp, room, nullptr);
                    const auto v4_2 = run_solo_prod(pro_20c_64g, true, d_q, h_q.size(), kv_swa, sc.pos0, sc.rows, kWin, kRing, atp, room, nullptr);

                    // Ultra 64c/256G Solo SWA (keys <= 4096) MUST stay on baseline q32_k32 + join (2 dispatches, NOT V4 3 dispatches)
                    const uint64_t du = g::metal::stats().dispatches;
                    const auto u_swa = run_solo_prod(ultra_64c_256, true, d_q, h_q.size(), kv_swa, sc.pos0, sc.rows, kWin, kRing, atp, room, nullptr);
                    const uint64_t disp_u = g::metal::stats().dispatches - du;

                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "%s_%s", sc.name, use_at ? "at" : "eager");
                    if (disp_b0 != 2u || disp_v4 != 3u || disp_u != 2u) {
                        std::printf("FAIL Q8V4 %s dispatch routing: disp_b0=%llu (exp 2) disp_v4=%llu (exp 3) disp_ultra=%llu (exp 2)\n",
                                    lbl, (unsigned long long) disp_b0, (unsigned long long) disp_v4, (unsigned long long) disp_u);
                        ++bad;
                    }
                    check_det3_and_metrics(lbl, v4_0, v4_1, v4_2, ref, "CPU");
                    check_det3_and_metrics(lbl, v4_0, v4_1, v4_2, b0,  "B0");
                    const Metrics mu = eval_metrics(u_swa, ref);
                    if (mu.nonfinite != 0 || mu.cos_sim < 0.999999 || mu.max_abs > 2e-3) {
                        std::printf("FAIL Q8V4 %s ultra solo SWA parity: cos=%.8f max=%.3e nf=%d\n",
                                    lbl, mu.cos_sim, mu.max_abs, mu.nonfinite);
                        ++bad;
                    }
                }
            }

            // solo_4k SWA Tree16 (W=2048, ring=6144, pos0=6136 wrap, rows=16) + exact 0.0f sibling isolation
            {
                const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 1, 6, 7, 6, 0, 10, 11, 2, 13, 0};
                p::PolyTreeSpec16 ts{};
                p::rebuild_poly_tree16_dfs(raw_par, 16, &ts);
                Buffer d_tree(sizeof(ts));
                d_tree.put(&ts, sizeof(ts));

                constexpr int rows = 16;
                constexpr int64_t pos0 = 6136;
                const auto h_q = fill_spiky_q(rows, 0x4500ULL);
                Buffer d_q(h_q);
                std::vector<float> ref(h_q.size(), 0.0f);
                cpu_ref_attend_tree16(h_q, kv_swa, pos0, rows, ts, n_head, n_kv, scale, kWin, kRing, ref);

                const auto b0   = run_solo_prod(pro_20c_64g, false, d_q, h_q.size(), kv_swa, pos0, rows, kWin, kRing, nullptr, 0, d_tree.ptr);
                const auto v4_0 = run_solo_prod(pro_20c_64g, true,  d_q, h_q.size(), kv_swa, pos0, rows, kWin, kRing, nullptr, 0, d_tree.ptr);
                const auto v4_1 = run_solo_prod(pro_20c_64g, true,  d_q, h_q.size(), kv_swa, pos0, rows, kWin, kRing, nullptr, 0, d_tree.ptr);
                const auto v4_2 = run_solo_prod(pro_20c_64g, true,  d_q, h_q.size(), kv_swa, pos0, rows, kWin, kRing, nullptr, 0, d_tree.ptr);
                check_det3_and_metrics("solo4k_swa_tree16_wrap_R16", v4_0, v4_1, v4_2, ref, "CPU");
                check_det3_and_metrics("solo4k_swa_tree16_wrap_R16", v4_0, v4_1, v4_2, b0,  "B0");

                int node_a = -1, node_b = -1;
                for (int a = 1; a < rows && node_a < 0; ++a) {
                    for (int b = a + 1; b < rows; ++b) {
                        if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                            node_a = a; node_b = b; break;
                        }
                    }
                }
                std::vector<float> big_kv(size_t(n_kv) * size_t(kHd), 10.0f);
                const int phys_b = int((pos0 + int64_t(node_b)) % int64_t(kRing));
                kv_swa.store_host_row(phys_b, big_kv.data(), false);
                kv_swa.store_host_row(phys_b, big_kv.data(), true);
                kv_swa.upload();
                const auto v4_pert = run_solo_prod(pro_20c_64g, true, d_q, h_q.size(), kv_swa, pos0, rows, kWin, kRing, nullptr, 0, d_tree.ptr);
                const size_t rf = size_t(n_head) * size_t(kHd);
                float max_a = 0.0f, max_b = 0.0f;
                for (size_t i = 0; i < rf; ++i) {
                    max_a = std::max(max_a, std::fabs(v4_pert[size_t(node_a) * rf + i] - v4_0[size_t(node_a) * rf + i]));
                    max_b = std::max(max_b, std::fabs(v4_pert[size_t(node_b) * rf + i] - v4_0[size_t(node_b) * rf + i]));
                }
                const bool iso_ok = (node_a > 0 && node_b > 0 && max_a == 0.0f && max_b > 0.01f);
                std::printf("%s Q8V4 solo4k SWA tree16 sibling isolation: a=%.8f b=%.4f\n",
                            iso_ok ? "PASS" : "FAIL", max_a, max_b);
                if (!iso_ok) ++bad;
            }

            // FORCE_M3=1 rollback MUST cleanly disable try_attend_128_q8_mpp (returns false, 0 dispatches)
            {
                const auto h_q = fill_spiky_q(16, 0x4600ULL);
                Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
                p::Kvq8 kq{static_cast<const int8_t*>(kv_swa.dev_k()), static_cast<const uint16_t*>(kv_swa.dev_ks()), 0};
                p::Kvq8 vq{static_cast<const int8_t*>(kv_swa.dev_v()), static_cast<const uint16_t*>(kv_swa.dev_vs()), 0};
                md::set_hw_topo_override_for_test(&pro_20c_64g);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(1);
                const uint64_t df0 = g::metal::stats().dispatches;
                const bool fm3_ret = p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 5000, 16, d_out.as<float>(),
                    kHd, n_head, n_kv, scale, s, kWin, kRing, false, nullptr, 0,
                    kq, vq, nullptr, nullptr, nullptr);
                const uint64_t df1 = g::metal::stats().dispatches;
                md::set_metal_force_m3_override_for_test(0);
                if (fm3_ret || df1 != df0) {
                    std::printf("FAIL Q8V4 solo FORCE_M3=1 rollback: ret=%d disp=%llu->%llu\n",
                                int(fm3_ret), (unsigned long long) df0, (unsigned long long) df1);
                    ++bad;
                }
            }
        }
    }

    // ---- Part C: Production metal_muse_batch_attend_only CoW Cascade (Pro V4 vs Ultra V4 vs B0 vs CPU) ----
    {
        p::metal_muse_attn_batch_set_override(1);
        p::metal_muse_kv_cow_set_override(1);
        p::metal_muse_attn_batch_devq_set_override(1);

        struct CowProdCase {
            const char* name;
            int C;
            int m;
            int pfx_len;
            int sfx_len;
            bool check_cpu;
        };
        const CowProdCase ccases[] = {
            {"cow_R5_pfx1024",    5, 1,  1024, 42, true},
            {"cow_R16_pfx1024",   4, 4,  1024, 42, true},
            {"cow_R20_pfx1024",   4, 5,  1024, 42, true},  // m_tot=320: padded_128=384 != padded_64=320 (partial SG tail!)
            {"cow_R24_pfx1024",   4, 6,  1024, 42, true},
            {"cow_R32_pfx1024",   8, 4,  1024, 42, true},
            {"cow_4x32k_R24",     4, 6, 26368, 42, false},  // 26368 + 42 == 26410!
            {"cow_8x32k_R32",     8, 4, 26368, 42, false},  // 26368 + 42 == 26410!
        };

        for (const auto& cc : ccases) {
            const int total_rows = cc.C * cc.m;
            KvPool pfx(p::MuseKvFmt::Q8_0, cc.pfx_len, n_kv);
            fill_spiky_q8(pfx, 0x2026123110ULL + uint64_t(cc.pfx_len) + uint64_t(total_rows));
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<p::MuseSlotKvDesc> slots(cc.C);
            for (int i = 0; i < cc.C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, cc.sfx_len + 16, n_kv));
                fill_spiky_q8(*sfx[i], 0x2026123120ULL + uint64_t(i * 17 + total_rows));
                slots[i].seq_id = i;
                slots[i].row_off = i * cc.m;
                slots[i].n_tokens = cc.m;
                slots[i].pos0 = int64_t(cc.pfx_len + cc.sfx_len - cc.m);
                slots[i].pfx_len = cc.pfx_len;
                slots[i].pfx_k = pfx.dev_k(); slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v = pfx.dev_v(); slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k = sfx[i]->dev_k(); slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v = sfx[i]->dev_v(); slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x123400ULL + uint64_t(total_rows));
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            auto run_cow_prod = [&](const md::MetalHwTopo& topo, bool autotune) {
                md::set_hw_topo_override_for_test(&topo);
                md::set_metal_autotune_override_for_test(autotune ? 1 : 0);
                ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
                const bool ok = p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), cc.C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL Q8V3V1 %s: metal_muse_batch_attend_only returned false\n", cc.name);
                    ++bad;
                }
                return d_out.read<float>(h_q.size());
            };

            const auto b0   = run_cow_prod(pro_20c_64g,   false);
            const auto v3_0 = run_cow_prod(pro_20c_64g,   true);
            const auto v3_1 = run_cow_prod(pro_20c_64g,   true);
            const auto v3_2 = run_cow_prod(pro_20c_64g,   true);
            const auto v1_0 = run_cow_prod(ultra_64c_256, true);
            const auto v1_1 = run_cow_prod(ultra_64c_256, true);
            const auto v1_2 = run_cow_prod(ultra_64c_256, true);

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "prod_V4_%s", cc.name);
            check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0, "B0");
            std::snprintf(lbl, sizeof(lbl), "prod_ultra_V4_%s", cc.name);
            check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, b0, "B0");

            if (cc.check_cpu) {
                std::vector<float> ref(h_q.size(), 0.0f);
                for (int i = 0; i < cc.C; ++i) {
                    cpu_ref_attend_slot(h_q, &pfx, sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref);
                }
                std::snprintf(lbl, sizeof(lbl), "prod_V4_%s", cc.name);
                check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, ref, "CPU");
                std::snprintf(lbl, sizeof(lbl), "prod_ultra_V4_%s", cc.name);
                check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, ref, "CPU");
            }
        }
    }

    // ---- Part D: Production metal_muse_batch_attend_only Batched SWA (Pro V4 + Ultra V4/guard vs B0 vs CPU + FORCE_M3=1) ----
    {
        p::metal_muse_attn_batch_set_override(1);
        p::metal_muse_kv_cow_set_override(1);
        p::metal_muse_attn_batch_devq_set_override(1);
        constexpr int kWin = 2048;
        constexpr int kRing = 6144;
        constexpr int m = 4;

        for (int C : {4, 8, 16}) {
            const int total_rows = C * m;
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kRing, n_kv));
                fill_spiky_q8(*pools[i], 0x20270200ULL + uint64_t(C * 100 + i));
                slots[i].seq_id = i;
                slots[i].row_off = i * m;
                slots[i].n_tokens = m;
                slots[i].pos0 = 5000 + int64_t(i) * 197;  // mixes non-wrapped & ring-wrapped slots
                slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k(); slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v(); slots[i].sfx_vs = pools[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x560000ULL + uint64_t(C));
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            auto run_swa_prod = [&](const md::MetalHwTopo& topo, bool autotune, uint64_t* out_disp = nullptr) {
                md::set_hw_topo_override_for_test(&topo);
                md::set_metal_autotune_override_for_test(autotune ? 1 : 0);
                md::set_metal_force_m3_override_for_test(0);
                ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
                const uint64_t d0 = g::metal::stats().dispatches;
                const bool ok = p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
                if (out_disp) *out_disp = g::metal::stats().dispatches - d0;
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL Q8V4 prod_swa_C%d: metal_muse_batch_attend_only returned false\n", C);
                    ++bad;
                }
                return d_out.read<float>(h_q.size());
            };

            const auto b0   = run_swa_prod(pro_20c_64g,   false);
            const auto v4_0 = run_swa_prod(pro_20c_64g,   true);
            const auto v4_1 = run_swa_prod(pro_20c_64g,   true);
            const auto v4_2 = run_swa_prod(pro_20c_64g,   true);
            uint64_t disp_u = 0;
            const auto u_0  = run_swa_prod(ultra_64c_256, true, &disp_u);
            const auto u_1  = run_swa_prod(ultra_64c_256, true);
            const auto u_2  = run_swa_prod(ultra_64c_256, true);

            std::vector<float> ref(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale, kWin, kRing, ref);
            }
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "prod_V4_swa_%dx32k_m4", C);
            check_det3_and_metrics(lbl, v4_0, v4_1, v4_2, ref, "CPU");
            check_det3_and_metrics(lbl, v4_0, v4_1, v4_2, b0,  "B0");
            if (disp_u != 3u) {
                std::printf("FAIL Q8V4 prod_ultra_V4_swa_%dx32k_m4 dispatch routing: disp=%llu (exp 3)\n",
                            C, (unsigned long long) disp_u);
                ++bad;
            }
            std::snprintf(lbl, sizeof(lbl), "prod_ultra_V4_swa_%dx32k_m4", C);
            check_det3_and_metrics(lbl, u_0, u_1, u_2, ref, "CPU");
            check_det3_and_metrics(lbl, u_0, u_1, u_2, b0,  "B0");

            // FORCE_M3=1 rollback MUST cleanly disable batched SWA (returns false, 0 dispatches)
            if (C == 8) {
                md::set_hw_topo_override_for_test(&pro_20c_64g);
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_force_m3_override_for_test(1);
                const uint64_t df0 = g::metal::stats().dispatches;
                const bool fm3_ret = p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
                const uint64_t df1 = g::metal::stats().dispatches;
                md::set_metal_force_m3_override_for_test(0);
                if (fm3_ret || df1 != df0) {
                    std::printf("FAIL Q8V4 batch_swa FORCE_M3=1 rollback: ret=%d disp=%llu->%llu\n",
                                int(fm3_ret), (unsigned long long) df0, (unsigned long long) df1);
                    ++bad;
                }
            }
        }

        // Ultra 64c/256G Batched SWA sub-tile & m_tot < 32 runtime guard parity:
        //   - max_m = 32 ragged ({2, 1, 2, 1}) + wrap-around ring -> 3 dispatches (pack_q + v4_batch + join)
        //   - max_m = 48 ({3, 3, 3, 3}) + wrap-around ring       -> 3 dispatches (pack_q + v4_batch + join)
        //   - max_m = 16 ({1, 1, 1, 1}) + wrap-around ring       -> 2 dispatches (batch_q16_k32_tgq + join, NOT V4!)
        struct UltraSwaCase {
            const char* name;
            int n_toks[4];
            uint64_t exp_disp;
        };
        const UltraSwaCase ultra_swa_cases[] = {
            {"prod_ultra_V4_swa_m32_ragged", {2, 1, 2, 1}, 3u},
            {"prod_ultra_V4_swa_m48",        {3, 3, 3, 3}, 3u},
            {"prod_ultra_swa_m16_guard",     {1, 1, 1, 1}, 2u},
        };
        const int64_t wrap_pos0[4] = {5000, 6142, 6143, 6250};
        for (size_t ci = 0; ci < sizeof(ultra_swa_cases) / sizeof(ultra_swa_cases[0]); ++ci) {
            const auto& uc = ultra_swa_cases[ci];
            constexpr int C = 4;
            int total_rows = 0;
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kRing, n_kv));
                fill_spiky_q8(*pools[i], 0x20270400ULL + uint64_t(ci * 16 + size_t(i)));
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = uc.n_toks[i];
                slots[i].pos0 = wrap_pos0[i];
                slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k(); slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v(); slots[i].sfx_vs = pools[i]->dev_vs();
                total_rows += uc.n_toks[i];
            }
            const auto h_q = fill_spiky_q(total_rows, 0x570000ULL + uint64_t(ci));
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            auto run_ultra_swa = [&](bool autotune, uint64_t* out_disp = nullptr) {
                md::set_hw_topo_override_for_test(&ultra_64c_256);
                md::set_metal_autotune_override_for_test(autotune ? 1 : 0);
                md::set_metal_force_m3_override_for_test(0);
                ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
                const uint64_t d0 = g::metal::stats().dispatches;
                const bool ok = p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
                if (out_disp) *out_disp = g::metal::stats().dispatches - d0;
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("FAIL Q8V4 %s: metal_muse_batch_attend_only returned false\n", uc.name);
                    ++bad;
                }
                return d_out.read<float>(h_q.size());
            };

            const auto b0 = run_ultra_swa(/*autotune=*/false);
            uint64_t disp_u = 0;
            const auto u0 = run_ultra_swa(/*autotune=*/true, &disp_u);
            const auto u1 = run_ultra_swa(/*autotune=*/true);
            const auto u2 = run_ultra_swa(/*autotune=*/true);

            std::vector<float> ref(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale, kWin, kRing, ref);
            }
            if (disp_u != uc.exp_disp) {
                std::printf("FAIL Q8V4 %s dispatch routing: disp=%llu (exp %llu)\n",
                            uc.name, (unsigned long long) disp_u, (unsigned long long) uc.exp_disp);
                ++bad;
            }
            check_det3_and_metrics(uc.name, u0, u1, u2, ref, "CPU");
            check_det3_and_metrics(uc.name, u0, u1, u2, b0,  "B0");
        }
    }

    // ---- Part E: Real Metal Graph Capture + Replay Parity (Solo Global 32K, Solo SWA 4K + cold-stream fallback, CoW, Batched SWA) ----
    {
        p::metal_attn_q8_mpp_set_override(1);
        p::metal_muse_attn_batch_set_override(1);
        p::metal_muse_kv_cow_set_override(1);
        p::metal_muse_attn_batch_devq_set_override(1);
        md::set_hw_topo_override_for_test(&pro_20c_64g);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);

        auto capture_replay_check = [&](const char* label, g::Stream st, Buffer& d_out, size_t n_el,
                                        size_t exp_nodes, double eager_tol,
                                        const std::vector<float>& ref_cpu,
                                        const std::vector<float>& ref_eager, auto&& dispatch_fn) {
            ck(g::memset_async(d_out.ptr, 0xFF, n_el * sizeof(float), st));
            ck(g::stream_synchronize(st));
            g::Graph gr = nullptr;
            ck(g::begin_capture(st));
            const bool cap_ok = dispatch_fn();
            ck(g::end_capture(st, &gr));
            size_t n_nodes = 0;
            if (gr) ck(g::graph_node_count(gr, &n_nodes));
            if (!cap_ok || !gr || n_nodes != exp_nodes) {
                std::printf("FAIL Q8V4 capture %-28s: ok=%d gr=%d nodes=%zu (exp %zu)\n",
                            label, int(cap_ok), int(gr != nullptr), n_nodes, exp_nodes);
                if (gr) ck(g::graph_destroy(gr));
                ++bad;
                return;
            }
            g::GraphExec gx = nullptr;
            ck(g::graph_instantiate(&gx, gr));
            ck(g::memset_async(d_out.ptr, 0xFF, n_el * sizeof(float), st));
            ck(g::graph_launch(gx, st));
            ck(g::stream_synchronize(st));
            const auto got = d_out.read<float>(n_el);
            ck(g::graph_exec_destroy(gx));
            ck(g::graph_destroy(gr));

            const Metrics mc = eval_metrics(got, ref_cpu);
            const Metrics me = eval_metrics(got, ref_eager);
            const bool pass = (mc.nonfinite == 0 && mc.cos_sim >= 0.999999 && mc.max_abs <= 2e-3 &&
                               me.nonfinite == 0 && me.cos_sim >= 0.999999 && me.max_abs <= eager_tol);
            std::printf("%s Q8V4 capture %-28s: nodes=%zu vs CPU(cos=%.7f max=%.2e) vs eager(max=%.2e)\n",
                        pass ? "PASS" : "FAIL", label, n_nodes, mc.cos_sim, mc.max_abs, me.max_abs);
            if (!pass) ++bad;
        };

        // E1) Solo Global 32K (L=4266, R=12, d_at != nullptr, room=8532) on warm stream s -> 3 nodes (pack_q + v4 + join)
        {
            constexpr int kL = 4266, rows = 12;
            constexpr int64_t pos0 = kL - rows;
            KvPool kv(p::MuseKvFmt::Q8_0, kL, n_kv);
            fill_spiky_q8(kv, 0x20270301ULL);
            const auto h_q = fill_spiky_q(rows, 0x6100ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float)), d_at(sizeof(long long));
            long long h_at = (long long) pos0;
            d_at.put(&h_at, sizeof(h_at));
            p::Kvq8 kq{static_cast<const int8_t*>(kv.dev_k()), static_cast<const uint16_t*>(kv.dev_ks()), 0};
            p::Kvq8 vq{static_cast<const int8_t*>(kv.dev_v()), static_cast<const uint16_t*>(kv.dev_vs()), 0};

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{}; sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0;
            cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, 0, 0, ref_cpu);

            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                0, 0, false, d_at.as<long long>(), 8532, kq, vq, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E1 eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("solo_global_L4266_R12_at", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                    0, 0, false, d_at.as<long long>(), 8532, kq, vq, nullptr, nullptr, nullptr);
            });
        }

        // E2) Solo SWA 4K (W=2048, ring=6144, pos0=6136 wrap, R=16, d_at != nullptr, room=2063) on warm s (3 nodes)
        //     + brand-new cold stream s_cold (0 prior eager calls: lazy host-side newBuffer + V4 prewarm -> 3 nodes!)
        {
            constexpr int kWin = 2048, kRing = 6144, rows = 16;
            constexpr int64_t pos0 = 6136;
            constexpr int kRoom = kWin + rows - 1;
            KvPool kv(p::MuseKvFmt::Q8_0, kRing, n_kv);
            fill_spiky_q8(kv, 0x20270302ULL);
            const auto h_q = fill_spiky_q(rows, 0x6200ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float)), d_at(sizeof(long long));
            long long h_at = (long long) pos0;
            d_at.put(&h_at, sizeof(h_at));
            p::Kvq8 kq{static_cast<const int8_t*>(kv.dev_k()), static_cast<const uint16_t*>(kv.dev_ks()), 0};
            p::Kvq8 vq{static_cast<const int8_t*>(kv.dev_v()), static_cast<const uint16_t*>(kv.dev_vs()), 0};

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{}; sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0;
            cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, kWin, kRing, ref_cpu);

            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                kWin, kRing, false, d_at.as<long long>(), kRoom, kq, vq, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E2 eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("solo4k_swa_wrap_R16_at", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                    kWin, kRing, false, d_at.as<long long>(), kRoom, kq, vq, nullptr, nullptr, nullptr);
            });

            // Brand-new cold stream s_cold (0 prior eager calls, V4 already pre-warmed): mirrors MuseGlimmer
            // first-capture solo/Tree16 decode where AttnQ8MppScratch allocates capture-safe host-side newBuffer.
            g::Stream s_cold = nullptr;
            ck(g::stream_create(&s_cold));
            capture_replay_check("solo4k_swa_cold_stream_v4", s_cold, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s_cold,
                    kWin, kRing, false, d_at.as<long long>(), kRoom, kq, vq, nullptr, nullptr, nullptr);
            });
            ck(g::stream_destroy(s_cold));
        }

        // E3) CoW Cascade (C=4, m=4, pfx=1024, sfx=42) on warm s -> 5 nodes (cow_pack + v4_cow + pack_slots + sfx + join)
        {
            constexpr int C = 4, m = 4, total_rows = C * m, pfx_len = 1024, sfx_len = 42;
            KvPool pfx(p::MuseKvFmt::Q8_0, pfx_len, n_kv);
            fill_spiky_q8(pfx, 0x20270303ULL);
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, sfx_len + 16, n_kv));
                fill_spiky_q8(*sfx[i], 0x20270310ULL + uint64_t(i));
                slots[i].seq_id = i; slots[i].row_off = i * m; slots[i].n_tokens = m;
                slots[i].pos0 = int64_t(pfx_len + sfx_len - m); slots[i].pfx_len = pfx_len;
                slots[i].pfx_k = pfx.dev_k(); slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v = pfx.dev_v(); slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k = sfx[i]->dev_k(); slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v = sfx[i]->dev_v(); slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x6300ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, &pfx, sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref_cpu);
            }
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::metal_muse_batch_attend_only(
                d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E3 eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("cow_cascade_C4_m4_pfx1024", s, d_out, h_q.size(), 5u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
            });
        }

        // E4) Batched SWA (C=8, m=4, W=2048, ring=6144) on warm s -> 3 nodes (pack_slots + v4_batch + join)
        {
            constexpr int C = 8, m = 4, total_rows = C * m, kWin = 2048, kRing = 6144;
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kRing, n_kv));
                fill_spiky_q8(*pools[i], 0x20270340ULL + uint64_t(i));
                slots[i].seq_id = i; slots[i].row_off = i * m; slots[i].n_tokens = m;
                slots[i].pos0 = 5000 + int64_t(i) * 197; slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k(); slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v(); slots[i].sfx_vs = pools[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x6400ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale, kWin, kRing, ref_cpu);
            }
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::metal_muse_batch_attend_only(
                d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E4 eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("batch_swa_8x32k_m4", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            });
        }

        // ---- Ultra 64c/256G Metal Graph Capture + Replay Parity (allow_v4_probe == false during capture!) ----
        md::set_hw_topo_override_for_test(&ultra_64c_256);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);

        // E1-Ultra) Solo Global 32K (L=4266, R=12, d_at != nullptr, room=8532, splits=32) -> 3 nodes (pack_q + v4 + join)
        {
            constexpr int kL = 4266, rows = 12;
            constexpr int64_t pos0 = kL - rows;
            const auto sp = p::plan_solo_attn_q8_devq(ultra_64c_256, true, false, n_kv, rows * gqa, gqa, kL, 63);
            if (sp.kernel != p::SoloAttnQ8DevqKernel::V4_64x32_RegSm || sp.splits != 32) {
                std::printf("FAIL Q8V4 capture E1-Ultra plan: k=%d s=%d (exp V4, 32)\n", int(sp.kernel), sp.splits);
                ++bad;
            }
            KvPool kv(p::MuseKvFmt::Q8_0, kL, n_kv);
            fill_spiky_q8(kv, 0x20270501ULL);
            const auto h_q = fill_spiky_q(rows, 0x7100ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float)), d_at(sizeof(long long));
            long long h_at = (long long) pos0;
            d_at.put(&h_at, sizeof(h_at));
            p::Kvq8 kq{static_cast<const int8_t*>(kv.dev_k()), static_cast<const uint16_t*>(kv.dev_ks()), 0};
            p::Kvq8 vq{static_cast<const int8_t*>(kv.dev_v()), static_cast<const uint16_t*>(kv.dev_vs()), 0};

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{}; sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0;
            cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, 0, 0, ref_cpu);

            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                0, 0, false, d_at.as<long long>(), 8532, kq, vq, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E1-Ultra eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("ultra_solo_global_s32_at", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                    0, 0, false, d_at.as<long long>(), 8532, kq, vq, nullptr, nullptr, nullptr);
            });
        }

        // E2-Ultra) Solo SWA 4K (W=2048, ring=6144, pos0=6136 wrap, R=16, d_at != nullptr, room=2063) -> 2 nodes (baseline q32_k32 + join, NOT V4 3-node!)
        {
            constexpr int kWin = 2048, kRing = 6144, rows = 16;
            constexpr int64_t pos0 = 6136;
            constexpr int kRoom = kWin + rows - 1;
            KvPool kv(p::MuseKvFmt::Q8_0, kRing, n_kv);
            fill_spiky_q8(kv, 0x20270502ULL);
            const auto h_q = fill_spiky_q(rows, 0x7200ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float)), d_at(sizeof(long long));
            long long h_at = (long long) pos0;
            d_at.put(&h_at, sizeof(h_at));
            p::Kvq8 kq{static_cast<const int8_t*>(kv.dev_k()), static_cast<const uint16_t*>(kv.dev_ks()), 0};
            p::Kvq8 vq{static_cast<const int8_t*>(kv.dev_v()), static_cast<const uint16_t*>(kv.dev_vs()), 0};

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            p::MuseSlotKvDesc sl{}; sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0;
            cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, kWin, kRing, ref_cpu);

            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::try_attend_128_q8_mpp(
                d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                kWin, kRing, false, d_at.as<long long>(), kRoom, kq, vq, nullptr, nullptr, nullptr);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E2-Ultra eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("ultra_solo4k_swa_base2_at", s, d_out, h_q.size(), 2u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::try_attend_128_q8_mpp(
                    d_q.as<float>(), 0, rows, d_out.as<float>(), kHd, n_head, n_kv, scale, s,
                    kWin, kRing, false, d_at.as<long long>(), kRoom, kq, vq, nullptr, nullptr, nullptr);
            });
        }

        // E3-Ultra) CoW Cascade (C=4, m=6, R=24, pfx=4096, sfx=42, splits=16) -> 5 nodes (cow_pack + v4_cow + pack_slots + sfx + join)
        {
            constexpr int C = 4, m = 6, total_rows = C * m, pfx_len = 4096, sfx_len = 42;
            const auto cp = p::plan_muse_cow_pfx_q8(
                ultra_64c_256, true, false, p::MuseKvFmt::Q8_0, true, gqa, n_kv, /*m_tot=*/total_rows * gqa, pfx_len, 62);
            if (cp.kernel != p::MuseCowPfxQ8Kernel::V4_64x32_RegSm || cp.splits != 16) {
                std::printf("FAIL Q8V4 capture E3-Ultra plan: k=%d s=%d (exp V4, 16)\n", int(cp.kernel), cp.splits);
                ++bad;
            }
            KvPool pfx(p::MuseKvFmt::Q8_0, pfx_len, n_kv);
            fill_spiky_q8(pfx, 0x20270503ULL);
            std::vector<std::unique_ptr<KvPool>> sfx;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, sfx_len + 16, n_kv));
                fill_spiky_q8(*sfx[i], 0x20270510ULL + uint64_t(i));
                slots[i].seq_id = i; slots[i].row_off = i * m; slots[i].n_tokens = m;
                slots[i].pos0 = int64_t(pfx_len + sfx_len - m); slots[i].pfx_len = pfx_len;
                slots[i].pfx_k = pfx.dev_k(); slots[i].pfx_ks = pfx.dev_ks();
                slots[i].pfx_v = pfx.dev_v(); slots[i].pfx_vs = pfx.dev_vs();
                slots[i].sfx_k = sfx[i]->dev_k(); slots[i].sfx_ks = sfx[i]->dev_ks();
                slots[i].sfx_v = sfx[i]->dev_v(); slots[i].sfx_vs = sfx[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x7300ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, &pfx, sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref_cpu);
            }
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::metal_muse_batch_attend_only(
                d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E3-Ultra eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("ultra_cow_C4_m6_pfx4096_s16", s, d_out, h_q.size(), 5u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, 0, 0, s);
            });
        }

        // E4-Ultra) Batched SWA (C=8, m=4, W=2048, ring=6144, splits=16) -> 3 nodes (pack_slots + v4_batch + join)
        {
            constexpr int C = 8, m = 4, total_rows = C * m, kWin = 2048, kRing = 6144;
            const auto bp = p::plan_muse_batch_swa_q8_noncow(
                ultra_64c_256, true, false, p::MuseKvFmt::Q8_0, true, gqa, C, n_kv, m * gqa, kWin + m - 1, 47);
            if (bp.kernel != p::MuseBatchNonCowQ8Kernel::V4_64x32_RegSm || bp.splits != 16) {
                std::printf("FAIL Q8V4 capture E4-Ultra plan: k=%d s=%d (exp V4, 16)\n", int(bp.kernel), bp.splits);
                ++bad;
            }
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kRing, n_kv));
                fill_spiky_q8(*pools[i], 0x20270540ULL + uint64_t(i));
                slots[i].seq_id = i; slots[i].row_off = i * m; slots[i].n_tokens = m;
                slots[i].pos0 = 5000 + int64_t(i) * 197; slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k(); slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v(); slots[i].sfx_vs = pools[i]->dev_vs();
            }
            const auto h_q = fill_spiky_q(total_rows, 0x7400ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale, kWin, kRing, ref_cpu);
            }
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::metal_muse_batch_attend_only(
                d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E4-Ultra eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("ultra_batch_swa_8x32k_s16", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            });
        }

        // E5-Ultra) Batched SWA ragged max_m_tot=32 ({2,1,2,1}) + wrap-around ring (W=2048, ring=6144, splits=16) -> 3 nodes
        {
            constexpr int C = 4, kWin = 2048, kRing = 6144;
            const int n_toks[4] = {2, 1, 2, 1};
            const int64_t wrap_pos0[4] = {5000, 6142, 6143, 6250};
            const auto bp = p::plan_muse_batch_swa_q8_noncow(
                ultra_64c_256, true, false, p::MuseKvFmt::Q8_0, true, gqa, C, n_kv, 32, kWin + 1, 252);
            if (bp.kernel != p::MuseBatchNonCowQ8Kernel::V4_64x32_RegSm || bp.splits != 16) {
                std::printf("FAIL Q8V4 capture E5-Ultra plan: k=%d s=%d (exp V4, 16)\n", int(bp.kernel), bp.splits);
                ++bad;
            }
            int total_rows = 0;
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kRing, n_kv));
                fill_spiky_q8(*pools[i], 0x20270580ULL + uint64_t(i));
                slots[i].seq_id = i; slots[i].row_off = total_rows; slots[i].n_tokens = n_toks[i];
                slots[i].pos0 = wrap_pos0[i]; slots[i].pfx_len = 0;
                slots[i].sfx_k = pools[i]->dev_k(); slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v = pools[i]->dev_v(); slots[i].sfx_vs = pools[i]->dev_vs();
                total_rows += n_toks[i];
            }
            const auto h_q = fill_spiky_q(total_rows, 0x7500ULL);
            Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale, kWin, kRing, ref_cpu);
            }
            ck(g::memset_async(d_out.ptr, 0xFF, h_q.size() * sizeof(float), s));
            const bool e_ok = p::metal_muse_batch_attend_only(
                d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            ck(g::stream_synchronize(s));
            if (!e_ok) { std::printf("FAIL Q8V4 capture E5-Ultra eager\n"); ++bad; }
            const auto ref_eager = d_out.read<float>(h_q.size());

            capture_replay_check("ultra_batch_swa_m32_ragged", s, d_out, h_q.size(), 3u, 5e-4, ref_cpu, ref_eager, [&] {
                return p::metal_muse_batch_attend_only(
                    d_q.as<float>(), d_out.as<float>(), slots.data(), C, total_rows,
                    p::MuseKvFmt::Q8_0, n_head, n_kv, kHd, scale, kWin, kRing, s);
            });
        }
    }

    return bad;
}

template <class Fn>
double bench_ms(g::Stream s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(g::stream_synchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ck(g::stream_synchronize(s));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
}

int run_gate0_bench(g::Stream s, std::mt19937& rng) {
    const int n_head = 32, n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    const auto& topo = md::hw_topo();
    std::printf("\n=== Gate 0 G0-3 Microbench: Muse 30B (H=%d, Hkv=%d, D=%d, 13G+39S=52L) on %s (%d cores) ===\n",
                n_head, n_kv, kHd, topo.device_name.c_str(), topo.gpu_cores);

    const p::MuseKvFmt all_fmts[3] = {p::MuseKvFmt::Q8_0, p::MuseKvFmt::Fp16, p::MuseKvFmt::Nvfp4};

    // Store ms table: [fmt][c_idx (0=C8, 1=C16)][m_idx (0=m1, 1=m4)]
    double store_1l_ms[3][2][2]{};
    // SWA ms table: [fmt (0=q8_0, 1=fp16)][c_idx][m_idx]
    double swa_1l_ms[2][2][2]{};

    std::printf("\n--- 1) 52L Fused Batched K+V Store ---\n");
    for (int fi = 0; fi < 3; ++fi) {
        const p::MuseKvFmt fmt = all_fmts[fi];
        for (int ci = 0; ci < 2; ++ci) {
            const int C = (ci == 0) ? 8 : 16;
            for (int mi = 0; mi < 2; ++mi) {
                const int m = (mi == 0) ? 1 : 4;
                const int total_rows = C * m;
                std::vector<std::unique_ptr<KvPool>> pools;
                std::vector<p::MuseSlotKvDesc> slots(C);
                for (int i = 0; i < C; ++i) {
                    pools.push_back(std::make_unique<KvPool>(fmt, 256, n_kv));
                    slots[i].seq_id = i;
                    slots[i].row_off = i * m;
                    slots[i].n_tokens = m;
                    slots[i].pos0 = 64;
                    slots[i].pfx_len = 0;
                    slots[i].sfx_k = pools[i]->dev_k();
                    slots[i].sfx_ks = pools[i]->dev_ks();
                    slots[i].sfx_v = pools[i]->dev_v();
                    slots[i].sfx_vs = pools[i]->dev_vs();
                }
                auto h_k = rand_vec(size_t(total_rows) * size_t(n_kv * kHd), rng);
                auto h_v = rand_vec(size_t(total_rows) * size_t(n_kv * kHd), rng);
                Buffer d_k(h_k), d_v(h_v);
                const double ms = bench_ms(s, 10, 50, [&] {
                    if (!p::metal_muse_batch_kv_store(d_k.as<float>(), d_v.as<float>(), slots.data(), C,
                                                      total_rows, fmt, n_kv, kHd, 0, s)) {
                        throw std::runtime_error("bench kv_store returned false");
                    }
                });
                store_1l_ms[fi][ci][mi] = ms;
                std::printf("  Store %-5s C=%2d m=%d (R=%2d): 1L=%6.3f ms | 52L=%6.2f ms\n",
                            fmt_name(fmt), C, m, total_rows, ms, ms * 52.0);
            }
        }
    }

    std::printf("\n--- 2) 39L SWA Batched MPP Attention (W=4096, ring=6144) ---\n");
    for (int fi = 0; fi < 2; ++fi) {
        const p::MuseKvFmt fmt = all_fmts[fi];  // q8_0, fp16
        for (int ci = 0; ci < 2; ++ci) {
            const int C = (ci == 0) ? 8 : 16;
            const int ring = 6144;
            std::vector<std::unique_ptr<KvPool>> pools;
            for (int i = 0; i < C; ++i) {
                pools.push_back(std::make_unique<KvPool>(fmt, ring, n_kv));
                pools[i]->fill_random(rng, 0.4f);
            }
            for (int mi = 0; mi < 2; ++mi) {
                const int m = (mi == 0) ? 1 : 4;
                const int total_rows = C * m;
                std::vector<p::MuseSlotKvDesc> slots(C);
                for (int i = 0; i < C; ++i) {
                    slots[i].seq_id = i;
                    slots[i].row_off = i * m;
                    slots[i].n_tokens = m;
                    slots[i].pos0 = 5000 + i * 37;
                    slots[i].pfx_len = 0;
                    slots[i].sfx_k = pools[i]->dev_k();
                    slots[i].sfx_ks = pools[i]->dev_ks();
                    slots[i].sfx_v = pools[i]->dev_v();
                    slots[i].sfx_vs = pools[i]->dev_vs();
                }
                auto h_q = rand_vec(size_t(total_rows) * size_t(n_head * kHd), rng);
                Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
                const double ms = bench_ms(s, 5, 25, [&] {
                    if (!p::metal_muse_batch_attend_only(d_q.as<float>(), d_out.as<float>(), slots.data(), C,
                                                         total_rows, fmt, n_head, n_kv, kHd, scale, 4096, ring, s)) {
                        throw std::runtime_error("bench swa attend returned false");
                    }
                });
                swa_1l_ms[fi][ci][mi] = ms;
                std::printf("  SWA   %-5s C=%2d m=%d (R=%2d): 1L=%6.3f ms | 39L=%6.2f ms\n",
                            fmt_name(fmt), C, m, total_rows, ms, ms * 39.0);
            }
        }
    }

    std::printf("\n--- 3) 13L Global 2-Segment CoW Cascade + Projected 52L Total vs Day-0 ---\n");
    struct Scenario {
        const char* label;
        int C;
        int c_idx;
        int pfx_len;
        int sfx_len;
        double day0_ms;
    };
    const Scenario scenarios[] = {
        {"C=8  32K",  8, 0, 32768, 128, 28.1},
        {"C=16 16K", 16, 1, 16384, 128, 47.8},
        {"C=16 64K", 16, 1, 65536, 128, 60.0},
    };
    for (int fi = 0; fi < 3; ++fi) {
        const p::MuseKvFmt fmt = all_fmts[fi];
        const int swa_fi = (fmt == p::MuseKvFmt::Fp16) ? 1 : 0;  // nvfp4 uses q8_0 on SWA layers
        for (const Scenario& sc : scenarios) {
            KvPool pfx(fmt, sc.pfx_len, n_kv);
            pfx.fill_random(rng, 0.4f);
            std::vector<std::unique_ptr<KvPool>> sfx;
            for (int i = 0; i < sc.C; ++i) {
                sfx.push_back(std::make_unique<KvPool>(fmt, sc.sfx_len + 16, n_kv));
                sfx[i]->fill_random(rng, 0.4f);
            }
            for (int mi = 0; mi < 2; ++mi) {
                const int m = (mi == 0) ? 1 : 4;
                const int total_rows = sc.C * m;
                std::vector<p::MuseSlotKvDesc> slots(sc.C);
                for (int i = 0; i < sc.C; ++i) {
                    slots[i].seq_id = i;
                    slots[i].row_off = i * m;
                    slots[i].n_tokens = m;
                    slots[i].pos0 = int64_t(sc.pfx_len + sc.sfx_len - m);
                    slots[i].pfx_len = sc.pfx_len;
                    slots[i].pfx_k = pfx.dev_k(); slots[i].pfx_ks = pfx.dev_ks();
                    slots[i].pfx_v = pfx.dev_v(); slots[i].pfx_vs = pfx.dev_vs();
                    slots[i].sfx_k = sfx[i]->dev_k(); slots[i].sfx_ks = sfx[i]->dev_ks();
                    slots[i].sfx_v = sfx[i]->dev_v(); slots[i].sfx_vs = sfx[i]->dev_vs();
                }
                auto h_q = rand_vec(size_t(total_rows) * size_t(n_head * kHd), rng);
                Buffer d_q(h_q), d_out(h_q.size() * sizeof(float));
                const double g_1l = bench_ms(s, 5, 25, [&] {
                    if (!p::metal_muse_batch_attend_only(d_q.as<float>(), d_out.as<float>(), slots.data(), sc.C,
                                                         total_rows, fmt, n_head, n_kv, kHd, scale, 0, 0, s)) {
                        throw std::runtime_error("bench cow attend returned false");
                    }
                });
                const double g_13l = g_1l * 13.0;
                const double swa_39l = swa_1l_ms[swa_fi][sc.c_idx][mi] * 39.0;
                const double st_52l = store_1l_ms[fi][sc.c_idx][mi] * 13.0 +
                                      store_1l_ms[swa_fi][sc.c_idx][mi] * 39.0;
                const double tot_52l = g_13l + swa_39l + st_52l;
                std::printf("  %-5s %s m=%d | 13L Global=%5.2f ms | 39L SWA=%5.2f ms | 52L Store=%4.2f ms "
                            "| 52L Total=%5.2f ms (vs Day-0 %.1f ms -> %.2fx)\n",
                            fmt_name(fmt), sc.label, m, g_13l, swa_39l, st_52l, tot_52l,
                            sc.day0_ms, sc.day0_ms / std::max(tot_52l, 1e-6));
            }
        }
    }
    return 0;
}

int run_swa_wrap_bench(g::Stream s, std::mt19937& rng) {
    struct RestoreGuard {
        g::Stream st;
        ~RestoreGuard() {
            p::metal_flash_kv16_release_stream(st);
            p::metal_flash128_gqa_dkv_set_override(-1);
        }
    } guard{s};

    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int window = 2048;
    constexpr int ring = 6144;
    constexpr int kMaxRows = 4096;
    const float scale = 1.0f / std::sqrt(float(kHd));
    const auto& topo = md::hw_topo();

    std::printf("\n=== Wrapped-Ring SWA Q8_0 Flash-128 DKV Microbench (39L x 6 chunks) ===\n");
    std::printf("Host: %s (%d cores, H=%d, Hkv=%d, D=%d, window=%d, ring=%d)\n",
                topo.device_name.c_str(), topo.gpu_cores, n_head, n_kv, kHd, window, ring);

    KvPool pool(p::MuseKvFmt::Q8_0, ring, n_kv);
    pool.fill_random(rng, 0.35f);
    const p::Kvq8 kq{static_cast<const int8_t*>(pool.dev_k()),
                     static_cast<const uint16_t*>(pool.dev_ks())};
    const p::Kvq8 vq{static_cast<const int8_t*>(pool.dev_v()),
                     static_cast<const uint16_t*>(pool.dev_vs())};

    auto h_q = rand_vec(size_t(kMaxRows) * size_t(n_head) * size_t(kHd), rng, -0.5f, 0.5f);
    Buffer d_q(h_q);
    Buffer d_out_off(h_q.size() * sizeof(float));
    Buffer d_out_on(h_q.size() * sizeof(float));

    struct BenchChunk {
        int pos;
        int rows;
    };
    const BenchChunk chunks[] = {
        { 4096, 4096},
        { 8192, 4096},
        {12288, 4096},
        {16384, 4096},
        {20479, 4096},
        {24576, 1834},
    };

    double sum_off_1l = 0.0;
    double sum_on_1l = 0.0;
    int bad = 0;

    std::printf("  %-6s %-5s %-6s %-5s %-5s | %8s %8s %7s | %9s | %s\n",
                "pos", "rows", "first", "slot", "k_len",
                "OFF(ms)", "ON(ms)", "speedup", "39L_save", "parity");
    for (const BenchChunk& ch : chunks) {
        const int64_t first_kv = (ch.pos > window - 1) ? (int64_t(ch.pos) - int64_t(window) + 1) : 0;
        const int start_slot = int(uint64_t(first_kv) % uint64_t(ring));
        const int64_t k_len = (int64_t(ch.pos) - first_kv) + int64_t(ch.rows);
        const size_t el = size_t(ch.rows) * size_t(n_head) * size_t(kHd);

        // Quick parity + path verification before timing each chunk.
        p::metal_flash_kv16_release_stream(s);
        p::metal_flash128_gqa_dkv_set_override(0);
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        int64_t(ch.pos), ch.rows, nullptr, 0, nullptr, d_out_off.as<float>(),
                        kHd, n_head, n_kv, scale, s, window, ring, false, kq, vq);
        ck(g::stream_synchronize(s));
        const size_t kv16_off = p::metal_flash_kv16_allocated_bytes();

        p::metal_flash128_gqa_dkv_set_override(1);
        p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                        int64_t(ch.pos), ch.rows, nullptr, 0, nullptr, d_out_on.as<float>(),
                        kHd, n_head, n_kv, scale, s, window, ring, false, kq, vq);
        ck(g::stream_synchronize(s));
        const size_t kv16_on = p::metal_flash_kv16_allocated_bytes();

        const Metrics met = eval_metrics(d_out_on.read<float>(el), d_out_off.read<float>(el));
        const bool par_ok = (kv16_off == 0 && kv16_on > 0 &&
                             met.nonfinite == 0 && met.max_abs <= 3.5e-3 && met.cos_sim >= 0.99999);
        if (!par_ok) ++bad;

        p::metal_flash128_gqa_dkv_set_override(0);
        const double off_ms = bench_ms(s, 3, 10, [&] {
            p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                            int64_t(ch.pos), ch.rows, nullptr, 0, nullptr, d_out_off.as<float>(),
                            kHd, n_head, n_kv, scale, s, window, ring, false, kq, vq);
        });

        p::metal_flash128_gqa_dkv_set_override(1);
        const double on_ms = bench_ms(s, 3, 10, [&] {
            p::attend_batch(nullptr, d_q.as<float>(), nullptr, nullptr,
                            int64_t(ch.pos), ch.rows, nullptr, 0, nullptr, d_out_on.as<float>(),
                            kHd, n_head, n_kv, scale, s, window, ring, false, kq, vq);
        });

        const double spd = off_ms / std::max(on_ms, 1e-6);
        const double save_39l = (off_ms - on_ms) * 39.0;
        sum_off_1l += off_ms;
        sum_on_1l += on_ms;

        std::printf("  %-6d %-5d %-6lld %-5d %-5lld | %8.3f %8.3f %6.2fx | %6.1f ms | %s(max=%.2e)\n",
                    ch.pos, ch.rows, (long long) first_kv, start_slot, (long long) k_len,
                    off_ms, on_ms, spd, save_39l, par_ok ? "OK" : "FAIL", met.max_abs);
    }

    const double tot_off_39l = sum_off_1l * 39.0;
    const double tot_on_39l = sum_on_1l * 39.0;
    const double tot_save_39l = tot_off_39l - tot_on_39l;
    const double tot_spd = tot_off_39l / std::max(tot_on_39l, 1e-6);
    const bool gate0_pass = (tot_spd >= 1.50 && tot_save_39l >= 900.0);

    std::printf("-------------------------------------------------------------------------------------\n");
    std::printf("  1L  6-chunk sum : OFF=%7.3f ms | ON=%7.3f ms | speedup=%.2fx | saved=%7.3f ms\n",
                sum_off_1l, sum_on_1l, tot_spd, sum_off_1l - sum_on_1l);
    std::printf("  39L 6-chunk (234 dispatches) projected: OFF=%7.1f ms | ON=%7.1f ms | speedup=%.2fx | saved=%7.1f ms\n",
                tot_off_39l, tot_on_39l, tot_spd, tot_save_39l);
    std::printf("  Gate 0 threshold (>= 1.50x AND >= 900 ms saved): %s\n",
                gate0_pass ? "PASS" : "KILL");
    return bad;
}

// =================================================================================================
// Proposal 2 (Muse Q8_0 Attention V4_regsm) Standalone Gate 0 Parity + Cold-Pool A/B Microbenchmark
// =================================================================================================

struct V4SoloPackQArgs {
    const void* q_in; void* q_out;
    int32_t rows, n_head, n_kv, padded_m;
    float scale; int32_t pad;
};
static_assert(sizeof(V4SoloPackQArgs) == 40);

struct V4SoloArgs {
    const void* q; const void* kc; const void* ks; const void* vc; const void* vs;
    const void* at; void* out; void* po; void* pm; void* pl; const void* d_tree16;
    int64_t pos0; int32_t rows, n_head, n_kv, window, ring, n_splits;
    float scale; int32_t q_stride_m;
};
static_assert(sizeof(V4SoloArgs) == 128);

struct V4SoloJoinArgs {
    const void* po; const void* pm; const void* pl; void* out;
    int32_t rows, n_head, n_splits, pad;
};
static_assert(sizeof(V4SoloJoinArgs) == 48);

struct V4CowPackQArgs {
    const void* q_in; void* q_out;
    int32_t group_src_rows[256];
    int32_t group_rows, n_head, n_kv, padded_m;
    float scale; int32_t pad;
};
static_assert(sizeof(V4CowPackQArgs) == 1064);

struct V4CowPfxArgs {
    const void* q; const void* pk; const void* pks; const void* pv; const void* pvs;
    void* po; void* pm; void* pl;
    int32_t group_src_rows[256];
    int32_t group_part_rows[256];
    int32_t group_rows, pfx_len, n_head, n_kv, n_splits, part_stride, q_stride_m;
    float scale;
};
static_assert(sizeof(V4CowPfxArgs) == 2144);

struct V4BatchPackQArgs {
    const void* q_in; void* q_out;
    int32_t slot_src_row[64];
    int32_t slot_n_tokens[64];
    int32_t n_slots, n_head, n_kv, q_stride_m;
    float scale; int32_t pad0;
};
static_assert(sizeof(V4BatchPackQArgs) == 552);

struct V4BatchAttnArgs {
    const void* q; const void* q_pack;
    void* out; void* po; void* pm; void* pl;
    const void* k_ptr[64]; const void* ks_ptr[64];
    const void* v_ptr[64]; const void* vs_ptr[64];
    int32_t slot_src_row[64];
    int32_t slot_part_row[64];
    int32_t slot_n_tokens[64];
    int32_t slot_pos0[64];
    int32_t slot_pfx_len[64];
    int32_t slot_split_off[64];
    int32_t n_slots, n_head, n_kv, window, ring, n_splits, part_stride, q_stride_m;
    float scale; int32_t pad0;
};
static_assert(sizeof(V4BatchAttnArgs) == 3672);

struct V4BatchJoinArgs {
    const void* po; const void* pm; const void* pl; void* out;
    int32_t row_out_idx[256];
    int32_t row_n_splits[256];
    int32_t chunk_rows, n_head, part_stride, pad;
};
static_assert(sizeof(V4BatchJoinArgs) == 2096);

struct V4Gate0Pipes {
    MTL::ComputePipelineState* probe          = nullptr;
    MTL::ComputePipelineState* v4_cow         = nullptr;
    MTL::ComputePipelineState* v4_batch       = nullptr;
    MTL::ComputePipelineState* v4_solo_devq   = nullptr;
    MTL::ComputePipelineState* v3_cow         = nullptr;
    MTL::ComputePipelineState* base_batch     = nullptr;
    MTL::ComputePipelineState* v3_solo        = nullptr;
    MTL::ComputePipelineState* base_solo_tgq  = nullptr;
    MTL::ComputePipelineState* solo_pack      = nullptr;
    MTL::ComputePipelineState* solo_join      = nullptr;
    MTL::ComputePipelineState* cow_pack       = nullptr;
    MTL::ComputePipelineState* batch_pack     = nullptr;
    MTL::ComputePipelineState* batch_join     = nullptr;
    bool ok = false;
};

V4Gate0Pipes load_v4_gate0_pipes(int& bad) {
    V4Gate0Pipes out{};
    auto get = [&](const char* lib, const char* src, const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
        std::string err;
        auto* ps = md::pipeline(lib, src, fn, err, /*fast_math=*/false);
        if (!ps || g::metal::max_threads(ps) < min_th) {
            std::printf("FAIL V4 compile %s (fast_math=false): %s (max_th=%u)\n",
                        fn, err.c_str(), ps ? g::metal::max_threads(ps) : 0u);
            ++bad;
            return nullptr;
        }
        return ps;
    };
    out.probe         = get(md::kMuseAttnQ8V4LibName, md::kMuseAttnQ8V4MslSource, "muse_attn_q8_v4_layout_probe",             128u);
    out.v4_cow        = get(md::kMuseAttnQ8V4LibName, md::kMuseAttnQ8V4MslSource, "muse_cow_pfx_q8_v4_regsm_devq",            128u);
    out.v4_batch      = get(md::kMuseAttnQ8V4LibName, md::kMuseAttnQ8V4MslSource, "muse_batch_attn_q8_v4_regsm_devq",         128u);
    out.v4_solo_devq  = get(md::kMuseAttnQ8V4LibName, md::kMuseAttnQ8V4MslSource, "poly_attention_128_q8_v4_regsm_devq",      128u);
    out.v3_cow        = get(md::kMuseAttnQ8V3LibName, md::kMuseAttnQ8V3MslSource, "muse_cow_pfx_q8_q64_k32_16k_devq",         128u);
    out.base_batch    = get(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_batch_attn_q8_q32_k64_devq",        128u);
    out.v3_solo       = get(md::kMuseAttnQ8V3LibName, md::kMuseAttnQ8V3MslSource, "poly_attention_128_q8_mpp_q64_k32_16k_devq", 128u);
    out.base_solo_tgq = get(md::kAttnQ8MppLibName,    md::kAttnQ8MppMslSource,    "poly_attention_128_q8_mpp_q32_k32",        128u);
    out.solo_pack     = get(md::kAttnQ8MppLibName,    md::kAttnQ8MppMslSource,    "poly_attention_128_q8_mpp_pack_q",         128u);
    out.solo_join     = get(md::kAttnQ8MppLibName,    md::kAttnQ8MppMslSource,    "poly_attention_128_q8_mpp_join",            32u);
    out.cow_pack      = get(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_cow_pack_q",                        128u);
    out.batch_pack    = get(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_batch_pack_q_slots",                128u);
    out.batch_join    = get(md::kMuseAttnBatchLibName, md::kMuseAttnBatchMslSource, "muse_batch_attn_join",                    32u);

    out.ok = out.probe && out.v4_cow && out.v4_batch && out.v4_solo_devq &&
             out.v3_cow && out.base_batch && out.v3_solo && out.base_solo_tgq &&
             out.solo_pack && out.solo_join && out.cow_pack && out.batch_pack && out.batch_join;
    return out;
}

bool run_v4_layout_probe_direct(MTL::ComputePipelineState* probe_pso, uint32_t threads) {
    if (!probe_pso) return false;
    MTL::Device* dev = g::metal::device();
    if (!dev) return false;
    bool ok = false;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::Buffer* buf = dev->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
    MTL::CommandQueue* queue = dev->newCommandQueue();
    if (buf && queue) {
        *static_cast<uint32_t*>(buf->contents()) = 0xDEADBEEFu;
        MTL::CommandBuffer* cb = queue->commandBuffer();
        if (cb) {
            MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
            if (enc) {
                enc->setComputePipelineState(probe_pso);
                enc->setBuffer(buf, 0, 0);
                enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(threads, 1, 1));
                enc->endEncoding();
                cb->commit();
                cb->waitUntilCompleted();
                const uint32_t flag = *static_cast<const uint32_t*>(buf->contents());
                ok = (cb->status() == MTL::CommandBufferStatusCompleted && flag == 1u);
            }
        }
    }
    if (queue) queue->release();
    if (buf) buf->release();
    if (pool) pool->release();
    return ok;
}

void cpu_ref_attend_tree16(const std::vector<float>& q_all,
                           const KvPool& kv,
                           int64_t pos0, int rows,
                           const p::PolyTreeSpec16& ts,
                           int n_head, int n_kv, float scale,
                           int window, int ring,
                           std::vector<float>& out_all) {
    const int gqa = n_head / n_kv;
    double kv_k[kHd], kv_v[kHd];
    for (int r = 0; r < rows; ++r) {
        const int64_t q_depth = int64_t(ts.depth[r]);
        const uint16_t q_tmask = ts.mask[r];
        const int64_t lo = (window > 0) ? std::max<int64_t>(0, pos0 + q_depth - int64_t(window) + 1) : 0;
        const int64_t hi = pos0 + int64_t(r);
        std::vector<int64_t> valid_keys;
        valid_keys.reserve(static_cast<size_t>(std::max<int64_t>(0, hi - lo + 1)));
        for (int64_t k = lo; k <= hi; ++k) {
            bool ok = true;
            if (k >= pos0) {
                const uint32_t k_idx = uint32_t(k - pos0);
                ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                     (window <= 0 || (pos0 + int64_t(ts.depth[k_idx]) >= lo));
            }
            if (ok) valid_keys.push_back(k);
        }
        std::vector<double> scores(valid_keys.size());
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / gqa;
            const float* qp = q_all.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            double mx = -std::numeric_limits<double>::infinity();
            for (size_t idx = 0; idx < valid_keys.size(); ++idx) {
                const int64_t k = valid_keys[idx];
                const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k);
                kv.dequant_head(phys, kvh, false, kv_k);
                double dot = 0.0;
                for (int d = 0; d < kHd; ++d) dot += double(qp[d]) * kv_k[d];
                const double sc = dot * double(scale);
                scores[idx] = sc;
                mx = std::max(mx, sc);
            }
            double denom = 0.0;
            double acc[kHd]{};
            for (size_t idx = 0; idx < valid_keys.size(); ++idx) {
                const int64_t k = valid_keys[idx];
                const double w = std::exp(scores[idx] - mx);
                denom += w;
                const int phys = (ring > 0) ? int(k % int64_t(ring)) : int(k);
                kv.dequant_head(phys, kvh, true, kv_v);
                for (int d = 0; d < kHd; ++d) acc[d] += w * kv_v[d];
            }
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            float* op = out_all.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
            for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
        }
    }
}

void v4_dispatch_cow(g::Stream s, const V4Gate0Pipes& pipes, MTL::ComputePipelineState* attn_pipe,
                     const Buffer& d_q, Buffer& d_qpack, Buffer& d_part, Buffer& d_out,
                     const KvPool& pfx, int group_rows, int pfx_len, int n_head, int n_kv,
                     int n_splits, float scale, bool reverse_part_map, bool do_pack, bool do_join) {
    const int gqa = n_head / n_kv;
    const int m_tot = group_rows * gqa;
    const int padded_m = ((m_tot + 63) / 64) * 64;
    const int q_tiles = padded_m / 64;

    if (do_pack) {
        V4CowPackQArgs pa{};
        pa.q_in = d_q.ptr;
        pa.q_out = d_qpack.ptr;
        for (int r = 0; r < group_rows; ++r) pa.group_src_rows[r] = r;
        pa.group_rows = group_rows;
        pa.n_head = n_head;
        pa.n_kv = n_kv;
        pa.padded_m = padded_m;
        pa.scale = scale;
        const void* rp[2] = {d_q.ptr, d_qpack.ptr};
        const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
        const uint32_t ptgs = uint32_t((size_t(n_kv) * size_t(padded_m) + 3u) / 4u);
        ck(g::metal::dispatch(s, pipes.cow_pack, &pa, sizeof(pa), {ptgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                              {rp, 2, true, nullptr, mp, nullptr}));
    }

    const size_t n_slots = size_t(group_rows) * size_t(n_head) * size_t(n_splits);
    const size_t pm_off = (n_slots * 128u * sizeof(float) + 255u) & ~size_t(255u);
    const size_t pl_off = (pm_off + n_slots * sizeof(float) + 255u) & ~size_t(255u);
    auto* pb = static_cast<uint8_t*>(d_part.ptr);

    V4CowPfxArgs ca{};
    ca.q = d_qpack.ptr;
    ca.pk = pfx.dev_k();
    ca.pks = pfx.dev_ks();
    ca.pv = pfx.dev_v();
    ca.pvs = pfx.dev_vs();
    ca.po = pb;
    ca.pm = pb + pm_off;
    ca.pl = pb + pl_off;
    for (int r = 0; r < group_rows; ++r) {
        ca.group_src_rows[r] = r;
        ca.group_part_rows[r] = reverse_part_map ? ((group_rows - 1) - r) : r;
    }
    ca.group_rows = group_rows;
    ca.pfx_len = pfx_len;
    ca.n_head = n_head;
    ca.n_kv = n_kv;
    ca.n_splits = n_splits;
    ca.part_stride = n_splits;
    ca.q_stride_m = padded_m;
    ca.scale = scale;

    const void* ra[6] = {ca.q, ca.pk, ca.pks, ca.pv, ca.pvs, d_part.ptr};
    const g::metal::Access ma[6] = {
        g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
        g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
    ck(g::metal::dispatch(s, attn_pipe, &ca, sizeof(ca),
                          {uint32_t(q_tiles), uint32_t(n_splits), uint32_t(n_kv)},
                          {128u, 1u, 1u}, 0, {ra, 6, true, nullptr, ma, nullptr}));

    if (do_join) {
        V4BatchJoinArgs ja{};
        ja.po = ca.po;
        ja.pm = ca.pm;
        ja.pl = ca.pl;
        ja.out = d_out.ptr;
        for (int r = 0; r < group_rows; ++r) {
            ja.row_out_idx[r] = reverse_part_map ? ((group_rows - 1) - r) : r;
            ja.row_n_splits[r] = n_splits;
        }
        ja.chunk_rows = group_rows;
        ja.n_head = n_head;
        ja.part_stride = n_splits;
        const void* rj[2] = {d_part.ptr, d_out.ptr};
        const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
        ck(g::metal::dispatch(s, pipes.batch_join, &ja, sizeof(ja),
                              {uint32_t(n_head), uint32_t(group_rows), 1u}, {32u, 1u, 1u}, 0,
                              {rj, 2, true, nullptr, mj, nullptr}));
    }
}

void v4_dispatch_batch(g::Stream s, const V4Gate0Pipes& pipes, MTL::ComputePipelineState* attn_pipe,
                       int q_tile, const Buffer& d_q, Buffer& d_qpack, Buffer& d_part, Buffer& d_out,
                       const std::vector<p::MuseSlotKvDesc>& slots, int total_rows,
                       int n_head, int n_kv, int window, int ring, int n_splits,
                       int split_off, int part_stride, float scale, bool do_pack, bool do_join) {
    const int n_slots = int(slots.size());
    const int gqa = n_head / n_kv;
    int max_m_tot = 0;
    for (int i = 0; i < n_slots; ++i) max_m_tot = std::max(max_m_tot, slots[i].n_tokens * gqa);
    // Align q_stride_m to 64 so both Q_TILE=32 and Q_TILE=64 devq kernels share exact packed layout.
    const int q_stride_m = ((max_m_tot + 63) / 64) * 64;
    const int q_tiles_max = (max_m_tot + q_tile - 1) / q_tile;

    if (do_pack) {
        V4BatchPackQArgs pa{};
        pa.q_in = d_q.ptr;
        pa.q_out = d_qpack.ptr;
        for (int i = 0; i < n_slots; ++i) {
            pa.slot_src_row[i] = slots[i].row_off;
            pa.slot_n_tokens[i] = slots[i].n_tokens;
        }
        pa.n_slots = n_slots;
        pa.n_head = n_head;
        pa.n_kv = n_kv;
        pa.q_stride_m = q_stride_m;
        pa.scale = scale;
        const void* rp[2] = {d_q.ptr, d_qpack.ptr};
        const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
        const uint32_t pack_tgs = uint32_t((size_t(n_slots) * size_t(n_kv) * size_t(q_stride_m) + 3u) / 4u);
        ck(g::metal::dispatch(s, pipes.batch_pack, &pa, sizeof(pa), {pack_tgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                              {rp, 2, true, nullptr, mp, nullptr}));
    }

    const bool use_part = (part_stride > 0);
    const size_t n_entries = size_t(total_rows) * size_t(n_head) * size_t(std::max(part_stride, 1));
    const size_t pm_off = (n_entries * 128u * sizeof(float) + 255u) & ~size_t(255u);
    const size_t pl_off = (pm_off + n_entries * sizeof(float) + 255u) & ~size_t(255u);
    auto* pb = static_cast<uint8_t*>(d_part.ptr);

    V4BatchAttnArgs ba{};
    ba.q = nullptr;
    ba.q_pack = d_qpack.ptr;
    ba.out = d_out.ptr;
    ba.po = use_part ? pb : nullptr;
    ba.pm = use_part ? (pb + pm_off) : nullptr;
    ba.pl = use_part ? (pb + pl_off) : nullptr;
    ba.n_slots = n_slots;
    ba.n_head = n_head;
    ba.n_kv = n_kv;
    ba.window = window;
    ba.ring = ring;
    ba.n_splits = n_splits;
    ba.part_stride = part_stride;
    ba.q_stride_m = q_stride_m;
    ba.scale = scale;

    const void* refs[2 + 4 * 64];
    g::metal::Access modes[2 + 4 * 64];
    size_t nr = 0;
    refs[nr] = d_qpack.ptr; modes[nr] = g::metal::Access::R; ++nr;
    refs[nr] = use_part ? d_part.ptr : d_out.ptr; modes[nr] = g::metal::Access::W; ++nr;

    int cur_part = 0;
    for (int i = 0; i < n_slots; ++i) {
        ba.k_ptr[i]  = slots[i].sfx_k;
        ba.ks_ptr[i] = slots[i].sfx_ks;
        ba.v_ptr[i]  = slots[i].sfx_v;
        ba.vs_ptr[i] = slots[i].sfx_vs;
        ba.slot_src_row[i]   = slots[i].row_off;
        ba.slot_part_row[i]  = cur_part;
        ba.slot_n_tokens[i]  = slots[i].n_tokens;
        ba.slot_pos0[i]      = int32_t(slots[i].pos0);
        ba.slot_pfx_len[i]   = int32_t(slots[i].pfx_len);
        ba.slot_split_off[i] = split_off;
        cur_part += slots[i].n_tokens;

        refs[nr] = slots[i].sfx_k;  modes[nr] = g::metal::Access::R; ++nr;
        refs[nr] = slots[i].sfx_ks; modes[nr] = g::metal::Access::R; ++nr;
        refs[nr] = slots[i].sfx_v;  modes[nr] = g::metal::Access::R; ++nr;
        refs[nr] = slots[i].sfx_vs; modes[nr] = g::metal::Access::R; ++nr;
    }

    ck(g::metal::dispatch(s, attn_pipe, &ba, sizeof(ba),
                          {uint32_t(q_tiles_max), uint32_t(n_splits), uint32_t(n_slots * n_kv)},
                          {128u, 1u, 1u}, 0, {refs, nr, true, nullptr, modes, nullptr}));

    if (use_part && do_join) {
        V4BatchJoinArgs ja{};
        ja.po = ba.po;
        ja.pm = ba.pm;
        ja.pl = ba.pl;
        ja.out = d_out.ptr;
        int cur = 0;
        for (int i = 0; i < n_slots; ++i) {
            for (int t = 0; t < slots[i].n_tokens; ++t) {
                ja.row_out_idx[cur] = slots[i].row_off + t;
                ja.row_n_splits[cur] = split_off + n_splits;
                ++cur;
            }
        }
        ja.chunk_rows = total_rows;
        ja.n_head = n_head;
        ja.part_stride = part_stride;
        const void* rj[2] = {d_part.ptr, d_out.ptr};
        const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
        ck(g::metal::dispatch(s, pipes.batch_join, &ja, sizeof(ja),
                              {uint32_t(n_head), uint32_t(total_rows), 1u}, {32u, 1u, 1u}, 0,
                              {rj, 2, true, nullptr, mj, nullptr}));
    }
}

void v4_dispatch_solo(g::Stream s, const V4Gate0Pipes& pipes, MTL::ComputePipelineState* attn_pipe,
                      bool is_devq, int q_tile, uint32_t n_threads,
                      const Buffer& d_q, Buffer& d_qpack, Buffer& d_part, Buffer& d_out,
                      const KvPool& kv, int64_t pos0, int rows, int n_head, int n_kv,
                      int window, int ring, int n_splits, float scale,
                      const void* d_at, const void* d_tree16, bool do_pack, bool do_join) {
    const int gqa = n_head / n_kv;
    const int m_tot = rows * gqa;
    const int padded_m = ((m_tot + q_tile - 1) / q_tile) * q_tile;
    const int q_tiles = padded_m / q_tile;

    if (is_devq && do_pack) {
        V4SoloPackQArgs pa{d_q.ptr, d_qpack.ptr, rows, n_head, n_kv, padded_m, scale, 0};
        const void* rp[2] = {d_q.ptr, d_qpack.ptr};
        const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
        const uint32_t ptgs = uint32_t((size_t(n_kv) * size_t(padded_m) + 3u) / 4u);
        ck(g::metal::dispatch(s, pipes.solo_pack, &pa, sizeof(pa), {ptgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                              {rp, 2, true, nullptr, mp, nullptr}));
    }

    const size_t n_slots = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t pm_off = (n_slots * 128u * sizeof(float) + 255u) & ~size_t(255u);
    const size_t pl_off = (pm_off + n_slots * sizeof(float) + 255u) & ~size_t(255u);
    auto* pb = static_cast<uint8_t*>(d_part.ptr);

    V4SoloArgs aa{};
    aa.q = is_devq ? d_qpack.ptr : d_q.ptr;
    aa.kc = kv.dev_k();
    aa.ks = kv.dev_ks();
    aa.vc = kv.dev_v();
    aa.vs = kv.dev_vs();
    aa.at = d_at;
    aa.out = d_out.ptr;
    aa.po = (n_splits > 1) ? pb : nullptr;
    aa.pm = (n_splits > 1) ? (pb + pm_off) : nullptr;
    aa.pl = (n_splits > 1) ? (pb + pl_off) : nullptr;
    aa.d_tree16 = d_tree16;
    aa.pos0 = d_at ? 0 : pos0;
    aa.rows = rows;
    aa.n_head = n_head;
    aa.n_kv = n_kv;
    aa.window = window;
    aa.ring = ring;
    aa.n_splits = n_splits;
    aa.scale = scale;
    aa.q_stride_m = is_devq ? padded_m : 0;

    const void* ra[8];
    g::metal::Access ma[8];
    size_t nr = 0;
    ra[nr] = aa.q;  ma[nr] = g::metal::Access::R; ++nr;
    ra[nr] = aa.kc; ma[nr] = g::metal::Access::R; ++nr;
    ra[nr] = aa.ks; ma[nr] = g::metal::Access::R; ++nr;
    ra[nr] = aa.vc; ma[nr] = g::metal::Access::R; ++nr;
    ra[nr] = aa.vs; ma[nr] = g::metal::Access::R; ++nr;
    if (d_at)     { ra[nr] = d_at;     ma[nr] = g::metal::Access::R; ++nr; }
    if (d_tree16) { ra[nr] = d_tree16; ma[nr] = g::metal::Access::R; ++nr; }
    ra[nr] = (n_splits > 1) ? d_part.ptr : d_out.ptr; ma[nr] = g::metal::Access::W; ++nr;

    ck(g::metal::dispatch(s, attn_pipe, &aa, sizeof(aa),
                          {uint32_t(q_tiles), uint32_t(n_splits), uint32_t(n_kv)},
                          {n_threads, 1u, 1u}, 0, {ra, nr, true, nullptr, ma, nullptr}));

    if (n_splits > 1 && do_join) {
        V4SoloJoinArgs ja{aa.po, aa.pm, aa.pl, d_out.ptr, rows, n_head, n_splits, 0};
        const void* rj[2] = {d_part.ptr, d_out.ptr};
        const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
        ck(g::metal::dispatch(s, pipes.solo_join, &ja, sizeof(ja),
                              {uint32_t(n_head), uint32_t(rows), 1u}, {32u, 1u, 1u}, 0,
                              {rj, 2, true, nullptr, mj, nullptr}));
    }
}

void fill_fast_q8_template(KvPool& pool, uint64_t seed) {
    auto sm64 = [](uint64_t& st) -> uint64_t {
        uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    uint64_t st = seed;
    auto fill_codes = [&](std::vector<int8_t>& dst) {
        size_t i = 0;
        for (; i + 8 <= dst.size(); i += 8) {
            const uint64_t w = sm64(st);
            for (int b = 0; b < 8; ++b) {
                int v = int(int8_t((w >> (b * 8)) & 0xFFu));
                if (v == -128) v = -127;
                dst[i + size_t(b)] = int8_t(v);
            }
        }
        for (; i < dst.size(); ++i) {
            int v = int(int8_t(sm64(st) & 0xFFu));
            if (v == -128) v = -127;
            dst[i] = int8_t(v);
        }
    };
    fill_codes(pool.h_kc);
    fill_codes(pool.h_vc);
    std::array<uint16_t, 64> klut{}, vlut{};
    for (int i = 0; i < 64; ++i) {
        const float f = float(i) / 63.0f;
        klut[size_t(i)] = ggml_fp32_to_fp16(0.0030f + 0.0040f * f);
        vlut[size_t(i)] = ggml_fp32_to_fp16(0.0025f + 0.0035f * f);
    }
    for (size_t i = 0; i < pool.h_ks.size(); ++i) {
        const uint64_t w = sm64(st);
        pool.h_ks[i] = klut[size_t(w & 63ULL)];
        pool.h_vs[i] = vlut[size_t((w >> 6) & 63ULL)];
    }
    pool.upload();
}

void clone_q8_pool_to(const KvPool& src, KvPool& dst) {
    dst.d_k->put(src.h_kc.data(), src.h_kc.size());
    dst.d_v->put(src.h_vc.data(), src.h_vc.size());
    dst.d_ks->put(src.h_ks.data(), src.h_ks.size() * sizeof(uint16_t));
    dst.d_vs->put(src.h_vs.data(), src.h_vs.size() * sizeof(uint16_t));
}

int test_q8_v4_regsm_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const V4Gate0Pipes pipes = load_v4_gate0_pipes(bad);
    if (!pipes.ok) return bad;

    // 1. Runtime 1-TG layout probe (128 thr = 4 SGs and 32 thr = 1 SG).
    {
        const bool ok128 = run_v4_layout_probe_direct(pipes.probe, 128u);
        const bool ok32  = run_v4_layout_probe_direct(pipes.probe, 32u);
        const bool pass  = ok128 && ok32;
        std::printf("%s V4 layout_probe: thr128=%d thr32=%d\n", pass ? "PASS" : "FAIL", int(ok128), int(ok32));
        if (!pass) return bad + 1;
    }

    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    const float scale = 1.0f / std::sqrt(float(kHd));
    Buffer d_qpack(size_t(4) << 20);
    Buffer d_part(size_t(24) << 20);

    auto check_v4 = [&](const char* label, const std::vector<float>& got,
                        const std::vector<float>& ref_cpu, const std::vector<float>& ref_gpu,
                        const char* gpu_tag) {
        const Metrics mc = eval_metrics(got, ref_cpu);
        const Metrics mg = eval_metrics(got, ref_gpu);
        const bool pass = (mc.nonfinite == 0 && mc.cos_sim >= 0.999999 && mc.max_abs <= 5e-4 &&
                           mg.nonfinite == 0 && mg.cos_sim >= 0.999999 && mg.max_abs <= 5e-4);
        std::printf("%s V4 %-42s vs CPU(cos=%.7f max=%.2e) vs %s(cos=%.7f max=%.2e) nf=%d\n",
                    pass ? "PASS" : "FAIL", label,
                    mc.cos_sim, mc.max_abs, gpu_tag, mg.cos_sim, mg.max_abs, mc.nonfinite);
        if (!pass) ++bad;
    };

    // 2. muse_cow_pfx_q8_v4_regsm_devq (64x32) vs CPU FP64 & V3
    {
        for (int pfx_len : {17, 64, 513, 4096}) {
            KvPool pfx(p::MuseKvFmt::Q8_0, pfx_len, n_kv);
            pfx.fill_random(rng, 0.45f);
            for (int gr : {1, 4, 16, 32}) {
                const auto h_q = rand_vec(size_t(gr) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
                Buffer d_q(h_q), d_out_v4(h_q.size() * sizeof(float)), d_out_v3(h_q.size() * sizeof(float));

                std::vector<float> ref_cpu(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = gr; sl.pos0 = pfx_len - gr; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &pfx, sl, n_head, n_kv, scale, 0, 0, ref_cpu, /*whole=*/true);

                for (int ns : {1, 4}) {
                    ck(g::memset_async(d_out_v3.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    v4_dispatch_cow(s, pipes, pipes.v3_cow, d_q, d_qpack, d_part, d_out_v3,
                                    pfx, gr, pfx_len, n_head, n_kv, ns, scale, /*rev=*/true, true, true);
                    ck(g::stream_synchronize(s));
                    const auto ref_v3 = d_out_v3.read<float>(h_q.size());

                    ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    v4_dispatch_cow(s, pipes, pipes.v4_cow, d_q, d_qpack, d_part, d_out_v4,
                                    pfx, gr, pfx_len, n_head, n_kv, ns, scale, /*rev=*/true, true, true);
                    ck(g::stream_synchronize(s));
                    const auto got_32 = d_out_v4.read<float>(h_q.size());

                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "cow64x32_pfx%d_R%d_s%d", pfx_len, gr, ns);
                    check_v4(lbl, got_32, ref_cpu, ref_v3, "V3");

                    if (pfx_len == 513 && gr == 16 && ns == 4) {
                        ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                        v4_dispatch_cow(s, pipes, pipes.v4_cow, d_q, d_qpack, d_part, d_out_v4,
                                        pfx, gr, pfx_len, n_head, n_kv, ns, scale, true, true, true);
                        ck(g::stream_synchronize(s));
                        const auto det32 = d_out_v4.read<float>(h_q.size());
                        if (std::memcmp(got_32.data(), det32.data(), got_32.size() * sizeof(float)) != 0) {
                            std::printf("FAIL V4 cow64x32_pfx513_R16_s4 determinism mismatch\n");
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // 3. muse_batch_attn_q8_v4_regsm_devq vs CPU FP64 & muse_batch_attn_q8_q32_k64_devq
    {
        struct BatchCase {
            const char* name;
            int window;
            int ring;
            std::vector<int> toks;
            std::vector<int64_t> pos0s;
            int pfx_len;
        };
        const BatchCase bcases[] = {
            {"swa256_nowrap_C4_m1",     128,  256, {1, 1, 1, 1},                 {32, 77, 128, 200},                         0},
            {"swa256_wrap_C4_m3",       128,  256, {3, 3, 3, 3},                 {250, 254, 255, 510},                       0},
            {"swa256_wrap_C8_ragged",   128,  256, {1, 2, 3, 4, 5, 7, 11, 16},   {248, 255, 256, 300, 505, 511, 760, 1020},  0},
            {"swa24_smallring_C4_m4",    24,   24, {4, 4, 4, 4},                 {22, 47, 70, 99},                           0},
            {"swa6144_nowrap_C4_m4",   2048, 6144, {4, 4, 4, 4},                 {1500, 2047, 2500, 4000},                   0},
            {"swa6144_wrap_C8_m4",     2048, 6144, {4, 4, 4, 4, 4, 4, 4, 4},     {6138, 6142, 6143, 6144, 6200, 7000, 12286, 15000}, 0},
            {"swa6144_wrap_C4_m16",    2048, 6144, {16, 16, 16, 16},             {6136, 6140, 6200, 12280},                  0},
            {"cow_sfx_C4_m4_pfx256",      0,    0, {4, 4, 4, 4},                 {256, 270, 319, 400},                     256},
        };
        for (const auto& bc : bcases) {
            const int C = int(bc.toks.size());
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            int total_rows = 0;
            for (int i = 0; i < C; ++i) {
                const int cap = (bc.ring > 0) ? bc.ring : int(bc.pos0s[i] - bc.pfx_len + bc.toks[i] + 16);
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, cap, n_kv));
                pools[i]->fill_random(rng, 0.45f);
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = bc.toks[i];
                slots[i].pos0 = bc.pos0s[i];
                slots[i].pfx_len = bc.pfx_len;
                slots[i].sfx_k  = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v  = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
                total_rows += bc.toks[i];
            }
            const auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q), d_out_b(h_q.size() * sizeof(float)), d_out_v4(h_q.size() * sizeof(float));

            std::vector<float> ref_cpu(h_q.size(), 0.0f);
            for (int i = 0; i < C; ++i) {
                if (bc.pfx_len > 0) {
                    p::MuseSlotKvDesc sfx_only = slots[i];
                    sfx_only.pos0 = slots[i].pos0 - bc.pfx_len;
                    sfx_only.pfx_len = 0;
                    cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), sfx_only, n_head, n_kv, scale, 0, 0, ref_cpu);
                } else {
                    cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale,
                                        bc.window, bc.ring, ref_cpu);
                }
            }

            for (int ns : {1, 4}) {
                const int pstride = (ns > 1) ? ns : 0;
                ck(g::memset_async(d_out_b.ptr, 0xFF, h_q.size() * sizeof(float), s));
                v4_dispatch_batch(s, pipes, pipes.base_batch, /*q_tile=*/32, d_q, d_qpack, d_part, d_out_b,
                                  slots, total_rows, n_head, n_kv, bc.window, bc.ring, ns, 0, pstride, scale, true, true);
                ck(g::stream_synchronize(s));
                const auto ref_b = d_out_b.read<float>(h_q.size());

                ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                v4_dispatch_batch(s, pipes, pipes.v4_batch, /*q_tile=*/64, d_q, d_qpack, d_part, d_out_v4,
                                  slots, total_rows, n_head, n_kv, bc.window, bc.ring, ns, 0, pstride, scale, true, true);
                ck(g::stream_synchronize(s));
                const auto got_v4 = d_out_v4.read<float>(h_q.size());

                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "batch_%s_s%d", bc.name, ns);
                check_v4(lbl, got_v4, ref_cpu, ref_b, "B32x64");
            }
        }
    }

    // 4. poly_attention_128_q8_v4_regsm_devq (64x32) vs CPU FP64 & V3 / q32_k32
    {
        // 4a. Global causal across pos0={0, 128, 2500}, rows={1, 5, 16}, n_splits={1, 4} + dynamic `at`
        {
            KvPool kv(p::MuseKvFmt::Q8_0, 2600, n_kv);
            kv.fill_random(rng, 0.45f);
            for (int64_t pos0 : {int64_t(0), int64_t(128), int64_t(2500)}) {
                for (int rows : {1, 5, 16}) {
                    const auto h_q = rand_vec(size_t(rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
                    Buffer d_q(h_q), d_out_ref(h_q.size() * sizeof(float)), d_out_v4(h_q.size() * sizeof(float));

                    std::vector<float> ref_cpu(h_q.size(), 0.0f);
                    p::MuseSlotKvDesc sl{};
                    sl.row_off = 0; sl.n_tokens = rows; sl.pos0 = pos0; sl.pfx_len = 0;
                    cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, 0, 0, ref_cpu);

                    for (int ns : {1, 4}) {
                        ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
                        v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_ref,
                                         kv, pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
                        ck(g::stream_synchronize(s));
                        const auto ref_v3 = d_out_ref.read<float>(h_q.size());

                        ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                        v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_v4,
                                         kv, pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
                        ck(g::stream_synchronize(s));
                        const auto got_32 = d_out_v4.read<float>(h_q.size());

                        char lbl[64];
                        std::snprintf(lbl, sizeof(lbl), "solo64x32_p%lld_R%d_s%d", (long long) pos0, rows, ns);
                        check_v4(lbl, got_32, ref_cpu, ref_v3, "V3");
                    }

                    // Dynamic `at != nullptr` check at pos0=128, rows=5
                    if (pos0 == 128 && rows == 5) {
                        Buffer d_at(sizeof(int64_t));
                        d_at.put(&pos0, sizeof(pos0));
                        ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
                        v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_ref,
                                         kv, 0, rows, n_head, n_kv, 0, 0, 4, scale, d_at.ptr, nullptr, true, true);
                        ck(g::stream_synchronize(s));
                        const auto ref_v3 = d_out_ref.read<float>(h_q.size());

                        ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                        v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_v4,
                                         kv, 0, rows, n_head, n_kv, 0, 0, 4, scale, d_at.ptr, nullptr, true, true);
                        ck(g::stream_synchronize(s));
                        check_v4("solo64x32_at128_R5_s4", d_out_v4.read<float>(h_q.size()), ref_cpu, ref_v3, "V3");
                    }
                }
            }
        }

        // 4b. Solo SWA ring wraparound (ring=24<K32, ring=256/win=128 & ring=6144/win=2048)
        {
            struct SoloSwaCase { const char* name; int win; int ring; int64_t pos0; int rows; };
            const SoloSwaCase swa_cases[] = {
                {"swa24_smallring_R5", 24,   24,   70,  5},
                {"swa256_wrap_R1",    128,  256,  255,  1},
                {"swa256_wrap_R5",    128,  256,  252,  5},
                {"swa256_wrap_R16",   128,  256,  248, 16},
                {"swa6144_wrap_R5",  2048, 6144, 6142,  5},
                {"swa6144_wrap_R16", 2048, 6144, 6136, 16},
            };
            for (const auto& sc : swa_cases) {
                KvPool kv(p::MuseKvFmt::Q8_0, sc.ring, n_kv);
                kv.fill_random(rng, 0.45f);
                const auto h_q = rand_vec(size_t(sc.rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
                Buffer d_q(h_q), d_out_ref(h_q.size() * sizeof(float)), d_out_v4(h_q.size() * sizeof(float));

                std::vector<float> ref_cpu(h_q.size(), 0.0f);
                p::MuseSlotKvDesc sl{};
                sl.row_off = 0; sl.n_tokens = sc.rows; sl.pos0 = sc.pos0; sl.pfx_len = 0;
                cpu_ref_attend_slot(h_q, nullptr, &kv, sl, n_head, n_kv, scale, sc.win, sc.ring, ref_cpu);

                for (int ns : {1, 4}) {
                    ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    v4_dispatch_solo(s, pipes, pipes.base_solo_tgq, false, 32, 128u, d_q, d_qpack, d_part, d_out_ref,
                                     kv, sc.pos0, sc.rows, n_head, n_kv, sc.win, sc.ring, ns, scale, nullptr, nullptr, false, true);
                    ck(g::stream_synchronize(s));
                    const auto ref_b = d_out_ref.read<float>(h_q.size());

                    ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_v4,
                                     kv, sc.pos0, sc.rows, n_head, n_kv, sc.win, sc.ring, ns, scale, nullptr, nullptr, true, true);
                    ck(g::stream_synchronize(s));
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "solo64x32_%s_s%d", sc.name, ns);
                    check_v4(lbl, d_out_v4.read<float>(h_q.size()), ref_cpu, ref_b, "q32k32");
                }
            }
        }

        // 4c. Branching d_tree16 parity (global pos0={128, 2500} + SWA wrap) & sibling isolation
        {
            const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 1, 6, 7, 6, 0, 10, 11, 2, 13, 0};
            p::PolyTreeSpec16 ts{};
            p::rebuild_poly_tree16_dfs(raw_par, 16, &ts);
            Buffer d_tree(sizeof(ts));
            d_tree.put(&ts, sizeof(ts));

            struct TreeCase { const char* name; int64_t pos0; int win; int ring; int ns; };
            const TreeCase tcases[] = {
                {"tree16_p128_s1",      128,   0,   0, 1},
                {"tree16_p128_s4",      128,   0,   0, 4},
                {"tree16_p2500_s4",    2500,   0,   0, 4},
                {"tree16_swa256_s4",    250, 128, 256, 4},
            };
            for (const auto& tc : tcases) {
                const int cap = (tc.ring > 0) ? tc.ring : int(tc.pos0 + 32);
                KvPool kv(p::MuseKvFmt::Q8_0, cap, n_kv);
                kv.fill_random(rng, 0.45f);
                const auto h_q = rand_vec(size_t(16) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
                Buffer d_q(h_q), d_out_ref(h_q.size() * sizeof(float)), d_out_v4(h_q.size() * sizeof(float));

                std::vector<float> ref_cpu(h_q.size(), 0.0f);
                cpu_ref_attend_tree16(h_q, kv, tc.pos0, 16, ts, n_head, n_kv, scale, tc.win, tc.ring, ref_cpu);

                ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
                v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_ref,
                                 kv, tc.pos0, 16, n_head, n_kv, tc.win, tc.ring, tc.ns, scale, nullptr, d_tree.ptr, true, true);
                ck(g::stream_synchronize(s));
                const auto ref_v3 = d_out_ref.read<float>(h_q.size());

                ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_v4,
                                 kv, tc.pos0, 16, n_head, n_kv, tc.win, tc.ring, tc.ns, scale, nullptr, d_tree.ptr, true, true);
                ck(g::stream_synchronize(s));
                const auto dev32_0 = d_out_v4.read<float>(h_q.size());

                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "solo64x32_%s", tc.name);
                check_v4(lbl, dev32_0, ref_cpu, ref_v3, "V3");

                if (tc.pos0 == 128 && tc.ns == 4) {
                    int node_a = -1, node_b = -1;
                    for (int a = 1; a < 16 && node_a < 0; ++a) {
                        for (int b = a + 1; b < 16; ++b) {
                            if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                                node_a = a; node_b = b; break;
                            }
                        }
                    }
                    std::vector<float> big_kv(size_t(n_kv) * size_t(kHd), 10.0f);
                    kv.store_host_row(int(tc.pos0) + node_b, big_kv.data(), false);
                    kv.store_host_row(int(tc.pos0) + node_b, big_kv.data(), true);
                    kv.upload();

                    ck(g::memset_async(d_out_v4.ptr, 0xFF, h_q.size() * sizeof(float), s));
                    v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_v4,
                                     kv, tc.pos0, 16, n_head, n_kv, 0, 0, 4, scale, nullptr, d_tree.ptr, true, true);
                    ck(g::stream_synchronize(s));
                    const auto dev32_p = d_out_v4.read<float>(h_q.size());

                    const size_t rf = size_t(n_head) * size_t(kHd);
                    float da_32 = 0.0f, db_32 = 0.0f;
                    for (size_t i = 0; i < rf; ++i) {
                        da_32 = std::max(da_32, std::fabs(dev32_p[size_t(node_a) * rf + i] - dev32_0[size_t(node_a) * rf + i]));
                        db_32 = std::max(db_32, std::fabs(dev32_p[size_t(node_b) * rf + i] - dev32_0[size_t(node_b) * rf + i]));
                    }
                    const bool iso_ok = (node_a > 0 && node_b > 0 && da_32 == 0.0f && db_32 > 0.01f);
                    std::printf("%s V4 tree16 sibling isolation: 64x32(a=%.8f b=%.4f)\n",
                                iso_ok ? "PASS" : "FAIL", da_32, db_32);
                    if (!iso_ok) ++bad;
                }
            }
        }
    }

    return bad;
}

int test_q8_v5_regcp_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const V4Gate0Pipes v4p = load_v4_gate0_pipes(bad);
    if (!v4p.ok) return bad;

    auto get_v5 = [&](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
        std::string err;
        auto* ps = md::pipeline(md::kMuseAttnQ8V5LibName, md::kMuseAttnQ8V5MslSource, fn, err, /*fast_math=*/false);
        if (!ps || g::metal::max_threads(ps) < min_th) {
            std::printf("FAIL V5 compile %s (fast_math=false): %s (max_th=%u)\n",
                        fn, err.c_str(), ps ? g::metal::max_threads(ps) : 0u);
            ++bad;
            return nullptr;
        }
        return ps;
    };

    auto* p_probe    = get_v5("muse_attn_q8_v5_layout_probe",           128u);
    auto* p_solo_64  = get_v5("poly_attention_128_q8_v5_64x32_regcp",   128u);
    auto* p_solo_128 = get_v5("poly_attention_128_q8_v5_128x32_regcp",  256u);
    auto* p_cow_64   = get_v5("muse_cow_pfx_q8_v5_64x32_regcp",         128u);
    auto* p_cow_128  = get_v5("muse_cow_pfx_q8_v5_128x32_regcp",        256u);
    auto* p_batch_64 = get_v5("muse_batch_attn_q8_v5_64x32_regcp",      128u);
    if (!p_probe || !p_solo_64 || !p_solo_128 || !p_cow_64 || !p_cow_128 || !p_batch_64) {
        return bad;
    }

    // 1. Runtime 1-TG layout probe at 32, 128, and 256 threads.
    {
        const bool ok32  = run_v4_layout_probe_direct(p_probe, 32u);
        const bool ok128 = run_v4_layout_probe_direct(p_probe, 128u);
        const bool ok256 = run_v4_layout_probe_direct(p_probe, 256u);
        const bool pass  = ok32 && ok128 && ok256;
        std::printf("%s V5 layout_probe: thr32=%d thr128=%d thr256=%d\n",
                    pass ? "PASS" : "FAIL", int(ok32), int(ok128), int(ok256));
        if (!pass) return bad + 1;
    }

    constexpr int n_head = 32;
    constexpr int n_kv   = 2;
    constexpr int gqa    = n_head / n_kv;
    const float   scale  = 1.0f / std::sqrt(float(kHd));
    constexpr size_t kCanaryFloats = 256u;
    constexpr float  kCanaryVal    = -918273.5f;

    Buffer d_qpack(size_t(4) << 20);
    Buffer d_part(size_t(24) << 20);

    auto poison_canary = [&](Buffer& b, size_t n_floats) {
        std::vector<float> buf(n_floats + kCanaryFloats, std::numeric_limits<float>::quiet_NaN());
        for (size_t i = n_floats; i < n_floats + kCanaryFloats; ++i) buf[i] = kCanaryVal;
        b.put(buf.data(), buf.size() * sizeof(float));
    };
    auto read_canary = [&](Buffer& b, size_t n_floats, bool& canary_ok) {
        std::vector<float> buf = b.read<float>(n_floats + kCanaryFloats);
        for (size_t i = n_floats; i < n_floats + kCanaryFloats; ++i) {
            if (buf[i] != kCanaryVal) {
                canary_ok = false;
                break;
            }
        }
        buf.resize(n_floats);
        return buf;
    };
    auto check_v5 = [&](const char* label,
                        const std::vector<float>& r0,
                        const std::vector<float>& r1,
                        const std::vector<float>& r2,
                        bool canary_ok,
                        const std::vector<float>& ref_cpu,
                        const std::vector<float>& ref_v4) {
        const bool det3 = (r0.size() == r1.size() && r0.size() == r2.size() &&
                           std::memcmp(r0.data(), r1.data(), r0.size() * sizeof(float)) == 0 &&
                           std::memcmp(r0.data(), r2.data(), r0.size() * sizeof(float)) == 0);
        const Metrics mc = eval_metrics(r0, ref_cpu);
        const Metrics mv = eval_metrics(r0, ref_v4);
        const bool pass = canary_ok && det3 &&
                          mc.nonfinite == 0 && mc.cos_sim >= 0.99999 && mc.max_abs < 2e-3 &&
                          mv.nonfinite == 0 && mv.cos_sim >= 0.99999 && mv.max_abs < 2e-3;
        std::printf("%s V5 %-42s CPU(cos=%.7f max=%.2e) V4(cos=%.7f max=%.2e) nf=%d det3=%d can=%d\n",
                    pass ? "PASS" : "FAIL", label,
                    mc.cos_sim, mc.max_abs, mv.cos_sim, mv.max_abs,
                    mc.nonfinite + mv.nonfinite, int(det3), int(canary_ok));
        if (!pass) ++bad;
    };

    // Pre-dequantize Q8_0 KvPool once into FP64 for fast exact CPU references at L=4096 / L=8192.
    struct FastKvF64 {
        std::vector<double> k, v;
        int len = 0;
        void init(const KvPool& pool) {
            len = pool.rows;
            k.resize(size_t(len) * size_t(n_kv) * size_t(kHd));
            v.resize(size_t(len) * size_t(n_kv) * size_t(kHd));
            for (int t = 0; t < len; ++t) {
                for (int kv = 0; kv < n_kv; ++kv) {
                    const size_t off = (size_t(t) * size_t(n_kv) + size_t(kv)) * size_t(kHd);
                    pool.dequant_head(t, kv, false, k.data() + off);
                    pool.dequant_head(t, kv, true,  v.data() + off);
                }
            }
        }
    };
    auto fast_cpu_solo = [&](const std::vector<float>& h_q, const FastKvF64& kvf,
                             int64_t pos0, int rows, int win, int ring) {
        std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(kHd), 0.0f);
        std::vector<double> sc(size_t(pos0 + rows + 1));
        for (int r = 0; r < rows; ++r) {
            const int64_t hi = pos0 + int64_t(r);
            const int64_t lo = (win > 0) ? std::max<int64_t>(0, hi - int64_t(win) + 1) : 0;
            const size_t nk = size_t(hi - lo + 1);
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / gqa;
                const float* qp = h_q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
                double qd[kHd];
                for (int d = 0; d < kHd; ++d) qd[d] = double(qp[d]);
                double mx = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < nk; ++j) {
                    const int64_t kp_idx = lo + int64_t(j);
                    const int phys = (ring > 0) ? int(kp_idx % int64_t(ring)) : int(kp_idx);
                    const double* kp = kvf.k.data() + (size_t(phys) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                    double dot = 0.0;
                    for (int d = 0; d < kHd; ++d) dot += qd[d] * kp[d];
                    sc[j] = dot * double(scale);
                    mx = std::max(mx, sc[j]);
                }
                double denom = 0.0, acc[kHd]{};
                for (size_t j = 0; j < nk; ++j) {
                    const double w = std::exp(sc[j] - mx);
                    denom += w;
                    const int64_t kp_idx = lo + int64_t(j);
                    const int phys = (ring > 0) ? int(kp_idx % int64_t(ring)) : int(kp_idx);
                    const double* vp = kvf.v.data() + (size_t(phys) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) acc[d] += w * vp[d];
                }
                const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                float* op = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kHd);
                for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
            }
        }
        return out;
    };
    auto fast_cpu_cow = [&](const std::vector<float>& h_q, const FastKvF64& kvf,
                            const std::vector<int>& src_rows, int pfx_len) {
        const int R = int(src_rows.size());
        std::vector<float> out(size_t(R) * size_t(n_head) * size_t(kHd), 0.0f);
        std::vector<double> sc(static_cast<size_t>(pfx_len));
        for (int g = 0; g < R; ++g) {
            const int sr = src_rows[size_t(g)];
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / gqa;
                const float* qp = h_q.data() + (size_t(sr) * size_t(n_head) + size_t(h)) * size_t(kHd);
                double qd[kHd];
                for (int d = 0; d < kHd; ++d) qd[d] = double(qp[d]);
                double mx = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < pfx_len; ++k) {
                    const double* kp = kvf.k.data() + (size_t(k) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                    double dot = 0.0;
                    for (int d = 0; d < kHd; ++d) dot += qd[d] * kp[d];
                    sc[size_t(k)] = dot * double(scale);
                    mx = std::max(mx, sc[size_t(k)]);
                }
                double denom = 0.0, acc[kHd]{};
                for (int k = 0; k < pfx_len; ++k) {
                    const double w = std::exp(sc[size_t(k)] - mx);
                    denom += w;
                    const double* vp = kvf.v.data() + (size_t(k) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                    for (int d = 0; d < kHd; ++d) acc[d] += w * vp[d];
                }
                const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
                float* op = out.data() + (size_t(sr) * size_t(n_head) + size_t(h)) * size_t(kHd);
                for (int d = 0; d < kHd; ++d) op[d] = float(acc[d] * inv);
            }
        }
        return out;
    };

    auto dispatch_cow_perm = [&](MTL::ComputePipelineState* attn_pipe, int q_tile, uint32_t nth,
                                 const Buffer& d_q, Buffer& d_out, const KvPool& pfx,
                                 const std::vector<int>& src_rows, int pfx_len, int n_splits) {
        const int R = int(src_rows.size());
        const int m_tot = R * gqa;
        const int padded_m = ((m_tot + q_tile - 1) / q_tile) * q_tile;
        const int q_tiles = padded_m / q_tile;

        V4CowPackQArgs pa{};
        pa.q_in = d_q.ptr;
        pa.q_out = d_qpack.ptr;
        for (int g = 0; g < R; ++g) pa.group_src_rows[g] = src_rows[size_t(g)];
        pa.group_rows = R; pa.n_head = n_head; pa.n_kv = n_kv;
        pa.padded_m = padded_m; pa.scale = scale;
        const void* rp[2] = {d_q.ptr, d_qpack.ptr};
        const g::metal::Access mp[2] = {g::metal::Access::R, g::metal::Access::W};
        const uint32_t ptgs = uint32_t((size_t(n_kv) * size_t(padded_m) + 3u) / 4u);
        ck(g::metal::dispatch(s, v4p.cow_pack, &pa, sizeof(pa), {ptgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                              {rp, 2, true, nullptr, mp, nullptr}));

        const size_t n_slots = size_t(R) * size_t(n_head) * size_t(n_splits);
        const size_t pm_off = (n_slots * 128u * sizeof(float) + 255u) & ~size_t(255u);
        const size_t pl_off = (pm_off + n_slots * sizeof(float) + 255u) & ~size_t(255u);
        auto* pb = static_cast<uint8_t*>(d_part.ptr);

        V4CowPfxArgs ca{};
        ca.q = d_qpack.ptr;
        ca.pk = pfx.dev_k(); ca.pks = pfx.dev_ks();
        ca.pv = pfx.dev_v(); ca.pvs = pfx.dev_vs();
        ca.po = pb; ca.pm = pb + pm_off; ca.pl = pb + pl_off;
        for (int g = 0; g < R; ++g) {
            ca.group_src_rows[g]  = src_rows[size_t(g)];
            ca.group_part_rows[g] = (R - 1) - g;  // reversed part-row map!
        }
        ca.group_rows = R; ca.pfx_len = pfx_len; ca.n_head = n_head; ca.n_kv = n_kv;
        ca.n_splits = n_splits; ca.part_stride = n_splits; ca.q_stride_m = padded_m; ca.scale = scale;

        const void* ra[6] = {ca.q, ca.pk, ca.pks, ca.pv, ca.pvs, d_part.ptr};
        const g::metal::Access ma[6] = {
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::R,
            g::metal::Access::R, g::metal::Access::R, g::metal::Access::W};
        ck(g::metal::dispatch(s, attn_pipe, &ca, sizeof(ca),
                              {uint32_t(q_tiles), uint32_t(n_splits), uint32_t(n_kv)},
                              {nth, 1u, 1u}, 0, {ra, 6, true, nullptr, ma, nullptr}));

        V4BatchJoinArgs ja{};
        ja.po = ca.po; ja.pm = ca.pm; ja.pl = ca.pl; ja.out = d_out.ptr;
        for (int g = 0; g < R; ++g) {
            const int part_r = (R - 1) - g;
            ja.row_out_idx[part_r] = src_rows[size_t(g)];
            ja.row_n_splits[part_r] = n_splits;
        }
        ja.chunk_rows = R; ja.n_head = n_head; ja.part_stride = n_splits;
        const void* rj[2] = {d_part.ptr, d_out.ptr};
        const g::metal::Access mj[2] = {g::metal::Access::R, g::metal::Access::W};
        ck(g::metal::dispatch(s, v4p.batch_join, &ja, sizeof(ja),
                              {uint32_t(n_head), uint32_t(R), 1u}, {32u, 1u, 1u}, 0,
                              {rj, 2, true, nullptr, mj, nullptr}));
    };

    // 2. Solo V5_64x32_regcp & V5_128x32_regcp:
    //    causal, non-128 tails (R=5,12), empty splits (L=137, s=10), dynamic `at`, multi-split L=8192
    {
        constexpr int kL8192 = 8192;
        KvPool kv(p::MuseKvFmt::Q8_0, kL8192, n_kv);
        kv.fill_random(rng, 0.45f);
        FastKvF64 kvf;
        kvf.init(kv);

        struct SoloV5Case { const char* tag; int64_t pos0; int rows; int splits; bool use_at; };
        const SoloV5Case scases[] = {
            {"p0_R5_s1",          0,  5,  1, false},
            {"p128_R5_s4_at",   128,  5,  4, true},
            {"empty_L137_R12",  125, 12, 10, false},  // L=137, 5 K-blocks, 10 splits -> 5 empty splits!
            {"p1000_R12_s1",    988, 12,  1, false},  // non-128 tail m_tot=192, SG 4..7 idle
            {"L8192_R8_s40",   8184,  8, 40, false},
            {"L8192_R12_s12",  8180, 12, 12, false},
            {"L8192_R16_s10",  8176, 16, 10, false},
        };
        const auto h_q16 = rand_vec(size_t(16) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
        Buffer d_q(h_q16);
        Buffer d_out((size_t(16) * size_t(n_head) * size_t(kHd) + kCanaryFloats) * sizeof(float));

        for (const auto& sc : scases) {
            const size_t n_el = size_t(sc.rows) * size_t(n_head) * size_t(kHd);
            const auto ref_cpu = fast_cpu_solo(h_q16, kvf, sc.pos0, sc.rows, 0, 0);
            Buffer d_at(sizeof(int64_t));
            d_at.put(&sc.pos0, sizeof(sc.pos0));
            const void* at_ptr = sc.use_at ? d_at.ptr : nullptr;

            bool can_v4 = true;
            poison_canary(d_out, n_el);
            v4_dispatch_solo(s, v4p, v4p.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out,
                             kv, sc.pos0, sc.rows, n_head, n_kv, 0, 0, sc.splits, scale, at_ptr, nullptr, true, true);
            ck(g::stream_synchronize(s));
            const auto ref_v4 = read_canary(d_out, n_el, can_v4);
            if (!can_v4) { std::printf("FAIL V5 solo ref_v4 canary (%s)\n", sc.tag); ++bad; }

            struct SoloVar { const char* name; MTL::ComputePipelineState* pipe; int qt; uint32_t nth; };
            const SoloVar vars[] = {
                {"solo64",  p_solo_64,   64, 128u},
                {"solo128", p_solo_128, 128, 256u},
            };
            for (const auto& v : vars) {
                std::vector<float> runs[3];
                bool can_ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_canary(d_out, n_el);
                    v4_dispatch_solo(s, v4p, v.pipe, true, v.qt, v.nth, d_q, d_qpack, d_part, d_out,
                                     kv, sc.pos0, sc.rows, n_head, n_kv, 0, 0, sc.splits, scale, at_ptr, nullptr, true, true);
                    ck(g::stream_synchronize(s));
                    runs[rep] = read_canary(d_out, n_el, can_ok);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s_%s", v.name, sc.tag);
                check_v5(lbl, runs[0], runs[1], runs[2], can_ok, ref_cpu, ref_v4);
            }
        }
    }

    // 3. Solo V5_64x32_regcp & V5_128x32_regcp: SWA ring-wrap (ring=24<K32, ring=256, ring=6144)
    {
        struct SwaCase { const char* name; int win; int ring; int64_t pos0; int rows; int splits; };
        const SwaCase swa_cases[] = {
            {"swa24_small_R5",   24,   24,   70,  5, 1},
            {"swa256_wrap_R12", 128,  256,  250, 12, 4},
            {"swa6144_wrap_R16",2048, 6144, 6136, 16, 10},
        };
        for (const auto& sc : swa_cases) {
            KvPool kv(p::MuseKvFmt::Q8_0, sc.ring, n_kv);
            kv.fill_random(rng, 0.45f);
            FastKvF64 kvf;
            kvf.init(kv);
            const auto h_q = rand_vec(size_t(sc.rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q);
            const size_t n_el = h_q.size();
            Buffer d_out((n_el + kCanaryFloats) * sizeof(float));
            const auto ref_cpu = fast_cpu_solo(h_q, kvf, sc.pos0, sc.rows, sc.win, sc.ring);

            bool can_v4 = true;
            poison_canary(d_out, n_el);
            v4_dispatch_solo(s, v4p, v4p.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out,
                             kv, sc.pos0, sc.rows, n_head, n_kv, sc.win, sc.ring, sc.splits, scale, nullptr, nullptr, true, true);
            ck(g::stream_synchronize(s));
            const auto ref_v4 = read_canary(d_out, n_el, can_v4);
            if (!can_v4) { std::printf("FAIL V5 solo swa ref_v4 canary (%s)\n", sc.name); ++bad; }

            for (int is128 : {0, 1}) {
                std::vector<float> runs[3];
                bool can_ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_canary(d_out, n_el);
                    v4_dispatch_solo(s, v4p, is128 ? p_solo_128 : p_solo_64, true,
                                     is128 ? 128 : 64, is128 ? 256u : 128u,
                                     d_q, d_qpack, d_part, d_out,
                                     kv, sc.pos0, sc.rows, n_head, n_kv, sc.win, sc.ring, sc.splits, scale, nullptr, nullptr, true, true);
                    ck(g::stream_synchronize(s));
                    runs[rep] = read_canary(d_out, n_el, can_ok);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "solo%d_%s_s%d", is128 ? 128 : 64, sc.name, sc.splits);
                check_v5(lbl, runs[0], runs[1], runs[2], can_ok, ref_cpu, ref_v4);
            }
        }
    }

    // 4. Solo V5_64x32_regcp & V5_128x32_regcp: Branching Tree16 (`d_tree16`) + sibling isolation
    {
        const int8_t raw_par[16] = {-1, 0, 1, 2, 3, 4, 1, 6, 7, 6, 0, 10, 11, 2, 13, 0};
        p::PolyTreeSpec16 ts{};
        p::rebuild_poly_tree16_dfs(raw_par, 16, &ts);
        Buffer d_tree(sizeof(ts));
        d_tree.put(&ts, sizeof(ts));

        struct TreeCase { const char* name; int64_t pos0; int win; int ring; int ns; };
        const TreeCase tcases[] = {
            {"tree16_p128_s1",   128,   0,   0, 1},
            {"tree16_p2500_s4", 2500,   0,   0, 4},
            {"tree16_swa256_s4", 250, 128, 256, 4},
        };
        for (const auto& tc : tcases) {
            const int cap = (tc.ring > 0) ? tc.ring : int(tc.pos0 + 32);
            KvPool kv(p::MuseKvFmt::Q8_0, cap, n_kv);
            kv.fill_random(rng, 0.45f);
            const auto h_q = rand_vec(size_t(16) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q);
            const size_t n_el = h_q.size();
            Buffer d_out((n_el + kCanaryFloats) * sizeof(float));

            std::vector<float> ref_cpu(n_el, 0.0f);
            cpu_ref_attend_tree16(h_q, kv, tc.pos0, 16, ts, n_head, n_kv, scale, tc.win, tc.ring, ref_cpu);

            bool can_v4 = true;
            poison_canary(d_out, n_el);
            v4_dispatch_solo(s, v4p, v4p.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out,
                             kv, tc.pos0, 16, n_head, n_kv, tc.win, tc.ring, tc.ns, scale, nullptr, d_tree.ptr, true, true);
            ck(g::stream_synchronize(s));
            const auto ref_v4 = read_canary(d_out, n_el, can_v4);
            if (!can_v4) { std::printf("FAIL V5 tree16 ref_v4 canary (%s)\n", tc.name); ++bad; }

            std::vector<float> v5_64_base, v5_128_base;
            for (int is128 : {0, 1}) {
                std::vector<float> runs[3];
                bool can_ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_canary(d_out, n_el);
                    v4_dispatch_solo(s, v4p, is128 ? p_solo_128 : p_solo_64, true,
                                     is128 ? 128 : 64, is128 ? 256u : 128u,
                                     d_q, d_qpack, d_part, d_out,
                                     kv, tc.pos0, 16, n_head, n_kv, tc.win, tc.ring, tc.ns, scale, nullptr, d_tree.ptr, true, true);
                    ck(g::stream_synchronize(s));
                    runs[rep] = read_canary(d_out, n_el, can_ok);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "solo%d_%s", is128 ? 128 : 64, tc.name);
                check_v5(lbl, runs[0], runs[1], runs[2], can_ok, ref_cpu, ref_v4);
                if (is128) v5_128_base = runs[0]; else v5_64_base = runs[0];
            }

            // Sibling isolation on tree16_p2500_s4: perturbing node_b must leave disjoint sibling node_a bit-identical!
            if (tc.pos0 == 2500 && tc.ns == 4) {
                int node_a = -1, node_b = -1;
                for (int a = 1; a < 16 && node_a < 0; ++a) {
                    for (int b = a + 1; b < 16; ++b) {
                        if (((ts.mask[a] >> b) & 1u) == 0u && ((ts.mask[b] >> a) & 1u) == 0u) {
                            node_a = a; node_b = b; break;
                        }
                    }
                }
                std::vector<float> big_kv(size_t(n_kv) * size_t(kHd), 10.0f);
                kv.store_host_row(int(tc.pos0) + node_b, big_kv.data(), false);
                kv.store_host_row(int(tc.pos0) + node_b, big_kv.data(), true);
                kv.upload();

                const size_t rf = size_t(n_head) * size_t(kHd);
                for (int is128 : {0, 1}) {
                    bool can_ok = true;
                    poison_canary(d_out, n_el);
                    v4_dispatch_solo(s, v4p, is128 ? p_solo_128 : p_solo_64, true,
                                     is128 ? 128 : 64, is128 ? 256u : 128u,
                                     d_q, d_qpack, d_part, d_out,
                                     kv, tc.pos0, 16, n_head, n_kv, 0, 0, 4, scale, nullptr, d_tree.ptr, true, true);
                    ck(g::stream_synchronize(s));
                    const auto pert = read_canary(d_out, n_el, can_ok);
                    const auto& base = is128 ? v5_128_base : v5_64_base;
                    float da = 0.0f, db = 0.0f;
                    for (size_t i = 0; i < rf; ++i) {
                        da = std::max(da, std::fabs(pert[size_t(node_a) * rf + i] - base[size_t(node_a) * rf + i]));
                        db = std::max(db, std::fabs(pert[size_t(node_b) * rf + i] - base[size_t(node_b) * rf + i]));
                    }
                    const bool iso_ok = can_ok && node_a > 0 && node_b > 0 && da == 0.0f && db > 0.01f;
                    std::printf("%s V5 solo%d tree16 sibling isolation: a=%.8f b=%.4f\n",
                                iso_ok ? "PASS" : "FAIL", is128 ? 128 : 64, da, db);
                    if (!iso_ok) ++bad;
                }
            }
        }
    }

    // 5. CoW V5_cow_64x32_regcp & V5_cow_128x32_regcp:
    //    R in {5, 8, 16, 24, 32, 119}, permuted group_src_rows + reversed group_part_rows, L in {513, 4096}
    {
        const auto h_q119 = rand_vec(size_t(119) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
        Buffer d_q(h_q119);
        Buffer d_out((h_q119.size() + kCanaryFloats) * sizeof(float));

        auto make_perm = [](int R) {
            std::vector<int> perm(static_cast<size_t>(R));
            if (R == 119) {
                for (int i = 0; i < R; ++i) perm[size_t(i)] = (i * 5 + 11) % R;  // gcd(5, 119) == 1
            } else {
                for (int i = 0; i < R; ++i) perm[size_t(i)] = (i * 7 + 3) % R;   // gcd(7, {5,8,16,24,32}) == 1
            }
            return perm;
        };

        struct CowV5Case { int pfx_len; int R; int splits; };
        const CowV5Case ccases[] = {
            { 513,   5,  1},
            { 513,   8,  4},
            {4096,   8, 10},
            {4096,  16, 10},
            {4096,  20, 12},  // m_tot=320: padded_128=384 != padded_64=320 (SG 4..7 idle on tile 2!)
            {4096,  24, 12},
            {4096,  32, 10},
            {4096, 119,  4},  // m_tot=1904 = 14*128 + 112 (non-multiple-of-128 tail, SG 7 idle!)
        };

        KvPool pfx513(p::MuseKvFmt::Q8_0, 513, n_kv);
        pfx513.fill_random(rng, 0.45f);
        FastKvF64 kvf513; kvf513.init(pfx513);

        KvPool pfx4096(p::MuseKvFmt::Q8_0, 4096, n_kv);
        pfx4096.fill_random(rng, 0.45f);
        FastKvF64 kvf4096; kvf4096.init(pfx4096);

        for (const auto& cc : ccases) {
            const KvPool&    pfx = (cc.pfx_len == 513) ? pfx513 : pfx4096;
            const FastKvF64& kvf = (cc.pfx_len == 513) ? kvf513 : kvf4096;
            const auto perm = make_perm(cc.R);
            const size_t n_el = size_t(cc.R) * size_t(n_head) * size_t(kHd);
            const auto ref_cpu = fast_cpu_cow(h_q119, kvf, perm, cc.pfx_len);

            bool can_v4 = true;
            poison_canary(d_out, n_el);
            dispatch_cow_perm(v4p.v4_cow, 64, 128u, d_q, d_out, pfx, perm, cc.pfx_len, cc.splits);
            ck(g::stream_synchronize(s));
            const auto ref_v4 = read_canary(d_out, n_el, can_v4);
            if (!can_v4) { std::printf("FAIL V5 cow ref_v4 canary (R=%d)\n", cc.R); ++bad; }

            for (int is128 : {0, 1}) {
                std::vector<float> runs[3];
                bool can_ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_canary(d_out, n_el);
                    dispatch_cow_perm(is128 ? p_cow_128 : p_cow_64,
                                      is128 ? 128 : 64, is128 ? 256u : 128u,
                                      d_q, d_out, pfx, perm, cc.pfx_len, cc.splits);
                    ck(g::stream_synchronize(s));
                    runs[rep] = read_canary(d_out, n_el, can_ok);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "cow%d_L%d_R%d_s%d",
                              is128 ? 128 : 64, cc.pfx_len, cc.R, cc.splits);
                check_v5(lbl, runs[0], runs[1], runs[2], can_ok, ref_cpu, ref_v4);
            }
        }
    }

    // 6. Batch V5_batch_64x32_regcp: multi-slot SWA ring wrap, mixed n_tokens, L=2048, CoW suffix
    {
        struct BatchV5Case {
            const char* name;
            int window;
            int ring;
            std::vector<int> toks;
            std::vector<int64_t> pos0s;
            int pfx_len;
        };
        const BatchV5Case bcases[] = {
            {"swa24_smallring_C4_m4",   24,   24, {4, 4, 4, 4},               {22, 47, 70, 99},                        0},
            {"swa256_wrap_C8_mixed",   128,  256, {1, 2, 3, 4, 5, 7, 11, 16}, {248, 255, 256, 300, 505, 511, 760, 1020}, 0},
            {"swa6144_L2048_C8_wrap", 2048, 6144, {4, 4, 4, 4, 4, 4, 4, 4},   {6138, 6142, 6143, 6144, 6200, 7000, 12286, 15000}, 0},
            {"swa6144_L2048_C4_mix",  2048, 6144, {1, 3, 7, 16},              {6136, 6141, 6200, 12280},               0},
            {"cow_sfx_C4_m4_pfx256",     0,    0, {4, 4, 4, 4},               {256, 270, 319, 400},                  256},
        };
        for (const auto& bc : bcases) {
            const int C = int(bc.toks.size());
            std::vector<std::unique_ptr<KvPool>> pools;
            std::vector<p::MuseSlotKvDesc> slots(C);
            int total_rows = 0;
            for (int i = 0; i < C; ++i) {
                const int cap = (bc.ring > 0) ? bc.ring : int(bc.pos0s[i] - bc.pfx_len + bc.toks[i] + 16);
                pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, cap, n_kv));
                pools[i]->fill_random(rng, 0.45f);
                slots[i].seq_id = i;
                slots[i].row_off = total_rows;
                slots[i].n_tokens = bc.toks[i];
                slots[i].pos0 = bc.pos0s[i];
                slots[i].pfx_len = bc.pfx_len;
                slots[i].sfx_k  = pools[i]->dev_k();
                slots[i].sfx_ks = pools[i]->dev_ks();
                slots[i].sfx_v  = pools[i]->dev_v();
                slots[i].sfx_vs = pools[i]->dev_vs();
                total_rows += bc.toks[i];
            }
            const auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q);
            const size_t n_el = h_q.size();
            Buffer d_out((n_el + kCanaryFloats) * sizeof(float));

            std::vector<float> ref_cpu(n_el, 0.0f);
            for (int i = 0; i < C; ++i) {
                if (bc.pfx_len > 0) {
                    p::MuseSlotKvDesc sfx_only = slots[i];
                    sfx_only.pos0 = slots[i].pos0 - bc.pfx_len;
                    sfx_only.pfx_len = 0;
                    cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), sfx_only, n_head, n_kv, scale, 0, 0, ref_cpu);
                } else {
                    cpu_ref_attend_slot(h_q, nullptr, pools[i].get(), slots[i], n_head, n_kv, scale,
                                        bc.window, bc.ring, ref_cpu);
                }
            }

            for (int ns : {1, 4}) {
                const int pstride = (ns > 1) ? ns : 0;
                bool can_v4 = true;
                poison_canary(d_out, n_el);
                v4_dispatch_batch(s, v4p, v4p.v4_batch, 64, d_q, d_qpack, d_part, d_out,
                                  slots, total_rows, n_head, n_kv, bc.window, bc.ring, ns, 0, pstride, scale, true, true);
                ck(g::stream_synchronize(s));
                const auto ref_v4 = read_canary(d_out, n_el, can_v4);
                if (!can_v4) { std::printf("FAIL V5 batch ref_v4 canary (%s)\n", bc.name); ++bad; }

                std::vector<float> runs[3];
                bool can_ok = true;
                for (int rep = 0; rep < 3; ++rep) {
                    poison_canary(d_out, n_el);
                    v4_dispatch_batch(s, v4p, p_batch_64, 64, d_q, d_qpack, d_part, d_out,
                                      slots, total_rows, n_head, n_kv, bc.window, bc.ring, ns, 0, pstride, scale, true, true);
                    ck(g::stream_synchronize(s));
                    runs[rep] = read_canary(d_out, n_el, can_ok);
                }
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "batch64_%s_s%d", bc.name, ns);
                check_v5(lbl, runs[0], runs[1], runs[2], can_ok, ref_cpu, ref_v4);
            }
        }
    }

    return bad;
}

template <class Fn>
double bench_cold_ms(g::Stream s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn(i);
    ck(g::stream_synchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn(i);
    ck(g::stream_synchronize(s));
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
}

template <class FnA, class FnB>
std::pair<double, double> bench_ab_median_ms(g::Stream s, int warmup, int iters, FnA&& fn_a, FnB&& fn_b) {
    double a[3], b[3];
    for (int r = 0; r < 3; ++r) {
        a[r] = bench_cold_ms(s, (r == 0) ? warmup : 2, iters, fn_a);
        b[r] = bench_cold_ms(s, (r == 0) ? warmup : 2, iters, fn_b);
    }
    std::sort(a, a + 3);
    std::sort(b, b + 3);
    return {a[1], b[1]};
}

int run_v4_gate0_bench(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const V4Gate0Pipes pipes = load_v4_gate0_pipes(bad);
    if (!pipes.ok) return bad;
    if (!run_v4_layout_probe_direct(pipes.probe, 128u)) {
        std::printf("FAIL --bench-v4-gate0: muse_attn_q8_v4_layout_probe returned != 1\n");
        return 1;
    }

    const auto& topo = md::hw_topo();
    const int cores = std::max(topo.gpu_cores, 1);
    constexpr int n_head = 32;
    constexpr int n_kv = 2;
    constexpr int gqa = 16;
    const float scale = 1.0f / std::sqrt(float(kHd));

    std::printf("\n==========================================================================================\n");
    std::printf(" Proposal 2 Gate 0 Cold-Pool A/B Microbenchmark: Muse Q8_0 Attention V4_regsm vs Baseline\n");
    std::printf(" Host: %s (%d GPU cores, %.0f GiB RAM) | H=%d Hkv=%d D=%d (13L Global + 39L SWA)\n",
                topo.device_name.c_str(), topo.gpu_cores,
                double(topo.host_ram_bytes) / double(1ULL << 30), n_head, n_kv, kHd);
    std::printf("==========================================================================================\n");

    Buffer d_qpack(size_t(4) << 20);
    Buffer d_part(size_t(24) << 20);

    double cow8_base_13l = 0.0, cow8_v4_13l = 0.0;
    double swa8_base_39l = 0.0, swa8_v4_39l = 0.0;
    double cow4_base_13l = 0.0, cow4_v4_13l = 0.0;
    double swa4_base_39l = 0.0, swa4_v4_39l = 0.0;
    double solo32_base_13l = 0.0, solo32_v4_13l = 0.0;
    double solo4_base_39l = 0.0, solo4_v4_devq_39l = 0.0;

    // ---- Phase 1: 13L Global Cold Pool (L = 26,410 x 13 distinct pools = 187 MiB > 7x 24 MiB SLC) ----
    {
        constexpr int kPfxLen = 26410;
        constexpr int kPools = 13;
        std::vector<std::unique_ptr<KvPool>> g_pools;
        g_pools.reserve(kPools);
        g_pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kPfxLen, n_kv));
        fill_fast_q8_template(*g_pools[0], 0x2027010101ULL);
        for (int i = 1; i < kPools; ++i) {
            g_pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kPfxLen, n_kv));
            clone_q8_pool_to(*g_pools[0], *g_pools[i]);
        }

        auto bench_cow_case = [&](const char* label, int group_rows,
                                  double& out_base_13l, double& out_v4_13l) {
            const int m_tot = group_rows * gqa;
            const int q_tiles = (m_tot + 63) / 64;
            const int base_tgs = std::max(1, n_kv * q_tiles);
            const int by_k = int(std::max<int64_t>(1, kPfxLen / 256));
            const int ns = std::clamp(std::max(1, (cores * 4) / base_tgs), 1, std::min(32, by_k));
            const auto h_q = rand_vec(size_t(group_rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q), d_out_a(h_q.size() * sizeof(float)), d_out_b(h_q.size() * sizeof(float));

            // Quick A/B parity guard on pool[0] before timing.
            v4_dispatch_cow(s, pipes, pipes.v3_cow, d_q, d_qpack, d_part, d_out_a,
                            *g_pools[0], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, true, true);
            v4_dispatch_cow(s, pipes, pipes.v4_cow, d_q, d_qpack, d_part, d_out_b,
                            *g_pools[0], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, true, true);
            ck(g::stream_synchronize(s));
            const Metrics pm = eval_metrics(d_out_b.read<float>(h_q.size()), d_out_a.read<float>(h_q.size()));
            if (pm.nonfinite != 0 || pm.cos_sim < 0.999999 || pm.max_abs > 5e-4) {
                std::printf("FAIL %s parity guard: cos=%.7f max=%.2e nf=%d\n",
                            label, pm.cos_sim, pm.max_abs, pm.nonfinite);
                ++bad;
            }

            const auto [full_base, full_v4] = bench_ab_median_ms(
                s, /*warmup=*/13, /*iters=*/52,
                [&](int it) {
                    v4_dispatch_cow(s, pipes, pipes.v3_cow, d_q, d_qpack, d_part, d_out_a,
                                    *g_pools[it % kPools], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, true, true);
                },
                [&](int it) {
                    v4_dispatch_cow(s, pipes, pipes.v4_cow, d_q, d_qpack, d_part, d_out_b,
                                    *g_pools[it % kPools], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, true, true);
                });
            const auto [kern_base, kern_v4] = bench_ab_median_ms(
                s, /*warmup=*/13, /*iters=*/52,
                [&](int it) {
                    v4_dispatch_cow(s, pipes, pipes.v3_cow, d_q, d_qpack, d_part, d_out_a,
                                    *g_pools[it % kPools], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, false, false);
                },
                [&](int it) {
                    v4_dispatch_cow(s, pipes, pipes.v4_cow, d_q, d_qpack, d_part, d_out_b,
                                    *g_pools[it % kPools], group_rows, kPfxLen, n_head, n_kv, ns, scale, false, false, false);
                });
            out_base_13l = full_base * 13.0;
            out_v4_13l   = full_v4 * 13.0;
            std::printf("  %-18s (R=%2d, L=%d, ns=%2d, TGs=%3d) Full: V3=%6.3f (%5.2f/13L) | V4=%6.3f (%5.2f/13L) | %.3fx (saved %+.2f ms/st) | Kern: %.3fx\n",
                        label, group_rows, kPfxLen, ns, q_tiles * ns * n_kv,
                        full_base, out_base_13l, full_v4, out_v4_13l,
                        full_base / std::max(full_v4, 1e-9), out_base_13l - out_v4_13l,
                        kern_base / std::max(kern_v4, 1e-9));
        };

        std::printf("\n--- 1) Global 13L Cold-Pool (13x %d tok = 187 MiB) ---\n", kPfxLen);
        bench_cow_case("8x32k CoW 13L", 32, cow8_base_13l, cow8_v4_13l);
        bench_cow_case("4x32k CoW 13L", 16, cow4_base_13l, cow4_v4_13l);

        // solo_32k Global 13L (rows=16, keys=26410): V3 vs V4_64x32
        {
            constexpr int rows = 16;
            const int m_tot = rows * gqa;
            const int q_tiles = (m_tot + 63) / 64;
            const int base_tgs = std::max(1, n_kv * q_tiles);
            const int target_tgs = std::max((cores * 18) / 5, 32);
            const int key_splits = int(std::max<int64_t>(1, (kPfxLen + 127) / 128));
            const int ns = std::max(1, std::min({std::clamp(std::max(1, target_tgs / base_tgs), 1, 40), key_splits, 63}));
            const int64_t pos0 = kPfxLen - rows;
            const auto h_q = rand_vec(size_t(rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q), d_out_a(h_q.size() * sizeof(float)), d_out_b(h_q.size() * sizeof(float));

            v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_a,
                             *g_pools[0], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
            v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_b,
                             *g_pools[0], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
            ck(g::stream_synchronize(s));
            const Metrics pm = eval_metrics(d_out_b.read<float>(h_q.size()), d_out_a.read<float>(h_q.size()));
            if (pm.nonfinite != 0 || pm.cos_sim < 0.999999 || pm.max_abs > 5e-4) {
                std::printf("FAIL solo_32k parity guard: cos=%.7f max=%.2e nf=%d\n",
                            pm.cos_sim, pm.max_abs, pm.nonfinite);
                ++bad;
            }

            const auto [full_base, full_v4] = bench_ab_median_ms(
                s, 13, 52,
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_a,
                                     *g_pools[it % kPools], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
                },
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_b,
                                     *g_pools[it % kPools], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, true, true);
                });
            const auto [kern_base, kern_v4] = bench_ab_median_ms(
                s, 13, 52,
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.v3_solo, true, 64, 128u, d_q, d_qpack, d_part, d_out_a,
                                     *g_pools[it % kPools], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, false, false);
                },
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_b,
                                     *g_pools[it % kPools], pos0, rows, n_head, n_kv, 0, 0, ns, scale, nullptr, nullptr, false, false);
                });
            solo32_base_13l = full_base * 13.0;
            solo32_v4_13l   = full_v4 * 13.0;
            std::printf("  %-18s (R=%2d, L=%d, ns=%2d, TGs=%3d) Full: V3=%6.3f (%5.2f/13L) | V4=%6.3f (%5.2f/13L) | %.3fx (saved %+.2f ms/st) | Kern: %.3fx\n",
                        "solo_32k Global 13L", rows, kPfxLen, ns, q_tiles * ns * n_kv,
                        full_base, solo32_base_13l, full_v4, solo32_v4_13l,
                        full_base / std::max(full_v4, 1e-9), solo32_base_13l - solo32_v4_13l,
                        kern_base / std::max(kern_v4, 1e-9));
        }
    }

    // ---- Phase 2: Batched SWA 39L Cold Pool (13 layer sets x 8 slots x ring=6144; active 116 MiB @8x / 58 MiB @4x) ----
    {
        constexpr int kSwaWin = 2048;
        constexpr int kSwaRing = 6144;
        constexpr int kLayerSets = 13;
        constexpr int kMaxC = 8;

        KvPool tmpl(p::MuseKvFmt::Q8_0, kSwaRing, n_kv);
        fill_fast_q8_template(tmpl, 0x2027010201ULL);

        std::vector<std::vector<std::unique_ptr<KvPool>>> swa_sets(kLayerSets);
        for (int l = 0; l < kLayerSets; ++l) {
            swa_sets[l].reserve(kMaxC);
            for (int c = 0; c < kMaxC; ++c) {
                swa_sets[l].push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kSwaRing, n_kv));
                clone_q8_pool_to(tmpl, *swa_sets[l][c]);
            }
        }

        auto bench_swa_batch = [&](const char* label, int C, const std::vector<int>& v4_ns_sweep,
                                   double& out_base_39l, double& out_v4_39l) {
            constexpr int m = 4;
            const int total_rows = C * m;
            std::vector<std::vector<p::MuseSlotKvDesc>> slot_sets(kLayerSets, std::vector<p::MuseSlotKvDesc>(C));
            for (int l = 0; l < kLayerSets; ++l) {
                for (int i = 0; i < C; ++i) {
                    auto& sl = slot_sets[l][i];
                    sl.seq_id = i;
                    sl.row_off = i * m;
                    sl.n_tokens = m;
                    sl.pos0 = 5000 + int64_t(i) * 197;  // mixes non-wrapped and ring-wrapped slots, all full W=2048
                    sl.pfx_len = 0;
                    sl.sfx_k  = swa_sets[l][i]->dev_k();
                    sl.sfx_ks = swa_sets[l][i]->dev_ks();
                    sl.sfx_v  = swa_sets[l][i]->dev_v();
                    sl.sfx_vs = swa_sets[l][i]->dev_vs();
                }
            }
            const auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
            Buffer d_q(h_q), d_out_a(h_q.size() * sizeof(float)), d_out_b(h_q.size() * sizeof(float));

            const int base_ns = p::metal_muse_attn_batch_pick_devq_splits_for_test(
                C, n_kv, /*q_tiles=*/2, int64_t(kSwaWin + m - 1), 32, cores);
            const int base_ps = (base_ns > 1) ? base_ns : 0;

            // Parity guard on layer 0 before timing
            v4_dispatch_batch(s, pipes, pipes.base_batch, 32, d_q, d_qpack, d_part, d_out_a,
                              slot_sets[0], total_rows, n_head, n_kv, kSwaWin, kSwaRing, base_ns, 0, base_ps, scale, true, true);
            const int def_v4_ns = v4_ns_sweep[0];
            v4_dispatch_batch(s, pipes, pipes.v4_batch, 64, d_q, d_qpack, d_part, d_out_b,
                              slot_sets[0], total_rows, n_head, n_kv, kSwaWin, kSwaRing,
                              def_v4_ns, 0, (def_v4_ns > 1) ? def_v4_ns : 0, scale, true, true);
            ck(g::stream_synchronize(s));
            const Metrics pm = eval_metrics(d_out_b.read<float>(h_q.size()), d_out_a.read<float>(h_q.size()));
            if (pm.nonfinite != 0 || pm.cos_sim < 0.999999 || pm.max_abs > 5e-4) {
                std::printf("FAIL %s parity guard: cos=%.7f max=%.2e nf=%d\n", label, pm.cos_sim, pm.max_abs, pm.nonfinite);
                ++bad;
            }

            std::printf("  %-18s (C=%d, m=%d, R=%2d, W=%d, ring=%d | base=q32k64 ns=%d TGs=%d):\n",
                        label, C, m, total_rows, kSwaWin, kSwaRing, base_ns, C * n_kv * 2 * base_ns);
            bool first = true;
            for (int v4_ns : v4_ns_sweep) {
                const int v4_ps = (v4_ns > 1) ? v4_ns : 0;
                const auto [full_base, full_v4] = bench_ab_median_ms(
                    s, /*warmup=*/13, /*iters=*/78,
                    [&](int it) {
                        v4_dispatch_batch(s, pipes, pipes.base_batch, 32, d_q, d_qpack, d_part, d_out_a,
                                          slot_sets[it % kLayerSets], total_rows, n_head, n_kv,
                                          kSwaWin, kSwaRing, base_ns, 0, base_ps, scale, true, true);
                    },
                    [&](int it) {
                        v4_dispatch_batch(s, pipes, pipes.v4_batch, 64, d_q, d_qpack, d_part, d_out_b,
                                          slot_sets[it % kLayerSets], total_rows, n_head, n_kv,
                                          kSwaWin, kSwaRing, v4_ns, 0, v4_ps, scale, true, true);
                    });
                const auto [kern_base, kern_v4] = bench_ab_median_ms(
                    s, /*warmup=*/13, /*iters=*/78,
                    [&](int it) {
                        v4_dispatch_batch(s, pipes, pipes.base_batch, 32, d_q, d_qpack, d_part, d_out_a,
                                          slot_sets[it % kLayerSets], total_rows, n_head, n_kv,
                                          kSwaWin, kSwaRing, base_ns, 0, base_ps, scale, false, false);
                    },
                    [&](int it) {
                        v4_dispatch_batch(s, pipes, pipes.v4_batch, 64, d_q, d_qpack, d_part, d_out_b,
                                          slot_sets[it % kLayerSets], total_rows, n_head, n_kv,
                                          kSwaWin, kSwaRing, v4_ns, 0, v4_ps, scale, false, false);
                    });
                if (first || (full_v4 * 39.0 < out_v4_39l)) {
                    out_base_39l = full_base * 39.0;
                    out_v4_39l = full_v4 * 39.0;
                    first = false;
                }
                std::printf("    V4(ns=%2d, TGs=%3d) Full: base=%6.3f (%5.2f/39L) | V4=%6.3f (%5.2f/39L) | %.3fx (saved %+.2f ms/st) | Kern: %.3fx\n",
                            v4_ns, C * n_kv * v4_ns,
                            full_base, full_base * 39.0, full_v4, full_v4 * 39.0,
                            full_base / std::max(full_v4, 1e-9), (full_base - full_v4) * 39.0,
                            kern_base / std::max(kern_v4, 1e-9));
            }
        };

        std::printf("\n--- 2) Batched SWA 39L Cold-Pool (13 layer sets x C slots x W=2048/ring=6144) ---\n");
        const int v4_ns_8 = p::metal_muse_attn_batch_pick_devq_splits_for_test(8, n_kv, 1, 2051, 32, cores);
        bench_swa_batch("8x32k SWA 39L", 8, {v4_ns_8, 2, 5}, swa8_base_39l, swa8_v4_39l);
        const int v4_ns_4 = p::metal_muse_attn_batch_pick_devq_splits_for_test(4, n_kv, 1, 2051, 32, cores);
        bench_swa_batch("4x32k SWA 39L", 4, {v4_ns_4, 5, 8, 10}, swa4_base_39l, swa4_v4_39l);
    }

    // ---- Phase 3: solo_4k SWA 39L Cold Pool (39 distinct pools x ring=6144; active 43.4 MiB > 1.8x SLC) ----
    {
        constexpr int kSwaWin = 2048;
        constexpr int kSwaRing = 6144;
        constexpr int kPools = 39;
        constexpr int rows = 16;
        constexpr int64_t pos0 = 5000;

        std::vector<std::unique_ptr<KvPool>> s_pools;
        s_pools.reserve(kPools);
        s_pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kSwaRing, n_kv));
        fill_fast_q8_template(*s_pools[0], 0x2027010301ULL);
        for (int i = 1; i < kPools; ++i) {
            s_pools.push_back(std::make_unique<KvPool>(p::MuseKvFmt::Q8_0, kSwaRing, n_kv));
            clone_q8_pool_to(*s_pools[0], *s_pools[i]);
        }

        const auto h_q = rand_vec(size_t(rows) * size_t(n_head) * size_t(kHd), rng, -0.45f, 0.45f);
        Buffer d_q(h_q), d_out_a(h_q.size() * sizeof(float)), d_out_b(h_q.size() * sizeof(float));

        const int target_tgs = std::max(cores * 4, 32);
        const int base_tgs_q32 = n_kv * ((rows * gqa + 31) / 32);
        const int base_ns = std::clamp((target_tgs + base_tgs_q32 - 1) / base_tgs_q32, 1, 32);

        // Parity guard before timing (V4_devq vs baseline q32_k32)
        v4_dispatch_solo(s, pipes, pipes.base_solo_tgq, false, 32, 128u, d_q, d_qpack, d_part, d_out_a,
                         *s_pools[0], pos0, rows, n_head, n_kv, kSwaWin, kSwaRing, base_ns, scale, nullptr, nullptr, false, true);
        v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_b,
                         *s_pools[0], pos0, rows, n_head, n_kv, kSwaWin, kSwaRing, 10, scale, nullptr, nullptr, true, true);
        ck(g::stream_synchronize(s));
        const Metrics pm_devq = eval_metrics(d_out_b.read<float>(h_q.size()), d_out_a.read<float>(h_q.size()));
        if (pm_devq.nonfinite != 0 || pm_devq.cos_sim < 0.999999 || pm_devq.max_abs > 5e-4) {
            std::printf("FAIL solo_4k devq parity guard: cos=%.7f max=%.2e nf=%d\n", pm_devq.cos_sim, pm_devq.max_abs, pm_devq.nonfinite);
            ++bad;
        }

        std::printf("\n--- 3) solo_4k SWA 39L Cold-Pool (39x W=%d/ring=%d, R=%d | base=q32k32 ns=%d TGs=%d) ---\n",
                    kSwaWin, kSwaRing, rows, base_ns, base_tgs_q32 * base_ns);

        // V4 DevQ 64x32 (pack_q + Q_TILE=64 devq + join) vs baseline q32_k32
        bool first_devq = true;
        for (int devq_ns : {10, 8, 5}) {
            const auto [b_ms, v_ms] = bench_ab_median_ms(
                s, 39, 117,
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.base_solo_tgq, false, 32, 128u, d_q, d_qpack, d_part, d_out_a,
                                     *s_pools[it % kPools], pos0, rows, n_head, n_kv, kSwaWin, kSwaRing, base_ns, scale, nullptr, nullptr, false, true);
                },
                [&](int it) {
                    v4_dispatch_solo(s, pipes, pipes.v4_solo_devq, true, 64, 128u, d_q, d_qpack, d_part, d_out_b,
                                     *s_pools[it % kPools], pos0, rows, n_head, n_kv, kSwaWin, kSwaRing, devq_ns, scale, nullptr, nullptr, true, true);
                });
            if (first_devq || (v_ms * 39.0 < solo4_v4_devq_39l)) {
                solo4_base_39l = b_ms * 39.0;
                solo4_v4_devq_39l = v_ms * 39.0;
                first_devq = false;
            }
            std::printf("  V4_devq(ns=%2d, TGs=%3d, +pack_q ): base=%6.3f (%5.2f/39L) | V4=%6.3f (%5.2f/39L) | %.3fx (saved %+.2f ms/st)\n",
                        devq_ns, 8 * devq_ns, b_ms, b_ms * 39.0, v_ms, v_ms * 39.0,
                        b_ms / std::max(v_ms, 1e-9), (b_ms - v_ms) * 39.0);
        }
    }

    // ---- Summary (V4_64x32_regsm 13.75 KiB vs Baseline) ----
    const double cow8_sp    = cow8_base_13l / std::max(cow8_v4_13l, 1e-9);
    const double swa8_sp    = swa8_base_39l / std::max(swa8_v4_39l, 1e-9);
    const double cow8_saved = cow8_base_13l - cow8_v4_13l;
    const double swa8_saved = swa8_base_39l - swa8_v4_39l;
    const double comb8_base = cow8_base_13l + swa8_base_39l;
    const double comb8_v4   = cow8_v4_13l + swa8_v4_39l;
    const double comb8_saved = comb8_base - comb8_v4;

    const double comb4_base = cow4_base_13l + swa4_base_39l;
    const double comb4_v4   = cow4_v4_13l + swa4_v4_39l;

    std::printf("\n==========================================================================================\n");
    std::printf(" V4_64x32_regsm Summary (Full Stage = pack_q + attn + join):\n");
    std::printf("   8x32k CoW 13L   : base=%6.2f | V4=%6.2f | %5.3fx | saved %+6.2f ms/st\n",
                cow8_base_13l, cow8_v4_13l, cow8_sp, cow8_saved);
    std::printf("   8x32k SWA 39L   : base=%6.2f | V4=%6.2f | %5.3fx | saved %+6.2f ms/st\n",
                swa8_base_39l, swa8_v4_39l, swa8_sp, swa8_saved);
    std::printf("   8x32k COMBINED  : base=%6.2f -> %6.2f ms/st | %5.3fx | saved %+6.2f ms/st\n",
                comb8_base, comb8_v4, comb8_base / std::max(comb8_v4, 1e-9), comb8_saved);
    std::printf("   4x32k COMBINED  : base=%6.2f -> %6.2f ms/st | %5.3fx | saved %+6.2f ms/st (CoW %+.2f + SWA %+.2f)\n",
                comb4_base, comb4_v4, comb4_base / std::max(comb4_v4, 1e-9), comb4_base - comb4_v4,
                cow4_base_13l - cow4_v4_13l, swa4_base_39l - swa4_v4_39l);
    std::printf("   solo_32k 13L    : base=%6.2f | V4=%6.2f | %5.3fx | saved %+6.2f ms/st\n",
                solo32_base_13l, solo32_v4_13l, solo32_base_13l / std::max(solo32_v4_13l, 1e-9),
                solo32_base_13l - solo32_v4_13l);
    std::printf("   solo_4k SWA 39L : base=%6.2f | V4=%6.2f | %5.3fx | saved %+6.2f ms/st\n",
                solo4_base_39l, solo4_v4_devq_39l, solo4_base_39l / std::max(solo4_v4_devq_39l, 1e-9),
                solo4_base_39l - solo4_v4_devq_39l);
    std::printf("==========================================================================================\n");
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_swa_wrap = false;
    bool do_v4_parity = false;
    bool do_v5_parity = false;
    bool do_v4_gate0 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--bench-swa-wrap") == 0) do_bench_swa_wrap = true;
        else if (std::strcmp(argv[i], "--v4-parity") == 0) do_v4_parity = true;
        else if (std::strcmp(argv[i], "--v5-parity") == 0) do_v5_parity = true;
        else if (std::strcmp(argv[i], "--bench-v4-gate0") == 0) do_v4_gate0 = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    if (!do_bench && !do_bench_swa_wrap && !do_v4_parity && !do_v5_parity && !do_v4_gate0) {
        bad += test_default_off_contract(s);
        bad += test_devq_split_selector();
        bad += test_q8_v3_v1_tier_routing_and_splits();
    }

    p::metal_muse_attn_batch_set_override(1);
    p::metal_muse_kv_cow_set_override(1);

    const auto& topo = md::hw_topo();
    if (!topo.is_apple10) {
        p::metal_muse_attn_batch_devq_set_override(1);
        const bool devq_on_non_a10 = p::metal_muse_attn_batch_devq_enabled();
        const bool devq_probed_non_a10 = p::muse_attn_batch_devq_pipelines_probed();
        p::metal_muse_attn_batch_devq_set_override(-1);
        if (p::metal_muse_attn_batch_enabled() || p::metal_muse_kv_cow_enabled() ||
            devq_on_non_a10 || devq_probed_non_a10) {
            std::printf("FAIL non_apple10: enabled/probed returned true on %s (devq=%d probed=%d)\n",
                        topo.device_name.c_str(), int(devq_on_non_a10), int(devq_probed_non_a10));
            ++bad;
        } else {
            std::printf("SKIP muse_attn_batch_parity: non-Apple10 GPU (%s), fail-closed verified\n",
                        topo.device_name.c_str());
        }
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }

    if (!p::metal_muse_attn_batch_enabled() || !p::metal_muse_kv_cow_enabled()) {
        std::printf("FAIL apple10_enable: expected enabled=true on Apple10 (%s)\n", topo.device_name.c_str());
        ck(g::stream_destroy(s));
        return 1;
    }

    std::mt19937 rng(20261226u);
    if (do_bench_swa_wrap) {
        bad += run_swa_wrap_bench(s, rng);
    } else if (do_v4_gate0) {
        bad += run_v4_gate0_bench(s, rng);
    } else if (do_v4_parity) {
        bad += test_q8_v4_regsm_parity(s, rng);
    } else if (do_v5_parity) {
        bad += test_q8_v5_regcp_parity(s, rng);
    } else if (do_bench) {
        bad += run_gate0_bench(s, rng);
    } else {
        bad += test_q8_v4_warm_preprobe_contract();
        bad += test_invalid_and_capture_guards(s);
        bad += test_kv_store_parity(s, rng);
        bad += test_swa_attention_parity(s, rng);
        bad += test_cow_cascade_parity(s, rng);
        bad += test_flash128_gqa_dkv_parity(s, rng);
        bad += test_cow_pack4_hetero_sfx20(s, rng);
        bad += test_devq_attention_parity(s, rng);
        bad += test_q8_v3_v1_gpu_parity(s);
        bad += test_q8_v4_regsm_parity(s, rng);
        bad += test_q8_v5_regcp_parity(s, rng);
    }

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASSED (poly_muse_attn_batch_parity)\n");
        return 0;
    }
    std::printf("FAILED: %d failure(s)\n", bad);
    return 1;
}
