// metal/poly_tests/muse_attn_batch_parity.cpp - L1 Parity + Gate 0 G0-3 Microbench for
// Apple10 Metal 4 MPP Batched Multi-Slot Attention, Fused Batched K+V Store, and
// 13L Global 2-Segment CoW Cascade Attention (fp16 / q8_0 / nvfp4, head_dim == 128).
//
// Usage:
//   ./poly_muse_attn_batch_parity                   # Full L1 parity suite (CTest)
//   ./poly_muse_attn_batch_parity --bench           # Gate 0 G0-3 Muse 30B 52L microbenchmark
//   ./poly_muse_attn_batch_parity --bench-swa-wrap  # Wrapped-ring SWA Q8_0 Flash-128 DKV microbenchmark
#include "test_utils.hpp"
#include "../src/poly/attn_q8_mpp.hpp"
#include "../src/poly/attn_q8_mpp_msl.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/muse_attn_batch_a10.hpp"
#include "../src/poly/muse_attn_batch_a10_msl.hpp"
#include "../src/poly/muse_attn_q8_v3_msl.hpp"
#include "../src/poly/pipeline_cache.hpp"
#include "poly_tree.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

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
            p::attn_q8_mpp_v3_pipelines_probed()) {
            std::printf("FAIL default_off: pipelines were probed while OFF (batch=%d cow_v3=%d solo_v3=%d)\n",
                        int(p::muse_attn_batch_pipelines_probed()),
                        int(p::muse_attn_q8_v3_pipelines_probed()),
                        int(p::attn_q8_mpp_v3_pipelines_probed()));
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
            p::muse_attn_batch_scratch_allocated_bytes() != 0) {
            std::printf("FAIL default_off: calls while OFF triggered dispatch/probe/alloc (r=%d,%d,%d probed=%d,%d,%d bytes=%zu)\n",
                        int(r1), int(r2), int(r3), int(p::muse_attn_batch_pipelines_probed()),
                        int(p::muse_attn_q8_v3_pipelines_probed()), int(p::attn_q8_mpp_v3_pipelines_probed()),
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
                p::muse_attn_batch_pipelines_probed() || p::muse_attn_batch_scratch_allocated_bytes() != 0) {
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
                p::muse_attn_batch_pipelines_probed() || p::muse_attn_batch_scratch_allocated_bytes() != 0) {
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
    auto make_topo = [](bool a10, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = false;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };

    const auto pro_20c_64g   = make_topo(true,  17, 20,  64);
    const auto ultra_64c_256 = make_topo(true,  17, 64, 256);
    const auto m5_10c_16g    = make_topo(true,  17, 10,  16);
    const auto m5_8c_16g     = make_topo(true,  17,  8,  16);
    const auto max_36c_128g  = make_topo(true,  17, 36, 128);
    const auto m3_10c_24g    = make_topo(false, 15, 10,  24);
    const auto m4_10c_16g    = make_topo(false, 16, 10,  16);

    auto chk_cow = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                       p::MuseKvFmt fmt, bool devq, int gqa, int q_tiles, int64_t pfx_len, int max_s,
                       p::MuseCowPfxQ8Kernel exp_k, int exp_s) {
        const auto got = p::plan_muse_cow_pfx_q8(topo, autotune, force_m3, fmt, devq, gqa,
                                                 /*n_kv=*/2, q_tiles, pfx_len, max_s);
        if (got.kernel != exp_k || got.splits != exp_s) {
            std::printf("FAIL cow_plan(%s): got(k=%d s=%d) expected(k=%d s=%d)\n",
                        lbl, int(got.kernel), got.splits, int(exp_k), exp_s);
            ++bad;
        }
    };

    auto chk_solo = [&](const char* lbl, const md::MetalHwTopo& topo, bool autotune, bool force_m3,
                        int q_tiles, int gqa, int64_t keys, int max_buf,
                        p::SoloAttnQ8DevqKernel exp_k, int exp_s) {
        const auto got = p::plan_solo_attn_q8_devq(topo, autotune, force_m3,
                                                   /*n_kv=*/2, q_tiles, gqa, keys, max_buf);
        if (got.kernel != exp_k || got.splits != exp_s) {
            std::printf("FAIL solo_plan(%s): got(k=%d s=%d) expected(k=%d s=%d)\n",
                        lbl, int(got.kernel), got.splits, int(exp_k), exp_s);
            ++bad;
        }
    };

    constexpr auto kCowBase = p::MuseCowPfxQ8Kernel::Baseline_64x64;
    constexpr auto kCowV3   = p::MuseCowPfxQ8Kernel::V3_64x32_16k;
    constexpr auto kCowV1   = p::MuseCowPfxQ8Kernel::V1_64x64_PrefetchV;
    constexpr auto kSolBase = p::SoloAttnQ8DevqKernel::Baseline_64x64;
    constexpr auto kSolV3   = p::SoloAttnQ8DevqKernel::V3_64x32_16k;
    constexpr auto kSolV1   = p::SoloAttnQ8DevqKernel::V1_64x64_PrefetchV;
    constexpr auto kQ8      = p::MuseKvFmt::Q8_0;

    // 1) Verified Apple10 Pro 20c/64G -> V3_64x32_16k + core-scaled splits
    chk_cow("pro20_4x32k",        pro_20c_64g,   true,  false, kQ8, true,  16, 6, 26410, 32, kCowV3,    6);
    chk_cow("pro20_8x32k",        pro_20c_64g,   true,  false, kQ8, true,  16, 8, 26410, 32, kCowV3,    5);
    chk_solo("pro20_solo32k",     pro_20c_64g,   true,  false,                 3, 16, 26410, 63, kSolV3, 12);

    // 2) Verified Apple10 Ultra 64c/256G -> V1_64x64_PrefetchV + core-scaled splits
    chk_cow("ultra64_4x32k",      ultra_64c_256, true,  false, kQ8, true,  16, 6, 26410, 32, kCowV1,   16);
    chk_cow("ultra64_8x32k",      ultra_64c_256, true,  false, kQ8, true,  16, 8, 26410, 32, kCowV1,   16);
    chk_cow("ultra64_small_qt2",  ultra_64c_256, true,  false, kQ8, true,  16, 2, 26410, 32, kCowV1,   32);
    chk_solo("ultra64_solo32k",   ultra_64c_256, true,  false,                 3, 16, 26410, 63, kSolV1, 24);

    // 3) Unmeasured tiers MUST stay 100% byte-identical to baseline
    chk_cow("m5_10c_16g_4x32k",   m5_10c_16g,    true,  false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_cow("m5_10c_16g_8x32k",   m5_10c_16g,    true,  false, kQ8, true,  16, 8, 26410, 32, kCowBase, 16);
    chk_solo("m5_10c_16g_solo",   m5_10c_16g,    true,  false,                 3, 16, 26410, 63, kSolBase, 7);
    chk_cow("m5_8c_16g_4x32k",    m5_8c_16g,     true,  false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("m5_8c_16g_solo",    m5_8c_16g,     true,  false,                 3, 16, 26410, 63, kSolBase, 6);
    chk_cow("max36c_4x32k",       max_36c_128g,  true,  false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("max36c_solo",       max_36c_128g,  true,  false,                 3, 16, 26410, 63, kSolBase, 24);
    chk_cow("m3_10c_24g_4x32k",   m3_10c_24g,    true,  false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("m3_10c_24g_solo",   m3_10c_24g,    true,  false,                 3, 16, 26410, 63, kSolBase, 7);
    chk_cow("m4_10c_16g_4x32k",   m4_10c_16g,    true,  false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("m4_10c_16g_solo",   m4_10c_16g,    true,  false,                 3, 16, 26410, 63, kSolBase, 7);

    // 4) AUTOTUNE=0 and FORCE_M3=1 on verified tiers MUST revert to exact baseline
    chk_cow("pro20_auto0_4x32k",  pro_20c_64g,   false, false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_cow("pro20_auto0_8x32k",  pro_20c_64g,   false, false, kQ8, true,  16, 8, 26410, 32, kCowBase, 16);
    chk_cow("pro20_fm3_4x32k",    pro_20c_64g,   true,  true,  kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("pro20_auto0_solo",  pro_20c_64g,   false, false,                 3, 16, 26410, 63, kSolBase, 14);
    chk_solo("pro20_fm3_solo",    pro_20c_64g,   true,  true,                  3, 16, 26410, 63, kSolBase, 14);
    chk_cow("ultra64_auto0_4x32k",ultra_64c_256, false, false, kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_cow("ultra64_fm3_4x32k",  ultra_64c_256, true,  true,  kQ8, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_solo("ultra64_auto0_solo",ultra_64c_256, false, false,                 3, 16, 26410, 63, kSolBase, 40);
    chk_solo("ultra64_fm3_solo",  ultra_64c_256, true,  true,                  3, 16, 26410, 63, kSolBase, 40);

    // 5) Non-GQA-16, non-Q8_0, and !devq MUST stay baseline with zero leakage
    chk_cow("pro20_fp16",         pro_20c_64g,   true,  false, p::MuseKvFmt::Fp16,  true,  16, 6, 26410, 32, kCowBase, 22);
    chk_cow("pro20_nvfp4",        pro_20c_64g,   true,  false, p::MuseKvFmt::Nvfp4, true,  16, 6, 26410, 32, kCowBase, 22);
    chk_cow("pro20_non_devq",     pro_20c_64g,   true,  false, kQ8,                 false, 16, 6, 26410, 32, kCowBase, 22);
    chk_cow("pro20_gqa8",         pro_20c_64g,   true,  false, kQ8,                 true,   8, 6, 26410, 32, kCowBase, 22);
    chk_solo("pro20_gqa8_solo",   pro_20c_64g,   true,  false,                              3,  8, 26410, 63, kSolBase, 14);
    chk_solo("ultra64_gqa8_solo", ultra_64c_256, true,  false,                              3,  8, 26410, 63, kSolBase, 40);

    if (p::muse_attn_q8_v3_pipelines_probed() || p::attn_q8_mpp_v3_pipelines_probed()) {
        std::printf("FAIL tier_routing_and_splits: pure host check probed GPU pipelines\n");
        ++bad;
    }
    if (bad == 0) {
        std::printf("PASS q8_v3_v1_tier_routing_and_splits: Pro20/Ultra64/M5-16G/Max36/M3/M4/AUTOTUNE=0/FORCE_M3=1 exact\n");
    }
    return bad;
}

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

    // ---- Part B: Production try_attend_128_q8_mpp (Pro V3 vs Ultra V1 vs B0 Baseline vs CPU FP64) ----
    // Covers odd tail L=4266 (>4096, mod64=42, mod32=10), full Muse L=26410, SWA+ring wraparound,
    // captured `at != nullptr`, and branching Tree16 (`d_tree16 != nullptr` + sibling isolation).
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

        // B1) Odd-tail L = 4266 (eager + captured `at`), R in {5, 12} vs CPU FP64 & B0
        {
            constexpr int kL4266 = 4266;
            KvPool kv4266(p::MuseKvFmt::Q8_0, kL4266, n_kv);
            fill_spiky_q8(kv4266, 0x2026123102ULL);
            for (int rows : {5, 12}) {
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
                    std::snprintf(lbl, sizeof(lbl), "solo_V3_L4266_R%d_%s", rows, use_at ? "at" : "eager");
                    check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, ref, "CPU");
                    check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0,  "B0");
                    std::snprintf(lbl, sizeof(lbl), "solo_V1_L4266_R%d_%s", rows, use_at ? "at" : "eager");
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
            check_det3_and_metrics("solo_V3_SWA4096_wrap_R12", v3_0, v3_1, v3_2, ref, "CPU");
            check_det3_and_metrics("solo_V3_SWA4096_wrap_R12", v3_0, v3_1, v3_2, b0,  "B0");
            check_det3_and_metrics("solo_V1_SWA4096_wrap_R12", v1_0, v1_1, v1_2, ref, "CPU");
            check_det3_and_metrics("solo_V1_SWA4096_wrap_R12", v1_0, v1_1, v1_2, b0,  "B0");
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
            check_det3_and_metrics("solo_V3_tree16_pos4200_R16", v3_0, v3_1, v3_2, b0, "B0");
            check_det3_and_metrics("solo_V1_tree16_pos4200_R16", v1_0, v1_1, v1_2, b0, "B0");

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
            std::printf("%s Q8V3V1 tree16 sibling isolation: V3(a=%.8f b=%.4f) V1(a=%.8f b=%.4f)\n",
                        iso_ok ? "PASS" : "FAIL", max_a_v3, max_b_v3, max_a_v1, max_b_v1);
            if (!iso_ok) ++bad;
        }

        // B4) Full Muse 32K solo_32k L = 26410 (R in {5, 12}) vs B0 + 3x determinism
        {
            constexpr int kL26410 = 26410;
            KvPool kv26410(p::MuseKvFmt::Q8_0, kL26410, n_kv);
            fill_spiky_q8(kv26410, 0x2026123105ULL);
            for (int rows : {5, 12}) {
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
                std::snprintf(lbl, sizeof(lbl), "solo_V3_L26410_R%d", rows);
                check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0, "B0");
                std::snprintf(lbl, sizeof(lbl), "solo_V1_L26410_R%d", rows);
                check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, b0, "B0");
            }
        }
    }

    // ---- Part C: Production metal_muse_batch_attend_only CoW Cascade (Pro V3 vs Ultra V1 vs B0 vs CPU) ----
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
            std::snprintf(lbl, sizeof(lbl), "prod_V3_%s", cc.name);
            check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, b0, "B0");
            std::snprintf(lbl, sizeof(lbl), "prod_V1_%s", cc.name);
            check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, b0, "B0");

            if (cc.check_cpu) {
                std::vector<float> ref(h_q.size(), 0.0f);
                for (int i = 0; i < cc.C; ++i) {
                    cpu_ref_attend_slot(h_q, &pfx, sfx[i].get(), slots[i], n_head, n_kv, scale, 0, 0, ref);
                }
                std::snprintf(lbl, sizeof(lbl), "prod_V3_%s", cc.name);
                check_det3_and_metrics(lbl, v3_0, v3_1, v3_2, ref, "CPU");
                std::snprintf(lbl, sizeof(lbl), "prod_V1_%s", cc.name);
                check_det3_and_metrics(lbl, v1_0, v1_1, v1_2, ref, "CPU");
            }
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

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_swa_wrap = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--bench-swa-wrap") == 0) do_bench_swa_wrap = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    if (!do_bench && !do_bench_swa_wrap) {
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
    } else if (do_bench) {
        bad += run_gate0_bench(s, rng);
    } else {
        bad += test_invalid_and_capture_guards(s);
        bad += test_kv_store_parity(s, rng);
        bad += test_swa_attention_parity(s, rng);
        bad += test_cow_cascade_parity(s, rng);
        bad += test_flash128_gqa_dkv_parity(s, rng);
        bad += test_cow_pack4_hetero_sfx20(s, rng);
        bad += test_devq_attention_parity(s, rng);
        bad += test_q8_v3_v1_gpu_parity(s);
    }

    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL PASSED (poly_muse_attn_batch_parity)\n");
        return 0;
    }
    std::printf("FAILED: %d failure(s)\n", bad);
    return 1;
}
