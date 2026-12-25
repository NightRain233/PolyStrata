// metal/poly_tests/dense_i8_wcache_parity.cpp - Policy, 0-ULP parity, cross-layer persistence,
// invalidation, cross-stream safety, arena-full fallback, and 30L microbenchmark for the opt-in
// STRATA_METAL_DENSE_I8_WCACHE=1 persistent dense INT8 W_i8 dequant cache.
#include "test_utils.hpp"
#include "../src/poly/gr_mpp_i8.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "mmq.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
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
#include <string>
#include <string_view>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

std::vector<uint8_t> quantize_q8_0(int nr, int nc, const std::vector<float>& wf) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t wb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, nc, nr);
    std::vector<uint8_t> packed(wb);
    std::vector<float> imp(size_t(nc), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), packed.data(), 0, nr, nc, imp.data());
    return packed;
}

int check_bit_exact(const std::vector<float>& got, const std::vector<float>& want, const char* label) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), want.size());
        return 1;
    }
    size_t diffs = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &got[i], 4);
        std::memcpy(&ub, &want[i], 4);
        if (ua != ub) {
            ++diffs;
            const double d = std::abs(double(got[i]) - double(want[i]));
            if (!std::isfinite(d)) max_abs = d;
            else if (std::isfinite(max_abs)) max_abs = std::max(max_abs, d);
        }
    }
    std::printf("%s %s: bit_diffs=%zu max_abs=%.1e\n",
                diffs == 0 ? "PASS" : "FAIL", label, diffs, max_abs);
    return diffs == 0 ? 0 : 1;
}

struct TestStateGuard {
    ~TestStateGuard() {
        md::metal_dense_i8_wcache_clear();
        md::metal_dense_i8_wcache_set_override(-1);
        md::set_dense_i8_r256_opt_for_test(-1);
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
        md::set_dense_i8_mode(-1);
        md::set_prefill_a10_for_test(-1, -1, false);
        p::metal_prefill_a10_gr_set_override(-1);
        p::metal_gr_prefill_i8_set_override(-1);
        p::metal_gr_prefill_i8_v2_set_override(-1);
        md::set_hw_topo_override_for_test(nullptr);
    }
};

md::MetalHwTopo make_topo(bool is_apple10, int gpu_gen, int gpu_cores, uint64_t ram_gib) {
    md::MetalHwTopo t{};
    t.is_apple10 = is_apple10;
    t.gpu_gen = gpu_gen;
    t.gpu_cores = gpu_cores;
    t.host_ram_bytes = ram_gib << 30;
    t.working_set_bytes = ram_gib << 30;
    t.device_name = is_apple10 ? "synthetic-apple10" : "synthetic-apple9";
    return t;
}

int test_policy() {
    int bad = 0;
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();

    const char* env_raw = std::getenv("STRATA_METAL_DENSE_I8_WCACHE");
    if (!env_raw || !*env_raw) {
        const auto td = md::metal_tier_defaults_now();
        const bool expect_wcache = td.dense_i8_wcache &&
                                   md::hw_topo().is_apple10 &&
                                   md::hw_topo().host_ram_bytes >= (uint64_t(96) << 30);
        if (md::metal_dense_i8_wcache_enabled() != expect_wcache) {
            std::printf("FAIL policy: STRATA_METAL_DENSE_I8_WCACHE default mismatch (got=%d exp=%d)\n",
                        int(md::metal_dense_i8_wcache_enabled()), int(expect_wcache));
            ++bad;
        }
        md::set_metal_autotune_override_for_test(0);
        if (md::metal_dense_i8_wcache_enabled()) {
            std::printf("FAIL policy: STRATA_METAL_DENSE_I8_WCACHE autotune=0 must roll back to OFF\n");
            ++bad;
        }
        md::set_metal_autotune_override_for_test(-1);
        const md::DqCacheStats st = md::metal_dense_i8_wcache_stats();
        if (st.arena_bytes != 0 || st.active) {
            std::printf("FAIL policy: policy check allocated arena_bytes=%zu active=%d\n",
                        st.arena_bytes, int(st.active));
            ++bad;
        }
    }

    const md::MetalHwTopo a10_64g = make_topo(true, 17, 32, 64);
    const md::MetalHwTopo a10_96g = make_topo(true, 17, 32, 96);
    const md::MetalHwTopo a10_128g = make_topo(true, 17, 40, 128);
    const md::MetalHwTopo a9_128g = make_topo(false, 16, 16, 128);

    md::metal_dense_i8_wcache_set_override(1);

    md::set_hw_topo_override_for_test(&a10_64g);
    if (md::metal_dense_i8_wcache_enabled()) {
        std::printf("FAIL policy: override=1 must fail closed on Apple10 64 GiB\n");
        ++bad;
    }

    md::set_hw_topo_override_for_test(&a9_128g);
    if (md::metal_dense_i8_wcache_enabled()) {
        std::printf("FAIL policy: override=1 must fail closed on non-Apple10 128 GiB\n");
        ++bad;
    }

    md::set_hw_topo_override_for_test(&a10_96g);
    if (!md::metal_dense_i8_wcache_enabled()) {
        std::printf("FAIL policy: override=1 must enable on Apple10 96 GiB\n");
        ++bad;
    }

    md::set_hw_topo_override_for_test(&a10_128g);
    if (!md::metal_dense_i8_wcache_enabled()) {
        std::printf("FAIL policy: override=1 must enable on Apple10 128 GiB\n");
        ++bad;
    }

    md::metal_dense_i8_wcache_set_override(0);
    if (md::metal_dense_i8_wcache_enabled()) {
        std::printf("FAIL policy: override=0 must disable on Apple10 128 GiB\n");
        ++bad;
    }

    const md::DqCacheStats st_after = md::metal_dense_i8_wcache_stats();
    if (st_after.arena_bytes != 0 || st_after.used_bytes != 0 || st_after.active) {
        std::printf("FAIL policy: policy checks must allocate 0 bytes (arena=%zu used=%zu active=%d)\n",
                    st_after.arena_bytes, st_after.used_bytes, int(st_after.active));
        ++bad;
    }

    md::set_hw_topo_override_for_test(nullptr);
    md::metal_dense_i8_wcache_set_override(-1);

    // R256_OPT tier-aware policy gate & autotune=0 rollback
    const char* r256_env = std::getenv("STRATA_METAL_DENSE_I8_R256_OPT");
    if (!r256_env || !*r256_env) {
        const bool expect_r256 = md::metal_tier_defaults_now().dense_i8_r256_opt;
        if (md::metal_dense_i8_r256_opt_enabled() != expect_r256) {
            std::printf("FAIL policy: STRATA_METAL_DENSE_I8_R256_OPT default mismatch (got=%d exp=%d)\n",
                        int(md::metal_dense_i8_r256_opt_enabled()), int(expect_r256));
            ++bad;
        }
        md::set_metal_autotune_override_for_test(0);
        if (md::metal_dense_i8_r256_opt_enabled()) {
            std::printf("FAIL policy: STRATA_METAL_DENSE_I8_R256_OPT autotune=0 must roll back to OFF\n");
            ++bad;
        }
        md::set_metal_autotune_override_for_test(-1);
    }
    md::set_dense_i8_r256_opt_for_test(1);
    if (!md::metal_dense_i8_r256_opt_enabled()) {
        std::printf("FAIL policy: set_dense_i8_r256_opt_for_test(1) did not enable\n");
        ++bad;
    }
    md::set_dense_i8_r256_opt_for_test(0);
    if (md::metal_dense_i8_r256_opt_enabled()) {
        std::printf("FAIL policy: set_dense_i8_r256_opt_for_test(0) did not disable\n");
        ++bad;
    }
    md::set_dense_i8_r256_opt_for_test(-1);

    // Internal lookup_or_alloc helper must fail-closed with 0B allocated on <96GiB & non-Apple10
    md::metal_dense_i8_wcache_set_override(1);
    int dummy_w = 0;
    bool dummy_hit = true;
    md::set_hw_topo_override_for_test(&a10_64g);
    if (md::metal_persistent_wcache_lookup_or_alloc(
            reinterpret_cast<void*>(0x1), &dummy_w, 8, 8192, 256, 3, 2129920, 2228224, dummy_hit) != nullptr ||
        dummy_hit) {
        std::printf("FAIL policy: helper must return nullptr on Apple10 64 GiB\n");
        ++bad;
    }
    md::set_hw_topo_override_for_test(&a9_128g);
    if (md::metal_persistent_wcache_lookup_or_alloc(
            reinterpret_cast<void*>(0x1), &dummy_w, 8, 8192, 256, 3, 2129920, 2228224, dummy_hit) != nullptr ||
        dummy_hit) {
        std::printf("FAIL policy: helper must return nullptr on non-Apple10 128 GiB\n");
        ++bad;
    }
    const md::DqCacheStats st_helper = md::metal_dense_i8_wcache_stats();
    if (st_helper.arena_bytes != 0 || st_helper.used_bytes != 0 || st_helper.active) {
        std::printf("FAIL policy: helper policy checks allocated arena=%zu used=%zu active=%d\n",
                    st_helper.arena_bytes, st_helper.used_bytes, int(st_helper.active));
        ++bad;
    }
    md::set_hw_topo_override_for_test(nullptr);
    md::metal_dense_i8_wcache_set_override(-1);

    std::printf("%s policy gate (default OFF, fail-closed <96GiB & non-Apple10, 0B allocated)\n",
                bad == 0 ? "PASS" : "FAIL");
    return bad;
}

int test_shape(p::Mmq& mmq, g::Stream stream, int nr, int nc, int rows, bool k8, int mode,
               const char* tag) {
    int bad = 0;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f,
                                0x3000ULL + uint64_t(nr) * 37ULL + uint64_t(nc) * 13ULL + uint64_t(k8));
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f,
                               0x4000ULL + uint64_t(rows) * 19ULL + uint64_t(nc));

    Buffer dw(packed.size());
    dw.put(packed.data(), packed.size());
    if (k8) {
        p::repack_q8_0_to_k8_inplace_gpu(dw.ptr, nc, nr, stream);
        ck(g::stream_synchronize(stream));
        p::metal_planar_pack_register(dw.ptr, packed.size(), p::PlanarPackFormat::Q8_0_K8, nc, nr);
    }
    struct UnregGuard {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool active = false;
        ~UnregGuard() {
            if (active) p::metal_planar_pack_unregister_range(ptr, bytes);
        }
    } unreg{dw.ptr, packed.size(), k8};

    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(mode, /*force_non_a10=*/true, /*min_n=*/1, /*min_k=*/512, /*max_k=*/0);

    // Reference: wcache=0
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(0);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref = out.read(size_t(rows) * size_t(nr));

    // Cold miss: wcache=1
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto cold = out.read(size_t(rows) * size_t(nr));
    const md::DqCacheStats st_cold = md::metal_dense_i8_wcache_stats();
    if (st_cold.misses != 1 || st_cold.hits != 0) {
        std::printf("FAIL %s cold stats: misses=%llu hits=%llu (expected 1, 0)\n",
                    tag, (unsigned long long) st_cold.misses, (unsigned long long) st_cold.hits);
        ++bad;
    }
    char label[128];
    std::snprintf(label, sizeof(label), "%s cold vs ref", tag);
    bad += check_bit_exact(cold, ref, label);

    // Warm hit: wcache=1
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto warm = out.read(size_t(rows) * size_t(nr));
    const md::DqCacheStats st_warm = md::metal_dense_i8_wcache_stats();
    if (st_warm.misses != 1 || st_warm.hits != 1) {
        std::printf("FAIL %s warm stats: misses=%llu hits=%llu (expected 1, 1)\n",
                    tag, (unsigned long long) st_warm.misses, (unsigned long long) st_warm.hits);
        ++bad;
    }
    std::snprintf(label, sizeof(label), "%s warm vs ref", tag);
    bad += check_bit_exact(warm, ref, label);
    return bad;
}

int test_cross_layer_persistence(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    constexpr int kLayers = 4;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x5100ULL);
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    std::vector<std::unique_ptr<Buffer>> weights;
    std::vector<std::vector<float>> step1_outs(kLayers);
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    for (int l = 0; l < kLayers; ++l) {
        const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x5200ULL + uint64_t(l) * 101ULL);
        const auto packed = quantize_q8_0(nr, nc, wf);
        auto b = std::make_unique<Buffer>(packed.size());
        b->put(packed.data(), packed.size());
        weights.push_back(std::move(b));
    }

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);

    // Step 1: populate across begin_layer / end_read cycles.
    for (int l = 0; l < kLayers; ++l) {
        p::dq_cache_begin_layer(stream);
        mmq.mul(weights[l]->ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
        p::dq_cache_end_read(stream);
        ck(g::stream_synchronize(stream));
        step1_outs[l] = out.read(size_t(rows) * size_t(nr));
    }
    const md::DqCacheStats st1 = md::metal_dense_i8_wcache_stats();
    if (st1.misses != uint64_t(kLayers) || st1.hits != 0) {
        std::printf("FAIL cross-layer step1: misses=%llu hits=%llu (expected %d, 0)\n",
                    (unsigned long long) st1.misses, (unsigned long long) st1.hits, kLayers);
        ++bad;
    }

    // Step 2: must hit all 4 entries after LayerDqCache end_read cleared layer state.
    for (int l = 0; l < kLayers; ++l) {
        p::dq_cache_begin_layer(stream);
        mmq.mul(weights[l]->ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
        p::dq_cache_end_read(stream);
        ck(g::stream_synchronize(stream));
        char label[96];
        std::snprintf(label, sizeof(label), "cross-layer L%d step2 vs step1", l);
        bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), step1_outs[l], label);
    }
    const md::DqCacheStats st2 = md::metal_dense_i8_wcache_stats();
    if (st2.misses != uint64_t(kLayers) || st2.hits != uint64_t(kLayers)) {
        std::printf("FAIL cross-layer step2: misses=%llu hits=%llu (expected %d, %d)\n",
                    (unsigned long long) st2.misses, (unsigned long long) st2.hits, kLayers, kLayers);
        ++bad;
    }
    p::dq_cache_free(stream);
    return bad;
}

int test_fmt_no_alias(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x6100ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x6200ULL);
    Buffer dw(packed.size());
    dw.put(packed.data(), packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(0);
    md::set_dense_i8_mode(1, /*force_non_a10=*/true, 1, 512, 0);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref_k256 = out.read(size_t(rows) * size_t(nr));

    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);

    // Populate fmt=1 (INT8_ROW), then query same weight pointer with fmt=2 (INT8_K256).
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    md::set_dense_i8_mode(1, /*force_non_a10=*/true, 1, 512, 0);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto got_k256 = out.read(size_t(rows) * size_t(nr));
    const md::DqCacheStats st = md::metal_dense_i8_wcache_stats();
    if (st.misses != 2 || st.hits != 0) {
        std::printf("FAIL fmt no-alias: misses=%llu hits=%llu (expected 2, 0)\n",
                    (unsigned long long) st.misses, (unsigned long long) st.hits);
        ++bad;
    }
    bad += check_bit_exact(got_k256, ref_k256, "fmt no-alias row->k256 vs ref");
    return bad;
}

int test_invalidate_and_clear(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto wf1 = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x7100ULL);
    const auto wf2 = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x7200ULL);
    const auto packed1 = quantize_q8_0(nr, nc, wf1);
    const auto packed2 = quantize_q8_0(nr, nc, wf2);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x7300ULL);

    Buffer dw(packed1.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);

    // Reference for wf2 with wcache=0.
    dw.put(packed2.data(), packed2.size());
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(0);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref2 = out.read(size_t(rows) * size_t(nr));

    // Populate with wf1, warm hit.
    dw.put(packed1.data(), packed1.size());
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st_pre = md::metal_dense_i8_wcache_stats();
    if (st_pre.misses != 1 || st_pre.hits != 1) {
        std::printf("FAIL invalidate pre: misses=%llu hits=%llu (expected 1, 1)\n",
                    (unsigned long long) st_pre.misses, (unsigned long long) st_pre.hits);
        ++bad;
    }

    // Mutate in place + partial-range invalidate in middle of buffer.
    dw.put(packed2.data(), packed2.size());
    const uint8_t* mid = static_cast<const uint8_t*>(dw.ptr) + packed2.size() / 2;
    md::metal_dense_i8_wcache_invalidate_range(mid, 1);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st_post = md::metal_dense_i8_wcache_stats();
    if (st_post.misses != 2 || st_post.hits != 1) {
        std::printf("FAIL invalidate post: misses=%llu hits=%llu (expected 2, 1)\n",
                    (unsigned long long) st_post.misses, (unsigned long long) st_post.hits);
        ++bad;
    }
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref2, "invalidate_range partial overlap vs ref2");

    // clear() resets entries so next call misses and recomputes exact ref2.
    md::metal_dense_i8_wcache_clear();
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st_clr = md::metal_dense_i8_wcache_stats();
    if (st_clr.misses != 3 || st_clr.hits != 1) {
        std::printf("FAIL clear post: misses=%llu hits=%llu (expected 3, 1)\n",
                    (unsigned long long) st_clr.misses, (unsigned long long) st_clr.hits);
        ++bad;
    }
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref2, "clear recompute vs ref2");

    // repack_q8_0_to_k8_inplace_gpu must invalidate the Q8_0 entry at dw.ptr.
    md::metal_dense_i8_wcache_set_override(0);
    Buffer dw_k8_ref(packed2.size());
    dw_k8_ref.put(packed2.data(), packed2.size());
    p::repack_q8_0_to_k8_inplace_gpu(dw_k8_ref.ptr, nc, nr, stream);
    ck(g::stream_synchronize(stream));
    p::metal_planar_pack_register(dw_k8_ref.ptr, packed2.size(), p::PlanarPackFormat::Q8_0_K8, nc, nr);
    mmq.mul(dw_k8_ref.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref_k8 = out.read(size_t(rows) * size_t(nr));
    p::metal_planar_pack_unregister_range(dw_k8_ref.ptr, packed2.size());

    md::metal_dense_i8_wcache_set_override(1);
    p::repack_q8_0_to_k8_inplace_gpu(dw.ptr, nc, nr, stream);
    ck(g::stream_synchronize(stream));
    p::metal_planar_pack_register(dw.ptr, packed2.size(), p::PlanarPackFormat::Q8_0_K8, nc, nr);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st_repack = md::metal_dense_i8_wcache_stats();
    p::metal_planar_pack_unregister_range(dw.ptr, packed2.size());
    if (st_repack.misses != 4 || st_repack.hits != 1) {
        std::printf("FAIL repack invalidate: misses=%llu hits=%llu (expected 4, 1)\n",
                    (unsigned long long) st_repack.misses, (unsigned long long) st_repack.hits);
        ++bad;
    }
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref_k8, "repack_k8 invalidate vs ref_k8");
    return bad;
}

int test_cross_stream(p::Mmq& mmq, g::Stream s1, g::Stream s2) {
    int bad = 0;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x8100ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x8200ULL);

    Buffer dw(packed.size());
    dw.put(packed.data(), packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out1(size_t(rows) * size_t(nr) * sizeof(float));
    Buffer out2(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, s1);
    ck(g::stream_synchronize(s1));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);

    // Populate on s1.
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out1.as(), nr, s1);
    ck(g::stream_synchronize(s1));
    const auto ref = out1.read(size_t(rows) * size_t(nr));

    // Query on s2: must NOT hit s1's entry (falls back cleanly to dq_store).
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out2.as(), nr, s2);
    ck(g::stream_synchronize(s2));
    const md::DqCacheStats st_s2 = md::metal_dense_i8_wcache_stats();
    if (st_s2.misses != 1 || st_s2.hits != 0) {
        std::printf("FAIL cross-stream s2: misses=%llu hits=%llu (expected 1, 0)\n",
                    (unsigned long long) st_s2.misses, (unsigned long long) st_s2.hits);
        ++bad;
    }
    bad += check_bit_exact(out2.read(size_t(rows) * size_t(nr)), ref, "cross-stream s2 fallback vs s1");

    // Re-query on s1: must hit.
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out1.as(), nr, s1);
    ck(g::stream_synchronize(s1));
    const md::DqCacheStats st_s1 = md::metal_dense_i8_wcache_stats();
    if (st_s1.misses != 1 || st_s1.hits != 1) {
        std::printf("FAIL cross-stream s1 re-hit: misses=%llu hits=%llu (expected 1, 1)\n",
                    (unsigned long long) st_s1.misses, (unsigned long long) st_s1.hits);
        ++bad;
    }
    bad += check_bit_exact(out1.read(size_t(rows) * size_t(nr)), ref, "cross-stream s1 re-hit vs ref");
    return bad;
}

int test_suppress_and_capture(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x8a00ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x8b00ULL);

    Buffer dw(packed.size());
    dw.put(packed.data(), packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);

    // Populate entry (misses=1, hits=0).
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref = out.read(size_t(rows) * size_t(nr));
    const md::DqCacheStats st0 = md::metal_dense_i8_wcache_stats();
    if (st0.misses != 1 || st0.hits != 0) {
        std::printf("FAIL suppress/capture init: misses=%llu hits=%llu (expected 1, 0)\n",
                    (unsigned long long) st0.misses, (unsigned long long) st0.hits);
        ++bad;
    }

    // ScopedSuppressPersistentWCache must bypass both lookup and insert.
    {
        md::ScopedSuppressPersistentWCache suppress;
        mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
        ck(g::stream_synchronize(stream));
    }
    const md::DqCacheStats st_sup = md::metal_dense_i8_wcache_stats();
    if (st_sup.misses != 1 || st_sup.hits != 0) {
        std::printf("FAIL ScopedSuppressPersistentWCache bypass: misses=%llu hits=%llu (expected 1, 0)\n",
                    (unsigned long long) st_sup.misses, (unsigned long long) st_sup.hits);
        ++bad;
    }
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref, "ScopedSuppressPersistentWCache bypass vs ref");

    // Outside guard: normal hit resumes (misses=1, hits=1).
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st_hit = md::metal_dense_i8_wcache_stats();
    if (st_hit.misses != 1 || st_hit.hits != 1) {
        std::printf("FAIL post-suppress hit: misses=%llu hits=%llu (expected 1, 1)\n",
                    (unsigned long long) st_hit.misses, (unsigned long long) st_hit.hits);
        ++bad;
    }

    // Graph capture must bypass PersistentWCache completely (even on warm entry).
    const std::vector<float> zeros(size_t(rows) * size_t(nr), 0.0f);
    out.put(zeros.data(), zeros.size() * sizeof(float));
    ck(g::begin_capture(stream));
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    g::Graph gr = nullptr;
    ck(g::end_capture(stream, &gr));
    const md::DqCacheStats st_cap = md::metal_dense_i8_wcache_stats();
    if (st_cap.misses != 1 || st_cap.hits != 1) {
        std::printf("FAIL capture bypass: misses=%llu hits=%llu (expected 1, 1)\n",
                    (unsigned long long) st_cap.misses, (unsigned long long) st_cap.hits);
        ++bad;
    }
    g::GraphExec ex = nullptr;
    ck(g::graph_instantiate(&ex, gr));
    g::graph_destroy(gr);
    // Clear cache before launch to prove captured graph does not pin PersistentWCache pointers.
    md::metal_dense_i8_wcache_clear();
    ck(g::graph_launch(ex, stream));
    ck(g::stream_synchronize(stream));
    ck(g::graph_exec_destroy(ex));
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref, "capture bypass replay after clear vs ref");
    return bad;
}

int test_release_stream(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    constexpr int nr = 256, nc = 2048, rows = 192;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x8c00ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x8d00ULL);
    Buffer dw(packed.size());
    dw.put(packed.data(), packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_set_override(1);
    mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    md::metal_dense_i8_wcache_release_stream(stream);
    const md::DqCacheStats st = md::metal_dense_i8_wcache_stats();
    if (st.active || st.arena_bytes != 0 || st.used_bytes != 0) {
        std::printf("FAIL release_stream: active=%d arena=%zu used=%zu (expected 0, 0, 0)\n",
                    int(st.active), st.arena_bytes, st.used_bytes);
        ++bad;
    } else {
        std::printf("PASS release_stream: active=0 arena=0 used=0\n");
    }
    return bad;
}

int test_arena_full_fallback(p::Mmq& mmq, g::Stream stream) {
    const md::DqCacheStats st0 = md::metal_dense_i8_wcache_stats();
    if (st0.arena_bytes == 0 || st0.arena_bytes > (64ULL << 20)) {
        std::printf("SKIP arena-full fallback (arena_bytes=%zu; set STRATA_METAL_DENSE_I8_WCACHE_MIB=64)\n",
                    st0.arena_bytes);
        return 0;
    }
    int bad = 0;
    constexpr int nr = 2048, nc = 2048, rows = 192;
    // Each entry occupies align256(nr*nc) + align256(nr*4) = 4 MiB + 8 KiB, so 16 entries exceed 64 MiB.
    constexpr int kMats = 17;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0x9100ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0x9200ULL);

    std::vector<std::unique_ptr<Buffer>> ws;
    ws.reserve(kMats);
    for (int i = 0; i < kMats; ++i) {
        auto b = std::make_unique<Buffer>(packed.size());
        b->put(packed.data(), packed.size());
        ws.push_back(std::move(b));
    }
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(0);
    mmq.mul(ws[0]->ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    ck(g::stream_synchronize(stream));
    const auto ref = out.read(size_t(rows) * size_t(nr));

    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);
    for (int i = 0; i < kMats; ++i) {
        mmq.mul(ws[i]->ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
    }
    ck(g::stream_synchronize(stream));
    const md::DqCacheStats st = md::metal_dense_i8_wcache_stats();
    if (st.misses == 0 || st.misses >= uint64_t(kMats) || st.used_bytes > st.arena_bytes) {
        std::printf("FAIL arena-full fallback: misses=%llu/%d used=%zu arena=%zu\n",
                    (unsigned long long) st.misses, kMats, st.used_bytes, st.arena_bytes);
        ++bad;
    }
    bad += check_bit_exact(out.read(size_t(rows) * size_t(nr)), ref, "arena-full overflow matrix vs ref");
    std::printf("INFO arena-full fallback: cached=%llu/%d used=%.2f/%.2f MiB\n",
                (unsigned long long) st.misses, kMats,
                double(st.used_bytes) / double(1ULL << 20),
                double(st.arena_bytes) / double(1ULL << 20));
    return bad;
}

void run_microbench(p::Mmq& mmq, g::Stream stream, bool force_bench) {
    const md::DqCacheStats st0 = md::metal_dense_i8_wcache_stats();
    if (!force_bench && st0.arena_bytes < (300ULL << 20)) {
        std::printf("SKIP microbench 30L x nr2048_nc4096 R=192 (arena_bytes=%zu < 300 MiB; pass --bench to force)\n",
                    st0.arena_bytes);
        return;
    }
    constexpr int kLayers = 30;
    constexpr int nr = 2048, nc = 4096, rows = 192;
    constexpr int kIters = 5;
    const auto wf = rand_values(size_t(nr) * size_t(nc), 0.5f, 0xa100ULL);
    const auto packed = quantize_q8_0(nr, nc, wf);
    const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0xa200ULL);

    std::vector<std::unique_ptr<Buffer>> weights;
    weights.reserve(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        auto b = std::make_unique<Buffer>(packed.size());
        b->put(packed.data(), packed.size());
        weights.push_back(std::move(b));
    }
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(rows, nc));
    Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, stream);
    ck(g::stream_synchronize(stream));

    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);

    auto run_step = [&]() {
        for (int l = 0; l < kLayers; ++l) {
            mmq.mul(weights[l]->ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, stream);
        }
        ck(g::stream_synchronize(stream));
    };

    // wcache=0 baseline
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(0);
    run_step();  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) run_step();
    const double off_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

    // wcache=1 cold
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_reset_stats();
    md::metal_dense_i8_wcache_set_override(1);
    const auto t1 = std::chrono::steady_clock::now();
    run_step();
    const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const md::DqCacheStats st_cold = md::metal_dense_i8_wcache_stats();

    // wcache=1 warm
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) run_step();
    const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / kIters;
    const md::DqCacheStats st_warm = md::metal_dense_i8_wcache_stats();

    std::printf("BENCH 30L x nr=%d nc=%d R=%d Q8_0: wcache=0 %.3f ms/step | cold %.3f ms (misses=%llu hits=%llu) | "
                "warm %.3f ms/step (misses=%llu hits=%llu, used=%.1f/%.1f MiB)\n",
                nr, nc, rows, off_ms, cold_ms,
                (unsigned long long) st_cold.misses, (unsigned long long) st_cold.hits,
                warm_ms, (unsigned long long) st_warm.misses, (unsigned long long) st_warm.hits,
                double(st_warm.used_bytes) / double(1ULL << 20),
                double(st_warm.arena_bytes) / double(1ULL << 20));
}

struct HalfToI8ArgsHost {
    const void* p[3]{};
    int32_t rows = 0;
    int32_t cols = 0;
};
static_assert(sizeof(HalfToI8ArgsHost) == 32);

void dispatch_f32_to_i8_row(const float* src, int8_t* dst, float* scales, int rows, int cols, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_f32_to_i8_row", err, /*fast_math=*/false);
    if (!pipe) {
        std::fprintf(stderr, "FATAL: poly_f32_to_i8_row compile failed: %s\n", err.c_str());
        std::exit(1);
    }
    HalfToI8ArgsHost a{};
    a.p[0] = src;
    a.p[1] = dst;
    a.p[2] = scales;
    a.rows = rows;
    a.cols = cols;
    const uint32_t tg = (cols <= 512) ? 32u : ((cols <= 1024) ? 64u : ((cols <= 2048) ? 128u : 256u));
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {4ULL * size_t(rows) * size_t(cols), size_t(rows) * size_t(cols), 4ULL * size_t(rows)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(rows), 1u, 1u}, {tg, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

void dispatch_half_to_i8_row(const void* src, int8_t* dst, float* scales, int rows, int cols, g::Stream s) {
    std::string err;
    auto* pipe = g::metal::pipeline("poly_mm", md::mm_source().c_str(), "poly_half_to_i8_row", err, /*fast_math=*/false);
    if (!pipe) {
        std::fprintf(stderr, "FATAL: poly_half_to_i8_row compile failed: %s\n", err.c_str());
        std::exit(1);
    }
    HalfToI8ArgsHost a{};
    a.p[0] = src;
    a.p[1] = dst;
    a.p[2] = scales;
    a.rows = rows;
    a.cols = cols;
    const uint32_t tg = (cols <= 2048) ? 128u : 256u;
    const g::metal::Access modes[3] = {g::metal::Access::R, g::metal::Access::W, g::metal::Access::W};
    const size_t sizes[3] = {2ULL * size_t(rows) * size_t(cols), size_t(rows) * size_t(cols), 4ULL * size_t(rows)};
    ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {uint32_t(rows), 1u, 1u}, {tg, 1u, 1u}, 0u,
                          {a.p, 3u, true, nullptr, modes, sizes}));
}

struct R256VariantSpec {
    const char* name;
    md::DenseI8RowTile tile;
    int min_k_div;
};

static constexpr R256VariantSpec kR256Variants[] = {
    {"splitk2_tk256_64_64", md::DenseI8RowTile::SplitK2_64x64,     512},
    {"1p_64_64_4",          md::DenseI8RowTile::T64x64,            64},
    {"1p_64_32_4",          md::DenseI8RowTile::T64x32,            64},
    {"1p_128_64_4",         md::DenseI8RowTile::T128x64,           64},
    {"dyn_sk2_64_64",       md::DenseI8RowTile::SplitKDyn2_64x64,  512},
    {"dyn_sk4_64_64",       md::DenseI8RowTile::SplitKDyn4_64x64,  1024},
    {"dyn_sk8_64_64",       md::DenseI8RowTile::SplitKDyn8_64x64,  2048},
    {"dyn_sk16_64_64",      md::DenseI8RowTile::SplitKDyn16_64x64, 4096},
};

int test_r256_variants_parity(p::Mmq& mmq, g::Stream stream) {
    int bad = 0;
    struct ShapeCase { int nr, nc, rows; const char* tag; };
    const ShapeCase cases[] = {
        {260, 8192, 192, "gr_down_R192"},
        {260, 8192, 256, "gr_down_R256"},
        {512, 2048, 192, "sh_kv_R192"},
        {257, 2048, 193, "odd_tail_257x2048_R193"},
    };
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 512, 0);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(1);

    for (const auto& c : cases) {
        const auto wf = rand_values(size_t(c.nr) * size_t(c.nc), 0.5f,
                                    0xb100ULL + uint64_t(c.nr) * 31ULL + uint64_t(c.rows) * 17ULL);
        const auto packed = quantize_q8_0(c.nr, c.nc, wf);
        const auto x = rand_values(size_t(c.rows) * size_t(c.nc), 0.7f,
                                   0xb200ULL + uint64_t(c.nc) + uint64_t(c.rows));
        Buffer dw(packed.size());
        dw.put(packed.data(), packed.size());
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(c.rows, c.nc));
        Buffer out(size_t(c.rows) * size_t(c.nr) * sizeof(float));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, c.nc, c.nc, c.rows, stream);
        ck(g::stream_synchronize(stream));

        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::T64x64);
        mmq.mul(dw.ptr, GGML_TYPE_Q8_0, c.nr, c.nc, 0, 1, qx.ptr, nullptr, nullptr, c.rows, c.rows, out.as(), c.nr, stream);
        ck(g::stream_synchronize(stream));
        const auto ref = out.read(size_t(c.rows) * size_t(c.nr));

        for (const auto& v : kR256Variants) {
            if (v.tile == md::DenseI8RowTile::T64x64) continue;
            if ((c.nc % v.min_k_div) != 0) continue;
            const std::vector<float> poison(size_t(c.rows) * size_t(c.nr), -999.0f);
            out.put(poison.data(), poison.size() * sizeof(float));
            md::set_dense_i8_row_tile_for_test(v.tile);
            mmq.mul(dw.ptr, GGML_TYPE_Q8_0, c.nr, c.nc, 0, 1, qx.ptr, nullptr, nullptr, c.rows, c.rows, out.as(), c.nr, stream);
            ck(g::stream_synchronize(stream));
            char label[128];
            std::snprintf(label, sizeof(label), "r256_tile %s %s", c.tag, v.name);
            bad += check_bit_exact(out.read(size_t(c.rows) * size_t(c.nr)), ref, label);
        }
        // Also verify production auto-selector under STRATA_METAL_DENSE_I8_R256_OPT=1
        {
            const std::vector<float> poison(size_t(c.rows) * size_t(c.nr), -999.0f);
            out.put(poison.data(), poison.size() * sizeof(float));
            md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/false);
            md::set_dense_i8_r256_opt_for_test(1);
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
            mmq.mul(dw.ptr, GGML_TYPE_Q8_0, c.nr, c.nc, 0, 1, qx.ptr, nullptr, nullptr, c.rows, c.rows, out.as(), c.nr, stream);
            ck(g::stream_synchronize(stream));
            char label[128];
            std::snprintf(label, sizeof(label), "r256_opt_auto %s", c.tag);
            bad += check_bit_exact(out.read(size_t(c.rows) * size_t(c.nr)), ref, label);
            md::set_dense_i8_r256_opt_for_test(-1);
            md::set_prefill_a10_for_test(-1, -1, false);
        }
        md::metal_dense_i8_wcache_clear();
    }
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    return bad;
}

int test_f32_to_i8_row_parity(g::Stream stream) {
    int bad = 0;
    for (int rows : {192, 256}) {
        for (int cols : {512, 1024, 2048, 4096, 8192, 12288}) {
            auto x = rand_values(size_t(rows) * size_t(cols), 3.5f, 0xc100ULL + uint64_t(rows) * 13ULL + uint64_t(cols));
            // Inject edge cases on first 4 rows: exact zero row, NaN, +Inf, -Inf.
            for (int j = 0; j < cols; ++j) x[size_t(j)] = 0.0f;
            x[size_t(1) * size_t(cols) + 7] = std::numeric_limits<float>::quiet_NaN();
            x[size_t(2) * size_t(cols) + 19] = std::numeric_limits<float>::infinity();
            x[size_t(3) * size_t(cols) + 33] = -std::numeric_limits<float>::infinity();

            Buffer dx(x);
            Buffer di8(size_t(rows) * size_t(cols));
            Buffer ds(size_t(rows) * sizeof(float));
            dispatch_f32_to_i8_row(dx.as(), static_cast<int8_t*>(di8.ptr), ds.as(), rows, cols, stream);
            ck(g::stream_synchronize(stream));

            std::vector<int8_t> got_q(size_t(rows) * size_t(cols));
            ck(g::memcpy_sync(got_q.data(), di8.ptr, got_q.size(), g::CopyKind::kDeviceToHost));
            const auto got_s = ds.read(size_t(rows));

            size_t q_diffs = 0, s_diffs = 0;
            for (int r = 0; r < rows; ++r) {
                float amax = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    const float v = x[size_t(r) * size_t(cols) + size_t(c)];
                    if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
                }
                const float ref_s = amax * (1.0f / 127.0f);
                if (std::fabs(got_s[size_t(r)] - ref_s) > 1e-6f * std::max(1.0f, std::fabs(ref_s))) ++s_diffs;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int c = 0; c < cols; ++c) {
                    const float raw = x[size_t(r) * size_t(cols) + size_t(c)];
                    const float f = std::isfinite(raw) ? raw : 0.0f;
                    const float qf = std::clamp(std::nearbyint(f * inv), -127.0f, 127.0f);
                    const int8_t ref_q = static_cast<int8_t>(qf);
                    if (std::abs(int(got_q[size_t(r) * size_t(cols) + size_t(c)]) - int(ref_q)) > 1) ++q_diffs;
                }
            }
            const bool ok = (q_diffs == 0 && s_diffs == 0);
            std::printf("%s poly_f32_to_i8_row R=%d K=%d: q_diffs(>1)=%zu s_diffs=%zu\n",
                        ok ? "PASS" : "FAIL", rows, cols, q_diffs, s_diffs);
            if (!ok) ++bad;
        }
    }
    return bad;
}

int test_gr_wup_wcache_parity(p::Mmq& mmq, g::Stream s1, g::Stream s2, const md::MetalHwTopo* restore_topo) {
    int bad = 0;
    constexpr int n_embd = 2048;
    constexpr int hc = 4;
    constexpr int hc_lr = 256;
    constexpr int rows = 192;
    constexpr int w_no = hc * n_embd;

    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/false);
    p::metal_prefill_a10_gr_set_override(1);
    p::metal_gr_prefill_i8_set_override(1);
    p::metal_gr_prefill_i8_v2_set_override(1);
    if (!p::metal_gr_prefill_i8_enabled()) {
        std::printf("SKIP gr_wup_wcache_parity: metal_gr_prefill_i8_enabled() is false\n");
        return 0;
    }

    const auto wf1 = rand_values(size_t(w_no) * size_t(hc_lr), 0.35f, 0xd100ULL);
    const auto wf2 = rand_values(size_t(w_no) * size_t(hc_lr), 0.35f, 0xd200ULL);
    const auto packed1 = quantize_q8_0(w_no, hc_lr, wf1);
    const auto packed2 = quantize_q8_0(w_no, hc_lr, wf2);
    const auto lo_in = rand_values(size_t(rows) * size_t(hc_lr + hc), 0.8f, 0xd300ULL);
    const auto xn_f32 = rand_values(size_t(rows) * size_t(hc) * size_t(n_embd), 0.6f, 0xd400ULL);

    Buffer dw(packed1.size());
    dw.put(packed1.data(), packed1.size());
    Buffer d_lo_in(lo_in);
    Buffer d_lo_scratch(size_t(rows) * size_t(hc_lr) * 2ULL);
    Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
    Buffer d_w_scratch(2ULL * size_t(w_no) * size_t(hc_lr));
    Buffer d_xn_f32(xn_f32);
    Buffer d_xn_h(2ULL * size_t(rows) * size_t(hc) * size_t(n_embd));
    md::to_half(d_xn_f32.as(), d_xn_h.ptr, int64_t(hc) * int64_t(n_embd), int64_t(hc) * int64_t(n_embd), rows, s1);
    Buffer d_out(size_t(rows) * size_t(n_embd) * sizeof(float));
    Buffer d_out2(size_t(rows) * size_t(n_embd) * sizeof(float));
    ck(g::stream_synchronize(s1));

    auto run_gr = [&](bool has_split, Buffer& out_buf, g::Stream st) {
        const bool ok = p::metal_gr_mpp_up_gate_mean(
            has_split, d_lo_in.as(), d_lo_scratch.ptr, has_split ? d_inj.as() : nullptr,
            dw.ptr, d_w_scratch.ptr, d_xn_h.ptr, out_buf.as(), n_embd, hc, hc_lr, rows, st);
        if (!ok) {
            std::printf("FAIL gr_wup_wcache: metal_gr_mpp_up_gate_mean returned false\n");
            ++bad;
        }
    };

    for (bool is_k8 : {false, true}) {
        dw.put(packed1.data(), packed1.size());
        if (is_k8) {
            p::repack_q8_0_to_k8_inplace_gpu(dw.ptr, hc_lr, w_no, s1);
            ck(g::stream_synchronize(s1));
            p::metal_planar_pack_register(dw.ptr, packed1.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, w_no);
        }
        const char* ftag = is_k8 ? "Q8_0_K8" : "Q8_0";

        // Baseline: R256_OPT=0
        md::metal_dense_i8_wcache_clear();
        md::metal_dense_i8_wcache_reset_stats();
        md::metal_dense_i8_wcache_set_override(1);
        md::set_dense_i8_r256_opt_for_test(0);
        run_gr(true, d_out, s1);
        ck(g::stream_synchronize(s1));
        const auto ref = d_out.read(size_t(rows) * size_t(n_embd));
        const md::DqCacheStats st_off = md::metal_dense_i8_wcache_stats();
        if (st_off.misses != 0 || st_off.hits != 0) {
            std::printf("FAIL gr_wup %s R256_OPT=0 touched wcache: m=%llu h=%llu\n",
                        ftag, (unsigned long long) st_off.misses, (unsigned long long) st_off.hits);
            ++bad;
        }

        // Cold miss: R256_OPT=1 + WCACHE=1
        md::set_dense_i8_r256_opt_for_test(1);
        run_gr(true, d_out, s1);
        ck(g::stream_synchronize(s1));
        const auto cold = d_out.read(size_t(rows) * size_t(n_embd));
        const md::DqCacheStats st_cold = md::metal_dense_i8_wcache_stats();
        if (st_cold.misses != 1 || st_cold.hits != 0) {
            std::printf("FAIL gr_wup %s cold stats: m=%llu h=%llu (expected 1,0)\n",
                        ftag, (unsigned long long) st_cold.misses, (unsigned long long) st_cold.hits);
            ++bad;
        }
        char label[128];
        std::snprintf(label, sizeof(label), "gr_wup %s cold vs ref", ftag);
        bad += check_bit_exact(cold, ref, label);

        // Warm hit: poison d_w_scratch first to prove Step A3 reads PersistentWCache, NOT d_w_scratch!
        const std::vector<uint8_t> junk(2ULL * size_t(w_no) * size_t(hc_lr), 0xA5);
        d_w_scratch.put(junk.data(), junk.size());
        run_gr(true, d_out, s1);
        ck(g::stream_synchronize(s1));
        const auto warm = d_out.read(size_t(rows) * size_t(n_embd));
        const md::DqCacheStats st_warm = md::metal_dense_i8_wcache_stats();
        if (st_warm.misses != 1 || st_warm.hits != 1) {
            std::printf("FAIL gr_wup %s warm stats: m=%llu h=%llu (expected 1,1)\n",
                        ftag, (unsigned long long) st_warm.misses, (unsigned long long) st_warm.hits);
            ++bad;
        }
        std::snprintf(label, sizeof(label), "gr_wup %s warm vs ref", ftag);
        bad += check_bit_exact(warm, ref, label);

        if (is_k8) {
            // Suppress guard, cross-stream s2, and graph capture bypass on K8
            {
                md::ScopedSuppressPersistentWCache sup;
                run_gr(true, d_out, s1);
                ck(g::stream_synchronize(s1));
            }
            const md::DqCacheStats st_sup = md::metal_dense_i8_wcache_stats();
            if (st_sup.misses != 1 || st_sup.hits != 1) {
                std::printf("FAIL gr_wup suppress: m=%llu h=%llu\n",
                            (unsigned long long) st_sup.misses, (unsigned long long) st_sup.hits);
                ++bad;
            }
            bad += check_bit_exact(d_out.read(size_t(rows) * size_t(n_embd)), ref, "gr_wup suppress vs ref");

            run_gr(true, d_out2, s2);
            ck(g::stream_synchronize(s2));
            const md::DqCacheStats st_s2 = md::metal_dense_i8_wcache_stats();
            if (st_s2.misses != 1 || st_s2.hits != 1) {
                std::printf("FAIL gr_wup cross-stream s2: m=%llu h=%llu\n",
                            (unsigned long long) st_s2.misses, (unsigned long long) st_s2.hits);
                ++bad;
            }
            bad += check_bit_exact(d_out2.read(size_t(rows) * size_t(n_embd)), ref, "gr_wup cross-stream s2 vs ref");

            // Graph capture must bypass PersistentWCache
            const std::vector<float> zeros(size_t(rows) * size_t(n_embd), 0.0f);
            d_out.put(zeros.data(), zeros.size() * sizeof(float));
            ck(g::begin_capture(s1));
            run_gr(true, d_out, s1);
            g::Graph gr = nullptr;
            ck(g::end_capture(s1, &gr));
            const md::DqCacheStats st_cap = md::metal_dense_i8_wcache_stats();
            if (st_cap.misses != 1 || st_cap.hits != 1) {
                std::printf("FAIL gr_wup capture bypass: m=%llu h=%llu\n",
                            (unsigned long long) st_cap.misses, (unsigned long long) st_cap.hits);
                ++bad;
            }
            g::GraphExec ex = nullptr;
            ck(g::graph_instantiate(&ex, gr));
            g::graph_destroy(gr);
            md::metal_dense_i8_wcache_clear();
            ck(g::graph_launch(ex, s1));
            ck(g::stream_synchronize(s1));
            ck(g::graph_exec_destroy(ex));
            bad += check_bit_exact(d_out.read(size_t(rows) * size_t(n_embd)), ref, "gr_wup capture replay after clear vs ref");

            // No-alias between fmt_tag=3 (GR w_up) and fmt_tag=1 (Mmq::mul INT8_ROW) on same dw.ptr
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_reset_stats();
            run_gr(true, d_out, s1);
            const auto x_dense = rand_values(size_t(rows) * size_t(hc_lr), 0.7f, 0xd500ULL);
            Buffer dx_d(x_dense);
            Buffer qx_d(p::Mmq::q8_bytes(rows, hc_lr));
            Buffer out_d(size_t(rows) * size_t(w_no) * sizeof(float));
            p::Mmq::quantize(dx_d.as(), nullptr, qx_d.ptr, GGML_TYPE_Q8_0, hc_lr, hc_lr, rows, s1);
            md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 256, 0);
            mmq.mul(dw.ptr, GGML_TYPE_Q8_0, w_no, hc_lr, 0, 1, qx_d.ptr, nullptr, nullptr, rows, rows, out_d.as(), w_no, s1);
            ck(g::stream_synchronize(s1));
            const md::DqCacheStats st_na = md::metal_dense_i8_wcache_stats();
            if (st_na.misses != 2 || st_na.hits != 0) {
                std::printf("FAIL gr_wup fmt=3 vs dense fmt=1 no-alias: m=%llu h=%llu (expected 2,0)\n",
                            (unsigned long long) st_na.misses, (unsigned long long) st_na.hits);
                ++bad;
            }
            p::metal_planar_pack_unregister_range(dw.ptr, packed1.size());
        } else {
            // Invalidate range + mutation check on raw Q8_0
            dw.put(packed2.data(), packed2.size());
            md::set_dense_i8_r256_opt_for_test(0);
            run_gr(true, d_out, s1);
            ck(g::stream_synchronize(s1));
            const auto ref2 = d_out.read(size_t(rows) * size_t(n_embd));

            md::set_dense_i8_r256_opt_for_test(1);
            md::metal_dense_i8_wcache_invalidate_range(static_cast<const uint8_t*>(dw.ptr) + 128, 64);
            run_gr(true, d_out, s1);
            ck(g::stream_synchronize(s1));
            const md::DqCacheStats st_inv = md::metal_dense_i8_wcache_stats();
            if (st_inv.misses != 2 || st_inv.hits != 1) {
                std::printf("FAIL gr_wup invalidate_range: m=%llu h=%llu (expected 2,1)\n",
                            (unsigned long long) st_inv.misses, (unsigned long long) st_inv.hits);
                ++bad;
            }
            bad += check_bit_exact(d_out.read(size_t(rows) * size_t(n_embd)), ref2, "gr_wup invalidate_range vs ref2");
        }
    }

    // <96 GiB policy check during live GR call: must allocate 0B after release_stream
    md::metal_dense_i8_wcache_release_stream(s1);
    const md::MetalHwTopo a10_64g = make_topo(true, 17, 32, 64);
    md::set_hw_topo_override_for_test(&a10_64g);
    md::set_dense_i8_r256_opt_for_test(1);
    md::metal_dense_i8_wcache_set_override(1);
    run_gr(false, d_out, s1);
    ck(g::stream_synchronize(s1));
    const md::DqCacheStats st_64g = md::metal_dense_i8_wcache_stats();
    if (st_64g.arena_bytes != 0 || st_64g.active) {
        std::printf("FAIL gr_wup <96GiB allocated arena=%zu active=%d\n", st_64g.arena_bytes, int(st_64g.active));
        ++bad;
    } else {
        std::printf("PASS gr_wup <96GiB policy: 0B allocated\n");
    }

    md::set_hw_topo_override_for_test(restore_topo);
    md::set_dense_i8_r256_opt_for_test(-1);
    md::metal_dense_i8_wcache_set_override(-1);
    md::set_prefill_a10_for_test(-1, -1, false);
    p::metal_prefill_a10_gr_set_override(-1);
    p::metal_gr_prefill_i8_set_override(-1);
    p::metal_gr_prefill_i8_v2_set_override(-1);
    return bad;
}

int test_mul_f32_direct_parity(p::Mmq& mmq, g::Stream s1) {
    int bad = 0;
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(1);

    // 1. Default-OFF check: must return false when R256_OPT=0.
    {
        constexpr int nr = 512, nc = 2048, rows = 192;
        const auto wf = rand_values(size_t(nr) * size_t(nc), 0.4f, 0xd100ULL);
        const auto packed = quantize_q8_0(nr, nc, wf);
        const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0xd101ULL);
        Buffer dw(packed.size());
        dw.put(packed.data(), packed.size());
        Buffer dx(x);
        Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
        md::set_dense_i8_r256_opt_for_test(0);
        if (md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, out.as(), s1)) {
            std::printf("FAIL mul_f32 default-OFF returned true\n");
            ++bad;
        }
        md::set_dense_i8_r256_opt_for_test(1);
        // Ineligible shapes/alignment/suppression must return false cleanly.
        if (md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), 64, out.as(), s1)) {
            std::printf("FAIL mul_f32 rows=64 (<128) returned true\n");
            ++bad;
        }
        if (md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as() + 1, rows, out.as(), s1)) {
            std::printf("FAIL mul_f32 misaligned x returned true\n");
            ++bad;
        }
        {
            md::ScopedSuppressDenseI8 sup(true);
            if (md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, out.as(), s1)) {
                std::printf("FAIL mul_f32 ScopedSuppressDenseI8 returned true\n");
                ++bad;
            }
        }
    }

    // 2. Exact parity on half-exact FP32 inputs (0 bit diffs) + tight parity on general FP32 inputs across Qwen4 shapes.
    struct Shape {
        int nr, nc, rows;
        bool k8;
        const char* name;
    };
    const Shape shapes[] = {
        {2048,  512, 192, false, "sh_down_Q8_R192"},
        {2048,  512, 256, true,  "sh_down_K8_R256"},
        { 512, 2048, 192, false, "sh_gate_Q8_R192"},
        {2048, 4096, 192, false, "wo_Q8_R192"},
        {2048, 4096, 256, true,  "wo_K8_R256"},
    };
    md::set_dense_i8_r256_opt_for_test(1);
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const auto& sh = shapes[si];
        const auto wf = rand_values(size_t(sh.nr) * size_t(sh.nc), 0.45f, 0xd200ULL + si * 31ULL);
        const auto packed = quantize_q8_0(sh.nr, sh.nc, wf);
        Buffer dw(packed.size());
        dw.put(packed.data(), packed.size());
        if (sh.k8) {
            p::repack_q8_0_to_k8_inplace_gpu(dw.ptr, sh.nc, sh.nr, s1);
            ck(g::stream_synchronize(s1));
            p::metal_planar_pack_register(dw.ptr, packed.size(), p::PlanarPackFormat::Q8_0_K8, sh.nc, sh.nr);
        }

        // (a) Half-exact FP32 values (multiples of 1/8) -> bit-exact match vs to_half + half_to_i8_row!
        std::vector<float> x_hex(size_t(sh.rows) * size_t(sh.nc));
        uint64_t rng = 0xd300ULL + si * 17ULL;
        for (float& v : x_hex) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const int q = int((rng >> 48) % 65ULL) - 32;
            v = float(q) * 0.125f;
        }
        Buffer dx_hex(x_hex);
        Buffer qx_hex(p::Mmq::q8_bytes(sh.rows, sh.nc));
        Buffer y_ref(size_t(sh.rows) * size_t(sh.nr) * sizeof(float));
        Buffer y_got(size_t(sh.rows) * size_t(sh.nr) * sizeof(float));
        p::Mmq::quantize(dx_hex.as(), nullptr, qx_hex.ptr, GGML_TYPE_Q8_0, sh.nc, sh.nc, sh.rows, s1);
        mmq.mul(dw.ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx_hex.ptr, nullptr, nullptr, sh.rows, sh.rows, y_ref.as(), sh.nr, s1);
        const bool ok = md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, dx_hex.as(), sh.rows, y_got.as(), s1);
        ck(g::stream_synchronize(s1));
        if (!ok) {
            std::printf("FAIL mul_f32 %s returned false\n", sh.name);
            ++bad;
        } else {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "mul_f32 half-exact %s", sh.name);
            bad += check_bit_exact(y_got.read(size_t(sh.rows) * size_t(sh.nr)),
                                   y_ref.read(size_t(sh.rows) * size_t(sh.nr)), tag);
        }

        // (b) General FP32 values -> high cosine & tight rel_l2 vs FP16 path.
        const auto x_gen = rand_values(size_t(sh.rows) * size_t(sh.nc), 0.9f, 0xd400ULL + si * 29ULL);
        Buffer dx_gen(x_gen);
        p::Mmq::quantize(dx_gen.as(), nullptr, qx_hex.ptr, GGML_TYPE_Q8_0, sh.nc, sh.nc, sh.rows, s1);
        mmq.mul(dw.ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx_hex.ptr, nullptr, nullptr, sh.rows, sh.rows, y_ref.as(), sh.nr, s1);
        const bool ok2 = md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, dx_gen.as(), sh.rows, y_got.as(), s1);
        ck(g::stream_synchronize(s1));
        if (!ok2) {
            std::printf("FAIL mul_f32 general %s returned false\n", sh.name);
            ++bad;
        } else {
            const auto got = y_got.read(size_t(sh.rows) * size_t(sh.nr));
            const auto ref = y_ref.read(size_t(sh.rows) * size_t(sh.nr));
            double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double a = got[i], b = ref[i];
                dot += a * b;
                na += a * a;
                nb += b * b;
                diff2 += (a - b) * (a - b);
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            const double rel_l2 = std::sqrt(diff2 / (nb + 1e-30));
            // FP32->INT8 avoids FP16 pre-rounding (~0.0018 rel_l2 / cos ~0.999998 vs FP32->FP16->INT8).
            if (!(cos > 0.99999 && rel_l2 < 3e-3)) {
                std::printf("FAIL mul_f32 general %s: cos=%.7f rel_l2=%.6f\n", sh.name, cos, rel_l2);
                ++bad;
            } else {
                std::printf("PASS mul_f32 general %s: cos=%.7f rel_l2=%.6f\n", sh.name, cos, rel_l2);
            }
        }
        if (sh.k8) p::metal_planar_pack_unregister_range(dw.ptr, packed.size());
    }

    // 3. DenseI8XCache is_f32 epoch reuse & no-alias vs FP16 at same device address.
    {
        constexpr int nr = 512, nc = 2048, rows = 192;
        const auto wf = rand_values(size_t(nr) * size_t(nc), 0.4f, 0xd500ULL);
        const auto packed = quantize_q8_0(nr, nc, wf);
        const auto x = rand_values(size_t(rows) * size_t(nc), 0.7f, 0xd501ULL);
        Buffer dw(packed.size());
        dw.put(packed.data(), packed.size());
        Buffer dx(x);
        Buffer out(size_t(rows) * size_t(nr) * sizeof(float));
        p::DenseI8EpochScope ep(7777ULL);
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        const uint64_t m0 = md::dense_i8_x_cache_misses();
        const bool ok1 = md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, out.as(), s1);
        const bool ok2 = md::metal_dense_i8_mul_f32(dw.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, out.as(), s1);
        const uint64_t h1 = md::dense_i8_x_cache_hits();
        const uint64_t m1 = md::dense_i8_x_cache_misses();
        // Now call mmq.mul (FP16) with the SAME address dx.ptr & SAME epoch 7777 -> MUST MISS (no is_f32 alias)!
        mmq.mul(dw.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, dx.ptr, nullptr, nullptr, rows, rows, out.as(), nr, s1);
        ck(g::stream_synchronize(s1));
        const uint64_t h2 = md::dense_i8_x_cache_hits();
        const uint64_t m2 = md::dense_i8_x_cache_misses();
        if (!ok1 || !ok2 || (m1 - m0) != 1 || (h1 - h0) != 1 || (h2 - h1) != 0 || (m2 - m1) != 1) {
            std::printf("FAIL mul_f32 xcache alias: ok=%d/%d d1=(m=%llu,h=%llu) d2=(m=%llu,h=%llu)\n",
                        int(ok1), int(ok2), (unsigned long long) (m1 - m0), (unsigned long long) (h1 - h0),
                        (unsigned long long) (m2 - m1), (unsigned long long) (h2 - h1));
            ++bad;
        } else {
            std::printf("PASS mul_f32 xcache is_f32 reuse + FP16 no-alias\n");
        }
    }

    md::set_dense_i8_r256_opt_for_test(-1);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    return bad;
}

int test_mul_pair_parity(p::Mmq& mmq, g::Stream s1, const md::MetalHwTopo* restore_topo) {
    int bad = 0;
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 256, 512, 0);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::metal_dense_i8_wcache_clear();
    md::metal_dense_i8_wcache_set_override(1);

    constexpr int nr = 512, nc = 2048;
    for (int rows : {192, 193, 256}) {
        for (bool k8 : {false, true}) {
            const auto wf1 = rand_values(size_t(nr) * size_t(nc), 0.45f, 0xe500ULL + uint64_t(rows) * 13ULL + uint64_t(k8));
            const auto wf2 = rand_values(size_t(nr) * size_t(nc), 0.45f, 0xe600ULL + uint64_t(rows) * 17ULL + uint64_t(k8));
            const auto p1 = quantize_q8_0(nr, nc, wf1);
            const auto p2 = quantize_q8_0(nr, nc, wf2);
            const auto x = rand_values(size_t(rows) * size_t(nc), 0.8f, 0xe700ULL + uint64_t(rows));
            Buffer dw1(p1.size()), dw2(p2.size());
            dw1.put(p1.data(), p1.size());
            dw2.put(p2.data(), p2.size());
            if (k8) {
                p::repack_q8_0_to_k8_inplace_gpu(dw1.ptr, nc, nr, s1);
                p::repack_q8_0_to_k8_inplace_gpu(dw2.ptr, nc, nr, s1);
                ck(g::stream_synchronize(s1));
                p::metal_planar_pack_register(dw1.ptr, p1.size(), p::PlanarPackFormat::Q8_0_K8, nc, nr);
                p::metal_planar_pack_register(dw2.ptr, p2.size(), p::PlanarPackFormat::Q8_0_K8, nc, nr);
            }
            Buffer dx(x);
            Buffer qx(p::Mmq::q8_bytes(rows, nc));
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, nc, nc, rows, s1);
            Buffer y1_ref(size_t(rows) * size_t(nr) * sizeof(float));
            Buffer y2_ref(size_t(rows) * size_t(nr) * sizeof(float));
            Buffer y1_got(size_t(rows) * size_t(nr) * sizeof(float));
            Buffer y2_got(size_t(rows) * size_t(nr) * sizeof(float));

            // Reference: two separate SplitKDyn4_64x64 calls (populates PersistentWCache with w1, w2).
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_reset_stats();
            md::set_dense_i8_r256_opt_for_test(1);
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::SplitKDyn4_64x64);
            mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, y1_ref.as(), nr, s1);
            mmq.mul(dw2.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, y2_ref.as(), nr, s1);
            ck(g::stream_synchronize(s1));
            const auto h_y1_ref = y1_ref.read(size_t(rows) * size_t(nr));
            const auto h_y2_ref = y2_ref.read(size_t(rows) * size_t(nr));
            const md::DqCacheStats st_pre = md::metal_dense_i8_wcache_stats();

            // (a) Warm WCache hit + 0 extra VRAM + 0 bit diffs (FP16 input).
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
            const bool ok_warm = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                             qx.ptr, /*x_is_f32=*/false, rows, y1_got.as(), y2_got.as(), s1);
            ck(g::stream_synchronize(s1));
            const md::DqCacheStats st_warm = md::metal_dense_i8_wcache_stats();
            if (!ok_warm || st_warm.misses != st_pre.misses || (st_warm.hits - st_pre.hits) != 2 ||
                st_warm.used_bytes != st_pre.used_bytes) {
                std::printf("FAIL mul_pair warm R=%d k8=%d: ok=%d dmiss=%llu dhit=%llu dused=%zu\n",
                            rows, int(k8), int(ok_warm),
                            (unsigned long long) (st_warm.misses - st_pre.misses),
                            (unsigned long long) (st_warm.hits - st_pre.hits),
                            st_warm.used_bytes - st_pre.used_bytes);
                ++bad;
            }
            char tag1[96], tag2[96];
            std::snprintf(tag1, sizeof(tag1), "mul_pair FP16 R=%d k8=%d y1", rows, int(k8));
            std::snprintf(tag2, sizeof(tag2), "mul_pair FP16 R=%d k8=%d y2", rows, int(k8));
            bad += check_bit_exact(y1_got.read(size_t(rows) * size_t(nr)), h_y1_ref, tag1);
            bad += check_bit_exact(y2_got.read(size_t(rows) * size_t(nr)), h_y2_ref, tag2);

            // (b) Cold WCache population via mul_pair -> 2 misses then 2 hits, still 0 bit diffs.
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_reset_stats();
            const bool ok_cold = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                             qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
            const md::DqCacheStats st_c1 = md::metal_dense_i8_wcache_stats();
            const bool ok_cold2 = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                              qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
            ck(g::stream_synchronize(s1));
            const md::DqCacheStats st_c2 = md::metal_dense_i8_wcache_stats();
            if (!ok_cold || !ok_cold2 || st_c1.misses != 2 || st_c1.hits != 0 || st_c2.misses != 2 || st_c2.hits != 2) {
                std::printf("FAIL mul_pair cold->warm R=%d k8=%d: ok=%d/%d c1=(%llu,%llu) c2=(%llu,%llu)\n",
                            rows, int(k8), int(ok_cold), int(ok_cold2),
                            (unsigned long long) st_c1.misses, (unsigned long long) st_c1.hits,
                            (unsigned long long) st_c2.misses, (unsigned long long) st_c2.hits);
                ++bad;
            }
            std::snprintf(tag1, sizeof(tag1), "mul_pair cold R=%d k8=%d y1", rows, int(k8));
            std::snprintf(tag2, sizeof(tag2), "mul_pair cold R=%d k8=%d y2", rows, int(k8));
            bad += check_bit_exact(y1_got.read(size_t(rows) * size_t(nr)), h_y1_ref, tag1);
            bad += check_bit_exact(y2_got.read(size_t(rows) * size_t(nr)), h_y2_ref, tag2);

            // (c) Direct FP32 input (x_is_f32=true): 0 bit diffs vs two metal_dense_i8_mul_f32 (SplitKDyn4) calls!
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::SplitKDyn4_64x64);
            const bool rf1 = md::metal_dense_i8_mul_f32(dw1.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, y1_ref.as(), s1);
            const bool rf2 = md::metal_dense_i8_mul_f32(dw2.ptr, GGML_TYPE_Q8_0, nr, nc, dx.as(), rows, y2_ref.as(), s1);
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
            const bool ok_f32 = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                            dx.as(), /*x_is_f32=*/true, rows, y1_got.as(), y2_got.as(), s1);
            ck(g::stream_synchronize(s1));
            if (!rf1 || !rf2 || !ok_f32) {
                std::printf("FAIL mul_pair FP32 R=%d k8=%d: rf=%d/%d ok=%d\n", rows, int(k8), int(rf1), int(rf2), int(ok_f32));
                ++bad;
            } else {
                std::snprintf(tag1, sizeof(tag1), "mul_pair FP32 R=%d k8=%d y1", rows, int(k8));
                std::snprintf(tag2, sizeof(tag2), "mul_pair FP32 R=%d k8=%d y2", rows, int(k8));
                bad += check_bit_exact(y1_got.read(size_t(rows) * size_t(nr)), y1_ref.read(size_t(rows) * size_t(nr)), tag1);
                bad += check_bit_exact(y2_got.read(size_t(rows) * size_t(nr)), y2_ref.read(size_t(rows) * size_t(nr)), tag2);
            }

            // (d) DenseI8XCache reuse from preceding single mmq.mul (simulates QSA wq -> wk+wv).
            {
                p::DenseI8EpochScope ep(8888ULL + uint64_t(rows) * 10ULL + uint64_t(k8));
                mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, y1_ref.as(), nr, s1);
                const uint64_t xh0 = md::dense_i8_x_cache_hits();
                const uint64_t xm0 = md::dense_i8_x_cache_misses();
                const bool ok_xhit = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                                 qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
                ck(g::stream_synchronize(s1));
                const uint64_t xh1 = md::dense_i8_x_cache_hits();
                const uint64_t xm1 = md::dense_i8_x_cache_misses();
                if (!ok_xhit || (xh1 - xh0) != 1 || (xm1 - xm0) != 0) {
                    std::printf("FAIL mul_pair xcache hit R=%d k8=%d: ok=%d dhit=%llu dmiss=%llu\n",
                                rows, int(k8), int(ok_xhit),
                                (unsigned long long) (xh1 - xh0), (unsigned long long) (xm1 - xm0));
                    ++bad;
                } else {
                    std::printf("PASS mul_pair xcache hit (wq->wk+wv) R=%d k8=%d\n", rows, int(k8));
                }
            }

            if (rows == 192 && !k8) {
                // Edge cases: w1==w2 OK, y1==y2 rejected, Default-OFF rejected, suppress rejected, capture rejected, <96GiB 0B.
                const bool ok_samew = md::metal_dense_i8_mul_pair(dw1.ptr, dw1.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                                  qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
                ck(g::stream_synchronize(s1));
                if (!ok_samew) {
                    std::printf("FAIL mul_pair w1==w2 returned false\n");
                    ++bad;
                } else {
                    bad += check_bit_exact(y1_got.read(size_t(rows) * size_t(nr)), h_y1_ref, "mul_pair w1==w2 y1");
                    bad += check_bit_exact(y2_got.read(size_t(rows) * size_t(nr)), h_y1_ref, "mul_pair w1==w2 y2");
                }
                if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, rows, y1_got.as(), y1_got.as(), s1)) {
                    std::printf("FAIL mul_pair y1==y2 returned true\n");
                    ++bad;
                }
                if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, rows, y1_got.as(), y1_got.as() + 4, s1)) {
                    std::printf("FAIL mul_pair overlapping y1/y2 (y1+4) returned true\n");
                    ++bad;
                }
                if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                static_cast<const uint8_t*>(qx.ptr) + 4, false, rows, y1_got.as(), y2_got.as(), s1)) {
                    std::printf("FAIL mul_pair 4B-aligned FP16 x returned true\n");
                    ++bad;
                }
                if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, 256, nc, qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1) ||
                    md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, 64, y1_got.as(), y2_got.as(), s1) ||
                    md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, 320, y1_got.as(), y2_got.as(), s1)) {
                    std::printf("FAIL mul_pair ineligible shape returned true\n");
                    ++bad;
                }
                md::set_dense_i8_r256_opt_for_test(0);
                if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1)) {
                    std::printf("FAIL mul_pair default-OFF returned true\n");
                    ++bad;
                }
                md::set_dense_i8_r256_opt_for_test(1);
                {
                    md::ScopedSuppressPersistentWCache sup(true);
                    if (md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc, qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1)) {
                        std::printf("FAIL mul_pair ScopedSuppressPersistentWCache returned true\n");
                        ++bad;
                    }
                }
                ck(g::begin_capture(s1));
                const bool cap_res = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                                 qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
                g::Graph gr = nullptr;
                ck(g::end_capture(s1, &gr));
                if (gr) g::graph_destroy(gr);
                if (cap_res) {
                    std::printf("FAIL mul_pair capture bypass returned true\n");
                    ++bad;
                }
                // <96 GiB fail-closed: must return false and allocate 0B.
                md::metal_dense_i8_wcache_release_stream(s1);
                const md::MetalHwTopo a10_64g = make_topo(true, 17, 32, 64);
                md::set_hw_topo_override_for_test(&a10_64g);
                const bool lowram_res = md::metal_dense_i8_mul_pair(dw1.ptr, dw2.ptr, GGML_TYPE_Q8_0, nr, nr, nc,
                                                                    qx.ptr, false, rows, y1_got.as(), y2_got.as(), s1);
                const md::DqCacheStats st_64g = md::metal_dense_i8_wcache_stats();
                md::set_hw_topo_override_for_test(restore_topo);
                if (lowram_res || st_64g.arena_bytes != 0 || st_64g.active) {
                    std::printf("FAIL mul_pair <96GiB: res=%d arena=%zu active=%d\n",
                                int(lowram_res), st_64g.arena_bytes, int(st_64g.active));
                    ++bad;
                } else {
                    std::printf("PASS mul_pair edge/policy/capture/<96GiB(0B) guards\n");
                }
            }
            if (k8) {
                p::metal_planar_pack_unregister_range(dw1.ptr, p1.size());
                p::metal_planar_pack_unregister_range(dw2.ptr, p2.size());
            }
        }
    }

    md::set_dense_i8_r256_opt_for_test(-1);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::metal_dense_i8_wcache_set_override(-1);
    return bad;
}

void run_bench_r256(p::Mmq& mmq, g::Stream stream) {
    std::printf("\n==================== R=192/256 DRAM-COLD MICROBENCH ====================\n");
    md::set_dense_i8_mode(2, /*force_non_a10=*/true, 1, 256, 0);
    md::set_dense_i8_r256_opt_for_test(0);
    md::metal_dense_i8_wcache_set_override(1);

    struct BenchShape {
        const char* label;
        int nr;
        int nc;
        int layers;      // sized so W_i8 pool >= 440 MiB (DRAM-cold vs 96 MiB SLC)
        int step_calls;  // Qwen4 calls/step
    };
    const BenchShape shapes[] = {
        {"S1_gr_down_260x8192",     260,  8192, 210,  81},
        {"S2_wo_2048x4096",         2048, 4096,  56,  40},
        {"S34_unfused_512x2048",    512,  2048, 420, 100},  // 80 sh_gate/sh_up + 20 wk/wv
        {"S34_fused_1024x2048",     1024, 2048, 210,  50},  // 40 sh_gu + 10 wkv
    };

    for (int rows : {192, 256}) {
        std::printf("\n--- R = %d (pre-faulted >= 440 MiB DRAM-cold pools, warm PersistentWCache + DenseI8XCache) ---\n", rows);
        double base_total_unfused_ms = 0.0;
        double opt_total_unfused_ms = 0.0;
        double opt_s1_ms = 0.0, opt_s2_ms = 0.0, opt_s34_unfused_ms = 0.0, opt_s34_fused_ms = 0.0;
        std::string best_names[4];

        for (int si = 0; si < 4; ++si) {
            const auto& sh = shapes[si];
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_reset_stats();

            const auto wf = rand_values(size_t(sh.nr) * size_t(sh.nc), 0.5f, 0xe100ULL + uint64_t(si) * 97ULL);
            const auto packed = quantize_q8_0(sh.nr, sh.nc, wf);
            const auto x = rand_values(size_t(rows) * size_t(sh.nc), 0.7f, 0xe200ULL + uint64_t(rows) + uint64_t(si));

            std::vector<std::unique_ptr<Buffer>> ws;
            ws.reserve(size_t(sh.layers));
            for (int l = 0; l < sh.layers; ++l) {
                auto b = std::make_unique<Buffer>(packed.size());
                b->put(packed.data(), packed.size());
                ws.push_back(std::move(b));
            }
            Buffer dx(x);
            Buffer qx(p::Mmq::q8_bytes(rows, sh.nc));
            Buffer out(size_t(rows) * size_t(sh.nr) * sizeof(float));
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, GGML_TYPE_Q8_0, sh.nc, sh.nc, rows, stream);
            ck(g::stream_synchronize(stream));

            // Pre-size DqStore for max split-K (sk=16 if nc>=4096 else sk=8) so base never reallocates and DenseI8XCache stays 100% hit.
            md::set_dense_i8_row_tile_for_test(
                sh.nc >= 4096 ? md::DenseI8RowTile::SplitKDyn16_64x64 : md::DenseI8RowTile::SplitKDyn8_64x64);
            mmq.mul(ws[0]->ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), sh.nr, stream);
            ck(g::stream_synchronize(stream));

            // Populate PersistentWCache & pre-fault all L layers on GPU BEFORE timing.
            md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::SplitK2_64x64);
            for (int pre = 0; pre < 3; ++pre) {
                p::DenseI8EpochScope ep(uint64_t(1000 + si * 10 + pre));
                for (int l = 0; l < sh.layers; ++l) {
                    mmq.mul(ws[l]->ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), sh.nr, stream);
                }
                ck(g::stream_synchronize(stream));
            }
            const md::DqCacheStats st_pop = md::metal_dense_i8_wcache_stats();
            const double pool_mib = double(st_pop.used_bytes) / double(1ULL << 20);
            std::printf("\n[%s] R=%d L=%d (W_i8=%.1f MiB, step_calls=%d, misses=%llu):\n",
                        sh.label, rows, sh.layers, pool_mib, sh.step_calls, (unsigned long long) st_pop.misses);

            auto time_variant = [&](md::DenseI8RowTile tile, int iters, uint64_t ep_id, uint64_t& xhits_out) -> double {
                md::set_dense_i8_row_tile_for_test(tile);
                p::DenseI8EpochScope ep(ep_id);
                // 1 warmup pass to populate DenseI8XCache for this epoch + prewarm pipeline
                for (int l = 0; l < sh.layers; ++l) {
                    mmq.mul(ws[l]->ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), sh.nr, stream);
                }
                ck(g::stream_synchronize(stream));
                const uint64_t xh0 = md::dense_i8_x_cache_hits();
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) {
                    for (int l = 0; l < sh.layers; ++l) {
                        mmq.mul(ws[l]->ptr, GGML_TYPE_Q8_0, sh.nr, sh.nc, 0, 1, qx.ptr, nullptr, nullptr, rows, rows, out.as(), sh.nr, stream);
                    }
                    ck(g::stream_synchronize(stream));
                }
                const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                xhits_out = md::dense_i8_x_cache_hits() - xh0;
                return (total_ms * 1000.0) / double(iters * sh.layers);  // us per call
            };

            const int kIters = (sh.layers < 100) ? 6 : 3;
            uint64_t xh = 0;
            const double base_a_us = time_variant(md::DenseI8RowTile::SplitK2_64x64, kIters, 2001ULL + si * 100ULL, xh);
            double best_us = 1e18;
            const char* best_name = "";
            const double bytes_per_call = double(sh.nr) * double(sh.nc) + double(rows) * double(sh.nc) + 4.0 * double(rows) * double(sh.nr);
            const double flops_per_call = 2.0 * double(rows) * double(sh.nr) * double(sh.nc);

            std::printf("  %-20s : %7.2f us/call | %6.3f ms/step | %6.1f GB/s | %6.2f TF | xhit=%llu/%d\n",
                        "base_A(sk2_tk256)", base_a_us, base_a_us * sh.step_calls / 1000.0,
                        (bytes_per_call / 1e9) / (base_a_us / 1e6),
                        (flops_per_call / 1e12) / (base_a_us / 1e6),
                        (unsigned long long) xh, kIters * sh.layers);

            for (size_t vi = 0; vi < sizeof(kR256Variants) / sizeof(kR256Variants[0]); ++vi) {
                const auto& v = kR256Variants[vi];
                if (v.tile == md::DenseI8RowTile::SplitK2_64x64) continue;
                if ((sh.nc % v.min_k_div) != 0) continue;
                const double us = time_variant(v.tile, kIters, 2100ULL + si * 100ULL + vi, xh);
                if (us < best_us) {
                    best_us = us;
                    best_name = v.name;
                }
                std::printf("  %-20s : %7.2f us/call | %6.3f ms/step | %6.1f GB/s | %6.2f TF | %5.2fx | xhit=%llu/%d\n",
                            v.name, us, us * sh.step_calls / 1000.0,
                            (bytes_per_call / 1e9) / (us / 1e6),
                            (flops_per_call / 1e12) / (us / 1e6),
                            base_a_us / us, (unsigned long long) xh, kIters * sh.layers);
            }

            const double base_b_us = time_variant(md::DenseI8RowTile::SplitK2_64x64, kIters, 2900ULL + si * 100ULL, xh);
            const double base_mid_us = 0.5 * (base_a_us + base_b_us);
            const double drift_pct = 100.0 * (base_b_us - base_a_us) / base_a_us;
            std::printf("  %-20s : %7.2f us/call | base_mid=%7.2f us | base_drift=%+.2f%% | BEST=%s (%.2f us, %.3f ms/step, %.2fx)\n",
                        "base_B(sk2_tk256)", base_b_us, base_mid_us, drift_pct,
                        best_name, best_us, best_us * sh.step_calls / 1000.0, base_mid_us / best_us);

            best_names[si] = best_name;
            if (si == 0) {
                base_total_unfused_ms += base_mid_us * sh.step_calls / 1000.0;
                opt_s1_ms = best_us * sh.step_calls / 1000.0;
                opt_total_unfused_ms += opt_s1_ms;
            } else if (si == 1) {
                base_total_unfused_ms += base_mid_us * sh.step_calls / 1000.0;
                opt_s2_ms = best_us * sh.step_calls / 1000.0;
                opt_total_unfused_ms += opt_s2_ms;
            } else if (si == 2) {
                base_total_unfused_ms += base_mid_us * sh.step_calls / 1000.0;
                opt_s34_unfused_ms = best_us * sh.step_calls / 1000.0;
                opt_total_unfused_ms += opt_s34_unfused_ms;
            } else if (si == 3) {
                opt_s34_fused_ms = best_us * sh.step_calls / 1000.0;
            }
        }

        // (g) GR w_up PersistentWCache DRAM-cold microbench (210 layers = 426 MiB W_i8, scaled to 81 calls/step)
        double gr_wup_off_ms = 0.0, gr_wup_on_ms = 0.0;
        {
            md::set_prefill_a10_for_test(1, 1, false);
            p::metal_prefill_a10_gr_set_override(1);
            p::metal_gr_prefill_i8_set_override(1);
            p::metal_gr_prefill_i8_v2_set_override(1);
            md::metal_dense_i8_wcache_clear();
            md::metal_dense_i8_wcache_reset_stats();

            constexpr int n_embd = 2048, hc = 4, hc_lr = 256, w_no = 8192, kGrLayers = 210, kGrIters = 3;
            const auto wf = rand_values(size_t(w_no) * size_t(hc_lr), 0.35f, 0xf100ULL + uint64_t(rows));
            const auto packed = quantize_q8_0(w_no, hc_lr, wf);
            const auto lo_in = rand_values(size_t(rows) * size_t(hc_lr + hc), 0.8f, 0xf200ULL);
            const auto xn_f32 = rand_values(size_t(rows) * size_t(hc) * size_t(n_embd), 0.6f, 0xf300ULL);

            std::vector<std::unique_ptr<Buffer>> gws;
            gws.reserve(kGrLayers);
            for (int l = 0; l < kGrLayers; ++l) {
                auto b = std::make_unique<Buffer>(packed.size());
                b->put(packed.data(), packed.size());
                p::repack_q8_0_to_k8_inplace_gpu(b->ptr, hc_lr, w_no, stream);
                p::metal_planar_pack_register(b->ptr, packed.size(), p::PlanarPackFormat::Q8_0_K8, hc_lr, w_no);
                gws.push_back(std::move(b));
            }
            ck(g::stream_synchronize(stream));

            Buffer d_lo_in(lo_in);
            Buffer d_lo_scratch(size_t(rows) * size_t(hc_lr) * 2ULL);
            Buffer d_inj(size_t(rows) * size_t(hc) * sizeof(float));
            Buffer d_w_scratch(2ULL * size_t(w_no) * size_t(hc_lr));
            Buffer d_xn_f32(xn_f32);
            Buffer d_xn_h(2ULL * size_t(rows) * size_t(hc) * size_t(n_embd));
            md::to_half(d_xn_f32.as(), d_xn_h.ptr, int64_t(hc) * int64_t(n_embd), int64_t(hc) * int64_t(n_embd), rows, stream);
            Buffer d_out(size_t(rows) * size_t(n_embd) * sizeof(float));
            ck(g::stream_synchronize(stream));

            auto run_gr_sweep = [&](bool opt_on) {
                md::set_dense_i8_r256_opt_for_test(opt_on ? 1 : 0);
                for (int l = 0; l < kGrLayers; ++l) {
                    p::metal_gr_mpp_up_gate_mean(true, d_lo_in.as(), d_lo_scratch.ptr, d_inj.as(),
                                                 gws[l]->ptr, d_w_scratch.ptr, d_xn_h.ptr, d_out.as(),
                                                 n_embd, hc, hc_lr, rows, stream);
                }
                ck(g::stream_synchronize(stream));
            };

            // Pre-fault both source K8 weights and PersistentWCache entries
            run_gr_sweep(false);
            run_gr_sweep(true);
            run_gr_sweep(false);

            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kGrIters; ++it) run_gr_sweep(false);
            const double off_a_us = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / (kGrIters * kGrLayers);

            const auto t1 = std::chrono::steady_clock::now();
            for (int it = 0; it < kGrIters; ++it) run_gr_sweep(true);
            const double on_us = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() * 1000.0 / (kGrIters * kGrLayers);

            const auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < kGrIters; ++it) run_gr_sweep(false);
            const double off_b_us = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() * 1000.0 / (kGrIters * kGrLayers);

            const double off_mid_us = 0.5 * (off_a_us + off_b_us);
            const double gr_drift = 100.0 * (off_b_us - off_a_us) / off_a_us;
            gr_wup_off_ms = off_mid_us * 81.0 / 1000.0;
            gr_wup_on_ms = on_us * 81.0 / 1000.0;
            const md::DqCacheStats st_gr = md::metal_dense_i8_wcache_stats();
            std::printf("\n[GR w_up K8 8192x256] R=%d L=%d (W_i8=%.1f MiB): off_A=%.2f off_B=%.2f (drift=%+.2f%%) -> on=%.2f us/call | "
                        "81x/step: %.3f -> %.3f ms (save %.3f ms/step, %.2fx)\n",
                        rows, kGrLayers, double(st_gr.used_bytes) / double(1ULL << 20),
                        off_a_us, off_b_us, gr_drift, on_us,
                        gr_wup_off_ms, gr_wup_on_ms, gr_wup_off_ms - gr_wup_on_ms, off_mid_us / on_us);

            for (auto& b : gws) p::metal_planar_pack_unregister_range(b->ptr, packed.size());
            md::metal_dense_i8_wcache_clear();
            md::set_dense_i8_r256_opt_for_test(0);
            md::set_prefill_a10_for_test(-1, -1, false);
            p::metal_prefill_a10_gr_set_override(-1);
            p::metal_gr_prefill_i8_set_override(-1);
            p::metal_gr_prefill_i8_v2_set_override(-1);
        }

        // (f) Quantizer benchmark: poly_f32_to_i8_row vs poly_tohalf + poly_half_to_i8_row
        std::printf("\n[Quantizer (f)] R=%d (L2-warm post-norm buffer, 200 calls/iter x 3 iters):\n", rows);
        for (int cols : {2048, 4096, 8192}) {
            const auto x = rand_values(size_t(rows) * size_t(cols), 1.0f, 0xf800ULL + uint64_t(cols));
            Buffer dx(x);
            Buffer dh(2ULL * size_t(rows) * size_t(cols));
            Buffer di8(size_t(rows) * size_t(cols));
            Buffer ds(size_t(rows) * sizeof(float));
            constexpr int kReps = 200, kQIter = 3;

            auto run_2pass = [&]() {
                for (int i = 0; i < kReps; ++i) {
                    md::to_half(dx.as(), dh.ptr, cols, cols, rows, stream);
                    dispatch_half_to_i8_row(dh.ptr, static_cast<int8_t*>(di8.ptr), ds.as(), rows, cols, stream);
                }
                ck(g::stream_synchronize(stream));
            };
            auto run_1pass = [&]() {
                for (int i = 0; i < kReps; ++i) {
                    dispatch_f32_to_i8_row(dx.as(), static_cast<int8_t*>(di8.ptr), ds.as(), rows, cols, stream);
                }
                ck(g::stream_synchronize(stream));
            };
            run_2pass();
            run_1pass();

            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kQIter; ++it) run_2pass();
            const double two_a = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / (kQIter * kReps);
            const auto t1 = std::chrono::steady_clock::now();
            for (int it = 0; it < kQIter; ++it) run_1pass();
            const double one = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() * 1000.0 / (kQIter * kReps);
            const auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < kQIter; ++it) run_2pass();
            const double two_b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() * 1000.0 / (kQIter * kReps);
            const double two_mid = 0.5 * (two_a + two_b);
            std::printf("  K=%4d: 2-pass(tohalf+h2i8)=%.2f us (drift=%+.1f%%) vs 1-pass(f32_to_i8)=%.2f us (%.2fx, save %.2f us/call)\n",
                        cols, two_mid, 100.0 * (two_b - two_a) / two_a, one, two_mid / one, two_mid - one);
        }

        const double dense_save = base_total_unfused_ms - opt_total_unfused_ms;
        const double gr_save = gr_wup_off_ms - gr_wup_on_ms;
        const double fuse_upside = opt_s34_unfused_ms - opt_s34_fused_ms;
        std::printf("\n=== SUMMARY R=%d ===\n", rows);
        std::printf("  Dense 221 calls (unfused): base=%.3f ms/step -> opt=%.3f ms/step (save=%.3f ms/step)\n",
                    base_total_unfused_ms, opt_total_unfused_ms, dense_save);
        std::printf("    S1 81x [260,8192]  best=%-18s %.3f ms/step\n", best_names[0].c_str(), opt_s1_ms);
        std::printf("    S2 40x [2048,4096] best=%-18s %.3f ms/step\n", best_names[1].c_str(), opt_s2_ms);
        std::printf("    S34 100x [512,2048] best=%-17s %.3f ms/step\n", best_names[2].c_str(), opt_s34_unfused_ms);
        std::printf("    S34 50x [1024,2048] best=%-17s %.3f ms/step (horizontal pairing upside=%.3f ms/step)\n",
                    best_names[3].c_str(), opt_s34_fused_ms, fuse_upside);
        std::printf("  GR w_up 81x WCache:        off=%.3f ms/step -> on=%.3f ms/step (save=%.3f ms/step)\n",
                    gr_wup_off_ms, gr_wup_on_ms, gr_save);
        std::printf("  TOTAL (221 dense + 81 GR): save=%.3f ms/step (+ %.3f ms/step if 100->50 paired = %.3f ms/step)\n",
                    dense_save + gr_save, fuse_upside, dense_save + gr_save + fuse_upside);
    }
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_dense_i8_r256_opt_for_test(-1);
    md::metal_dense_i8_wcache_clear();
}

}  // namespace

int main(int argc, char** argv) {
    TestStateGuard guard;
    bool force_bench = false;
    bool bench_r256 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") force_bench = true;
        if (std::string_view(argv[i]) == "--bench-r256") bench_r256 = true;
    }

    int bad = 0;
    bad += test_policy();

    g::metal::set_optimize(true);
    md::allow_mm_rows(true);
    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const md::MetalHwTopo real_topo = md::hw_topo();
    const bool real_a10_96g = real_topo.is_apple10 && real_topo.host_ram_bytes >= (96ULL << 30);
    const bool small_cap_env = std::getenv("STRATA_METAL_DENSE_I8_WCACHE_MIB") != nullptr;
    std::printf("Device: %s (gcnArchName=%s, is_apple10=%d, host_ram_gib=%.1f)\n",
                prop.name, prop.gcnArchName, int(real_topo.is_apple10),
                double(real_topo.host_ram_bytes) / double(1ULL << 30));

    if (!real_topo.is_apple10 || !md::mm_rows(512) || (!real_a10_96g && !small_cap_env)) {
        std::printf("SKIP poly_dense_i8_wcache_parity GPU checks: requires Apple10 + Metal 4 MPP "
                    "(and >=96 GiB RAM or explicit STRATA_METAL_DENSE_I8_WCACHE_MIB)\n");
        return bad == 0 ? 0 : 1;
    }

    const md::MetalHwTopo fake_a10_128g = make_topo(true, 17, std::max(real_topo.gpu_cores, 16), 128);
    if (!real_a10_96g) {
        md::set_hw_topo_override_for_test(&fake_a10_128g);
    }

    g::Stream s1 = nullptr;
    g::Stream s2 = nullptr;
    ck(g::stream_create(&s1));
    ck(g::stream_create(&s2));
    struct StreamGuard {
        g::Stream s1 = nullptr, s2 = nullptr;
        ~StreamGuard() {
            if (s2) g::stream_destroy(s2);
            if (s1) g::stream_destroy(s1);
        }
    } sg{s1, s2};

    p::Mmq mmq;
    if (bench_r256) {
        run_bench_r256(mmq, s1);
        return 0;
    }
    for (int nr : {256, 512, 2048}) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "Q8_0 nr=%d nc=2048 R=192", nr);
        bad += test_shape(mmq, s1, nr, 2048, 192, /*k8=*/false, /*mode=*/2, tag);
        std::snprintf(tag, sizeof(tag), "Q8_0_K8 nr=%d nc=2048 R=192", nr);
        bad += test_shape(mmq, s1, nr, 2048, 192, /*k8=*/true, /*mode=*/2, tag);
    }
    bad += test_shape(mmq, s1, 256, 2048, 192, /*k8=*/false, /*mode=*/1, "Q8_0 K256 nr=256 nc=2048 R=192");
    bad += test_fmt_no_alias(mmq, s1);
    bad += test_cross_layer_persistence(mmq, s1);
    bad += test_invalidate_and_clear(mmq, s1);
    bad += test_cross_stream(mmq, s1, s2);
    bad += test_suppress_and_capture(mmq, s1);
    bad += test_arena_full_fallback(mmq, s1);
    bad += test_r256_variants_parity(mmq, s1);
    bad += test_f32_to_i8_row_parity(s1);
    bad += test_mul_f32_direct_parity(mmq, s1);
    bad += test_mul_pair_parity(mmq, s1, real_a10_96g ? nullptr : &fake_a10_128g);
    run_microbench(mmq, s1, force_bench);
    bad += test_gr_wup_wcache_parity(mmq, s1, s2, real_a10_96g ? nullptr : &fake_a10_128g);
    bad += test_release_stream(mmq, s1);

    std::printf("%s poly_dense_i8_wcache_parity: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
