// metal/poly_tests/dense_i8_wcache_parity.cpp - Policy, 0-ULP parity, cross-layer persistence,
// invalidation, cross-stream safety, arena-full fallback, and 30L microbenchmark for the opt-in
// STRATA_METAL_DENSE_I8_WCACHE=1 persistent dense INT8 W_i8 dequant cache.
#include "test_utils.hpp"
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
        md::set_dense_i8_mode(-1);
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
        if (md::metal_dense_i8_wcache_enabled()) {
            std::printf("FAIL policy: default should be OFF when STRATA_METAL_DENSE_I8_WCACHE is unset\n");
            ++bad;
        }
        const md::DqCacheStats st = md::metal_dense_i8_wcache_stats();
        if (st.arena_bytes != 0 || st.active) {
            std::printf("FAIL policy: default OFF allocated arena_bytes=%zu active=%d\n",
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

}  // namespace

int main(int argc, char** argv) {
    TestStateGuard guard;
    bool force_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") force_bench = true;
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
    run_microbench(mmq, s1, force_bench);
    bad += test_release_stream(mmq, s1);

    std::printf("%s poly_dense_i8_wcache_parity: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
