// src/poly/hip_hw_topo_test.cpp - Unit tests for centralized AMD HIP topology and tier defaults.
#include "hip_hw_topo.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void test_parse_gcn_arch() {
    using namespace strata::poly::hip_detail;

    const auto halo = parse_gcn_arch_name("gfx1151:sramecc-:xnack-");
    CHECK(halo.valid && halo.major == 11 && halo.minor == 5 && halo.stepping == 1, "parse gfx1151");
    CHECK(halo.is_strix_halo(), "gfx1151 is_strix_halo");
    CHECK(halo.has_wave32_wmma(), "gfx1151 has_wave32_wmma");
    CHECK(halo.has_gfx11_mall_bypass(), "gfx1151 has_gfx11_mall_bypass");
    CHECK(std::strcmp(hip_release_family_name(halo), "rdna3") == 0, "gfx1151 belongs to rdna3 family");

    const auto rdna4 = parse_gcn_arch_name("gfx1201");
    CHECK(rdna4.valid && rdna4.major == 12 && rdna4.minor == 0 && rdna4.stepping == 1, "parse gfx1201");
    CHECK(rdna4.has_wave32_wmma(), "gfx1201 has_wave32_wmma");
    CHECK(!rdna4.has_gfx11_mall_bypass(), "gfx1201 does not use gfx11 MALL aux bits");
    CHECK(std::strcmp(hip_release_family_name(rdna4), "rdna4") == 0, "gfx1201 rdna4");

    const auto igpu = parse_gcn_arch_name("gfx1103");
    CHECK(igpu.valid && igpu.is_phoenix() && igpu.has_gfx11_mall_bypass(), "parse gfx1103");
    CHECK(std::strcmp(hip_release_family_name(igpu), "igpu") == 0, "gfx1103 igpu");

    const auto strix_pt = parse_gcn_arch_name("gfx1150");
    CHECK(strix_pt.valid && strix_pt.is_strix_point(), "parse gfx1150");
    CHECK(std::strcmp(hip_release_family_name(strix_pt), "igpu") == 0, "gfx1150 igpu");

    const auto rdna2 = parse_gcn_arch_name("gfx1030");
    CHECK(rdna2.valid && !rdna2.has_wave32_wmma() && !rdna2.has_gfx11_mall_bypass(), "parse gfx1030");
    CHECK(std::strcmp(hip_release_family_name(rdna2), "rdna2") == 0, "gfx1030 rdna2");

    const auto rdna1 = parse_gcn_arch_name("gfx1012");
    CHECK(rdna1.valid && std::strcmp(hip_release_family_name(rdna1), "rdna1") == 0, "gfx1012 rdna1");

    const auto mi50 = parse_gcn_arch_name("gfx906:sramecc+:xnack-");
    CHECK(mi50.valid && mi50.is_gfx906() && !mi50.has_wave32_wmma(), "parse gfx906");
    CHECK(std::strcmp(hip_release_family_name(mi50), "gfx906") == 0, "gfx906 family");

    CHECK(!parse_gcn_arch_name(nullptr).valid, "null rejected");
    CHECK(!parse_gcn_arch_name("").valid, "empty rejected");
    CHECK(!parse_gcn_arch_name("sm_120").valid, "non-gfx rejected");
    CHECK(!parse_gcn_arch_name("gfx11").valid, "too short rejected");
    CHECK(!parse_gcn_arch_name("gfx1151extra").valid, "trailing junk rejected");
}

void test_strix_halo_linux_vs_windows_defaults() {
    using namespace strata::poly::hip_detail;

    HipHwTopo linux_halo{};
    linux_halo.arch = parse_gcn_arch_name("gfx1151");
    linux_halo.cu_count = 40;
    linux_halo.is_integrated = true;
    linux_halo.is_windows = false;

    HipTierContext batch_ctx{};
    batch_ctx.all_cached = true;
    batch_ctx.batch = 4;
    batch_ctx.ple_direct = false;
    batch_ctx.free_vram_bytes = uint64_t(8192) << 20;

    const auto ld = resolve_hip_tier_defaults(linux_halo, batch_ctx);
    CHECK(std::strcmp(ld.tier_name, "hip-gfx1151-linux-uma") == 0, "linux halo tier");
    CHECK(ld.full_graph, "linux halo full_graph");
    CHECK(ld.defer_ple_batch_split, "linux halo defers PLE split under batch");
    CHECK(!ld.fold_h2d_in_graph, "linux does not fold Win32 H2D");
    CHECK(ld.shexp_side_stream_overlap && ld.gdn_z_side_stream_overlap, "linux overlap on");
    CHECK(ld.warm_mmap_ple_inline_uniq == 16, "linux warm PLE threshold 16");
    CHECK(ld.df2_codebook_q4 && ld.df2_prefer_q8_weights, "batch Q4 codebook + Q8 DF2 weights");
    CHECK(!ld.mtp_cum_discount_default, "all-cached skips RAM-spill MTP discount");

    HipHwTopo win_halo = linux_halo;
    win_halo.is_windows = true;
    win_halo.is_wddm = true;
    const auto wd_mmap = resolve_hip_tier_defaults(win_halo, batch_ctx);
    CHECK(std::strcmp(wd_mmap.tier_name, "hip-gfx1151-win-uma") == 0, "win halo tier");
    CHECK(!wd_mmap.shexp_side_stream_overlap && !wd_mmap.gdn_z_side_stream_overlap, "win overlap off");
    CHECK(wd_mmap.warm_mmap_ple_inline_uniq == 64, "win warm PLE threshold 64");
    CHECK(!wd_mmap.defer_ple_batch_split, "win warm mmap keeps single graph (e3fd16aed)");
    CHECK(wd_mmap.fold_h2d_in_graph, "win warm mmap folds copy2/copy3 H2D");

    HipTierContext win_direct_ctx = batch_ctx;
    win_direct_ctx.ple_direct = true;
    const auto wd_direct = resolve_hip_tier_defaults(win_halo, win_direct_ctx);
    CHECK(wd_direct.defer_ple_batch_split, "win --ple-direct enables batch PLE split");
    CHECK(!wd_direct.fold_h2d_in_graph, "win --ple-direct disables fused H2D");

    HipTierContext solo_low_vram{};
    solo_low_vram.all_cached = false;
    solo_low_vram.batch = 0;
    solo_low_vram.free_vram_bytes = uint64_t(2048) << 20;
    const auto sd = resolve_hip_tier_defaults(linux_halo, solo_low_vram);
    CHECK(!sd.df2_codebook_q4 && !sd.df2_prefer_q8_weights, "solo keeps exact BF16 codebook");
    CHECK(sd.mtp_cum_discount_default, "partial cache keeps MTP discount");

    const auto off = resolve_hip_tier_defaults(linux_halo, batch_ctx, /*autotune_enabled=*/false);
    CHECK(!off.full_graph && !off.df2_codebook_q4 && !off.df2_prefer_q8_weights, "autotune=0 escape hatch");

    HipHwTopo mi50{};
    mi50.arch = parse_gcn_arch_name("gfx906");
    const auto md = resolve_hip_tier_defaults(mi50, batch_ctx);
    CHECK(!md.full_graph, "gfx906 keeps full_graph off by default");
}

void test_defer_ple_predicate() {
    using namespace strata::poly::hip_detail;
    CHECK(!hip_defer_ple_for_step(/*win=*/true, /*ple_direct=*/false, 1, 4, 8, 32), "win !ple_direct off");
    CHECK(hip_defer_ple_for_step(/*win=*/true, /*ple_direct=*/true, 1, 4, 8, 32), "win ple_direct on");
    CHECK(hip_defer_ple_for_step(/*win=*/false, /*ple_direct=*/false, 1, 4, 8, 32), "linux batch on");
    CHECK(!hip_defer_ple_for_step(/*win=*/false, /*ple_direct=*/false, 1, 4, 3, 32), "R<4 off");
    CHECK(!hip_defer_ple_for_step(/*win=*/false, /*ple_direct=*/false, 1, 4, 32, 32), "R>=stage_min off");
    CHECK(!hip_defer_ple_for_step(/*win=*/false, /*ple_direct=*/false, 0, 4, 8, 32), "split_layers==0 off");
}

void test_tlb_flush_sizes() {
    using namespace strata::poly::hip_detail;
    constexpr size_t kSimpleHeapCache = size_t(2) << 20;
    CHECK(kHipTlbFlushPrimaryBytes > kSimpleHeapCache, "primary TLB flush > 2 MiB SimpleHeap cache");
    CHECK(kHipTlbFlushFallbackBytes > kSimpleHeapCache, "fallback TLB flush > 2 MiB SimpleHeap cache");
    CHECK(kHipTlbFlushFallbackBytes < kHipTlbFlushPrimaryBytes, "fallback TLB flush smaller than primary");
    CHECK((kHipTlbFlushFallbackBytes % (size_t(64) << 10)) == 0, "fallback TLB flush 64 KiB aligned");
}

void test_dxgi_throttle_and_win_guards() {
    using namespace strata::poly::hip_detail;
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    const uint64_t reserve = 512 * kMiB;
    const uint64_t budget = 12000 * kMiB;
    const uint64_t usage = 7500 * kMiB;
    uint64_t b = 0, u = 0;
    HipDxgiThrottleState st{};
    CHECK(st.should_probe(1000, 4096 * kMiB, reserve), "first probe always runs");
    CHECK(!st.try_reuse(1000, 4096 * kMiB, reserve, 0, 0, b, u), "first call cannot reuse");
    st.record(1000, 4096 * kMiB, budget, usage, false);
    CHECK(!st.should_probe(4000, 4096 * kMiB, reserve), "healthy within 5s TTL throttled");
    CHECK(st.try_reuse(4000, 4040 * kMiB, reserve, 0, 0, b, u) && b == budget && u == usage,
          "56 MiB drop (<64 MiB) reuses cached DXGI snapshot");
    CHECK(st.try_reuse(4000, 4152 * kMiB, reserve, 0, 0, b, u) && b == budget && u == usage,
          "56 MiB rise (<64 MiB) reuses cached DXGI snapshot");
    CHECK(!st.try_reuse(4000, 4096 * kMiB, reserve, size_t(64) << 20, 0, b, u),
          "extra_need_bytes > 0 bypasses DXGI throttle");
    CHECK(!st.try_reuse(4000, 4096 * kMiB, reserve, 0, 32 * kMiB, b, u),
          "pending_reclaim_bytes > 0 bypasses DXGI throttle");
    CHECK(st.should_probe(4000, 4032 * kMiB, reserve), ">=64 MiB drop bypasses throttle");
    CHECK(st.should_probe(4000, 4160 * kMiB, reserve), ">=64 MiB post-unmap rise bypasses throttle");
    CHECK(st.should_probe(6000, 4096 * kMiB, reserve), "5s TTL expiry triggers probe");
    CHECK(st.should_probe(500, 4096 * kMiB, reserve), "clock rollback forces probe");
    CHECK(st.should_probe(2000, 900 * kMiB, reserve), "low headroom (<2x reserve) bypasses throttle");
    st.record(2000, 4096 * kMiB, budget, usage, true);
    CHECK(st.should_probe(2100, 4096 * kMiB, reserve), "prior pressure always re-probes");
    st.record(2000, 4096 * kMiB, budget, usage, false);
    st.reset();
    CHECK(st.should_probe(2200, 4096 * kMiB, reserve), "reset forces probe");

    HipHwTopo win_g12{};
    win_g12.arch = parse_gcn_arch_name("gfx1201");
    win_g12.is_windows = true;
    const auto d12 = resolve_hip_tier_defaults(win_g12, HipTierContext{});
    CHECK(!d12.suffix_draft_default, "Win32 gfx12 disables suffix_draft by default");
    CHECK(!resolve_hip_tier_defaults(win_g12, HipTierContext{}, /*autotune_enabled=*/false).suffix_draft_default,
          "Win32 gfx12 keeps suffix_draft crash guard even when autotune is disabled");

    HipHwTopo lin_g12 = win_g12;
    lin_g12.is_windows = false;
    CHECK(resolve_hip_tier_defaults(lin_g12, HipTierContext{}).suffix_draft_default, "Linux gfx12 keeps suffix_draft");
}

}  // namespace

int main() {
    test_parse_gcn_arch();
    test_strix_halo_linux_vs_windows_defaults();
    test_defer_ple_predicate();
    test_tlb_flush_sizes();
    test_dxgi_throttle_and_win_guards();
    if (g_fail != 0) {
        std::fprintf(stderr, "hip_hw_topo_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("hip_hw_topo_test: ALL PASSED\n");
    return 0;
}
