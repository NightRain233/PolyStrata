// metal/poly_tests/muse_q4k_wide_parity.cpp - L1 Parity + Cold-Weight Microbenchmark for:
//   (1) Pure-FP16 Wide-M (R = 17..64) Super-Block Hoisted Q4_K Apple10 Metal 4 MPP
//       GEMM (32x16_k4, 32x16_k8, 64x16_k4, 32x32_k4, auto) and fused Gate+Up+SwiGLU -> FP16.
//   (2) Metal Batched block_size=16 DFlash-2 shared-KV MPP + fallback attention
//       (n_heads=32, n_kv=8, hd=128) and Wide-M Q4_0 df2_a10_q4_ctx_64_32_k4 (M=49..256).
//
// Usage:
//   ./poly_muse_q4k_wide_parity          # Full Wide-M + DF2 B=16 parity & default-OFF contract (CTest)
//   ./poly_muse_q4k_wide_parity --bench  # Cold rotating >=260 MiB Muse 30B Wide-M bench
#include "muse_q4k_parity_common.hpp"

namespace strata::poly::metal_detail {
bool df2_test_attn_batch_f16(const float* q, const void* const* krings, const void* const* vrings,
                             const float* kblk, const float* vblk,
                             const int32_t* meta, int meta_stride, int s_off, int ep_off, size_t meta_bytes,
                             const int64_t* const* tags,
                             float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                             int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                             void* stream);
}  // namespace strata::poly::metal_detail

namespace {

using namespace strata::poly::muse_q4k_test;

// ============================================================================
// Section 1: Default-OFF Contract & Fail-Closed Guard Checks (ALL Macs)
// ============================================================================

int test_default_off_contract(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL default_off: %s\n", msg);
            ++bad;
        }
    };
    ResetAllOverrides guard;

    // Must run BEFORE any override=1 or warm_dense_a10_pipelines() call.
    // Pin autotune=0 (and Muse active) so rollback/OFF checks are independent of host tier.
    p::metal_dense_a10_q4k_wide_set_override(-1);
    md::set_metal_muse_glimmer_override_for_test(1);
    md::set_metal_autotune_override_for_test(0);
    expect(!md::dense_a10_q4k_wide_flag_on(), "q4k_wide flag must be OFF when autotune=0");
    expect(!p::metal_dense_a10_q4k_wide_enabled(), "metal_dense_a10_q4k_wide_enabled() must be OFF when autotune=0");
    expect(!md::dense_a10_q4k_wide_pipelines_probed(), "0 wide pipelines may be probed when OFF");
    expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == 0,
           "0 M64 scratch bytes may be allocated when OFF");
    if (!std::getenv("STRATA_METAL_MUSE_BATCH_DF2")) {
        expect(!md::df2_a10_q4_tm64_flag_on(), "df2_a10_q4_tm64 flag must be OFF when autotune=0");
        expect(!md::df2_a10_q4_tm64_pipeline_probed(), "0 df2_a10_q4_ctx_64_32_k4 pipelines may be probed when OFF");
    }
    // Non-Muse on apple10-ultra-96g+ must keep q4k_wide & tm64 OFF under autotune=1.
    {
        md::MetalHwTopo fake_u = md::hw_topo();
        fake_u.is_apple10 = true;
        fake_u.gpu_gen = 17;
        fake_u.gpu_cores = 64;
        fake_u.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&fake_u);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_muse_glimmer_override_for_test(0);
        expect(!md::dense_a10_q4k_wide_flag_on(), "non-Muse on apple10-ultra-96g+ must keep q4k_wide OFF");
        expect(!p::metal_dense_a10_q4k_wide_enabled(), "non-Muse on apple10-ultra-96g+ must keep q4k_wide disabled");
        expect(!md::dense_a10_q4k_wide_pipelines_probed(), "non-Muse on apple10-ultra-96g+ must probe 0 wide pipelines");
        if (!std::getenv("STRATA_METAL_MUSE_BATCH_DF2")) {
            expect(!md::df2_a10_q4_tm64_flag_on(), "non-Muse on apple10-ultra-96g+ must keep df2_a10_q4_tm64 OFF");
        }
        md::set_hw_topo_override_for_test(nullptr);
    }
    // Non-Muse on apple10-64g+ must also keep q4k_wide & tm64 OFF, and unmeasured tiers (M5 16G / M5 Max 36c)
    // must stay OFF even for MuseGlimmer (zero pipelines probed).
    {
        md::MetalHwTopo fake_64g = md::hw_topo();
        fake_64g.is_apple10 = true;
        fake_64g.gpu_gen = 17;
        fake_64g.gpu_cores = 20;
        fake_64g.host_ram_bytes = uint64_t(64) << 30;
        md::set_hw_topo_override_for_test(&fake_64g);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_muse_glimmer_override_for_test(0);
        expect(!md::dense_a10_q4k_wide_flag_on(), "non-Muse on apple10-64g+ must keep q4k_wide OFF");
        expect(!p::metal_dense_a10_q4k_wide_enabled(), "non-Muse on apple10-64g+ must keep q4k_wide disabled");
        expect(!md::dense_a10_q4k_wide_pipelines_probed(), "non-Muse on apple10-64g+ must probe 0 wide pipelines");
        if (!std::getenv("STRATA_METAL_MUSE_BATCH_DF2")) {
            expect(!md::df2_a10_q4_tm64_flag_on(), "non-Muse on apple10-64g+ must keep df2_a10_q4_tm64 OFF");
        }
        // Graduated on apple10-64g+ strictly for MuseGlimmer (flag check only, before override=0 zero-probe checks).
        md::set_metal_muse_glimmer_override_for_test(1);
        expect(md::dense_a10_q4k_wide_flag_on(), "MuseGlimmer on apple10-64g+ must enable q4k_wide");
        if (!std::getenv("STRATA_METAL_MUSE_BATCH_DF2")) {
            expect(md::df2_a10_q4_tm64_flag_on(), "MuseGlimmer on apple10-64g+ must enable df2_a10_q4_tm64");
        }
        // Unmeasured M5 Max 36c 128 GiB must stay OFF even for MuseGlimmer.
        md::MetalHwTopo fake_max = fake_64g;
        fake_max.gpu_cores = 36;
        fake_max.host_ram_bytes = uint64_t(128) << 30;
        md::set_hw_topo_override_for_test(&fake_max);
        expect(!md::dense_a10_q4k_wide_flag_on(), "unmeasured M5 Max must keep q4k_wide OFF");
        expect(!p::metal_dense_a10_q4k_wide_enabled(), "unmeasured M5 Max must keep q4k_wide disabled");
        expect(!md::dense_a10_q4k_wide_pipelines_probed(), "unmeasured M5 Max must probe 0 wide pipelines");
        if (!std::getenv("STRATA_METAL_MUSE_BATCH_DF2")) {
            expect(!md::df2_a10_q4_tm64_flag_on(), "unmeasured M5 Max must keep df2_a10_q4_tm64 OFF");
        }
        if (!std::getenv("STRATA_METAL_MUSE_Q4K_W4")) {
            expect(!p::metal_muse_q4k_w4_flag_on(), "unmeasured M5 Max must keep muse_q4k_w4 OFF");
            expect(!p::metal_muse_q4k_w4_enabled(), "unmeasured M5 Max must keep muse_q4k_w4 disabled");
            expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "unmeasured M5 Max must probe 0 W4 pipelines");
        }
        // apple10-64g+ (Pro 20c) graduates muse_q4k_w4 ON strictly for MuseGlimmer (flag check only, 0 probed),
        // and stays OFF when non-Muse or autotune=0.
        md::set_hw_topo_override_for_test(&fake_64g);
        if (!std::getenv("STRATA_METAL_MUSE_Q4K_W4")) {
            expect(p::metal_muse_q4k_w4_flag_on(), "apple10-64g+ MuseGlimmer must enable muse_q4k_w4");
            expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "flag_on check must probe 0 W4 pipelines");
            md::set_metal_muse_glimmer_override_for_test(0);
            expect(!p::metal_muse_q4k_w4_flag_on(), "apple10-64g+ non-Muse must keep muse_q4k_w4 OFF");
            expect(!p::metal_muse_q4k_w4_enabled(), "apple10-64g+ non-Muse must keep muse_q4k_w4 disabled");
            md::set_metal_muse_glimmer_override_for_test(1);
            md::set_metal_autotune_override_for_test(0);
            expect(!p::metal_muse_q4k_w4_flag_on(), "apple10-64g+ autotune=0 must keep muse_q4k_w4 OFF");
            expect(!p::metal_muse_q4k_w4_enabled(), "apple10-64g+ autotune=0 must keep muse_q4k_w4 disabled");
            md::set_metal_autotune_override_for_test(1);
        }
        md::set_hw_topo_override_for_test(nullptr);
    }
    md::set_metal_muse_glimmer_override_for_test(-1);
    md::set_metal_autotune_override_for_test(-1);

    // Explicit override=0 must remain OFF with 0 probe & 0 bytes
    p::metal_dense_a10_q4k_wide_set_override(0);
    p::metal_muse_q4k_w4_set_override(0);
    expect(!p::metal_dense_a10_q4k_wide_enabled(), "override=0 must disable q4k_wide");
    expect(!md::dense_a10_q4k_wide_pipelines_probed(), "override=0 must probe 0 wide pipelines");
    expect(!p::metal_muse_q4k_w4_flag_on(), "override=0 must disable muse_q4k_w4_flag_on");
    expect(!p::metal_muse_q4k_w4_enabled(), "override=0 must disable muse_q4k_w4");
    expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "override=0 must probe 0 W4 pipelines");
    expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == 0,
           "override=0 must allocate 0 wide scratch bytes");
    expect(p::metal_dense_a10_xh_buf(6656, 48, false, s) == nullptr,
           "xh_buf(6656, 48) must fail closed when q4k_wide is OFF");
    expect(p::metal_dense_a10_xh_buf(19968, 32, true, s) == nullptr,
           "xh_buf(19968, 32, sh) must fail closed when q4k_wide is OFF");
    expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == 0,
           "xh_buf calls while OFF must allocate 0 M64 scratch bytes");

    // optimize=false must fail closed even with all overrides=1 (without probing!)
    p::metal_dense_a10_set_override(1);
    p::metal_dense_a10_q4k_hoist_set_override(1);
    p::metal_dense_a10_q4k_wide_set_override(1);
    p::metal_muse_q4k_w4_set_override(1);
    g::metal::set_optimize(false);
    expect(!p::metal_dense_a10_q4k_wide_enabled(), "optimize=false must fail closed on q4k_wide");
    expect(!md::dense_a10_q4k_wide_pipelines_probed(), "optimize=false must probe 0 wide pipelines");
    expect(!p::metal_muse_q4k_w4_enabled(), "optimize=false must fail closed on muse_q4k_w4");
    expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "optimize=false must probe 0 W4 pipelines");
    expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == 0,
           "optimize=false must allocate 0 wide scratch bytes");
    g::metal::set_optimize(true);

    // FORCE_M3=1 must fail closed on muse_q4k_w4 without probing W4 pipelines
    md::set_metal_force_m3_override_for_test(1);
    expect(!p::metal_muse_q4k_w4_enabled(), "FORCE_M3=1 must fail closed on muse_q4k_w4");
    expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "FORCE_M3=1 must probe 0 W4 pipelines");
    md::set_metal_force_m3_override_for_test(-1);

    // q4k_hoist=0 must fail closed on q4k_wide without probing wide pipelines
    p::metal_dense_a10_q4k_hoist_set_override(0);
    expect(!p::metal_dense_a10_q4k_wide_enabled(), "q4k_hoist=0 must fail closed on q4k_wide");
    expect(!md::dense_a10_q4k_wide_pipelines_probed(), "q4k_hoist=0 must probe 0 wide pipelines");

    // Non-Apple10 simulated via hw_topo override must fail closed without probing wide or W4 pipelines
    {
        md::MetalHwTopo fake_a9 = md::hw_topo();
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_dense_a10_q4k_hoist_set_override(1);
        p::metal_dense_a10_q4k_wide_set_override(1);
        p::metal_muse_q4k_w4_set_override(1);
        expect(!p::metal_dense_a10_q4k_wide_enabled(), "Apple9 must fail closed on q4k_wide=1");
        expect(!md::dense_a10_q4k_wide_pipelines_probed(), "Apple9 must probe 0 wide pipelines");
        expect(!p::metal_muse_q4k_w4_enabled(), "Apple9 must fail closed on muse_q4k_w4=1");
        expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(), "Apple9 must probe 0 W4 pipelines");
        expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == 0,
               "Apple9 must allocate 0 wide scratch bytes");
        md::set_hw_topo_override_for_test(nullptr);
    }

    // Reset overrides cleanly so subsequent checks start fresh
    p::metal_muse_q4k_w4_set_override(-1);
    p::metal_dense_a10_q4k_wide_set_override(-1);
    p::metal_dense_a10_q4k_hoist_set_override(-1);
    p::metal_dense_a10_set_override(-1);

    std::printf("Section 1 (Default-OFF & fail-closed contract): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 1B: Muse State Fingerprint Tail Sensitivity (ALL Macs, Pure CPU)
// ============================================================================

int test_state_fingerprint_tail_sensitivity() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL state_fingerprint: %s\n", msg);
            ++bad;
        }
    };

    constexpr int n_swa = 39;
    constexpr int keep = 4096;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int64_t pos = 4096;

    // 1) Q8_0 SWA layout: per layer = [k_codes, k_scales, v_codes, v_scales]
    {
        constexpr size_t code_row = size_t(n_kv) * size_t(head_dim);
        constexpr size_t scale_row = size_t(n_kv) * size_t(head_dim / 32) * sizeof(uint16_t);
        constexpr size_t v_scales_b = size_t(keep) * scale_row;
        constexpr size_t v_codes_b = size_t(keep) * code_row;
        constexpr size_t total_b = size_t(n_swa) * 2u * size_t(keep) * (code_row + scale_row);
        std::vector<uint8_t> buf(total_b, 0x3Cu);

        const uint64_t base_h = p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, true);
        expect(base_h == p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, true),
               "Q8_0 fingerprint must be deterministic");

        // Mutate 1 byte in V_scales & V_codes at slot = keep-1 (last token), keep-15, and keep-32
        const int slots[] = {keep - 1, keep - 15, keep - 32};
        for (int sl : slots) {
            const size_t vs_off = total_b - v_scales_b + size_t(sl) * scale_row + (scale_row - 1u);
            buf[vs_off] ^= 0x01u;
            const uint64_t h_vs = p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, true);
            buf[vs_off] ^= 0x01u;
            expect(h_vs != base_h, "Q8_0 V_scales tail slot 1-byte mutation must change fingerprint");

            const size_t vc_off = total_b - v_scales_b - v_codes_b + size_t(sl) * code_row + (code_row - 1u);
            buf[vc_off] ^= 0x01u;
            const uint64_t h_vc = p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, true);
            buf[vc_off] ^= 0x01u;
            expect(h_vc != base_h, "Q8_0 V_codes tail slot 1-byte mutation must change fingerprint");
        }
    }

    // 2) FP16 SWA layout: per layer = [keys, vals]
    {
        constexpr size_t code_row = size_t(n_kv) * size_t(head_dim) * sizeof(uint16_t);
        constexpr size_t v_fp16_b = size_t(keep) * code_row;
        constexpr size_t total_b = size_t(n_swa) * 2u * size_t(keep) * code_row;
        std::vector<uint8_t> buf(total_b, 0xA5u);

        const uint64_t base_h = p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, false);
        expect(base_h == p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, false),
               "FP16 fingerprint must be deterministic");

        const int slots[] = {keep - 1, keep - 15, keep - 32};
        for (int sl : slots) {
            const size_t vf_off = total_b - v_fp16_b + size_t(sl) * code_row + (code_row - 1u);
            buf[vf_off] ^= 0x01u;
            const uint64_t h_vf = p::muse_df2_state_fingerprint(buf.data(), buf.size(), pos, keep, n_kv, head_dim, false);
            buf[vf_off] ^= 0x01u;
            expect(h_vf != base_h, "FP16 V tail slot 1-byte mutation must change fingerprint");
        }
    }

    // 3) Short / edge-size buffers must be bounds-safe and detect last-byte mutation
    expect(p::muse_df2_state_fingerprint(nullptr, 0, 0, keep, n_kv, head_dim, true) != 0,
           "empty buffer fingerprint must be non-zero FNV basis");
    for (size_t sz : {size_t(1), size_t(17), size_t(1024)}) {
        std::vector<uint8_t> small(sz, 0x5Au);
        const uint64_t h0 = p::muse_df2_state_fingerprint(small.data(), small.size(), 64, keep, n_kv, head_dim, true);
        small[sz - 1] ^= 0x80u;
        const uint64_t h1 = p::muse_df2_state_fingerprint(small.data(), small.size(), 64, keep, n_kv, head_dim, true);
        expect(h0 != h1, "short buffer last-byte mutation must change fingerprint");
    }

    std::printf("Section 1B (Muse state fingerprint tail sensitivity, Q8_0 + FP16): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 2: Scratch, Eligibility & Bounds Checks (Apple10)
// ============================================================================

int test_scratch_and_bounds(g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL scratch/bounds: %s\n", msg);
            ++bad;
        }
    };

    expect(p::metal_dense_a10_q4k_wide_enabled(), "Apple10: q4k_wide must be enabled");
    expect(md::dense_a10_q4k_wide_pipelines_probed(), "Apple10: wide pipelines must be probed");

    // Trigger lazy M64 scratch via xh_buf for R=64
    void* p_main = p::metal_dense_a10_xh_buf(6656, 64, /*use_sh_slot=*/false, s);
    void* p_ffn  = p::metal_dense_a10_xh_buf(19968, 64, /*use_sh_slot=*/true, s);
    expect(p_main != nullptr, "xh_wide_main(6656, 64) must succeed");
    expect(p_ffn != nullptr, "xh_wide_ffn(19968, 64) must succeed");
    expect(p_main != p_ffn, "xh_wide_main and xh_wide_ffn must not alias");

    const size_t want_m64_bytes = (64ULL * 8192ULL * 2ULL) + (64ULL * 20480ULL * 2ULL);
    expect(md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() == want_m64_bytes,
           "M64 scratch size must equal 1.0 MiB + 2.5 MiB = 3.5 MiB");

    // Out-of-bounds checks
    expect(p::metal_dense_a10_xh_buf(8448, 64, false, s) == nullptr, "xh_wide_main > 1.0 MiB must fail");
    expect(p::metal_dense_a10_xh_buf(20736, 64, true, s) == nullptr, "xh_wide_ffn > 2.5 MiB must fail");
    expect(p::metal_dense_a10_xh_buf(6656, 65, false, s) == nullptr, "rows=65 must fail");

    // Eligibility checks
    const int pair[2] = {4096, 4096};
    for (int r : {17, 24, 32, 33, 48, 63, 64}) {
        expect(p::metal_dense_a10_fits(kQ4kType, 6656, 8192, r), "fits(Q4_K, 6656, 8192, R) must be true");
        expect(p::metal_dense_a10_many_fits(kQ4kType, 6656, pair, 2, r), "many_fits(Q4_K, R) must be true");
        expect(p::metal_dense_a10_head_fits(kQ4kType, 6656, 202048, r), "head_fits(Q4_K, R) must be true");
        expect(p::metal_dense_a10_q4k_hoist_gu_swiglu_supported(kQ4kType, kQ4kType, kQ4kType, 6656, 19968, 6656, r),
               "gu_swiglu_supported(Q4_K, R) must be true");
    }
    expect(!p::metal_dense_a10_fits(kQ4kType, 6656, 8192, 65), "fits(Q4_K, R=65) must be false");
    expect(!p::metal_dense_a10_many_fits(kQ4kType, 6656, pair, 2, 65), "many_fits(Q4_K, R=65) must be false");
    expect(!p::metal_dense_a10_head_fits(kQ4kType, 6656, 202048, 65), "head_fits(Q4_K, R=65) must be false");
    expect(!p::metal_dense_a10_q4k_hoist_gu_swiglu_supported(kQ4kType, kQ4kType, kQ4kType, 6656, 19968, 6656, 65),
           "gu_swiglu_supported(Q4_K, R=65) must be false");

    std::printf("Section 2 (M64 scratch & eligibility guards): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 3: Wide-M Q4_K L1 Parity (All 5 Kernels + Auto + Multi-Matrix + Scale)
// ============================================================================

int test_q4k_wide_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const char* kNames[8] = {
        "auto", "32x16_k4", "32x16_k8", "64x16_k4", "32x32_k4",
        "rw_32x16_k64", "rw_32x32_k32", "rw_64x16_k64",
    };
    const int all_rows[] = {17, 24, 31, 32, 33, 48, 63, 64};

    auto check_result = [&](const char* label, const ErrorStats& st,
                            double max_abs_tol = 2e-2, double rel_l2_tol = 2e-3, double cos_tol = 0.99999) {
        const bool ok = (st.nonfin == 0) && (st.max_abs <= max_abs_tol) &&
                        (st.rel_l2 <= rel_l2_tol) && (st.cos_sim >= cos_tol);
        if (!ok) {
            std::printf("FAIL %s: nonfin=%d max_abs=%.5g rel_L2=%.5g cos=%.8f\n",
                        label, st.nonfin, st.max_abs, st.rel_l2, st.cos_sim);
            ++bad;
        }
    };

    // 3A. Non-multiple-of-16/32 tail shapes across ALL 8 row counts and ALL 4 GEMM kernels + auto
    struct ShapeCfg {
        const char* name;
        int ni;
        int no;
        int max_unique;
        bool full_rows;
        bool check_scale;
    };
    const ShapeCfg shapes[] = {
        {"tail_256x513",    256,    513,  513, true,  true},
        {"tail_512x1000",   512,   1000, 1000, true,  true},
        {"muse_6656x512",  6656,    512,  512, true,  false},
        {"muse_4096x6656", 4096,   6656, 1021, false, false},
        {"muse_6656x8192", 6656,   8192, 1021, false, true},
        {"muse_6656x19968",6656,  19968, 1021, false, false},
        {"muse_19968x6656",19968,  6656, 1021, false, false},
        {"muse_6656x202048",6656,202048, 1021, false, false},
    };

    for (const auto& sc : shapes) {
        QuantMatrixQ4k wm;
        wm.init(sc.ni, sc.no, sc.max_unique, rng);
        const int max_r = 64;
        auto h_x_f32 = rand_f32(size_t(max_r) * size_t(sc.ni), rng, -0.4f, 0.4f);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_y(size_t(max_r) * size_t(sc.no) * sizeof(float));

        std::vector<int> row_list;
        if (sc.full_rows) {
            row_list.assign(std::begin(all_rows), std::end(all_rows));
        } else if (sc.no >= 200000) {
            row_list = {17, 32, 33, 64};
        } else {
            row_list = {17, 24, 31, 32, 33, 48, 63, 64};
        }

        for (int R : row_list) {
            const auto ref = wm.ref_gemm_f64(h_x_ref, R, 1.0f);
            const void* ws[1] = {wm.d_w->ptr};
            float* ys[1] = {d_y.as<float>()};
            const int nos[1] = {sc.no};

            // Test every explicit kernel_id = 1..7 plus auto (0)
            const int kid_end = 7;
            for (int kid = 0; kid <= kid_end; ++kid) {
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(sc.no) * sizeof(float), s));
                const bool ok = md::dense_a10_q4k_wide_mul_many_f16_explicit(
                    ws, d_x_h.ptr, ys, nos, 1, sc.ni, R, 1.0f, kid, s);
                if (!ok) {
                    std::printf("FAIL launch %s R=%d kid=%s\n", sc.name, R, kNames[kid]);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_y.read<float>(size_t(R) * size_t(sc.no));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "Q4K_wide %s R=%d k=%s", sc.name, R, kNames[kid]);
                check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()));
            }

            // Also verify top-level public API routing (mul_f16 / hoist_mul_f16 / mul_f16_head)
            if (R == 24 || R == 48 || R == 64) {
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(sc.no) * sizeof(float), s));
                const bool ok = (sc.no >= 200000)
                                    ? p::metal_dense_a10_mul_f16_head(kQ4kType, wm.d_w->ptr, d_x_h.ptr,
                                                                      d_y.as<float>(), sc.ni, sc.no, R, s)
                                    : p::metal_dense_a10_mul_f16(kQ4kType, wm.d_w->ptr, d_x_h.ptr,
                                                                 d_y.as<float>(), sc.ni, sc.no, R, s);
                if (!ok) {
                    std::printf("FAIL public API %s R=%d\n", sc.name, R);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto got = d_y.read<float>(size_t(R) * size_t(sc.no));
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "Q4K_wide_pub %s R=%d", sc.name, R);
                    check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()));
                }
            }

            // Epilogue scale != 1.0f check (public API + direct rw kernels 5, 6, 7)
            if (sc.check_scale && (R == 17 || R == 33 || R == 64)) {
                const float scale_v = (R == 33) ? -0.375f : 0.625f;
                const auto ref_sc = wm.ref_gemm_f64(h_x_ref, R, scale_v);
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(sc.no) * sizeof(float), s));
                if (!p::metal_dense_a10_q4k_hoist_mul_f16(wm.d_w->ptr, d_x_h.ptr, d_y.as<float>(),
                                                          sc.ni, sc.no, R, scale_v, s)) {
                    std::printf("FAIL scale launch %s R=%d scale=%.3f\n", sc.name, R, scale_v);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto got = d_y.read<float>(size_t(R) * size_t(sc.no));
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "Q4K_wide_scale %s R=%d s=%.3f", sc.name, R, scale_v);
                    check_result(lbl, compute_stats(got.data(), ref_sc.data(), ref_sc.size()));
                }
                for (int kid : {5, 6, 7}) {
                    ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(sc.no) * sizeof(float), s));
                    if (!md::dense_a10_q4k_wide_mul_many_f16_explicit(
                            ws, d_x_h.ptr, ys, nos, 1, sc.ni, R, scale_v, kid, s)) {
                        std::printf("FAIL rw scale launch %s R=%d kid=%s\n", sc.name, R, kNames[kid]);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        auto got = d_y.read<float>(size_t(R) * size_t(sc.no));
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "Q4K_wide_scale %s R=%d k=%s s=%.3f",
                                      sc.name, R, kNames[kid], scale_v);
                        check_result(lbl, compute_stats(got.data(), ref_sc.data(), ref_sc.size()));
                    }
                }
            }
        }
    }

    // 3B. Multi-matrix count=2 parity (wq+wgate, wk+wv, and non-multiple tail pair)
    struct PairCfg {
        const char* name;
        int ni;
        int no0;
        int no1;
    };
    const PairCfg pairs[] = {
        {"pair_tail_512x513_1000",  512,  513, 1000},
        {"pair_wk_wv_6656x256_256", 6656,  256,  256},
        {"pair_wq_wg_6656x4096x2",  6656, 4096, 4096},
    };
    for (const auto& pc : pairs) {
        QuantMatrixQ4k w0, w1;
        w0.init(pc.ni, pc.no0, 1021, rng);
        w1.init(pc.ni, pc.no1, 1021, rng);
        auto h_x_f32 = rand_f32(64u * size_t(pc.ni), rng, -0.4f, 0.4f);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_y0(64u * size_t(pc.no0) * sizeof(float));
        Buffer d_y1(64u * size_t(pc.no1) * sizeof(float));

        const void* ws[2] = {w0.d_w->ptr, w1.d_w->ptr};
        float* ys[2] = {d_y0.as<float>(), d_y1.as<float>()};
        const int nos[2] = {pc.no0, pc.no1};

        for (int R : {17, 31, 32, 33, 48, 63, 64}) {
            const auto ref0 = w0.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ref1 = w1.ref_gemm_f64(h_x_ref, R, 1.0f);
            for (int kid = 0; kid <= 7; ++kid) {
                ck(g::memset_async(d_y0.ptr, 0xFF, size_t(R) * size_t(pc.no0) * sizeof(float), s));
                ck(g::memset_async(d_y1.ptr, 0xFF, size_t(R) * size_t(pc.no1) * sizeof(float), s));
                const bool ok = (kid == 0)
                                    ? p::metal_dense_a10_mul_many_f16(kQ4kType, ws, d_x_h.ptr, ys, nos, 2, pc.ni, R, s)
                                    : md::dense_a10_q4k_wide_mul_many_f16_explicit(ws, d_x_h.ptr, ys, nos, 2,
                                                                                   pc.ni, R, 1.0f, kid, s);
                if (!ok) {
                    std::printf("FAIL multi %s R=%d kid=%s\n", pc.name, R, kNames[kid]);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto g0 = d_y0.read<float>(size_t(R) * size_t(pc.no0));
                auto g1 = d_y1.read<float>(size_t(R) * size_t(pc.no1));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "%s[0] R=%d k=%s", pc.name, R, kNames[kid]);
                check_result(lbl, compute_stats(g0.data(), ref0.data(), ref0.size()));
                std::snprintf(lbl, sizeof(lbl), "%s[1] R=%d k=%s", pc.name, R, kNames[kid]);
                check_result(lbl, compute_stats(g1.data(), ref1.data(), ref1.size()));
            }
        }
    }

    // 3B2. Multi-matrix count=4 parity (wq+wgate+wk+wv & non-multiple tail quad) for Wide rw kernels 5..7 + auto
    {
        struct QuadCfg {
            const char* name;
            int ni;
            int nos[4];
        };
        const QuadCfg quads[] = {
            {"quad_tail_512",      512,  {513,  257, 129,  65}},
            {"quad_qkvg_6656",    6656,  {4096, 4096, 256, 256}},
        };
        for (const auto& qc : quads) {
            QuantMatrixQ4k w[4];
            for (int j = 0; j < 4; ++j) w[j].init(qc.ni, qc.nos[j], 1021, rng);
            auto h_x_f32 = rand_f32(64u * size_t(qc.ni), rng, -0.4f, 0.4f);
            auto h_x_f16 = f32_to_f16_vec(h_x_f32);
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
            d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            std::unique_ptr<Buffer> d_y[4];
            const void* ws[4]{};
            float* ys[4]{};
            for (int j = 0; j < 4; ++j) {
                d_y[j] = std::make_unique<Buffer>(64u * size_t(qc.nos[j]) * sizeof(float));
                ws[j] = w[j].d_w->ptr;
                ys[j] = d_y[j]->as<float>();
            }
            for (int R : {17, 24, 32, 48, 64}) {
                const float sc = (R == 24 || R == 48) ? 0.75f : 1.0f;
                std::vector<double> refs[4];
                for (int j = 0; j < 4; ++j) refs[j] = w[j].ref_gemm_f64(h_x_ref, R, sc);
                for (int kid : {0, 5, 6, 7}) {
                    for (int j = 0; j < 4; ++j) {
                        ck(g::memset_async(d_y[j]->ptr, 0xFF, size_t(R) * size_t(qc.nos[j]) * sizeof(float), s));
                    }
                    const bool ok = (kid == 0 && sc == 1.0f)
                                        ? p::metal_dense_a10_mul_many_f16(kQ4kType, ws, d_x_h.ptr, ys, qc.nos, 4, qc.ni, R, s)
                                        : md::dense_a10_q4k_wide_mul_many_f16_explicit(ws, d_x_h.ptr, ys, qc.nos, 4,
                                                                                       qc.ni, R, sc, kid, s);
                    if (!ok) {
                        std::printf("FAIL quad %s R=%d kid=%s\n", qc.name, R, kNames[kid]);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < 4; ++j) {
                        auto gj = d_y[j]->read<float>(size_t(R) * size_t(qc.nos[j]));
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "%s[%d] R=%d k=%s s=%.2f", qc.name, j, R, kNames[kid], sc);
                        check_result(lbl, compute_stats(gj.data(), refs[j].data(), refs[j].size()));
                    }
                }
            }
        }
    }

    // 3B3. Hoist (R=2..16) TK=64 direct-rw kernels (poly_a10_q4k_hoist_coop_16_k64_{k4,k8})
    {
        struct HoistQuadCfg {
            const char* name;
            int ni;
            int count;
            int nos[4];
        };
        const HoistQuadCfg hcfgs[] = {
            {"hoist_k64_tail_512",      512,  4, {513,  257, 129,  65}},
            {"hoist_k64_qkvg_6656",    6656,  4, {4096, 4096, 256, 256}},
            {"hoist_k64_dn_19968",    19968,  1, {6656,    0,   0,   0}},
        };
        for (const auto& hc : hcfgs) {
            QuantMatrixQ4k w[4];
            for (int j = 0; j < hc.count; ++j) w[j].init(hc.ni, hc.nos[j], 1021, rng);
            auto h_x_f32 = rand_f32(16u * size_t(hc.ni), rng, -0.4f, 0.4f);
            auto h_x_f16 = f32_to_f16_vec(h_x_f32);
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
            d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            std::unique_ptr<Buffer> d_y[4];
            const void* ws[4]{};
            float* ys[4]{};
            for (int j = 0; j < hc.count; ++j) {
                d_y[j] = std::make_unique<Buffer>(16u * size_t(hc.nos[j]) * sizeof(float));
                ws[j] = w[j].d_w->ptr;
                ys[j] = d_y[j]->as<float>();
            }
            for (int R : {2, 8, 12, 16}) {
                const float sc = (R == 12) ? -0.5f : 1.0f;
                std::vector<double> refs[4];
                for (int j = 0; j < hc.count; ++j) refs[j] = w[j].ref_gemm_f64(h_x_ref, R, sc);
                for (int ksg : {4, 8}) {
                    for (int j = 0; j < hc.count; ++j) {
                        ck(g::memset_async(d_y[j]->ptr, 0xFF, size_t(R) * size_t(hc.nos[j]) * sizeof(float), s));
                    }
                    if (!md::dense_a10_q4k_hoist_k64_mul_many_f16_explicit(
                            ws, d_x_h.ptr, ys, hc.nos, hc.count, hc.ni, R, sc, ksg, s)) {
                        std::printf("FAIL hoist_k64 %s R=%d ksg=%d\n", hc.name, R, ksg);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < hc.count; ++j) {
                        auto gj = d_y[j]->read<float>(size_t(R) * size_t(hc.nos[j]));
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "%s[%d] R=%d k64_k%d s=%.2f",
                                      hc.name, j, R, ksg, sc);
                        check_result(lbl, compute_stats(gj.data(), refs[j].data(), refs[j].size()));
                    }
                }
            }
        }
    }

    // 3C. Kernel 5: Fused Gate+Up+SwiGLU -> FP16 (poly_a10_q4k_wide_gu_swiglu_32x16_kh4)
    struct GuCfg {
        const char* name;
        int ni;
        int n_ff;
    };
    const GuCfg gus[] = {
        {"gu_tail_512x513",    512,   513},
        {"gu_muse_6656x19968", 6656, 19968},
    };
    for (const auto& gc : gus) {
        QuantMatrixQ4k wg, wu;
        wg.init(gc.ni, gc.n_ff, 1021, rng);
        wu.init(gc.ni, gc.n_ff, 1021, rng);
        auto h_x_f32 = rand_f32(64u * size_t(gc.ni), rng, -0.35f, 0.35f);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_f32(h_x_f32);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_out_h(64u * size_t(gc.n_ff) * sizeof(uint16_t));

        for (int R : all_rows) {
            const auto rg = wg.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ru = wu.ref_gemm_f64(h_x_ref, R, 1.0f);
            std::vector<double> ref_swi(size_t(R) * size_t(gc.n_ff));
            double ref_max_abs = 0.0;
            for (size_t i = 0; i < ref_swi.size(); ++i) {
                const double g = rg[i];
                const double sig = (g > -80.0) ? (g / (1.0 + std::exp(-g))) : 0.0;
                const double v = std::clamp(sig * ru[i], -65504.0, 65504.0);
                ref_swi[i] = v;
                ref_max_abs = std::max(ref_max_abs, std::fabs(v));
            }
            // Keep tight 2e-2 max_abs on unit/small-magnitude shapes; scale FP16-output max_abs with ref_max_abs
            // on large-K shapes (e.g. K=6656 where silu(g)*u reaches ~200 and FP16 ULP alone is 0.125).
            const double swi_max_tol = (ref_max_abs <= 10.0) ? 2e-2 : std::max(0.05, 0.003 * ref_max_abs);

            // Explicit launcher (with caller x_h)
            ck(g::memset_async(d_out_h.ptr, 0xFF, size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t), s));
            std::vector<float> exp_got_f32;
            if (!md::dense_a10_q4k_wide_gu_swiglu_f16_explicit(wg.d_w->ptr, wu.d_w->ptr, d_x_h.ptr,
                                                               d_out_h.ptr, gc.ni, gc.n_ff, R, s)) {
                std::printf("FAIL gu_swiglu explicit %s R=%d\n", gc.name, R);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                exp_got_f32 = f16_to_f32_vec(d_out_h.read<uint16_t>(size_t(R) * size_t(gc.n_ff)));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "gu_swiglu_exp %s R=%d", gc.name, R);
                check_result(lbl, compute_stats(exp_got_f32.data(), ref_swi.data(), ref_swi.size()),
                             swi_max_tol, 2e-3, 0.99999);
            }

            // Cross-check against chunked hoist_c16 (poly_a10_q4k_hoist_gu_swiglu_coop_16_kh4) at R in {32, 64}
            if ((R == 32 || R == 64) && !exp_got_f32.empty()) {
                Buffer d_c16_h(size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t));
                ck(g::memset_async(d_c16_h.ptr, 0xFF, size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t), s));
                p::metal_dense_a10_q4k_wide_set_override(0);
                bool c16_ok = true;
                for (int r0 = 0; r0 < R && c16_ok; r0 += 16) {
                    const void* xh_sub = static_cast<const uint8_t*>(d_x_h.ptr) + size_t(r0) * size_t(gc.ni) * 2u;
                    void* out_sub = static_cast<uint8_t*>(d_c16_h.ptr) + size_t(r0) * size_t(gc.n_ff) * 2u;
                    c16_ok = p::metal_dense_a10_q4k_hoist_gu_swiglu_f16(
                        wg.d_w->ptr, wu.d_w->ptr, nullptr, xh_sub, out_sub, gc.ni, gc.n_ff, 16, s);
                }
                p::metal_dense_a10_q4k_wide_set_override(1);
                if (!c16_ok) {
                    std::printf("FAIL gu_swiglu hoist_c16 ref launch %s R=%d\n", gc.name, R);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto c16_f32 = f16_to_f32_vec(d_c16_h.read<uint16_t>(size_t(R) * size_t(gc.n_ff)));
                    const auto st_c16 = compute_stats_f32(exp_got_f32.data(), c16_f32.data(), c16_f32.size());
                    const double c16_tol = std::max(0.02, 0.002 * ref_max_abs);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "gu_swiglu_vs_c16 %s R=%d", gc.name, R);
                    check_result(lbl, st_c16, c16_tol, 5e-4, 0.999999);
                }
            }

            // Public launcher (taking x_f32 -> internal xh_wide_main -> out_f16 in xh_wide_ffn!)
            if (R == 17 || R == 32 || R == 48 || R == 64) {
                void* out_slot = p::metal_dense_a10_xh_buf(gc.n_ff, R, /*use_sh_slot=*/true, s);
                if (!out_slot) {
                    std::printf("FAIL gu_swiglu xh_wide_ffn null %s R=%d\n", gc.name, R);
                    ++bad;
                } else {
                    ck(g::memset_async(out_slot, 0xFF, size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t), s));
                    if (!p::metal_dense_a10_q4k_hoist_gu_swiglu_f16(wg.d_w->ptr, wu.d_w->ptr,
                                                                    d_x_f32.as<float>(), nullptr,
                                                                    out_slot, gc.ni, gc.n_ff, R, s)) {
                        std::printf("FAIL gu_swiglu public %s R=%d\n", gc.name, R);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        std::vector<uint16_t> got_bits(size_t(R) * size_t(gc.n_ff));
                        ck(g::memcpy_sync(got_bits.data(), out_slot, got_bits.size() * sizeof(uint16_t),
                                          g::kDeviceToHost));
                        auto got_f32 = f16_to_f32_vec(got_bits);
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "gu_swiglu_pub %s R=%d", gc.name, R);
                        check_result(lbl, compute_stats(got_f32.data(), ref_swi.data(), ref_swi.size()),
                                     swi_max_tol, 2e-3, 0.99999);
                    }
                }
            }
        }
    }

    // 3D. Unfused split FFN pipeline matching Engine::dense_ffn_fused on non-Ultra Apple10:
    //     count=2 Q4_K mul_many_f16 (gate+up -> g, u) -> swiglu_clamp_half (xh_wide_ffn) -> hoist_mul_f16 (down)
    //     for R in {24, 32, 48, 64} with both down.scale == 1.0f and down.scale == -0.375f.
    {
        constexpr int ni = 512, n_ff = 1024, no = 512;
        QuantMatrixQ4k wg, wu, wd;
        wg.init(ni, n_ff, 513, rng);
        wu.init(ni, n_ff, 513, rng);
        wd.init(n_ff, no, 512, rng);
        auto h_x_f32 = rand_f32(64u * size_t(ni), rng, -0.35f, 0.35f);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_g(64u * size_t(n_ff) * sizeof(float));
        Buffer d_u(64u * size_t(n_ff) * sizeof(float));
        Buffer d_y(64u * size_t(no) * sizeof(float));

        const void* ws_gu[2] = {wg.d_w->ptr, wu.d_w->ptr};
        float* ys_gu[2] = {d_g.as<float>(), d_u.as<float>()};
        const int nos_gu[2] = {n_ff, n_ff};

        for (int R : {24, 32, 48, 64}) {
            const auto rg = wg.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ru = wu.ref_gemm_f64(h_x_ref, R, 1.0f);
            std::vector<float> swi_f16_as_f32(size_t(R) * size_t(n_ff));
            for (size_t i = 0; i < swi_f16_as_f32.size(); ++i) {
                const double g = rg[i];
                const double sig = (g > -80.0) ? (g / (1.0 + std::exp(-g))) : 0.0;
                const float v = std::clamp(float(sig * ru[i]), -65504.0f, 65504.0f);
                swi_f16_as_f32[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
            }
            for (float down_scale : {1.0f, -0.375f}) {
                const auto ref_y = wd.ref_gemm_f64(swi_f16_as_f32, R, down_scale);
                void* xh_down = p::metal_dense_a10_xh_buf(n_ff, R, /*use_sh_slot=*/true, s);
                if (!xh_down || xh_down == d_x_h.ptr) {
                    std::printf("FAIL split_ffn xh_down R=%d\n", R);
                    ++bad;
                    continue;
                }
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(float), s));
                const bool ok =
                    p::metal_dense_a10_mul_many_f16(kQ4kType, ws_gu, d_x_h.ptr, ys_gu, nos_gu, 2, ni, R, s) &&
                    p::swiglu_clamp_half(d_g.as<float>(), d_u.as<float>(), xh_down, R * n_ff, INFINITY, s) &&
                    p::metal_dense_a10_q4k_hoist_mul_f16(wd.d_w->ptr, xh_down, d_y.as<float>(),
                                                         n_ff, no, R, down_scale, s);
                if (!ok) {
                    std::printf("FAIL split_ffn launch R=%d s=%.3f\n", R, down_scale);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got = d_y.read<float>(size_t(R) * size_t(no));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "split_ffn_rw R=%d s=%.3f", R, down_scale);
                check_result(lbl, compute_stats(got.data(), ref_y.data(), ref_y.size()),
                             5e-2, 3e-3, 0.99999);
            }
        }
    }

    std::printf("Section 3 (Wide-M Q4_K L1 parity, all 5 kernels + multi + scale): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 4: block_size == 16 Batched DF2 Attention Parity (MPP + Fallback + Merge)
// ============================================================================

void cpu_ref_df2_batch_attn_b16(
    const std::vector<float>& q,
    const std::vector<std::vector<uint16_t>>& krings,
    const std::vector<std::vector<uint16_t>>& vrings,
    const std::vector<std::vector<int64_t>>& tags,
    const std::vector<float>& kblk, const std::vector<float>& vblk,
    const int* s_vals, const int* ep_vals,
    int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
    std::vector<double>& ao_out) {
    const int gqa = n_heads / n_kv;
    const double scale = 1.0 / std::sqrt(double(kHd));
    ao_out.assign(size_t(n_reqs * n_blk) * size_t(n_heads * kHd), 0.0);

    for (int req = 0; req < n_reqs; ++req) {
        const int s = s_vals[req];
        const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
        const int nprev = s - lo;
        const int nkeys = nprev + n_blk;
        const int64_t ep = int64_t(ep_vals[req]) << 32;

        for (int row = 0; row < n_blk; ++row) {
            const int win_min_p = (window > 0) ? (s + row - window) : -1;
            for (int qh = 0; qh < n_heads; ++qh) {
                const int kvh = qh / gqa;
                const size_t q_off = (size_t(req * n_blk + row) * size_t(n_heads) + size_t(qh)) * size_t(kHd);
                double m = -std::numeric_limits<double>::infinity();
                double l = 0.0;
                double o[kHd]{};
                for (int k = 0; k < nkeys; ++k) {
                    double kv[kHd];
                    double vv[kHd];
                    if (k < nprev) {
                        const int pos = lo + k;
                        if (window > 0 && pos <= win_min_p) continue;
                        const int slot = pos % ring_slots;
                        if (!tags[size_t(req)].empty() && tags[size_t(req)][size_t(slot)] != (ep | int64_t(pos))) {
                            continue;
                        }
                        const size_t off = (size_t(kvh) * size_t(ring_slots) + size_t(slot)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            kv[d] = double(ggml_fp16_to_fp32(krings[size_t(req)][off + size_t(d)]));
                            vv[d] = double(ggml_fp16_to_fp32(vrings[size_t(req)][off + size_t(d)]));
                        }
                    } else {
                        if (is_causal && k > nprev + row) continue;
                        const int blk_idx = k - nprev;
                        const size_t off = (size_t(req * n_blk + blk_idx) * size_t(n_kv) + size_t(kvh)) * size_t(kHd);
                        for (int d = 0; d < kHd; ++d) {
                            kv[d] = double(std::clamp(kblk[off + size_t(d)], -65504.0f, 65504.0f));
                            vv[d] = double(std::clamp(vblk[off + size_t(d)], -65504.0f, 65504.0f));
                        }
                    }
                    double sc = 0.0;
                    for (int d = 0; d < kHd; ++d) {
                        sc += double(std::clamp(float(double(q[q_off + size_t(d)]) * scale), -65504.0f, 65504.0f)) * kv[d];
                    }
                    const double mn = std::max(m, sc);
                    const double corr = (m == -std::numeric_limits<double>::infinity()) ? 0.0 : std::exp(m - mn);
                    const double pr = std::exp(sc - mn);
                    l = l * corr + pr;
                    m = mn;
                    for (int d = 0; d < kHd; ++d) o[d] = o[d] * corr + pr * vv[d];
                }
                const size_t out_off = (size_t(req * n_blk + row) * size_t(n_heads) + size_t(qh)) * size_t(kHd);
                for (int d = 0; d < kHd; ++d) ao_out[out_off + size_t(d)] = (l > 0.0) ? (o[d] / l) : 0.0;
            }
        }
    }
}

int test_df2_batch_b16_attn_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int n_heads = 32;
    constexpr int n_kv = 8;
    constexpr int n_blk = 16;
    constexpr int gqa = n_heads / n_kv;
    constexpr int q_tiles = gqa / 4;
    constexpr int n_tiles = n_kv * q_tiles;
    constexpr int ring_slots = 512;

    // Guard check: n_blk=12 and n_blk=24 must be rejected by metal_df2_batch_attn_mpp_try
    {
        p::metal_df2_batch_a10_mpp_set_override(1);
        Buffer d_dummy(1024);
        p::Df2BatchAttnMppArgs a{};
        a.q = d_dummy.ptr; a.kblk = d_dummy.ptr; a.vblk = d_dummy.ptr;
        a.meta = d_dummy.ptr; a.part = d_dummy.ptr;
        a.kring[0] = d_dummy.ptr; a.vring[0] = d_dummy.ptr; a.tag[0] = d_dummy.ptr;
        a.ring_slots = 256; a.window = 0; a.n_heads = n_heads; a.n_kv = n_kv;
        a.q_tiles = q_tiles; a.is_causal = 1; a.n_reqs = 1;
        a.meta_stride = 4; a.s_off = 1; a.ep_off = 2;
        a.n_blk = 12;
        if (p::metal_df2_batch_attn_mpp_try(a, s, {})) {
            std::printf("FAIL df2_b16_guard: n_blk=12 must be rejected\n");
            ++bad;
        }
        a.n_blk = 24;
        if (p::metal_df2_batch_attn_mpp_try(a, s, {})) {
            std::printf("FAIL df2_b16_guard: n_blk=24 must be rejected\n");
            ++bad;
        }
    }

    struct AttnCase {
        int n_reqs;
        int window;
        int is_causal;
        bool use_tags;
    };
    const AttnCase cases[] = {
        {1,  0,   0, false},
        {4,  0,   1, true},
        {8,  256, 0, true},
        {16, 256, 1, true},
    };

    for (const auto& tc : cases) {
        const int M = tc.n_reqs * n_blk;
        auto h_q = rand_f32(size_t(M) * size_t(n_heads * kHd), rng, -0.5f, 0.5f);
        auto h_kblk = rand_f32(size_t(M) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);
        auto h_vblk = rand_f32(size_t(M) * size_t(n_kv * kHd), rng, -0.5f, 0.5f);

        std::vector<std::vector<uint16_t>> h_krings(size_t(tc.n_reqs));
        std::vector<std::vector<uint16_t>> h_vrings(size_t(tc.n_reqs));
        std::vector<std::vector<int64_t>> h_tags(size_t(tc.n_reqs));
        std::vector<std::unique_ptr<Buffer>> d_krings, d_vrings, d_tags;
        std::vector<const void*> kring_ptrs(size_t(tc.n_reqs));
        std::vector<const void*> vring_ptrs(size_t(tc.n_reqs));
        std::vector<const int64_t*> tag_ptrs(size_t(tc.n_reqs), nullptr);

        std::vector<int> s_vals(size_t(tc.n_reqs));
        std::vector<int> ep_vals(size_t(tc.n_reqs));
        constexpr int meta_stride = 4;
        constexpr int s_off = 1;
        constexpr int ep_off = 2;
        std::vector<int32_t> h_meta(size_t(tc.n_reqs * meta_stride), 0);

        const size_t ring_el = size_t(n_kv) * size_t(ring_slots) * size_t(kHd);
        for (int r = 0; r < tc.n_reqs; ++r) {
            // Cover empty ctx (s=0), partial chunk, multi-chunk, and ring-wrapped s > ring_slots
            const int s_choices[4] = {0, 37, 195, ring_slots + 143};
            s_vals[size_t(r)] = s_choices[r & 3] + (r * 7);
            ep_vals[size_t(r)] = r + 1;
            h_meta[size_t(r * meta_stride + s_off)] = s_vals[size_t(r)];
            h_meta[size_t(r * meta_stride + ep_off)] = ep_vals[size_t(r)];

            h_krings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_el, rng, -0.4f, 0.4f));
            h_vrings[size_t(r)] = f32_to_f16_vec(rand_f32(ring_el, rng, -0.4f, 0.4f));
            d_krings.push_back(std::make_unique<Buffer>(ring_el * sizeof(uint16_t)));
            d_vrings.push_back(std::make_unique<Buffer>(ring_el * sizeof(uint16_t)));
            d_krings.back()->put(h_krings[size_t(r)].data(), ring_el * sizeof(uint16_t));
            d_vrings.back()->put(h_vrings[size_t(r)].data(), ring_el * sizeof(uint16_t));
            kring_ptrs[size_t(r)] = d_krings.back()->ptr;
            vring_ptrs[size_t(r)] = d_vrings.back()->ptr;

            if (tc.use_tags) {
                h_tags[size_t(r)].assign(size_t(ring_slots), -1);
                const int64_t ep = int64_t(ep_vals[size_t(r)]) << 32;
                const int s_cur = s_vals[size_t(r)];
                const int start_p = std::max(0, s_cur - ring_slots);
                for (int pos = start_p; pos < s_cur; ++pos) {
                    // Leave every 19th position intentionally stale to verify tag masking
                    if ((pos % 19) == 7) continue;
                    h_tags[size_t(r)][size_t(pos % ring_slots)] = ep | int64_t(pos);
                }
                d_tags.push_back(std::make_unique<Buffer>(size_t(ring_slots) * sizeof(int64_t)));
                d_tags.back()->put(h_tags[size_t(r)].data(), size_t(ring_slots) * sizeof(int64_t));
                tag_ptrs[size_t(r)] = d_tags.back()->as<int64_t>();
            }
        }

        std::vector<double> ref_ao;
        cpu_ref_df2_batch_attn_b16(h_q, h_krings, h_vrings, h_tags, h_kblk, h_vblk,
                                   s_vals.data(), ep_vals.data(),
                                   tc.n_reqs, ring_slots, tc.window, n_heads, n_kv, n_blk, tc.is_causal,
                                   ref_ao);

        Buffer d_q(h_q), d_kblk(h_kblk), d_vblk(h_vblk);
        Buffer d_meta(h_meta.size() * sizeof(int32_t));
        d_meta.put(h_meta.data(), h_meta.size() * sizeof(int32_t));
        const size_t part_floats = size_t(tc.n_reqs) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 64u * 130u;
        Buffer d_part(part_floats * sizeof(float));
        Buffer d_ao(size_t(M) * size_t(n_heads * kHd) * sizeof(float));
        Buffer d_xh(size_t(M) * size_t(n_heads * kHd) * sizeof(uint16_t));

        for (int mpp_mode : {0, 1}) {
            p::metal_df2_batch_a10_mpp_set_override(mpp_mode);
            ck(g::memset_async(d_part.ptr, 0xFF, part_floats * sizeof(float), s));
            ck(g::memset_async(d_ao.ptr, 0xFF, size_t(M) * size_t(n_heads * kHd) * sizeof(float), s));
            ck(g::memset_async(d_xh.ptr, 0xFF, size_t(M) * size_t(n_heads * kHd) * sizeof(uint16_t), s));
            const bool ok = md::df2_test_attn_batch_f16(
                d_q.as<float>(), kring_ptrs.data(), vring_ptrs.data(),
                d_kblk.as<float>(), d_vblk.as<float>(),
                d_meta.as<int32_t>(), meta_stride, s_off, ep_off, h_meta.size() * sizeof(int32_t),
                tc.use_tags ? tag_ptrs.data() : nullptr,
                d_part.as<float>(), d_ao.as<float>(), nullptr, nullptr, d_xh.ptr,
                tc.n_reqs, ring_slots, tc.window, n_heads, n_kv, n_blk, tc.is_causal, s);
            if (!ok) {
                std::printf("FAIL df2_b16_attn launch C=%d win=%d causal=%d mpp=%d\n",
                            tc.n_reqs, tc.window, tc.is_causal, mpp_mode);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got_ao = d_ao.read<float>(ref_ao.size());
            auto got_xh = f16_to_f32_vec(d_xh.read<uint16_t>(ref_ao.size()));
            const auto st_ao = compute_stats(got_ao.data(), ref_ao.data(), ref_ao.size());
            const auto st_xh = compute_stats(got_xh.data(), ref_ao.data(), ref_ao.size());
            if (st_ao.nonfin != 0 || st_ao.max_abs > 5e-3 || st_ao.rel_l2 > 2e-3 || st_ao.cos_sim < 0.99999) {
                std::printf("FAIL df2_b16_attn ao C=%d win=%d causal=%d mpp=%d: nonfin=%d max=%.5g rel=%.5g cos=%.8f\n",
                            tc.n_reqs, tc.window, tc.is_causal, mpp_mode,
                            st_ao.nonfin, st_ao.max_abs, st_ao.rel_l2, st_ao.cos_sim);
                ++bad;
            }
            if (st_xh.nonfin != 0 || st_xh.max_abs > 5e-3 || st_xh.rel_l2 > 2e-3 || st_xh.cos_sim < 0.99999) {
                std::printf("FAIL df2_b16_attn xh C=%d win=%d causal=%d mpp=%d: nonfin=%d max=%.5g rel=%.5g cos=%.8f\n",
                            tc.n_reqs, tc.window, tc.is_causal, mpp_mode,
                            st_xh.nonfin, st_xh.max_abs, st_xh.rel_l2, st_xh.cos_sim);
                ++bad;
            }
        }
    }

    p::metal_df2_batch_a10_mpp_set_override(-1);
    std::printf("Section 4 (DF2 block_size=16 batched attention MPP + fallback parity): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 5: Wide-M Split-Planar Q4_0 df2_a10_q4_ctx_64_32_k4 Parity (M = 49..256)
// ============================================================================

struct SplitPlanarQ4_0 {
    int ni = 0;
    int no = 0;
    int unique_rows = 0;
    std::vector<uint8_t> w_q;
    std::vector<uint16_t> w_d;
    std::vector<float> deq_unique;
    std::unique_ptr<Buffer> d_q, d_d;

    void init(int n_in, int n_out, int max_unique, std::mt19937& rng) {
        ni = n_in;
        no = n_out;
        unique_rows = std::min(n_out, max_unique);
        const int nb = ni >> 5;
        const size_t half_ni = size_t(ni >> 1);
        std::vector<uint8_t> uq(size_t(unique_rows) * half_ni);
        std::vector<uint16_t> ud(size_t(unique_rows) * size_t(nb));
        deq_unique.resize(size_t(unique_rows) * size_t(ni));

        std::uniform_int_distribution<int> qdist(0, 15);
        std::uniform_real_distribution<float> ddist(-0.08f, 0.08f);
        for (int u = 0; u < unique_rows; ++u) {
            for (int b = 0; b < nb; ++b) {
                const uint16_t dh = ggml_fp32_to_fp16(ddist(rng));
                const float df = ggml_fp16_to_fp32(dh);
                ud[size_t(u) * size_t(nb) + size_t(b)] = dh;
                uint8_t* qp = uq.data() + size_t(u) * half_ni + size_t(b) * 16u;
                float* dp = deq_unique.data() + size_t(u) * size_t(ni) + size_t(b) * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int ql = qdist(rng);
                    const int qh = qdist(rng);
                    qp[j] = uint8_t((qh << 4) | ql);
                    dp[j]      = (float(ql) - 8.0f) * df;
                    dp[j + 16] = (float(qh) - 8.0f) * df;
                }
            }
        }
        w_q.resize(size_t(no) * half_ni);
        w_d.resize(size_t(no) * size_t(nb));
        for (int o = 0; o < no; ++o) {
            const int u = o % unique_rows;
            std::memcpy(w_q.data() + size_t(o) * half_ni, uq.data() + size_t(u) * half_ni, half_ni);
            std::memcpy(w_d.data() + size_t(o) * size_t(nb), ud.data() + size_t(u) * size_t(nb),
                        size_t(nb) * sizeof(uint16_t));
        }
        d_q = std::make_unique<Buffer>(w_q.size());
        d_d = std::make_unique<Buffer>(w_d.size() * sizeof(uint16_t));
        d_q->put(w_q.data(), w_q.size());
        d_d->put(w_d.data(), w_d.size() * sizeof(uint16_t));
    }

    std::vector<double> ref_gemm_f64(const std::vector<float>& x_f16_as_f32, int ncols) const {
        std::vector<double> uy(size_t(ncols) * size_t(unique_rows), 0.0);
        for (int u = 0; u < unique_rows; ++u) {
            const float* wu = deq_unique.data() + size_t(u) * size_t(ni);
            for (int r = 0; r < ncols; ++r) {
                const float* xr = x_f16_as_f32.data() + size_t(r) * size_t(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) acc += double(wu[k]) * double(xr[k]);
                uy[size_t(r) * size_t(unique_rows) + size_t(u)] = acc;
            }
        }
        std::vector<double> out(size_t(ncols) * size_t(no), 0.0);
        for (int r = 0; r < ncols; ++r) {
            const double* ur = uy.data() + size_t(r) * size_t(unique_rows);
            double* oy = out.data() + size_t(r) * size_t(no);
            for (int o = 0; o < no; ++o) oy[o] = ur[o % unique_rows];
        }
        return out;
    }
};

int test_df2_q4_ctx_tm64_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    md::df2_a10_set_override(1);
    md::df2_a10_q4_set_override(1);
    if (!md::df2_a10_q4_enabled() || !md::df2_a10_q4_compile_all_pipelines()) {
        std::printf("FAIL df2_q4_ctx: df2_a10_q4 pipelines failed to enable/compile\n");
        return 1;
    }
    const bool tm64_default_off = !md::df2_a10_q4_tm64_flag_on();
    if (tm64_default_off && md::df2_a10_q4_tm64_pipeline_probed()) {
        std::printf("FAIL df2_q4_ctx: tm64 pipeline must not be compiled when df2_a10_q4_tm64_flag_on() is false\n");
        ++bad;
    }
    bool checked_auto_no_probe = false;

    struct Q4Case {
        const char* name;
        int ni;
        int n_mats;
        int nos[3];
    };
    const Q4Case cases[] = {
        {"df2_q4_tail_1024x1000",   1024, 1, {1000, 0, 0}},
        {"df2_q4_single_6656x6656", 6656, 1, {6656, 0, 0}},
        {"df2_q4_qkv_6656x4k_1k_1k",6656, 3, {4096, 1024, 1024}},
    };
    const int m_list[] = {49, 63, 64, 65, 128, 256};

    for (const auto& tc : cases) {
        SplitPlanarQ4_0 mats[3];
        std::unique_ptr<Buffer> d_y32[3], d_y64[3], d_yauto[3];
        const void* wqs[3]{};
        const void* wds[3]{};
        float* ys32[3]{};
        float* ys64[3]{};
        float* ysauto[3]{};
        for (int j = 0; j < tc.n_mats; ++j) {
            mats[j].init(tc.ni, tc.nos[j], 509, rng);
            wqs[j] = mats[j].d_q->ptr;
            wds[j] = mats[j].d_d->ptr;
            d_y32[j]   = std::make_unique<Buffer>(256u * size_t(tc.nos[j]) * sizeof(float));
            d_y64[j]   = std::make_unique<Buffer>(256u * size_t(tc.nos[j]) * sizeof(float));
            d_yauto[j] = std::make_unique<Buffer>(256u * size_t(tc.nos[j]) * sizeof(float));
            ys32[j]   = d_y32[j]->as<float>();
            ys64[j]   = d_y64[j]->as<float>();
            ysauto[j] = d_yauto[j]->as<float>();
        }

        auto h_x_f32 = rand_f32(256u * size_t(tc.ni), rng, -0.4f, 0.4f);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        for (int M : m_list) {
            for (int j = 0; j < tc.n_mats; ++j) {
                const size_t yb = size_t(M) * size_t(tc.nos[j]) * sizeof(float);
                ck(g::memset_async(d_y32[j]->ptr, 0xFF, yb, s));
                ck(g::memset_async(d_y64[j]->ptr, 0xFF, yb, s));
                ck(g::memset_async(d_yauto[j]->ptr, 0xFF, yb, s));
            }
            const bool ok32 = md::df2_a10_gemm_q4_ctx(wqs, wds, d_x_h.ptr, ys32, tc.nos, tc.n_mats, tc.ni, M, 32, s);
            const bool okau = md::df2_a10_gemm_q4_ctx(wqs, wds, d_x_h.ptr, ysauto, tc.nos, tc.n_mats, tc.ni, M, 0, s);
            if (!checked_auto_no_probe && tm64_default_off && M >= 49) {
                checked_auto_no_probe = true;
                if (md::df2_a10_q4_tm64_pipeline_probed()) {
                    std::printf("FAIL df2_q4_ctx: tm_override=0 must stay on 32_32_k4 when df2_a10_q4_tm64_flag_on() is false\n");
                    ++bad;
                }
            }
            const bool ok64 = md::df2_a10_gemm_q4_ctx(wqs, wds, d_x_h.ptr, ys64, tc.nos, tc.n_mats, tc.ni, M, 64, s);
            if (!ok32 || !ok64 || !okau) {
                std::printf("FAIL df2_q4_ctx launch %s M=%d (32=%d 64=%d auto=%d)\n",
                            tc.name, M, int(ok32), int(ok64), int(okau));
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            for (int j = 0; j < tc.n_mats; ++j) {
                const size_t n_el = size_t(M) * size_t(tc.nos[j]);
                auto g32 = d_y32[j]->read<float>(n_el);
                auto g64 = d_y64[j]->read<float>(n_el);
                auto gau = d_yauto[j]->read<float>(n_el);
                const auto ref = mats[j].ref_gemm_f64(h_x_ref, M);
                const auto st64_ref = compute_stats(g64.data(), ref.data(), n_el);
                const auto stau_ref = compute_stats(gau.data(), ref.data(), n_el);
                const auto st64_32  = compute_stats_f32(g64.data(), g32.data(), n_el);
                if (st64_ref.nonfin != 0 || st64_ref.max_abs > 2e-2 ||
                    st64_ref.rel_l2 > 2e-3 || st64_ref.cos_sim < 0.99999) {
                    std::printf("FAIL %s[%d] M=%d 64_vs_ref: nonfin=%d max=%.5g rel=%.5g cos=%.8f\n",
                                tc.name, j, M, st64_ref.nonfin, st64_ref.max_abs, st64_ref.rel_l2, st64_ref.cos_sim);
                    ++bad;
                }
                if (stau_ref.nonfin != 0 || stau_ref.max_abs > 2e-2 ||
                    stau_ref.rel_l2 > 2e-3 || stau_ref.cos_sim < 0.99999) {
                    std::printf("FAIL %s[%d] M=%d auto_vs_ref: nonfin=%d max=%.5g rel=%.5g cos=%.8f\n",
                                tc.name, j, M, stau_ref.nonfin, stau_ref.max_abs, stau_ref.rel_l2, stau_ref.cos_sim);
                    ++bad;
                }
                if (st64_32.nonfin != 0 || st64_32.max_abs > 1e-3 || st64_32.rel_l2 > 1e-4) {
                    std::printf("FAIL %s[%d] M=%d 64_vs_32: nonfin=%d max=%.5g rel=%.5g\n",
                                tc.name, j, M, st64_32.nonfin, st64_32.max_abs, st64_32.rel_l2);
                    ++bad;
                }
            }
        }
    }

    md::df2_a10_q4_set_override(-1);
    md::df2_a10_set_override(-1);
    std::printf("Section 5 (DF2 Q4_0 df2_a10_q4_ctx_64_32_k4 parity, M=49..256): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 6: Cold-Weight Rotating-Buffer Microbenchmark (--bench)
// ============================================================================

int run_muse_q4k_wide_bench(g::Stream s, std::mt19937& rng) {
    constexpr size_t kMinColdPoolBytes = 260ULL * 1024ULL * 1024ULL;
    const int r_list[] = {16, 24, 32, 48, 64};
    constexpr int kNumR = 5;

    std::printf("\n================================================================================\n");
    std::printf("Muse 30B Cold-Weight Q4_K Wide-M Microbenchmark (>=260 MiB rotating pools)\n");
    std::printf("================================================================================\n");

    struct MuseShape {
        const char* name;
        int ni;
        int count;
        int nos[2];
        int calls_per_step;
        bool is_gu_swiglu;
    };
    const MuseShape shapes[] = {
        {"wq+wgate",       6656, 2, {4096, 4096}, 52, false},
        {"wk+wv",          6656, 2, { 256,  256}, 52, false},
        {"wo",             4096, 1, {6656,    0}, 52, false},
        {"ffn_gu_swiglu",  6656, 2, {19968,19968},52, true},
        {"ffn_down",      19968, 1, {6656,    0}, 52, false},
        {"lm_head",        6656, 1, {202048,  0},  1, false},
    };

    double tot_hoist_c16_ms[kNumR]{};
    double tot_wide_auto_ms[kNumR]{};
    double tot_wide_oracle_ms[kNumR]{};

    for (const auto& sh : shapes) {
        const size_t row_b = q::row_bytes(kQ4kType, sh.ni);
        size_t copy_w_bytes = 0;
        int total_no = 0;
        for (int j = 0; j < sh.count; ++j) {
            copy_w_bytes += row_b * size_t(sh.nos[j]);
            total_no += sh.nos[j];
        }
        const int copies = std::max(2, int((kMinColdPoolBytes + copy_w_bytes - 1) / copy_w_bytes));
        const size_t pool_bytes = size_t(copies) * copy_w_bytes;

        // Allocate cold rotating Q4_K weight buffers (filled with valid Q4_K quantized rows)
        std::vector<uint8_t> one_row(row_b);
        {
            ggml_quantize_init(GGML_TYPE_Q4_K);
            auto frow = rand_f32(size_t(sh.ni), rng, -0.4f, 0.4f);
            std::vector<float> imp(size_t(sh.ni), 1.0f);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, frow.data(), one_row.data(), 0, 1, sh.ni, imp.data());
        }
        std::vector<std::unique_ptr<Buffer>> pool_w[2];
        for (int j = 0; j < sh.count; ++j) {
            const size_t mat_b = row_b * size_t(sh.nos[j]);
            std::vector<uint8_t> host_mat(mat_b);
            for (int o = 0; o < sh.nos[j]; ++o) {
                std::memcpy(host_mat.data() + size_t(o) * row_b, one_row.data(), row_b);
            }
            for (int c = 0; c < copies; ++c) {
                pool_w[j].push_back(std::make_unique<Buffer>(mat_b));
                pool_w[j].back()->put(host_mat.data(), mat_b);
            }
        }

        auto h_xh = f32_to_f16_vec(rand_f32(64u * size_t(sh.ni), rng, -0.35f, 0.35f));
        Buffer d_xh(h_xh.size() * sizeof(uint16_t));
        d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));

        std::unique_ptr<Buffer> d_y0, d_y1, d_swi;
        if (sh.is_gu_swiglu) {
            d_swi = std::make_unique<Buffer>(64u * size_t(sh.nos[0]) * sizeof(uint16_t));
        } else {
            d_y0 = std::make_unique<Buffer>(64u * size_t(sh.nos[0]) * sizeof(float));
            if (sh.count > 1) d_y1 = std::make_unique<Buffer>(64u * size_t(sh.nos[1]) * sizeof(float));
        }

        auto bench_us = [&](auto&& fn) -> double {
            const int warmup = 4;
            const int reps = (copy_w_bytes > 200ULL * 1024ULL * 1024ULL) ? 6 : 16;
            size_t cur = 0;
            for (int i = 0; i < warmup; ++i) {
                if (!fn(cur++)) return -1.0;
            }
            ck(g::stream_synchronize(s));
            double rds[5]{};
            for (int rd = 0; rd < 5; ++rd) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) (void)fn(cur++);
                ck(g::stream_synchronize(s));
                rds[rd] = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count() / double(reps);
            }
            std::sort(rds, rds + 5);
            return rds[2];
        };

        std::printf("\nShape %-13s (Q4_K %5d -> %6d, cnt=%d, %2dx/step, %.1f MiB x %d = %.1f MiB cold)\n",
                    sh.name, sh.ni, total_no, sh.count, sh.calls_per_step,
                    double(copy_w_bytes) / (1024.0 * 1024.0), copies,
                    double(pool_bytes) / (1024.0 * 1024.0));
        std::printf("%3s | %-15s | %8s | %7s | %6s | %8s\n",
                    "R", "variant", "us/call", "GB/s", "TF/s", "ms/step");

        for (int ri = 0; ri < kNumR; ++ri) {
            const int R = r_list[ri];
            const double flops = 2.0 * double(R) * double(sh.ni) * double(total_no);
            const double bytes = double(copy_w_bytes) + 2.0 * double(R) * double(sh.ni) +
                                 double(R) * double(sh.is_gu_swiglu ? sh.nos[0] * 2 : total_no * 4);
            auto print_row = [&](const char* lbl, double us) {
                if (us <= 0.0) return;
                const double gbs = bytes / (us * 1e3);
                const double tfs = flops / (us * 1e6);
                const double ms = us * double(sh.calls_per_step) / 1000.0;
                std::printf("%3d | %-15s | %8.1f | %7.1f | %6.2f | %8.3f\n", R, lbl, us, gbs, tfs, ms);
            };

            // Baseline: hoist_c16 (chunked into <=16-row calls with Q4K_WIDE=0)
            p::metal_dense_a10_q4k_wide_set_override(0);
            const double us_c16 = bench_us([&](size_t idx) -> bool {
                const size_t ci = idx % size_t(copies);
                const void* ws[2] = {pool_w[0][ci]->ptr, sh.count > 1 ? pool_w[1][ci]->ptr : nullptr};
                for (int r0 = 0; r0 < R; r0 += 16) {
                    const int rc = std::min(16, R - r0);
                    const void* xh_p = static_cast<const uint8_t*>(d_xh.ptr) + size_t(r0) * size_t(sh.ni) * 2u;
                    if (sh.is_gu_swiglu) {
                        void* out_p = static_cast<uint8_t*>(d_swi->ptr) + size_t(r0) * size_t(sh.nos[0]) * 2u;
                        if (!p::metal_dense_a10_q4k_hoist_gu_swiglu_f16(ws[0], ws[1], nullptr, xh_p, out_p,
                                                                        sh.ni, sh.nos[0], rc, s)) return false;
                    } else {
                        float* ys[2] = {
                            d_y0->as<float>() + size_t(r0) * size_t(sh.nos[0]),
                            sh.count > 1 ? (d_y1->as<float>() + size_t(r0) * size_t(sh.nos[1])) : nullptr,
                        };
                        if (!p::metal_dense_a10_mul_many_f16(kQ4kType, ws, xh_p, ys, sh.nos, sh.count,
                                                             sh.ni, rc, s)) return false;
                    }
                }
                return true;
            });
            print_row("hoist_c16", us_c16);
            tot_hoist_c16_ms[ri] += us_c16 * double(sh.calls_per_step) / 1000.0;

            p::metal_dense_a10_q4k_wide_set_override(1);
            if (R <= 16) {
                tot_wide_auto_ms[ri] += us_c16 * double(sh.calls_per_step) / 1000.0;
                tot_wide_oracle_ms[ri] += us_c16 * double(sh.calls_per_step) / 1000.0;
                continue;
            }

            if (sh.is_gu_swiglu) {
                const double us_gu = bench_us([&](size_t idx) -> bool {
                    const size_t ci = idx % size_t(copies);
                    return p::metal_dense_a10_q4k_hoist_gu_swiglu_f16(
                        pool_w[0][ci]->ptr, pool_w[1][ci]->ptr, nullptr, d_xh.ptr,
                        d_swi->ptr, sh.ni, sh.nos[0], R, s);
                });
                print_row("wide_gu_32x16", us_gu);
                tot_wide_auto_ms[ri] += us_gu * double(sh.calls_per_step) / 1000.0;
                tot_wide_oracle_ms[ri] += std::min(us_c16, us_gu) * double(sh.calls_per_step) / 1000.0;
            } else {
                const char* kLbls[8] = {
                    "wide_auto", "wide_32x16_k4", "wide_32x16_k8", "wide_64x16_k4", "wide_32x32_k4",
                    "rw_32x16_k64", "rw_32x32_k32", "rw_64x16_k64",
                };
                double best_us = us_c16;
                double auto_us = us_c16;
                for (int kid = 0; kid <= 7; ++kid) {
                    const double us = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        const void* ws[2] = {pool_w[0][ci]->ptr, sh.count > 1 ? pool_w[1][ci]->ptr : nullptr};
                        float* ys[2] = {d_y0->as<float>(), sh.count > 1 ? d_y1->as<float>() : nullptr};
                        return md::dense_a10_q4k_wide_mul_many_f16_explicit(
                            ws, d_xh.ptr, ys, sh.nos, sh.count, sh.ni, R, 1.0f, kid, s);
                    });
                    print_row(kLbls[kid], us);
                    if (us > 0.0) {
                        if (kid == 0) auto_us = us;
                        best_us = std::min(best_us, us);
                    }
                }
                tot_wide_auto_ms[ri] += auto_us * double(sh.calls_per_step) / 1000.0;
                tot_wide_oracle_ms[ri] += best_us * double(sh.calls_per_step) / 1000.0;
            }
        }
    }

    std::printf("\n================================================================================\n");
    std::printf("Muse 30B 52L + lm_head Total GEMM Time (ms / step)\n");
    std::printf("%3s | %12s | %12s | %10s | %12s | %10s\n",
                "R", "hoist_c16", "wide_auto", "speedup", "wide_oracle", "oracle_sp");
    for (int ri = 0; ri < kNumR; ++ri) {
        const double sp_a = tot_hoist_c16_ms[ri] / std::max(tot_wide_auto_ms[ri], 1e-6);
        const double sp_o = tot_hoist_c16_ms[ri] / std::max(tot_wide_oracle_ms[ri], 1e-6);
        std::printf("%3d | %10.2fms | %10.2fms | %9.2fx | %10.2fms | %9.2fx\n",
                    r_list[ri], tot_hoist_c16_ms[ri], tot_wide_auto_ms[ri], sp_a,
                    tot_wide_oracle_ms[ri], sp_o);
    }

    // Bonus: DF2 Q4_0 32_32_k4 vs 64_32_k4 at M in {64, 128, 256}
    md::df2_a10_set_override(1);
    md::df2_a10_q4_set_override(1);
    if (md::df2_a10_q4_enabled()) {
        std::printf("\n--- DF2 Q4_0 Wide-M (32_32_k4 vs 64_32_k4) on Muse DF2 shape 6656 -> 4096+1024+1024 ---\n");
        const int nos[3] = {4096, 1024, 1024};
        SplitPlanarQ4_0 m0, m1, m2;
        m0.init(6656, 4096, 256, rng);
        m1.init(6656, 1024, 256, rng);
        m2.init(6656, 1024, 256, rng);
        const void* wqs[3] = {m0.d_q->ptr, m1.d_q->ptr, m2.d_q->ptr};
        const void* wds[3] = {m0.d_d->ptr, m1.d_d->ptr, m2.d_d->ptr};
        auto h_xh = f32_to_f16_vec(rand_f32(256u * 6656u, rng, -0.35f, 0.35f));
        Buffer d_xh(h_xh.size() * sizeof(uint16_t));
        d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
        Buffer y0(256u * 4096u * 4u), y1(256u * 1024u * 4u), y2(256u * 1024u * 4u);
        float* ys[3] = {y0.as<float>(), y1.as<float>(), y2.as<float>()};
        for (int M : {64, 128, 256}) {
            auto run_tm = [&](int tm) {
                for (int i = 0; i < 4; ++i) md::df2_a10_gemm_q4_ctx(wqs, wds, d_xh.ptr, ys, nos, 3, 6656, M, tm, s);
                ck(g::stream_synchronize(s));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) md::df2_a10_gemm_q4_ctx(wqs, wds, d_xh.ptr, ys, nos, 3, 6656, M, tm, s);
                ck(g::stream_synchronize(s));
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
            };
            const double us32 = run_tm(32);
            const double us64 = run_tm(64);
            std::printf("  M=%3d: 32_32_k4=%7.1f us | 64_32_k4=%7.1f us (%.2fx)\n",
                        M, us32, us64, us32 / std::max(us64, 1e-6));
        }
    }
    return 0;
}

// ============================================================================
// Section 7: Track A Gate 0a - 0-VRAM TileQ4K_N16 Repack, Parity & Microbench
// ============================================================================


}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    if (!do_bench) {
        bad += test_default_off_contract(s);
        bad += test_state_fingerprint_tail_sensitivity();
    }

    const auto& topo = md::hw_topo();
    if (!topo.is_apple10) {
        p::metal_dense_a10_set_override(1);
        p::metal_dense_a10_q4k_hoist_set_override(1);
        p::metal_dense_a10_q4k_wide_set_override(1);
        p::metal_muse_q4k_w4_set_override(1);
        if (p::metal_dense_a10_q4k_wide_enabled() ||
            md::dense_a10_q4k_wide_pipelines_probed() ||
            md::dense_a10_q4k_wide_m64_scratch_allocated_bytes() != 0 ||
            p::metal_muse_q4k_w4_enabled() ||
            md::dense_a10_q4k_n16_w4_pipelines_probed()) {
            std::printf("FAIL non_apple10: q4k_wide/w4 did not fail closed on %s\n", topo.device_name.c_str());
            ++bad;
        } else {
            std::printf("SKIP muse_q4k_wide_parity: non-Apple10 GPU (%s), default-OFF & fail-closed verified\n",
                        topo.device_name.c_str());
        }
        p::metal_muse_q4k_w4_set_override(-1);
        p::metal_dense_a10_q4k_wide_set_override(-1);
        p::metal_dense_a10_q4k_hoist_set_override(-1);
        p::metal_dense_a10_set_override(-1);
        ck(g::stream_destroy(s));
        ggml_quantize_free();
        return bad ? 1 : 0;
    }

    p::metal_dense_a10_set_override(1);
    p::metal_dense_a10_q4k_hoist_set_override(1);
    p::metal_dense_a10_q4k_wide_set_override(1);

    std::mt19937 rng(20261226u);
    if (do_bench) {
        if (!p::metal_dense_a10_q4k_wide_enabled()) {
            std::printf("FAIL bench: q4k_wide not enabled on Apple10 (%s)\n", topo.device_name.c_str());
            bad = 1;
        } else {
            bad += run_muse_q4k_wide_bench(s, rng);
        }
    } else {
        bad += test_scratch_and_bounds(s);
        if (bad == 0) {
            bad += test_q4k_wide_parity(s, rng);
            bad += test_df2_batch_b16_attn_parity(s, rng);
            bad += test_df2_q4_ctx_tm64_parity(s, rng);
        }
    }

    p::metal_dense_a10_q4k_wide_set_override(-1);
    p::metal_dense_a10_q4k_hoist_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    md::set_metal_muse_glimmer_override_for_test(-1);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    if (bad == 0) {
        std::printf("ALL PASSED (poly_muse_q4k_wide_parity)\n");
        return 0;
    }
    std::printf("FAILED: %d failure(s)\n", bad);
    return 1;
}
