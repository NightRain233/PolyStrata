// metal/poly_tests/muse_q4k_n16_parity.cpp - L1 Parity + Cold-Weight Microbenchmark for:
//   Apple10 0-VRAM Planar TileQ4K_N16 CPU/GPU repack, GEMM (M=1..64), fused Gate+Up+SwiGLU -> FP16,
//   and Wave 4 fast-path TileQ4K_N16 GEMM + single-matmul2d fused Gate+Up+SwiGLU (STRATA_METAL_MUSE_Q4K_W4).
//
// Usage:
//   ./poly_muse_q4k_n16_parity             # Full TileQ4K_N16 + Wave 4 L1 parity (CTest)
//   ./poly_muse_q4k_n16_parity --bench     # Cold rotating >=260 MiB Muse 30B Baseline vs TileQ4K_N16 bench
//   ./poly_muse_q4k_n16_parity --bench-n16 # Alias for --bench
#include "muse_q4k_parity_common.hpp"

namespace {

using namespace strata::poly::muse_q4k_test;

struct RawDqMArgs {
    const void* p[7]{};
    uint64_t stride = 0, row_bytes = 0, ld = 0;
    int32_t ni = 0, no = 0, total = 0;
};
static_assert(sizeof(RawDqMArgs) == 96);

void launch_raw_dq_q4_k_to_f16(const void* w_raw, void* dst_f16, int ni, int n0, int n_slice, g::Stream s) {
    const uint64_t row_bytes = q::row_bytes(kQ4kType, ni);
    const void* w_slice = static_cast<const uint8_t*>(w_raw) + size_t(n0) * size_t(row_bytes);
    RawDqMArgs dm{};
    dm.p[0] = w_slice;
    dm.p[1] = dst_f16;
    dm.row_bytes = row_bytes;
    dm.ni = ni;
    dm.no = n_slice;
    const uint64_t threads = uint64_t(n_slice) * uint64_t(ni / 16);
    const g::metal::Access modes[2] = {g::metal::Access::R, g::metal::Access::W};
    const size_t sizes[2] = {size_t(n_slice) * size_t(row_bytes), size_t(n_slice) * size_t(ni) * 2ULL};
    md::dispatch("poly_mm", md::mm_source(), "poly_dq_q4_K", dm, s,
                 {uint32_t((threads + 255ULL) / 256ULL), 1u, 1u}, 256u,
                 {dm.p, 2u, true, nullptr, modes, sizes});
}

struct QuantMatrixQ4kN16 {
    QuantMatrixQ4k base;
    std::vector<uint8_t> n16;
    std::unique_ptr<Buffer> d_n16;

    void init(int n_in, int n_out, int max_unique, std::mt19937& rng) {
        base.init(n_in, n_out, max_unique, rng);
        n16.resize(base.raw.size());
        p::repack_q4_k_to_n16_cpu(base.raw.data(), n16.data(), n_in, n_out);
        d_n16 = std::make_unique<Buffer>(n16.size());
        d_n16->put(n16.data(), n16.size());
    }
};

int test_q4k_n16_cpu_repack() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL q4k_n16_cpu_repack: %s\n", msg);
            ++bad;
        }
    };

    std::mt19937 rng(20261228u);
    std::uniform_int_distribution<int> bdist(0, 255);
    const std::pair<int, int> dims[] = {{256, 16}, {512, 48}, {6656, 64}};
    for (const auto& [ni, no] : dims) {
        const size_t nb = size_t(ni / 256);
        const size_t row_b = nb * 144ULL;
        const size_t total_b = size_t(no) * row_b;
        std::vector<uint8_t> raw(total_b);
        for (size_t i = 0; i < total_b; ++i) raw[i] = uint8_t(bdist(rng));

        std::vector<uint8_t> out_oop(total_b, 0xCCu);
        std::vector<uint8_t> out_inp = raw;
        std::vector<uint8_t> out_alias = raw;

        p::repack_q4_k_to_n16_cpu(raw.data(), out_oop.data(), ni, no);
        p::repack_q4_k_to_n16_inplace_cpu(out_inp.data(), ni, no);
        p::repack_q4_k_to_n16_cpu(out_alias.data(), out_alias.data(), ni, no);

        expect(std::memcmp(out_oop.data(), out_inp.data(), total_b) == 0,
               "out-of-place vs in-place repack must be bit-identical");
        expect(std::memcmp(out_oop.data(), out_alias.data(), total_b) == 0,
               "aliased src==dst repack must be bit-identical");

        // Spot-verify exact PR #1394 TileQ4K_N16 byte layout on every stripe & superblock
        const size_t n_stripes = size_t(no / 16);
        for (size_t g = 0; g < n_stripes; ++g) {
            const uint8_t* src_stripe = raw.data() + g * 16ULL * row_b;
            const uint8_t* dst_stripe = out_oop.data() + g * 16ULL * row_b;
            for (size_t sb = 0; sb < nb; ++sb) {
                const uint8_t* tile = dst_stripe + sb * 2304ULL;
                for (size_t n = 0; n < 16ULL; ++n) {
                    if (std::memcmp(tile + n * 16ULL, src_stripe + n * row_b + sb * 144ULL, 16ULL) != 0) {
                        expect(false, "tile header bytes mismatch");
                        break;
                    }
                }
                for (size_t c = 0; c < 4ULL; ++c) {
                    for (size_t q = 0; q < 4ULL; ++q) {
                        for (size_t np = 0; np < 8ULL; ++np) {
                            const size_t off = 16ULL + 32ULL * c + 4ULL * q;
                            const uint8_t* r0 = src_stripe + np * row_b + sb * 144ULL + off;
                            const uint8_t* r1 = src_stripe + (np + 8ULL) * row_b + sb * 144ULL + off;
                            const uint8_t* slot_p = tile + (16ULL + 32ULL * c + q * 8ULL + np) * 16ULL;
                            if (std::memcmp(slot_p +  0, r0,      4) != 0 ||
                                std::memcmp(slot_p +  4, r0 + 16, 4) != 0 ||
                                std::memcmp(slot_p +  8, r1,      4) != 0 ||
                                std::memcmp(slot_p + 12, r1 + 16, 4) != 0) {
                                expect(false, "tile qs uint4 payload mismatch");
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // Gate 0b: opt-in gate default-OFF contract, shape eligibility, and MT CPU repack bit-exactness
    {
        p::set_muse_planar_q4k_n16_for_test(-1);

        // Track C: muse_planar_q4k_n16_head strictly Default OFF & gated on base Q4K_N16
        {
            struct ScopedN16HeadReset {
                ~ScopedN16HeadReset() {
                    p::metal_dense_a10_set_override(-1);
                    p::set_muse_planar_q4k_n16_head_for_test(-1);
                    p::set_muse_planar_q4k_n16_for_test(-1);
                }
            } head_flag_guard;
            p::set_muse_planar_q4k_n16_head_for_test(-1);
            expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                   "metal_muse_planar_q4k_n16_head_enabled() must default OFF when non-Muse");
            p::set_muse_planar_q4k_n16_for_test(1);
            expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                   "metal_muse_planar_q4k_n16_head_enabled() must stay OFF even when base N16 override == 1");
            // Pin dense_a10 ON for explicit positive/negative override assertions so STRATA_METAL_AUTOTUNE=0 passes.
            p::metal_dense_a10_set_override(1);
            p::set_muse_planar_q4k_n16_for_test(0);
            p::set_muse_planar_q4k_n16_head_for_test(1);
            expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                   "metal_muse_planar_q4k_n16_head_enabled() must be OFF when base N16 override == 0");
            p::set_muse_planar_q4k_n16_for_test(1);
            p::set_muse_planar_q4k_n16_head_for_test(0);
            expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                   "metal_muse_planar_q4k_n16_head_enabled() must be OFF when head override == 0");
            p::set_muse_planar_q4k_n16_head_for_test(2);
            expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                   "metal_muse_planar_q4k_n16_head_enabled() must be OFF for invalid head override == 2");
            p::set_muse_planar_q4k_n16_head_for_test(1);
            if (!md::hw_topo().is_apple10) {
                expect(!p::metal_muse_planar_q4k_n16_head_enabled(),
                       "metal_muse_planar_q4k_n16_head_enabled() must fail closed on non-Apple10");
            } else {
                expect(p::metal_muse_planar_q4k_n16_head_enabled(),
                       "metal_muse_planar_q4k_n16_head_enabled() must be ON on Apple10 when both overrides == 1");
            }
        }
        expect(!p::metal_muse_planar_q4k_n16_enabled(),
               "metal_muse_planar_q4k_n16_enabled() must default OFF when non-Muse");
        // Strict two-layer hardware tier graduation matrix for muse_planar_q4k_n16 & muse_planar_q4k_n16_head:
        // ON strictly on verified apple10-64g+ and apple10-ultra-96g+ && is_muse_glimmer && autotune=1; OFF elsewhere.
        {
            struct ScopedN16TierReset {
                ~ScopedN16TierReset() {
                    p::set_muse_planar_q4k_n16_for_test(-1);
                    p::set_muse_planar_q4k_n16_head_for_test(-1);
                    md::set_hw_topo_override_for_test(nullptr);
                    md::set_metal_autotune_override_for_test(-1);
                    md::set_metal_muse_glimmer_override_for_test(-1);
                }
            } tier_guard;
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

            p::set_muse_planar_q4k_n16_for_test(-1);
            p::set_muse_planar_q4k_n16_head_for_test(-1);
            // Verified Apple10 (Pro 64G & Ultra 256G): ON for Muse+autotune=1; OFF for autotune=0, non-Muse, override=0
            for (const auto& t_ver : {pro_64g, ultra_256g}) {
                md::set_hw_topo_override_for_test(&t_ver);
                md::set_metal_autotune_override_for_test(0);
                md::set_metal_muse_glimmer_override_for_test(1);
                expect(!p::metal_muse_planar_q4k_n16_flag_on() && !p::metal_muse_planar_q4k_n16_head_flag_on(),
                       "Q4K_N16 + HEAD must be OFF under autotune=0");
                md::set_metal_autotune_override_for_test(1);
                md::set_metal_muse_glimmer_override_for_test(0);
                expect(!p::metal_muse_planar_q4k_n16_flag_on() && !p::metal_muse_planar_q4k_n16_head_flag_on(),
                       "Q4K_N16 + HEAD must be OFF for non-Muse on verified Apple10");
                md::set_metal_muse_glimmer_override_for_test(1);
                expect(p::metal_muse_planar_q4k_n16_flag_on() && p::metal_muse_planar_q4k_n16_head_flag_on(),
                       "Q4K_N16 + HEAD must default ON on verified Apple10 + Muse + autotune=1");
                p::set_muse_planar_q4k_n16_for_test(0);
                expect(!p::metal_muse_planar_q4k_n16_flag_on() && !p::metal_muse_planar_q4k_n16_enabled() &&
                       !p::metal_muse_planar_q4k_n16_head_enabled(),
                       "Q4K_N16 override=0 must disable base and head on verified Apple10 + Muse");
                p::set_muse_planar_q4k_n16_for_test(-1);
                p::set_muse_planar_q4k_n16_head_for_test(0);
                expect(p::metal_muse_planar_q4k_n16_flag_on() && !p::metal_muse_planar_q4k_n16_head_flag_on(),
                       "Q4K_N16_HEAD override=0 must disable head independently on verified Apple10 + Muse");
                p::set_muse_planar_q4k_n16_head_for_test(-1);
            }
            // Unmeasured tiers (Max 36c / M5 16G / M4 16G) + Muse + autotune=1 -> OFF
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_muse_glimmer_override_for_test(1);
            for (const auto& t : {max_36c, m5_16g, m4_16g}) {
                md::set_hw_topo_override_for_test(&t);
                expect(!p::metal_muse_planar_q4k_n16_flag_on() && !p::metal_muse_planar_q4k_n16_head_flag_on(),
                       "Q4K_N16 + HEAD must stay OFF on unmeasured tiers even for Muse");
            }
        }
        p::set_muse_planar_q4k_n16_for_test(0);
        expect(!p::metal_muse_planar_q4k_n16_enabled(),
               "metal_muse_planar_q4k_n16_enabled() must be OFF when test override == 0");
        p::set_muse_planar_q4k_n16_for_test(1);
        if (!md::hw_topo().is_apple10) {
            expect(!p::metal_muse_planar_q4k_n16_enabled(),
                   "metal_muse_planar_q4k_n16_enabled() must fail closed on non-Apple10");
        } else {
            // Fail-closed load-gate checks: STRATA_METAL_MM=0 and STRATA_METAL_DENSE_A10=0 must disable Q4_K_N16.
            md::allow_mm_rows(false);
            expect(!p::metal_muse_planar_q4k_n16_enabled(),
                   "metal_muse_planar_q4k_n16_enabled() must fail closed when mm_rows(256) is false");
            md::allow_mm_rows(true);

            p::metal_dense_a10_set_override(0);
            expect(!p::metal_muse_planar_q4k_n16_enabled(),
                   "metal_muse_planar_q4k_n16_enabled() must fail closed when dense_a10 is disabled");
            p::metal_dense_a10_set_override(-1);
        }
        p::set_muse_planar_q4k_n16_for_test(-1);

        expect(p::metal_planar_q4k_n16_shape_eligible(256, 16), "shape (256, 16) eligible");
        expect(p::metal_planar_q4k_n16_shape_eligible(6656, 19968), "shape (6656, 19968) eligible");
        expect(p::metal_planar_q4k_n16_shape_eligible(32768, 16), "shape (32768, 16) eligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(0, 16), "shape ni=0 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(256, 0), "shape no=0 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(128, 16), "shape ni<256 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(384, 16), "shape ni%256!=0 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(33024, 16), "shape ni=33024 > 32768 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(36864, 16), "shape ni=36864 > 32768 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(256, 8), "shape no<16 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(256, 24), "shape no%16!=0 ineligible");
        expect(!p::metal_planar_q4k_n16_shape_eligible(256, int64_t(INT_MAX)), "shape no > INT_MAX/2 ineligible");

        // Exercise both small fallback (ni=512, no=48) and multi-threaded path (>=64 stripes & >=4 MiB:
        // ni=6656, no=1280 -> 80 stripes, 4.79 MiB) and assert bit-exactness with single-threaded repack.
        const std::pair<int, int> mt_dims[] = {{512, 48}, {6656, 1280}};
        for (const auto& [ni, no] : mt_dims) {
            const size_t total_b = size_t(no) * size_t(ni / 256) * 144ULL;
            std::vector<uint8_t> raw(total_b);
            for (size_t i = 0; i < total_b; ++i) {
                raw[i] = uint8_t((i * 131u + 17u) & 0xFFu);
            }
            std::vector<uint8_t> out_st(total_b, 0xAAu);
            std::vector<uint8_t> out_mt(total_b, 0x55u);
            p::repack_q4_k_to_n16_cpu(raw.data(), out_st.data(), ni, no);
            p::repack_q4_k_to_n16_cpu_mt(raw.data(), out_mt.data(), ni, no);
            expect(std::memcmp(out_st.data(), out_mt.data(), total_b) == 0,
                   "repack_q4_k_to_n16_cpu_mt must be bit-identical to single-threaded repack");
        }
        // Aliased src==dst on MT entry point
        {
            const int ni = 512, no = 32;
            const size_t total_b = size_t(no) * size_t(ni / 256) * 144ULL;
            std::vector<uint8_t> raw(total_b);
            for (size_t i = 0; i < total_b; ++i) raw[i] = uint8_t(bdist(rng));
            std::vector<uint8_t> out_st(total_b);
            std::vector<uint8_t> out_mt_alias = raw;
            p::repack_q4_k_to_n16_cpu(raw.data(), out_st.data(), ni, no);
            p::repack_q4_k_to_n16_cpu_mt(out_mt_alias.data(), out_mt_alias.data(), ni, no);
            expect(std::memcmp(out_st.data(), out_mt_alias.data(), total_b) == 0,
                   "repack_q4_k_to_n16_cpu_mt aliased src==dst must match single-threaded repack");
        }
    }

    // Invalid-argument guard checks
    uint8_t dummy[256]{};
    auto expect_throw = [&](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, msg);
    };
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(nullptr, dummy, 256, 16); }, "null src must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(dummy, nullptr, 256, 16); }, "null dst must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(dummy, dummy, 128, 16); }, "ni<256 must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(dummy, dummy, 384, 16); }, "ni%256!=0 must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(dummy, dummy, 256, 8); }, "no<16 must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu(dummy, dummy, 256, 24); }, "no%16!=0 must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu_mt(nullptr, dummy, 256, 16); }, "mt null src must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_cpu_mt(dummy, dummy, 256, 24); }, "mt no%16!=0 must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_inplace_cpu(nullptr, 256, 16); }, "inplace null must throw");
    expect_throw([&] { p::repack_q4_k_to_n16_inplace_cpu(dummy, 256, 24); }, "inplace no%16!=0 must throw");

    std::printf("Section 7A (TileQ4K_N16 CPU repack bit-layout, MT parity & gate guards): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_q4k_n16_pro_r17_32_routing() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL q4k_n16_pro_r17_32_routing: %s\n", msg);
            ++bad;
        }
    };

    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * kGiB;
        return t;
    };

    const auto pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const auto ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const auto ultra_48c_64g  = make_topo(true,  false, 17, 48,  64);
    const auto m5_10c_16g     = make_topo(true,  false, 17, 10,  16);
    const auto max_32c_64g    = make_topo(true,  false, 17, 32,  64);
    const auto pro_20c_48g    = make_topo(true,  false, 17, 20,  48);
    const auto m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const auto a11_64c_256g   = make_topo(true,  true,  18, 64, 256);

    struct Shape { int count; int ni; int64_t total_no; };
    const Shape kQkvg{4, 6656, 8704};
    const Shape kWo{1, 4096, 6656};
    const Shape kDown{1, 19968, 6656};
    const Shape kHead{1, 6656, 202048};
    const Shape kWkv{2, 6656, 512};

    auto pick = [](const md::MetalHwTopo& t, bool w4, const Shape& sh, int R, int* base = nullptr) {
        return md::dense_a10_q4k_n16_pick_mul_many_kid(t, w4, sh.count, sh.ni, sh.total_no, R, base);
    };
    auto pick_gu = [](const md::MetalHwTopo& t, bool w4, int R, int* base = nullptr) {
        return md::dense_a10_q4k_n16_pick_gu_swiglu_kid(t, w4, 6656, 19968, R, base);
    };

    // 1. Apple10 Pro (20c 64G): R=17..32 -> k4_fast (13) for qkvg/wo/ffn_down, k2 (12) for lm_head, k8 (6) for wkv;
    //    R=48 unchanged (12/7/5); w4_enabled=false returns base_kid (5/6).
    for (int R : {17, 24, 28, 32}) {
        expect(pick(pro_20c_64g, true, kQkvg, R) == 13, "Pro 20c 64G R=17..32 qkvg must select kid=13");
        expect(pick(pro_20c_64g, true, kWo,   R) == 13, "Pro 20c 64G R=17..32 wo must select kid=13");
        expect(pick(pro_20c_64g, true, kDown, R) == 13, "Pro 20c 64G R=17..32 ffn_down must select kid=13");
        expect(pick(pro_20c_64g, true, kHead, R) == 12, "Pro 20c 64G R=17..32 lm_head must stay kid=12");
        expect(pick(pro_20c_64g, true, kWkv,  R) ==  6, "Pro 20c 64G R=17..32 wkv must stay kid=6");
        for (const Shape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
            int base = -1;
            const int got = pick(pro_20c_64g, false, sh, R, &base);
            expect(got == base && (base == 5 || base == 6), "Pro w4=false must return base_kid (5/6)");
        }
    }
    expect(pick(pro_20c_64g, true, kQkvg, 48) == 12, "Pro R=48 qkvg must stay kid=12");
    expect(pick(pro_20c_64g, true, kWo,   48) == 12, "Pro R=48 wo must stay kid=12");
    expect(pick(pro_20c_64g, true, kHead, 48) == 12, "Pro R=48 lm_head must stay kid=12");
    expect(pick(pro_20c_64g, true, kDown, 48) ==  7, "Pro R=48 ffn_down must stay base kid=7");
    expect(pick(pro_20c_64g, true, kWkv,  48) ==  5, "Pro R=48 wkv must stay base kid=5");

    // 2. Apple10 Ultra (64c 256G): GEMM routing and GU R<=32 stay byte-identical;
    //    GU R=33..64 routes to gu_32x16_k64_kh2 (kid=7) when w4=true and falls back to base kid=3 when w4=false.
    for (int R : {17, 24, 28, 32}) {
        expect(pick(ultra_64c_256g, true, kQkvg, R) == 13, "Ultra R=17..32 qkvg must stay kid=13");
        expect(pick(ultra_64c_256g, true, kDown, R) == 13, "Ultra R=17..32 ffn_down must stay kid=13");
        expect(pick(ultra_64c_256g, true, kWo,   R) == ((R <= 24) ? 14 : 13), "Ultra wo R<=24->14, R>24->13");
        expect(pick(ultra_64c_256g, true, kHead, R) == 12, "Ultra R=17..32 lm_head must stay kid=12");
        expect(pick(ultra_64c_256g, true, kWkv,  R) ==  6, "Ultra R=17..32 wkv must stay kid=6");
    }
    for (int R : {33, 48, 64}) {
        expect(pick(ultra_64c_256g, true, kQkvg, R) == 7, "Ultra R=33..64 qkvg must stay base kid=7");
        expect(pick(ultra_64c_256g, true, kWo,   R) == 7, "Ultra R=33..64 wo must stay base kid=7");
        expect(pick(ultra_64c_256g, true, kDown, R) == 7, "Ultra R=33..64 ffn_down must stay base kid=7");
        expect(pick(ultra_64c_256g, true, kHead, R) == 7, "Ultra R=33..64 lm_head must stay base kid=7");
        expect(pick(ultra_64c_256g, true, kWkv,  R) == 5, "Ultra R=33..64 wkv must stay base kid=5");
    }
    expect(pick_gu(ultra_64c_256g, true, 1) == 1, "Ultra GU R=1 must stay kid=1");
    for (int R : {2, 8, 12}) {
        expect(pick_gu(ultra_64c_256g, true, R) == 2, "Ultra GU R=2..12 must stay base kid=2");
    }
    for (int R : {13, 16}) {
        expect(pick_gu(ultra_64c_256g, true, R) == 4, "Ultra GU R=13..16 must stay kid=4");
    }
    for (int R : {17, 24, 28, 32}) {
        expect(pick_gu(ultra_64c_256g, true, R) == 5, "Ultra GU R=17..32 must stay kid=5");
    }
    for (int R : {33, 47, 48, 63, 64}) {
        int base_on = -1;
        int base_off = -1;
        expect(pick_gu(ultra_64c_256g, true,  R, &base_on)  == 7 && base_on  == 3,
               "Ultra GU R=33..64 w4=true must select kid=7 with base_kid=3");
        expect(pick_gu(ultra_64c_256g, false, R, &base_off) == 3 && base_off == 3,
               "Ultra GU R=33..64 w4=false must fall back to base_kid=3");
    }

    // 3. Unmeasured Apple10 (48c 64G, 10c 16G, 32c 64G, 20c 48G): default W4 OFF; forced W4=1 stays pre-P2 Wave 5A.
    for (const auto& un : {ultra_48c_64g, m5_10c_16g, max_32c_64g, pro_20c_48g}) {
        expect(!md::metal_tier_defaults(un, true, false, true).muse_q4k_w4,
               "Unmeasured Apple10 must keep default muse_q4k_w4=false");
        for (int R : {17, 24, 28, 32}) {
            const int want_main = (R <= 24) ? 14 : 13;
            expect(pick(un, true, kQkvg, R) == want_main, "Unmeasured Apple10 qkvg must stay Wave 5A");
            expect(pick(un, true, kWo,   R) == want_main, "Unmeasured Apple10 wo must stay Wave 5A");
            expect(pick(un, true, kDown, R) == want_main, "Unmeasured Apple10 ffn_down must stay Wave 5A");
            expect(pick(un, true, kHead, R) == 12,        "Unmeasured Apple10 lm_head must stay kid=12");
            expect(pick(un, true, kWkv,  R) ==  6,        "Unmeasured Apple10 wkv must stay kid=6");
        }
        for (int R : {17, 24, 28, 32, 33, 48, 64}) {
            int base = -1;
            expect(pick_gu(un, false, R, &base) == 3 && base == 3,
                   "Unmeasured Apple10 GU w4=false must return base_kid=3");
            expect(pick_gu(un, true,  R) == 5,
                   "Unmeasured Apple10 GU forced w4=true must stay pre-P2 Wave 5A kid=5 (no kid=7 leakage)");
        }
    }

    // 4. Apple9 (M4 10c 16G) & Apple11 (gen=18): always base_kid even under forced w4=true.
    for (const auto& other : {m4_10c_16g, a11_64c_256g}) {
        expect(!md::metal_tier_defaults(other, true, false, true).muse_q4k_w4,
               "Apple9/Apple11 must keep default muse_q4k_w4=false");
        for (int R : {17, 24, 28, 32, 33, 48, 64}) {
            for (const Shape& sh : {kQkvg, kWo, kDown, kHead, kWkv}) {
                int base = -1;
                expect(pick(other, true, sh, R, &base) == base,
                       "Apple9/Apple11 must return base_kid even when w4=true");
            }
            int gu_base = -1;
            expect(pick_gu(other, true, R, &gu_base) == gu_base && gu_base == 3,
                   "Apple9/Apple11 GU must return base_kid even when w4=true");
        }
    }

    std::printf("Section 7A-2 (TileQ4K_N16 Pro R=17..32 & Ultra GU R=33..64 topology-pinning policy): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

int test_q4k_n16_esg4_suffix_routing() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL q4k_n16_esg4_suffix_routing: %s\n", msg);
            ++bad;
        }
    };

    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_topo = [&](bool a10, bool a11, int gen, int cores, uint64_t ram_gib) {
        md::MetalHwTopo t{};
        t.is_apple10 = a10;
        t.is_apple11 = a11;
        t.gpu_gen = gen;
        t.gpu_cores = cores;
        t.host_ram_bytes = ram_gib * kGiB;
        return t;
    };

    const auto pro_20c_64g    = make_topo(true,  false, 17, 20,  64);
    const auto pro_16c_64g    = make_topo(true,  false, 17, 16,  64);
    const auto pro_24c_128g   = make_topo(true,  false, 17, 24, 128);
    const auto ultra_64c_256g = make_topo(true,  false, 17, 64, 256);
    const auto ultra_48c_96g  = make_topo(true,  false, 17, 48,  96);
    const auto m5_10c_16g     = make_topo(true,  false, 17, 10,  16);
    const auto m5_8c_24g      = make_topo(true,  false, 17,  8,  24);
    const auto pro_20c_48g    = make_topo(true,  false, 17, 20,  48);
    const auto max_32c_64g    = make_topo(true,  false, 17, 32,  64);
    const auto m3_10c_24g     = make_topo(false, false, 15, 10,  24);
    const auto m4_10c_16g     = make_topo(false, false, 16, 10,  16);
    const auto a11_20c_64g    = make_topo(true,  true,  18, 20,  64);

    // 1. Pure planner metal_dense_a10_q4k_n16_max_rows(topo, autotune, force_m3)
    for (const auto& t_pro : {pro_20c_64g, pro_16c_64g, pro_24c_128g}) {
        expect(p::metal_dense_a10_q4k_n16_max_rows(t_pro, /*autotune=*/true, /*force_m3=*/false) == 384,
               "Pro 64G+ with autotune=1,!force_m3 must return max_rows == 384");
        expect(p::metal_dense_a10_q4k_n16_max_rows(t_pro, /*autotune=*/false, /*force_m3=*/false) == 64,
               "Pro 64G+ with autotune=0 must return max_rows == 64");
        expect(p::metal_dense_a10_q4k_n16_max_rows(t_pro, /*autotune=*/true, /*force_m3=*/true) == 64,
               "Pro 64G+ with force_m3=1 must return max_rows == 64");
        expect(p::metal_dense_a10_q4k_n16_max_rows(t_pro, /*autotune=*/false, /*force_m3=*/true) == 64,
               "Pro 64G+ with autotune=0,force_m3=1 must return max_rows == 64");
    }
    for (const auto& t_other : {ultra_64c_256g, ultra_48c_96g, m5_10c_16g, m5_8c_24g,
                                pro_20c_48g, max_32c_64g, m3_10c_24g, m4_10c_16g, a11_20c_64g}) {
        expect(p::metal_dense_a10_q4k_n16_max_rows(t_other, /*autotune=*/true, /*force_m3=*/false) == 64,
               "All non-Pro-64G+ tiers must stay at max_rows == 64");
    }

    struct Shape { int count; int ni; int64_t total_no; bool aligned64; };
    const Shape kQkvg{4, 6656, 8704, true};
    const Shape kWo{1, 4096, 6656, true};
    const Shape kDown{1, 19968, 6656, true};
    const Shape kHead{1, 6656, 202048, true};
    const Shape kOddNo{2, 6656, 128, false};  // e.g. {96, 32} where individual n_outs[j] % 64 != 0

    auto pick_m = [](const md::MetalHwTopo& t, bool w4, const Shape& sh, int R,
                     int* base = nullptr, bool autotune = true) {
        return md::dense_a10_q4k_n16_pick_mul_many_kid(
            t, w4, sh.count, sh.ni, sh.total_no, R, base, sh.aligned64, autotune);
    };
    auto pick_gu = [](const md::MetalHwTopo& t, bool w4, int n_ff, int R,
                      int* base = nullptr, bool autotune = true) {
        return md::dense_a10_q4k_n16_pick_gu_swiglu_kid(t, w4, 6656, n_ff, R, base, autotune);
    };

    // 2. Apple10 Pro 20c 64G: R == 64 & R in [65..384] -> esg4; R <= 63 unchanged; LM head & unaligned protected.
    {
        int base = -1;
        // R == 64
        for (const Shape& sh : {kQkvg, kWo, kDown}) {
            expect(pick_m(pro_20c_64g, true, sh, 64, &base) == 17 && base == 7,
                   "Pro20 64G R=64 qkvg/wo/down must pick esg4_64x64_k128 (kid=17, base=7)");
            expect(pick_m(pro_20c_64g, false, sh, 64, &base) == 7 && base == 7,
                   "Pro20 64G R=64 w4=false must return base_kid=7");
        }
        expect(pick_m(pro_20c_64g, true, kHead, 64, &base) == 12 && base == 7,
               "Pro20 64G R=64 lm_head must stay kid=12 (never esg4)");
        expect(pick_m(pro_20c_64g, true, kOddNo, 64, &base) == 5 && base == 5,
               "Pro20 64G R=64 non-64-aligned mul_many must not select esg4");
        expect(pick_m(pro_20c_64g, true, kWo, 64, &base, /*autotune=*/false) == 12,
               "Pro20 64G R=64 autotune=false wo must stay kid=12");
        expect(pick_m(pro_20c_64g, true, kDown, 64, &base, /*autotune=*/false) == 7,
               "Pro20 64G R=64 autotune=false ffn_down must stay base kid=7");
        expect(pick_gu(pro_20c_64g, true, 19968, 64, &base) == 9 && base == 3,
               "Pro20 64G R=64 gu(19968) must pick gu_esg4_64x32_k128 (kid=9, base=3)");
        expect(pick_gu(pro_20c_64g, true, 48, 64, &base) == 7 && base == 3,
               "Pro20 64G R=64 gu(n_ff=48) must stay kid=7 (not %32)");
        expect(pick_gu(pro_20c_64g, true, 19968, 64, &base, /*autotune=*/false) == 7,
               "Pro20 64G R=64 autotune=false gu must stay kid=7");

        // R in [65..96] -> TM=32 esg4 (kid=16 / gu kid=8)
        for (int R : {65, 80, 96}) {
            for (const Shape& sh : {kQkvg, kWo, kDown}) {
                expect(pick_m(pro_20c_64g, true, sh, R, &base) == 16 && base == 0,
                       "Pro20 64G R in [65..96] qkvg/wo/down must pick esg4_32x64_k128 (kid=16)");
                expect(pick_m(pro_20c_64g, false, sh, R, &base) == 0 && base == 0,
                       "Pro20 64G R in [65..96] w4=false must return 0");
                expect(pick_m(pro_20c_64g, true, sh, R, &base, /*autotune=*/false) == 0 && base == 0,
                       "Pro20 64G R in [65..96] autotune=false must return 0");
            }
            expect(pick_m(pro_20c_64g, true, kHead, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [65..96] lm_head must return 0");
            expect(pick_m(pro_20c_64g, true, kOddNo, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [65..96] unaligned mul_many must return 0");
            expect(pick_gu(pro_20c_64g, true, 19968, R, &base) == 8 && base == 0,
                   "Pro20 64G R in [65..96] gu(19968) must pick gu_esg4_32x32_k128 (kid=8)");
            expect(pick_gu(pro_20c_64g, true, 48, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [65..96] gu(n_ff=48) must return 0");
            expect(pick_gu(pro_20c_64g, false, 19968, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [65..96] w4=false gu must return 0");
            expect(pick_gu(pro_20c_64g, true, 19968, R, &base, /*autotune=*/false) == 0 && base == 0,
                   "Pro20 64G R in [65..96] autotune=false gu must return 0");
        }

        // R in [97..384] -> TM=64 esg4 (kid=17 / gu kid=9)
        for (int R : {97, 119, 128, 192, 237, 256, 384}) {
            for (const Shape& sh : {kQkvg, kWo, kDown}) {
                expect(pick_m(pro_20c_64g, true, sh, R, &base) == 17 && base == 0,
                       "Pro20 64G R in [97..384] qkvg/wo/down must pick esg4_64x64_k128 (kid=17)");
                expect(pick_m(pro_20c_64g, false, sh, R, &base) == 0 && base == 0,
                       "Pro20 64G R in [97..384] w4=false must return 0");
                expect(pick_m(pro_20c_64g, true, sh, R, &base, /*autotune=*/false) == 0 && base == 0,
                       "Pro20 64G R in [97..384] autotune=false must return 0");
            }
            expect(pick_m(pro_20c_64g, true, kHead, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [97..384] lm_head must return 0");
            expect(pick_m(pro_20c_64g, true, kOddNo, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [97..384] unaligned mul_many must return 0");
            expect(pick_gu(pro_20c_64g, true, 19968, R, &base) == 9 && base == 0,
                   "Pro20 64G R in [97..384] gu(19968) must pick gu_esg4_64x32_k128 (kid=9)");
            expect(pick_gu(pro_20c_64g, true, 48, R, &base) == 0 && base == 0,
                   "Pro20 64G R in [97..384] gu(n_ff=48) must return 0");
        }

        // R == 385 -> out of bounds (0)
        expect(pick_m(pro_20c_64g, true, kQkvg, 385, &base) == 0 && base == 0, "R=385 mul_many must return 0");
        expect(pick_gu(pro_20c_64g, true, 19968, 385, &base) == 0 && base == 0, "R=385 gu must return 0");

        // R <= 63 on Pro20 64G -> 100% unchanged from origin/main
        expect(pick_m(pro_20c_64g, true, kQkvg,  1) ==  2, "Pro20 R=1 qkvg must stay kid=2");
        expect(pick_m(pro_20c_64g, true, kWo,   16) == 15, "Pro20 R=16 wo must stay kid=15");
        expect(pick_m(pro_20c_64g, true, kQkvg, 32) == 13, "Pro20 R=32 qkvg must stay kid=13");
        expect(pick_m(pro_20c_64g, true, kQkvg, 48) == 12, "Pro20 R=48 qkvg must stay kid=12");
        expect(pick_m(pro_20c_64g, true, kQkvg, 63) ==  7, "Pro20 R=63 qkvg must stay kid=7");
        expect(pick_m(pro_20c_64g, true, kWo,   63) == 12, "Pro20 R=63 wo must stay kid=12");
        expect(pick_m(pro_20c_64g, true, kDown, 63) ==  7, "Pro20 R=63 ffn_down must stay kid=7");
        expect(pick_gu(pro_20c_64g, true, 19968,  8) == 6, "Pro20 R=8 gu must stay kid=6");
        expect(pick_gu(pro_20c_64g, true, 19968, 16) == 4, "Pro20 R=16 gu must stay kid=4");
        expect(pick_gu(pro_20c_64g, true, 19968, 24) == 5, "Pro20 R=24 gu must stay kid=5");
        expect(pick_gu(pro_20c_64g, true, 19968, 32) == 7, "Pro20 R=32 gu must stay kid=7");
        expect(pick_gu(pro_20c_64g, true, 19968, 63) == 7, "Pro20 R=63 gu must stay kid=7");
    }

    // 3. All other tiers (Ultra64, Ultra48, M5-16G, M5-24G, Pro48G, Max32, M3, M4, A11):
    //    R == 64 byte-identical (never esg4) and R > 64 strictly returns 0.
    for (const auto& t_other : {ultra_64c_256g, ultra_48c_96g, m5_10c_16g, m5_8c_24g,
                                pro_20c_48g, max_32c_64g, m3_10c_24g, m4_10c_16g, a11_20c_64g}) {
        for (const Shape& sh : {kQkvg, kWo, kDown, kHead}) {
            const int k64 = pick_m(t_other, true, sh, 64);
            expect(k64 != 16 && k64 != 17, "Non-Pro-64G+ tier must never pick esg4 mul_many at R=64");
        }
        const int g64 = pick_gu(t_other, true, 19968, 64);
        expect(g64 != 8 && g64 != 9, "Non-Pro-64G+ tier must never pick esg4 gu at R=64");
        for (int R : {65, 96, 119, 128, 237, 384}) {
            int base = -1;
            for (const Shape& sh : {kQkvg, kWo, kDown, kHead}) {
                expect(pick_m(t_other, true, sh, R, &base) == 0 && base == 0,
                       "Non-Pro-64G+ tier must return 0 for mul_many R > 64");
            }
            expect(pick_gu(t_other, true, 19968, R, &base) == 0 && base == 0,
                   "Non-Pro-64G+ tier must return 0 for gu R > 64");
        }
    }

    // 4. Runtime fail-closed checks (must never compile esg4/W4 pipelines or allocate suffix scratch)
    {
        struct ScopedRouteGuard {
            ~ScopedRouteGuard() {
                md::set_hw_topo_override_for_test(nullptr);
                md::set_metal_autotune_override_for_test(-1);
                md::set_metal_force_m3_override_for_test(-1);
            }
        } rg;
        for (const auto& t_other : {ultra_64c_256g, m5_10c_16g, pro_20c_48g, m3_10c_24g, m4_10c_16g}) {
            md::set_hw_topo_override_for_test(&t_other);
            md::set_metal_autotune_override_for_test(1);
            md::set_metal_force_m3_override_for_test(0);
            expect(p::metal_dense_a10_q4k_n16_max_rows_now() == 64,
                   "max_rows_now() must stay 64 on non-Pro-64G+ tiers");
        }
        md::set_hw_topo_override_for_test(&pro_20c_64g);
        md::set_metal_autotune_override_for_test(0);
        md::set_metal_force_m3_override_for_test(0);
        expect(p::metal_dense_a10_q4k_n16_max_rows_now() == 64,
               "max_rows_now() must stay 64 when AUTOTUNE=0");
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(1);
        expect(p::metal_dense_a10_q4k_n16_max_rows_now() == 64,
               "max_rows_now() must stay 64 when FORCE_M3=1");
        expect(!md::dense_a10_q4k_n16_esg4_pipelines_probed(),
               "esg4 pipelines must remain unprobed on non-Pro-64G+ / AUTOTUNE=0 / FORCE_M3=1");
        expect(!md::dense_a10_q4k_n16_w4_pipelines_probed(),
               "w4 pipelines must remain unprobed during pure routing policy checks");
        expect(md::dense_a10_q4k_suffix_scratch_allocated_bytes() == 0,
               "suffix scratch must remain 0 B prior to any rows > 64 call");
    }

    std::printf("Section 7A-3 (TileQ4K_N16 Apple10 Pro 64G+ esg4 suffix routing & tier guards): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

int test_q4k_n16_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const char* kGemmNames[8] = {
        "none", "m1_k4", "m1_k8",
        "rw_16x16_k64_k4", "rw_16x16_k64_k8",
        "rw_32x16_k64_k4", "rw_32x16_k64_k8", "rw_64x16_k64_k4",
    };
    const char* kGuNames[4] = {
        "none", "gu_m1_kh4", "gu_16x16_k64_kh4", "gu_32x16_k64_kh4",
    };
    constexpr float kTestScale = 1.0f / 0.37f;

    auto check_result = [&](const char* label, const ErrorStats& st,
                            double max_abs_tol = 5e-2, double rel_l2_tol = 2e-3, double cos_tol = 0.99999) {
        const bool ok = (st.nonfin == 0) && (st.max_abs <= max_abs_tol) &&
                        (st.rel_l2 <= rel_l2_tol) && (st.cos_sim >= cos_tol);
        if (!ok) {
            std::printf("FAIL %s: nonfin=%d max_abs=%.5g rel_L2=%.5g cos=%.8f\n",
                        label, st.nonfin, st.max_abs, st.rel_l2, st.cos_sim);
            ++bad;
        }
    };

    // 7B-1. Single-matrix & Multi-matrix (count=1, count=4) across R = {1, 2, 7, 16, 17, 24, 32, 33, 48, 64}
    //       Covers n_sb < K_SG (256 -> 1, 512 -> 2), non-multiple n_sb (6656 -> 26, 19968 -> 78),
    //       scale == 1.0f and scale == 1.0f / 0.37f.
    struct N16Case {
        const char* name;
        int ni;
        int count;
        int nos[4];
        int max_unique;
        bool check_scale;
    };
    const N16Case cases[] = {
        {"n16_sb1_256x64",       256, 1, {  64,    0,   0,   0},   64, true},
        {"n16_quad_sb2_512",     512, 4, {  64,   48,  32,  16},   64, true},
        {"n16_muse_wo_4096",    4096, 1, {6656,    0,   0,   0}, 1021, true},
        {"n16_muse_qkvg_6656",  6656, 4, {4096, 4096, 256, 256}, 1021, true},
        {"n16_muse_dn_19968",  19968, 1, {6656,    0,   0,   0}, 1021, true},
    };
    const int all_r[] = {1, 2, 7, 16, 17, 24, 32, 33, 48, 64};

    for (const auto& tc : cases) {
        QuantMatrixQ4kN16 w[4];
        std::unique_ptr<Buffer> d_y[4];
        const void* ws[4]{};
        float* ys[4]{};
        for (int j = 0; j < tc.count; ++j) {
            w[j].init(tc.ni, tc.nos[j], tc.max_unique, rng);
            d_y[j] = std::make_unique<Buffer>(64u * size_t(tc.nos[j]) * sizeof(float));
            ws[j] = w[j].d_n16->ptr;
            ys[j] = d_y[j]->as<float>();
        }
        const float x_lim = (tc.ni >= 16384) ? 0.18f : 0.25f;
        auto h_x_f32 = rand_f32(64u * size_t(tc.ni), rng, -x_lim, x_lim);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        for (int R : all_r) {
            std::vector<int> kids;
            if (R == 1) {
                kids = {1, 2};
            } else if (R <= 16) {
                kids = {3, 4, 5, 6, 7};
            } else if (R == 17 || R == 33) {
                kids = {3, 4, 5, 6, 7};
            } else {
                kids = {5, 6, 7};
            }
            const bool run_scaled = tc.check_scale && (R == 1 || R == 7 || R == 16 || R == 17 || R == 33 || R == 64);
            const float scales[2] = {1.0f, kTestScale};
            const int n_sc = run_scaled ? 2 : 1;

            for (int si = 0; si < n_sc; ++si) {
                const float sc = scales[si];
                std::vector<double> refs[4];
                for (int j = 0; j < tc.count; ++j) {
                    refs[j] = w[j].base.ref_gemm_f64(h_x_ref, R, sc);
                }
                for (int kid : kids) {
                    for (int j = 0; j < tc.count; ++j) {
                        ck(g::memset_async(d_y[j]->ptr, 0xFF, size_t(R) * size_t(tc.nos[j]) * sizeof(float), s));
                    }
                    if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                            ws, d_x_h.ptr, ys, tc.nos, tc.count, tc.ni, R, sc, kid, s)) {
                        std::printf("FAIL n16 launch %s R=%d k=%s s=%.3f\n", tc.name, R, kGemmNames[kid], sc);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < tc.count; ++j) {
                        auto gj = d_y[j]->read<float>(size_t(R) * size_t(tc.nos[j]));
                        char lbl[160];
                        std::snprintf(lbl, sizeof(lbl), "%s[%d] R=%d k=%s s=%.3f",
                                      tc.name, j, R, kGemmNames[kid], sc);
                        check_result(lbl, compute_stats(gj.data(), refs[j].data(), refs[j].size()));
                    }
                }
            }
        }
    }

    // 7B-2. Fused Gate+Up+SwiGLU -> FP16 (gu_swiglu_m1_kh4, gu_swiglu_16x16_k64_kh4, gu_swiglu_32x16_k64_kh4)
    struct N16GuCase {
        const char* name;
        int ni;
        int n_ff;
        int max_unique;
        float x_lim;
    };
    const N16GuCase gu_cases[] = {
        {"n16_gu_sb1_256x64",      256,    64,   64, 0.35f},
        {"n16_gu_sb2_512x128",     512,   128,  128, 0.30f},
        {"n16_gu_muse_6656x19968",6656, 19968, 1021, 0.11f},
    };
    for (const auto& gc : gu_cases) {
        QuantMatrixQ4kN16 wg, wu;
        wg.init(gc.ni, gc.n_ff, gc.max_unique, rng);
        wu.init(gc.ni, gc.n_ff, gc.max_unique, rng);
        auto h_x_f32 = rand_f32(64u * size_t(gc.ni), rng, -gc.x_lim, gc.x_lim);
        auto h_x_f16 = f32_to_f16_vec(h_x_f32);
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_x_h(h_x_f16.size() * sizeof(uint16_t));
        d_x_h.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_out_h(64u * size_t(gc.n_ff) * sizeof(uint16_t));

        for (int R : all_r) {
            const auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            std::vector<double> ref_swi(size_t(R) * size_t(gc.n_ff));
            for (size_t i = 0; i < ref_swi.size(); ++i) {
                const double gv = rg[i];
                const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
            }

            std::vector<int> kids;
            if (R == 1) {
                kids = {1};
            } else if (R <= 17 || R == 33) {
                kids = {2, 3};
            } else {
                kids = {3};
            }
            for (int kid : kids) {
                ck(g::memset_async(d_out_h.ptr, 0xFF, size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t), s));
                if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_x_h.ptr, d_out_h.ptr, gc.ni, gc.n_ff, R, kid, s)) {
                    std::printf("FAIL n16_gu launch %s R=%d k=%s\n", gc.name, R, kGuNames[kid]);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto got_f32 = f16_to_f32_vec(d_out_h.read<uint16_t>(size_t(R) * size_t(gc.n_ff)));
                char lbl[160];
                std::snprintf(lbl, sizeof(lbl), "%s R=%d k=%s", gc.name, R, kGuNames[kid]);
                check_result(lbl, compute_stats(got_f32.data(), ref_swi.data(), ref_swi.size()));
            }
        }
    }

    // 7B-3. Coalesced TileQ4K_N16 -> FP16 slice dequantization: slices [0..64) & [32..96)
    const int dq_nis[] = {512, 6656};
    for (int ni : dq_nis) {
        constexpr int no = 128;
        QuantMatrixQ4kN16 wm;
        wm.init(ni, no, no, rng);

        struct SliceSpec {
            int n0;
            int n_slice;
            const char* tag;
        };
        const SliceSpec slices[] = {
            { 0, 64, "[0..64)"},
            {32, 64, "[32..96)"},
        };
        for (const auto& sl : slices) {
            const size_t n_el = size_t(sl.n_slice) * size_t(ni);
            Buffer d_n16_f16(n_el * sizeof(uint16_t));
            Buffer d_raw_f16(n_el * sizeof(uint16_t));
            ck(g::memset_async(d_n16_f16.ptr, 0xFF, n_el * sizeof(uint16_t), s));
            ck(g::memset_async(d_raw_f16.ptr, 0xFF, n_el * sizeof(uint16_t), s));

            if (!md::dense_a10_q4k_n16_dq_to_f16_explicit(wm.d_n16->ptr, d_n16_f16.ptr, ni, sl.n0, sl.n_slice, s)) {
                std::printf("FAIL n16_dq launch ni=%d slice=%s\n", ni, sl.tag);
                ++bad;
                continue;
            }
            launch_raw_dq_q4_k_to_f16(wm.base.d_w->ptr, d_raw_f16.ptr, ni, sl.n0, sl.n_slice, s);
            ck(g::stream_synchronize(s));

            auto got_n16 = f16_to_f32_vec(d_n16_f16.read<uint16_t>(n_el));
            auto got_raw = f16_to_f32_vec(d_raw_f16.read<uint16_t>(n_el));
            std::vector<double> ref_dq(n_el);
            for (int r = 0; r < sl.n_slice; ++r) {
                const float* src_row = wm.base.deq_unique.data() + size_t(sl.n0 + r) * size_t(ni);
                for (int k = 0; k < ni; ++k) {
                    ref_dq[size_t(r) * size_t(ni) + size_t(k)] = double(src_row[k]);
                }
            }
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "n16_dq_vs_f64 ni=%d %s", ni, sl.tag);
            check_result(lbl, compute_stats(got_n16.data(), ref_dq.data(), n_el));
            std::snprintf(lbl, sizeof(lbl), "n16_dq_vs_raw ni=%d %s", ni, sl.tag);
            check_result(lbl, compute_stats_f32(got_n16.data(), got_raw.data(), n_el));
        }
    }

    // 7B-4. Gate 0b production auto-selectors (mul_many_f16, mul_f16, gu_swiglu_f16) at R={1,4,8,16,24,32,48,64}
    {
        const int auto_r[] = {1, 4, 8, 16, 24, 32, 48, 64};

        // (a) Small-N pair (total_no = 512 <= 1024 -> exercises kM1K8, kRw16x16K8, kRw32x16K8, kRw32x16K4)
        {
            const int ni = 6656;
            const int nos[2] = {256, 256};
            QuantMatrixQ4kN16 w0, w1;
            w0.init(ni, nos[0], 256, rng);
            w1.init(ni, nos[1], 256, rng);
            const void* ws[2] = {w0.d_n16->ptr, w1.d_n16->ptr};
            Buffer d_y0(64u * size_t(nos[0]) * sizeof(float));
            Buffer d_y1(64u * size_t(nos[1]) * sizeof(float));
            float* ys[2] = {d_y0.as<float>(), d_y1.as<float>()};
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(ni), rng, -0.25f, 0.25f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            for (int R : auto_r) {
                ck(g::memset_async(d_y0.ptr, 0xFF, size_t(R) * size_t(nos[0]) * sizeof(float), s));
                ck(g::memset_async(d_y1.ptr, 0xFF, size_t(R) * size_t(nos[1]) * sizeof(float), s));
                if (!p::metal_dense_a10_q4k_n16_mul_many_f16(ws, d_xh.ptr, ys, nos, 2, ni, R, 1.0f, s)) {
                    std::printf("FAIL n16_auto_wkv launch R=%d\n", R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto r0 = w0.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto r1 = w1.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto g0 = d_y0.read<float>(r0.size());
                auto g1 = d_y1.read<float>(r1.size());
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "n16_auto_wkv[0] R=%d", R);
                check_result(lbl, compute_stats(g0.data(), r0.data(), r0.size()));
                std::snprintf(lbl, sizeof(lbl), "n16_auto_wkv[1] R=%d", R);
                check_result(lbl, compute_stats(g1.data(), r1.data(), r1.size()));
            }
        }

        // (b) 4-way QKVG (total_no = 8704 >= 4096, ni <= 8192 -> exercises kRw16x16K4 at R=16 & kRw64x16K4 at R=48/64)
        {
            const int ni = 6656;
            const int nos[4] = {4096, 4096, 256, 256};
            QuantMatrixQ4kN16 w[4];
            std::unique_ptr<Buffer> dy[4];
            const void* ws[4]{};
            float* ys[4]{};
            for (int j = 0; j < 4; ++j) {
                w[j].init(ni, nos[j], 512, rng);
                dy[j] = std::make_unique<Buffer>(64u * size_t(nos[j]) * sizeof(float));
                ws[j] = w[j].d_n16->ptr;
                ys[j] = dy[j]->as<float>();
            }
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(ni), rng, -0.25f, 0.25f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            for (int R : auto_r) {
                for (int j = 0; j < 4; ++j) {
                    ck(g::memset_async(dy[j]->ptr, 0xFF, size_t(R) * size_t(nos[j]) * sizeof(float), s));
                }
                if (!p::metal_dense_a10_q4k_n16_mul_many_f16(ws, d_xh.ptr, ys, nos, 4, ni, R, 1.0f, s)) {
                    std::printf("FAIL n16_auto_qkvg launch R=%d\n", R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                for (int j = 0; j < 4; ++j) {
                    auto ref = w[j].base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    auto got = dy[j]->read<float>(ref.size());
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "n16_auto_qkvg[%d] R=%d", j, R);
                    check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()));
                }
            }
        }

        // (c) Wide-K single matrix via metal_dense_a10_q4k_n16_mul_f16 (ffn_down 19968 -> 6656, with scale)
        {
            const int ni = 19968, no = 6656;
            QuantMatrixQ4kN16 w;
            w.init(ni, no, 512, rng);
            Buffer d_y(64u * size_t(no) * sizeof(float));
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(ni), rng, -0.18f, 0.18f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            for (int R : auto_r) {
                const float sc = (R == 16 || R == 64) ? kTestScale : 1.0f;
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(float), s));
                if (!p::metal_dense_a10_q4k_n16_mul_f16(w.d_n16->ptr, d_xh.ptr, d_y.as<float>(), ni, no, R, sc, s)) {
                    std::printf("FAIL n16_auto_down launch R=%d\n", R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto ref = w.base.ref_gemm_f64(h_x_ref, R, sc);
                auto got = d_y.read<float>(ref.size());
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "n16_auto_down R=%d s=%.3f", R, sc);
                check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()));
            }
        }

        // (d) Fused Gate+Up+SwiGLU -> FP16 via metal_dense_a10_q4k_n16_gu_swiglu_f16
        {
            const int ni = 6656, n_ff = 19968;
            QuantMatrixQ4kN16 wg, wu;
            wg.init(ni, n_ff, 512, rng);
            wu.init(ni, n_ff, 512, rng);
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(ni), rng, -0.11f, 0.11f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            Buffer d_out(64u * size_t(n_ff) * sizeof(uint16_t));
            for (int R : auto_r) {
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(R) * size_t(n_ff) * sizeof(uint16_t), s));
                if (!p::metal_dense_a10_q4k_n16_gu_swiglu_f16(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, n_ff, R, s)) {
                    std::printf("FAIL n16_auto_gu launch R=%d\n", R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                std::vector<double> ref_swi(size_t(R) * size_t(n_ff));
                for (size_t i = 0; i < ref_swi.size(); ++i) {
                    const double gv = rg[i];
                    const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                    ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                }
                auto got = f16_to_f32_vec(d_out.read<uint16_t>(ref_swi.size()));
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "n16_auto_gu R=%d", R);
                check_result(lbl, compute_stats(got.data(), ref_swi.data(), ref_swi.size()));
            }
        }
    }

    // 7B-5. Gate 0b Mmq::mul registered TileQ4K_N16 dispatch:
    //       (a) decode R=16, (b) small-nr prefill R=128 via dq_store (nr=256),
    //       (c) large-nr prefill R=128 via try_fp16_slice_mul (nr=5376, nc=6656 -> 68.25 MiB > 64 MiB kDqMax).
    {
        struct ScopedN16Reg {
            const void* ptr = nullptr;
            size_t bytes = 0;
            ScopedN16Reg(const void* p, size_t b, int64_t ni, int64_t no) : ptr(p), bytes(b) {
                p::metal_planar_pack_register(p, b, p::PlanarPackFormat::Q4_K_N16, ni, no);
            }
            ~ScopedN16Reg() {
                if (ptr && bytes > 0) p::metal_planar_pack_unregister_range(ptr, bytes);
            }
        };
        p::Mmq mmq;
        struct MmqN16Case {
            const char* name;
            int ni;
            int no;
            int R;
        };
        const MmqN16Case mmq_cases[] = {
            {"n16_mmq_decode_r16",    6656,  256,  16},
            {"n16_mmq_dq_small_r128", 6656,  256, 128},
            {"n16_mmq_slice_r128",    6656, 5376, 128},
        };
        for (const auto& mc : mmq_cases) {
            QuantMatrixQ4kN16 w;
            w.init(mc.ni, mc.no, 256, rng);
            ScopedN16Reg reg(w.d_n16->ptr, w.n16.size(), mc.ni, mc.no);
            auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(mc.R) * size_t(mc.ni), rng, -0.20f, 0.20f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            Buffer d_y(size_t(mc.R) * size_t(mc.no) * sizeof(float));
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(mc.R) * size_t(mc.no) * sizeof(float), s));
            mmq.mul(w.d_n16->ptr, kQ4kType, mc.no, mc.ni, 0, 1, d_xh.ptr,
                    nullptr, nullptr, mc.R, mc.R, d_y.as<float>(), mc.no, s);
            ck(g::stream_synchronize(s));
            auto ref = w.base.ref_gemm_f64(h_x_ref, mc.R, 1.0f);
            auto got = d_y.read<float>(ref.size());
            check_result(mc.name, compute_stats(got.data(), ref.data(), ref.size()));
        }

        // (d) Mmq::mul under Metal ICB capture with total=96 (64+32) and total=130 (64+64+2, non-multiple of 64)
        //     on BOTH small-nr (256) and large-nr (>64 MiB kDqMax, 5376) registered TileQ4K_N16 tensors.
        //     Also verify dq_to_half_cached_leased on a valid registered TileQ4K_N16 matrix.
        {
            const std::pair<int, int> cap_shapes[] = {{6656, 256}, {6656, 5376}};
            const int cap_rows[] = {96, 130};
            for (const auto& [ni, no] : cap_shapes) {
                QuantMatrixQ4kN16 w;
                w.init(ni, no, 256, rng);
                ScopedN16Reg reg(w.d_n16->ptr, w.n16.size(), ni, no);
                if (!p::metal_planar_q4k_n16_registry_active()) {
                    std::printf("FAIL n16_reg_active expected true for (%d, %d)\n", ni, no);
                    ++bad;
                }

                // Verify dq_to_half_cached_leased on small-nr matrix (fits in kDqMax)
                if (no == 256) {
                    md::DqStoreLease lease;
                    const void* dq_ptr = md::dq_to_half_cached_leased(w.d_n16->ptr, kQ4kType, no, ni, s, lease);
                    if (!dq_ptr) {
                        std::printf("FAIL n16_dq_to_half_cached returned nullptr\n");
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        const size_t n_el = size_t(no) * size_t(ni);
                        std::vector<uint16_t> h_dq(n_el);
                        ck(g::memcpy_sync(h_dq.data(), dq_ptr, n_el * sizeof(uint16_t), g::kDeviceToHost));
                        auto got_dq = f16_to_f32_vec(h_dq);
                        std::vector<double> ref_dq(n_el);
                        for (int r = 0; r < no; ++r) {
                            const float* src_row = w.base.deq_unique.data() + size_t(r) * size_t(ni);
                            for (int k = 0; k < ni; ++k) {
                                ref_dq[size_t(r) * size_t(ni) + size_t(k)] = double(src_row[k]);
                            }
                        }
                        check_result("n16_dq_to_half_cached_256x6656",
                                     compute_stats(got_dq.data(), ref_dq.data(), n_el));
                    }
                    lease.reset();
                }

                for (int R : cap_rows) {
                    auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(R) * size_t(ni), rng, -0.20f, 0.20f));
                    auto h_x_ref = f16_to_f32_vec(h_x_f16);
                    Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
                    d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
                    Buffer d_y(size_t(R) * size_t(no) * sizeof(float));
                    ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(float), s));
                    ck(g::stream_synchronize(s));

                    ck(g::begin_capture(s));
                    mmq.mul(w.d_n16->ptr, kQ4kType, no, ni, 0, 1, d_xh.ptr,
                            nullptr, nullptr, R, R, d_y.as<float>(), no, s);
                    g::Graph gr{};
                    ck(g::end_capture(s, &gr));
                    g::GraphExec ex{};
                    ck(g::graph_instantiate(&ex, gr));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    g::graph_exec_destroy(ex);
                    g::graph_destroy(gr);

                    auto ref = w.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    auto got = d_y.read<float>(ref.size());
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "n16_mmq_capture_%dx%d_r%d", no, ni, R);
                    check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()));
                }
            }
            if (p::metal_planar_q4k_n16_registry_active()) {
                std::printf("FAIL n16_reg_active expected false after ScopedN16Reg teardown\n");
                ++bad;
            }
        }

        // 7B-6. Track C: Registered TileQ4K_N16 LM head dispatch via metal_dense_a10_mul_f16_head(12, ...)
        //       across rows in {1, 2, 4, 8, 15, 16, 24, 32, 64} vs CPU FP64 reference.
        {
            constexpr int head_ni = 6656;
            constexpr int head_no = 1024;
            QuantMatrixQ4kN16 w_head;
            w_head.init(head_ni, head_no, 1024, rng);
            ScopedN16Reg reg_head(w_head.d_n16->ptr, w_head.n16.size(), head_ni, head_no);

            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(head_ni), rng, -0.05f, 0.05f));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            Buffer d_y(64u * size_t(head_no) * sizeof(float));

            const int head_rows[] = {1, 2, 4, 8, 15, 16, 24, 32, 64};
            for (int R : head_rows) {
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(head_no) * sizeof(float), s));
                if (!p::metal_dense_a10_mul_f16_head(
                        kQ4kType, w_head.d_n16->ptr, d_xh.ptr, d_y.as<float>(), head_ni, head_no, R, s)) {
                    std::printf("FAIL n16_head_dispatch R=%d returned false\n", R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto ref = w_head.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto got = d_y.read<float>(ref.size());
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "n16_mul_f16_head_%dx%d_r%d", head_no, head_ni, R);
                check_result(lbl, compute_stats(got.data(), ref.data(), ref.size()),
                             /*max_abs_tol=*/2e-3, /*rel_l2_tol=*/2e-3, /*cos_tol=*/0.999999);
            }

            // Bounds/shape mismatch guards must return false cleanly without aborting
            if (p::metal_dense_a10_mul_f16_head(
                    kQ4kType, w_head.d_n16->ptr, d_xh.ptr, d_y.as<float>(), head_ni, head_no, 65, s)) {
                std::printf("FAIL n16_mul_f16_head rows=65 must return false\n");
                ++bad;
            }
            if (p::metal_dense_a10_mul_f16_head(
                    kQ4kType, w_head.d_n16->ptr, d_xh.ptr, d_y.as<float>(), head_ni, head_no - 16, 8, s)) {
                std::printf("FAIL n16_mul_f16_head mismatched n_out must return false\n");
                ++bad;
            }
        }
        if (p::metal_planar_q4k_n16_registry_active()) {
            std::printf("FAIL n16_reg_active expected false after 7B-6 ScopedN16Reg teardown\n");
            ++bad;
        }
    }

    std::printf("Section 7B (TileQ4K_N16 L1 parity: all 11 kernels + auto-selectors + Mmq prefill): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 7C: Wave 4 TileQ4K_N16 Production Kernels (All 12 Kernels: L1 Parity,
//             Tail-Row OOB Canary, Metal ICB Capture + 3x Mutated Replay, Auto-Route)
// ============================================================================

int test_q4k_n16_w4_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct ScopedW4Reset {
        ~ScopedW4Reset() { p::metal_muse_q4k_w4_set_override(-1); }
    } w4_guard;

    // Confirm W4 layout probe stayed unprobed prior to opt-in (under OFF & FORCE_M3=1)
    p::metal_muse_q4k_w4_set_override(0);
    if (p::metal_muse_q4k_w4_enabled() ||
        (!std::getenv("STRATA_METAL_MUSE_Q4K_W4") && md::dense_a10_q4k_n16_w4_pipelines_probed())) {
        std::printf("FAIL Section 7C: override=0 must disable & not probe metal_muse_q4k_w4\n");
        return 1;
    }
    md::set_metal_force_m3_override_for_test(1);
    p::metal_muse_q4k_w4_set_override(1);
    if (p::metal_muse_q4k_w4_enabled() ||
        (!std::getenv("STRATA_METAL_MUSE_Q4K_W4") && md::dense_a10_q4k_n16_w4_pipelines_probed())) {
        std::printf("FAIL Section 7C: FORCE_M3=1 must disable & not probe metal_muse_q4k_w4\n");
        md::set_metal_force_m3_override_for_test(-1);
        return 1;
    }
    md::set_metal_force_m3_override_for_test(-1);

    p::metal_muse_q4k_w4_set_override(1);
    if (!p::metal_muse_q4k_w4_enabled() || !md::dense_a10_q4k_n16_w4_pipelines_probed()) {
        std::printf("FAIL Section 7C: metal_muse_q4k_w4_enabled() / TM={16,32} layout probe failed on Apple10\n");
        return 1;
    }

    struct KidSpec {
        int kid;
        const char* name;
        int cap_rows;  // representative row count for ICB capture
    };
    const KidSpec gemm_kids[] = {
        { 8, "rw_16x16_k64_k2",       16},
        { 9, "rw_16x16_k64_k4f",      16},
        {10, "rw_16x16_k64_k6f",      16},
        {11, "rw_16x16_k64_k8f",      12},
        {12, "rw_32x16_k64_k2",       24},
        {13, "rw_32x16_k64_k4f",      24},
        {14, "rw_32x16_k64_k6f",      24},
        {15, "rw_16x16_k64_k8_magic", 12},
    };
    const KidSpec gu_kids[] = {
        {4, "gu_16x16_k64_kh2",      16},
        {5, "gu_32x16_k64_kh3",      24},
        {6, "gu_16x16_k64_kh4_fast",  8},
        {7, "gu_32x16_k64_kh2",      32},
    };
    constexpr float kTestScale = 1.0f / 0.37f;

    // 7C-1. Full L1 parity for all 8 GEMM + 4 GU W4 production kernels
    {
        struct W4Case {
            const char* name;
            int ni;
            int count;
            int nos[4];
            int max_unique;
        };
        const W4Case cases[] = {
            {"w4_sb1_256x48",      256, 1, {  48,    0,   0,   0},   48},
            {"w4_quad_sb2_512",    512, 4, {  64,   48,  32,  16},   64},
            {"w4_muse_wo_4096",   4096, 1, {6656,    0,   0,   0}, 1021},
            {"w4_muse_qkvg_6656", 6656, 4, {4096, 4096, 256, 256}, 1021},
            {"w4_muse_dn_19968", 19968, 1, {6656,    0,   0,   0}, 1021},
        };
        const int test_r[] = {2, 4, 8, 16, 17, 19, 24, 31, 32, 33};

        for (const auto& tc : cases) {
            QuantMatrixQ4kN16 w[4];
            std::unique_ptr<Buffer> d_y[4];
            const void* ws[4]{};
            float* ys[4]{};
            for (int j = 0; j < tc.count; ++j) {
                w[j].init(tc.ni, tc.nos[j], tc.max_unique, rng);
                d_y[j] = std::make_unique<Buffer>(64u * size_t(tc.nos[j]) * sizeof(float));
                ws[j] = w[j].d_n16->ptr;
                ys[j] = d_y[j]->as<float>();
            }
            const float x_lim = (tc.ni >= 16384) ? 0.18f : 0.25f;
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(tc.ni), rng, -x_lim, x_lim));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

            for (int R : test_r) {
                const float scales[2] = {1.0f, kTestScale};
                const int n_sc = (R == 4 || R == 19 || R == 32) ? 2 : 1;
                for (int si = 0; si < n_sc; ++si) {
                    const float sc = scales[si];
                    std::vector<std::vector<double>> refs(tc.count);
                    for (int j = 0; j < tc.count; ++j) refs[j] = w[j].base.ref_gemm_f64(h_x_ref, R, sc);
                    for (const auto& ki : gemm_kids) {
                        for (int j = 0; j < tc.count; ++j) {
                            ck(g::memset_async(d_y[j]->ptr, 0xFF, size_t(R) * size_t(tc.nos[j]) * sizeof(float), s));
                        }
                        if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                                ws, d_xh.ptr, ys, tc.nos, tc.count, tc.ni, R, sc, ki.kid, s)) {
                            std::printf("FAIL 7C-1 launch %s %s R=%d\n", ki.name, tc.name, R);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        for (int j = 0; j < tc.count; ++j) {
                            auto got = d_y[j]->read<float>(refs[j].size());
                            auto st = compute_stats(got.data(), refs[j].data(), refs[j].size());
                            if (st.nonfin != 0 || st.rel_l2 > 1e-3 || st.cos_sim < 0.99999) {
                                std::printf("FAIL 7C-1 %s %s[%d] R=%d sc=%.2f: max=%.4g rel=%.4g cos=%.7f\n",
                                            ki.name, tc.name, j, R, sc, st.max_abs, st.rel_l2, st.cos_sim);
                                ++bad;
                            }
                        }
                    }
                }
            }
        }

        struct GuW4Case { const char* name; int ni; int n_ff; int max_u; float xlim; };
        const GuW4Case gcs[] = {
            {"w4_gu_sb1_256x64",      256,    64,   64, 0.35f},
            {"w4_gu_odd_512x48",      512,    48,   48, 0.30f},
            {"w4_gu_muse_6656x19968",6656, 19968, 1021, 0.11f},
        };
        for (const auto& gc : gcs) {
            QuantMatrixQ4kN16 wg, wu;
            wg.init(gc.ni, gc.n_ff, gc.max_u, rng);
            wu.init(gc.ni, gc.n_ff, gc.max_u, rng);
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(gc.ni), rng, -gc.xlim, gc.xlim));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            Buffer d_out(64u * size_t(gc.n_ff) * sizeof(uint16_t));
            Buffer d_base(64u * size_t(gc.n_ff) * sizeof(uint16_t));

            for (int R : {2, 4, 8, 12, 13, 16, 17, 19, 24, 31, 32, 33, 48}) {
                auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                std::vector<double> ref_swi(size_t(R) * size_t(gc.n_ff));
                for (size_t i = 0; i < ref_swi.size(); ++i) {
                    const double gv = rg[i];
                    const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                    ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                }
                const size_t ob = size_t(R) * size_t(gc.n_ff) * sizeof(uint16_t);
                const int base_gid = (R <= 16) ? 2 : 3;
                ck(g::memset_async(d_base.ptr, 0xFF, ob, s));
                if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_base.ptr, gc.ni, gc.n_ff, R, base_gid, s)) {
                    std::printf("FAIL 7C-1 base_gu launch %s R=%d\n", gc.name, R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto base_got = f16_to_f32_vec(d_base.read<uint16_t>(ref_swi.size()));
                for (const auto& ki : gu_kids) {
                    ck(g::memset_async(d_out.ptr, 0xFF, ob, s));
                    if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                            wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, gc.ni, gc.n_ff, R, ki.kid, s)) {
                        std::printf("FAIL 7C-1 launch %s %s R=%d\n", ki.name, gc.name, R);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = f16_to_f32_vec(d_out.read<uint16_t>(ref_swi.size()));
                    auto st = compute_stats(got.data(), ref_swi.data(), ref_swi.size());
                    auto st_b = compute_stats_f32(got.data(), base_got.data(), ref_swi.size());
                    if (st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999 ||
                        st_b.nonfin != 0 || st_b.rel_l2 > 1e-4) {
                        std::printf("FAIL 7C-1 %s %s R=%d: rel=%.4g vs_base=%.4g cos=%.7f\n",
                                    ki.name, gc.name, R, st.rel_l2, st_b.rel_l2, st.cos_sim);
                        ++bad;
                    }
                }
            }
        }
    }

    // 7C-2. Tail-row OOB canary test (rows = {17, 19, 31, 32}) for ALL 12 W4 kernels
    {
        constexpr int ni = 512, no = 96;
        constexpr int kCanaryRows = 8;
        constexpr uint32_t kF32Canary = 0xA5A55A5Au;
        constexpr uint16_t kF16Canary = 0xBEEFu;

        QuantMatrixQ4kN16 wg, wu;
        wg.init(ni, no, no, rng);
        wu.init(ni, no, no, rng);

        auto h_x_f16 = f32_to_f16_vec(rand_f32(40u * size_t(ni), rng, -0.3f, 0.3f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        const int canary_rows[] = {17, 19, 31, 32};
        for (int R : canary_rows) {
            const size_t valid_el = size_t(R) * size_t(no);
            const size_t total_el = size_t(R + kCanaryRows) * size_t(no);
            std::vector<uint32_t> init_f32(total_el, kF32Canary);
            std::vector<uint16_t> init_f16(total_el, kF16Canary);
            Buffer d_y(total_el * sizeof(uint32_t));
            Buffer d_out(total_el * sizeof(uint16_t));

            const auto ref_g = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ref_u = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            std::vector<double> ref_swi(valid_el);
            for (size_t i = 0; i < valid_el; ++i) {
                const double gv = ref_g[i];
                const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                ref_swi[i] = std::clamp(sig * ref_u[i], -65504.0, 65504.0);
            }

            const void* ws[1] = {wg.d_n16->ptr};
            float* ys[1] = {d_y.as<float>()};
            const int nos[1] = {no};
            for (const auto& ki : gemm_kids) {
                d_y.put(init_f32.data(), total_el * sizeof(uint32_t));
                if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                        ws, d_xh.ptr, ys, nos, 1, ni, R, 1.0f, ki.kid, s)) {
                    std::printf("FAIL 7C-2 canary launch %s R=%d\n", ki.name, R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto raw_u32 = d_y.read<uint32_t>(total_el);
                size_t clobbered = 0;
                for (size_t i = valid_el; i < total_el; ++i) {
                    if (raw_u32[i] != kF32Canary) ++clobbered;
                }
                std::vector<float> got_f(valid_el);
                std::memcpy(got_f.data(), raw_u32.data(), valid_el * sizeof(float));
                auto st = compute_stats(got_f.data(), ref_g.data(), valid_el);
                if (clobbered != 0 || st.nonfin != 0 || st.rel_l2 > 1e-3) {
                    std::printf("FAIL 7C-2 OOB canary %s R=%d: clobbered=%zu rel=%.4g\n",
                                ki.name, R, clobbered, st.rel_l2);
                    ++bad;
                }
            }
            for (const auto& ki : gu_kids) {
                d_out.put(init_f16.data(), total_el * sizeof(uint16_t));
                if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, R, ki.kid, s)) {
                    std::printf("FAIL 7C-2 canary launch %s R=%d\n", ki.name, R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto raw_u16 = d_out.read<uint16_t>(total_el);
                size_t clobbered = 0;
                for (size_t i = valid_el; i < total_el; ++i) {
                    if (raw_u16[i] != kF16Canary) ++clobbered;
                }
                std::vector<uint16_t> valid_u16(raw_u16.begin(), raw_u16.begin() + valid_el);
                auto got = f16_to_f32_vec(valid_u16);
                auto st = compute_stats(got.data(), ref_swi.data(), valid_el);
                if (clobbered != 0 || st.nonfin != 0 || st.rel_l2 > 2e-3) {
                    std::printf("FAIL 7C-2 OOB canary %s R=%d: clobbered=%zu rel=%.4g\n",
                                ki.name, R, clobbered, st.rel_l2);
                    ++bad;
                }
            }
        }
    }

    // 7C-3. Metal ICB capture & 3x mutated-input replay for ALL 12 W4 kernels
    {
        constexpr int ni = 1024, no = 128;
        QuantMatrixQ4kN16 wg, wu;
        wg.init(ni, no, no, rng);
        wu.init(ni, no, no, rng);

        Buffer d_xh(48u * size_t(ni) * sizeof(uint16_t));
        Buffer d_y(48u * size_t(no) * sizeof(float));
        Buffer d_out(48u * size_t(no) * sizeof(uint16_t));
        const void* ws[1] = {wg.d_n16->ptr};
        float* ys[1] = {d_y.as<float>()};
        const int nos[1] = {no};

        for (const auto& ki : gemm_kids) {
            const int R = ki.cap_rows;
            ck(g::begin_capture(s));
            const bool ok = md::dense_a10_q4k_n16_mul_many_f16_explicit(
                ws, d_xh.ptr, ys, nos, 1, ni, R, kTestScale, ki.kid, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!ok) {
                if (gr) g::graph_destroy(gr);
                std::printf("FAIL 7C-3 capture %s R=%d\n", ki.name, R);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(R) * size_t(ni), rng, -0.35f, 0.35f));
                auto h_x_ref = f16_to_f32_vec(h_x_f16);
                d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(float), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto ref = wg.base.ref_gemm_f64(h_x_ref, R, kTestScale);
                auto got = d_y.read<float>(ref.size());
                auto st = compute_stats(got.data(), ref.data(), ref.size());
                if (st.nonfin != 0 || st.rel_l2 > 1e-3 || st.cos_sim < 0.99999) {
                    std::printf("FAIL 7C-3 ICB replay %s R=%d rep=%d: rel=%.4g cos=%.7f\n",
                                ki.name, R, rep, st.rel_l2, st.cos_sim);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }

        for (const auto& ki : gu_kids) {
            const int alt_r = (ki.kid == 5 || ki.kid == 7) ? 19 : 13;
            std::vector<int> cap_rs = {ki.cap_rows, alt_r};
            if (ki.kid == 7) cap_rs.push_back(48);  // m_tiles=2 (tg.z > 0) ICB capture + replay
            for (int R : cap_rs) {
                ck(g::begin_capture(s));
                const bool ok = md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                    wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, R, ki.kid, s);
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!ok) {
                    if (gr) g::graph_destroy(gr);
                    std::printf("FAIL 7C-3 capture %s R=%d\n", ki.name, R);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(R) * size_t(ni), rng, -0.25f, 0.25f));
                    auto h_x_ref = f16_to_f32_vec(h_x_f16);
                    d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
                    ck(g::memset_async(d_out.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(uint16_t), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    std::vector<double> ref_swi(size_t(R) * size_t(no));
                    for (size_t i = 0; i < ref_swi.size(); ++i) {
                        const double gv = rg[i];
                        const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                        ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                    }
                    auto got = f16_to_f32_vec(d_out.read<uint16_t>(ref_swi.size()));
                    auto st = compute_stats(got.data(), ref_swi.data(), ref_swi.size());
                    if (st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999) {
                        std::printf("FAIL 7C-3 ICB replay %s R=%d rep=%d: rel=%.4g cos=%.7f\n",
                                    ki.name, R, rep, st.rel_l2, st.cos_sim);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }

    // 7C-4. Production auto-router coverage with STRATA_METAL_MUSE_Q4K_W4=1 across all routing branches
    //       (Pro 20c !is_ultra up to R=64 with Proposal 2 routing; Ultra 64c is_ultra with GU R=33..64 -> kid=7
    //       and GEMM / R<=32 unchanged), plus multi-m_tile (tg.z > 0) OOB canary checks for kid=12
    //       (rw_32x16_k64_k2) and gu kid in {5, 7} at R={48, 49, 64}.
    {
        struct ScopedAutoTopoReset {
            ~ScopedAutoTopoReset() { md::set_hw_topo_override_for_test(nullptr); }
        } auto_topo_guard;

        md::MetalHwTopo pro_64g = md::hw_topo();
        pro_64g.is_apple10 = true;
        pro_64g.is_apple11 = false;
        pro_64g.gpu_gen = 17;
        pro_64g.gpu_cores = 20;
        pro_64g.host_ram_bytes = uint64_t(64) << 30;
        md::MetalHwTopo ultra_256g = pro_64g;
        ultra_256g.gpu_cores = 64;
        ultra_256g.host_ram_bytes = uint64_t(256) << 30;

        const int route_r[] = {1, 8, 12, 13, 16, 17, 24, 32, 48, 64};
        struct AutoShape { const char* name; int ni; int no; int max_u; };
        const AutoShape shapes[] = {
            {"auto_wo_4096x6656",    4096,  6656, 512},
            {"auto_qkv_6656x4096",   6656,  4096, 512},
            {"auto_down_19968x6656",19968,  6656, 512},
            {"auto_head_256x65536",   256, 65536, 512},
        };
        for (const auto& sh : shapes) {
            QuantMatrixQ4kN16 w;
            w.init(sh.ni, sh.no, sh.max_u, rng);
            const float xlim = (sh.ni >= 16384) ? 0.15f : 0.25f;
            auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(sh.ni), rng, -xlim, xlim));
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
            Buffer d_y(64u * size_t(sh.no) * sizeof(float));
            for (const md::MetalHwTopo* tp : {&pro_64g, &ultra_256g}) {
                md::set_hw_topo_override_for_test(tp);
                for (int R : route_r) {
                    ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(sh.no) * sizeof(float), s));
                    if (!p::metal_dense_a10_q4k_n16_mul_f16(
                            w.d_n16->ptr, d_xh.ptr, d_y.as<float>(), sh.ni, sh.no, R, 1.0f, s)) {
                        std::printf("FAIL 7C-4 auto launch %s (%dc) R=%d\n", sh.name, tp->gpu_cores, R);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto ref = w.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    auto got = d_y.read<float>(ref.size());
                    auto st = compute_stats(got.data(), ref.data(), ref.size());
                    if (st.nonfin != 0 || st.rel_l2 > 1e-3 || st.cos_sim < 0.99999) {
                        std::printf("FAIL 7C-4 %s (%dc) R=%d: rel=%.4g cos=%.7f\n",
                                    sh.name, tp->gpu_cores, R, st.rel_l2, st.cos_sim);
                        ++bad;
                    }
                }
            }
        }
        // Auto-router fused GU SwiGLU across R={1, 8, 12, 13, 16, 17, 24, 32, 48, 64} on both Pro & Ultra
        QuantMatrixQ4kN16 wg, wu;
        wg.init(6656, 1024, 512, rng);
        wu.init(6656, 1024, 512, rng);
        auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * 6656u, rng, -0.15f, 0.15f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));
        Buffer d_out(64u * 1024u * sizeof(uint16_t));
        for (const md::MetalHwTopo* tp : {&pro_64g, &ultra_256g}) {
            md::set_hw_topo_override_for_test(tp);
            for (int R : {1, 8, 12, 13, 16, 17, 24, 32, 48, 64}) {
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(R) * 1024u * sizeof(uint16_t), s));
                if (!p::metal_dense_a10_q4k_n16_gu_swiglu_f16(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, 6656, 1024, R, s)) {
                    std::printf("FAIL 7C-4 auto gu launch (%dc) R=%d\n", tp->gpu_cores, R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                std::vector<double> ref_swi(size_t(R) * 1024u);
                for (size_t i = 0; i < ref_swi.size(); ++i) {
                    const double gv = rg[i];
                    const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                    ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                }
                auto got = f16_to_f32_vec(d_out.read<uint16_t>(ref_swi.size()));
                auto st = compute_stats(got.data(), ref_swi.data(), ref_swi.size());
                if (st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999) {
                    std::printf("FAIL 7C-4 auto gu (%dc) R=%d: rel=%.4g cos=%.7f\n",
                                tp->gpu_cores, R, st.rel_l2, st.cos_sim);
                    ++bad;
                }
            }
        }
        md::set_hw_topo_override_for_test(nullptr);

        // Multi-m_tile (tg.z > 0) OOB canary checks for kid=12 (rw_32x16_k64_k2) and gu kid in {5, 7}
        // (gu_32x16_k64_kh3, gu_32x16_k64_kh2) at R={48, 49, 64} with 4 guard rows past R.
        constexpr int kGuardRows = 4;
        constexpr float kF32Canary = -12345.25f;
        constexpr uint16_t kF16Canary = 0x5A5Au;
        {
            const int ni = 6656, no = 1024;
            Buffer d_y_can(size_t(64 + kGuardRows) * size_t(no) * sizeof(float));
            Buffer d_gu_can(size_t(64 + kGuardRows) * size_t(no) * sizeof(uint16_t));
            std::vector<float> f32_fill(size_t(64 + kGuardRows) * size_t(no), kF32Canary);
            std::vector<uint16_t> f16_fill(size_t(64 + kGuardRows) * size_t(no), kF16Canary);
            for (int R : {48, 49, 64}) {
                const size_t active_el = size_t(R) * size_t(no);
                const size_t total_el = size_t(R + kGuardRows) * size_t(no);

                d_y_can.put(f32_fill.data(), total_el * sizeof(float));
                const void* ws[1] = {wg.d_n16->ptr};
                float* ys[1] = {d_y_can.as<float>()};
                const int nos[1] = {no};
                if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                        ws, d_xh.ptr, ys, nos, 1, ni, R, 1.0f, /*kernel_id=*/12, s)) {
                    std::printf("FAIL 7C-4 canary launch kid=12 R=%d\n", R);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto got_all = d_y_can.read<float>(total_el);
                    auto ref = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                    auto st = compute_stats(got_all.data(), ref.data(), active_el);
                    int oob = 0;
                    for (size_t i = active_el; i < total_el; ++i) {
                        if (got_all[i] != kF32Canary) ++oob;
                    }
                    if (st.nonfin != 0 || st.rel_l2 > 1e-3 || st.cos_sim < 0.99999 || oob != 0) {
                        std::printf("FAIL 7C-4 canary kid=12 R=%d: rel=%.4g cos=%.7f oob=%d\n",
                                    R, st.rel_l2, st.cos_sim, oob);
                        ++bad;
                    }
                }

                for (int gu_kid : {5, 7}) {
                    d_gu_can.put(f16_fill.data(), total_el * sizeof(uint16_t));
                    if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                            wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_gu_can.ptr, ni, no, R, gu_kid, s)) {
                        std::printf("FAIL 7C-4 canary launch gu kid=%d R=%d\n", gu_kid, R);
                        ++bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        auto raw_all = d_gu_can.read<uint16_t>(total_el);
                        int oob = 0;
                        for (size_t i = active_el; i < total_el; ++i) {
                            if (raw_all[i] != kF16Canary) ++oob;
                        }
                        std::vector<uint16_t> raw_act(raw_all.begin(), raw_all.begin() + ptrdiff_t(active_el));
                        auto got = f16_to_f32_vec(raw_act);
                        auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                        auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                        std::vector<double> ref_swi(active_el);
                        for (size_t i = 0; i < active_el; ++i) {
                            const double gv = rg[i];
                            const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                            ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                        }
                        auto st = compute_stats(got.data(), ref_swi.data(), active_el);
                        if (st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999 || oob != 0) {
                            std::printf("FAIL 7C-4 canary gu kid=%d R=%d: rel=%.4g cos=%.7f oob=%d\n",
                                        gu_kid, R, st.rel_l2, st.cos_sim, oob);
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // 7C-5. Outlier (|x|=1000) + odd-dimension (no=48 tail) + multi-m_tile parity & OOB canary tests for
    //       Proposal 2 W4 kernels: kid=15 (rw_16x16_k64_k8_magic), gu kid=6 (gu_16x16_k64_kh4_fast),
    //       and gu kid=7 (gu_32x16_k64_kh2).
    {
        auto make_outlier_f16 = [&](int rows, int ni) {
            std::uniform_real_distribution<float> tiny(-1e-3f, 1e-3f);
            std::vector<float> x(size_t(rows) * size_t(ni));
            for (size_t i = 0; i < x.size(); ++i) x[i] = tiny(rng);
            for (int r = 0; r < rows; ++r) {
                const size_t base = size_t(r) * size_t(ni);
                x[base + size_t((r * 37 + 3) % ni)] = (r & 1) ? -1000.0f : 1000.0f;
                x[base + size_t((r * 131 + 17) % ni)] = (r & 2) ? 1000.0f : -1000.0f;
            }
            return f32_to_f16_vec(x);
        };

        constexpr int kOutGuardRows = 4;
        constexpr uint32_t kOutF32Canary = 0xA5A55A5Au;
        constexpr uint16_t kOutF16Canary = 0xBEEFu;
        constexpr float kOutScale = -0.375f;
        struct OutCase { const char* name; int ni; int no; int max_u; };
        const OutCase out_cases[] = {
            {"outlier_odd_512x48",    512,   48,  48},
            {"outlier_muse_6656x256", 6656, 256, 256},
        };
        const int out_rs[] = {8, 12, 16, 24, 32, 48};

        for (const auto& oc : out_cases) {
            QuantMatrixQ4kN16 wg, wu;
            wg.init(oc.ni, oc.no, oc.max_u, rng);
            wu.init(oc.ni, oc.no, oc.max_u, rng);
            auto h_x_f16 = make_outlier_f16(48, oc.ni);
            auto h_x_ref = f16_to_f32_vec(h_x_f16);
            Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
            d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

            const size_t max_el = size_t(48 + kOutGuardRows) * size_t(oc.no);
            std::vector<uint32_t> f32_pat(max_el, kOutF32Canary);
            std::vector<uint16_t> f16_pat(max_el, kOutF16Canary);
            Buffer d_y(max_el * sizeof(uint32_t));
            Buffer d_y_base(max_el * sizeof(uint32_t));
            Buffer d_gu(max_el * sizeof(uint16_t));
            Buffer d_gu_base(max_el * sizeof(uint16_t));

            const void* ws[1] = {wg.d_n16->ptr};
            float* ys[1] = {d_y.as<float>()};
            float* ys_base[1] = {d_y_base.as<float>()};
            const int nos[1] = {oc.no};

            for (int R : out_rs) {
                const size_t active_el = size_t(R) * size_t(oc.no);
                const size_t total_el = size_t(R + kOutGuardRows) * size_t(oc.no);

                // (a) kid=15 (rw_16x16_k64_k8_magic) vs FP64 ref & kid=11 (k8f U8) under |x|=1000 + scale=-0.375
                d_y.put(f32_pat.data(), total_el * sizeof(uint32_t));
                d_y_base.put(f32_pat.data(), total_el * sizeof(uint32_t));
                if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                        ws, d_xh.ptr, ys, nos, 1, oc.ni, R, kOutScale, /*kernel_id=*/15, s) ||
                    !md::dense_a10_q4k_n16_mul_many_f16_explicit(
                        ws, d_xh.ptr, ys_base, nos, 1, oc.ni, R, kOutScale, /*kernel_id=*/11, s)) {
                    std::printf("FAIL 7C-5 launch kid=15 %s R=%d\n", oc.name, R);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto raw_u32 = d_y.read<uint32_t>(total_el);
                    int oob = 0;
                    for (size_t i = active_el; i < total_el; ++i) {
                        if (raw_u32[i] != kOutF32Canary) ++oob;
                    }
                    std::vector<float> got(active_el);
                    std::memcpy(got.data(), raw_u32.data(), active_el * sizeof(float));
                    auto got_base = d_y_base.read<float>(active_el);
                    auto ref = wg.base.ref_gemm_f64(h_x_ref, R, kOutScale);
                    auto st_ref = compute_stats(got.data(), ref.data(), active_el);
                    auto st_b = compute_stats_f32(got.data(), got_base.data(), active_el);
                    if (oob != 0 || st_ref.nonfin != 0 || st_ref.rel_l2 > 1e-3 || st_ref.cos_sim < 0.99999 ||
                        st_b.nonfin != 0 || st_b.rel_l2 > 1e-4 || st_b.cos_sim < 0.999999) {
                        std::printf("FAIL 7C-5 kid=15 %s R=%d: rel=%.4g vs_k8f=%.4g cos=%.7f nonfin=%d oob=%d\n",
                                    oc.name, R, st_ref.rel_l2, st_b.rel_l2, st_b.cos_sim, st_ref.nonfin, oob);
                        ++bad;
                    }
                }

                // (b) gu kid=6 (gu_16x16_k64_kh4_fast) & gu kid=7 (gu_32x16_k64_kh2) vs FP64 ref & baseline GU
                const int base_gid = (R <= 16) ? 2 : 3;
                d_gu_base.put(f16_pat.data(), total_el * sizeof(uint16_t));
                if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                        wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_gu_base.ptr, oc.ni, oc.no, R, base_gid, s)) {
                    std::printf("FAIL 7C-5 base gu launch %s R=%d\n", oc.name, R);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto base_gu = f16_to_f32_vec(d_gu_base.read<uint16_t>(active_el));
                auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
                std::vector<double> ref_swi(active_el);
                for (size_t i = 0; i < active_el; ++i) {
                    const double gv = rg[i];
                    const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                    ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                }
                for (int gu_kid : {6, 7}) {
                    d_gu.put(f16_pat.data(), total_el * sizeof(uint16_t));
                    if (!md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                            wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_gu.ptr, oc.ni, oc.no, R, gu_kid, s)) {
                        std::printf("FAIL 7C-5 launch gu kid=%d %s R=%d\n", gu_kid, oc.name, R);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto raw_u16 = d_gu.read<uint16_t>(total_el);
                    int oob = 0;
                    for (size_t i = active_el; i < total_el; ++i) {
                        if (raw_u16[i] != kOutF16Canary) ++oob;
                    }
                    std::vector<uint16_t> act_u16(raw_u16.begin(), raw_u16.begin() + ptrdiff_t(active_el));
                    auto got = f16_to_f32_vec(act_u16);
                    auto st_ref = compute_stats(got.data(), ref_swi.data(), active_el);
                    auto st_b = compute_stats_f32(got.data(), base_gu.data(), active_el);
                    if (oob != 0 || st_ref.nonfin != 0 || st_ref.rel_l2 > 2e-3 || st_ref.cos_sim < 0.99999 ||
                        st_b.nonfin != 0 || st_b.rel_l2 > 1e-4 || st_b.cos_sim < 0.999999) {
                        std::printf("FAIL 7C-5 gu kid=%d %s R=%d: rel=%.4g vs_base=%.4g cos=%.7f nonfin=%d oob=%d\n",
                                    gu_kid, oc.name, R, st_ref.rel_l2, st_b.rel_l2, st_b.cos_sim, st_ref.nonfin, oob);
                        ++bad;
                    }
                }
            }
        }
    }

    // 7C-6. Live Apple10 Ultra R={33, 48, 64} GU+SwiGLU dispatch parity:
    //       verifies metal_dense_a10_q4k_n16_gu_swiglu_f16 (w4_candidate + picker) actually reaches
    //       kid=7 (bit-identical to explicit kid=7, matching FP64 reference, zero OOB canary clobber),
    //       and falls back cleanly to base kid=3 when muse_q4k_w4 override is 0.
    if (md::hw_topo().is_apple10 && p::metal_dense_a10_q4k_n16_pipelines_ready()) {
        struct ScopedUltraGuReset {
            ~ScopedUltraGuReset() {
                md::set_hw_topo_override_for_test(nullptr);
                p::metal_muse_q4k_w4_set_override(-1);
            }
        } ultra_gu_guard;

        md::MetalHwTopo ultra_64c_256g = md::hw_topo();
        ultra_64c_256g.is_apple10 = true;
        ultra_64c_256g.is_apple11 = false;
        ultra_64c_256g.gpu_gen = 17;
        ultra_64c_256g.gpu_cores = 64;
        ultra_64c_256g.host_ram_bytes = uint64_t(256) << 30;
        md::set_hw_topo_override_for_test(&ultra_64c_256g);

        constexpr int ni = 6656, n_ff = 1024;
        constexpr int kGuardRows = 4;
        constexpr uint16_t kF16Canary = 0xBEEFu;
        QuantMatrixQ4kN16 wg, wu;
        wg.init(ni, n_ff, 512, rng);
        wu.init(ni, n_ff, 512, rng);
        auto h_x_f16 = f32_to_f16_vec(rand_f32(64u * size_t(ni), rng, -0.15f, 0.15f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        const size_t max_el = size_t(64 + kGuardRows) * size_t(n_ff);
        std::vector<uint16_t> canary_pat(max_el, kF16Canary);
        Buffer d_out_live(max_el * sizeof(uint16_t));
        Buffer d_out_exp7(64u * size_t(n_ff) * sizeof(uint16_t));
        Buffer d_out_off(max_el * sizeof(uint16_t));
        Buffer d_out_exp3(64u * size_t(n_ff) * sizeof(uint16_t));

        for (int R : {33, 48, 64}) {
            const size_t active_el = size_t(R) * size_t(n_ff);
            const size_t total_el = size_t(R + kGuardRows) * size_t(n_ff);
            auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            std::vector<double> ref_swi(active_el);
            for (size_t i = 0; i < active_el; ++i) {
                const double gv = rg[i];
                const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
            }

            // (a) W4 ON -> live entry must match FP64 reference and be bit-identical to explicit kid=7.
            p::metal_muse_q4k_w4_set_override(1);
            d_out_live.put(canary_pat.data(), total_el * sizeof(uint16_t));
            ck(g::memset_async(d_out_exp7.ptr, 0xFF, active_el * sizeof(uint16_t), s));
            if (!p::metal_dense_a10_q4k_n16_gu_swiglu_f16(
                    wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out_live.ptr, ni, n_ff, R, s) ||
                !md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                    wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out_exp7.ptr, ni, n_ff, R, /*kernel_id=*/7, s)) {
                std::printf("FAIL 7C-6 Ultra w4=1 launch R=%d\n", R);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto raw_live_all = d_out_live.read<uint16_t>(total_el);
                auto raw_exp7 = d_out_exp7.read<uint16_t>(active_el);
                int oob = 0;
                for (size_t i = active_el; i < total_el; ++i) {
                    if (raw_live_all[i] != kF16Canary) ++oob;
                }
                std::vector<uint16_t> raw_live(raw_live_all.begin(), raw_live_all.begin() + ptrdiff_t(active_el));
                const bool bit_exact_kid7 = (raw_live == raw_exp7);
                auto got = f16_to_f32_vec(raw_live);
                auto st = compute_stats(got.data(), ref_swi.data(), active_el);
                if (!bit_exact_kid7 || oob != 0 || st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999) {
                    std::printf("FAIL 7C-6 Ultra w4=1 R=%d: bit_exact_kid7=%d oob=%d nonfin=%d rel=%.4g cos=%.7f\n",
                                R, int(bit_exact_kid7), oob, st.nonfin, st.rel_l2, st.cos_sim);
                    ++bad;
                }
            }

            // (b) W4 OFF -> live entry must fall back cleanly to base kid=3 and match FP64 reference.
            p::metal_muse_q4k_w4_set_override(0);
            d_out_off.put(canary_pat.data(), total_el * sizeof(uint16_t));
            ck(g::memset_async(d_out_exp3.ptr, 0xFF, active_el * sizeof(uint16_t), s));
            if (!p::metal_dense_a10_q4k_n16_gu_swiglu_f16(
                    wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out_off.ptr, ni, n_ff, R, s) ||
                !md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                    wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out_exp3.ptr, ni, n_ff, R, /*kernel_id=*/3, s)) {
                std::printf("FAIL 7C-6 Ultra w4=0 launch R=%d\n", R);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto raw_off_all = d_out_off.read<uint16_t>(total_el);
                auto raw_exp3 = d_out_exp3.read<uint16_t>(active_el);
                int oob = 0;
                for (size_t i = active_el; i < total_el; ++i) {
                    if (raw_off_all[i] != kF16Canary) ++oob;
                }
                std::vector<uint16_t> raw_off(raw_off_all.begin(), raw_off_all.begin() + ptrdiff_t(active_el));
                const bool bit_exact_kid3 = (raw_off == raw_exp3);
                auto got = f16_to_f32_vec(raw_off);
                auto st = compute_stats(got.data(), ref_swi.data(), active_el);
                if (!bit_exact_kid3 || oob != 0 || st.nonfin != 0 || st.rel_l2 > 2e-3 || st.cos_sim < 0.99999) {
                    std::printf("FAIL 7C-6 Ultra w4=0 R=%d: bit_exact_kid3=%d oob=%d nonfin=%d rel=%.4g cos=%.7f\n",
                                R, int(bit_exact_kid3), oob, st.nonfin, st.rel_l2, st.cos_sim);
                    ++bad;
                }
            }
        }
    }

    std::printf("Section 7C (Wave 4 TileQ4K_N16: TM={16,32} layout probe + 12 kernels parity + OOB canary + |x|=1000 outlier + 3x ICB replay + auto-route): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

// ============================================================================
// Section 7D: Apple10 Pro 64G+ Multi-m_tile esg<4> BK=128 Suffix Prefill Parity
//             (R in {64, 65, 96, 97, 119, 237, 384}, 4-way qkvg, wo w/ scale,
//              chained ffn_gu -> ffn_down, OOB canary, det3=1, lazy 6 MiB xh)
// ============================================================================

int test_q4k_n16_esg4_suffix_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct ScopedEsg4Reset {
        ~ScopedEsg4Reset() {
            p::metal_muse_q4k_w4_set_override(-1);
            p::set_muse_planar_q4k_n16_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            md::set_metal_autotune_override_for_test(-1);
            md::set_metal_force_m3_override_for_test(-1);
        }
    } esg4_guard;

    constexpr int kMaxR = 384;
    constexpr int kCanaryRows = 8;
    constexpr uint32_t kF32Canary = 0xA5A55A5Au;
    constexpr uint16_t kF16Canary = 0xBEEFu;
    constexpr double kMinCos = 0.999999;
    constexpr double kMaxRelL2 = 1e-3;
    constexpr float kTestScale = 1.0f / 0.37f;

    md::MetalHwTopo pro_64g = md::hw_topo();
    pro_64g.is_apple10 = true;
    pro_64g.is_apple11 = false;
    pro_64g.gpu_gen = 17;
    pro_64g.gpu_cores = 20;
    pro_64g.host_ram_bytes = uint64_t(64) << 30;

    md::MetalHwTopo ultra_256g = pro_64g;
    ultra_256g.gpu_cores = 64;
    ultra_256g.host_ram_bytes = uint64_t(256) << 30;

    // 7D-0. Verify 0 B suffix scratch after all R <= 64 tests (Sections 7B + 7C), fail-closed on
    //       Ultra / AUTOTUNE=0 / FORCE_M3=1 / W4=0, capture-safe lazy allocation, and exact 6.0 MiB size.
    {
        if (md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: suffix scratch must be 0 B after R<=64 runs, got %zu\n",
                        md::dense_a10_q4k_suffix_scratch_allocated_bytes());
            ++bad;
        }
        constexpr size_t kDummyBytes = 16u * 144u;
        Buffer dummy_reg(kDummyBytes);
        struct ScopedReg {
            const void* ptr = nullptr;
            size_t bytes = 0;
            ScopedReg(const void* p, size_t b) : ptr(p), bytes(b) {
                p::metal_planar_pack_register(p, b, p::PlanarPackFormat::Q4_K_N16, 256, 16);
            }
            ~ScopedReg() {
                if (ptr && bytes) p::metal_planar_pack_unregister_range(ptr, bytes);
            }
        } reg(dummy_reg.ptr, kDummyBytes);

        p::set_muse_planar_q4k_n16_for_test(1);
        p::metal_muse_q4k_w4_set_override(1);
        md::set_metal_autotune_override_for_test(1);
        md::set_metal_force_m3_override_for_test(0);

        md::set_hw_topo_override_for_test(&ultra_256g);
        if (p::metal_dense_a10_q4k_n16_max_rows_now() != 64 ||
            p::metal_dense_a10_xh_buf(6656, 119, /*use_sh_slot=*/false, s) != nullptr ||
            md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: Ultra 256G must not unlock suffix xh_buf\n");
            ++bad;
        }

        md::set_hw_topo_override_for_test(&pro_64g);
        md::set_metal_autotune_override_for_test(0);
        if (p::metal_dense_a10_q4k_n16_max_rows_now() != 64 ||
            p::metal_dense_a10_xh_buf(6656, 119, /*use_sh_slot=*/false, s) != nullptr ||
            md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: AUTOTUNE=0 must not unlock suffix xh_buf\n");
            ++bad;
        }

        md::set_metal_autotune_override_for_test(1);
        p::metal_muse_q4k_w4_set_override(0);
        if (p::metal_dense_a10_q4k_n16_max_rows_now() != 64 ||
            p::metal_dense_a10_xh_buf(6656, 119, /*use_sh_slot=*/false, s) != nullptr ||
            md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: W4=0 must not unlock suffix xh_buf\n");
            ++bad;
        }

        p::metal_muse_q4k_w4_set_override(1);
        if (p::metal_dense_a10_q4k_n16_max_rows_now() != 384) {
            std::printf("FAIL 7D-0: Pro 64G+ must return max_rows_now() == 384\n");
            ++bad;
        }
        // use_sh_slot=true must stay nullptr (ffn_down uses h_ directly, 0 B extra scratch)
        if (p::metal_dense_a10_xh_buf(6656, 119, /*use_sh_slot=*/true, s) != nullptr ||
            md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: use_sh_slot=true for rows>64 must return nullptr & allocate 0 B\n");
            ++bad;
        }
        // Capture-safety: must never allocate inside Metal ICB capture
        ck(g::begin_capture(s));
        void* cap_xh = p::metal_dense_a10_xh_buf(6656, 119, /*use_sh_slot=*/false, s);
        g::Graph cap_gr{};
        ck(g::end_capture(s, &cap_gr));
        if (cap_gr) g::graph_destroy(cap_gr);
        if (cap_xh != nullptr || md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL 7D-0: suffix xh_buf must fail closed to nullptr during capture\n");
            ++bad;
        }
        // First non-capturing rows > 64 call lazily allocates exact 6.0 MiB buffer
        void* live_xh = p::metal_dense_a10_xh_buf(6656, 384, /*use_sh_slot=*/false, s);
        constexpr size_t kWantSuffixBytes = 384ULL * 8192ULL * 2ULL;
        if (live_xh == nullptr || md::dense_a10_q4k_suffix_scratch_allocated_bytes() != kWantSuffixBytes) {
            std::printf("FAIL 7D-0: lazy suffix xh_buf expected %zu B, got ptr=%p bytes=%zu\n",
                        kWantSuffixBytes, live_xh, md::dense_a10_q4k_suffix_scratch_allocated_bytes());
            ++bad;
        }
        // Exceeding 6.0 MiB (ni=19968, R=384) returns nullptr cleanly
        if (p::metal_dense_a10_xh_buf(19968, 384, /*use_sh_slot=*/false, s) != nullptr) {
            std::printf("FAIL 7D-0: suffix xh_buf > 6 MiB must return nullptr\n");
            ++bad;
        }
    }

    p::metal_muse_q4k_w4_set_override(1);
    md::set_metal_autotune_override_for_test(1);
    md::set_metal_force_m3_override_for_test(0);
    md::set_hw_topo_override_for_test(&pro_64g);

    const int suffix_rs[] = {64, 65, 96, 97, 119, 237, 384};

    auto check_f32 = [&](const char* lbl, const std::vector<uint32_t>& raw, size_t active_el,
                         const std::vector<double>& ref) {
        size_t oob = 0;
        for (size_t i = active_el; i < raw.size(); ++i) {
            if (raw[i] != kF32Canary) ++oob;
        }
        std::vector<float> got(active_el);
        std::memcpy(got.data(), raw.data(), active_el * sizeof(float));
        auto st = compute_stats(got.data(), ref.data(), active_el);
        if (oob != 0 || st.nonfin != 0 || st.cos_sim < kMinCos || st.rel_l2 >= kMaxRelL2) {
            std::printf("FAIL 7D %s: cos=%.8f rel_L2=%.5g nonfin=%d oob=%zu\n",
                        lbl, st.cos_sim, st.rel_l2, st.nonfin, oob);
            ++bad;
        }
    };

    auto check_f16 = [&](const char* lbl, const std::vector<uint16_t>& raw, size_t active_el,
                         const std::vector<double>& ref) {
        size_t oob = 0;
        for (size_t i = active_el; i < raw.size(); ++i) {
            if (raw[i] != kF16Canary) ++oob;
        }
        std::vector<uint16_t> act(raw.begin(), raw.begin() + ptrdiff_t(active_el));
        auto got = f16_to_f32_vec(act);
        auto st = compute_stats(got.data(), ref.data(), active_el);
        if (oob != 0 || st.nonfin != 0 || st.cos_sim < kMinCos || st.rel_l2 >= kMaxRelL2) {
            std::printf("FAIL 7D %s: cos=%.8f rel_L2=%.5g nonfin=%d oob=%zu\n",
                        lbl, st.cos_sim, st.rel_l2, st.nonfin, oob);
            ++bad;
        }
    };

    // 7D-1. 4-output mul_many qkvg [4096, 4096, 256, 256] x 6656 across R in {64, 65, 96, 97, 119, 237, 384}
    //       Explicit kid=16 (TM=32), kid=17 (TM=64), and production auto-router + canary + det3=1.
    {
        constexpr int ni = 6656;
        const int nos[4] = {4096, 4096, 256, 256};
        QuantMatrixQ4kN16 w[4];
        std::unique_ptr<Buffer> dy[4];
        std::vector<uint32_t> f32_pat[4];
        const void* ws[4]{};
        float* ys[4]{};
        for (int j = 0; j < 4; ++j) {
            w[j].init(ni, nos[j], 127, rng);
            const size_t cap_el = size_t(kMaxR + kCanaryRows) * size_t(nos[j]);
            dy[j] = std::make_unique<Buffer>(cap_el * sizeof(uint32_t));
            f32_pat[j].assign(cap_el, kF32Canary);
            ws[j] = w[j].d_n16->ptr;
            ys[j] = dy[j]->as<float>();
        }
        auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(kMaxR) * size_t(ni), rng, -0.15f, 0.15f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        for (int R : suffix_rs) {
            std::vector<double> refs[4];
            for (int j = 0; j < 4; ++j) refs[j] = w[j].base.ref_gemm_f64(h_x_ref, R, 1.0f);

            // Modes: 0 = auto, 16 = explicit esg4_32x64_k128, 17 = explicit esg4_64x64_k128
            const int modes[] = {0, 16, 17};
            for (int mode : modes) {
                std::vector<uint32_t> snap0[4];
                const int n_det = (mode == 0 && (R == 64 || R == 96 || R == 119 || R == 237 || R == 384)) ? 3 : 1;
                for (int rep = 0; rep < n_det; ++rep) {
                    for (int j = 0; j < 4; ++j) {
                        const size_t tot_el = size_t(R + kCanaryRows) * size_t(nos[j]);
                        dy[j]->put(f32_pat[j].data(), tot_el * sizeof(uint32_t));
                    }
                    const bool ok = (mode == 0)
                        ? p::metal_dense_a10_q4k_n16_mul_many_f16(ws, d_xh.ptr, ys, nos, 4, ni, R, 1.0f, s)
                        : md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_xh.ptr, ys, nos, 4, ni, R, 1.0f, mode, s);
                    if (!ok) {
                        std::printf("FAIL 7D-1 qkvg launch R=%d mode=%d\n", R, mode);
                        ++bad;
                        break;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < 4; ++j) {
                        const size_t act_el = size_t(R) * size_t(nos[j]);
                        const size_t tot_el = size_t(R + kCanaryRows) * size_t(nos[j]);
                        auto got_raw = dy[j]->read<uint32_t>(tot_el);
                        if (rep == 0) {
                            char lbl[128];
                            std::snprintf(lbl, sizeof(lbl), "qkvg[%d] R=%d mode=%d", j, R, mode);
                            check_f32(lbl, got_raw, act_el, refs[j]);
                            if (n_det > 1) snap0[j] = std::move(got_raw);
                        } else if (got_raw != snap0[j]) {
                            std::printf("FAIL 7D-1 det3 mismatch qkvg[%d] R=%d mode=%d rep=%d\n", j, R, mode, rep);
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // 7D-2. Single-matrix wo (4096 -> 6656) with scale == 1.0f and non-1.0 scale (1/0.37, -0.375)
    //       across R in {64, 65, 96, 97, 119, 237, 384} + canary + det3=1.
    {
        constexpr int ni = 4096, no = 6656;
        QuantMatrixQ4kN16 w_wo;
        w_wo.init(ni, no, 127, rng);
        const size_t cap_el = size_t(kMaxR + kCanaryRows) * size_t(no);
        std::vector<uint32_t> f32_pat(cap_el, kF32Canary);
        Buffer d_y(cap_el * sizeof(uint32_t));
        auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(kMaxR) * size_t(ni), rng, -0.15f, 0.15f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        for (int R : suffix_rs) {
            const float scales[] = {1.0f, kTestScale, -0.375f};
            for (float sc : scales) {
                if (sc < 0.0f && R != 96 && R != 119) continue;
                auto ref = w_wo.base.ref_gemm_f64(h_x_ref, R, sc);
                const size_t act_el = size_t(R) * size_t(no);
                const size_t tot_el = size_t(R + kCanaryRows) * size_t(no);
                std::vector<uint32_t> snap0;
                const int n_det = (sc == kTestScale && (R == 96 || R == 119 || R == 384)) ? 3 : 1;
                for (int rep = 0; rep < n_det; ++rep) {
                    d_y.put(f32_pat.data(), tot_el * sizeof(uint32_t));
                    if (!p::metal_dense_a10_q4k_n16_mul_f16(w_wo.d_n16->ptr, d_xh.ptr, d_y.as<float>(),
                                                            ni, no, R, sc, s)) {
                        std::printf("FAIL 7D-2 wo launch R=%d sc=%.3f\n", R, sc);
                        ++bad;
                        break;
                    }
                    ck(g::stream_synchronize(s));
                    auto got_raw = d_y.read<uint32_t>(tot_el);
                    if (rep == 0) {
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "wo R=%d sc=%.3f", R, sc);
                        check_f32(lbl, got_raw, act_el, ref);
                        if (n_det > 1) snap0 = std::move(got_raw);
                    } else if (got_raw != snap0) {
                        std::printf("FAIL 7D-2 det3 mismatch wo R=%d sc=%.3f rep=%d\n", R, sc, rep);
                        ++bad;
                    }
                }
            }
        }
    }

    // 7D-3. Chained ffn_gu (6656 -> 19968 -> FP16 d_h) -> ffn_down (19968 -> 6656 -> FP32 d_y)
    //       across R in {64, 65, 96, 97, 119, 237, 384} + explicit gu kid={8, 9} + canary + det3=1.
    {
        constexpr int ni = 6656, n_ff = 19968, no = 6656;
        QuantMatrixQ4kN16 wg, wu, wd;
        wg.init(ni, n_ff, 127, rng);
        wu.init(ni, n_ff, 127, rng);
        wd.init(n_ff, no, 127, rng);

        auto h_x_f16 = f32_to_f16_vec(rand_f32(size_t(kMaxR) * size_t(ni), rng, -0.11f, 0.11f));
        auto h_x_ref = f16_to_f32_vec(h_x_f16);
        Buffer d_xh(h_x_f16.size() * sizeof(uint16_t));
        d_xh.put(h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t));

        const size_t h_cap_el = size_t(kMaxR + kCanaryRows) * size_t(n_ff);
        const size_t y_cap_el = size_t(kMaxR + kCanaryRows) * size_t(no);
        std::vector<uint16_t> f16_pat(h_cap_el, kF16Canary);
        std::vector<uint32_t> f32_pat(y_cap_el, kF32Canary);
        Buffer d_h(h_cap_el * sizeof(uint16_t));
        Buffer d_y(y_cap_el * sizeof(uint32_t));

        for (int R : suffix_rs) {
            const auto rg = wg.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            const auto ru = wu.base.ref_gemm_f64(h_x_ref, R, 1.0f);
            const size_t h_act = size_t(R) * size_t(n_ff);
            const size_t h_tot = size_t(R + kCanaryRows) * size_t(n_ff);
            const size_t y_act = size_t(R) * size_t(no);
            const size_t y_tot = size_t(R + kCanaryRows) * size_t(no);

            std::vector<double> ref_swi(h_act);
            for (size_t i = 0; i < h_act; ++i) {
                const double gv = rg[i];
                const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
            }

            // Test explicit gu kid=8 (TM=32), kid=9 (TM=64), and auto-router (0) + chained down
            const int gu_modes[] = {0, 8, 9};
            for (int gmode : gu_modes) {
                const bool do_chain = (gmode == 0);
                const int n_det = (do_chain && (R == 64 || R == 96 || R == 119 || R == 237 || R == 384)) ? 3 : 1;
                std::vector<uint16_t> snap_h0;
                std::vector<uint32_t> snap_y0;
                const float down_sc = (R == 119 || R == 384) ? kTestScale : 1.0f;
                for (int rep = 0; rep < n_det; ++rep) {
                    d_h.put(f16_pat.data(), h_tot * sizeof(uint16_t));
                    const bool ok_gu = (gmode == 0)
                        ? p::metal_dense_a10_q4k_n16_gu_swiglu_f16(
                              wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_h.ptr, ni, n_ff, R, s)
                        : md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                              wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_h.ptr, ni, n_ff, R, gmode, s);
                    if (!ok_gu) {
                        std::printf("FAIL 7D-3 gu launch R=%d gmode=%d\n", R, gmode);
                        ++bad;
                        break;
                    }
                    if (do_chain) {
                        d_y.put(f32_pat.data(), y_tot * sizeof(uint32_t));
                        if (!p::metal_dense_a10_q4k_n16_mul_f16(
                                wd.d_n16->ptr, d_h.ptr, d_y.as<float>(), n_ff, no, R, down_sc, s)) {
                            std::printf("FAIL 7D-3 chained down launch R=%d\n", R);
                            ++bad;
                            break;
                        }
                    }
                    ck(g::stream_synchronize(s));
                    auto got_h = d_h.read<uint16_t>(h_tot);
                    if (rep == 0) {
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "ffn_gu R=%d gmode=%d", R, gmode);
                        check_f16(lbl, got_h, h_act, ref_swi);
                        if (n_det > 1) snap_h0 = got_h;
                    } else if (got_h != snap_h0) {
                        std::printf("FAIL 7D-3 det3 mismatch ffn_gu R=%d rep=%d\n", R, rep);
                        ++bad;
                    }
                    if (do_chain) {
                        auto got_y = d_y.read<uint32_t>(y_tot);
                        if (rep == 0) {
                            std::vector<uint16_t> act_h(got_h.begin(), got_h.begin() + ptrdiff_t(h_act));
                            auto h_as_f32 = f16_to_f32_vec(act_h);
                            auto ref_dn = wd.base.ref_gemm_f64(h_as_f32, R, down_sc);
                            char lbl[128];
                            std::snprintf(lbl, sizeof(lbl), "ffn_down_chained R=%d sc=%.3f", R, down_sc);
                            check_f32(lbl, got_y, y_act, ref_dn);
                            if (n_det > 1) snap_y0 = std::move(got_y);
                        } else if (got_y != snap_y0) {
                            std::printf("FAIL 7D-3 det3 mismatch ffn_down R=%d rep=%d\n", R, rep);
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // 7D-4. Metal ICB capture + 3x mutated-input replay + fail-closed alignment/bounds/tier guards
    {
        constexpr int ni = 512, no = 128;
        QuantMatrixQ4kN16 wg, wu;
        wg.init(ni, no, no, rng);
        wu.init(ni, no, no, rng);
        Buffer d_xh(size_t(128) * size_t(ni) * sizeof(uint16_t));
        Buffer d_y(size_t(128) * size_t(no) * sizeof(float));
        Buffer d_out(size_t(128) * size_t(no) * sizeof(uint16_t));
        const void* ws[1] = {wg.d_n16->ptr};
        float* ys[1] = {d_y.as<float>()};
        const int nos[1] = {no};

        // ICB capture + 3x mutated replay for kid=16 (R=96) and kid=17 (R=119)
        for (const auto& [kid, R] : std::vector<std::pair<int, int>>{{16, 96}, {17, 119}}) {
            ck(g::begin_capture(s));
            const bool ok = md::dense_a10_q4k_n16_mul_many_f16_explicit(
                ws, d_xh.ptr, ys, nos, 1, ni, R, kTestScale, kid, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!ok) {
                if (gr) g::graph_destroy(gr);
                std::printf("FAIL 7D-4 capture gemm kid=%d R=%d\n", kid, R);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                auto hx = f32_to_f16_vec(rand_f32(size_t(R) * size_t(ni), rng, -0.25f, 0.25f));
                auto hxref = f16_to_f32_vec(hx);
                d_xh.put(hx.data(), hx.size() * sizeof(uint16_t));
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(float), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto ref = wg.base.ref_gemm_f64(hxref, R, kTestScale);
                auto got = d_y.read<float>(ref.size());
                auto st = compute_stats(got.data(), ref.data(), ref.size());
                if (st.nonfin != 0 || st.cos_sim < kMinCos || st.rel_l2 >= kMaxRelL2) {
                    std::printf("FAIL 7D-4 ICB gemm kid=%d R=%d rep=%d: cos=%.8f rel=%.5g\n",
                                kid, R, rep, st.cos_sim, st.rel_l2);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }

        // ICB capture + 3x mutated replay for gu kid=8 (R=96) and gu kid=9 (R=119)
        for (const auto& [kid, R] : std::vector<std::pair<int, int>>{{8, 96}, {9, 119}}) {
            ck(g::begin_capture(s));
            const bool ok = md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, R, kid, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            if (!ok) {
                if (gr) g::graph_destroy(gr);
                std::printf("FAIL 7D-4 capture gu kid=%d R=%d\n", kid, R);
                ++bad;
                continue;
            }
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                auto hx = f32_to_f16_vec(rand_f32(size_t(R) * size_t(ni), rng, -0.20f, 0.20f));
                auto hxref = f16_to_f32_vec(hx);
                d_xh.put(hx.data(), hx.size() * sizeof(uint16_t));
                ck(g::memset_async(d_out.ptr, 0xFF, size_t(R) * size_t(no) * sizeof(uint16_t), s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                auto rg = wg.base.ref_gemm_f64(hxref, R, 1.0f);
                auto ru = wu.base.ref_gemm_f64(hxref, R, 1.0f);
                std::vector<double> ref_swi(size_t(R) * size_t(no));
                for (size_t i = 0; i < ref_swi.size(); ++i) {
                    const double gv = rg[i];
                    const double sig = (gv > -80.0) ? (gv / (1.0 + std::exp(-gv))) : 0.0;
                    ref_swi[i] = std::clamp(sig * ru[i], -65504.0, 65504.0);
                }
                auto got = f16_to_f32_vec(d_out.read<uint16_t>(ref_swi.size()));
                auto st = compute_stats(got.data(), ref_swi.data(), ref_swi.size());
                if (st.nonfin != 0 || st.cos_sim < kMinCos || st.rel_l2 >= kMaxRelL2) {
                    std::printf("FAIL 7D-4 ICB gu kid=%d R=%d rep=%d: cos=%.8f rel=%.5g\n",
                                kid, R, rep, st.cos_sim, st.rel_l2);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }

        // Fail-closed shape/alignment/tier guards
        const int nos_odd[1] = {48};
        void* misaligned_out = static_cast<uint8_t*>(d_out.ptr) + 2;
        if (md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_xh.ptr, ys, nos_odd, 1, ni, 96, 1.0f, 16, s) ||
            md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_xh.ptr, ys, nos_odd, 1, ni, 119, 1.0f, 17, s) ||
            md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_xh.ptr, ys, nos, 1, ni, 385, 1.0f, 17, s) ||
            md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, 48, 96, 8, s) ||
            md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, 48, 119, 9, s) ||
            md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, misaligned_out, ni, no, 119, 9, s) ||
            md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, 385, 9, s) ||
            p::metal_dense_a10_q4k_n16_mul_many_f16(ws, d_xh.ptr, ys, nos_odd, 1, ni, 119, 1.0f, s) ||
            p::metal_dense_a10_q4k_n16_gu_swiglu_f16(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, 48, 119, s)) {
            std::printf("FAIL 7D-4: esg4 alignment/bounds guards did not fail closed\n");
            ++bad;
        }
        // LM head (>= 65536) at R > 64 must fail closed
        const int nos_head[1] = {65536};
        if (p::metal_dense_a10_q4k_n16_mul_many_f16(ws, d_xh.ptr, ys, nos_head, 1, ni, 119, 1.0f, s)) {
            std::printf("FAIL 7D-4: lm_head (no=65536) at R=119 must return false\n");
            ++bad;
        }
        // Ultra 256G and AUTOTUNE=0 at R=119 must fail closed
        md::set_hw_topo_override_for_test(&ultra_256g);
        if (p::metal_dense_a10_q4k_n16_mul_f16(wg.d_n16->ptr, d_xh.ptr, d_y.as<float>(), ni, no, 119, 1.0f, s) ||
            p::metal_dense_a10_q4k_n16_gu_swiglu_f16(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, 119, s)) {
            std::printf("FAIL 7D-4: Ultra 256G at R=119 must return false\n");
            ++bad;
        }
        md::set_hw_topo_override_for_test(&pro_64g);
        md::set_metal_autotune_override_for_test(0);
        if (p::metal_dense_a10_q4k_n16_mul_f16(wg.d_n16->ptr, d_xh.ptr, d_y.as<float>(), ni, no, 119, 1.0f, s) ||
            p::metal_dense_a10_q4k_n16_gu_swiglu_f16(wg.d_n16->ptr, wu.d_n16->ptr, d_xh.ptr, d_out.ptr, ni, no, 119, s)) {
            std::printf("FAIL 7D-4: AUTOTUNE=0 at R=119 must return false\n");
            ++bad;
        }
    }

    std::printf("Section 7D (Apple10 Pro 64G+ esg4 suffix prefill R=64..384: qkvg + wo(scale) + chained ffn_gu->down + canary + det3=1 + ICB + lazy 6 MiB xh): %s\n",
                bad ? "FAIL" : "OK");
    return bad;
}

int run_muse_q4k_n16_bench(g::Stream s, std::mt19937& rng) {
    constexpr size_t kMinColdPoolBytes = 260ULL * 1024ULL * 1024ULL;
    const int r_list[] = {1, 4, 8, 16, 24, 32, 48, 64};
    constexpr int kNumR = 8;

    // Activate Muse tier defaults so Baseline runs with Q4K_M5U=1 on Apple10 64g+ / Ultra 96g+.
    md::set_metal_muse_glimmer_override_for_test(1);
    p::metal_dense_a10_set_override(1);
    p::metal_dense_a10_q4k_hoist_set_override(1);
    p::metal_dense_a10_q4k_wide_set_override(1);

    std::printf("\n================================================================================\n");
    std::printf("Muse 30B Track A Gate 0a: Baseline Raw Q4_K vs 0-VRAM TileQ4K_N16 Bench\n");
    std::printf("  GPU: %s (%d cores, Q4K_M5U=%d, >=260 MiB cold rotating pools)\n",
                md::hw_topo().device_name.c_str(), md::hw_topo().gpu_cores,
                int(md::dense_a10_q4k_m5u_flag_on()));
    std::printf("================================================================================\n");

    struct MuseN16Shape {
        const char* name;
        int ni;
        int count;
        int nos[4];
        int calls_per_step;
        bool is_gu_swiglu;
        bool in_52l;
        bool is_lm_head;
    };
    const MuseN16Shape shapes[] = {
        {"wq+wgate",       6656, 2, {4096, 4096,   0,   0}, 52, false, false, false},
        {"wk+wv",          6656, 2, { 256,  256,   0,   0}, 52, false, false, false},
        {"qkvg",           6656, 4, {4096, 4096, 256, 256}, 52, false, true,  false},
        {"wo",             4096, 1, {6656,    0,   0,   0}, 52, false, true,  false},
        {"ffn_gu_swiglu",  6656, 2, {19968,19968,  0,   0}, 52, true,  true,  false},
        {"ffn_down",      19968, 1, {6656,    0,   0,   0}, 52, false, true,  false},
        {"lm_head",        6656, 1, {202048,  0,   0,   0},  1, false, false, true},
    };

    double tot_52l_base_ms[kNumR]{};
    double tot_52l_n16_ms[kNumR]{};
    double tot_52l_bytes[kNumR]{};
    double tot_all_base_ms[kNumR]{};
    double tot_all_n16_ms[kNumR]{};
    double tot_all_bytes[kNumR]{};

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

        // Build one realistic 16-row Q4_K stripe and its TileQ4K_N16 repack, then replicate across matrices.
        std::vector<uint8_t> stripe_raw(16ULL * row_b);
        std::vector<uint8_t> stripe_n16(16ULL * row_b);
        {
            ggml_quantize_init(GGML_TYPE_Q4_K);
            auto f16_rows = rand_f32(16ULL * size_t(sh.ni), rng, -0.4f, 0.4f);
            std::vector<float> imp(size_t(sh.ni), 1.0f);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, f16_rows.data(), stripe_raw.data(), 0, 16, sh.ni, imp.data());
            p::repack_q4_k_to_n16_cpu(stripe_raw.data(), stripe_n16.data(), sh.ni, 16);
        }

        std::vector<std::unique_ptr<Buffer>> pool_raw[4];
        std::vector<std::unique_ptr<Buffer>> pool_n16[4];
        struct ScopedN16PoolReg {
            std::vector<std::pair<const void*, size_t>> regs;
            void add(const void* p, size_t b, int64_t ni, int64_t no) {
                p::metal_planar_pack_register(p, b, p::PlanarPackFormat::Q4_K_N16, ni, no);
                regs.emplace_back(p, b);
            }
            ~ScopedN16PoolReg() {
                for (const auto& [ptr, bytes] : regs) {
                    p::metal_planar_pack_unregister_range(ptr, bytes);
                }
            }
        } lm_head_pool_reg;
        for (int j = 0; j < sh.count; ++j) {
            const size_t mat_b = row_b * size_t(sh.nos[j]);
            const size_t n_stripes = size_t(sh.nos[j] / 16);
            std::vector<uint8_t> host_raw(mat_b);
            std::vector<uint8_t> host_n16(mat_b);
            for (size_t g = 0; g < n_stripes; ++g) {
                std::memcpy(host_raw.data() + g * 16ULL * row_b, stripe_raw.data(), 16ULL * row_b);
                std::memcpy(host_n16.data() + g * 16ULL * row_b, stripe_n16.data(), 16ULL * row_b);
            }
            for (int c = 0; c < copies; ++c) {
                pool_raw[j].push_back(std::make_unique<Buffer>(mat_b));
                pool_raw[j].back()->put(host_raw.data(), mat_b);
                pool_n16[j].push_back(std::make_unique<Buffer>(mat_b));
                pool_n16[j].back()->put(host_n16.data(), mat_b);
                if (sh.is_lm_head && j == 0) {
                    lm_head_pool_reg.add(pool_n16[0].back()->ptr, mat_b, sh.ni, sh.nos[0]);
                }
            }
        }

        auto h_xf = rand_f32(64u * size_t(sh.ni), rng, -0.35f, 0.35f);
        auto h_xh = f32_to_f16_vec(h_xf);
        Buffer d_xf(h_xf);
        Buffer d_xh(h_xh.size() * sizeof(uint16_t));
        d_xh.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
        Buffer d_xq8(strata::kernels::native_q8_1_bytes(sh.ni, 1));
        strata::kernels::native_quantize_q8_1(d_xf.as<float>(), d_xq8.ptr, sh.ni, 1, s);
        ck(g::stream_synchronize(s));

        std::unique_ptr<Buffer> d_y[4];
        for (int j = 0; j < sh.count; ++j) {
            d_y[j] = std::make_unique<Buffer>(64u * size_t(sh.nos[j]) * sizeof(float));
        }
        std::unique_ptr<Buffer> d_swi, d_q8_mid;
        if (sh.is_gu_swiglu) {
            d_swi = std::make_unique<Buffer>(64u * size_t(sh.nos[0]) * sizeof(uint16_t));
            d_q8_mid = std::make_unique<Buffer>(strata::kernels::native_q8_1_bytes(sh.nos[0], 1));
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

        std::printf("\nShape %-13s (Q4_K %5d -> %6d, cnt=%d, %2dx/step, %.1f MiB x %d = %.1f MiB cold/side)\n",
                    sh.name, sh.ni, total_no, sh.count, sh.calls_per_step,
                    double(copy_w_bytes) / (1024.0 * 1024.0), copies,
                    double(pool_bytes) / (1024.0 * 1024.0));
        std::printf("%3s | %-18s | %8s | %7s | %6s | %8s | %7s\n",
                    "R", "variant", "us/call", "GB/s", "TF/s", "ms/step", "vs_base");

        for (int ri = 0; ri < kNumR; ++ri) {
            const int R = r_list[ri];
            const double flops = 2.0 * double(R) * double(sh.ni) * double(total_no);
            const double bytes = double(copy_w_bytes) + 2.0 * double(R) * double(sh.ni) +
                                 double(R) * double(sh.is_gu_swiglu ? sh.nos[0] * 2 : total_no * 4);

            double base_us = -1.0;
            auto print_row = [&](const char* lbl, double us, bool is_base = false) {
                if (us <= 0.0) return;
                const double gbs = bytes / (us * 1e3);
                const double tfs = flops / (us * 1e6);
                const double ms = us * double(sh.calls_per_step) / 1000.0;
                if (is_base || base_us <= 0.0) {
                    std::printf("%3d | %-18s | %8.1f | %7.1f | %6.2f | %8.3f |   base\n", R, lbl, us, gbs, tfs, ms);
                } else {
                    std::printf("%3d | %-18s | %8.1f | %7.1f | %6.2f | %8.3f | %6.2fx\n",
                                R, lbl, us, gbs, tfs, ms, base_us / us);
                }
            };

            // ---- 1. Baseline raw GGUF Q4_K ----
            if (R == 1) {
                if (sh.is_gu_swiglu) {
                    const double us_mmvq_sp = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        strata::kernels::NativeMmvqMany m{};
                        m.count = 2;
                        m.w[0] = pool_raw[0][ci]->ptr; m.w[1] = pool_raw[1][ci]->ptr;
                        m.x_q8_1[0] = d_xq8.ptr;       m.x_q8_1[1] = d_xq8.ptr;
                        m.y[0] = d_y[0]->as<float>();  m.y[1] = d_y[1]->as<float>();
                        m.n_out[0] = sh.nos[0];        m.n_out[1] = sh.nos[1];
                        strata::kernels::native_mmvq_many(kQ4kType, m, sh.ni, s);
                        p::swiglu_clamp_half(d_y[0]->as<float>(), d_y[1]->as<float>(),
                                             d_swi->ptr, sh.nos[0], INFINITY, s);
                        return true;
                    });
                    double us_gu_q8 = -1.0;
                    if (md::dense_gu_swiglu_q8_supported(kQ4kType, sh.ni, sh.nos[0], 1)) {
                        us_gu_q8 = bench_us([&](size_t idx) -> bool {
                            const size_t ci = idx % size_t(copies);
                            return md::dense_gu_swiglu_q8(kQ4kType, pool_raw[0][ci]->ptr, pool_raw[1][ci]->ptr,
                                                          d_xq8.ptr, d_q8_mid->ptr, 1, sh.ni, sh.nos[0], s);
                        });
                    }
                    base_us = (us_gu_q8 > 0.0) ? std::min(us_gu_q8, us_mmvq_sp) : us_mmvq_sp;
                    print_row("raw_mmvq_split", us_mmvq_sp, base_us == us_mmvq_sp);
                    if (us_gu_q8 > 0.0) print_row("raw_gu_swiglu_q8", us_gu_q8, base_us == us_gu_q8);
                } else {
                    base_us = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        if (sh.count == 1) {
                            strata::kernels::native_mmvq(kQ4kType, pool_raw[0][ci]->ptr, d_xq8.ptr,
                                                         d_y[0]->as<float>(), sh.ni, sh.nos[0], 1, s);
                        } else {
                            strata::kernels::NativeMmvqMany m{};
                            m.count = sh.count;
                            for (int j = 0; j < sh.count; ++j) {
                                m.w[j] = pool_raw[j][ci]->ptr;
                                m.x_q8_1[j] = d_xq8.ptr;
                                m.y[j] = d_y[j]->as<float>();
                                m.n_out[j] = sh.nos[j];
                            }
                            strata::kernels::native_mmvq_many(kQ4kType, m, sh.ni, s);
                        }
                        return true;
                    });
                    print_row(sh.count == 1 ? "raw_native_mmvq" : "raw_mmvq_many", base_us, true);
                }
            } else if (sh.is_gu_swiglu) {
                const double us_fused = bench_us([&](size_t idx) -> bool {
                    const size_t ci = idx % size_t(copies);
                    return p::metal_dense_a10_q4k_hoist_gu_swiglu_f16(
                        pool_raw[0][ci]->ptr, pool_raw[1][ci]->ptr, nullptr, d_xh.ptr,
                        d_swi->ptr, sh.ni, sh.nos[0], R, s);
                });
                const double us_split = bench_us([&](size_t idx) -> bool {
                    const size_t ci = idx % size_t(copies);
                    const void* ws[2] = {pool_raw[0][ci]->ptr, pool_raw[1][ci]->ptr};
                    float* ys[2] = {d_y[0]->as<float>(), d_y[1]->as<float>()};
                    if (!p::metal_dense_a10_mul_many_f16(kQ4kType, ws, d_xh.ptr, ys, sh.nos, 2, sh.ni, R, s)) {
                        return false;
                    }
                    p::swiglu_clamp_half(ys[0], ys[1], d_swi->ptr, R * sh.nos[0], INFINITY, s);
                    return true;
                });
                base_us = (us_fused > 0.0 && us_split > 0.0) ? std::min(us_fused, us_split)
                                                             : std::max(us_fused, us_split);
                print_row(R <= 16 ? "raw_hoist_gu_16" : "raw_wide_gu_32", us_fused, base_us == us_fused);
                print_row("raw_split_gu", us_split, base_us == us_split);
            } else {
                base_us = bench_us([&](size_t idx) -> bool {
                    const size_t ci = idx % size_t(copies);
                    const void* ws[4]{};
                    float* ys[4]{};
                    for (int j = 0; j < sh.count; ++j) {
                        ws[j] = pool_raw[j][ci]->ptr;
                        ys[j] = d_y[j]->as<float>();
                    }
                    return p::metal_dense_a10_mul_many_f16(kQ4kType, ws, d_xh.ptr, ys, sh.nos, sh.count, sh.ni, R, s);
                });
                print_row(R <= 16 ? "raw_hoist_m5u" : "raw_wide_auto", base_us, true);
            }

            // ---- 2. Candidate TileQ4K_N16 variants + best-pick oracle ----
            double best_n16_us = std::numeric_limits<double>::infinity();
            if (sh.is_gu_swiglu) {
                const int gu_kid = (R == 1) ? 1 : ((R <= 16) ? 2 : 3);
                const char* gu_lbl = (R == 1) ? "n16_gu_m1_kh4"
                                              : ((R <= 16) ? "n16_gu_16x16_kh4" : "n16_gu_32x16_kh4");
                const double us_gu = bench_us([&](size_t idx) -> bool {
                    const size_t ci = idx % size_t(copies);
                    return md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(
                        pool_n16[0][ci]->ptr, pool_n16[1][ci]->ptr, d_xh.ptr, d_swi->ptr,
                        sh.ni, sh.nos[0], R, gu_kid, s);
                });
                print_row(gu_lbl, us_gu);
                if (us_gu > 0.0) best_n16_us = std::min(best_n16_us, us_gu);

                std::vector<std::pair<int, const char*>> sp_kids;
                if (R == 1)       sp_kids = {{1, "n16_sp_m1_k4"}, {2, "n16_sp_m1_k8"}};
                else if (R <= 16) sp_kids = {{3, "n16_sp_16x16_k4"}, {4, "n16_sp_16x16_k8"}};
                else if (R <= 32) sp_kids = {{5, "n16_sp_32x16_k4"}, {6, "n16_sp_32x16_k8"}};
                else              sp_kids = {{5, "n16_sp_32x16_k4"}, {7, "n16_sp_64x16_k4"}};
                for (const auto& [kid, lbl] : sp_kids) {
                    const double us = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        const void* ws[2] = {pool_n16[0][ci]->ptr, pool_n16[1][ci]->ptr};
                        float* ys[2] = {d_y[0]->as<float>(), d_y[1]->as<float>()};
                        if (!md::dense_a10_q4k_n16_mul_many_f16_explicit(
                                ws, d_xh.ptr, ys, sh.nos, 2, sh.ni, R, 1.0f, kid, s)) {
                            return false;
                        }
                        p::swiglu_clamp_half(ys[0], ys[1], d_swi->ptr, R * sh.nos[0], INFINITY, s);
                        return true;
                    });
                    print_row(lbl, us);
                    if (us > 0.0) best_n16_us = std::min(best_n16_us, us);
                }
                if (sh.is_lm_head && R == 1) {
                    const double us_head_auto = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        return p::metal_dense_a10_mul_f16_head(
                            kQ4kType, pool_n16[0][ci]->ptr, d_xh.ptr, d_y[0]->as<float>(),
                            sh.ni, sh.nos[0], R, s);
                    });
                    print_row("n16_head_auto", us_head_auto);
                }
            } else {
                std::vector<std::pair<int, const char*>> kids;
                if (R == 1) {
                    kids = {{1, "n16_m1_k4"}, {2, "n16_m1_k8"}};
                } else if (R <= 16) {
                    kids = {{3, "n16_rw_16x16_k4"}, {4, "n16_rw_16x16_k8"}};
                } else if (R <= 32) {
                    kids = {{3, "n16_rw_16x16_k4"}, {4, "n16_rw_16x16_k8"},
                            {5, "n16_rw_32x16_k4"}, {6, "n16_rw_32x16_k8"}};
                } else {
                    kids = {{5, "n16_rw_32x16_k4"}, {6, "n16_rw_32x16_k8"},
                            {7, "n16_rw_64x16_k4"}};
                }
                for (const auto& [kid, lbl] : kids) {
                    const double us = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        const void* ws[4]{};
                        float* ys[4]{};
                        for (int j = 0; j < sh.count; ++j) {
                            ws[j] = pool_n16[j][ci]->ptr;
                            ys[j] = d_y[j]->as<float>();
                        }
                        return md::dense_a10_q4k_n16_mul_many_f16_explicit(
                            ws, d_xh.ptr, ys, sh.nos, sh.count, sh.ni, R, 1.0f, kid, s);
                    });
                    print_row(lbl, us);
                    if (us > 0.0) best_n16_us = std::min(best_n16_us, us);
                }
                if (sh.is_lm_head && R == 1) {
                    const double us_head_auto = bench_us([&](size_t idx) -> bool {
                        const size_t ci = idx % size_t(copies);
                        return p::metal_dense_a10_mul_f16_head(
                            kQ4kType, pool_n16[0][ci]->ptr, d_xh.ptr, d_y[0]->as<float>(),
                            sh.ni, sh.nos[0], R, s);
                    });
                    print_row("n16_head_auto", us_head_auto);
                }
            }
            if (std::isfinite(best_n16_us)) {
                print_row("n16_oracle", best_n16_us);
            }

            if (sh.in_52l || sh.is_lm_head) {
                const double base_ms = base_us * double(sh.calls_per_step) / 1000.0;
                const double n16_ms = best_n16_us * double(sh.calls_per_step) / 1000.0;
                const double step_b = bytes * double(sh.calls_per_step);
                if (sh.in_52l) {
                    tot_52l_base_ms[ri] += base_ms;
                    tot_52l_n16_ms[ri]  += n16_ms;
                    tot_52l_bytes[ri]   += step_b;
                }
                tot_all_base_ms[ri] += base_ms;
                tot_all_n16_ms[ri]  += n16_ms;
                tot_all_bytes[ri]   += step_b;
            }
        }
    }

    std::printf("\n================================================================================\n");
    std::printf("Summary 1: Muse 30B 52-Layer (wo + qkvg + ffn_gu + ffn_down) Total ms/step & GB/s\n");
    std::printf("%3s | %10s (%7s) | %10s (%7s) | %8s\n",
                "R", "base_ms", "GB/s", "n16_ms", "GB/s", "speedup");
    for (int ri = 0; ri < kNumR; ++ri) {
        const double b_ms = tot_52l_base_ms[ri];
        const double n_ms = tot_52l_n16_ms[ri];
        const double b_gbs = tot_52l_bytes[ri] / std::max(b_ms * 1e6, 1e-9);
        const double n_gbs = tot_52l_bytes[ri] / std::max(n_ms * 1e6, 1e-9);
        std::printf("%3d | %8.2fms (%5.1fGB) | %8.2fms (%5.1fGB) | %7.2fx\n",
                    r_list[ri], b_ms, b_gbs, n_ms, n_gbs, b_ms / std::max(n_ms, 1e-6));
    }

    std::printf("\n================================================================================\n");
    std::printf("Summary 2: Muse 30B 52L + lm_head Total ms/step & Effective GB/s\n");
    std::printf("%3s | %10s (%7s) | %10s (%7s) | %8s\n",
                "R", "base_ms", "GB/s", "n16_ms", "GB/s", "speedup");
    for (int ri = 0; ri < kNumR; ++ri) {
        const double b_ms = tot_all_base_ms[ri];
        const double n_ms = tot_all_n16_ms[ri];
        const double b_gbs = tot_all_bytes[ri] / std::max(b_ms * 1e6, 1e-9);
        const double n_gbs = tot_all_bytes[ri] / std::max(n_ms * 1e6, 1e-9);
        std::printf("%3d | %8.2fms (%5.1fGB) | %8.2fms (%5.1fGB) | %7.2fx\n",
                    r_list[ri], b_ms, b_gbs, n_ms, n_gbs, b_ms / std::max(n_ms, 1e-6));
    }

    // ---- 3. dq_to_f16 Cold-Pool Bandwidth: raw poly_dq_q4_K vs TileQ4K_N16 ----
    std::printf("\n================================================================================\n");
    std::printf("Summary 3: Prefill Slice Dequant dq_to_f16 Bandwidth (raw poly_dq_q4_K vs TileQ4K_N16)\n");
    std::printf("%-16s | %9s (%7s) | %9s (%7s) | %8s\n",
                "slice (ni x nr)", "raw_us", "GB/s", "n16_us", "GB/s", "speedup");
    struct DqBenchShape {
        int ni;
        int n_slice;
    };
    const DqBenchShape dq_shapes[] = {
        { 6656, 4096},
        {19968, 2048},
    };
    for (const auto& ds : dq_shapes) {
        const size_t row_b = q::row_bytes(kQ4kType, ds.ni);
        const size_t w_b = row_b * size_t(ds.n_slice);
        const size_t dst_b = size_t(ds.n_slice) * size_t(ds.ni) * sizeof(uint16_t);
        const int copies = std::max(2, int((kMinColdPoolBytes + w_b - 1) / w_b));

        std::vector<uint8_t> stripe_raw(16ULL * row_b);
        std::vector<uint8_t> stripe_n16(16ULL * row_b);
        {
            ggml_quantize_init(GGML_TYPE_Q4_K);
            auto f16_rows = rand_f32(16ULL * size_t(ds.ni), rng, -0.4f, 0.4f);
            std::vector<float> imp(size_t(ds.ni), 1.0f);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, f16_rows.data(), stripe_raw.data(), 0, 16, ds.ni, imp.data());
            p::repack_q4_k_to_n16_cpu(stripe_raw.data(), stripe_n16.data(), ds.ni, 16);
        }
        std::vector<uint8_t> host_raw(w_b), host_n16(w_b);
        for (size_t g = 0; g < size_t(ds.n_slice / 16); ++g) {
            std::memcpy(host_raw.data() + g * 16ULL * row_b, stripe_raw.data(), 16ULL * row_b);
            std::memcpy(host_n16.data() + g * 16ULL * row_b, stripe_n16.data(), 16ULL * row_b);
        }
        std::vector<std::unique_ptr<Buffer>> p_raw, p_n16;
        for (int c = 0; c < copies; ++c) {
            p_raw.push_back(std::make_unique<Buffer>(w_b));
            p_raw.back()->put(host_raw.data(), w_b);
            p_n16.push_back(std::make_unique<Buffer>(w_b));
            p_n16.back()->put(host_n16.data(), w_b);
        }
        Buffer d_dst(dst_b);

        auto bench_dq = [&](auto&& fn) -> double {
            size_t cur = 0;
            for (int i = 0; i < 4; ++i) {
                if (!fn(cur++)) return -1.0;
            }
            ck(g::stream_synchronize(s));
            double rds[5]{};
            for (int rd = 0; rd < 5; ++rd) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 16; ++i) (void)fn(cur++);
                ck(g::stream_synchronize(s));
                rds[rd] = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count() / 16.0;
            }
            std::sort(rds, rds + 5);
            return rds[2];
        };

        const double us_raw = bench_dq([&](size_t idx) -> bool {
            launch_raw_dq_q4_k_to_f16(p_raw[idx % size_t(copies)]->ptr, d_dst.ptr, ds.ni, 0, ds.n_slice, s);
            return true;
        });
        const double us_n16 = bench_dq([&](size_t idx) -> bool {
            return md::dense_a10_q4k_n16_dq_to_f16_explicit(
                p_n16[idx % size_t(copies)]->ptr, d_dst.ptr, ds.ni, 0, ds.n_slice, s);
        });
        const double rw_bytes = double(w_b) + double(dst_b);
        char sname[32];
        std::snprintf(sname, sizeof(sname), "%d x %d", ds.ni, ds.n_slice);
        if (us_n16 > 0.0) {
            std::printf("%-16s | %7.1fus (%5.1fGB) | %7.1fus (%5.1fGB) | %7.2fx\n",
                        sname, us_raw, rw_bytes / (us_raw * 1e3),
                        us_n16, rw_bytes / (us_n16 * 1e3), us_raw / std::max(us_n16, 1e-6));
        } else {
            std::printf("%-16s | %7.1fus (%5.1fGB) |      FAIL (     - ) |       -\n",
                        sname, us_raw, rw_bytes / (us_raw * 1e3));
        }
    }

    md::set_metal_muse_glimmer_override_for_test(-1);
    return 0;
}


}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0 || std::strcmp(argv[i], "--bench-n16") == 0) {
            do_bench = true;
        }
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    if (!do_bench) {
        bad += test_q4k_n16_cpu_repack();
        bad += test_q4k_n16_pro_r17_32_routing();
        bad += test_q4k_n16_esg4_suffix_routing();
    }

    const auto& topo = md::hw_topo();
    if (!topo.is_apple10) {
        p::metal_dense_a10_set_override(1);
        p::metal_dense_a10_q4k_hoist_set_override(1);
        p::metal_dense_a10_q4k_wide_set_override(1);
        p::metal_muse_q4k_w4_set_override(1);
        if (p::metal_muse_q4k_w4_enabled() ||
            md::dense_a10_q4k_n16_w4_pipelines_probed() ||
            md::dense_a10_q4k_n16_esg4_pipelines_probed() ||
            md::dense_a10_q4k_suffix_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non_apple10: muse_q4k_w4/esg4 did not fail closed on %s\n", topo.device_name.c_str());
            ++bad;
        } else {
            Buffer d_dummy(4096);
            void* d_out_dummy = static_cast<uint8_t*>(d_dummy.ptr) + 2048;
            const void* ws[1] = {d_dummy.ptr};
            float* ys[1] = {static_cast<float*>(d_out_dummy)};
            const int nos[1] = {64};
            if (md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_dummy.ptr, ys, nos, 1, 256, 1, 1.0f, 1, s) ||
                md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_dummy.ptr, ys, nos, 1, 256, 16, 1.0f, 8, s) ||
                md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_dummy.ptr, ys, nos, 1, 256, 12, 1.0f, 15, s) ||
                md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_dummy.ptr, ys, nos, 1, 256, 96, 1.0f, 16, s) ||
                md::dense_a10_q4k_n16_mul_many_f16_explicit(ws, d_dummy.ptr, ys, nos, 1, 256, 119, 1.0f, 17, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 1, 1, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 24, 5, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 8, 6, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 32, 7, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 96, 8, s) ||
                md::dense_a10_q4k_n16_gu_swiglu_f16_explicit(d_dummy.ptr, d_dummy.ptr, d_dummy.ptr, d_out_dummy, 256, 32, 119, 9, s) ||
                md::dense_a10_q4k_n16_dq_to_f16_explicit(d_dummy.ptr, d_out_dummy, 256, 0, 16, s)) {
                std::printf("FAIL non_apple10: q4k_n16 did not fail closed on %s\n", topo.device_name.c_str());
                ++bad;
            } else {
                std::printf("SKIP muse_q4k_n16_parity: non-Apple10 GPU (%s), fail-closed verified\n",
                            topo.device_name.c_str());
            }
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
        bad += run_muse_q4k_n16_bench(s, rng);
    } else {
        bad += test_q4k_n16_parity(s, rng);
        bad += test_q4k_n16_w4_parity(s, rng);
        bad += test_q4k_n16_esg4_suffix_parity(s, rng);
    }

    p::metal_dense_a10_q4k_wide_set_override(-1);
    p::metal_dense_a10_q4k_hoist_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    md::set_metal_muse_glimmer_override_for_test(-1);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    if (bad == 0) {
        std::printf("ALL PASSED (poly_muse_q4k_n16_parity)\n");
        return 0;
    }
    std::printf("FAILED: %d failure(s)\n", bad);
    return 1;
}
