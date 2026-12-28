// src/poly/prefill_q8_tma_bk64_policy_test.cpp - Host-only unit tests for STRATA_POLY_Q8_TMA_BK64 env parsing.
// No GPU or model required.
#include "prefill_q8_gemm.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace q8 = strata::poly::prefill_q8;

static_assert(q8::parse_q8_tma_bk64_env("1"));
static_assert(q8::parse_q8_tma_bk64_env("true"));
static_assert(q8::parse_q8_tma_bk64_env("TRUE"));
static_assert(q8::parse_q8_tma_bk64_env("on"));
static_assert(q8::parse_q8_tma_bk64_env("ON"));
static_assert(q8::parse_q8_tma_bk64_env("yes"));
static_assert(q8::parse_q8_tma_bk64_env("YES"));
static_assert(!q8::parse_q8_tma_bk64_env(nullptr));
static_assert(!q8::parse_q8_tma_bk64_env(""));
static_assert(!q8::parse_q8_tma_bk64_env("0"));
static_assert(!q8::parse_q8_tma_bk64_env("false"));
static_assert(!q8::parse_q8_tma_bk64_env("off"));
static_assert(!q8::parse_q8_tma_bk64_env("no"));
static_assert(!q8::parse_q8_tma_bk64_env(" 1"));
static_assert(!q8::parse_q8_tma_bk64_env("1 "));

static_assert(q8::parse_q8_tma_bk64_narrow_env("1"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("true"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("TRUE"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("on"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("ON"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("yes"));
static_assert(q8::parse_q8_tma_bk64_narrow_env("YES"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env(nullptr));
static_assert(!q8::parse_q8_tma_bk64_narrow_env(""));
static_assert(!q8::parse_q8_tma_bk64_narrow_env("0"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env("false"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env("off"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env("no"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env(" 1"));
static_assert(!q8::parse_q8_tma_bk64_narrow_env("1 "));

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. Strict ASCII case-insensitive parser: accepted values.
    const char* truthy[] = {"1", "true", "TRUE", "True", "tRuE", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"};
    for (const char* s : truthy) {
        check(q8::parse_q8_tma_bk64_env(s), s);
        check(q8::parse_q8_tma_bk64_narrow_env(s), s);
    }

    // 2. Strict ASCII case-insensitive parser: rejected values.
    const char* falsy[] = {
        nullptr, "", "0", "false", "FALSE", "False", "off", "OFF", "no", "NO",
        "2", "-1", "01", "10", " 1", "1 ", "\t1", "1\n", " true", "true ",
        "true1", "on1", "yes!", "enable", "enabled", "y", "t"
    };
    for (const char* s : falsy) {
        check(!q8::parse_q8_tma_bk64_env(s), s ? s : "<null>");
        check(!q8::parse_q8_tma_bk64_narrow_env(s), s ? s : "<null>");
    }

    // 3. pick_use_128_policy matrix (sm_count=188, ntok=1024/2048/4096, tiles_128=8/16/96, bk64_tma_ready=false/true)
    constexpr int kSm = 188;
    constexpr int kMaxSmem = 101376;
    constexpr int kNeedSmem = 35888;
    using TH = q8::TileHint;

    // SMEM insufficiency always forces 64x64 even with Tile128 or bk64_tma_ready.
    check(!q8::pick_use_128_policy(4096, 96, kSm, kNeedSmem - 1, kNeedSmem, TH::Auto, true),
          "smem < need must return false (Auto)");
    check(!q8::pick_use_128_policy(4096, 96, kSm, kNeedSmem - 1, kNeedSmem, TH::Tile128, true),
          "smem < need must return false (Tile128)");

    // Explicit TileHint::Tile64 / TileHint::Tile128 overrides when SMEM fits.
    check(!q8::pick_use_128_policy(4096, 96, kSm, kMaxSmem, kNeedSmem, TH::Tile64, false),
          "Tile64 must force false (bk64=false)");
    check(!q8::pick_use_128_policy(4096, 96, kSm, kMaxSmem, kNeedSmem, TH::Tile64, true),
          "Tile64 must force false (bk64=true)");
    check(q8::pick_use_128_policy(128, 4, kSm, kMaxSmem, kNeedSmem, TH::Tile128, false),
          "Tile128 must force true when SMEM fits (bk64=false)");
    check(q8::pick_use_128_policy(128, 4, kSm, kMaxSmem, kNeedSmem, TH::Tile128, true),
          "Tile128 must force true when SMEM fits (bk64=true)");

    // Narrow projections (tiles_128 < 16, e.g. 1024-row sh_gate+up = 8, 260-row hc_down_inject = 3) stay on 64x64.
    const int64_t kNtoks[] = {1024, 2048, 4096};
    const int kNarrowTiles[] = {3, 8, 15};
    for (int64_t ntok : kNtoks) {
        for (int tiles : kNarrowTiles) {
            check(!q8::pick_use_128_policy(ntok, tiles, kSm, kMaxSmem, kNeedSmem, TH::Auto, false),
                  "tiles_128 < 16 must stay 64x64 (bk64=false)");
            check(!q8::pick_use_128_policy(ntok, tiles, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
                  "tiles_128 < 16 must stay 64x64 (bk64=true)");
        }
    }

    // 2048-row projections (tiles_128 = 16: ssm_out, attn_output, sh_down) on 188 SMs:
    // - ntok=1024 (128 CTAs) & ntok=2048 (256 CTAs) & ntok=4095 (< 4096): stay 64x64 for both bk64=false/true.
    check(!q8::pick_use_128_policy(1024, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, false),
          "ntok=1024 tiles=16 bk64=false -> 64x64");
    check(!q8::pick_use_128_policy(1024, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
          "ntok=1024 tiles=16 bk64=true -> 64x64");
    check(!q8::pick_use_128_policy(2048, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, false),
          "ntok=2048 tiles=16 bk64=false -> 64x64");
    check(!q8::pick_use_128_policy(2048, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
          "ntok=2048 tiles=16 bk64=true -> 64x64");
    check(!q8::pick_use_128_policy(4095, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
          "ntok=4095 tiles=16 bk64=true -> 64x64 (< 4096 threshold)");
    // - ntok=4096 (32 * 16 = 512 CTAs): < 4*188 (752) so bk64=false stays 64x64; >= 2*188 (376) so bk64=true -> 128x128!
    check(!q8::pick_use_128_policy(4096, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, false),
          "ntok=4096 tiles=16 bk64=false -> 64x64 (512 < 752)");
    check(q8::pick_use_128_policy(4096, 16, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
          "ntok=4096 tiles=16 bk64=true -> 128x128 (512 >= 376)");

    // Wide projections (tiles_128 = 96): >= 4*188 at ntok=1024/2048/4096 -> 128x128 regardless of bk64_tma_ready.
    for (int64_t ntok : kNtoks) {
        check(q8::pick_use_128_policy(ntok, 96, kSm, kMaxSmem, kNeedSmem, TH::Auto, false),
              "tiles=96 bk64=false -> 128x128");
        check(q8::pick_use_128_policy(ntok, 96, kSm, kMaxSmem, kNeedSmem, TH::Auto, true),
              "tiles=96 bk64=true -> 128x128");
    }

    // 4. Small-SM narrow-M BK64 TMA matrix (sm_count=48 vs sm_count=188):
    //    tiles_128 = {2, 3, 8, 16}, ntok = {1024, 2048, 4096}, bk64_tma_ready = {false, true},
    //    allow_narrow_small_sm = {false, true}, plus TileHint overrides and SMEM guard.
    const int kSmCounts[] = {48, 188};
    const int kMatrixTiles[] = {2, 3, 8, 16};
    for (int sm : kSmCounts) {
        for (int64_t ntok : kNtoks) {
            for (int tiles : kMatrixTiles) {
                for (bool bk64 : {false, true}) {
                    for (bool narrow : {false, true}) {
                        const int64_t tok128 = (ntok + 127) / 128;
                        const int64_t min_waves = (bk64 && ntok >= 4096) ? 2 : 4;
                        const bool base_exp =
                            (ntok >= 256 && tiles >= 16 &&
                             tok128 * static_cast<int64_t>(tiles) >= min_waves * static_cast<int64_t>(sm));
                        const bool narrow_exp = (narrow && bk64 && sm <= 64 && ntok >= 2048 && tiles >= 3);
                        const bool exp = base_exp || narrow_exp;
                        const bool got =
                            q8::pick_use_128_policy(ntok, tiles, sm, kMaxSmem, kNeedSmem, TH::Auto, bk64, narrow);
                        check(got == exp, "small-SM narrow matrix mismatch");
                        if (!narrow) {
                            // allow_narrow_small_sm=false must match the default 7-arg call identically.
                            check(got == q8::pick_use_128_policy(ntok, tiles, sm, kMaxSmem, kNeedSmem, TH::Auto, bk64),
                                  "narrow=false must equal default 7-arg call");
                        }
                        if (sm > 64) {
                            // Large-SM GPUs (sm_count > 64) must remain 100% identical with narrow=true.
                            check(got == base_exp, "sm_count > 64 must ignore allow_narrow_small_sm");
                        }
                        // TileHint overrides & SMEM insufficiency must always take precedence.
                        check(!q8::pick_use_128_policy(ntok, tiles, sm, kMaxSmem, kNeedSmem, TH::Tile64, bk64, narrow),
                              "Tile64 must force false with narrow");
                        check(q8::pick_use_128_policy(ntok, tiles, sm, kMaxSmem, kNeedSmem, TH::Tile128, bk64, narrow),
                              "Tile128 must force true with narrow");
                        check(!q8::pick_use_128_policy(ntok, tiles, sm, kNeedSmem - 1, kNeedSmem, TH::Auto, bk64, narrow),
                              "SMEM < need must force false with narrow");
                    }
                }
            }
        }
    }
    // Explicit spot checks on sm_count=48:
    check(!q8::pick_use_128_policy(2048, 2, 48, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=48 ntok=2048 tiles=2 narrow=true -> 64x64");
    check(q8::pick_use_128_policy(2048, 3, 48, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=48 ntok=2048 tiles=3 narrow=true -> 128x128");
    check(q8::pick_use_128_policy(2048, 8, 48, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=48 ntok=2048 tiles=8 narrow=true -> 128x128");
    check(q8::pick_use_128_policy(2048, 16, 48, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=48 ntok=2048 tiles=16 narrow=true -> 128x128");
    check(!q8::pick_use_128_policy(1024, 8, 48, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=48 ntok=1024 tiles=8 narrow=true -> 64x64 (< 2048)");
    check(!q8::pick_use_128_policy(4096, 8, 48, kMaxSmem, kNeedSmem, TH::Auto, false, true),
          "sm=48 ntok=4096 tiles=8 bk64=false narrow=true -> 64x64");
    check(!q8::pick_use_128_policy(4096, 8, 188, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=188 ntok=4096 tiles=8 narrow=true -> 64x64 (sm > 64)");
    check(!q8::pick_use_128_policy(2048, 8, 0, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=0 ntok=2048 tiles=8 narrow=true -> 64x64 (invalid sm_count <= 0)");
    check(!q8::pick_use_128_policy(2048, 8, -1, kMaxSmem, kNeedSmem, TH::Auto, true, true),
          "sm=-1 ntok=2048 tiles=8 narrow=true -> 64x64 (invalid sm_count <= 0)");

#if defined(STRATA_POLY_TEST_NON_CUDA_STUB)
    q8::q8_tma_bk64_override(-1);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must be false when unset");
    q8::q8_tma_bk64_override(1);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must stay false even with override(1)");
    q8::q8_tma_bk64_override(0);
    check(!q8::q8_tma_bk64_enabled(), "non-CUDA stub must stay false with override(0)");
    q8::q8_tma_bk64_override(-1);
    q8::q8_tma_bk64_narrow_override(-1);
    check(!q8::q8_tma_bk64_narrow_enabled(), "non-CUDA narrow stub must be false when unset");
    q8::q8_tma_bk64_narrow_override(1);
    check(!q8::q8_tma_bk64_narrow_enabled(), "non-CUDA narrow stub must stay false with override(1)");
    q8::q8_tma_bk64_narrow_override(-1);
#endif

    std::printf("poly_q8_tma_bk64_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
