#include "kv_restore_clear.hpp"
#include "qwen4_metal_flat_prefill.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failed;                                                                 \
        }                                                                               \
    } while (0)

#define CHECK_STR(a, b) CHECK((a) != nullptr && std::strcmp((a), (b)) == 0)

// Compile-time verification that pure helpers are constexpr-safe.
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kNvfp4) == 270336);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0) == 135168);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kFp16) == 69632);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kOther) == 0);
static_assert(kMetalHkFlatPrefill24GRamMinBytes == (uint64_t(18) << 30));
static_assert(kMetalHkFlatPrefillMaxRowsQ8_24G == 212992);
static_assert(kMetalHkFlatPrefillMaxBytes_24G == (size_t(2560) << 20));
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, 0) == 135168);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, uint64_t(16) << 30) == 135168);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, uint64_t(18) << 30) == 135168);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, (uint64_t(18) << 30) + 1) == 212992);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, uint64_t(24) << 30) == 212992);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kNvfp4, uint64_t(24) << 30) == 270336);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kFp16, uint64_t(24) << 30) == 69632);
static_assert(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kOther, uint64_t(24) << 30) == 0);
static_assert(metal_hk_flat_prefill_max_bytes(0) == kMetalHkFlatPrefillMaxBytes);
static_assert(metal_hk_flat_prefill_max_bytes(uint64_t(16) << 30) == kMetalHkFlatPrefillMaxBytes);
static_assert(metal_hk_flat_prefill_max_bytes(uint64_t(18) << 30) == kMetalHkFlatPrefillMaxBytes);
static_assert(metal_hk_flat_prefill_max_bytes((uint64_t(18) << 30) + 1) == kMetalHkFlatPrefillMaxBytes_24G);
static_assert(metal_hk_flat_prefill_max_bytes(uint64_t(24) << 30) == kMetalHkFlatPrefillMaxBytes_24G);
static_assert(metal_hk_flat_prefill_target_rows(262041, 4096, 262144) == 262144);
static_assert(metal_hk_plan_ring_seed(262041, 4096).count == 2);
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(0, 4096));
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(2048, 4096));
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(4096, 4096));
static_assert(metal_hk_flat_prefix_needs_cold_hydrate(4097, 4096));
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(16384, 0));
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(0, 4096, true));
static_assert(metal_hk_flat_prefix_needs_cold_hydrate(1, 4096, true));
static_assert(metal_hk_flat_prefix_needs_cold_hydrate(2048, 4096, true));
static_assert(metal_hk_flat_prefix_needs_cold_hydrate(4096, 4096, true));
static_assert(metal_hk_flat_prefix_needs_cold_hydrate(4097, 4096, true));
static_assert(!metal_hk_flat_prefix_needs_cold_hydrate(2048, 0, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 0, 4096));
static_assert(metal_hk_flat_shrink_should_copy_ring(false, 2048, 4096));
static_assert(metal_hk_flat_shrink_should_copy_ring(false, 4096, 4096));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 4097, 4096));
static_assert(metal_hk_flat_shrink_should_copy_ring(true, 4097, 4096));
static_assert(!metal_hk_flat_shrink_should_copy_ring(true, 0, 4096));
static_assert(!metal_hk_flat_shrink_should_copy_ring(true, 2048, 0));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 0, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 1, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 2048, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 4096, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(false, 4097, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(true, 0, 4096, true));
static_assert(metal_hk_flat_shrink_should_copy_ring(true, 1, 4096, true));
static_assert(metal_hk_flat_shrink_should_copy_ring(true, 2048, 4096, true));
static_assert(metal_hk_flat_shrink_should_copy_ring(true, 4096, 4096, true));
static_assert(metal_hk_flat_shrink_should_copy_ring(true, 4097, 4096, true));
static_assert(!metal_hk_flat_shrink_should_copy_ring(true, 2048, 0, true));
static_assert(kMetalHkFlatPrefillHeadroomMarginBytes == (size_t(64) << 20));
static_assert(!metal_hk_flat_prefill_next_vision_released(false, 0, size_t(1024) << 20, false));
static_assert(!metal_hk_flat_prefill_next_vision_released(true, 0, size_t(1024) << 20, true));
static_assert(!metal_hk_flat_prefill_next_vision_released(true, size_t(1024) << 20, size_t(512) << 20, true));
static_assert(metal_hk_flat_prefill_next_vision_released(false, size_t(1024) << 20, 0, true));
static_assert(!metal_hk_flat_prefill_next_vision_released(true, size_t(1024) << 20, 0, false));
static_assert(!metal_hk_flat_prefill_next_vision_released(false, 0, 0, true));
static_assert(metal_hk_flat_prefill_next_vision_released(true, 0, 0, false));
static_assert(metal_hk_flat_prefill_required_headroom(0) == 0);
static_assert(metal_hk_flat_prefill_required_headroom(std::numeric_limits<size_t>::max()) ==
              std::numeric_limits<size_t>::max());
static_assert(metal_hk_flat_prefill_required_headroom(std::numeric_limits<size_t>::max() -
                                                      kMetalHkFlatPrefillHeadroomMarginBytes) ==
              std::numeric_limits<size_t>::max());
static_assert(metal_hk_flat_prefill_required_headroom(std::numeric_limits<size_t>::max() -
                                                      kMetalHkFlatPrefillHeadroomMarginBytes + 1) ==
              std::numeric_limits<size_t>::max());
static_assert(metal_hk_flat_prefill_required_headroom(std::numeric_limits<size_t>::max() -
                                                      kMetalHkFlatPrefillHeadroomMarginBytes - 1) ==
              std::numeric_limits<size_t>::max() - 1);
static_assert(metal_hk_flat_prefill_reclaimable_headroom(MetalHkFlatPrefillHeadroomInput{
                  size_t(100) << 20, size_t(256) << 20, false, 0, 0,
                  std::numeric_limits<size_t>::max(), 0, 0, 0, size_t(1000) << 20}) ==
              (size_t(844) << 20));

// Typical Qwen4-35B-A3B layout across 11 attention layers (10 trunk + 1 draft), n_kv=2, head_dim=256:
//   nvfp4: 2 * 288 = 576 B/row/layer -> 11 * 576 = 6336 B/row (~1584 MiB @ 262144 rows)
//   q8_0:  2 * (512 + 32) = 1088 B/row/layer -> 11 * 1088 = 11968 B/row (~1496 MiB @ 131072 rows)
//   fp16:  2 * 1024 = 2048 B/row/layer -> 11 * 2048 = 22528 B/row (~1408 MiB @ 65536 rows)
constexpr size_t kQwen4Nvfp4RowBytes = 11 * 576;
constexpr size_t kQwen4Q8RowBytes = 11 * 1088;
constexpr size_t kQwen4Fp16RowBytes = 11 * 2048;

MetalHkFlatPrefillEligibilityInput make_valid_nvfp4(int64_t end) {
    MetalHkFlatPrefillEligibilityInput in{};
    in.env_enabled = true;
    in.metal_balanced = true;
    in.kv_grow_enabled = true;
    in.metal_optimize = true;
    in.metal_file_hostkv = true;
    in.kv_cold_fd_open = true;
    in.basinkv = false;
    in.kv_staged = false;
    in.has_kv_cow = false;
    in.split_or_pipeline = false;
    in.freeze_experts = false;
    in.batch = 0;
    in.n_seqs = 1;
    in.kv_ring_base = 4096;
    in.kv_resident = 22528;
    in.pos = 0;
    in.draft_pos = 0;
    in.end = end;
    in.max_context = 262144;
    in.kv_grow_step = 4096;
    in.kv_fmt = MetalHkFlatKvFmt::kNvfp4;
    in.total_kv_row_bytes = kQwen4Nvfp4RowBytes;
    return in;
}

void test_env_parser() {
    // Strict Default-OFF values.
    CHECK(!parse_metal_hk_flat_prefill_env(nullptr));
    CHECK(!parse_metal_hk_flat_prefill_env(""));
    CHECK(!parse_metal_hk_flat_prefill_env("   \t\r\n  "));
    CHECK(!parse_metal_hk_flat_prefill_env("0"));
    CHECK(!parse_metal_hk_flat_prefill_env("off"));
    CHECK(!parse_metal_hk_flat_prefill_env("OFF"));
    CHECK(!parse_metal_hk_flat_prefill_env("Off"));
    CHECK(!parse_metal_hk_flat_prefill_env("false"));
    CHECK(!parse_metal_hk_flat_prefill_env("FALSE"));
    CHECK(!parse_metal_hk_flat_prefill_env(" 0 "));
    CHECK(!parse_metal_hk_flat_prefill_env("\tfalse\n"));

    // Accepted opt-in truthy values.
    CHECK(parse_metal_hk_flat_prefill_env("1"));
    CHECK(parse_metal_hk_flat_prefill_env("on"));
    CHECK(parse_metal_hk_flat_prefill_env("ON"));
    CHECK(parse_metal_hk_flat_prefill_env("true"));
    CHECK(parse_metal_hk_flat_prefill_env("TRUE"));
    CHECK(parse_metal_hk_flat_prefill_env("True"));
    CHECK(parse_metal_hk_flat_prefill_env("auto"));
    CHECK(parse_metal_hk_flat_prefill_env("AUTO"));
    CHECK(parse_metal_hk_flat_prefill_env(" 1 "));
    CHECK(parse_metal_hk_flat_prefill_env(" \t auto \r\n "));

    // Unknown, invalid, and overlong (>= 32 chars) values fail closed.
    CHECK(!parse_metal_hk_flat_prefill_env("2"));
    CHECK(!parse_metal_hk_flat_prefill_env("-1"));
    CHECK(!parse_metal_hk_flat_prefill_env("yes"));
    CHECK(!parse_metal_hk_flat_prefill_env("1a"));
    CHECK(!parse_metal_hk_flat_prefill_env("true1"));
    CHECK(!parse_metal_hk_flat_prefill_env("garbage"));
    CHECK(!parse_metal_hk_flat_prefill_env("                               1"));   // 32 chars
    CHECK(!parse_metal_hk_flat_prefill_env("11111111111111111111111111111111"));   // 32 chars
}

void test_env_parser_length_boundary() {
    // Exactly 31 chars (30 spaces + '1') is < 32 -> accepted.
    const char s31[] = "                              1";
    CHECK(std::strlen(s31) == 31);
    CHECK(parse_metal_hk_flat_prefill_env(s31));
    // Exactly 32 chars (31 spaces + '1') is >= 32 -> rejected fail-closed.
    const char s32[] = "                               1";
    CHECK(std::strlen(s32) == 32);
    CHECK(!parse_metal_hk_flat_prefill_env(s32));
}

void test_env_resolver_tri_state() {
    // Compile-time constexpr checks.
    static_assert(!resolve_metal_hk_flat_prefill_env(nullptr, false));
    static_assert(resolve_metal_hk_flat_prefill_env(nullptr, true));
    static_assert(!resolve_metal_hk_flat_prefill_env("", false));
    static_assert(resolve_metal_hk_flat_prefill_env("", true));
    static_assert(!resolve_metal_hk_flat_prefill_env("0", true));
    static_assert(!resolve_metal_hk_flat_prefill_env("false", true));
    static_assert(!resolve_metal_hk_flat_prefill_env("off", true));
    static_assert(!resolve_metal_hk_flat_prefill_env("no", true));
    static_assert(resolve_metal_hk_flat_prefill_env("1", false));
    static_assert(resolve_metal_hk_flat_prefill_env("true", false));
    static_assert(resolve_metal_hk_flat_prefill_env("on", false));
    static_assert(resolve_metal_hk_flat_prefill_env("auto", false));

    // Unset / empty inherits tier_default.
    CHECK(!resolve_metal_hk_flat_prefill_env(nullptr, false));
    CHECK(resolve_metal_hk_flat_prefill_env(nullptr, true));
    CHECK(!resolve_metal_hk_flat_prefill_env("", false));
    CHECK(resolve_metal_hk_flat_prefill_env("", true));

    // Explicit falsy values override tier_default=true to false.
    for (const char* f : {"0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 ", "\tfalse\n"}) {
        CHECK(!resolve_metal_hk_flat_prefill_env(f, true));
        CHECK(!resolve_metal_hk_flat_prefill_env(f, false));
    }

    // Explicit truthy values override tier_default=false to true.
    for (const char* t : {"1", "true", "TRUE", "on", "ON", "auto", "AUTO", " 1 ", " \t auto \r\n "}) {
        CHECK(resolve_metal_hk_flat_prefill_env(t, false));
        CHECK(resolve_metal_hk_flat_prefill_env(t, true));
    }

    // Unknown / invalid / whitespace-only values fail closed to false regardless of tier_default.
    for (const char* bad : {"   ", "2", "-1", "yes", "garbage"}) {
        CHECK(!resolve_metal_hk_flat_prefill_env(bad, true));
        CHECK(!resolve_metal_hk_flat_prefill_env(bad, false));
    }
}

void test_target_rows() {
    CHECK(metal_hk_flat_prefill_target_rows(0, 4096, 262144) == 0);
    CHECK(metal_hk_flat_prefill_target_rows(-10, 4096, 262144) == 0);
    CHECK(metal_hk_flat_prefill_target_rows(16384, 0, 262144) == 0);
    CHECK(metal_hk_flat_prefill_target_rows(16384, -4096, 262144) == 0);
    CHECK(metal_hk_flat_prefill_target_rows(16384, 4096, 0) == 0);

    // Exact prompt rounding without kv_ahead() padding.
    CHECK(metal_hk_flat_prefill_target_rows(16384, 4096, 262144) == 16384);
    CHECK(metal_hk_flat_prefill_target_rows(16385, 4096, 262144) == 20480);
    CHECK(metal_hk_flat_prefill_target_rows(65536, 4096, 262144) == 65536);
    CHECK(metal_hk_flat_prefill_target_rows(262041, 4096, 262144) == 262144);
    CHECK(metal_hk_flat_prefill_target_rows(262144, 4096, 262144) == 262144);

    // Clamping at non-multiple max_context and when end > max_context.
    CHECK(metal_hk_flat_prefill_target_rows(262041, 4096, 262100) == 262100);
    CHECK(metal_hk_flat_prefill_target_rows(300000, 4096, 262144) == 262144);

    // Overflow protection near INT64_MAX.
    constexpr int64_t kMax64 = std::numeric_limits<int64_t>::max();
    CHECK(metal_hk_flat_prefill_target_rows(kMax64, 4096, kMax64) == kMax64);
    CHECK(metal_hk_flat_prefill_target_rows(kMax64 - 1, 4096, kMax64) == kMax64);
}

void test_eligibility_valid_cases() {
    // 16K nvfp4 (Case B: end <= kv_resident=22528 -> target_rows stays 22528).
    {
        const auto res = metal_hk_flat_prefill_eligible(make_valid_nvfp4(16384));
        CHECK(res.eligible);
        CHECK(res.target_rows == 22528);
        CHECK(res.projected_bytes == size_t(22528) * kQwen4Nvfp4RowBytes);
        CHECK_STR(res.reason, "ok");
    }
    // 64K nvfp4.
    {
        const auto res = metal_hk_flat_prefill_eligible(make_valid_nvfp4(65536));
        CHECK(res.eligible);
        CHECK(res.target_rows == 65536);
        CHECK(res.projected_bytes == size_t(65536) * kQwen4Nvfp4RowBytes);
        CHECK_STR(res.reason, "ok");
    }
    // 256K nvfp4 (262041 -> 262144 rows, 1584 MiB <= 1700 MiB).
    {
        const auto res = metal_hk_flat_prefill_eligible(make_valid_nvfp4(262041));
        CHECK(res.eligible);
        CHECK(res.target_rows == 262144);
        CHECK(res.projected_bytes == size_t(262144) * kQwen4Nvfp4RowBytes);
        CHECK(res.projected_bytes <= kMetalHkFlatPrefillMaxBytes);
        CHECK_STR(res.reason, "ok");
    }
    // 16K and 128K q8_0.
    {
        auto in = make_valid_nvfp4(16384);
        in.kv_fmt = MetalHkFlatKvFmt::kQ8_0;
        in.total_kv_row_bytes = kQwen4Q8RowBytes;
        const auto r16 = metal_hk_flat_prefill_eligible(in);
        CHECK(r16.eligible);
        CHECK(r16.target_rows == 22528);
        CHECK_STR(r16.reason, "ok");

        in.end = 131072;
        const auto r128 = metal_hk_flat_prefill_eligible(in);
        CHECK(r128.eligible);
        CHECK(r128.target_rows == 131072);
        CHECK(r128.projected_bytes == size_t(131072) * kQwen4Q8RowBytes);
        CHECK(r128.projected_bytes <= kMetalHkFlatPrefillMaxBytes);
        CHECK_STR(r128.reason, "ok");
    }
    // 16K and 64K fp16.
    {
        auto in = make_valid_nvfp4(16384);
        in.kv_fmt = MetalHkFlatKvFmt::kFp16;
        in.total_kv_row_bytes = kQwen4Fp16RowBytes;
        const auto r16 = metal_hk_flat_prefill_eligible(in);
        CHECK(r16.eligible);
        CHECK(r16.target_rows == 22528);
        CHECK_STR(r16.reason, "ok");

        in.end = 65536;
        const auto r64 = metal_hk_flat_prefill_eligible(in);
        CHECK(r64.eligible);
        CHECK(r64.target_rows == 65536);
        CHECK(r64.projected_bytes == size_t(65536) * kQwen4Fp16RowBytes);
        CHECK(r64.projected_bytes <= kMetalHkFlatPrefillMaxBytes);
        CHECK_STR(r64.reason, "ok");
    }
}

void test_eligibility_fail_closed_guards() {
    auto check_reject = [](MetalHkFlatPrefillEligibilityInput in, const char* expected_reason) {
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(!res.eligible);
        CHECK_STR(res.reason, expected_reason);
    };

    // 1. Default-OFF env guard.
    {
        auto in = make_valid_nvfp4(65536);
        in.env_enabled = false;
        check_reject(in, "disabled");
    }
    // 2. Metal balanced / kv_grow / metal_optimize guards.
    {
        auto in = make_valid_nvfp4(65536);
        in.metal_balanced = false;
        check_reject(in, "requires-metal-balanced");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_grow_enabled = false;
        check_reject(in, "requires-metal-balanced");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.metal_optimize = false;
        check_reject(in, "requires-metal-balanced");
    }
    // 3. File-backed host-KV guards.
    {
        auto in = make_valid_nvfp4(65536);
        in.metal_file_hostkv = false;
        check_reject(in, "requires-file-hostkv");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_cold_fd_open = false;
        check_reject(in, "requires-file-hostkv");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_ring_base = 0;
        check_reject(in, "requires-file-hostkv");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_resident = in.kv_ring_base;
        check_reject(in, "requires-file-hostkv");
    }
    // 4. Solo guards.
    {
        auto in = make_valid_nvfp4(65536);
        in.batch = 2;
        check_reject(in, "requires-solo");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.n_seqs = 2;
        check_reject(in, "requires-solo");
    }
    // 5. Incompatible mode guards.
    {
        auto in = make_valid_nvfp4(65536);
        in.basinkv = true;
        check_reject(in, "incompatible-mode");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_staged = true;
        check_reject(in, "incompatible-mode");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.has_kv_cow = true;
        check_reject(in, "incompatible-mode");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.split_or_pipeline = true;
        check_reject(in, "incompatible-mode");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.freeze_experts = true;
        check_reject(in, "incompatible-mode");
    }
    // 6. Position / warm-prefix ordering invariants (invalid-pos and short follow-up below-min-rows).
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = -1;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.draft_pos = 1;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 65536;
        in.draft_pos = 65536;
        in.end = 65600;
        check_reject(in, "below-min-rows");
    }
    // 7. Unsupported KV format (e.g. q4_0 / k8v4 -> kOther).
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_fmt = MetalHkFlatKvFmt::kOther;
        check_reject(in, "unsupported-kv-fmt");
    }
    // 8. Below min rows (4K and 16383 rejected).
    {
        check_reject(make_valid_nvfp4(4096), "below-min-rows");
        check_reject(make_valid_nvfp4(16383), "below-min-rows");
    }
    // 9. Exceeds max_context.
    {
        auto in = make_valid_nvfp4(65536);
        in.max_context = 32768;
        check_reject(in, "exceeds-max-context");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.max_context = 0;
        check_reject(in, "exceeds-max-context");
    }
    // 10. Exceeds per-format row cap.
    {
        auto in = make_valid_nvfp4(270337);
        in.max_context = 524288;
        check_reject(in, "exceeds-fmt-cap");
    }
    {
        auto in = make_valid_nvfp4(135169);
        in.max_context = 262144;
        in.kv_fmt = MetalHkFlatKvFmt::kQ8_0;
        in.total_kv_row_bytes = kQwen4Q8RowBytes;
        check_reject(in, "exceeds-fmt-cap");
    }
    {
        auto in = make_valid_nvfp4(69633);
        in.max_context = 262144;
        in.kv_fmt = MetalHkFlatKvFmt::kFp16;
        in.total_kv_row_bytes = kQwen4Fp16RowBytes;
        check_reject(in, "exceeds-fmt-cap");
    }
    // 11. Invalid layout.
    {
        auto in = make_valid_nvfp4(65536);
        in.total_kv_row_bytes = 0;
        check_reject(in, "invalid-layout");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.kv_grow_step = 0;
        check_reject(in, "invalid-layout");
    }
    // 12. Projected bytes exceed 1,700 MiB ceiling (huge model + overflow).
    {
        auto in = make_valid_nvfp4(262144);
        in.total_kv_row_bytes = 8192;   // 262144 * 8192 = 2,048 MiB > 1,700 MiB
        check_reject(in, "exceeds-byte-cap");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.total_kv_row_bytes = std::numeric_limits<size_t>::max() / 100;   // overflows target_rows * row_bytes
        check_reject(in, "exceeds-byte-cap");
    }
}

void test_reclaimable_headroom_calculator() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    // 1. Pre-existing VRAM deficit (vram_free < vram_reserve) is deducted from cache_reclaimable,
    //    and clamps to 0 when deficit >= cache_reclaimable.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 100 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;   // 156 MiB pre-existing deficit
        hin.cache_reclaimable_bytes = 1000 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 844 * kMiB);

        hin.cache_reclaimable_bytes = 156 * kMiB;   // deficit == cache -> 0
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);

        hin.cache_reclaimable_bytes = 100 * kMiB;   // deficit > cache -> 0
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);
    }

    // 2. Pre-existing host-RAM deficit (host_avail < host_reserve) is deducted from cache_reclaimable.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 4096 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;
        hin.has_host_avail = true;
        hin.host_avail_bytes = 1000ULL * kMiB;
        hin.host_reserve_bytes = 1500 * kMiB;   // 500 MiB host deficit
        hin.cache_reclaimable_bytes = 1200 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 700 * kMiB);

        hin.cache_reclaimable_bytes = 400 * kMiB;   // host deficit > cache -> 0
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);
    }

    // 3. Pre-existing small-RAM cap overshoot (metal_used + host_own > eff_small_cap) is deducted from cache_reclaimable.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 4096 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;
        hin.has_host_avail = true;
        hin.host_avail_bytes = 4096ULL * kMiB;
        hin.host_reserve_bytes = 1024 * kMiB;
        hin.eff_small_cap_bytes = 7000 * kMiB;
        hin.metal_used_bytes = 6500 * kMiB;
        hin.host_own_bytes = 1000 * kMiB;   // total used = 7500 MiB (500 MiB cap overshoot)
        hin.cache_reclaimable_bytes = 2000 * kMiB;
        // non_cache_metal = 4500 MiB, non_cache_total = 5500 MiB -> cap_room = 1500 MiB (vs 2000 naive)
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 1500 * kMiB);

        // Overshoot >= cache_reclaimable -> 0.
        hin.cache_reclaimable_bytes = 500 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);
        hin.cache_reclaimable_bytes = 400 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);
    }

    // 4. max_vram_bytes cap overshoot is deducted from cache_reclaimable.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 8192 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;
        hin.max_vram_bytes = 8000ULL * kMiB;
        hin.metal_used_bytes = 8500 * kMiB;   // 500 MiB overshoot above --max-vram-mib
        hin.cache_reclaimable_bytes = 2000 * kMiB;
        // non_cache_metal = 6500 MiB -> max_vram_room = 1500 MiB
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 1500 * kMiB);

        hin.cache_reclaimable_bytes = 400 * kMiB;   // non_cache_metal = 8100 > 8000 -> 0
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);
    }

    // 5. cache_reclaimable == 0 (e.g. planar_q6_n8, expert_cap_ >= 0, or frozen cache) leaves only un-reclaimed free room.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 1256 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;   // vram_room = 1000 MiB
        hin.has_host_avail = true;
        hin.host_avail_bytes = 2024ULL * kMiB;
        hin.host_reserve_bytes = 1224 * kMiB;   // host_room = 800 MiB
        hin.eff_small_cap_bytes = 7000 * kMiB;
        hin.metal_used_bytes = 5500 * kMiB;
        hin.host_own_bytes = 900 * kMiB;        // cap_room = 600 MiB
        hin.max_vram_bytes = 6000ULL * kMiB;    // max_vram_room = 500 MiB
        hin.cache_reclaimable_bytes = 0;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 500 * kMiB);

        // Relax max_vram_bytes -> bottleneck shifts cleanly to cap_room (600), then host_room (800), then vram_room (1000).
        hin.max_vram_bytes = 0;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 600 * kMiB);
        hin.eff_small_cap_bytes = kMaxSz;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 800 * kMiB);
        hin.has_host_avail = false;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 1000 * kMiB);
    }

    // 6. Overflow safety at SIZE_MAX / UINT64_MAX boundaries.
    {
        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = kMaxSz;
        hin.vram_reserve_bytes = 256 * kMiB;
        hin.has_host_avail = true;
        hin.host_avail_bytes = kMaxU64;
        hin.host_reserve_bytes = 512 * kMiB;
        hin.cache_reclaimable_bytes = 1024 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == kMaxSz - 512 * kMiB);

        // non_cache_metal + host_own saturates to SIZE_MAX -> cap_room = 0 without wraparound.
        hin.eff_small_cap_bytes = kMaxSz - 1;
        hin.metal_used_bytes = kMaxSz;
        hin.host_own_bytes = 1024 * kMiB;
        hin.cache_reclaimable_bytes = 1 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == 0);

        // max_vram_bytes == UINT64_MAX clamps cleanly to SIZE_MAX.
        hin.eff_small_cap_bytes = kMaxSz;
        hin.max_vram_bytes = kMaxU64;
        hin.metal_used_bytes = 1024 * kMiB;
        hin.cache_reclaimable_bytes = 512 * kMiB;
        CHECK(metal_hk_flat_prefill_reclaimable_headroom(hin) == kMaxSz - 512 * kMiB);
    }

    // 7. Integration with metal_hk_flat_prefill_eligible: deficit-reduced headroom fails closed
    //    with "insufficient-vram-headroom" even when raw cache_reclaimable alone exceeded additional + 64 MiB.
    {
        auto in = make_valid_nvfp4(65536);
        in.has_images = true;
        in.elastic_vision_released = true;
        in.current_kv_bytes = size_t(22528) * kQwen4Nvfp4RowBytes;
        const size_t projected = size_t(65536) * kQwen4Nvfp4RowBytes;
        const size_t additional = projected - in.current_kv_bytes;
        const size_t required = additional + kMetalHkFlatPrefillHeadroomMarginBytes;

        MetalHkFlatPrefillHeadroomInput hin{};
        hin.vram_free_bytes = 2048 * kMiB;
        hin.vram_reserve_bytes = 256 * kMiB;
        hin.has_host_avail = true;
        hin.host_avail_bytes = 1000ULL * kMiB;
        hin.host_reserve_bytes = 1200 * kMiB;   // 200 MiB pre-existing host deficit
        // Raw cache exceeds required by 100 MiB, so naive clamp(host_room, 0) + cache would wrongly pass;
        // deducting the 200 MiB host deficit leaves required - 100 MiB -> must fail closed.
        hin.cache_reclaimable_bytes = required + 100 * kMiB;
        const size_t exact_headroom = metal_hk_flat_prefill_reclaimable_headroom(hin);
        CHECK(exact_headroom == required - 100 * kMiB);
        in.reclaimable_headroom_bytes = exact_headroom;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(!res.eligible);
        CHECK(res.target_rows == 65536);
        CHECK(res.projected_bytes == projected);
        CHECK_STR(res.reason, "insufficient-vram-headroom");

        // Adding 100 MiB more reclaimable cache clears the deficit exactly -> allowed.
        hin.cache_reclaimable_bytes = required + 200 * kMiB;
        in.reclaimable_headroom_bytes = metal_hk_flat_prefill_reclaimable_headroom(hin);
        CHECK(in.reclaimable_headroom_bytes == required);
        const auto res_ok = metal_hk_flat_prefill_eligible(in);
        CHECK(res_ok.eligible);
        CHECK_STR(res_ok.reason, "ok");
    }
}

void test_ring_seed_planner() {
    constexpr int64_t kRing = 4096;

    // 1. live_rows == 0 (or non-positive / invalid ring) -> 0 spans.
    {
        const auto p = metal_hk_plan_ring_seed(0, kRing);
        CHECK(p.count == 0);
        CHECK(p.hot_lo == 0 && p.hot_hi == 0);
        CHECK(metal_hk_plan_ring_seed(-5, kRing).count == 0);
        CHECK(metal_hk_plan_ring_seed(100, 0).count == 0);
    }

    // 2. live_rows = 1000 < ring=4096 -> 1 span [0..1000) -> [0..1000).
    {
        const auto p = metal_hk_plan_ring_seed(1000, kRing);
        CHECK(p.count == 1);
        CHECK(p.hot_lo == 0 && p.hot_hi == 1000);
        CHECK(p.spans[0].src_row0 == 0 && p.spans[0].dst_row0 == 0 && p.spans[0].n_rows == 1000);
    }

    // 3. live_rows = 4096 == ring -> 1 span [0..4096) -> [0..4096).
    {
        const auto p = metal_hk_plan_ring_seed(4096, kRing);
        CHECK(p.count == 1);
        CHECK(p.hot_lo == 0 && p.hot_hi == 4096);
        CHECK(p.spans[0].src_row0 == 0 && p.spans[0].dst_row0 == 0 && p.spans[0].n_rows == 4096);
    }

    // 4. live_rows = 16384 (exact multiple of ring) -> 1 span [12288..16384) -> [0..4096).
    {
        const auto p = metal_hk_plan_ring_seed(16384, kRing);
        CHECK(p.count == 1);
        CHECK(p.hot_lo == 12288 && p.hot_hi == 16384);
        CHECK(p.spans[0].src_row0 == 12288 && p.spans[0].dst_row0 == 0 && p.spans[0].n_rows == 4096);
    }

    // 5. live_rows = 262041 (non-multiple of 4096): 2 spans covering every row r in [257945, 262041)
    //    at exact slot r % 4096 with 0 gaps and 0 overlaps.
    {
        constexpr int64_t kLive = 262041;
        const auto p = metal_hk_plan_ring_seed(kLive, kRing);
        CHECK(p.count == 2);
        CHECK(p.hot_lo == kLive - kRing);
        CHECK(p.hot_hi == kLive);
        CHECK(p.spans[0].n_rows + p.spans[1].n_rows == kRing);

        std::vector<int64_t> ring_val((size_t) kRing, -1);
        std::vector<int> hits((size_t) kRing, 0);
        for (int s = 0; s < p.count; ++s) {
            const auto& sp = p.spans[s];
            for (int64_t i = 0; i < sp.n_rows; ++i) {
                const int64_t src_r = sp.src_row0 + i;
                const int64_t dst_r = sp.dst_row0 + i;
                CHECK(dst_r >= 0 && dst_r < kRing);
                ring_val[(size_t) dst_r] = src_r;
                hits[(size_t) dst_r] += 1;
            }
        }
        for (int64_t slot = 0; slot < kRing; ++slot) {
            CHECK(hits[(size_t) slot] == 1);
        }
        for (int64_t r = kLive - kRing; r < kLive; ++r) {
            CHECK(ring_val[(size_t) (r % kRing)] == r);
        }
    }

    // 6. live_rows = 20000 (Case B 16K..22.5K in-place ring-wrap simulation):
    //    simulate copying into host scratch buffer and back into the same flat buffer with zero self-clobbering.
    {
        constexpr int64_t kResident = 22528;
        constexpr int64_t kLive = 20000;
        std::vector<uint64_t> buf((size_t) kResident, 0);
        for (int64_t r = 0; r < kLive; ++r) {
            buf[(size_t) r] = static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL ^ 0xA5A5A5A5ULL;
        }
        const auto p = metal_hk_plan_ring_seed(kLive, kRing);
        CHECK(p.count == 2);
        std::vector<uint64_t> ring_tmp((size_t) kRing, 0);
        for (int s = 0; s < p.count; ++s) {
            const auto& sp = p.spans[s];
            std::memcpy(ring_tmp.data() + (size_t) sp.dst_row0,
                        buf.data() + (size_t) sp.src_row0,
                        (size_t) sp.n_rows * sizeof(uint64_t));
        }
        std::memcpy(buf.data(), ring_tmp.data(), (size_t) kRing * sizeof(uint64_t));
        for (int64_t r = kLive - kRing; r < kLive; ++r) {
            const uint64_t expected = static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL ^ 0xA5A5A5A5ULL;
            CHECK(buf[(size_t) (r % kRing)] == expected);
        }
    }
}

void test_restore_clear_during_flat_prefill() {
    // Mid-prefill cancel -> kept.rewind() -> load_state() -> clear_stale_kv_at_restore(pos) BEFORE end_read():
    //   metal_hk_flat_prefill_active_ == true => kv_ring() == 0, kv_ring_alloc() == 4096,
    //   opt_.kv_resident == 22528, kv_rows_ == 65536, max_context == 262144, idx_block == 64.
    constexpr int64_t kMaxCtx = 262144;
    constexpr int64_t kKvResident = 22528;
    constexpr int64_t kFlatRows = 65536;
    constexpr int kRingRuntime = 0;
    constexpr int kRingAlloc = 4096;
    constexpr int kIdxBlock = 64;
    constexpr int64_t kRewindPos = 32768;   // > kv_resident, < kv_rows_

    // 1. Device KV span: expanding cap_rows to max(kv_restore_cap_rows, kv_rows_) clears [32768, 65536).
    const int64_t base_cap = strata::core::kv_restore_cap_rows(kMaxCtx, kKvResident);
    CHECK(base_cap == kKvResident);
    const int64_t flat_cap = std::min<int64_t>(kMaxCtx, std::max<int64_t>(base_cap, kFlatRows));
    CHECK(flat_cap == kFlatRows);

    int64_t v0 = -1, v1 = -1;
    strata::core::kv_restore_device_row_span(kRewindPos, flat_cap, kRingRuntime, /*pfx_len=*/0, v0, v1);
    CHECK(v0 == kRewindPos);
    CHECK(v1 == kFlatRows);

    // Confirm the bug if base_cap were not expanded: v1 would be 22528 < v0=32768, leaving [32768, 65536) uncleared.
    int64_t stale_v0 = -1, stale_v1 = -1;
    strata::core::kv_restore_device_row_span(kRewindPos, base_cap, kRingRuntime, /*pfx_len=*/0, stale_v0, stale_v1);
    CHECK(stale_v1 < stale_v0);

    // 2. QSA idx_pool span: passing kv_ring_alloc() (> 0) clears every stale block through max_context,
    //    NOT truncated to cap_rows (kv_resident or flat_cap).
    int64_t b0 = -1, blocks_alloc = -1;
    strata::core::kv_restore_idx_block_span(kRewindPos, flat_cap, kMaxCtx, kRingAlloc, kIdxBlock,
                                            /*pfx_blks=*/0, b0, blocks_alloc);
    CHECK(b0 == kRewindPos / kIdxBlock);
    CHECK(blocks_alloc == (kMaxCtx + kIdxBlock - 1) / kIdxBlock);
    CHECK(b0 < blocks_alloc);

    // Case B (flat_cap == kv_resident, rewind pos = 16384 < kv_resident): still clears full max_context idx_pool
    // and flat KV rows [16384, 22528).
    int64_t b0_case_b = -1, blocks_case_b = -1;
    strata::core::kv_restore_idx_block_span(16384, kKvResident, kMaxCtx, kRingAlloc, kIdxBlock,
                                            /*pfx_blks=*/0, b0_case_b, blocks_case_b);
    CHECK(b0_case_b == 16384 / kIdxBlock);
    CHECK(blocks_case_b == (kMaxCtx + kIdxBlock - 1) / kIdxBlock);
    int64_t v0_case_b = -1, v1_case_b = -1;
    strata::core::kv_restore_device_row_span(16384, kKvResident, kRingRuntime, /*pfx_len=*/0, v0_case_b, v1_case_b);
    CHECK(v0_case_b == 16384 && v1_case_b == kKvResident);
}

void test_vision_released_state_transitions() {
    constexpr size_t kMiB = size_t(1) << 20;
    const size_t ext_vals[3] = {0, 512 * kMiB, 1024 * kMiB};

    // Exhaustive transition matrix across prev_released x old_ext x new_ext x vision_return.
    for (int prev_i = 0; prev_i < 2; ++prev_i) {
        const bool prev = (prev_i != 0);
        for (size_t old_ext : ext_vals) {
            for (size_t new_ext : ext_vals) {
                for (int vr_i = 0; vr_i < 2; ++vr_i) {
                    const bool vr = (vr_i != 0);
                    const bool got = metal_hk_flat_prefill_next_vision_released(prev, old_ext, new_ext, vr);
                    const bool expected = new_ext > 0 ? false : (old_ext > 0 ? vr : prev);
                    CHECK(got == expected);
                }
            }
        }
    }

    // Lifecycle sequence:
    // boot (false) -> elastic vision reserve -> vision-return -> redundant VRAM -1 ->
    // non-vision POST /v1/vram reserve -> non-vision release -> partial vision-return -> final vision-return.
    bool released = false;
    released = metal_hk_flat_prefill_next_vision_released(released, 0, 1024 * kMiB, false);
    CHECK(!released);
    released = metal_hk_flat_prefill_next_vision_released(released, 1024 * kMiB, 0, true);
    CHECK(released);
    released = metal_hk_flat_prefill_next_vision_released(released, 0, 0, false);
    CHECK(released);
    released = metal_hk_flat_prefill_next_vision_released(released, 0, 512 * kMiB, false);
    CHECK(!released);
    released = metal_hk_flat_prefill_next_vision_released(released, 512 * kMiB, 0, false);
    CHECK(!released);
    released = metal_hk_flat_prefill_next_vision_released(released, 0, 1024 * kMiB, false);
    CHECK(!released);
    // Partial drop still has new_ext > 0, so remains false even with vision_return=true.
    released = metal_hk_flat_prefill_next_vision_released(released, 1024 * kMiB, 256 * kMiB, true);
    CHECK(!released);
    released = metal_hk_flat_prefill_next_vision_released(released, 256 * kMiB, 0, true);
    CHECK(released);
}

void test_elastic_vision_and_headroom_eligibility() {
    constexpr size_t kMiB = size_t(1) << 20;
    auto check_reject = [](MetalHkFlatPrefillEligibilityInput in, const char* expected_reason) {
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(!res.eligible);
        CHECK_STR(res.reason, expected_reason);
    };

    // 1. Elastic-released vision ALLOWED across nvfp4 (16K/64K/128K/256K), q8_0 (64K/128K), fp16 (64K), and Case B (20K).
    {
        const int64_t nvfp4_ends[] = {16384, 65536, 131072, 262041, 262144};
        for (int64_t end : nvfp4_ends) {
            auto in = make_valid_nvfp4(end);
            in.has_images = true;
            in.elastic_vision_released = true;
            in.external_reserve_bytes = 0;
            const auto res = metal_hk_flat_prefill_eligible(in);
            CHECK(res.eligible);
            CHECK_STR(res.reason, "ok");
        }
        const int64_t q8_ends[] = {65536, 131072};
        for (int64_t end : q8_ends) {
            auto in = make_valid_nvfp4(end);
            in.kv_fmt = MetalHkFlatKvFmt::kQ8_0;
            in.total_kv_row_bytes = kQwen4Q8RowBytes;
            in.has_images = true;
            in.elastic_vision_released = true;
            in.external_reserve_bytes = 0;
            const auto res = metal_hk_flat_prefill_eligible(in);
            CHECK(res.eligible);
            CHECK_STR(res.reason, "ok");
        }
        {
            auto in = make_valid_nvfp4(65536);
            in.kv_fmt = MetalHkFlatKvFmt::kFp16;
            in.total_kv_row_bytes = kQwen4Fp16RowBytes;
            in.has_images = true;
            in.elastic_vision_released = true;
            in.external_reserve_bytes = 0;
            const auto res = metal_hk_flat_prefill_eligible(in);
            CHECK(res.eligible);
            CHECK_STR(res.reason, "ok");
        }
        // Case B (20K <= kv_resident=22528): elastic-released vision with 0 additional bytes and 0 reclaimable headroom.
        {
            auto in = make_valid_nvfp4(20480);
            in.has_images = true;
            in.elastic_vision_released = true;
            in.external_reserve_bytes = 0;
            in.current_kv_bytes = size_t(22528) * kQwen4Nvfp4RowBytes;
            in.reclaimable_headroom_bytes = 0;
            const auto res = metal_hk_flat_prefill_eligible(in);
            CHECK(res.eligible);
            CHECK(res.target_rows == 22528);
            CHECK(res.projected_bytes == in.current_kv_bytes);
            CHECK_STR(res.reason, "ok");
        }
    }

    // 2. Resident vision FAIL-CLOSED ("resident-vision").
    {
        auto in = make_valid_nvfp4(65536);
        in.has_images = true;
        in.elastic_vision_released = false;
        in.external_reserve_bytes = 0;
        check_reject(in, "resident-vision");
    }

    // 3. Elastic-retained / stuck vision FAIL-CLOSED ("external-vram-reserve").
    {
        auto in = make_valid_nvfp4(65536);
        in.has_images = true;
        in.elastic_vision_released = false;
        in.external_reserve_bytes = 1024 * kMiB;
        check_reject(in, "external-vram-reserve");

        in.elastic_vision_released = true;
        check_reject(in, "external-vram-reserve");
    }

    // 4. Text prompt with active external VRAM reserve FAIL-CLOSED ("external-vram-reserve").
    {
        auto in = make_valid_nvfp4(65536);
        in.has_images = false;
        in.elastic_vision_released = false;
        in.external_reserve_bytes = 512 * kMiB;
        check_reject(in, "external-vram-reserve");

        in.elastic_vision_released = true;
        check_reject(in, "external-vram-reserve");
    }

    // 5. Existing fail-closed invariants STILL reject even when elastic-released vision is active.
    {
        auto make_elastic_vision = [](int64_t end) {
            auto in = make_valid_nvfp4(end);
            in.has_images = true;
            in.elastic_vision_released = true;
            in.external_reserve_bytes = 0;
            return in;
        };
        {
            auto in = make_elastic_vision(65536);
            in.batch = 2;
            check_reject(in, "requires-solo");
        }
        {
            auto in = make_elastic_vision(65536);
            in.n_seqs = 2;
            check_reject(in, "requires-solo");
        }
        {
            auto in = make_elastic_vision(65536);
            in.pos = 4096;
            in.draft_pos = 4096;
            const auto res = metal_hk_flat_prefill_eligible(in);
            CHECK(res.eligible);
            CHECK_STR(res.reason, "ok");
        }
        {
            auto in = make_elastic_vision(65536);
            in.draft_pos = 1;
            check_reject(in, "invalid-pos");
        }
        {
            auto in = make_elastic_vision(65600);
            in.pos = 65536;
            in.draft_pos = 65536;
            check_reject(in, "below-min-rows");
        }
        {
            auto in = make_elastic_vision(65536);
            in.basinkv = true;
            check_reject(in, "incompatible-mode");
        }
    }

    // 6. Insufficient VRAM headroom FAIL-CLOSED + exact 64 MiB boundary + overflow-safe boundary + Case B exemption.
    {
        auto in = make_valid_nvfp4(65536);
        in.current_kv_bytes = size_t(22528) * kQwen4Nvfp4RowBytes;
        const size_t projected = size_t(65536) * kQwen4Nvfp4RowBytes;
        const size_t additional = projected - in.current_kv_bytes;
        const size_t required = additional + kMetalHkFlatPrefillHeadroomMarginBytes;

        // 1 byte below required -> fail-closed with target_rows & projected_bytes populated.
        in.reclaimable_headroom_bytes = required - 1;
        const auto r_low = metal_hk_flat_prefill_eligible(in);
        CHECK(!r_low.eligible);
        CHECK(r_low.target_rows == 65536);
        CHECK(r_low.projected_bytes == projected);
        CHECK_STR(r_low.reason, "insufficient-vram-headroom");

        // Exactly at required -> allowed (even though < projected + 64 MiB because current_kv_bytes is deducted).
        CHECK(required < projected + kMetalHkFlatPrefillHeadroomMarginBytes);
        in.reclaimable_headroom_bytes = required;
        const auto r_exact = metal_hk_flat_prefill_eligible(in);
        CHECK(r_exact.eligible);
        CHECK(r_exact.target_rows == 65536);
        CHECK(r_exact.projected_bytes == projected);
        CHECK_STR(r_exact.reason, "ok");

        // Same boundary with elastic-released vision enabled.
        in.has_images = true;
        in.elastic_vision_released = true;
        in.reclaimable_headroom_bytes = required - 1;
        check_reject(in, "insufficient-vram-headroom");
        in.reclaimable_headroom_bytes = required;
        CHECK(metal_hk_flat_prefill_eligible(in).eligible);

        // Zero current_kv_bytes: additional == projected.
        auto in_zero = make_valid_nvfp4(65536);
        in_zero.current_kv_bytes = 0;
        in_zero.reclaimable_headroom_bytes = projected + kMetalHkFlatPrefillHeadroomMarginBytes - 1;
        check_reject(in_zero, "insufficient-vram-headroom");
        in_zero.reclaimable_headroom_bytes = projected + kMetalHkFlatPrefillHeadroomMarginBytes;
        CHECK(metal_hk_flat_prefill_eligible(in_zero).eligible);

        // Overflow-safe boundary on required headroom helper and extreme current_kv_bytes / headroom values.
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        CHECK(metal_hk_flat_prefill_required_headroom(0) == 0);
        CHECK(metal_hk_flat_prefill_required_headroom(1) == 1 + kMetalHkFlatPrefillHeadroomMarginBytes);
        CHECK(metal_hk_flat_prefill_required_headroom(kMaxSz - kMetalHkFlatPrefillHeadroomMarginBytes - 1) ==
              kMaxSz - 1);
        CHECK(metal_hk_flat_prefill_required_headroom(kMaxSz - kMetalHkFlatPrefillHeadroomMarginBytes) == kMaxSz);
        CHECK(metal_hk_flat_prefill_required_headroom(kMaxSz - kMetalHkFlatPrefillHeadroomMarginBytes + 1) == kMaxSz);
        CHECK(metal_hk_flat_prefill_required_headroom(kMaxSz) == kMaxSz);

        auto in_max = make_valid_nvfp4(65536);
        in_max.current_kv_bytes = kMaxSz;   // > projected -> additional == 0 without underflow
        in_max.reclaimable_headroom_bytes = 0;
        CHECK(metal_hk_flat_prefill_eligible(in_max).eligible);

        // Case B text prompt (20K, additional_kv_bytes == 0) with reclaimable_headroom_bytes == 0 -> allowed.
        auto in_case_b = make_valid_nvfp4(20480);
        in_case_b.current_kv_bytes = size_t(22528) * kQwen4Nvfp4RowBytes;
        in_case_b.reclaimable_headroom_bytes = 0;
        const auto r_case_b = metal_hk_flat_prefill_eligible(in_case_b);
        CHECK(r_case_b.eligible);
        CHECK(r_case_b.target_rows == 22528);
        CHECK_STR(r_case_b.reason, "ok");
    }
}

void test_24g_q8_200k_ram_tier_boundaries() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto make_q8 = [](int64_t end, uint64_t host_ram_bytes) {
        auto in = make_valid_nvfp4(end);
        in.kv_fmt = MetalHkFlatKvFmt::kQ8_0;
        in.total_kv_row_bytes = kQwen4Q8RowBytes;
        in.max_context = 262144;
        in.host_ram_bytes = host_ram_bytes;
        return in;
    };

    // 1. <= 18 GiB (0, 16 GiB, exact 18 GiB boundary): q8_0 stays strictly at 135168 rows / 1,700 MiB.
    for (uint64_t ram : {uint64_t(0), uint64_t(16) * kGiB, uint64_t(18) * kGiB}) {
        CHECK(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, ram) == kMetalHkFlatPrefillMaxRowsQ8);
        CHECK(metal_hk_flat_prefill_max_bytes(ram) == kMetalHkFlatPrefillMaxBytes);

        const auto ok_135k = metal_hk_flat_prefill_eligible(make_q8(135168, ram));
        CHECK(ok_135k.eligible);
        CHECK(ok_135k.target_rows == 135168);
        CHECK(ok_135k.projected_bytes == size_t(135168) * kQwen4Q8RowBytes);
        CHECK_STR(ok_135k.reason, "ok");

        for (int64_t over_end : {int64_t(135169), int64_t(201052)}) {
            const auto rej = metal_hk_flat_prefill_eligible(make_q8(over_end, ram));
            CHECK(!rej.eligible);
            CHECK_STR(rej.reason, "exceeds-fmt-cap");
        }

        // 1,700 MiB byte cap boundary at 131072 rows: 131072 * 13600 == 1,700 MiB exact.
        auto in_byte = make_q8(131072, ram);
        in_byte.total_kv_row_bytes = 13600;
        CHECK(metal_hk_flat_prefill_eligible(in_byte).eligible);
        in_byte.total_kv_row_bytes = 13601;
        const auto rej_byte = metal_hk_flat_prefill_eligible(in_byte);
        CHECK(!rej_byte.eligible);
        CHECK_STR(rej_byte.reason, "exceeds-byte-cap");
    }

    // 2. > 18 GiB (exact 18 GiB + 1 byte and 24 GiB): q8_0 unlocks 212992 rows / 2,560 MiB;
    //    256K stays rejected; kFp16 is NOT extrapolated; byte cap and VRAM headroom remain enforced.
    for (uint64_t ram : {uint64_t(18) * kGiB + 1, uint64_t(24) * kGiB}) {
        CHECK(metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt::kQ8_0, ram) == kMetalHkFlatPrefillMaxRowsQ8_24G);
        CHECK(metal_hk_flat_prefill_max_bytes(ram) == kMetalHkFlatPrefillMaxBytes_24G);

        // 200K q8_0 (end=201052 -> target_rows=204800, projected=204800*11968 = 2337.5 MiB <= 2560 MiB).
        const auto r200k = metal_hk_flat_prefill_eligible(make_q8(201052, ram));
        CHECK(r200k.eligible);
        CHECK(r200k.target_rows == 204800);
        CHECK(r200k.projected_bytes == size_t(204800) * kQwen4Q8RowBytes);
        CHECK(r200k.projected_bytes <= kMetalHkFlatPrefillMaxBytes_24G);
        CHECK_STR(r200k.reason, "ok");

        // Exact 24G q8_0 ceiling (end=212992 -> target_rows=212992, projected=212992*11968 = 2431 MiB <= 2560 MiB).
        const auto r212k = metal_hk_flat_prefill_eligible(make_q8(212992, ram));
        CHECK(r212k.eligible);
        CHECK(r212k.target_rows == 212992);
        CHECK(r212k.projected_bytes == size_t(212992) * kQwen4Q8RowBytes);
        CHECK(r212k.projected_bytes <= kMetalHkFlatPrefillMaxBytes_24G);
        CHECK_STR(r212k.reason, "ok");

        // Above 212992 (including 256K): rejected with exceeds-fmt-cap.
        for (int64_t over_end : {int64_t(212993), int64_t(262144)}) {
            const auto rej = metal_hk_flat_prefill_eligible(make_q8(over_end, ram));
            CHECK(!rej.eligible);
            CHECK_STR(rej.reason, "exceeds-fmt-cap");
        }

        // Large row bytes > 2,560 MiB ceiling rejected with exceeds-byte-cap.
        {
            auto in_big = make_q8(204800, ram);
            in_big.total_kv_row_bytes = 13107;   // 204800 * 13107 = 2,684,313,600 <= 2,684,354,560 (2560 MiB)
            CHECK(metal_hk_flat_prefill_eligible(in_big).eligible);
            in_big.total_kv_row_bytes = 13108;   // 204800 * 13108 = 2,684,518,400 > 2560 MiB
            const auto rej = metal_hk_flat_prefill_eligible(in_big);
            CHECK(!rej.eligible);
            CHECK(rej.target_rows == 204800);
            CHECK(rej.projected_bytes == size_t(204800) * 13108);
            CHECK_STR(rej.reason, "exceeds-byte-cap");
        }

        // kFp16 keeps exact 69632 cap on 24 GiB (zero extrapolation).
        {
            auto in_fp16 = make_valid_nvfp4(69632);
            in_fp16.kv_fmt = MetalHkFlatKvFmt::kFp16;
            in_fp16.total_kv_row_bytes = kQwen4Fp16RowBytes;
            in_fp16.host_ram_bytes = ram;
            CHECK(metal_hk_flat_prefill_eligible(in_fp16).eligible);

            in_fp16.end = 69633;
            const auto rej = metal_hk_flat_prefill_eligible(in_fp16);
            CHECK(!rej.eligible);
            CHECK_STR(rej.reason, "exceeds-fmt-cap");
        }

        // kNvfp4 keeps exact 270336 cap on 24 GiB.
        {
            auto in_nv = make_valid_nvfp4(270336);
            in_nv.max_context = 524288;
            in_nv.host_ram_bytes = ram;
            CHECK(metal_hk_flat_prefill_eligible(in_nv).eligible);

            in_nv.end = 270337;
            const auto rej = metal_hk_flat_prefill_eligible(in_nv);
            CHECK(!rej.eligible);
            CHECK_STR(rej.reason, "exceeds-fmt-cap");
        }

        // Insufficient reclaimable_headroom_bytes on 24 GiB 200K q8_0 still fails closed.
        {
            auto in_hr = make_q8(201052, ram);
            in_hr.current_kv_bytes = size_t(22528) * kQwen4Q8RowBytes;
            const size_t projected = size_t(204800) * kQwen4Q8RowBytes;
            const size_t additional = projected - in_hr.current_kv_bytes;
            const size_t required = additional + kMetalHkFlatPrefillHeadroomMarginBytes;

            in_hr.reclaimable_headroom_bytes = required - 1;
            const auto rej = metal_hk_flat_prefill_eligible(in_hr);
            CHECK(!rej.eligible);
            CHECK(rej.target_rows == 204800);
            CHECK(rej.projected_bytes == projected);
            CHECK_STR(rej.reason, "insufficient-vram-headroom");

            in_hr.reclaimable_headroom_bytes = required;
            const auto ok = metal_hk_flat_prefill_eligible(in_hr);
            CHECK(ok.eligible);
            CHECK(ok.target_rows == 204800);
            CHECK(ok.projected_bytes == projected);
            CHECK_STR(ok.reason, "ok");
        }
    }
}

void test_warm_prefix_eligibility() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    auto check_reject = [](MetalHkFlatPrefillEligibilityInput in, const char* expected_reason) {
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(!res.eligible);
        CHECK_STR(res.reason, expected_reason);
    };

    // 1. Positive warm-prefix eligibility cases.
    // (a) Un-wrapped warm prefix: pos=2048, draft_pos=2048, end=65559 -> target_rows=69632.
    {
        auto in = make_valid_nvfp4(65559);
        in.pos = 2048;
        in.draft_pos = 2048;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 69632);
        CHECK(res.projected_bytes == size_t(69632) * kQwen4Nvfp4RowBytes);
        CHECK_STR(res.reason, "ok");
    }
    // (b) Exact ring boundary + exact min new rows (Case B: end <= kv_resident=22528).
    {
        auto in = make_valid_nvfp4(20480);
        in.pos = 4096;
        in.draft_pos = 4096;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 22528);
        CHECK(res.projected_bytes == size_t(22528) * kQwen4Nvfp4RowBytes);
        CHECK_STR(res.reason, "ok");
    }
    // (c) Wrapped warm prefix: pos=16384, draft_pos=16384, end=65536.
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 16384;
        in.draft_pos = 16384;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 65536);
        CHECK(res.projected_bytes == size_t(65536) * kQwen4Nvfp4RowBytes);
        CHECK_STR(res.reason, "ok");
    }
    // (d) Draft gap: pos=2048, draft_pos=0, end=65559.
    {
        auto in = make_valid_nvfp4(65559);
        in.pos = 2048;
        in.draft_pos = 0;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 69632);
        CHECK_STR(res.reason, "ok");
    }
    // (e) 24 GiB q8_0 wrapped warm prefix: pos=32768, draft_pos=32768, end=201052.
    {
        auto in = make_valid_nvfp4(201052);
        in.kv_fmt = MetalHkFlatKvFmt::kQ8_0;
        in.total_kv_row_bytes = kQwen4Q8RowBytes;
        in.host_ram_bytes = 24 * kGiB;
        in.pos = 32768;
        in.draft_pos = 32768;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 204800);
        CHECK(res.projected_bytes == size_t(204800) * kQwen4Q8RowBytes);
        CHECK_STR(res.reason, "ok");
    }

    // 2. Fail-closed invalid-pos negative guards.
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = -1;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.draft_pos = -1;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 0;
        in.draft_pos = 1;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 2048;
        in.draft_pos = 2049;
        check_reject(in, "invalid-pos");
    }
    {
        auto in = make_valid_nvfp4(32768);
        in.pos = 65536;
        in.draft_pos = 65536;
        check_reject(in, "invalid-pos");
    }

    // 3. below-min-rows checks and exact boundary (end - pos == kMetalHkFlatPrefillMinRows).
    {
        auto in = make_valid_nvfp4(0);
        in.pos = 0;
        in.draft_pos = 0;
        check_reject(in, "below-min-rows");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 65536;
        in.draft_pos = 65536;
        check_reject(in, "below-min-rows");
    }
    {
        auto in = make_valid_nvfp4(65600);
        in.pos = 65536;
        in.draft_pos = 65536;
        check_reject(in, "below-min-rows");
    }
    {
        auto in = make_valid_nvfp4(18431);
        in.pos = 2048;
        in.draft_pos = 2048;
        check_reject(in, "below-min-rows");
    }
    {
        auto in = make_valid_nvfp4(18432);
        in.pos = 2048;
        in.draft_pos = 2048;
        const auto res = metal_hk_flat_prefill_eligible(in);
        CHECK(res.eligible);
        CHECK(res.target_rows == 22528);
        CHECK_STR(res.reason, "ok");
    }

    // 4. Existing guards still fail closed with warm prefix (pos=2048).
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 2048;
        in.draft_pos = 2048;
        in.env_enabled = false;
        check_reject(in, "disabled");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 2048;
        in.draft_pos = 2048;
        in.batch = 2;
        check_reject(in, "requires-solo");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 2048;
        in.draft_pos = 2048;
        in.n_seqs = 2;
        check_reject(in, "requires-solo");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 2048;
        in.draft_pos = 2048;
        in.current_kv_bytes = size_t(22528) * kQwen4Nvfp4RowBytes;
        const size_t projected = size_t(65536) * kQwen4Nvfp4RowBytes;
        const size_t required = (projected - in.current_kv_bytes) + kMetalHkFlatPrefillHeadroomMarginBytes;
        in.reclaimable_headroom_bytes = required - 1;
        check_reject(in, "insufficient-vram-headroom");
        in.reclaimable_headroom_bytes = required;
        const auto ok = metal_hk_flat_prefill_eligible(in);
        CHECK(ok.eligible);
        CHECK_STR(ok.reason, "ok");
    }
}

void test_warm_prefix_hydrate_and_rollback_helpers() {
    const int64_t live_vals[] = {-1, 0, 1, 2048, 4096, 4097, 16384, 65536};
    const int64_t ring_vals[] = {0, 4096};
    for (int64_t live : live_vals) {
        for (int64_t ring : ring_vals) {
            for (int draft_i = 0; draft_i < 2; ++draft_i) {
                const bool is_draft = (draft_i != 0);
                const bool expect_hydrate = (ring > 0 && live > 0 && (live > ring || is_draft));
                CHECK(metal_hk_flat_prefix_needs_cold_hydrate(live, ring, is_draft) == expect_hydrate);
                if (!is_draft) {
                    CHECK(metal_hk_flat_prefix_needs_cold_hydrate(live, ring) == expect_hydrate);
                }
                if (expect_hydrate) {
                    const int64_t r_lo = std::max<int64_t>(0, live - ring);
                    CHECK(r_lo >= 0 && r_lo < live);
                    if (live <= ring) {
                        CHECK(is_draft);
                        CHECK(r_lo == 0);
                    } else {
                        CHECK(r_lo == live - ring);
                    }
                }
                for (int dc_i = 0; dc_i < 2; ++dc_i) {
                    const bool dump_cold = (dc_i != 0);
                    const bool expect_copy = (live > 0 && ring > 0 && (dump_cold || (!is_draft && live <= ring)));
                    CHECK(metal_hk_flat_shrink_should_copy_ring(dump_cold, live, ring, is_draft) == expect_copy);
                    if (!is_draft) {
                        CHECK(metal_hk_flat_shrink_should_copy_ring(dump_cold, live, ring) == expect_copy);
                    }
                }
            }
        }
    }

    // Explicit draft-layer speculative wrap checks for live_rows in [1..4096] vs live_rows == 0:
    // draft layer must always hydrate from cold store and never copy GPU ring back on dump_cold=false rollback,
    // while trunk layer (is_draft=false) skips cold hydrate and preserves [0, live_rows) in RAM.
    CHECK(!metal_hk_flat_prefix_needs_cold_hydrate(0, 4096, /*is_draft=*/true));
    CHECK(!metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/false, 0, 4096, /*is_draft=*/true));
    CHECK(!metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/true, 0, 4096, /*is_draft=*/true));
    for (int64_t live : {int64_t(1), int64_t(2048), int64_t(4095), int64_t(4096)}) {
        CHECK(metal_hk_flat_prefix_needs_cold_hydrate(live, 4096, /*is_draft=*/true));
        CHECK(!metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/false, live, 4096, /*is_draft=*/true));
        CHECK(metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/true, live, 4096, /*is_draft=*/true));
        CHECK(std::max<int64_t>(0, live - 4096) == 0);

        CHECK(!metal_hk_flat_prefix_needs_cold_hydrate(live, 4096, /*is_draft=*/false));
        CHECK(metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/false, live, 4096, /*is_draft=*/false));
    }

    // In-memory rollback copy verification (live_rows=2048, ring=4096, dump_cold=false):
    // proves un-wrapped [0, 2048) is copied byte-for-byte intact back into resident buffer on rollback.
    {
        constexpr int64_t kLive = 2048;
        constexpr int64_t kRing = 4096;
        constexpr int64_t kResident = 22528;
        constexpr int64_t kFlat = 69632;
        constexpr size_t kRowBytes = 16;

        CHECK(!metal_hk_flat_prefix_needs_cold_hydrate(kLive, kRing));
        CHECK(metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/false, kLive, kRing));

        std::vector<uint8_t> grown_flat((size_t) kFlat * kRowBytes, 0xEE);
        for (int64_t r = 0; r < kLive; ++r) {
            uint64_t lo = static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL ^ 0xCAFEBABE12345678ULL;
            uint64_t hi = ~lo + static_cast<uint64_t>(r);
            std::memcpy(grown_flat.data() + (size_t) r * kRowBytes, &lo, 8);
            std::memcpy(grown_flat.data() + (size_t) r * kRowBytes + 8, &hi, 8);
        }

        const MetalHkRingCopyPlan plan = metal_hk_plan_ring_seed(kLive, kRing);
        CHECK(plan.count == 1);
        CHECK(plan.spans[0].src_row0 == 0 && plan.spans[0].dst_row0 == 0 && plan.spans[0].n_rows == kLive);

        std::vector<uint8_t> shrunk_resident((size_t) kResident * kRowBytes, 0x00);
        if (metal_hk_flat_shrink_should_copy_ring(/*dump_cold=*/false, kLive, kRing) && plan.count > 0) {
            for (int si = 0; si < plan.count; ++si) {
                const auto& sp = plan.spans[si];
                std::memcpy(shrunk_resident.data() + (size_t) sp.dst_row0 * kRowBytes,
                            grown_flat.data() + (size_t) sp.src_row0 * kRowBytes,
                            (size_t) sp.n_rows * kRowBytes);
            }
        }
        CHECK(std::memcmp(shrunk_resident.data(), grown_flat.data(), (size_t) kLive * kRowBytes) == 0);
        // Verify untouched tail bytes in shrunk_resident remain zero (no over-copy).
        for (size_t i = (size_t) kLive * kRowBytes; i < (size_t) kRing * kRowBytes; ++i) {
            CHECK(shrunk_resident[i] == 0x00);
        }
    }
}

}   // namespace

int main() {
    test_env_parser();
    test_env_parser_length_boundary();
    test_env_resolver_tri_state();
    test_target_rows();
    test_eligibility_valid_cases();
    test_eligibility_fail_closed_guards();
    test_warm_prefix_eligibility();
    test_warm_prefix_hydrate_and_rollback_helpers();
    test_24g_q8_200k_ram_tier_boundaries();
    test_vision_released_state_transitions();
    test_elastic_vision_and_headroom_eligibility();
    test_reclaimable_headroom_calculator();
    test_ring_seed_planner();
    test_restore_clear_during_flat_prefill();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_metal_hk_flat_prefill_test: FAILED (%d / %d checks)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_metal_hk_flat_prefill_test: PASSED (%d checks)\n", g_checks);
    return 0;
}
