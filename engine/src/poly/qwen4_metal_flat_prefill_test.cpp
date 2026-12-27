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
static_assert(metal_hk_flat_prefill_target_rows(262041, 4096, 262144) == 262144);
static_assert(metal_hk_plan_ring_seed(262041, 4096).count == 2);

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
    // 6. Cold-start guards (Turn-2 append / resumed prefix cache / non-zero draft_pos).
    {
        auto in = make_valid_nvfp4(65536);
        in.pos = 4096;
        check_reject(in, "non-cold-pos");
    }
    {
        auto in = make_valid_nvfp4(65536);
        in.draft_pos = 1;
        check_reject(in, "non-cold-pos");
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

}   // namespace

int main() {
    test_env_parser();
    test_env_parser_length_boundary();
    test_target_rows();
    test_eligibility_valid_cases();
    test_eligibility_fail_closed_guards();
    test_ring_seed_planner();
    test_restore_clear_during_flat_prefill();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_metal_hk_flat_prefill_test: FAILED (%d / %d checks)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_metal_hk_flat_prefill_test: PASSED (%d checks)\n", g_checks);
    return 0;
}
