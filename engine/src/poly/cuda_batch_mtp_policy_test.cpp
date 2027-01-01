#include "cuda_batch_mtp_policy.hpp"
#include "cuda_hw_topo.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

using strata::poly::compute_cuda_batch_mtp_k;
using strata::poly::cuda_batch_mtp_alloc_rows;
using strata::poly::cuda_batch_mtp_wide_defer_graph_capture;
using strata::poly::cuda_batch_mtp_wide_enabled;
using strata::poly::cuda_batch_mtp_wide_override;
using strata::poly::cuda_batch_mtp_wide_reset_env_cache_for_test;
using strata::poly::cuda_gdn_zero_copy_snap_needed;
using strata::poly::CudaBatchMtpConfig;
using strata::poly::CudaBatchMtpMode;
using strata::poly::next_keep_multi_draft_chunk;
using strata::poly::parse_cuda_batch_mtp_k_env;
using strata::poly::parse_cuda_batch_mtp_wide_env;
using strata::poly::prune_deferred_gkey_hits;
using strata::poly::resolve_cuda_batch_mtp_config;
using strata::poly::resolve_cuda_batch_mtp_wide_enabled;

namespace {

int g_failures = 0;

void check_eq(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %d, want %d\n", name, got, want);
        ++g_failures;
    }
}

void check_cfg(const char* name, CudaBatchMtpConfig got, CudaBatchMtpMode want_mode, int want_k) {
    if (got.mode != want_mode || got.fixed_k != want_k) {
        std::fprintf(stderr, "FAIL %s: got {mode=%d, fixed_k=%d}, want {mode=%d, fixed_k=%d}\n", name,
                     static_cast<int>(got.mode), got.fixed_k, static_cast<int>(want_mode), want_k);
        ++g_failures;
    }
}

constexpr CudaBatchMtpConfig kOffCfg{CudaBatchMtpMode::kOff, 1};
constexpr CudaBatchMtpConfig kFixed2Cfg{CudaBatchMtpMode::kFixed, 2};
constexpr CudaBatchMtpConfig kFixed3Cfg{CudaBatchMtpMode::kFixed, 3};
constexpr CudaBatchMtpConfig kAutoCfg{CudaBatchMtpMode::kAuto, 3};

constexpr bool is_allowed_bucket(int b) noexcept {
    constexpr int kBuckets[] = {32, 24, 16, 12, 8, 6, 4, 3, 2, 1};
    for (int x : kBuckets) {
        if (x == b) return true;
    }
    return false;
}

constexpr bool is_allowed_wide_bucket(int b) noexcept {
    constexpr int kBuckets[] = {64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1};
    for (int x : kBuckets) {
        if (x == b) return true;
    }
    return false;
}

}  // namespace

// ---- Compile-time checks ----

// Default-OFF and env parsing.
static_assert(!kOffCfg.enabled());
static_assert(kFixed2Cfg.enabled());
static_assert(kFixed3Cfg.enabled());
static_assert(kAutoCfg.enabled());

static_assert(parse_cuda_batch_mtp_k_env(nullptr).mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("   \t\r\n ").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("0").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("1").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("2").mode == CudaBatchMtpMode::kFixed);
static_assert(parse_cuda_batch_mtp_k_env("2").fixed_k == 2);
static_assert(parse_cuda_batch_mtp_k_env("3").mode == CudaBatchMtpMode::kFixed);
static_assert(parse_cuda_batch_mtp_k_env("3").fixed_k == 3);
static_assert(parse_cuda_batch_mtp_k_env("auto").mode == CudaBatchMtpMode::kAuto);
static_assert(parse_cuda_batch_mtp_k_env("auto").fixed_k == 3);
static_assert(parse_cuda_batch_mtp_k_env("  AuTo\t\n").mode == CudaBatchMtpMode::kAuto);
static_assert(parse_cuda_batch_mtp_k_env("4").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("-1").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("+2").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("2x").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("on").mode == CudaBatchMtpMode::kOff);
static_assert(parse_cuda_batch_mtp_k_env("99999999999999999999999999").mode == CudaBatchMtpMode::kOff);

// STRATA_CUDA_AUTOTUNE=0 instant rollback & tri-state tier default.
static_assert(resolve_cuda_batch_mtp_config("3", false).mode == CudaBatchMtpMode::kOff);
static_assert(resolve_cuda_batch_mtp_config("auto", false).mode == CudaBatchMtpMode::kOff);
static_assert(resolve_cuda_batch_mtp_config(nullptr, false, 2).mode == CudaBatchMtpMode::kOff);
static_assert(resolve_cuda_batch_mtp_config(nullptr, true, 2).mode == CudaBatchMtpMode::kAuto);
static_assert(resolve_cuda_batch_mtp_config("   ", true, 2).mode == CudaBatchMtpMode::kAuto);
static_assert(resolve_cuda_batch_mtp_config("0", true, 2).mode == CudaBatchMtpMode::kOff);
static_assert(resolve_cuda_batch_mtp_config("1", true, 2).mode == CudaBatchMtpMode::kOff);
static_assert(resolve_cuda_batch_mtp_config("2", true, 2).mode == CudaBatchMtpMode::kFixed);
static_assert(resolve_cuda_batch_mtp_config("2", true, 2).fixed_k == 2);
static_assert(resolve_cuda_batch_mtp_config("2", true).mode == CudaBatchMtpMode::kFixed);
static_assert(resolve_cuda_batch_mtp_config("auto", true).mode == CudaBatchMtpMode::kAuto);

// compute_cuda_batch_mtp_k: kOff always 0.
static_assert(compute_cuda_batch_mtp_k(kOffCfg, 4, 64) == 0);
static_assert(compute_cuda_batch_mtp_k(kOffCfg, 16, 64) == 0);

// compute_cuda_batch_mtp_k: kFixed(2|3) and tight row_budget.
static_assert(compute_cuda_batch_mtp_k(kFixed2Cfg, 4, 64) == 2);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 4, 64) == 3);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 16, 64) == 3);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 16, 48) == 2);   // 48/16 - 1 = 2
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 16, 32) == 0);   // 32/16 - 1 = 1 -> legacy K=1 (0)
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 17, 64) == 0);   // >16 slots -> 0
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 0, 64) == 0);    // <1 slot -> 0

// compute_cuda_batch_mtp_k: kAuto ladder (C<=4 -> 3, 5<=C<=8 -> 2, C>8 -> 0).
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 1, 64) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 4, 64) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 5, 64) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 8, 64) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 9, 64) == 0);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 16, 64) == 0);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 17, 64) == 0);

// cuda_batch_mtp_alloc_rows: 0 when off, capped at 24 for kAuto (< kStageRows=32) and 48/64 for kFixed.
static_assert(cuda_batch_mtp_alloc_rows(kOffCfg, 16, 2048) == 0);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 0, 2048) == 0);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 0) == 0);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 4, 2048) == 16);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 8, 2048) == 24);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 2048) == 24);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 64, 2048) == 24);
static_assert(cuda_batch_mtp_alloc_rows(kFixed2Cfg, 4, 2048) == 12);
static_assert(cuda_batch_mtp_alloc_rows(kFixed2Cfg, 8, 2048) == 24);
static_assert(cuda_batch_mtp_alloc_rows(kFixed2Cfg, 16, 2048) == 48);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 4, 2048) == 16);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 7, 2048) == 28);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 8, 2048) == 32);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 16, 2048) == 64);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 64, 2048) == 64);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 16, 32) == 32);

// cuda_gdn_zero_copy_snap_needed: skipped when RO-verify batch MTP covers opt_batch (C=4,8 with auto/k=2/k=3).
static_assert(!cuda_gdn_zero_copy_snap_needed(kAutoCfg, 4, 2048));
static_assert(!cuda_gdn_zero_copy_snap_needed(kAutoCfg, 8, 2048));
static_assert(!cuda_gdn_zero_copy_snap_needed(kFixed2Cfg, 4, 2048));
static_assert(!cuda_gdn_zero_copy_snap_needed(kFixed2Cfg, 8, 2048));
static_assert(!cuda_gdn_zero_copy_snap_needed(kFixed3Cfg, 4, 2048));
static_assert(!cuda_gdn_zero_copy_snap_needed(kFixed3Cfg, 8, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kAutoCfg, 16, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kAutoCfg, 64, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kOffCfg, 4, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kOffCfg, 8, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(resolve_cuda_batch_mtp_config("auto", false), 4, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(resolve_cuda_batch_mtp_config("3", false), 8, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kAutoCfg, 0, 2048));
static_assert(cuda_gdn_zero_copy_snap_needed(kAutoCfg, 4, 0));

// next_keep_multi_draft_chunk edge values.
static_assert(next_keep_multi_draft_chunk(-5) == 0);
static_assert(next_keep_multi_draft_chunk(0) == 0);
static_assert(next_keep_multi_draft_chunk(1) == 1);
static_assert(next_keep_multi_draft_chunk(5) == 4);
static_assert(next_keep_multi_draft_chunk(7) == 6);
static_assert(next_keep_multi_draft_chunk(23) == 16);
static_assert(next_keep_multi_draft_chunk(31) == 24);
static_assert(next_keep_multi_draft_chunk(32) == 32);
static_assert(next_keep_multi_draft_chunk(48) == 32);
static_assert(next_keep_multi_draft_chunk(64) == 32);

// Wide Batch-MTP (STRATA_CUDA_BATCH_MTP_WIDE=1) env parser, autotune rollback, and wide C=16..64 policy.
static_assert(!parse_cuda_batch_mtp_wide_env(nullptr));
static_assert(!parse_cuda_batch_mtp_wide_env(""));
static_assert(!parse_cuda_batch_mtp_wide_env("0"));
static_assert(parse_cuda_batch_mtp_wide_env("1"));
static_assert(!parse_cuda_batch_mtp_wide_env("2"));
static_assert(!parse_cuda_batch_mtp_wide_env("10"));
static_assert(!parse_cuda_batch_mtp_wide_env("true"));
static_assert(!resolve_cuda_batch_mtp_wide_enabled("1", false));
static_assert(resolve_cuda_batch_mtp_wide_enabled("1", true));
static_assert(!resolve_cuda_batch_mtp_wide_enabled("0", true));
static_assert(resolve_cuda_batch_mtp_wide_enabled(nullptr, true, true));
static_assert(resolve_cuda_batch_mtp_wide_enabled("", true, true));
static_assert(!resolve_cuda_batch_mtp_wide_enabled("0", true, true));
static_assert(!resolve_cuda_batch_mtp_wide_enabled(nullptr, false, true));

static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 1, 256, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 16, 64, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 16, 48, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 17, 256, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 32, 256, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 32, 128, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 32, 96, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 33, 256, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 48, 256, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 64, 192, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 64, 256, 64, true) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 64, 128, 64, true) == 0);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 65, 256, 64, true) == 0);
// Non-NVFP4 (wide_auto_nvfp4=false) NEVER pushes auto beyond C<=8 even with max_slots=64!
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 8, 256, 64, false) == 2);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 9, 256, 64, false) == 0);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 16, 256, 64, false) == 0);
static_assert(compute_cuda_batch_mtp_k(kAutoCfg, 64, 256, 64, false) == 0);
// Fixed K=2|3 with wide max_slots=64.
static_assert(compute_cuda_batch_mtp_k(kFixed2Cfg, 64, 192, 64, false) == 2);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 64, 256, 64, false) == 3);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 64, 256, 64, true) == 3);
static_assert(compute_cuda_batch_mtp_k(kFixed3Cfg, 64, 192, 64, false) == 2);

static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 2048, 64, 256, true) == 64);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 32, 2048, 64, 256, true) == 128);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 64, 2048, 64, 192, true) == 192);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 64, 2048, 64, 256, true) == 192);
static_assert(cuda_batch_mtp_alloc_rows(kAutoCfg, 64, 2048, 64, 256, false) == 24);
static_assert(cuda_batch_mtp_alloc_rows(kFixed2Cfg, 64, 2048, 64, 256, false) == 192);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 64, 2048, 64, 256, false) == 256);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 64, 2048, 64, 256, true) == 256);
static_assert(cuda_batch_mtp_alloc_rows(kFixed3Cfg, 64, 2048, 64, 128, false) == 128);

static_assert(next_keep_multi_draft_chunk(48, 64) == 48);
static_assert(next_keep_multi_draft_chunk(64, 64) == 64);
static_assert(next_keep_multi_draft_chunk(100, 64) == 64);
static_assert(next_keep_multi_draft_chunk(47, 64) == 32);

int main() {
    // 1. parse_cuda_batch_mtp_k_env
    check_cfg("parse null", parse_cuda_batch_mtp_k_env(nullptr), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse empty", parse_cuda_batch_mtp_k_env(""), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse whitespace", parse_cuda_batch_mtp_k_env(" \t\r\n "), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 0", parse_cuda_batch_mtp_k_env("0"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 1", parse_cuda_batch_mtp_k_env("1"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 2", parse_cuda_batch_mtp_k_env("2"), CudaBatchMtpMode::kFixed, 2);
    check_cfg("parse 3", parse_cuda_batch_mtp_k_env("3"), CudaBatchMtpMode::kFixed, 3);
    check_cfg("parse trim 2", parse_cuda_batch_mtp_k_env("  2\t"), CudaBatchMtpMode::kFixed, 2);
    check_cfg("parse trim 3", parse_cuda_batch_mtp_k_env("\n 3 \r"), CudaBatchMtpMode::kFixed, 3);
    check_cfg("parse auto", parse_cuda_batch_mtp_k_env("auto"), CudaBatchMtpMode::kAuto, 3);
    check_cfg("parse AUTO", parse_cuda_batch_mtp_k_env("AUTO"), CudaBatchMtpMode::kAuto, 3);
    check_cfg("parse Auto trimmed", parse_cuda_batch_mtp_k_env("\t Auto \r\n"), CudaBatchMtpMode::kAuto, 3);
    check_cfg("parse 4 fail closed", parse_cuda_batch_mtp_k_env("4"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 99 fail closed", parse_cuda_batch_mtp_k_env("99"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse -1 fail closed", parse_cuda_batch_mtp_k_env("-1"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse -2 fail closed", parse_cuda_batch_mtp_k_env("-2"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse +2 fail closed", parse_cuda_batch_mtp_k_env("+2"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse +3 fail closed", parse_cuda_batch_mtp_k_env("+3"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 2x fail closed", parse_cuda_batch_mtp_k_env("2x"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 0x2 fail closed", parse_cuda_batch_mtp_k_env("0x2"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse on fail closed", parse_cuda_batch_mtp_k_env("on"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse auto2 fail closed", parse_cuda_batch_mtp_k_env("auto2"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse 2 3 fail closed", parse_cuda_batch_mtp_k_env("2 3"), CudaBatchMtpMode::kOff, 1);
    check_cfg("parse overflow fail closed", parse_cuda_batch_mtp_k_env("99999999999999999999999999"),
              CudaBatchMtpMode::kOff, 1);
    check_cfg("parse llong_max+1 fail closed", parse_cuda_batch_mtp_k_env("9223372036854775808"),
              CudaBatchMtpMode::kOff, 1);

    // 2. resolve_cuda_batch_mtp_config (autotune rollback)
    check_cfg("resolve autotune=0 blocks 2", resolve_cuda_batch_mtp_config("2", false), CudaBatchMtpMode::kOff, 1);
    check_cfg("resolve autotune=0 blocks 3", resolve_cuda_batch_mtp_config("3", false), CudaBatchMtpMode::kOff, 1);
    check_cfg("resolve autotune=0 blocks auto", resolve_cuda_batch_mtp_config("auto", false),
              CudaBatchMtpMode::kOff, 1);
    check_cfg("resolve autotune=1 unset", resolve_cuda_batch_mtp_config(nullptr, true), CudaBatchMtpMode::kOff, 1);
    check_cfg("resolve autotune=1 k=2", resolve_cuda_batch_mtp_config("2", true), CudaBatchMtpMode::kFixed, 2);
    check_cfg("resolve autotune=1 k=3", resolve_cuda_batch_mtp_config("3", true), CudaBatchMtpMode::kFixed, 3);
    check_cfg("resolve autotune=1 auto", resolve_cuda_batch_mtp_config("auto", true), CudaBatchMtpMode::kAuto, 3);

    // 3. compute_cuda_batch_mtp_k matrix across C x mode x row_budget
    const int kSlots[] = {0, 1, 2, 4, 5, 8, 9, 16, 17, 32, 64};
    for (int c : kSlots) {
        const bool in_range = (c >= 1 && c <= 16);
        check_eq("kOff budget=64", compute_cuda_batch_mtp_k(kOffCfg, c, 64), 0);
        check_eq("kFixed2 budget=64", compute_cuda_batch_mtp_k(kFixed2Cfg, c, 64), in_range ? 2 : 0);
        check_eq("kFixed3 budget=64", compute_cuda_batch_mtp_k(kFixed3Cfg, c, 64), in_range ? 3 : 0);

        int want_auto = 0;
        if (in_range) {
            if (c <= 4) want_auto = 3;
            else if (c <= 8) want_auto = 2;
        }
        check_eq("kAuto budget=64", compute_cuda_batch_mtp_k(kAutoCfg, c, 64), want_auto);

        // Tight row_budget = 31 (non-r64 path)
        int want_f3_31 = 0;
        if (in_range) {
            const int mk = (31 / c) - 1;
            want_f3_31 = (mk >= 2) ? (mk > 3 ? 3 : mk) : 0;
        }
        check_eq("kFixed3 budget=31", compute_cuda_batch_mtp_k(kFixed3Cfg, c, 31), want_f3_31);

        int want_auto_31 = 0;
        if (want_auto >= 2) {
            const int mk = (31 / c) - 1;
            const int eff = mk < want_auto ? mk : want_auto;
            want_auto_31 = eff >= 2 ? eff : 0;
        }
        check_eq("kAuto budget=31", compute_cuda_batch_mtp_k(kAutoCfg, c, 31), want_auto_31);

        // Tight row_budget = 24 (auto max alloc)
        int want_auto_24 = 0;
        if (want_auto >= 2) {
            const int mk = (24 / c) - 1;
            const int eff = mk < want_auto ? mk : want_auto;
            want_auto_24 = eff >= 2 ? eff : 0;
        }
        check_eq("kAuto budget=24", compute_cuda_batch_mtp_k(kAutoCfg, c, 24), want_auto_24);

        // Degenerate row_budget < c
        check_eq("kFixed3 budget=c-1", compute_cuda_batch_mtp_k(kFixed3Cfg, c, c - 1), 0);
        check_eq("kAuto budget=0", compute_cuda_batch_mtp_k(kAutoCfg, c, 0), 0);
    }

    // 4. cuda_batch_mtp_alloc_rows
    check_eq("alloc off", cuda_batch_mtp_alloc_rows(kOffCfg, 16, 2048), 0);
    check_eq("alloc batch=0", cuda_batch_mtp_alloc_rows(kAutoCfg, 0, 2048), 0);
    check_eq("alloc rows=0", cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 0), 0);
    check_eq("alloc auto batch=1", cuda_batch_mtp_alloc_rows(kAutoCfg, 1, 2048), 4);
    check_eq("alloc auto batch=4", cuda_batch_mtp_alloc_rows(kAutoCfg, 4, 2048), 16);
    check_eq("alloc auto batch=8", cuda_batch_mtp_alloc_rows(kAutoCfg, 8, 2048), 24);
    check_eq("alloc auto batch=16", cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 2048), 24);
    check_eq("alloc auto batch=64", cuda_batch_mtp_alloc_rows(kAutoCfg, 64, 2048), 24);
    check_eq("alloc fixed2 batch=4", cuda_batch_mtp_alloc_rows(kFixed2Cfg, 4, 2048), 12);
    check_eq("alloc fixed2 batch=8", cuda_batch_mtp_alloc_rows(kFixed2Cfg, 8, 2048), 24);
    check_eq("alloc fixed2 batch=16", cuda_batch_mtp_alloc_rows(kFixed2Cfg, 16, 2048), 48);
    check_eq("alloc fixed2 batch=64", cuda_batch_mtp_alloc_rows(kFixed2Cfg, 64, 2048), 48);
    check_eq("alloc fixed3 batch=4", cuda_batch_mtp_alloc_rows(kFixed3Cfg, 4, 2048), 16);
    check_eq("alloc fixed3 batch=7", cuda_batch_mtp_alloc_rows(kFixed3Cfg, 7, 2048), 28);
    check_eq("alloc fixed3 batch=8", cuda_batch_mtp_alloc_rows(kFixed3Cfg, 8, 2048), 32);
    check_eq("alloc fixed3 batch=16", cuda_batch_mtp_alloc_rows(kFixed3Cfg, 16, 2048), 64);
    check_eq("alloc fixed3 batch=64", cuda_batch_mtp_alloc_rows(kFixed3Cfg, 64, 2048), 64);
    check_eq("alloc clamped by engine_rows", cuda_batch_mtp_alloc_rows(kAutoCfg, 16, 20), 20);

    // Consistency invariant: allocated rows always cover c * (1 + k) for every valid active_slots <= opt_batch.
    for (int opt_batch : {1, 2, 4, 7, 8, 12, 16, 32, 64}) {
        for (CudaBatchMtpConfig cfg : {kFixed2Cfg, kFixed3Cfg, kAutoCfg}) {
            const int alloc_r = cuda_batch_mtp_alloc_rows(cfg, opt_batch, 2048);
            for (int c = 1; c <= opt_batch && c <= 16; ++c) {
                const int k = compute_cuda_batch_mtp_k(cfg, c, alloc_r);
                if (k >= 2 && c * (1 + k) > alloc_r) {
                    std::fprintf(stderr, "FAIL alloc invariant: batch=%d c=%d k=%d > alloc=%d\n",
                                 opt_batch, c, k, alloc_r);
                    ++g_failures;
                }
            }
        }
    }

    // 5. next_keep_multi_draft_chunk partition sum and chunk-count bounds across n in [1..64].
    check_eq("chunk neg", next_keep_multi_draft_chunk(-1), 0);
    check_eq("chunk zero", next_keep_multi_draft_chunk(0), 0);
    for (int n = 1; n <= 64; ++n) {
        int rem = n;
        int sum = 0;
        int chunks = 0;
        while (rem > 0) {
            const int c = next_keep_multi_draft_chunk(rem);
            if (c <= 0 || c > rem || !is_allowed_bucket(c)) {
                std::fprintf(stderr, "FAIL chunk invalid: n=%d rem=%d got=%d\n", n, rem, c);
                ++g_failures;
                break;
            }
            sum += c;
            rem -= c;
            ++chunks;
        }
        if (sum != n) {
            std::fprintf(stderr, "FAIL chunk sum: n=%d sum=%d\n", n, sum);
            ++g_failures;
        }
        // Full C<=16, K<=3 store-only range (n <= 48) partitions into <= 3 chunks;
        // n in [49..64] partitions into <= 4 chunks (53, 55, 61, 63 need 4 greedy buckets).
        const int max_chunks = (n <= 48) ? 3 : 4;
        if (chunks > max_chunks) {
            std::fprintf(stderr, "FAIL chunk count: n=%d chunks=%d > %d\n", n, chunks, max_chunks);
            ++g_failures;
        }
    }

    // 6. cuda_gdn_zero_copy_snap_needed matrix
    check_eq("zc_snap auto C=4", cuda_gdn_zero_copy_snap_needed(kAutoCfg, 4, 2048) ? 1 : 0, 0);
    check_eq("zc_snap auto C=8", cuda_gdn_zero_copy_snap_needed(kAutoCfg, 8, 2048) ? 1 : 0, 0);
    check_eq("zc_snap k=2 C=4", cuda_gdn_zero_copy_snap_needed(kFixed2Cfg, 4, 2048) ? 1 : 0, 0);
    check_eq("zc_snap k=2 C=8", cuda_gdn_zero_copy_snap_needed(kFixed2Cfg, 8, 2048) ? 1 : 0, 0);
    check_eq("zc_snap k=3 C=4", cuda_gdn_zero_copy_snap_needed(kFixed3Cfg, 4, 2048) ? 1 : 0, 0);
    check_eq("zc_snap k=3 C=8", cuda_gdn_zero_copy_snap_needed(kFixed3Cfg, 8, 2048) ? 1 : 0, 0);
    check_eq("zc_snap auto C=16", cuda_gdn_zero_copy_snap_needed(kAutoCfg, 16, 2048) ? 1 : 0, 1);
    check_eq("zc_snap auto C=64", cuda_gdn_zero_copy_snap_needed(kAutoCfg, 64, 2048) ? 1 : 0, 1);
    check_eq("zc_snap off C=4", cuda_gdn_zero_copy_snap_needed(kOffCfg, 4, 2048) ? 1 : 0, 1);
    check_eq("zc_snap autotune=0 auto C=4",
             cuda_gdn_zero_copy_snap_needed(resolve_cuda_batch_mtp_config("auto", false), 4, 2048) ? 1 : 0, 1);
    check_eq("zc_snap autotune=0 k=2 C=8",
             cuda_gdn_zero_copy_snap_needed(resolve_cuda_batch_mtp_config("2", false), 8, 2048) ? 1 : 0, 1);

    // 7. Wide Batch-MTP (STRATA_CUDA_BATCH_MTP_WIDE) runtime toggle, autotune rollback, and wide invariants.
    if (std::getenv("STRATA_CUDA_BATCH_MTP_WIDE") == nullptr) {
        check_eq("wide default off", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
    }
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
    cuda_batch_mtp_wide_override(-1);
    check_eq("wide autotune=0 off", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
    strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);

    cuda_batch_mtp_wide_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    check_eq("wide override(1) on CUDA", cuda_batch_mtp_wide_enabled() ? 1 : 0, 1);
#else
    check_eq("wide always off non-CUDA", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
#endif
    cuda_batch_mtp_wide_override(0);
    check_eq("wide override(0) off", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
    cuda_batch_mtp_wide_override(-1);

    for (int opt_batch : {1, 4, 8, 16, 32, 48, 64, 96}) {
        for (int max_rows : {64, 128, 256}) {
            for (bool nvfp4 : {false, true}) {
                for (CudaBatchMtpConfig cfg : {kFixed2Cfg, kFixed3Cfg, kAutoCfg}) {
                    const int alloc_r = cuda_batch_mtp_alloc_rows(cfg, opt_batch, 2048, 64, max_rows, nvfp4);
                    for (int c = 1; c <= opt_batch && c <= 64; ++c) {
                        const int k = compute_cuda_batch_mtp_k(cfg, c, alloc_r, 64, nvfp4);
                        if (k >= 2 && c * (1 + k) > alloc_r) {
                            std::fprintf(stderr, "FAIL wide alloc invariant: batch=%d max_r=%d nv=%d c=%d k=%d > %d\n",
                                         opt_batch, max_rows, (int) nvfp4, c, k, alloc_r);
                            ++g_failures;
                        }
                    }
                }
            }
        }
    }

    for (int n = 1; n <= 256; ++n) {
        int rem = n;
        int sum = 0;
        while (rem > 0) {
            const int c = next_keep_multi_draft_chunk(rem, 64);
            if (c <= 0 || c > rem || !is_allowed_wide_bucket(c)) {
                std::fprintf(stderr, "FAIL wide chunk invalid: n=%d rem=%d got=%d\n", n, rem, c);
                ++g_failures;
                break;
            }
            sum += c;
            rem -= c;
        }
        if (sum != n) {
            std::fprintf(stderr, "FAIL wide chunk sum: n=%d sum=%d\n", n, sum);
            ++g_failures;
        }
    }

    // 7. 2-hit and 3-hit CUDA Graph capture gate + prune helper for wide indirect steps & draft rows.
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(false, true, false, 1u),
                  "0-env default OFF must never defer capture");
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(true, false, false, 1u),
                  "non-indirect key must never defer capture");
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(true, true, true, 1u),
                  "already cached graph must never defer");
    static_assert(cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 1u),
                  "1st sight of uncached indirect key defers capture under wide mode");
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 2u),
                  "2nd sight of uncached indirect key permits capture (default min_hits=2)");
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 3u),
                  "3rd+ sight permits capture");
    static_assert(cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 1u, 3u),
                  "min_hits=3 defers hit 1");
    static_assert(cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 2u, 3u),
                  "min_hits=3 defers hit 2");
    static_assert(!cuda_batch_mtp_wide_defer_graph_capture(true, true, false, 3u, 3u),
                  "min_hits=3 captures on hit 3");

    // Verify tier default wiring & STRATA_CUDA_AUTOTUNE=0 rollback for cuda_batch_mtp_wide_enabled().
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (std::getenv("STRATA_CUDA_BATCH_MTP_WIDE") == nullptr) {
        cuda_batch_mtp_wide_override(-1);
        cuda_batch_mtp_wide_reset_env_cache_for_test();
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(1);
        strata::poly::cuda_detail::CudaTierDefaults d96{};
        d96.cuda_batch_mtp_wide = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d96);
        check_eq("wide enabled via tier default", cuda_batch_mtp_wide_enabled() ? 1 : 0, 1);
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(0);
        check_eq("wide tier default rolled back by autotune=0", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
        strata::poly::cuda_detail::set_cuda_autotune_override_for_test(-1);
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        check_eq("wide off after tier reset", cuda_batch_mtp_wide_enabled() ? 1 : 0, 0);
    }
#endif

    // Verify prune_deferred_gkey_hits drops low-hit transient entries once cap is reached.
    {
        std::map<std::vector<int>, uint32_t> m;
        m[{1}] = 1u;
        m[{2}] = 2u;
        m[{3}] = 3u;
        prune_deferred_gkey_hits(m, std::vector<int>{4}, /*cap=*/3u, /*min_keep=*/3u);
        check_eq("prune keeps only entries >= min_keep", static_cast<int>(m.size()), 1);
        check_eq("prune retained hot key", m.count({3}) ? 1 : 0, 1);
    }

    // Simulate ramp-up / steady-state / drain key stream: one-shot keys never capture, repeated keys capture on hit 2.
    {
        int captures = 0;
        int defers = 0;
        int replays = 0;
        uint32_t hits[4] = {};
        bool cached[4] = {};
        const int stream[] = {0, 1, 2, 2, 2, 3, 2, 1, 1};
        for (int k : stream) {
            if (cached[k]) {
                ++replays;
            } else if (cuda_batch_mtp_wide_defer_graph_capture(true, true, false, ++hits[k])) {
                ++defers;
            } else {
                cached[k] = true;
                ++captures;
            }
        }
        check_eq("2-hit gate defers 4 first-sight keys", defers, 4);
        check_eq("2-hit gate captures only keys seen >=2 times (keys 1 and 2)", captures, 2);
        check_eq("2-hit gate replays hot keys after capture", replays, 3);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL cuda_batch_mtp_policy_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::puts("PASS cuda_batch_mtp_policy_test: env parser, autotune rollback, auto/fixed k ladder, alloc rows, keep chunks, and 2-hit capture gate");
    return EXIT_SUCCESS;
}
