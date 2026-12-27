#include "qwen4_hk_prefill.hpp"

#include <cstdio>
#include <initializer_list>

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

static_assert(kQwen4HkDefaultRows == 32);
static_assert(kQwen4HkAutoPrefillRows == 128);
static_assert(kQwen4HkMaxPrefillRows == 256);
static_assert(kQwen4HkDefaultBypass == 512);
static_assert(kQwen4HkAutoBypass == 1024);
static_assert(kQwen4HkMinBypass == 512);
static_assert(kQwen4HkMaxBypass == 4096);
static_assert(kQwen4HkAimdRecoverStreak == 2);
static_assert(resolve_qwen4_hk_step_rows(false, 128, 64) == 32);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 64) == 64);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 256) == 128);
static_assert(resolve_qwen4_hk_step_rows(true, 32, 256) == 32);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 0) == 0);
static_assert(qwen4_hk_miss_cap(32, 2051) == size_t(32) * size_t(2051 / 4 + 2));
static_assert(qwen4_hk_miss_cap(128, 2051) == size_t(128) * size_t(2051 / 4 + 2));
static_assert(qwen4_hk_miss_cap(0, 2051) == 0);
static_assert(qwen4_hk_miss_cap(32, 0) == 0);

constexpr bool check_aimd_constexpr() noexcept {
    auto st = Qwen4HkAimdState::init(true, 128, 256);
    if (st.cur_step != 128 || st.step_cap != 128 || st.low_pressure_streak != 0) return false;
    st.on_overflow(128);
    if (st.cur_step != 64 || st.low_pressure_streak != 0) return false;
    st.on_success(64, 128, 512);   // exact threshold 512/4 == 128 -> streak = 1
    if (st.cur_step != 64 || st.low_pressure_streak != 1) return false;
    st.on_success(12, 0, 512);     // low-pressure short tail preserves streak = 1 without doubling
    if (st.cur_step != 64 || st.low_pressure_streak != 1) return false;
    st.on_success(12, 129, 512);   // high-pressure short tail resets streak = 0
    if (st.cur_step != 64 || st.low_pressure_streak != 0) return false;
    st.on_success(64, 0, 512);     // streak = 1
    st.on_success(64, 0, 512);     // recovers to 128
    if (st.cur_step != 128 || st.low_pressure_streak != 0) return false;

    // Multi-chunk m=75 recovery across short tail (sm=74 + tail sm=1 + sm=74 -> 75)
    auto m75 = Qwen4HkAimdState::init(true, 75, 75);
    m75.on_overflow(75);           // 37
    m75.on_success(37, 0, 512);
    m75.on_success(37, 0, 512);    // 74
    m75.on_success(74, 0, 512);    // streak = 1
    m75.on_success(1, 0, 512);     // short tail preserves streak = 1
    if (m75.cur_step != 74 || m75.low_pressure_streak != 1) return false;
    m75.on_success(74, 0, 512);    // recovers to 75
    if (m75.cur_step != 75 || m75.low_pressure_streak != 0) return false;

    const auto dec = Qwen4HkAimdState::init(false, 128, 256);
    if (dec.cur_step != 32 || dec.step_cap != 32) return false;
    return true;
}
static_assert(check_aimd_constexpr());

void test_parse_off_and_invalid() {
    const char* off_vals[] = {
        nullptr, "", " ", "\t\r\n", "0", "00", "000", " 0 ",
        "off", "OFF", "Off", " off\t",
        "false", "FALSE", "False", " false\n",
        "32", " 32 ",
        "garbage", "yes", "no", "on1",
        "-1", "-32", "-128", "+64", "+128",
        "64x", "128ms", "128.0", "1.5",
        "01234567890123456789012345678901",            // len == 32 -> rejected
        "0123456789012345678901234567890123456789",    // len == 40 -> rejected
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",            // len == 32 -> rejected
    };
    for (const char* v : off_vals) {
        CHECK(parse_qwen4_hk_prefill_rows_env(v) == kQwen4HkDefaultRows);
    }
}

void test_parse_auto_and_on() {
    const char* auto_vals[] = {
        "1", "01", "001", " 1 ", "\t1\r\n",
        "on", "ON", "On", " on ",
        "auto", "AUTO", "Auto", " Auto\t",
        "true", "TRUE", "True", "\ttrue\n",
    };
    for (const char* v : auto_vals) {
        CHECK(parse_qwen4_hk_prefill_rows_env(v) == kQwen4HkAutoPrefillRows);
    }
}

void test_parse_explicit_values() {
    // 2..31 clamp up to default 32
    CHECK(parse_qwen4_hk_prefill_rows_env("2") == 32);
    CHECK(parse_qwen4_hk_prefill_rows_env("3") == 32);
    CHECK(parse_qwen4_hk_prefill_rows_env("16") == 32);
    CHECK(parse_qwen4_hk_prefill_rows_env("31") == 32);
    CHECK(parse_qwen4_hk_prefill_rows_env(" 31 ") == 32);

    // 32..256 return exact value (with whitespace & leading zeros)
    CHECK(parse_qwen4_hk_prefill_rows_env("32") == 32);
    CHECK(parse_qwen4_hk_prefill_rows_env("33") == 33);
    CHECK(parse_qwen4_hk_prefill_rows_env("64") == 64);
    CHECK(parse_qwen4_hk_prefill_rows_env("0064") == 64);
    CHECK(parse_qwen4_hk_prefill_rows_env(" 96\t") == 96);
    CHECK(parse_qwen4_hk_prefill_rows_env("128") == 128);
    CHECK(parse_qwen4_hk_prefill_rows_env("192") == 192);
    CHECK(parse_qwen4_hk_prefill_rows_env("255") == 255);
    CHECK(parse_qwen4_hk_prefill_rows_env("256") == 256);
    CHECK(parse_qwen4_hk_prefill_rows_env(" 256 ") == 256);

    // > 256 saturate safely at 256 without signed int overflow
    CHECK(parse_qwen4_hk_prefill_rows_env("257") == 256);
    CHECK(parse_qwen4_hk_prefill_rows_env("512") == 256);
    CHECK(parse_qwen4_hk_prefill_rows_env("1024") == 256);
    CHECK(parse_qwen4_hk_prefill_rows_env("9999999999") == 256);
    CHECK(parse_qwen4_hk_prefill_rows_env("9999999999999999999999999999999") == 256);  // 31 digits
}

void test_resolve_step_rows() {
    // Non-positive m always returns 0
    for (bool in_read : {false, true}) {
        for (int cap : {0, 16, 32, 128, 256}) {
            CHECK(resolve_qwen4_hk_step_rows(in_read, cap, 0) == 0);
            CHECK(resolve_qwen4_hk_step_rows(in_read, cap, -1) == 0);
            CHECK(resolve_qwen4_hk_step_rows(in_read, cap, -64) == 0);
        }
    }

    // Decode (in_read == false): always uses default_rows (32), ignoring prefill_rows_cap
    for (int cap : {0, 16, 32, 64, 128, 256}) {
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 1) == 1);
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 8) == 8);
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 32) == 32);
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 64) == 32);
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 256) == 32);
        CHECK(resolve_qwen4_hk_step_rows(false, cap, 512) == 32);
    }

    // Prefill (in_read == true): default (32) and values <= default stay capped at 32
    for (int cap : {-1, 0, 16, 32}) {
        CHECK(resolve_qwen4_hk_step_rows(true, cap, 1) == 1);
        CHECK(resolve_qwen4_hk_step_rows(true, cap, 16) == 16);
        CHECK(resolve_qwen4_hk_step_rows(true, cap, 32) == 32);
        CHECK(resolve_qwen4_hk_step_rows(true, cap, 128) == 32);
        CHECK(resolve_qwen4_hk_step_rows(true, cap, 512) == 32);
    }

    // Prefill (in_read == true): opt-in cap > 32 raises step up to min(cap, m)
    CHECK(resolve_qwen4_hk_step_rows(true, 64, 16) == 16);
    CHECK(resolve_qwen4_hk_step_rows(true, 64, 64) == 64);
    CHECK(resolve_qwen4_hk_step_rows(true, 64, 128) == 64);

    CHECK(resolve_qwen4_hk_step_rows(true, 128, 32) == 32);
    CHECK(resolve_qwen4_hk_step_rows(true, 128, 100) == 100);
    CHECK(resolve_qwen4_hk_step_rows(true, 128, 128) == 128);
    CHECK(resolve_qwen4_hk_step_rows(true, 128, 512) == 128);

    CHECK(resolve_qwen4_hk_step_rows(true, 256, 128) == 128);
    CHECK(resolve_qwen4_hk_step_rows(true, 256, 256) == 256);
    CHECK(resolve_qwen4_hk_step_rows(true, 256, 512) == 256);
}

void test_miss_cap() {
    // Non-positive arguments return 0
    CHECK(qwen4_hk_miss_cap(0, 2051) == 0);
    CHECK(qwen4_hk_miss_cap(-32, 2051) == 0);
    CHECK(qwen4_hk_miss_cap(32, 0) == 0);
    CHECK(qwen4_hk_miss_cap(32, -1) == 0);

    // Exact identity with legacy formula: alloc_rows * (qsa_sel_cap / 4 + 2)
    const int caps[] = {1, 3, 4, 7, 8, 512, 2048, 2051, 4099};
    const int rows[] = {32, 64, 128, 192, 256};
    for (int r : rows) {
        for (int c : caps) {
            const size_t expected = static_cast<size_t>(r) * static_cast<size_t>(c / 4 + 2);
            CHECK(qwen4_hk_miss_cap(r, c) == expected);
        }
    }
    CHECK(qwen4_hk_miss_cap(32, 2051) == 16448u);
    CHECK(qwen4_hk_miss_cap(128, 2051) == 65792u);
    CHECK(qwen4_hk_miss_cap(256, 2051) == 131584u);
}

void test_parse_bypass_env() {
    const char* off_vals[] = {
        nullptr, "", " ", "\t\r\n", "0", "00", "000", " 0 ",
        "off", "OFF", "Off", " off\t",
        "false", "FALSE", "False", " false\n",
        "garbage", "yes", "no", "on1",
        "-1", "-64", "-512", "+64", "+1024",
        "512x", "1024ms", "512.0", "1.5",
        "01234567890123456789012345678901",            // len == 32 -> rejected
        "0123456789012345678901234567890123456789",    // len == 40 -> rejected
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",            // len == 32 -> rejected
    };
    for (const char* v : off_vals) {
        CHECK(parse_qwen4_hk_bypass_env(v) == kQwen4HkDefaultBypass);
        CHECK(parse_qwen4_hk_bypass_env(v, 256) == 256);
    }

    const char* auto_vals[] = {
        "1", "01", "001", " 1 ", "\t1\r\n",
        "on", "ON", "On", " on ",
        "auto", "AUTO", "Auto", " Auto\t",
        "true", "TRUE", "True", "\ttrue\n",
    };
    for (const char* v : auto_vals) {
        CHECK(parse_qwen4_hk_bypass_env(v) == kQwen4HkAutoBypass);
        CHECK(parse_qwen4_hk_bypass_env(v, 256) == kQwen4HkAutoBypass);
    }

    // 2..511 clamp up to kQwen4HkMinBypass (512)
    CHECK(parse_qwen4_hk_bypass_env("2") == 512);
    CHECK(parse_qwen4_hk_bypass_env("3") == 512);
    CHECK(parse_qwen4_hk_bypass_env("32") == 512);
    CHECK(parse_qwen4_hk_bypass_env("64") == 512);
    CHECK(parse_qwen4_hk_bypass_env("256") == 512);
    CHECK(parse_qwen4_hk_bypass_env("511") == 512);
    CHECK(parse_qwen4_hk_bypass_env(" 0511 ") == 512);

    // 512..4096 return exact value
    CHECK(parse_qwen4_hk_bypass_env("512") == 512);
    CHECK(parse_qwen4_hk_bypass_env("513") == 513);
    CHECK(parse_qwen4_hk_bypass_env(" 0512\t") == 512);
    CHECK(parse_qwen4_hk_bypass_env("1024") == 1024);
    CHECK(parse_qwen4_hk_bypass_env("2048") == 2048);
    CHECK(parse_qwen4_hk_bypass_env("4095") == 4095);
    CHECK(parse_qwen4_hk_bypass_env("4096") == 4096);
    CHECK(parse_qwen4_hk_bypass_env(" 4096 ") == 4096);

    // > 4096 saturate safely at 4096 without signed int overflow
    CHECK(parse_qwen4_hk_bypass_env("4097") == 4096);
    CHECK(parse_qwen4_hk_bypass_env("8192") == 4096);
    CHECK(parse_qwen4_hk_bypass_env("9999999999") == 4096);
    CHECK(parse_qwen4_hk_bypass_env("9999999999999999999999999999999") == 4096);  // 31 digits
}

void test_aimd_state() {
    // Decode (in_read == false): always capped at kQwen4HkDefaultRows (32)
    {
        auto st = Qwen4HkAimdState::init(false, 256, 512);
        CHECK(st.step_cap == 32);
        CHECK(st.cur_step == 32);
        CHECK(st.low_pressure_streak == 0);
        st.on_overflow(32);
        CHECK(st.cur_step == 16);
        st.on_success(16, 0, 512);
        CHECK(st.cur_step == 16 && st.low_pressure_streak == 1);
        st.on_success(16, 0, 512);
        CHECK(st.cur_step == 32 && st.low_pressure_streak == 0);
        // Never grows past decode cap
        st.on_success(32, 0, 512);
        st.on_success(32, 0, 512);
        CHECK(st.cur_step == 32 && st.low_pressure_streak == 0);
    }

    // Halving down to floor 1 + full 2-step recovery back to 128
    {
        auto st = Qwen4HkAimdState::init(true, 128, 512);
        CHECK(st.step_cap == 128 && st.cur_step == 128);
        const int halves[] = {64, 32, 16, 8, 4, 2, 1, 1};
        for (int expect : halves) {
            st.on_overflow(st.cur_step);
            CHECK(st.cur_step == expect);
            CHECK(st.low_pressure_streak == 0);
        }
        // Floor 1 even for sm == 0 or sm < 0
        st.on_overflow(0);
        CHECK(st.cur_step == 1 && st.low_pressure_streak == 0);
        st.on_overflow(-4);
        CHECK(st.cur_step == 1 && st.low_pressure_streak == 0);

        // Recover 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 under used_bypass <= bypass/4 (512/4 == 128)
        int cur = 1;
        while (cur < 128) {
            st.on_success(cur, 128, 512);   // exact threshold -> streak = 1
            CHECK(st.cur_step == cur && st.low_pressure_streak == 1);
            st.on_success(cur, 0, 512);     // 2nd consecutive -> doubles
            cur *= 2;
            CHECK(st.cur_step == cur && st.low_pressure_streak == 0);
        }
    }

    // Streak reset on used_bypass > bypass/4, negative used_bypass, short tail sm < cur_step, and on_overflow
    {
        auto st = Qwen4HkAimdState::init(true, 128, 256);
        st.on_overflow(128);   // cur_step = 64
        CHECK(st.cur_step == 64);

        // High bypass resets streak
        st.on_success(64, 128, 512);   // streak = 1
        CHECK(st.low_pressure_streak == 1);
        st.on_success(64, 129, 512);   // > 512/4 -> reset
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 0);

        // Negative used_bypass resets streak
        st.on_success(64, 0, 512);     // streak = 1
        st.on_success(64, -1, 512);    // reset
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 0);

        // Low-pressure short tail sm < cur_step must NOT falsely trigger recovery, AND preserves streak!
        st.on_success(64, 0, 512);     // streak = 1
        CHECK(st.low_pressure_streak == 1);
        st.on_success(63, 0, 512);     // low-pressure short tail -> streak preserved (1), no doubling
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 1);
        st.on_success(1, 128, 512);    // low-pressure short tail at exact threshold -> streak still 1
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 1);

        // High-pressure short tail sm < cur_step DOES reset streak to 0!
        st.on_success(12, 129, 512);   // > 512/4 on short tail -> reset
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 0);
        st.on_success(64, 0, 512);     // streak = 1
        st.on_success(12, -1, 512);    // negative bypass on short tail -> reset
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 0);

        // Overflow resets streak
        st.on_success(64, 0, 512);     // streak = 1
        st.on_overflow(64);            // cur_step = 32, streak = 0
        CHECK(st.cur_step == 32 && st.low_pressure_streak == 0);
    }

    // Multi-chunk recovery across short chunk tails: m=75 (74 + tail 1 + 74 -> 75) and m=96 (64 + tail 32 + 64 -> 96)
    {
        auto st75 = Qwen4HkAimdState::init(true, 75, 75);
        st75.on_overflow(75);          // cur_step = 37
        st75.on_success(37, 0, 512);   // chunk 1 slice 1: streak = 1
        st75.on_success(37, 0, 512);   // chunk 1 slice 2: doubles to 74
        st75.on_success(1, 0, 512);    // chunk 1 tail (sm=1): streak stays 0
        CHECK(st75.cur_step == 74 && st75.low_pressure_streak == 0);
        st75.on_success(74, 0, 512);   // chunk 2 slice 1: streak = 1
        st75.on_success(1, 0, 512);    // chunk 2 tail (sm=1): preserves streak = 1 (does not wedge at 74!)
        CHECK(st75.cur_step == 74 && st75.low_pressure_streak == 1);
        st75.on_success(74, 0, 512);   // chunk 3 slice 1: recovers to 75
        CHECK(st75.cur_step == 75 && st75.low_pressure_streak == 0);

        auto st96 = Qwen4HkAimdState::init(true, 96, 96);
        st96.cur_step = 64;            // e.g., after halving from 128 on an earlier larger chunk
        st96.low_pressure_streak = 0;
        st96.on_success(64, 0, 512);   // chunk 1 slice 1: streak = 1
        st96.on_success(32, 0, 512);   // chunk 1 tail (sm=32 < 64): preserves streak = 1
        CHECK(st96.cur_step == 64 && st96.low_pressure_streak == 1);
        st96.on_success(64, 0, 512);   // chunk 2 slice 1: recovers to step_cap = 96
        CHECK(st96.cur_step == 96 && st96.low_pressure_streak == 0);
    }

    // bypass == 0: low_thresh == 0 (only used_bypass == 0 counts as low pressure)
    {
        auto st = Qwen4HkAimdState::init(true, 64, 128);
        st.on_overflow(64);            // cur_step = 32
        st.on_success(32, 0, 0);       // streak = 1
        CHECK(st.cur_step == 32 && st.low_pressure_streak == 1);
        st.on_success(32, 1, 0);       // > 0 -> reset
        CHECK(st.cur_step == 32 && st.low_pressure_streak == 0);
        st.on_success(32, 0, 0);       // streak = 1
        st.on_success(32, 0, 0);       // doubles to 64
        CHECK(st.cur_step == 64 && st.low_pressure_streak == 0);
    }

    // Non-power-of-2 step_cap clamps cleanly without overshooting or overflowing
    {
        auto st = Qwen4HkAimdState::init(true, 100, 100);
        CHECK(st.step_cap == 100 && st.cur_step == 100);
        st.on_overflow(100);           // 50
        st.on_overflow(50);            // 25
        CHECK(st.cur_step == 25);
        st.on_success(25, 0, 512);
        st.on_success(25, 0, 512);     // 50
        CHECK(st.cur_step == 50);
        st.on_success(50, 0, 512);
        st.on_success(50, 0, 512);     // 100
        CHECK(st.cur_step == 100);

        auto st2 = Qwen4HkAimdState::init(true, 75, 75);
        CHECK(st2.step_cap == 75 && st2.cur_step == 75);
        st2.on_overflow(75);           // 37
        CHECK(st2.cur_step == 37);
        st2.on_success(37, 0, 512);
        st2.on_success(37, 0, 512);    // 74 (< 75)
        CHECK(st2.cur_step == 74 && st2.low_pressure_streak == 0);
        st2.on_success(74, 0, 512);
        st2.on_success(74, 0, 512);    // clamped cleanly to 75
        CHECK(st2.cur_step == 75 && st2.low_pressure_streak == 0);
    }
}

static_assert(qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 1u, 65536, 65536));
static_assert(qsa_gather_can_reuse_epoch(true, 0, 3, 3, 2, 2, 7u, 7u, 65536, 66560));
static_assert(!qsa_gather_can_reuse_epoch(false, 0, 0, 0, 0, 0, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 18, 0, 0, 0, 0, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 0u, 0u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 2u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, -1, -1, 0, 0, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 1, 0, 0, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, -1, -1, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 1, 1u, 1u, 65536, 65536));
static_assert(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 1u, 65536, 65535));

void test_qsa_gather_can_reuse_epoch() {
    // Happy paths: consecutive Window-Outer packs on same (seq, layer, epoch) with q4_row == 0 (q8_0 / nvfp4 / f16).
    CHECK(qsa_gather_can_reuse_epoch(/*enabled=*/true, /*q4_row=*/0, /*cache_layer=*/0, /*slot_idx=*/0,
                                     /*cache_seq=*/0, /*bound_seq=*/0, /*cache_epoch=*/1u, /*cur_epoch=*/1u,
                                     /*cache_hi=*/66560, /*pos=*/66560));
    CHECK(qsa_gather_can_reuse_epoch(true, 0, 9, 9, 4, 4, 42u, 42u, 66560, 67584));
    // Max uint32 epoch before wrap.
    CHECK(qsa_gather_can_reuse_epoch(true, 0, 1, 1, 0, 0, 0xffffffffu, 0xffffffffu, 131072, 131072));

    // Feature disabled -> always false.
    CHECK(!qsa_gather_can_reuse_epoch(false, 0, 0, 0, 0, 0, 1u, 1u, 66560, 66560));

    // q4_0 / k8v4 (q4_row != 0) -> always false (preserves 0-ULP parity where ring Q8_0 != host Q4_0 dequant).
    CHECK(!qsa_gather_can_reuse_epoch(true, 1, 0, 0, 0, 0, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 576, 0, 0, 0, 0, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, -1, 0, 0, 0, 0, 1u, 1u, 66560, 66560));

    // Uninitialized / invalidated / wrapped / mismatched epoch -> false.
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 0u, 0u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 0u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 0u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 2u, 66560, 66560));

    // Layer invalidation or layer change -> false.
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, -1, 0, 0, 0, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, -1, -1, 0, 0, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 1, 0, 0, 1u, 1u, 66560, 66560));

    // Sequence invalidation or sequence switch -> false.
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, -1, 0, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, -1, -1, 1u, 1u, 66560, 66560));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 1, 1u, 1u, 66560, 66560));

    // Position rewind or overlap (pos < cache_hi) -> false.
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 1u, 66560, 66559));
    CHECK(!qsa_gather_can_reuse_epoch(true, 0, 0, 0, 0, 0, 1u, 1u, 66560, 0));
}

}  // namespace

int main() {
    test_parse_off_and_invalid();
    test_parse_auto_and_on();
    test_parse_explicit_values();
    test_resolve_step_rows();
    test_miss_cap();
    test_parse_bypass_env();
    test_aimd_state();
    test_qsa_gather_can_reuse_epoch();

    if (g_failed != 0) {
        std::fprintf(stderr, "qwen4_hk_prefill_test: %d/%d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("qwen4_hk_prefill_test: %d/%d checks passed\n", g_checks, g_checks);
    return 0;
}
