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
static_assert(resolve_qwen4_hk_step_rows(false, 128, 64) == 32);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 64) == 64);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 256) == 128);
static_assert(resolve_qwen4_hk_step_rows(true, 32, 256) == 32);
static_assert(resolve_qwen4_hk_step_rows(true, 128, 0) == 0);
static_assert(qwen4_hk_miss_cap(32, 2051) == size_t(32) * size_t(2051 / 4 + 2));
static_assert(qwen4_hk_miss_cap(128, 2051) == size_t(128) * size_t(2051 / 4 + 2));
static_assert(qwen4_hk_miss_cap(0, 2051) == 0);
static_assert(qwen4_hk_miss_cap(32, 0) == 0);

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

}  // namespace

int main() {
    test_parse_off_and_invalid();
    test_parse_auto_and_on();
    test_parse_explicit_values();
    test_resolve_step_rows();
    test_miss_cap();

    if (g_failed != 0) {
        std::fprintf(stderr, "qwen4_hk_prefill_test: %d/%d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("qwen4_hk_prefill_test: %d/%d checks passed\n", g_checks, g_checks);
    return 0;
}
