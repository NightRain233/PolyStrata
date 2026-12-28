// src/poly/poly_env_test.cpp - host-only unit tests for poly_env.hpp.
#include "poly_env.hpp"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "poly_env_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_test_env(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedTestEnv {
    std::string key;
    bool had = false;
    std::string old_val;

    explicit ScopedTestEnv(const char* k) : key(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old_val = v;
        }
        set_test_env(key.c_str(), nullptr);
    }
    void set(const char* v) const { set_test_env(key.c_str(), v); }
    ~ScopedTestEnv() { set_test_env(key.c_str(), had ? old_val.c_str() : nullptr); }
};

void test_env_str() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_STR");

    CHECK(env_str(nullptr) == nullptr);
    CHECK(env_nonempty_str(nullptr) == nullptr);
    CHECK(env_str(e.key.c_str()) == nullptr);
    CHECK(env_nonempty_str(e.key.c_str()) == nullptr);

#if !defined(_WIN32)
    // POSIX distinguishes empty "" from unset; Windows _putenv_s(k, "") unsets.
    e.set("");
    CHECK(env_str(e.key.c_str()) != nullptr);
    CHECK(std::strcmp(env_str(e.key.c_str()), "") == 0);
    CHECK(env_nonempty_str(e.key.c_str()) == nullptr);
#endif

    e.set("hello");
    CHECK(env_str(e.key.c_str()) != nullptr);
    CHECK(std::strcmp(env_str(e.key.c_str()), "hello") == 0);
    CHECK(env_nonempty_str(e.key.c_str()) != nullptr);
    CHECK(std::strcmp(env_nonempty_str(e.key.c_str()), "hello") == 0);
}

void test_env_tri() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_TRI");

    CHECK(env_tri(nullptr) == -1);
    CHECK(env_tri(e.key.c_str()) == -1);
    e.set("");
    CHECK(env_tri(e.key.c_str()) == -1);

    for (const char* truthy : {"1", "true", "TRUE", "True", "yes", "YES", "on", "ON"}) {
        e.set(truthy);
        CHECK(env_tri(e.key.c_str()) == 1);
    }
    for (const char* falsy : {"0", "false", "FALSE", "off", "OFF", "no", "NO", "2", "abc", "10"}) {
        e.set(falsy);
        CHECK(env_tri(e.key.c_str()) == 0);
    }
}

void test_env_flag_default() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_FLAG");

    // Unset and empty return default in all modes.
    for (BoolParse m : {BoolParse::NonZeroFirst, BoolParse::OneFirst, BoolParse::ExactOne, BoolParse::WordBool}) {
        e.set(nullptr);
        CHECK(env_flag_default(e.key.c_str(), false, m) == false);
        CHECK(env_flag_default(e.key.c_str(), true, m) == true);
        e.set("");
        CHECK(env_flag_default(e.key.c_str(), false, m) == false);
        CHECK(env_flag_default(e.key.c_str(), true, m) == true);
    }

    // NonZeroFirst: v[0] != '0'
    e.set("0");
    CHECK(env_flag_default(e.key.c_str(), true, BoolParse::NonZeroFirst) == false);
    CHECK(env_flag_default(e.key.c_str(), false, BoolParse::NonZeroFirst) == false);
    e.set("01");
    CHECK(env_flag_default(e.key.c_str(), true, BoolParse::NonZeroFirst) == false);
    for (const char* nz : {"1", "2", "true", "abc"}) {
        e.set(nz);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::NonZeroFirst) == true);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::NonZeroFirst) == true);
    }

    // OneFirst: v[0] == '1'
    for (const char* one_first : {"1", "1 ", "10", "1true"}) {
        e.set(one_first);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::OneFirst) == true);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::OneFirst) == true);
    }
    for (const char* not_one_first : {"0", "2", " 1", "true", "on", "yes", "abc"}) {
        e.set(not_one_first);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::OneFirst) == false);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::OneFirst) == false);
    }

    // ExactOne: exact "1" only
    e.set("1");
    CHECK(env_flag_default(e.key.c_str(), false, BoolParse::ExactOne) == true);
    CHECK(env_flag_default(e.key.c_str(), true, BoolParse::ExactOne) == true);
    for (const char* not_one : {"0", "2", "10", "true", "on", "yes", "abc"}) {
        e.set(not_one);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::ExactOne) == false);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::ExactOne) == false);
    }

    // WordBool: case-insensitive 1/on/true/yes -> true, 0/off/false/no -> false, unknown -> def
    for (const char* t : {"1", "true", "TRUE", "yes", "Yes", "on", "On"}) {
        e.set(t);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::WordBool) == true);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::WordBool) == true);
    }
    for (const char* f : {"0", "false", "FALSE", "off", "Off", "no", "NO"}) {
        e.set(f);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::WordBool) == false);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::WordBool) == false);
    }
    for (const char* unk : {"2", "abc", "10", "true1"}) {
        e.set(unk);
        CHECK(env_flag_default(e.key.c_str(), false, BoolParse::WordBool) == false);
        CHECK(env_flag_default(e.key.c_str(), true, BoolParse::WordBool) == true);
    }
}

void test_env_int_clamped() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_INT");

    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 42);
    e.set("");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 42);
    e.set("abc");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 42);
    e.set("12abc");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 42);

    e.set("0");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 0);
    e.set("100");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 100);
    e.set(" 17 ");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 17);
    e.set("-5");
    CHECK(env_int_clamped(e.key.c_str(), 42, -10, 10) == -5);
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 0);
    e.set("250");
    CHECK(env_int_clamped(e.key.c_str(), 42, 0, 100) == 100);

    // Overflow / underflow clamps cleanly and preserves caller errno.
    errno = ENOENT;
    e.set("99999999999999999999999999");
    CHECK(env_int_clamped(e.key.c_str(), 42, -50, 50) == 50);
    CHECK(errno == ENOENT);
    e.set("-99999999999999999999999999");
    CHECK(env_int_clamped(e.key.c_str(), 42, -50, 50) == -50);
    CHECK(errno == ENOENT);
    errno = 0;
}

void test_env_i64_clamped() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_I64");
    const int64_t lo = -(int64_t{1} << 40);
    const int64_t hi = (int64_t{1} << 40);

    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == 123);
    e.set("");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == 123);
    e.set("notanumber");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == 123);
    e.set("1099511627776");   // 2^40
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == hi);
    e.set("-1099511627776");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == lo);
    e.set("5000000000");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == 5000000000LL);
    e.set("99999999999999999999999999999999");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == hi);
    e.set("-99999999999999999999999999999999");
    CHECK(env_i64_clamped(e.key.c_str(), 123, lo, hi) == lo);
}

void test_env_float_clamped() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_FLT");

    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("abc");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("0.25xyz");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("nan");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("inf");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);
    e.set("-inf");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.5f);

    e.set("0.25");
    CHECK(std::fabs(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) - 0.25f) < 1e-6f);
    e.set(" -0.5 ");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 0.0f);
    CHECK(std::fabs(env_float_clamped(e.key.c_str(), 0.5f, -2.0f, 2.0f) - (-0.5f)) < 1e-6f);
    e.set("2.5");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, 0.0f, 1.0f) == 1.0f);
    e.set("1e500");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, -1.0f, 1.0f) == 1.0f);
    e.set("-1e500");
    CHECK(env_float_clamped(e.key.c_str(), 0.5f, -1.0f, 1.0f) == -1.0f);
}

void test_env_atoi_atoll_atof_clamped() {
    using namespace strata::poly::env;
    ScopedTestEnv e("POLY_ENV_UNIT_TEST_ATOI");

    // env_int_atoi_clamped: unset/empty -> def; non-numeric -> 0 clamped; suffixes parsed
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 1, 100) == 10);
    e.set("");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 1, 100) == 10);
    e.set("off");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 0, 100) == 0);
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 1, 100) == 1);
    e.set("5s");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 1, 100) == 5);
    e.set("512M");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 0, 1024) == 512);
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 0, 100) == 100);
    e.set("-25ms");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, -50, 50) == -25);
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, 0, 50) == 0);
    errno = ENOENT;
    e.set("99999999999999999999999999");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, -50, 50) == 50);
    CHECK(errno == ENOENT);
    e.set("-99999999999999999999999999");
    CHECK(env_int_atoi_clamped(e.key.c_str(), 10, -50, 50) == -50);
    CHECK(errno == ENOENT);
    errno = 0;

    // env_i64_atoll_clamped: unset/empty -> def; "off" -> 0; "1000us" -> 1000
    e.set(nullptr);
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 2500, 0, 20000) == 2500);
    e.set("");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 2500, 0, 20000) == 2500);
    e.set("off");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 2500, 0, 20000) == 0);
    e.set("1000us");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 2500, 0, 20000) == 1000);
    e.set("999999us");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 2500, 0, 20000) == 20000);
    e.set("5000000000B");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 1, 0, int64_t{1} << 40) == 5000000000LL);
    e.set("99999999999999999999999999999999");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 1, -10, 10) == 10);
    e.set("-99999999999999999999999999999999");
    CHECK(env_i64_atoll_clamped(e.key.c_str(), 1, -10, 10) == -10);

    // env_float_atof_clamped: unset/empty -> def; "off" -> 0.0 clamped; suffix parsed; NaN/Inf -> def
    e.set(nullptr);
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("off");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == 0.0f);
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, 0.25f, 10.0f) == 0.25f);
    e.set("0.75x");
    CHECK(std::fabs(env_float_atof_clamped(e.key.c_str(), -1.0f, 0.0f, 1.0f) - 0.75f) < 1e-6f);
    e.set("nan");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("NaN");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("inf");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("-inf");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -1.0f);
    e.set("1e500");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == 10.0f);
    e.set("-1e500");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == -10.0f);
    e.set("1e-500");
    CHECK(env_float_atof_clamped(e.key.c_str(), -1.0f, -10.0f, 10.0f) == 0.0f);
}

}  // namespace

int main() {
    test_env_str();
    test_env_tri();
    test_env_flag_default();
    test_env_int_clamped();
    test_env_i64_clamped();
    test_env_float_clamped();
    test_env_atoi_atoll_atof_clamped();
    if (g_failures != 0) {
        std::fprintf(stderr, "poly_env_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_env_test: PASS\n");
    return 0;
}
