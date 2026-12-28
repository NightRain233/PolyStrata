// src/poly/bf16_tc_decode_host_test.cpp - Host-only unit tests for bf16_tc_decode.hpp:
// env parsing, shape/alignment eligibility guards (including narrow-output rejection),
// and unconditional false stubs on Metal / SYCL / HIP builds.
#include "bf16_tc_decode.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>

using strata::poly::cuda_bf16_tc_decode_fit;
using strata::poly::cuda_bf16_tc_r128_fit;
using strata::poly::kBf16TcDecodeMaxRows;
using strata::poly::kBf16TcDecodeMinOutSum;
using strata::poly::kBf16TcDecodeMinRows;
using strata::poly::kBf16TcR128MaxRows;
using strata::poly::kBf16TcR128MinK;
using strata::poly::kBf16TcR128MinRows;
using strata::poly::kBf16TcR128NarrowMinOutSum;
using strata::poly::kBf16TcR128NarrowMinRows;
using strata::poly::parse_cuda_bf16_tc_decode_env;
using strata::poly::parse_cuda_bf16_tc_r128_env;

namespace {

static_assert(kBf16TcDecodeMinRows == 8);
static_assert(kBf16TcDecodeMaxRows == 64);
static_assert(kBf16TcDecodeMinOutSum == 1024);
static_assert(kBf16TcR128MinRows == 8);
static_assert(kBf16TcR128MaxRows == 128);
static_assert(kBf16TcR128MinK == 128);
static_assert(kBf16TcR128NarrowMinRows == 32);
static_assert(kBf16TcR128NarrowMinOutSum == 16);
static_assert(!parse_cuda_bf16_tc_decode_env(nullptr));
static_assert(!parse_cuda_bf16_tc_decode_env(""));
static_assert(!parse_cuda_bf16_tc_decode_env("0"));
static_assert(parse_cuda_bf16_tc_decode_env("1"));
static_assert(!parse_cuda_bf16_tc_decode_env("10"));
static_assert(!parse_cuda_bf16_tc_decode_env("1 "));
static_assert(!parse_cuda_bf16_tc_decode_env(" 1"));
static_assert(!parse_cuda_bf16_tc_decode_env("true"));
static_assert(!parse_cuda_bf16_tc_decode_env("on"));
static_assert(!parse_cuda_bf16_tc_r128_env(nullptr));
static_assert(!parse_cuda_bf16_tc_r128_env(""));
static_assert(!parse_cuda_bf16_tc_r128_env("0"));
static_assert(parse_cuda_bf16_tc_r128_env("1"));
static_assert(!parse_cuda_bf16_tc_r128_env("10"));
static_assert(!parse_cuda_bf16_tc_r128_env("true"));

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "bf16_tc_decode_host_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void test_env_parser() {
    CHECK(!parse_cuda_bf16_tc_decode_env(nullptr));
    CHECK(!parse_cuda_bf16_tc_decode_env(""));
    CHECK(!parse_cuda_bf16_tc_decode_env("0"));
    CHECK(parse_cuda_bf16_tc_decode_env("1"));
    CHECK(!parse_cuda_bf16_tc_decode_env("2"));
    CHECK(!parse_cuda_bf16_tc_decode_env("-1"));
    CHECK(!parse_cuda_bf16_tc_decode_env("10"));
    CHECK(!parse_cuda_bf16_tc_decode_env("11"));
    CHECK(!parse_cuda_bf16_tc_decode_env("1 "));
    CHECK(!parse_cuda_bf16_tc_decode_env(" 1"));
    CHECK(!parse_cuda_bf16_tc_decode_env("true"));
    CHECK(!parse_cuda_bf16_tc_decode_env("yes"));

    CHECK(!parse_cuda_bf16_tc_r128_env(nullptr));
    CHECK(!parse_cuda_bf16_tc_r128_env(""));
    CHECK(!parse_cuda_bf16_tc_r128_env("0"));
    CHECK(parse_cuda_bf16_tc_r128_env("1"));
    CHECK(!parse_cuda_bf16_tc_r128_env("2"));
    CHECK(!parse_cuda_bf16_tc_r128_env("10"));
    CHECK(!parse_cuda_bf16_tc_r128_env("1 "));
    CHECK(!parse_cuda_bf16_tc_r128_env("true"));
}

void test_fit_boundaries() {
    alignas(16) uint8_t w1_buf[64]{};
    alignas(16) uint8_t w2_buf[64]{};
    alignas(16) uint8_t x_buf[64]{};
    const void* w1 = w1_buf;
    const void* w2 = w2_buf;
    const float* x = reinterpret_cast<const float*>(x_buf);

    // Row boundaries: [8, 64] inclusive.
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, -1));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 0));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 1));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 7));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 8));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 9));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 15));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 17));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 31));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 32));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 33));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 63));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 64));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 65));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 2048, 0, 128));

    // n_in boundaries: >= 512 and multiple of 64.
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, -64, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 0, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 256, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 448, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 512, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 520, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 544, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 576, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 1024, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 10240, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 4096, 2048, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 8192, 4096, 0, 16));

    // Narrow-output rejection (n_out1 + n_out2 < 1024).
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 0, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 128, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 257, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 512, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 1023, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 1024, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 1025, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 128, 128, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 257, 257, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 511, 512, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 512, 512, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 2048, 2048, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, -1, 2048, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 2048, -1, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, INT_MAX, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, INT_MAX - 14, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 1024, INT_MAX, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, 1024, INT_MAX - 14, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, x, 2048, INT_MAX, INT_MAX, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, INT_MAX - 15, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(w1, w2, x, 2048, INT_MAX - 15, INT_MAX - 15, 16));

    // Single vs paired null pointer checks.
    CHECK(cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 1024, 0, 16));
    CHECK(cuda_bf16_tc_decode_fit(nullptr, w2, x, 2048, 0, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(nullptr, w2, x, 2048, 1024, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, nullptr, x, 2048, 1024, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(nullptr, nullptr, x, 2048, 1024, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, nullptr, 2048, 1024, 1024, 16));

    // Alignment checks (all non-null w1, w2, x must be 16-byte aligned).
    CHECK(!cuda_bf16_tc_decode_fit(w1_buf + 2, nullptr, x, 2048, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1_buf + 4, nullptr, x, 2048, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1_buf + 8, nullptr, x, 2048, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2_buf + 2, x, 2048, 1024, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2_buf + 8, x, 2048, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, reinterpret_cast<const float*>(x_buf + 4), 2048, 1024, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, reinterpret_cast<const float*>(x_buf + 8), 2048, 1024, 1024, 16));
    CHECK(!cuda_bf16_tc_decode_fit(w1, w2, reinterpret_cast<const float*>(x_buf + 12), 2048, 1024, 1024, 16));

    // R128 boundaries: rows in [8, 128], n_in >= 128 multiple of 64, narrow out_sum >= 16 at rows >= 32.
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 7));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 8));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 16));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 24));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 31));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 32));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 65));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 104));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 128));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 2048, 0, 129));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 64, 2048, 0, 16));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 128, 2048, 0, 16));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 192, 2048, 0, 16));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 160, 2048, 0, 16));
    // Narrow shapes: rejected for rows < 32 or out_sum < 16; accepted for rows >= 32 and out_sum >= 16.
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 16, 0, 15));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 16, 0, 16));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 32, 0, 24));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 256, 0, 31));
    CHECK(!cuda_bf16_tc_r128_fit(w1, w2, x, 2048, 256, 1, 16));
    CHECK(!cuda_bf16_tc_r128_fit(w1, w2, x, 2048, 256, 1, 31));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 15, 0, 32));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 0, 0, 32));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 16, 0, 32));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 32, 0, 64));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 32, 0, 104));
    CHECK(cuda_bf16_tc_r128_fit(w1, w2, x, 2048, 32, 32, 128));
    CHECK(cuda_bf16_tc_r128_fit(w1, w2, x, 2048, 256, 1, 104));
    CHECK(cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, 512, 0, 128));
    CHECK(!cuda_bf16_tc_r128_fit(w1_buf + 4, nullptr, x, 2048, 32, 0, 64));
    CHECK(!cuda_bf16_tc_r128_fit(w1, w2, reinterpret_cast<const float*>(x_buf + 4), 2048, 32, 32, 64));
    CHECK(!cuda_bf16_tc_r128_fit(w1, nullptr, x, 2048, INT_MAX, 0, 64));
}

void test_non_cuda_stubs() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    alignas(16) uint16_t w1[16]{};
    alignas(16) uint16_t w2[16]{};
    alignas(16) float x[16]{};
    float y1[16]{};
    float y2[16]{};
    strata::poly::cuda_bf16_tc_decode_warm();
    CHECK(!strata::poly::cuda_bf16_tc_decode_enabled());
    strata::poly::cuda_bf16_tc_decode_override(1);
    CHECK(!strata::poly::cuda_bf16_tc_decode_enabled());
    CHECK(!strata::poly::try_cuda_bf16_tc_decode(w1, w2, x, y1, y2, 2048, 2048, 2048, 16, nullptr));
    CHECK(!strata::poly::try_cuda_bf16_tc_decode(w1, nullptr, x, y1, nullptr, 4096, 2048, 0, 32, nullptr));
    strata::poly::cuda_bf16_tc_decode_override(0);
    CHECK(!strata::poly::cuda_bf16_tc_decode_enabled());
    strata::poly::cuda_bf16_tc_decode_override(-1);
    CHECK(!strata::poly::cuda_bf16_tc_decode_enabled());

    strata::poly::cuda_bf16_tc_r128_warm();
    CHECK(!strata::poly::cuda_bf16_tc_r128_enabled());
    strata::poly::cuda_bf16_tc_r128_override(1);
    CHECK(!strata::poly::cuda_bf16_tc_r128_enabled());
    CHECK(!strata::poly::try_cuda_bf16_tc_decode_r128(w1, w2, x, y1, y2, 2048, 32, 32, 104, nullptr));
    CHECK(!strata::poly::try_cuda_bf16_tc_decode_r128(w1, nullptr, x, y1, nullptr, 2048, 2048, 0, 128, nullptr,
                                                      y1, strata::poly::kBf16TcR128ScratchFloats));
    strata::poly::cuda_bf16_tc_r128_override(0);
    CHECK(!strata::poly::cuda_bf16_tc_r128_enabled());
    strata::poly::cuda_bf16_tc_r128_override(-1);
    CHECK(!strata::poly::cuda_bf16_tc_r128_enabled());
#endif
}

}  // namespace

int main() {
    test_env_parser();
    test_fit_boundaries();
    test_non_cuda_stubs();
    if (g_failed != 0) {
        std::fprintf(stderr, "bf16_tc_decode_host_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("bf16_tc_decode_host_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
