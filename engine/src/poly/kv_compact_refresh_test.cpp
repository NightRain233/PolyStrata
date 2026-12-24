// src/poly/kv_compact_refresh_test.cpp - unit tests for STRATA_POLY_LAZY_KV_COMPACT helpers.
#include "kv_compact_helper.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using strata::poly::TakeBoundGuard;
using strata::poly::kv_compact_update_bound_slice;
using strata::poly::parse_lazy_kv_compact_env;

int fails = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++fails;                                                                    \
        }                                                                               \
    } while (0)

struct TestKvLayer {
    void* k_primary;
    void* v_primary;
    void* k_aux;
    void* v_aux;
    void* k_q4;
    void* v_q4;
};

static_assert(!parse_lazy_kv_compact_env(nullptr));
static_assert(!parse_lazy_kv_compact_env(""));
static_assert(!parse_lazy_kv_compact_env("0"));
static_assert(!parse_lazy_kv_compact_env("false"));
static_assert(parse_lazy_kv_compact_env("1"));
static_assert(!parse_lazy_kv_compact_env("2"));
static_assert(!parse_lazy_kv_compact_env("10"));
static_assert(!parse_lazy_kv_compact_env("1 "));
static_assert(!parse_lazy_kv_compact_env(" 1"));
static_assert(!parse_lazy_kv_compact_env("true"));

void* tag_ptr(uintptr_t seq, uintptr_t layer, uintptr_t field) {
    return reinterpret_cast<void*>(0x10000000u + (seq << 16) + (layer << 8) + field);
}

TestKvLayer make_layer(int seq, int layer, uintptr_t salt = 0) {
    const uintptr_t s = static_cast<uintptr_t>(seq);
    const uintptr_t l = static_cast<uintptr_t>(layer);
    return TestKvLayer{
        tag_ptr(s, l, 1u + salt),
        tag_ptr(s, l, 2u + salt),
        tag_ptr(s, l, 3u + salt),
        tag_ptr(s, l, 4u + salt),
        tag_ptr(s, l, 5u + salt),
        tag_ptr(s, l, 6u + salt),
    };
}

bool bytes_equal(const void* a, const void* b, size_t n) {
    return n == 0 || std::memcmp(a, b, n) == 0;
}

void test_parse_env() {
    CHECK(!parse_lazy_kv_compact_env(nullptr));
    CHECK(!parse_lazy_kv_compact_env(""));
    CHECK(!parse_lazy_kv_compact_env("0"));
    CHECK(!parse_lazy_kv_compact_env("false"));
    CHECK(parse_lazy_kv_compact_env("1"));
    CHECK(!parse_lazy_kv_compact_env("2"));
    CHECK(!parse_lazy_kv_compact_env("10"));
    CHECK(!parse_lazy_kv_compact_env("true"));
    CHECK(!parse_lazy_kv_compact_env("on"));
    CHECK(!parse_lazy_kv_compact_env("yes"));
}

void test_update_bound_slice_normal_and_idempotent() {
    constexpr int kSeqs = 5;
    constexpr int kLayers = 10;
    std::vector<TestKvLayer> host(static_cast<size_t>(kSeqs * kLayers));
    for (int s = 0; s < kSeqs; ++s) {
        for (int l = 0; l < kLayers; ++l) {
            host[static_cast<size_t>(s * kLayers + l)] = make_layer(s, l);
        }
    }
    const std::vector<TestKvLayer> orig = host;

    // 1) Unchanged slices return false (0 H2D) and leave host untouched.
    for (int b : {0, 2, kSeqs - 1}) {
        std::vector<TestKvLayer> cur(host.begin() + b * kLayers, host.begin() + (b + 1) * kLayers);
        size_t off = 999, bytes = 999;
        CHECK(!kv_compact_update_bound_slice(host, kSeqs, b, kLayers, cur.data(), &off, &bytes));
        CHECK(off == 0 && bytes == 0);
        CHECK(bytes_equal(host.data(), orig.data(), host.size() * sizeof(TestKvLayer)));
    }

    // 2) Mutated slice at bound = 3 updates ONLY [3 * L, 4 * L) and preserves all j != 3 slices bit-identically.
    {
        constexpr int kBound = 3;
        std::vector<TestKvLayer> cur(host.begin() + kBound * kLayers, host.begin() + (kBound + 1) * kLayers);
        cur[0] = make_layer(kBound, 0, /*salt=*/0x40u);
        cur[kLayers - 1].v_q4 = nullptr;

        size_t off = 0, bytes = 0;
        CHECK(kv_compact_update_bound_slice(host, kSeqs, kBound, kLayers, cur.data(), &off, &bytes));
        CHECK(off == static_cast<size_t>(kBound * kLayers));
        CHECK(bytes == static_cast<size_t>(kLayers) * sizeof(TestKvLayer));
        CHECK(bytes_equal(host.data() + off, cur.data(), bytes));
        for (int s = 0; s < kSeqs; ++s) {
            if (s == kBound) continue;
            CHECK(bytes_equal(host.data() + static_cast<size_t>(s * kLayers),
                              orig.data() + static_cast<size_t>(s * kLayers),
                              static_cast<size_t>(kLayers) * sizeof(TestKvLayer)));
        }

        // 3) Re-calling immediately after update returns false (idempotent).
        off = 123;
        bytes = 456;
        CHECK(!kv_compact_update_bound_slice(host, kSeqs, kBound, kLayers, cur.data(), &off, &bytes));
        CHECK(off == 0 && bytes == 0);
    }

    // 4) Boundary slices bound = 0 and bound = kSeqs - 1, including optional null out pointers.
    {
        const std::vector<TestKvLayer> snap = host;
        std::vector<TestKvLayer> cur0(host.begin(), host.begin() + kLayers);
        cur0[4].k_primary = tag_ptr(99u, 4u, 1u);
        CHECK(kv_compact_update_bound_slice(host, kSeqs, 0, kLayers, cur0.data()));
        CHECK(bytes_equal(host.data(), cur0.data(), static_cast<size_t>(kLayers) * sizeof(TestKvLayer)));
        CHECK(bytes_equal(host.data() + kLayers, snap.data() + kLayers,
                          static_cast<size_t>((kSeqs - 1) * kLayers) * sizeof(TestKvLayer)));
        CHECK(!kv_compact_update_bound_slice(host, kSeqs, 0, kLayers, cur0.data()));

        const std::vector<TestKvLayer> snap2 = host;
        const int last = kSeqs - 1;
        std::vector<TestKvLayer> cur_last(host.begin() + last * kLayers, host.end());
        cur_last[kLayers - 1].v_aux = tag_ptr(99u, 9u, 4u);
        size_t off = 0, bytes = 0;
        CHECK(kv_compact_update_bound_slice(host, kSeqs, last, kLayers, cur_last.data(), &off, &bytes));
        CHECK(off == static_cast<size_t>(last * kLayers));
        CHECK(bytes == static_cast<size_t>(kLayers) * sizeof(TestKvLayer));
        CHECK(bytes_equal(host.data(), snap2.data(), static_cast<size_t>(last * kLayers) * sizeof(TestKvLayer)));
        CHECK(bytes_equal(host.data() + off, cur_last.data(), bytes));
    }
}

void test_update_bound_slice_fail_closed() {
    constexpr int kSeqs = 4;
    constexpr int kLayers = 6;
    std::vector<TestKvLayer> host(static_cast<size_t>(kSeqs * kLayers));
    for (int s = 0; s < kSeqs; ++s) {
        for (int l = 0; l < kLayers; ++l) {
            host[static_cast<size_t>(s * kLayers + l)] = make_layer(s, l);
        }
    }
    const std::vector<TestKvLayer> orig = host;
    std::vector<TestKvLayer> diff(static_cast<size_t>(kLayers));
    for (int l = 0; l < kLayers; ++l) diff[static_cast<size_t>(l)] = make_layer(99, l, 0x80u);

    auto expect_fail = [&](std::vector<TestKvLayer>& h, int n_seq, int bound, int kv_count, const TestKvLayer* cur) {
        const std::vector<TestKvLayer> before = h;
        size_t off = 777, bytes = 888;
        CHECK(!kv_compact_update_bound_slice(h, n_seq, bound, kv_count, cur, &off, &bytes));
        CHECK(off == 0 && bytes == 0);
        CHECK(h.size() == before.size());
        CHECK(bytes_equal(h.data(), before.data(), h.size() * sizeof(TestKvLayer)));
    };

    // Out-of-range bound
    expect_fail(host, kSeqs, -1, kLayers, diff.data());
    expect_fail(host, kSeqs, kSeqs, kLayers, diff.data());
    expect_fail(host, kSeqs, INT_MAX, kLayers, diff.data());
    expect_fail(host, kSeqs, INT_MIN, kLayers, diff.data());

    // Zero or negative kv_count / n_seq
    expect_fail(host, kSeqs, 0, 0, diff.data());
    expect_fail(host, kSeqs, 0, -1, diff.data());
    expect_fail(host, 0, 0, kLayers, diff.data());
    expect_fail(host, -2, 0, kLayers, diff.data());

    // Null cur pointer
    expect_fail(host, kSeqs, 0, kLayers, nullptr);

    // Mismatched host.size() (empty, partial/short, oversized)
    std::vector<TestKvLayer> empty_host;
    expect_fail(empty_host, kSeqs, 0, kLayers, diff.data());

    std::vector<TestKvLayer> short_host(static_cast<size_t>(kSeqs * kLayers - 1), make_layer(0, 0));
    expect_fail(short_host, kSeqs, 0, kLayers, diff.data());

    std::vector<TestKvLayer> long_host(static_cast<size_t>(kSeqs * kLayers + 1), make_layer(0, 0));
    expect_fail(long_host, kSeqs, 0, kLayers, diff.data());

    // Extreme multiplication inputs fail closed without overflow.
    expect_fail(host, INT_MAX, 0, INT_MAX, diff.data());

    CHECK(bytes_equal(host.data(), orig.data(), host.size() * sizeof(TestKvLayer)));
}

void test_take_bound_guard() {
    // Normal scope exit restores false.
    bool in_take_bound = false;
    {
        TakeBoundGuard guard(in_take_bound);
        CHECK(in_take_bound);
    }
    CHECK(!in_take_bound);

    // Exception unwind restores false.
    bool caught = false;
    try {
        TakeBoundGuard guard(in_take_bound);
        CHECK(in_take_bound);
        throw std::runtime_error("simulated alloc_caches failure");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(!in_take_bound);

    // Nested guards restore prior state accurately.
    {
        TakeBoundGuard outer(in_take_bound);
        CHECK(in_take_bound);
        {
            TakeBoundGuard inner(in_take_bound);
            CHECK(in_take_bound);
        }
        CHECK(in_take_bound);
    }
    CHECK(!in_take_bound);
}

}  // namespace

int main() {
    test_parse_env();
    test_update_bound_slice_normal_and_idempotent();
    test_update_bound_slice_fail_closed();
    test_take_bound_guard();
    if (fails) {
        std::fprintf(stderr, "kv_compact_refresh_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("kv_compact_refresh_test: ok");
    return 0;
}
