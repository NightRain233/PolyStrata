// src/poly/cuda_cold_r1_policy_test.cpp - Host-only unit tests for Windows Cold-R1
// read_cached() flag policy, RingStagePipe async-overlap wait policy, and Aside::done()
// acquire-release completion semantics.

#include "cuda_cold_r1_policy.hpp"

#ifdef STRATA_POLY_TEST_WITH_ASIDE
#include "cpu_experts.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using strata::poly::cuda_agg_ring_acquire_needs_wait;
using strata::poly::resolve_cuda_agg_async_overlap;
using strata::poly::resolve_win_read_cached_normal;
using strata::poly::win_read_cached_create_flags;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "cuda_cold_r1_policy_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Compile-time constexpr checks for win_read_cached_create_flags and cuda_agg_ring_acquire_needs_wait.
constexpr uint32_t kFakeNormal = 0x00000080u;    // FILE_ATTRIBUTE_NORMAL
constexpr uint32_t kFakeSeqScan = 0x08000000u;   // FILE_FLAG_SEQUENTIAL_SCAN
static_assert(win_read_cached_create_flags(false, kFakeNormal, kFakeSeqScan) == kFakeSeqScan);
static_assert(win_read_cached_create_flags(true, kFakeNormal, kFakeSeqScan) == kFakeNormal);
static_assert(!cuda_agg_ring_acquire_needs_wait(false, false, 0, 0, -1, -1));
static_assert(!cuda_agg_ring_acquire_needs_wait(true, false, 0, 0, -1, -1));
static_assert(cuda_agg_ring_acquire_needs_wait(false, true, 2, 0, 0, 1));
static_assert(cuda_agg_ring_acquire_needs_wait(true, true, 2, -1, 0, 1));
static_assert(cuda_agg_ring_acquire_needs_wait(true, true, 0, 0, -1, 0));
static_assert(cuda_agg_ring_acquire_needs_wait(true, true, 1, 1, -1, 0));
static_assert(cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, -1, 1));
static_assert(cuda_agg_ring_acquire_needs_wait(true, true, 2, 1, 1, 1));
static_assert(!cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, 0, 1));

void test_env_resolvers() {
    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes"};
    const char* falsy[] = {"0", "off", "OFF", "false", "FALSE", "no", "NO", "2", "auto", " 1", "1 ", "true1", "bad"};

    // Unset / empty preserves tier_default.
    CHECK(!resolve_win_read_cached_normal(nullptr, false));
    CHECK(resolve_win_read_cached_normal(nullptr, true));
    CHECK(!resolve_win_read_cached_normal("", false));
    CHECK(resolve_win_read_cached_normal("", true));

    CHECK(!resolve_cuda_agg_async_overlap(nullptr, false));
    CHECK(resolve_cuda_agg_async_overlap(nullptr, true));
    CHECK(!resolve_cuda_agg_async_overlap("", false));
    CHECK(resolve_cuda_agg_async_overlap("", true));

    // Explicit truthy overrides tier_default=false and tier_default=true.
    for (const char* v : truthy) {
        CHECK(resolve_win_read_cached_normal(v, false));
        CHECK(resolve_win_read_cached_normal(v, true));
        CHECK(resolve_cuda_agg_async_overlap(v, false));
        CHECK(resolve_cuda_agg_async_overlap(v, true));
    }

    // Explicit falsy/unrecognized overrides tier_default=true and tier_default=false.
    for (const char* v : falsy) {
        CHECK(!resolve_win_read_cached_normal(v, false));
        CHECK(!resolve_win_read_cached_normal(v, true));
        CHECK(!resolve_cuda_agg_async_overlap(v, false));
        CHECK(!resolve_cuda_agg_async_overlap(v, true));
    }
}

void test_win_read_cached_create_flags() {
    CHECK(win_read_cached_create_flags(false, kFakeNormal, kFakeSeqScan) == kFakeSeqScan);
    CHECK(win_read_cached_create_flags(true, kFakeNormal, kFakeSeqScan) == kFakeNormal);
    CHECK(win_read_cached_create_flags(false, 0u, 0xFFFFFFFFu) == 0xFFFFFFFFu);
    CHECK(win_read_cached_create_flags(true, 0u, 0xFFFFFFFFu) == 0u);
}

void test_ring_acquire_needs_wait_truth_table() {
    // 1. async_pending == false -> ALWAYS false regardless of all other inputs.
    for (bool overlap : {false, true}) {
        for (int enq : {-1, 0, 1, 2, 4}) {
            for (int ci : {-2, -1, 0, 1, 2, 5}) {
                for (int q_slot : {-1, 0, 1, 2}) {
                    for (int a_slot : {-1, 0, 1, 2}) {
                        CHECK(!cuda_agg_ring_acquire_needs_wait(overlap, false, enq, ci, q_slot, a_slot));
                    }
                }
            }
        }
    }

    // 2. overlap_enabled == false && async_pending == true -> ALWAYS true (byte-identical legacy behavior).
    for (int enq : {-1, 0, 1, 2, 4}) {
        for (int ci : {-2, -1, 0, 1, 2, 5}) {
            for (int q_slot : {-1, 0, 1, 2}) {
                for (int a_slot : {-1, 0, 1, 2}) {
                    CHECK(cuda_agg_ring_acquire_needs_wait(false, true, enq, ci, q_slot, a_slot));
                }
            }
        }
    }

    // 3. overlap_enabled == true && async_pending == true -> exact boundary & slot matrix.
    // Hostile negative chunk_idx always waits.
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 3, -1, 0, 1));
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 0, -5, 0, 1));

    // Not yet enqueued (layer_enqueued_count <= chunk_idx) always waits before synchronous enqueue_next_for().
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 0, 0, 0, 1));
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 1, 1, 0, 2));
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 1, 2, 0, 2));
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, -1, 0, 0, 1));

    // Missing / negative queued_slot fails closed (waits).
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, -1, 1));
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, -1, -1));

    // Target chunk is the one currently staging on Aside (queued_slot == async_slot) -> waits.
    for (int s = 0; s < 4; ++s) {
        CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 3, 0, s, s));
        CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 3, 1, s, s));
        CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 3, 2, s, s));
    }

    // Target chunk already staged in a different slot (queued_slot != async_slot) -> overlap without waiting.
    for (int q = 0; q < 4; ++q) {
        for (int a = 0; a < 4; ++a) {
            if (q == a) continue;
            CHECK(!cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, q, a));
            CHECK(!cuda_agg_ring_acquire_needs_wait(true, true, 3, 1, q, a));
            CHECK(!cuda_agg_ring_acquire_needs_wait(true, true, 4, 3, q, a));
        }
    }

    // Simulated 3-slot RingStagePipe sequence:
    // - Chunk 0 in slot 0 (ready), chunk 1 in slot 1 (staging on Aside): acquiring chunk 0 does NOT wait.
    CHECK(!cuda_agg_ring_acquire_needs_wait(true, true, 2, 0, 0, 1));
    // - Next, acquiring chunk 1 while slot 1 is STILL staging on Aside: MUST wait.
    CHECK(cuda_agg_ring_acquire_needs_wait(true, true, 2, 1, 1, 1));
    // - Alternatively, if slot 1 finished at release_chunk(0) and chunk 2 kicked on Aside into slot 2:
    //   acquiring chunk 1 (slot 1 != async_slot 2) does NOT wait!
    CHECK(!cuda_agg_ring_acquire_needs_wait(true, true, 3, 1, 1, 2));
}

#ifdef STRATA_POLY_TEST_WITH_ASIDE
bool wait_until(const std::function<bool()>& pred, int timeout_ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

void test_aside_done_semantics() {
    using strata::poly::Aside;
    Aside aside;

    // 1. Idle Aside starts done()==true.
    CHECK(aside.done());
    aside.finish();
    CHECK(aside.done());

    // 2. Active task held on barrier: done()==false until released; then done()==true with release-acquire visibility.
    {
        std::atomic<bool> started{false};
        std::atomic<bool> release{false};
        int payload = 0;  // non-atomic write verified via Aside::done()'s acquire load
        std::function<void()> task = [&]() {
            started.store(true, std::memory_order_release);
            while (!release.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            payload = 42;
        };
        aside.start(task);
        CHECK(wait_until([&] { return started.load(std::memory_order_acquire); }));
        for (int i = 0; i < 10; ++i) {
            CHECK(!aside.done());
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        release.store(true, std::memory_order_release);
        CHECK(wait_until([&] { return aside.done(); }));
        // Acquire synchronization in Aside::done() guarantees payload is visible before finish().
        CHECK(payload == 42);
        aside.finish();
        CHECK(aside.done());
    }

    // 3. Exception inside task still sets done()==true, finish() rethrows cleanly once, and Aside stays reusable.
    {
        std::atomic<bool> started{false};
        std::atomic<bool> release{false};
        std::function<void()> failing_task = [&]() {
            started.store(true, std::memory_order_release);
            while (!release.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            throw std::runtime_error("aside boom");
        };
        aside.start(failing_task);
        CHECK(wait_until([&] { return started.load(std::memory_order_acquire); }));
        CHECK(!aside.done());
        release.store(true, std::memory_order_release);
        CHECK(wait_until([&] { return aside.done(); }));
        bool caught = false;
        try {
            aside.finish();
        } catch (const std::runtime_error& ex) {
            caught = std::strcmp(ex.what(), "aside boom") == 0;
        }
        CHECK(caught);
        CHECK(aside.done());
        // Second finish() must be a clean no-op (failed_ cleared via std::exchange).
        aside.finish();
        CHECK(aside.done());
    }

    // 4. Repeated cycles after exception verify clean reuse and acquire-release payload visibility.
    for (int iter = 1; iter <= 200; ++iter) {
        int val = 0;
        std::function<void()> cycle_task = [&]() { val = iter * 7 + 3; };
        aside.start(cycle_task);
        CHECK(wait_until([&] { return aside.done(); }));
        CHECK(val == iter * 7 + 3);
        aside.finish();
        CHECK(aside.done());
    }
}
#endif

}  // namespace

int main() {
    test_env_resolvers();
    test_win_read_cached_create_flags();
    test_ring_acquire_needs_wait_truth_table();
#ifdef STRATA_POLY_TEST_WITH_ASIDE
    test_aside_done_semantics();
#endif

    if (g_failures > 0) {
        std::fprintf(stderr, "cuda_cold_r1_policy_test: %d FAILED\n", g_failures);
        return 1;
    }
#ifdef STRATA_POLY_TEST_WITH_ASIDE
    std::printf("cuda_cold_r1_policy_test: ALL PASSED (with Aside::done() concurrency tests)\n");
#else
    std::printf("cuda_cold_r1_policy_test: ALL PASSED (policy tests only)\n");
#endif
    return 0;
}
