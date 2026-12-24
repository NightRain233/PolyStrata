#include "kv_cold_io_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

void test_env_parsers() {
    // STRATA_METAL_KV_COLD_IO_THREADS
    CHECK(parse_kv_cold_io_threads_env(nullptr) == 0);
    CHECK(parse_kv_cold_io_threads_env("") == 0);
    CHECK(parse_kv_cold_io_threads_env("0") == 0);
    CHECK(parse_kv_cold_io_threads_env("000") == 0);
    CHECK(parse_kv_cold_io_threads_env("-1") == 0);
    CHECK(parse_kv_cold_io_threads_env("-24") == 0);
    CHECK(parse_kv_cold_io_threads_env("+4") == 0);
    CHECK(parse_kv_cold_io_threads_env(" 4") == 0);
    CHECK(parse_kv_cold_io_threads_env("4 ") == 0);
    CHECK(parse_kv_cold_io_threads_env("4abc") == 0);
    CHECK(parse_kv_cold_io_threads_env("abc") == 0);
    CHECK(parse_kv_cold_io_threads_env("1.5") == 0);
    CHECK(parse_kv_cold_io_threads_env("0x10") == 0);
    CHECK(parse_kv_cold_io_threads_env("1") == 1);
    CHECK(parse_kv_cold_io_threads_env("2") == 2);
    CHECK(parse_kv_cold_io_threads_env("08") == 8);
    CHECK(parse_kv_cold_io_threads_env("16") == 16);
    CHECK(parse_kv_cold_io_threads_env("24") == 24);
    CHECK(parse_kv_cold_io_threads_env("64") == 64);
    CHECK(parse_kv_cold_io_threads_env("65") == kKvColdIoMaxThreads);
    CHECK(parse_kv_cold_io_threads_env("128") == kKvColdIoMaxThreads);
    CHECK(parse_kv_cold_io_threads_env("99999999999999999999999999999") == kKvColdIoMaxThreads);
    CHECK(parse_kv_cold_io_threads_env("99999999999999999999999999999x") == 0);

    // STRATA_METAL_QSA_HK_QKV_OVERLAP
    CHECK(parse_qsa_hk_qkv_overlap_env("1") == true);
    CHECK(parse_qsa_hk_qkv_overlap_env(nullptr) == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("0") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("2") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("01") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("10") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env(" 1") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("1 ") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("true") == false);
    CHECK(parse_qsa_hk_qkv_overlap_env("on") == false);
}

void test_pool_construction_and_unused_destroy() {
    {
        KvColdIoPool p_neg(-8);
        CHECK(p_neg.threads() == 1);
    }
    {
        KvColdIoPool p_zero(0);
        CHECK(p_zero.threads() == 1);
    }
    {
        KvColdIoPool p_one(1);
        CHECK(p_one.threads() == 1);
    }
    {
        KvColdIoPool p_four(4);
        CHECK(p_four.threads() == 4);
    }
    {
        KvColdIoPool p_clamp(999);
        CHECK(p_clamp.threads() == kKvColdIoMaxThreads);
    }
}

void test_pool_coverage_matrix() {
    const std::thread::id caller_id = std::this_thread::get_id();
    const int thread_counts[] = {1, 4, 24};
    const int item_counts[] = {-3, 0, 1, 7, 116, 1000};

    for (int nt : thread_counts) {
        KvColdIoPool pool(nt);
        CHECK(pool.threads() == nt);

        for (int n : item_counts) {
            if (n <= 0) {
                std::atomic<int> called{0};
                pool.run(n, [&](int) { called.fetch_add(1, std::memory_order_relaxed); });
                CHECK(called.load() == 0);
                continue;
            }
            std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
            for (auto& h : hits) h.store(0, std::memory_order_relaxed);
            std::atomic<int> on_caller{0};
            std::atomic<int> on_worker{0};

            pool.run(n, [&](int idx) {
                if (idx >= 0 && idx < n) {
                    hits[static_cast<size_t>(idx)].fetch_add(1, std::memory_order_relaxed);
                }
                if (std::this_thread::get_id() == caller_id) {
                    on_caller.fetch_add(1, std::memory_order_relaxed);
                } else {
                    on_worker.fetch_add(1, std::memory_order_relaxed);
                }
            });

            bool all_once = true;
            for (int i = 0; i < n; ++i) {
                if (hits[static_cast<size_t>(i)].load() != 1) {
                    all_once = false;
                    break;
                }
            }
            CHECK(all_once);
            if (nt == 1 || n == 1) {
                CHECK(on_caller.load() == n);
                CHECK(on_worker.load() == 0);
            } else {
                CHECK(on_caller.load() == 0);
                CHECK(on_worker.load() == n);
            }
        }
    }
}

void test_multi_epoch_reuse() {
    KvColdIoPool pool(8);
    const int sizes[] = {0, 1, 2, 13, 116, 500, 1, 0, 257, 64, 3, 1000};
    for (int round = 0; round < 5; ++round) {
        for (int n : sizes) {
            std::vector<int> out(static_cast<size_t>(std::max(0, n)), -1);
            pool.run(n, [&](int idx) {
                out[static_cast<size_t>(idx)] = idx * 3 + round;
            });
            bool ok = true;
            for (int i = 0; i < n; ++i) {
                if (out[static_cast<size_t>(i)] != i * 3 + round) {
                    ok = false;
                    break;
                }
            }
            CHECK(ok);
        }
    }
}

void test_exception_propagation_and_recovery() {
    // 1. Single-threaded inline pool exception + recovery.
    {
        KvColdIoPool pool(1);
        bool caught = false;
        try {
            pool.run(10, [](int idx) {
                if (idx == 4) throw std::runtime_error("inline-boom");
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "inline-boom");
        }
        CHECK(caught);

        std::vector<int> out(16, 0);
        pool.run(16, [&](int idx) { out[static_cast<size_t>(idx)] = idx + 1; });
        bool ok = true;
        for (int i = 0; i < 16; ++i) ok = ok && (out[static_cast<size_t>(i)] == i + 1);
        CHECK(ok);
    }

    // 2. Multi-threaded pool single & multi-item exceptions + early exit + recovery.
    {
        KvColdIoPool pool(12);
        bool caught = false;
        try {
            pool.run(200, [](int idx) {
                if (idx == 7) throw std::runtime_error("worker-boom");
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "worker-boom");
        }
        CHECK(caught);

        // Multiple workers throwing simultaneously must capture first exception cleanly and recover.
        bool multi_caught = false;
        try {
            pool.run(256, [](int idx) {
                if (idx % 3 == 0) throw std::logic_error("multi-boom");
            });
        } catch (const std::logic_error& e) {
            multi_caught = (std::string(e.what()) == "multi-boom");
        }
        CHECK(multi_caught);

        // Non-std::exception throw propagation.
        int caught_int = 0;
        try {
            pool.run(64, [](int idx) {
                if (idx == 5) throw 42;
            });
        } catch (int v) {
            caught_int = v;
        }
        CHECK(caught_int == 42);

        // Next epoch after multiple exceptions must still execute all items exactly once.
        std::vector<std::atomic<int>> hits(256);
        for (auto& h : hits) h.store(0, std::memory_order_relaxed);
        pool.run(256, [&](int idx) { hits[static_cast<size_t>(idx)].fetch_add(1, std::memory_order_relaxed); });
        bool all_once = true;
        for (int i = 0; i < 256; ++i) {
            if (hits[static_cast<size_t>(i)].load() != 1) {
                all_once = false;
                break;
            }
        }
        CHECK(all_once);
    }

    // 3. Clean destruction immediately after an uncaught-by-pool exception.
    {
        KvColdIoPool pool(8);
        bool caught = false;
        try {
            pool.run(64, [](int idx) {
                if (idx == 0) throw std::runtime_error("destroy-after-throw");
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
    }
}

void test_concurrent_caller_serialization() {
    KvColdIoPool pool(8);
    constexpr int kCallers = 4;
    constexpr int kRoundsPerCaller = 20;
    constexpr int kItems = 128;

    struct Span {
        int64_t lo = std::numeric_limits<int64_t>::max();
        int64_t hi = -1;
    };

    std::atomic<int64_t> global_seq{0};
    std::vector<Span> spans(static_cast<size_t>(kCallers * kRoundsPerCaller));
    std::atomic<bool> all_exact{true};

    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (int c = 0; c < kCallers; ++c) {
        callers.emplace_back([&, c] {
            for (int r = 0; r < kRoundsPerCaller; ++r) {
                std::vector<std::atomic<int>> hits(kItems);
                for (auto& h : hits) h.store(0, std::memory_order_relaxed);
                std::atomic<int64_t> lo{std::numeric_limits<int64_t>::max()};
                std::atomic<int64_t> hi{-1};

                pool.run(kItems, [&](int idx) {
                    const int64_t s = global_seq.fetch_add(1, std::memory_order_relaxed);
                    int64_t cur_lo = lo.load(std::memory_order_relaxed);
                    while (s < cur_lo && !lo.compare_exchange_weak(cur_lo, s, std::memory_order_relaxed)) {}
                    int64_t cur_hi = hi.load(std::memory_order_relaxed);
                    while (s > cur_hi && !hi.compare_exchange_weak(cur_hi, s, std::memory_order_relaxed)) {}
                    hits[static_cast<size_t>(idx)].fetch_add(1, std::memory_order_relaxed);
                });

                for (int i = 0; i < kItems; ++i) {
                    if (hits[static_cast<size_t>(i)].load() != 1) {
                        all_exact.store(false, std::memory_order_relaxed);
                    }
                }
                spans[static_cast<size_t>(c * kRoundsPerCaller + r)] = {lo.load(), hi.load()};
            }
        });
    }
    for (auto& t : callers) t.join();

    CHECK(all_exact.load());
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    bool non_overlapping = true;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].hi - spans[i].lo + 1 != kItems) {
            non_overlapping = false;
            break;
        }
        if (i > 0 && spans[i].lo <= spans[i - 1].hi) {
            non_overlapping = false;
            break;
        }
    }
    CHECK(non_overlapping);
}

}  // namespace

int main() {
    test_env_parsers();
    test_pool_construction_and_unused_destroy();
    test_pool_coverage_matrix();
    test_multi_epoch_reuse();
    test_exception_propagation_and_recovery();
    test_concurrent_caller_serialization();
    if (g_failed != 0) {
        std::fprintf(stderr, "kv_cold_io_pool_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("PASS kv_cold_io_pool_test (%d checks)\n", g_checks);
    return 0;
}
