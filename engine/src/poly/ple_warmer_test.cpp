#include "ple_warmer.hpp"
#include "ple_warmer_os.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "psapi.lib")
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#endif

using namespace strata::poly;

namespace {

int g_failed = 0;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++g_failed;                                                                     \
        }                                                                                   \
    } while (0)

void test_ple_interior_pages() {
    constexpr size_t kPg = 4096;

    // Exact page-aligned range.
    const auto* aligned = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000000u));
    const PlePageRange r0 = ple_interior_pages(aligned, 3 * kPg, kPg);
    CHECK(!r0.empty());
    CHECK(r0.begin == uintptr_t(0x10000000u));
    CHECK(r0.end == uintptr_t(0x10003000u));
    CHECK(r0.bytes() == 3 * kPg);

    // Unaligned head (+64) and unaligned tail (+100): partial boundary pages excluded.
    const auto* unaligned = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000040u));
    const PlePageRange r1 = ple_interior_pages(unaligned, 3 * kPg + 100, kPg);
    CHECK(!r1.empty());
    CHECK(r1.begin == uintptr_t(0x10001000u));
    CHECK(r1.end == uintptr_t(0x10003000u));
    CHECK(r1.bytes() == 2 * kPg);

    // Sub-page and single-page unaligned spans straddling a boundary produce empty range.
    CHECK(ple_interior_pages(unaligned, 1024, kPg).empty());
    CHECK(ple_interior_pages(unaligned, kPg, kPg).empty());
    CHECK(ple_interior_pages(nullptr, 4 * kPg, kPg).empty());
    CHECK(ple_interior_pages(aligned, 0, kPg).empty());
    CHECK(ple_interior_pages(aligned, 4 * kPg, 0).empty());

    // Overflow protection near UINTPTR_MAX.
    const auto* near_max = reinterpret_cast<const uint8_t*>(std::numeric_limits<uintptr_t>::max() - 128);
    CHECK(ple_interior_pages(near_max, 4096, kPg).empty());
}

void test_chunked_release_aligned_and_unaligned() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 256 * 1024;
    std::vector<uint8_t> backing(4 * kChunk + 3 * kPg, 0x5Au);

    for (size_t head_off : {size_t(0), size_t(64), size_t(4095)}) {
        for (size_t tail_extra : {size_t(0), size_t(123), size_t(4095)}) {
            const uint8_t* base = backing.data() + head_off;
            const size_t total = 3 * kChunk + tail_extra;
            const PlePageRange expected = ple_interior_pages(base, total, kPg);
            CHECK(!expected.empty());

            std::vector<std::pair<uintptr_t, uintptr_t>> released;
            PleWarmer warmer;
            CHECK(!warmer.completed());
            CHECK(warmer.start(
                base, total, kPg, kChunk, nullptr,
                [&](const uint8_t* p, size_t n) {
                    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                    released.emplace_back(a, a + n);
                }));
            warmer.wait();

            CHECK(!warmer.active());
            CHECK(warmer.completed());
            // All chunks were released during warming, so active WS touched_bytes remains 0.
            CHECK(warmer.touched_bytes() == 0);
            CHECK(released.size() >= 3);

            // Verify every released span is page-aligned, inside expected, contiguous, with zero gaps or overlap.
            uintptr_t cursor = expected.begin;
            for (const auto& [a, b] : released) {
                CHECK(a % kPg == 0);
                CHECK(b % kPg == 0);
                CHECK(b > a);
                CHECK(a == cursor);
                CHECK(b <= expected.end);
                cursor = b;
            }
            CHECK(cursor == expected.end);
        }
    }
}

void test_no_release_mode_touched_and_idempotency() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 128 * 1024;
    std::vector<uint8_t> buf(3 * kChunk + 137, 0x3Cu);
    const PlePageRange interior = ple_interior_pages(buf.data(), buf.size(), kPg);

    size_t willneed_bytes = 0;
    PleWarmer warmer;
    CHECK(!warmer.completed());
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk,
        [&](const uint8_t*, size_t n) { willneed_bytes += n; }, nullptr));
    warmer.wait();

    CHECK(willneed_bytes == buf.size());
    CHECK(warmer.touched_bytes() == buf.size());
    CHECK(warmer.completed());

    int drop_calls = 0;
    auto drop_fn = [&](const uint8_t* p, size_t n) -> size_t {
        ++drop_calls;
        return ple_interior_pages(p, n, kPg).bytes();
    };

    // First drop advises once and resets touched_bytes to 0 and completed() to false.
    const size_t freed1 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 1);
    CHECK(freed1 == interior.bytes());
    CHECK(warmer.touched_bytes() == 0);
    CHECK(!warmer.completed());

    // Second idle non-forced drop is a strict no-op (idempotent).
    const size_t freed2 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 1);
    CHECK(freed2 == 0);

    // Emergency forced drop while idle re-advises (for OS readahead) without double-counting freed bytes.
    const size_t freed_force = warmer.drop_pages(buf.data(), buf.size(), /*force=*/true, drop_fn);
    CHECK(drop_calls == 2);
    CHECK(freed_force == 0);

    // Subsequent inference touch re-arms drop_pages(), capped at touched bytes (not full table size).
    warmer.note_touched(64 * 1024, buf.size());
    CHECK(warmer.touched_bytes() == 64 * 1024);
    const size_t freed3 = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, drop_fn);
    CHECK(drop_calls == 3);
    CHECK(freed3 == 64 * 1024);
    CHECK(warmer.touched_bytes() == 0);
}

void test_mid_warm_stop_drop_race_and_restart() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 64 * 1024;
    std::vector<uint8_t> buf(64 * kChunk, 0x7Eu);

    PleWarmer warmer;
    std::atomic<bool> entered_release{false};
    std::atomic<bool> warmer_in_callback{false};
    std::atomic<bool> saw_overlap{false};
    std::atomic<int> drop_calls{0};

    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk, nullptr,
        [&](const uint8_t*, size_t) {
            warmer_in_callback.store(true, std::memory_order_release);
            entered_release.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            warmer_in_callback.store(false, std::memory_order_release);
        }));

    // Wait until warmer is actively running inside chunk releases.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    CHECK(entered_release.load(std::memory_order_acquire));

    // Starting a second warmer while active must be rejected without disturbing the running thread.
    CHECK(!warmer.start(buf.data(), buf.size(), kPg, kChunk, nullptr, nullptr));

    // Direct drop_pages() while warmer is mid-flight stops/joins warmer first, then drops once with zero overlap.
    const size_t freed = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, [&](const uint8_t* p, size_t n) {
        if (warmer_in_callback.load(std::memory_order_acquire) || warmer.active()) {
            saw_overlap.store(true, std::memory_order_release);
        }
        drop_calls.fetch_add(1, std::memory_order_relaxed);
        return ple_interior_pages(p, n, kPg).bytes();
    });
    CHECK(!saw_overlap.load(std::memory_order_acquire));
    CHECK(drop_calls.load(std::memory_order_relaxed) == 1);
    CHECK(!warmer.active());
    CHECK(!warmer.completed());
    CHECK(freed == 0); // release_chunk mode already released chunks; no false freed inflation

    // Stopping early (without drop_pages) must leave completed() == false.
    entered_release.store(false, std::memory_order_release);
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk, nullptr,
        [&](const uint8_t*, size_t) {
            entered_release.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }));
    const auto deadline_early = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_release.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline_early) {
        std::this_thread::yield();
    }
    warmer.stop();
    CHECK(!warmer.active());
    CHECK(!warmer.completed());

    // Concurrent stop() + drop_pages() from two threads must also serialize cleanly without double-join or hang.
    entered_release.store(false, std::memory_order_release);
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk, nullptr,
        [&](const uint8_t*, size_t) {
            warmer_in_callback.store(true, std::memory_order_release);
            entered_release.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            warmer_in_callback.store(false, std::memory_order_release);
        }));
    const auto deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!entered_release.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline2) {
        std::this_thread::yield();
    }
    std::thread stopper([&] { warmer.stop(); });
    (void) warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, [&](const uint8_t* p, size_t n) {
        if (warmer_in_callback.load(std::memory_order_acquire) || warmer.active()) {
            saw_overlap.store(true, std::memory_order_release);
        }
        return ple_interior_pages(p, n, kPg).bytes();
    });
    stopper.join();
    CHECK(!saw_overlap.load(std::memory_order_acquire));
    CHECK(!warmer.active());

    // Repeated stop() calls are safe and never double-join or hang.
    warmer.stop();
    warmer.stop();
    CHECK(!warmer.active());

    // Clean restart after stop/drop works and finishes cleanly.
    CHECK(warmer.start(buf.data(), buf.size(), kPg, kChunk, nullptr, nullptr));
    warmer.wait();
    CHECK(!warmer.active());
    CHECK(warmer.completed());
    CHECK(warmer.touched_bytes() == buf.size());
    const size_t freed_after_restart =
        warmer.drop_pages(buf.data(), buf.size(), /*force=*/false,
                          [&](const uint8_t* p, size_t n) { return ple_interior_pages(p, n, kPg).bytes(); });
    CHECK(freed_after_restart == ple_interior_pages(buf.data(), buf.size(), kPg).bytes());
    CHECK(!warmer.completed());
}

void test_real_os_file_mmap_standby_release() {
    namespace fs = std::filesystem;
    const size_t pg = ple_os_page_bytes();
    CHECK(pg >= 4096);

    const size_t file_bytes = (size_t(8) << 20) + 12345;
    std::vector<uint8_t> pattern(file_bytes);
    for (size_t i = 0; i < file_bytes; ++i) {
        pattern[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    const fs::path path = fs::temp_directory_path() /
                          ("strata_ple_warmer_test_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        CHECK(out.is_open());
        if (!out.is_open()) return;
        out.write(reinterpret_cast<const char*>(pattern.data()), static_cast<std::streamsize>(pattern.size()));
        CHECK(out.good());
    }

    const uint8_t* view = nullptr;
#if defined(_WIN32)
    HANDLE fh = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    CHECK(fh != INVALID_HANDLE_VALUE);
    HANDLE mh = nullptr;
    if (fh != INVALID_HANDLE_VALUE) {
        mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CHECK(mh != nullptr);
        if (mh) view = static_cast<const uint8_t*>(MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0));
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    if (fd >= 0) {
        void* p = ::mmap(nullptr, file_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED) view = static_cast<const uint8_t*>(p);
        ::close(fd);
    }
#endif
    CHECK(view != nullptr);
    if (view) {
        // Test an unaligned interior slice (as in a GGUF tensor starting at a 64-byte offset).
        constexpr size_t kOff = 64;
        const uint8_t* base = view + kOff;
        const size_t total = file_bytes - kOff - 77;
        const PlePageRange interior = ple_interior_pages(base, total, pg);
        CHECK(!interior.empty());

        PleWarmer warmer;
#if defined(_WIN32)
        auto is_resident = [](const uint8_t* p) -> bool {
            PSAPI_WORKING_SET_EX_INFORMATION info{};
            info.VirtualAddress = const_cast<uint8_t*>(p);
            return QueryWorkingSetEx(GetCurrentProcess(), &info, sizeof(info)) != FALSE &&
                   info.VirtualAttributes.Valid != 0;
        };

        // 1. Warm with Windows chunk-by-chunk Working Set release to Standby List.
        CHECK(warmer.start(
            base, total, pg, size_t(2) << 20, nullptr,
            [](const uint8_t* p, size_t n) { (void) drop_ple_mmap_pages(p, n); }));
        warmer.wait();
        CHECK(!warmer.active());
        CHECK(warmer.touched_bytes() == 0);

        // Interior pages across the table must be out of active Working Set (on Standby List).
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(interior.begin);
        const uint8_t* p_mid = reinterpret_cast<const uint8_t*>(interior.begin + (interior.bytes() / (2 * pg)) * pg);
        const uint8_t* p_last = reinterpret_cast<const uint8_t*>(interior.end - pg);
        CHECK(!is_resident(p0));
        CHECK(!is_resident(p_mid));
        CHECK(!is_resident(p_last));

        // 2. Touching pages brings them into Working Set with exact intact bytes; drop_pages() releases them again.
        const uint8_t b0 = *static_cast<const volatile uint8_t*>(p0);
        const uint8_t b_mid = *static_cast<const volatile uint8_t*>(p_mid);
        const uint8_t b_last = *static_cast<const volatile uint8_t*>(p_last);
        CHECK(b0 == pattern[static_cast<size_t>(p0 - view)]);
        CHECK(b_mid == pattern[static_cast<size_t>(p_mid - view)]);
        CHECK(b_last == pattern[static_cast<size_t>(p_last - view)]);
        CHECK(is_resident(p0) && is_resident(p_mid) && is_resident(p_last));

        warmer.note_touched(3 * pg, total);
        const size_t freed = warmer.drop_pages(
            base, total, /*force=*/false, [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); });
        CHECK(freed == 3 * pg);
        CHECK(!is_resident(p0));
        CHECK(!is_resident(p_mid));
        CHECK(!is_resident(p_last));

        // Idempotent second drop while idle.
        CHECK(warmer.drop_pages(base, total, /*force=*/false,
                                [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); }) == 0);
#else
        // POSIX: warm with MADV_WILLNEED, then drop via MADV_DONTNEED and verify data remains intact.
        CHECK(warmer.start(
            base, total, pg, size_t(2) << 20, [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); }, nullptr));
        warmer.wait();
        CHECK(warmer.touched_bytes() == total);

        const size_t freed = warmer.drop_pages(
            base, total, /*force=*/false, [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); });
        CHECK(freed == interior.bytes());
        CHECK(warmer.drop_pages(base, total, /*force=*/false,
                                [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); }) == 0);
        // Verify file contents remain exact after MADV_DONTNEED.
        for (size_t off : {size_t(0), total / 3, total / 2, total - 1}) {
            CHECK(base[off] == pattern[kOff + off]);
        }
#endif

#if defined(_WIN32)
        UnmapViewOfFile(view);
#else
        ::munmap(const_cast<uint8_t*>(view), file_bytes);
#endif
    }
#if defined(_WIN32)
    if (mh) CloseHandle(mh);
    if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#endif
    std::error_code ec;
    fs::remove(path, ec);
}

void test_pause_resume_nested_and_underflow() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 64 * 1024;
    std::vector<uint8_t> buf(32 * kChunk, 0x4Bu);
    const PlePageRange expected = ple_interior_pages(buf.data(), buf.size(), kPg);

    PleWarmer warmer;
    // Underflow guard: repeated resume() at depth 0 stays at 0 and does not wrap to UINT32_MAX.
    CHECK(!warmer.paused());
    CHECK(warmer.pause_depth() == 0);
    warmer.resume();
    warmer.resume();
    CHECK(!warmer.paused());
    CHECK(warmer.pause_depth() == 0);

    // Null-pointer PauseGuard is a strict no-op.
    {
        PleWarmer::PauseGuard null_guard(static_cast<PleWarmer*>(nullptr));
        CHECK(!warmer.paused());
        CHECK(warmer.pause_depth() == 0);
    }

    // Nested ref-counted PauseGuard pauses active warming and only resumes once outer guard exits.
    std::atomic<int> chunks_seen{0};
    std::atomic<size_t> released_bytes{0};
    CHECK(warmer.start(
        buf.data(), buf.size(), kPg, kChunk,
        [&](const uint8_t*, size_t) {
            chunks_seen.fetch_add(1, std::memory_order_acq_rel);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        },
        [&](const uint8_t*, size_t n) { released_bytes.fetch_add(n, std::memory_order_acq_rel); },
        []() noexcept -> PleWarmerBackgroundGuard { return ple_warmer_enter_background(); }));

    const auto d0 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (chunks_seen.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < d0) {
        std::this_thread::yield();
    }
    CHECK(chunks_seen.load(std::memory_order_acquire) >= 2);

    {
        PleWarmer::PauseGuard outer(warmer);
        CHECK(warmer.paused());
        CHECK(warmer.pause_depth() == 1);
        {
            PleWarmer::PauseGuard inner(&warmer);
            CHECK(warmer.pause_depth() == 2);
            // Allow any in-flight chunk sleep (2 ms) to reach the pause checkpoint.
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const int snap1 = chunks_seen.load(std::memory_order_acquire);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            CHECK(chunks_seen.load(std::memory_order_acquire) == snap1);
        }
        // Releasing inner guard decrements 2 -> 1; warmer MUST remain paused until outer exits.
        CHECK(warmer.paused());
        CHECK(warmer.pause_depth() == 1);
        const int snap2 = chunks_seen.load(std::memory_order_acquire);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(chunks_seen.load(std::memory_order_acquire) == snap2);
    }

    CHECK(!warmer.paused());
    CHECK(warmer.pause_depth() == 0);
    warmer.wait();
    CHECK(!warmer.active());
    CHECK(chunks_seen.load(std::memory_order_acquire) == 32);
    CHECK(released_bytes.load(std::memory_order_acquire) == expected.bytes());
}

void test_stop_and_drop_pages_while_paused_no_deadlock() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 64 * 1024;
    std::vector<uint8_t> buf(64 * kChunk, 0x2Du);

    // 1. stop() while paused (with a PauseGuard held before start AND while blocked mid-warm) never deadlocks.
    {
        PleWarmer warmer;
        std::atomic<int> scope_entered{0};
        std::atomic<int> scope_exited{0};
        struct CountingScope {
            std::atomic<int>* entered = nullptr;
            std::atomic<int>* exited = nullptr;
            CountingScope(std::atomic<int>* en, std::atomic<int>* ex) noexcept : entered(en), exited(ex) {
                entered->fetch_add(1, std::memory_order_acq_rel);
            }
            ~CountingScope() { exited->fetch_add(1, std::memory_order_acq_rel); }
            CountingScope(const CountingScope&) = delete;
            CountingScope& operator=(const CountingScope&) = delete;
            CountingScope(CountingScope&&) = delete;
            CountingScope& operator=(CountingScope&&) = delete;
        };

        PleWarmer::PauseGuard hold_pause(warmer);
        CHECK(warmer.paused());
        CHECK(warmer.start(
            buf.data(), buf.size(), kPg, kChunk, nullptr, nullptr,
            [&]() noexcept -> CountingScope { return CountingScope{&scope_entered, &scope_exited}; }));

        const auto d = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (scope_entered.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < d) {
            std::this_thread::yield();
        }
        CHECK(scope_entered.load(std::memory_order_acquire) == 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        // Warmer is blocked on pause_cv_ while PauseGuard is still held; stop() must wake and join cleanly.
        warmer.stop();
        CHECK(!warmer.active());
        CHECK(scope_exited.load(std::memory_order_acquire) == 1);
    }

    // 2. drop_pages() while paused mid-warm never deadlocks and runs drop_fn cleanly after join.
    {
        PleWarmer warmer;
        std::atomic<int> chunks_seen{0};
        CHECK(warmer.start(
            buf.data(), buf.size(), kPg, kChunk,
            [&](const uint8_t*, size_t) {
                chunks_seen.fetch_add(1, std::memory_order_acq_rel);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            },
            nullptr));
        const auto d = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (chunks_seen.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < d) {
            std::this_thread::yield();
        }
        CHECK(chunks_seen.load(std::memory_order_acquire) >= 2);
        PleWarmer::PauseGuard hold_pause(warmer);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        int drop_calls = 0;
        const size_t freed = warmer.drop_pages(buf.data(), buf.size(), /*force=*/false, [&](const uint8_t* p, size_t n) {
            ++drop_calls;
            CHECK(!warmer.active());
            return ple_interior_pages(p, n, kPg).bytes();
        });
        CHECK(drop_calls == 1);
        CHECK(!warmer.active());
        CHECK(freed > 0);
        CHECK(warmer.touched_bytes() == 0);
    }
}

void test_parallel_warmer_completion_pause_stop_and_drop() {
    constexpr size_t kPg = 4096;
    constexpr size_t kChunk = 64 * 1024;
    // 12 MiB + odd tail so 4 and 8 disjoint page-aligned slices all have >= 64 pages and cover tail cleanly.
    std::vector<uint8_t> buf((size_t(12) << 20) + 777, 0xA5u);
    const PlePageRange interior = ple_interior_pages(buf.data(), buf.size(), kPg);

    // 1. Parallel completion (n_threads = 8): exact willneed byte coverage, touched_bytes, completed(), drop_pages() reset.
    {
        std::atomic<size_t> willneed_bytes{0};
        PleWarmer warmer;
        CHECK(warmer.start(
            buf.data(), buf.size(), kPg, kChunk,
            [&](const uint8_t*, size_t n) { willneed_bytes.fetch_add(n, std::memory_order_relaxed); },
            nullptr, nullptr, /*n_threads=*/8));
        warmer.wait();
        CHECK(!warmer.active());
        CHECK(warmer.completed());
        CHECK(willneed_bytes.load(std::memory_order_acquire) == buf.size());
        CHECK(warmer.touched_bytes() == buf.size());

        const size_t freed = warmer.drop_pages(
            buf.data(), buf.size(), /*force=*/false,
            [&](const uint8_t* p, size_t n) { return ple_interior_pages(p, n, kPg).bytes(); });
        CHECK(freed == interior.bytes());
        CHECK(!warmer.completed());
        CHECK(warmer.touched_bytes() == 0);
    }

    // 2. Parallel PauseGuard pause/resume wakes ALL helper threads without deadlock.
    {
        std::atomic<size_t> chunks_done{0};
        PleWarmer warmer;
        {
            PleWarmer::PauseGuard hold(warmer);
            CHECK(warmer.start(
                buf.data(), buf.size(), kPg, kChunk,
                [&](const uint8_t*, size_t) {
                    chunks_done.fetch_add(1, std::memory_order_acq_rel);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                },
                nullptr, nullptr, /*n_threads=*/4));
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            CHECK(chunks_done.load(std::memory_order_acquire) == 0);
        }  // PauseGuard::~PauseGuard -> notify_all() wakes coordinator + all helpers!
        warmer.wait();
        CHECK(!warmer.active());
        CHECK(warmer.completed());
        CHECK(warmer.touched_bytes() == buf.size());
        CHECK(chunks_done.load(std::memory_order_acquire) >= 4);
    }

    // 3. Mid-run stop() under PauseGuard aborts all parallel helpers cleanly with completed() == false.
    {
        std::atomic<int> entered{0};
        PleWarmer warmer;
        CHECK(warmer.start(
            buf.data(), buf.size(), kPg, kChunk,
            [&](const uint8_t*, size_t) {
                entered.fetch_add(1, std::memory_order_acq_rel);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            },
            nullptr, nullptr, /*n_threads=*/4));
        const auto d = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (entered.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < d) {
            std::this_thread::yield();
        }
        CHECK(entered.load(std::memory_order_acquire) >= 2);
        {
            PleWarmer::PauseGuard hold(warmer);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            warmer.stop();
        }
        CHECK(!warmer.active());
        CHECK(!warmer.completed());
    }
}

void test_host_numa_slab_parsers_and_budget() {
    // 1. parse_linux_numa_node_list: single node, ranges, multi-range, whitespace, duplicates, invalid.
    {
        const auto m0 = parse_linux_numa_node_list("0\n");
        CHECK(m0.node_count == 1 && m0.has_node(0) && !m0.has_node(1) && m0.maxnode == 2);

        const auto m01 = parse_linux_numa_node_list("0-1\n");
        CHECK(m01.node_count == 2 && m01.has_node(0) && m01.has_node(1) && !m01.has_node(2) && m01.maxnode == 3);

        const auto m023 = parse_linux_numa_node_list("0,2-3\n");
        CHECK(m023.node_count == 3 && m023.has_node(0) && !m023.has_node(1) &&
              m023.has_node(2) && m023.has_node(3) && !m023.has_node(4) && m023.maxnode == 5);

        const auto m_dup = parse_linux_numa_node_list(" 0 , 0-1 , 4-5 \r\n");
        CHECK(m_dup.node_count == 4 && m_dup.has_node(0) && m_dup.has_node(1) &&
              !m_dup.has_node(2) && m_dup.has_node(4) && m_dup.has_node(5) && m_dup.maxnode == 7);

        // Invalid / hostile inputs must fail closed to empty mask.
        for (const char* bad : {static_cast<const char*>(nullptr), "", "   \n", "abc", "3-1", "-1",
                                "0-", "0,abc", "0,,1", "1-2-3", "999999999999999999999999999"}) {
            const auto mb = parse_linux_numa_node_list(bad);
            CHECK(mb.node_count == 0 && mb.maxnode == 0);
        }
    }

    // 2. parse_linux_meminfo_available_bytes.
    {
        const char* sample =
            "MemTotal:       528000000 kB\n"
            "MemFree:         12000000 kB\n"
            "MemAvailable:   419430400 kB\n"
            "Buffers:           100000 kB\n";
        CHECK(parse_linux_meminfo_available_bytes(sample) == size_t(419430400ULL) * 1024u);
        CHECK(parse_linux_meminfo_available_bytes(nullptr) == 0);
        CHECK(parse_linux_meminfo_available_bytes("MemFree: 123 kB\n") == 0);
        CHECK(parse_linux_meminfo_available_bytes("MemAvailable: abc kB\n") == 0);
    }

    // 3. compute_mlock_budget_bytes (RLIM_INFINITY, reserve headroom, <= 75% RLIMIT_MEMLOCK, hard cap).
    {
        constexpr size_t kGiB = size_t(1) << 30;
        constexpr size_t kMiB = size_t(1) << 20;
        CHECK(compute_mlock_budget_bytes(/*unlimited=*/true, 0, 8 * kGiB, 16 * kGiB) == 16 * kGiB);
        CHECK(compute_mlock_budget_bytes(false, 64 * kGiB, 8 * kGiB, 16 * kGiB) == 16 * kGiB);
        CHECK(compute_mlock_budget_bytes(false, 20 * kGiB, 8 * kGiB, 16 * kGiB) == 12 * kGiB);
        CHECK(compute_mlock_budget_bytes(false, 16 * kGiB, 8 * kGiB, 16 * kGiB) == 8 * kGiB);
        CHECK(compute_mlock_budget_bytes(false, 8 * kGiB, 8 * kGiB, 16 * kGiB) == 0);
        CHECK(compute_mlock_budget_bytes(false, 64 * kMiB, 8 * kGiB, 16 * kGiB) == 0);
        // 75% clamp active when rlim_cur=40 GiB, reserve=2 GiB, hard_cap=35 GiB -> min(35, 38, 30) = 30 GiB.
        CHECK(compute_mlock_budget_bytes(false, 40 * kGiB, 2 * kGiB, 35 * kGiB) == 30 * kGiB);
    }

    // 4. Linux cgroup v2/v1 parsers & memory room clamping (MEDIUM-3).
    {
        uint64_t v = 0;
        CHECK(parse_linux_cgroup_u64("17179869184\n", v) && v == 17179869184ULL);
        CHECK(parse_linux_cgroup_u64("  0  \r\n", v) && v == 0ULL);
        CHECK(!parse_linux_cgroup_u64("max\n", v));
        CHECK(!parse_linux_cgroup_u64("", v));
        CHECK(!parse_linux_cgroup_u64(nullptr, v));
        CHECK(!parse_linux_cgroup_u64("-100\n", v));
        CHECK(!parse_linux_cgroup_u64("123abc\n", v));
        CHECK(!parse_linux_cgroup_u64("99999999999999999999999999999\n", v));

        // Exact token boundary: `file_mapped` must NOT match `file`.
        const char* stat_v2 = "anon 1000\nfile_mapped 7777\nfile 4096\nkernel 500\n";
        CHECK(parse_linux_cgroup_stat_key(stat_v2, "file") == 4096ULL);
        CHECK(parse_linux_cgroup_stat_key(stat_v2, "anon") == 1000ULL);
        CHECK(parse_linux_cgroup_stat_key(stat_v2, "missing") == 0ULL);
        CHECK(parse_linux_cgroup_stat_key("file_mapped 7777\n", "file") == 0ULL);
        CHECK(parse_linux_cgroup_stat_key("file 123bad\n", "file") == 0ULL);

        char cg_path[128]{};
        CHECK(parse_linux_cgroup_v2_path("0::/user.slice/user-1000.slice\n", cg_path, sizeof(cg_path)) &&
              std::strcmp(cg_path, "/user.slice/user-1000.slice") == 0);
        CHECK(parse_linux_cgroup_v2_path("1:name=systemd:/a\n0::/\n", cg_path, sizeof(cg_path)) &&
              std::strcmp(cg_path, "/") == 0);
        CHECK(!parse_linux_cgroup_v2_path("0::/a/../b\n", cg_path, sizeof(cg_path)));
        CHECK(!parse_linux_cgroup_v2_path("0::relative\n", cg_path, sizeof(cg_path)));
        CHECK(!parse_linux_cgroup_v2_path("5:memory:/docker/abc\n", cg_path, sizeof(cg_path)));

        CHECK(parse_linux_cgroup_v1_memory_path("6:cpu,cpuacct:/\n4:memory:/kubepods/pod1\n", cg_path, sizeof(cg_path)) &&
              std::strcmp(cg_path, "/kubepods/pod1") == 0);
        CHECK(parse_linux_cgroup_v1_memory_path("4:blkio,memory,pids:/grp\n", cg_path, sizeof(cg_path)) &&
              std::strcmp(cg_path, "/grp") == 0);
        CHECK(!parse_linux_cgroup_v1_memory_path("4:memory_other:/grp\n", cg_path, sizeof(cg_path)));
        CHECK(!parse_linux_cgroup_v1_memory_path("4:memory:/a/../b\n", cg_path, sizeof(cg_path)));

        constexpr size_t kUnlim = ~size_t(0);
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        CHECK(compute_linux_cgroup_room_bytes(false, 0, 0, 0) == kUnlim);
        CHECK(compute_linux_cgroup_room_bytes(true, 9223372036854771712ULL, 10 * kGiB, 0) == kUnlim);
        // Limit 16 GiB, current 10 GiB, reclaimable file 4 GiB -> held 6 GiB -> room 10 GiB.
        CHECK(compute_linux_cgroup_room_bytes(true, 16 * kGiB, 10 * kGiB, 4 * kGiB) == size_t(10) * size_t(kGiB));
        // Over limit -> clamped cleanly to 0.
        CHECK(compute_linux_cgroup_room_bytes(true, 8 * kGiB, 12 * kGiB, 2 * kGiB) == 0u);
    }
}

void test_ple_mlock_budget_and_drop() {
    reset_ple_mlock_state_for_test();
    const size_t pg = ple_os_page_bytes();
    CHECK(pg >= 4096);

    // 1. budget == 0 is a strict no-op on every OS.
    {
        std::vector<uint8_t> buf(8 * pg, 0x11u);
        CHECK(ple_try_mlock_pages(buf.data(), buf.size(), /*budget_bytes=*/0) == 0);
        CHECK(ple_mlocked_bytes() == 0);
        CHECK(!ple_mlock_failed());
    }

    // 2. cuda_ple_mlock_active() respects STRATA_CUDA_AUTOTUNE=0 rollback and tier defaults.
    {
        using namespace strata::poly::cuda_detail;
        CudaTierDefaults d{};
        d.cuda_hk_regslab_ple_mlock = true;
        set_active_cuda_tier_defaults(d);
        set_cuda_autotune_override_for_test(0);
        CHECK(!cuda_ple_mlock_active());
        set_cuda_autotune_override_for_test(1);
#if defined(__linux__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__)
        CHECK(cuda_ple_mlock_active());
#else
        CHECK(!cuda_ple_mlock_active());
#endif
        reset_active_cuda_tier_defaults();
        CHECK(!cuda_ple_mlock_active());
        set_cuda_autotune_override_for_test(-1);
    }

#if defined(__linux__)
    // 3. Multi-threaded CAS budget cap + exact munlock inside drop_ple_mmap_pages() on real mmap memory.
    {
        reset_ple_mlock_state_for_test();
        constexpr size_t kSlices = 16;
        const size_t total_bytes = kSlices * pg;
        void* raw = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED);
        if (raw != MAP_FAILED) {
            auto* base = static_cast<uint8_t*>(raw);
            std::memset(base, 0x33, total_bytes);

            // Cap budget at 4 pages across 16 concurrent threads requesting 1 page each.
            const size_t budget = 4 * pg;
            std::atomic<size_t> sum_locked{0};
            std::vector<std::thread> threads;
            threads.reserve(kSlices);
            for (size_t i = 0; i < kSlices; ++i) {
                threads.emplace_back([&, i]() {
                    const size_t got = ple_try_mlock_pages(base + i * pg, pg, budget);
                    sum_locked.fetch_add(got, std::memory_order_acq_rel);
                });
            }
            for (auto& th : threads) th.join();

            // Even in ultra-restricted containers where mlock fails with EPERM/ENOMEM,
            // ple_mlocked_bytes() MUST stay <= budget and match sum_locked!
            CHECK(ple_mlocked_bytes() <= budget);
            CHECK(ple_mlocked_bytes() == sum_locked.load(std::memory_order_acquire));
            if (!ple_mlock_failed()) {
                CHECK(ple_mlocked_bytes() == budget);
                CHECK(sum_locked.load(std::memory_order_acquire) == budget);
            }

            // drop_ple_mmap_pages() unlocks cleanly and resets ple_mlocked_bytes() to 0.
            const size_t dropped = drop_ple_mmap_pages(base, total_bytes);
            CHECK(dropped == total_bytes);
            CHECK(ple_mlocked_bytes() == 0);
            CHECK(!ple_mlock_failed());

            // 4. Single-shot onfault=true clamps to page-aligned budget prefix and unlocks cleanly.
            const size_t prefix_budget = 6 * pg + (pg / 2);
            const size_t got_onfault = ple_try_mlock_pages(base, total_bytes, prefix_budget, /*onfault=*/true);
            CHECK(ple_mlocked_bytes() == got_onfault);
            if (!ple_mlock_failed()) {
                CHECK(got_onfault == 6 * pg);
            }
            CHECK(drop_ple_mmap_pages(base, total_bytes) == total_bytes);
            CHECK(ple_mlocked_bytes() == 0);

            // 5. PleWarmer::start() invokes the registered range-prepare hook ONCE before background chunks run,
            //    stop() retains the prepared lock while hot, and drop_pages() / ~PleWarmer() / re-entry release it.
            CHECK(ple_range_prepare_hook().load(std::memory_order_acquire) == &ple_prepare_range_mlock);
            CHECK(ple_range_release_hook().load(std::memory_order_acquire) == &ple_release_range_mlock);
            const bool can_full_mlock =
                host_linux_available_ram_bytes() >= (size_t(24) << 30) &&
                host_linux_mlock_budget_bytes(size_t(8) << 30, size_t(16) << 30) >= total_bytes;
            {
                PleWarmer warmer;
                set_ple_mlock_active_override_for_test(1);
                CHECK(warmer.start(
                    base, total_bytes, pg, 4 * pg,
                    [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); },
                    nullptr));
                warmer.wait();
                if (can_full_mlock && !ple_mlock_failed()) {
                    CHECK(ple_mlocked_bytes() == total_bytes);
                }
                // stop() MUST NOT unlock hot PLE pages.
                const size_t before_stop = ple_mlocked_bytes();
                warmer.stop();
                CHECK(ple_mlocked_bytes() == before_stop);
                // drop_pages() releases tracked lock cleanly.
                CHECK(warmer.drop_pages(base, total_bytes, /*force=*/true,
                                        [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); }) ==
                      total_bytes);
                CHECK(ple_mlocked_bytes() == 0);
            }

            // 6. HIGH-1: 3-round reload via ~PleWarmer() destructor leaks 0 bytes of mlock budget.
            for (int round = 0; round < 3; ++round) {
                void* r_raw = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                CHECK(r_raw != MAP_FAILED);
                if (r_raw != MAP_FAILED) {
                    auto* r_base = static_cast<uint8_t*>(r_raw);
                    std::memset(r_base, static_cast<int>(0x40 + round), total_bytes);
                    {
                        PleWarmer w;
                        set_ple_mlock_active_override_for_test(1);
                        CHECK(w.start(
                            r_base, total_bytes, pg, 4 * pg,
                            [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); },
                            nullptr));
                        w.wait();
                        if (can_full_mlock && !ple_mlock_failed()) {
                            CHECK(ple_mlocked_bytes() == total_bytes);
                        }
                    }  // ~PleWarmer() MUST unlock before munmap!
                    CHECK(ple_mlocked_bytes() == 0);
                    ::munmap(r_raw, total_bytes);
                }
            }

            // 7. HIGH-1: Multi-engine isolation + prefix-clamped exact span deduction + start() re-entry release.
            void* raw_b = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            void* raw_c = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(raw_b != MAP_FAILED && raw_c != MAP_FAILED);
            if (raw_b != MAP_FAILED && raw_c != MAP_FAILED) {
                auto* base_b = static_cast<uint8_t*>(raw_b);
                auto* base_c = static_cast<uint8_t*>(raw_c);
                std::memset(base_b, 0x55, total_bytes);
                std::memset(base_c, 0x66, total_bytes);

                // Engine A locks prefix-clamped 6*pg out of 16*pg; duplicate call is idempotent no-op.
                const size_t lock_a = ple_try_mlock_pages(base, total_bytes, 6 * pg, /*onfault=*/true);
                CHECK(ple_try_mlock_pages(base, total_bytes, 16 * pg, /*onfault=*/true) == 0);
                // Engine B locks 4*pg from a combined 10*pg budget.
                const size_t lock_b = ple_try_mlock_pages(base_b, 4 * pg, 10 * pg, /*onfault=*/true);
                CHECK(ple_mlocked_bytes() == lock_a + lock_b);
                if (!ple_mlock_failed()) {
                    CHECK(lock_a == 6 * pg && lock_b == 4 * pg);
                }

                // Engine C (never locked, e.g. --ple-direct) calls drop_ple_mmap_pages(): MUST NOT alter Engine A/B!
                CHECK(drop_ple_mmap_pages(base_c, total_bytes) == total_bytes);
                CHECK(ple_mlocked_bytes() == lock_a + lock_b);

                // Dropping Engine A's full 16*pg range MUST deduct ONLY its exact tracked 6*pg (leaving Engine B's 4*pg)!
                CHECK(drop_ple_mmap_pages(base, total_bytes) == total_bytes);
                CHECK(ple_mlocked_bytes() == lock_b);
                // Duplicate drop on Engine A is a strict no-op (must NOT touch Engine B!).
                CHECK(drop_ple_mmap_pages(base, total_bytes) == total_bytes);
                CHECK(ple_mlocked_bytes() == lock_b);

                // Drop Engine B cleanly.
                CHECK(drop_ple_mmap_pages(base_b, 4 * pg) == 4 * pg);
                CHECK(ple_mlocked_bytes() == 0);

                // start() re-entry onto a different range releases the old range first.
                {
                    PleWarmer w;
                    set_ple_mlock_active_override_for_test(1);
                    CHECK(w.start(
                        base, total_bytes, pg, 4 * pg,
                        [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); },
                        nullptr));
                    w.wait();
                    const size_t first_locked = ple_mlocked_bytes();
                    CHECK(w.start(
                        base_b, total_bytes, pg, 4 * pg,
                        [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); },
                        nullptr));
                    w.wait();
                    // Old range was released before preparing new range -> total equals 1x table, NOT 2x!
                    CHECK(ple_mlocked_bytes() == first_locked);
                }
                CHECK(ple_mlocked_bytes() == 0);

                ::munmap(raw_b, total_bytes);
                ::munmap(raw_c, total_bytes);
            }

            // 8. HIGH-1: Transient mlock failure (unmapped address -> ENOMEM) rolls back cleanly
            //    and MUST NOT permanently poison subsequent valid mlock calls.
            {
                void* unmapped = ::mmap(nullptr, 2 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                CHECK(unmapped != MAP_FAILED);
                if (unmapped != MAP_FAILED) {
                    ::munmap(unmapped, 2 * pg);
                    const size_t bad = ple_try_mlock_pages(static_cast<const uint8_t*>(unmapped), 2 * pg, 8 * pg,
                                                           /*onfault=*/true);
                    CHECK(bad == 0);
                    CHECK(ple_mlocked_bytes() == 0);
                    CHECK(ple_mlock_failed());

                    // Immediately locking valid memory must still succeed and clear failed state!
                    const size_t ok = ple_try_mlock_pages(base, 4 * pg, 8 * pg, /*onfault=*/true);
                    if (ok > 0) {
                        CHECK(ok == 4 * pg);
                        CHECK(ple_mlocked_bytes() == 4 * pg);
                        CHECK(!ple_mlock_failed());
                        CHECK(drop_ple_mmap_pages(base, 4 * pg) == 4 * pg);
                        CHECK(ple_mlocked_bytes() == 0);
                    }
                }
            }

            ::munmap(raw, total_bytes);
        }
        reset_ple_mlock_state_for_test();
    }
#endif
}

}  // namespace

int main() {
    test_ple_interior_pages();
    test_chunked_release_aligned_and_unaligned();
    test_no_release_mode_touched_and_idempotency();
    test_mid_warm_stop_drop_race_and_restart();
    test_real_os_file_mmap_standby_release();
    test_pause_resume_nested_and_underflow();
    test_stop_and_drop_pages_while_paused_no_deadlock();
    test_parallel_warmer_completion_pause_stop_and_drop();
    test_host_numa_slab_parsers_and_budget();
    test_ple_mlock_budget_and_drop();
    if (g_failed) {
        std::fprintf(stderr, "poly_ple_warmer_test: %d failed\n", g_failed);
        return 1;
    }
    std::printf("poly_ple_warmer_test: ok\n");
    return 0;
}
