// src/poly/hk_slab_pool_test.cpp - Host-only unit tests for HkSlabPool.
#include "hk_slab_pool.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

struct MockRawMem {
    size_t max_single_bytes = SIZE_MAX;
    size_t fail_after_allocs = SIZE_MAX;
    size_t alloc_calls = 0;
    size_t free_calls = 0;
    std::vector<size_t> attempted_sizes;
    std::map<uint8_t*, std::vector<uint8_t>> live;
    static constexpr uintptr_t kDevBias = 0x100000000ULL;

    strata::poly::HkSlabPool::RawAllocFn alloc_fn() {
        return [this](size_t bytes) -> strata::poly::HkChunkHandle {
            attempted_sizes.push_back(bytes);
            if (bytes > max_single_bytes || alloc_calls >= fail_after_allocs) {
                return {nullptr, nullptr};
            }
            // Over-allocate slightly so base pointer is 256-byte aligned.
            std::vector<uint8_t> buf(bytes + 256, 0xCC);
            uintptr_t raw = reinterpret_cast<uintptr_t>(buf.data());
            uintptr_t aligned = (raw + 255u) & ~uintptr_t(255u);
            uint8_t* hp = reinterpret_cast<uint8_t*>(aligned);
            uint8_t* dp = reinterpret_cast<uint8_t*>(aligned ^ kDevBias);
            live.emplace(hp, std::move(buf));
            ++alloc_calls;
            return {hp, dp};
        };
    }

    strata::poly::HkSlabPool::RawFreeFn free_fn() {
        return [this](strata::poly::HkChunkHandle h) {
            auto it = live.find(h.host);
            check(it != live.end(), "mock raw_free: freeing unknown or already-freed slab");
            if (it != live.end()) {
                live.erase(it);
                ++free_calls;
            }
        };
    }
};

void test_suballocation_and_alignment() {
    using namespace strata::poly;
    check(HkSlabPool::align_up(0) == 256, "align_up(0) == 256");
    check(HkSlabPool::align_up(1) == 256, "align_up(1) == 256");
    check(HkSlabPool::align_up(256) == 256, "align_up(256) == 256");
    check(HkSlabPool::align_up(300) == 512, "align_up(300) == 512");
    check(HkSlabPool::align_up(288 * 8192) == 288 * 8192, "NVFP4 8192-row chunk is already 256B-aligned");
    check(HkSlabPool::align_up(SIZE_MAX) == 0, "align_up overflow returns 0");

    MockRawMem mem;
    {
        HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/8, /*max_warm_empty_slabs=*/2);
        std::vector<HkChunkHandle> chunks;
        std::set<uint8_t*> seen_host;
        std::set<uint8_t*> seen_dev;
        // Request 20 chunks of 300 B (stride = 512 B) -> needs ceil(20 / 8) = 3 slabs!
        for (int i = 0; i < 20; ++i) {
            HkChunkHandle h = pool.alloc_chunk(300);
            check(h.host != nullptr && h.dev != nullptr, "alloc_chunk returned non-null");
            check((reinterpret_cast<uintptr_t>(h.host) & 255u) == 0, "host pointer is 256B-aligned");
            check((reinterpret_cast<uintptr_t>(h.dev) & 255u) == 0, "dev pointer is 256B-aligned");
            check(seen_host.insert(h.host).second, "distinct host chunk pointers");
            check(seen_dev.insert(h.dev).second, "distinct dev chunk pointers");
            std::memset(h.host, static_cast<int>(i + 1), 300);
            chunks.push_back(h);
        }
        check(mem.alloc_calls == 3, "20 chunks with chunks_per_slab=8 used exactly 3 raw allocations");
        check(pool.live_slabs() == 3 && pool.live_chunks() == 20, "live_slabs==3 and live_chunks==20");

        // Verify payload isolation across all 20 sub-chunks.
        bool payload_ok = true;
        for (int i = 0; i < 20; ++i) {
            for (int b = 0; b < 300; ++b) {
                if (chunks[(size_t) i].host[b] != static_cast<uint8_t>(i + 1)) {
                    payload_ok = false;
                    break;
                }
            }
        }
        check(payload_ok, "all 20 sub-chunks have non-overlapping writable payloads");

        // Free 1 chunk from full slab 0, re-allocate -> must reuse immediately with 0 raw allocs!
        pool.free_chunk(chunks[3]);
        check(pool.live_chunks() == 19, "live_chunks decremented on free");
        HkChunkHandle reused = pool.alloc_chunk(300);
        check(reused.host == chunks[3].host && reused.dev == chunks[3].dev, "freed slot reused cleanly");
        check(mem.alloc_calls == 3, "reusing slot required 0 new raw allocations");

        // Double-free / unknown pointer defense.
        pool.free_chunk(reused);
        pool.free_chunk(reused);  // second free ignored
        check(pool.live_chunks() == 19, "double free ignored safely");
        uint8_t dummy = 0;
        pool.free_chunk({&dummy, &dummy});
        check(pool.live_chunks() == 19, "unknown pointer free ignored safely");

        // Free remaining chunks.
        for (int i = 0; i < 20; ++i) {
            if (i == 3) continue;
            pool.free_chunk(chunks[(size_t) i]);
        }
        check(pool.live_chunks() == 0, "all chunks freed");
        // 3 slabs became empty with max_warm_empty_slabs=2 -> 2 kept warm, 1 freed to OS!
        check(pool.warm_empty_slabs(300) == 2, "2 warm empty slabs retained");
        check(pool.live_slabs() == 2 && mem.free_calls == 1, "1 excess empty slab freed to OS");
    }
    check(mem.live.empty() && mem.free_calls == 3, "destructor freed remaining 2 warm empty slabs");
}

void test_oom_halving_down_to_one() {
    using namespace strata::poly;
    MockRawMem mem;
    {
        HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/32, /*max_warm_empty_slabs=*/1);
        constexpr size_t kChunk = 1024;  // 1 KiB (already 256B aligned)

        // Cap max single allocation to 4 * kChunk -> must halve 32 -> 16 -> 8 -> 4 and succeed!
        mem.max_single_bytes = 4 * kChunk;
        std::vector<HkChunkHandle> h4;
        for (int i = 0; i < 4; ++i) {
            HkChunkHandle h = pool.alloc_chunk(kChunk);
            check(h.host != nullptr && h.dev != nullptr, "halved 4-chunk slab serves 4 chunks");
            h4.push_back(h);
        }
        check(mem.alloc_calls == 1, "halved 4-chunk slab needed only 1 successful raw alloc");
        check(mem.attempted_sizes.size() == 4 &&
                  mem.attempted_sizes[0] == 32 * kChunk &&
                  mem.attempted_sizes[1] == 16 * kChunk &&
                  mem.attempted_sizes[2] == 8 * kChunk &&
                  mem.attempted_sizes[3] == 4 * kChunk,
              "OOM halving sequence tried 32 -> 16 -> 8 -> 4");

        // Now tighten cap to 1 * kChunk -> must halve 32 -> 16 -> 8 -> 4 -> 2 -> 1!
        mem.attempted_sizes.clear();
        mem.max_single_bytes = 1 * kChunk;
        HkChunkHandle h1 = pool.alloc_chunk(kChunk);
        check(h1.host != nullptr && h1.dev != nullptr, "halved 1-chunk slab succeeds under tight RAM");
        check(mem.alloc_calls == 2, "second raw alloc succeeded at 1 chunk");
        check(mem.attempted_sizes.size() == 6 && mem.attempted_sizes.back() == kChunk,
              "OOM halving sequence reached 1 chunk");

        // Now refuse all allocations -> must return {nullptr, nullptr} cleanly without leaking!
        mem.max_single_bytes = 0;
        HkChunkHandle fail = pool.alloc_chunk(kChunk);
        check(fail.host == nullptr && fail.dev == nullptr, "full OOM returns {nullptr, nullptr}");
        check(pool.live_chunks() == 5 && pool.live_slabs() == 2, "existing chunks untouched after OOM");

        pool.free_chunk(h1);
        for (auto h : h4) pool.free_chunk(h);
        check(pool.live_chunks() == 0, "all chunks freed after OOM test");
        pool.clear();
        check(pool.live_slabs() == 0 && mem.live.empty(), "clear() releases all slabs");
    }
    check(mem.live.empty(), "zero leaked slabs after OOM halving test");
}

void test_warm_empty_reuse_and_multi_size() {
    using namespace strata::poly;
    MockRawMem mem;
    {
        HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4, /*max_warm_empty_slabs=*/2);

        // Allocate 5 slabs of size A (1024 B) and 3 slabs of size B (2048 B).
        std::vector<HkChunkHandle> a, b;
        for (int i = 0; i < 20; ++i) a.push_back(pool.alloc_chunk(1024));
        for (int i = 0; i < 12; ++i) b.push_back(pool.alloc_chunk(2048));
        check(mem.alloc_calls == 8, "5 slabs A + 3 slabs B = 8 raw allocs");
        check(pool.live_slabs() == 8 && pool.live_chunks() == 32, "8 live slabs, 32 live chunks");

        // Free all A and B -> 2 warm empty slabs kept per size (4 total), 4 excess freed!
        for (auto h : a) pool.free_chunk(h);
        for (auto h : b) pool.free_chunk(h);
        check(pool.warm_empty_slabs(1024) == 2, "size A retained 2 warm empty slabs");
        check(pool.warm_empty_slabs(2048) == 2, "size B retained 2 warm empty slabs");
        check(pool.live_slabs() == 4 && mem.free_calls == 4, "4 excess empty slabs evicted");

        // Re-allocate 8 chunks of A (2 slabs) and 8 chunks of B (2 slabs) -> 0 new raw allocs!
        const size_t allocs_before = mem.alloc_calls;
        a.clear();
        b.clear();
        for (int i = 0; i < 8; ++i) a.push_back(pool.alloc_chunk(1024));
        for (int i = 0; i < 8; ++i) b.push_back(pool.alloc_chunk(2048));
        check(mem.alloc_calls == allocs_before, "warm empty slabs served 16 chunks with 0 raw allocs");
        check(pool.warm_empty_slabs(1024) == 0 && pool.warm_empty_slabs(2048) == 0,
              "all warm empty slabs promoted back to active");

        // Test HkChunkedMirror rollback integration with HkSlabPool.
        for (auto h : a) pool.free_chunk(h);
        for (auto h : b) pool.free_chunk(h);
        pool.clear();
        check(mem.live.empty(), "clear() returned all multi-size slabs");
    }
    check(mem.live.empty(), "zero leaked slabs after multi-size & warm reuse test");
}

void test_mirror_rollback_with_slab_pool() {
    using namespace strata::poly;
    MockRawMem mem;
    auto pool = std::make_shared<HkSlabPool>(mem.alloc_fn(), mem.free_fn(),
                                             /*chunks_per_slab=*/4, /*max_warm_empty_slabs=*/1);
    std::map<uint8_t**, std::vector<uint8_t*>> tables;
    {
        HkChunkOps ops;
        ops.alloc_chunk = [pool](size_t bytes) { return pool->alloc_chunk(bytes); };
        ops.free_chunk = [pool](HkChunkHandle h) { pool->free_chunk(h); };
        ops.alloc_table = [&tables](size_t max_chunks) -> uint8_t** {
            std::vector<uint8_t*> v(max_chunks, nullptr);
            uint8_t** p = v.data();
            tables.emplace(p, std::move(v));
            return p;
        };
        ops.free_table = [&tables](uint8_t** tbl) { tables.erase(tbl); };
        ops.upload_table = [&tables](uint8_t** dst, uint8_t* const* src, size_t count) {
            auto& v = tables.at(dst);
            for (size_t i = 0; i < count; ++i) v[i] = src[i];
        };
        ops.sync_tables = []() {};

        HkChunkedMirror m;
        // 2 seqs, 3 slots, 2 planes -> 6 chunks per chunk-index; force OOM after 1 slab (4 chunks).
        mem.fail_after_allocs = 1;
        m.init(/*n_seq=*/2, /*n_slots=*/3, /*plane_row_bytes=*/{32, 32}, /*max_context=*/16384, std::move(ops));
        bool threw = false;
        try {
            m.ensure_rows(0, 8192);
        } catch (const HkMirrorOutOfMemory&) {
            threw = true;
        }
        check(threw, "HkChunkedMirror throws HkMirrorOutOfMemory when HkSlabPool runs out");
        check(m.allocated_chunks(0) == 0 && m.live_chunks() == 0, "mirror rolled back cleanly");
        check(pool->live_chunks() == 0, "slab pool has 0 leaked chunks after rollback");
    }
    pool->clear();
    check(mem.live.empty() && tables.empty(), "zero leaks after mirror+slab rollback test");
}

struct ThreadSafeMockRawMem {
    std::mutex mu;
    std::thread::id main_tid = std::this_thread::get_id();
    size_t max_single_bytes = SIZE_MAX;
    size_t fail_after_allocs = SIZE_MAX;
    size_t main_alloc_calls = 0;
    size_t bg_alloc_calls = 0;
    size_t failed_alloc_calls = 0;
    size_t free_calls = 0;
    std::atomic<int> inflight_allocs{0};
    std::atomic<bool> overlap_detected{false};
    std::atomic<bool> freeing_during_teardown{false};
    std::map<uint8_t*, std::vector<uint8_t>> live;
    static constexpr uintptr_t kDevBias = 0x200000000ULL;

    strata::poly::HkSlabPool::RawAllocFn alloc_fn() {
        return [this](size_t bytes) -> strata::poly::HkChunkHandle {
            if (freeing_during_teardown.load(std::memory_order_acquire)) {
                overlap_detected.store(true, std::memory_order_release);
            }
            inflight_allocs.fetch_add(1, std::memory_order_acq_rel);
            std::lock_guard<std::mutex> lk(mu);
            const size_t total_ok = main_alloc_calls + bg_alloc_calls;
            if (bytes > max_single_bytes || total_ok >= fail_after_allocs) {
                ++failed_alloc_calls;
                inflight_allocs.fetch_sub(1, std::memory_order_acq_rel);
                return {nullptr, nullptr};
            }
            std::vector<uint8_t> buf(bytes + 256, 0xAB);
            uintptr_t raw = reinterpret_cast<uintptr_t>(buf.data());
            uintptr_t aligned = (raw + 255u) & ~uintptr_t(255u);
            uint8_t* hp = reinterpret_cast<uint8_t*>(aligned);
            uint8_t* dp = reinterpret_cast<uint8_t*>(aligned ^ kDevBias);
            live.emplace(hp, std::move(buf));
            if (std::this_thread::get_id() == main_tid) ++main_alloc_calls;
            else ++bg_alloc_calls;
            inflight_allocs.fetch_sub(1, std::memory_order_acq_rel);
            return {hp, dp};
        };
    }

    strata::poly::HkSlabPool::RawFreeFn free_fn() {
        return [this](strata::poly::HkChunkHandle h) {
            if (inflight_allocs.load(std::memory_order_acquire) > 0 &&
                freeing_during_teardown.load(std::memory_order_acquire)) {
                overlap_detected.store(true, std::memory_order_release);
            }
            std::lock_guard<std::mutex> lk(mu);
            auto it = live.find(h.host);
            check(it != live.end(), "ts mock raw_free: freeing unknown or already-freed slab");
            if (it != live.end()) {
                live.erase(it);
                ++free_calls;
            }
        };
    }
};

void test_async_prefetch_lifecycle_and_zero_main_stalls() {
    using namespace strata::poly;
    constexpr size_t kLargeChunk = HkSlabPool::kPrefetchMinChunkBytes;  // 64 KiB

    // 1. Zero idle overhead: thread NOT started on construction or for < 64 KiB chunks.
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/32,
                            /*max_warm_empty_slabs=*/4, /*async_prefetch=*/true);
            check(!pool.prefetch_thread_started(), "no prefetch thread spawned before first alloc");
            check(mem.main_alloc_calls == 0 && mem.bg_alloc_calls == 0, "zero pre-allocations when idle");

            // Small chunk (< 64 KiB) must NOT trigger background prefetch.
            HkChunkHandle small = pool.alloc_chunk(4096);
            check(small.host != nullptr, "small chunk allocated");
            check(!pool.prefetch_thread_started(), "chunks < 64 KiB do not start prefetch thread");
            check(mem.main_alloc_calls == 1 && mem.bg_alloc_calls == 0, "only 1 main alloc for small chunk");
            pool.free_chunk(small);
        }
        check(mem.live.empty(), "zero leaks after idle/small-chunk async pool teardown");
    }

    // 2. First >= 64 KiB alloc triggers background prefetch; allocations 2..96 incur 0 main-thread raw_allocs!
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/32,
                            /*max_warm_empty_slabs=*/4, /*async_prefetch=*/true);
            std::vector<HkChunkHandle> chunks;
            chunks.reserve(96);

            // Chunk 1: main thread allocates slab 0 and wakes background thread to pre-warm 2 slabs (64 chunks).
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(chunks[0].host != nullptr && chunks[0].dev != nullptr, "chunk 0 allocated");
            check(pool.prefetch_thread_started(), "first >= 64 KiB alloc starts prefetch thread");
            pool.wait_prefetch_idle_for_test();
            check(mem.main_alloc_calls == 1, "chunk 0 used exactly 1 main-thread raw_alloc");
            check(mem.bg_alloc_calls == 2, "background thread pre-warmed target_warm=2 slabs");
            check(pool.warm_empty_slabs(kLargeChunk) == 2, "2 warm empty slabs ready before chunks 2..96");
            check(pool.prefetch_alloc_count() == 2, "prefetch_alloc_count reports 2");

            // Chunks 2..96: consume slab 0 (31 remaining), promote warm slab 1 (32), promote warm slab 2 (32).
            // Wait for background prefetch at each slab promotion so the pipeline stays full deterministically.
            for (int i = 1; i < 96; ++i) {
                HkChunkHandle h = pool.alloc_chunk(kLargeChunk);
                check(h.host != nullptr && h.dev != nullptr, "prefetched chunk allocated");
                chunks.push_back(h);
                if (i == 32 || i == 64) {
                    pool.wait_prefetch_idle_for_test();
                }
            }
            pool.wait_prefetch_idle_for_test();
            check(mem.main_alloc_calls == 1, "allocations 2..96 performed 0 main-thread raw_alloc calls");
            check(mem.bg_alloc_calls >= 3, "background thread replenished warm slabs across 96 allocations");
            check(pool.live_chunks() == 96, "all 96 chunks live");

            // Verify all 96 chunk host pointers are distinct and 256B-aligned.
            std::set<uint8_t*> uniq;
            for (const auto& h : chunks) {
                check((reinterpret_cast<uintptr_t>(h.host) & 255u) == 0, "async prefetched chunk is 256B-aligned");
                check(uniq.insert(h.host).second, "all 96 async chunks are distinct");
            }

            // Verify clear() joins background thread strictly before calling raw_free_ (zero overlap, zero leaks).
            mem.freeing_during_teardown.store(true, std::memory_order_release);
            pool.clear();
            mem.freeing_during_teardown.store(false, std::memory_order_release);
            check(!mem.overlap_detected.load(std::memory_order_acquire),
                  "clear() joined background thread before freeing any slab");
            check(!pool.prefetch_thread_started(), "clear() stopped prefetch thread");
            check(pool.live_slabs() == 0 && pool.live_chunks() == 0, "clear() reset slab & chunk counts");
            check(mem.live.empty(), "clear() freed 100% of main + prefetched slabs");
        }
        check(mem.live.empty(), "destructor leaves zero leaked slabs");
    }

    // 3. OOM backoff: background prefetch halves down to 1 chunk and sets prefetch_failed on total OOM (no spin!).
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/8,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/true);
            // Allow only 1 successful raw_alloc (for slab 0 on main thread); background prefetch hits OOM!
            mem.fail_after_allocs = 1;
            HkChunkHandle h0 = pool.alloc_chunk(kLargeChunk);
            check(h0.host != nullptr, "initial slab 0 succeeded before OOM");
            pool.wait_prefetch_idle_for_test();
            check(pool.prefetch_failed_for(kLargeChunk), "OOM sets per-stride prefetch_failed backoff flag");
            const size_t fails_after_oom = mem.failed_alloc_calls;
            check(fails_after_oom == 4, "background OOM halved 8 -> 4 -> 2 -> 1 (4 failed attempts)");

            // Consuming remaining 7 slots in slab 0 MUST NOT re-trigger failing prefetch attempts!
            std::vector<HkChunkHandle> rest;
            for (int i = 1; i < 8; ++i) rest.push_back(pool.alloc_chunk(kLargeChunk));
            pool.wait_prefetch_idle_for_test();
            check(mem.failed_alloc_calls == fails_after_oom, "prefetch_failed prevents OOM retry spin");

            pool.free_chunk(h0);
            for (auto h : rest) pool.free_chunk(h);
        }
        check(mem.live.empty(), "zero leaks after OOM backoff teardown");
    }
}

void test_unknown_pointer_free_safety() {
    using namespace strata::poly;
    MockRawMem mem;
    {
        HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4, /*max_warm_empty_slabs=*/1);
        HkChunkHandle h = pool.alloc_chunk(512);
        check(h.host != nullptr && h.dev != nullptr, "allocated chunk for unknown-pointer safety test");
        check(pool.live_chunks() == 1, "live_chunks == 1 before unknown frees");

        // Hostile / unrelated stack and offset pointers (exercising uintptr_t range & alignment checks without UB).
        uint8_t stack_buf[1024]{};
        pool.free_chunk({nullptr, nullptr});
        pool.free_chunk({stack_buf, stack_buf});
        pool.free_chunk({reinterpret_cast<uint8_t*>(uintptr_t(0x100)), nullptr});
        pool.free_chunk({reinterpret_cast<uint8_t*>(~uintptr_t(0xFF)), nullptr});
        pool.free_chunk({h.host + 1, h.dev + 1});                          // misaligned interior pointer
        pool.free_chunk({h.host + 4 * 512, h.dev + 4 * 512});              // past end of slab
        pool.free_chunk({h.host, h.dev + 256});                            // mismatched dev pointer
        check(pool.live_chunks() == 1, "unknown / hostile pointers ignored without corrupting pool");

        pool.free_chunk(h);
        pool.free_chunk(h);  // duplicate free ignored
        check(pool.live_chunks() == 0, "valid free succeeded and duplicate free was no-op");
    }
    check(mem.live.empty(), "zero leaks after unknown-pointer free safety test");
}

void test_prewarm_once_and_init_prewarm_slabs() {
    using namespace strata::poly;
    constexpr size_t kLargeChunk = HkSlabPool::kPrefetchMinChunkBytes;  // 64 KiB

    // 1. Explicit prewarm_once: exact slab count, idempotency, and zero leaks.
    {
        MockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4, /*max_warm_empty_slabs=*/3);
            const size_t added1 = pool.prewarm_once(kLargeChunk, 3);
            check(added1 == 3, "prewarm_once(3) pre-warmed exactly 3 slabs");
            check(pool.warm_empty_slabs(kLargeChunk) == 3, "3 warm empty slabs present after prewarm_once");
            check(mem.alloc_calls == 3, "prewarm_once(3) performed exactly 3 raw allocs");

            // Idempotent second call is a strict no-op.
            const size_t added2 = pool.prewarm_once(kLargeChunk, 3);
            check(added2 == 0 && mem.alloc_calls == 3, "second prewarm_once is idempotent no-op");

            // Allocate all 12 chunks -> 0 additional raw allocations!
            std::vector<HkChunkHandle> chunks;
            for (int i = 0; i < 12; ++i) {
                HkChunkHandle h = pool.alloc_chunk(kLargeChunk);
                check(h.host != nullptr && h.dev != nullptr, "chunk served from prewarmed slabs");
                chunks.push_back(h);
            }
            check(mem.alloc_calls == 3, "12 chunks served from 3 prewarmed slabs with 0 extra raw allocs");
            for (auto h : chunks) pool.free_chunk(h);
        }
        check(mem.live.empty(), "zero leaks after explicit prewarm_once");
    }

    // 2. Lazy init_prewarm_slabs=3 on first alloc_chunk (with max_warm_empty_slabs=2):
    //    allocates 1 active slab + 2 warm empty slabs = 3 slabs total on first qualifying alloc!
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/8,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/true,
                            /*init_prewarm_slabs=*/3);
            check(pool.chunks_per_slab() == 8 && pool.max_warm_empty_slabs() == 2,
                  "slab pool accessors match configured geometry");
            check(mem.main_alloc_calls == 0 && mem.bg_alloc_calls == 0,
                  "init_prewarm_slabs does not allocate on construction");

            // Small chunk (< 64 KiB) does NOT trigger init_prewarm_slabs.
            HkChunkHandle small = pool.alloc_chunk(4096);
            check(small.host != nullptr, "small chunk allocated");
            check(mem.main_alloc_calls == 1 && pool.warm_empty_slabs(4096) == 0,
                  "small chunk skips init_prewarm_slabs");
            pool.free_chunk(small);

            // First >= 64 KiB alloc triggers 1 active + 2 warm empty = 3 slabs on main thread, 0 bg thread yet!
            std::vector<HkChunkHandle> chunks;
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(chunks[0].host != nullptr, "first large chunk allocated");
            check(mem.main_alloc_calls == 4, "1 small + 3 prewarmed large slabs = 4 main allocs");
            check(pool.warm_empty_slabs(kLargeChunk) == 2, "2 warm empty slabs ready immediately");
            check(!pool.prefetch_thread_started(), "no bg thread spawned while warm_empty == target_warm");

            // Next 23 chunks (filling slab 0 + slabs 1 & 2) require 0 extra main-thread raw allocs!
            for (int i = 1; i < 24; ++i) {
                HkChunkHandle h = pool.alloc_chunk(kLargeChunk);
                check(h.host != nullptr && h.dev != nullptr, "chunk served from prewarmed 3-slab pool");
                chunks.push_back(h);
            }
            check(mem.main_alloc_calls == 4, "all 24 chunks used 0 extra main-thread raw allocs");
            pool.wait_prefetch_idle_for_test();

            for (auto h : chunks) pool.free_chunk(h);
            pool.clear();
            check(mem.live.empty(), "clear() freed all prewarmed + prefetched slabs");
        }
        check(mem.live.empty(), "zero leaks after init_prewarm_slabs test");
    }

    // 3. Fail-closed OOM partial prewarm + max_prewarm_bytes cap: never throws or poisons pool!
    {
        MockRawMem mem;
        {
            // Allow only 2 raw allocs total -> slab 0 (active) + slab 1 (warm empty); slab 2 hits OOM and stops cleanly!
            mem.fail_after_allocs = 2;
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/false,
                            /*init_prewarm_slabs=*/3);
            HkChunkHandle h0 = pool.alloc_chunk(kLargeChunk);
            check(h0.host != nullptr, "slab 0 succeeds despite partial prewarm OOM");
            check(mem.alloc_calls == 2, "partial prewarm stopped after 2 successful slabs");
            check(pool.warm_empty_slabs(kLargeChunk) == 1, "1 warm empty slab retained after partial OOM");

            // Lifting OOM allows normal future allocation without poisoning!
            mem.fail_after_allocs = SIZE_MAX;
            std::vector<HkChunkHandle> rest;
            for (int i = 1; i < 12; ++i) {
                HkChunkHandle h = pool.alloc_chunk(kLargeChunk);
                check(h.host != nullptr, "normal alloc continues cleanly after partial prewarm OOM");
                rest.push_back(h);
            }
            pool.free_chunk(h0);
            for (auto h : rest) pool.free_chunk(h);
        }
        check(mem.live.empty(), "zero leaks after partial prewarm OOM test");
    }

    // 4. max_prewarm_bytes cap limits prewarm to 2 slabs total (1 active + 1 warm empty).
    {
        MockRawMem mem;
        {
            const size_t two_slabs_bytes = 2u * 4u * kLargeChunk;
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/false,
                            /*init_prewarm_slabs=*/3, /*max_prewarm_bytes=*/two_slabs_bytes);
            HkChunkHandle h0 = pool.alloc_chunk(kLargeChunk);
            check(h0.host != nullptr, "capped prewarm slab 0 allocated");
            check(mem.alloc_calls == 2, "max_prewarm_bytes capped total prewarm to 2 slabs");
            check(pool.warm_empty_slabs(kLargeChunk) == 1, "1 warm empty slab under max_prewarm_bytes cap");
            pool.free_chunk(h0);
        }
        check(mem.live.empty(), "zero leaks after max_prewarm_bytes test");
    }

    // 5. Concurrent multi-threaded alloc_chunk across init_prewarm_slabs (no duplicate pointers, zero leaks).
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/8,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/true,
                            /*init_prewarm_slabs=*/3);
            constexpr int kThreads = 4;
            constexpr int kPerThread = 12;
            std::vector<std::vector<HkChunkHandle>> per_thread(kThreads);
            std::vector<std::thread> threads;
            for (int t = 0; t < kThreads; ++t) {
                threads.emplace_back([&, t]() {
                    per_thread[(size_t) t].reserve(kPerThread);
                    for (int i = 0; i < kPerThread; ++i) {
                        per_thread[(size_t) t].push_back(pool.alloc_chunk(kLargeChunk));
                    }
                });
            }
            for (auto& th : threads) th.join();

            std::set<uint8_t*> uniq;
            for (int t = 0; t < kThreads; ++t) {
                for (const auto& h : per_thread[(size_t) t]) {
                    check(h.host != nullptr && h.dev != nullptr, "concurrent prewarmed alloc non-null");
                    check(uniq.insert(h.host).second, "concurrent prewarmed chunks distinct");
                }
            }
            check(uniq.size() == kThreads * kPerThread, "all 48 concurrent chunks unique");
            for (int t = 0; t < kThreads; ++t) {
                for (const auto& h : per_thread[(size_t) t]) pool.free_chunk(h);
            }
            pool.clear();
        }
        check(mem.live.empty(), "zero leaks after concurrent prewarm test");
    }

    // 6. Low-water prefetch mode (init_prewarm_slabs=3, max_warm_empty_slabs=2, prefetch_trigger_slots=4):
    //    - Startup + single 256K prompt fits inside the 3 prewarmed slabs with rem_slots > 4 -> ZERO bg prefetches!
    //    - Crossing rem_slots <= 4 with warm_empty == 0 triggers exactly ONE background slab (target_warm = 1).
    {
        ThreadSafeMockRawMem mem;
        {
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/16,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/true,
                            /*init_prewarm_slabs=*/3, std::numeric_limits<size_t>::max(),
                            /*prefetch_trigger_slots=*/4);
            std::vector<HkChunkHandle> chunks;
            // Allocate 43 chunks = slab 0 (16) + slab 1 (16) + 11/16 of slab 2 (rem_slots = 5 > 4).
            for (int i = 0; i < 43; ++i) {
                HkChunkHandle h = pool.alloc_chunk(kLargeChunk);
                check(h.host != nullptr && h.dev != nullptr, "low-water chunk allocated");
                chunks.push_back(h);
            }
            check(mem.main_alloc_calls == 3, "low-water: 3 prewarmed slabs on main thread");
            check(!pool.prefetch_thread_started() && mem.bg_alloc_calls == 0,
                  "low-water: 0 background prefetch while rem_slots > prefetch_trigger_slots");
            check(pool.live_slabs() == 3, "low-water: exactly 3 live slabs before low-water crossing");

            // 44th chunk drops slab 2 rem_slots to 4 <= 4 with warm_empty == 0 -> triggers exactly 1 bg slab!
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            pool.wait_prefetch_idle_for_test();
            check(pool.prefetch_thread_started(), "low-water: bg prefetch started on crossing rem_slots <= 4");
            check(mem.bg_alloc_calls == 1, "low-water: exactly 1 bg slab prefetched (target_warm = 1)");
            check(pool.warm_empty_slabs(kLargeChunk) == 1, "low-water: 1 warm empty slab ready");

            // Consuming slab 2's remaining 4 chunks + first 11 chunks of slab 3 (rem_slots=5 > 4) MUST NOT trigger slab 4!
            for (int i = 0; i < 15; ++i) chunks.push_back(pool.alloc_chunk(kLargeChunk));
            pool.wait_prefetch_idle_for_test();
            check(mem.bg_alloc_calls == 1, "low-water: popping fresh slab 3 did not spuriously prefetch slab 4");

            // Reaching rem_slots == 4 on slab 3 triggers slab 4 (2nd bg slab).
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            pool.wait_prefetch_idle_for_test();
            check(mem.bg_alloc_calls == 2, "low-water: slab 4 prefetched on slab 3 rem_slots == 4");

            for (auto h : chunks) pool.free_chunk(h);
            pool.clear();
        }
        check(mem.live.empty(), "zero leaks after low-water prefetch test");
    }

    // 7. HIGH-2: Deterministic concurrent low-water prefetch race (slow raw_alloc while main thread crosses
    //    rem_slots == 4 and 3, then pops new slab and wakes cv_ via a second bucket): 0 deadlock, 0 extra slab!
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool block_bg_alloc = true;
        bool bg_entered = false;
        std::atomic<size_t> bg_bucket1_allocs{0};
        std::atomic<size_t> main_allocs{0};
        const std::thread::id main_tid = std::this_thread::get_id();
        std::mutex live_mu;
        std::map<uint8_t*, size_t> live_ptrs;

        constexpr size_t kChunkA = HkSlabPool::kPrefetchMinChunkBytes;       // 64 KiB
        constexpr size_t kChunkB = HkSlabPool::kPrefetchMinChunkBytes * 2u;  // 128 KiB
        const size_t slab_a_bytes = 16u * kChunkA;

        auto alloc_fn = [&](size_t bytes) -> HkChunkHandle {
            if (std::this_thread::get_id() != main_tid) {
                if (bytes == slab_a_bytes) {
                    const size_t n = bg_bucket1_allocs.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (n == 1) {
                        std::unique_lock<std::mutex> lk(gate_mu);
                        bg_entered = true;
                        gate_cv.notify_all();
                        gate_cv.wait(lk, [&]() { return !block_bg_alloc; });
                    }
                }
            } else {
                main_allocs.fetch_add(1, std::memory_order_relaxed);
            }
            uint8_t* p = new uint8_t[bytes];
            std::memset(p, 0, bytes);
            {
                std::lock_guard<std::mutex> lk(live_mu);
                live_ptrs.emplace(p, bytes);
            }
            return {p, p};
        };
        auto free_fn = [&](HkChunkHandle h) {
            if (!h.host) return;
            {
                std::lock_guard<std::mutex> lk(live_mu);
                auto it = live_ptrs.find(h.host);
                check(it != live_ptrs.end(), "race test free known pointer");
                if (it != live_ptrs.end()) live_ptrs.erase(it);
            }
            delete[] h.host;
        };

        {
            HkSlabPool pool(alloc_fn, free_fn, /*chunks_per_slab=*/16, /*max_warm_empty_slabs=*/2,
                            /*async_prefetch=*/true, /*init_prewarm_slabs=*/3,
                            std::numeric_limits<size_t>::max(), /*prefetch_trigger_slots=*/4);
            std::vector<HkChunkHandle> a_chunks;
            // Consume slab 0 (16) + slab 1 (16) + 11/16 of slab 2 (rem_slots = 5).
            for (int i = 0; i < 43; ++i) a_chunks.push_back(pool.alloc_chunk(kChunkA));
            check(bg_bucket1_allocs.load() == 0, "race: no bg prefetch before rem_slots <= 4");

            // 44th chunk hits rem_slots == 4 -> wakes bg worker which blocks inside slow raw_alloc.
            a_chunks.push_back(pool.alloc_chunk(kChunkA));
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return bg_entered; });
            }

            // While bg worker is in flight, main thread allocates again at rem_slots == 3 and 2!
            // With per-bucket inflight tracking, this MUST NOT re-arm prefetch_requested!
            a_chunks.push_back(pool.alloc_chunk(kChunkA));
            a_chunks.push_back(pool.alloc_chunk(kChunkA));

            // Release slow bg worker and wait for idle (must NOT deadlock!).
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                block_bg_alloc = false;
            }
            gate_cv.notify_all();
            pool.wait_prefetch_idle_for_test();
            check(bg_bucket1_allocs.load() == 1, "race: exactly 1 bg slab for bucket A after inflight completion");

            // Exhaust remaining 2 chunks of slab 2 and pop fresh slab 3 (rem_slots = 15 > 4).
            a_chunks.push_back(pool.alloc_chunk(kChunkA));
            a_chunks.push_back(pool.alloc_chunk(kChunkA));
            a_chunks.push_back(pool.alloc_chunk(kChunkA));  // pops slab 3

            // Now wake cv_ via a second bucket (kChunkB) crossing rem_slots == 4.
            std::vector<HkChunkHandle> b_chunks;
            for (int i = 0; i < 44; ++i) b_chunks.push_back(pool.alloc_chunk(kChunkB));
            pool.wait_prefetch_idle_for_test();

            // Bucket A MUST NOT have been spuriously prefetched again when Bucket B woke cv_!
            check(bg_bucket1_allocs.load() == 1, "race: 0 spurious extra slab for bucket A when bucket B woke cv_");

            for (auto h : a_chunks) pool.free_chunk(h);
            for (auto h : b_chunks) pool.free_chunk(h);
            pool.clear();
        }
        check(live_ptrs.empty(), "zero leaks after concurrent low-water race test");
    }

    // 8. MEDIUM-4: Live early=true -> final=baseline downgrade drains warm_empty immediately and
    //    falls back to baseline_chunks_per_slab (4 chunks) with zero prefetch/warm retention.
    {
        ThreadSafeMockRawMem mem;
        std::atomic<bool> reg_active{true};
        {
            HkSlabPool pool(
                mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/16, /*max_warm_empty_slabs=*/2,
                /*async_prefetch=*/true, /*init_prewarm_slabs=*/3, std::numeric_limits<size_t>::max(),
                /*prefetch_trigger_slots=*/4, [&]() { return reg_active.load(std::memory_order_acquire); },
                /*baseline_chunks_per_slab=*/4);

            std::vector<HkChunkHandle> chunks;
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(mem.main_alloc_calls == 3 && pool.warm_empty_slabs(kLargeChunk) == 2,
                  "downgrade: early=true prewarmed 1 active + 2 warm empty slabs");

            // Simulate settled final_d = baseline downgrade!
            reg_active.store(false, std::memory_order_release);

            // Next alloc immediately drains both unused 16-chunk warm_empty slabs!
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(pool.warm_empty_slabs(kLargeChunk) == 0,
                  "downgrade: warm_empty drained immediately on regslab_active=false");
            check(pool.raw_free_count() == 2, "downgrade: both unused prewarmed slabs freed immediately");
            check(!pool.prefetch_thread_started() && mem.bg_alloc_calls == 0,
                  "downgrade: background prefetch stays disabled");

            // Consume remaining 14 chunks of Slab 0 (total 16), then allocate 17th chunk -> MUST allocate 4-chunk baseline slab!
            for (int i = 0; i < 14; ++i) chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(mem.main_alloc_calls == 3, "downgrade: Slab 0 served its remaining 14 chunks");
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(mem.main_alloc_calls == 4, "downgrade: 17th chunk allocated 1 new baseline slab");
            // 3 more chunks fit in the 4-chunk baseline slab; 5th chunk (21st total) requires another 4-chunk slab!
            for (int i = 0; i < 3; ++i) chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(mem.main_alloc_calls == 4, "downgrade: baseline slab holds exactly 4 chunks");
            chunks.push_back(pool.alloc_chunk(kLargeChunk));
            check(mem.main_alloc_calls == 5, "downgrade: 21st chunk opened next 4-chunk baseline slab");
            check(pool.warm_empty_slabs(kLargeChunk) == 0 && mem.bg_alloc_calls == 0,
                  "downgrade: zero warm retention and zero bg prefetch");

            // Freeing all chunks frees every slab immediately (0 retained in warm_empty while downgraded).
            for (auto h : chunks) pool.free_chunk(h);
            check(pool.warm_empty_slabs(kLargeChunk) == 0 && mem.live.empty(),
                  "downgrade: all slabs freed immediately on free_chunk with 0 leaks");
        }
        check(mem.live.empty(), "zero leaks after downgrade test");
    }

    // 9. LOW-6: Pool-wide max_prewarm_bytes_ shared across multiple stride buckets (e.g. --kv k8v4).
    {
        MockRawMem mem;
        {
            constexpr size_t kChunkA = HkSlabPool::kPrefetchMinChunkBytes;       // 64 KiB -> 4*64K = 256 KiB/slab
            constexpr size_t kChunkB = HkSlabPool::kPrefetchMinChunkBytes * 2u;  // 128 KiB -> 4*128K = 512 KiB/slab
            // Pool cap = 512 KiB total: Bucket A slab0 (256K) + 1 prewarm (256K) exhausts cap -> Bucket B gets 0 prewarm!
            const size_t pool_cap = 2u * 4u * kChunkA;
            HkSlabPool pool(mem.alloc_fn(), mem.free_fn(), /*chunks_per_slab=*/4,
                            /*max_warm_empty_slabs=*/2, /*async_prefetch=*/false,
                            /*init_prewarm_slabs=*/3, /*max_prewarm_bytes=*/pool_cap);

            HkChunkHandle ha = pool.alloc_chunk(kChunkA);
            check(ha.host != nullptr && pool.warm_empty_slabs(kChunkA) == 1 && mem.alloc_calls == 2,
                  "pool-wide cap: Bucket A got slab0 + 1 prewarmed slab (512 KiB)");

            HkChunkHandle hb = pool.alloc_chunk(kChunkB);
            check(hb.host != nullptr && pool.warm_empty_slabs(kChunkB) == 0 && mem.alloc_calls == 3,
                  "pool-wide cap: Bucket B got 0 prewarmed slabs because pool-wide budget exhausted");

            pool.free_chunk(ha);
            pool.free_chunk(hb);
            pool.clear();

            // clear() resets prewarm_bytes_used_ so a fresh pool lifecycle can prewarm again.
            HkChunkHandle ha2 = pool.alloc_chunk(kChunkA);
            check(ha2.host != nullptr && pool.warm_empty_slabs(kChunkA) == 1,
                  "pool-wide cap: clear() reset prewarm_bytes_used_");
            pool.free_chunk(ha2);
        }
        check(mem.live.empty(), "zero leaks after pool-wide max_prewarm_bytes test");
    }
}

}  // namespace

int main() {
    test_suballocation_and_alignment();
    test_oom_halving_down_to_one();
    test_warm_empty_reuse_and_multi_size();
    test_mirror_rollback_with_slab_pool();
    test_async_prefetch_lifecycle_and_zero_main_stalls();
    test_unknown_pointer_free_safety();
    test_prewarm_once_and_init_prewarm_slabs();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_hk_slab_pool_test: %d checks FAILED\n", g_failed);
        return 1;
    }
    std::printf("poly_hk_slab_pool_test: ALL PASSED\n");
    return 0;
}
