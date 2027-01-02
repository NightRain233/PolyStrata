// src/poly/dense_vmm_elastic_test.cpp - Host CPU unit tests for DenseVmmBacking and compute_dense_shed_plan.
#include "dense_vmm_elastic.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using strata::poly::DenseElasticPlan;
using strata::poly::DenseShedTier;
using strata::poly::DenseVmmBacking;
using strata::poly::DenseVmmOps;
using strata::poly::compute_dense_shed_plan;

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct FakeVmmState {
    size_t gran = 4096;  // 4 KiB fake granularity for fast deterministic CPU tests
    std::vector<uint8_t> dev_mem;
    std::vector<bool> page_mapped;
    std::unordered_map<unsigned long long, size_t> live_handles;
    unsigned long long next_handle = 100;

    // Fault injection & telemetry
    int malloc_fail_after = -1;  // fail on N-th host_malloc call (0-based), -1 = never
    int malloc_calls = 0;
    int live_host_allocs = 0;

    int oom_count_remaining = 0;  // return kMemCreateOom this many times on mem_create
    int oom_on_create_index = -1; // only start OOM injection on N-th mem_create call since enable
    int create_calls = 0;

    bool fail_next_h2d = false;
    int unmap_calls = 0;
    int map_calls = 0;
    std::vector<int> sleeps_ms;

    void reset_counters() {
        malloc_fail_after = -1;
        malloc_calls = 0;
        oom_count_remaining = 0;
        oom_on_create_index = -1;
        create_calls = 0;
        fail_next_h2d = false;
        unmap_calls = 0;
        map_calls = 0;
        sleeps_ms.clear();
    }

    size_t offset_of(const void* ptr) const {
        const auto p = reinterpret_cast<uintptr_t>(ptr);
        const auto b = reinterpret_cast<uintptr_t>(dev_mem.data());
        return static_cast<size_t>(p - b);
    }

    bool range_mapped(size_t off, size_t len) const {
        if (off + len > dev_mem.size()) return false;
        const size_t p0 = off / gran;
        const size_t p1 = (off + len + gran - 1u) / gran;
        for (size_t p = p0; p < p1; ++p) {
            if (!page_mapped[p]) return false;
        }
        return true;
    }

    DenseVmmOps make_ops() {
        DenseVmmOps ops{};
        ops.ctx = this;
        ops.get_granularity = [](int, size_t* gran_out, void* ctx) -> bool {
            *gran_out = static_cast<FakeVmmState*>(ctx)->gran;
            return true;
        };
        ops.va_reserve = [](size_t total_bytes, size_t, void** base_out, void* ctx) -> bool {
            auto* st = static_cast<FakeVmmState*>(ctx);
            st->dev_mem.assign(total_bytes, 0xCCu);
            st->page_mapped.assign(total_bytes / st->gran, false);
            *base_out = st->dev_mem.data();
            return true;
        };
        ops.va_free = [](void*, size_t, void* ctx) {
            auto* st = static_cast<FakeVmmState*>(ctx);
            st->dev_mem.clear();
            st->page_mapped.clear();
        };
        ops.mem_create = [](int, size_t size, unsigned long long* handle_out, void* ctx) -> int {
            auto* st = static_cast<FakeVmmState*>(ctx);
            const int idx = st->create_calls++;
            if (st->oom_count_remaining > 0 && (st->oom_on_create_index < 0 || idx >= st->oom_on_create_index)) {
                --st->oom_count_remaining;
                return DenseVmmOps::kMemCreateOom;
            }
            const unsigned long long h = st->next_handle++;
            st->live_handles[h] = size;
            *handle_out = h;
            return DenseVmmOps::kMemCreateOk;
        };
        ops.mem_map_and_access = [](int, void* ptr, size_t size, unsigned long long handle, void* ctx) -> bool {
            auto* st = static_cast<FakeVmmState*>(ctx);
            if (st->live_handles.find(handle) == st->live_handles.end()) return false;
            const size_t off = st->offset_of(ptr);
            if (off + size > st->dev_mem.size()) return false;
            const size_t p0 = off / st->gran;
            const size_t p1 = (off + size) / st->gran;
            for (size_t p = p0; p < p1; ++p) st->page_mapped[p] = true;
            // Fresh physical memory starts zeroed (simulates new physical VRAM pages).
            std::memset(st->dev_mem.data() + off, 0, size);
            ++st->map_calls;
            return true;
        };
        ops.mem_unmap = [](void* ptr, size_t size, void* ctx) {
            auto* st = static_cast<FakeVmmState*>(ctx);
            const size_t off = st->offset_of(ptr);
            const size_t p0 = off / st->gran;
            const size_t p1 = (off + size) / st->gran;
            for (size_t p = p0; p < p1; ++p) st->page_mapped[p] = false;
            std::memset(st->dev_mem.data() + off, 0xDDu, size);
            ++st->unmap_calls;
        };
        ops.mem_release = [](unsigned long long handle, void* ctx) {
            auto* st = static_cast<FakeVmmState*>(ctx);
            st->live_handles.erase(handle);
        };
        ops.copy_d2h = [](void* dst_host, const void* src_dev, size_t bytes, void*, void* ctx) -> bool {
            auto* st = static_cast<FakeVmmState*>(ctx);
            const size_t off = st->offset_of(src_dev);
            if (!st->range_mapped(off, bytes)) return false;
            std::memcpy(dst_host, st->dev_mem.data() + off, bytes);
            return true;
        };
        ops.copy_h2d = [](void* dst_dev, const void* src_host, size_t bytes, void*, void* ctx) -> bool {
            auto* st = static_cast<FakeVmmState*>(ctx);
            if (st->fail_next_h2d) {
                st->fail_next_h2d = false;
                return false;
            }
            const size_t off = st->offset_of(dst_dev);
            if (!st->range_mapped(off, bytes)) return false;
            std::memcpy(st->dev_mem.data() + off, src_host, bytes);
            return true;
        };
        ops.zero_dev = [](void* dst_dev, size_t bytes, void*, void* ctx) -> bool {
            auto* st = static_cast<FakeVmmState*>(ctx);
            const size_t off = st->offset_of(dst_dev);
            if (!st->range_mapped(off, bytes)) return false;
            std::memset(st->dev_mem.data() + off, 0, bytes);
            return true;
        };
        ops.host_malloc = [](size_t bytes, void* ctx) -> void* {
            auto* st = static_cast<FakeVmmState*>(ctx);
            const int call = st->malloc_calls++;
            if (st->malloc_fail_after >= 0 && call >= st->malloc_fail_after) return nullptr;
            void* p = std::malloc(bytes);
            if (p) ++st->live_host_allocs;
            return p;
        };
        ops.host_free = [](void* ptr, void* ctx) {
            if (!ptr) return;
            auto* st = static_cast<FakeVmmState*>(ctx);
            --st->live_host_allocs;
            std::free(ptr);
        };
        ops.sleep_ms = [](int ms, void* ctx) {
            static_cast<FakeVmmState*>(ctx)->sleeps_ms.push_back(ms);
        };
        return ops;
    }
};

void fill_pattern(uint8_t* ptr, size_t len, uint8_t seed) {
    for (size_t i = 0; i < len; ++i) {
        ptr[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 8)) & 0xFFu);
    }
}

void test_compute_dense_shed_plan() {
    constexpr uint64_t MiB = uint64_t(1) << 20;
    constexpr size_t kChunk = size_t(64) << 20;

    // 1. Tier-0 No-Op (e.g. 96 GiB card with 60 GiB free, asking for 3,580 MiB reserve).
    {
        const DenseElasticPlan p = compute_dense_shed_plan(
            60000 * MiB, 3580 * MiB, 256 * MiB, 1400 * MiB, 16000 * MiB, 0, kChunk);
        check(p.tier == DenseShedTier::None, "plan 96G: Tier-0 No-Op");
        check(p.shortfall_b == 0 && p.shed_dense_bytes == 0 && p.shed_nvfp4_bytes == 0,
              "plan 96G: zero shortfall and zero shed bytes");
    }

    // 2. Tier-1a sufficient (shortfall 200 MiB, prefill scratch 256 MiB).
    {
        const DenseElasticPlan p = compute_dense_shed_plan(
            3380 * MiB, 3580 * MiB, 256 * MiB, 1400 * MiB, 16000 * MiB, 0, kChunk);
        check(p.tier == DenseShedTier::Tier1a, "plan Tier-1a sufficient");
        check(p.shortfall_b == 200 * MiB, "plan Tier-1a exact shortfall");
        check(p.shed_dense_bytes == 0 && p.shed_nvfp4_bytes == 0, "plan Tier-1a zero VMM shed");
    }

    // 3. Tier-1b sufficient (e.g. 24 GiB card: 2200 MiB free, target 3580 MiB -> shortfall 1380 MiB;
    //    Tier-1a 256 MiB + Tier-1b 1200 MiB = 1456 MiB >= 1380 MiB -> Tier-1b).
    {
        const DenseElasticPlan p = compute_dense_shed_plan(
            2200 * MiB, 3580 * MiB, 256 * MiB, 1200 * MiB, 16000 * MiB, 0, kChunk);
        check(p.tier == DenseShedTier::Tier1b, "plan 24G: Tier-1b sufficient");
        check(p.shortfall_b == 1380 * MiB, "plan 24G: exact shortfall");
        check(p.shed_dense_bytes == 0 && p.shed_nvfp4_bytes == 0, "plan 24G: zero Tier-2 VMM shed");
    }

    // 4. Tier-2 exact shortfall + 64 MiB headroom aligned up to 64 MiB (16 GiB / 24 GiB tight scenario).
    {
        // free = 1000 MiB, target = 3580 MiB -> shortfall = 2580 MiB.
        // Tier-1a = 200 MiB, Tier-1b = 1000 MiB -> need_tier2 = 1380 MiB.
        // with headroom = 1380 + 64 = 1444 MiB -> aligned up to 64 MiB = 1472 MiB (23 chunks).
        const DenseElasticPlan p = compute_dense_shed_plan(
            1000 * MiB, 3580 * MiB, 200 * MiB, 1000 * MiB, 15000 * MiB, 0, kChunk);
        check(p.tier == DenseShedTier::Tier2, "plan 16G/24G: Tier-2 triggered");
        check(p.shortfall_b == 2580 * MiB, "plan Tier-2 exact shortfall");
        check(p.shed_dense_bytes == 1472 * MiB, "plan Tier-2 dense bytes = align64(1380+64) = 1472 MiB");
        check(p.shed_dense_chunks == 23, "plan Tier-2 dense chunks = 23");
        check(p.shed_nvfp4_bytes == 0 && p.shed_nvfp4_chunks == 0, "plan Tier-2 zero nvfp4 when dense covers");
    }

    // 5. Tier-2 spillover from tiny dense norms arena into NVFP4 weight arena.
    {
        // free = 500 MiB, target = 3000 MiB -> shortfall = 2500 MiB; tier1a=0, tier1b=0.
        // with headroom = 2564 MiB -> aligned up = 2624 MiB (41 chunks).
        // dense_avail = 4 MiB (norms only), nvfp4_avail = 15000 MiB.
        // shed_dense = 4 MiB (1 chunk), rem = 2620 MiB -> align64 = 2624 MiB (41 chunks) from nvfp4.
        const DenseElasticPlan p = compute_dense_shed_plan(
            500 * MiB, 3000 * MiB, 0, 0, 4 * MiB, 15000 * MiB, kChunk);
        check(p.tier == DenseShedTier::Tier2, "plan NVFP4 spillover: Tier-2");
        check(p.shed_dense_bytes == 4 * MiB && p.shed_dense_chunks == 1, "plan NVFP4 spillover: 4 MiB dense");
        check(p.shed_nvfp4_bytes == 2624 * MiB && p.shed_nvfp4_chunks == 41,
              "plan NVFP4 spillover: 2624 MiB nvfp4");
    }
}

void test_atomic_malloc_rollback() {
    FakeVmmState st;
    DenseVmmOps ops = st.make_ops();
    DenseVmmBacking vmm;
    vmm.set_ops_for_test(&ops);

    const size_t chunk = 16 * 1024;
    const size_t total = 64 * 1024;  // 4 chunks
    check(vmm.reserve_and_map(0, total, false, chunk), "atomic rollback: reserve_and_map");
    fill_pattern(static_cast<uint8_t*>(vmm.base_ptr()), total, 7);
    const std::vector<uint8_t> expected(static_cast<uint8_t*>(vmm.base_ptr()),
                                        static_cast<uint8_t*>(vmm.base_ptr()) + total);

    st.reset_counters();
    st.malloc_fail_after = 2;  // succeed for chunks 0 & 1, fail on chunk 2
    int cb_calls = 0;
    bool threw_bad_alloc = false;
    try {
        (void) vmm.shed_tail_bytes(3 * chunk, nullptr, [&]() { ++cb_calls; });
    } catch (const std::bad_alloc&) {
        threw_bad_alloc = true;
    }

    check(threw_bad_alloc, "atomic rollback: threw std::bad_alloc on 3rd malloc failure");
    check(cb_calls == 0, "atomic rollback: before_unmap_cb NOT called");
    check(st.unmap_calls == 0, "atomic rollback: 0 chunks unmapped");
    check(st.live_host_allocs == 0, "atomic rollback: 0 leaked host buffers");
    check(vmm.mapped_bytes() == total && vmm.shed_bytes() == 0, "atomic rollback: mapped/shed unchanged");
    check(vmm.backup_count_for_test() == 0, "atomic rollback: 0 backup pointers attached");
    check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "atomic rollback: GPU payload untouched");

    vmm.reset();
    check(st.live_handles.empty() && st.live_host_allocs == 0, "atomic rollback: clean reset");
}

void test_multichunk_shed_restore_bitexact() {
    FakeVmmState st;
    DenseVmmOps ops = st.make_ops();
    DenseVmmBacking vmm;
    vmm.set_ops_for_test(&ops);

    const size_t chunk = 16 * 1024;
    const size_t total = 5 * chunk + 8192;  // 5 full chunks + 1 smaller tail chunk (aligned to 4 KiB gran)
    check(vmm.reserve_and_map(0, total, false, chunk), "multichunk: reserve_and_map");
    check(vmm.chunk_count() == 6, "multichunk: 6 chunks (5 full + 1 tail)");
    void* const orig_base = vmm.base_ptr();

    fill_pattern(static_cast<uint8_t*>(orig_base), total, 42);
    const std::vector<uint8_t> expected(static_cast<uint8_t*>(orig_base),
                                        static_cast<uint8_t*>(orig_base) + total);

    st.reset_counters();
    int cb_calls = 0;
    int unmaps_when_cb_fired = -1;
    const size_t shed = vmm.shed_tail_bytes(3 * chunk, nullptr, [&]() {
        ++cb_calls;
        unmaps_when_cb_fired = st.unmap_calls;
    });

    // Tail chunk is 8 KiB, plus 3 full 16 KiB chunks = 56 KiB (>= 48 KiB target).
    check(shed == 3 * chunk + 8192, "multichunk: shed exact tail chunks >= target");
    check(cb_calls == 1, "multichunk: before_unmap_cb called exactly once");
    check(unmaps_when_cb_fired == 0, "multichunk: before_unmap_cb fired strictly before first unmap");
    check(vmm.shed_bytes() == shed && vmm.mapped_bytes() == total - shed, "multichunk: shed/mapped accounting");
    check(vmm.backup_count_for_test() == 4, "multichunk: 4 host backups held while shed");
    check(st.live_handles.size() == 2, "multichunk: 2 physical handles remain mapped");

    std::string err;
    check(vmm.restore_all(nullptr, nullptr, 0, &err), "multichunk: restore_all succeeded");
    check(err.empty(), "multichunk: restore_all err empty");
    check(vmm.base_ptr() == orig_base, "multichunk: restored to exact same VA");
    check(vmm.mapped_bytes() == total && vmm.shed_bytes() == 0, "multichunk: 100% restored");
    check(vmm.backup_count_for_test() == 0, "multichunk: backup == nullptr for all chunks after restore");
    check(st.live_host_allocs == 0, "multichunk: 0 B leaked host RAM after restore");
    check(st.live_handles.size() == 6, "multichunk: all 6 physical handles mapped");
    check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "multichunk: bit-exact payload restored");

    vmm.reset();
    check(st.live_handles.empty() && st.live_host_allocs == 0, "multichunk: clean reset");
}

void test_restore_oom_retry_and_exhaustion() {
    FakeVmmState st;
    DenseVmmOps ops = st.make_ops();
    DenseVmmBacking vmm;
    vmm.set_ops_for_test(&ops);

    const size_t chunk = 16 * 1024;
    const size_t total = 4 * chunk;
    check(vmm.reserve_and_map(0, total, false, chunk), "oom retry: reserve_and_map");
    fill_pattern(static_cast<uint8_t*>(vmm.base_ptr()), total, 99);
    const std::vector<uint8_t> expected(static_cast<uint8_t*>(vmm.base_ptr()),
                                        static_cast<uint8_t*>(vmm.base_ptr()) + total);

    // Shed all 4 chunks.
    check(vmm.shed_tail_bytes(total, nullptr, nullptr) == total, "oom retry: shed all 4 chunks");

    // Case A: First chunk fails OOM twice, succeeds on 3rd attempt (attempt index 2).
    st.reset_counters();
    st.oom_count_remaining = 2;
    st.oom_on_create_index = 0;
    std::string err;
    check(vmm.restore_all(nullptr, nullptr, 0, &err), "oom retry A: succeeds on attempt 3");
    check(st.sleeps_ms.size() == 2 && st.sleeps_ms[0] == 50 && st.sleeps_ms[1] == 100,
          "oom retry A: backoff schedule 50ms, 100ms");
    check(vmm.shed_bytes() == 0 && vmm.backup_count_for_test() == 0 && st.live_host_allocs == 0,
          "oom retry A: 0 shed, 0 backups left");
    check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "oom retry A: bit-exact");

    // Case B: Shed all 4 chunks again; let chunk 0 & 1 succeed, then exhaust all 5 retries (6 OOMs) on chunk 2.
    check(vmm.shed_tail_bytes(total, nullptr, nullptr) == total, "oom retry B: shed all 4 chunks");
    st.reset_counters();
    st.oom_on_create_index = 2;
    st.oom_count_remaining = 10;  // more than 6 so chunk 2 exhausts all 5 retries
    err.clear();
    const bool ok_partial = vmm.restore_all(nullptr, nullptr, 0, &err);
    check(!ok_partial, "oom retry B: returns false when retries exhausted");
    check(!err.empty(), "oom retry B: populates err_out");
    check(st.sleeps_ms.size() == 5 && st.sleeps_ms[0] == 50 && st.sleeps_ms[1] == 100 &&
              st.sleeps_ms[2] == 200 && st.sleeps_ms[3] == 400 && st.sleeps_ms[4] == 800,
          "oom retry B: exact 5-retry backoff schedule 50,100,200,400,800 ms");
    check(vmm.mapped_bytes() == 2 * chunk && vmm.shed_bytes() == 2 * chunk,
          "oom retry B: accurate partial mapped=2 chunks, shed=2 chunks");
    check(vmm.backup_count_for_test() == 2 && st.live_host_allocs == 2,
          "oom retry B: un-restored chunk 2 & 3 backups preserved, chunk 0 & 1 freed");
    // Chunks 0 & 1 are bit-exact already.
    check(std::memcmp(vmm.base_ptr(), expected.data(), 2 * chunk) == 0,
          "oom retry B: restored prefix chunks 0..1 bit-exact");

    // Now clear OOM and retry restore_all -> restores ONLY remaining chunks 2 & 3!
    st.reset_counters();
    err.clear();
    check(vmm.restore_all(nullptr, nullptr, 0, &err), "oom retry B recovery: subsequent retry succeeds");
    check(vmm.mapped_bytes() == total && vmm.shed_bytes() == 0, "oom retry B recovery: 100% mapped");
    check(vmm.backup_count_for_test() == 0 && st.live_host_allocs == 0, "oom retry B recovery: 0 backups left");
    check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "oom retry B recovery: full payload bit-exact");

    // Case C: H2D failure must unmap & release the new handle and never expose zeroed garbage.
    check(vmm.shed_tail_bytes(chunk, nullptr, nullptr) == chunk, "h2d fail: shed 1 tail chunk");
    st.reset_counters();
    st.fail_next_h2d = true;
    err.clear();
    check(!vmm.restore_all(nullptr, nullptr, 0, &err), "h2d fail: returns false");
    check(vmm.shed_bytes() == chunk && vmm.mapped_bytes() == 3 * chunk,
          "h2d fail: chunk remains unmapped (shed_bytes unchanged)");
    check(vmm.backup_count_for_test() == 1 && st.live_handles.size() == 3,
          "h2d fail: backup kept intact and handle rolled back");
    check(vmm.restore_all(nullptr, nullptr, 0, &err), "h2d fail: retry succeeds");
    check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "h2d fail: bit-exact after retry");

    vmm.reset();
    check(st.live_handles.empty() && st.live_host_allocs == 0, "oom retry: clean reset");
}

void test_idempotent_cycles_and_reconstruct_from_host() {
    FakeVmmState st;
    DenseVmmOps ops = st.make_ops();

    // 1. Repeated incremental shed -> full shed -> no-op shed -> restore -> no-op restore cycles.
    {
        DenseVmmBacking vmm;
        vmm.set_ops_for_test(&ops);
        const size_t chunk = 16 * 1024;
        const size_t total = 4 * chunk;
        check(vmm.reserve_and_map(0, total, false, chunk), "idempotent: reserve_and_map");
        fill_pattern(static_cast<uint8_t*>(vmm.base_ptr()), total, 13);
        const std::vector<uint8_t> expected(static_cast<uint8_t*>(vmm.base_ptr()),
                                            static_cast<uint8_t*>(vmm.base_ptr()) + total);

        for (int cycle = 0; cycle < 3; ++cycle) {
            check(vmm.shed_tail_bytes(chunk, nullptr, nullptr) == chunk, "idempotent: shed 1st chunk");
            check(vmm.shed_tail_bytes(2 * chunk, nullptr, nullptr) == 2 * chunk, "idempotent: incremental shed +2 chunks");
            check(vmm.shed_tail_bytes(2 * chunk, nullptr, nullptr) == chunk, "idempotent: shed final 1 chunk");
            check(vmm.shed_tail_bytes(chunk, nullptr, nullptr) == 0, "idempotent: shed when already empty is no-op");
            check(vmm.mapped_bytes() == 0 && vmm.shed_bytes() == total, "idempotent: all shed");

            std::string err;
            check(vmm.restore_all(nullptr, nullptr, 0, &err), "idempotent: restore_all");
            check(vmm.restore_all(nullptr, nullptr, 0, &err), "idempotent: second restore_all is no-op");
            check(vmm.mapped_bytes() == total && vmm.shed_bytes() == 0, "idempotent: fully restored");
            check(st.live_host_allocs == 0, "idempotent: 0 host allocs after cycle");
            check(std::memcmp(vmm.base_ptr(), expected.data(), total) == 0, "idempotent: bit-exact across cycles");
        }
        vmm.reset();
    }

    // 2. reconstruct_from_host = true (e.g. cuda_tok_embd_vmm_): 0 D2H backups, alignment tail zeroed.
    {
        st.reset_counters();
        DenseVmmBacking vmm;
        vmm.set_ops_for_test(&ops);
        const size_t chunk = 16 * 1024;
        const size_t logical_bytes = 2 * chunk + 1234;  // non-gran-aligned logical size -> reserved = 36 KiB
        std::vector<uint8_t> host_src(logical_bytes);
        fill_pattern(host_src.data(), logical_bytes, 77);

        check(vmm.reserve_and_map(0, logical_bytes, /*reconstruct_from_host=*/true, chunk),
              "reconstruct: reserve_and_map");
        check(vmm.reserved_bytes() == 2 * chunk + 4096, "reconstruct: reserved aligned to gran (36 KiB)");

        // Shed all -> 0 malloc calls, 0 backups.
        const size_t shed = vmm.shed_tail_bytes(vmm.reserved_bytes(), nullptr, nullptr);
        check(shed == vmm.reserved_bytes(), "reconstruct: shed full range");
        check(st.malloc_calls == 0 && st.live_host_allocs == 0, "reconstruct: 0 host backup allocations");
        check(vmm.backup_count_for_test() == 0, "reconstruct: 0 backup pointers");

        // Restore from host_src -> logical prefix matches host_src and alignment tail is zeroed.
        std::string err;
        check(vmm.restore_all(nullptr, host_src.data(), host_src.size(), &err), "reconstruct: restore_all ok");
        const auto* dev = static_cast<const uint8_t*>(vmm.base_ptr());
        check(std::memcmp(dev, host_src.data(), logical_bytes) == 0, "reconstruct: logical payload bit-exact");
        bool tail_zero = true;
        for (size_t i = logical_bytes; i < vmm.reserved_bytes(); ++i) {
            if (dev[i] != 0u) {
                tail_zero = false;
                break;
            }
        }
        check(tail_zero, "reconstruct: alignment tail zeroed");
        vmm.reset();
        check(st.live_handles.empty() && st.live_host_allocs == 0, "reconstruct: clean reset");
    }
}

}  // namespace

int main() {
    test_compute_dense_shed_plan();
    test_atomic_malloc_rollback();
    test_multichunk_shed_restore_bitexact();
    test_restore_oom_retry_and_exhaustion();
    test_idempotent_cycles_and_reconstruct_from_host();

    std::printf("poly_dense_vmm_elastic_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
