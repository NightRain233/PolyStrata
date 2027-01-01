// engine/metal/poly_tests/mtl4_runtime_test.cpp
// Comprehensive correctness and lifecycle test suite for strata_poly_gpu_metal's opt-in
// native Metal 4 (MTL4) command backend. Supports optional `--fallback` mode to exercise
// the same checks on the Metal 3 path.

#include "mtl4_backend.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace g = strata::gpu;
namespace m = strata::gpu::metal;

namespace strata::gpu { uint64_t purge_device_allocations(size_t min_bytes); }

namespace {

void ck(g::Error e, const char* expr, int line) {
    if (e != g::kSuccess) {
        std::fprintf(stderr, "FAIL mtl4_runtime_test.cpp:%d: %s -> %s (%d)\n",
                     line, expr, g::error_string(e), static_cast<int>(e));
        std::exit(1);
    }
}

void must(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL mtl4_runtime_test.cpp:%d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CK(x) ck((x), #x, __LINE__)
#define MUST(x) must((x), #x, __LINE__)

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit DevBuf(size_t n) : bytes(n) { CK(g::malloc_device_raw(&ptr, n)); }
    ~DevBuf() { if (ptr) g::free_device(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void write(const void* src, size_t n) const {
        CK(g::memcpy_sync(ptr, src, n, g::kHostToDevice));
    }
    template <typename T>
    std::vector<T> read(size_t count) const {
        std::vector<T> out(count);
        CK(g::memcpy_sync(out.data(), ptr, count * sizeof(T), g::kDeviceToHost));
        return out;
    }
};

constexpr const char* kTestMsl = R"(
#include <metal_stdlib>
using namespace metal;

struct AddArgs {
    device uint* src;
    device uint* dst;
    uint n;
    uint add_val;
    uint mul_val;
    uint pad;
};

kernel void vec_affine_u32(constant AddArgs& a [[buffer(0)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= a.n) return;
    a.dst[tid] = a.src[tid] * a.mul_val + a.add_val;
}

struct BigArgs {
    device uint* dst;
    uint n;
    uint vals[60];
};

kernel void big_args_sum(constant BigArgs& a [[buffer(0)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= a.n) return;
    uint s = 0u;
    for (uint i = 0; i < 60u; ++i) s += a.vals[i];
    a.dst[tid] = s + tid;
}

struct FillIndArgs {
    device uint* ind;
    uint gx;
    uint gy;
    uint gz;
};

kernel void write_indirect_grid(constant FillIndArgs& a [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        a.ind[0] = a.gx;
        a.ind[1] = a.gy;
        a.ind[2] = a.gz;
    }
}

struct DisjointArgs {
    device uint* buf;
    uint offset;
    uint count;
    uint val;
};

kernel void fill_slice_u32(constant DisjointArgs& a [[buffer(0)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= a.count) return;
    a.buf[a.offset + tid] = a.val;
}
)";

struct AddArgs {
    uint64_t src;
    uint64_t dst;
    uint32_t n;
    uint32_t add_val;
    uint32_t mul_val;
    uint32_t pad;
};

struct BigArgs {
    uint64_t dst;
    uint32_t n;
    uint32_t vals[60];
};

struct FillIndArgs {
    uint64_t ind;
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
};

struct DisjointArgs {
    uint64_t buf;
    uint32_t offset;
    uint32_t count;
    uint32_t val;
};

struct Pipelines {
    MTL::ComputePipelineState* affine = nullptr;
    MTL::ComputePipelineState* big_sum = nullptr;
    MTL::ComputePipelineState* write_ind = nullptr;
    MTL::ComputePipelineState* fill_slice = nullptr;
};

Pipelines compile_pipelines() {
    Pipelines p;
    std::string err;
    p.affine = m::pipeline("mtl4_rt_test", kTestMsl, "vec_affine_u32", err);
    MUST(p.affine != nullptr);
    p.big_sum = m::pipeline("mtl4_rt_test", kTestMsl, "big_args_sum", err);
    MUST(p.big_sum != nullptr);
    p.write_ind = m::pipeline("mtl4_rt_test", kTestMsl, "write_indirect_grid", err);
    MUST(p.write_ind != nullptr);
    p.fill_slice = m::pipeline("mtl4_rt_test", kTestMsl, "fill_slice_u32", err);
    MUST(p.fill_slice != nullptr);
    return p;
}

void test_enable_disable_idempotency(bool fallback_mode) {
    if (fallback_mode) {
        MUST(!m::mtl4_active());
        MUST(m::enable_mtl4(false));
        MUST(!m::mtl4_active());
        std::puts("  [PASS] 1. fallback Metal 3 mode inactive & idempotent");
        return;
    }
    MUST(m::enable_mtl4(true));
    MUST(m::mtl4_active());
    MUST(m::enable_mtl4(true));
    MUST(m::mtl4_active());

    for (int round = 0; round < 3; ++round) {
        g::Stream s = nullptr;
        CK(g::stream_create(&s));
        DevBuf b(1024);
        CK(g::memset_async(b.ptr, 0x2A + round, 1024, s));
        CK(g::stream_synchronize(s));
        auto got = b.read<uint8_t>(1024);
        for (uint8_t v : got) MUST(v == static_cast<uint8_t>(0x2A + round));
        CK(g::stream_destroy(s));
        MUST(m::enable_mtl4(false));
        MUST(!m::mtl4_active());
        MUST(m::enable_mtl4(false));
        MUST(m::enable_mtl4(true));
        MUST(m::mtl4_active());
    }
    std::puts("  [PASS] 1. enable/disable idempotency & repeated init/sync/teardown");
}

void test_compute_barrier_and_parallel_wave(const Pipelines& p) {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    constexpr uint32_t kN = 1024;
    DevBuf a(kN * sizeof(uint32_t));
    DevBuf b(kN * sizeof(uint32_t));
    DevBuf c(kN * sizeof(uint32_t));
    std::vector<uint32_t> init(kN);
    for (uint32_t i = 0; i < kN; ++i) init[i] = i + 1u;
    a.write(init.data(), kN * sizeof(uint32_t));

    // Dependent compute chain: b = a*3 + 5, then c = b*2 + 7 (requires hazard barrier).
    AddArgs args1{reinterpret_cast<uint64_t>(a.ptr), reinterpret_cast<uint64_t>(b.ptr), kN, 5u, 3u, 0u};
    const void* ptrs1[2] = {a.ptr, b.ptr};
    const m::Access modes1[2] = {m::Access::R, m::Access::W};
    m::Resources res1{ptrs1, 2, true, nullptr, modes1, nullptr, true, nullptr};
    CK(m::dispatch(s, p.affine, &args1, sizeof(args1), {kN / 256u, 1, 1}, {256, 1, 1}, 0, res1));

    AddArgs args2{reinterpret_cast<uint64_t>(b.ptr), reinterpret_cast<uint64_t>(c.ptr), kN, 7u, 2u, 0u};
    const void* ptrs2[2] = {b.ptr, c.ptr};
    const m::Access modes2[2] = {m::Access::R, m::Access::W};
    m::Resources res2{ptrs2, 2, true, nullptr, modes2, nullptr, true, nullptr};
    CK(m::dispatch(s, p.affine, &args2, sizeof(args2), {kN / 256u, 1, 1}, {256, 1, 1}, 0, res2));

    // Disjoint wave inside ParallelScope (4 non-overlapping slices).
    DevBuf wave(4u * 256u * sizeof(uint32_t));
    {
        m::ParallelScope ps(s, true);
        for (uint32_t slice = 0; slice < 4u; ++slice) {
            DisjointArgs da{reinterpret_cast<uint64_t>(wave.ptr), slice * 256u, 256u, 100u + slice};
            const void* dp[1] = {wave.ptr};
            const m::Access dm[1] = {m::Access::W};
            m::Resources dr{dp, 1, true, nullptr, dm, nullptr, true, nullptr};
            CK(m::dispatch(s, p.fill_slice, &da, sizeof(da), {1, 1, 1}, {256, 1, 1}, 0, dr));
        }
    }
    CK(g::stream_synchronize(s));

    auto got_c = c.read<uint32_t>(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        const uint32_t want = (init[i] * 3u + 5u) * 2u + 7u;
        MUST(got_c[i] == want);
    }
    auto got_w = wave.read<uint32_t>(4u * 256u);
    for (uint32_t slice = 0; slice < 4u; ++slice) {
        for (uint32_t j = 0; j < 256u; ++j) {
            MUST(got_w[slice * 256u + j] == 100u + slice);
        }
    }
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 2. compute hazard barrier & ParallelScope disjoint wave");
}

void test_interleaved_blit_and_compute(const Pipelines& p) {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    constexpr uint32_t kN = 512;
    DevBuf a(kN * sizeof(uint32_t));
    DevBuf b(kN * sizeof(uint32_t));
    DevBuf c(kN * sizeof(uint32_t));

    // fill -> compute -> copy -> compute -> fill(0-byte no-op) -> copy(0-byte no-op)
    CK(g::memset_async(a.ptr, 0x01, kN * sizeof(uint32_t), s));  // each uint32 == 0x01010101
    AddArgs args1{reinterpret_cast<uint64_t>(a.ptr), reinterpret_cast<uint64_t>(b.ptr), kN, 3u, 2u, 0u};
    CK(m::dispatch(s, p.affine, &args1, sizeof(args1), {kN / 256u, 1, 1}, {256, 1, 1}));
    CK(g::memcpy_async(a.ptr, b.ptr, kN * sizeof(uint32_t), g::kDeviceToDevice, s));
    AddArgs args2{reinterpret_cast<uint64_t>(a.ptr), reinterpret_cast<uint64_t>(c.ptr), kN, 11u, 1u, 0u};
    CK(m::dispatch(s, p.affine, &args2, sizeof(args2), {kN / 256u, 1, 1}, {256, 1, 1}));
    CK(g::memset_async(a.ptr, 0x55, 0, s));
    CK(g::memcpy_async(b.ptr, c.ptr, 0, g::kDeviceToDevice, s));
    CK(g::stream_synchronize(s));

    const uint32_t want = (0x01010101u * 2u + 3u) + 11u;
    auto got_c = c.read<uint32_t>(kN);
    for (uint32_t v : got_c) MUST(v == want);
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 3. interleaved blit <-> compute ordering & 0-byte no-ops");
}

void test_dyn_args_arena_growth(const Pipelines& p) {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    constexpr uint32_t kDispatches = 1200;  // 1200 * 512B = 600 KiB > 256 KiB initial arena
    DevBuf out(kDispatches * sizeof(uint32_t));
    for (uint32_t i = 0; i < kDispatches; ++i) {
        BigArgs ba{};
        ba.dst = reinterpret_cast<uint64_t>(out.ptr) + uint64_t(i) * sizeof(uint32_t);
        ba.n = 1u;
        uint32_t expect = 0u;
        for (uint32_t j = 0; j < 60u; ++j) {
            ba.vals[j] = (i + j) & 31u;
            expect += ba.vals[j];
        }
        (void)expect;
        CK(m::dispatch(s, p.big_sum, &ba, sizeof(ba), {1, 1, 1}, {1, 1, 1}));
    }
    CK(g::stream_synchronize(s));
    auto got = out.read<uint32_t>(kDispatches);
    for (uint32_t i = 0; i < kDispatches; ++i) {
        uint32_t expect = 0u;
        for (uint32_t j = 0; j < 60u; ++j) expect += (i + j) & 31u;
        MUST(got[i] == expect);
    }
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 4. dynamic args arena growth (> 256 KiB in single CB)");
}

void test_graph_capture_replay_submit_and_indirect(const Pipelines& p, bool fallback_mode) {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    constexpr uint32_t kN = 1024;
    DevBuf a(kN * sizeof(uint32_t));
    DevBuf b(kN * sizeof(uint32_t));
    DevBuf c(kN * sizeof(uint32_t));
    DevBuf wave(4u * 256u * sizeof(uint32_t));
    DevBuf ind(16);
    std::vector<uint32_t> init(kN, 7u);
    a.write(init.data(), kN * sizeof(uint32_t));
    CK(g::memset_device(ind.ptr, 0, 16));

    // Verify graph capture with ParallelScope, balanced dispatches, Op::Submit split,
    // and (on MTL4) indirect dispatch inside the graph.
    g::Graph gr = nullptr;
    g::GraphExec gx = nullptr;
    CK(g::begin_capture(s));
    MUST(g::stream_capturing(s));

    // Segment 1: 4 balanced dispatches in ParallelScope.
    {
        m::ParallelScope ps(s, true);
        for (uint32_t slice = 0; slice < 4u; ++slice) {
            DisjointArgs da{reinterpret_cast<uint64_t>(wave.ptr), slice * 256u, 256u, 500u + slice};
            const void* dp[1] = {wave.ptr};
            const m::Access dm[1] = {m::Access::W};
            m::Resources dr{dp, 1, true, nullptr, dm, nullptr, true, nullptr};
            CK(m::dispatch(s, p.fill_slice, &da, sizeof(da), {1, 1, 1}, {256, 1, 1}, 0, dr));
        }
    }
    // Geometric Submit boundary splitting CBs inside graph replay.
    CK(m::submit(s));

    // Segment 2: 4 dependent dispatches (+ indirect dispatch on MTL4).
    AddArgs a1{reinterpret_cast<uint64_t>(a.ptr), reinterpret_cast<uint64_t>(b.ptr), kN, 1u, 2u, 0u};
    AddArgs a2{reinterpret_cast<uint64_t>(b.ptr), reinterpret_cast<uint64_t>(c.ptr), kN, 3u, 1u, 0u};
    AddArgs a3{reinterpret_cast<uint64_t>(c.ptr), reinterpret_cast<uint64_t>(b.ptr), kN, 5u, 2u, 0u};
    FillIndArgs fi{reinterpret_cast<uint64_t>(ind.ptr), kN / 256u, 1u, 1u};
    CK(m::dispatch(s, p.affine, &a1, sizeof(a1), {kN / 256u, 1, 1}, {256, 1, 1}));
    CK(m::dispatch(s, p.affine, &a2, sizeof(a2), {kN / 256u, 1, 1}, {256, 1, 1}));
    CK(m::dispatch(s, p.affine, &a3, sizeof(a3), {kN / 256u, 1, 1}, {256, 1, 1}));
    CK(m::dispatch(s, p.write_ind, &fi, sizeof(fi), {1, 1, 1}, {1, 1, 1}));
    AddArgs a4{reinterpret_cast<uint64_t>(b.ptr), reinterpret_cast<uint64_t>(c.ptr), kN, 9u, 1u, 0u};
    constexpr uint32_t kReplays = 20u;
    if (!fallback_mode) {
        const uint64_t ind_before = m::indirect_dispatches();
        CK(m::dispatch_indirect(s, p.affine, &a4, sizeof(a4), ind.ptr, 0, {256, 1, 1}));
        CK(g::end_capture(s, &gr));
        CK(g::graph_instantiate(&gx, gr));
        CK(g::graph_destroy(gr));
        for (uint32_t r = 0; r < kReplays; ++r) CK(g::graph_launch(gx, s));
        CK(g::stream_synchronize(s));
        MUST(m::indirect_dispatches() >= ind_before + kReplays);
    } else {
        MUST(m::dispatch_indirect(s, p.affine, &a4, sizeof(a4), ind.ptr, 0, {256, 1, 1}) == g::kErrorUnsupported);
        CK(m::dispatch(s, p.affine, &a4, sizeof(a4), {kN / 256u, 1, 1}, {256, 1, 1}));
        CK(g::end_capture(s, &gr));
        CK(g::graph_instantiate(&gx, gr));
        CK(g::graph_destroy(gr));
        for (uint32_t r = 0; r < kReplays; ++r) CK(g::graph_launch(gx, s));
        CK(g::stream_synchronize(s));
    }

    const uint32_t want = (((7u * 2u + 1u) + 3u) * 2u + 5u) + 9u;
    auto got_c = c.read<uint32_t>(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        if (got_c[i] != want) {
            std::fprintf(stderr, "  mismatch got_c[%u]=%u want=%u\n", i, got_c[i], want);
            MUST(got_c[i] == want);
        }
    }
    auto got_w = wave.read<uint32_t>(4u * 256u);
    for (uint32_t slice = 0; slice < 4u; ++slice) {
        for (uint32_t j = 0; j < 256u; ++j) MUST(got_w[slice * 256u + j] == 500u + slice);
    }
    CK(g::graph_exec_destroy(gx));
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 5. graph capture/replay (ParallelScope + Submit + indirect dispatch)");
}

void test_dynamic_residency_churn(const Pipelines& p) {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    DevBuf dst(256 * sizeof(uint32_t));
    for (int i = 0; i < 8; ++i) {
        void* tmp = nullptr;
        CK(g::malloc_device_raw(&tmp, 1u << 20));
        CK(g::memset_async(tmp, i + 1, 1024, s));
        AddArgs a{reinterpret_cast<uint64_t>(tmp), reinterpret_cast<uint64_t>(dst.ptr), 256u, 1u, 1u, 0u};
        CK(m::dispatch(s, p.affine, &a, sizeof(a), {1, 1, 1}, {256, 1, 1}));
        CK(g::stream_synchronize(s));
        uint32_t byte_v = static_cast<uint32_t>(i + 1);
        uint32_t word = byte_v | (byte_v << 8) | (byte_v << 16) | (byte_v << 24);
        auto got = dst.read<uint32_t>(256);
        MUST(got[0] == word + 1u);
        CK(g::free_device(tmp));
    }
    void* big_tmp = nullptr;
    CK(g::malloc_device_raw(&big_tmp, 2u << 20));
    const uint64_t purged = g::purge_device_allocations(2u << 20);
    MUST(purged >= (2u << 20));
    CK(g::free_device(big_tmp));
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 6. dynamic malloc/free/purge residency churn");
}

void test_events_doorbell_and_host_func(const Pipelines& p) {
    g::Stream s1 = nullptr, s2 = nullptr;
    CK(g::stream_create(&s1));
    CK(g::stream_create(&s2));
    g::Event ev = nullptr;
    CK(g::event_create(&ev));
    DevBuf x(256 * sizeof(uint32_t));
    DevBuf y(256 * sizeof(uint32_t));

    CK(g::memset_async(x.ptr, 0x03, 256 * sizeof(uint32_t), s1));
    CK(g::event_record(ev, s1));
    CK(g::stream_wait_event(s2, ev));
    AddArgs a{reinterpret_cast<uint64_t>(x.ptr), reinterpret_cast<uint64_t>(y.ptr), 256u, 7u, 1u, 0u};
    CK(m::dispatch(s2, p.affine, &a, sizeof(a), {1, 1, 1}, {256, 1, 1}));

    std::atomic<int> host_called{0};
    auto cb = [](void* arg) { static_cast<std::atomic<int>*>(arg)->fetch_add(1, std::memory_order_release); };
    CK(g::launch_host_func(s2, cb, &host_called));
    CK(g::stream_synchronize(s2));
    MUST(host_called.load(std::memory_order_acquire) == 1);
    auto got = y.read<uint32_t>(256);
    MUST(got[0] == 0x03030303u + 7u);

    // Doorbell signal/wait on s1 <-> host.
    const uint64_t base = m::bell_begin_pass(s1, 1);
    CK(m::bell_record_signal(s1, 1));
    CK(m::bell_record_wait(s1, 2));
    CK(m::submit(s1));
    MUST(m::bell_wait_host(s1, base + 1, 5000));
    m::bell_signal_host(s1, base + 2);
    CK(g::stream_synchronize(s1));

    CK(g::event_destroy(ev));
    CK(g::stream_destroy(s2));
    CK(g::stream_destroy(s1));
    std::puts("  [PASS] 7. cross-stream Event, BellSignal/BellWait & launch_host_func");
}

void test_timeline_markers_and_empty_host_func(const Pipelines& p) {
    // A: s1 GPU chain -> event_record(ev, s1) -> idle s2 stream_wait_event(s2, ev) ->
    //    verify transitive event_record(ev2, s2)+event_synchronize(ev2), D2H copy on s2,
    //    and stream_synchronize(s2) wait for s1 and read exact results.
    {
        g::Stream s1 = nullptr, s2 = nullptr;
        CK(g::stream_create(&s1));
        CK(g::stream_create(&s2));
        g::Event ev = nullptr, ev2 = nullptr;
        CK(g::event_create(&ev));
        CK(g::event_create(&ev2));
        constexpr uint32_t kN = 1024;
        DevBuf src(kN * sizeof(uint32_t));
        DevBuf tmp(kN * sizeof(uint32_t));
        std::vector<uint32_t> init(kN, 5u);
        src.write(init.data(), kN * sizeof(uint32_t));

        uint32_t val = 5u;
        for (int iter = 0; iter < 64; ++iter) {
            const void* in_p = (iter & 1) ? tmp.ptr : src.ptr;
            const void* out_p = (iter & 1) ? src.ptr : tmp.ptr;
            AddArgs a{reinterpret_cast<uint64_t>(in_p), reinterpret_cast<uint64_t>(out_p), kN, 1u, 1u, 0u};
            CK(m::dispatch(s1, p.affine, &a, sizeof(a), {kN / 256u, 1, 1}, {256, 1, 1}));
            val += 1u;
        }
        CK(g::event_record(ev, s1));
        CK(g::stream_wait_event(s2, ev));
        CK(g::event_record(ev2, s2));
        CK(g::event_synchronize(ev2));
        std::vector<uint32_t> host_out(kN, 0u);
        CK(g::memcpy_async(host_out.data(), src.ptr, kN * sizeof(uint32_t), g::kDeviceToHost, s2));
        CK(g::stream_synchronize(s2));
        for (uint32_t i = 0; i < kN; ++i) MUST(host_out[i] == val);

        // Also test idle s2 wait -> immediate D2H memcpy_async without explicit sync before read.
        AddArgs a2{reinterpret_cast<uint64_t>(src.ptr), reinterpret_cast<uint64_t>(tmp.ptr), kN, 7u, 1u, 0u};
        CK(m::dispatch(s1, p.affine, &a2, sizeof(a2), {kN / 256u, 1, 1}, {256, 1, 1}));
        CK(g::event_record(ev, s1));
        CK(g::stream_wait_event(s2, ev));
        std::fill(host_out.begin(), host_out.end(), 0u);
        CK(g::memcpy_async(host_out.data(), tmp.ptr, kN * sizeof(uint32_t), g::kDeviceToHost, s2));
        for (uint32_t i = 0; i < kN; ++i) MUST(host_out[i] == val + 7u);

        CK(g::event_destroy(ev2));
        CK(g::event_destroy(ev));
        CK(g::stream_destroy(s2));
        CK(g::stream_destroy(s1));
    }

    // B: empty launch_host_func on a brand-new idle stream.
    {
        g::Stream s_idle = nullptr;
        CK(g::stream_create(&s_idle));
        std::atomic<int> called{0};
        auto cb = [](void* arg) { static_cast<std::atomic<int>*>(arg)->fetch_add(1, std::memory_order_release); };
        CK(g::launch_host_func(s_idle, cb, &called));
        CK(g::stream_synchronize(s_idle));
        MUST(called.load(std::memory_order_acquire) == 1);
        CK(g::stream_destroy(s_idle));
    }

    // C: BellSignal -> BellWait must keep stream_query() == kNotReady until host signals bell.
    {
        g::Stream sb = nullptr;
        CK(g::stream_create(&sb));
        const uint64_t base = m::bell_begin_pass(sb, 1);
        CK(m::bell_record_signal(sb, 1));
        CK(m::bell_record_wait(sb, 2));
        CK(m::submit(sb));
        MUST(m::bell_wait_host(sb, base + 1, 5000));
        MUST(g::stream_query(sb) == g::kNotReady);
        m::bell_signal_host(sb, base + 2);
        CK(g::stream_synchronize(sb));
        MUST(g::stream_query(sb) == g::kSuccess);
        CK(g::stream_destroy(sb));
    }
    std::puts("  [PASS] 8. timeline markers (transitive wait, idle host_func, BellWait kNotReady)");
}

void test_deep_doorbell_graph_no_deadlock(const Pipelines& p, bool fallback_mode) {
    // Regression test for partial-VRAM doorbell single-thread self-deadlock:
    // 24 layers * (compute CB + BellSignal marker CB + BellWait marker CB) = 72 CBs
    // in a single graph_launch(), > 2x kMtl4MaxSlots (32). Layer 0's BellWait stalls q4
    // until this same CPU thread returns from graph_launch() and drives bell_signal_host().
    constexpr uint32_t kLayers = 24u;
    constexpr uint32_t kN = 256u;
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    DevBuf buf_a(kN * sizeof(uint32_t));
    DevBuf buf_b(kN * sizeof(uint32_t));
    std::vector<uint32_t> init(kN, 100u);
    buf_a.write(init.data(), kN * sizeof(uint32_t));

    g::Graph gr = nullptr;
    g::GraphExec gx = nullptr;
    CK(g::begin_capture(s));
    for (uint32_t l = 0; l < kLayers; ++l) {
        const void* in_p = (l & 1u) ? buf_b.ptr : buf_a.ptr;
        const void* out_p = (l & 1u) ? buf_a.ptr : buf_b.ptr;
        AddArgs a{reinterpret_cast<uint64_t>(in_p), reinterpret_cast<uint64_t>(out_p), kN, 1u, 1u, 0u};
        CK(m::dispatch(s, p.affine, &a, sizeof(a), {1, 1, 1}, {kN, 1, 1}));
        CK(m::bell_record_signal(s, 2u * uint64_t(l) + 1u));
        CK(m::bell_record_wait(s, 2u * uint64_t(l) + 2u));
    }
    CK(g::end_capture(s, &gr));
    CK(g::graph_instantiate(&gx, gr));
    CK(g::graph_destroy(gr));

    for (uint32_t replay = 0; replay < 2u; ++replay) {
        const uint64_t base = m::bell_begin_pass(s, kLayers);
        // Must NOT block or deadlock even though all 72 CBs remain in-flight behind layer 0's BellWait.
        CK(g::graph_launch(gx, s));
        CK(m::submit(s));
        if (!fallback_mode) {
            const size_t burst_slots = m::testing::mtl4_stream_slot_count(s);
            MUST(burst_slots > 32u);
        }
        MUST(g::stream_query(s) == g::kNotReady);

        // Same CPU thread serves every doorbell layer strictly after graph_launch() returned.
        for (uint32_t l = 0; l < kLayers; ++l) {
            MUST(m::bell_wait_host(s, base + 2u * uint64_t(l) + 1u, 5000));
            m::bell_signal_host(s, base + 2u * uint64_t(l) + 2u);
        }
        CK(g::stream_synchronize(s));
        MUST(g::stream_query(s) == g::kSuccess);
        if (!fallback_mode) {
            const size_t drained_slots = m::testing::mtl4_stream_slot_count(s);
            MUST(drained_slots <= 32u);
        }
        auto got = buf_a.read<uint32_t>(kN);
        const uint32_t expect = 100u + (replay + 1u) * kLayers;
        for (uint32_t i = 0; i < kN; ++i) MUST(got[i] == expect);
    }

    CK(g::graph_exec_destroy(gx));
    CK(g::stream_destroy(s));
    std::puts("  [PASS] 9. 24-layer (>=72 CB) single-thread doorbell graph no-deadlock + slot reclaim");
}

void test_disable_after_failure_drains_cleanly() {
    g::Stream s = nullptr;
    CK(g::stream_create(&s));
    DevBuf x(128);
    CK(g::memset_async(x.ptr, 0x42, 128, s));
    m::testing::fail_next_completion();
    (void)m::submit(s);
    // enable_mtl4(false) may return false because sync_err != kSuccess, but MUST still
    // deactivate MTL4 and destroy all mtl4_stream objects cleanly without hanging.
    (void)m::enable_mtl4(false);
    MUST(!m::mtl4_active());
    const g::Error d_err = g::stream_destroy(s);
    MUST(d_err == g::kSuccess || d_err == g::kErrorLaunchFailure);
    std::puts("  [PASS] 10. enable_mtl4(false) drains cleanly after injected completion failure");
}

}  // namespace

int main(int argc, char** argv) {
    bool fallback_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fallback") == 0) fallback_mode = true;
    }

    std::printf("poly_mtl4_runtime_test: mode=%s sdk_supported=%d device_supported=%d\n",
                fallback_mode ? "fallback-m3" : "mtl4",
                m::mtl4_sdk_supported() ? 1 : 0,
                m::mtl4_device_supported() ? 1 : 0);

    if (!fallback_mode && (!m::mtl4_sdk_supported() || !m::mtl4_device_supported())) {
        std::puts("poly_mtl4_runtime_test: Metal 4 SDK or GPUFamilyMetal4 unavailable; skipping cleanly.");
        return 0;
    }

    test_enable_disable_idempotency(fallback_mode);
    const Pipelines p = compile_pipelines();
    test_compute_barrier_and_parallel_wave(p);
    test_interleaved_blit_and_compute(p);
    test_dyn_args_arena_growth(p);
    test_graph_capture_replay_submit_and_indirect(p, fallback_mode);
    test_dynamic_residency_churn(p);
    test_events_doorbell_and_host_func(p);
    test_timeline_markers_and_empty_host_func(p);
    test_deep_doorbell_graph_no_deadlock(p, fallback_mode);

    if (!fallback_mode) {
        test_disable_after_failure_drains_cleanly();
        MUST(!m::mtl4_active());
    }
    std::puts("poly_mtl4_runtime_test: ALL PASS");
    return 0;
}
