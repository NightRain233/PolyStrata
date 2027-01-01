// src/poly/cuda_agg_route_scatter_test.cpp - Host unit tests & opt-in micro-benchmark for
// pure C++17 cuda_agg_route_scatter.hpp. Verifies 100% bit-exact (memcmp == 0) equivalence
// against the reference sequential loop across standard Qwen4 geometry, skewed/hot experts,
// hostile/boundary inputs, heap-fallback 64B realignment, consecutive reuse, and multi-threaded
// pool execution.
//
// Usage: poly_cuda_agg_route_scatter_test [--bench]
#include "cuda_agg_route_scatter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

/// Persistent spin-synchronized worker pool matching Workers::run() semantics for TSan-clean
/// concurrent testing and realistic steady-state multi-threaded micro-timing.
class TestPool {
public:
    explicit TestPool(int n_threads) : n_threads_(n_threads < 1 ? 1 : n_threads) {
        workers_.reserve(static_cast<size_t>(n_threads_ - 1));
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~TestPool() {
        stop_.store(true, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& t : workers_) t.join();
    }

    TestPool(const TestPool&) = delete;
    TestPool& operator=(const TestPool&) = delete;

    int threads() const noexcept { return n_threads_; }
    int run_calls() const noexcept { return run_calls_; }
    void reset_calls() noexcept { run_calls_ = 0; }

    void run(int n, const std::function<void(int)>& fn) {
        ++run_calls_;
        if (n <= 0) return;
        if (n == 1 || workers_.empty()) {
            for (int p = 0; p < n; ++p) fn(p);
            return;
        }
        fn_ = &fn;
        n_tasks_ = n;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        drain();
        const int total_workers = static_cast<int>(workers_.size());
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < total_workers) {
            if ((++spins & 1023) == 0) std::this_thread::yield();
        }
        fn_ = nullptr;
    }

private:
    void drain() {
        const auto& fn = *fn_;
        const int n = n_tasks_;
        for (;;) {
            const int p = next_.fetch_add(1, std::memory_order_relaxed);
            if (p >= n) break;
            fn(p);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            uint64_t g = gen_.load(std::memory_order_acquire);
            while (g == seen) {
                if ((++spins & 1023) == 0) std::this_thread::yield();
                g = gen_.load(std::memory_order_acquire);
            }
            seen = g;
            if (stop_.load(std::memory_order_relaxed)) return;
            drain();
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    int run_calls_ = 0;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int)>* fn_ = nullptr;
    int n_tasks_ = 0;
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> done_{0};
};

struct ScatterOutputs {
    std::vector<int32_t> count;
    std::vector<int32_t> exp_off;
    std::vector<int32_t> exp_cnt;
    std::vector<int32_t> row_tok;
    std::vector<float> row_w;
    std::vector<int64_t> use;
    std::vector<float> prompt_use;
    int rg_all = 0;
    int rc_all = 0;
};

/// Exact reference sequential loop copied verbatim from pre-patch Engine::cuda_moe_rows_agg().
ScatterOutputs run_reference_seq(int win_tokens, int n_used, int n_expert,
                                 const int32_t* ids, const float* wts,
                                 const uint8_t* const* slot_ptrs, const float* h_s_down,
                                 const std::vector<int64_t>& init_use,
                                 const std::vector<float>& init_prompt_use) {
    ScatterOutputs out;
    out.use = init_use;
    out.prompt_use = init_prompt_use;
    if (n_expert <= 0) return out;
    out.count.assign(static_cast<size_t>(n_expert), 0);
    out.exp_off.assign(static_cast<size_t>(n_expert), 0);
    out.exp_cnt.assign(static_cast<size_t>(n_expert), 0);
    if (win_tokens <= 0 || n_used <= 0 || ids == nullptr || wts == nullptr) return out;

    const int rr_all = win_tokens * n_used;
    int rg_all = 0;
    int rc_all = 0;
    for (int i = 0; i < rr_all; ++i) {
        const int32_t id = ids[static_cast<size_t>(i)];
        if (id < 0 || id >= n_expert) continue;
        ++out.count[static_cast<size_t>(id)];
        if (!out.use.empty()) ++out.use[static_cast<size_t>(id)];
        if (!out.prompt_use.empty()) out.prompt_use[static_cast<size_t>(id)] += 1.f;
        ++rg_all;
        if (slot_ptrs != nullptr && slot_ptrs[static_cast<size_t>(id)] != nullptr) ++rc_all;
    }

    int off = 0;
    for (int e = 0; e < n_expert; ++e) {
        out.exp_off[static_cast<size_t>(e)] = off;
        off += out.count[static_cast<size_t>(e)];
    }
    out.row_tok.resize(static_cast<size_t>(rg_all));
    out.row_w.resize(static_cast<size_t>(rg_all));
    for (int t = 0; t < win_tokens; ++t) {
        const int base = t * n_used;
        for (int k = 0; k < n_used; ++k) {
            const int32_t id = ids[static_cast<size_t>(base + k)];
            if (id < 0 || id >= n_expert) continue;
            float wt = wts[static_cast<size_t>(base + k)];
            if (h_s_down != nullptr) wt *= h_s_down[static_cast<size_t>(id)];
            const int pos = out.exp_off[static_cast<size_t>(id)] + out.exp_cnt[static_cast<size_t>(id)]++;
            out.row_tok[static_cast<size_t>(pos)] = t;
            out.row_w[static_cast<size_t>(pos)] = wt;
        }
    }
    out.rg_all = rg_all;
    out.rc_all = rc_all;
    return out;
}

template <typename T>
bool vec_bit_equal(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void verify_bit_exact(const ScatterOutputs& got, const ScatterOutputs& ref, const char* label) {
    check(got.rg_all == ref.rg_all, label);
    check(got.rc_all == ref.rc_all, label);
    check(vec_bit_equal(got.count, ref.count), label);
    check(vec_bit_equal(got.exp_off, ref.exp_off), label);
    check(vec_bit_equal(got.exp_cnt, ref.exp_cnt), label);
    check(vec_bit_equal(got.exp_cnt, got.count), label);
    check(vec_bit_equal(got.row_tok, ref.row_tok), label);
    check(vec_bit_equal(got.row_w, ref.row_w), label);
    check(vec_bit_equal(got.use, ref.use), label);
    check(vec_bit_equal(got.prompt_use, ref.prompt_use), label);
}

void apply_use_updates(int n_expert, const std::vector<int32_t>& count,
                       std::vector<int64_t>& use, std::vector<float>& prompt_use) {
    for (int e = 0; e < n_expert; ++e) {
        const int32_t c = count[static_cast<size_t>(e)];
        if (c == 0) continue;
        if (!use.empty()) use[static_cast<size_t>(e)] += c;
        if (!prompt_use.empty()) prompt_use[static_cast<size_t>(e)] += static_cast<float>(c);
    }
}

uint32_t xorshift32(uint32_t& state) noexcept {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

void make_random_routing(int win_tokens, int n_used, int n_expert, uint32_t seed,
                         std::vector<int32_t>& ids, std::vector<float>& wts) {
    const size_t rr = static_cast<size_t>(win_tokens) * static_cast<size_t>(n_used);
    ids.resize(rr);
    wts.resize(rr);
    uint32_t rng = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < rr; ++i) {
        ids[i] = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(n_expert));
        const uint32_t r = xorshift32(rng);
        // Include -0.0f, subnormals, negative and positive floats to catch any non-bit-exact arithmetic.
        if ((i & 1023u) == 0u) {
            wts[i] = -0.0f;
        } else if ((i & 1023u) == 1u) {
            wts[i] = std::numeric_limits<float>::denorm_min() * 3.0f;
        } else {
            wts[i] = (static_cast<float>(r & 0xFFFFu) / 32768.0f) - 0.5f;
        }
    }
}

void make_slots_and_scales(int n_expert, std::vector<uint8_t>& dummy_storage,
                           std::vector<uint8_t*>& slots, std::vector<float>& h_s_down) {
    dummy_storage.assign(static_cast<size_t>(n_expert), 1u);
    slots.assign(static_cast<size_t>(n_expert), nullptr);
    h_s_down.resize(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        if ((e % 3) != 0) slots[static_cast<size_t>(e)] = &dummy_storage[static_cast<size_t>(e)];
        h_s_down[static_cast<size_t>(e)] = 0.25f + static_cast<float>((e * 37) % 101) * 0.0137f;
    }
}

void test_policy_helpers() {
    using strata::poly::cuda_agg_route_scatter_parts;
    using strata::poly::cuda_agg_route_scatter_range_begin;

    check(cuda_agg_route_scatter_parts(32768, 8, 256, 16, false) == 1, "allow_parallel=false -> 1");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 1, true) == 1, "max_threads=1 -> 1");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 0, true) == 1, "max_threads=0 -> 1");
    check(cuda_agg_route_scatter_parts(0, 8, 256, 16, true) == 1, "win_tokens=0 -> 1");
    check(cuda_agg_route_scatter_parts(1, 8, 256, 16, true) == 1, "win_tokens=1 -> 1");
    check(cuda_agg_route_scatter_parts(2047, 8, 256, 16, true) == 1, "win_tokens=2047 -> 1");
    check(cuda_agg_route_scatter_parts(2048, 8, 256, 16, true) == 2, "win_tokens=2048 -> 2");
    check(cuda_agg_route_scatter_parts(2049, 8, 256, 16, true) == 2, "win_tokens=2049 -> 2");
    check(cuda_agg_route_scatter_parts(4096, 8, 256, 16, true) == 4, "win_tokens=4096 -> 4");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 2, true) == 2, "W=32768 T=2 -> 2");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 8, true) == 8, "W=32768 T=8 -> 8");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 16, true) == 16, "W=32768 T=16 -> 16");
    check(cuda_agg_route_scatter_parts(32768, 8, 256, 64, true) == 16, "W=32768 T=64 clamped -> 16");
    check(cuda_agg_route_scatter_parts(32768, 0, 256, 16, true) == 1, "n_used=0 -> 1");
    check(cuda_agg_route_scatter_parts(32768, 8, 0, 16, true) == 1, "n_expert=0 -> 1");
    check(cuda_agg_route_scatter_parts(32768, 8, 1024, 16, true) == 16, "n_expert=1024 eligible -> 16");
    check(cuda_agg_route_scatter_parts(32768, 8, 1025, 16, true) == 1, "n_expert=1025 above cap -> 1");

    for (int wt : {2048, 2049, 7777, 32768, 65536}) {
        for (int parts : {2, 3, 4, 7, 8, 16}) {
            if (wt / 1024 < parts) continue;
            check(cuda_agg_route_scatter_range_begin(wt, parts, 0) == 0, "range starts at 0");
            check(cuda_agg_route_scatter_range_begin(wt, parts, parts) == wt, "range ends at win_tokens");
            for (int p = 0; p < parts; ++p) {
                const int t0 = cuda_agg_route_scatter_range_begin(wt, parts, p);
                const int t1 = cuda_agg_route_scatter_range_begin(wt, parts, p + 1);
                check(t0 < t1, "each partition non-empty");
            }
        }
    }
}

void test_qwen4_standard_geometry() {
    using strata::poly::CudaAggRouteScatterCounts;
    using strata::poly::cuda_agg_route_scatter;

    constexpr int kWin = 32768;
    constexpr int kUsed = 8;
    constexpr int kExp = 256;

    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_random_routing(kWin, kUsed, kExp, 0xCAFEBABEu, ids, wts);

    std::vector<uint8_t> dummy_storage;
    std::vector<uint8_t*> slots;
    std::vector<float> h_s_down;
    make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

    std::vector<int64_t> init_use(static_cast<size_t>(kExp), 17);
    std::vector<float> init_prompt_use(static_cast<size_t>(kExp), 13.f);

    for (int use_scale = 0; use_scale < 2; ++use_scale) {
        const float* scale_ptr = use_scale ? h_s_down.data() : nullptr;
        const uint8_t* const* slot_ptr = use_scale ? slots.data() : nullptr;
        const ScatterOutputs ref = run_reference_seq(
            kWin, kUsed, kExp, ids.data(), wts.data(), slot_ptr, scale_ptr, init_use, init_prompt_use);

        for (int parts : {1, 2, 4, 8, 16}) {
            TestPool pool(parts);
            ScatterOutputs got;
            got.use = init_use;
            got.prompt_use = init_prompt_use;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, kExp, ids.data(), wts.data(), slot_ptr, scale_ptr,
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                &pool, true);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            apply_use_updates(kExp, got.count, got.use, got.prompt_use);

            verify_bit_exact(got, ref, "qwen4_standard_geometry");
            check(pool.run_calls() == (parts == 1 ? 0 : 2), "qwen4_standard_geometry run_calls");
        }
    }
}

void test_skewed_and_hot_expert() {
    using strata::poly::CudaAggRouteScatterCounts;
    using strata::poly::cuda_agg_route_scatter;

    // 80% hot expert (e=7), 0-count experts (0..31 except 7), rest spread over 32..255.
    {
        constexpr int kWin = 16384;
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        const size_t rr = static_cast<size_t>(kWin) * static_cast<size_t>(kUsed);
        std::vector<int32_t> ids(rr);
        std::vector<float> wts(rr);
        uint32_t rng = 0x9E3779B9u;
        for (size_t i = 0; i < rr; ++i) {
            const uint32_t r = xorshift32(rng);
            if ((r % 100u) < 80u) {
                ids[i] = 7;
            } else {
                ids[i] = static_cast<int32_t>(32u + (r % static_cast<uint32_t>(kExp - 32)));
            }
            wts[i] = static_cast<float>(static_cast<int32_t>(xorshift32(rng) & 0xFFFFu) - 32768) * 1e-4f;
        }
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

        const float* const scale_ptrs[2] = {nullptr, h_s_down.data()};
        for (const float* scale_ptr : scale_ptrs) {
            const ScatterOutputs ref = run_reference_seq(
                kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), scale_ptr, {}, {});
            check(ref.count[0] == 0 && ref.count[31] == 0 && ref.count[7] > static_cast<int32_t>(rr * 75 / 100),
                  "skewed distribution sanity");
            for (int parts : {1, 4, 8, 16}) {
                TestPool pool(parts);
                ScatterOutputs got;
                const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                    kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), scale_ptr,
                    got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                    &pool, true);
                got.rg_all = cnt.rg_all;
                got.rc_all = cnt.rc_all;
                verify_bit_exact(got, ref, "skewed_hot_expert");
            }
        }
    }

    // Extreme: 100% of routes hit expert 0 (with duplicate IDs inside every single token), and 100% hit last expert.
    for (int hot_id : {0, 255}) {
        constexpr int kWin = 4096;
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        const size_t rr = static_cast<size_t>(kWin) * static_cast<size_t>(kUsed);
        std::vector<int32_t> ids(rr, hot_id);
        std::vector<float> wts(rr);
        for (size_t i = 0; i < rr; ++i) wts[i] = static_cast<float>(i + 1) * 0.001f;
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

        const ScatterOutputs ref = run_reference_seq(
            kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(), {}, {});
        TestPool pool(4);
        ScatterOutputs got;
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
            &pool, true);
        got.rg_all = cnt.rg_all;
        got.rc_all = cnt.rc_all;
        verify_bit_exact(got, ref, "single_expert_100pct");
        check(pool.run_calls() == 2, "single_expert_100pct ran parallel");
    }
}

void test_hostile_and_boundary_inputs() {
    using strata::poly::CudaAggRouteScatterCounts;
    using strata::poly::cuda_agg_route_scatter;

    // 1) Mixed negative and out-of-range IDs.
    {
        constexpr int kWin = 4096;
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_random_routing(kWin, kUsed, kExp, 0x51525354u, ids, wts);
        for (size_t i = 0; i < ids.size(); i += 7) {
            switch ((i / 7) % 5) {
                case 0: ids[i] = -1; break;
                case 1: ids[i] = INT32_MIN; break;
                case 2: ids[i] = kExp; break;
                case 3: ids[i] = 999999; break;
                default: ids[i] = INT32_MAX; break;
            }
        }
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

        const ScatterOutputs ref = run_reference_seq(
            kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(), {}, {});
        TestPool pool(4);
        ScatterOutputs got;
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
            &pool, true);
        got.rg_all = cnt.rg_all;
        got.rc_all = cnt.rc_all;
        verify_bit_exact(got, ref, "hostile_mixed_invalid_ids");
        check(pool.run_calls() == 2, "hostile_mixed_invalid_ids ran parallel");
    }

    // 2) All-invalid IDs (rg_all == 0 on parallel-eligible size -> skips Pass 2).
    {
        constexpr int kWin = 4096;
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        std::vector<int32_t> ids(static_cast<size_t>(kWin * kUsed), -1);
        std::vector<float> wts(static_cast<size_t>(kWin * kUsed), 1.0f);
        for (size_t i = 1; i < ids.size(); i += 2) ids[i] = 999999;

        const ScatterOutputs ref = run_reference_seq(kWin, kUsed, kExp, ids.data(), wts.data(), nullptr, nullptr, {}, {});
        TestPool pool(4);
        ScatterOutputs got;
        got.row_tok = {11, 22, 33};
        got.row_w = {1.f, 2.f, 3.f};
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            kWin, kUsed, kExp, ids.data(), wts.data(), nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
            &pool, true);
        got.rg_all = cnt.rg_all;
        got.rc_all = cnt.rc_all;
        verify_bit_exact(got, ref, "hostile_all_invalid_ids");
        check(pool.run_calls() == 1, "hostile_all_invalid_ids skips Pass 2");
    }

    // 3) Boundary sizes: win_tokens = 0, 1, 2047 (below threshold), 2049 (non-divisible parallel).
    for (int wt : {0, 1, 2047, 2049}) {
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        if (wt > 0) make_random_routing(wt, kUsed, kExp, static_cast<uint32_t>(wt + 101), ids, wts);
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

        const ScatterOutputs ref = run_reference_seq(
            wt, kUsed, kExp, ids.empty() ? nullptr : ids.data(), wts.empty() ? nullptr : wts.data(),
            slots.data(), h_s_down.data(), {}, {});
        TestPool pool(8);
        ScatterOutputs got;
        got.count.assign(10, 99);
        got.row_tok.assign(10, 99);
        got.row_w.assign(10, 99.f);
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            wt, kUsed, kExp, ids.empty() ? nullptr : ids.data(), wts.empty() ? nullptr : wts.data(),
            slots.data(), h_s_down.data(),
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
            &pool, true);
        got.rg_all = cnt.rg_all;
        got.rc_all = cnt.rc_all;
        verify_bit_exact(got, ref, "boundary_win_tokens");
        const int expect_calls = (wt >= 2048) ? 2 : 0;
        check(pool.run_calls() == expect_calls, "boundary_win_tokens run_calls");
    }

    // 4) n_used = 0, n_expert = 0, n_expert = -5, ids = nullptr, wts = nullptr.
    {
        TestPool pool(4);
        ScatterOutputs got;
        got.count = {1, 2};
        got.exp_off = {1, 2};
        got.exp_cnt = {1, 2};
        got.row_tok = {1, 2};
        got.row_w = {1.f, 2.f};

        const CudaAggRouteScatterCounts c0 = cuda_agg_route_scatter(
            4096, 0, 256, nullptr, nullptr, nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w, &pool, true);
        check(c0.rg_all == 0 && c0.rc_all == 0 && got.count.size() == 256 && got.row_tok.empty() &&
                  got.row_w.empty() && pool.run_calls() == 0,
              "n_used=0");

        const CudaAggRouteScatterCounts c1 = cuda_agg_route_scatter(
            4096, 8, 0, nullptr, nullptr, nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w, &pool, true);
        check(c1.rg_all == 0 && c1.rc_all == 0 && got.count.empty() && got.exp_off.empty() &&
                  got.exp_cnt.empty() && got.row_tok.empty() && got.row_w.empty(),
              "n_expert=0");

        const CudaAggRouteScatterCounts c2 = cuda_agg_route_scatter(
            4096, 8, -5, nullptr, nullptr, nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w, &pool, true);
        check(c2.rg_all == 0 && c2.rc_all == 0 && got.count.empty(), "n_expert=-5");

        std::vector<int32_t> dummy_ids(16, 0);
        std::vector<float> dummy_wts(16, 1.f);
        const CudaAggRouteScatterCounts c3 = cuda_agg_route_scatter(
            2, 8, 16, dummy_ids.data(), nullptr, nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w, &pool, true);
        check(c3.rg_all == 0 && c3.rc_all == 0 && got.count.size() == 16 && got.row_tok.empty(), "wts=nullptr");
        const CudaAggRouteScatterCounts c4 = cuda_agg_route_scatter(
            2, 8, 16, nullptr, dummy_wts.data(), nullptr, nullptr,
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w, &pool, true);
        check(c4.rg_all == 0 && c4.rc_all == 0 && got.count.size() == 16 && got.row_tok.empty(), "ids=nullptr");
    }

    // 5) n_expert cap boundary: 7 (non-multiple of 16), 1024 (at cap -> parallel), 1025 (above cap -> sequential).
    for (int ne : {7, 1024, 1025}) {
        constexpr int kWin = 4096;
        constexpr int kUsed = 4;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_random_routing(kWin, kUsed, ne, static_cast<uint32_t>(ne * 19 + 3), ids, wts);
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(ne, dummy_storage, slots, h_s_down);

        const ScatterOutputs ref = run_reference_seq(
            kWin, kUsed, ne, ids.data(), wts.data(), slots.data(), h_s_down.data(), {}, {});
        TestPool pool(4);
        ScatterOutputs got;
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            kWin, kUsed, ne, ids.data(), wts.data(), slots.data(), h_s_down.data(),
            got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
            &pool, true);
        got.rg_all = cnt.rg_all;
        got.rc_all = cnt.rc_all;
        verify_bit_exact(got, ref, "n_expert_cap_and_stride");
        check(pool.run_calls() == (ne <= 1024 ? 2 : 0), "n_expert_cap run_calls");
    }

    // 5b) Heap-fallback + 64B realignment path (total_cells = parts * stride > kStackCells 4096):
    //     ne=1024, kWin=8192, pool(8) -> parts=8, stride=1024, total_cells=8192 > 4096;
    //     ne=515,  kWin=8192, pool(8) -> parts=8, stride=528,  total_cells=4224 > 4096 (non-16-multiple).
    for (int ne : {1024, 515}) {
        constexpr int kWin = 8192;
        constexpr int kUsed = 4;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_random_routing(kWin, kUsed, ne, static_cast<uint32_t>(ne * 31 + 7), ids, wts);
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(ne, dummy_storage, slots, h_s_down);

        const float* const scale_ptrs[2] = {nullptr, h_s_down.data()};
        for (const float* scale_ptr : scale_ptrs) {
            const ScatterOutputs ref = run_reference_seq(
                kWin, kUsed, ne, ids.data(), wts.data(), slots.data(), scale_ptr, {}, {});
            TestPool pool(8);
            ScatterOutputs got;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, ne, ids.data(), wts.data(), slots.data(), scale_ptr,
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                &pool, true);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            verify_bit_exact(got, ref, "heap_fallback_64b_realign");
            check(pool.run_calls() == 2, "heap_fallback_64b_realign ran parallel");
        }
    }

    // 6) workers = nullptr (both nullptr_t and typed pointer), parts = 1, allow_parallel = false.
    {
        constexpr int kWin = 4096;
        constexpr int kUsed = 8;
        constexpr int kExp = 256;
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_random_routing(kWin, kUsed, kExp, 0xFACE1234u, ids, wts);
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);
        const ScatterOutputs ref = run_reference_seq(
            kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(), {}, {});

        // nullptr literal
        {
            ScatterOutputs got;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                nullptr, true);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            verify_bit_exact(got, ref, "workers_nullptr_literal");
        }
        // typed TestPool* = nullptr
        {
            TestPool* null_pool = nullptr;
            ScatterOutputs got;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                null_pool, true);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            verify_bit_exact(got, ref, "workers_typed_nullptr");
        }
        // allow_parallel = false (autotune=0 path)
        {
            TestPool pool(8);
            ScatterOutputs got;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                &pool, false);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            verify_bit_exact(got, ref, "allow_parallel_false");
            check(pool.run_calls() == 0, "allow_parallel_false zero pool calls");
        }
        // parts = 1 (single-thread pool)
        {
            TestPool pool(1);
            ScatterOutputs got;
            const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
                kWin, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                got.count, got.exp_off, got.exp_cnt, got.row_tok, got.row_w,
                &pool, true);
            got.rg_all = cnt.rg_all;
            got.rc_all = cnt.rc_all;
            verify_bit_exact(got, ref, "parts_1_pool");
            check(pool.run_calls() == 0, "parts_1_pool zero pool calls");
        }
    }
}

void test_consecutive_reuse() {
    using strata::poly::CudaAggRouteScatterCounts;
    using strata::poly::cuda_agg_route_scatter;

    TestPool pool(8);
    ScatterOutputs reused;
    reused.count.assign(512, 0x77777777);
    reused.exp_off.assign(512, 0x77777777);
    reused.exp_cnt.assign(512, 0x77777777);
    reused.row_tok.assign(1024, 0x77777777);
    reused.row_w.assign(1024, -999.f);

    struct Step {
        int win_tokens;
        int n_used;
        int n_expert;
        bool all_invalid;
        uint32_t seed;
    };
    const Step steps[] = {
        {8192, 8, 256, false, 11},
        {2047, 8, 256, false, 22},
        {0, 8, 256, false, 33},
        {16384, 6, 128, false, 44},
        {4096, 8, 256, true, 55},
        {4096, 8, 256, false, 66},
        {1024, 4, 64, false, 77},
    };

    for (const Step& st : steps) {
        std::vector<int32_t> ids;
        std::vector<float> wts;
        if (st.win_tokens > 0) {
            make_random_routing(st.win_tokens, st.n_used, st.n_expert, st.seed, ids, wts);
            if (st.all_invalid) std::fill(ids.begin(), ids.end(), -1);
        }
        std::vector<uint8_t> dummy_storage;
        std::vector<uint8_t*> slots;
        std::vector<float> h_s_down;
        make_slots_and_scales(st.n_expert, dummy_storage, slots, h_s_down);

        const int32_t* ids_p = ids.empty() ? nullptr : ids.data();
        const float* wts_p = wts.empty() ? nullptr : wts.data();
        const ScatterOutputs ref = run_reference_seq(
            st.win_tokens, st.n_used, st.n_expert, ids_p, wts_p, slots.data(), h_s_down.data(), {}, {});
        const CudaAggRouteScatterCounts cnt = cuda_agg_route_scatter(
            st.win_tokens, st.n_used, st.n_expert, ids_p, wts_p, slots.data(), h_s_down.data(),
            reused.count, reused.exp_off, reused.exp_cnt, reused.row_tok, reused.row_w,
            &pool, true);
        reused.rg_all = cnt.rg_all;
        reused.rc_all = cnt.rc_all;
        verify_bit_exact(reused, ref, "consecutive_reuse");
    }
}

void bench_micro_timing() {
    using Clock = std::chrono::steady_clock;
    using strata::poly::CudaAggRouteScatterCounts;
    using strata::poly::cuda_agg_route_scatter;

    constexpr int kUsed = 8;
    constexpr int kExp = 256;
    constexpr int kWarmup = 3;
    constexpr int kIters = 15;

    std::vector<uint8_t> dummy_storage;
    std::vector<uint8_t*> slots;
    std::vector<float> h_s_down;
    make_slots_and_scales(kExp, dummy_storage, slots, h_s_down);

    for (int win_tokens : {32768, 65536}) {
        std::vector<int32_t> ids;
        std::vector<float> wts;
        make_random_routing(win_tokens, kUsed, kExp, static_cast<uint32_t>(win_tokens ^ 0xA5A5u), ids, wts);

        const ScatterOutputs ref = run_reference_seq(
            win_tokens, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(), {}, {});

        double t1_med_ms = 0.0;
        for (int n_threads : {1, 8, 16}) {
            TestPool pool(n_threads);
            ScatterOutputs out;
            // Warmup & pre-allocate reused output vectors (mirrors Engine layer 1..N steady state).
            for (int w = 0; w < kWarmup; ++w) {
                const CudaAggRouteScatterCounts c = cuda_agg_route_scatter(
                    win_tokens, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                    out.count, out.exp_off, out.exp_cnt, out.row_tok, out.row_w,
                    &pool, n_threads > 1);
                out.rg_all = c.rg_all;
                out.rc_all = c.rc_all;
            }
            verify_bit_exact(out, ref, "bench_micro_timing_parity");

            std::vector<double> samples;
            samples.reserve(kIters);
            double sum_ms = 0.0;
            for (int it = 0; it < kIters; ++it) {
                const auto t0 = Clock::now();
                const CudaAggRouteScatterCounts c = cuda_agg_route_scatter(
                    win_tokens, kUsed, kExp, ids.data(), wts.data(), slots.data(), h_s_down.data(),
                    out.count, out.exp_off, out.exp_cnt, out.row_tok, out.row_w,
                    &pool, n_threads > 1);
                const auto t1 = Clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                samples.push_back(ms);
                sum_ms += ms;
                out.rg_all = c.rg_all;
                out.rc_all = c.rc_all;
            }
            std::sort(samples.begin(), samples.end());
            const double med_ms = samples[samples.size() / 2];
            const double mean_ms = sum_ms / static_cast<double>(kIters);
            if (n_threads == 1) t1_med_ms = med_ms;
            const double speedup = (med_ms > 0.0 && t1_med_ms > 0.0) ? (t1_med_ms / med_ms) : 1.0;
            std::printf("[bench] W=%d rr=%d E=%d %2dT: med=%.3f ms mean=%.3f ms speedup=%.2fx\n",
                        win_tokens, win_tokens * kUsed, kExp, n_threads, med_ms, mean_ms, speedup);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }

    test_policy_helpers();
    test_qwen4_standard_geometry();
    test_skewed_and_hot_expert();
    test_hostile_and_boundary_inputs();
    test_consecutive_reuse();
    if (bench) bench_micro_timing();

    if (g_failed != 0) {
        std::fprintf(stderr, "cuda_agg_route_scatter_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("cuda_agg_route_scatter_test: %d checks PASSED\n", g_checks);
    return 0;
}
