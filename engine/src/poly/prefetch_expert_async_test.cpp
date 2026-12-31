// src/poly/prefetch_expert_async_test.cpp - Deterministic unit tests for cross-platform async
// coalesced cold-expert prefetcher, CrossLayerCoActTable, and 16G UMA headroom throttling.
#include "prefetch_expert_async.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace strata::poly;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_coalesce_spans() {
    std::vector<PrefetchSpan> raw = {
        {0, 409600, 65536, nullptr},   // unsorted
        {0, 0,      65536, nullptr},
        {0, 81920,  65536, nullptr},   // gap = 16 KiB <= 128 KiB -> merge with [0, 65536) -> [0, 147456)
        {0, 16384,  32768, nullptr},   // completely covered -> dedup
        {1, 0,      65536, nullptr},   // different file -> separate span
        {-1, 0,     4096,  nullptr},   // invalid -> dropped
    };
    auto out = coalesce_prefetch_spans(raw, /*max_gap=*/131072u, /*max_span=*/16777216u, /*byte_budget=*/0u);
    check(out.size() == 3u, "coalesced into 3 spans");
    if (out.size() == 3u) {
        check(out[0].file_idx == 0 && out[0].offset == 0 && out[0].length == 147456u, "span 0 merged");
        check(out[1].file_idx == 0 && out[1].offset == 409600 && out[1].length == 65536u, "span 1 preserved");
        check(out[2].file_idx == 1 && out[2].offset == 0 && out[2].length == 65536u, "span 2 file 1");
    }

    // Partial overlap rejected by max_span must trim overlapped prefix and never double-count budget.
    std::vector<PrefetchSpan> ov = {
        {0, 0, 65536, nullptr},
        {0, 32768, 65536, nullptr},
    };
    auto ov_out = coalesce_prefetch_spans(ov, /*max_gap=*/0u, /*max_span=*/65536u, /*byte_budget=*/98304u);
    check(ov_out.size() == 2u, "trimmed partial overlap yields 2 disjoint spans");
    if (ov_out.size() == 2u) {
        check(ov_out[0].offset == 0 && ov_out[0].length == 65536u, "ov span 0 exact");
        check(ov_out[1].offset == 65536u && ov_out[1].length == 32768u, "ov span 1 trimmed");
    }

    // Byte budget cap (UMA headroom throttle)
    auto capped = coalesce_prefetch_spans(raw, 131072u, 16777216u, /*byte_budget=*/160000u);
    size_t tot = 0;
    for (const auto& s : capped) tot += s.length;
    check(tot <= 160000u && !capped.empty(), "byte budget strictly respected");
    std::printf("PASS test_coalesce_spans\n");
}

void test_uma_budget() {
    check(compute_uma_prefetch_budget(2ULL << 30, 3ULL << 30) == 0u, "below floor -> 0");
    check(compute_uma_prefetch_budget(3ULL << 30, 3ULL << 30) == 0u, "at floor -> 0");
    check(compute_uma_prefetch_budget(5ULL << 30, 3ULL << 30, 32ULL << 20) == (32ULL << 20), "clamped to max_layer");
    check(compute_uma_prefetch_budget((3ULL << 30) + (128ULL << 20), 3ULL << 30, 32ULL << 20) == (8ULL << 20),
          "tight UMA 1/16 headroom");
    std::printf("PASS test_uma_budget\n");
}

void test_coact_predictor() {
    CrossLayerCoActTable tbl;
    tbl.reset(/*n_layers=*/4, /*n_experts=*/16);
    check(tbl.ready(), "coact table ready");

    const int32_t prev_ids[2] = {3, 7};
    const int32_t next_ids[2] = {11, 14};
    for (int iter = 0; iter < 5; ++iter) {
        tbl.observe_transition(1, prev_ids, 2, next_ids, 2);
    }

    std::vector<uint8_t> resident(16, 0u);
    resident[11] = 1u;
    std::vector<int64_t> prior(16, 0);
    prior[5] = 50;
    prior[2] = 10;

    std::vector<int32_t> pred;
    tbl.predict_next_cold(1, prev_ids, 2, prior.data(), 16, resident.data(), /*cap=*/3, pred);
    check(pred.size() == 3u, "predicted 3 cold experts");
    if (pred.size() == 3u) {
        check(pred[0] == 14, "highest co-activation cold expert ranked first");
        check(pred[1] == 5, "highest prior cold expert ranked second");
        check(pred[2] == 2, "next prior cold expert ranked third");
    }
    for (int32_t e : pred) check(e != 11, "resident expert excluded");
    std::printf("PASS test_coact_predictor\n");
}

void test_async_worker_lifecycle() {
    AsyncExpertPrefetcher pf;
    check(!pf.worker_started(), "zero threads before enqueue");

    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
#if defined(_WIN32)
    const int pid = ::_getpid();
#else
    const int pid = static_cast<int>(::getpid());
#endif
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() /
        ("poly_prefetch_async_test_" + std::to_string(pid) + "_" + std::to_string(now_ns) + ".bin");
    struct TempCleanup {
        std::filesystem::path p;
        ~TempCleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_path};

    std::vector<uint8_t> buf(262144u, 0x5Au);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    pf.configure({PrefetchFileView{buf.data(), buf.size(), tmp_path.string()}});
    check(!pf.worker_started(), "zero threads after configure");

    PrefetchSpan sp0{}, sp1{};
    const bool r0 = pf.resolve_slice(buf.data() + 0, 65536u, sp0);
    const bool r1 = pf.resolve_slice(buf.data() + 65536u, 65536u, sp1);
    check(r0 && r1, "resolve_slice succeeded");
    check(sp0.file_idx == 0 && sp0.offset == 0 && sp1.offset == 65536u, "resolved offsets exact");

    auto merged = coalesce_prefetch_spans({sp0, sp1});
    check(merged.size() == 1u && merged[0].length == 131072u, "adjacent slices merged");

    const bool enq = pf.enqueue_spans(0, merged);
    check(enq, "enqueue_spans succeeded");
    check(pf.worker_started(), "worker started lazily on enqueue");
    pf.drain();
    check(pf.enqueued_batches() == 1u, "1 batch enqueued");
    check(pf.completed_batches() == 1u, "1 batch completed");
    check(pf.advised_spans() == 1u, "1 span advised");
    check(pf.advised_bytes() == 131072u, "131072 bytes advised");
    pf.stop();
    check(!pf.worker_started(), "worker stopped cleanly");
    std::printf("PASS test_async_worker_lifecycle\n");
}

void test_env_override() {
    async_expert_prefetch_set_override(0);
    check(!async_expert_prefetch_enabled(), "override 0 disables");
    async_expert_prefetch_set_override(1);
    check(async_expert_prefetch_enabled(), "override 1 enables");
    async_expert_prefetch_set_override(-1);
    std::printf("PASS test_env_override\n");
}

}  // namespace

int main() {
    test_coalesce_spans();
    test_uma_budget();
    test_coact_predictor();
    test_async_worker_lifecycle();
    test_env_override();
    if (g_fail > 0) {
        std::fprintf(stderr, "prefetch_expert_async_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("prefetch_expert_async_test: ALL PASS\n");
    return 0;
}
