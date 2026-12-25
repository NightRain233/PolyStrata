#include "phase_prof.hpp"
#include "moe_prof_bytes.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool approx(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol;
}

void test_expected_unique_experts() {
    using strata::poly::expected_unique_experts;
    using strata::poly::moe_weight_bytes_euniq;

    // Edge cases
    CHECK(approx(expected_unique_experts(256, 8, 8, 0), 0.0));
    CHECK(approx(expected_unique_experts(256, 8, 8, -5), 0.0));
    CHECK(approx(expected_unique_experts(0, 8, 8, 64), 64.0));
    CHECK(approx(expected_unique_experts(-1, 8, 8, 64), 64.0));

    // Single token picks k distinct experts (or count if partial cache)
    CHECK(approx(expected_unique_experts(256, 8, 1, 8), 8.0));
    CHECK(approx(expected_unique_experts(256, 8, 1, 5), 5.0));
    CHECK(approx(expected_unique_experts(4, 8, 1, 8), 4.0));

    // Shared expert (n_expert == 1) always touches 1 unique expert regardless of n_tok
    CHECK(approx(expected_unique_experts(1, 1, 8, 8), 1.0));
    CHECK(approx(expected_unique_experts(1, 1, 64, 64), 1.0));

    // All experts selected per token (k >= n_expert)
    CHECK(approx(expected_unique_experts(8, 8, 4, 32), 8.0));
    CHECK(approx(expected_unique_experts(8, 12, 4, 32), 8.0));
    CHECK(approx(expected_unique_experts(8, 8, 4, 5), 5.0));

    // Coupon-collector analytical values: E * (1 - (1 - k/E)^n_tok)
    {
        const double got = expected_unique_experts(256, 8, 8, 64);
        const double ref = 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, 8.0));
        CHECK(approx(got, ref, 1e-9));
        CHECK(got > 57.0 && got < 58.0);
    }
    {
        const double got = expected_unique_experts(256, 8, 16, 128);
        const double ref = 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, 16.0));
        CHECK(approx(got, ref, 1e-9));
        CHECK(got > 101.0 && got < 103.0);
    }
    {
        // Batch-64 decode: 512 slots across 256 experts -> ~222.44 unique experts (not 512 and not 256!)
        const double got = expected_unique_experts(256, 8, 64, 512);
        const double ref = 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, 64.0));
        CHECK(approx(got, ref, 1e-9));
        CHECK(got > 222.0 && got < 223.0);
    }
    {
        // Long prefill saturates smoothly toward E
        const double got = expected_unique_experts(256, 8, 256, 2048);
        CHECK(got > 255.5 && got <= 256.0);
    }
    {
        // Partial cache clamp: count < analytical E_uniq clamps to count
        const double got = expected_unique_experts(256, 8, 8, 20);
        CHECK(approx(got, 20.0));
    }

    // Weight-byte scaling helper
    const uint64_t one_exp = 1000000ULL;
    CHECK(moe_weight_bytes_euniq(0ULL, 256, 8, 8, 64) == 0ULL);
    CHECK(moe_weight_bytes_euniq(one_exp, 256, 8, 8, 0) == 0ULL);
    CHECK(moe_weight_bytes_euniq(one_exp, 1, 1, 8, 8) == one_exp);
    const uint64_t b64 = moe_weight_bytes_euniq(one_exp, 256, 8, 64, 512);
    CHECK(b64 > 222000000ULL && b64 < 223000000ULL);
}

void test_exact_unique_ptrs() {
    using strata::poly::exact_unique_ptrs;

    CHECK(exact_unique_ptrs(nullptr, 4) == 0);
    int vals[100]{};
    const void* empty[1] = {nullptr};
    CHECK(exact_unique_ptrs(empty, 0) == 0);
    CHECK(exact_unique_ptrs(empty, -1) == 0);
    CHECK(exact_unique_ptrs(empty, 1) == 0);

    // Small stack path (<= 64)
    const void* small[8] = {&vals[0], &vals[1], &vals[0], nullptr, &vals[2], &vals[1], &vals[3], &vals[0]};
    CHECK(exact_unique_ptrs(small, 8) == 4);

    const void* all_same[8] = {&vals[5], &vals[5], &vals[5], &vals[5], &vals[5], &vals[5], &vals[5], &vals[5]};
    CHECK(exact_unique_ptrs(all_same, 8) == 1);

    // Overflow > 64 stack cap (zero heap alloc, still exact)
    const void* big[80]{};
    for (int i = 0; i < 70; ++i) big[i] = &vals[i];
    big[70] = &vals[0];   // dup from first 64
    big[71] = &vals[68];  // dup from index >= 64
    big[72] = nullptr;
    big[73] = &vals[69];  // dup from index >= 64
    for (int i = 74; i < 80; ++i) big[i] = &vals[i];  // 6 new distinct pointers
    CHECK(exact_unique_ptrs(big, 80) == 76);
}

void test_interval_union_and_overlap() {
    using namespace strata::poly;
    constexpr int64_t kMs = 1000000LL;

    // 1. Disjoint spans across Main, Aux, Transfer
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 100 * kMs, ProfPhase::Prefill, ProfQueue::Main, 128, 100, 1, 0, 1, 1000000000ULL, 2000000000000ULL});
        rec.record_span({120 * kMs, 150 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
        rec.record_span({160 * kMs, 200 * kMs, ProfPhase::KvTransfer, ProfQueue::Transfer, 0, 0, 0, 2, 0, 500000000ULL, 0});
        const PhaseProfReport r = rec.finalize();
        CHECK(r.totals.spans == 3);
        CHECK(r.totals.overflow_spans == 0);
        CHECK(r.totals.tokens == 128);
        CHECK(approx(r.totals.raw_sum_ms, 170.0));
        CHECK(approx(r.totals.wall_union_ms, 170.0));
        CHECK(approx(r.totals.exposed_sum_ms, 170.0));
        CHECK(approx(r.totals.hidden_sum_ms, 0.0));
        const auto& pre = r.phases[static_cast<size_t>(ProfPhase::Prefill)];
        CHECK(approx(pre.gbps, 10.0, 1e-3));      // 1e9 B / 0.1s = 10 GB/s
        CHECK(approx(pre.tflops, 20.0, 1e-3));    // 2e12 F / 0.1s = 20 TFLOP/s
        CHECK(approx(pre.tok_per_s, 1280.0, 1e-3));
    }

    // 2. 100% hidden Aux inside Main
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 100 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main, 8, 50, 1, 0, 1, 0, 0});
        rec.record_span({20 * kMs, 70 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
        const PhaseProfReport r = rec.finalize();
        const auto& qm = r.queues[static_cast<size_t>(ProfQueue::Main)];
        const auto& qa = r.queues[static_cast<size_t>(ProfQueue::Aux)];
        CHECK(approx(qm.raw_ms, 100.0) && approx(qm.exposed_ms, 100.0) && approx(qm.hidden_ms, 0.0));
        CHECK(approx(qa.raw_ms, 50.0) && approx(qa.exposed_ms, 0.0) && approx(qa.hidden_ms, 50.0));
        CHECK(approx(qa.overlap_pct, 100.0));
        CHECK(approx(r.totals.wall_union_ms, 100.0));
        CHECK(approx(r.totals.raw_sum_ms, 150.0));
        CHECK(approx(r.totals.exposed_sum_ms, 100.0));
        CHECK(approx(r.totals.hidden_sum_ms, 50.0));
    }

    // 3. Partial overlap / overhanging Aux
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 100 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main, 4, 20, 1, 0, 1, 0, 0});
        rec.record_span({50 * kMs, 150 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
        const PhaseProfReport r = rec.finalize();
        const auto& qa = r.queues[static_cast<size_t>(ProfQueue::Aux)];
        CHECK(approx(qa.raw_ms, 100.0));
        CHECK(approx(qa.hidden_ms, 50.0));
        CHECK(approx(qa.exposed_ms, 50.0));
        CHECK(approx(qa.overlap_pct, 50.0));
        CHECK(approx(r.totals.wall_union_ms, 150.0));
        CHECK(approx(r.totals.raw_sum_ms, 200.0));
        CHECK(r.totals.wall_union_ms <= r.totals.raw_sum_ms);
    }

    // 4. Aux spanning a gap across TWO disjoint Main intervals
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 50 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main, 1, 10, 1, 0, 1, 0, 0});
        rec.record_span({100 * kMs, 150 * kMs, ProfPhase::DecodeKeep, ProfQueue::Main, 1, 2, 1, 0, 1, 0, 0});
        rec.record_span({25 * kMs, 125 * kMs, ProfPhase::AuxOverlap, ProfQueue::Transfer, 0, 0, 0, 1, 0, 1024, 0});
        const PhaseProfReport r = rec.finalize();
        const auto& qt = r.queues[static_cast<size_t>(ProfQueue::Transfer)];
        CHECK(approx(qt.raw_ms, 100.0));
        CHECK(approx(qt.hidden_ms, 50.0));
        CHECK(approx(qt.exposed_ms, 50.0));
        CHECK(approx(qt.overlap_pct, 50.0));
        CHECK(approx(r.totals.wall_union_ms, 150.0));
    }

    // 5. Multiple overlapping Aux spans vs Main + reversed/empty span sanitization
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 100 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main, 2, 10, 1, 0, 1, 0, 0});
        rec.record_span({10 * kMs, 60 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
        rec.record_span({40 * kMs, 120 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
        rec.record_span({90 * kMs, 80 * kMs, ProfPhase::Draft, ProfQueue::Main, 0, 0, 0, 0, 0, 0, 0});  // end < start
        const PhaseProfReport r = rec.finalize();
        const auto& qa = r.queues[static_cast<size_t>(ProfQueue::Aux)];
        CHECK(approx(qa.raw_ms, 130.0));
        CHECK(approx(qa.hidden_ms, 110.0));
        CHECK(approx(qa.exposed_ms, 20.0));
        CHECK(approx(qa.exposed_ms + qa.hidden_ms, qa.raw_ms));
        CHECK(approx(r.totals.wall_union_ms, 120.0));
        CHECK(r.totals.wall_union_ms <= r.totals.raw_sum_ms);
    }
}

void test_overflow_cap_and_multithread() {
    using namespace strata::poly;
    constexpr int64_t kMs = 1000000LL;

    // Bounded storage folding
    {
        PhaseProfRecorder rec(/*max_spans=*/4);
        for (int i = 0; i < 7; ++i) {
            rec.record_span({i * 10 * kMs, (i + 1) * 10 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main,
                             2, 5, 1, 0, 1, 1000ULL, 2000ULL});
        }
        CHECK(rec.recorded_span_count() == 4);
        const PhaseProfReport r = rec.finalize();
        CHECK(r.totals.spans == 7);
        CHECK(r.totals.overflow_spans == 3);
        CHECK(r.totals.tokens == 14);
        CHECK(r.totals.dispatches == 35);
        CHECK(r.totals.bytes == 7000ULL);
        CHECK(r.totals.flops == 14000ULL);
        CHECK(approx(r.totals.raw_sum_ms, 70.0));
        CHECK(approx(r.totals.wall_union_ms, 70.0));
        rec.reset();
        CHECK(!rec.has_spans());
        CHECK(rec.recorded_span_count() == 0);
    }

    // Concurrent thread safety
    {
        PhaseProfRecorder rec;
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&rec, t] {
                for (int i = 0; i < 100; ++i) {
                    const int64_t base = (int64_t(t) * 1000 + int64_t(i)) * 1000LL;
                    rec.record_span({base, base + 500LL,
                                     t == 0 ? ProfPhase::DecodeVerify : ProfPhase::AuxOverlap,
                                     t == 0 ? ProfQueue::Main : ProfQueue::Aux,
                                     1, 1, 0, 0, 0, 100ULL, 200ULL});
                }
            });
        }
        for (auto& th : threads) th.join();
        const PhaseProfReport r = rec.finalize();
        CHECK(r.totals.spans == 400);
        // totals.tokens counts semantic Prefill + DecodeKeep/DecodeVerify tokens only (100 from thread 0).
        CHECK(r.totals.tokens == 100);
        CHECK(r.totals.bytes == 40000ULL);
        CHECK(r.totals.flops == 80000ULL);
    }

    // Semantic totals.tokens: Prefill + DecodeKeep (when present), else Prefill + DecodeVerify;
    // Draft and AuxOverlap tokens do not inflate totals.tokens.
    {
        PhaseProfRecorder rec;
        rec.record_span({0, 10 * kMs, ProfPhase::Prefill, ProfQueue::Main, 128, 0, 0, 0, 0, 0, 0});
        rec.record_span({10 * kMs, 20 * kMs, ProfPhase::DecodeVerify, ProfQueue::Main, 16, 0, 0, 0, 0, 0, 0});
        rec.record_span({20 * kMs, 25 * kMs, ProfPhase::Draft, ProfQueue::Main, 8, 0, 0, 0, 0, 0, 0});
        const PhaseProfReport r_no_keep = rec.finalize();
        CHECK(r_no_keep.totals.tokens == 144);  // 128 + 16

        rec.record_span({25 * kMs, 27 * kMs, ProfPhase::DecodeKeep, ProfQueue::Main, 11, 0, 0, 0, 0, 0, 0});
        const PhaseProfReport r_with_keep = rec.finalize();
        CHECK(r_with_keep.totals.tokens == 139);  // 128 + 11 (accepted, not 16 verify + 11 keep + 8 draft)
        CHECK(r_with_keep.phases[static_cast<size_t>(ProfPhase::DecodeVerify)].tokens == 16);
        CHECK(r_with_keep.phases[static_cast<size_t>(ProfPhase::DecodeKeep)].tokens == 11);
        CHECK(r_with_keep.phases[static_cast<size_t>(ProfPhase::Draft)].tokens == 8);
    }
}

void test_json_format_escaping_and_atomic_write() {
    using namespace strata::poly;
    constexpr int64_t kMs = 1000000LL;

    PhaseProfRecorder rec;
    rec.record_span({0, 50 * kMs, ProfPhase::Prefill, ProfQueue::Main, 32, 40, 2, 1, 1, 50000000ULL, 100000000000ULL});
    rec.record_span({10 * kMs, 30 * kMs, ProfPhase::AuxOverlap, ProfQueue::Aux, 0, 0, 0, 0, 0, 0, 0});
    const PhaseProfReport r = rec.finalize();

    const std::string tricky_dev = "Apple \"M4\" \\ GPU\nLine2\t\x01";
    const std::string json = format_phase_prof_json(
        r, "metal", tricky_dev, "host_wall",
        /*metal_prof_level=*/0, /*cb_split=*/false, /*icb_disabled=*/false,
        /*doorbell_disabled=*/false, /*graphs_disabled=*/false);

    CHECK(json.find("\"schema\": \"polystrata.phase_prof/v1\"") != std::string::npos);
    CHECK(json.find("\"backend\": \"metal\"") != std::string::npos);
    CHECK(json.find("\"device\": \"Apple \\\"M4\\\" \\\\ GPU\\nLine2\\t\\u0001\"") != std::string::npos);
    CHECK(json.find("\"timing_mode\": \"host_wall\"") != std::string::npos);
    CHECK(json.find("\"observer_flags\":") != std::string::npos);
    CHECK(json.find("\"metal_prof_level\": 0") != std::string::npos);
    CHECK(json.find("\"cb_split\": false") != std::string::npos);
    CHECK(json.find("\"totals\":") != std::string::npos);
    CHECK(json.find("\"queues\":") != std::string::npos);
    CHECK(json.find("\"main\":") != std::string::npos);
    CHECK(json.find("\"aux\":") != std::string::npos);
    CHECK(json.find("\"transfer\":") != std::string::npos);
    CHECK(json.find("\"phases\":") != std::string::npos);
    CHECK(json.find("\"prefill\":") != std::string::npos);
    CHECK(json.find("\"decode_verify\":") != std::string::npos);
    CHECK(json.find("\"decode_keep\":") != std::string::npos);
    CHECK(json.find("\"draft\":") != std::string::npos);
    CHECK(json.find("\"kv_transfer\":") != std::string::npos);
    CHECK(json.find("\"aux_overlap\":") != std::string::npos);

    // Atomic file write + overwrite + clean temp cleanup
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "polystrata_phase_prof_test_dir";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    CHECK(!ec);

    const std::filesystem::path dst = tmp_dir / "phase_report.json";
    CHECK(write_phase_prof_json_atomic(dst.string(), "{\"old\": 1}\n"));
    CHECK(write_phase_prof_json_atomic(dst.string(), json));

    std::ifstream in(dst, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    CHECK(ss.str() == json);

    // Verify no stale .tmp.* files remain
    int file_count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
        ++file_count;
        CHECK(entry.path() == dst);
    }
    CHECK(file_count == 1);

    // Invalid directory returns false cleanly without throwing
    CHECK(!write_phase_prof_json_atomic((tmp_dir / "nonexistent_subdir" / "out.json").string(), json));
    CHECK(!write_phase_prof_json_atomic("", json));

    std::filesystem::remove_all(tmp_dir, ec);
}

void test_default_off_and_env_parsing() {
    using namespace strata::poly;

    // Env parser checks
    CHECK(!phase_prof_detail::parse_truthy_env(nullptr));
    CHECK(!phase_prof_detail::parse_truthy_env(""));
    CHECK(!phase_prof_detail::parse_truthy_env("0"));
    CHECK(!phase_prof_detail::parse_truthy_env("false"));
    CHECK(!phase_prof_detail::parse_truthy_env("off"));
    CHECK(phase_prof_detail::parse_truthy_env("1"));
    CHECK(phase_prof_detail::parse_truthy_env(" 1 "));
    CHECK(phase_prof_detail::parse_truthy_env("true"));
    CHECK(phase_prof_detail::parse_truthy_env("TRUE"));
    CHECK(phase_prof_detail::parse_truthy_env("on"));
    CHECK(phase_prof_detail::parse_truthy_env("ON"));

    CHECK(phase_prof_detail::parse_json_path_env(nullptr).empty());
    CHECK(phase_prof_detail::parse_json_path_env("").empty());
    CHECK(phase_prof_detail::parse_json_path_env("0").empty());
    CHECK(phase_prof_detail::parse_json_path_env("   ").empty());
    CHECK(phase_prof_detail::parse_json_path_env(" /tmp/p.json ") == "/tmp/p.json");

    // Zero-alloc default recorder
    {
        PhaseProfRecorder fresh;
        CHECK(!fresh.has_spans());
        CHECK(fresh.recorded_span_count() == 0);
        CHECK(fresh.recorded_span_capacity() == 0);
    }

    // Default-OFF singleton check (assuming test environment does not set STRATA_POLY_PHASE_PROF*)
    if (!phase_prof_enabled()) {
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 16);
            ProfNExpertScope moe(256, 8, 16);
            CHECK(prof_n_expert_hint() == 0);
        }
        CHECK(!phase_prof_recorder().has_spans());
        CHECK(phase_prof_recorder().recorded_span_capacity() == 0);
    }

    // Explicit enable toggle for ProfNExpertScope nesting & PhaseProfScope graph capture/replay
    const bool prev_en = phase_prof_enabled();
    phase_prof_enabled_flag().store(true, std::memory_order_relaxed);
    phase_prof_recorder().reset();
    {
        CHECK(prof_n_expert_hint() == 0);
        {
            ProfNExpertScope outer(256, 8, 8);
            CHECK(prof_n_expert_hint() == 256);
            CHECK(prof_moe_hint().n_used == 8 && prof_moe_hint().n_tok == 8);
            {
                ProfNExpertScope inner(1, 1, 8);
                CHECK(prof_n_expert_hint() == 1);
            }
            CHECK(prof_n_expert_hint() == 256);
        }
        CHECK(prof_n_expert_hint() == 0);

        // Verify graph capture isolates capture-time bytes/flops and replay attributes them cleanly
        int dummy_graph = 0;
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 4);
            {
                PhaseProfGraphCaptureScope cap;
                phase_prof_add_work(12345ULL, 67890ULL);
                cap.finish(&dummy_graph);
            }
            // Capture alone must NOT attribute bytes/flops before launch!
        }
        {
            const PhaseProfReport r1 = phase_prof_recorder().finalize();
            CHECK(r1.totals.bytes == 0ULL);
            CHECK(r1.totals.flops == 0ULL);
        }
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 4);
            phase_prof_replay_graph_work(&dummy_graph);
            phase_prof_replay_graph_work(&dummy_graph);
        }
        {
            const PhaseProfReport r2 = phase_prof_recorder().finalize();
            CHECK(r2.totals.bytes == 2ULL * 12345ULL);
            CHECK(r2.totals.flops == 2ULL * 67890ULL);
        }
        phase_prof_unregister_graph_work(&dummy_graph);

        // ABA safety: finishing a 0-byte/0-flop capture on a recycled handle must clear the stale entry
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 1);
            {
                PhaseProfGraphCaptureScope cap1;
                phase_prof_add_work(9999ULL, 8888ULL);
                cap1.finish(&dummy_graph);
            }
            {
                PhaseProfGraphCaptureScope cap2;
                // No work recorded -> 0 bytes / 0 flops at the same pointer address
                cap2.finish(&dummy_graph);
            }
            uint64_t b = 1, f = 1;
            CHECK(!phase_prof_recorder().lookup_graph_work(&dummy_graph, b, f));
        }

        // Capture failure fallback: finish(nullptr) restores outer tls work before run_direct()
        {
            phase_prof_recorder().reset();
            {
                PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 2);
                {
                    PhaseProfGraphCaptureScope cap;
                    phase_prof_add_work(5555ULL, 6666ULL);  // discarded capture work
                    cap.finish(nullptr);
                    phase_prof_add_work(777ULL, 888ULL);    // fallback run_direct work MUST be kept
                }
            }
            const PhaseProfReport rf = phase_prof_recorder().finalize();
            CHECK(rf.totals.bytes == 777ULL);
            CHECK(rf.totals.flops == 888ULL);
        }
    }
    phase_prof_recorder().reset();
    phase_prof_enabled_flag().store(prev_en, std::memory_order_relaxed);
}

void test_nesting_cancel_and_multi_lifecycle() {
    using namespace strata::poly;

    const bool prev_en = phase_prof_enabled();
    phase_prof_enabled_flag().store(true, std::memory_order_relaxed);
    phase_prof_recorder().reset();

    // 1. Same-thread nesting across ALL queues must be suppressed (zero pseudo 100% hidden)
    {
        {
            PhaseProfScope outer_main(ProfPhase::DecodeVerify, ProfQueue::Main, 4);
            PhaseProfScope inner_aux(ProfPhase::AuxOverlap, ProfQueue::Aux, 4);
            PhaseProfScope inner_xfer(ProfPhase::KvTransfer, ProfQueue::Transfer, 2);
            PhaseProfScope inner_main(ProfPhase::Draft, ProfQueue::Main, 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            PhaseProfScope outer_xfer(ProfPhase::KvTransfer, ProfQueue::Transfer, 0);
            PhaseProfScope inner_xfer(ProfPhase::KvTransfer, ProfQueue::Transfer, 0);
            PhaseProfScope inner_main(ProfPhase::Draft, ProfQueue::Main, 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const PhaseProfReport r = phase_prof_recorder().finalize();
        CHECK(r.totals.spans == 2);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Main)].spans == 1);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Aux)].spans == 0);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Transfer)].spans == 1);
        CHECK(approx(r.totals.hidden_sum_ms, 0.0));
        CHECK(r.totals.tokens == 4);
    }

    // 2. PhaseProfScope::cancel() drops error span and cleanly restores tls depth
    phase_prof_recorder().reset();
    {
        {
            PhaseProfScope bad(ProfPhase::AuxOverlap, ProfQueue::Transfer, 0);
            bad.add_bytes(4096ULL);
            bad.cancel();
        }
        CHECK(!phase_prof_recorder().has_spans());
        {
            PhaseProfScope good(ProfPhase::DecodeVerify, ProfQueue::Main, 3);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const PhaseProfReport r = phase_prof_recorder().finalize();
        CHECK(r.totals.spans == 1);
        CHECK(r.totals.tokens == 3);
    }

    // 3. Real concurrent worker thread Aux/Transfer overlaps with Main thread
    phase_prof_recorder().reset();
    {
        std::atomic<bool> main_started{false};
        std::atomic<bool> worker_done{false};
        std::thread worker([&] {
            while (!main_started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            PhaseProfScope bg(ProfPhase::AuxOverlap, ProfQueue::Transfer, 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            worker_done.store(true, std::memory_order_release);
        });
        {
            PhaseProfScope fg(ProfPhase::DecodeVerify, ProfQueue::Main, 8);
            main_started.store(true, std::memory_order_release);
            while (!worker_done.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        worker.join();
        const PhaseProfReport r = phase_prof_recorder().finalize();
        CHECK(r.totals.spans == 2);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Main)].spans == 1);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Transfer)].spans == 1);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Transfer)].hidden_ms > 0.0);
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Transfer)].overlap_pct > 50.0);
        CHECK(r.totals.wall_union_ms <= r.totals.raw_sum_ms);
    }

    // 4. Multi-lifecycle finalize_and_reset() isolates consecutive Engine lifecycles
    //    while preserving live graph_work_ entries until explicitly unregistered
    phase_prof_recorder().reset();
    {
        int live_graph = 0;
        phase_prof_recorder().register_graph_work(&live_graph, 4096ULL, 8192ULL);

        {
            PhaseProfScope s1(ProfPhase::Prefill, ProfQueue::Main, 64);
            phase_prof_replay_graph_work(&live_graph);
        }
        PhaseProfReport r1{};
        CHECK(phase_prof_recorder().finalize_and_reset(r1));
        CHECK(r1.totals.spans == 1);
        CHECK(r1.totals.tokens == 64);
        CHECK(r1.totals.bytes == 4096ULL);

        // Immediately calling again with no new spans returns false
        PhaseProfReport r_empty{};
        CHECK(!phase_prof_recorder().finalize_and_reset(r_empty));

        // Second lifecycle starts fresh and still sees preserved live_graph
        {
            PhaseProfScope s2(ProfPhase::DecodeVerify, ProfQueue::Main, 5);
            phase_prof_replay_graph_work(&live_graph);
        }
        PhaseProfReport r2{};
        CHECK(phase_prof_recorder().finalize_and_reset(r2));
        CHECK(r2.totals.spans == 1);
        CHECK(r2.totals.tokens == 5);
        CHECK(r2.totals.bytes == 4096ULL);

        phase_prof_unregister_graph_work(&live_graph);
    }

    phase_prof_recorder().reset();
    phase_prof_enabled_flag().store(prev_en, std::memory_order_relaxed);
}

void test_async_prefill_frontier_and_enqueue_rate_guard() {
    using namespace strata::poly;
    constexpr int64_t kMs = 1000000LL;

    // 1. Deterministic async Prefill GPU-completion frontier clamp vs following Main KvTransfer sync
    {
        PhaseProfRecorder rec;
        void* slot_arg = nullptr;
        const int32_t slot = rec.allocate_async_end_slot(&slot_arg);
        auto* async_slot = static_cast<PhaseProfRecorder::AsyncEndSlot*>(slot_arg);
        // Simulate GPU completing Prefill at 1400ms (while CPU encode returned at 50ms)
        async_slot->stamped_ns.store(1400 * kMs, std::memory_order_release);
        async_slot->pending_counter->fetch_sub(1, std::memory_order_release);

        PhaseSpan prefill{};
        prefill.start_ns = 0;
        prefill.end_ns = 50 * kMs;
        prefill.phase = ProfPhase::Prefill;
        prefill.queue = ProfQueue::Main;
        prefill.tokens = 4095;
        prefill.dispatches = 1500;
        prefill.host_syncs = 0;
        prefill.bytes = 280000000000ULL;   // 280 GB -> 200 GB/s over 1.4s
        prefill.flops = 28000000000000ULL; // 28 TF -> 20 TFLOP/s over 1.4s
        prefill.async_end_slot = slot;
        prefill.gpu_timed = true;
        rec.record_span(prefill);

        PhaseSpan save_st{};
        save_st.start_ns = 51 * kMs;
        save_st.end_ns = 1401 * kMs;  // waited 1349ms for Prefill + 1ms actual save_state
        save_st.phase = ProfPhase::KvTransfer;
        save_st.queue = ProfQueue::Main;
        save_st.tokens = 0;
        save_st.dispatches = 0;
        save_st.host_syncs = 1;
        rec.record_span(save_st);

        const PhaseProfReport r = rec.finalize();
        const auto& ph_pre = r.phases[static_cast<size_t>(ProfPhase::Prefill)];
        const auto& ph_kv = r.phases[static_cast<size_t>(ProfPhase::KvTransfer)];
        CHECK(approx(ph_pre.raw_ms, 1400.0));
        CHECK(approx(ph_pre.gbps, 200.0, 1e-3));
        CHECK(approx(ph_pre.tflops, 20.0, 1e-3));
        CHECK(approx(ph_pre.tok_per_s, 4095.0 / 1.4, 1e-2));
        CHECK(approx(ph_kv.raw_ms, 1.0));
        CHECK(approx(r.totals.wall_union_ms, 1401.0));
        CHECK(r.queues[static_cast<size_t>(ProfQueue::Transfer)].spans == 0);
    }

    // 2. Async DecodeKeep (host_syncs=0, dispatches>0, gpu_timed=false) suppresses fake GB/s / tok/s
    //    even when mixed with a 0-dispatch trivial keep span, while synced / gpu_timed buckets compute rates.
    {
        PhaseProfRecorder rec;
        PhaseSpan keep_async{};
        keep_async.start_ns = 0;
        keep_async.end_ns = 1 * kMs;
        keep_async.phase = ProfPhase::DecodeKeep;
        keep_async.queue = ProfQueue::Main;
        keep_async.tokens = 128;
        keep_async.dispatches = 72;
        keep_async.host_syncs = 0;
        keep_async.bytes = 4500000000ULL;
        keep_async.flops = 1000000000000ULL;
        keep_async.gpu_timed = false;
        rec.record_span(keep_async);

        // Mix in a trivial 0-dispatch keep span — must NOT unlock fake rates for the 72 async dispatches!
        PhaseSpan keep_noop{};
        keep_noop.start_ns = 2 * kMs;
        keep_noop.end_ns = 3 * kMs;
        keep_noop.phase = ProfPhase::DecodeKeep;
        keep_noop.queue = ProfQueue::Main;
        keep_noop.tokens = 0;
        keep_noop.dispatches = 0;
        keep_noop.host_syncs = 0;
        rec.record_span(keep_noop);

        PhaseSpan dec_synced{};
        dec_synced.start_ns = 10 * kMs;
        dec_synced.end_ns = 20 * kMs;
        dec_synced.phase = ProfPhase::DecodeVerify;
        dec_synced.queue = ProfQueue::Main;
        dec_synced.tokens = 4;
        dec_synced.dispatches = 120;
        dec_synced.host_syncs = 1;
        dec_synced.bytes = 2000000000ULL;    // 2 GB / 10ms = 200 GB/s
        dec_synced.flops = 100000000000ULL;  // 0.1 TF / 10ms = 10 TFLOP/s
        rec.record_span(dec_synced);

        const PhaseProfReport r = rec.finalize();
        const auto& ph_keep = r.phases[static_cast<size_t>(ProfPhase::DecodeKeep)];
        const auto& ph_ver = r.phases[static_cast<size_t>(ProfPhase::DecodeVerify)];
        CHECK(ph_keep.spans == 2);
        CHECK(ph_keep.tokens == 128);
        CHECK(ph_keep.dispatches == 72);
        CHECK(ph_keep.bytes == 4500000000ULL);
        CHECK(approx(ph_keep.raw_ms, 2.0));
        CHECK(approx(ph_keep.gbps, 0.0));
        CHECK(approx(ph_keep.tflops, 0.0));
        CHECK(approx(ph_keep.tok_per_s, 0.0));

        CHECK(approx(ph_ver.gbps, 200.0, 1e-3));
        CHECK(approx(ph_ver.tflops, 10.0, 1e-3));
        CHECK(approx(ph_ver.tok_per_s, 400.0, 1e-3));
    }

    // 3. Fallback when async callback fails to enqueue OR never fires before finalize()
    {
        const bool prev_en = phase_prof_enabled();
        const auto prev_hook = phase_prof_async_end_fn().load(std::memory_order_acquire);
        phase_prof_enabled_flag().store(true, std::memory_order_relaxed);
        phase_prof_recorder().reset();

        // 3a. Hook returns false -> falls back cleanly to host_wall
        phase_prof_register_async_end_hook(+[](void*, void (*)(void*), void*) noexcept -> bool { return false; });
        int dummy_stream = 1;
        {
            PhaseProfScope sc(ProfPhase::Prefill, ProfQueue::Main, 64);
            phase_prof_add_work(1000000ULL, 2000000ULL);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            sc.defer_end_on_stream(&dummy_stream);
        }
        {
            const PhaseProfReport r = phase_prof_recorder().finalize();
            CHECK(r.totals.spans == 1);
            CHECK(r.phases[static_cast<size_t>(ProfPhase::Prefill)].raw_ms > 0.0);
        }

        // 3b. Hook accepts callback but never invokes it before finalize() -> clean fallback, no crash/hang
        phase_prof_recorder().reset();
        static void (*g_saved_cb)(void*) = nullptr;
        static void* g_saved_arg = nullptr;
        g_saved_cb = nullptr;
        g_saved_arg = nullptr;
        phase_prof_register_async_end_hook(+[](void*, void (*cb)(void*), void* arg) noexcept -> bool {
            g_saved_cb = cb;
            g_saved_arg = arg;
            return true;
        });
        {
            PhaseProfScope sc(ProfPhase::Prefill, ProfQueue::Main, 32);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            sc.defer_end_on_stream(&dummy_stream);
        }
        {
            const PhaseProfReport r = phase_prof_recorder().finalize();
            CHECK(r.totals.spans == 1);
            CHECK(r.phases[static_cast<size_t>(ProfPhase::Prefill)].raw_ms >= 1.0);
        }
        // Fire callback late (simulating late Metal completion handler) and confirm safe release
        if (g_saved_cb) g_saved_cb(g_saved_arg);

        // 3c. Live async callback firing on a background thread extends Prefill and clamps following KvTransfer
        phase_prof_recorder().reset();
        static std::thread g_cb_thread;
        phase_prof_register_async_end_hook(+[](void*, void (*cb)(void*), void* arg) noexcept -> bool {
            g_cb_thread = std::thread([cb, arg] {
                const auto min_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
                while (std::chrono::steady_clock::now() < min_end) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                cb(arg);
            });
            return true;
        });
        {
            PhaseProfScope pre(ProfPhase::Prefill, ProfQueue::Main, 100);
            phase_prof_add_work(100000000ULL, 200000000ULL);
            pre.defer_end_on_stream(&dummy_stream);
        }
        {
            PhaseProfScope kv(ProfPhase::KvTransfer, ProfQueue::Main, 0);
            if (g_cb_thread.joinable()) g_cb_thread.join();
            // Busy-yield instead of sleep_for so Windows' default 15.625ms timer tick cannot
            // quantize this short tail work above the async Prefill duration.
            const auto kv_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(4);
            while (std::chrono::steady_clock::now() < kv_end) {
                std::this_thread::yield();
            }
        }
        {
            const PhaseProfReport r = phase_prof_recorder().finalize();
            const auto& ph_pre = r.phases[static_cast<size_t>(ProfPhase::Prefill)];
            const auto& ph_kv = r.phases[static_cast<size_t>(ProfPhase::KvTransfer)];
            CHECK(ph_pre.raw_ms >= 10.0);
            CHECK(ph_pre.gbps > 0.0);
            CHECK(ph_kv.raw_ms >= 1.5 && ph_kv.raw_ms < ph_pre.raw_ms);
        }

        phase_prof_register_async_end_hook(prev_hook);
        phase_prof_recorder().reset();
        phase_prof_enabled_flag().store(prev_en, std::memory_order_relaxed);
    }
}

void test_gpu_event_hooks_and_cross_stream_overlap() {
    using namespace strata::poly;
    constexpr int64_t kMs = 1000000LL;

    struct MockSlot {
        void* stream = nullptr;
        int64_t start_ns = 0;
        int64_t end_ns = 0;
        bool ended = false;
        bool cancelled = false;
        bool resolve_ok = true;
    };

    static std::vector<MockSlot> g_slots;
    static int g_next_handle = 0;
    static int g_max_handles = 1000;
    static bool g_capturing = false;
    static int g_cancel_calls = 0;
    static int g_reset_calls = 0;
    static int g_main_stream = 1;
    static int g_xfer_stream = 2;

    auto reset_mock = [] {
        g_slots.clear();
        g_next_handle = 0;
        g_max_handles = 1000;
        g_capturing = false;
        g_cancel_calls = 0;
        g_reset_calls = 0;
    };

    PhaseGpuEventHooks mock_hooks{};
    mock_hooks.timing_mode = "cuda_event";
    mock_hooks.begin_fn = +[](void* stream) noexcept -> int32_t {
        if (!stream || g_capturing || g_next_handle >= g_max_handles) return -1;
        const int32_t h = static_cast<int32_t>(g_next_handle++);
        if (static_cast<size_t>(h) >= g_slots.size()) g_slots.resize(static_cast<size_t>(h) + 1);
        g_slots[static_cast<size_t>(h)] = {stream, 0, 0, false, false, true};
        return h;
    };
    mock_hooks.end_fn = +[](void* stream, int32_t handle) noexcept {
        if (handle < 0 || static_cast<size_t>(handle) >= g_slots.size()) return;
        MockSlot& s = g_slots[static_cast<size_t>(handle)];
        if (!stream) {
            s.cancelled = true;
            ++g_cancel_calls;
            return;
        }
        s.ended = true;
    };
    mock_hooks.resolve_fn = +[](int32_t handle, int64_t& start_ns, int64_t& end_ns, bool /*sync*/) noexcept -> bool {
        if (handle < 0 || static_cast<size_t>(handle) >= g_slots.size()) return false;
        const MockSlot& s = g_slots[static_cast<size_t>(handle)];
        if (!s.ended || s.cancelled || !s.resolve_ok) return false;
        start_ns = s.start_ns;
        end_ns = s.end_ns;
        return true;
    };
    mock_hooks.reset_fn = +[]() noexcept { ++g_reset_calls; };

    const bool prev_en = phase_prof_enabled();
    const PhaseGpuEventHooks prev_hooks = phase_prof_get_gpu_event_hooks();
    phase_prof_enabled_flag().store(true, std::memory_order_relaxed);
    phase_prof_register_gpu_event_hooks(mock_hooks);
    phase_prof_recorder().reset();
    reset_mock();

    CHECK(std::string(phase_prof_gpu_timing_mode()) == "cuda_event");

    // 1. Cross-stream GPU overlap: Main [100ms, 150ms] + Transfer [120ms, 180ms]
    //    -> Transfer raw_ms=60, hidden_ms=30, exposed_ms=30, overlap_pct=50.0%
    {
        {
            PhaseProfScope main_sc(ProfPhase::DecodeVerify, ProfQueue::Main, 4, true, 0, 0, &g_main_stream);
            phase_prof_add_work(1000000000ULL, 500000000000ULL);
        }
        {
            PhaseProfScope xfer_sc(ProfPhase::AuxOverlap, ProfQueue::Transfer, 0, true, 250000000ULL, 0, &g_xfer_stream);
        }
        CHECK(g_next_handle == 2);
        g_slots[0].start_ns = 100 * kMs;
        g_slots[0].end_ns = 150 * kMs;
        g_slots[1].start_ns = 120 * kMs;
        g_slots[1].end_ns = 180 * kMs;

        PhaseProfReport r{};
        CHECK(phase_prof_recorder().finalize_and_reset(r));
        CHECK(g_reset_calls == 1);
        CHECK(r.gpu_timed_spans == 2);
        CHECK(r.host_wall_spans == 0);
        CHECK(r.totals.gpu_timed_spans == 2);
        CHECK(r.totals.host_wall_spans == 0);
        const auto& qm = r.queues[static_cast<size_t>(ProfQueue::Main)];
        const auto& qt = r.queues[static_cast<size_t>(ProfQueue::Transfer)];
        CHECK(approx(qm.raw_ms, 50.0));
        CHECK(approx(qm.gbps, 20.0, 1e-3));   // 1e9 B / 0.05s = 20 GB/s
        CHECK(approx(qm.tflops, 10.0, 1e-3)); // 5e11 F / 0.05s = 10 TFLOP/s
        CHECK(approx(qt.raw_ms, 60.0));
        CHECK(approx(qt.hidden_ms, 30.0));
        CHECK(approx(qt.exposed_ms, 30.0));
        CHECK(approx(qt.overlap_pct, 50.0));
        CHECK(approx(r.totals.wall_union_ms, 80.0));
        CHECK(approx(r.totals.raw_sum_ms, 110.0));

        const std::string mode =
            (r.gpu_timed_spans == 0) ? "host_wall"
                                     : (r.host_wall_spans == 0 ? phase_prof_gpu_timing_mode() : "mixed");
        CHECK(mode == "cuda_event");
        const std::string json = format_phase_prof_json(
            r, "cuda", "NVIDIA RTX 4090", mode,
            /*metal_prof_level=*/0, /*cb_split=*/false, /*icb_disabled=*/false,
            /*doorbell_disabled=*/false, /*graphs_disabled=*/false);
        CHECK(json.find("\"schema\": \"polystrata.phase_prof/v1\"") != std::string::npos);
        CHECK(json.find("\"timing_mode\": \"cuda_event\"") != std::string::npos);
        CHECK(json.find("\"gpu_timed_spans\": 2") != std::string::npos);
        CHECK(json.find("\"host_wall_spans\": 0") != std::string::npos);
        CHECK(json.find("\"graphs_disabled\": false") != std::string::npos);
    }

    // 2. Capture-guard / -1 handle fallback + ring exhaustion fallback keep host_wall spans intact
    reset_mock();
    {
        g_capturing = true;
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 2, true, 0, 0, &g_main_stream);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(g_next_handle == 0);
        g_capturing = false;

        g_max_handles = 1;
        {
            PhaseProfScope s1(ProfPhase::Prefill, ProfQueue::Main, 8, true, 0, 0, &g_main_stream);
        }
        {
            PhaseProfScope s2(ProfPhase::DecodeKeep, ProfQueue::Main, 4, true, 0, 0, &g_main_stream);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(g_next_handle == 1);
        // Anchor-relative GPU timestamp is tiny (100ms) while host_wall spans are huge steady_clock values.
        // Clock-domain isolation ensures s1's GPU duration (20ms) is NOT clobbered to 0 by sc's frontier!
        g_slots[0].start_ns = 100 * kMs;
        g_slots[0].end_ns = 120 * kMs;

        PhaseProfReport r{};
        CHECK(phase_prof_recorder().finalize_and_reset(r));
        CHECK(r.totals.spans == 3);
        CHECK(r.gpu_timed_spans == 1);
        CHECK(r.host_wall_spans == 2);
        CHECK(approx(r.phases[static_cast<size_t>(ProfPhase::Prefill)].raw_ms, 20.0));
        CHECK(r.phases[static_cast<size_t>(ProfPhase::DecodeVerify)].raw_ms >= 1.0);
        CHECK(r.phases[static_cast<size_t>(ProfPhase::DecodeKeep)].raw_ms >= 1.0);
    }

    // 2b. Mixed-domain bucket rate suppression + JSON/summary observability fields
    reset_mock();
    {
        {
            // GPU-timed DecodeVerify span with work
            PhaseProfScope s_gpu(ProfPhase::DecodeVerify, ProfQueue::Main, 4, true, 1000000000ULL, 500000000000ULL,
                                 &g_main_stream);
        }
        g_capturing = true;
        {
            // Fallback host_wall DecodeVerify span (mixes clock domains inside DecodeVerify bucket!)
            PhaseProfScope s_host(ProfPhase::DecodeVerify, ProfQueue::Main, 4, true, 500000000ULL, 250000000000ULL,
                                  &g_main_stream);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        g_capturing = false;
        {
            // Pure GPU-timed Prefill span in the same report keeps valid throughput rates
            PhaseProfScope s_pre(ProfPhase::Prefill, ProfQueue::Main, 100, true, 2000000000ULL, 1000000000000ULL,
                                 &g_main_stream);
        }
        CHECK(g_next_handle == 2);
        g_slots[0].start_ns = 100 * kMs;
        g_slots[0].end_ns = 150 * kMs;
        g_slots[1].start_ns = 200 * kMs;
        g_slots[1].end_ns = 250 * kMs;

        PhaseProfReport r{};
        CHECK(phase_prof_recorder().finalize_and_reset(r));
        CHECK(r.gpu_timed_spans == 2);
        CHECK(r.host_wall_spans == 1);
        CHECK(r.totals.gpu_timed_spans == 2);
        CHECK(r.totals.host_wall_spans == 1);

        const auto& ph_ver = r.phases[static_cast<size_t>(ProfPhase::DecodeVerify)];
        const auto& ph_pre = r.phases[static_cast<size_t>(ProfPhase::Prefill)];
        CHECK(approx(ph_ver.gbps, 0.0));
        CHECK(approx(ph_ver.tflops, 0.0));
        CHECK(approx(ph_ver.tok_per_s, 0.0));
        CHECK(approx(ph_pre.gbps, 40.0, 1e-3));   // 2e9 B / 0.05s
        CHECK(approx(ph_pre.tflops, 20.0, 1e-3)); // 1e12 F / 0.05s
        CHECK(approx(ph_pre.tok_per_s, 2000.0, 1e-2));

        const std::string mode =
            (r.gpu_timed_spans == 0) ? "host_wall"
                                     : (r.host_wall_spans == 0 ? phase_prof_gpu_timing_mode() : "mixed");
        CHECK(mode == "mixed");
        const std::string json = format_phase_prof_json(r, "cuda", "RTX", mode, 0, false, false, false, false);
        CHECK(json.find("\"timing_mode\": \"mixed\"") != std::string::npos);
        CHECK(json.find("\"gpu_timed_spans\": 2") != std::string::npos);
        CHECK(json.find("\"host_wall_spans\": 1") != std::string::npos);
        const std::string summary = format_phase_prof_summary(r, "cuda", "RTX", mode, 0, false, false, false, false);
        CHECK(summary.find("gpu_ev=2 host_wall=1") != std::string::npos);
    }

    // 2c. Generation/epoch handle ABA protection across reset_events() and in-flight end_event()
    {
        struct GenSlot {
            uint32_t gen = 0;
            uint32_t last_gen = 0;
            bool in_use = false;
            bool ended = false;
            bool abandoned = false;
            int end_calls = 0;
        };
        constexpr uint32_t kIdxBits = 16u;
        constexpr uint32_t kIdxMask = (1u << kIdxBits) - 1u;
        constexpr uint32_t kGenMask = 0x7FFFu;
        auto next_gen = [](uint32_t g) noexcept {
            const uint32_t ng = (g + 1u) & kGenMask;
            return (ng == 0u) ? 1u : ng;
        };
        auto encode = [](uint32_t gen, size_t idx) noexcept {
            return static_cast<int32_t>(((gen & kGenMask) << kIdxBits) | (static_cast<uint32_t>(idx) & kIdxMask));
        };
        auto decode = [](int32_t h, uint32_t& out_gen, size_t& out_idx) noexcept {
            if (h < 0) return false;
            const uint32_t u = static_cast<uint32_t>(h);
            const uint32_t g = (u >> kIdxBits) & kGenMask;
            if (g == 0u) return false;
            out_gen = g;
            out_idx = static_cast<size_t>(u & kIdxMask);
            return true;
        };

        std::vector<GenSlot> pool(1);
        uint32_t epoch = 1u;
        auto begin_gen = [&]() -> int32_t {
            GenSlot& s = pool[0];
            uint32_t g = next_gen(s.last_gen);
            if (g == epoch) g = next_gen(g);
            s.last_gen = g;
            s.gen = g;
            s.in_use = true;
            s.ended = false;
            s.abandoned = false;
            s.end_calls = 0;
            return encode(g, 0);
        };
        auto end_gen = [&](int32_t h) {
            uint32_t hg = 0;
            size_t idx = 0;
            if (!decode(h, hg, idx) || idx >= pool.size()) return;
            GenSlot& s = pool[idx];
            if (s.gen != hg || !s.in_use || s.abandoned || s.ended) return;
            s.ended = true;
            ++s.end_calls;
        };
        auto reset_gen = [&]() {
            epoch = next_gen(epoch);
            for (auto& s : pool) {
                s.abandoned = (s.in_use && !s.ended);
                s.gen = 0u;
                s.in_use = false;
                s.ended = false;
            }
        };

        // Old handle created, abandoned by reset, new handle reuses idx 0; stale end MUST be a no-op!
        const int32_t h_old = begin_gen();
        CHECK(h_old > 0);
        reset_gen();
        CHECK(pool[0].abandoned);
        end_gen(h_old);  // while idle after reset
        CHECK(pool[0].end_calls == 0);
        const int32_t h_new = begin_gen();
        CHECK(h_new > 0 && h_new != h_old);
        end_gen(h_old);  // after slot 0 reused with new generation
        CHECK(!pool[0].ended && pool[0].end_calls == 0);
        end_gen(h_new);
        CHECK(pool[0].ended && pool[0].end_calls == 1);
        // Invalid handles rejected
        uint32_t tmp_g = 0;
        size_t tmp_i = 0;
        CHECK(!decode(-1, tmp_g, tmp_i));
        CHECK(!decode(0, tmp_g, tmp_i));
    }

    // 3. Failed resolve_fn falls back cleanly to host_wall (gpu_timed=false, gpu_timed_spans=0)
    reset_mock();
    {
        {
            PhaseProfScope sc(ProfPhase::DecodeVerify, ProfQueue::Main, 1, true, 0, 0, &g_main_stream);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(g_next_handle == 1);
        g_slots[0].resolve_ok = false;

        PhaseProfReport r{};
        CHECK(phase_prof_recorder().finalize_and_reset(r));
        CHECK(r.totals.spans == 1);
        CHECK(r.gpu_timed_spans == 0);
        CHECK(r.phases[static_cast<size_t>(ProfPhase::DecodeVerify)].raw_ms >= 1.0);
        const std::string mode = (r.gpu_timed_spans > 0) ? phase_prof_gpu_timing_mode() : "host_wall";
        CHECK(mode == "host_wall");
    }

    // 4. cancel() invokes end_fn(nullptr, handle) and records zero spans
    reset_mock();
    {
        {
            PhaseProfScope bad(ProfPhase::AuxOverlap, ProfQueue::Transfer, 0, true, 0, 0, &g_xfer_stream);
            bad.cancel();
        }
        CHECK(g_next_handle == 1);
        CHECK(g_cancel_calls == 1);
        CHECK(g_slots[0].cancelled);
        CHECK(!g_slots[0].ended);
        CHECK(!phase_prof_recorder().has_spans());
    }

    phase_prof_register_gpu_event_hooks(prev_hooks);
    phase_prof_recorder().reset();
    phase_prof_enabled_flag().store(prev_en, std::memory_order_relaxed);
    CHECK(std::string(phase_prof_gpu_timing_mode()) == (prev_hooks.timing_mode && *prev_hooks.timing_mode ? prev_hooks.timing_mode : "host_wall"));
}

}  // namespace

int main() {
    test_expected_unique_experts();
    test_exact_unique_ptrs();
    test_interval_union_and_overlap();
    test_overflow_cap_and_multithread();
    test_json_format_escaping_and_atomic_write();
    test_default_off_and_env_parsing();
    test_nesting_cancel_and_multi_lifecycle();
    test_async_prefill_frontier_and_enqueue_rate_guard();
    test_gpu_event_hooks_and_cross_stream_overlap();
    if (g_failures > 0) {
        std::fprintf(stderr, "poly_phase_prof_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_phase_prof_test: ALL PASS\n");
    return 0;
}
