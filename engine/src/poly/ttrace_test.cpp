// src/poly/ttrace_test.cpp - Standalone unit tests for TTRACE v2 pure helpers (ttrace.hpp).
#include "ttrace.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

void test_parse_slow_step_ms() {
    using strata::poly::parse_trace_slow_step_ms;
    check(parse_trace_slow_step_ms(nullptr) == 0.0, "slow_step: null -> 0");
    check(parse_trace_slow_step_ms("") == 0.0, "slow_step: empty -> 0");
    check(parse_trace_slow_step_ms("   \t\n ") == 0.0, "slow_step: whitespace -> 0");
    check(parse_trace_slow_step_ms("0") == 0.0, "slow_step: 0 -> 0");
    check(parse_trace_slow_step_ms("0.0") == 0.0, "slow_step: 0.0 -> 0");
    check(parse_trace_slow_step_ms("-5") == 0.0, "slow_step: -5 -> 0");
    check(parse_trace_slow_step_ms("-0.1") == 0.0, "slow_step: -0.1 -> 0");
    check(parse_trace_slow_step_ms("nan") == 0.0, "slow_step: nan -> 0");
    check(parse_trace_slow_step_ms("NaN") == 0.0, "slow_step: NaN -> 0");
    check(parse_trace_slow_step_ms("inf") == 0.0, "slow_step: inf -> 0");
    check(parse_trace_slow_step_ms("+inf") == 0.0, "slow_step: +inf -> 0");
    check(parse_trace_slow_step_ms("-inf") == 0.0, "slow_step: -inf -> 0");
    check(parse_trace_slow_step_ms("50abc") == 0.0, "slow_step: trailing junk -> 0");
    check(parse_trace_slow_step_ms("50 ms") == 0.0, "slow_step: trailing word -> 0");
    check(parse_trace_slow_step_ms("0x10") == 0.0, "slow_step: hex -> 0");
    check(approx_eq(parse_trace_slow_step_ms("50"), 50.0), "slow_step: 50 -> 50.0");
    check(approx_eq(parse_trace_slow_step_ms(" 12.5 "), 12.5), "slow_step: trimmed 12.5 -> 12.5");
    check(approx_eq(parse_trace_slow_step_ms(".5"), 0.5), "slow_step: .5 -> 0.5");
    check(approx_eq(parse_trace_slow_step_ms("1e2"), 100.0), "slow_step: 1e2 -> 100.0");
}

void test_json_escape() {
    using strata::poly::json_escape;
    check(json_escape("plain_123") == "plain_123", "json_escape: plain ascii");
    check(json_escape("a\"b\\c") == "a\\\"b\\\\c", "json_escape: quotes and backslash");
    check(json_escape("x\by\fz\nw\rv\t") == "x\\by\\fz\\nw\\rv\\t", "json_escape: standard escapes");
    std::string ctrl;
    ctrl.push_back('\x00');
    ctrl.push_back('\x01');
    ctrl.push_back('\x1f');
    check(json_escape(ctrl) == "\\u0000\\u0001\\u001f", "json_escape: control chars < 0x20");
}

void test_req_id_validation() {
    using strata::poly::is_valid_ttrace_req_id;
    using strata::poly::sanitize_ttrace_req_id;
    check(is_valid_ttrace_req_id("req-1"), "req_id: simple valid");
    check(is_valid_ttrace_req_id("chatcmpl_A.B:09-z"), "req_id: all allowed punctuation");
    const std::string max64(64, 'a');
    const std::string over65(65, 'a');
    check(is_valid_ttrace_req_id(max64), "req_id: 64 chars allowed");
    check(!is_valid_ttrace_req_id(over65), "req_id: 65 chars rejected");
    check(!is_valid_ttrace_req_id(""), "req_id: empty rejected");
    check(!is_valid_ttrace_req_id("req 1"), "req_id: space rejected");
    check(!is_valid_ttrace_req_id("req\"1"), "req_id: quote rejected");
    check(!is_valid_ttrace_req_id("req\n1"), "req_id: newline rejected");
    check(!is_valid_ttrace_req_id("a=1"), "req_id: equals rejected");
    check(!is_valid_ttrace_req_id("a/b"), "req_id: slash rejected");
    check(sanitize_ttrace_req_id("ok:1-2_3.4") == "ok:1-2_3.4", "sanitize_req_id: valid passthrough");
    check(sanitize_ttrace_req_id("bad\"inject") == "", "sanitize_req_id: hostile rejected");
}

void test_decode_window() {
    using strata::poly::TtraceDecodeWindow;
    using strata::poly::TtraceStepSample;

    TtraceDecodeWindow win;
    check(win.step_ms.capacity() == 0, "decode_window: zero allocation before first observe()");
    check(win.steps == 0 && win.step_ms_max() == 0.0 && win.step_ms_p95() == 0.0, "decode_window: empty defaults");

    // 1 sample
    TtraceStepSample s1{};
    s1.total_ms = 12.0;
    s1.exec_ms = 10.0;
    s1.draft_ms = 2.0;
    s1.verify_ms = 6.0;
    s1.commit_ms = 1.5;
    check(approx_eq(s1.host_gap_ms(), 2.5), "step_sample: host_gap_ms = total - (draft+verify+commit)");
    win.observe(s1);
    check(win.steps == 1 && approx_eq(win.step_ms_max(), 12.0) && approx_eq(win.step_ms_p95(), 12.0), "decode_window: 1 sample");

    // Non-negative clamping on over-accounted phase sums
    TtraceStepSample s_clamp{};
    s_clamp.total_ms = 5.0;
    s_clamp.draft_ms = 3.0;
    s_clamp.verify_ms = 3.0;
    s_clamp.commit_ms = 1.0;
    check(approx_eq(s_clamp.host_gap_ms(), 0.0), "step_sample: host_gap_ms clamped >= 0");

    // 2 samples
    win.observe(s_clamp);
    check(win.steps == 2 && approx_eq(win.step_ms_max(), 12.0) && approx_eq(win.step_ms_p95(), 12.0),
          "decode_window: 2 samples nearest-rank p95");
    check(approx_eq(win.window_host_gap_ms(10.0), 0.0), "decode_window: window_host_gap_ms clamped >= 0");
    check(approx_eq(win.window_host_gap_ms(30.0), 30.0 - (5.0 + 9.0 + 2.5)),
          "decode_window: window_host_gap_ms positive");

    // 20 samples inserted in reverse order: values 1..20 -> ceil(0.95*20)=19 -> idx 18 -> 19.0
    win.reset();
    check(win.steps == 0 && win.step_ms.empty() && win.req_ids.empty() && approx_eq(win.draft_ms, 0.0) &&
              approx_eq(win.verify_ms, 0.0) && approx_eq(win.commit_ms, 0.0),
          "decode_window: reset clears cleanly");
    for (int i = 20; i >= 1; --i) {
        TtraceStepSample si{};
        si.total_ms = static_cast<double>(i);
        win.observe(si);
    }
    check(win.steps == 20 && approx_eq(win.step_ms_max(), 20.0) && approx_eq(win.step_ms_p95(), 19.0),
          "decode_window: 20 samples p95=19, max=20");

    // 100 samples: values 1..100 -> ceil(0.95*100)=95 -> idx 94 -> 95.0
    win.reset();
    for (int i = 1; i <= 100; ++i) {
        TtraceStepSample si{};
        si.total_ms = static_cast<double>((i * 37) % 100 + 1);   // permutation of 1..100
        win.observe(si);
    }
    check(win.steps == 100 && approx_eq(win.step_ms_max(), 100.0) && approx_eq(win.step_ms_p95(), 95.0),
          "decode_window: 100 samples permutation p95=95, max=100");

    // req_ids dedup + empty ignored + cap at 64
    win.add_req_id("");
    win.add_req_id("r1");
    win.add_req_id("r1");
    win.add_req_id("r2");
    check(win.req_ids.size() == 2 && win.req_ids[0] == "r1" && win.req_ids[1] == "r2",
          "decode_window: req_ids dedup and empty ignored");
    for (int i = 0; i < 80; ++i) win.add_req_id("cap-" + std::to_string(i));
    check(win.req_ids.size() == TtraceDecodeWindow::kMaxReqIds, "decode_window: req_ids capped at 64");
    win.reset();
    check(win.req_ids.empty() && win.step_ms.empty(), "decode_window: reset drops req_ids and samples");
}

void test_format_dispatch_summary_and_req_id_fields() {
    using strata::poly::DispatchPathState;
    using strata::poly::DispatchSummary;
    using strata::poly::format_dispatch_summary_json;
    using strata::poly::format_req_id_fields;

    DispatchSummary ds{};
    ds.backend = "metal";
    ds.device = "Apple \"M4\"\nGPU\\0";
    ds.all_cached = false;
    ds.cached_experts = 128;
    ds.total_experts = 256;
    ds.batch_slots = 4;
    ds.autotune_enabled = true;
    ds.autotune_tier = "apple9-m4-16g";
    ds.gpu_cores = 10;
    ds.gpu_gen = 16;
    ds.paths.push_back({"graphs", true, "ok", "", false});
    ds.paths.push_back({"doorbell", false, "cache_floor_not_met", "min=\"0.25\"", true});
    ds.paths.push_back({"planar_repack", false, "disabled_by_env", "", false});

    const std::string j = format_dispatch_summary_json(ds, 1700000001234LL);
    check(j.find('\n') == std::string::npos, "dispatch_summary: single-line JSON");
    check(j.find("\"kind\":\"dispatch_summary\"") != std::string::npos, "dispatch_summary: kind");
    check(j.find("\"ts_ms\":1700000001234") != std::string::npos, "dispatch_summary: ts_ms");
    check(j.find("\"device\":\"Apple \\\"M4\\\"\\nGPU\\\\0\"") != std::string::npos,
          "dispatch_summary: hostile device escaped");
    check(j.find("\"autotune\":{\"enabled\":true,\"tier\":\"apple9-m4-16g\",\"gpu_cores\":10,\"gpu_gen\":16}") !=
              std::string::npos,
          "dispatch_summary: autotune block");
    check(j.find("\"graphs\":{\"active\":true,\"reason\":\"ok\"}") != std::string::npos,
          "dispatch_summary: active path without empty detail");
    check(j.find("\"doorbell\":{\"active\":false,\"reason\":\"cache_floor_not_met\",\"detail\":\"min=\\\"0.25\\\"\"}") !=
              std::string::npos,
          "dispatch_summary: path with escaped detail");
    check(j.find("\"downgrades\":[{\"path\":\"doorbell\",\"reason\":\"cache_floor_not_met\",\"detail\":\"min=\\\"0.25\\\"\"}]") !=
              std::string::npos,
          "dispatch_summary: downgrades contains only is_downgrade paths");

    check(format_req_id_fields("", {}).empty(), "format_req_id_fields: empty");
    check(format_req_id_fields("req-7", {}) == "\"req_id\":\"req-7\"", "format_req_id_fields: single req_id");
    check(format_req_id_fields("", {"req-9"}) == "\"req_id\":\"req-9\",\"req_ids\":[\"req-9\"]",
          "format_req_id_fields: single element req_ids also sets req_id");
    check(format_req_id_fields("", {"r1", "r2"}) == "\"req_ids\":[\"r1\",\"r2\"]",
          "format_req_id_fields: multi req_ids omits singular req_id");
}

void test_sample_process_memory() {
    const auto mem = strata::poly::sample_process_memory_mib();
#if defined(__APPLE__) || defined(__linux__) || defined(_WIN32)
    check(std::isfinite(mem.rss_mib) && mem.rss_mib > 0.0, "sample_process_memory_mib: rss_mib > 0");
    check(std::isfinite(mem.swap_used_mib) && mem.swap_used_mib >= 0.0,
          "sample_process_memory_mib: swap_used_mib >= 0");
#else
    (void) mem;
#endif
}

}  // namespace

int main() {
    test_parse_slow_step_ms();
    test_json_escape();
    test_req_id_validation();
    test_decode_window();
    test_format_dispatch_summary_and_req_id_fields();
    test_sample_process_memory();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_ttrace_test: %d of %d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_ttrace_test: %d checks passed\n", g_checks);
    return 0;
}
