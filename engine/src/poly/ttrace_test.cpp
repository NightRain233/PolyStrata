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

void test_dispatch_path_evaluators() {
    using strata::poly::BcoDispatchInputs;
    using strata::poly::DispatchSummary;
    using strata::poly::GrNormQ8DispatchInputs;
    using strata::poly::MetalMoeAggDispatchInputs;
    using strata::poly::QsaCowFastDispatchInputs;
    using strata::poly::evaluate_bco_dispatch;
    using strata::poly::evaluate_gr_norm_q8_dispatch;
    using strata::poly::evaluate_metal_moe_agg_dispatch;
    using strata::poly::evaluate_qsa_cow_fast_dispatch;
    using strata::poly::format_dispatch_summary_json;
    using strata::poly::parse_ttrace_bool_env;

    // 0. parse_ttrace_bool_env
    check(!parse_ttrace_bool_env(nullptr), "parse_ttrace_bool_env: null");
    check(!parse_ttrace_bool_env(""), "parse_ttrace_bool_env: empty");
    check(!parse_ttrace_bool_env("0"), "parse_ttrace_bool_env: 0");
    check(!parse_ttrace_bool_env("false"), "parse_ttrace_bool_env: false");
    check(!parse_ttrace_bool_env("off"), "parse_ttrace_bool_env: off");
    check(!parse_ttrace_bool_env("1a"), "parse_ttrace_bool_env: 1a");
    check(parse_ttrace_bool_env("1"), "parse_ttrace_bool_env: 1");
    check(parse_ttrace_bool_env("true"), "parse_ttrace_bool_env: true");
    check(parse_ttrace_bool_env("TRUE"), "parse_ttrace_bool_env: TRUE");
    check(parse_ttrace_bool_env("Yes"), "parse_ttrace_bool_env: Yes");
    check(parse_ttrace_bool_env("oN"), "parse_ttrace_bool_env: oN");

    // 1. gr_norm_q8_fused
    {
        GrNormQ8DispatchInputs in{};
        in.is_cuda = false;
        auto st = evaluate_gr_norm_q8_dispatch(in);
        check(st.name == "gr_norm_q8_fused" && !st.active && st.reason == "unsupported_backend" && !st.is_downgrade,
              "gr_norm_q8_fused: non-CUDA unsupported_backend");

        in.is_cuda = true;
        in.enabled_by_env = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "disabled_by_env" && !st.is_downgrade,
              "gr_norm_q8_fused: CUDA disabled_by_env");

        in.enabled_by_env = true;
        in.is_qwen4 = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "unsupported_arch" && st.is_downgrade,
              "gr_norm_q8_fused: CUDA non-Qwen4 downgrade");

        in.is_qwen4 = true;
        in.excluded_by_hc_fp8 = true;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "excluded_by_hc_fp8" && st.is_downgrade,
              "gr_norm_q8_fused: excluded_by_hc_fp8 downgrade");

        in.excluded_by_hc_fp8 = false;
        in.q8_tc_disabled = true;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "q8_tc_disabled" && st.is_downgrade,
              "gr_norm_q8_fused: q8_tc_disabled downgrade");

        in.q8_tc_disabled = false;
        in.has_dense_tc = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "no_dense_tc" && st.is_downgrade,
              "gr_norm_q8_fused: no_dense_tc downgrade");

        in.has_dense_tc = true;
        in.shape_ok = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "shape" && st.is_downgrade,
              "gr_norm_q8_fused: shape mismatch downgrade");

        in.shape_ok = true;
        in.gr_scratch_ok = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "gr_up_tc_ineligible" && st.detail == "no_gr_scratch" && st.is_downgrade,
              "gr_norm_q8_fused: no_gr_scratch downgrade");

        in.gr_scratch_ok = true;
        in.checked_gr_layers = 1;
        in.gr_up_tc_ineligible = true;
        in.bad_w_up_type = 1002;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "gr_up_tc_ineligible" && st.detail == "w_up_type=1002,q8_planes" &&
                  st.is_downgrade,
              "gr_norm_q8_fused: Q8Planes w.up downgrade");

        in.bad_w_up_type = 14;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "gr_up_tc_ineligible" && st.detail == "w_up_type=14" && st.is_downgrade,
              "gr_norm_q8_fused: generic w.up downgrade");

        in.gr_up_tc_ineligible = false;
        in.q_first_active = true;
        in.has_mmq = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "q_first_active" && st.detail == "no_mmq" && st.is_downgrade,
              "gr_norm_q8_fused: q_first_active without mmq downgrade");

        in.has_mmq = true;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "q_first_active" && st.detail.empty() && st.is_downgrade,
              "gr_norm_q8_fused: q_first_active with mmq downgrade");

        in.q_first_active = false;
        in.gr_down_ineligible = true;
        in.bad_w_down_type = 14;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "w_down_type=14" && st.is_downgrade,
              "gr_norm_q8_fused: w_down_type downgrade");

        in.gr_down_ineligible = false;
        in.checked_gr_layers = 0;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "no_gr_layers" && st.is_downgrade,
              "gr_norm_q8_fused: no_gr_layers downgrade");

        in.checked_gr_layers = 80;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail.empty() && !st.is_downgrade,
              "gr_norm_q8_fused: eligible ok");

        in.gr_scratch_deferred = true;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "deferred_until_prefill" && st.detail == "buf_rows<kStageRows" &&
                  !st.is_downgrade,
              "gr_norm_q8_fused: deferred_until_prefill when buf_rows<kStageRows");

        in.gr_up_tc_ineligible = true;
        in.bad_w_up_type = 1002;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "gr_up_tc_ineligible" && st.detail == "w_up_type=1002,q8_planes" &&
                  st.is_downgrade,
              "gr_norm_q8_fused: deferred still reports gr_up_tc_ineligible downgrade");
        in.gr_up_tc_ineligible = false;
        in.bad_w_up_type = 0;

        in.gr_scratch_ok = false;
        st = evaluate_gr_norm_q8_dispatch(in);
        check(!st.active && st.reason == "gr_up_tc_ineligible" && st.detail == "no_gr_scratch" && st.is_downgrade,
              "gr_norm_q8_fused: deferred still reports no_gr_scratch downgrade");
        in.gr_scratch_ok = true;
        in.gr_scratch_deferred = false;
    }

    // 2. bco
    {
        BcoDispatchInputs in{};
        auto st = evaluate_bco_dispatch(in);
        check(st.name == "bco" && !st.active && st.reason == "no_batch" && st.detail.empty() && !st.is_downgrade,
              "bco: no_batch without env request");

        in.warm_resume_req = true;
        in.chunk_req = true;
        st = evaluate_bco_dispatch(in);
        check(!st.active && st.reason == "no_batch" && st.detail == "warm_resume,chunk" && st.is_downgrade,
              "bco: no_batch with explicit warm_resume+chunk flags downgrade");

        in = {};
        in.has_batch = true;
        in.co_reads_ok = false;
        in.split_gpu = true;
        st = evaluate_bco_dispatch(in);
        check(!st.active && st.reason == "unsupported_topology" && st.detail == "split_gpu" && !st.is_downgrade,
              "bco: split_gpu unsupported_topology without env request");

        in.warm_resume_req = true;
        st = evaluate_bco_dispatch(in);
        check(!st.active && st.reason == "unsupported_topology" && st.detail == "split_gpu" && st.is_downgrade,
              "bco: split_gpu unsupported_topology with explicit env request downgrade");

        in = {};
        in.has_batch = true;
        in.co_reads_ok = false;
        in.reads_by_layer_ok = false;
        in.chunk_req = true;
        st = evaluate_bco_dispatch(in);
        check(!st.active && st.reason == "unsupported_topology" && st.detail == "no_reads_by_layer" && st.is_downgrade,
              "bco: looped/non-reads_by_layer unsupported_topology downgrade");

        in = {};
        in.has_batch = true;
        in.co_reads_ok = true;
        in.chunk_active = true;
        in.warm_resume_req = true;
        in.fuse_first_step_active = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "warm_resume,chunk,fuse_first_step" && !st.is_downgrade,
              "bco: batch active with warm_resume,chunk,fuse_first_step");

        // Tier-default chunk excluded by batch_df2: chunk omitted from detail, no downgrade.
        in.chunk_req = false;
        in.chunk_blocked_by_batch_df2 = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "warm_resume,fuse_first_step" && !st.is_downgrade,
              "bco: tier-default chunk excluded by batch_df2 cleanly");

        // Explicit STRATA_POLY_BCO_CHUNK=1 excluded by batch_df2 -> downgrade.
        in.chunk_req = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "chunk_excluded_by_batch_df2" && st.detail == "warm_resume,fuse_first_step" &&
                  st.is_downgrade,
              "bco: explicit chunk excluded by batch_df2 downgrade");

        // Explicit STRATA_POLY_BCO_CHUNK=1 excluded by basinkv_paged -> downgrade.
        in.chunk_blocked_by_batch_df2 = false;
        in.chunk_blocked_by_basinkv_paged = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "chunk_excluded_by_basinkv_paged" &&
                  st.detail == "warm_resume,fuse_first_step" && st.is_downgrade,
              "bco: explicit chunk excluded by basinkv_paged downgrade");

        in = {};
        in.has_batch = true;
        in.co_reads_ok = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail.empty() && !st.is_downgrade,
              "bco: batch active with default options");

        // Auto-promoted warm_resume (tier default active without explicit env request):
        // emits detail="warm_resume" when batch is active, without causing a false downgrade when batch is off.
        in = {};
        in.has_batch = true;
        in.co_reads_ok = true;
        in.warm_resume_req = false;
        in.warm_resume_active = true;
        st = evaluate_bco_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "warm_resume" && !st.is_downgrade,
              "bco: auto-promoted warm_resume_active emits detail=warm_resume");

        in.has_batch = false;
        st = evaluate_bco_dispatch(in);
        check(!st.active && st.reason == "no_batch" && st.detail.empty() && !st.is_downgrade,
              "bco: auto-promoted warm_resume_active with no_batch is not a downgrade");
    }

    // 3. qsa_cow_fast
    {
        QsaCowFastDispatchInputs in{};
        in.is_metal = false;
        auto st = evaluate_qsa_cow_fast_dispatch(in);
        check(st.name == "qsa_cow_fast" && !st.active && st.reason == "unsupported_backend" && !st.is_downgrade,
              "qsa_cow_fast: non-Metal unsupported_backend");

        in.is_metal = true;
        in.kv_cow_active = false;
        in.is_apple10 = true;
        in.a10_cow_tier_default = true;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "kv_cow_inactive" && st.detail.empty() && !st.is_downgrade,
              "qsa_cow_fast: kv_cow_inactive with tier default only is not a downgrade");

        in.a10_cow_env_req = true;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "kv_cow_inactive" && st.detail == "qsa_a10_cow_requested" && st.is_downgrade,
              "qsa_cow_fast: kv_cow_inactive with explicit A10 request downgrade");

        in.is_apple10 = false;
        in.a10_cow_tier_default = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "kv_cow_inactive" && st.detail == "not_apple10" && st.is_downgrade,
              "qsa_cow_fast: kv_cow_inactive on Apple9 with explicit A10 request downgrade");

        in.kv_cow_active = true;
        in.a10_cow_env_req = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "not_apple10" && st.detail == "generic_cow" && !st.is_downgrade,
              "qsa_cow_fast: Apple9 generic_cow without A10 request");

        in.a10_cow_env_req = true;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "not_apple10" && st.detail == "generic_cow" && st.is_downgrade,
              "qsa_cow_fast: Apple9 generic_cow with explicit A10 request downgrade");

        in.is_apple10 = true;
        in.metal_optimize = true;
        in.a10_fast_active = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "qsa_a10_fast_disabled" && st.detail == "generic_cow" && st.is_downgrade,
              "qsa_cow_fast: Apple10 with A10 fast disabled downgrade");

        // Apple10 tier-default enabled, fast active, but cow pipeline unavailable -> pipeline_unavailable downgrade.
        in.a10_cow_env_req = false;
        in.a10_cow_tier_default = true;
        in.a10_fast_active = true;
        in.a10_cow_active = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "pipeline_unavailable" && st.detail == "generic_cow" && st.is_downgrade,
              "qsa_cow_fast: Apple10 tier-default pipeline_unavailable downgrade");

        // Explicitly disabled by STRATA_METAL_QSA_A10_COW=0 -> disabled_by_env, not downgrade.
        in.a10_cow_tier_default = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(!st.active && st.reason == "disabled_by_env" && st.detail == "generic_cow" && !st.is_downgrade,
              "qsa_cow_fast: Apple10 disabled_by_env");

        in.a10_cow_active = true;
        in.a10_solo_cow_active = false;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "qsa_a10_cow" && !st.is_downgrade,
              "qsa_cow_fast: Apple10 qsa_a10_cow active");

        in.a10_solo_cow_active = true;
        st = evaluate_qsa_cow_fast_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "qsa_a10_cow,solo_cow" && !st.is_downgrade,
              "qsa_cow_fast: Apple10 qsa_a10_cow + solo_cow active");
    }

    // 4. End-to-end DispatchSummary JSON serialization with all 3 new paths and downgrades.
    {
        DispatchSummary ds{};
        ds.backend = "cuda";
        ds.device = "RTX 4090";
        ds.all_cached = true;
        ds.cached_experts = 256;
        ds.total_experts = 256;
        ds.batch_slots = 0;

        BcoDispatchInputs bco{};
        bco.has_batch = false;
        bco.warm_resume_req = true;
        ds.paths.push_back(evaluate_bco_dispatch(bco));

        QsaCowFastDispatchInputs qsa{};
        qsa.is_metal = false;
        ds.paths.push_back(evaluate_qsa_cow_fast_dispatch(qsa));

        GrNormQ8DispatchInputs gr{};
        gr.is_cuda = true;
        gr.enabled_by_env = true;
        gr.is_qwen4 = true;
        gr.has_dense_tc = true;
        gr.shape_ok = true;
        gr.gr_scratch_ok = true;
        gr.checked_gr_layers = 80;
        gr.gr_up_tc_ineligible = true;
        gr.bad_w_up_type = 1002;
        ds.paths.push_back(evaluate_gr_norm_q8_dispatch(gr));

        const std::string j = format_dispatch_summary_json(ds, 1700000009999LL);
        check(j.find('\n') == std::string::npos, "dispatch_summary_v2: single-line JSON");
        check(j.find("\"bco\":{\"active\":false,\"reason\":\"no_batch\",\"detail\":\"warm_resume\"}") != std::string::npos,
              "dispatch_summary_v2: bco path serialized");
        check(j.find("\"qsa_cow_fast\":{\"active\":false,\"reason\":\"unsupported_backend\"}") != std::string::npos,
              "dispatch_summary_v2: qsa_cow_fast path serialized");
        check(j.find("\"gr_norm_q8_fused\":{\"active\":false,\"reason\":\"gr_up_tc_ineligible\",\"detail\":\"w_up_type=1002,q8_planes\"}") !=
                  std::string::npos,
              "dispatch_summary_v2: gr_norm_q8_fused path serialized");
        check(j.find("\"downgrades\":[{\"path\":\"bco\",\"reason\":\"no_batch\",\"detail\":\"warm_resume\"},"
                     "{\"path\":\"gr_norm_q8_fused\",\"reason\":\"gr_up_tc_ineligible\",\"detail\":\"w_up_type=1002,q8_planes\"}]") !=
                  std::string::npos,
              "dispatch_summary_v2: downgrades includes bco and gr_norm_q8_fused only");
    }

    // 5. Metal moe_agg dispatch classification (all static Engine::read() gates, all-cached and partial-cache).
    {
        // Dense / unsupported model under auto-default (opt_moe_agg=true, explicit_req=false) -> ineligible, NO downgrade.
        MetalMoeAggDispatchInputs in{};
        in.total_experts = 0;
        in.supports_moe_agg = true;
        in.opt_moe_agg = true;
        in.explicit_req = false;
        auto st = evaluate_metal_moe_agg_dispatch(in);
        check(st.name == "moe_agg" && !st.active && st.reason == "ineligible" && st.detail.empty() && !st.is_downgrade,
              "metal_moe_agg: total_experts==0 under auto-default is ineligible without false downgrade");

        // Explicit --moe-agg / STRATA_METAL_MOE_AGG=1 on dense/unsupported model -> downgrade.
        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail.empty() && st.is_downgrade,
              "metal_moe_agg: total_experts==0 with explicit_req=true flags downgrade");

        in.total_experts = 128;
        in.supports_moe_agg = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && !st.is_downgrade,
              "metal_moe_agg: !supports_moe_agg under auto-default is ineligible without downgrade");

        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.is_downgrade,
              "metal_moe_agg: !supports_moe_agg with explicit_req=true flags downgrade");

        // Disabled by option (--no-moe-agg / AUTOTUNE=0 / STRATA_METAL_MOE_AGG=0).
        in.supports_moe_agg = true;
        in.opt_moe_agg = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "disabled_by_option" && st.detail.empty() && !st.is_downgrade,
              "metal_moe_agg: opt_moe_agg=false is disabled_by_option, not downgrade");

        // --dump-layers disables moe_agg with downgrade.
        in.opt_moe_agg = true;
        in.opt_dump = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "disabled_by_option" && st.detail == "dump" && st.is_downgrade,
              "metal_moe_agg: opt_dump=true disables moe_agg with downgrade");
        in.opt_dump = false;

        // split_gpu disables moe_agg with downgrade.
        in.split_gpu = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "split_gpu" && st.detail.empty() && st.is_downgrade,
              "metal_moe_agg: split_gpu=true flags split_gpu downgrade");
        in.split_gpu = false;

        // Static admission gates: reads_by_layer, mm_rows_ok (STRATA_METAL_MM=0 / --no-metal-optimize),
        // has_mmq, read_rows_gt_rows (--max-context <= prompt_batch).
        // Each reports active=false + exact detail; is_downgrade follows explicit_req.
        in.reads_by_layer = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "reads_by_layer" && !st.is_downgrade,
              "metal_moe_agg: reads_by_layer=false (auto-default) -> reads_by_layer, no downgrade");
        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "reads_by_layer" && st.is_downgrade,
              "metal_moe_agg: reads_by_layer=false (explicit_req) -> reads_by_layer downgrade");
        in.reads_by_layer = true;

        in.mm_rows_ok = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "mm_rows_off" && !st.is_downgrade,
              "metal_moe_agg: mm_rows_ok=false (STRATA_METAL_MM=0, auto-default) -> mm_rows_off, no downgrade");
        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "mm_rows_off" && st.is_downgrade,
              "metal_moe_agg: mm_rows_ok=false (explicit_req) -> mm_rows_off downgrade");
        in.mm_rows_ok = true;

        in.has_mmq = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "no_mmq" && !st.is_downgrade,
              "metal_moe_agg: has_mmq=false (auto-default) -> no_mmq, no downgrade");
        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "no_mmq" && st.is_downgrade,
              "metal_moe_agg: has_mmq=false (explicit_req) -> no_mmq downgrade");
        in.has_mmq = true;

        in.read_rows_gt_rows = false;
        in.explicit_req = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "read_rows_cap" && !st.is_downgrade,
              "metal_moe_agg: read_rows_gt_rows=false (auto-default) -> read_rows_cap, no downgrade");
        in.explicit_req = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(!st.active && st.reason == "ineligible" && st.detail == "read_rows_cap" && st.is_downgrade,
              "metal_moe_agg: read_rows_gt_rows=false (explicit_req) -> read_rows_cap downgrade");
        in.read_rows_gt_rows = true;

        // All gates satisfied: all-cached ok (no detail) and partial-cache ok (detail="partial_cache").
        in.explicit_req = false;
        in.all_cached = true;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail.empty() && !st.is_downgrade,
              "metal_moe_agg: all_cached active ok without detail");

        in.all_cached = false;
        st = evaluate_metal_moe_agg_dispatch(in);
        check(st.active && st.reason == "ok" && st.detail == "partial_cache" && !st.is_downgrade,
              "metal_moe_agg: partial_cache active ok without excluded_by_not_all_cached false downgrade");

        DispatchSummary ds{};
        ds.backend = "metal";
        ds.device = "Apple M4";
        ds.all_cached = false;
        ds.cached_experts = 64;
        ds.total_experts = 128;
        ds.autotune_enabled = true;
        ds.autotune_tier = "apple9-m4-16g";
        ds.gpu_cores = 10;
        ds.gpu_gen = 16;
        ds.paths.push_back(st);
        const std::string j = format_dispatch_summary_json(ds, 1700000010000LL);
        check(j.find("\"moe_agg\":{\"active\":true,\"reason\":\"ok\",\"detail\":\"partial_cache\"}") != std::string::npos,
              "metal_moe_agg: partial_cache JSON serializes active=true, reason=ok, detail=partial_cache");
        check(j.find("\"downgrades\":[]") != std::string::npos,
              "metal_moe_agg: partial_cache emits empty downgrades array");
    }
}

void test_format_pin_restore_json() {
    using strata::poly::PinRestoreTrace;
    using strata::poly::format_pin_restore_json;

    PinRestoreTrace pr{};
    pr.dur_ms = 12.34;
    pr.total_dur_ms = 18.75;
    pr.reused = 4096;
    pr.prompt_tokens = 4200;
    pr.branch_ms = 2.10;
    pr.cut_ms = 0.40;
    pr.kv_cow_hit = true;
    pr.queue_wait_ms = 1.25;
    pr.gdn_restore_ms = 3.45;
    pr.copy_seq_ms = 4.11;
    pr.kv_trim_ms = 2.30;
    pr.req_id = "req-99";

    const std::string j = format_pin_restore_json(pr, 1700000012345LL);
    check(j.find('\n') == std::string::npos, "pin_restore: single-line JSON");
    check(j ==
              "{\"kind\":\"pin_restore\",\"ts_ms\":1700000012345,\"dur_ms\":12.34,\"total_dur_ms\":18.75,"
              "\"reused\":4096,\"prompt_tokens\":4200,"
              "\"branch_ms\":2.10,\"cut_ms\":0.40,\"kv_cow_hit\":1,"
              "\"queue_wait_ms\":1.25,\"gdn_restore_ms\":3.45,"
              "\"copy_seq_ms\":4.11,\"kv_trim_ms\":2.30,\"req_id\":\"req-99\"}",
          "pin_restore: exact JSON layout with separate dur_ms and total_dur_ms");

    // Empty req_id omits req_id field; negative, NaN, and +/-Inf durations sanitize to 0.00.
    PinRestoreTrace pr_min{};
    pr_min.dur_ms = -1.5;
    pr_min.total_dur_ms = std::nan("");
    pr_min.reused = 64;
    pr_min.prompt_tokens = 128;
    pr_min.branch_ms = INFINITY;
    pr_min.cut_ms = -INFINITY;
    pr_min.queue_wait_ms = -3.0;
    pr_min.gdn_restore_ms = std::nan("");
    pr_min.copy_seq_ms = INFINITY;
    pr_min.kv_trim_ms = -5.0;
    const std::string j_min = format_pin_restore_json(pr_min, 1000LL);
    check(j_min ==
              "{\"kind\":\"pin_restore\",\"ts_ms\":1000,\"dur_ms\":0.00,\"total_dur_ms\":0.00,"
              "\"reused\":64,\"prompt_tokens\":128,"
              "\"branch_ms\":0.00,\"cut_ms\":0.00,\"kv_cow_hit\":0,"
              "\"queue_wait_ms\":0.00,\"gdn_restore_ms\":0.00,"
              "\"copy_seq_ms\":0.00,\"kv_trim_ms\":0.00}",
          "pin_restore: sanitizes negative/NaN/Inf durations across all 8 fields and omits empty req_id");

    // Large finite floats forcing >512-byte snprintf dynamic resize produce complete, untruncated JSON.
    PinRestoreTrace pr_big{};
    pr_big.dur_ms = 1e200;
    pr_big.total_dur_ms = 2e200;
    pr_big.branch_ms = 3e200;
    pr_big.req_id = "big-req";
    const std::string j_big = format_pin_restore_json(pr_big, 2000LL);
    check(j_big.size() > 512u, "pin_restore: large floats exercise >512-byte dynamic resize path");
    check(j_big.find("{\"kind\":\"pin_restore\"") == 0u, "pin_restore: dynamic resize starts cleanly");
    check(j_big.rfind(",\"req_id\":\"big-req\"}") == j_big.size() - std::string(",\"req_id\":\"big-req\"}").size(),
          "pin_restore: dynamic resize preserves full suffix and closing brace");
}

void test_compute_pagefile_used_mib() {
    using strata::poly::compute_pagefile_used_mib;
    using strata::poly::resolve_pagefile_used_mib;
    check(compute_pagefile_used_mib(0, 4096) == 0.0, "compute_pagefile_used_mib: 0 pages -> 0.0");
    check(compute_pagefile_used_mib(614400, 0) == 0.0, "compute_pagefile_used_mib: 0 page size -> 0.0");
    check(compute_pagefile_used_mib(0, 0) == 0.0, "compute_pagefile_used_mib: both 0 -> 0.0");
    check(approx_eq(compute_pagefile_used_mib(614400, 4096), 2400.0),
          "compute_pagefile_used_mib: 614400 * 4096 -> 2400.0 MiB");
    const double huge = compute_pagefile_used_mib(UINT64_MAX, 4096);
    const double expected_huge = (static_cast<double>(UINT64_MAX) * 4096.0) / 1048576.0;
    check(std::isfinite(huge) && huge > 0.0 && approx_eq(huge, expected_huge, 1.0),
          "compute_pagefile_used_mib: large page count avoids uint64 overflow");

    // K32EnumPageFilesW resolution: API failure preserves -1.0; only ok && count == 0 reports 0.0.
    check(resolve_pagefile_used_mib(false, 0, 0, 4096) == -1.0,
          "resolve_pagefile_used_mib: API failure with 0 pagefiles -> -1.0");
    check(resolve_pagefile_used_mib(false, 1, 614400, 4096) == -1.0,
          "resolve_pagefile_used_mib: API failure mid-enum -> -1.0");
    check(resolve_pagefile_used_mib(true, 0, 0, 4096) == 0.0,
          "resolve_pagefile_used_mib: ok with 0 pagefiles -> 0.0");
    check(resolve_pagefile_used_mib(true, 0, 0, 0) == 0.0,
          "resolve_pagefile_used_mib: ok with 0 pagefiles and 0 page size -> 0.0");
    check(resolve_pagefile_used_mib(true, 1, 614400, 0) == -1.0,
          "resolve_pagefile_used_mib: ok with pagefiles but 0 page size -> -1.0");
    check(resolve_pagefile_used_mib(true, 1, 0, 4096) == 0.0,
          "resolve_pagefile_used_mib: ok with 1 pagefile and 0 pages in use -> 0.0");
    check(approx_eq(resolve_pagefile_used_mib(true, 2, 614400, 4096), 2400.0),
          "resolve_pagefile_used_mib: ok with 2 pagefiles and 614400 pages -> 2400.0 MiB");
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
    test_format_pin_restore_json();
    test_dispatch_path_evaluators();
    test_compute_pagefile_used_mib();
    test_sample_process_memory();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_ttrace_test: %d of %d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_ttrace_test: %d checks passed\n", g_checks);
    return 0;
}
