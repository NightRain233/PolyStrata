// No GPU or model required: verifies STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE env parsing,
// wide-output row detection, and DenseTc::note() classification for output.weight vs layer tensors.
#include "dense_tc_note_policy.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>

using strata::poly::DenseTcNoteAction;
using strata::poly::classify_dense_tc_note;
using strata::poly::dense_tc_skip_output_note_enabled;
using strata::poly::output_can_run_wide_dense_tc;
using strata::poly::parse_dense_tc_skip_output_note_env;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // Strict opt-in env parser: only "1", "true", "on", "yes" (case-insensitive) enable.
    const char* enabled_vals[] = {"1", "true", "TRUE", "True", "on", "ON", "On", "yes", "YES", "Yes"};
    for (const char* v : enabled_vals) {
        check(parse_dense_tc_skip_output_note_env(v), v);
    }

    const char* disabled_vals[] = {nullptr, "", "0", "false", "FALSE", "no", "NO", "off", "2", "1a", " 1", "1 ", "true1"};
    for (const char* v : disabled_vals) {
        check(!parse_dense_tc_skip_output_note_env(v), v ? v : "<nullptr>");
    }

    // Cached getter agrees with the current process environment (indirected key so scanner ignores test file).
    const char* env_key = "STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE";
    check(dense_tc_skip_output_note_enabled() == parse_dense_tc_skip_output_note_env(std::getenv(env_key)),
          "cached getter matches env");

    // output_can_run_wide_dense_tc: default min_rows=128 -> threshold=32.
    check(output_can_run_wide_dense_tc(true, 0, 0, 128), "all_logits=true is wide");
    check(output_can_run_wide_dense_tc(false, 32, 0, 128), "window=32 at min_rows=128 is wide");
    check(!output_can_run_wide_dense_tc(false, 31, 0, 128), "window=31 at min_rows=128 is not wide");
    check(output_can_run_wide_dense_tc(false, 0, 15, 128), "batch=15 ((15+1)*2=32) at min_rows=128 is wide");
    check(!output_can_run_wide_dense_tc(false, 0, 14, 128), "batch=14 ((14+1)*2=30) at min_rows=128 is not wide");
    check(!output_can_run_wide_dense_tc(false, 0, 1, 128), "window=0 batch=1 at min_rows=128 is not wide");
    check(!output_can_run_wide_dense_tc(false, 0, 0, 128), "window=0 batch=0 at min_rows=128 is not wide");
    check(!output_can_run_wide_dense_tc(false, -1, -100, 128), "negative window/batch do not trigger wide");
    check(output_can_run_wide_dense_tc(false, 0, INT_MAX, 128), "huge opt_batch does not overflow");
    check(!output_can_run_wide_dense_tc(false, 0, INT_MIN, 128), "INT_MIN opt_batch does not overflow");

    // output_can_run_wide_dense_tc: min_rows=16 -> threshold=16.
    check(output_can_run_wide_dense_tc(false, 16, 0, 16), "window=16 at min_rows=16 is wide");
    check(!output_can_run_wide_dense_tc(false, 15, 0, 16), "window=15 at min_rows=16 is not wide");
    check(output_can_run_wide_dense_tc(false, 0, 7, 16), "batch=7 ((7+1)*2=16) at min_rows=16 is wide");
    check(!output_can_run_wide_dense_tc(false, 0, 6, 16), "batch=6 ((6+1)*2=14) at min_rows=16 is not wide");
    check(output_can_run_wide_dense_tc(false, 16, 0, 0), "min_rows clamped to 16 floor");
    check(!output_can_run_wide_dense_tc(false, 15, 0, 0), "window=15 below 16 floor is not wide");

    constexpr int kQ8_0 = 8;
    constexpr int kQ4_K = 12;
    constexpr int kQ6_K = 14;
    constexpr int kIQ4_XS = 23;
    constexpr int kBF16 = 30;
    const int types[] = {kQ8_0, kQ4_K, kQ6_K, kIQ4_XS, kBF16};
    const char* layer_names[] = {
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.39.ssm_out.weight",
        "output_norm.weight",
        "token_embd.weight",
        "",
    };

    // Default OFF (skip_output_note == false): always kNoteFull for all tensors, types, and output_wide.
    for (int t : types) {
        for (bool output_wide : {false, true}) {
            check(classify_dense_tc_note("output.weight", t, output_wide, false) == DenseTcNoteAction::kNoteFull,
                  "default OFF notes output.weight in full");
            for (const char* name : layer_names) {
                check(classify_dense_tc_note(name, t, output_wide, false) == DenseTcNoteAction::kNoteFull,
                      "default OFF notes layer tensor in full");
            }
        }
    }

    // Opt-in ON (skip_output_note == true):
    // 1) Non-output tensors are always kNoteFull.
    for (int t : types) {
        for (bool output_wide : {false, true}) {
            for (const char* name : layer_names) {
                check(classify_dense_tc_note(name, t, output_wide, true) == DenseTcNoteAction::kNoteFull,
                      "opt-in ON keeps noting layer tensor in full");
            }
        }
    }

    // 2) Q8_0 output.weight: kSkip when narrow, kNoteQ8ActOnly when wide.
    check(classify_dense_tc_note("output.weight", kQ8_0, false, true) == DenseTcNoteAction::kSkip,
          "opt-in ON skips Q8_0 output.weight when output_wide=false");
    check(classify_dense_tc_note("output.weight", kQ8_0, true, true) == DenseTcNoteAction::kNoteQ8ActOnly,
          "opt-in ON notes Q8_0 output.weight act-only when output_wide=true");

    // 3) Non-Q8_0 output.weight: kSkip when narrow, kNoteFull when wide.
    for (int t : {kQ4_K, kQ6_K, kIQ4_XS, kBF16}) {
        check(classify_dense_tc_note("output.weight", t, false, true) == DenseTcNoteAction::kSkip,
              "opt-in ON skips non-Q8_0 output.weight when output_wide=false");
        check(classify_dense_tc_note("output.weight", t, true, true) == DenseTcNoteAction::kNoteFull,
              "opt-in ON notes non-Q8_0 output.weight in full when output_wide=true");
    }

    std::printf("poly_dense_tc_note_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
