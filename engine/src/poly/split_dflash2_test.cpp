// src/poly/split_dflash2_test.cpp - Host-only unit tests for opt-in local-tap DFlash2 on `--layer-split`
// final stage (STRATA_POLY_SPLIT_DFLASH2=1, default OFF).
#include "split_dflash2.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_parse_env() {
    using namespace strata::poly;
    check(!parse_split_dflash2_env(nullptr), "nullptr -> false");
    check(!parse_split_dflash2_env(""), "empty -> false");
    check(!parse_split_dflash2_env("0"), "\"0\" -> false");
    check(parse_split_dflash2_env("1"), "\"1\" -> true");
    check(!parse_split_dflash2_env("2"), "\"2\" -> false");
    check(!parse_split_dflash2_env("10"), "\"10\" -> false");
    check(!parse_split_dflash2_env(" 1"), "\" 1\" -> false");
    check(!parse_split_dflash2_env("1 "), "\"1 \" -> false");
    check(!parse_split_dflash2_env("true"), "\"true\" -> false");
    check(!parse_split_dflash2_env("on"), "\"on\" -> false");
    check(!parse_split_dflash2_env("yes"), "\"yes\" -> false");
    check(!parse_split_dflash2_env("-1"), "\"-1\" -> false");
}

void test_override_and_enabled() {
    using namespace strata::poly;

    // Avoid literal getenv("STRATA_...") call in test source so settings_register.py only scans the header.
    const char* kEnvName = "STRATA_POLY_SPLIT_DFLASH2";
    const char* raw = std::getenv(kEnvName);
    const bool env_is_one = parse_split_dflash2_env(raw);

    split_dflash2_override(-1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    check(split_dflash2_enabled() == env_is_one, "CUDA/HIP override(-1) matches env");
    if (raw == nullptr) {
        check(!split_dflash2_enabled(), "CUDA/HIP default OFF when unset");
    }
#else
    (void) env_is_one;
    check(!split_dflash2_enabled(), "Metal/SYCL override(-1) is always false");
#endif

    split_dflash2_override(1);
    check(split_dflash2_enabled(), "override(1) enables for tests across all backends");

    split_dflash2_override(0);
    check(!split_dflash2_enabled(), "override(0) disables across all backends");

    split_dflash2_override(-1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    check(split_dflash2_enabled() == env_is_one, "CUDA/HIP override(-1) restores env");
#else
    check(!split_dflash2_enabled(), "Metal/SYCL override(-1) stays disabled after reset");
#endif
}

void test_stage_ok() {
    using namespace strata::poly;

    // Single-card (!is_split): preserve baseline batch/hybrid gating verbatim.
    check(split_dflash2_stage_ok(/*is_split=*/false, false, false, /*batch=*/0, false, false),
          "single-card solo -> true");
    check(split_dflash2_stage_ok(/*is_split=*/false, false, true, /*batch=*/0, false, false),
          "single-card solo with opt-in -> true");
    check(!split_dflash2_stage_ok(/*is_split=*/false, false, false, /*batch=*/4, false, false),
          "single-card batch without hybrid/want_batch -> false");
    check(!split_dflash2_stage_ok(/*is_split=*/false, false, true, /*batch=*/4, false, false),
          "single-card batch with opt-in only -> false");
    check(split_dflash2_stage_ok(/*is_split=*/false, false, false, /*batch=*/4, /*hybrid=*/true, false),
          "single-card batch with hybrid_df2 -> true");
    check(split_dflash2_stage_ok(/*is_split=*/false, false, false, /*batch=*/4, false, /*want_batch=*/true),
          "single-card batch with want_batch_df2 -> true");
    check(split_dflash2_stage_ok(/*is_split=*/false, false, false, /*batch=*/4, true, true),
          "single-card batch with both hybrid and want_batch -> true");

    // Split (is_split = true), opt-in OFF -> always false (byte-identical baseline).
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/false, 0, false, false),
          "split OFF final stage solo -> false");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/true, /*opt_in=*/false, 0, false, false),
          "split OFF non-last stage solo -> false");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/false, 4, true, true),
          "split OFF final stage batch -> false");

    // Split (is_split = true), opt-in ON -> ONLY final stage (end_ < 0) AND solo (batch == 0).
    check(split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/true, 0, false, false),
          "split ON final stage solo -> true");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/true, /*opt_in=*/true, 0, false, false),
          "split ON non-last stage (end_ >= 0) solo -> false");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/true, 1, false, false),
          "split ON final stage batch=1 -> false");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/true, 4, true, false),
          "split ON final stage batch=4 hybrid -> false (solo only)");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/true, 4, false, true),
          "split ON final stage batch=4 want_batch -> false (solo only)");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/false, /*opt_in=*/true, 4, true, true),
          "split ON final stage batch=4 both -> false (solo only)");
    check(!split_dflash2_stage_ok(/*is_split=*/true, /*has_downstream=*/true, /*opt_in=*/true, 4, true, true),
          "split ON non-last stage batch=4 -> false");
}

void test_taps_local() {
    using namespace strata::poly;

    // Exact Qwen4-35B-A3B DFlash2 target tap layers -> block-input layers [20, 24, 28, 32, 36].
    constexpr std::array<int, 5> q4_taps = {19, 23, 27, 31, 35};
    constexpr int kNLayers = 40;

    // block_input = true -> [20, 24, 28, 32, 36]
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 20, 40, kNLayers),
          "block-input Q4 taps PASS on [20, 40)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 18, 40, kNLayers),
          "block-input Q4 taps PASS on [18, 40)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 0, 40, kNLayers),
          "block-input Q4 taps PASS on [0, 40)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 20, 37, kNLayers),
          "block-input Q4 taps PASS on [20, 37)");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 20, 36, kNLayers),
          "block-input Q4 taps FAIL on [20, 36) (misses il=36)");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 21, 40, kNLayers),
          "block-input Q4 taps FAIL on [21, 40) (misses il=20)");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 22, 40, kNLayers),
          "block-input Q4 taps FAIL on [22, 40) (misses il=20)");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 0, 20, kNLayers),
          "block-input Q4 taps FAIL on [0, 20) (Stage 0)");

    // block_input = false -> [19, 23, 27, 31, 35]
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), false, 20, 40, kNLayers),
          "output Q4 taps FAIL on [20, 40) (misses il=19)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), false, 19, 40, kNLayers),
          "output Q4 taps PASS on [19, 40)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), false, 18, 40, kNLayers),
          "output Q4 taps PASS on [18, 40)");
    check(split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), false, 19, 36, kNLayers),
          "output Q4 taps PASS on [19, 36)");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), false, 19, 35, kNLayers),
          "output Q4 taps FAIL on [19, 35)");

    // Fail-closed invalid / boundary inputs.
    check(!split_dflash2_taps_local(nullptr, 5, true, 20, 40, kNLayers), "nullptr taps -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), 0, true, 20, 40, kNLayers), "empty taps -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, -1, 40, kNLayers), "lo < 0 -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 20, 20, kNLayers), "hi == lo -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 25, 20, kNLayers), "hi < lo -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 20, 41, kNLayers), "hi > n_layer -> false");
    check(!split_dflash2_taps_local(q4_taps.data(), q4_taps.size(), true, 0, 0, 0), "n_layer == 0 -> false");

    constexpr std::array<int, 1> neg_tap = {-1};
    check(!split_dflash2_taps_local(neg_tap.data(), neg_tap.size(), true, 0, 40, kNLayers),
          "negative tap (-1) with block_input=true -> false");
    check(!split_dflash2_taps_local(neg_tap.data(), neg_tap.size(), false, 0, 40, kNLayers),
          "negative tap (-1) with block_input=false -> false");

    constexpr std::array<int, 1> last_tap = {39};
    check(!split_dflash2_taps_local(last_tap.data(), last_tap.size(), true, 20, 40, kNLayers),
          "tap == n_layer-1 with block_input=true -> il=40 out of range -> false");
    check(split_dflash2_taps_local(last_tap.data(), last_tap.size(), false, 20, 40, kNLayers),
          "tap == n_layer-1 with block_input=false -> il=39 in [20, 40) -> true");

    constexpr std::array<int, 1> oob_tap = {40};
    check(!split_dflash2_taps_local(oob_tap.data(), oob_tap.size(), false, 20, 40, kNLayers),
          "tap == n_layer -> false");
}

void test_early_commit_ok() {
    using namespace strata::poly;

    // Full 8-entry truth table: (is_split, has_next, opt_in_enabled).
    check(split_dflash2_early_commit_ok(false, false, false), "!split, !has_next, off -> true");
    check(split_dflash2_early_commit_ok(false, false, true), "!split, !has_next, on -> true");
    check(!split_dflash2_early_commit_ok(false, true, false), "!split, has_next, off -> false");
    check(!split_dflash2_early_commit_ok(false, true, true), "!split, has_next, on -> false");
    check(!split_dflash2_early_commit_ok(true, false, false), "split, !has_next, off -> false");
    check(split_dflash2_early_commit_ok(true, false, true), "split, !has_next, on -> true");
    check(!split_dflash2_early_commit_ok(true, true, false), "split, has_next, off -> false");
    check(!split_dflash2_early_commit_ok(true, true, true), "split, has_next, on -> false");
}

void test_parse_tap_layers_json() {
    using namespace strata::poly;

    std::vector<int> out = {99, 100};
    check(parse_dflash2_tap_layers_json(
              R"({"hidden_size":2048,"dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35]}})", out) &&
              out == std::vector<int>({19, 23, 27, 31, 35}),
          "nested dflash_config compact JSON parses Q4 taps and clears stale output");

    check(parse_dflash2_tap_layers_json(
              "{\n  \"dflash_config\" : {\n    \"target_layer_ids\" :\n    [\n      19 ,\n      23,\n      27,\t31,\r\n      35\n    ]\n  }\n}",
              out) &&
              out == std::vector<int>({19, 23, 27, 31, 35}),
          "multiline whitespace/newline JSON parses Q4 taps");

    check(parse_dflash2_tap_layers_json(R"({"dflash_config": {"target_layer_ids": [0, 5]}})", out) &&
              out == std::vector<int>({0, 5}),
          "single zero inside dflash_config parses cleanly");

    // Top-level target_layer_ids: null (or decoy array) BEFORE dflash_config must be ignored.
    check(parse_dflash2_tap_layers_json(
              R"({"target_layer_ids": null, "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35]}})", out) &&
              out == std::vector<int>({19, 23, 27, 31, 35}),
          "top-level target_layer_ids: null before dflash_config is ignored");
    check(parse_dflash2_tap_layers_json(
              R"({"target_layer_ids": [1, 2], "dflash_config": {"target_layer_ids": [19, 23]}})", out) &&
              out == std::vector<int>({19, 23}),
          "top-level target_layer_ids array before dflash_config is ignored");

    // Sibling objects, nested sub-objects, and string decoys containing braces/keys must be ignored.
    check(parse_dflash2_tap_layers_json(
              R"({"note":"a } b { \"dflash_config\":{\"target_layer_ids\":[1,2]}","alias":"dflash_config","other":{"dflash_config":{"target_layer_ids":[3,4]}},"sibling":{"target_layer_ids":[5,6]},"dflash_config":{"nested":{"target_layer_ids":[7,8]},"arr":[{"target_layer_ids":[9,10]}],"my_target_layer_ids":[11,12],"target_layer_ids":[19,23]}})",
              out) &&
              out == std::vector<int>({19, 23}),
          "strictly scopes to top-level dflash_config direct target_layer_ids key");

    // Missing dflash_config (top-level only or sibling only) must fail closed, matching DFlash2Drafter::load().
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"target_layer_ids": [19, 23, 27, 31, 35]})", out) && out.empty(),
          "top-level target_layer_ids without dflash_config -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"other": {"target_layer_ids": [19, 23]}})", out) && out.empty(),
          "sibling object target_layer_ids without dflash_config -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"other": {"dflash_config": {"target_layer_ids": [19, 23]}}})", out) &&
              out.empty(),
          "nested non-top-level dflash_config -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config": null, "target_layer_ids": [19, 23]})", out) &&
              out.empty(),
          "dflash_config: null -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config": {"block_size": 8}, "target_layer_ids": [19, 23]})", out) &&
              out.empty(),
          "dflash_config missing target_layer_ids with trailing top-level decoy -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config": {"nested": {"target_layer_ids": [19, 23]}}})", out) &&
              out.empty(),
          "target_layer_ids only in nested sub-object inside dflash_config -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"note":"\"target_layer_ids\": [1, 2]"})", out) && out.empty(),
          "escaped decoy inside string value only -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"my_target_layer_ids":[19,23]}})", out) && out.empty(),
          "longer key name inside dflash_config only -> false");

    // Fail-closed malformed/empty inputs.
    out = {7};
    check(!parse_dflash2_tap_layers_json("", out) && out.empty(), "empty string -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json("{}", out) && out.empty(), "missing key -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": []}})", out) && out.empty(),
          "empty array -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19, ]}})", out) && out.empty(),
          "trailing comma -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19, "23"]}})", out) && out.empty(),
          "string element -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19, 23.5]}})", out) && out.empty(),
          "float element -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19, 1e2]}})", out) && out.empty(),
          "exponent element -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [-1, 23]}})", out) && out.empty(),
          "negative element -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [01, 23]}})", out) && out.empty(),
          "leading zero integer -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19 23]}})", out) && out.empty(),
          "missing comma -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [19, 23}})", out) && out.empty(),
          "unclosed array -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": 19}})", out) && out.empty(),
          "scalar instead of array -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json(R"({"dflash_config":{"target_layer_ids": [999999999999999]}})", out) &&
              out.empty(),
          "overflow integer -> false");
    out = {7};
    check(!parse_dflash2_tap_layers_json("{\"unterminated\\\"", out) && out.empty(),
          "unterminated string ending in escaped quote -> false");
}

void test_read_tap_layers_file() {
    using namespace strata::poly;
    namespace fs = std::filesystem;

    std::error_code ec;
    const auto pid =
#if defined(_WIN32)
        static_cast<unsigned long>(_getpid());
#else
        static_cast<unsigned long>(::getpid());
#endif
    const auto tick = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path tmp_dir =
        fs::temp_directory_path(ec) / ("poly_split_dflash2_test_" + std::to_string(pid) + "_" + std::to_string(tick));
    check(!ec, "temp_directory_path available");
    struct DirCleanup {
        fs::path dir;
        ~DirCleanup() {
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } cleanup{tmp_dir};
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    check(!ec, "create temp test dir");

    {
        std::ofstream f(tmp_dir / "config.json", std::ios::binary);
        f << "{\n  \"target_layer_ids\": null,\n  \"dflash_config\": {\n    \"target_layer_ids\": [19, 23, 27, 31, 35]\n  }\n}\n";
    }
    {
        std::ofstream f(tmp_dir / "model.safetensors", std::ios::binary);
        f << "stub";
    }

    std::vector<int> out;
    check(read_dflash2_tap_layers(tmp_dir.string(), out) && out == std::vector<int>({19, 23, 27, 31, 35}),
          "read_dflash2_tap_layers(dir) parses <dir>/config.json");
    check(read_dflash2_tap_layers((tmp_dir / "model.safetensors").string(), out) &&
              out == std::vector<int>({19, 23, 27, 31, 35}),
          "read_dflash2_tap_layers(.safetensors) parses <parent>/config.json");
    check(read_dflash2_tap_layers((tmp_dir / "MODEL.SAFETENSORS").string(), out) &&
              out == std::vector<int>({19, 23, 27, 31, 35}),
          "read_dflash2_tap_layers(.SAFETENSORS) is case-insensitive");
    check(!read_dflash2_tap_layers((tmp_dir / "mtp.gguf").string(), out) && out.empty(),
          "read_dflash2_tap_layers(.gguf) returns false");
    check(!read_dflash2_tap_layers((tmp_dir / "missing_dir").string(), out) && out.empty(),
          "read_dflash2_tap_layers(missing) returns false");
    check(!read_dflash2_tap_layers("", out) && out.empty(), "read_dflash2_tap_layers(empty) returns false");
}

void test_use_block_input_and_min_tap_il() {
    using namespace strata::poly;

    constexpr std::array<int, 5> q4_taps = {19, 23, 27, 31, 35};
    constexpr int kNLayers = 40;

    // split_dflash2_use_block_input
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, nullptr),
          "Q4 taps env=nullptr -> block-input true");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, ""),
          "Q4 taps env=\"\" -> block-input true");
    check(!split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "output"),
          "Q4 taps env=\"output\" -> false");
    check(!split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "0"),
          "Q4 taps env=\"0\" -> false");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "block-input"),
          "Q4 taps env=\"block-input\" -> true");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "block_input"),
          "Q4 taps env=\"block_input\" -> true");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "block"),
          "Q4 taps env=\"block\" -> true");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "1"),
          "Q4 taps env=\"1\" -> true");
    check(split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), kNLayers, "unknown"),
          "Q4 taps unknown env keeps default can_block_input=true");

    constexpr std::array<int, 2> end_taps = {19, 39};
    check(!split_dflash2_use_block_input(end_taps.data(), end_taps.size(), kNLayers, nullptr),
          "tap == n_layer-1 -> can_block_input false");
    check(!split_dflash2_use_block_input(end_taps.data(), end_taps.size(), kNLayers, "1"),
          "tap == n_layer-1 with env=\"1\" -> still false");
    constexpr std::array<int, 2> neg_taps = {-1, 19};
    check(!split_dflash2_use_block_input(neg_taps.data(), neg_taps.size(), kNLayers, "1"),
          "negative tap -> false");
    check(!split_dflash2_use_block_input(nullptr, 5, kNLayers, nullptr), "nullptr taps -> false");
    check(!split_dflash2_use_block_input(q4_taps.data(), 0, kNLayers, nullptr), "empty taps -> false");
    check(!split_dflash2_use_block_input(q4_taps.data(), q4_taps.size(), 0, nullptr), "n_layer==0 -> false");

    // split_dflash2_min_tap_il
    check(split_dflash2_min_tap_il(q4_taps.data(), q4_taps.size(), true, kNLayers) == 20,
          "Q4 taps block-input min_il == 20");
    check(split_dflash2_min_tap_il(q4_taps.data(), q4_taps.size(), false, kNLayers) == 19,
          "Q4 taps output min_il == 19");

    constexpr std::array<int, 3> unsorted_taps = {35, 19, 27};
    check(split_dflash2_min_tap_il(unsorted_taps.data(), unsorted_taps.size(), true, kNLayers) == 20,
          "unsorted taps block-input min_il == 20");
    check(split_dflash2_min_tap_il(unsorted_taps.data(), unsorted_taps.size(), false, kNLayers) == 19,
          "unsorted taps output min_il == 19");

    constexpr std::array<int, 1> tap39 = {39};
    check(split_dflash2_min_tap_il(tap39.data(), tap39.size(), true, kNLayers) == -1,
          "tap==39 with block-input -> -1 (il=40 out of range)");
    check(split_dflash2_min_tap_il(tap39.data(), tap39.size(), false, kNLayers) == 39,
          "tap==39 with output -> 39");

    constexpr std::array<int, 1> tap40 = {40};
    check(split_dflash2_min_tap_il(tap40.data(), tap40.size(), false, kNLayers) == -1,
          "tap==40 -> -1");
    check(split_dflash2_min_tap_il(neg_taps.data(), neg_taps.size(), true, kNLayers) == -1,
          "negative tap -> -1");
    check(split_dflash2_min_tap_il(nullptr, 5, true, kNLayers) == -1, "nullptr -> -1");
    check(split_dflash2_min_tap_il(q4_taps.data(), 0, true, kNLayers) == -1, "empty -> -1");
    check(split_dflash2_min_tap_il(q4_taps.data(), q4_taps.size(), true, 0) == -1, "n_layer==0 -> -1");
}

void test_auto_stage_most() {
    using namespace strata::poly;

    constexpr int kNLayers = 40;
    constexpr int kKeepLo = 20;
    constexpr int kKeepHi = 40;

    // Baseline (keep_lo == 0 && keep_hi == 0) and non-tail loop keep_hi < n_layer stay byte-identical.
    check(split_dflash2_auto_stage_most(1, 2, kNLayers, 0, 0) == 38, "baseline 2-card d=1 == 38");
    check(split_dflash2_auto_stage_most(1, 4, kNLayers, 0, 0) == 34, "baseline 4-card d=1 == 34");
    check(split_dflash2_auto_stage_most(2, 4, kNLayers, 0, 0) == 36, "baseline 4-card d=2 == 36");
    check(split_dflash2_auto_stage_most(3, 4, kNLayers, 0, 0) == 38, "baseline 4-card d=3 == 38");
    check(split_dflash2_auto_stage_most(1, 3, kNLayers, 10, 30) == 36, "non-tail loop keep_hi<n_layer untouched");

    // Tail-pinned [20, 40) across cards = 2, 3, 4.
    check(split_dflash2_auto_stage_most(1, 2, kNLayers, kKeepLo, kKeepHi) == 38, "2-card tail-pinned d=1 == 38");
    check(split_dflash2_auto_stage_most(1, 3, kNLayers, kKeepLo, kKeepHi) == 19, "3-card tail-pinned d=1 == 19");
    check(split_dflash2_auto_stage_most(2, 3, kNLayers, kKeepLo, kKeepHi) == 38, "3-card tail-pinned d=2 == 38");
    check(split_dflash2_auto_stage_most(1, 4, kNLayers, kKeepLo, kKeepHi) == 18, "4-card tail-pinned d=1 == 18");
    check(split_dflash2_auto_stage_most(2, 4, kNLayers, kKeepLo, kKeepHi) == 19, "4-card tail-pinned d=2 == 19");
    check(split_dflash2_auto_stage_most(3, 4, kNLayers, kKeepLo, kKeepHi) == 38, "4-card tail-pinned d=3 == 38");

    // Simulate layer_starts("auto") across cards = 2, 3, 4 (uniform + extreme asymmetric VRAM ratios).
    auto simulate_auto = [&](const std::vector<double>& room, int keep_lo, int keep_hi) -> std::vector<int> {
        const int cards = static_cast<int>(room.size());
        std::vector<double> before(static_cast<size_t>(kNLayers) + 1, 0.0);
        for (int il = 0; il < kNLayers; ++il) before[static_cast<size_t>(il) + 1] = before[static_cast<size_t>(il)] + 1.0;
        double all_room = 0.0;
        for (double r : room) all_room += r;
        const auto inside = [&](int il) { return il > keep_lo && il < keep_hi; };

        std::vector<int> starts{0};
        double share = 0.0;
        for (int d = 1; d < cards; ++d) {
            share += room[static_cast<size_t>(d - 1)] / all_room;
            int il = starts.back() + 1;
            const int most = split_dflash2_auto_stage_most(d, cards, kNLayers, keep_lo, keep_hi);
            while (il < most && before[static_cast<size_t>(il)] < share * before[static_cast<size_t>(kNLayers)]) ++il;
            if (inside(il)) {
                const double want = share * before[static_cast<size_t>(kNLayers)];
                const bool lo_ok = keep_lo > starts.back();
                const bool hi_ok = keep_hi <= most;
                check(lo_ok || hi_ok, "simulated tail-pinned auto-split must never throw/collide");
                il = !hi_ok || (lo_ok && want - before[static_cast<size_t>(keep_lo)] <=
                                             before[static_cast<size_t>(keep_hi)] - want)
                         ? keep_lo
                         : keep_hi;
            }
            starts.push_back(il);
        }
        return starts;
    };

    const std::vector<std::vector<double>> layouts = {
        {24.0, 20.0},              // 2x24 GB (Stage 1 minus head -> natural il=22 -> snaps to 20)
        {16.0, 24.0},              // 2-card Stage 1 bigger (natural il=16 <= 20)
        {24.0, 24.0, 20.0},        // 3x24 GB uniform
        {96.0, 24.0, 20.0},        // 3-card extreme asymmetric (GPU 0 huge)
        {24.0, 24.0, 24.0, 20.0},  // 4x24 GB uniform
        {96.0, 48.0, 24.0, 20.0},  // 4-card extreme asymmetric
    };
    for (const auto& room : layouts) {
        const auto s = simulate_auto(room, kKeepLo, kKeepHi);
        check(s.size() == room.size(), "auto-split produces one start per card");
        check(s.front() == 0, "stage 0 starts at layer 0");
        for (size_t i = 1; i < s.size(); ++i) {
            check(s[i] > s[i - 1], "stage starts strictly rise with no collision");
        }
        check(s.back() <= kKeepLo, "final stage starts at <= 20 (covers all Q4 taps [20..36])");
    }
}

}  // namespace

int main() {
    test_parse_env();
    test_override_and_enabled();
    test_stage_ok();
    test_taps_local();
    test_early_commit_ok();
    test_parse_tap_layers_json();
    test_read_tap_layers_file();
    test_use_block_input_and_min_tap_il();
    test_auto_stage_most();
    if (g_fails != 0) {
        std::fprintf(stderr, "poly_split_dflash2_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("poly_split_dflash2_test: PASS\n");
    return 0;
}
