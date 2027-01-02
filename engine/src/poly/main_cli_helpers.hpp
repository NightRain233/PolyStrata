// src/poly/main_cli_helpers.hpp - Non-hot-path telemetry, protocol parsing,
// session-identity, and process/CLI helpers split out of main.cpp.
#pragma once

#include "grammar.hpp"

#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace strata::poly {
class Engine;
struct Decision;
struct HostKvCacheStats;
struct ImageMeta;
struct PleTableStats;
struct Sampling;
struct ServeLogprobsReq;
struct Stats;
struct ThinkBudgetConfig;
struct TtraceDecodeWindow;
struct TtraceStepSample;
}  // namespace strata::poly

namespace strata::poly::cli {

struct GenGrammarReq {
    std::string gid;
    strata::poly::GrammarTrigger trig;
    int64_t replay_tokens = 0;
    bool enabled() const { return !gid.empty(); }
};

bool is_fatal_gpu_exception(const std::exception& e) noexcept;
[[noreturn]] void exit_poly_fatal_gpu(const char* what);

std::string format_reader_metrics_tail(const strata::poly::PleTableStats& ple,
                                       const strata::poly::HostKvCacheStats& hk);
std::string reader_metrics_tail(strata::poly::Engine& engine, bool allow_sync = true);

int64_t unix_ms_now();

void emit_ttrace_stats(const char* kind, int64_t ts_ms, double dur_ms, const strata::poly::Stats& cur,
                       const strata::poly::Stats& prev, const char* extra_fields);
void emit_dispatch_summary(strata::poly::Engine& engine, int batch_slots);
std::string format_decode_window_v2_tail(const strata::poly::TtraceDecodeWindow& win, double wms,
                                         const std::string& req_id = {});
void emit_slow_step_if_needed(const strata::poly::Engine& engine, double slow_step_ms, const char* mode,
                              const strata::poly::TtraceStepSample& s,
                              const strata::poly::Stats& st_before,
                              int active_slots, int rows, int tokens_out,
                              const std::string& req_id,
                              const std::vector<std::string>& req_ids = {});

bool parse_gen(const std::string& line, long long& max_new, strata::poly::Sampling& s, int32_t& pad, int64_t& turn_at,
               int64_t& prefix_at, std::string& pictures, std::vector<int32_t>& ids, bool& prefill_only,
               bool& ephemeral, std::vector<uint64_t>& img_keys, int& req_cvec, std::vector<int64_t>& extra_marks,
               GenGrammarReq& gram, strata::poly::ThinkBudgetConfig& think_cfg, strata::poly::Decision& decision,
               int vocab, const std::vector<int32_t>* bin_ids = nullptr,
               bool* co_wait = nullptr, bool* no_preempt = nullptr, std::string* req_id = nullptr,
               bool* commit_end = nullptr, bool* is_bg = nullptr, std::string* pos3d_spec = nullptr,
               bool* ul_wave = nullptr, int64_t* pen_from = nullptr,
               strata::poly::ServeLogprobsReq* lp_req = nullptr);

std::string parse_probe_prefix(const std::string& line, int32_t& pad, std::vector<strata::poly::ImageMeta>& metas,
                               std::vector<int32_t>& ids, const std::vector<int32_t>* bin_ids = nullptr,
                               std::string* pos3d_spec = nullptr);

uint64_t session_binds(const strata::poly::Engine& engine);
uint64_t shared_prefix_binds_for(const strata::poly::Engine& engine);
uint64_t prefix_file_key(uint64_t binds, const int32_t* tokens, int64_t at);
std::string prefix_filename(uint64_t key);
bool is_pid_alive(unsigned long pid);

void print_top(const float* logits, int n_vocab, int n);
void no_power_throttling();
void on_terminate();

}  // namespace strata::poly::cli
