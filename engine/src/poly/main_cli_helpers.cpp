// src/poly/main_cli_helpers.cpp - Non-hot-path telemetry, protocol parsing,
// session-identity, and process/CLI helpers split out of main.cpp.
#include "main_cli_helpers.hpp"

#include "cli_options.hpp"
#include "decision.hpp"
#include "engine.hpp"
#include "omni_wire.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "serve_logprobs.hpp"
#include "think_budget.hpp"
#include "ttrace.hpp"
#include "vision_pictures.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <signal.h>
#endif

#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace strata::poly::cli {

using strata::poly::Engine;
using strata::poly::Sampling;
using strata::poly::ThinkBudgetConfig;
using strata::poly::parse_extra_marks;
using strata::poly::parse_img_keys;
using strata::poly::parse_logit_bias;
using strata::poly::parse_think_id_list;

bool is_fatal_gpu_exception(const std::exception& e) noexcept {
    return dynamic_cast<const strata::poly::FatalGpuError*>(&e) != nullptr ||
           strata::poly::is_fatal_gpu_error_message(e.what());
}

[[noreturn]] void exit_poly_fatal_gpu(const char* what) {
    std::string clean = (what && *what) ? what : "unknown error";
    for (char& c : clean) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    std::fprintf(stderr, "strata serve: fatal GPU error (%s): the engine ends so that the server can start it again\n",
                 clean.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", clean.c_str());
    std::fflush(stdout);
    std::_Exit(3);
}

std::string format_reader_metrics_tail(const strata::poly::PleTableStats& ple,
                                       const strata::poly::HostKvCacheStats& hk) {
    std::string tail;
    char buf[256];
    if (ple.active) {
        std::snprintf(buf, sizeof(buf),
                      " ple_rows=%llu ple_hits=%llu ple_reads=%llu ple_bytes=%llu ple_wait_ms=%.1f",
                      (unsigned long long) ple.requests, (unsigned long long) ple.cache_hits,
                      (unsigned long long) ple.reads, (unsigned long long) ple.bytes, ple.wait_ms);
        tail += buf;
    }
    if (hk.active && hk.calls > 0) {
        std::snprintf(buf, sizeof(buf),
                      " hk_calls=%llu hk_missed=%llu hk_bypassed=%llu hk_sel_max=%d",
                      (unsigned long long) hk.calls, (unsigned long long) hk.missed,
                      (unsigned long long) hk.bypassed, hk.selected_max);
        tail += buf;
    }
    return tail;
}

std::string reader_metrics_tail(Engine& engine, bool allow_sync) {
    return format_reader_metrics_tail(engine.ple_table_stats(), engine.host_kv_cache_stats(allow_sync));
}

int64_t unix_ms_now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void emit_ttrace_stats(const char* kind, int64_t ts_ms, double dur_ms, const strata::poly::Stats& cur,
                       const strata::poly::Stats& prev, const char* extra_fields) {
    const int64_t gpu_exp = std::max<int64_t>(0, cur.gpu_experts - prev.gpu_experts);
    const int64_t cpu_exp = std::max<int64_t>(0, cur.cpu_experts - prev.cpu_experts);
    const int64_t tmac_exp = std::max<int64_t>(0, cur.tmac_cpu_experts - prev.tmac_cpu_experts);
    const int64_t b_cached = std::max<int64_t>(0, cur.batch_cached - prev.batch_cached);
    const int64_t b_staged = std::max<int64_t>(0, cur.batch_staged - prev.batch_staged);
    const int64_t swapped = std::max<int64_t>(0, cur.swapped_experts - prev.swapped_experts);
    const int64_t a_sent = std::max<int64_t>(0, cur.ahead_sent - prev.ahead_sent);
    const int64_t a_used = std::max<int64_t>(0, cur.ahead_used - prev.ahead_used);
    const int64_t htod_b = std::max<int64_t>(0, cur.htod_bytes - prev.htod_bytes);
    const int64_t htod_n = std::max<int64_t>(0, cur.htod_count - prev.htod_count);
    const int64_t def_exp = std::max<int64_t>(0, cur.deferred_experts - prev.deferred_experts);
    const int64_t mb_serves = std::max<int64_t>(0, cur.multi_bell_serves - prev.multi_bell_serves);
    const int64_t mb_def = std::max<int64_t>(0, cur.multi_bell_deferred - prev.multi_bell_deferred);
    const int64_t g_hits = std::max<int64_t>(0, cur.graph_hits - prev.graph_hits);
    const int64_t g_rebuilds = std::max<int64_t>(0, cur.graph_rebuilds - prev.graph_rebuilds);
    const double cpu_ms = std::max(0.0, cur.cpu_ms - prev.cpu_ms);
    char warm[64] = {};
    if (cur.warm_pin_swaps != prev.warm_pin_swaps)
        std::snprintf(warm, sizeof(warm), ",\"warm_pin_swaps\":%lld", (long long) (cur.warm_pin_swaps - prev.warm_pin_swaps));
    const double rw_ms = std::max(0.0, cur.route_wait_ms - prev.route_wait_ms);
    const double sw_ms = std::max(0.0, cur.stage_wait_ms - prev.stage_wait_ms);
    std::printf(
        "TTRACE {\"kind\":\"%s\",\"ts_ms\":%lld,\"dur_ms\":%.2f,"
        "\"gpu_experts\":%lld,\"cpu_experts\":%lld,\"tmac_cpu_experts\":%lld,"
        "\"batch_cached\":%lld,\"batch_staged\":%lld,\"swapped_experts\":%lld,"
        "\"ahead_sent\":%lld,\"ahead_used\":%lld,\"htod_bytes\":%lld,\"htod_count\":%lld,"
        "\"deferred_experts\":%lld,\"multi_bell_serves\":%lld,\"multi_bell_deferred\":%lld,"
        "\"graph_hits\":%lld,\"graph_rebuilds\":%lld,"
        "\"cpu_ms\":%.2f,\"route_wait_ms\":%.2f,\"stage_wait_ms\":%.2f%s%s%s}\n",
        kind, (long long) ts_ms, dur_ms, (long long) gpu_exp, (long long) cpu_exp, (long long) tmac_exp,
        (long long) b_cached, (long long) b_staged, (long long) swapped, (long long) a_sent, (long long) a_used,
        (long long) htod_b, (long long) htod_n, (long long) def_exp, (long long) mb_serves, (long long) mb_def,
        (long long) g_hits, (long long) g_rebuilds, cpu_ms, rw_ms, sw_ms, warm,
        (extra_fields && *extra_fields) ? "," : "", extra_fields ? extra_fields : "");
}

void emit_dispatch_summary(Engine& engine, int batch_slots) {
    const strata::poly::DispatchSummary ds = engine.collect_dispatch_summary(batch_slots);
    const std::string line = strata::poly::format_dispatch_summary_json(ds, unix_ms_now());
    std::printf("TTRACE %s\n", line.c_str());
    std::fflush(stdout);
}

std::string format_decode_window_v2_tail(const strata::poly::TtraceDecodeWindow& win, double wms,
                                         const std::string& req_id) {
    const strata::poly::ProcessMemoryMib mem = strata::poly::sample_process_memory_mib();
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "\"step_ms_max\":%.2f,\"step_ms_p95\":%.2f,"
                  "\"draft_ms\":%.2f,\"verify_ms\":%.2f,\"commit_ms\":%.2f,"
                  "\"host_gap_ms\":%.2f,\"rss_mib\":%.1f,\"swap_used_mib\":%.1f",
                  win.step_ms_max(), win.step_ms_p95(), win.draft_ms, win.verify_ms, win.commit_ms,
                  win.window_host_gap_ms(wms), mem.rss_mib, mem.swap_used_mib);
    std::string out = buf;
    const std::string rid = strata::poly::format_req_id_fields(req_id, win.req_ids);
    if (!rid.empty()) {
        out.push_back(',');
        out += rid;
    }
    return out;
}

void emit_slow_step_if_needed(const Engine& engine, double slow_step_ms, const char* mode,
                              const strata::poly::TtraceStepSample& s,
                              const strata::poly::Stats& st_before,
                              int active_slots, int rows, int tokens_out,
                              const std::string& req_id,
                              const std::vector<std::string>& req_ids) {
    if (slow_step_ms <= 0.0 || s.total_ms < slow_step_ms) return;
    const strata::poly::Stats st_after = engine.stats();
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "\"mode\":\"%s\",\"exec_ms\":%.2f,\"draft_ms\":%.2f,\"verify_ms\":%.2f,"
                  "\"commit_ms\":%.2f,\"host_gap_ms\":%.2f,\"active_slots\":%d,\"rows\":%d,\"tokens\":%d",
                  mode, s.exec_ms, s.draft_ms, s.verify_ms, s.commit_ms, s.host_gap_ms(),
                  active_slots, rows, tokens_out);
    std::string extra = buf;
    const std::string rid = strata::poly::format_req_id_fields(req_id, req_ids);
    if (!rid.empty()) {
        extra.push_back(',');
        extra += rid;
    }
    emit_ttrace_stats("slow_step", unix_ms_now(), s.total_ms, st_after, st_before, extra.c_str());
    std::fflush(stdout);
}

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  turn_at is the place in the ids
// where the prompt's last turn begins (the server knows the template's turn tokens): a checkpoint goes there.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, int64_t& turn_at,
               int64_t& prefix_at, std::string& pictures, std::vector<int32_t>& ids, bool& prefill_only,
               bool& ephemeral, std::vector<uint64_t>& img_keys, int& req_cvec, std::vector<int64_t>& extra_marks,
               GenGrammarReq& gram, ThinkBudgetConfig& think_cfg, strata::poly::Decision& decision, int vocab,
               const std::vector<int32_t>* bin_ids,
               bool* co_wait, bool* no_preempt, std::string* req_id,
               bool* commit_end, bool* is_bg, std::string* pos3d_spec,
               bool* ul_wave, int64_t* pen_from, strata::poly::ServeLogprobsReq* lp_req) {
    req_cvec = 1;   // a loaded control vector is on unless a request says cvec=0
    if (co_wait) *co_wait = false;
    if (no_preempt) *no_preempt = false;
    if (req_id) req_id->clear();
    if (commit_end) *commit_end = false;
    if (is_bg) *is_bg = false;
    if (pos3d_spec) pos3d_spec->clear();
    if (ul_wave) *ul_wave = false;
    if (pen_from) *pen_from = -1;
    if (lp_req) lp_req->clear();
    bool saw_logprobs = false;
    bool saw_allowed = false;
    const bool geni = line.rfind("GENI ", 0) == 0;
    prefill_only = false;
    ephemeral = false;
    img_keys.clear();
    extra_marks.clear();
    s.logit_bias.clear();
    gram = GenGrammarReq{};
    think_cfg = ThinkBudgetConfig{};
    bool saw_think_soft_tail_max = false;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    pad = -1;
    turn_at = -1;
    prefix_at = -1;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "pen_from") {
            int64_t pf = -1;
            if (!strata::poly::parse_pen_from(v, pf)) return false;
            if (pen_from) *pen_from = pf;
        }
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
        else if (key == "prefix_at") {
            char* end = nullptr;
            const long long pos = std::strtoll(v, &end, 10);
            if (end == v || *end != '\0' || pos < 0) return false;
            prefix_at = pos;
        }
        else if (key == "extra_marks") {
            if (!extra_marks.empty() || !parse_extra_marks(v, extra_marks)) return false;
        }
        else if (key == "prefill") prefill_only = std::atoi(v) != 0;
        else if (key == "ephemeral") ephemeral = std::atoi(v) != 0;
        else if (key == "cvec") req_cvec = std::atoi(v) != 0 ? 1 : 0;
        else if (key == "img_keys") {
            if (!parse_img_keys(v, img_keys)) img_keys.clear();
        } else if (key == "pos3d") {
            if (*v == '\0') return false;
            if (pos3d_spec) *pos3d_spec = v;
        } else if (key == "decision_stable") {
            if (decision.stable || std::strcmp(v, "1")) return false;
            decision.stable = true;
        } else if (key == "decision_kv") {
            if (decision.cache || (std::strcmp(v, "1") && std::strcmp(v, "2"))) return false;
            decision.cache = v[0] - '0';
        } else if (key == "decision_ids") {
            if (!decision.parse(v, tok.data() + tok.size(), vocab)) return false;
        } else if (key == "logit_bias") {
            if (!parse_logit_bias(v, s.logit_bias)) return false;
        } else if (key == "grammar") {
            if (*v == '\0') return false;
            gram.gid = v;
        } else if (key == "gtrig") {
            if (!parse_gtrig(v, gram.trig.open_id, gram.trig.end_id)) return false;
        } else if (key == "gban") {
            if (!parse_ids(v, gram.trig.ban_while_thinking)) return false;
        } else if (key == "gtool") {
            if (!parse_gtool(v, gram.trig.tool_open_id, gram.trig.tool_close_id)) return false;
        } else if (key == "greplay") {
            if (!std::isdigit((unsigned char) *v)) return false;
            errno = 0;
            char* end = nullptr;
            const long long rv = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || rv < 0) return false;
            gram.replay_tokens = rv;
        } else if (key == "think_budget") {
            errno = 0;
            char* end = nullptr;
            const long long bv = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || bv < INT_MIN || bv > INT_MAX) return false;
            think_cfg.budget = (int) bv;
        } else if (key == "think_end_ids") {
            if (!parse_think_id_list(v, think_cfg.end_ids)) return false;
        } else if (key == "think_inject_ids") {
            if (!parse_think_id_list(v, think_cfg.inject_ids)) return false;
        } else if (key == "think_open_ids") {
            if (!parse_think_id_list(v, think_cfg.open_ids)) return false;
        } else if (key == "think_initially_open") {
            if (!parse_bool_flag(v, think_cfg.initially_open)) return false;
        } else if (key == "think_soft_ratio") {
            char* end = nullptr;
            const float sr = std::strtof(v, &end);
            if (end == v || *end != '\0' || !std::isfinite(sr)) return false;
            think_cfg.soft_ratio = std::clamp(sr, 0.0f, 1.0f);
        } else if (key == "think_soft_bias") {
            char* end = nullptr;
            const float sb = std::strtof(v, &end);
            if (end == v || *end != '\0' || !std::isfinite(sb)) return false;
            think_cfg.soft_bias = std::clamp(sb, 0.0f, 100.0f);
        } else if (key == "think_soft_tail_max") {
            if (!std::isdigit((unsigned char) *v)) return false;
            errno = 0;
            char* end = nullptr;
            const long long tv = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || tv < 0 || tv > INT_MAX) return false;
            think_cfg.soft_tail_max_tokens = (int) tv;
            saw_think_soft_tail_max = true;
        } else if (key == "think_elapsed") {
            errno = 0;
            char* end = nullptr;
            const long long ev = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || ev < 0 || ev > INT_MAX) return false;
            think_cfg.initial_think_tokens = (int) ev;
        } else if (key == "think_end_match") {
            errno = 0;
            char* end = nullptr;
            const long long em = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || em < 0 || em > INT_MAX) return false;
            think_cfg.initial_end_match = (int) em;
        } else if (key == "think_open_match") {
            errno = 0;
            char* end = nullptr;
            const long long om = std::strtoll(v, &end, 10);
            if (errno == ERANGE || end == v || *end != '\0' || om < 0 || om > INT_MAX) return false;
            think_cfg.initial_open_match = (int) om;
        } else if (key == "co_wait") {
            if (co_wait) *co_wait = std::atoi(v) != 0;
        } else if (key == "no_preempt") {
            if (no_preempt) *no_preempt = std::atoi(v) != 0;
        } else if (key == "ul_wave") {
            if (ul_wave) *ul_wave = std::atoi(v) != 0;
        } else if (key == "bg") {
            if (std::strcmp(v, "0") == 0) {
                if (is_bg) *is_bg = false;
            } else if (std::strcmp(v, "1") == 0) {
                if (is_bg) *is_bg = true;
            } else {
                return false;
            }
        } else if (key == "req_id") {
            if (!strata::poly::is_valid_ttrace_req_id(v)) return false;
            if (req_id) *req_id = v;
        } else if (key == "commit_end") {
            if (std::strcmp(v, "0") == 0) {
                if (commit_end) *commit_end = false;
            } else if (std::strcmp(v, "1") == 0) {
                if (commit_end) *commit_end = true;
            } else {
                return false;
            }
        } else if (key == "logprobs") {
            int parsed_k = -1;
            if (saw_logprobs || !strata::poly::parse_logprobs_k(v, parsed_k)) return false;
            saw_logprobs = true;
            if (lp_req) lp_req->top_k = parsed_k;
        } else if (key == "allowed") {
            std::vector<int32_t> parsed_allowed;
            if (saw_allowed || !strata::poly::parse_allowed_ids(v, parsed_allowed)) return false;
            saw_allowed = true;
            if (lp_req) lp_req->allowed = std::move(parsed_allowed);
        }
        // other keys belong to the other engine and are skipped
    }
    if (!saw_think_soft_tail_max && think_cfg.budget >= 0) {
        static const int env_think_tail_max =
            strata::poly::parse_think_tail_max_env(strata::poly::env::env_str("STRATA_NATIVE_THINK_BUDGET_TAIL_MAX"));
        think_cfg.soft_tail_max_tokens = env_think_tail_max;
    }
    if (!geni && pos3d_spec) pos3d_spec->clear();
    if (ephemeral && !prefill_only) return false;
    if (commit_end && *commit_end && (!prefill_only || ephemeral)) return false;
    if (prefill_only ? (max_new != 0 || geni) : max_new < 1) return false;
    pictures.clear();
    if (bin_ids && !bin_ids->empty()) {
        while (*p == ' ') ++p;
        if (geni) {
            const char* end = p;
            while (*end != '\0' && *end != ' ') ++end;
            if (end == p || pad < 0) return false;
            pictures.assign(p, (size_t) (end - p));
            p = const_cast<char*>(end);
            while (*p == ' ') ++p;
        }
        if (*p != '\0') return false;
        ids = *bin_ids;
        return !ids.empty();
    }
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

// PROBE_PREFIX [image_pad=<pad>] [img_meta=<n>:<nx>:<key16>[,...]] [pos3d=<spec>] (<id,id,...> | bin=<N>)
std::string parse_probe_prefix(const std::string& line, int32_t& pad, std::vector<strata::poly::ImageMeta>& metas,
                               std::vector<int32_t>& ids, const std::vector<int32_t>* bin_ids,
                               std::string* pos3d_spec) {
    return strata::poly::parse_probe_prefix_impl(line, pad, metas, ids, bin_ids, parse_ids, pos3d_spec);
}

// What binds a session file to the model and options that wrote it: engine version, the model files' edges (their
// size and first and last 64 KB, read from where the engine has them mapped) and what decides the bytes of a row and
// of a state.  A change in the middle of a model file that keeps its size is not seen.
uint64_t session_binds(const Engine& engine) {
    strata::core::SessionIdentityBuilder b(0x504f4c5953455353ull);
    b.str("engine", STRATA_VERSION);
    for (const auto& id : engine.model_identities()) {
        b.u64("size", id.size);
        b.bytes("head", id.head, id.edge);
        b.bytes("tail", id.tail, id.edge);
    }
    b.i64("kv", engine.kv_format());
    b.u64("row", engine.row_bytes());
    b.u64("state", engine.state_bytes());
    if (const std::string tag = engine.row_format_tag(); !tag.empty())
        b.str("row_fmt", tag);
    if (engine.checkpoint_packed())
        b.str("ckpt_dtype", strata::poly::checkpoint_dtype_name(engine.checkpoint_dtype()));
    return b.digest();
}

// Mix opt-in STRATA_POLY_SHARED_PREFIX_BIND (e.g. server.py digest of effort_position / reasoning_effort /
// chat template) into shared-prefix disk cache binds only. When unset, returns exact session_binds(engine).
uint64_t shared_prefix_binds_for(const Engine& engine) {
    const uint64_t base = session_binds(engine);
    const char* extra = strata::poly::env::env_nonempty_str("STRATA_POLY_SHARED_PREFIX_BIND");
    if (!extra) return base;
    strata::core::SessionIdentityBuilder b(0x504f4c5953504249ull);
    b.u64("base", base);
    b.str("bind", extra);
    return b.digest();
}

uint64_t prefix_file_key(uint64_t binds, const int32_t* tokens, int64_t at) {
    strata::core::SessionHasher h(0x5052454649583031ull);   // "PREFIX01"
    h.update(&binds, sizeof binds);
    const uint64_t count = (uint64_t) at;
    h.update(&count, sizeof count);
    if (at > 0) h.update(tokens, (size_t) at * sizeof(int32_t));
    return h.digest();
}

std::string prefix_filename(uint64_t key) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "prefix-%016llx.bin", (unsigned long long) key);
    return buf;
}

bool is_pid_alive(unsigned long pid) {
    if (pid == 0) return true;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    if (::kill((pid_t) pid, 0) == 0) return true;
    return errno == EPERM;
#endif
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    if (!logits || n_vocab <= 0 || n <= 0) return;
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    auto cmp = [logits](int a, int b) {
        const float la = logits[a], lb = logits[b];
        const bool fa = std::isfinite(la), fb = std::isfinite(lb);
        if (fa != fb) return fa;
        if (!fa) return a < b;
        return la != lb ? la > lb : a < b;
    };
    std::partial_sort(order.begin(), order.begin() + n, order.end(), cmp);
    const float top = logits[order[0]];
    double sum = 0.0;
    if (std::isfinite(top)) {
        for (int i = 0; i < n_vocab; ++i)
            if (std::isfinite(logits[i])) sum += std::exp((double) (logits[i] - top));
    }
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i) {
        const float v = logits[order[(size_t) i]];
        const double prob = (sum > 0.0 && std::isfinite(v)) ? std::exp((double) (v - top)) / sum : 0.0;
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], prob);
    }
    std::fprintf(stderr, "\n");
}

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

// An exception that nothing catches (on a thread other than main()'s, whose catch says what it was) ends the process
// through std::terminate, which writes nothing: the log of such an engine just stops.  The default handler aborts too.
void on_terminate() {
    std::string why = "std::terminate() without an exception";
    if (const std::exception_ptr e = std::current_exception()) {
        why = "an exception that nothing caught";
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            why += ": ";
            why += x.what();
        } catch (...) {
        }
    }
    std::fprintf(stderr, "strata-poly: %s; the engine ends\n", why.c_str());
    std::fflush(stderr);
    std::abort();
}

}  // namespace strata::poly::cli
