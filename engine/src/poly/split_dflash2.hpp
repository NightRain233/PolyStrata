// src/poly/split_dflash2.hpp - Pure-C++17 opt-in policy for local-tap DFlash2 external drafting on the
// final `--layer-split` stage (STRATA_POLY_SPLIT_DFLASH2=1, default OFF, CUDA/HIP solo only).
#pragma once

#include "poly_env.hpp"

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly {

/// Strict opt-in parser for STRATA_POLY_SPLIT_DFLASH2: enabled iff the value is literal "1".
constexpr bool parse_split_dflash2_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

namespace detail {

inline std::atomic<int>& split_dflash2_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

}  // namespace detail

/// Test override for STRATA_POLY_SPLIT_DFLASH2 (-1 = read env, 0 = force off, 1 = force on).
inline void split_dflash2_override(int mode) noexcept {
    detail::split_dflash2_override_ref().store(mode, std::memory_order_relaxed);
}

/// True when opt-in local-tap DFlash2 on the final `--layer-split` stage is enabled (default OFF).
/// Disabled on Metal and SYCL unless explicitly overridden for host unit tests.
inline bool split_dflash2_enabled() noexcept {
    const int ov = detail::split_dflash2_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static const bool env_on = []() noexcept {
        const char* raw = strata::poly::env::env_str("STRATA_POLY_SPLIT_DFLASH2");
        return raw && raw[0] == '1' && parse_split_dflash2_env(raw);
    }();
    return env_on;
#else
    return false;
#endif
}

/// Stage-level admission gate for Qwen4 external DFlash2 loading.
/// Single-card (`!is_split`) preserves baseline batch/hybrid gating verbatim.
/// Under `--layer-split` (`is_split`), requires opt-in, final stage (`!has_downstream_stage`, i.e. `end_ < 0`
/// during `Engine::load()` before `next_` is linked), and solo mode (`opt_batch == 0`).
constexpr bool split_dflash2_stage_ok(bool is_split, bool has_downstream_stage, bool opt_in_enabled,
                                      int opt_batch, bool hybrid_df2, bool want_batch_df2) noexcept {
    if (!is_split) return !(opt_batch > 0 && !hybrid_df2 && !want_batch_df2);
    return opt_in_enabled && !has_downstream_stage && opt_batch == 0;
}

/// Fail-closed locality validator: returns true iff every DFlash2 tap layer executes locally on `[lo_layer, hi_layer)`.
/// For block-input taps (`block_input == true`), target layer `t` is tapped at the input of layer `il = t + 1`.
constexpr bool split_dflash2_taps_local(const int* tap_layers, size_t n_taps, bool block_input,
                                        int lo_layer, int hi_layer, int n_layer) noexcept {
    if (tap_layers == nullptr || n_taps == 0 || lo_layer < 0 || hi_layer <= lo_layer || hi_layer > n_layer) {
        return false;
    }
    for (size_t i = 0; i < n_taps; ++i) {
        const int tap = tap_layers[i];
        if (tap < 0 || tap >= n_layer) return false;
        const int il = tap + (block_input ? 1 : 0);
        if (il < lo_layer || il >= hi_layer) return false;
    }
    return true;
}

/// Gate for recording Layer-36 `ev_df2_tap_` early-commit events during decode windows.
constexpr bool split_dflash2_early_commit_ok(bool is_split, bool has_next, bool opt_in_enabled) noexcept {
    if (!is_split) return !has_next;
    return opt_in_enabled && !has_next;
}

/// Extract the non-empty non-negative integer array for `"target_layer_ids"` strictly inside the
/// top-level `"dflash_config"` JSON object (matching `DFlash2Drafter::load()`, fail-closed on
/// missing `dflash_config` or malformed/empty input).
inline bool parse_dflash2_tap_layers_json(std::string_view json, std::vector<int>& out) noexcept {
    try {
        out.clear();
        const size_t n = json.size();
        auto is_ws = [](char c) noexcept {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        auto skip_ws = [&](size_t& p) noexcept {
            while (p < n && is_ws(json[p])) ++p;
        };
        auto read_string = [&](size_t& p, std::string_view& raw_body, bool& has_escape) noexcept -> bool {
            if (p >= n || json[p] != '"') return false;
            const size_t start = ++p;
            bool escaped = false;
            has_escape = false;
            while (p < n) {
                const char c = json[p++];
                if (escaped) {
                    escaped = false;
                    continue;
                }
                if (c == '\\') {
                    escaped = true;
                    has_escape = true;
                    continue;
                }
                if (c == '"') {
                    raw_body = json.substr(start, (p - 1) - start);
                    return true;
                }
            }
            return false;
        };

        size_t i = 0;
        skip_ws(i);
        if (i >= n || json[i] != '{') {
            out.clear();
            return false;
        }
        int brace_depth = 1;
        int bracket_depth = 0;
        bool in_dflash_config = false;
        ++i;

        while (i < n && brace_depth > 0) {
            skip_ws(i);
            if (i >= n) break;
            const char c = json[i];
            if (c == '"') {
                std::string_view tok;
                bool has_esc = false;
                if (!read_string(i, tok, has_esc)) {
                    out.clear();
                    return false;
                }
                size_t after = i;
                skip_ws(after);
                const bool is_key = (after < n && json[after] == ':');
                if (!is_key) continue;

                if (brace_depth == 1 && bracket_depth == 0 && !in_dflash_config && !has_esc &&
                    tok == "dflash_config") {
                    i = after + 1;
                    skip_ws(i);
                    if (i >= n || json[i] != '{') {
                        out.clear();
                        return false;
                    }
                    in_dflash_config = true;
                    ++brace_depth;
                    ++i;
                    continue;
                }
                if (in_dflash_config && brace_depth == 2 && bracket_depth == 0 && !has_esc &&
                    tok == "target_layer_ids") {
                    size_t p = after + 1;
                    skip_ws(p);
                    if (p >= n || json[p] != '[') {
                        out.clear();
                        return false;
                    }
                    ++p;
                    skip_ws(p);
                    if (p >= n || json[p] == ']') {
                        out.clear();
                        return false;
                    }
                    while (true) {
                        skip_ws(p);
                        if (p >= n || json[p] < '0' || json[p] > '9') {
                            out.clear();
                            return false;
                        }
                        if (json[p] == '0' && p + 1 < n && json[p + 1] >= '0' && json[p + 1] <= '9') {
                            out.clear();
                            return false;
                        }
                        long long val = 0;
                        while (p < n && json[p] >= '0' && json[p] <= '9') {
                            val = val * 10 + (json[p] - '0');
                            if (val > INT_MAX) {
                                out.clear();
                                return false;
                            }
                            ++p;
                        }
                        if (p < n && (json[p] == '.' || json[p] == 'e' || json[p] == 'E')) {
                            out.clear();
                            return false;
                        }
                        out.push_back(static_cast<int>(val));
                        skip_ws(p);
                        if (p >= n) {
                            out.clear();
                            return false;
                        }
                        if (json[p] == ',') {
                            ++p;
                            continue;
                        }
                        if (json[p] == ']') {
                            return !out.empty();
                        }
                        out.clear();
                        return false;
                    }
                }
                continue;
            }
            if (c == '{') {
                ++brace_depth;
                ++i;
            } else if (c == '}') {
                --brace_depth;
                if (in_dflash_config && brace_depth < 2) {
                    out.clear();
                    return false;
                }
                ++i;
            } else if (c == '[') {
                ++bracket_depth;
                ++i;
            } else if (c == ']') {
                if (bracket_depth <= 0) {
                    out.clear();
                    return false;
                }
                --bracket_depth;
                ++i;
            } else {
                ++i;
            }
        }
        out.clear();
        return false;
    } catch (...) {
        out.clear();
        return false;
    }
}

/// Read `"target_layer_ids"` from a DFlash2 drafter directory (`<dir>/config.json`) or `.safetensors` file
/// (`<parent>/config.json`). Returns false on missing/unreadable/malformed config.
inline bool read_dflash2_tap_layers(const std::string& draft_model_path, std::vector<int>& out) {
    out.clear();
    if (draft_model_path.empty()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cfg_path;
    if (fs::is_directory(draft_model_path, ec)) {
        cfg_path = fs::path(draft_model_path) / "config.json";
    } else {
        auto ends_ci = [](const std::string& s, const char* suf) noexcept {
            const size_t sl = std::char_traits<char>::length(suf);
            if (s.size() < sl) return false;
            for (size_t i = 0; i < sl; ++i) {
                unsigned char a = static_cast<unsigned char>(s[s.size() - sl + i]);
                unsigned char b = static_cast<unsigned char>(suf[i]);
                if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                if (a != b) return false;
            }
            return true;
        };
        if (!ends_ci(draft_model_path, ".safetensors")) return false;
        cfg_path = fs::path(draft_model_path).parent_path() / "config.json";
    }
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) return false;
    constexpr size_t kMaxConfigBytes = size_t(1) << 20;
    std::string text;
    char buf[4096];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        const size_t got = static_cast<size_t>(f.gcount());
        if (text.size() + got > kMaxConfigBytes) return false;
        text.append(buf, got);
        if (!f) break;
    }
    return parse_dflash2_tap_layers_json(text, out);
}

/// Resolve whether DFlash2 uses post-HC-mix block-input taps (`tap + 1`) vs legacy post-layer output taps.
/// Shared single source of truth for `Engine` (`open`/`load_shape`) and `Qwen4::load_block_drafter()`.
constexpr bool split_dflash2_use_block_input(const int* tap_layers, size_t n_taps, int n_layer,
                                             const char* env_tap) noexcept {
    if (tap_layers == nullptr || n_taps == 0 || n_layer <= 0) return false;
    bool can_block_input = true;
    for (size_t i = 0; i < n_taps; ++i) {
        if (tap_layers[i] < 0 || tap_layers[i] + 1 >= n_layer) {
            can_block_input = false;
            break;
        }
    }
    bool use_block_input = can_block_input;
    if (env_tap != nullptr && *env_tap != '\0') {
        const std::string_view v(env_tap);
        if (v == "output" || v == "0") {
            use_block_input = false;
        } else if (v == "block-input" || v == "block_input" || v == "block" || v == "1") {
            use_block_input = can_block_input;
        }
    }
    return use_block_input;
}

/// Minimum execution layer index `il = tap + (block_input ? 1 : 0)` across all DFlash2 taps,
/// or -1 if `tap_layers` is null/empty or any tap resolves outside `[0, n_layer)`.
constexpr int split_dflash2_min_tap_il(const int* tap_layers, size_t n_taps, bool block_input,
                                       int n_layer) noexcept {
    if (tap_layers == nullptr || n_taps == 0 || n_layer <= 0) return -1;
    int min_il = n_layer;
    for (size_t i = 0; i < n_taps; ++i) {
        const int tap = tap_layers[i];
        if (tap < 0 || tap >= n_layer) return -1;
        const int il = tap + (block_input ? 1 : 0);
        if (il < 0 || il >= n_layer) return -1;
        if (il < min_il) min_il = il;
    }
    return min_il < n_layer ? min_il : -1;
}

/// Upper bound on auto-split start layer for card `d` (`1 <= d < cards`) when tail-pinning `[keep_lo, n_layer)`
/// onto the final stage (`keep_hi == n_layer && keep_lo >= cards - 1`), ensuring earlier cards leave room for
/// subsequent stages to start strictly rising up to `<= keep_lo`. Preserves `n_layer - 2 * (cards - d)` verbatim
/// whenever tail-pinning is inactive.
constexpr int split_dflash2_auto_stage_most(int d, int cards, int n_layer, int keep_lo, int keep_hi) noexcept {
    const int base_most = n_layer - 2 * (cards - d);
    if (keep_hi == n_layer && keep_lo > 0 && keep_lo >= cards - 1 && d < cards - 1) {
        const int tail_cap = keep_lo - (cards - 1 - d);
        return tail_cap < base_most ? tail_cap : base_most;
    }
    return base_most;
}

}  // namespace strata::poly
