#pragma once

#include <cstddef>
#include <cstring>

namespace strata::poly {

constexpr int kQwen4HkDefaultRows = 32;
constexpr int kQwen4HkAutoPrefillRows = 128;
constexpr int kQwen4HkMaxPrefillRows = 256;

constexpr int kQwen4HkDefaultBypass = 512;
constexpr int kQwen4HkAutoBypass = 1024;
constexpr int kQwen4HkMinBypass = 512;
constexpr int kQwen4HkMaxBypass = 4096;
constexpr int kQwen4HkAimdRecoverStreak = 2;

// Parse opt-in STRATA_QWEN4_HK_PREFILL_ROWS env var (default OFF = kQwen4HkDefaultRows = 32):
//   - unset / "" / "0" / "off" / "false": 32 (default OFF)
//   - "1" / "on" / "auto" / "true": 128 (auto prefill batch rows)
//   - explicit integer: 0 -> 32, 1 -> 128, 2..31 -> 32, 32..256 -> exact value, > 256 -> 256
//   - invalid / unknown / overlong values: fail safe to 32
inline int parse_qwen4_hk_prefill_rows_env(const char* raw) noexcept {
    if (!raw) return kQwen4HkDefaultRows;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw;
    while (*end != '\0') ++end;
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 32) return kQwen4HkDefaultRows;

    char buf[32];
    bool all_digits = true;
    for (size_t i = 0; i < len; ++i) {
        const char c = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
        buf[i] = c;
        if (c < '0' || c > '9') all_digits = false;
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "false") == 0) {
        return kQwen4HkDefaultRows;
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "auto") == 0 ||
        std::strcmp(buf, "true") == 0) {
        return kQwen4HkAutoPrefillRows;
    }
    if (all_digits) {
        int val = 0;
        for (size_t i = 0; i < len; ++i) {
            const int digit = buf[i] - '0';
            if (val > kQwen4HkMaxPrefillRows) {
                val = kQwen4HkMaxPrefillRows;
                break;
            }
            val = val * 10 + digit;
        }
        if (val <= 0) return kQwen4HkDefaultRows;
        if (val == 1) return kQwen4HkAutoPrefillRows;
        if (val < kQwen4HkDefaultRows) return kQwen4HkDefaultRows;
        if (val > kQwen4HkMaxPrefillRows) return kQwen4HkMaxPrefillRows;
        return val;
    }
    return kQwen4HkDefaultRows;
}

constexpr int resolve_qwen4_hk_step_rows(bool in_read, int prefill_rows_cap, int m,
                                         int default_rows = kQwen4HkDefaultRows) noexcept {
    if (m <= 0) return 0;
    const int cap = (in_read && prefill_rows_cap > default_rows) ? prefill_rows_cap : default_rows;
    return m < cap ? m : cap;
}

constexpr size_t qwen4_hk_miss_cap(int alloc_rows, int qsa_sel_cap) noexcept {
    if (alloc_rows <= 0 || qsa_sel_cap <= 0) return 0;
    return static_cast<size_t>(alloc_rows) * static_cast<size_t>(qsa_sel_cap / 4 + 2);
}

// Parse opt-in STRATA_QWEN4_HK_BYPASS env var (default OFF = default_bypass, normally kQwen4HkDefaultBypass = 512):
//   - unset / "" / "0" / "off" / "false": default_bypass
//   - "1" / "on" / "auto" / "true": 1024 (kQwen4HkAutoBypass)
//   - explicit integer: 0 -> default_bypass, 1 -> 1024, 2..511 -> 512, 512..4096 -> exact value, > 4096 -> 4096
//   - invalid / unknown / overlong values: fail safe to default_bypass
inline int parse_qwen4_hk_bypass_env(const char* raw, int default_bypass = kQwen4HkDefaultBypass) noexcept {
    if (!raw) return default_bypass;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw;
    while (*end != '\0') ++end;
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 32) return default_bypass;

    char buf[32];
    bool all_digits = true;
    for (size_t i = 0; i < len; ++i) {
        const char c = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
        buf[i] = c;
        if (c < '0' || c > '9') all_digits = false;
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "false") == 0) {
        return default_bypass;
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "auto") == 0 ||
        std::strcmp(buf, "true") == 0) {
        return kQwen4HkAutoBypass;
    }
    if (all_digits) {
        int val = 0;
        for (size_t i = 0; i < len; ++i) {
            const int digit = buf[i] - '0';
            if (val > kQwen4HkMaxBypass) {
                val = kQwen4HkMaxBypass;
                break;
            }
            val = val * 10 + digit;
        }
        if (val <= 0) return default_bypass;
        if (val == 1) return kQwen4HkAutoBypass;
        if (val < kQwen4HkMinBypass) return kQwen4HkMinBypass;
        if (val > kQwen4HkMaxBypass) return kQwen4HkMaxBypass;
        return val;
    }
    return default_bypass;
}

struct Qwen4HkAimdState {
    int cur_step = kQwen4HkDefaultRows;
    int step_cap = kQwen4HkDefaultRows;
    int low_pressure_streak = 0;

    static constexpr Qwen4HkAimdState init(bool in_read, int prefill_rows_cap, int max_rows,
                                           int default_rows = kQwen4HkDefaultRows) noexcept {
        const int cap = resolve_qwen4_hk_step_rows(in_read, prefill_rows_cap, max_rows, default_rows);
        return Qwen4HkAimdState{cap, cap, 0};
    }

    constexpr void on_overflow(int sm) noexcept {
        const int half = sm / 2;
        cur_step = half > 1 ? half : 1;
        low_pressure_streak = 0;
    }

    constexpr void on_success(int sm, int used_bypass, int bypass) noexcept {
        if (cur_step >= step_cap) {
            cur_step = step_cap;
            low_pressure_streak = 0;
            return;
        }
        const int low_thresh = bypass > 0 ? (bypass / 4) : 0;
        if (used_bypass < 0 || used_bypass > low_thresh) {
            low_pressure_streak = 0;
            return;
        }
        if (sm < cur_step) {
            // Low-pressure short chunk tail: neither advances nor wipes recovery progress.
            return;
        }
        ++low_pressure_streak;
        if (low_pressure_streak >= kQwen4HkAimdRecoverStreak) {
            const int doubled = cur_step <= (step_cap / 2) ? (cur_step * 2) : step_cap;
            cur_step = doubled < step_cap ? doubled : step_cap;
            low_pressure_streak = 0;
        }
    }
};

}  // namespace strata::poly
