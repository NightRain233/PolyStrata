// src/poly/poly_env.hpp - centralized, dependency-free C++17 environment variable parsers for strata-poly.
//
// Compatible with NVCC, HIPCC, SYCL (icpx), AppleClang, GCC, and MSVC.
// Helper names intentionally match tools/settings_register.py CALL_RE so every
// STRATA_* read stays automatically tracked by the settings register.
#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::poly::env {

enum class BoolParse {
    NonZeroFirst,   ///< unset/empty -> def; otherwise v[0] != '0'
    OneFirst,       ///< unset/empty -> def; otherwise v[0] == '1'
    ExactOne,       ///< unset/empty -> def; otherwise strcmp(v, "1") == 0
    WordBool,       ///< unset/empty -> def; 1/on/true/yes -> true; 0/off/false/no -> false; other -> def
};

namespace detail {

inline constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline constexpr bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

inline bool ieq_literal(const char* s, const char* lower_lit) noexcept {
    if (!s || !lower_lit) return false;
    while (*s != '\0' && *lower_lit != '\0') {
        if (ascii_lower(*s) != *lower_lit) return false;
        ++s;
        ++lower_lit;
    }
    return *s == '\0' && *lower_lit == '\0';
}

inline bool only_trailing_space(const char* p) noexcept {
    while (*p != '\0') {
        if (!is_ascii_space(*p)) return false;
        ++p;
    }
    return true;
}

// IEEE-754 binary64 bit-pattern checks via volatile byte read: immune to -ffinite-math-only / -fp-model=fast.
inline uint64_t double_bits_opaque(double x) noexcept {
    static_assert(sizeof(double) == sizeof(uint64_t), "IEEE-754 binary64 expected");
    volatile double vx = x;
    const volatile unsigned char* p = reinterpret_cast<const volatile unsigned char*>(&vx);
    unsigned char buf[sizeof(uint64_t)];
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = p[i];
    uint64_t bits = 0;
    std::memcpy(&bits, buf, sizeof(bits));
    return bits;
}

inline bool is_ieee_nan_or_inf(double x) noexcept {
    return ((double_bits_opaque(x) >> 52) & 0x7FFu) == 0x7FFu;
}

inline bool is_ieee_inf(double x) noexcept {
    const uint64_t bits = double_bits_opaque(x);
    return ((bits >> 52) & 0x7FFu) == 0x7FFu && (bits & 0x000FFFFFFFFFFFFFULL) == 0ULL;
}

inline bool is_ieee_neg(double x) noexcept {
    return (double_bits_opaque(x) >> 63) != 0u;
}

inline bool starts_with_nan_or_inf_token(const char* v) noexcept {
    const char* p = v;
    while (is_ascii_space(*p)) ++p;
    if (*p == '+' || *p == '-') ++p;
    const char c0 = ascii_lower(*p);
    if (c0 == 'n') return ascii_lower(p[1]) == 'a' && ascii_lower(p[2]) == 'n';
    if (c0 == 'i') return ascii_lower(p[1]) == 'n' && ascii_lower(p[2]) == 'f';
    return false;
}

}  // namespace detail

/// Raw std::getenv lookup; returns nullptr if name is null or unset (may return "" if set to empty).
inline const char* env_str(const char* name) noexcept {
    if (!name) return nullptr;
    return std::getenv(name);
}

/// Non-empty environment string lookup; returns nullptr if name is null, unset, or empty ("").
inline const char* env_nonempty_str(const char* name) noexcept {
    const char* v = env_str(name);
    return (v && *v != '\0') ? v : nullptr;
}

/// Tri-state parser: -1 if unset or empty; 1 if case-insensitive 1/on/true/yes; 0 otherwise.
inline int env_tri(const char* name) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return -1;
    if (detail::ieq_literal(v, "1") || detail::ieq_literal(v, "on") ||
        detail::ieq_literal(v, "true") || detail::ieq_literal(v, "yes")) {
        return 1;
    }
    return 0;
}

/// Boolean flag parser with explicit default and exact parse mode.
/// - Unset or empty always returns `def`.
/// - BoolParse::NonZeroFirst: returns `v[0] != '0'`.
/// - BoolParse::OneFirst: returns `v[0] == '1'`.
/// - BoolParse::ExactOne: returns `v[0] == '1' && v[1] == '\0'`.
/// - BoolParse::WordBool: case-insensitive 1/on/true/yes -> true; 0/off/false/no -> false; unrecognized -> `def`.
inline bool env_flag_default(const char* name, bool def, BoolParse mode = BoolParse::NonZeroFirst) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    switch (mode) {
        case BoolParse::NonZeroFirst:
            return v[0] != '0';
        case BoolParse::OneFirst:
            return v[0] == '1';
        case BoolParse::ExactOne:
            return v[0] == '1' && v[1] == '\0';
        case BoolParse::WordBool:
            if (detail::ieq_literal(v, "1") || detail::ieq_literal(v, "on") ||
                detail::ieq_literal(v, "true") || detail::ieq_literal(v, "yes")) {
                return true;
            }
            if (detail::ieq_literal(v, "0") || detail::ieq_literal(v, "off") ||
                detail::ieq_literal(v, "false") || detail::ieq_literal(v, "no")) {
                return false;
            }
            return def;
    }
    return def;
}

/// Base-10 integer parser clamped to [lo, hi]. Returns `def` on unset, empty, or invalid/non-numeric input.
inline int env_int_clamped(const char* name, int def, int lo, int hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (end == v || !detail::only_trailing_space(end)) return def;
    if (parse_errno == ERANGE) {
        return parsed < 0 ? lo : hi;
    }
    if (parsed < static_cast<long>(lo)) return lo;
    if (parsed > static_cast<long>(hi)) return hi;
    return static_cast<int>(parsed);
}

/// Base-10 64-bit integer parser clamped to [lo, hi]. Returns `def` on unset, empty, or invalid/non-numeric input.
inline int64_t env_i64_clamped(const char* name, int64_t def, int64_t lo, int64_t hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (end == v || !detail::only_trailing_space(end)) return def;
    if (parse_errno == ERANGE) {
        return parsed < 0 ? lo : hi;
    }
    if (parsed < static_cast<long long>(lo)) return lo;
    if (parsed > static_cast<long long>(hi)) return hi;
    return static_cast<int64_t>(parsed);
}

/// Floating-point parser clamped to [lo, hi]. Returns `def` on unset, empty, NaN, literal inf, or invalid input.
inline float env_float_clamped(const char* name, float def, float lo, float hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    if (detail::starts_with_nan_or_inf_token(v)) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    const int parse_errno = errno;
    errno = saved_errno;
    if (end == v || !detail::only_trailing_space(end)) return def;
    if (detail::is_ieee_nan_or_inf(parsed)) {
        if (parse_errno == ERANGE && detail::is_ieee_inf(parsed)) return detail::is_ieee_neg(parsed) ? lo : hi;
        return def;
    }
    if (parsed < static_cast<double>(lo)) return lo;
    if (parsed > static_cast<double>(hi)) return hi;
    return static_cast<float>(parsed);
}

/// Legacy atoi-compatible base-10 integer parser clamped to [lo, hi].
/// Unset or empty returns `def`; non-empty parses leading digits (allowing suffixes like "5s" or "512M",
/// and treating non-numeric text like "off" as 0 before clamping, matching std::atoi).
inline int env_int_atoi_clamped(const char* name, int def, int lo, int hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    const long val = (end == v) ? 0L : parsed;
    if (parse_errno == ERANGE) {
        return val < 0 ? lo : hi;
    }
    if (val < static_cast<long>(lo)) return lo;
    if (val > static_cast<long>(hi)) return hi;
    return static_cast<int>(val);
}

/// Legacy atoll-compatible base-10 64-bit integer parser clamped to [lo, hi].
/// Unset or empty returns `def`; non-empty parses leading digits (allowing suffixes like "1000us",
/// and treating non-numeric text like "off" as 0 before clamping, matching std::atoll).
inline int64_t env_i64_atoll_clamped(const char* name, int64_t def, int64_t lo, int64_t hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    const long long val = (end == v) ? 0LL : parsed;
    if (parse_errno == ERANGE) {
        return val < 0 ? lo : hi;
    }
    if (val < static_cast<long long>(lo)) return lo;
    if (val > static_cast<long long>(hi)) return hi;
    return static_cast<int64_t>(val);
}

/// Legacy atof-compatible floating-point parser clamped to [lo, hi].
/// Unset or empty returns `def`; non-empty parses leading float (allowing suffixes, treating non-numeric text
/// like "off" as 0.0 before clamping, and rejecting NaN/literal Inf back to `def`).
inline float env_float_atof_clamped(const char* name, float def, float lo, float hi) noexcept {
    const char* v = env_nonempty_str(name);
    if (!v) return def;
    if (detail::starts_with_nan_or_inf_token(v)) return def;
    const int saved_errno = errno;
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    const int parse_errno = errno;
    errno = saved_errno;
    const double val = (end == v) ? 0.0 : parsed;
    if (detail::is_ieee_nan_or_inf(val)) {
        if (parse_errno == ERANGE && detail::is_ieee_inf(val)) return detail::is_ieee_neg(val) ? lo : hi;
        return def;
    }
    if (val < static_cast<double>(lo)) return lo;
    if (val > static_cast<double>(hi)) return hi;
    return static_cast<float>(val);
}

}  // namespace strata::poly::env
