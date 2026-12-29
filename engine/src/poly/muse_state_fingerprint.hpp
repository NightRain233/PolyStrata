// src/poly/muse_state_fingerprint.hpp - Layout-aware FNV-1a state fingerprint for MuseGlimmer
// DFlash-2 prefix KV ring host cache (coprime full-buffer stride + exact final-SWA-layer V tail +
// unconditional 4 KiB tail guard to eliminate power-of-2 row-stride sampling blind spots).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline uint64_t muse_df2_state_fingerprint(const uint8_t* state, size_t bytes, int64_t pos,
                                           int keep, int n_kv, int head_dim, bool is_q8) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
        h ^= (h >> 33);
    };
    auto mix_span = [&](size_t off, size_t len) noexcept {
        if (len == 0 || off >= bytes || len > bytes - off) return;
        const uint8_t* p = state + off;
        const size_t n64 = len >> 3;
        for (size_t i = 0; i < n64; ++i) {
            uint64_t w = 0;
            std::memcpy(&w, p + i * 8, sizeof(w));
            mix(w);
        }
        if ((len & 7u) != 0) {
            uint64_t tail = 0;
            std::memcpy(&tail, p + (n64 << 3), len & 7u);
            mix(tail);
        }
    };

    mix(static_cast<uint64_t>(pos));
    mix(static_cast<uint64_t>(bytes));
    if (!state || bytes == 0) return h;

    // 1) Full-buffer coprime-stride sampling: odd stride breaks power-of-2 SWA row-width resonance.
    const size_t n64 = bytes >> 3;
    const size_t step = (n64 > 512) ? ((n64 / 512) | size_t(1)) : size_t(1);
    for (size_t i = 0; i < n64; i += step) {
        uint64_t w = 0;
        std::memcpy(&w, state + i * 8, sizeof(w));
        mix(w);
    }
    if ((bytes & 7u) != 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, state + (n64 << 3), bytes & 7u);
        mix(tail);
    }

    // 2) Exact full-byte hash of the last min(keep, 32) rows of the final SWA layer's V region
    //    (save_ring() places the final SWA layer's V codes/FP16 + V scales right at state + bytes).
    if (keep > 0 && n_kv > 0 && head_dim > 0) {
        const size_t keep_u = static_cast<size_t>(keep);
        const size_t tail_rows = std::min<size_t>(keep_u, 32u);
        const size_t code_row = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) *
                                (is_q8 ? size_t(1) : sizeof(uint16_t));
        if (is_q8) {
            const size_t scale_row =
                static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim / 32) * sizeof(uint16_t);
            const size_t v_scales_bytes = keep_u * scale_row;
            const size_t v_codes_bytes = keep_u * code_row;
            if (scale_row > 0 && v_scales_bytes <= bytes) {
                const size_t s_tail = tail_rows * scale_row;
                mix_span(bytes - s_tail, s_tail);
                if (code_row > 0 && v_codes_bytes <= bytes - v_scales_bytes) {
                    const size_t c_tail = tail_rows * code_row;
                    mix_span(bytes - v_scales_bytes - c_tail, c_tail);
                }
            }
        } else {
            const size_t v_fp16_bytes = keep_u * code_row;
            if (code_row > 0 && v_fp16_bytes <= bytes) {
                const size_t f_tail = tail_rows * code_row;
                mix_span(bytes - f_tail, f_tail);
            }
        }
    }

    // 3) Unconditional layout-agnostic fallback hash of the final min(bytes, 4096) bytes.
    const size_t tail_fallback = std::min<size_t>(bytes, 4096u);
    mix_span(bytes - tail_fallback, tail_fallback);
    return h;
}

}  // namespace strata::poly
