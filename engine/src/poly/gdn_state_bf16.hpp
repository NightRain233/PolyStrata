// src/poly/gdn_state_bf16.hpp - Pure host helpers for opt-in BF16 Qwen4 GDN recurrent state (S.s).
// Rounding matches Metal rec_snap_pack_bf16 / q4_snap_pack_bf16 (RTNE, NaN canonicalized to 0x7FC0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

inline uint16_t gdn_f32_bits_to_bf16_rtne(uint32_t u) noexcept {
    const uint32_t rounded = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return ((u & 0x7FFFFFFFu) > 0x7F800000u) ? 0x7FC0u : static_cast<uint16_t>(rounded);
}

inline uint16_t gdn_f32_to_bf16_rtne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return gdn_f32_bits_to_bf16_rtne(u);
}

inline uint32_t gdn_bf16_to_f32_bits(uint16_t b) noexcept {
    return static_cast<uint32_t>(b) << 16u;
}

/// Expand `n` BF16 values at `src[0 .. n*2)` into `n` FP32 values at `dst[0 .. n*4)`.
/// Requires non-overlapping `src` and `dst`; chunked via aligned stack buffers for auto-vectorization with zero UB.
inline void unpack_gdn_s_bf16_to_f32(const uint8_t* src, uint8_t* dst, size_t n) noexcept {
    constexpr size_t kChunk = 256;
    alignas(64) uint16_t sbuf[kChunk];
    alignas(64) uint32_t dbuf[kChunk];
    size_t at = 0;
    for (; at + kChunk <= n; at += kChunk) {
        std::memcpy(sbuf, src + at * sizeof(uint16_t), kChunk * sizeof(uint16_t));
        for (size_t k = 0; k < kChunk; ++k) dbuf[k] = gdn_bf16_to_f32_bits(sbuf[k]);
        std::memcpy(dst + at * sizeof(uint32_t), dbuf, kChunk * sizeof(uint32_t));
    }
    if (at < n) {
        const size_t count = n - at;
        std::memcpy(sbuf, src + at * sizeof(uint16_t), count * sizeof(uint16_t));
        for (size_t k = 0; k < count; ++k) dbuf[k] = gdn_bf16_to_f32_bits(sbuf[k]);
        std::memcpy(dst + at * sizeof(uint32_t), dbuf, count * sizeof(uint32_t));
    }
}

/// Expand `n` BF16 values at `buf[0 .. n*2)` into `n` FP32 values at `buf[0 .. n*4)` in-place.
/// Iterates 256-element chunks backward through aligned stack buffers so source and destination ranges never hazard.
inline void unpack_gdn_s_bf16_to_f32_inplace(uint8_t* buf, size_t n) noexcept {
    constexpr size_t kChunk = 256;
    alignas(64) uint16_t sbuf[kChunk];
    alignas(64) uint32_t dbuf[kChunk];
    size_t end = n;
    while (end >= kChunk) {
        const size_t start = end - kChunk;
        std::memcpy(sbuf, buf + start * sizeof(uint16_t), kChunk * sizeof(uint16_t));
        for (size_t k = 0; k < kChunk; ++k) dbuf[k] = gdn_bf16_to_f32_bits(sbuf[k]);
        std::memcpy(buf + start * sizeof(uint32_t), dbuf, kChunk * sizeof(uint32_t));
        end = start;
    }
    if (end > 0) {
        std::memcpy(sbuf, buf, end * sizeof(uint16_t));
        for (size_t k = 0; k < end; ++k) dbuf[k] = gdn_bf16_to_f32_bits(sbuf[k]);
        std::memcpy(buf, dbuf, end * sizeof(uint32_t));
    }
}

/// Pack `n` FP32 values at `src[0 .. n*4)` into `n` BF16 values at `dst[0 .. n*2)`.
/// Iterates 256-element chunks forward through aligned stack buffers; safe both out-of-place and in-place when `dst <= src`.
inline void pack_gdn_s_f32_to_bf16(const uint8_t* src, uint8_t* dst, size_t n) noexcept {
    constexpr size_t kChunk = 256;
    alignas(64) uint32_t sbuf[kChunk];
    alignas(64) uint16_t dbuf[kChunk];
    size_t at = 0;
    for (; at + kChunk <= n; at += kChunk) {
        std::memcpy(sbuf, src + at * sizeof(uint32_t), kChunk * sizeof(uint32_t));
        for (size_t k = 0; k < kChunk; ++k) dbuf[k] = gdn_f32_bits_to_bf16_rtne(sbuf[k]);
        std::memcpy(dst + at * sizeof(uint16_t), dbuf, kChunk * sizeof(uint16_t));
    }
    if (at < n) {
        const size_t count = n - at;
        std::memcpy(sbuf, src + at * sizeof(uint32_t), count * sizeof(uint32_t));
        for (size_t k = 0; k < count; ++k) dbuf[k] = gdn_f32_bits_to_bf16_rtne(sbuf[k]);
        std::memcpy(dst + at * sizeof(uint16_t), dbuf, count * sizeof(uint16_t));
    }
}

}  // namespace strata::poly
