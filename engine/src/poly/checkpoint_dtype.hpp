// src/poly/checkpoint_dtype.hpp - host checkpoint state precision (F32 / lossy BF16) and parallel pack/unpack helpers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

/// Host conversation checkpoint recurrent-state precision (opt-in via --checkpoint-dtype f32|bf16).
/// kBF16 halves recurrent state RAM (7-bit mantissa, lossy for recurrent/GDN state) while preserving
/// architecture extra_bytes() (int32 PLE rings, SWA KV rings, indexer tails) verbatim.
enum class CheckpointDtype : uint8_t { kF32 = 0, kBF16 = 1 };

inline const char* checkpoint_dtype_name(CheckpointDtype dt) noexcept {
    return dt == CheckpointDtype::kBF16 ? "bf16" : "f32";
}

/// IEEE-754 FP32 bits -> BF16 with round-to-nearest ties-to-even and quiet-NaN preservation
/// (identical rounding semantics to bf16_of() in gguf_types.hpp; never turns sNaN into Inf).
inline uint16_t f32_bits_to_bf16(uint32_t u) noexcept {
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

inline uint32_t bf16_to_f32_bits(uint16_t b) noexcept { return static_cast<uint32_t>(b) << 16; }

/// Pack raw GPU checkpoint bytes ([state_n FP32 floats][extra verbatim bytes]) into BF16 layout
/// ([state_n BF16 uint16s][extra verbatim bytes]). Alignment-agnostic (memcpy-safe) and parallelizable
/// via `run_chunks(int n_chunks, Fn&& chunk_fn)`.
template<class RunChunks>
inline void pack_state_f32_to_bf16(const uint8_t* raw, uint8_t* dst, size_t state_n, size_t extra,
                                   RunChunks&& run_chunks) {
    constexpr size_t kChunkFloats = size_t(256) << 10;   // 256K floats = 1 MiB src -> 512 KiB dst per chunk
    if (state_n > 0) {
        const int pieces = static_cast<int>((state_n + kChunkFloats - 1) / kChunkFloats);
        run_chunks(pieces, [&](int i) {
            const size_t at = static_cast<size_t>(i) * kChunkFloats;
            const size_t n = std::min(kChunkFloats, state_n - at);
            const uint8_t* src_p = raw + at * sizeof(float);
            uint8_t* dst_p = dst + at * sizeof(uint16_t);
            for (size_t k = 0; k < n; ++k) {
                uint32_t u = 0;
                std::memcpy(&u, src_p + k * sizeof(uint32_t), sizeof(uint32_t));
                const uint16_t b = f32_bits_to_bf16(u);
                std::memcpy(dst_p + k * sizeof(uint16_t), &b, sizeof(uint16_t));
            }
        });
    }
    if (extra > 0) {
        constexpr size_t kPiece = size_t(1) << 20;
        const uint8_t* extra_src = raw + state_n * sizeof(float);
        uint8_t* extra_dst = dst + state_n * sizeof(uint16_t);
        const int pieces = static_cast<int>((extra + kPiece - 1) / kPiece);
        run_chunks(pieces, [&](int i) {
            const size_t at = static_cast<size_t>(i) * kPiece;
            std::memcpy(extra_dst + at, extra_src + at, std::min(kPiece, extra - at));
        });
    }
}

/// Unpack BF16 recurrent state ([state_n BF16 uint16s]) into raw FP32 floats ([state_n FP32 floats]).
/// Caller handles trailing `extra` bytes separately (e.g. via load_extra(src + state_n * 2, pos)).
template<class RunChunks>
inline void unpack_state_bf16_to_f32(const uint8_t* src, uint8_t* raw_dst, size_t state_n, RunChunks&& run_chunks) {
    constexpr size_t kChunkFloats = size_t(256) << 10;   // 256K floats = 512 KiB src -> 1 MiB dst per chunk
    if (state_n == 0) return;
    const int pieces = static_cast<int>((state_n + kChunkFloats - 1) / kChunkFloats);
    run_chunks(pieces, [&](int i) {
        const size_t at = static_cast<size_t>(i) * kChunkFloats;
        const size_t n = std::min(kChunkFloats, state_n - at);
        const uint8_t* src_p = src + at * sizeof(uint16_t);
        uint8_t* dst_p = raw_dst + at * sizeof(uint32_t);
        for (size_t k = 0; k < n; ++k) {
            uint16_t b = 0;
            std::memcpy(&b, src_p + k * sizeof(uint16_t), sizeof(uint16_t));
            const uint32_t u = bf16_to_f32_bits(b);
            std::memcpy(dst_p + k * sizeof(uint32_t), &u, sizeof(uint32_t));
        }
    });
}

}  // namespace strata::poly
