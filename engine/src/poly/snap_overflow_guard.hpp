// src/poly/snap_overflow_guard.hpp - Pre-restore FP16 recurrent snapshot overflow guard & host FP16/BF16 codec.
//
// Prevents saturated/non-finite FP16 rollback snapshots (|v| > 65504 or NaN/Inf) from overwriting live FP32
// recurrent state, and prevents stale FP16 snapshot buffers from ever being reinterpreted as BF16 after fallback.
// Pure host C++20 with zero heavy headers.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::poly {

/// Recurrent rollback snapshot precision (opt-in via --snap-dtype).
enum class SnapDtype : uint8_t { kF32 = 0, kFP16 = 1, kBF16 = 2 };

/// Thrown when an FP16 recurrent rollback snapshot overflowed (|v| > 65504 or non-finite) and rollback was
/// aborted before touching live FP32 state while permanently switching subsequent snapshots to BF16.
struct SnapOverflowError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Pack `n` FP32 values into IEEE-754 binary16 (round-to-nearest-even).
/// Returns true if any input element exceeded [-65504, 65504] or was non-finite (NaN / Inf).
inline bool pack_f32_to_f16_snap(const float* src, uint16_t* dst, size_t n) noexcept {
    bool ovf = false;
    for (size_t i = 0; i < n; ++i) {
        float v = src[i];
        if (!(v >= -65504.0f && v <= 65504.0f)) {
            ovf = true;
            v = std::isnan(v) ? 0.0f : (v > 0.0f ? 65504.0f : -65504.0f);
        }
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int exp = int((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) {
                dst[i] = static_cast<uint16_t>(sign);
            } else {
                mant |= 0x00800000u;
                const int shift = 14 - exp;
                uint32_t half_mant = mant >> shift;
                const uint32_t rem = mant & ((1u << shift) - 1u);
                const uint32_t halfway = 1u << (shift - 1);
                if (rem > halfway || (rem == halfway && (half_mant & 1u))) ++half_mant;
                dst[i] = static_cast<uint16_t>(sign | half_mant);
            }
        } else if (exp >= 31) {
            ovf = true;
            dst[i] = static_cast<uint16_t>(sign | 0x7BFFu);
        } else {
            uint32_t round_m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
            int e_out = exp;
            if (round_m & 0x00800000u) {
                round_m = 0;
                ++e_out;
            }
            if (e_out >= 31) {
                ovf = true;
                dst[i] = static_cast<uint16_t>(sign | 0x7BFFu);
            } else {
                dst[i] = static_cast<uint16_t>(sign | (uint32_t(e_out) << 10) | (round_m >> 13));
            }
        }
    }
    return ovf;
}

/// Unpack `n` IEEE-754 binary16 values into FP32.
inline void unpack_f16_to_f32_snap(const uint16_t* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = src[i];
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
        uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
        uint32_t u = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                u = sign;
            } else {
                int e = -14;
                while ((mant & 0x0400u) == 0u) {
                    mant <<= 1;
                    --e;
                }
                mant &= 0x03FFu;
                u = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            u = sign | 0x7F800000u | (mant << 13);
        } else {
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        std::memcpy(&dst[i], &u, sizeof(float));
    }
}

/// Pack `n` FP32 values into bfloat16 (round-to-nearest-even, full FP32 exponent range ~3.4e38).
inline void pack_f32_to_bf16_snap(const float* src, uint16_t* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &src[i], sizeof(u));
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = 0x7FC0u;
        } else {
            u += 0x7FFFu + ((u >> 16u) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16u);
        }
    }
}

/// Unpack `n` bfloat16 values into FP32.
inline void unpack_bf16_to_f32_snap(const uint16_t* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&dst[i], &u, sizeof(float));
    }
}

/// Per-slot & buffer-level pre-restore FP16 snapshot overflow tracker.
///
/// Invariants:
///   1. Overflow is checked BEFORE copying any rollback snapshot into live FP32 state.
///   2. Once an FP16 overflow is detected on any slot in a pending snapshot buffer, BOTH the slot
///      and the buffer-level taint (`pending_buffer_overflowed`) are set. Subsequent restore attempts
///      on that slot OR any sibling slot in the same pending snapshot buffer are rejected even after
///      `snap_dtype` switches to kBF16 and `*h_snap_ovf` resets to 0, preventing FP16 bits from ever
///      being reinterpreted as BF16.
///   3. Call `clear()` whenever pending snapshots are abandoned, reset, or overwritten by a fresh
///      `save_snap()` / `step()` / `window()`.
struct SnapOverflowGuard {
    bool pending_buffer_overflowed = false;
    std::vector<uint8_t> slot_overflowed;

    void clear() noexcept {
        pending_buffer_overflowed = false;
        std::fill(slot_overflowed.begin(), slot_overflowed.end(), uint8_t(0));
    }

    void mark_buffer_overflowed() noexcept {
        pending_buffer_overflowed = true;
    }

    bool is_buffer_overflowed() const noexcept {
        return pending_buffer_overflowed;
    }

    void mark_slot_overflowed(int slot) {
        pending_buffer_overflowed = true;
        if (slot < 0) return;
        const size_t idx = static_cast<size_t>(slot);
        if (idx >= slot_overflowed.size()) slot_overflowed.resize(idx + 1u, uint8_t(0));
        slot_overflowed[idx] = uint8_t(1);
    }

    bool is_slot_overflowed(int slot) const noexcept {
        if (pending_buffer_overflowed) return true;
        if (slot < 0) return false;
        const size_t idx = static_cast<size_t>(slot);
        return idx < slot_overflowed.size() && slot_overflowed[idx] != 0u;
    }

    /// Detect whether `slot` (or its pending snapshot buffer) is tainted by FP16 overflow before restoring it.
    bool detect_before_restore(SnapDtype snap_dtype, const uint32_t* h_snap_ovf, int slot) {
        if (pending_buffer_overflowed || is_slot_overflowed(slot)) return true;
        if (snap_dtype != SnapDtype::kFP16 || h_snap_ovf == nullptr) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (*h_snap_ovf != 0u) {
            mark_slot_overflowed(slot);
            return true;
        }
        return false;
    }

    /// Execute guarded restore: intercept overflow and invoke `fallback_fn()` without calling
    /// `restore_fn(...)`; otherwise invoke `restore_fn(snap_dtype)` with the buffer's true dtype.
    template <typename RestoreFn, typename FallbackFn>
    bool run_guarded_restore(SnapDtype snap_dtype, const uint32_t* h_snap_ovf, int slot,
                             RestoreFn&& restore_fn, FallbackFn&& fallback_fn) {
        if (detect_before_restore(snap_dtype, h_snap_ovf, slot)) {
            fallback_fn();
            return false;
        }
        restore_fn(snap_dtype);
        return true;
    }
};

}  // namespace strata::poly
