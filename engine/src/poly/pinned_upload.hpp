// src/poly/pinned_upload.hpp - pure host-side helpers and RAII ping-pong staging controller for batched
// async pinned expert cache uploads (zero GPU header dependencies, testable standalone on host).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::poly {

struct PinnedExpertSlot {
    size_t dst_off = 0;      ///< byte offset inside staging buffer (== exp_off - batch_exp_off)
    size_t slot_bytes = 0;   ///< total aligned slot bytes (includes kTail padding)
    const uint8_t* gate = nullptr;
    size_t gu_bytes = 0;
    const uint8_t* up = nullptr;
    size_t u_bytes = 0;
    const uint8_t* down = nullptr;
    size_t d_bytes = 0;
};

/// Packs one expert's gate, up, and down matrices into buf + s.dst_off and zeroes trailing alignment/kTail
/// padding [used, slot_bytes). Safe on zero-length or null slices and when slot_bytes <= used.
inline void pack_pinned_expert_slot(uint8_t* buf, const PinnedExpertSlot& s) noexcept {
    if (!buf) return;
    uint8_t* dst = buf + s.dst_off;
    if (s.gu_bytes > 0) {
        if (s.gate) std::memcpy(dst, s.gate, s.gu_bytes);
        else std::memset(dst, 0, s.gu_bytes);
    }
    if (s.u_bytes > 0) {
        if (s.up) std::memcpy(dst + s.gu_bytes, s.up, s.u_bytes);
        else std::memset(dst + s.gu_bytes, 0, s.u_bytes);
    }
    const size_t gu2 = s.gu_bytes + s.u_bytes;
    if (s.d_bytes > 0) {
        if (s.down) std::memcpy(dst + gu2, s.down, s.d_bytes);
        else std::memset(dst + gu2, 0, s.d_bytes);
    }
    const size_t used = gu2 + s.d_bytes;
    if (s.slot_bytes > used) {
        std::memset(dst + used, 0, s.slot_bytes - used);
    }
}

struct PinnedBatchRange {
    size_t first = 0;
    size_t count = 0;
    size_t bytes = 0;
};

/// Groups contiguous items into chunks with total byte sum <= max_chunk_bytes while preserving exact order.
/// Any single item with item_bytes[i] > max_chunk_bytes emits a singleton range {i, 1, item_bytes[i]} so the
/// caller can fall back to direct h2d() for that oversized item.
inline void plan_pinned_batches(const size_t* item_bytes, size_t n, size_t max_chunk_bytes,
                                std::vector<PinnedBatchRange>& out) {
    out.clear();
    if (!item_bytes || n == 0) return;
    size_t i = 0;
    while (i < n) {
        const size_t b0 = item_bytes[i];
        if (b0 > max_chunk_bytes) {
            out.push_back({i, 1, b0});
            ++i;
            continue;
        }
        size_t sum = b0;
        size_t end = i + 1;
        while (end < n) {
            const size_t next_b = item_bytes[end];
            if (next_b > max_chunk_bytes - sum) break;
            sum += next_b;
            ++end;
        }
        out.push_back({i, end - i, sum});
        i = end;
    }
}

/// RAII ping-pong controller for 2 temporary pinned host staging buffers.
/// Ops must provide:
///   uint8_t* alloc(size_t bytes);
///   void     free(uint8_t* ptr);
///   void     wait_slot(int slot);
///   void     submit_slot(int slot, uint8_t* dev_dst, const uint8_t* host_src, size_t bytes);
///   void     sync_all();
template <class Ops>
class PinnedDoubleUploader {
public:
    explicit PinnedDoubleUploader(size_t chunk_bytes, Ops ops = Ops{})
        : ops_(std::move(ops)), chunk_bytes_(chunk_bytes) {
        if (chunk_bytes_ == 0) return;
        buf_[0] = ops_.alloc(chunk_bytes_);
        if (!buf_[0]) return;
        try {
            buf_[1] = ops_.alloc(chunk_bytes_);
        } catch (...) {
            ops_.free(buf_[0]);
            buf_[0] = nullptr;
            throw;
        }
        if (!buf_[1]) {
            ops_.free(buf_[0]);
            buf_[0] = nullptr;
        }
    }

    ~PinnedDoubleUploader() noexcept {
        for (int s = 0; s < 2; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (!armed_[idx]) continue;
            armed_[idx] = false;
            try {
                ops_.wait_slot(s);
            } catch (...) {
                sync_needed_ = true;
            }
        }
        if (sync_needed_) {
            try {
                ops_.sync_all();
            } catch (...) {
            }
            sync_needed_ = false;
        }
        for (int s = 0; s < 2; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (buf_[idx]) {
                try {
                    ops_.free(buf_[idx]);
                } catch (...) {
                }
                buf_[idx] = nullptr;
            }
        }
    }

    PinnedDoubleUploader(const PinnedDoubleUploader&) = delete;
    PinnedDoubleUploader& operator=(const PinnedDoubleUploader&) = delete;
    PinnedDoubleUploader(PinnedDoubleUploader&&) = delete;
    PinnedDoubleUploader& operator=(PinnedDoubleUploader&&) = delete;

    bool ready() const noexcept { return buf_[0] != nullptr && buf_[1] != nullptr; }
    size_t chunk_bytes() const noexcept { return chunk_bytes_; }
    bool armed(int slot) const noexcept {
        return (slot == 0 || slot == 1) && armed_[static_cast<size_t>(slot)];
    }

    uint8_t* begin_slot(int slot) {
        if (slot < 0 || slot > 1 || !ready()) return nullptr;
        const size_t idx = static_cast<size_t>(slot);
        if (armed_[idx]) {
            armed_[idx] = false;
            try {
                ops_.wait_slot(slot);
            } catch (...) {
                sync_needed_ = true;
                throw;
            }
        }
        return buf_[idx];
    }

    void submit(int slot, uint8_t* dev_dst, size_t bytes) {
        if (slot < 0 || slot > 1 || !ready() || bytes == 0) return;
        if (bytes > chunk_bytes_) {
            throw std::invalid_argument("PinnedDoubleUploader::submit: bytes exceeds chunk_bytes");
        }
        const size_t idx = static_cast<size_t>(slot);
        try {
            ops_.submit_slot(slot, dev_dst, buf_[idx], bytes);
        } catch (...) {
            sync_needed_ = true;
            throw;
        }
        armed_[idx] = true;
    }

    void finish() {
        for (int s = 0; s < 2; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (armed_[idx]) {
                armed_[idx] = false;
                try {
                    ops_.wait_slot(s);
                } catch (...) {
                    sync_needed_ = true;
                    throw;
                }
            }
        }
        if (sync_needed_) {
            ops_.sync_all();
            sync_needed_ = false;
        }
    }

    Ops& ops() noexcept { return ops_; }
    const Ops& ops() const noexcept { return ops_; }

private:
    Ops ops_;
    size_t chunk_bytes_ = 0;
    uint8_t* buf_[2] = {nullptr, nullptr};
    bool armed_[2] = {false, false};
    bool sync_needed_ = false;
};

}  // namespace strata::poly
