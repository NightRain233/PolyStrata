// src/poly/qwen35_compact.cpp - in-place KV cache compaction (SSLIDE) for Qwen35 / Qwen3Next.
#include "qwen35.hpp"

#include "runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::poly {

bool Qwen35::compact_kv(int64_t keep_prefix, int64_t drop_end, std::string* err) {
    if (basinkv_on()) {
        if (err) *err = "SSLIDE unsupported with --basinkv";
        return false;
    }
    if (win_ > 0) {
        if (err) *err = "SSLIDE unsupported while speculative window is pending";
        return false;
    }
    if (keep_prefix < 0 || drop_end <= keep_prefix || drop_end > pos_) {
        if (err) *err = "SSLIDE range out of bounds (expected 0 <= keep < drop_end <= pos)";
        return false;
    }
    if (!pos3d_map_.can_compact(keep_prefix, drop_end)) {
        if (err) *err = "SSLIDE boundary splits a 3D position span";
        return false;
    }

    {
        OnCard here(device_, split_);
        flush_pending_arch_state();
        ck(cudaStreamSynchronize(cs(st_)), "compact_kv");
        if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "compact_kv kv_stream");

        const int64_t tail = pos_ - drop_end;
        const int64_t new_pos = keep_prefix + tail;
        const int ring = kv_ring();
        const size_t row = static_cast<size_t>(n_kv_) * head_dim_ * sizeof(uint16_t);
        const size_t width = static_cast<size_t>(n_kv_) * head_dim_;
        const size_t codes_row = width;
        const size_t scales_row = static_cast<size_t>(n_kv_) * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t q4_row = static_cast<size_t>(n_kv_) * (head_dim_ / 32) * sizeof(block_q4_0);

        const auto move_host_rows = [&](void* base, size_t row_bytes, int64_t dst_row, int64_t src_row,
                                        int64_t n_rows) {
            if (!base || row_bytes == 0 || n_rows <= 0 || dst_row >= src_row) return;
            uint8_t* p = static_cast<uint8_t*>(base);
            std::memmove(p + static_cast<size_t>(dst_row) * row_bytes,
                         p + static_cast<size_t>(src_row) * row_bytes,
                         static_cast<size_t>(n_rows) * row_bytes);
        };

        const auto move_device_rows = [&](void* base, size_t row_bytes, int64_t dst_row, int64_t src_row,
                                          int64_t n_rows) {
            if (!base || row_bytes == 0 || n_rows <= 0 || dst_row >= src_row) return;
#if defined(STRATA_GPU_METAL)
            if (void* hv = gpu::host_view(base)) {
                uint8_t* p = static_cast<uint8_t*>(hv);
                std::memmove(p + static_cast<size_t>(dst_row) * row_bytes,
                             p + static_cast<size_t>(src_row) * row_bytes,
                             static_cast<size_t>(n_rows) * row_bytes);
                return;
            }
#endif
            // Chunk forward on cs(st_) in steps of (src_row - dst_row) so ranges never overlap
            // and remain strictly ordered on the compute stream.
            uint8_t* p = static_cast<uint8_t*>(base);
            const int64_t step = src_row - dst_row;
            for (int64_t off = 0; off < n_rows; off += step) {
                const int64_t cnt = std::min(step, n_rows - off);
                ck(cudaMemcpyAsync(p + static_cast<size_t>(dst_row + off) * row_bytes,
                                   p + static_cast<size_t>(src_row + off) * row_bytes,
                                   static_cast<size_t>(cnt) * row_bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                   "compact_kv move");
            }
        };

        if (ring > 0) {
            prefetched_il_ = -1;
            if (tail > 0) {
                for (int il = 0; il < (int) blocks_.size(); ++il) {
                    if (!runs(il)) continue;
                    Block& B = blocks_[(size_t) il];
                    if (B.gdn) continue;
                    if (opt_.kv_format == KvFmt::kQ4_0) {
                        move_host_rows(B.h_k_q4, q4_row, keep_prefix, drop_end, tail);
                        move_host_rows(B.h_v_q4, q4_row, keep_prefix, drop_end, tail);
                    } else if (opt_.kv_format == KvFmt::kQ8_0) {
                        move_host_rows(B.h_k_codes, codes_row, keep_prefix, drop_end, tail);
                        move_host_rows(B.h_k_scales, scales_row, keep_prefix, drop_end, tail);
                        move_host_rows(B.h_v_codes, codes_row, keep_prefix, drop_end, tail);
                        move_host_rows(B.h_v_scales, scales_row, keep_prefix, drop_end, tail);
                    } else {
                        move_host_rows(B.h_keys, row, keep_prefix, drop_end, tail);
                        move_host_rows(B.h_vals, row, keep_prefix, drop_end, tail);
                    }
                }
            }
            sync_hot_ring(new_pos);
        } else if (kv_rs_ > 0) {
            if (tail > 0) {
                for (int il = 0; il < (int) blocks_.size(); ++il) {
                    if (!runs(il)) continue;
                    Block& B = blocks_[(size_t) il];
                    if (B.gdn || !B.k_codes) continue;
                    move_device_rows(B.k_codes, kv_rs_, keep_prefix, drop_end, tail);
                    move_device_rows(B.k_scales, (kv_rs_ / 32) * sizeof(uint16_t), keep_prefix, drop_end, tail);
                    break;
                }
            }
        } else if (tail > 0) {
            for (int il = 0; il < (int) blocks_.size(); ++il) {
                if (!runs(il)) continue;
                Block& B = blocks_[(size_t) il];
                if (B.gdn) continue;
                if (opt_.kv_format == KvFmt::kQ4_0) {
                    move_device_rows(B.k_q4, q4_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.v_q4, q4_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.k_codes, codes_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.v_codes, codes_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.k_scales, scales_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.v_scales, scales_row, keep_prefix, drop_end, tail);
                } else if (opt_.kv_format == KvFmt::kQ8_0) {
                    move_device_rows(B.k_codes, codes_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.v_codes, codes_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.k_scales, scales_row, keep_prefix, drop_end, tail);
                    move_device_rows(B.v_scales, scales_row, keep_prefix, drop_end, tail);
                } else {
                    move_device_rows(B.keys, row, keep_prefix, drop_end, tail);
                    move_device_rows(B.vals, row, keep_prefix, drop_end, tail);
                }
            }
        }

        pos3d_map_.compact(keep_prefix, drop_end);
        ++pos3d_set_;
        axes_pos_ = -1;
        axes_n_ = 0;
        images_.clear();
        ++images_set_;
        pos_ = new_pos;
        ahead_pos_ = -1;
        kv_reach_ = new_pos;
        load_rows_hi_ = 0;
        pending_ffn_add_ = false;
        if (draft_pos_ > drop_end) {
            draft_pos_ = keep_prefix + (draft_pos_ - drop_end);
        } else if (draft_pos_ > keep_prefix) {
            draft_pos_ = keep_prefix;
        }
        invalidate_last_hidden();
#if defined(STRATA_GPU_METAL)
        metal_invalidate_graphs();
#else
        drop_all_recordings();
#endif
        ck(cudaStreamSynchronize(cs(st_)), "compact_kv done");
    }

    if (next_) return next_->compact_kv(keep_prefix, drop_end, err);
    return true;
}

}  // namespace strata::poly
