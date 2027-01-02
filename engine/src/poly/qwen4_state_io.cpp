// src/poly/qwen4_state_io.cpp - Qwen4 state/KV snapshot serialization, BF16 recurrent state
// pack/unpack, Metal cold-KV file I/O & direct mount, pinned park I/O, and BasinKV CoW snapshots.
#include "qwen4.hpp"
#include "basinkv_paged.hpp"
#include "checkpoint_dtype.hpp"
#include "cuda_hw_topo.hpp"
#include "gdn_state_bf16.hpp"
#include "gguf_types.hpp"
#include "kv_restore_clear.hpp"
#include "prefill_q8_fuse_policy.hpp"
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#endif
#include "poly_env.hpp"
#include "qwen4_compact_idx.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/fp16.hpp"
#if defined(STRATA_GPU_METAL)
#include "qwen4_metal_flat_prefill.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "../../metal/src/poly/gdn_a10.hpp"
#include "../../metal/src/poly/gdn_mpp_v2.hpp"
#endif
#ifdef STRATA_POLY_GDN_MMA
#include "gdn_mma.hpp"
#include "strata/kernels/gdn_mma_policy.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

void Qwen4::init_state_layout() {
    gdn_state_bf16_ = false;
#if defined(STRATA_GPU_METAL)
    if (!poly::metal_gdn_state_bf16_enabled()) return;
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    const size_t past_n = size_t(3) * size_t(conv_dim_);
    const size_t ple_n = (has_ple_ && runs(ple_layer_)) ? (size_t(ple_hist_len_) * size_t(hc_dim_)) : 0u;
    if (opt_.metal_optimize && !split_ && !next_ && !pass_ && s_dim_ == 128 && v_heads_ > 0 &&
        (s_n % 2u) == 0u && (past_n % 2u) == 0u && (ple_n % 2u) == 0u && n_gdn_slots_ > 0) {
        gdn_state_bf16_ = true;
        const double f32_mib = double(size_t(n_gdn_slots_) * s_n * sizeof(float)) / 1048576.0;
        const double bf16_mib = f32_mib * 0.5;
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_METAL_GDN_STATE_BF16=1 active (%d GDN slots, S.s %.2f -> %.2f MiB/seq; checkpoints stay FP32)\n",
                     n_gdn_slots_, f32_mib, bf16_mib);
    } else {
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_METAL_GDN_STATE_BF16=1 skipped (ineligible layout/mode); using FP32 S.s\n");
    }
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!cuda_gdn_state_bf16_enabled()) return;
    int dev = device_;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    int major = 0;
    const bool sm80 =
        dev >= 0 && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8;
    if (!sm80) (void) cudaGetLastError();
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    const size_t past_n = size_t(3) * size_t(conv_dim_);
    const size_t ple_n = (has_ple_ && runs(ple_layer_)) ? (size_t(ple_hist_len_) * size_t(hc_dim_)) : 0u;
    if (sm80 && !split_ && !next_ && !pass_ && s_dim_ == 128 && v_heads_ > 0 && k_heads_ > 0 &&
        (s_n % 4u) == 0u && (past_n % 2u) == 0u && (ple_n % 2u) == 0u && n_gdn_slots_ > 0) {
        gdn_state_bf16_ = true;
        const double f32_mib = double(size_t(n_gdn_slots_) * s_n * sizeof(float)) / 1048576.0;
        const double bf16_mib = f32_mib * 0.5;
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_POLY_CUDA_GDN_STATE_BF16=1 active (%d GDN slots, S.s %.2f -> %.2f MiB/seq; checkpoints stay FP32)\n",
                     n_gdn_slots_, f32_mib, bf16_mib);
    } else {
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_POLY_CUDA_GDN_STATE_BF16=1 skipped (ineligible GPU/layout/mode; requires CUDA SM80+, unsplit, s_dim=128); using FP32 S.s\n");
    }
#endif
}

size_t Qwen4::recurrent_device_floats() const {
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    const size_t dev_s_n = gdn_state_bf16_ ? (s_n / 2u) : s_n;
    size_t n = size_t(n_gdn_slots_) * (size_t(3) * size_t(conv_dim_) + dev_s_n);
    if (has_ple_ && runs(ple_layer_)) n += size_t(ple_hist_len_) * (size_t) hc_dim_;
    return n;
}

void Qwen4::unpack_saved_state(uint8_t* raw_dst) const {
    if (!gdn_state_bf16_ || !raw_dst) return;
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    std::vector<size_t> gdn_s_offs;
    gdn_s_offs.reserve((size_t) n_gdn_slots_);
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn || !S.s) continue;
        gdn_s_offs.push_back(S.logical_s_off);
    }
    const int n_gdn = (int) gdn_s_offs.size();
    const auto task = [&](int i) noexcept {
        unpack_gdn_s_bf16_to_f32_inplace(raw_dst + gdn_s_offs[(size_t) i] * sizeof(float), s_n);
    };
    if (workers_ && n_gdn > 1) workers_->run(n_gdn, task);
    else
        for (int i = 0; i < n_gdn; ++i) task(i);
}

void Qwen4::unpack_saved_state_to(const uint8_t* raw_src, uint8_t* raw_dst) const {
    if (!raw_src || !raw_dst) return;
    const size_t raw_bytes = card_raw_state_bytes();
    if (!gdn_state_bf16_) {
        if (raw_src != raw_dst) copy_parallel(raw_src, raw_dst, raw_bytes);
        return;
    }
    if (raw_src == raw_dst) {
        unpack_saved_state(raw_dst);
        return;
    }
    const uintptr_t src_lo = reinterpret_cast<uintptr_t>(raw_src);
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(raw_dst);
    const bool overlaps = (src_lo < dst_lo) ? (dst_lo - src_lo < raw_bytes) : (src_lo - dst_lo < raw_bytes);
    if (overlaps) {
        std::memmove(raw_dst, raw_src, raw_bytes);
        unpack_saved_state(raw_dst);
        return;
    }

    const size_t past_n = size_t(3) * size_t(conv_dim_);
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    const size_t ple_n = size_t(ple_hist_len_) * size_t(hc_dim_);
    struct GdnSlotOff {
        size_t past_off;
        size_t s_off;
    };
    std::vector<GdnSlotOff> gdn_slots;
    gdn_slots.reserve((size_t) n_gdn_slots_);
    bool has_ple_slot = false;
    size_t covered_floats = 0;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (S.pass == 0 && B.has_ple && B.ple_hist) {
            has_ple_slot = true;
            covered_floats += ple_n;
        }
        if (B.gdn && S.past && S.s) {
            gdn_slots.push_back(GdnSlotOff{S.logical_past_off, S.logical_s_off});
            covered_floats += past_n + s_n;
        }
    }
    const size_t rec_bytes = rec_n_ * sizeof(float);
    if (covered_floats != rec_n_ || rec_bytes > raw_bytes)
        throw std::logic_error("Qwen4::unpack_saved_state_to: recurrent layout coverage mismatch");
    if (has_ple_slot && ple_logical_off_ + ple_n > rec_n_)
        throw std::logic_error("Qwen4::unpack_saved_state_to: ple_hist logical range out of bounds");
    for (const GdnSlotOff& g : gdn_slots) {
        if (g.past_off + past_n > rec_n_ || g.s_off + s_n > rec_n_)
            throw std::logic_error("Qwen4::unpack_saved_state_to: GDN logical range out of bounds");
    }

    const size_t tail_bytes = raw_bytes - rec_bytes;
    const bool inline_tail = tail_bytes <= (size_t(2) << 20);
    const int n_gdn = (int) gdn_slots.size();
    const bool need_misc = has_ple_slot || (inline_tail && tail_bytes > 0);
    const int n_tasks = n_gdn + (need_misc ? 1 : 0);
    const auto task = [&](int i) noexcept {
        if (i < n_gdn) {
            const GdnSlotOff g = gdn_slots[(size_t) i];
            std::memcpy(raw_dst + g.past_off * sizeof(float), raw_src + g.past_off * sizeof(float),
                        past_n * sizeof(float));
            unpack_gdn_s_bf16_to_f32(raw_src + g.s_off * sizeof(float), raw_dst + g.s_off * sizeof(float), s_n);
        } else {
            if (has_ple_slot) {
                std::memcpy(raw_dst + ple_logical_off_ * sizeof(float), raw_src + ple_logical_off_ * sizeof(float),
                            ple_n * sizeof(float));
            }
            if (inline_tail && tail_bytes > 0) {
                std::memcpy(raw_dst + rec_bytes, raw_src + rec_bytes, tail_bytes);
            }
        }
    };
    if (workers_ && n_tasks > 1) workers_->run(n_tasks, task);
    else
        for (int i = 0; i < n_tasks; ++i) task(i);
    if (!inline_tail && tail_bytes > 0) copy_parallel(raw_src + rec_bytes, raw_dst + rec_bytes, tail_bytes);
}

void Qwen4::pack_load_state(const uint8_t* raw_src, uint8_t* dev_dst) const {
    if (!gdn_state_bf16_ || !raw_src || !dev_dst) return;
    const size_t past_n = size_t(3) * size_t(conv_dim_);
    const size_t s_n = size_t(v_heads_) * size_t(s_dim_) * size_t(s_dim_);
    const size_t ple_n = size_t(ple_hist_len_) * size_t(hc_dim_);
    const size_t dh = draft_ ? (size_t) draft_h_floats() : 0u;

    struct GdnPackSlot {
        size_t past_dev_off;
        size_t past_log_off;
        size_t s_dev_off;
        size_t s_log_off;
    };
    std::vector<GdnPackSlot> gdn_slots;
    gdn_slots.reserve((size_t) n_gdn_slots_);
    bool has_ple_slot = false;
    size_t ple_dev_off = 0;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (S.pass == 0 && B.has_ple && B.ple_hist) {
            ple_dev_off = (size_t) (B.ple_hist - state_);
            if (ple_dev_off > ple_logical_off_)
                throw std::logic_error("Qwen4::pack_load_state: ple_hist dev_off > logical_off");
            has_ple_slot = true;
        }
        if (B.gdn && S.past && S.s) {
            const size_t past_dev_off = (size_t) (S.past - state_);
            const size_t s_dev_off = (size_t) (S.s - state_);
            if (past_dev_off > S.logical_past_off || s_dev_off > S.logical_s_off)
                throw std::logic_error("Qwen4::pack_load_state: GDN dev_off > logical_off");
            gdn_slots.push_back(GdnPackSlot{past_dev_off, S.logical_past_off, s_dev_off, S.logical_s_off});
        }
    }
    if (draft_ && rec_dev_n_ > rec_n_)
        throw std::logic_error("Qwen4::pack_load_state: rec_dev_n_ > rec_n_");

    const size_t src_bytes = state_n_ * sizeof(float);
    const size_t dst_bytes = state_dev_n_ * sizeof(float);
    const uintptr_t src_lo = reinterpret_cast<uintptr_t>(raw_src);
    const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dev_dst);
    const bool non_overlapping =
        (src_lo < dst_lo) ? (dst_lo - src_lo >= src_bytes) : (src_lo - dst_lo >= dst_bytes);
    const int n_gdn = (int) gdn_slots.size();

    if (non_overlapping) {
        const bool need_misc = has_ple_slot || (draft_ && dh > 0);
        const int n_tasks = n_gdn + (need_misc ? 1 : 0);
        const auto task = [&](int i) noexcept {
            if (i < n_gdn) {
                const GdnPackSlot g = gdn_slots[(size_t) i];
                std::memcpy(dev_dst + g.past_dev_off * sizeof(float), raw_src + g.past_log_off * sizeof(float),
                            past_n * sizeof(float));
                pack_gdn_s_f32_to_bf16(raw_src + g.s_log_off * sizeof(float), dev_dst + g.s_dev_off * sizeof(float),
                                       s_n);
            } else {
                if (has_ple_slot) {
                    std::memcpy(dev_dst + ple_dev_off * sizeof(float), raw_src + ple_logical_off_ * sizeof(float),
                                ple_n * sizeof(float));
                }
                if (draft_ && dh > 0) {
                    std::memcpy(dev_dst + rec_dev_n_ * sizeof(float), raw_src + rec_n_ * sizeof(float),
                                dh * sizeof(float));
                }
            }
        };
        if (workers_ && n_tasks > 1) workers_->run(n_tasks, task);
        else
            for (int i = 0; i < n_tasks; ++i) task(i);
        return;
    }

    if (raw_src == dev_dst) {
        // Step 1: pack each disjoint GDN S.s in-place at its own logical offset in parallel.
        const auto pack_task = [&](int i) noexcept {
            uint8_t* s_ptr = dev_dst + gdn_slots[(size_t) i].s_log_off * sizeof(float);
            pack_gdn_s_f32_to_bf16(s_ptr, s_ptr, s_n);
        };
        if (workers_ && n_gdn > 1) workers_->run(n_gdn, pack_task);
        else
            for (int i = 0; i < n_gdn; ++i) pack_task(i);

        // Step 2: compact regions in ascending allocation order (strictly dev_off <= log_off).
        for (const CacheSlot& S : slots_) {
            if (!runs(S.il)) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (S.pass == 0 && B.has_ple && B.ple_hist) {
                const size_t dev_off = (size_t) (B.ple_hist - state_);
                std::memmove(dev_dst + dev_off * sizeof(float), dev_dst + ple_logical_off_ * sizeof(float),
                             ple_n * sizeof(float));
            }
            if (B.gdn && S.past && S.s) {
                const size_t past_dev_off = (size_t) (S.past - state_);
                const size_t s_dev_off = (size_t) (S.s - state_);
                std::memmove(dev_dst + past_dev_off * sizeof(float), dev_dst + S.logical_past_off * sizeof(float),
                             past_n * sizeof(float));
                std::memmove(dev_dst + s_dev_off * sizeof(float), dev_dst + S.logical_s_off * sizeof(float),
                             s_n * sizeof(uint16_t));
            }
        }
        if (draft_ && dh > 0) {
            std::memmove(dev_dst + rec_dev_n_ * sizeof(float), dev_dst + rec_n_ * sizeof(float), dh * sizeof(float));
        }
        return;
    }

    // General partial overlap fallback (raw_src != dev_dst and overlapping): process sequentially in ascending order.
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (S.pass == 0 && B.has_ple && B.ple_hist) {
            const size_t dev_off = (size_t) (B.ple_hist - state_);
            std::memmove(dev_dst + dev_off * sizeof(float), raw_src + ple_logical_off_ * sizeof(float),
                         ple_n * sizeof(float));
        }
        if (B.gdn && S.past && S.s) {
            const size_t past_dev_off = (size_t) (S.past - state_);
            const size_t s_dev_off = (size_t) (S.s - state_);
            std::memmove(dev_dst + past_dev_off * sizeof(float), raw_src + S.logical_past_off * sizeof(float),
                         past_n * sizeof(float));
            pack_gdn_s_f32_to_bf16(raw_src + S.logical_s_off * sizeof(float),
                                   dev_dst + s_dev_off * sizeof(float), s_n);
        }
    }
    if (draft_ && dh > 0) {
        std::memmove(dev_dst + rec_dev_n_ * sizeof(float), raw_src + rec_n_ * sizeof(float), dh * sizeof(float));
    }
}

#if defined(STRATA_GPU_METAL)
static void pread_fd_all(int fd, void* dst, size_t len, int64_t off, const char* what) {
    if (len == 0) return;
    if (fd < 0) throw std::runtime_error(std::string(what) + ": fd is not open");
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, p + done, len - done, (off_t) (off + (int64_t) done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string(what) + " failed: " + std::strerror(errno));
        }
        if (r == 0) throw std::runtime_error(std::string(what) + ": unexpected EOF");
        done += (size_t) r;
    }
}

void Qwen4::refresh_disk_kv_direct_mount() {
    bool ok = metal_disk_kv_direct_mount_enabled() &&
              kv_cold_fd_ >= 0 &&
              kv_cold_layout_.interleaved &&
              !basinkv_on() &&
              !split_ && !next_ && !Engine::pass_ && !loop_on() && opt_.batch == 0 && !kv_staged_ &&
              idx_pool_fp16() &&
              idx_dim_ > 0 &&
              n_kv_cold_layers_ > 0 &&
              kv_cold_layout_.row_stride > 0;
    size_t idx_blk_bytes = 0;
    if (ok) {
        bool any_qsa = false;
        const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
        for (const CacheSlot& S : slots_) {
            const Block& B = blocks_[(size_t) S.il];
            if (!has_idx_pool(S)) continue;
            if (!S.idx_pool_f16 || B.idx_block <= 0 || (4096 % B.idx_block) != 0) {
                ok = false;
                break;
            }
            any_qsa = true;
            idx_blk_bytes += (size_t) (4096 / B.idx_block) * f16_key_b;
        }
        if (!any_qsa || idx_blk_bytes == 0) ok = false;
    }
    disk_kv_direct_mount_active_ = ok;
    disk_idx_block_bytes_ = ok ? idx_blk_bytes : 0;
    if (ok && !disk_kv_direct_mount_logged_) {
        disk_kv_direct_mount_logged_ = true;
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_METAL_DISK_KV_DIRECT_MOUNT=1 active "
                     "(interleaved cold KV + compact FP16 idx_pool; direct-mount .bcs)\n");
    }
}

void Qwen4::truncate_mounted_kv_for_pos(int64_t pos) {
    if (mounted_kv_rows_ <= 0 || pos >= mounted_kv_rows_) return;
    const int64_t clamped_pos = std::max<int64_t>(0, pos);
    const int64_t keep_blocks = clamped_pos / 4096;
    const int64_t new_mounted_rows = keep_blocks * 4096;
    if (clamped_pos > new_mounted_rows && kv_cold_fd_ >= 0 && kv_cold_layout_.interleaved &&
        kv_cold_layout_.row_stride > 0 && (size_t) keep_blocks < mounted_kv_blocks_.size()) {
        const int64_t partial_rows = clamped_pos - new_mounted_rows;
        const size_t row_stride = kv_cold_layout_.row_stride;
        const MountedKvBlock& mb = mounted_kv_blocks_[(size_t) keep_blocks];
        std::vector<uint8_t> buf((size_t) std::min<int64_t>(partial_rows, KvColdLayout::kChunkRows) * row_stride);
        for (int cl = 0; cl < n_kv_cold_layers_; ++cl) {
            for (int64_t done = 0; done < partial_rows; ) {
                const int64_t m = std::min<int64_t>(partial_rows - done, KvColdLayout::kChunkRows);
                const int64_t src_off = mb.base_offset + (int64_t) cl * mb.layer_stride +
                                        done * (int64_t) row_stride;
                pread_fd_all(mb.fd, buf.data(), (size_t) m * row_stride, src_off,
                             "truncate_mounted_kv_for_pos");
                kv_cold_pwrite(buf.data(), (size_t) m * row_stride,
                               kv_cold_layout_.row_offset(cl, new_mounted_rows + done));
                done += m;
            }
        }
    }
    mounted_kv_blocks_.resize((size_t) keep_blocks);
    mounted_kv_rows_ = new_mounted_rows;
    for (CacheSlot& S : slots_) {
        if (S.kv_cold_layer < 0) continue;
        // Never lower kv_cold_written_hi: kv_cold_fd_ is not truncated here, so kv_cold_zero_rows() still needs
        // the true high-water mark of materialized rows in kv_cold_fd_. Only bump when partial rows were copied in.
        if (clamped_pos > new_mounted_rows) S.kv_cold_written_hi = std::max(S.kv_cold_written_hi, clamped_pos);
        if (S.kv_dirty_lo >= clamped_pos) S.kv_dirty_lo = S.kv_dirty_hi = 0;
        else if (S.kv_dirty_hi > clamped_pos) S.kv_dirty_hi = clamped_pos;
    }
}

void Qwen4::kv_cold_open(int n_layers, bool quiet) {
    if (kv_cold_fd_ >= 0 || n_layers <= 0) return;
    const size_t kv_stride = (size_t) n_kv_ * (size_t) head_dim_;
    int n_planes = 0;
    std::array<size_t, 4> rb{};
    if (nvfp4_kv()) {
        n_planes = 2;
        rb[0] = nvfp4_row_bytes();
        rb[1] = nvfp4_row_bytes();
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        n_planes = 4;
        const size_t srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        rb[0] = kv_stride;
        rb[1] = kv_stride;
        rb[2] = srow;
        rb[3] = srow;
    } else {
        n_planes = 2;
        rb[0] = kv_stride * sizeof(uint16_t);
        rb[1] = kv_stride * sizeof(uint16_t);
    }
    const bool interleaved = metal_kv_cold_interleave_enabled();
    KvColdLayout layout;
    layout.init(n_layers, opt_.max_context, n_planes, rb.data(), interleaved);
    const size_t row_sum = layout.row_stride;

    const char* tmpdir = std::getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    std::string tmpl(tmpdir);
    if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "polystrata-kv-XXXXXX";
    std::vector<char> path(tmpl.begin(), tmpl.end());
    path.push_back('\0');
    const int fd = ::mkstemp(path.data());
    if (fd < 0)
        throw std::runtime_error(std::string("kv_cold_open: mkstemp(") + path.data() + ") failed: " + std::strerror(errno));
    // Immediately unlink so 0 temp files are leaked even on crash or SIGKILL.
    if (::unlink(path.data()) != 0) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error(std::string("kv_cold_open: unlink failed: ") + std::strerror(e));
    }
    // Keep macOS UBC page cache enabled so cold-KV reads hit DRAM (~20 GB/s) while staying cleanly
    // discardable at 0 swap cost under GPU pressure; disable kernel sequential read-ahead on random QSA misses.
    const bool rdahead_off = (::fcntl(fd, F_RDAHEAD, 0) == 0);
    if (::ftruncate(fd, (off_t) layout.file_bytes) != 0) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error(std::string("kv_cold_open: ftruncate(") + std::to_string(layout.file_bytes) +
                                 ") failed: " + std::strerror(e));
    }
    kv_cold_fd_ = fd;
    kv_cold_layout_ = layout;
    kv_cold_file_bytes_ = layout.file_bytes;
    n_kv_cold_layers_ = n_layers;
    kv_cold_dirty_fsync_ = false;
    if (!quiet) {
        const double gpu_kv_mib = double((size_t) n_layers * (size_t) opt_.kv_resident * row_sum) / double(1ull << 20);
        const double cold_mib = double(kv_cold_file_bytes_) / double(1ull << 20);
        const char* layout_str = kv_cold_layout_.interleaved ? "interleaved" : "planar";
        std::fprintf(stderr,
                     "strata-poly: Metal file-backed KV offload: %d attn layers, ring=%d, cache=%d blocks, bypass=%d | "
                     "GPU KV %.1f MiB, unlinked sparse file %.1f MiB (layout=%s, F_NOCACHE=off, F_RDAHEAD=%s, 0 anonymous RSS)\n",
                     n_layers, kv_ring(), hk_cache(), opt_.kv_block_bypass, gpu_kv_mib, cold_mib,
                     layout_str, rdahead_off ? "off" : "default");
    }
}

void Qwen4::kv_cold_close() noexcept {
    unmount_kv_cold_blocks();
    if (kv_cold_fd_ >= 0) {
        ::close(kv_cold_fd_);
        kv_cold_fd_ = -1;
    }
    kv_cold_dirty_fsync_ = false;
    n_kv_cold_layers_ = 0;
    kv_cold_layout_.reset();
    kv_cold_file_bytes_ = 0;
    disk_kv_direct_mount_active_ = false;
    disk_idx_block_bytes_ = 0;
}

int64_t Qwen4::kv_cold_offset(int cold_layer_idx, int plane, int64_t row) const noexcept {
    return kv_cold_layout_.plane_offset(cold_layer_idx, plane, row);
}

void Qwen4::kv_cold_pread(void* dst, size_t len, int64_t off) const {
    if (len == 0) return;
    if (kv_cold_fd_ < 0) throw std::runtime_error("kv_cold_pread: cold KV file is not open");
    pread_fd_all(kv_cold_fd_, dst, len, off, "kv_cold_pread");
}

void Qwen4::kv_cold_pread_interleaved_raw(int cold_layer_idx, int64_t row0, int64_t n_rows, uint8_t* dst) const {
    if (n_rows <= 0) return;
    const size_t row_stride = kv_cold_layout_.row_stride;
    if (row_stride == 0) return;
    constexpr int64_t kBlk = 4096;
    int64_t r = row0;
    const int64_t end = row0 + n_rows;
    while (r < end) {
        if (r < mounted_kv_rows_) {
            const size_t bi = (size_t) (r / kBlk);
            const int64_t local_row = r % kBlk;
            const int64_t m = std::min<int64_t>(end - r, kBlk - local_row);
            const MountedKvBlock& mb = mounted_kv_blocks_[bi];
            const int64_t off = mb.base_offset + (int64_t) cold_layer_idx * mb.layer_stride +
                                local_row * (int64_t) row_stride;
            pread_fd_all(mb.fd, dst, (size_t) m * row_stride, off, "kv_cold_pread_mounted");
            dst += (size_t) m * row_stride;
            r += m;
        } else {
            const int64_t m = end - r;
            kv_cold_pread(dst, (size_t) m * row_stride, kv_cold_layout_.row_offset(cold_layer_idx, r));
            dst += (size_t) m * row_stride;
            r += m;
        }
    }
}

void Qwen4::kv_cold_pwrite(const void* src, size_t len, int64_t off) const {
    if (len == 0) return;
    if (kv_cold_fd_ < 0) throw std::runtime_error("kv_cold_pwrite: cold KV file is not open");
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        const ssize_t w = ::pwrite(kv_cold_fd_, p + done, len - done, (off_t) (off + (int64_t) done));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("kv_cold_pwrite failed: ") + std::strerror(errno));
        }
        if (w == 0) throw std::runtime_error("kv_cold_pwrite: short write (0 bytes)");
        done += (size_t) w;
    }
    kv_cold_dirty_fsync_ = true;
}

void Qwen4::kv_cold_read_interleaved(int cold_layer_idx, int64_t row0, int64_t n_rows,
                                     uint8_t* const* plane_dst) const {
    if (n_rows <= 0) return;
    const size_t row_stride = kv_cold_layout_.row_stride;
    const int n_planes = kv_cold_layout_.n_planes;
    if (row_stride == 0 || n_planes <= 0) return;
    thread_local std::vector<uint8_t> bounce;
    const size_t cap_rows = std::min<size_t>((size_t) n_rows, KvColdLayout::kChunkRows);
    const size_t need_cap = cap_rows * row_stride;
    if (bounce.size() < need_cap) bounce.resize(need_cap);
    for (int64_t done = 0; done < n_rows; ) {
        const size_t m = std::min<size_t>((size_t) (n_rows - done), KvColdLayout::kChunkRows);
        kv_cold_pread_interleaved_raw(cold_layer_idx, row0 + done, (int64_t) m, bounce.data());
        uint8_t* dst_p[KvColdLayout::kMaxPlanes] = {};
        for (int p = 0; p < n_planes; ++p) {
            dst_p[p] = plane_dst[p]
                ? (plane_dst[p] + (size_t) done * kv_cold_layout_.row_bytes[(size_t) p])
                : nullptr;
        }
        kv_cold_layout_.unpack_rows(bounce.data(), m, dst_p);
        done += (int64_t) m;
    }
}

void Qwen4::kv_cold_write_interleaved(int cold_layer_idx, int64_t row0, int64_t n_rows,
                                      const uint8_t* const* plane_src) const {
    if (n_rows <= 0) return;
    const size_t row_stride = kv_cold_layout_.row_stride;
    const int n_planes = kv_cold_layout_.n_planes;
    if (row_stride == 0 || n_planes <= 0) return;
    thread_local std::vector<uint8_t> bounce;
    const size_t cap_rows = std::min<size_t>((size_t) n_rows, KvColdLayout::kChunkRows);
    const size_t need_cap = cap_rows * row_stride;
    if (bounce.size() < need_cap) bounce.resize(need_cap);
    for (int64_t done = 0; done < n_rows; ) {
        const size_t m = std::min<size_t>((size_t) (n_rows - done), KvColdLayout::kChunkRows);
        const uint8_t* src_p[KvColdLayout::kMaxPlanes] = {};
        for (int p = 0; p < n_planes; ++p) {
            src_p[p] = plane_src[p] + (size_t) done * kv_cold_layout_.row_bytes[(size_t) p];
        }
        kv_cold_layout_.pack_rows(src_p, m, bounce.data());
        kv_cold_pwrite(bounce.data(), m * row_stride,
                       kv_cold_layout_.row_offset(cold_layer_idx, row0 + done));
        done += (int64_t) m;
    }
}

void Qwen4::kv_cold_flush_slot(CacheSlot& S, bool already_synced) {
    if (kv_cold_fd_ < 0 || S.kv_cold_layer < 0 || S.kv_dirty_lo >= S.kv_dirty_hi) return;
    const int ring = kv_ring();
    if (ring <= 0) return;
    if (!already_synced) sync_st("kv_cold_flush");
    const int64_t lo = std::max(S.kv_dirty_lo, mounted_kv_rows_);
    const int64_t hi = S.kv_dirty_hi;
    if (lo >= hi) {
        S.kv_dirty_lo = S.kv_dirty_hi = 0;
        return;
    }
    if (kv_cold_layout_.interleaved) {
        Q4HkLayer L;
        hk_planes(S, L);
        const uint8_t* base[KvColdLayout::kMaxPlanes] = {};
        for (int p = 0; p < L.n_planes; ++p) {
            base[p] = static_cast<const uint8_t*>(gpu::host_view(L.plane[p].dev));
            if (!base[p]) throw std::runtime_error("kv_cold_flush: missing Metal host_view");
        }
        for (int64_t r = lo; r < hi; ) {
            const int p0 = (int) (r % ring);
            const int64_t m = std::min<int64_t>(hi - r, (int64_t) (ring - p0));
            const uint8_t* src_p[KvColdLayout::kMaxPlanes] = {};
            for (int p = 0; p < L.n_planes; ++p) {
                src_p[p] = base[p] + (size_t) p0 * kv_cold_layout_.row_bytes[(size_t) p];
            }
            kv_cold_write_interleaved(S.kv_cold_layer, r, m, src_p);
            r += m;
        }
    } else {
        auto flush_plane = [&](int plane_idx, const void* dev_ptr, size_t rb) {
            const auto* base = static_cast<const uint8_t*>(gpu::host_view(dev_ptr));
            if (!base) throw std::runtime_error("kv_cold_flush: missing Metal host_view");
            for (int64_t r = lo; r < hi; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(hi - r, ring - p0);
                kv_cold_pwrite(base + (size_t) p0 * rb, (size_t) m * rb,
                               kv_cold_offset(S.kv_cold_layer, plane_idx, r));
                r += m;
            }
        };
        if (nvfp4_kv()) {
            const size_t rb = nvfp4_row_bytes();
            flush_plane(0, S.k_nvfp4, rb);
            flush_plane(1, S.v_nvfp4, rb);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t crow = (size_t) n_kv_ * (size_t) head_dim_;
            const size_t srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
            flush_plane(0, S.k_codes, crow);
            flush_plane(1, S.v_codes, crow);
            flush_plane(2, S.k_scales, srow);
            flush_plane(3, S.v_scales, srow);
        } else {
            const size_t rb = (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
            flush_plane(0, S.keys, rb);
            flush_plane(1, S.vals, rb);
        }
    }
    S.kv_cold_written_hi = std::max(S.kv_cold_written_hi, hi);
    S.kv_dirty_lo = S.kv_dirty_hi = 0;
}

void Qwen4::kv_cold_flush_all(bool already_synced) {
    if (kv_cold_fd_ < 0) return;
    bool synced = already_synced;
    for (CacheSlot& S : slots_) {
        if (S.kv_cold_layer >= 0 && S.kv_dirty_lo < S.kv_dirty_hi) {
            kv_cold_flush_slot(S, synced);
            synced = true;
        }
    }
}

void Qwen4::kv_cold_restore_ring_range(const CacheSlot& S, int64_t r_lo, int64_t r_hi) const {
    const int ring = kv_ring();
    if (kv_cold_fd_ < 0 || S.kv_cold_layer < 0 || ring <= 0 || r_hi <= r_lo) return;
    if (kv_cold_layout_.interleaved) {
        Q4HkLayer L;
        hk_planes(S, L);
        uint8_t* base[KvColdLayout::kMaxPlanes] = {};
        bool any_plane = false;
        for (int p = 0; p < L.n_planes; ++p) {
            if (!L.plane[p].dev) continue;
            base[p] = static_cast<uint8_t*>(gpu::host_view(L.plane[p].dev));
            if (!base[p]) throw std::runtime_error("kv_cold_restore_ring_range: missing Metal host_view");
            any_plane = true;
        }
        if (!any_plane) return;
        for (int64_t r = r_lo; r < r_hi; ) {
            const int p0 = (int) (r % ring);
            const int64_t m = std::min<int64_t>(r_hi - r, (int64_t) (ring - p0));
            uint8_t* dst_p[KvColdLayout::kMaxPlanes] = {};
            for (int p = 0; p < L.n_planes; ++p) {
                dst_p[p] = base[p]
                    ? (base[p] + (size_t) p0 * kv_cold_layout_.row_bytes[(size_t) p])
                    : nullptr;
            }
            kv_cold_read_interleaved(S.kv_cold_layer, r, m, dst_p);
            r += m;
        }
        return;
    }
    auto reload_plane = [&](int plane, void* dst_dev, size_t rb) {
        if (!dst_dev) return;
        auto* dst = static_cast<uint8_t*>(gpu::host_view(dst_dev));
        if (!dst) throw std::runtime_error("kv_cold_restore_ring_range: missing Metal host_view");
        for (int64_t r = r_lo; r < r_hi; ) {
            const int p0 = (int) (r % ring);
            const int m = (int) std::min<int64_t>(r_hi - r, ring - p0);
            kv_cold_pread(dst + (size_t) p0 * rb, (size_t) m * rb, kv_cold_offset(S.kv_cold_layer, plane, r));
            r += m;
        }
    };
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        reload_plane(0, S.k_nvfp4, row);
        reload_plane(1, S.v_nvfp4, row);
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        reload_plane(0, S.k_codes, crow);
        reload_plane(1, S.v_codes, crow);
        reload_plane(2, S.k_scales, srow);
        reload_plane(3, S.v_scales, srow);
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        reload_plane(0, S.keys, row);
        reload_plane(1, S.vals, row);
    }
}

void Qwen4::kv_cold_zero_rows(const CacheSlot& S, int64_t from, int64_t to) const {
    from = std::max(from, mounted_kv_rows_);
    const int64_t z_to = std::min(to, S.kv_cold_written_hi);
    if (kv_cold_fd_ < 0 || S.kv_cold_layer < 0 || z_to <= from) return;
    static const std::array<uint8_t, 65536> zeros{};
    if (kv_cold_layout_.interleaved) {
        size_t rem = (size_t) (z_to - from) * kv_cold_layout_.row_stride;
        int64_t off = kv_cold_layout_.row_offset(S.kv_cold_layer, from);
        while (rem > 0) {
            const size_t chunk = std::min(rem, zeros.size());
            kv_cold_pwrite(zeros.data(), chunk, off);
            off += (int64_t) chunk;
            rem -= chunk;
        }
        return;
    }
    for (int p = 0; p < kv_cold_layout_.n_planes; ++p) {
        const size_t rb = kv_cold_layout_.row_bytes[(size_t) p];
        size_t rem = (size_t) (z_to - from) * rb;
        int64_t off = kv_cold_offset(S.kv_cold_layer, p, from);
        while (rem > 0) {
            const size_t chunk = std::min(rem, zeros.size());
            kv_cold_pwrite(zeros.data(), chunk, off);
            off += (int64_t) chunk;
            rem -= chunk;
        }
    }
}

void Qwen4::hydrate_metal_hk_flat_prefix() {
    const int ring = kv_ring_base();
    if (ring <= 0) return;
    bool need_hydrate = false;
    for (const CacheSlot& S : slots_) {
        if (S.kv_cold_layer < 0) continue;
        const bool is_draft = (S.il == n_layer_);
        const int64_t live_rows = is_draft
                                      ? std::clamp<int64_t>(draft_pos_, 0, kv_rows_)
                                      : std::clamp<int64_t>(pos_, 0, kv_rows_);
        if (metal_hk_flat_prefix_needs_cold_hydrate(live_rows, ring, is_draft)) {
            need_hydrate = true;
            break;
        }
    }
    if (!need_hydrate) return;
    sync_st("metal hk flat prefill hydrate");
    for (CacheSlot& S : slots_) {
        if (S.kv_cold_layer < 0) continue;
        const bool is_draft = (S.il == n_layer_);
        const int64_t live_rows = is_draft
                                      ? std::clamp<int64_t>(draft_pos_, 0, kv_rows_)
                                      : std::clamp<int64_t>(pos_, 0, kv_rows_);
        if (!metal_hk_flat_prefix_needs_cold_hydrate(live_rows, ring, is_draft)) continue;
        Q4HkLayer L;
        hk_planes(S, L);
        if (L.n_planes <= 0 || !L.plane[0].dev) continue;
        uint8_t* dst[KvColdLayout::kMaxPlanes] = {};
        for (int p = 0; p < L.n_planes; ++p) {
            dst[p] = static_cast<uint8_t*>(gpu::host_view(L.plane[p].dev));
            if (!dst[p]) throw std::runtime_error("hydrate_metal_hk_flat_prefix: missing Metal host_view");
        }
        if (kv_cold_layout_.interleaved) {
            kv_cold_read_interleaved(S.kv_cold_layer, 0, live_rows, dst);
        } else {
            for (int p = 0; p < L.n_planes; ++p) {
                kv_cold_pread(dst[p], (size_t) live_rows * (size_t) L.plane[p].row_bytes,
                              kv_cold_offset(S.kv_cold_layer, p, 0));
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
}

void Qwen4::restore_metal_hk_flat_rollback_rings() {
    const int ring = kv_ring();
    if (ring <= 0 || kv_cold_fd_ < 0) return;
    bool restored = false;
    for (const CacheSlot& S : slots_) {
        if (S.kv_cold_layer < 0) continue;
        const bool is_draft = (S.il == n_layer_);
        const int64_t live_rows = is_draft ? draft_pos_ : pos_;
        if (!metal_hk_flat_prefix_needs_cold_hydrate(live_rows, ring, is_draft)) continue;
        const int64_t r_lo = std::max<int64_t>(0, live_rows - ring);
        kv_cold_restore_ring_range(S, r_lo, live_rows);
        restored = true;
    }
    if (restored) std::atomic_thread_fence(std::memory_order_release);
}

bool Qwen4::zero_draft_gap_metal_flat(int64_t from, int64_t to) {
    from = std::max<int64_t>(0, from);
    if (to <= from) return true;
    sync_st("zero draft gap flat");
    const int64_t z_to = std::min<int64_t>(to, kv_rows_);
    const size_t kv_stride = (size_t) n_kv_ * (size_t) head_dim_;
    auto zero_flat_plane = [&](void* dev_ptr, size_t rb) {
        if (!dev_ptr || z_to <= from) return;
        zero_vram(static_cast<uint8_t*>(dev_ptr) + (size_t) from * rb, (size_t) (z_to - from) * rb);
    };
    for (CacheSlot& S : slots_) {
        if (S.il != n_layer_) continue;
        if (kv_cold_fd_ >= 0 && S.kv_cold_layer >= 0) kv_cold_zero_rows(S, from, to);
        if (nvfp4_kv()) {
            const size_t rb = nvfp4_row_bytes();
            zero_flat_plane(S.k_nvfp4, rb);
            zero_flat_plane(S.v_nvfp4, rb);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
            zero_flat_plane(S.k_codes, kv_stride);
            zero_flat_plane(S.v_codes, kv_stride);
            zero_flat_plane(S.k_scales, srow);
            zero_flat_plane(S.v_scales, srow);
        } else {
            const size_t rb = kv_stride * sizeof(uint16_t);
            zero_flat_plane(S.keys, rb);
            zero_flat_plane(S.vals, rb);
        }
        const Block& B = blocks_[(size_t) S.il];
        if (B.idx_block > 0) {
            if (S.idx_raw_ring) {
                zero_vram(S.idx_raw_ring, (size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float));
            }
            if (has_idx_pool(S)) {
                const size_t n_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                const size_t first_blk = (size_t) (from / B.idx_block);
                const size_t end_blk = std::min(n_blocks, (size_t) ((to + B.idx_block - 1) / B.idx_block));
                if (end_blk > first_blk) {
                    const size_t blk_b = idx_pool_block_bytes();
                    zero_vram(static_cast<uint8_t*>(idx_pool_ptr(S)) + first_blk * blk_b,
                              (end_blk - first_blk) * blk_b);
                }
            }
        }
    }
    return true;
}

void Qwen4::emit_hk_prof_stats() noexcept {
    if (hk_calls_ <= 0) return;
    std::fprintf(stderr,
                 "strata-poly: qwen4 hk_attend: calls=%lld miss=%lld probe_sync=%.1fms pread=%.1fms resolve=%.1fms\n",
                 (long long) hk_calls_, (long long) hk_miss_total_,
                 hk_probe_sync_ms_, hk_pread_ms_, hk_resolve_ms_);
    hk_calls_ = 0;
    hk_miss_total_ = 0;
    hk_probe_sync_ms_ = 0.0;
    hk_pread_ms_ = 0.0;
    hk_resolve_ms_ = 0.0;
}
#endif

// ---- State & Cache Serialization (Conversations / Checkpoints) ----

void Qwen4::save_run(int il, int64_t pos, uint8_t* dst) { save_slots(il, pass_of(il), pos, dst); }

void Qwen4::save_extra_only(uint8_t* dst) {
    if (extra_bytes_ == 0 || !dst) return;
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos_ >= s + 1) ? rg[(size_t) ((pos_ - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il) || B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) continue;
        uint8_t* edst = dst + S.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const bool compact = compact_idx_slot(B);
        const int tail = (int) (pos_ % B.idx_block);
        std::memset(edst, 0, (size_t) extra_idx_rows(B) * row_b);
        for (int k = 0; k < tail; ++k) {
            const int64_t pt = pos_ - tail + k;
            const int slot = (int) (pt & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)),
               "save extra idx raw tail");
        }
        if (compact && pos_ >= B.idx_block) {
            const int64_t b_last = pos_ / B.idx_block - 1;
            const float* b_src = nullptr;
#if defined(STRATA_POLY_HAS_KV_COW)
            const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
            if (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX) {
                const auto ip = kv_cow_buf_view(bound_, S.idx_pool_buf_idx);
                if (b_last < ip.pfx_blocks) {
                    if (ip.pfx) b_src = static_cast<const float*>(ip.pfx) + (size_t) b_last * idx_dim_;
                } else if (S.idx_pool) {
                    b_src = S.idx_pool + (size_t) (b_last - ip.pfx_blocks) * idx_dim_;
                }
            } else
#endif
            if (S.idx_pool) {
                b_src = S.idx_pool + (size_t) b_last * idx_dim_;
            }
            if (b_src) {
                ck(cudaMemcpyAsync(edst + (size_t) (B.idx_block - 1) * row_b, b_src, row_b,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "save extra compact idx tail block");
            }
        }
    }
}

bool Qwen4::supports_in_pass_mark(int call_rows, int mark_row) const noexcept {
#if defined(STRATA_POLY_HIP_F16_WMMA)
    static const bool in_pass_on = [] {
        const char* v = std::getenv("STRATA_POLY_IN_PASS_MARK");
        return !(v && v[0] == '0');
    }();
    if (!in_pass_on) return false;
    const int rem = call_rows - mark_row;
    if (loop_on() || recording_ || snap_bits_ || gdn_state_bf16_ || opt_.dump || !images_.empty() ||
        prompt_lent_ || work_lent_ || !mmq_ || mqx_ == nullptr || !q4_gdn_prompt_enabled() ||
        !hip_f16_wmma_enabled()) {
        return false;
    }
    if (mark_row < 16 || rem < 1 || rem > 24 || call_rows > rows_ || call_rows < 32) return false;
    if (has_ple_ && (ple_ngram_ + rem > kPleRing)) return false;
    if (s_dim_ != 128 || k_heads_ != 16 || (v_heads_ != 32 && v_heads_ != 48)) return false;
    if (((reinterpret_cast<uintptr_t>(mqx_) & 7u) != 0u) ||
        (size_t) call_rows * (size_t) d_inner_ * sizeof(uint16_t) > mqx_bytes_) {
        return false;
    }
    for (int il = lo_; il < hi_; ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!B.gdn) continue;
        if (!B.wo.p || B.wo.n_in != d_inner_ || B.wo.n_out != n_embd_ ||
            ((B.wo.type == kTypeF32 || B.wo.type == kTypeBF16) && (reinterpret_cast<uintptr_t>(B.wo.p) & 15u) != 0u) ||
            !hip_f16_wmma_dense_takes((int) B.wo.type, B.wo.n_out, B.wo.n_in)) {
            return false;
        }
    }
    return true;
#elif defined(STRATA_GPU_METAL)
    static const bool in_pass_on = [] {
        const char* v = std::getenv("STRATA_POLY_IN_PASS_MARK");
        return !(v && v[0] == '0');
    }();
    if (!in_pass_on) return false;
    const int rem = call_rows - mark_row;
    if (loop_on() || recording_ || snap_bits_ || gdn_state_bf16_ || opt_.dump || !images_.empty() ||
        prompt_lent_ || work_lent_ || !opt_.metal_optimize || !poly::metal_prefill_a10_gdn_enabled() ||
        !poly::metal_gdn_mpp_v2_ready() || !metal_gdn_strided_enabled()) {
        return false;
    }
    if (mark_row < 16 || rem < 1 || rem > 24 || call_rows > rows_ || call_rows > buf_rows_ || call_rows < 17) {
        return false;
    }
    if (has_ple_ && (ple_ngram_ + rem > kPleRing)) return false;
    if (s_dim_ != 128 || k_heads_ <= 0 || v_heads_ <= 0 || (v_heads_ % k_heads_) != 0) return false;
    if (qkv_ == nullptr || gated_ == nullptr) return false;
    return true;
#else
    (void) call_rows;
    (void) mark_row;
    return false;
#endif
}

void Qwen4::save_ple_state_at(const Block& B, int64_t pos, uint8_t* dst) {
    if (!B.has_ple || !B.ple_hist) return;
    const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
    const size_t ple_off = gdn_state_bf16_ ? ple_logical_off_ : (size_t) (B.ple_hist - state_);
    ck(cudaMemcpyAsync(dst + ple_off * sizeof(float), B.ple_hist, ple_n * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)), "save ple_hist");
    const int n_prev = ple_ngram_ - 1;
    int32_t prev[8];
    const auto& rg = ple_ring_[(size_t) bound_];
    for (int s = 0; s < n_prev; ++s)
        prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
    std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
}

void Qwen4::save_gdn_state_at(const CacheSlot& S, uint8_t* dst) {
    if (!S.past) return;
    if (gdn_state_bf16_) {
        const size_t past_n = size_t(3) * conv_dim_;
        const size_t s_n = size_t(v_heads_) * s_dim_ * s_dim_;
        ck(cudaMemcpyAsync(dst + S.logical_past_off * sizeof(float), S.past, past_n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save gdn past");
        ck(cudaMemcpyAsync(dst + S.logical_s_off * sizeof(float), S.s, s_n * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "save gdn state bf16");
    } else {
        const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (S.past - state_) * sizeof(float), S.past, n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save gdn state");
    }
}

void Qwen4::save_qsa_idx_state_at(const Block& B, const CacheSlot& S, int64_t pos, uint8_t* dst) {
    if (B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) return;
    uint8_t* edst = dst + state_n_ * sizeof(float) + S.extra_off;
    const size_t row_b = (size_t) idx_dim_ * sizeof(float);
    const bool compact = compact_idx_slot(B);
    const int tail = (int) (pos % B.idx_block);
    std::memset(edst, 0, (size_t) extra_idx_rows(B) * row_b);
    for (int k = 0; k < tail; ++k) {
        const int64_t pt = pos - tail + k;
        const int slot = (int) (pt & (kIdxRawRing - 1));
        ck(cudaMemcpyAsync(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                           cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
    }
    if (compact && pos >= B.idx_block) {
        const int64_t b_last = pos / B.idx_block - 1;
        const float* b_src = nullptr;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
        if (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX) {
            const auto ip = kv_cow_buf_view(bound_, S.idx_pool_buf_idx);
            if (b_last < ip.pfx_blocks) {
                if (ip.pfx) b_src = static_cast<const float*>(ip.pfx) + (size_t) b_last * idx_dim_;
            } else if (S.idx_pool) {
                b_src = S.idx_pool + (size_t) (b_last - ip.pfx_blocks) * idx_dim_;
            }
        } else
#endif
        if (S.idx_pool) {
            b_src = S.idx_pool + (size_t) b_last * idx_dim_;
        }
        if (b_src) {
            ck(cudaMemcpyAsync(edst + (size_t) (B.idx_block - 1) * row_b, b_src, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)), "save compact idx tail block");
        }
    }
}

void Qwen4::bco_pack_ple_call(Block& B, const Call& call) {
    const bool do_ple_mark =
        call.in_pass_mark >= 0 && call.in_pass_row > 0 && call.in_pass_row < call.m &&
        bco_in_pass_mark_dst_ != nullptr;
    struct InPassGuard {
        int& row;
        uint8_t*& dst;
        int prev_row;
        uint8_t* prev_dst;
        ~InPassGuard() {
            row = prev_row;
            dst = prev_dst;
        }
    } ple_mark_guard{in_pass_mark_row_, in_pass_mark_dst_, in_pass_mark_row_, in_pass_mark_dst_};
    in_pass_mark_row_ = do_ple_mark ? call.in_pass_row : 0;
    in_pass_mark_dst_ = do_ple_mark ? bco_in_pass_mark_dst_ : nullptr;
    ple(B, call.m);
}

void Qwen4::bco_pack_gdn_call(const Block& B, CacheSlot& S, const Call& call, size_t call_off) {
    const int m = call.m;
    const int qkv_str = B.wqkv_gate.p ? (conv_dim_ + d_inner_) : conv_dim_;
    const int z_str = B.wqkv_gate.p ? (conv_dim_ + d_inner_) : d_inner_;
    const int ab_str = B.beta_alpha.p ? (2 * v_heads_) : v_heads_;

    const auto run_gdn_seg = [&](int seg_off, int seg_m) {
        const size_t off = call_off + (size_t) seg_off;
        const float* qkv_src = B.wqkv_gate.p ? (qkv_gate_ + off * (size_t) (conv_dim_ + d_inner_))
                                             : (proj_ + off * (size_t) conv_dim_);
        const float* z_src = B.wqkv_gate.p ? (qkv_src + conv_dim_) : (z_ + off * (size_t) d_inner_);
        float* b_src = B.beta_alpha.p ? (beta_alpha_ + off * (size_t) (2 * v_heads_))
                                      : (beta_ + off * (size_t) v_heads_);
        float* a_src = B.beta_alpha.p ? (b_src + v_heads_) : (alpha_ + off * (size_t) v_heads_);
        float* gated_dst = gated_ + off * (size_t) d_inner_;

        bool call_done = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (seg_m >= 16 && B.beta_alpha.p && q4_gdn_prompt_enabled()) {
            const size_t work_bytes = qkv_work_bytes_ > 0 ? qkv_work_bytes_
                                                          : (size_t) buf_rows_ * (size_t) conv_dim_ * sizeof(float);
            if (gdn_state_bf16_) {
                const bool prompt_ok =
                    s_dim_ == 128 && k_heads_ == 16 && (v_heads_ == 32 || v_heads_ == 48) &&
                    qkv_src && z_src && a_src && b_src && fp(B.conv) && S.past && fp(B.dt) && fp(B.a) && S.s &&
                    fp(B.o_norm) && gated_dst && alpha_ && beta_ && qkv_ &&
                    (reinterpret_cast<uintptr_t>(qkv_src) & 15u) == 0u && (qkv_str & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(fp(B.conv)) & 15u) == 0u &&
                    work_bytes >= q4_gdn_prompt_work_bytes(seg_m, v_heads_);
                if (prompt_ok) {
                    if (float* f32_s = ensure_gdn_mma_f32_s()) {
                        const size_t s_n = (size_t) v_heads_ * (size_t) s_dim_ * (size_t) s_dim_;
                        q4_bf16_to_f32(S.s, f32_s, s_n, st_);
                        call_done = q4_gdn_prompt_fused(
                            qkv_src, qkv_str, z_src, z_str, a_src, b_src, ab_str,
                            fp(B.conv), S.past, fp(B.dt), fp(B.a), f32_s, fp(B.o_norm), gated_dst,
                            alpha_, beta_, qkv_, work_bytes,
                            s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, true, st_);
                        if (call_done) q4_f32_to_bf16(f32_s, S.s, s_n, st_);
                    }
                }
            } else {
                call_done = q4_gdn_prompt_fused(
                    qkv_src, qkv_str, z_src, z_str, a_src, b_src, ab_str,
                    fp(B.conv), S.past, fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_dst,
                    alpha_, beta_, qkv_, work_bytes,
                    s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, true, st_);
            }
        }
#elif defined(STRATA_GPU_METAL)
        if (opt_.metal_optimize && poly::metal_prefill_a10_gdn_enabled() && seg_m >= 16 && s_dim_ == 128 &&
            k_heads_ > 0 && v_heads_ > 0 && (v_heads_ % k_heads_) == 0) {
            call_done = poly::metal_gdn_mpp_v2_prefill(
                qkv_src, qkv_str, z_src, z_str, a_src, b_src, ab_str,
                fp(B.conv), S.past, fp(B.dt), fp(B.a), S.s, fp(B.o_norm),
                gated_dst, s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, /*sigmoid_gate=*/true, st_,
                gdn_state_bf16_);
        }
        if (!call_done && seg_m >= 64 && metal_gdn_strided_enabled()) {
            call_done = gdn_state_bf16_
                ? metal_gdn_conv4_step_sigmoid_strided_bf16_try(
                    qkv_src, qkv_str, S.past, fp(B.conv), a_src, b_src, ab_str,
                    fp(B.dt), fp(B.a), S.s, z_src, z_str, fp(B.o_norm), gated_dst, nullptr,
                    s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_)
                : gdn_conv4_step_sigmoid_strided_try(
                    qkv_src, qkv_str, S.past, fp(B.conv), a_src, b_src, ab_str,
                    fp(B.dt), fp(B.a), S.s, z_src, z_str, fp(B.o_norm), gated_dst, nullptr,
                    s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_);
        }
#endif
        if (!call_done && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && seg_m < 16) {
            q4_gdn_decode_fused(qkv_src, b_src, fp(B.conv), S.past, qkv_, alpha_, beta_,
                                fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_dst, nullptr,
                                s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_, nullptr, nullptr,
                                0, 0, (int) snap_dtype_, d_snap_ovf_
#if defined(STRATA_GPU_METAL)
                                , gdn_state_bf16_
#elif defined(STRATA_USE_HIP)
                                , nullptr
#elif !defined(STRATA_GPU_SYCL)
                                , gdn_state_bf16_
#endif
                                );
            call_done = true;
        }
        if (!call_done) {
            const float* c_proj = proj_ ? (proj_ + off * (size_t) conv_dim_) : nullptr;
            const float* c_z = z_ ? (z_ + off * (size_t) d_inner_) : nullptr;
            if (B.wqkv_gate.p) {
                if (seg_m == 1) {
                    c_proj = qkv_src;
                    c_z = z_src;
                } else {
                    if (!proj_ || !z_) throw std::logic_error("gdn: proj_/z_ split scratch omitted unexpectedly");
                    q4_split_2d(qkv_src, proj_ + off * (size_t) conv_dim_, z_ + off * (size_t) d_inner_,
                                conv_dim_, d_inner_, seg_m, st_);
                }
            }
            float* c_alpha = alpha_ + off * (size_t) v_heads_;
            float* c_beta = beta_ + off * (size_t) v_heads_;
            if (B.beta_alpha.p) {
                if (seg_m == 1) {
                    c_beta = b_src;
                    c_alpha = a_src;
                } else {
                    q4_split_2d(b_src, beta_ + off * (size_t) v_heads_, alpha_ + off * (size_t) v_heads_,
                                v_heads_, v_heads_, seg_m, st_);
                }
            }
            float* c_qkv = qkv_ + off * (size_t) conv_dim_;
            conv4_silu(c_proj, S.past, fp(B.conv), c_qkv, conv_dim_, seg_m, st_, nullptr, 0, 0,
                       (int) snap_dtype_, d_snap_ovf_);
#ifdef STRATA_POLY_GDN_MMA
            bool mma_done = false;
            if (gdn_mma_.enabled()) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                if (gdn_state_bf16_) {
                    if (strata::kernels::gdn_mma_shape(s_dim_, v_heads_, k_heads_, seg_m, false)) {
                        if (float* f32_s = ensure_gdn_mma_f32_s()) {
                            const size_t s_n = (size_t) v_heads_ * (size_t) s_dim_ * (size_t) s_dim_;
                            q4_bf16_to_f32(S.s, f32_s, s_n, st_);
                            mma_done = gdn_mma_step_sigmoid(c_qkv, c_alpha, c_beta, fp(B.dt), fp(B.a), f32_s, c_z,
                                                            fp(B.o_norm), gated_dst, s_dim_, v_heads_, k_heads_, seg_m,
                                                            rms_eps_, st_, false);
                            if (mma_done) q4_f32_to_bf16(f32_s, S.s, s_n, st_);
                        }
                    }
                } else
#endif
                {
                    mma_done = gdn_mma_step_sigmoid(c_qkv, c_alpha, c_beta, fp(B.dt), fp(B.a), S.s, c_z,
                                                    fp(B.o_norm), gated_dst, s_dim_, v_heads_, k_heads_, seg_m,
                                                    rms_eps_, st_, false);
                }
            }
            if (!mma_done) {
#endif
#if defined(STRATA_GPU_METAL)
            if (gdn_state_bf16_) {
                metal_gdn_step_sigmoid_bf16(c_qkv, c_alpha, c_beta, fp(B.dt), fp(B.a), S.s, c_z, fp(B.o_norm),
                                            gated_dst, s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_, nullptr, 0, 0,
                                            (int) snap_dtype_, d_snap_ovf_);
            } else
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (gdn_state_bf16_) {
                cuda_gdn_step_sigmoid_bf16(c_qkv, c_alpha, c_beta, fp(B.dt), fp(B.a), S.s, c_z, fp(B.o_norm),
                                           gated_dst, s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_, nullptr, 0, 0,
                                           (int) snap_dtype_, d_snap_ovf_);
            } else
#endif
            gdn_step_sigmoid(c_qkv, c_alpha, c_beta, fp(B.dt), fp(B.a), S.s, c_z, fp(B.o_norm), gated_dst,
                             s_dim_, v_heads_, k_heads_, seg_m, rms_eps_, st_, nullptr, 0, 0,
                             (int) snap_dtype_, d_snap_ovf_);
#ifdef STRATA_POLY_GDN_MMA
            }
#endif
        }
    };
    const bool do_call_mark =
        call.in_pass_mark >= 0 && call.in_pass_row > 0 && call.in_pass_row < m &&
        bco_in_pass_mark_dst_ != nullptr;
    if (do_call_mark) {
        const int m1 = call.in_pass_row;
        run_gdn_seg(0, m1);
        save_gdn_state_at(S, bco_in_pass_mark_dst_);
        run_gdn_seg(m1, m - m1);
    } else {
        run_gdn_seg(0, m);
    }
}

void Qwen4::bco_pack_qsa_idx_mark(const Block& B, const CacheSlot& S, const Call& call, size_t call_off,
                                  int64_t call_turn, int64_t pfx_blocks) {
    const int m1 = call.in_pass_row;
    const float* c_idx_kraw = idx_kraw_ + call_off * (size_t) idx_dim_;
    idx_store_pool_raw(c_idx_kraw, fp(B.idx_k_norm), S.idx_raw_ring, idx_pool_ptr(S),
                       B.idx_block, call.pos, call_turn, m1, nullptr, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                       , (int32_t) pfx_blocks
#endif
                       );
    save_qsa_idx_state_at(B, S, call.pos + m1, bco_in_pass_mark_dst_);
    idx_store_pool_raw(c_idx_kraw + (size_t) m1 * (size_t) idx_dim_, fp(B.idx_k_norm),
                       S.idx_raw_ring, idx_pool_ptr(S), B.idx_block, call.pos + m1,
                       turn(call.pos + m1), call.m - m1, nullptr, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                       , (int32_t) pfx_blocks
#endif
                       );
#if !defined(STRATA_POLY_HAS_KV_COW)
    (void) pfx_blocks;
#endif
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) { save_slots(il, -1, pos, dst); }

void Qwen4::save_slots(int il, int pass, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist && pass <= 0) {
        const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
        const size_t ple_off = gdn_state_bf16_ ? ple_logical_off_ : (size_t) (B.ple_hist - state_);
        save_d2h(dst + ple_off * sizeof(float), B.ple_hist, ple_n * sizeof(float), "save ple_hist");
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    const int p0 = pass < 0 ? 0 : pass;
    const int p1 = (pass < 0 && loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : (p0 + 1);
    for (int p = p0; p < p1; ++p) {
        const CacheSlot& S = slots_[(size_t) slot_of(il, p)];
        if (S.past) {
            if (gdn_state_bf16_) {
                const size_t past_n = size_t(3) * conv_dim_;
                const size_t s_n = size_t(v_heads_) * s_dim_ * s_dim_;
                save_d2h(dst + S.logical_past_off * sizeof(float), S.past, past_n * sizeof(float), "save gdn past");
                save_d2h(dst + S.logical_s_off * sizeof(float), S.s, s_n * sizeof(uint16_t), "save gdn state bf16");
            } else {
                const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
                save_d2h(dst + (size_t) (S.past - state_) * sizeof(float), S.past, n * sizeof(float), "save gdn state");
            }
        }
        if (!B.gdn && B.idx_block > 0 && S.idx_raw_ring) {
            uint8_t* edst = dst + state_n_ * sizeof(float) + S.extra_off;
            const size_t row_b = (size_t) idx_dim_ * sizeof(float);
            const bool compact = compact_idx_slot(B);
            const int tail = (int) (pos % B.idx_block);
            std::memset(edst, 0, (size_t) extra_idx_rows(B) * row_b);
            for (int k = 0; k < tail; ++k) {
                const int64_t pt = pos - tail + k;
                const int slot = (int) (pt & (kIdxRawRing - 1));
                save_d2h(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                         "save idx raw tail");
            }
            if (compact && pos >= B.idx_block) {
                const int64_t b_last = pos / B.idx_block - 1;
                const float* b_src = nullptr;
#if defined(STRATA_POLY_HAS_KV_COW)
                const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
                if (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX) {
                    const auto ip = kv_cow_buf_view(bound_, S.idx_pool_buf_idx);
                    if (b_last < ip.pfx_blocks) {
                        if (ip.pfx) b_src = static_cast<const float*>(ip.pfx) + (size_t) b_last * idx_dim_;
                    } else if (S.idx_pool) {
                        b_src = S.idx_pool + (size_t) (b_last - ip.pfx_blocks) * idx_dim_;
                    }
                } else
#endif
                if (S.idx_pool) {
                    b_src = S.idx_pool + (size_t) b_last * idx_dim_;
                }
                if (b_src) {
                    save_d2h(edst + (size_t) (B.idx_block - 1) * row_b, b_src, row_b,
                             "save compact idx tail block");
                }
            }
        }
    }
}

void Qwen4::restore_extra_only(const uint8_t* src, int64_t pos) {
    invalidate_qsa_gather_epoch();
    if (src && has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        std::memcpy(prev, src + ple_extra_off_, (size_t) n_prev * sizeof(int32_t));
        auto& rg = ple_ring_[(size_t) bound_];
        rg.fill(ple_eos_);
        for (int s = 0; s < n_prev; ++s)
            if (pos >= s + 1) rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] = prev[s];
    }
    bool copied = false;
    if (src) {
        for (const CacheSlot& S : slots_) {
            const Block& B = blocks_[(size_t) S.il];
            if (!runs(S.il) || B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) continue;
            const uint8_t* esrc = src + S.extra_off;
            const size_t row_b = (size_t) idx_dim_ * sizeof(float);
            const int tail = (int) (pos % B.idx_block);
            for (int k = 0; k < tail; ++k) {
                const int64_t p = pos - tail + k;
                const int slot = (int) (p & (kIdxRawRing - 1));
                h2d(S.idx_raw_ring + (size_t) slot * idx_dim_, esrc + (size_t) k * row_b, row_b);
                copied = true;
            }
            if (compact_idx_slot(B) && pos >= B.idx_block && S.idx_pool) {
                const int64_t b_last = pos / B.idx_block - 1;
#if defined(STRATA_POLY_HAS_KV_COW)
                const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
#else
                const int64_t pfx_blks = 0;
#endif
                if (b_last >= pfx_blks) {
                    h2d(S.idx_pool + (size_t) (b_last - pfx_blks) * idx_dim_,
                        esrc + (size_t) (B.idx_block - 1) * row_b, row_b);
                    copied = true;
                }
            }
        }
    }
    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");
#if defined(STRATA_GPU_METAL)
    if (bound_ == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (metal_win_batch_df2_active()) {
            invalidate_df2_batch_early();
            ensure_df2_seqs();
            if (co_df2_deferred_upload_ && !co_df2_seqs_.empty()) {
                co_df2_seqs_.erase(
                    std::remove_if(co_df2_seqs_.begin(), co_df2_seqs_.end(),
                                   [&](const CoDf2Entry& e) { return e.seq == bound_; }),
                    co_df2_seqs_.end());
                if (co_df2_seqs_.empty()) co_df2_deferred_upload_ = false;
            }
            if (bound_ >= 0 && bound_ < (int) df2_seqs_.size()) {
                if (bound_ == 0) {
                    clear_fused_draft();
                    df2_early_pos0_ = 0;
                    df2_early_n_ = 0;
                    df2_fused_pos0_ = 0;
                    df2_fused_n_ = 0;
                }
                df2_->reset_slot(bound_);
                df2_seqs_[(size_t) bound_] = make_synced_df2_seq(0);
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else if (df2_multi_on_) {
            if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                df2_->reset_slot(bound_);
                df2_slots_[(size_t) bound_] = Df2SlotState{};
                if (df2_landing_owner_ == bound_) df2_landing_owner_ = -1;
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else
#endif
        if (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings()) {
            clear_fused_draft();
            df2_->reset_slot(bound_);
            if ((size_t) bound_ < df2_slot_synced_pos_.size()) {
                df2_slot_synced_pos_[(size_t) bound_] = 0;
                df2_slot_warm_tokens_[(size_t) bound_] = 0;
            }
            if (df2_owner_seq_ == bound_) {
                df2_pending_pos0_ = 0;
                df2_pending_n_ = 0;
                df2_early_pos0_ = 0;
                df2_early_n_ = 0;
                df2_fused_pos0_ = 0;
                df2_fused_n_ = 0;
                df2_ring_dirty_ = false;
                df2_ring_start_ = -1;
                df2_ring_end_ = 0;
                df2_synced_pos_ = 0;
                df2_warm_tokens_ = 0;
            }
        } else if (!hybrid_df2_enabled() || df2_owner_seq_ == bound_ || df2_owner_seq_ < 0) {
            clear_fused_draft();
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_synced_pos_ = -1;
            df2_warm_tokens_ = 0;
        }
    }
    if (BasinKvPool* pool = basinkv_cur()) {
        pool->truncate_all((int32_t) pos, st_);
        return;
    }
#if defined(STRATA_GPU_METAL)
    truncate_mounted_kv_for_pos(pos);
#endif
    sync_hot_ring(pos);
}

int Qwen4::clear_stale_kv_at_restore(int64_t pos) {
    if (basinkv_on() || slots_.empty()) return (int) cudaSuccess;
    const int64_t max_rows = (int64_t) opt_.max_context;
    if (pos < 0) pos = 0;
    if (pos >= max_rows) return (int) cudaSuccess;
    // kv_alloc() cuts a cache to --kv-resident rows; kv_alloc_lazy() and seq_alloc() pools keep all of max_context.
    int64_t cap_rows = strata::core::kv_restore_cap_rows(max_rows, opt_.kv_resident);
#if defined(STRATA_GPU_METAL)
    if (metal_hk_flat_prefill_active_) {
        cap_rows = std::min<int64_t>(max_rows, std::max<int64_t>(cap_rows, kv_rows_));
    }
#endif
    const int ring = kv_ring();
    int64_t pfx_len = 0;
    int64_t pfx_blks = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (ring == 0) {
        pfx_len = seq_kv_cow_pfx_len(bound_);
        pfx_blks = seq_kv_cow_pfx_blocks(bound_);
    }
#endif
    // A ring stores logical row r in physical cell r % ring.  sync_hot_ring() has just rewritten every cell
    // backed by the restored hot rows, so only cells [pos, ring) can still hold rows at/above pos; without a
    // ring the rows are direct (or shifted by pfx_len when KV CoW mounts a shared prefix).
    // Host mirrors always hold all max_context logical rows.
    int64_t v0 = 0, v1 = 0;
    strata::core::kv_restore_device_row_span(pos, cap_rows, ring, pfx_len, v0, v1);
    cudaError_t rc = cudaSuccess;
    auto zero_span = [&](const void* p, size_t row_bytes, int64_t r0, int64_t r1, const char* what) {
        if (rc == cudaSuccess && p) {
            rc = (cudaError_t) kv_zero_rows(p, row_bytes, r0, r1, what);
        }
    };
    auto zero = [&](const void* p, size_t row_bytes, const char* what) {
        zero_span(p, row_bytes, v0, v1, what);
    };
    auto zero_host = [&](const void* p, size_t row_bytes) {
        strata::core::kv_restore_zero_host_rows(const_cast<void*>(p), row_bytes, pos, max_rows);
    };
    const bool slab_q8 = kv_codes_slab_ != nullptr;
    if (slab_q8) {
        // Q8_0 without a ring keeps every attention layer's K/V in two shared slabs: one row is one whole slab row.
        zero(kv_codes_slab_, kv_rs_, "q8_0 codes slab");
        zero(kv_scales_slab_, kv_rs_ / 32 * sizeof(uint16_t), "q8_0 scales slab");
    }
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t row = width * sizeof(uint16_t);
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t nvfp4_row = nvfp4_kv() ? nvfp4_row_bytes() : 0;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        // Under batch_hostkv_on(), QSA layers share one contiguous VRAM buffer laid out as
        // [seq0_ring | ... | seqK_ring | shared_cache | bypass]. Offset into bound_'s own ring slice
        // so restoring a non-zero sequence never wipes sequence 0's live KV ring.
        const int64_t ring_base =
            (batch_hostkv_on() && B.idx_block > 0 && bound_ > 0) ? (int64_t) bound_ * (int64_t) ring : 0;
        const int64_t sv0 = v0 + ring_base, sv1 = v1 + ring_base;
        auto zero_slot = [&](const void* p, size_t row_bytes, const char* what) {
            zero_span(p, row_bytes, sv0, sv1, what);
        };
        if (nvfp4_kv()) {
            zero_slot(S.k_nvfp4, nvfp4_row, "nvfp4 k");
            zero_slot(S.v_nvfp4, nvfp4_row, "nvfp4 v");
            zero_host(S.h_k_nvfp4, nvfp4_row);
            zero_host(S.h_v_nvfp4, nvfp4_row);
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            zero_slot(S.k_q4, q4_row, "q4_0 k_q4");
            zero_slot(S.v_q4, q4_row, "q4_0 v_q4");
            zero_slot(S.k_codes, codes_row, "q4_0 k_codes");
            zero_slot(S.v_codes, codes_row, "q4_0 v_codes");
            zero_slot(S.k_scales, scales_row, "q4_0 k_scales");
            zero_slot(S.v_scales, scales_row, "q4_0 v_scales");
            zero_host(S.h_k_q4, q4_row);
            zero_host(S.h_v_q4, q4_row);
        } else if (k8v4_kv()) {
            zero_slot(S.k_codes, codes_row, "k8v4 k_codes");
            zero_slot(S.v_codes, codes_row, "k8v4 v_codes");
            zero_slot(S.k_scales, scales_row, "k8v4 k_scales");
            zero_slot(S.v_scales, scales_row, "k8v4 v_scales");
            zero_host(S.h_k_codes, codes_row);
            zero_host(S.h_k_scales, scales_row);
            zero_host(S.h_v_q4, q4_row);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            if (!slab_q8) {
                zero_slot(S.k_codes, codes_row, "q8_0 k_codes");
                zero_slot(S.v_codes, codes_row, "q8_0 v_codes");
                zero_slot(S.k_scales, scales_row, "q8_0 k_scales");
                zero_slot(S.v_scales, scales_row, "q8_0 v_scales");
            }
            zero_host(S.h_k_codes, codes_row);
            zero_host(S.h_v_codes, codes_row);
            zero_host(S.h_k_scales, scales_row);
            zero_host(S.h_v_scales, scales_row);
        } else {
            zero_slot(S.keys, row, "fp16 keys");
            zero_slot(S.vals, row, "fp16 vals");
            zero_host(S.h_keys, row);
            zero_host(S.h_vals, row);
        }
        void* idx_p = idx_pool_ptr(S);
        if (idx_p && B.idx_block > 0) {
            // The restore reloaded the index blocks ending at or before pos; the block holding row pos was
            // not reloaded (or belongs to the retired continuation) and keeps a stale block key.
            int64_t b0 = 0, blocks_alloc = 0;
            strata::core::kv_restore_idx_block_span(pos, cap_rows, (int64_t) opt_.max_context, kv_ring_alloc(),
                                                    B.idx_block, pfx_blks, b0, blocks_alloc);
            if (rc == cudaSuccess && b0 < blocks_alloc)
                rc = (cudaError_t) kv_zero_rows(idx_p, idx_pool_block_bytes(), b0, blocks_alloc,
                                                idx_pool_fp16() ? "qsa idx_pool_f16" : "qsa idx_pool");
        }
    }
    return (int) rc;
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    restore_extra_only(src, pos);
    // Cold restore only (burst_keep()'s rollback calls restore_extra_only() directly and re-runs the tokens):
    // zero the rows and index blocks the restored prefix no longer backs before any step reads them.
    const int clear_rc = clear_stale_kv_at_restore(pos);
    if (clear_rc != 0)
        throw std::runtime_error(std::string("Qwen4::load_extra: clear stale KV above restored position ") +
                                 std::to_string(pos) + ": " + cudaGetErrorString((cudaError_t) clear_rc));
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (metal_win_batch_df2_active()) {
            // restore_extra_only() already reset bound_'s slot and batch state; cold restore resets slice tier.
            if (bound_ >= 0 && bound_ < (int) df2_seqs_.size()) {
                df2_->reset_slice_tier(bound_);
            }
        } else if (df2_multi_on_) {
            if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                df2_->reset_slot(bound_);
                df2_->reset_slice_tier(bound_);
                df2_slots_[(size_t) bound_] = Df2SlotState{};
                if (df2_landing_owner_ == bound_) df2_landing_owner_ = -1;
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else
#endif
        if (batch_df2_on_) {
            // restore_extra_only() already reset only bound_'s slot ring and owner state.
        } else {
            df2_->reset();
#if defined(STRATA_GPU_METAL) || (!defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__))
            df2_->reset_slice_tier(-1);
#if !defined(STRATA_GPU_METAL)
            df2_mega_obs_valid_ = false;
#endif
#endif
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    }
    if (dmtp_) {
        dmtp_->reset();
        dmtp_pending_pos0_ = 0;
        dmtp_pending_n_ = 0;
        dmtp_early_pos0_ = 0;
        dmtp_early_n_ = 0;
        dmtp_ring_dirty_ = false;
        dmtp_ring_start_ = -1;
        dmtp_ring_end_ = 0;
        dmtp_in_window_out_ = false;
        dmtp_last_anchor_ = -1;
        dmtp_last_offered_ = 0;
        dmtp_conf_adapt_.reset();
    }
}

#if !defined(STRATA_GPU_SYCL)
namespace {
uint64_t df2_state_fingerprint(const uint8_t* state, size_t bytes, int64_t pos) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(pos));
    mix(static_cast<uint64_t>(bytes));
    if (!state || bytes == 0) return h;
    const size_t n64 = bytes >> 3;
    const size_t step = n64 > 512 ? (n64 / 512) : 1;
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
    return h;
}
}  // namespace
#endif

#if defined(STRATA_GPU_METAL)
bool Qwen4::wants_mid_read_state_saved() const noexcept {
    return df2_ != nullptr && metal_detail::metal_df2_ring_cache_enabled();
}
#endif

void Qwen4::on_state_saved(const uint8_t* state, size_t bytes, int64_t pos) {
#if defined(STRATA_GPU_METAL)
    if (!metal_detail::metal_df2_ring_cache_enabled()) return;
#endif
#if !defined(STRATA_GPU_SYCL)
    if (!df2_ || !state || bytes == 0 || pos < 32) return;
#if defined(STRATA_GPU_METAL)
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;

    int mode = 0;  // 0 = solo, 1 = win_batch, 2 = multi
    int slot = 0;
    int64_t synced = df2_synced_pos_;
    int64_t warm = df2_warm_tokens_;
    if (metal_win_batch_df2_active()) {
        mode = 1;
        ensure_df2_seqs();
        if (bound_ < 0 || bound_ >= (int) df2_seqs_.size() || bound_ >= DFlash2Drafter::kMaxBatchSlots) return;
        if (co_df2_deferred_upload_) {
            for (const auto& e : co_df2_seqs_) {
                if (e.seq == bound_) {
                    launch_co_df2_deferred_async();
                    break;
                }
            }
        }
        slot = bound_;
        synced = df2_seqs_[(size_t) bound_].synced_pos;
        warm = df2_seqs_[(size_t) bound_].warm_tokens;
    } else if (df2_multi_on_) {
        mode = 2;
        if (bound_ < 0 || bound_ >= (int) df2_slots_.size() || bound_ >= df2_->n_slot_rings()) return;
        slot = bound_;
        synced = df2_slots_[(size_t) bound_].synced_pos;
        warm = df2_slots_[(size_t) bound_].warm_tokens;
    } else {
        if (df2_owner_seq_ != bound_ && df2_owner_seq_ >= 0) return;
        slot = 0;
        synced = df2_synced_pos_;
        warm = df2_warm_tokens_;
    }

    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : DFlash2Drafter::kRing;
    const int64_t delta = synced - pos;
    const int64_t max_warm_at_pos =
        (delta == 0) ? std::min<int64_t>(pos, std::min<int64_t>(warm, keep))
                     : std::min<int64_t>(pos, std::min<int64_t>(warm, keep) - delta);
    if (delta < 0 || delta >= keep || max_warm_at_pos < 32) return;

    const uint64_t key = df2_state_fingerprint(state, bytes, pos);
    Df2RingSnap* existing = nullptr;
    for (auto& e : df2_ring_cache_) {
        if (e.key == key && e.pos == pos && e.buf.size() == rbytes) {
            existing = &e;
            break;
        }
    }
    if (existing && existing->warm_tokens >= max_warm_at_pos) {
        existing->stamp = ++df2_ring_cache_clock_;
        return;
    }

    if (mode == 1) {
        invalidate_df2_batch_early();
        if (bound_ == 0 && df2_early_n_ > 0) {
            std::string e;
            (void) df2_->early_commit_sync(e);
            df2_early_n_ = 0;
        }
        flush_df2_seq_pending(bound_);
        if (df2_ring_dirty_ && df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring_slot(bound_, df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        }
    } else if (mode == 2) {
        flush_df2_landing(bound_);
        flush_df2_multi_taps(bound_);
        if (df2_ring_dirty_ && df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        }
    } else {
        if (df2_early_n_ > 0) {
            std::string e;
            (void) df2_->early_commit_sync(e);
            df2_early_n_ = 0;
        }
        if (df2_pending_n_ > 0) flush_df2_pending();
        if (df2_ring_dirty_ && df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        }
    }

    if (df2_ring_save_tmp_.size() != rbytes) df2_ring_save_tmp_.resize(rbytes);
    int32_t epoch = 1;
    std::string err;
    if (!df2_->save_slot_ring_host(slot, df2_ring_save_tmp_.data(), epoch, err)) return;

    const size_t tag_bytes = size_t(DFlash2Drafter::kRing) * sizeof(int64_t);
    if (rbytes < tag_bytes) return;
    auto* tag_host = reinterpret_cast<int64_t*>(df2_ring_save_tmp_.data() + (rbytes - tag_bytes));
    const int64_t actual_warm = sanitize_df2_ring_tags_at_pos(tag_host, pos, synced, keep, epoch);
    if (actual_warm < 32) return;

    if (existing && existing->warm_tokens >= actual_warm) {
        existing->stamp = ++df2_ring_cache_clock_;
        return;
    }

    Df2RingSnap* target = existing;
    if (!target) {
        if (df2_ring_cache_.size() < kDf2RingCacheMax) {
            df2_ring_cache_.emplace_back();
            target = &df2_ring_cache_.back();
        } else {
            target = &df2_ring_cache_[0];
            for (auto& e : df2_ring_cache_) {
                if (e.stamp < target->stamp) target = &e;
            }
        }
    }
    std::swap(target->buf, df2_ring_save_tmp_);
    target->key = key;
    target->pos = pos;
    target->warm_tokens = actual_warm;
    target->epoch = epoch;
    target->stamp = ++df2_ring_cache_clock_;
#else
    if (batch_df2_on_ || df2_owner_seq_ == bound_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        if (df2_ring_dirty_ && df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_)
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
    }
    int slot = 0;
    int64_t synced = df2_synced_pos_;
    int64_t warm = df2_warm_tokens_;
    if (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings() &&
        (size_t) bound_ < df2_slot_synced_pos_.size()) {
        slot = bound_;
        synced = df2_slot_synced_pos_[(size_t) bound_];
        warm = df2_slot_warm_tokens_[(size_t) bound_];
    } else if (df2_owner_seq_ != bound_ && df2_owner_seq_ >= 0) {
        return;
    }
    if (synced != pos || warm < 32) return;
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;
    const uint64_t key = df2_state_fingerprint(state, bytes, pos);
    Df2RingSnap* target = nullptr;
    for (auto& e : df2_ring_cache_) {
        if (e.key == key && e.pos == pos) {
            target = &e;
            break;
        }
    }
    if (!target) {
        if (df2_ring_cache_.size() < kDf2RingCacheMax) {
            df2_ring_cache_.emplace_back();
            target = &df2_ring_cache_.back();
        } else {
            target = &df2_ring_cache_[0];
            for (auto& e : df2_ring_cache_)
                if (e.stamp < target->stamp) target = &e;
        }
    }
    if (target->buf.size() != rbytes) target->buf.resize(rbytes);
    int32_t epoch = 1;
    std::string err;
    if (!df2_->save_slot_ring_host(slot, target->buf.data(), epoch, err)) {
        target->key = 0;
        target->pos = -1;
        return;
    }
    target->key = key;
    target->pos = pos;
    target->warm_tokens = warm;
    target->epoch = epoch;
    target->stamp = ++df2_ring_cache_clock_;
#endif
#else
    (void) state;
    (void) bytes;
    (void) pos;
#endif
}

void Qwen4::on_state_loaded(const uint8_t* state, size_t bytes, int64_t pos) {
#if defined(STRATA_GPU_METAL)
    if (!metal_detail::metal_df2_ring_cache_enabled()) return;
#endif
#if !defined(STRATA_GPU_SYCL)
    if (!df2_ || !state || bytes == 0 || pos < 32 || df2_ring_cache_.empty()) return;
    const size_t rbytes = df2_->slot_ring_bytes();
    if (rbytes == 0) return;
    const uint64_t key = df2_state_fingerprint(state, bytes, pos);
    Df2RingSnap* hit = nullptr;
    for (auto& e : df2_ring_cache_) {
        if (e.key == key && e.pos == pos && e.buf.size() == rbytes) {
            hit = &e;
            break;
        }
    }
    if (!hit) return;
#if defined(STRATA_GPU_METAL)
    int slot = -1;
    if (metal_win_batch_df2_active()) {
        if (bound_ < 0 || bound_ >= DFlash2Drafter::kMaxBatchSlots) return;
        slot = bound_;
    } else if (df2_multi_on_) {
        if (bound_ < 0 || bound_ >= df2_->n_slot_rings()) return;
        slot = bound_;
    } else {
        slot = 0;
    }
    std::string err;
    if (!df2_->load_slot_ring_host(slot, hit->buf.data(), hit->epoch, err)) return;
    hit->stamp = ++df2_ring_cache_clock_;
    if (metal_win_batch_df2_active()) {
        ensure_df2_seqs();
        if (bound_ >= 0 && bound_ < (int) df2_seqs_.size()) {
            df2_seqs_[(size_t) bound_] = Df2SeqState{};
            df2_seqs_[(size_t) bound_].synced_pos = pos;
            df2_seqs_[(size_t) bound_].warm_tokens = hit->warm_tokens;
        }
        if (bound_ == 0) {
            df2_owner_seq_ = 0;
            df2_synced_pos_ = pos;
            df2_warm_tokens_ = hit->warm_tokens;
        }
    } else if (df2_multi_on_) {
        if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
            df2_slots_[(size_t) bound_] = Df2SlotState{};
            df2_slots_[(size_t) bound_].synced_pos = pos;
            df2_slots_[(size_t) bound_].warm_tokens = hit->warm_tokens;
        }
    } else {
        df2_owner_seq_ = bound_;
        df2_synced_pos_ = pos;
        df2_warm_tokens_ = hit->warm_tokens;
    }
#else
    const int slot = (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings()) ? bound_ : 0;
    std::string err;
    if (!df2_->load_slot_ring_host(slot, hit->buf.data(), hit->epoch, err)) return;
    hit->stamp = ++df2_ring_cache_clock_;
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        df2_slot_synced_pos_[(size_t) bound_] = pos;
        df2_slot_warm_tokens_[(size_t) bound_] = hit->warm_tokens;
        if (df2_owner_seq_ == bound_ || bound_ == 0) {
            df2_owner_seq_ = bound_;
            df2_synced_pos_ = pos;
            df2_warm_tokens_ = hit->warm_tokens;
        }
    } else {
        df2_owner_seq_ = bound_;
        df2_synced_pos_ = pos;
        df2_warm_tokens_ = hit->warm_tokens;
    }
#endif
#else
    (void) state;
    (void) bytes;
    (void) pos;
#endif
}

void Qwen4::sync_hot_ring(int64_t pos) {
    hk_flat_.invalidate_all();
    const int ring = kv_ring();
    if (ring <= 0) return;
    // The ring is rebuilt for a state that was rewound (load_extra()) or a layout that changed: cells older than the ring may have been
    // rewritten since a block that holds them was cached.
    if (batch_hostkv_on()) bump_hk_epoch(bound_);
    else if (hostkv_on()) hk_clear_all();
    if (qsa_mc_hi_ > 0) qsa_mc_clear();
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "sync_hot_ring kv_stream");
    sync_st("sync_hot_ring");
#if defined(STRATA_GPU_METAL)
    kv_cold_flush_all(/*already_synced=*/true);
#endif
    prefetched_il_ = -1;
    if (pos <= 0) return;
    cover(pos);
    const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
    const int kv_stride = n_kv_ * head_dim_;
#if defined(STRATA_GPU_METAL)
    if (kv_cold_fd_ >= 0) {
        for (const CacheSlot& B : slots_) {
            if (B.kv_cold_layer < 0) continue;
            kv_cold_restore_ring_range(B, hot_lo, pos);
        }
        std::atomic_thread_fence(std::memory_order_release);
        return;
    }
#elif !defined(STRATA_GPU_SYCL)
    if (batch_hostkv_on()) {
        for (const CacheSlot& B : slots_) {
            if (B.hk_mirror_slot < 0) continue;
            restore_ring_range_batch(B, bound_, hot_lo, pos, /*sync_q4=*/false);
        }
        if (opt_.kv_format == KvFmt::kQ4_0 || k8v4_kv()) ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
        return;
    }
#endif
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 || !B.h_k_nvfp4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                stream_copy_1d(B.k_nvfp4 + (size_t) p0 * row, B.h_k_nvfp4 + (size_t) r * row,
                               (size_t) m * row, cudaMemcpyHostToDevice, st_, "sync_hot_ring k_nvfp4");
                stream_copy_1d(B.v_nvfp4 + (size_t) p0 * row, B.h_v_nvfp4 + (size_t) r * row,
                               (size_t) m * row, cudaMemcpyHostToDevice, st_, "sync_hot_ring v_nvfp4");
                r += m;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring nvfp4");
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const int nb = kv_stride / 32;
        for (const CacheSlot& B : slots_) {
            if (!B.h_k_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                // (on the engine's stream, in order with the dequantization of the chunk before: the stage is one buffer, and a
                // blocking copy does not wait for a non-blocking stream.  A ring of 4,096 rows is rebuilt in two chunks whenever the
                // position is not a multiple of it.)
                ck(cudaMemcpyAsync(q4_stage_k_, (const uint8_t*) B.h_k_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring k_q4");
                ck(cudaMemcpyAsync(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring v_q4");
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
    } else if (k8v4_kv()) {
        const int nb = kv_stride / 32;
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) nb * sizeof(uint16_t);
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes || !B.h_k_codes || !B.h_k_scales || !B.h_v_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                ck(cudaMemcpyAsync((uint8_t*) B.k_codes + (size_t) p0 * crow,
                                   (const uint8_t*) B.h_k_codes + (size_t) r * crow,
                                   (size_t) chunk * crow, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring k8v4 kc");
                ck(cudaMemcpyAsync((uint8_t*) B.k_scales + (size_t) p0 * srow,
                                   (const uint8_t*) B.h_k_scales + (size_t) r * srow,
                                   (size_t) chunk * srow, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring k8v4 ks");
                ck(cudaMemcpyAsync(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring k8v4 v_q4");
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring k8v4 unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes || !B.h_k_codes) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                stream_copy_1d((uint8_t*) B.k_codes + (size_t) p0 * crow, (const uint8_t*) B.h_k_codes + (size_t) r * crow,
                               (size_t) m * crow, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                stream_copy_1d((uint8_t*) B.k_scales + (size_t) p0 * srow, (const uint8_t*) B.h_k_scales + (size_t) r * srow,
                               (size_t) m * srow, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                stream_copy_1d((uint8_t*) B.v_codes + (size_t) p0 * crow, (const uint8_t*) B.h_v_codes + (size_t) r * crow,
                               (size_t) m * crow, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                stream_copy_1d((uint8_t*) B.v_scales + (size_t) p0 * srow, (const uint8_t*) B.h_v_scales + (size_t) r * srow,
                               (size_t) m * srow, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                r += m;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring");
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.keys || !B.h_keys) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                stream_copy_1d((uint8_t*) B.keys + (size_t) p0 * row, (const uint8_t*) B.h_keys + (size_t) r * row,
                               (size_t) m * row, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                stream_copy_1d((uint8_t*) B.vals + (size_t) p0 * row, (const uint8_t*) B.h_vals + (size_t) r * row,
                               (size_t) m * row, cudaMemcpyHostToDevice, st_, "sync_hot_ring");
                r += m;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring");
    }
}

namespace {
// The :idxq8 row format stores one BF16 scale and 32 signed bytes per complete index block.
// Only the serialized index changes. The live QSA pool stays FP32.
size_t idx_q8_bytes(size_t dim) {
    return (dim / 32) * (sizeof(uint16_t) + 32);
}

void pack_idx_q8(const float* src, uint8_t* dst, size_t dim) {
    for (size_t i = 0; i < dim; i += 32, dst += sizeof(uint16_t) + 32) {
        float peak = 0.f;
        for (size_t j = i; j < i + 32; ++j)
            if (std::isfinite(src[j])) peak = std::max(peak, std::fabs(src[j]));
        const float raw_scale = peak / 127.f;
        uint32_t bits;
        std::memcpy(&bits, &raw_scale, sizeof(bits));
        const uint16_t bf = f32_bits_to_bf16(bits);
        std::memcpy(dst, &bf, sizeof(bf));
        bits = bf16_to_f32_bits(bf);
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        const float inv = scale >= 1e-30f ? 1.f / scale : 0.f;
        for (size_t j = 0; j < 32; ++j) {
            const float x = src[i + j];
            const float q = scale && std::isfinite(x) ? (inv ? x * inv : x / scale) : 0.f;
            const float clipped = std::clamp(q, -127.f, 127.f);
            dst[sizeof(bf) + j] = (uint8_t) (int8_t) (clipped + (clipped >= 0 ? 0.5f : -0.5f));
        }
    }
}

void unpack_idx_q8(const uint8_t* src, float* dst, size_t dim) {
    for (size_t i = 0; i < dim; i += 32, src += sizeof(uint16_t) + 32) {
        uint16_t bf;
        std::memcpy(&bf, src, sizeof(bf));
        const uint32_t bits = bf16_to_f32_bits(bf);
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        if (!std::isfinite(scale)) scale = 0.f;
        for (size_t j = 0; j < 32; ++j) dst[i + j] = scale * (int8_t) src[sizeof(bf) + j];
    }
}

uint16_t f32_to_idx_f16(float x) noexcept {
    if (std::isnan(x)) return 0x7E00u;
    const float clamped = x < -65504.0f ? -65504.0f : (x > 65504.0f ? 65504.0f : x);
    return strata::quant::fp32_to_fp16(clamped);
}
}  // namespace

bool Qwen4::compact_idx_save_enabled() noexcept {
    const char* v = strata::poly::env::env_str("STRATA_POLY_COMPACT_IDX_SAVE");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::resolve_cuda_compact_idx_save_enabled(
        v, cuda_detail::active_cuda_tier_defaults().cuda_compact_idx_save);
#else
    return v && v[0] == '1';
#endif
}

bool Qwen4::compact_idx_slot(const Block& B) const noexcept {
    if (idx_pool_fp16()) return false;
    return !basinkv_on() && compact_idx_save_ && B.idx_block > 1 && idx_dim_ > 0 &&
           (idx_dim_ % B.idx_block) == 0;
}

int Qwen4::extra_idx_rows(const Block& B) const noexcept {
    const bool reserve_compact = compact_extra_reserved_ && !basinkv_on() && B.idx_block > 1 && idx_dim_ > 0 &&
                                 (idx_dim_ % B.idx_block) == 0;
    return reserve_compact ? B.idx_block : (B.idx_block - 1);
}

bool Qwen4::any_compact_idx_slot() const noexcept {
    if (basinkv_on() || !compact_idx_save_ || idx_dim_ <= 0) return false;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (runs(S.il) && !B.gdn && compact_idx_slot(B)) return true;
    }
    return false;
}

std::string Qwen4::row_format_tag() const {
    if (!basinkv_on()) {
        const std::string nt = next_ ? next_->row_format_tag() : std::string{};
        if (any_compact_idx_slot())
            return (nt.empty() || nt == "cidx1") ? std::string("cidx1") : (std::string("cidx1:") + nt);
        return nt;
    }
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    std::string tag = "basinkv:packed:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
    if (basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0)) tag += ":idxq8";
    return tag;
}

size_t Qwen4::card_row_bytes() const {
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        const size_t kv_b = (size_t) n_attn_slots_ * basinkv_packed_row_bytes(n_kv_, head_dim_, hq);
        const size_t idx_key_b = (idx_dim_ > 0 && (idx_dim_ % 32 == 0))
                                     ? idx_q8_bytes((size_t) idx_dim_)
                                     : (size_t) idx_dim_ * sizeof(float);
        const size_t idx_b = basinkv_qsa_on() ? (size_t) n_qsa_slots_ * idx_key_b : 0;
        return kv_b + idx_b;
    }
    size_t kv_b = 0;
    if (nvfp4_kv())
        kv_b = (size_t) n_attn_slots_ * 2 * nvfp4_row_bytes();
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    else if (k8v4_kv())
        kv_b = (size_t) n_attn_slots_ *
               ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) +
                (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0));
    else if (opt_.kv_format == KvFmt::kQ8_0)
        kv_b = (size_t) n_attn_slots_ * 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    size_t idx_b = 0;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il) || B.gdn || B.idx_block <= 0) continue;
        idx_b += compact_idx_slot(B) ? (size_t) (idx_dim_ / B.idx_block) * sizeof(float)
                                     : (size_t) idx_dim_ * sizeof(float);
    }
    return kv_b + idx_b;
}

bool Qwen4::cuda_cow_pinned_ring_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::resolve_cuda_cow_pinned_ring_enabled(
        strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
        cuda_detail::active_cuda_tier_defaults().cuda_cow_pinned_ring);
#else
    return false;
#endif
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "save rows kv_stream");
#if defined(STRATA_GPU_METAL)
    kv_cold_flush_all(/*already_synced=*/true);
#endif
    if (n == 0) return;

    const int ring = kv_ring();
    bool kv_done = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool cow_active =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_) > 0;
#else
        false;
#endif
    if (pinned_row_ring_bytes() > 0 && ring == 0 && !basinkv_on() &&
        (!cow_active || cuda_cow_pinned_ring_enabled())) {
        const bool is_nvfp4 = nvfp4_kv();
        const bool is_q8_interleaved = (opt_.kv_format == KvFmt::kQ8_0 && kv_rs_ > 0);
        const bool is_q8_flat = (opt_.kv_format == KvFmt::kQ8_0 && kv_rs_ == 0);
        const bool is_fp16 = (!is_nvfp4 && !codes_read());
        const auto all_qsa_compact = [&]() noexcept {
            if (idx_pool_fp16()) return false;
            for (const CacheSlot& S : slots_) {
                const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
                const int64_t pfx_blks = cow_active ? seq_kv_cow_pfx_blocks(bound_) : 0;
                const void* ip_pfx = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                         ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx).pfx
                                         : nullptr;
                if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
#else
                if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
                if (!compact_idx_slot(B)) return false;
            }
            return true;
        };
        struct ZeroSpan {
            size_t off;
            size_t bytes;
        };
        if (cow_active) {
            // For cow_active, accelerate Q8_0 interleaved 2-slab and NVFP4 2-seg layouts via the pinned ring;
            // other non-interleaved formats (Q8-flat/FP16) fall through to existing per-slot paths.
#if defined(STRATA_POLY_HAS_KV_COW)
            const auto try_save_cow_idx_pinned = [&]() -> bool {
                if (!all_qsa_compact()) return false;
                const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
                const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
                bool idx_ok = (pfx_blks <= 0) || (f32_key_b > 0 && (size_t) pfx_blks <= SIZE_MAX / f32_key_b);
                const size_t pfx_bytes = (pfx_blks > 0 && idx_ok) ? (size_t) pfx_blks * f32_key_b : 0u;
                std::vector<RowCopySpan> idx_spans;
                std::vector<ZeroSpan> idx_zeros;
                size_t idx_off = 0;
                for (const CacheSlot& S : slots_) {
                    if (!idx_ok) break;
                    const Block& B = blocks_[(size_t) S.il];
                    const auto iv = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                        ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx)
                                        : KvCowBufView{};
                    const void* ip_pfx = iv.pfx;
                    if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
                    const auto sp = detail::compact_idx_save_span(first, n, idx_dim_, B.idx_block);
                    if (sp.slice_bytes == 0 || static_cast<size_t>(n) > SIZE_MAX / sp.slice_bytes) {
                        idx_ok = false;
                        break;
                    }
                    const size_t slot_b = static_cast<size_t>(n) * sp.slice_bytes;
                    if (slot_b > SIZE_MAX - idx_off) {
                        idx_ok = false;
                        break;
                    }
                    if (sp.zero_bytes > 0) idx_zeros.push_back({idx_off, sp.zero_bytes});
                    if (sp.copy_bytes > 0) {
                        if (sp.pool_off > SIZE_MAX - sp.copy_bytes ||
                            sp.dst_off > SIZE_MAX - sp.copy_bytes) {
                            idx_ok = false;
                            break;
                        }
                        const size_t p0 = sp.pool_off;
                        const size_t p1 = sp.pool_off + sp.copy_bytes;
                        if (pfx_blks > 0) {
                            if (!ip_pfx) {
                                idx_ok = false;
                                break;
                            }
                            if (p0 < pfx_bytes) {
                                const size_t b1 = std::min(p1, pfx_bytes) - p0;
                                idx_spans.push_back({const_cast<uint8_t*>(static_cast<const uint8_t*>(ip_pfx) + p0),
                                                     idx_off + sp.dst_off, b1});
                            }
                            if (p1 > pfx_bytes) {
                                if (!S.idx_pool || iv.sfx_cap == 0) {
                                    idx_ok = false;
                                    break;
                                }
                                const size_t q0 = std::max(p0, pfx_bytes);
                                const size_t sfx_off = q0 - pfx_bytes;
                                const size_t sfx_len = p1 - q0;
                                if (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off) {
                                    idx_ok = false;
                                    break;
                                }
                                idx_spans.push_back({(uint8_t*) S.idx_pool + sfx_off,
                                                     idx_off + sp.dst_off + (q0 - p0), sfx_len});
                            }
                        } else {
                            if (!S.idx_pool) {
                                idx_ok = false;
                                break;
                            }
                            idx_spans.push_back({(uint8_t*) S.idx_pool + p0,
                                                 idx_off + sp.dst_off, sp.copy_bytes});
                        }
                    }
                    idx_off += slot_b;
                }
                if (idx_ok && !idx_spans.empty() && save_spans_pinned(idx_spans, dst, idx_off)) {
                    for (const ZeroSpan& z : idx_zeros) std::memset(dst + z.off, 0, z.bytes);
                    dst += idx_off;
                    return true;
                }
                return false;
            };
            if (is_nvfp4) {
                const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
                const int64_t end = first + n;
                const int64_t m1 = (first < pfx_len) ? (std::min<int64_t>(end, pfx_len) - first) : 0;
                const int64_t s0 = (end > pfx_len) ? (std::max<int64_t>(first, pfx_len) - pfx_len) : 0;
                const int64_t m2 = (end > pfx_len) ? (end - std::max<int64_t>(first, pfx_len)) : 0;
                const size_t row = nvfp4_row_bytes();
                std::vector<RowCopySpan> spans;
                spans.reserve(slots_.size() * 4);
                size_t off = 0;
                bool layout_ok = row > 0 && m1 >= 0 && m2 >= 0 && m1 + m2 == n &&
                                 static_cast<size_t>(first) <= SIZE_MAX / row &&
                                 static_cast<size_t>(m1) <= SIZE_MAX / row &&
                                 (m2 == 0 || (s0 >= 0 && s0 <= INT64_MAX - m2 &&
                                              static_cast<size_t>(s0 + m2) <= SIZE_MAX / row));
                const size_t pfx_off = layout_ok ? static_cast<size_t>(first) * row : 0u;
                const size_t b1 = layout_ok ? static_cast<size_t>(m1) * row : 0u;
                const size_t sfx_off = (layout_ok && m2 > 0) ? static_cast<size_t>(s0) * row : 0u;
                const size_t b2 = (layout_ok && m2 > 0) ? static_cast<size_t>(m2) * row : 0u;
                const auto push_2seg = [&](const KvCowBufView& v) -> bool {
                    if (m1 > 0) {
                        if (!v.pfx || b1 > SIZE_MAX - off) return false;
                        spans.push_back({const_cast<uint8_t*>(static_cast<const uint8_t*>(v.pfx) + pfx_off), off, b1});
                        off += b1;
                    }
                    if (m2 > 0) {
                        if (!v.sfx || v.sfx_cap == 0 || sfx_off > v.sfx_cap || b2 > v.sfx_cap - sfx_off ||
                            b2 > SIZE_MAX - off)
                            return false;
                        spans.push_back({const_cast<uint8_t*>(static_cast<const uint8_t*>(v.sfx) + sfx_off), off, b2});
                        off += b2;
                    }
                    return true;
                };
                for (const CacheSlot& B : slots_) {
                    if (!layout_ok) break;
                    if (B.knv4_buf_idx == SIZE_MAX || B.vnv4_buf_idx == SIZE_MAX) {
                        if (B.k_nvfp4 || B.v_nvfp4) {
                            layout_ok = false;
                            break;
                        }
                        continue;
                    }
                    const auto knv = kv_cow_buf_view(bound_, B.knv4_buf_idx);
                    const auto vnv = kv_cow_buf_view(bound_, B.vnv4_buf_idx);
                    if (!knv.pfx && !knv.sfx) continue;
                    if (!push_2seg(knv) || !push_2seg(vnv)) {
                        layout_ok = false;
                        break;
                    }
                }
                if (layout_ok && !spans.empty() && save_spans_pinned(spans, dst, off)) {
                    dst += off;
                    kv_done = true;
                    if (try_save_cow_idx_pinned()) return;
                }
            } else if (is_q8_interleaved && kv_codes_slab_buf_idx_ != SIZE_MAX && kv_scales_slab_buf_idx_ != SIZE_MAX) {
                const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
                const int64_t end = first + n;
                const int64_t m1 = (first < pfx_len) ? (std::min<int64_t>(end, pfx_len) - first) : 0;
                const int64_t s0 = (end > pfx_len) ? (std::max<int64_t>(first, pfx_len) - pfx_len) : 0;
                const int64_t m2 = (end > pfx_len) ? (end - std::max<int64_t>(first, pfx_len)) : 0;
                const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
                const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
                const size_t crow = (size_t) n_kv_ * head_dim_;
                const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
                const size_t ps = (kv_rs_ / 32u) * sizeof(uint16_t);
                std::vector<InterleavedQ8Layer> il_layers;
                il_layers.reserve(slots_.size());
                bool layout_ok = (head_dim_ % 32) == 0 && (kv_rs_ % 32u) == 0 &&
                                 crow > 0 && srow > 0 && ps > 0 && ps <= SIZE_MAX - kv_rs_ &&
                                 m1 >= 0 && m2 >= 0 && m1 + m2 == n &&
                                 (m1 == 0 || (cs_view.pfx && ss_view.pfx));
                if (layout_ok && m2 > 0) {
                    if (!cs_view.sfx || !ss_view.sfx || cs_view.sfx_cap == 0 || ss_view.sfx_cap == 0 ||
                        s0 < 0 || s0 > INT64_MAX - m2) {
                        layout_ok = false;
                    } else {
                        const size_t sfx_end_u = static_cast<size_t>(s0 + m2);
                        if (sfx_end_u > cs_view.sfx_cap / kv_rs_ || sfx_end_u > ss_view.sfx_cap / ps)
                            layout_ok = false;
                    }
                }
                if (layout_ok && crow <= SIZE_MAX / 2u && srow <= SIZE_MAX / 2u) {
                    for (const CacheSlot& B : slots_) {
                        if (!B.k_codes) continue;
                        if (!B.v_codes || !B.k_scales || !B.v_scales ||
                            B.slab_scales_off > SIZE_MAX / sizeof(uint16_t)) {
                            layout_ok = false;
                            break;
                        }
                        const size_t li = il_layers.size();
                        const size_t kco = B.slab_codes_off;
                        const size_t kso = B.slab_scales_off * sizeof(uint16_t);
                        if (li > SIZE_MAX / (2u * crow) || li > SIZE_MAX / (2u * srow) ||
                            kco != li * (2u * crow) || kso != li * (2u * srow) ||
                            kco > kv_rs_ || crow > kv_rs_ - kco ||
                            crow > kv_rs_ - (kco + crow) ||
                            kso > ps || srow > ps - kso ||
                            srow > ps - (kso + srow)) {
                            layout_ok = false;
                            break;
                        }
                        il_layers.push_back({kco, kco + crow, kso, kso + srow});
                    }
                } else {
                    layout_ok = false;
                }
                if (layout_ok && (il_layers.empty() ||
                                  il_layers.size() * (2u * crow) != kv_rs_ ||
                                  il_layers.size() * (2u * srow) != ps)) {
                    layout_ok = false;
                }
                if (layout_ok) {
                    bool ok = true;
                    if (m1 > 0) {
                        ok = save_q8_interleaved_pinned(cs_view.pfx, ss_view.pfx, kv_rs_, crow, srow,
                                                        il_layers, first, m1, dst, 0, n, 0);
                    }
                    if (ok && m2 > 0) {
                        ok = save_q8_interleaved_pinned(cs_view.sfx, ss_view.sfx, kv_rs_, crow, srow,
                                                        il_layers, s0, m2, dst, 0, n, m1);
                    }
                    if (ok) {
                        dst += (size_t) n * (kv_rs_ + ps);
                        kv_done = true;
                        if (try_save_cow_idx_pinned()) return;
                    }
                }
            }
#endif
        } else if (is_q8_interleaved) {
            const size_t crow = (size_t) n_kv_ * head_dim_;
            const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            const size_t ps = (kv_rs_ / 32) * sizeof(uint16_t);
            const uint8_t* base_codes = nullptr;
            const uint8_t* base_scales = nullptr;
            std::vector<InterleavedQ8Layer> il_layers;
            il_layers.reserve(slots_.size());
            bool layout_ok = (kv_rs_ % 32) == 0 && crow > 0 && srow > 0 && ps > 0;
            for (const CacheSlot& B : slots_) {
                if (!B.k_codes) continue;
                if (!B.v_codes || !B.k_scales || !B.v_scales) {
                    layout_ok = false;
                    break;
                }
                const auto* kc = reinterpret_cast<const uint8_t*>(B.k_codes);
                const auto* vc = reinterpret_cast<const uint8_t*>(B.v_codes);
                const auto* ks = reinterpret_cast<const uint8_t*>(B.k_scales);
                const auto* vs = reinterpret_cast<const uint8_t*>(B.v_scales);
                if (!base_codes) {
                    base_codes = kc;
                    base_scales = ks;
                }
                const uintptr_t bc = reinterpret_cast<uintptr_t>(base_codes);
                const uintptr_t bs = reinterpret_cast<uintptr_t>(base_scales);
                const uintptr_t kcp = reinterpret_cast<uintptr_t>(kc);
                const uintptr_t vcp = reinterpret_cast<uintptr_t>(vc);
                const uintptr_t ksp = reinterpret_cast<uintptr_t>(ks);
                const uintptr_t vsp = reinterpret_cast<uintptr_t>(vs);
                if (kcp < bc || vcp < bc || ksp < bs || vsp < bs) {
                    layout_ok = false;
                    break;
                }
                const size_t kco = static_cast<size_t>(kcp - bc);
                const size_t vco = static_cast<size_t>(vcp - bc);
                const size_t kso = static_cast<size_t>(ksp - bs);
                const size_t vso = static_cast<size_t>(vsp - bs);
                if (kco > kv_rs_ || crow > kv_rs_ - kco ||
                    vco > kv_rs_ || crow > kv_rs_ - vco ||
                    kso > ps || srow > ps - kso ||
                    vso > ps || srow > ps - vso) {
                    layout_ok = false;
                    break;
                }
                il_layers.push_back({kco, vco, kso, vso});
            }
            if (layout_ok && (!base_codes || !base_scales || il_layers.empty() ||
                              il_layers.size() * (2u * crow) != kv_rs_ ||
                              il_layers.size() * (2u * srow) != ps)) {
                layout_ok = false;
            }
            if (layout_ok && save_q8_interleaved_pinned(base_codes, base_scales, kv_rs_, crow, srow,
                                                        il_layers, first, n, dst)) {
                dst += (size_t) n * (kv_rs_ + ps);
                kv_done = true;
                if (all_qsa_compact()) {
                    std::vector<RowCopySpan> idx_spans;
                    std::vector<ZeroSpan> idx_zeros;
                    size_t idx_off = 0;
                    for (const CacheSlot& S : slots_) {
                        const Block& B = blocks_[(size_t) S.il];
                        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
                        const auto sp = detail::compact_idx_save_span(first, n, idx_dim_, B.idx_block);
                        if (sp.zero_bytes > 0) idx_zeros.push_back({idx_off, sp.zero_bytes});
                        if (sp.copy_bytes > 0) {
                            idx_spans.push_back({(uint8_t*) S.idx_pool + sp.pool_off, idx_off + sp.dst_off,
                                                 sp.copy_bytes});
                        }
                        idx_off += (size_t) n * sp.slice_bytes;
                    }
                    if (!idx_spans.empty() && save_spans_pinned(idx_spans, dst, idx_off)) {
                        for (const ZeroSpan& z : idx_zeros) std::memset(dst + z.off, 0, z.bytes);
                        dst += idx_off;
                        return;
                    }
                }
            }
        } else if (is_nvfp4 || is_q8_flat || is_fp16) {
            std::vector<RowCopySpan> spans;
            spans.reserve(slots_.size() * 5);
            size_t off = 0;
            bool ptrs_ok = true;
            if (is_nvfp4) {
                const size_t row = nvfp4_row_bytes();
                const size_t at = (size_t) first * row, bytes = (size_t) n * row;
                for (const CacheSlot& B : slots_) {
                    if (!B.k_nvfp4 || !B.v_nvfp4) continue;
                    spans.push_back({B.k_nvfp4 + at, off, bytes}); off += bytes;
                    spans.push_back({B.v_nvfp4 + at, off, bytes}); off += bytes;
                }
            } else if (is_q8_flat) {
                const size_t crow = (size_t) n_kv_ * head_dim_;
                const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
                const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
                const size_t bc = (size_t) n * crow, bs = (size_t) n * srow;
                for (const CacheSlot& B : slots_) {
                    if (!B.k_codes) continue;
                    if (!B.k_scales || !B.v_codes || !B.v_scales) {
                        ptrs_ok = false;
                        break;
                    }
                    spans.push_back({(uint8_t*) B.k_codes + at_c, off, bc}); off += bc;
                    spans.push_back({(uint8_t*) B.k_scales + at_s, off, bs}); off += bs;
                    spans.push_back({(uint8_t*) B.v_codes + at_c, off, bc}); off += bc;
                    spans.push_back({(uint8_t*) B.v_scales + at_s, off, bs}); off += bs;
                }
            } else {
                const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
                const size_t at = (size_t) first * row, bytes = (size_t) n * row;
                for (const CacheSlot& B : slots_) {
                    if (!B.keys || !B.vals) continue;
                    spans.push_back({(uint8_t*) B.keys + at, off, bytes}); off += bytes;
                    spans.push_back({(uint8_t*) B.vals + at, off, bytes}); off += bytes;
                }
            }
            const bool include_compact_idx = ptrs_ok && all_qsa_compact();
            std::vector<ZeroSpan> zeros;
            if (include_compact_idx) {
                for (const CacheSlot& S : slots_) {
                    const Block& B = blocks_[(size_t) S.il];
                    if (!has_idx_pool(S) || B.idx_block <= 0) continue;
                    const auto sp = detail::compact_idx_save_span(first, n, idx_dim_, B.idx_block);
                    if (sp.zero_bytes > 0) zeros.push_back({off, sp.zero_bytes});
                    if (sp.copy_bytes > 0) {
                        spans.push_back({(uint8_t*) S.idx_pool + sp.pool_off, off + sp.dst_off, sp.copy_bytes});
                    }
                    off += (size_t) n * sp.slice_bytes;
                }
            }
            if (ptrs_ok && !spans.empty() && save_spans_pinned(spans, dst, off)) {
                for (const ZeroSpan& z : zeros) std::memset(dst + z.off, 0, z.bytes);
                dst += off;
                if (include_compact_idx) return;
                kv_done = true;
            }
        }
    }
#endif
    if (kv_done) {
        // KV spans saved through the CUDA pinned staging ring; fall through for non-compact QSA idx_pool.
    } else if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        // The MTP pad and a tail flush take cold blocks: promise them first, so they cannot use another's.
        if (!basinkv_prepare_save(basin_store_.get(), pool, first + n, st_))
            throw KvFull("BasinKV paged cold pool: no blocks to save these rows; existing rows are preserved");
        const size_t row = pool->packed_row_bytes(), bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            if (B.il == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += bytes;
        }
        if (!basinkv_qsa_on()) return;
    } else if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_len = ring == 0 ? seq_kv_cow_pfx_len(bound_) : 0;
        const auto save_nv4_2seg = [&](const void* pfx_p, const void* sfx_p, const char* tag) {
            const int64_t end = first + n;
            if (first < pfx_len) {
                const int64_t m1 = std::min<int64_t>(end, pfx_len) - first;
                stream_copy_1d(dst, (const uint8_t*) pfx_p + (size_t) first * row, (size_t) m1 * row,
                               cudaMemcpyDeviceToHost, st_, tag);
                dst += (size_t) m1 * row;
            }
            if (end > pfx_len) {
                const int64_t s0 = std::max<int64_t>(first, pfx_len) - pfx_len;
                const int64_t m2 = end - std::max<int64_t>(first, pfx_len);
                stream_copy_1d(dst, (const uint8_t*) sfx_p + (size_t) s0 * row, (size_t) m2 * row,
                               cudaMemcpyDeviceToHost, st_, tag);
                dst += (size_t) m2 * row;
            }
        };
#endif
        for (const CacheSlot& B : slots_) {
#if defined(STRATA_POLY_HAS_KV_COW)
            if (pfx_len > 0 && B.knv4_buf_idx != SIZE_MAX) {
                const auto knv = kv_cow_buf_view(bound_, B.knv4_buf_idx);
                const auto vnv = kv_cow_buf_view(bound_, B.vnv4_buf_idx);
                if (!knv.pfx && !knv.sfx) continue;
                save_nv4_2seg(knv.pfx, knv.sfx, "save rows k_nvfp4");
                save_nv4_2seg(vnv.pfx, vnv.sfx, "save rows v_nvfp4");
                continue;
            }
#endif
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
#if defined(STRATA_GPU_METAL)
                if (kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                    if (kv_cold_layout_.interleaved) {
                        uint8_t* plane_dst[2] = {dst, dst + bytes};
                        kv_cold_read_interleaved(B.kv_cold_layer, first, n, plane_dst);
                        dst += 2 * bytes;
                    } else {
                        kv_cold_pread(dst, bytes, kv_cold_offset(B.kv_cold_layer, 0, first)); dst += bytes;
                        kv_cold_pread(dst, bytes, kv_cold_offset(B.kv_cold_layer, 1, first)); dst += bytes;
                    }
                    continue;
                }
#elif !defined(STRATA_GPU_SYCL)
                if (batch_hostkv_on()) {
                    if (B.hk_mirror_slot < 0) continue;
                    ensure_hk_host_mirror(bound_, first + n);
                    hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, dst); dst += bytes;
                    hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, dst); dst += bytes;
                    continue;
                }
#endif
                std::memcpy(dst, B.h_k_nvfp4 + at, bytes); dst += bytes;
                std::memcpy(dst, B.h_v_nvfp4 + at, bytes); dst += bytes;
            } else {
                stream_copy_1d(dst, B.k_nvfp4 + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows k_nvfp4"); dst += bytes;
                stream_copy_1d(dst, B.v_nvfp4 + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows v_nvfp4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const CacheSlot& B : slots_) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                ensure_hk_host_mirror(bound_, first + n);
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, dst); dst += bytes;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, dst); dst += bytes;
                continue;
            }
#endif
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_q4 + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at, bytes); dst += bytes;
            } else {
                stream_copy_1d(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows k_q4"); dst += bytes;
                stream_copy_1d(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows v_q4"); dst += bytes;
            }
        }
    } else if (k8v4_kv()) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t nb = (size_t) n_kv_ * (size_t) (head_dim_ / 32);
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4_row = nb * sizeof(block_q4_0);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow, at_q4 = (size_t) first * q4_row;
        const size_t bc = (size_t) n * crow, bs = (size_t) n * srow, bq4 = (size_t) n * q4_row;
        std::vector<int8_t> vc_buf;
        std::vector<uint16_t> vs_buf;
        for (const CacheSlot& B : slots_) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                ensure_hk_host_mirror(bound_, first + n);
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, dst); dst += bc;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, dst); dst += bs;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 2, first, n, dst); dst += bq4;
                continue;
            }
#endif
            if (!B.k_codes && !B.h_k_codes) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_codes + at_c, bc); dst += bc;
                std::memcpy(dst, (const uint8_t*) B.h_k_scales + at_s, bs); dst += bs;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at_q4, bq4); dst += bq4;
            } else {
                stream_copy_1d(dst, (const uint8_t*) B.k_codes + at_c, bc, cudaMemcpyDeviceToHost, st_, "save rows k_codes");
                dst += bc;
                stream_copy_1d(dst, (const uint8_t*) B.k_scales + at_s, bs, cudaMemcpyDeviceToHost, st_, "save rows k_scales");
                dst += bs;
                constexpr int64_t kChunk = 4096;
                const size_t chunk_cap = (size_t) std::min<int64_t>(n, kChunk);
                if (vc_buf.size() < chunk_cap * crow) vc_buf.resize(chunk_cap * crow);
                if (vs_buf.size() < chunk_cap * nb) vs_buf.resize(chunk_cap * nb);
                for (int64_t off = 0; off < n; off += kChunk) {
                    const int64_t m = std::min<int64_t>(kChunk, n - off);
                    stream_copy_1d(vc_buf.data(), (const uint8_t*) B.v_codes + (size_t) (first + off) * crow,
                                   (size_t) m * crow, cudaMemcpyDeviceToHost, st_, "save rows k8v4 v_codes");
                    stream_copy_1d(vs_buf.data(), (const uint8_t*) B.v_scales + (size_t) (first + off) * srow,
                                   (size_t) m * srow, cudaMemcpyDeviceToHost, st_, "save rows k8v4 v_scales", true);
                    for (int64_t r = 0; r < m; ++r) {
                        for (size_t b = 0; b < nb; ++b) {
                            uint8_t* out = dst + ((size_t) r * nb + b) * sizeof(block_q4_0);
                            const uint16_t d_bits = vs_buf[(size_t) r * nb + b];
                            std::memcpy(out, &d_bits, sizeof(uint16_t));
                            const int8_t* cr = vc_buf.data() + (size_t) r * crow + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                const int c0 = std::clamp((int) cr[j] + 8, 0, 15);
                                const int c1 = std::clamp((int) cr[j + 16] + 8, 0, 15);
                                out[2 + j] = (uint8_t) (c0 | (c1 << 4));
                            }
                        }
                    }
                    dst += (size_t) m * q4_row;
                }
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t dst_row0 = ring == 0 ? (first - seq_kv_cow_pfx_len(bound_)) : first;
#else
        const int64_t dst_row0 = first;
#endif
        const size_t at_c = (size_t) dst_row0 * pc, at_s = (size_t) dst_row0 * ps;
        const auto save = [&](const void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy(dst, (const uint8_t*) cache + at, (size_t) n * width);
            else copy_rows_2d(dst, width, (const uint8_t*) cache + at, pitch, width, (size_t) n, cudaMemcpyDeviceToHost, "save rows", st_, false);
            dst += (size_t) n * width;
        };
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_len = ring == 0 ? seq_kv_cow_pfx_len(bound_) : 0;
        const auto save_2seg = [&](const void* pfx_p, const void* sfx_p, size_t pitch, size_t width) {
            const int64_t end = first + n;
            if (first < pfx_len) {
                const int64_t m1 = std::min<int64_t>(end, pfx_len) - first;
                copy_rows_2d(dst, width, (const uint8_t*) pfx_p + (size_t) first * pitch, pitch, width,
                             (size_t) m1, cudaMemcpyDeviceToHost, "save rows", st_, false);
                dst += (size_t) m1 * width;
            }
            if (end > pfx_len) {
                const int64_t s0 = std::max<int64_t>(first, pfx_len) - pfx_len;
                const int64_t m2 = end - std::max<int64_t>(first, pfx_len);
                copy_rows_2d(dst, width, (const uint8_t*) sfx_p + (size_t) s0 * pitch, pitch, width,
                             (size_t) m2, cudaMemcpyDeviceToHost, "save rows", st_, false);
                dst += (size_t) m2 * width;
            }
        };
#endif
        for (const CacheSlot& B : slots_) {
#if defined(STRATA_POLY_HAS_KV_COW)
            if (pfx_len > 0 && kv_rs_ > 0 && kv_codes_slab_buf_idx_ != SIZE_MAX && kv_scales_slab_buf_idx_ != SIZE_MAX) {
                if (!B.k_codes) continue;
                const auto cs = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
                const auto ss = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
                if (!cs.pfx && !cs.sfx) continue;
                const uint8_t* pfx_kc = cs.pfx ? (const uint8_t*) cs.pfx + B.slab_codes_off : nullptr;
                const uint8_t* sfx_kc = cs.sfx ? (const uint8_t*) cs.sfx + B.slab_codes_off : nullptr;
                const uint16_t* pfx_ks = ss.pfx ? (const uint16_t*) ss.pfx + B.slab_scales_off : nullptr;
                const uint16_t* sfx_ks = ss.sfx ? (const uint16_t*) ss.sfx + B.slab_scales_off : nullptr;
                const uint8_t* pfx_vc = pfx_kc ? pfx_kc + crow : nullptr;
                const uint8_t* sfx_vc = sfx_kc ? sfx_kc + crow : nullptr;
                const uint16_t* pfx_vs = pfx_ks ? pfx_ks + crow / 32 : nullptr;
                const uint16_t* sfx_vs = sfx_ks ? sfx_ks + crow / 32 : nullptr;
                save_2seg(pfx_kc, sfx_kc, pc, crow);
                save_2seg(pfx_ks, sfx_ks, ps, srow);
                save_2seg(pfx_vc, sfx_vc, pc, crow);
                save_2seg(pfx_vs, sfx_vs, ps, srow);
                continue;
            }
            if (pfx_len > 0 && B.kc_buf_idx != SIZE_MAX) {
                const auto kc = kv_cow_buf_view(bound_, B.kc_buf_idx);
                const auto ks = kv_cow_buf_view(bound_, B.ks_buf_idx);
                const auto vc = kv_cow_buf_view(bound_, B.vc_buf_idx);
                const auto vs = kv_cow_buf_view(bound_, B.vs_buf_idx);
                if (!kc.pfx && !kc.sfx) continue;
                save_2seg(kc.pfx, kc.sfx, crow, crow);
                save_2seg(ks.pfx, ks.sfx, srow, srow);
                save_2seg(vc.pfx, vc.sfx, crow, crow);
                save_2seg(vs.pfx, vs.sfx, srow, srow);
                continue;
            }
#endif
            if (!B.k_codes) continue;
#if defined(STRATA_GPU_METAL)
            if (ring > 0 && kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                const size_t cbytes = (size_t) n * crow;
                const size_t sbytes = (size_t) n * srow;
                if (kv_cold_layout_.interleaved) {
                    uint8_t* plane_dst[4] = {
                        dst,
                        dst + cbytes + sbytes,
                        dst + cbytes,
                        dst + 2 * cbytes + sbytes,
                    };
                    kv_cold_read_interleaved(B.kv_cold_layer, first, n, plane_dst);
                    dst += 2 * cbytes + 2 * sbytes;
                } else {
                    kv_cold_pread(dst, cbytes, kv_cold_offset(B.kv_cold_layer, 0, first)); dst += cbytes;
                    kv_cold_pread(dst, sbytes, kv_cold_offset(B.kv_cold_layer, 2, first)); dst += sbytes;
                    kv_cold_pread(dst, cbytes, kv_cold_offset(B.kv_cold_layer, 1, first)); dst += cbytes;
                    kv_cold_pread(dst, sbytes, kv_cold_offset(B.kv_cold_layer, 3, first)); dst += sbytes;
                }
                continue;
            }
#elif !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                ensure_hk_host_mirror(bound_, first + n);
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, dst); dst += (size_t) n * crow;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 2, first, n, dst); dst += (size_t) n * srow;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, dst); dst += (size_t) n * crow;
                hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 3, first, n, dst); dst += (size_t) n * srow;
                continue;
            }
#endif
            const bool h = ring > 0;
            save(h ? (const void*) B.h_k_codes : (const void*) B.k_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_k_scales : (const void*) B.k_scales, h, at_s, ps, srow);
            save(h ? (const void*) B.h_v_codes : (const void*) B.v_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_v_scales : (const void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
#if defined(STRATA_GPU_METAL)
                if (kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                    if (kv_cold_layout_.interleaved) {
                        uint8_t* plane_dst[2] = {dst, dst + bytes};
                        kv_cold_read_interleaved(B.kv_cold_layer, first, n, plane_dst);
                        dst += 2 * bytes;
                    } else {
                        kv_cold_pread(dst, bytes, kv_cold_offset(B.kv_cold_layer, 0, first)); dst += bytes;
                        kv_cold_pread(dst, bytes, kv_cold_offset(B.kv_cold_layer, 1, first)); dst += bytes;
                    }
                    continue;
                }
#elif !defined(STRATA_GPU_SYCL)
                if (batch_hostkv_on()) {
                    if (B.hk_mirror_slot < 0) continue;
                    ensure_hk_host_mirror(bound_, first + n);
                    hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, dst); dst += bytes;
                    hk_mirror_.copy_from_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, dst); dst += bytes;
                    continue;
                }
#endif
                std::memcpy(dst, (const uint8_t*) B.h_keys + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_vals + at, bytes); dst += bytes;
            } else {
                stream_copy_1d(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows"); dst += bytes;
                stream_copy_1d(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost, st_, "save rows"); dst += bytes;
            }
        }
    }

    // Save QSA pooled indexer keys at the row index that completes each block.
    // On-disk / card-row format stays 100% FP32 (or :idxq8 for BasinKV QSA); convert FP16 live pool <-> FP32 here.
    const bool idx_q8 = basinkv_on() && basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0);
    const bool pool_f16 = idx_pool_fp16();
    const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t key_b = idx_q8 ? idx_q8_bytes((size_t) idx_dim_) : f32_key_b;
    std::vector<float> idx_stage;
    std::vector<uint16_t> idx_f16_stage;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = ring == 0 ? seq_kv_cow_pfx_blocks(bound_) : 0;
        const void* ip_pfx = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
            ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx).pfx
            : nullptr;
        if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
#else
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
        if (!idx_q8 && !pool_f16 && compact_idx_slot(B)) {
            const auto sp = detail::compact_idx_save_span(first, n, idx_dim_, B.idx_block);
            if (sp.zero_bytes > 0) std::memset(dst, 0, sp.zero_bytes);
            if (sp.copy_bytes > 0) {
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0 && ip_pfx) {
                    const size_t pfx_bytes = (size_t) pfx_blks * f32_key_b;
                    const size_t p0 = sp.pool_off;
                    const size_t p1 = sp.pool_off + sp.copy_bytes;
                    if (p0 < pfx_bytes) {
                        const size_t b1 = std::min(p1, pfx_bytes) - p0;
                        stream_copy_1d(dst + sp.dst_off, (const uint8_t*) ip_pfx + p0, b1,
                                       cudaMemcpyDeviceToHost, st_, "save idx_pool");
                    }
                    if (p1 > pfx_bytes) {
                        const size_t q0 = std::max(p0, pfx_bytes);
                        stream_copy_1d(dst + sp.dst_off + (q0 - p0),
                                       (const uint8_t*) S.idx_pool + (q0 - pfx_bytes), p1 - q0,
                                       cudaMemcpyDeviceToHost, st_, "save idx_pool");
                    }
                } else
#endif
                {
                    stream_copy_1d(dst + sp.dst_off, (const uint8_t*) S.idx_pool + sp.pool_off, sp.copy_bytes,
                                   cudaMemcpyDeviceToHost, st_, "save idx_pool");
                }
            }
            dst += (size_t) n * sp.slice_bytes;
            continue;
        }
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        std::memset(dst, 0, (size_t) n * key_b);
        if (b1 > b0) {
            if (pool_f16) {
                const size_t nb = (size_t) (b1 - b0);
                const size_t n_el = nb * (size_t) idx_dim_;
                idx_f16_stage.resize(n_el);
                idx_stage.resize(n_el);
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0 && ip_pfx) {
                    if (b0 < pfx_blks) {
                        const int64_t m1 = std::min(b1, pfx_blks) - b0;
                        stream_copy_1d(idx_f16_stage.data(), (const uint8_t*) ip_pfx + (size_t) b0 * f16_key_b,
                                       (size_t) m1 * f16_key_b, cudaMemcpyDeviceToHost, st_,
                                       "save idx_pool f16 pfx");
                    }
                    if (b1 > pfx_blks) {
                        const int64_t sb0 = std::max(b0, pfx_blks);
                        stream_copy_1d(idx_f16_stage.data() + (size_t) (sb0 - b0) * (size_t) idx_dim_,
                                       (const uint8_t*) S.idx_pool_f16 + (size_t) (sb0 - pfx_blks) * f16_key_b,
                                       (size_t) (b1 - sb0) * f16_key_b, cudaMemcpyDeviceToHost, st_,
                                       "save idx_pool f16 sfx");
                    }
                    ck(cudaStreamSynchronize(cs(st_)), "save idx_pool f16");
                } else
#endif
                {
                    stream_copy_1d(idx_f16_stage.data(), (const uint8_t*) S.idx_pool_f16 + (size_t) b0 * f16_key_b,
                                   nb * f16_key_b, cudaMemcpyDeviceToHost, st_, "save idx_pool f16", true);
                }
                for (size_t j = 0; j < n_el; ++j) idx_stage[j] = strata::quant::fp16_to_fp32(idx_f16_stage[j]);
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - first);
                    const float* blk = idx_stage.data() + bi * (size_t) idx_dim_;
                    if (idx_q8) pack_idx_q8(blk, dst + row_idx * key_b, (size_t) idx_dim_);
                    else std::memcpy(dst + row_idx * key_b, blk, f32_key_b);
                }
            } else if (idx_q8) {
                const size_t nb = (size_t) (b1 - b0);
                idx_stage.resize(nb * (size_t) idx_dim_);
                stream_copy_1d(idx_stage.data(), (const uint8_t*) S.idx_pool + (size_t) b0 * f32_key_b,
                               nb * f32_key_b, cudaMemcpyDeviceToHost, st_, "save idx_pool", true);
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - first);
                    pack_idx_q8(idx_stage.data() + bi * (size_t) idx_dim_, dst + row_idx * key_b,
                                (size_t) idx_dim_);
                }
            } else {
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0 && ip_pfx) {
                    if (b0 < pfx_blks) {
                        const int64_t m1 = std::min(b1, pfx_blks) - b0;
                        copy_rows_2d(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                                     (const uint8_t*) ip_pfx + (size_t) b0 * key_b, key_b, key_b, (size_t) m1,
                                     cudaMemcpyDeviceToHost, "save idx_pool", st_, false);
                    }
                    if (b1 > pfx_blks) {
                        const int64_t sb0 = std::max(b0, pfx_blks);
                        copy_rows_2d(dst + (size_t) (sb0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                                     (const uint8_t*) S.idx_pool + (size_t) (sb0 - pfx_blks) * key_b, key_b, key_b,
                                     (size_t) (b1 - sb0), cudaMemcpyDeviceToHost, "save idx_pool", st_, false);
                    }
                } else
#endif
                {
                    copy_rows_2d(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                                 (const uint8_t*) S.idx_pool + (size_t) b0 * key_b, key_b, key_b, (size_t) (b1 - b0),
                                 cudaMemcpyDeviceToHost, "save idx_pool", st_, false);
                }
            }
        }
        dst += (size_t) n * key_b;
    }
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::export_kv_cow_row_spans(uint64_t id, int64_t at, size_t piece_rows,
                                    std::vector<KvCowRawSpan>& out,
                                    std::vector<uint8_t>& aux_out) const {
    out.clear();
    aux_out.clear();
    if (id == 0 || at <= 0 || piece_rows == 0 || at > opt_.max_context || next_ != nullptr) return false;
    const bool is_nv4 = nvfp4_kv();
    if ((!is_nv4 && opt_.kv_format != KvFmt::kQ8_0) || kv_ring() != 0 || kv_rs_ != 0 || basinkv_on()) return false;
    if (n_kv_ <= 0 || head_dim_ <= 0 || ((is_nv4 ? (head_dim_ % 16) : (head_dim_ % 32)) != 0) || idx_dim_ <= 0)
        return false;

    const auto it = kv_cow_slabs_.find(id);
    if (it == kv_cow_slabs_.end() || !it->second) return false;
    const PfxSlab* slab = it->second.get();
    if (slab->cache_refs <= 0 || at > slab->pfx_len || slab->idx_block <= 0) return false;
    if ((slab->pfx_len % slab->idx_block) != 0 || slab->pfx_blocks != slab->pfx_len / slab->idx_block) return false;
    if (slab->p.size() != slab->cap.size()) return false;

    const auto mul_ok = [](size_t a, size_t b, size_t& res) noexcept {
        if (b != 0 && a > std::numeric_limits<size_t>::max() / b) return false;
        res = a * b;
        return true;
    };
    const auto add_ok = [](size_t a, size_t b, size_t& res) noexcept {
        if (b > std::numeric_limits<size_t>::max() - a) return false;
        res = a + b;
        return true;
    };

    const bool pool_f16 = idx_pool_fp16();
    const size_t at_u = static_cast<size_t>(at);
    const size_t rb = row_bytes();
    size_t crow = 0, srow = 0, nv4_row = 0, disk_key_b = 0, live_key_b = 0, expect_total = 0;
    size_t at_crow = 0, at_srow = 0, at_nv4 = 0, pfx_live_pool_bytes = 0;
    if (rb == 0 || !mul_ok(at_u, rb, expect_total) || expect_total == 0) return false;
    if (is_nv4) {
        nv4_row = nvfp4_row_bytes();
        if (nv4_row == 0 || !mul_ok(at_u, nv4_row, at_nv4)) return false;
    } else {
        if (!mul_ok(static_cast<size_t>(n_kv_), static_cast<size_t>(head_dim_), crow)) return false;
        if (!mul_ok(static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_ / 32), sizeof(uint16_t), srow))
            return false;
        if (!mul_ok(at_u, crow, at_crow) || !mul_ok(at_u, srow, at_srow)) return false;
    }
    if (!mul_ok(static_cast<size_t>(idx_dim_), sizeof(float), disk_key_b)) return false;
    if (!mul_ok(static_cast<size_t>(idx_dim_), pool_f16 ? sizeof(uint16_t) : sizeof(float), live_key_b)) return false;
    if (!mul_ok(static_cast<size_t>(slab->pfx_blocks), live_key_b, pfx_live_pool_bytes)) return false;

    const auto resolve_buf = [&](size_t idx, size_t need_bytes, const uint8_t*& ptr) noexcept -> bool {
        if (idx >= slab->p.size() || !slab->p[idx] || slab->cap[idx] < need_bytes) return false;
        const void* hv = gpu::host_view(slab->p[idx]);
        if (!hv) return false;
        ptr = static_cast<const uint8_t*>(hv);
        return true;
    };

    struct KvSlotView {
        const uint8_t* kc = nullptr;
        const uint8_t* ks = nullptr;
        const uint8_t* vc = nullptr;
        const uint8_t* vs = nullptr;
        size_t kc_idx = SIZE_MAX;
        size_t ks_idx = SIZE_MAX;
        size_t vc_idx = SIZE_MAX;
        size_t vs_idx = SIZE_MAX;
    };
    struct IdxSlotView {
        const uint8_t* ip = nullptr;
        size_t ip_idx = SIZE_MAX;
        size_t cap = 0;
        int idx_block = 0;
        bool compact = false;
        size_t slice_bytes = 0;
        size_t aux_base = SIZE_MAX;
    };

    std::vector<KvSlotView> kv_slots;
    kv_slots.reserve(slots_.size());
    for (const CacheSlot& B : slots_) {
        if (is_nv4) {
            if (B.knv4_buf_idx != SIZE_MAX) {
                KvSlotView v;
                v.kc_idx = B.knv4_buf_idx;
                v.vc_idx = B.vnv4_buf_idx;
                if (!resolve_buf(v.kc_idx, at_nv4, v.kc) || !resolve_buf(v.vc_idx, at_nv4, v.vc)) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
                kv_slots.push_back(v);
            } else if (B.k_nvfp4 != nullptr) {
                out.clear();
                aux_out.clear();
                return false;
            }
        } else if (B.kc_buf_idx != SIZE_MAX) {
            KvSlotView v;
            v.kc_idx = B.kc_buf_idx;
            v.ks_idx = B.ks_buf_idx;
            v.vc_idx = B.vc_buf_idx;
            v.vs_idx = B.vs_buf_idx;
            if (!resolve_buf(v.kc_idx, at_crow, v.kc) || !resolve_buf(v.ks_idx, at_srow, v.ks) ||
                !resolve_buf(v.vc_idx, at_crow, v.vc) || !resolve_buf(v.vs_idx, at_srow, v.vs)) {
                out.clear();
                aux_out.clear();
                return false;
            }
            kv_slots.push_back(v);
        } else if (B.k_codes != nullptr) {
            out.clear();
            aux_out.clear();
            return false;
        }
    }

    std::vector<IdxSlotView> idx_slots;
    idx_slots.reserve(slots_.size());
    const int64_t need_blocks = at / slab->idx_block;
    size_t need_live_bytes = 0;
    size_t need_disk_bytes = 0;
    if (need_blocks > slab->pfx_blocks ||
        !mul_ok(static_cast<size_t>(need_blocks), live_key_b, need_live_bytes) ||
        !mul_ok(static_cast<size_t>(need_blocks), disk_key_b, need_disk_bytes)) {
        out.clear();
        aux_out.clear();
        return false;
    }
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (B.idx_block <= 0) continue;
        if (S.idx_pool_buf_idx == SIZE_MAX) {
            if (has_idx_pool(S)) {
                out.clear();
                aux_out.clear();
                return false;
            }
            continue;
        }
        if (B.idx_block != slab->idx_block) {
            out.clear();
            aux_out.clear();
            return false;
        }
        IdxSlotView v;
        v.ip_idx = S.idx_pool_buf_idx;
        if (!resolve_buf(v.ip_idx, 0, v.ip)) {
            out.clear();
            aux_out.clear();
            return false;
        }
        v.cap = slab->cap[v.ip_idx];
        v.idx_block = B.idx_block;
        v.compact = compact_idx_slot(B);
        if (v.compact) {
            v.slice_bytes = static_cast<size_t>(idx_dim_ / B.idx_block) * sizeof(float);
        }
        if (pool_f16 && need_blocks > 0) {
            if (need_live_bytes > v.cap) {
                out.clear();
                aux_out.clear();
                return false;
            }
            size_t new_aux = 0;
            if (!add_ok(aux_out.size(), need_disk_bytes, new_aux)) {
                out.clear();
                aux_out.clear();
                return false;
            }
            v.aux_base = aux_out.size();
            aux_out.resize(new_aux);
            const auto* src_h = reinterpret_cast<const uint16_t*>(v.ip);
            auto* dst_f = reinterpret_cast<float*>(aux_out.data() + v.aux_base);
            const size_t n_el = static_cast<size_t>(need_blocks) * static_cast<size_t>(idx_dim_);
            for (size_t k = 0; k < n_el; ++k) dst_f[k] = strata::quant::fp16_to_fp32(src_h[k]);
        }
        idx_slots.push_back(v);
    }

    size_t total_bytes = 0;
    size_t chunk_bytes = 0;
    size_t last_buf_tag = SIZE_MAX;
    const auto append_span = [&](const uint8_t* ptr, size_t len, size_t buf_tag,
                                 size_t aux_off = SIZE_MAX) -> bool {
        if (len == 0) return true;
        if (!add_ok(chunk_bytes, len, chunk_bytes)) return false;
        if (!out.empty()) {
            auto& bk = out.back();
            if (aux_off != SIZE_MAX) {
                if (bk.ptr == nullptr && bk.aux_off != SIZE_MAX && bk.aux_off + bk.len == aux_off) {
                    return add_ok(bk.len, len, bk.len);
                }
            } else if (ptr == nullptr) {
                if (bk.ptr == nullptr && bk.aux_off == SIZE_MAX) {
                    return add_ok(bk.len, len, bk.len);
                }
            } else if (bk.ptr != nullptr && bk.aux_off == SIZE_MAX && last_buf_tag == buf_tag &&
                       bk.ptr + bk.len == ptr) {
                return add_ok(bk.len, len, bk.len);
            }
        }
        out.push_back({ptr, len, aux_off});
        last_buf_tag = (ptr && aux_off == SIZE_MAX) ? buf_tag : SIZE_MAX;
        return true;
    };

    const int64_t step = static_cast<int64_t>(std::min<size_t>(piece_rows, static_cast<size_t>(at)));
    for (int64_t first = 0; first < at; first += step) {
        const int64_t m = std::min<int64_t>(step, at - first);
        const size_t mu = static_cast<size_t>(m);
        size_t first_c = 0, first_s = 0, first_nv4 = 0, m_crow = 0, m_srow = 0, m_nv4 = 0, expect_chunk = 0;
        if (!mul_ok(mu, rb, expect_chunk)) {
            out.clear();
            aux_out.clear();
            return false;
        }
        if (is_nv4) {
            if (!mul_ok(static_cast<size_t>(first), nv4_row, first_nv4) || !mul_ok(mu, nv4_row, m_nv4)) {
                out.clear();
                aux_out.clear();
                return false;
            }
        } else {
            if (!mul_ok(static_cast<size_t>(first), crow, first_c) ||
                !mul_ok(static_cast<size_t>(first), srow, first_s) || !mul_ok(mu, crow, m_crow) ||
                !mul_ok(mu, srow, m_srow)) {
                out.clear();
                aux_out.clear();
                return false;
            }
        }
        chunk_bytes = 0;
        for (const KvSlotView& v : kv_slots) {
            if (is_nv4) {
                if (!append_span(v.kc + first_nv4, m_nv4, v.kc_idx) ||
                    !append_span(v.vc + first_nv4, m_nv4, v.vc_idx)) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
            } else {
                if (!append_span(v.kc + first_c, m_crow, v.kc_idx) || !append_span(v.ks + first_s, m_srow, v.ks_idx) ||
                    !append_span(v.vc + first_c, m_crow, v.vc_idx) || !append_span(v.vs + first_s, m_srow, v.vs_idx)) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
            }
        }
        for (const IdxSlotView& sl : idx_slots) {
            if (sl.compact) {
                const auto sp = detail::compact_idx_save_span(first, m, idx_dim_, sl.idx_block);
                size_t expect_idx = 0;
                if (sp.slice_bytes != sl.slice_bytes || !mul_ok(mu, sp.slice_bytes, expect_idx) ||
                    sp.zero_bytes > expect_idx || sp.copy_bytes != expect_idx - sp.zero_bytes) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
                if (sp.copy_bytes > 0) {
                    size_t pool_end = 0;
                    if (sp.zero_bytes != sp.dst_off || !add_ok(sp.pool_off, sp.copy_bytes, pool_end) ||
                        pool_end > pfx_live_pool_bytes || pool_end > sl.cap) {
                        out.clear();
                        aux_out.clear();
                        return false;
                    }
                }
                if (!append_span(nullptr, sp.zero_bytes, SIZE_MAX) ||
                    !append_span(sp.copy_bytes > 0 ? sl.ip + sp.pool_off : nullptr, sp.copy_bytes, sl.ip_idx)) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
                continue;
            }
            const int64_t r = sl.idx_block;
            const int64_t b0 = (first + r) / r - 1;
            const int64_t b1 = (first + m) / r;
            size_t expect_idx = 0;
            if (b0 < 0 || !mul_ok(mu, disk_key_b, expect_idx)) {
                out.clear();
                aux_out.clear();
                return false;
            }
            if (b1 > b0 && !pool_f16) {
                size_t need_cap = 0;
                if (b1 > slab->pfx_blocks || !mul_ok(static_cast<size_t>(b1), disk_key_b, need_cap) ||
                    need_cap > sl.cap) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
            }
            size_t cur_off = 0;
            for (int64_t b = b0; b < b1; ++b) {
                const int64_t rel_row = b * r + r - 1 - first;
                size_t off = 0, end_off = 0;
                if (rel_row < 0 || !mul_ok(static_cast<size_t>(rel_row), disk_key_b, off) || off < cur_off ||
                    !add_ok(off, disk_key_b, end_off) || end_off > expect_idx) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
                if (!append_span(nullptr, off - cur_off, SIZE_MAX)) {
                    out.clear();
                    aux_out.clear();
                    return false;
                }
                if (pool_f16) {
                    if (sl.aux_base == SIZE_MAX || b >= need_blocks) {
                        out.clear();
                        aux_out.clear();
                        return false;
                    }
                    const size_t blk_aux = sl.aux_base + static_cast<size_t>(b) * disk_key_b;
                    if (!append_span(nullptr, disk_key_b, SIZE_MAX, blk_aux)) {
                        out.clear();
                        aux_out.clear();
                        return false;
                    }
                } else {
                    if (!append_span(sl.ip + static_cast<size_t>(b) * disk_key_b, disk_key_b, sl.ip_idx)) {
                        out.clear();
                        aux_out.clear();
                        return false;
                    }
                }
                cur_off = end_off;
            }
            if (!append_span(nullptr, expect_idx - cur_off, SIZE_MAX)) {
                out.clear();
                aux_out.clear();
                return false;
            }
        }
        if (chunk_bytes != expect_chunk || !add_ok(total_bytes, chunk_bytes, total_bytes)) {
            out.clear();
            aux_out.clear();
            return false;
        }
    }
    if (total_bytes != expect_total || out.empty()) {
        out.clear();
        aux_out.clear();
        return false;
    }
    return true;
}
#endif

void Qwen4::begin_card_load_rows() {
    qsa_mc_clear();
    if (batch_hostkv_on()) {
        bump_hk_epoch(bound_);
    } else if (hostkv_on()) {
        hk_clear_all();
    }
    ck(cudaStreamSynchronize(cs(st_)), "begin_load_rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "begin_load_rows kv_stream");
#if defined(STRATA_GPU_METAL)
    kv_cold_flush_all(/*already_synced=*/true);
#endif
    prefetched_il_ = -1;
    in_load_rows_batch_ = true;
    load_rows_batch_hi_ = 0;
}

void Qwen4::end_card_load_rows(bool commit_hot_ring) {
    in_load_rows_batch_ = false;
    const int64_t hi = load_rows_batch_hi_;
    load_rows_batch_hi_ = 0;
    if (commit_hot_ring && hi > 0 && kv_ring() > 0 && !basinkv_on()) {
        sync_hot_ring(hi);
    }
}

bool Qwen4::supports_disk_kv_direct_mount() const {
#if defined(STRATA_GPU_METAL)
    return disk_kv_direct_mount_active_;
#else
    return false;
#endif
}

size_t Qwen4::disk_kv_block_bytes() const {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_) return 0;
    return (size_t) n_kv_cold_layers_ * 4096u * kv_cold_layout_.row_stride;
#else
    return 0;
#endif
}

size_t Qwen4::disk_idx_block_bytes() const {
#if defined(STRATA_GPU_METAL)
    return disk_kv_direct_mount_active_ ? disk_idx_block_bytes_ : 0u;
#else
    return 0;
#endif
}

int Qwen4::disk_kv_cold_layers() const {
#if defined(STRATA_GPU_METAL)
    return disk_kv_direct_mount_active_ ? n_kv_cold_layers_ : 0;
#else
    return 0;
#endif
}

size_t Qwen4::disk_kv_cold_row_stride() const {
#if defined(STRATA_GPU_METAL)
    return disk_kv_direct_mount_active_ ? kv_cold_layout_.row_stride : 0u;
#else
    return 0;
#endif
}

void Qwen4::save_disk_idx_block(int64_t block_index, uint8_t* dst) {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_ || block_index < 0 || !dst)
        throw std::logic_error("save_disk_idx_block: direct-mount inactive or invalid args");
    const int64_t first = block_index * 4096;
    if (first + 4096 > opt_.max_context)
        throw std::logic_error("save_disk_idx_block: block out of max_context");
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!has_idx_pool(S)) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = first / r;
        const size_t nb = (size_t) (4096 / r);
        const size_t bytes = nb * f16_key_b;
        if (const uint8_t* hv = static_cast<const uint8_t*>(gpu::host_view(S.idx_pool_f16))) {
            std::memcpy(dst, hv + (size_t) b0 * f16_key_b, bytes);
        } else {
            stream_copy_1d(dst, (const uint8_t*) S.idx_pool_f16 + (size_t) b0 * f16_key_b, bytes,
                           cudaMemcpyDeviceToHost, st_, "save_disk_idx_block", true);
        }
        dst += bytes;
    }
#else
    (void) block_index;
    (void) dst;
#endif
}

void Qwen4::load_disk_idx_block(int64_t block_index, const uint8_t* src) {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_ || block_index < 0 || !src)
        throw std::logic_error("load_disk_idx_block: direct-mount inactive or invalid args");
    const int64_t first = block_index * 4096;
    if (first >= opt_.max_context)
        throw std::logic_error("load_disk_idx_block: block out of max_context");
    const int64_t valid_rows = std::min<int64_t>(4096, opt_.max_context - first);
    cover(first + valid_rows);
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    bool used_host_view = false;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!has_idx_pool(S)) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = first / r;
        const size_t nb_full = (size_t) (4096 / r);
        const size_t nb_copy = (size_t) std::min<int64_t>((int64_t) nb_full, (valid_rows + r - 1) / r);
        const size_t copy_bytes = nb_copy * f16_key_b;
        if (uint8_t* hv = static_cast<uint8_t*>(gpu::host_view(S.idx_pool_f16))) {
            std::memcpy(hv + (size_t) b0 * f16_key_b, src, copy_bytes);
            used_host_view = true;
        } else {
            stream_copy_1d((uint8_t*) S.idx_pool_f16 + (size_t) b0 * f16_key_b, src, copy_bytes,
                           cudaMemcpyHostToDevice, st_, "load_disk_idx_block", true);
        }
        src += nb_full * f16_key_b;
    }
    if (used_host_view) std::atomic_thread_fence(std::memory_order_release);
#else
    (void) block_index;
    (void) src;
#endif
}

bool Qwen4::read_disk_kv_block(int64_t block_index, uint64_t off, uint8_t* dst, uint64_t len) const {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_ || metal_hk_flat_prefill_active_ || block_index < 0 || !dst ||
        opt_.max_context < 4096 || block_index > (opt_.max_context - 4096) / 4096) {
        return false;
    }
    const uint64_t row_stride = kv_cold_layout_.row_stride;
    const uint64_t layer_blk_bytes = 4096ull * row_stride;
    const uint64_t total_bytes = (uint64_t) n_kv_cold_layers_ * layer_blk_bytes;
    if (off > total_bytes || len > total_bytes - off) return false;
    const int64_t row0 = block_index * 4096;
    if (row0 + 4096 > opt_.max_context) return false;
    const bool is_mounted = (row0 < mounted_kv_rows_);
    const MountedKvBlock* mb = is_mounted ? &mounted_kv_blocks_[(size_t) block_index] : nullptr;
    try {
        while (len > 0) {
            const int layer = (int) (off / layer_blk_bytes);
            const uint64_t in_layer = off % layer_blk_bytes;
            const uint64_t chunk = std::min(len, layer_blk_bytes - in_layer);
            if (mb) {
                const int64_t foff = mb->base_offset + (int64_t) layer * mb->layer_stride + (int64_t) in_layer;
                pread_fd_all(mb->fd, dst, (size_t) chunk, foff, "read_disk_kv_block_mounted");
            } else {
                const int64_t foff = kv_cold_layout_.row_offset(layer, row0) + (int64_t) in_layer;
                kv_cold_pread(dst, (size_t) chunk, foff);
            }
            off += chunk;
            dst += chunk;
            len -= chunk;
        }
    } catch (const std::exception&) {
        return false;
    }
    return true;
#else
    (void) block_index;
    (void) off;
    (void) dst;
    (void) len;
    return false;
#endif
}

void Qwen4::sync_disk_kv_cold() {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_ || kv_cold_fd_ < 0) return;
    sync_st("sync_disk_kv_cold");
    kv_cold_flush_all(/*already_synced=*/true);
#endif
}

DiskKvColdDetach Qwen4::detach_kv_cold_for_disk_park(int64_t end) {
    DiskKvColdDetach out;
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_ || metal_hk_flat_prefill_active_ || kv_cold_fd_ < 0) return out;
    sync_st("detach_kv_cold_for_disk_park");
    kv_cold_flush_all(/*already_synced=*/true);
    auto det = std::make_shared<KvColdDetached>();
    det->fd = kv_cold_fd_;
    det->layout = kv_cold_layout_;
    det->n_layers = n_kv_cold_layers_;
    const int64_t mutable_rows = std::max<int64_t>(0, end - mounted_kv_rows_);
    det->approx_bytes =
        (uint64_t) mutable_rows * (uint64_t) n_kv_cold_layers_ * (uint64_t) kv_cold_layout_.row_stride;
    const int saved_layers = n_kv_cold_layers_;
    const bool saved_dirty_fsync = kv_cold_dirty_fsync_;
    kv_cold_fd_ = -1;
    kv_cold_dirty_fsync_ = false;
    out.prev_mounted = std::move(mounted_kv_blocks_);
    mounted_kv_blocks_.clear();
    mounted_kv_rows_ = 0;
    try {
        kv_cold_open(saved_layers, /*quiet=*/true);
    } catch (...) {
        kv_cold_fd_ = det->fd;
        det->fd = -1;
        kv_cold_dirty_fsync_ = saved_dirty_fsync;
        mounted_kv_blocks_ = std::move(out.prev_mounted);
        mounted_kv_rows_ = (int64_t) mounted_kv_blocks_.size() * 4096;
        throw;
    }
    for (CacheSlot& S : slots_) {
        if (S.kv_cold_layer < 0) continue;
        S.kv_dirty_lo = S.kv_dirty_hi = 0;
        S.kv_cold_written_hi = 0;
    }
    out.detached = std::move(det);
#else
    (void) end;
#endif
    return out;
}

void Qwen4::mount_kv_cold_blocks(std::vector<MountedKvBlock> blocks) {
#if defined(STRATA_GPU_METAL)
    if (!disk_kv_direct_mount_active_) return;
    for (const MountedKvBlock& mb : blocks) {
        if (mb.fd >= 0) (void) ::fcntl(mb.fd, F_RDAHEAD, 0);
    }
    mounted_kv_blocks_ = std::move(blocks);
    mounted_kv_rows_ = (int64_t) mounted_kv_blocks_.size() * 4096;
#else
    (void) blocks;
#endif
}

void Qwen4::unmount_kv_cold_blocks() noexcept {
#if defined(STRATA_GPU_METAL)
    mounted_kv_blocks_.clear();
    mounted_kv_rows_ = 0;
#endif
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!in_load_rows_batch_) qsa_mc_clear();
#if defined(STRATA_POLY_HAS_KV_COW)
    // Never mutate an immutable shared PfxSlab: materialize private contiguous buffers if loading below pfx_len.
    if (n > 0 && seq_kv_cow_pfx_len(bound_) > 0 && first < seq_kv_cow_pfx_len(bound_))
        materialize_bound_kv_cow_prefix(seq_kv_cow_pfx_len(bound_));
#endif
    cover(first + n);
    if (!in_load_rows_batch_) {
        if (batch_hostkv_on()) {
            bump_hk_epoch(bound_);
        } else if (hostkv_on()) {
            hk_clear_all();
        }   // rows older than the ring change under the cache
        ck(cudaStreamSynchronize(cs(st_)), "load rows");
        if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "load rows kv_stream");
#if defined(STRATA_GPU_METAL)
        kv_cold_flush_all(/*already_synced=*/true);
#endif
        prefetched_il_ = -1;
    }
    if (n == 0) return;
#if defined(STRATA_GPU_METAL)
    if (first < mounted_kv_rows_) truncate_mounted_kv_for_pos(first);
#endif

    const int ring = kv_ring();
    bool kv_done = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool cow_active =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_) > 0;
#else
        false;
#endif
    if (pinned_row_ring_bytes() > 0 && ring == 0 && !basinkv_on() &&
        (!cow_active || cuda_cow_pinned_ring_enabled())) {
        const bool is_nvfp4 = nvfp4_kv();
        const bool is_q8_interleaved = (opt_.kv_format == KvFmt::kQ8_0 && kv_rs_ > 0);
        const bool is_q8_flat = (opt_.kv_format == KvFmt::kQ8_0 && kv_rs_ == 0);
        const bool is_fp16 = (!is_nvfp4 && !codes_read());
        const auto all_qsa_compact = [&]() noexcept {
            if (idx_pool_fp16()) return false;
            for (const CacheSlot& S : slots_) {
                const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
                const int64_t pfx_blks = cow_active ? seq_kv_cow_pfx_blocks(bound_) : 0;
                const void* ip_pfx = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                         ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx).pfx
                                         : nullptr;
                if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
#else
                if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
                if (!compact_idx_slot(B)) return false;
            }
            return true;
        };
        if (cow_active) {
            // For cow_active, materialize_bound_kv_cow_prefix() already ran above if first < pfx_len,
            // so only the suffix slab [first - pfx_len, ...) is ever written here. Both Q8_0 interleaved
            // and NVFP4 use the CUDA pinned staging ring; other formats fall through to per-slot paths.
#if defined(STRATA_POLY_HAS_KV_COW)
            const auto try_load_cow_idx_pinned = [&]() -> bool {
                if (!all_qsa_compact()) return false;
                const int64_t pfx_blks = seq_kv_cow_pfx_blocks(bound_);
                const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
                bool idx_ok = (pfx_blks <= 0) || (f32_key_b > 0 && (size_t) pfx_blks <= SIZE_MAX / f32_key_b);
                const size_t pfx_bytes = (pfx_blks > 0 && idx_ok) ? (size_t) pfx_blks * f32_key_b : 0u;
                std::vector<RowCopySpan> idx_spans;
                size_t idx_off = 0;
                for (const CacheSlot& S : slots_) {
                    if (!idx_ok) break;
                    const Block& B = blocks_[(size_t) S.il];
                    const auto iv = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                        ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx)
                                        : KvCowBufView{};
                    const void* ip_pfx = iv.pfx;
                    if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
                    const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
                    if (sp.slice_bytes == 0 || static_cast<size_t>(count) > SIZE_MAX / sp.slice_bytes) {
                        idx_ok = false;
                        break;
                    }
                    const size_t slot_b = static_cast<size_t>(count) * sp.slice_bytes;
                    if (slot_b > SIZE_MAX - idx_off) {
                        idx_ok = false;
                        break;
                    }
                    if (sp.copy_bytes > 0) {
                        if (sp.pool_off > SIZE_MAX - sp.copy_bytes ||
                            sp.dst_off > SIZE_MAX - sp.copy_bytes) {
                            idx_ok = false;
                            break;
                        }
                        const size_t p0 = sp.pool_off;
                        const size_t p1 = sp.pool_off + sp.copy_bytes;
                        if (pfx_blks > 0 && !ip_pfx) {
                            idx_ok = false;
                            break;
                        }
                        if (p1 > pfx_bytes) {
                            if (!S.idx_pool || (pfx_blks > 0 && iv.sfx_cap == 0)) {
                                idx_ok = false;
                                break;
                            }
                            const size_t q0 = std::max(p0, pfx_bytes);
                            const size_t sfx_off = q0 - pfx_bytes;
                            const size_t sfx_len = p1 - q0;
                            if (iv.sfx_cap > 0 && (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off)) {
                                idx_ok = false;
                                break;
                            }
                            idx_spans.push_back({(uint8_t*) S.idx_pool + sfx_off,
                                                 idx_off + sp.dst_off + (q0 - p0), sfx_len});
                        }
                    }
                    idx_off += slot_b;
                }
                if (idx_ok && !idx_spans.empty() && load_spans_pinned(idx_spans, src, idx_off)) {
                    src += idx_off;
                    return true;
                }
                return false;
            };
            if (is_nvfp4) {
                const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
                const int64_t s0 = first - pfx_len;
                const size_t row = nvfp4_row_bytes();
                std::vector<RowCopySpan> spans;
                spans.reserve(slots_.size() * 2);
                size_t off = 0;
                bool layout_ok = row > 0 && first >= pfx_len && s0 >= 0 && s0 <= INT64_MAX - n &&
                                 static_cast<size_t>(s0 + n) <= SIZE_MAX / row &&
                                 static_cast<size_t>(count) <= SIZE_MAX / row;
                const size_t sfx_off = layout_ok ? static_cast<size_t>(s0) * row : 0u;
                const size_t bytes = layout_ok ? static_cast<size_t>(n) * row : 0u;
                const size_t sk = layout_ok ? static_cast<size_t>(first - from) * row : 0u;
                const size_t all = layout_ok ? static_cast<size_t>(count) * row : 0u;
                for (CacheSlot& B : slots_) {
                    if (!layout_ok) break;
                    if (B.knv4_buf_idx == SIZE_MAX || B.vnv4_buf_idx == SIZE_MAX) {
                        if (B.k_nvfp4 || B.v_nvfp4) {
                            layout_ok = false;
                            break;
                        }
                        continue;
                    }
                    const auto knv = kv_cow_buf_view(bound_, B.knv4_buf_idx);
                    const auto vnv = kv_cow_buf_view(bound_, B.vnv4_buf_idx);
                    if (!knv.pfx && !knv.sfx) continue;
                    if (!knv.sfx || !vnv.sfx || knv.sfx_cap == 0 || vnv.sfx_cap == 0 ||
                        sfx_off > knv.sfx_cap || bytes > knv.sfx_cap - sfx_off ||
                        sfx_off > vnv.sfx_cap || bytes > vnv.sfx_cap - sfx_off ||
                        all > SIZE_MAX - off || all > SIZE_MAX - (off + all)) {
                        layout_ok = false;
                        break;
                    }
                    spans.push_back({const_cast<uint8_t*>(static_cast<const uint8_t*>(knv.sfx) + sfx_off),
                                     off + sk, bytes});
                    off += all;
                    spans.push_back({const_cast<uint8_t*>(static_cast<const uint8_t*>(vnv.sfx) + sfx_off),
                                     off + sk, bytes});
                    off += all;
                }
                if (layout_ok && !spans.empty() && load_spans_pinned(spans, src, off)) {
                    src += off;
                    kv_done = true;
                    if (try_load_cow_idx_pinned()) return;
                }
            } else if (is_q8_interleaved && kv_codes_slab_buf_idx_ != SIZE_MAX && kv_scales_slab_buf_idx_ != SIZE_MAX) {
                const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
                const int64_t s0 = first - pfx_len;
                const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
                const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
                const size_t crow = (size_t) n_kv_ * head_dim_;
                const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
                const size_t ps = (kv_rs_ / 32u) * sizeof(uint16_t);
                std::vector<InterleavedQ8Layer> il_layers;
                il_layers.reserve(slots_.size());
                bool layout_ok = (head_dim_ % 32) == 0 && (kv_rs_ % 32u) == 0 &&
                                 crow > 0 && srow > 0 && ps > 0 && ps <= SIZE_MAX - kv_rs_ &&
                                 first >= pfx_len && s0 >= 0 && s0 <= INT64_MAX - n &&
                                 cs_view.sfx && ss_view.sfx && cs_view.sfx_cap > 0 && ss_view.sfx_cap > 0;
                if (layout_ok) {
                    const size_t sfx_end_u = static_cast<size_t>(s0 + n);
                    if (sfx_end_u > cs_view.sfx_cap / kv_rs_ || sfx_end_u > ss_view.sfx_cap / ps)
                        layout_ok = false;
                }
                if (layout_ok && crow <= SIZE_MAX / 2u && srow <= SIZE_MAX / 2u) {
                    for (const CacheSlot& B : slots_) {
                        if (!B.k_codes) continue;
                        if (!B.v_codes || !B.k_scales || !B.v_scales ||
                            B.slab_scales_off > SIZE_MAX / sizeof(uint16_t)) {
                            layout_ok = false;
                            break;
                        }
                        const size_t li = il_layers.size();
                        const size_t kco = B.slab_codes_off;
                        const size_t kso = B.slab_scales_off * sizeof(uint16_t);
                        if (li > SIZE_MAX / (2u * crow) || li > SIZE_MAX / (2u * srow) ||
                            kco != li * (2u * crow) || kso != li * (2u * srow) ||
                            kco > kv_rs_ || crow > kv_rs_ - kco ||
                            crow > kv_rs_ - (kco + crow) ||
                            kso > ps || srow > ps - kso ||
                            srow > ps - (kso + srow)) {
                            layout_ok = false;
                            break;
                        }
                        il_layers.push_back({kco, kco + crow, kso, kso + srow});
                    }
                } else {
                    layout_ok = false;
                }
                if (layout_ok && (il_layers.empty() ||
                                  il_layers.size() * (2u * crow) != kv_rs_ ||
                                  il_layers.size() * (2u * srow) != ps)) {
                    layout_ok = false;
                }
                if (layout_ok && load_q8_interleaved_pinned(cs_view.sfx, ss_view.sfx, kv_rs_, crow, srow,
                                                            il_layers, src, from, count, first, n, 0, s0)) {
                    src += (size_t) count * (kv_rs_ + ps);
                    kv_done = true;
                    if (try_load_cow_idx_pinned()) return;
                }
            }
#endif
        } else if (is_q8_interleaved) {
            const size_t crow = (size_t) n_kv_ * head_dim_;
            const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
            const size_t ps = (kv_rs_ / 32) * sizeof(uint16_t);
            uint8_t* base_codes = nullptr;
            uint8_t* base_scales = nullptr;
            std::vector<InterleavedQ8Layer> il_layers;
            il_layers.reserve(slots_.size());
            bool layout_ok = (kv_rs_ % 32) == 0 && crow > 0 && srow > 0 && ps > 0;
            for (CacheSlot& B : slots_) {
                if (!B.k_codes) continue;
                if (!B.v_codes || !B.k_scales || !B.v_scales) {
                    layout_ok = false;
                    break;
                }
                auto* kc = reinterpret_cast<uint8_t*>(B.k_codes);
                auto* vc = reinterpret_cast<uint8_t*>(B.v_codes);
                auto* ks = reinterpret_cast<uint8_t*>(B.k_scales);
                auto* vs = reinterpret_cast<uint8_t*>(B.v_scales);
                if (!base_codes) {
                    base_codes = kc;
                    base_scales = ks;
                }
                const uintptr_t bc = reinterpret_cast<uintptr_t>(base_codes);
                const uintptr_t bs = reinterpret_cast<uintptr_t>(base_scales);
                const uintptr_t kcp = reinterpret_cast<uintptr_t>(kc);
                const uintptr_t vcp = reinterpret_cast<uintptr_t>(vc);
                const uintptr_t ksp = reinterpret_cast<uintptr_t>(ks);
                const uintptr_t vsp = reinterpret_cast<uintptr_t>(vs);
                if (kcp < bc || vcp < bc || ksp < bs || vsp < bs) {
                    layout_ok = false;
                    break;
                }
                const size_t kco = static_cast<size_t>(kcp - bc);
                const size_t vco = static_cast<size_t>(vcp - bc);
                const size_t kso = static_cast<size_t>(ksp - bs);
                const size_t vso = static_cast<size_t>(vsp - bs);
                if (kco > kv_rs_ || crow > kv_rs_ - kco ||
                    vco > kv_rs_ || crow > kv_rs_ - vco ||
                    kso > ps || srow > ps - kso ||
                    vso > ps || srow > ps - vso) {
                    layout_ok = false;
                    break;
                }
                il_layers.push_back({kco, vco, kso, vso});
            }
            if (layout_ok && (!base_codes || !base_scales || il_layers.empty() ||
                              il_layers.size() * (2u * crow) != kv_rs_ ||
                              il_layers.size() * (2u * srow) != ps)) {
                layout_ok = false;
            }
            if (layout_ok && load_q8_interleaved_pinned(base_codes, base_scales, kv_rs_, crow, srow,
                                                        il_layers, src, from, count, first, n)) {
                src += (size_t) count * (kv_rs_ + ps);
                kv_done = true;
                if (all_qsa_compact()) {
                    std::vector<RowCopySpan> idx_spans;
                    size_t idx_off = 0;
                    for (const CacheSlot& S : slots_) {
                        const Block& B = blocks_[(size_t) S.il];
                        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
                        const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
                        if (sp.copy_bytes > 0) {
                            idx_spans.push_back({(uint8_t*) S.idx_pool + sp.pool_off, idx_off + sp.dst_off,
                                                 sp.copy_bytes});
                        }
                        idx_off += (size_t) count * sp.slice_bytes;
                    }
                    if (!idx_spans.empty() && load_spans_pinned(idx_spans, src, idx_off)) {
                        src += idx_off;
                        return;
                    }
                }
            }
        } else if (is_nvfp4 || is_q8_flat || is_fp16) {
            std::vector<RowCopySpan> spans;
            spans.reserve(slots_.size() * 5);
            size_t off = 0;
            bool ptrs_ok = true;
            if (is_nvfp4) {
                const size_t row = nvfp4_row_bytes();
                const size_t at = (size_t) first * row, bytes = (size_t) n * row;
                const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
                for (CacheSlot& B : slots_) {
                    if (!B.k_nvfp4 || !B.v_nvfp4) continue;
                    spans.push_back({B.k_nvfp4 + at, off + sk, bytes}); off += all;
                    spans.push_back({B.v_nvfp4 + at, off + sk, bytes}); off += all;
                }
            } else if (is_q8_flat) {
                const size_t crow = (size_t) n_kv_ * head_dim_;
                const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
                const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
                const size_t sk_c = (size_t) (first - from) * crow, all_c = (size_t) count * crow, bc = (size_t) n * crow;
                const size_t sk_s = (size_t) (first - from) * srow, all_s = (size_t) count * srow, bs = (size_t) n * srow;
                for (CacheSlot& B : slots_) {
                    if (!B.k_codes) continue;
                    if (!B.k_scales || !B.v_codes || !B.v_scales) {
                        ptrs_ok = false;
                        break;
                    }
                    spans.push_back({(uint8_t*) B.k_codes + at_c, off + sk_c, bc}); off += all_c;
                    spans.push_back({(uint8_t*) B.k_scales + at_s, off + sk_s, bs}); off += all_s;
                    spans.push_back({(uint8_t*) B.v_codes + at_c, off + sk_c, bc}); off += all_c;
                    spans.push_back({(uint8_t*) B.v_scales + at_s, off + sk_s, bs}); off += all_s;
                }
            } else {
                const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
                const size_t at = (size_t) first * row, bytes = (size_t) n * row;
                const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
                for (CacheSlot& B : slots_) {
                    if (!B.keys || !B.vals) continue;
                    spans.push_back({(uint8_t*) B.keys + at, off + sk, bytes}); off += all;
                    spans.push_back({(uint8_t*) B.vals + at, off + sk, bytes}); off += all;
                }
            }
            const bool include_compact_idx = ptrs_ok && all_qsa_compact();
            if (include_compact_idx) {
                for (const CacheSlot& S : slots_) {
                    const Block& B = blocks_[(size_t) S.il];
                    if (!has_idx_pool(S) || B.idx_block <= 0) continue;
                    const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
                    if (sp.copy_bytes > 0) {
                        spans.push_back({(uint8_t*) S.idx_pool + sp.pool_off, off + sp.dst_off, sp.copy_bytes});
                    }
                    off += (size_t) count * sp.slice_bytes;
                }
            }
            if (ptrs_ok && !spans.empty() && load_spans_pinned(spans, src, off)) {
                src += off;
                if (include_compact_idx) return;
                kv_done = true;
            }
        }
    }
#endif
    if (kv_done) {
        // KV spans loaded through the CUDA pinned staging ring; fall through for non-compact QSA idx_pool.
    } else if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (basin_store_) {
            // H4: Atomically preflight all layers (including shared overwrites & MTP padding) before
            // mutating any layer so pool exhaustion throws KvFull without partial restoration.
            int32_t mtp_layer = -1;
            for (const CacheSlot& B : slots_)
                if (B.il == n_layer_ && B.basin_layer >= 0) { mtp_layer = B.basin_layer; break; }
            basinkv_prepare_import(basin_store_.get(), pool, first, n, mtp_layer, st_);
        }
        const size_t row = pool->packed_row_bytes();
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            if (B.il == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) first, st_);
            pool->import_rows_packed(B.basin_layer, src + sk, (int32_t) first, (int32_t) n, st_);
            src += all;
        }
        if (!basinkv_qsa_on()) return;
    } else if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t dst_row0 = ring == 0 ? (first - seq_kv_cow_pfx_len(bound_)) : first;
#else
        const int64_t dst_row0 = first;
#endif
        const size_t at = (size_t) dst_row0 * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (CacheSlot& B : slots_) {
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
#if defined(STRATA_GPU_METAL)
                if (kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                    if (kv_cold_layout_.interleaved) {
                        const uint8_t* plane_src[2] = {src + sk, src + all + sk};
                        kv_cold_write_interleaved(B.kv_cold_layer, first, n, plane_src);
                        src += 2 * all;
                    } else {
                        kv_cold_pwrite(src + sk, bytes, kv_cold_offset(B.kv_cold_layer, 0, first)); src += all;
                        kv_cold_pwrite(src + sk, bytes, kv_cold_offset(B.kv_cold_layer, 1, first)); src += all;
                    }
                    B.kv_cold_written_hi = std::max(B.kv_cold_written_hi, first + n);
                    continue;
                }
#elif !defined(STRATA_GPU_SYCL)
                if (batch_hostkv_on()) {
                    if (B.hk_mirror_slot < 0) continue;
                    hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, src + sk); src += all;
                    hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, src + sk); src += all;
                    continue;
                }
#endif
                std::memcpy(B.h_k_nvfp4 + at, src + sk, bytes); src += all;
                std::memcpy(B.h_v_nvfp4 + at, src + sk, bytes); src += all;
            } else {
                stream_copy_1d(B.k_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice, st_, "load rows k_nvfp4"); src += all;
                stream_copy_1d(B.v_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice, st_, "load rows v_nvfp4"); src += all;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const CacheSlot& B : slots_) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, src + sk); src += all;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, src + sk); src += all;
                continue;
            }
#endif
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_q4 + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_v_q4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpyAsync((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice, cs(st_)),
                   "load rows k_q4");
                dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                                 B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
                ck(cudaMemcpyAsync((uint8_t*) B.v_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice, cs(st_)),
                   "load rows v_q4");
                dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * kv_stride,
                                 B.v_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
            }
        }
        if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");
    } else if (k8v4_kv()) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t nb = (size_t) n_kv_ * (size_t) (head_dim_ / 32);
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4_row = nb * sizeof(block_q4_0);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow, at_q4 = (size_t) first * q4_row;
        const size_t bc = (size_t) n * crow, bs = (size_t) n * srow, bq4 = (size_t) n * q4_row;
        const size_t sk_c = (size_t) (first - from) * crow, all_c = (size_t) count * crow;
        const size_t sk_s = (size_t) (first - from) * srow, all_s = (size_t) count * srow;
        const size_t sk_q4 = (size_t) (first - from) * q4_row, all_q4 = (size_t) count * q4_row;
        std::vector<int8_t> vc_buf;
        std::vector<uint16_t> vs_buf;
        for (const CacheSlot& B : slots_) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, src + sk_c); src += all_c;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, src + sk_s); src += all_s;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 2, first, n, src + sk_q4); src += all_q4;
                continue;
            }
#endif
            if (!B.k_codes && !B.h_k_codes) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_codes + at_c, src + sk_c, bc); src += all_c;
                std::memcpy((uint8_t*) B.h_k_scales + at_s, src + sk_s, bs); src += all_s;
                std::memcpy((uint8_t*) B.h_v_q4 + at_q4, src + sk_q4, bq4); src += all_q4;
            } else {
                stream_copy_1d((uint8_t*) B.k_codes + at_c, src + sk_c, bc, cudaMemcpyHostToDevice, st_, "load rows k_codes");
                src += all_c;
                stream_copy_1d((uint8_t*) B.k_scales + at_s, src + sk_s, bs, cudaMemcpyHostToDevice, st_, "load rows k_scales");
                src += all_s;
                const uint8_t* v_src = src + sk_q4;
                constexpr int64_t kChunk = 4096;
                const size_t chunk_cap = (size_t) std::min<int64_t>(n, kChunk);
                if (vc_buf.size() < chunk_cap * crow) vc_buf.resize(chunk_cap * crow);
                if (vs_buf.size() < chunk_cap * nb) vs_buf.resize(chunk_cap * nb);
                for (int64_t off = 0; off < n; off += kChunk) {
                    const int64_t m = std::min<int64_t>(kChunk, n - off);
                    for (int64_t r = 0; r < m; ++r) {
                        for (size_t b = 0; b < nb; ++b) {
                            const uint8_t* in = v_src + ((size_t) (off + r) * nb + b) * sizeof(block_q4_0);
                            uint16_t d_bits = 0;
                            std::memcpy(&d_bits, in, sizeof(uint16_t));
                            vs_buf[(size_t) r * nb + b] = d_bits;
                            int8_t* cr = vc_buf.data() + (size_t) r * crow + b * 32;
                            for (int j = 0; j < 16; ++j) {
                                const uint8_t byte = in[2 + j];
                                cr[j] = (int8_t) ((int) (byte & 0x0F) - 8);
                                cr[j + 16] = (int8_t) ((int) (byte >> 4) - 8);
                            }
                        }
                    }
                    stream_copy_1d((uint8_t*) B.v_codes + (size_t) (first + off) * crow, vc_buf.data(),
                                   (size_t) m * crow, cudaMemcpyHostToDevice, st_, "load rows k8v4 v_codes");
                    stream_copy_1d((uint8_t*) B.v_scales + (size_t) (first + off) * srow, vs_buf.data(),
                                   (size_t) m * srow, cudaMemcpyHostToDevice, st_, "load rows k8v4 v_scales", true);
                }
                src += all_q4;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t dst_row0 = ring == 0 ? (first - seq_kv_cow_pfx_len(bound_)) : first;
#else
        const int64_t dst_row0 = first;
#endif
        const size_t at_c = (size_t) dst_row0 * pc, at_s = (size_t) dst_row0 * ps;
        const auto load = [&](void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy((uint8_t*) cache + at, src + (size_t) (first - from) * width, (size_t) n * width);
            else copy_rows_2d((uint8_t*) cache + at, pitch, src + (size_t) (first - from) * width, width, width,
                              (size_t) n, cudaMemcpyHostToDevice, "load rows", st_, false);
            src += (size_t) count * width;
        };
        for (CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
#if defined(STRATA_GPU_METAL)
            if (ring > 0 && kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                if (kv_cold_layout_.interleaved) {
                    const uint8_t* kc = src + (size_t) (first - from) * crow; src += (size_t) count * crow;
                    const uint8_t* ks = src + (size_t) (first - from) * srow; src += (size_t) count * srow;
                    const uint8_t* vc = src + (size_t) (first - from) * crow; src += (size_t) count * crow;
                    const uint8_t* vs = src + (size_t) (first - from) * srow; src += (size_t) count * srow;
                    const uint8_t* plane_src[4] = {kc, vc, ks, vs};
                    kv_cold_write_interleaved(B.kv_cold_layer, first, n, plane_src);
                } else {
                    kv_cold_pwrite(src + (size_t) (first - from) * crow, (size_t) n * crow, kv_cold_offset(B.kv_cold_layer, 0, first));
                    src += (size_t) count * crow;
                    kv_cold_pwrite(src + (size_t) (first - from) * srow, (size_t) n * srow, kv_cold_offset(B.kv_cold_layer, 2, first));
                    src += (size_t) count * srow;
                    kv_cold_pwrite(src + (size_t) (first - from) * crow, (size_t) n * crow, kv_cold_offset(B.kv_cold_layer, 1, first));
                    src += (size_t) count * crow;
                    kv_cold_pwrite(src + (size_t) (first - from) * srow, (size_t) n * srow, kv_cold_offset(B.kv_cold_layer, 3, first));
                    src += (size_t) count * srow;
                }
                B.kv_cold_written_hi = std::max(B.kv_cold_written_hi, first + n);
                continue;
            }
#elif !defined(STRATA_GPU_SYCL)
            if (batch_hostkv_on()) {
                if (B.hk_mirror_slot < 0) continue;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, src + (size_t) (first - from) * crow);
                src += (size_t) count * crow;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 2, first, n, src + (size_t) (first - from) * srow);
                src += (size_t) count * srow;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, src + (size_t) (first - from) * crow);
                src += (size_t) count * crow;
                hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 3, first, n, src + (size_t) (first - from) * srow);
                src += (size_t) count * srow;
                continue;
            }
#endif
            const bool h = ring > 0;
            load(h ? (void*) B.h_k_codes : (void*) B.k_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_k_scales : (void*) B.k_scales, h, at_s, ps, srow);
            load(h ? (void*) B.h_v_codes : (void*) B.v_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_v_scales : (void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
#if defined(STRATA_GPU_METAL)
                if (kv_cold_fd_ >= 0 && B.kv_cold_layer >= 0) {
                    if (kv_cold_layout_.interleaved) {
                        const uint8_t* plane_src[2] = {src + sk, src + all + sk};
                        kv_cold_write_interleaved(B.kv_cold_layer, first, n, plane_src);
                        src += 2 * all;
                    } else {
                        kv_cold_pwrite(src + sk, bytes, kv_cold_offset(B.kv_cold_layer, 0, first)); src += all;
                        kv_cold_pwrite(src + sk, bytes, kv_cold_offset(B.kv_cold_layer, 1, first)); src += all;
                    }
                    B.kv_cold_written_hi = std::max(B.kv_cold_written_hi, first + n);
                    continue;
                }
#elif !defined(STRATA_GPU_SYCL)
                if (batch_hostkv_on()) {
                    if (B.hk_mirror_slot < 0) continue;
                    hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 0, first, n, src + sk); src += all;
                    hk_mirror_.copy_to_host_chunks(bound_, B.hk_mirror_slot, 1, first, n, src + sk); src += all;
                    continue;
                }
#endif
                std::memcpy((uint8_t*) B.h_keys + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_vals + at, src + sk, bytes); src += all;
            } else {
                stream_copy_1d((uint8_t*) B.keys + at, src + sk, bytes, cudaMemcpyHostToDevice, st_, "load rows"); src += all;
                stream_copy_1d((uint8_t*) B.vals + at, src + sk, bytes, cudaMemcpyHostToDevice, st_, "load rows"); src += all;
            }
        }
    }

    const bool idx_q8 = basinkv_on() && basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0);
    const bool pool_f16 = idx_pool_fp16();
    const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t key_b = idx_q8 ? idx_q8_bytes((size_t) idx_dim_) : f32_key_b;
    std::vector<float> idx_stage;
    std::vector<uint16_t> idx_f16_stage;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = ring == 0 ? seq_kv_cow_pfx_blocks(bound_) : 0;
#endif
        if (!idx_q8 && !pool_f16 && compact_idx_slot(B)) {
            const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
            if (sp.copy_bytes > 0) {
#if defined(STRATA_POLY_HAS_KV_COW)
                const size_t pfx_bytes = (size_t) pfx_blks * f32_key_b;
                const size_t p0 = sp.pool_off;
                const size_t p1 = sp.pool_off + sp.copy_bytes;
                if (p1 > pfx_bytes) {
                    const size_t q0 = std::max(p0, pfx_bytes);
                    stream_copy_1d((uint8_t*) S.idx_pool + (q0 - pfx_bytes), src + sp.dst_off + (q0 - p0),
                                   p1 - q0, cudaMemcpyHostToDevice, st_, "load idx_pool");
                }
#else
                stream_copy_1d((uint8_t*) S.idx_pool + sp.pool_off, src + sp.dst_off, sp.copy_bytes,
                               cudaMemcpyHostToDevice, st_, "load idx_pool");
#endif
            }
            src += (size_t) count * sp.slice_bytes;
            continue;
        }
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        if (b1 > b0) {
#if defined(STRATA_POLY_HAS_KV_COW)
            const int64_t sb0 = std::max(b0, pfx_blks);
#else
            const int64_t pfx_blks = 0;
            const int64_t sb0 = b0;
#endif
            if (b1 > sb0) {
                if (pool_f16) {
                    const size_t nb = (size_t) (b1 - sb0);
                    const size_t n_el = nb * (size_t) idx_dim_;
                    idx_stage.resize(n_el);
                    idx_f16_stage.resize(n_el);
                    for (size_t bi = 0; bi < nb; ++bi) {
                        const size_t row_idx = (size_t) ((sb0 + (int64_t) bi) * r + r - 1 - from);
                        float* blk = idx_stage.data() + bi * (size_t) idx_dim_;
                        if (idx_q8) unpack_idx_q8(src + row_idx * key_b, blk, (size_t) idx_dim_);
                        else std::memcpy(blk, src + row_idx * key_b, f32_key_b);
                    }
                    for (size_t j = 0; j < n_el; ++j) idx_f16_stage[j] = f32_to_idx_f16(idx_stage[j]);
                    stream_copy_1d((uint8_t*) S.idx_pool_f16 + (size_t) (sb0 - pfx_blks) * f16_key_b,
                                   idx_f16_stage.data(), nb * f16_key_b, cudaMemcpyHostToDevice, st_,
                                   "load idx_pool f16", true);
                } else if (idx_q8) {
                    const size_t nb = (size_t) (b1 - sb0);
                    idx_stage.resize(nb * (size_t) idx_dim_);
                    for (size_t bi = 0; bi < nb; ++bi) {
                        const size_t row_idx = (size_t) ((sb0 + (int64_t) bi) * r + r - 1 - from);
                        unpack_idx_q8(src + row_idx * key_b, idx_stage.data() + bi * (size_t) idx_dim_,
                                      (size_t) idx_dim_);
                    }
                    stream_copy_1d((uint8_t*) S.idx_pool + (size_t) (sb0 - pfx_blks) * f32_key_b,
                                   idx_stage.data(), nb * f32_key_b, cudaMemcpyHostToDevice, st_,
                                   "load idx_pool", true);
                } else {
                    copy_rows_2d((uint8_t*) S.idx_pool + (size_t) (sb0 - pfx_blks) * key_b, key_b,
                                 src + (size_t) (sb0 * r + r - 1 - from) * key_b, (size_t) r * key_b,
                                 key_b, (size_t) (b1 - sb0), cudaMemcpyHostToDevice, "load idx_pool", st_, false);
                }
            }
        }
        src += (size_t) count * key_b;
    }
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (ring > 0 && !basinkv_on()) {
        if (in_load_rows_batch_) {
            load_rows_batch_hi_ = std::max(load_rows_batch_hi_, first + n);
        } else {
            sync_hot_ring(first + n);
        }
    }
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
namespace {

struct FlatIdxBlockRange {
    int64_t b0 = 0;
    int64_t b1 = 0;
    int64_t count = 0;   // max(0, b1 - b0) when b0 >= 0
};

FlatIdxBlockRange flat_idx_block_range(int64_t first, int64_t n, int idx_block) noexcept {
    FlatIdxBlockRange out{};
    if (n <= 0 || idx_block <= 0 || first < 0 || n > INT64_MAX - first || first > INT64_MAX - idx_block)
        return out;
    const int64_t r = idx_block;
    const int64_t b0 = (first + r) / r - 1;
    const int64_t b1 = (first + n) / r;
    out.b0 = b0;
    out.b1 = b1;
    if (b0 >= 0 && b1 > b0) out.count = b1 - b0;
    return out;
}

bool flat_idx_slot_bytes(bool compact, int64_t from, int64_t count,
                         int idx_dim, int idx_block, size_t& out_bytes) noexcept {
    out_bytes = 0;
    if (count < 0 || idx_dim <= 0 || idx_block <= 0) return false;
    if (compact) {
        if (idx_block <= 1 || (idx_dim % idx_block) != 0) return false;
        const size_t sb = static_cast<size_t>(idx_dim / idx_block) * sizeof(float);
        if (sb == 0 || static_cast<size_t>(count) > SIZE_MAX / sb) return false;
        out_bytes = static_cast<size_t>(count) * sb;
        return true;
    }
    const size_t f32_key_b = static_cast<size_t>(idx_dim) * sizeof(float);
    if (f32_key_b == 0) return false;
    const FlatIdxBlockRange br = flat_idx_block_range(from, count, idx_block);
    if (br.count == 0) return true;
    if (static_cast<size_t>(br.count) > SIZE_MAX / f32_key_b) return false;
    out_bytes = static_cast<size_t>(br.count) * f32_key_b;
    return true;
}

}  // namespace
#endif

bool Qwen4::supports_pinned_park() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return !next_ && !kv_staged_ && !kv_demoted_ && kv_ring() == 0 && !basinkv_on() &&
           opt_.kv_format == KvFmt::kQ8_0 && kv_rs_ != 0 &&
           (kv_rs_ % 32u) == 0 && (head_dim_ % 32) == 0 && !idx_pool_fp16();
#else
    return false;
#endif
}

size_t Qwen4::pinned_park_flat_bytes(int64_t first, int64_t n) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!supports_pinned_park() || !cuda_pinned_park_enabled()) return 0;
    if (n <= 0 || first < 0 || first > opt_.max_context || n > opt_.max_context - first) return 0;

    const size_t crow = (size_t) n_kv_ * head_dim_;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t ps = (kv_rs_ / 32u) * sizeof(uint16_t);
    if (crow == 0 || srow == 0 || ps == 0 || ps > SIZE_MAX - kv_rs_ ||
        crow > SIZE_MAX / 2u || srow > SIZE_MAX / 2u)
        return 0;

    const bool cow_active =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_) > 0;
#else
        false;
#endif
    size_t n_attn = 0;
    if (cow_active) {
#if defined(STRATA_POLY_HAS_KV_COW)
        if (kv_codes_slab_buf_idx_ == SIZE_MAX || kv_scales_slab_buf_idx_ == SIZE_MAX) return 0;
        const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
        const int64_t end = first + n;
        const int64_t m1 = (first < pfx_len) ? (std::min<int64_t>(end, pfx_len) - first) : 0;
        const int64_t s0 = (end > pfx_len) ? (std::max<int64_t>(first, pfx_len) - pfx_len) : 0;
        const int64_t m2 = (end > pfx_len) ? (end - std::max<int64_t>(first, pfx_len)) : 0;
        if (m1 < 0 || m2 < 0 || m1 + m2 != n) return 0;
        const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
        const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
        if (m1 > 0 && (!cs_view.pfx || !ss_view.pfx)) return 0;
        if (m2 > 0) {
            if (!cs_view.sfx || !ss_view.sfx || cs_view.sfx_cap == 0 || ss_view.sfx_cap == 0 ||
                s0 < 0 || s0 > INT64_MAX - m2)
                return 0;
            const size_t sfx_end_u = static_cast<size_t>(s0 + m2);
            if (sfx_end_u > cs_view.sfx_cap / kv_rs_ || sfx_end_u > ss_view.sfx_cap / ps) return 0;
        }
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales ||
                B.slab_scales_off > SIZE_MAX / sizeof(uint16_t))
                return 0;
            const size_t kco = B.slab_codes_off;
            const size_t kso = B.slab_scales_off * sizeof(uint16_t);
            if (n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow) ||
                kco != n_attn * (2u * crow) || kso != n_attn * (2u * srow))
                return 0;
            ++n_attn;
        }
#else
        return 0;
#endif
    } else {
        const uint8_t* base_codes = nullptr;
        const uint8_t* base_scales = nullptr;
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales) return 0;
            const auto* kc = reinterpret_cast<const uint8_t*>(B.k_codes);
            const auto* vc = reinterpret_cast<const uint8_t*>(B.v_codes);
            const auto* ks = reinterpret_cast<const uint8_t*>(B.k_scales);
            const auto* vs = reinterpret_cast<const uint8_t*>(B.v_scales);
            if (!base_codes) {
                base_codes = kc;
                base_scales = ks;
            }
            const uintptr_t bc = reinterpret_cast<uintptr_t>(base_codes);
            const uintptr_t bs = reinterpret_cast<uintptr_t>(base_scales);
            if (reinterpret_cast<uintptr_t>(kc) < bc || reinterpret_cast<uintptr_t>(vc) < bc ||
                reinterpret_cast<uintptr_t>(ks) < bs || reinterpret_cast<uintptr_t>(vs) < bs ||
                n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow))
                return 0;
            const size_t kco = static_cast<size_t>(reinterpret_cast<uintptr_t>(kc) - bc);
            const size_t vco = static_cast<size_t>(reinterpret_cast<uintptr_t>(vc) - bc);
            const size_t kso = static_cast<size_t>(reinterpret_cast<uintptr_t>(ks) - bs);
            const size_t vso = static_cast<size_t>(reinterpret_cast<uintptr_t>(vs) - bs);
            if (kco != n_attn * (2u * crow) || vco != kco + crow ||
                kso != n_attn * (2u * srow) || vso != kso + srow)
                return 0;
            ++n_attn;
        }
        if (!base_codes || !base_scales) return 0;
    }
    if (n_attn == 0 || n_attn * (2u * crow) != kv_rs_ || n_attn * (2u * srow) != ps) return 0;

    const size_t n_u = static_cast<size_t>(n);
    const size_t kv_row = kv_rs_ + ps;
    if (n_u > SIZE_MAX / kv_row) return 0;
    size_t total = n_u * kv_row;

    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = cow_active ? seq_kv_cow_pfx_blocks(bound_) : 0;
        const void* ip_pfx = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                 ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx).pfx
                                 : nullptr;
        if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
        if (cow_active && pfx_blks > 0 && !ip_pfx) return 0;
#else
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
        size_t slot_b = 0;
        if (!flat_idx_slot_bytes(compact_idx_slot(B), first, n, idx_dim_, B.idx_block, slot_b)) return 0;
        if (slot_b > SIZE_MAX - total) return 0;
        total += slot_b;
    }
    const size_t min_bytes = pinned_park_min_bytes_override_ > 0 ? pinned_park_min_bytes_override_ : (size_t(4) << 20);
    if (total < min_bytes) return 0;
    return total;
#else
    (void) first;
    (void) n;
    return 0;
#endif
}

Engine::PinnedParkAlloc Qwen4::alloc_pinned_park_buffer(size_t bytes) {
    return alloc_cuda_pinned_park_buffer(bytes);
}

bool Qwen4::save_rows_flat_pinned(int64_t first, int64_t n, uint8_t* dst) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (next_ || !dst || !st_ || kv_staged_ || kv_demoted_ || kv_ring() != 0 || basinkv_on() ||
        opt_.kv_format != KvFmt::kQ8_0 || kv_rs_ == 0 || (kv_rs_ % 32u) != 0 ||
        (head_dim_ % 32) != 0 || idx_pool_fp16())
        return false;
    if (n <= 0 || first < 0 || first > opt_.max_context || n > opt_.max_context - first) return false;

    const size_t crow = (size_t) n_kv_ * head_dim_;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t ps = (kv_rs_ / 32u) * sizeof(uint16_t);
    if (crow == 0 || srow == 0 || ps == 0 || ps > SIZE_MAX - kv_rs_ ||
        crow > SIZE_MAX / 2u || srow > SIZE_MAX / 2u)
        return false;

    const size_t n_u = static_cast<size_t>(n);
    if (n_u > SIZE_MAX / (kv_rs_ + ps)) return false;
    const size_t codes_bytes = n_u * kv_rs_;
    const size_t scales_bytes = n_u * ps;
    const size_t kv_total = codes_bytes + scales_bytes;

    struct CopyOp {
        const void* dev = nullptr;
        size_t dst_off = 0;
        size_t bytes = 0;
    };
    struct ZeroOp {
        size_t dst_off = 0;
        size_t bytes = 0;
    };
    std::vector<CopyOp> copies;
    std::vector<ZeroOp> zeros;
    copies.reserve(4 + slots_.size() * 2);

    const bool cow_active =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_) > 0;
#else
        false;
#endif
    size_t n_attn = 0;
    if (cow_active) {
#if defined(STRATA_POLY_HAS_KV_COW)
        if (kv_codes_slab_buf_idx_ == SIZE_MAX || kv_scales_slab_buf_idx_ == SIZE_MAX) return false;
        const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
        const int64_t end = first + n;
        const int64_t m1 = (first < pfx_len) ? (std::min<int64_t>(end, pfx_len) - first) : 0;
        const int64_t s0 = (end > pfx_len) ? (std::max<int64_t>(first, pfx_len) - pfx_len) : 0;
        const int64_t m2 = (end > pfx_len) ? (end - std::max<int64_t>(first, pfx_len)) : 0;
        if (m1 < 0 || m2 < 0 || m1 + m2 != n) return false;
        const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
        const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
        if (m1 > 0 && (!cs_view.pfx || !ss_view.pfx)) return false;
        if (m2 > 0) {
            if (!cs_view.sfx || !ss_view.sfx || cs_view.sfx_cap == 0 || ss_view.sfx_cap == 0 ||
                s0 < 0 || s0 > INT64_MAX - m2)
                return false;
            const size_t sfx_end_u = static_cast<size_t>(s0 + m2);
            if (sfx_end_u > cs_view.sfx_cap / kv_rs_ || sfx_end_u > ss_view.sfx_cap / ps) return false;
        }
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales ||
                B.slab_scales_off > SIZE_MAX / sizeof(uint16_t))
                return false;
            const size_t kco = B.slab_codes_off;
            const size_t kso = B.slab_scales_off * sizeof(uint16_t);
            if (n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow) ||
                kco != n_attn * (2u * crow) || kso != n_attn * (2u * srow))
                return false;
            ++n_attn;
        }
        if (n_attn == 0 || n_attn * (2u * crow) != kv_rs_ || n_attn * (2u * srow) != ps) return false;
        if (m1 > 0) {
            const size_t f_u = static_cast<size_t>(first);
            const size_t m1_u = static_cast<size_t>(m1);
            copies.push_back({static_cast<const uint8_t*>(cs_view.pfx) + f_u * kv_rs_, 0u, m1_u * kv_rs_});
            copies.push_back({static_cast<const uint8_t*>(ss_view.pfx) + f_u * ps, codes_bytes, m1_u * ps});
        }
        if (m2 > 0) {
            const size_t m1_u = static_cast<size_t>(m1);
            const size_t s0_u = static_cast<size_t>(s0);
            const size_t m2_u = static_cast<size_t>(m2);
            copies.push_back({static_cast<const uint8_t*>(cs_view.sfx) + s0_u * kv_rs_,
                              m1_u * kv_rs_, m2_u * kv_rs_});
            copies.push_back({static_cast<const uint8_t*>(ss_view.sfx) + s0_u * ps,
                              codes_bytes + m1_u * ps, m2_u * ps});
        }
#else
        return false;
#endif
    } else {
        const uint8_t* base_codes = nullptr;
        const uint8_t* base_scales = nullptr;
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales) return false;
            const auto* kc = reinterpret_cast<const uint8_t*>(B.k_codes);
            const auto* vc = reinterpret_cast<const uint8_t*>(B.v_codes);
            const auto* ks = reinterpret_cast<const uint8_t*>(B.k_scales);
            const auto* vs = reinterpret_cast<const uint8_t*>(B.v_scales);
            if (!base_codes) {
                base_codes = kc;
                base_scales = ks;
            }
            const uintptr_t bc = reinterpret_cast<uintptr_t>(base_codes);
            const uintptr_t bs = reinterpret_cast<uintptr_t>(base_scales);
            if (reinterpret_cast<uintptr_t>(kc) < bc || reinterpret_cast<uintptr_t>(vc) < bc ||
                reinterpret_cast<uintptr_t>(ks) < bs || reinterpret_cast<uintptr_t>(vs) < bs ||
                n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow))
                return false;
            const size_t kco = static_cast<size_t>(reinterpret_cast<uintptr_t>(kc) - bc);
            const size_t vco = static_cast<size_t>(reinterpret_cast<uintptr_t>(vc) - bc);
            const size_t kso = static_cast<size_t>(reinterpret_cast<uintptr_t>(ks) - bs);
            const size_t vso = static_cast<size_t>(reinterpret_cast<uintptr_t>(vs) - bs);
            if (kco != n_attn * (2u * crow) || vco != kco + crow ||
                kso != n_attn * (2u * srow) || vso != kso + srow)
                return false;
            ++n_attn;
        }
        if (!base_codes || !base_scales || n_attn == 0 ||
            n_attn * (2u * crow) != kv_rs_ || n_attn * (2u * srow) != ps)
            return false;
        const size_t end_u = static_cast<size_t>(first + n);
        if (end_u > SIZE_MAX / kv_rs_ || end_u > SIZE_MAX / ps) return false;
        const size_t f_u = static_cast<size_t>(first);
        copies.push_back({base_codes + f_u * kv_rs_, 0u, codes_bytes});
        copies.push_back({base_scales + f_u * ps, codes_bytes, scales_bytes});
    }

    size_t idx_off = kv_total;
    const size_t f32_key_b = static_cast<size_t>(idx_dim_) * sizeof(float);
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = cow_active ? seq_kv_cow_pfx_blocks(bound_) : 0;
        const auto iv = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                            ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx)
                            : KvCowBufView{};
        const void* ip_pfx = iv.pfx;
        if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
        if (cow_active && pfx_blks > 0 && !ip_pfx) return false;
#else
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
        const bool compact = compact_idx_slot(B);
        size_t slot_b = 0;
        if (!flat_idx_slot_bytes(compact, first, n, idx_dim_, B.idx_block, slot_b)) return false;
        if (slot_b > SIZE_MAX - idx_off) return false;
        if (compact) {
            const auto sp = detail::compact_idx_save_span(first, n, idx_dim_, B.idx_block);
            if (sp.zero_bytes > slot_b || sp.dst_off > slot_b || sp.copy_bytes > slot_b - sp.dst_off) return false;
            if (sp.zero_bytes > 0) zeros.push_back({idx_off, sp.zero_bytes});
            if (sp.copy_bytes > 0) {
                if (sp.pool_off > SIZE_MAX - sp.copy_bytes) return false;
                const size_t p0 = sp.pool_off;
                const size_t p1 = sp.pool_off + sp.copy_bytes;
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0) {
                    if (!ip_pfx || f32_key_b == 0 || static_cast<size_t>(pfx_blks) > SIZE_MAX / f32_key_b)
                        return false;
                    const size_t pfx_bytes = static_cast<size_t>(pfx_blks) * f32_key_b;
                    if (p0 < pfx_bytes) {
                        const size_t b1 = std::min(p1, pfx_bytes) - p0;
                        copies.push_back({static_cast<const uint8_t*>(ip_pfx) + p0, idx_off + sp.dst_off, b1});
                    }
                    if (p1 > pfx_bytes) {
                        if (!S.idx_pool || iv.sfx_cap == 0) return false;
                        const size_t q0 = std::max(p0, pfx_bytes);
                        const size_t sfx_off = q0 - pfx_bytes;
                        const size_t sfx_len = p1 - q0;
                        if (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off) return false;
                        copies.push_back({reinterpret_cast<const uint8_t*>(S.idx_pool) + sfx_off,
                                          idx_off + sp.dst_off + (q0 - p0), sfx_len});
                    }
                } else
#endif
                {
                    if (!S.idx_pool) return false;
                    copies.push_back({reinterpret_cast<const uint8_t*>(S.idx_pool) + p0,
                                      idx_off + sp.dst_off, sp.copy_bytes});
                }
            }
        } else {
            const FlatIdxBlockRange br = flat_idx_block_range(first, n, B.idx_block);
            if (br.count > 0) {
                if (f32_key_b == 0 || static_cast<size_t>(br.b1) > SIZE_MAX / f32_key_b) return false;
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0) {
                    if (!ip_pfx) return false;
                    if (br.b0 < pfx_blks) {
                        const int64_t m1 = std::min(br.b1, pfx_blks) - br.b0;
                        copies.push_back({static_cast<const uint8_t*>(ip_pfx) +
                                              static_cast<size_t>(br.b0) * f32_key_b,
                                          idx_off, static_cast<size_t>(m1) * f32_key_b});
                    }
                    if (br.b1 > pfx_blks) {
                        if (!S.idx_pool || iv.sfx_cap == 0) return false;
                        const int64_t sb0 = std::max(br.b0, pfx_blks);
                        const size_t sfx_off = static_cast<size_t>(sb0 - pfx_blks) * f32_key_b;
                        const size_t sfx_len = static_cast<size_t>(br.b1 - sb0) * f32_key_b;
                        const size_t dst_rel = static_cast<size_t>(sb0 - br.b0) * f32_key_b;
                        if (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off ||
                            dst_rel > slot_b || sfx_len > slot_b - dst_rel)
                            return false;
                        copies.push_back({reinterpret_cast<const uint8_t*>(S.idx_pool) + sfx_off,
                                          idx_off + dst_rel, sfx_len});
                    }
                } else
#endif
                {
                    if (!S.idx_pool) return false;
                    copies.push_back({reinterpret_cast<const uint8_t*>(S.idx_pool) +
                                          static_cast<size_t>(br.b0) * f32_key_b,
                                      idx_off, slot_b});
                }
            }
        }
        idx_off += slot_b;
    }

    OnCard here(device_, split_);
    if (kv_stream_) {
        if (cudaStreamSynchronize(cs(kv_stream_)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    for (const CopyOp& op : copies) {
        if (op.bytes == 0) continue;
        if (cudaMemcpyAsync(dst + op.dst_off, op.dev, op.bytes, cudaMemcpyDeviceToHost, cs(st_)) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize(cs(st_));
            (void) cudaGetLastError();
            return false;
        }
    }
    for (const ZeroOp& z : zeros) {
        std::memset(dst + z.dst_off, 0, z.bytes);
    }
    if (cudaStreamSynchronize(cs(st_)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    (void) first;
    (void) n;
    (void) dst;
    return false;
#endif
}

bool Qwen4::load_rows_flat_pinned(const uint8_t* src, int64_t from, int64_t count,
                                  int64_t first, int64_t n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int64_t pre_pfx_len =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_);
#else
        0;
#endif
    const auto fail = [&](const char* why) noexcept -> bool {
        std::fprintf(stderr,
                     "strata-poly: load_rows_flat_pinned failed (%s): bound=%d from=%lld count=%lld "
                     "first=%lld n=%lld pre_pfx_len=%lld kv_rows=%lld kv_rs=%zu staged=%d demoted=%d\n",
                     why, bound_, (long long) from, (long long) count, (long long) first, (long long) n,
                     (long long) pre_pfx_len, (long long) kv_rows_, kv_rs_,
                     kv_staged_ ? 1 : 0, kv_demoted_ ? 1 : 0);
        return false;
    };

    // Phase 1: Pure read-only validation before any state mutation, materialize, or cover().
    if (next_ || !src || !st_ || kv_staged_ || kv_demoted_ || kv_ring() != 0 || basinkv_on() ||
        opt_.kv_format != KvFmt::kQ8_0 || kv_rs_ == 0 || (kv_rs_ % 32u) != 0 ||
        (head_dim_ % 32) != 0 || idx_pool_fp16())
        return fail("pre_config");
    if (from < 0 || count < 0 || first < from || n < 0 ||
        count > INT64_MAX - from || n > INT64_MAX - first ||
        first + n > from + count || first + n > opt_.max_context)
        return fail("pre_range");
    if (n == 0) return true;

    const size_t crow = (size_t) n_kv_ * head_dim_;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t ps = (kv_rs_ / 32u) * sizeof(uint16_t);
    if (crow == 0 || srow == 0 || ps == 0 || ps > SIZE_MAX - kv_rs_ ||
        crow > SIZE_MAX / 2u || srow > SIZE_MAX / 2u)
        return fail("pre_row_geom");
    const size_t cnt_u = static_cast<size_t>(count);
    const size_t n_u = static_cast<size_t>(n);
    const size_t skip_u = static_cast<size_t>(first - from);
    if (cnt_u > SIZE_MAX / (kv_rs_ + ps)) return fail("pre_src_kv_overflow");
    const size_t src_codes_bytes = cnt_u * kv_rs_;
    const size_t src_scales_bytes = cnt_u * ps;
    const size_t src_kv_total = src_codes_bytes + src_scales_bytes;

    const auto validate_cow_kv_layers = [&]() noexcept -> bool {
#if defined(STRATA_POLY_HAS_KV_COW)
        if (kv_codes_slab_buf_idx_ == SIZE_MAX || kv_scales_slab_buf_idx_ == SIZE_MAX) return false;
        size_t n_attn = 0;
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales ||
                B.slab_scales_off > SIZE_MAX / sizeof(uint16_t))
                return false;
            const size_t kco = B.slab_codes_off;
            const size_t kso = B.slab_scales_off * sizeof(uint16_t);
            if (n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow) ||
                kco != n_attn * (2u * crow) || kso != n_attn * (2u * srow))
                return false;
            ++n_attn;
        }
        return n_attn > 0 && n_attn * (2u * crow) == kv_rs_ && n_attn * (2u * srow) == ps;
#else
        return false;
#endif
    };
    const auto validate_nocow_kv_layers = [&](uint8_t*& out_codes, uint8_t*& out_scales) noexcept -> bool {
        out_codes = nullptr;
        out_scales = nullptr;
        size_t n_attn = 0;
        for (CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            if (!B.v_codes || !B.k_scales || !B.v_scales) return false;
            auto* kc = reinterpret_cast<uint8_t*>(B.k_codes);
            auto* vc = reinterpret_cast<uint8_t*>(B.v_codes);
            auto* ks = reinterpret_cast<uint8_t*>(B.k_scales);
            auto* vs = reinterpret_cast<uint8_t*>(B.v_scales);
            if (!out_codes) {
                out_codes = kc;
                out_scales = ks;
            }
            const uintptr_t bc = reinterpret_cast<uintptr_t>(out_codes);
            const uintptr_t bs = reinterpret_cast<uintptr_t>(out_scales);
            if (reinterpret_cast<uintptr_t>(kc) < bc || reinterpret_cast<uintptr_t>(vc) < bc ||
                reinterpret_cast<uintptr_t>(ks) < bs || reinterpret_cast<uintptr_t>(vs) < bs ||
                n_attn > SIZE_MAX / (2u * crow) || n_attn > SIZE_MAX / (2u * srow))
                return false;
            const size_t kco = static_cast<size_t>(reinterpret_cast<uintptr_t>(kc) - bc);
            const size_t vco = static_cast<size_t>(reinterpret_cast<uintptr_t>(vc) - bc);
            const size_t kso = static_cast<size_t>(reinterpret_cast<uintptr_t>(ks) - bs);
            const size_t vso = static_cast<size_t>(reinterpret_cast<uintptr_t>(vs) - bs);
            if (kco != n_attn * (2u * crow) || vco != kco + crow ||
                kso != n_attn * (2u * srow) || vso != kso + srow)
                return false;
            ++n_attn;
        }
        return out_codes && out_scales && n_attn > 0 &&
               n_attn * (2u * crow) == kv_rs_ && n_attn * (2u * srow) == ps;
    };

    const bool pre_cow = pre_pfx_len > 0;
    const bool will_materialize = pre_cow && first < pre_pfx_len;
    if (pre_cow) {
#if defined(STRATA_POLY_HAS_KV_COW)
        if (!validate_cow_kv_layers()) return fail("pre_cow_layers");
        if (!will_materialize) {
            const int64_t s0 = first - pre_pfx_len;
            if (s0 < 0 || s0 > INT64_MAX - n) return fail("pre_cow_s0_range");
            const size_t sfx_end_u = static_cast<size_t>(s0 + n);
            if (sfx_end_u > SIZE_MAX / kv_rs_ || sfx_end_u > SIZE_MAX / ps) return fail("pre_cow_sfx_overflow");
            const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
            const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
            // Do not bound against cs_view.sfx_cap / ss_view.sfx_cap before cover(first + n):
            // on CUDA VMM, sfx_cap reports currently mapped suffix bytes, which may be > 0 from
            // an earlier wave and grow only once Phase 2 runs cover(first + n).
            if (!cs_view.sfx || !ss_view.sfx) return fail("pre_cow_sfx_null");
        } else {
            const size_t end_u = static_cast<size_t>(first + n);
            if (end_u > SIZE_MAX / kv_rs_ || end_u > SIZE_MAX / ps) return fail("pre_materialize_overflow");
        }
#else
        return fail("pre_cow_unsupported");
#endif
    } else {
        uint8_t* tmp_c = nullptr;
        uint8_t* tmp_s = nullptr;
        if (!validate_nocow_kv_layers(tmp_c, tmp_s)) return fail("pre_nocow_layers");
        const size_t end_u = static_cast<size_t>(first + n);
        if (end_u > SIZE_MAX / kv_rs_ || end_u > SIZE_MAX / ps) return fail("pre_nocow_overflow");
    }

    const size_t f32_key_b = static_cast<size_t>(idx_dim_) * sizeof(float);
    {
        size_t pre_idx_off = src_kv_total;
        for (const CacheSlot& S : slots_) {
            const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
            const int64_t pfx_blks = pre_cow ? seq_kv_cow_pfx_blocks(bound_) : 0;
            const void* ip_pfx = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                                     ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx).pfx
                                     : nullptr;
            if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
            if (pre_cow && pfx_blks > 0 && !ip_pfx) return fail("pre_idx_pfx_null");
#else
            if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
            const bool compact = compact_idx_slot(B);
            size_t slot_b = 0;
            if (!flat_idx_slot_bytes(compact, from, count, idx_dim_, B.idx_block, slot_b))
                return fail("pre_idx_slot_bytes");
            if (slot_b > SIZE_MAX - pre_idx_off) return fail("pre_idx_off_overflow");
            if (compact) {
                const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
                if (sp.copy_bytes > 0) {
                    if (sp.dst_off > slot_b || sp.copy_bytes > slot_b - sp.dst_off ||
                        sp.pool_off > SIZE_MAX - sp.copy_bytes)
                        return fail("pre_cidx_span");
#if defined(STRATA_POLY_HAS_KV_COW)
                    if (!will_materialize && pfx_blks > 0) {
                        if (f32_key_b == 0 || static_cast<size_t>(pfx_blks) > SIZE_MAX / f32_key_b)
                            return fail("pre_cidx_pfx_overflow");
                        const size_t pfx_bytes = static_cast<size_t>(pfx_blks) * f32_key_b;
                        if (sp.pool_off + sp.copy_bytes > pfx_bytes && !S.idx_pool)
                            return fail("pre_cidx_cow_pool_null");
                    } else if (!will_materialize && !S.idx_pool) {
                        return fail("pre_cidx_pool_null");
                    }
#else
                    if (!S.idx_pool) return fail("pre_cidx_pool_null");
#endif
                }
            } else {
                const FlatIdxBlockRange br_saved = flat_idx_block_range(from, count, B.idx_block);
                const FlatIdxBlockRange br_sub = flat_idx_block_range(first, n, B.idx_block);
                if (br_sub.count > 0) {
                    if (br_saved.count == 0 || br_sub.b0 < br_saved.b0 || br_sub.b1 > br_saved.b1)
                        return fail("pre_fidx_block_range");
                    if (f32_key_b == 0 || static_cast<size_t>(br_sub.b1) > SIZE_MAX / f32_key_b)
                        return fail("pre_fidx_overflow");
#if defined(STRATA_POLY_HAS_KV_COW)
                    if (!will_materialize && pfx_blks > 0) {
                        if (br_sub.b1 > pfx_blks && !S.idx_pool) return fail("pre_fidx_cow_pool_null");
                    } else if (!will_materialize && !S.idx_pool) {
                        return fail("pre_fidx_pool_null");
                    }
#else
                    if (!S.idx_pool) return fail("pre_fidx_pool_null");
#endif
                }
            }
            pre_idx_off += slot_b;
        }
    }

    // Phase 2: All static preconditions passed — mutate/materialize/cover and re-verify live mapping.
    full_graph_synced_ = false;
    kv_demote_skipped_ = false;
    struct LoadRowsHiGuard {
        int64_t& hi;
        int64_t prev;
        LoadRowsHiGuard(int64_t& slot, int64_t next_hi) noexcept : hi(slot), prev(slot) { hi = next_hi; }
        ~LoadRowsHiGuard() noexcept { hi = prev; }
        LoadRowsHiGuard(const LoadRowsHiGuard&) = delete;
        LoadRowsHiGuard& operator=(const LoadRowsHiGuard&) = delete;
    } load_rows_hi_guard(load_rows_hi_, std::max<int64_t>(0, first));

    OnCard here(device_, split_);
    qsa_mc_clear();
#if defined(STRATA_POLY_HAS_KV_COW)
    if (will_materialize) materialize_bound_kv_cow_prefix(pre_pfx_len);
#endif
    cover(first + n);
    if (kv_staged_ || kv_demoted_ || kv_ring() != 0 || (!kv_.empty() && kv_rows_ < first + n))
        return fail("post_cover");
    if (batch_hostkv_on()) {
        bump_hk_epoch(bound_);
    } else if (hostkv_on()) {
        hk_clear_all();
    }
    prefetched_il_ = -1;

    // Phase 3: Build H2D CopyOps strictly from fresh post-materialize/post-cover views and bounds.
    struct CopyOp {
        void* dev = nullptr;
        size_t src_off = 0;
        size_t bytes = 0;
    };
    std::vector<CopyOp> copies;
    copies.reserve(2 + slots_.size());

    const bool cow_active =
#if defined(STRATA_POLY_HAS_KV_COW)
        seq_kv_cow_pfx_len(bound_) > 0;
#else
        false;
#endif
    if (cow_active) {
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
        if (first < pfx_len || !validate_cow_kv_layers()) return fail("post_cow_layers");
        const int64_t s0 = first - pfx_len;
        if (s0 < 0 || s0 > INT64_MAX - n) return fail("post_cow_s0_range");
        const auto cs_view = kv_cow_buf_view(bound_, kv_codes_slab_buf_idx_);
        const auto ss_view = kv_cow_buf_view(bound_, kv_scales_slab_buf_idx_);
        if (!cs_view.sfx || !ss_view.sfx || cs_view.sfx_cap == 0 || ss_view.sfx_cap == 0)
            return fail("post_cow_sfx_null");
        const size_t sfx_end_u = static_cast<size_t>(s0 + n);
        if (sfx_end_u > cs_view.sfx_cap / kv_rs_ || sfx_end_u > ss_view.sfx_cap / ps)
            return fail("post_cow_sfx_cap");
        const size_t s0_u = static_cast<size_t>(s0);
        copies.push_back({static_cast<uint8_t*>(cs_view.sfx) + s0_u * kv_rs_,
                          skip_u * kv_rs_, n_u * kv_rs_});
        copies.push_back({static_cast<uint8_t*>(ss_view.sfx) + s0_u * ps,
                          src_codes_bytes + skip_u * ps, n_u * ps});
#else
        return fail("post_cow_unsupported");
#endif
    } else {
        uint8_t* base_codes = nullptr;
        uint8_t* base_scales = nullptr;
        if (!validate_nocow_kv_layers(base_codes, base_scales)) return fail("post_nocow_layers");
        const size_t end_u = static_cast<size_t>(first + n);
        if (end_u > SIZE_MAX / kv_rs_ || end_u > SIZE_MAX / ps) return fail("post_nocow_overflow");
        const size_t f_u = static_cast<size_t>(first);
        copies.push_back({base_codes + f_u * kv_rs_, skip_u * kv_rs_, n_u * kv_rs_});
        copies.push_back({base_scales + f_u * ps, src_codes_bytes + skip_u * ps, n_u * ps});
    }

    size_t idx_off = src_kv_total;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
#if defined(STRATA_POLY_HAS_KV_COW)
        const int64_t pfx_blks = cow_active ? seq_kv_cow_pfx_blocks(bound_) : 0;
        const auto iv = (pfx_blks > 0 && S.idx_pool_buf_idx != SIZE_MAX)
                            ? kv_cow_buf_view(bound_, S.idx_pool_buf_idx)
                            : KvCowBufView{};
        const void* ip_pfx = iv.pfx;
        if ((!has_idx_pool(S) && !ip_pfx) || B.idx_block <= 0) continue;
        if (cow_active && pfx_blks > 0 && !ip_pfx) return fail("post_idx_pfx_null");
#else
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
#endif
        const bool compact = compact_idx_slot(B);
        size_t slot_b = 0;
        if (!flat_idx_slot_bytes(compact, from, count, idx_dim_, B.idx_block, slot_b))
            return fail("post_idx_slot_bytes");
        if (slot_b > SIZE_MAX - idx_off) return fail("post_idx_off_overflow");
        if (compact) {
            const auto sp = detail::compact_idx_load_span(from, first, n, idx_dim_, B.idx_block);
            if (sp.copy_bytes > 0) {
                if (sp.dst_off > slot_b || sp.copy_bytes > slot_b - sp.dst_off ||
                    sp.pool_off > SIZE_MAX - sp.copy_bytes)
                    return fail("post_cidx_span");
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0) {
                    if (!ip_pfx || f32_key_b == 0 || static_cast<size_t>(pfx_blks) > SIZE_MAX / f32_key_b)
                        return fail("post_cidx_pfx_overflow");
                    const size_t pfx_bytes = static_cast<size_t>(pfx_blks) * f32_key_b;
                    const size_t p0 = sp.pool_off;
                    const size_t p1 = sp.pool_off + sp.copy_bytes;
                    if (p1 > pfx_bytes) {
                        if (!S.idx_pool || iv.sfx_cap == 0) return fail("post_cidx_sfx_null");
                        const size_t q0 = std::max(p0, pfx_bytes);
                        const size_t sfx_off = q0 - pfx_bytes;
                        const size_t sfx_len = p1 - q0;
                        if (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off)
                            return fail("post_cidx_sfx_cap");
                        copies.push_back({reinterpret_cast<uint8_t*>(S.idx_pool) + sfx_off,
                                          idx_off + sp.dst_off + (q0 - p0), sfx_len});
                    }
                } else
#endif
                {
                    if (!S.idx_pool) return fail("post_cidx_pool_null");
                    copies.push_back({reinterpret_cast<uint8_t*>(S.idx_pool) + sp.pool_off,
                                      idx_off + sp.dst_off, sp.copy_bytes});
                }
            }
        } else {
            const FlatIdxBlockRange br_saved = flat_idx_block_range(from, count, B.idx_block);
            const FlatIdxBlockRange br_sub = flat_idx_block_range(first, n, B.idx_block);
            if (br_sub.count > 0) {
                if (br_saved.count == 0 || br_sub.b0 < br_saved.b0 || br_sub.b1 > br_saved.b1)
                    return fail("post_fidx_block_range");
                if (f32_key_b == 0 || static_cast<size_t>(br_sub.b1) > SIZE_MAX / f32_key_b)
                    return fail("post_fidx_overflow");
#if defined(STRATA_POLY_HAS_KV_COW)
                if (pfx_blks > 0) {
                    if (!ip_pfx) return fail("post_fidx_pfx_null");
                    if (br_sub.b1 > pfx_blks) {
                        if (!S.idx_pool || iv.sfx_cap == 0) return fail("post_fidx_sfx_null");
                        const int64_t sb0 = std::max(br_sub.b0, pfx_blks);
                        const size_t sfx_off = static_cast<size_t>(sb0 - pfx_blks) * f32_key_b;
                        const size_t sfx_len = static_cast<size_t>(br_sub.b1 - sb0) * f32_key_b;
                        const size_t src_rel = static_cast<size_t>(sb0 - br_saved.b0) * f32_key_b;
                        if (sfx_off > iv.sfx_cap || sfx_len > iv.sfx_cap - sfx_off ||
                            src_rel > slot_b || sfx_len > slot_b - src_rel)
                            return fail("post_fidx_sfx_cap");
                        copies.push_back({reinterpret_cast<uint8_t*>(S.idx_pool) + sfx_off,
                                          idx_off + src_rel, sfx_len});
                    }
                } else
#endif
                {
                    if (!S.idx_pool) return fail("post_fidx_pool_null");
                    const size_t src_rel = static_cast<size_t>(br_sub.b0 - br_saved.b0) * f32_key_b;
                    const size_t copy_len = static_cast<size_t>(br_sub.count) * f32_key_b;
                    if (src_rel > slot_b || copy_len > slot_b - src_rel)
                        return fail("post_fidx_src_bounds");
                    copies.push_back({reinterpret_cast<uint8_t*>(S.idx_pool) +
                                          static_cast<size_t>(br_sub.b0) * f32_key_b,
                                      idx_off + src_rel, copy_len});
                }
            }
        }
        idx_off += slot_b;
    }

    const auto fail_cuda = [&](const char* why, cudaError_t err) -> bool {
        const char* es = cudaGetErrorString(err);
        std::fprintf(stderr,
                     "strata-poly: load_rows_flat_pinned failed (%s: %s): bound=%d from=%lld count=%lld "
                     "first=%lld n=%lld pre_pfx_len=%lld kv_rows=%lld kv_rs=%zu staged=%d demoted=%d\n",
                     why, es ? es : "unknown error", bound_, (long long) from, (long long) count,
                     (long long) first, (long long) n, (long long) pre_pfx_len, (long long) kv_rows_,
                     kv_rs_, kv_staged_ ? 1 : 0, kv_demoted_ ? 1 : 0);
        if (is_fatal_gpu_error_text(es)) ck(err, "load_rows_flat_pinned");
        (void) cudaGetLastError();
        return false;
    };

    if (const cudaError_t err = cudaStreamSynchronize(cs(st_)); err != cudaSuccess) {
        return fail_cuda("cuda_pre_sync_st", err);
    }
    if (kv_stream_) {
        if (const cudaError_t err = cudaStreamSynchronize(cs(kv_stream_)); err != cudaSuccess) {
            return fail_cuda("cuda_pre_sync_kv", err);
        }
    }
    for (const CopyOp& op : copies) {
        if (op.bytes == 0) continue;
        if (const cudaError_t err =
                cudaMemcpyAsync(op.dev, src + op.src_off, op.bytes, cudaMemcpyHostToDevice, cs(st_));
            err != cudaSuccess) {
            (void) cudaGetLastError();
            const cudaError_t sync_err = cudaStreamSynchronize(cs(st_));
            (void) cudaGetLastError();
            if (sync_err != cudaSuccess && !is_fatal_gpu_error_text(cudaGetErrorString(err)) &&
                is_fatal_gpu_error_text(cudaGetErrorString(sync_err))) {
                return fail_cuda("cuda_memcpy_h2d_sync", sync_err);
            }
            return fail_cuda("cuda_memcpy_h2d", err);
        }
    }
    if (const cudaError_t err = cudaStreamSynchronize(cs(st_)); err != cudaSuccess) {
        return fail_cuda("cuda_post_sync_st", err);
    }
    return true;
#else
    (void) src;
    (void) from;
    (void) count;
    (void) first;
    (void) n;
    return false;
#endif
}

// --basinkv-pool-mib / --basinkv-paged: cold-pool reservation and CoW prefix snapshots (CUDA and Metal)
void Qwen4::reserve_cold(const int* seqs, const int* tokens, int n) {
    basinkv_reserve_cold(basin_store_.get(), [this](int s) { return basinkv_of(s); },
                         [this](int s) { return seq_pos(s); }, seqs, tokens, n, st_);
}

std::vector<int32_t> Qwen4::take_lost_blocks() {
    return basin_store_ ? basin_store_->take_lost() : std::vector<int32_t>{};
}

bool Qwen4::prepare_save_rows(int64_t end) {
    if (!basin_store_) return true;
    return basinkv_prepare_save(basin_store_.get(), basinkv_cur(), end, st_);
}

void Qwen4::prune_qsa_cow_orphans() {
    for (auto it = qsa_cow_snaps_.begin(); it != qsa_cow_snaps_.end();) {
        if (!basin_store_ || !basin_store_->has_prefix(it->first)) it = qsa_cow_snaps_.erase(it);
        else ++it;
    }
}

bool Qwen4::supports_cow_prefix() const {
    return basin_store_ && !next_;
}

uint64_t Qwen4::capture_cow_prefix(int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || len <= 0 || len > pos_) return 0;
    prune_qsa_cow_orphans();
    // The MTP layer's rows lag the trunk by one; pad it so the snapshot holds len rows on every layer.
    int mtp = -1;
    for (const CacheSlot& S : slots_)
        if (S.il == n_layer_ && S.basin_layer >= 0) { mtp = S.basin_layer; break; }
    // A pool too short for the pad or the tail flush: no CoW snapshot (the caller falls back to a host copy).
    uint64_t id = 0;
    try {
        if (!basinkv_prepare_save(basin_store_.get(), pool, len, st_)) return 0;
        if (mtp >= 0) pool->pad_zeros_to(mtp, (int32_t) len, st_);
        id = pool->capture_prefix_cow((int32_t) len, st_);
    } catch (const BasinKvPoolExhausted&) {
        return 0;
    } catch (const KvFull&) {
        return 0;
    }
    if (id == 0 || !basinkv_qsa_on()) return id;
    // --basinkv-qsa: the pooled block keys the trunk indexer scores live outside BasinKV; the snapshot keeps the
    // complete blocks of [0, len) on the host (the open block's raw rows come back with the checkpoint's state)
    try {
        QsaCowSnapshot snap;
        snap.prefix_len = len;
        const size_t key_b = idx_pool_block_bytes();
        sync_st("capture CoW QSA keys");
        bool any_qsa = false;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const CacheSlot& S = slots_[i];
            const Block& B = blocks_[(size_t) S.il];
            if (!has_idx_pool(S) || B.idx_block <= 0) continue;
            QsaCowLayer layer;
            layer.slot = i;
            layer.idx_block = B.idx_block;
            const size_t bytes = (size_t) (len / B.idx_block) * key_b;
            if (bytes > 0) {
                layer.keys.resize(bytes);
                ck(cudaMemcpyAsync(layer.keys.data(), idx_pool_ptr(S), bytes, cudaMemcpyDeviceToHost, cs(st_)),
                   "capture CoW QSA keys");
                any_qsa = true;
            }
            snap.bytes += bytes;
            snap.layers.push_back(std::move(layer));
        }
        if (any_qsa) sync_st("capture CoW QSA keys");
        qsa_cow_snaps_[id] = std::move(snap);
    } catch (...) {
        basin_store_->release_prefix(id, st_);
        throw;
    }
    return id;
}

bool Qwen4::mount_cow_prefix(uint64_t id, int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || id == 0) return false;
    prune_qsa_cow_orphans();
    if (!basin_store_->has_prefix(id)) return false;
    // with --basinkv-qsa a snapshot without its QSA keys cannot be mounted: nothing is touched
    const auto qsa = basinkv_qsa_on() ? qsa_cow_snaps_.find(id) : qsa_cow_snaps_.end();
    if (basinkv_qsa_on() && qsa == qsa_cow_snaps_.end()) return false;
    if (len > 0) cover_pages(len);   // the attention caches' pages, as load_rows() maps them
    if (!pool->mount_prefix_cow(id, (int32_t) len, st_)) return false;
    qsa_mc_clear();
    if (qsa == qsa_cow_snaps_.end()) return true;
    const QsaCowSnapshot& snap = qsa->second;
    const int64_t at = len >= 0 ? std::min(len, snap.prefix_len) : snap.prefix_len;
    const size_t key_b = idx_pool_block_bytes();
    bool any_qsa = false;
    for (const QsaCowLayer& layer : snap.layers) {
        if (layer.slot >= slots_.size() || layer.idx_block <= 0) continue;
        const CacheSlot& S = slots_[layer.slot];
        if (!has_idx_pool(S)) continue;
        const size_t bytes = std::min((size_t) (at / layer.idx_block) * key_b, layer.keys.size());
        if (bytes > 0) {
            h2d(idx_pool_ptr(S), layer.keys.data(), bytes);
            any_qsa = true;
        }
    }
    if (any_qsa) sync_st("mount CoW QSA keys");
    return true;
}

bool Qwen4::has_cow_prefix(uint64_t id) const {
    if (!basin_store_ || id == 0 || !basin_store_->has_prefix(id)) return false;
    return !basinkv_qsa_on() || qsa_cow_snaps_.count(id) != 0;
}

size_t Qwen4::cow_prefix_bytes(uint64_t id) const {
    if (!basin_store_ || id == 0) return 0;
    size_t bytes = basin_store_->prefix_bytes(id);
    if (const auto it = qsa_cow_snaps_.find(id); it != qsa_cow_snaps_.end()) bytes += it->second.bytes;
    return bytes;
}

void Qwen4::release_cow_prefix(uint64_t id) {
    qsa_cow_snaps_.erase(id);
    if (basin_store_ && id != 0) basin_store_->release_prefix(id, st_);
    prune_qsa_cow_orphans();
}

void Qwen4::restore_whole_from_host(int64_t pos) {
    if (pos <= 0 || !hk_format()) return;
    cover(pos);
    if (opt_.kv_format == KvFmt::kQ4_0) {   // the Q4_0 rows back, and the Q8_0 rows the attention reads made from them
        const int kv_stride = n_kv_ * head_dim_;
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 || !B.h_k_q4) continue;
            stream_copy_1d(B.k_q4, B.h_k_q4, (size_t) pos * q4_row, cudaMemcpyHostToDevice, st_, "restore k_q4");
            stream_copy_1d(B.v_q4, B.h_v_q4, (size_t) pos * q4_row, cudaMemcpyHostToDevice, st_, "restore v_q4");
            dequant_q4_to_q8(B.k_q4, B.k_codes, B.k_scales, kv_stride, (int) pos, st_);
            dequant_q4_to_q8(B.v_q4, B.v_codes, B.v_scales, kv_stride, (int) pos, st_);
        }
        ck(cudaStreamSynchronize(cs(st_)), "restore q4");
        return;
    }
    if (k8v4_kv()) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) nb * sizeof(uint16_t);
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        if (!q4_stage_v_ || q4_stage_srows_ <= 0)
            throw std::logic_error("restore_whole_from_host(k8v4): missing q4_stage_v_ buffer");
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes || !B.h_k_codes || !B.h_k_scales || !B.h_v_q4) continue;
            ck(cudaMemcpyAsync(B.k_codes, B.h_k_codes, (size_t) pos * crow, cudaMemcpyHostToDevice, cs(st_)),
               "restore k_codes");
            ck(cudaMemcpyAsync(B.k_scales, B.h_k_scales, (size_t) pos * srow, cudaMemcpyHostToDevice, cs(st_)),
               "restore k_scales");
            for (int64_t r = 0; r < pos; ) {
                const int chunk = (int) std::min<int64_t>(pos - r, q4_stage_srows_);
                ck(cudaMemcpyAsync(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "restore v_q4");
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) r * kv_stride, B.v_scales + (size_t) r * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "restore k8v4");
        return;
    }
    for (const CacheSlot& B : slots_) {
        Q4HkLayer L;
        hk_planes(B, L);
        if (!L.plane[0].dev || !L.plane[0].host) continue;
        for (int p = 0; p < L.n_planes; ++p)
            stream_copy_1d(L.plane[p].dev, L.plane[p].host, (size_t) pos * L.plane[p].row_bytes,
                           cudaMemcpyHostToDevice, st_, "restore_whole_from_host");
    }
    ck(cudaStreamSynchronize(cs(st_)), "restore_whole_from_host");
}

uint64_t Qwen4::estimate_solo_kv_vram_bytes(int max_ctx) const {
    if (max_ctx <= 0 || n_kv_ <= 0 || head_dim_ <= 0) return 0;
    const size_t ring = (opt_.kv_resident > 0 && opt_.kv_resident < max_ctx) ? (size_t) opt_.kv_resident : 0u;
    const size_t kv_rows = ring > 0 ? ring : (size_t) max_ctx;
    const size_t row_fp16 = (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t codes_row = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t scales_row = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t nvfp4_row = nvfp4_kv() ? nvfp4_row_bytes() : 0u;
    const size_t idx_row_b = idx_pool_block_bytes();
    uint64_t total = 0;
    for (const CacheSlot& S : slots_) {
        if (S.il < 0 || (size_t) S.il >= blocks_.size() || !runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn) continue;
        if (nvfp4_kv()) {
            total += static_cast<uint64_t>(kv_rows) * 2u * static_cast<uint64_t>(nvfp4_row);
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            total += static_cast<uint64_t>(kv_rows) * 2u * static_cast<uint64_t>(codes_row + scales_row);
            if (ring == 0 || kv_staged_) {
                total += static_cast<uint64_t>(kv_rows) * 2u * static_cast<uint64_t>(q4_row);
            }
        } else if (opt_.kv_format == KvFmt::kQ8_0 || k8v4_kv()) {
            total += static_cast<uint64_t>(kv_rows) * 2u * static_cast<uint64_t>(codes_row + scales_row);
        } else {
            total += static_cast<uint64_t>(kv_rows) * 2u * static_cast<uint64_t>(row_fp16);
        }
        if (B.idx_block > 0) {
            const size_t n_blocks = ((size_t) max_ctx + (size_t) B.idx_block - 1u) / (size_t) B.idx_block;
            total += static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(idx_row_b);
        }
    }
    return total;
}

Qwen4CudaScratchTrimDecision Qwen4::cuda_scratch_trim_decision(bool fattn_ok) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    bool any_gdn = false;
    bool all_fused = true;
    for (const Block& B : blocks_) {
        if (!B.gdn) continue;
        any_gdn = true;
        if (!B.wqkv_gate.p || !B.beta_alpha.p || !B.conv.p || !B.dt.p || !B.a.p || !B.o_norm.p ||
            (reinterpret_cast<uintptr_t>(B.conv.p) & 15u) != 0u) {
            all_fused = false;
            break;
        }
    }
    Qwen4CudaScratchTrimInputs in{};
    in.is_cuda_native = true;
    in.sm80_plus = cuda_detail::cuda_hw_topo(device_).sm_major >= 8;
    in.buf_rows = buf_rows_;
    in.stage_rows = kStageRows;
    in.dump = opt_.dump;
    in.gdn_prompt_enabled = q4_gdn_prompt_enabled();
    in.all_gdn_blocks_fused = any_gdn && all_fused;
    in.s_dim = s_dim_;
    in.k_heads = k_heads_;
    in.v_heads = v_heads_;
    in.batch = opt_.batch;
    in.window = opt_.window;
    in.two_scratch = two_scratch_;
    in.gdn_state_bf16 = gdn_state_bf16_;
    in.snap_f32 = (snap_dtype_ == SnapDtype::kF32);
    in.multi_seg_attn_enabled = q4_multi_seg_attn_enabled();
    in.fattn_enabled = fattn_ok;
    in.kv_ring_active = (kv_ring_alloc() > 0);
    in.basinkv_on = basinkv_on();
    in.nvfp4_kv = nvfp4_kv();
    in.head_dim = head_dim_;
    in.n_head = n_head_;
    in.n_kv = n_kv_;
    return qwen4_cuda_scratch_trim_policy(in);
#else
    (void) fattn_ok;
    return {};
#endif
}

CudaPromptScratchTrimPlan Qwen4::cuda_prompt_scratch_trim_plan() const {
    CudaPromptScratchTrimInputs in{};
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    in.is_cuda_native = true;
    in.autotune_on = cuda_detail::cuda_autotune_enabled() && !scratch_reserve_untrimmed_;
    if (device_ >= 0) {
        in.sm_major = cuda_detail::cuda_hw_topo(device_).sm_major;
    }
    in.gdn_prompt_enabled = q4_gdn_prompt_enabled();
    in.gdn_state_bf16 = gdn_state_bf16_;
    in.gdn_work_bytes = (buf_rows_ > 0 && v_heads_ > 0) ? q4_gdn_prompt_work_bytes(buf_rows_, v_heads_) : 0u;
    in.prefill_bf16_act_enabled = prefill_bf16_act_enabled();
    bool any_gdn = false;
    bool all_gdn_ok = true;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        if (!runs((int) il)) continue;
        const Block& B = blocks_[il];
        if (!B.gdn) continue;
        any_gdn = true;
        if (!B.wqkv_gate.p || !B.beta_alpha.p || !B.conv.p || !B.dt.p || !B.a.p || !B.o_norm.p ||
            (reinterpret_cast<uintptr_t>(fp(B.conv)) & 15u) != 0u) {
            all_gdn_ok = false;
            break;
        }
    }
    in.all_gdn_blocks_fused_ok = any_gdn && all_gdn_ok;
#endif
    in.two_scratch = two_scratch_;
    in.buf_rows = buf_rows_;
    in.stage_rows = kStageRows;
    in.dump = opt_.dump;
    in.batch = opt_.batch;
    in.window = opt_.window;
    in.n_embd = n_embd_;
    in.hc = hc_;
    in.hc_dim = hc_dim_;
    in.has_ple = has_ple_ && runs(ple_layer_);
    in.conv_dim = conv_dim_;
    in.d_inner = d_inner_;
    in.s_dim = s_dim_;
    in.k_heads = k_heads_;
    in.v_heads = v_heads_;
    in.gr_up_scratch_latched = gr_up_scratch_latched_;
    return plan_cuda_qwen4_prompt_trim(in);
}

void Qwen4::gr_up_gate_mean_fallback(const GrWeights& w, void* lo_xq_buf, float* out_mixed, void* out_xq, int n,
                                     const float* r_xn) {
    const int chunk_max = cuda_gr_gate_chunk_rows(gr_gate_floats_, hc_dim_, n);
    if (chunk_max <= 0) {
        throw std::logic_error("gr_up_gate_mean_fallback: gr_gate_ smaller than one hc_dim row");
    }
    if (chunk_max >= n) {
        lin(w.up, gr_lo_, gr_gate_, n, lo_xq_buf);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
        if (r_xn) {
            q4_gr_gate_mean_r(r_xn, gr_inv_, fp(w.norm), gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
            return;
        }
#else
        (void) r_xn;
#endif
        q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
        return;
    }
    const size_t lo_q8_row = lo_xq_buf ? kernels::native_q8_1_bytes(hc_lr_) : 0u;
    const size_t mix_q8_row = out_xq ? kernels::native_q8_1_bytes(n_embd_) : 0u;
    for (int off = 0; off < n; off += chunk_max) {
        const int chunk = std::min(chunk_max, n - off);
        void* lo_xq_c = lo_xq_buf ? (static_cast<uint8_t*>(lo_xq_buf) + (size_t) off * lo_q8_row) : nullptr;
        void* out_xq_c = out_xq ? (static_cast<uint8_t*>(out_xq) + (size_t) off * mix_q8_row) : nullptr;
        lin(w.up, gr_lo_ + (size_t) off * (size_t) hc_lr_, gr_gate_, chunk, lo_xq_c);
        q4_gr_gate_mean_quant(gr_xn_ + (size_t) off * (size_t) hc_dim_, gr_gate_,
                              out_mixed + (size_t) off * (size_t) n_embd_, out_xq_c, n_embd_, hc_, chunk, st_);
    }
}

void Qwen4::co_read_begins(int lead_seq, const int32_t* tokens, int n, const CoRead* co, int n_co) {
#if defined(STRATA_GPU_METAL)
    if (!df2_) return;
    const bool multi = metal_win_batch_df2_active() || df2_multi_on_;
    if (tokens && n > 0) df2_->observe_prompt_tokens(multi ? lead_seq : 0, tokens, n);
    if (co && n_co > 0) {
        for (int j = 0; j < n_co; ++j) {
            if (co[j].tokens && co[j].n > 0) {
                df2_->observe_prompt_tokens(multi ? co[j].seq : 0, co[j].tokens, co[j].n);
            }
        }
    }
#else
    (void) lead_seq;
    (void) tokens;
    (void) n;
    (void) co;
    (void) n_co;
#endif
}

}  // namespace strata::poly
