// src/poly/engine_state_io.cpp - Engine state/row snapshot I/O, pinned park & row ring,
// host RAM locking/trimming/reclaim, and uncached GGUF file reads.
#include "engine_internal.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include "canon_wkey.hpp"
#endif
#include "cold_lut_cache.hpp"
#include "cuda_elastic_evict_policy.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_pb_trim_policy.hpp"
#include "host_ram_guard_policy.hpp"
#include "host_ram_reclaim_policy.hpp"
#include "mmq.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "prefill_q8_fuse_policy.hpp"
#include "nvfp4_down_scatter_policy.hpp"
#include "nvfp4_swiglu_fuse_policy.hpp"
#include "phase_prof.hpp"
#include "vram_physical.hpp"
#include "poly_env.hpp"
#include "runtime.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/platform/memory.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/pipeline_cache.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace strata::poly {
using namespace engine_detail;

namespace {

#ifndef _WIN32
// A file's handle whose reads skip the file cache: O_DIRECT (whole 4 KiB blocks into aligned memory), F_NOCACHE on
// macOS; -1 where neither is there.
int open_uncached(const char* path) {
#if defined(O_DIRECT)
    return ::open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
#elif defined(F_NOCACHE)
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) != 0) {
        ::close(fd);
        return -1;
    }
#if defined(F_RDAHEAD)
    if (fd >= 0) (void) fcntl(fd, F_RDAHEAD, 0);
#endif
    return fd;
#else
    (void) path;
    return -1;
#endif
}

// n bytes at off of open_uncached()'s fd into dst: aligned interiors land directly into dst when dst and off share
// kBlock phase (Basalt a6cb577f, zero bounce memcpy); unaligned head/tail or phase-mismatched spans use a thread-local
// aligned bounce buffer.  macOS serves an F_NOCACHE read from the file cache unless in whole 16 KiB pages.
bool read_uncached(int fd, uint8_t* dst, uint64_t off, size_t n) {
    if (n == 0) return true;
#if defined(__APPLE__)
    constexpr size_t kBlock = 16384;
#else
    constexpr size_t kBlock = 4096;
#endif
    struct Buf {
        uint8_t* p = nullptr;
        size_t n = 0;
        ~Buf() { std::free(p); }
    };
    thread_local Buf b;
    const auto ensure_buf = [&](size_t span) -> bool {
        if (b.n >= span) return true;
        std::free(b.p);
        b.p = (uint8_t*) std::aligned_alloc(kBlock, span);
        b.n = b.p ? span : 0;
        return b.p != nullptr;
    };
    const auto pread_loop = [&](uint8_t* out, size_t len, size_t need, uint64_t pos) -> bool {
        size_t done = 0;
        while (done < need) {   // the file's last block may end short of len
            const ssize_t got = ::pread(fd, out + done, len - done, (off_t) (pos + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done += (size_t) got;
        }
        return true;
    };
    const size_t phase = (size_t) (off % kBlock);
    if (((uintptr_t) dst % kBlock) == phase) {
        size_t rem = n;
        uint64_t cur_off = off;
        uint8_t* cur_dst = dst;
        if (phase > 0) {
            if (!ensure_buf(kBlock)) return false;
            const size_t head = std::min(rem, kBlock - phase);
            if (!pread_loop(b.p, kBlock, phase + head, cur_off - phase)) return false;
            std::memcpy(cur_dst, b.p + phase, head);
            cur_off += head;
            cur_dst += head;
            rem -= head;
        }
        const size_t direct = (rem / kBlock) * kBlock;
        if (direct > 0) {
            if (!pread_loop(cur_dst, direct, direct, cur_off)) return false;
            cur_off += direct;
            cur_dst += direct;
            rem -= direct;
        }
        if (rem > 0) {
            if (!ensure_buf(kBlock)) return false;
            if (!pread_loop(b.p, kBlock, rem, cur_off)) return false;
            std::memcpy(cur_dst, b.p, rem);
        }
        return true;
    }
    const uint64_t lo = off / kBlock * kBlock, hi = (off + n + kBlock - 1) / kBlock * kBlock;
    const size_t span = (size_t) (hi - lo), need = (size_t) (off + n - lo);
    if (!ensure_buf(span)) return false;
    if (!pread_loop(b.p, span, need, lo)) return false;
    std::memcpy(dst, b.p + (off - lo), n);
    return true;
}
#endif

// Options::lock_experts: a span's pages locked into RAM, where the file cache cannot hand them to another program,
// reading in the ones it had already dropped; false when the system refuses (Linux past `ulimit -l`, Windows past
// the working-set minimum lock_outside() raised).  Unlocking takes the span's whole pages only: one it shares with
// a neighbour stays as the neighbour has it.
bool lock_pages(const uint8_t* p, size_t n, bool lock) {
    if (lock) {
#ifdef _WIN32
        return VirtualLock((void*) p, n) != 0;
#else
        return mlock(p, n) == 0;
#endif
    }
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (b <= a) return true;
#ifdef _WIN32
    return VirtualUnlock((void*) a, b - a) != 0;
#else
    return munlock((void*) a, b - a) == 0;
#endif
}

// cuBLAS's libraries: loaded at start, they stayed in the working set after that (135 MiB on the laptop, 68 MiB
// under Linux), though a request runs little of them.  Their pages leave it as drop_pages()'s do, and what a
// request runs comes back from the file cache.  Not the engine's own image: under Linux its code went to the disk
// with MADV_PAGEOUT and came back from it on the next request, 4 ms of a short prompt's 85.
void drop_images() {
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    HMODULE mods[1024];
    DWORD got = 0;
    if (!EnumProcessModules(self, mods, sizeof mods, &got)) return;
    for (DWORD i = 0; i < std::min<DWORD>(got / sizeof(HMODULE), 1024); ++i) {
        char name[MAX_PATH];
        if (!GetModuleBaseNameA(self, mods[i], name, sizeof name) || _strnicmp(name, "cublas", 6) != 0) continue;
        MODULEINFO mi{};
        if (!GetModuleInformation(self, mods[i], &mi, sizeof mi)) continue;
        const uint8_t* p = (const uint8_t*) mi.lpBaseOfDll;
        const uint8_t* end = p + mi.SizeOfImage;
        MEMORY_BASIC_INFORMATION r;
        while (p < end && VirtualQuery(p, &r, sizeof r) == sizeof r) {   // one call a region: they differ in rights
            if (r.State == MEM_COMMIT) VirtualUnlock(r.BaseAddress, r.RegionSize);
            p = (const uint8_t*) r.BaseAddress + r.RegionSize;
        }
    }
#else
    // Their code only: it is never written, so MADV_DONTNEED leaves it in the file cache.  Their other read-only
    // pages may be relocated private copies, which MADV_DONTNEED would throw away.
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return;
    char line[4352];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long a = 0, b = 0;
        char rights[8] = {};
        if (std::sscanf(line, "%lx-%lx %7s", &a, &b, rights) == 3 && std::strcmp(rights, "r-xp") == 0 &&
            std::strstr(line, "/libcublas"))
            madvise((void*) a, b - a, MADV_DONTNEED);
    }
    std::fclose(f);
#endif
}

}  // namespace

void Engine::capture_last_hidden_from_dev(const float* dev_row) {
    if (next_ || !capture_last_hidden_ || dev_row == nullptr || n_embd_ <= 0) return;
    const size_t n = static_cast<size_t>(n_embd_);
    if (last_hidden_.size() != n) last_hidden_.resize(n);
#if defined(STRATA_GPU_METAL)
    if (const void* hv = gpu::host_view(dev_row)) {
        std::memcpy(last_hidden_.data(), hv, n * sizeof(float));
    } else {
        ck(cudaMemcpy(last_hidden_.data(), dev_row, n * sizeof(float), cudaMemcpyDeviceToHost), "last_hidden");
    }
#else
    ck(cudaMemcpy(last_hidden_.data(), dev_row, n * sizeof(float), cudaMemcpyDeviceToHost), "last_hidden");
#endif
    last_hidden_valid_ = true;
}

// The layers copy their state to pinned memory, which the card writes at its own speed, and the CPU's threads copy
// that to dst.  Straight into dst, which is pageable, Qwen3.6's 66 MB took 44 ms with the card idle, three times in
// a 4,833-token prompt (a conversation's checkpoints).
void Engine::save_state(uint8_t* dst) {
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);
    OnCard here(device_, split_);
    discard_solo_tree16_presubmit();
    flush_pending_arch_state();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    prof_scope.attach_stream(cs(st_));
#endif
    heal_draft_gap();
    const size_t raw_bytes = card_raw_state_bytes();
    if (h_state_bytes_ < raw_bytes) {
        hfree(h_state_);
        h_state_ = nullptr;
        h_state_bytes_ = 0;
        h_state_ = (uint8_t*) hmalloc(raw_bytes, "pinned memory");
        h_state_bytes_ = raw_bytes;
    }
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, h_state_);
    save_last(h_state_);
    sync_st("save state");
    if (compact_gdn_state_bf16()) {
        if (!checkpoint_packed()) {
            unpack_saved_state_to(h_state_, dst);
        } else {
            unpack_saved_state(h_state_);
            pack_card_state(h_state_, dst);
        }
    } else {
        pack_card_state(h_state_, dst);
    }
    on_state_saved(dst, card_state_bytes(), pos_);
    if (next_) next_->save_state(dst + card_state_bytes());
}

void Engine::save_raw_state(uint8_t* dst) {
    OnCard here(device_, split_);
    discard_solo_tree16_presubmit();
    flush_pending_arch_state();
    heal_draft_gap();
    const size_t raw_bytes = card_raw_state_bytes();
    if (h_state_bytes_ < raw_bytes) {
        hfree(h_state_);
        h_state_ = nullptr;
        h_state_bytes_ = 0;
        h_state_ = (uint8_t*) hmalloc(raw_bytes, "pinned memory");
        h_state_bytes_ = raw_bytes;
    }
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, h_state_);
    save_last(h_state_);
    sync_st("save state");
    if (compact_gdn_state_bf16()) unpack_saved_state_to(h_state_, dst);
    else state_out(h_state_, dst);
    if (next_) next_->save_raw_state(dst + raw_bytes);
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);
    full_graph_synced_ = false;
    invalidate_last_hidden();
    qsa_solo_decode_live_ = false;
    kv_demote_skipped_ = false;
    load_rows_hi_ = 0;
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    OnCard here(device_, split_);
    discard_solo_tree16_presubmit();
    flush_pending_arch_state();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    prof_scope.attach_stream(cs(st_));
#endif
    sync_st("load state");
    if (!src) {
        if (state_bytes() == 0) {
            // Pure stateless KV (no recurrent, draft, or SWA-ring state on this card or any downstream stage):
            // valid for both forward position restores after load_rows() (pos > pos_) and live rewinds (pos <= pos_).
#if defined(STRATA_POLY_HAS_KV_COW)
            handle_kv_cow_pos_change(pos);
#endif
            load_extra(nullptr, pos);
            pos_ = draft_pos_ = pos;
            ahead_pos_ = -1;
            pos3d_map_.truncate(pos);
            ++pos3d_set_;
            if (next_) next_->load_state(nullptr, pos);
            return;
        }
        if (state_n_ > 0) throw std::logic_error("load_state: live rewind requires empty recurrent/draft state");
        if (pos > pos_) throw std::logic_error("load_state: live rewind position exceeds current pos()");
        if (pos < live_trim_floor())
            throw std::logic_error("load_state: live rewind position is below live_trim_floor()");
#if defined(STRATA_POLY_HAS_KV_COW)
        handle_kv_cow_pos_change(pos);
#endif
        load_extra(nullptr, pos);
        pos_ = draft_pos_ = pos;
        ahead_pos_ = -1;
        pos3d_map_.truncate(pos);
        ++pos3d_set_;
        if (next_) next_->load_state(nullptr, pos);
        return;
    }
    if (compact_gdn_state_bf16()) {
        if (state_n_ > 0) {
            const size_t raw_bytes = card_raw_state_bytes();
            const size_t need_bytes = std::max(raw_bytes, state_dev_n_ * sizeof(float));
            if (h_state_bytes_ < need_bytes) {
                hfree(h_state_);
                h_state_ = nullptr;
                h_state_bytes_ = 0;
                h_state_ = (uint8_t*) hmalloc(need_bytes, "pinned memory");
                h_state_bytes_ = need_bytes;
            }
            if (checkpoint_packed()) {
                const auto run_chunks = [&](int pieces, auto&& fn) {
                    if (workers_) workers_->run(pieces, fn);
                    else
                        for (int i = 0; i < pieces; ++i) fn(i);
                };
                if (opt_.checkpoint_dtype == CheckpointDtype::kQ8_0)
                    unpack_state_q8_0_to_f32(src, h_state_, state_n_, run_chunks);
                else
                    unpack_state_bf16_to_f32(src, h_state_, state_n_, run_chunks);
                pack_load_state(h_state_, h_state_);
            } else {
                pack_load_state(src, h_state_);
            }
            h2d(state_, h_state_, state_dev_n_ * sizeof(float));
            sync_st("load state");
        }
    } else if (checkpoint_packed()) {
        if (state_n_ > 0) {
            const size_t raw_bytes = card_raw_state_bytes();
            if (h_state_bytes_ < raw_bytes) {
                hfree(h_state_);
                h_state_ = nullptr;
                h_state_bytes_ = 0;
                h_state_ = (uint8_t*) hmalloc(raw_bytes, "pinned memory");
                h_state_bytes_ = raw_bytes;
            }
            const auto run_chunks = [&](int pieces, auto&& fn) {
                if (workers_) workers_->run(pieces, fn);
                else
                    for (int i = 0; i < pieces; ++i) fn(i);
            };
            if (opt_.checkpoint_dtype == CheckpointDtype::kQ8_0)
                unpack_state_q8_0_to_f32(src, h_state_, state_n_, run_chunks);
            else
                unpack_state_bf16_to_f32(src, h_state_, state_n_, run_chunks);
            h2d(state_, h_state_, state_n_ * sizeof(float));
            sync_st("load state");
        }
    } else if (state_n_ > 0) {
#if !defined(STRATA_GPU_METAL)
        const size_t bytes = state_n_ * sizeof(float);
        const size_t raw_bytes = card_raw_state_bytes();
        if (h_state_bytes_ < raw_bytes) {
            hfree(h_state_);
            h_state_ = nullptr;
            h_state_bytes_ = 0;
            h_state_ = (uint8_t*) hmalloc(raw_bytes, "pinned memory");
            h_state_bytes_ = raw_bytes;
        }
        copy_parallel(src, h_state_, bytes);
        h2d(state_, h_state_, bytes);
#else
        h2d(state_, src, state_n_ * sizeof(float));
#endif
        sync_st("load state");
    }
#if defined(STRATA_POLY_HAS_KV_COW)
    handle_kv_cow_pos_change(pos);
#endif
    load_extra(src + card_state_data_bytes(), pos);
    on_state_loaded(src, card_state_bytes(), pos);
    pos_ = draft_pos_ = pos;
    ahead_pos_ = -1;
    pos3d_map_.truncate(pos);
    ++pos3d_set_;
    if (next_) next_->load_state(src + card_state_bytes(), pos);
}

bool Engine::save_state_pinned_async(uint8_t* pinned_dst, size_t dst_bytes, void* cuda_event) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (split_ || next_ != nullptr || state_n_ == 0 || extra_bytes() > 0 ||
        compact_gdn_state_bf16() || checkpoint_packed()) {
        return false;
    }
    const size_t raw_bytes = card_raw_state_bytes();
    if (!pinned_dst || !cuda_event || raw_bytes == 0 || dst_bytes < raw_bytes) {
        return false;
    }
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);
    OnCard here(device_, split_);
    discard_solo_tree16_presubmit();
    flush_pending_arch_state();
    prof_scope.attach_stream(cs(st_));
    heal_draft_gap();
    try {
        for (int il = 0; il < (int) layers_.size(); ++il)
            if (runs(il)) save_layer(il, pos_, pinned_dst);
        save_last(pinned_dst);
        ck(cudaEventRecord(static_cast<cudaEvent_t>(cuda_event), cs(st_)), "save state async event");
    } catch (...) {
        (void) cudaStreamSynchronize(cs(st_));
        throw;
    }
    return true;
#else
    (void) pinned_dst;
    (void) dst_bytes;
    (void) cuda_event;
    return false;
#endif
}

bool Engine::load_state_pinned(const uint8_t* pinned_src, size_t src_bytes, int64_t pos) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (split_ || next_ != nullptr || state_n_ == 0 || extra_bytes() > 0 ||
        compact_gdn_state_bf16() || checkpoint_packed()) {
        return false;
    }
    const size_t raw_bytes = card_raw_state_bytes();
    if (!pinned_src || raw_bytes == 0 || src_bytes < raw_bytes) {
        return false;
    }
    if (pos < 0 || pos > opt_.max_context) {
        throw std::logic_error("load_state_pinned: the position is outside the context");
    }
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);
    full_graph_synced_ = false;
    invalidate_last_hidden();
    qsa_solo_decode_live_ = false;
    kv_demote_skipped_ = false;
    load_rows_hi_ = 0;
    OnCard here(device_, split_);
    discard_solo_tree16_presubmit();
    flush_pending_arch_state();
    prof_scope.attach_stream(cs(st_));
    sync_st("load state");
    h2d(state_, pinned_src, state_n_ * sizeof(float));
    sync_st("load state");
#if defined(STRATA_POLY_HAS_KV_COW)
    handle_kv_cow_pos_change(pos);
#endif
    load_extra(nullptr, pos);
    on_state_loaded(pinned_src, card_state_bytes(), pos);
    pos_ = draft_pos_ = pos;
    ahead_pos_ = -1;
    pos3d_map_.truncate(pos);
    ++pos3d_set_;
    return true;
#else
    (void) pinned_src;
    (void) src_bytes;
    (void) pos;
    return false;
#endif
}

bool Engine::duplex_snap_save_fast(int slot_idx, size_t bytes) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (slot_idx < 0 || slot_idx >= 16) return false;
    if (split_ || next_ != nullptr || state_n_ == 0 || extra_bytes() > 0 ||
        compact_gdn_state_bf16() || checkpoint_packed()) {
        return false;
    }
    const size_t raw_bytes = card_raw_state_bytes();
    if (raw_bytes == 0 || bytes < raw_bytes) return false;
    const size_t need_bytes = std::max(bytes, raw_bytes);

    OnCard here(device_, split_);
    if (duplex_fast_snaps_.size() <= static_cast<size_t>(slot_idx)) {
        duplex_fast_snaps_.resize(static_cast<size_t>(slot_idx) + 1u);
    }
    DuplexFastSnapSlot& slot = duplex_fast_snaps_[static_cast<size_t>(slot_idx)];

    if (slot.has_pending_event && slot.ev) {
        ck(cudaEventSynchronize(static_cast<cudaEvent_t>(slot.ev)), "duplex snap sync");
        slot.has_pending_event = false;
    }
    if (!slot.ev) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
            (void) cudaGetLastError();
            slot.valid = false;
            return false;
        }
        slot.ev = static_cast<void*>(ev);
    }
    if (slot.bytes < need_bytes || !slot.ptr) {
        if (slot.ptr) {
            (void) cudaFreeHost(slot.ptr);
            slot.ptr = nullptr;
            slot.bytes = 0;
        }
        void* p = nullptr;
        if (cudaHostAlloc(&p, need_bytes, cudaHostAllocDefault) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            slot.valid = false;
            return false;
        }
        slot.ptr = static_cast<uint8_t*>(p);
        slot.bytes = need_bytes;
    }
    slot.valid = false;
    if (!save_state_pinned_async(slot.ptr, slot.bytes, slot.ev)) {
        return false;
    }
    slot.has_pending_event = true;
    slot.valid = true;
    return true;
#else
    (void) slot_idx;
    (void) bytes;
    return false;
#endif
}

bool Engine::duplex_snap_load_fast(int slot_idx, int64_t pos) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= duplex_fast_snaps_.size()) return false;
    DuplexFastSnapSlot& slot = duplex_fast_snaps_[static_cast<size_t>(slot_idx)];
    if (!slot.ptr || !slot.valid) return false;
    OnCard here(device_, split_);
    if (slot.has_pending_event && slot.ev) {
        ck(cudaEventSynchronize(static_cast<cudaEvent_t>(slot.ev)), "duplex snap load sync");
        slot.has_pending_event = false;
    }
    return load_state_pinned(slot.ptr, slot.bytes, pos);
#else
    (void) slot_idx;
    (void) pos;
    return false;
#endif
}

void Engine::duplex_snap_release_all() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (duplex_fast_snaps_.empty()) return;
    OnCard here(device_, split_);
    for (DuplexFastSnapSlot& slot : duplex_fast_snaps_) {
        if (slot.ev) {
            if (slot.has_pending_event) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(slot.ev));
                slot.has_pending_event = false;
            }
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(slot.ev));
            slot.ev = nullptr;
        }
        if (slot.ptr) {
            (void) cudaFreeHost(slot.ptr);
            slot.ptr = nullptr;
        }
        slot.bytes = 0;
        slot.valid = false;
    }
    duplex_fast_snaps_.clear();
#else
    duplex_fast_snaps_.clear();
#endif
}

void Engine::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    OnCard here(device_, split_);
    save_card_rows(first, n, dst);
    if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes());
}

void Engine::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    discard_solo_tree16_presubmit();
    full_graph_synced_ = false;
    kv_demote_skipped_ = false;
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    struct LoadRowsHiGuard {
        int64_t& hi;
        int64_t prev;
        LoadRowsHiGuard(int64_t& slot, int64_t next_hi) noexcept : hi(slot), prev(slot) { hi = next_hi; }
        ~LoadRowsHiGuard() noexcept { hi = prev; }
        LoadRowsHiGuard(const LoadRowsHiGuard&) = delete;
        LoadRowsHiGuard& operator=(const LoadRowsHiGuard&) = delete;
    } load_rows_hi_guard(load_rows_hi_, std::max<int64_t>(0, first));
    OnCard here(device_, split_);
    load_card_rows(src, from, count, first, n);
    if (next_) next_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);
}

void Engine::begin_load_rows() {
    OnCard here(device_, split_);
    begin_card_load_rows();
    if (next_) next_->begin_load_rows();
}

void Engine::end_load_rows(bool commit_hot_ring) {
    OnCard here(device_, split_);
    end_card_load_rows(commit_hot_ring);
    if (next_) next_->end_load_rows(commit_hot_ring);
}

bool Engine::compact_kv(int64_t keep_prefix, int64_t drop_end, std::string* err) {
    (void) keep_prefix;
    (void) drop_end;
    if (err) *err = "compact_kv unsupported on this model";
    return false;
}

bool Engine::parse_cuda_opt_in_bool_env(const char* raw) noexcept {
    if (!raw) return false;
    const auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_ws(*raw)) ++raw;
    if (!*raw) return false;
    const char* tok = raw;
    size_t len = 0;
    while (raw[len] && !is_ws(raw[len])) ++len;
    const char* end = raw + len;
    while (*end && is_ws(*end)) ++end;
    if (*end != '\0') return false;
    const auto eq_ci = [&](const char* lit, size_t lit_len) noexcept {
        if (len != lit_len) return false;
        for (size_t i = 0; i < lit_len; ++i) {
            if (std::tolower(static_cast<unsigned char>(tok[i])) != lit[i]) return false;
        }
        return true;
    };
    return eq_ci("1", 1) || eq_ci("true", 4) || eq_ci("on", 2) || eq_ci("yes", 3);
}

bool Engine::cuda_pinned_park_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_PINNED_PARK")) {
        return parse_cuda_opt_in_bool_env(v);
    }
#if !defined(STRATA_HIP_GFX906)
    return cuda_detail::active_cuda_tier_defaults().cuda_pinned_park;
#else
    return false;
#endif
#else
    return false;
#endif
}

int64_t Engine::parse_cuda_pinned_park_mib_env(const char* raw) noexcept {
    if (!raw) return 0;
    const auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_ws(*raw)) ++raw;
    if (!*raw || *raw < '0' || *raw > '9') return 0;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    if (end == raw || errno == ERANGE || val <= 0) return 0;
    while (*end && is_ws(*end)) ++end;
    if (*end != '\0') return 0;
    return std::min<int64_t>(static_cast<int64_t>(val), 131072);
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
struct Engine::PinnedParkPool {
    struct Interval {
        size_t off = 0;
        size_t len = 0;
    };
    static constexpr size_t kAlign = 4096u;

    std::mutex mu;
    uint8_t* arena_ptr_ = nullptr;
    size_t arena_bytes_ = 0;
    std::vector<Interval> free_intervals_;   // sorted by off, disjoint, always coalesced
    size_t live_bytes_ = 0;
    size_t live_count_ = 0;
    std::atomic<int64_t> default_budget_mib{0};

    ~PinnedParkPool() noexcept {
        uint8_t* p = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            p = arena_ptr_;
            arena_ptr_ = nullptr;
            arena_bytes_ = 0;
            free_intervals_.clear();
        }
        if (p) {
            if (cudaFreeHost(p) != cudaSuccess) (void) cudaGetLastError();
        }
    }

    size_t budget_bytes() const noexcept {
        const char* raw = strata::poly::env::env_str("STRATA_POLY_CUDA_PINNED_PARK_MIB");
        int64_t cap_mib = 0;
        const auto is_ws = [](char c) noexcept {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        const auto use_default = [&]() noexcept -> int64_t {
            const int64_t def = default_budget_mib.load(std::memory_order_relaxed);
#if !defined(STRATA_HIP_GFX906)
            static constexpr const char* kParkEnv = "STRATA_POLY_CUDA_PINNED_PARK";
            return cuda_detail::resolve_cuda_pinned_park_default_mib(
                def, strata::poly::env::env_str(kParkEnv), cuda_detail::active_cuda_tier_defaults().cuda_pinned_park_mib);
#else
            return def > 0 ? std::min<int64_t>(def, 4096) : 0;
#endif
        };
        if (!raw) {
            cap_mib = use_default();
        } else {
            const char* p = raw;
            while (*p && is_ws(*p)) ++p;
            if (!*p) {
                cap_mib = use_default();
            } else {
                const int64_t parsed = Engine::parse_cuda_pinned_park_mib_env(raw);
                if (parsed > 0) {
                    cap_mib = parsed;
                } else {
                    // Explicit "0" uses the engine default budget; invalid/negative values fail closed (0).
                    const char* q = p;
                    while (*q == '0') ++q;
                    const bool has_zero = (q > p);
                    while (*q && is_ws(*q)) ++q;
                    cap_mib = (has_zero && *q == '\0') ? use_default() : 0;
                }
            }
        }
        if (cap_mib <= 0) return 0;
        const size_t cap_u = static_cast<size_t>(cap_mib);
        return (cap_u <= (SIZE_MAX >> 20)) ? (cap_u << 20) : SIZE_MAX;
    }

    // Pre-allocate or resize the contiguous pinned arena outside the hot path (startup / budget update only).
    // Never mutates or frees an arena that still has live allocations.
    void ensure_arena(size_t cap_bytes, size_t min_free_bytes) noexcept {
        cap_bytes &= ~(kAlign - 1u);
        uint8_t* old_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (cap_bytes == 0) {
                if (arena_ptr_ && live_bytes_ == 0) {
                    old_ptr = arena_ptr_;
                    arena_ptr_ = nullptr;
                    arena_bytes_ = 0;
                    free_intervals_.clear();
                }
            } else if (arena_ptr_ && arena_bytes_ == cap_bytes) {
                return;
            } else if (arena_ptr_ && live_bytes_ > 0) {
                return;
            } else if (arena_ptr_) {
                old_ptr = arena_ptr_;
                arena_ptr_ = nullptr;
                arena_bytes_ = 0;
                free_intervals_.clear();
            }
        }
        if (old_ptr) {
            if (cudaFreeHost(old_ptr) != cudaSuccess) (void) cudaGetLastError();
        }
        if (cap_bytes == 0) return;
        const size_t avail = ram_available();
        if (avail <= min_free_bytes || (avail - min_free_bytes) < cap_bytes) return;
        void* p = nullptr;
        if (cudaHostAlloc(&p, cap_bytes, cudaHostAllocDefault) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return;
        }
        bool free_dup = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (arena_ptr_ != nullptr) {
                free_dup = true;
            } else {
                try {
                    free_intervals_.clear();
                    free_intervals_.reserve(64);
                    free_intervals_.push_back({0u, cap_bytes});
                    arena_ptr_ = static_cast<uint8_t*>(p);
                    arena_bytes_ = cap_bytes;
                    live_bytes_ = 0;
                    live_count_ = 0;
                } catch (...) {
                    free_intervals_.clear();
                    free_dup = true;
                }
            }
        }
        if (free_dup) {
            if (cudaFreeHost(p) != cudaSuccess) (void) cudaGetLastError();
        }
    }

    // Hot-path allocation: zero cudaHostAlloc/cudaFreeHost calls. Best-fit 4 KiB-aligned slice from arena_.
    uint8_t* alloc(size_t need, size_t& alloc_bytes_out) noexcept {
        alloc_bytes_out = 0;
        if (need == 0 || need > SIZE_MAX - (kAlign - 1u)) return nullptr;
        const size_t want = (need + (kAlign - 1u)) & ~(kAlign - 1u);
        const size_t cap = budget_bytes();
        if (cap == 0 || want > cap) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (!arena_ptr_ || arena_bytes_ == 0) return nullptr;
        const size_t eff_cap = std::min(cap, arena_bytes_);
        if (want > eff_cap || live_bytes_ > eff_cap - want) return nullptr;
        size_t best_idx = free_intervals_.size();
        for (size_t i = 0; i < free_intervals_.size(); ++i) {
            const size_t len = free_intervals_[i].len;
            if (len >= want && (best_idx == free_intervals_.size() || len < free_intervals_[best_idx].len)) {
                best_idx = i;
            }
        }
        if (best_idx >= free_intervals_.size()) return nullptr;
        // Reserve capacity before handing out this interval so release() can always reinsert without throwing
        // (L live blocks + F free intervals can produce at most L + F + 1 disjoint intervals after this alloc).
        try {
            if (free_intervals_.size() > SIZE_MAX - 2u || live_count_ > SIZE_MAX - free_intervals_.size() - 2u)
                return nullptr;
            const size_t need_cap = live_count_ + free_intervals_.size() + 2u;
            if (free_intervals_.capacity() < need_cap) free_intervals_.reserve(need_cap);
        } catch (...) {
            return nullptr;
        }
        Interval& iv = free_intervals_[best_idx];
        const size_t off = iv.off;
        if (iv.len == want) {
            free_intervals_.erase(free_intervals_.begin() + static_cast<std::ptrdiff_t>(best_idx));
        } else {
            iv.off += want;
            iv.len -= want;
        }
        live_bytes_ += want;
        ++live_count_;
        alloc_bytes_out = want;
        return arena_ptr_ + off;
    }

    // Hot-path release: zero cudaFreeHost calls, immediate left/right interval coalescing, allocation-free.
    void release(uint8_t* ptr, size_t bytes) noexcept {
        if (!ptr || bytes == 0) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!arena_ptr_ || ptr < arena_ptr_) return;
        const size_t off = static_cast<size_t>(ptr - arena_ptr_);
        if (off > arena_bytes_ || bytes > arena_bytes_ - off) return;
        if (live_bytes_ >= bytes) live_bytes_ -= bytes;
        else live_bytes_ = 0;
        if (live_count_ > 0) --live_count_;

        size_t pos = 0;
        while (pos < free_intervals_.size() && free_intervals_[pos].off < off) ++pos;

        const bool merge_left =
            (pos > 0) && (free_intervals_[pos - 1].off + free_intervals_[pos - 1].len == off);
        const bool merge_right =
            (pos < free_intervals_.size()) && (off + bytes == free_intervals_[pos].off);

        if (merge_left && merge_right) {
            free_intervals_[pos - 1].len += bytes + free_intervals_[pos].len;
            free_intervals_.erase(free_intervals_.begin() + static_cast<std::ptrdiff_t>(pos));
        } else if (merge_left) {
            free_intervals_[pos - 1].len += bytes;
        } else if (merge_right) {
            free_intervals_[pos].off = off;
            free_intervals_[pos].len += bytes;
        } else {
            // Guaranteed not to reallocate by alloc()'s pre-reservation invariant.
            free_intervals_.insert(free_intervals_.begin() + static_cast<std::ptrdiff_t>(pos), {off, bytes});
        }
    }
};
#endif

void Engine::set_pinned_park_budget_mib(int64_t park_mib) noexcept {
    const int64_t clamped = park_mib > 0 ? park_mib : 0;
    pinned_park_budget_mib_.store(clamped, std::memory_order_relaxed);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool eligible = !next_ && cuda_pinned_park_enabled() && supports_pinned_park();
    std::shared_ptr<PinnedParkPool> pool;
    {
        std::lock_guard<std::mutex> lk(pinned_park_pool_mu_);
        if (pinned_park_pool_) {
            pinned_park_pool_->default_budget_mib.store(clamped, std::memory_order_relaxed);
            pool = pinned_park_pool_;
        } else if (eligible) {
            try {
                pinned_park_pool_ = std::make_shared<PinnedParkPool>();
                pinned_park_pool_->default_budget_mib.store(clamped, std::memory_order_relaxed);
                pool = pinned_park_pool_;
            } catch (...) {
                pinned_park_pool_.reset();
            }
        }
    }
    if (!next_ && pool) {
        OnCard here(device_, split_);
        pool->ensure_arena(eligible ? pool->budget_bytes() : 0u, host_min_free_bytes_);
    }
#if !defined(STRATA_HIP_GFX906)
    const bool cow_ring_on = cuda_detail::resolve_cuda_cow_pinned_ring_enabled(
        strata::poly::env::env_str("STRATA_POLY_CUDA_COW_PINNED_RING"),
        cuda_detail::active_cuda_tier_defaults().cuda_cow_pinned_ring);
#else
    const bool cow_ring_on = false;
#endif
    if (!next_ && clamped > 0 && cow_ring_on && supports_kv_cow_prefix()) {
        const size_t ring_bytes = pinned_row_ring_bytes();
        if (ring_bytes > 0) {
            OnCard here(device_, split_);
            (void) ensure_row_ring(ring_bytes);
        }
    }
#endif
}

Engine::PinnedParkAlloc Engine::alloc_cuda_pinned_park_buffer(size_t bytes) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (next_ || bytes == 0 || !cuda_pinned_park_enabled() || !supports_pinned_park()) return {};
    std::shared_ptr<PinnedParkPool> pool;
    {
        std::lock_guard<std::mutex> lk(pinned_park_pool_mu_);
        pool = pinned_park_pool_;
    }
    if (!pool) return {};
    size_t alloc_bytes = 0;
    uint8_t* ptr = pool->alloc(bytes, alloc_bytes);
    if (!ptr) return {};
    PinnedParkAlloc out;
    out.ptr = ptr;
    out.bytes = bytes;
    try {
        out.deleter = [pool, alloc_bytes](uint8_t* p, size_t) noexcept {
            pool->release(p, alloc_bytes);
        };
    } catch (...) {
        pool->release(ptr, alloc_bytes);
        return {};
    }
    return out;
#else
    (void) bytes;
    return {};
#endif
}

size_t Engine::parse_pinned_row_ring_env(const char* raw) noexcept {
    if (!raw) return 0;
    const auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (*raw && is_ws(*raw)) ++raw;
    if (!*raw || *raw < '0' || *raw > '9') return 0;
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    if (end == raw || errno == ERANGE) return 0;
    while (*end && is_ws(*end)) ++end;
    if (*end != '\0') return 0;
    if (val == 1) return size_t(64) << 20;
    if (val >= 16) return static_cast<size_t>(std::clamp<long long>(val, 16, 64)) << 20;
    return 0;
}

size_t Engine::pinned_row_ring_bytes() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (const char* raw = strata::poly::env::env_nonempty_str("STRATA_POLY_PINNED_ROW_RING")) return parse_pinned_row_ring_env(raw);
    const int mib = cuda_detail::active_cuda_tier_defaults().pinned_row_ring_mib;
    if (mib >= 16) return static_cast<size_t>(std::clamp(mib, 16, 64)) << 20;
    if (mib == 1) return size_t(64) << 20;
    return 0;
#else
    return 0;
#endif
}

void Engine::free_row_ring() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    for (int i = 0; i < 2; ++i) {
        if (row_ring_[i]) {
            if (cudaFreeHost(row_ring_[i]) != cudaSuccess) (void) cudaGetLastError();
            row_ring_[i] = nullptr;
        }
    }
    row_ring_bytes_ = 0;
#endif
}

bool Engine::ensure_row_ring(size_t want_bytes) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (want_bytes == 0 || want_bytes > (SIZE_MAX / 4u) || row_ring_failed_) return false;
    if (row_ring_[0] && row_ring_[1] && row_ring_bytes_ >= want_bytes) return true;
    const size_t avail = ram_available();
    const size_t existing = (row_ring_[0] ? row_ring_bytes_ : 0u) + (row_ring_[1] ? row_ring_bytes_ : 0u);
    const size_t eff_avail = (avail <= SIZE_MAX - existing) ? (avail + existing) : SIZE_MAX;
    if (eff_avail <= host_min_free_bytes_ || (eff_avail - host_min_free_bytes_) < 4u * want_bytes) return false;
    free_row_ring();
    void* p0 = nullptr;
    void* p1 = nullptr;
    if (cudaHostAlloc(&p0, want_bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        row_ring_failed_ = true;
        return false;
    }
    if (cudaHostAlloc(&p1, want_bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaFreeHost(p0) != cudaSuccess) (void) cudaGetLastError();
        row_ring_failed_ = true;
        return false;
    }
    row_ring_[0] = p0;
    row_ring_[1] = p1;
    row_ring_bytes_ = want_bytes;
    return true;
#else
    (void) want_bytes;
    return false;
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
namespace {

struct RowRingOp {
    void* dev = nullptr;
    size_t host_off = 0;
    size_t stage_off = 0;
    size_t bytes = 0;
};

struct RowRingChunk {
    size_t op_begin = 0;
    size_t op_end = 0;
};

struct RowRingEventGuard {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool need_sync_on_exit = false;
    ~RowRingEventGuard() noexcept {
        if (need_sync_on_exit && stream) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) (void) cudaGetLastError();
        }
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) {
                if (cudaEventDestroy(ev[i]) != cudaSuccess) (void) cudaGetLastError();
                ev[i] = nullptr;
            }
        }
    }
};

template <typename SpanVec>
bool validate_row_ring_spans(const SpanVec& spans, size_t total_bytes, size_t& copy_bytes_out) noexcept {
    size_t copy_bytes = 0;
    for (const auto& sp : spans) {
        if (sp.bytes == 0) continue;
        if (!sp.dev || sp.host_off > total_bytes || sp.bytes > total_bytes - sp.host_off) return false;
        if (sp.bytes > SIZE_MAX - copy_bytes) return false;
        copy_bytes += sp.bytes;
    }
    copy_bytes_out = copy_bytes;
    return true;
}

template <typename SpanVec>
void pack_row_ring_chunks(const SpanVec& spans, size_t stage_bytes,
                          std::vector<RowRingOp>& ops, std::vector<RowRingChunk>& chunks) {
    ops.clear();
    chunks.clear();
    ops.reserve(spans.size() + 8);
    size_t cur_off = 0;
    size_t chunk_begin = 0;
    for (const auto& sp : spans) {
        if (sp.bytes == 0) continue;
        size_t rem = sp.bytes;
        size_t delta = 0;
        while (rem > 0) {
            if (cur_off == stage_bytes) {
                chunks.push_back({chunk_begin, ops.size()});
                chunk_begin = ops.size();
                cur_off = 0;
            }
            const size_t take = std::min(rem, stage_bytes - cur_off);
            ops.push_back({
                static_cast<uint8_t*>(sp.dev) + delta,
                sp.host_off + delta,
                cur_off,
                take,
            });
            cur_off += take;
            delta += take;
            rem -= take;
        }
    }
    if (ops.size() > chunk_begin) {
        chunks.push_back({chunk_begin, ops.size()});
    }
}

template <typename Fn>
void for_each_coalesced_run(const std::vector<RowRingOp>& ops, const RowRingChunk& ch, Fn&& fn) {
    size_t i = ch.op_begin;
    while (i < ch.op_end) {
        const size_t base_stage = ops[i].stage_off;
        const size_t base_host = ops[i].host_off;
        size_t run = ops[i].bytes;
        ++i;
        while (i < ch.op_end &&
               ops[i].stage_off == base_stage + run &&
               ops[i].host_off == base_host + run) {
            run += ops[i].bytes;
            ++i;
        }
        fn(base_stage, base_host, run);
    }
}

}  // namespace
#endif

bool Engine::save_spans_pinned(const std::vector<RowCopySpan>& spans, uint8_t* dst, size_t total_bytes,
                               size_t stage_override) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const size_t eff_override = stage_override > 0 ? stage_override : row_ring_stage_override_;
    const size_t cfg_bytes = pinned_row_ring_bytes();
    if (cfg_bytes == 0 && stage_override == 0) return false;
    const size_t stage_bytes = eff_override > 0 ? eff_override : cfg_bytes;
    if (stage_bytes == 0) return false;

    size_t copy_bytes = 0;
    if (!validate_row_ring_spans(spans, total_bytes, copy_bytes)) return false;
    if (!st_ || !dst) return false;
    if (copy_bytes == 0) return true;
    if (eff_override == 0 && copy_bytes < (size_t(4) << 20)) return false;

    OnCard here(device_, split_);
    if (!ensure_row_ring(stage_bytes)) return false;

    std::vector<RowRingOp> ops;
    std::vector<RowRingChunk> chunks;
    pack_row_ring_chunks(spans, stage_bytes, ops, chunks);
    if (chunks.empty()) return true;

    RowRingEventGuard guard;
    guard.stream = cs(st_);
    ck(cudaEventCreateWithFlags(&guard.ev[0], cudaEventDisableTiming), "save_spans_pinned event");
    ck(cudaEventCreateWithFlags(&guard.ev[1], cudaEventDisableTiming), "save_spans_pinned event");

    const auto issue_chunk = [&](size_t ci) {
        const int b = (int) (ci & 1);
        uint8_t* ring = static_cast<uint8_t*>(row_ring_[b]);
        const RowRingChunk& ch = chunks[ci];
        for (size_t i = ch.op_begin; i < ch.op_end; ++i) {
            const RowRingOp& op = ops[i];
            ck(cudaMemcpyAsync(ring + op.stage_off, op.dev, op.bytes, cudaMemcpyDeviceToHost, cs(st_)),
               "save_spans_pinned d2h");
        }
        ck(cudaEventRecord(guard.ev[b], cs(st_)), "save_spans_pinned record");
    };

    guard.need_sync_on_exit = true;
    issue_chunk(0);
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const int b = (int) (ci & 1);
        if (ci + 1 < chunks.size()) issue_chunk(ci + 1);
        ck(cudaEventSynchronize(guard.ev[b]), "save_spans_pinned wait");
        const uint8_t* ring = static_cast<const uint8_t*>(row_ring_[b]);
        for_each_coalesced_run(ops, chunks[ci], [&](size_t base_stage, size_t base_host, size_t run) {
            copy_parallel(ring + base_stage, dst + base_host, run);
        });
    }
    guard.need_sync_on_exit = false;
    return true;
#else
    (void) spans;
    (void) dst;
    (void) total_bytes;
    (void) stage_override;
    return false;
#endif
}

bool Engine::load_spans_pinned(const std::vector<RowCopySpan>& spans, const uint8_t* src, size_t total_bytes,
                               size_t stage_override) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const size_t eff_override = stage_override > 0 ? stage_override : row_ring_stage_override_;
    const size_t cfg_bytes = pinned_row_ring_bytes();
    if (cfg_bytes == 0 && stage_override == 0) return false;
    const size_t stage_bytes = eff_override > 0 ? eff_override : cfg_bytes;
    if (stage_bytes == 0) return false;

    size_t copy_bytes = 0;
    if (!validate_row_ring_spans(spans, total_bytes, copy_bytes)) return false;
    if (!st_ || !src) return false;
    if (copy_bytes == 0) return true;
    if (eff_override == 0 && copy_bytes < (size_t(4) << 20)) return false;

    OnCard here(device_, split_);
    if (!ensure_row_ring(stage_bytes)) return false;

    std::vector<RowRingOp> ops;
    std::vector<RowRingChunk> chunks;
    pack_row_ring_chunks(spans, stage_bytes, ops, chunks);
    if (chunks.empty()) return true;

    RowRingEventGuard guard;
    guard.stream = cs(st_);
    ck(cudaEventCreateWithFlags(&guard.ev[0], cudaEventDisableTiming), "load_spans_pinned event");
    ck(cudaEventCreateWithFlags(&guard.ev[1], cudaEventDisableTiming), "load_spans_pinned event");

    bool inflight[2] = {false, false};
    guard.need_sync_on_exit = true;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const int b = (int) (ci & 1);
        if (inflight[b]) {
            ck(cudaEventSynchronize(guard.ev[b]), "load_spans_pinned reuse");
            inflight[b] = false;
        }
        uint8_t* ring = static_cast<uint8_t*>(row_ring_[b]);
        for_each_coalesced_run(ops, chunks[ci], [&](size_t base_stage, size_t base_host, size_t run) {
            copy_parallel(src + base_host, ring + base_stage, run);
        });
        const RowRingChunk& ch = chunks[ci];
        for (size_t i = ch.op_begin; i < ch.op_end; ++i) {
            const RowRingOp& op = ops[i];
            ck(cudaMemcpyAsync(op.dev, ring + op.stage_off, op.bytes, cudaMemcpyHostToDevice, cs(st_)),
               "load_spans_pinned h2d");
        }
        ck(cudaEventRecord(guard.ev[b], cs(st_)), "load_spans_pinned record");
        inflight[b] = true;
    }
    sync_st("load_spans_pinned");
    guard.need_sync_on_exit = false;
    return true;
#else
    (void) spans;
    (void) src;
    (void) total_bytes;
    (void) stage_override;
    return false;
#endif
}

bool Engine::save_q8_interleaved_pinned(const void* base_codes, const void* base_scales,
                                        size_t kv_rs, size_t crow, size_t srow,
                                        const std::vector<InterleavedQ8Layer>& layers,
                                        int64_t first, int64_t n, uint8_t* dst,
                                        size_t stage_override,
                                        int64_t total_n,
                                        int64_t dst_row_offset) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const size_t eff_override = stage_override > 0 ? stage_override : row_ring_stage_override_;
    const size_t cfg_bytes = pinned_row_ring_bytes();
    if (cfg_bytes == 0 && stage_override == 0) return false;
    const size_t stage_bytes = eff_override > 0 ? eff_override : cfg_bytes;
    if (stage_bytes == 0 || !st_ || !dst || !base_codes || !base_scales) return false;
    if (first < 0 || n <= 0 || total_n < 0 || dst_row_offset < 0 ||
        layers.empty() || crow == 0 || srow == 0 || kv_rs == 0 || (kv_rs % 32u) != 0)
        return false;
    if (n > INT64_MAX - first) return false;
    const int64_t eff_total_n = (total_n > 0) ? total_n : n;
    if (dst_row_offset > eff_total_n || n > eff_total_n - dst_row_offset) return false;

    const size_t ps = (kv_rs / 32u) * sizeof(uint16_t);
    if (ps == 0 || ps > SIZE_MAX - kv_rs) return false;
    const size_t row_packed = kv_rs + ps;
    const size_t tot_u = static_cast<size_t>(eff_total_n);
    const size_t dst_off_u = static_cast<size_t>(dst_row_offset);
    if (tot_u > SIZE_MAX / row_packed) return false;
    const size_t total_copy_bytes = tot_u * row_packed;
    if (eff_override == 0 && total_copy_bytes < (size_t(4) << 20)) return false;

    const size_t src_end_u = static_cast<size_t>(first + n);
    if (src_end_u > SIZE_MAX / kv_rs || src_end_u > SIZE_MAX / ps) return false;

    if (crow > SIZE_MAX - srow) return false;
    const size_t plane_pair = crow + srow;
    if (plane_pair > SIZE_MAX / 2u || tot_u > SIZE_MAX / (2u * plane_pair)) return false;
    const size_t layer_stride = tot_u * (2u * plane_pair);
    if (layers.size() > SIZE_MAX / layer_stride) return false;

    for (const InterleavedQ8Layer& L : layers) {
        if (L.k_code_off > kv_rs || crow > kv_rs - L.k_code_off ||
            L.v_code_off > kv_rs || crow > kv_rs - L.v_code_off ||
            L.k_scale_off > ps || srow > ps - L.k_scale_off ||
            L.v_scale_off > ps || srow > ps - L.v_scale_off) {
            return false;
        }
    }

    const size_t ring_need = std::max(stage_bytes, row_packed);
    OnCard here(device_, split_);
    if (!ensure_row_ring(ring_need)) return false;

    const int64_t chunk_rows = std::max<int64_t>(1, static_cast<int64_t>(stage_bytes / row_packed));
    const size_t n_chunks = static_cast<size_t>((n + chunk_rows - 1) / chunk_rows);

    RowRingEventGuard guard;
    guard.stream = cs(st_);
    ck(cudaEventCreateWithFlags(&guard.ev[0], cudaEventDisableTiming), "save_q8_interleaved_pinned event");
    ck(cudaEventCreateWithFlags(&guard.ev[1], cudaEventDisableTiming), "save_q8_interleaved_pinned event");

    const uint8_t* dev_codes = static_cast<const uint8_t*>(base_codes);
    const uint8_t* dev_scales = static_cast<const uint8_t*>(base_scales);
    const auto issue_chunk = [&](size_t ci) {
        const int b = static_cast<int>(ci & 1u);
        const int64_t r0 = static_cast<int64_t>(ci) * chunk_rows;
        const int64_t m = std::min<int64_t>(chunk_rows, n - r0);
        const size_t c_bytes = static_cast<size_t>(m) * kv_rs;
        const size_t s_bytes = static_cast<size_t>(m) * ps;
        uint8_t* ring = static_cast<uint8_t*>(row_ring_[b]);
        ck(cudaMemcpyAsync(ring, dev_codes + static_cast<size_t>(first + r0) * kv_rs, c_bytes,
                           cudaMemcpyDeviceToHost, cs(st_)),
           "save_q8_interleaved_pinned codes");
        ck(cudaMemcpyAsync(ring + c_bytes, dev_scales + static_cast<size_t>(first + r0) * ps, s_bytes,
                           cudaMemcpyDeviceToHost, cs(st_)),
           "save_q8_interleaved_pinned scales");
        ck(cudaEventRecord(guard.ev[b], cs(st_)), "save_q8_interleaved_pinned record");
    };

    const size_t ks_rel = tot_u * crow;
    const size_t vc_rel = tot_u * plane_pair;
    const size_t vs_rel = tot_u * (plane_pair + crow);
    const int n_threads = std::max(1, threads());

    guard.need_sync_on_exit = true;
    issue_chunk(0);
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const int b = static_cast<int>(ci & 1u);
        if (ci + 1 < n_chunks) issue_chunk(ci + 1);
        ck(cudaEventSynchronize(guard.ev[b]), "save_q8_interleaved_pinned wait");

        const int64_t r0 = static_cast<int64_t>(ci) * chunk_rows;
        const int64_t m = std::min<int64_t>(chunk_rows, n - r0);
        const uint8_t* ring_c = static_cast<const uint8_t*>(row_ring_[b]);
        const uint8_t* ring_s = ring_c + static_cast<size_t>(m) * kv_rs;
        const int n_slices = static_cast<int>(std::min<int64_t>(m, n_threads));
        const auto scatter = [&](int t) {
            const int64_t rl = (m * t) / n_slices;
            const int64_t rh = (m * (t + 1)) / n_slices;
            constexpr int64_t kTile = 64;
            for (int64_t rt = rl; rt < rh; rt += kTile) {
                const int64_t re = std::min<int64_t>(rt + kTile, rh);
                const size_t dst_r = dst_off_u + static_cast<size_t>(r0 + rt);
                for (size_t li = 0; li < layers.size(); ++li) {
                    const InterleavedQ8Layer& L = layers[li];
                    uint8_t* lb = dst + li * layer_stride;
                    uint8_t* d_kc = lb + dst_r * crow;
                    uint8_t* d_ks = lb + ks_rel + dst_r * srow;
                    uint8_t* d_vc = lb + vc_rel + dst_r * crow;
                    uint8_t* d_vs = lb + vs_rel + dst_r * srow;
                    for (int64_t r = rt; r < re; ++r) {
                        const uint8_t* rc = ring_c + static_cast<size_t>(r) * kv_rs;
                        const uint8_t* rs = ring_s + static_cast<size_t>(r) * ps;
                        std::memcpy(d_kc, rc + L.k_code_off, crow);
                        d_kc += crow;
                        std::memcpy(d_ks, rs + L.k_scale_off, srow);
                        d_ks += srow;
                        std::memcpy(d_vc, rc + L.v_code_off, crow);
                        d_vc += crow;
                        std::memcpy(d_vs, rs + L.v_scale_off, srow);
                        d_vs += srow;
                    }
                }
            }
        };
        if (workers_ && n_slices > 1) workers_->run(n_slices, scatter);
        else scatter(0);
    }
    guard.need_sync_on_exit = false;
    return true;
#else
    (void) base_codes;
    (void) base_scales;
    (void) kv_rs;
    (void) crow;
    (void) srow;
    (void) layers;
    (void) first;
    (void) n;
    (void) dst;
    (void) stage_override;
    (void) total_n;
    (void) dst_row_offset;
    return false;
#endif
}

bool Engine::load_q8_interleaved_pinned(void* base_codes, void* base_scales,
                                        size_t kv_rs, size_t crow, size_t srow,
                                        const std::vector<InterleavedQ8Layer>& layers,
                                        const uint8_t* src, int64_t from, int64_t count,
                                        int64_t first, int64_t n,
                                        size_t stage_override,
                                        int64_t dev_row_base) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const size_t eff_override = stage_override > 0 ? stage_override : row_ring_stage_override_;
    const size_t cfg_bytes = pinned_row_ring_bytes();
    if (cfg_bytes == 0 && stage_override == 0) return false;
    const size_t stage_bytes = eff_override > 0 ? eff_override : cfg_bytes;
    if (stage_bytes == 0 || !st_ || !src || !base_codes || !base_scales) return false;
    if (from < 0 || first < from || n <= 0 || count < n || dev_row_base < -1 ||
        count > INT64_MAX - from || n > INT64_MAX - first || first + n > from + count ||
        layers.empty() || crow == 0 || srow == 0 || kv_rs == 0 || (kv_rs % 32u) != 0)
        return false;
    const int64_t eff_dev_row = (dev_row_base >= 0) ? dev_row_base : first;
    if (n > INT64_MAX - eff_dev_row) return false;

    const size_t ps = (kv_rs / 32u) * sizeof(uint16_t);
    if (ps == 0 || ps > SIZE_MAX - kv_rs) return false;
    const size_t row_packed = kv_rs + ps;
    const size_t n_u = static_cast<size_t>(n);
    const size_t cnt_u = static_cast<size_t>(count);
    if (n_u > SIZE_MAX / row_packed) return false;
    const size_t total_copy_bytes = n_u * row_packed;
    if (eff_override == 0 && total_copy_bytes < (size_t(4) << 20)) return false;
    const size_t dev_end_u = static_cast<size_t>(eff_dev_row + n);
    if (dev_end_u > SIZE_MAX / kv_rs || dev_end_u > SIZE_MAX / ps) return false;

    // H2D uploads full contiguous rows [0, kv_rs) and [0, ps), so verify exact full non-overlapping coverage.
    if (crow > SIZE_MAX / 2u || srow > SIZE_MAX / 2u) return false;
    if (layers.size() > SIZE_MAX / (2u * crow) || layers.size() * (2u * crow) != kv_rs) return false;
    if (layers.size() > SIZE_MAX / (2u * srow) || layers.size() * (2u * srow) != ps) return false;
    for (size_t li = 0; li < layers.size(); ++li) {
        const InterleavedQ8Layer& L = layers[li];
        if (L.k_code_off != li * (2u * crow) || L.v_code_off != li * (2u * crow) + crow ||
            L.k_scale_off != li * (2u * srow) || L.v_scale_off != li * (2u * srow) + srow) {
            return false;
        }
    }

    if (crow > SIZE_MAX - srow) return false;
    const size_t plane_pair = crow + srow;
    if (plane_pair > SIZE_MAX / 2u || cnt_u > SIZE_MAX / (2u * plane_pair)) return false;
    const size_t layer_stride = cnt_u * (2u * plane_pair);
    if (layers.size() > SIZE_MAX / layer_stride) return false;

    const size_t ring_need = std::max(stage_bytes, row_packed);
    OnCard here(device_, split_);
    if (!ensure_row_ring(ring_need)) return false;

    const int64_t chunk_rows = std::max<int64_t>(1, static_cast<int64_t>(stage_bytes / row_packed));
    const size_t n_chunks = static_cast<size_t>((n + chunk_rows - 1) / chunk_rows);

    RowRingEventGuard guard;
    guard.stream = cs(st_);
    ck(cudaEventCreateWithFlags(&guard.ev[0], cudaEventDisableTiming), "load_q8_interleaved_pinned event");
    ck(cudaEventCreateWithFlags(&guard.ev[1], cudaEventDisableTiming), "load_q8_interleaved_pinned event");

    uint8_t* dev_codes = static_cast<uint8_t*>(base_codes);
    uint8_t* dev_scales = static_cast<uint8_t*>(base_scales);
    const size_t skip = static_cast<size_t>(first - from);
    const size_t ks_rel = cnt_u * crow;
    const size_t vc_rel = cnt_u * plane_pair;
    const size_t vs_rel = cnt_u * (plane_pair + crow);
    const int n_threads = std::max(1, threads());

    bool inflight[2] = {false, false};
    guard.need_sync_on_exit = true;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const int b = static_cast<int>(ci & 1u);
        if (inflight[b]) {
            ck(cudaEventSynchronize(guard.ev[b]), "load_q8_interleaved_pinned reuse");
            inflight[b] = false;
        }
        const int64_t r0 = static_cast<int64_t>(ci) * chunk_rows;
        const int64_t m = std::min<int64_t>(chunk_rows, n - r0);
        const size_t c_bytes = static_cast<size_t>(m) * kv_rs;
        const size_t s_bytes = static_cast<size_t>(m) * ps;
        uint8_t* ring_c = static_cast<uint8_t*>(row_ring_[b]);
        uint8_t* ring_s = ring_c + c_bytes;

        const int n_slices = static_cast<int>(std::min<int64_t>(m, n_threads));
        const auto gather = [&](int t) {
            const int64_t rl = (m * t) / n_slices;
            const int64_t rh = (m * (t + 1)) / n_slices;
            constexpr int64_t kTile = 64;
            for (int64_t rt = rl; rt < rh; rt += kTile) {
                const int64_t re = std::min<int64_t>(rt + kTile, rh);
                for (size_t li = 0; li < layers.size(); ++li) {
                    const InterleavedQ8Layer& L = layers[li];
                    const uint8_t* lb = src + li * layer_stride;
                    const uint8_t* s_kc = lb + (skip + static_cast<size_t>(r0 + rt)) * crow;
                    const uint8_t* s_ks = lb + ks_rel + (skip + static_cast<size_t>(r0 + rt)) * srow;
                    const uint8_t* s_vc = lb + vc_rel + (skip + static_cast<size_t>(r0 + rt)) * crow;
                    const uint8_t* s_vs = lb + vs_rel + (skip + static_cast<size_t>(r0 + rt)) * srow;
                    for (int64_t r = rt; r < re; ++r) {
                        uint8_t* rc = ring_c + static_cast<size_t>(r) * kv_rs;
                        uint8_t* rs = ring_s + static_cast<size_t>(r) * ps;
                        std::memcpy(rc + L.k_code_off, s_kc, crow);
                        s_kc += crow;
                        std::memcpy(rs + L.k_scale_off, s_ks, srow);
                        s_ks += srow;
                        std::memcpy(rc + L.v_code_off, s_vc, crow);
                        s_vc += crow;
                        std::memcpy(rs + L.v_scale_off, s_vs, srow);
                        s_vs += srow;
                    }
                }
            }
        };
        if (workers_ && n_slices > 1) workers_->run(n_slices, gather);
        else gather(0);

        ck(cudaMemcpyAsync(dev_codes + static_cast<size_t>(eff_dev_row + r0) * kv_rs, ring_c, c_bytes,
                           cudaMemcpyHostToDevice, cs(st_)),
           "load_q8_interleaved_pinned codes");
        ck(cudaMemcpyAsync(dev_scales + static_cast<size_t>(eff_dev_row + r0) * ps, ring_s, s_bytes,
                           cudaMemcpyHostToDevice, cs(st_)),
           "load_q8_interleaved_pinned scales");
        ck(cudaEventRecord(guard.ev[b], cs(st_)), "load_q8_interleaved_pinned record");
        inflight[b] = true;
    }
    sync_st("load_q8_interleaved_pinned");
    guard.need_sync_on_exit = false;
    return true;
#else
    (void) base_codes;
    (void) base_scales;
    (void) kv_rs;
    (void) crow;
    (void) srow;
    (void) layers;
    (void) src;
    (void) from;
    (void) count;
    (void) first;
    (void) n;
    (void) stage_override;
    (void) dev_row_base;
    return false;
#endif
}

// The CPU reads an expert the card has only after an answer moves it out of the cache (follow() gives away the
// slot of the least used one), and a page brought back while an answer is written costs that answer: with every
// cached expert's pages dropped at load, LFM2.5's first short chat moved 624 of its 838 cached experts out and
// wrote at 70 tokens/s in place of 80.  So of the card's experts only the half used most lately go, the last to
// move out (the same chat at 90 tokens/s, as with nothing dropped).  The CPU's experts past the RAM budget go too,
// and the pinned rows of a long read: 256 MiB after Qwen3.6's 32K prompt, held for the next one that long.
// It runs once after the load as well.  Before an answer only the profile's counts order the card's experts, and
// that half still held LFM2.5's first short chat to 61 tokens/s in place of 67, so it goes then only under the RAM
// budget: Qwen3.6 held 5.3 GiB after the load with --ram-experts-mib 3072 in place of 7.1.  Under the budget all of
// the card's experts go: one the cache moves out comes to the CPU through pool_, read from the files.
// Options::lock_experts, on mapper_ once map_pages() is done: the experts outside VRAM at the load, locked one by
// one so that relock() knows which are.  Windows locks no more pages than the working-set minimum leaves room
// for, so it is raised once, by those experts and 512 MiB for the rest of the process.  It says what it got.
void Engine::lock_outside(const std::vector<std::pair<int, int>>& outside) {
    if (bounded_pinned_) {
        locks_ready_.store(true, std::memory_order_release);
        return;
    }
    std::vector<ColdExpertCand> sorted;
    sorted.reserve(outside.size());
    for (const auto& [il, e] : outside) {
        if (layers_[(size_t) il].exp_owned_mem || has_cold_lut(il, e)) continue;
        size_t b = 0;
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t*, size_t n) { b += n; });
        const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
        sorted.push_back({il, e, b, 0, recent_.empty() ? 0.0f : recent_[x], (prior_.empty() ? 0 : prior_[x]) + use_[x]});
    }
    sort_cold_experts_by_hotness(sorted);
#ifdef _WIN32
    constexpr bool kIsWin = true;
#else
    constexpr bool kIsWin = false;
#endif
    size_t cap = compute_unbounded_lock_cap(ram_available(), cached_file_bytes(), kIsWin);
    size_t already_pinned = 0;
    for (const auto& rg : pinned_host_ranges_) already_pinned += rg.second;
    if (cap != SIZE_MAX) cap = cap > already_pinned ? (cap - already_pinned) : 0;

    size_t want = 0, got = 0;
    std::vector<std::pair<int, int>> target;
    target.reserve(sorted.size());
    for (const ColdExpertCand& c : sorted) {
        if (cap != SIZE_MAX && want + c.raw_bytes > cap) break;
        want += c.raw_bytes;
        target.emplace_back(c.layer, c.expert);
    }
    if (target.empty()) {
        locks_ready_.store(true, std::memory_order_release);
        return;
    }
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    SIZE_T lo = 0, hi = 0;
    DWORD flags = 0;
    if (GetProcessWorkingSetSizeEx(self, &lo, &hi, &flags)) {
        for (const SIZE_T margin : {(SIZE_T) 512 << 20, (SIZE_T) 128 << 20, (SIZE_T) 16 << 20}) {
            const SIZE_T min = lo + want + margin;
            if (SetProcessWorkingSetSizeEx(self, min, std::max(hi, min + margin),
                                           QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
                break;
        }
    }
#endif
    bool refused = false;
    for (const auto& [il, e] : target) {
        if (map_quit_.load(std::memory_order_relaxed)) return;
        bool ok = true;
        size_t n = 0;
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t* p, size_t b) {
            ok = ok && lock_pages(p, b, true);
            n += b;
        });
        if (!ok) {
            refused = true;
            break;
        }
        locked_[(size_t) il * n_expert_ + e] = 1;
        got += n;
    }
    const double gib = 1.0 / (1ull << 30);
    if (!refused) {
        std::fprintf(stderr, "strata-poly: %.1f GiB of experts outside VRAM locked in RAM (--lock-experts)\n",
                     want * gib);
    } else {
#ifdef _WIN32
        const unsigned long err = GetLastError();
        const std::string why = "VirtualLock refused the rest (error " + std::to_string(err) + ")";
#else
        const std::string kib = memlock_kib();
        const std::string why = kib.empty() ? std::string("mlock refused the rest")
                                            : "mlock refused the rest: `ulimit -l` is " + kib +
                                                  " (KiB); raise it before strata-poly starts, with `ulimit -l "
                                                  "unlimited` where `ulimit -Hl` allows it, a memlock line in "
                                                  "/etc/security/limits.conf, or LimitMEMLOCK=infinity in systemd";
#endif
        std::fprintf(stderr, "strata-poly: --lock-experts locked %.1f of the %.1f GiB of experts outside VRAM; %s, "
                             "so the rest stays in the file cache\n", got * gib, want * gib, why.c_str());
    }
    locks_ready_.store(true, std::memory_order_release);
}

// Options::lock_experts, between requests: the experts the cache took since are unlocked, then the ones it gave
// up are locked, until the system refuses one.  The split changes while an answer is written (follow()) and when
// the cache is cut or sized again; this keeps the locked ones the CPU's without a lock at each of those.  Nothing
// before lock_outside() is done.
void Engine::relock() {
    if (!opt_.lock_experts || bounded_pinned_ || !locks_ready_.load(std::memory_order_acquire)) return;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe_cache || L.exp_owned_mem) continue;
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t& k = locked_[il * (size_t) n_expert_ + e];
                const bool outside = !L.slot[(size_t) e] && !has_cold_lut((int) il, e) && !bulk_pin_has((int) il, e);
                if (pass == 0 && k && !outside) {
                    expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { lock_pages(p, n, false); });
                    k = 0;
                    invalidate_trim_dropped((int) il, e);
                } else if (pass == 1 && !k && outside) {
                    bool ok = true;
                    expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) { ok = ok && lock_pages(p, n, true); });
                    if (!ok) return;
                    k = 1;
                }
            }
        }
}

size_t Engine::cached_file_bytes() const {
    size_t n = 0;
    const size_t ne = (size_t) n_expert_;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache || L.exp_owned_mem) continue;
        expert_runs(
            L, n_expert_,
            [&](int e) {
                if (L.slot[(size_t) e] == nullptr) return false;
                const size_t idx = il * ne + (size_t) e;
                return idx >= direct_uploaded_expert_.size() || direct_uploaded_expert_[idx] == 0;
            },
            [&](const uint8_t*, size_t b) { n += b; });
    }
    return n + (next_ ? next_->cached_file_bytes() : 0);
}

size_t Engine::host_ram_available() const { return ram_available(); }

uint64_t Engine::host_ram_total() const { return strata::platform::total_physical_memory(); }

void Engine::warn_host_ram_config() const {
#if defined(STRATA_GPU_METAL)
    if (!ram_experts_all_asked_ || all_cached() || outside_bytes_ == 0) return;
    const uint64_t total_ram = metal_host_total_bytes();
    const auto avail = metal_host_available();
    const uint64_t need = strata::core::saturating_add_u64(uint64_t(outside_bytes_), host_min_free_bytes_);
    const bool tight_total = total_ram > 0 && total_ram <= (uint64_t(32) << 30) && need > total_ram / 2;
    const bool tight_avail = avail && need > *avail;
    if (tight_total || tight_avail)
        std::fprintf(stderr,
                     "strata-poly: warning: --ram-experts-mib -1 maps %.1f GiB of cold experts outside VRAM beside a "
                     "%llu MiB host RAM floor; on tight unified memory this can swap (leave out --ram-experts-mib "
                     "for the bounded automatic pool)\n",
                     (double) outside_bytes_ / double(1 << 30), (unsigned long long) (host_min_free_bytes_ >> 20));
#endif
}

size_t Engine::pending_cold_expert_ram_bytes() const {
    size_t pending = 0;
    // Any unlocked, untouched expert in a file-backed .tmaclut mapping can fault on CPU misses
    // whenever routed experts live outside VRAM (both unpreferred cold experts and VRAM experts
    // later evicted by swaps). Only this card's MoE layers are summed so split cards do not double-count.
    if (cold_lut_mapped_ && !all_cached()) {
        std::vector<size_t> layer_packed(layers_.size(), 0);
        for (size_t il = 0; il < layers_.size() && il < cold_lut_layers_.size(); ++il) {
            if (layers_[il].moe_cache) layer_packed[il] = cold_lut_layers_[il].packed();
        }
        pending = saturating_add_sz(
            pending, pending_mapped_cold_lut_bytes(/*all_cached=*/false, (size_t) n_expert_, page_bytes(),
                                                   layer_packed, cold_lut_locked_, cold_lut_touched_));
    }
    if (!all_cached() && mirror_of_.empty()) {
        if (pool_ && !opt_.lock_experts) pending = saturating_add_sz(pending, pool_bytes_);
        if (!bounded_pinned_) {
            for (size_t il = 0; il < layers_.size(); ++il) {
                const Layer& L = layers_[il];
                if (!L.moe_cache || L.exp_owned_mem) continue;
                const uint8_t* k = kept_.empty() ? nullptr : kept_.data() + il * (size_t) n_expert_;
                for (int e = 0; e < n_expert_; ++e) {
                    if (L.slot[(size_t) e] || has_cold_lut((int) il, e) || bulk_pin_has((int) il, e)) continue;
                    if (opt_.ram_experts_mib < 0 || (k && k[e])) {
                        pending = saturating_add_sz(pending, L.gu2() + L.d_bytes);
                    }
                }
            }
        }
    }
    return next_ ? saturating_add_sz(pending, next_->pending_cold_expert_ram_bytes()) : pending;
}

size_t Engine::conversation_cache_ram_bytes() const {
    return opt_.conversation_cache_mib > 0
               ? saturating_mul_sz((size_t) opt_.conversation_cache_mib, size_t(1) << 20)
               : 0;
}

// The bytes of the experts outside VRAM that take pct% of their uses in the profile (prior_), the most used first;
// all of them where there is no profile.
size_t Engine::covering(int pct) const {
    std::vector<std::pair<int64_t, size_t>> outs;   // uses, bytes
    int64_t all = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            const int64_t u = prior_.empty() ? 0 : prior_[il * (size_t) n_expert_ + (size_t) e];
            size_t b = 0;
            expert_bytes(L, e, e + 1, [&](const uint8_t*, size_t n) { b += n; });
            outs.push_back({u, b});
            all += u;
        }
    }
    if (all <= 0) return outside_bytes_;
    std::sort(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    size_t bytes = 0;
    int64_t got = 0;
    for (const auto& [u, b] : outs) {
        if (got * 100 >= all * pct) break;
        got += u;
        bytes += b;
    }
    return bytes;
}

void Engine::trim() {
    relock();   // first: under Linux the pages dropped below must not be locked
    mark_buffers();   // between requests: the next read's checkpoints all go through pinned memory
    struct Held {
        float recent;
        int64_t used;
        int il, e;
    };
    std::vector<Held> held;
    const bool answered = std::any_of(use_.begin(), use_.end(), [](int64_t u) { return u > 0; });
    if ((answered || opt_.ram_experts_mib >= 0) && n_expert_ > 0) {
        const size_t total = layers_.size() * (size_t) n_expert_;
        if (trim_dropped_slot_.size() != total) trim_dropped_slot_.assign(total, nullptr);
        for (int il = 0; il < (int) layers_.size(); ++il) {
            const Layer& L = layers_[(size_t) il];
            if (!L.moe_cache) continue;
            for (int e = 0; e < n_expert_; ++e) {
                const size_t i = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (L.slot[(size_t) e]) {
                    held.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i],
                                    il, e});
                } else {
                    trim_dropped_slot_[i] = nullptr;
                }
            }
        }
    }
    const size_t n = (pool_ || opt_.ram_experts_mib >= 0) ? held.size() : held.size() / 2;
    std::partial_sort(held.begin(), held.begin() + (ptrdiff_t) n, held.end(), [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    const bool track_dropped = mapper_done_.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        const Layer& L = layers_[(size_t) held[i].il];
        if (L.exp_owned_mem) continue;
        const int e = held[i].e;
        const size_t idx = (size_t) held[i].il * (size_t) n_expert_ + (size_t) e;
        const uint8_t* s = L.slot[(size_t) e];
        if (track_dropped && trim_dropped_slot_[idx] == s) continue;
        expert_bytes(L, e, e + 1, drop_pages);
        ++trim_drop_calls_;
        trim_dropped_slot_[idx] = track_dropped ? s : nullptr;
    }
    if ((pool_ || soft_mmap_) && !kept_.empty()) trim_mapped_experts(false, 0);
    free_h_res();
#if defined(STRATA_GPU_METAL)
    free_agg_buffers();
    if (metal_dq_cache_used_) dq_cache_free(st_);
    metal_dq_cache_used_ = false;
#endif
#if !defined(STRATA_GPU_METAL)
    if (h_bell_ && n_swap_ == 0 && d_use_) {   // the doorbell's picks into the profile, which follow() does with swaps
        const size_t count = layers_.size() * (size_t) n_expert_;
        h_use_.resize(count);
        ck(cudaMemcpyAsync(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "expert uses");
        ck(cudaMemsetAsync(d_use_, 0, count * sizeof(int32_t), cs(st_)), "expert uses");
        sync_st("expert uses");
        for (size_t i = 0; i < count; ++i) use_[i] += h_use_[i];
    }
#endif
    if (pool_ && !answered) pool_fill();
    if (pool_) {
        std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
        prompt_rows_ = 0;
    }
    if (lock_thread_.joinable()) {   // between requests: lock_loop()'s turn
        {
            std::lock_guard<std::mutex> l(lock_m_);
            lock_idle_.store(true, std::memory_order_relaxed);
        }
        lock_cv_.notify_one();
    }
    if (next_) next_->trim();
    else drop_images();   // once, by the last card's engine
}

#if defined(STRATA_GPU_METAL)
void Engine::pool_drain() {
    if (!pool_) return;
    while (pool_help()) {}
    const size_t n_slots = pool_who_.size();
    for (;;) {
        bool busy = false;
        {
            std::lock_guard<std::mutex> l(pool_m_);
            busy = !pool_jobs_.empty();
        }
        if (!busy && pool_state_) {
            for (size_t v = 0; v < n_slots; ++v) {
                if (pool_state_[v].load(std::memory_order_acquire) == 1) {
                    busy = true;
                    break;
                }
            }
        }
        if (!busy) break;
        if (!pool_help()) std::this_thread::yield();
    }
}

void Engine::warmup_serve_graphs() {
    if (!metal_detail::metal_serve_warmup_enabled()) return;
    if (!opt_.graphs || opt_.dump || pos_ != 0 || next_ || n_vocab_ <= 0 || opt_.max_context < 2) return;
    const Clock::time_point t0 = Clock::now();
    struct WarmupGuard {
        Engine& e;
        bool prev_freeze;
        bool prev_recorded;
        Stats prev_stats;
        std::vector<int64_t> prev_use;
        std::vector<float> prev_recent;
        bool prev_bell_adapt_active;
        bool prev_bell_adapt_frozen;
        int64_t prev_bell_read_rows;
        metal_detail::MetalBellAdaptState prev_bell_adapt;
        bool done = false;
        ~WarmupGuard() {
            if (!done) {
                try {
                    e.reset();
                    e.sync_st("serve warmup cleanup");
                } catch (...) {}
                try {
                    e.pool_drain();
                } catch (...) {}
            }
            try {
                e.clear_fused_draft();
            } catch (...) {}
            e.fuse_draft_ = false;
            e.win_ = 0;
            e.block_n_ = 0;
            e.picks_ = false;
            e.picks_has_logits_ = false;
            e.eval_picks_ = false;
            e.eval_picks_keep_logits_ = false;
            e.step_topk_ = false;
            e.eval_topk_ = false;
            e.topk_active_ = false;
            e.eval_topk_active_ = false;
            e.freeze_experts_ = prev_freeze;
            e.recorded_ = prev_recorded;
            e.stats_ = prev_stats;
            e.use_ = std::move(prev_use);
            e.recent_ = std::move(prev_recent);
            e.metal_bell_adapt_active_ = prev_bell_adapt_active;
            e.metal_bell_adapt_frozen_ = prev_bell_adapt_frozen;
            e.metal_bell_read_rows_ = prev_bell_read_rows;
            e.metal_bell_adapt_ = prev_bell_adapt;
            try {
                if (e.opt_.metal_balanced && e.metal_aimd_uma_enabled()) {
                    e.metal_refresh_vm_baseline();
                }
            } catch (...) {}
        }
    } guard{*this, freeze_experts_, recorded_, stats_, use_, recent_,
            metal_bell_adapt_active_, metal_bell_adapt_frozen_, metal_bell_read_rows_, metal_bell_adapt_};
    try {
        freeze_experts_ = true;
        metal_bell_adapt_frozen_ = true;
        const int32_t tok0 = 0;
        eval(&tok0, 1, /*want_logits=*/true);
        reset();
        if (d_picks_) {
            eval_picks();
            eval(&tok0, 1, /*want_logits=*/true);
            reset();
        }
        if (metal_detail::metal_tier_defaults_now().serve_warmup_spec &&
            all_cached() && opt_.window >= 4 && opt_.max_context >= 16) {
            const int32_t wtoks[8] = {tok0, tok0, tok0, tok0, tok0, tok0, tok0, tok0};
            eval(&tok0, 1, /*want_logits=*/true);
            if (drafts()) {
                try {
                    float dummy_prob = 0.0f;
                    (void) draft(tok0, 0, &dummy_prob);
                } catch (...) {}
            }
            window(wtoks, 4);
            keep(1);
            if (d_picks_) {
                eval_picks();
                window(wtoks, 4);
                keep(1);
            }
            if (opt_.window >= 8) {
                window(wtoks, 8);
                keep(1);
                if (d_picks_) {
                    eval_picks();
                    window(wtoks, 8);
                    keep(1);
                }
            }
            reset();
            clear_fused_draft();
        }
        sync_st("serve warmup");
        pool_drain();
        guard.done = true;
        std::fprintf(stderr, "strata-poly: Metal serve warmup completed in %.0f ms\n", ms_since(t0));
        metal_detail::flush_pipeline_archives();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: Metal serve warmup skipped: %s\n", e.what());
    }
}

int Engine::resolve_metal_prompt_batch(const Options& opt, size_t small_ram_cap,
                                       bool has_per_seq_hn) noexcept {
    if (opt.dump || !opt.metal_optimize || opt.prompt_batch_explicit || opt.prompt_batch != 1024 ||
        small_ram_cap != SIZE_MAX || !metal_detail::metal_autotune_enabled()) {
        return opt.prompt_batch;
    }
    int auto_pb = metal_detail::topo_default_prompt_batch(
        metal_detail::hw_topo(), metal_detail::metal_muse_glimmer_active());
    if (auto_pb > 4096 &&
        (metal_detail::metal_force_m3_enabled() || (opt.batch > 0 && has_per_seq_hn) ||
         opt.max_context < auto_pb)) {
        auto_pb = 4096;
    }
    return (auto_pb > opt.prompt_batch && opt.max_context >= auto_pb) ? auto_pb : opt.prompt_batch;
}
#endif

int Engine::resolve_cuda_prompt_batch(const Options& opt, int auto_pb, bool autotune_on,
                                      int auto_solo_pb, uint64_t post_weight_free_bytes,
                                      uint64_t est_kv_bytes) noexcept {
    return cuda_detail::resolve_cuda_prompt_batch_value(
        opt.prompt_batch, opt.prompt_batch_explicit, opt.dump, opt.max_context, auto_pb, autotune_on,
        opt.batch, auto_solo_pb, post_weight_free_bytes, est_kv_bytes);
}

int Engine::resolve_cuda_prompt_batch_for_load(uint64_t gpu_weight_bytes, uint64_t early_free_bytes,
                                               uint64_t early_total_bytes, int auto_pb, bool autotune_on,
                                               int auto_solo_pb, bool idx_pool_fp16) const noexcept {
    const uint64_t draft_weight_bytes = static_cast<uint64_t>(dg_ ? dg_->bytes() : 0u);
    bool ram_tight_pred = false;
    if (opt_.vram_reserve_mib < 0) {
        const uint64_t ram = static_cast<uint64_t>(ram_available());
        const uint64_t files = cuda_detail::detail::sat_add_u64(
            static_cast<uint64_t>(gg_ ? gg_->bytes() : 0u), draft_weight_bytes);
        ram_tight_pred = ram > 0u && cuda_detail::detail::sat_add_u64(files, uint64_t(5) << 30) > ram;
    }
    const uint64_t post_weight_free = cuda_detail::compute_cuda_early_post_weight_free_bytes(
        early_free_bytes, early_total_bytes, gpu_weight_bytes, draft_weight_bytes,
        opt_.vram_reserve_mib, opt_.max_vram_mib, ram_tight_pred);

    uint64_t est_kv_bytes = 0u;
    if (cuda_detail::has_cuda_early_external_drafter(
            !opt_.draft_model.empty(), dg_ != nullptr, opt_.draft, opt_.window, !opt_.dmtp_dir.empty(),
            strata::poly::env::env_nonempty_str("STRATA_POLY_DMTP_DIR") != nullptr)) {
        est_kv_bytes = ~uint64_t(0);
    } else if (gg_) {
        try {
            const MetaValue* blk_v = meta_in(*gg_, "block_count");
            if (blk_v && blk_v->u > 0u && blk_v->u <= static_cast<uint64_t>(INT_MAX)) {
                const int block_count = static_cast<int>(blk_v->u);
                const MetaValue* nextn_v = meta_in(*gg_, "nextn_predict_layers");
                const int nextn = (nextn_v && nextn_v->u <= static_cast<uint64_t>(block_count))
                                      ? static_cast<int>(nextn_v->u)
                                      : 0;
                const int trunk = block_count - nextn;
                int n_attn_layers = 0;
                if (const MetaValue* rec = meta_in(*gg_, "attention.recurrent_layers");
                    rec && rec->type == MetaType::ARRAY) {
                    for (int i = 0; i < block_count; ++i) {
                        if (static_cast<size_t>(i) >= rec->items.size() ||
                            rec->items[static_cast<size_t>(i)].u == 0u) {
                            ++n_attn_layers;
                        }
                    }
                } else if (const MetaValue* iv_v = meta_in(*gg_, "full_attention_interval"); iv_v && iv_v->u > 0u) {
                    const int iv = static_cast<int>(std::min<uint64_t>(iv_v->u, static_cast<uint64_t>(INT_MAX)));
                    for (int i = 0; i < trunk; ++i) {
                        if ((i + 1) % iv == 0) ++n_attn_layers;
                    }
                    n_attn_layers += nextn;
                } else {
                    n_attn_layers = block_count;
                }

                const MetaValue* kv_v = meta_in(*gg_, "attention.head_count_kv");
                if (!kv_v) kv_v = meta_in(*gg_, "attention.head_count");
                int n_kv = 0;
                if (kv_v && kv_v->type == MetaType::ARRAY) {
                    uint64_t sum_kv = 0u;
                    const size_t n = std::min<size_t>(kv_v->items.size(), static_cast<size_t>(block_count));
                    for (size_t i = 0; i < n; ++i) sum_kv = cuda_detail::detail::sat_add_u64(sum_kv, kv_v->items[i].u);
                    if (sum_kv > 0u) {
                        n_attn_layers = 1;
                        n_kv = static_cast<int>(std::min<uint64_t>(sum_kv, static_cast<uint64_t>(INT_MAX)));
                    }
                } else if (kv_v && kv_v->u > 0u && kv_v->u <= static_cast<uint64_t>(INT_MAX)) {
                    n_kv = static_cast<int>(kv_v->u);
                }
                const MetaValue* kd_v = meta_in(*gg_, "attention.key_length");
                int k_dim = (kd_v && kd_v->u > 0u && kd_v->u <= static_cast<uint64_t>(INT_MAX))
                                ? static_cast<int>(kd_v->u)
                                : 0;
                if (k_dim == 0) {
                    const MetaValue* emb_v = meta_in(*gg_, "embedding_length");
                    const MetaValue* hc_v = meta_in(*gg_, "attention.head_count");
                    if (emb_v && hc_v && emb_v->u > 0u && hc_v->u > 0u) {
                        const uint64_t d = emb_v->u / hc_v->u;
                        if (d <= static_cast<uint64_t>(INT_MAX)) k_dim = static_cast<int>(d);
                    }
                }
                const MetaValue* vd_v = meta_in(*gg_, "attention.value_length");
                const int v_dim = (vd_v && vd_v->u > 0u && vd_v->u <= static_cast<uint64_t>(INT_MAX))
                                      ? static_cast<int>(vd_v->u)
                                      : k_dim;
                // Only --kv-resident caps VRAM KV rows; --kv-block-cache elastic-KV still grows to full prefill
                // length before end_read() cuts to the ring.
                const int kv_rows = (opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context)
                                        ? opt_.kv_resident
                                        : opt_.max_context;

                cuda_detail::EarlyKvFmtKind fmt = cuda_detail::EarlyKvFmtKind::kFp16;
                switch (opt_.kv_format) {
                    case KvFmt::kQ8_0: fmt = cuda_detail::EarlyKvFmtKind::kQ8_0; break;
                    case KvFmt::kK8V4: fmt = cuda_detail::EarlyKvFmtKind::kK8V4; break;
                    case KvFmt::kQ4_0: fmt = cuda_detail::EarlyKvFmtKind::kQ4_0; break;
                    case KvFmt::kNvfp4: fmt = cuda_detail::EarlyKvFmtKind::kNvfp4; break;
                    default: fmt = cuda_detail::EarlyKvFmtKind::kFp16; break;
                }

                int idx_layers = 0;
                int idx_dim = 0;
                int idx_block = 0;
                if (const MetaValue* id_v = meta_in(*gg_, "attention.indexer.key_length")) {
                    if (id_v->u > 0u && id_v->u <= static_cast<uint64_t>(INT_MAX)) {
                        idx_dim = static_cast<int>(id_v->u);
                    }
                }
                if (idx_dim > 0) {
                    if (const MetaValue* cr_v = meta_in(*gg_, "attention.compress_ratios");
                        cr_v && cr_v->type == MetaType::ARRAY) {
                        const size_t n = std::min<size_t>(cr_v->items.size(), static_cast<size_t>(block_count));
                        for (size_t i = 0; i < n; ++i) {
                            const uint64_t r = cr_v->items[i].u;
                            if (r > 0u && r <= static_cast<uint64_t>(INT_MAX)) {
                                ++idx_layers;
                                const int ri = static_cast<int>(r);
                                if (idx_block == 0 || ri < idx_block) idx_block = ri;
                            }
                        }
                    }
                }

                est_kv_bytes = cuda_detail::estimate_cuda_early_kv_bytes(
                    n_attn_layers, n_kv, k_dim, v_dim, kv_rows, fmt,
                    idx_layers, idx_dim, idx_block, opt_.max_context, idx_pool_fp16);
            }
        } catch (...) {
            est_kv_bytes = ~uint64_t(0);
        }
        if (est_kv_bytes == 0u && opt_.max_context > 0) est_kv_bytes = ~uint64_t(0);
    }

    return resolve_cuda_prompt_batch(opt_, auto_pb, autotune_on, auto_solo_pb, post_weight_free, est_kv_bytes);
}

bool Engine::has_reclaimable_mapped_cold_experts() const {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    if (all_cached() || !mirror_of_.empty() || pool_ || bounded_pinned_ || cold_lut_active()) return false;
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache || L.exp_owned_mem || L.slot.empty()) continue;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) continue;
            if (bulk_pin_has((int) il, e)) continue;
            const size_t x = il * (size_t) n_expert_ + (size_t) e;
            if (locks_ready && !locked_.empty() && locked_[x]) continue;
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

bool Engine::uses_mapped_cold_experts() const {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    const bool self = has_reclaimable_mapped_cold_experts();
#else
    const bool self = soft_mmap_;
#endif
    return self || (next_ && next_->uses_mapped_cold_experts());
}

// Drop whole mapped pages in contiguous expert runs. During pressure, stop as soon as the OS
// reports enough available RAM. A later poll can trim pages that have since been faulted back in.
void Engine::trim_mapped_experts(bool hot, uint64_t target_free) {
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache || L.exp_owned_mem) continue;
        if (target_free) {
            const size_t available = ram_available_phys();
            if (!available || available >= target_free) break;
        }
        expert_runs(L, n_expert_, [&](int e) {
            const size_t x = il * (size_t) n_expert_ + (size_t) e;
            return !L.slot[(size_t) e] && (kept_[x] != 0) == hot &&
                   !bulk_pin_has((int) il, e) &&
                   (!locks_ready || locked_.empty() || !locked_[x]);
        }, drop_pages);
    }
}

size_t Engine::trim_soft_budget(uint64_t target_free) {
    return trim_soft_budget(target_free, host_min_free_bytes_);
}

size_t Engine::trim_soft_budget(uint64_t target_free, uint64_t hot_target_free) {
    if (kept_.empty()) return 0;
    const size_t before = ram_available_phys();
    const bool need_cold = (target_free == UINT64_MAX) || (before > 0 && before < target_free);
    const bool need_hot =
        (hot_target_free == UINT64_MAX) || (before > 0 && hot_target_free > 0 && before < hot_target_free);
    if (!need_cold && !need_hot) return 0;
    std::lock_guard<std::mutex> l(swap_m_);
    if (need_cold) {
        trim_mapped_experts(false, target_free == UINT64_MAX ? 0 : target_free);
    }
    if (hot_target_free == UINT64_MAX) {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        const uint64_t post_cold = static_cast<uint64_t>(ram_available_phys());
        const uint64_t hot_goal = win_soft_budget_emergency_hot_goal(
            host_min_free_bytes_, post_cold, cuda_detail::active_cuda_tier_defaults().win_low_ram_policy);
        if (hot_goal == UINT64_MAX) {
            trim_mapped_experts(true, 0);
        } else {
            (void) win_reclaim_mapped_cold(/*require_kept=*/true, hot_goal);
        }
#else
        trim_mapped_experts(true, 0);
#endif
    } else if (before > 0 && hot_target_free > 0) {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
        (void) win_reclaim_mapped_cold(/*require_kept=*/true, hot_target_free);
#else
        trim_mapped_experts(true, hot_target_free);
#endif
    }
    const size_t after = ram_available_phys();
    return (before > 0 && after > before) ? (after - before) : 0;
}

#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
size_t Engine::win_reclaim_mapped_cold(bool require_kept, uint64_t desired_phys_free) {
    if (desired_phys_free == 0) return 0;
    const size_t phys_before = ram_available_phys();
    const bool emergency = (desired_phys_free == UINT64_MAX);
    if (!emergency && (phys_before == 0 || phys_before >= desired_phys_free)) return 0;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    if (host_dropped_.size() != total) host_dropped_.assign(total, 0);
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    const auto hotness = [&](size_t x) {
        return (x < recent_.size() ? recent_[x] : 0.f) + 0.001f * (x < use_.size() ? float(use_[x]) : 0.f);
    };
    struct DropCand {
        float score;
        size_t il;
        int e;
    };
    const auto cold_first = [](const DropCand& a, const DropCand& b) {
        if (a.score != b.score) return a.score < b.score;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    };
    std::vector<DropCand> fresh_cands;
    std::vector<DropCand> refault_cands;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe_cache || L.exp_owned_mem || L.slot.empty()) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t x = il * ne + (size_t) e;
            if (L.slot[(size_t) e]) continue;
            if (require_kept && !kept_[x]) continue;
            if (mirror((int) il, e) || bulk_pin_has((int) il, e)) continue;
            if (locks_ready && !locked_.empty() && locked_[x]) continue;
            if (has_cold_lut((int) il, e)) continue;
            if (host_dropped_[x]) refault_cands.push_back({hotness(x), il, e});
            else fresh_cands.push_back({hotness(x), il, e});
        }
    }
    const auto phys_satisfied = [&]() -> bool {
        if (emergency) return false;
        const size_t cur = ram_available_phys();
        return cur > 0 && cur >= desired_phys_free;
    };
    size_t dropped_any = 0;
    const auto drop_pass = [&](std::vector<DropCand>& cands) -> bool {
        if (cands.empty()) return phys_satisfied();
        if (!emergency) std::sort(cands.begin(), cands.end(), cold_first);
        size_t step = 0;
        for (const DropCand& c : cands) {
            if ((step & 15) == 0 && step > 0 && phys_satisfied()) return true;
            const Layer& L = layers_[c.il];
            const size_t x = c.il * ne + (size_t) c.e;
            expert_bytes(L, c.e, c.e + 1, [&](const uint8_t* p, size_t n) { drop_pages(p, n); });
            host_dropped_[x] = 1;
            ++step;
            ++dropped_any;
        }
        return phys_satisfied();
    };
    const bool met_after_pass1 = drop_pass(fresh_cands);
    if (!met_after_pass1) {
        (void) drop_pass(refault_cands);
    }
    if (dropped_any > 0) host_pages_dropped_.store(true, std::memory_order_relaxed);
    const size_t phys_after = ram_available_phys();
    return (phys_before > 0 && phys_after > phys_before) ? (phys_after - phys_before) : 0;
}
#endif

size_t Engine::reclaim_mapped_cold_experts(uint64_t desired_phys_free) {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    if (desired_phys_free == 0) return 0;
    size_t gained = 0;
    const size_t phys_before = ram_available_phys();
    const bool emergency = (desired_phys_free == UINT64_MAX);
    const bool self_needed = emergency || (phys_before > 0 && phys_before < desired_phys_free);
    if (self_needed && !all_cached() && mirror_of_.empty() && !pool_ && !bounded_pinned_ && !cold_lut_active()) {
        if (soft_mmap_) {
            gained = saturating_add_sz(gained, trim_soft_budget(desired_phys_free, desired_phys_free));
        } else if (!kept_.empty()) {
            std::lock_guard<std::mutex> l(swap_m_);
            gained = saturating_add_sz(gained, win_reclaim_mapped_cold(/*require_kept=*/true, desired_phys_free));
        } else {
            gained = saturating_add_sz(gained, win_reclaim_mapped_cold(/*require_kept=*/false, desired_phys_free));
        }
    }
    if (next_) {
        const size_t cur = ram_available_phys();
        if (emergency || (cur > 0 && cur < desired_phys_free)) {
            gained = saturating_add_sz(gained, next_->reclaim_mapped_cold_experts(desired_phys_free));
        }
    }
    return gained;
#else
    (void) desired_phys_free;
    return 0;
#endif
}

void Engine::set_host_min_free_bytes(uint64_t bytes) {
    host_min_free_bytes_ = bytes;
    if (next_) next_->set_host_min_free_bytes(bytes);
}

void Engine::set_host_reclaim_hook(HostReclaimHook hook) {
    host_reclaim_hook_ = std::move(hook);
}

void Engine::set_kv_reclaim_hook(KvReclaimHook hook) {
    for (Engine* e = this; e; e = e->next_.get()) e->root_ = this;
    kv_reclaim_hook_ = std::move(hook);
}

void Engine::set_paged_kv_reclaim_hook(PagedKvReclaimHook hook) {
    for (Engine* e = this; e; e = e->next_.get()) e->root_ = this;
    paged_kv_reclaim_hook_ = std::move(hook);
}

void Engine::note_host_ram_ok() {
    if (host_pages_dropped_.load(std::memory_order_relaxed)) win_cold_pass_warmed_ = false;
    host_pages_dropped_.store(false, std::memory_order_relaxed);
    host_dropped_.clear();
    if (next_) next_->note_host_ram_ok();
}

size_t Engine::shrink_host_ram(size_t target_bytes) {
    if (target_bytes == 0) return 0;
    finish_async_loan_return(true);
    const bool guard_opt = host_ram_guard_opt_enabled();
#if defined(STRATA_GPU_METAL)
    constexpr bool kIsUma = true;
#else
    constexpr bool kIsUma = false;
#endif
    const size_t held_marks_bytes =
        (h_mark_bytes_ > 0 && h_marks_.size() > SIZE_MAX / h_mark_bytes_) ? SIZE_MAX : (h_marks_.size() * h_mark_bytes_);
    const bool drop_marks = should_shrink_drop_marks(guard_opt, kIsUma, target_bytes, held_marks_bytes);
    size_t freed = 0;
    drop_next_gather();
    if (!in_read_) {
        OnCard here(device_, split_);
        if ((drop_marks && !h_marks_.empty()) || h_res_buf_.ptr || row_ring_[0] || row_ring_[1]) {
            sync_st("host RAM shrink");
        }
        if (drop_marks) {
            for (uint8_t* p : h_marks_) {
                freed += h_mark_bytes_;
                hfree(p);
            }
            h_marks_.clear();
            marks_wanted_ = 0;
        }
        if (h_res_buf_.ptr) {
            freed += h_res_buf_.bytes;
            free_h_res();
        }
        if (next_pin_[0] || next_pin_[1]) {
            for (int k = 0; k < 2; ++k) {
                if (next_ev_[k] && cudaEventSynchronize((cudaEvent_t) next_ev_[k]) != cudaSuccess) cudaGetLastError();
                if (next_pin_[k]) freed += next_pin_bytes_;
            }
            free_next_pin();
        }
        if (row_ring_[0] || row_ring_[1]) {
            for (int k = 0; k < 2; ++k) {
                if (row_ring_[k]) freed += row_ring_bytes_;
            }
            free_row_ring();
        }
#if defined(STRATA_GPU_METAL)
        const size_t agg_b = agg_buffers_bytes();
        const size_t flash_kv16_b = poly::metal_flash_kv16_allocated_bytes();
        if (agg_b > 0 || metal_dq_cache_used_ || flash_kv16_b > 0) {
            if (st_) sync_st("metal shrink_host_ram");
            if (agg_b > 0) {
                freed += agg_b;
                free_agg_buffers();
            }
            if (metal_dq_cache_used_) {
                dq_cache_free(st_);
                metal_dq_cache_used_ = false;
            }
            if (flash_kv16_b > 0) {
                const size_t before_fk = poly::metal_flash_kv16_allocated_bytes();
                poly::metal_flash_kv16_release_stream(st_);
                const size_t after_fk = poly::metal_flash_kv16_allocated_bytes();
                if (before_fk > after_fk) freed += (before_fk - after_fk);
            }
        }
#endif
    }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
    constexpr bool kWinNonMetal = true;
    const size_t phys_now = host_min_free_bytes_ ? ram_available_phys() : 0;
#else
    constexpr bool kWinNonMetal = false;
    const size_t phys_now = 0;
#endif
    // Stop architecture-owned background mmap warmers and release their mapped pages (e.g. Qwen4 PLE)
    // before evicting hot cold routed experts. Always invoke the hook so an active warmer stops even
    // when temporary scratch buffers already met target_bytes.
    {
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
        // On Windows, read-only mapped tables (e.g. Qwen4 PLE) consume physical working set (ullAvailPhys),
        // never pagefile commit (ullAvailPageFile). When physical RAM still has headroom above host_min_free_bytes_
        // (only pagefile commit is tight), pass arch_target = 0 so background warmers stop without evicting
        // resident PLE pages right before decode.
        const bool phys_ok = (host_min_free_bytes_ > 0 && phys_now >= host_min_free_bytes_);
        const size_t arch_target =
            phys_ok ? 0 : (target_bytes == SIZE_MAX ? SIZE_MAX : (freed < target_bytes ? target_bytes - freed : 0));
#else
        const size_t arch_target =
            target_bytes == SIZE_MAX ? SIZE_MAX : (freed < target_bytes ? target_bytes - freed : 0);
#endif
#ifdef _WIN32
        const size_t avail_before = (target_bytes != SIZE_MAX && arch_target > 0) ? ram_available() : 0;
#endif
        const size_t arch_freed = shrink_arch_host_ram(arch_target);
#ifdef _WIN32
        if (target_bytes != SIZE_MAX && avail_before > 0) {
            const size_t avail_after = ram_available();
            const size_t gained = avail_after > avail_before ? (avail_after - avail_before) : 0;
            freed = saturating_add_sz(freed, std::min(arch_freed, gained));
        } else {
            freed = saturating_add_sz(freed, arch_freed);
        }
#else
        freed = saturating_add_sz(freed, arch_freed);
#endif
    }
    const bool ro_mmap_guard_opt = guard_opt && (!ram_experts_cap_asked_ || host_ram_guard_opt_explicit_env_on());
    const bool allow_ro_mmap_drop =
        should_shrink_drop_readonly_mmap(ro_mmap_guard_opt, kWinNonMetal, (size_t) host_min_free_bytes_, phys_now);
    const size_t ne = (size_t) n_expert_;
    const bool locks_ready = locks_ready_.load(std::memory_order_acquire);
    if (allow_ro_mmap_drop && cold_lut_mapped_ && freed < target_bytes) {
        freed += shrink_cold_lut(cold_lut_touched_, cold_lut_preferred_, target_bytes - freed,
            [&](size_t x) { return cold_lut_locked_[x] || (locks_ready && !locked_.empty() && locked_[x]); },
            [&](size_t x) {
                const size_t il = x / ne;
                const size_t bytes = up_to(cold_lut_layers_[il].packed(), page_bytes());
                drop_pages(cold_lut_mapped_->expert(il, x % ne), bytes);
                return bytes;
            });
    }
    const auto hotness = [&](size_t x) {
        return (x < recent_.size() ? recent_[x] : 0.f) + 0.001f * (x < use_.size() ? float(use_[x]) : 0.f);
    };
    struct DropCand {
        float score;
        size_t il;
        int e;
    };
    const auto cold_first = [](const DropCand& a, const DropCand& b) {
        if (a.score != b.score) return a.score < b.score;
        if (a.il != b.il) return a.il < b.il;
        return a.e < b.e;
    };
    if (allow_ro_mmap_drop && freed < target_bytes) {
        if (soft_mmap_) {
            const uint64_t desired_free = win_reclaim_desired_phys_free(host_min_free_bytes_, target_bytes, freed);
            freed = saturating_add_sz(freed, trim_soft_budget(desired_free, desired_free));
        } else if (!kept_.empty()) {
            std::lock_guard<std::mutex> l(swap_m_);
            const size_t total = layers_.size() * ne;
            if (!pool_ && host_dropped_.size() != total) host_dropped_.assign(total, 0);
            if (target_bytes == SIZE_MAX) {
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe_cache || L.exp_owned_mem) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e] || !kept_[x]) continue;
                        if (mirror((int) il, e) || bulk_pin_has((int) il, e)) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        // Emergency shrink re-drops already-dropped experts too
                        // (their pages may have been re-faulted by readahead),
                        // but only counts bytes not already counted as dropped:
                        // drop_pages is idempotent, the freed tally must not
                        // double-count (mirrors the kept_-empty branch below).
                        const bool counted = pool_ || x >= host_dropped_.size() || !host_dropped_[x];
                        expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            if (counted) freed += n;
                        });
                        if (pool_) kept_[x] = 0;
                        else if (x < host_dropped_.size()) host_dropped_[x] = 1;
                    }
                }
            } else {
                bool handled_win_phys = false;
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
                if (!pool_) {
                    const uint64_t desired_free =
                        win_reclaim_desired_phys_free(host_min_free_bytes_, target_bytes, freed);
                    if (desired_free > 0 && ram_available_phys() > 0) {
                        freed = saturating_add_sz(freed, win_reclaim_mapped_cold(/*require_kept=*/true, desired_free));
                        handled_win_phys = true;
                    }
                }
#endif
                if (!handled_win_phys) {
                    std::vector<DropCand> cands;
                    for (size_t il = 0; il < layers_.size(); ++il) {
                        const Layer& L = layers_[il];
                        if (!L.moe_cache || L.exp_owned_mem) continue;
                        for (int e = 0; e < n_expert_; ++e) {
                            const size_t x = il * ne + (size_t) e;
                            if (L.slot[(size_t) e] || !kept_[x]) continue;
                            if (mirror((int) il, e) || bulk_pin_has((int) il, e)) continue;
                            if (!pool_ && x < host_dropped_.size() && host_dropped_[x]) continue;
                            if (locks_ready && !locked_.empty() && locked_[x]) continue;
                            if (has_cold_lut((int) il, e)) continue;
                            cands.push_back({hotness(x), il, e});
                        }
                    }
                    std::sort(cands.begin(), cands.end(), cold_first);
                    for (const DropCand& c : cands) {
                        if (freed >= target_bytes) break;
                        const Layer& L = layers_[c.il];
                        const size_t x = c.il * ne + (size_t) c.e;
                        expert_bytes(L, c.e, c.e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            freed += n;
                        });
                        if (pool_) kept_[x] = 0;
                        else if (x < host_dropped_.size()) host_dropped_[x] = 1;
                    }
                }
            }
        } else if (!bounded_pinned_) {
            const size_t total = layers_.size() * ne;
            if (host_dropped_.size() != total) host_dropped_.assign(total, 0);
            if (target_bytes == SIZE_MAX) {
                size_t dropped = 0;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& L = layers_[il];
                    if (!L.moe_cache || L.exp_owned_mem) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        const size_t x = il * ne + (size_t) e;
                        if (L.slot[(size_t) e]) continue;
                        if (mirror((int) il, e) || bulk_pin_has((int) il, e)) continue;
                        if (locks_ready && !locked_.empty() && locked_[x]) continue;
                        if (has_cold_lut((int) il, e)) continue;
                        // As in the kept_ emergency branch: re-drop covers
                        // re-faulted pages, but already-counted bytes are not
                        // counted again.
                        const bool counted = x >= host_dropped_.size() || !host_dropped_[x];
                        expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            if (counted) dropped += n;
                        });
                        if (x < host_dropped_.size()) host_dropped_[x] = 1;
                    }
                }
                if (dropped > 0) {
                    host_pages_dropped_.store(true, std::memory_order_relaxed);
                    freed += dropped;
                }
            } else {
                bool handled_win_phys = false;
#if defined(_WIN32) && !defined(STRATA_GPU_METAL)
                const uint64_t desired_free =
                    win_reclaim_desired_phys_free(host_min_free_bytes_, target_bytes, freed);
                if (desired_free > 0 && ram_available_phys() > 0) {
                    freed = saturating_add_sz(freed, win_reclaim_mapped_cold(/*require_kept=*/false, desired_free));
                    handled_win_phys = true;
                }
#endif
                if (!handled_win_phys && !host_pages_dropped_.load(std::memory_order_relaxed)) {
                    std::vector<DropCand> cands;
                    for (size_t il = 0; il < layers_.size(); ++il) {
                        const Layer& L = layers_[il];
                        if (!L.moe_cache || L.exp_owned_mem) continue;
                        for (int e = 0; e < n_expert_; ++e) {
                            const size_t x = il * ne + (size_t) e;
                            if (L.slot[(size_t) e] || host_dropped_[x]) continue;
                            if (mirror((int) il, e) || bulk_pin_has((int) il, e)) continue;
                            if (locks_ready && !locked_.empty() && locked_[x]) continue;
                            if (has_cold_lut((int) il, e)) continue;
                            cands.push_back({hotness(x), il, e});
                        }
                    }
                    std::sort(cands.begin(), cands.end(), cold_first);
                    size_t dropped_cnt = 0;
                    for (const DropCand& c : cands) {
                        if (freed >= target_bytes) break;
                        const Layer& L = layers_[c.il];
                        const size_t x = c.il * ne + (size_t) c.e;
                        expert_bytes(L, c.e, c.e + 1, [&](const uint8_t* p, size_t n) {
                            drop_pages(p, n);
                            freed += n;
                        });
                        host_dropped_[x] = 1;
                        ++dropped_cnt;
                    }
                    if (!cands.empty() && dropped_cnt == cands.size()) {
                        host_pages_dropped_.store(true, std::memory_order_relaxed);
                    }
                }
            }
        }
    }
    if (next_) {
        const size_t rem = target_bytes == SIZE_MAX ? SIZE_MAX : (freed < target_bytes ? target_bytes - freed : 0);
        freed += next_->shrink_host_ram(rem);
    } else if (freed < target_bytes || target_bytes == SIZE_MAX) {
        drop_images();
    }
    return freed;
}

// n bytes of the mapped files from src into dst, read through the file cache instead of the mapping, so that the
// pages stay out of this process's working set; false when src is in none of the files or the read fails.  A
// thread keeps a handle to each file.  For the experts the RAM budget leaves out (Options::ram_experts_mib), which
// a prompt batch copies to the card: through the mapping they came back into the working set a fault at a time.
bool Engine::read_file(uint8_t* dst, const uint8_t* src, size_t n, bool copy, bool uncached) const {
    const FileView* v = nullptr;
    const uintptr_t addr = (uintptr_t)src;
    for (const FileView& f : views_) {
        const uintptr_t base = (uintptr_t)f.base;
        if (addr >= base && n <= f.bytes && addr - base <= f.bytes - n) {
            v = &f;
            break;
        }
    }
    if (!v) return false;
    const uint64_t off = (uint64_t) (src - v->base);
#ifdef _WIN32
    (void) copy;
    (void) uncached;
    // Single-span worker reads (stage_rest / pool_threads) target files already memory-mapped by Shards (views_):
    // keep these on a zero-allocation thread-local HANDLE + synchronous ReadFile rather than spawning per-worker
    // FILE_FLAG_NO_BUFFERING IOCP pools against an active MapViewOfFile (which NTFS serializes via Cc/Mm).
    // Bulk cache-less / depth-32 IOCP batching runs in build_mirror(), pool_fill(), and pool_reseed().
    struct Handles {
        std::map<std::string, HANDLE> h;
        ~Handles() {
            for (auto& [path, fh] : h) CloseHandle(fh);
        }
    };
    thread_local Handles mine;
    HANDLE& fh = mine.h[v->path];
    if (!fh) fh = CreateFileA(v->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    for (size_t done = 0; done < n;) {
        OVERLAPPED o{};
        o.Offset = (DWORD) (off + done);
        o.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, size_t(1) << 30);
        if (!ReadFile(fh, dst + done, want, &got, &o) || got == 0) return false;
        done += got;
    }
#else
    struct Fds {
        std::map<std::string, int> fd;
        ~Fds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local Fds mine;
    // Under a RAM budget (pool_), --pool-uncached and tight cgroup limits bypass the file cache for GGUF reads.
    // A cgroup is also charged for file-cache pages, so a cached read can charge the same weights twice and
    // displace the pages it keeps.  When direct reads are unavailable, fall back to the file cache.
    //
    // `copy`: the pinned copy of the experts outside VRAM (build_mirror(), lock_loop()), read past the file cache under
    // a cgroup's limit too.  Through it, the copy's pages were charged twice while it was made: on an RTX 5090 pod held
    // to 90 GiB, DeepSeek V4 Flash's 56.8 GiB copy took the container to its limit and the pod ended the engine with
    // SIGKILL at each of four starts (no OOM kill counted), where with no copy it started.
    if (((pool_ || copy) && pool_uncached_) || uncached) {
        thread_local Fds raw;
        auto it = raw.fd.find(v->path);
        if (it == raw.fd.end()) it = raw.fd.emplace(v->path, open_uncached(v->path.c_str())).first;
        if (it->second >= 0 && read_uncached(it->second, dst, off, n)) return true;
    }
    auto it = mine.fd.find(v->path);
    if (it == mine.fd.end()) it = mine.fd.emplace(v->path, ::open(v->path.c_str(), O_RDONLY | O_CLOEXEC)).first;
    if (it->second < 0) return false;
    for (size_t done = 0; done < n;) {
        const ssize_t got = ::pread(it->second, dst + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
    }
#endif
    return true;
}

void Engine::save_snap(void* dst, const float* src, size_t n) {
    if (n == 0) return;
    snap_ovf_guard_.clear();
    if (snap_dtype_ == SnapDtype::kF32) {
        ck(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "snapshot save");
        return;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (snap_dtype_ == SnapDtype::kFP16) {
        f32_to_f16_snap(src, static_cast<uint16_t*>(dst), n, d_snap_ovf_, st_);
    } else {
        f32_to_bf16(src, static_cast<uint16_t*>(dst), n, st_);
    }
#else
    std::vector<float> tmp(n);
    ck(cudaMemcpyAsync(tmp.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "snapshot save");
    sync_st("snapshot save");
    std::vector<uint16_t> packed(n);
    if (snap_dtype_ == SnapDtype::kFP16) {
        const bool ovf = pack_f32_to_f16_snap(tmp.data(), packed.data(), n);
        if (ovf && h_snap_ovf_) {
            *h_snap_ovf_ = 1u;
            std::atomic_thread_fence(std::memory_order_release);
        }
    } else {
        pack_f32_to_bf16_snap(tmp.data(), packed.data(), n);
    }
    h2d(dst, packed.data(), n * sizeof(uint16_t));
    sync_st("snapshot save");
#endif
}

void Engine::restore_snap(float* dst, const void* src, size_t n) {
    if (n == 0) return;
    if (snap_dtype_ == SnapDtype::kF32) {
        ck(cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "snapshot restore");
    } else if (snap_dtype_ == SnapDtype::kFP16) {
        f16_to_f32(static_cast<const uint16_t*>(src), dst, n, st_);
    } else {
        bf16_to_f32(static_cast<const uint16_t*>(src), dst, n, st_);
    }
}

bool Engine::check_snap_overflow_before_restore(int slot) {
    if (!snap_ovf_guard_.detect_before_restore(snap_dtype_, h_snap_ovf_, slot)) {
        return false;
    }
    check_snap_overflow_and_fallback();
    return true;
}

void Engine::restore_snap_guarded(float* dst, const void* src, size_t n, int slot) {
    if (n == 0) return;
    if (check_snap_overflow_before_restore(slot)) {
        throw SnapOverflowError(
            "fp16 recurrent rollback snapshot overflowed (|v| > 65504 or non-finite); "
            "aborted restore to protect live fp32 state and switched permanently to bf16");
    }
    restore_snap(dst, src, n);
}

void Engine::check_step_snap_overflow_before_keep(const int* kept) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool zero_copy_swap_active =
        step_snap_zero_copy_ && supports_step_indirect_meta() && poly::cuda_indirect_graph_enabled();
#else
    constexpr bool zero_copy_swap_active = false;
#endif
    if (step_bmtp_ro_verify_ || zero_copy_swap_active || rec_dev_n_ == 0) return;
    bool overflowed = false;
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        if (kept[i] < step_rows_[i] && i < step_snap_idx_.size() && step_snap_idx_[i] >= 0) {
            if (snap_ovf_guard_.detect_before_restore(snap_dtype_, h_snap_ovf_, step_snap_idx_[i])) {
                overflowed = true;
            }
        }
    }
    if (!overflowed) return;
    snap_ovf_guard_.mark_buffer_overflowed();
    for (size_t i = 0; i < step_seqs_.size(); ++i) {
        if (kept[i] < step_rows_[i] && i < step_snap_idx_.size() && step_snap_idx_[i] >= 0) {
            snap_ovf_guard_.mark_slot_overflowed(step_snap_idx_[i]);
        }
    }
    check_snap_overflow_and_fallback();
    throw SnapOverflowError(
        "fp16 recurrent rollback snapshot overflowed (|v| > 65504 or non-finite); "
        "aborted step rollback to protect live fp32 state and switched permanently to bf16");
}

void Engine::check_snap_overflow_and_fallback() {
    if (snap_dtype_ != SnapDtype::kFP16 || !h_snap_ovf_) return;
    // step() and window() already synchronized st_ before keep_step() / keep() ran, so any GPU atomic
    // write to d_snap_ovf_ during the speculative forward pass is already visible here without extra sync.
    std::atomic_thread_fence(std::memory_order_acquire);
    if (*h_snap_ovf_ == 0u) return;
    sync_st("snapshot overflow fallback");
    *h_snap_ovf_ = 0u;
    snap_dtype_ = SnapDtype::kBF16;
    ++snap_ovf_fallbacks_;
    std::fprintf(stderr,
                 "strata-poly: --snap-dtype fp16 detected value > 65504 or non-finite in recurrent state snapshot; "
                 "permanently switching to bf16 (zero reallocation)\n");
#if defined(STRATA_GPU_METAL)
    metal_invalidate_graphs();
#else
    ++rec_call_;   // also drop graphs captured during the triggering step()/window()
    drop_recordings();
#endif
}

bool Engine::nvfp4_ada_moe_layers_ok() const noexcept {
    if (layers_.empty() || n_expert_ <= 0 || n_expert_ > 512) return false;
    const int lo = std::max(0, lo_);
    const int hi = std::min(hi_, (int) layers_.size());
    bool any_moe = false;
    for (int il = lo; il < hi; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        any_moe = true;
        if (L.gu_type != 40u || L.u_type != 40u || L.d_type != 40u || L.mixed() || L.ungated || L.sqrelu ||
            L.mxfp8_slots) {
            return false;
        }
    }
    return any_moe;
}

bool Engine::layer_all_cached(const Layer& L) const noexcept {
    if (all_cached()) return true;
    if (!L.moe || n_expert_ <= 0 || L.slot.size() != static_cast<size_t>(n_expert_)) return false;
    for (int e = 0; e < n_expert_; ++e) {
        if (L.slot[static_cast<size_t>(e)] == nullptr) return false;
    }
    return true;
}

bool Engine::trunk_all_cached() const noexcept {
    if (all_cached()) return true;
    if (layers_.empty() || n_expert_ <= 0) return false;
    const int lo = std::max(0, lo_);
    const int hi = std::min({hi_, n_layer_, static_cast<int>(layers_.size())});
    bool any_moe = false;
    for (int il = lo; il < hi; ++il) {
        const Layer& L = layers_[static_cast<size_t>(il)];
        if (!L.moe) continue;
        any_moe = true;
        if (!layer_all_cached(L)) return false;
    }
    return any_moe;
}

bool Engine::has_draft_moe_layer() const noexcept {
    return draft_ && n_layer_ >= 0 && static_cast<size_t>(n_layer_) < layers_.size() &&
           layers_[static_cast<size_t>(n_layer_)].moe &&
           layers_[static_cast<size_t>(n_layer_)].trade >= 0;
}

namespace {
constexpr bool kEngineIsCudaNative =
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    true;
#else
    false;
#endif
}  // namespace

bool Engine::cuda_elastic_draft_evict_first_now() const noexcept {
    return cuda_elastic_evict_policy(kEngineIsCudaNative, started_all_cached_, in_read_,
                                     has_draft_moe_layer(), cached_, n_moe_ * n_expert_,
                                     /*trunk_all_cached=*/false)
        .draft_evict_first;
}

bool Engine::cuda_elastic_suppress_ranker_now() const noexcept {
    return cuda_elastic_evict_policy(kEngineIsCudaNative, started_all_cached_, in_read_,
                                     has_draft_moe_layer(), cached_, n_moe_ * n_expert_,
                                     trunk_all_cached())
        .suppress_transient_ranker;
}

bool Engine::cuda_elastic_stay_call_major_now(bool cuda_agg_plan_ok) const noexcept {
    return cuda_elastic_stay_call_major(kEngineIsCudaNative, started_all_cached_, cuda_agg_plan_ok,
                                        trunk_all_cached(), cached_, n_moe_ * n_expert_);
}

bool Engine::cuda_elastic_keep_prompt_trim_now() const noexcept {
    return cuda_elastic_keep_prompt_trim(all_cached(), kEngineIsCudaNative, started_all_cached_,
                                         trunk_all_cached());
}

void Engine::ensure_swaps_or_ranker() {
    if (cached_ <= 0 || all_cached()) return;
    if (!swap_ && opt_.expert_swaps > 0) start_swaps();
    else if (swap_) start_async_ranker();
}

bool Engine::nvfp4_ada_prompt_trim_eligible() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    nvfp4_ada::Nvfp4AdaPromptTrimInputs in{};
    in.custom_moe = custom_moe_in_head();
    in.all_cached = cuda_elastic_keep_prompt_trim_now();
    in.dump = opt_.dump;
    in.ada_active = nvfp4_ada::active() && Mmq::nvfp4_fast();
    in.gpu_group_enabled = nvfp4_gpu_group_enabled();
    in.down_scatter_enabled = nvfp4_down_scatter_enabled();
    in.swiglu_fuse_enabled = nvfp4_swiglu_fuse_enabled();
    in.card_route_ok = card_route_supported();
    in.has_pool = (pool_ != nullptr);
    in.gpu_pruned = (opt_.gpu_route_top > 0 || opt_.gpu_skip_weight > 0.f);
    in.trim_disabled = prompt_trim_disabled_;
    in.n_ff_exp = n_ff_exp_;
    in.n_embd = n_embd_;
    in.n_expert = n_expert_;
    in.gelu = gelu_;
    in.situ_beta = situ_beta_;
    in.all_moe_layers_nvfp4_ok = nvfp4_ada_moe_layers_ok();
    return nvfp4_ada::nvfp4_ada_prompt_trim_eligible(in);
#else
    return false;
#endif
}

int Engine::shared_scratch_r_halves() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool autotune_on = cuda_detail::cuda_autotune_enabled() && !scratch_reserve_untrimmed_;
#else
    constexpr bool autotune_on = false;
#endif
    return resolve_cuda_shared_scratch_r_halves(kEngineIsCudaNative, two_scratch_, buf_rows_, kStageRows, opt_.dump,
                                                autotune_on, read_rows_, rows_, cuda_elastic_keep_prompt_trim_now(),
                                                opt_.batch, split_, opt_.moe_agg);
}

void Engine::shared_scratch() {
    const size_t n = (size_t) buf_rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    const size_t card_ff =
        n_ff_exp_ > 0 ? std::max(ff, (size_t) card_rows() * 2 * (size_t) n_ff_exp_) : ff;
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it unless trimmed to 1 half
    r_halves_ = shared_scratch_r_halves();
    r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * (size_t) r_halves_ * n * n_embd_);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    g_ = fbuf(n_ff_exp_ > 0 ? std::max(ff, 2 * card_ff) : ff);   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(std::max(ff, card_ff));
    d_ = fbuf(n_moe_ > 0 ? (size_t) card_rows() * n_embd_ : 0);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (buf_rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
    else wf_ = nullptr;
}

size_t Engine::layout_prompt_buffers(int cap_rows, bool assign, bool force_untrimmed, bool preserve_live_scratch) {
    cap_rows = std::clamp(cap_rows, std::min(rows_, kStageRows), std::max(rows_, 1));
    size_t cap_batch_floats = 0;
    bool scratch_clobbered = false;
    if (two_scratch_) {
        if (preserve_live_scratch && prompt_scratch_ && buf_rows_ == cap_rows && scratch_ != nullptr &&
            scratch_ == scratch_batch_ && scratch_at_ > 0) {
            // Live mid-layer fast path: reuse scratch_at_ without calling shared_scratch()/assign_scratch(),
            // preserving any live mid-layer shifted pointers (e.g. double-buffered r_ / fo_).
            cap_batch_floats = scratch_at_;
        } else {
            float* const prev_scratch = scratch_;
            const int prev_buf_rows = buf_rows_;
            const size_t prev_at = scratch_at_;
            const int prev_r_halves = r_halves_;
            const bool was_batch = prompt_scratch_;
            scratch_ = nullptr;
            buf_rows_ = cap_rows;
            scratch_at_ = 0;
            shared_scratch();
            assign_scratch();
            cap_batch_floats = scratch_at_;
            scratch_ = prev_scratch;
            buf_rows_ = prev_buf_rows;
            scratch_at_ = prev_at;
            r_halves_ = prev_r_halves;
            scratch_clobbered = true;
            if (!assign && prev_scratch != nullptr) use_scratch(was_batch);
        }
    }
    const size_t rr = (size_t) cap_rows * (size_t) n_used_;
    const bool custom_moe = custom_moe_in_head();
    const bool trim_ada = !force_untrimmed && !custom_moe && nvfp4_ada_prompt_trim_eligible();
    const bool scatter_on = nvfp4_down_scatter_enabled();
    const size_t rr_buf = custom_moe ? 0 : rr;
    const size_t extra_b = prompt_extra_bytes(true);
    nvfp4_ada::PromptBufferLayoutSpec spec{};
    spec.scratch_batch_bytes = two_scratch_ ? cap_batch_floats * sizeof(float) : 0;
    spec.extra_bytes = extra_b;
    spec.hx_bytes = rr_buf * (size_t) n_ff_exp_ * sizeof(float);
    spec.hf_bytes = rr * sizeof(float);
    spec.mq2_bytes = custom_moe ? 0 : Mmq::q8_bytes((int64_t) rr, n_ff_exp_);
    spec.mqu_bytes = prompt_mixed_tiles_ ? Mmq::q8_bytes((int64_t) rr, n_embd_) : 0;
    spec.mqx_bytes = Mmq::q8_bytes(cap_rows, prompt_q_max_);
    spec.mq_full_bytes = custom_moe ? 0 : Mmq::q8_bytes((int64_t) rr, n_embd_);
    spec.mq_trim_bytes = custom_moe ? 0 : Mmq::q8_bytes((int64_t) cap_rows, n_embd_);
    spec.gu_bytes = rr_buf * 2 * (size_t) n_ff_exp_ * sizeof(float);
    spec.dx_bytes = rr_buf * (size_t) n_embd_ * sizeof(float);
    const nvfp4_ada::PromptBufferLayout lay =
        nvfp4_ada::compute_prompt_buffer_layout(spec, trim_ada, scatter_on);
    if (assign && prompt_map_.base) {
        if (!prompt_lent_ && prompt_map_.mapped < lay.total) {
            throw std::logic_error("layout_prompt_buffers: mapped prompt_map_ smaller than assigned layout");
        }
        const bool first_trim = trim_ada && !prompt_layout_trimmed_;
        const bool same_head = (prompt_cap_rows_ == cap_rows && scratch_batch_ == (float*) (prompt_map_.base));
        uint8_t* const base = (uint8_t*) prompt_map_.base;
        hx_ = (float*) (base + lay.at[2]);
        hf_ = (float*) (base + lay.at[3]);
        mq2_ = lay.sizes[4] ? (base + lay.at[4]) : nullptr;
        mqu_ = prompt_mixed_tiles_ ? base + lay.at[5] : nullptr;
        mqx_ = base + lay.at[6];
        mqx_bytes_ = lay.sizes[6];
        mq_ = lay.sizes[7] ? (base + lay.at[7]) : nullptr;
        gu_ = lay.sizes[8] ? (float*) (base + lay.at[8]) : nullptr;
        dx_ = lay.sizes[9] ? (float*) (base + lay.at[9]) : nullptr;
        prompt_cap_rows_ = cap_rows;
        prompt_layout_trimmed_ = trim_ada;
        prompt_layout_bytes_ = lay.total;
        if (two_scratch_) {
            float* const new_sb = (float*) (base + lay.at[0]);
            const bool moved = (new_sb != scratch_batch_);
            scratch_batch_ = new_sb;
            if (moved || scratch_clobbered) use_scratch(prompt_scratch_);
        }
        if (extra_b > 0 && (!force_untrimmed || !same_head)) set_prompt_extra(base + lay.at[1], extra_b);
        if (first_trim) {
            const nvfp4_ada::PromptBufferLayout full_lay =
                nvfp4_ada::compute_prompt_buffer_layout(spec, /*trim_ada=*/false, scatter_on);
            std::fprintf(stderr,
                         "strata-poly: sm89 NVFP4 prompt trim: mapped %.1f MiB (saved %.1f MiB dead gu/dx/mq VRAM)\n",
                         (double) prompt_map_.mapped / 1048576.0,
                         (double) (full_lay.total > lay.total ? full_lay.total - lay.total : 0u) / 1048576.0);
        }
    }
    return lay.total;
}

void Engine::ensure_untrimmed_prompt_buffers() {
    if (!prompt_layout_trimmed_ || !prompt_lends_ || !prompt_map_.base) return;
    // Sticky disable: once any fallback triggers untrimmed expansion, never re-trim on later chunks
    // (eliminates per-chunk VMM unmap/remap thrash).
    prompt_trim_disabled_ = true;
    const int cap = prompt_cap_rows_ > 0 ? prompt_cap_rows_ : rows_;
    const size_t full_bytes = layout_prompt_buffers(cap, false, /*force_untrimmed=*/true, /*preserve_live_scratch=*/true);
    if (prompt_map_.mapped < full_bytes) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "a prompt's buffers");
        sync_st("a prompt's buffers");
        const size_t grain = pool_on_ ? pg_ : grain_;
        const size_t target_prompt = up_to(full_bytes, grain);
        const size_t cur_prompt = prompt_lent_ ? 0 : prompt_map_.mapped;
        const size_t want = target_prompt > cur_prompt ? target_prompt - cur_prompt : 0;
        if (want > 0) {
            size_t free_b = 0, total_b = 0;
            ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
            free_b = wddm_clamp_free_bytes(free_b);
            if (vram_physical_) free_b = sizing_free_bytes(free_b);
            free_b = cuda_uma_clamp_free(free_b, total_b);
            free_b = linux_hip_uma_clamp_free(free_b, false);
            if (pool_on_) free_b = vpool_bytes();
            else free_b = vram_cap_free_bytes(free_b, device_);
            const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
            if (exp_ && free_b < want + quarter) {
                const size_t need = want + quarter - free_b;
                const size_t had = expert_cache_bytes();
                shrink_cache(need);
                held_is_budget();
                const size_t now = expert_cache_bytes();
                prompt_cut_ += had > now ? had - now : 0;
            }
            if (pool_on_ && pool_claimed_ && vpool_bytes() < want) {
                size_t claimed = 0;
                const VramBudgetConfig cfg = vram_budget_config();
                const VramBudgetSnapshot snap = query_vram_snapshot(want - vpool_bytes(), /*force=*/true);
                const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
                if (dec.can_cover_need || opt_.max_vram_mib <= 0) {
                    size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (want - vpool_bytes()));
                    if (stage_pool_bytes_ > 0) target_pool = std::min(target_pool, up_to(stage_pool_bytes_, pg_));
                    vpool_claim_to_budget((size_t) dec.effective_margin_bytes, target_pool, claimed);
                    dxgi_reclaim_.note_alloc(claimed);
                }
            }
        }
        const size_t prev_prompt = prompt_map_.mapped;
        vmm_map(prompt_map_, full_bytes, SIZE_MAX, "a prompt's buffers");
        prompt_lent_ = false;
        on_prompt_mapped();
        if (!pool_on_ || !pool_claimed_) {
            const size_t added = prompt_map_.mapped > prev_prompt ? prompt_map_.mapped - prev_prompt : 0;
            dxgi_reclaim_.note_alloc(added);
        }
    }
    float* const prev_sb = scratch_batch_;
    layout_prompt_buffers(cap, true, /*force_untrimmed=*/true, /*preserve_live_scratch=*/true);
    if (two_scratch_ && prev_sb != nullptr && scratch_batch_ != prev_sb) {
        throw std::logic_error("ensure_untrimmed_prompt_buffers: scratch_batch_ shifted mid-layer");
    }
}

void Engine::reclaim_nvfp4_ada_trimmed_prompt_vram(int cap_rows) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!prompt_lends_ || prompt_lent_ || !prompt_map_.base || !nvfp4_ada_prompt_trim_eligible()) return;
    const int cap = cap_rows > 0 ? cap_rows : (prompt_cap_rows_ > 0 ? prompt_cap_rows_ : rows_);
    const size_t want_bytes = layout_prompt_buffers(cap, false);
    const size_t unit = pool_on_ ? pg_ : grain_;
    const size_t want_mapped = up_to(want_bytes, unit);
    if (prompt_layout_trimmed_ && prompt_cap_rows_ == cap && prompt_map_.mapped <= want_mapped) return;
    const size_t prev_mapped = prompt_map_.mapped;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "trim prompt");
    sync_st("trim prompt");
    vmm_unmap(prompt_map_, 0);
    prompt_lent_ = true;  // exception-safe: if vmm_map() throws below, take_prompt() will remap cleanly
    vmm_map(prompt_map_, want_bytes, SIZE_MAX, "a prompt's buffers");
    prompt_lent_ = false;
    on_prompt_mapped();
    prompt_layout_trimmed_ = true;  // silence duplicate first-trim log; reclaim log below reports exact delta
    layout_prompt_buffers(cap, true);
    if (two_scratch_) use_scratch(false);
    prompt_cut_ = prompt_map_.mapped + (work_map_.base && !work_lent_ ? work_map_.mapped : 0);
    if (prev_mapped > prompt_map_.mapped) {
        std::fprintf(stderr,
                     "strata-poly: sm89 NVFP4 prompt trim: reclaimed %.1f MiB dead VRAM "
                     "(gu/dx/mq; mapped %.1f -> %.1f MiB)\n",
                     (double) (prev_mapped - prompt_map_.mapped) / 1048576.0,
                     (double) prev_mapped / 1048576.0, (double) prompt_map_.mapped / 1048576.0);
    }
#else
    (void) cap_rows;
#endif
}

uint64_t Engine::estimate_solo_kv_vram_bytes(int max_ctx) const {
    if (max_ctx <= 0 || !gg_ || n_layer_ <= 0) return 0;
    const MetaValue* kv_mv = meta_in(*gg_, "attention.head_count_kv");
    if (!kv_mv) return 0;
    const int lo = std::max(0, lo_);
    const int hi = std::min(hi_ > lo ? hi_ : n_layer_, n_layer_);
    uint64_t total_kv_heads = 0;
    if (kv_mv->is_num()) {
        const double v = kv_mv->num();
        if (v > 0.0) total_kv_heads = static_cast<uint64_t>(v) * static_cast<uint64_t>(hi - lo);
    } else if (kv_mv->type == MetaType::ARRAY) {
        for (int il = lo; il < hi && (size_t) il < kv_mv->items.size(); ++il) {
            if (kv_mv->items[(size_t) il].is_num() && kv_mv->items[(size_t) il].num() > 0.0) {
                total_kv_heads += static_cast<uint64_t>(kv_mv->items[(size_t) il].num());
            }
        }
    }
    if (total_kv_heads == 0) return 0;
    uint64_t key_dim = 0, val_dim = 0;
    if (const MetaValue* kl = meta_in(*gg_, "attention.key_length"); kl && kl->is_num() && kl->num() > 0.0) {
        key_dim = static_cast<uint64_t>(kl->num());
    } else if (const MetaValue* hc = meta_in(*gg_, "attention.head_count");
               hc && hc->is_num() && hc->num() > 0.0 && n_embd_ > 0) {
        key_dim = static_cast<uint64_t>(n_embd_) / static_cast<uint64_t>(hc->num());
    }
    if (key_dim == 0) return 0;
    if (const MetaValue* vl = meta_in(*gg_, "attention.value_length"); vl && vl->is_num() && vl->num() > 0.0) {
        val_dim = static_cast<uint64_t>(vl->num());
    } else {
        val_dim = key_dim;
    }
    const uint64_t kv_rows =
        (opt_.kv_resident > 0 && opt_.kv_resident < max_ctx) ? (uint64_t) opt_.kv_resident : (uint64_t) max_ctx;
    const uint64_t dim_sum = key_dim + val_dim;
    uint64_t per_head_pair = dim_sum * 2u;  // conservative FP16 default
    if (opt_.kv_format == KvFmt::kNvfp4) {
        per_head_pair = ((dim_sum + 63u) / 64u) * 36u;
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        per_head_pair = dim_sum + ((dim_sum + 31u) / 32u) * (2u + 18u);  // Q8 shadow + Q4_0
    } else if (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kK8V4 ||
               opt_.kv_format == KvFmt::kInt8 || opt_.kv_format == KvFmt::kInt8K) {
        per_head_pair = dim_sum + ((dim_sum + 31u) / 32u) * 2u;
    }
    return kv_rows * total_kv_heads * per_head_pair;
}

void Engine::maybe_promote_nvfp4_ada_solo_prompt_batch() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (opt_.dump || opt_.prompt_batch_explicit || opt_.prompt_batch >= 4096 || opt_.max_context < 2048 ||
        opt_.batch != 0 || opt_.window >= kStageRows || opt_.all_logits || opt_.moe_agg || opt_.basinkv ||
        split_ || custom_moe_in_head() || gelu_ || situ_beta_ > 0.f || prompt_trim_disabled_ ||
        pool_ != nullptr || !card_route_supported() || opt_.gpu_route_top > 0 || opt_.gpu_skip_weight > 0.f ||
        n_ff_exp_ <= 0 || (n_ff_exp_ % 64) != 0 || n_embd_ <= 0 || (n_embd_ % 64) != 0) {
        return;
    }
    const bool autotune_on = cuda_detail::cuda_autotune_enabled();
    if (!autotune_on) return;
    const std::string arch = model_arch();
    const bool is_muse = (arch == "museglimmer" || arch == "muse-glimmer");
    if (is_muse) return;
    const cuda_detail::CudaHwTopo& topo = cuda_detail::cuda_hw_topo(device_);
    cuda_detail::CudaTierContext rctx{};
    rctx.all_cached = true;
    rctx.is_muse_glimmer = false;
    rctx.dump = opt_.dump;
    rctx.split = split_;
    rctx.batch = opt_.batch;
    if (!cuda_detail::is_cuda_sm89_24g_linux_resident_tier(topo, rctx)) return;
    const cuda_detail::CudaTierDefaults rd = cuda_detail::cuda_tier_defaults(topo, rctx, true);
    const bool ada_will_be_active = nvfp4_ada::active_for_defaults(rd);
    const int grp_env = cuda_detail::parse_optional_bool_env("STRATA_POLY_NVFP4_GPU_GROUP");
    const int scat_env = cuda_detail::parse_optional_bool_env("STRATA_POLY_NVFP4_DOWN_SCATTER");
    const int fuse_env = cuda_detail::parse_optional_bool_env("STRATA_POLY_NVFP4_SWIGLU_FUSE");
    const bool grp_on = (grp_env >= 0) ? (grp_env != 0) : rd.nvfp4_gpu_group;
    const bool scat_on = (scat_env >= 0) ? (scat_env != 0) : rd.nvfp4_down_scatter;
    const bool fuse_on = (fuse_env >= 0) ? (fuse_env != 0) : rd.nvfp4_swiglu_fuse;
    const bool trim_ok = grp_on && scat_on && fuse_on && nvfp4_ada_moe_layers_ok();
    if (!ada_will_be_active || !trim_ok) return;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (vram_physical_) free_b = sizing_free_bytes(free_b);
    uint64_t eff_free = static_cast<uint64_t>(free_b);
    const uint64_t raw_max_vram = max_vram_mib_to_bytes(opt_.max_vram_mib);
    if (raw_max_vram > 0) {
        const uint64_t eff_max_vram = effective_max_vram_bytes(/*include_reserve=*/true);
        const uint64_t cap_free =
            eff_max_vram > 0
                ? clamp_free_bytes_to_cap(static_cast<size_t>(eff_free), eff_max_vram, engine_ledger_vram_bytes(), 0)
                : 0u;
        eff_free = std::min<uint64_t>(eff_free, cap_free);
    }

    uint64_t expert_vram = 0;
    uint64_t draft_vram = 0;
    const size_t unit = std::max<size_t>(256u, grain_);
    const int lo = std::max(0, lo_), hi = std::min(hi_, (int) layers_.size());
    for (int il = lo; il < hi; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe_cache) continue;
        expert_vram += static_cast<uint64_t>(n_expert_) * static_cast<uint64_t>(up_to(L.gu2() + L.d_bytes + 256u, 256u));
    }
    if (draft_ && n_layer_ >= 0 && (size_t) n_layer_ < layers_.size() && layers_[(size_t) n_layer_].moe_cache) {
        const Layer& L = layers_[(size_t) n_layer_];
        draft_vram = static_cast<uint64_t>(n_expert_) * static_cast<uint64_t>(up_to(L.gu2() + L.d_bytes + 256u, 256u));
        expert_vram += draft_vram;
    }
    expert_vram = up_to(expert_vram, unit);

    // Estimate post-trim prompt_map + settled work_map + DenseTc + scratch_batch + base_alloc + LM-head allowance.
    const bool scatter_on = scat_on;
    const size_t q_max = (size_t) std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), d_proj_.n_in, 256});
    const size_t fixed_extra = prompt_extra_bytes(true) + bf16_max_ * sizeof(float);
    const int gdn_p_env = cuda_detail::parse_optional_bool_env("STRATA_POLY_GDN_PROMPT");
    const bool gdn_prompt_on = (gdn_p_env >= 0) ? (gdn_p_env != 0) : true;
    const bool bf16_act_on = !prefill_bf16_act_explicit_off() && rd.prefill_bf16_act;
    const bool qwen4_trims_active = gdn_prompt_on && bf16_act_on && !compact_gdn_state_bf16();
    bool settled_work_zero = !opt_.all_logits && opt_.window < kStageRows;
    if (settled_work_zero) {
        for (const Dev& d : mats_) {
            if (d.n_in > (int) q_max || d.p == output_.p) continue;
            if ((int) d.type == 40 && (d.n_in % 64) == 0) continue;  // Ada NVFP4 settled path: 0 work
            const Mmq::Work w = Mmq::work((int) d.type, d.n_out, d.n_in, kStageRows, false, d.n_out);
            if (w.floats > 0 || w.halves > 0) {
                settled_work_zero = false;
                break;
            }
        }
    }
    const auto est_pb_overhead = [&](size_t kPb) -> uint64_t {
        const size_t rr = kPb * (size_t) std::max(1, n_used_);
        const size_t prompt_trimmed =
            rr * (size_t) n_ff_exp_ * sizeof(float) +                                   // hx_
            (scatter_on ? 0u : rr * (size_t) n_embd_ * sizeof(float)) +                 // dx_
            rr * sizeof(float) +                                                        // hf_
            Mmq::q8_bytes((int64_t) kPb, n_embd_) +                                     // mq_ (trimmed)
            Mmq::q8_bytes((int64_t) rr, n_ff_exp_) +                                    // mq2_
            Mmq::q8_bytes((int64_t) kPb, (int64_t) q_max);                              // mqx_
        const size_t ff_sc = kPb * (size_t) std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
        const size_t r_halves_est = qwen4_trims_active ? 1u : 2u;
        const size_t shared_sc =
            ((size_t) std::max(streams(), draft_ ? 3 : 1) * r_halves_est + 4u) * kPb * (size_t) n_embd_ * sizeof(float) +
            4u * ff_sc * sizeof(float) +
            kPb * (size_t) n_expert_ * sizeof(float);
        Nvfp4AdaPbOverheadInputs oh{};
        oh.pb = kPb;
        oh.prompt_trimmed_bytes = prompt_trimmed;
        oh.shared_sc_bytes = shared_sc;
        oh.extra_bytes = fixed_extra;
        oh.q_max = q_max;
        oh.window = (size_t) std::max(opt_.window, 2);
        oh.n_vocab = (size_t) std::max(n_vocab_, 0);
        oh.settled_work_reclaimed = settled_work_zero;
        if (!qwen4_trims_active) oh.trimmed_scratch_kib_per_row = 360u;
        return estimate_nvfp4_ada_solo_pb_overhead_bytes(oh);
    };

    const uint64_t def_res_mib =
        ram_tight_ ? std::clamp<uint64_t>(total_b >> 24, 512u, 1024u)
                   : std::clamp<uint64_t>(total_b >> 25, 256u, 768u);
    const uint64_t card_res_mib =
        (opt_.vram_reserve_mib >= 0) ? static_cast<uint64_t>(std::max(opt_.vram_reserve_mib, 256)) : def_res_mib;
    // Elastic-KV cover() evicts experts only below quarter(reserve_mib + 80); keep quarter + 192 MiB here
    // (combined with min_headroom_bytes=384 MiB -> 784 MiB total unused VRAM cushion, guaranteeing 0 trunk
    // evictions across clean 4K..128K poles) unless the user set --vram-reserve-mib.
    const uint64_t res_b = (opt_.vram_reserve_mib >= 0)
                               ? ((card_res_mib + 80u) << 20)
                               : ((((card_res_mib + 80u) / 4u) + 192u) << 20);

    nvfp4_ada::Nvfp4AdaSoloPbInputs in{};
    in.is_sm89_24g_linux_resident_tier = true;
    in.autotune_on = autotune_on;
    in.prompt_batch_explicit = opt_.prompt_batch_explicit;
    in.current_prompt_batch = opt_.prompt_batch;
    in.max_context = opt_.max_context;
    in.batch = opt_.batch;
    in.dump = opt_.dump;
    in.split = split_;
    in.is_muse_glimmer = is_muse;
    in.has_external_drafter =
        own_blocks() || is_dmtp_active() || !opt_.draft_model.empty() || !opt_.dmtp_dir.empty() ||
        pre_alloc_dmtp_bytes_ > 0;
    in.ada_nvfp4_will_be_active = ada_will_be_active;
    in.all_moe_layers_trim_eligible = trim_ok;
    in.free_vram_bytes = eff_free;
    in.reserve_bytes = res_b;
    in.expert_vram_bytes = expert_vram;
    in.draft_elastic_credit_bytes = cuda_elastic_draft_pb_credit_bytes(draft_vram, opt_.vram_reserve_mib >= 0);
    in.est_kv_total_bytes = estimate_solo_kv_vram_bytes(opt_.max_context);
    in.est_pb4096_overhead_bytes = est_pb_overhead(4096u);
    in.est_pb3072_overhead_bytes = est_pb_overhead(3072u);
    in.est_pb2048_overhead_bytes = est_pb_overhead(2048u);

    const int next_pb = nvfp4_ada::resolve_nvfp4_ada_solo_prompt_batch(in);
    if (next_pb > opt_.prompt_batch) {
        opt_.prompt_batch = next_pb;
        opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
        const uint64_t chosen_oh = (next_pb >= 4096) ? in.est_pb4096_overhead_bytes
                                 : (next_pb >= 3072) ? in.est_pb3072_overhead_bytes
                                                     : in.est_pb2048_overhead_bytes;
        std::fprintf(stderr,
                     "strata-poly: sm89-24g-linux-resident native NVFP4: solo auto --prompt-batch %d "
                     "(free=%.0f MiB, experts=%.0f MiB, kv=%.0f MiB, pb_oh=%.0f MiB, res=%.0f MiB, headroom>=%.0f MiB)\n",
                     opt_.prompt_batch, (double) in.free_vram_bytes / 1048576.0,
                     (double) in.expert_vram_bytes / 1048576.0, (double) in.est_kv_total_bytes / 1048576.0,
                     (double) chosen_oh / 1048576.0, (double) in.reserve_bytes / 1048576.0,
                     (double) in.min_headroom_bytes / 1048576.0);
    }
#endif
}

float* Engine::acquire_hr_pingpong_slot(int n, void*& out_ev) {
    const size_t e = (size_t) n_embd_;
    const size_t half_hr_rows = ((size_t) rows_ * (size_t) streams()) / 2u;
    const bool can_pp = (streams() >= 2 && (size_t) n <= half_hr_rows);
    const int slot = can_pp ? (hr_slot_ & 1) : 0;
    hr_slot_ = can_pp ? (slot ^ 1) : 0;
    void*& ev_slot = (slot == 0) ? ev_hr_ : ev_hr_alt_;
    if (!ev_slot) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "embed");
        ev_slot = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_slot), "embed");
    }
    if (!can_pp && ev_hr_alt_) ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
    out_ev = ev_slot;
    return h_r_ + (slot ? half_hr_rows * e : 0u);
}

bool Engine::check_run_cuda_1s_pingpong_embed(const int32_t* tokens, int n) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (pass_ || streams() < 2 || n < kStageRows || n > rows_ || n > buf_rows_ || !cur_ || !h_r_) return false;
    for (int t = 0; t < n; ++t) {
        if (image_at(pos_ + t)) return false;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_)
            throw std::runtime_error("a token id is outside the vocabulary");
    }
    return true;
#else
    (void) tokens;
    (void) n;
    return false;
#endif
}

bool Engine::try_run_cuda_1s_pingpong_embed(const int32_t* tokens, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    void* ev_slot = nullptr;
    float* const h_slot = acquire_hr_pingpong_slot(n, ev_slot);
    embed_rows_single(tokens, pos_, n, h_slot);
    ck(cudaMemcpyAsync(cur_, h_slot, (size_t) n * (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_slot, cs(st_)), "embed");
    broadcast_streams_f32(cur_, r_, n, n_embd_, streams(), st_);
    return true;
#else
    (void) tokens;
    (void) n;
    return false;
#endif
}

}  // namespace strata::poly
