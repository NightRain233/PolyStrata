// src/poly/direct_mirror_swap.hpp - Zero-wake direct H2D (and optional spare D2H) swap submission
// on swap_st_ for CUDA pinned mirrors (both bulk_pin_ and persistent mirror_of_).
//
// Avoids waking follow_loop() via swap_m_/swap_cv_ when follow_loop() is idle and no kAsked slots exist,
// preserving exact rollback semantics on any stream/copy/event failure.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#if defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION) || \
    (defined(__has_include) && __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#define STRATA_POLY_DIRECT_MIRROR_SWAP_HAS_CUDA 1
#endif
#endif

namespace strata::poly {

template <class ErrT>
struct DirectMirrorSwapOpsResult {
    bool handled = false;       ///< true when direct submission ran (caller either returns or handles err)
    ErrT err{};                 ///< ok_err on success, failing error code on failure
    const char* err_tag = nullptr;
};

/// Platform-independent zero-wake direct swap submission state machine.
/// `swap_m` guards the idle / kAsked check and is released before acquiring `swap_st_m`
/// (#1333: `swap_m_` and `swap_st_m_` are strictly disjoint). All `ops.*` stream calls
/// execute while `swap_st_m` is held.
/// `ops` must provide:
///   - `ErrT wait_event(EventT ev)`
///   - `ErrT memcpy_d2h(void* dst, const void* src, size_t bytes)`
///   - `ErrT memcpy_h2d(void* dst, const void* src, size_t bytes)`
///   - `ErrT record_event(EventT ev)`
///   - `void sync_stream()`
template <class SwapT, class ErrT, class Ops, class SwapMutexT = std::mutex, class StreamMutexT = std::mutex>
inline DirectMirrorSwapOpsResult<ErrT> try_submit_direct_mirror_swap_with_ops(
    bool direct_swap_active, bool asked, bool has_stream, SwapT* s, SwapT* swaps, int n_swap,
    SwapMutexT& swap_m, StreamMutexT& swap_st_m, bool& swap_busy, uint8_t*& out_slot_ref, bool out_planar,
    size_t out_slot_bytes, int out_trade, std::vector<std::vector<uint8_t*>>& mirror_spare,
    const std::vector<size_t>& mirror_stride, size_t gu2, size_t d_bytes, bool has_warm_pin,
    const uint8_t* bulk_gu, const uint8_t* bulk_d, size_t xi, size_t xo, std::vector<uint8_t>& coming,
    bool moved_kept, uint8_t prev_kept_xo, std::vector<uint8_t>& kept, int& cached, bool& slots_table_dirty,
    std::atomic<int64_t>& swap_htod_bytes, std::atomic<int64_t>& swap_htod_count,
    ErrT ok_err, Ops&& ops) {
    DirectMirrorSwapOpsResult<ErrT> res{false, ok_err, nullptr};
    if (!direct_swap_active || asked || !has_stream || !s || !s->done || (n_swap > 0 && !swaps) ||
        s->from >= 0 || s->takes >= 0) {
        return res;
    }
    const bool use_mirror = (s->mirror != nullptr);
    const bool use_bulk = !use_mirror && !s->spare && !has_warm_pin && bulk_gu != nullptr && bulk_d != nullptr;
    if (!use_mirror && !use_bulk) return res;
    if (use_mirror && s->spare) {
        if (out_planar || out_trade < 0 || static_cast<size_t>(out_trade) >= mirror_stride.size() ||
            out_slot_bytes == 0 || out_slot_bytes > mirror_stride[static_cast<size_t>(out_trade)]) {
            return res;
        }
    }

    bool can_direct = false;
    {
        std::lock_guard<SwapMutexT> l(swap_m);
        if (!swap_busy) {
            can_direct = true;
            for (int j = 0; j < n_swap; ++j) {
                if (swaps[static_cast<size_t>(j)].at.load(std::memory_order_acquire) == SwapT::kAsked) {
                    can_direct = false;
                    break;
                }
            }
        }
    }
    if (!can_direct) return res;

    res.handled = true;
    ErrT err = ok_err;
    const char* err_tag = use_mirror ? "direct mirror swap" : "direct bulk swap";
    bool any_enqueued = false;
    int64_t htod_ops = 0;
    {
        // #1333: serialize swap_st_ CUDA API calls under swap_st_m_ (strictly disjoint from swap_m_).
        std::lock_guard<StreamMutexT> st_lk(swap_st_m);
        if (s->wait_freed) {
            err_tag = use_mirror ? "direct mirror swap wait" : "direct bulk swap wait";
            err = ops.wait_event(s->freed);
            s->wait_freed = false;
        }

        if (use_mirror) {
            if (err == ok_err && s->spare) {
                err_tag = "direct mirror swap d2h";
                err = ops.memcpy_d2h(s->spare, s->slot, out_slot_bytes);
                if (err == ok_err) any_enqueued = true;
            }
            if (err == ok_err) {
                err_tag = "direct mirror swap h2d";
                err = ops.memcpy_h2d(s->slot, s->mirror, gu2 + d_bytes);
                if (err == ok_err) any_enqueued = true;
            }
            htod_ops = 1;
        } else {
            if (err == ok_err) {
                err_tag = "direct bulk swap gu";
                err = ops.memcpy_h2d(s->slot, bulk_gu, gu2);
                if (err == ok_err) any_enqueued = true;
            }
            if (err == ok_err) {
                err_tag = "direct bulk swap d";
                err = ops.memcpy_h2d(s->slot + gu2, bulk_d, d_bytes);
            }
            htod_ops = 2;
        }
        if (err == ok_err) {
            err_tag = use_mirror ? "direct mirror swap done" : "direct bulk swap done";
            err = ops.record_event(s->done);
        }
        if (err != ok_err && any_enqueued && s->spare) {
            // Ensure any enqueued D2H into s->spare has completed before returning s->spare to mirror_spare_.
            ops.sync_stream();
        }
    }

    if (err != ok_err) {
        if (!any_enqueued) {
            out_slot_ref = s->slot;
        } else {
            if (cached > 0) --cached;
            slots_table_dirty = true;
        }
        if (s->spare && out_trade >= 0 && static_cast<size_t>(out_trade) < mirror_spare.size()) {
            mirror_spare[static_cast<size_t>(out_trade)].push_back(s->spare);
        }
        s->spare = nullptr;
        s->out = -1;
        s->mirror = nullptr;
        s->slot = nullptr;
        coming[xi] = 0;
        if (moved_kept) {
            kept[xi] = 1;
            kept[xo] = prev_kept_xo;
        }
        s->at.store(SwapT::kFree, std::memory_order_release);
        res.err = err;
        res.err_tag = err_tag;
        return res;
    }

    swap_htod_bytes.fetch_add(static_cast<int64_t>(gu2 + d_bytes), std::memory_order_relaxed);
    swap_htod_count.fetch_add(htod_ops, std::memory_order_relaxed);
    s->at.store(SwapT::kSent, std::memory_order_release);
    return res;
}

#if defined(STRATA_POLY_DIRECT_MIRROR_SWAP_HAS_CUDA)

using DirectMirrorSwapResult = DirectMirrorSwapOpsResult<cudaError_t>;

/// Submit a single (in, out) expert swap directly on `swap_st` without waking `follow_loop()`,
/// supporting both `mirror_of_` (optional `s->spare` D2H + 1-copy H2D) and `bulk_pin_` (2-copy H2D).
template <class SwapT>
inline DirectMirrorSwapResult try_submit_direct_mirror_swap(
    bool direct_swap_active, bool asked, cudaStream_t swap_st, SwapT* s, SwapT* swaps, int n_swap,
    std::mutex& swap_m, std::mutex& swap_st_m, bool& swap_busy, uint8_t*& out_slot_ref, bool out_planar,
    size_t out_slot_bytes, int out_trade, std::vector<std::vector<uint8_t*>>& mirror_spare,
    const std::vector<size_t>& mirror_stride, size_t gu2, size_t d_bytes, bool has_warm_pin,
    const uint8_t* bulk_gu, const uint8_t* bulk_d, size_t xi, size_t xo, std::vector<uint8_t>& coming,
    bool moved_kept, uint8_t prev_kept_xo, std::vector<uint8_t>& kept, int& cached, bool& slots_table_dirty,
    std::atomic<int64_t>& swap_htod_bytes, std::atomic<int64_t>& swap_htod_count) {
    struct CudaOps {
        cudaStream_t st;
        cudaError_t wait_event(cudaEvent_t ev) const { return cudaStreamWaitEvent(st, ev, 0); }
        cudaError_t memcpy_d2h(void* dst, const void* src, size_t n) const {
            return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, st);
        }
        cudaError_t memcpy_h2d(void* dst, const void* src, size_t n) const {
            return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st);
        }
        cudaError_t record_event(cudaEvent_t ev) const { return cudaEventRecord(ev, st); }
        void sync_stream() const {
            (void) cudaStreamSynchronize(st);
            (void) cudaGetLastError();
        }
    };
    return try_submit_direct_mirror_swap_with_ops(
        direct_swap_active, asked, swap_st != nullptr, s, swaps, n_swap, swap_m, swap_st_m, swap_busy, out_slot_ref,
        out_planar, out_slot_bytes, out_trade, mirror_spare, mirror_stride, gu2, d_bytes, has_warm_pin, bulk_gu,
        bulk_d, xi, xo, coming, moved_kept, prev_kept_xo, kept, cached, slots_table_dirty, swap_htod_bytes,
        swap_htod_count, cudaSuccess, CudaOps{swap_st});
}

#undef STRATA_POLY_DIRECT_MIRROR_SWAP_HAS_CUDA
#endif

}  // namespace strata::poly
