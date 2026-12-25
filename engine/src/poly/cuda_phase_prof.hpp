#pragma once

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "phase_prof.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::poly {

#if defined(STRATA_USE_HIP)
inline constexpr const char* kCudaPhaseTimingMode = "hip_event";
#else
inline constexpr const char* kCudaPhaseTimingMode = "cuda_event";
#endif

namespace cuda_phase_prof_detail {

// Handle layout: [31] = 0 (always >= 0), [30..16] = non-zero generation (1..32767), [15..0] = slot idx (0..65535).
inline constexpr uint32_t kSlotIdxBits = 16u;
inline constexpr uint32_t kSlotIdxMask = (1u << kSlotIdxBits) - 1u;
inline constexpr uint32_t kSlotGenMask = 0x7FFFu;
// Lazy on-demand event pool cap (must remain <= 65535). Zero allocations when Default-OFF.
inline constexpr size_t kMaxEventSlots = 16384;
// Positive offset so cross-stream events recorded slightly before anchor_ev remain >= 0 ns.
inline constexpr int64_t kBaseOffsetNs = 100'000'000'000LL;

inline uint32_t next_gen(uint32_t g) noexcept {
    const uint32_t ng = (g + 1u) & kSlotGenMask;
    return (ng == 0u) ? 1u : ng;
}

inline int32_t encode_handle(uint32_t gen, size_t idx) noexcept {
    return static_cast<int32_t>(((gen & kSlotGenMask) << kSlotIdxBits) |
                                (static_cast<uint32_t>(idx) & kSlotIdxMask));
}

inline bool decode_handle(int32_t handle, uint32_t& out_gen, size_t& out_idx) noexcept {
    if (handle < 0) return false;
    const uint32_t u = static_cast<uint32_t>(handle);
    const uint32_t gen = (u >> kSlotIdxBits) & kSlotGenMask;
    if (gen == 0u) return false;
    out_gen = gen;
    out_idx = static_cast<size_t>(u & kSlotIdxMask);
    return true;
}

struct Slot {
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t end_ev = nullptr;
    uint32_t gen = 0;       // 0 when inactive/abandoned; non-zero while active and matching its handle
    uint32_t last_gen = 0;  // monotonically advances on every allocation to prevent ABA reuse
    int64_t resolved_start_ns = 0;
    int64_t resolved_end_ns = 0;
    bool in_use = false;
    bool ended = false;
    bool abandoned = false;
    bool resolved = false;
    bool resolve_ok = false;
};

struct DeviceRestore {
    int prev_dev = -1;
    bool switched = false;

    explicit DeviceRestore(int target_dev) noexcept {
        if (target_dev < 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            if (cur != target_dev) {
                if (cudaSetDevice(target_dev) == cudaSuccess) {
                    prev_dev = cur;
                    switched = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }

    ~DeviceRestore() noexcept {
        if (switched) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }

    DeviceRestore(const DeviceRestore&) = delete;
    DeviceRestore& operator=(const DeviceRestore&) = delete;
};

struct State {
    std::mutex mu;
    int owner_dev = -1;
    cudaEvent_t anchor_ev = nullptr;
    bool anchor_recorded = false;
    bool anchor_synced = false;
    uint32_t epoch = 1u;
    size_t next_slot = 0;
    std::vector<Slot> slots;

    // Events are explicitly destroyed by cuda_phase_prof_shutdown() from primary Engine::~Engine()
    // while the CUDA/HIP runtime is definitely live; skip runtime calls during static exit-order teardown.
    ~State() noexcept = default;
};

inline State& state() noexcept {
    static State st;
    return st;
}

inline int32_t begin_event(void* stream) noexcept {
    if (!stream || !phase_prof_enabled()) return -1;
    // Never swallow a pre-existing caller CUDA/HIP error.
    if (cudaPeekAtLastError() != cudaSuccess) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // Never touch events while a CUDA/HIP Graph capture is active on this stream.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(s, &cap);
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    if (cap != cudaStreamCaptureStatusNone) return -1;

    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }

    try {
        State& st = state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.owner_dev < 0) {
            st.owner_dev = cur_dev;
        } else if (cur_dev != st.owner_dev) {
            // Multi-GPU safety: skip secondary devices rather than mixing event handles.
            return -1;
        }

        if (!st.anchor_ev) {
            // Timing-enabled event (no cudaEventDisableTiming).
            if (cudaEventCreate(&st.anchor_ev) != cudaSuccess) {
                (void) cudaGetLastError();
                st.anchor_ev = nullptr;
                return -1;
            }
        }
        if (!st.anchor_recorded) {
            if (cudaEventRecord(st.anchor_ev, s) != cudaSuccess) {
                (void) cudaGetLastError();
                return -1;
            }
            st.anchor_recorded = true;
            st.anchor_synced = false;
        }

        if (st.next_slot >= kMaxEventSlots) return -1;
        const size_t idx = st.next_slot;
        if (idx == st.slots.size()) {
            Slot ns{};
            if (cudaEventCreate(&ns.start_ev) != cudaSuccess) {
                (void) cudaGetLastError();
                return -1;
            }
            if (cudaEventCreate(&ns.end_ev) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaEventDestroy(ns.start_ev);
                return -1;
            }
            st.slots.push_back(ns);
        }

        Slot& slot = st.slots[idx];
        uint32_t gen = next_gen(slot.last_gen);
        if (gen == st.epoch) gen = next_gen(gen);
        slot.last_gen = gen;
        slot.gen = gen;
        slot.resolved_start_ns = 0;
        slot.resolved_end_ns = 0;
        slot.in_use = true;
        slot.ended = false;
        slot.abandoned = false;
        slot.resolved = false;
        slot.resolve_ok = false;

        if (cudaEventRecord(slot.start_ev, s) != cudaSuccess) {
            (void) cudaGetLastError();
            slot.gen = 0u;
            slot.in_use = false;
            slot.abandoned = true;
            ++st.next_slot;
            return -1;
        }
        ++st.next_slot;
        return encode_handle(gen, idx);
    } catch (...) {
        return -1;
    }
}

inline void end_event(void* stream, int32_t handle) noexcept {
    uint32_t h_gen = 0;
    size_t idx = 0;
    if (!decode_handle(handle, h_gen, idx)) return;

    State& st = state();
    if (!stream) {
        // Cancellation path: abandon slot without touching the stream or CUDA error state.
        std::lock_guard<std::mutex> lk(st.mu);
        if (idx < st.slots.size() && st.slots[idx].gen == h_gen && st.slots[idx].in_use) {
            st.slots[idx].abandoned = true;
            st.slots[idx].ended = false;
            st.slots[idx].gen = 0u;
        }
        return;
    }

    // Never swallow a pre-existing caller CUDA/HIP error.
    if (cudaPeekAtLastError() != cudaSuccess) return;

    int target_dev = -1;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        target_dev = st.owner_dev;
        if (idx >= st.slots.size()) return;
        const Slot& slot = st.slots[idx];
        if (slot.gen != h_gen || !slot.in_use || slot.abandoned || slot.ended) return;
    }

    DeviceRestore dev_guard(target_dev);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(s, &cap);
    if (cap_err != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        if (cap_err != cudaSuccess) (void) cudaGetLastError();
        std::lock_guard<std::mutex> lk(st.mu);
        if (idx < st.slots.size() && st.slots[idx].gen == h_gen) {
            st.slots[idx].abandoned = true;
            st.slots[idx].gen = 0u;
        }
        return;
    }

    std::lock_guard<std::mutex> lk(st.mu);
    if (idx >= st.slots.size()) return;
    Slot& slot = st.slots[idx];
    // Re-validate generation/epoch after re-acquiring lock to prevent ABA pollution across reset_events().
    if (slot.gen != h_gen || !slot.in_use || slot.abandoned || slot.ended || !slot.end_ev) return;

    if (cudaEventRecord(slot.end_ev, s) == cudaSuccess) {
        slot.ended = true;
    } else {
        (void) cudaGetLastError();
        slot.abandoned = true;
        slot.gen = 0u;
    }
}

inline bool resolve_event(int32_t handle, int64_t& start_ns, int64_t& end_ns, bool sync) noexcept {
    uint32_t h_gen = 0;
    size_t idx = 0;
    if (!decode_handle(handle, h_gen, idx)) return false;

    State& st = state();
    cudaEvent_t anchor_ev = nullptr;
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t end_ev = nullptr;
    int owner_dev = -1;
    uint32_t h_epoch = 0;
    bool need_anchor_sync = false;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (idx >= st.slots.size() || !st.anchor_ev || !st.anchor_recorded || st.owner_dev < 0) return false;
        const Slot& slot = st.slots[idx];
        if (slot.gen != h_gen || !slot.in_use || !slot.ended || slot.abandoned) return false;
        if (slot.resolved) {
            if (!slot.resolve_ok) return false;
            start_ns = slot.resolved_start_ns;
            end_ns = slot.resolved_end_ns;
            return true;
        }
        anchor_ev = st.anchor_ev;
        start_ev = slot.start_ev;
        end_ev = slot.end_ev;
        owner_dev = st.owner_dev;
        h_epoch = st.epoch;
        need_anchor_sync = !st.anchor_synced;
    }

    // Never swallow a pre-existing caller CUDA/HIP error.
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    // Synchronize and measure outside st.mu so concurrent streams are not blocked.
    // Event handles are never freed by reset_events(), only by cuda_phase_prof_shutdown() after teardown sync.
    bool anchor_ok = !need_anchor_sync;
    int64_t s_ns = 0;
    int64_t e_ns = 0;
    bool ok = false;
    {
        DeviceRestore dev_guard(owner_dev);
        if (need_anchor_sync) {
            const cudaError_t ae = sync ? cudaEventSynchronize(anchor_ev) : cudaEventQuery(anchor_ev);
            if (ae != cudaSuccess) {
                if (sync || ae != cudaErrorNotReady) (void) cudaGetLastError();
                return false;
            }
            anchor_ok = true;
        }

        const cudaError_t ee = sync ? cudaEventSynchronize(end_ev) : cudaEventQuery(end_ev);
        if (ee != cudaSuccess) {
            if (sync || ee != cudaErrorNotReady) (void) cudaGetLastError();
            if (anchor_ok && need_anchor_sync) {
                std::lock_guard<std::mutex> lk(st.mu);
                if (st.epoch == h_epoch && st.anchor_ev == anchor_ev && st.anchor_recorded) {
                    st.anchor_synced = true;
                }
            }
            return false;
        }

        float start_ms = 0.0f;
        float dur_ms = 0.0f;
        const cudaError_t e0 = cudaEventElapsedTime(&start_ms, anchor_ev, start_ev);
        const cudaError_t e1 = cudaEventElapsedTime(&dur_ms, start_ev, end_ev);
        if (e0 != cudaSuccess || e1 != cudaSuccess || !std::isfinite(start_ms) || !std::isfinite(dur_ms)) {
            if (e0 != cudaSuccess || e1 != cudaSuccess) (void) cudaGetLastError();
            ok = false;
        } else {
            // Use anchor->start for cross-stream alignment and start->end directly for duration
            // to preserve sub-microsecond precision even on long runs.
            s_ns = kBaseOffsetNs + static_cast<int64_t>(std::llround(static_cast<double>(start_ms) * 1e6));
            const int64_t d_ns =
                std::max<int64_t>(0, static_cast<int64_t>(std::llround(static_cast<double>(dur_ms) * 1e6)));
            e_ns = s_ns + d_ns;
            ok = true;
        }
    }

    std::lock_guard<std::mutex> lk(st.mu);
    if (need_anchor_sync && anchor_ok && st.epoch == h_epoch && st.anchor_ev == anchor_ev && st.anchor_recorded) {
        st.anchor_synced = true;
    }
    if (idx >= st.slots.size()) return false;
    Slot& slot = st.slots[idx];
    if (slot.gen != h_gen || !slot.in_use || slot.abandoned) return false;
    slot.resolved = true;
    slot.resolve_ok = ok;
    if (!ok) return false;
    slot.resolved_start_ns = s_ns;
    slot.resolved_end_ns = e_ns;
    start_ns = s_ns;
    end_ns = e_ns;
    return true;
}

inline void reset_events() noexcept {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.epoch = next_gen(st.epoch);
    for (Slot& s : st.slots) {
        if (s.in_use && !s.ended) {
            // In-flight slot: mark abandoned and invalidate gen so a late end_event() is a no-op.
            s.abandoned = true;
            s.gen = 0u;
            s.in_use = false;
            s.ended = false;
        } else {
            s.gen = 0u;
            s.in_use = false;
            s.ended = false;
            s.abandoned = false;
        }
        s.resolved_start_ns = 0;
        s.resolved_end_ns = 0;
        s.resolved = false;
        s.resolve_ok = false;
    }
    st.next_slot = 0;
    st.anchor_recorded = false;
    st.anchor_synced = false;
}

}  // namespace cuda_phase_prof_detail

/// Registers CUDA/HIP Graph-safe event timing hooks with phase_prof.
/// Does NOT allocate any GPU events until the first profiled scope begins.
/// If primary_dev >= 0 and owner_dev is unset, pins owner_dev to primary_dev so secondary
/// devices (e.g. --layer-split follow_loop()) cannot claim ownership.
inline void cuda_phase_prof_ensure_hooks(int primary_dev = -1) noexcept {
    static std::once_flag once;
    std::call_once(once, []() noexcept {
        PhaseGpuEventHooks hooks{};
        hooks.begin_fn = &cuda_phase_prof_detail::begin_event;
        hooks.end_fn = &cuda_phase_prof_detail::end_event;
        hooks.resolve_fn = &cuda_phase_prof_detail::resolve_event;
        hooks.reset_fn = &cuda_phase_prof_detail::reset_events;
        hooks.timing_mode = kCudaPhaseTimingMode;
        phase_prof_register_gpu_event_hooks(hooks);
    });
    if (primary_dev >= 0) {
        auto& st = cuda_phase_prof_detail::state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.owner_dev < 0) {
            st.owner_dev = primary_dev;
        }
    }
}

/// Destroys pooled CUDA/HIP events cleanly while the runtime is still active.
/// Caller must ensure all streams referencing pooled events have synchronized.
inline void cuda_phase_prof_shutdown() noexcept {
    // Do not touch CUDA error state or DeviceRestore if the caller already has a pending error.
    if (cudaPeekAtLastError() != cudaSuccess) return;

    auto& st = cuda_phase_prof_detail::state();
    cudaEvent_t anchor_ev = nullptr;
    std::vector<cuda_phase_prof_detail::Slot> slots;
    int owner_dev = -1;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        anchor_ev = st.anchor_ev;
        st.anchor_ev = nullptr;
        slots.swap(st.slots);
        owner_dev = st.owner_dev;
        st.owner_dev = -1;
        st.anchor_recorded = false;
        st.anchor_synced = false;
        st.next_slot = 0;
        st.epoch = cuda_phase_prof_detail::next_gen(st.epoch);
    }
    if (owner_dev < 0 || (!anchor_ev && slots.empty())) return;
    cuda_phase_prof_detail::DeviceRestore dev_guard(owner_dev);
    for (auto& s : slots) {
        if (s.start_ev) (void) cudaEventDestroy(s.start_ev);
        if (s.end_ev) (void) cudaEventDestroy(s.end_ev);
    }
    if (anchor_ev) (void) cudaEventDestroy(anchor_ev);
    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

}  // namespace strata::poly

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
