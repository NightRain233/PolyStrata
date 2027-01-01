// src/poly/cuda_h2d_probe.hpp - Cold-WDDM P8 PCIe link wake-up policy and RAII pipelined H2D
// stream probe for Engine::probe_h2d_gbps().
//
// Zero heavy headers (<chrono>, <regex>, <filesystem>, <iostream>, nvtx3/*) and zero getenv()
// so all backends and standalone host unit tests share the exact state machine.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#if !defined(STRATA_GPU_METAL) && defined(STRATA_GPU_SYCL) && defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#endif
#endif

namespace strata::poly {

struct H2dProbeConfig {
    size_t probe_bytes = size_t(16) << 20;
    int initial_warmup = 2;
    int initial_timed = 3;
    int warm_extra_timed = 2;         // total 7 bursts on warm GPU (>= warm_threshold_gbps)
    double warm_threshold_gbps = 10.0;
    int max_wake_rounds = 6;          // covers ~220-320 ms WDDM PCIe ASPM Gen 1 -> Gen 2 -> Gen 5 retrain
    int wake_pipe_copies = 8;         // back-to-back async H2D copies per wake kick (100% PCIe duty cycle)
    int wake_bursts_per_round = 4;
    double max_total_wake_ms = 600.0;
    double plateau_ratio = 0.85;      // confirmation round settles mid-ramp -> full link plateau
};

/// Pure config validity check shared by `run_h2d_probe_policy` and `run_h2d_probe_with_ops`.
inline bool h2d_probe_config_valid(const H2dProbeConfig& cfg) noexcept {
    return cfg.probe_bytes > 0 && cfg.initial_warmup >= 0 && cfg.initial_timed > 0 &&
           cfg.warm_extra_timed >= 0 && cfg.max_wake_rounds >= 0 && cfg.wake_pipe_copies > 0 &&
           cfg.wake_bursts_per_round >= 0 &&
           std::isfinite(cfg.warm_threshold_gbps) && cfg.warm_threshold_gbps > 0.0 &&
           std::isfinite(cfg.max_total_wake_ms) && cfg.max_total_wake_ms >= 0.0 &&
           std::isfinite(cfg.plateau_ratio) && cfg.plateau_ratio > 0.0 && cfg.plateau_ratio <= 1.0;
}

/// Deterministic, backend-agnostic H2D bandwidth probe policy with cold-WDDM P8 PCIe wake-up.
///
/// Callback contracts:
/// - `copy_timed_sec()`: executes one `cfg.probe_bytes` H2D copy+sync and returns duration in
///   seconds (`< 0.0` sentinel = fatal GPU/runtime error -> abort and return `0.0`; `0.0` or
///   non-finite = invalid sample, skipped without aborting).
/// - `wake_kick()`: submits a sustained back-to-back pipelined H2D DMA burst (`cfg.wake_pipe_copies`
///   consecutive async copies + single stream sync) to sustain PCIe duty cycle across WDDM ASPM
///   Gen 1 -> Gen 2 -> Gen 5 link retraining, returning `false` on fatal error (-> return `0.0`).
/// - `elapsed_ms()`: returns total elapsed milliseconds since the cold wake loop began.
template <class CopyTimedFn, class WakeKickFn, class ElapsedMsFn>
inline double run_h2d_probe_policy(const H2dProbeConfig& cfg,
                                   CopyTimedFn&& copy_timed_sec,
                                   WakeKickFn&& wake_kick,
                                   ElapsedMsFn&& elapsed_ms) noexcept {
    if (!h2d_probe_config_valid(cfg)) return 0.0;

    const double probe_bytes_d = static_cast<double>(cfg.probe_bytes);
    double best_gbps = 0.0;

    auto run_burst = [&](bool timed, double* round_best) noexcept -> bool {
        const double sec = static_cast<double>(copy_timed_sec());
        if (sec < 0.0) return false;
        if (timed && std::isfinite(sec) && sec > 0.0) {
            const double gbps = probe_bytes_d / (sec * 1e9);
            if (std::isfinite(gbps) && gbps > 0.0) {
                best_gbps = std::max(best_gbps, gbps);
                if (round_best) *round_best = std::max(*round_best, gbps);
            }
        }
        return true;
    };

    // 1. Initial warmup + timed bursts.
    for (int i = 0; i < cfg.initial_warmup; ++i) {
        if (!run_burst(false, nullptr)) return 0.0;
    }
    for (int i = 0; i < cfg.initial_timed; ++i) {
        if (!run_burst(true, nullptr)) return 0.0;
    }

    // 2. Warm fast path: link is already awake (>= warm_threshold_gbps); finish remaining bursts.
    if (best_gbps >= cfg.warm_threshold_gbps) {
        for (int i = 0; i < cfg.warm_extra_timed; ++i) {
            if (!run_burst(true, nullptr)) return 0.0;
        }
        return best_gbps;
    }

    // 3. Cold wake path: link looks idle (e.g. WDDM P8 / PCIe Gen 1-2); drive pipelined H2D DMA
    //    and re-probe within max_total_wake_ms until the link reaches a steady plateau above threshold.
    if (best_gbps > 0.0 && cfg.max_wake_rounds > 0 && cfg.wake_bursts_per_round > 0) {
        auto within_budget = [&]() noexcept -> bool {
            const double ms = static_cast<double>(elapsed_ms());
            return std::isfinite(ms) && ms < cfg.max_total_wake_ms;
        };
        for (int round = 0; round < cfg.max_wake_rounds && within_budget(); ++round) {
            const double prev_best = best_gbps;
            if (!wake_kick()) return 0.0;
            double round_best = 0.0;
            for (int b = 0; b < cfg.wake_bursts_per_round; ++b) {
                // Once a burst in this round has already crossed warm_threshold_gbps (e.g. Gen 5),
                // finish the remaining bursts in the round (< 2 ms) for an accurate plateau sample.
                if (b > 0 && round_best < cfg.warm_threshold_gbps && !within_budget()) break;
                if (!run_burst(true, &round_best)) return 0.0;
            }
            if (best_gbps >= cfg.warm_threshold_gbps && round_best >= cfg.warm_threshold_gbps &&
                prev_best >= cfg.warm_threshold_gbps && prev_best >= best_gbps * cfg.plateau_ratio) {
                break;
            }
        }
    }
    return best_gbps;
}

/// Backend-agnostic RAII + pipelined-H2D runner over a stream `Ops` interface:
///   bool alloc_host(void** p, size_t bytes);
///   void free_host(void* p);
///   bool alloc_dev(void** p, size_t bytes);
///   void free_dev(void* p);
///   bool memcpy_h2d_async(void* dst, const void* src, size_t bytes);
///   bool sync_stream();
///   void clear_error();
template <class Ops, class NowSecFn>
inline double run_h2d_probe_with_ops(Ops&& ops, NowSecFn&& now_sec,
                                     const H2dProbeConfig& cfg = {}) noexcept {
    if (!h2d_probe_config_valid(cfg)) return 0.0;

    struct HostBuf {
        Ops& ops;
        void* ptr = nullptr;
        ~HostBuf() noexcept {
            if (ptr) ops.free_host(ptr);
        }
    } host_buf{ops, nullptr};
    struct DevBuf {
        Ops& ops;
        void* ptr = nullptr;
        ~DevBuf() noexcept {
            if (ptr) ops.free_dev(ptr);
        }
    } dev_buf{ops, nullptr};

    if (!ops.alloc_host(&host_buf.ptr, cfg.probe_bytes) || host_buf.ptr == nullptr) {
        ops.clear_error();
        return 0.0;
    }
    if (!ops.alloc_dev(&dev_buf.ptr, cfg.probe_bytes) || dev_buf.ptr == nullptr) {
        ops.clear_error();
        return 0.0;
    }
    std::memset(host_buf.ptr, 0, cfg.probe_bytes);

    bool wake_started = false;
    double wake_start_sec = 0.0;
    auto copy_timed_sec = [&]() noexcept -> double {
        const double t0 = static_cast<double>(now_sec());
        if (!ops.memcpy_h2d_async(dev_buf.ptr, host_buf.ptr, cfg.probe_bytes) || !ops.sync_stream()) {
            ops.clear_error();
            return -1.0;
        }
        const double dt = static_cast<double>(now_sec()) - t0;
        return (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
    };
    auto wake_kick = [&]() noexcept -> bool {
        // Back-to-back pipelined H2D DMA with a single stream sync at the end sustains 100% PCIe
        // duty cycle with zero inter-copy host gaps across WDDM ASPM Gen 1 -> Gen 2 -> Gen 5 retrain.
        for (int i = 0; i < cfg.wake_pipe_copies; ++i) {
            if (!ops.memcpy_h2d_async(dev_buf.ptr, host_buf.ptr, cfg.probe_bytes)) {
                if (i > 0) (void) ops.sync_stream();
                ops.clear_error();
                return false;
            }
        }
        if (!ops.sync_stream()) {
            ops.clear_error();
            return false;
        }
        return true;
    };
    auto elapsed_ms = [&]() noexcept -> double {
        const double now = static_cast<double>(now_sec());
        if (!std::isfinite(now)) return now;
        if (!wake_started) {
            wake_start_sec = now;
            wake_started = true;
            return 0.0;
        }
        const double dt = now - wake_start_sec;
        if (!std::isfinite(dt)) return dt;
        return dt >= 0.0 ? (dt * 1000.0) : 0.0;
    };

    return run_h2d_probe_policy(cfg, copy_timed_sec, wake_kick, elapsed_ms);
}

#if !defined(STRATA_GPU_METAL) && (defined(CUDART_VERSION) || defined(cudaStream_t) || defined(STRATA_GPU_SYCL))

/// CUDA/HIP/SYCL stream wrapper with RAII cleanup for pinned host and device scratch buffers.
/// `now_sec()` must return monotonic time in seconds (supplied by caller to avoid `<chrono>` here).
template <class NowSecFn>
inline double probe_h2d_gbps_on_stream(cudaStream_t stream, NowSecFn&& now_sec,
                                       const H2dProbeConfig& cfg = {}) noexcept {
    struct StreamOps {
        cudaStream_t s;
        bool alloc_host(void** p, size_t n) const noexcept { return cudaMallocHost(p, n) == cudaSuccess; }
        void free_host(void* p) const noexcept { (void) cudaFreeHost(p); }
        bool alloc_dev(void** p, size_t n) const noexcept { return cudaMalloc(p, n) == cudaSuccess; }
        void free_dev(void* p) const noexcept { (void) cudaFree(p); }
        bool memcpy_h2d_async(void* dst, const void* src, size_t n) const noexcept {
            return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s) == cudaSuccess;
        }
        bool sync_stream() const noexcept { return cudaStreamSynchronize(s) == cudaSuccess; }
        void clear_error() const noexcept { (void) cudaGetLastError(); }
    };
    StreamOps ops{stream};
    return run_h2d_probe_with_ops(ops, static_cast<NowSecFn&&>(now_sec), cfg);
}

#endif

}  // namespace strata::poly
