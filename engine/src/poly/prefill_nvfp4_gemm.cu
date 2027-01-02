// src/poly/prefill_nvfp4_gemm.cu - Opt-in Blackwell sm_120+ cuBLASLt dynamic NVFP4 (VEC16_UE4M3)
// dense prefill GEMM (STRATA_POLY_NVFP4_PREFILL=0|1, default from active CUDA tier defaults).
//
// Fuses GGUF (Q4_K, Q5_K, Q6_K, Q8_0) weight dequantization directly into NVFP4 (E2M1 + 128x4-swizzled UE4M3
// block-16 scales), quantizes FP32 activations (or fused Norm/SwiGLU gate*up) with zero-copy SameX epoch reuse,
// and executes Blackwell FP4 Tensor Core cublasLtMatmul.
//
// Compiles cleanly on all CUDA architectures (sm_75+), CUDA < 12.8 (stub), and AMD HIP (stub).
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_nvfp4_internal.cuh"
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"
#include "vram_physical.hpp"

#include <atomic>

#if STRATA_CUBLASLT_NVFP4

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <type_traits>
#include <unordered_map>

namespace strata::poly::nvfp4_prefill {
namespace {

constexpr size_t kVramHeadroomBytes            = size_t(96) << 20;   // keep >= 96 MiB free (matches dense_tc.cu)
constexpr size_t kAutoKeepScratchHeadroomBytes = size_t(4) << 30;    // keep >= 4 GiB free when auto-retaining scratch
constexpr size_t kMaxWCacheBytes               = size_t(16) << 30;   // cap persistent kFixedGW NVFP4 weight cache at 16 GiB
constexpr size_t kWCacheMinFreeBytes           = size_t(16) << 30;   // require >= 16 GiB free after inserting a cached tile
constexpr size_t kWCacheDropFreeBytes          = size_t(8) << 30;    // drop weight cache in release_scratch() below 8 GiB free
constexpr size_t kMaxWFp4TileBytes             = size_t(256) << 20;  // 256 MiB cap per W tile
constexpr size_t kWorkspaceBytes               = size_t(32) << 20;   // 32 MiB cuBLASLt workspace for heuristics
constexpr size_t kMaxCachedAlgos               = 256;
constexpr int    kMaxDevices                   = 64;

constexpr int kOutPrefF32    = 0;  // prefer CUDA_R_32F direct, fall back to CUDA_R_16BF scratch + epilogue
constexpr int kOutStrictBF16 = 1;  // CUDA_R_16BF ONLY into caller's target buffer with explicit ldc

std::atomic<int> g_nvfp4_override{-1};
std::atomic<int> g_keep_scratch_override{-1};
std::atomic<int> g_nvfp4_no_streamk_override{-1};
std::atomic<int> g_nvfp4_gu_tile_n_override{-1};
std::atomic<int> g_nvfp4_min_rows_override{-1};
std::atomic<int> g_fuse_norm_override{-1};
std::atomic<int> g_dev_sm120[kMaxDevices];  // 0 = unknown, -1 = unsupported, 1 = sm_120+
std::atomic<size_t> g_nvfp4_scratch_bytes[kMaxDevices];  // lock-free owned bytes mirror for scratch_bytes()

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

bool stream_is_capturing(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap != cudaStreamCaptureStatusNone;
}

inline bool keep_scratch_explicit_on() noexcept {
    return g_keep_scratch_override.load(std::memory_order_relaxed) > 0;
}

inline bool wcache_enabled() noexcept {
    return cuda_detail::cuda_autotune_enabled() && enabled() &&
           STRATA_CUDA_TIER_BOOL("muse_nvfp4_weight_cache");
}

inline bool timed_pick_eligible(int m_tok, int rows) noexcept {
    if (nvfp4_no_streamk_enabled() || wcache_enabled()) {
        // Benchmark standard power-of-2 prefill chunks (512..8192) so candidates for
        // non-Stream-K or persistent-weight-cache multi-chunk prefill are timed and cached once per shape.
        return (m_tok == 512 || m_tok == 1024 || m_tok == 2048 || m_tok == 4096 || m_tok == 8192) &&
               rows == m_tok;
    }
    // Restrict timed algorithm benchmarking to standard full-chunk prefill shapes (4096 / 8192);
    // odd tail chunks pick deterministically via cuBLASLt heuristic (ws == 0 preferred)
    // with zero probe GEMMs, zero cudaEventSynchronize, and zero mid-read probe allocations.
    return (m_tok == 4096 || m_tok == 8192) && rows == m_tok;
}

inline int algo_splitk_num(const cublasLtMatmulAlgo_t& algo) noexcept {
    int32_t sk = 1;
    size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz) !=
            CUBLAS_STATUS_SUCCESS ||
        sz != sizeof(sk)) {
        return 1;
    }
    return static_cast<int>(sk);
}

// ============================================================================
// 1. Per-Device Persistent Scratch Pool, SameX Cache & Heuristic Algo Cache
// ============================================================================

struct AlgoKey {
    int     m_tok;      // M (tokens)
    int     n_out;      // N (weight rows in tile)
    int     k_in;       // K (inner dim)
    int     ldc;        // output leading dim (n_out of full matrix for F32, or tile m_out for BF16)
    int     out_pref;   // 0 = F32 preferred, 1 = strict BF16
    uint8_t no_streamk; // 0 = default heuristic, 1 = reject SPLITK_NUM < 0 (Stream-K)

    bool operator==(const AlgoKey& o) const noexcept {
        return m_tok == o.m_tok && n_out == o.n_out && k_in == o.k_in &&
               ldc == o.ldc && out_pref == o.out_pref && no_streamk == o.no_streamk;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.m_tok) * 2654435761u;
        h ^= static_cast<size_t>(k.n_out) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.k_in)  * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldc)   * 668265263u  + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.out_pref) * 374761393u + (static_cast<size_t>(k.no_streamk) << 25);
        return h;
    }
};

struct CachedAlgo {
    bool ok = false;
    cudaDataType_t out_type = CUDA_R_32F;
    cublasLtMatmulAlgo_t algo{};
};

struct WCacheKey {
    const void* w_base = nullptr;
    int ggml_type = 0;
    int row0 = 0;
    int m_out = 0;
    int n_in = 0;

    bool operator==(const WCacheKey& o) const noexcept {
        return w_base == o.w_base && ggml_type == o.ggml_type &&
               row0 == o.row0 && m_out == o.m_out && n_in == o.n_in;
    }
};

struct WCacheKeyHash {
    size_t operator()(const WCacheKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.w_base));
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.ggml_type)) * 2654435761ULL +
             0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.row0)) * 2246822519ULL +
             0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.m_out)) * 3266489917ULL +
             0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.n_in)) * 668265263ULL +
             0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

struct WCacheEntry {
    uint8_t* fp4 = nullptr;
    uint8_t* sf = nullptr;
    size_t bytes = 0;
};

struct DeviceState {
    std::mutex mu;
    cublasLtHandle_t lt = nullptr;
    bool lt_failed = false;
    bool warmed = false;

    // Reusable prefill scratch (freed in release_scratch() -> 0 bytes VRAM during decode unless retained)
    void*     ws = nullptr;
    size_t    ws_cap = 0;
    uint8_t*  w_fp4 = nullptr;   // W_fp4 (0.5 B/elem)
    size_t    w_fp4_cap = 0;
    uint8_t*  w_sf = nullptr;    // UE4M3 (K/16, 128x4 swizzled) scales
    size_t    w_sf_cap = 0;
    uint8_t*  x_fp4 = nullptr;   // X_fp4 (0.5 B/elem)
    size_t    x_fp4_cap = 0;
    uint8_t*  x_sf = nullptr;    // UE4M3 (K/16, 128x4 swizzled) scales
    size_t    x_sf_cap = 0;
    uint16_t* y_bf16 = nullptr;
    size_t    y_bf16_cap = 0;
    float*    y_tail = nullptr;
    size_t    y_tail_cap = 0;

    // SameX activation cache metadata
    uint64_t    x_cache_epoch = 0;
    const void* x_cache_ptr = nullptr;
    int         x_cache_rows = 0;
    int         x_cache_cols = 0;
    void*       x_cache_stream = nullptr;
    bool        x_cache_external_any_epoch = false;
    float       x_cache_gx = 1.0f;

    // Cross-stream ordering event for shared per-device scratch (avoids cudaDeviceSynchronize() graph conflicts).
    cudaEvent_t last_use_ev = nullptr;
    void*       last_use_stream = nullptr;
    bool        last_use_pending = false;
    bool        last_use_ev_failed = false;

    std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algos;
    std::unordered_map<WCacheKey, WCacheEntry, WCacheKeyHash> wcache;
    int dev_id = -1;
    size_t wcache_bytes = 0;
    int wcache_pin_depth = 0;  // >0 while callers hold pointers into wcache entries
    bool wcache_tight_has_ts = false;
    int64_t wcache_tight_since_ns = 0;
    KeepScratchHeadroomThrottle keep_scratch_throttle;

    size_t owned_bytes() const noexcept {
        return ws_cap + w_fp4_cap + w_sf_cap + x_fp4_cap + x_sf_cap + y_bf16_cap + y_tail_cap + wcache_bytes;
    }

    void sync_owned_bytes() const noexcept {
        if (dev_id < 0 || dev_id >= kMaxDevices) return;
        const size_t cur = owned_bytes();
        const size_t prev = g_nvfp4_scratch_bytes[dev_id].exchange(cur, std::memory_order_release);
        if (cur == prev) return;
        constexpr size_t kMaxI64 = static_cast<size_t>(std::numeric_limits<int64_t>::max());
        const int64_t delta = (cur >= prev)
                                  ? static_cast<int64_t>(std::min<size_t>(cur - prev, kMaxI64))
                                  : -static_cast<int64_t>(std::min<size_t>(prev - cur, kMaxI64));
        strata::poly::adjust_vram_cap_dev(dev_id, delta);
    }

    bool has_scratch() const noexcept {
        return ws != nullptr || w_fp4 != nullptr || w_sf != nullptr || x_fp4 != nullptr ||
               x_sf != nullptr || y_bf16 != nullptr || y_tail != nullptr;
    }

    bool has_wcache() const noexcept {
        return !wcache.empty() || wcache_bytes != 0;
    }

    bool wcache_tight_active(int64_t now_ns) const noexcept {
        if (!wcache_tight_has_ts) return false;
        const int64_t elapsed = now_ns - wcache_tight_since_ns;
        return elapsed >= 0 && elapsed < KeepScratchHeadroomThrottle::kIntervalNs;
    }

    void wcache_tight_mark(int64_t now_ns) noexcept {
        wcache_tight_has_ts = true;
        wcache_tight_since_ns = now_ns;
    }

    void wcache_tight_clear() noexcept {
        wcache_tight_has_ts = false;
        wcache_tight_since_ns = 0;
    }

    void clear_wcache_synced() noexcept {
        for (auto& kv : wcache) {
            if (kv.second.sf != nullptr) (void) cudaFree(kv.second.sf);
            if (kv.second.fp4 != nullptr) (void) cudaFree(kv.second.fp4);
        }
        wcache.clear();
        wcache_bytes = 0;
        sync_owned_bytes();
        wcache_tight_clear();
    }

    void clear_wcache() noexcept {
        if (!has_wcache()) {
            wcache_tight_clear();
            return;
        }
        if (!sync_last_use()) return;
        clear_wcache_synced();
        (void) cudaGetLastError();
    }

    bool drop_wcache_for_alloc(cudaStream_t s) noexcept {
        if (!has_wcache()) return false;
        if (!sync_last_use()) return false;
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        clear_wcache_synced();
        (void) cudaGetLastError();
        return true;
    }

    void clear_x_cache() noexcept {
        x_cache_epoch = 0;
        x_cache_ptr = nullptr;
        x_cache_rows = 0;
        x_cache_cols = 0;
        x_cache_stream = nullptr;
        x_cache_external_any_epoch = false;
        x_cache_gx = 1.0f;
    }

    bool init_lt() noexcept {
        if (lt != nullptr) return !lt_failed;
        if (lt_failed) return false;
        if (cublasLtGetVersion() < 120800u) {
            lt_failed = true;
            return false;
        }
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            lt = nullptr;
            lt_failed = true;
            return false;
        }
        return true;
    }

    bool ensure_event() noexcept {
        if (last_use_ev != nullptr) return true;
        if (cudaEventCreateWithFlags(&last_use_ev, cudaEventDisableTiming) != cudaSuccess) {
            last_use_ev = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool wait_other_stream(cudaStream_t s) noexcept {
        if (last_use_ev_failed || !ensure_event()) return false;
        if (last_use_pending && last_use_stream != static_cast<void*>(s)) {
            if (cudaStreamWaitEvent(s, last_use_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    void record_stream_use(cudaStream_t s) noexcept {
        if (!ensure_event() || cudaEventRecord(last_use_ev, s) != cudaSuccess) {
            (void) cudaGetLastError();
            last_use_ev_failed = true;
            return;
        }
        last_use_stream = static_cast<void*>(s);
        last_use_pending = true;
    }

    bool sync_last_use() noexcept {
        if (last_use_ev_failed) return false;
        if (!last_use_pending) return true;
        if (last_use_ev == nullptr) return false;
        if (cudaEventSynchronize(last_use_ev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        last_use_pending = false;
        last_use_stream = nullptr;
        return true;
    }

    template <typename T>
    bool ensure_buf(T*& ptr, size_t& cap, size_t need_bytes, cudaStream_t s) noexcept {
        if (need_bytes <= cap && ptr != nullptr) return true;
        if (ptr != nullptr) {
            // Never call cudaDeviceSynchronize() (fails if another stream is capturing a CUDA graph).
            // Sync any prior stream via last_use_ev and the current non-capturing stream before freeing.
            if (!sync_last_use()) return false;
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            (void) cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
            sync_owned_bytes();
        }
        const size_t alloc = (need_bytes + 65535u) & ~size_t(65535u);
        for (int attempt = 0; attempt < 2; ++attempt) {
            size_t free_b = 0, total_b = 0;
            const bool mem_ok = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            size_t free_avail = mem_ok ? strata::poly::sizing_free_bytes(free_b) : 0;
            if (mem_ok && strata::poly::vram_cap_active()) {
                free_avail = strata::poly::vram_cap_free_bytes(free_avail, dev_id);
            }
            const bool has_room =
                mem_ok && free_avail >= kVramHeadroomBytes && alloc <= free_avail - kVramHeadroomBytes;
            if (has_room) {
                void* p = nullptr;
                if (cudaMalloc(&p, alloc) == cudaSuccess) {
                    ptr = static_cast<T*>(p);
                    cap = alloc;
                    sync_owned_bytes();
                    return true;
                }
            }
            (void) cudaGetLastError();
            if (attempt == 0 && wcache_pin_depth == 0 && drop_wcache_for_alloc(s)) {
                continue;
            }
            return false;
        }
        return false;
    }

    bool ensure_workspace(cudaStream_t s) noexcept {
        return ensure_buf(ws, ws_cap, kWorkspaceBytes, s);
    }

    void free_all_scratch() noexcept {
        clear_x_cache();
        keep_scratch_throttle.reset();
        if (!has_scratch() && !has_wcache()) {
            wcache_tight_clear();
            return;
        }
        if (!sync_last_use()) return;
        clear_wcache_synced();
        auto drop = [](auto*& p, size_t& c) {
            if (p != nullptr) {
                (void) cudaFree(p);
                p = nullptr;
                c = 0;
            }
        };
        drop(y_tail, y_tail_cap);
        drop(y_bf16, y_bf16_cap);
        drop(x_sf, x_sf_cap);
        drop(x_fp4, x_fp4_cap);
        drop(w_sf, w_sf_cap);
        drop(w_fp4, w_fp4_cap);
        drop(ws, ws_cap);
        sync_owned_bytes();
        last_use_pending = false;
        last_use_stream = nullptr;
        (void) cudaGetLastError();
    }

    void free_all_on_teardown() noexcept {
        clear_x_cache();
        keep_scratch_throttle.reset();
        if (!has_scratch() && !has_wcache()) {
            wcache_tight_clear();
            return;
        }
        bool synced = sync_last_use();
        if (!synced) {
            if (!last_use_ev_failed && last_use_stream != nullptr) {
                const cudaStream_t ls = static_cast<cudaStream_t>(last_use_stream);
                if (!stream_is_capturing(ls) && cudaStreamSynchronize(ls) == cudaSuccess) {
                    synced = true;
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    synced = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        if (synced) {
            clear_wcache_synced();
            auto drop = [](auto*& p, size_t& c) {
                if (p != nullptr) {
                    (void) cudaFree(p);
                    p = nullptr;
                    c = 0;
                }
            };
            drop(y_tail, y_tail_cap);
            drop(y_bf16, y_bf16_cap);
            drop(x_sf, x_sf_cap);
            drop(x_fp4, x_fp4_cap);
            drop(w_sf, w_sf_cap);
            drop(w_fp4, w_fp4_cap);
            drop(ws, ws_cap);
            sync_owned_bytes();
            last_use_pending = false;
            last_use_stream = nullptr;
            last_use_ev_failed = false;
        } else {
            // Unconditionally drop wcache keys on teardown so a reloaded Engine reusing w_base cannot hit stale tiles.
            wcache.clear();
            wcache_bytes = 0;
            sync_owned_bytes();
            wcache_tight_clear();
            last_use_stream = nullptr;
        }
        (void) cudaGetLastError();
    }
};

struct WCachePinGuard {
    DeviceState& st;
    explicit WCachePinGuard(DeviceState& d) noexcept : st(d) { ++st.wcache_pin_depth; }
    ~WCachePinGuard() { --st.wcache_pin_depth; }
};

struct StreamUseGuard {
    DeviceState& st;
    cudaStream_t s;
    ~StreamUseGuard() { st.record_stream_use(s); }
};

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    bool ok = true;

    explicit ScopedCudaDevice(int target_dev) noexcept {
        if (target_dev < 0) return;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            return;
        }
        if (prev != target_dev) {
            if (cudaSetDevice(target_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                return;
            }
            switched = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched) {
            (void) cudaSetDevice(prev);
        }
    }
};

bool resolve_device_id(int device, int& out_dev) noexcept {
    if (device >= 0) {
        if (device >= kMaxDevices) return false;
        out_dev = device;
        return true;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }
    out_dev = dev;
    return true;
}

// Heap-allocated per-device states so static destruction never calls CUDA/cuBLASLt after driver teardown.
std::atomic<DeviceState*> g_device_states[kMaxDevices];

DeviceState* device_state_if_exists(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    return g_device_states[dev].load(std::memory_order_acquire);
}

DeviceState* device_state(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    DeviceState* p = g_device_states[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    static std::mutex init_mu;
    std::lock_guard<std::mutex> lk(init_mu);
    p = g_device_states[dev].load(std::memory_order_relaxed);
    if (p == nullptr) {
        p = new (std::nothrow) DeviceState();
        if (p != nullptr) p->dev_id = dev;
        g_device_states[dev].store(p, std::memory_order_release);
    }
    return p;
}

// ============================================================================
// 2. cuBLASLt NVFP4 Descriptor, Heuristic Selection & GEMM Dispatch
// ============================================================================

bool dequant_weight_tile(int ggml_type, const void* w_base, int row0, int m_out, int n_in,
                         DeviceState& st, const uint8_t*& out_wq, const uint8_t*& out_wsf,
                         cudaStream_t s) noexcept {
    const int k_sc_pad16    = ((n_in / 16 + 3) / 4) * 4;
    const size_t w_fp4_need = static_cast<size_t>(m_out) * (static_cast<size_t>(n_in) >> 1);
    const size_t w_sf_need  = static_cast<size_t>(m_out) * static_cast<size_t>(k_sc_pad16);
    if (wcache_enabled() && w_base != nullptr) {
        const WCacheKey key{w_base, ggml_type, row0, m_out, n_in};
        auto it = st.wcache.find(key);
        if (it != st.wcache.end()) {
            out_wq  = it->second.fp4;
            out_wsf = it->second.sf;
            return true;
        }
        if (w_fp4_need <= kMaxWCacheBytes && w_sf_need <= kMaxWCacheBytes - w_fp4_need) {
            const size_t entry_bytes = w_fp4_need + w_sf_need;
            if (st.wcache_bytes <= kMaxWCacheBytes && entry_bytes <= kMaxWCacheBytes - st.wcache_bytes) {
                const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now().time_since_epoch())
                                           .count();
                if (!st.wcache_tight_active(now_ns)) {
                    size_t free_b = 0, total_b = 0;
                    const bool mem_ok = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
                    size_t free_avail = mem_ok ? strata::poly::sizing_free_bytes(free_b) : 0;
                    if (mem_ok && strata::poly::vram_cap_active()) {
                        free_avail = strata::poly::vram_cap_free_bytes(free_avail, st.dev_id);
                    }
                    if (mem_ok && free_avail >= kWCacheMinFreeBytes &&
                        entry_bytes <= free_avail - kWCacheMinFreeBytes) {
                        uint8_t* fp4 = nullptr;
                        uint8_t* sf = nullptr;
                        if (cudaMalloc(&fp4, w_fp4_need) == cudaSuccess &&
                            cudaMalloc(&sf, w_sf_need) == cudaSuccess) {
                            // Insert before launching so a host map allocation failure cannot leak an in-flight buffer.
                            bool inserted = false;
                            decltype(st.wcache)::iterator ins_it = st.wcache.end();
                            try {
                                auto res = st.wcache.emplace(key, WCacheEntry{fp4, sf, entry_bytes});
                                ins_it = res.first;
                                inserted = res.second;
                            } catch (...) {
                                inserted = false;
                            }
                            if (inserted) {
                                if (detail::launch_dequant_weight_nvfp4(
                                        ggml_type, w_base, row0, m_out, n_in, fp4, sf,
                                        k_sc_pad16, detail::kFixedGW, s)) {
                                    st.wcache_bytes += entry_bytes;
                                    st.sync_owned_bytes();
                                    st.wcache_tight_clear();
                                    out_wq  = fp4;
                                    out_wsf = sf;
                                    return true;
                                }
                                const bool sync_ok = (cudaStreamSynchronize(s) == cudaSuccess);
                                (void) cudaGetLastError();
                                st.wcache.erase(ins_it);
                                if (!sync_ok) {
                                    // Leave buffers unfreed if stream sync failed so no in-flight kernel can UAF.
                                    return false;
                                }
                            }
                        } else {
                            (void) cudaGetLastError();
                            st.wcache_tight_mark(now_ns);
                        }
                        if (sf != nullptr) (void) cudaFree(sf);
                        if (fp4 != nullptr) (void) cudaFree(fp4);
                        (void) cudaGetLastError();
                    } else {
                        if (!mem_ok) (void) cudaGetLastError();
                        st.wcache_tight_mark(now_ns);
                    }
                }
            }
        }
    }
    if (!st.ensure_buf(st.w_fp4, st.w_fp4_cap, w_fp4_need, s) ||
        !st.ensure_buf(st.w_sf,  st.w_sf_cap,  w_sf_need,  s)) {
        return false;
    }
    if (!detail::launch_dequant_weight_nvfp4(
            ggml_type, w_base, row0, m_out, n_in, st.w_fp4, st.w_sf, k_sc_pad16, detail::kFixedGW, s)) {
        return false;
    }
    out_wq  = st.w_fp4;
    out_wsf = st.w_sf;
    return true;
}

bool create_desc_and_layouts(int m_tok, int n_out, int k_in, int ldc, cudaDataType_t out_type,
                             const void* a_sf, const void* b_sf,
                             cublasLtMatmulDesc_t& desc,
                             cublasLtMatrixLayout_t& a_desc,
                             cublasLtMatrixLayout_t& b_desc,
                             cublasLtMatrixLayout_t& c_desc) noexcept {
    desc = nullptr;
    a_desc = b_desc = c_desc = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;

    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    const cudaDataType_t ab_type = CUDA_R_4F_E2M1;
    const int32_t sm = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    const bool ok =
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&a_desc, ab_type, k_in, n_out, k_in) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&b_desc, ab_type, k_in, m_tok, k_in) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&c_desc, out_type, n_out, m_tok, ldc) == CUBLAS_STATUS_SUCCESS;
    if (!ok) {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc)   cublasLtMatmulDescDestroy(desc);
        desc = nullptr;
        a_desc = b_desc = c_desc = nullptr;
    }
    return ok;
}

void destroy_desc_and_layouts(cublasLtMatmulDesc_t desc, cublasLtMatrixLayout_t a_desc,
                              cublasLtMatrixLayout_t b_desc, cublasLtMatrixLayout_t c_desc) noexcept {
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (desc)   cublasLtMatmulDescDestroy(desc);
}

bool probe_algo(DeviceState& st, int m_tok, int n_out, int k_in, int ldc, cudaDataType_t out_type,
                const void* d_w_q, const void* d_w_sf, const void* d_x_q, const void* d_x_sf,
                void* d_y_probe, void* ws_ptr, size_t ws_bytes,
                bool allow_timed_pick, cudaStream_t s, cublasLtMatmulAlgo_t& best_algo) noexcept {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    if (!create_desc_and_layouts(m_tok, n_out, k_in, ldc, out_type, d_w_sf, d_x_sf,
                                 desc, a_desc, b_desc, c_desc)) {
        return false;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
        return false;
    }
    (void) cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &ws_bytes, sizeof(ws_bytes));

    const bool no_streamk = nvfp4_no_streamk_enabled();
    constexpr int kMaxAlgosCap = 16;
    const int req_algos = no_streamk ? kMaxAlgosCap : 8;
    cublasLtMatmulHeuristicResult_t cand[kMaxAlgosCap];
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        st.lt, desc, a_desc, b_desc, c_desc, c_desc, pref, req_algos, cand, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
        return false;
    }

    int best_idx = -1;
    if (!allow_timed_pick || d_y_probe == nullptr || returned <= 1) {
        Nvfp4AlgoCand meta[kMaxAlgosCap];
        for (int i = 0; i < returned; ++i) {
            if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > ws_bytes) continue;
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(st.lt, desc, a_desc, b_desc, c_desc, c_desc, &cand[i].algo, &chk) ==
                    CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= ws_bytes) {
                meta[i].valid = true;
                meta[i].workspace_bytes = std::max(cand[i].workspaceSize, chk.workspaceSize);
                meta[i].splitk_num = no_streamk ? algo_splitk_num(cand[i].algo) : 1;
            }
        }
        best_idx = select_nvfp4_fallback_algo_index(meta, returned, ws_bytes, no_streamk);
        if (best_idx >= 0) best_algo = cand[best_idx].algo;
        destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
        return best_idx >= 0;
    }

    // Large prefill chunk: benchmark up to 6 non-Stream-K candidates (no_streamk),
    // or 2 representative candidates (default: 1 ws>0 + 1 ws==0).
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        if (e0) (void) cudaEventDestroy(e0);
        if (e1) (void) cudaEventDestroy(e1);
        (void) cudaGetLastError();
        destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
        return false;
    }

    constexpr int kSelIters = 1;
    const float alpha = 1.0f, beta = 0.0f;
    float best_ms = std::numeric_limits<float>::infinity();
    int timed_tested = 0;

    if (no_streamk) {
        Nvfp4AlgoCand meta[kMaxAlgosCap];
        for (int i = 0; i < returned; ++i) {
            if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > ws_bytes) continue;
            meta[i].valid = true;
            meta[i].workspace_bytes = cand[i].workspaceSize;
            meta[i].splitk_num = algo_splitk_num(cand[i].algo);
        }
        int order[kMaxAlgosCap];
        const int n_order = collect_nvfp4_no_streamk_timed_indices(meta, returned, ws_bytes, order, kMaxAlgosCap);
        constexpr int kMaxTimedNoStreamK = 6;
        for (int oi = 0; oi < n_order && timed_tested < kMaxTimedNoStreamK; ++oi) {
            const int i = order[oi];
            cublasStatus_t mst = cublasLtMatmul(st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
                                                d_y_probe, c_desc, d_y_probe, c_desc,
                                                &cand[i].algo, ws_ptr, ws_bytes, s);
            if (mst != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaEventRecord(e0, s) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            for (int it = 0; it < kSelIters; ++it) {
                mst = cublasLtMatmul(st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
                                     d_y_probe, c_desc, d_y_probe, c_desc,
                                     &cand[i].algo, ws_ptr, ws_bytes, s);
                if (mst != CUBLAS_STATUS_SUCCESS) break;
            }
            if (mst != CUBLAS_STATUS_SUCCESS ||
                cudaEventRecord(e1, s) != cudaSuccess ||
                cudaEventSynchronize(e1) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            ++timed_tested;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                best_algo = cand[i].algo;
                best_idx = i;
            }
        }
    } else {
        bool has_ws_pos = false;
        bool has_ws_zero = false;
        for (int i = 0; i < returned; ++i) {
            if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > ws_bytes) continue;
            if (cand[i].workspaceSize > 0u) has_ws_pos = true;
            else has_ws_zero = true;
        }
        const bool split_ws = has_ws_pos && has_ws_zero;
        constexpr int kMaxTimedAlgos = 2;
        bool tested_ws_pos = false;
        bool tested_ws_zero = false;
        for (int i = 0; i < returned && timed_tested < kMaxTimedAlgos; ++i) {
            if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > ws_bytes) continue;
            if (split_ws) {
                const bool is_ws_pos = cand[i].workspaceSize > 0u;
                if ((is_ws_pos && tested_ws_pos) || (!is_ws_pos && tested_ws_zero)) continue;
            }
            cublasStatus_t mst = cublasLtMatmul(st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
                                                d_y_probe, c_desc, d_y_probe, c_desc,
                                                &cand[i].algo, ws_ptr, ws_bytes, s);
            if (mst != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaEventRecord(e0, s) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            for (int it = 0; it < kSelIters; ++it) {
                mst = cublasLtMatmul(st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
                                     d_y_probe, c_desc, d_y_probe, c_desc,
                                     &cand[i].algo, ws_ptr, ws_bytes, s);
                if (mst != CUBLAS_STATUS_SUCCESS) break;
            }
            if (mst != CUBLAS_STATUS_SUCCESS ||
                cudaEventRecord(e1, s) != cudaSuccess ||
                cudaEventSynchronize(e1) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            ++timed_tested;
            if (cand[i].workspaceSize > 0u) tested_ws_pos = true;
            else tested_ws_zero = true;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                best_algo = cand[i].algo;
                best_idx = i;
            }
        }
    }
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
    destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
    return best_idx >= 0;
}

// Look up or populate cached algorithm for (m_tok, n_out, k_in, ldc_arg, out_mode, no_streamk).
// - kOutPrefF32: tries F32 (ldc = ldc_arg) then falls back to BF16 scratch (ldc = n_out).
// - kOutStrictBF16: probes ONLY BF16 directly into d_y_probe with ldc = ldc_arg (never allocates st.y_bf16).
bool resolve_algo(DeviceState& st, int m_tok, int n_out, int k_in, int ldc_arg, int out_mode,
                  const void* d_w_q, const void* d_w_sf, const void* d_x_q, const void* d_x_sf,
                  void* d_y_probe, bool allow_timed_pick, cudaStream_t s, CachedAlgo& out) noexcept {
    const uint8_t no_sk = nvfp4_no_streamk_enabled() ? uint8_t(1) : uint8_t(0);
    const AlgoKey key{m_tok, n_out, k_in, ldc_arg, out_mode, no_sk};
    auto it = st.algos.find(key);
    if (it != st.algos.end()) {
        out = it->second;
        return out.ok;
    }

    if (st.algos.size() >= kMaxCachedAlgos) {
        st.algos.clear();
    }

    CachedAlgo ca{};
    if (out_mode == kOutStrictBF16) {
        if (probe_algo(st, m_tok, n_out, k_in, ldc_arg, CUDA_R_16BF,
                       d_w_q, d_w_sf, d_x_q, d_x_sf,
                       d_y_probe, st.ws, st.ws_cap, allow_timed_pick, s, ca.algo)) {
            ca.ok = true;
            ca.out_type = CUDA_R_16BF;
        }
    } else {
        const cudaDataType_t order[2] = {CUDA_R_32F, CUDA_R_16BF};
        for (int oi = 0; oi < 2 && !ca.ok; ++oi) {
            const cudaDataType_t dt = order[oi];
            const int ldc_use = (dt == CUDA_R_32F) ? ldc_arg : n_out;
            void* y_probe = nullptr;
            if (dt == CUDA_R_32F) {
                // Never pass caller's `y` into probe_algo (preserves "no modification to y on failure" contract);
                // probe_algo picks ws == 0 deterministically for NVFP4 F32 with zero host syncs.
                y_probe = nullptr;
            } else {
                const size_t bf16_bytes = static_cast<size_t>(m_tok) * static_cast<size_t>(n_out) * sizeof(uint16_t);
                if (!st.ensure_buf(st.y_bf16, st.y_bf16_cap, bf16_bytes, s)) {
                    continue;
                }
                y_probe = st.y_bf16;
            }
            if (probe_algo(st, m_tok, n_out, k_in, ldc_use, dt, d_w_q, d_w_sf, d_x_q, d_x_sf,
                           y_probe, st.ws, st.ws_cap, allow_timed_pick, s, ca.algo)) {
                ca.ok = true;
                ca.out_type = dt;
            }
        }
    }

    // Never permanently cache failures (transient OOM/event/sync failures must remain retryable).
    if (ca.ok) {
        st.algos.emplace(key, ca);
    }
    out = ca;
    return out.ok;
}

bool exec_bf16_direct(DeviceState& st, const CachedAlgo& ca,
                      int m_tok, int m_out, int k_in, int ldc_full,
                      const uint8_t* d_w_q, const uint8_t* d_w_sf,
                      const uint8_t* d_x_q, const uint8_t* d_x_sf,
                      uint16_t* y_bf16_dst, float alpha_scale, cudaStream_t s) noexcept {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    if (!create_desc_and_layouts(m_tok, m_out, k_in, ldc_full, CUDA_R_16BF, d_w_sf, d_x_sf,
                                 desc, a_desc, b_desc, c_desc)) {
        return false;
    }
    const float alpha = alpha_scale;
    const float beta = 0.0f;
    const cublasStatus_t ms = cublasLtMatmul(
        st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
        y_bf16_dst, c_desc, y_bf16_dst, c_desc, &ca.algo, st.ws, st.ws_cap, s);
    destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
    return ms == CUBLAS_STATUS_SUCCESS;
}

bool exec_gemm(DeviceState& st, const CachedAlgo& ca,
               int m_tok, int rows_valid, int m_out, int k_in, int ldy_full,
               const uint8_t* d_w_q, const uint8_t* d_w_sf,
               const uint8_t* d_x_q, const uint8_t* d_x_sf,
               float* y_dst, float eff_scale, cudaStream_t s) noexcept {
    if (ca.out_type == CUDA_R_32F) {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
        if (!create_desc_and_layouts(m_tok, m_out, k_in, ldy_full, CUDA_R_32F, d_w_sf, d_x_sf,
                                     desc, a_desc, b_desc, c_desc)) {
            return false;
        }
        const float alpha = eff_scale;
        const float beta = 0.0f;
        const cublasStatus_t ms = cublasLtMatmul(
            st.lt, desc, &alpha, d_w_q, a_desc, d_x_q, b_desc, &beta,
            y_dst, c_desc, y_dst, c_desc, &ca.algo, st.ws, st.ws_cap, s);
        destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
        return ms == CUBLAS_STATUS_SUCCESS;
    }

    // BF16 output + coalesced BF16 -> FP32 epilogue (apply eff_scale inside FP32 accumulator before BF16 rounding).
    const size_t bf16_bytes = static_cast<size_t>(m_tok) * static_cast<size_t>(m_out) * sizeof(uint16_t);
    if (!st.ensure_buf(st.y_bf16, st.y_bf16_cap, bf16_bytes, s)) return false;

    if (!exec_bf16_direct(st, ca, m_tok, m_out, k_in, m_out,
                          d_w_q, d_w_sf, d_x_q, d_x_sf, st.y_bf16, eff_scale, s)) {
        return false;
    }
    return detail::launch_bf16_to_f32_scale(st.y_bf16, y_dst, rows_valid, m_out, ldy_full, 1.0f, s);
}

// Quantizes FP32 x[rows, n_in] into NVFP4 scratch (`st.x_fp4` + `st.x_sf`),
// skipping work when `same_x_epoch != 0` matches the cached entry (or external fused norm) on this device.
bool prepare_x_f32(DeviceState& st, const float* x, int n_in, int rows, void* stream,
                   uint64_t same_x_epoch, cudaStream_t s, float& out_gx,
                   size_t min_fp4_bytes = 0, size_t min_sf_bytes = 0) noexcept {
    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const int k_sc_pad16  = ((n_in / 16 + 3) / 4) * 4;
    const size_t x_row_b  = static_cast<size_t>(n_in) >> 1;

    const bool epoch_match =
        (same_x_epoch != 0 && st.x_cache_epoch == same_x_epoch) ||
        st.x_cache_external_any_epoch;
    const bool cache_hit =
        epoch_match &&
        st.x_fp4 != nullptr && st.x_sf != nullptr &&
        st.x_cache_ptr == x &&
        st.x_cache_rows == rows &&
        st.x_cache_cols == n_in &&
        st.x_cache_stream == stream;

    if (cache_hit) {
        if (st.x_cache_external_any_epoch) {
            st.x_cache_external_any_epoch = false;
            if (same_x_epoch != 0) st.x_cache_epoch = same_x_epoch;
        }
        out_gx = st.x_cache_gx;
        return true;
    }

    st.clear_x_cache();
    const size_t x_fp4_need = std::max(static_cast<size_t>(rows_pad16) * x_row_b, min_fp4_bytes);
    const size_t x_sf_need  = std::max(static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad16), min_sf_bytes);
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_need,  s)) {
        return false;
    }

    out_gx = detail::kFixedGX;
    if (!detail::launch_quant_f32_to_nvfp4(
            x, st.x_fp4, st.x_sf, rows, rows_pad16, rows_pad128, n_in, k_sc_pad16, out_gx, s)) {
        return false;
    }
    if (same_x_epoch != 0) {
        st.x_cache_epoch  = same_x_epoch;
        st.x_cache_ptr    = x;
        st.x_cache_rows   = rows;
        st.x_cache_cols   = n_in;
        st.x_cache_stream = stream;
        st.x_cache_gx     = out_gx;
    }
    return true;
}

// Shared core execution once (x_fp4, x_sf) is quantized for `rows` tokens of width `n_in`.
bool run_with_prepared_x_once(DeviceState& st, int ggml_type, const void* w, float* y,
                              int n_in, int n_out, int rows, float scale, float g_x,
                              cudaStream_t s, bool& out_can_retry_drop_wcache) noexcept {
    out_can_retry_drop_wcache = false;
    WCachePinGuard pin(st);

    const int k_sc_pad16 = ((n_in / 16 + 3) / 4) * 4;
    const size_t q_row_b = static_cast<size_t>(n_in) >> 1;
    const int rows_pad16 = (rows + 15) & ~15;
    const int main_rows  = ((rows & 15) == 0) ? rows : (rows & ~127);
    const int tail_rows  = rows - main_rows;
    const int tail_pad16 = (tail_rows > 0) ? ((tail_rows + 15) & ~15) : 0;

    // Choose weight tile height (multiple of 128) capped at 256 MiB W tile, shrinking if VRAM is tight.
    // When nvfp4_gu_tile_n > 0, strip-tile large N >= 16384 projections at m_tok >= 2048 so each dequantized
    // weight strip stays L2-resident between weight dequant and cublasLtMatmul.
    int tile_n = std::min(n_out, std::max(128, static_cast<int>((kMaxWFp4TileBytes / q_row_b) & ~size_t(127))));
    if (tile_n <= 0) tile_n = std::min(n_out, 128);
    const int gu_tile_cfg = nvfp4_gu_tile_n();
    const bool use_n_strip =
        gu_tile_cfg > 0 && rows_pad16 >= 2048 && n_out > gu_tile_cfg && n_out >= 16384 && (n_out % 128) == 0;
    if (use_n_strip) {
        tile_n = std::min(tile_n, gu_tile_cfg);
    }

    // Dequant tile 0 upfront so resolve_algo receives valid 256B-aligned (tile0_wq, tile0_wsf) without touching `y`.
    const uint8_t* tile0_wq = nullptr;
    const uint8_t* tile0_wsf = nullptr;
    if (!dequant_weight_tile(ggml_type, w, 0, tile_n, n_in, st, tile0_wq, tile0_wsf, s)) {
        tile_n = std::min(n_out, 128);
        if (!dequant_weight_tile(ggml_type, w, 0, tile_n, n_in, st, tile0_wq, tile0_wsf, s)) {
            out_can_retry_drop_wcache = st.has_wcache();
            return false;
        }
    }

    // Pre-verify all unique tile plans before modifying caller's `y` (guarantees atomic fallback on any error).
    const int rem_m = n_out % tile_n;
    const int unique_m[2] = {tile_n, rem_m};
    const int n_unique = (rem_m > 0) ? 2 : 1;

    CachedAlgo tail_algos[2]{};
    CachedAlgo main_algos[2]{};
    bool single_bf16_pass = false;

    // Helper: collapse an odd-row GEMM into ONE single GEMM of `m_tok = rows_pad16` (CUDA_R_16BF + epilogue),
    // eliminating all tail GEMM launches since bf16_to_f32_scale_kernel writes only `rows_valid = rows` to `y`.
    auto try_single_bf16_plan = [&]() -> bool {
        const size_t bf16_need = static_cast<size_t>(rows_pad16) * static_cast<size_t>(tile_n) * sizeof(uint16_t);
        if (!st.ensure_buf(st.y_bf16, st.y_bf16_cap, bf16_need, s)) return false;
        const bool want_timed_all =
            ((n_unique == 1 && tile_n == n_out) || use_n_strip) && timed_pick_eligible(rows_pad16, rows);
        for (int u = 0; u < n_unique; ++u) {
            const int m_out = unique_m[u];
            const bool want_timed = want_timed_all && (use_n_strip || u == 0);
            if (!resolve_algo(st, rows_pad16, m_out, n_in, m_out, kOutStrictBF16,
                              tile0_wq, tile0_wsf, st.x_fp4, st.x_sf,
                              st.y_bf16, want_timed, s, main_algos[u])) {
                return false;
            }
        }
        return true;
    };

    // On odd-row prompts (rows % 16 != 0), prefer ONE single BF16 GEMM + epilogue (zero tail GEMM).
    if (tail_rows > 0 && try_single_bf16_plan()) {
        single_bf16_pass = true;
    }

    const uint8_t* x_tail_fp4 = st.x_fp4 + static_cast<size_t>(main_rows) * q_row_b;
    const uint8_t* x_tail_sf  = st.x_sf  + (static_cast<size_t>(main_rows) >> 7) * (static_cast<size_t>(k_sc_pad16) >> 2) * 512u;

    if (!single_bf16_pass) {
        if (tail_rows > 0) {
            const size_t y_tail_need = static_cast<size_t>(tail_pad16) * static_cast<size_t>(tile_n) * sizeof(float);
            if (!st.ensure_buf(st.y_tail, st.y_tail_cap, y_tail_need, s)) {
                out_can_retry_drop_wcache = st.has_wcache();
                return false;
            }
            for (int u = 0; u < n_unique; ++u) {
                const int m_out = unique_m[u];
                if (!resolve_algo(st, tail_pad16, m_out, n_in, m_out, kOutPrefF32,
                                  tile0_wq, tile0_wsf, x_tail_fp4, x_tail_sf,
                                  st.y_tail, /*allow_timed_pick=*/false, s, tail_algos[u])) {
                    out_can_retry_drop_wcache = st.has_wcache();
                    return false;
                }
            }
        }

        const bool single_tile_timed =
            ((n_unique == 1 && tile_n == n_out) || use_n_strip) && timed_pick_eligible(main_rows, rows);
        for (int u = 0; u < n_unique; ++u) {
            const int m_out = unique_m[u];
            const bool want_timed = single_tile_timed && (use_n_strip || u == 0);
            if (!resolve_algo(st, main_rows, m_out, n_in, n_out, kOutPrefF32,
                              tile0_wq, tile0_wsf, st.x_fp4, st.x_sf,
                              nullptr, want_timed, s, main_algos[u])) {
                out_can_retry_drop_wcache = st.has_wcache();
                return false;
            }
        }

        if (tail_rows > 0) {
            bool all_bf16 = true;
            for (int u = 0; u < n_unique; ++u) {
                if (main_algos[u].out_type != CUDA_R_16BF) all_bf16 = false;
            }
            if (all_bf16 && try_single_bf16_plan()) {
                single_bf16_pass = true;
            }
        }
    }

    const float eff_scale = scale * detail::kFixedGW * g_x;

    // Execute tiled dequant + GEMM
    for (int row0 = 0; row0 < n_out; row0 += tile_n) {
        const int m_out = std::min(tile_n, n_out - row0);
        const int u = (m_out == tile_n) ? 0 : 1;

        const uint8_t* wq = nullptr;
        const uint8_t* wsf = nullptr;
        if (row0 == 0) {
            wq  = tile0_wq;
            wsf = tile0_wsf;
        } else if (!dequant_weight_tile(ggml_type, w, row0, m_out, n_in, st, wq, wsf, s)) {
            return false;
        }

        if (single_bf16_pass) {
            if (!exec_gemm(st, main_algos[u], rows_pad16, rows, m_out, n_in, n_out,
                           wq, wsf, st.x_fp4, st.x_sf, y + row0, eff_scale, s)) {
                return false;
            }
            continue;
        }

        if (!exec_gemm(st, main_algos[u], main_rows, main_rows, m_out, n_in, n_out,
                       wq, wsf, st.x_fp4, st.x_sf, y + row0, eff_scale, s)) {
            return false;
        }

        if (tail_rows > 0) {
            if (tail_algos[u].out_type == CUDA_R_16BF) {
                if (!exec_gemm(st, tail_algos[u], tail_pad16, tail_rows, m_out, n_in, n_out,
                               wq, wsf, x_tail_fp4, x_tail_sf,
                               y + static_cast<size_t>(main_rows) * static_cast<size_t>(n_out) + row0, eff_scale, s)) {
                    return false;
                }
            } else {
                if (!exec_gemm(st, tail_algos[u], tail_pad16, tail_rows, m_out, n_in, m_out,
                               wq, wsf, x_tail_fp4, x_tail_sf, st.y_tail, eff_scale, s)) {
                    return false;
                }
                float* y_tail_dst = y + static_cast<size_t>(main_rows) * static_cast<size_t>(n_out) + row0;
                cudaError_t ce = cudaSuccess;
                if (m_out == n_out) {
                    ce = cudaMemcpyAsync(y_tail_dst, st.y_tail,
                                         static_cast<size_t>(tail_rows) * static_cast<size_t>(m_out) * sizeof(float),
                                         cudaMemcpyDeviceToDevice, s);
                } else {
                    ce = cudaMemcpy2DAsync(y_tail_dst, static_cast<size_t>(n_out) * sizeof(float),
                                           st.y_tail,  static_cast<size_t>(m_out) * sizeof(float),
                                           static_cast<size_t>(m_out) * sizeof(float),
                                           static_cast<size_t>(tail_rows),
                                           cudaMemcpyDeviceToDevice, s);
                }
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
    }

    return true;
}

bool run_with_prepared_x(DeviceState& st, int ggml_type, const void* w, float* y,
                         int n_in, int n_out, int rows, float scale, float g_x, cudaStream_t s) noexcept {
    bool can_retry = false;
    if (run_with_prepared_x_once(st, ggml_type, w, y, n_in, n_out, rows, scale, g_x, s, can_retry)) {
        return true;
    }
    if (can_retry && st.drop_wcache_for_alloc(s)) {
        bool unused = false;
        return run_with_prepared_x_once(st, ggml_type, w, y, n_in, n_out, rows, scale, g_x, s, unused);
    }
    return false;
}

bool run_ffn_swiglu_gu_once(DeviceState& st,
                            int gate_type, const void* w_gate, float gate_scale,
                            int up_type, const void* w_up, float up_scale,
                            uint16_t* g_bf16, uint16_t* u_bf16,
                            int n_in, int n_ff, int rows, int rows_pad16,
                            float g_x_in, cudaStream_t s,
                            bool& out_can_retry_drop_wcache) noexcept {
    out_can_retry_drop_wcache = false;
    WCachePinGuard pin(st);
    const size_t w_in_row_b = static_cast<size_t>(n_in) >> 1;
    int tile_gu = std::min(n_ff, std::max(128, static_cast<int>((kMaxWFp4TileBytes / w_in_row_b) & ~size_t(127))));
    if (tile_gu <= 0) tile_gu = std::min(n_ff, 128);
    const int gu_tile_cfg = nvfp4_gu_tile_n();
    const bool use_gu_strip =
        gu_tile_cfg > 0 && rows_pad16 >= 2048 && n_ff > gu_tile_cfg && n_ff >= 16384 && (n_ff % 128) == 0;
    if (use_gu_strip) {
        tile_gu = std::min(tile_gu, gu_tile_cfg);
    }

    const uint8_t* gate0_wq = nullptr;
    const uint8_t* gate0_wsf = nullptr;
    if (!dequant_weight_tile(gate_type, w_gate, 0, tile_gu, n_in, st, gate0_wq, gate0_wsf, s)) {
        tile_gu = std::min(n_ff, 128);
        if (!dequant_weight_tile(gate_type, w_gate, 0, tile_gu, n_in, st, gate0_wq, gate0_wsf, s)) {
            out_can_retry_drop_wcache = st.has_wcache();
            return false;
        }
    }

    const int rem_gu = n_ff % tile_gu;
    const int unique_gu[2] = {tile_gu, rem_gu};
    const int n_unique_gu = (rem_gu > 0) ? 2 : 1;
    CachedAlgo gu_algos[2]{};

    const bool want_timed_gu =
        ((n_unique_gu == 1 && tile_gu == n_ff) || use_gu_strip) && timed_pick_eligible(rows_pad16, rows);
    for (int u = 0; u < n_unique_gu; ++u) {
        const int m_out = unique_gu[u];
        const bool want_timed = want_timed_gu && (use_gu_strip || u == 0);
        if (!resolve_algo(st, rows_pad16, m_out, n_in, n_ff, kOutStrictBF16,
                          gate0_wq, gate0_wsf, st.x_fp4, st.x_sf,
                          g_bf16, want_timed, s, gu_algos[u])) {
            out_can_retry_drop_wcache = st.has_wcache();
            return false;
        }
    }

    // Execute gate -> g_bf16 [rows_pad16, n_ff]
    const float alpha_g = gate_scale * detail::kFixedGW * g_x_in;
    for (int row0 = 0; row0 < n_ff; row0 += tile_gu) {
        const int m_out = std::min(tile_gu, n_ff - row0);
        const int u = (m_out == tile_gu) ? 0 : 1;
        const uint8_t* wq = nullptr;
        const uint8_t* wsf = nullptr;
        if (row0 == 0) {
            wq  = gate0_wq;
            wsf = gate0_wsf;
        } else if (!dequant_weight_tile(gate_type, w_gate, row0, m_out, n_in, st, wq, wsf, s)) {
            out_can_retry_drop_wcache = st.has_wcache();
            return false;
        }
        if (!exec_bf16_direct(st, gu_algos[u], rows_pad16, m_out, n_in, n_ff,
                              wq, wsf, st.x_fp4, st.x_sf, g_bf16 + row0, alpha_g, s)) {
            return false;
        }
    }

    // Execute up -> u_bf16 [rows_pad16, n_ff] (reusing identical quantized st.x_fp4 / st.x_sf)
    const float alpha_u = up_scale * detail::kFixedGW * g_x_in;
    for (int row0 = 0; row0 < n_ff; row0 += tile_gu) {
        const int m_out = std::min(tile_gu, n_ff - row0);
        const int u = (m_out == tile_gu) ? 0 : 1;
        const uint8_t* wq = nullptr;
        const uint8_t* wsf = nullptr;
        if (!dequant_weight_tile(up_type, w_up, row0, m_out, n_in, st, wq, wsf, s)) {
            out_can_retry_drop_wcache = st.has_wcache();
            return false;
        }
        if (!exec_bf16_direct(st, gu_algos[u], rows_pad16, m_out, n_in, n_ff,
                              wq, wsf, st.x_fp4, st.x_sf, u_bf16 + row0, alpha_u, s)) {
            return false;
        }
    }
    return true;
}

}  // namespace

// ============================================================================
// 3. Public API (CUDA >= 12.8 cuBLASLt Dynamic NVFP4 Prefill)
// ============================================================================

bool device_supported() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }
    int cached = g_dev_sm120[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        int major = 0;
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            major >= 12 &&
            cublasLtGetVersion() >= 120800u;
        if (!ok) (void) cudaGetLastError();
        cached = ok ? 1 : -1;
        g_dev_sm120[dev].store(cached, std::memory_order_release);
    }
    return cached > 0;
}

int nvfp4_mode() noexcept {
    if (!device_supported()) return 0;
    const int ov = g_nvfp4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0 ? 1 : 0;
    static const int env_mode = strata::poly::env::env_tri("STRATA_POLY_NVFP4_PREFILL");
    if (env_mode >= 0) return env_mode;
    return STRATA_CUDA_TIER_INT("nvfp4_prefill_mode", 0) > 0 ? 1 : 0;
}

bool enabled() noexcept { return device_supported() && nvfp4_mode() > 0; }

void set_nvfp4_override(int mode) noexcept { g_nvfp4_override.store(mode, std::memory_order_relaxed); }

bool keep_scratch_enabled() noexcept {
    const int ov = g_keep_scratch_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return STRATA_CUDA_TIER_BOOL("nvfp4_keep_scratch");
}

void set_keep_scratch_override(int mode) noexcept {
    g_keep_scratch_override.store(mode, std::memory_order_relaxed);
}

bool nvfp4_no_streamk_enabled() noexcept {
    const int ov = g_nvfp4_no_streamk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return STRATA_CUDA_TIER_BOOL("nvfp4_no_streamk");
}

void set_nvfp4_no_streamk_override(int mode) noexcept {
    g_nvfp4_no_streamk_override.store(mode, std::memory_order_relaxed);
}

int nvfp4_gu_tile_n() noexcept {
    const int ov = g_nvfp4_gu_tile_n_override.load(std::memory_order_relaxed);
    const int raw = (ov >= 0) ? ov : STRATA_CUDA_TIER_INT("nvfp4_gu_tile_n", 0);
    return (raw >= 1024 && (raw % 128) == 0) ? raw : 0;
}

void set_nvfp4_gu_tile_n_override(int tile_n) noexcept {
    g_nvfp4_gu_tile_n_override.store(tile_n, std::memory_order_relaxed);
}

int nvfp4_min_rows() noexcept {
    const int ov = g_nvfp4_min_rows_override.load(std::memory_order_relaxed);
    const int raw = (ov >= 0) ? ov : STRATA_CUDA_TIER_INT("nvfp4_min_rows", 0);
    return raw <= 0 ? 256 : std::clamp(raw, 128, 256);
}

void set_nvfp4_min_rows_override(int min_rows) noexcept {
    g_nvfp4_min_rows_override.store(min_rows, std::memory_order_relaxed);
}

bool fuse_norm_enabled() noexcept {
    const int ov = g_fuse_norm_override.load(std::memory_order_relaxed);
    return (ov >= 0) ? (ov != 0) : true;
}

void set_fuse_norm_override(int mode) noexcept {
    g_fuse_norm_override.store(mode, std::memory_order_relaxed);
}

bool takes(int ggml_type, int n_in, int n_out, int rows) noexcept {
    if (rows < 128 || n_in < 512 || n_out < 256) return false;
    if (!detail::type_supported(ggml_type)) return false;
    if ((n_in % 256) != 0 || (n_out % 128) != 0) return false;
    if (!enabled()) return false;
    return rows >= nvfp4_min_rows();
}

bool preallocate(int max_rows, const PreallocProj* projs, size_t n_projs, void* stream) noexcept {
    constexpr int kMaxPreallocDim = 1 << 20;
    if (!enabled() || !projs || n_projs == 0) return false;
    if (max_rows < nvfp4_min_rows() || max_rows > kMaxPreallocDim) return false;
    for (size_t i = 0; i < n_projs; ++i) {
        if (projs[i].n_in < 512 || projs[i].n_in > kMaxPreallocDim ||
            projs[i].n_out < 256 || projs[i].n_out > kMaxPreallocDim) {
            return false;
        }
    }
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;

    const int rows_pad16  = (max_rows + 15) & ~15;
    const int rows_pad128 = (max_rows + 127) & ~127;

    auto calc_tile_n = [](int n_out, size_t row_b) noexcept -> int {
        const int tn = std::min(n_out, std::max(128, static_cast<int>((kMaxWFp4TileBytes / row_b) & ~size_t(127))));
        return tn > 0 ? tn : std::min(n_out, 128);
    };

    size_t x_fp4_raw  = 0;
    size_t x_sf_raw   = 0;
    size_t w_fp4_raw  = 0;
    size_t w_sf_raw   = 0;
    size_t y_bf16_raw = 0;

    for (size_t i = 0; i < n_projs; ++i) {
        const int k_in     = (projs[i].n_in  + 255) & ~255;
        const int n_out    = (projs[i].n_out + 127) & ~127;
        const size_t row_b = static_cast<size_t>(k_in) >> 1;
        const int k_sc_pad = ((k_in / 16 + 3) / 4) * 4;
        const int tile_n   = calc_tile_n(n_out, row_b);
        x_fp4_raw = std::max(x_fp4_raw, static_cast<size_t>(rows_pad16) * row_b);
        x_sf_raw  = std::max(x_sf_raw,  static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad));
        w_fp4_raw = std::max(w_fp4_raw, static_cast<size_t>(tile_n) * row_b);
        w_sf_raw  = std::max(w_sf_raw,  static_cast<size_t>(tile_n) * static_cast<size_t>(k_sc_pad));
        if (projs[i].uses_y_bf16) {
            y_bf16_raw = std::max(y_bf16_raw,
                                  static_cast<size_t>(rows_pad16) * static_cast<size_t>(tile_n) * sizeof(uint16_t));
        }
    }

    auto align64k = [](size_t n) noexcept -> size_t { return n > 0 ? ((n + 65535u) & ~size_t(65535u)) : 0; };

    const size_t ws_need     = align64k(kWorkspaceBytes);
    const size_t x_fp4_need  = align64k(x_fp4_raw);
    const size_t x_sf_need   = align64k(x_sf_raw);
    const size_t w_fp4_need  = align64k(w_fp4_raw);
    const size_t w_sf_need   = align64k(w_sf_raw);
    const size_t y_bf16_need = align64k(y_bf16_raw);

    const bool need_ws     = (st.ws == nullptr || st.ws_cap < ws_need);
    const bool need_x_fp4  = (x_fp4_need > 0 && (st.x_fp4 == nullptr || st.x_fp4_cap < x_fp4_need));
    const bool need_x_sf   = (x_sf_need > 0 && (st.x_sf == nullptr || st.x_sf_cap < x_sf_need));
    const bool need_w_fp4  = (w_fp4_need > 0 && (st.w_fp4 == nullptr || st.w_fp4_cap < w_fp4_need));
    const bool need_w_sf   = (w_sf_need > 0 && (st.w_sf == nullptr || st.w_sf_cap < w_sf_need));
    const bool need_y_bf16 = (y_bf16_need > 0 && (st.y_bf16 == nullptr || st.y_bf16_cap < y_bf16_need));

    size_t total_needed = 0;
    if (need_ws)     total_needed += ws_need;
    if (need_x_fp4)  total_needed += x_fp4_need;
    if (need_x_sf)   total_needed += x_sf_need;
    if (need_w_fp4)  total_needed += w_fp4_need;
    if (need_w_sf)   total_needed += w_sf_need;
    if (need_y_bf16) total_needed += y_bf16_need;
    if (total_needed == 0) return true;

    const size_t headroom =
        (keep_scratch_enabled() && !keep_scratch_explicit_on()) ? kAutoKeepScratchHeadroomBytes : kVramHeadroomBytes;
    size_t free_b = 0, total_b = 0;
    size_t free_avail = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        (free_avail = strata::poly::vram_cap_free_bytes(strata::poly::sizing_free_bytes(free_b), dev)) < headroom ||
        total_needed > free_avail - headroom) {
        (void) cudaGetLastError();
        return false;
    }

    const bool any_replace =
        (need_ws && st.ws != nullptr) || (need_x_fp4 && st.x_fp4 != nullptr) ||
        (need_x_sf && st.x_sf != nullptr) || (need_w_fp4 && st.w_fp4 != nullptr) ||
        (need_w_sf && st.w_sf != nullptr) || (need_y_bf16 && st.y_bf16 != nullptr);
    if (any_replace) {
        if (!st.sync_last_use() || cudaStreamSynchronize(s) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    void* new_ws     = nullptr;
    void* new_x_fp4  = nullptr;
    void* new_x_sf   = nullptr;
    void* new_w_fp4  = nullptr;
    void* new_w_sf   = nullptr;
    void* new_y_bf16 = nullptr;

    auto try_alloc = [](bool need, void*& dst, size_t bytes) noexcept -> bool {
        if (!need) return true;
        return cudaMalloc(&dst, bytes) == cudaSuccess;
    };
    const bool ok =
        try_alloc(need_ws,     new_ws,     ws_need) &&
        try_alloc(need_x_fp4,  new_x_fp4,  x_fp4_need) &&
        try_alloc(need_x_sf,   new_x_sf,   x_sf_need) &&
        try_alloc(need_w_fp4,  new_w_fp4,  w_fp4_need) &&
        try_alloc(need_w_sf,   new_w_sf,   w_sf_need) &&
        try_alloc(need_y_bf16, new_y_bf16, y_bf16_need);
    if (!ok) {
        auto drop_tmp = [](void*& p) noexcept {
            if (p != nullptr) {
                (void) cudaFree(p);
                p = nullptr;
            }
        };
        drop_tmp(new_y_bf16);
        drop_tmp(new_w_sf);
        drop_tmp(new_w_fp4);
        drop_tmp(new_x_sf);
        drop_tmp(new_x_fp4);
        drop_tmp(new_ws);
        (void) cudaGetLastError();
        return false;
    }

    if (need_x_fp4 || need_x_sf) {
        st.clear_x_cache();
    }
    auto commit = [](bool need, auto*& ptr, size_t& cap, void* next_p, size_t next_cap) noexcept {
        if (!need) return;
        if (ptr != nullptr) (void) cudaFree(ptr);
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(next_p);
        cap = next_cap;
    };
    commit(need_ws,     st.ws,     st.ws_cap,     new_ws,     ws_need);
    commit(need_x_fp4,  st.x_fp4,  st.x_fp4_cap,  new_x_fp4,  x_fp4_need);
    commit(need_x_sf,   st.x_sf,   st.x_sf_cap,   new_x_sf,   x_sf_need);
    commit(need_w_fp4,  st.w_fp4,  st.w_fp4_cap,  new_w_fp4,  w_fp4_need);
    commit(need_w_sf,   st.w_sf,   st.w_sf_cap,   new_w_sf,   w_sf_need);
    commit(need_y_bf16, st.y_bf16, st.y_bf16_cap, new_y_bf16, y_bf16_need);
    st.sync_owned_bytes();
    return true;
}

bool preallocate(int max_rows, int max_in, int max_out, void* stream) noexcept {
    const PreallocProj proj{max_in, max_out, true};
    return preallocate(max_rows, &proj, 1, stream);
}

void warm(void* stream) noexcept {
    if (!enabled()) return;
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    DeviceState* stp = device_state(dev);
    if (!stp) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (st.warmed) return;
    if (!st.init_lt() || !st.wait_other_stream(s)) return;

    // Tiny temporary slab (M=N=K=256, ~1.04 MiB) + 4 MiB workspace, freed before return so decode pays 0 bytes VRAM.
    constexpr int kDim = 256;
    constexpr int kScPad16 = 16;  // ((256/16 + 3)/4) * 4 = 16
    constexpr size_t kOffWFp4   = 36864u;   // 256 * 144 (Q4_K), 256B aligned
    constexpr size_t kOffWSf    = 102400u;  // + 65536
    constexpr size_t kOffXF32   = 106496u;  // + 4096 (UE4M3 4 KiB)
    constexpr size_t kOffXFp4   = 368640u;  // + 262144
    constexpr size_t kOffXSf    = 434176u;  // + 65536
    constexpr size_t kOffGBf16  = 438272u;  // + 4096
    constexpr size_t kOffUBf16  = 569344u;  // + 131072
    constexpr size_t kOffYF32   = 700416u;  // + 131072
    constexpr size_t kOffYBf16  = 962560u;  // + 262144
    constexpr size_t kSlabBytes = 1093632u; // + 131072 (~1.04 MiB)
    constexpr size_t kWarmWsBytes = size_t(4) << 20;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        strata::poly::vram_cap_free_bytes(strata::poly::sizing_free_bytes(free_b), dev) <
            kSlabBytes + kWarmWsBytes + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return;
    }

    uint8_t* slab = nullptr;
    void* tmp_ws = nullptr;
    if (cudaMalloc(&slab, kSlabBytes) != cudaSuccess || cudaMalloc(&tmp_ws, kWarmWsBytes) != cudaSuccess) {
        if (tmp_ws) (void) cudaFree(tmp_ws);
        if (slab) (void) cudaFree(slab);
        (void) cudaGetLastError();
        return;
    }

    bool warm_sync_ok = true;
    if (cudaMemsetAsync(slab, 0, kSlabBytes, s) == cudaSuccess) {
        uint8_t* w_q4k   = slab;
        uint8_t* w_q     = slab + kOffWFp4;
        uint8_t* w_sf    = slab + kOffWSf;
        float*   x_f32   = reinterpret_cast<float*>(slab + kOffXF32);
        uint8_t* x_q     = slab + kOffXFp4;
        uint8_t* x_sf    = slab + kOffXSf;
        uint16_t* g_bf16 = reinterpret_cast<uint16_t*>(slab + kOffGBf16);
        uint16_t* u_bf16 = reinterpret_cast<uint16_t*>(slab + kOffUBf16);
        float*   y_f32   = reinterpret_cast<float*>(slab + kOffYF32);
        uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(slab + kOffYBf16);
        const float alpha = 1.0f, beta = 0.0f;

        (void) detail::launch_dequant_weight_nvfp4(
            detail::kTypeQ4_K, w_q4k, 0, kDim, kDim, w_q, w_sf, kScPad16, detail::kFixedGW, s);
        (void) detail::launch_quant_f32_to_nvfp4(
            x_f32, x_q, x_sf, kDim, kDim, kDim, kDim, kScPad16, detail::kFixedGX, s);
        (void) detail::launch_swiglu_bf16_to_nvfp4(
            g_bf16, u_bf16, x_q, x_sf, kDim, kDim, kDim, kDim, kScPad16, detail::kFixedGX, s);
        (void) detail::launch_bf16_to_f32_scale(y_bf16, y_f32, kDim, kDim, kDim, 1.0f, s);

        for (cudaDataType_t dt : {CUDA_R_32F, CUDA_R_16BF}) {
            cublasLtMatmulAlgo_t algo{};
            void* y_ptr = (dt == CUDA_R_32F) ? static_cast<void*>(y_f32) : static_cast<void*>(y_bf16);
            if (probe_algo(st, kDim, kDim, kDim, kDim, dt, w_q, w_sf, x_q, x_sf,
                           y_ptr, tmp_ws, kWarmWsBytes, /*allow_timed_pick=*/false, s, algo)) {
                cublasLtMatmulDesc_t desc = nullptr;
                cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
                if (create_desc_and_layouts(kDim, kDim, kDim, kDim, dt, w_sf, x_sf,
                                            desc, a_desc, b_desc, c_desc)) {
                    (void) cublasLtMatmul(st.lt, desc, &alpha, w_q, a_desc, x_q, b_desc, &beta,
                                          y_ptr, c_desc, y_ptr, c_desc, &algo, tmp_ws, kWarmWsBytes, s);
                    destroy_desc_and_layouts(desc, a_desc, b_desc, c_desc);
                }
            }
        }
        st.warmed = true;
        warm_sync_ok = (cudaStreamSynchronize(s) == cudaSuccess);
    }

    if (warm_sync_ok) {
        (void) cudaFree(tmp_ws);
        (void) cudaFree(slab);
    }
    (void) cudaGetLastError();
}

bool run(int ggml_type, const void* w, const float* x, float* y,
         int n_in, int n_out, int rows, void* stream,
         uint64_t same_x_epoch, float scale) {
    if (!w || !x || !y || (reinterpret_cast<uintptr_t>(y) & 15u) != 0u ||
        !takes(ggml_type, n_in, n_out, rows)) {
        return false;
    }
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;
    StreamUseGuard use_guard{st, s};
    if (!st.ensure_workspace(s)) return false;
    float g_x = detail::kFixedGX;
    if (!prepare_x_f32(st, x, n_in, rows, stream, same_x_epoch, s, g_x)) return false;
    return run_with_prepared_x(st, ggml_type, w, y, n_in, n_out, rows, scale, g_x, s);
}

bool run_ffn_swiglu(int gate_type, const void* w_gate, float gate_scale,
                    int up_type,   const void* w_up,   float up_scale,
                    int down_type, const void* w_down, float down_scale,
                    const float* x, void* g_scratch, size_t g_bytes,
                    void* u_scratch, size_t u_bytes, float* y,
                    int n_in, int n_ff, int n_out, int rows,
                    void* stream, uint64_t same_x_epoch) {
    if (!w_gate || !w_up || !w_down || !x || !g_scratch || !u_scratch || !y ||
        g_scratch == u_scratch ||
        (reinterpret_cast<uintptr_t>(g_scratch) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(u_scratch) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(y) & 15u) != 0u ||
        !takes(gate_type, n_in, n_ff, rows) ||
        !takes(up_type,   n_in, n_ff, rows) ||
        !takes(down_type, n_ff, n_out, rows)) {
        return false;
    }

    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const size_t gu_bf16_need = static_cast<size_t>(rows_pad16) * static_cast<size_t>(n_ff) * sizeof(uint16_t);
    if (g_bytes < gu_bf16_need || u_bytes < gu_bf16_need) return false;

    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;
    StreamUseGuard use_guard{st, s};
    if (!st.ensure_workspace(s)) return false;

    const int k_sc_pad_ff      = ((n_ff / 16 + 3) / 4) * 4;
    const size_t x_ff_row_b    = static_cast<size_t>(n_ff) >> 1;
    const size_t x_fp4_ff_need = static_cast<size_t>(rows_pad16) * x_ff_row_b;
    const size_t x_sf_ff_need  = static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad_ff);

    // 1) Quantize x once (or reuse SameX cache), pre-sizing x_fp4/x_sf for n_ff on miss to avoid layer-0 realloc sync.
    float g_x_in = detail::kFixedGX;
    if (!prepare_x_f32(st, x, n_in, rows, stream, same_x_epoch, s, g_x_in, x_fp4_ff_need, x_sf_ff_need)) {
        return false;
    }

    // 2) Plan & run gate/up CUDA_R_16BF single-pass GEMMs (m_tok = rows_pad16, ldc = n_ff, zero tail GEMM).
    // g_bf16/u_bf16 are caller scratch overwritten on retry/fallback; y is untouched until step 4.
    uint16_t* g_bf16 = static_cast<uint16_t*>(g_scratch);
    uint16_t* u_bf16 = static_cast<uint16_t*>(u_scratch);
    bool can_retry_gu = false;
    if (!run_ffn_swiglu_gu_once(st, gate_type, w_gate, gate_scale, up_type, w_up, up_scale,
                                g_bf16, u_bf16, n_in, n_ff, rows, rows_pad16, g_x_in, s, can_retry_gu)) {
        if (!can_retry_gu || !st.drop_wcache_for_alloc(s)) return false;
        bool unused = false;
        if (!run_ffn_swiglu_gu_once(st, gate_type, w_gate, gate_scale, up_type, w_up, up_scale,
                                    g_bf16, u_bf16, n_in, n_ff, rows, rows_pad16, g_x_in, s, unused)) {
            return false;
        }
    }

    // 3) Fused BF16 SwiGLU(g_bf16, u_bf16) -> NVFP4 (overwrites x_fp4/x_sf).
    st.clear_x_cache();
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_ff_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_ff_need,  s)) {
        return false;
    }

    const float g_x_ff = detail::kFixedGXSwiglu;
    if (!detail::launch_swiglu_bf16_to_nvfp4(
            g_bf16, u_bf16, st.x_fp4, st.x_sf, rows, rows_pad16, rows_pad128, n_ff, k_sc_pad_ff, g_x_ff, s)) {
        return false;
    }

    // 4) Down-projection into FP32 `y`.
    return run_with_prepared_x(st, down_type, w_down, y, n_ff, n_out, rows, down_scale, g_x_ff, s);
}

bool run_swiglu_down(int ggml_type, const void* w_down, const float* gate, const float* up,
                     float* y, int n_ff, int n_embd, int rows, void* stream, float scale) {
    if (!w_down || !gate || !up || !y || (reinterpret_cast<uintptr_t>(y) & 15u) != 0u ||
        !takes(ggml_type, n_ff, n_embd, rows)) {
        return false;
    }
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;
    StreamUseGuard use_guard{st, s};
    if (!st.ensure_workspace(s)) return false;

    // Overwrites x_fp4/x_sf with silu(gate) * up -> invalidate any cached SameX input.
    st.clear_x_cache();

    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const int k_sc_pad16  = ((n_ff / 16 + 3) / 4) * 4;
    const size_t x_fp4_need = static_cast<size_t>(rows_pad16) * (static_cast<size_t>(n_ff) >> 1);
    const size_t x_sf_need  = static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad16);
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_need,  s)) {
        return false;
    }

    const float g_x = detail::kFixedGXSwiglu;
    if (!detail::launch_swiglu_f32_to_nvfp4(
            gate, up, st.x_fp4, st.x_sf, rows, rows_pad16, rows_pad128, n_ff, k_sc_pad16, g_x, s)) {
        return false;
    }
    return run_with_prepared_x(st, ggml_type, w_down, y, n_ff, n_embd, rows, scale, g_x, s);
}

void invalidate_x_cache() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    DeviceState* stp = device_state_if_exists(dev);
    if (!stp) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    stp->clear_x_cache();
}

void release_scratch(int device) noexcept {
    int dev = 0;
    if (!resolve_device_id(device, dev)) return;
    DeviceState* stp = device_state_if_exists(dev);
    if (!stp) return;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    stp->clear_x_cache();
    const bool has_sc = stp->has_scratch();
    const bool has_wc = stp->has_wcache();
    if (has_sc || has_wc) {
        bool should_keep = keep_scratch_enabled();
        bool drop_wcache_now = has_wc && (!wcache_enabled() || !should_keep);
        const bool want_sc_probe = should_keep && !keep_scratch_explicit_on();
        // Always probe live free VRAM for resident wcache (no 5s throttle) so end_read() OOM retries drop it promptly.
        const bool need_wc_check = has_wc && !drop_wcache_now;
        int64_t now_ns = 0;
        bool need_sc_check = false;
        if (want_sc_probe) {
            now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
            need_sc_check = !stp->keep_scratch_throttle.can_skip_check(now_ns);
        }
        if (need_sc_check || need_wc_check) {
            size_t free_b = 0, total_b = 0;
            const bool mem_ok = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            const size_t free_avail =
                mem_ok ? strata::poly::vram_cap_free_bytes(strata::poly::sizing_free_bytes(free_b), dev) : 0;
            if (!mem_ok) (void) cudaGetLastError();
            if (want_sc_probe && (need_sc_check || need_wc_check)) {
                const bool sc_healthy = mem_ok && free_avail >= kAutoKeepScratchHeadroomBytes;
                if (!sc_healthy) should_keep = false;
                stp->keep_scratch_throttle.record_check(now_ns, sc_healthy);
            }
            if (need_wc_check) {
                const bool wc_healthy = mem_ok && free_avail >= kWCacheDropFreeBytes;
                if (!wc_healthy) drop_wcache_now = true;
            }
        }
        if (!should_keep) {
            stp->free_all_scratch();
        } else if (drop_wcache_now) {
            stp->clear_wcache();
        }
    }
}

void force_release_scratch(int device) noexcept {
    int dev = 0;
    if (!resolve_device_id(device, dev)) return;
    DeviceState* stp = device_state_if_exists(dev);
    if (!stp) return;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    stp->clear_x_cache();
    stp->free_all_scratch();
    stp->keep_scratch_throttle.reset();
}

void release_all(int device) noexcept {
    int dev = 0;
    if (!resolve_device_id(device, dev)) return;
    DeviceState* stp = device_state_if_exists(dev);
    if (!stp) return;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    stp->free_all_on_teardown();
}

size_t scratch_bytes(int device) noexcept {
    int dev = 0;
    if (!resolve_device_id(device, dev)) return 0;
    return g_nvfp4_scratch_bytes[dev].load(std::memory_order_acquire);
}

bool can_fuse_norm_nvfp4(uint32_t next_w_type, int rows, int n_in, int n_out) noexcept {
    if (!fuse_norm_enabled()) return false;
    if (n_in < 512 || n_in > 8192 || (n_in % 256) != 0) return false;
    return takes(static_cast<int>(next_w_type), n_in, n_out, rows);
}

bool prepare_external_x_nvfp4(int device, int rows, int k, float x_cap,
                              uint8_t** out_x_fp4, uint8_t** out_x_sf, int* out_k_sc_pad,
                              void* stream) noexcept {
    (void) x_cap;
    if (!enabled() || !out_x_fp4 || !out_x_sf) return false;
    if (rows < nvfp4_min_rows() || k < 512 || (k % 256) != 0) return false;
    int dev = 0;
    if (!resolve_device_id(device, dev)) return false;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return false;
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s) || !st.ensure_workspace(s)) return false;
    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const int k_sc_pad16  = ((k / 16 + 3) / 4) * 4;
    const size_t x_fp4_need = static_cast<size_t>(rows_pad16) * (static_cast<size_t>(k) >> 1);
    const size_t x_sf_need  = static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad16);

    st.clear_x_cache();
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_need,  s)) {
        return false;
    }
    *out_x_fp4 = st.x_fp4;
    *out_x_sf  = st.x_sf;
    if (out_k_sc_pad) *out_k_sc_pad = k_sc_pad16;
    return true;
}

void commit_external_x_nvfp4(int device, const void* x_tag, int rows, int k, float x_cap,
                             void* stream, uint64_t same_x_epoch) noexcept {
    int dev = 0;
    if (!resolve_device_id(device, dev)) return;
    DeviceState* stp = device_state_if_exists(dev);
    if (!stp) return;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;
    const float eff_cap = (x_cap > 0.0f) ? x_cap : detail::kFixedXCap;
    st.x_cache_epoch              = same_x_epoch;
    st.x_cache_external_any_epoch = (same_x_epoch == 0);
    st.x_cache_ptr                = x_tag;
    st.x_cache_rows               = rows;
    st.x_cache_cols               = k;
    st.x_cache_stream             = stream;
    st.x_cache_gx                 = eff_cap / (6.0f * 448.0f);
    st.record_stream_use(cs(stream));
}

bool muse_post_add_pre_rms_norm_nvfp4_launch(int device,
                                             const float* y_in, const float* w_post, float post_eps,
                                             float* r, const float* w_pre, float pre_eps,
                                             const void* x_tag, int n_embd, int rows, float x_cap,
                                             uint64_t same_x_epoch, void* stream) noexcept {
    if (!enabled() || !fuse_norm_enabled()) return false;
    if (!y_in || !w_post || !r || !w_pre || !x_tag) return false;
    if (rows < nvfp4_min_rows() || n_embd < 512 || n_embd > 8192 || (n_embd % 256) != 0) return false;

    int dev = 0;
    if (!resolve_device_id(device, dev)) return false;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return false;
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;
    StreamUseGuard use_guard{st, s};
    if (!st.ensure_workspace(s)) return false;

    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const int k_sc_pad16  = ((n_embd / 16 + 3) / 4) * 4;
    const size_t x_fp4_need = static_cast<size_t>(rows_pad16) * (static_cast<size_t>(n_embd) >> 1);
    const size_t x_sf_need  = static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad16);

    st.clear_x_cache();
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_need,  s)) {
        return false;
    }

    const float eff_cap = (x_cap > 0.0f) ? x_cap : detail::kFixedXCap;
    const float g_x = eff_cap / (6.0f * 448.0f);
    if (!detail::launch_muse_post_add_pre_rms_norm_nvfp4(
            y_in, w_post, post_eps, r, w_pre, pre_eps, st.x_fp4, st.x_sf,
            n_embd, rows, rows_pad16, rows_pad128, k_sc_pad16, g_x, s)) {
        return false;
    }

    st.x_cache_epoch              = same_x_epoch;
    st.x_cache_external_any_epoch = (same_x_epoch == 0);
    st.x_cache_ptr                = x_tag;
    st.x_cache_rows               = rows;
    st.x_cache_cols               = n_embd;
    st.x_cache_stream             = stream;
    st.x_cache_gx                 = g_x;
    return true;
}

bool add_rms_norm_nvfp4_launch(int device,
                               float* r, const float* add, const float* w, float eps,
                               const void* x_tag, int n_embd, int rows, float x_cap,
                               uint64_t same_x_epoch, void* stream) noexcept {
    if (!enabled() || !fuse_norm_enabled()) return false;
    if (!r || !x_tag) return false;
    if (rows < nvfp4_min_rows() || n_embd < 512 || n_embd > 8192 || (n_embd % 256) != 0) return false;

    int dev = 0;
    if (!resolve_device_id(device, dev)) return false;
    ScopedCudaDevice sd(dev);
    if (!sd.ok) return false;
    const cudaStream_t s = cs(stream);
    if (stream_is_capturing(s)) return false;

    DeviceState* stp = device_state(dev);
    if (!stp) return false;
    std::lock_guard<std::mutex> lk(stp->mu);
    DeviceState& st = *stp;

    if (!st.init_lt() || !st.wait_other_stream(s)) return false;
    StreamUseGuard use_guard{st, s};
    if (!st.ensure_workspace(s)) return false;

    const int rows_pad16  = (rows + 15) & ~15;
    const int rows_pad128 = (rows + 127) & ~127;
    const int k_sc_pad16  = ((n_embd / 16 + 3) / 4) * 4;
    const size_t x_fp4_need = static_cast<size_t>(rows_pad16) * (static_cast<size_t>(n_embd) >> 1);
    const size_t x_sf_need  = static_cast<size_t>(rows_pad128) * static_cast<size_t>(k_sc_pad16);

    st.clear_x_cache();
    if (!st.ensure_buf(st.x_fp4, st.x_fp4_cap, x_fp4_need, s) ||
        !st.ensure_buf(st.x_sf,  st.x_sf_cap,  x_sf_need,  s)) {
        return false;
    }

    const float eff_cap = (x_cap > 0.0f) ? x_cap : detail::kFixedXCap;
    const float g_x = eff_cap / (6.0f * 448.0f);
    if (!detail::launch_add_rms_norm_nvfp4(
            r, add, w, eps, st.x_fp4, st.x_sf, n_embd, rows, rows_pad16, rows_pad128, k_sc_pad16, g_x, s)) {
        return false;
    }

    st.x_cache_epoch              = same_x_epoch;
    st.x_cache_external_any_epoch = (same_x_epoch == 0);
    st.x_cache_ptr                = x_tag;
    st.x_cache_rows               = rows;
    st.x_cache_cols               = n_embd;
    st.x_cache_stream             = stream;
    st.x_cache_gx                 = g_x;
    return true;
}

}  // namespace strata::poly::nvfp4_prefill

#else  // HIP, older CUDA (< 12.8), or non-cuBLASLt builds: clean no-op stub

namespace strata::poly::nvfp4_prefill {

bool device_supported() noexcept { return false; }
int nvfp4_mode() noexcept { return 0; }
bool enabled() noexcept { return false; }
void set_nvfp4_override(int mode) noexcept { (void) mode; }
void set_override(int mode) noexcept { (void) mode; }

bool keep_scratch_enabled() noexcept { return false; }
void set_keep_scratch_override(int mode) noexcept { (void) mode; }
bool nvfp4_no_streamk_enabled() noexcept { return false; }
void set_nvfp4_no_streamk_override(int mode) noexcept { (void) mode; }
int nvfp4_gu_tile_n() noexcept { return 0; }
void set_nvfp4_gu_tile_n_override(int tile_n) noexcept { (void) tile_n; }
int nvfp4_min_rows() noexcept { return 256; }
void set_nvfp4_min_rows_override(int min_rows) noexcept { (void) min_rows; }
bool fuse_norm_enabled() noexcept { return false; }
void set_fuse_norm_override(int mode) noexcept { (void) mode; }

bool takes(int, int, int, int) noexcept { return false; }
void warm(void*) noexcept {}
bool preallocate(int, const PreallocProj*, size_t, void*) noexcept { return false; }
bool preallocate(int, int, int, void*) noexcept { return false; }

bool run(int, const void*, const float*, float*, int, int, int, void*, uint64_t, float) { return false; }
bool run_ffn_swiglu(int, const void*, float, int, const void*, float, int, const void*, float, const float*, void*,
                    size_t, void*, size_t, float*, int, int, int, int, void*, uint64_t) {
    return false;
}
bool run_swiglu_down(int, const void*, const float*, const float*, float*, int, int, int, void*, float) {
    return false;
}

void invalidate_x_cache() noexcept {}
void release_scratch(int device) noexcept { (void) device; }
void force_release_scratch(int device) noexcept { (void) device; }
void release_all(int device) noexcept { (void) device; }
size_t scratch_bytes(int device) noexcept {
    (void) device;
    return 0;
}

bool can_fuse_norm_nvfp4(uint32_t, int, int, int) noexcept { return false; }
bool prepare_external_x_nvfp4(int, int, int, float, uint8_t**, uint8_t**, int*, void*) noexcept { return false; }
void commit_external_x_nvfp4(int, const void*, int, int, float, void*, uint64_t) noexcept {}
bool muse_post_add_pre_rms_norm_nvfp4_launch(int, const float*, const float*, float, float*, const float*, float,
                                             const void*, int, int, float, uint64_t, void*) noexcept {
    return false;
}
bool add_rms_norm_nvfp4_launch(int, float*, const float*, const float*, float, const void*, int, int, float,
                               uint64_t, void*) noexcept {
    return false;
}

}  // namespace strata::poly::nvfp4_prefill

#endif
