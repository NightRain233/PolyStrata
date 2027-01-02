// src/poly/cuda_hk_flat_prefill.hpp - Ephemeral shared flat-KV prefill state machine,
// pure host eligibility/headroom/ring-tail planners, CUDA/HIP resource owner, and
// slab-pooled async chunk-table ops factory for --batch > 0 --kv-block-cache NVFP4 prefill.
// Pure C++17 header: zero CUDA/HIP/Metal/SYCL headers and zero heavy STL headers.
#pragma once

#include "cuda_hw_topo.hpp"
#include "hk_chunked_mirror.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::poly {

inline constexpr int kCudaHkFlatMinRows = 16;
inline constexpr int kCudaHkFlatMinRefillRows = 256;
inline constexpr int64_t kCudaHkFlatRefillRatio = 512;
inline constexpr size_t kCudaHkFlatHeadroomMarginBytes = size_t(1024) << 20;  // 1 GiB VRAM safety margin

/// True iff PCIe prefix refill of `[0, pos)` from pinned host mirror is worthwhile for `n` new rows.
/// Protects short multi-turn warm resumptions (e.g., n=47 at pos=250K) from paying ~30 ms PCIe refill
/// and from evicting an active cold-prefill owner.
constexpr bool cuda_hk_flat_refill_worthwhile(int64_t pos, int n) noexcept {
    if (pos <= 0) return true;
    return n >= kCudaHkFlatMinRefillRows &&
           static_cast<int64_t>(n) * kCudaHkFlatRefillRatio >= pos;
}

namespace detail {
inline std::atomic<int>& cuda_hk_flat_prefill_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = tier default, 0 = off, 1 = on
    return ov;
}
inline std::atomic<int>& cuda_hk_slab_pool_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = env / tier default, 0 = off, 1 = on
    return ov;
}
inline std::atomic<int>& cuda_hk_opt_prefill_override_ref() noexcept {
    static std::atomic<int> ov{-1};  // -1 = env / tier default, 0 = off, 1 = on
    return ov;
}
}  // namespace detail

/// Test-only runtime override for batch host-KV ephemeral flat prefill (-1 = tier default, 0 = off, 1 = on).
inline void set_cuda_hk_flat_prefill_override_for_test(int mode) noexcept {
    detail::cuda_hk_flat_prefill_override_ref().store(mode, std::memory_order_release);
}

/// Test-only runtime override for decoupled HkSlabPool + async chunk-table ops (-1 = env / tier default, 0 = off, 1 = on).
inline void set_cuda_hk_slab_pool_override_for_test(int mode) noexcept {
    detail::cuda_hk_slab_pool_override_ref().store(mode, std::memory_order_release);
}

/// Test-only runtime override for optimistic overflow-safe CUDA host-KV prefill batching (-1 = env / tier default, 0 = off, 1 = on).
inline void set_cuda_hk_opt_prefill_override_for_test(int mode) noexcept {
    detail::cuda_hk_opt_prefill_override_ref().store(mode, std::memory_order_release);
}

/// Pure resolver: explicit test override wins; otherwise requires both autotune_on and tier_default.
constexpr bool resolve_cuda_hk_flat_prefill_enabled(int test_override, bool autotune_on,
                                                    bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    return autotune_on && tier_default;
}

/// Pure tri-state resolver: explicit test override > explicit env > (autotune_on && tier_default).
constexpr bool resolve_cuda_hk_slab_pool_enabled(int test_override, int env_tri, bool autotune_on,
                                                 bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on && tier_default;
}

/// Pure tri-state resolver: explicit test override > explicit env > (autotune_on && tier_default).
constexpr bool resolve_cuda_hk_opt_prefill_enabled(int test_override, int env_tri, bool autotune_on,
                                                   bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    if (env_tri >= 0) return env_tri != 0;
    return autotune_on && tier_default;
}

/// Runtime gate for batch host-KV ephemeral flat NVFP4 prefill (strictly OFF when STRATA_CUDA_AUTOTUNE=0
/// and strictly OFF on non-whitelisted tiers, Metal, SYCL, and HIP).
inline bool cuda_hk_flat_prefill_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_hk_flat_prefill_override_ref().load(std::memory_order_acquire);
    return resolve_cuda_hk_flat_prefill_enabled(
        ov, cuda_detail::cuda_autotune_enabled(),
        cuda_detail::active_cuda_tier_defaults().cuda_batch_hk_flat_prefill);
#else
    return false;
#endif
}

/// Runtime gate for decoupled host-KV HkSlabPool + pinned async CudaHkTableStage (STRATA_POLY_HK_SLAB_POOL).
inline bool cuda_hk_slab_pool_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_hk_slab_pool_override_ref().load(std::memory_order_acquire);
    const int env_tri = cuda_detail::parse_optional_bool_env("STRATA_POLY_HK_SLAB_POOL");
    return resolve_cuda_hk_slab_pool_enabled(
        ov, env_tri, cuda_detail::cuda_autotune_enabled(),
        cuda_detail::active_cuda_tier_defaults().cuda_batch_hk_slab_pool);
#else
    return false;
#endif
}

/// Runtime gate for optimistic overflow-safe CUDA host-KV prefill row batching (STRATA_POLY_HK_OPT_PREFILL).
inline bool cuda_hk_opt_prefill_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int ov = detail::cuda_hk_opt_prefill_override_ref().load(std::memory_order_acquire);
    const int env_tri = cuda_detail::parse_optional_bool_env("STRATA_POLY_HK_OPT_PREFILL");
    return resolve_cuda_hk_opt_prefill_enabled(
        ov, env_tri, cuda_detail::cuda_autotune_enabled(),
        cuda_detail::active_cuda_tier_defaults().cuda_hk_opt_prefill);
#else
    return false;
#endif
}

struct CudaHkFlatEligibilityInput {
    bool tier_enabled = false;
    bool batch_hostkv = false;
    bool nvfp4_kv = false;
    bool recording = false;
    bool has_at = false;
    bool is_qsa = false;
    int hk_mirror_slot = -1;
    bool mirror_initialized = false;
    int64_t pos = 0;
    int n = 0;
    int64_t max_context = 0;
};

constexpr bool cuda_hk_flat_eligible(const CudaHkFlatEligibilityInput& in) noexcept {
    if (!in.tier_enabled || !in.batch_hostkv || !in.nvfp4_kv) return false;
    if (in.recording || in.has_at || !in.is_qsa) return false;
    if (in.hk_mirror_slot < 0 || !in.mirror_initialized) return false;
    if (in.n < kCudaHkFlatMinRows || in.pos < 0 || in.max_context <= 0) return false;
    if (in.pos > in.max_context || static_cast<int64_t>(in.n) > in.max_context - in.pos) return false;
    return true;
}

struct CudaHkRingTailSpan {
    int64_t src_row0 = 0;
    int64_t dst_row0 = 0;
    int64_t n_rows = 0;
};

struct CudaHkRingTailPlan {
    int count = 0;
    CudaHkRingTailSpan spans[2]{};
};

/// Maps the newest `tail = min(n, ring)` rows `[pos + n - tail, pos + n)` into wrapped ring slots `r % ring`
/// using at most 2 contiguous spans (exact same 2-span wrap math as `metal_hk_plan_ring_seed`).
constexpr CudaHkRingTailPlan cuda_hk_plan_ring_tail(int64_t pos, int64_t n, int64_t ring) noexcept {
    CudaHkRingTailPlan plan{};
    if (pos < 0 || n <= 0 || ring <= 0) return plan;
    if (pos > std::numeric_limits<int64_t>::max() - n) return plan;
    const int64_t end = pos + n;
    const int64_t tail = n < ring ? n : ring;
    const int64_t start = end - tail;
    const int64_t p0 = start % ring;
    const int64_t n1 = tail < (ring - p0) ? tail : (ring - p0);
    const int64_t rem = tail - n1;
    plan.spans[0] = {start, p0, n1};
    plan.count = 1;
    if (rem > 0) {
        plan.spans[1] = {start + n1, 0, rem};
        plan.count = 2;
    }
    return plan;
}

struct CudaHkFlatHeadroomResult {
    bool ok = false;
    size_t flat_bytes = 0;
    size_t required_bytes = 0;
};

/// Overflow-safe VRAM headroom check: `flat_bytes = n_qsa_layers * cap_rows * 2 * nvfp4_row_bytes`,
/// `required_bytes = flat_bytes + kCudaHkFlatHeadroomMarginBytes`, `ok = (free_vram_bytes >= required_bytes)`.
constexpr CudaHkFlatHeadroomResult cuda_hk_flat_check_headroom(
    int n_qsa_layers, int64_t cap_rows, size_t nvfp4_row_bytes, size_t free_vram_bytes) noexcept {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    if (n_qsa_layers <= 0 || cap_rows <= 0 || nvfp4_row_bytes == 0) {
        return {false, 0, 0};
    }
    if (nvfp4_row_bytes > kMaxSz / 2u) return {false, kMaxSz, kMaxSz};
    const size_t kv_row_bytes = nvfp4_row_bytes * 2u;
    const uint64_t rows_u = static_cast<uint64_t>(cap_rows);
    const uint64_t layers_u = static_cast<uint64_t>(n_qsa_layers);
    if (rows_u > static_cast<uint64_t>(kMaxSz / kv_row_bytes)) return {false, kMaxSz, kMaxSz};
    const size_t per_layer = static_cast<size_t>(rows_u) * kv_row_bytes;
    if (layers_u > static_cast<uint64_t>(kMaxSz / per_layer)) return {false, kMaxSz, kMaxSz};
    const size_t flat_bytes = static_cast<size_t>(layers_u) * per_layer;
    if (flat_bytes > kMaxSz - kCudaHkFlatHeadroomMarginBytes) {
        return {false, flat_bytes, kMaxSz};
    }
    const size_t required_bytes = flat_bytes + kCudaHkFlatHeadroomMarginBytes;
    return {free_vram_bytes >= required_bytes, flat_bytes, required_bytes};
}

enum class CudaHkFlatAction {
    kUseDirect = 0,
    kRefillPrefix = 1,
    kResetAtZero = 2,
};

struct CudaHkFlatPrepareResult {
    bool ok = false;
    CudaHkFlatAction action = CudaHkFlatAction::kResetAtZero;
};

/// Pure host state machine tracking single-sequence ownership and per-QSA-layer hydrated prefix `[0, end)`.
/// Permanent `kv_ring` and pinned `hk_mirror_` are always kept coherent on every chunk, so switching owners
/// never flushes the old owner and resuming any sequence at `pos > 0` refills `[0, pos)` from `hk_mirror_`.
class CudaHkFlatState {
public:
    void init(int n_qsa_layers, int64_t cap_rows) {
        owner_seq_ = -1;
        valid_start_ = 0;
        cap_rows_ = (n_qsa_layers > 0 && cap_rows > 0) ? cap_rows : 0;
        layer_valid_end_.assign(n_qsa_layers > 0 ? static_cast<size_t>(n_qsa_layers) : 0u, int64_t(-1));
    }

    CudaHkFlatPrepareResult prepare_layer(int qsa_idx, int seq, int64_t pos, int64_t n,
                                          bool mirror_covers_pos) noexcept {
        if (qsa_idx < 0 || qsa_idx >= static_cast<int>(layer_valid_end_.size()) ||
            seq < 0 || pos < 0 || n <= 0 || cap_rows_ <= 0 ||
            pos > cap_rows_ || n > cap_rows_ - pos) {
            return {false, CudaHkFlatAction::kResetAtZero};
        }
        if (pos == 0) {
            if (owner_seq_ != seq) {
                owner_seq_ = seq;
                valid_start_ = 0;
                std::fill(layer_valid_end_.begin(), layer_valid_end_.end(), int64_t(-1));
            }
            valid_start_ = 0;
            layer_valid_end_[static_cast<size_t>(qsa_idx)] = 0;
            return {true, CudaHkFlatAction::kResetAtZero};
        }
        if (owner_seq_ == seq && valid_start_ == 0 &&
            layer_valid_end_[static_cast<size_t>(qsa_idx)] == pos) {
            return {true, CudaHkFlatAction::kUseDirect};
        }
        // Short warm-resume guard: refuse non-amortized PCIe refills WITHOUT disturbing the active owner.
        const int n_int =
            (n > static_cast<int64_t>(std::numeric_limits<int>::max())) ? std::numeric_limits<int>::max()
                                                                        : static_cast<int>(n);
        if (!cuda_hk_flat_refill_worthwhile(pos, n_int)) {
            return {false, CudaHkFlatAction::kResetAtZero};
        }
        // Mandatory non-zero prefix guard: fail closed if host mirror does not cover [0, pos).
        if (!mirror_covers_pos) {
            invalidate_all();
            return {false, CudaHkFlatAction::kResetAtZero};
        }
        if (owner_seq_ != seq) {
            owner_seq_ = seq;
            valid_start_ = 0;
            std::fill(layer_valid_end_.begin(), layer_valid_end_.end(), int64_t(-1));
        }
        valid_start_ = 0;
        layer_valid_end_[static_cast<size_t>(qsa_idx)] = -1;
        return {true, CudaHkFlatAction::kRefillPrefix};
    }

    void commit_layer(int qsa_idx, int seq, int64_t new_end) {
        if (owner_seq_ != seq || qsa_idx < 0 || qsa_idx >= static_cast<int>(layer_valid_end_.size()) ||
            new_end < 0 || new_end > cap_rows_) {
            throw std::logic_error("CudaHkFlatState::commit_layer: owner or bounds mismatch");
        }
        layer_valid_end_[static_cast<size_t>(qsa_idx)] = new_end;
    }

    bool layer_ready_for_attend(int qsa_idx, int seq, int64_t expected_end) const noexcept {
        return owner_seq_ == seq && valid_start_ == 0 &&
               qsa_idx >= 0 && qsa_idx < static_cast<int>(layer_valid_end_.size()) &&
               expected_end > 0 && expected_end <= cap_rows_ &&
               layer_valid_end_[static_cast<size_t>(qsa_idx)] == expected_end;
    }

    void invalidate_layer(int qsa_idx, int seq) noexcept {
        if (owner_seq_ == seq && qsa_idx >= 0 && qsa_idx < static_cast<int>(layer_valid_end_.size())) {
            layer_valid_end_[static_cast<size_t>(qsa_idx)] = -1;
        }
    }

    void invalidate_seq(int seq) noexcept {
        if (owner_seq_ == seq) invalidate_all();
    }

    void invalidate_all() noexcept {
        owner_seq_ = -1;
        valid_start_ = 0;
        std::fill(layer_valid_end_.begin(), layer_valid_end_.end(), int64_t(-1));
    }

    int owner_seq() const noexcept { return owner_seq_; }
    int64_t valid_start() const noexcept { return valid_start_; }
    int64_t cap_rows() const noexcept { return cap_rows_; }
    int n_qsa_layers() const noexcept { return static_cast<int>(layer_valid_end_.size()); }
    int64_t layer_valid_end(int qsa_idx) const noexcept {
        if (qsa_idx < 0 || qsa_idx >= static_cast<int>(layer_valid_end_.size())) return -1;
        return layer_valid_end_[static_cast<size_t>(qsa_idx)];
    }

private:
    int owner_seq_ = -1;
    int64_t valid_start_ = 0;
    std::vector<int64_t> layer_valid_end_;
    int64_t cap_rows_ = 0;
};

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)

/// Empty no-op stub on Metal and SYCL builds (zero CUDA symbols or extra TUs required).
class CudaHkFlatStore {
public:
    void configure(int, bool, int, int64_t, size_t, std::vector<int>) noexcept {}
    bool store_nvfp4(bool, bool, bool, bool, int, int, int64_t, int, int, int, int,
                     const float*, const float*, uint8_t*, uint8_t*,
                     const HkChunkedMirror&, void*) noexcept { return false; }
    bool can_attend(int, int, int64_t, int, int) const noexcept { return false; }
    void attend_nvfp4(int, const float*, float*, const int32_t*, int, const int32_t*,
                      float*, size_t, int, int, int, int, float, int, void*,
                      const float*, void*, bool*,
                      void* = nullptr, int64_t = 0, int = 0, bool = false, bool* = nullptr) const noexcept {}
    void invalidate_slot(int, int) noexcept {}
    void invalidate_seq(int) noexcept {}
    void invalidate_all() noexcept {}
    void clear(int, bool) noexcept {}
    size_t vram_bytes() const noexcept { return 0; }
};

#else

/// CUDA/HIP ephemeral shared flat-KV buffer owner (1 flat NVFP4 K/V pair per QSA layer, lazily allocated
/// with a >= 1 GiB VRAM safety margin and sticky fail-closed OOM fallback).
class CudaHkFlatStore {
public:
    CudaHkFlatStore() = default;
    ~CudaHkFlatStore();

    CudaHkFlatStore(const CudaHkFlatStore&) = delete;
    CudaHkFlatStore& operator=(const CudaHkFlatStore&) = delete;

    /// Records geometry and mirror-slot -> QSA-layer mapping (allocates 0 bytes of VRAM).
    void configure(int device, bool split, int n_qsa_layers, int64_t cap_rows,
                   size_t nvfp4_row_bytes, std::vector<int> slot_map);

    /// Lazily allocates flat K/V buffers (checking VRAM headroom >= flat_bytes + 1 GiB) and stores `[pos, pos+n)`
    /// into flat K/V + permanent per-seq `kv_ring` tail + pinned `hk_mirror`. Returns true if handled.
    bool store_nvfp4(bool is_qsa, bool nvfp4_kv, bool recording, bool has_at,
                     int hk_mirror_slot, int seq, int64_t pos, int n,
                     int ring, int n_kv, int head_dim,
                     const float* k_f32, const float* v_f32,
                     uint8_t* k_ring_dev, uint8_t* v_ring_dev,
                     const HkChunkedMirror& hk_mirror, void* stream);

    /// True iff `flat[qsa_idx]` holds coherent `[0, expected_end)` for `seq` and `n` fits `[kCudaHkFlatMinRows, buf_rows]`.
    bool can_attend(int hk_mirror_slot, int seq, int64_t expected_end, int n, int buf_rows) const noexcept;

    /// Single-launch NVFP4 QSA attention directly over `flat[qsa_idx]` (via `q4_qsa_attend_v3` with optional
    /// fused gate, direct prefill_q8 activation plane `q8p_act`, or Q8_1 and automatic fallback to
    /// `q4_qsa_attend_nvfp4`, `ring=0`, `sel_sorted=true`).
    void attend_nvfp4(int hk_mirror_slot, const float* q, float* out,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* score, size_t score_floats,
                      int head_dim, int n_head, int n_kv, int n, float attn_scale,
                      int kv_hint, void* stream,
                      const float* qg, void* q8_out, bool* gated_done,
                      void* q8p_act = nullptr, int64_t q8p_total_rows = 0, int q8p_row_off = 0,
                      bool qg_bf16 = false, bool* q8p_done = nullptr) const;

    void invalidate_slot(int hk_mirror_slot, int seq) noexcept {
        const int qsa_idx = qsa_index_for_slot(hk_mirror_slot);
        if (qsa_idx >= 0) state_.invalidate_layer(qsa_idx, seq);
    }
    void invalidate_seq(int seq) noexcept { state_.invalidate_seq(seq); }
    void invalidate_all() noexcept { state_.invalidate_all(); }
    void clear(int device, bool split) noexcept;

    bool allocated() const noexcept { return allocated_; }
    bool alloc_failed() const noexcept { return alloc_failed_; }
    size_t vram_bytes() const noexcept {
        return allocated_ ? (static_cast<size_t>(n_qsa_layers_) * 2u * static_cast<size_t>(cap_rows_) * row_bytes_) : 0u;
    }
    const CudaHkFlatState& state() const noexcept { return state_; }
    const uint8_t* flat_k(int qsa_idx) const noexcept {
        return (qsa_idx >= 0 && qsa_idx < static_cast<int>(d_k_.size())) ? d_k_[static_cast<size_t>(qsa_idx)] : nullptr;
    }
    const uint8_t* flat_v(int qsa_idx) const noexcept {
        return (qsa_idx >= 0 && qsa_idx < static_cast<int>(d_v_.size())) ? d_v_[static_cast<size_t>(qsa_idx)] : nullptr;
    }

private:
    int qsa_index_for_slot(int hk_mirror_slot) const noexcept {
        if (hk_mirror_slot < 0 || hk_mirror_slot >= static_cast<int>(mirror_slot_to_qsa_.size())) return -1;
        return mirror_slot_to_qsa_[static_cast<size_t>(hk_mirror_slot)];
    }

    bool ensure_allocated();
    void free_buffers_no_card() noexcept;

    int device_ = 0;
    bool split_ = false;
    int n_qsa_layers_ = 0;
    int64_t cap_rows_ = 0;
    size_t row_bytes_ = 0;
    bool allocated_ = false;
    bool alloc_failed_ = false;
    std::vector<int> mirror_slot_to_qsa_;
    std::vector<uint8_t*> d_k_;
    std::vector<uint8_t*> d_v_;
    CudaHkFlatState state_;
};

/// Builds `HkChunkOps` backed by `HkSlabPool` (32-chunk mapped pinned slabs with OOM halving and bounded warm-empty
/// retention) and a pinned host staging table for race-free zero-sync async device chunk-table uploads on grow.
HkChunkOps make_cuda_hk_chunk_ops(
    int device, bool split, void* const* stream_ptr,
    std::function<void(const char*)> sync_fn,
    size_t total_tables, size_t max_chunks,
    size_t chunks_per_slab = 32, size_t max_warm_empty_slabs = 4);

/// Diagnostic counters for Linux CUDA registered host-KV slab allocations (for unit tests).
size_t cuda_hk_regslab_alloc_total_for_test() noexcept;
size_t cuda_hk_regslab_live_count_for_test() noexcept;

#endif

}  // namespace strata::poly
