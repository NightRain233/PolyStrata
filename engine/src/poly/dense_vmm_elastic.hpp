// src/poly/dense_vmm_elastic.hpp - Universal CUDA VMM dynamic elastic VRAM backing and
// tiered shed planner for dense strata-poly models (0 MiB idle vision VRAM, 0% post-vision slowdown).
//
// Compiles cleanly on CUDA, HIP, Metal, SYCL, and NO_GPU:
//   - Planning helpers and DenseVmmBacking state machine compile on all platforms for CPU unit tests.
//   - Real CUDA Driver VMM + 32 MiB double-buffered pinned ping-pong D2H/H2D compile only on non-HIP CUDA
//     (and can be replaced with injected DenseVmmOps in deterministic host unit tests).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_DENSE_VMM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define STRATA_DENSE_VMM_UNLIKELY(x) (!!(x))
#endif

namespace strata::poly {

enum class DenseShedTier : int {
    None = 0,
    Tier1a = 1,  ///< Prefill scratch release only (0 ms graph cost)
    Tier1b = 2,  ///< + Graph invalidation + zero-copy/reconstructible scratch & embed unmap
    Tier2 = 3,   ///< + Dense weight VMM tail shed (D2H backup + cuMemUnmap/cuMemRelease)
};

struct DenseElasticPlan {
    DenseShedTier tier = DenseShedTier::None;
    uint64_t shortfall_b = 0;      ///< max(0, target_reserve_b - free_b)
    size_t shed_dense_bytes = 0;   ///< target bytes to shed from Engine::dense_vmm_
    size_t shed_nvfp4_bytes = 0;   ///< target bytes to shed from arch NVFP4 arena VMM
    size_t shed_dense_chunks = 0;  ///< ceiling chunk count for Engine::dense_vmm_
    size_t shed_nvfp4_chunks = 0;  ///< ceiling chunk count for arch NVFP4 arena VMM
};

/// Pure tiered elastic shed planner for dense models.
/// Computes the minimum tier (None / Tier1a / Tier1b / Tier2) and exact tail bytes/chunks
/// (shortfall + `chunk_b` headroom, aligned up to `chunk_b`) needed to satisfy `target_reserve_b`.
DenseElasticPlan compute_dense_shed_plan(uint64_t free_b,
                                         uint64_t target_reserve_b,
                                         size_t tier1a_est,
                                         size_t tier1b_est,
                                         size_t dense_avail_b,
                                         size_t nvfp4_avail_b,
                                         size_t chunk_b) noexcept;

/// Optional injectable VMM/transfer backend for deterministic CPU unit testing of DenseVmmBacking.
/// Production callers leave ops == nullptr to use the real CUDA Driver VMM implementation.
struct DenseVmmOps {
    static constexpr int kMemCreateOk = 0;
    static constexpr int kMemCreateOom = 2;
    static constexpr int kMemCreateFatal = 1;

    bool (*get_granularity)(int device, size_t* gran_out, void* ctx) = nullptr;
    bool (*va_reserve)(size_t total_bytes, size_t align, void** base_out, void* ctx) = nullptr;
    void (*va_free)(void* base, size_t total_bytes, void* ctx) = nullptr;
    int (*mem_create)(int device, size_t size, unsigned long long* handle_out, void* ctx) = nullptr;
    bool (*mem_map_and_access)(int device, void* ptr, size_t size, unsigned long long handle, void* ctx) = nullptr;
    void (*mem_unmap)(void* ptr, size_t size, void* ctx) = nullptr;
    void (*mem_release)(unsigned long long handle, void* ctx) = nullptr;
    bool (*copy_d2h)(void* dst_host, const void* src_dev, size_t bytes, void* stream, void* ctx) = nullptr;
    bool (*copy_h2d)(void* dst_dev, const void* src_host, size_t bytes, void* stream, void* ctx) = nullptr;
    bool (*zero_dev)(void* dst_dev, size_t bytes, void* stream, void* ctx) = nullptr;
    void* (*host_malloc)(size_t bytes, void* ctx) = nullptr;
    void (*host_free)(void* ptr, void* ctx) = nullptr;
    void (*sleep_ms)(int ms, void* ctx) = nullptr;
    void* ctx = nullptr;
};

/// Manages a standalone contiguous CUDA VMM virtual address range backed by independent chunk handles
/// (not tied to Engine::vpool_), so cuMemUnmap + cuMemRelease returns 100% physical VRAM immediately
/// to the OS / external vision process and restores to the exact same virtual address with 0 B host leak.
class DenseVmmBacking {
public:
    static constexpr size_t kDefaultChunkBytes = size_t(64) << 20;

    DenseVmmBacking() noexcept = default;
    ~DenseVmmBacking() noexcept;
    DenseVmmBacking(const DenseVmmBacking&) = delete;
    DenseVmmBacking& operator=(const DenseVmmBacking&) = delete;
    DenseVmmBacking(DenseVmmBacking&& other) noexcept;
    DenseVmmBacking& operator=(DenseVmmBacking&& other) noexcept;

    /// Inject fake VMM ops for CPU unit tests (must be set before reserve_and_map).
    void set_ops_for_test(const DenseVmmOps* ops) noexcept { ops_ = ops; }

    /// Reserve a contiguous virtual range and map all physical chunks.
    /// Cleans up completely and returns false on any failure (caller falls back to dmalloc/cudaMalloc).
    bool reserve_and_map(int device,
                         size_t total_bytes,
                         bool reconstruct_from_host,
                         size_t chunk_bytes = kDefaultChunkBytes) noexcept;

    void* base_ptr() const noexcept { return base_; }
    size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    size_t shed_bytes() const noexcept { return shed_bytes_; }
    size_t chunk_count() const noexcept { return chunks_.size(); }
    bool active() const noexcept { return active_; }
    bool is_shed() const noexcept { return shed_bytes_ > 0; }
    bool reconstruct_from_host() const noexcept { return reconstruct_from_host_; }

    /// Diagnostics helper for unit tests: number of chunks currently holding a non-null host backup pointer.
    size_t backup_count_for_test() const noexcept;

    /// Shed tail chunks (highest offset downward) until newly shed bytes >= target_bytes (or all mapped chunks shed).
    /// When !reconstruct_from_host: atomically allocates all backup buffers before touching GPU state, pre-faults
    /// pages across up to 4 threads (NO MADV_HUGEPAGE), performs 32 MiB double-buffered pinned ping-pong D2H,
    /// invokes `before_unmap_cb` ONCE strictly before the first cuMemUnmap, then unmaps & releases handles.
    size_t shed_tail_bytes(size_t target_bytes,
                           void* stream,
                           const std::function<void()>& before_unmap_cb);

    /// Restore all shed chunks to the exact same VA, retrying cuMemCreate up to 5 times (50..800 ms) on OOM.
    /// Copies backup (or host_src when reconstruct_from_host) via 32 MiB pinned ping-pong H2D before marking
    /// mapped=true, then immediately frees backup RAM (+ glibc malloc_trim(0)).
    /// On unrecoverable OOM or H2D failure, keeps remaining backups & accurate shed_bytes_ intact and returns false.
    bool restore_all(void* stream,
                     const uint8_t* host_src = nullptr,
                     size_t host_src_bytes = 0,
                     std::string* err_out = nullptr) noexcept;

    /// Free all host backups, unmap/release all mapped chunks, and release the reserved VA range.
    void reset() noexcept;

private:
    struct Chunk {
        size_t off = 0;
        size_t size = 0;
        unsigned long long handle = 0;
        bool mapped = false;
        uint8_t* backup = nullptr;
    };

    void* alloc_host_buf(size_t bytes) const noexcept;
    void free_host_buf(void* ptr) const noexcept;
    void sleep_backoff_ms(int ms) const noexcept;
    void unmap_and_release_chunk(Chunk& c) noexcept;

    const DenseVmmOps* ops_ = nullptr;
    int device_ = 0;
    void* base_ = nullptr;
    size_t reserved_bytes_ = 0;
    size_t mapped_bytes_ = 0;
    size_t shed_bytes_ = 0;
    size_t gran_bytes_ = 0;
    bool active_ = false;
    bool reconstruct_from_host_ = false;
    std::vector<Chunk> chunks_;
};

}  // namespace strata::poly
