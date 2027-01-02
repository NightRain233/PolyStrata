// src/poly/engine_internal.hpp - thin internal declarations shared between engine.cpp
// and its extracted subsystem translation units (engine_kv_cow.cpp, engine_state_io.cpp,
// engine_dispatch_summary.cpp, engine_mirror_stage.cpp, engine_vmm.cpp, engine_moe_prefill.cpp).
//
// ODR policy: no mutable static globals or thread_local caches live in this header.
// Inline definitions are restricted to pure functions, constexpr helpers, templates,
// and header-only RAII structs; stateful or OS-specific helpers are declared here and
// defined once in their owning .cpp.
#pragma once

#include "engine.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::poly {

// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    bool adds = false;             // the slot was empty (grow_cache()): the cache holds one more
    cudaEvent_t done = nullptr;    // marks its upload
    int32_t from = -1;             // the pool_ slot it is copied from, held (pool_pin_) until it has arrived
    bool mapped = true;            // else read from the files
    int64_t takes = -1;            // the expert (layer * n_expert + expert) given its place in kept_, or -1
    int64_t gets = -1;             // the expert given `from` once it has arrived, or -1
    const uint8_t* mirror = nullptr;   // its slot in the mirror, uploaded from there; given back once it has arrived
    uint8_t* spare = nullptr;      // a spare mirror slot the expert it replaces is copied back into, or null
    int64_t out = -1;              // that expert (layer * n_expert + expert)
    cudaEvent_t freed = nullptr;   // card_far_: the expert it replaces is in its spare already, copied on st_
    bool wait_freed = false;
};

struct Engine::ActiveProtectScope {
    std::vector<int>& vec;
    size_t prev_size;
    ActiveProtectScope(Engine& root, const int* seqs, int n) : vec(root.active_protect_seqs_), prev_size(vec.size()) {
        if (seqs && n > 0) vec.insert(vec.end(), seqs, seqs + n);
    }
    ~ActiveProtectScope() noexcept { vec.resize(prev_size); }
    ActiveProtectScope(const ActiveProtectScope&) = delete;
    ActiveProtectScope& operator=(const ActiveProtectScope&) = delete;
};

struct Engine::CudaAggLayerWsTmaScope {
    Engine& eng;
    bool active = false;
    CudaAggLayerWsTmaScope(Engine& e, int il, bool enable) : eng(e), active(enable) {
        if (active) eng.prepare_cuda_agg_layer_ws_tma(il);
    }
    ~CudaAggLayerWsTmaScope() {
        if (active) eng.clear_cuda_agg_layer_ws_tma(false);
    }
    CudaAggLayerWsTmaScope(const CudaAggLayerWsTmaScope&) = delete;
    CudaAggLayerWsTmaScope& operator=(const CudaAggLayerWsTmaScope&) = delete;
};

namespace engine_detail {

struct AgainGuard {
    size_t& again;
    explicit AgainGuard(size_t& a) noexcept : again(a) { again = 0; }
    ~AgainGuard() noexcept { again = SIZE_MAX; }
    AgainGuard(const AgainGuard&) = delete;
    AgainGuard& operator=(const AgainGuard&) = delete;
};

// cover() with no paged BasinKV promise: it maps pages for rows no write takes cold blocks for
struct MapOnly {
    bool& on;
    bool was;
    explicit MapOnly(bool& f) : on(f), was(f) { on = true; }
    ~MapOnly() { on = was; }
};

#if defined(STRATA_GPU_METAL)
struct MetalPendingFreeGuard {
    MetalPendingFreeSnapshot& dst;
    MetalPendingFreeSnapshot prev;
    MetalPendingFreeGuard(MetalPendingFreeSnapshot& slot, const MetalPendingFreeSnapshot& next) noexcept
        : dst(slot), prev(slot) {
        dst = next;
    }
    ~MetalPendingFreeGuard() { dst = prev; }
    MetalPendingFreeGuard(const MetalPendingFreeGuard&) = delete;
    MetalPendingFreeGuard& operator=(const MetalPendingFreeGuard&) = delete;
};
#endif

inline constexpr size_t up_to(size_t n, size_t grain) noexcept { return (n + grain - 1) / grain * grain; }

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of up to 32 rows, one for those of up to 128, and one for the experts with more.  Narrower
// widths saved less work than their launches cost.
#if defined(STRATA_GPU_METAL)
inline constexpr int kTile[] = {16, 32};
#else
inline constexpr int kTile[] = {32, 128};
#endif
inline constexpr int kClasses = (int) (sizeof(kTile) / sizeof(kTile[0])) + 1;
inline constexpr int kMaxStagedTiles = 8;   // the most size classes STRATA_POLY_STAGED_TILES makes of the staged experts

inline int tile_class(int rows) noexcept {
    int c = 0;
    while (c < kClasses - 1 && rows > kTile[c]) ++c;
    return c;
}

inline constexpr uint64_t kMetalSmallRamBytes = kMetalSmallRamThresholdBytes;

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> inline void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.u_bytes > 0 && L.gu_stride == L.gu_bytes) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// expert_bytes() of each run of L's experts that take() takes, a run of neighbours in one call
template <class P, class F> inline void expert_runs(const Layer& L, int n_expert, P&& take, F&& f) {
    for (int e = 0; e < n_expert;) {
        if (!take(e)) {
            ++e;
            continue;
        }
        int g = e + 1;
        while (g < n_expert && take(g)) ++g;
        expert_bytes(L, e, g, f);
        e = g;
    }
}

// Defined once in engine.cpp:
size_t page_bytes();
void drop_pages(const uint8_t* p, size_t n);
std::string memlock_kib();
bool is_external_draft(const std::string& p);
size_t ram_available(bool* own = nullptr);
size_t ram_available_phys();
size_t ram_available_commit();
void free_pieces(std::vector<MirrorPiece>& pieces);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
uint8_t* host_alloc(size_t bytes);
void host_free(void* p);
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
void free_bulk_pin_slab(BulkPinSlab& s) noexcept;
void free_bulk_pin_slabs(std::vector<BulkPinSlab>& slabs) noexcept;
#endif

#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
int win_pvm_stage_mode() noexcept;
void win_prefetch_virtual_ranges(const std::vector<std::pair<const uint8_t*, size_t>>& ranges,
                                 const std::atomic<bool>* cancel = nullptr) noexcept;
#endif

#if defined(STRATA_GPU_METAL)
void drop_file_pages(const void* p, size_t n);
#endif

#if defined(STRATA_USE_HIP)
bool is_hip_igpu(int dev);
#endif

#if defined(__linux__) && defined(STRATA_USE_HIP)
int hip_uma_drop_mode();
uint64_t linux_hip_carveout_free_bytes(int dev);
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
bool resolve_cuda_agg_async_stage() noexcept;
int resolve_cuda_agg_win_outer_cap(int ring_stage, bool* env_explicit = nullptr) noexcept;
#endif

// Defined once in engine_vmm.cpp:
#ifdef STRATA_VMM_EQUAL_PIECES
bool arena_equal_pieces();
bool vmm_equal_pieces();
inline constexpr size_t vmm_unit(size_t grain) noexcept { return up_to(size_t(2) << 20, grain); }
size_t vmm_piece(size_t reserved, size_t first, size_t bytes, size_t piece, size_t unit);
#endif

// Effective embedded nextn_predict_layers: subtract only when trailing blocks hold nextn tensors (#1330).
template <class GgufT>
inline int effective_nextn_layers(const GgufT& g, const std::string& arch, uint64_t block_count) {
    const auto* nextn = g.get(arch + ".nextn_predict_layers");
    if (!nextn || nextn->u == 0) return 0;
    if (nextn->u > block_count)
        throw std::runtime_error("invalid nextn_predict_layers (" + std::to_string(nextn->u) + ")");
    const uint64_t cand = block_count - nextn->u;
    const std::string pfx = "blk." + std::to_string(cand) + ".";
    const bool has_nextn = g.find(pfx + "nextn.eh_proj.weight") || g.find(pfx + "nextn.enorm.weight");
    return has_nextn ? (int) nextn->u : 0;
}

}  // namespace engine_detail

}  // namespace strata::poly
