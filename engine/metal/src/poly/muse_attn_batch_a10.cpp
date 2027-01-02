// metal/src/poly/muse_attn_batch_a10.cpp - Opt-in Apple10 Metal 4 MPP Batched Multi-Slot Attention,
// Fused Batched K+V Store, and 13L Global 2-Segment CoW Cascade Attention for Muse Glimmer
// (head_dim == 128, GQA in {4, 8, 16, 32}, KV formats fp16 / q8_0 / nvfp4).
// All pipelines compile with fast_math = false (MTL::MathModeSafe) for exact -INFINITY, NaN,
// and UE4M3/E2M1 bit-math. Compiles 0 pipelines and allocates 0 bytes of scratch when disabled.
#include "muse_attn_batch_a10.hpp"
#include "muse_attn_batch_a10_msl.hpp"
#include "muse_attn_q8_v3_msl.hpp"
#include "attn_q8_mpp.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kMuseMaxSlots = 64;
constexpr int kMuseMaxChunkRows = 256;
constexpr int kMuseHeadDim = 128;
constexpr size_t kMusePartBytes = size_t(24) << 20;   // 24 MiB split-K partial scratch (lazy, 0 B when OFF)
constexpr size_t kMuseQPackBytes = size_t(4) << 20;   // 4 MiB packed FP16 Q scratch for devq (lazy, 0 B when OFF)

std::atomic<int> g_override_muse_attn_batch{-1};
std::atomic<int> g_override_muse_kv_cow{-1};
std::atomic<int> g_override_muse_attn_batch_devq{-1};
std::atomic<bool> g_muse_pipelines_probed{false};
std::atomic<bool> g_muse_devq_pipelines_probed{false};
std::atomic<bool> g_muse_v3_pipelines_probed{false};
std::atomic<bool> g_muse_cow_v3_probed{false};
std::atomic<bool> g_muse_cow_v1_probed{false};

bool muse_attn_batch_flag_on() noexcept {
    const int ov = g_override_muse_attn_batch.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::metal_tier_defaults_now().muse_attn_batch;
}

bool muse_kv_cow_flag_on() noexcept {
    const int ov = g_override_muse_kv_cow.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::metal_tier_defaults_now().muse_kv_cow;
}

bool muse_attn_batch_devq_flag_on() noexcept {
    const int ov = g_override_muse_attn_batch_devq.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (metal_detail::metal_force_m3_enabled()) return false;
    return metal_detail::metal_tier_defaults_now().muse_attn_batch_devq;
}

bool muse_attn_batch_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           !metal_detail::metal_force_m3_enabled() &&
           metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

// ---- Host/Device shared constant-buffer argument structs (all <= 4096 B for Metal setBytes) ----

struct MuseKvStoreArgs {
    const void* k_in = nullptr;
    const void* v_in = nullptr;
    void*       dst_k[kMuseMaxSlots]{};
    void*       dst_ks[kMuseMaxSlots]{};
    void*       dst_v[kMuseMaxSlots]{};
    void*       dst_vs[kMuseMaxSlots]{};
    int32_t     slot_row_off[kMuseMaxSlots]{};
    int32_t     slot_first_row[kMuseMaxSlots]{};
    int32_t     slot_pos_adj[kMuseMaxSlots]{};
    uint8_t     row_slot[kMuseMaxChunkRows]{};
    int32_t     chunk_rows = 0;
    int32_t     n_kv = 0;
    int32_t     ring = 0;
    int32_t     pad = 0;
};
static_assert(sizeof(MuseKvStoreArgs) == 3104);
static_assert(sizeof(MuseKvStoreArgs) <= 4096);

struct MuseBatchPackQArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    int32_t     slot_src_row[kMuseMaxSlots]{};
    int32_t     slot_n_tokens[kMuseMaxSlots]{};
    int32_t     n_slots = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     q_stride_m = 0;
    float       scale = 0.0f;
    int32_t     pad0 = 0;
};
static_assert(sizeof(MuseBatchPackQArgs) == 552);
static_assert(sizeof(MuseBatchPackQArgs) <= 4096);

struct MuseBatchAttnArgs {
    const void* q = nullptr;
    const void* q_pack = nullptr;
    void*       out = nullptr;
    void*       part_o = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    const void* k_ptr[kMuseMaxSlots]{};
    const void* ks_ptr[kMuseMaxSlots]{};
    const void* v_ptr[kMuseMaxSlots]{};
    const void* vs_ptr[kMuseMaxSlots]{};
    int32_t     slot_src_row[kMuseMaxSlots]{};
    int32_t     slot_part_row[kMuseMaxSlots]{};
    int32_t     slot_n_tokens[kMuseMaxSlots]{};
    int32_t     slot_pos0[kMuseMaxSlots]{};
    int32_t     slot_pfx_len[kMuseMaxSlots]{};
    int32_t     slot_split_off[kMuseMaxSlots]{};
    int32_t     n_slots = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     window = 0;
    int32_t     ring = 0;
    int32_t     n_splits = 1;
    int32_t     part_stride = 0;
    int32_t     q_stride_m = 0;
    float       scale = 0.0f;
    int32_t     pad0 = 0;
};
static_assert(sizeof(MuseBatchAttnArgs) == 3672);
static_assert(sizeof(MuseBatchAttnArgs) <= 4096);

struct MuseCowPackQArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    int32_t     group_src_rows[kMuseMaxChunkRows]{};
    int32_t     group_rows = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     padded_m = 0;
    float       scale = 0.0f;
    int32_t     pad = 0;
};
static_assert(sizeof(MuseCowPackQArgs) == 1064);
static_assert(sizeof(MuseCowPackQArgs) <= 4096);

struct MuseCowPfxArgs {
    const void* q = nullptr;
    const void* pfx_k = nullptr;
    const void* pfx_ks = nullptr;
    const void* pfx_v = nullptr;
    const void* pfx_vs = nullptr;
    void*       part_o = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    int32_t     group_src_rows[kMuseMaxChunkRows]{};
    int32_t     group_part_rows[kMuseMaxChunkRows]{};
    int32_t     group_rows = 0;
    int32_t     pfx_len = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     n_splits = 1;
    int32_t     part_stride = 1;
    int32_t     q_stride_m = 0;
    float       scale = 0.0f;
};
static_assert(sizeof(MuseCowPfxArgs) == 2144);
static_assert(sizeof(MuseCowPfxArgs) <= 4096);

struct MuseJoinArgs {
    const void* part_o = nullptr;
    const void* part_m = nullptr;
    const void* part_l = nullptr;
    void*       out = nullptr;
    int32_t     row_out_idx[kMuseMaxChunkRows]{};
    int32_t     row_n_splits[kMuseMaxChunkRows]{};
    int32_t     chunk_rows = 0;
    int32_t     n_head = 0;
    int32_t     part_stride = 1;
    int32_t     pad = 0;
};
static_assert(sizeof(MuseJoinArgs) == 2096);
static_assert(sizeof(MuseJoinArgs) <= 4096);


// ---- Lazy pipeline table & per-stream scratch ----

struct MuseAttnBatchPipelines {
    MTL::ComputePipelineState* store[3]{};        // [fmt]
    MTL::ComputePipelineState* batch_q16[3]{};    // [fmt]
    MTL::ComputePipelineState* batch_q32[3]{};    // [fmt]
    MTL::ComputePipelineState* batch_q64[3]{};    // [fmt]
    MTL::ComputePipelineState* cow_pack_q = nullptr;
    MTL::ComputePipelineState* cow_q16[3]{};      // [fmt]
    MTL::ComputePipelineState* cow_q32[3]{};      // [fmt]
    MTL::ComputePipelineState* cow_q64_devq[3]{}; // [fmt]
    MTL::ComputePipelineState* join = nullptr;
    bool ready = false;
};

const MuseAttnBatchPipelines& muse_attn_batch_pipelines() noexcept {
    static const MuseAttnBatchPipelines pipes = [] {
        g_muse_pipelines_probed.store(true, std::memory_order_release);
        MuseAttnBatchPipelines out;
        try {
            auto get = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = metal_detail::pipeline(
                    metal_detail::kMuseAttnBatchLibName, metal_detail::kMuseAttnBatchMslSource, fn, err, /*fast_math=*/false);
                return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
            };
            static constexpr const char* kStoreNames[3] = {
                "muse_batch_kv_store_f16",
                "muse_batch_kv_store_q8",
                "muse_batch_kv_store_nvfp4",
            };
            static constexpr const char* kBatchQ16Names[3] = {
                "muse_batch_attn_f16_q16_k32",
                "muse_batch_attn_q8_q16_k32",
                "muse_batch_attn_nvfp4_q16_k32",
            };
            static constexpr const char* kBatchQ32Names[3] = {
                "muse_batch_attn_f16_q32_k32",
                "muse_batch_attn_q8_q32_k32",
                "muse_batch_attn_nvfp4_q32_k32",
            };
            static constexpr const char* kBatchQ64Names[3] = {
                "muse_batch_attn_f16_q64_k32",
                "muse_batch_attn_q8_q64_k32",
                "muse_batch_attn_nvfp4_q64_k32",
            };
            static constexpr const char* kCowQ16Names[3] = {
                "muse_cow_pfx_f16_q16_k32",
                "muse_cow_pfx_q8_q16_k32",
                "muse_cow_pfx_nvfp4_q16_k32",
            };
            static constexpr const char* kCowQ32Names[3] = {
                "muse_cow_pfx_f16_q32_k32",
                "muse_cow_pfx_q8_q32_k32",
                "muse_cow_pfx_nvfp4_q32_k32",
            };
            static constexpr const char* kCowQ64Names[3] = {
                "muse_cow_pfx_f16_q64_k64_devq",
                "muse_cow_pfx_q8_q64_k64_devq",
                "muse_cow_pfx_nvfp4_q64_k32_devq",
            };

            bool ok = true;
            for (int f = 0; f < 3; ++f) {
                out.store[f]        = get(kStoreNames[f], 128u);
                out.batch_q16[f]    = get(kBatchQ16Names[f], 128u);
                out.batch_q32[f]    = get(kBatchQ32Names[f], 128u);
                out.batch_q64[f]    = get(kBatchQ64Names[f], 128u);
                out.cow_q16[f]      = get(kCowQ16Names[f], 128u);
                out.cow_q32[f]      = get(kCowQ32Names[f], 128u);
                out.cow_q64_devq[f] = get(kCowQ64Names[f], 128u);
                ok = ok && out.store[f] && out.batch_q16[f] && out.batch_q32[f] && out.batch_q64[f] &&
                     out.cow_q16[f] && out.cow_q32[f] && out.cow_q64_devq[f];
            }
            out.cow_pack_q = get("muse_cow_pack_q", 128u);
            out.join       = get("muse_batch_attn_join", 32u);
            out.ready = ok && out.cow_pack_q && out.join;
        } catch (...) {
            out = {};
        }
        return out;
    }();
    return pipes;
}

bool metal_muse_attn_batch_pipelines_ready() noexcept {
    return muse_attn_batch_pipelines().ready;
}

struct MuseAttnBatchDevqPipelines {
    MTL::ComputePipelineState* pack_q_slots = nullptr;
    MTL::ComputePipelineState* batch_q8_q32_k64_devq = nullptr;
    MTL::ComputePipelineState* cow_q8_q64_k64_devq_pv = nullptr;
    bool ready = false;
};

const MuseAttnBatchDevqPipelines& muse_attn_batch_devq_pipelines() noexcept {
    static const MuseAttnBatchDevqPipelines pipes = [] {
        g_muse_devq_pipelines_probed.store(true, std::memory_order_release);
        MuseAttnBatchDevqPipelines out;
        try {
            auto get = [](const char* fn, uint32_t min_th) -> MTL::ComputePipelineState* {
                std::string err;
                auto* p = metal_detail::pipeline(
                    metal_detail::kMuseAttnBatchLibName, metal_detail::kMuseAttnBatchMslSource, fn, err, /*fast_math=*/false);
                return (p != nullptr && gpu::metal::max_threads(p) >= min_th) ? p : nullptr;
            };
            out.pack_q_slots           = get("muse_batch_pack_q_slots", 128u);
            out.batch_q8_q32_k64_devq  = get("muse_batch_attn_q8_q32_k64_devq", 128u);
            out.cow_q8_q64_k64_devq_pv = get("muse_cow_pfx_q8_q64_k64_devq_pv", 128u);
            out.ready = (out.pack_q_slots != nullptr &&
                         out.batch_q8_q32_k64_devq != nullptr &&
                         out.cow_q8_q64_k64_devq_pv != nullptr);
        } catch (...) {
            out = {};
        }
        return out;
    }();
    return pipes;
}

bool metal_muse_attn_batch_devq_pipelines_ready() noexcept {
    return muse_attn_batch_devq_pipelines().ready;
}

MTL::ComputePipelineState* muse_cow_pfx_q8_v3_pipe() noexcept {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        g_muse_v3_pipelines_probed.store(true, std::memory_order_release);
        MTL::ComputePipelineState* out = nullptr;
        try {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V3LibName,
                metal_detail::kMuseAttnQ8V3MslSource,
                "muse_cow_pfx_q8_q64_k32_16k_devq", err, /*fast_math=*/false);
            out = (p != nullptr && gpu::metal::max_threads(p) >= 128u) ? p : nullptr;
        } catch (...) {
            out = nullptr;
        }
        g_muse_cow_v3_probed.store(true, std::memory_order_release);
        return out;
    }();
    return pipe;
}

MTL::ComputePipelineState* muse_cow_pfx_q8_v1_pipe() noexcept {
    static MTL::ComputePipelineState* const pipe = []() -> MTL::ComputePipelineState* {
        g_muse_v3_pipelines_probed.store(true, std::memory_order_release);
        MTL::ComputePipelineState* out = nullptr;
        try {
            std::string err;
            auto* p = metal_detail::pipeline(
                metal_detail::kMuseAttnQ8V3LibName,
                metal_detail::kMuseAttnQ8V3MslSource,
                "muse_cow_pfx_q8_q64_k64_devq_v1", err, /*fast_math=*/false);
            out = (p != nullptr && gpu::metal::max_threads(p) >= 128u) ? p : nullptr;
        } catch (...) {
            out = nullptr;
        }
        g_muse_cow_v1_probed.store(true, std::memory_order_release);
        return out;
    }();
    return pipe;
}

struct MuseAttnBatchScratch {
    struct StreamSlot {
        void* part = nullptr;
        void* qpack = nullptr;
        bool part_tried = false;
        bool qpack_tried = false;
    };

    std::atomic<void*>  fast_stream{nullptr};
    std::atomic<bool>   fast_stream_set{false};
    std::atomic<void*>  fast_part{nullptr};
    std::atomic<void*>  fast_qpack{nullptr};
    std::atomic<size_t> total_alloc_bytes{0};

    std::mutex mu;
    std::unordered_map<void*, StreamSlot> slots;

    ~MuseAttnBatchScratch() {
        bool any = false;
        for (const auto& kv : slots) {
            if (kv.second.part || kv.second.qpack) {
                any = true;
                break;
            }
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                if (kv.second.part) gpu::free_device(kv.second.part);
                if (kv.second.qpack) gpu::free_device(kv.second.qpack);
            }
        }
    }

    void publish_fast_locked(void* stream, void* ptr, bool is_qpack) noexcept {
        if (!ptr) return;
        if (!fast_stream_set.load(std::memory_order_relaxed)) {
            fast_stream.store(stream, std::memory_order_relaxed);
            if (is_qpack) fast_qpack.store(ptr, std::memory_order_relaxed);
            else          fast_part.store(ptr, std::memory_order_relaxed);
            fast_stream_set.store(true, std::memory_order_release);
        } else if (fast_stream.load(std::memory_order_relaxed) == stream) {
            if (is_qpack) fast_qpack.store(ptr, std::memory_order_release);
            else          fast_part.store(ptr, std::memory_order_release);
        }
    }

    bool ensure(void* stream, bool need_part, bool need_qpack,
                void*& out_part, void*& out_qpack) noexcept {
        out_part = nullptr;
        out_qpack = nullptr;
        if (!need_part && !need_qpack) return true;
        if (fast_stream_set.load(std::memory_order_acquire) &&
            fast_stream.load(std::memory_order_relaxed) == stream) {
            void* p = need_part ? fast_part.load(std::memory_order_acquire) : nullptr;
            void* q = need_qpack ? fast_qpack.load(std::memory_order_acquire) : nullptr;
            if ((!need_part || p != nullptr) && (!need_qpack || q != nullptr)) {
                out_part = p;
                out_qpack = q;
                return true;
            }
        }
        try {
            std::lock_guard<std::mutex> lk(mu);
            StreamSlot& sl = slots[stream];
            const bool need_alloc_part  = need_part  && !sl.part;
            const bool need_alloc_qpack = need_qpack && !sl.qpack;
            if ((need_alloc_part || need_alloc_qpack) &&
                gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
                return false;
            }
            if (need_part && !sl.part_tried) {
                sl.part_tried = true;
                if (gpu::malloc_device_raw(&sl.part, kMusePartBytes) != gpu::kSuccess) {
                    (void) gpu::get_last_error();
                    sl.part = nullptr;
                }
                if (sl.part) {
                    total_alloc_bytes.fetch_add(kMusePartBytes, std::memory_order_relaxed);
                    publish_fast_locked(stream, sl.part, /*is_qpack=*/false);
                }
            }
            if (need_qpack && !sl.qpack_tried) {
                sl.qpack_tried = true;
                if (gpu::malloc_device_raw(&sl.qpack, kMuseQPackBytes) != gpu::kSuccess) {
                    (void) gpu::get_last_error();
                    sl.qpack = nullptr;
                }
                if (sl.qpack) {
                    total_alloc_bytes.fetch_add(kMuseQPackBytes, std::memory_order_relaxed);
                    publish_fast_locked(stream, sl.qpack, /*is_qpack=*/true);
                }
            }
            if ((need_part && !sl.part) || (need_qpack && !sl.qpack)) return false;
            out_part = need_part ? sl.part : nullptr;
            out_qpack = need_qpack ? sl.qpack : nullptr;
            return true;
        } catch (...) {
            return false;
        }
    }
};

MuseAttnBatchScratch& muse_attn_batch_scratch() noexcept {
    static MuseAttnBatchScratch sc;
    return sc;
}

// ---- Validation, Chunking, and Dispatch Helpers ----

inline bool fmt_valid(MuseKvFmt fmt) noexcept {
    return fmt == MuseKvFmt::Fp16 || fmt == MuseKvFmt::Q8_0 || fmt == MuseKvFmt::Nvfp4;
}

inline int fmt_idx(MuseKvFmt fmt) noexcept {
    return static_cast<int>(fmt);
}

inline uint64_t kv_side_row_bytes(MuseKvFmt fmt, int n_kv) noexcept {
    if (fmt == MuseKvFmt::Fp16)  return uint64_t(n_kv) * 256ULL;
    if (fmt == MuseKvFmt::Q8_0)  return uint64_t(n_kv) * 136ULL;
    return uint64_t(n_kv) * 72ULL;
}

inline bool kv_ptr_aligned(const void* p, MuseKvFmt fmt) noexcept {
    if (!p) return false;
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    if (fmt == MuseKvFmt::Nvfp4) return (u & 7u) == 0u;
    return (u & 15u) == 0u;
}

inline bool scale_ptr_aligned(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 1u) == 0u;
}

bool any_slot_has_cow(const MuseSlotKvDesc* slots, int n_slots) noexcept {
    if (!slots || n_slots <= 0) return false;
    for (int i = 0; i < n_slots; ++i) {
        if (slots[i].pfx_len > 0) return true;
    }
    return false;
}

bool dispatch_allowed() noexcept {
    return metal_muse_attn_batch_enabled() || metal_muse_kv_cow_enabled();
}

bool validate_slots_common(const MuseSlotKvDesc* slots, int n_slots, int total_rows,
                           MuseKvFmt fmt, int n_kv, int head_dim, int window, int ring,
                           bool need_pfx_ptrs) noexcept {
    if (!slots || n_slots < 1 || n_slots > kMuseMaxSlots || total_rows < 1 ||
        !fmt_valid(fmt) || n_kv < 1 || head_dim != kMuseHeadDim) {
        return false;
    }
    if (window < 0 || ring < 0) return false;
    if ((window > 0) != (ring > 0)) return false;

    for (int i = 0; i < n_slots; ++i) {
        const MuseSlotKvDesc& s = slots[i];
        if (s.n_tokens < 1 || s.row_off < 0 || s.row_off > total_rows - s.n_tokens) return false;
        if (s.pos0 < 0 || s.pfx_len < 0) return false;
        if (s.pos0 > int64_t(INT32_MAX) - int64_t(s.n_tokens)) return false;
        if (ring > 0 && s.pfx_len != 0) return false;
        if (s.pfx_len > 0) {
            if ((s.pfx_len % 64) != 0 || s.pos0 < s.pfx_len) return false;
            if (s.pfx_len > int64_t(INT32_MAX)) return false;
            if (need_pfx_ptrs) {
                if (!kv_ptr_aligned(s.pfx_k, fmt) || !kv_ptr_aligned(s.pfx_v, fmt)) return false;
                if (fmt == MuseKvFmt::Q8_0 && (!scale_ptr_aligned(s.pfx_ks) || !scale_ptr_aligned(s.pfx_vs))) {
                    return false;
                }
            }
        }
        if (!kv_ptr_aligned(s.sfx_k, fmt) || !kv_ptr_aligned(s.sfx_v, fmt)) return false;
        if (fmt == MuseKvFmt::Q8_0 && (!scale_ptr_aligned(s.sfx_ks) || !scale_ptr_aligned(s.sfx_vs))) {
            return false;
        }
    }
    return true;
}

bool validate_attn_shape(const float* q, float* out, int n_head, int n_kv, float scale) noexcept {
    if (!q || !out || n_head < 1 || n_head > 256 || n_kv < 1 || (n_head % n_kv) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(out)) & 15u) != 0u) return false;
    if (!std::isfinite(scale)) return false;
    const int gqa = n_head / n_kv;
    return gqa == 4 || gqa == 8 || gqa == 16 || gqa == 32;
}

struct ChunkSlice {
    MuseSlotKvDesc slots[kMuseMaxSlots];
    int n_slots = 0;
    int chunk_rows = 0;
};

void build_chunks(const MuseSlotKvDesc* slots, int n_slots, int max_chunk_rows,
                  std::vector<ChunkSlice>& out) {
    out.clear();
    ChunkSlice cur{};
    auto flush = [&]() {
        if (cur.n_slots > 0) {
            out.push_back(cur);
            cur = {};
        }
    };
    for (int i = 0; i < n_slots; ++i) {
        const MuseSlotKvDesc& src = slots[i];
        int off = 0;
        while (off < src.n_tokens) {
            if (cur.chunk_rows >= max_chunk_rows || cur.n_slots >= kMuseMaxSlots) flush();
            const int take = std::min(src.n_tokens - off, max_chunk_rows - cur.chunk_rows);
            MuseSlotKvDesc sub = src;
            sub.row_off = src.row_off + off;
            sub.n_tokens = take;
            sub.pos0 = src.pos0 + int64_t(off);
            cur.slots[cur.n_slots++] = sub;
            cur.chunk_rows += take;
            off += take;
        }
    }
    flush();
}

int pick_batch_splits(int n_slots, int n_kv, int n_q_tiles_max,
                      int64_t max_klen, int max_splits_by_buf, int cores) noexcept {
    if (max_klen <= 256 || max_splits_by_buf <= 1) return 1;
    const int base_tgs = std::max(1, n_slots * n_kv * n_q_tiles_max);
    const int target_tgs = std::max(cores * 4, 256);
    const int want = (target_tgs + base_tgs - 1) / base_tgs;
    const int by_k = int(std::max<int64_t>(1, max_klen / 128));
    return std::clamp(want, 1, std::min({32, by_k, max_splits_by_buf}));
}

int pick_batch_splits_devq(int n_slots, int n_kv, int n_q_tiles_max,
                           int64_t max_klen, int max_splits_by_buf, int cores) noexcept {
    if (max_klen <= 512 || max_splits_by_buf <= 1) return 1;
    const int base_tgs = std::max(1, n_slots * n_kv * n_q_tiles_max);
    const int target_tgs = (cores >= 48) ? (cores * 4) : (cores * 8);
    int want = (target_tgs + base_tgs - 1) / base_tgs;
    if (want > 2) want = 4;
    const int by_k = int(std::clamp<int64_t>(max_klen / 512, 1, 4));
    const int ns = std::clamp(want, 1, std::min({4, by_k, max_splits_by_buf}));
    return (ns == 3) ? 2 : ns;
}

int cow_pro_64g_q64_splits(int cores, int n_kv, int m_tot, int64_t pfx_len, int max_splits) noexcept {
    if (max_splits <= 1) return 1;
    const int q_tiles_64 = std::max(1, (m_tot + 63) / 64);
    const int base_tgs = std::max(1, n_kv * q_tiles_64);
    const int by_k = int(std::max<int64_t>(1, pfx_len / 256));
    const int target_tgs = cores * 4;
    const int want = std::max(1, target_tgs / base_tgs);
    return std::clamp(want, 1, std::min({32, by_k, max_splits}));
}

struct CowGroupPlan {
    const void* pfx_k = nullptr;
    const void* pfx_ks = nullptr;
    const void* pfx_v = nullptr;
    const void* pfx_vs = nullptr;
    int64_t     pfx_len = 0;
    int         slot_indices[kMuseMaxSlots]{};
    int         n_group_slots = 0;
    int         group_rows = 0;
    int         q_tile = 16;
    int         k_tile = 32;
    int         threads = 128;
    int         padded_m = 0;
    bool        use_devq = false;
    MuseCowPfxQ8Kernel         q8_kernel = MuseCowPfxQ8Kernel::Baseline_64x64;
    MTL::ComputePipelineState* q8_pipe = nullptr;
    int         n_pfx_splits = 1;
};

struct ChunkAttnPlan {
    bool has_cow = false;
    bool need_part = false;
    bool need_qpack = false;
    int  part_stride = 0;
    size_t pm_off = 0;
    size_t pl_off = 0;
    size_t part_total_b = 0;

    std::vector<CowGroupPlan> cow_groups;
    int  cow_slot_indices[kMuseMaxSlots]{};
    int  cow_slot_split_off[kMuseMaxSlots]{};
    int  n_cow_slots = 0;
    bool cow_pfx_use_pv = false;
    bool cow_sfx_use_devq = false;
    int  cow_sfx_q_tile = 16;
    int  cow_sfx_q_tiles_max = 1;
    int  cow_sfx_q_stride_m = 0;
    int  cow_sfx_splits = 1;

    int  noncow_slot_indices[kMuseMaxSlots]{};
    int  n_noncow_slots = 0;
    bool noncow_use_devq = false;
    int  noncow_q_tile = 16;
    int  noncow_q_tiles_max = 1;
    int  noncow_q_stride_m = 0;
    int  noncow_splits = 1;
    MTL::ComputePipelineState* noncow_pipe = nullptr;
};

inline void pick_tgq_tile(int max_m_tot, int& q_tile, int& q_tiles_max) noexcept {
    if (max_m_tot <= 16) {
        q_tile = 16;
    } else if (max_m_tot <= 32) {
        q_tile = 32;
    } else {
        q_tile = 64;
    }
    q_tiles_max = (max_m_tot + q_tile - 1) / q_tile;
}

bool plan_chunk_attention(const ChunkSlice& chunk, MuseKvFmt fmt, int n_head, int n_kv,
                          int window, const metal_detail::MetalHwTopo& topo,
                          bool autotune, bool force_m3, bool allow_v4_probe, ChunkAttnPlan& plan) {
    plan = {};
    const int gqa = n_head / n_kv;
    const int cores = std::max(topo.gpu_cores, 1);

    constexpr size_t kUsablePartBytes = kMusePartBytes - 1024u;
    const size_t bytes_per_split = size_t(chunk.chunk_rows) * size_t(n_head) * 130u * sizeof(float);
    const int max_splits_by_buf = int(kUsablePartBytes / std::max<size_t>(size_t(1), bytes_per_split));

    int slot_to_group[kMuseMaxSlots];
    for (int i = 0; i < chunk.n_slots; ++i) slot_to_group[i] = -1;

    int max_cow_sfx_m = 0;
    int64_t max_cow_sfx_klen = 0;
    int max_noncow_m = 0;
    int64_t max_noncow_klen = 0;

    for (int i = 0; i < chunk.n_slots; ++i) {
        const MuseSlotKvDesc& s = chunk.slots[i];
        const int m_tot = s.n_tokens * gqa;
        if (s.pfx_len > 0) {
            plan.has_cow = true;
            int found = -1;
            for (int g = 0; g < int(plan.cow_groups.size()); ++g) {
                const auto& cg = plan.cow_groups[g];
                if (cg.pfx_len == s.pfx_len && cg.pfx_k == s.pfx_k && cg.pfx_v == s.pfx_v &&
                    cg.pfx_ks == s.pfx_ks && cg.pfx_vs == s.pfx_vs) {
                    found = g;
                    break;
                }
            }
            if (found < 0) {
                CowGroupPlan cg{};
                cg.pfx_k = s.pfx_k;
                cg.pfx_ks = s.pfx_ks;
                cg.pfx_v = s.pfx_v;
                cg.pfx_vs = s.pfx_vs;
                cg.pfx_len = s.pfx_len;
                found = int(plan.cow_groups.size());
                plan.cow_groups.push_back(cg);
            }
            auto& cg = plan.cow_groups[found];
            cg.slot_indices[cg.n_group_slots++] = i;
            cg.group_rows += s.n_tokens;
            slot_to_group[i] = found;

            plan.cow_slot_indices[plan.n_cow_slots++] = i;
            max_cow_sfx_m = std::max(max_cow_sfx_m, m_tot);
            max_cow_sfx_klen = std::max<int64_t>(max_cow_sfx_klen, (s.pos0 + int64_t(s.n_tokens)) - s.pfx_len);
        } else {
            plan.noncow_slot_indices[plan.n_noncow_slots++] = i;
            max_noncow_m = std::max(max_noncow_m, m_tot);
            int64_t klen = s.pos0 + int64_t(s.n_tokens);
            if (window > 0) klen = std::min<int64_t>(klen, int64_t(window) + int64_t(s.n_tokens) - 1);
            max_noncow_klen = std::max<int64_t>(max_noncow_klen, klen);
        }
    }

    if (plan.has_cow && max_splits_by_buf < 2) return false;

    const bool devq_on = (fmt == MuseKvFmt::Q8_0) && metal_muse_attn_batch_devq_enabled();
    int required_stride = 0;
    if (plan.has_cow) {
        const int max_sfx_budget = std::max(1, std::min(8, max_splits_by_buf - 1));
        if (devq_on && max_cow_sfx_m > 16) {
            const int cand_stride = ((max_cow_sfx_m + 31) / 32) * 32;
            const size_t qpack_need =
                size_t(plan.n_cow_slots) * size_t(n_kv) * size_t(cand_stride) * 128u * 2u;
            if (qpack_need <= kMuseQPackBytes) {
                plan.cow_sfx_use_devq = true;
                plan.cow_sfx_q_tile = 32;
                plan.cow_sfx_q_tiles_max = (max_cow_sfx_m + 31) / 32;
                plan.cow_sfx_q_stride_m = cand_stride;
                plan.need_qpack = true;
                plan.cow_sfx_splits = pick_batch_splits_devq(
                    plan.n_cow_slots, n_kv, plan.cow_sfx_q_tiles_max,
                    max_cow_sfx_klen, max_sfx_budget, cores);
            }
        }
        if (!plan.cow_sfx_use_devq) {
            pick_tgq_tile(max_cow_sfx_m, plan.cow_sfx_q_tile, plan.cow_sfx_q_tiles_max);
            plan.cow_sfx_splits = pick_batch_splits(plan.n_cow_slots, n_kv, plan.cow_sfx_q_tiles_max,
                                                    max_cow_sfx_klen, max_sfx_budget, cores);
        }
        const int max_pfx_budget = std::max(1, max_splits_by_buf - plan.cow_sfx_splits);
        for (auto& cg : plan.cow_groups) {
            const int m_tot = cg.group_rows * gqa;
            if (m_tot <= 16) {
                cg.use_devq = false;
                cg.q_tile = 16;
                cg.k_tile = 32;
                cg.padded_m = 0;
            } else if (m_tot <= 32) {
                cg.use_devq = false;
                cg.q_tile = 32;
                cg.k_tile = 32;
                cg.padded_m = 0;
            } else {
                const int cand_padded = ((m_tot + 63) / 64) * 64;
                if (size_t(n_kv) * size_t(cand_padded) * 128u * 2u <= kMuseQPackBytes) {
                    cg.use_devq = true;
                    cg.q_tile = 64;
                    cg.k_tile = (fmt == MuseKvFmt::Nvfp4) ? 32 : 64;
                    cg.padded_m = cand_padded;
                    plan.need_qpack = true;
                } else {
                    cg.use_devq = false;
                    cg.q_tile = 32;
                    cg.k_tile = 32;
                    cg.padded_m = 0;
                }
            }
            MuseCowPfxQ8Plan q8_plan = plan_muse_cow_pfx_q8(
                topo, autotune, force_m3, fmt, cg.use_devq, gqa, n_kv, m_tot, cg.pfx_len, max_pfx_budget);
            if (q8_plan.kernel == MuseCowPfxQ8Kernel::V5_128x32_RegCp ||
                q8_plan.kernel == MuseCowPfxQ8Kernel::V5_64x32_RegCp) {
                const auto v5 = muse_attn_q8_v5_pipes(allow_v4_probe);
                const bool want_128 = (q8_plan.kernel == MuseCowPfxQ8Kernel::V5_128x32_RegCp);
                const int padded_128 = ((m_tot + 127) / 128) * 128;
                const bool fits_128 = size_t(n_kv) * size_t(padded_128) * 128u * 2u <= kMuseQPackBytes;
                if (want_128 && v5.ready && v5.cow_128 != nullptr && fits_128) {
                    cg.q8_pipe = v5.cow_128;
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V5_128x32_RegCp;
                    cg.q_tile = 128;
                    cg.k_tile = 32;
                    cg.threads = 256;
                    cg.padded_m = padded_128;
                } else if (!want_128 && v5.ready && v5.cow_64 != nullptr) {
                    cg.q8_pipe = v5.cow_64;
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V5_64x32_RegCp;
                    cg.q_tile = 64;
                    cg.k_tile = 32;
                    cg.threads = 128;
                } else if (want_128 && v5.ready && v5.cow_64 != nullptr) {
                    // Fallback from V5_128x32 to V5_64x32 (e.g. padded_128 exceeded scratch).
                    cg.q8_pipe = v5.cow_64;
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V5_64x32_RegCp;
                    cg.q_tile = 64;
                    cg.k_tile = 32;
                    cg.threads = 128;
                    cg.padded_m = ((m_tot + 63) / 64) * 64;
                    q8_plan.splits = cow_pro_64g_q64_splits(cores, n_kv, m_tot, cg.pfx_len, max_pfx_budget);
                } else {
                    // Fail-closed cleanly to V4_64x32_RegSm -> V3_64x32_16k -> Baseline_64x64.
                    cg.q_tile = 64;
                    cg.threads = 128;
                    cg.padded_m = ((m_tot + 63) / 64) * 64;
                    const auto v4 = muse_attn_q8_v4_pipes(allow_v4_probe);
                    if (v4.ready && v4.cow != nullptr) {
                        cg.q8_pipe = v4.cow;
                        cg.q8_kernel = MuseCowPfxQ8Kernel::V4_64x32_RegSm;
                        cg.k_tile = 32;
                        q8_plan.splits = cow_pro_64g_q64_splits(cores, n_kv, m_tot, cg.pfx_len, max_pfx_budget);
                    } else {
                        if (allow_v4_probe || g_muse_cow_v3_probed.load(std::memory_order_acquire)) {
                            cg.q8_pipe = muse_cow_pfx_q8_v3_pipe();
                        }
                        if (cg.q8_pipe != nullptr) {
                            cg.q8_kernel = MuseCowPfxQ8Kernel::V3_64x32_16k;
                            cg.k_tile = 32;
                            q8_plan.splits = cow_pro_64g_q64_splits(cores, n_kv, m_tot, cg.pfx_len, max_pfx_budget);
                        } else {
                            q8_plan = plan_muse_cow_pfx_q8(
                                topo, /*autotune=*/false, force_m3, fmt, cg.use_devq, gqa, n_kv, m_tot,
                                cg.pfx_len, max_pfx_budget);
                        }
                    }
                }
            } else if (q8_plan.kernel == MuseCowPfxQ8Kernel::V4_64x32_RegSm) {
                const auto v4 = muse_attn_q8_v4_pipes(allow_v4_probe);
                if (v4.ready && v4.cow != nullptr) {
                    cg.q8_pipe = v4.cow;
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V4_64x32_RegSm;
                    cg.k_tile = 32;
                } else {
                    if (allow_v4_probe || g_muse_cow_v3_probed.load(std::memory_order_acquire)) {
                        cg.q8_pipe = muse_cow_pfx_q8_v3_pipe();
                    }
                    if (cg.q8_pipe != nullptr) {
                        cg.q8_kernel = MuseCowPfxQ8Kernel::V3_64x32_16k;
                        cg.k_tile = 32;
                    } else {
                        q8_plan = plan_muse_cow_pfx_q8(
                            topo, /*autotune=*/false, force_m3, fmt, cg.use_devq, gqa, n_kv, m_tot,
                            cg.pfx_len, max_pfx_budget);
                    }
                }
            } else if (q8_plan.kernel == MuseCowPfxQ8Kernel::V3_64x32_16k) {
                if (allow_v4_probe || g_muse_cow_v3_probed.load(std::memory_order_acquire)) {
                    cg.q8_pipe = muse_cow_pfx_q8_v3_pipe();
                }
                if (cg.q8_pipe != nullptr) {
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V3_64x32_16k;
                    cg.k_tile = 32;
                } else {
                    q8_plan = plan_muse_cow_pfx_q8(
                        topo, /*autotune=*/false, force_m3, fmt, cg.use_devq, gqa, n_kv, m_tot,
                        cg.pfx_len, max_pfx_budget);
                }
            } else if (q8_plan.kernel == MuseCowPfxQ8Kernel::V1_64x64_PrefetchV) {
                if (allow_v4_probe || g_muse_cow_v1_probed.load(std::memory_order_acquire)) {
                    cg.q8_pipe = muse_cow_pfx_q8_v1_pipe();
                }
                if (cg.q8_pipe != nullptr) {
                    cg.q8_kernel = MuseCowPfxQ8Kernel::V1_64x64_PrefetchV;
                    cg.k_tile = 64;
                } else {
                    q8_plan = plan_muse_cow_pfx_q8(
                        topo, /*autotune=*/false, force_m3, fmt, cg.use_devq, gqa, n_kv, m_tot,
                        cg.pfx_len, max_pfx_budget);
                }
            }
            if (cg.q8_kernel == MuseCowPfxQ8Kernel::Baseline_64x64 &&
                devq_on && cg.use_devq && fmt == MuseKvFmt::Q8_0) {
                plan.cow_pfx_use_pv = true;
            }
            cg.n_pfx_splits = q8_plan.splits;
            required_stride = std::max(required_stride, cg.n_pfx_splits + plan.cow_sfx_splits);
        }
        for (int ci = 0; ci < plan.n_cow_slots; ++ci) {
            const int si = plan.cow_slot_indices[ci];
            plan.cow_slot_split_off[ci] = plan.cow_groups[slot_to_group[si]].n_pfx_splits;
        }
    }

    if (plan.n_noncow_slots > 0) {
        const MuseBatchNonCowQ8Plan noncow_swa = plan_muse_batch_swa_q8_noncow(
            topo, autotune, force_m3, fmt, devq_on, gqa,
            plan.n_noncow_slots, n_kv, max_noncow_m, max_noncow_klen, max_splits_by_buf);
        if (noncow_swa.kernel == MuseBatchNonCowQ8Kernel::V5_64x32_RegCp ||
            noncow_swa.kernel == MuseBatchNonCowQ8Kernel::V4_64x32_RegSm) {
            MTL::ComputePipelineState* swa_pipe = nullptr;
            if (noncow_swa.kernel == MuseBatchNonCowQ8Kernel::V5_64x32_RegCp) {
                const auto v5 = muse_attn_q8_v5_pipes(allow_v4_probe);
                swa_pipe = (v5.ready && v5.batch_64 != nullptr) ? v5.batch_64 : nullptr;
            }
            if (swa_pipe == nullptr) {
                const auto v4 = muse_attn_q8_v4_pipes(allow_v4_probe);
                swa_pipe = (v4.ready && v4.batch != nullptr) ? v4.batch : nullptr;
            }
            if (swa_pipe != nullptr) {
                plan.noncow_use_devq = true;
                plan.noncow_q_tile = noncow_swa.q_tile;
                plan.noncow_q_tiles_max = noncow_swa.q_tiles_max;
                plan.noncow_q_stride_m = noncow_swa.q_stride_m;
                plan.noncow_splits = noncow_swa.splits;
                plan.noncow_pipe = swa_pipe;
                plan.need_qpack = true;
            }
        }
        if (!plan.noncow_use_devq && devq_on && max_noncow_m > 16) {
            const int cand_stride = ((max_noncow_m + 31) / 32) * 32;
            const size_t qpack_need =
                size_t(plan.n_noncow_slots) * size_t(n_kv) * size_t(cand_stride) * 128u * 2u;
            if (qpack_need <= kMuseQPackBytes) {
                plan.noncow_use_devq = true;
                plan.noncow_q_tile = 32;
                plan.noncow_q_tiles_max = (max_noncow_m + 31) / 32;
                plan.noncow_q_stride_m = cand_stride;
                plan.need_qpack = true;
                plan.noncow_splits = pick_batch_splits_devq(
                    plan.n_noncow_slots, n_kv, plan.noncow_q_tiles_max,
                    max_noncow_klen, max_splits_by_buf, cores);
            }
        }
        if (!plan.noncow_use_devq) {
            pick_tgq_tile(max_noncow_m, plan.noncow_q_tile, plan.noncow_q_tiles_max);
            plan.noncow_splits = pick_batch_splits(plan.n_noncow_slots, n_kv, plan.noncow_q_tiles_max,
                                                   max_noncow_klen, max_splits_by_buf, cores);
        }
        if (plan.noncow_splits > 1 || plan.has_cow) {
            required_stride = std::max(required_stride, plan.noncow_splits);
        }
    }

    if (required_stride > 1 || plan.has_cow) {
        plan.need_part = true;
        plan.part_stride = std::max(required_stride, 2);
        const size_t n_entries = size_t(chunk.chunk_rows) * size_t(n_head) * size_t(plan.part_stride);
        const size_t po_b = n_entries * 128u * sizeof(float);
        const size_t pm_b = n_entries * sizeof(float);
        const size_t pl_b = n_entries * sizeof(float);
        plan.pm_off = (po_b + 255u) & ~size_t(255u);
        plan.pl_off = (plan.pm_off + pm_b + 255u) & ~size_t(255u);
        plan.part_total_b = plan.pl_off + pl_b;
        if (plan.part_total_b > kMusePartBytes) return false;
    }
    return true;
}

void dispatch_kv_store_chunk(const float* k_in, const float* v_in,
                             const ChunkSlice& chunk, int total_rows,
                             MuseKvFmt fmt, int n_kv, int ring,
                             const MuseAttnBatchPipelines& pipes, void* stream) {
    MuseKvStoreArgs ka{};
    ka.k_in = k_in;
    ka.v_in = v_in;
    ka.chunk_rows = chunk.chunk_rows;
    ka.n_kv = n_kv;
    ka.ring = ring;

    const void* refs[2 + 4 * kMuseMaxSlots];
    gpu::metal::Access modes[2 + 4 * kMuseMaxSlots];
    size_t sizes[2 + 4 * kMuseMaxSlots];
    size_t n_refs = 0;

    const size_t kv_in_b = 4ULL * size_t(total_rows) * size_t(n_kv) * 128ULL;
    refs[n_refs] = k_in; modes[n_refs] = gpu::metal::Access::R; sizes[n_refs] = kv_in_b; ++n_refs;
    refs[n_refs] = v_in; modes[n_refs] = gpu::metal::Access::R; sizes[n_refs] = kv_in_b; ++n_refs;

    int cur_row = 0;
    for (int s = 0; s < chunk.n_slots; ++s) {
        const MuseSlotKvDesc& d = chunk.slots[s];
        ka.dst_k[s]  = d.sfx_k;
        ka.dst_ks[s] = d.sfx_ks;
        ka.dst_v[s]  = d.sfx_v;
        ka.dst_vs[s] = d.sfx_vs;
        ka.slot_row_off[s] = d.row_off;
        ka.slot_first_row[s] = cur_row;
        ka.slot_pos_adj[s] = (ring > 0) ? int32_t(d.pos0 % int64_t(ring))
                                        : int32_t(d.pos0 - d.pfx_len);
        for (int t = 0; t < d.n_tokens; ++t) {
            ka.row_slot[cur_row + t] = uint8_t(s);
        }
        cur_row += d.n_tokens;

        refs[n_refs] = d.sfx_k; modes[n_refs] = gpu::metal::Access::W; sizes[n_refs] = 0; ++n_refs;
        refs[n_refs] = d.sfx_v; modes[n_refs] = gpu::metal::Access::W; sizes[n_refs] = 0; ++n_refs;
        if (fmt == MuseKvFmt::Q8_0) {
            refs[n_refs] = d.sfx_ks; modes[n_refs] = gpu::metal::Access::W; sizes[n_refs] = 0; ++n_refs;
            refs[n_refs] = d.sfx_vs; modes[n_refs] = gpu::metal::Access::W; sizes[n_refs] = 0; ++n_refs;
        }
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t in_b  = 2ULL * 4ULL * uint64_t(chunk.chunk_rows) * uint64_t(n_kv) * 128ULL;
        const uint64_t out_b = 2ULL * uint64_t(chunk.chunk_rows) * kv_side_row_bytes(fmt, n_kv);
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::KvCopy, in_b + out_b, 0);
    }

    auto st = static_cast<gpu::Stream>(stream);
    auto rc = gpu::metal::dispatch(st, pipes.store[fmt_idx(fmt)], &ka, sizeof(ka),
                                   {uint32_t(chunk.chunk_rows), uint32_t(n_kv * 2), 1u},
                                   {128u, 1u, 1u}, 0,
                                   {refs, n_refs, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
}

inline MTL::ComputePipelineState* pick_batch_pipe(const MuseAttnBatchPipelines& pipes,
                                                  MuseKvFmt fmt, int q_tile) noexcept {
    const int fi = fmt_idx(fmt);
    if (q_tile == 16) return pipes.batch_q16[fi];
    if (q_tile == 32) return pipes.batch_q32[fi];
    return pipes.batch_q64[fi];
}

size_t dispatch_pack_q_slots(const float* q, size_t q_total_b, void* qpack_ptr,
                             const ChunkSlice& chunk, const int* slot_indices, int n_slots,
                             int n_head, int n_kv, int q_stride_m, float scale,
                             bool prof_on, MTL::ComputePipelineState* pack_pipe, gpu::Stream st) {
    const size_t qp_b = 2ULL * size_t(n_slots) * size_t(n_kv) * size_t(q_stride_m) * 128ULL;
    MuseBatchPackQArgs pa{};
    pa.q_in = q;
    pa.q_out = qpack_ptr;
    for (int i = 0; i < n_slots; ++i) {
        const MuseSlotKvDesc& d = chunk.slots[slot_indices[i]];
        pa.slot_src_row[i]  = d.row_off;
        pa.slot_n_tokens[i] = d.n_tokens;
    }
    pa.n_slots = n_slots;
    pa.n_head = n_head;
    pa.n_kv = n_kv;
    pa.q_stride_m = q_stride_m;
    pa.scale = scale;

    if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
    const void* refs_p[2] = {q, qpack_ptr};
    const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes_p[2] = {q_total_b, qp_b};
    const uint32_t pack_tgs = uint32_t(
        (size_t(n_slots) * size_t(n_kv) * size_t(q_stride_m) + 3u) / 4u);
    auto rc = gpu::metal::dispatch(st, pack_pipe, &pa, sizeof(pa),
                                   {pack_tgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                                   {refs_p, 2, true, nullptr, modes_p, sizes_p});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return qp_b;
}

void dispatch_attend_chunk(const float* q, float* out,
                           const ChunkSlice& chunk, const ChunkAttnPlan& plan,
                           int total_rows, MuseKvFmt fmt, int n_head, int n_kv,
                           float scale, int window, int ring,
                           void* base_part, void* qpack_ptr,
                           const MuseAttnBatchPipelines& pipes,
                           const MuseAttnBatchDevqPipelines* devq_pipes, void* stream) {
    const bool prof_on = __builtin_expect(strata::poly::metal_prof_any_active(), 0);
    const size_t q_total_b = 4ULL * size_t(total_rows) * size_t(n_head) * 128ULL;
    const uint64_t kv_rb = kv_side_row_bytes(fmt, n_kv);
    const int fi = fmt_idx(fmt);
    auto st = static_cast<gpu::Stream>(stream);

    int slot_part_row[kMuseMaxSlots]{};
    int cur_row = 0;
    for (int s = 0; s < chunk.n_slots; ++s) {
        slot_part_row[s] = cur_row;
        cur_row += chunk.slots[s].n_tokens;
    }

    void* part_o = nullptr;
    void* part_m = nullptr;
    void* part_l = nullptr;
    if (plan.need_part) {
        auto* pb = static_cast<uint8_t*>(base_part);
        part_o = pb;
        part_m = pb + plan.pm_off;
        part_l = pb + plan.pl_off;
    }

    MuseJoinArgs ja{};
    if (plan.need_part) {
        ja.part_o = part_o;
        ja.part_m = part_m;
        ja.part_l = part_l;
        ja.out = out;
        ja.chunk_rows = chunk.chunk_rows;
        ja.n_head = n_head;
        ja.part_stride = plan.part_stride;
        for (int s = 0; s < chunk.n_slots; ++s) {
            const MuseSlotKvDesc& d = chunk.slots[s];
            for (int t = 0; t < d.n_tokens; ++t) {
                ja.row_out_idx[slot_part_row[s] + t] = d.row_off + t;
            }
        }
    }

    // ---- Stage 1: Shared-Prefix 2-Segment CoW Cascade (1 dispatch per unique prefix slab) ----
    for (const auto& cg : plan.cow_groups) {
        const int gqa = n_head / n_kv;
        const int m_tot = cg.group_rows * gqa;
        const int q_tiles = (m_tot + cg.q_tile - 1) / cg.q_tile;

        MuseCowPfxArgs ca{};
        int gi = 0;
        for (int k = 0; k < cg.n_group_slots; ++k) {
            const int si = cg.slot_indices[k];
            const MuseSlotKvDesc& d = chunk.slots[si];
            for (int t = 0; t < d.n_tokens; ++t) {
                ca.group_src_rows[gi]  = d.row_off + t;
                ca.group_part_rows[gi] = slot_part_row[si] + t;
                ja.row_n_splits[slot_part_row[si] + t] = cg.n_pfx_splits + plan.cow_sfx_splits;
                ++gi;
            }
        }

        const void* q_arg = q;
        size_t q_in_b = q_total_b;
        if (cg.use_devq) {
            const size_t qp_b = 2ULL * size_t(n_kv) * size_t(cg.padded_m) * 128ULL;
            MuseCowPackQArgs pa{};
            pa.q_in = q;
            pa.q_out = qpack_ptr;
            std::memcpy(pa.group_src_rows, ca.group_src_rows, size_t(cg.group_rows) * sizeof(int32_t));
            pa.group_rows = cg.group_rows;
            pa.n_head = n_head;
            pa.n_kv = n_kv;
            pa.padded_m = cg.padded_m;
            pa.scale = scale;

            if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
            const void* refs_p[2] = {q, qpack_ptr};
            const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes_p[2] = {q_total_b, qp_b};
            const uint32_t pack_tgs = uint32_t((size_t(n_kv) * size_t(cg.padded_m) + 3u) / 4u);
            auto rc = gpu::metal::dispatch(st, pipes.cow_pack_q, &pa, sizeof(pa),
                                           {pack_tgs, 1u, 1u}, {128u, 1u, 1u}, 0,
                                           {refs_p, 2, true, nullptr, modes_p, sizes_p});
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            q_arg = qpack_ptr;
            q_in_b = qp_b;
        }

        ca.q = q_arg;
        ca.pfx_k = cg.pfx_k;
        ca.pfx_ks = cg.pfx_ks;
        ca.pfx_v = cg.pfx_v;
        ca.pfx_vs = cg.pfx_vs;
        ca.part_o = part_o;
        ca.part_m = part_m;
        ca.part_l = part_l;
        ca.group_rows = cg.group_rows;
        ca.pfx_len = int32_t(cg.pfx_len);
        ca.n_head = n_head;
        ca.n_kv = n_kv;
        ca.n_splits = cg.n_pfx_splits;
        ca.part_stride = plan.part_stride;
        ca.q_stride_m = cg.padded_m;
        ca.scale = scale;

        if (prof_on) {
            const uint64_t kv_bytes = 2ULL * uint64_t(cg.pfx_len) * kv_rb;
            const uint64_t qo_bytes = 8ULL * uint64_t(cg.group_rows) * uint64_t(n_head) * 128ULL;
            const uint64_t flops = 4ULL * uint64_t(cg.group_rows) * uint64_t(n_head) * uint64_t(cg.pfx_len) * 128ULL;
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, kv_bytes + qo_bytes, flops);
        }

        const void* refs_c[6];
        gpu::metal::Access modes_c[6];
        size_t sizes_c[6];
        size_t nr = 0;
        refs_c[nr] = ca.q;       modes_c[nr] = gpu::metal::Access::R; sizes_c[nr] = q_in_b;           ++nr;
        refs_c[nr] = ca.pfx_k;   modes_c[nr] = gpu::metal::Access::R; sizes_c[nr] = 0;                ++nr;
        refs_c[nr] = ca.pfx_v;   modes_c[nr] = gpu::metal::Access::R; sizes_c[nr] = 0;                ++nr;
        if (fmt == MuseKvFmt::Q8_0) {
            refs_c[nr] = ca.pfx_ks; modes_c[nr] = gpu::metal::Access::R; sizes_c[nr] = 0; ++nr;
            refs_c[nr] = ca.pfx_vs; modes_c[nr] = gpu::metal::Access::R; sizes_c[nr] = 0; ++nr;
        }
        refs_c[nr] = base_part;  modes_c[nr] = gpu::metal::Access::W; sizes_c[nr] = plan.part_total_b; ++nr;

        MTL::ComputePipelineState* pipe_c =
            (cg.q8_pipe != nullptr)
                ? cg.q8_pipe
                : (cg.use_devq
                       ? ((plan.cow_pfx_use_pv && devq_pipes != nullptr && devq_pipes->ready &&
                           devq_pipes->cow_q8_q64_k64_devq_pv != nullptr)
                              ? devq_pipes->cow_q8_q64_k64_devq_pv
                              : pipes.cow_q64_devq[fi])
                       : (cg.q_tile == 16 ? pipes.cow_q16[fi] : pipes.cow_q32[fi]));
        auto rc = gpu::metal::dispatch(st, pipe_c, &ca, sizeof(ca),
                                       {uint32_t(q_tiles), uint32_t(cg.n_pfx_splits), uint32_t(n_kv)},
                                       {uint32_t(cg.threads), 1u, 1u}, 0,
                                       {refs_c, nr, true, nullptr, modes_c, sizes_c});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }

    // ---- Stage 2a: CoW Suffixes across all CoW slots in ONE dispatch ----
    if (plan.n_cow_slots > 0) {
        const void* q_arg = q;
        size_t q_in_b = q_total_b;
        if (plan.cow_sfx_use_devq) {
            q_in_b = dispatch_pack_q_slots(
                q, q_total_b, qpack_ptr, chunk, plan.cow_slot_indices, plan.n_cow_slots,
                n_head, n_kv, plan.cow_sfx_q_stride_m, scale, prof_on, devq_pipes->pack_q_slots, st);
            q_arg = qpack_ptr;
        }
        MuseBatchAttnArgs ba{};
        ba.q = plan.cow_sfx_use_devq ? nullptr : q;
        ba.q_pack = plan.cow_sfx_use_devq ? qpack_ptr : nullptr;
        ba.out = out;
        ba.part_o = part_o;
        ba.part_m = part_m;
        ba.part_l = part_l;
        ba.n_slots = plan.n_cow_slots;
        ba.n_head = n_head;
        ba.n_kv = n_kv;
        ba.window = 0;
        ba.ring = 0;
        ba.n_splits = plan.cow_sfx_splits;
        ba.part_stride = plan.part_stride;
        ba.q_stride_m = plan.cow_sfx_use_devq ? plan.cow_sfx_q_stride_m : 0;
        ba.scale = scale;

        const void* refs_b[2 + 4 * kMuseMaxSlots];
        gpu::metal::Access modes_b[2 + 4 * kMuseMaxSlots];
        size_t sizes_b[2 + 4 * kMuseMaxSlots];
        size_t nr = 0;
        refs_b[nr] = q_arg;     modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = q_in_b;           ++nr;
        refs_b[nr] = base_part; modes_b[nr] = gpu::metal::Access::W; sizes_b[nr] = plan.part_total_b; ++nr;

        uint64_t prof_kv_b = 0;
        uint64_t prof_flops = 0;
        uint64_t prof_rows = 0;
        for (int ci = 0; ci < plan.n_cow_slots; ++ci) {
            const int si = plan.cow_slot_indices[ci];
            const MuseSlotKvDesc& d = chunk.slots[si];
            ba.k_ptr[ci]  = d.sfx_k;
            ba.ks_ptr[ci] = d.sfx_ks;
            ba.v_ptr[ci]  = d.sfx_v;
            ba.vs_ptr[ci] = d.sfx_vs;
            ba.slot_src_row[ci]   = d.row_off;
            ba.slot_part_row[ci]  = slot_part_row[si];
            ba.slot_n_tokens[ci]  = d.n_tokens;
            ba.slot_pos0[ci]      = int32_t(d.pos0);
            ba.slot_pfx_len[ci]   = int32_t(d.pfx_len);
            ba.slot_split_off[ci] = plan.cow_slot_split_off[ci];

            refs_b[nr] = d.sfx_k; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            refs_b[nr] = d.sfx_v; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            if (fmt == MuseKvFmt::Q8_0) {
                refs_b[nr] = d.sfx_ks; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
                refs_b[nr] = d.sfx_vs; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            }
            if (prof_on) {
                const uint64_t sfx_end = uint64_t((d.pos0 + int64_t(d.n_tokens)) - d.pfx_len);
                const uint64_t avg_k = uint64_t(d.pos0 - d.pfx_len) + (uint64_t(d.n_tokens) + 1ULL) / 2ULL;
                prof_kv_b += 2ULL * sfx_end * kv_rb;
                prof_flops += 4ULL * uint64_t(d.n_tokens) * uint64_t(n_head) * avg_k * 128ULL;
                prof_rows += uint64_t(d.n_tokens);
            }
        }
        if (prof_on) {
            const uint64_t qo_b = 8ULL * prof_rows * uint64_t(n_head) * 128ULL;
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, prof_kv_b + qo_b, prof_flops);
        }

        MTL::ComputePipelineState* pipe_b = plan.cow_sfx_use_devq
            ? devq_pipes->batch_q8_q32_k64_devq
            : pick_batch_pipe(pipes, fmt, plan.cow_sfx_q_tile);
        auto rc = gpu::metal::dispatch(
            st, pipe_b, &ba, sizeof(ba),
            {uint32_t(plan.cow_sfx_q_tiles_max), uint32_t(plan.cow_sfx_splits), uint32_t(plan.n_cow_slots * n_kv)},
            {128u, 1u, 1u}, 0, {refs_b, nr, true, nullptr, modes_b, sizes_b});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }

    // ---- Stage 2b: SWA or non-CoW Global slots in ONE dispatch ----
    if (plan.n_noncow_slots > 0) {
        const bool direct_out = (!plan.need_part && plan.noncow_splits == 1);
        const void* q_arg = q;
        size_t q_in_b = q_total_b;
        if (plan.noncow_use_devq) {
            q_in_b = dispatch_pack_q_slots(
                q, q_total_b, qpack_ptr, chunk, plan.noncow_slot_indices, plan.n_noncow_slots,
                n_head, n_kv, plan.noncow_q_stride_m, scale, prof_on, devq_pipes->pack_q_slots, st);
            q_arg = qpack_ptr;
        }
        MuseBatchAttnArgs ba{};
        ba.q = plan.noncow_use_devq ? nullptr : q;
        ba.q_pack = plan.noncow_use_devq ? qpack_ptr : nullptr;
        ba.out = out;
        ba.part_o = part_o;
        ba.part_m = part_m;
        ba.part_l = part_l;
        ba.n_slots = plan.n_noncow_slots;
        ba.n_head = n_head;
        ba.n_kv = n_kv;
        ba.window = window;
        ba.ring = ring;
        ba.n_splits = plan.noncow_splits;
        ba.part_stride = direct_out ? 0 : plan.part_stride;
        ba.q_stride_m = plan.noncow_use_devq ? plan.noncow_q_stride_m : 0;
        ba.scale = scale;

        const void* refs_b[2 + 4 * kMuseMaxSlots];
        gpu::metal::Access modes_b[2 + 4 * kMuseMaxSlots];
        size_t sizes_b[2 + 4 * kMuseMaxSlots];
        size_t nr = 0;
        refs_b[nr] = q_arg; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = q_in_b; ++nr;
        if (direct_out) {
            refs_b[nr] = out;       modes_b[nr] = gpu::metal::Access::W; sizes_b[nr] = q_total_b;        ++nr;
        } else {
            refs_b[nr] = base_part; modes_b[nr] = gpu::metal::Access::W; sizes_b[nr] = plan.part_total_b; ++nr;
        }

        uint64_t prof_kv_b = 0;
        uint64_t prof_flops = 0;
        uint64_t prof_rows = 0;
        for (int ni = 0; ni < plan.n_noncow_slots; ++ni) {
            const int si = plan.noncow_slot_indices[ni];
            const MuseSlotKvDesc& d = chunk.slots[si];
            ba.k_ptr[ni]  = d.sfx_k;
            ba.ks_ptr[ni] = d.sfx_ks;
            ba.v_ptr[ni]  = d.sfx_v;
            ba.vs_ptr[ni] = d.sfx_vs;
            ba.slot_src_row[ni]   = d.row_off;
            ba.slot_part_row[ni]  = slot_part_row[si];
            ba.slot_n_tokens[ni]  = d.n_tokens;
            ba.slot_pos0[ni]      = int32_t(d.pos0);
            ba.slot_pfx_len[ni]   = 0;
            ba.slot_split_off[ni] = 0;
            if (!direct_out) {
                for (int t = 0; t < d.n_tokens; ++t) {
                    ja.row_n_splits[slot_part_row[si] + t] = plan.noncow_splits;
                }
            }

            refs_b[nr] = d.sfx_k; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            refs_b[nr] = d.sfx_v; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            if (fmt == MuseKvFmt::Q8_0) {
                refs_b[nr] = d.sfx_ks; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
                refs_b[nr] = d.sfx_vs; modes_b[nr] = gpu::metal::Access::R; sizes_b[nr] = 0; ++nr;
            }
            if (prof_on) {
                const int64_t k_lo = (window > 0) ? std::max<int64_t>(0, d.pos0 - int64_t(window) + 1) : 0;
                const int64_t k_hi = d.pos0 + int64_t(d.n_tokens);
                const uint64_t uniq_k = uint64_t(std::max<int64_t>(0, k_hi - k_lo));
                int64_t avg_k = d.pos0 + (int64_t(d.n_tokens) + 1) / 2;
                if (window > 0) avg_k = std::min<int64_t>(avg_k, int64_t(window));
                prof_kv_b += 2ULL * uniq_k * kv_rb;
                prof_flops += 4ULL * uint64_t(d.n_tokens) * uint64_t(n_head) * uint64_t(std::max<int64_t>(0, avg_k)) * 128ULL;
                prof_rows += uint64_t(d.n_tokens);
            }
        }
        if (prof_on) {
            const uint64_t qo_b = 8ULL * prof_rows * uint64_t(n_head) * 128ULL;
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, prof_kv_b + qo_b, prof_flops);
        }

        MTL::ComputePipelineState* pipe_b =
            (plan.noncow_pipe != nullptr)
                ? plan.noncow_pipe
                : (plan.noncow_use_devq
                       ? devq_pipes->batch_q8_q32_k64_devq
                       : pick_batch_pipe(pipes, fmt, plan.noncow_q_tile));
        auto rc = gpu::metal::dispatch(
            st, pipe_b, &ba, sizeof(ba),
            {uint32_t(plan.noncow_q_tiles_max), uint32_t(plan.noncow_splits), uint32_t(plan.n_noncow_slots * n_kv)},
            {128u, 1u, 1u}, 0, {refs_b, nr, true, nullptr, modes_b, sizes_b});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }

    // ---- Stage 3: Batched Split-K Join ----
    if (plan.need_part) {
        if (prof_on) strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 0, 0);
        const void* refs_j[2] = {base_part, out};
        const gpu::metal::Access modes_j[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_j[2] = {plan.part_total_b, q_total_b};
        auto rc = gpu::metal::dispatch(st, pipes.join, &ja, sizeof(ja),
                                       {uint32_t(n_head), uint32_t(chunk.chunk_rows), 1u},
                                       {32u, 1u, 1u}, 0, {refs_j, 2, true, nullptr, modes_j, sizes_j});
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }
}

bool run_store_and_or_attend(const float* q, const float* k_in, const float* v_in, float* out,
                             const MuseSlotKvDesc* slots, int n_slots, int total_rows,
                             MuseKvFmt fmt, int n_head, int n_kv, int head_dim,
                             float scale, int window, int ring, void* stream,
                             bool do_store, bool do_attend) {
    if (!dispatch_allowed()) return false;
    const bool has_cow = any_slot_has_cow(slots, n_slots);

    if (do_store) {
        if (!k_in || !v_in) return false;
        if (((reinterpret_cast<uintptr_t>(k_in) | reinterpret_cast<uintptr_t>(v_in)) & 15u) != 0u) return false;
    }
    if (do_attend && !validate_attn_shape(q, out, n_head, n_kv, scale)) return false;
    if (!validate_slots_common(slots, n_slots, total_rows, fmt, n_kv, head_dim, window, ring,
                               /*need_pfx_ptrs=*/do_attend)) {
        return false;
    }

    const auto& pipes = muse_attn_batch_pipelines();
    if (!pipes.ready) return false;

    int max_chunk_rows = kMuseMaxChunkRows;
    if (do_attend && has_cow) {
        constexpr size_t kUsablePartBytes = kMusePartBytes - 1024u;
        const size_t per_row_2splits = 2u * size_t(n_head) * 130u * sizeof(float);
        const int cap = int(kUsablePartBytes / std::max<size_t>(size_t(1), per_row_2splits));
        if (cap < 1) return false;
        max_chunk_rows = std::min(max_chunk_rows, cap);
    }

    std::vector<ChunkSlice> chunks;
    build_chunks(slots, n_slots, max_chunk_rows, chunks);
    if (chunks.empty()) return false;

    std::vector<ChunkAttnPlan> plans;
    bool need_part = false;
    bool need_qpack = false;
    bool need_devq_pipes = false;
    if (do_attend) {
        const auto& topo = metal_detail::hw_topo();
        const bool autotune = metal_detail::metal_autotune_enabled();
        const bool force_m3 = metal_detail::metal_force_m3_enabled();
        const bool allow_v4_probe = !gpu::stream_capturing(static_cast<gpu::Stream>(stream));
        plans.resize(chunks.size());
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            if (!plan_chunk_attention(chunks[ci], fmt, n_head, n_kv, window, topo, autotune, force_m3,
                                      allow_v4_probe, plans[ci])) {
                return false;
            }
            need_part  = need_part  || plans[ci].need_part;
            need_qpack = need_qpack || plans[ci].need_qpack;
            need_devq_pipes =
                need_devq_pipes || plans[ci].cow_pfx_use_pv || plans[ci].cow_sfx_use_devq || plans[ci].noncow_use_devq;
        }
    }

    const MuseAttnBatchDevqPipelines* devq_pipes = nullptr;
    if (need_devq_pipes) {
        devq_pipes = &muse_attn_batch_devq_pipelines();
        if (!devq_pipes->ready) return false;
    }

    void* base_part = nullptr;
    void* qpack_ptr = nullptr;
    if ((need_part || need_qpack) &&
        !muse_attn_batch_scratch().ensure(stream, need_part, need_qpack, base_part, qpack_ptr)) {
        return false;
    }

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        if (do_store) {
            dispatch_kv_store_chunk(k_in, v_in, chunks[ci], total_rows, fmt, n_kv, ring, pipes, stream);
        }
        if (do_attend) {
            dispatch_attend_chunk(q, out, chunks[ci], plans[ci], total_rows, fmt, n_head, n_kv,
                                  scale, window, ring, base_part, qpack_ptr, pipes, devq_pipes, stream);
        }
    }
    return true;
}

}  // namespace

bool metal_muse_attn_batch_enabled() noexcept {
    if (!muse_attn_batch_flag_on()) return false;
    if (!muse_attn_batch_hw_capable()) return false;
    return metal_muse_attn_batch_pipelines_ready();
}

void metal_muse_attn_batch_set_override(int v) noexcept {
    g_override_muse_attn_batch.store(v, std::memory_order_relaxed);
}

bool metal_muse_kv_cow_enabled() noexcept {
    if (!muse_kv_cow_flag_on()) return false;
    if (!muse_attn_batch_hw_capable()) return false;
    return metal_muse_attn_batch_pipelines_ready();
}

void metal_muse_kv_cow_set_override(int v) noexcept {
    g_override_muse_kv_cow.store(v, std::memory_order_relaxed);
}

bool metal_muse_attn_batch_devq_enabled() noexcept {
    if (!muse_attn_batch_devq_flag_on()) return false;
    if (!muse_attn_batch_hw_capable()) return false;
    return metal_muse_attn_batch_devq_pipelines_ready();
}

void metal_muse_attn_batch_devq_set_override(int v) noexcept {
    g_override_muse_attn_batch_devq.store(v, std::memory_order_relaxed);
}

bool metal_muse_attn_batch_flag_on() noexcept {
    return muse_attn_batch_flag_on();
}

bool metal_muse_kv_cow_flag_on() noexcept {
    return muse_kv_cow_flag_on();
}

bool metal_muse_attn_batch_devq_flag_on() noexcept {
    return muse_attn_batch_devq_flag_on();
}

size_t muse_attn_batch_scratch_allocated_bytes() noexcept {
    return muse_attn_batch_scratch().total_alloc_bytes.load(std::memory_order_relaxed);
}

bool muse_attn_batch_pipelines_probed() noexcept {
    return g_muse_pipelines_probed.load(std::memory_order_acquire);
}

bool muse_attn_batch_devq_pipelines_probed() noexcept {
    return g_muse_devq_pipelines_probed.load(std::memory_order_acquire);
}

bool muse_attn_q8_v3_pipelines_probed() noexcept {
    return g_muse_v3_pipelines_probed.load(std::memory_order_acquire);
}

MuseCowPfxQ8Plan plan_muse_cow_pfx_q8(const metal_detail::MetalHwTopo& topo,
                                      bool autotune, bool force_m3,
                                      MuseKvFmt fmt, bool use_devq, int gqa,
                                      int n_kv, int m_tot, int64_t pfx_len,
                                      int max_splits) noexcept {
    MuseCowPfxQ8Plan out{};
    const int cores = std::max(topo.gpu_cores, 1);
    const int default_q_tile = use_devq ? 64 : ((m_tot <= 16) ? 16 : 32);
    const int base_tgs_def = std::max(1, n_kv * std::max(1, (m_tot + default_q_tile - 1) / default_q_tile));
    const int by_k = int(std::max<int64_t>(1, pfx_len / 256));

    const bool tier_ok = autotune && !force_m3 && (fmt == MuseKvFmt::Q8_0) && use_devq && (gqa == 16);
    const bool pro_64g = tier_ok &&
                         metal_detail::is_apple10_pro_64g_tier(topo) &&
                         !metal_detail::is_apple10_ultra_96g_tier(topo);
    const bool ultra_96g = tier_ok && metal_detail::is_apple10_ultra_96g_tier(topo);

    if (pro_64g) {
        const int padded_128 = ((m_tot + 127) / 128) * 128;
        const bool fits_128 =
            (m_tot >= 256) &&
            (size_t(n_kv) * size_t(padded_128) * 128u * 2u <= kMuseQPackBytes);
        if (fits_128) {
            out.kernel = MuseCowPfxQ8Kernel::V5_128x32_RegCp;
            out.q_tile = 128;
            out.threads = 256;
            const int base_tgs_128 = std::max(1, n_kv * std::max(1, (m_tot + 127) / 128));
            if (max_splits > 1) {
                const int target_tgs = (base_tgs_128 <= 4) ? std::max(cores * 2, 32)
                                     : (base_tgs_128 == 6) ? std::max((cores * 18) / 5, 32)
                                     : (base_tgs_128 <= 8) ? std::max(cores * 4, 32)
                                                           : std::max(cores * 6, 32);
                const int want = std::max(1, target_tgs / base_tgs_128);
                out.splits = std::clamp(want, 1, std::min({32, by_k, max_splits}));
            }
            return out;
        }
        out.kernel = MuseCowPfxQ8Kernel::V5_64x32_RegCp;
        out.q_tile = 64;
        out.threads = 128;
        out.splits = cow_pro_64g_q64_splits(cores, n_kv, m_tot, pfx_len, max_splits);
        return out;
    }

    if (ultra_96g) {
        out.kernel = MuseCowPfxQ8Kernel::V4_64x32_RegSm;
        out.q_tile = 64;
        out.threads = 128;
        if (max_splits > 1) {
            // Verified Apple10 Ultra 96G+ (64c): V4_64x32_RegSm with floor to <= 4 * cores TGs and cap
            // at 16 splits once 16 * base_tgs >= 3 * cores (avoids 5th-wave spill & part_o bloat).
            // 4x32k (base_tgs=12) -> 16 (192 TGs); 8x32k (base_tgs=16) -> 16 (256 TGs);
            // 16x32k R=16 (base_tgs=8) -> 32 (256 TGs); 16x32k R=48 (base_tgs=24) -> 10 (240 TGs).
            const int target_tgs = cores * 4;
            int want = std::max(1, target_tgs / base_tgs_def);
            if (want > 16 && base_tgs_def * 16 >= cores * 3) {
                want = 16;
            }
            out.splits = std::clamp(want, 1, std::min({32, by_k, max_splits}));
        }
        return out;
    }

    // Unmeasured tiers, non-Q8_0, non-devq, GQA != 16, AUTOTUNE=0, or FORCE_M3=1: byte-identical to baseline.
    out.kernel = MuseCowPfxQ8Kernel::Baseline_64x64;
    out.q_tile = default_q_tile;
    out.threads = 128;
    if (max_splits > 1) {
        const int target_tgs = std::max(cores * 4, 256);
        const int want = (target_tgs + base_tgs_def - 1) / base_tgs_def;
        out.splits = std::clamp(want, 1, std::min({32, by_k, max_splits}));
    }
    return out;
}

MuseBatchNonCowQ8Plan plan_muse_batch_swa_q8_noncow(const metal_detail::MetalHwTopo& topo,
                                                    bool autotune, bool force_m3,
                                                    MuseKvFmt fmt, bool use_devq, int gqa,
                                                    int n_slots, int n_kv, int max_m_tot,
                                                    int64_t max_klen, int max_splits_by_buf) noexcept {
    MuseBatchNonCowQ8Plan out{};
    const bool tier_ok = autotune && !force_m3 && (fmt == MuseKvFmt::Q8_0) && use_devq && (gqa == 16);
    const bool pro_64g = tier_ok &&
                         metal_detail::is_apple10_pro_64g_tier(topo) &&
                         !metal_detail::is_apple10_ultra_96g_tier(topo);
    const bool ultra_96g = tier_ok && metal_detail::is_apple10_ultra_96g_tier(topo);
    const int min_m_tot = ultra_96g ? 32 : 64;
    if ((!pro_64g && !ultra_96g) || n_slots < 2 || n_kv < 1 || max_m_tot < min_m_tot || max_klen < 1024) {
        return out;
    }

    const int cand_stride = ((max_m_tot + 63) / 64) * 64;
    const size_t qpack_need =
        size_t(n_slots) * size_t(n_kv) * size_t(cand_stride) * 128u * 2u;
    if (qpack_need > kMuseQPackBytes) {
        return out;
    }

    const int q_tiles_max = (max_m_tot + 63) / 64;
    const int cores = std::max(topo.gpu_cores, 1);
    const int base_tgs = std::max(1, n_slots * n_kv * q_tiles_max);
    const int target_tgs = cores * 4;
    int splits = 1;
    if (max_splits_by_buf > 1) {
        // Floor division matches plan_muse_cow_pfx_q8 / plan_solo_attn_q8_devq:
        // Pro 20c (min_m=64): 4x32k (base=8) -> 10 (80 TGs), 8x32k (base=16) -> 5 (80 TGs), 16x32k (base=32) -> 2 (64 TGs).
        // Ultra 64c (min_m=32): 4x32k m=96 (base=16) -> 16 (256 TGs), 8x32k m=64 (base=16) -> 16 (256 TGs),
        //                       16x32k m=32/48 (base=32) -> 8 (256 TGs); m_tot < 32 stays on Baseline q16_k32.
        const int want = std::max(1, target_tgs / base_tgs);
        const int by_k = int(std::max<int64_t>(1, max_klen / 128));
        splits = std::clamp(want, 1, std::min({16, by_k, max_splits_by_buf}));
    }

    out.kernel = pro_64g ? MuseBatchNonCowQ8Kernel::V5_64x32_RegCp
                         : MuseBatchNonCowQ8Kernel::V4_64x32_RegSm;
    out.q_tile = 64;
    out.q_tiles_max = q_tiles_max;
    out.q_stride_m = cand_stride;
    out.splits = splits;
    return out;
}

int metal_muse_attn_batch_pick_devq_splits_for_test(
    int n_slots, int n_kv, int n_q_tiles_max, int64_t max_klen,
    int max_splits_by_buf, int cores) noexcept {
    return pick_batch_splits_devq(n_slots, n_kv, n_q_tiles_max, max_klen, max_splits_by_buf, cores);
}

bool metal_muse_batch_store_and_attend(
    const float* q, const float* k_in, const float* v_in, float* out,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_head, int n_kv, int head_dim,
    float scale, int window, int ring, void* stream) {
    return run_store_and_or_attend(q, k_in, v_in, out, slots, n_slots, total_rows,
                                   fmt, n_head, n_kv, head_dim, scale, window, ring, stream,
                                   /*do_store=*/true, /*do_attend=*/true);
}

bool metal_muse_batch_kv_store(
    const float* k_in, const float* v_in,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_kv, int head_dim, int ring, void* stream) {
    return run_store_and_or_attend(nullptr, k_in, v_in, nullptr, slots, n_slots, total_rows,
                                   fmt, 0, n_kv, head_dim, 0.0f, ring > 0 ? 1 : 0, ring, stream,
                                   /*do_store=*/true, /*do_attend=*/false);
}

bool metal_muse_batch_attend_only(
    const float* q, float* out,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_head, int n_kv, int head_dim,
    float scale, int window, int ring, void* stream) {
    return run_store_and_or_attend(q, nullptr, nullptr, out, slots, n_slots, total_rows,
                                   fmt, n_head, n_kv, head_dim, scale, window, ring, stream,
                                   /*do_store=*/false, /*do_attend=*/true);
}

}  // namespace strata::poly
