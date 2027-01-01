// engine/metal/src/poly/mtl4_backend.mm
// Native Metal 4 (MTL4) command backend and shared per-command-buffer residency-set helper
// for strata_poly_gpu_metal. Compiled with -fobjc-arc.
//
// Proven macOS 27.3.1 / M5 Ultra invariants:
//   - qdesc.feedbackQueue = nil (custom serial dispatch_queue_t triggers SIGTRAP / RC=133).
//   - Per-CB residency ONLY: [cb useResidencySet:rs] after every beginCommandBufferWithAllocator:;
//     NEVER attach a residency set at queue scope.
//   - MTL4VisibilityOptionDevice on every intra-encoder barrier.
//   - Slot ring (init 4, max 32): never double-commit an MTL4CommandBuffer and never reset an
//     MTL4CommandAllocator until its MTL4CommitFeedback handler has completed.
//   - Unified MTL4ComputeCommandEncoder tracks active_stages across Dispatch and Blit commands.

#include "mtl4_backend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000 && \
    __has_include(<Metal/MTL4CommandBuffer.h>)
#define STRATA_POLY_HAVE_MTL4_SDK 1
#else
#define STRATA_POLY_HAVE_MTL4_SDK 0
#endif

namespace strata::gpu::metal {
namespace {

// Strict leaf mutex: never calls back into runtime_poly or acquires r.mu / s->mu / completion->mu.
std::mutex g_rs_mu;
id<MTLDevice> g_dev = nil;
id<MTLResidencySet> g_rs = nil;
bool g_rs_dirty = false;

#if STRATA_POLY_HAVE_MTL4_SDK
constexpr size_t kMtl4InitSlots = 4;
constexpr size_t kMtl4MaxSlots = 32;
constexpr size_t kMtl4ExternalWaitMaxSlots = 512;
constexpr size_t kMtl4DynArgsInitBytes = 256u * 1024u;
constexpr size_t kMtl4ArgAlign = 256u;

inline size_t align_arg_bytes(size_t n) noexcept {
    const size_t min_n = n < 16u ? 16u : n;
    return (min_n + (kMtl4ArgAlign - 1u)) & ~(kMtl4ArgAlign - 1u);
}

inline size_t align_tg_bytes(size_t n) noexcept {
    return (n + 15u) & ~size_t(15u);
}
#endif

}  // namespace

bool mtl4_sdk_supported() noexcept {
#if STRATA_POLY_HAVE_MTL4_SDK
    return true;
#else
    return false;
#endif
}

bool mtl4_device_supported(void* mtl_dev) noexcept {
#if STRATA_POLY_HAVE_MTL4_SDK
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> dev = nil;
            if (mtl_dev) {
                dev = (__bridge id<MTLDevice>)mtl_dev;
            } else {
                {
                    std::lock_guard<std::mutex> lk(g_rs_mu);
                    dev = g_dev;
                }
                if (!dev) dev = MTLCreateSystemDefaultDevice();
            }
            return dev != nil && [dev supportsFamily:MTLGPUFamilyMetal4];
        }
    }
#else
    (void)mtl_dev;
#endif
    return false;
}

namespace mtl4_detail {

// ---- Shared per-CB residency-set lifecycle ----

void poly_rs_init(void* mtl_dev) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        if (!mtl_dev) return;
        g_dev = (__bridge id<MTLDevice>)mtl_dev;
        if (g_rs) return;
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            NSError* err = nil;
            g_rs = [g_dev newResidencySetWithDescriptor:desc error:&err];
            if (!g_rs) {
                std::fprintf(stderr, "strata-poly metal: newResidencySet failed: %s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
            }
            g_rs_dirty = false;
        }
    }
}

void poly_rs_add_buf(void* mtl_buf, bool commit_now) {
    if (!mtl_buf) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        if (!g_rs) return;
        if (@available(macOS 15.0, *)) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
            if (![g_rs containsAllocation:buf]) {
                [g_rs addAllocation:buf];
                g_rs_dirty = true;
            }
            if (commit_now) {
                [g_rs commit];
                g_rs_dirty = false;
            }
        }
    }
}

void poly_rs_remove_buf(void* mtl_buf, bool commit_now) {
    if (!mtl_buf) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        if (!g_rs) return;
        if (@available(macOS 15.0, *)) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
            [g_rs removeAllocation:buf];
            if (commit_now) {
                [g_rs commit];
                g_rs_dirty = false;
            } else {
                g_rs_dirty = true;
            }
        }
    }
}

void poly_rs_commit() {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        if (!g_rs) return;
        if (@available(macOS 15.0, *)) {
            [g_rs commit];
            g_rs_dirty = false;
        }
    }
}

void poly_rs_commit_if_dirty() {
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        if (!g_rs || !g_rs_dirty) return;
        if (@available(macOS 15.0, *)) {
            [g_rs commit];
            g_rs_dirty = false;
        }
    }
}

bool poly_rs_ready() noexcept {
    std::lock_guard<std::mutex> lk(g_rs_mu);
    return g_rs != nil;
}

void poly_rs_use_on_m3_cb(void* mtl_cb) {
    if (!mtl_cb) return;
    id<MTLResidencySet> rs = nil;
    {
        std::lock_guard<std::mutex> lk(g_rs_mu);
        rs = g_rs;
    }
    if (!rs) return;
    if (@available(macOS 15.0, *)) {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_cb;
        [cb useResidencySet:rs];
    }
}

// ---- Auxiliary buffer lifecycle ----

void* mtl4_alloc_aux_buf(size_t bytes) {
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        {
            std::lock_guard<std::mutex> lk(g_rs_mu);
            dev = g_dev;
        }
        if (!dev) return nullptr;
        const NSUInteger len = static_cast<NSUInteger>(bytes ? bytes : 1u);
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [dev newBufferWithLength:len options:opts];
        if (!buf) return nullptr;
        void* raw = (__bridge_retained void*)buf;
        poly_rs_add_buf(raw, false);
        return raw;
    }
}

void mtl4_free_aux_buf(void* aux_buf) {
    if (!aux_buf) return;
    @autoreleasepool {
        // Synchronous residency removal MUST commit before releasing the backing MTLBuffer.
        poly_rs_remove_buf(aux_buf, true);
        (void)(__bridge_transfer id<MTLBuffer>)aux_buf;
    }
}

void* mtl4_aux_buf_cpu(void* aux_buf) {
    if (!aux_buf) return nullptr;
    return [(__bridge id<MTLBuffer>)aux_buf contents];
}

uint64_t mtl4_aux_buf_gpu(void* aux_buf) {
    if (!aux_buf) return 0;
    return static_cast<uint64_t>([(__bridge id<MTLBuffer>)aux_buf gpuAddress]);
}

#if STRATA_POLY_HAVE_MTL4_SDK

struct Mtl4CbSlot {
    // Stored as ARC `id` so macOS 15 deployment targets emit zero -Wunguarded-availability-new
    // warnings; strongly typed as id<MTL4*> inside API_AVAILABLE(macos(26.0)) / @available blocks.
    id alloc = nil;  // id<MTL4CommandAllocator>
    id cb = nil;     // id<MTL4CommandBuffer>
    void* dyn_args_buf = nullptr;
    uint8_t* dyn_args_cpu = nullptr;
    uint64_t dyn_args_gpu = 0;
    size_t dyn_args_cap = 0;
    size_t dyn_args_off = 0;
    std::vector<void*> retired_aux_bufs;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> in_flight{false};
    uint64_t commit_seq = 0;
    bool cb_begun = false;

    ~Mtl4CbSlot() {
        for (void* aux : retired_aux_bufs) mtl4_free_aux_buf(aux);
        retired_aux_bufs.clear();
        if (dyn_args_buf) {
            mtl4_free_aux_buf(dyn_args_buf);
            dyn_args_buf = nullptr;
        }
        dyn_args_cpu = nullptr;
        dyn_args_gpu = 0;
        dyn_args_cap = 0;
        dyn_args_off = 0;
        cb = nil;
        alloc = nil;
    }
};

struct Mtl4Stream {
    id<MTLDevice> dev = nil;
    id q4 = nil;         // id<MTL4CommandQueue>
    id arg_table = nil;  // id<MTL4ArgumentTable>
    id enc = nil;        // id<MTL4ComputeCommandEncoder>
    id<MTLComputePipelineState> last_pso = nil;
    size_t last_tg_bytes = 0;
    MTLStages active_stages = 0;
    MTLStages pending_queue_stages = 0;
    std::vector<std::shared_ptr<Mtl4CbSlot>> slots;
    std::shared_ptr<Mtl4CbSlot> active_slot;
    size_t cursor = 0;
    uint64_t commit_seq = 0;
    uint64_t wait_barrier_seq = 0;
};

namespace {

API_AVAILABLE(macos(26.0))
std::shared_ptr<Mtl4CbSlot> make_slot(id<MTLDevice> dev) {
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    if (!alloc || !cb) return nullptr;
    auto slot = std::make_shared<Mtl4CbSlot>();
    slot->alloc = alloc;
    slot->cb = cb;
    return slot;
}

API_AVAILABLE(macos(26.0))
void trim_excess_slots(Mtl4Stream* ms, bool wait_excess) {
    if (!ms || ms->slots.size() <= kMtl4MaxSlots) return;
    @autoreleasepool {
        size_t write = 0;
        for (size_t i = 0; i < ms->slots.size(); ++i) {
            auto& sp = ms->slots[i];
            if (!sp) continue;
            const bool is_active = (sp == ms->active_slot);
            if (write < kMtl4MaxSlots || is_active) {
                if (write != i) ms->slots[write] = std::move(sp);
                ++write;
                continue;
            }
            if (sp->in_flight.load(std::memory_order_acquire)) {
                if (!wait_excess) {
                    if (write != i) ms->slots[write] = std::move(sp);
                    ++write;
                    continue;
                }
                std::unique_lock<std::mutex> lk(sp->mu);
                sp->cv.wait(lk, [&sp] {
                    return !sp->in_flight.load(std::memory_order_acquire);
                });
            }
            sp.reset();
        }
        ms->slots.resize(write);
        if (!ms->slots.empty()) ms->cursor %= ms->slots.size();
        else ms->cursor = 0;
    }
}

API_AVAILABLE(macos(26.0))
bool ensure_slot_begun(Mtl4Stream* ms) {
    if (!ms) return false;
    if (ms->active_slot) return true;

    if (ms->wait_barrier_seq != 0) {
        uint64_t max_done_seq = 0;
        for (const auto& sp : ms->slots) {
            if (sp && !sp->in_flight.load(std::memory_order_acquire) && sp->commit_seq > max_done_seq) {
                max_done_seq = sp->commit_seq;
            }
        }
        if (max_done_seq >= ms->wait_barrier_seq) {
            ms->wait_barrier_seq = 0;
            if (ms->slots.size() > kMtl4MaxSlots) {
                trim_excess_slots(ms, /*wait_excess=*/false);
            }
        }
    } else if (ms->slots.size() > kMtl4MaxSlots) {
        trim_excess_slots(ms, /*wait_excess=*/false);
    }

    std::shared_ptr<Mtl4CbSlot> chosen;
    const size_t n = ms->slots.size();
    for (size_t k = 0; k < n; ++k) {
        const size_t idx = (ms->cursor + k) % n;
        if (!ms->slots[idx]->in_flight.load(std::memory_order_acquire)) {
            chosen = ms->slots[idx];
            ms->cursor = (idx + 1u) % n;
            break;
        }
    }
    // While an external GPU event wait (Op::BellWait / waitForEvent:) is unresolved on this queue,
    // expand past kMtl4MaxSlots up to kMtl4ExternalWaitMaxSlots instead of blocking on cv.wait so
    // single-thread partial-VRAM doorbell graphs never self-deadlock before bell_signal_host().
    const size_t cap = (ms->wait_barrier_seq != 0) ? kMtl4ExternalWaitMaxSlots : kMtl4MaxSlots;
    if (!chosen && n < cap) {
        @autoreleasepool {
            chosen = make_slot(ms->dev);
        }
        if (!chosen) return false;
        ms->slots.push_back(chosen);
        ms->cursor = 0;
    }
    if (!chosen) {
        const size_t idx = ms->cursor % ms->slots.size();
        chosen = ms->slots[idx];
        ms->cursor = (idx + 1u) % ms->slots.size();
        std::unique_lock<std::mutex> lk(chosen->mu);
        chosen->cv.wait(lk, [&chosen] {
            return !chosen->in_flight.load(std::memory_order_acquire);
        });
    }

    @autoreleasepool {
        id<MTL4CommandAllocator> alloc = chosen->alloc;
        id<MTL4CommandBuffer> cb = chosen->cb;
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTLResidencySet> rs = nil;
        {
            std::lock_guard<std::mutex> lk(g_rs_mu);
            rs = g_rs;
        }
        if (rs) {
            [cb useResidencySet:rs];
        }
    }
    chosen->cb_begun = true;
    chosen->dyn_args_off = 0;
    ms->active_slot = std::move(chosen);
    ms->enc = nil;
    ms->last_pso = nil;
    ms->last_tg_bytes = 0;
    ms->active_stages = 0;
    return true;
}

API_AVAILABLE(macos(26.0))
id<MTL4ComputeCommandEncoder> ensure_encoder(Mtl4Stream* ms) {
    if (!ensure_slot_begun(ms)) return nil;
    if (!ms->enc) {
        @autoreleasepool {
            id<MTL4CommandBuffer> cb = ms->active_slot->cb;
            id<MTL4ArgumentTable> at = ms->arg_table;
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
            if (!e) return nil;
            [e setArgumentTable:at];
            ms->enc = e;
        }
        ms->last_pso = nil;
        ms->last_tg_bytes = 0;
        ms->active_stages = 0;
    }
    return ms->enc;
}

API_AVAILABLE(macos(26.0))
bool alloc_dyn_args(Mtl4CbSlot* slot, const void* args, size_t arg_bytes, uint64_t& out_gpu_addr) {
    const size_t aligned_sz = align_arg_bytes(arg_bytes);
    if (!slot->dyn_args_buf || aligned_sz > slot->dyn_args_cap ||
        slot->dyn_args_off > slot->dyn_args_cap - aligned_sz) {
        const size_t base_cap = slot->dyn_args_cap ? slot->dyn_args_cap : kMtl4DynArgsInitBytes;
        const size_t doubled = (slot->dyn_args_cap && slot->dyn_args_cap <= (SIZE_MAX / 2u))
                                   ? (slot->dyn_args_cap * 2u)
                                   : base_cap;
        const size_t new_cap = std::max(doubled, aligned_sz);
        void* new_buf = mtl4_alloc_aux_buf(new_cap);
        if (!new_buf) return false;
        // Keep the old buffer resident until this CB's feedback handler finishes.
        if (slot->dyn_args_buf) {
            slot->retired_aux_bufs.push_back(slot->dyn_args_buf);
        }
        slot->dyn_args_buf = new_buf;
        slot->dyn_args_cpu = static_cast<uint8_t*>(mtl4_aux_buf_cpu(new_buf));
        slot->dyn_args_gpu = mtl4_aux_buf_gpu(new_buf);
        slot->dyn_args_cap = new_cap;
        slot->dyn_args_off = 0;
    }
    if (args && arg_bytes > 0) {
        std::memcpy(slot->dyn_args_cpu + slot->dyn_args_off, args, arg_bytes);
    }
    out_gpu_addr = slot->dyn_args_gpu + slot->dyn_args_off;
    slot->dyn_args_off += aligned_sz;
    return true;
}

API_AVAILABLE(macos(26.0))
inline void emit_queue_barrier_if_needed(Mtl4Stream* ms, id<MTL4ComputeCommandEncoder> enc) {
    if (ms->pending_queue_stages != 0) {
        [enc barrierAfterQueueStages:ms->pending_queue_stages
                        beforeStages:(MTLStageDispatch | MTLStageBlit)
                   visibilityOptions:MTL4VisibilityOptionDevice];
        ms->pending_queue_stages = 0;
    }
}

API_AVAILABLE(macos(26.0))
inline void emit_dispatch_barrier(id<MTL4ComputeCommandEncoder> enc,
                                  MTLStages& active,
                                  bool want_barrier) {
    if (want_barrier && active != 0) {
        [enc barrierAfterEncoderStages:active
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        active = MTLStageDispatch;
    } else if ((active & MTLStageBlit) != 0) {
        [enc barrierAfterEncoderStages:MTLStageBlit
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        active = MTLStageDispatch;
    } else {
        active |= MTLStageDispatch;
    }
}

}  // namespace

Mtl4Stream* mtl4_stream_create(void* mtl_dev) {
    if (!mtl_dev) return nullptr;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_dev;
            if (![dev supportsFamily:MTLGPUFamilyMetal4]) return nullptr;
            poly_rs_init(mtl_dev);
            {
                std::lock_guard<std::mutex> lk(g_rs_mu);
                if (!g_rs) {
                    std::fprintf(stderr, "strata-poly metal: residency set unavailable; cannot enable MTL4\n");
                    return nullptr;
                }
            }

            MTL4CommandQueueDescriptor* qdesc = [[MTL4CommandQueueDescriptor alloc] init];
            // Mandatory on macOS 27.3.1: custom serial feedbackQueue triggers SIGTRAP (RC=133).
            qdesc.feedbackQueue = nil;
            NSError* err = nil;
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qdesc error:&err];
            if (!q4) {
                std::fprintf(stderr, "strata-poly metal: newMTL4CommandQueue failed: %s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }

            MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
            atd.maxBufferBindCount = 1;
            atd.initializeBindings = YES;
            id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
            if (!at) {
                std::fprintf(stderr, "strata-poly metal: newArgumentTable failed: %s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }

            auto* ms = new Mtl4Stream();
            ms->dev = dev;
            ms->q4 = q4;
            ms->arg_table = at;
            ms->slots.reserve(kMtl4MaxSlots);
            for (size_t i = 0; i < kMtl4InitSlots; ++i) {
                auto slot = make_slot(dev);
                if (!slot) {
                    mtl4_stream_destroy(ms);
                    return nullptr;
                }
                ms->slots.push_back(std::move(slot));
            }
            return ms;
        }
    }
    return nullptr;
}

void mtl4_stream_destroy(Mtl4Stream* ms) {
    if (!ms) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            // Wait for every in-flight slot feedback callback before releasing queues/allocators/CBs.
            for (auto& slot : ms->slots) {
                if (!slot) continue;
                std::unique_lock<std::mutex> lk(slot->mu);
                slot->cv.wait(lk, [&slot] {
                    return !slot->in_flight.load(std::memory_order_acquire);
                });
            }
            ms->enc = nil;
            ms->last_pso = nil;
            ms->active_slot.reset();
            ms->slots.clear();
            ms->arg_table = nil;
            ms->q4 = nil;
            ms->dev = nil;
        }
    }
    delete ms;
}

bool mtl4_stream_has_open_cb(const Mtl4Stream* ms) noexcept {
    return ms != nullptr && ms->active_slot != nullptr && ms->active_slot->cb_begun;
}

bool mtl4_stream_begin_cb(Mtl4Stream* ms) {
    if (!ms) return false;
    if (@available(macOS 26.0, *)) {
        return ensure_slot_begun(ms);
    }
    return false;
}

void mtl4_stream_end_encoder(Mtl4Stream* ms) {
    if (!ms || !ms->enc) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTL4ComputeCommandEncoder> enc = ms->enc;
            ms->pending_queue_stages |= ms->active_stages;
            [enc endEncoding];
            ms->enc = nil;
            ms->last_pso = nil;
            ms->last_tg_bytes = 0;
            ms->active_stages = 0;
        }
    }
}

bool mtl4_stream_commit(Mtl4Stream* ms, void* signal_shared_ev, uint64_t signal_value,
                        Mtl4FeedbackFn fn, void* ctx) {
    if (!ms || !ms->active_slot || !ms->active_slot->cb_begun) return false;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            mtl4_stream_end_encoder(ms);
            std::shared_ptr<Mtl4CbSlot> slot_sp = std::move(ms->active_slot);
            ms->active_slot.reset();
            id<MTL4CommandBuffer> cb = slot_sp->cb;
            [cb endCommandBuffer];
            slot_sp->cb_begun = false;

            // Commit any pending buffer additions (including grown dyn_args_buf or graph args)
            // before submitting this command buffer to the queue.
            poly_rs_commit_if_dirty();

            auto retired_sp = std::make_shared<std::vector<void*>>();
            retired_sp->swap(slot_sp->retired_aux_bufs);

            slot_sp->commit_seq = ++ms->commit_seq;
            slot_sp->in_flight.store(true, std::memory_order_release);

            MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                @autoreleasepool {
                    Mtl4FeedbackInfo info{};
                    NSError* err = fb ? fb.error : nil;
                    NSString* desc = err ? err.localizedDescription : nil;
                    info.ok = (err == nil);
                    info.error_utf8 = desc ? desc.UTF8String : nullptr;
                    if (fb) {
                        info.gpu_start = fb.GPUStartTime;
                        info.gpu_end = fb.GPUEndTime;
                    }
                    // Free retired dyn_args_bufs after GPU completion and before releasing slot reuse.
                    for (void* aux : *retired_sp) {
                        mtl4_free_aux_buf(aux);
                    }
                    retired_sp->clear();
                    if (fn) {
                        fn(ctx, info);
                    }
                    {
                        std::lock_guard<std::mutex> lk(slot_sp->mu);
                        slot_sp->in_flight.store(false, std::memory_order_release);
                    }
                    slot_sp->cv.notify_all();
                }
            }];

            id<MTL4CommandQueue> q4 = ms->q4;
            id<MTL4CommandBuffer> cbs[1] = {cb};
            [q4 commit:cbs count:1 options:opts];
            if (signal_shared_ev) {
                [q4 signalEvent:(__bridge id<MTLEvent>)signal_shared_ev value:signal_value];
            }
            return true;
        }
    }
    return false;
}

void mtl4_stream_wait_event(Mtl4Stream* ms, void* shared_ev, uint64_t value) {
    if (!ms || !shared_ev) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTL4CommandQueue> q4 = ms->q4;
            [q4 waitForEvent:(__bridge id<MTLEvent>)shared_ev value:value];
            ms->wait_barrier_seq = ms->commit_seq + 1u;
        }
    }
}

void mtl4_stream_signal_event(Mtl4Stream* ms, void* shared_ev, uint64_t value) {
    if (!ms || !shared_ev) return;
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTL4CommandQueue> q4 = ms->q4;
            [q4 signalEvent:(__bridge id<MTLEvent>)shared_ev value:value];
        }
    }
}

void mtl4_stream_on_drained(Mtl4Stream* ms, bool wait_excess) {
    if (!ms) return;
    if (!ms->active_slot && ms->commit_seq >= ms->wait_barrier_seq) {
        ms->wait_barrier_seq = 0;
    }
    if (ms->wait_barrier_seq == 0 && ms->slots.size() > kMtl4MaxSlots) {
        if (@available(macOS 26.0, *)) {
            trim_excess_slots(ms, wait_excess);
        }
    }
}

size_t mtl4_stream_slot_count(const Mtl4Stream* ms) noexcept {
    return ms ? ms->slots.size() : 0u;
}

bool mtl4_stream_encode_dispatch(Mtl4Stream* ms,
                                 void* pso_raw,
                                 const void* args,
                                 size_t arg_bytes,
                                 uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t tx, uint32_t ty, uint32_t tz,
                                 size_t tg_bytes,
                                 uint64_t indirect_gpu_addr,
                                 bool want_barrier) {
    if (!ms || !pso_raw) return false;
    if (@available(macOS 26.0, *)) {
        id<MTL4ComputeCommandEncoder> enc = ensure_encoder(ms);
        if (!enc) return false;
        if (arg_bytes > 0) {
            uint64_t arg_gpu = 0;
            if (!alloc_dyn_args(ms->active_slot.get(), args, arg_bytes, arg_gpu)) return false;
            id<MTL4ArgumentTable> at = ms->arg_table;
            [at setAddress:arg_gpu atIndex:0];
        }
        emit_queue_barrier_if_needed(ms, enc);
        emit_dispatch_barrier(enc, ms->active_stages, want_barrier);
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_raw;
        if (pso != ms->last_pso) {
            [enc setComputePipelineState:pso];
            ms->last_pso = pso;
        }
        const size_t aligned_tg = align_tg_bytes(tg_bytes);
        if (aligned_tg > 0 && aligned_tg != ms->last_tg_bytes) {
            [enc setThreadgroupMemoryLength:aligned_tg atIndex:0];
            ms->last_tg_bytes = aligned_tg;
        }
        const MTLSize threads = MTLSizeMake(tx, ty, tz);
        if (indirect_gpu_addr != 0) {
            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_gpu_addr
                                  threadsPerThreadgroup:threads];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:threads];
        }
        return true;
    }
    return false;
}

bool mtl4_stream_encode_copy(Mtl4Stream* ms,
                             void* src_buf, size_t src_off,
                             void* dst_buf, size_t dst_off,
                             size_t bytes) {
    if (bytes == 0) return true;
    if (!ms || !src_buf || !dst_buf) return false;
    if (@available(macOS 26.0, *)) {
        id<MTL4ComputeCommandEncoder> enc = ensure_encoder(ms);
        if (!enc) return false;
        emit_queue_barrier_if_needed(ms, enc);
        if (ms->active_stages != 0) {
            [enc barrierAfterEncoderStages:ms->active_stages
                       beforeEncoderStages:MTLStageBlit
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [enc copyFromBuffer:(__bridge id<MTLBuffer>)src_buf
               sourceOffset:src_off
                   toBuffer:(__bridge id<MTLBuffer>)dst_buf
          destinationOffset:dst_off
                       size:bytes];
        ms->active_stages = MTLStageBlit;
        ms->last_pso = nil;
        return true;
    }
    return false;
}

bool mtl4_stream_encode_fill(Mtl4Stream* ms,
                             void* dst_buf, size_t dst_off,
                             size_t bytes, uint8_t value) {
    if (bytes == 0) return true;
    if (!ms || !dst_buf) return false;
    if (@available(macOS 26.0, *)) {
        id<MTL4ComputeCommandEncoder> enc = ensure_encoder(ms);
        if (!enc) return false;
        emit_queue_barrier_if_needed(ms, enc);
        if (ms->active_stages != 0) {
            [enc barrierAfterEncoderStages:ms->active_stages
                       beforeEncoderStages:MTLStageBlit
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [enc fillBuffer:(__bridge id<MTLBuffer>)dst_buf
                  range:NSMakeRange(dst_off, bytes)
                  value:value];
        ms->active_stages = MTLStageBlit;
        ms->last_pso = nil;
        return true;
    }
    return false;
}

bool mtl4_stream_encode_graph_seg(Mtl4Stream* ms,
                                  uint64_t args_gpu,
                                  const Mtl4GraphCmd* cmds,
                                  size_t count,
                                  bool force_entry_barrier) {
    if (!ms || !cmds || count == 0) return true;
    if (@available(macOS 26.0, *)) {
        id<MTL4ComputeCommandEncoder> enc = ensure_encoder(ms);
        if (!enc) return false;
        emit_queue_barrier_if_needed(ms, enc);
        id<MTL4ArgumentTable> at = ms->arg_table;
        id<MTLComputePipelineState> last_pso = ms->last_pso;
        size_t last_tg = ms->last_tg_bytes;
        MTLStages active = ms->active_stages;
        for (size_t i = 0; i < count; ++i) {
            const Mtl4GraphCmd& c = cmds[i];
            const bool need_barrier = (i == 0 && force_entry_barrier) || c.want_barrier;
            emit_dispatch_barrier(enc, active, need_barrier);
            id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)c.pso;
            if (pso != last_pso) {
                [enc setComputePipelineState:pso];
                last_pso = pso;
            }
            if (c.tg_bytes > 0 && c.tg_bytes != last_tg) {
                [enc setThreadgroupMemoryLength:c.tg_bytes atIndex:0];
                last_tg = c.tg_bytes;
            }
            if (c.arg_bytes > 0) {
                [at setAddress:(args_gpu + c.arg_offset) atIndex:0];
            }
            const MTLSize threads = MTLSizeMake(c.tx, c.ty, c.tz);
            if (c.indirect_gpu_addr != 0) {
                [enc dispatchThreadgroupsWithIndirectBuffer:c.indirect_gpu_addr
                                      threadsPerThreadgroup:threads];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(c.gx, c.gy, c.gz)
                    threadsPerThreadgroup:threads];
            }
        }
        ms->last_pso = last_pso;
        ms->last_tg_bytes = last_tg;
        ms->active_stages = active;
        return true;
    }
    return false;
}

#else  // !STRATA_POLY_HAVE_MTL4_SDK (e.g., macOS 15 CI SDK)

struct Mtl4Stream {};

Mtl4Stream* mtl4_stream_create(void*) { return nullptr; }
void mtl4_stream_destroy(Mtl4Stream*) {}
bool mtl4_stream_has_open_cb(const Mtl4Stream*) noexcept { return false; }
bool mtl4_stream_begin_cb(Mtl4Stream*) { return false; }
void mtl4_stream_end_encoder(Mtl4Stream*) {}
bool mtl4_stream_commit(Mtl4Stream*, void*, uint64_t, Mtl4FeedbackFn, void*) { return false; }
void mtl4_stream_wait_event(Mtl4Stream*, void*, uint64_t) {}
void mtl4_stream_signal_event(Mtl4Stream*, void*, uint64_t) {}
void mtl4_stream_on_drained(Mtl4Stream*, bool) {}
size_t mtl4_stream_slot_count(const Mtl4Stream*) noexcept { return 0u; }

bool mtl4_stream_encode_dispatch(Mtl4Stream*, void*, const void*, size_t,
                                 uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t,
                                 size_t, uint64_t, bool) { return false; }
bool mtl4_stream_encode_copy(Mtl4Stream*, void*, size_t, void*, size_t, size_t) { return false; }
bool mtl4_stream_encode_fill(Mtl4Stream*, void*, size_t, size_t, uint8_t) { return false; }
bool mtl4_stream_encode_graph_seg(Mtl4Stream*, uint64_t, const Mtl4GraphCmd*, size_t, bool) { return false; }

#endif  // STRATA_POLY_HAVE_MTL4_SDK

}  // namespace mtl4_detail
}  // namespace strata::gpu::metal
