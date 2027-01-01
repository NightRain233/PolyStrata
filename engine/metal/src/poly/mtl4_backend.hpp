// engine/metal/src/poly/mtl4_backend.hpp
// Pure C++ interface for the opt-in native Metal 4 (MTL4) command backend and shared
// per-command-buffer residency-set lifecycle used exclusively by strata_poly_gpu_metal.
// Contains NO Objective-C and NO Metal 4 headers so macOS 15 builds compile cleanly.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::gpu::metal {

/// True iff compiled with macOS 26+ SDK headers providing <Metal/MTL4CommandBuffer.h>.
bool mtl4_sdk_supported() noexcept;

/// True iff running on macOS 26+ and `mtl_dev` (MTL::Device* / id<MTLDevice>, or active/default
/// device when nullptr) supports MTLGPUFamilyMetal4.
bool mtl4_device_supported(void* mtl_dev = nullptr) noexcept;

/// Enable or disable the opt-in native Metal 4 command backend for strata-poly.
/// - enable_mtl4(true): idempotent if already active; verifies SDK and device support,
///   synchronizes existing streams, snapshots all live non-purged allocations into the
///   residency set and commits, then activates MTL4. Returns false if unsupported or sync fails.
/// - enable_mtl4(false): idempotent if already inactive; synchronizes existing streams,
///   drains and destroys per-stream MTL4 queues/slots, and returns to Metal 3.
bool enable_mtl4(bool on);

/// True iff the native Metal 4 command backend is currently active in strata_poly_gpu_metal.
bool mtl4_active() noexcept;

#if defined(STRATA_METAL_TESTING)
namespace testing {
/// Test-only: current MTL4 CB slot ring size on stream `st` (0 if stream has no MTL4 queue).
size_t mtl4_stream_slot_count(void* st);
}  // namespace testing
#endif

namespace mtl4_detail {

struct Mtl4FeedbackInfo {
    bool ok = false;
    const char* error_utf8 = nullptr;
    double gpu_start = 0.0;
    double gpu_end = 0.0;
};

using Mtl4FeedbackFn = void (*)(void* ctx, const Mtl4FeedbackInfo& info);

struct Mtl4GraphCmd {
    void* pso = nullptr;              // MTL::ComputePipelineState* (as id<MTLComputePipelineState>)
    uint64_t arg_offset = 0;          // 256B-aligned offset into graph args buffer
    uint32_t arg_bytes = 0;           // 0 => no buffer(0) address bound
    uint32_t tg_bytes = 0;            // 16B-aligned threadgroup memory length
    uint32_t gx = 1, gy = 1, gz = 1;
    uint32_t tx = 1, ty = 1, tz = 1;
    uint64_t indirect_gpu_addr = 0;   // non-zero => dispatchThreadgroupsWithIndirectBuffer:
    bool want_barrier = false;
};

struct Mtl4Stream;

// ---- Shared per-CB residency-set lifecycle (sole owner in engine/metal/src/poly/) ----
void poly_rs_init(void* mtl_dev);
bool poly_rs_ready() noexcept;
void poly_rs_add_buf(void* mtl_buf, bool commit_now);
void poly_rs_remove_buf(void* mtl_buf, bool commit_now);
void poly_rs_commit();
void poly_rs_commit_if_dirty();
void poly_rs_use_on_m3_cb(void* mtl_cb);

// ---- Auxiliary buffer lifecycle (tracked in residency set; released after synchronous removal) ----
void* mtl4_alloc_aux_buf(size_t bytes);
void mtl4_free_aux_buf(void* aux_buf);
void* mtl4_aux_buf_cpu(void* aux_buf);
uint64_t mtl4_aux_buf_gpu(void* aux_buf);

// ---- Per-stream native MTL4 command queue / unified encoder / CB slot-ring operations ----
Mtl4Stream* mtl4_stream_create(void* mtl_dev);
void mtl4_stream_destroy(Mtl4Stream* ms);
bool mtl4_stream_has_open_cb(const Mtl4Stream* ms) noexcept;
bool mtl4_stream_begin_cb(Mtl4Stream* ms);
void mtl4_stream_end_encoder(Mtl4Stream* ms);
bool mtl4_stream_commit(Mtl4Stream* ms, void* signal_shared_ev, uint64_t signal_value,
                        Mtl4FeedbackFn fn, void* ctx);
void mtl4_stream_wait_event(Mtl4Stream* ms, void* shared_ev, uint64_t value);
void mtl4_stream_signal_event(Mtl4Stream* ms, void* shared_ev, uint64_t value);
void mtl4_stream_on_drained(Mtl4Stream* ms, bool wait_excess);
size_t mtl4_stream_slot_count(const Mtl4Stream* ms) noexcept;

bool mtl4_stream_encode_dispatch(Mtl4Stream* ms,
                                 void* pso,
                                 const void* args,
                                 size_t arg_bytes,
                                 uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t tx, uint32_t ty, uint32_t tz,
                                 size_t tg_bytes,
                                 uint64_t indirect_gpu_addr,
                                 bool want_barrier);

bool mtl4_stream_encode_copy(Mtl4Stream* ms,
                             void* src_buf, size_t src_off,
                             void* dst_buf, size_t dst_off,
                             size_t bytes);

bool mtl4_stream_encode_fill(Mtl4Stream* ms,
                             void* dst_buf, size_t dst_off,
                             size_t bytes, uint8_t value);

bool mtl4_stream_encode_graph_seg(Mtl4Stream* ms,
                                  uint64_t args_gpu,
                                  const Mtl4GraphCmd* cmds,
                                  size_t count,
                                  bool force_entry_barrier);

}  // namespace mtl4_detail
}  // namespace strata::gpu::metal
