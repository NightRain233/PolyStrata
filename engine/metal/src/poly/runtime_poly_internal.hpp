// engine/metal/src/poly/runtime_poly_internal.hpp
// Internal structures and helper declarations shared between runtime_poly.cpp and runtime_poly_graph.cpp.
#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "mtl4_backend.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::gpu {

struct Completion {
    MTL::SharedEvent* timeline = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    uint64_t completed = 0;
    std::atomic<uint64_t> status_value{0};
    std::atomic<uint64_t> pending_host_funcs{0};
    std::atomic<bool> failed{false};
    ~Completion() { if (timeline) timeline->release(); }
};

struct EventState {
    std::mutex mu;
    std::shared_ptr<Completion> completion;
    uint64_t value = 0;
    uint64_t owner_id = 0;
};

struct EventImpl {
    std::shared_ptr<EventState> state = std::make_shared<EventState>();
};

namespace poly_rt {

constexpr int kFlushEvery = 4096;
constexpr size_t kMaxWaveIntervals = 128;
constexpr size_t kMaxWaveIndirect = 8;

struct Alloc {
    MTL::Buffer* buf = nullptr;
    uint64_t gpu = 0;
    uint8_t* cpu = nullptr;
    size_t bytes = 0;
    bool host = false;
    size_t holds = 0;
    bool retired = false;
    bool purged = false;
};

struct HeldBuf {
    uint64_t key = 0;
    MTL::Buffer* buf = nullptr;
    size_t bytes = 0;
};

void release_resources(const std::vector<HeldBuf>& items);

struct ResourceHold {
    std::vector<HeldBuf> items;
    ~ResourceHold() { release_resources(items); }
};

struct IcbHold {
    MTL::IndirectCommandBuffer* icb = nullptr;
    MTL::Buffer* args_buf = nullptr;
    ~IcbHold() {
        if (icb) icb->release();
        if (args_buf) args_buf->release();
    }
};

struct Mtl4ArgsHold {
    void* aux_buf = nullptr;
    uint64_t gpu_addr = 0;
    Mtl4ArgsHold() = default;
    Mtl4ArgsHold(void* p, uint64_t g) : aux_buf(p), gpu_addr(g) {}
    ~Mtl4ArgsHold() {
        if (aux_buf) metal::mtl4_detail::mtl4_free_aux_buf(aux_buf);
    }
    Mtl4ArgsHold(const Mtl4ArgsHold&) = delete;
    Mtl4ArgsHold& operator=(const Mtl4ArgsHold&) = delete;
};

struct ProfPipeMeta {
    std::string name;
    metal::ProfCat cat = metal::ProfCat::Other;
    std::atomic<uint64_t> dispatches{0}, barriers{0}, bytes{0}, flops{0}, gpu_ns{0};
};

struct ProfCatAccum {
    std::atomic<uint64_t> dispatches{0}, barriers{0}, bytes{0}, flops{0}, gpu_ns{0};
};

enum class FlushReason : uint8_t { Other = 0, Auto, RecordEvent, Sync, Submit, Prof2 };

struct OpAccess {
    uint64_t key = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
    metal::Access mode = metal::Access::RW;
};

struct HazardInterval {
    uint64_t key = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
};

struct Op {
    static constexpr size_t kInlineAccess = 16;
    enum Kind {
        Dispatch, Copy, Fill, Record, Wait, Submit, ParallelBegin, ParallelEnd, BellSignal, BellWait
    } kind = Dispatch;
    MTL::ComputePipelineState* pipe = nullptr;
    uint8_t args[256]{};
    size_t arg_bytes = 0;
    std::vector<uint8_t> big_args;
    metal::Grid groups, threads;
    size_t tg_bytes = 0;
    bool is_indirect_dispatch = false;
    MTL::Buffer* ind_dispatch_buf = nullptr;
    size_t ind_dispatch_offset = 0;
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    int value = 0;
    uint64_t bell_offset = 0;
    std::shared_ptr<EventState> ev;
    std::shared_ptr<ResourceHold> resources;
    bool complete_resources = false;
    const void* indirect_table = nullptr;
    uint64_t indirect_table_key = 0;
    const void* indirect_table2 = nullptr;
    uint64_t indirect_table2_key = 0;
    bool indirect_readonly = true;
    OpAccess inline_access[kInlineAccess]{};
    uint16_t n_inline_access = 0;
    std::vector<OpAccess> extra_access;
    uint32_t prof_pipe_id = 0;
    ProfPipeMeta* prof_meta = nullptr;
    metal::ProfCat prof_cat = metal::ProfCat::Other;
    uint64_t prof_bytes = 0;
    uint64_t prof_flops = 0;

    void add_access(const OpAccess& a) {
        if (extra_access.empty() && n_inline_access < kInlineAccess) {
            inline_access[n_inline_access++] = a;
        } else {
            if (extra_access.empty()) {
                extra_access.assign(inline_access, inline_access + n_inline_access);
                n_inline_access = 0;
            }
            extra_access.push_back(a);
        }
    }
    const OpAccess* access_data() const { return extra_access.empty() ? inline_access : extra_access.data(); }
    size_t access_size() const { return extra_access.empty() ? n_inline_access : extra_access.size(); }
};

struct WaveHazardState {
    std::vector<HazardInterval> wave_writes;
    std::vector<HazardInterval> wave_reads;
    std::vector<std::pair<uint64_t, std::shared_ptr<ResourceHold>>> wave_indirect;
    bool wave_unknown = false;
    std::vector<HazardInterval> par_writes;
    std::vector<HazardInterval> par_reads;
    std::vector<std::pair<uint64_t, std::shared_ptr<ResourceHold>>> par_indirect;
    bool par_unknown = false;
    int parallel_depth = 0;

    void clear_wave() {
        wave_writes.clear();
        wave_reads.clear();
        wave_indirect.clear();
        wave_unknown = false;
        par_writes.clear();
        par_reads.clear();
        par_indirect.clear();
        par_unknown = false;
    }

    void reset() {
        clear_wave();
        parallel_depth = 0;
    }

    void parallel_begin() { ++parallel_depth; }

    void parallel_end(size_t max_intervals, size_t max_indirect) {
        if (parallel_depth <= 0) return;
        --parallel_depth;
        if (parallel_depth > 0) return;
        if (par_unknown) wave_unknown = true;
        if (!wave_unknown) {
            if (wave_writes.size() + par_writes.size() > max_intervals ||
                wave_reads.size() + par_reads.size() > max_intervals) {
                wave_unknown = true;
            } else {
                wave_writes.insert(wave_writes.end(), par_writes.begin(), par_writes.end());
                wave_reads.insert(wave_reads.end(), par_reads.begin(), par_reads.end());
            }
            for (auto& ind : par_indirect) {
                bool found = false;
                for (const auto& w : wave_indirect) {
                    if (w.first == ind.first) { found = true; break; }
                }
                if (!found) {
                    if (wave_indirect.size() < max_indirect) wave_indirect.push_back(std::move(ind));
                    else { wave_unknown = true; break; }
                }
            }
        }
        par_writes.clear();
        par_reads.clear();
        par_indirect.clear();
        par_unknown = false;
    }
};

struct GraphExecSeg {
    bool is_icb = false;
    size_t op_begin = 0;
    size_t op_end = 0;
    uint32_t dispatch_count = 0;
    uint32_t barrier_count = 0;
    uint32_t parallel_skipped_count = 0;
    std::shared_ptr<IcbHold> icb_hold;
    std::vector<HeldBuf> unique_bufs;
    std::vector<uint64_t> indirect_tables;
    std::vector<OpAccess> entry_accesses;
    std::vector<uint64_t> entry_indirect_tables;
    bool entry_unknown = false;
    std::vector<HazardInterval> exit_writes;
    std::vector<HazardInterval> exit_reads;
    std::vector<uint64_t> exit_indirect_tables;
    bool exit_unknown = false;
};

struct Mtl4GraphSeg {
    size_t op_begin = 0;
    size_t op_end = 0;
    uint32_t dispatch_count = 0;
    uint32_t indirect_dispatch_count = 0;
    uint32_t barrier_count = 0;
    uint32_t parallel_skipped_count = 0;
    std::shared_ptr<Mtl4ArgsHold> args_hold;
    std::vector<metal::mtl4_detail::Mtl4GraphCmd> cmds;
    std::vector<uint64_t> indirect_tables;
    std::vector<OpAccess> entry_accesses;
    std::vector<uint64_t> entry_indirect_tables;
    bool entry_unknown = false;
    std::vector<HazardInterval> exit_writes;
    std::vector<HazardInterval> exit_reads;
    std::vector<uint64_t> exit_indirect_tables;
    bool exit_unknown = false;
};

struct Mtl4ExecSeg {
    bool is_mtl4 = false;
    size_t op_begin = 0;
    size_t op_end = 0;
    Mtl4GraphSeg seg;
};

struct Runtime {
    MTL::Device* dev = nullptr;
    std::mutex mu;
    std::recursive_mutex streams_mu;
    std::mutex mtl4_switch_mu;
    std::atomic<bool> mtl4_enabled{false};
    std::atomic<uint64_t> mtl4_create_inflight{0};
    std::unordered_map<uint64_t, std::shared_ptr<StreamImpl>> streams;
    std::atomic<uint64_t> next_stream_id{1};
    std::atomic<bool> failed{false};
    std::atomic<bool> optimize{false};
    std::atomic<bool> scoped{false};
#if defined(STRATA_METAL_TESTING)
    std::atomic<bool> fail_next{false};
    std::atomic<int> fail_allocation{-1};
    std::atomic<size_t> residency_bytes{0};
#endif
    std::map<uint64_t, std::vector<const void*>> indirect;
    std::map<uint64_t, Alloc> by_gpu;
    std::map<uintptr_t, uint64_t> by_cpu;
    size_t live_alloc_bytes = 0;
    size_t peak_alloc_bytes = 0;
    StreamImpl* legacy = nullptr;
    std::map<std::string, MTL::ComputePipelineState*> pipes;
    std::map<std::string, MTL::Library*> libs;
    struct Counters {
        std::atomic<uint64_t> dispatches{0}, indirect_dispatches{0}, command_buffers{0}, blits{0}, host_syncs{0};
    } stats;
    struct ProfState {
        int level = 0;
        const char* json_path = nullptr;
        std::atomic<uint64_t> barriers{0}, barrier_encode_ns{0}, parallel_begins{0}, parallel_skipped_barriers{0};
        std::atomic<uint64_t> cb_auto_flushes{0}, cb_record_event_flushes{0}, cb_sync_flushes{0}, cb_submit_flushes{0},
            cb_prof_flushes{0};
        std::atomic<uint64_t> cb_commit_ns{0}, cb_gpu_ns{0}, blit_gpu_ns{0};
        std::atomic<uint64_t> launch_host_func_calls{0}, launch_host_func_stall_ns{0}, launch_host_func_cb_ns{0};
        std::atomic<uint64_t> wait_value_calls{0}, wait_value_spin_ns{0}, wait_value_sleep_ns{0};
        std::atomic<uint64_t> graph_launches{0}, graph_ops_replayed{0}, memcpy_h2d_d2h_sync_stalls{0};
        ProfCatAccum cats[static_cast<size_t>(metal::ProfCat::Count)]{};
        std::deque<ProfPipeMeta> pipe_metas;
        std::unordered_map<const MTL::ComputePipelineState*, std::pair<uint32_t, ProfPipeMeta*>> pipe_lookup;
    } prof;
};

Runtime& rt();
StreamImpl* S(Stream s);
Error fail(Error e);
bool icb_enabled();
bool ensure_mtl4_stream(StreamImpl* s);
bool stream_has_open_cb(const StreamImpl* s) noexcept;
const Alloc* find_unlocked(Runtime& r, const void* p, size_t* off);
std::shared_ptr<ResourceHold> hold_resources(const std::vector<const void*>& pointers, bool all = false);
std::shared_ptr<ResourceHold> resolve_indirect_hold(uint64_t table_key);
inline bool intervals_overlap(const HazardInterval& iv, uint64_t key, uint64_t lo, uint64_t hi) {
    return iv.key == key && iv.lo < hi && lo < iv.hi;
}
bool step_wave_hazards(WaveHazardState& hs,
                       int enc_dispatches,
                       const Op& o,
                       const std::shared_ptr<ResourceHold>& indirect_hold,
                       bool* skipped_by_parallel = nullptr,
                       const std::shared_ptr<ResourceHold>& indirect_hold2 = nullptr);
MTL::ComputeCommandEncoder* encoder(StreamImpl* s);
void use_buf(StreamImpl* s, MTL::ComputeCommandEncoder* e, uint64_t key, MTL::Buffer* buf);
void use_hold(StreamImpl* s, MTL::ComputeCommandEncoder* e, const std::shared_ptr<ResourceHold>& h);
void flush(StreamImpl* s, FlushReason reason = FlushReason::Other);
bool flush_event_owner(const std::shared_ptr<EventState>& e, StreamImpl* exclude = nullptr);
Error run_op(StreamImpl* s, const Op& o, bool skip_direct_use_hold = false,
             std::unique_lock<std::recursive_mutex>* stream_lock = nullptr);
Error synchronize_all(bool handler);

}  // namespace poly_rt

struct GraphImpl {
    std::vector<poly_rt::Op> ops;
    std::vector<std::shared_ptr<poly_rt::ResourceHold>> holds;
};

struct GraphExecImpl {
    std::vector<poly_rt::Op> ops;
    std::vector<std::shared_ptr<poly_rt::ResourceHold>> holds;
    std::shared_ptr<poly_rt::ResourceHold> unique_hold;
    std::vector<poly_rt::GraphExecSeg> segments;
    std::vector<poly_rt::Mtl4ExecSeg> mtl4_segments;
    std::vector<std::shared_ptr<EventState>> wait_events;
    bool has_icb = false;
    bool has_mtl4 = false;
};

struct StreamImpl {
    std::recursive_mutex mu;
    uint64_t id = 0;
    bool destroyed = false;
    MTL::CommandQueue* q = nullptr;
    MTL::CommandBuffer* cb = nullptr;
    MTL::ComputeCommandEncoder* enc = nullptr;
    MTL::Fence* fence = nullptr;
    bool fence_written = false;
    metal::mtl4_detail::Mtl4Stream* mtl4_stream = nullptr;
    bool mtl4_failed = false;
    MTL::SharedEvent* tl = nullptr;
    MTL::SharedEvent* bell_ev = nullptr;
    uint64_t bell_ev_next = 0;
    uint64_t bell_pass_base = 0;
    std::shared_ptr<Completion> completion = std::make_shared<Completion>();
    uint64_t submitted = 0;
    int pending = 0;
    GraphImpl* rec = nullptr;
    std::vector<std::shared_ptr<poly_rt::ResourceHold>> resources;
    std::vector<std::shared_ptr<poly_rt::IcbHold>> icb_resources;
    std::vector<std::shared_ptr<poly_rt::Mtl4ArgsHold>> mtl4_holds;
    std::vector<std::pair<HostFn, void*>> host_funcs;
    struct EncSlot { uint64_t key = 0; uint32_t epoch = 0; };
    std::vector<EncSlot> enc_slots;
    uint32_t enc_epoch = 1;
    size_t enc_slot_count = 0;
    poly_rt::WaveHazardState hs;
    int enc_dispatches = 0;
    bool fallback_residency = false;
    poly_rt::ProfPipeMeta* cb_prof_meta = nullptr;
    metal::ProfCat cb_prof_cat = metal::ProfCat::Other;
    bool cb_prof_is_blit = false;
    ~StreamImpl() {
        if (mtl4_stream) {
            metal::mtl4_detail::mtl4_stream_destroy(mtl4_stream);
            mtl4_stream = nullptr;
        }
        if (bell_ev) bell_ev->release();
        if (fence) fence->release();
        if (q) q->release();
    }
};

}  // namespace strata::gpu
