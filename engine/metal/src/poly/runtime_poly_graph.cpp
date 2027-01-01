// engine/metal/src/poly/runtime_poly_graph.cpp
// Graph capture, compilation (Metal 3 ICB & native Metal 4 Mtl4GraphSeg), and replay
// for strata_poly_gpu_metal.
#include "runtime_poly_internal.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::gpu {
namespace {

using namespace poly_rt;

inline size_t align_arg_bytes(size_t n) noexcept {
    return (std::max<size_t>(n, 16) + 255) & ~size_t(255);
}

std::shared_ptr<ResourceHold> build_unique_hold(
    const std::vector<Op>& ops,
    const std::vector<std::shared_ptr<ResourceHold>>& extra_holds) {
    auto u = std::make_shared<ResourceHold>();
    std::vector<uint64_t> seen;
    seen.reserve(128);
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    auto add_hold = [&](const std::shared_ptr<ResourceHold>& h) {
        if (!h) return;
        for (const auto& item : h->items) {
            if (std::find(seen.begin(), seen.end(), item.key) != seen.end()) continue;
            auto it = r.by_gpu.find(item.key);
            if (it == r.by_gpu.end() || it->second.purged) continue;
            ++it->second.holds;
            seen.push_back(item.key);
            u->items.push_back({item.key, it->second.buf, it->second.bytes});
        }
    };
    for (const auto& h : extra_holds) add_hold(h);
    for (const auto& op : ops) add_hold(op.resources);
    return u;
}

template <typename SegT>
bool compute_seg_entry_barrier(StreamImpl* s, const SegT& seg) {
    if (s->enc_dispatches <= 0) return false;
    if (s->hs.wave_unknown || seg.entry_unknown) return true;
    for (const auto& a : seg.entry_accesses) {
        for (const auto& w : s->hs.wave_writes) {
            if (intervals_overlap(w, a.key, a.lo, a.hi)) return true;
        }
        if (a.mode != metal::Access::R) {
            for (const auto& rd : s->hs.wave_reads) {
                if (intervals_overlap(rd, a.key, a.lo, a.hi)) return true;
            }
            if (!s->hs.wave_indirect.empty()) {
                for (const auto& ind : s->hs.wave_indirect) {
                    if (!ind.second) continue;
                    for (const auto& item : ind.second->items) {
                        if (item.key == a.key) return true;
                    }
                }
            }
        }
    }
    for (uint64_t tkey : seg.entry_indirect_tables) {
        auto ind = resolve_indirect_hold(tkey);
        if (!ind) return true;
        for (const auto& item : ind->items) {
            for (const auto& w : s->hs.wave_writes) {
                if (intervals_overlap(w, item.key, 0, item.bytes)) return true;
            }
        }
    }
    return false;
}

template <typename SegT>
void update_seg_exit_hazards(StreamImpl* s, const SegT& seg, bool entry_barrier) {
    auto merge_exit = [&](std::vector<HazardInterval>& dst_w,
                          std::vector<HazardInterval>& dst_r,
                          std::vector<std::pair<uint64_t, std::shared_ptr<ResourceHold>>>& dst_i,
                          bool& dst_u) {
        if (dst_u || seg.exit_unknown ||
            dst_w.size() + seg.exit_writes.size() > kMaxWaveIntervals ||
            dst_r.size() + seg.exit_reads.size() > kMaxWaveIntervals) {
            dst_u = true;
        } else {
            dst_w.insert(dst_w.end(), seg.exit_writes.begin(), seg.exit_writes.end());
            dst_r.insert(dst_r.end(), seg.exit_reads.begin(), seg.exit_reads.end());
            for (uint64_t tkey : seg.exit_indirect_tables) {
                bool found = false;
                for (const auto& w : dst_i) {
                    if (w.first == tkey) { found = true; break; }
                }
                if (!found) {
                    auto ind = resolve_indirect_hold(tkey);
                    if (ind && dst_i.size() < kMaxWaveIndirect) dst_i.emplace_back(tkey, std::move(ind));
                    else { dst_u = true; break; }
                }
            }
        }
    };
    if (s->hs.parallel_depth > 0) {
        merge_exit(s->hs.par_writes, s->hs.par_reads, s->hs.par_indirect, s->hs.par_unknown);
    } else if (entry_barrier || seg.barrier_count > 0 || s->enc_dispatches == 0) {
        s->hs.wave_writes = seg.exit_writes;
        s->hs.wave_reads = seg.exit_reads;
        s->hs.wave_unknown = seg.exit_unknown;
        s->hs.wave_indirect.clear();
        for (uint64_t tkey : seg.exit_indirect_tables) {
            auto ind = resolve_indirect_hold(tkey);
            if (ind) s->hs.wave_indirect.emplace_back(tkey, std::move(ind));
            else s->hs.wave_unknown = true;
        }
    } else {
        merge_exit(s->hs.wave_writes, s->hs.wave_reads, s->hs.wave_indirect, s->hs.wave_unknown);
    }
}

void record_seg_prof(Runtime& r, const GraphExecImpl* x, size_t op_begin, size_t op_end,
                     uint32_t barrier_count, uint32_t parallel_skipped_count, bool entry_barrier) {
    const uint64_t total_b = barrier_count + (entry_barrier ? 1u : 0u);
    r.prof.barriers.fetch_add(total_b, std::memory_order_relaxed);
    if (parallel_skipped_count) {
        r.prof.parallel_skipped_barriers.fetch_add(parallel_skipped_count, std::memory_order_relaxed);
    }
    for (size_t i = op_begin; i < op_end; ++i) {
        const Op& o = x->ops[i];
        if (o.kind == Op::ParallelBegin) {
            r.prof.parallel_begins.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (o.kind != Op::Dispatch) continue;
        auto& cat_acc = r.prof.cats[static_cast<size_t>(o.prof_cat)];
        cat_acc.dispatches.fetch_add(1, std::memory_order_relaxed);
        cat_acc.bytes.fetch_add(o.prof_bytes, std::memory_order_relaxed);
        cat_acc.flops.fetch_add(o.prof_flops, std::memory_order_relaxed);
        if (o.prof_meta) {
            o.prof_meta->dispatches.fetch_add(1, std::memory_order_relaxed);
            o.prof_meta->bytes.fetch_add(o.prof_bytes, std::memory_order_relaxed);
            o.prof_meta->flops.fetch_add(o.prof_flops, std::memory_order_relaxed);
        }
    }
}

template <typename SegT>
void record_seg_entry_hazards(const Op& o,
                              const std::shared_ptr<ResourceHold>& ind_hold,
                              const std::shared_ptr<ResourceHold>& ind_hold2,
                              SegT& seg) {
    const bool known_ind = (!o.indirect_table || (o.indirect_readonly && ind_hold != nullptr)) &&
                           (!o.indirect_table2 || (o.indirect_readonly && ind_hold2 != nullptr));
    if (!o.complete_resources || !known_ind) seg.entry_unknown = true;
    const OpAccess* acc = o.access_data();
    const size_t n_acc = o.access_size();
    for (size_t a = 0; a < n_acc; ++a) seg.entry_accesses.push_back(acc[a]);
    if (ind_hold && o.indirect_table_key &&
        std::find(seg.entry_indirect_tables.begin(), seg.entry_indirect_tables.end(), o.indirect_table_key) ==
            seg.entry_indirect_tables.end()) {
        seg.entry_indirect_tables.push_back(o.indirect_table_key);
    }
    if (ind_hold2 && o.indirect_table2_key &&
        std::find(seg.entry_indirect_tables.begin(), seg.entry_indirect_tables.end(), o.indirect_table2_key) ==
            seg.entry_indirect_tables.end()) {
        seg.entry_indirect_tables.push_back(o.indirect_table2_key);
    }
}

template <typename SegT>
void collect_indirect_table_key(const Op& o,
                                std::shared_ptr<ResourceHold>& ind_hold,
                                std::shared_ptr<ResourceHold>& ind_hold2,
                                SegT& seg) {
    if (o.indirect_table) {
        ind_hold = resolve_indirect_hold(o.indirect_table_key);
        if (o.indirect_table_key &&
            std::find(seg.indirect_tables.begin(), seg.indirect_tables.end(), o.indirect_table_key) ==
                seg.indirect_tables.end()) {
            seg.indirect_tables.push_back(o.indirect_table_key);
        }
    }
    if (o.indirect_table2) {
        ind_hold2 = resolve_indirect_hold(o.indirect_table2_key);
        if (o.indirect_table2_key &&
            std::find(seg.indirect_tables.begin(), seg.indirect_tables.end(), o.indirect_table2_key) ==
                seg.indirect_tables.end()) {
            seg.indirect_tables.push_back(o.indirect_table2_key);
        }
    }
}

bool build_icb_segment(GraphExecImpl& gx, size_t begin, size_t end, GraphExecSeg& seg) {
    uint32_t disp_count = 0;
    size_t total_args = 0;
    for (size_t i = begin; i < end; ++i) {
        const Op& o = gx.ops[i];
        if (o.kind != Op::Dispatch) continue;
        if (o.is_indirect_dispatch) return false;
        if (!o.pipe || !o.pipe->supportIndirectCommandBuffers()) return false;
        const size_t ab = o.big_args.empty() ? o.arg_bytes : o.big_args.size();
        if (ab > 4096) return false;
        total_args += align_arg_bytes(ab);
        ++disp_count;
    }
    if (disp_count < 4 || total_args == 0) return false;
    Runtime& r = rt();
    MTL::Buffer* args_buf = r.dev->newBuffer(
        total_args, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
    if (!args_buf) return false;
    MTL::IndirectCommandBufferDescriptor* idesc = MTL::IndirectCommandBufferDescriptor::alloc()->init();
    idesc->setCommandTypes(MTL::IndirectCommandTypeConcurrentDispatch);
    idesc->setInheritBuffers(false);
    idesc->setInheritPipelineState(false);
    idesc->setMaxKernelBufferBindCount(1);
    MTL::IndirectCommandBuffer* icb = r.dev->newIndirectCommandBuffer(idesc, disp_count, MTL::ResourceOptions(0));
    idesc->release();
    if (!icb) {
        args_buf->release();
        return false;
    }

    auto hold = std::make_shared<IcbHold>();
    hold->icb = icb;
    hold->args_buf = args_buf;

    uint8_t* dst = static_cast<uint8_t*>(args_buf->contents());
    size_t arg_off = 0;
    uint32_t k = 0;
    int enc_dispatches = 0;
    bool saw_internal_barrier = false;
    WaveHazardState hs;
    hs.wave_writes.reserve(kMaxWaveIntervals);
    hs.wave_reads.reserve(kMaxWaveIntervals);

    seg.is_icb = true;
    seg.op_begin = begin;
    seg.op_end = end;
    seg.dispatch_count = disp_count;
    seg.barrier_count = 0;
    seg.parallel_skipped_count = 0;
    seg.icb_hold = std::move(hold);
    {
        std::vector<uint64_t> seen_keys;
        seen_keys.reserve(64);
        auto add_seg_hold = [&](const std::shared_ptr<ResourceHold>& rh) {
            if (!rh) return;
            for (const auto& item : rh->items) {
                if (std::find(seen_keys.begin(), seen_keys.end(), item.key) != seen_keys.end()) continue;
                seen_keys.push_back(item.key);
                seg.unique_bufs.push_back(item);
            }
        };
        for (const auto& rh : gx.holds) add_seg_hold(rh);
        for (size_t i = begin; i < end; ++i) {
            if (gx.ops[i].kind == Op::Dispatch) add_seg_hold(gx.ops[i].resources);
        }
    }

    for (size_t i = begin; i < end; ++i) {
        const Op& o = gx.ops[i];
        if (o.kind == Op::ParallelBegin) { hs.parallel_begin(); continue; }
        if (o.kind == Op::ParallelEnd) { hs.parallel_end(kMaxWaveIntervals, kMaxWaveIndirect); continue; }
        std::shared_ptr<ResourceHold> ind_hold, ind_hold2;
        collect_indirect_table_key(o, ind_hold, ind_hold2, seg);
        bool skipped_par = false;
        const bool want_barrier = step_wave_hazards(hs, enc_dispatches, o, ind_hold, &skipped_par, ind_hold2);
        if (want_barrier) { saw_internal_barrier = true; ++seg.barrier_count; }
        else if (skipped_par) ++seg.parallel_skipped_count;
        if (!saw_internal_barrier) record_seg_entry_hazards(o, ind_hold, ind_hold2, seg);
        ++enc_dispatches;

        const void* ab_ptr = o.big_args.empty() ? o.args : o.big_args.data();
        const size_t ab_sz = o.big_args.empty() ? o.arg_bytes : o.big_args.size();
        if (ab_sz) std::memcpy(dst + arg_off, ab_ptr, ab_sz);

        MTL::IndirectComputeCommand* cmd = icb->indirectComputeCommand(k++);
        if (want_barrier) cmd->setBarrier();
        cmd->setComputePipelineState(o.pipe);
        cmd->setKernelBuffer(args_buf, arg_off, 0);
        if (o.tg_bytes) cmd->setThreadgroupMemoryLength((o.tg_bytes + 15) & ~size_t(15), 0);
        cmd->concurrentDispatchThreadgroups(MTL::Size(o.groups.x, o.groups.y, o.groups.z),
                                            MTL::Size(o.threads.x, o.threads.y, o.threads.z));
        arg_off += align_arg_bytes(ab_sz);
    }
    seg.exit_writes = std::move(hs.wave_writes);
    seg.exit_reads = std::move(hs.wave_reads);
    seg.exit_unknown = hs.wave_unknown;
    for (const auto& ind : hs.wave_indirect) seg.exit_indirect_tables.push_back(ind.first);
    return true;
}

bool build_mtl4_graph_segment(GraphExecImpl& gx, size_t begin, size_t end, Mtl4GraphSeg& seg) {
    uint32_t disp_count = 0;
    size_t total_args = 0;
    for (size_t i = begin; i < end; ++i) {
        const Op& o = gx.ops[i];
        if (o.kind != Op::Dispatch) continue;
        if (!o.pipe) return false;
        if (o.is_indirect_dispatch && !o.ind_dispatch_buf) return false;
        const size_t ab = o.big_args.empty() ? o.arg_bytes : o.big_args.size();
        if (ab > 4096) return false;
        if (ab > 0) total_args += align_arg_bytes(ab);
        ++disp_count;
    }
    if (disp_count < 4) return false;

    std::shared_ptr<Mtl4ArgsHold> args_hold;
    uint8_t* dst = nullptr;
    if (total_args > 0) {
        void* aux = metal::mtl4_detail::mtl4_alloc_aux_buf(total_args);
        if (!aux) return false;
        args_hold = std::make_shared<Mtl4ArgsHold>(aux, metal::mtl4_detail::mtl4_aux_buf_gpu(aux));
        dst = static_cast<uint8_t*>(metal::mtl4_detail::mtl4_aux_buf_cpu(aux));
    }

    size_t arg_off = 0;
    int enc_dispatches = 0;
    bool saw_internal_barrier = false;
    WaveHazardState hs;
    hs.wave_writes.reserve(kMaxWaveIntervals);
    hs.wave_reads.reserve(kMaxWaveIntervals);

    seg = Mtl4GraphSeg{};
    seg.op_begin = begin;
    seg.op_end = end;
    seg.dispatch_count = disp_count;
    seg.args_hold = std::move(args_hold);
    seg.cmds.reserve(disp_count);

    for (size_t i = begin; i < end; ++i) {
        const Op& o = gx.ops[i];
        if (o.kind == Op::ParallelBegin) { hs.parallel_begin(); continue; }
        if (o.kind == Op::ParallelEnd) { hs.parallel_end(kMaxWaveIntervals, kMaxWaveIndirect); continue; }
        std::shared_ptr<ResourceHold> ind_hold, ind_hold2;
        collect_indirect_table_key(o, ind_hold, ind_hold2, seg);
        bool skipped_par = false;
        const bool want_barrier = step_wave_hazards(hs, enc_dispatches, o, ind_hold, &skipped_par, ind_hold2);
        if (want_barrier) { saw_internal_barrier = true; ++seg.barrier_count; }
        else if (skipped_par) ++seg.parallel_skipped_count;
        if (!saw_internal_barrier) record_seg_entry_hazards(o, ind_hold, ind_hold2, seg);
        ++enc_dispatches;

        const void* ab_ptr = o.big_args.empty() ? o.args : o.big_args.data();
        const size_t ab_sz = o.big_args.empty() ? o.arg_bytes : o.big_args.size();
        metal::mtl4_detail::Mtl4GraphCmd cmd{};
        cmd.pso = o.pipe;
        if (ab_sz > 0) {
            std::memcpy(dst + arg_off, ab_ptr, ab_sz);
            cmd.arg_offset = arg_off;
            cmd.arg_bytes = static_cast<uint32_t>(ab_sz);
            arg_off += align_arg_bytes(ab_sz);
        }
        cmd.tg_bytes = static_cast<uint32_t>((o.tg_bytes + 15) & ~size_t(15));
        cmd.gx = o.groups.x;
        cmd.gy = o.groups.y;
        cmd.gz = o.groups.z;
        cmd.tx = o.threads.x;
        cmd.ty = o.threads.y;
        cmd.tz = o.threads.z;
        if (o.is_indirect_dispatch) {
            cmd.indirect_gpu_addr = o.ind_dispatch_buf->gpuAddress() + o.ind_dispatch_offset;
            ++seg.indirect_dispatch_count;
        }
        cmd.want_barrier = want_barrier;
        seg.cmds.push_back(cmd);
    }
    seg.exit_writes = std::move(hs.wave_writes);
    seg.exit_reads = std::move(hs.wave_reads);
    seg.exit_unknown = hs.wave_unknown;
    for (const auto& ind : hs.wave_indirect) seg.exit_indirect_tables.push_back(ind.first);
    return true;
}

template <typename BuildFn, typename PushNonSegFn>
void partition_balanced_segments(const std::vector<Op>& ops, BuildFn&& try_build, PushNonSegFn&& push_cpu) {
    size_t i = 0;
    const size_t n = ops.size();
    while (i < n) {
        if (ops[i].kind == Op::Dispatch || ops[i].kind == Op::ParallelBegin) {
            size_t j = i;
            int pdepth = 0;
            size_t last_bal = i;
            uint32_t disp = 0;
            uint32_t last_bal_disp = 0;
            while (j < n) {
                const auto k = ops[j].kind;
                if (k == Op::Dispatch) {
                    ++disp;
                    ++j;
                    if (pdepth == 0) { last_bal = j; last_bal_disp = disp; }
                } else if (k == Op::ParallelBegin) {
                    ++pdepth;
                    ++j;
                } else if (k == Op::ParallelEnd && pdepth > 0) {
                    --pdepth;
                    ++j;
                    if (pdepth == 0) { last_bal = j; last_bal_disp = disp; }
                } else {
                    break;
                }
            }
            if (last_bal_disp >= 4 && try_build(i, last_bal)) {
                i = last_bal;
                continue;
            }
        }
        size_t j = i + 1;
        while (j < n && ops[j].kind != Op::Dispatch && ops[j].kind != Op::ParallelBegin) ++j;
        push_cpu(i, j);
        i = j;
    }
}

void reset_parallel_state(StreamImpl* s) {
    s->hs.parallel_depth = 0;
    s->hs.par_writes.clear();
    s->hs.par_reads.clear();
    s->hs.par_indirect.clear();
    s->hs.par_unknown = false;
}

}  // namespace

Error begin_capture(Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) return fail(kErrorInvalidValue);
    reset_parallel_state(s);
    flush(s, FlushReason::Sync);
    s->rec = new GraphImpl;
    return kSuccess;
}

Error end_capture(Stream st, Graph* g) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    reset_parallel_state(s);
    if (!s->rec) { *g = nullptr; return fail(kErrorInvalidValue); }
    if (std::any_of(s->rec->ops.begin(), s->rec->ops.end(), [](const Op& o) {
            return o.kind == Op::Dispatch && !o.complete_resources;
        })) {
        auto hold = hold_resources({}, true);
        for (auto& op : s->rec->ops)
            if (op.kind == Op::Dispatch && !op.complete_resources) op.resources = hold;
    }
    *g = s->rec;
    s->rec = nullptr;
    return kSuccess;
}

bool stream_capturing(Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    return s->rec != nullptr;
}

Error graph_node_count(Graph g, size_t* n) {
    *n = g ? g->ops.size() : 0;
    return kSuccess;
}

Error graph_instantiate(GraphExec* x, Graph g) {
    auto* gx = new GraphExecImpl{g->ops, g->holds, build_unique_hold(g->ops, g->holds), {}, {}, {}, false, false};
    for (const Op& o : gx->ops) {
        if (o.kind == Op::Wait && o.ev &&
            std::find(gx->wait_events.begin(), gx->wait_events.end(), o.ev) == gx->wait_events.end()) {
            gx->wait_events.push_back(o.ev);
        }
    }
    Runtime& r = rt();
    if (r.prof.level < 2 && !gx->ops.empty()) {
        if (r.mtl4_enabled.load(std::memory_order_acquire)) {
            partition_balanced_segments(
                gx->ops,
                [&](size_t begin, size_t end) {
                    Mtl4ExecSeg es;
                    es.is_mtl4 = true;
                    es.op_begin = begin;
                    es.op_end = end;
                    if (!build_mtl4_graph_segment(*gx, begin, end, es.seg)) return false;
                    gx->mtl4_segments.push_back(std::move(es));
                    gx->has_mtl4 = true;
                    return true;
                },
                [&](size_t begin, size_t end) {
                    Mtl4ExecSeg cpu;
                    cpu.is_mtl4 = false;
                    cpu.op_begin = begin;
                    cpu.op_end = end;
                    gx->mtl4_segments.push_back(std::move(cpu));
                });
        } else if (icb_enabled()) {
            partition_balanced_segments(
                gx->ops,
                [&](size_t begin, size_t end) {
                    GraphExecSeg seg;
                    if (!build_icb_segment(*gx, begin, end, seg)) return false;
                    gx->segments.push_back(std::move(seg));
                    gx->has_icb = true;
                    return true;
                },
                [&](size_t begin, size_t end) {
                    GraphExecSeg cpu;
                    cpu.is_icb = false;
                    cpu.op_begin = begin;
                    cpu.op_end = end;
                    gx->segments.push_back(std::move(cpu));
                });
        }
    }
    *x = gx;
    return kSuccess;
}

Error graph_launch(GraphExec x, Stream st) {
    StreamImpl* s = S(st);
    std::unique_lock<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) {
        s->rec->ops.insert(s->rec->ops.end(), x->ops.begin(), x->ops.end());
        s->rec->holds.insert(s->rec->holds.end(), x->holds.begin(), x->holds.end());
        return kSuccess;
    }
    if (!x->wait_events.empty()) {
        stream_lock.unlock();
        for (const auto& ev : x->wait_events) flush_event_owner(ev, s);
        stream_lock.lock();
        if (s->destroyed) return kSuccess;
        if (s->rec) {
            s->rec->ops.insert(s->rec->ops.end(), x->ops.begin(), x->ops.end());
            s->rec->holds.insert(s->rec->holds.end(), x->holds.begin(), x->holds.end());
            return kSuccess;
        }
    }
    Runtime& r = rt();
    const int prof_lvl = r.prof.level;
    if (__builtin_expect(prof_lvl > 0, 0)) {
        r.prof.graph_launches.fetch_add(1, std::memory_order_relaxed);
        r.prof.graph_ops_replayed.fetch_add(x->ops.size(), std::memory_order_relaxed);
    }
    auto ensure_graph_hold = [&]() {
        if (x->unique_hold && (s->resources.empty() || s->resources.back() != x->unique_hold)) {
            s->resources.push_back(x->unique_hold);
        }
    };
    ensure_graph_hold();

    const bool use_mtl4 = ensure_mtl4_stream(s);
    if (use_mtl4 && x->has_mtl4 && prof_lvl < 2) {
        for (const auto& es : x->mtl4_segments) {
            if (!es.is_mtl4) {
                for (size_t i = es.op_begin; i < es.op_end; ++i) {
                    if (x->ops[i].kind == Op::Dispatch) ensure_graph_hold();
                    const Error e = run_op(s, x->ops[i], true, &stream_lock);
                    if (e != kSuccess) { s->hs.reset(); return e; }
                }
                continue;
            }
            const Mtl4GraphSeg& seg = es.seg;
            if (s->pending > 0 && s->pending + static_cast<int>(seg.dispatch_count) > kFlushEvery) {
                flush(s, FlushReason::Auto);
            }
            ensure_graph_hold();
            if (seg.args_hold && (s->mtl4_holds.empty() || s->mtl4_holds.back() != seg.args_hold)) {
                s->mtl4_holds.push_back(seg.args_hold);
            }
            for (uint64_t tkey : seg.indirect_tables) {
                auto ind = resolve_indirect_hold(tkey);
                if (!ind) s->fallback_residency = true;
                else if (s->resources.empty() || s->resources.back() != ind) s->resources.push_back(ind);
            }
            const bool entry_barrier = compute_seg_entry_barrier(s, seg);
            if (!metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) {
                if (!metal::mtl4_detail::mtl4_stream_begin_cb(s->mtl4_stream)) {
                    s->hs.reset();
                    return fail(kErrorLaunchFailure);
                }
                ++r.stats.command_buffers;
            }
            const uint64_t args_gpu = seg.args_hold ? seg.args_hold->gpu_addr : 0ULL;
            if (!metal::mtl4_detail::mtl4_stream_encode_graph_seg(
                    s->mtl4_stream, args_gpu, seg.cmds.data(), seg.cmds.size(), entry_barrier)) {
                s->hs.reset();
                return fail(kErrorLaunchFailure);
            }
            if (entry_barrier) {
                s->hs.clear_wave();
            } else if (s->hs.parallel_depth > 0 && seg.barrier_count > 0) {
                s->hs.clear_wave();
            }
            update_seg_exit_hazards(s, seg, entry_barrier);
            ++s->enc_dispatches;
            r.stats.dispatches.fetch_add(seg.dispatch_count, std::memory_order_relaxed);
            if (seg.indirect_dispatch_count > 0) {
                r.stats.indirect_dispatches.fetch_add(seg.indirect_dispatch_count, std::memory_order_relaxed);
            }
            if (__builtin_expect(prof_lvl > 0, 0)) {
                record_seg_prof(r, x, seg.op_begin, seg.op_end, seg.barrier_count,
                                seg.parallel_skipped_count, entry_barrier);
            }
            s->pending += static_cast<int>(seg.dispatch_count);
            if (s->pending >= kFlushEvery) flush(s, FlushReason::Auto);
        }
        return kSuccess;
    }

    if (!use_mtl4 && x->has_icb && prof_lvl < 2) {
        for (const auto& seg : x->segments) {
            if (!seg.is_icb) {
                for (size_t i = seg.op_begin; i < seg.op_end; ++i) {
                    if (x->ops[i].kind == Op::Dispatch) ensure_graph_hold();
                    const Error e = run_op(s, x->ops[i], true, &stream_lock);
                    if (e != kSuccess) { s->hs.reset(); return e; }
                }
                continue;
            }
            if (s->pending > 0 && s->pending + static_cast<int>(seg.dispatch_count) > kFlushEvery) {
                flush(s, FlushReason::Auto);
            }
            ensure_graph_hold();
            MTL::ComputeCommandEncoder* e = encoder(s);
            for (const auto& item : seg.unique_bufs) use_buf(s, e, item.key, item.buf);
            s->icb_resources.push_back(seg.icb_hold);
            use_buf(s, e, seg.icb_hold->args_buf->gpuAddress(), seg.icb_hold->args_buf);
            for (uint64_t tkey : seg.indirect_tables) {
                auto ind = resolve_indirect_hold(tkey);
                if (!ind) s->fallback_residency = true;
                else use_hold(s, e, ind);
            }
            const bool entry_barrier = compute_seg_entry_barrier(s, seg);
            if (entry_barrier) {
                e->memoryBarrier(MTL::BarrierScopeBuffers);
                s->hs.clear_wave();
            } else if (s->hs.parallel_depth > 0 && seg.barrier_count > 0) {
                s->hs.clear_wave();
            }
            update_seg_exit_hazards(s, seg, entry_barrier);
            e->executeCommandsInBuffer(seg.icb_hold->icb, NS::Range::Make(0, seg.dispatch_count));
            ++s->enc_dispatches;
            r.stats.dispatches.fetch_add(seg.dispatch_count, std::memory_order_relaxed);
            if (__builtin_expect(prof_lvl > 0, 0)) {
                record_seg_prof(r, x, seg.op_begin, seg.op_end, seg.barrier_count,
                                seg.parallel_skipped_count, entry_barrier);
            }
            s->pending += static_cast<int>(seg.dispatch_count);
            if (s->pending >= kFlushEvery) flush(s, FlushReason::Auto);
        }
        return kSuccess;
    }

    for (const Op& o : x->ops) {
        if (o.kind == Op::Dispatch) ensure_graph_hold();
        const Error e = run_op(s, o, true, &stream_lock);
        if (e != kSuccess) { s->hs.reset(); return e; }
    }
    return kSuccess;
}

Error graph_upload(GraphExec, Stream) { return kSuccess; }
Error graph_destroy(Graph g) { delete g; return kSuccess; }
Error graph_exec_destroy(GraphExec x) { delete x; return kSuccess; }

}  // namespace strata::gpu
