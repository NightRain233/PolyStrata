// engine/metal/src/poly/runtime_poly.cpp
// strata-poly Metal device runtime (strata_poly_gpu_metal): exact port of engine/metal/src/gpu/runtime.cpp
// wired cleanly to the opt-in native Metal 4 (MTL4) command backend (mtl4_backend.hpp/.mm).
// Keeps upstream engine/metal/src/gpu/runtime.cpp at 0-byte diff; never linked alongside strata_gpu_metal.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <execinfo.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "poly_env.hpp"
#include "runtime_poly_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::gpu {
namespace poly_rt {
namespace {

int parse_prof_level() {
    const char* v = strata::poly::env::env_str("STRATA_METAL_PROF");
    if (!v || !*v) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    const int n = std::atoi(v);
    return n > 0 ? std::min(n, 2) : 0;
}

const char* prof_cat_name(metal::ProfCat c) {
    switch (c) {
        case metal::ProfCat::GemmPrefill: return "GemmPrefill";
        case metal::ProfCat::GemvDecode: return "GemvDecode";
        case metal::ProfCat::Quantize: return "Quantize";
        case metal::ProfCat::KvCopy: return "KvCopy";
        case metal::ProfCat::Attention: return "Attention";
        case metal::ProfCat::GdnScan: return "GdnScan";
        case metal::ProfCat::GdnOther: return "GdnOther";
        case metal::ProfCat::ConvMix: return "ConvMix";
        case metal::ProfCat::NormElem: return "NormElem";
        case metal::ProfCat::DraftDs: return "DraftDs";
        case metal::ProfCat::Other: return "Other";
        case metal::ProfCat::Count: return "Other";
    }
    return "Other";
}

metal::ProfCat classify_kernel(const char* fn) {
    if (!fn) return metal::ProfCat::Other;
    auto sw = [fn](const char* p) { return std::strncmp(fn, p, std::strlen(p)) == 0; };
    if (sw("poly_mm_") || sw("poly_gemm_") || sw("poly_moe_gu") || sw("poly_moe_down")) return metal::ProfCat::GemmPrefill;
    if (sw("poly_mul_") || sw("poly_mulr_") || sw("poly_mulr2_") || sw("poly_gemv") || sw("ink_gemv_set"))
        return metal::ProfCat::GemvDecode;
    if (sw("poly_quantize") || sw("poly_tohalf") || sw("poly_dq_") || sw("ink_norm_q8")) return metal::ProfCat::Quantize;
    if (sw("poly_flash_kv") || sw("ink_flash_kv") || sw("poly_store")) return metal::ProfCat::KvCopy;
    if (sw("poly_flash_") || sw("poly_attention") || sw("ink_flash_128") || sw("ink_attn_") ||
        sw("poly_dsa_attend") || sw("poly_dsv4_attend"))
        return metal::ProfCat::Attention;
    if (sw("poly_gdn_scan") || sw("poly_gdn_state") || sw("poly_kda_step")) return metal::ProfCat::GdnScan;
    if (sw("poly_gdn_norm") || sw("poly_gdn_gates") || sw("poly_gdn_out") || sw("poly_kda_conv"))
        return metal::ProfCat::GdnOther;
    if (sw("poly_conv") || sw("ink_conv") || sw("ink_moe_conv") || sw("ink_mix") || sw("ink_defer_add") ||
        sw("ink_situ"))
        return metal::ProfCat::ConvMix;
    if (sw("poly_norm") || sw("poly_elementwise") || sw("poly_rope") || sw("poly_route") || sw("poly_expert_rows") ||
        sw("poly_likeliest") || sw("poly_scaled") || sw("poly_hc_") || sw("poly_idx_") || sw("poly_select") ||
        sw("poly_dsv4_") || sw("poly_permute") || sw("poly_metal_bell_") || sw("poly_moe_combine") || sw("ink_elem") ||
        sw("ink_cat_norm") ||
        sw("ink_gate") || sw("ink_qkv") || sw("ink_clips") || sw("ink_ctrl_down") || sw("ink_control3_gate") ||
        sw("ink_moe_sum"))
        return metal::ProfCat::NormElem;
    if (sw("ds_") || sw("ds2_")) return metal::ProfCat::DraftDs;
    return metal::ProfCat::Other;
}

void prof_atexit();

thread_local metal::ProfHint t_prof_hint{};
thread_local bool t_prof_has_hint = false;
thread_local Error t_last = kSuccess;

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct Mtl4CommitCtx {
    std::shared_ptr<Completion> completion;
    uint64_t value = 0;
    std::vector<std::shared_ptr<ResourceHold>> holds;
    std::vector<std::shared_ptr<IcbHold>> icb_holds;
    std::vector<std::shared_ptr<Mtl4ArgsHold>> mtl4_holds;
    std::vector<std::pair<HostFn, void*>> host_fns;
    bool injected_failure = false;
    int prof_lvl = 0;
    ProfPipeMeta* prof_meta = nullptr;
    metal::ProfCat prof_cat = metal::ProfCat::Other;
    bool is_blit = false;
};

void finish_commit_cb(bool ok, const char* err_utf8, double gs, double ge,
                      const std::shared_ptr<Completion>& completion,
                      uint64_t value,
                      std::vector<std::shared_ptr<ResourceHold>>& holds,
                      std::vector<std::shared_ptr<IcbHold>>& icb_holds,
                      std::vector<std::shared_ptr<Mtl4ArgsHold>>& mtl4_holds,
                      std::vector<std::pair<HostFn, void*>>& host_fns,
                      bool injected_failure,
                      int prof_lvl,
                      ProfPipeMeta* prof_meta,
                      metal::ProfCat prof_cat,
                      bool is_blit) {
    if (!ok) {
        completion->failed.store(true, std::memory_order_release);
        rt().failed.store(true, std::memory_order_release);
    }
    uint64_t prev = completion->status_value.load(std::memory_order_relaxed);
    while (prev < value && !completion->status_value.compare_exchange_weak(
               prev, value, std::memory_order_release, std::memory_order_relaxed)) {}
    if (__builtin_expect(prof_lvl > 0, 0) && ok && ge > gs) {
        const uint64_t gns = static_cast<uint64_t>((ge - gs) * 1e9);
        Runtime& rr = rt();
        rr.prof.cb_gpu_ns.fetch_add(gns, std::memory_order_relaxed);
        if (prof_lvl >= 2) {
            if (is_blit) {
                rr.prof.blit_gpu_ns.fetch_add(gns, std::memory_order_relaxed);
            } else if (prof_meta) {
                prof_meta->gpu_ns.fetch_add(gns, std::memory_order_relaxed);
                rr.prof.cats[static_cast<size_t>(prof_cat)].gpu_ns.fetch_add(gns, std::memory_order_relaxed);
            }
        }
    }
    if (!host_fns.empty()) {
        if (ok) {
            const uint64_t th0 = __builtin_expect(prof_lvl > 0, 0) ? now_ns() : 0;
            for (auto& hf : host_fns) hf.first(hf.second);
            if (__builtin_expect(prof_lvl > 0, 0)) {
                rt().prof.launch_host_func_cb_ns.fetch_add(now_ns() - th0, std::memory_order_relaxed);
            }
        }
        completion->pending_host_funcs.fetch_sub(host_fns.size(), std::memory_order_release);
    }
    holds.clear();
    icb_holds.clear();
    mtl4_holds.clear();
    {
        std::lock_guard<std::mutex> lock(completion->mu);
        if (!ok) {
            std::fprintf(stderr, "strata metal: command buffer failed: %s\n",
                         injected_failure ? "injected test failure" : (err_utf8 ? err_utf8 : "unknown error"));
        }
        completion->completed = std::max(completion->completed, value);
    }
    completion->cv.notify_all();
}

void on_mtl4_commit_feedback(void* raw_ctx, const metal::mtl4_detail::Mtl4FeedbackInfo& info) {
    std::unique_ptr<Mtl4CommitCtx> ctx(static_cast<Mtl4CommitCtx*>(raw_ctx));
    const bool ok = !ctx->injected_failure && info.ok;
    finish_commit_cb(ok, info.error_utf8, info.gpu_start, info.gpu_end,
                     ctx->completion, ctx->value, ctx->holds, ctx->icb_holds, ctx->mtl4_holds,
                     ctx->host_fns, ctx->injected_failure, ctx->prof_lvl, ctx->prof_meta,
                     ctx->prof_cat, ctx->is_blit);
}

StreamImpl* make_stream() {
    auto sp = std::make_shared<StreamImpl>();
    StreamImpl* s = sp.get();
    s->id = rt().next_stream_id.fetch_add(1, std::memory_order_relaxed);
    s->q = rt().dev->newCommandQueue();
    s->fence = rt().dev->newFence();
    s->tl = rt().dev->newSharedEvent();
    s->tl->setSignaledValue(0);
    s->completion->timeline = s->tl;
    s->enc_slots.resize(1024);
    s->hs.wave_writes.reserve(kMaxWaveIntervals);
    s->hs.wave_reads.reserve(kMaxWaveIntervals);
    std::lock_guard<std::recursive_mutex> lock(rt().streams_mu);
    rt().streams.emplace(s->id, std::move(sp));
    return s;
}

const Alloc* find(const void* p, size_t* off) {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    return find_unlocked(r, p, off);
}

void dispose_alloc(std::map<uint64_t, Alloc>::iterator it) {
    auto& r = rt();
    auto a = it->second;
    r.by_cpu.erase(reinterpret_cast<uintptr_t>(a.cpu));
    r.indirect.erase(a.gpu);
    metal::mtl4_detail::poly_rs_remove_buf(a.buf, true);
    r.by_gpu.erase(it);
    r.live_alloc_bytes = r.live_alloc_bytes >= a.bytes ? (r.live_alloc_bytes - a.bytes) : 0;
    if (!a.purged) a.buf->setPurgeableState(MTL::PurgeableStateEmpty);
    a.buf->release();
}

MTL::CommandBuffer* open_cb_m3(StreamImpl* s) {
    if (!s->cb) {
        s->cb = s->q->commandBuffer();
        s->cb->retain();
        ++rt().stats.command_buffers;
    }
    return s->cb;
}

bool open_cb_mtl4(StreamImpl* s) {
    if (!metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) {
        if (!metal::mtl4_detail::mtl4_stream_begin_cb(s->mtl4_stream)) return false;
        ++rt().stats.command_buffers;
    }
    return true;
}

void end_encoder_m3(StreamImpl* s) {
    if (s->enc) {
        s->enc->updateFence(s->fence);
        s->fence_written = true;
        s->enc->endEncoding();
        s->enc = nullptr;
        ++s->enc_epoch;
        if (s->enc_epoch == 0) {
            std::fill(s->enc_slots.begin(), s->enc_slots.end(), StreamImpl::EncSlot{});
            s->enc_epoch = 1;
        }
        s->enc_slot_count = 0;
        s->hs.clear_wave();
    }
}

void enc_ensure_capacity(StreamImpl* s) {
    if (s->enc_slots.empty()) s->enc_slots.resize(1024);
    if ((s->enc_slot_count + 1) * 2 >= s->enc_slots.size()) {
        std::vector<StreamImpl::EncSlot> next(s->enc_slots.size() * 2);
        const size_t mask = next.size() - 1;
        for (const auto& sl : s->enc_slots) {
            if (sl.epoch == s->enc_epoch) {
                size_t idx = ((sl.key >> 4) * 0x9e3779b97f4a7c15ULL) & mask;
                while (next[idx].epoch == s->enc_epoch) idx = (idx + 1) & mask;
                next[idx] = sl;
            }
        }
        s->enc_slots = std::move(next);
    }
}

constexpr unsigned kSpinSkipMax = 4;

Error wait_value(const std::shared_ptr<Completion>& state, uint64_t v, bool handler = false) {
    Runtime& r = rt();
    ++r.stats.host_syncs;
    const bool prof = __builtin_expect(r.prof.level > 0, 0);
    if (prof) r.prof.wait_value_calls.fetch_add(1, std::memory_order_relaxed);
    if (!state || !v) {
        if (state && handler && state->pending_host_funcs.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lock(state->mu);
            while (state->pending_host_funcs.load(std::memory_order_acquire) > 0 && !r.failed.load())
                state->cv.wait_for(lock, std::chrono::milliseconds(10));
        }
        return r.failed.load() ? fail(kErrorLaunchFailure) : kSuccess;
    }
    if (state->timeline && !handler && state->pending_host_funcs.load(std::memory_order_acquire) == 0) {
        static thread_local unsigned skip = 0, backoff = 1, misses = 0;
        bool done = state->timeline->signaledValue() >= v;
        if (done) {
            misses = 0;
            backoff = 1;
            skip = 0;
        } else if (skip > 0) {
            --skip;
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            while (state->timeline->signaledValue() < v && !r.failed.load() &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2)) {
#if defined(__aarch64__)
                __asm__ __volatile__("yield");
#endif
            }
            if (prof) {
                const uint64_t dns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                r.prof.wait_value_spin_ns.fetch_add(dns, std::memory_order_relaxed);
            }
            done = state->timeline->signaledValue() >= v;
            if (done) {
                misses = 0;
                backoff = 1;
                skip = 0;
            } else if (++misses >= 2) {
                skip = backoff;
                backoff = std::min(backoff * 2, kSpinSkipMax);
            }
        }
        if (done && state->pending_host_funcs.load(std::memory_order_acquire) == 0) {
            if (state->status_value.load(std::memory_order_acquire) >= v) {
                return state->failed.load(std::memory_order_acquire) || r.failed.load(std::memory_order_acquire)
                           ? fail(kErrorLaunchFailure) : kSuccess;
            }
            const auto t0 = std::chrono::steady_clock::now();
            bool status_ready = false;
            for (;;) {
                if (state->status_value.load(std::memory_order_acquire) >= v) {
                    status_ready = true;
                    break;
                }
                if (r.failed.load(std::memory_order_acquire) ||
                    std::chrono::steady_clock::now() - t0 >= std::chrono::microseconds(50)) {
                    break;
                }
#if defined(__aarch64__)
                __asm__ __volatile__("yield");
#endif
            }
            if (prof) {
                const uint64_t dns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                r.prof.wait_value_spin_ns.fetch_add(dns, std::memory_order_relaxed);
            }
            if (status_ready) {
                return state->failed.load(std::memory_order_acquire) || r.failed.load(std::memory_order_acquire)
                           ? fail(kErrorLaunchFailure) : kSuccess;
            }
        }
    }
    const uint64_t ts0 = prof ? now_ns() : 0;
    std::unique_lock<std::mutex> lock(state->mu);
    while ((state->completed < v || state->pending_host_funcs.load(std::memory_order_acquire) > 0) &&
           !r.failed.load(std::memory_order_acquire))
        state->cv.wait_for(lock, std::chrono::milliseconds(10));
    if (prof) r.prof.wait_value_sleep_ns.fetch_add(now_ns() - ts0, std::memory_order_relaxed);
    return state->failed.load(std::memory_order_acquire) || r.failed.load(std::memory_order_acquire)
               ? fail(kErrorLaunchFailure) : kSuccess;
}

void check_purged(const Alloc* a, const char* what) {
    if (a && a->purged) {
        std::fprintf(stderr, "strata metal runtime: a %s touches a device allocation of %.1f MB that was given back "
                             "(STRATA_METAL_KEEP_HOST_WEIGHTS=1 keeps it)\n", what, a->bytes / 1e6);
        void* fr[48];
        backtrace_symbols_fd(fr, backtrace(fr, 48), 2);
        std::abort();
    }
}

Error encode_copy(StreamImpl* s, void* dst, const void* src, size_t n, bool* did_blit = nullptr) {
    if (did_blit) *did_blit = false;
    size_t od = 0, os = 0;
    const Alloc* ad = find(dst, &od);
    const Alloc* as = find(src, &os);
    check_purged(ad, "copy");
    check_purged(as, "copy");
    Runtime& r = rt();
    if (ad && as) {
        const int prof_lvl = r.prof.level;
        if (__builtin_expect(prof_lvl >= 2, 0)) {
            if (s->pending > 0 || s->cb_prof_is_blit) flush(s, FlushReason::Prof2);
            s->cb_prof_is_blit = true;
        }
        s->resources.push_back(hold_resources({dst, src}));
        if (ensure_mtl4_stream(s)) {
            if (n > 0) {
                if (!open_cb_mtl4(s)) return fail(kErrorLaunchFailure);
                if (!metal::mtl4_detail::mtl4_stream_encode_copy(s->mtl4_stream, as->buf, os, ad->buf, od, n))
                    return fail(kErrorLaunchFailure);
                s->hs.clear_wave();
                s->enc_dispatches = 0;
            }
        } else if (n > 0) {
            end_encoder_m3(s);
            MTL::BlitCommandEncoder* b = open_cb_m3(s)->blitCommandEncoder();
            if (s->fence_written) b->waitForFence(s->fence);
            b->copyFromBuffer(as->buf, os, ad->buf, od, n);
            b->updateFence(s->fence);
            s->fence_written = true;
            b->endEncoding();
        }
        ++r.stats.blits;
        if (did_blit) *did_blit = (n > 0);
        if (__builtin_expect(prof_lvl >= 2, 0)) {
            ++s->pending;
            flush(s, FlushReason::Prof2);
        }
        return kSuccess;
    }
    const bool stream_idle = !stream_has_open_cb(s) &&
                             (!s->completion->timeline || s->completion->timeline->signaledValue() >= s->submitted) &&
                             s->completion->status_value.load(std::memory_order_acquire) >= s->submitted &&
                             s->completion->pending_host_funcs.load(std::memory_order_acquire) == 0 &&
                             !s->completion->failed.load(std::memory_order_acquire) &&
                             !r.failed.load(std::memory_order_acquire);
    if (!stream_idle) {
        if (__builtin_expect(r.prof.level > 0, 0)) {
            r.prof.memcpy_h2d_d2h_sync_stalls.fetch_add(1, std::memory_order_relaxed);
        }
        flush(s, FlushReason::Sync);
        if (auto e = wait_value(s->completion, s->submitted); e != kSuccess) return e;
        if (s->mtl4_stream) metal::mtl4_detail::mtl4_stream_on_drained(s->mtl4_stream, false);
    }
    uint8_t* d = ad ? ad->cpu + od : static_cast<uint8_t*>(dst);
    const uint8_t* sp = as ? as->cpu + os : static_cast<const uint8_t*>(src);
    if (n) std::memcpy(d, sp, n);
    return kSuccess;
}

Error encode_fill(StreamImpl* s, void* p, int value, size_t n) {
    size_t off = 0;
    const Alloc* a = find(p, &off);
    if (!a) return fail(kErrorInvalidValue);
    check_purged(a, "fill");
    Runtime& r = rt();
    const int prof_lvl = r.prof.level;
    if (__builtin_expect(prof_lvl >= 2, 0)) {
        if (s->pending > 0 || s->cb_prof_is_blit) flush(s, FlushReason::Prof2);
        s->cb_prof_is_blit = true;
    }
    s->resources.push_back(hold_resources({p}));
    if (ensure_mtl4_stream(s)) {
        if (n > 0) {
            if (!open_cb_mtl4(s)) return fail(kErrorLaunchFailure);
            if (!metal::mtl4_detail::mtl4_stream_encode_fill(
                    s->mtl4_stream, a->buf, off, n, static_cast<uint8_t>(value)))
                return fail(kErrorLaunchFailure);
            s->hs.clear_wave();
            s->enc_dispatches = 0;
        }
    } else if (n > 0) {
        end_encoder_m3(s);
        MTL::BlitCommandEncoder* b = open_cb_m3(s)->blitCommandEncoder();
        if (s->fence_written) b->waitForFence(s->fence);
        b->fillBuffer(a->buf, NS::Range::Make(off, n), static_cast<uint8_t>(value));
        b->updateFence(s->fence);
        s->fence_written = true;
        b->endEncoding();
    }
    ++r.stats.blits;
    if (__builtin_expect(prof_lvl >= 2, 0)) {
        ++s->pending;
        flush(s, FlushReason::Prof2);
    }
    return kSuccess;
}

Error encode_dispatch(StreamImpl* s, const Op& o, bool skip_direct_use_hold = false) {
    Runtime& r = rt();
    const int prof_lvl = r.prof.level;
    if (__builtin_expect(prof_lvl >= 2, 0)) {
        if (s->pending > 0 || s->cb_prof_is_blit) flush(s, FlushReason::Prof2);
        s->cb_prof_meta = o.prof_meta;
        s->cb_prof_cat = o.prof_cat;
    }
    auto resolve_op_indirect = [&](const void* tbl, uint64_t tkey) -> std::shared_ptr<ResourceHold> {
        if (!tbl) return {};
        if (!tkey) {
            std::lock_guard<std::mutex> lock(r.mu);
            size_t offset = 0;
            const auto* table = find_unlocked(r, tbl, &offset);
            if (table) tkey = table->gpu;
        }
        auto hold = resolve_indirect_hold(tkey);
        if (!hold) s->fallback_residency = true;
        return hold;
    };
    auto indirect_hold = resolve_op_indirect(o.indirect_table, o.indirect_table_key);
    auto indirect_hold2 = resolve_op_indirect(o.indirect_table2, o.indirect_table2_key);
    if (!o.complete_resources) s->fallback_residency = true;

    bool skipped_parallel = false;
    const bool want_barrier = step_wave_hazards(
        s->hs, s->enc_dispatches, o, indirect_hold, &skipped_parallel, indirect_hold2);
    if (ensure_mtl4_stream(s)) {
        if (o.resources && !skip_direct_use_hold &&
            (s->resources.empty() || s->resources.back() != o.resources)) {
            s->resources.push_back(o.resources);
        }
        if (indirect_hold && (s->resources.empty() || s->resources.back() != indirect_hold)) {
            s->resources.push_back(indirect_hold);
        }
        if (indirect_hold2 && (s->resources.empty() || s->resources.back() != indirect_hold2)) {
            s->resources.push_back(indirect_hold2);
        }
        if (o.is_indirect_dispatch && !o.ind_dispatch_buf) return fail(kErrorInvalidValue);
        const void* ab_ptr = o.big_args.empty() ? o.args : o.big_args.data();
        const size_t ab_sz = o.big_args.empty() ? o.arg_bytes : o.big_args.size();
        const uint64_t ind_gpu = o.is_indirect_dispatch
                                     ? (o.ind_dispatch_buf->gpuAddress() + o.ind_dispatch_offset)
                                     : 0ULL;
        const uint64_t tb0 = (__builtin_expect(prof_lvl > 0, 0) && want_barrier) ? now_ns() : 0;
        if (!open_cb_mtl4(s)) return fail(kErrorLaunchFailure);
        if (!metal::mtl4_detail::mtl4_stream_encode_dispatch(
                s->mtl4_stream, o.pipe, ab_ptr, ab_sz,
                o.groups.x, o.groups.y, o.groups.z,
                o.threads.x, o.threads.y, o.threads.z,
                o.tg_bytes, ind_gpu, want_barrier)) {
            return fail(kErrorLaunchFailure);
        }
        if (__builtin_expect(prof_lvl > 0, 0)) {
            if (want_barrier) {
                r.prof.barrier_encode_ns.fetch_add(now_ns() - tb0, std::memory_order_relaxed);
                r.prof.barriers.fetch_add(1, std::memory_order_relaxed);
                r.prof.cats[static_cast<size_t>(o.prof_cat)].barriers.fetch_add(1, std::memory_order_relaxed);
                if (o.prof_meta) o.prof_meta->barriers.fetch_add(1, std::memory_order_relaxed);
            } else if (skipped_parallel) {
                r.prof.parallel_skipped_barriers.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (o.is_indirect_dispatch) {
            r.stats.indirect_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
        ++s->enc_dispatches;
    } else {
        MTL::ComputeCommandEncoder* e = encoder(s);
        if (o.resources) {
            if (!skip_direct_use_hold && (s->resources.empty() || s->resources.back() != o.resources)) {
                s->resources.push_back(o.resources);
            }
            for (const auto& item : o.resources->items) use_buf(s, e, item.key, item.buf);
        }
        use_hold(s, e, indirect_hold);
        use_hold(s, e, indirect_hold2);
        e->setComputePipelineState(o.pipe);
        if (want_barrier) {
            if (__builtin_expect(prof_lvl > 0, 0)) {
                const uint64_t tb0 = now_ns();
                e->memoryBarrier(MTL::BarrierScopeBuffers);
                r.prof.barrier_encode_ns.fetch_add(now_ns() - tb0, std::memory_order_relaxed);
                r.prof.barriers.fetch_add(1, std::memory_order_relaxed);
                r.prof.cats[static_cast<size_t>(o.prof_cat)].barriers.fetch_add(1, std::memory_order_relaxed);
                if (o.prof_meta) o.prof_meta->barriers.fetch_add(1, std::memory_order_relaxed);
            } else {
                e->memoryBarrier(MTL::BarrierScopeBuffers);
            }
        } else if (__builtin_expect(prof_lvl > 0, 0) && skipped_parallel) {
            r.prof.parallel_skipped_barriers.fetch_add(1, std::memory_order_relaxed);
        }
        ++s->enc_dispatches;
        if (o.big_args.empty()) e->setBytes(o.args, o.arg_bytes, 0);
        else e->setBytes(o.big_args.data(), o.big_args.size(), 0);
        if (o.tg_bytes) e->setThreadgroupMemoryLength(o.tg_bytes, 0);
        if (o.is_indirect_dispatch) {
            if (!o.ind_dispatch_buf) return fail(kErrorInvalidValue);
            e->dispatchThreadgroups(o.ind_dispatch_buf, o.ind_dispatch_offset,
                                    MTL::Size(o.threads.x, o.threads.y, o.threads.z));
            r.stats.indirect_dispatches.fetch_add(1, std::memory_order_relaxed);
        } else {
            e->dispatchThreadgroups(MTL::Size(o.groups.x, o.groups.y, o.groups.z),
                                    MTL::Size(o.threads.x, o.threads.y, o.threads.z));
        }
    }
    ++r.stats.dispatches;
    if (__builtin_expect(prof_lvl > 0, 0)) {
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
    if (__builtin_expect(prof_lvl >= 2, 0)) {
        ++s->pending;
        flush(s, FlushReason::Prof2);
    } else if (++s->pending >= kFlushEvery) {
        flush(s, FlushReason::Auto);
    }
    return kSuccess;
}

Error record_event(const std::shared_ptr<EventState>& e, StreamImpl* s) {
    std::lock_guard<std::mutex> lock(e->mu);
    e->completion = s->completion;
    if (stream_has_open_cb(s)) {
        e->value = s->submitted + 1;
        e->owner_id = s->id;
    } else {
        e->value = s->submitted;
        e->owner_id = 0;
    }
    return kSuccess;
}

Error encode_wait_timeline(StreamImpl* s, MTL::SharedEvent* ev, uint64_t val) {
    if (!ev) return kSuccess;
    if (!s->cb && s->mtl4_stream) {
        if (metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) {
            flush(s, FlushReason::Other);
        }
        metal::mtl4_detail::mtl4_stream_wait_event(s->mtl4_stream, ev, val);
        // Empty marker CB advances s->submitted/s->tl strictly after waitForEvent: completes.
        if (!open_cb_mtl4(s)) return fail(kErrorLaunchFailure);
        flush(s, FlushReason::Other);
        return kSuccess;
    }
    end_encoder_m3(s);
    open_cb_m3(s)->encodeWait(ev, val);
    return kSuccess;
}

Error wait_event(StreamImpl* s, const std::shared_ptr<EventState>& e,
                 std::unique_lock<std::recursive_mutex>* stream_lock = nullptr) {
    if (!e) return kSuccess;
    for (;;) {
        uint64_t val = 0, owner_id = 0;
        std::shared_ptr<Completion> comp;
        {
            std::lock_guard<std::mutex> lock(e->mu);
            val = e->value;
            owner_id = e->owner_id;
            comp = e->completion;
        }
        if (val == 0 || owner_id == s->id) return kSuccess;
        if (comp && comp->timeline && comp->timeline->signaledValue() >= val) return kSuccess;
        if (!owner_id || !stream_lock) {
            if (!comp || !comp->timeline) return kSuccess;
            return encode_wait_timeline(s, comp->timeline, val);
        }
        stream_lock->unlock();
        const bool progress = flush_event_owner(e, s);
        stream_lock->lock();
        if (s->destroyed) return kSuccess;
        if (!progress) {
            std::shared_ptr<Completion> cur_comp;
            bool same = false;
            {
                std::lock_guard<std::mutex> lock(e->mu);
                same = (e->owner_id == owner_id && e->value == val);
                cur_comp = e->completion;
            }
            if (same) {
                if (!cur_comp || !cur_comp->timeline) return kSuccess;
                return encode_wait_timeline(s, cur_comp->timeline, val);
            }
        }
    }
}

void alloc_log(const char* what, size_t n) {
    static const bool on = strata::poly::env::env_nonempty_str("STRATA_METAL_ALLOC_LOG") != nullptr;
    static std::atomic<uint64_t> tot{0};
    const uint64_t t = tot += n;
    if (on && n >= (16u << 20))
        std::fprintf(stderr, "strata metal runtime: %s %.1f MB (total %.2f GB)\n", what, n / 1e6, t / 1e9);
}

Error new_alloc(void** p, size_t bytes, bool host) {
    Runtime& r = rt();
#if defined(STRATA_METAL_TESTING)
    int left = r.fail_allocation.load();
    if (left >= 0 && r.fail_allocation.fetch_sub(1) == 0) { *p = nullptr; return fail(kErrorMemoryAllocation); }
#endif
    const size_t n = bytes ? bytes : 1;
    MTL::Buffer* b = r.dev->newBuffer(
        n, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
    if (!b) return fail(kErrorMemoryAllocation);
    Alloc a{b, b->gpuAddress(), static_cast<uint8_t*>(b->contents()), n, host, 0, false, false};
    alloc_log(host ? "host alloc" : "device alloc", n);
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.by_gpu[a.gpu] = a;
        r.by_cpu[reinterpret_cast<uintptr_t>(a.cpu)] = a.gpu;
        r.live_alloc_bytes += a.bytes;
        if (r.live_alloc_bytes > r.peak_alloc_bytes) r.peak_alloc_bytes = r.live_alloc_bytes;
        metal::mtl4_detail::poly_rs_add_buf(b, true);
    }
    *p = host ? static_cast<void*>(a.cpu) : reinterpret_cast<void*>(static_cast<uintptr_t>(a.gpu));
    return kSuccess;
}

Error free_alloc(void* p) {
    if (!p) return kSuccess;
    Runtime& r = rt();
    size_t off = 0;
    const Alloc* a = find(p, &off);
    if (!a || off != 0) return fail(kErrorInvalidValue);
    if (auto e = synchronize_all(true); e != kSuccess) return e;
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.by_gpu.find(a->gpu);
    it->second.retired = true;
    if (!it->second.holds) dispose_alloc(it);
    return kSuccess;
}

void prof_atexit() {
    Runtime& r = rt();
    if (!r.failed.load()) {
        synchronize_all(true);
    }
    metal::prof_report(stderr);
}

void write_json_escaped(FILE* f, const std::string& s) {
    std::fputc('"', f);
    for (char c : s) {
        if (c == '"' || c == '\\') std::fputc('\\', f);
        std::fputc(c, f);
    }
    std::fputc('"', f);
}

}  // namespace

// ---- Shared helpers declared in runtime_poly_internal.hpp ----

Runtime& rt() {
    static Runtime* r = [] {
        auto* x = new Runtime;
        x->dev = MTL::CreateSystemDefaultDevice();
        metal::mtl4_detail::poly_rs_init(x->dev);
        x->prof.level = parse_prof_level();
        x->prof.json_path = strata::poly::env::env_str("STRATA_METAL_PROF_JSON");
        x->prof.pipe_metas.emplace_back();
        x->prof.pipe_metas.back().name = "unknown";
        x->prof.pipe_metas.back().cat = metal::ProfCat::Other;
        if (x->prof.level > 0) std::atexit(prof_atexit);
        return x;
    }();
    return *r;
}

StreamImpl* S(Stream s) {
    if (s) return s;
    Runtime& r = rt();
    std::lock_guard<std::recursive_mutex> lk(r.streams_mu);
    if (!r.legacy) r.legacy = make_stream();
    return r.legacy;
}

Error fail(Error e) {
    if (e != kSuccess && e != kNotReady) t_last = e;
    return e;
}

bool icb_enabled() {
    static const bool on =
        strata::poly::env::env_flag_default("STRATA_METAL_ICB", true, strata::poly::env::BoolParse::NonZeroFirst);
    return on;
}

bool ensure_mtl4_stream(StreamImpl* s) {
    Runtime& r = rt();
    if (!r.mtl4_enabled.load(std::memory_order_acquire)) return false;
    if (s->mtl4_stream) return true;
    if (s->mtl4_failed || s->cb != nullptr) return false;
    r.mtl4_create_inflight.fetch_add(1, std::memory_order_acq_rel);
    if (!r.mtl4_enabled.load(std::memory_order_acquire)) {
        r.mtl4_create_inflight.fetch_sub(1, std::memory_order_release);
        return false;
    }
    s->mtl4_stream = metal::mtl4_detail::mtl4_stream_create(r.dev);
    const bool ok = (s->mtl4_stream != nullptr);
    if (!ok) {
        s->mtl4_failed = true;
        std::fprintf(stderr, "strata-poly metal: failed to create MTL4 stream; falling back to Metal 3\n");
    }
    r.mtl4_create_inflight.fetch_sub(1, std::memory_order_release);
    return ok;
}

bool stream_has_open_cb(const StreamImpl* s) noexcept {
    if (!s) return false;
    return (s->mtl4_stream && metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) ||
           (s->cb != nullptr);
}

const Alloc* find_unlocked(Runtime& r, const void* p, size_t* off) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    auto it = r.by_gpu.upper_bound(a);
    if (it != r.by_gpu.begin()) {
        --it;
        if (a < it->first + it->second.bytes) { *off = a - it->first; return &it->second; }
    }
    auto ic = r.by_cpu.upper_bound(reinterpret_cast<uintptr_t>(p));
    if (ic != r.by_cpu.begin()) {
        --ic;
        const Alloc& al = r.by_gpu[ic->second];
        if (reinterpret_cast<uintptr_t>(p) < ic->first + al.bytes) {
            *off = reinterpret_cast<uintptr_t>(p) - ic->first;
            return &al;
        }
    }
    return nullptr;
}

void release_resources(const std::vector<HeldBuf>& items) {
    if (items.empty()) return;
    auto& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    for (const auto& item : items) {
        auto it = r.by_gpu.find(item.key);
        if (it != r.by_gpu.end() && --it->second.holds == 0 && it->second.retired)
            dispose_alloc(it);
    }
}

std::shared_ptr<ResourceHold> hold_resources(const std::vector<const void*>& pointers, bool all) {
    auto h = std::make_shared<ResourceHold>();
    auto& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    if (all) {
        h->items.reserve(r.by_gpu.size());
        for (auto& [key, a] : r.by_gpu) {
            if (!a.retired && !a.purged) {
                ++a.holds;
                h->items.push_back({key, a.buf, a.bytes});
            }
        }
        return h;
    }
    std::vector<uint64_t> keys;
    keys.reserve(pointers.size());
    for (auto p : pointers) if (p) {
        size_t offset = 0;
        const auto* a = find_unlocked(r, p, &offset);
        if (!a || a->purged) return {};
        if (std::find(keys.begin(), keys.end(), a->gpu) == keys.end())
            keys.push_back(a->gpu);
    }
    h->items.reserve(keys.size());
    for (auto key : keys) {
        auto& a = r.by_gpu.at(key);
        ++a.holds;
        h->items.push_back({key, a.buf, a.bytes});
    }
    return h;
}

std::shared_ptr<ResourceHold> resolve_indirect_hold(uint64_t table_key) {
    if (!table_key) return {};
    Runtime& r = rt();
    std::vector<const void*> targets;
    {
        std::lock_guard<std::mutex> lock(r.mu);
        auto it = r.indirect.find(table_key);
        if (it == r.indirect.end()) return {};
        targets = it->second;
    }
    return hold_resources(targets);
}

bool step_wave_hazards(WaveHazardState& hs,
                       int enc_dispatches,
                       const Op& o,
                       const std::shared_ptr<ResourceHold>& indirect_hold,
                       bool* skipped_by_parallel,
                       const std::shared_ptr<ResourceHold>& indirect_hold2) {
    if (skipped_by_parallel) *skipped_by_parallel = false;
    bool want_barrier = false;
    const OpAccess* acc = o.access_data();
    const size_t n_acc = o.access_size();
    const bool known_indirect = (!o.indirect_table || (o.indirect_readonly && indirect_hold != nullptr)) &&
                                (!o.indirect_table2 || (o.indirect_readonly && indirect_hold2 != nullptr));
    const bool op_known = o.complete_resources && known_indirect;

    if (enc_dispatches > 0) {
        if (hs.wave_unknown || !op_known) {
            want_barrier = true;
        } else {
            for (size_t i = 0; i < n_acc && !want_barrier; ++i) {
                const auto& a = acc[i];
                for (const auto& w : hs.wave_writes) {
                    if (intervals_overlap(w, a.key, a.lo, a.hi)) { want_barrier = true; break; }
                }
                if (!want_barrier && a.mode != metal::Access::R) {
                    for (const auto& rd : hs.wave_reads) {
                        if (intervals_overlap(rd, a.key, a.lo, a.hi)) { want_barrier = true; break; }
                    }
                    if (!want_barrier && !hs.wave_indirect.empty()) {
                        for (const auto& ind : hs.wave_indirect) {
                            if (!ind.second) continue;
                            for (const auto& item : ind.second->items) {
                                if (item.key == a.key) { want_barrier = true; break; }
                            }
                            if (want_barrier) break;
                        }
                    }
                }
            }
            if (!want_barrier && indirect_hold) {
                for (const auto& item : indirect_hold->items) {
                    for (const auto& w : hs.wave_writes) {
                        if (intervals_overlap(w, item.key, 0, item.bytes)) { want_barrier = true; break; }
                    }
                    if (want_barrier) break;
                }
            }
            if (!want_barrier && indirect_hold2) {
                for (const auto& item : indirect_hold2->items) {
                    for (const auto& w : hs.wave_writes) {
                        if (intervals_overlap(w, item.key, 0, item.bytes)) { want_barrier = true; break; }
                    }
                    if (want_barrier) break;
                }
            }
            if (!want_barrier && hs.parallel_depth == 0) {
                size_t add_w = 0, add_r = 0;
                for (size_t i = 0; i < n_acc; ++i) {
                    if (acc[i].mode == metal::Access::R) ++add_r;
                    else ++add_w;
                }
                if (hs.wave_writes.size() + add_w > kMaxWaveIntervals ||
                    hs.wave_reads.size() + add_r > kMaxWaveIntervals) {
                    want_barrier = true;
                }
            }
        }
    }
    if (want_barrier) {
        hs.clear_wave();
    } else if (skipped_by_parallel && hs.parallel_depth > 0) {
        if (hs.par_unknown) {
            *skipped_by_parallel = true;
        } else {
            for (size_t i = 0; i < n_acc && !*skipped_by_parallel; ++i) {
                const auto& a = acc[i];
                for (const auto& w : hs.par_writes) {
                    if (intervals_overlap(w, a.key, a.lo, a.hi)) { *skipped_by_parallel = true; break; }
                }
                if (!*skipped_by_parallel && a.mode != metal::Access::R) {
                    for (const auto& rd : hs.par_reads) {
                        if (intervals_overlap(rd, a.key, a.lo, a.hi)) { *skipped_by_parallel = true; break; }
                    }
                }
            }
        }
    }
    auto& dst_writes = hs.parallel_depth > 0 ? hs.par_writes : hs.wave_writes;
    auto& dst_reads = hs.parallel_depth > 0 ? hs.par_reads : hs.wave_reads;
    auto& dst_indirect = hs.parallel_depth > 0 ? hs.par_indirect : hs.wave_indirect;
    bool& dst_unknown = hs.parallel_depth > 0 ? hs.par_unknown : hs.wave_unknown;
    if (!op_known) {
        dst_unknown = true;
    } else {
        for (size_t i = 0; i < n_acc; ++i) {
            const auto& a = acc[i];
            if (a.mode == metal::Access::R) {
                if (dst_reads.size() < kMaxWaveIntervals) dst_reads.push_back({a.key, a.lo, a.hi});
                else dst_unknown = true;
            } else {
                if (dst_writes.size() < kMaxWaveIntervals) dst_writes.push_back({a.key, a.lo, a.hi});
                else dst_unknown = true;
            }
        }
        auto record_indirect = [&](uint64_t tkey, const std::shared_ptr<ResourceHold>& hold) {
            if (!hold || !tkey) return;
            bool found = false;
            for (const auto& ind : dst_indirect) {
                if (ind.first == tkey) { found = true; break; }
            }
            if (!found) {
                if (dst_indirect.size() < kMaxWaveIndirect)
                    dst_indirect.emplace_back(tkey, hold);
                else
                    dst_unknown = true;
            }
        };
        record_indirect(o.indirect_table_key, indirect_hold);
        record_indirect(o.indirect_table2_key, indirect_hold2);
    }
    return want_barrier;
}

void use_buf(StreamImpl* s, MTL::ComputeCommandEncoder* e, uint64_t key, MTL::Buffer* buf) {
    if (!buf) return;
    enc_ensure_capacity(s);
    const size_t mask = s->enc_slots.size() - 1;
    size_t idx = ((key >> 4) * 0x9e3779b97f4a7c15ULL) & mask;
    while (s->enc_slots[idx].epoch == s->enc_epoch) {
        if (s->enc_slots[idx].key == key) return;
        idx = (idx + 1) & mask;
    }
    s->enc_slots[idx] = {key, s->enc_epoch};
    ++s->enc_slot_count;
    e->useResource(buf, MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
}

MTL::ComputeCommandEncoder* encoder(StreamImpl* s) {
    if (!s->enc) {
        s->enc = open_cb_m3(s)->computeCommandEncoder(MTL::DispatchTypeConcurrent);
        s->enc_dispatches = 0;
        if (s->fence_written) s->enc->waitForFence(s->fence);
    }
    return s->enc;
}

void use_hold(StreamImpl* s, MTL::ComputeCommandEncoder* e, const std::shared_ptr<ResourceHold>& h) {
    if (!h) return;
    if (s->resources.empty() || s->resources.back() != h) s->resources.push_back(h);
    for (const auto& item : h->items) use_buf(s, e, item.key, item.buf);
}

void flush(StreamImpl* s, FlushReason reason) {
    const bool use_m4 = s->mtl4_stream && metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream);
    if (!use_m4 && !s->cb) return;
    Runtime& r = rt();
    const int prof_lvl = r.prof.level;
    const uint64_t t_flush0 = __builtin_expect(prof_lvl > 0, 0) ? now_ns() : 0;
    if (__builtin_expect(prof_lvl > 0, 0)) {
        switch (reason) {
            case FlushReason::Auto: r.prof.cb_auto_flushes.fetch_add(1, std::memory_order_relaxed); break;
            case FlushReason::RecordEvent: r.prof.cb_record_event_flushes.fetch_add(1, std::memory_order_relaxed); break;
            case FlushReason::Sync: r.prof.cb_sync_flushes.fetch_add(1, std::memory_order_relaxed); break;
            case FlushReason::Submit: r.prof.cb_submit_flushes.fetch_add(1, std::memory_order_relaxed); break;
            case FlushReason::Prof2: r.prof.cb_prof_flushes.fetch_add(1, std::memory_order_relaxed); break;
            case FlushReason::Other: break;
        }
    }
    ProfPipeMeta* prof_meta = s->cb_prof_meta;
    const metal::ProfCat prof_cat = s->cb_prof_cat;
    const bool is_blit = s->cb_prof_is_blit;
    s->cb_prof_meta = nullptr;
    s->cb_prof_cat = metal::ProfCat::Other;
    s->cb_prof_is_blit = false;

    auto holds = std::move(s->resources);
    auto icb_holds = std::move(s->icb_resources);
    auto mtl4_holds = std::move(s->mtl4_holds);
    auto host_fns = std::move(s->host_funcs);
    if (!r.scoped.load() || s->fallback_residency) {
        holds.push_back(hold_resources({}, true));
        if (!use_m4) metal::mtl4_detail::poly_rs_use_on_m3_cb(s->cb);
    }
#if defined(STRATA_METAL_TESTING)
    {
        std::unordered_set<uint64_t> seen;
        size_t bytes = 0;
        for (const auto& h : holds) if (h) {
            for (const auto& item : h->items)
                if (seen.insert(item.key).second) bytes += item.bytes;
        }
        r.residency_bytes.store(bytes);
    }
#endif
    s->fallback_residency = false;
    const auto value = ++s->submitted;
    const auto completion = s->completion;
    bool injected_failure = false;
#if defined(STRATA_METAL_TESTING)
    injected_failure = r.fail_next.exchange(false);
#endif

    if (use_m4) {
        metal::mtl4_detail::mtl4_stream_end_encoder(s->mtl4_stream);
        s->hs.clear_wave();
        s->enc_dispatches = 0;
        auto* ctx = new Mtl4CommitCtx{
            completion, value, std::move(holds), std::move(icb_holds), std::move(mtl4_holds),
            std::move(host_fns), injected_failure, prof_lvl, prof_meta, prof_cat, is_blit
        };
        if (!metal::mtl4_detail::mtl4_stream_commit(
                s->mtl4_stream, s->tl, value, &on_mtl4_commit_feedback, ctx)) {
            on_mtl4_commit_feedback(ctx, {false, "mtl4_stream_commit failed", 0.0, 0.0});
        }
        s->pending = 0;
        if (__builtin_expect(prof_lvl > 0, 0)) {
            r.prof.cb_commit_ns.fetch_add(now_ns() - t_flush0, std::memory_order_relaxed);
        }
        return;
    }

    end_encoder_m3(s);
    s->cb->encodeSignalEvent(s->tl, value);
    s->cb->addCompletedHandler([completion, value, holds, icb_holds, mtl4_holds, host_fns,
                                injected_failure, prof_lvl, prof_meta, prof_cat, is_blit]
                               (MTL::CommandBuffer* cb) mutable {
        const bool ok = !injected_failure && cb->status() != MTL::CommandBufferStatusError;
        const char* err_utf8 = (!injected_failure && cb->error())
                                   ? cb->error()->localizedDescription()->utf8String()
                                   : nullptr;
        finish_commit_cb(ok, err_utf8, cb->GPUStartTime(), cb->GPUEndTime(),
                         completion, value, holds, icb_holds, mtl4_holds, host_fns,
                         injected_failure, prof_lvl, prof_meta, prof_cat, is_blit);
    });
    s->cb->commit();
    s->cb->release();
    s->cb = nullptr;
    s->pending = 0;
    if (__builtin_expect(prof_lvl > 0, 0)) {
        r.prof.cb_commit_ns.fetch_add(now_ns() - t_flush0, std::memory_order_relaxed);
    }
}

bool flush_event_owner(const std::shared_ptr<EventState>& e, StreamImpl* exclude) {
    if (!e) return false;
    uint64_t owner_id = 0, val = 0;
    std::shared_ptr<Completion> comp;
    {
        std::lock_guard<std::mutex> lock(e->mu);
        owner_id = e->owner_id;
        val = e->value;
        comp = e->completion;
    }
    if (!owner_id || !comp) return false;
    if (comp->timeline && comp->timeline->signaledValue() >= val) return true;
    std::shared_ptr<StreamImpl> owner;
    {
        std::lock_guard<std::recursive_mutex> lock(rt().streams_mu);
        auto it = rt().streams.find(owner_id);
        if (it != rt().streams.end()) owner = it->second;
    }
    if (!owner || owner.get() == exclude) return false;
    bool flushed = false;
    {
        std::lock_guard<std::recursive_mutex> slock(owner->mu);
        if (!owner->destroyed && stream_has_open_cb(owner.get()) && owner->submitted < val) {
            flush(owner.get(), FlushReason::RecordEvent);
        }
        flushed = owner->submitted >= val;
    }
    if (flushed) {
        std::lock_guard<std::mutex> lock(e->mu);
        if (e->owner_id == owner_id && e->value == val) {
            e->owner_id = 0;
        }
    }
    return flushed;
}

Error run_op(StreamImpl* s, const Op& o, bool skip_direct_use_hold,
             std::unique_lock<std::recursive_mutex>* stream_lock) {
    switch (o.kind) {
        case Op::Dispatch: return encode_dispatch(s, o, skip_direct_use_hold);
        case Op::Copy: return encode_copy(s, o.dst, o.src, o.bytes);
        case Op::Fill: return encode_fill(s, o.dst, o.value, o.bytes);
        case Op::Record: return record_event(o.ev, s);
        case Op::Wait: return wait_event(s, o.ev, stream_lock);
        case Op::Submit: flush(s, FlushReason::Submit); return kSuccess;
        case Op::ParallelBegin:
            if (__builtin_expect(rt().prof.level > 0, 0)) {
                rt().prof.parallel_begins.fetch_add(1, std::memory_order_relaxed);
            }
            s->hs.parallel_begin();
            return kSuccess;
        case Op::ParallelEnd:
            s->hs.parallel_end(kMaxWaveIntervals, kMaxWaveIndirect);
            return kSuccess;
        case Op::BellSignal:
            if (!s->bell_ev) return fail(kErrorInvalidValue);
            if (ensure_mtl4_stream(s)) {
                if (metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) {
                    flush(s, FlushReason::Other);
                }
                metal::mtl4_detail::mtl4_stream_signal_event(
                    s->mtl4_stream, s->bell_ev, s->bell_pass_base + o.bell_offset);
                // Empty marker CB advances s->submitted/s->tl strictly after signalEvent:.
                if (!open_cb_mtl4(s)) { s->hs.reset(); return fail(kErrorLaunchFailure); }
                flush(s, FlushReason::Other);
            } else {
                end_encoder_m3(s);
                open_cb_m3(s)->encodeSignalEvent(s->bell_ev, s->bell_pass_base + o.bell_offset);
            }
            s->hs.reset();
            return kSuccess;
        case Op::BellWait:
            if (!s->bell_ev) return fail(kErrorInvalidValue);
            if (ensure_mtl4_stream(s)) {
                if (metal::mtl4_detail::mtl4_stream_has_open_cb(s->mtl4_stream)) {
                    flush(s, FlushReason::Other);
                }
                metal::mtl4_detail::mtl4_stream_wait_event(
                    s->mtl4_stream, s->bell_ev, s->bell_pass_base + o.bell_offset);
                // Empty marker CB advances s->submitted/s->tl strictly after waitForEvent:.
                if (!open_cb_mtl4(s)) { s->hs.reset(); return fail(kErrorLaunchFailure); }
                flush(s, FlushReason::Other);
            } else {
                end_encoder_m3(s);
                open_cb_m3(s)->encodeWait(s->bell_ev, s->bell_pass_base + o.bell_offset);
            }
            s->hs.reset();
            return kSuccess;
    }
    return kSuccess;
}

Error synchronize_all(bool handler) {
    Runtime& r = rt();
    std::vector<std::shared_ptr<StreamImpl>> list;
    {
        std::lock_guard<std::recursive_mutex> lock(r.streams_mu);
        list.reserve(r.streams.size());
        for (auto& [id, sp] : r.streams) list.push_back(sp);
    }
    std::vector<std::pair<std::shared_ptr<StreamImpl>, uint64_t>> submitted;
    submitted.reserve(list.size());
    for (auto& sp : list) {
        std::lock_guard<std::recursive_mutex> stream_lock(sp->mu);
        if (sp->destroyed) continue;
        flush(sp.get(), FlushReason::Sync);
        submitted.emplace_back(sp, sp->submitted);
    }
    for (const auto& [sp, value] : submitted) {
        if (auto e = wait_value(sp->completion, value, handler); e != kSuccess) return e;
    }
    for (const auto& [sp, value] : submitted) {
        std::lock_guard<std::recursive_mutex> stream_lock(sp->mu);
        if (!sp->destroyed && sp->mtl4_stream && sp->submitted == value) {
            metal::mtl4_detail::mtl4_stream_on_drained(sp->mtl4_stream, true);
        }
    }
    return kSuccess;
}

}  // namespace poly_rt

using namespace poly_rt;

// ---------------------------------------------------------------------------------------------------- runtime.hpp
void* host_view(const void* p) {
    size_t off = 0;
    const Alloc* a = find(p, &off);
    return a ? a->cpu + off : nullptr;
}

void* metal_host_ptr(void* host, size_t bytes) {
    if (!host || !bytes || !caps().unified_memory) return nullptr;
    Runtime& r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    size_t off = 0;
    const Alloc* a = find_unlocked(r, host, &off);
    if (!a || !a->host || a->purged || a->retired || a->cpu + off != host || bytes > a->bytes - off)
        return nullptr;
    return reinterpret_cast<void*>(uintptr_t(a->gpu + off));
}

uint64_t purge_device_allocations(size_t min_bytes) {
    Runtime& r = rt();
    if (synchronize_all(true) != kSuccess) return 0;
    std::lock_guard<std::mutex> lk(r.mu);
    uint64_t n = 0;
    for (auto& [gpu, a] : r.by_gpu) {
        if (a.host || a.purged || a.holds || a.bytes < min_bytes) continue;
        metal::mtl4_detail::poly_rs_remove_buf(a.buf, false);
        a.buf->setPurgeableState(MTL::PurgeableStateEmpty);
        a.purged = true;
        n += a.bytes;
    }
    metal::mtl4_detail::poly_rs_commit();
    return n;
}

Error get_last_error() { const Error e = t_last; t_last = kSuccess; return e; }
Error peek_last_error() { return t_last; }
const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kNotReady: return "device not ready";
        case kErrorInvalidValue: return "invalid argument";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorUnsupported: return "operation not supported on Metal";
        case kErrorLaunchFailure: return "command buffer failed";
    }
    return "unknown Metal runtime error";
}

Error get_device(int* dev) { *dev = 0; return kSuccess; }
Error set_device(int dev) { return dev == 0 ? kSuccess : fail(kErrorInvalidValue); }
Error device_count(int* n) { *n = rt().dev ? 1 : 0; return kSuccess; }
Error device_synchronize() { return synchronize_all(false); }

Error mem_get_info(size_t* free_b, size_t* total_b) {
    MTL::Device* d = rt().dev;
    const uint64_t budget = d->recommendedMaxWorkingSetSize();
    const uint64_t used = d->currentAllocatedSize();
    *total_b = static_cast<size_t>(budget);
    *free_b = static_cast<size_t>(used < budget ? budget - used : 0);
    return kSuccess;
}
Error device_integrated(int* v, int) { *v = 1; return kSuccess; }
Error device_sm_count(int* v, int) { *v = 0; return fail(kErrorUnsupported); }
Error device_clock_khz(int* v, int) { *v = 0; return fail(kErrorUnsupported); }
Error runtime_version(int* v) { *v = 0; return kSuccess; }
Error device_can_access_peer(int* v, int, int) { *v = 0; return kSuccess; }
Error device_enable_peer_access(int, unsigned) { return fail(kErrorUnsupported); }
Error get_device_properties(DeviceProp* p, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    *p = DeviceProp{};
    MTL::Device* d = rt().dev;
    std::snprintf(p->name, sizeof p->name, "%s", d->name()->utf8String());
    std::snprintf(p->gcnArchName, sizeof p->gcnArchName, "%s",
                  d->supportsFamily(MTL::GPUFamilyApple10) ? "apple10" : "apple9-or-older");
    p->warpSize = 32;
    p->totalGlobalMem = static_cast<size_t>(d->recommendedMaxWorkingSetSize());
    return kSuccess;
}

Error malloc_device_raw(void** p, size_t bytes) { return new_alloc(p, bytes, false); }
Error free_device(void* p) { return free_alloc(p); }
Error host_alloc_raw(void** p, size_t bytes, unsigned) { return new_alloc(p, bytes, true); }
Error free_host(void* p) {
    {
        Runtime& r = rt();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.by_cpu.find(reinterpret_cast<uintptr_t>(p));
        if (it == r.by_cpu.end()) return fail(kErrorInvalidValue);
    }
    return free_alloc(p);
}
Error host_register(void* p, size_t bytes, unsigned) {
    const uintptr_t pg = 16384;
    if ((reinterpret_cast<uintptr_t>(p) % pg) != 0) return fail(kErrorInvalidValue);
    Runtime& r = rt();
    const size_t n = (bytes + pg - 1) / pg * pg;
    MTL::Buffer* b = r.dev->newBuffer(
        p, n, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked, nullptr);
    if (!b) return fail(kErrorMemoryAllocation);
    Alloc a{b, b->gpuAddress(), static_cast<uint8_t*>(b->contents()), n, true, 0, false, false};
    alloc_log("host register", n);
    std::lock_guard<std::mutex> lk(r.mu);
    r.by_gpu[a.gpu] = a;
    r.by_cpu[reinterpret_cast<uintptr_t>(a.cpu)] = a.gpu;
    metal::mtl4_detail::poly_rs_add_buf(b, true);
    return kSuccess;
}
Error host_unregister(void* p) { return free_alloc(p); }
Error host_device_pointer_raw(void** dev, void* host) {
    size_t off = 0;
    const Alloc* a = find(host, &off);
    if (!a) return fail(kErrorInvalidValue);
    *dev = reinterpret_cast<void*>(static_cast<uintptr_t>(a->gpu + off));
    return kSuccess;
}
Error memset_device(void* p, int value, size_t bytes) {
    StreamImpl* s = S(nullptr);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    const Error e = encode_fill(s, p, value, bytes);
    flush(s, FlushReason::Sync);
    const auto done = wait_value(s->completion, s->submitted);
    if (done == kSuccess && s->mtl4_stream) {
        metal::mtl4_detail::mtl4_stream_on_drained(s->mtl4_stream, false);
    }
    return e == kSuccess ? done : e;
}
Error memset_async(void* p, int value, size_t bytes, Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) {
        Op o;
        o.kind = Op::Fill; o.dst = p; o.value = value; o.bytes = bytes;
        o.resources = hold_resources({p});
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return encode_fill(s, p, value, bytes);
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind) {
    StreamImpl* s = S(nullptr);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    bool did_blit = false;
    const Error e = encode_copy(s, dst, src, bytes, &did_blit);
    if (e != kSuccess) return e;
    if (did_blit) {
        flush(s, FlushReason::Sync);
        const Error done = wait_value(s->completion, s->submitted);
        if (done == kSuccess && s->mtl4_stream) {
            metal::mtl4_detail::mtl4_stream_on_drained(s->mtl4_stream, false);
        }
        return done;
    }
    return kSuccess;
}
Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch,
                      size_t width, size_t height, CopyKind k, Stream st) {
    for (size_t r = 0; r < height; ++r) {
        const Error e = memcpy_async(static_cast<uint8_t*>(dst) + r * dpitch,
                                     static_cast<const uint8_t*>(src) + r * spitch, width, k, st);
        if (e != kSuccess) return e;
    }
    return kSuccess;
}
Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream st) {
    if (dst_dev != 0 || src_dev != 0) return fail(kErrorInvalidValue);
    return memcpy_async(dst, src, bytes, kDeviceToDevice, st);
}
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) {
        Op o;
        o.kind = Op::Copy; o.dst = dst; o.src = src; o.bytes = bytes;
        std::vector<const void*> refs;
        size_t off = 0;
        if (find(dst, &off)) refs.push_back(dst);
        if (find(src, &off)) refs.push_back(src);
        o.resources = hold_resources(refs);
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return encode_copy(s, dst, src, bytes);
}

Error stream_create(Stream* s, unsigned) { *s = make_stream(); return kSuccess; }
Error stream_destroy(Stream s) {
    if (!s) return kSuccess;
    std::shared_ptr<StreamImpl> sp;
    {
        std::lock_guard<std::recursive_mutex> lock(rt().streams_mu);
        auto it = rt().streams.find(s->id);
        if (it != rt().streams.end()) {
            sp = std::move(it->second);
            rt().streams.erase(it);
        }
    }
    if (!sp) return kSuccess;
    std::lock_guard<std::recursive_mutex> stream_lock(sp->mu);
    sp->destroyed = true;
    flush(sp.get(), FlushReason::Sync);
    const auto result = wait_value(sp->completion, sp->submitted, true);
    if (sp->mtl4_stream) {
        metal::mtl4_detail::mtl4_stream_destroy(sp->mtl4_stream);
        sp->mtl4_stream = nullptr;
    }
    delete sp->rec;
    sp->rec = nullptr;
    return result;
}
Error stream_synchronize(Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    s->hs.parallel_depth = 0;
    s->hs.par_writes.clear();
    s->hs.par_reads.clear();
    s->hs.par_indirect.clear();
    s->hs.par_unknown = false;
    flush(s, FlushReason::Sync);
    const Error e = wait_value(s->completion, s->submitted);
    if (e == kSuccess && s->mtl4_stream) {
        metal::mtl4_detail::mtl4_stream_on_drained(s->mtl4_stream, true);
    }
    return e;
}
Error stream_query(Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    flush(s, FlushReason::Sync);
    if (rt().failed.load(std::memory_order_acquire)) return fail(kErrorLaunchFailure);
    bool ready = false;
    {
        std::lock_guard<std::mutex> lock(s->completion->mu);
        if (s->completion->failed.load(std::memory_order_acquire) || rt().failed.load(std::memory_order_acquire))
            return fail(kErrorLaunchFailure);
        const uint64_t done = std::max(
            s->completion->completed, s->completion->status_value.load(std::memory_order_acquire));
        ready = done >= s->submitted &&
                s->completion->pending_host_funcs.load(std::memory_order_acquire) == 0;
    }
    if (ready && s->mtl4_stream) {
        metal::mtl4_detail::mtl4_stream_on_drained(s->mtl4_stream, false);
    }
    return ready ? kSuccess : kNotReady;
}
Error stream_wait_event(Stream st, Event e, unsigned) {
    StreamImpl* s = S(st);
    {
        std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
        if (s->rec) {
            Op o;
            o.kind = Op::Wait; o.ev = e->state;
            s->rec->ops.push_back(std::move(o));
            return kSuccess;
        }
    }
    flush_event_owner(e->state, s);
    std::unique_lock<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) {
        Op o;
        o.kind = Op::Wait; o.ev = e->state;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    (void)ensure_mtl4_stream(s);
    return wait_event(s, e->state, &stream_lock);
}
Error launch_host_func(Stream st, HostFn fn, void* arg) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) return fail(kErrorUnsupported);
    if (!fn) return fail(kErrorInvalidValue);
    if (rt().failed.load()) return fail(kErrorLaunchFailure);
    if (__builtin_expect(rt().prof.level > 0, 0)) {
        rt().prof.launch_host_func_calls.fetch_add(1, std::memory_order_relaxed);
    }
    s->completion->pending_host_funcs.fetch_add(1, std::memory_order_release);
    s->host_funcs.emplace_back(fn, arg);
    if (ensure_mtl4_stream(s)) {
        if (!open_cb_mtl4(s)) {
            s->host_funcs.pop_back();
            s->completion->pending_host_funcs.fetch_sub(1, std::memory_order_release);
            return fail(kErrorLaunchFailure);
        }
    } else {
        open_cb_m3(s);
    }
    flush(s, FlushReason::Sync);
    return kSuccess;
}

Error event_create(Event* e, unsigned) { *e = new EventImpl; return kSuccess; }
Error event_destroy(Event e) { delete e; return kSuccess; }
Error event_record(Event e, Stream st) {
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) {
        Op o;
        o.kind = Op::Record; o.ev = e->state;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return record_event(e->state, s);
}
Error event_query(Event e) {
    if (rt().failed.load(std::memory_order_acquire)) return fail(kErrorLaunchFailure);
    flush_event_owner(e->state);
    std::lock_guard<std::mutex> event_lock(e->state->mu);
    auto c = e->state->completion;
    if (!c) return rt().failed.load(std::memory_order_acquire) ? fail(kErrorLaunchFailure) : kSuccess;
    std::lock_guard<std::mutex> lock(c->mu);
    if (c->failed.load(std::memory_order_acquire) || rt().failed.load(std::memory_order_acquire))
        return fail(kErrorLaunchFailure);
    return c->completed >= e->state->value ? kSuccess : kNotReady;
}
Error event_synchronize(Event e) {
    flush_event_owner(e->state);
    std::shared_ptr<Completion> completion;
    uint64_t value = 0;
    {
        std::lock_guard<std::mutex> lock(e->state->mu);
        completion = e->state->completion;
        value = e->state->value;
    }
    return wait_value(completion, value);
}
Error event_elapsed_ms(float* ms, Event, Event) { *ms = 0.0f; return fail(kErrorUnsupported); }

// ---------------------------------------------------------------------------------------------------- metal.hpp
namespace metal {

bool enable_mtl4(bool on) {
    Runtime& r = rt();
    std::lock_guard<std::mutex> sw_lk(r.mtl4_switch_mu);
    if (on) {
        if (r.mtl4_enabled.load(std::memory_order_acquire)) return true;
        if (!mtl4_sdk_supported() || !mtl4_device_supported(r.dev)) return false;
        mtl4_detail::poly_rs_init(r.dev);
        if (!mtl4_detail::poly_rs_ready()) return false;
        if (synchronize_all(true) != kSuccess) return false;
        {
            std::lock_guard<std::recursive_mutex> lock(r.streams_mu);
            for (auto& [id, sp] : r.streams) {
                (void)id;
                std::lock_guard<std::recursive_mutex> stream_lock(sp->mu);
                sp->mtl4_failed = false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(r.mu);
            for (const auto& [key, a] : r.by_gpu) {
                (void)key;
                if (!a.purged && a.buf) mtl4_detail::poly_rs_add_buf(a.buf, false);
            }
            mtl4_detail::poly_rs_commit();
        }
        // Probe full MTL4 queue/argument-table/slot creation before flipping mtl4_enabled,
        // so any failure leaves Metal 3 ICB graph batching 100% intact.
        auto* probe = mtl4_detail::mtl4_stream_create(r.dev);
        if (!probe) return false;
        mtl4_detail::mtl4_stream_destroy(probe);
        r.mtl4_enabled.store(true, std::memory_order_release);
        return true;
    }
    r.mtl4_enabled.store(false, std::memory_order_release);
    while (r.mtl4_create_inflight.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
    const Error sync_err = synchronize_all(true);
    std::vector<std::shared_ptr<StreamImpl>> list;
    {
        std::lock_guard<std::recursive_mutex> lock(r.streams_mu);
        list.reserve(r.streams.size());
        for (auto& [id, sp] : r.streams) list.push_back(sp);
    }
    // Always drain and destroy every mtl4_stream even if sync_err != kSuccess.
    for (auto& sp : list) {
        std::lock_guard<std::recursive_mutex> stream_lock(sp->mu);
        if (sp->mtl4_stream) {
            flush(sp.get(), FlushReason::Sync);
            (void)wait_value(sp->completion, sp->submitted, true);
            mtl4_detail::mtl4_stream_destroy(sp->mtl4_stream);
            sp->mtl4_stream = nullptr;
        }
    }
    return sync_err == kSuccess;
}

bool mtl4_active() noexcept {
    return rt().mtl4_enabled.load(std::memory_order_acquire);
}

MTL::Device* device() { return rt().dev; }

#if defined(STRATA_METAL_TESTING)
namespace testing {
void fail_next_completion() { rt().fail_next.store(true); }
void fail_allocation_after(int count) { rt().fail_allocation.store(count); }
size_t last_residency_bytes() { return rt().residency_bytes.load(); }
size_t allocated_bytes() {
    std::lock_guard<std::mutex> lock(rt().mu);
    size_t bytes = 0;
    for (const auto& [key, a] : rt().by_gpu) bytes += a.bytes;
    return bytes;
}
}  // namespace testing
#endif

void set_scoped_residency(bool enabled) { rt().scoped.store(enabled); }
void set_optimize(bool enabled) { rt().optimize.store(enabled); }
bool optimize() { return rt().optimize.load(); }

Error submit(Stream st) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) { Op o; o.kind = Op::Submit; s->rec->ops.push_back(o); }
    else flush(s, FlushReason::Submit);
    return rt().failed.load() ? fail(kErrorLaunchFailure) : kSuccess;
}

uint64_t bell_begin_pass(Stream st, uint64_t n_slots) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (!s->bell_ev) {
        s->bell_ev = rt().dev->newSharedEvent();
        s->bell_ev->setSignaledValue(0);
        s->bell_ev_next = 0;
    }
    const uint64_t cur = s->bell_ev->signaledValue();
    if (s->bell_ev_next < cur) s->bell_ev_next = cur;
    s->bell_pass_base = s->bell_ev_next;
    s->bell_ev_next += 2 * n_slots;
    return s->bell_pass_base;
}

Error bell_record_signal(Stream st, uint64_t rel_offset) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    Op o;
    o.kind = Op::BellSignal;
    o.bell_offset = rel_offset;
    if (s->rec) { s->rec->ops.push_back(std::move(o)); return kSuccess; }
    return run_op(s, o);
}

Error bell_record_wait(Stream st, uint64_t rel_offset) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    Op o;
    o.kind = Op::BellWait;
    o.bell_offset = rel_offset;
    if (s->rec) { s->rec->ops.push_back(std::move(o)); return kSuccess; }
    return run_op(s, o);
}

bool bell_wait_host(Stream st, uint64_t want, uint64_t timeout_ms) {
    auto* s = S(st);
    MTL::SharedEvent* ev = nullptr;
    {
        std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
        ev = s->bell_ev;
    }
    if (!ev) return false;
    Runtime& r = rt();
    if (ev->signaledValue() >= want) {
        std::atomic_thread_fence(std::memory_order_acquire);
        return !r.failed.load(std::memory_order_acquire);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    unsigned spins = 0;
    while (ev->signaledValue() < want) {
        if (r.failed.load(std::memory_order_acquire)) return false;
        if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() >= deadline) return false;
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
#else
        std::this_thread::yield();
#endif
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return !r.failed.load(std::memory_order_acquire);
}

void bell_signal_host(Stream st, uint64_t val) {
    auto* s = S(st);
    MTL::SharedEvent* ev = nullptr;
    {
        std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
        ev = s->bell_ev;
    }
    if (!ev) return;
    std::atomic_thread_fence(std::memory_order_release);
    if (val > ev->signaledValue()) ev->setSignaledValue(val);
}

void bell_unwind_host(Stream st, uint64_t target_val) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (!s->bell_ev) return;
    std::atomic_thread_fence(std::memory_order_release);
    if (target_val > s->bell_ev->signaledValue()) s->bell_ev->setSignaledValue(target_val);
    if (s->bell_ev_next < target_val) s->bell_ev_next = target_val;
}

Error parallel_begin(Stream st) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) { Op o; o.kind = Op::ParallelBegin; s->rec->ops.push_back(o); }
    else {
        if (__builtin_expect(rt().prof.level > 0, 0)) {
            rt().prof.parallel_begins.fetch_add(1, std::memory_order_relaxed);
        }
        s->hs.parallel_begin();
    }
    return kSuccess;
}

Error parallel_end(Stream st) {
    auto* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    if (s->rec) { Op o; o.kind = Op::ParallelEnd; s->rec->ops.push_back(o); }
    else s->hs.parallel_end(kMaxWaveIntervals, kMaxWaveIndirect);
    return kSuccess;
}

MTL::ComputePipelineState* pipeline(const char* source_name, const char* source,
                                    const char* function, std::string& err, bool fast_math) {
    Runtime& r = rt();
    const std::string lib_key = fast_math ? (std::string(source_name) + "_fm") : std::string(source_name);
    const std::string key = lib_key + "::" + function;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.pipes.find(key); it != r.pipes.end()) return it->second;
    MTL::Library*& lib = r.libs[lib_key];
    NS::Error* e = nullptr;
    if (!lib) {
        MTL::CompileOptions* co = MTL::CompileOptions::alloc()->init();
        co->setMathMode(fast_math ? MTL::MathModeFast : MTL::MathModeSafe);
        lib = r.dev->newLibrary(NS::String::string(source, NS::UTF8StringEncoding), co, &e);
        co->release();
        if (!lib) {
            err = std::string("MSL compile of ") + lib_key + ": " +
                  (e ? e->localizedDescription()->utf8String() : "?");
            return nullptr;
        }
    }
    MTL::Function* f = lib->newFunction(NS::String::string(function, NS::UTF8StringEncoding));
    if (!f) { err = std::string("no MSL function ") + function; return nullptr; }
    MTL::ComputePipelineState* p = nullptr;
    if (icb_enabled()) {
        MTL::ComputePipelineDescriptor* desc = MTL::ComputePipelineDescriptor::alloc()->init();
        desc->setComputeFunction(f);
        desc->setSupportIndirectCommandBuffers(true);
        p = r.dev->newComputePipelineState(desc, MTL::PipelineOptionNone, nullptr, &e);
        desc->release();
    } else {
        p = r.dev->newComputePipelineState(f, &e);
    }
    f->release();
    if (!p) {
        err = std::string("pipeline ") + function + ": " +
              (e ? e->localizedDescription()->utf8String() : "?");
        return nullptr;
    }
    r.pipes[key] = p;
    const uint32_t pid = static_cast<uint32_t>(r.prof.pipe_metas.size());
    r.prof.pipe_metas.emplace_back();
    auto& pm = r.prof.pipe_metas.back();
    pm.name = function;
    pm.cat = classify_kernel(function);
    r.prof.pipe_lookup[p] = {pid, &pm};
    return p;
}

uint32_t max_threads(MTL::ComputePipelineState* p) {
    return p ? static_cast<uint32_t>(p->maxTotalThreadsPerThreadgroup()) : 0;
}

size_t current_allocated_bytes() {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.live_alloc_bytes;
}

size_t peak_allocated_bytes() {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.peak_alloc_bytes;
}

void reset_peak_allocated_bytes() {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    r.peak_alloc_bytes = r.live_alloc_bytes;
}

Error register_indirect(const void* table, const void* const* pointers, size_t count) {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lock(r.mu);
    size_t offset = 0;
    const auto* a = find_unlocked(r, table, &offset);
    if (!a) return fail(kErrorInvalidValue);
    const auto key = a->gpu;
    std::vector<const void*> buffers;
    const Alloc* last = nullptr;
    for (size_t i = 0; i < count; ++i) if (pointers && pointers[i]) {
        const uint64_t addr = reinterpret_cast<uint64_t>(pointers[i]);
        const auto* target = (last && addr >= last->gpu && addr < last->gpu + last->bytes)
                                 ? last
                                 : find_unlocked(r, pointers[i], &offset);
        if (!target || target->purged) return fail(kErrorInvalidValue);
        last = target;
        const void* base = reinterpret_cast<const void*>(target->gpu);
        if (std::find(buffers.begin(), buffers.end(), base) == buffers.end())
            buffers.push_back(base);
    }
    r.indirect[key] = std::move(buffers);
    return kSuccess;
}

namespace {
Error dispatch_impl(Stream st, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes,
                    Grid groups, Grid threads, size_t tg_bytes, Resources resources,
                    const void* indirect_buf, size_t indirect_offset, bool is_indirect) {
    const int prof_lvl = rt().prof.level;
    bool has_hint = false;
    ProfHint hint{};
    if (__builtin_expect(prof_lvl > 0, 0)) {
        has_hint = t_prof_has_hint;
        hint = t_prof_hint;
        t_prof_has_hint = false;
    }
    if (arg_bytes > 4096) return fail(kErrorInvalidValue);
    if (is_indirect && (!indirect_buf || (indirect_offset & 3ULL) != 0ULL)) return fail(kErrorInvalidValue);
    {
        const uint64_t want = uint64_t(threads.x) * uint64_t(threads.y) * uint64_t(threads.z);
        if (p && want > static_cast<uint64_t>(p->maxTotalThreadsPerThreadgroup())) {
            Runtime& r = rt();
            std::string name = "?";
            {
                std::lock_guard<std::mutex> lk(r.mu);
                for (const auto& kv : r.pipes)
                    if (kv.second == p) { name = kv.first; break; }
            }
            std::fprintf(stderr,
                         "strata metal: the kernel %s can run at most %lu threads per threadgroup on this GPU (%s), "
                         "but the launch asks for %lu.\nMetal skips such a dispatch without any error, so every "
                         "answer would be wrong; stopping here instead.  Please report this (the GPU, macOS version "
                         "and this line) at https://github.com/Niko1221/Strata/issues .  (#2323)\n",
                         name.c_str(), static_cast<unsigned long>(p->maxTotalThreadsPerThreadgroup()),
                         r.dev->name()->utf8String(), static_cast<unsigned long>(want));
            std::fflush(stderr);
            std::exit(6);
        }
    }
    StreamImpl* s = S(st);
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    // Reject indirect-grid dispatch only on Metal 3 graph capture (ICB lacks it).
    // On MTL4, build_mtl4_graph_segment natively supports dispatchThreadgroupsWithIndirectBuffer:.
    if (is_indirect && s->rec && !rt().mtl4_enabled.load(std::memory_order_acquire))
        return kErrorUnsupported;
    Op o;
    o.kind = Op::Dispatch;
    bool complete = resources.complete;
    o.indirect_table = resources.indirect_table;
    o.indirect_table2 = resources.indirect_table2;
    o.indirect_readonly = resources.indirect_readonly;
    {
        Runtime& r = rt();
        std::lock_guard<std::mutex> lock(r.mu);
        uint64_t ind_key = 0;
        size_t ind_lo = 0, ind_hi = 0;
        if (is_indirect) {
            size_t base_off = 0;
            const Alloc* ind_a = find_unlocked(r, indirect_buf, &base_off);
            if (!ind_a || ind_a->purged || ind_a->retired) return fail(kErrorInvalidValue);
            const size_t rem = ind_a->bytes - base_off;
            if (indirect_offset > rem || rem - indirect_offset < 12ULL) return fail(kErrorInvalidValue);
            const size_t total_off = base_off + indirect_offset;
            if ((total_off & 3ULL) != 0ULL) return fail(kErrorInvalidValue);
            o.is_indirect_dispatch = true;
            o.ind_dispatch_buf = ind_a->buf;
            o.ind_dispatch_offset = total_off;
            ind_key = ind_a->gpu;
            ind_lo = total_off;
            ind_hi = total_off + 12ULL;
        }
        if (resources.indirect_table) {
            size_t off = 0;
            const auto* allocation = find_unlocked(r, resources.indirect_table, &off);
            if (allocation) o.indirect_table_key = allocation->gpu;
            auto it = allocation ? r.indirect.find(allocation->gpu) : r.indirect.end();
            if (it == r.indirect.end()) complete = false;
        }
        if (resources.indirect_table2) {
            size_t off = 0;
            const auto* allocation = find_unlocked(r, resources.indirect_table2, &off);
            if (allocation) o.indirect_table2_key = allocation->gpu;
            auto it = allocation ? r.indirect.find(allocation->gpu) : r.indirect.end();
            if (it == r.indirect.end()) complete = false;
        }
        if (complete) {
            std::vector<uint64_t> keys;
            keys.reserve(resources.count + (is_indirect ? 1u : 0u));
            for (size_t i = 0; i < resources.count; ++i) {
                const void* ptr = resources.pointers ? resources.pointers[i] : nullptr;
                if (!ptr) continue;
                size_t off = 0;
                const Alloc* a = find_unlocked(r, ptr, &off);
                if (!a || a->purged) return fail(kErrorInvalidValue);
                if (std::find(keys.begin(), keys.end(), a->gpu) == keys.end())
                    keys.push_back(a->gpu);
                const size_t sz = (resources.sizes && resources.sizes[i] > 0) ? resources.sizes[i] : 0;
                const uint64_t lo = off;
                uint64_t hi = sz > 0 ? std::min<uint64_t>(a->bytes, lo + sz) : a->bytes;
                if (hi <= lo) hi = std::min<uint64_t>(a->bytes, lo + 1);
                const Access mode = resources.modes ? resources.modes[i] : Access::RW;
                o.add_access({a->gpu, lo, hi, mode});
            }
            if (is_indirect) {
                if (std::find(keys.begin(), keys.end(), ind_key) == keys.end())
                    keys.push_back(ind_key);
                o.add_access({ind_key, ind_lo, ind_hi, Access::R});
            }
            auto h = std::make_shared<ResourceHold>();
            h->items.reserve(keys.size());
            for (auto key : keys) {
                auto& a = r.by_gpu.at(key);
                ++a.holds;
                h->items.push_back({key, a.buf, a.bytes});
            }
            o.resources = std::move(h);
        } else if (is_indirect) {
            auto h = std::make_shared<ResourceHold>();
            auto& a = r.by_gpu.at(ind_key);
            ++a.holds;
            h->items.push_back({ind_key, a.buf, a.bytes});
            o.resources = std::move(h);
        }
    }
    o.complete_resources = complete;
    o.pipe = p;
    if (arg_bytes <= sizeof o.args) {
        if (arg_bytes > 0 && args) std::memcpy(o.args, args, arg_bytes);
        o.arg_bytes = arg_bytes;
    } else {
        o.big_args.assign(static_cast<const uint8_t*>(args),
                          static_cast<const uint8_t*>(args) + arg_bytes);
    }
    o.groups = groups;
    o.threads = threads;
    o.tg_bytes = tg_bytes;
    if (__builtin_expect(prof_lvl > 0, 0)) {
        static thread_local std::unordered_map<
            const MTL::ComputePipelineState*, std::pair<uint32_t, ProfPipeMeta*>> tl_pipe;
        auto it = tl_pipe.find(p);
        if (it == tl_pipe.end()) {
            Runtime& r = rt();
            std::lock_guard<std::mutex> lk(r.mu);
            auto lit = r.prof.pipe_lookup.find(p);
            const std::pair<uint32_t, ProfPipeMeta*> val =
                lit != r.prof.pipe_lookup.end()
                    ? lit->second
                    : std::pair<uint32_t, ProfPipeMeta*>{0u, &r.prof.pipe_metas.front()};
            it = tl_pipe.emplace(p, val).first;
        }
        o.prof_pipe_id = it->second.first;
        o.prof_meta = it->second.second;
        o.prof_cat = o.prof_meta->cat;
        if (has_hint) {
            if (hint.cat != ProfCat::Other || o.prof_cat == ProfCat::Other) o.prof_cat = hint.cat;
            o.prof_bytes = hint.bytes;
            o.prof_flops = hint.flops;
        }
    }
    if (s->rec) { s->rec->ops.push_back(std::move(o)); return kSuccess; }
    return encode_dispatch(s, o);
}
}  // namespace

Error dispatch(Stream st, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes,
               Grid groups, Grid threads, size_t tg_bytes, Resources resources) {
    return dispatch_impl(st, p, args, arg_bytes, groups, threads, tg_bytes, resources, nullptr, 0, false);
}

Error dispatch_indirect(Stream st, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes,
                        const void* indirect_buf, size_t indirect_offset, Grid threads,
                        size_t tg_bytes, Resources resources) {
    return dispatch_impl(st, p, args, arg_bytes, {0u, 0u, 0u}, threads, tg_bytes, resources,
                         indirect_buf, indirect_offset, true);
}

Stats stats() {
    const auto& s = rt().stats;
    return {s.dispatches.load(), s.command_buffers.load(), s.blits.load(), s.host_syncs.load()};
}

uint64_t indirect_dispatches() {
    return rt().stats.indirect_dispatches.load(std::memory_order_relaxed);
}

int prof_level() { return rt().prof.level; }

ProfCounts prof_counts() {
    Runtime& r = rt();
    return {r.stats.dispatches.load(std::memory_order_relaxed),
            r.prof.barriers.load(std::memory_order_relaxed),
            r.prof.parallel_begins.load(std::memory_order_relaxed),
            r.prof.parallel_skipped_barriers.load(std::memory_order_relaxed)};
}

void prof_push_hint(ProfHint h) {
    if (__builtin_expect(rt().prof.level > 0, 0)) {
        t_prof_hint = h;
        t_prof_has_hint = true;
    }
}

void prof_reset() {
    Runtime& r = rt();
    r.prof.barriers.store(0);
    r.prof.barrier_encode_ns.store(0);
    r.prof.parallel_begins.store(0);
    r.prof.parallel_skipped_barriers.store(0);
    r.prof.cb_auto_flushes.store(0);
    r.prof.cb_record_event_flushes.store(0);
    r.prof.cb_sync_flushes.store(0);
    r.prof.cb_submit_flushes.store(0);
    r.prof.cb_prof_flushes.store(0);
    r.prof.cb_commit_ns.store(0);
    r.prof.cb_gpu_ns.store(0);
    r.prof.blit_gpu_ns.store(0);
    r.prof.launch_host_func_calls.store(0);
    r.prof.launch_host_func_stall_ns.store(0);
    r.prof.launch_host_func_cb_ns.store(0);
    r.prof.wait_value_calls.store(0);
    r.prof.wait_value_spin_ns.store(0);
    r.prof.wait_value_sleep_ns.store(0);
    r.prof.graph_launches.store(0);
    r.prof.graph_ops_replayed.store(0);
    r.prof.memcpy_h2d_d2h_sync_stalls.store(0);
    for (auto& c : r.prof.cats) {
        c.dispatches.store(0);
        c.barriers.store(0);
        c.bytes.store(0);
        c.flops.store(0);
        c.gpu_ns.store(0);
    }
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto& pm : r.prof.pipe_metas) {
        pm.dispatches.store(0);
        pm.barriers.store(0);
        pm.bytes.store(0);
        pm.flops.store(0);
        pm.gpu_ns.store(0);
    }
}

void prof_report(FILE* out) {
    Runtime& r = rt();
    if (r.prof.level <= 0) return;
    if (!out) out = stderr;
    const uint64_t dispatches = r.stats.dispatches.load();
    const uint64_t barriers = r.prof.barriers.load();
    const uint64_t barrier_ns = r.prof.barrier_encode_ns.load();
    const uint64_t par_begins = r.prof.parallel_begins.load();
    const uint64_t par_skip = r.prof.parallel_skipped_barriers.load();
    const uint64_t cbs = r.stats.command_buffers.load();
    const uint64_t cb_auto = r.prof.cb_auto_flushes.load();
    const uint64_t cb_rec = r.prof.cb_record_event_flushes.load();
    const uint64_t cb_sync = r.prof.cb_sync_flushes.load();
    const uint64_t cb_sub = r.prof.cb_submit_flushes.load();
    const uint64_t cb_prof = r.prof.cb_prof_flushes.load();
    const uint64_t cb_commit_ns = r.prof.cb_commit_ns.load();
    const uint64_t cb_gpu_ns = r.prof.cb_gpu_ns.load();
    const uint64_t blit_gpu_ns = r.prof.blit_gpu_ns.load();
    const uint64_t blits = r.stats.blits.load();
    const uint64_t syncs = r.stats.host_syncs.load();
    const uint64_t lhf = r.prof.launch_host_func_calls.load();
    const uint64_t lhf_stall = r.prof.launch_host_func_stall_ns.load();
    const uint64_t lhf_cb = r.prof.launch_host_func_cb_ns.load();
    const uint64_t wv = r.prof.wait_value_calls.load();
    const uint64_t wv_spin = r.prof.wait_value_spin_ns.load();
    const uint64_t wv_sleep = r.prof.wait_value_sleep_ns.load();
    const uint64_t gl = r.prof.graph_launches.load();
    const uint64_t gops = r.prof.graph_ops_replayed.load();
    const uint64_t h2d = r.prof.memcpy_h2d_d2h_sync_stalls.load();

    std::fprintf(out, "\n[STRATA_METAL_PROF] level=%d dispatches=%llu barriers=%llu (%.1f%%) barrier_encode_ms=%.3f "
                      "parallel_begins=%llu parallel_skipped_barriers=%llu\n",
                 r.prof.level, static_cast<unsigned long long>(dispatches), static_cast<unsigned long long>(barriers),
                 dispatches ? 100.0 * double(barriers) / double(dispatches) : 0.0,
                 barrier_ns / 1e6, static_cast<unsigned long long>(par_begins),
                 static_cast<unsigned long long>(par_skip));
    if (const uint64_t ind_d = r.stats.indirect_dispatches.load(); ind_d > 0) {
        std::fprintf(out, "[STRATA_METAL_PROF] indirect_dispatches=%llu\n",
                     static_cast<unsigned long long>(ind_d));
    }
    std::fprintf(out, "[STRATA_METAL_PROF] cb_total=%llu (auto=%llu record_event=%llu sync=%llu submit=%llu prof=%llu) "
                      "blits=%llu host_syncs=%llu cb_commit_ms=%.3f cb_gpu_ms=%.3f blit_gpu_ms=%.3f\n",
                 static_cast<unsigned long long>(cbs), static_cast<unsigned long long>(cb_auto),
                 static_cast<unsigned long long>(cb_rec), static_cast<unsigned long long>(cb_sync),
                 static_cast<unsigned long long>(cb_sub), static_cast<unsigned long long>(cb_prof),
                 static_cast<unsigned long long>(blits), static_cast<unsigned long long>(syncs),
                 cb_commit_ns / 1e6, cb_gpu_ns / 1e6, blit_gpu_ns / 1e6);
    std::fprintf(out, "[STRATA_METAL_PROF] launch_host_func=%llu (stall_ms=%.3f cb_ms=%.3f) "
                      "wait_value=%llu (spin_ms=%.3f sleep_ms=%.3f) graph_launches=%llu (ops=%llu) h2d_d2h_stalls=%llu\n",
                 static_cast<unsigned long long>(lhf), lhf_stall / 1e6, lhf_cb / 1e6,
                 static_cast<unsigned long long>(wv), wv_spin / 1e6, wv_sleep / 1e6,
                 static_cast<unsigned long long>(gl), static_cast<unsigned long long>(gops),
                 static_cast<unsigned long long>(h2d));

    std::fprintf(out, "[STRATA_METAL_PROF] Category Breakdown:\n");
    std::fprintf(out, "  %-12s %9s %9s %10s %10s %10s %7s %9s %9s %8s\n",
                 "Category", "Dispatch", "Barrier", "Bytes_GiB", "GFLOP", "GPU_ms", "GPU_%", "GB/s", "TFLOP/s", "FLOP/B");
    uint64_t total_cat_gpu_ns = 0;
    for (size_t i = 0; i < static_cast<size_t>(ProfCat::Count); ++i)
        total_cat_gpu_ns += r.prof.cats[i].gpu_ns.load();
    for (size_t i = 0; i < static_cast<size_t>(ProfCat::Count); ++i) {
        const auto& c = r.prof.cats[i];
        const uint64_t d = c.dispatches.load();
        if (!d) continue;
        const uint64_t b = c.barriers.load();
        const uint64_t by = c.bytes.load();
        const uint64_t fl = c.flops.load();
        const uint64_t gn = c.gpu_ns.load();
        const double sec = gn / 1e9;
        const double gbps = sec > 0.0 ? (by / 1e9) / sec : 0.0;
        const double tflops = sec > 0.0 ? (fl / 1e12) / sec : 0.0;
        const double ai = by > 0 ? double(fl) / double(by) : 0.0;
        const double pct = total_cat_gpu_ns > 0 ? 100.0 * double(gn) / double(total_cat_gpu_ns) : 0.0;
        std::fprintf(out, "  %-12s %9llu %9llu %10.3f %10.2f %10.3f %6.2f%% %9.2f %9.3f %8.2f\n",
                     prof_cat_name(static_cast<ProfCat>(i)),
                     static_cast<unsigned long long>(d), static_cast<unsigned long long>(b),
                     by / double(1ULL << 30), fl / 1e9, gn / 1e6, pct, gbps, tflops, ai);
    }

    struct KernelRow {
        std::string name;
        ProfCat cat;
        uint64_t dispatches, barriers, bytes, flops, gpu_ns;
    };
    std::vector<KernelRow> rows;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        rows.reserve(r.prof.pipe_metas.size());
        for (const auto& pm : r.prof.pipe_metas) {
            const uint64_t d = pm.dispatches.load();
            if (!d) continue;
            rows.push_back({pm.name, pm.cat, d, pm.barriers.load(), pm.bytes.load(), pm.flops.load(), pm.gpu_ns.load()});
        }
    }
    std::sort(rows.begin(), rows.end(), [&r](const KernelRow& a, const KernelRow& b) {
        if (r.prof.level >= 2 && a.gpu_ns != b.gpu_ns) return a.gpu_ns > b.gpu_ns;
        return a.dispatches > b.dispatches;
    });
    const size_t top_n = std::min<size_t>(rows.size(), 25);
    std::fprintf(out, "[STRATA_METAL_PROF] Top-%zu Kernels:\n", top_n);
    std::fprintf(out, "  %-28s %-11s %8s %8s %10s %10s %10s %9s %9s\n",
                 "Kernel", "Cat", "Dispatch", "Barrier", "Bytes_MiB", "GFLOP", "GPU_ms", "GB/s", "TFLOP/s");
    for (size_t i = 0; i < top_n; ++i) {
        const auto& k = rows[i];
        const double sec = k.gpu_ns / 1e9;
        const double gbps = sec > 0.0 ? (k.bytes / 1e9) / sec : 0.0;
        const double tflops = sec > 0.0 ? (k.flops / 1e12) / sec : 0.0;
        std::fprintf(out, "  %-28s %-11s %8llu %8llu %10.2f %10.2f %10.3f %9.2f %9.3f\n",
                     k.name.c_str(), prof_cat_name(k.cat),
                     static_cast<unsigned long long>(k.dispatches), static_cast<unsigned long long>(k.barriers),
                     k.bytes / double(1ULL << 20), k.flops / 1e9, k.gpu_ns / 1e6, gbps, tflops);
    }

    if (r.prof.json_path && *r.prof.json_path) {
        FILE* jf = std::fopen(r.prof.json_path, "w");
        if (jf) {
            std::fprintf(jf, "{\n");
            std::fprintf(jf, "  \"level\": %d,\n", r.prof.level);
            std::fprintf(jf, "  \"dispatches\": %llu,\n", static_cast<unsigned long long>(dispatches));
            if (const uint64_t ind_d = r.stats.indirect_dispatches.load(); ind_d > 0) {
                std::fprintf(jf, "  \"indirect_dispatches\": %llu,\n", static_cast<unsigned long long>(ind_d));
            }
            std::fprintf(jf, "  \"barriers\": %llu,\n", static_cast<unsigned long long>(barriers));
            std::fprintf(jf, "  \"barrier_encode_ns\": %llu,\n", static_cast<unsigned long long>(barrier_ns));
            std::fprintf(jf, "  \"parallel_begins\": %llu,\n", static_cast<unsigned long long>(par_begins));
            std::fprintf(jf, "  \"parallel_skipped_barriers\": %llu,\n", static_cast<unsigned long long>(par_skip));
            std::fprintf(jf, "  \"cb_total\": %llu,\n", static_cast<unsigned long long>(cbs));
            std::fprintf(jf, "  \"cb_auto_flushes\": %llu,\n", static_cast<unsigned long long>(cb_auto));
            std::fprintf(jf, "  \"cb_record_event_flushes\": %llu,\n", static_cast<unsigned long long>(cb_rec));
            std::fprintf(jf, "  \"cb_sync_flushes\": %llu,\n", static_cast<unsigned long long>(cb_sync));
            std::fprintf(jf, "  \"cb_submit_flushes\": %llu,\n", static_cast<unsigned long long>(cb_sub));
            std::fprintf(jf, "  \"cb_prof_flushes\": %llu,\n", static_cast<unsigned long long>(cb_prof));
            std::fprintf(jf, "  \"blits\": %llu,\n", static_cast<unsigned long long>(blits));
            std::fprintf(jf, "  \"host_syncs\": %llu,\n", static_cast<unsigned long long>(syncs));
            std::fprintf(jf, "  \"cb_commit_ns\": %llu,\n", static_cast<unsigned long long>(cb_commit_ns));
            std::fprintf(jf, "  \"cb_gpu_ns\": %llu,\n", static_cast<unsigned long long>(cb_gpu_ns));
            std::fprintf(jf, "  \"blit_gpu_ns\": %llu,\n", static_cast<unsigned long long>(blit_gpu_ns));
            std::fprintf(jf, "  \"launch_host_func_calls\": %llu,\n", static_cast<unsigned long long>(lhf));
            std::fprintf(jf, "  \"launch_host_func_stall_ns\": %llu,\n", static_cast<unsigned long long>(lhf_stall));
            std::fprintf(jf, "  \"launch_host_func_cb_ns\": %llu,\n", static_cast<unsigned long long>(lhf_cb));
            std::fprintf(jf, "  \"wait_value_calls\": %llu,\n", static_cast<unsigned long long>(wv));
            std::fprintf(jf, "  \"wait_value_spin_ns\": %llu,\n", static_cast<unsigned long long>(wv_spin));
            std::fprintf(jf, "  \"wait_value_sleep_ns\": %llu,\n", static_cast<unsigned long long>(wv_sleep));
            std::fprintf(jf, "  \"graph_launches\": %llu,\n", static_cast<unsigned long long>(gl));
            std::fprintf(jf, "  \"graph_ops_replayed\": %llu,\n", static_cast<unsigned long long>(gops));
            std::fprintf(jf, "  \"memcpy_h2d_d2h_sync_stalls\": %llu,\n", static_cast<unsigned long long>(h2d));
            std::fprintf(jf, "  \"categories\": [\n");
            bool first_cat = true;
            for (size_t i = 0; i < static_cast<size_t>(ProfCat::Count); ++i) {
                const auto& c = r.prof.cats[i];
                const uint64_t d = c.dispatches.load();
                if (!d) continue;
                if (!first_cat) std::fprintf(jf, ",\n");
                first_cat = false;
                std::fprintf(jf, "    {\"name\": \"%s\", \"dispatches\": %llu, \"barriers\": %llu, "
                                 "\"bytes\": %llu, \"flops\": %llu, \"gpu_ns\": %llu}",
                             prof_cat_name(static_cast<ProfCat>(i)),
                             static_cast<unsigned long long>(d), static_cast<unsigned long long>(c.barriers.load()),
                             static_cast<unsigned long long>(c.bytes.load()),
                             static_cast<unsigned long long>(c.flops.load()),
                             static_cast<unsigned long long>(c.gpu_ns.load()));
            }
            std::fprintf(jf, "\n  ],\n  \"kernels\": [\n");
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& k = rows[i];
                if (i > 0) std::fprintf(jf, ",\n");
                std::fprintf(jf, "    {\"name\": ");
                write_json_escaped(jf, k.name);
                std::fprintf(jf, ", \"cat\": \"%s\", \"dispatches\": %llu, \"barriers\": %llu, "
                                 "\"bytes\": %llu, \"flops\": %llu, \"gpu_ns\": %llu}",
                             prof_cat_name(k.cat), static_cast<unsigned long long>(k.dispatches),
                             static_cast<unsigned long long>(k.barriers),
                             static_cast<unsigned long long>(k.bytes),
                             static_cast<unsigned long long>(k.flops),
                             static_cast<unsigned long long>(k.gpu_ns));
            }
            std::fprintf(jf, "\n  ]\n}\n");
            std::fclose(jf);
        }
    }
}

#if defined(STRATA_METAL_TESTING)
namespace testing {
size_t mtl4_stream_slot_count(void* st) {
    StreamImpl* s = S(static_cast<Stream>(st));
    std::lock_guard<std::recursive_mutex> stream_lock(s->mu);
    return mtl4_detail::mtl4_stream_slot_count(s->mtl4_stream);
}
}  // namespace testing
#endif

}  // namespace metal
}  // namespace strata::gpu
