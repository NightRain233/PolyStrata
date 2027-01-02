// src/poly/engine_kv_cow.cpp - Engine KV allocation, lazy growth, CoW prefix/suffix
// branching, binding, copying, demotion/promotion, and per-card KV trimming/release.
#include "engine_internal.hpp"
#include "hip_hw_topo.hpp"
#include "cuda_hw_topo.hpp"
#include "demote_reclaim.hpp"
#include "guesses.hpp"
#include "kv_compact_helper.hpp"
#include "kv_restore_clear.hpp"
#include "phase_prof.hpp"
#include "poly_env.hpp"
#include "qwen4_metal_flat_prefill.hpp"
#include "runtime.hpp"
#include "shared_hn_scratch.hpp"
#include "strata/poly/vmm_rollback.hpp"
#include "vram_physical.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "canon_wkey.hpp"
#endif
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
using namespace engine_detail;

void* Engine::kv_alloc(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const int64_t cap_rows = opt_.kv_resident > 0 ? std::min<int64_t>(opt_.max_context, opt_.kv_resident) : opt_.max_context;
    const size_t all = (size_t) ((cap_rows + per - 1) / per) * bytes;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const size_t capacity = (size_t) ((kv_rows_for(1) + per - 1) / per) * bytes;
        void* p = dmalloc(capacity, "the initial attention cache");
        if (alloc_for_draft_ && capacity) zero_vram(p, capacity);
        Buf b;
        b.p = p;
        b.bytes = bytes;
        b.per = per;
        b.capacity = capacity;
        b.kv_cow = alloc_for_kv_cow_;
        b.draft = alloc_for_draft_;
        bufs_.push_back(b);
        return p;
    }
#endif
    void* p = nullptr;
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    size_t kv_idx = SIZE_MAX;
#endif
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    const bool win_hip_plain = vmm_ && all <= grain_;
#else
    const bool win_hip_plain = false;
#endif
    if (!vmm_ || !opt_.kv_grow || win_hip_plain) {
        p = dmalloc(all, "the attention cache");
        if (alloc_for_draft_ && all) zero_vram(p, all);
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
        k.kv_cow = alloc_for_kv_cow_;
#endif
#ifdef STRATA_VMM_EQUAL_PIECES
        // with equal pieces, a whole number of cover()'s (addresses only; at most a piece more is mapped at the whole
        // context): vmm_piece() takes the most units that divide the reservation, which for one of another size could
        // be one unit, every piece 2 MiB and a file descriptor on ROCm
        if (!pool_on_ && vmm_equal_pieces()) {
            const size_t unit = vmm_unit(grain_), piece = (size_t) ((kv_grow() + per - 1) / per) * bytes;
            vmm_reserve(k, up_to(all, up_to(std::min(piece, up_to(all, unit)), unit)));
        } else {
            vmm_reserve(k, all);
        }
#else
        vmm_reserve(k, all);
#endif
        kv_.push_back(std::move(k));
        p = (void*) kv_.back().base;
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
        kv_idx = kv_.size() - 1;
#endif
    }
    Buf b;
    b.p = p;
    b.bytes = bytes;
    b.per = per;
    b.max_rows = cap_rows;
#if defined(STRATA_GPU_METAL)
    b.capacity = all;
    b.kv_cow = alloc_for_kv_cow_;
#elif defined(STRATA_POLY_HAS_KV_COW)
    b.kv_idx = kv_idx;
    b.kv_cow = alloc_for_kv_cow_ && (kv_idx != SIZE_MAX);
#endif
    b.draft = alloc_for_draft_;
    bufs_.push_back(b);
    return p;
}

void* Engine::kv_alloc_lazy(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const size_t all = (size_t) ((opt_.max_context + per - 1) / per) * bytes;
    void* p = nullptr;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    const bool win_hip_plain = vmm_ && all <= grain_;
#else
    const bool win_hip_plain = false;
#endif
    if (!vmm_ || !opt_.kv_grow || win_hip_plain) {
        p = dmalloc(all, "the indexer pool");
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
#ifdef STRATA_VMM_EQUAL_PIECES
        if (!pool_on_ && vmm_equal_pieces()) {   // (as kv_alloc())
            const size_t unit = vmm_unit(grain_), piece = (size_t) ((kv_grow() + per - 1) / per) * bytes;
            vmm_reserve(k, up_to(all, up_to(std::min(piece, up_to(all, unit)), unit)));
        } else {
            vmm_reserve(k, all);
        }
#else
        vmm_reserve(k, all);
#endif
        kv_lazy_.push_back(std::move(k));
        p = (void*) kv_lazy_.back().base;
    }
    Buf b;
    b.p = p;
    b.bytes = bytes;
    b.per = per;
    b.max_rows = opt_.max_context;
    bufs_.push_back(b);
    return p;
}

int Engine::kv_zero_rows(const void* p, size_t row_bytes, int64_t row0, int64_t row1, const char* what,
                         int64_t* skipped_rows) {
    if (skipped_rows) *skipped_rows = 0;
    if (!p || row_bytes == 0 || row1 <= row0) return (int) cudaSuccess;
    // A buffer is passed from its own base, so a reservation matches by base; the slabs and the indexer pool all do.
    const uintptr_t a = (uintptr_t) p;
    strata::core::KvRestoreOwner owner;
    bool owned = false;
    for (int pass = 0; pass < 2 && !owned; ++pass) {
        for (const Kv& k : pass ? kv_lazy_ : kv_)
            if (k.bytes && (uintptr_t) k.base == a) {
                owner = {a, k.reserved, k.mapped, k.bytes};
                owned = true;
                break;
            }
    }
    // On Metal with metal_balanced the attention caches are plain allocations that grow in kv_rows_for() steps:
    // their real capacity is in bufs_, well below opt_.max_context until cover() grows them.
    int64_t plain_capacity_rows = -1;
#if defined(STRATA_GPU_METAL)
    for (const Buf& b : bufs_)
        if (b.per > 0 && b.p == p && b.capacity) {
            plain_capacity_rows = strata::core::kv_restore_capacity_rows(b.capacity, b.bytes);
            break;
        }
#endif
    const strata::core::KvRestoreRange r =
        strata::core::kv_restore_range(p, row_bytes, row0, row1, owned ? &owner : nullptr, plain_capacity_rows);
    if (skipped_rows) *skipped_rows = r.skipped_rows;
    for (int64_t row = r.first_row; row < r.clear_end;) {
        const int64_t n = strata::core::kv_restore_chunk_rows(r.stride, r.clear_end - row);
        const uintptr_t addr = r.base + (size_t) row * r.stride;
        const cudaError_t rc = cudaMemsetAsync((void*) addr, 0, (size_t) n * r.stride, cs(st_));
        if (rc != cudaSuccess) {
            std::fprintf(stderr,
                         "strata-poly: restore clear: %s rows [%lld,%lld) at 0x%llx: cudaMemsetAsync failed: %s\n",
                         what ? what : "cache", (long long) row, (long long) (row + n),
                         (unsigned long long) addr, cudaGetErrorString(rc));
            return (int) rc;
        }
        row += n;
    }
    return (int) cudaSuccess;
}

// kv_alloc_lazy()'s buffers hold rows for `end` (and a step ahead), like cover()'s without a ring.
void Engine::cover_lazy(int64_t end) {
    if (kv_lazy_.empty()) return;
    const int64_t rows = std::min<int64_t>(opt_.max_context, (end + kv_ahead() + kv_grow() - 1) / kv_grow() * kv_grow());
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0;
    for (const Kv& k : kv_lazy_) {
#ifdef STRATA_VMM_EQUAL_PIECES
        const size_t piece = pool_on_ ? pg_
                             : !vmm_equal_pieces()
                                 ? grain_
                                 : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, size(k),
                                             (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
        const size_t want = std::min(up_to(size(k), piece), k.reserved);
#else
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
#endif
        if (want > k.mapped) more += want - k.mapped;
    }
    if (more == 0) return;
    if (!ensure_vram_for_kv(more, /*allow_reclaim=*/true))
        throw KvFull("not enough VRAM to grow the indexer pool; existing rows are preserved");
    try {
        for (Kv& k : kv_lazy_)
            vmm_map(k, size(k), (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, "the indexer pool");
    } catch (const std::exception& e) {
        throw KvFull(e.what());
    }
}

void* Engine::seq_alloc(size_t bytes, const char* what) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    void* p = dmalloc(bytes, what);
    if (bytes) zero_vram(p, bytes);
    Buf b;
    b.p = p;
    b.bytes = bytes;
    b.per = 0;
#if defined(STRATA_GPU_METAL)
    b.capacity = bytes;
    b.kv_cow = alloc_for_kv_cow_;
#endif
    b.draft = alloc_for_draft_;
    bufs_.push_back(b);
    return p;
}

// The bound sequence's members to its place in seqs_, and the layers' launches recorded with its buffers.
void Engine::park_bound() {
    Seq& q = seqs_[(size_t) bound_];
    q.pos = pos_;
    q.draft_pos = draft_pos_;
    q.kv_rows = kv_rows_;
    q.kv_reach = kv_reach_;
    q.ahead_pos = ahead_pos_;
    q.ahead_tok = ahead_tok_;
    q.state = state_;
    q.kv = std::exchange(kv_, {});
    q.kv_lazy = std::exchange(kv_lazy_, {});
    q.bufs = std::exchange(bufs_, {});
#if defined(STRATA_POLY_HAS_KV_COW)
    q.kv_cow_pfx = std::exchange(kv_cow_pfx_, nullptr);
    q.kv_cow_pfx_len = std::exchange(kv_cow_pfx_len_, 0);
    q.kv_cow_pfx_blocks = std::exchange(kv_cow_pfx_blocks_, 0);
#endif
    q.images = std::exchange(images_, {});
    q.pos3d_map = std::exchange(pos3d_map_, {});
    q.heads.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) q.heads[il] = std::exchange(layers_[il].heads, {});
    q.passes = std::exchange(passes_, {});
    q.pass_used = std::exchange(pass_used_, {});
    q.full_eval_passes = std::exchange(full_eval_passes_, {});
    q.full_window_passes = std::exchange(full_window_passes_, {});
    full_graph_synced_ = false;
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    q.tail = std::exchange(tail_, nullptr);
    q.tail_picks = std::exchange(tail_picks_, nullptr);
    q.tail_picks_logits = std::exchange(tail_picks_logits_, nullptr);
    q.tail_topk = std::exchange(tail_topk_, nullptr);
    // The fp16 twin of the int8 caches is the sequence's too (Gemma 4's --kv int8).
    q.twin_k = std::exchange(twin_k_, {});
    q.twin_v = std::exchange(twin_v_, {});
    q.twin_mapped = std::exchange(twin_mapped_, 0);
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again, handed the buffers it was given for s in the order it asked for them.
void Engine::take_bound(int s) {
    Seq& q = seqs_[(size_t) s];
    pos_ = q.pos;
    draft_pos_ = q.draft_pos;
    kv_rows_ = q.kv_rows;
    kv_reach_ = q.kv_reach;
    ahead_pos_ = q.ahead_pos;
    ahead_tok_ = q.ahead_tok;
    state_ = q.state;
    if (draft_) hn_ = state_ + rec_dev_n_;
    kv_ = std::exchange(q.kv, {});
    kv_lazy_ = std::exchange(q.kv_lazy, {});
    bufs_ = std::exchange(q.bufs, {});
#if defined(STRATA_POLY_HAS_KV_COW)
    kv_cow_pfx_ = std::exchange(q.kv_cow_pfx, nullptr);
    kv_cow_pfx_len_ = std::exchange(q.kv_cow_pfx_len, 0);
    kv_cow_pfx_blocks_ = std::exchange(q.kv_cow_pfx_blocks, 0);
#endif
    images_ = std::exchange(q.images, {});
    ++images_set_;
    pos3d_map_ = std::exchange(q.pos3d_map, {});
    ++pos3d_set_;
    for (size_t il = 0; il < layers_.size() && il < q.heads.size(); ++il) layers_[il].heads = std::exchange(q.heads[il], {});
    passes_ = std::exchange(q.passes, {});
    pass_used_ = std::exchange(q.pass_used, {});
    full_eval_passes_ = std::exchange(q.full_eval_passes, {});
    full_window_passes_ = std::exchange(q.full_window_passes, {});
    full_graph_synced_ = false;
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    tail_ = std::exchange(q.tail, nullptr);
    tail_picks_ = std::exchange(q.tail_picks, nullptr);
    tail_picks_logits_ = std::exchange(q.tail_picks_logits, nullptr);
    tail_topk_ = std::exchange(q.tail_topk, nullptr);
    // The fp16 twin of the int8 caches (Gemma 4's --kv int8) comes back with the sequence it belongs to.
    twin_k_ = std::exchange(q.twin_k, {});
    twin_v_ = std::exchange(q.twin_v, {});
    twin_mapped_ = std::exchange(q.twin_mapped, 0);
    bound_ = s;
    again_ = 0;
    {
        TakeBoundGuard take_bound_guard(in_take_bound_);
        alloc_caches();
    }
    again_ = SIZE_MAX;
}

void Engine::hold(int s) {
    if (s == bound_) return;
    qsa_solo_decode_live_ = false;
    const int prev = bound_;
    park_bound();
    take_bound(s);
    on_bind(prev, s);
}

#if defined(STRATA_GPU_METAL)
static std::atomic<int64_t> g_metal_kv_cow_sfx_grow_override{-1};
static std::atomic<int64_t> g_metal_batch_kv_grow_override{-1};
#endif

int64_t Engine::parse_metal_kv_cow_sfx_grow_env(const char* raw) noexcept {
    if (!raw) return 0;
    auto is_ws = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
    };
    const char* s = raw;
    while (*s && is_ws(static_cast<unsigned char>(*s))) ++s;
    const char* e = s;
    while (*e) ++e;
    while (e > s && is_ws(static_cast<unsigned char>(e[-1]))) --e;
    const size_t len = size_t(e - s);
    if (len == 0) return 0;

    auto eq_ci = [&](const char* lit) noexcept {
        for (size_t i = 0; i < len; ++i) {
            unsigned char a = static_cast<unsigned char>(s[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (b == 0) return false;
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
        }
        return lit[len] == '\0';
    };
    if (eq_ci("0") || eq_ci("off") || eq_ci("false") || eq_ci("no")) return 0;
    if (eq_ci("1") || eq_ci("on") || eq_ci("true") || eq_ci("yes")) return 1024;

    int64_t val = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < '0' || c > '9') return 0;
        const int64_t digit = int64_t(c - '0');
        if (val > (INT64_MAX - digit) / 10) return 0;
        val = val * 10 + digit;
    }
    if (val <= 0) return 0;
    const int64_t clamped = std::clamp<int64_t>(val, 256, kKvGrow);
    return std::min<int64_t>(kKvGrow, ((clamped + 63) / 64) * 64);
}

void Engine::set_metal_kv_cow_sfx_grow_for_test(int64_t v) noexcept {
#if defined(STRATA_GPU_METAL)
    g_metal_kv_cow_sfx_grow_override.store(v, std::memory_order_relaxed);
#else
    (void) v;
#endif
}

int64_t Engine::metal_kv_cow_sfx_grow_step() noexcept {
#if defined(STRATA_GPU_METAL)
    const int64_t ov = g_metal_kv_cow_sfx_grow_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        if (ov == 0) return 0;
        const int64_t clamped = std::clamp<int64_t>(ov, 256, kKvGrow);
        return std::min<int64_t>(kKvGrow, ((clamped + 63) / 64) * 64);
    }
    static const int64_t env_step = parse_metal_kv_cow_sfx_grow_env(strata::poly::env::env_str("STRATA_METAL_KV_COW_SFX_GROW"));
    return env_step;
#else
    return 0;
#endif
}

int64_t Engine::parse_metal_batch_kv_grow_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    if (raw[0] < '0' || raw[0] > '9') return 0;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || v < 256 || v > kKvGrow) return 0;
    const int64_t rounded = ((int64_t) v + 255) / 256 * 256;
    return std::min<int64_t>(rounded, kKvGrow);
}

void Engine::set_metal_batch_kv_grow_for_test(int64_t v) noexcept {
#if defined(STRATA_GPU_METAL)
    g_metal_batch_kv_grow_override.store(v, std::memory_order_relaxed);
#else
    (void) v;
#endif
}

int64_t Engine::metal_batch_kv_grow_step() noexcept {
#if defined(STRATA_GPU_METAL)
    const int64_t ov = g_metal_batch_kv_grow_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        if (ov == 0) return 0;
        const int64_t clamped = std::clamp<int64_t>(ov, 256, kKvGrow);
        return std::min<int64_t>(kKvGrow, ((clamped + 255) / 256) * 256);
    }
    static const int64_t env_step = parse_metal_batch_kv_grow_env(strata::poly::env::env_str("STRATA_METAL_BATCH_KV_GROW"));
    return env_step;
#else
    return 0;
#endif
}

#if defined(STRATA_POLY_HAS_KV_COW)
int64_t Engine::seq_kv_cow_pfx_len(int s) const noexcept {
    if (s < 0 || s >= (int) seqs_.size()) return 0;
    const auto& slab = s == bound_ ? kv_cow_pfx_ : seqs_[(size_t) s].kv_cow_pfx;
    return slab ? (s == bound_ ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len) : 0;
}

int64_t Engine::seq_kv_cow_pfx_blocks(int s) const noexcept {
    if (s < 0 || s >= (int) seqs_.size()) return 0;
    const auto& slab = s == bound_ ? kv_cow_pfx_ : seqs_[(size_t) s].kv_cow_pfx;
    return slab ? (s == bound_ ? kv_cow_pfx_blocks_ : seqs_[(size_t) s].kv_cow_pfx_blocks) : 0;
}

Engine::KvCowBufView Engine::kv_cow_buf_view(int s, size_t buf_idx) const noexcept {
    KvCowBufView v{};
    if (s < 0 || s >= (int) seqs_.size()) return v;
    const std::vector<Buf>& bs = s == bound_ ? bufs_ : seqs_[(size_t) s].bufs;
    if (buf_idx >= bs.size()) return v;
    v.sfx = bs[buf_idx].p;
#if defined(STRATA_GPU_METAL)
    v.sfx_cap = bs[buf_idx].capacity;
#else
    const std::vector<Kv>& kvs = s == bound_ ? kv_ : seqs_[(size_t) s].kv;
    v.sfx_cap = bs[buf_idx].kv_idx < kvs.size() ? kvs[bs[buf_idx].kv_idx].mapped : 0;
#endif
    const auto& slab = s == bound_ ? kv_cow_pfx_ : seqs_[(size_t) s].kv_cow_pfx;
    const int64_t plen = s == bound_ ? kv_cow_pfx_len_ : seqs_[(size_t) s].kv_cow_pfx_len;
    const int64_t pblk = s == bound_ ? kv_cow_pfx_blocks_ : seqs_[(size_t) s].kv_cow_pfx_blocks;
    if (slab && plen > 0 && bs[buf_idx].kv_cow && buf_idx < slab->p.size()) {
        v.pfx = slab->p[buf_idx];
        v.pfx_len = (int32_t) plen;
        v.pfx_blocks = (int32_t) pblk;
    }
    return v;
}

#if defined(STRATA_GPU_METAL)
int64_t Engine::metal_kv_cow_sfx_rows_cap() const noexcept {
    int64_t cap = INT64_MAX;
    bool found = false;
    for (const Buf& b : bufs_) {
        if (!b.kv_cow || b.per <= 0 || b.bytes == 0) continue;
        found = true;
        const size_t slots = b.capacity / b.bytes;
        const int64_t rows = (int64_t) (slots * (size_t) b.per);
        cap = std::min(cap, rows);
    }
    return found ? cap : 0;
}

int64_t Engine::metal_kv_cow_sfx_rows_for(int64_t sfx_end, int64_t rem_ctx) const noexcept {
    if (rem_ctx <= 0) return 0;
    const int64_t step = metal_kv_cow_sfx_grow_step();
    if (step <= 0 || opt_.kv_resident > 0) {
        return std::min<int64_t>(rem_ctx, kv_rows_for(std::max<int64_t>(1, sfx_end)));
    }
    const int64_t blk = std::max<int64_t>(1, kv_cow_idx_block());
    const int64_t aligned_step = std::min<int64_t>(kKvGrow, ((step + blk - 1) / blk) * blk);
    const int64_t ahead = std::min<int64_t>(kKvAhead, std::max<int64_t>(64, aligned_step / 4));
    const int64_t need = std::max<int64_t>(1, sfx_end);
    if (need >= rem_ctx) return rem_ctx;
    const int64_t rows = ((need + ahead + aligned_step - 1) / aligned_step) * aligned_step;
    return std::min<int64_t>(rem_ctx, std::max<int64_t>(need, rows));
}

int64_t Engine::metal_all_per_rows_cap() const noexcept {
    int64_t cap = INT64_MAX;
    bool found = false;
    for (const Buf& b : bufs_) {
        if (b.per <= 0 || b.bytes == 0) continue;
        found = true;
        const size_t slots = b.capacity / b.bytes;
        const int64_t rows = (int64_t) (slots * (size_t) b.per);
        cap = std::min(cap, rows);
    }
    return found ? cap : 0;
}
#else
int64_t Engine::cuda_kv_rows_cap(bool has_cow, int64_t pfx_len) const noexcept {
    int64_t cow_sfx_cap = INT64_MAX;
    int64_t non_cow_cap = INT64_MAX;
    bool found_cow = false;
    bool found_non_cow = false;
    for (const Buf& b : bufs_) {
        if (b.per <= 0 || b.bytes == 0 || b.kv_idx >= kv_.size()) continue;
        const size_t slots = kv_[b.kv_idx].mapped / b.bytes;
        const int64_t rows = (int64_t) (slots * (size_t) b.per);
        if (has_cow && b.kv_cow) {
            found_cow = true;
            cow_sfx_cap = std::min(cow_sfx_cap, rows);
        } else {
            found_non_cow = true;
            non_cow_cap = std::min(non_cow_cap, rows);
        }
    }
    if (has_cow) {
        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - pfx_len);
        const int64_t clamped_sfx = found_cow ? std::min<int64_t>(cow_sfx_cap, rem_ctx) : 0;
        const int64_t logical = std::min<int64_t>(opt_.max_context, pfx_len + clamped_sfx);
        return found_non_cow ? std::min<int64_t>(logical, non_cow_cap) : logical;
    }
    return found_non_cow ? std::min<int64_t>(opt_.max_context, non_cow_cap) : 0;
}
#endif

void Engine::free_kv_cow_slab(PfxSlab& slab) noexcept {
#if defined(STRATA_GPU_METAL)
    try {
        if (recorded_ || !graphs_.empty() || !step_passes_.empty() || !passes_.empty() ||
            !full_eval_passes_.empty() || !full_window_passes_.empty()) {
            metal_invalidate_graphs();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: kv_cow invalidate graphs warning: %s\n", e.what());
    }
    for (void* s : {st_, up_, rs_, swap_st_, side_st_})
        if (s) (void) cudaStreamSynchronize(cs(s));
    try {
        sync_kv_stream_for_cow();
    } catch (...) {}
    for (void*& p : slab.p) {
        if (!p) continue;
        untrack_dev_alloc(p);
        const cudaError_t err = cudaFree(p);
        if (err != cudaSuccess) {
            cudaGetLastError();
            std::fprintf(stderr, "strata-poly: kv_cow free warning: %s\n", cudaGetErrorString(err));
        }
        p = nullptr;
    }
    slab.cap.clear();
    kv_cow_live_bytes_ -= std::min(kv_cow_live_bytes_, slab.bytes);
    slab.bytes = 0;
#else
    if (split_) (void) cudaSetDevice(device_);
    try {
        drop_non_indirect_recordings();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: kv_cow invalidate graphs warning: %s\n", e.what());
    }
    for (void* s : {st_, up_, rs_, swap_st_, side_st_})
        if (s) (void) cudaStreamSynchronize(cs(s));
    try {
        sync_kv_stream_for_cow();
    } catch (...) {}
    for (Kv& k : slab.vmm_kv) {
        if (!k.base) continue;
        try {
            vmm_unmap(k, 0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-poly: kv_cow unmap warning: %s\n", e.what());
            vmm_free(k);
        }
        if (k.base) {
            const CUresult r = cuMemAddressFree(k.base, k.reserved);
            if (r != CUDA_SUCCESS) {
                const char* err_s = nullptr;
                (void) cuGetErrorString(r, &err_s);
                std::fprintf(stderr, "strata-poly: kv_cow address free warning: %s\n", err_s ? err_s : "unknown error");
            }
            k.base = 0;
            k.reserved = 0;
        }
    }
    slab.vmm_kv.clear();
    for (void*& p : slab.p) p = nullptr;
    slab.cap.clear();
    kv_cow_live_bytes_ -= std::min(kv_cow_live_bytes_, slab.bytes);
    slab.bytes = 0;
#endif
}

void Engine::detach_bound_kv_cow_pfx() noexcept {
    if (!kv_cow_pfx_) return;
    std::shared_ptr<PfxSlab> slab = std::exchange(kv_cow_pfx_, nullptr);
    kv_cow_pfx_len_ = 0;
    kv_cow_pfx_blocks_ = 0;
    if (slab->seq_refs > 0) --slab->seq_refs;
    if (slab->seq_refs == 0 && slab->cache_refs == 0) {
        const auto it = kv_cow_slabs_.find(slab->id);
        if (it != kv_cow_slabs_.end() && it->second.get() == slab.get()) kv_cow_slabs_.erase(it);
        free_kv_cow_slab(*slab);
    }
}

bool Engine::attach_bound_kv_cow_pfx(const std::shared_ptr<PfxSlab>& slab,
                                     int64_t pfx_len, int64_t pfx_blocks) noexcept {
    if (kv_cow_pfx_.get() == slab.get()) {
        if (!slab) return false;
        const bool len_changed = (kv_cow_pfx_len_ != pfx_len || kv_cow_pfx_blocks_ != pfx_blocks);
        kv_cow_pfx_len_ = pfx_len;
        kv_cow_pfx_blocks_ = pfx_blocks;
        return len_changed;
    }
    detach_bound_kv_cow_pfx();
    if (slab) {
        kv_cow_pfx_ = slab;
        kv_cow_pfx_len_ = pfx_len;
        kv_cow_pfx_blocks_ = pfx_blocks;
        ++slab->seq_refs;
    }
    return true;
}

void Engine::materialize_kv_cow_slab(const std::shared_ptr<PfxSlab>& slab_in, int64_t keep_pos) {
    if (!slab_in) return;
    std::shared_ptr<PfxSlab> slab = slab_in;
    ++slab->seq_refs;
    struct SlabPinGuard {
        Engine& eng;
        std::shared_ptr<PfxSlab> s;
        void release() noexcept {
            if (!s) return;
            std::shared_ptr<PfxSlab> held = std::move(s);
            if (held->seq_refs > 0) --held->seq_refs;
            if (held->seq_refs == 0 && held->cache_refs == 0) {
                const auto it = eng.kv_cow_slabs_.find(held->id);
                if (it != eng.kv_cow_slabs_.end() && it->second.get() == held.get()) eng.kv_cow_slabs_.erase(it);
                eng.free_kv_cow_slab(*held);
            }
        }
        ~SlabPinGuard() noexcept { release(); }
    } slab_pin{*this, slab};
    keep_pos = std::clamp<int64_t>(keep_pos, 0, slab->pfx_len);
#if defined(STRATA_GPU_METAL)
    if (keep_pos == 0) {
        if (kv_cow_pfx_) {
            detach_bound_kv_cow_pfx();
            slab_pin.release();
            metal_invalidate_graphs();
            kv_rows_ = metal_all_per_rows_cap();
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        }
        return;
    }
    const int64_t alloc_rows = kv_rows_for(keep_pos);
    struct Replacement { size_t index, capacity; void* p; };
    std::vector<Replacement> next;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        if (!b.kv_cow || b.per <= 0) continue;
        if (i >= slab->p.size() || !slab->p[i])
            throw std::logic_error("materialize_kv_cow: missing prefix buffer");
        const size_t cap = size_t((alloc_rows + b.per - 1) / b.per) * b.bytes;
        next.push_back({i, cap, nullptr});
    }
    metal_sync_memory();
    sync_kv_stream_for_cow();
    const auto release_raw = [&](void* p) {
        if (!p) return;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        untrack_dev_alloc(p);
        ck(cudaFree(p), "retiring materialized Metal attention cache");
    };
    try {
        for (Replacement& r : next) {
            r.p = dmalloc(r.capacity, "materializing KV CoW prefix");
            const Buf& b = bufs_[r.index];
            const size_t copy_b = size_t((keep_pos + b.per - 1) / b.per) * b.bytes;
            if (copy_b > slab->cap[r.index] || copy_b > r.capacity)
                throw std::logic_error("materialize_kv_cow: prefix copy out of bounds");
            if (copy_b) {
                ck(cudaMemcpyAsync(r.p, slab->p[r.index], copy_b, cudaMemcpyDeviceToDevice, cs(st_)),
                   "materializing KV CoW prefix");
            }
            if (b.draft && r.capacity > copy_b) {
                zero_vram((uint8_t*) r.p + copy_b, r.capacity - copy_b);
            }
        }
        sync_st("materialize_kv_cow");
    } catch (...) {
        (void) cudaStreamSynchronize(cs(st_));
        for (const Replacement& r : next) release_raw(r.p);
        throw;
    }
    metal_invalidate_graphs();
    std::vector<void*> old_sfx;
    old_sfx.reserve(next.size());
    for (const Replacement& r : next) {
        old_sfx.push_back(bufs_[r.index].p);
        bufs_[r.index].p = r.p;
        bufs_[r.index].capacity = r.capacity;
    }
    detach_bound_kv_cow_pfx();
    slab_pin.release();
    for (void* p : old_sfx) release_raw(p);
    kv_rows_ = metal_all_per_rows_cap();
    kv_reach_ = std::max<int64_t>(kv_reach_, keep_pos);
    {
        AgainGuard guard(again_);
        alloc_caches();
    }
    on_kv_cow_changed();
#else
    OnCard here(device_, split_);
    if (keep_pos == 0) {
        if (kv_cow_pfx_) {
            detach_bound_kv_cow_pfx();
            slab_pin.release();
            drop_non_indirect_recordings();
            kv_rows_ = cuda_kv_rows_cap(false, 0);
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        }
        return;
    }
    const int64_t alloc_rows = kv_rows_for(keep_pos);
    struct FreshKv {
        size_t buf_idx = 0;
        size_t kv_idx = 0;
        size_t target_bytes = 0;
        size_t copy_bytes = 0;
        Kv kv;
    };
    std::vector<FreshKv> fresh;
    const auto release_vmm = [&](Kv& k) noexcept {
        if (!k.base) return;
        try {
            vmm_unmap(k, 0);
        } catch (...) {
            vmm_free(k);
            return;
        }
        if (k.base) {
            (void) cuMemAddressFree(k.base, k.reserved);
            k.base = 0;
            k.reserved = 0;
        }
    };
    struct FreshKvGuard {
        const decltype(release_vmm)& release;
        std::vector<FreshKv>& items;
        bool committed = false;
        ~FreshKvGuard() noexcept {
            if (committed) return;
            for (FreshKv& f : items) release(f.kv);
        }
    } fresh_guard{release_vmm, fresh};

    size_t more = 0;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        if (!b.kv_cow || b.per <= 0) continue;
        if (i >= slab->p.size() || !slab->p[i] || b.kv_idx >= kv_.size() || !kv_[b.kv_idx].base)
            throw std::logic_error("materialize_kv_cow: missing prefix or VMM buffer");
        const Kv& old_k = kv_[b.kv_idx];
        const size_t target_bytes = (size_t) ((alloc_rows + b.per - 1) / b.per) * b.bytes;
        const size_t copy_bytes = (size_t) ((keep_pos + b.per - 1) / b.per) * b.bytes;
        if (copy_bytes > slab->cap[i] || copy_bytes > old_k.reserved)
            throw std::logic_error("materialize_kv_cow: prefix copy out of bounds");
        const size_t want = std::min(up_to(target_bytes, pool_on_ ? pg_ : grain_), old_k.reserved);
        more += want;
        FreshKv f;
        f.buf_idx = i;
        f.kv_idx = b.kv_idx;
        f.target_bytes = target_bytes;
        f.copy_bytes = copy_bytes;
        fresh.push_back(std::move(f));
    }
    if (more > 0 && !ensure_vram_for_kv(more, /*allow_reclaim=*/true, bound_)) {
        throw KvFull("not enough VRAM to materialize KV CoW prefix; existing rows are preserved");
    }
    for (void* s : {st_, up_, rs_, swap_st_, side_st_})
        if (s) ck(cudaStreamSynchronize(cs(s)), "materialize_kv_cow");
    sync_kv_stream_for_cow();
    try {
        for (FreshKv& f : fresh) {
            const Buf& b = bufs_[f.buf_idx];
            const Kv& old_k = kv_[f.kv_idx];
            f.kv.bytes = old_k.bytes;
            f.kv.per = old_k.per;
            f.kv.kv_cow = true;
            try {
                vmm_reserve(f.kv, old_k.reserved);
                if (f.target_bytes > 0) {
                    vmm_map(f.kv, f.target_bytes, (size_t) ((kv_grow() + f.kv.per - 1) / f.kv.per) * f.kv.bytes,
                            "materializing KV CoW prefix");
                }
            } catch (const FatalGpuError&) {
                throw;
            } catch (const KvFull&) {
                throw;
            } catch (const std::runtime_error& e) {
                throw KvFull(e.what());
            }
            if (f.copy_bytes > f.kv.mapped)
                throw std::logic_error("materialize_kv_cow: destination mapped range smaller than copy");
            if (f.copy_bytes) {
                ck(cudaMemcpyAsync((void*) f.kv.base, slab->p[f.buf_idx], f.copy_bytes,
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "materializing KV CoW prefix");
            }
            if (b.draft && f.kv.mapped > f.copy_bytes) {
                zero_vram((uint8_t*) f.kv.base + f.copy_bytes, f.kv.mapped - f.copy_bytes);
            }
        }
        if (!fresh.empty()) sync_st("materialize_kv_cow");
    } catch (...) {
        if (st_) {
            (void) cudaStreamSynchronize(cs(st_));
            (void) cudaGetLastError();
        }
        throw;
    }
    std::vector<Kv> old_sfx;
    old_sfx.reserve(fresh.size());
    drop_non_indirect_recordings();
    size_t net_added = 0;
    for (FreshKv& f : fresh) {
        Kv& slot_kv = kv_[f.kv_idx];
        if (f.kv.mapped > slot_kv.mapped) net_added += f.kv.mapped - slot_kv.mapped;
        old_sfx.push_back(std::move(slot_kv));
        slot_kv = std::move(f.kv);
        bufs_[f.buf_idx].p = (void*) slot_kv.base;
    }
    fresh_guard.committed = true;
    detach_bound_kv_cow_pfx();
    slab_pin.release();
    for (Kv& old_k : old_sfx) release_vmm(old_k);
    if ((!pool_on_ || !pool_claimed_) && net_added > 0) {
        dxgi_reclaim_.note_alloc(net_added);
    }
    kv_rows_ = cuda_kv_rows_cap(false, 0);
    kv_reach_ = std::max<int64_t>(kv_reach_, keep_pos);
    {
        AgainGuard guard(again_);
        alloc_caches();
    }
    on_kv_cow_changed();
#endif
}

void Engine::materialize_bound_kv_cow_prefix(int64_t keep_pos) {
    if (!kv_cow_pfx_) return;
    keep_pos = std::clamp<int64_t>(keep_pos, 0, kv_cow_pfx_len_);
    materialize_kv_cow_slab(kv_cow_pfx_, keep_pos);
}

void Engine::handle_kv_cow_pos_change(int64_t pos) {
    if (!kv_cow_pfx_) return;
    if (pos <= 0) {
        detach_bound_kv_cow_pfx();
#if defined(STRATA_GPU_METAL)
        metal_invalidate_graphs();
        kv_rows_ = metal_all_per_rows_cap();
#else
        drop_non_indirect_recordings();
        kv_rows_ = cuda_kv_rows_cap(false, 0);
#endif
        {
            AgainGuard guard(again_);
            alloc_caches();
        }
        on_kv_cow_changed();
    } else if (pos < kv_cow_pfx_len_) {
        const int64_t blk = kv_cow_pfx_->idx_block;
        if (blk > 0 && (pos % blk) == 0 && pos > kv_cow_min_len()) {
            kv_cow_pfx_len_ = pos;
            kv_cow_pfx_blocks_ = pos / blk;
#if defined(STRATA_GPU_METAL)
            kv_rows_ = kv_cow_pfx_len_ + metal_kv_cow_sfx_rows_cap();
            metal_invalidate_graphs();
#else
            kv_rows_ = cuda_kv_rows_cap(true, kv_cow_pfx_len_);
            drop_non_indirect_recordings();
#endif
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        } else {
            materialize_bound_kv_cow_prefix(pos);
        }
    }
}

bool Engine::validate_kv_cow_bufs(int64_t tail_end, int64_t check_align_at) const noexcept {
#if !defined(STRATA_GPU_METAL)
    if (!vmm_ || !opt_.kv_grow) return false;
#endif
    bool any_kv_cow = false;
    for (const Buf& b : bufs_) {
        if (!b.kv_cow) continue;
        any_kv_cow = true;
        if (!b.p || b.per <= 0 || b.bytes == 0) return false;
        if (check_align_at >= 0 && (check_align_at % b.per) != 0) return false;
        const size_t need = size_t((tail_end + b.per - 1) / b.per) * b.bytes;
#if defined(STRATA_GPU_METAL)
        if (b.capacity < need) return false;
#else
        if (b.kv_idx >= kv_.size() || !kv_[b.kv_idx].base || kv_[b.kv_idx].mapped < need) return false;
#endif
    }
    return any_kv_cow;
}

std::shared_ptr<Engine::PfxSlab> Engine::init_kv_cow_slab(int64_t at, int64_t idx_blk, int64_t backing_rows) {
    std::shared_ptr<PfxSlab> slab = std::make_shared<PfxSlab>();
    slab->id = kv_cow_next_id_++;
    slab->pfx_len = at;
    slab->pfx_blocks = at / idx_blk;
    slab->backing_rows = backing_rows;
    slab->idx_block = (int32_t) idx_blk;
    slab->cache_refs = 1;
    slab->seq_refs = 1;
    slab->p.assign(bufs_.size(), nullptr);
    slab->cap.assign(bufs_.size(), 0);
#if !defined(STRATA_GPU_METAL)
    slab->vmm_kv.resize(bufs_.size());
#endif
    return slab;
}
#endif

uint64_t Engine::capture_kv_cow_prefix(int64_t at, int64_t tail_end, uint8_t* tail_dst) {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (bound_ < 0 || bound_ >= sequences() || !supports_kv_cow_prefix()) return 0;
    const int64_t idx_blk = kv_cow_idx_block();
    if (idx_blk <= 0 || at <= 0 || (at % idx_blk) != 0 || at <= kv_cow_min_len()) return 0;
    if (tail_end < at || tail_end > opt_.max_context || tail_end > pos_) return 0;

    if (kv_cow_pfx_) {
        if (at != kv_cow_pfx_len_) return 0;
        if (draft_ && draft_pos_ < tail_end) {
            zero_draft_gap(draft_pos_, tail_end);
            sync_st("capture_kv_cow");
        }
        if (tail_dst != nullptr && tail_end > at) {
            save_card_rows(at, tail_end - at, tail_dst);
        }
        if (kv_cow_pfx_->cache_refs == 0) {
            kv_cow_slabs_[kv_cow_pfx_->id] = kv_cow_pfx_;
            kv_cow_pfx_->cache_refs = 1;
        } else {
            ++kv_cow_pfx_->cache_refs;
        }
        pos_ = draft_pos_ = at;
        ahead_pos_ = -1;
        return kv_cow_pfx_->id;
    }

    if (!validate_kv_cow_bufs(tail_end, -1)) return 0;

#if defined(STRATA_GPU_METAL)
    if (draft_ && draft_pos_ < tail_end) {
        zero_draft_gap(draft_pos_, tail_end);
    }
    metal_sync_memory();
    sync_st("capture_kv_cow");
    sync_kv_stream_for_cow();
    if (tail_dst != nullptr && tail_end > at) {
        save_card_rows(at, tail_end - at, tail_dst);
    }

    std::shared_ptr<PfxSlab> slab = init_kv_cow_slab(at, idx_blk, tail_end);

    metal_invalidate_graphs();
    kv_cow_slabs_.emplace(slab->id, slab);
    for (size_t i = 0; i < bufs_.size(); ++i) {
        Buf& b = bufs_[i];
        if (!b.kv_cow) continue;
        slab->p[i] = b.p;
        slab->cap[i] = b.capacity;
        slab->bytes += b.capacity;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), b.p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        b.p = nullptr;
        b.capacity = 0;
    }
    const uint64_t slab_id = slab->id;
    kv_cow_live_bytes_ += slab->bytes;
    kv_cow_pfx_ = std::move(slab);
    kv_cow_pfx_len_ = at;
    kv_cow_pfx_blocks_ = at / idx_blk;
    kv_rows_ = at;
    kv_reach_ = at;
    pos_ = draft_pos_ = at;
    ahead_pos_ = -1;
    {
        AgainGuard guard(again_);
        alloc_caches();
    }
    on_kv_cow_changed();
    return slab_id;
#else
    OnCard here(device_, split_);
    if (draft_ && draft_pos_ < tail_end) {
        zero_draft_gap(draft_pos_, tail_end);
    }
    for (void* s : {st_, up_, rs_, swap_st_, side_st_})
        if (s) ck(cudaStreamSynchronize(cs(s)), "capture_kv_cow");
    sync_kv_stream_for_cow();
    if (tail_dst != nullptr && tail_end > at) {
        save_card_rows(at, tail_end - at, tail_dst);
    }

    struct FreshKv {
        size_t buf_idx = 0;
        size_t kv_idx = 0;
        Kv kv;
    };
    std::vector<FreshKv> fresh;
    struct FreshKvGuard {
        Engine& eng;
        std::vector<FreshKv>& items;
        bool committed = false;
        ~FreshKvGuard() noexcept {
            if (committed) return;
            for (FreshKv& f : items) {
                if (f.kv.base) eng.vmm_free(f.kv);
            }
        }
    } fresh_guard{*this, fresh};

    std::shared_ptr<PfxSlab> slab;
    try {
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.kv_cow) continue;
            const Kv& old_k = kv_[b.kv_idx];
            FreshKv f;
            f.buf_idx = i;
            f.kv_idx = b.kv_idx;
            f.kv.bytes = old_k.bytes;
            f.kv.per = old_k.per;
            f.kv.kv_cow = true;
            vmm_reserve(f.kv, old_k.reserved);
            fresh.push_back(std::move(f));
        }
        slab = init_kv_cow_slab(at, idx_blk, tail_end);
        drop_non_indirect_recordings();
        kv_cow_slabs_.emplace(slab->id, slab);
    } catch (const std::exception&) {
        if (slab) kv_cow_slabs_.erase(slab->id);
        return 0;
    }

    const uint64_t slab_id = slab->id;
    for (FreshKv& f : fresh) {
        Kv& slot_kv = kv_[f.kv_idx];
        slab->vmm_kv[f.buf_idx] = std::move(slot_kv);
        slab->p[f.buf_idx] = (void*) slab->vmm_kv[f.buf_idx].base;
        slab->cap[f.buf_idx] = slab->vmm_kv[f.buf_idx].mapped;
        slab->bytes += slab->vmm_kv[f.buf_idx].mapped;
        slot_kv = std::move(f.kv);
        bufs_[f.buf_idx].p = (void*) slot_kv.base;
    }
    fresh_guard.committed = true;
    kv_cow_live_bytes_ += slab->bytes;
    kv_cow_pfx_ = std::move(slab);
    kv_cow_pfx_len_ = at;
    kv_cow_pfx_blocks_ = at / idx_blk;
    kv_rows_ = cuda_kv_rows_cap(true, at);
    kv_reach_ = at;
    pos_ = draft_pos_ = at;
    ahead_pos_ = -1;
    {
        AgainGuard guard(again_);
        alloc_caches();
    }
    on_kv_cow_changed();
    return slab_id;
#endif
#else
    (void) at;
    (void) tail_end;
    (void) tail_dst;
    return 0;
#endif
}

bool Engine::supports_kv_cow_promote() const noexcept {
#if defined(STRATA_POLY_HAS_KV_COW) && defined(STRATA_GPU_METAL)
    return supports_kv_cow_prefix();
#else
    return false;
#endif
}

size_t Engine::kv_cow_capture_bytes(int64_t at) const noexcept {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (kv_cow_pfx_) {
#if defined(STRATA_GPU_METAL)
        const int64_t idx_blk = kv_cow_idx_block();
        if (at > kv_cow_pfx_len_ && idx_blk > 0 && (at % idx_blk) == 0) {
            size_t exact = 0;
            bool exact_ok = true;
            bool any_kv_cow = false;
            for (const Buf& b : bufs_) {
                if (!b.kv_cow) continue;
                any_kv_cow = true;
                if (b.per <= 0 || (at % b.per) != 0) {
                    exact_ok = false;
                    break;
                }
                exact += size_t(at / b.per) * b.bytes;
            }
            if (exact_ok && any_kv_cow) return exact;
        }
        size_t total = kv_cow_pfx_->bytes;
        for (const Buf& b : bufs_)
            if (b.kv_cow) total += b.capacity;
        return total;
#else
        if (!supports_kv_cow_promote()) return 0;
        const int64_t idx_blk = kv_cow_idx_block();
        const size_t align = pool_on_ ? pg_ : grain_;
        if (at > 0 && at > kv_cow_pfx_len_ && at <= opt_.max_context && idx_blk > 0 && (at % idx_blk) == 0 &&
            align > 0) {
            size_t exact = 0;
            bool exact_ok = true;
            bool any_kv_cow = false;
            for (const Buf& b : bufs_) {
                if (!b.kv_cow) continue;
                any_kv_cow = true;
                if (b.per <= 0 || (at % b.per) != 0 || b.kv_idx >= kv_.size()) {
                    exact_ok = false;
                    break;
                }
                const size_t slots = size_t(at / b.per);
                if (b.bytes > 0 && slots > SIZE_MAX / b.bytes) {
                    exact_ok = false;
                    break;
                }
                const size_t raw = slots * b.bytes;
                const size_t aligned = (raw > SIZE_MAX - (align - 1)) ? SIZE_MAX : up_to(raw, align);
                const size_t need = std::min(aligned, kv_[b.kv_idx].reserved);
                exact = (need > SIZE_MAX - exact) ? SIZE_MAX : (exact + need);
            }
            if (exact_ok && any_kv_cow) return exact;
        }
        size_t total = kv_cow_pfx_->bytes;
        for (const Buf& b : bufs_) {
            if (b.kv_cow && b.kv_idx < kv_.size()) {
                const size_t m = kv_[b.kv_idx].mapped;
                total = (m > SIZE_MAX - total) ? SIZE_MAX : (total + m);
            }
        }
        return total;
#endif
    }
    (void) at;
    size_t total = 0;
    for (const Buf& b : bufs_) {
        if (!b.kv_cow) continue;
#if defined(STRATA_GPU_METAL)
        total += b.capacity;
#else
        if (b.kv_idx < kv_.size()) total += kv_[b.kv_idx].mapped;
#endif
    }
    return total;
#else
    (void) at;
    return 0;
#endif
}

uint64_t Engine::capture_kv_cow_prefix_keep_live(int64_t at) {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (bound_ < 0 || bound_ >= sequences() || !supports_kv_cow_prefix()) return 0;
    const int64_t idx_blk = kv_cow_idx_block();
    if (idx_blk <= 0 || at <= 0 || (at % idx_blk) != 0 || at <= kv_cow_min_len()) return 0;
    if (at > pos_ || pos_ > opt_.max_context) return 0;

    const bool promoting = (kv_cow_pfx_ != nullptr);
    if (promoting) {
        if (!supports_kv_cow_promote()) return 0;
        if (kv_cow_pfx_len_ <= 0 || (kv_cow_pfx_len_ % idx_blk) != 0 || at <= kv_cow_pfx_len_) return 0;
        if (!validate_kv_cow_bufs(pos_ - kv_cow_pfx_len_, at)) return 0;
    } else {
        if (!validate_kv_cow_bufs(pos_, at)) return 0;
    }

#if defined(STRATA_GPU_METAL)
    int64_t saved_kv_rows = kv_rows_;
    int64_t saved_kv_reach = kv_reach_;
    int64_t saved_pos = pos_;
    int64_t saved_draft_pos = draft_pos_;
    int64_t saved_ahead_pos = ahead_pos_;

    struct Replacement {
        size_t index = 0;
        size_t cap = 0;
        size_t off = 0;
        size_t copy_bytes = 0;
        void* p = nullptr;
        size_t new_pfx_cap = 0;
        size_t old_pfx_bytes = 0;
        size_t add_bytes = 0;
        void* new_pfx_p = nullptr;
    };
    std::vector<Replacement> next;

    const auto release_raw = [&](void* p) noexcept {
        if (!p) return;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        untrack_dev_alloc(p);
        const cudaError_t err = cudaFree(p);
        if (err != cudaSuccess) cudaGetLastError();
    };

    std::shared_ptr<PfxSlab> slab;
    std::vector<void*> old_ptrs;
    std::vector<size_t> old_caps;
    std::optional<uint64_t> kv_pre_file_backed;
    MetalVmStats kv_pre_vm{};
    size_t kv_freed = 0;
    size_t peak_bytes = 0;
    try {
        if (draft_ && draft_pos_ < pos_) {
            zero_draft_gap(draft_pos_, pos_);
        }
        metal_sync_memory();
        sync_st("capture_kv_cow_keep_live");
        sync_kv_stream_for_cow();

        saved_kv_rows = kv_rows_;
        saved_kv_reach = kv_reach_;
        saved_pos = pos_;
        saved_draft_pos = draft_pos_;
        saved_ahead_pos = ahead_pos_;

        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - at);
        const int64_t sfx_rows = metal_kv_cow_sfx_rows_for(saved_pos - at, rem_ctx);

        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.kv_cow) continue;
            Replacement r;
            r.index = i;
            r.cap = sfx_rows > 0 ? size_t((sfx_rows + b.per - 1) / b.per) * b.bytes : 0;
            if (promoting) {
                if (i >= kv_cow_pfx_->p.size() || !kv_cow_pfx_->p[i] || i >= kv_cow_pfx_->cap.size()) return 0;
                if (b.per <= 0 || (kv_cow_pfx_len_ % b.per) != 0 || (at % b.per) != 0) return 0;
                r.old_pfx_bytes = size_t(kv_cow_pfx_len_ / b.per) * b.bytes;
                r.add_bytes = size_t((at - kv_cow_pfx_len_) / b.per) * b.bytes;
                if (r.old_pfx_bytes > kv_cow_pfx_->cap[i] || r.add_bytes > b.capacity) return 0;
                r.new_pfx_cap = r.old_pfx_bytes + r.add_bytes;
                if (saved_pos > at) {
                    r.off = r.add_bytes;
                    r.copy_bytes = size_t((saved_pos - at + b.per - 1) / b.per) * b.bytes;
                    if (r.off > b.capacity || r.copy_bytes > b.capacity - r.off || r.copy_bytes > r.cap) return 0;
                }
            } else if (saved_pos > at) {
                r.off = size_t(at / b.per) * b.bytes;
                r.copy_bytes = size_t((saved_pos - at + b.per - 1) / b.per) * b.bytes;
                if (r.off > b.capacity || r.copy_bytes > b.capacity - r.off || r.copy_bytes > r.cap) return 0;
            }
            next.push_back(r);
        }

        for (const Replacement& r : next) {
            const size_t add = (r.new_pfx_cap > SIZE_MAX - r.cap) ? SIZE_MAX : (r.new_pfx_cap + r.cap);
            peak_bytes = (add > SIZE_MAX - peak_bytes) ? SIZE_MAX : (peak_bytes + add);
        }
        if (peak_bytes > 0) {
            const auto query_headroom = [&]() -> MetalHeadroomBreakdown {
                size_t free_b = 0, total_b = 0;
                ck(cudaMemGetInfo(&free_b, &total_b), "capturing Metal KV CoW prefix");
                const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
                MetalHeadroomBreakdown hb = metal_host_headroom_breakdown(/*for_kv_admission=*/true);
                hb.vram_room = free_b > reserve ? free_b - reserve : 0;
                hb.room = std::min(hb.vram_room, hb.room);
                return hb;
            };
            MetalHeadroomBreakdown hb = query_headroom();
            if (hb.room < peak_bytes && agg_work_ != nullptr) {
                free_agg_work();
                hb = query_headroom();
            }
            bool uma_early_warn = false;
            const size_t kv_reclaim_need = metal_kv_admission_reclaim_need(hb, peak_bytes, &uma_early_warn);
            std::optional<MetalPendingFreeGuard> kv_free_guard;
            if (kv_reclaim_need > 0 && has_kv_reclaim_hook() && !in_kv_reclaim_hook_ && win_ == 0 &&
                pipeline_root().win_ == 0 && seqs_.size() > 1) {
                kv_pre_file_backed = metal_host_available();
                kv_pre_vm = metal_vm_stats();
                kv_freed = invoke_kv_reclaim_hook(kv_reclaim_need, bound_);
                if (kv_freed > 0) {
                    metal_sync_memory();
                    metal_uma_note_reclaim(/*freed_bytes=*/0, /*sync_mem=*/false);
                    const MetalPendingFreeSnapshot snap =
                        metal_compose_kv_free_pending(kv_freed, kv_pre_file_backed, kv_pre_vm);
                    kv_free_guard.emplace(metal_pending_free_, snap);
                    hb = query_headroom();
                } else if (uma_early_warn) {
                    metal_uma_note_reclaim(/*freed_bytes=*/0, /*sync_mem=*/false);
                }
            }
            std::optional<MetalPendingFreeGuard> wired_free_guard;
            const size_t evictable_cache = metal_evictable_cache_bytes();
            if (hb.room < peak_bytes && exp_ && evictable_cache > 0 && (peak_bytes - hb.room) <= evictable_cache) {
                const std::optional<uint64_t> pre_file_backed = metal_host_available();
                const MetalVmStats pre_vm = metal_vm_stats();
                const MetalPendingFreeSnapshot base_pending = metal_effective_pending_free();
                const size_t before_cache = metal_cache_bytes_;
                const size_t min_cut = metal_cache_bytes_ > kMetalShrinkHysteresisBytes ? kMetalShrinkHysteresisBytes : 0;
                const size_t budget_target = metal_compute_target_cache_bytes(/*for_runtime_mind=*/true);
                const size_t target =
                    compute_metal_cover_shrink_target(metal_cache_bytes_, hb.room, peak_bytes, min_cut, budget_target);
                metal_resize_cache(target);
                const auto update_wired_pending = [&]() {
                    const size_t cache_freed = before_cache > metal_cache_bytes_ ? before_cache - metal_cache_bytes_ : 0;
                    if (cache_freed == 0) return;
                    const MetalPendingFreeSnapshot snap = metal_compose_pending_free_snapshot(
                        base_pending, cache_freed, /*pageable_freed_bytes=*/0, pre_file_backed, pre_vm);
                    if (!wired_free_guard) {
                        wired_free_guard.emplace(metal_pending_free_, snap);
                    } else {
                        metal_pending_free_ = snap;
                    }
                };
                update_wired_pending();
                hb = query_headroom();
                for (int tries = 0; tries < 4 && hb.room < peak_bytes &&
                                    (peak_bytes - hb.room) <= metal_cache_bytes_ && metal_cache_bytes_ > 0;
                     ++tries) {
                    const size_t prev = metal_cache_bytes_;
                    const size_t need_more = peak_bytes - hb.room;
                    const size_t next_target = prev > need_more ? prev - need_more : 0;
                    metal_resize_cache(next_target);
                    if (metal_cache_bytes_ >= prev) break;
                    update_wired_pending();
                    hb = query_headroom();
                }
                metal_refresh_vm_baseline();
                metal_last_shrink_ms_ = metal_now_ms();
            }
            wired_free_guard.reset();
            kv_free_guard.reset();
            if (hb.room < peak_bytes) {
                if (kv_freed > 0) metal_uma_account_kv_alloc(kv_freed, 0, kv_pre_file_backed, kv_pre_vm);
                return 0;
            }
        }

        slab = init_kv_cow_slab(at, idx_blk, promoting ? at : saved_pos);
        old_ptrs.reserve(next.size());
        old_caps.reserve(next.size());
        for (const Replacement& r : next) {
            old_ptrs.push_back(bufs_[r.index].p);
            old_caps.push_back(bufs_[r.index].capacity);
        }
        kv_cow_slabs_.reserve(kv_cow_slabs_.size() + 1);
        for (Replacement& r : next) {
            const Buf& b = bufs_[r.index];
            if (promoting) {
                r.new_pfx_p = dmalloc(r.new_pfx_cap, "promoting KV CoW prefix");
                if (r.old_pfx_bytes > 0) {
                    ck(cudaMemcpyAsync(r.new_pfx_p, kv_cow_pfx_->p[r.index], r.old_pfx_bytes,
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "promoting KV CoW prefix");
                }
                if (r.add_bytes > 0) {
                    ck(cudaMemcpyAsync((uint8_t*) r.new_pfx_p + r.old_pfx_bytes, b.p, r.add_bytes,
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "promoting KV CoW prefix");
                }
            }
            if (r.cap == 0) continue;
            r.p = dmalloc(r.cap, "capturing KV CoW suffix");
            if (r.copy_bytes > 0) {
                ck(cudaMemcpyAsync(r.p, (const uint8_t*) b.p + r.off, r.copy_bytes,
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "capturing KV CoW suffix");
            }
            if (b.draft && r.cap > r.copy_bytes) {
                zero_vram((uint8_t*) r.p + r.copy_bytes, r.cap - r.copy_bytes);
            }
        }
        if (!next.empty()) sync_st("capture_kv_cow_keep_live");
    } catch (const std::exception&) {
        (void) cudaStreamSynchronize(cs(st_));
        for (const Replacement& r : next) {
            release_raw(r.p);
            release_raw(r.new_pfx_p);
        }
        if (kv_freed > 0) metal_uma_account_kv_alloc(kv_freed, 0, kv_pre_file_backed, kv_pre_vm);
        kv_rows_ = saved_kv_rows;
        kv_reach_ = saved_kv_reach;
        pos_ = saved_pos;
        draft_pos_ = saved_draft_pos;
        ahead_pos_ = saved_ahead_pos;
        return 0;
    }

    const uint64_t slab_id = slab->id;
    bool bytes_added = false;
    std::shared_ptr<PfxSlab> old_pfx = kv_cow_pfx_;
    const int64_t old_pfx_len = kv_cow_pfx_len_;
    const int64_t old_pfx_blocks = kv_cow_pfx_blocks_;
    try {
        metal_invalidate_graphs();
        kv_cow_slabs_.emplace(slab_id, slab);
        for (size_t k = 0; k < next.size(); ++k) {
            const Replacement& r = next[k];
            Buf& b = bufs_[r.index];
            if (promoting) {
                slab->p[r.index] = r.new_pfx_p;
                slab->cap[r.index] = r.new_pfx_cap;
                slab->bytes += r.new_pfx_cap;
                const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), r.new_pfx_p);
                if (it != dev_allocs_.end()) dev_allocs_.erase(it);
            } else {
                slab->p[r.index] = b.p;
                slab->cap[r.index] = b.capacity;
                slab->bytes += b.capacity;
                const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), b.p);
                if (it != dev_allocs_.end()) dev_allocs_.erase(it);
            }
            b.p = r.p;
            b.capacity = r.cap;
        }
        kv_cow_pfx_ = slab;
        kv_cow_pfx_len_ = at;
        kv_cow_pfx_blocks_ = at / idx_blk;
        // Clamp against saved_kv_rows so non-kv_cow buffers (e.g. idx_pool) remain bounded by kv_rows_.
        kv_rows_ = std::min<int64_t>(saved_kv_rows, kv_cow_pfx_len_ + metal_kv_cow_sfx_rows_cap());
        kv_reach_ = saved_kv_reach;
        pos_ = saved_pos;
        draft_pos_ = saved_draft_pos;
        // A cached lookahead draft row at ahead_pos_ >= saved_pos was not copied into the suffix buffer.
        ahead_pos_ = (draft_ && saved_ahead_pos >= saved_pos) ? -1 : saved_ahead_pos;
        {
            AgainGuard guard(again_);
            alloc_caches();
        }
        kv_cow_live_bytes_ += slab->bytes;
        bytes_added = true;
        on_kv_cow_changed();
        size_t net_cow_alloc = peak_bytes;
        if (promoting) {
            size_t retired_bytes = 0;
            if (old_pfx) {
                if (old_pfx->seq_refs > 0) --old_pfx->seq_refs;
                if (old_pfx->seq_refs == 0 && old_pfx->cache_refs == 0) {
                    retired_bytes = metal_sat_add_sz(retired_bytes, old_pfx->bytes);
                    const auto it = kv_cow_slabs_.find(old_pfx->id);
                    if (it != kv_cow_slabs_.end() && it->second.get() == old_pfx.get()) kv_cow_slabs_.erase(it);
                    free_kv_cow_slab(*old_pfx);
                }
            }
            for (size_t k = 0; k < old_ptrs.size(); ++k) {
                retired_bytes = metal_sat_add_sz(retired_bytes, old_caps[k]);
                release_raw(old_ptrs[k]);
            }
            net_cow_alloc = metal_sat_sub_sz(peak_bytes, retired_bytes);
        }
        metal_uma_account_kv_alloc(kv_freed, net_cow_alloc, kv_pre_file_backed, kv_pre_vm);
        return slab_id;
    } catch (const std::exception&) {
        kv_cow_slabs_.erase(slab_id);
        kv_cow_pfx_ = old_pfx;
        kv_cow_pfx_len_ = old_pfx_len;
        kv_cow_pfx_blocks_ = old_pfx_blocks;
        if (bytes_added) {
            kv_cow_live_bytes_ -= std::min(kv_cow_live_bytes_, slab->bytes);
        }
        for (size_t k = 0; k < next.size(); ++k) {
            const size_t i = next[k].index;
            bufs_[i].p = old_ptrs[k];
            bufs_[i].capacity = old_caps[k];
            slab->p[i] = nullptr;
            slab->cap[i] = 0;
            if (!promoting && old_ptrs[k] &&
                std::find(dev_allocs_.begin(), dev_allocs_.end(), old_ptrs[k]) == dev_allocs_.end()) {
                dev_allocs_.push_back(old_ptrs[k]);
            }
        }
        slab->bytes = 0;
        kv_rows_ = saved_kv_rows;
        kv_reach_ = saved_kv_reach;
        pos_ = saved_pos;
        draft_pos_ = saved_draft_pos;
        ahead_pos_ = saved_ahead_pos;
        try {
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        } catch (...) {
            std::terminate();
        }
        for (const Replacement& r : next) {
            release_raw(r.p);
            release_raw(r.new_pfx_p);
        }
        if (kv_freed > 0) metal_uma_account_kv_alloc(kv_freed, 0, kv_pre_file_backed, kv_pre_vm);
        return 0;
    }
#else
    OnCard here(device_, split_);
    const int orig_bound = bound_;
    const std::shared_ptr<PfxSlab> orig_pfx = kv_cow_pfx_;
    const int64_t orig_pfx_len = kv_cow_pfx_len_;
    const int64_t orig_pfx_blocks = kv_cow_pfx_blocks_;
    int64_t saved_kv_rows = kv_rows_;
    int64_t saved_kv_reach = kv_reach_;
    int64_t saved_pos = pos_;
    int64_t saved_draft_pos = draft_pos_;
    int64_t saved_ahead_pos = ahead_pos_;

    struct FreshKv {
        size_t buf_idx = 0;
        size_t kv_idx = 0;
        size_t map_bytes = 0;
        size_t off = 0;
        size_t copy_bytes = 0;
        size_t old_pfx_bytes = 0;
        size_t add_bytes = 0;
        size_t new_pfx_map_bytes = 0;
        Kv kv;
        Kv new_pfx_kv;
    };
    std::vector<FreshKv> fresh;

    const auto release_fresh = [&](Kv& k) noexcept {
        if (!k.base) return;
        try {
            vmm_unmap(k, 0);
        } catch (...) {
            vmm_free(k);
            return;
        }
        if (k.base) {
            (void) cuMemAddressFree(k.base, k.reserved);
            k.base = 0;
            k.reserved = 0;
        }
    };

    std::shared_ptr<PfxSlab> slab;
    try {
        if (draft_ && draft_pos_ < pos_) {
            zero_draft_gap(draft_pos_, pos_);
        }
        for (void* s : {st_, up_, rs_, swap_st_, side_st_})
            if (s) ck(cudaStreamSynchronize(cs(s)), "capture_kv_cow_keep_live");
        sync_kv_stream_for_cow();

        if (bound_ != orig_bound) return 0;
        if (promoting) {
            if (kv_cow_pfx_.get() != orig_pfx.get() || kv_cow_pfx_len_ != orig_pfx_len ||
                kv_cow_pfx_blocks_ != orig_pfx_blocks)
                return 0;
        } else if (kv_cow_pfx_) {
            return 0;
        }

        saved_kv_rows = kv_rows_;
        saved_kv_reach = kv_reach_;
        saved_pos = pos_;
        saved_draft_pos = draft_pos_;
        saved_ahead_pos = ahead_pos_;
        if (at > saved_pos || saved_pos > opt_.max_context) return 0;

        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - at);
        const int64_t sfx_rows = (saved_pos > at && rem_ctx > 0)
            ? std::min<int64_t>(rem_ctx, kv_rows_for(saved_pos - at))
            : 0;
        const size_t align = pool_on_ ? pg_ : grain_;
        if (align == 0) return 0;
        const auto align_need = [&](size_t raw, size_t reserved) -> size_t {
            const size_t aligned = (raw > SIZE_MAX - (align - 1)) ? SIZE_MAX : up_to(raw, align);
            return std::min(aligned, reserved);
        };

        size_t more = 0;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.kv_cow) continue;
            if (b.kv_idx >= kv_.size() || !kv_[b.kv_idx].base || b.per <= 0) return 0;
            const Kv& old_k = kv_[b.kv_idx];
            FreshKv f;
            f.buf_idx = i;
            f.kv_idx = b.kv_idx;
            if (sfx_rows > 0) {
                const size_t sfx_slots = size_t((sfx_rows + b.per - 1) / b.per);
                if (b.bytes > 0 && sfx_slots > SIZE_MAX / b.bytes) return 0;
                f.map_bytes = sfx_slots * b.bytes;
            }
            if (promoting) {
                if (i >= kv_cow_pfx_->p.size() || !kv_cow_pfx_->p[i] || i >= kv_cow_pfx_->cap.size()) return 0;
                if ((kv_cow_pfx_len_ % b.per) != 0 || (at % b.per) != 0) return 0;
                const size_t old_slots = size_t(kv_cow_pfx_len_ / b.per);
                const size_t add_slots = size_t((at - kv_cow_pfx_len_) / b.per);
                if (b.bytes > 0 && (old_slots > SIZE_MAX / b.bytes || add_slots > SIZE_MAX / b.bytes)) return 0;
                f.old_pfx_bytes = old_slots * b.bytes;
                f.add_bytes = add_slots * b.bytes;
                if (f.old_pfx_bytes > SIZE_MAX - f.add_bytes) return 0;
                f.new_pfx_map_bytes = f.old_pfx_bytes + f.add_bytes;
                if (f.old_pfx_bytes > kv_cow_pfx_->cap[i] || f.add_bytes > old_k.mapped ||
                    f.new_pfx_map_bytes > old_k.reserved)
                    return 0;
                if (saved_pos > at) {
                    f.off = f.add_bytes;
                    const size_t copy_slots = size_t((saved_pos - at + b.per - 1) / b.per);
                    if (b.bytes > 0 && copy_slots > SIZE_MAX / b.bytes) return 0;
                    f.copy_bytes = copy_slots * b.bytes;
                    if (f.off > old_k.mapped || f.copy_bytes > old_k.mapped - f.off || f.copy_bytes > f.map_bytes)
                        return 0;
                }
                if (f.new_pfx_map_bytes > 0) {
                    const size_t need = align_need(f.new_pfx_map_bytes, old_k.reserved);
                    more = (need > SIZE_MAX - more) ? SIZE_MAX : (more + need);
                }
            } else if (saved_pos > at) {
                const size_t off_slots = size_t(at / b.per);
                const size_t copy_slots = size_t((saved_pos - at + b.per - 1) / b.per);
                if (b.bytes > 0 && (off_slots > SIZE_MAX / b.bytes || copy_slots > SIZE_MAX / b.bytes)) return 0;
                f.off = off_slots * b.bytes;
                f.copy_bytes = copy_slots * b.bytes;
                if (f.off > old_k.mapped || f.copy_bytes > old_k.mapped - f.off || f.copy_bytes > f.map_bytes)
                    return 0;
            }
            if (f.map_bytes > 0) {
                if (f.map_bytes > old_k.reserved) return 0;
                const size_t need = align_need(f.map_bytes, old_k.reserved);
                more = (need > SIZE_MAX - more) ? SIZE_MAX : (more + need);
            }
            fresh.push_back(std::move(f));
        }

        if (more > 0 && !ensure_vram_for_kv(more, /*allow_reclaim=*/true, bound_)) return 0;
        if (bound_ != orig_bound) return 0;
        if (promoting) {
            if (kv_cow_pfx_.get() != orig_pfx.get() || kv_cow_pfx_len_ != orig_pfx_len ||
                kv_cow_pfx_blocks_ != orig_pfx_blocks || pos_ != saved_pos)
                return 0;
            for (const FreshKv& f : fresh) {
                if (f.buf_idx >= bufs_.size() || !bufs_[f.buf_idx].kv_cow || bufs_[f.buf_idx].kv_idx != f.kv_idx ||
                    f.kv_idx >= kv_.size() || kv_[f.kv_idx].base == 0 || f.buf_idx >= kv_cow_pfx_->p.size() ||
                    kv_cow_pfx_->p[f.buf_idx] == nullptr || f.buf_idx >= kv_cow_pfx_->cap.size() ||
                    f.old_pfx_bytes > kv_cow_pfx_->cap[f.buf_idx] || f.add_bytes > kv_[f.kv_idx].mapped ||
                    f.new_pfx_map_bytes > kv_[f.kv_idx].reserved || f.map_bytes > kv_[f.kv_idx].reserved)
                    return 0;
                if (f.copy_bytes > 0 &&
                    (f.off > kv_[f.kv_idx].mapped || f.copy_bytes > kv_[f.kv_idx].mapped - f.off))
                    return 0;
            }
        } else {
            if (kv_cow_pfx_ || pos_ != saved_pos) return 0;
            for (const FreshKv& f : fresh) {
                if (f.buf_idx >= bufs_.size() || !bufs_[f.buf_idx].kv_cow || bufs_[f.buf_idx].kv_idx != f.kv_idx ||
                    f.kv_idx >= kv_.size() || kv_[f.kv_idx].base == 0 || f.map_bytes > kv_[f.kv_idx].reserved)
                    return 0;
                if (f.copy_bytes > 0 &&
                    (f.off > kv_[f.kv_idx].mapped || f.copy_bytes > kv_[f.kv_idx].mapped - f.off))
                    return 0;
            }
        }

        slab = init_kv_cow_slab(at, idx_blk, promoting ? at : saved_pos);
        kv_cow_slabs_.reserve(kv_cow_slabs_.size() + 1);

        bool any_gpu_work = false;
        for (FreshKv& f : fresh) {
            const Buf& b = bufs_[f.buf_idx];
            const Kv& old_k = kv_[f.kv_idx];
            const size_t piece = (size_t) ((kv_grow() + old_k.per - 1) / old_k.per) * old_k.bytes;
            if (promoting) {
                f.new_pfx_kv.bytes = old_k.bytes;
                f.new_pfx_kv.per = old_k.per;
                f.new_pfx_kv.kv_cow = true;
                vmm_reserve(f.new_pfx_kv, old_k.reserved);
                if (f.new_pfx_map_bytes > 0) {
                    vmm_map(f.new_pfx_kv, f.new_pfx_map_bytes, piece, "promoting KV CoW prefix");
                    if (f.old_pfx_bytes > 0) {
                        ck(cudaMemcpyAsync((void*) f.new_pfx_kv.base, kv_cow_pfx_->p[f.buf_idx], f.old_pfx_bytes,
                                           cudaMemcpyDeviceToDevice, cs(st_)),
                           "promoting KV CoW prefix");
                        any_gpu_work = true;
                    }
                    if (f.add_bytes > 0) {
                        ck(cudaMemcpyAsync((uint8_t*) f.new_pfx_kv.base + f.old_pfx_bytes, (const void*) old_k.base,
                                           f.add_bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                           "promoting KV CoW prefix");
                        any_gpu_work = true;
                    }
                    if (b.draft && f.new_pfx_kv.mapped > f.new_pfx_map_bytes) {
                        zero_vram((uint8_t*) f.new_pfx_kv.base + f.new_pfx_map_bytes,
                                  f.new_pfx_kv.mapped - f.new_pfx_map_bytes);
                        any_gpu_work = true;
                    }
                }
            }
            f.kv.bytes = old_k.bytes;
            f.kv.per = old_k.per;
            f.kv.kv_cow = true;
            vmm_reserve(f.kv, old_k.reserved);
            if (f.map_bytes > 0) {
                vmm_map(f.kv, f.map_bytes, piece, "capturing KV CoW suffix");
                if (f.copy_bytes > 0) {
                    ck(cudaMemcpyAsync((void*) f.kv.base, (const uint8_t*) old_k.base + f.off, f.copy_bytes,
                                       cudaMemcpyDeviceToDevice, cs(st_)),
                       "capturing KV CoW suffix");
                    any_gpu_work = true;
                }
                if (b.draft && f.kv.mapped > f.copy_bytes) {
                    zero_vram((uint8_t*) f.kv.base + f.copy_bytes, f.kv.mapped - f.copy_bytes);
                    any_gpu_work = true;
                }
            }
        }
        if (any_gpu_work) sync_st("capture_kv_cow_keep_live");
    } catch (const std::exception&) {
        if (st_) {
            (void) cudaStreamSynchronize(cs(st_));
            (void) cudaGetLastError();
        }
        for (FreshKv& f : fresh) {
            release_fresh(f.kv);
            release_fresh(f.new_pfx_kv);
        }
        return 0;
    }

    const uint64_t slab_id = slab->id;
    bool swapped = false;
    bool bytes_added = false;
    std::shared_ptr<PfxSlab> old_pfx = kv_cow_pfx_;
    const int64_t old_pfx_len = kv_cow_pfx_len_;
    const int64_t old_pfx_blocks = kv_cow_pfx_blocks_;
    std::vector<Kv> old_sfx_kvs;
    try {
        if (promoting) old_sfx_kvs.reserve(fresh.size());
        drop_non_indirect_recordings();
        size_t added = 0;
        size_t old_sfx_mapped = 0;
        for (FreshKv& f : fresh) {
            Kv& slot_kv = kv_[f.kv_idx];
            if (promoting) {
                added += f.new_pfx_kv.mapped + f.kv.mapped;
                old_sfx_mapped += slot_kv.mapped;
                slab->vmm_kv[f.buf_idx] = std::move(f.new_pfx_kv);
                slab->p[f.buf_idx] = (void*) slab->vmm_kv[f.buf_idx].base;
                slab->cap[f.buf_idx] = slab->vmm_kv[f.buf_idx].mapped;
                slab->bytes += slab->vmm_kv[f.buf_idx].mapped;
                old_sfx_kvs.push_back(std::move(slot_kv));
                slot_kv = std::move(f.kv);
                bufs_[f.buf_idx].p = (void*) slot_kv.base;
            } else {
                added += f.kv.mapped;
                slab->vmm_kv[f.buf_idx] = std::move(slot_kv);
                slab->p[f.buf_idx] = (void*) slab->vmm_kv[f.buf_idx].base;
                slab->cap[f.buf_idx] = slab->vmm_kv[f.buf_idx].mapped;
                slab->bytes += slab->vmm_kv[f.buf_idx].mapped;
                slot_kv = std::move(f.kv);
                bufs_[f.buf_idx].p = (void*) slot_kv.base;
            }
        }
        swapped = true;
        kv_cow_slabs_.emplace(slab_id, slab);
        kv_cow_pfx_ = slab;
        kv_cow_pfx_len_ = at;
        kv_cow_pfx_blocks_ = at / idx_blk;
        kv_rows_ = cuda_kv_rows_cap(true, at);
        kv_reach_ = saved_kv_reach;
        pos_ = saved_pos;
        draft_pos_ = saved_draft_pos;
        ahead_pos_ = (draft_ && saved_ahead_pos >= saved_pos) ? -1 : saved_ahead_pos;
        {
            AgainGuard guard(again_);
            alloc_caches();
        }
        kv_cow_live_bytes_ += slab->bytes;
        bytes_added = true;
        on_kv_cow_changed();
        size_t freed_vram = 0;
        if (promoting) {
            if (old_pfx) {
                if (old_pfx->seq_refs > 0) --old_pfx->seq_refs;
                if (old_pfx->seq_refs == 0 && old_pfx->cache_refs == 0) {
                    const auto it = kv_cow_slabs_.find(old_pfx->id);
                    if (it != kv_cow_slabs_.end() && it->second.get() == old_pfx.get()) kv_cow_slabs_.erase(it);
                    freed_vram += old_pfx->bytes;
                    free_kv_cow_slab(*old_pfx);
                }
            }
            for (Kv& old_k : old_sfx_kvs) release_fresh(old_k);
            freed_vram += old_sfx_mapped;
        }
        const size_t os_freed = pool_on_ ? 0 : freed_vram;
        if ((!pool_on_ || !pool_claimed_) && added > os_freed) {
            dxgi_reclaim_.note_alloc(added - os_freed);
        }
        return slab_id;
    } catch (const std::exception&) {
        kv_cow_slabs_.erase(slab_id);
        kv_cow_pfx_ = old_pfx;
        kv_cow_pfx_len_ = old_pfx_len;
        kv_cow_pfx_blocks_ = old_pfx_blocks;
        if (bytes_added) {
            kv_cow_live_bytes_ -= std::min(kv_cow_live_bytes_, slab->bytes);
        }
        if (swapped) {
            for (size_t k = 0; k < fresh.size(); ++k) {
                FreshKv& f = fresh[k];
                Kv& slot_kv = kv_[f.kv_idx];
                f.kv = std::move(slot_kv);
                if (promoting) {
                    f.new_pfx_kv = std::move(slab->vmm_kv[f.buf_idx]);
                    slot_kv = std::move(old_sfx_kvs[k]);
                } else {
                    slot_kv = std::move(slab->vmm_kv[f.buf_idx]);
                }
                bufs_[f.buf_idx].p = (void*) slot_kv.base;
                slab->p[f.buf_idx] = nullptr;
                slab->cap[f.buf_idx] = 0;
            }
            slab->bytes = 0;
        }
        kv_rows_ = saved_kv_rows;
        kv_reach_ = saved_kv_reach;
        pos_ = saved_pos;
        draft_pos_ = saved_draft_pos;
        ahead_pos_ = saved_ahead_pos;
        try {
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        } catch (...) {
            std::terminate();
        }
        for (FreshKv& f : fresh) {
            release_fresh(f.kv);
            release_fresh(f.new_pfx_kv);
        }
        return 0;
    }
#endif
#else
    (void) at;
    return 0;
#endif
}

bool Engine::mount_kv_cow_prefix(uint64_t id, int64_t len) {
#if defined(STRATA_POLY_HAS_KV_COW)
    const auto it = kv_cow_slabs_.find(id);
    if (it == kv_cow_slabs_.end() || !it->second) return false;
    std::shared_ptr<PfxSlab> slab = it->second;
    if (len < 0) len = slab->pfx_len;
    if (len > slab->pfx_len) return false;
    if (len == 0) {
        if (kv_cow_pfx_) {
            detach_bound_kv_cow_pfx();
#if defined(STRATA_GPU_METAL)
            metal_invalidate_graphs();
            kv_rows_ = metal_all_per_rows_cap();
#else
            drop_non_indirect_recordings();
            kv_rows_ = cuda_kv_rows_cap(false, 0);
#endif
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        }
        return true;
    }
    if (len < slab->pfx_len &&
        (slab->idx_block <= 0 || (len % slab->idx_block) != 0 || len <= kv_cow_min_len())) {
        materialize_kv_cow_slab(slab, len);
        return true;
    }
    const bool changed = attach_bound_kv_cow_pfx(slab, len, len / slab->idx_block);
#if defined(STRATA_GPU_METAL)
    kv_rows_ = kv_cow_pfx_len_ + metal_kv_cow_sfx_rows_cap();
#else
    kv_rows_ = cuda_kv_rows_cap(true, kv_cow_pfx_len_);
#endif
    kv_reach_ = std::max<int64_t>(kv_reach_, len);
    if (changed) {
#if defined(STRATA_GPU_METAL)
        metal_invalidate_graphs();
#else
        drop_non_indirect_recordings();
#endif
        {
            AgainGuard guard(again_);
            alloc_caches();
        }
        on_kv_cow_changed();
    }
    return true;
#else
    (void) id;
    (void) len;
    return false;
#endif
}

bool Engine::has_kv_cow_prefix(uint64_t id) const {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (id == 0) return false;
    const auto it = kv_cow_slabs_.find(id);
    return it != kv_cow_slabs_.end() && it->second && it->second->cache_refs > 0;
#else
    (void) id;
    return false;
#endif
}

size_t Engine::kv_cow_prefix_bytes(uint64_t id) const {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (id == 0) return 0;
    const auto it = kv_cow_slabs_.find(id);
    return (it != kv_cow_slabs_.end() && it->second) ? it->second->bytes : 0;
#else
    (void) id;
    return 0;
#endif
}

size_t Engine::kv_cow_total_prefix_bytes() const {
#if defined(STRATA_POLY_HAS_KV_COW)
    return kv_cow_live_bytes_;
#else
    return 0;
#endif
}

bool Engine::retain_kv_cow_prefix(uint64_t id) noexcept {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (id == 0) return false;
    const auto it = kv_cow_slabs_.find(id);
    if (it == kv_cow_slabs_.end() || !it->second) return false;
    ++it->second->cache_refs;
    return true;
#else
    (void) id;
    return false;
#endif
}

void Engine::release_kv_cow_prefix(uint64_t id) noexcept {
#if defined(STRATA_POLY_HAS_KV_COW)
    if (id == 0) return;
    const auto it = kv_cow_slabs_.find(id);
    if (it == kv_cow_slabs_.end() || !it->second) return;
    std::shared_ptr<PfxSlab> slab = it->second;
    if (slab->cache_refs > 0) --slab->cache_refs;
    if (slab->cache_refs == 0) {
        kv_cow_slabs_.erase(it);
        if (slab->seq_refs == 0) free_kv_cow_slab(*slab);
    }
#else
    (void) id;
#endif
}

uint64_t Engine::kv_cow_bound_id() const noexcept {
#if defined(STRATA_POLY_HAS_KV_COW)
    return kv_cow_pfx_ ? kv_cow_pfx_->id : 0;
#else
    return 0;
#endif
}

int64_t Engine::kv_cow_bound_len() const noexcept {
#if defined(STRATA_POLY_HAS_KV_COW)
    return kv_cow_pfx_ ? kv_cow_pfx_len_ : 0;
#else
    return 0;
#endif
}

void Engine::abandon_pending() {
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    step_seqs_.clear();
    step_rows_.clear();
    step_snap_idx_.clear();
    step_first_.clear();
    step_pos0_.clear();
    step_multi_ro_verify_ = false;
    step_multi_has_mtp_ = false;
    step_bmtp_ro_verify_ = false;
    step_bmtp_ro_tok_.clear();
    step_tok_.clear();
    step_win_tok_off_.clear();
    step_win_pos0_.clear();
    step_win_ro_verify_ = false;
    step_win_ro_verify_tree_ = false;
    step_win_ro_verify_tree16_ = false;
    step_win_ro_verify_tree16_linear_ = false;
    step_trees_.clear();
    step_trees16_.clear();
    step_batch_seqs_.clear();
    step_batch_rows_.clear();
    step_batch_first_.clear();
    step_batch_tok_.clear();
    step_batch_pos0_.clear();
    step_batch_pad_.clear();
    win_ = 0;
    win_ro_verify_ = false;
    win_tree_verify_ = false;
    win_tree16_verify_ = false;
    tree16_request_allowed_ = true;
    burst_n_ = 0;
    burst_ro_verify_ = false;
    burst_extra_.clear();
    snap_ovf_guard_.clear();
    step_topk_ = false;
    eval_topk_ = false;
    topk_active_ = false;
    eval_topk_active_ = false;
    {
        OnCard here(device_, split_);
        flush_pending_arch_state();
    }
    on_abandon_step();
    if (next_) next_->abandon_pending();
}

void Engine::bind(int s) {
    if (s < 0 || s >= (int) seqs_.size()) throw std::logic_error("bind: no such sequence");
    if (win_ > 0) throw std::logic_error("bind: a window's tokens are not kept yet");
    hold(s);
    if (next_) next_->bind(s);
}

// The buffers of the two sequences were asked for in the same order with the same sizes.  Of a growing one the rows
// before the position are copied, of another one all of it.
void Engine::copy_seq(int from, int to, int64_t max_rows) {
    if (from < 0 || from >= sequences() || to < 0 || to >= sequences()) throw std::logic_error("copy_seq: no such sequence");
    if (win_ > 0) throw std::logic_error("copy_seq: a window's tokens are not kept yet");
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_ && from != to);
    if (from != to) {
        discard_solo_tree16_presubmit();
        full_graph_synced_ = false;
#if defined(STRATA_GPU_METAL)
        st_host_srcs_idle_ = false;
#endif
        OnCard here(device_, split_);
        flush_pending_arch_state();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        prof_scope.attach_stream(cs(st_));
#endif
        const int home = bound_;
        struct RestoreBound {
            Engine& e;
            int home;
            ~RestoreBound() {
                if (e.bound_ != home) {
                    try { e.hold(home); } catch (...) {}
                }
            }
        } restore_bound{*this, home};
        hold(from);
        const int64_t src_pos = pos_;
        const int64_t pos = (max_rows >= 0 && max_rows < src_pos) ? max_rows : src_pos;
        if (!pass_ && next_ && split_elastic_ && pos > 0) {
            for (Engine* e = this; e; e = e->next_.get()) {
                OnCard c(e->device_, e->split_);
                e->hold(to);
            }
            try {
                cover_all(pos);
            } catch (...) {
                for (Engine* e = this; e; e = e->next_.get()) {
                    OnCard c(e->device_, e->split_);
                    e->hold(home);
                }
                throw;
            }
            for (Engine* e = this; e; e = e->next_.get()) {
                OnCard c(e->device_, e->split_);
                e->hold(home);
            }
            hold(from);
        }
        const int64_t draft_pos = std::min(draft_pos_, pos);
        const std::vector<Image> images = images_;
        Pos3dMap src_pos3d = pos3d_map_;
        if (pos < src_pos && !src_pos3d.empty()) src_pos3d.truncate(pos);
#if defined(STRATA_POLY_HAS_KV_COW)
        const std::shared_ptr<PfxSlab> src_pfx = kv_cow_pfx_;
        const int64_t src_pfx_len = kv_cow_pfx_len_;
        const int64_t src_pfx_blocks = kv_cow_pfx_blocks_;
#endif
        hold(to);
#if defined(STRATA_POLY_HAS_KV_COW)
        if (attach_bound_kv_cow_pfx(src_pfx, src_pfx_len, src_pfx_blocks)) {
#if defined(STRATA_GPU_METAL)
            metal_invalidate_graphs();
            kv_rows_ = kv_cow_pfx_ ? (kv_cow_pfx_len_ + metal_kv_cow_sfx_rows_cap()) : metal_all_per_rows_cap();
#else
            drop_non_indirect_recordings();
            kv_rows_ = cuda_kv_rows_cap(kv_cow_pfx_ != nullptr, kv_cow_pfx_len_);
#endif
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
            on_kv_cow_changed();
        }
#endif
        if (pos > 0) {
            cover_pages(pos);   // paged BasinKV: copy_from() shares the cold blocks
            on_cover(pos);      // pre-ensure destination host-KV mirror chunks before mutating `to`
        }
        // Re-fetch source pointers after cover_pages() in case kv_reclaim_hook_ touched sibling buffers.
        if (seqs_[(size_t) from].pos < pos)
            throw KvFull("copy_seq: source sequence was evicted during KV growth");
        const std::vector<Buf>& src = seqs_[(size_t) from].bufs;
        const float* state = seqs_[(size_t) from].state;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            size_t bytes = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
            if (src_pfx && b.kv_cow && b.per > 0) {
                const int64_t sfx_rows = std::max<int64_t>(0, pos - src_pfx_len);
                bytes = sfx_rows > 0 ? (size_t) ((sfx_rows + b.per - 1) / b.per) * b.bytes : 0;
            } else
#endif
            {
                const int64_t copy_rows = (b.max_rows > 0) ? std::min<int64_t>(pos, b.max_rows) : pos;
                bytes = b.per ? (size_t) ((copy_rows + b.per - 1) / b.per) * b.bytes : b.bytes;
            }
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        }
        ck(cudaMemcpyAsync(state_, state, state_dev_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        sync_st("copy_seq");
        pos_ = pos;
        draft_pos_ = draft_pos;
        images_ = images;
        ++images_set_;
        pos3d_map_ = std::move(src_pos3d);
        ++pos3d_set_;
        ahead_pos_ = -1;
        on_copy_seq(from, to);
        if (draft_ && draft_pos_ < pos_) {
            heal_draft_gap();
            sync_st("copy_seq");
        }
        hold(home);
    }
    if (next_) next_->copy_seq(from, to, max_rows);
}

bool Engine::metal_copy_seq_batch_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_COPY_SEQ_BATCH");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().copy_seq_batch;
#else
    return false;
#endif
}

bool Engine::metal_copy_seq_df2_batch_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_COPY_SEQ_DF2_BATCH");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().copy_seq_df2_batch;
#else
    return false;
#endif
}

bool Engine::parse_cuda_copy_seq_batch_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

bool Engine::cuda_copy_seq_batch_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return false;
#else
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_COPY_SEQ_BATCH"))
        return parse_cuda_copy_seq_batch_env(v);
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    return cuda_detail::active_cuda_tier_defaults().cuda_copy_seq_batch;
#else
    return false;
#endif
#endif
}

double Engine::default_dcut_min_slope() const noexcept {
#if defined(STRATA_POLY_HIP_F16_WMMA)
    constexpr int kMaxHipDevs = 64;
    static std::atomic<int> cached_milli[kMaxHipDevs] = {};
    const int dev = (device_ >= 0 && device_ < kMaxHipDevs) ? device_ : 0;
    const int hit = cached_milli[dev].load(std::memory_order_relaxed);
    if (hit > 0) return static_cast<double>(hit) / 1000.0;
    hip_detail::HipHwTopo topo{};
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        topo.arch = hip_detail::parse_gcn_arch_name(p.gcnArchName);
        topo.cu_count = p.multiProcessorCount;
        topo.wave_size = p.warpSize;
        topo.is_integrated = (p.integrated != 0);
    } else {
        (void) cudaGetLastError();
    }
#if defined(_WIN32)
    topo.is_windows = true;
    topo.is_wddm = true;
#endif
    const double slope = hip_detail::resolve_hip_tier_defaults(topo, hip_detail::HipTierContext{},
                                                               hip_detail::hip_autotune_enabled())
                             .dcut_min_slope;
    const int milli = std::max(1, static_cast<int>(slope * 1000.0 + 0.5));
    cached_milli[dev].store(milli, std::memory_order_relaxed);
    return static_cast<double>(milli) / 1000.0;
#elif !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(GGML_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    return cuda_detail::resolve_cuda_default_dcut_min_slope(cuda_detail::active_cuda_tier_defaults(),
                                                            cuda_detail::cuda_autotune_enabled());
#else
    return 0.16;
#endif
}

bool Engine::default_suffix_draft() const noexcept {
#if defined(STRATA_USE_HIP)
    static std::atomic<int> cached[64]{};
    const int dev = (device_ >= 0 && device_ < 64) ? device_ : 0;
    const int hit = cached[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit > 0;
    hip_detail::HipHwTopo topo{};
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        topo.arch = hip_detail::parse_gcn_arch_name(p.gcnArchName);
        topo.cu_count = p.multiProcessorCount;
        topo.wave_size = p.warpSize;
        topo.is_integrated = (p.integrated != 0);
    } else {
        (void) cudaGetLastError();
    }
#if defined(_WIN32)
    topo.is_windows = true;
    topo.is_wddm = true;
#endif
    const bool allow = hip_detail::resolve_hip_tier_defaults(topo, hip_detail::HipTierContext{},
                                                             hip_detail::hip_autotune_enabled())
                           .suffix_draft_default;
    cached[dev].store(allow ? 1 : -1, std::memory_order_relaxed);
    return allow;
#else
    return true;
#endif
}

float Engine::auto_dflash2_conf_cut() const noexcept {
    const int tot = total_experts();
    const bool all_resident = (tot == 0) || (cached_experts() >= tot);
#if defined(STRATA_GPU_METAL)
    const auto& topo = metal_detail::hw_topo();
    const int gpu_cores = topo.gpu_cores;
    const bool is_apple10 = topo.is_apple10;
#else
    const int gpu_cores = 0;
    const bool is_apple10 = false;
#endif
    return resolve_df2_conf_cut_auto(gpu_cores, all_resident, is_apple10);
}

float Engine::effective_dflash2_conf_cut() const noexcept {
    float mode = opt_.dflash2_conf_cut;
    if (mode == -2.f) {
        const char* raw = strata::poly::env::env_str("STRATA_POLY_DF2_CONF_CUT");
        bool valid = true;
        mode = parse_df2_conf_cut_env(raw, &valid);
        if (!valid) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-poly: ignoring invalid STRATA_POLY_DF2_CONF_CUT='%s' "
                             "(expected auto|on|off|0 or float in (0, 1]); defaulting to off\n",
                             raw ? raw : "");
            }
            return 0.f;
        }
    }
    if (mode == -1.f) return auto_dflash2_conf_cut();
    if (!std::isfinite(mode) || mode <= 0.f) return 0.f;
    return std::min(mode, 1.f);
}

void Engine::copy_seq_many(int from, const std::vector<int>& dsts) {
    if (dsts.empty()) return;
    if ((!metal_copy_seq_batch_enabled() && !metal_copy_seq_df2_batch_enabled() && !cuda_copy_seq_batch_enabled()) ||
        dsts.size() <= 1 || next_ != nullptr || basinkv_paged()) {
        for (int to : dsts) copy_seq(from, to);
        return;
    }
    if (from < 0 || from >= sequences()) throw std::logic_error("copy_seq_many: no such source sequence");
    if (win_ > 0) throw std::logic_error("copy_seq_many: a window's tokens are not kept yet");
    std::vector<int> clean_dsts;
    clean_dsts.reserve(dsts.size());
    for (int to : dsts) {
        if (to < 0 || to >= sequences()) throw std::logic_error("copy_seq_many: no such destination sequence");
        if (to == from) continue;
        if (std::find(clean_dsts.begin(), clean_dsts.end(), to) != clean_dsts.end())
            throw std::logic_error("copy_seq_many: duplicate destination sequence");
        clean_dsts.push_back(to);
    }
    if (clean_dsts.empty()) return;
    if (clean_dsts.size() == 1) {
        copy_seq(from, clean_dsts[0]);
        return;
    }
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);

    discard_solo_tree16_presubmit();
    full_graph_synced_ = false;
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
#endif
    OnCard here(device_, split_);
    flush_pending_arch_state();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    prof_scope.attach_stream(cs(st_));
#endif
    const int home = bound_;
    struct RestoreBound {
        Engine& e;
        int home;
        ~RestoreBound() {
            if (e.bound_ != home) {
                try { e.hold(home); } catch (...) {}
            }
        }
    } restore_bound{*this, home};

    hold(from);
    const int64_t pos = pos_;
    const int64_t draft_pos = draft_pos_;
    const std::vector<Image> images = images_;
    const Pos3dMap src_pos3d = pos3d_map_;
#if defined(STRATA_POLY_HAS_KV_COW)
    const std::shared_ptr<PfxSlab> src_pfx = kv_cow_pfx_;
    const int64_t src_pfx_len = kv_cow_pfx_len_;
    const int64_t src_pfx_blocks = kv_cow_pfx_blocks_;
#endif

    // Protect source and all destinations from kv_reclaim_hook_ eviction while Pass 1 maps KV/suffix pages.
    std::vector<int> protect_seqs;
    protect_seqs.reserve(1 + clean_dsts.size());
    protect_seqs.push_back(from);
    protect_seqs.insert(protect_seqs.end(), clean_dsts.begin(), clean_dsts.end());
    ActiveProtectScope active_protect(pipeline_root(), protect_seqs.data(), (int) protect_seqs.size());

    // Pass 1: Attach/detach KV CoW prefix slabs and pre-reserve KV/sfx pages before any GPU D2D copies.
#if defined(STRATA_POLY_HAS_KV_COW)
    bool any_pfx_changed = false;
    struct CowNotifyGuard {
        Engine& eng;
        bool& dirty;
        ~CowNotifyGuard() noexcept {
            if (!dirty) return;
            dirty = false;
            try { eng.on_kv_cow_changed(); } catch (...) {}
        }
    } cow_notify{*this, any_pfx_changed};
    for (int to : clean_dsts) {
        hold(to);
        if (attach_bound_kv_cow_pfx(src_pfx, src_pfx_len, src_pfx_blocks)) {
            if (!any_pfx_changed) {
#if defined(STRATA_GPU_METAL)
                metal_invalidate_graphs();
#else
                drop_non_indirect_recordings();
#endif
                any_pfx_changed = true;
            }
#if defined(STRATA_GPU_METAL)
            kv_rows_ = kv_cow_pfx_ ? (kv_cow_pfx_len_ + metal_kv_cow_sfx_rows_cap()) : metal_all_per_rows_cap();
#else
            kv_rows_ = cuda_kv_rows_cap(kv_cow_pfx_ != nullptr, kv_cow_pfx_len_);
#endif
            {
                AgainGuard guard(again_);
                alloc_caches();
            }
        }
        if (pos > 0) {
            cover_pages(pos);
            on_cover(pos);
        }
    }
    if (any_pfx_changed) {
        any_pfx_changed = false;
        on_kv_cow_changed();
    }
#else
    if (pos > 0) {
        for (int to : clean_dsts) {
            hold(to);
            cover_pages(pos);
            on_cover(pos);   // pre-ensure destination host-KV mirror chunks before Pass 2/3 mutations
        }
    }
#endif

    // Pass 2: Enqueue all src -> dst KV/buf/state D2D copies asynchronously on st_ with ONE final sync_st().
    hold(from);
    if (pos_ < pos) throw KvFull("copy_seq_many: source sequence was evicted during KV growth");
#if defined(STRATA_POLY_HAS_KV_COW)
    if (kv_cow_pfx_.get() != src_pfx.get() || kv_cow_pfx_len_ != src_pfx_len)
        throw KvFull("copy_seq_many: source KV CoW binding changed during KV growth");
#endif
    const std::vector<Buf> src = bufs_;
    const float* state = state_;
    for (int to : clean_dsts) {
        hold(to);
#if defined(STRATA_GPU_METAL)
        const bool kv_grow_active = opt_.metal_balanced && opt_.kv_grow;
#else
        const bool kv_grow_active = !kv_.empty() && opt_.kv_resident <= 0;
#endif
        if (pos > 0 && kv_grow_active && kv_rows_ < pos)
            throw KvFull("copy_seq_many: destination sequence was evicted during KV growth");
#if defined(STRATA_POLY_HAS_KV_COW)
        if (kv_cow_pfx_.get() != src_pfx.get() || kv_cow_pfx_len_ != src_pfx_len)
            throw KvFull("copy_seq_many: destination KV CoW binding changed during KV growth");
#endif
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            size_t bytes = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
            if (src_pfx && b.kv_cow && b.per > 0) {
                const int64_t sfx_rows = std::max<int64_t>(0, pos - src_pfx_len);
                bytes = sfx_rows > 0 ? (size_t) ((sfx_rows + b.per - 1) / b.per) * b.bytes : 0;
            } else
#endif
            {
                const int64_t copy_rows = (b.max_rows > 0) ? std::min<int64_t>(pos, b.max_rows) : pos;
                bytes = b.per ? (size_t) ((copy_rows + b.per - 1) / b.per) * b.bytes : b.bytes;
            }
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq_many");
        }
        ck(cudaMemcpyAsync(state_, state, state_dev_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq_many");
    }
    sync_st("copy_seq_many");

    // Pass 3: Finalize host metadata and architecture hooks for every destination.
    bool any_healed = false;
    if (metal_copy_seq_df2_batch_enabled()) {
        for (int to : clean_dsts) {
            hold(to);
            pos_ = pos;
            draft_pos_ = draft_pos;
            images_ = images;
            ++images_set_;
            pos3d_map_ = src_pos3d;
            ++pos3d_set_;
            ahead_pos_ = -1;
        }
        on_copy_seq_many(from, clean_dsts);
        for (int to : clean_dsts) {
            hold(to);
            if (draft_ && draft_pos_ < pos_) {
                heal_draft_gap();
                any_healed = true;
            }
        }
    } else {
        for (int to : clean_dsts) {
            hold(to);
            pos_ = pos;
            draft_pos_ = draft_pos;
            images_ = images;
            ++images_set_;
            pos3d_map_ = src_pos3d;
            ++pos3d_set_;
            ahead_pos_ = -1;
            on_copy_seq(from, to);
            if (draft_ && draft_pos_ < pos_) {
                heal_draft_gap();
                any_healed = true;
            }
        }
    }
    if (any_healed) sync_st("copy_seq_many");
    hold(home);
}

// The attention caches' VRAM for the rows below `end`: rows kv_grow() at a time, kv_ahead() more for the answer to go
// on.  The expert cache gives it up (shrink_cache()), as if the rows had been there when it was filled: the
// reserve stays for what is recorded later.  A quarter of the reserve stays free whatever else took VRAM since
// (mind_vram()).
void Engine::cover_pages(int64_t end) {
    const MapOnly pages(map_only_);
    cover(end);
}

void Engine::prepare_prompt_kv(int64_t end) {
#if defined(STRATA_GPU_METAL)
    if (!opt_.metal_balanced || !opt_.kv_grow) return;
    if (end <= 0 || end > opt_.max_context) return;
    OnCard here(device_, split_);
    if (try_begin_metal_hk_flat_prefill(end)) return;
    if (end <= kv_rows_) return;
    cover_pages(end);
#else
    (void) end;
#endif
}

// --kv-block-stage-above reads a prompt with the whole attention cache in VRAM.  Where the card cannot map more of it, the cache is
// cut here (the rows read so far go to the pinned RAM) and the rest of the prompt is read through the ring and the block cache:
// slower, but a prompt as long as the pinned RAM holds is read.  A call starts here, so every row before pos_ is complete.
void Engine::cover(int64_t end) {
    if (kv_staged_ && !kv_demoted_ && !kv_promoting_ && pos_ > 0 && opt_.kv_stage_above > 0 &&
        pos_ >= opt_.kv_stage_above && end > kv_rows_ && !kv_.empty()) {
        const int64_t target_whole_rows = kv_rows_for(end);
        if (kv_stage_resident_ > 0 && target_whole_rows > kv_stage_resident_) {
            if (should_proactive_demote_on_resident_overflow(demote_reclaim_, kv_demote_skipped_, kv_staged_,
                                                             kv_demoted_, kv_promoting_, pos_, target_whole_rows,
                                                             kv_stage_resident_)) {
                std::fprintf(stderr,
                             "strata-poly: proactive demote_kv at %lld tokens (generation target %lld rows > "
                             "resident %d)\n",
                             (long long) pos_, (long long) target_whole_rows, kv_stage_resident_);
                try {
                    demote_kv(/*force=*/true);
                } catch (const KvFull&) {
                    // Fall through to cover_rows() and its reactive demote/rollback path if demotion could not fit yet.
                }
            } else {
                const size_t more = kv_bytes_needed_for(end);
                if (more > 0) {
                    size_t eff_need = more;
                    size_t avail_free = more;
                    if (pool_on_ && pool_claimed_) {
                        avail_free = vpool_bytes();
                    } else {
                        const VramBudgetConfig cfg = vram_budget_config();
                        const size_t have_pool = pool_on_ ? vpool_bytes() : 0;
                        const size_t from_pool = std::min(have_pool, more);
                        VramBudgetSnapshot snap = query_vram_snapshot(more - from_pool, /*force=*/true);
                        if (pool_on_) snap.vpool_bytes = have_pool - from_pool;
                        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
                        if (!dec.can_cover_need) {
                            const size_t deficit =
                                (size_t) std::min<uint64_t>(dec.shrink_target_bytes, (uint64_t) SIZE_MAX);
                            eff_need = std::max(more, deficit);
                            avail_free = eff_need > deficit ? (eff_need - deficit) : 0;
                        }
                    }
                    if (should_proactive_demote_kv(pos_, target_whole_rows, kv_stage_resident_, opt_.kv_stage_above,
                                                   eff_need, avail_free, expert_cache_bytes(),
                                                   /*min_free_headroom_bytes=*/0)) {
                        std::fprintf(stderr,
                                     "strata-poly: proactive demote_kv at %lld tokens (need %zu MiB for %lld rows > "
                                     "resident %d, free=%zu MiB, experts=%zu MiB)\n",
                                     (long long) pos_, eff_need >> 20, (long long) target_whole_rows, kv_stage_resident_,
                                     avail_free >> 20, expert_cache_bytes() >> 20);
                        try {
                            demote_kv(/*force=*/true);
                        } catch (const KvFull&) {
                            // Fall through to cover_rows() and its reactive demote/rollback path if demotion could not fit yet.
                        }
                    }
                }
            }
        }
    }
    try {
        cover_rows(end);
    } catch (const KvFull& e) {
        if (!should_reactive_demote_on_kvfull(kv_staged_, kv_demoted_, kv_promoting_, pos_, kv_rows_for(end),
                                              kv_stage_resident_, load_rows_hi_, demote_reclaim_)) {
            throw;
        }
        std::fprintf(stderr, "strata-poly: %s; cutting the attention cache at %lld tokens and reading on through the ring\n",
                     e.what(), (long long) pos_);
        demote_kv(/*force=*/true);
        cover_rows(end);
    }
}

size_t Engine::kv_unmapped_bytes(int64_t rows) {
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0;
    for (const Kv& k : kv_) {
#ifdef STRATA_VMM_EQUAL_PIECES
        // what vmm_map() maps: with equal pieces, whole pieces
        const size_t piece = pool_on_ ? pg_
                             : !vmm_equal_pieces()
                                 ? grain_
                                 : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, size(k),
                                             (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
        const size_t want = std::min(up_to(size(k), piece), k.reserved);
#else
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
#endif
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
    }
    return more;
}

size_t Engine::kv_bytes_needed_for(int64_t end) const {
    if (kv_.empty() || end <= kv_rows_) return 0;
    if (opt_.kv_resident > 0 && kv_rows_ >= opt_.kv_resident && !metal_hk_flat_prefill_active_) return 0;
    const int64_t rows = kv_rows_for(end);
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    const bool has_cow = (kv_cow_pfx_ != nullptr);
    const int64_t pfx_len = has_cow ? kv_cow_pfx_len_ : 0;
    const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - pfx_len);
    const int64_t sfx_rows = (has_cow && end > pfx_len && rem_ctx > 0)
        ? std::min<int64_t>(rem_ctx, kv_rows_for(end - pfx_len))
        : 0;
    const auto size = [rows, has_cow, sfx_rows](const Kv& k) -> size_t {
        if (has_cow && k.kv_cow) {
            return sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0;
        }
        return (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
    };
#else
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
#endif
    size_t more = 0;
    for (const Kv& k : kv_) {
        const size_t sz = size(k);
#ifdef STRATA_VMM_EQUAL_PIECES
        // what vmm_map() below maps: with equal pieces, whole pieces
        const size_t piece = pool_on_ ? pg_
                             : !vmm_equal_pieces()
                                 ? grain_
                                 : vmm_piece(k.reserved, k.pieces.empty() ? 0 : k.pieces.front().second, sz,
                                             (size_t) ((kv_grow() + k.per - 1) / k.per) * k.bytes, vmm_unit(grain_));
        const size_t want = sz ? std::min(up_to(sz, piece), k.reserved) : 0;
#else
        const size_t want = sz ? std::min(up_to(sz, pool_on_ ? pg_ : grain_), k.reserved) : 0;
#endif
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
    }
    return more;
}

void Engine::cover_rows(int64_t end) {
    if (opt_.basinkv_pool_mib != 0 && !in_step_ && !map_only_ && end > pos_ && bound_ >= 0) {
        // Paged BasinKV: prefill, solo decode and row loads promise their cold blocks before writing any.
        const int seq = bound_;
        const int tokens = (int) std::min<int64_t>(end - pos_, INT32_MAX);
        reserve_cold_all_with_reclaim(&seq, &tokens, 1, bound_);
    }
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        metal_cover(end);
        return;
    }
#endif
    kv_reach_ = std::max(kv_reach_, end);
    cover_lazy(end);
    if (kv_.empty() || end <= kv_rows_ ||
        (opt_.kv_resident > 0 && kv_rows_ >= opt_.kv_resident && !metal_hk_flat_prefill_active_)) {
        if (!map_only_) on_cover(end);
        return;
    }
    const int64_t rows = kv_rows_for(end);
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    const bool has_cow = (kv_cow_pfx_ != nullptr);
    const int64_t pfx_len = has_cow ? kv_cow_pfx_len_ : 0;
    const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - pfx_len);
    const int64_t sfx_rows = (has_cow && end > pfx_len && rem_ctx > 0)
        ? std::min<int64_t>(rem_ctx, kv_rows_for(end - pfx_len))
        : 0;
    const auto size = [rows, has_cow, sfx_rows](const Kv& k) -> size_t {
        if (has_cow && k.kv_cow) {
            return sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0;
        }
        return (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
    };
#else
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
#endif
    const size_t more = kv_bytes_needed_for(end);
    if (more > 0 && !ensure_vram_for_kv(more, /*allow_reclaim=*/true)) {
        char why[256];
        std::snprintf(why, sizeof why,
                      "not enough VRAM to grow the attention cache to %lld rows (%zu MiB more; the pool holds %zu MiB, the expert "
                      "cache %zu MiB, the attention rows %zu MiB); existing rows are preserved",
                      (long long) rows, more >> 20, vpool_bytes() >> 20, expert_cache_bytes() >> 20, total_kv_mapped_bytes() >> 20);
        throw KvFull(why);
    }
    // Map atomically across all KV tensors in pieces of kv_grow() rows; roll back on failure and throw KvFull.
    std::vector<size_t> prev_mapped;
    prev_mapped.reserve(kv_.size());
    for (const Kv& k : kv_) prev_mapped.push_back(k.mapped);
    try {
        map_ranges_with_rollback(
            kv_.size(), prev_mapped,
            [&](size_t i) {
                const size_t sz = size(kv_[i]);
                if (sz > kv_[i].mapped) {
                    vmm_map(kv_[i], sz, (size_t) ((kv_grow() + kv_[i].per - 1) / kv_[i].per) * kv_[i].bytes,
                            "the attention cache");
                }
            },
            [&]() {
                if (st_) {
                    (void) cudaStreamSynchronize(cs(st_));
                    (void) cudaGetLastError();
                }
            },
            [&](size_t i, size_t prev) {
                if (kv_[i].mapped > prev) vmm_unmap(kv_[i], prev);
            });
    } catch (const std::exception& e) {
        throw KvFull(e.what());
    }
    if (!pool_on_ || !pool_claimed_) {
        size_t added = 0;
        for (size_t i = 0; i < kv_.size(); ++i) {
            if (kv_[i].mapped > prev_mapped[i]) added += kv_[i].mapped - prev_mapped[i];
        }
        dxgi_reclaim_.note_alloc(added);
    }
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    kv_rows_ = has_cow ? cuda_kv_rows_cap(true, pfx_len) : rows;
#else
    kv_rows_ = rows;
#endif
    if (!map_only_) on_cover(end);
}

int64_t Engine::kv_rows_for(int64_t end) const {
#if defined(STRATA_GPU_METAL)
    if (metal_hk_flat_prefill_active_) {
        const int64_t resident = std::min<int64_t>(opt_.max_context, opt_.kv_resident);
        return std::max<int64_t>(resident,
                                 metal_hk_flat_prefill_target_rows(end, kv_grow(), opt_.max_context));
    }
#endif
    int64_t cap = opt_.max_context;
    if (opt_.kv_resident > 0) cap = std::min<int64_t>(cap, opt_.kv_resident);
    // --kv-block-cache: the cache's rows follow the ring's and any slot may be written at any time, so map them all at once
    if (opt_.kv_resident > 0 && opt_.kv_block_cache > 0) return cap;
    return std::min<int64_t>(cap, (end + kv_ahead() + kv_grow() - 1) / kv_grow() * kv_grow());
}

// The smaller steps of batch slots are for cover(), which maps more pages of a reservation.  metal_cover() copies the
// sequence's caches into new buffers and drops every recording, and where memory is short it cuts the expert cache
// and reads it in again, or ends the step's answers (KvFull): a slot that starts at 1,024 rows grows in the middle
// of the answer to a 900-token prompt.  On Metal the slots keep kKvGrow's steps by default, as poly.10's did; opt-in
// STRATA_METAL_BATCH_KV_GROW ([256, 4096], rounded up to a multiple of 256) overrides the step when --batch > 0.
int64_t Engine::kv_grow() const {
#if defined(STRATA_GPU_METAL)
    if (opt_.batch > 0) {
        const int64_t g = metal_batch_kv_grow_step();
        if (g > 0) return g;
    }
    return kKvGrow;
#else
    return opt_.batch > 0 ? kKvGrowBatch : kKvGrow;
#endif
}

int64_t Engine::kv_ahead() const {
#if defined(STRATA_GPU_METAL)
    if (opt_.batch > 0) {
        const int64_t g = metal_batch_kv_grow_step();
        if (g > 0) return std::min<int64_t>(kKvAhead, g / 4);
    }
    return kKvAhead;
#else
    return opt_.batch > 0 ? kKvAheadBatch : kKvAhead;
#endif
}

void Engine::drop_all_recordings() {
#if !defined(STRATA_GPU_METAL)
    finish_async_loan_return(true);
    ck(cudaDeviceSynchronize(), "dropping the recordings");
    for (void* g : graphs_) {
        phase_prof_unregister_graph_work(g);
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a recording");
    }
    graphs_.clear();
    clear_arch_graphs();
    for (Layer& l : layers_) {
        l.heads.clear(); l.shared.clear(); l.tail.clear(); l.card_moe.clear(); l.rows_heads.clear();
        l.rows_tails.clear();
        l.card = -1;
    }
    passes_.clear();
    pass_used_.clear();
    full_eval_passes_.clear();
    full_window_passes_.clear();
    step_passes_.clear();
    step_wkey_hits_.clear();
    step_used_.clear();   // (destroyed with graphs_ above)
#if defined(STRATA_USE_HIP)
    hip_draft_graphs_.clear();
#endif
    rec_made_.clear();
    tail_ = tail_picks_ = tail_picks_logits_ = tail_topk_ = nullptr;
    for (Seq& q : seqs_) {
        q.heads.clear(); q.passes.clear(); q.pass_used.clear(); q.full_eval_passes.clear();
        q.full_window_passes.clear(); q.tail = q.tail_picks = q.tail_picks_logits = q.tail_topk = nullptr;
    }
    recorded_ = false;
    full_graph_synced_ = false;
#endif
}

void Engine::drop_non_indirect_recordings() {
    drop_non_indirect_recordings_impl(/*state_baking_only=*/false);
}

void Engine::drop_state_baking_recordings() {
    drop_non_indirect_recordings_impl(/*state_baking_only=*/true);
}

void Engine::drop_non_indirect_recordings_impl(bool state_baking_only) {
#if defined(STRATA_GPU_SYCL)
    (void) state_baking_only;
    drop_all_recordings();
#elif !defined(STRATA_GPU_METAL)
    std::vector<void*> preserved;
    size_t preserved_step_entries = 0;
    for (const auto& [k, g] : step_passes_) {
        if (poly::is_indirect_step_wkey(k)) {
            ++preserved_step_entries;
            if (g) preserved.push_back(g);
        }
    }
    std::sort(preserved.begin(), preserved.end());
    preserved.erase(std::unique(preserved.begin(), preserved.end()), preserved.end());

    const auto is_preserved = [&](void* g) noexcept {
        return std::binary_search(preserved.begin(), preserved.end(), g);
    };

    bool graphs_all_preserved = (graphs_.size() == preserved.size());
    if (graphs_all_preserved) {
        for (void* g : graphs_) {
            if (!is_preserved(g)) {
                graphs_all_preserved = false;
                break;
            }
        }
    }

    const size_t arch_cnt = state_baking_only ? arch_state_graph_count() : arch_graph_count();
    bool has_non_indirect = !graphs_all_preserved || (arch_cnt > 0) ||
                            !passes_.empty() || !pass_used_.empty() ||
                            !full_eval_passes_.empty() || !full_window_passes_.empty() ||
                            tail_ != nullptr || tail_picks_ != nullptr ||
                            tail_picks_logits_ != nullptr || tail_topk_ != nullptr ||
#if defined(STRATA_USE_HIP)
                            !hip_draft_graphs_.empty() ||
#endif
                            (step_passes_.size() != preserved_step_entries);
    if (!has_non_indirect) {
        for (const Layer& l : layers_) {
            if (!l.heads.empty() || !l.shared.empty() || !l.tail.empty() ||
                !l.card_moe.empty() || !l.rows_heads.empty() || !l.rows_tails.empty()) {
                has_non_indirect = true;
                break;
            }
        }
    }
    if (!has_non_indirect) {
        for (const Seq& q : seqs_) {
            if (!q.heads.empty() || !q.passes.empty() || !q.pass_used.empty() ||
                !q.full_eval_passes.empty() || !q.full_window_passes.empty() ||
                q.tail != nullptr || q.tail_picks != nullptr ||
                q.tail_picks_logits != nullptr || q.tail_topk != nullptr) {
                has_non_indirect = true;
                break;
            }
        }
    }
    if (!has_non_indirect) {
        full_graph_synced_ = false;
        return;
    }

    finish_async_loan_return(true);
    ck(cudaDeviceSynchronize(), state_baking_only ? "dropping state-baking recordings" : "dropping non-indirect recordings");
    std::vector<void*> kept_graphs;
    kept_graphs.reserve(preserved.size());
    for (void* g : graphs_) {
        if (is_preserved(g)) {
            kept_graphs.push_back(g);
        } else {
            phase_prof_unregister_graph_work(g);
            ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "a recording");
        }
    }
    graphs_ = std::move(kept_graphs);
    if (state_baking_only) clear_arch_state_graphs();
    else clear_arch_graphs();
    for (Layer& l : layers_) {
        l.heads.clear();
        l.shared.clear();
        l.tail.clear();
        l.card_moe.clear();
        l.rows_heads.clear();
        l.rows_tails.clear();
        if (preserved.empty()) l.card = -1;
    }
    passes_.clear();
    pass_used_.clear();
    full_eval_passes_.clear();
    full_window_passes_.clear();
#if defined(STRATA_USE_HIP)
    hip_draft_graphs_.clear();
#endif
    for (auto it = step_passes_.begin(); it != step_passes_.end();) {
        if (poly::is_indirect_step_wkey(it->first)) {
            ++it;
        } else {
            it = step_passes_.erase(it);
        }
    }
    for (auto it = step_wkey_hits_.begin(); it != step_wkey_hits_.end();) {
        if (poly::is_indirect_step_wkey(it->first)) {
            ++it;
        } else {
            it = step_wkey_hits_.erase(it);
        }
    }
    for (auto it = step_used_.begin(); it != step_used_.end();) {
        if (is_preserved(it->first)) {
            ++it;
        } else {
            it = step_used_.erase(it);
        }
    }
    for (auto it = rec_made_.begin(); it != rec_made_.end();) {
        if (is_preserved(it->first)) {
            ++it;
        } else {
            it = rec_made_.erase(it);
        }
    }
    tail_ = tail_picks_ = tail_picks_logits_ = tail_topk_ = nullptr;
    for (Seq& q : seqs_) {
        q.heads.clear();
        q.passes.clear();
        q.pass_used.clear();
        q.full_eval_passes.clear();
        q.full_window_passes.clear();
        q.tail = q.tail_picks = q.tail_picks_logits = q.tail_topk = nullptr;
    }
    if (preserved.empty()) recorded_ = false;
    full_graph_synced_ = false;
#else
    (void) state_baking_only;
#endif
}

void Engine::demote_kv(bool force) {
    if (!kv_staged_ || kv_demoted_) return;
    if (!force && pos_ < opt_.kv_stage_above) {
        if (demote_reclaim_ && pos_ > 0) kv_demote_skipped_ = true;
        return;
    }
    if (demote_reclaim_) {
        const int64_t whole_rows_needed = kv_rows_for(pos_);
        if (should_skip_demote_for_resident_fit(demote_reclaim_, force, whole_rows_needed, kv_rows_,
                                                 kv_stage_resident_)) {
            kv_demote_skipped_ = true;
            return;
        }
    }
    finish_async_loan_return(true);
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t sync_rows = demote_kv_live_rows(demote_reclaim_, pos_, load_rows_hi_);
    ck(cudaDeviceSynchronize(), "demoting the attention cache");
    kv_to_host(sync_rows);   // the whole cache is in VRAM and nothing was written through: the pinned rows get it now
    const size_t exp_start = expert_cache_bytes();

    struct DemoteRollbackGuard {
        Engine& eng;
        int was_resident;
        int was_cache;
        int was_stage_resident;
        int was_stage_cache;
        bool active = true;
        explicit DemoteRollbackGuard(Engine& e) noexcept
            : eng(e),
              was_resident(e.opt_.kv_resident),
              was_cache(e.opt_.kv_block_cache),
              was_stage_resident(e.kv_stage_resident_),
              was_stage_cache(e.kv_stage_cache_) {}
        void disarm() noexcept { active = false; }
        ~DemoteRollbackGuard() {
            if (!active) return;
            eng.opt_.kv_resident = was_resident;   // nothing else has changed yet: the cache stays whole
            eng.opt_.kv_block_cache = was_cache;
            eng.kv_stage_resident_ = was_stage_resident;
            eng.kv_stage_cache_ = was_stage_cache;
            eng.kv_demoted_ = false;
        }
    };
    DemoteRollbackGuard rollback(*this);

    const int orig_stage_resident = kv_stage_resident_;
    const int orig_stage_cache = kv_stage_cache_;
    const int orig_bypass = opt_.kv_block_bypass;
    const int ring_rows = orig_stage_resident - 4 * (orig_stage_cache + orig_bypass);

    opt_.kv_resident = orig_stage_resident;
    opt_.kv_block_cache = orig_stage_cache;
    kv_demoted_ = true;

    const auto shrink_and_retry_cover = [&](int target_rows) -> bool {
        if (!exp_ || freeze_experts_ || expert_cache_bytes() == 0) return false;
        const size_t need = kv_bytes_needed_for(target_rows);
        if (need == 0) return false;
        const VramBudgetSnapshot snap_before = query_vram_snapshot(0, /*force=*/true);
        const size_t had_exp = expert_cache_bytes();
        shrink_cache(need);
        const size_t now_exp = expert_cache_bytes();
        if (had_exp <= now_exp) return false;
        if (!pool_on_) {
            dxgi_reclaim_.note_reclaim(snap_before.dxgi_valid, snap_before.dxgi_usage_bytes, had_exp - now_exp);
        }
        held_is_budget();
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (!vram_physical_) {
            const int64_t shrink_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            wddm_hyst_.note_shrink(shrink_ms);
        }
#endif
        try {
            cover(target_rows);
            return true;
        } catch (const KvFull&) {
            return false;
        }
    };

    bool mapped_ok = (kv_rows_ >= orig_stage_resident);
    bool fell_back = false;
    std::string last_kvfull_msg;
    if (!mapped_ok) {
        // Under forced demotion (VRAM already tight), probe non-destructive fit first so we do not evict
        // experts before checking whether a zero-additional-VRAM fallback layout already fits.
        const size_t need_orig = kv_bytes_needed_for(orig_stage_resident);
        const bool try_orig_first =
            !force || need_orig == 0 || ensure_vram_for_kv(need_orig, /*allow_reclaim=*/false);
        if (try_orig_first) {
            try {
                cover(orig_stage_resident);   // the block cache's rows follow the ring's and are all used at once: map them before the refill
                mapped_ok = true;
            } catch (const KvFull& e) {
                last_kvfull_msg = e.what();
            }
        }
        if (!mapped_ok) {
            fell_back = true;
            const std::vector<DemoteCacheLayout> plans =
                plan_fallback_demote_layout(ring_rows, orig_stage_cache, orig_bypass, kv_rows_);
            // Phase 1: Prefer zero-additional-VRAM layouts (resident_rows <= kv_rows_) with zero expert eviction.
            for (const DemoteCacheLayout& p : plans) {
                if (kv_rows_ < p.resident_rows) continue;
                opt_.kv_resident = p.resident_rows;
                opt_.kv_block_cache = p.cache_blocks;
                kv_stage_resident_ = p.resident_rows;
                kv_stage_cache_ = p.cache_blocks;
                mapped_ok = true;
                std::fprintf(stderr,
                             "strata-poly: demote_kv: reduced block cache %d -> %d blocks (bypass=%d) "
                             "to fit under tight VRAM\n",
                             orig_stage_cache, p.cache_blocks, orig_bypass);
                break;
            }
            // Phase 2: No zero-VRAM layout fits (kv_rows_ < min resident). Step down with reclaim.
            if (!mapped_ok && plans.empty()) {
                opt_.kv_resident = orig_stage_resident;
                opt_.kv_block_cache = orig_stage_cache;
                kv_stage_resident_ = orig_stage_resident;
                kv_stage_cache_ = orig_stage_cache;
                if (!try_orig_first) {
                    try {
                        cover(orig_stage_resident);
                        mapped_ok = true;
                    } catch (const KvFull& e) {
                        last_kvfull_msg = e.what();
                    }
                }
                if (!mapped_ok) mapped_ok = shrink_and_retry_cover(orig_stage_resident);
            } else if (!mapped_ok) {
                for (const DemoteCacheLayout& p : plans) {
                    opt_.kv_resident = p.resident_rows;
                    opt_.kv_block_cache = p.cache_blocks;
                    kv_stage_resident_ = p.resident_rows;
                    kv_stage_cache_ = p.cache_blocks;
                    try {
                        cover(p.resident_rows);
                        mapped_ok = true;
                    } catch (const KvFull& e) {
                        last_kvfull_msg = e.what();
                        mapped_ok = shrink_and_retry_cover(p.resident_rows);
                    }
                    if (mapped_ok) {
                        std::fprintf(stderr,
                                     "strata-poly: demote_kv: reduced block cache %d -> %d blocks (bypass=%d) "
                                     "to fit under tight VRAM\n",
                                     orig_stage_cache, p.cache_blocks, orig_bypass);
                        break;
                    }
                }
            }
        }
    }
    if (!mapped_ok) {
        throw KvFull(last_kvfull_msg.empty() ? "not enough VRAM to map the attention ring and minimum block cache"
                                             : last_kvfull_msg);
    }
    rollback.disarm();
    kv_demote_skipped_ = false;
    kv_layout_changed();
    const size_t freed = trim_kv(sync_rows);
    const int had = cached_experts();
    const bool experts_shrunk_in_fallback = fell_back && (expert_cache_bytes() < exp_start);
    const auto snapshot_cuts = [](const Engine* e) -> PendingLoanCuts {
        PendingLoanCuts c{};
        c.stage_cut = e->stage_cut_;
        c.prompt_cut = e->prompt_cut_;
        c.carry_cut = e->carry_cut_;
        c.lend_cut = e->lend_cut_;
        c.stage_mapped = e->stage_lent_;
        c.prompt_mapped =
            (e->prompt_lends_ && !e->prompt_lent_) || (e->work_map_.base != 0 && !e->work_lent_);
        c.carry_mapped = e->carry_lent_;
        c.lend_mapped = !e->lent_maps_.empty();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        c.cuda_agg_cut = e->cuda_agg_cut_;
        c.cuda_agg_mapped = e->cuda_agg_lent_;
#endif
        return c;
    };
    const auto store_cuts = [](Engine* e, const PendingLoanCuts& c) {
        e->stage_cut_ = c.stage_cut;
        e->prompt_cut_ = c.prompt_cut;
        e->carry_cut_ = c.carry_cut;
        e->lend_cut_ = c.lend_cut;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        e->cuda_agg_cut_ = c.cuda_agg_cut;
#endif
    };
    struct CardCutBaseline {
        Engine* eng = nullptr;
        size_t before_bytes = 0;
        size_t before_all_cuts = 0;
    };
    std::vector<CardCutBaseline> cut_baselines;
    bool has_pending_unlent_cuts = false;
    if (demote_reclaim_) {
        for (Engine* e = this; e; e = e->next_.get()) {
            if (e->freeze_experts_ || (!e->exp_ && !e->slab_experts_enabled()) || e->all_cached()) continue;
            const PendingLoanCuts cuts = snapshot_cuts(e);
            if (sum_unlent_cuts(cuts) > 0) {
                has_pending_unlent_cuts = true;
                cut_baselines.push_back({e, e->expert_cache_bytes(), sum_all_cuts(cuts)});
            }
        }
    }
    // mind_card_vram() leaves its first call of a run alone (nothing is recorded before the first request): this is a
    // request's, and the VRAM the cut gave back is for the expert cache
    if (minds_ == 0) minds_ = 1;
    // The poll limiter lets a poll through when the KV step grew or its interval has passed, and a cut makes the step smaller: a cut
    // that follows a poll within the interval (the forced cut of cover() comes straight after the one that found the card full)
    // would give the VRAM back to nobody.  The cut changes the card's free VRAM by gigabytes: poll now.
    const bool should_refill = freed > 0 || force || experts_shrunk_in_fallback || has_pending_unlent_cuts;
    if (should_refill)
        for (Engine* e = this; e; e = e->next_.get()) e->reset_vram_poll_state();
    if (should_refill) mind_vram();
    if (should_refill && cached_experts() == had)
        for (Engine* e = this; e; e = e->next_.get()) e->grow_from_pool();
    if (demote_reclaim_ && !cut_baselines.empty()) {
        for (const CardCutBaseline& b : cut_baselines) {
            Engine* e = b.eng;
            if (e->freeze_experts_ || (!e->exp_ && !e->slab_experts_enabled()) || e->all_cached()) continue;
            PendingLoanCuts cuts = snapshot_cuts(e);
            const size_t after_all_cuts = sum_all_cuts(cuts);
            const size_t uncredited = compute_uncredited_refill_growth(
                b.before_bytes, e->expert_cache_bytes(), b.before_all_cuts, after_all_cuts);
            if (uncredited > 0) {
                deduct_unlent_cuts(cuts, uncredited);
                store_cuts(e, cuts);
            }
            const size_t remaining = sum_unlent_cuts(cuts);
            if (remaining == 0) continue;
            OnCard here(e->device_, e->split_);
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            if (!e->vram_physical_ && e->wddm_hyst_.in_shrink_cooldown(now_ms)) continue;
            const uint64_t shrink_seq_before = e->wddm_hyst_.shrink_seq();
#endif
            size_t grow = compute_post_demote_cut_grow(remaining, e->reclaimable_cache_headroom());
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
            if (!e->vram_physical_ && grow > 0) {
                grow = e->wddm_hyst_.filter_grow_bytes(now_ms, grow);
            }
#endif
            if (grow == 0) continue;
            const size_t before_grow = e->expert_cache_bytes();
            e->grow_cache(grow, /*later=*/false);
            const size_t after_grow = e->expert_cache_bytes();
            const size_t actual_grow = after_grow > before_grow ? (after_grow - before_grow) : 0;
            if (actual_grow > 0) {
                if (!e->pool_on_ || !e->pool_claimed_) {
                    e->dxgi_reclaim_.note_alloc(actual_grow);
                }
#if defined(_WIN32) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
                if (!e->vram_physical_ && e->wddm_hyst_.shrink_seq() == shrink_seq_before) {
                    e->wddm_hyst_.note_grow(now_ms, actual_grow);
                }
#endif
                deduct_unlent_cuts(cuts, actual_grow);
                store_cuts(e, cuts);
            }
        }
    }
    std::fprintf(stderr, "strata-poly: the attention cache is cut to its %d-row ring and the block cache at %lld tokens "
                         "(%.0f ms): %.2f GiB given back, the expert cache %d -> %d experts\n",
                 opt_.kv_resident - 4 * (opt_.kv_block_cache + opt_.kv_block_bypass), (long long) sync_rows,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                 double(freed) / double(1ull << 30), had, cached_experts());
}

bool Engine::promote_kv() {
    if (!kv_staged_ || !kv_demoted_) return false;
    finish_async_loan_return(true);
    const auto t0 = std::chrono::steady_clock::now();
    ck(cudaDeviceSynchronize(), "promoting the attention cache");
    const int was_resident = opt_.kv_resident, was_cache = opt_.kv_block_cache;
    opt_.kv_resident = opt_.kv_block_cache = 0;
    // A conversation's next read takes the prompt's buffers back (take_prompt()) once its cache is whole, and by then only
    // the expert cache can make room for them.  Where the whole cache and those buffers cannot both fit with every expert
    // out of VRAM, the cache stays cut and the read goes through the ring.  That is decided here, before the layout
    // changes: the attempt below empties the expert cache, drops the recordings and clears the block cache before it finds
    // out, and a cache that just fits leaves the read no VRAM for its buffers, with the cache whole and nothing to cut it
    // again, so that every request after it fails as that one did.
    if (pos_ > 0) {
        const size_t grain = pool_on_ ? pg_ : grain_;
        const size_t more = kv_unmapped_bytes(kv_rows_for(pos_));
        // all that take_prompt() may map: a read with checkpoints in it asks for every row's buffers
        const size_t all = prompt_lends_ ? up_to(prompt_bytes_, grain) : 0, have = prompt_lent_ ? 0 : prompt_map_.mapped;
        const size_t bufs = (all > have ? all - have : 0) + (work_lent_ ? up_to(work_bytes_, grain) : 0);
        const VramBudgetConfig cfg = vram_budget_config();
        const VramBudgetSnapshot snap = query_vram_snapshot(more + bufs, /*force=*/true);
        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        // (ensure_vram_for_kv()'s floor; with a pool, its unmapped pieces count and the bound is the loosest)
        const uint64_t floor = pool_on_ ? 0 : std::min<uint64_t>(dec.effective_margin_bytes, uint64_t(64) << 20);
        uint64_t free_b = snap.cuda_free_bytes;
        if (!cfg.ignore_dxgi_budget && snap.dxgi_valid)   // Windows: what the budget leaves (evaluate_vram_budget()'s usage)
            free_b = std::min(free_b, vram_saturating_sub(snap.dxgi_budget_bytes,
                                                          vram_saturating_sub(snap.dxgi_usage_bytes,
                                                                              snap.pending_dxgi_reclaim_bytes)));
        const uint64_t room = vram_saturating_add(vram_saturating_add(free_b, pool_on_ ? vpool_bytes() : 0),
                                                  exp_ ? arena_.mapped : 0);
        if (room < vram_saturating_add(vram_saturating_add(more, bufs), floor)) {
            opt_.kv_resident = was_resident;
            opt_.kv_block_cache = was_cache;
            std::fprintf(stderr, "strata-poly: the whole attention cache (%zu MiB more) and the prompt's buffers (%zu MiB) do "
                                 "not fit the %zu MiB that are free with the expert cache's %zu MiB; the attention cache "
                                 "stays cut\n",
                         more >> 20, bufs >> 20, (size_t) (free_b >> 20), arena_.mapped >> 20);
            return false;
        }
    }
    kv_demoted_ = false;
    kv_promoting_ = true;
    try {
        kv_layout_changed();   // maps the rows (cover() first), then copies them from the pinned rows
    } catch (const KvFull& e) {
        // the card cannot hold the whole cache now (the expert cache took the VRAM): back to the cut layout, whose rows have not
        // been touched (restore_whole_from_host() maps before it copies)
        kv_promoting_ = false;
        opt_.kv_resident = was_resident;
        opt_.kv_block_cache = was_cache;
        kv_demoted_ = true;
        kv_layout_changed();
        std::fprintf(stderr, "strata-poly: %s; the attention cache stays cut\n", e.what());
        return false;
    }
    kv_promoting_ = false;
    kv_demote_skipped_ = false;
    if (kv_stage_init_resident_ > 0 && kv_stage_init_cache_ > 0) {
        kv_stage_resident_ = kv_stage_init_resident_;
        kv_stage_cache_ = kv_stage_init_cache_;
    }
    if (pos_ > 0)
        std::fprintf(stderr, "strata-poly: the attention cache is whole again for %lld tokens (%.0f ms)\n",
                     (long long) pos_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

size_t Engine::trim_kv(int64_t end) {
    PhaseProfScope prof_scope(ProfPhase::KvTransfer, ProfQueue::Main, 0, !recording_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (STRATA_PHASE_PROF_UNLIKELY(phase_prof_enabled())) {
        OnCard here(device_, split_);
        prof_scope.attach_stream(cs(st_));
    }
#endif
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) {
        const size_t f = e->trim_card_kv(end);
        freed += f;
        if (f > 0) e->reset_vram_poll_state();
        if (f > 0 && e->split_ && e->split_elastic_ && e->exp_ && !e->freeze_experts_ && !e->swaps_in_flight()) {
            OnCard here(e->device_, e->split_);
            e->grow_cache(f, /*later=*/false);
        }
    }
    return freed;
}

void Engine::cover_all(int64_t end) {
    if (!next_ || !split_elastic_) {
        cover(end);
        return;
    }
    struct StageSaved {
        Engine* eng = nullptr;
        int64_t kv_rows = 0;
        int64_t kv_reach = 0;
        std::vector<size_t> mapped;
    };
    std::vector<StageSaved> saved;
    for (Engine* e = this; e; e = e->next_.get()) {
        StageSaved s;
        s.eng = e;
        s.kv_rows = e->kv_rows_;
        s.kv_reach = e->kv_reach_;
        s.mapped.reserve(e->kv_.size());
        for (const Kv& k : e->kv_) s.mapped.push_back(k.mapped);
        saved.push_back(std::move(s));
    }
    for (size_t idx = 0; idx < saved.size(); ++idx) {
        Engine* e = saved[idx].eng;
        try {
            OnCard here(e->device_, e->split_);
            e->cover(end);
        } catch (...) {
            for (size_t j = 0; j < idx; ++j) {
                Engine* sj = saved[j].eng;
                OnCard rb(sj->device_, sj->split_);
                try {
                    sj->sync_st("cover_all rollback");
                    size_t freed = 0;
                    for (size_t i = 0; i < sj->kv_.size() && i < saved[j].mapped.size(); ++i) {
                        if (sj->kv_[i].mapped > saved[j].mapped[i]) {
                            const size_t had = sj->kv_[i].mapped;
                            sj->vmm_unmap(sj->kv_[i], saved[j].mapped[i]);
                            freed += had - sj->kv_[i].mapped;
                        }
                    }
                    sj->kv_rows_ = saved[j].kv_rows;
                    sj->kv_reach_ = saved[j].kv_reach;
                    if (freed > 0 && sj->exp_ && !sj->freeze_experts_ && !sj->swaps_in_flight()) {
                        sj->grow_cache(freed, /*later=*/false);
                    }
                } catch (...) {
                }
            }
            throw;
        }
    }
}

bool Engine::swaps_in_flight() const {
    if (!swap_ || n_swap_ <= 0) return false;
    for (int j = 0; j < n_swap_; ++j) {
        if (swap_[(size_t) j].at.load(std::memory_order_acquire) != Swap::kFree) return true;
    }
    return false;
}

const Engine* Engine::stage_at(int stage) const {
    const Engine* e = this;
    for (int k = 0; e && k < stage; ++k) e = e->next_.get();
    return e;
}

int Engine::stage_count() const {
    int n = 0;
    for (const Engine* e = this; e; e = e->next_.get()) ++n;
    return n;
}

int Engine::stage_cached_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->cached_ : 0;
}

int Engine::stage_total_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->n_moe_ * e->n_expert_ : 0;
}

bool Engine::stage_bell_active(int stage, int n) const {
    const Engine* e = stage_at(stage);
    return e ? e->bell_on(n) : false;
}

int64_t Engine::stage_swapped_experts(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->stats_.swapped_experts : 0;
}

int64_t Engine::stage_kv_rows(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->kv_rows_ : 0;
}

size_t Engine::stage_vpool_bytes(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->vpool_bytes() : 0;
}

size_t Engine::stage_arena_bytes(int stage) const {
    const Engine* e = stage_at(stage);
    return e ? e->expert_cache_bytes() : 0;
}

StageKvCeiling Engine::kv_ceiling_card(int stage_idx, int64_t cap_tokens) const {
    OnCard here(device_, split_);
    StageKvCeiling out{};
    out.stage = stage_idx;
    out.device = device_;
    out.lo_layer = lo_;
    out.hi_layer = hi_;
    out.row_bytes = card_row_bytes();
    const int n_seq = sequences();
    const int64_t total_max = (int64_t) n_seq * (int64_t) opt_.max_context;
    const int64_t step = std::max<int64_t>(kv_grow(), 1);

    if (!vmm_ || !opt_.kv_grow || (kv_.empty() && kv_lazy_.empty())) {
        out.max_tokens = total_max;
        out.coordinated_tokens = cap_tokens >= 0 ? std::min(total_max, cap_tokens) : total_max;
        out.kv_bytes_for_coord = (size_t) out.coordinated_tokens * out.row_bytes;
        out.spare_bytes = 0;
        return out;
    }

    const size_t unit = pool_on_ ? pg_ : grain_;
    const size_t evictable = (exp_ && !freeze_experts_) ? expert_cache_bytes() : 0;
    size_t spare = 0;
    if (pool_on_) {
        size_t claimable = 0;
        if (stage_pool_bytes_ > 0) {
            const size_t stage_cap = up_to(stage_pool_bytes_, pg_);
            const size_t held_total = pool_bytes_total();
            claimable = stage_cap > held_total ? stage_cap - held_total : 0;
        }
        spare = vpool_bytes() + evictable + claimable;
    } else if (stage_pool_bytes_ > 0) {
        const size_t used = total_kv_mapped_bytes() + expert_cache_bytes();
        const size_t free_in_cap = stage_pool_bytes_ > used ? stage_pool_bytes_ - used : 0;
        spare = free_in_cap + evictable;
    } else {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            free_b = 0;
        }
        if (vram_physical_) free_b = sizing_free_bytes(free_b);
        free_b = cuda_uma_clamp_free(free_b, total_b);
        free_b = hip_uma_guard_free_bytes(free_b, false);
        const size_t res = (size_t) std::max(reserve_mib_, 0) << 20;
        spare = (free_b > res ? free_b - res : 0) + evictable;
    }
    out.spare_bytes = spare;

    const auto seq_kv_vec = [&](int s) -> const std::vector<Kv>& {
        return s == bound_ ? kv_ : seqs_[(size_t) s].kv;
    };
    const auto seq_kv_lazy_vec = [&](int s) -> const std::vector<Kv>& {
        return s == bound_ ? kv_lazy_ : seqs_[(size_t) s].kv_lazy;
    };
    const auto seq_backed = [&](int s) -> int64_t {
        return s == bound_ ? kv_rows_ : seqs_[(size_t) s].kv_rows;
    };
    const auto kv_extra_bytes = [&](int s, int64_t target_rows) -> size_t {
        size_t extra = 0;
        if (target_rows > seq_backed(s)) {
            for (const Kv& k : seq_kv_vec(s)) {
                const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
                const size_t want = std::min(up_to(sz, unit), k.reserved);
                if (want > k.mapped) extra += want - k.mapped;
            }
        }
        for (const Kv& k : seq_kv_lazy_vec(s)) {
            const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
            const size_t want = std::min(up_to(sz, unit), k.reserved);
            if (want > k.mapped) extra += want - k.mapped;
        }
        return extra;
    };
    const auto kv_total_bytes_at = [&](int s, int64_t target_rows) -> size_t {
        size_t total = 0;
        for (const Kv& k : seq_kv_vec(s)) {
            const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
            const size_t want = std::min(up_to(sz, unit), k.reserved);
            total += std::max(k.mapped, want);
        }
        for (const Kv& k : seq_kv_lazy_vec(s)) {
            const size_t sz = (size_t) ((target_rows + k.per - 1) / k.per) * k.bytes;
            const size_t want = std::min(up_to(sz, unit), k.reserved);
            total += std::max(k.mapped, want);
        }
        return total;
    };

    size_t rem_spare = spare;
    int64_t accum_tokens = 0;
    size_t accum_bytes = 0;
    for (int s = 0; s < n_seq; ++s) {
        const int64_t backed = std::min<int64_t>(seq_backed(s), opt_.max_context);
        int64_t limit = opt_.max_context;
        if (cap_tokens >= 0) {
            limit = std::min<int64_t>(opt_.max_context, std::max<int64_t>(backed, cap_tokens - accum_tokens));
        }
        int64_t best = backed;
        if (limit > backed) {
            int64_t lo = backed / step + 1;
            int64_t hi = (limit + step - 1) / step;
            while (lo <= hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                const int64_t cand = std::min<int64_t>(mid * step, limit);
                if (kv_extra_bytes(s, cand) <= rem_spare) {
                    best = cand;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
        }
        const size_t need = kv_extra_bytes(s, best);
        rem_spare = rem_spare > need ? rem_spare - need : 0;
        accum_tokens += best;
        accum_bytes += kv_total_bytes_at(s, best);
    }
    out.max_tokens = accum_tokens;
    out.coordinated_tokens = cap_tokens >= 0 ? accum_tokens : accum_tokens;
    out.kv_bytes_for_coord = accum_bytes;
    return out;
}

std::vector<StageKvCeiling> Engine::kv_ceilings() const {
    std::vector<StageKvCeiling> out;
    int idx = 0;
    for (const Engine* e = this; e; e = e->next_.get(), ++idx) {
        out.push_back(e->kv_ceiling_card(idx, -1));
    }
    if (out.empty()) return out;
    int64_t coord = out[0].max_tokens;
    for (const StageKvCeiling& c : out) coord = std::min(coord, c.max_tokens);
    idx = 0;
    for (const Engine* e = this; e; e = e->next_.get(), ++idx) {
        const StageKvCeiling at_coord = e->kv_ceiling_card(idx, coord);
        out[(size_t) idx].coordinated_tokens = coord;
        out[(size_t) idx].kv_bytes_for_coord = at_coord.kv_bytes_for_coord;
    }
    return out;
}

// A card that holds every expert keeps the whole context's rows (load()): nothing would take what they give back.
size_t Engine::trim_card_kv(int64_t end) {
    const int64_t before = kv_reach_;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const int64_t floor_end = std::max(end, pos_);
        kv_reach_ = floor_end;
        const int64_t target_end = std::max(floor_end, before);
        const int64_t pfx_len = kv_cow_pfx_ ? kv_cow_pfx_len_ : 0;
        const int64_t rows = kv_rows_for(target_end);
        const int64_t sfx_rows = kv_cow_pfx_
            ? metal_kv_cow_sfx_rows_for(target_end - pfx_len, std::max<int64_t>(0, opt_.max_context - pfx_len))
            : 0;
        const int64_t target_kv_rows = kv_cow_pfx_ ? (pfx_len + sfx_rows) : rows;
        if (target_kv_rows <= 0 || target_kv_rows > kv_rows_) return 0;
        struct Replacement {
            size_t index, capacity;
        };
        std::vector<Replacement> next;
        size_t planned_freed = 0;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (b.per <= 0 || b.bytes == 0) continue;
            const int64_t b_rows = (kv_cow_pfx_ && b.kv_cow) ? sfx_rows : rows;
            const size_t new_cap = size_t((b_rows + b.per - 1) / b.per) * b.bytes;
            if (new_cap == 0 || b.capacity <= new_cap) continue;
            planned_freed += b.capacity - new_cap;
            next.push_back({i, new_cap});
        }
        constexpr size_t kMinTrimFreedBytes = size_t(32) << 20;
        if (next.empty() || planned_freed < kMinTrimFreedBytes) return 0;
        // Shrink smallest target buffers first so freed allocations open headroom for larger buffers.
        std::sort(next.begin(), next.end(), [&](const Replacement& a, const Replacement& b) {
            if (a.capacity != b.capacity) return a.capacity < b.capacity;
            return a.index < b.index;
        });
        sync_st("trim kv");
        metal_sync_memory();
        size_t freed = 0;
        bool graphs_invalidated = false;
        bool any_migrated = false;
        const auto finalize_migrated = [&]() {
            if (!any_migrated) return;
            if (!graphs_invalidated) metal_invalidate_graphs();
            again_ = 0;
            try {
                alloc_caches();
            } catch (...) {
                again_ = SIZE_MAX;
                std::terminate();
            }
            again_ = SIZE_MAX;
            // Lower kv_rows_ whenever any buffer shrank so kv_rows_ remains a safe lower bound across all bufs_.
            kv_rows_ = kv_cow_pfx_ ? (pfx_len + metal_kv_cow_sfx_rows_cap()) : metal_all_per_rows_cap();
            // Zeroing draft tails invalidates any cached lookahead draft row at ahead_pos_ == pos_.
            ahead_pos_ = -1;
        };
        for (const Replacement& r : next) {
            Buf& b = bufs_[r.index];
            void* const old_p = b.p;
            const size_t old_cap = b.capacity;
            const int64_t live_rows = (kv_cow_pfx_ && b.kv_cow)
                ? std::max<int64_t>(0, std::min(floor_end - pfx_len, sfx_rows))
                : std::max<int64_t>(0, std::min(floor_end, rows));
            const size_t copy_bytes =
                (old_p && live_rows > 0)
                    ? std::min({r.capacity, old_cap, size_t((live_rows + b.per - 1) / b.per) * b.bytes})
                    : 0;
            void* new_p = nullptr;
            try {
                new_p = dmalloc(r.capacity, "shrinking the attention cache");
                if (copy_bytes > 0)
                    ck(cudaMemcpyAsync(new_p, old_p, copy_bytes, cudaMemcpyDeviceToDevice, cs(st_)),
                       "copying the attention cache");
                if (b.draft && r.capacity > copy_bytes)
                    zero_vram((uint8_t*) new_p + copy_bytes, r.capacity - copy_bytes);
                if (copy_bytes > 0 || (b.draft && r.capacity > copy_bytes))
                    sync_st("shrinking the attention cache");
                if (!graphs_invalidated) {
                    metal_invalidate_graphs();
                    graphs_invalidated = true;
                }
            } catch (const FatalGpuError&) {
                (void) cudaStreamSynchronize(cs(st_));
                metal_release_dev_ptr(new_p, /*nothrow=*/true);
                finalize_migrated();
                throw;
            } catch (...) {
                (void) cudaStreamSynchronize(cs(st_));
                metal_release_dev_ptr(new_p, /*nothrow=*/true);
                break;
            }
            b.p = new_p;
            b.capacity = r.capacity;
            any_migrated = true;
            freed += old_cap - r.capacity;
            metal_release_dev_ptr(old_p, /*nothrow=*/true);
        }
        finalize_migrated();
        return freed;
    }
#endif
    kv_reach_ = end;
    if (kv_.empty() || !exp_ || all_cached()) return 0;
    const int64_t target_end = std::max(end, before);
    const int64_t rows = kv_rows_for(target_end);
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    const bool has_cow = (kv_cow_pfx_ != nullptr);
    const int64_t pfx_len = has_cow ? kv_cow_pfx_len_ : 0;
    const int64_t floor_end = std::max(target_end, pos_);
    const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - pfx_len);
    const int64_t sfx_rows = (has_cow && floor_end > pfx_len && rem_ctx > 0)
        ? std::min<int64_t>(rem_ctx, kv_rows_for(floor_end - pfx_len))
        : 0;
    const int64_t target_kv_rows = has_cow ? std::min<int64_t>(opt_.max_context, pfx_len + sfx_rows) : rows;
    if (target_kv_rows >= kv_rows_) return 0;
    if (has_cow) {
        bool any_unmap = false;
        for (const Kv& k : kv_) {
            const size_t keep_bytes = k.kv_cow
                ? (sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0)
                : (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
            if (!k.pieces.empty() && k.mapped - k.pieces.back().second >= keep_bytes) {
                any_unmap = true;
                break;
            }
        }
        if (!any_unmap) return 0;
    }
#else
    if (rows >= kv_rows_) return 0;
#endif
    OnCard here(device_, split_);
    finish_async_loan_return(true);
    ck(cudaDeviceSynchronize(), "the attention cache");
    size_t freed = 0;
    for (Kv& k : kv_) {
        const size_t had = k.mapped;
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
        const size_t keep_bytes = (has_cow && k.kv_cow)
            ? (sfx_rows > 0 ? (size_t) ((sfx_rows + k.per - 1) / k.per) * k.bytes : 0)
            : (size_t) ((rows + k.per - 1) / k.per) * k.bytes;
        vmm_unmap(k, keep_bytes);
#else
        vmm_unmap(k, (size_t) ((rows + k.per - 1) / k.per) * k.bytes);
#endif
        freed += had - k.mapped;
    }
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
    kv_rows_ = has_cow ? cuda_kv_rows_cap(true, pfx_len) : rows;
#else
    kv_rows_ = rows;
#endif
    return freed;
}

size_t Engine::release_kv() {
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (e->pos_ != 0 || e->win_ != 0) throw std::logic_error("release_kv: sequence is not reset");
    }
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) {
        const size_t card_freed = e->release_card_kv();
        if (e->in_kv_reclaim_hook_) {
            e->stage_kv_reclaimed_bytes_ = (e->stage_kv_reclaimed_bytes_ > SIZE_MAX - card_freed)
                                               ? SIZE_MAX
                                               : (e->stage_kv_reclaimed_bytes_ + card_freed);
        }
        freed += card_freed;
    }
    return freed;
}

size_t Engine::release_card_kv() {
    if (pos_ != 0 || win_ != 0) throw std::logic_error("release_kv: sequence is not reset");
    kv_demote_skipped_ = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    size_t cow_freed = 0;
    if (kv_cow_pfx_) {
        const size_t slab_bytes = kv_cow_pfx_->bytes;
        const bool will_free_slab = (kv_cow_pfx_->cache_refs == 0 && kv_cow_pfx_->seq_refs <= 1);
        detach_bound_kv_cow_pfx();
        if (will_free_slab) cow_freed = slab_bytes;
#if defined(STRATA_GPU_METAL)
        metal_invalidate_graphs();
        kv_rows_ = metal_all_per_rows_cap();
#else
        drop_non_indirect_recordings();
        kv_rows_ = cuda_kv_rows_cap(false, 0);
#endif
        {
            AgainGuard guard(again_);
            alloc_caches();
        }
        on_kv_cow_changed();
    }
#endif
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const int64_t min_rows = kv_rows_for(1);
        struct Replacement {
            size_t index, capacity;
            void* p;
        };
        std::vector<Replacement> next;
        size_t freed = 0;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.per) continue;
            const size_t min_cap = (size_t) ((min_rows + b.per - 1) / b.per) * b.bytes;
            if (b.capacity <= min_cap) continue;
            freed += b.capacity - min_cap;
            next.push_back({i, min_cap, nullptr});
        }
        if (next.empty()) {
            kv_reach_ = 0;
            return cow_freed;
        }
        sync_st("release kv");
        metal_sync_memory();
        const auto release = [&](void* p) {
            if (!p) return;
            const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
            if (it != dev_allocs_.end()) dev_allocs_.erase(it);
            untrack_dev_alloc(p);
            ck(cudaFree(p), "retiring a Metal attention cache");
        };
        const std::vector<Buf> old = bufs_;
        try {
            for (Replacement& r : next) {
                r.p = dmalloc(r.capacity, "shrinking the attention cache");
                if (old[r.index].draft && r.capacity) zero_vram(r.p, r.capacity);
            }
            sync_st("shrinking the attention cache");
            metal_invalidate_graphs();
            for (const Replacement& r : next) {
                bufs_[r.index].p = r.p;
                bufs_[r.index].capacity = r.capacity;
            }
            again_ = 0;
            alloc_caches();
            again_ = SIZE_MAX;
        } catch (...) {
            bufs_ = old;
            again_ = 0;
            try {
                alloc_caches();
            } catch (...) {
                again_ = SIZE_MAX;
                std::terminate();
            }
            again_ = SIZE_MAX;
            (void) cudaStreamSynchronize(cs(st_));
            for (const Replacement& r : next) release(r.p);
            throw;
        }
        for (const Replacement& r : next) release(old[r.index].p);
        kv_rows_ = metal_all_per_rows_cap();
        kv_reach_ = 0;
        return freed + cow_freed;
    }
#endif
    if (!kv_.empty() || !kv_lazy_.empty()) {
        OnCard here(device_, split_);
        finish_async_loan_return(true);
        ck(cudaDeviceSynchronize(), "the attention cache");
        size_t freed = 0;
        for (Kv& k : kv_) {
            const size_t had = k.mapped;
            vmm_unmap(k, 0);
            freed += had - k.mapped;
        }
        for (Kv& k : kv_lazy_) {
            const size_t had = k.mapped;
            vmm_unmap(k, 0);
            freed += had - k.mapped;
        }
        kv_rows_ = 0;
        kv_reach_ = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
        return freed + cow_freed;
#else
        return freed;
#endif
    }
    kv_reach_ = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
    return cow_freed;
#else
    return 0;
#endif
}

void Engine::zero_draft_gap(int64_t from, int64_t to) {
    from = std::max<int64_t>(0, from);
    to = std::min<int64_t>(to, opt_.max_context);
    if (!draft_ || to <= from) return;
    cover(to);
    if (on_zero_draft_gap_custom(from, to)) return;
    for (const Buf& b : bufs_) {
        if (!b.draft || !b.p) continue;
        if (b.per > 0) {
            int64_t pfx_slots = 0;
            int64_t eff_from = from;
#if defined(STRATA_POLY_HAS_KV_COW)
            if (kv_cow_pfx_ && b.kv_cow && kv_cow_pfx_len_ > 0) {
                pfx_slots = kv_cow_pfx_len_ / b.per;
                eff_from = std::max<int64_t>(from, kv_cow_pfx_len_);
                if (to <= eff_from) continue;
            }
#endif
            const int64_t first_log_slot = std::max<int64_t>(pfx_slots, eff_from / b.per);
            const int64_t end_log_slot = (to + b.per - 1) / b.per;
            if (end_log_slot <= first_log_slot) continue;
            const size_t first_slot = (size_t) (first_log_slot - pfx_slots);
            size_t end_slot = (size_t) (end_log_slot - pfx_slots);
#if defined(STRATA_GPU_METAL)
            const size_t max_slots = b.bytes ? (b.capacity / b.bytes) : 0;
            end_slot = std::min<size_t>(end_slot, max_slots);
#elif defined(STRATA_POLY_HAS_KV_COW)
            if (b.kv_idx < kv_.size()) {
                const size_t max_slots = b.bytes ? (kv_[b.kv_idx].mapped / b.bytes) : 0;
                end_slot = std::min<size_t>(end_slot, max_slots);
            }
#endif
            if (end_slot <= first_slot) continue;
            const size_t off = first_slot * b.bytes;
            const size_t len = (end_slot - first_slot) * b.bytes;
            zero_vram((uint8_t*) b.p + off, len);
        } else if (b.bytes) {
            zero_vram(b.p, b.bytes);
        }
    }
    on_zero_draft_gap(from, to);
}

void Engine::heal_draft_gap() {
    if (!draft_ || draft_pos_ >= pos_) return;
    zero_draft_gap(draft_pos_, pos_);
    if (hn_) zero_vram(hn_, (size_t) draft_h_floats() * sizeof(float));
    draft_pos_ = pos_;
    ahead_pos_ = -1;
}

float* Engine::hn_write_tail(int n) {
    const int hn_cap = per_seq_hn_rows_ > 0 ? per_seq_hn_rows_ : rows_;
    return poly::resolve_hn_write_tail(hn_, hn_read_buf_, (size_t) draft_h_floats(), rows_, hn_cap, bound_,
                                       hn_tail_shared_seq_, n);
}

float* Engine::consume_hn_read_base(int first, int n) {
    const int hn_cap = per_seq_hn_rows_ > 0 ? per_seq_hn_rows_ : rows_;
    const poly::HnReadBase r =
        poly::resolve_consume_hn_read_base(hn_, hn_read_buf_, hn_cap, bound_, hn_tail_shared_seq_, draft_pos_ >= pos_,
                                           block_layer_, first, n);
    if (r.copy_row0_to_shared) {
        copy2(hn_, hn_read_buf_, draft_h_floats(), nullptr, nullptr, 0, st_);
    }
    return r.base;
}

}  // namespace strata::poly
