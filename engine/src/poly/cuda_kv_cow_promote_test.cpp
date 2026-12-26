// src/poly/cuda_kv_cow_promote_test.cpp - Focused unit tests for CUDA VMM hierarchical KV CoW prefix promotion.
// Verifies:
//   1. Default base Engine::supports_kv_cow_promote() contract (false on CUDA unless explicitly overridden;
//      mirrors supports_kv_cow_prefix() on Metal; false + 0-return stubs on non-KV-CoW backends).
//   2. Hierarchical promotion 128 -> 384 -> 512 (both unpooled and pooled VMM), sibling sharing across copy_seq,
//      same-length/shorter promotion rejection, refcount retention/reclaim, exact-length 0-byte suffix promotion
//      with immediate old-prefix reclaim, post-0-suffix VMM growth via cover(), bit-exact data across
//      per=1/per=4/draft/non-CoW buffers, draft tail zeroing, and zero VMM handle leaks.
//   3. Sub-prefix mount (mount_kv_cow_prefix(slab256, 128)) + divergent suffix + promotion to 256.
//   4. Non-per-aligned pos_ (partial-block suffix copy), draft_pos_ < pos_ (zero_draft_gap), and ahead_pos_ handling.
//   5. kv_cow_capture_bytes(at) exact estimation, conservative fallback edge cases, and integer overflow guards.
//   6. Mid-promotion rollback and post-reclaim revalidation: ensure_vram_for_kv refusal, Phase 1 mid-loop
//      vmm_reserve failure after Buffer 0 maps & copies, Phase 2 commit failures before/after bytes_added
//      (alloc_caches / on_kv_cow_changed), post-sync bound_ mutation, post-reclaim per-buffer mapped shrink,
//      detached kv_cow_pfx_, and successful idle-sequence reclaim.
//
// Exit 0: all checks passed; 77: no CUDA VMM-capable GPU device available.
#include "engine.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace {

using namespace strata::poly;

int g_checks = 0;

void fail_check(const char* file, int line, const char* msg) {
    std::fprintf(stderr, "FAIL [%s:%d]: %s\n", file, line, msg);
    throw std::runtime_error(msg);
}

#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) fail_check(__FILE__, __LINE__, (msg));                                                            \
        ++g_checks;                                                                                                    \
    } while (0)

class MinimalEngineBase : public Engine {
protected:
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override {}
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

void ck_cu(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) {
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        throw std::runtime_error(std::string(what) + ": " + (s ? s : "unknown CUDA driver error"));
    }
}

void fill_slot_pattern(uint8_t* dst, size_t buf_idx, int64_t slot, uint32_t tag, size_t slot_bytes) {
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(buf_idx + 1) << 48) ^
                 (static_cast<uint64_t>(tag + 1) << 32) ^ static_cast<uint64_t>(slot + 1);
    for (size_t i = 0; i < slot_bytes; ++i) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        uint8_t b = static_cast<uint8_t>(z & 0xffu);
        if (b == 0) b = 0xa5u;
        dst[i] = b;
    }
}

bool all_bytes_zero(const std::vector<uint8_t>& buf) {
    for (uint8_t b : buf) {
        if (b != 0) return false;
    }
    return true;
}

class MockKvCowEngineBase : public MinimalEngineBase {
public:
    static constexpr int64_t kMaxContext = 1024;
    static constexpr int64_t kIdxBlock = 4;
    static constexpr int64_t kMinLen = 16;
    static constexpr int kNumSeqs = 3;

    static constexpr size_t kBuf0Bytes = 4096;
    static constexpr int kBuf0Per = 1;
    static constexpr size_t kBuf1Bytes = 1024;
    static constexpr int kBuf1Per = 4;
    static constexpr size_t kBuf2Bytes = 2048;
    static constexpr int kBuf2Per = 1;
    static constexpr size_t kBuf3Bytes = 1024;
    static constexpr int kBuf3Per = 1;

    bool supports_kv_cow_prefix() const override { return cow_prefix_on_; }
    int64_t kv_cow_idx_block() const override { return kIdxBlock; }
    int64_t kv_cow_min_len() const override { return kMinLen; }

    void init(bool use_pool, size_t pool_handles = 40) {
        device_ = 0;
        opt_.max_context = kMaxContext;
        opt_.kv_grow = true;
        opt_.batch = kNumSeqs - 1;
        opt_.vram_pool = use_pool;
        opt_.graphs = false;
        n_embd_ = 4;
        draft_ = true;
        rec_n_ = 0;
        rec_dev_n_ = 0;
        state_n_ = 4;
        state_dev_n_ = 4;
        vmm_ = true;

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        ck_cu(cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
              "cuMemGetAllocationGranularity");
        CHECK(grain_ > 0, "CUDA VMM allocation granularity > 0");

        cudaStream_t raw_st = nullptr;
        ck_cuda(cudaStreamCreateWithFlags(&raw_st, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        st_ = static_cast<void*>(raw_st);

        if (use_pool) {
            pool_on_ = true;
            pool_claimed_ = true;
            pg_ = std::max(grain_, static_cast<size_t>(2) << 20);
            pg_big_ = 0;
            vpool_claim(pool_handles * pg_);
            CHECK(vpool_bytes() == pool_handles * pg_, "claimed expected VMM pool handles");
            pool_cap_bytes_ = vpool_bytes();
            stage_pool_bytes_ = vpool_bytes();
        } else {
            pool_on_ = false;
            pool_claimed_ = false;
            budget_ = static_cast<size_t>(1) << 30;
        }

        seqs_.resize(kNumSeqs);
        for (int s = 0; s < kNumSeqs; ++s) {
            bound_ = s;
            state_ = static_cast<float*>(dmalloc(state_dev_n_ * sizeof(float), "mock kv cow state"));
            zero_vram(state_, state_dev_n_ * sizeof(float));
            hn_ = state_ + rec_dev_n_;
            again_ = SIZE_MAX;
            alloc_caches();
            if (s + 1 < kNumSeqs) park_bound();
        }
        hold(0);
        ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "init sync");
    }

    void write_rows(int64_t start, int64_t end, uint32_t tag = 0) {
        CHECK(start >= 0 && end >= start && end <= opt_.max_context, "write_rows bounds");
        cover(end);
        std::vector<uint8_t> host_buf;
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            CHECK(b.per > 0 && (start % b.per) == 0, "write_rows start aligned to buffer per");
            CHECK(b.kv_idx < kv_.size(), "write_rows valid kv_idx");
            const int64_t first_slot = start / b.per;
            const int64_t end_slot = (end + b.per - 1) / b.per;
            const size_t n_slots = static_cast<size_t>(end_slot - first_slot);
            if (n_slots == 0) continue;
            host_buf.resize(n_slots * b.bytes);
            for (size_t s = 0; s < n_slots; ++s) {
                fill_slot_pattern(host_buf.data() + s * b.bytes, i, first_slot + static_cast<int64_t>(s), tag, b.bytes);
            }
            size_t dst_off = 0;
            if (b.kv_cow && kv_cow_pfx_) {
                CHECK(start >= kv_cow_pfx_len_, "write_rows must not overwrite frozen CoW prefix");
                const int64_t pfx_slots = kv_cow_pfx_len_ / b.per;
                dst_off = static_cast<size_t>(first_slot - pfx_slots) * b.bytes;
            } else {
                dst_off = static_cast<size_t>(first_slot) * b.bytes;
            }
            CHECK(dst_off + host_buf.size() <= kv_[b.kv_idx].mapped, "write_rows fits within mapped VMM range");
            ck_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(b.p) + dst_off, host_buf.data(), host_buf.size(),
                                    cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st_)),
                    "write_rows H2D");
        }
        ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "write_rows sync");
        pos_ = end;
        draft_pos_ = end;
    }

    // Write non-zero poison bytes into Buf 2 (draft) logical rows [from, to) inside the active suffix buffer.
    void poison_draft_suffix_range(int64_t from, int64_t to, uint8_t byte = 0xeeu) {
        const Buf& b = bufs_.at(2);
        CHECK(b.draft && b.kv_cow && b.kv_idx < kv_.size(), "Buf 2 is draft CoW buffer");
        const int64_t pfx_len = kv_cow_pfx_ ? kv_cow_pfx_len_ : 0;
        CHECK(from >= pfx_len && to >= from, "poison_draft_suffix_range bounds");
        const size_t off = static_cast<size_t>(from - pfx_len) * b.bytes;
        const size_t avail = kv_[b.kv_idx].mapped > off ? (kv_[b.kv_idx].mapped - off) : 0;
        const size_t len = std::min(avail, static_cast<size_t>(to - from) * b.bytes);
        if (len == 0) return;
        std::vector<uint8_t> poison(len, byte);
        ck_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(b.p) + off, poison.data(), len, cudaMemcpyHostToDevice,
                                static_cast<cudaStream_t>(st_)),
                "poison draft suffix");
        ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "poison draft suffix sync");
    }

    void verify_rows(int seq, int64_t expected_pos, const std::function<uint32_t(int64_t)>& tag_for_row,
                     int64_t non_cow_start = 0, bool check_draft_tail_zero = true,
                     int64_t draft_valid_end = -1) const {
        CHECK(seq >= 0 && seq < static_cast<int>(seqs_.size()), "verify_rows valid seq");
        ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows pre-sync");
        const std::vector<Buf>& bs = (seq == bound_) ? bufs_ : seqs_[static_cast<size_t>(seq)].bufs;
        const std::shared_ptr<PfxSlab>& slab =
            (seq == bound_) ? kv_cow_pfx_ : seqs_[static_cast<size_t>(seq)].kv_cow_pfx;

        std::vector<uint8_t> got;
        std::vector<uint8_t> exp;
        for (size_t i = 0; i < bs.size(); ++i) {
            const Buf& b = bs[i];
            const KvCowBufView v = kv_cow_buf_view(seq, i);
            const int64_t eff_end = (b.draft && draft_valid_end >= 0) ? draft_valid_end : expected_pos;
            if (b.kv_cow && v.pfx != nullptr && v.pfx_len > 0) {
                CHECK(v.pfx_len <= eff_end && eff_end <= expected_pos, "verify_rows pfx_len <= eff_end <= expected_pos");
                CHECK((v.pfx_len % b.per) == 0, "verify_rows pfx_len aligned");

                // 1. Prefix segment [0, pfx_len)
                const int64_t pfx_slots = v.pfx_len / b.per;
                const size_t pfx_bytes = static_cast<size_t>(pfx_slots) * b.bytes;
                got.resize(pfx_bytes);
                exp.resize(pfx_bytes);
                if (pfx_bytes > 0) {
                    ck_cuda(cudaMemcpyAsync(got.data(), v.pfx, pfx_bytes, cudaMemcpyDeviceToHost,
                                            static_cast<cudaStream_t>(st_)),
                            "verify_rows pfx D2H");
                    ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows pfx sync");
                    for (int64_t s = 0; s < pfx_slots; ++s) {
                        fill_slot_pattern(exp.data() + static_cast<size_t>(s) * b.bytes, i, s,
                                          tag_for_row(s * b.per), b.bytes);
                    }
                    CHECK(std::memcmp(got.data(), exp.data(), pfx_bytes) == 0, "prefix segment bit-exact");
                }
                // Check promoted draft prefix slab tail is zeroed (promoted slabs have backing_rows == pfx_len).
                if (check_draft_tail_zero && b.draft && slab && slab->backing_rows == v.pfx_len &&
                    i < slab->cap.size() && slab->cap[i] > pfx_bytes) {
                    const size_t tail_bytes = slab->cap[i] - pfx_bytes;
                    got.resize(tail_bytes);
                    ck_cuda(cudaMemcpyAsync(got.data(), static_cast<const uint8_t*>(v.pfx) + pfx_bytes, tail_bytes,
                                            cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st_)),
                            "verify_rows draft pfx tail D2H");
                    ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows draft pfx tail sync");
                    CHECK(all_bytes_zero(got), "promoted draft prefix tail is zeroed");
                }

                // 2. Suffix segment [pfx_len, eff_end)
                const int64_t sfx_slots =
                    (eff_end > v.pfx_len) ? ((eff_end - v.pfx_len + b.per - 1) / b.per) : 0;
                const size_t sfx_bytes = static_cast<size_t>(sfx_slots) * b.bytes;
                if (sfx_bytes > 0) {
                    CHECK(v.sfx != nullptr && v.sfx_cap >= sfx_bytes, "verify_rows suffix mapped capacity");
                    got.resize(sfx_bytes);
                    exp.resize(sfx_bytes);
                    ck_cuda(cudaMemcpyAsync(got.data(), v.sfx, sfx_bytes, cudaMemcpyDeviceToHost,
                                            static_cast<cudaStream_t>(st_)),
                            "verify_rows sfx D2H");
                    ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows sfx sync");
                    for (int64_t s = 0; s < sfx_slots; ++s) {
                        const int64_t logical_slot = pfx_slots + s;
                        fill_slot_pattern(exp.data() + static_cast<size_t>(s) * b.bytes, i, logical_slot,
                                          tag_for_row(logical_slot * b.per), b.bytes);
                    }
                    CHECK(std::memcmp(got.data(), exp.data(), sfx_bytes) == 0, "suffix segment bit-exact");
                }
                if (check_draft_tail_zero && b.draft && v.sfx != nullptr && v.sfx_cap > sfx_bytes) {
                    const size_t tail_bytes = v.sfx_cap - sfx_bytes;
                    got.resize(tail_bytes);
                    ck_cuda(cudaMemcpyAsync(got.data(), static_cast<const uint8_t*>(v.sfx) + sfx_bytes, tail_bytes,
                                            cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st_)),
                            "verify_rows draft sfx tail D2H");
                    ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows draft sfx tail sync");
                    CHECK(all_bytes_zero(got), "draft suffix tail (and draft gap) is zeroed");
                }
            } else {
                const int64_t start = b.kv_cow ? 0 : non_cow_start;
                if (eff_end <= start) continue;
                const int64_t first_slot = start / b.per;
                const int64_t end_slot = (eff_end + b.per - 1) / b.per;
                const size_t n_slots = static_cast<size_t>(end_slot - first_slot);
                const size_t off = static_cast<size_t>(first_slot) * b.bytes;
                const size_t nbytes = n_slots * b.bytes;
                CHECK(v.sfx != nullptr && v.sfx_cap >= off + nbytes, "verify_rows full/non-CoW mapped capacity");
                got.resize(nbytes);
                exp.resize(nbytes);
                ck_cuda(cudaMemcpyAsync(got.data(), static_cast<const uint8_t*>(v.sfx) + off, nbytes,
                                        cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st_)),
                        "verify_rows full D2H");
                ck_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(st_)), "verify_rows full sync");
                for (size_t s = 0; s < n_slots; ++s) {
                    const int64_t logical_slot = first_slot + static_cast<int64_t>(s);
                    fill_slot_pattern(exp.data() + s * b.bytes, i, logical_slot, tag_for_row(logical_slot * b.per),
                                      b.bytes);
                }
                CHECK(std::memcmp(got.data(), exp.data(), nbytes) == 0, "full/non-CoW buffer bit-exact");
            }
        }
    }

    size_t vpool_bytes_for_test() const { return vpool_bytes(); }
    size_t pool_bytes_total_for_test() const { return pool_bytes_total(); }
    size_t active_align_for_test() const { return pool_on_ ? pg_ : grain_; }
    size_t slabs_count_for_test() const { return kv_cow_slabs_.size(); }
    bool slabs_contains_for_test(uint64_t id) const { return kv_cow_slabs_.find(id) != kv_cow_slabs_.end(); }
    size_t live_bytes_for_test() const { return kv_cow_live_bytes_; }

    int slab_seq_refs_for_test(uint64_t id) const {
        const auto it = kv_cow_slabs_.find(id);
        if (it != kv_cow_slabs_.end() && it->second) return it->second->seq_refs;
        if (kv_cow_pfx_ && kv_cow_pfx_->id == id) return kv_cow_pfx_->seq_refs;
        for (const Seq& q : seqs_) {
            if (q.kv_cow_pfx && q.kv_cow_pfx->id == id) return q.kv_cow_pfx->seq_refs;
        }
        return -1;
    }

    uint64_t seq_pfx_id_for_test(int s) const {
        const auto& p = (s == bound_) ? kv_cow_pfx_ : seqs_.at(static_cast<size_t>(s)).kv_cow_pfx;
        return p ? p->id : 0;
    }

    int64_t seq_pfx_len_for_test(int s) const { return seq_kv_cow_pfx_len(s); }

    size_t bound_kv_cow_mapped_bytes_for_test() const {
        size_t sum = 0;
        for (const Buf& b : bufs_) {
            if (b.kv_cow && b.kv_idx < kv_.size()) sum += kv_[b.kv_idx].mapped;
        }
        return sum;
    }

    size_t expected_exact_promote_bytes(int64_t at) const {
        const size_t align = active_align_for_test();
        size_t exact = 0;
        for (const Buf& b : bufs_) {
            if (!b.kv_cow) continue;
            const size_t raw = static_cast<size_t>(at / b.per) * b.bytes;
            const size_t aligned = ((raw + align - 1) / align) * align;
            exact += std::min(aligned, kv_[b.kv_idx].reserved);
        }
        return exact;
    }

    size_t expected_promote_vram_need(int64_t at) const {
        const size_t align = active_align_for_test();
        const int64_t rem_ctx = std::max<int64_t>(0, opt_.max_context - at);
        const int64_t sfx_rows = (pos_ > at && rem_ctx > 0) ? std::min<int64_t>(rem_ctx, kv_rows_for(pos_ - at)) : 0;
        size_t need = expected_exact_promote_bytes(at);
        for (const Buf& b : bufs_) {
            if (!b.kv_cow) continue;
            if (sfx_rows > 0) {
                const size_t raw = static_cast<size_t>((sfx_rows + b.per - 1) / b.per) * b.bytes;
                const size_t aligned = ((raw + align - 1) / align) * align;
                need += std::min(aligned, kv_[b.kv_idx].reserved);
            }
        }
        return need;
    }

    void check_zero_mapped_cow_suffix() const {
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = bufs_[i];
            if (!b.kv_cow) continue;
            CHECK(b.kv_idx < kv_.size(), "suffix kv_idx valid");
            const Kv& k = kv_[b.kv_idx];
            CHECK(k.mapped == 0, "exact-length promotion leaves suffix mapped == 0");
            CHECK(k.base != 0, "exact-length promotion keeps suffix VA base != 0");
            CHECK(b.p == reinterpret_cast<void*>(k.base), "bufs_[i].p matches suffix kv base");
        }
    }

    void set_throw_on_next_alloc_caches(bool v) { throw_on_next_alloc_caches_ = v; }
    bool throw_on_next_alloc_caches_pending() const { return throw_on_next_alloc_caches_; }
    void set_throw_on_next_kv_cow_changed(bool v) { throw_on_next_kv_cow_changed_ = v; }
    bool throw_on_next_kv_cow_changed_pending() const { return throw_on_next_kv_cow_changed_; }
    int kv_cow_changed_calls_for_test() const { return kv_cow_changed_calls_; }
    void set_on_next_sync_kv_stream(std::function<void()> fn) { on_next_sync_kv_stream_ = std::move(fn); }
    bool on_next_sync_kv_stream_pending() const { return static_cast<bool>(on_next_sync_kv_stream_); }

    void hold_for_test(int s) { hold(s); }
    void detach_bound_kv_cow_pfx_for_test() { detach_bound_kv_cow_pfx(); }
    void unmap_buf_kv_for_test(size_t buf_idx) { vmm_unmap(kv_.at(bufs_.at(buf_idx).kv_idx), 0); }
    void set_draft_pos_for_test(int64_t p) { draft_pos_ = p; }
    int64_t draft_pos_for_test() const { return draft_pos_; }
    void set_ahead_pos_for_test(int64_t p) { ahead_pos_ = p; }
    int64_t ahead_pos_for_test() const { return ahead_pos_; }

    // RAII helper to temporarily shrink vpool_ below a target need and cap stage_pool_bytes_ so ensure_vram_for_kv
    // cannot silently claim extra handles from the GPU during refusal/reclaim tests.
    struct ScopedShrinkPool {
        MockKvCowEngineBase& eng;
        std::vector<unsigned long long> withheld;
        size_t old_stage_pool_bytes = 0;

        ScopedShrinkPool(MockKvCowEngineBase& e, size_t keep_bytes)
            : eng(e), old_stage_pool_bytes(e.stage_pool_bytes_) {
            const size_t keep_handles = (e.pg_ > 0) ? (keep_bytes / e.pg_) : 0;
            while (e.vpool_.size() > keep_handles) {
                withheld.push_back(e.vpool_.back());
                e.vpool_.pop_back();
            }
            e.stage_pool_bytes_ = std::max<size_t>(1, e.pool_bytes_total());
        }
        ~ScopedShrinkPool() {
            while (!withheld.empty()) {
                eng.vpool_.push_back(withheld.back());
                withheld.pop_back();
            }
            eng.stage_pool_bytes_ = old_stage_pool_bytes;
        }
        ScopedShrinkPool(const ScopedShrinkPool&) = delete;
        ScopedShrinkPool& operator=(const ScopedShrinkPool&) = delete;
    };

    // RAII helper to temporarily mutate a single field for metadata edge/failure tests.
    template <typename T>
    struct ScopedOverride {
        T& ref;
        T saved;
        ScopedOverride(T& target, T next_val) : ref(target), saved(target) { ref = next_val; }
        ~ScopedOverride() { ref = saved; }
        ScopedOverride(const ScopedOverride&) = delete;
        ScopedOverride& operator=(const ScopedOverride&) = delete;
    };

    Buf& mutable_buf_for_test(size_t i) { return bufs_.at(i); }
    Kv& mutable_kv_for_test(size_t kv_idx) { return kv_.at(kv_idx); }
    size_t kv_size_for_test() const { return kv_.size(); }
    size_t& mutable_pg_for_test() { return pg_; }

protected:
    void alloc_caches() override {
        if (throw_on_next_alloc_caches_) {
            throw_on_next_alloc_caches_ = false;
            throw std::runtime_error("injected alloc_caches failure");
        }
        {
            KvCowAllocGuard cow_guard(alloc_for_kv_cow_, true);
            buf_ptrs_[0] = kv_alloc(kBuf0Bytes, kBuf0Per);
            buf_ptrs_[1] = kv_alloc(kBuf1Bytes, kBuf1Per);
            {
                DraftAllocGuard draft_guard(alloc_for_draft_, true);
                buf_ptrs_[2] = kv_alloc(kBuf2Bytes, kBuf2Per);
            }
        }
        buf_ptrs_[3] = kv_alloc(kBuf3Bytes, kBuf3Per);
    }

    void sync_kv_stream_for_cow() override {
        if (on_next_sync_kv_stream_) {
            auto fn = std::move(on_next_sync_kv_stream_);
            on_next_sync_kv_stream_ = nullptr;
            fn();
        }
    }

    void on_kv_cow_changed() override {
        ++kv_cow_changed_calls_;
        if (throw_on_next_kv_cow_changed_) {
            throw_on_next_kv_cow_changed_ = false;
            throw std::runtime_error("injected on_kv_cow_changed failure");
        }
    }

    bool cow_prefix_on_ = true;
    bool throw_on_next_alloc_caches_ = false;
    bool throw_on_next_kv_cow_changed_ = false;
    int kv_cow_changed_calls_ = 0;
    std::function<void()> on_next_sync_kv_stream_;
    void* buf_ptrs_[4] = {nullptr, nullptr, nullptr, nullptr};
};

class MockKvCowEngine : public MockKvCowEngineBase {
public:
    bool supports_kv_cow_promote() const noexcept override { return promote_on_ && supports_kv_cow_prefix(); }
    bool& mutable_promote_on_for_test() { return promote_on_; }

private:
    bool promote_on_ = true;
};

void release_all_sequences(MockKvCowEngineBase& eng) {
    for (int s = 0; s < MockKvCowEngineBase::kNumSeqs; ++s) {
        eng.bind(s);
        eng.reset();
        (void) eng.release_kv();
    }
    eng.bind(0);
}

void test_default_base_contract() {
    MockKvCowEngineBase eng;
    eng.init(/*use_pool=*/false);

    CHECK(eng.supports_kv_cow_prefix(), "base contract subclass supports KV CoW prefix");
    CHECK(!eng.supports_kv_cow_promote(), "Engine::supports_kv_cow_promote() defaults to false on CUDA");

    eng.write_rows(0, 320, /*tag=*/0);
    const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
    CHECK(slab128 != 0, "initial capture at 128 succeeds on base Engine");
    CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 320,
          "bound metadata after initial capture");

    eng.write_rows(320, 448, /*tag=*/0);
    CHECK(eng.kv_cow_capture_bytes(384) == 0, "base CUDA kv_cow_capture_bytes(384) returns 0 when promote unsupported");
    CHECK(eng.kv_cow_capture_bytes(-1) == 0, "base CUDA kv_cow_capture_bytes(-1) returns 0 when promote unsupported");
    CHECK(eng.capture_kv_cow_prefix_keep_live(384) == 0,
          "base CUDA capture_kv_cow_prefix_keep_live(384) refuses promotion");
    CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
          "base CUDA state preserved after refused promotion");
    eng.verify_rows(0, 448, [](int64_t) { return 0u; });

    eng.reset();
    eng.release_kv_cow_prefix(slab128);
    CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
          "base contract cleanup leaves zero live prefix bytes");
    std::printf("PASS: test_default_base_contract\n");
}

void test_hierarchical_promotion_128_384_512(bool use_pool) {
    MockKvCowEngine eng;
    eng.init(use_pool);
    const size_t init_pool_bytes = eng.vpool_bytes_for_test();
    const auto tag0 = [](int64_t) { return 0u; };

    // Initial capture at 128 from pos=320.
    eng.write_rows(0, 320, /*tag=*/0);
    const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
    CHECK(slab128 != 0, "initial capture 128 succeeds");
    CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 320,
          "seq 0 bound to slab128 at pos 320");
    const size_t bytes128 = eng.kv_cow_prefix_bytes(slab128);
    CHECK(bytes128 > 0 && eng.kv_cow_total_prefix_bytes() == bytes128, "slab128 bytes tracked");
    eng.verify_rows(0, 320, tag0);

    // Sibling seq 1 shares slab128 via copy_seq(0, 1).
    eng.copy_seq(0, 1);
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes128, "copy_seq(0, 1) shares slab128 without extra prefix bytes");
    CHECK(eng.slab_seq_refs_for_test(slab128) == 2, "slab128 seq_refs == 2 after copy_seq");
    eng.verify_rows(1, 320, tag0);

    // Advance seq 0 to 448, check same-length/shorter/unaligned/out-of-range promotion rejections,
    // poison unused draft tail, and promote 128 -> 384.
    eng.bind(0);
    eng.write_rows(320, 448, /*tag=*/0);
    CHECK(eng.capture_kv_cow_prefix_keep_live(128) == 0, "same-length promotion (at == pfx_len) rejected");
    CHECK(eng.capture_kv_cow_prefix_keep_live(64) == 0, "shorter promotion (at < pfx_len) rejected");
    CHECK(eng.capture_kv_cow_prefix_keep_live(130) == 0, "unaligned promotion (at % idx_blk != 0) rejected");
    CHECK(eng.capture_kv_cow_prefix_keep_live(512) == 0, "out-of-range promotion (at > pos_) rejected");
    CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
          "rejected promotions leave slab128 and pos untouched");
    eng.poison_draft_suffix_range(448, 512, 0xeeu);

    const size_t est384 = eng.kv_cow_capture_bytes(384);
    CHECK(est384 > 0 && est384 == eng.expected_exact_promote_bytes(384), "kv_cow_capture_bytes(384) matches exact");
    const int changed_before_384 = eng.kv_cow_changed_calls_for_test();
    const uint64_t slab384 = eng.capture_kv_cow_prefix_keep_live(384);
    CHECK(slab384 != 0 && slab384 != slab128, "promotion 128 -> 384 produces fresh slab");
    CHECK(eng.kv_cow_changed_calls_for_test() > changed_before_384, "promotion notifies on_kv_cow_changed()");
    CHECK(eng.kv_cow_bound_id() == slab384 && eng.kv_cow_bound_len() == 384 && eng.pos() == 448,
          "seq 0 bound to slab384 at pos 448");
    const size_t bytes384 = eng.kv_cow_prefix_bytes(slab384);
    CHECK(bytes384 == est384, "slab384 bytes == kv_cow_capture_bytes(384)");
    CHECK(eng.slab_seq_refs_for_test(slab128) == 1, "slab128 seq_refs decremented to 1");
    CHECK(eng.slab_seq_refs_for_test(slab384) == 1, "slab384 seq_refs == 1");
    eng.verify_rows(0, 448, tag0);

    // Sibling seq 2 shares slab384; sibling seq 1 still retains slab128 intact.
    eng.copy_seq(0, 2);
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes128 + bytes384, "copy_seq(0, 2) adds zero extra prefix bytes");
    CHECK(eng.slab_seq_refs_for_test(slab384) == 2, "slab384 seq_refs == 2");
    eng.verify_rows(2, 448, tag0);
    CHECK(eng.seq_pfx_id_for_test(1) == slab128 && eng.seq_pfx_len_for_test(1) == 128,
          "sibling seq 1 still holds slab128");
    eng.verify_rows(1, 320, tag0);

    // Release cache ref on slab128 while seq 1 still holds it -> retained until seq 1 resets.
    eng.release_kv_cow_prefix(slab128);
    CHECK(!eng.has_kv_cow_prefix(slab128), "has_kv_cow_prefix(slab128) false after cache release");
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes128 + bytes384,
          "slab128 stays live while sibling seq 1 still references it");
    eng.verify_rows(1, 320, tag0);

    eng.bind(1);
    eng.reset();
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes384, "slab128 immediately freed when last seq ref drops");

    // Exact-length promotion 384 -> 512 (0-byte suffix + immediate old_pfx free when cache_refs==0 and seq_refs==1).
    eng.release_kv_cow_prefix(slab384);
    eng.bind(2);
    eng.reset();
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes384 && eng.slab_seq_refs_for_test(slab384) == 1,
          "slab384 held solely by seq 0 before 384 -> 512 promotion");

    eng.bind(0);
    eng.write_rows(448, 512, /*tag=*/0);
    const size_t est512 = eng.kv_cow_capture_bytes(512);
    CHECK(est512 > 0 && est512 == eng.expected_exact_promote_bytes(512), "kv_cow_capture_bytes(512) exact");
    const uint64_t slab512 = eng.capture_kv_cow_prefix_keep_live(512);
    CHECK(slab512 != 0 && slab512 != slab384, "exact-length promotion 384 -> 512 succeeds");
    CHECK(eng.kv_cow_bound_id() == slab512 && eng.kv_cow_bound_len() == 512 && eng.pos() == 512,
          "seq 0 bound to slab512 at pos 512");
    const size_t bytes512 = eng.kv_cow_prefix_bytes(slab512);
    CHECK(bytes512 == est512, "slab512 bytes == kv_cow_capture_bytes(512)");
    CHECK(eng.kv_cow_total_prefix_bytes() == bytes512, "slab384 immediately reclaimed during 384 -> 512 promotion");
    CHECK(eng.slabs_count_for_test() == 1 && !eng.slabs_contains_for_test(slab384) &&
              eng.slabs_contains_for_test(slab512),
          "only slab512 remains in kv_cow_slabs_");
    eng.check_zero_mapped_cow_suffix();
    eng.verify_rows(0, 512, tag0);

    // Post-0-suffix VMM growth via cover(544) inside write_rows(512, 544).
    eng.write_rows(512, 544, /*tag=*/0);
    CHECK(eng.pos() == 544 && eng.kv_cow_bound_id() == slab512 && eng.kv_cow_bound_len() == 512,
          "post-0-suffix VMM growth preserves slab512 binding");
    eng.verify_rows(0, 544, tag0);

    // Full cleanup and handle-leak audit.
    eng.bind(0);
    eng.reset();
    eng.release_kv_cow_prefix(slab512);
    CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
          "all slabs freed after full cleanup");
    release_all_sequences(eng);
    if (use_pool) {
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "zero VMM handle leaks in pooled mode");
    }
    std::printf("PASS: test_hierarchical_promotion_128_384_512 (use_pool=%d)\n", use_pool ? 1 : 0);
}

void test_subprefix_mount_promotion() {
    MockKvCowEngine eng;
    eng.init(/*use_pool=*/true);
    const size_t init_pool_bytes = eng.vpool_bytes_for_test();
    const auto tag0 = [](int64_t) { return 0u; };
    const auto tag_div = [](int64_t row) { return row < 128 ? 0u : 1u; };

    eng.write_rows(0, 320, /*tag=*/0);
    const uint64_t slab256 = eng.capture_kv_cow_prefix_keep_live(256);
    CHECK(slab256 != 0 && eng.kv_cow_bound_len() == 256, "captured slab256 on seq 0");

    // Mount sub-prefix [0, 128) of slab256 onto seq 1 and write divergent suffix [128, 320).
    eng.bind(1);
    CHECK(eng.mount_kv_cow_prefix(slab256, 128), "mount_kv_cow_prefix(slab256, 128) succeeds");
    CHECK(eng.kv_cow_bound_id() == slab256 && eng.kv_cow_bound_len() == 128,
          "seq 1 mounted sub-prefix len 128 < slab->pfx_len 256");
    eng.write_rows(128, 320, /*tag=*/1);
    eng.verify_rows(1, 320, tag_div, /*non_cow_start=*/128);

    // Promote seq 1 from 128 -> 256 and verify original [0, 128) + divergent [128, 320).
    const uint64_t slab256_div = eng.capture_kv_cow_prefix_keep_live(256);
    CHECK(slab256_div != 0 && slab256_div != slab256, "sub-prefix promotion 128 -> 256 succeeds");
    CHECK(eng.kv_cow_bound_id() == slab256_div && eng.kv_cow_bound_len() == 256 && eng.pos() == 320,
          "seq 1 bound to promoted divergent slab256_div");
    eng.verify_rows(1, 320, tag_div, /*non_cow_start=*/128);

    // Seq 0's original slab256 and rows [0, 320) remain completely untouched.
    eng.verify_rows(0, 320, tag0);

    release_all_sequences(eng);
    eng.release_kv_cow_prefix(slab256);
    eng.release_kv_cow_prefix(slab256_div);
    CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
          "subprefix mount test cleanup leaves zero live slabs");
    CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "subprefix mount test leaks zero VMM handles");
    std::printf("PASS: test_subprefix_mount_promotion\n");
}

void test_unaligned_pos_and_draft_gap_promotion() {
    const auto tag0 = [](int64_t) { return 0u; };

    // A. Non-b.per-aligned pos_ (pos_ = 449 while Buf 1 has per = 4):
    //    suffix copy must copy ceil((449 - 384) / 4) = 17 slots in Buf 1 and 65 rows in Buf 0/2.
    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "unaligned pos test: capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        eng.write_rows(448, 449, /*tag=*/0);
        CHECK(eng.pos() == 449, "unaligned pos test: pos_ == 449");

        const uint64_t slab384 = eng.capture_kv_cow_prefix_keep_live(384);
        CHECK(slab384 != 0 && slab384 != slab128, "unaligned pos test: promotion 128 -> 384 succeeds");
        CHECK(eng.kv_cow_bound_id() == slab384 && eng.kv_cow_bound_len() == 384 && eng.pos() == 449,
              "unaligned pos test: bound to slab384 with pos_ == 449");
        eng.verify_rows(0, 449, tag0);

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        eng.release_kv_cow_prefix(slab384);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "unaligned pos test cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "unaligned pos test leaks zero VMM handles");
    }

    // B. draft_pos_ < pos_ (zero_draft_gap) + ahead_pos_ >= pos_ (cleared to -1).
    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "draft gap test: capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        eng.poison_draft_suffix_range(416, 448, 0xccu);
        eng.set_draft_pos_for_test(416);
        eng.set_ahead_pos_for_test(448);

        const uint64_t slab384 = eng.capture_kv_cow_prefix_keep_live(384);
        CHECK(slab384 != 0 && slab384 != slab128, "draft gap test: promotion 128 -> 384 succeeds");
        CHECK(eng.pos() == 448 && eng.draft_pos_for_test() == 416,
              "draft gap test: pos_ == 448 and draft_pos_ == 416 preserved");
        CHECK(eng.ahead_pos_for_test() == -1, "draft gap test: ahead_pos_ >= pos_ cleared to -1");
        eng.verify_rows(0, 448, tag0, /*non_cow_start=*/0, /*check_draft_tail_zero=*/true, /*draft_valid_end=*/416);

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        eng.release_kv_cow_prefix(slab384);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "draft gap test cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "draft gap test leaks zero VMM handles");
    }

    // C. ahead_pos_ < pos_ (preserved across promotion).
    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "ahead_pos preserve test: capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        eng.set_ahead_pos_for_test(400);

        const uint64_t slab384 = eng.capture_kv_cow_prefix_keep_live(384);
        CHECK(slab384 != 0 && slab384 != slab128, "ahead_pos preserve test: promotion 128 -> 384 succeeds");
        CHECK(eng.pos() == 448 && eng.ahead_pos_for_test() == 400,
              "ahead_pos preserve test: ahead_pos_ = 400 < pos_ = 448 preserved");
        eng.verify_rows(0, 448, tag0);

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        eng.release_kv_cow_prefix(slab384);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "ahead_pos preserve test cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "ahead_pos preserve test leaks zero VMM handles");
    }

    std::printf("PASS: test_unaligned_pos_and_draft_gap_promotion\n");
}

void test_kv_cow_capture_bytes_edge_and_overflow() {
    MockKvCowEngine eng;
    eng.init(/*use_pool=*/true);
    const size_t init_pool_bytes = eng.vpool_bytes_for_test();

    eng.write_rows(0, 320, /*tag=*/0);
    const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
    CHECK(slab128 != 0, "capture slab128 for capture_bytes tests");
    eng.write_rows(320, 448, /*tag=*/0);

    const size_t align = eng.active_align_for_test();
    const size_t expected_exact = eng.expected_exact_promote_bytes(384);
    const size_t expected_fallback = eng.kv_cow_prefix_bytes(slab128) + eng.bound_kv_cow_mapped_bytes_for_test();

    CHECK(eng.kv_cow_capture_bytes(384) == expected_exact, "valid aligned at=384 returns exact bytes");
    CHECK(eng.kv_cow_capture_bytes(-1) == expected_fallback, "at == -1 falls back to conservative sum");
    CHECK(eng.kv_cow_capture_bytes(0) == expected_fallback, "at == 0 falls back to conservative sum");
    CHECK(eng.kv_cow_capture_bytes(128) == expected_fallback, "at == kv_cow_pfx_len_ falls back");
    CHECK(eng.kv_cow_capture_bytes(64) == expected_fallback, "at < kv_cow_pfx_len_ falls back");
    CHECK(eng.kv_cow_capture_bytes(MockKvCowEngineBase::kMaxContext + 4) == expected_fallback,
          "at > max_context falls back");
    CHECK(eng.kv_cow_capture_bytes(386) == expected_fallback, "at % idx_blk != 0 falls back");

    {
        MockKvCowEngineBase::ScopedOverride<bool> off(eng.mutable_promote_on_for_test(), false);
        CHECK(eng.kv_cow_capture_bytes(384) == 0, "supports_kv_cow_promote() == false returns 0");
    }
    {
        MockKvCowEngineBase::ScopedOverride<int> per8(eng.mutable_buf_for_test(1).per, 8);
        CHECK(eng.kv_cow_capture_bytes(388) == expected_fallback, "at % b.per != 0 falls back");
    }
    {
        MockKvCowEngineBase::ScopedOverride<size_t> zero_align(eng.mutable_pg_for_test(), 0);
        CHECK(eng.kv_cow_capture_bytes(384) == expected_fallback, "align == 0 falls back");
    }
    {
        MockKvCowEngineBase::ScopedOverride<int> bad_per(eng.mutable_buf_for_test(1).per, 0);
        CHECK(eng.kv_cow_capture_bytes(384) == expected_fallback, "b.per <= 0 falls back");
    }
    {
        const size_t b1_mapped = eng.mutable_kv_for_test(eng.mutable_buf_for_test(1).kv_idx).mapped;
        MockKvCowEngineBase::ScopedOverride<size_t> bad_idx(eng.mutable_buf_for_test(1).kv_idx, eng.kv_size_for_test());
        CHECK(eng.kv_cow_capture_bytes(384) == expected_fallback - b1_mapped,
              "b.kv_idx >= kv_.size() falls back without OOB");
    }

    // Overflow guard 1: slots * b.bytes overflow -> falls back cleanly without wraparound.
    {
        MockKvCowEngineBase::ScopedOverride<size_t> huge_bytes(eng.mutable_buf_for_test(0).bytes, SIZE_MAX / 2 + 1);
        CHECK(eng.kv_cow_capture_bytes(384) == expected_fallback,
              "slots * b.bytes overflow falls back to conservative sum");
    }

    // Overflow guard 2: raw near SIZE_MAX before up_to(raw, align) -> saturates aligned to SIZE_MAX,
    // clamped by reserved (and saturating exact to SIZE_MAX when reserved == SIZE_MAX).
    {
        const size_t kv0 = eng.mutable_buf_for_test(0).kv_idx;
        const size_t orig_res0 = eng.mutable_kv_for_test(kv0).reserved;
        MockKvCowEngineBase::ScopedOverride<int> per0(eng.mutable_buf_for_test(0).per, 384);
        MockKvCowEngineBase::ScopedOverride<size_t> bytes0(eng.mutable_buf_for_test(0).bytes, SIZE_MAX - (align / 2));
        const size_t got_clamped = eng.kv_cow_capture_bytes(384);
        CHECK(got_clamped >= orig_res0 && got_clamped < SIZE_MAX,
              "near-SIZE_MAX raw saturates aligned and clamps to kv.reserved");
        MockKvCowEngineBase::ScopedOverride<size_t> res0(eng.mutable_kv_for_test(kv0).reserved, SIZE_MAX);
        CHECK(eng.kv_cow_capture_bytes(384) == SIZE_MAX, "near-SIZE_MAX raw with SIZE_MAX reserved saturates exact");
    }

    // Overflow guard 3: multi-buffer exact saturating sum (each individual up_to fits, sum overflows SIZE_MAX).
    {
        const size_t kv0 = eng.mutable_buf_for_test(0).kv_idx;
        const size_t kv1 = eng.mutable_buf_for_test(1).kv_idx;
        const size_t half_up = ((SIZE_MAX / 2) / align + 1) * align;
        MockKvCowEngineBase::ScopedOverride<int> per0(eng.mutable_buf_for_test(0).per, 384);
        MockKvCowEngineBase::ScopedOverride<int> per1(eng.mutable_buf_for_test(1).per, 384);
        MockKvCowEngineBase::ScopedOverride<size_t> bytes0(eng.mutable_buf_for_test(0).bytes, half_up);
        MockKvCowEngineBase::ScopedOverride<size_t> bytes1(eng.mutable_buf_for_test(1).bytes, half_up);
        MockKvCowEngineBase::ScopedOverride<size_t> res0(eng.mutable_kv_for_test(kv0).reserved, SIZE_MAX);
        MockKvCowEngineBase::ScopedOverride<size_t> res1(eng.mutable_kv_for_test(kv1).reserved, SIZE_MAX);
        CHECK(eng.kv_cow_capture_bytes(384) == SIZE_MAX, "multi-buffer exact sum saturates to SIZE_MAX");
    }

    // Overflow guard 4: conservative fallback total saturating sum.
    {
        const size_t kv0 = eng.mutable_buf_for_test(0).kv_idx;
        MockKvCowEngineBase::ScopedOverride<size_t> mapped0(eng.mutable_kv_for_test(kv0).mapped, SIZE_MAX - 8);
        CHECK(eng.kv_cow_capture_bytes(-1) == SIZE_MAX, "conservative fallback sum saturates to SIZE_MAX");
    }

    release_all_sequences(eng);
    eng.release_kv_cow_prefix(slab128);
    CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "capture_bytes edge test leaks zero VMM handles");
    std::printf("PASS: test_kv_cow_capture_bytes_edge_and_overflow\n");
}

void test_mid_promotion_rollback_and_revalidation() {
    const auto tag0 = [](int64_t) { return 0u; };

    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();
        const size_t pg = eng.active_align_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "rollback test baseline capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        const size_t need384 = eng.expected_promote_vram_need(384);
        CHECK(need384 >= 2 * pg, "promotion need spans multiple pool handles");

        // 5a. ensure_vram_for_kv refusal when vpool_ < more and stage_pool_bytes_ caps claiming.
        {
            const size_t before_pool = eng.vpool_bytes_for_test();
            const size_t before_live = eng.kv_cow_total_prefix_bytes();
            {
                MockKvCowEngineBase::ScopedShrinkPool shrink(eng, need384 - pg);
                CHECK(eng.vpool_bytes_for_test() < need384, "5a precondition: vpool_bytes() < more");
                CHECK(eng.capture_kv_cow_prefix_keep_live(384) == 0, "5a: ensure_vram_for_kv refusal returns 0");
            }
            CHECK(eng.vpool_bytes_for_test() == before_pool, "5a: vpool_bytes() unchanged");
            CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
                  "5a: state untouched after refusal");
            CHECK(eng.kv_cow_total_prefix_bytes() == before_live, "5a: live prefix bytes unchanged");
            eng.verify_rows(0, 448, tag0);
        }

        // 5b. Phase 1 mid-loop failure: Buffer 0 reserves, maps from vpool_, and queues D2D copy,
        // then Buffer 1's vmm_reserve throws on an architecturally unreservable 4 EiB VA size.
        {
            const size_t before_pool = eng.vpool_bytes_for_test();
            const size_t before_live = eng.kv_cow_total_prefix_bytes();
            const size_t kv1 = eng.mutable_buf_for_test(1).kv_idx;
            const size_t huge_va = sizeof(size_t) >= 8 ? (static_cast<size_t>(1) << 62) : (SIZE_MAX / 2);
            {
                MockKvCowEngineBase::ScopedOverride<size_t> bad_res(eng.mutable_kv_for_test(kv1).reserved, huge_va);
                CHECK(eng.capture_kv_cow_prefix_keep_live(384) == 0, "5b: mid-loop vmm_reserve throw returns 0");
            }
            CHECK(eng.vpool_bytes_for_test() == before_pool,
                  "5b: exact vpool_bytes() restored after Buffer 0 mapped & copied");
            CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
                  "5b: slab128 and pos intact");
            CHECK(eng.kv_cow_total_prefix_bytes() == before_live && eng.slabs_count_for_test() == 1 &&
                      eng.slab_seq_refs_for_test(slab128) == 1,
                  "5b: slab accounting and seq_refs intact");
            eng.verify_rows(0, 448, tag0);
        }

        // 5c. Phase 2 commit failure before bytes_added (alloc_caches() throws once).
        {
            const size_t before_pool = eng.vpool_bytes_for_test();
            const size_t before_live = eng.kv_cow_total_prefix_bytes();
            const int before_refs = eng.slab_seq_refs_for_test(slab128);
            eng.set_throw_on_next_alloc_caches(true);
            CHECK(eng.capture_kv_cow_prefix_keep_live(384) == 0, "5c: alloc_caches() throw rolls back cleanly");
            CHECK(!eng.throw_on_next_alloc_caches_pending(), "5c: injected alloc_caches() exception fired");
            CHECK(eng.vpool_bytes_for_test() == before_pool, "5c: exact vpool_bytes() restored");
            CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
                  "5c: slab128 and pos restored");
            CHECK(eng.kv_cow_total_prefix_bytes() == before_live && eng.live_bytes_for_test() == before_live &&
                      eng.slabs_count_for_test() == 1 && eng.slab_seq_refs_for_test(slab128) == before_refs,
                  "5c: live bytes and seq_refs intact");
            eng.verify_rows(0, 448, tag0);
        }

        // 5d. Phase 2 commit failure after bytes_added (on_kv_cow_changed() throws once).
        {
            const size_t before_pool = eng.vpool_bytes_for_test();
            const size_t before_live = eng.kv_cow_total_prefix_bytes();
            const int before_refs = eng.slab_seq_refs_for_test(slab128);
            eng.set_throw_on_next_kv_cow_changed(true);
            CHECK(eng.capture_kv_cow_prefix_keep_live(384) == 0, "5d: on_kv_cow_changed() throw rolls back cleanly");
            CHECK(!eng.throw_on_next_kv_cow_changed_pending(), "5d: injected on_kv_cow_changed() exception fired");
            CHECK(eng.vpool_bytes_for_test() == before_pool, "5d: exact vpool_bytes() restored");
            CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
                  "5d: slab128 and pos restored");
            CHECK(eng.kv_cow_total_prefix_bytes() == before_live && eng.live_bytes_for_test() == before_live &&
                      eng.slabs_count_for_test() == 1 && eng.slab_seq_refs_for_test(slab128) == before_refs,
                  "5d: kv_cow_live_bytes_ rolled back and old_pfx seq_refs untouched");
            eng.verify_rows(0, 448, tag0);
        }

        // 5e(i-a). Post-sync bound_ != orig_bound check via one-shot sync_kv_stream_for_cow() hook.
        {
            const size_t before_pool = eng.vpool_bytes_for_test();
            const size_t before_live = eng.kv_cow_total_prefix_bytes();
            eng.set_on_next_sync_kv_stream([&]() { eng.hold_for_test(1); });
            const uint64_t r = eng.capture_kv_cow_prefix_keep_live(384);
            CHECK(!eng.on_next_sync_kv_stream_pending(), "5e(i-a): sync_kv_stream_for_cow() hook fired");
            CHECK(r == 0, "5e(i-a): bound_ != orig_bound post-sync check rejected cleanly");
            CHECK(eng.bound() == 1, "5e(i-a): bound_ reflects hook switch to seq 1");
            CHECK(eng.vpool_bytes_for_test() == before_pool && eng.kv_cow_total_prefix_bytes() == before_live,
                  "5e(i-a): zero handles leaked and live bytes unchanged");
            eng.bind(0);
            CHECK(eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 && eng.pos() == 448,
                  "5e(i-a): seq 0 state intact after binding back");
            eng.verify_rows(0, 448, tag0);
        }

        // 5e(ii). Reclaim hook detaches kv_cow_pfx_ on seq 0 -> rejected by kv_cow_pfx_.get() != orig_pfx.get().
        {
            eng.copy_seq(0, 2);
            eng.bind(0);
            int hook_calls = 0;
            {
                MockKvCowEngineBase::ScopedShrinkPool shrink(eng, need384 - 2 * pg);
                CHECK(eng.vpool_bytes_for_test() < need384, "5e(ii): vpool_ initially short so reclaim is required");
                eng.set_kv_reclaim_hook([&](size_t, int, const int*, int) -> size_t {
                    ++hook_calls;
                    eng.hold_for_test(2);
                    eng.reset();
                    const size_t freed = eng.release_kv();
                    eng.hold_for_test(0);
                    eng.detach_bound_kv_cow_pfx_for_test();
                    return freed;
                });
                const uint64_t r = eng.capture_kv_cow_prefix_keep_live(384);
                eng.set_kv_reclaim_hook({});
                CHECK(hook_calls > 0, "5e(ii): reclaim hook was invoked");
                CHECK(r == 0, "5e(ii): detached kv_cow_pfx_ during reclaim rejected cleanly");
                CHECK(eng.bound() == 0 && eng.kv_cow_bound_id() == 0, "5e(ii): bound prefix was detached by hook");
            }
        }

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "5a-5e(ii) cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "5a-5e(ii) leaks zero VMM handles");
    }

    // 5e(i-b). Post-reclaim per-buffer mapped revalidation: reclaim hook frees seq 2 (so ensure_vram_for_kv returns
    // true and KvReclaimScope restores bound_ == 0) AND unmaps seq 0's Buf 0 suffix while keeping kv_cow_pfx_ & pos_
    // intact -> rejected cleanly with 0 by f.add_bytes > kv_[f.kv_idx].mapped.
    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();
        const size_t pg = eng.active_align_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "5e(i-b): capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        const size_t need384 = eng.expected_promote_vram_need(384);

        eng.copy_seq(0, 2);
        eng.bind(0);

        int hook_calls = 0;
        {
            MockKvCowEngineBase::ScopedShrinkPool shrink(eng, need384 - 2 * pg);
            CHECK(eng.vpool_bytes_for_test() < need384, "5e(i-b): vpool_ initially short so reclaim is required");
            eng.set_kv_reclaim_hook([&](size_t, int, const int*, int) -> size_t {
                ++hook_calls;
                eng.hold_for_test(2);
                eng.reset();
                const size_t freed = eng.release_kv();
                eng.hold_for_test(0);
                eng.unmap_buf_kv_for_test(0);
                return freed;
            });
            const uint64_t r = eng.capture_kv_cow_prefix_keep_live(384);
            eng.set_kv_reclaim_hook({});
            CHECK(hook_calls > 0, "5e(i-b): reclaim hook was invoked");
            CHECK(r == 0, "5e(i-b): shrunk Buf 0 mapped during reclaim rejected cleanly");
            CHECK(eng.bound() == 0 && eng.kv_cow_bound_id() == slab128 && eng.kv_cow_bound_len() == 128 &&
                      eng.pos() == 448,
                  "5e(i-b): bound_ / kv_cow_pfx_ / pos_ unchanged so rejection came from per-buffer mapped check");
            CHECK(eng.mutable_kv_for_test(eng.mutable_buf_for_test(0).kv_idx).mapped == 0,
                  "5e(i-b): Buf 0 suffix was unmapped by hook");
        }

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "5e(i-b) cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "5e(i-b) leaks zero VMM handles");
    }

    // 5e(iii). Reclaim hook frees idle seq 2's KV handles into vpool_ while keeping seq 0 intact -> promotion succeeds.
    {
        MockKvCowEngine eng;
        eng.init(/*use_pool=*/true);
        const size_t init_pool_bytes = eng.vpool_bytes_for_test();
        const size_t pg = eng.active_align_for_test();

        eng.write_rows(0, 320, /*tag=*/0);
        const uint64_t slab128 = eng.capture_kv_cow_prefix_keep_live(128);
        CHECK(slab128 != 0, "5e(iii): capture slab128");
        eng.write_rows(320, 448, /*tag=*/0);
        const size_t need384 = eng.expected_promote_vram_need(384);

        eng.copy_seq(0, 2);
        eng.bind(0);

        int hook_calls = 0;
        uint64_t slab384 = 0;
        {
            MockKvCowEngineBase::ScopedShrinkPool shrink(eng, need384 - 2 * pg);
            CHECK(eng.vpool_bytes_for_test() < need384, "5e(iii): vpool_ initially short so reclaim is required");
            eng.set_kv_reclaim_hook([&](size_t, int protect_seq, const int*, int) -> size_t {
                ++hook_calls;
                if (protect_seq == 2) return 0;
                const int prev = eng.bound();
                eng.hold_for_test(2);
                eng.reset();
                const size_t freed = eng.release_kv();
                eng.hold_for_test(prev);
                return freed;
            });
            slab384 = eng.capture_kv_cow_prefix_keep_live(384);
            eng.set_kv_reclaim_hook({});
        }
        CHECK(hook_calls > 0, "5e(iii): reclaim hook was invoked");
        CHECK(slab384 != 0 && slab384 != slab128, "5e(iii): promotion 128 -> 384 succeeds after reclaiming seq 2");
        CHECK(eng.kv_cow_bound_id() == slab384 && eng.kv_cow_bound_len() == 384 && eng.pos() == 448,
              "5e(iii): seq 0 bound to slab384 at pos 448");
        eng.verify_rows(0, 448, tag0);

        release_all_sequences(eng);
        eng.release_kv_cow_prefix(slab128);
        eng.release_kv_cow_prefix(slab384);
        CHECK(eng.kv_cow_total_prefix_bytes() == 0 && eng.slabs_count_for_test() == 0,
              "5e(iii) cleanup leaves zero live slabs");
        CHECK(eng.vpool_bytes_for_test() == init_pool_bytes, "5e(iii) leaks zero VMM handles");
    }

    std::printf("PASS: test_mid_promotion_rollback_and_revalidation\n");
}

#else

class NonCudaContractEngine : public MinimalEngineBase {
public:
    bool cow_prefix_on_ = true;
    bool supports_kv_cow_prefix() const override { return cow_prefix_on_; }
    int64_t kv_cow_idx_block() const override { return 4; }
    int64_t kv_cow_min_len() const override { return 16; }
};

void test_non_cuda_contract() {
    NonCudaContractEngine eng;
#if defined(STRATA_GPU_METAL)
    eng.cow_prefix_on_ = true;
    CHECK(eng.supports_kv_cow_promote() == true, "Metal supports_kv_cow_promote() matches supports_kv_cow_prefix() == true");
    eng.cow_prefix_on_ = false;
    CHECK(eng.supports_kv_cow_promote() == false,
          "Metal supports_kv_cow_promote() matches supports_kv_cow_prefix() == false");
#else
    eng.cow_prefix_on_ = true;
    CHECK(!eng.supports_kv_cow_promote(), "non-KV-CoW backend supports_kv_cow_promote() returns false");
    CHECK(eng.kv_cow_capture_bytes(128) == 0, "non-KV-CoW backend kv_cow_capture_bytes(128) returns 0");
    CHECK(eng.capture_kv_cow_prefix_keep_live(128) == 0,
          "non-KV-CoW backend capture_kv_cow_prefix_keep_live(128) returns 0");
#endif
    std::printf("PASS: test_non_cuda_contract\n");
}

#endif

}  // namespace

int main() {
    try {
#if defined(STRATA_POLY_HAS_KV_COW) && !defined(STRATA_GPU_METAL)
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
            std::printf("SKIP: cuda_kv_cow_promote_test: no CUDA device available\n");
            return 77;
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            std::printf("SKIP: cuda_kv_cow_promote_test: cudaSetDevice(0) failed\n");
            return 77;
        }
        if (cuInit(0) != CUDA_SUCCESS) {
            std::printf("SKIP: cuda_kv_cow_promote_test: cuInit(0) failed\n");
            return 77;
        }
        CUdevice dev = 0;
        int vmm = 0;
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
            !vmm) {
            std::printf("SKIP: cuda_kv_cow_promote_test: CUDA VMM unsupported on device 0\n");
            return 77;
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        size_t grain = 0;
        if (cuMemGetAllocationGranularity(&grain, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            grain == 0) {
            std::printf("SKIP: cuda_kv_cow_promote_test: could not query CUDA VMM granularity\n");
            return 77;
        }

        test_default_base_contract();
        test_hierarchical_promotion_128_384_512(/*use_pool=*/false);
        test_hierarchical_promotion_128_384_512(/*use_pool=*/true);
        test_subprefix_mount_promotion();
        test_unaligned_pos_and_draft_gap_promotion();
        test_kv_cow_capture_bytes_edge_and_overflow();
        test_mid_promotion_rollback_and_revalidation();
#else
        test_non_cuda_contract();
#endif
        std::printf("ALL PASSED (%d checks)\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cuda_kv_cow_promote_test failed: %s\n", e.what());
        return 1;
    }
}
