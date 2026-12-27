// metal/src/poly/qsa_a10_q8_mpp.cpp - Opt-in Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence Q8_0 QSA decode attention (R <= 512 via device-side descriptors).
#include "qsa_a10_q8_mpp.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibQdev = "poly_qsa_a10_q8_mpp_qdev";

constexpr const char* kQdevKernels[] = {
    "q4_qsa_a10_pack_q_q8_mpp",
    "q4_qsa_a10_attend_seqs_mpp_q8_qdev",
    "q4_qsa_a10_attend_seqs_mpp_q8_qdev_cow",
};

constexpr const char* kBaseMergeKernels[] = {
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

std::atomic<int> g_override_q8_mpp{-1};

bool q8_mpp_flag_on() noexcept {
    const int ov = g_override_q8_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_Q8_MPP");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().qsa_a10_q8_mpp;
}

bool q8_mpp_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

struct QsaQ8PackQArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    int32_t     rows = 0;
    int32_t     rows_pad = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
};
static_assert(sizeof(QsaQ8PackQArgs) == 32);

struct QsaA10Q8SeqsQdevArgs {
    const void* q_h = nullptr;
    const void* groups = nullptr;
    const void* sel_ids = nullptr;
    const void* sel_count = nullptr;
    void*       part_acc = nullptr;
    void*       part_m = nullptr;
    void*       part_l = nullptr;
    uint64_t    k_cs = 0;
    uint64_t    v_cs = 0;
    int32_t     sel_cap = 0;
    int32_t     n_splits = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     rows = 0;
    int32_t     rows_pad = 0;
    int32_t     n_groups = 0;
    float       scale = 0.0f;
};
static_assert(sizeof(QsaA10Q8SeqsQdevArgs) == 104);

bool base_merge_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = metal_detail::qsa_a10_source();
            std::string err;
            for (const char* k : kBaseMergeKernels) {
                auto* p = metal_detail::pipeline("poly_qsa_a10", src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr) return false;
                if (std::strcmp(k, "q4_qsa_a10_merge_gate_q8") == 0 && gpu::metal::max_threads(p) < 256u) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool check_mpp_guards(const float* q, const int32_t* sel_ids, const int32_t* sel_count,
                      const float* qg, void* out_xh, float* out_f32, void* q8_out,
                      float* part_buf, int dim, int n_head, int n_kv, int rows, int sel_cap,
                      bool& want_xh, bool& want_q8, bool& want_f32,
                      bool require_part_buf = true) noexcept {
    if (dim != 256 || rows < 1 || rows > metal_detail::QsaA10Q8SeqsDevDesc::kMaxRows ||
        sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) {
        return false;
    }
    const int G = n_head / n_kv;
    if (G < 1 || G > 8) return false;
    if (!q || !sel_ids || !sel_count) return false;
    if (require_part_buf && !part_buf) return false;
    if ((uintptr_t(q) & 15u) != 0u) return false;
    if ((uintptr_t(sel_ids) & 3u) != 0u) return false;
    if ((uintptr_t(sel_count) & 3u) != 0u) return false;
    if (part_buf && (uintptr_t(part_buf) & 15u) != 0u) return false;

    want_xh = (out_xh != nullptr);
    want_q8 = (!want_xh && q8_out != nullptr);
    want_f32 = (!want_xh && !want_q8 && out_f32 != nullptr);
    if (!want_xh && !want_q8 && !want_f32) return false;

    if (want_xh) {
        if (!qg || (uintptr_t(qg) & 15u) != 0u) return false;
        if ((uintptr_t(out_xh) & 7u) != 0u) return false;
        if (out_f32 && (uintptr_t(out_f32) & 15u) != 0u) return false;
    } else if (want_q8) {
        if (!qg || (uintptr_t(qg) & 3u) != 0u) return false;
        if ((uintptr_t(q8_out) & 3u) != 0u) return false;
        if (out_f32 && (uintptr_t(out_f32) & 3u) != 0u) return false;
    } else {
        if ((uintptr_t(out_f32) & 15u) != 0u) return false;
    }
    return true;
}

// Per-stream lazy host descriptor ring (single contiguous 2.5 MiB buffer + per-slot completion event)
// + lazy Q_h staging buffer + fallback part_buf.
// Allocates 0 GPU bytes until first valid opt-in launch; released on stream/engine teardown.
struct Q8MppHostRing {
    static constexpr uint32_t kSlots = 64u;
    static constexpr size_t kSlotBytes =
        size_t(metal_detail::QsaA10Q8SeqsGroupDesc::kMaxGroups) * sizeof(metal_detail::QsaA10Q8SeqsGroupDesc);
    static constexpr size_t kRingBytes = size_t(kSlots) * kSlotBytes;

    struct StreamState {
        void*      groups_buf = nullptr;
        gpu::Event slot_ev[kSlots]{};
        bool       slot_used[kSlots]{};
        uint32_t   next = 0;
        void*      q_h_buf = nullptr;
        size_t     q_h_cap = 0;
        float*     scratch_part = nullptr;
        size_t     scratch_floats = 0;

        bool empty() const noexcept {
            if (groups_buf || q_h_buf || scratch_part) return false;
            for (gpu::Event ev : slot_ev) {
                if (ev) return false;
            }
            return true;
        }

        void free_all() noexcept {
            if (groups_buf) {
                (void) gpu::free_device(groups_buf);
                groups_buf = nullptr;
            }
            for (uint32_t i = 0; i < kSlots; ++i) {
                if (slot_ev[i]) {
                    (void) gpu::event_destroy(slot_ev[i]);
                    slot_ev[i] = nullptr;
                }
                slot_used[i] = false;
            }
            next = 0;
            if (q_h_buf) {
                (void) gpu::free_device(q_h_buf);
                q_h_buf = nullptr;
                q_h_cap = 0;
            }
            if (scratch_part) {
                (void) gpu::free_device(scratch_part);
                scratch_part = nullptr;
                scratch_floats = 0;
            }
        }
    };

    std::mutex mu;
    std::atomic<bool> has_allocs{false};
    std::unordered_map<void*, StreamState> by_stream;

    ~Q8MppHostRing() {
        if (!has_allocs.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!by_stream.empty()) {
            (void) gpu::device_synchronize();
            for (auto& kv : by_stream) kv.second.free_all();
            by_stream.clear();
        }
        has_allocs.store(false, std::memory_order_release);
    }

    void release_stream(void* stream) noexcept {
        if (!has_allocs.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_stream.find(stream);
        if (it == by_stream.end()) return;
        (void) gpu::device_synchronize();
        it->second.free_all();
        by_stream.erase(it);
        if (by_stream.empty()) has_allocs.store(false, std::memory_order_release);
    }

    bool ensure_groups_buf(StreamState& st) {
        if (st.groups_buf) return true;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kRingBytes) != gpu::kSuccess) return false;
        st.groups_buf = p;
        has_allocs.store(true, std::memory_order_release);
        return true;
    }

    bool ensure_slot_event(StreamState& st, uint32_t slot) {
        if (st.slot_ev[slot]) return true;
        gpu::Event ev = nullptr;
        if (gpu::event_create(&ev) != gpu::kSuccess || !ev) return false;
        st.slot_ev[slot] = ev;
        has_allocs.store(true, std::memory_order_release);
        return true;
    }

    void* ensure_qh(StreamState& st, size_t need_bytes, void* stream) {
        if (st.q_h_buf && st.q_h_cap >= need_bytes) return st.q_h_buf;
        if (st.q_h_buf) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            (void) gpu::free_device(st.q_h_buf);
            st.q_h_buf = nullptr;
            st.q_h_cap = 0;
        }
        const size_t alloc_b = std::max<size_t>(
            need_bytes, metal_detail::qsa_a10_q8_mpp_qh_bytes(256, 2));
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) return nullptr;
        st.q_h_buf = p;
        st.q_h_cap = alloc_b;
        has_allocs.store(true, std::memory_order_release);
        return st.q_h_buf;
    }

    float* ensure_part(StreamState& st, size_t need_floats, void* stream) {
        if (st.scratch_part && st.scratch_floats >= need_floats) return st.scratch_part;
        if (st.scratch_part) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            (void) gpu::free_device(st.scratch_part);
            st.scratch_part = nullptr;
            st.scratch_floats = 0;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, need_floats * sizeof(float)) != gpu::kSuccess) return nullptr;
        st.scratch_part = static_cast<float*>(p);
        st.scratch_floats = need_floats;
        has_allocs.store(true, std::memory_order_release);
        return st.scratch_part;
    }
};

Q8MppHostRing& host_ring() {
    static Q8MppHostRing ring;
    return ring;
}

// Target >= 4 TGs/core (8 warps/TG = 32 warps/core) with n_splits <= 8.
// R <= 256 fits in caller's existing score_ workspace (8.31 MiB), while R > 264 lazily
// allocates scratch_part (Gate 0 measured s=2 faster than s=1 at R=344).
int pick_mpp_qdev_splits(int n_groups, int n_kv, int sel_cap, int gpu_cores) noexcept {
    const int base_tgs   = std::max(1, n_groups * n_kv);
    const int target_tgs = std::max(64, gpu_cores * 4);
    const int want       = (target_tgs + base_tgs - 1) / base_tgs;
    const int max_by_sel = std::max(1, (sel_cap + 63) / 64);
    const int hi         = std::min(8, max_by_sel);
    const int lo         = std::min(2, hi);
    return std::clamp(want, lo, hi);
}

bool launch_qdev_impl(const float* q, void* q_h_buf, size_t q_h_bytes,
                      const metal_detail::QsaA10Q8SeqsGroupDesc* d_groups, int n_groups,
                      const void* const* kv_refs, size_t n_kv_refs, bool kv_refs_unique,
                      int rows, bool use_cow,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      const float* qg, void* out_xh, float* out_f32, void* q8_out,
                      float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, float scale, void* stream,
                      int force_splits, bool merge_v2) {
    bool want_xh = false, want_q8 = false, want_f32 = false;
    if (!check_mpp_guards(q, sel_ids, sel_count, qg, out_xh, out_f32, q8_out, part_buf,
                          dim, n_head, n_kv, rows, sel_cap, want_xh, want_q8, want_f32,
                          /*require_part_buf=*/true)) {
        return false;
    }
    if (!d_groups || (uintptr_t(d_groups) & 7u) != 0u ||
        n_groups < 1 || n_groups > metal_detail::QsaA10Q8SeqsGroupDesc::kMaxGroups) {
        return false;
    }
    if (n_kv_refs > 0 && !kv_refs) return false;
    const size_t need_qh = metal_detail::qsa_a10_q8_mpp_qh_bytes(rows, n_kv);
    if (!q_h_buf || (uintptr_t(q_h_buf) & 15u) != 0u || q_h_bytes < need_qh) return false;
    if (!metal_detail::qsa_a10_q8_mpp_qdev_ready()) return false;

    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int n_splits = (force_splits > 0)
        ? std::min({64, force_splits, max_by_buf})
        : std::min(pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores), max_by_buf);
    if (n_splits < 1) return false;

    const int rows_pad = rows + 2;
    const size_t q_b   = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t qh_b  = need_qh;

    const size_t ml_floats  = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m   = part_buf + acc_floats;
    float* part_l   = part_m + ml_floats;

    const size_t grp_b = sizeof(metal_detail::QsaA10Q8SeqsGroupDesc) * size_t(n_groups);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b  = 4ULL * ml_floats;

    // Validate & deduplicate kv_refs BEFORE encoding any dispatch (fail closed without silent truncation).
    // Stack fast path covers <= 512 refs (typical batches) with 0 heap allocations; std::vector handles 513..4096.
    constexpr size_t kMaxKvRefs  = size_t(metal_detail::QsaA10Q8SeqsGroupDesc::kMaxGroups) * 8u;  // 4096
    constexpr size_t kStackKvCap = 512u;
    constexpr size_t kFixedRefs  = 7u;

    const void*        stack_refs[kFixedRefs + kStackKvCap];
    gpu::metal::Access stack_modes[kFixedRefs + kStackKvCap];
    size_t             stack_sizes[kFixedRefs + kStackKvCap];

    std::vector<const void*>        heap_refs;
    std::vector<gpu::metal::Access> heap_modes;
    std::vector<size_t>             heap_sizes;

    const void**        refs_p  = stack_refs;
    gpu::metal::Access* modes_p = stack_modes;
    size_t*             sizes_p = stack_sizes;
    size_t              n_kv_out = 0;

    if (n_kv_refs > 0) {
        if (kv_refs_unique) {
            if (n_kv_refs > kMaxKvRefs) return false;
            if (n_kv_refs <= kStackKvCap) {
                for (size_t i = 0; i < n_kv_refs; ++i) {
                    if (kv_refs[i]) stack_refs[kFixedRefs + n_kv_out++] = kv_refs[i];
                }
            } else {
                heap_refs.resize(kFixedRefs + n_kv_refs);
                heap_modes.resize(kFixedRefs + n_kv_refs);
                heap_sizes.resize(kFixedRefs + n_kv_refs);
                for (size_t i = 0; i < n_kv_refs; ++i) {
                    if (kv_refs[i]) heap_refs[kFixedRefs + n_kv_out++] = kv_refs[i];
                }
                refs_p  = heap_refs.data();
                modes_p = heap_modes.data();
                sizes_p = heap_sizes.data();
            }
        } else if (n_kv_refs <= kStackKvCap) {
            for (size_t i = 0; i < n_kv_refs; ++i) {
                if (kv_refs[i]) stack_refs[kFixedRefs + n_kv_out++] = kv_refs[i];
            }
            if (n_kv_out > 1) {
                std::sort(stack_refs + kFixedRefs, stack_refs + kFixedRefs + n_kv_out);
                n_kv_out = size_t(std::unique(stack_refs + kFixedRefs, stack_refs + kFixedRefs + n_kv_out) -
                                  (stack_refs + kFixedRefs));
            }
        } else {
            std::vector<const void*> tmp;
            tmp.reserve(n_kv_refs);
            for (size_t i = 0; i < n_kv_refs; ++i) {
                if (kv_refs[i]) tmp.push_back(kv_refs[i]);
            }
            if (tmp.size() > 1) {
                std::sort(tmp.begin(), tmp.end());
                tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
            }
            if (tmp.size() > kMaxKvRefs) return false;
            n_kv_out = tmp.size();
            if (n_kv_out <= kStackKvCap) {
                for (size_t i = 0; i < n_kv_out; ++i) {
                    stack_refs[kFixedRefs + i] = tmp[i];
                }
            } else {
                heap_refs.resize(kFixedRefs + n_kv_out);
                heap_modes.resize(kFixedRefs + n_kv_out);
                heap_sizes.resize(kFixedRefs + n_kv_out);
                for (size_t i = 0; i < n_kv_out; ++i) {
                    heap_refs[kFixedRefs + i] = tmp[i];
                }
                refs_p  = heap_refs.data();
                modes_p = heap_modes.data();
                sizes_p = heap_sizes.data();
            }
        }
        for (size_t i = 0; i < n_kv_out; ++i) {
            modes_p[kFixedRefs + i] = gpu::metal::Access::R;
            sizes_p[kFixedRefs + i] = 0ULL;
        }
    }

    refs_p[0] = q_h_buf;   modes_p[0] = gpu::metal::Access::R; sizes_p[0] = qh_b;
    refs_p[1] = d_groups;  modes_p[1] = gpu::metal::Access::R; sizes_p[1] = grp_b;
    refs_p[2] = sel_ids;   modes_p[2] = gpu::metal::Access::R; sizes_p[2] = ids_b;
    refs_p[3] = sel_count; modes_p[3] = gpu::metal::Access::R; sizes_p[3] = cnt_b;
    refs_p[4] = part_acc;  modes_p[4] = gpu::metal::Access::W; sizes_p[4] = acc_b;
    refs_p[5] = part_m;    modes_p[5] = gpu::metal::Access::W; sizes_p[5] = ml_b;
    refs_p[6] = part_l;    modes_p[6] = gpu::metal::Access::W; sizes_p[6] = ml_b;
    const size_t n_refs = kFixedRefs + n_kv_out;

    // 1. Pack float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256].
    {
        QsaQ8PackQArgs pa{q, q_h_buf, rows, rows_pad, n_head, n_kv};
        const void* prefs[2] = {q, q_h_buf};
        const gpu::metal::Access pmodes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t psizes[2] = {q_b, qh_b};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, q_b + qh_b, 0ULL);
        }
        metal_detail::dispatch(kLibQdev, metal_detail::qsa_a10_q8_mpp_source(), "q4_qsa_a10_pack_q_q8_mpp", pa, stream,
                               {uint32_t(rows_pad), uint32_t(n_kv), 1u}, 256u,
                               {prefs, 2u, true, nullptr, pmodes, psizes}, 0u, /*fast_math=*/false);
    }

    // 2. Paired device-half-Q TM=16 NK=32 SG=8 MPP split-K Q8_0 attention.
    QsaA10Q8SeqsQdevArgs a{};
    a.q_h       = q_h_buf;
    a.groups    = d_groups;
    a.sel_ids   = sel_ids;
    a.sel_count = sel_count;
    a.part_acc  = part_acc;
    a.part_m    = part_m;
    a.part_l    = part_l;
    a.k_cs      = uint64_t(n_kv) * 256ULL;
    a.v_cs      = uint64_t(n_kv) * 256ULL;
    a.sel_cap   = sel_cap;
    a.n_splits  = n_splits;
    a.n_head    = n_head;
    a.n_kv      = n_kv;
    a.rows      = rows;
    a.rows_pad  = rows_pad;
    a.n_groups  = n_groups;
    a.scale     = scale;

    const char* ksplit = use_cow
        ? "q4_qsa_a10_attend_seqs_mpp_q8_qdev_cow"
        : "q4_qsa_a10_attend_seqs_mpp_q8_qdev";

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 272ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                      qh_b + grp_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                      4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL);
    }

    metal_detail::dispatch(kLibQdev, metal_detail::qsa_a10_q8_mpp_source(), ksplit, a, stream,
                           {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                           {refs_p, n_refs, true, nullptr, modes_p, sizes_p}, 0u, /*fast_math=*/false);

    // 3. Merge splits (+ optional fused sigmoid gate & half/Q8_1 output).
    // For n_splits < 8, base merge avoids 8.4 KiB TGSM + idle warps; for >= 8 splits, 8-warp w8 wins.
    const bool use_w8 = merge_v2 && (n_splits >= 8) && metal_detail::qsa_a10_merge_v2_ready();
    metal_detail::qsa_a10_launch_merge_raw(part_acc, part_m, part_l, acc_floats, ml_floats,
                                           qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                                           n_splits, n_head, rows, stream, use_w8);
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& qsa_a10_q8_mpp_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_A10_Q8_MPP_SOURCE);
    return src;
}

bool qsa_a10_q8_mpp_qdev_ready() noexcept {
    if (!hw_topo().is_apple10 || mm_backend() != MmBackend::Metal4Mpp) return false;
    static const bool ok = []() noexcept -> bool {
        try {
            const auto& src = qsa_a10_q8_mpp_source();
            std::string err;
            for (const char* k : kQdevKernels) {
                auto* p = pipeline(kLibQdev, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
                    return false;
                }
            }
            return base_merge_ready() && qsa_a10_merge_v2_ready();
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(const float* q, void* q_h_buf, size_t q_h_bytes,
                                             const QsaA10Q8SeqsGroupDesc* d_groups, int n_groups,
                                             const void* const* kv_refs, size_t n_kv_refs,
                                             int rows, bool use_cow,
                                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                             const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                             float* part_buf, size_t part_floats,
                                             int dim, int n_head, int n_kv, float scale, void* stream,
                                             int force_splits, bool merge_v2) {
    return launch_qdev_impl(q, q_h_buf, q_h_bytes, d_groups, n_groups, kv_refs, n_kv_refs,
                            /*kv_refs_unique=*/false, rows, use_cow, sel_ids, sel_cap, sel_count,
                            qg, out_xh, out_f32, q8_out, part_buf, part_floats,
                            dim, n_head, n_kv, scale, stream, force_splits, merge_v2);
}

bool qsa_a10_q8_mpp_flag_on() noexcept {
    return q8_mpp_flag_on();
}

}  // namespace metal_detail

void metal_qsa_a10_q8_mpp_set_override(int v) noexcept {
    g_override_q8_mpp.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_q8_mpp_enabled() noexcept {
    if (!q8_mpp_flag_on()) return false;
    if (!q8_mpp_hw_capable()) return false;
    return metal_detail::qsa_a10_q8_mpp_qdev_ready();
}

void q4_qsa_a10_q8_mpp_warm_pipelines() {
    (void) metal_qsa_a10_q8_mpp_enabled();
}

void q4_qsa_a10_q8_mpp_release_stream(void* stream) noexcept {
    host_ring().release_stream(stream);
}

bool q4_qsa_a10_attend_seqs_q8_mpp_try(const float* q, const metal_detail::QsaA10Q8SeqsDevDesc* h_descs,
                                       int rows, bool use_cow,
                                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                       const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                       float* part_buf, size_t part_floats,
                                       int dim, int n_head, int n_kv, float scale, void* stream) {
    if (!metal_qsa_a10_q8_mpp_enabled()) return false;
    if (!h_descs) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;

    // Validate ALL pointer/dimension/alignment guards BEFORE locking host_ring() or allocating GPU memory.
    bool want_xh = false, want_q8 = false, want_f32 = false;
    if (!check_mpp_guards(q, sel_ids, sel_count, qg, out_xh, out_f32, q8_out, part_buf,
                          dim, n_head, n_kv, rows, sel_cap, want_xh, want_q8, want_f32,
                          /*require_part_buf=*/false)) {
        return false;
    }

    // Validate host descriptors before acquiring any device resources.
    for (int r = 0; r < rows; ++r) {
        const auto& d = h_descs[r];
        if (d.pfx_len < 0) return false;
        if (d.pfx_len == 0) {
            if (!d.k_data || !d.k_scales || !d.v_data || !d.v_scales) return false;
            if (((uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 7u) != 0u) return false;
            if (((uintptr_t(d.k_scales) | uintptr_t(d.v_scales)) & 1u) != 0u) return false;
        } else {
            if (!use_cow) return false;
            if (!d.pfx_k_data || !d.pfx_k_scales || !d.pfx_v_data || !d.pfx_v_scales) return false;
            if (((uintptr_t(d.pfx_k_data) | uintptr_t(d.pfx_v_data)) & 7u) != 0u) return false;
            if (((uintptr_t(d.pfx_k_scales) | uintptr_t(d.pfx_v_scales)) & 1u) != 0u) return false;
            const bool all_sfx_null = (!d.k_data && !d.k_scales && !d.v_data && !d.v_scales);
            const bool all_sfx_nonnull = (d.k_data && d.k_scales && d.v_data && d.v_scales);
            if (!all_sfx_null && !all_sfx_nonnull) return false;
            if (all_sfx_nonnull) {
                if (((uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 7u) != 0u) return false;
                if (((uintptr_t(d.k_scales) | uintptr_t(d.v_scales)) & 1u) != 0u) return false;
            }
        }
    }

    // Build paired same-sequence group table (qt in {1, 2}) and deduplicated kv_refs (stack fast path <= 512).
    constexpr size_t kMaxKvRefs  = size_t(metal_detail::QsaA10Q8SeqsGroupDesc::kMaxGroups) * 8u;  // 4096
    constexpr size_t kStackKvCap = 512u;
    metal_detail::QsaA10Q8SeqsGroupDesc h_groups[metal_detail::QsaA10Q8SeqsGroupDesc::kMaxGroups];
    const void* stack_kv[kStackKvCap];
    std::vector<const void*> heap_kv;
    int n_groups = 0;
    size_t n_kv_refs = 0;

    auto push_kv = [&](const void* ptr) {
        if (!ptr) return;
        if (heap_kv.empty()) {
            if (n_kv_refs < kStackKvCap) {
                stack_kv[n_kv_refs++] = ptr;
                return;
            }
            heap_kv.reserve(std::min<size_t>(size_t(rows) * 8u, kMaxKvRefs));
            heap_kv.assign(stack_kv, stack_kv + n_kv_refs);
        }
        heap_kv.push_back(ptr);
        ++n_kv_refs;
    };

    const void* last_k   = nullptr;
    const void* last_ks  = nullptr;
    const void* last_v   = nullptr;
    const void* last_vs  = nullptr;
    const void* last_pk  = nullptr;
    const void* last_pks = nullptr;
    const void* last_pv  = nullptr;
    const void* last_pvs = nullptr;

    for (int r = 0; r < rows; ) {
        const auto& d0 = h_descs[r];
        int qt = 1;
        if (r + 1 < rows) {
            const auto& d1 = h_descs[r + 1];
            if (d1.k_data == d0.k_data && d1.k_scales == d0.k_scales &&
                d1.v_data == d0.v_data && d1.v_scales == d0.v_scales &&
                d1.pfx_k_data == d0.pfx_k_data && d1.pfx_k_scales == d0.pfx_k_scales &&
                d1.pfx_v_data == d0.pfx_v_data && d1.pfx_v_scales == d0.pfx_v_scales &&
                d1.pfx_len == d0.pfx_len) {
                qt = 2;
            }
        }
        auto& g = h_groups[n_groups++];
        g.k_data       = d0.k_data;
        g.k_scales     = d0.k_scales;
        g.v_data       = d0.v_data;
        g.v_scales     = d0.v_scales;
        g.pfx_k_data   = d0.pfx_len > 0 ? d0.pfx_k_data   : nullptr;
        g.pfx_k_scales = d0.pfx_len > 0 ? d0.pfx_k_scales : nullptr;
        g.pfx_v_data   = d0.pfx_len > 0 ? d0.pfx_v_data   : nullptr;
        g.pfx_v_scales = d0.pfx_len > 0 ? d0.pfx_v_scales : nullptr;
        g.pfx_len      = d0.pfx_len;
        g.row0         = r;
        g.qt           = qt;
        g.pad          = 0;

        // Skip consecutive duplicate sequence / shared-prefix pointers in O(1).
        if (g.k_data       && g.k_data       != last_k)   { push_kv(g.k_data);       last_k   = g.k_data; }
        if (g.k_scales     && g.k_scales     != last_ks)  { push_kv(g.k_scales);     last_ks  = g.k_scales; }
        if (g.v_data       && g.v_data       != last_v)   { push_kv(g.v_data);       last_v   = g.v_data; }
        if (g.v_scales     && g.v_scales     != last_vs)  { push_kv(g.v_scales);     last_vs  = g.v_scales; }
        if (g.pfx_k_data   && g.pfx_k_data   != last_pk)  { push_kv(g.pfx_k_data);   last_pk  = g.pfx_k_data; }
        if (g.pfx_k_scales && g.pfx_k_scales != last_pks) { push_kv(g.pfx_k_scales); last_pks = g.pfx_k_scales; }
        if (g.pfx_v_data   && g.pfx_v_data   != last_pv)  { push_kv(g.pfx_v_data);   last_pv  = g.pfx_v_data; }
        if (g.pfx_v_scales && g.pfx_v_scales != last_pvs) { push_kv(g.pfx_v_scales); last_pvs = g.pfx_v_scales; }
        r += qt;
    }

    const void* const* uniq_kv_ptr = stack_kv;
    if (!heap_kv.empty()) {
        std::sort(heap_kv.begin(), heap_kv.end());
        heap_kv.erase(std::unique(heap_kv.begin(), heap_kv.end()), heap_kv.end());
        n_kv_refs = heap_kv.size();
        if (n_kv_refs > kMaxKvRefs) return false;
        uniq_kv_ptr = heap_kv.data();
    } else if (n_kv_refs > 1) {
        std::sort(stack_kv, stack_kv + n_kv_refs);
        n_kv_refs = size_t(std::unique(stack_kv, stack_kv + n_kv_refs) - stack_kv);
    }

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int want_splits = pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores);
    const size_t need_floats = size_t(rows) * size_t(n_head) * size_t(want_splits) * size_t(dim + 2);
    const size_t need_qh     = metal_detail::qsa_a10_q8_mpp_qh_bytes(rows, n_kv);

    auto& ring = host_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    const bool had_entry = (ring.by_stream.find(stream) != ring.by_stream.end());
    auto& st = ring.by_stream[stream];
    auto cleanup_new_entry = [&]() noexcept {
        if (!had_entry) {
            st.free_all();
            ring.by_stream.erase(stream);
            if (ring.by_stream.empty()) ring.has_allocs.store(false, std::memory_order_release);
        } else if (st.empty()) {
            ring.by_stream.erase(stream);
            if (ring.by_stream.empty()) ring.has_allocs.store(false, std::memory_order_release);
        }
    };

    const uint32_t slot = st.next & (Q8MppHostRing::kSlots - 1u);

    // Ensure ALL ring/staging allocations succeed before touching the descriptor slot.
    if (!ring.ensure_groups_buf(st) || !ring.ensure_slot_event(st, slot)) {
        cleanup_new_entry();
        return false;
    }
    void* q_h = ring.ensure_qh(st, need_qh, stream);
    if (!q_h) {
        cleanup_new_entry();
        return false;
    }
    float* use_part = part_buf;
    size_t use_part_floats = part_floats;
    if (!use_part || use_part_floats < need_floats) {
        use_part = ring.ensure_part(st, need_floats, stream);
        if (!use_part) {
            cleanup_new_entry();
            return false;
        }
        use_part_floats = st.scratch_floats;
    }

    auto* host_base = static_cast<uint8_t*>(gpu::host_view(st.groups_buf));
    if (!host_base) {
        cleanup_new_entry();
        return false;
    }

    // Fence slot reuse against prior GPU work on this slot (no-op when already completed;
    // flushes & waits when >64 unsynchronized async calls wrap the ring).
    if (st.slot_used[slot] && st.slot_ev[slot]) {
        if (gpu::event_synchronize(st.slot_ev[slot]) != gpu::kSuccess) {
            cleanup_new_entry();
            return false;
        }
    }

    const size_t byte_off = size_t(slot) * Q8MppHostRing::kSlotBytes;
    const auto* d_groups = reinterpret_cast<const metal_detail::QsaA10Q8SeqsGroupDesc*>(
        static_cast<const uint8_t*>(st.groups_buf) + byte_off);
    auto* dst = reinterpret_cast<metal_detail::QsaA10Q8SeqsGroupDesc*>(host_base + byte_off);
    for (int i = 0; i < n_groups; ++i) dst[i] = h_groups[i];

    // Arm slot fence/advance before launch_qdev_impl so even a mid-dispatch exception
    // fences and advances the slot instead of allowing overwrite while GPU work is in flight.
    // Disarmed only if launch_qdev_impl returns false normally (guard failure before any dispatch).
    struct SlotGuard {
        Q8MppHostRing::StreamState& st;
        uint32_t slot;
        void* stream;
        bool active = true;
        ~SlotGuard() noexcept {
            if (!active) return;
            (void) gpu::event_record(st.slot_ev[slot], static_cast<gpu::Stream>(stream));
            st.slot_used[slot] = true;
            ++st.next;
        }
    } slot_guard{st, slot, stream};

    const bool launched = launch_qdev_impl(q, q_h, st.q_h_cap, d_groups, n_groups, uniq_kv_ptr, n_kv_refs,
                                           /*kv_refs_unique=*/true, rows, use_cow, sel_ids, sel_cap, sel_count,
                                           qg, out_xh, out_f32, q8_out, use_part, use_part_floats,
                                           dim, n_head, n_kv, scale, stream, want_splits, /*merge_v2=*/true);
    if (!launched) {
        slot_guard.active = false;
        cleanup_new_entry();
        return false;
    }
    return true;
}

}  // namespace strata::poly
