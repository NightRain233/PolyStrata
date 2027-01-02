// metal/src/poly/qsa_a10_nvfp4_mpp.cpp - Opt-in Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence NVFP4-G16 QSA decode attention (R <= 256 via device-side descriptors).
#include "qsa_a10_nvfp4_mpp.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "qsa_attend_a10_nvfp4.hpp"
#include "quantized.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibQdev = "poly_qsa_a10_nvfp4_mpp_qdev";
constexpr const char* kLibQdevPfxF16 = "poly_qsa_a10_nvfp4_mpp_qdev_pfxf16";
constexpr const char* kLibQdevV4 = "poly_qsa_a10_nvfp4_mpp_qdev_v4";

constexpr const char* kQdevKernels[] = {
    "q4_qsa_a10_pack_q_nvfp4_mpp",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_inline",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_inline",
};

constexpr const char* kQdevPfxF16Kernels[] = {
    "q4_qsa_nvfp4_pfx_dq_to_f16",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_inline",
};

constexpr const char* kQdevV4Kernels[] = {
    "q4_qsa_a10_pack_q_with_flags",
    "q4_qsa_a10_attend_seqs_v4",
    "q4_qsa_a10_attend_seqs_v4_cow",
    "q4_qsa_a10_attend_seqs_v4_inline",
    "q4_qsa_a10_attend_seqs_v4_cow_inline",
};

constexpr const char* kBaseMergeKernels[] = {
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

std::atomic<int> g_override_nvfp4_mpp{-1};
std::atomic<int> g_override_nvfp4_pfx_f16{-1};

bool nvfp4_mpp_flag_on() noexcept {
    const int ov = g_override_nvfp4_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_NVFP4_MPP");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().qsa_a10_nvfp4_mpp;
}

bool nvfp4_pfx_f16_flag_on() noexcept {
    const int ov = g_override_nvfp4_pfx_f16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_NVFP4_PFX_F16");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().qsa_nvfp4_pfx_f16;
}

bool nvfp4_mpp_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           !metal_detail::metal_force_m3_enabled() &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

struct QsaPackQArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    int32_t     rows = 0;
    int32_t     rows_pad = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
};
static_assert(sizeof(QsaPackQArgs) == 32);

struct QsaA10SeqsQdevArgs {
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
static_assert(sizeof(QsaA10SeqsQdevArgs) == 104);

struct QsaNvfp4PfxDqArgs {
    const void* pfx_k_nv4  = nullptr;
    const void* pfx_v_nv4  = nullptr;
    void*       f16_k      = nullptr;
    void*       f16_v      = nullptr;
    uint64_t    k_cs       = 0;
    uint64_t    v_cs       = 0;
    int32_t     pfx_len    = 0;
    int32_t     pfx_stride = 0;
    int32_t     n_kv       = 0;
    int32_t     pad        = 0;
};
static_assert(sizeof(QsaNvfp4PfxDqArgs) == 64);

struct QsaA10SeqsQdevF16PfxArgs {
    const void* q_h        = nullptr;
    const void* groups     = nullptr;
    const void* sel_ids    = nullptr;
    const void* sel_count  = nullptr;
    const void* f16_k      = nullptr;
    const void* f16_v      = nullptr;
    void*       part_acc   = nullptr;
    void*       part_m     = nullptr;
    void*       part_l     = nullptr;
    uint64_t    k_cs       = 0;
    uint64_t    v_cs       = 0;
    int32_t     sel_cap    = 0;
    int32_t     n_splits   = 0;
    int32_t     n_head     = 0;
    int32_t     n_kv       = 0;
    int32_t     rows       = 0;
    int32_t     rows_pad   = 0;
    int32_t     n_groups   = 0;
    int32_t     pfx_stride = 0;
    float       scale      = 0.0f;
    int32_t     pfx_len    = 0;
};
static_assert(sizeof(QsaA10SeqsQdevF16PfxArgs) == 128);

struct QsaA10SeqsQdevInlineArgs {
    QsaA10SeqsQdevArgs base{};
    metal_detail::QsaA10SeqsGroupDesc inline_groups[metal_detail::kQsaMppInlineMaxGroups]{};
};
static_assert(sizeof(QsaA10SeqsQdevInlineArgs) == 3176);
static_assert(sizeof(QsaA10SeqsQdevInlineArgs) <= 4096);

struct QsaA10SeqsQdevF16PfxInlineArgs {
    QsaA10SeqsQdevF16PfxArgs base{};
    metal_detail::QsaA10SeqsGroupDesc inline_groups[metal_detail::kQsaMppInlineMaxGroups]{};
};
static_assert(sizeof(QsaA10SeqsQdevF16PfxInlineArgs) == 3200);
static_assert(sizeof(QsaA10SeqsQdevF16PfxInlineArgs) <= 4096);

struct QsaPackQFlagsArgs {
    const void* q_in = nullptr;
    void*       q_out = nullptr;
    const void* sel_ids = nullptr;
    const void* sel_count = nullptr;
    void*       row_flags = nullptr;
    int32_t     rows = 0;
    int32_t     rows_pad = 0;
    int32_t     n_head = 0;
    int32_t     n_kv = 0;
    int32_t     sel_cap = 0;
    int32_t     pad = 0;
};
static_assert(sizeof(QsaPackQFlagsArgs) == 64);

struct QsaA10SeqsV4Args {
    QsaA10SeqsQdevArgs base{};
    const void*        row_flags = nullptr;
};
static_assert(sizeof(QsaA10SeqsV4Args) == 112);

struct QsaA10SeqsV4InlineArgs {
    QsaA10SeqsQdevArgs base{};
    const void*        row_flags = nullptr;
    metal_detail::QsaA10SeqsGroupDesc inline_groups[metal_detail::kQsaMppInlineMaxGroups]{};
};
static_assert(sizeof(QsaA10SeqsV4InlineArgs) == 3184);
static_assert(sizeof(QsaA10SeqsV4InlineArgs) <= 4096);

inline const void* map_metal_dev_ptr(const void* ptr) {
    if (!ptr) return nullptr;
    if (void* mp = gpu::metal_host_ptr(const_cast<void*>(ptr), 1)) return mp;
    return ptr;
}

// Apple10 Metal 4 matmul2d FP16 MPP multi-sequence NVFP4 QSA decode attention:
// Device-half Q (0 B sQ in TGSM -> 19.4 KiB total TGSM), TM=16, NK=32, SG=8 (256 threads),
// safe same-sequence KQT in {1, 2} pairing via QsaA10SeqsGroupDesc, parallel sortedness check,
// longer-row disjoint Split-K value boundaries, branchless 32-lane O(log 32) 2-way merge,
// and exact per-row sequential fallback for qt==1 or unsorted/negative/duplicate sel_ids.
const char* kNvfp4MppQdevMsl = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kQsaLog2E   = 1.4426950408889634f;
constant float kQsaLn2     = 0.6931471805599453f;
constant float kQsaHalfMax = 65504.0f;

// Pure register ALU NVFP4-G16 decode helpers (bit-exact with qsa_a10.metal / qsa_mpp.metal).
inline half qsa_mpp_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 qsa_mpp_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct QsaPackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                rows;
    int                rows_pad;
    int                n_head;
    int                n_kv;
};
static_assert(sizeof(QsaPackQArgs) == 32, "QsaPackQArgs size mismatch");

struct QsaA10SeqsGroupDesc {
    device const void* k_data;
    device const void* v_data;
    device const void* pfx_k_data;
    device const void* pfx_v_data;
    int                pfx_len;
    int                row0;
    int                qt;
    int                pad;
};
static_assert(sizeof(QsaA10SeqsGroupDesc) == 48, "QsaA10SeqsGroupDesc size mismatch");

struct QsaA10SeqsQdevArgs {
    device const void* q_h;
    device const void* groups;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    ulong              k_cs;
    ulong              v_cs;
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    int                rows_pad;
    int                n_groups;
    float              scale;
};
static_assert(sizeof(QsaA10SeqsQdevArgs) == 104, "QsaA10SeqsQdevArgs size mismatch");

struct QsaA10SeqsQdevInlineArgs {
    QsaA10SeqsQdevArgs  base;
    QsaA10SeqsGroupDesc inline_groups[64];
};
static_assert(sizeof(QsaA10SeqsQdevInlineArgs) == 3176, "QsaA10SeqsQdevInlineArgs size mismatch");

inline constant QsaA10SeqsQdevArgs& qdev_base_args(constant QsaA10SeqsQdevArgs& raw) {
    return raw;
}
inline constant QsaA10SeqsQdevArgs& qdev_base_args(constant QsaA10SeqsQdevInlineArgs& raw) {
    return raw.base;
}
inline bool qdev_group_in_bounds(constant QsaA10SeqsQdevArgs& raw, int gi) {
    return gi < raw.n_groups;
}
inline bool qdev_group_in_bounds(constant QsaA10SeqsQdevInlineArgs& raw, int gi) {
    return gi < raw.base.n_groups && gi < 64;
}
inline QsaA10SeqsGroupDesc qdev_load_group(constant QsaA10SeqsQdevArgs& raw, int gi) {
    device const QsaA10SeqsGroupDesc* groups = static_cast<device const QsaA10SeqsGroupDesc*>(raw.groups);
    return groups[gi];
}
inline QsaA10SeqsGroupDesc qdev_load_group(constant QsaA10SeqsQdevInlineArgs& raw, int gi) {
    return raw.inline_groups[gi];
}

// Packs float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256] (clamped to FP16).
// Zero-pads rows [rows, rows_pad) and heads [G, 8) so TM=16 device tensor loads are always in-bounds and finite.
// Grid: {rows_pad, n_kv, 1}, Threads: 256 (8 warps = 8 heads, 32 lanes * 8 dims = 256).
kernel void q4_qsa_a10_pack_q_nvfp4_mpp(constant QsaPackQArgs& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    const int  qi   = int(group.x);
    const int  kvh  = int(group.y);
    const int  G    = a.n_head / a.n_kv;
    const uint h    = uint(tid) >> 5u;
    const uint lane = uint(tid) & 31u;
    device half* dst = static_cast<device half*>(a.q_out) +
                       ((ulong(kvh) * ulong(a.rows_pad) + ulong(qi)) * 8ul + ulong(h)) * 256ul + ulong(lane * 8u);
    if (qi < a.rows && int(h) < G) {
        device const float* src = static_cast<device const float*>(a.q_in) +
                                  (ulong(qi) * ulong(a.n_head) + ulong(kvh * G + int(h))) * 256ul + ulong(lane * 8u);
        const float4 q0 = clamp(*reinterpret_cast<device const float4*>(src),
                                float4(-kQsaHalfMax), float4(kQsaHalfMax));
        const float4 q1 = clamp(*reinterpret_cast<device const float4*>(src + 4),
                                float4(-kQsaHalfMax), float4(kQsaHalfMax));
        *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(half4(q0)), as_type<uint2>(half4(q1)));
    } else {
        *reinterpret_cast<device uint4*>(dst) = uint4(0u);
    }
}

inline int qsa_qdev_lower_bound(device const int* arr, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Branchless 32-lane SIMD deduplicated sorted 2-way merge emitting up to 32 unique tokens.
// Precondition: ids0[p0..e0) and ids1[p1..e1) are strictly increasing and in [0, INT_MAX - 1].
inline int qsa_qdev_merge2_warp0(device const int* ids0, thread int& p0, int e0,
                                 device const int* ids1, thread int& p1, int e1,
                                 uint lane,
                                 threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    const int x = (p0 + int(lane) < e0) ? ids0[p0 + int(lane)] : INT_MAX;
    const int y = (p1 + int(lane) < e1) ? ids1[p1 + int(lane)] : INT_MAX;
    const int x0 = simd_shuffle(x, 0u);
    const int y0 = simd_shuffle(y, 0u);
    if (x0 == INT_MAX && y0 == INT_MAX) return 0;

    uint pb = 0u;
    if (simd_shuffle(y, ushort(pb | 16u)) < x) pb |= 16u;
    if (simd_shuffle(y, ushort(pb |  8u)) < x) pb |=  8u;
    if (simd_shuffle(y, ushort(pb |  4u)) < x) pb |=  4u;
    if (simd_shuffle(y, ushort(pb |  2u)) < x) pb |=  2u;
    if (simd_shuffle(y, ushort(pb |  1u)) < x) pb |=  1u;
    const int  rb      = (pb > 0u || y0 < x) ? int(pb + 1u) : 0;
    const int  y_at_rb = simd_shuffle(y, ushort(rb & 31));
    const bool dup_b   = (x != INT_MAX) && (rb < 32) && (y_at_rb == x);

    uint pa = 0u;
    if (simd_shuffle(x, ushort(pa | 16u)) < y) pa |= 16u;
    if (simd_shuffle(x, ushort(pa |  8u)) < y) pa |=  8u;
    if (simd_shuffle(x, ushort(pa |  4u)) < y) pa |=  4u;
    if (simd_shuffle(x, ushort(pa |  2u)) < y) pa |=  2u;
    if (simd_shuffle(x, ushort(pa |  1u)) < y) pa |=  1u;
    const int  ra      = (pa > 0u || x0 < y) ? int(pa + 1u) : 0;
    const int  x_at_ra = simd_shuffle(x, ushort(ra & 31));
    const bool dup_a   = (y != INT_MAX) && (ra < 32) && (x_at_ra == y);

    const uint lane_mask  = (1u << lane) - 1u;
    const uint dup_a_mask = uint(simd_vote::vote_t(simd_ballot(dup_b)));
    const uint dup_b_mask = uint(simd_vote::vote_t(simd_ballot(dup_a)));
    const int  out_a      = int(lane) + rb - int(popcount(dup_a_mask & lane_mask));
    const int  out_b      = ra + int(lane) - int(popcount(dup_b_mask & lane_mask));

    const bool emit_a = (x != INT_MAX) && (out_a < 32);
    const bool emit_b = (y != INT_MAX) && (!dup_a) && (out_b < 32);
    const int  n_a    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_a)))));
    const int  n_b    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_b)))));
    const int  n_sub  = n_a + n_b;
    if (n_sub == 0) return 0;

    const int my_max   = max(emit_a ? x : -1, emit_b ? y : -1);
    const int last_val = simd_max(my_max);
    p0 += int(popcount(uint(simd_vote::vote_t(simd_ballot(x <= last_val)))));
    p1 += int(popcount(uint(simd_vote::vote_t(simd_ballot(y <= last_val)))));

    if (emit_a) { dst_cells[out_a] = x; dst_qmask[out_a] = dup_b ? uchar(3u) : uchar(1u); }
    if (emit_b) { dst_cells[out_b] = y; dst_qmask[out_b] = uchar(2u); }
    return n_sub;
}

template <bool HAS_COW, typename ArgsT>
kernel void q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel(constant ArgsT& raw [[buffer(0)]],
                                                         uint3 group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM          = 16;
    constexpr int NK          = 32;
    constexpr int SG          = 8;
    constexpr int kTokPerWarp = NK / SG;  // 4

    constant QsaA10SeqsQdevArgs& a = qdev_base_args(raw);
    const int gi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    if (!qdev_group_in_bounds(raw, gi)) return;

    const QsaA10SeqsGroupDesc gd = qdev_load_group(raw, gi);
    const int row0 = gd.row0;
    if (row0 < 0 || row0 >= a.rows || gd.qt < 1) return;
    const int qt_here = min(gd.qt, min(2, a.rows - row0));

    const int n_head   = a.n_head;
    const int n_kv     = a.n_kv;
    const int G        = n_head / n_kv;
    const int h_base   = kvh * G;
    const int n_splits = a.n_splits;
    const int sel_cap  = a.sel_cap;
    const uint warp    = uint(tid) >> 5u;
    const uint lane    = uint(tid) & 31u;

    device const int* sel_ids   = static_cast<device const int*>(a.sel_ids);
    device const int* sel_count = static_cast<device const int*>(a.sel_count);
    device float*     part_acc  = static_cast<device float*>(a.part_acc);
    device float*     part_m    = static_cast<device float*>(a.part_m);
    device float*     part_l    = static_cast<device float*>(a.part_l);

    const int n0 = clamp(sel_count[row0], 0, sel_cap);
    const int n1 = (qt_here > 1) ? clamp(sel_count[row0 + 1], 0, sel_cap) : 0;
    if (n0 == 0 && n1 == 0) {
        if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                if (q < qt_here) {
                    const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                    part_m[slot] = -FLT_MAX;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    // Total TGSM: 16,384 + 2,048 + 1,024 + 256 + 64 + 8 + 64 + 32 = 19,880 B (~19.4 KiB).
    threadgroup uint4 sKV_raw[NK * 32];
    threadgroup uint4 sS_raw[(TM * NK) / 4];
    threadgroup uint4 sP_raw[(TM * NK) / 8];
    threadgroup int   s_cells[2][NK];
    threadgroup uchar s_qmask[2][NK];
    threadgroup int   s_n_sub[2];
    threadgroup float s_alpha[TM];
    threadgroup uint  s_sg_changed[SG];

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(sKV_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(sS_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(sP_raw);

    device const int* ids0 = sel_ids + ulong(row0) * ulong(sel_cap);
    device const int* ids1 = (qt_here > 1) ? (sel_ids + ulong(row0 + 1) * ulong(sel_cap)) : nullptr;

    // Parallel 256-thread check that both rows are strictly increasing and in [0, INT_MAX - 1].
    // All splits inspect the full [0, n0) and [0, n1) slices so every split agrees identically on sorted_ok.
    bool sorted_ok = false;
    if (qt_here == 2) {
        bool ok = true;
        for (int i = int(tid); i < n0; i += 256) {
            const int v = ids0[i];
            if (v < 0 || v == INT_MAX || (i + 1 < n0 && v >= ids0[i + 1])) ok = false;
        }
        for (int i = int(tid); i < n1; i += 256) {
            const int v = ids1[i];
            if (v < 0 || v == INT_MAX || (i + 1 < n1 && v >= ids1[i + 1])) ok = false;
        }
        const uint sg_ok = simd_all(ok) ? 1u : 0u;
        if (lane == 0u) s_sg_changed[warp] = sg_ok;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sorted_ok = ((s_sg_changed[0] & s_sg_changed[1] & s_sg_changed[2] & s_sg_changed[3] &
                      s_sg_changed[4] & s_sg_changed[5] & s_sg_changed[6] & s_sg_changed[7]) != 0u);
    }

    if (int(tid) < TM) s_alpha[tid] = 1.0f;

    int p0 = 0, e0 = 0, p1 = 0, e1 = 0;
    auto next_tile_warp0 = [&](threadgroup int* dst_c, threadgroup uchar* dst_m) -> int {
        if (sorted_ok) {
            return qsa_qdev_merge2_warp0(ids0, p0, e0, ids1, p1, e1, lane, dst_c, dst_m);
        }
        if (p0 < e0) {
            const int ns = min(32, e0 - p0);
            if (int(lane) < ns) {
                const int cid = ids0[p0 + int(lane)];
                dst_c[lane] = cid;
                dst_m[lane] = (cid >= 0) ? uchar(1u) : uchar(0u);
            }
            p0 += ns;
            return ns;
        }
        if (p1 < e1) {
            const int ns = min(32, e1 - p1);
            if (int(lane) < ns) {
                const int cid = ids1[p1 + int(lane)];
                dst_c[lane] = cid;
                dst_m[lane] = (cid >= 0) ? uchar(2u) : uchar(0u);
            }
            p1 += ns;
            return ns;
        }
        return 0;
    };

    if (warp == 0u) {
        if (n_splits <= 1) {
            p0 = 0; e0 = n0;
            p1 = 0; e1 = n1;
        } else if (sorted_ok) {
            // Disjoint value-interval partitioning anchored on the longer row guarantees exact
            // non-overlapping union across all splits even when n0 == 0 or n1 < n_splits.
            const bool ref1  = (n1 > n0);
            const int  n_ref = ref1 ? n1 : n0;
            device const int* ids_ref = ref1 ? ids1 : ids0;
            const int lo_val = (split_id == 0)
                ? 0 : ids_ref[int((ulong(n_ref) * ulong(split_id)) / ulong(n_splits))];
            const int hi_val = (split_id + 1 >= n_splits)
                ? INT_MAX : ids_ref[int((ulong(n_ref) * ulong(split_id + 1)) / ulong(n_splits))];
            int my_p = 0, my_e = 0;
            if (lane == 0u) {
                my_p = (lo_val == 0) ? 0 : qsa_qdev_lower_bound(ids0, n0, lo_val);
                my_e = (hi_val == INT_MAX) ? n0 : qsa_qdev_lower_bound(ids0, n0, hi_val);
            } else if (lane == 1u) {
                my_p = (lo_val == 0) ? 0 : qsa_qdev_lower_bound(ids1, n1, lo_val);
                my_e = (hi_val == INT_MAX) ? n1 : qsa_qdev_lower_bound(ids1, n1, hi_val);
            }
            p0 = simd_broadcast(my_p, 0u);
            e0 = simd_broadcast(my_e, 0u);
            p1 = simd_broadcast(my_p, 1u);
            e1 = simd_broadcast(my_e, 1u);
        } else {
            p0 = int((ulong(n0) * ulong(split_id)) / ulong(n_splits));
            e0 = int((ulong(n0) * ulong(split_id + 1)) / ulong(n_splits));
            p1 = (qt_here > 1) ? int((ulong(n1) * ulong(split_id)) / ulong(n_splits)) : 0;
            e1 = (qt_here > 1) ? int((ulong(n1) * ulong(split_id + 1)) / ulong(n_splits)) : 0;
        }
        const int n_first = next_tile_warp0(s_cells[0], s_qmask[0]);
        if (lane == 0u) s_n_sub[0] = n_first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    int n_sub = s_n_sub[0];
    if (n_sub <= 0) {
        if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                if (q < qt_here) {
                    const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                    part_m[slot] = -FLT_MAX;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    device half* q_h_base = static_cast<device half*>(const_cast<device void*>(a.q_h)) +
                            (ulong(kvh) * ulong(a.rows_pad) + ulong(row0)) * 8ul * 256ul;
    tensor<device half, dextents<int32_t, 2>, tensor_inline>       tQ(q_h_base, dextents<int32_t, 2>(256, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tKV(sKV, dextents<int32_t, 2>(256, NK));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS, dextents<int32_t, 2>(NK, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tP(sP, dextents<int32_t, 2>(NK, TM));

    constexpr auto d_qk = matmul2d_descriptor(TM, NK, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(TM, 256, NK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<SG>> op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;

    using QType  = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KVType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType  = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto cO = op_pv.template get_destination_cooperative_tensor<PType, KVType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    device const uchar* kc     = static_cast<device const uchar*>(gd.k_data);
    device const uchar* vc     = static_cast<device const uchar*>(gd.v_data);
    device const uchar* pfx_kc = HAS_COW ? static_cast<device const uchar*>(gd.pfx_k_data) : kc;
    device const uchar* pfx_vc = HAS_COW ? static_cast<device const uchar*>(gd.pfx_v_data) : vc;
    const int   pfx_len        = HAS_COW ? gd.pfx_len : 0;
    const ulong k_cs           = a.k_cs;
    const ulong v_cs           = a.v_cs;
    const ulong kv_head_off    = ulong(kvh) * 144ul;
    const uint  nv4_sb         = lane >> 1u;
    const float scale_log2     = a.scale * kQsaLog2E;

    auto load_kv = [&](device const uchar* seg_sfx, device const uchar* seg_pfx, ulong cs,
                       threadgroup const int* cells, int ns,
                       thread uint (&pk)[kTokPerWarp], thread uchar (&sc)[kTokPerWarp]) {
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            const int cid = (tok < ns) ? cells[tok] : -1;
            if (cid >= 0) {
                const bool  in_pfx = HAS_COW && (pfx_len > 0 && cid < pfx_len);
                const ulong row    = ulong(in_pfx ? cid : (cid - pfx_len));
                device const uchar* seg = in_pfx ? seg_pfx : seg_sfx;
                if (seg != nullptr) {
                    device const uchar* p = seg + row * cs + kv_head_off;
                    pk[it] = *reinterpret_cast<device const uint*>(p + ulong(lane * 4u));
                    sc[it] = p[128ul + ulong(nv4_sb)];
                } else {
                    pk[it] = 0u;
                    sc[it] = uchar(0u);
                }
            } else {
                pk[it] = 0u;
                sc[it] = uchar(0u);
            }
        }
    };

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    uint  k_pk[kTokPerWarp];
    uchar k_sc[kTokPerWarp];
    load_kv(kc, pfx_kc, k_cs, s_cells[0], n_sub, k_pk, k_sc);

    while (n_sub > 0) {
        // 1. Unpack NVFP4 K into TGSM sKV[32, 256] FP16.
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            if (tok < n_sub && s_cells[cur][tok] >= 0) {
                const half  sc = qsa_mpp_nvfp4_ue4m3_to_half(k_sc[it]);
                const half4 h0 = qsa_mpp_nvfp4_unpack4_half(k_pk[it] & 0xFFFFu, sc);
                const half4 h1 = qsa_mpp_nvfp4_unpack4_half(k_pk[it] >> 16u, sc);
                sKV_raw[tok * 32 + int(lane)] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
            } else {
                sKV_raw[tok * 32 + int(lane)] = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T MPP (device half tQ x TGSM half tKV^T -> FP32 sS[16, 32]),
        // overlapped with V loads and warp 0's double-buffered next-tile merge.
        {
            auto cS = op_qk.template get_destination_cooperative_tensor<QType, KVType, float>();
            op_qk.run(tQ, tKV, cS);
            cS.store(tS);
        }

        uint  v_pk[kTokPerWarp];
        uchar v_sc[kTokPerWarp];
        load_kv(vc, pfx_vc, v_cs, s_cells[cur], n_sub, v_pk, v_sc);

        const int nxt = cur ^ 1;
        if (warp == 0u) {
            const int nn = next_tile_warp0(s_cells[nxt], s_qmask[nxt]);
            if (lane == 0u) s_n_sub[nxt] = nn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Unpack V into sKV + parallel 8-warp FP32 online softmax (warp = head, lane = tok).
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            if (tok < n_sub && s_cells[cur][tok] >= 0) {
                const half  sc = qsa_mpp_nvfp4_ue4m3_to_half(v_sc[it]);
                const half4 h0 = qsa_mpp_nvfp4_unpack4_half(v_pk[it] & 0xFFFFu, sc);
                const half4 h1 = qsa_mpp_nvfp4_unpack4_half(v_pk[it] >> 16u, sc);
                sKV_raw[tok * 32 + int(lane)] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
            } else {
                sKV_raw[tok * 32 + int(lane)] = uint4(0u);
            }
        }

        const uchar qm = (int(lane) < n_sub) ? s_qmask[cur][lane] : uchar(0u);
        bool any_chg = false;
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            const int   r           = q * 8 + int(warp);
            const bool  valid       = (q < qt_here) && (int(warp) < G) && (((qm >> uint(q)) & 1u) != 0u);
            const float sc          = valid ? (sS[r * 32 + int(lane)] * scale_log2) : -INFINITY;
            const float m_tile      = simd_max(sc);
            const bool  has_any     = (m_tile > -INFINITY);
            const float m_old       = m_run[q];
            const bool  m_old_valid = (m_old > -INFINITY);
            const bool  chg         = m_old_valid && has_any && (m_tile > m_old);
            const float m_new       = has_any ? (m_old_valid ? max(m_old, m_tile) : m_tile) : m_old;
            const float alpha       = chg ? metal::fast::exp2(m_old - m_new) : 1.0f;
            const float w           = (valid && has_any) ? metal::fast::exp2(sc - m_new) : 0.0f;
            const float l_tile      = simd_sum(w);
            sP[r * 32 + int(lane)]  = half(w);
            if (lane == 0u) s_alpha[r] = alpha;
            m_run[q] = m_new;
            if (has_any) l_run[q] = m_old_valid ? fma(l_run[q], alpha, l_tile) : l_tile;
            any_chg |= chg;
        }
        const uint sg_chg = simd_any(any_chg) ? 1u : 0u;
        if (lane == 0u) s_sg_changed[warp] = sg_chg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale FP32 accumulator cO (skipped when no head changed max) + PV MPP accumulate.
        const uint any_s = s_sg_changed[0] | s_sg_changed[1] | s_sg_changed[2] | s_sg_changed[3] |
                           s_sg_changed[4] | s_sg_changed[5] | s_sg_changed[6] | s_sg_changed[7];
        if (any_s != 0u) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    cO[i] *= s_alpha[cO.get_multidimensional_index(i)[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cO);

        cur   = nxt;
        n_sub = s_n_sub[cur];
        if (n_sub > 0) {
            load_kv(kc, pfx_kc, k_cs, s_cells[cur], n_sub, k_pk, k_sc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: store natural-log part_m, part_l, and FP32 part_acc for q4_qsa_a10_merge_* kernels.
    if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            if (q < qt_here) {
                const ulong slot    = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                const bool  has_val = (l_run[q] > 0.0f);
                part_m[slot] = has_val ? (m_run[q] * kQsaLn2) : -FLT_MAX;
                part_l[slot] = has_val ? l_run[q] : 0.0f;
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            const int  r   = int(ids[1]);
            const int  q   = r >> 3;
            const int  h   = r & 7;
            if (q < qt_here && h < G) {
                const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
                part_acc[slot * 256ul + ulong(ids[0])] = cO[i];
            }
        }
    }
}

template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false, QsaA10SeqsQdevArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false, QsaA10SeqsQdevArgs>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true, QsaA10SeqsQdevArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true, QsaA10SeqsQdevArgs>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_inline")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false, QsaA10SeqsQdevInlineArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false, QsaA10SeqsQdevInlineArgs>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_inline")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true, QsaA10SeqsQdevInlineArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true, QsaA10SeqsQdevInlineArgs>;
)MSL";

const std::string& mpp_qdev_source() {
    static const std::string src(kNvfp4MppQdevMsl);
    return src;
}

// Opt-in Apple10 Metal 4 homogeneous <=4K shared-prefix SLC-hot FP16 pre-dequant + pipelined FP16 prefix gather kernel.
// Compiled in a separate library ("poly_qsa_a10_nvfp4_mpp_qdev_pfxf16", fast_math=false) so default-OFF keeps
// the baseline library 100% byte-identical and any compile error fails closed cleanly to standard qdev_cow.
const char* kNvfp4MppQdevPfxF16Msl = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kQsaLog2E = 1.4426950408889634f;
constant float kQsaLn2   = 0.6931471805599453f;

// Pure register ALU NVFP4-G16 decode helpers (bit-exact with qsa_a10_nvfp4_mpp.cpp / qsa_a10.metal).
inline half qsa_mpp_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 qsa_mpp_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct QsaNvfp4PfxDqArgs {
    device const void* pfx_k_nv4;
    device const void* pfx_v_nv4;
    device void*       f16_k;
    device void*       f16_v;
    ulong              k_cs;
    ulong              v_cs;
    int                pfx_len;
    int                pfx_stride;
    int                n_kv;
    int                pad;
};
static_assert(sizeof(QsaNvfp4PfxDqArgs) == 64, "QsaNvfp4PfxDqArgs size mismatch");

struct QsaA10SeqsGroupDesc {
    device const void* k_data;
    device const void* v_data;
    device const void* pfx_k_data;
    device const void* pfx_v_data;
    int                pfx_len;
    int                row0;
    int                qt;
    int                pad;
};
static_assert(sizeof(QsaA10SeqsGroupDesc) == 48, "QsaA10SeqsGroupDesc size mismatch");

struct QsaA10SeqsQdevF16PfxArgs {
    device const void* q_h;
    device const void* groups;
    device const void* sel_ids;
    device const void* sel_count;
    device const void* f16_k;
    device const void* f16_v;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    ulong              k_cs;
    ulong              v_cs;
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    int                rows_pad;
    int                n_groups;
    int                pfx_stride;
    float              scale;
    int                pfx_len;
};
static_assert(sizeof(QsaA10SeqsQdevF16PfxArgs) == 128, "QsaA10SeqsQdevF16PfxArgs size mismatch");

struct QsaA10SeqsQdevF16PfxInlineArgs {
    QsaA10SeqsQdevF16PfxArgs base;
    QsaA10SeqsGroupDesc      inline_groups[64];
};
static_assert(sizeof(QsaA10SeqsQdevF16PfxInlineArgs) == 3200, "QsaA10SeqsQdevF16PfxInlineArgs size mismatch");

inline constant QsaA10SeqsQdevF16PfxArgs& qdev_f16pfx_base_args(constant QsaA10SeqsQdevF16PfxArgs& raw) {
    return raw;
}
inline constant QsaA10SeqsQdevF16PfxArgs& qdev_f16pfx_base_args(constant QsaA10SeqsQdevF16PfxInlineArgs& raw) {
    return raw.base;
}
inline bool qdev_f16pfx_group_in_bounds(constant QsaA10SeqsQdevF16PfxArgs& raw, int gi) {
    return gi < raw.n_groups;
}
inline bool qdev_f16pfx_group_in_bounds(constant QsaA10SeqsQdevF16PfxInlineArgs& raw, int gi) {
    return gi < raw.base.n_groups && gi < 64;
}
inline QsaA10SeqsGroupDesc qdev_f16pfx_load_group(constant QsaA10SeqsQdevF16PfxArgs& raw, int gi) {
    device const QsaA10SeqsGroupDesc* groups = static_cast<device const QsaA10SeqsGroupDesc*>(raw.groups);
    return groups[gi];
}
inline QsaA10SeqsGroupDesc qdev_f16pfx_load_group(constant QsaA10SeqsQdevF16PfxInlineArgs& raw, int gi) {
    return raw.inline_groups[gi];
}

inline int qsa_qdev_lower_bound(device const int* arr, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

inline int qsa_qdev_merge2_warp0(device const int* ids0, thread int& p0, int e0,
                                 device const int* ids1, thread int& p1, int e1,
                                 uint lane,
                                 threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    const int x = (p0 + int(lane) < e0) ? ids0[p0 + int(lane)] : INT_MAX;
    const int y = (p1 + int(lane) < e1) ? ids1[p1 + int(lane)] : INT_MAX;
    const int x0 = simd_shuffle(x, 0u);
    const int y0 = simd_shuffle(y, 0u);
    if (x0 == INT_MAX && y0 == INT_MAX) return 0;

    uint pb = 0u;
    if (simd_shuffle(y, ushort(pb | 16u)) < x) pb |= 16u;
    if (simd_shuffle(y, ushort(pb |  8u)) < x) pb |=  8u;
    if (simd_shuffle(y, ushort(pb |  4u)) < x) pb |=  4u;
    if (simd_shuffle(y, ushort(pb |  2u)) < x) pb |=  2u;
    if (simd_shuffle(y, ushort(pb |  1u)) < x) pb |=  1u;
    const int  rb      = (pb > 0u || y0 < x) ? int(pb + 1u) : 0;
    const int  y_at_rb = simd_shuffle(y, ushort(rb & 31));
    const bool dup_b   = (x != INT_MAX) && (rb < 32) && (y_at_rb == x);

    uint pa = 0u;
    if (simd_shuffle(x, ushort(pa | 16u)) < y) pa |= 16u;
    if (simd_shuffle(x, ushort(pa |  8u)) < y) pa |=  8u;
    if (simd_shuffle(x, ushort(pa |  4u)) < y) pa |=  4u;
    if (simd_shuffle(x, ushort(pa |  2u)) < y) pa |=  2u;
    if (simd_shuffle(x, ushort(pa |  1u)) < y) pa |=  1u;
    const int  ra      = (pa > 0u || x0 < y) ? int(pa + 1u) : 0;
    const int  x_at_ra = simd_shuffle(x, ushort(ra & 31));
    const bool dup_a   = (y != INT_MAX) && (ra < 32) && (x_at_ra == y);

    const uint lane_mask  = (1u << lane) - 1u;
    const uint dup_a_mask = uint(simd_vote::vote_t(simd_ballot(dup_b)));
    const uint dup_b_mask = uint(simd_vote::vote_t(simd_ballot(dup_a)));
    const int  out_a      = int(lane) + rb - int(popcount(dup_a_mask & lane_mask));
    const int  out_b      = ra + int(lane) - int(popcount(dup_b_mask & lane_mask));

    const bool emit_a = (x != INT_MAX) && (out_a < 32);
    const bool emit_b = (y != INT_MAX) && (!dup_a) && (out_b < 32);
    const int  n_a    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_a)))));
    const int  n_b    = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_b)))));
    const int  n_sub  = n_a + n_b;
    if (n_sub == 0) return 0;

    const int my_max   = max(emit_a ? x : -1, emit_b ? y : -1);
    const int last_val = simd_max(my_max);
    p0 += int(popcount(uint(simd_vote::vote_t(simd_ballot(x <= last_val)))));
    p1 += int(popcount(uint(simd_vote::vote_t(simd_ballot(y <= last_val)))));

    if (emit_a) { dst_cells[out_a] = x; dst_qmask[out_a] = dup_b ? uchar(3u) : uchar(1u); }
    if (emit_b) { dst_cells[out_b] = y; dst_qmask[out_b] = uchar(2u); }
    return n_sub;
}

// 1-pass shared-prefix NVFP4-G16 -> contiguous head-major FP16 pre-dequant kernel.
// Unpacks K_pfx[pfx_len, n_kv, 144 B] & V_pfx[pfx_len, n_kv, 144 B] into
// f16_k[n_kv, pfx_stride, 256] & f16_v[n_kv, pfx_stride, 256] (zero-padding [pfx_len, pfx_stride)).
// Grid: {pfx_stride / 8, n_kv, 1}, Threads: 256 (8 warps = 8 tokens/TG, 32 lanes * 8 dims = 256).
// 0 B TGSM, 0 barriers, bit-exact with inline NVFP4 decode.
kernel void q4_qsa_nvfp4_pfx_dq_to_f16(constant QsaNvfp4PfxDqArgs& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint warp = uint(tid) >> 5u;
    const uint lane = uint(tid) & 31u;
    const int  tok  = int(group.x) * 8 + int(warp);
    const int  kvh  = int(group.y);
    if (tok >= a.pfx_stride || kvh >= a.n_kv) return;

    device uint4* dst_k = static_cast<device uint4*>(a.f16_k);
    device uint4* dst_v = static_cast<device uint4*>(a.f16_v);
    const ulong out_u4  = (ulong(kvh) * ulong(a.pfx_stride) + ulong(tok)) * 32ul + ulong(lane);

    if (tok < a.pfx_len) {
        const ulong kv_head_off = ulong(kvh) * 144ul;
        const uint  nv4_sb      = lane >> 1u;
        device const uchar* pk_row = static_cast<device const uchar*>(a.pfx_k_nv4) + ulong(tok) * a.k_cs + kv_head_off;
        device const uchar* pv_row = static_cast<device const uchar*>(a.pfx_v_nv4) + ulong(tok) * a.v_cs + kv_head_off;

        const uint  k_pk   = *reinterpret_cast<device const uint*>(pk_row + ulong(lane * 4u));
        const uchar k_sc_b = pk_row[128ul + ulong(nv4_sb)];
        const uint  v_pk   = *reinterpret_cast<device const uint*>(pv_row + ulong(lane * 4u));
        const uchar v_sc_b = pv_row[128ul + ulong(nv4_sb)];

        const half  k_sc = qsa_mpp_nvfp4_ue4m3_to_half(k_sc_b);
        const half4 kh0  = qsa_mpp_nvfp4_unpack4_half(k_pk & 0xFFFFu, k_sc);
        const half4 kh1  = qsa_mpp_nvfp4_unpack4_half(k_pk >> 16u, k_sc);
        dst_k[out_u4] = uint4(as_type<uint2>(kh0), as_type<uint2>(kh1));

        const half  v_sc = qsa_mpp_nvfp4_ue4m3_to_half(v_sc_b);
        const half4 vh0  = qsa_mpp_nvfp4_unpack4_half(v_pk & 0xFFFFu, v_sc);
        const half4 vh1  = qsa_mpp_nvfp4_unpack4_half(v_pk >> 16u, v_sc);
        dst_v[out_u4] = uint4(as_type<uint2>(vh0), as_type<uint2>(vh1));
    } else {
        dst_k[out_u4] = uint4(0u);
        dst_v[out_u4] = uint4(0u);
    }
}

// Pipelined SLC-hot FP16 shared-prefix gather + inline NVFP4 suffix CoW MPP attention.
// Direct half8 (uint4[4]) loads from SLC-hot f16_k/f16_v into sKV on prefix positions (pos < pfx_len),
// exact inline NVFP4 decode fallback on suffix positions (pos >= pfx_len). Keeps qt<=2, TM=16, NK=32, SG=8.
template <typename ArgsT>
kernel void q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_kernel(constant ArgsT& raw [[buffer(0)]],
                                                                    uint3 group [[threadgroup_position_in_grid]],
                                                                    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM          = 16;
    constexpr int NK          = 32;
    constexpr int SG          = 8;
    constexpr int kTokPerWarp = NK / SG;  // 4

    constant QsaA10SeqsQdevF16PfxArgs& a = qdev_f16pfx_base_args(raw);
    const int gi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    if (!qdev_f16pfx_group_in_bounds(raw, gi)) return;

    const QsaA10SeqsGroupDesc gd = qdev_f16pfx_load_group(raw, gi);
    const int row0 = gd.row0;
    if (row0 < 0 || row0 >= a.rows || gd.qt < 1) return;
    const int qt_here = min(gd.qt, min(2, a.rows - row0));

    const int n_head   = a.n_head;
    const int n_kv     = a.n_kv;
    const int G        = n_head / n_kv;
    const int h_base   = kvh * G;
    const int n_splits = a.n_splits;
    const int sel_cap  = a.sel_cap;
    const uint warp    = uint(tid) >> 5u;
    const uint lane    = uint(tid) & 31u;

    device const int* sel_ids   = static_cast<device const int*>(a.sel_ids);
    device const int* sel_count = static_cast<device const int*>(a.sel_count);
    device float*     part_acc  = static_cast<device float*>(a.part_acc);
    device float*     part_m    = static_cast<device float*>(a.part_m);
    device float*     part_l    = static_cast<device float*>(a.part_l);

    const int n0 = clamp(sel_count[row0], 0, sel_cap);
    const int n1 = (qt_here > 1) ? clamp(sel_count[row0 + 1], 0, sel_cap) : 0;
    if (n0 == 0 && n1 == 0) {
        if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                if (q < qt_here) {
                    const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                    part_m[slot] = -FLT_MAX;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    threadgroup uint4 sKV_raw[NK * 32];
    threadgroup uint4 sS_raw[(TM * NK) / 4];
    threadgroup uint4 sP_raw[(TM * NK) / 8];
    threadgroup int   s_cells[2][NK];
    threadgroup uchar s_qmask[2][NK];
    threadgroup int   s_n_sub[2];
    threadgroup float s_alpha[TM];
    threadgroup uint  s_sg_changed[SG];

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(sKV_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(sS_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(sP_raw);

    device const int* ids0 = sel_ids + ulong(row0) * ulong(sel_cap);
    device const int* ids1 = (qt_here > 1) ? (sel_ids + ulong(row0 + 1) * ulong(sel_cap)) : nullptr;

    bool sorted_ok = false;
    if (qt_here == 2) {
        bool ok = true;
        for (int i = int(tid); i < n0; i += 256) {
            const int v = ids0[i];
            if (v < 0 || v == INT_MAX || (i + 1 < n0 && v >= ids0[i + 1])) ok = false;
        }
        for (int i = int(tid); i < n1; i += 256) {
            const int v = ids1[i];
            if (v < 0 || v == INT_MAX || (i + 1 < n1 && v >= ids1[i + 1])) ok = false;
        }
        const uint sg_ok = simd_all(ok) ? 1u : 0u;
        if (lane == 0u) s_sg_changed[warp] = sg_ok;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sorted_ok = ((s_sg_changed[0] & s_sg_changed[1] & s_sg_changed[2] & s_sg_changed[3] &
                      s_sg_changed[4] & s_sg_changed[5] & s_sg_changed[6] & s_sg_changed[7]) != 0u);
    }

    if (int(tid) < TM) s_alpha[tid] = 1.0f;

    int p0 = 0, e0 = 0, p1 = 0, e1 = 0;
    auto next_tile_warp0 = [&](threadgroup int* dst_c, threadgroup uchar* dst_m) -> int {
        if (sorted_ok) {
            return qsa_qdev_merge2_warp0(ids0, p0, e0, ids1, p1, e1, lane, dst_c, dst_m);
        }
        if (p0 < e0) {
            const int ns = min(32, e0 - p0);
            if (int(lane) < ns) {
                const int cid = ids0[p0 + int(lane)];
                dst_c[lane] = cid;
                dst_m[lane] = (cid >= 0) ? uchar(1u) : uchar(0u);
            }
            p0 += ns;
            return ns;
        }
        if (p1 < e1) {
            const int ns = min(32, e1 - p1);
            if (int(lane) < ns) {
                const int cid = ids1[p1 + int(lane)];
                dst_c[lane] = cid;
                dst_m[lane] = (cid >= 0) ? uchar(2u) : uchar(0u);
            }
            p1 += ns;
            return ns;
        }
        return 0;
    };

    if (warp == 0u) {
        if (n_splits <= 1) {
            p0 = 0; e0 = n0;
            p1 = 0; e1 = n1;
        } else if (sorted_ok) {
            const bool ref1  = (n1 > n0);
            const int  n_ref = ref1 ? n1 : n0;
            device const int* ids_ref = ref1 ? ids1 : ids0;
            const int lo_val = (split_id == 0)
                ? 0 : ids_ref[int((ulong(n_ref) * ulong(split_id)) / ulong(n_splits))];
            const int hi_val = (split_id + 1 >= n_splits)
                ? INT_MAX : ids_ref[int((ulong(n_ref) * ulong(split_id + 1)) / ulong(n_splits))];
            int my_p = 0, my_e = 0;
            if (lane == 0u) {
                my_p = (lo_val == 0) ? 0 : qsa_qdev_lower_bound(ids0, n0, lo_val);
                my_e = (hi_val == INT_MAX) ? n0 : qsa_qdev_lower_bound(ids0, n0, hi_val);
            } else if (lane == 1u) {
                my_p = (lo_val == 0) ? 0 : qsa_qdev_lower_bound(ids1, n1, lo_val);
                my_e = (hi_val == INT_MAX) ? n1 : qsa_qdev_lower_bound(ids1, n1, hi_val);
            }
            p0 = simd_broadcast(my_p, 0u);
            e0 = simd_broadcast(my_e, 0u);
            p1 = simd_broadcast(my_p, 1u);
            e1 = simd_broadcast(my_e, 1u);
        } else {
            p0 = int((ulong(n0) * ulong(split_id)) / ulong(n_splits));
            e0 = int((ulong(n0) * ulong(split_id + 1)) / ulong(n_splits));
            p1 = (qt_here > 1) ? int((ulong(n1) * ulong(split_id)) / ulong(n_splits)) : 0;
            e1 = (qt_here > 1) ? int((ulong(n1) * ulong(split_id + 1)) / ulong(n_splits)) : 0;
        }
        const int n_first = next_tile_warp0(s_cells[0], s_qmask[0]);
        if (lane == 0u) s_n_sub[0] = n_first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    int n_sub = s_n_sub[0];
    if (n_sub <= 0) {
        if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; ++q) {
                if (q < qt_here) {
                    const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                    part_m[slot] = -FLT_MAX;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    device half* q_h_base = static_cast<device half*>(const_cast<device void*>(a.q_h)) +
                            (ulong(kvh) * ulong(a.rows_pad) + ulong(row0)) * 8ul * 256ul;
    tensor<device half, dextents<int32_t, 2>, tensor_inline>       tQ(q_h_base, dextents<int32_t, 2>(256, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tKV(sKV, dextents<int32_t, 2>(256, NK));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS, dextents<int32_t, 2>(NK, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>  tP(sP, dextents<int32_t, 2>(NK, TM));

    constexpr auto d_qk = matmul2d_descriptor(TM, NK, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv = matmul2d_descriptor(TM, 256, NK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<SG>> op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;

    using QType  = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KVType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType  = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto cO = op_pv.template get_destination_cooperative_tensor<PType, KVType, float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    device const uint4* f16_k_head = static_cast<device const uint4*>(a.f16_k) +
                                     ulong(kvh) * ulong(a.pfx_stride) * 32ul;
    device const uint4* f16_v_head = static_cast<device const uint4*>(a.f16_v) +
                                     ulong(kvh) * ulong(a.pfx_stride) * 32ul;
    device const uchar* kc      = static_cast<device const uchar*>(gd.k_data);
    device const uchar* vc      = static_cast<device const uchar*>(gd.v_data);
    const int   pfx_len         = clamp(gd.pfx_len, 0, a.pfx_len);
    const ulong k_cs            = a.k_cs;
    const ulong v_cs            = a.v_cs;
    const ulong kv_head_off     = ulong(kvh) * 144ul;
    const uint  nv4_sb          = lane >> 1u;
    const float scale_log2      = a.scale * kQsaLog2E;

    auto load_one_u4 = [&](device const uint4* f16_head, device const uchar* seg_sfx,
                           ulong cs, int cid) -> uint4 {
        if (cid < 0) return uint4(0u);
        if (pfx_len > 0 && cid < pfx_len) {
            return f16_head[ulong(cid) * 32ul + ulong(lane)];
        }
        if (seg_sfx == nullptr) return uint4(0u);
        const ulong row = ulong(cid - pfx_len);
        device const uchar* p = seg_sfx + row * cs + kv_head_off;
        const uint  pk = *reinterpret_cast<device const uint*>(p + ulong(lane * 4u));
        const half  sc = qsa_mpp_nvfp4_ue4m3_to_half(p[128ul + ulong(nv4_sb)]);
        const half4 h0 = qsa_mpp_nvfp4_unpack4_half(pk & 0xFFFFu, sc);
        const half4 h1 = qsa_mpp_nvfp4_unpack4_half(pk >> 16u, sc);
        return uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    };

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    uint4 k_u4[kTokPerWarp];
#pragma clang loop unroll(full)
    for (int it = 0; it < kTokPerWarp; ++it) {
        const int tok = it * SG + int(warp);
        const int cid = (tok < n_sub) ? s_cells[0][tok] : -1;
        k_u4[it] = load_one_u4(f16_k_head, kc, k_cs, cid);
    }

    while (n_sub > 0) {
        // 1. Stage K into TGSM sKV[32, 256] FP16 (direct half8 copy on prefix, inline NVFP4 on suffix).
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            sKV_raw[tok * 32 + int(lane)] = k_u4[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. QK^T MPP overlapped with pipelined V loads and warp 0's double-buffered next-tile merge.
        {
            auto cS = op_qk.template get_destination_cooperative_tensor<QType, KVType, float>();
            op_qk.run(tQ, tKV, cS);
            cS.store(tS);
        }

        uint4 v_u4[kTokPerWarp];
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            const int cid = (tok < n_sub) ? s_cells[cur][tok] : -1;
            v_u4[it] = load_one_u4(f16_v_head, vc, v_cs, cid);
        }

        const int nxt = cur ^ 1;
        if (warp == 0u) {
            const int nn = next_tile_warp0(s_cells[nxt], s_qmask[nxt]);
            if (lane == 0u) s_n_sub[nxt] = nn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Stage V into sKV + parallel 8-warp FP32 online softmax.
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            sKV_raw[tok * 32 + int(lane)] = v_u4[it];
        }

        const uchar qm = (int(lane) < n_sub) ? s_qmask[cur][lane] : uchar(0u);
        bool any_chg = false;
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            const int   r           = q * 8 + int(warp);
            const bool  valid       = (q < qt_here) && (int(warp) < G) && (((qm >> uint(q)) & 1u) != 0u);
            const float sc          = valid ? (sS[r * 32 + int(lane)] * scale_log2) : -INFINITY;
            const float m_tile      = simd_max(sc);
            const bool  has_any     = (m_tile > -INFINITY);
            const float m_old       = m_run[q];
            const bool  m_old_valid = (m_old > -INFINITY);
            const bool  chg         = m_old_valid && has_any && (m_tile > m_old);
            const float m_new       = has_any ? (m_old_valid ? max(m_old, m_tile) : m_tile) : m_old;
            const float alpha       = chg ? metal::fast::exp2(m_old - m_new) : 1.0f;
            const float w           = (valid && has_any) ? metal::fast::exp2(sc - m_new) : 0.0f;
            const float l_tile      = simd_sum(w);
            sP[r * 32 + int(lane)]  = half(w);
            if (lane == 0u) s_alpha[r] = alpha;
            m_run[q] = m_new;
            if (has_any) l_run[q] = m_old_valid ? fma(l_run[q], alpha, l_tile) : l_tile;
            any_chg |= chg;
        }
        const uint sg_chg = simd_any(any_chg) ? 1u : 0u;
        if (lane == 0u) s_sg_changed[warp] = sg_chg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale cO (skipped when no head changed max) + PV MPP accumulate.
        const uint any_s = s_sg_changed[0] | s_sg_changed[1] | s_sg_changed[2] | s_sg_changed[3] |
                           s_sg_changed[4] | s_sg_changed[5] | s_sg_changed[6] | s_sg_changed[7];
        if (any_s != 0u) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    cO[i] *= s_alpha[cO.get_multidimensional_index(i)[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cO);

        cur   = nxt;
        n_sub = s_n_sub[cur];
        if (n_sub > 0) {
#pragma clang loop unroll(full)
            for (int it = 0; it < kTokPerWarp; ++it) {
                const int tok = it * SG + int(warp);
                const int cid = (tok < n_sub) ? s_cells[cur][tok] : -1;
                k_u4[it] = load_one_u4(f16_k_head, kc, k_cs, cid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u && int(warp) < G) {
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; ++q) {
            if (q < qt_here) {
                const ulong slot    = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + int(warp))) * ulong(n_splits) + ulong(split_id);
                const bool  has_val = (l_run[q] > 0.0f);
                part_m[slot] = has_val ? (m_run[q] * kQsaLn2) : -FLT_MAX;
                part_l[slot] = has_val ? l_run[q] : 0.0f;
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            const int  r   = int(ids[1]);
            const int  q   = r >> 3;
            const int  h   = r & 7;
            if (q < qt_here && h < G) {
                const ulong slot = (ulong(row0 + q) * ulong(n_head) + ulong(h_base + h)) * ulong(n_splits) + ulong(split_id);
                part_acc[slot * 256ul + ulong(ids[0])] = cO[i];
            }
        }
    }
}

template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_kernel<QsaA10SeqsQdevF16PfxArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_kernel<QsaA10SeqsQdevF16PfxArgs>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_inline")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_kernel<QsaA10SeqsQdevF16PfxInlineArgs>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_kernel<QsaA10SeqsQdevF16PfxInlineArgs>;
)MSL";

const std::string& mpp_qdev_pfx_f16_source() {
    static const std::string src(kNvfp4MppQdevPfxF16Msl);
    return src;
}

bool base_merge_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = metal_detail::qsa_a10_source();
            std::string err;
            for (const char* k : kBaseMergeKernels) {
                if (metal_detail::pipeline("poly_qsa_a10", src.c_str(), k, err) == nullptr) return false;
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
    if (dim != 256 || rows < 1 || rows > metal_detail::QsaA10SeqsDevDesc::kMaxRows ||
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

// Per-stream lazy host descriptor ring (single contiguous 768 KiB buffer + per-slot completion event)
// + lazy Q_h staging buffer + fallback part_buf + lazy <=16 MiB FP16 shared-prefix scratch.
// Allocates 0 GPU bytes until first valid opt-in launch; released on stream/engine teardown.
struct Nvfp4MppHostRing {
    static constexpr uint32_t kSlots = 64u;
    static constexpr size_t kSlotBytes =
        size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * sizeof(metal_detail::QsaA10SeqsGroupDesc);
    static constexpr size_t kRingBytes = size_t(kSlots) * kSlotBytes;

    struct StreamState {
        void*      groups_buf = nullptr;
        gpu::Event slot_ev[kSlots]{};
        bool       slot_used[kSlots]{};
        uint32_t   next = 0;
        void*      q_h_buf = nullptr;
        size_t     q_h_cap = 0;
        void*      row_flags_buf = nullptr;
        size_t     row_flags_cap = 0;
        float*     scratch_part = nullptr;
        size_t     scratch_floats = 0;
        void*      pfx_f16_buf = nullptr;
        size_t     pfx_f16_bytes = 0;

        bool empty() const noexcept {
            if (groups_buf || q_h_buf || row_flags_buf || scratch_part || pfx_f16_buf) return false;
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
            if (row_flags_buf) {
                (void) gpu::free_device(row_flags_buf);
                row_flags_buf = nullptr;
                row_flags_cap = 0;
            }
            if (scratch_part) {
                (void) gpu::free_device(scratch_part);
                scratch_part = nullptr;
                scratch_floats = 0;
            }
            if (pfx_f16_buf) {
                (void) gpu::free_device(pfx_f16_buf);
                pfx_f16_buf = nullptr;
                pfx_f16_bytes = 0;
            }
        }
    };

    std::mutex mu;
    std::atomic<bool> has_allocs{false};
    std::unordered_map<void*, StreamState> by_stream;

    ~Nvfp4MppHostRing() {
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

    size_t stream_pfx_f16_bytes(void* stream) noexcept {
        if (!has_allocs.load(std::memory_order_acquire)) return 0ULL;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_stream.find(stream);
        return (it != by_stream.end()) ? it->second.pfx_f16_bytes : 0ULL;
    }

    size_t stream_row_flags_bytes(void* stream) noexcept {
        if (!has_allocs.load(std::memory_order_acquire)) return 0ULL;
        std::lock_guard<std::mutex> lk(mu);
        auto it = by_stream.find(stream);
        return (it != by_stream.end()) ? it->second.row_flags_cap : 0ULL;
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

    void* ensure_qh(StreamState& st, size_t need_bytes, void* stream, bool exact_size = false) {
        if (st.q_h_buf && st.q_h_cap >= need_bytes) return st.q_h_buf;
        if (st.q_h_buf) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            (void) gpu::free_device(st.q_h_buf);
            st.q_h_buf = nullptr;
            st.q_h_cap = 0;
        }
        const size_t alloc_b = exact_size
            ? need_bytes
            : std::max<size_t>(
                  need_bytes, metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(metal_detail::QsaA10SeqsDevDesc::kMaxRows, 2));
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

    void* ensure_pfx_f16(StreamState& st, size_t need_bytes, void* stream) {
        if (need_bytes == 0ULL || need_bytes > metal_detail::kQsaNvfp4PfxF16MaxBytes) return nullptr;
        if (st.pfx_f16_buf && st.pfx_f16_bytes >= need_bytes) return st.pfx_f16_buf;
        if (st.pfx_f16_buf) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            (void) gpu::free_device(st.pfx_f16_buf);
            st.pfx_f16_buf = nullptr;
            st.pfx_f16_bytes = 0;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, need_bytes) != gpu::kSuccess || !p) return nullptr;
        st.pfx_f16_buf = p;
        st.pfx_f16_bytes = need_bytes;
        has_allocs.store(true, std::memory_order_release);
        return st.pfx_f16_buf;
    }

    void* ensure_row_flags(StreamState& st, size_t need_bytes, void* stream) {
        if (need_bytes == 0ULL) return nullptr;
        if (st.row_flags_buf && st.row_flags_cap >= need_bytes) return st.row_flags_buf;
        if (st.row_flags_buf) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            (void) gpu::free_device(st.row_flags_buf);
            st.row_flags_buf = nullptr;
            st.row_flags_cap = 0;
        }
        const size_t alloc_b = std::max<size_t>(
            need_bytes,
            metal_detail::qsa_a10_nvfp4_mpp_row_flags_bytes(metal_detail::QsaA10SeqsDevDesc::kMaxRows));
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess || !p) return nullptr;
        st.row_flags_buf = p;
        st.row_flags_cap = alloc_b;
        has_allocs.store(true, std::memory_order_release);
        return st.row_flags_buf;
    }
};

Nvfp4MppHostRing& host_ring() {
    static Nvfp4MppHostRing ring;
    return ring;
}

// Target >= 8 TGs/core (baseline) or calibrated >= 4 TGs/core when QSA_NVFP4_PFX_F16 is enabled
// (allowing lo=1 once base_tgs >= 2*gpu_cores to avoid excess Split-K + merge overhead at high C).
int pick_mpp_qdev_splits(int n_groups, int n_kv, int sel_cap, int gpu_cores,
                         bool calibrated = false) noexcept {
    const int base_tgs   = std::max(1, n_groups * n_kv);
    const int target_tgs = calibrated ? std::max(64, gpu_cores * 4)
                                      : std::max(64, gpu_cores * 8);
    const int want       = (target_tgs + base_tgs - 1) / base_tgs;
    const int max_by_sel = std::max(1, (sel_cap + 63) / 64);
    const int hi         = std::min(16, max_by_sel);
    const int lo         = calibrated
        ? ((base_tgs >= gpu_cores * 2) ? 1 : std::min(2, hi))
        : std::min(2, hi);
    return std::clamp(want, lo, hi);
}

// Apple10 Ultra Decode V4 split schedule:
//   - n_kv == 2, n_groups <= 16: R <= 16 (ng <= 8) -> s16, 17 <= R <= 24 (ng <= 12) -> s12,
//     25 <= R <= 32 (ng <= 16) -> s8 (measured 1.54x..1.86x vs V3 at >= 256 TGs on 64-core Ultra).
//   - Larger batches (ng > 16) or non-2 KV-head geometries: calibrated >= 4 TGs/core (R=64 -> s4,
//     R=128 -> s2, R=256 -> s1) to preserve scratch fit and avoid merge bloat.
int pick_mpp_qdev_v4_splits(int rows, int n_groups, int n_kv, int sel_cap, int gpu_cores) noexcept {
    const int max_by_sel = std::max(1, (sel_cap + 63) / 64);
    const int hi         = std::min(16, max_by_sel);
    if (n_kv == 2 && n_groups >= 1 && n_groups <= 16) {
        const int want = (rows <= 16 && n_groups <= 8) ? 16
                       : (rows <= 24 && n_groups <= 12) ? 12
                       : 8;
        return std::clamp(want, std::min(2, hi), hi);
    }
    return pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, /*calibrated=*/true);
}

bool collect_kv_refs(const void* const* kv_refs, size_t n_kv_refs, bool kv_refs_unique,
                     size_t max_kv_refs,
                     const void** dst_refs, gpu::metal::Access* dst_modes, size_t* dst_sizes,
                     size_t& out_count) {
    out_count = 0;
    if (n_kv_refs == 0) return true;
    size_t n_kv_out = 0;
    if (kv_refs_unique) {
        if (n_kv_refs > max_kv_refs) return false;
        for (size_t i = 0; i < n_kv_refs; ++i) {
            if (kv_refs[i]) dst_refs[n_kv_out++] = kv_refs[i];
        }
    } else if (n_kv_refs <= max_kv_refs) {
        for (size_t i = 0; i < n_kv_refs; ++i) {
            if (kv_refs[i]) dst_refs[n_kv_out++] = kv_refs[i];
        }
        if (n_kv_out > 1) {
            std::sort(dst_refs, dst_refs + n_kv_out);
            n_kv_out = size_t(std::unique(dst_refs, dst_refs + n_kv_out) - dst_refs);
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
        if (tmp.size() > max_kv_refs) return false;
        n_kv_out = tmp.size();
        for (size_t i = 0; i < n_kv_out; ++i) {
            dst_refs[i] = tmp[i];
        }
    }
    for (size_t i = 0; i < n_kv_out; ++i) {
        dst_modes[i] = gpu::metal::Access::R;
        dst_sizes[i] = 0ULL;
    }
    out_count = n_kv_out;
    return true;
}

bool launch_qdev_impl(const float* q, void* q_h_buf, size_t q_h_bytes,
                      const metal_detail::QsaA10SeqsGroupDesc* d_groups,
                      const metal_detail::QsaA10SeqsGroupDesc* h_inline_groups, int n_groups,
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
    const bool use_inline = (h_inline_groups != nullptr);
    const void* d_groups_dev = nullptr;
    if (use_inline) {
        if (d_groups != nullptr) return false;
        if (n_groups < 1 || n_groups > metal_detail::kQsaMppInlineMaxGroups) return false;
    } else {
        if (!d_groups || (uintptr_t(d_groups) & 7u) != 0u ||
            n_groups < 1 || n_groups > metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) {
            return false;
        }
        d_groups_dev = map_metal_dev_ptr(d_groups);
        if (!d_groups_dev || (uintptr_t(d_groups_dev) & 7u) != 0u) return false;
    }
    if (n_kv_refs > 0 && !kv_refs) return false;
    const size_t need_qh = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    if (!q_h_buf || (uintptr_t(q_h_buf) & 15u) != 0u || q_h_bytes < need_qh) return false;
    if (!metal_detail::qsa_a10_nvfp4_mpp_qdev_ready()) return false;

    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const bool calibrated_splits = nvfp4_pfx_f16_flag_on() && nvfp4_mpp_flag_on() && nvfp4_mpp_hw_capable();
    const int n_splits = (force_splits > 0)
        ? std::min({64, force_splits, max_by_buf})
        : std::min(pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, calibrated_splits),
                   max_by_buf);
    if (n_splits < 1) return false;

    const int rows_pad = rows + 2;
    const size_t q_b   = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t qh_b  = need_qh;

    const size_t ml_floats  = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m   = part_buf + acc_floats;
    float* part_l   = part_m + ml_floats;

    const size_t grp_b = use_inline ? 0ULL : (sizeof(metal_detail::QsaA10SeqsGroupDesc) * size_t(n_groups));
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b  = 4ULL * ml_floats;

    // Validate & deduplicate kv_refs BEFORE encoding any dispatch (fail closed without silent truncation).
    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    constexpr size_t kMaxFixedRefs = 7u;
    const void*        refs[kMaxFixedRefs + kMaxKvRefs];
    gpu::metal::Access modes[kMaxFixedRefs + kMaxKvRefs];
    size_t             sizes[kMaxFixedRefs + kMaxKvRefs];

    size_t n_fixed = 0;
    refs[n_fixed] = q_h_buf;   modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = qh_b;
    if (!use_inline) {
        refs[n_fixed] = d_groups; modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = grp_b;
    }
    refs[n_fixed] = sel_ids;   modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = ids_b;
    refs[n_fixed] = sel_count; modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = cnt_b;
    refs[n_fixed] = part_acc;  modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = acc_b;
    refs[n_fixed] = part_m;    modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    refs[n_fixed] = part_l;    modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    size_t n_kv_out = 0;
    if (!collect_kv_refs(kv_refs, n_kv_refs, kv_refs_unique, kMaxKvRefs,
                         refs + n_fixed, modes + n_fixed, sizes + n_fixed, n_kv_out)) {
        return false;
    }
    const size_t n_refs = n_fixed + n_kv_out;

    // 1. Pack float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256].
    {
        QsaPackQArgs pa{q, q_h_buf, rows, rows_pad, n_head, n_kv};
        const void* prefs[2] = {q, q_h_buf};
        const gpu::metal::Access pmodes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t psizes[2] = {q_b, qh_b};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, q_b + qh_b, 0ULL);
        }
        metal_detail::dispatch(kLibQdev, mpp_qdev_source(), "q4_qsa_a10_pack_q_nvfp4_mpp", pa, stream,
                               {uint32_t(rows_pad), uint32_t(n_kv), 1u}, 256u,
                               {prefs, 2u, true, nullptr, pmodes, psizes}, 0u, /*fast_math=*/false);
    }

    // 2. Paired device-half-Q TM=16 NK=32 SG=8 MPP split-K attention.
    QsaA10SeqsQdevArgs a{};
    a.q_h       = q_h_buf;
    a.groups    = use_inline ? nullptr : d_groups_dev;
    a.sel_ids   = sel_ids;
    a.sel_count = sel_count;
    a.part_acc  = part_acc;
    a.part_m    = part_m;
    a.part_l    = part_l;
    a.k_cs      = uint64_t(n_kv) * 144ULL;
    a.v_cs      = uint64_t(n_kv) * 144ULL;
    a.sel_cap   = sel_cap;
    a.n_splits  = n_splits;
    a.n_head    = n_head;
    a.n_kv      = n_kv;
    a.rows      = rows;
    a.rows_pad  = rows_pad;
    a.n_groups  = n_groups;
    a.scale     = scale;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 144ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                    qh_b + grp_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL);
    }

    if (use_inline) {
        QsaA10SeqsQdevInlineArgs ia{};
        ia.base = a;
        for (int i = 0; i < n_groups; ++i) {
            ia.inline_groups[i] = h_inline_groups[i];
            ia.inline_groups[i].k_data     = map_metal_dev_ptr(h_inline_groups[i].k_data);
            ia.inline_groups[i].v_data     = map_metal_dev_ptr(h_inline_groups[i].v_data);
            ia.inline_groups[i].pfx_k_data = map_metal_dev_ptr(h_inline_groups[i].pfx_k_data);
            ia.inline_groups[i].pfx_v_data = map_metal_dev_ptr(h_inline_groups[i].pfx_v_data);
        }
        const char* ksplit = use_cow
            ? "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_inline"
            : "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_inline";
        metal_detail::dispatch(kLibQdev, mpp_qdev_source(), ksplit, ia, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    } else {
        const char* ksplit = use_cow
            ? "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow"
            : "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev";
        metal_detail::dispatch(kLibQdev, mpp_qdev_source(), ksplit, a, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }

    // 3. Merge splits (+ optional fused sigmoid gate & half/Q8_1 output).
    // For n_splits < 8, base merge avoids 8.4 KiB TGSM + idle warps; for >= 8 splits, 8-warp w8 wins.
    const bool use_w8 = merge_v2 && (n_splits >= 8) && metal_detail::qsa_a10_merge_v2_ready();
    metal_detail::qsa_a10_launch_merge_raw(part_acc, part_m, part_l, acc_floats, ml_floats,
                                           qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                                           n_splits, n_head, rows, stream, use_w8);
    return true;
}

bool launch_qdev_pfx_f16_impl(const float* q, void* q_h_buf, size_t q_h_bytes,
                              void* pfx_f16_buf, size_t pfx_f16_bytes,
                              const void* pfx_k_nv4, const void* pfx_v_nv4, int pfx_len,
                              const metal_detail::QsaA10SeqsGroupDesc* d_groups,
                              const metal_detail::QsaA10SeqsGroupDesc* h_inline_groups, int n_groups,
                              const void* const* kv_refs, size_t n_kv_refs, bool kv_refs_unique,
                              int rows,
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
    const bool use_inline = (h_inline_groups != nullptr);
    const void* d_groups_dev = nullptr;
    if (use_inline) {
        if (d_groups != nullptr) return false;
        if (n_groups < 1 || n_groups > metal_detail::kQsaMppInlineMaxGroups) return false;
    } else {
        if (!d_groups || (uintptr_t(d_groups) & 7u) != 0u ||
            n_groups < 1 || n_groups > metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) {
            return false;
        }
        d_groups_dev = map_metal_dev_ptr(d_groups);
        if (!d_groups_dev || (uintptr_t(d_groups_dev) & 7u) != 0u) return false;
    }
    if (n_kv_refs > 0 && !kv_refs) return false;
    const size_t need_qh = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    if (!q_h_buf || (uintptr_t(q_h_buf) & 15u) != 0u || q_h_bytes < need_qh) return false;
    if (!pfx_k_nv4 || !pfx_v_nv4 || ((uintptr_t(pfx_k_nv4) | uintptr_t(pfx_v_nv4)) & 3u) != 0u) return false;
    const size_t need_f16 = metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, n_kv);
    if (need_f16 == 0ULL || !pfx_f16_buf || (uintptr_t(pfx_f16_buf) & 15u) != 0u || pfx_f16_bytes < need_f16) {
        return false;
    }
    if (!metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_ready()) return false;

    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int n_splits = (force_splits > 0)
        ? std::min({64, force_splits, max_by_buf})
        : std::min(pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, /*calibrated=*/true),
                   max_by_buf);
    if (n_splits < 1) return false;

    const int pfx_stride = ((pfx_len + 31) / 32) * 32;
    const size_t plane_b = size_t(n_kv) * size_t(pfx_stride) * 256ULL * sizeof(uint16_t);
    const size_t f16_b   = 2ULL * plane_b;
    void* const f16_k    = pfx_f16_buf;
    void* const f16_v    = static_cast<uint8_t*>(pfx_f16_buf) + plane_b;

    const int rows_pad = rows + 2;
    const size_t q_b   = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t qh_b  = need_qh;

    const size_t ml_floats  = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m   = part_buf + acc_floats;
    float* part_l   = part_m + ml_floats;

    const size_t grp_b = use_inline ? 0ULL : (sizeof(metal_detail::QsaA10SeqsGroupDesc) * size_t(n_groups));
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b  = 4ULL * ml_floats;

    // Validate & deduplicate kv_refs BEFORE encoding any dispatch.
    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    constexpr size_t kMaxFixedRefs = 8u;
    const void*        refs[kMaxFixedRefs + kMaxKvRefs];
    gpu::metal::Access modes[kMaxFixedRefs + kMaxKvRefs];
    size_t             sizes[kMaxFixedRefs + kMaxKvRefs];

    size_t n_fixed = 0;
    refs[n_fixed] = q_h_buf;     modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = qh_b;
    if (!use_inline) {
        refs[n_fixed] = d_groups; modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = grp_b;
    }
    refs[n_fixed] = sel_ids;     modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = ids_b;
    refs[n_fixed] = sel_count;   modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = cnt_b;
    refs[n_fixed] = pfx_f16_buf; modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = f16_b;
    refs[n_fixed] = part_acc;    modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = acc_b;
    refs[n_fixed] = part_m;      modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    refs[n_fixed] = part_l;      modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    size_t n_kv_out = 0;
    if (!collect_kv_refs(kv_refs, n_kv_refs, kv_refs_unique, kMaxKvRefs,
                         refs + n_fixed, modes + n_fixed, sizes + n_fixed, n_kv_out)) {
        return false;
    }
    const size_t n_refs = n_fixed + n_kv_out;

    // 0. Pre-dequant shared NVFP4 prefix [pfx_len, n_kv, 144 B] -> SLC-hot FP16 [2, n_kv, pfx_stride, 256].
    {
        const uint64_t kv_cs = uint64_t(n_kv) * 144ULL;
        const size_t in_b    = size_t(pfx_len) * size_t(kv_cs);
        QsaNvfp4PfxDqArgs da{};
        da.pfx_k_nv4  = map_metal_dev_ptr(pfx_k_nv4);
        da.pfx_v_nv4  = map_metal_dev_ptr(pfx_v_nv4);
        da.f16_k      = f16_k;
        da.f16_v      = f16_v;
        da.k_cs       = kv_cs;
        da.v_cs       = kv_cs;
        da.pfx_len    = pfx_len;
        da.pfx_stride = pfx_stride;
        da.n_kv       = n_kv;
        const void* drefs[3]            = {pfx_k_nv4, pfx_v_nv4, pfx_f16_buf};
        const gpu::metal::Access dmodes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t dsizes[3]          = {in_b, in_b, f16_b};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, 2ULL * in_b + f16_b, 0ULL);
        }
        metal_detail::dispatch(kLibQdevPfxF16, mpp_qdev_pfx_f16_source(), "q4_qsa_nvfp4_pfx_dq_to_f16",
                               da, stream, {uint32_t(pfx_stride / 8), uint32_t(n_kv), 1u}, 256u,
                               {drefs, 3u, true, nullptr, dmodes, dsizes}, 0u, /*fast_math=*/false);
    }

    // 1. Pack float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256].
    {
        QsaPackQArgs pa{q, q_h_buf, rows, rows_pad, n_head, n_kv};
        const void* prefs[2] = {q, q_h_buf};
        const gpu::metal::Access pmodes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t psizes[2] = {q_b, qh_b};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, q_b + qh_b, 0ULL);
        }
        metal_detail::dispatch(kLibQdev, mpp_qdev_source(), "q4_qsa_a10_pack_q_nvfp4_mpp", pa, stream,
                               {uint32_t(rows_pad), uint32_t(n_kv), 1u}, 256u,
                               {prefs, 2u, true, nullptr, pmodes, psizes}, 0u, /*fast_math=*/false);
    }

    // 2. Pipelined FP16 shared-prefix gather + inline NVFP4 suffix MPP split-K attention.
    QsaA10SeqsQdevF16PfxArgs a{};
    a.q_h        = q_h_buf;
    a.groups     = use_inline ? nullptr : d_groups_dev;
    a.sel_ids    = sel_ids;
    a.sel_count  = sel_count;
    a.f16_k      = f16_k;
    a.f16_v      = f16_v;
    a.part_acc   = part_acc;
    a.part_m     = part_m;
    a.part_l     = part_l;
    a.k_cs       = uint64_t(n_kv) * 144ULL;
    a.v_cs       = uint64_t(n_kv) * 144ULL;
    a.sel_cap    = sel_cap;
    a.n_splits   = n_splits;
    a.n_head     = n_head;
    a.n_kv       = n_kv;
    a.rows       = rows;
    a.rows_pad   = rows_pad;
    a.n_groups   = n_groups;
    a.pfx_stride = pfx_stride;
    a.scale      = scale;
    a.pfx_len    = pfx_len;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_f16_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 512ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                    qh_b + grp_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_f16_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL);
    }

    if (use_inline) {
        QsaA10SeqsQdevF16PfxInlineArgs ia{};
        ia.base = a;
        for (int i = 0; i < n_groups; ++i) {
            ia.inline_groups[i] = h_inline_groups[i];
            ia.inline_groups[i].k_data     = map_metal_dev_ptr(h_inline_groups[i].k_data);
            ia.inline_groups[i].v_data     = map_metal_dev_ptr(h_inline_groups[i].v_data);
            ia.inline_groups[i].pfx_k_data = map_metal_dev_ptr(h_inline_groups[i].pfx_k_data);
            ia.inline_groups[i].pfx_v_data = map_metal_dev_ptr(h_inline_groups[i].pfx_v_data);
        }
        metal_detail::dispatch(kLibQdevPfxF16, mpp_qdev_pfx_f16_source(),
                               "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx_inline", ia, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    } else {
        metal_detail::dispatch(kLibQdevPfxF16, mpp_qdev_pfx_f16_source(),
                               "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx", a, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }

    // 3. Merge splits (+ optional fused sigmoid gate & half/Q8_1 output).
    const bool use_w8 = merge_v2 && (n_splits >= 8) && metal_detail::qsa_a10_merge_v2_ready();
    metal_detail::qsa_a10_launch_merge_raw(part_acc, part_m, part_l, acc_floats, ml_floats,
                                           qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                                           n_splits, n_head, rows, stream, use_w8);
    return true;
}

bool launch_qdev_v4_impl(const float* q, void* q_h_buf, size_t q_h_bytes,
                         void* row_flags_buf, size_t row_flags_bytes,
                         const metal_detail::QsaA10SeqsGroupDesc* d_groups,
                         const metal_detail::QsaA10SeqsGroupDesc* h_inline_groups, int n_groups,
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
    const bool use_inline = (h_inline_groups != nullptr);
    const void* d_groups_dev = nullptr;
    if (use_inline) {
        if (d_groups != nullptr) return false;
        if (n_groups < 1 || n_groups > metal_detail::kQsaMppInlineMaxGroups) return false;
    } else {
        if (!d_groups || (uintptr_t(d_groups) & 7u) != 0u ||
            n_groups < 1 || n_groups > metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) {
            return false;
        }
        d_groups_dev = map_metal_dev_ptr(d_groups);
        if (!d_groups_dev || (uintptr_t(d_groups_dev) & 7u) != 0u) return false;
    }
    if (n_kv_refs > 0 && !kv_refs) return false;
    const size_t need_qh    = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    const size_t need_flags = metal_detail::qsa_a10_nvfp4_mpp_row_flags_bytes(rows);
    if (!q_h_buf || (uintptr_t(q_h_buf) & 15u) != 0u || q_h_bytes < need_qh) return false;
    if (!row_flags_buf || (uintptr_t(row_flags_buf) & 15u) != 0u || row_flags_bytes < need_flags) return false;
    if (!metal_detail::qsa_a10_nvfp4_mpp_v4_ready()) return false;

    // V4 uses 16-byte uint4 KV vector loads; fail closed cleanly if any non-null KV pool is misaligned.
    for (size_t i = 0; i < n_kv_refs; ++i) {
        if (kv_refs[i] && (uintptr_t(kv_refs[i]) & 15u) != 0u) return false;
    }
    if (use_inline) {
        for (int i = 0; i < n_groups; ++i) {
            const auto& g = h_inline_groups[i];
            if (((uintptr_t(g.k_data) | uintptr_t(g.v_data) |
                  uintptr_t(g.pfx_k_data) | uintptr_t(g.pfx_v_data)) & 15u) != 0u) {
                return false;
            }
        }
    }

    const size_t per_split = size_t(rows) * size_t(n_head) * size_t(dim + 2);
    const int max_by_buf = (per_split > 0) ? int(std::min<size_t>(64ULL, part_floats / per_split)) : 0;
    if (max_by_buf < 1) return false;

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int n_splits = (force_splits > 0)
        ? std::min({64, force_splits, max_by_buf})
        : std::min(pick_mpp_qdev_v4_splits(rows, n_groups, n_kv, sel_cap, gpu_cores), max_by_buf);
    if (n_splits < 1) return false;

    const int rows_pad  = rows + 2;
    const size_t q_b    = 4ULL * size_t(rows) * size_t(n_head) * 256ULL;
    const size_t qh_b   = need_qh;
    const size_t fl_b   = need_flags;

    const size_t ml_floats  = size_t(rows) * size_t(n_head) * size_t(n_splits);
    const size_t acc_floats = ml_floats * 256ULL;
    float* part_acc = part_buf;
    float* part_m   = part_buf + acc_floats;
    float* part_l   = part_m + ml_floats;

    const size_t grp_b = use_inline ? 0ULL : (sizeof(metal_detail::QsaA10SeqsGroupDesc) * size_t(n_groups));
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b  = 4ULL * ml_floats;

    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    constexpr size_t kMaxFixedRefs = 8u;
    const void*        refs[kMaxFixedRefs + kMaxKvRefs];
    gpu::metal::Access modes[kMaxFixedRefs + kMaxKvRefs];
    size_t             sizes[kMaxFixedRefs + kMaxKvRefs];

    size_t n_fixed = 0;
    refs[n_fixed] = q_h_buf;       modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = qh_b;
    if (!use_inline) {
        refs[n_fixed] = d_groups;  modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = grp_b;
    }
    refs[n_fixed] = sel_ids;       modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = ids_b;
    refs[n_fixed] = sel_count;     modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = cnt_b;
    refs[n_fixed] = row_flags_buf; modes[n_fixed] = gpu::metal::Access::R; sizes[n_fixed++] = fl_b;
    refs[n_fixed] = part_acc;      modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = acc_b;
    refs[n_fixed] = part_m;        modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    refs[n_fixed] = part_l;        modes[n_fixed] = gpu::metal::Access::W; sizes[n_fixed++] = ml_b;
    size_t n_kv_out = 0;
    if (!collect_kv_refs(kv_refs, n_kv_refs, kv_refs_unique, kMaxKvRefs,
                         refs + n_fixed, modes + n_fixed, sizes + n_fixed, n_kv_out)) {
        return false;
    }
    const size_t n_refs = n_fixed + n_kv_out;

    // Prepare inline descriptors (and verify mapped 16B alignment) BEFORE encoding any dispatch.
    QsaA10SeqsV4InlineArgs ia{};
    if (use_inline) {
        for (int i = 0; i < n_groups; ++i) {
            ia.inline_groups[i]            = h_inline_groups[i];
            ia.inline_groups[i].k_data     = map_metal_dev_ptr(h_inline_groups[i].k_data);
            ia.inline_groups[i].v_data     = map_metal_dev_ptr(h_inline_groups[i].v_data);
            ia.inline_groups[i].pfx_k_data = map_metal_dev_ptr(h_inline_groups[i].pfx_k_data);
            ia.inline_groups[i].pfx_v_data = map_metal_dev_ptr(h_inline_groups[i].pfx_v_data);
            if (((uintptr_t(ia.inline_groups[i].k_data) | uintptr_t(ia.inline_groups[i].v_data) |
                  uintptr_t(ia.inline_groups[i].pfx_k_data) | uintptr_t(ia.inline_groups[i].pfx_v_data)) & 15u) != 0u) {
                return false;
            }
        }
    }

    const auto& v4_src = metal_detail::qsa_a10_nvfp4_mpp_v4_source();

    // 1. Pack float Q -> device half Q_h + single-pass per-row sel_ids validation -> row_flags[rows].
    {
        QsaPackQFlagsArgs pa{};
        pa.q_in      = q;
        pa.q_out     = q_h_buf;
        pa.sel_ids   = sel_ids;
        pa.sel_count = sel_count;
        pa.row_flags = row_flags_buf;
        pa.rows      = rows;
        pa.rows_pad  = rows_pad;
        pa.n_head    = n_head;
        pa.n_kv      = n_kv;
        pa.sel_cap   = sel_cap;
        const void* prefs[5] = {q, sel_ids, sel_count, q_h_buf, row_flags_buf};
        const gpu::metal::Access pmodes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W,
        };
        const size_t psizes[5] = {q_b, ids_b, cnt_b, qh_b, fl_b};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, q_b + qh_b + ids_b + cnt_b + fl_b, 0ULL);
        }
        metal_detail::dispatch(kLibQdevV4, v4_src, "q4_qsa_a10_pack_q_with_flags", pa, stream,
                               {uint32_t(rows_pad), uint32_t(n_kv), 1u}, 256u,
                               {prefs, 5u, true, nullptr, pmodes, psizes}, 0u, /*fast_math=*/false);
    }

    // 2. V4 warp-specialized zero-sS reg-softmax Split-K attention.
    QsaA10SeqsQdevArgs base{};
    base.q_h       = q_h_buf;
    base.groups    = use_inline ? nullptr : d_groups_dev;
    base.sel_ids   = sel_ids;
    base.sel_count = sel_count;
    base.part_acc  = part_acc;
    base.part_m    = part_m;
    base.part_l    = part_l;
    base.k_cs      = uint64_t(n_kv) * 144ULL;
    base.v_cs      = uint64_t(n_kv) * 144ULL;
    base.sel_cap   = sel_cap;
    base.n_splits  = n_splits;
    base.n_head    = n_head;
    base.n_kv      = n_kv;
    base.rows      = rows;
    base.rows_pad  = rows_pad;
    base.n_groups  = n_groups;
    base.scale     = scale;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 144ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                      qh_b + grp_b + ids_b + cnt_b + fl_b + acc_b + 2ULL * ml_b + kv_b,
                                      4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL);
    }

    if (use_inline) {
        ia.base      = base;
        ia.row_flags = row_flags_buf;
        const char* ksplit = use_cow
            ? "q4_qsa_a10_attend_seqs_v4_cow_inline"
            : "q4_qsa_a10_attend_seqs_v4_inline";
        metal_detail::dispatch(kLibQdevV4, v4_src, ksplit, ia, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    } else {
        QsaA10SeqsV4Args va{};
        va.base      = base;
        va.row_flags = row_flags_buf;
        const char* ksplit = use_cow
            ? "q4_qsa_a10_attend_seqs_v4_cow"
            : "q4_qsa_a10_attend_seqs_v4";
        metal_detail::dispatch(kLibQdevV4, v4_src, ksplit, va, stream,
                               {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                               {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);
    }

    // 3. Merge splits (+ optional fused sigmoid gate & half/Q8_1 output).
    const bool use_w8 = merge_v2 && (n_splits >= 8) && metal_detail::qsa_a10_merge_v2_ready();
    metal_detail::qsa_a10_launch_merge_raw(part_acc, part_m, part_l, acc_floats, ml_floats,
                                           qg, out_xh, out_f32, q8_out, want_xh, want_q8,
                                           n_splits, n_head, rows, stream, use_w8);
    return true;
}

std::atomic<int> g_v4_ready_cache{-1};

bool qsa_a10_nvfp4_mpp_v4_ready_if_warm() noexcept {
    if (!metal_detail::hw_topo().is_apple10 || metal_detail::metal_force_m3_enabled() ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    return g_v4_ready_cache.load(std::memory_order_acquire) == 1;
}

}  // namespace

namespace metal_detail {

bool qsa_a10_nvfp4_pfx_f16_flag_on() noexcept {
    return nvfp4_pfx_f16_flag_on();
}

bool qsa_a10_nvfp4_mpp_qdev_ready() noexcept {
    if (!hw_topo().is_apple10 || metal_force_m3_enabled() || mm_backend() != MmBackend::Metal4Mpp) return false;
    static const bool ok = []() noexcept -> bool {
        try {
            const auto& src = mpp_qdev_source();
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

bool qsa_a10_nvfp4_mpp_pfx_f16_ready() noexcept {
    if (!hw_topo().is_apple10 || metal_force_m3_enabled() || mm_backend() != MmBackend::Metal4Mpp) return false;
    static const bool ok = []() noexcept -> bool {
        try {
            if (!qsa_a10_nvfp4_mpp_qdev_ready()) return false;
            const auto& src = mpp_qdev_pfx_f16_source();
            std::string err;
            for (const char* k : kQdevPfxF16Kernels) {
                auto* p = pipeline(kLibQdevPfxF16, src.c_str(), k, err, /*fast_math=*/false);
                if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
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

const std::string& qsa_a10_nvfp4_mpp_v4_source() {
    static const std::string src = read_source(STRATA_POLY_QSA_A10_NVFP4_MPP_V4_SOURCE);
    return src;
}

bool qsa_a10_nvfp4_mpp_v4_ready() noexcept {
    if (!hw_topo().is_apple10 || metal_force_m3_enabled() || mm_backend() != MmBackend::Metal4Mpp) return false;
    const int cached = g_v4_ready_cache.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) return cached != 0;

    static std::mutex v4_mu;
    std::lock_guard<std::mutex> lk(v4_mu);
    const int again = g_v4_ready_cache.load(std::memory_order_acquire);
    if (again >= 0) return again != 0;

    bool ok = false;
    if (qsa_attend_a10_nvfp4_layout_probe_ok()) {
        try {
            const auto& src = qsa_a10_nvfp4_mpp_v4_source();
            if (!src.empty()) {
                std::string err;
                ok = true;
                for (const char* k : kQdevV4Kernels) {
                    auto* p = pipeline(kLibQdevV4, src.c_str(), k, err, /*fast_math=*/false);
                    if (p == nullptr || gpu::metal::max_threads(p) < 256u) {
                        ok = false;
                        break;
                    }
                }
                if (ok) ok = base_merge_ready() && qsa_a10_merge_v2_ready();
            }
        } catch (...) {
            ok = false;
        }
    }
    g_v4_ready_cache.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

int qsa_a10_nvfp4_mpp_pick_splits_for_test(int n_groups, int n_kv, int sel_cap,
                                           int gpu_cores, bool calibrated) noexcept {
    return pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, calibrated);
}

int qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(int rows, int n_groups, int n_kv, int sel_cap,
                                              int gpu_cores) noexcept {
    return pick_mpp_qdev_v4_splits(rows, n_groups, n_kv, sel_cap, gpu_cores);
}

size_t qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(void* stream) noexcept {
    return host_ring().stream_pfx_f16_bytes(stream);
}

size_t qsa_a10_nvfp4_mpp_stream_row_flags_bytes_for_test(void* stream) noexcept {
    return host_ring().stream_row_flags_bytes(stream);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(const float* q, void* q_h_buf, size_t q_h_bytes,
                                                const QsaA10SeqsGroupDesc* d_groups, int n_groups,
                                                const void* const* kv_refs, size_t n_kv_refs,
                                                int rows, bool use_cow,
                                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                                const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                                float* part_buf, size_t part_floats,
                                                int dim, int n_head, int n_kv, float scale, void* stream,
                                                int force_splits, bool merge_v2) {
    return launch_qdev_impl(q, q_h_buf, q_h_bytes, d_groups, /*h_inline_groups=*/nullptr, n_groups,
                            kv_refs, n_kv_refs, /*kv_refs_unique=*/false, rows, use_cow,
                            sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                            part_buf, part_floats, dim, n_head, n_kv, scale, stream,
                            force_splits, merge_v2);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* pfx_f16_buf, size_t pfx_f16_bytes,
    const void* pfx_k_nv4, const void* pfx_v_nv4, int pfx_len,
    const QsaA10SeqsGroupDesc* d_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits, bool merge_v2) {
    return launch_qdev_pfx_f16_impl(q, q_h_buf, q_h_bytes, pfx_f16_buf, pfx_f16_bytes,
                                    pfx_k_nv4, pfx_v_nv4, pfx_len,
                                    d_groups, /*h_inline_groups=*/nullptr, n_groups, kv_refs, n_kv_refs,
                                    /*kv_refs_unique=*/false, rows, sel_ids, sel_cap, sel_count,
                                    qg, out_xh, out_f32, q8_out, part_buf, part_floats,
                                    dim, n_head, n_kv, scale, stream, force_splits, merge_v2);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits, bool merge_v2) {
    return launch_qdev_impl(q, q_h_buf, q_h_bytes, /*d_groups=*/nullptr, h_groups, n_groups,
                            kv_refs, n_kv_refs, /*kv_refs_unique=*/false, rows, use_cow,
                            sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                            part_buf, part_floats, dim, n_head, n_kv, scale, stream,
                            force_splits, merge_v2);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* pfx_f16_buf, size_t pfx_f16_bytes,
    const void* pfx_k_nv4, const void* pfx_v_nv4, int pfx_len,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits, bool merge_v2) {
    return launch_qdev_pfx_f16_impl(q, q_h_buf, q_h_bytes, pfx_f16_buf, pfx_f16_bytes,
                                    pfx_k_nv4, pfx_v_nv4, pfx_len,
                                    /*d_groups=*/nullptr, h_groups, n_groups, kv_refs, n_kv_refs,
                                    /*kv_refs_unique=*/false, rows, sel_ids, sel_cap, sel_count,
                                    qg, out_xh, out_f32, q8_out, part_buf, part_floats,
                                    dim, n_head, n_kv, scale, stream, force_splits, merge_v2);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* row_flags_buf, size_t row_flags_bytes,
    const QsaA10SeqsGroupDesc* d_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits, bool merge_v2) {
    return launch_qdev_v4_impl(q, q_h_buf, q_h_bytes, row_flags_buf, row_flags_bytes,
                               d_groups, /*h_inline_groups=*/nullptr, n_groups,
                               kv_refs, n_kv_refs, /*kv_refs_unique=*/false, rows, use_cow,
                               sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                               part_buf, part_floats, dim, n_head, n_kv, scale, stream,
                               force_splits, merge_v2);
}

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* row_flags_buf, size_t row_flags_bytes,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits, bool merge_v2) {
    return launch_qdev_v4_impl(q, q_h_buf, q_h_bytes, row_flags_buf, row_flags_bytes,
                               /*d_groups=*/nullptr, h_groups, n_groups,
                               kv_refs, n_kv_refs, /*kv_refs_unique=*/false, rows, use_cow,
                               sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                               part_buf, part_floats, dim, n_head, n_kv, scale, stream,
                               force_splits, merge_v2);
}

}  // namespace metal_detail

void metal_qsa_a10_nvfp4_mpp_set_override(int v) noexcept {
    g_override_nvfp4_mpp.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_nvfp4_mpp_enabled() noexcept {
    if (!nvfp4_mpp_flag_on()) return false;
    if (!nvfp4_mpp_hw_capable()) return false;
    return metal_detail::qsa_a10_nvfp4_mpp_qdev_ready();
}

bool metal_qsa_a10_solo_nvfp4_v4_enabled() noexcept {
    return metal_detail::metal_tier_defaults_now().qsa_solo_nvfp4_v4 &&
           metal_detail::metal_mtl4_enabled() &&
           metal_detail::metal_qsa_decode_v4_enabled() &&
           metal_qsa_a10_nvfp4_mpp_enabled();
}

void metal_qsa_a10_nvfp4_pfx_f16_set_override(int v) noexcept {
    g_override_nvfp4_pfx_f16.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_nvfp4_pfx_f16_enabled() noexcept {
    if (!nvfp4_pfx_f16_flag_on()) return false;
    if (!nvfp4_mpp_flag_on()) return false;
    if (!nvfp4_mpp_hw_capable()) return false;
    return metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_ready();
}

void q4_qsa_a10_nvfp4_mpp_warm_pipelines() {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return;
    (void) metal_detail::qsa_a10_nvfp4_mpp_qdev_ready();
    if (metal_qsa_a10_nvfp4_pfx_f16_enabled()) {
        (void) metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_ready();
    }
    if (metal_detail::metal_qsa_decode_v4_enabled()) {
        (void) metal_detail::qsa_a10_nvfp4_mpp_v4_ready();
    }
}

void q4_qsa_a10_nvfp4_mpp_warm_stream(void* stream, int max_rows, int n_kv, int max_pfx_len) noexcept {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return;
    if (max_rows < 1 || max_rows > metal_detail::QsaA10SeqsDevDesc::kMaxRows || n_kv < 1) return;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
    const size_t need_qh = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(max_rows, n_kv);
    const size_t need_pfx =
        (max_pfx_len > 0 && metal_qsa_a10_nvfp4_pfx_f16_enabled())
            ? metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_bytes(max_pfx_len, n_kv)
            : 0ULL;
    const size_t need_row_flags =
        (metal_detail::metal_qsa_decode_v4_enabled() && metal_detail::qsa_a10_nvfp4_mpp_v4_ready())
            ? metal_detail::qsa_a10_nvfp4_mpp_row_flags_bytes(max_rows)
            : 0ULL;
    auto& ring = host_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    const bool had_entry = (ring.by_stream.find(stream) != ring.by_stream.end());
    auto& st = ring.by_stream[stream];
    void* q_h = ring.ensure_qh(st, need_qh, stream, /*exact_size=*/true);
    if (!q_h) {
        if (!had_entry) {
            st.free_all();
            ring.by_stream.erase(stream);
            if (ring.by_stream.empty()) ring.has_allocs.store(false, std::memory_order_release);
        }
        return;
    }
    if (need_pfx > 0ULL) {
        (void) ring.ensure_pfx_f16(st, need_pfx, stream);
    }
    if (need_row_flags > 0ULL) {
        (void) ring.ensure_row_flags(st, need_row_flags, stream);
    }
}

bool q4_qsa_a10_nvfp4_mpp_stream_ready(void* stream, int rows, int n_kv) noexcept {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return false;
    if (rows < 1 || rows > metal_detail::QsaA10SeqsDevDesc::kMaxRows || n_kv < 1) return false;
    const size_t need_qh = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    auto& ring = host_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    const auto it = ring.by_stream.find(stream);
    if (it == ring.by_stream.end()) return false;
    const auto& st = it->second;
    return st.q_h_buf != nullptr && st.q_h_cap >= need_qh;
}

void q4_qsa_a10_nvfp4_mpp_release_stream(void* stream) noexcept {
    host_ring().release_stream(stream);
}

bool q4_qsa_a10_attend_seqs_nvfp4_mpp_try(const float* q, const metal_detail::QsaA10SeqsDevDesc* h_descs,
                                          int rows, bool use_cow,
                                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                          float* part_buf, size_t part_floats,
                                          int dim, int n_head, int n_kv, float scale, void* stream,
                                          const metal_detail::QsaA10SeqsGroupDesc* d_groups_override,
                                          int n_groups_override) {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return false;
    if (!h_descs) return false;
    const bool use_override = (d_groups_override != nullptr);
    if (use_override) {
        if ((uintptr_t(d_groups_override) & 7u) != 0u) return false;
        const void* mg = map_metal_dev_ptr(d_groups_override);
        if (!mg || (uintptr_t(mg) & 7u) != 0u) return false;
        if (n_groups_override < 1 || n_groups_override > metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) {
            return false;
        }
    }
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));

    // Validate ALL pointer/dimension/alignment guards BEFORE locking host_ring() or allocating GPU memory.
    bool want_xh = false, want_q8 = false, want_f32 = false;
    if (!check_mpp_guards(q, sel_ids, sel_count, qg, out_xh, out_f32, q8_out, part_buf,
                          dim, n_head, n_kv, rows, sel_cap, want_xh, want_q8, want_f32,
                          /*require_part_buf=*/false)) {
        return false;
    }

    // Validate host descriptors before acquiring any device resources.
    bool kv_aligned16 = true;
    for (int r = 0; r < rows; ++r) {
        const auto& d = h_descs[r];
        if (d.pfx_len < 0) return false;
        if (d.pfx_len == 0) {
            if (!d.k_data || !d.v_data) return false;
            if (((uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 3u) != 0u) return false;
            if (((uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 15u) != 0u) kv_aligned16 = false;
        } else {
            if (!use_cow) return false;
            if (!d.pfx_k_data || !d.pfx_v_data) return false;
            if (((uintptr_t(d.pfx_k_data) | uintptr_t(d.pfx_v_data)) & 3u) != 0u) return false;
            if ((d.k_data == nullptr) != (d.v_data == nullptr)) return false;
            if (d.k_data && (uintptr_t(d.k_data) & 3u) != 0u) return false;
            if (d.v_data && (uintptr_t(d.v_data) & 3u) != 0u) return false;
            if (((uintptr_t(d.pfx_k_data) | uintptr_t(d.pfx_v_data) |
                  uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 15u) != 0u) {
                kv_aligned16 = false;
            }
        }
    }

    // Build paired same-sequence group table (qt in {1, 2}) and O(n_seqs) deduplicated kv_refs on stack.
    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    metal_detail::QsaA10SeqsGroupDesc h_groups[metal_detail::QsaA10SeqsGroupDesc::kMaxGroups];
    const void* uniq_kv[kMaxKvRefs];
    int actual_n_groups = 0;
    size_t n_kv_refs = 0;
    const void* last_k = nullptr;
    const void* last_v = nullptr;
    const void* last_pk = nullptr;
    const void* last_pv = nullptr;

    for (int r = 0; r < rows; ) {
        const auto& d0 = h_descs[r];
        int qt = 1;
        if (r + 1 < rows) {
            const auto& d1 = h_descs[r + 1];
            if (d1.k_data == d0.k_data && d1.v_data == d0.v_data &&
                d1.pfx_k_data == d0.pfx_k_data && d1.pfx_v_data == d0.pfx_v_data &&
                d1.pfx_len == d0.pfx_len) {
                qt = 2;
            }
        }
        auto& g = h_groups[actual_n_groups++];
        g.k_data     = d0.k_data;
        g.v_data     = d0.v_data;
        g.pfx_k_data = d0.pfx_len > 0 ? d0.pfx_k_data : nullptr;
        g.pfx_v_data = d0.pfx_len > 0 ? d0.pfx_v_data : nullptr;
        g.pfx_len    = d0.pfx_len;
        g.row0       = r;
        g.qt         = qt;
        g.pad        = 0;

        // Skip consecutive duplicate sequence / shared-prefix pointers in O(1).
        if (g.k_data && g.k_data != last_k)         { uniq_kv[n_kv_refs++] = g.k_data;     last_k  = g.k_data; }
        if (g.v_data && g.v_data != last_v)         { uniq_kv[n_kv_refs++] = g.v_data;     last_v  = g.v_data; }
        if (g.pfx_k_data && g.pfx_k_data != last_pk){ uniq_kv[n_kv_refs++] = g.pfx_k_data; last_pk = g.pfx_k_data; }
        if (g.pfx_v_data && g.pfx_v_data != last_pv){ uniq_kv[n_kv_refs++] = g.pfx_v_data; last_pv = g.pfx_v_data; }
        r += qt;
    }
    if (use_override && actual_n_groups > n_groups_override) return false;
    const int n_groups = use_override ? n_groups_override : actual_n_groups;
    const bool use_inline = !use_override && (actual_n_groups <= metal_detail::kQsaMppInlineMaxGroups);
    if (capturing && !use_inline && !use_override) return false;
    if (n_kv_refs > 1) {
        std::sort(uniq_kv, uniq_kv + n_kv_refs);
        n_kv_refs = size_t(std::unique(uniq_kv, uniq_kv + n_kv_refs) - uniq_kv);
    }

    bool override_mapped_aligned16 = true;
    if (use_override) {
        for (int i = 0; i < actual_n_groups; ++i) {
            const void* mk  = map_metal_dev_ptr(h_groups[i].k_data);
            const void* mv  = map_metal_dev_ptr(h_groups[i].v_data);
            const void* mpk = map_metal_dev_ptr(h_groups[i].pfx_k_data);
            const void* mpv = map_metal_dev_ptr(h_groups[i].pfx_v_data);
            if (((uintptr_t(mk) | uintptr_t(mv) | uintptr_t(mpk) | uintptr_t(mpv)) & 15u) != 0u) {
                override_mapped_aligned16 = false;
                break;
            }
        }
    }

    const bool pfx_f16_on = metal_qsa_a10_nvfp4_pfx_f16_enabled();
    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);

    // Check homogeneous shared-prefix <= 4K eligibility (all groups share identical pfx_k, pfx_v, pfx_len).
    // Mixed multi-room batches fail closed to V4 (on Ultra) or standard qdev_cow while keeping calibrated splits.
    bool use_pfx_f16 = false;
    const void* pfx_k0 = nullptr;
    const void* pfx_v0 = nullptr;
    int32_t pfx_len0 = 0;
    size_t need_pfx_f16 = 0;
    if (pfx_f16_on && use_cow && n_groups >= metal_detail::kQsaNvfp4PfxF16MinGroups) {
        const auto& g0 = h_groups[0];
        if (g0.pfx_len > 0 && g0.pfx_len <= metal_detail::kQsaNvfp4PfxF16MaxLen &&
            g0.pfx_k_data != nullptr && g0.pfx_v_data != nullptr &&
            ((uintptr_t(g0.pfx_k_data) | uintptr_t(g0.pfx_v_data)) & 3u) == 0u) {
            bool homogeneous = true;
            for (int i = 1; i < actual_n_groups; ++i) {
                const auto& gi = h_groups[i];
                if (gi.pfx_k_data != g0.pfx_k_data ||
                    gi.pfx_v_data != g0.pfx_v_data ||
                    gi.pfx_len != g0.pfx_len) {
                    homogeneous = false;
                    break;
                }
            }
            if (homogeneous) {
                const size_t bytes = metal_detail::qsa_a10_nvfp4_mpp_pfx_f16_bytes(g0.pfx_len, n_kv);
                if (bytes > 0ULL) {
                    use_pfx_f16 = true;
                    pfx_k0 = g0.pfx_k_data;
                    pfx_v0 = g0.pfx_v_data;
                    pfx_len0 = g0.pfx_len;
                    need_pfx_f16 = bytes;
                }
            }
        }
    }

    bool use_v4 = !use_pfx_f16 && kv_aligned16 && override_mapped_aligned16 &&
                  metal_detail::metal_qsa_decode_v4_enabled() &&
                  (capturing ? qsa_a10_nvfp4_mpp_v4_ready_if_warm()
                             : metal_detail::qsa_a10_nvfp4_mpp_v4_ready());

    int want_splits = use_v4
        ? pick_mpp_qdev_v4_splits(rows, n_groups, n_kv, sel_cap, gpu_cores)
        : pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, pfx_f16_on);
    size_t need_floats          = size_t(rows) * size_t(n_head) * size_t(want_splits) * size_t(dim + 2);
    const size_t need_qh        = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    const size_t need_row_flags = use_v4 ? metal_detail::qsa_a10_nvfp4_mpp_row_flags_bytes(rows) : 0ULL;

    const metal_detail::QsaA10SeqsGroupDesc* const d_grp_direct = use_override ? d_groups_override : nullptr;
    const metal_detail::QsaA10SeqsGroupDesc* const h_grp_inline = use_override ? nullptr : h_groups;

    auto& ring = host_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    if (capturing) {
        // Inline setBytes or caller-override UMA device-buffer capture path: never allocate GPU memory or insert a new stream entry inside capture.
        auto it = ring.by_stream.find(stream);
        if (it == ring.by_stream.end()) return false;
        auto& st = it->second;
        if (!st.q_h_buf || st.q_h_cap < need_qh) return false;
        void* pfx_f16 = nullptr;
        if (use_pfx_f16) {
            if (st.pfx_f16_buf && st.pfx_f16_bytes >= need_pfx_f16) {
                pfx_f16 = st.pfx_f16_buf;
            } else {
                use_pfx_f16 = false;
            }
        }
        void* row_flags = nullptr;
        if (use_v4) {
            if (st.row_flags_buf && st.row_flags_cap >= need_row_flags) {
                row_flags = st.row_flags_buf;
            } else {
                use_v4 = false;
                want_splits = pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, pfx_f16_on);
                need_floats = size_t(rows) * size_t(n_head) * size_t(want_splits) * size_t(dim + 2);
            }
        }
        float* use_part = part_buf;
        size_t use_part_floats = part_floats;
        if (!use_part || use_part_floats < need_floats) {
            if (st.scratch_part && st.scratch_floats >= need_floats) {
                use_part = st.scratch_part;
                use_part_floats = st.scratch_floats;
            } else {
                return false;
            }
        }
        bool launched = false;
        if (use_pfx_f16) {
            launched = launch_qdev_pfx_f16_impl(q, st.q_h_buf, st.q_h_cap, pfx_f16, st.pfx_f16_bytes,
                                                pfx_k0, pfx_v0, pfx_len0,
                                                d_grp_direct, h_grp_inline, n_groups, uniq_kv, n_kv_refs,
                                                /*kv_refs_unique=*/true, rows, sel_ids, sel_cap, sel_count,
                                                qg, out_xh, out_f32, q8_out, use_part, use_part_floats,
                                                dim, n_head, n_kv, scale, stream, want_splits, /*merge_v2=*/true);
        }
        if (!launched && use_v4) {
            launched = launch_qdev_v4_impl(q, st.q_h_buf, st.q_h_cap, row_flags, st.row_flags_cap,
                                           d_grp_direct, h_grp_inline, n_groups, uniq_kv, n_kv_refs,
                                           /*kv_refs_unique=*/true, rows, use_cow,
                                           sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                           use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                           want_splits, /*merge_v2=*/true);
        }
        if (!launched) {
            launched = launch_qdev_impl(q, st.q_h_buf, st.q_h_cap, d_grp_direct, h_grp_inline, n_groups,
                                        uniq_kv, n_kv_refs, /*kv_refs_unique=*/true, rows, use_cow,
                                        sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                        use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                        want_splits, /*merge_v2=*/true);
        }
        return launched;
    }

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

    void* q_h = ring.ensure_qh(st, need_qh, stream);
    if (!q_h) {
        cleanup_new_entry();
        return false;
    }
    void* pfx_f16 = nullptr;
    if (use_pfx_f16) {
        pfx_f16 = ring.ensure_pfx_f16(st, need_pfx_f16, stream);
        if (!pfx_f16) {
            use_pfx_f16 = false;  // fail closed to standard qdev_cow without failing the attend call
        }
    }
    void* row_flags = nullptr;
    if (use_v4) {
        row_flags = ring.ensure_row_flags(st, need_row_flags, stream);
        if (!row_flags) {
            use_v4 = false;  // fail closed to baseline V3 without failing the attend call
            want_splits = pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores, pfx_f16_on);
            need_floats = size_t(rows) * size_t(n_head) * size_t(want_splits) * size_t(dim + 2);
        }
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

    if (use_inline || use_override) {
        // Inline setBytes path (n_groups <= 64) or caller-owned UMA override buffer: zero descriptor ring, zero events.
        bool launched = false;
        if (use_pfx_f16) {
            launched = launch_qdev_pfx_f16_impl(q, q_h, st.q_h_cap, pfx_f16, st.pfx_f16_bytes,
                                                pfx_k0, pfx_v0, pfx_len0,
                                                d_grp_direct, h_grp_inline, n_groups, uniq_kv, n_kv_refs,
                                                /*kv_refs_unique=*/true, rows, sel_ids, sel_cap, sel_count,
                                                qg, out_xh, out_f32, q8_out, use_part, use_part_floats,
                                                dim, n_head, n_kv, scale, stream, want_splits, /*merge_v2=*/true);
        }
        if (!launched && use_v4) {
            launched = launch_qdev_v4_impl(q, q_h, st.q_h_cap, row_flags, st.row_flags_cap,
                                           d_grp_direct, h_grp_inline, n_groups, uniq_kv, n_kv_refs,
                                           /*kv_refs_unique=*/true, rows, use_cow,
                                           sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                           use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                           want_splits, /*merge_v2=*/true);
        }
        if (!launched) {
            launched = launch_qdev_impl(q, q_h, st.q_h_cap, d_grp_direct, h_grp_inline, n_groups,
                                        uniq_kv, n_kv_refs, /*kv_refs_unique=*/true, rows, use_cow,
                                        sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                        use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                        want_splits, /*merge_v2=*/true);
        }
        if (!launched) {
            cleanup_new_entry();
            return false;
        }
        return true;
    }

    const uint32_t slot = st.next & (Nvfp4MppHostRing::kSlots - 1u);

    // Ensure ALL ring/staging allocations succeed before touching the descriptor slot.
    if (!ring.ensure_groups_buf(st) || !ring.ensure_slot_event(st, slot)) {
        cleanup_new_entry();
        return false;
    }

    auto* host_base = static_cast<uint8_t*>(gpu::host_view(st.groups_buf));
    if (!host_base) {
        cleanup_new_entry();
        return false;
    }

    // Fence slot reuse against prior GPU work on this slot (no-op when already completed;
    // flushes & waits when >64 unsynchronized async calls wrap the ring).
    if (st.slot_used[slot] && st.slot_ev[slot]) {
        (void) gpu::event_synchronize(st.slot_ev[slot]);
    }

    const size_t byte_off = size_t(slot) * Nvfp4MppHostRing::kSlotBytes;
    const auto* d_groups = reinterpret_cast<const metal_detail::QsaA10SeqsGroupDesc*>(
        static_cast<const uint8_t*>(st.groups_buf) + byte_off);
    auto* dst = reinterpret_cast<metal_detail::QsaA10SeqsGroupDesc*>(host_base + byte_off);
    bool mapped_aligned16 = true;
    for (int i = 0; i < n_groups; ++i) {
        dst[i] = h_groups[i];
        dst[i].k_data     = map_metal_dev_ptr(h_groups[i].k_data);
        dst[i].v_data     = map_metal_dev_ptr(h_groups[i].v_data);
        dst[i].pfx_k_data = map_metal_dev_ptr(h_groups[i].pfx_k_data);
        dst[i].pfx_v_data = map_metal_dev_ptr(h_groups[i].pfx_v_data);
        if (((uintptr_t(dst[i].k_data) | uintptr_t(dst[i].v_data) |
              uintptr_t(dst[i].pfx_k_data) | uintptr_t(dst[i].pfx_v_data)) & 15u) != 0u) {
            mapped_aligned16 = false;
        }
    }

    bool launched = false;
    if (use_pfx_f16) {
        launched = launch_qdev_pfx_f16_impl(q, q_h, st.q_h_cap, pfx_f16, st.pfx_f16_bytes,
                                            pfx_k0, pfx_v0, pfx_len0,
                                            d_groups, /*h_inline_groups=*/nullptr, n_groups, uniq_kv, n_kv_refs,
                                            /*kv_refs_unique=*/true, rows, sel_ids, sel_cap, sel_count,
                                            qg, out_xh, out_f32, q8_out, use_part, use_part_floats,
                                            dim, n_head, n_kv, scale, stream, want_splits, /*merge_v2=*/true);
    }
    if (!launched && use_v4 && mapped_aligned16) {
        launched = launch_qdev_v4_impl(q, q_h, st.q_h_cap, row_flags, st.row_flags_cap,
                                       d_groups, /*h_inline_groups=*/nullptr, n_groups, uniq_kv, n_kv_refs,
                                       /*kv_refs_unique=*/true, rows, use_cow,
                                       sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                       use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                       want_splits, /*merge_v2=*/true);
    }
    if (!launched) {
        launched = launch_qdev_impl(q, q_h, st.q_h_cap, d_groups, /*h_inline_groups=*/nullptr, n_groups,
                                    uniq_kv, n_kv_refs, /*kv_refs_unique=*/true, rows, use_cow,
                                    sel_ids, sel_cap, sel_count, qg, out_xh, out_f32, q8_out,
                                    use_part, use_part_floats, dim, n_head, n_kv, scale, stream,
                                    want_splits, /*merge_v2=*/true);
    }
    if (!launched) {
        cleanup_new_entry();
        return false;
    }
    (void) gpu::event_record(st.slot_ev[slot], static_cast<gpu::Stream>(stream));
    st.slot_used[slot] = true;
    ++st.next;
    return true;
}

}  // namespace strata::poly
