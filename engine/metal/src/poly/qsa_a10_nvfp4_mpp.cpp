// metal/src/poly/qsa_a10_nvfp4_mpp.cpp - Opt-in Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence NVFP4-G16 QSA decode attention (R <= 256 via device-side descriptors).
#include "qsa_a10_nvfp4_mpp.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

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

constexpr const char* kQdevKernels[] = {
    "q4_qsa_a10_pack_q_nvfp4_mpp",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev",
    "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow",
};

constexpr const char* kBaseMergeKernels[] = {
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
};

std::atomic<int> g_override_nvfp4_mpp{-1};

bool nvfp4_mpp_flag_on() noexcept {
    const int ov = g_override_nvfp4_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_A10_NVFP4_MPP");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().qsa_a10_nvfp4_mpp;
}

bool nvfp4_mpp_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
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

template <bool HAS_COW>
kernel void q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel(constant QsaA10SeqsQdevArgs& a [[buffer(0)]],
                                                         uint3 group [[threadgroup_position_in_grid]],
                                                         ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM          = 16;
    constexpr int NK          = 32;
    constexpr int SG          = 8;
    constexpr int kTokPerWarp = NK / SG;  // 4

    const int gi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    if (gi >= a.n_groups) return;

    device const QsaA10SeqsGroupDesc* groups = static_cast<device const QsaA10SeqsGroupDesc*>(a.groups);
    const QsaA10SeqsGroupDesc gd = groups[gi];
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
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<false>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true>)
    q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_kernel<true>;
)MSL";

const std::string& mpp_qdev_source() {
    static const std::string src(kNvfp4MppQdevMsl);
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
// + lazy Q_h staging buffer + fallback part_buf.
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
};

Nvfp4MppHostRing& host_ring() {
    static Nvfp4MppHostRing ring;
    return ring;
}

// Target >= 8 TGs/core (8 warps/TG = 64 warps/core) to saturate Apple10 while keeping n_splits small
// so caller's existing score_ workspace (8.31 MiB) fits without allocating extra part_buf VRAM.
int pick_mpp_qdev_splits(int n_groups, int n_kv, int sel_cap, int gpu_cores) noexcept {
    const int base_tgs   = std::max(1, n_groups * n_kv);
    const int target_tgs = std::max(64, gpu_cores * 8);
    const int want       = (target_tgs + base_tgs - 1) / base_tgs;
    const int max_by_sel = std::max(1, (sel_cap + 63) / 64);
    const int hi         = std::min(16, max_by_sel);
    const int lo         = std::min(2, hi);
    return std::clamp(want, lo, hi);
}

bool launch_qdev_impl(const float* q, void* q_h_buf, size_t q_h_bytes,
                      const metal_detail::QsaA10SeqsGroupDesc* d_groups, int n_groups,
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
        n_groups < 1 || n_groups > metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) {
        return false;
    }
    if (n_kv_refs > 0 && !kv_refs) return false;
    const size_t need_qh = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);
    if (!q_h_buf || (uintptr_t(q_h_buf) & 15u) != 0u || q_h_bytes < need_qh) return false;
    if (!metal_detail::qsa_a10_nvfp4_mpp_qdev_ready()) return false;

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

    const size_t grp_b = sizeof(metal_detail::QsaA10SeqsGroupDesc) * size_t(n_groups);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t acc_b = 4ULL * acc_floats;
    const size_t ml_b  = 4ULL * ml_floats;

    // Validate & deduplicate kv_refs BEFORE encoding any dispatch (fail closed without silent truncation).
    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    constexpr size_t kFixedRefs = 7u;
    const void*        refs[kFixedRefs + kMaxKvRefs];
    gpu::metal::Access modes[kFixedRefs + kMaxKvRefs];
    size_t             sizes[kFixedRefs + kMaxKvRefs];

    refs[0] = q_h_buf;   modes[0] = gpu::metal::Access::R; sizes[0] = qh_b;
    refs[1] = d_groups;  modes[1] = gpu::metal::Access::R; sizes[1] = grp_b;
    refs[2] = sel_ids;   modes[2] = gpu::metal::Access::R; sizes[2] = ids_b;
    refs[3] = sel_count; modes[3] = gpu::metal::Access::R; sizes[3] = cnt_b;
    refs[4] = part_acc;  modes[4] = gpu::metal::Access::W; sizes[4] = acc_b;
    refs[5] = part_m;    modes[5] = gpu::metal::Access::W; sizes[5] = ml_b;
    refs[6] = part_l;    modes[6] = gpu::metal::Access::W; sizes[6] = ml_b;
    size_t n_refs = kFixedRefs;

    if (n_kv_refs > 0) {
        size_t n_kv_out = 0;
        if (kv_refs_unique) {
            if (n_kv_refs > kMaxKvRefs) return false;
            for (size_t i = 0; i < n_kv_refs; ++i) {
                if (kv_refs[i]) refs[kFixedRefs + n_kv_out++] = kv_refs[i];
            }
        } else if (n_kv_refs <= kMaxKvRefs) {
            for (size_t i = 0; i < n_kv_refs; ++i) {
                if (kv_refs[i]) refs[kFixedRefs + n_kv_out++] = kv_refs[i];
            }
            if (n_kv_out > 1) {
                std::sort(refs + kFixedRefs, refs + kFixedRefs + n_kv_out);
                n_kv_out = size_t(std::unique(refs + kFixedRefs, refs + kFixedRefs + n_kv_out) - (refs + kFixedRefs));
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
            for (size_t i = 0; i < n_kv_out; ++i) {
                refs[kFixedRefs + i] = tmp[i];
            }
        }
        for (size_t i = 0; i < n_kv_out; ++i) {
            modes[kFixedRefs + i] = gpu::metal::Access::R;
            sizes[kFixedRefs + i] = 0ULL;
        }
        n_refs += n_kv_out;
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

    // 2. Paired device-half-Q TM=16 NK=32 SG=8 MPP split-K attention.
    QsaA10SeqsQdevArgs a{};
    a.q_h       = q_h_buf;
    a.groups    = d_groups;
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

    const char* ksplit = use_cow
        ? "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow"
        : "q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev";

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(rows) * uint64_t(sel_cap) * uint64_t(n_kv) * 144ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention,
                                    qh_b + grp_b + ids_b + cnt_b + acc_b + 2ULL * ml_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * 256ULL);
    }

    metal_detail::dispatch(kLibQdev, mpp_qdev_source(), ksplit, a, stream,
                           {uint32_t(n_groups), uint32_t(n_kv), uint32_t(n_splits)}, 256u,
                           {refs, n_refs, true, nullptr, modes, sizes}, 0u, /*fast_math=*/false);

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

bool qsa_a10_nvfp4_mpp_qdev_ready() noexcept {
    if (!hw_topo().is_apple10 || mm_backend() != MmBackend::Metal4Mpp) return false;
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

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(const float* q, void* q_h_buf, size_t q_h_bytes,
                                                const QsaA10SeqsGroupDesc* d_groups, int n_groups,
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

}  // namespace metal_detail

void metal_qsa_a10_nvfp4_mpp_set_override(int v) noexcept {
    g_override_nvfp4_mpp.store(v, std::memory_order_relaxed);
}

bool metal_qsa_a10_nvfp4_mpp_enabled() noexcept {
    if (!nvfp4_mpp_flag_on()) return false;
    if (!nvfp4_mpp_hw_capable()) return false;
    return metal_detail::qsa_a10_nvfp4_mpp_qdev_ready();
}

void q4_qsa_a10_nvfp4_mpp_warm_pipelines() {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return;
    (void) metal_detail::qsa_a10_nvfp4_mpp_qdev_ready();
}

void q4_qsa_a10_nvfp4_mpp_release_stream(void* stream) noexcept {
    host_ring().release_stream(stream);
}

bool q4_qsa_a10_attend_seqs_nvfp4_mpp_try(const float* q, const metal_detail::QsaA10SeqsDevDesc* h_descs,
                                          int rows, bool use_cow,
                                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                          float* part_buf, size_t part_floats,
                                          int dim, int n_head, int n_kv, float scale, void* stream) {
    if (!metal_qsa_a10_nvfp4_mpp_enabled()) return false;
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
            if (!d.k_data || !d.v_data) return false;
            if (((uintptr_t(d.k_data) | uintptr_t(d.v_data)) & 3u) != 0u) return false;
        } else {
            if (!use_cow) return false;
            if (!d.pfx_k_data || !d.pfx_v_data) return false;
            if (((uintptr_t(d.pfx_k_data) | uintptr_t(d.pfx_v_data)) & 3u) != 0u) return false;
            if ((d.k_data == nullptr) != (d.v_data == nullptr)) return false;
            if (d.k_data && (uintptr_t(d.k_data) & 3u) != 0u) return false;
            if (d.v_data && (uintptr_t(d.v_data) & 3u) != 0u) return false;
        }
    }

    // Build paired same-sequence group table (qt in {1, 2}) and O(n_seqs) deduplicated kv_refs on stack.
    constexpr size_t kMaxKvRefs = size_t(metal_detail::QsaA10SeqsGroupDesc::kMaxGroups) * 4u;
    metal_detail::QsaA10SeqsGroupDesc h_groups[metal_detail::QsaA10SeqsGroupDesc::kMaxGroups];
    const void* uniq_kv[kMaxKvRefs];
    int n_groups = 0;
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
        auto& g = h_groups[n_groups++];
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
    if (n_kv_refs > 1) {
        std::sort(uniq_kv, uniq_kv + n_kv_refs);
        n_kv_refs = size_t(std::unique(uniq_kv, uniq_kv + n_kv_refs) - uniq_kv);
    }

    const int gpu_cores = std::max(1, metal_detail::hw_topo().gpu_cores);
    const int want_splits = pick_mpp_qdev_splits(n_groups, n_kv, sel_cap, gpu_cores);
    const size_t need_floats = size_t(rows) * size_t(n_head) * size_t(want_splits) * size_t(dim + 2);
    const size_t need_qh     = metal_detail::qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv);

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

    const uint32_t slot = st.next & (Nvfp4MppHostRing::kSlots - 1u);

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
        (void) gpu::event_synchronize(st.slot_ev[slot]);
    }

    const size_t byte_off = size_t(slot) * Nvfp4MppHostRing::kSlotBytes;
    const auto* d_groups = reinterpret_cast<const metal_detail::QsaA10SeqsGroupDesc*>(
        static_cast<const uint8_t*>(st.groups_buf) + byte_off);
    auto* dst = reinterpret_cast<metal_detail::QsaA10SeqsGroupDesc*>(host_base + byte_off);
    for (int i = 0; i < n_groups; ++i) dst[i] = h_groups[i];

    const bool launched = launch_qdev_impl(q, q_h, st.q_h_cap, d_groups, n_groups, uniq_kv, n_kv_refs,
                                           /*kv_refs_unique=*/true, rows, use_cow, sel_ids, sel_cap, sel_count,
                                           qg, out_xh, out_f32, q8_out, use_part, use_part_floats,
                                           dim, n_head, n_kv, scale, stream, want_splits, /*merge_v2=*/true);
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
