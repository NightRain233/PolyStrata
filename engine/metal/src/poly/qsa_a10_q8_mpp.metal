// metal/src/poly/qsa_a10_q8_mpp.metal - Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence Q8_0 QSA decode attention (device-half Q, TM=16, NK=32, SG=8).
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY / NaN-free guards.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float kQsaLog2E    = 1.4426950408889634f;
constant float kQsaLn2      = 0.6931471805599453f;
constant float kQsaHalfMax  = 65504.0f;
constant half  kQsaHalfMaxH = 65504.0h;

// Dequantize 4 int8 Q8_0 codes with shared FP16 block scale, clamped to finite FP16 range.
inline half4 qsa_q8_unpack4_half(uint w, half sc) {
    return clamp(half4(as_type<char4>(w)) * sc, half4(-kQsaHalfMaxH), half4(kQsaHalfMaxH));
}

struct QsaQ8PackQArgs {
    device const void* q_in;
    device void*       q_out;
    int                rows;
    int                rows_pad;
    int                n_head;
    int                n_kv;
};
static_assert(sizeof(QsaQ8PackQArgs) == 32, "QsaQ8PackQArgs size mismatch");

struct QsaA10Q8SeqsGroupDesc {
    device const void* k_data;
    device const void* k_scales;
    device const void* v_data;
    device const void* v_scales;
    device const void* pfx_k_data;
    device const void* pfx_k_scales;
    device const void* pfx_v_data;
    device const void* pfx_v_scales;
    int                pfx_len;
    int                row0;
    int                qt;
    int                pad;
};
static_assert(sizeof(QsaA10Q8SeqsGroupDesc) == 80, "QsaA10Q8SeqsGroupDesc size mismatch");

struct QsaA10Q8SeqsQdevArgs {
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
static_assert(sizeof(QsaA10Q8SeqsQdevArgs) == 104, "QsaA10Q8SeqsQdevArgs size mismatch");

// Packs float Q[rows, n_head, 256] -> device half Q_h[n_kv, rows_pad, 8, 256] (clamped to FP16).
// Zero-pads rows [rows, rows_pad) and heads [G, 8) so TM=16 device tensor loads are always in-bounds and finite.
// Grid: {rows_pad, n_kv, 1}, Threads: 256 (8 warps = 8 heads, 32 lanes * 8 dims = 256).
kernel void q4_qsa_a10_pack_q_q8_mpp(constant QsaQ8PackQArgs& a [[buffer(0)]],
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

inline int qsa_q8_qdev_lower_bound(device const int* arr, int n, int target) {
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
inline int qsa_q8_qdev_merge2_warp0(device const int* ids0, thread int& p0, int e0,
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

inline int qsa_q8_qdev_next_tile_warp0(device const int* ids0, thread int& p0, int e0,
                                       device const int* ids1, thread int& p1, int e1,
                                       uint lane, bool sorted_ok,
                                       threadgroup int* dst_c, threadgroup uchar* dst_m) {
    if (sorted_ok) {
        return qsa_q8_qdev_merge2_warp0(ids0, p0, e0, ids1, p1, e1, lane, dst_c, dst_m);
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
}

template <bool HAS_COW, int SG, int kTokPerWarp>
inline void qsa_q8_qdev_load_kv(device const uchar* c_sfx, device const half* s_sfx,
                                device const uchar* c_pfx, device const half* s_pfx,
                                int pfx_len, ulong cs, ulong ss,
                                ulong kv_head_off, ulong kvs_head_off,
                                uint d0, uint sb, uint warp,
                                threadgroup const int* cells, int ns,
                                thread uint2 (&kw)[kTokPerWarp], thread half (&ksc)[kTokPerWarp]) {
#pragma clang loop unroll(full)
    for (int it = 0; it < kTokPerWarp; ++it) {
        const int tok = it * SG + int(warp);
        const int cid = (tok < ns) ? cells[tok] : -1;
        if (cid >= 0) {
            const bool  in_pfx = HAS_COW && (pfx_len > 0 && cid < pfx_len);
            const ulong row    = ulong(in_pfx ? cid : (cid - pfx_len));
            device const uchar* c_seg = in_pfx ? c_pfx : c_sfx;
            device const half*  s_seg = in_pfx ? s_pfx : s_sfx;
            if (c_seg != nullptr && s_seg != nullptr) {
                kw[it]  = *reinterpret_cast<device const uint2*>(c_seg + row * cs + kv_head_off + ulong(d0));
                ksc[it] = s_seg[row * ss + kvs_head_off + ulong(sb)];
            } else {
                kw[it]  = uint2(0u);
                ksc[it] = half(0.0h);
            }
        } else {
            kw[it]  = uint2(0u);
            ksc[it] = half(0.0h);
        }
    }
}

template <bool HAS_COW>
kernel void q4_qsa_a10_attend_seqs_mpp_q8_qdev_kernel(constant QsaA10Q8SeqsQdevArgs& a [[buffer(0)]],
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

    device const QsaA10Q8SeqsGroupDesc* groups = static_cast<device const QsaA10Q8SeqsGroupDesc*>(a.groups);
    const QsaA10Q8SeqsGroupDesc gd = groups[gi];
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
                my_p = (lo_val == 0) ? 0 : qsa_q8_qdev_lower_bound(ids0, n0, lo_val);
                my_e = (hi_val == INT_MAX) ? n0 : qsa_q8_qdev_lower_bound(ids0, n0, hi_val);
            } else if (lane == 1u) {
                my_p = (lo_val == 0) ? 0 : qsa_q8_qdev_lower_bound(ids1, n1, lo_val);
                my_e = (hi_val == INT_MAX) ? n1 : qsa_q8_qdev_lower_bound(ids1, n1, hi_val);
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
        const int n_first = qsa_q8_qdev_next_tile_warp0(ids0, p0, e0, ids1, p1, e1,
                                                        lane, sorted_ok, s_cells[0], s_qmask[0]);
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
    device const half*  ks     = static_cast<device const half*>(gd.k_scales);
    device const uchar* vc     = static_cast<device const uchar*>(gd.v_data);
    device const half*  vs     = static_cast<device const half*>(gd.v_scales);
    device const uchar* pfx_kc = HAS_COW ? static_cast<device const uchar*>(gd.pfx_k_data) : kc;
    device const half*  pfx_ks = HAS_COW ? static_cast<device const half*>(gd.pfx_k_scales) : ks;
    device const uchar* pfx_vc = HAS_COW ? static_cast<device const uchar*>(gd.pfx_v_data) : vc;
    device const half*  pfx_vs = HAS_COW ? static_cast<device const half*>(gd.pfx_v_scales) : vs;
    const int   pfx_len        = HAS_COW ? max(gd.pfx_len, 0) : 0;
    const ulong k_cs           = a.k_cs;
    const ulong v_cs           = a.v_cs;
    const ulong k_ss           = k_cs >> 5;
    const ulong v_ss           = v_cs >> 5;
    const ulong kv_head_off    = ulong(kvh) * 256ul;
    const ulong kvs_head_off   = ulong(kvh) * 8ul;
    const uint  d0             = lane * 8u;
    const uint  sb             = lane >> 2u;
    const float scale_log2     = a.scale * kQsaLog2E;

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    uint2 k_w[kTokPerWarp];
    half  k_sc[kTokPerWarp];
    qsa_q8_qdev_load_kv<HAS_COW, SG, kTokPerWarp>(
        kc, ks, pfx_kc, pfx_ks, pfx_len, k_cs, k_ss, kv_head_off, kvs_head_off, d0, sb, warp,
        s_cells[0], n_sub, k_w, k_sc);

    while (n_sub > 0) {
        // 1. Unpack Q8_0 K into TGSM sKV[32, 256] FP16.
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            if (tok < n_sub && s_cells[cur][tok] >= 0) {
                const half4 h0 = qsa_q8_unpack4_half(k_w[it].x, k_sc[it]);
                const half4 h1 = qsa_q8_unpack4_half(k_w[it].y, k_sc[it]);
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

        uint2 v_w[kTokPerWarp];
        half  v_sc[kTokPerWarp];
        qsa_q8_qdev_load_kv<HAS_COW, SG, kTokPerWarp>(
            vc, vs, pfx_vc, pfx_vs, pfx_len, v_cs, v_ss, kv_head_off, kvs_head_off, d0, sb, warp,
            s_cells[cur], n_sub, v_w, v_sc);

        const int nxt = cur ^ 1;
        if (warp == 0u) {
            const int nn = qsa_q8_qdev_next_tile_warp0(ids0, p0, e0, ids1, p1, e1,
                                                       lane, sorted_ok, s_cells[nxt], s_qmask[nxt]);
            if (lane == 0u) s_n_sub[nxt] = nn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Unpack V into sKV + parallel 8-warp FP32 online softmax (warp = head, lane = tok).
#pragma clang loop unroll(full)
        for (int it = 0; it < kTokPerWarp; ++it) {
            const int tok = it * SG + int(warp);
            if (tok < n_sub && s_cells[cur][tok] >= 0) {
                const half4 h0 = qsa_q8_unpack4_half(v_w[it].x, v_sc[it]);
                const half4 h1 = qsa_q8_unpack4_half(v_w[it].y, v_sc[it]);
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
            qsa_q8_qdev_load_kv<HAS_COW, SG, kTokPerWarp>(
                kc, ks, pfx_kc, pfx_ks, pfx_len, k_cs, k_ss, kv_head_off, kvs_head_off, d0, sb, warp,
                s_cells[cur], n_sub, k_w, k_sc);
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

template [[host_name("q4_qsa_a10_attend_seqs_mpp_q8_qdev")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_q8_qdev_kernel<false>)
    q4_qsa_a10_attend_seqs_mpp_q8_qdev_kernel<false>;
template [[host_name("q4_qsa_a10_attend_seqs_mpp_q8_qdev_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_mpp_q8_qdev_kernel<true>)
    q4_qsa_a10_attend_seqs_mpp_q8_qdev_kernel<true>;
