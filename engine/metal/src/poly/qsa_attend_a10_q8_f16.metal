// metal/src/poly/qsa_attend_a10_q8_f16.metal - Apple10 Ultra (>=96 GiB) Metal 4 MPP V4
// Warp-Specialized Zero-sS Reg-Softmax Q8_0 (non-CoW & 2-seg CoW) & F16 QSA Prefill Attention.
// kQT=2, kM=16, SG=8 (256 th), kNK=32, STRIDE_H=264, P_STRIDE=40, TGSM = 18,904 B (<= 19 KiB),
// cO = 16 FP32 regs/th (zero register spill), compiled with fast_math = false (MTLMathModeSafe).
// Exact same Q4Args (272 B) ABI as qsa_mpp.metal::q4_qsa_attend_batch_v3_mpp_{q8_8[_cow]_nopfx,f16_8}.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Q4Args {
    device void* p[15];
    device const void* pfx_p[4];
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pfx_len;
    int pfx_blocks;
    int pad;
};
static_assert(sizeof(Q4Args) == 272, "Q4Args size mismatch");

constant float kQsaV4Q8F16Log2E = 1.4426950408889634f;

template <int KV_FMT>
struct QsaV4KvGrp32;

template <>
struct QsaV4KvGrp32<1> {
    uint4 c0;
    uint4 c1;
    half sc;
};

template <>
struct QsaV4KvGrp32<0> {
    uint4 h0;
    uint4 h1;
    uint4 h2;
    uint4 h3;
};

template <int KV_FMT, bool HAS_COW>
inline void qsa_v4_load_g32(device const half* f16_ptr, ulong f16_rs,
                            device const char* q8_codes, device const half* q8_scales,
                            device const char* pfx_q8_codes, device const half* pfx_q8_scales,
                            int pfx_len, ulong cs, ulong ss,
                            int cell, int kvh, int g32, thread QsaV4KvGrp32<KV_FMT>& d) {
    if (cell < 0) {
        if constexpr (KV_FMT == 1) {
            d.c0 = uint4(0u);
            d.c1 = uint4(0u);
            d.sc = half(0.0h);
        } else {
            d.h0 = uint4(0u);
            d.h1 = uint4(0u);
            d.h2 = uint4(0u);
            d.h3 = uint4(0u);
        }
        return;
    }
    const ulong col_off = ulong(kvh * 256 + g32 * 32);
    if constexpr (KV_FMT == 1) {
        const ulong sc_off = ulong(kvh * 8 + g32);
        if constexpr (HAS_COW) {
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const ulong row = ulong(max(0, in_pfx ? cell : (cell - pfx_len)));
            device const char* kc = in_pfx ? pfx_q8_codes : q8_codes;
            device const half* ks = in_pfx ? pfx_q8_scales : q8_scales;
            device const uint4* cp = reinterpret_cast<device const uint4*>(kc + row * cs + col_off);
            d.c0 = cp[0];
            d.c1 = cp[1];
            d.sc = ks[row * ss + sc_off];
        } else {
            const ulong row = ulong(cell);
            device const uint4* cp = reinterpret_cast<device const uint4*>(q8_codes + row * cs + col_off);
            d.c0 = cp[0];
            d.c1 = cp[1];
            d.sc = q8_scales[row * ss + sc_off];
        }
    } else {
        device const uint4* hp = reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
        d.h0 = hp[0];
        d.h1 = hp[1];
        d.h2 = hp[2];
        d.h3 = hp[3];
    }
}

inline void qsa_v4_store_g32(QsaV4KvGrp32<1> s, threadgroup half* dst) {
    const half sc = s.sc;
    const half4 h0 = half4(as_type<char4>(s.c0.x)) * sc;
    const half4 h1 = half4(as_type<char4>(s.c0.y)) * sc;
    const half4 h2 = half4(as_type<char4>(s.c0.z)) * sc;
    const half4 h3 = half4(as_type<char4>(s.c0.w)) * sc;
    const half4 h4 = half4(as_type<char4>(s.c1.x)) * sc;
    const half4 h5 = half4(as_type<char4>(s.c1.y)) * sc;
    const half4 h6 = half4(as_type<char4>(s.c1.z)) * sc;
    const half4 h7 = half4(as_type<char4>(s.c1.w)) * sc;
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
    d4[0] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    d4[1] = uint4(as_type<uint2>(h2), as_type<uint2>(h3));
    d4[2] = uint4(as_type<uint2>(h4), as_type<uint2>(h5));
    d4[3] = uint4(as_type<uint2>(h6), as_type<uint2>(h7));
}

inline void qsa_v4_store_g32(QsaV4KvGrp32<0> s, threadgroup half* dst) {
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
    d4[0] = s.h0;
    d4[1] = s.h1;
    d4[2] = s.h2;
    d4[3] = s.h3;
}

// Fast 2-way idx_block=4 bitonic parallel merge (8 blocks = 32 tokens/tile) for 4-aligned contiguous blocks.
// Emits full 32-token tiles strictly below blk4_lim (or all remaining blocks when blk4_lim == INT_MAX),
// handing off any final partial-tail boundary cleanly to exact token-level merge_tile_pmerge.
inline int qsa_v4_try_merge_blk4_2way(device const int* ids0, int e0, thread int& pb0,
                                      device const int* ids1, int e1, thread int& pb1,
                                      int blk4_lim, uint lane,
                                      threadgroup int* dst_cells, threadgroup uchar* dst_qmask,
                                      thread bool& handoff_to_pmerge) {
    constexpr int N_BLK = 8;
    const int nb0 = e0 >> 2, nb1 = e1 >> 2;
    if (pb0 >= nb0 && pb1 >= nb1) {
        handoff_to_pmerge = (blk4_lim != INT_MAX);
        return 0;
    }
    int key = INT_MAX;
    uint m = 0u;
    if (int(lane) < N_BLK) {
        const int b = pb0 + int(lane);
        if (b < nb0) {
            const int k = ids0[b << 2];
            if (k < blk4_lim) { key = k; m = 1u; }
        }
    } else if (int(lane) < 2 * N_BLK) {
        const int b = pb1 + (2 * N_BLK - 1 - int(lane));
        if (b < nb1) {
            const int k = ids1[b << 2];
            if (k < blk4_lim) { key = k; m = 2u; }
        }
    }
    const int orig_key = key;
#pragma clang loop unroll(full)
    for (uint s = uint(N_BLK); s >= 1u; s >>= 1u) {
        const int ok = simd_shuffle_xor(key, ushort(s));
        const uint om = simd_shuffle_xor(m, ushort(s));
        if (((lane & s) == 0u) ? (ok < key) : (ok > key)) { key = ok; m = om; }
    }
    const int prev_k = simd_shuffle_up(key, 1u);
    const int next_k = simd_shuffle_down(key, 1u);
    const uint next_m = simd_shuffle_down(m, 1u);
    if (lane + 1u < uint(2 * N_BLK) && next_k == key) m |= next_m;
    const bool is_head = (lane < uint(2 * N_BLK)) && (key != INT_MAX) && (lane == 0u || key != prev_k);
    const uint head_mask = uint(simd_vote::vote_t(simd_ballot(is_head)));
    const int n_blks = min(N_BLK, int(popcount(head_mask)));
    if (n_blks == 0 || (n_blks < N_BLK && blk4_lim != INT_MAX)) {
        handoff_to_pmerge = (blk4_lim != INT_MAX);
        return 0;
    }
    const int out_blk = int(popcount(head_mask & ((1u << lane) - 1u)));
    const bool emit = is_head && (out_blk < N_BLK);
    const int last_key = simd_max(emit ? key : -1);
    const uint consumed = uint(simd_vote::vote_t(simd_ballot(orig_key <= last_key)));
    const uint q0_mask = (1u << uint(N_BLK)) - 1u;
    pb0 += int(popcount(consumed & q0_mask));
    pb1 += int(popcount((consumed >> uint(N_BLK)) & q0_mask));
    if (emit) {
        const int base = out_blk << 2;
        *reinterpret_cast<threadgroup int4*>(dst_cells + base) = int4(key, key + 1, key + 2, key + 3);
        *reinterpret_cast<threadgroup uchar4*>(dst_qmask + base) = uchar4(uchar(m));
    }
    const int n_sub = n_blks << 2;
    const int first_cell = simd_shuffle(key, 0u);
    if (int(lane) >= n_sub) {
        dst_cells[lane] = first_cell;
        dst_qmask[lane] = uchar(0u);
    }
    return n_sub;
}

// Cold-path tile producer (marked noinline to keep hot blk4 loop register footprint minimal):
//   - use_sorted == true: exact token-level 2-way merge (supports arbitrary sorted IDs & merge_keys),
//   - use_sorted == false: exact sequential scan matching qsa_mpp.metal::next_tile_v3_warp0<false>.
static __attribute__((noinline)) int qsa_v4_next_tile_slow(bool use_sorted, device const int* merge_keys,
                                 device const int* sel_ids, int sel_cap, int qi0, int qt_here,
                                 threadgroup const int* s_n_ids,
                                 device const int* ids0, int e0,
                                 device const int* ids1, int e1,
                                 thread int& st0, thread int& st1, uint lane,
                                 threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    if (use_sorted) {
        const bool has_mk = (merge_keys != nullptr);
        device const int* keys0 = has_mk ? (merge_keys + ulong(qi0) * ulong(sel_cap)) : ids0;
        device const int* keys1 = has_mk
            ? ((qt_here > 1) ? (merge_keys + ulong(qi0 + 1) * ulong(sel_cap)) : nullptr)
            : ids1;
        const int i0 = st0 + int(lane);
        const int i1 = st1 + int(lane);
        const int x = (i0 < e0) ? keys0[i0] : INT_MAX;
        const int y = (i1 < e1) ? keys1[i1] : INT_MAX;
        const int x0 = simd_shuffle(x, 0u);
        const int y0 = simd_shuffle(y, 0u);
        if (x0 == INT_MAX && y0 == INT_MAX) return 0;

        uint pb = 0u;
        if (simd_shuffle(y, ushort(pb | 16u)) < x) pb |= 16u;
        if (simd_shuffle(y, ushort(pb |  8u)) < x) pb |=  8u;
        if (simd_shuffle(y, ushort(pb |  4u)) < x) pb |=  4u;
        if (simd_shuffle(y, ushort(pb |  2u)) < x) pb |=  2u;
        if (simd_shuffle(y, ushort(pb |  1u)) < x) pb |=  1u;
        const int rb = (pb > 0u || y0 < x) ? int(pb + 1u) : 0;
        const int y_at_rb = simd_shuffle(y, ushort(rb & 31));
        const bool dup_b = (x != INT_MAX) && (rb < 32) && (y_at_rb == x);

        uint pa = 0u;
        if (simd_shuffle(x, ushort(pa | 16u)) < y) pa |= 16u;
        if (simd_shuffle(x, ushort(pa |  8u)) < y) pa |=  8u;
        if (simd_shuffle(x, ushort(pa |  4u)) < y) pa |=  4u;
        if (simd_shuffle(x, ushort(pa |  2u)) < y) pa |=  2u;
        if (simd_shuffle(x, ushort(pa |  1u)) < y) pa |=  1u;
        const int ra = (pa > 0u || x0 < y) ? int(pa + 1u) : 0;
        const int x_at_ra = simd_shuffle(x, ushort(ra & 31));
        const bool dup_a = (y != INT_MAX) && (ra < 32) && (x_at_ra == y);

        const uint lane_mask = (1u << lane) - 1u;
        const uint dup_a_mask = uint(simd_vote::vote_t(simd_ballot(dup_b)));
        const uint dup_b_mask = uint(simd_vote::vote_t(simd_ballot(dup_a)));
        const int out_a = int(lane) + rb - int(popcount(dup_a_mask & lane_mask));
        const int out_b = ra + int(lane) - int(popcount(dup_b_mask & lane_mask));

        const bool emit_a = (x != INT_MAX) && (out_a < 32);
        const bool emit_b = (y != INT_MAX) && (!dup_a) && (out_b < 32);
        const int n_a = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_a)))));
        const int n_b = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_b)))));
        const int n_sub = n_a + n_b;
        if (n_sub == 0) return 0;

        const int my_max = max(emit_a ? x : -1, emit_b ? y : -1);
        const int last_val = simd_max(my_max);
        st0 += int(popcount(uint(simd_vote::vote_t(simd_ballot(x <= last_val)))));
        st1 += int(popcount(uint(simd_vote::vote_t(simd_ballot(y <= last_val)))));

        int my_tok = -1;
        if (emit_a) {
            const int tok = has_mk ? ids0[i0] : x;
            dst_cells[out_a] = tok;
            dst_qmask[out_a] = dup_b ? uchar(3u) : uchar(1u);
            my_tok = tok;
        }
        if (emit_b) {
            const int tok = has_mk ? ids1[i1] : y;
            dst_cells[out_b] = tok;
            dst_qmask[out_b] = uchar(2u);
            if (my_tok < 0) my_tok = tok;
        }
        const int valid_cell = simd_max(my_tok);
        if (int(lane) >= n_sub) {
            dst_cells[lane] = valid_cell;
            dst_qmask[lane] = uchar(0u);
        }
        return n_sub;
    }

    // Sequential fallback for unsorted / duplicate / negative / sentinel IDs (st0 = fb_q, st1 = fb_pos).
    while (st0 < qt_here && st1 >= s_n_ids[st0]) {
        ++st0;
        st1 = 0;
    }
    if (st0 >= qt_here) return 0;
    const int n_sub = min(32, s_n_ids[st0] - st1);
    int my_cell = -1;
    uchar my_qm = 0u;
    if (int(lane) < n_sub) {
        device const int* ids_q = sel_ids + ulong(qi0 + st0) * ulong(sel_cap);
        const int cell = ids_q[st1 + int(lane)];
        if (cell >= 0 && cell != INT_MAX) {
            my_cell = cell;
            my_qm = uchar(1u << uint(st0));
        }
    }
    const int valid_cell = simd_max(my_cell);
    dst_cells[lane] = (int(lane) < n_sub && my_cell >= 0) ? my_cell : valid_cell;
    dst_qmask[lane] = (int(lane) < n_sub) ? my_qm : uchar(0u);
    st1 += n_sub;
    return n_sub;
}

inline int qsa_v4_next_tile_warp2(bool use_sorted, thread bool& use_blk4, device const int* merge_keys,
                                  device const int* sel_ids, int sel_cap, int qi0, int qt_here,
                                  threadgroup const int* s_n_ids,
                                  device const int* ids0, int e0,
                                  device const int* ids1, int e1,
                                  int blk4_lim, thread int& st0, thread int& st1, uint lane,
                                  threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    if (use_blk4) {
        bool handoff = false;
        const int n = qsa_v4_try_merge_blk4_2way(ids0, e0, st0, ids1, e1, st1, blk4_lim, lane,
                                                 dst_cells, dst_qmask, handoff);
        if (n > 0) return n;
        if (!handoff) return 0;
        use_blk4 = false;
        st0 <<= 2;
        st1 <<= 2;
    }
    return qsa_v4_next_tile_slow(use_sorted, merge_keys, sel_ids, sel_cap, qi0, qt_here, s_n_ids,
                                 ids0, e0, ids1, e1, st0, st1, lane, dst_cells, dst_qmask);
}

// KV_FMT: 0 = F16, 1 = Q8_0 (with optional 2-segment CoW prefix).
template <int KV_FMT, bool HAS_COW = false>
kernel void q4_qsa_attend_a10_q8_f16_v4_kernel(constant Q4Args& a [[buffer(0)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int kQT = 2, kM = 16, kNK = 32, SG = 8, NTH = 256, STRIDE_H = 264, P_STRIDE = 40;
    constexpr int kTgsmBytes =
        kNK * STRIDE_H * 2 +
        kM * P_STRIDE * 2 +
        2 * kM * 4 +
        2 * kM * 4 +
        2 * kNK * 4 +
        2 * kNK +
        kM * 4 +
        kM * 4 +
        4 +
        kQT * 4 +
        2 * 4 +
        4;
    static_assert(kTgsmBytes <= 19456, "q4_qsa_attend_a10_q8_f16_v4 TGSM must stay <= 19 KiB");
    static_assert(kTgsmBytes <= 20480, "q4_qsa_attend_a10_q8_f16_v4 TGSM must stay <= 20 KiB");

    threadgroup uint4 sKV_raw[(kNK * STRIDE_H) / 8];
    threadgroup uint4 sP_raw[(kM * P_STRIDE) / 8];
    threadgroup float s_mp[2 * kM], s_lp[2 * kM];
    alignas(16) threadgroup int s_cells[2][kNK];
    alignas(4) threadgroup uchar s_qmask[2][kNK];
    threadgroup float s_alpha[kM], s_l[kM];
    threadgroup uint s_sg_changed;
    threadgroup int s_n_ids[kQT], s_n_sub[2];
    threadgroup atomic_uint s_flags;

    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(sKV_raw);
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sP_raw);

    const int sel_cap = a.n[0], n_head = a.n[3], n_kv = a.n[4], rows = a.n[6], rows_pad = (rows + 7) & ~7;
    const float scale_log2 = a.f[0] * kQsaV4Q8F16Log2E;
    const int kvh = int(group.x), qi0 = int(group.y) * kQT;
    const int qt_here = min(kQT, rows - qi0);
    if (qt_here <= 0) return;
    const int G = n_head / n_kv;
    const uint warp = tid >> 5u, lane = tid & 31u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    device const int* merge_keys = (!HAS_COW) ? static_cast<device const int*>(a.p[14]) : nullptr;
    const bool has_merge_keys = (merge_keys != nullptr);

    if (tid < 2u) s_n_ids[tid] = clamp((int(tid) < qt_here) ? sel_count[qi0 + int(tid)] : 0, 0, max(0, sel_cap));
    if (tid == 0u) atomic_store_explicit(&s_flags, has_merge_keys ? 1u : 3u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_n_ids[0] <= 0 && s_n_ids[1] <= 0) {
        for (int q = 0; q < qt_here; ++q) {
            device float* ob = out + (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G)) * 256ul;
            for (int idx = int(tid); idx < G * 256; idx += NTH) ob[ulong(idx)] = 0.0f;
        }
        return;
    }

    // Single-pass 256-thread validation: bit 0 = sorted_ok, bit 1 = blk4_ok (zero atomic contention on hot path).
    {
        bool local_sorted = true;
        bool local_blk4 = !has_merge_keys;
        for (int q = 0; q < qt_here && local_sorted; ++q) {
            const int ni = s_n_ids[q];
            const int n_full = ni & ~3;
            device const int* ids_q = sel_ids + ulong(qi0 + q) * ulong(sel_cap);
            if (has_merge_keys) {
                device const int* keys_q = merge_keys + ulong(qi0 + q) * ulong(sel_cap);
                for (int j = int(tid); j < ni; j += NTH) {
                    const int k = keys_q[j];
                    const int v = ids_q[j];
                    if (k < 0 || k == INT_MAX || (j + 1 < ni && k >= keys_q[j + 1]) || v < 0 || v == INT_MAX) {
                        local_sorted = false;
                        break;
                    }
                }
            } else {
                for (int j = int(tid); j < ni; j += NTH) {
                    const int v = ids_q[j];
                    if (v < 0 || v == INT_MAX || (j + 1 < ni && v >= ids_q[j + 1])) {
                        local_sorted = false;
                        local_blk4 = false;
                        break;
                    }
                    if (local_blk4 && j < n_full) {
                        if ((j & 3) == 0) {
                            if ((v & 3) != 0) local_blk4 = false;
                        } else {
                            if ((v - 1) != ids_q[j - 1]) local_blk4 = false;
                        }
                    }
                }
            }
        }
        const bool warp_sorted = simd_all(local_sorted);
        const bool warp_blk4 = warp_sorted && simd_all(local_blk4);
        if (lane == 0u && (!warp_sorted || (!has_merge_keys && !warp_blk4))) {
            const uint keep_mask = (warp_sorted ? 1u : 0u) | (warp_blk4 ? 2u : 0u);
            atomic_fetch_and_explicit(&s_flags, keep_mask, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = (KV_FMT == 0) ? static_cast<device const half*>(a.p[1]) : nullptr;
    device const half* v_f16 = (KV_FMT == 0) ? static_cast<device const half*>(a.p[2]) : nullptr;
    device const char* k_codes = (KV_FMT == 1) ? static_cast<device const char*>(a.p[3]) : nullptr;
    device const half* k_scales = (KV_FMT == 1) ? static_cast<device const half*>(a.p[4]) : nullptr;
    device const char* v_codes = (KV_FMT == 1) ? static_cast<device const char*>(a.p[5]) : nullptr;
    device const half* v_scales = (KV_FMT == 1) ? static_cast<device const half*>(a.p[6]) : nullptr;
    device const char* pfx_k_codes = (HAS_COW && KV_FMT == 1) ? static_cast<device const char*>(a.pfx_p[0]) : nullptr;
    device const half* pfx_k_scales = (HAS_COW && KV_FMT == 1) ? static_cast<device const half*>(a.pfx_p[1]) : nullptr;
    device const char* pfx_v_codes = (HAS_COW && KV_FMT == 1) ? static_cast<device const char*>(a.pfx_p[2]) : nullptr;
    device const half* pfx_v_scales = (HAS_COW && KV_FMT == 1) ? static_cast<device const half*>(a.pfx_p[3]) : nullptr;
    const int pfx_len = (HAS_COW && KV_FMT == 1 && a.pfx_len > 0) ? a.pfx_len : 0;
    const ulong k_cs = (KV_FMT == 1) ? a.kv_rs : 0ul, k_ss = k_cs >> 5;
    const ulong v_cs = (KV_FMT == 1) ? a.v_rs : 0ul, v_ss = v_cs >> 5;
    const ulong kv_f16_rs = (KV_FMT == 0) ? (ulong(n_kv) * 256ul) : 0ul;

    device half* q_h_base = static_cast<device half*>(a.p[13]) + (ulong(kvh) * ulong(rows_pad) + ulong(qi0)) * 8ul * 256ul;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(q_h_base, dextents<int32_t, 2>(256, kM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_f(sKV, dextents<int32_t, 2>(STRIDE_H, kNK));
    auto tKV = tKV_f.template slice<256, kNK>(0, 0);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_f(sP, dextents<int32_t, 2>(P_STRIDE, kM));
    auto tP = tP_f.template slice<kNK, kM>(0, 0);

    constexpr auto d_qk = matmul2d_descriptor(16, 16, 256, false, true, false);
    constexpr auto d_pv = matmul2d_descriptor(kM, 256, kNK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroup> op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;
    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    float m_run[2] = {-FLT_MAX, -FLT_MAX}, l_run[2] = {0.0f, 0.0f};
    const uint flags = atomic_load_explicit(&s_flags, memory_order_relaxed);
    const bool use_sorted = (flags & 1u) != 0u;
    bool use_blk4 = (flags & 2u) != 0u;

    device const int* ids0 = sel_ids + ulong(qi0) * ulong(sel_cap);
    device const int* ids1 = (qt_here > 1) ? (sel_ids + ulong(qi0 + 1) * ulong(sel_cap)) : nullptr;
    const int e0 = s_n_ids[0], e1 = s_n_ids[1];
    int st0 = 0, st1 = 0;
    int blk4_lim = INT_MAX;
    if (warp == 2u) {
        if (use_blk4) {
            const int tail0 = ((e0 & 3) > 0) ? ids0[e0 & ~3] : INT_MAX;
            const int tail1 = ((e1 & 3) > 0) ? ids1[e1 & ~3] : INT_MAX;
            const int min_tail = min(tail0, tail1);
            blk4_lim = (min_tail == INT_MAX) ? INT_MAX : (min_tail & ~3);
        }
        const int n0 = qsa_v4_next_tile_warp2(use_sorted, use_blk4, merge_keys,
                                              sel_ids, sel_cap, qi0, qt_here, s_n_ids,
                                              ids0, e0, ids1, e1, blk4_lim, st0, st1, lane,
                                              s_cells[0], s_qmask[0]);
        if (lane == 0u) s_n_sub[0] = n0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0 = int(tid >> 3u), g32 = int(tid & 7u);
    const int r_extra = int((tid - 192u) >> 3u); // warps 6..7 cover rows 0..7 for V!
    QsaV4KvGrp32<KV_FMT> gb, gb_ex;
    int cur = 0, n_sub = s_n_sub[0];
    int cs_r0 = 0;
    if (n_sub > 0) {
        qsa_v4_load_g32<KV_FMT, HAS_COW>(k_f16, kv_f16_rs, k_codes, k_scales, pfx_k_codes, pfx_k_scales,
                                         pfx_len, k_cs, k_ss, s_cells[0][r0], kvh, g32, gb);
    }

    while (n_sub > 0) {
        qsa_v4_store_g32(gb, sKV + r0 * STRIDE_H + g32 * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float reg_sc[8]; int cs_c0 = 0;
        const int nxt = cur ^ 1;
        if (warp < 2u) {
            auto tK_sg = tKV_f.template slice<256, 16>(0, int(warp) * 16);
            auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_sg), float>();
            op_qk.run(tQ, tK_sg, cS);
            const auto ix0 = cS.get_multidimensional_index(uint16_t(0));
            cs_c0 = int(warp) * 16 + int(ix0[0]); cs_r0 = int(ix0[1]);
            const bool ok0 = (cs_r0 < G), ok1 = (qt_here > 1) && (cs_r0 < G);
            const uchar4 qm = *reinterpret_cast<threadgroup uchar4*>(s_qmask[cur] + cs_c0);
            reg_sc[0] = (ok0 && cs_c0 + 0 < n_sub && (qm.x & 1u)) ? (cS[0] * scale_log2) : -FLT_MAX;
            reg_sc[1] = (ok0 && cs_c0 + 1 < n_sub && (qm.y & 1u)) ? (cS[1] * scale_log2) : -FLT_MAX;
            reg_sc[2] = (ok0 && cs_c0 + 2 < n_sub && (qm.z & 1u)) ? (cS[2] * scale_log2) : -FLT_MAX;
            reg_sc[3] = (ok0 && cs_c0 + 3 < n_sub && (qm.w & 1u)) ? (cS[3] * scale_log2) : -FLT_MAX;
            reg_sc[4] = (ok1 && cs_c0 + 0 < n_sub && (qm.x & 2u)) ? (cS[4] * scale_log2) : -FLT_MAX;
            reg_sc[5] = (ok1 && cs_c0 + 1 < n_sub && (qm.y & 2u)) ? (cS[5] * scale_log2) : -FLT_MAX;
            reg_sc[6] = (ok1 && cs_c0 + 2 < n_sub && (qm.z & 2u)) ? (cS[6] * scale_log2) : -FLT_MAX;
            reg_sc[7] = (ok1 && cs_c0 + 3 < n_sub && (qm.w & 2u)) ? (cS[7] * scale_log2) : -FLT_MAX;
            float m0 = max(max(reg_sc[0], reg_sc[1]), max(reg_sc[2], reg_sc[3]));
            float m1 = max(max(reg_sc[4], reg_sc[5]), max(reg_sc[6], reg_sc[7]));
            m0 = max(m0, simd_shuffle_xor(m0, 1u)); m0 = max(m0, simd_shuffle_xor(m0, 8u));
            m1 = max(m1, simd_shuffle_xor(m1, 1u)); m1 = max(m1, simd_shuffle_xor(m1, 8u));
            if ((lane & 9u) == 0u) { s_mp[int(warp) * 16 + cs_r0] = m0; s_mp[int(warp) * 16 + cs_r0 + 8] = m1; }
        } else {
            qsa_v4_load_g32<KV_FMT, HAS_COW>(v_f16, kv_f16_rs, v_codes, v_scales, pfx_v_codes, pfx_v_scales,
                                             pfx_len, v_cs, v_ss, s_cells[cur][r0], kvh, g32, gb);
            if (warp >= 6u) {
                qsa_v4_load_g32<KV_FMT, HAS_COW>(v_f16, kv_f16_rs, v_codes, v_scales, pfx_v_codes, pfx_v_scales,
                                                 pfx_len, v_cs, v_ss, s_cells[cur][r_extra], kvh, g32, gb_ex);
            }
            if (warp == 2u) {
                const int nn = qsa_v4_next_tile_warp2(use_sorted, use_blk4, merge_keys,
                                                      sel_ids, sel_cap, qi0, qt_here, s_n_ids,
                                                      ids0, e0, ids1, e1, blk4_lim, st0, st1, lane,
                                                      s_cells[nxt], s_qmask[nxt]);
                if (lane == 0u) s_n_sub[nxt] = nn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp >= 2u) {
            qsa_v4_store_g32(gb, sKV + r0 * STRIDE_H + g32 * 32);
            if (warp >= 6u) qsa_v4_store_g32(gb_ex, sKV + r_extra * STRIDE_H + g32 * 32);
        } else {
            bool any_chg = false;
#pragma clang loop unroll(full)
            for (int rr = 0; rr < 2; ++rr) {
                const int r = cs_r0 + rr * 8;
                const float mt = max(s_mp[r], s_mp[16 + r]);
                const bool ha = (mt > -FLT_MAX * 0.5f), mov = (m_run[rr] > -FLT_MAX * 0.5f), chg = mov && ha && (mt > m_run[rr]);
                const float mn = ha ? (mov ? max(m_run[rr], mt) : mt) : m_run[rr];
                const float al = chg ? fast::exp2(m_run[rr] - mn) : 1.0f;
                const int b = rr * 4;
                const float w0 = (reg_sc[b + 0] > -FLT_MAX * 0.5f && ha) ? fast::exp2(reg_sc[b + 0] - mn) : 0.0f;
                const float w1 = (reg_sc[b + 1] > -FLT_MAX * 0.5f && ha) ? fast::exp2(reg_sc[b + 1] - mn) : 0.0f;
                const float w2 = (reg_sc[b + 2] > -FLT_MAX * 0.5f && ha) ? fast::exp2(reg_sc[b + 2] - mn) : 0.0f;
                const float w3 = (reg_sc[b + 3] > -FLT_MAX * 0.5f && ha) ? fast::exp2(reg_sc[b + 3] - mn) : 0.0f;
                *reinterpret_cast<threadgroup half4*>(sP + r * P_STRIDE + cs_c0) = half4(half(w0), half(w1), half(w2), half(w3));
                float lt = (w0 + w1) + (w2 + w3);
                lt += simd_shuffle_xor(lt, 1u); lt += simd_shuffle_xor(lt, 8u);
                m_run[rr] = mn;
                if (ha) l_run[rr] = mov ? fma(l_run[rr], al, lt) : lt;
                if (warp == 0u && (lane & 9u) == 0u) s_alpha[r] = al;
                any_chg |= chg;
            }
            const uint scg = simd_any(any_chg) ? 1u : 0u;
            if (warp == 0u && lane == 0u) s_sg_changed = scg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_sg_changed != 0u) {
            const float al0 = s_alpha[int(cO.get_multidimensional_index(uint16_t(0))[1])];
            const float al1 = s_alpha[int(cO.get_multidimensional_index(uint16_t(4))[1])];
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < 16; ++i) cO[i] *= ((i & 4u) == 0u) ? al0 : al1;
        }
        op_pv.run(tP, tKV, cO);

        cur = nxt; n_sub = s_n_sub[cur];
        if (n_sub > 0) {
            qsa_v4_load_g32<KV_FMT, HAS_COW>(k_f16, kv_f16_rs, k_codes, k_scales, pfx_k_codes, pfx_k_scales,
                                             pfx_len, k_cs, k_ss, s_cells[cur][r0], kvh, g32, gb);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (warp < 2u && (lane & 9u) == 0u) {
        s_lp[int(warp) * 16 + cs_r0] = l_run[0]; s_lp[int(warp) * 16 + cs_r0 + 8] = l_run[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) { float lt = s_lp[tid] + s_lp[16u + tid]; s_l[tid] = (lt > 0.0f) ? (1.0f / lt) : 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il0 = s_l[int(cO.get_multidimensional_index(uint16_t(0))[1])];
    const float il1 = s_l[int(cO.get_multidimensional_index(uint16_t(4))[1])];
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 16; ++i) cO[i] *= ((i & 4u) == 0u) ? il0 : il1;
    threadgroup float* sO = reinterpret_cast<threadgroup float*>(sKV_raw);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(sO, dextents<int32_t, 2>(256, 16));
    cO.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx4 = int(tid); idx4 < 16 * 64; idx4 += NTH) {
        const int r = idx4 >> 6, d4 = idx4 & 63, q = r >> 3, h = r & 7;
        if (q < qt_here && h < G) {
            device float4* dst = reinterpret_cast<device float4*>(out + (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * 256ul);
            dst[d4] = reinterpret_cast<threadgroup float4*>(sO)[idx4];
        }
    }
}

template [[host_name("q4_qsa_attend_a10_q8_v4")]]
kernel decltype(q4_qsa_attend_a10_q8_f16_v4_kernel<1, false>) q4_qsa_attend_a10_q8_f16_v4_kernel<1, false>;
template [[host_name("q4_qsa_attend_a10_q8_v4_cow")]]
kernel decltype(q4_qsa_attend_a10_q8_f16_v4_kernel<1, true>) q4_qsa_attend_a10_q8_f16_v4_kernel<1, true>;
template [[host_name("q4_qsa_attend_a10_f16_v4")]]
kernel decltype(q4_qsa_attend_a10_q8_f16_v4_kernel<0, false>) q4_qsa_attend_a10_q8_f16_v4_kernel<0, false>;

// One-time 1-TG cooperative-tensor layout probe for qsa_attend_a10_q8_f16_ready().
// Verifies every cS (16x16x256, 1-SG) and cO (16x256x32, 8-SG) fragment/lane invariant relied upon by V4.
// Uses pure compile-time tensor type aliases (zero runtime tensor construction / slice over ok_out or dummy TGSM).
kernel void q4_qsa_attend_a10_q8_f16_layout_probe(device uint* ok_out [[buffer(0)]],
                                                  ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int kM = 16, kNK = 32, SG = 8;
    threadgroup atomic_uint s_ok;
    if (tid == 0u) atomic_store_explicit(&s_ok, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    using Tq = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TkvFull = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using TpFull = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using Tkv = decltype(static_cast<thread TkvFull*>(nullptr)->template slice<256, kNK>(0, 0));
    using Tp = decltype(static_cast<thread TpFull*>(nullptr)->template slice<kNK, kM>(0, 0));
    using TkSg = decltype(static_cast<thread TkvFull*>(nullptr)->template slice<256, 16>(0, 0));

    constexpr auto d_qk = matmul2d_descriptor(16, 16, 256, false, true, false);
    constexpr auto d_pv = matmul2d_descriptor(kM, 256, kNK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroup> op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;

    bool lane_ok = true;

    if (warp < 2u) {
        auto cS = op_qk.template get_destination_cooperative_tensor<Tq, TkSg, float>();
        int c0 = -1;
        int r0 = -1;
        if (cS.get_capacity() != 8u) {
            lane_ok = false;
        } else {
            for (uint16_t i = 0; i < 8u; ++i) {
                if (!cS.is_valid_element(i)) lane_ok = false;
            }
            if (lane_ok) {
                const auto ix0 = cS.get_multidimensional_index(uint16_t(0));
                c0 = int(ix0[0]);
                r0 = int(ix0[1]);
                if ((c0 & 3) != 0 || c0 < 0 || c0 > 12 || r0 < 0 || r0 >= 8) {
                    lane_ok = false;
                }
                for (uint16_t k = 0; k < 4u && lane_ok; ++k) {
                    const auto ixa = cS.get_multidimensional_index(k);
                    const auto ixb = cS.get_multidimensional_index(uint16_t(k + 4u));
                    if (int(ixa[0]) != c0 + int(k) || int(ixa[1]) != r0 ||
                        int(ixb[0]) != c0 + int(k) || int(ixb[1]) != r0 + 8) {
                        lane_ok = false;
                    }
                }
            }
        }
        // Uniform warp-wide shuffle checks across peers {lane, lane^1, lane^8, lane^9} and canonical writers.
        const int r_x1 = simd_shuffle_xor(r0, 1u);
        const int r_x8 = simd_shuffle_xor(r0, 8u);
        const int c_x1 = simd_shuffle_xor(c0, 1u);
        const int c_x8 = simd_shuffle_xor(c0, 8u);
        uint qmask = (c0 >= 0 && c0 <= 12 && (c0 & 3) == 0) ? (1u << uint(c0 >> 2)) : 0u;
        qmask |= simd_shuffle_xor(qmask, 1u);
        qmask |= simd_shuffle_xor(qmask, 8u);
        const uint canon_bit = ((lane & 9u) == 0u && r0 >= 0 && r0 < 8) ? (1u << uint(r0)) : 0u;
        const uint canon_mask = simd_or(canon_bit);
        if (r_x1 != r0 || r_x8 != r0 || c_x1 == c0 || c_x8 == c0 || qmask != 0xFu || canon_mask != 0xFFu) {
            lane_ok = false;
        }
    }

    {
        auto cO = op_pv.template get_destination_cooperative_tensor<Tp, Tkv, float>();
        if (cO.get_capacity() != 16u) {
            lane_ok = false;
        } else {
            for (uint16_t i = 0; i < 16u; ++i) {
                if (!cO.is_valid_element(i)) lane_ok = false;
            }
            if (lane_ok) {
                const int r0 = int(cO.get_multidimensional_index(uint16_t(0))[1]);
                const int r1 = int(cO.get_multidimensional_index(uint16_t(4))[1]);
                if (r0 < 0 || r0 >= 16 || r1 < 0 || r1 >= 16) {
                    lane_ok = false;
                }
                for (uint16_t i = 0; i < 16u && lane_ok; ++i) {
                    const int ri = int(cO.get_multidimensional_index(i)[1]);
                    const int want = ((i & 4u) == 0u) ? r0 : r1;
                    if (ri != want) lane_ok = false;
                }
            }
        }
    }

    const bool warp_ok = simd_all(lane_ok);
    if (lane == 0u && !warp_ok) {
        atomic_store_explicit(&s_ok, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ok_out[0] = atomic_load_explicit(&s_ok, memory_order_relaxed);
    }
}
