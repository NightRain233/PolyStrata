// metal/src/poly/df2_attn_cow_pack2.metal - Apple10 Metal 4 in-TGSM P=2 shared-prefix packed CoW
// batched DFlash2 MPP attention (n_blk in [2, 4], 2 requests packed into sQ[32, 128], 4 SGs = 128 threads,
// separate sS/sP, 0 B extra GPU memory, compiled with fast_math = false).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant int kHd = 128;
constant float kHalfMax = 65504.0f;
constant float kLog2E = 1.4426950408889634f;
constant float kLn2 = 0.6931471805599453f;

struct Df2BatchAttnAdaptArgs {
    device void* q;
    device void* kblk;
    device void* vblk;
    device void* meta;
    device void* part;
    device void* spec_k;
    device void* spec_v;
    device void* ao_out;
    device void* xq_out;
    device void* xd_out;
    device void* xh_out;
    device void* kring[64];
    device void* vring[64];
    device void* tag[64];
    device void* pfx_kring[64];
    device void* pfx_vring[64];
    device void* pfx_tag[64];
    int pfx_s[64];
    int pfx_epoch[64];
    int ring_slots;
    int window;
    int n_heads;
    int n_kv;
    int q_tiles;
    int n_blk;
    int is_causal;
    int n_spec;
    int n_reqs;
    int meta_stride;
    int s_off;
    int ep_off;
    int pfx_s_off;
    int n_chunks;
};
static_assert(sizeof(Df2BatchAttnAdaptArgs) == 3728, "Df2BatchAttnAdaptArgs size mismatch");

struct Df2AttnCowPack2Args {
    Df2BatchAttnAdaptArgs base;
    uint8_t pair_r0[64];
    uint8_t pair_r1[64];   // 0xFF (255) = singleton group (no second member)
    int32_t n_groups;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};
static_assert(sizeof(Df2AttnCowPack2Args) == 3872, "Df2AttnCowPack2Args size mismatch");
static_assert(sizeof(Df2AttnCowPack2Args) <= 4096, "Df2AttnCowPack2Args must fit 4 KiB setBytes limit");

struct Df2AttnCowPack2MergeArgs {
    device void* part;
    device void* ao_out;
    device void* xq_out;
    device void* xd_out;
    device void* xh_out;
    int n_heads;
    int n_kv;
    int q_tiles;
    int n_blk;
    int n_reqs;
    int n_chunks;
    int pad0;
    int pad1;
};
static_assert(sizeof(Df2AttnCowPack2MergeArgs) == 72, "Df2AttnCowPack2MergeArgs size mismatch");

inline uint4 df2_pack2_load_clamped_f32x8_as_h16(device const float* base) {
    const float4 f0 = clamp(*reinterpret_cast<device const float4*>(base), float4(-kHalfMax), float4(kHalfMax));
    const float4 f1 = clamp(*reinterpret_cast<device const float4*>(base + 4ul), float4(-kHalfMax), float4(kHalfMax));
    return uint4(as_type<uint2>(half4(f0)), as_type<uint2>(half4(f1)));
}

inline bool df2_pack2_key_allowed(int k, int nprev, int lo, int window, int win_min_p, int is_causal, int q_row) {
    if (k < nprev) {
        return (window <= 0) || ((lo + k) > win_min_p);
    }
    return (is_causal == 0) || (k <= nprev + q_row);
}

// In-TGSM P=2 shared-prefix packed CoW batched DFlash2 MPP attention (4 SGs = 128 threads).
// Packs homogeneous CoW request pairs (r0 = pa.pair_r0[g], r1 = pa.pair_r1[g]) and optional singletons
// (pa.pair_r1[g] == 0xFF: odd CoW leftovers or unshared pfx_kring == nullptr requests) with n_blk <= 4
// (<= 16 Q rows/req) into sQ[32, 128] so Phase A reads shared-prefix K/V once per pair (2.0x less prefix
// KV traffic) and Phase B processes private suffix + block keys while masking the other member.
// DirectOut=true:  n_chunks == 1, writes normalized outputs directly to ao_out/xh_out/xq_out+xd_out.
// DirectOut=false: splits Phase A across n_chunks (or splits Phase B private ring across n_chunks for
//                  unshared singletons), runs private suffix + block keys in chunk (n_chunks - 1), and
//                  writes per-request partials to part[req][n_chunks][n_tiles][32][130] for
//                  df2_attn_cow_pack2_merge_f16.
template <bool DirectOut>
kernel void df2_attn_cow_pack2(constant Df2AttnCowPack2Args& pa [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constant Df2BatchAttnAdaptArgs& a = pa.base;

    threadgroup uint4 sBuf[64 * 16];
    threadgroup float sS[32 * 32];
    threadgroup half  sP[32 * 32];
    threadgroup int   s_valid[32];
    threadgroup float s_fac[32];
    threadgroup uint  sg_changed[4];

    threadgroup uint4* sQ_raw = sBuf;
    threadgroup uint4* sKV_raw = sBuf + 32 * 16;
    threadgroup half* sQ = reinterpret_cast<threadgroup half*>(sQ_raw);
    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(sKV_raw);

    const int ring_slots = a.ring_slots;
    const int window = a.window;
    const int n_heads = a.n_heads;
    const int n_kv = a.n_kv;
    const int q_tiles = a.q_tiles;
    const int n_blk = a.n_blk;
    const int is_causal = a.is_causal;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int pair_idx = int(tg.x) / n_tiles;
    const int tile_idx = int(tg.x) - pair_idx * n_tiles;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int r0 = int(pa.pair_r0[pair_idx]);
    const int r1_raw = int(pa.pair_r1[pair_idx]);
    const bool has_r1 = (r1_raw != 255);
    const int r1 = has_r1 ? r1_raw : r0;

    const int n_chunks = DirectOut ? 1 : a.n_chunks;
    const int chunk = DirectOut ? 0 : int(tg.y);

    device const int* meta = static_cast<device const int*>(a.meta);
    int s_arr[2];
    int lo_arr[2];
    int p_end_arr[2];
    int nprev_arr[2];
    int nkeys_arr[2];
    int k_priv_start_arr[2];
    long ep_arr[2];
#pragma clang loop unroll(full)
    for (int m = 0; m < 2; ++m) {
        if (m == 1 && !has_r1) {
            s_arr[1] = 0;
            lo_arr[1] = 0;
            p_end_arr[1] = 0;
            nprev_arr[1] = 0;
            nkeys_arr[1] = 0;
            k_priv_start_arr[1] = 0;
            ep_arr[1] = 0L;
        } else {
            const int req = (m == 0) ? r0 : r1;
            const ulong mbase = ulong(req) * ulong(a.meta_stride);
            const int s_m = meta[mbase + ulong(a.s_off)];
            const int lo_m = (window > 0 && s_m - (window - 1) > 0) ? (s_m - (window - 1)) : 0;
            int ps_m = 0;
            if (a.pfx_kring[req] != nullptr && a.pfx_vring[req] != nullptr) {
                ps_m = (a.pfx_s_off >= 0) ? meta[mbase + ulong(a.pfx_s_off)] : a.pfx_s[req];
                if (ps_m < 0) ps_m = 0;
            }
            const int nprev_m = max(0, s_m - lo_m);
            const int p_end_m = min(s_m, ps_m);
            const int n_pfx_m = max(0, min(nprev_m, p_end_m - lo_m));
            s_arr[m] = s_m;
            lo_arr[m] = lo_m;
            p_end_arr[m] = p_end_m;
            nprev_arr[m] = nprev_m;
            nkeys_arr[m] = nprev_m + n_blk;
            k_priv_start_arr[m] = n_pfx_m;
            ep_arr[m] = (a.tag[req] != nullptr) ? (long(meta[mbase + ulong(a.ep_off)]) << 32) : 0L;
        }
    }

    // Shared prefix pointers and epoch are guaranteed identical across (r0, r1) for pairs by host eligibility.
    device const half* pfx_kring = static_cast<device const half*>(a.pfx_kring[r0]);
    device const half* pfx_vring = static_cast<device const half*>(a.pfx_vring[r0]);
    device const long* pfx_tag = static_cast<device const long*>(a.pfx_tag[r0]);
    const bool pfx_valid = (pfx_kring != nullptr && pfx_vring != nullptr);
    const long pfx_ep = (pfx_valid && pfx_tag != nullptr) ? (long(a.pfx_epoch[r0]) << 32) : 0L;

    // Load 32 packed queries into sQ[32, 128]:
    // qi in 0..15 -> r0 (q_row = 0..3, g = 0..3); qi in 16..31 -> r1 (or 0 for singleton groups).
    const ulong q_req_stride = ulong(n_blk) * ulong(n_heads) * ulong(kHd);
    device const float* q_base = static_cast<device const float*>(a.q);
    device const float* q_req0 = q_base + ulong(r0) * q_req_stride;
    device const float* q_req1 = has_r1 ? (q_base + ulong(r1) * q_req_stride) : q_req0;
    const float scale = rsqrt(float(kHd));
    const int qh0 = kvh * gqa + qt * 4;
#pragma clang loop unroll(full)
    for (int it = 0; it < 8; ++it) {
        const int qi_load = it * 4 + int(sg);
        const int mem_load = qi_load >> 4;
        const int q_loc_load = qi_load & 15;
        const int r_load = q_loc_load >> 2;
        half4 qh4 = half4(0.0h);
        if ((mem_load == 0 || has_r1) && r_load < n_blk) {
            const int g_load = q_loc_load & 3;
            device const float* q_src = (mem_load == 0) ? q_req0 : q_req1;
            const ulong q_off = (ulong(r_load) * ulong(n_heads) + ulong(qh0 + g_load)) * ulong(kHd) + ulong(lane) * 4ul;
            const float4 qv = (*reinterpret_cast<device const float4*>(q_src + q_off)) * scale;
            qh4 = half4(clamp(qv, float4(-kHalfMax), float4(kHalfMax)));
        }
        *reinterpret_cast<threadgroup half4*>(sQ + qi_load * kHd + int(lane) * 4) = qh4;
    }

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(32, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS, dextents<int32_t, 2>(32, 32));

    constexpr auto dS = matmul2d_descriptor(32, 32, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(32, 128, 32, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KVType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KVType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int row_grp = int(tid >> 4u);     // 0..7 (8 half-warps of 16 threads)
    const int d8 = int(tid & 15u);          // 0..15 (8 halfs = 16 bytes/thread)
    const ushort half_base = lane & 16u;    // 0 for lanes 0..15, 16 for lanes 16..31

    const int qi = int(tid >> 2u);          // 0..31 (4 threads/query row for online softmax)
    const int j = int(tid & 3u);            // 0..3
    const int mem = qi >> 4;                // 0 -> r0, 1 -> r1
    const int q_loc = qi & 15;              // 0..15
    const int q_row = q_loc >> 2;           // 0..3
    const int lo_self = lo_arr[mem];
    const int p_end_self = p_end_arr[mem];
    const int win_min_p = (window > 0) ? (s_arr[mem] + q_row - window) : -1;
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    bool have_accum = false;

    // ---- Phase A: Shared Prefix [p_pfx_begin, p_pfx_end) read once for both requests ----
    const bool has_pfx0 = pfx_valid && (k_priv_start_arr[0] > 0);
    const bool has_pfx1 = has_r1 && pfx_valid && (k_priv_start_arr[1] > 0);
    int p_pfx_begin = 0;
    int p_pfx_end = 0;
    if (has_pfx0 && has_pfx1) {
        p_pfx_begin = min(lo_arr[0], lo_arr[1]);
        p_pfx_end = max(p_end_arr[0], p_end_arr[1]);
    } else if (has_pfx0) {
        p_pfx_begin = lo_arr[0];
        p_pfx_end = p_end_arr[0];
    } else if (has_pfx1) {
        p_pfx_begin = lo_arr[1];
        p_pfx_end = p_end_arr[1];
    }

    const int n_pfx_total = max(0, p_pfx_end - p_pfx_begin);
    int p_c_begin = p_pfx_begin;
    int p_c_end = p_pfx_end;
    if constexpr (!DirectOut) {
        const int n_pfx_tiles = (n_pfx_total + 31) / 32;
        const int tiles_per_chunk = (n_pfx_tiles + n_chunks - 1) / n_chunks;
        const int c_off_begin = chunk * tiles_per_chunk * 32;
        const int c_off_end = min(c_off_begin + tiles_per_chunk * 32, n_pfx_total);
        p_c_begin = p_pfx_begin + min(c_off_begin, n_pfx_total);
        p_c_end = p_pfx_begin + c_off_end;
    }

    for (int p_sub = p_c_begin; p_sub < p_c_end; p_sub += 32) {
        if (have_accum) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int n_tile = min(32, p_c_end - p_sub);
        uchar k_ok[4];
        int k_slot[4];

#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            const int p = p_sub + c;
            int ok_self = 0;
            if (d8 == 0 && c < n_tile && p >= 0) {
                const int slot = p % ring_slots;
                ok_self = (pfx_tag == nullptr || pfx_tag[slot] == (pfx_ep | long(p))) ? 1 : 0;
            }
            const int ok = simd_shuffle(ok_self, half_base);
            if (d8 == 0) s_valid[c] = ok;

            if (ok == 0) {
                k_ok[it] = 0;
                k_slot[it] = 0;
                sKV_raw[c * 16 + d8] = uint4(0u);
            } else {
                const int slot = p % ring_slots;
                k_ok[it] = 1;
                k_slot[it] = slot;
                const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(pfx_kring + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto s_coop = opS.template get_destination_cooperative_tensor<QType, KVType, float>();
            opS.run(tQ, tKV, s_coop);
            s_coop.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 v_reg[4];
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            if (k_ok[it] != 0) {
                const ulong off = (kv_ring_base + ulong(k_slot[it])) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = *reinterpret_cast<device const uint4*>(pfx_vring + off);
            } else {
                v_reg[it] = uint4(0u);
            }
        }

        float sc_loc[8];
        float m_blk = -INFINITY;
#pragma clang loop unroll(full)
        for (int c_idx = 0; c_idx < 8; ++c_idx) {
            const int c_k = (((c_idx + qi) & 7) << 2) + j;
            const int p = p_sub + c_k;
            float v = -INFINITY;
            if ((mem == 0 || has_r1) && q_row < n_blk && s_valid[c_k] != 0 &&
                p >= lo_self && p < p_end_self &&
                (window <= 0 || p > win_min_p)) {
                v = sS[qi * 32 + c_k] * kLog2E;
            }
            sc_loc[c_idx] = v;
            m_blk = max(m_blk, v);
        }
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));

        const bool has_valid = (m_blk != -INFINITY);
        const float m_old = m_run;
        const float m_new = has_valid ? max(m_old, m_blk) : m_old;
        const float corr = (!has_valid)
                               ? 1.0f
                               : ((m_old == -INFINITY)
                                      ? 0.0f
                                      : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new)));
        const bool changed = has_valid && (corr != 1.0f);

        float l_part = 0.0f;
#pragma clang loop unroll(full)
        for (int c_idx = 0; c_idx < 8; ++c_idx) {
            const int c_k = (((c_idx + qi) & 7) << 2) + j;
            const float v = sc_loc[c_idx];
            const float e = (v != -INFINITY) ? fast::exp2(v - m_new) : 0.0f;
            l_part += e;
            sP[qi * 32 + c_k] = half(e);
        }
        l_part += simd_shuffle_xor(l_part, 1);
        l_part += simd_shuffle_xor(l_part, 2);

        if (has_valid) {
            m_run = m_new;
            l_run = l_run * corr + l_part;
        }
        if (j == 0) s_fac[qi] = corr;
        const uint any_sg = simd_any(changed) ? 1u : 0u;
        if (lane == 0u) sg_changed[sg] = any_sg;

#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            sKV_raw[c * 16 + d8] = v_reg[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (have_accum && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        opO.run(tP, tKV, tot);
        have_accum = true;
    }

    // ---- Phase B: Private Suffix + Block Keys per member ----
    // For CoW pairs and CoW singletons, Phase A splits the shared prefix across chunks and Phase B runs in
    // chunk (n_chunks - 1). For unshared singletons (pfx_kring == nullptr), Phase A is empty, so split the
    // private ring [0, nprev_m) across all n_chunks in 32-key tiles and append block keys in chunk (n_chunks - 1).
    const bool unshared_singleton = (!has_r1 && !pfx_valid);
    if (DirectOut || unshared_singleton || chunk == n_chunks - 1) {
        const ulong kv_blk_req_stride = ulong(n_blk) * ulong(n_kv) * ulong(kHd);
        device const float* kblk_base = static_cast<device const float*>(a.kblk);
        device const float* vblk_base = static_cast<device const float*>(a.vblk);
        const int n_mem = has_r1 ? 2 : 1;

        for (int m = 0; m < n_mem; ++m) {
            const int req_m = (m == 0) ? r0 : r1;
            const int lo_m = lo_arr[m];
            const int nprev_m = nprev_arr[m];
            int k_priv_begin = k_priv_start_arr[m];
            int k_priv_end = nkeys_arr[m];
            if constexpr (!DirectOut) {
                if (unshared_singleton) {
                    const int n_priv_tiles = (nprev_m + 31) / 32;
                    const int tiles_per_chunk = (n_priv_tiles + n_chunks - 1) / n_chunks;
                    const int c_off_begin = chunk * tiles_per_chunk * 32;
                    k_priv_begin = min(c_off_begin, nprev_m);
                    k_priv_end = (chunk == n_chunks - 1)
                                     ? nkeys_arr[0]
                                     : min(c_off_begin + tiles_per_chunk * 32, nprev_m);
                }
            }
            const long ep_m = ep_arr[m];
            device const half* kring_m = static_cast<device const half*>(a.kring[req_m]);
            device const half* vring_m = static_cast<device const half*>(a.vring[req_m]);
            device const long* tag_m = static_cast<device const long*>(a.tag[req_m]);
            device const float* kblk_m = kblk_base + ulong(req_m) * kv_blk_req_stride;
            device const float* vblk_m = vblk_base + ulong(req_m) * kv_blk_req_stride;

            for (int k_sub = k_priv_begin; k_sub < k_priv_end; k_sub += 32) {
                if (have_accum) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int n_tile = min(32, k_priv_end - k_sub);
                uchar k_kind[4];
                int k_idx[4];

#pragma clang loop unroll(full)
                for (int it = 0; it < 4; ++it) {
                    const int c = (it << 3) + row_grp;
                    const int k = k_sub + c;
                    int ok_self = 0;
                    if (d8 == 0 && c < n_tile) {
                        if (k < nprev_m) {
                            const int p = lo_m + k;
                            if (p >= 0) {
                                const int slot = p % ring_slots;
                                ok_self = (kring_m != nullptr && vring_m != nullptr &&
                                           (tag_m == nullptr || tag_m[slot] == (ep_m | long(p))))
                                              ? 1
                                              : 0;
                            }
                        } else {
                            const int blk_idx = k - nprev_m;
                            ok_self = (blk_idx >= 0 && blk_idx < n_blk) ? 1 : 0;
                        }
                    }
                    const int ok = simd_shuffle(ok_self, half_base);
                    if (d8 == 0) s_valid[c] = ok;

                    if (ok == 0) {
                        k_kind[it] = 0;
                        k_idx[it] = 0;
                        sKV_raw[c * 16 + d8] = uint4(0u);
                    } else if (k < nprev_m) {
                        const int p = lo_m + k;
                        const int slot = p % ring_slots;
                        k_kind[it] = 1;
                        k_idx[it] = slot;
                        const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(d8) * 8ul;
                        sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(kring_m + off);
                    } else {
                        const int blk_idx = k - nprev_m;
                        k_kind[it] = 2;
                        k_idx[it] = blk_idx;
                        const ulong off = (ulong(blk_idx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                        sKV_raw[c * 16 + d8] = df2_pack2_load_clamped_f32x8_as_h16(kblk_m + off);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                {
                    auto s_coop = opS.template get_destination_cooperative_tensor<QType, KVType, float>();
                    opS.run(tQ, tKV, s_coop);
                    s_coop.store(tS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint4 v_reg[4];
#pragma clang loop unroll(full)
                for (int it = 0; it < 4; ++it) {
                    const uchar kind = k_kind[it];
                    if (kind == 1) {
                        const ulong off = (kv_ring_base + ulong(k_idx[it])) * ulong(kHd) + ulong(d8) * 8ul;
                        v_reg[it] = *reinterpret_cast<device const uint4*>(vring_m + off);
                    } else if (kind == 2) {
                        const ulong off = (ulong(k_idx[it]) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                        v_reg[it] = df2_pack2_load_clamped_f32x8_as_h16(vblk_m + off);
                    } else {
                        v_reg[it] = uint4(0u);
                    }
                }

                float sc_loc[8];
                float m_blk = -INFINITY;
#pragma clang loop unroll(full)
                for (int c_idx = 0; c_idx < 8; ++c_idx) {
                    const int c_k = (((c_idx + qi) & 7) << 2) + j;
                    const int k = k_sub + c_k;
                    float v = -INFINITY;
                    if (mem == m && q_row < n_blk && s_valid[c_k] != 0 &&
                        df2_pack2_key_allowed(k, nprev_m, lo_m, window, win_min_p, is_causal, q_row)) {
                        v = sS[qi * 32 + c_k] * kLog2E;
                    }
                    sc_loc[c_idx] = v;
                    m_blk = max(m_blk, v);
                }
                m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1));
                m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));

                const bool has_valid = (m_blk != -INFINITY);
                const float m_old = m_run;
                const float m_new = has_valid ? max(m_old, m_blk) : m_old;
                const float corr = (!has_valid)
                                       ? 1.0f
                                       : ((m_old == -INFINITY)
                                              ? 0.0f
                                              : ((m_new == m_old) ? 1.0f : fast::exp2(m_old - m_new)));
                const bool changed = has_valid && (corr != 1.0f);

                float l_part = 0.0f;
#pragma clang loop unroll(full)
                for (int c_idx = 0; c_idx < 8; ++c_idx) {
                    const int c_k = (((c_idx + qi) & 7) << 2) + j;
                    const float v = sc_loc[c_idx];
                    const float e = (v != -INFINITY) ? fast::exp2(v - m_new) : 0.0f;
                    l_part += e;
                    sP[qi * 32 + c_k] = half(e);
                }
                l_part += simd_shuffle_xor(l_part, 1);
                l_part += simd_shuffle_xor(l_part, 2);

                if (has_valid) {
                    m_run = m_new;
                    l_run = l_run * corr + l_part;
                }
                if (j == 0) s_fac[qi] = corr;
                const uint any_sg = simd_any(changed) ? 1u : 0u;
                if (lane == 0u) sg_changed[sg] = any_sg;

#pragma clang loop unroll(full)
                for (int it = 0; it < 4; ++it) {
                    const int c = (it << 3) + row_grp;
                    sKV_raw[c * 16 + d8] = v_reg[it];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (have_accum && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
                    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                        if (tot.is_valid_element(i)) {
                            tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                        }
                    }
                }
                opO.run(tP, tKV, tot);
                have_accum = true;
            }
        }
    }

    if constexpr (DirectOut) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            s_fac[qi] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        }
        threadgroup float* sO = reinterpret_cast<threadgroup float*>(sBuf);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(sO, dextents<int32_t, 2>(128, 32));
        tot.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* ao_out = static_cast<device float*>(a.ao_out);
        device char* xq_out = static_cast<device char*>(a.xq_out);
        device float* xd_out = static_cast<device float*>(a.xd_out);
        device half* xh_out = static_cast<device half*>(a.xh_out);
        const int hq = n_heads * kHd;

        for (int it = 0; it < 8; ++it) {
            const int qi_o = it * 4 + int(sg);
            const int mem_o = qi_o >> 4;
            if (mem_o == 1 && !has_r1) continue;
            const int q_loc_o = qi_o & 15;
            const int r_o = q_loc_o >> 2;
            if (r_o >= n_blk) continue;
            const int g_o = q_loc_o & 3;
            const int qh = qh0 + g_o;
            const int req = (mem_o == 0) ? r0 : r1;
            const int grow = req * n_blk + r_o;
            const float inv_l = s_fac[qi_o];
            const ulong out_base = (ulong(grow) * ulong(n_heads) + ulong(qh)) * ulong(kHd);
            const int so_base = qi_o * kHd;
#pragma clang loop unroll(full)
            for (int blk = 0; blk < 4; ++blk) {
                const int d = (blk << 5) + int(lane);
                const float val = sO[so_base + d] * inv_l;
                if (ao_out != nullptr) ao_out[out_base + ulong(d)] = val;
                if (xh_out != nullptr) xh_out[out_base + ulong(d)] = half(clamp(val, -kHalfMax, kHalfMax));
                if (xq_out != nullptr) {
                    const float amax = simd_max(fabs(val));
                    const float d_sc = amax / 127.0f;
                    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int qv = clamp(int(rint(val * inv_d)), -127, 127);
                    const int qblk = qh * (kHd >> 5) + blk;
                    xq_out[ulong(grow) * ulong(hq) + ulong(qblk) * 32ul + ulong(lane)] = char(qv);
                    if (lane == 0u) xd_out[ulong(grow) * ulong(hq >> 5) + ulong(qblk)] = d_sc;
                }
            }
        }
    } else {
        const ulong part_per_req = ulong(n_chunks) * ulong(n_tiles) * 32ul * 130ul;
        device float* part_base = static_cast<device float*>(a.part);
        const ulong chunk_tile_base = (ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul;

        if (j == 0 && (mem == 0 || has_r1) && q_row < n_blk) {
            const int req = (mem == 0) ? r0 : r1;
            device float* pbase = part_base + ulong(req) * part_per_req + (chunk_tile_base + ulong(q_loc)) * 130ul;
            pbase[0] = (m_run == -INFINITY) ? -INFINITY : (m_run * kLn2);
            pbase[1] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int row_qi = int(ix[1]);
                const int row_mem = row_qi >> 4;
                const int row_qloc = row_qi & 15;
                if ((row_mem == 0 || has_r1) && (row_qloc >> 2) < n_blk) {
                    const int req = (row_mem == 0) ? r0 : r1;
                    part_base[ulong(req) * part_per_req + (chunk_tile_base + ulong(row_qloc)) * 130ul +
                              2ul + ulong(ix[0])] = tot[i];
                }
            }
        }
    }
}

template [[host_name("df2_attn_cow_pack2_direct")]]
kernel decltype(df2_attn_cow_pack2<true>) df2_attn_cow_pack2<true>;
template [[host_name("df2_attn_cow_pack2_chunk")]]
kernel decltype(df2_attn_cow_pack2<false>) df2_attn_cow_pack2<false>;

// Dedicated N-chunk merge for df2_attn_cow_pack2_chunk: merges all c in [0, n_chunks) unconditionally
// (empty prefix chunks write (-INFINITY, 0.0f, 0.0f) sentinels) and guards outputs with row < n_blk.
kernel void df2_attn_cow_pack2_merge_f16(constant Df2AttnCowPack2MergeArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint d [[thread_index_in_threadgroup]]) {
    const int n_heads = a.n_heads, n_kv = a.n_kv, q_tiles = a.q_tiles, n_blk = a.n_blk;
    const int n_chunks = a.n_chunks;
    const int req = int(tg.y);
    const int q_per_tile = n_blk * 4;
    const int tile_idx = int(tg.x) / q_per_tile;
    const int q_loc = int(tg.x) - tile_idx * q_per_tile;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = q_loc >> 2;
    const int g = qt * 4 + (q_loc & 3);
    if (row >= n_blk || g >= gqa) return;

    const ulong part_per_req = ulong(n_chunks) * ulong(n_tiles) * 32ul * 130ul;
    device const float* part = static_cast<device const float*>(a.part) + ulong(req) * part_per_req;
    device float* ao_out = static_cast<device float*>(a.ao_out);
    device char* xq = static_cast<device char*>(a.xq_out);
    device float* xd = static_cast<device float*>(a.xd_out);
    device half* xh = static_cast<device half*>(a.xh_out);

    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) {
        M = max(M, part[((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(q_loc)) * 130ul]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        device const float* p = part + ((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(q_loc)) * 130ul;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2u + d], w, o);
    }
    const float val = L > 0.0f ? (o / L) : 0.0f;
    const int qh = kvh * gqa + g;
    const int grow = req * n_blk + row;
    const ulong out_idx = (ulong(grow) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(d);
    if (ao_out != nullptr) ao_out[out_idx] = val;
    if (xh != nullptr) xh[out_idx] = half(clamp(val, -kHalfMax, kHalfMax));
    if (xq != nullptr) {
        const int hq = n_heads * kHd;
        const float amax = simd_max(fabs(val));
        const float d_sc = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qv = clamp(int(rint(val * inv_d)), -127, 127);
        const int blk = qh * (kHd >> 5) + int(d >> 5u);
        xq[ulong(grow) * ulong(hq) + ulong(blk) * 32ul + ulong(d & 31u)] = char(qv);
        if ((d & 31u) == 0u) xd[ulong(grow) * ulong(hq >> 5) + ulong(blk)] = d_sc;
    }
}
