// metal/src/poly/muse_attn_q8_v3_msl.hpp - Companion Apple10 Metal 4 MPP Q8_0 Dev-Q
// Attention MSL kernels (Gate 0 dual-host winners only: V3_64x32_16k for Apple10 Pro 64G+
// and V1_64x64_prefetch_v for Apple10 Ultra 96G+, head_dim == 128).
//
// Kept separate from attn_q8_mpp_msl.hpp and muse_attn_batch_a10_msl.hpp so unmeasured tiers,
// AUTOTUNE=0, and FORCE_M3=1 remain 100% byte-identical and compile 0 pipelines from this unit.
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY guards.
// Apple10 Metal 4 safety: M_SG == 16 != 32 (A10U-L133), <= 2 accs/SG (A10U-L108),
// TG-uniform barriers around shared TGSM writes (A10U-L55).
#pragma once

namespace strata::poly::metal_detail {

inline constexpr const char* kMuseAttnQ8V3LibName = "poly_muse_attn_q8_v3";

inline constexpr const char* kMuseAttnQ8V3MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct AttnQ8MppArgs {
    device const void* q;
    device const void* k_codes;
    device const void* k_scales;
    device const void* v_codes;
    device const void* v_scales;
    device const void* at;
    device void*       out;
    device void*       part_o;
    device void*       part_m;
    device void*       part_l;
    device const void* d_tree16;
    long               pos0;
    int                rows;
    int                n_head;
    int                n_kv;
    int                window;
    int                ring;
    int                n_splits;
    float              scale;
    int                q_stride_m;
};
static_assert(sizeof(AttnQ8MppArgs) == 128, "AttnQ8MppArgs size mismatch");

struct MuseCowPfxArgs {
    device const void* q;
    device const void* pfx_k;
    device const void* pfx_ks;
    device const void* pfx_v;
    device const void* pfx_vs;
    device void*       part_o;
    device void*       part_m;
    device void*       part_l;
    int                group_src_rows[256];
    int                group_part_rows[256];
    int                group_rows;
    int                pfx_len;
    int                n_head;
    int                n_kv;
    int                n_splits;
    int                part_stride;
    int                q_stride_m;
    float              scale;
};
static_assert(sizeof(MuseCowPfxArgs) == 2144, "MuseCowPfxArgs size mismatch");

template <int K_TILE>
inline ulong q8_v3_phys_offset(long k_sub, long k_sub_slot, int c, int ring, int n_kv, int kvh, int d) {
    long cell;
    if (ring > 0) {
        if (ring >= K_TILE) {
            cell = k_sub_slot + long(c);
            if (cell >= long(ring)) cell -= long(ring);
        } else {
            cell = (k_sub + long(c)) % long(ring);
        }
    } else {
        cell = k_sub + long(c);
    }
    return (ulong(cell) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(d);
}

// =================================================================================================
// Kernel 1a: V3_64x32_16k Solo Dev-Q Q8_0 MPP Attention (Apple10 Pro 64G+ winner).
// Exact 16,384 B (16.0 KiB) TGSM -> 2 TGs/core on Apple10 Pro, 4 TG barriers/K=32, non-aliased
// sKV (8 KiB) + SG-private sSP[4] (8 KiB), 4x per-SG independent matmul2d (M_SG=16, TPR=2, KPT=16).
// Supports dynamic `at`, causal + SWA (`window`/`ring`), Tree16 (`d_tree16`), split-K & direct-out.
// Grid: {n_q_tiles, n_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void poly_attention_128_q8_mpp_q64_k32_16k_devq(constant AttnQ8MppArgs& a [[buffer(0)]],
                                                       uint3 tg [[threadgroup_position_in_grid]],
                                                       ushort tid [[thread_index_in_threadgroup]],
                                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE         = 64;
    constexpr int K_TILE         = 32;
    constexpr int kHd            = 128;
    constexpr int M_SG           = 16;  // Q_TILE / 4
    constexpr int TPR            = 2;   // 32 / M_SG
    constexpr int KPT            = 16;  // K_TILE / TPR
    constexpr int kChunks        = 2;   // (K_TILE * 8) / 128
    constexpr int kKvU4          = (K_TILE * kHd * 2) / 16;  // 512 uint4 = 8,192 B
    constexpr int kSpFloatsPerSg = M_SG * K_TILE;            // 512 floats = 2,048 B/SG
    constexpr int kTotalTgsm     = (K_TILE * kHd * 2) + 4 * kSpFloatsPerSg * 4;
    static_assert(kTotalTgsm == 16384, "V3_64x32_16k TGSM must stay exact 16 KiB");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    alignas(16) threadgroup float s_sp_raw[4][kSpFloatsPerSg];

    threadgroup half*  sKV     = reinterpret_cast<threadgroup half*>(s_kv_raw);
    threadgroup float* sS_sg   = s_sp_raw[sg];
    threadgroup half*  sP_sg   = reinterpret_cast<threadgroup half*>(s_sp_raw[sg]);
    threadgroup float* sFac_sg = s_sp_raw[sg] + (kSpFloatsPerSg / 2);

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pos0 = (a.at != nullptr) ? (*static_cast<device const long*>(a.at)) : a.pos0;
    const bool has_tree = (a.d_tree16 != nullptr);
    device const uchar*  tree_depth = has_tree ? (static_cast<device const uchar*>(a.d_tree16) + 24ul) : nullptr;
    device const ushort* tree_mask  = has_tree ? reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.d_tree16) + 56ul) : nullptr;

    const int  r_first   = gr0 / gqa;
    const int  r_last    = (gr0 + n_q - 1) / gqa;
    const long tile_lo   = (a.window > 0)
                               ? max(0L, pos0 + (has_tree ? 0L : long(r_first)) - long(a.window) + 1L)
                               : 0L;
    const long tile_hi   = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = tile_lo + b_begin * long(K_TILE);
    const long k_end     = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (n_splits > 1) {
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g   = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr = it >> 5;
                const int d4 = it & 31;
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g   = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    const int q_sg0  = gr0 + int(sg) * M_SG;
    const int n_q_sg = clamp(m_tot - q_sg0, 0, M_SG);

    device half* q_h_sg = static_cast<device half*>(const_cast<device void*>(a.q)) +
                          (ulong(kvh) * ulong(a.q_stride_m) + ulong(q_sg0)) * 128ul;
    tensor<device half,       dextents<int32_t, 2>, tensor_inline> tQ_sg(q_h_sg, dextents<int32_t, 2>(kHd, M_SG));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV,      dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS_sg(sS_sg,  dextents<int32_t, 2>(K_TILE, M_SG));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP_sg(sP_sg,  dextents<int32_t, 2>(K_TILE, M_SG));

    constexpr auto dS = matmul2d_descriptor(M_SG, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tP_sg)>;
    auto mV0_init    = tKV.slice(0, 0);
    using VSliceType = __tensor_ops_detail::__remove_addrspace_t<decltype(mV0_init)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VSliceType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VSliceType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            tot0[i] = 0.0f;
            tot1[i] = 0.0f;
        }
    }

    const int    qi_l      = int(lane) / TPR;
    const int    j         = int(lane) % TPR;
    const int    s_base    = qi_l * K_TILE;
    const bool   row_valid = (qi_l < n_q_sg);
    const int    qi_row    = row_valid ? ((q_sg0 + qi_l) / gqa) : 0;
    const long   q_depth   = has_tree ? long(tree_depth[qi_row]) : long(qi_row);
    const ushort q_tmask   = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long   lo_q      = (a.window > 0) ? max(0L, pos0 + q_depth - long(a.window) + 1L) : 0L;
    const long   hi_q      = pos0 + long(qi_row);
    const long   lo_max    = (a.window > 0)
                                 ? max(0L, pos0 + long(has_tree ? (a.rows - 1) : r_last) - long(a.window) + 1L)
                                 : 0L;
    const long   hi_min    = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const char* kc_ptr = static_cast<device const char*>(a.k_codes);
    device const half* ks_ptr = static_cast<device const half*>(a.k_scales);
    device const char* vc_ptr = static_cast<device const char*>(a.v_codes);
    device const half* vs_ptr = static_cast<device const half*>(a.v_scales);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : k_begin;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        // 1. Cooperatively load & dequantize Q8_0 K[32, 128] into sKV.
        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = q8_v3_phys_offset<K_TILE>(k_sub, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                addr_reg[p] = at;
                const half  hsc   = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        // 2. Per-SG Score GEMM S_sg[16, 32] = Q_sg @ K^T + Q8_0 V DRAM prefetch.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
        {
            auto s_coop = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ_sg, tKV, s_coop);
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                if (c < nc) {
                    const ulong at = addr_reg[p];
                    vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                    vs_reg[p] = vs_ptr[at >> 5];
                } else {
                    vc_reg[p] = uint4(0u);
                    vs_reg[p] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2 (all SGs done reading sKV + A10U-L55)
            s_coop.store(tS_sg);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Single-pass SG-private online softmax (0 cross-SG sync; sc_loc[16] in registers).
        float sc_loc[KPT];
        float m_blk = -INFINITY;
        if (row_valid) {
            if (full_block) {
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
                    const float v = sS_sg[s_base + c];
                    sc_loc[k] = v;
                    m_blk = max(m_blk, v);
                }
            } else {
                const int c1 = int(clamp(lo_q - k_sub, 0L, long(nc)));
                const int c2 = int(clamp(hi_q - k_sub + 1L, 0L, long(nc)));
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
                    float v = -INFINITY;
                    bool ok = (c >= c1 && c < c2);
                    if (ok && has_tree) {
                        const long k_pos = k_sub + long(c);
                        if (k_pos >= pos0) {
                            const uint k_idx = uint(k_pos - pos0);
                            ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                                 (a.window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
                        }
                    }
                    if (ok) v = sS_sg[s_base + c];
                    sc_loc[k] = v;
                    m_blk = max(m_blk, v);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < KPT; ++k) sc_loc[k] = -INFINITY;
        }
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1u));

        const bool  has_valid  = row_valid && (m_blk != -INFINITY);
        const float m_old      = m_run;
        const float m_new      = has_valid ? max(m_old, m_blk) : m_old;
        const float corr       = (!has_valid) ? 1.0f
                               : ((m_old == -INFINITY) ? 0.0f
                               : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new)));
        const bool  any_chg_sg = simd_any(has_valid && (corr != 1.0f));

        simdgroup_barrier(mem_flags::mem_threadgroup);

        float l_part = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < KPT; ++k) {
            const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
            const float v = sc_loc[k];
            const float e = (has_valid && v != -INFINITY) ? metal::fast::exp2(v - m_new) : 0.0f;
            l_part += e;
            sP_sg[s_base + c] = half(e);
        }
        l_part += simd_shuffle_xor(l_part, 1u);

        if (has_valid) {
            m_run = m_new;
            l_run = l_run * corr + l_part;
        }
        if (j == 0) sFac_sg[qi_l] = row_valid ? corr : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Cooperatively dequantize prefetched Q8_0 V into sKV + SG-private accumulator rescale.
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const uint4 raw16 = vc_reg[p];
                const half  hsc   = vs_reg[p];
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        if (k_sub > k_begin && any_chg_sg) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const float f = sFac_sg[tot0.get_multidimensional_index(i)[1]];
                    tot0[i] *= f;
                    tot1[i] *= f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // 5. Per-SG Output GEMM O_sg += P_sg @ V (2 half-width accumulators, N_ACC=2 < 4).
        auto mV0 = tKV.slice(0,  0);
        auto mV1 = tKV.slice(64, 0);
        opO.run(tP_sg, mV0, tot0);
        opO.run(tP_sg, mV1, tot1);

        if (a.ring >= K_TILE) {
            k_sub_slot += long(K_TILE);
            if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
        }
        if (k_sub + long(K_TILE) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4 (skipped on last tile)
        }
    }

    if (n_splits > 1) {
        if (j == 0 && row_valid) {
            const int gr     = q_sg0 + qi_l;
            const int q_row  = gr / gqa;
            const int q_g    = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
            part_l[slot] = l_run;
        }
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr     = q_sg0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                    const ulong base = slot * 128ul;
                    part_o[base + ulong(ix[0])]        = tot0[i];
                    part_o[base + 64ul + ulong(ix[0])] = tot1[i];
                }
            }
        }
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) sFac_sg[qi_l] = (row_valid && l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
            if (tot0.is_valid_element(i)) {
                const auto ix = tot0.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q_sg) {
                    const int gr     = q_sg0 + rr;
                    const int q_row  = gr / gqa;
                    const int q_g    = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const float inv_l = sFac_sg[rr];
                    const ulong base  = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul;
                    out[base + ulong(ix[0])]        = tot0[i] * inv_l;
                    out[base + 64ul + ulong(ix[0])] = tot1[i] * inv_l;
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 1b: V3_64x32_16k CoW Shared-Prefix Dev-Q Q8_0 MPP Attention (Apple10 Pro 64G+ winner).
// Exact 16,384 B (16.0 KiB) TGSM -> 2 TGs/core, 4 TG barriers/K=32, non-causal [0, pfx_len),
// scatters split partials to a.group_part_rows[g] with stride a.part_stride.
// Grid: {n_q_tiles, n_pfx_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void muse_cow_pfx_q8_q64_k32_16k_devq(constant MuseCowPfxArgs& a [[buffer(0)]],
                                             uint3 tg [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE         = 64;
    constexpr int K_TILE         = 32;
    constexpr int kHd            = 128;
    constexpr int M_SG           = 16;
    constexpr int TPR            = 2;
    constexpr int KPT            = 16;
    constexpr int kChunks        = 2;
    constexpr int kKvU4          = (K_TILE * kHd * 2) / 16;  // 8,192 B
    constexpr int kSpFloatsPerSg = M_SG * K_TILE;            // 2,048 B/SG
    constexpr int kTotalTgsm     = (K_TILE * kHd * 2) + 4 * kSpFloatsPerSg * 4;
    static_assert(kTotalTgsm == 16384, "V3_64x32_16k CoW TGSM must stay exact 16 KiB");

    alignas(16) threadgroup uint4 s_kv_raw[kKvU4];
    alignas(16) threadgroup float s_sp_raw[4][kSpFloatsPerSg];

    threadgroup half*  sKV     = reinterpret_cast<threadgroup half*>(s_kv_raw);
    threadgroup float* sS_sg   = s_sp_raw[sg];
    threadgroup half*  sP_sg   = reinterpret_cast<threadgroup half*>(s_sp_raw[sg]);
    threadgroup float* sFac_sg = s_sp_raw[sg] + (kSpFloatsPerSg / 2);

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.group_rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pfx_len   = long(a.pfx_len);
    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (pfx_len + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = b_begin * long(K_TILE);
    const long k_end     = min(pfx_len, b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);

    if (k_begin >= k_end) {
        for (int rr = int(tid); rr < n_q; rr += 128) {
            const int gr       = gr0 + rr;
            const int g        = gr / gqa;
            const int q_g      = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head   = kvh * gqa + q_g;
            const ulong slot   =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    const int q_sg0  = gr0 + int(sg) * M_SG;
    const int n_q_sg = clamp(m_tot - q_sg0, 0, M_SG);

    device half* q_h_sg = static_cast<device half*>(const_cast<device void*>(a.q)) +
                          (ulong(kvh) * ulong(a.q_stride_m) + ulong(q_sg0)) * 128ul;
    tensor<device half,       dextents<int32_t, 2>, tensor_inline> tQ_sg(q_h_sg, dextents<int32_t, 2>(kHd, M_SG));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV,      dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS_sg(sS_sg,  dextents<int32_t, 2>(K_TILE, M_SG));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP_sg(sP_sg,  dextents<int32_t, 2>(K_TILE, M_SG));

    constexpr auto dS = matmul2d_descriptor(M_SG, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(M_SG, 64, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    using QType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ_sg)>;
    using KType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType      = __tensor_ops_detail::__remove_addrspace_t<decltype(tP_sg)>;
    auto mV0_init    = tKV.slice(0, 0);
    using VSliceType = __tensor_ops_detail::__remove_addrspace_t<decltype(mV0_init)>;

    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VSliceType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VSliceType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            tot0[i] = 0.0f;
            tot1[i] = 0.0f;
        }
    }

    const int  qi_l      = int(lane) / TPR;
    const int  j         = int(lane) % TPR;
    const int  s_base    = qi_l * K_TILE;
    const bool row_valid = (qi_l < n_q_sg);

    device const char* kc_ptr = static_cast<device const char*>(a.pfx_k);
    device const half* ks_ptr = static_cast<device const half*>(a.pfx_ks);
    device const char* vc_ptr = static_cast<device const char*>(a.pfx_v);
    device const half* vs_ptr = static_cast<device const half*>(a.pfx_vs);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE);

        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = (ulong(k_sub + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                addr_reg[p] = at;
                const half  hsc   = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
        {
            auto s_coop = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ_sg, tKV, s_coop);
#pragma clang loop unroll(full)
            for (int p = 0; p < kChunks; ++p) {
                const int it = p * 128 + int(tid);
                const int c  = it >> 3;
                if (c < nc) {
                    const ulong at = addr_reg[p];
                    vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                    vs_reg[p] = vs_ptr[at >> 5];
                } else {
                    vc_reg[p] = uint4(0u);
                    vs_reg[p] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2
            s_coop.store(tS_sg);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sc_loc[KPT];
        float m_blk = -INFINITY;
        if (row_valid) {
            if (full_block) {
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
                    const float v = sS_sg[s_base + c];
                    sc_loc[k] = v;
                    m_blk = max(m_blk, v);
                }
            } else {
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
                    const float v = (c < nc) ? sS_sg[s_base + c] : -INFINITY;
                    sc_loc[k] = v;
                    m_blk = max(m_blk, v);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < KPT; ++k) sc_loc[k] = -INFINITY;
        }
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 1u));

        const bool  has_valid  = row_valid && (m_blk != -INFINITY);
        const float m_old      = m_run;
        const float m_new      = has_valid ? max(m_old, m_blk) : m_old;
        const float corr       = (!has_valid) ? 1.0f
                               : ((m_old == -INFINITY) ? 0.0f
                               : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new)));
        const bool  any_chg_sg = simd_any(has_valid && (corr != 1.0f));

        simdgroup_barrier(mem_flags::mem_threadgroup);

        float l_part = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < KPT; ++k) {
            const int c = (((k + qi_l) & (KPT - 1)) * TPR) + j;
            const float v = sc_loc[k];
            const float e = (has_valid && v != -INFINITY) ? metal::fast::exp2(v - m_new) : 0.0f;
            l_part += e;
            sP_sg[s_base + c] = half(e);
        }
        l_part += simd_shuffle_xor(l_part, 1u);

        if (has_valid) {
            m_run = m_new;
            l_run = l_run * corr + l_part;
        }
        if (j == 0) sFac_sg[qi_l] = row_valid ? corr : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const uint4 raw16 = vc_reg[p];
                const half  hsc   = vs_reg[p];
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        if (k_sub > k_begin && any_chg_sg) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
                if (tot0.is_valid_element(i)) {
                    const float f = sFac_sg[tot0.get_multidimensional_index(i)[1]];
                    tot0[i] *= f;
                    tot1[i] *= f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        auto mV0 = tKV.slice(0,  0);
        auto mV1 = tKV.slice(64, 0);
        opO.run(tP_sg, mV0, tot0);
        opO.run(tP_sg, mV1, tot1);

        if (k_sub + long(K_TILE) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4 (skipped on last tile)
        }
    }

    if (j == 0 && row_valid) {
        const int gr       = q_sg0 + qi_l;
        const int g        = gr / gqa;
        const int q_g      = gr - g * gqa;
        const int part_row = a.group_part_rows[g];
        const int q_head   = kvh * gqa + q_g;
        const ulong slot   =
            (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
        part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
        part_l[slot] = l_run;
    }
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i) {
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int rr = int(ix[1]);
            if (rr < n_q_sg) {
                const int gr       = q_sg0 + rr;
                const int g        = gr / gqa;
                const int q_g      = gr - g * gqa;
                const int part_row = a.group_part_rows[g];
                const int q_head   = kvh * gqa + q_g;
                const ulong slot   =
                    (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
                const ulong base = slot * 128ul;
                part_o[base + ulong(ix[0])]        = tot0[i];
                part_o[base + 64ul + ulong(ix[0])] = tot1[i];
            }
        }
    }
}

// =================================================================================================
// Kernel 2a: V1_64x64_prefetch_v Solo Dev-Q Q8_0 MPP Attention (Apple10 Ultra 96G+ winner).
// 64x64 cooperative 4-SG with hoisted tQ, Q8_0 V DRAM prefetch before softmax, pre-Bar-5
// accumulator rescale, and conditional loop-end barrier (24,848 B TGSM).
// Supports dynamic `at`, causal + SWA (`window`/`ring`), Tree16 (`d_tree16`), split-K & direct-out.
// Grid: {n_q_tiles, n_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void poly_attention_128_q8_mpp_q64_k64_devq_pv(constant AttnQ8MppArgs& a [[buffer(0)]],
                                                      uint3 tg [[threadgroup_position_in_grid]],
                                                      ushort tid [[thread_index_in_threadgroup]],
                                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE  = 64;
    constexpr int K_TILE  = 64;
    constexpr int kHd     = 128;
    constexpr int kChunks = 4;   // (64 * 8) / 128
    constexpr int TPR     = 2;   // 128 / 64
    constexpr int KPT     = 32;  // 64 / 2
    constexpr int kTgsm   = (K_TILE * kHd * 2) + (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsm == 24848, "V1_64x64_prefetch_v TGSM mismatch");

    alignas(16) threadgroup uint4 s_raw[(K_TILE * kHd * 2) / 16];      // 16 KiB (sKV | sS)
    alignas(16) threadgroup uint4 s_p_raw[(Q_TILE * K_TILE * 2) / 16]; // 8 KiB (sP)
    threadgroup float s_fac[Q_TILE];                                   // 256 B
    threadgroup uint  sg_changed[4];                                   // 16 B

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(s_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(s_p_raw);

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pos0 = (a.at != nullptr) ? (*static_cast<device const long*>(a.at)) : a.pos0;
    const bool has_tree = (a.d_tree16 != nullptr);
    device const uchar*  tree_depth = has_tree ? (static_cast<device const uchar*>(a.d_tree16) + 24ul) : nullptr;
    device const ushort* tree_mask  = has_tree ? reinterpret_cast<device const ushort*>(
        static_cast<device const uchar*>(a.d_tree16) + 56ul) : nullptr;

    const int  r_first   = gr0 / gqa;
    const int  r_last    = (gr0 + n_q - 1) / gqa;
    const long tile_lo   = (a.window > 0)
                               ? max(0L, pos0 + (has_tree ? 0L : long(r_first)) - long(a.window) + 1L)
                               : 0L;
    const long tile_hi   = pos0 + long(r_last);
    const long tile_keys = max(0L, tile_hi - tile_lo + 1L);

    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (tile_keys + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = tile_lo + b_begin * long(K_TILE);
    const long k_end     = min(tile_hi + 1L, tile_lo + b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);
    device float* out    = static_cast<device float*>(a.out);

    if (k_begin >= k_end) {
        if (n_splits > 1) {
            for (int rr = int(tid); rr < n_q; rr += 128) {
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g   = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
        } else {
            for (int it = int(tid); it < n_q * 32; it += 128) {
                const int rr = it >> 5;
                const int d4 = it & 31;
                const int gr = gr0 + rr;
                const int q_row = gr / gqa;
                const int q_g   = gr - q_row * gqa;
                const int q_head = kvh * gqa + q_g;
                reinterpret_cast<device float4*>(
                    out + (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul)[d4] = float4(0.0f);
            }
        }
        return;
    }

    device half* q_tile_ptr = static_cast<device half*>(const_cast<device void*>(a.q)) +
                              (ulong(kvh) * ulong(a.q_stride_m) + ulong(gr0)) * 128ul;
    tensor<device half,       dextents<int32_t, 2>, tensor_inline> tQ(q_tile_ptr, dextents<int32_t, 2>(kHd, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV,       dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,         dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,         dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int    qi      = int(tid) / TPR;
    const int    j       = int(tid) % TPR;
    const int    s_base  = qi * K_TILE;
    const int    qi_row  = (qi < n_q) ? ((gr0 + qi) / gqa) : 0;
    const long   q_depth = has_tree ? long(tree_depth[qi_row]) : long(qi_row);
    const ushort q_tmask = has_tree ? tree_mask[qi_row] : ushort(0xffffu);
    const long   lo_q    = (a.window > 0) ? max(0L, pos0 + q_depth - long(a.window) + 1L) : 0L;
    const long   hi_q    = pos0 + long(qi_row);
    const long   lo_max  = (a.window > 0)
                               ? max(0L, pos0 + long(has_tree ? (a.rows - 1) : r_last) - long(a.window) + 1L)
                               : 0L;
    const long   hi_min  = has_tree ? (pos0 - 1L) : (pos0 + long(r_first));

    device const char* kc_ptr = static_cast<device const char*>(a.k_codes);
    device const half* ks_ptr = static_cast<device const half*>(a.k_scales);
    device const char* vc_ptr = static_cast<device const char*>(a.v_codes);
    device const half* vs_ptr = static_cast<device const half*>(a.v_scales);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    long k_sub_slot = (a.ring > 0) ? (k_begin % long(a.ring)) : k_begin;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE) && (k_sub >= lo_max) && (k_sub + long(K_TILE) - 1L <= hi_min);

        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = q8_v3_phys_offset<K_TILE>(k_sub, k_sub_slot, c, a.ring, a.n_kv, kvh, d);
                addr_reg[p] = at;
                const half  hsc   = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        {
            auto s_tile = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2 (A10U-L55 + sS/sKV alias)
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        // Prefetch Q8_0 V into registers before softmax exp2 so DRAM latency hides behind ALU.
        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            if (c < nc) {
                const ulong at = addr_reg[p];
                vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                vs_reg[p] = vs_ptr[at >> 5];
            } else {
                vc_reg[p] = uint4(0u);
                vs_reg[p] = half(0.0h);
            }
        }

        bool changed = false;
        if (qi < n_q) {
            if (full_block) {
                float m_tile = -INFINITY;
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    m_tile = max(m_tile, sS[s_base + c]);
                }
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        sP[s_base + c] = half(0.0h);
                    }
                    if (j == 0) s_fac[qi] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_tile);
                    const float corr  = (m_old == -INFINITY) ? 0.0f
                                      : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                    changed = (corr != 1.0f);
                    float l_part = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        const float e = metal::fast::exp2(sS[s_base + c] - m_new);
                        l_part += e;
                        sP[s_base + c] = half(e);
                    }
                    l_part += simd_shuffle_xor(l_part, 1u);
                    m_run = m_new;
                    l_run = l_run * corr + l_part;
                    if (j == 0) s_fac[qi] = corr;
                }
            } else {
                const int c1 = int(clamp(lo_q - k_sub, 0L, long(nc)));
                const int c2 = int(clamp(hi_q - k_sub + 1L, 0L, long(nc)));
                if (c1 >= c2) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        sP[s_base + c] = half(0.0h);
                    }
                    if (j == 0) s_fac[qi] = 1.0f;
                } else {
                    float m_tile = -INFINITY;
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        bool ok = (c >= c1 && c < c2);
                        if (ok && has_tree) {
                            const long k_pos = k_sub + long(c);
                            if (k_pos >= pos0) {
                                const uint k_idx = uint(k_pos - pos0);
                                ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                                     (a.window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
                            }
                        }
                        if (ok) m_tile = max(m_tile, sS[s_base + c]);
                    }
                    m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                    if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < KPT; ++k) {
                            const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                            sP[s_base + c] = half(0.0h);
                        }
                        if (j == 0) s_fac[qi] = 1.0f;
                    } else {
                        const float m_old = m_run;
                        const float m_new = max(m_old, m_tile);
                        const float corr  = (m_old == -INFINITY) ? 0.0f
                                          : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                        changed = (corr != 1.0f);
                        float l_part = 0.0f;
#pragma clang loop unroll(full)
                        for (int k = 0; k < KPT; ++k) {
                            const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                            float e = 0.0f;
                            bool ok = (c >= c1 && c < c2);
                            if (ok && has_tree) {
                                const long k_pos = k_sub + long(c);
                                if (k_pos >= pos0) {
                                    const uint k_idx = uint(k_pos - pos0);
                                    ok = (((q_tmask >> k_idx) & 1u) != 0u) &&
                                         (a.window <= 0 || (pos0 + long(tree_depth[k_idx]) >= lo_q));
                                }
                            }
                            if (ok) {
                                e = metal::fast::exp2(sS[s_base + c] - m_new);
                                l_part += e;
                            }
                            sP[s_base + c] = half(e);
                        }
                        l_part += simd_shuffle_xor(l_part, 1u);
                        m_run = m_new;
                        l_run = l_run * corr + l_part;
                        if (j == 0) s_fac[qi] = corr;
                    }
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < KPT; ++k) {
                const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                sP[s_base + c] = half(0.0h);
            }
            if (j == 0) s_fac[qi] = 0.0f;
        }
        const uint any_sg = simd_any(changed) ? 1u : 0u;
        if (lane == 0u) sg_changed[sg] = any_sg;

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4 (sS aliases sKV)

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const uint4 raw16 = vc_reg[p];
                const half  hsc   = vs_reg[p];
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 5

        opO.run(tP, tKV, tot);

        if (a.ring >= K_TILE) {
            k_sub_slot += long(K_TILE);
            if (k_sub_slot >= long(a.ring)) k_sub_slot -= long(a.ring);
        }
        if (k_sub + long(K_TILE) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 6 (skipped on last tile)
        }
    }

    if (n_splits > 1) {
        if (j == 0 && qi < n_q) {
            const int gr = gr0 + qi;
            const int q_row = gr / gqa;
            const int q_g   = gr - q_row * gqa;
            const int q_head = kvh * gqa + q_g;
            const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
            part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
            part_l[slot] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g   = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    const ulong slot = (ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * ulong(n_splits) + ulong(split_id);
                    part_o[slot * 128ul + ulong(ix[0])] = tot[i];
                }
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0 && qi < n_q) {
            s_fac[qi] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                const int rr = int(ix[1]);
                if (rr < n_q) {
                    const int gr = gr0 + rr;
                    const int q_row = gr / gqa;
                    const int q_g   = gr - q_row * gqa;
                    const int q_head = kvh * gqa + q_g;
                    out[(ulong(q_row) * ulong(a.n_head) + ulong(q_head)) * 128ul + ulong(ix[0])] =
                        tot[i] * s_fac[rr];
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 2b: V1_64x64_prefetch_v CoW Shared-Prefix Dev-Q Q8_0 MPP Attention (Apple10 Ultra winner).
// Hoisted tQ, Q8_0 V DRAM prefetch before softmax, pre-Bar-5 accumulator rescale, conditional
// loop-end barrier (24,848 B TGSM), scatters partials to a.group_part_rows[g] with a.part_stride.
// Grid: {n_q_tiles, n_pfx_splits, n_kv}, Threads: 128 (4 SGs).
// =================================================================================================
kernel void muse_cow_pfx_q8_q64_k64_devq_v1(constant MuseCowPfxArgs& a [[buffer(0)]],
                                            uint3 tg [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int Q_TILE  = 64;
    constexpr int K_TILE  = 64;
    constexpr int kHd     = 128;
    constexpr int kChunks = 4;
    constexpr int TPR     = 2;
    constexpr int KPT     = 32;
    constexpr int kTgsm   = (K_TILE * kHd * 2) + (Q_TILE * K_TILE * 2) + (Q_TILE * 4) + 16;
    static_assert(kTgsm == 24848, "V1_64x64_prefetch_v CoW TGSM mismatch");

    alignas(16) threadgroup uint4 s_raw[(K_TILE * kHd * 2) / 16];      // 16 KiB (sKV | sS)
    alignas(16) threadgroup uint4 s_p_raw[(Q_TILE * K_TILE * 2) / 16]; // 8 KiB (sP)
    threadgroup float s_fac[Q_TILE];                                   // 256 B
    threadgroup uint  sg_changed[4];                                   // 16 B

    threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup float* sS  = reinterpret_cast<threadgroup float*>(s_raw);
    threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(s_p_raw);

    const int qt       = int(tg.x);
    const int split_id = int(tg.y);
    const int kvh      = int(tg.z);
    const int gqa      = a.n_head / a.n_kv;
    const int m_tot    = a.group_rows * gqa;
    const int gr0      = qt * Q_TILE;
    const int n_q      = min(Q_TILE, m_tot - gr0);
    if (n_q <= 0) return;

    const long pfx_len   = long(a.pfx_len);
    const int  n_splits  = max(a.n_splits, 1);
    const long n_kblocks = (pfx_len + long(K_TILE) - 1L) / long(K_TILE);
    const long q_blk     = n_kblocks / long(n_splits);
    const long r_blk     = n_kblocks % long(n_splits);
    const long b_begin   = long(split_id) * q_blk + min(long(split_id), r_blk);
    const long b_end     = b_begin + q_blk + (long(split_id) < r_blk ? 1L : 0L);
    const long k_begin   = b_begin * long(K_TILE);
    const long k_end     = min(pfx_len, b_end * long(K_TILE));

    device float* part_o = static_cast<device float*>(a.part_o);
    device float* part_m = static_cast<device float*>(a.part_m);
    device float* part_l = static_cast<device float*>(a.part_l);

    if (k_begin >= k_end) {
        for (int rr = int(tid); rr < n_q; rr += 128) {
            const int gr       = gr0 + rr;
            const int g        = gr / gqa;
            const int q_g      = gr - g * gqa;
            const int part_row = a.group_part_rows[g];
            const int q_head   = kvh * gqa + q_g;
            const ulong slot   =
                (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        return;
    }

    device half* q_tile_ptr = static_cast<device half*>(const_cast<device void*>(a.q)) +
                              (ulong(kvh) * ulong(a.q_stride_m) + ulong(gr0)) * 128ul;
    tensor<device half,       dextents<int32_t, 2>, tensor_inline> tQ(q_tile_ptr, dextents<int32_t, 2>(kHd, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tKV(sKV,       dextents<int32_t, 2>(kHd, K_TILE));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS,         dextents<int32_t, 2>(K_TILE, Q_TILE));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tP(sP,         dextents<int32_t, 2>(K_TILE, Q_TILE));

    constexpr auto dS = matmul2d_descriptor(Q_TILE, K_TILE, kHd, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(Q_TILE, kHd, K_TILE, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;

    using QType = __tensor_ops_detail::__remove_addrspace_t<decltype(tQ)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tKV)>;
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tP)>;
    auto tot = opO.template get_destination_cooperative_tensor<PType, KType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int qi     = int(tid) / TPR;
    const int j      = int(tid) % TPR;
    const int s_base = qi * K_TILE;

    device const char* kc_ptr = static_cast<device const char*>(a.pfx_k);
    device const half* ks_ptr = static_cast<device const half*>(a.pfx_ks);
    device const char* vc_ptr = static_cast<device const char*>(a.pfx_v);
    device const half* vs_ptr = static_cast<device const half*>(a.pfx_vs);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (long k_sub = k_begin; k_sub < k_end; k_sub += long(K_TILE)) {
        const int  nc         = int(min(long(K_TILE), k_end - k_sub));
        const bool full_block = (nc == K_TILE);

        ulong addr_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const ulong at = (ulong(k_sub + long(c)) * ulong(a.n_kv) + ulong(kvh)) * 128ul + ulong(d);
                addr_reg[p] = at;
                const half  hsc   = ks_ptr[at >> 5];
                const uint4 raw16 = *reinterpret_cast<device const uint4*>(kc_ptr + at);
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                addr_reg[p] = 0ul;
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 1

        {
            auto s_tile = opS.template get_destination_cooperative_tensor<QType, KType, float>();
            opS.run(tQ, tKV, s_tile);
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 2
            s_tile.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 3

        uint4 vc_reg[kChunks];
        half  vs_reg[kChunks];
#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            if (c < nc) {
                const ulong at = addr_reg[p];
                vc_reg[p] = *reinterpret_cast<device const uint4*>(vc_ptr + at);
                vs_reg[p] = vs_ptr[at >> 5];
            } else {
                vc_reg[p] = uint4(0u);
                vs_reg[p] = half(0.0h);
            }
        }

        bool changed = false;
        if (qi < n_q) {
            if (full_block) {
                float m_tile = -INFINITY;
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    m_tile = max(m_tile, sS[s_base + c]);
                }
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        sP[s_base + c] = half(0.0h);
                    }
                    if (j == 0) s_fac[qi] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_tile);
                    const float corr  = (m_old == -INFINITY) ? 0.0f
                                      : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                    changed = (corr != 1.0f);
                    float l_part = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        const float e = metal::fast::exp2(sS[s_base + c] - m_new);
                        l_part += e;
                        sP[s_base + c] = half(e);
                    }
                    l_part += simd_shuffle_xor(l_part, 1u);
                    m_run = m_new;
                    l_run = l_run * corr + l_part;
                    if (j == 0) s_fac[qi] = corr;
                }
            } else {
                float m_tile = -INFINITY;
#pragma clang loop unroll(full)
                for (int k = 0; k < KPT; ++k) {
                    const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                    if (c < nc) m_tile = max(m_tile, sS[s_base + c]);
                }
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                if (m_tile == -INFINITY) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        sP[s_base + c] = half(0.0h);
                    }
                    if (j == 0) s_fac[qi] = 1.0f;
                } else {
                    const float m_old = m_run;
                    const float m_new = max(m_old, m_tile);
                    const float corr  = (m_old == -INFINITY) ? 0.0f
                                      : ((m_new == m_old) ? 1.0f : metal::fast::exp2(m_old - m_new));
                    changed = (corr != 1.0f);
                    float l_part = 0.0f;
#pragma clang loop unroll(full)
                    for (int k = 0; k < KPT; ++k) {
                        const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                        float e = 0.0f;
                        if (c < nc) {
                            e = metal::fast::exp2(sS[s_base + c] - m_new);
                            l_part += e;
                        }
                        sP[s_base + c] = half(e);
                    }
                    l_part += simd_shuffle_xor(l_part, 1u);
                    m_run = m_new;
                    l_run = l_run * corr + l_part;
                    if (j == 0) s_fac[qi] = corr;
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < KPT; ++k) {
                const int c = (((k + qi) & (KPT - 1)) * TPR) + j;
                sP[s_base + c] = half(0.0h);
            }
            if (j == 0) s_fac[qi] = 0.0f;
        }
        const uint any_sg = simd_any(changed) ? 1u : 0u;
        if (lane == 0u) sg_changed[sg] = any_sg;

        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 4

#pragma clang loop unroll(full)
        for (int p = 0; p < kChunks; ++p) {
            const int it = p * 128 + int(tid);
            const int c  = it >> 3;
            const int d  = (it & 7) << 4;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + (c << 7) + d);
            if (c < nc) {
                const uint4 raw16 = vc_reg[p];
                const half  hsc   = vs_reg[p];
                dst[0] = half4(as_type<char4>(raw16.x)) * hsc;
                dst[1] = half4(as_type<char4>(raw16.y)) * hsc;
                dst[2] = half4(as_type<char4>(raw16.z)) * hsc;
                dst[3] = half4(as_type<char4>(raw16.w)) * hsc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 5

        opO.run(tP, tKV, tot);
        if (k_sub + long(K_TILE) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);  // Bar 6 (skipped on last tile)
        }
    }

    if (j == 0 && qi < n_q) {
        const int gr       = gr0 + qi;
        const int g        = gr / gqa;
        const int q_g      = gr - g * gqa;
        const int part_row = a.group_part_rows[g];
        const int q_head   = kvh * gqa + q_g;
        const ulong slot   =
            (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
        part_m[slot] = (l_run > 0.0f) ? m_run : -INFINITY;
        part_l[slot] = l_run;
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = int(ix[1]);
            if (rr < n_q) {
                const int gr       = gr0 + rr;
                const int g        = gr / gqa;
                const int q_g      = gr - g * gqa;
                const int part_row = a.group_part_rows[g];
                const int q_head   = kvh * gqa + q_g;
                const ulong slot   =
                    (ulong(part_row) * ulong(a.n_head) + ulong(q_head)) * ulong(a.part_stride) + ulong(split_id);
                part_o[slot * 128ul + ulong(ix[0])] = tot[i];
            }
        }
    }
}
)MSL";

}  // namespace strata::poly::metal_detail
