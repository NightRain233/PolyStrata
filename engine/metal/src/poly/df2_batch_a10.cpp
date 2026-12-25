// metal/src/poly/df2_batch_a10.cpp - Opt-in Apple10 Metal 4 batched DFlash2 shared-KV MPP attention
// (df2_attn_part_batch_f16_mpp, up to 64 reqs), M=17..32 zero-atomic policy (STRATA_METAL_DF2_BATCH_A10_MPP),
// and Large-M (>=64) cached INT8 MPP GEMM (STRATA_METAL_DF2_LARGE_M, default OFF).
#include "df2_batch_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kDf2BatchAttnMppLibName = "poly_dflash2_batch_attn_mpp";
constexpr const char* kDf2BatchAttnMppKernelName = "df2_attn_part_batch_f16_mpp";
constexpr uint32_t kMaxAttnChunks = 33u;

constexpr const char* kDf2BatchAttnAdaptLibName = "poly_dflash2_batch_attn_adapt_mpp";
constexpr const char* kDf2BatchAttnAdaptPipelines[] = {
    "df2_attn_adapt_batch_f16_mpp_direct",
    "df2_attn_adapt_batch_f16_mpp_direct_cow",
    "df2_attn_adapt_batch_f16_mpp_chunk",
    "df2_attn_adapt_batch_f16_mpp_chunk_cow",
    "df2_attn_merge_nchunk_f16",
    "df2_cow_materialize_f16",
};

constexpr const char* kDf2LargeMLibName = "poly_dflash2_large_m_a10";
constexpr uint64_t kDf2LargeMMinRamBytes = uint64_t(96) << 30;
constexpr const char* kDf2LargeMPipelines[] = {
    "df2_q8_to_i8_row",
    "df2_large_m_half_to_i8",
    "df2_large_m_gemm_i8_64_32_4",
    "df2_large_m_gemm_i8_64_64_4",
    "df2_large_m_gemm_i8_128_64_4",
};

std::atomic<int> g_override_df2_batch_a10_mpp{-1};
std::atomic<int> g_override_df2_batch_m32_nosk{-1};
std::atomic<int> g_override_df2_attn_1pass{-1};
std::atomic<int> g_override_df2_ring_cow{-1};
std::atomic<int> g_override_df2_large_m{-1};
std::atomic<int> g_override_df2_large_m_tile{0};

bool df2_batch_a10_mpp_flag_on() noexcept {
    const int ov = g_override_df2_batch_a10_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_BATCH_A10_MPP");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().df2_batch_a10_mpp;
}

bool df2_attn_1pass_flag_on() noexcept {
    const int ov = g_override_df2_attn_1pass.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const bool env_on = (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_ATTN_1PASS") == 1);
    return env_on;
}

bool df2_ring_cow_flag_on() noexcept {
    const int ov = g_override_df2_ring_cow.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const bool env_on = (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_RING_COW") == 1);
    return env_on;
}

bool df2_batch_a10_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
}

bool df2_large_m_flag_on() noexcept {
    const int ov = g_override_df2_large_m.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().df2_large_m;
}

bool df2_large_m_hw_capable() noexcept {
    const auto& topo = metal_detail::hw_topo();
    return gpu::metal::optimize() &&
           topo.is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
           topo.host_ram_bytes >= kDf2LargeMMinRamBytes;
}

constexpr const char* kDf2LargeMOptLibName = "poly_dflash2_large_m_opt_a10";
// Upper bound for ksk4 (tgs_64_64 <= 64, SK=4): sum(no[j]) * ncols <= 64 * 4096 = 262,144 int32 elems
// -> 4 * 262,144 * 4 B = 4 MiB, plus <= 3 * 256 B alignment padding across up to 3 matrices.
constexpr size_t kDf2LargeMOptPartCapBytes = (4ULL << 20) + 1024ULL;
constexpr const char* kDf2LargeMOptPipelines[] = {
    "df2_lm_ktgsm_32_32_2048",
    "df2_lm_ktgsm_32_32_4096",
    "df2_lm_ktgsm_64_32_2048",
    "df2_lm_ktgsm_64_32_4096",
    "df2_lm_ksk4_32_32_512",
    "df2_lm_ksk4_32_32_1024",
    "df2_lm_ksk4_64_32_512",
    "df2_lm_ksk4_64_32_1024",
    "df2_lm_ksk4_64_64_512",
    "df2_lm_ksk4_64_64_1024",
    "df2_lm_sk_reduce_4",
};

std::atomic<int> g_override_df2_large_m_opt{-1};
std::atomic<uint64_t> g_df2_lm_opt_ksk4_dispatches{0};
std::atomic<uint64_t> g_df2_lm_opt_ktgsm_dispatches{0};

bool df2_large_m_opt_flag_on() noexcept {
    const int ov = g_override_df2_large_m_opt.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const bool env_on = (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_LARGE_M_OPT") == 1);
    return env_on;
}

const char* kDf2BatchAttnMppMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant int kHd = 128;
constant int kAttnChunk = 64;
constant int kMaxAttnChunks = 33;
constant float kHalfMax = 65504.0f;
constant float kLog2E = 1.4426950408889634f;
constant float kLn2 = 0.6931471805599453f;

struct Df2BatchAttnMppArgs {
    device void* q;
    device void* kblk;
    device void* vblk;
    device void* meta;
    device void* part;
    device void* spec_k;
    device void* spec_v;
    device void* kring[64];
    device void* vring[64];
    device void* tag[64];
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
};
static_assert(sizeof(Df2BatchAttnMppArgs) == 1640, "Df2BatchAttnMppArgs size mismatch");

inline uint4 df2_load_clamped_f32x8_as_h16(device const float* base) {
    const float4 f0 = clamp(*reinterpret_cast<device const float4*>(base), float4(-kHalfMax), float4(kHalfMax));
    const float4 f1 = clamp(*reinterpret_cast<device const float4*>(base + 4ul), float4(-kHalfMax), float4(kHalfMax));
    return uint4(as_type<uint2>(half4(f0)), as_type<uint2>(half4(f1)));
}

inline bool df2_key_allowed(int k, int nprev, int lo, int window, int win_min_p, int is_causal, int q_row) {
    if (k < nprev) {
        return (window <= 0) || ((lo + k) > win_min_p);
    }
    return (is_causal == 0) || (k <= nprev + q_row);
}

// 32-Q shared-KV MPP batched DFlash2 attention (n_blk == 8, 4 Q heads per tile -> 32 queries/TG).
// Grid: {n_reqs * n_kv * q_tiles, 33, 1}, Threads: 128 (4 SIMD groups), compiled with fast_math=false.
kernel void df2_attn_part_batch_f16_mpp(constant Df2BatchAttnMppArgs& a [[buffer(0)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 sQ_raw[32 * 16];
    threadgroup uint4 sKV_raw[32 * 16];
    threadgroup float sS[32 * 32];
    threadgroup half  sP[32 * 32];
    threadgroup int   s_valid[32];
    threadgroup float s_fac[32];
    threadgroup uint  sg_changed[4];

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

    const int req = int(tg.x) / n_tiles;
    const int tile_idx = int(tg.x) - req * n_tiles;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int chunk = int(tg.y);

    device const int* meta = static_cast<device const int*>(a.meta);
    const int s = meta[ulong(req) * ulong(a.meta_stride) + ulong(a.s_off)];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int n_spec = (req == 0) ? a.n_spec : 0;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    if (k_begin >= nkeys) return;
    const int k_end = min(k_begin + kAttnChunk, nkeys);

    device const float* q_req = static_cast<device const float*>(a.q) +
                                ulong(req) * ulong(n_blk) * ulong(n_heads) * ulong(kHd);
    device const half* kring = static_cast<device const half*>(a.kring[req]);
    device const half* vring = static_cast<device const half*>(a.vring[req]);
    device const long* tag = static_cast<device const long*>(a.tag[req]);
    device const float* kblk_req = static_cast<device const float*>(a.kblk) +
                                   ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* vblk_req = static_cast<device const float*>(a.vblk) +
                                   ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* spec_k = static_cast<device const float*>(a.spec_k);
    device const float* spec_v = static_cast<device const float*>(a.spec_v);
    const long ep = (tag != nullptr) ? (long(meta[ulong(req) * ulong(a.meta_stride) + ulong(a.ep_off)]) << 32) : 0L;

    // Load 32 queries (8 block rows x 4 Q heads) pre-scaled by 1/sqrt(128) and clamped to FP16 range.
    const float scale = rsqrt(float(kHd));
    const int qh0 = kvh * gqa + qt * 4;
#pragma clang loop unroll(full)
    for (int it = 0; it < 8; ++it) {
        const int qi_load = it * 4 + int(sg);
        const int r_load = qi_load >> 2;
        const int g_load = qi_load & 3;
        const ulong q_off = (ulong(r_load) * ulong(n_heads) + ulong(qh0 + g_load)) * ulong(kHd) + ulong(lane) * 4ul;
        const float4 qv = (*reinterpret_cast<device const float4*>(q_req + q_off)) * scale;
        const half4 qh4 = half4(clamp(qv, float4(-kHalfMax), float4(kHalfMax)));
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
    auto tot = opO.get_destination_cooperative_tensor<PType, KVType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int row_grp = int(tid >> 4u);     // 0..7 (8 half-warps of 16 threads)
    const int d8 = int(tid & 15u);          // 0..15 (8 halfs = 16 bytes/thread)
    const ushort half_base = lane & 16u;    // 0 for lanes 0..15, 16 for lanes 16..31

    const int qi = int(tid >> 2u);          // 0..31 (4 threads/query row for online softmax)
    const int j = int(tid & 3u);            // 0..3
    const int q_row = qi >> 2;              // 0..7
    const int win_min_p = (window > 0) ? (s + q_row - window) : -1;
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int k_sub = k_begin; k_sub < k_end; k_sub += 32) {
        const int n_tile = min(32, k_end - k_sub);
        uchar k_kind[4];
        int k_idx[4];

        // Load one 32-key K tile into shared sKV[32 * 128]; zero invalid/stale rows to prevent NaN/Inf.
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            const int k = k_sub + c;
            int ok_self = 0;
            if (d8 == 0 && c < n_tile) {
                if (k < nctx) {
                    const int p = lo + k;
                    if (p >= 0) {
                        const int slot = p % ring_slots;
                        ok_self = (tag == nullptr || tag[slot] == (ep | long(p))) ? 1 : 0;
                    }
                } else if (k < nprev) {
                    const int spec_idx = (lo + k) - s_real;
                    ok_self = (n_spec > 0 && spec_idx >= 0 && spec_idx < n_spec) ? 1 : 0;
                } else {
                    const int blk_idx = k - nprev;
                    ok_self = (blk_idx >= 0 && blk_idx < n_blk) ? 1 : 0;
                }
            }
            // Unconditional simd_shuffle across all 32 lanes (zero SIMD divergence).
            const int ok = simd_shuffle(ok_self, half_base);
            if (d8 == 0) s_valid[c] = ok;

            if (ok == 0) {
                k_kind[it] = 0;
                k_idx[it] = 0;
                sKV_raw[c * 16 + d8] = uint4(0u);
            } else if (k < nctx) {
                const int p = lo + k;
                const int slot = p % ring_slots;
                k_kind[it] = 1;
                k_idx[it] = slot;
                const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(kring + off);
            } else if (k < nprev) {
                const int spec_idx = (lo + k) - s_real;
                k_kind[it] = 2;
                k_idx[it] = spec_idx;
                const ulong off = (ulong(spec_idx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = df2_load_clamped_f32x8_as_h16(spec_k + off);
            } else {
                const int blk_idx = k - nprev;
                k_kind[it] = 3;
                k_idx[it] = blk_idx;
                const ulong off = (ulong(blk_idx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = df2_load_clamped_f32x8_as_h16(kblk_req + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score GEMM: sS[32, 32] = sQ[32, 128] @ sK[32, 128]^T.
        {
            auto s_coop = opS.get_destination_cooperative_tensor<QType, KVType, float>();
            opS.run(tQ, tKV, s_coop);
            s_coop.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Issue V device loads into v_reg[4] to overlap latency with parallel online softmax.
        uint4 v_reg[4];
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const uchar kind = k_kind[it];
            if (kind == 1) {
                const ulong off = (kv_ring_base + ulong(k_idx[it])) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = *reinterpret_cast<device const uint4*>(vring + off);
            } else if (kind == 2) {
                const ulong off = (ulong(k_idx[it]) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = df2_load_clamped_f32x8_as_h16(spec_v + off);
            } else if (kind == 3) {
                const ulong off = (ulong(k_idx[it]) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = df2_load_clamped_f32x8_as_h16(vblk_req + off);
            } else {
                v_reg[it] = uint4(0u);
            }
        }

        // Bank-conflict-free parallel online softmax (4 threads/query, fast::exp2, exact -INFINITY guard).
        float sc_loc[8];
        float m_blk = -INFINITY;
#pragma clang loop unroll(full)
        for (int c_idx = 0; c_idx < 8; ++c_idx) {
            const int c_k = (((c_idx + qi) & 7) << 2) + j;
            const int k = k_sub + c_k;
            float v = -INFINITY;
            if (s_valid[c_k] != 0 && df2_key_allowed(k, nprev, lo, window, win_min_p, is_causal, q_row)) {
                v = sS[qi * 32 + c_k] * kLog2E;
            }
            sc_loc[c_idx] = v;
            m_blk = max(m_blk, v);
        }
        // Unconditional simd_shuffle_xor across all lanes (zero SIMD divergence).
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
        // Unconditional simd_shuffle_xor across all lanes (zero SIMD divergence).
        l_part += simd_shuffle_xor(l_part, 1);
        l_part += simd_shuffle_xor(l_part, 2);

        if (has_valid) {
            m_run = m_new;
            l_run = l_run * corr + l_part;
        }
        if (j == 0) s_fac[qi] = corr;
        const uint any_sg = simd_any(changed) ? 1u : 0u;
        if (lane == 0u) sg_changed[sg] = any_sg;

        // Store prefetched V tile into sKV (disjoint from sS/sP; opS finished reading sKV before barrier above).
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            sKV_raw[c * 16 + d8] = v_reg[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale prior sub-tile accumulator if any SG had corr != 1.0f.
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }

        // Output GEMM accumulate: tot[32, 128] += sP[32, 32] @ sV[32, 128].
        opO.run(tP, tKV, tot);
        if (k_sub + 32 < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const ulong part_per_req = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;
    device float* part_req = static_cast<device float*>(a.part) + ulong(req) * part_per_req;
    const ulong chunk_tile_base = (ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul;

    if (j == 0) {
        device float* pbase = part_req + (chunk_tile_base + ulong(qi)) * 130ul;
        pbase[0] = (m_run == -INFINITY) ? -INFINITY : (m_run * kLn2);
        pbase[1] = l_run;
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            part_req[(chunk_tile_base + ulong(ix[1])) * 130ul + 2ul + ulong(ix[0])] = tot[i];
        }
    }
}
)MSL";

const std::string& df2_batch_attn_mpp_source() {
    static const std::string src(kDf2BatchAttnMppMslSource);
    return src;
}

// ============================================================================
// Opt-in Adaptive 1-Pass / N-Chunk + 2-Segment CoW Batched DF2 Attention
// ("poly_dflash2_batch_attn_adapt_mpp")
// ============================================================================

struct Df2BatchAttnMergeNChunkArgs {
    const void* part = nullptr;
    const void* meta = nullptr;
    void* ao_out = nullptr;
    void* xq_out = nullptr;
    void* xd_out = nullptr;
    void* xh_out = nullptr;
    int32_t window = 0;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t meta_stride = 0;
    int32_t s_off = 0;
    int32_t n_reqs = 0;
    int32_t n_chunks = 0;
    int32_t pad0 = 0;
};
static_assert(sizeof(Df2BatchAttnMergeNChunkArgs) == 88, "Df2BatchAttnMergeNChunkArgs size mismatch");

struct Df2CowMaterializeArgs {
    const void* pfx_kring = nullptr;
    const void* pfx_vring = nullptr;
    const void* pfx_tag = nullptr;
    void* priv_kring = nullptr;
    void* priv_vring = nullptr;
    void* priv_tag = nullptr;
    int32_t ring_slots = 0;
    int32_t n_kv = 0;
    int32_t pfx_s = 0;
    int32_t pfx_epoch = 0;
    int32_t priv_epoch = 0;
    int32_t write_tag = 0;
};
static_assert(sizeof(Df2CowMaterializeArgs) == 72, "Df2CowMaterializeArgs size mismatch");

const char* kDf2BatchAttnAdaptMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant int kHd = 128;
constant int kAttnChunk = 64;
constant int kMaxAttnChunks = 33;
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

struct Df2BatchAttnMergeNChunkArgs {
    device void* part;
    device void* meta;
    device void* ao_out;
    device void* xq_out;
    device void* xd_out;
    device void* xh_out;
    int window;
    int n_heads;
    int n_kv;
    int q_tiles;
    int n_blk;
    int meta_stride;
    int s_off;
    int n_reqs;
    int n_chunks;
    int pad0;
};
static_assert(sizeof(Df2BatchAttnMergeNChunkArgs) == 88, "Df2BatchAttnMergeNChunkArgs size mismatch");

struct Df2CowMaterializeArgs {
    device void* pfx_kring;
    device void* pfx_vring;
    device void* pfx_tag;
    device void* priv_kring;
    device void* priv_vring;
    device void* priv_tag;
    int ring_slots;
    int n_kv;
    int pfx_s;
    int pfx_epoch;
    int priv_epoch;
    int write_tag;
};
static_assert(sizeof(Df2CowMaterializeArgs) == 72, "Df2CowMaterializeArgs size mismatch");

inline uint4 df2_adapt_load_clamped_f32x8_as_h16(device const float* base) {
    const float4 f0 = clamp(*reinterpret_cast<device const float4*>(base), float4(-kHalfMax), float4(kHalfMax));
    const float4 f1 = clamp(*reinterpret_cast<device const float4*>(base + 4ul), float4(-kHalfMax), float4(kHalfMax));
    return uint4(as_type<uint2>(half4(f0)), as_type<uint2>(half4(f1)));
}

inline bool df2_adapt_key_allowed(int k, int nprev, int lo, int window, int win_min_p, int is_causal, int q_row) {
    if (k < nprev) {
        return (window <= 0) || ((lo + k) > win_min_p);
    }
    return (is_causal == 0) || (k <= nprev + q_row);
}

inline int df2_adapt_chunk_keys(int nkeys, int n_chunks) {
    if (n_chunks <= 1) return max(nkeys, 1);
    if (n_chunks == kMaxAttnChunks && nkeys <= kMaxAttnChunks * kAttnChunk) return kAttnChunk;
    const int n_sub = max(1, (nkeys + 31) / 32);
    const int sub_per_chunk = (n_sub + n_chunks - 1) / n_chunks;
    return max(32, sub_per_chunk * 32);
}

// Adaptive 32-Q shared-KV MPP batched DFlash2 FlashAttention (n_blk == 8, 4 Q heads/tile -> 32 queries/TG).
// DirectOut=true:  n_chunks == 1, writes normalized o_acc / l_run directly to ao_out/xh_out/xq_out+xd_out (0 part, 0 merge).
// DirectOut=false: writes chunk partials to part[req][n_chunks][n_tiles][32][130] for df2_attn_merge_nchunk_f16.
// UseCow=true:     2-segment Shared-Prefix CoW ring (p < pfx_s -> pfx_kring/vring/tag; p >= pfx_s -> private kring/vring/tag).
template <bool DirectOut, bool UseCow>
kernel void df2_attn_adapt_batch_f16_mpp(constant Df2BatchAttnAdaptArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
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

    const int req = int(tg.x) / n_tiles;
    const int tile_idx = int(tg.x) - req * n_tiles;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;

    device const int* meta = static_cast<device const int*>(a.meta);
    const int s = meta[ulong(req) * ulong(a.meta_stride) + ulong(a.s_off)];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int n_spec = (req == 0) ? a.n_spec : 0;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;

    const int n_chunks = DirectOut ? 1 : a.n_chunks;
    const int chunk = DirectOut ? 0 : int(tg.y);
    const int chunk_keys = DirectOut ? max(nkeys, 1) : df2_adapt_chunk_keys(nkeys, n_chunks);
    const int k_begin = DirectOut ? 0 : (chunk * chunk_keys);
    if (!DirectOut && chunk > 0 && k_begin >= nkeys) return;
    const int k_end = DirectOut ? max(0, nkeys) : min(k_begin + chunk_keys, max(0, nkeys));

    device const float* q_req = static_cast<device const float*>(a.q) +
                                ulong(req) * ulong(n_blk) * ulong(n_heads) * ulong(kHd);
    device const half* kring = static_cast<device const half*>(a.kring[req]);
    device const half* vring = static_cast<device const half*>(a.vring[req]);
    device const long* tag = static_cast<device const long*>(a.tag[req]);
    device const float* kblk_req = static_cast<device const float*>(a.kblk) +
                                   ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* vblk_req = static_cast<device const float*>(a.vblk) +
                                   ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* spec_k = static_cast<device const float*>(a.spec_k);
    device const float* spec_v = static_cast<device const float*>(a.spec_v);
    const long ep = (tag != nullptr) ? (long(meta[ulong(req) * ulong(a.meta_stride) + ulong(a.ep_off)]) << 32) : 0L;

    device const half* pfx_kring = nullptr;
    device const half* pfx_vring = nullptr;
    device const long* pfx_tag = nullptr;
    int req_pfx_s = 0;
    long pfx_ep = 0L;
    if constexpr (UseCow) {
        pfx_kring = static_cast<device const half*>(a.pfx_kring[req]);
        pfx_vring = static_cast<device const half*>(a.pfx_vring[req]);
        pfx_tag = static_cast<device const long*>(a.pfx_tag[req]);
        if (pfx_kring != nullptr && pfx_vring != nullptr) {
            req_pfx_s = (a.pfx_s_off >= 0)
                            ? meta[ulong(req) * ulong(a.meta_stride) + ulong(a.pfx_s_off)]
                            : a.pfx_s[req];
            if (req_pfx_s < 0) req_pfx_s = 0;
            pfx_ep = (pfx_tag != nullptr) ? (long(a.pfx_epoch[req]) << 32) : 0L;
        }
    }

    // Load 32 queries (8 block rows x 4 Q heads) pre-scaled by 1/sqrt(128) and clamped to FP16 range.
    const float scale = rsqrt(float(kHd));
    const int qh0 = kvh * gqa + qt * 4;
#pragma clang loop unroll(full)
    for (int it = 0; it < 8; ++it) {
        const int qi_load = it * 4 + int(sg);
        const int r_load = qi_load >> 2;
        const int g_load = qi_load & 3;
        const ulong q_off = (ulong(r_load) * ulong(n_heads) + ulong(qh0 + g_load)) * ulong(kHd) + ulong(lane) * 4ul;
        const float4 qv = (*reinterpret_cast<device const float4*>(q_req + q_off)) * scale;
        const half4 qh4 = half4(clamp(qv, float4(-kHalfMax), float4(kHalfMax)));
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
    const int q_row = qi >> 2;              // 0..7
    const int win_min_p = (window > 0) ? (s + q_row - window) : -1;
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int k_sub = k_begin; k_sub < k_end; k_sub += 32) {
        const int n_tile = min(32, k_end - k_sub);
        uchar k_kind[4];
        int k_idx[4];

        // Load one 32-key K tile into shared sKV[32 * 128]; zero invalid/stale rows to prevent NaN/Inf.
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            const int k = k_sub + c;
            int ok_self = 0;
            if (d8 == 0 && c < n_tile) {
                if (k < nctx) {
                    const int p = lo + k;
                    if (p >= 0) {
                        const int slot = p % ring_slots;
                        if constexpr (UseCow) {
                            if (p < req_pfx_s) {
                                ok_self = (pfx_tag == nullptr || pfx_tag[slot] == (pfx_ep | long(p))) ? 1 : 0;
                            } else {
                                ok_self = (kring != nullptr && vring != nullptr &&
                                           (tag == nullptr || tag[slot] == (ep | long(p)))) ? 1 : 0;
                            }
                        } else {
                            ok_self = (tag == nullptr || tag[slot] == (ep | long(p))) ? 1 : 0;
                        }
                    }
                } else if (k < nprev) {
                    const int spec_idx = (lo + k) - s_real;
                    ok_self = (n_spec > 0 && spec_idx >= 0 && spec_idx < n_spec) ? 1 : 0;
                } else {
                    const int blk_idx = k - nprev;
                    ok_self = (blk_idx >= 0 && blk_idx < n_blk) ? 1 : 0;
                }
            }
            // Unconditional simd_shuffle across all 32 lanes (zero SIMD divergence).
            const int ok = simd_shuffle(ok_self, half_base);
            if (d8 == 0) s_valid[c] = ok;

            if (ok == 0) {
                k_kind[it] = 0;
                k_idx[it] = 0;
                sKV_raw[c * 16 + d8] = uint4(0u);
            } else if (k < nctx) {
                const int p = lo + k;
                const int slot = p % ring_slots;
                const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(d8) * 8ul;
                if constexpr (UseCow) {
                    if (p < req_pfx_s) {
                        k_kind[it] = 4;
                        k_idx[it] = slot;
                        sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(pfx_kring + off);
                    } else {
                        k_kind[it] = 1;
                        k_idx[it] = slot;
                        sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(kring + off);
                    }
                } else {
                    k_kind[it] = 1;
                    k_idx[it] = slot;
                    sKV_raw[c * 16 + d8] = *reinterpret_cast<device const uint4*>(kring + off);
                }
            } else if (k < nprev) {
                const int spec_idx = (lo + k) - s_real;
                k_kind[it] = 2;
                k_idx[it] = spec_idx;
                const ulong off = (ulong(spec_idx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = df2_adapt_load_clamped_f32x8_as_h16(spec_k + off);
            } else {
                const int blk_idx = k - nprev;
                k_kind[it] = 3;
                k_idx[it] = blk_idx;
                const ulong off = (ulong(blk_idx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                sKV_raw[c * 16 + d8] = df2_adapt_load_clamped_f32x8_as_h16(kblk_req + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Score GEMM: sS[32, 32] = sQ[32, 128] @ sK[32, 128]^T.
        {
            auto s_coop = opS.template get_destination_cooperative_tensor<QType, KVType, float>();
            opS.run(tQ, tKV, s_coop);
            s_coop.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Issue V device loads into v_reg[4] to overlap latency with parallel online softmax.
        uint4 v_reg[4];
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const uchar kind = k_kind[it];
            if (kind == 1) {
                const ulong off = (kv_ring_base + ulong(k_idx[it])) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = *reinterpret_cast<device const uint4*>(vring + off);
            } else if (UseCow && kind == 4) {
                const ulong off = (kv_ring_base + ulong(k_idx[it])) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = *reinterpret_cast<device const uint4*>(pfx_vring + off);
            } else if (kind == 2) {
                const ulong off = (ulong(k_idx[it]) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = df2_adapt_load_clamped_f32x8_as_h16(spec_v + off);
            } else if (kind == 3) {
                const ulong off = (ulong(k_idx[it]) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(d8) * 8ul;
                v_reg[it] = df2_adapt_load_clamped_f32x8_as_h16(vblk_req + off);
            } else {
                v_reg[it] = uint4(0u);
            }
        }

        // Bank-conflict-free parallel online softmax (4 threads/query, fast::exp2, exact -INFINITY guard).
        float sc_loc[8];
        float m_blk = -INFINITY;
#pragma clang loop unroll(full)
        for (int c_idx = 0; c_idx < 8; ++c_idx) {
            const int c_k = (((c_idx + qi) & 7) << 2) + j;
            const int k = k_sub + c_k;
            float v = -INFINITY;
            if (s_valid[c_k] != 0 && df2_adapt_key_allowed(k, nprev, lo, window, win_min_p, is_causal, q_row)) {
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

        // Store prefetched V tile into sKV (disjoint from sS/sP; opS finished reading sKV before barrier above).
#pragma clang loop unroll(full)
        for (int it = 0; it < 4; ++it) {
            const int c = (it << 3) + row_grp;
            sKV_raw[c * 16 + d8] = v_reg[it];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale prior sub-tile accumulator if any SG had corr != 1.0f.
        if (k_sub > k_begin && ((sg_changed[0] | sg_changed[1] | sg_changed[2] | sg_changed[3]) != 0u)) {
            for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
                if (tot.is_valid_element(i)) {
                    tot[i] *= s_fac[tot.get_multidimensional_index(i)[1]];
                }
            }
        }

        // Output GEMM accumulate: tot[32, 128] += sP[32, 32] @ sV[32, 128].
        opO.run(tP, tKV, tot);
        if (k_sub + 32 < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if constexpr (DirectOut) {
        // Wait for all SGs to finish reading s_fac (rescale) and sKV (opO.run) before reusing sBuf for sO.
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
            const int r_o = qi_o >> 2;
            const int g_o = qi_o & 3;
            const int qh = qh0 + g_o;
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
        device float* part_req = static_cast<device float*>(a.part) + ulong(req) * part_per_req;
        const ulong chunk_tile_base = (ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul;

        if (j == 0) {
            device float* pbase = part_req + (chunk_tile_base + ulong(qi)) * 130ul;
            pbase[0] = (m_run == -INFINITY) ? -INFINITY : (m_run * kLn2);
            pbase[1] = l_run;
        }
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                const auto ix = tot.get_multidimensional_index(i);
                part_req[(chunk_tile_base + ulong(ix[1])) * 130ul + 2ul + ulong(ix[0])] = tot[i];
            }
        }
    }
}

template [[host_name("df2_attn_adapt_batch_f16_mpp_direct")]]
kernel decltype(df2_attn_adapt_batch_f16_mpp<true, false>) df2_attn_adapt_batch_f16_mpp<true, false>;
template [[host_name("df2_attn_adapt_batch_f16_mpp_direct_cow")]]
kernel decltype(df2_attn_adapt_batch_f16_mpp<true, true>) df2_attn_adapt_batch_f16_mpp<true, true>;
template [[host_name("df2_attn_adapt_batch_f16_mpp_chunk")]]
kernel decltype(df2_attn_adapt_batch_f16_mpp<false, false>) df2_attn_adapt_batch_f16_mpp<false, false>;
template [[host_name("df2_attn_adapt_batch_f16_mpp_chunk_cow")]]
kernel decltype(df2_attn_adapt_batch_f16_mpp<false, true>) df2_attn_adapt_batch_f16_mpp<false, true>;

kernel void df2_attn_merge_nchunk_f16(constant Df2BatchAttnMergeNChunkArgs& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint d [[thread_index_in_threadgroup]]) {
    const int window = a.window, n_heads = a.n_heads, n_kv = a.n_kv, q_tiles = a.q_tiles, n_blk = a.n_blk;
    const int meta_stride = a.meta_stride, s_off = a.s_off, n_chunks = a.n_chunks;
    const int req = int(tg.y);
    const int q_per_tile = n_blk * 4;
    const int tile_idx = int(tg.x) / q_per_tile;
    const int qi = int(tg.x) - tile_idx * q_per_tile;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2;
    const int g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    device const int* meta = static_cast<device const int*>(a.meta);
    const int s = meta[ulong(req) * ulong(meta_stride) + ulong(s_off)];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nkeys = (s - lo) + n_blk;
    const int chunk_keys = df2_adapt_chunk_keys(nkeys, n_chunks);
    const int active_chunks = (nkeys > 0) ? clamp((nkeys + chunk_keys - 1) / chunk_keys, 1, n_chunks) : 1;

    const ulong part_per_req = ulong(n_chunks) * ulong(n_tiles) * 32ul * 130ul;
    device const float* part = static_cast<device const float*>(a.part) + ulong(req) * part_per_req;
    device float* ao_out = static_cast<device float*>(a.ao_out);
    device char* xq = static_cast<device char*>(a.xq_out);
    device float* xd = static_cast<device float*>(a.xd_out);
    device half* xh = static_cast<device half*>(a.xh_out);

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) {
        M = max(M, part[((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        device const float* p = part + ((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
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

// Race-free 2-segment CoW ring materializer: 1 TG per ring slot handles all n_kv heads,
// preserving valid private suffix entries (pos >= pfx_s with priv_epoch) and copying valid
// prefix entries (pos < pfx_s with pfx_epoch) re-stamped with priv_epoch on the final layer.
kernel void df2_cow_materialize_f16(constant Df2CowMaterializeArgs& a [[buffer(0)]],
                                    uint tg_x [[threadgroup_position_in_grid]],
                                    uint d [[thread_index_in_threadgroup]]) {
    const int slot = int(tg_x);
    if (slot >= a.ring_slots || d >= uint(kHd)) return;

    device const long* pfx_tag = static_cast<device const long*>(a.pfx_tag);
    device long* priv_tag = static_cast<device long*>(a.priv_tag);

    const long pt = priv_tag[slot];
    const ulong ptu = as_type<ulong>(pt);
    const int priv_ep = int(ptu >> 32ul);
    const int priv_p = int(ptu & 0xfffffffful);
    if (pt != -1L && priv_ep == a.priv_epoch && priv_p >= a.pfx_s) {
        return;
    }

    const long st = pfx_tag[slot];
    const ulong stu = as_type<ulong>(st);
    const int pfx_ep = int(stu >> 32ul);
    const int pfx_p = int(stu & 0xfffffffful);
    const bool pfx_valid = (st != -1L) && (pfx_ep == a.pfx_epoch) && (pfx_p >= 0) && (pfx_p < a.pfx_s);

    if (pfx_valid) {
        device const half* src_k = static_cast<device const half*>(a.pfx_kring);
        device const half* src_v = static_cast<device const half*>(a.pfx_vring);
        device half* dst_k = static_cast<device half*>(a.priv_kring);
        device half* dst_v = static_cast<device half*>(a.priv_vring);
        for (int kvh = 0; kvh < a.n_kv; ++kvh) {
            const ulong off = (ulong(kvh) * ulong(a.ring_slots) + ulong(slot)) * ulong(kHd) + ulong(d);
            dst_k[off] = src_k[off];
            dst_v[off] = src_v[off];
        }
        if (a.write_tag != 0 && d == 0u) {
            priv_tag[slot] = (long(a.priv_epoch) << 32) | long(pfx_p);
        }
    } else if (a.write_tag != 0 && d == 0u) {
        priv_tag[slot] = -1L;
    }
}
)MSL";

const std::string& df2_batch_attn_adapt_source() {
    static const std::string src(kDf2BatchAttnAdaptMslSource);
    return src;
}

// ============================================================================
// Opt-in Large-M (ncols >= 64) Metal 4 MPP DF2 GEMM Library ("poly_dflash2_large_m_a10")
// ============================================================================

struct Df2Q8ConvArgs {
    const void* w_q = nullptr;   // int8_t[no, ni]
    const void* w_d = nullptr;   // half[no, ni >> 5]
    void* dst_w = nullptr;       // int8_t[no, ni]
    void* dst_s = nullptr;       // float[no]
    int32_t no = 0;
    int32_t ni = 0;
};
static_assert(sizeof(Df2Q8ConvArgs) == 40, "Df2Q8ConvArgs size mismatch");

struct Df2HalfToI8Args {
    const void* src = nullptr;   // half[rows, cols]
    void* dst_q = nullptr;       // int8_t[rows, cols]
    void* dst_s = nullptr;       // float[rows]
    int32_t rows = 0;
    int32_t cols = 0;
};
static_assert(sizeof(Df2HalfToI8Args) == 32, "Df2HalfToI8Args size mismatch");

struct Df2LargeMGemmArgs {
    const void* x = nullptr;     // int8_t[ncols, ni]
    const void* x_s = nullptr;   // float[ncols]
    const void* w[3]{};          // int8_t[no[j], ni]
    const void* w_s[3]{};        // float[no[j]]
    void* y[3]{};                // float[ncols, no[j]]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 1;
    int32_t pad0 = 0;
};
static_assert(sizeof(Df2LargeMGemmArgs) == 136, "Df2LargeMGemmArgs size mismatch");

const char* kDf2LargeMMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2Q8ConvArgs {
    device void* w_q;
    device void* w_d;
    device void* dst_w;
    device void* dst_s;
    int no;
    int ni;
};
static_assert(sizeof(Df2Q8ConvArgs) == 40, "Df2Q8ConvArgs size mismatch");

struct Df2HalfToI8Args {
    device void* src;
    device void* dst_q;
    device void* dst_s;
    int rows;
    int cols;
};
static_assert(sizeof(Df2HalfToI8Args) == 32, "Df2HalfToI8Args size mismatch");

struct Df2LargeMGemmArgs {
    device void* x;
    device void* x_s;
    device void* w[3];
    device void* w_s[3];
    device void* y[3];
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int pad0;
};
static_assert(sizeof(Df2LargeMGemmArgs) == 136, "Df2LargeMGemmArgs size mismatch");

// One-time weight conversion: split-planar Q8_0 [no, ni] -> per-row INT8 [no, ni] + FP32 scale [no].
// 1 TG (256 threads) per row; ni % 32 == 0 so every 16-element stride stays inside one 32-element Q8_0 block.
kernel void df2_q8_to_i8_row(constant Df2Q8ConvArgs& a [[buffer(0)]],
                             uint tg_x [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong r = ulong(tg_x);
    if (r >= ulong(a.no)) return;
    threadgroup float s_max[8];
    const uint ni = uint(a.ni);
    const uint nb = ni >> 5u;
    device const char* q_row = static_cast<device const char*>(a.w_q) + r * ulong(ni);
    device const half* d_row = static_cast<device const half*>(a.w_d) + r * ulong(nb);
    device int8_t* dst_row = static_cast<device int8_t*>(a.dst_w) + r * ulong(ni);

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < ni; k += 4096u) {
        const float d = float(d_row[k >> 5u]);
        device const char4* q4 = reinterpret_cast<device const char4*>(q_row + k);
        const float4 f0 = select(float4(0.0f), float4(q4[0]) * d, isfinite(float4(q4[0]) * d));
        const float4 f1 = select(float4(0.0f), float4(q4[1]) * d, isfinite(float4(q4[1]) * d));
        const float4 f2 = select(float4(0.0f), float4(q4[2]) * d, isfinite(float4(q4[2]) * d));
        const float4 f3 = select(float4(0.0f), float4(q4[3]) * d, isfinite(float4(q4[3]) * d));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.dst_s)[r] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;

    for (uint k = uint(tid) * 16u; k < ni; k += 4096u) {
        const float d = float(d_row[k >> 5u]);
        device const char4* q4 = reinterpret_cast<device const char4*>(q_row + k);
        const float4 f0 = select(float4(0.0f), float4(q4[0]) * d, isfinite(float4(q4[0]) * d));
        const float4 f1 = select(float4(0.0f), float4(q4[1]) * d, isfinite(float4(q4[1]) * d));
        const float4 f2 = select(float4(0.0f), float4(q4[2]) * d, isfinite(float4(q4[2]) * d));
        const float4 f3 = select(float4(0.0f), float4(q4[3]) * d, isfinite(float4(q4[3]) * d));
        const char4 o0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 o1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 o2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 o3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(o0), as_type<uint>(o1), as_type<uint>(o2), as_type<uint>(o3));
    }
}

// Per-row FP16 -> INT8 activation quantizer (matches poly_half_to_i8_row; cols % 16 == 0).
kernel void df2_large_m_half_to_i8(constant Df2HalfToI8Args& a [[buffer(0)]],
                                   uint tg_x [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort nsg [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(tg_x);
    if (row >= ulong(a.rows)) return;
    threadgroup float s_max[8];
    const uint cols = uint(a.cols);
    device const half* src_row = static_cast<device const half*>(a.src) + row * ulong(cols);
    device int8_t* dst_row = static_cast<device int8_t*>(a.dst_q) + row * ulong(cols);

    if (cols <= 8192u) {
        const uint k0 = uint(tid) * 16u;
        const uint k1 = k0 + 4096u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h), h2 = half4(0.0h), h3 = half4(0.0h);
        half4 h4 = half4(0.0h), h5 = half4(0.0h), h6 = half4(0.0h), h7 = half4(0.0h);
        float amax = 0.0f;
        if (k0 < cols) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k0);
            h0 = select(half4(0.0h), src[0], isfinite(src[0]));
            h1 = select(half4(0.0h), src[1], isfinite(src[1]));
            h2 = select(half4(0.0h), src[2], isfinite(src[2]));
            h3 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h0), abs(h1)), max(abs(h2), abs(h3)));
            amax = float(max(max(a4[0], a4[1]), max(a4[2], a4[3])));
        }
        if (k1 < cols) {
            device const half4* src = reinterpret_cast<device const half4*>(src_row + k1);
            h4 = select(half4(0.0h), src[0], isfinite(src[0]));
            h5 = select(half4(0.0h), src[1], isfinite(src[1]));
            h6 = select(half4(0.0h), src[2], isfinite(src[2]));
            h7 = select(half4(0.0h), src[3], isfinite(src[3]));
            const half4 a4 = max(max(abs(h4), abs(h5)), max(abs(h6), abs(h7)));
            amax = max(amax, float(max(max(a4[0], a4[1]), max(a4[2], a4[3]))));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m = (lane < nsg) ? s_max[lane] : 0.0f;
            m = simd_max(m);
            if (lane == 0u) s_max[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = s_max[0];
        if (tid == 0u) static_cast<device float*>(a.dst_s)[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < cols) {
            const char4 q0 = char4(clamp(rint(float4(h0) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(float4(h1) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(float4(h2) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(float4(h3) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        if (k1 < cols) {
            const char4 q4 = char4(clamp(rint(float4(h4) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q5 = char4(clamp(rint(float4(h5) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q6 = char4(clamp(rint(float4(h6) * inv), float4(-127.0f), float4(127.0f)));
            const char4 q7 = char4(clamp(rint(float4(h7) * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k1) =
                uint4(as_type<uint>(q4), as_type<uint>(q5), as_type<uint>(q6), as_type<uint>(q7));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < cols; k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 f0 = select(float4(0.0f), float4(src[0]), isfinite(float4(src[0])));
        const float4 f1 = select(float4(0.0f), float4(src[1]), isfinite(float4(src[1])));
        const float4 f2 = select(float4(0.0f), float4(src[2]), isfinite(float4(src[2])));
        const float4 f3 = select(float4(0.0f), float4(src[3]), isfinite(float4(src[3])));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4[0], a4[1]), max(a4[2], a4[3])));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < nsg) ? s_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0u) s_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = s_max[0];
    if (tid == 0u) static_cast<device float*>(a.dst_s)[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < cols; k += 4096u) {
        device const half4* src = reinterpret_cast<device const half4*>(src_row + k);
        const float4 f0 = select(float4(0.0f), float4(src[0]), isfinite(float4(src[0])));
        const float4 f1 = select(float4(0.0f), float4(src[1]), isfinite(float4(src[1])));
        const float4 f2 = select(float4(0.0f), float4(src[2]), isfinite(float4(src[2])));
        const float4 f3 = select(float4(0.0f), float4(src[3]), isfinite(float4(src[3])));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

template <int TM, int TN, int SG>
kernel void df2_large_m_gemm_i8(constant Df2LargeMGemmArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]]) {
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.ncols) return;
    int j = 0;
    int f0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        f0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x), dextents<int32_t, 2>(a.ni, a.ncols));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]), dextents<int32_t, 2>(a.ni, cur_no));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);

    device const float* As = static_cast<device const float*>(a.x_s);
    device const float* Bs = static_cast<device const float*>(a.w_s[j]);
    device float* C = static_cast<device float*>(a.y[j]);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int r = r0 + int(ix[1]);
            const int f = f0 + int(ix[0]);
            if (r < a.ncols && f < cur_no) {
                C[ulong(r) * ulong(cur_no) + ulong(f)] = float(ci[i]) * (As[r] * Bs[f]);
            }
        }
    }
}

template [[host_name("df2_large_m_gemm_i8_64_32_4")]]
kernel decltype(df2_large_m_gemm_i8<64, 32, 4>) df2_large_m_gemm_i8<64, 32, 4>;
template [[host_name("df2_large_m_gemm_i8_64_64_4")]]
kernel decltype(df2_large_m_gemm_i8<64, 64, 4>) df2_large_m_gemm_i8<64, 64, 4>;
template [[host_name("df2_large_m_gemm_i8_128_64_4")]]
kernel decltype(df2_large_m_gemm_i8<128, 64, 4>) df2_large_m_gemm_i8<128, 64, 4>;
)MSL";

const std::string& df2_large_m_source() {
    static const std::string src(kDf2LargeMMslSource);
    return src;
}

// ============================================================================
// Opt-in Large-M ksk4 / ktgsm specialization ("poly_dflash2_large_m_opt_a10")
// Default OFF (STRATA_METAL_DF2_LARGE_M_OPT=1 enables; requires DF2_LARGE_M=1).
// Keeps stock df2_large_m_gemm_i8_* and select_df2_large_m_tile 100% untouched.
// ============================================================================

struct Df2LargeMSplitKArgs {
    const void* x = nullptr;      // int8_t[ncols, ni]
    const void* x_s = nullptr;    // float[ncols]
    const void* w[3]{};           // int8_t[no[j], ni]
    const void* w_s[3]{};         // float[no[j]]
    void* y[3]{};                 // float[ncols, no[j]]
    void* part[3]{};              // int32_t[sk, ncols, no[j]]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 0;
    int32_t sk = 0;
};
static_assert(sizeof(Df2LargeMSplitKArgs) == 160, "Df2LargeMSplitKArgs size mismatch");

const char* kDf2LargeMOptMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2LargeMGemmArgs {
    device void* x;
    device void* x_s;
    device void* w[3];
    device void* w_s[3];
    device void* y[3];
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int pad0;
};
static_assert(sizeof(Df2LargeMGemmArgs) == 136, "Df2LargeMGemmArgs size mismatch");

struct Df2LargeMSplitKArgs {
    device void* x;
    device void* x_s;
    device void* w[3];
    device void* w_s[3];
    device void* y[3];
    device void* part[3];
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int sk;
};
static_assert(sizeof(Df2LargeMSplitKArgs) == 160, "Df2LargeMSplitKArgs size mismatch");

// Static-K + TGSM coalesced float4 epilogue (requires cur_no % 4 == 0 and 16B-aligned w_s/y).
// TGSM bytes: 32x32=4 KiB, 64x32=8 KiB.
template <int TM, int TN, int KSTATIC>
kernel void df2_lm_ktgsm_impl(constant Df2LargeMGemmArgs& a [[buffer(0)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.ncols) return;
    int j = 0;
    int f0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        f0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;

    constexpr int TN4 = TN >> 2;
    threadgroup int4 s_i4[TM * TN4];
    threadgroup int32_t* s_i32 = reinterpret_cast<threadgroup int32_t*>(s_i4);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x), dextents<int32_t, 2>(KSTATIC, a.ncols));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]), dextents<int32_t, 2>(KSTATIC, cur_no));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(
        s_i32, dextents<int32_t, 2>(TN, TM));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KSTATIC, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);
    ci.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint r_step = (TN == 64) ? 8u : 16u;
    const uint r_sub = (TN == 64) ? (uint(tid) >> 4u) : (uint(tid) >> 3u);
    const uint c4 = (TN == 64) ? (uint(tid) & 15u) : (uint(tid) & 7u);
    if (f0 + int(c4) * 4 < cur_no) {
        device const float* As = static_cast<device const float*>(a.x_s);
        device const float* Bs = static_cast<device const float*>(a.w_s[j]);
        device float* C = static_cast<device float*>(a.y[j]);
        const float4 bs = *reinterpret_cast<device const float4*>(Bs + ulong(f0) + ulong(c4) * 4ul);
        device float4* C4 = reinterpret_cast<device float4*>(C + ulong(f0) + ulong(c4) * 4ul);
        const ulong no4 = ulong(cur_no) >> 2u;
        for (uint rb = 0u; rb < uint(TM); rb += r_step) {
            const uint r = rb + r_sub;
            if (r0 + int(r) < a.ncols) {
                const float as_r = As[r0 + int(r)];
                const float4 v = float4(s_i4[r * uint(TN4) + c4]) * (as_r * bs);
                C4[ulong(r0 + int(r)) * no4] = v;
            }
        }
    }
}

template [[host_name("df2_lm_ktgsm_32_32_2048")]] kernel decltype(df2_lm_ktgsm_impl<32, 32, 2048>) df2_lm_ktgsm_impl<32, 32, 2048>;
template [[host_name("df2_lm_ktgsm_32_32_4096")]] kernel decltype(df2_lm_ktgsm_impl<32, 32, 4096>) df2_lm_ktgsm_impl<32, 32, 4096>;
template [[host_name("df2_lm_ktgsm_64_32_2048")]] kernel decltype(df2_lm_ktgsm_impl<64, 32, 2048>) df2_lm_ktgsm_impl<64, 32, 2048>;
template [[host_name("df2_lm_ktgsm_64_32_4096")]] kernel decltype(df2_lm_ktgsm_impl<64, 32, 4096>) df2_lm_ktgsm_impl<64, 32, 4096>;

// Static-K Split-K=4 pass 1: deterministic int32_t partials via TGSM coalesced int4 store.
// TGSM bytes: 32x32=4 KiB, 64x32=8 KiB, 64x64=16 KiB.
template <int TM, int TN, int KCHUNK>
kernel void df2_lm_ksk4_impl(constant Df2LargeMSplitKArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    const int r0 = int(tg.y) * TM;
    if (r0 >= a.ncols) return;
    int j = 0;
    int f0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        f0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (f0 >= cur_no) return;
    const int k0 = int(tg.z) * KCHUNK;

    constexpr int TN4 = TN >> 2;
    threadgroup int4 s_i4[TM * TN4];
    threadgroup int32_t* s_i32 = reinterpret_cast<threadgroup int32_t*>(s_i4);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.x), dextents<int32_t, 2>(a.ni, a.ncols));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.w[j]), dextents<int32_t, 2>(a.ni, cur_no));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(
        s_i32, dextents<int32_t, 2>(TN, TM));
    constexpr auto desc = matmul2d_descriptor(TM, TN, KCHUNK, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(k0, r0);
    auto mB = tB.slice(k0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);
    ci.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint r_step = (TN == 64) ? 8u : 16u;
    const uint r_sub = (TN == 64) ? (uint(tid) >> 4u) : (uint(tid) >> 3u);
    const uint c4 = (TN == 64) ? (uint(tid) & 15u) : (uint(tid) & 7u);
    if (f0 + int(c4) * 4 < cur_no) {
        const ulong no4 = ulong(cur_no) >> 2u;
        device int4* P4 = static_cast<device int4*>(a.part[j]) +
                          ulong(tg.z) * ulong(a.ncols) * no4 + ulong(f0 >> 2) + ulong(c4);
        for (uint rb = 0u; rb < uint(TM); rb += r_step) {
            const uint r = rb + r_sub;
            if (r0 + int(r) < a.ncols) {
                P4[ulong(r0 + int(r)) * no4] = s_i4[r * uint(TN4) + c4];
            }
        }
    }
}

template [[host_name("df2_lm_ksk4_32_32_512")]]  kernel decltype(df2_lm_ksk4_impl<32, 32, 512>)  df2_lm_ksk4_impl<32, 32, 512>;
template [[host_name("df2_lm_ksk4_32_32_1024")]] kernel decltype(df2_lm_ksk4_impl<32, 32, 1024>) df2_lm_ksk4_impl<32, 32, 1024>;
template [[host_name("df2_lm_ksk4_64_32_512")]]  kernel decltype(df2_lm_ksk4_impl<64, 32, 512>)  df2_lm_ksk4_impl<64, 32, 512>;
template [[host_name("df2_lm_ksk4_64_32_1024")]] kernel decltype(df2_lm_ksk4_impl<64, 32, 1024>) df2_lm_ksk4_impl<64, 32, 1024>;
template [[host_name("df2_lm_ksk4_64_64_512")]]  kernel decltype(df2_lm_ksk4_impl<64, 64, 512>)  df2_lm_ksk4_impl<64, 64, 512>;
template [[host_name("df2_lm_ksk4_64_64_1024")]] kernel decltype(df2_lm_ksk4_impl<64, 64, 1024>) df2_lm_ksk4_impl<64, 64, 1024>;

// Split-K pass 2: exact int32_t sum across SK=4 slices + scale into float4 output.
template <int SK>
kernel void df2_lm_sk_reduce_impl(constant Df2LargeMSplitKArgs& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  uint3 nth [[threads_per_threadgroup]]) {
    const int j = int(tg.z);
    const int r = int(tg.y);
    if (j >= a.n_mats || r >= a.ncols) return;
    const ulong no4 = ulong(a.no[j]) >> 2u;
    const ulong c4 = ulong(tg.x) * ulong(nth.x) + ulong(tid);
    if (c4 >= no4) return;
    const ulong stride4 = ulong(a.ncols) * no4;
    const ulong off4 = ulong(r) * no4 + c4;
    device const int4* p4 = static_cast<device const int4*>(a.part[j]);
    int4 acc = p4[off4];
#pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) {
        acc += p4[ulong(s) * stride4 + off4];
    }
    const float as_r = static_cast<device const float*>(a.x_s)[r];
    const float4 bs4 = reinterpret_cast<device const float4*>(a.w_s[j])[c4];
    reinterpret_cast<device float4*>(a.y[j])[off4] = float4(acc) * (as_r * bs4);
}

template [[host_name("df2_lm_sk_reduce_4")]] kernel decltype(df2_lm_sk_reduce_impl<4>) df2_lm_sk_reduce_impl<4>;
)MSL";

const std::string& df2_large_m_opt_source() {
    static const std::string src(kDf2LargeMOptMslSource);
    return src;
}

// Fixed, non-aliasing, process-lifetime Split-K partial buffer (~4 MiB on Apple10 >= 96 GiB when
// OPT=1 and ksk4 is first used; strictly 0 bytes when disabled or on unsupported tiers).
// Single-stream serial scratch contract (matching GrB32Scratch). Never allocates/frees in capture.
struct Df2LargeMOptScratch {
    std::mutex mu;
    void* part = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~Df2LargeMOptScratch() {
        if (part) {
            gpu::device_synchronize();
            gpu::free_device(part);
            part = nullptr;
        }
    }

    void* ensure(void* stream) {
        if (ready.load(std::memory_order_acquire)) return part;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return part;
        if (failed) return nullptr;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kDf2LargeMOptPartCapBytes) != gpu::kSuccess || !p) {
            failed = true;
            return nullptr;
        }
        part = p;
        alloc_bytes.store(kDf2LargeMOptPartCapBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return part;
    }
};

Df2LargeMOptScratch& df2_large_m_opt_scratch() {
    static Df2LargeMOptScratch sc;
    return sc;
}

bool try_dispatch_df2_large_m_opt(const void* const* w_i8, const void* const* w_s,
                                  void* x_i8_scratch, float* x_s_scratch,
                                  float* const* ys, const int* n_outs, int n_mats,
                                  int n_in, int ncols, void* stream) {
    if (n_in != 2048 && n_in != 4096) return false;
    uint64_t sum_no = 0;
    uint64_t tiles_64 = 0;
    uint64_t total_w_bytes = 0;
    for (int j = 0; j < n_mats; ++j) {
        if ((n_outs[j] & 3) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(w_s[j]) & 15ULL) != 0ULL) return false;
        if ((reinterpret_cast<uintptr_t>(ys[j]) & 15ULL) != 0ULL) return false;
        sum_no += uint64_t(n_outs[j]);
        tiles_64 += uint64_t((uint64_t(n_outs[j]) + 63ULL) / 64ULL);
        total_w_bytes += uint64_t(n_outs[j]) * uint64_t(n_in) + uint64_t(n_outs[j]) * sizeof(float);
    }
    const uint64_t tgs_64_64 = tiles_64 * ((uint64_t(ncols) + 63ULL) / 64ULL);
    const size_t xi_b = size_t(ncols) * size_t(n_in);
    const size_t xs_b = size_t(ncols) * sizeof(float);

    if (tgs_64_64 <= 64ULL) {
        int tm = 64;
        int tn = 64;
        if (sum_no <= 256ULL || tgs_64_64 <= 16ULL) {
            tm = 32;
            tn = 32;
        } else if (sum_no <= 1024ULL) {
            tm = 64;
            tn = 32;
        }

        size_t part_off[3]{};
        size_t part_bytes[3]{};
        size_t cursor = 0;
        for (int j = 0; j < n_mats; ++j) {
            const uint64_t pb = 4ULL * uint64_t(ncols) * uint64_t(n_outs[j]) * sizeof(float);
            const size_t aligned = (cursor + 255ULL) & ~size_t(255ULL);
            if (pb > uint64_t(kDf2LargeMOptPartCapBytes) || aligned > kDf2LargeMOptPartCapBytes ||
                size_t(pb) > kDf2LargeMOptPartCapBytes - aligned) {
                return false;
            }
            part_off[j] = aligned;
            part_bytes[j] = size_t(pb);
            cursor = aligned + size_t(pb);
        }
        void* part_base = df2_large_m_opt_scratch().ensure(stream);
        if (!part_base) return false;

        Df2LargeMSplitKArgs a{};
        a.x = x_i8_scratch;
        a.x_s = x_s_scratch;
        a.ni = n_in;
        a.ncols = ncols;
        a.n_mats = n_mats;
        a.sk = 4;
        a.tile_off[0] = 0u;

        const void* p1_ptrs[7]{};
        gpu::metal::Access p1_modes[7]{};
        size_t p1_sizes[7]{};
        size_t p1_nr = 0;
        p1_ptrs[p1_nr] = x_i8_scratch;
        p1_modes[p1_nr] = gpu::metal::Access::R;
        p1_sizes[p1_nr++] = xi_b;

        const void* p2_ptrs[10]{};
        gpu::metal::Access p2_modes[10]{};
        size_t p2_sizes[10]{};
        size_t p2_nr = 0;
        p2_ptrs[p2_nr] = x_s_scratch;
        p2_modes[p2_nr] = gpu::metal::Access::R;
        p2_sizes[p2_nr++] = xs_b;

        uint32_t max_no4 = 0u;
        uint64_t total_part_b = 0;
        uint64_t total_y_b = 0;
        for (int j = 0; j < n_mats; ++j) {
            void* pj = static_cast<uint8_t*>(part_base) + part_off[j];
            a.w[j] = w_i8[j];
            a.w_s[j] = w_s[j];
            a.y[j] = ys[j];
            a.part[j] = pj;
            a.no[j] = uint32_t(n_outs[j]);
            a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);
            max_no4 = std::max(max_no4, uint32_t(n_outs[j] >> 2));
            const size_t w_b = size_t(n_outs[j]) * size_t(n_in);
            const size_t ws_b = size_t(n_outs[j]) * sizeof(float);
            const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
            p1_ptrs[p1_nr] = w_i8[j];
            p1_modes[p1_nr] = gpu::metal::Access::R;
            p1_sizes[p1_nr++] = w_b;
            p1_ptrs[p1_nr] = pj;
            p1_modes[p1_nr] = gpu::metal::Access::W;
            p1_sizes[p1_nr++] = part_bytes[j];
            p2_ptrs[p2_nr] = pj;
            p2_modes[p2_nr] = gpu::metal::Access::R;
            p2_sizes[p2_nr++] = part_bytes[j];
            p2_ptrs[p2_nr] = w_s[j];
            p2_modes[p2_nr] = gpu::metal::Access::R;
            p2_sizes[p2_nr++] = ws_b;
            p2_ptrs[p2_nr] = ys[j];
            p2_modes[p2_nr] = gpu::metal::Access::W;
            p2_sizes[p2_nr++] = y_b;
            total_part_b += uint64_t(part_bytes[j]);
            total_y_b += uint64_t(y_b);
        }
        const uint32_t total_tiles = a.tile_off[n_mats];
        if (total_tiles == 0u || max_no4 == 0u) return false;

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes + total_part_b,
                                          2ULL * uint64_t(ncols) * sum_no * uint64_t(n_in));
        }
        char kname[48];
        std::snprintf(kname, sizeof kname, "df2_lm_ksk4_%d_%d_%d", tm, tn, n_in / 4);
        const uint32_t gy = uint32_t((size_t(ncols) + size_t(tm) - 1u) / size_t(tm));
        metal_detail::dispatch(kDf2LargeMOptLibName, df2_large_m_opt_source(), kname, a, stream,
                               {total_tiles, gy, 4u}, 128u, {p1_ptrs, p1_nr, true, nullptr, p1_modes, p1_sizes},
                               /*threadgroup_bytes=*/0, /*fast_math=*/false);

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_part_b + total_y_b, 0ULL);
        }
        const uint32_t rth = (max_no4 <= 64u) ? 64u : 128u;
        const uint32_t rgx = (max_no4 + rth - 1u) / rth;
        metal_detail::dispatch(kDf2LargeMOptLibName, df2_large_m_opt_source(), "df2_lm_sk_reduce_4", a, stream,
                               {rgx, uint32_t(ncols), uint32_t(n_mats)}, rth,
                               {p2_ptrs, p2_nr, true, nullptr, p2_modes, p2_sizes},
                               /*threadgroup_bytes=*/0, /*fast_math=*/false);
        g_df2_lm_opt_ksk4_dispatches.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }

    const int tm = (tgs_64_64 <= 128ULL) ? 32 : 64;
    const int tn = 32;
    Df2LargeMGemmArgs a{};
    a.x = x_i8_scratch;
    a.x_s = x_s_scratch;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.tile_off[0] = 0u;

    const void* ptrs[11]{};
    gpu::metal::Access modes[11]{};
    size_t sizes[11]{};
    size_t nres = 0;
    ptrs[nres] = x_i8_scratch;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = xi_b;
    ptrs[nres] = x_s_scratch;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = xs_b;
    for (int j = 0; j < n_mats; ++j) {
        a.w[j] = w_i8[j];
        a.w_s[j] = w_s[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);
        const size_t w_b = size_t(n_outs[j]) * size_t(n_in);
        const size_t ws_b = size_t(n_outs[j]) * sizeof(float);
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * sizeof(float);
        ptrs[nres] = w_i8[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        ptrs[nres] = w_s[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = ws_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                      2ULL * uint64_t(ncols) * sum_no * uint64_t(n_in));
    }
    char kname[48];
    std::snprintf(kname, sizeof kname, "df2_lm_ktgsm_%d_%d_%d", tm, tn, n_in);
    const uint32_t gy = uint32_t((size_t(ncols) + size_t(tm) - 1u) / size_t(tm));
    metal_detail::dispatch(kDf2LargeMOptLibName, df2_large_m_opt_source(), kname, a, stream,
                           {total_tiles, gy, 1u}, 128u, {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    g_df2_lm_opt_ktgsm_dispatches.fetch_add(1ULL, std::memory_order_relaxed);
    return true;
}

struct Df2LargeMTile {
    int tm = 64;
    int tn = 64;
};

Df2LargeMTile select_df2_large_m_tile(const int* n_outs, int n_mats, int ncols) noexcept {
    const int ov = g_override_df2_large_m_tile.load(std::memory_order_relaxed);
    if (ov == 1) return {64, 32};
    if (ov == 2) return {64, 64};
    if (ov == 3) return {128, 64};

    uint32_t tiles_64 = 0;
    for (int j = 0; j < n_mats; ++j) {
        tiles_64 += uint32_t((n_outs[j] + 63) / 64);
    }
    const auto& topo = metal_detail::hw_topo();
    const uint64_t min_tgs = metal_detail::topo_gemm_min_tgs(topo.gpu_cores);
    const uint64_t min_tgs_128 = std::max<uint64_t>(min_tgs * 2ULL, 64ULL);
    const uint64_t tgs_128_64 = uint64_t(tiles_64) * uint64_t((ncols + 127) / 128);
    const uint64_t tgs_64_64 = uint64_t(tiles_64) * uint64_t((ncols + 63) / 64);
    if (ncols >= 256 && tgs_128_64 >= min_tgs_128) return {128, 64};
    if (tgs_64_64 >= min_tgs) return {64, 64};
    return {64, 32};
}

}  // namespace

void metal_df2_batch_a10_mpp_set_override(int mode) noexcept {
    g_override_df2_batch_a10_mpp.store(mode, std::memory_order_relaxed);
}

bool metal_df2_batch_attn_mpp_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    static const bool ok = []() noexcept {
        try {
            std::string err;
            auto* p = metal_detail::pipeline(kDf2BatchAttnMppLibName,
                                             df2_batch_attn_mpp_source().c_str(),
                                             kDf2BatchAttnMppKernelName, err,
                                             /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_df2_batch_a10_mpp_enabled() noexcept {
    if (!df2_batch_a10_mpp_flag_on()) return false;
    if (!df2_batch_a10_hw_capable()) return false;
    return metal_df2_batch_attn_mpp_ready();
}

void metal_df2_batch_m32_nosk_set_override(int mode) noexcept {
    g_override_df2_batch_m32_nosk.store(mode, std::memory_order_relaxed);
}

bool metal_df2_batch_m32_nosk_enabled() noexcept {
    const int ov = g_override_df2_batch_m32_nosk.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0 && df2_batch_a10_hw_capable();
    }
    return metal_df2_batch_a10_mpp_enabled();
}

bool metal_df2_batch_attn_mpp_try(const Df2BatchAttnMppArgs& args, void* stream, gpu::metal::Resources res) {
    if (!metal_df2_batch_a10_mpp_enabled()) return false;
    if (args.n_reqs < 1 || args.n_reqs > 64) return false;
    if (args.n_blk != 8) return false;
    if (args.n_kv < 1 || args.n_heads < args.n_kv || (args.n_heads % args.n_kv) != 0) return false;
    const int gqa = args.n_heads / args.n_kv;
    if (gqa < 4 || (gqa % 4) != 0) return false;
    if (args.q_tiles != gqa / 4) return false;
    if (args.ring_slots <= 0) return false;
    if (args.n_spec < 0) return false;
    if (args.meta_stride < 0 || args.s_off < 0 || args.ep_off < 0) return false;
    if (!args.q || !args.kblk || !args.vblk || !args.meta || !args.part) return false;
    if (args.n_spec > 0 && (!args.spec_k || !args.spec_v)) return false;
    for (int r = 0; r < args.n_reqs; ++r) {
        if (!args.kring[r] || !args.vring[r]) return false;
    }

    const int n_tiles = args.n_kv * args.q_tiles;
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        const uint64_t kv_keys =
            uint64_t(args.window > 0 ? std::min(args.ring_slots, args.window) : args.ring_slots) +
            uint64_t(args.n_blk);
        const uint64_t q_b = uint64_t(args.n_reqs) * uint64_t(args.n_blk) * uint64_t(args.n_heads) * 128ULL * 4ULL;
        const uint64_t kv_b = uint64_t(args.n_reqs) * 2ULL * kv_keys * uint64_t(args.n_kv) * 128ULL * 2ULL;
        const uint64_t part_b = uint64_t(args.n_reqs) * uint64_t(kMaxAttnChunks) * uint64_t(n_tiles) * 32ULL * 130ULL * 4ULL;
        const uint64_t flops = 4ULL * uint64_t(args.n_reqs) * uint64_t(args.n_blk) * uint64_t(args.n_heads) * kv_keys * 128ULL;
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::Attention, q_b + kv_b + part_b, flops);
    }

    metal_detail::dispatch(kDf2BatchAttnMppLibName, df2_batch_attn_mpp_source(), kDf2BatchAttnMppKernelName,
                           args, stream, {uint32_t(args.n_reqs * n_tiles), kMaxAttnChunks, 1u}, 128u, res,
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

void metal_df2_attn_1pass_set_override(int mode) noexcept {
    g_override_df2_attn_1pass.store(mode, std::memory_order_relaxed);
}

void metal_df2_ring_cow_set_override(int mode) noexcept {
    g_override_df2_ring_cow.store(mode, std::memory_order_relaxed);
}

bool metal_df2_batch_attn_adapt_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    static const bool ok = []() noexcept {
        try {
            std::string err;
            const auto& src = df2_batch_attn_adapt_source();
            for (const char* k : kDf2BatchAttnAdaptPipelines) {
                auto* p = metal_detail::pipeline(kDf2BatchAttnAdaptLibName, src.c_str(), k, err,
                                                 /*fast_math=*/false);
                if (!p || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_df2_attn_1pass_enabled() noexcept {
    if (!df2_attn_1pass_flag_on()) return false;
    if (!df2_batch_a10_hw_capable()) return false;
    return metal_df2_batch_attn_adapt_ready();
}

bool metal_df2_ring_cow_enabled() noexcept {
    if (!df2_ring_cow_flag_on()) return false;
    if (!df2_batch_a10_hw_capable()) return false;
    return metal_df2_batch_attn_adapt_ready();
}

int metal_df2_attn_adapt_chunks(int n_reqs) noexcept {
    if (n_reqs >= 32) return 1;
    if (n_reqs >= 12) return 4;
    return int(kMaxAttnChunks);
}

bool metal_df2_batch_attn_adapt_try(const Df2BatchAttnAdaptArgs& args, size_t meta_bytes,
                                    bool use_cow, void* stream) {
    if (!df2_batch_a10_hw_capable() || !metal_df2_batch_attn_adapt_ready()) return false;
    const bool one_pass_on = metal_df2_attn_1pass_enabled();
    const bool cow_on = metal_df2_ring_cow_enabled();
    if (use_cow && !cow_on) return false;
    if (!use_cow && !one_pass_on) return false;

    if (args.n_reqs < 1 || args.n_reqs > 64) return false;
    int eff_chunks = args.n_chunks;
    if (eff_chunks == 0) {
        eff_chunks = one_pass_on ? metal_df2_attn_adapt_chunks(args.n_reqs) : int(kMaxAttnChunks);
    }
    if (eff_chunks < 1 || eff_chunks > int(kMaxAttnChunks)) return false;
    if (eff_chunks != int(kMaxAttnChunks) && !one_pass_on) return false;

    if (args.n_blk != 8) return false;
    if (args.n_kv < 1 || args.n_heads < args.n_kv || (args.n_heads % args.n_kv) != 0) return false;
    const int gqa = args.n_heads / args.n_kv;
    if (gqa < 4 || (gqa % 4) != 0) return false;
    if (args.q_tiles != gqa / 4) return false;
    if (args.ring_slots <= 0) return false;
    if (args.n_spec < 0) return false;
    if (args.meta_stride < 0 || args.s_off < 0 || args.ep_off < 0) return false;
    if (!args.q || !args.kblk || !args.vblk || !args.meta) return false;
    if (args.n_spec > 0 && (!args.spec_k || !args.spec_v)) return false;
    if (args.xq_out != nullptr && args.xd_out == nullptr) return false;
    if (!args.ao_out && !args.xh_out && !args.xq_out) return false;
    if (eff_chunks > 1 && !args.part) return false;

    for (int r = 0; r < args.n_reqs; ++r) {
        const bool has_priv_k = (args.kring[r] != nullptr);
        const bool has_priv_v = (args.vring[r] != nullptr);
        if (has_priv_k != has_priv_v) return false;
        if (!use_cow) {
            if (!has_priv_k) return false;
        } else {
            const bool has_pfx_k = (args.pfx_kring[r] != nullptr);
            const bool has_pfx_v = (args.pfx_vring[r] != nullptr);
            if (has_pfx_k != has_pfx_v) return false;
            if (!has_priv_k && !has_pfx_k) return false;
        }
    }

    const int n_tiles = args.n_kv * args.q_tiles;
    const int hq = args.n_heads * 128;
    const size_t q_bytes = size_t(args.n_reqs) * size_t(args.n_blk) * size_t(hq) * 4u;
    const size_t kvblk_bytes = size_t(args.n_reqs) * size_t(args.n_blk) * size_t(args.n_kv) * 128u * 4u;
    const size_t kv_ring_bytes = size_t(args.ring_slots) * size_t(args.n_kv) * 128u * 2u;
    const size_t tag_bytes = size_t(args.ring_slots) * 8u;
    const size_t spec_bytes = (args.n_spec > 0)
                                  ? (size_t(args.n_spec) * size_t(args.n_kv) * 128u * 4u)
                                  : 0u;
    const int max_meta_off = std::max(std::max(args.s_off, args.ep_off), args.pfx_s_off);
    const size_t min_meta_elems = size_t(std::max(
        args.n_reqs * std::max(args.meta_stride, 1),
        (args.n_reqs - 1) * std::max(args.meta_stride, 0) + max_meta_off + 1));
    const size_t eff_meta_bytes = (meta_bytes > 0u) ? meta_bytes : (std::max<size_t>(1u, min_meta_elems) * 4u);
    const size_t part_bytes =
        (eff_chunks > 1)
            ? (size_t(args.n_reqs) * size_t(eff_chunks) * size_t(n_tiles) * 32u * 130u * 4u)
            : 0u;
    const size_t ao_bytes = args.ao_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq) * 4u) : 0u;
    const size_t xh_bytes = args.xh_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq) * 2u) : 0u;
    const size_t xq_bytes = args.xq_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq)) : 0u;
    const size_t xd_bytes = args.xq_out ? (size_t(args.n_reqs * args.n_blk) * size_t(hq >> 5) * 4u) : 0u;

    Df2BatchAttnAdaptArgs a = args;
    a.n_chunks = eff_chunks;
    if (eff_chunks == 1) a.part = nullptr;

    const void* ptrs[416]{};
    gpu::metal::Access modes[416]{};
    size_t sizes[416]{};
    size_t nres = 0;
    auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p || sz == 0u) return;
        ptrs[nres] = p;
        modes[nres] = m;
        sizes[nres] = sz;
        ++nres;
    };
    add_res(a.q, gpu::metal::Access::R, q_bytes);
    add_res(a.kblk, gpu::metal::Access::R, kvblk_bytes);
    add_res(a.vblk, gpu::metal::Access::R, kvblk_bytes);
    add_res(a.meta, gpu::metal::Access::R, eff_meta_bytes);
    if (eff_chunks > 1) {
        add_res(a.part, gpu::metal::Access::W, part_bytes);
    } else {
        add_res(a.ao_out, gpu::metal::Access::W, ao_bytes);
        add_res(a.xh_out, gpu::metal::Access::W, xh_bytes);
        add_res(a.xq_out, gpu::metal::Access::W, xq_bytes);
        add_res(a.xd_out, gpu::metal::Access::W, xd_bytes);
    }
    if (a.n_spec > 0) {
        add_res(a.spec_k, gpu::metal::Access::R, spec_bytes);
        add_res(a.spec_v, gpu::metal::Access::R, spec_bytes);
    }
    for (int r = 0; r < a.n_reqs; ++r) {
        add_res(a.kring[r], gpu::metal::Access::R, kv_ring_bytes);
        add_res(a.vring[r], gpu::metal::Access::R, kv_ring_bytes);
        add_res(a.tag[r], gpu::metal::Access::R, tag_bytes);
    }
    if (use_cow) {
        const size_t pfx_start = nres;
        auto add_pfx_dedup = [&](const void* p, size_t sz) {
            if (!p || sz == 0u) return;
            for (size_t i = pfx_start; i < nres; ++i) {
                if (ptrs[i] == p) return;
            }
            add_res(p, gpu::metal::Access::R, sz);
        };
        for (int r = 0; r < a.n_reqs; ++r) {
            add_pfx_dedup(a.pfx_kring[r], kv_ring_bytes);
            add_pfx_dedup(a.pfx_vring[r], kv_ring_bytes);
            add_pfx_dedup(a.pfx_tag[r], tag_bytes);
        }
    }

    const uint64_t kv_keys =
        uint64_t(a.window > 0 ? std::min(a.ring_slots, a.window) : a.ring_slots) + uint64_t(a.n_blk);
    const uint64_t out_bytes_tot = uint64_t(ao_bytes) + uint64_t(xh_bytes) + uint64_t(xq_bytes) + uint64_t(xd_bytes);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = uint64_t(a.n_reqs) * 2ULL * kv_keys * uint64_t(a.n_kv) * 128ULL * 2ULL;
        const uint64_t flops = 4ULL * uint64_t(a.n_reqs) * uint64_t(a.n_blk) * uint64_t(a.n_heads) * kv_keys * 128ULL;
        const uint64_t w_b = (eff_chunks == 1) ? out_bytes_tot : uint64_t(part_bytes);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_bytes) + kv_b + w_b, flops});
    }

    if (eff_chunks == 1) {
        const char* kname = use_cow ? "df2_attn_adapt_batch_f16_mpp_direct_cow"
                                    : "df2_attn_adapt_batch_f16_mpp_direct";
        metal_detail::dispatch(kDf2BatchAttnAdaptLibName, df2_batch_attn_adapt_source(), kname,
                               a, stream, {uint32_t(a.n_reqs * n_tiles), 1u, 1u}, 128u,
                               {ptrs, nres, true, nullptr, modes, sizes},
                               /*threadgroup_bytes=*/0, /*fast_math=*/false);
        return true;
    }

    const char* kname = use_cow ? "df2_attn_adapt_batch_f16_mpp_chunk_cow"
                                : "df2_attn_adapt_batch_f16_mpp_chunk";
    metal_detail::dispatch(kDf2BatchAttnAdaptLibName, df2_batch_attn_adapt_source(), kname,
                           a, stream, {uint32_t(a.n_reqs * n_tiles), uint32_t(eff_chunks), 1u}, 128u,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);

    Df2BatchAttnMergeNChunkArgs ma{};
    ma.part = a.part;
    ma.meta = a.meta;
    ma.ao_out = a.ao_out;
    ma.xq_out = a.xq_out;
    ma.xd_out = a.xd_out;
    ma.xh_out = a.xh_out;
    ma.window = a.window;
    ma.n_heads = a.n_heads;
    ma.n_kv = a.n_kv;
    ma.q_tiles = a.q_tiles;
    ma.n_blk = a.n_blk;
    ma.meta_stride = a.meta_stride;
    ma.s_off = a.s_off;
    ma.n_reqs = a.n_reqs;
    ma.n_chunks = eff_chunks;

    const void* mptrs[6]{};
    gpu::metal::Access mmodes[6]{};
    size_t msizes[6]{};
    size_t mnres = 0;
    auto add_mres = [&](const void* p, gpu::metal::Access m, size_t sz) {
        if (!p || sz == 0u) return;
        mptrs[mnres] = p;
        mmodes[mnres] = m;
        msizes[mnres] = sz;
        ++mnres;
    };
    add_mres(ma.part, gpu::metal::Access::R, part_bytes);
    add_mres(ma.meta, gpu::metal::Access::R, eff_meta_bytes);
    add_mres(ma.ao_out, gpu::metal::Access::W, ao_bytes);
    add_mres(ma.xh_out, gpu::metal::Access::W, xh_bytes);
    add_mres(ma.xq_out, gpu::metal::Access::W, xq_bytes);
    add_mres(ma.xd_out, gpu::metal::Access::W, xd_bytes);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(part_bytes) + out_bytes_tot, 0ULL});
    }
    metal_detail::dispatch(kDf2BatchAttnAdaptLibName, df2_batch_attn_adapt_source(),
                           "df2_attn_merge_nchunk_f16", ma, stream,
                           {uint32_t(n_tiles * a.n_blk * 4), uint32_t(a.n_reqs), 1u}, 128u,
                           {mptrs, mnres, true, nullptr, mmodes, msizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

bool metal_df2_cow_materialize_f16(const void* pfx_kring, const void* pfx_vring, const void* pfx_tag,
                                   void* priv_kring, void* priv_vring, void* priv_tag,
                                   int ring_slots, int n_kv, int pfx_s,
                                   int pfx_epoch, int priv_epoch, bool write_tag, void* stream) {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp ||
        !metal_df2_batch_attn_adapt_ready()) {
        return false;
    }
    if (!pfx_kring || !pfx_vring || !pfx_tag || !priv_kring || !priv_vring || !priv_tag) return false;
    if (ring_slots <= 0 || n_kv < 1) return false;

    Df2CowMaterializeArgs a{};
    a.pfx_kring = pfx_kring;
    a.pfx_vring = pfx_vring;
    a.pfx_tag = pfx_tag;
    a.priv_kring = priv_kring;
    a.priv_vring = priv_vring;
    a.priv_tag = priv_tag;
    a.ring_slots = ring_slots;
    a.n_kv = n_kv;
    a.pfx_s = pfx_s;
    a.pfx_epoch = pfx_epoch;
    a.priv_epoch = priv_epoch;
    a.write_tag = write_tag ? 1 : 0;

    const size_t ring_bytes = size_t(ring_slots) * size_t(n_kv) * 128u * 2u;
    const size_t tag_bytes = size_t(ring_slots) * 8u;
    const void* ptrs[6] = {pfx_kring, pfx_vring, pfx_tag, priv_kring, priv_vring, priv_tag};
    const gpu::metal::Access modes[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::RW,
        write_tag ? gpu::metal::Access::RW : gpu::metal::Access::R};
    const size_t sizes[6] = {ring_bytes, ring_bytes, tag_bytes, ring_bytes, ring_bytes, tag_bytes};
    metal_detail::dispatch(kDf2BatchAttnAdaptLibName, df2_batch_attn_adapt_source(),
                           "df2_cow_materialize_f16", a, stream,
                           {uint32_t(ring_slots), 1u, 1u}, 128u,
                           {ptrs, 6u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

void metal_df2_large_m_set_override(int mode) noexcept {
    g_override_df2_large_m.store(mode, std::memory_order_relaxed);
}

void metal_df2_large_m_tile_set_override(int tile_id) noexcept {
    g_override_df2_large_m_tile.store(tile_id, std::memory_order_relaxed);
}

bool metal_df2_large_m_ready() noexcept {
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp ||
        topo.host_ram_bytes < kDf2LargeMMinRamBytes) {
        return false;
    }
    static const bool ok = []() noexcept {
        try {
            std::string err;
            const auto& src = df2_large_m_source();
            for (const char* k : kDf2LargeMPipelines) {
                auto* p = metal_detail::pipeline(kDf2LargeMLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (!p) return false;
                const uint32_t need = (std::strncmp(k, "df2_large_m_gemm_", 17) == 0) ? 128u : 256u;
                if (gpu::metal::max_threads(p) < need) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_df2_large_m_enabled() noexcept {
    if (!df2_large_m_flag_on()) return false;
    if (!df2_large_m_hw_capable()) return false;
    return metal_df2_large_m_ready();
}

void metal_df2_large_m_opt_set_override(int mode) noexcept {
    g_override_df2_large_m_opt.store(mode, std::memory_order_relaxed);
}

bool metal_df2_large_m_opt_ready() noexcept {
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp ||
        topo.host_ram_bytes < kDf2LargeMMinRamBytes) {
        return false;
    }
    static const bool ok = []() noexcept {
        try {
            std::string err;
            const auto& src = df2_large_m_opt_source();
            for (const char* k : kDf2LargeMOptPipelines) {
                auto* p = metal_detail::pipeline(kDf2LargeMOptLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (!p || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_df2_large_m_opt_enabled() noexcept {
    if (!df2_large_m_opt_flag_on()) return false;
    if (!metal_df2_large_m_enabled()) return false;
    return metal_df2_large_m_opt_ready();
}

size_t metal_df2_large_m_opt_scratch_allocated_bytes() noexcept {
    return df2_large_m_opt_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

uint64_t metal_df2_large_m_opt_ksk4_dispatches() noexcept {
    return g_df2_lm_opt_ksk4_dispatches.load(std::memory_order_relaxed);
}

uint64_t metal_df2_large_m_opt_ktgsm_dispatches() noexcept {
    return g_df2_lm_opt_ktgsm_dispatches.load(std::memory_order_relaxed);
}

void metal_df2_large_m_opt_reset_stats() noexcept {
    g_df2_lm_opt_ksk4_dispatches.store(0ULL, std::memory_order_relaxed);
    g_df2_lm_opt_ktgsm_dispatches.store(0ULL, std::memory_order_relaxed);
}

bool metal_df2_q8_to_i8_row(const void* w_q, const void* w_d, void* w_i8_out, float* w_s_out,
                            int n_out, int n_in, void* stream) {
    if (!metal_df2_large_m_enabled()) return false;
    if (!w_q || !w_d || !w_i8_out || !w_s_out || n_out <= 0 || n_in <= 0 || (n_in & 31) != 0) return false;

    Df2Q8ConvArgs a{};
    a.w_q = w_q;
    a.w_d = w_d;
    a.dst_w = w_i8_out;
    a.dst_s = w_s_out;
    a.no = n_out;
    a.ni = n_in;

    const void* ptrs[4] = {w_q, w_d, w_i8_out, w_s_out};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {size_t(n_out) * size_t(n_in),
                             size_t(n_out) * size_t(n_in >> 5) * 2u,
                             size_t(n_out) * size_t(n_in),
                             size_t(n_out) * sizeof(float)};
    metal_detail::dispatch(kDf2LargeMLibName, df2_large_m_source(), "df2_q8_to_i8_row", a, stream,
                           {uint32_t(n_out), 1u, 1u}, 256u, {ptrs, 4u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

bool metal_df2_large_m_half_to_i8(const void* x_h, void* x_i8_out, float* x_s_out,
                                  int ncols, int n_in, void* stream) {
    if (!metal_df2_large_m_enabled()) return false;
    if (!x_h || !x_i8_out || !x_s_out || ncols <= 0 || n_in <= 0 || (n_in & 15) != 0) return false;

    Df2HalfToI8Args a{};
    a.src = x_h;
    a.dst_q = x_i8_out;
    a.dst_s = x_s_out;
    a.rows = ncols;
    a.cols = n_in;

    const size_t xh_b = size_t(ncols) * size_t(n_in) * 2u;
    const size_t xi_b = size_t(ncols) * size_t(n_in);
    const size_t xs_b = size_t(ncols) * sizeof(float);
    const void* ptrs[3] = {x_h, x_i8_out, x_s_out};
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {xh_b, xi_b, xs_b};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, xh_b + xi_b + xs_b, 0ULL);
    }
    metal_detail::dispatch(kDf2LargeMLibName, df2_large_m_source(), "df2_large_m_half_to_i8", a, stream,
                           {uint32_t(ncols), 1u, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

bool metal_df2_large_m_gemm_i8(const void* const* w_i8, const void* const* w_s,
                               const void* x_h, void* x_i8_scratch, float* x_s_scratch,
                               float* const* ys, const int* n_outs, int n_mats,
                               int n_in, int ncols, void* stream) {
    if (!metal_df2_large_m_enabled()) return false;
    if (!w_i8 || !w_s || !x_h || !x_i8_scratch || !x_s_scratch || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 64 || n_in <= 0 || (n_in & 63) != 0) return false;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_i8[j] || !w_s[j] || !ys[j] || n_outs[j] <= 0) return false;
    }

    if (!metal_df2_large_m_half_to_i8(x_h, x_i8_scratch, x_s_scratch, ncols, n_in, stream)) {
        return false;
    }

    if (g_override_df2_large_m_tile.load(std::memory_order_relaxed) == 0 &&
        metal_df2_large_m_opt_enabled() &&
        try_dispatch_df2_large_m_opt(w_i8, w_s, x_i8_scratch, x_s_scratch, ys, n_outs, n_mats, n_in, ncols, stream)) {
        return true;
    }

    const Df2LargeMTile tile = select_df2_large_m_tile(n_outs, n_mats, ncols);
    Df2LargeMGemmArgs a{};
    a.x = x_i8_scratch;
    a.x_s = x_s_scratch;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.tile_off[0] = 0u;

    const void* ptrs[11]{};
    gpu::metal::Access modes[11]{};
    size_t sizes[11]{};
    size_t nres = 0;
    ptrs[nres] = x_i8_scratch;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in);
    ptrs[nres] = x_s_scratch;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * sizeof(float);

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        a.w[j] = w_i8[j];
        a.w_s[j] = w_s[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tile.tn - 1) / tile.tn);
        const size_t w_b = size_t(n_outs[j]) * size_t(n_in);
        const size_t ws_b = size_t(n_outs[j]) * sizeof(float);
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_i8[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        ptrs[nres] = w_s[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = ws_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += w_b + ws_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                    2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in));
    }
    char kname[48];
    std::snprintf(kname, sizeof kname, "df2_large_m_gemm_i8_%d_%d_4", tile.tm, tile.tn);
    const uint32_t gy = uint32_t((size_t(ncols) + size_t(tile.tm) - 1u) / size_t(tile.tm));
    metal_detail::dispatch(kDf2LargeMLibName, df2_large_m_source(), kname, a, stream,
                           {total_tiles, gy, 1u}, 128u, {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

}  // namespace strata::poly
