// metal/src/poly/df2_batch_a10.cpp - Opt-in Apple10 Metal 4 batched DFlash2 shared-KV MPP attention
// (df2_attn_part_batch_f16_mpp) and policy gates (STRATA_METAL_DF2_BATCH_A10_MPP, default OFF).
#include "df2_batch_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kDf2BatchAttnMppLibName = "poly_dflash2_batch_attn_mpp";
constexpr const char* kDf2BatchAttnMppKernelName = "df2_attn_part_batch_f16_mpp";
constexpr uint32_t kMaxAttnChunks = 33u;

std::atomic<int> g_override_df2_batch_a10_mpp{-1};
std::atomic<int> g_override_df2_batch_m32_nosk{-1};

bool df2_batch_a10_mpp_flag_on() noexcept {
    const int ov = g_override_df2_batch_a10_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    static const bool env_on = (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_BATCH_A10_MPP") == 1);
    return env_on;
}

bool df2_batch_a10_hw_capable() noexcept {
    return gpu::metal::optimize() &&
           metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp;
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
    device void* kring[8];
    device void* vring[8];
    device void* tag[8];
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
static_assert(sizeof(Df2BatchAttnMppArgs) == 296, "Df2BatchAttnMppArgs size mismatch");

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
    const int s = meta[req * a.meta_stride + a.s_off];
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
    const long ep = (tag != nullptr) ? (long(meta[req * a.meta_stride + a.ep_off]) << 32) : 0L;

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
    if (args.n_reqs < 1 || args.n_reqs > 8) return false;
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
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_keys =
            uint64_t(args.window > 0 ? std::min(args.ring_slots, args.window) : args.ring_slots) +
            uint64_t(args.n_blk);
        const uint64_t q_b = uint64_t(args.n_reqs) * uint64_t(args.n_blk) * uint64_t(args.n_heads) * 128ULL * 4ULL;
        const uint64_t kv_b = uint64_t(args.n_reqs) * 2ULL * kv_keys * uint64_t(args.n_kv) * 128ULL * 2ULL;
        const uint64_t part_b = uint64_t(args.n_reqs) * uint64_t(kMaxAttnChunks) * uint64_t(n_tiles) * 32ULL * 130ULL * 4ULL;
        const uint64_t flops = 4ULL * uint64_t(args.n_reqs) * uint64_t(args.n_blk) * uint64_t(args.n_heads) * kv_keys * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_b + kv_b + part_b, flops});
    }

    metal_detail::dispatch(kDf2BatchAttnMppLibName, df2_batch_attn_mpp_source(), kDf2BatchAttnMppKernelName,
                           args, stream, {uint32_t(args.n_reqs * n_tiles), kMaxAttnChunks, 1u}, 128u, res,
                           /*threadgroup_bytes=*/0, /*fast_math=*/false);
    return true;
}

}  // namespace strata::poly
