// src/poly/moe_q5k_down_sm120.cuh - sm120-96g-linux Q5_K grouped MoE down-projection kernel (q5d_v8_128_16_ev_e).
//
// Replaces poly_down_lds_kernel<13, 512, 4> on verified sm120-96g-linux (caller-verified residency_verified,
// non-chunked, autotune ON, tiled ON) for Q5_K (d_type == 13), n_embd == 2048, n_ff == 512, R in [3..8]
// (+0 new env vars; STRATA_CUDA_AUTOTUNE=0 or STRATA_POLY_CUDA_MOE_TILED=0 rolls back atomically).
// Unmeasured tiers (sm_89, sm_121, Windows WDDM, partial-cache, multi-GPU, HIP, SYCL, Metal), R < 3, and
// R > 8 remain byte-identical.
//
// Root cause fixed (Track A4 Gate 0 on RTX PRO 6000 Blackwell sm_120a):
//   VDR_Q5_K == 2 -> n_items = (512 / 256) * 16 = 32 (NOT use_sub16!), so poly_down_lds_kernel<13, 512, 4>
//   falls into the non-512 j0+=2 scalar loop with MAX_CN=4 and get_int_b2 loads, re-reading Q5_K weights
//   up to 4x at cn=8. This kernel uses MAX_CN=8 and single-pass 256-bit LDG.E.NA.EFL2.256 row loads.
//
// Residency / UVA note:
//   `poly_moe_fused_run()` in `engine.cpp` passes `layer_d_slots(il)` (resident GPU VRAM when `all_cached()`
//   is true, which `residency_verified` enforces on the non-chunked path only). Weight bytes are strictly
//   read-only for the kernel duration, so `.nc` is safe even if a test passes read-only UVA host-mapped slabs.
//
// Recipe (Track A4 Gate 0 winner q5d_v8_128_16_ev_e on RTX PRO 6000 Blackwell sm_120a):
//   - NT = 128 (4 warps), kRb = 16 rows/CTA (grid.x = 128 vs 32), kMaxCn = 8 (eliminates chunk-2 re-reads).
//   - Blackwell 256-bit inline load (ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 -> LDG.E.NA.EFL2.256,
//     guarded on __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13; NO createpolicy.fractional -> ODD_UR=0,
//     56 regs, STACK:0 LOCAL:0). CUDA 12.x uses a 2x uint4 __ldg fallback (verified on CUDA 12.4 & 12.8).
//   - Lanes 0..10 load row r0 and lanes 16..26 load row r1 (22/32 lanes active, 1 instruction per row-pair);
//     pair 0 is early-issued after pdl_wait() to overlap cold GDDR7 latency with hq staging.
//   - Per-warp SMEM scratch stores two 16B `STS.128` writes (never 32B `st.shared.v8`), so CUDA's guaranteed
//     16B `extern __shared__` alignment suffices (kHqWords*4 = 4608 B = 144*32; per-row slot = 352 B = 11*32).
//   - Total dynamic SMEM: (8 * 16 * 9 + 4 * 2 * 88) * 4 = 7,424 B (7.25 KiB, fits default 48 KiB limit).
//
// Exact 32B v8.b32 boundary safety proof (n_ff == 512 -> d_row = 2 * 176 = 352 B = 11 * 32 B):
//   Let base = blob + down_off with (uintptr_t(base) & 31) == 0.
//   Since 352 == 11 * 32, every row address `row_addr = base + r * 352` (0 <= r < n_embd) is already an exact
//   multiple of 32 with ZERO padding and ZERO __funnelshift_r. Lanes 0..10 read `[row_addr, row_addr + 352)`,
//   which equals `[r * 352, (r + 1) * 352)` strictly inside `[0, n_embd * 352)` with zero over-read bytes on
//   either edge (including r = 0 and r = n_embd - 1).
//   Per-expert CTA-uniform `(uintptr_t(base) & 31u) == 0u` check falls back to exact 2B-aligned scalar loads
//   whenever any expert pointer/down_off is not 32B-aligned (e.g. +2, +4, or +16).
#pragma once

#include "cuda_hw_topo.hpp"
#include "moe_grouped.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly::q5k_down_sm120 {

inline constexpr int kNt = 128;
inline constexpr int kRb = 16;
inline constexpr int kMaxCn = 8;
inline constexpr int kDRow512 = 2 * 176;              // 352 B = 11 * 32 B exact
inline constexpr int kHb512 = 512 / 32;               // 16 block_q8_1 per row
inline constexpr int kHqWords = kMaxCn * kHb512 * 9;  // 1152 uint32_t (4608 B = 144 * 32 B)
inline constexpr int kRowSlotBytes = 352;             // 11 * 32 B (zero padding)
inline constexpr size_t kSmemBytes =
    static_cast<size_t>(kHqWords) * sizeof(uint32_t) +
    static_cast<size_t>(kNt / 32) * 2u * static_cast<size_t>(kRowSlotBytes);  // 7,424 B

inline std::atomic<uint64_t>& launch_counter_ref() noexcept {
    static std::atomic<uint64_t> c{0};
    return c;
}

inline uint64_t launch_count_for_test() noexcept {
    return launch_counter_ref().load(std::memory_order_relaxed);
}

inline void reset_launch_count_for_test() noexcept {
    launch_counter_ref().store(0, std::memory_order_relaxed);
}

/// Pure eligibility predicate (safe on all hosts/backends and unit tests).
inline constexpr bool eligible_pure(const cuda_detail::CudaHwTopo& topo,
                                    bool residency_verified,
                                    bool autotune_on,
                                    int d_type, int n_tok, int n_embd, int n_ff,
                                    int nt512_ov) noexcept {
    if (d_type != 13 || n_tok < 3 || n_tok > 8) return false;
    if (n_embd != 2048 || n_ff != 512) return false;
    if (nt512_ov >= 0) return false;
    if (!autotune_on || !residency_verified) return false;
    return !topo.is_windows && !topo.is_wddm &&
           topo.sm_major == 12 && topo.sm_minor == 0 &&
           topo.total_vram_bytes >= (uint64_t(80) << 30);
}

#if defined(STRATA_POLY_Q5K_DOWN_SM120_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

inline bool eligible(int d_type, int n_tok, int n_embd, int n_ff, int nt512_ov,
                     bool residency_verified) noexcept {
    if (d_type != 13 || n_tok < 3 || n_tok > 8 || n_embd != 2048 || n_ff != 512 || nt512_ov >= 0) return false;
    if (!residency_verified || !cuda_detail::cuda_autotune_enabled() || !poly_moe_fused_tiled_enabled()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const auto& topo = cuda_detail::cuda_hw_topo(dev);
    return eligible_pure(topo, residency_verified, /*autotune_on=*/true, d_type, n_tok, n_embd, n_ff, nt512_ov);
}

struct u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_u8_evict(const void* p) {
    u32x8 o;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(o.v[0]), "=r"(o.v[1]), "=r"(o.v[2]), "=r"(o.v[3]),
          "=r"(o.v[4]), "=r"(o.v[5]), "=r"(o.v[6]), "=r"(o.v[7])
        : "l"(p));
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = __ldg(q);
    const uint4 b = __ldg(q + 1);
    o.v[0] = a.x; o.v[1] = a.y; o.v[2] = a.z; o.v[3] = a.w;
    o.v[4] = b.x; o.v[5] = b.y; o.v[6] = b.z; o.v[7] = b.w;
#endif
    return o;
}

__device__ __forceinline__ void st_smem_u8_as_2xu4(void* s, const u32x8& x) {
    // Two 16B STS.128 stores (never 32B st.shared.v8) so 16B extern __shared__ alignment is always valid.
    uint4* dst = reinterpret_cast<uint4*>(s);
    dst[0] = make_uint4(x.v[0], x.v[1], x.v[2], x.v[3]);
    dst[1] = make_uint4(x.v[4], x.v[5], x.v[6], x.v[7]);
}

__device__ __forceinline__ int b2_i32(const void* x, int i32) {
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    return static_cast<int>(x16[2 * i32 + 0]) | (static_cast<int>(x16[2 * i32 + 1]) << 16);
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void scale_min_b2(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ void scale_min_u32(const uint32_t* sc_u32, int bq8_offset, uint16_t aux[2]) {
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (sc_u32[0] >> 16) : (sc_u32[0] & 0xFFFFu);
    const uint32_t s2 = jm ? (sc_u32[1] >> 16) : (sc_u32[1] & 0xFFFFu);
    const uint32_t s4 = jm ? (sc_u32[2] >> 16) : (sc_u32[2] & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

struct Q5W {
    int vl[2];
    int vh[2];
    uint16_t aux[2];
    half2 dm;
};

__device__ __forceinline__ Q5W decode_smem_q5(const uint32_t* row_u32, int kbx, int iqs) {
    // block_q5_K = 176 B = 44 u32: dm @ 0, scales @ 1..3, qh @ 4..11, qs @ 12..43.
    const uint32_t* b = row_u32 + kbx * 44;
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int q_sub = (iqs / 2) % 4;
    Q5W r;
    r.vl[0] = static_cast<int>(b[12 + 4 * bq8_offset + q_sub]);
    r.vl[1] = static_cast<int>(b[12 + 4 * bq8_offset + q_sub + 4]);
    r.vh[0] = static_cast<int>(b[4 + q_sub]) >> bq8_offset;
    r.vh[1] = static_cast<int>(b[4 + q_sub + 4]) >> bq8_offset;
    scale_min_u32(b + 1, bq8_offset, r.aux);
    r.dm = *reinterpret_cast<const half2*>(b);
    return r;
}

__device__ __forceinline__ Q5W load_scalar_q5(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q5_K* b = static_cast<const block_q5_K*>(vbq) + kbx;
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const uint8_t* ql = b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4);
    const uint8_t* qh = b->qh + 4 * ((iqs / 2) % 4);
    Q5W r;
    r.vl[0] = b2_i32(ql, 0);
    r.vl[1] = b2_i32(ql, 4);
    r.vh[0] = b2_i32(qh, 0) >> bq8_offset;
    r.vh[1] = b2_i32(qh, 4) >> bq8_offset;
    scale_min_b2(b->scales, bq8_offset, r.aux);
    const uint32_t dm_bits = static_cast<uint32_t>(b2_i32(&b->dm, 0));
    r.dm = *reinterpret_cast<const half2*>(&dm_bits);
    return r;
}

__device__ __forceinline__ float apply_q5(const Q5W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    int u[2 * QR5_K];
    float d8[QR5_K];
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (r.vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (r.vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
        const int dot1 = STRATA_DP4A(vl0i | vh0i, u[2 * i + 0], STRATA_DP4A(vl1i | vh1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(r.dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__global__ void __launch_bounds__(kNt)
q5k_down_sm120_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                      size_t down_off, const block_q8_1* hq_, float* out_, int rr, int n_embd) {
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int kWarps = kNt / 32;  // 4 warps
    extern __shared__ __align__(16) uint32_t sh_u32[];

    const int g = static_cast<int>(blockIdx.y);
    int e0, e1, expert;
    if (grp != nullptr) {
        if (g >= grp->n_groups) return;
        e0 = static_cast<int>(grp->grp_start[g]);
        e1 = static_cast<int>(grp->grp_start[g + 1]);
        if (e0 >= e1) return;
        expert = grp->grp_expert[g];
    } else {
        if (g >= rr) return;
        e0 = g;
        e1 = g + 1;
        expert = ids[g];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half_w = lane >> 4;  // 0 -> row r0, 1 -> row r1
    const int l16 = lane & 15;     // 0..10 active (11 * 32 B = 352 B exact)
    const int kbx = lane >> 4;
    const int iqs = 2 * (lane & 15);

    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]) + down_off;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(blob) & 31u) == 0u);
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_u32);
    uint8_t* sw_warp = reinterpret_cast<uint8_t*>(sh_u32 + kHqWords) + warp * 2 * kRowSlotBytes;
    const int r_cta0 = static_cast<int>(blockIdx.x) * kRb;

    auto issue_pair = [&](int r0, u32x8& v) {
        const bool two = (r0 + kWarps < n_embd);
        const uint8_t* p = blob + static_cast<size_t>(half_w == 0 ? r0 : (two ? (r0 + kWarps) : r0)) * kDRow512;
        if (l16 < 11) v = ld_u8_evict(p + static_cast<size_t>(l16) * 32u);
    };

    // Early-issue pair 0 immediately after pdl_wait() so cold GDDR7 latency overlaps hq staging.
    u32x8 v0{};
    if (aligned32 && r_cta0 + warp < n_embd) {
        issue_pair(r_cta0 + warp, v0);
    }

    for (int c0 = e0; c0 < e1; c0 += kMaxCn) {
        const int cn = min(kMaxCn, e1 - c0);
        if (c0 != e0) __syncthreads();
        {
            const int* src = reinterpret_cast<const int*>(hq + static_cast<size_t>(c0) * kHb512);
            int* dst = reinterpret_cast<int*>(sh_u32);
            for (int i = tid; i < cn * kHb512 * 9; i += kNt) dst[i] = src[i];
        }
        __syncthreads();

        if (aligned32) {
            constexpr int kPairs = kRb / (2 * kWarps);  // 2
            for (int p = 0; p < kPairs; ++p) {
                const int r0 = r_cta0 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                u32x8 vc{};
                if (c0 == e0 && p == 0) {
                    vc = v0;
                } else {
                    issue_pair(r0, vc);
                }
                if (l16 < 11) st_smem_u8_as_2xu4(sw_warp + half_w * kRowSlotBytes + l16 * 32, vc);
                __syncwarp();
                const Q5W w0 = decode_smem_q5(reinterpret_cast<const uint32_t*>(sw_warp), kbx, iqs);
                const Q5W w1 = decode_smem_q5(reinterpret_cast<const uint32_t*>(sw_warp + kRowSlotBytes), kbx, iqs);
#pragma unroll
                for (int j = 0; j < kMaxCn; ++j) {
                    if (j >= cn) break;
                    const block_q8_1* xk = sh + j * kHb512 + kbx * 8;
                    const float a = wsum(apply_q5(w0, xk, iqs));
                    const float b = wsum(apply_q5(w1, xk, iqs));
                    if (lane == 0) {
                        const int d = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        out[static_cast<size_t>(d) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(d) * n_embd + r1] = b;
                    }
                }
                __syncwarp();
            }
        } else {
            // Unaligned blob/down_off (e.g. +2, +4, or +16) fallback: exact 2B-aligned scalar loads.
            for (int p = 0; p < kRb / (2 * kWarps); ++p) {
                const int r0 = r_cta0 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                const Q5W w0 = load_scalar_q5(blob + static_cast<size_t>(r0) * kDRow512, kbx, iqs);
                const Q5W w1 = load_scalar_q5(blob + static_cast<size_t>(two ? r1 : r0) * kDRow512, kbx, iqs);
#pragma unroll
                for (int j = 0; j < kMaxCn; ++j) {
                    if (j >= cn) break;
                    const block_q8_1* xk = sh + j * kHb512 + kbx * 8;
                    const float a = wsum(apply_q5(w0, xk, iqs));
                    const float b = wsum(apply_q5(w1, xk, iqs));
                    if (lane == 0) {
                        const int d = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        out[static_cast<size_t>(d) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(d) * n_embd + r1] = b;
                    }
                }
            }
        }
    }
}

inline bool maybe_launch(int d_type, int n_tok, int n_embd, int n_ff, int nt512_ov, bool residency_verified,
                         const void* const* table, const int32_t* ids, const PolyMoeGroups* grp,
                         size_t down_off, const block_q8_1* hq, float* out, int rr, cudaStream_t s) {
    if (!eligible(d_type, n_tok, n_embd, n_ff, nt512_ov, residency_verified)) return false;
    launch_counter_ref().fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>((n_embd + kRb - 1) / kRb), static_cast<unsigned>(rr));
    strata::kernels::launch_pdl(q5k_down_sm120_kernel, grid, dim3(kNt), kSmemBytes, s,
                                table, ids, grp, down_off, hq, out, rr, n_embd);
    return true;
}

#endif  // STRATA_POLY_Q5K_DOWN_SM120_IMPL && CUDA

}  // namespace strata::poly::q5k_down_sm120
