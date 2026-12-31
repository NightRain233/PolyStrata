// src/poly/moe_q6k_down_sm120.cuh - sm120-96g-linux Q6_K grouped MoE down-projection kernel (v8_256_32_ev_e).
//
// Replaces poly_down_lds_kernel<14, 512, 4> on verified sm120-96g-linux (caller-verified residency_verified,
// non-chunked, autotune ON, tiled ON) for Q6_K (d_type == 14), n_embd == 2048, n_ff == 512, R in [3..8]
// (+0 new env vars; STRATA_CUDA_AUTOTUNE=0 or STRATA_POLY_CUDA_MOE_TILED=0 rolls back atomically).
// R=1 (ovlp drop made tail +0.16 us in PDL-overlapped UD-Q4_K_XL nsys), R=2 (no clean baseline sample in
// diag_a2), R > 8, and unmeasured tiers (sm_89, sm_121, Windows WDDM, partial-cache, multi-GPU, HIP, SYCL,
// Metal) remain byte-identical.
//
// Residency / UVA note:
//   `poly_moe_fused_run()` in `engine.cpp` passes `layer_d_slots(il)` (resident GPU VRAM when `all_cached()`
//   is true, which `is_cuda_sm120_96g_linux_tier` requires). Weight bytes are strictly read-only for the kernel
//   duration, so `.nc` is safe even if a test or future caller passes read-only UVA host-mapped slabs.
//
// Recipe (Round 2 Gate 0 winner v8_256_32_ev_e on RTX PRO 6000 Blackwell sm_120a):
//   - NT = 256 (8 warps), kRb = 32 rows/CTA (grid.x = 64 vs 32), kMaxCn = 8 (eliminates chunk-2 re-reads).
//   - Blackwell 256-bit inline load (ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 -> LDG.E.NA.EFL2.256,
//     NO createpolicy.fractional -> zero ODD_UR risk, 64 regs, STACK:0 LOCAL:0, 4 CTAs/SM).
//   - Lanes 0..13 load row r0 and lanes 16..29 load row r1 (28/32 lanes active, 1 instruction per row-pair);
//     pair 0 is early-issued after pdl_wait() to overlap cold GDDR7 latency with hq staging.
//   - Per-warp SMEM scratch stores two 16B `STS.128` writes (never 32B `st.shared.v8`), so CUDA's guaranteed
//     16B `extern __shared__` alignment suffices (kHqWords*4 = 4608 B = 144*32; per-row slot = 448 B = 14*32).
//   - Total dynamic SMEM: (8 * 16 * 9 + 8 * 2 * 112) * 4 = 11,776 B (11.5 KiB, fits default 48 KiB limit).
//
// 32B v8.b32 boundary safety proof (n_ff == 512 -> d_row = 2 * 210 = 420 B, n_embd % 8 == 0, base % 32 == 0):
//   Let base = blob + down_off with (uintptr_t(base) & 31) == 0, mat_bytes = n_embd * 420.
//   Since 8 * 420 = 3360 = 105 * 32, mat_bytes is an exact multiple of 32 when (n_embd & 7) == 0.
//   For any row 0 <= r < n_embd:
//     row_addr = base + r * 420, al = row_addr & ~31 >= base, pad = row_addr - al in {0, 4, 8, ..., 28}.
//     Lanes 0..13 load [al, al + 14 * 32) = [al, al + 448):
//       - r % 8 == 0 -> pad = 0,  r <= n_embd - 8 -> al + 448 <= mat_bytes - 2912 < mat_bytes.
//       - r % 8 == 1 -> pad = 4,  r <= n_embd - 7 -> al + 448 <= mat_bytes - 2496 < mat_bytes.
//       - r % 8 == 2 -> pad = 8,  r <= n_embd - 6 -> al + 448 <= mat_bytes - 2080 < mat_bytes.
//       - r % 8 == 3 -> pad = 12, r <= n_embd - 5 -> al + 448 <= mat_bytes - 1664 < mat_bytes.
//       - r % 8 == 4 -> pad = 16, r <= n_embd - 4 -> al + 448 <= mat_bytes - 1248 < mat_bytes.
//       - r % 8 == 5 -> pad = 20, r <= n_embd - 3 -> al + 448 <= mat_bytes - 832  < mat_bytes.
//       - r % 8 == 6 -> pad = 24, r <= n_embd - 2 -> al + 448 <= mat_bytes - 416  < mat_bytes.
//       - r % 8 == 7 -> pad = 28, r <= n_embd - 1 -> al + 448 <= mat_bytes (equality at r = n_embd - 1).
//   Per-expert CTA-uniform `(uintptr_t(base) & 31u) == 0u` check falls back to exact 2B-aligned scalar loads
//   whenever any expert pointer/down_off is not 32B-aligned (e.g. +2 or +16).
#pragma once

#include "cuda_hw_topo.hpp"
#include "moe_grouped.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly::q6k_down_sm120 {

inline constexpr int kNt = 256;
inline constexpr int kRb = 32;
inline constexpr int kMaxCn = 8;
inline constexpr int kDRow512 = 2 * 210;  // 420 B
inline constexpr int kHb512 = 512 / 32;   // 16 block_q8_1 per row
inline constexpr int kHqWords = kMaxCn * kHb512 * 9;  // 1152 uint32_t (4608 B = 144 * 32 B)
inline constexpr int kRowSlotBytes = 448;  // 14 * 32 B (covers 420 B + up to 28 B pad)
inline constexpr size_t kSmemBytes =
    static_cast<size_t>(kHqWords) * sizeof(uint32_t) +
    static_cast<size_t>(kNt / 32) * 2u * static_cast<size_t>(kRowSlotBytes);  // 11,776 B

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
    if (d_type != 14 || n_tok < 3 || n_tok > 8) return false;
    if (n_embd != 2048 || n_ff != 512) return false;
    if (nt512_ov >= 0) return false;
    if (!autotune_on || !residency_verified) return false;
    return !topo.is_windows && !topo.is_wddm &&
           topo.sm_major == 12 && topo.sm_minor == 0 &&
           topo.total_vram_bytes >= (uint64_t(80) << 30);
}

#if defined(STRATA_POLY_Q6K_DOWN_SM120_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

inline bool eligible(int d_type, int n_tok, int n_embd, int n_ff, int nt512_ov,
                     bool residency_verified) noexcept {
    if (d_type != 14 || n_tok < 3 || n_tok > 8 || n_embd != 2048 || n_ff != 512 || nt512_ov >= 0) return false;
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

struct Q6W {
    int vi[QR6_K];
    int sc[QR6_K];
    float d;
};

template <int KBX>
__device__ __forceinline__ Q6W decode_smem(const uint32_t* row_u32, int lane) {
    const int half = lane >> 4;
    const int l_in_half = lane & 15;
    const int qh_idx = 8 * half + (l_in_half & 7);
    const int vh_shift = 2 * (l_in_half >> 3);
    const int sc_off = 8 * half + (l_in_half >> 2);
    Q6W r;
    uint32_t vl, vh_raw;
    if constexpr (KBX == 0) {
        vl = row_u32[lane];
        vh_raw = row_u32[32 + qh_idx];
        const uint8_t* p8 = reinterpret_cast<const uint8_t*>(row_u32) + 192;
        r.sc[0] = static_cast<int8_t>(p8[sc_off]);
        r.sc[1] = static_cast<int8_t>(p8[sc_off + 4]);
        r.d = __half2float(__ushort_as_half(static_cast<uint16_t>(row_u32[52] & 0xFFFFu)));
    } else {
        vl = __funnelshift_r(row_u32[52 + lane], row_u32[53 + lane], 16);
        vh_raw = __funnelshift_r(row_u32[84 + qh_idx], row_u32[85 + qh_idx], 16);
        const uint8_t* p8 = reinterpret_cast<const uint8_t*>(row_u32) + 402;
        r.sc[0] = static_cast<int8_t>(p8[sc_off]);
        r.sc[1] = static_cast<int8_t>(p8[sc_off + 4]);
        r.d = __half2float(__ushort_as_half(static_cast<uint16_t>(row_u32[104] >> 16)));
    }
    const int vh = static_cast<int>(vh_raw >> vh_shift);
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int vil = (static_cast<int>(vl) >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        r.vi[i] = __vsubss4(vil | vih, 0x20202020);
    }
    return r;
}

__device__ __forceinline__ Q6W load_scalar_q6(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q6_K* bq6_K = static_cast<const block_q6_K*>(vbq) + kbx;
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = b2_i32(bq6_K->ql, iqs);
    const int vh = b2_i32(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    Q6W r;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        r.sc[i] = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        r.vi[i] = __vsubss4(vil | vih, 0x20202020);
    }
    r.d = __half2float(bq6_K->d);
    return r;
}

__device__ __forceinline__ float apply_q6(const Q6W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int u = static_cast<const int*>(static_cast<const void*>(bq8_1[bq8_offset + 2 * i].qs))[iqs % QI8_1];
        const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
        sumf += d8 * (STRATA_DP4A(r.vi[i], u, 0) * r.sc[i]);
    }
    return r.d * sumf;
}

__global__ void __launch_bounds__(kNt)
q6k_down_sm120_kernel(const void* const* table_, const int32_t* ids_, const PolyMoeGroups* grp_,
                      size_t down_off, const block_q8_1* hq_, float* out_, int rr, int n_embd) {
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    const void* const* STRATA_PDL_RESTRICT table = table_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const PolyMoeGroups* STRATA_PDL_RESTRICT grp = grp_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int kWarps = kNt / 32;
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
    const int l16 = lane & 15;     // 0..13 active
    const uint8_t* blob = static_cast<const uint8_t*>(table[expert]) + down_off;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(blob) & 31u) == 0u) && ((n_embd & 7) == 0);
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(sh_u32);
    uint8_t* sw_warp = reinterpret_cast<uint8_t*>(sh_u32 + kHqWords) + warp * 2 * kRowSlotBytes;
    const int r_cta0 = static_cast<int>(blockIdx.x) * kRb;

    auto issue_pair = [&](int r0, u32x8& v, int& pad0, int& pad1) {
        const bool two = (r0 + kWarps < n_embd);
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(blob + static_cast<size_t>(r0) * kDRow512);
        const uintptr_t a1 = reinterpret_cast<uintptr_t>(blob + static_cast<size_t>(two ? (r0 + kWarps) : r0) * kDRow512);
        pad0 = static_cast<int>((a0 & 31u) >> 2);
        pad1 = static_cast<int>((a1 & 31u) >> 2);
        const uintptr_t al = (half_w == 0 ? a0 : a1) & ~uintptr_t(31u);
        if (l16 < 14) v = ld_u8_evict(reinterpret_cast<const void*>(al + static_cast<uintptr_t>(l16) * 32u));
    };

    // Early-issue pair 0 immediately after pdl_wait() so cold GDDR7 latency overlaps hq staging.
    u32x8 v0{};
    int p0a = 0, p0b = 0;
    if (aligned32 && r_cta0 + warp < n_embd) {
        issue_pair(r_cta0 + warp, v0, p0a, p0b);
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
            constexpr int kPairs = kRb / (2 * kWarps);
            for (int p = 0; p < kPairs; ++p) {
                const int r0 = r_cta0 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                u32x8 vc{};
                int pa, pb;
                if (c0 == e0 && p == 0) {
                    vc = v0; pa = p0a; pb = p0b;
                } else {
                    issue_pair(r0, vc, pa, pb);
                }
                if (l16 < 14) st_smem_u8_as_2xu4(sw_warp + half_w * kRowSlotBytes + l16 * 32, vc);
                __syncwarp();
                const uint32_t* ru0 = reinterpret_cast<const uint32_t*>(sw_warp) + pa;
                const uint32_t* ru1 = reinterpret_cast<const uint32_t*>(sw_warp + kRowSlotBytes) + pb;
                const Q6W w0a = decode_smem<0>(ru0, lane);
                const Q6W w0b = decode_smem<1>(ru0, lane);
                const Q6W w1a = decode_smem<0>(ru1, lane);
                const Q6W w1b = decode_smem<1>(ru1, lane);
#pragma unroll
                for (int j = 0; j < kMaxCn; ++j) {
                    if (j >= cn) break;
                    const block_q8_1* xk = sh + j * kHb512;
                    float s0 = 0.0f;
                    s0 += apply_q6(w0a, xk, lane);
                    s0 += apply_q6(w0b, xk + 8, lane);
                    float s1 = 0.0f;
                    s1 += apply_q6(w1a, xk, lane);
                    s1 += apply_q6(w1b, xk + 8, lane);
                    const float a = wsum(s0);
                    const float b = wsum(s1);
                    if (lane == 0) {
                        const int d = (grp != nullptr) ? static_cast<int>(grp->ent_slot[c0 + j]) : (c0 + j);
                        out[static_cast<size_t>(d) * n_embd + r0] = a;
                        if (two) out[static_cast<size_t>(d) * n_embd + r1] = b;
                    }
                }
                __syncwarp();
            }
        } else {
            // Unaligned blob/down_off (e.g. +2 or +16) or n_embd % 8 != 0 fallback: exact 2B-aligned scalar loads.
            for (int p = 0; p < kRb / (2 * kWarps); ++p) {
                const int r0 = r_cta0 + p * (2 * kWarps) + warp;
                const int r1 = r0 + kWarps;
                if (r0 >= n_embd) break;
                const bool two = (r1 < n_embd);
                const uint8_t* w0 = blob + static_cast<size_t>(r0) * kDRow512;
                const uint8_t* w1 = blob + static_cast<size_t>(two ? r1 : r0) * kDRow512;
                float s0[kMaxCn], s1[kMaxCn];
#pragma unroll
                for (int j = 0; j < kMaxCn; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
                for (int k = lane; k < 64; k += 32) {
                    const int kbx = k >> 5;
                    const int iqs = k & 31;
                    {
                        const Q6W rw0 = load_scalar_q6(w0, kbx, iqs);
#pragma unroll
                        for (int j = 0; j < kMaxCn; ++j) {
                            if (j >= cn) break;
                            s0[j] += apply_q6(rw0, sh + j * kHb512 + kbx * 8, iqs);
                        }
                    }
                    {
                        const Q6W rw1 = load_scalar_q6(w1, kbx, iqs);
#pragma unroll
                        for (int j = 0; j < kMaxCn; ++j) {
                            if (j >= cn) break;
                            s1[j] += apply_q6(rw1, sh + j * kHb512 + kbx * 8, iqs);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < kMaxCn; ++j) {
                    if (j >= cn) break;
                    const float a = wsum(s0[j]);
                    const float b = wsum(s1[j]);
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
    strata::kernels::launch_pdl(q6k_down_sm120_kernel, grid, dim3(kNt), kSmemBytes, s,
                                table, ids, grp, down_off, hq, out, rr, n_embd);
    return true;
}

#endif  // STRATA_POLY_Q6K_DOWN_SM120_IMPL && CUDA

}  // namespace strata::poly::q6k_down_sm120
