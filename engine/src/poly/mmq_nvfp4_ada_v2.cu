// src/poly/mmq_nvfp4_ada_v2.cu - Dedicated Ada Lovelace (sm_89) W2_X1_smem (2-CTA/SM)
// native open-source block_nvfp4 (type 40) grouped & flattened-tile MoE prefill kernels.
//
// Builds ONLY on CUDA (registered under strata_poly_nvfp4_ada in strata_poly.cmake).
// Uses 16-byte cp.async.cg.shared.global double-buffered 4-block (K=256 = 144 B = 9 * 16 B) weight rows
// (W_STAGES = 2 -> 36,864 B) + single-stage K=64 activation rows via LDG.128 -> reg -> STS.128
// (X_STAGES = 1 -> 9,216 B, 0 cp.async groups for X) in 46,080 B main SMEM (total 46,336..48,896 B <= 48 KiB
// -> 2 CTAs/SM on sm_89 with PreferredSharedMemoryCarveout = 100 configured in check_ptx80()).
// Includes L2-gated (>= 48 MiB) GU_swz4 (GROUP_N=4, STRIP_T=64) CTA swizzle on flattened paired Gate+Up
// SwiGLU kernels, and Down_dir direct register -> FP32 atomicAdd scatter epilogue for total_rows <= 32768.

#include "mmq_nvfp4_ada_v2.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "nvfp4_ada_dev.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly::nvfp4_ada_v2 {

namespace {

using namespace strata::poly::nvfp4_ada;
using namespace strata::poly::nvfp4_ada_dev;

constexpr int kCtaN = 128;
constexpr int kCtaM = 64;
constexpr int kWarpsN = 4;
constexpr int kWarpsM = 2;
constexpr int kThreads = kWarpsN * kWarpsM * 32;        // 256
constexpr int kWRow4Bytes = 144;                        // 4 * 36 B = 9 * 16 B (16B-aligned per row!)
constexpr int kXRowBytes = 144;                         // 64 * 2 B = 128 B + 16 B bank-conflict pad
constexpr int kWStageBytes = kCtaN * kWRow4Bytes;       // 18,432 B per W4 stage
constexpr int kWStages = 2;                             // W_STAGES = 2 (cp.async.cg double-buffered)
constexpr int kWSmemBytes = kWStages * kWStageBytes;    // 36,864 B
constexpr int kXSmemBytes = kCtaM * kXRowBytes;         //  9,216 B (X_STAGES = 1)
constexpr int kSmemBytes = kWSmemBytes + kXSmemBytes;   // 46,080 B main SMEM
constexpr int kOutStride = kCtaN + 4;                   // 64 * 132 * 4 = 33,792 B <= 46,080 B
constexpr int kMaxStaticSmemBytes = 49152;              // 48 KiB per CTA (2 CTAs/SM with carveout=100)
constexpr int kMaxDevs = 64;
constexpr int kSwz4MinL2Bytes = 48 << 20;               // 48 MiB L2 threshold for GU_swz4
constexpr int64_t kDirectScatterMaxRows = 32768;        // <= 32768 total_rows uses direct reg -> atomicAdd

static_assert(kCtaM * kOutStride * static_cast<int>(sizeof(float)) <= kSmemBytes,
              "output transpose tile must fit inside main SMEM");
static_assert(kSmemBytes + kCtaM * static_cast<int>(sizeof(int32_t)) <= kMaxStaticSmemBytes,
              "non-Q64 non-direct static SMEM must be <= 49152 B");
static_assert(kSmemBytes + kCtaM * static_cast<int>(sizeof(int32_t)) +
                  kCtaM * static_cast<int>(sizeof(int32_t)) + kCtaM * static_cast<int>(sizeof(float)) <=
                  kMaxStaticSmemBytes,
              "non-Q64 direct-scatter static SMEM must be <= 49152 B");
static_assert(kSmemBytes + kCtaM * static_cast<int>(sizeof(int32_t)) +
                  2 * 4 * kCtaM * static_cast<int>(sizeof(float)) +
                  kCtaM * static_cast<int>(sizeof(int32_t)) + kCtaM * static_cast<int>(sizeof(float)) <=
                  kMaxStaticSmemBytes,
              "Q64 direct-scatter static SMEM must be <= 49152 B");

std::atomic<int> g_l2_bytes[kMaxDevs] = {};
std::atomic<uint8_t> g_carveout_set[kMaxDevs] = {};
std::atomic<int> g_swz4_override{-1};  // -1 = auto (L2 >= 48 MiB), 0 = off, 1 = on (test-only)

inline cudaStream_t to_stream(void* s) noexcept { return reinterpret_cast<cudaStream_t>(s); }

inline bool launch_ok() noexcept { return cudaGetLastError() == cudaSuccess; }

inline bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureImplicit ||
           e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureIsolation;
}

// Lazily caches cudaDevAttrL2CacheSize per device; fail-closed to 0 on capture/error without leaking sticky errors.
int device_l2_bytes(void* stream) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return 0;
    }
    const int cached = g_l2_bytes[dev].load(std::memory_order_acquire);
    if (cached > 0) return cached;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(to_stream(stream), &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        if (!pending) (void) cudaGetLastError();
        return 0;
    }

    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
        if (!pending) (void) cudaGetLastError();
        return 0;
    }
    g_l2_bytes[dev].store(l2, std::memory_order_release);
    return l2;
}

inline bool should_use_swz4(int64_t n_ff, int max_tiles, void* stream) noexcept {
    const int64_t num_n = n_ff / 64;
    if (num_n < 4 || max_tiles <= 0 || max_tiles > INT_MAX / std::max<int64_t>(1, num_n)) return false;
    const int ov = g_swz4_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return device_l2_bytes(stream) >= kSwz4MinL2Bytes;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// GU_swz4 (GROUP_N = 4, STRIP_T = 64) CTA coordinate mapping for flattened paired Gate+Up kernels.
// Visits every (tile_idx, blk) in [0, min(*num_tiles, gridDim.y)) x [0, n_ff / 64) exactly once.
template <bool SWZ4>
__device__ __forceinline__ bool map_gu_cta(const int32_t* __restrict__ num_tiles_ptr, int n_ff, int& tile_idx,
                                           int& blk) {
    if constexpr (SWZ4) {
        const int n_tiles = min(*num_tiles_ptr, static_cast<int>(gridDim.y));
        if (n_tiles <= 0) return false;
        const int num_n = n_ff >> 6;
        const int linear_id = static_cast<int>(blockIdx.y) * num_n + static_cast<int>(blockIdx.x);
        if (linear_id >= n_tiles * num_n) return false;
        const int strip_ctas = 64 * num_n;
        const int strip_id = linear_id / strip_ctas;
        const int in_strip = linear_id - strip_id * strip_ctas;
        const int t_start = strip_id * 64;
        const int t_len = min(64, n_tiles - t_start);
        const int gn_ctas = t_len * 4;
        const int n_grp = in_strip / gn_ctas;
        const int rem = in_strip - n_grp * gn_ctas;
        const int n0 = n_grp * 4;
        const int n_len = min(4, num_n - n0);
        const int t_off = rem / n_len;
        tile_idx = t_start + t_off;
        blk = n0 + (rem - t_off * n_len);
        return true;
    } else {
        tile_idx = static_cast<int>(blockIdx.y);
        if (tile_idx >= *num_tiles_ptr) return false;
        blk = static_cast<int>(blockIdx.x);
        return true;
    }
}

// Core 2-CTA/SM W2_X1_smem tile compute:
//   - DIRECT_SCATTER == false: writes [CTA_M, CTA_N + 4] FP32 into `smem_raw` after synchronizing.
//   - DIRECT_SCATTER == true : skips SMEM transpose and atomicAdds scaled FP32 registers directly into `dst`.
// Caller MUST verify: k_cols >= 256, k_cols % 256 == 0, w_base % 16 == 0, x_f16 % 16 == 0.
template <int CTA_M, int WARPS_N, int WARPS_M, bool PAIRED_GU, bool Q64, bool DIRECT_SCATTER>
__device__ __forceinline__ void ada_v2_tile_core(uint8_t* __restrict__ smem_raw, int32_t* __restrict__ s_xr,
                                                 const uint8_t* __restrict__ w_base, int w_rows, int k_cols,
                                                 const __half* __restrict__ x_f16, const int32_t* __restrict__ from,
                                                 int r0, int t0, int b1, int n_ff_pair = 0,
                                                 const float* __restrict__ back_ptr = nullptr,
                                                 float* __restrict__ s_back_buf = nullptr,
                                                 const int32_t* __restrict__ ids = nullptr,
                                                 const float* __restrict__ row_w = nullptr,
                                                 float* __restrict__ dst = nullptr, int64_t ld_dst = 0,
                                                 int32_t* __restrict__ s_tok = nullptr,
                                                 float* __restrict__ s_sc = nullptr) {
    static_assert(WARPS_N * WARPS_M * 32 == kThreads, "256 threads required");
    static_assert(!DIRECT_SCATTER || !PAIRED_GU, "DIRECT_SCATTER is not used with PAIRED_GU");
    constexpr int WM_N = kCtaN / WARPS_N;
    constexpr int WN_M = CTA_M / WARPS_M;
    constexpr int W_TILES = WM_N / 16;
    constexpr int M_TILES = WN_M / 8;
    constexpr int kXTotalVecs = CTA_M * 8;
    constexpr int kXRegs = (kXTotalVecs + kThreads - 1) / kThreads;  // 2 for CTA_M=64, 1 for 32/16

    uint8_t* const smem_x = smem_raw + kWSmemBytes;  // offset 2 * kWStageBytes (36,864 B)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp % WARPS_N, warp_m = warp / WARPS_N;
    const int g = lane >> 2, t = lane & 3;

    if (tid < CTA_M) {
        const int r = t0 + tid;
        const bool valid = (r < b1);
        const int xr = valid ? (from ? from[r] : r) : -1;
        s_xr[tid] = xr;
        if constexpr (DIRECT_SCATTER) {
            s_tok[tid] = valid ? ids[r] : -1;
            s_sc[tid] = valid ? (Q64 ? (kWeightInvPreScale * row_w[r])
                                     : (back_ptr[xr] * (kWeightInvPreScale * row_w[r])))
                              : 0.0f;
        }
    }
    __syncthreads();

    const int n_steps = k_cols >> 6;  // multiple of 4
    const size_t w_row_bytes = static_cast<size_t>(n_steps) * kBlockBytes;  // multiple of 144 B (16 B)

    auto issue_w4 = [&](int w_st, int g4) {
        // 128 rows * 9 uint4/row = 1,152 16B transfers across 256 threads (~4.5/thread).
        constexpr int kVecsPerRow = kWRow4Bytes / 16;    // 9
        constexpr int kTotalVecs = kCtaN * kVecsPerRow;  // 1,152
        uint8_t* const smem_w_dst = smem_raw + w_st * kWStageBytes;
        const size_t k_byte_off = static_cast<size_t>(g4) * kBlockBytes;
#pragma unroll
        for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
            const int row_l = idx / kVecsPerRow;
            const int j = idx - row_l * kVecsPerRow;
            uint8_t* dst_w = smem_w_dst + row_l * kWRow4Bytes + j * 16;
            const int r = PAIRED_GU ? ((row_l < 64) ? (r0 + row_l) : (n_ff_pair + r0 + (row_l - 64))) : (r0 + row_l);
            if (PAIRED_GU || r < w_rows) {
                const uint8_t* src_w = w_base + static_cast<size_t>(r) * w_row_bytes + k_byte_off + j * 16;
                cp_async_cg_16(smem_u32(dst_w), src_w);
            } else {
                *reinterpret_cast<uint4*>(dst_w) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 x_reg[kXRegs];

    auto load_x1_regs = [&](int step) {
        const size_t k_h_off = static_cast<size_t>(step) * 64u;
#pragma unroll
        for (int u = 0; u < kXRegs; ++u) {
            const int idx = tid + u * kThreads;
            if (idx < kXTotalVecs) {
                const int m = idx >> 3;
                const int j = idx & 7;
                const int xr = s_xr[m];
                x_reg[u] = (xr >= 0)
                               ? __ldg(reinterpret_cast<const uint4*>(
                                     x_f16 + static_cast<size_t>(xr) * static_cast<size_t>(k_cols) + k_h_off + j * 8))
                               : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_x1_regs = [&]() {
#pragma unroll
        for (int u = 0; u < kXRegs; ++u) {
            const int idx = tid + u * kThreads;
            if (idx < kXTotalVecs) {
                const int m = idx >> 3;
                const int j = idx & 7;
                *reinterpret_cast<uint4*>(smem_x + m * kXRowBytes + j * 16) = x_reg[u];
            }
        }
    };

    auto preload_s_back = [&](int w_st, int g4) {
        if constexpr (Q64) {
            float* const sb_dst = s_back_buf + w_st * (4 * kCtaM);
            const int sb_idx = tid >> 6;  // 0..3
            const int m_idx = tid & 63;   // 0..63
            if (m_idx < CTA_M) {
                const int xr = s_xr[m_idx];
                sb_dst[sb_idx * kCtaM + m_idx] =
                    (xr >= 0)
                        ? __ldg(back_ptr + static_cast<size_t>(xr) * static_cast<size_t>(n_steps) + (g4 + sb_idx))
                        : 0.0f;
            }
        }
    };

    float facc[W_TILES][M_TILES][4];
    uint32_t hacc[W_TILES][M_TILES][2];
#pragma unroll
    for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            facc[wm][wn][0] = facc[wm][wn][1] = facc[wm][wn][2] = facc[wm][wn][3] = 0.0f;
            hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
        }
    }

    // Prologue: prime W stage 0 (g4=0), X step 0 (LDG.128 -> reg -> STS.128), and Q64 s_back stage 0.
    issue_w4(0, 0);
    cp_async_commit();
    load_x1_regs(0);
    preload_s_back(0, 0);
    store_x1_regs();
    cp_async_wait<0>();
    __syncthreads();

    for (int g4 = 0; g4 < n_steps; g4 += 4) {
        const int cur_w = (g4 >> 2) & 1;
        const int nxt_w = cur_w ^ 1;
        const bool has_next = (g4 + 4 < n_steps);
        if (has_next) {
            issue_w4(nxt_w, g4 + 4);
            cp_async_commit();
            preload_s_back(nxt_w, g4 + 4);
        }

        const uint8_t* const smem_w_cur = smem_raw + cur_w * kWStageBytes;

#pragma unroll
        for (int sb4 = 0; sb4 < 4; ++sb4) {
            const int step = g4 + sb4;
            // Overlap next X LDG.128 into registers with current 4-subblock MMA compute (0 cp.async groups for X).
            if (step + 1 < n_steps) {
                load_x1_regs(step + 1);
            }

            const half2 kPreScaleH2 = __float2half2_rn(kWeightPreScale);
            half2 da01[W_TILES], da23[W_TILES], db01[W_TILES], db23[W_TILES];
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
                const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
                const uint32_t w_da =
                    *reinterpret_cast<const uint32_t*>(smem_w_cur + r_a * kWRow4Bytes + sb4 * kBlockBytes);
                const uint32_t w_db =
                    *reinterpret_cast<const uint32_t*>(smem_w_cur + r_b * kWRow4Bytes + sb4 * kBlockBytes);
                da01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_da), static_cast<uint8_t>(w_da >> 8),
                                                   kPreScaleH2);
                da23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_da >> 16), static_cast<uint8_t>(w_da >> 24),
                                                   kPreScaleH2);
                db01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_db), static_cast<uint8_t>(w_db >> 8),
                                                   kPreScaleH2);
                db23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_db >> 16), static_cast<uint8_t>(w_db >> 24),
                                                   kPreScaleH2);
            }

#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a_frag[W_TILES][4];
#pragma unroll
                for (int wm = 0; wm < W_TILES; ++wm) {
                    const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
                    const uint16_t b2_a = *reinterpret_cast<const uint16_t*>(
                        smem_w_cur + r_a * kWRow4Bytes + sb4 * kBlockBytes + 4 + 8 * sb + 2 * t);
                    const uint16_t b2_b = *reinterpret_cast<const uint16_t*>(
                        smem_w_cur + r_b * kWRow4Bytes + sb4 * kBlockBytes + 4 + 8 * sb + 2 * t);
                    half2 hlo_a, hhi_a, hlo_b, hhi_b;
                    e2m1_b2_to_h2x2(b2_a, hlo_a, hhi_a);
                    e2m1_b2_to_h2x2(b2_b, hlo_b, hhi_b);
                    const half2 sa = (sb == 0) ? __low2half2(da01[wm]) : (sb == 1) ? __high2half2(da01[wm])
                                   : (sb == 2) ? __low2half2(da23[wm]) : __high2half2(da23[wm]);
                    const half2 sb_s = (sb == 0) ? __low2half2(db01[wm]) : (sb == 1) ? __high2half2(db01[wm])
                                     : (sb == 2) ? __low2half2(db23[wm]) : __high2half2(db23[wm]);
                    a_frag[wm][0] = h2_as_u32(__hmul2(hlo_a, sa));
                    a_frag[wm][1] = h2_as_u32(__hmul2(hlo_b, sb_s));
                    a_frag[wm][2] = h2_as_u32(__hmul2(hhi_a, sa));
                    a_frag[wm][3] = h2_as_u32(__hmul2(hhi_b, sb_s));
                }
#pragma unroll
                for (int wn = 0; wn < M_TILES; ++wn) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        smem_x + (warp_m * WN_M + wn * 8 + g) * kXRowBytes + sb * 32);
                    const uint32_t b0 = xp[t], b1_v = xp[4 + t];
#pragma unroll
                    for (int wm = 0; wm < W_TILES; ++wm) {
                        mma_f16_f16_16x8x16(hacc[wm][wn], a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                                            b0, b1_v);
                    }
                }
            }

            // Q64: flush each K=64 sub-group multiplied by its per-64 scale s_back_buf[cur_w][sb4][m]
            // (worst-case 64 * (448 * 6 / 16) * 1.0 = 10,752 << 65,504 -> provably zero FP16 overflow).
            if constexpr (Q64) {
                const float* const sb_ptr = s_back_buf + cur_w * (4 * kCtaM) + sb4 * kCtaM;
#pragma unroll
                for (int wn = 0; wn < M_TILES; ++wn) {
                    const int m0 = warp_m * WN_M + wn * 8 + 2 * t;
                    const float2 bv = *reinterpret_cast<const float2*>(sb_ptr + m0);
#pragma unroll
                    for (int wm = 0; wm < W_TILES; ++wm) {
                        const float2 f0 = __half22float2(u32_as_h2(hacc[wm][wn][0]));
                        const float2 f1 = __half22float2(u32_as_h2(hacc[wm][wn][1]));
                        facc[wm][wn][0] = fmaf(f0.x, bv.x, facc[wm][wn][0]);
                        facc[wm][wn][1] = fmaf(f0.y, bv.y, facc[wm][wn][1]);
                        facc[wm][wn][2] = fmaf(f1.x, bv.x, facc[wm][wn][2]);
                        facc[wm][wn][3] = fmaf(f1.y, bv.y, facc[wm][wn][3]);
                        hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
                    }
                }
            }

            if (sb4 < 3) {
                __syncthreads();
                store_x1_regs();
                __syncthreads();
            } else if (has_next) {
                __syncthreads();
                store_x1_regs();
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Non-Q64 K_flush = 256: worst-case 256 * (448 * 6 / 16) * 1.0 = 43,008 < 65,504 -> provably zero FP16 overflow.
        if constexpr (!Q64) {
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
                for (int wn = 0; wn < M_TILES; ++wn) {
                    const float2 f0 = __half22float2(u32_as_h2(hacc[wm][wn][0]));
                    const float2 f1 = __half22float2(u32_as_h2(hacc[wm][wn][1]));
                    facc[wm][wn][0] += f0.x;
                    facc[wm][wn][1] += f0.y;
                    facc[wm][wn][2] += f1.x;
                    facc[wm][wn][3] += f1.y;
                    hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
                }
            }
        }
    }

    const int wr0 = warp_n * WM_N, wt0 = warp_m * WN_M;
    if constexpr (DIRECT_SCATTER) {
        // Direct register -> FP32 atomicAdd epilogue (skips SMEM transpose and final __syncthreads()).
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            const int m0 = wt0 + wn * 8 + 2 * t;
            const int tok0 = s_tok[m0 + 0], tok1 = s_tok[m0 + 1];
            const float sc0 = s_sc[m0 + 0], sc1 = s_sc[m0 + 1];
            float* const d0 = (tok0 >= 0) ? (dst + static_cast<int64_t>(tok0) * ld_dst) : nullptr;
            float* const d1 = (tok1 >= 0) ? (dst + static_cast<int64_t>(tok1) * ld_dst) : nullptr;
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
                const int n0 = wr0 + wm * 16 + g;
                const int c0 = r0 + n0;
                const int c1 = c0 + 8;
                if (c0 < w_rows) {
                    if (d0) atomicAdd(d0 + c0, facc[wm][wn][0] * sc0);
                    if (d1) atomicAdd(d1 + c0, facc[wm][wn][1] * sc1);
                }
                if (c1 < w_rows) {
                    if (d0) atomicAdd(d0 + c1, facc[wm][wn][2] * sc0);
                    if (d1) atomicAdd(d1 + c1, facc[wm][wn][3] * sc1);
                }
            }
        }
    } else {
        // CRITICAL: On the final g4 iteration has_next == false so sb4 == 3 did not synchronize.
        // Synchronize before aliasing smem_raw as output transpose buffer so no warp is still reading W/X.
        __syncthreads();
        float* out = reinterpret_cast<float*>(smem_raw);
#pragma unroll
        for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
            for (int wn = 0; wn < M_TILES; ++wn) {
                const int m0 = wt0 + wn * 8 + 2 * t, n0 = wr0 + wm * 16 + g;
                out[(m0 + 0) * kOutStride + (n0 + 0)] = facc[wm][wn][0];
                out[(m0 + 1) * kOutStride + (n0 + 0)] = facc[wm][wn][1];
                out[(m0 + 0) * kOutStride + (n0 + 8)] = facc[wm][wn][2];
                out[(m0 + 1) * kOutStride + (n0 + 8)] = facc[wm][wn][3];
            }
        }
        __syncthreads();
    }
}

// Single-launch dynamic CTA_M = 16 / 32 / 64 dispatch (0-ULP vs fixed CTA_M=64; skips wasted MMAs, W dequants,
// and X loads on Zipf tail tiles with <= 16 or <= 32 active rows).
template <bool PAIRED_GU, bool Q64 = false, bool DIRECT_SCATTER = false>
__device__ __forceinline__ void ada_v2_tile_dispatch(uint8_t* __restrict__ smem_raw, int32_t* __restrict__ s_xr,
                                                     const uint8_t* __restrict__ w_base, int w_rows, int k_cols,
                                                     const __half* __restrict__ x_f16, const int32_t* __restrict__ from,
                                                     int r0, int t0, int b1, int n_ff_pair = 0,
                                                     const float* __restrict__ back_ptr = nullptr,
                                                     float* __restrict__ s_back_buf = nullptr,
                                                     const int32_t* __restrict__ ids = nullptr,
                                                     const float* __restrict__ row_w = nullptr,
                                                     float* __restrict__ dst = nullptr, int64_t ld_dst = 0,
                                                     int32_t* __restrict__ s_tok = nullptr,
                                                     float* __restrict__ s_sc = nullptr) {
    const int active = min(kCtaM, b1 - t0);
    if (active <= 16) {
        ada_v2_tile_core<16, 8, 1, PAIRED_GU, Q64, DIRECT_SCATTER>(smem_raw, s_xr, w_base, w_rows, k_cols, x_f16, from,
                                                                   r0, t0, b1, n_ff_pair, back_ptr, s_back_buf, ids,
                                                                   row_w, dst, ld_dst, s_tok, s_sc);
    } else if (active <= 32) {
        ada_v2_tile_core<32, 8, 1, PAIRED_GU, Q64, DIRECT_SCATTER>(smem_raw, s_xr, w_base, w_rows, k_cols, x_f16, from,
                                                                   r0, t0, b1, n_ff_pair, back_ptr, s_back_buf, ids,
                                                                   row_w, dst, ld_dst, s_tok, s_sc);
    } else {
        ada_v2_tile_core<64, 4, 2, PAIRED_GU, Q64, DIRECT_SCATTER>(smem_raw, s_xr, w_base, w_rows, k_cols, x_f16, from,
                                                                   r0, t0, b1, n_ff_pair, back_ptr, s_back_buf, ids,
                                                                   row_w, dst, ld_dst, s_tok, s_sc);
    }
}

#endif  // __CUDA_ARCH__ >= 800

struct AdaV2MoEArgs {
    const uint8_t* w;
    const int64_t* at;
    size_t stride = 0;
    int w_rows;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* ids;
    const float* row_w;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld_dst;
    bool vec4;
};

struct AdaV2SwigluArgs {
    const uint8_t* w;
    const int64_t* at;
    int n_ff;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld_dst;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
    bool vec2;
};

struct AdaV2SwigluQ64Args {
    const uint8_t* w;
    const int64_t* at;
    int n_ff;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    __half* dst_h;       // [out_rows, n_ff] FP16 (|xq| <= 1.0)
    float* back_64;      // [out_rows, n_ff / 64] row-major per-64 power-of-2 scales
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
};

template <bool FLAT, bool SCATTER, bool Q64 = false, bool DIRECT_SCATTER = false>
__global__ void __launch_bounds__(kThreads, 2)
ada_v2_moe_kernel(const AdaV2MoEArgs a) {
    static_assert(!DIRECT_SCATTER || SCATTER, "DIRECT_SCATTER requires SCATTER");
    static_assert(kSmemBytes + kCtaM * sizeof(int32_t) +
                          (Q64 ? (2 * 4 * kCtaM * sizeof(float)) : 0u) +
                          (DIRECT_SCATTER ? (kCtaM * sizeof(int32_t) + kCtaM * sizeof(float)) : 0u) <=
                      static_cast<size_t>(kMaxStaticSmemBytes),
                  "ada_v2_moe_kernel static SMEM must be <= 49152 B");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[kSmemBytes];
    __shared__ int32_t s_xr[kCtaM];
    int e, b0, b1, t0;
    if constexpr (FLAT) {
        const int tile_idx = static_cast<int>(blockIdx.y);
        if (tile_idx >= *a.num_tiles) return;
        const uint32_t td = a.tiles[tile_idx];
        e = static_cast<int>(td >> 16);
        b0 = a.bounds[e];
        b1 = a.bounds[e + 1];
        t0 = b0 + static_cast<int>(td & 0xFFFFu) * kCtaM;
    } else {
        e = static_cast<int>(blockIdx.z);
        b0 = a.bounds[e];
        b1 = a.bounds[e + 1];
        t0 = b0 + static_cast<int>(blockIdx.y) * kCtaM;
    }
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * kCtaN;
    if (r0 >= a.w_rows) return;

    const uint8_t* const w_e = a.at ? (a.w + a.at[e]) : (a.w + static_cast<size_t>(e) * a.stride);
    if constexpr (DIRECT_SCATTER) {
        __shared__ int32_t s_tok[kCtaM];
        __shared__ float s_sc[kCtaM];
        if constexpr (Q64) {
            __shared__ __align__(16) float s_back_buf[2 * 4 * kCtaM];
            ada_v2_tile_dispatch<false, true, true>(smem, s_xr, w_e, a.w_rows, a.k_cols, a.x_f16, a.from, r0, t0, b1, 0,
                                                    a.back, s_back_buf, a.ids, a.row_w, a.dst, a.ld_dst, s_tok, s_sc);
        } else {
            ada_v2_tile_dispatch<false, false, true>(smem, s_xr, w_e, a.w_rows, a.k_cols, a.x_f16, a.from, r0, t0, b1,
                                                     0, a.back, nullptr, a.ids, a.row_w, a.dst, a.ld_dst, s_tok, s_sc);
        }
    } else {
        if constexpr (Q64) {
            __shared__ __align__(16) float s_back_buf[2 * 4 * kCtaM];
            ada_v2_tile_dispatch<false, true, false>(smem, s_xr, w_e, a.w_rows, a.k_cols, a.x_f16, a.from, r0, t0, b1,
                                                     0, a.back, s_back_buf);
        } else {
            ada_v2_tile_dispatch<false, false, false>(smem, s_xr, w_e, a.w_rows, a.k_cols, a.x_f16, a.from, r0, t0, b1);
        }

        const float* out = reinterpret_cast<const float*>(smem);
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int cols = min(kCtaN, a.w_rows - r0);
        for (int tok = warp; tok < kCtaM && t0 + tok < b1; tok += 8) {
            const int r = t0 + tok;
            const float* o = out + tok * kOutStride;
            if constexpr (SCATTER) {
                const float sc = Q64 ? (kWeightInvPreScale * a.row_w[r])
                                     : (a.back[a.from ? a.from[r] : r] * (kWeightInvPreScale * a.row_w[r]));
                float* d = a.dst + static_cast<int64_t>(a.ids[r]) * a.ld_dst + r0;
                for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * sc);
            } else {
                const float sc = Q64 ? kWeightInvPreScale : (a.back[a.from ? a.from[r] : r] * kWeightInvPreScale);
                float* d = a.dst + static_cast<int64_t>(a.ids ? a.ids[r] : r) * a.ld_dst + r0;
                if (a.vec4 && cols == kCtaN) {
                    const float4 v = reinterpret_cast<const float4*>(o)[lane];
                    reinterpret_cast<float4*>(d)[lane] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
                } else {
                    for (int c = lane; c < cols; c += 32) d[c] = o[c] * sc;
                }
            }
        }
    }
#else
    (void) a;
#endif
}

template <bool SWZ4>
__global__ void __launch_bounds__(kThreads, 2)
ada_v2_mul_flat_swiglu_kernel(const AdaV2SwigluArgs a) {
    static_assert(kSmemBytes + kCtaM * sizeof(int32_t) <= static_cast<size_t>(kMaxStaticSmemBytes),
                  "ada_v2_mul_flat_swiglu_kernel static SMEM must be <= 49152 B");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[kSmemBytes];
    __shared__ int32_t s_xr[kCtaM];
    int tile_idx = 0, blk = 0;
    if (!map_gu_cta<SWZ4>(a.num_tiles, a.n_ff, tile_idx, blk)) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + static_cast<int>(td & 0xFFFFu) * kCtaM;
    if (t0 >= b1) return;
    const int r0 = blk * 64;

    ada_v2_tile_dispatch<true, false, false>(smem, s_xr, a.w + a.at[e], 2 * a.n_ff, a.k_cols, a.x_f16, a.from, r0, t0,
                                             b1, a.n_ff);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    for (int tok = warp; tok < kCtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float sc = a.back[a.from ? a.from[r] : r] * kWeightInvPreScale;
        const float* o = out + tok * kOutStride;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem_ada(gv.x * sc, uv.x * sc, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem_ada(gv.y * sc, uv.y * sc, g_sc, u_sc, a.limit);
        float* d = a.dst + static_cast<int64_t>(r) * a.ld_dst + r0;
        if (a.vec2) {
            reinterpret_cast<float2*>(d)[lane] = make_float2(h0, h1);
        } else {
            d[2 * lane] = h0;
            d[2 * lane + 1] = h1;
        }
    }
#else
    (void) a;
#endif
}

template <bool SWZ4>
__global__ void __launch_bounds__(kThreads, 2)
ada_v2_mul_flat_swiglu_q64_kernel(const AdaV2SwigluQ64Args a) {
    static_assert(kSmemBytes + kCtaM * sizeof(int32_t) <= static_cast<size_t>(kMaxStaticSmemBytes),
                  "ada_v2_mul_flat_swiglu_q64_kernel static SMEM must be <= 49152 B");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[kSmemBytes];
    __shared__ int32_t s_xr[kCtaM];
    int tile_idx = 0, blk = 0;
    if (!map_gu_cta<SWZ4>(a.num_tiles, a.n_ff, tile_idx, blk)) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + static_cast<int>(td & 0xFFFFu) * kCtaM;
    if (t0 >= b1) return;
    const int r0 = blk * 64;
    const int n_blks = a.n_ff >> 6;

    ada_v2_tile_dispatch<true, false, false>(smem, s_xr, a.w + a.at[e], 2 * a.n_ff, a.k_cols, a.x_f16, a.from, r0, t0,
                                             b1, a.n_ff);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    for (int tok = warp; tok < kCtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float sc = a.back[a.from ? a.from[r] : r] * kWeightInvPreScale;
        const float* o = out + tok * kOutStride;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem_ada(gv.x * sc, uv.x * sc, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem_ada(gv.y * sc, uv.y * sc, g_sc, u_sc, a.limit);

        float m = 0.0f;
        if (isfinite(h0)) m = fmaxf(m, fabsf(h0));
        if (isfinite(h1)) m = fmaxf(m, fabsf(h1));
        m = warp_max_f32(m);

        float f_sc, back_sc;
        row_pow2_scale(m, f_sc, back_sc);
        const half2 qh = __halves2half2(finite_scaled_to_half(h0, f_sc), finite_scaled_to_half(h1, f_sc));
        uint32_t* d32 = reinterpret_cast<uint32_t*>(a.dst_h + static_cast<int64_t>(r) * a.n_ff + r0);
        d32[lane] = h2_as_u32(qh);
        if (lane == 0) a.back_64[static_cast<int64_t>(r) * n_blks + blk] = back_sc;
    }
#else
    (void) a;
#endif
}

template <typename Fn>
bool for_each_ada_v2_kernel(Fn&& f) noexcept {
    const void* const kKernels[] = {
        reinterpret_cast<const void*>(ada_v2_mul_flat_swiglu_q64_kernel<false>),
        reinterpret_cast<const void*>(ada_v2_mul_flat_swiglu_q64_kernel<true>),
        reinterpret_cast<const void*>(ada_v2_mul_flat_swiglu_kernel<false>),
        reinterpret_cast<const void*>(ada_v2_mul_flat_swiglu_kernel<true>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<true, true, true, true>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<true, true, true, false>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<true, true, false, true>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<true, true, false, false>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<true, false, false, false>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<false, true, false, true>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<false, true, false, false>),
        reinterpret_cast<const void*>(ada_v2_moe_kernel<false, false, false, false>),
    };
    for (const void* fn : kKernels) {
        if (!f(fn)) return false;
    }
    return true;
}

// Lazily configures PreferredSharedMemoryCarveout = 100 (100 KiB on sm_89 -> 2 CTAs/SM at 46.3-48.9 KiB/CTA)
// per device on all 12 ada_v2 kernels. Capture-safe: skips during active stream capture, breaks immediately on
// any capture error, and never leaks or swallows pre-existing CUDA errors.
void ensure_carveout(void* stream) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        if (!pending) (void) cudaGetLastError();
        return;
    }
    if (g_carveout_set[dev].load(std::memory_order_acquire) != 0u) return;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(to_stream(stream), &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        if (!pending) (void) cudaGetLastError();
        return;
    }

    bool all_ok = true;
    (void) for_each_ada_v2_kernel([&](const void* fn) noexcept {
        const cudaError_t attr_err =
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (attr_err != cudaSuccess) {
            all_ok = false;
            if (is_capture_error(attr_err)) return false;
        }
        return true;
    });
    if (all_ok) {
        g_carveout_set[dev].store(1u, std::memory_order_release);
    }
    if (!pending) (void) cudaGetLastError();
}

template <bool SCATTER, bool Q64 = false>
bool launch_v2_moe(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                   const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                   const int32_t* ids, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                   void* stream, const int32_t* from) {
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst ||
        !nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), true) ||
        w_cols > INT_MAX || w_rows < 0 || w_rows > INT_MAX || (w_rows > 0 && ld_dst < w_rows) || max_tiles < 0 ||
        max_tiles > 65535 || total_rows < 0) {
        return false;
    }
    if constexpr (SCATTER) {
        if (!ids || !row_w) return false;
    }
    if (max_tiles == 0 || total_rows <= 0 || w_rows <= 0) return true;
    ensure_carveout(stream);
    AdaV2MoEArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_rows = static_cast<int>(w_rows);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.ids = ids;
    a.row_w = row_w;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.vec4 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid(static_cast<unsigned>((w_rows + kCtaN - 1) / kCtaN), static_cast<unsigned>(max_tiles), 1);
    if constexpr (SCATTER) {
        if (total_rows <= kDirectScatterMaxRows) {
            ada_v2_moe_kernel<true, true, Q64, true><<<grid, kThreads, 0, to_stream(stream)>>>(a);
        } else {
            ada_v2_moe_kernel<true, true, Q64, false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
        }
    } else {
        ada_v2_moe_kernel<true, false, Q64, false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    }
    return launch_ok();
}

template <bool SCATTER>
bool launch_v2_moe_grouped(const void* w, const int64_t* at, size_t stride, int64_t w_rows, int64_t w_cols, int n,
                           const void* xq, const int32_t* bounds, const int32_t* ids, const float* row_w,
                           int64_t total_rows, int64_t most, float* dst, int64_t ld_dst, void* stream,
                           const int32_t* from, bool at_aligned16) {
    static_assert(kCtaM == 64 && kCtaN == 128, "CTA tile dimensions must match nvfp4_ada_v2_grouped_eligible limits");
    if (!nvfp4_ada_v2_grouped_eligible(w, at, stride, w_rows, w_cols, n, xq, bounds, ids, row_w, most, dst, ld_dst,
                                       at_aligned16, SCATTER)) {
        return false;
    }
    if (n == 0 || most == 0 || total_rows <= 0 || w_rows == 0) return true;
    if (most > static_cast<int64_t>(65535) * kCtaM || w_rows > static_cast<int64_t>(65535) * kCtaN) return false;
    const int64_t m_tiles = (most + kCtaM - 1) / kCtaM;
    const int64_t n_tiles = (w_rows + kCtaN - 1) / kCtaN;
    if (m_tiles > 65535 || n_tiles > 65535) return false;
    ensure_carveout(stream);
    AdaV2MoEArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.stride = stride;
    a.w_rows = static_cast<int>(w_rows);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.ids = ids;
    a.row_w = row_w;
    a.from = from;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.vec4 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(n));
    if constexpr (SCATTER) {
        if (total_rows <= kDirectScatterMaxRows) {
            ada_v2_moe_kernel<false, true, false, true><<<grid, kThreads, 0, to_stream(stream)>>>(a);
        } else {
            ada_v2_moe_kernel<false, true, false, false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
        }
    } else {
        ada_v2_moe_kernel<false, false, false, false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    }
    return launch_ok();
}

}  // namespace

// Internal test-only hooks (forward-declared solely by nvfp4_ada_test.cu; zero public header API delta).
void set_swz4_override_for_test(int mode) noexcept { g_swz4_override.store(mode, std::memory_order_release); }

bool inspect_kernel_attrs_for_test(size_t* max_static_smem_out, int* min_active_blocks_out, int* kernel_count_out,
                                   size_t* max_local_bytes_out = nullptr) noexcept {
    size_t max_smem = 0;
    size_t max_local = 0;
    int min_blocks = INT_MAX;
    int count = 0;
    const bool ok = for_each_ada_v2_kernel([&](const void* fn) noexcept {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) return false;
        int blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, kThreads, 0) != cudaSuccess) return false;
        if (fa.sharedSizeBytes > max_smem) max_smem = fa.sharedSizeBytes;
        if (fa.localSizeBytes > max_local) max_local = fa.localSizeBytes;
        if (blocks < min_blocks) min_blocks = blocks;
        ++count;
        return true;
    });
    if (max_static_smem_out) *max_static_smem_out = max_smem;
    if (min_active_blocks_out) *min_active_blocks_out = (count > 0) ? min_blocks : 0;
    if (kernel_count_out) *kernel_count_out = count;
    if (max_local_bytes_out) *max_local_bytes_out = max_local;
    return ok;
}

bool check_ptx80() noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    const bool ok = for_each_ada_v2_kernel([](const void* fn) noexcept {
        cudaFuncAttributes fa{};
        return cudaFuncGetAttributes(&fa, fn) == cudaSuccess && fa.ptxVersion >= 80;
    });
    if (ok) {
        ensure_carveout(nullptr);
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs &&
            g_carveout_set[dev].load(std::memory_order_acquire) != 0u) {
            (void) device_l2_bytes(nullptr);
        }
    }
    if (!pending) (void) cudaGetLastError();
    return ok;
}

bool mul_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
            const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
            const int32_t* from) {
    return launch_v2_moe_grouped<false>(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, ids, nullptr, total_rows,
                                        max_rows, dst, ld_dst, stream, from, false);
}

bool mul_at_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
               const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
               int64_t ld_dst, void* stream, const int32_t* from) {
    if (!at) return false;
    return launch_v2_moe_grouped<false>(w, at, 0, w_rows, w_cols, n, xq, bounds, ids, nullptr, total_rows, max_rows,
                                        dst, ld_dst, stream, from, true);
}

bool mul_scatter_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    return launch_v2_moe_grouped<true>(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, row_tok, row_w, total_rows,
                                       max_rows, dst, ld_dst, stream, from, false);
}

bool mul_at_scatter_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                       const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                       int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    if (!at) return false;
    return launch_v2_moe_grouped<true>(w, at, 0, w_rows, w_cols, n, xq, bounds, row_tok, row_w, total_rows, max_rows,
                                       dst, ld_dst, stream, from, true);
}

bool mul_at_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                    const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                    const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                    const int32_t* from) {
    return launch_v2_moe<false>(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, ids, nullptr,
                                total_rows, dst, ld_dst, stream, from);
}

bool mul_at_flat_swiglu_v2(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                           const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                           int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                           const float* g_scales, const float* u_scales, void* stream, const int32_t* from) {
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || n_ff <= 0 || (n_ff % 64) != 0 ||
        !nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), true) ||
        w_cols > INT_MAX || n_ff > INT_MAX / 2 || ld_dst < n_ff || max_tiles < 0 || max_tiles > 65535) {
        return false;
    }
    if (max_tiles == 0 || total_rows <= 0) return true;
    ensure_carveout(stream);
    AdaV2SwigluArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.n_ff = static_cast<int>(n_ff);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    a.vec2 = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) && ((ld_dst & 1) == 0);
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    if (should_use_swz4(n_ff, max_tiles, stream)) {
        ada_v2_mul_flat_swiglu_kernel<true><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    } else {
        ada_v2_mul_flat_swiglu_kernel<false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    }
    return launch_ok();
}

bool mul_at_scatter_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                            void* stream, const int32_t* from) {
    return launch_v2_moe<true, false>(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, row_tok, row_w,
                                      total_rows, dst, ld_dst, stream, from);
}

bool mul_at_flat_swiglu_q64_v2(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                               const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                               int64_t total_rows, int64_t out_rows, void* hq_q64, float limit, float g_scale,
                               float u_scale, const float* g_scales, const float* u_scales, void* stream,
                               const int32_t* from) {
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !hq_q64 ||
        !nvfp4_ada_q64_eligible(n_ff, w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq),
                                reinterpret_cast<uintptr_t>(hq_q64), true) ||
        w_cols > INT_MAX || n_ff > INT_MAX / 2 || max_tiles < 0 || max_tiles > 65535 || total_rows < 0 ||
        out_rows < 0) {
        return false;
    }
    if (max_tiles == 0 || total_rows == 0 || out_rows == 0) return true;
    ensure_carveout(stream);
    AdaV2SwigluQ64Args a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.n_ff = static_cast<int>(n_ff);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst_h = static_cast<__half*>(hq_q64);
    a.back_64 = reinterpret_cast<float*>(static_cast<uint8_t*>(hq_q64) + halves_bytes(out_rows, n_ff));
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    if (should_use_swz4(n_ff, max_tiles, stream)) {
        ada_v2_mul_flat_swiglu_q64_kernel<true><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    } else {
        ada_v2_mul_flat_swiglu_q64_kernel<false><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    }
    return launch_ok();
}

bool mul_at_scatter_flat_q64_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* hq_q64,
                                const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst,
                                int64_t ld_dst, void* stream, const int32_t* from) {
    return launch_v2_moe<true, true>(w, at, w_rows, w_cols, hq_q64, bounds, tiles, num_tiles, max_tiles, row_tok,
                                     row_w, total_rows, dst, ld_dst, stream, from);
}

}  // namespace strata::poly::nvfp4_ada_v2
