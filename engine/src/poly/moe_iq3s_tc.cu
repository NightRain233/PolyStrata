// src/poly/moe_iq3s_tc.cu - Opt-in CUDA SM80+ SWAR IQ3_S + mma.sync.m16n8k32 fused MoE prefill kernels.
//
// Ported from the SM89 Gate 0 v4 design with strict 0-ULP exact expf (matching kernels.cu:1974-2004):
//   - Cooperative coalesced s_x + ldmatrix.sync.aligned.m8n8.x4 + packed float2 s_xd
//   - 4M x 1N (128 threads), STRIDE=144 (eliminates 8-way GU bank conflicts), TILE_CN=64, X_SUBS=4
//   - Hoisted per-super-block d_f16/qh/scales + 16-bit SMEM loads for qs/signs + branchless iq3_swar_neg
//   - ALL4_1sync GU epilogue reusing s_raw[0]/s_raw[1] as float[64][33]
//   - Zero host sync, zero cudaMalloc (plans 64-row GroupDesc tiles on GPU into caller scratch)
#include "moe_iq3s_tc.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly::moe_iq3s_tc {

bool enabled() noexcept { return false; }
void set_override(int) noexcept {}
bool device_supported() noexcept { return false; }
bool run_gu(const Args&, void*, bool) noexcept { return false; }
bool run_dn(const Args&, void*, bool) noexcept { return false; }
bool dn_scatter_ok(const Args&) noexcept { return false; }
bool run_dn_scatter(const Args&, void*, bool) noexcept { return false; }
bool run(const Args&, void*) noexcept { return false; }

}  // namespace strata::poly::moe_iq3s_tc

#else  // !STRATA_POLY_NO_SM80_CUDA

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::poly::moe_iq3s_tc {
namespace {

constexpr int kTypeIq3s = 21;
constexpr int kTileCn = 64;
constexpr int kRawStride = 144;            // 9 * 16 B (avoids 8-way GU bank conflicts vs 128 B)
[[maybe_unused]] constexpr int kRawChunks = 8;  // 8 * 16 B = 128 B >= max(s_off + 110) = 124 B
constexpr int kEpStr = 33;                 // float[64][33] fits in s_raw[0]/s_raw[1] (8,448 <= 9,216 B)
constexpr int kDnEpStr = 65;               // float[64][65] fits in s_raw[0..1] (16,640 <= 18,432 B)
constexpr int kSbBytes = 110;
constexpr int kMaxDevs = 64;
constexpr int kMaxGridY = 65535;

static_assert(sizeof(block_iq3_s) == kSbBytes, "block_iq3_s must be 110 bytes");
static_assert(kTileCn * kEpStr * sizeof(float) <= 64 * kRawStride, "epilogue buffer must fit s_raw[0]");
static_assert(kTileCn * kDnEpStr * sizeof(float) <= 2 * 64 * kRawStride, "dn scatter epilogue buffer must fit s_raw");

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_supported[kMaxDevs]{};  // 0 = unknown, 1 = unsupported, 2 = supported

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

bool parse_env_on(const char* v) noexcept {
    if (!v || !*v) return false;
    if (std::strcmp(v, "1") == 0) return true;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "true") || eq_ci(v, "on");
}

bool tier_or_env_enabled() noexcept {
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_IQ3S_TC")) {
        const bool on = parse_env_on(v);
        if (on) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-poly] moe_iq3s_tc: enabled (opt-in, exact 0-ULP)\n");
            }
        }
        return on;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("cuda_moe_iq3s_tc");
#else
    return false;
#endif
}

bool report_cuda_err(const char* where) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[strata-poly] moe_iq3s_tc: %s failed: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

__global__ void probe_arch_k(int* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *out = 1;
#else
    *out = 0;
#endif
}

int probe_arch_ok() noexcept {
    int* d_ok = nullptr;
    if (cudaMalloc(&d_ok, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    int ok = 0;
    probe_arch_k<<<1, 1>>>(d_ok);
    const cudaError_t e_launch = cudaGetLastError();
    const cudaError_t e_copy = (e_launch == cudaSuccess)
                                   ? cudaMemcpy(&ok, d_ok, sizeof(int), cudaMemcpyDeviceToHost)
                                   : e_launch;
    (void)cudaFree(d_ok);
    if (e_copy != cudaSuccess) {
        (void)cudaGetLastError();
        return (e_launch == cudaErrorNoKernelImageForDevice) ? 0 : -1;
    }
    return ok == 1 ? 1 : 0;
}

// ---- GPU plan kernel (1 block x 256 threads, zero host sync) ----
__global__ void __launch_bounds__(256) plan_groups_k(
    const int32_t* __restrict__ bounds,
    int n_cached,
    int rc,
    GroupDesc* __restrict__ out_groups,
    int max_groups) {
    __shared__ int s_wsum[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int base = 0;
    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        const int g = e0 + tid;
        int start = 0;
        int cnt = 0;
        int n_grp = 0;
        if (g < n_cached) {
            int s = bounds[g];
            int en = bounds[g + 1];
            if (s < 0) s = 0;
            if (en > rc) en = rc;
            if (en > s) {
                start = s;
                cnt = en - s;
                n_grp = (cnt + 63) >> 6;
            }
        }

        int inc = n_grp;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) s_wsum[warp] = inc;
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += up;
            }
            if (lane < 8) s_wsum[lane] = wv;
        }
        __syncthreads();

        const int warp_off = (warp > 0) ? s_wsum[warp - 1] : 0;
        const int local_pos = base + warp_off + (inc - n_grp);
        for (int k = 0; k < n_grp; ++k) {
            const int pos = local_pos + k;
            if (pos < max_groups) {
                const int off = k * 64;
                const int c = (cnt - off > 64) ? 64 : (cnt - off);
                out_groups[pos] = GroupDesc{g, start + off, c};
            }
        }
        base += s_wsum[7];
        __syncthreads();
    }

    for (int pos = base + tid; pos < max_groups; pos += 256) {
        out_groups[pos] = GroupDesc{0, 0, 0};
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr int kXSubs = 4;
constexpr int kXLd = kXSubs * 8 + 4;       // 36 u32 (144 B, bank-conflict free for ldmatrix.x4)
constexpr int kXdStr = kTileCn / 2 + 1;    // 33 float2 (padded to avoid bank conflicts)
constexpr int kSbVals = 256;
constexpr int kSubVals = 32;

__device__ __forceinline__ uint32_t iq3_swar_neg(uint32_t g, uint32_t nib) {
    // All iq3s_grid bytes are strictly in [1, 127], so (g ^ m) + b negates selected bytes with no carry.
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ void mma_s8_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint32_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}

template <bool USE_CA>
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int src_size) {
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    }
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint16_t ld_u16_smem(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float load_f16_smem(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_smem(p)));
}

template <bool USE_CA>
__device__ __forceinline__ void cp_sb_chunk(uint8_t* dst_row, const uint8_t* mat_base, const uint8_t* mat_end,
                                            int row_local, int row_bytes, int kbx, int c) {
    const uint8_t* const src = mat_base + static_cast<size_t>(row_local) * static_cast<size_t>(row_bytes) +
                               static_cast<size_t>(kbx) * kSbBytes;
    const uint8_t* const src_aligned =
        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
    const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
    const bool active = (cp < src + kSbBytes) && (cp < mat_end);
    int sz = 0;
    if (active) {
        const ptrdiff_t rem = mat_end - cp;
        sz = rem < 16 ? static_cast<int>(rem) : 16;
    }
    cp_async16_z<USE_CA>(dst_row + c * 16, active ? cp : mat_base, sz);
}

__device__ __forceinline__ void stage_gu_sb(uint8_t (*dst)[kRawStride], const uint8_t* gate_base,
                                            const uint8_t* gate_end, const uint8_t* up_base,
                                            const uint8_t* up_end, int r0, int row_bytes, int kbx, int tid) {
    const int r_in_iter = tid >> 3;
    const int c = tid & 7;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r = it * 16 + r_in_iter;
        cp_sb_chunk<false>(dst[r], gate_base, gate_end, r0 + r, row_bytes, kbx, c);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int r = it * 16 + r_in_iter;
        cp_sb_chunk<false>(dst[32 + r], up_base, up_end, r0 + r, row_bytes, kbx, c);
    }
}

__device__ __forceinline__ void stage_dn_sb(uint8_t (*dst)[kRawStride], const uint8_t* dn_base,
                                            const uint8_t* dn_end, int r0, int row_bytes, int kbx, int tid) {
    const int r_in_iter = tid >> 3;
    const int c = tid & 7;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = it * 16 + r_in_iter;
        cp_sb_chunk<true>(dst[r], dn_base, dn_end, r0 + r, row_bytes, kbx, c);
    }
}

struct Iq3sRowPairHdr {
    float d0, d1;
    uint32_t qh0_lo, qh0_hi, qh1_lo, qh1_hi;
    uint32_t sc0, sc1;
};

__device__ __forceinline__ Iq3sRowPairHdr load_iq3s_hdr_pair(const uint8_t* row_p0, const uint8_t* row_p1) {
    Iq3sRowPairHdr h;
    h.d0 = load_f16_smem(row_p0);
    h.d1 = load_f16_smem(row_p1);
    h.qh0_lo = static_cast<uint32_t>(ld_u16_smem(row_p0 + 66)) |
               (static_cast<uint32_t>(ld_u16_smem(row_p0 + 68)) << 16);
    h.qh0_hi = static_cast<uint32_t>(ld_u16_smem(row_p0 + 70)) |
               (static_cast<uint32_t>(ld_u16_smem(row_p0 + 72)) << 16);
    h.qh1_lo = static_cast<uint32_t>(ld_u16_smem(row_p1 + 66)) |
               (static_cast<uint32_t>(ld_u16_smem(row_p1 + 68)) << 16);
    h.qh1_hi = static_cast<uint32_t>(ld_u16_smem(row_p1 + 70)) |
               (static_cast<uint32_t>(ld_u16_smem(row_p1 + 72)) << 16);
    h.sc0 = static_cast<uint32_t>(ld_u16_smem(row_p0 + 106)) |
            (static_cast<uint32_t>(ld_u16_smem(row_p0 + 108)) << 16);
    h.sc1 = static_cast<uint32_t>(ld_u16_smem(row_p1 + 106)) |
            (static_cast<uint32_t>(ld_u16_smem(row_p1 + 108)) << 16);
    return h;
}

__device__ __forceinline__ void decode_iq3s_a_pair(
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ row_p0,
    const uint8_t* __restrict__ row_p1,
    const Iq3sRowPairHdr& h,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0, float& ws1) {
    const int sc_sh = 4 * ib;
    ws0 = h.d0 * static_cast<float>(1 + 2 * static_cast<int>((h.sc0 >> sc_sh) & 0xFu));
    ws1 = h.d1 * static_cast<float>(1 + 2 * static_cast<int>((h.sc1 >> sc_sh) & 0xFu));

    const int qh_sh = 8 * (ib & 3);
    const uint32_t qh0 = ((ib < 4 ? h.qh0_lo : h.qh0_hi) >> qh_sh) & 0xFFu;
    const uint32_t qh1 = ((ib < 4 ? h.qh1_lo : h.qh1_hi) >> qh_sh) & 0xFFu;

    const int qoff = 2 + 8 * ib + (t & ~1);
    const int bsh = 8 * (t & 1);
    const uint32_t q0_lo = (static_cast<uint32_t>(ld_u16_smem(row_p0 + qoff)) >> bsh) & 0xFFu;
    const uint32_t q0_hi = (static_cast<uint32_t>(ld_u16_smem(row_p0 + qoff + 4)) >> bsh) & 0xFFu;
    const uint32_t q1_lo = (static_cast<uint32_t>(ld_u16_smem(row_p1 + qoff)) >> bsh) & 0xFFu;
    const uint32_t q1_hi = (static_cast<uint32_t>(ld_u16_smem(row_p1 + qoff + 4)) >> bsh) & 0xFFu;

    const uint32_t i0_lo = q0_lo | (((qh0 >> t) & 1u) << 8);
    const uint32_t i0_hi = q0_hi | (((qh0 >> (4 + t)) & 1u) << 8);
    const uint32_t i1_lo = q1_lo | (((qh1 >> t) & 1u) << 8);
    const uint32_t i1_hi = q1_hi | (((qh1 >> (4 + t)) & 1u) << 8);

    const int sg_off = 74 + 4 * ib;
    const int sg_sh = 4 * t;
    const uint32_t n0_lo = (static_cast<uint32_t>(ld_u16_smem(row_p0 + sg_off)) >> sg_sh) & 0xFu;
    const uint32_t n0_hi = (static_cast<uint32_t>(ld_u16_smem(row_p0 + sg_off + 2)) >> sg_sh) & 0xFu;
    const uint32_t n1_lo = (static_cast<uint32_t>(ld_u16_smem(row_p1 + sg_off)) >> sg_sh) & 0xFu;
    const uint32_t n1_hi = (static_cast<uint32_t>(ld_u16_smem(row_p1 + sg_off + 2)) >> sg_sh) & 0xFu;

    a0 = iq3_swar_neg(s_grid[i0_lo], n0_lo);
    a1 = iq3_swar_neg(s_grid[i1_lo], n1_lo);
    a2 = iq3_swar_neg(s_grid[i0_hi], n0_hi);
    a3 = iq3_swar_neg(s_grid[i1_hi], n1_hi);
}

__device__ __forceinline__ void stage_x_and_xd(
    uint32_t* __restrict__ s_x,
    float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
        xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
    }

    const int kb_l = tid >> 5;
    const int p = tid & 31;
    const int t0 = 2 * p;
    const int t1 = t0 + 1;
    const int row0 = s_tok ? s_tok[t0] : (c0 + (t0 < cn ? t0 : (cn - 1)));
    const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
    const int blk = kbx * 8 + xh * kXSubs + kb_l;
    const float d0 = __ldg(XD + static_cast<size_t>(row0) * xd_cols + blk);
    const float d1 = __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
    }
    s_xd[kb_l * kXdStr + p] = make_float2(d0, d1);
}

#endif  // __CUDA_ARCH__ >= 800

// ---- Fused Gate+Up+SwiGLU+clamp+Q8 (strict 0-ULP exact expf, 4M x 1N, 128T) ----
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128) gu_iq3s_tc_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kRawStride];
    __shared__ __align__(16) uint32_t s_grid[512];
    __shared__ __align__(16) uint32_t s_x[kTileCn * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr];
    __shared__ int s_tok[kTileCn];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;  // 0 = gate, 1 = up
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const size_t up_off = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + up_off;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + up_off;

    stage_gu_sb(s_raw[0], gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
    if (tid < kTileCn) s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;
    const int rb_mod16 = (N_SB_FIXED == 8) ? 0 : (row_bytes & 15);

    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_sb(s_raw[(kbx + 1) & 1], gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // slot0, slot_at[e], and up_off are 16B-aligned; compute exact even s_off (uniform when N_SB_FIXED==8).
        const int k_off = (kbx & 7) * 14;
        const int s_off0 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local) * rb_mod16 + k_off)) & 15;
        const int s_off1 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local + 8) * rb_mod16 + k_off)) & 15;
        uint8_t (*cur)[kRawStride] = s_raw[kbx & 1];
        const uint8_t* const p0 = cur[row_base] + s_off0;
        const uint8_t* const p1 = cur[row_base + 8] + s_off1;
        const Iq3sRowPairHdr hdr = load_iq3s_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd(s_x, s_xd, X, XD, s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, ws1_0, ws0_1, ws1_1;
                decode_iq3s_a_pair(s_grid, p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, ws1_0);
                decode_iq3s_a_pair(s_grid, p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, ws1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float2 x0 = s_xd[kb_l * kXdStr + (cb >> 1) + t];
                        const float2 x1 = s_xd[(kb_l + 1) * kXdStr + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * x0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * x1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * x1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * x1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * x1.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();  // protects s_raw/s_x before next kbx and ensures s_raw[0..1] are dead before epilogue reuse
    }

    // ALL4_1sync epilogue: reuse s_raw[0] as gate[64][33] and s_raw[1] as up[64][33].
    float (*s_ep)[kEpStr] = reinterpret_cast<float (*)[kEpStr]>(s_raw[is_up]);
    const int f0 = row_local;
#pragma unroll
    for (int nt = 0; nt < kTileCn / 8; ++nt) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = nt * 8 + 2 * t + l;
            if (tl < cn) {
                s_ep[tl][f0] = acc[nt][l];
                s_ep[tl][f0 + 8] = acc[nt][2 + l];
            }
        }
    }
    __syncthreads();

    float (*s_g_ep)[kEpStr] = reinterpret_cast<float (*)[kEpStr]>(s_raw[0]);
    float (*s_u_ep)[kEpStr] = reinterpret_cast<float (*)[kEpStr]>(s_raw[1]);
    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 4) {
        const float g = fminf(s_g_ep[tl][lane], limit);
        const float u = fminf(fmaxf(s_u_ep[tl][lane], -limit), limit);
        const float v = (g / (1.0f + expf(-g))) * u;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d_inv = 127.0f / am;
        const int code = (am == 0.0f) ? 0 : static_cast<int>(roundf(v * d_inv));
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = static_cast<uint32_t>(code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        const size_t entry = static_cast<size_t>(c0 + tl);
        if ((lane & 3) == 0) {
            reinterpret_cast<uint32_t*>(hq)[(entry * static_cast<size_t>(n_ff) + r0 + lane) / 4] = w;
        }
        if (lane == 0) {
            const float scale = (am == 0.0f) ? 0.0f : (1.0f / d_inv);
            const size_t idx = entry * static_cast<size_t>(h_xd_cols) + q_blk;
            hd[idx] = scale;
            hds[idx] = scale * static_cast<float>(sum);
        }
    }
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ---- Down projection with scatter write or fused weighted atomicAdd scatter (4M x 1N, 128T, USE_CA=true) ----
template <int N_SB_FIXED, bool SCATTER>
__global__ void __launch_bounds__(128) dn_iq3s_tc_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ row_ids,   // place_ids when !SCATTER, tok_ids when SCATTER
    const float* __restrict__ row_w,       // nullptr when !SCATTER, router weights [rc] when SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kRawStride];
    __shared__ __align__(16) uint32_t s_grid[512];
    __shared__ __align__(16) uint32_t s_x[kTileCn * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kSbBytes;
    const int xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_sb(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_sb(s_raw[1], dn_base, dn_end, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_sb(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
    }
    for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];

    float acc[kTileCn / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;
    const int rb_mod16 = row_bytes & 15;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_sb(s_raw[(kbx + 1) & 1], dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int k_off = (kbx & 7) * 14;
        const int s_off0 = ((r0 + mr0) * rb_mod16 + k_off) & 15;
        const int s_off1 = ((r0 + mr1) * rb_mod16 + k_off) & 15;
        const uint8_t* const p0 = s_raw[kbx & 1][mr0] + s_off0;
        const uint8_t* const p1 = s_raw[kbx & 1][mr1] + s_off1;
        const Iq3sRowPairHdr hdr = load_iq3s_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd(s_x, s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, ws1_0, ws0_1, ws1_1;
                decode_iq3s_a_pair(s_grid, p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, ws1_0);
                decode_iq3s_a_pair(s_grid, p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, ws1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float2 x0 = s_xd[kb_l * kXdStr + (cb >> 1) + t];
                        const float2 x1 = s_xd[(kb_l + 1) * kXdStr + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * x0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * x1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * x1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * x1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * x1.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    if constexpr (!SCATTER) {
        const int out_r0 = r0 + mr0;
        const int out_r1 = r0 + mr1;
#pragma unroll
        for (int nt = 0; nt < kTileCn / 8; ++nt) {
            const int cb = nt * 8;
            if (cb < cn) {
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int tl = cb + 2 * t + l;
                    if (tl < cn) {
                        const int dst_row = __ldg(row_ids + c0 + tl);
                        float* const y_row = out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd);
                        y_row[out_r0] = acc[nt][l];
                        y_row[out_r1] = acc[nt][2 + l];
                    }
                }
            }
        }
    } else {
        // The last kbx iteration skips __syncthreads(); ensure all warps finish reading s_raw before epilogue reuse.
        __syncthreads();
        float (*s_ep)[kDnEpStr] = reinterpret_cast<float (*)[kDnEpStr]>(s_raw);
#pragma unroll
        for (int nt = 0; nt < kTileCn / 8; ++nt) {
            const int cb = nt * 8;
            if (cb < cn) {
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int tl = cb + 2 * t + l;
                    if (tl < cn) {
                        s_ep[tl][mr0] = acc[nt][l];
                        s_ep[tl][mr1] = acc[nt][2 + l];
                    }
                }
            }
        }
        __syncthreads();
        for (int tl = warp; tl < cn; tl += 4) {
            const int dst_tok = __ldg(row_ids + c0 + tl);
            if (dst_tok < 0 || dst_tok >= acc_rows) continue;
            const float w = __ldg(row_w + c0 + tl);
            float* const y_row = out + static_cast<size_t>(dst_tok) * static_cast<size_t>(n_embd) + r0;
            atomicAdd(y_row + lane, s_ep[tl][lane] * w);
            atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
        }
    }
#else
    (void)slot0; (void)slot_at; (void)groups; (void)row_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

}  // namespace

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return tier_or_env_enabled();
}

void set_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

bool device_supported() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void)cudaGetLastError();
        return false;
    }
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (major < 8) {
        g_dev_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    const int arch_ok = probe_arch_ok();
    if (arch_ok < 0) return false;
    const bool ok = (arch_ok == 1);
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool check_common(const Args& a) noexcept {
    if (!enabled() || !device_supported()) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (!a.slot0 || !a.slot_at || !a.bounds || !a.hq || !a.scratch) return false;
    if (a.n_cached <= 0 || a.rc <= 0) return false;
    if (a.n_embd <= 0 || a.n_ff <= 0 || (a.n_embd % 256) != 0 || (a.n_ff % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.slot0) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.scratch) & 3u) != 0) return false;
    const size_t max_groups_sz = static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64);
    if (max_groups_sz == 0 || max_groups_sz > static_cast<size_t>(kMaxGridY)) return false;
    if (a.scratch_bytes < required_scratch_bytes(a.n_cached, a.rc)) return false;
    return true;
}

bool gu_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.xq || !a.hq || a.q_rows <= 0) return false;
    if (a.gu_type != kTypeIq3s || a.u_type != kTypeIq3s) return false;
    const size_t exp_gu = static_cast<size_t>(a.n_ff) * static_cast<size_t>(a.n_embd / 256) * kSbBytes;
    if (a.gu_bytes != exp_gu || (a.gu_bytes & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.xq) & 15u) != 0 || (reinterpret_cast<uintptr_t>(a.hq) & 15u) != 0) {
        return false;
    }
    return true;
}

bool dn_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.place_ids || !a.hq || !a.out) return false;
    if (a.d_type != kTypeIq3s) return false;
    const size_t exp_dn = static_cast<size_t>(a.n_embd) * static_cast<size_t>(a.n_ff / 256) * kSbBytes;
    if (a.d_bytes != exp_dn || (a.d_bytes & 15u) != 0 || (a.down_off & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.hq) & 15u) != 0) return false;
    return true;
}

bool run_gu(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!gu_ok(a)) return false;
    const int max_groups = static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const x_q = static_cast<const uint8_t*>(a.xq);
    const auto* const x_d = reinterpret_cast<const float*>(x_q + static_cast<size_t>(a.q_rows) * static_cast<size_t>(a.n_embd));
    auto* const h_q = static_cast<uint8_t*>(a.hq);
    auto* const h_d = reinterpret_cast<float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));
    auto* const h_ds = h_d + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff / 32);

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        plan_groups_k<<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_gu plan_groups_k")) return false;
    }

    const dim3 gu_grid(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(max_groups));
    if (a.n_embd == 2048) {
        gu_iq3s_tc_k<8><<<gu_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                                                 h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    } else {
        gu_iq3s_tc_k<0><<<gu_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                                                 h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    }
    return report_cuda_err("gu_iq3s_tc_k");
}

bool run_dn(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!dn_ok(a)) return false;
    const int max_groups = static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const h_q = static_cast<const uint8_t*>(a.hq);
    const auto* const h_d = reinterpret_cast<const float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        plan_groups_k<<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_dn plan_groups_k")) return false;
    }

    const dim3 dn_grid(static_cast<unsigned>(a.n_embd / 64), static_cast<unsigned>(max_groups));
    if (a.n_ff == 512) {
        dn_iq3s_tc_k<2, false><<<dn_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.place_ids, nullptr,
                                                       h_q, h_d, a.out, a.down_off, a.n_embd, a.n_ff, 0);
    } else {
        dn_iq3s_tc_k<0, false><<<dn_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.place_ids, nullptr,
                                                       h_q, h_d, a.out, a.down_off, a.n_embd, a.n_ff, 0);
    }
    return report_cuda_err("dn_iq3s_tc_k");
}

bool dn_scatter_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.row_w || !a.out || a.acc_rows <= 0) return false;
    if (a.d_type != kTypeIq3s) return false;
    const size_t exp_dn = static_cast<size_t>(a.n_embd) * static_cast<size_t>(a.n_ff / 256) * kSbBytes;
    if (a.d_bytes != exp_dn || (a.d_bytes & 15u) != 0 || (a.down_off & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.hq) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.out) & 3u) != 0) return false;
    return true;
}

bool run_dn_scatter(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!dn_scatter_ok(a)) return false;
    const int max_groups = static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const h_q = static_cast<const uint8_t*>(a.hq);
    const auto* const h_d = reinterpret_cast<const float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        plan_groups_k<<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_dn_scatter plan_groups_k")) return false;
    }

    const dim3 dn_grid(static_cast<unsigned>(a.n_embd / 64), static_cast<unsigned>(max_groups));
    if (a.n_ff == 512) {
        dn_iq3s_tc_k<2, true><<<dn_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.tok_ids, a.row_w,
                                                      h_q, h_d, a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    } else {
        dn_iq3s_tc_k<0, true><<<dn_grid, 128, 0, s>>>(a.slot0, a.slot_at, groups, a.tok_ids, a.row_w,
                                                      h_q, h_d, a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    }
    return report_cuda_err("dn_iq3s_tc_k<scatter>");
}

bool run(const Args& a, void* stream) noexcept {
    if (!gu_ok(a) || !dn_ok(a)) return false;
    if (!run_gu(a, stream, /*plan_groups=*/true)) return false;
    return run_dn(a, stream, /*plan_groups=*/false);
}

}  // namespace strata::poly::moe_iq3s_tc

#endif  // !STRATA_POLY_NO_SM80_CUDA
