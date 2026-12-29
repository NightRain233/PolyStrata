// src/poly/qwen4_gdn_mid_chain.cu - Cross-generation CUDA SM80+/SM120 persistent 1-kernel
// GDN read-only mid-chain (q8_planes wqkv_gate+beta_alpha + conv4/SiLU/L2/gates/recurrence +
// RMSNorm*sigmoid/Q8_1 + q8_planes wo).
//
// Dual-path weight tile loader compiled with standard CMAKE_CUDA_ARCHITECTURES:
//   - __CUDA_ARCH__ >= 900: 1D cp.async.bulk + mbarrier + libcu++ cuda::access_property::streaming{}
//     (zero raw createpolicy.fractional PTX -> ODD_UR=0 on Blackwell).
//   - 800 <= __CUDA_ARCH__ < 900: 512-thread coalesced 16B cp.async.cg.shared.global + wait_group.
//
// Dynamic CTA grid G = clamp(mp_count, 64, 256) with single-wave residency guarantee (G <= mp_count):
//   - rec0 = G - 32: 32 Rec CTAs (b = rec0..G-1) execute 3 QKV tiles each, then enter Phase 2.
//   - Non-rec CTAs (b = 0..rec0-1) execute remaining 420 QKV+BA tiles first, then 256 Z tiles,
//     and immediately start early prefetch of wo tile ot = b (for b < 128) overlapping Phase 2.
//   - Phase 3 (wo 128 tiles of 16 rows): handles both G >= 160 (disjoint Out CTAs b = 0..127)
//     and 64 <= G < 160 (Rec CTAs b = rec0..min(G,128)-1 join Phase 3 after signaling C_REC,
//     and CTAs with b + G < 128 loop ot = b + G, b + 2*G, ... < 128).
#include "qwen4_gdn_mid_chain.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
#include <cuda/annotated_ptr>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace strata::poly {

namespace {

constexpr int kNEmbd = 2048;
constexpr int kKHeads = 16;
constexpr int kVHeads = 32;
constexpr int kSDim = 128;
constexpr int kConvDim = (2 * kKHeads + kVHeads) * kSDim;  // 8192
constexpr int kDInner = kVHeads * kSDim;                   // 4096
constexpr int kQgDim = kConvDim + kDInner;                 // 12288
constexpr int kBaDim = 2 * kVHeads;                        // 64
constexpr int kNbEmbd = kNEmbd / 32;                       // 64
constexpr int kNbInner = kDInner / 32;                     // 128

constexpr int kMidRecN = 32;
constexpr int kMidQkvTiles = 512;
constexpr int kMidBaTiles = 4;
constexpr int kMidZTiles = 256;
constexpr int kMidTotTiles = kMidQkvTiles + kMidBaTiles + kMidZTiles;  // 772
constexpr int kMidWoTiles = kNEmbd / 16;                               // 128
static_assert(kMidTotTiles + 2 == kGdnMidChainFlagsPerLayer, "flag slot count mismatch");

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36B");

struct MidLayerArgs {
    const int8_t* wqg_c;
    const __half* wqg_s;
    const int8_t* wba_c;
    const __half* wba_s;
    const int8_t* wo_c;
    const __half* wo_s;
    const float* conv_w;
    const float* past;
    const float* dt;
    const float* a;
    const float* state;
    const float* o_norm;
    float* qkv_gate;
    float* beta_alpha;
    float* ro_raw_qkv;
    float* qkv_out;
    float* alpha_out;
    float* beta_out;
    Q81Block* yq;
    float* bo;
};

struct MidSmem {
    // 2 stages of 16-row q8_planes tile (K=2048): 32768 B codes + 2048 B scales = 34816 B/stage.
    alignas(128) int8_t w_codes[2][16 * kNEmbd];
    alignas(128) __half w_scales[2][16 * kNbEmbd];
    // Pinned input x_q8_1 for Phase 1 (<= 8 rows x 64 blocks x 36 B = 18432 B);
    // reused in Phase 2 by Rec CTAs for s_q/s_k/s_v/s_out (16384 B + 80 B).
    union {
        alignas(128) Q81Block x_q8[kGdnMidChainMaxRows][kNbEmbd];
        struct {
            alignas(128) float q[kGdnMidChainMaxRows][kSDim];
            float k[kGdnMidChainMaxRows][kSDim];
            float v[kGdnMidChainMaxRows][kSDim];
            float out[kGdnMidChainMaxRows][kSDim];
            float da[kGdnMidChainMaxRows];
            float sa[kGdnMidChainMaxRows];
        } rec;
    } u;
    // Warp reduction buffer: [16 warps][16 rows][8 cols] = 8192 B.
    alignas(128) float red[16][16][8];
    alignas(64) uint64_t mbar[2];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Inline SFU sigmoid/exp/log keep register/stack pressure at STACK:0 LOCAL:0 on SM89 & SM120.
__device__ __forceinline__ float q4_sigmoid_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void red_rel_inc(uint32_t* p) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p) : "memory");
}

__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

#if (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint64_t l2_evict_first() {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cuda::access_property ap(cuda::access_property::streaming{});
    return static_cast<uint64_t>(ap);
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "wait_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra wait_%=;\n}\n"
        :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
#else
__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

__device__ __forceinline__ void q8_put_warp(Q81Block* row_q8, int col_d, float y) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(y));
    const float sum = warp_sum(y);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(y, d, amax);
    Q81Block* blk = row_q8 + (col_d >> 5);
    blk->qs[lane] = q;
    if (lane == 0) blk->ds = strata::kernels::q8_1_ds(d, sum);
}

// Dynamic Phase-1 tile scheduling for any CTA count G in [64..256], rec0 = G - 32.
// Rec CTAs (b >= rec0) always take 3 QKV tiles each (tiles 0..95).
// Non-rec CTAs (b < rec0) split the remaining 420 QKV+BA tiles (96..515) first, then 256 Z tiles (516..771).
__device__ __forceinline__ int mid_cta_ntiles(int b, int rec0) {
    if (b >= rec0) return 3;
    const int n_qba = (420 / rec0) + (b < (420 % rec0) ? 1 : 0);
    const int n_z = (kMidZTiles / rec0) + (b < (kMidZTiles % rec0) ? 1 : 0);
    return n_qba + n_z;
}

__device__ __forceinline__ int mid_cta_tile(int b, int k, int rec0) {
    if (b >= rec0) {
        return (b - rec0) + k * kMidRecN;
    }
    const int n_qba = (420 / rec0) + (b < (420 % rec0) ? 1 : 0);
    if (k < n_qba) {
        return 96 + b + k * rec0;
    }
    const int kz = k - n_qba;
    return 516 + b + kz * rec0;
}

__device__ __forceinline__ void p1_tile_ptrs(const MidLayerArgs& L, int tl, const int8_t*& csrc, const __half*& ssrc) {
    if (tl < kMidQkvTiles) {
        csrc = L.wqg_c + static_cast<size_t>(tl * 16) * kNEmbd;
        ssrc = L.wqg_s + static_cast<size_t>(tl * 16) * kNbEmbd;
    } else if (tl < kMidQkvTiles + kMidBaTiles) {
        const int bt = tl - kMidQkvTiles;
        csrc = L.wba_c + static_cast<size_t>(bt * 16) * kNEmbd;
        ssrc = L.wba_s + static_cast<size_t>(bt * 16) * kNbEmbd;
    } else {
        const int zt = tl - (kMidQkvTiles + kMidBaTiles);
        csrc = L.wqg_c + static_cast<size_t>(kConvDim + zt * 16) * kNEmbd;
        ssrc = L.wqg_s + static_cast<size_t>(kConvDim + zt * 16) * kNbEmbd;
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(512, 1)
q4_gdn_mid_chain_kernel(const __grid_constant__ MidLayerArgs L,
                        const Q81Block* xq_in,
                        uint32_t* flags,
                        uint32_t epoch,
                        int T,
                        float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(128) uint8_t sm_raw[];
    MidSmem& S = *reinterpret_cast<MidSmem*>(sm_raw);

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t_col = lane & 3;
    const int b = static_cast<int>(blockIdx.x);
    const int G = static_cast<int>(gridDim.x);
    const int rec0 = G - kMidRecN;
    const int n_tiles = mid_cta_ntiles(b, rec0);

#if (__CUDA_ARCH__ >= 900)
    const uint64_t pol = l2_evict_first();
    if (tid == 0) {
        mbar_init(&S.mbar[0], 1);
        mbar_init(&S.mbar[1], 1);
        mbar_fence();
    }

    // Scalar parity bits avoid an 8-byte local stack frame when indexed by runtime `slot`.
    uint32_t par0 = 0u;
    uint32_t par1 = 0u;

    auto issue_p1 = [&](int k, int slot) {
        if (tid == 0) {
            const int tl = mid_cta_tile(b, k, rec0);
            const int8_t* csrc = nullptr;
            const __half* ssrc = nullptr;
            p1_tile_ptrs(L, tl, csrc, ssrc);
            mbar_expect_tx(&S.mbar[slot], 16 * kNEmbd + 16 * kNbEmbd * 2);
            bulk_g2s(S.w_codes[slot], csrc, 16 * kNEmbd, &S.mbar[slot], pol);
            bulk_g2s(S.w_scales[slot], ssrc, 16 * kNbEmbd * 2, &S.mbar[slot], pol);
        }
    };

    auto wait_p1 = [&](int /*k*/, int slot) {
        if (slot == 0) {
            mbar_wait(&S.mbar[0], par0);
            par0 ^= 1u;
        } else {
            mbar_wait(&S.mbar[1], par1);
            par1 ^= 1u;
        }
    };

    auto issue_wo = [&](int ot) {
        if (tid == 0) {
            const size_t rbase = static_cast<size_t>(ot * 16);
            mbar_expect_tx(&S.mbar[0], 16 * kNEmbd + 16 * kNbEmbd * 2);
            mbar_expect_tx(&S.mbar[1], 16 * kNEmbd + 16 * kNbEmbd * 2);
            for (int r = 0; r < 16; ++r) {
                const int8_t* row_c = L.wo_c + (rbase + r) * kDInner;
                const __half* row_s = L.wo_s + (rbase + r) * kNbInner;
                bulk_g2s(S.w_codes[0] + r * kNEmbd, row_c, kNEmbd, &S.mbar[0], pol);
                bulk_g2s(S.w_scales[0] + r * kNbEmbd, row_s, kNbEmbd * 2, &S.mbar[0], pol);
                bulk_g2s(S.w_codes[1] + r * kNEmbd, row_c + kNEmbd, kNEmbd, &S.mbar[1], pol);
                bulk_g2s(S.w_scales[1] + r * kNbEmbd, row_s + kNbEmbd, kNbEmbd * 2, &S.mbar[1], pol);
            }
        }
    };

    auto wait_wo = [&]() {
        mbar_wait(&S.mbar[0], par0);
        par0 ^= 1u;
        mbar_wait(&S.mbar[1], par1);
        par1 ^= 1u;
    };
#else
    auto issue_p1 = [&](int k, int slot) {
        const int tl = mid_cta_tile(b, k, rec0);
        const int8_t* csrc = nullptr;
        const __half* ssrc = nullptr;
        p1_tile_ptrs(L, tl, csrc, ssrc);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int off16 = (tid + j * 512) * 16;
            cp16_cg(S.w_codes[slot] + off16, csrc + off16);
        }
        if (tid < 128) {
            const int off8 = tid * 8;
            cp16_cg(S.w_scales[slot] + off8, ssrc + off8);
        }
        cp_commit();
    };

    auto wait_p1 = [&](int k, int /*slot*/) {
        if (k + 1 < n_tiles) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
    };

    auto issue_wo = [&](int ot) {
        const size_t rbase = static_cast<size_t>(ot * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + j * 512;
            const int r = idx >> 7;
            const int c16 = (idx & 127) * 16;
            const int8_t* row_c = L.wo_c + (rbase + r) * kDInner;
            cp16_cg(S.w_codes[0] + r * kNEmbd + c16, row_c + c16);
            cp16_cg(S.w_codes[1] + r * kNEmbd + c16, row_c + kNEmbd + c16);
        }
        if (tid < 128) {
            const int r = tid >> 3;
            const int s8 = (tid & 7) * 8;
            const __half* row_s = L.wo_s + (rbase + r) * kNbInner;
            cp16_cg(S.w_scales[0] + r * kNbEmbd + s8, row_s + s8);
            cp16_cg(S.w_scales[1] + r * kNbEmbd + s8, row_s + kNbEmbd + s8);
        }
        cp_commit();
    };

    auto wait_wo = [&]() {
        cp_wait<0>();
        __syncthreads();
    };
#endif

    // Prime first 2 constant read-only Phase-1 weight tiles BEFORE pdl_wait() so weight fetches
    // overlap the preceding q4_gr_up kernel under Programmatic Dependent Launch (SM90+).
    if (n_tiles > 0) issue_p1(0, 0);
    if (n_tiles > 1) issue_p1(1, 1);

    // Allow dependent consumer (q4_gr_norm) to schedule onto freed SMs while waiting on predecessor
    // writes to xq_in before touching dynamic activations or flags.
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    // Pin input x_q8_1 [T][64] into SMEM via coherent loads (never __ldg across PDL).
    {
        const uint32_t total_u4 = static_cast<uint32_t>((T * kNbEmbd * sizeof(Q81Block)) / 16);
        const uint4* src4 = reinterpret_cast<const uint4*>(xq_in);
        uint4* dst4 = reinterpret_cast<uint4*>(&S.u.x_q8[0][0]);
        for (uint32_t i = static_cast<uint32_t>(tid); i < total_u4; i += 512u) {
            dst4[i] = src4[i];
        }
    }
    __syncthreads();

    // ======== PHASE 1: wqkv_gate + beta_alpha (772 tiles of 16 rows) ========
    for (int k = 0; k < n_tiles; ++k) {
        const int slot = k & 1;
        wait_p1(k, slot);

        // 16 warps split K=2048 into 16 slices of 128 (4 blocks of 32 per warp).
        const int blk0 = wp * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int b4 = 0; b4 < 4; ++b4) {
            const int kb = blk0 + b4;
            const int8_t* w0 = S.w_codes[slot] + g * kNEmbd + kb * 32;
            const int8_t* w1 = S.w_codes[slot] + (g + 8) * kNEmbd + kb * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0 + t_col * 4);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w1 + t_col * 4);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w0 + 16 + t_col * 4);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w1 + 16 + t_col * 4);

            const Q81Block& xb = S.u.x_q8[g < T ? g : 0][kb];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(xb.qs + t_col * 4) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(xb.qs + 16 + t_col * 4) : 0u;

            int32_t d[4];
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

            const float dw0 = __half2float(S.w_scales[slot][g * kNbEmbd + kb]);
            const float dw1 = __half2float(S.w_scales[slot][(g + 8) * kNbEmbd + kb]);
            const int c0 = 2 * t_col, c1 = c0 + 1;
            const float dx0 = (c0 < T) ? __low2float(S.u.x_q8[c0][kb].ds) : 0.0f;
            const float dx1 = (c1 < T) ? __low2float(S.u.x_q8[c1][kb].ds) : 0.0f;

            acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
            acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
            acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
            acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
        }

        S.red[wp][g][2 * t_col] = acc[0];
        S.red[wp][g][2 * t_col + 1] = acc[1];
        S.red[wp][g + 8][2 * t_col] = acc[2];
        S.red[wp][g + 8][2 * t_col + 1] = acc[3];
        __syncthreads();

        // Issue next tile into the freed weight slot while threads 0..127 reduce and store.
        if (k + 2 < n_tiles) issue_p1(k + 2, slot);

        if (tid < 128) {
            const int r = tid >> 3;
            const int col = tid & 7;
            if (col < T) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s0 += S.red[w][r][col];
#pragma unroll
                for (int w = 8; w < 16; ++w) s1 += S.red[w][r][col];
                const float val = s0 + s1;
                const int tl = mid_cta_tile(b, k, rec0);
                if (tl < kMidQkvTiles) {
                    L.qkv_gate[static_cast<size_t>(col) * kQgDim + tl * 16 + r] = val;
                } else if (tl < kMidQkvTiles + kMidBaTiles) {
                    const int bt = tl - kMidQkvTiles;
                    L.beta_alpha[static_cast<size_t>(col) * kBaDim + bt * 16 + r] = val;
                } else {
                    const int zt = tl - (kMidQkvTiles + kMidBaTiles);
                    L.qkv_gate[static_cast<size_t>(col) * kQgDim + kConvDim + zt * 16 + r] = val;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int tl = mid_cta_tile(b, k, rec0);
            st_rel(&flags[tl], epoch);
        }
    }

    // ======== EARLY WO PREFETCH FOR NON-REC OUT CTAs (b < rec0 && b < 128) ========
    // Overlap loading wo tile ot = b (K=4096 split into slots 0 & 1) with Phase 2 recurrence!
    if (b < rec0 && b < kMidWoTiles) {
        issue_wo(b);
    }

    // ======== PHASE 2: REC CTAs (b = rec0..G-1, 1 CTA per V-head h = b - rec0) ========
    if (b >= rec0) {
        const int h = b - rec0;
        const int hk = h % kKHeads;

        // Preload read-only GDN state directly into registers c[8] before polling QKV flags.
        float4 c[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = wp * 8 + jj;
            const size_t mine = (static_cast<size_t>(h) * kSDim + j) * kSDim;
            c[jj] = __ldcs(reinterpret_cast<const float4*>(L.state + mine) + lane);
        }

        // Poll head h's 24 QKV tiles + 2 BA tiles (beta in 512..513, alpha in 514..515).
        if (wp == 0) {
            int fidx = -1;
            if (lane < 8) fidx = hk * 8 + lane;
            else if (lane < 16) fidx = 128 + hk * 8 + (lane - 8);
            else if (lane < 24) fidx = 256 + h * 8 + (lane - 16);
            else if (lane == 24) fidx = 512 + (h >> 4);
            else if (lane == 25) fidx = 514 + (h >> 4);
            while (!__all_sync(0xffffffffu, fidx < 0 || ld_acq(&flags[fidx]) == epoch)) {}
        }
        __syncthreads();

        // Parallel conv4+SiLU for Q (warps 0..3), K (warps 4..7), V (warps 8..11), and gates (warp 12).
        const int grp = tid >> 7;
        const int d = tid & 127;
        const bool write_qk = (h < kKHeads);

        if (grp < 3) {
            const int ch = (grp == 0) ? (hk * kSDim + d)
                         : (grp == 1) ? (kKHeads * kSDim + hk * kSDim + d)
                                      : (2 * kKHeads * kSDim + h * kSDim + d);
            const float* wc = L.conv_w + static_cast<size_t>(ch) * 4;
            const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
            const float* st = L.past + static_cast<size_t>(ch) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];

            for (int t = 0; t < T; ++t) {
                const float v = L.qkv_gate[static_cast<size_t>(t) * kQgDim + ch];
                if (grp == 2 || write_qk) L.ro_raw_qkv[static_cast<size_t>(t) * kConvDim + ch] = v;
                const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
                s0 = s1;
                s1 = s2;
                s2 = v;
                const float y = sum * q4_sigmoid_fast(sum);
                if (grp == 0) {
                    S.u.rec.q[t][d] = y;
                } else if (grp == 1) {
                    S.u.rec.k[t][d] = y;
                } else {
                    S.u.rec.v[t][d] = y;
                    L.qkv_out[static_cast<size_t>(t) * kConvDim + ch] = y;
                }
            }
        } else if (wp == 12 && lane < T) {
            const float* ba = L.beta_alpha + static_cast<size_t>(lane) * kBaDim;
            const float raw_b = ba[h];
            const float raw_a = ba[kVHeads + h];
            const float gv = raw_a + L.dt[h];
            const float sp = (gv > 20.0f) ? gv : __logf(1.0f + __expf(gv));
            const float da = __expf(sp * L.a[h]);
            const float sa = q4_sigmoid_fast(raw_b);
            S.u.rec.da[lane] = da;
            S.u.rec.sa[lane] = sa;
            L.alpha_out[static_cast<size_t>(lane) * kVHeads + h] = da;
            L.beta_out[static_cast<size_t>(lane) * kVHeads + h] = sa;
        }
        __syncthreads();

        // L2 norm for Q (warps 0..T-1) and K (warps 8..8+T-1): 1 warp per token (4 elems/lane).
        constexpr float kInvSqrt128 = 0.08838834764831844f;
        if (wp < T) {
            const int t = wp;
            float4 q4 = reinterpret_cast<float4*>(S.u.rec.q[t])[lane];
            const float ss = warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
            const float inv = kInvSqrt128 * rsqrtf(ss + eps);
            q4.x *= inv;
            q4.y *= inv;
            q4.z *= inv;
            q4.w *= inv;
            reinterpret_cast<float4*>(S.u.rec.q[t])[lane] = q4;
            if (write_qk) {
                reinterpret_cast<float4*>(L.qkv_out + static_cast<size_t>(t) * kConvDim +
                                          static_cast<size_t>(hk) * kSDim)[lane] = q4;
            }
        } else if (wp >= 8 && wp < 8 + T) {
            const int t = wp - 8;
            float4 k4 = reinterpret_cast<float4*>(S.u.rec.k[t])[lane];
            const float ss = warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
            const float inv = rsqrtf(ss + eps);
            k4.x *= inv;
            k4.y *= inv;
            k4.z *= inv;
            k4.w *= inv;
            reinterpret_cast<float4*>(S.u.rec.k[t])[lane] = k4;
            if (write_qk) {
                reinterpret_cast<float4*>(L.qkv_out + static_cast<size_t>(t) * kConvDim +
                                          static_cast<size_t>(kKHeads + hk) * kSDim)[lane] = k4;
            }
        }
        __syncthreads();

        // Zero-barrier warp-private GDN recurrence across t = 0..T-1.
        for (int t = 0; t < T; ++t) {
            const float4 qv = reinterpret_cast<const float4*>(S.u.rec.q[t])[lane];
            const float4 kv = reinterpret_cast<const float4*>(S.u.rec.k[t])[lane];
            const float da = S.u.rec.da[t];
            const float sa = S.u.rec.sa[t];
            const float4 dk = make_float4(da * kv.x, da * kv.y, da * kv.z, da * kv.w);
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int j = wp * 8 + jj;
                const float va = S.u.rec.v[t][j];
                float sk = fmaf(c[jj].x, dk.x, fmaf(c[jj].y, dk.y, fmaf(c[jj].z, dk.z, c[jj].w * dk.w)));
                sk = warp_sum(sk);
                const float delta = (va - sk) * sa;
                c[jj].x = fmaf(da, c[jj].x, kv.x * delta);
                c[jj].y = fmaf(da, c[jj].y, kv.y * delta);
                c[jj].z = fmaf(da, c[jj].z, kv.z * delta);
                c[jj].w = fmaf(da, c[jj].w, kv.w * delta);
                float o = fmaf(c[jj].x, qv.x, fmaf(c[jj].y, qv.y, fmaf(c[jj].z, qv.z, c[jj].w * qv.w)));
                o = warp_sum(o);
                if (lane == 0) S.u.rec.out[t][j] = o;
            }
        }
        __syncthreads();

        // Poll head h's 8 Z tiles (516 + h*8 + 0..7).
        if (wp == 0 && lane < 8) {
            const int zidx = kMidQkvTiles + kMidBaTiles + h * 8 + lane;
            while (ld_acq(&flags[zidx]) != epoch) {}
        }
        __syncthreads();

        // Fused RMSNorm * sigmoid(z) + Q8_1 quantize directly into L.yq[t][h*4 .. h*4+3].
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int t = t0 + (tid >> 7);
            const int dd = tid & 127;
            if (t < T) {
                const float o = S.u.rec.out[t][dd];
                const float sq = warp_sum(o * o);
                const int sub_w = (tid >> 5) & 3;
                if (lane == 0) S.red[t - t0][0][sub_w] = sq;
            }
            __syncthreads();
            if (t < T) {
                const int ti = t - t0;
                const float os = S.red[ti][0][0] + S.red[ti][0][1] + S.red[ti][0][2] + S.red[ti][0][3];
                const float o = S.u.rec.out[t][dd];
                const float z = L.qkv_gate[static_cast<size_t>(t) * kQgDim + kConvDim +
                                           static_cast<size_t>(h) * kSDim + dd];
                const float y = (o * rsqrtf(os * (1.0f / float(kSDim)) + eps)) *
                                __ldg(L.o_norm + dd) * q4_sigmoid_fast(z);
                q8_put_warp(L.yq + static_cast<size_t>(t) * kNbInner, h * kSDim + dd, y);
            }
            __syncthreads();
        }

        // Release head completion to Phase-3 Out CTAs.
        if (tid == 0) red_rel_inc(&flags[kMidTotTiles]);

        // When G < 160 (e.g. 64..159), Rec CTAs with b < 128 also compute wo tiles starting at ot = b.
        if (b < kMidWoTiles) {
            issue_wo(b);
        }
    }

    // ======== PHASE 3: OUT CTAs (wo [2048 x 4096] = 128 tiles of 16 rows) ========
    if (b < kMidWoTiles) {
        auto compute_wo_tile = [&](int ot) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int blk_off = half * 64 + wp * 4;
#pragma unroll
                for (int b4 = 0; b4 < 4; ++b4) {
                    const int kb_local = wp * 4 + b4;
                    const int kb_glob = blk_off + b4;
                    const int8_t* w0 = S.w_codes[half] + g * kNEmbd + kb_local * 32;
                    const int8_t* w1 = S.w_codes[half] + (g + 8) * kNEmbd + kb_local * 32;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0 + t_col * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w1 + t_col * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w0 + 16 + t_col * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w1 + 16 + t_col * 4);

                    // Coherent normal loads from L.yq (written by Phase 2 CTAs; NEVER __ldg).
                    uint32_t b0 = 0u, b1 = 0u;
                    if (g < T) {
                        const Q81Block* xb = L.yq + static_cast<size_t>(g) * kNbInner + kb_glob;
                        b0 = *reinterpret_cast<const uint32_t*>(xb->qs + t_col * 4);
                        b1 = *reinterpret_cast<const uint32_t*>(xb->qs + 16 + t_col * 4);
                    }
                    int32_t d[4];
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const float dw0 = __half2float(S.w_scales[half][g * kNbEmbd + kb_local]);
                    const float dw1 = __half2float(S.w_scales[half][(g + 8) * kNbEmbd + kb_local]);
                    const int c0 = 2 * t_col, c1 = c0 + 1;
                    const float dx0 =
                        (c0 < T) ? __low2float(L.yq[static_cast<size_t>(c0) * kNbInner + kb_glob].ds) : 0.0f;
                    const float dx1 =
                        (c1 < T) ? __low2float(L.yq[static_cast<size_t>(c1) * kNbInner + kb_glob].ds) : 0.0f;

                    acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
                    acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
                    acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
                    acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
                }
            }

            S.red[wp][g][2 * t_col] = acc[0];
            S.red[wp][g][2 * t_col + 1] = acc[1];
            S.red[wp][g + 8][2 * t_col] = acc[2];
            S.red[wp][g + 8][2 * t_col + 1] = acc[3];
            __syncthreads();

            if (tid < 128) {
                const int r = tid >> 3;
                const int col = tid & 7;
                if (col < T) {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) s0 += S.red[w][r][col];
#pragma unroll
                    for (int w = 8; w < 16; ++w) s1 += S.red[w][r][col];
                    L.bo[static_cast<size_t>(col) * kNEmbd + ot * 16 + r] = s0 + s1;
                }
            }
        };

        // Wait for our early-prefetched tile ot = b AND for all 32 Rec CTAs to finish L.yq.
        wait_wo();
        const uint32_t target_rec = epoch * static_cast<uint32_t>(kMidRecN);
        if (tid == 0) {
            while (ld_acq(&flags[kMidTotTiles]) < target_rec) {}
        }
        __syncthreads();

        compute_wo_tile(b);

        // When G < 128 (e.g. 64..127), CTAs with b + G < 128 loop over the remaining wo tiles.
        for (int ot = b + G; ot < kMidWoTiles; ot += G) {
            __syncthreads();
            issue_wo(ot);
            wait_wo();
            compute_wo_tile(ot);
        }
    }
#else
    (void) L;
    (void) xq_in;
    (void) flags;
    (void) epoch;
    (void) T;
    (void) eps;
#endif
}

struct DevMidCaps {
    int probed = 0;
    int cc_major = 0;
    int mp_count = 0;
    int max_smem_optin = 0;
    bool warmed = false;
};

constexpr int kMaxDevs = 64;
std::atomic<int> g_dev_state[kMaxDevs];  // 0 = unprobed, 1 = probing, 2 = ready
DevMidCaps g_dev_caps[kMaxDevs];
std::atomic<bool> g_dev_warmed[kMaxDevs];

bool query_dev_caps(int device, int& out_dev, DevMidCaps& out_caps) noexcept {
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    out_dev = dev;

    int st = g_dev_state[dev].load(std::memory_order_acquire);
    if (st == 2) {
        out_caps = g_dev_caps[dev];
        out_caps.warmed = g_dev_warmed[dev].load(std::memory_order_acquire);
        return true;
    }

    int maj = 0, mps = 0, optin = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mps, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    DevMidCaps c{};
    c.probed = 1;
    c.cc_major = maj;
    c.mp_count = mps;
    c.max_smem_optin = optin;
    c.warmed = g_dev_warmed[dev].load(std::memory_order_acquire);

    int expected = 0;
    if (g_dev_state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        g_dev_caps[dev] = c;
        g_dev_state[dev].store(2, std::memory_order_release);
    }
    out_caps = c;
    return true;
}

bool caps_eligible(const DevMidCaps& c) noexcept {
    return c.cc_major >= 8 &&
           c.mp_count >= kGdnMidChainMinCtas &&
           c.max_smem_optin >= static_cast<int>(sizeof(MidSmem));
}

bool warm_device_impl(int dev, const DevMidCaps& c) noexcept {
    if (!caps_eligible(c)) return false;
    if (g_dev_warmed[dev].load(std::memory_order_acquire)) return true;

    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (prev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        restore = true;
    }

    const cudaError_t e = cudaFuncSetAttribute(
        q4_gdn_mid_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(MidSmem)));
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
    } else {
        g_dev_warmed[dev].store(true, std::memory_order_release);
    }

    if (restore && cudaSetDevice(prev) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    return e == cudaSuccess;
}

}  // namespace

bool gdn_mid_chain_supported(int device, int n_embd, int k_heads, int v_heads, int s_dim) noexcept {
    if (n_embd != kNEmbd || k_heads != kKHeads || v_heads != kVHeads || s_dim != kSDim) return false;
    int dev = 0;
    DevMidCaps c{};
    if (!query_dev_caps(device, dev, c)) return false;
    return caps_eligible(c);
}

bool gdn_mid_chain_warm(int device) noexcept {
    int dev = 0;
    DevMidCaps c{};
    if (!query_dev_caps(device, dev, c)) return false;
    return warm_device_impl(dev, c);
}

bool gdn_mid_chain_run(const GdnMidChainArgs& args, void* stream) noexcept {
    if (args.rows < 1 || args.rows > kGdnMidChainMaxRows || args.epoch == 0u) return false;
    if (!args.wqg_planes || !args.wba_planes || !args.wo_planes ||
        !args.conv_w || !args.past || !args.dt || !args.a || !args.state || !args.o_norm ||
        !args.xq_in || !args.qkv_gate || !args.beta_alpha || !args.ro_raw_qkv ||
        !args.qkv_out || !args.alpha_out || !args.beta_out || !args.yq || !args.bo || !args.flags) {
        return false;
    }
    const uintptr_t align_or =
        reinterpret_cast<uintptr_t>(args.wqg_planes) | reinterpret_cast<uintptr_t>(args.wba_planes) |
        reinterpret_cast<uintptr_t>(args.wo_planes) | reinterpret_cast<uintptr_t>(args.xq_in) |
        reinterpret_cast<uintptr_t>(args.yq) | reinterpret_cast<uintptr_t>(args.state) |
        reinterpret_cast<uintptr_t>(args.qkv_out);
    if ((align_or & 15u) != 0u) return false;

    int dev = 0;
    DevMidCaps c{};
    if (!query_dev_caps(-1, dev, c) || !caps_eligible(c)) return false;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!c.warmed) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cap_st != cudaStreamCaptureStatusNone) {
            // Never invoke cudaFuncSetAttribute inside CUDA Graph capture.
            return false;
        }
        if (!warm_device_impl(dev, c)) return false;
    }

    int grid_ctas = std::min(c.mp_count, kGdnMidChainMaxCtas);
    if (args.grid_override > 0) {
        if (args.grid_override < kGdnMidChainMinCtas || args.grid_override > c.mp_count ||
            args.grid_override > kGdnMidChainMaxCtas) {
            return false;
        }
        grid_ctas = args.grid_override;
    }

    MidLayerArgs la{};
    la.wqg_c = static_cast<const int8_t*>(args.wqg_planes);
    la.wqg_s = reinterpret_cast<const __half*>(la.wqg_c + static_cast<size_t>(kQgDim) * kNEmbd);
    la.wba_c = static_cast<const int8_t*>(args.wba_planes);
    la.wba_s = reinterpret_cast<const __half*>(la.wba_c + static_cast<size_t>(kBaDim) * kNEmbd);
    la.wo_c = static_cast<const int8_t*>(args.wo_planes);
    la.wo_s = reinterpret_cast<const __half*>(la.wo_c + static_cast<size_t>(kNEmbd) * kDInner);
    la.conv_w = args.conv_w;
    la.past = args.past;
    la.dt = args.dt;
    la.a = args.a;
    la.state = args.state;
    la.o_norm = args.o_norm;
    la.qkv_gate = args.qkv_gate;
    la.beta_alpha = args.beta_alpha;
    la.ro_raw_qkv = args.ro_raw_qkv;
    la.qkv_out = args.qkv_out;
    la.alpha_out = args.alpha_out;
    la.beta_out = args.beta_out;
    la.yq = static_cast<Q81Block*>(args.yq);
    la.bo = args.bo;

    strata::kernels::launch_pdl(q4_gdn_mid_chain_kernel, dim3(static_cast<unsigned>(grid_ctas)), dim3(512u),
                                sizeof(MidSmem), st, la, static_cast<const Q81Block*>(args.xq_in), args.flags,
                                args.epoch, args.rows, args.eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::poly
