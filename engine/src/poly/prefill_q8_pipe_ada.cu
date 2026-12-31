// src/poly/prefill_q8_pipe_ada.cu - 0-ULP LDSM double-buffered per-32 q8_planes prefill GEMM
// companion for Ada sm_89 (64x128 BK=64 ST=2 2-CTA/SM + 128x128 BK=128 ST=2 1-CTA/SM, 0 spills, 0 B extra VRAM).
#include "prefill_q8_pipe_ada.hpp"

#if !defined(STRATA_NO_GPU) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_hw_topo.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

// Local patch: __grid_constant__ needs compute_70+; drop it for Pascal (sm_6x) device passes.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_PIPE_ADA_GRID_CONST
#else
#define STRATA_PIPE_ADA_GRID_CONST __grid_constant__
#endif

namespace strata::poly::prefill_q8 {

namespace {

std::atomic<int> g_pipe_ada_override{-1};
std::atomic<int8_t> g_caps_ready[64]{};
std::atomic<int> g_caps_major[64]{};
std::atomic<int> g_caps_smem_optin[64]{};
std::atomic<int8_t> g_ptx80_ready[64]{};
std::atomic<int8_t> g_smem128_ready[64]{};

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

inline void ck_pipe(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("prefill_q8_pipe_ada::") + what + ": " + cudaGetErrorString(e));
    }
}

inline bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported ||
           e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit ||
           e == cudaErrorStreamCaptureIsolation;
}

inline bool stream_is_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(st, &cap);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: avoid cudaFuncSetAttribute / cudaFuncGetAttributes if capture state unknown
    }
    return cap != cudaStreamCaptureStatusNone;
}

inline bool get_pipe_caps(int& dev, int& major, int& max_smem_optin) noexcept {
    dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int8_t state = g_caps_ready[dev].load(std::memory_order_acquire);
    if (state == 0) {
        int maj = 0;
        int smem = 0;
        const cudaError_t e1 = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        if (e1 != cudaSuccess) {
            (void) cudaGetLastError();
            if (!is_capture_error(e1) && e1 == cudaErrorInvalidDevice) {
                g_caps_ready[dev].store(-1, std::memory_order_release);
            }
            return false;
        }
        const cudaError_t e2 = cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (e2 != cudaSuccess) {
            (void) cudaGetLastError();
            if (!is_capture_error(e2) && e2 == cudaErrorInvalidDevice) {
                g_caps_ready[dev].store(-1, std::memory_order_release);
            }
            return false;
        }
        g_caps_major[dev].store(maj, std::memory_order_relaxed);
        g_caps_smem_optin[dev].store(smem, std::memory_order_relaxed);
        state = (maj >= 8) ? 1 : -1;
        g_caps_ready[dev].store(state, std::memory_order_release);
    }
    if (state < 0) return false;
    major = g_caps_major[dev].load(std::memory_order_relaxed);
    max_smem_optin = g_caps_smem_optin[dev].load(std::memory_order_relaxed);
    return true;
}

struct PipeSeg {
    const int8_t* w_codes;
    const uint16_t* w_scale;
    float* dst;
    int64_t ld;
    float out_scale;
    int rows;
    int w_sc_ld;
    int tile0;
    const float* row_gate;
    int epi;
};

struct PipeArgs {
    PipeSeg seg[kMaxSegments];
    const int8_t* act_codes;
    const float* a_scale;
    int nseg;
    int ntok;
    int k_cols;
    int tok_tiles;
    int total_tiles;
    int k_tiles;
    int a_sc_ld;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ unsigned su(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp16_cg(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3,
                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ int sw128(int r, int b) {
    return r * 128 + (b ^ ((r & 7) << 4));
}

__device__ __forceinline__ int sw64(int r, int b) {
    return (r << 6) | (b ^ (((r >> 1) & 3) << 4));
}

// Identical bit-for-bit to store_pair() in prefill_q8_gemm.cu.
__device__ __forceinline__ void pipe_store_pair(float* dst_f, int64_t tk, int64_t ld, int r, int rows,
                                                float v0, float v1, int epi) {
    if (epi == static_cast<int>(Epilogue::StoreBF16)) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_f) + tk * ld + r;
        if (r + 1 < rows && ((reinterpret_cast<uintptr_t>(dst16) & 3u) == 0u)) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(dst16) = b2;
        } else {
            dst16[0] = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
            if (r + 1 < rows) dst16[1] = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
        }
        return;
    }
    float* p = dst_f + tk * ld + r;
    const bool aligned2 = (r + 1 < rows) && ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);
    if (epi == static_cast<int>(Epilogue::Add)) {
        if (aligned2) {
            float2* p2 = reinterpret_cast<float2*>(p);
            float2 cur = *p2;
            cur.x += v0;
            cur.y += v1;
            *p2 = cur;
        } else {
            p[0] += v0;
            if (r + 1 < rows) p[1] += v1;
        }
    } else {
        if (aligned2) {
            *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
        } else {
            p[0] = v0;
            if (r + 1 < rows) p[1] = v1;
        }
    }
}

template <int BT, int BR, int BK>
__device__ __forceinline__ void pipe_gemm_body(const PipeArgs& p, unsigned char* raw) {
    static_assert((BT == 64 && BR == 128 && BK == 64) || (BT == 128 && BR == 128 && BK == 128),
                  "Supported pipe tiles: 64x128 BK=64 and 128x128 BK=128");
    constexpr int ST = 2;
    constexpr int KB = BK / 32;
    constexpr int WT = BT / 32;
    constexpr int WR = BR / 32;
    constexpr int NT = WT * WR * 32;
    constexpr int MT = 2;
    constexpr int MR = 4;
    constexpr int ACT_B = ST * BT * BK;
    constexpr int WT_B = ST * BR * BK;
    constexpr int ASC_B = ST * KB * BT * static_cast<int>(sizeof(float));

    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + WT_B);
    __half* wsc = reinterpret_cast<__half*>(reinterpret_cast<unsigned char*>(asc) + ASC_B);

    // Swizzled CTA tile scheduling (groups of 8 row tiles for L2 reuse of activations).
    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) {
        if (rt >= p.seg[i].tile0) si = i;
    }
    const int row0 = (rt - p.seg[si].tile0) * BR;
    const int tok0 = tt * BT;
    const int seg_rows = p.seg[si].rows;
    const int seg_w_sc_ld = p.seg[si].w_sc_ld;
    const int8_t* const seg_w_codes = p.seg[si].w_codes;
    const uint16_t* const seg_w_scale = p.seg[si].w_scale;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk = warp / WR;
    const int wrw = warp % WR;

    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int t_off = wtk * 32 + (lane >> 2);
    const int r_off = wrw * 32 + 2 * (lane & 3);

    auto sw_fn = [](int r, int b) {
        if constexpr (BK == 128) return sw128(r, b);
        else return sw64(r, b);
    };

    auto issue = [&](int kt, int st) {
        unsigned char* as = act + st * BT * BK;
        unsigned char* ws = wt + st * BR * BK;
        float* a_s = asc + st * KB * BT;
        __half* w_s = wsc + st * KB * BR;
        constexpr int CH_PER_ROW = BK / 16;
        constexpr int CH_SHIFT = (BK == 128) ? 3 : 2;
        constexpr int CH_MASK = CH_PER_ROW - 1;
        constexpr int ACT_ITERS = (BT * CH_PER_ROW) / NT;
        constexpr int WT_ITERS = (BR * CH_PER_ROW) / NT;
#pragma unroll
        for (int i = 0; i < ACT_ITERS; ++i) {
            const int id = tid + i * NT;
            const int r = id >> CH_SHIFT;
            const int b = (id & CH_MASK) << 4;
            const bool ok = (tok0 + r < p.ntok);
            const size_t off = ok ? (static_cast<size_t>(tok0 + r) * static_cast<size_t>(p.k_cols) +
                                     static_cast<size_t>(kt) * BK + b)
                                  : 0u;
            cp16_ca(as + sw_fn(r, b), p.act_codes + off, ok);
        }
#pragma unroll
        for (int i = 0; i < WT_ITERS; ++i) {
            const int id = tid + i * NT;
            const int r = id >> CH_SHIFT;
            const int b = (id & CH_MASK) << 4;
            const bool ok = (row0 + r < seg_rows);
            const size_t off = ok ? (static_cast<size_t>(row0 + r) * static_cast<size_t>(p.k_cols) +
                                     static_cast<size_t>(kt) * BK + b)
                                  : 0u;
            cp16_cg(ws + sw_fn(r, b), seg_w_codes + off, ok);
        }
        constexpr int ASC_CHUNKS = (KB * BT) / 4;
        if (tid < ASC_CHUNKS) {
            constexpr int PER_KS = BT / 4;
            const int ks = tid / PER_KS;
            const int oa = (tid % PER_KS) * 4;
            const size_t soff = static_cast<size_t>(kt * KB + ks) * static_cast<size_t>(p.a_sc_ld) +
                                static_cast<size_t>(tok0 + oa);
            cp16_ca(a_s + ks * BT + oa, p.a_scale + soff, true);
        }
        constexpr int WSC_CHUNKS = (KB * BR) / 8;
        if (tid < WSC_CHUNKS) {
            constexpr int PER_KS = BR / 8;
            const int ks = tid / PER_KS;
            const int ow = (tid % PER_KS) * 8;
            const size_t soff = static_cast<size_t>(kt * KB + ks) * static_cast<size_t>(seg_w_sc_ld) +
                                static_cast<size_t>(row0 + ow);
            cp16_ca(w_s + ks * BR + ow, seg_w_scale + soff, true);
        }
    };

    float acc[MT][MR][4] = {};

    issue(0, 0);
    cp_commit();

    int st_rd = 0;
    int st_wr = 1;
    for (int kt = 0; kt < p.k_tiles; ++kt) {
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < p.k_tiles) {
            issue(kt + 1, st_wr);
            cp_commit();
        }

        const unsigned char* as = act + st_rd * BT * BK;
        const unsigned char* ws = wt + st_rd * BR * BK;
        const float* a_sc = asc + st_rd * KB * BT;
        const __half* w_sc = wsc + st_rd * KB * BR;

        unsigned b_cur[MR][2], b_nxt[MR][2];
        unsigned a_cur[MT][4], a_nxt[MT][4];
        __half2 db_cur[MR], db_nxt[MR];
        float da_cur[MT][2], da_nxt[MT][2];

#pragma unroll
        for (int m2 = 0; m2 < MR; m2 += 2) {
            ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                  su(ws + sw_fn(wrw * 32 + m2 * 8 + b_row, b_col)));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                  su(as + sw_fn(wtk * 32 + mt * 16 + a_row, a_col)));
        }
        {
            const __half* wr = w_sc + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                db_cur[mr] = *reinterpret_cast<const __half2*>(wr + mr * 8);
            }
            const float* ar = a_sc + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                da_cur[mt][0] = ar[mt * 16];
                da_cur[mt][1] = ar[mt * 16 + 8];
            }
        }

#pragma unroll
        for (int ks = 0; ks < KB; ++ks) {
            if (ks + 1 < KB) {
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2) {
                    ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                          su(ws + sw_fn(wrw * 32 + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                          su(as + sw_fn(wtk * 32 + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
                }
                const __half* wr = w_sc + (ks + 1) * BR + r_off;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    db_nxt[mr] = *reinterpret_cast<const __half2*>(wr + mr * 8);
                }
                const float* ar = a_sc + (ks + 1) * BT + t_off;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    da_nxt[mt][0] = ar[mt * 16];
                    da_nxt[mt][1] = ar[mt * 16 + 8];
                }
            }

            float2 dbf[MR];
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                dbf[mr] = __half22float2(db_cur[mr]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = da_cur[mt][0];
                const float da1 = da_cur[mt][1];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3,
                           a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                           b_cur[mr][0], b_cur[mr][1]);
                    acc[mt][mr][0] = fmaf(static_cast<float>(c0), da0 * dbf[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf(static_cast<float>(c1), da0 * dbf[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf(static_cast<float>(c2i), da1 * dbf[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf(static_cast<float>(c3), da1 * dbf[mr].y, acc[mt][mr][3]);
                }
            }

            if (ks + 1 < KB) {
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    b_cur[mr][0] = b_nxt[mr][0];
                    b_cur[mr][1] = b_nxt[mr][1];
                    db_cur[mr] = db_nxt[mr];
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) a_cur[mt][q] = a_nxt[mt][q];
                    da_cur[mt][0] = da_nxt[mt][0];
                    da_cur[mt][1] = da_nxt[mt][1];
                }
            }
        }

        st_rd ^= 1;
        st_wr ^= 1;
    }

    // Reload epilogue fields from __grid_constant__ PipeArgs to avoid keeping them live across the K-loop.
    const PipeSeg& eseg = p.seg[si];
    const float sc = eseg.out_scale;
    const float* const rg_ptr = eseg.row_gate;
    float* const dst_f = eseg.dst;
    const int64_t dst_ld = eseg.ld;
    const int epi = eseg.epi;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            const float rg_mul = rg_ptr ? (1.0f / (1.0f + expf(-rg_ptr[tk]))) : 1.0f;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg_rows) {
                    float v0 = (sc == 1.0f) ? acc[mt][mr][2 * h] : acc[mt][mr][2 * h] * sc;
                    float v1 = (sc == 1.0f) ? acc[mt][mr][2 * h + 1] : acc[mt][mr][2 * h + 1] * sc;
                    if (rg_ptr) {
                        v0 *= rg_mul;
                        v1 *= rg_mul;
                    }
                    pipe_store_pair(dst_f, tk, dst_ld, r, seg_rows, v0, v1, epi);
                }
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Pipe64x128Bk64: 64x128 BK=64 ST=2, 256 threads (8 warps), 26,624 B static SMEM -> 2 CTAs/SM, 0 opt-in.
__global__ void __launch_bounds__(256, 2)
prefill_q8_pipe64x128_bk64_kernel(const STRATA_PIPE_ADA_GRID_CONST PipeArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(128) unsigned char raw[kPipe64x128Bk64SmemBytes];
    pipe_gemm_body<64, 128, 64>(p, raw);
#else
    (void) p;
    __trap();
#endif
}

// Pipe128x128Bk128: 128x128 BK=128 ST=2, 512 threads (16 warps), 71,680 B dynamic opt-in SMEM -> 1 CTA/SM, 0 spills.
__global__ void __launch_bounds__(512, 1)
prefill_q8_pipe128x128_bk128_kernel(const STRATA_PIPE_ADA_GRID_CONST PipeArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) unsigned char raw[];
    pipe_gemm_body<128, 128, 128>(p, raw);
#else
    (void) p;
    __trap();
#endif
}

inline bool ensure_ptx80_ready(int dev, cudaStream_t st) noexcept {
    const int8_t st8 = g_ptx80_ready[dev].load(std::memory_order_acquire);
    if (st8 != 0) return st8 > 0;
    if (stream_is_capturing(st)) return false;
    cudaFuncAttributes fa64{};
    const cudaError_t e64 = cudaFuncGetAttributes(&fa64, prefill_q8_pipe64x128_bk64_kernel);
    if (e64 != cudaSuccess) {
        (void) cudaGetLastError();
        if (!is_capture_error(e64) &&
            (e64 == cudaErrorNoKernelImageForDevice || e64 == cudaErrorInvalidDeviceFunction)) {
            g_ptx80_ready[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    cudaFuncAttributes fa128{};
    const cudaError_t e128 = cudaFuncGetAttributes(&fa128, prefill_q8_pipe128x128_bk128_kernel);
    if (e128 != cudaSuccess) {
        (void) cudaGetLastError();
        if (!is_capture_error(e128) &&
            (e128 == cudaErrorNoKernelImageForDevice || e128 == cudaErrorInvalidDeviceFunction)) {
            g_ptx80_ready[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    const bool ok = (fa64.ptxVersion >= 80 && fa64.binaryVersion >= 80 &&
                     fa128.ptxVersion >= 80 && fa128.binaryVersion >= 80);
    g_ptx80_ready[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

inline bool ensure_smem_128(int dev, cudaStream_t st) noexcept {
    const int8_t st8 = g_smem128_ready[dev].load(std::memory_order_acquire);
    if (st8 != 0) return st8 > 0;
    if (stream_is_capturing(st)) return false;
    const cudaError_t e = cudaFuncSetAttribute(
        prefill_q8_pipe128x128_bk128_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kPipe128x128Bk128SmemBytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        if (!is_capture_error(e) &&
            (e == cudaErrorInvalidValue || e == cudaErrorNoKernelImageForDevice ||
             e == cudaErrorInvalidDeviceFunction)) {
            g_smem128_ready[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    g_smem128_ready[dev].store(1, std::memory_order_release);
    return true;
}

}  // namespace

bool prefill_q8_pipe_ada_enabled() noexcept {
    const int ov = g_pipe_ada_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return strata::poly::cuda_detail::cuda_autotune_enabled() &&
           strata::poly::cuda_detail::active_cuda_tier_defaults().cuda_q8_ldsm_pipe;
}

void prefill_q8_pipe_ada_override(int mode) noexcept {
    g_pipe_ada_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_relaxed);
}

void prefill_q8_pipe_ada_preload(int device) noexcept {
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const int dev = (device < 0) ? prev : device;
    if (dev < 0 || dev >= 64) return;
    bool restore = false;
    if (dev != prev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        restore = true;
    }
    int dchk = 0;
    int major = 0;
    int max_smem_optin = 0;
    if (get_pipe_caps(dchk, major, max_smem_optin) && dchk == dev) {
        if (ensure_ptx80_ready(dev, nullptr) && max_smem_optin >= kPipe128x128Bk128SmemBytes) {
            (void) ensure_smem_128(dev, nullptr);
        }
    }
    if (restore) {
        if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
    }
}

bool prefill_q8_pipe_ada_try(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows,
                             Epilogue epi, void* stream) {
    if (!prefill_q8_pipe_ada_enabled()) return false;
    if (!seg || !act || nseg < 1 || nseg > kMaxSegments || rows < 1536 || w_cols <= 0 || (w_cols & 63) != 0) {
        return false;
    }
    if (rows > static_cast<int64_t>(INT_MAX - 127) || w_cols > static_cast<int64_t>(INT_MAX)) return false;
    if ((reinterpret_cast<uintptr_t>(act) & 15u) != 0u) return false;

    int dev = 0;
    int major = 0;
    int max_smem_optin = 0;
    if (!get_pipe_caps(dev, major, max_smem_optin)) return false;

    int64_t tiles_128_64 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (!s.w || !s.w_scales_t || !s.dst || s.rows <= 0 ||
            s.rows > static_cast<int64_t>(INT_MAX - 127) || s.ld_dst < s.rows) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(s.w) & 15u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(s.w_scales_t) & 15u) != 0u) return false;
        tiles_128_64 += (s.rows + 127) / 128;
    }
    if (tiles_128_64 <= 0 || tiles_128_64 > static_cast<int64_t>(INT_MAX - 8)) return false;
    const int tiles_128 = static_cast<int>(tiles_128_64);

    const PipeAdaVariant var = pick_pipe_ada_variant(rows, tiles_128, w_cols, max_smem_optin, tile_hint());
    if (var == PipeAdaVariant::None) return false;

    const int bt = (var == PipeAdaVariant::Pipe128x128Bk128) ? 128 : 64;
    const int bk = (var == PipeAdaVariant::Pipe128x128Bk128) ? 128 : 64;
    const int64_t tok_tiles_64 = (rows + bt - 1) / bt;
    if (tok_tiles_64 <= 0 || tok_tiles_64 > static_cast<int64_t>(INT_MAX / 8)) return false;
    const int64_t grid64 = tok_tiles_64 * tiles_128_64;
    if (grid64 <= 0 || grid64 > static_cast<int64_t>(INT_MAX)) return false;

    const cudaStream_t st = cs(stream);
    if (!ensure_ptx80_ready(dev, st)) return false;
    if (var == PipeAdaVariant::Pipe128x128Bk128 && !ensure_smem_128(dev, st)) return false;

    PipeArgs p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        const int seg_epi = (s.epi_override >= 0) ? s.epi_override : static_cast<int>(epi);
        p.seg[i] = {s.w, s.w_scales_t, s.dst, s.ld_dst, s.out_scale,
                    static_cast<int>(s.rows), static_cast<int>(scale_plane_ld(s.rows)),
                    tiles, s.row_gate, seg_epi};
        tiles += static_cast<int>((s.rows + 127) / 128);
    }
    p.act_codes = static_cast<const int8_t*>(act);
    p.a_scale = act_scales(const_cast<void*>(act), rows, w_cols);
    p.nseg = nseg;
    p.ntok = static_cast<int>(rows);
    p.k_cols = static_cast<int>(w_cols);
    p.tok_tiles = static_cast<int>(tok_tiles_64);
    p.total_tiles = tiles;
    p.k_tiles = static_cast<int>(w_cols / bk);
    p.a_sc_ld = static_cast<int>(act_scale_ld(rows));

    const unsigned grid = static_cast<unsigned>(grid64);
    if (var == PipeAdaVariant::Pipe128x128Bk128) {
        prefill_q8_pipe128x128_bk128_kernel<<<grid, 512, kPipe128x128Bk128SmemBytes, st>>>(p);
        ck_pipe("pipe128x128_bk128");
    } else {
        prefill_q8_pipe64x128_bk64_kernel<<<grid, 256, 0, st>>>(p);
        ck_pipe("pipe64x128_bk64");
    }
    return true;
}

}  // namespace strata::poly::prefill_q8

#endif  // CUDA-only
