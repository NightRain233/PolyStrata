// src/poly/qwen4_gr_up_overlap_ada.cu - Zero-loss BF16 F32-acc GR up-projection with warp-split
// dual-mbarrier K-loop x r_bf16 DRAM overlap + SFU sigmoid (49,184 B opt-in SMEM, 2 CTAs/SM on Ada,
// STACK:0 LOCAL:0).
#include "qwen4_gr_up_overlap_ada.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_NO_GPU)

#include "cuda_hw_topo.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr size_t kOverlapSmemBytes = 49184u;  // stage_buf[0] (16 KiB) + stage_buf[1] (16 KiB) + rq_h0 (16 KiB) + 4 mbarriers (32 B)

std::atomic<int> g_gr_up_overlap_override{-1};
std::atomic<int8_t> g_gr_up_overlap_optin[64]{};  // 0 = unknown, 1 = ready, -1 = unsupported

std::mutex& optin_mutex() {
    static std::mutex m;
    return m;
}

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }
inline bool a16(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool a8(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }
inline bool a4(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ float gr_ovlp_sigmoid_sfu(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float2 gr_ovlp_bf16x2_to_f32x2(uint32_t packed) {
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t gr_ovlp_f32x2_to_bf16x2_rn(float lo, float hi) {
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t packed;
    memcpy(&packed, &b2, sizeof(packed));
    return packed;
}

__device__ __forceinline__ int8_t gr_ovlp_q8p_quant_clamp(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_cg(void* s, const void* gp, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(smem_u32(s)), "l"(gp), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    // .noinc: decrements pending count by 1 once all prior cp.async ops of this thread complete.
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}\n" ::"r"(smem_u32(b)), "r"(parity) : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}\n" ::"r"(smem_u32(b)), "r"(parity) : "memory");
#endif
}

// Bank-conflict-free XOR swizzle for compact KS=32 xs/ws tiles (64 B/row = 16 banks; 4 chunks of 16 B).
__device__ __forceinline__ int sw_kw(int row, int part) {
    return (row << 5) + ((part ^ ((row >> 1) & 3)) << 3);
}

// Bank-conflict-free XOR swizzle for compact 16 KiB r_bf16 half tiles (64 tok x 4 streams x 32 halves = 16 chunks/tok).
__device__ __forceinline__ int sw_r(int tl, int chunk) {
    return (tl << 7) + ((chunk ^ (tl & 7)) << 3);
}

#endif  // __CUDA_ARCH__ >= 800

// MIXED_MODE: 0 = skip mixed, 1 = write FP32 mixed, 2 = write BF16 mixed.
// Dynamic SMEM: 49,184 B (2 CTAs/SM under Ada 100 KiB opt-in SMEM), REG <= 128, STACK:0 LOCAL:0.
// Warp-split producers decouple SM80/SM89 per-thread cp.async FIFO:
//   - Warps 0..3 (tid < 128): load L2-hot lob+wup stages -> mb_kw[s]
//   - Warps 4..7 (tid >= 128): load cold DRAM r_bf16 half 0 during K-loop -> mb_r[0]
//   - Warps 0..3 at final K-step (k0 == K - 32): load r_bf16 half 1 into dead stage (s^1) -> mb_r[1]
template <int MIXED_MODE>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_mean_overlap_ada_kernel(const uint16_t* __restrict__ lob, const uint16_t* __restrict__ wup,
                                 const uint16_t* __restrict__ r_bf16, const float* __restrict__ rs,
                                 const float* __restrict__ w_norm, void* __restrict__ mixed,
                                 int8_t* __restrict__ q8p_codes, float* __restrict__ q8p_scales,
                                 int64_t q8p_sc_ld, int n, int n_embd, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 4, BM = 128, BD = 32, KC = 32;
    constexpr int kStageU16 = 8192;  // (BM + H*BD) * KC = 256 * 32 = 8192 uint16_t = 16,384 B
    extern __shared__ __align__(16) unsigned char dyn_sm[];
    uint16_t* sm_u16 = reinterpret_cast<uint16_t*>(dyn_sm);
    uint16_t* rq_h0 = sm_u16 + 2 * kStageU16;
    uint64_t* mb_kw = reinterpret_cast<uint64_t*>(dyn_sm + 49152u);
    uint64_t* mb_r = mb_kw + 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int d0 = static_cast<int>(blockIdx.x) * BD;

    if (tid == 0) {
        mbar_init(&mb_kw[0], 128u);
        mbar_init(&mb_kw[1], 128u);
        mbar_init(&mb_r[0], 128u);
        mbar_init(&mb_r[1], 128u);
    }
    __syncthreads();

    auto issue_kw_w03 = [&](int s, int k0) {
        uint16_t* xs = sm_u16 + s * kStageU16;
        uint16_t* ws = xs + BM * KC;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = tid + i * 128;
            const int row = u >> 2, part = u & 3, t = t0 + row;
            cp16_cg(xs + sw_kw(row, part), lob + static_cast<size_t>(t < n ? t : 0) * K + k0 + part * 8, t < n);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = tid + i * 128;
            const int col = u >> 2, part = u & 3, c = col / BD, dl = col - c * BD;
            cp16_cg(ws + sw_kw(col, part),
                    wup + (static_cast<size_t>(c) * n_embd + d0 + dl) * K + k0 + part * 8, true);
        }
        mbar_arrive_cp_async(&mb_kw[s]);
    };

    auto issue_r_128 = [&](uint16_t* dst, int ih, int local_tid, uint64_t* mb) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u = local_tid + j * 128;
            const int part = u & 3;
            const int row = u >> 2;
            const int c = row & 3;
            const int tl = row >> 2;
            const int t = t0 + (tl >> 3) * 16 + 8 * ih + (tl & 7);
            cp16_cg(dst + sw_r(tl, c * 4 + part),
                    r_bf16 + (static_cast<size_t>(t < n ? t : 0) * H + c) * n_embd + d0 + part * 8, t < n);
        }
        mbar_arrive_cp_async(mb);
    };

    if (tid < 128) {
        issue_kw_w03(0, 0);
    } else {
        issue_r_128(rq_h0, 0, tid - 128, &mb_r[0]);
    }

    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    uint32_t par_mask = 0u;  // bit 0 = mb_kw[0] parity, bit 1 = mb_kw[1] parity (scalar reg -> STACK:0)
    int s = 0;
    int rq_h1_stage = 1;

    const int a_row = warp * 16 + (lane & 15);
    const int m = lane >> 3;
    const int b_rbase = (m >> 1) * 8 + (lane & 7);

    for (int k0 = 0; k0 < K; k0 += KC) {
        if (k0 + KC < K) {
            if (tid < 128) {
                issue_kw_w03(s ^ 1, k0 + KC);
            }
        } else {
            // Final K-step (also handles K == 32 cleanly: stage 1 is unused while stage 0 executes).
            rq_h1_stage = s ^ 1;
            if (tid < 128) {
                issue_r_128(sm_u16 + rq_h1_stage * kStageU16, 1, tid, &mb_r[1]);
            }
        }

        mbar_wait(&mb_kw[s], (par_mask >> s) & 1u);
        par_mask ^= (1u << s);

        const uint16_t* X = sm_u16 + s * kStageU16;
        const uint16_t* W = X + BM * KC;
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            const int a_part = (kk >> 3) + (lane >> 4);
            const int b_part = (kk >> 3) + (m & 1);
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(X + sw_kw(a_row, a_part))));
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                             : "r"(smem_u32(W + sw_kw(nt * 8 + b_rbase, b_part))));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        if (k0 + KC < K) __syncthreads();
        s ^= 1;
    }

    const float inv_hc = 1.0f / float(H);
    const int tl_ep = warp * 8 + g;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        mbar_wait(&mb_r[i], 0u);

        const int t = t0 + warp * 16 + g + 8 * i;
        const bool ok = t < n;
        float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(rs + static_cast<size_t>(t) * H));
            rsv[0] = v.x;
            rsv[1] = v.y;
            rsv[2] = v.z;
            rsv[3] = v.w;
        }
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;

        const uint16_t* buf = (i == 0) ? rq_h0 : (sm_u16 + rq_h1_stage * kStageU16);
#pragma unroll
        for (int c = 0; c < H; ++c) {
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt) {
                const int d = d0 + dlt * 8 + 2 * q;
                const uint32_t rpack = *reinterpret_cast<const uint32_t*>(buf + sw_r(tl_ep, c * 4 + dlt) + 2 * q);
                const float2 rv = gr_ovlp_bf16x2_to_f32x2(rpack);
                const float2 wv = __ldg(reinterpret_cast<const float2*>(w_norm + static_cast<size_t>(c) * n_embd + d));
                a[dlt * 2] = fmaf(rv.x * rsv[c] * wv.x, gr_ovlp_sigmoid_sfu(acc[c * 4 + dlt][i * 2]), a[dlt * 2]);
                a[dlt * 2 + 1] =
                    fmaf(rv.y * rsv[c] * wv.y, gr_ovlp_sigmoid_sfu(acc[c * 4 + dlt][i * 2 + 1]), a[dlt * 2 + 1]);
            }
        }

        float y[8];
        float amax = 0.0f;
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            const float v0 = a[dlt * 2] * inv_hc;
            const float v1 = a[dlt * 2 + 1] * inv_hc;
            y[dlt * 2] = v0;
            y[dlt * 2 + 1] = v1;
            if constexpr (MIXED_MODE == 1) {
                if (ok) {
                    *reinterpret_cast<float2*>(reinterpret_cast<float*>(mixed) + static_cast<size_t>(t) * n_embd + d0 +
                                               dlt * 8 + 2 * q) = make_float2(v0, v1);
                }
            } else if constexpr (MIXED_MODE == 2) {
                if (ok) {
                    uint16_t* m16 =
                        reinterpret_cast<uint16_t*>(mixed) + static_cast<size_t>(t) * n_embd + d0 + dlt * 8 + 2 * q;
                    *reinterpret_cast<uint32_t*>(m16) = gr_ovlp_f32x2_to_bf16x2_rn(v0, v1);
                }
            }
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dq = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        const float idq = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t h[4];
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            h[dlt] = static_cast<uint32_t>(static_cast<uint8_t>(gr_ovlp_q8p_quant_clamp(y[dlt * 2], idq))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(gr_ovlp_q8p_quant_clamp(y[dlt * 2 + 1], idq))) << 8);
        }
        const bool odd = (q & 1) != 0;
        const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[2], 1);
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? h[1] : h[3], 1);
        if (ok) {
            uint32_t* qw = reinterpret_cast<uint32_t*>(q8p_codes + static_cast<size_t>(t) * static_cast<size_t>(n_embd) +
                                                       static_cast<size_t>(d0));
            const int qp = q >> 1;
            if (!odd) {
                qw[qp] = h[0] | (s0 << 16);
                qw[2 + qp] = h[1] | (s1 << 16);
            } else {
                qw[4 + qp] = s0 | (h[2] << 16);
                qw[6 + qp] = s1 | (h[3] << 16);
            }
            if (q == 0) {
                q8p_scales[static_cast<size_t>(d0 >> 5) * static_cast<size_t>(q8p_sc_ld) + static_cast<size_t>(t)] = dq;
            }
        } else if (q == 0 && static_cast<int64_t>(t) < q8p_sc_ld) {
            q8p_scales[static_cast<size_t>(d0 >> 5) * static_cast<size_t>(q8p_sc_ld) + static_cast<size_t>(t)] = 0.0f;
        }
    }
#else
    (void) lob;
    (void) wup;
    (void) r_bf16;
    (void) rs;
    (void) w_norm;
    (void) mixed;
    (void) q8p_codes;
    (void) q8p_scales;
    (void) q8p_sc_ld;
    (void) n;
    (void) n_embd;
    (void) K;
    __trap();
#endif
}

enum class OptInStatus : int8_t { kOk = 1, kUnsupported = -1, kTransientCapture = 0 };

inline bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported ||
           e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit;
}

template <typename Fn>
OptInStatus opt_in_one_kernel(Fn kernel) noexcept {
    cudaFuncAttributes attr{};
    const cudaError_t ae = cudaFuncGetAttributes(&attr, kernel);
    if (ae != cudaSuccess) {
        (void) cudaGetLastError();
        return is_capture_error(ae) ? OptInStatus::kTransientCapture : OptInStatus::kUnsupported;
    }
    // Require a compiled SM80+ kernel image (ptxVersion & binaryVersion >= 80) so a <SM80
    // build JIT'd onto an SM89+ GPU falls back cleanly instead of hitting the #else __trap().
    if (attr.ptxVersion < 80 || attr.binaryVersion < 80) {
        return OptInStatus::kUnsupported;
    }
    const cudaError_t se = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(kOverlapSmemBytes));
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        return is_capture_error(se) ? OptInStatus::kTransientCapture : OptInStatus::kUnsupported;
    }
    const cudaError_t ce = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        if (is_capture_error(ce)) return OptInStatus::kTransientCapture;
    }
    return OptInStatus::kOk;
}

}  // namespace

bool q4_gr_up_overlap_ada_enabled() noexcept {
    const int ov = g_gr_up_overlap_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return cuda_detail::cuda_autotune_enabled() &&
           cuda_detail::active_cuda_tier_defaults().cuda_gr_up_mbarrier_overlap;
}

void q4_gr_up_overlap_ada_override(int mode) noexcept {
    g_gr_up_overlap_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

void q4_gr_up_overlap_ada_preload(int device) noexcept {
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (dev < 0 || dev >= 64) return;
    if (g_gr_up_overlap_optin[dev].load(std::memory_order_acquire) != 0) return;

    std::lock_guard<std::mutex> lk(optin_mutex());
    if (g_gr_up_overlap_optin[dev].load(std::memory_order_relaxed) != 0) return;

    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
        const cudaError_t se = cudaSetDevice(dev);
        if (se == cudaSuccess) {
            restore = true;
        } else {
            (void) cudaGetLastError();
            if (!is_capture_error(se)) {
                g_gr_up_overlap_optin[dev].store(-1, std::memory_order_release);
            }
            return;
        }
    }

    int major = 0;
    int max_optin = 0;
    const cudaError_t e_maj = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    const cudaError_t e_opt =
        (e_maj == cudaSuccess) ? cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)
                               : e_maj;
    OptInStatus st = OptInStatus::kUnsupported;
    if (e_maj != cudaSuccess || e_opt != cudaSuccess) {
        (void) cudaGetLastError();
        if (is_capture_error(e_maj) || is_capture_error(e_opt)) st = OptInStatus::kTransientCapture;
    } else if (major >= 8 && max_optin >= static_cast<int>(kOverlapSmemBytes)) {
        st = opt_in_one_kernel(q4_gr_up_mean_overlap_ada_kernel<0>);
        if (st == OptInStatus::kOk) st = opt_in_one_kernel(q4_gr_up_mean_overlap_ada_kernel<1>);
        if (st == OptInStatus::kOk) st = opt_in_one_kernel(q4_gr_up_mean_overlap_ada_kernel<2>);
    }
    // Do not permanently poison g_gr_up_overlap_optin[dev] if a concurrent stream capture blocked opt-in.
    if (st != OptInStatus::kTransientCapture) {
        g_gr_up_overlap_optin[dev].store(st == OptInStatus::kOk ? 1 : -1, std::memory_order_release);
    }
    if (restore) (void) cudaSetDevice(prev);
}

bool q4_gr_up_overlap_ada_try(const uint16_t* lo, const uint16_t* wup, const uint16_t* r_bf16, const float* rs,
                              const float* w_norm, void* mixed, int8_t* codes, float* scales, int64_t sc_ld,
                              int n, int n_embd, int k, int mixed_mode, void* stream) {
    if (!q4_gr_up_overlap_ada_enabled()) return false;
    if (n <= 0 || n_embd <= 0 || (n_embd % 32) != 0 || k <= 0 || (k % 32) != 0 ||
        mixed_mode < 0 || mixed_mode > 2 || sc_ld < static_cast<int64_t>(n) ||
        !lo || !wup || !r_bf16 || !rs || !w_norm || !codes || !scales ||
        !a16(lo) || !a16(wup) || !a16(r_bf16) || !a16(rs) || !a8(w_norm) || !a16(codes) || !a4(scales)) {
        return false;
    }
    if (mixed_mode == 1 && (!mixed || !a8(mixed))) return false;
    if (mixed_mode == 2 && (!mixed || !a4(mixed))) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int8_t ready = g_gr_up_overlap_optin[dev].load(std::memory_order_acquire);
    if (ready < 0) return false;
    const cudaStream_t st = cs(stream);
    if (ready == 0) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cap_st != cudaStreamCaptureStatusNone) return false;
        q4_gr_up_overlap_ada_preload(dev);
        ready = g_gr_up_overlap_optin[dev].load(std::memory_order_acquire);
        if (ready != 1) return false;
    }

    const dim3 grid(static_cast<unsigned>(n_embd / 32), static_cast<unsigned>((n + 127) / 128));
    if (mixed_mode == 0) {
        q4_gr_up_mean_overlap_ada_kernel<0><<<grid, 256, kOverlapSmemBytes, st>>>(
            lo, wup, r_bf16, rs, w_norm, nullptr, codes, scales, sc_ld, n, n_embd, k);
    } else if (mixed_mode == 1) {
        q4_gr_up_mean_overlap_ada_kernel<1><<<grid, 256, kOverlapSmemBytes, st>>>(
            lo, wup, r_bf16, rs, w_norm, mixed, codes, scales, sc_ld, n, n_embd, k);
    } else {
        q4_gr_up_mean_overlap_ada_kernel<2><<<grid, 256, kOverlapSmemBytes, st>>>(
            lo, wup, r_bf16, rs, w_norm, mixed, codes, scales, sc_ld, n, n_embd, k);
    }
    checked_launch("q4_gr_up_mean_overlap_ada");
    return true;
}

}  // namespace strata::poly

#endif  // CUDA-only
