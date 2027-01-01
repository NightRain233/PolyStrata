// src/poly/qwen4_qsa_score_v3_ldm.cu - CUDA SM80+ V3-LDM BF16 QSA prompt scorer
// (reusable per-device BF16 idx_pool scratch + cp.async.cg + XOR-swizzled ldmatrix.x4 + float4 epilogue).
//
// 0-ULP bit-exact with block_scores_bf16_kernel in qwen4_qsa_select.cu across single-segment and
// 2-segment KV CoW idx_pool layouts, odd rows, unaligned score_stride, causal tails, and block tails.
#include "qwen4_qsa_score_v3_ldm.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly {

void q4_qsa_score_v3_ldm_override(int) noexcept {}

QsaScoreBf16PoolScope::QsaScoreBf16PoolScope(const float*, const float*, int, int, void*, bool) noexcept {}

QsaScoreBf16PoolScope::~QsaScoreBf16PoolScope() noexcept = default;

bool q4_qsa_score_v3_ldm_try(const float*, const float*, const float*, int,
                             float*, int, int, int, int, int,
                             int64_t, int, void*, const long long*) noexcept {
    return false;
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_score_v3_ldm_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#elif !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_tier_query.hpp"
#include "qwen4_qsa_score_f16acc_ada.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::poly {
namespace {

constexpr int IDX_DIM = 128;
constexpr int IDX_HEADS = 4;
constexpr int BF_QT = 32;
constexpr int BF_NB = 64;
constexpr int V3_LDM_SMEM = 2 * BF_NB * IDX_DIM * static_cast<int>(sizeof(uint16_t));  // 32,768 B
constexpr size_t kMinFreeHeadroomBytes = size_t(512) << 20;  // 512 MiB headroom before cudaMalloc
constexpr size_t kPoolAllocGranularity = size_t(1) << 20;    // 1 MiB growth granularity
constexpr size_t kMaxPoolScratchBytes = size_t(64) << 20;    // 64 MiB retention cap (up to ~1M-token context)

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

std::atomic<int> g_v3_ldm_override{-1};  // -1 = auto/enabled (honors STRATA_CUDA_AUTOTUNE), 0 = force off, 1 = force on

bool v3_ldm_enabled() noexcept {
    const int ov = g_v3_ldm_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0 && !cuda_detail::cuda_autotune_enabled()) return false;
    return true;
}

thread_local const QsaScoreBf16PoolScope::Binding* t_active_bf16_scope = nullptr;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float sel_neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ uint32_t bf2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void cp16_cg(void* smem, const void* gmem, bool pred) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                      const void* smem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(sa));
}

__device__ __forceinline__ void mma_bf16_sel(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Converts [0..max_blocks) of FP32 idx_pool (single-seg or 2-seg CoW) into contiguous BF16[max_blocks * 128]
// using cvt.rn.bf16x2.f32 (0-ULP identical to block_scores_bf16_kernel's inline bf2_cvt).
// 1 warp (32 lanes) converts 1 block (128 floats = 32 float4 -> 32 uint2); 8 blocks per 256-thread CTA.
template <bool TWO_SEG>
__global__ void __launch_bounds__(256)
f32_to_bf16_pool_kernel(const float* __restrict__ idx_pool,
                        const float* __restrict__ pfx_idx_pool,
                        int pfx_blocks,
                        uint16_t* __restrict__ bf16_pool,
                        int max_blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (!TWO_SEG) {
        (void) pfx_idx_pool;
        (void) pfx_blocks;
    }
    const int b = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (b >= max_blocks) return;
    const int c = static_cast<int>(threadIdx.x & 31) * 4;
    float4 v;
    if constexpr (TWO_SEG) {
        const float* const rp = (b < pfx_blocks)
                                    ? (pfx_idx_pool + static_cast<size_t>(b) * IDX_DIM)
                                    : (idx_pool + static_cast<size_t>(b - pfx_blocks) * IDX_DIM);
        v = __ldg(reinterpret_cast<const float4*>(rp + c));
    } else {
        v = __ldg(reinterpret_cast<const float4*>(idx_pool + static_cast<size_t>(b) * IDX_DIM + c));
    }
    *reinterpret_cast<uint2*>(bf16_pool + static_cast<size_t>(b) * IDX_DIM + c) =
        make_uint2(bf2_cvt(v.x, v.y), bf2_cvt(v.z, v.w));
#else
    (void) idx_pool;
    (void) pfx_idx_pool;
    (void) pfx_blocks;
    (void) bf16_pool;
    (void) max_blocks;
#endif
}

// SM80+ V3-LDM BF16 QSA scorer:
//   - BF_QT = 32 queries/CTA (8 warps x 4 queries/warp, 16 query-head rows/warp), BF_NB = 64 blocks/stage
//   - Double-buffered XOR-swizzled SMEM (2 * 64 * 128 * 2B = 32,768 B; phys_chunk = chunk ^ (row & 7))
//   - Async 16B global->SMEM K-tile loads via cp.async.cg.shared.global (zero-filled past hi)
//   - ldmatrix.sync.aligned.m8n8.x4.shared.b16 feeding mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - Coalesced float4 epilogue with scalar fallback for tail/unaligned score_stride
__global__ void __launch_bounds__(256, 2)
block_scores_bf16_v3_ldm_kernel(const float* __restrict__ idx_q,
                                const uint16_t* __restrict__ bf16_pool,
                                float* __restrict__ score,
                                int score_stride,
                                int max_blocks,
                                int idx_block,
                                long long pos,
                                int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int q0 = static_cast<int>(blockIdx.x) * BF_QT;
    if (q0 >= rows) return;
    const int q_end = (q0 + BF_QT < rows) ? (q0 + BF_QT) : rows;
    const long long hi_nv = (pos + static_cast<long long>(q_end)) / static_cast<long long>(idx_block);
    const int64_t hi_clamped = hi_nv > 0LL ? static_cast<int64_t>(hi_nv) : static_cast<int64_t>(0);
    const int64_t hi = (hi_clamped < static_cast<int64_t>(max_blocks))
                           ? hi_clamped
                           : static_cast<int64_t>(max_blocks);
    const int64_t first = static_cast<int64_t>(blockIdx.y) * BF_NB;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * BF_NB;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(IDX_DIM));
    const float NEG = sel_neg_inf();

    uint32_t qa[IDX_DIM / 16][4];
    long long nbid[2];
    int qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + (r >> 2);
        nbid[half] = qrow[half] < rows ? ((pos + static_cast<long long>(qrow[half]) + 1LL) / idx_block) : 0LL;
        const float* const qp =
            idx_q + static_cast<size_t>(qrow[half] < rows ? qrow[half] : 0) * IDX_HEADS * IDX_DIM +
            static_cast<size_t>(r & 3) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2_cvt(v.x, v.y);
            }
        }
    }

    // Issue 64-block BF16 K-tile load via cp.async.cg into XOR-swizzled SMEM (4 x 16B chunks per thread).
    auto issue_cp_stage = [&](int buf_idx, int64_t stage_b0) {
        uint16_t* const dst_stage = ksm + buf_idx * (BF_NB * IDX_DIM);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = i * 256 + t;        // 0..1023 (64 rows * 16 chunks of 16B)
            const int row = e >> 4;           // 0..63
            const int chunk = e & 15;         // 0..15 (8 BF16 elements = 16B)
            const int phys_chunk = chunk ^ (row & 7);
            const int64_t idx_b = stage_b0 + row;
            const bool in_bounds = (idx_b < hi);
            uint16_t* const smem_ptr = dst_stage + row * IDX_DIM + phys_chunk * 8;
            const void* const gmem_ptr =
                in_bounds ? static_cast<const void*>(bf16_pool + static_cast<size_t>(idx_b) * IDX_DIM + chunk * 8)
                          : static_cast<const void*>(bf16_pool);
            cp16_cg(smem_ptr, gmem_ptr, in_bounds);
        }
        cp_commit();
    };

    // Per-lane ldmatrix.sync.aligned.m8n8.x4.shared.b16 coordinates:
    //   lanes  0..7  -> N_tile0, K=0..7  (r0 -> b0 of acc[2*p+0])
    //   lanes  8..15 -> N_tile0, K=8..15 (r1 -> b1 of acc[2*p+0])
    //   lanes 16..23 -> N_tile1, K=0..7  (r2 -> b0 of acc[2*p+1])
    //   lanes 24..31 -> N_tile1, K=8..15 (r3 -> b1 of acc[2*p+1])
    const int mat_id = lane >> 3;        // 0..3
    const int row_in_8 = lane & 7;       // 0..7
    const int n_off = mat_id >> 1;       // 0 or 1
    const int k_half = mat_id & 1;       // 0 or 1

    int buf = 0;
    if (first < hi) {
        issue_cp_stage(0, first);
    }

    for (int64_t b0 = first; b0 < static_cast<int64_t>(max_blocks); b0 += stride) {
        if (b0 >= hi) {
            // Fill masked tail [b0, min(b0 + BF_NB, max_blocks)) with -INF.
            const int64_t rem = static_cast<int64_t>(max_blocks) - b0;
            const int nb_here =
                static_cast<int>(rem < static_cast<int64_t>(BF_NB) ? rem : static_cast<int64_t>(BF_NB));
            const int q_cnt = q_end - q0;
            for (int e = t; e < q_cnt * nb_here; e += 256) {
                const int qr = e / nb_here;
                const int bc = e - qr * nb_here;
                score[static_cast<size_t>(q0 + qr) * static_cast<size_t>(score_stride) +
                      static_cast<size_t>(b0 + bc)] = NEG;
            }
            continue;
        }

        const bool more = (b0 + stride < hi);
        if (more) {
            issue_cp_stage(1 - buf, b0 + stride);
            cp_wait_group<1>();
        } else {
            cp_wait_group<0>();
        }
        __syncthreads();

        const uint16_t* const keys = ksm + buf * (BF_NB * IDX_DIM);
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
            const int phys_chunk = (2 * k + k_half) ^ row_in_8;
            const int chunk_col = phys_chunk * 8;
#pragma unroll
            for (int p = 0; p < (BF_NB / 16); ++p) {
                const int smem_row = (2 * p + n_off) * 8 + row_in_8;
                uint32_t b0_r, b1_r, b2_r, b3_r;
                ldsm4(b0_r, b1_r, b2_r, b3_r, keys + smem_row * IDX_DIM + chunk_col);
                mma_bf16_sel(acc[2 * p + 0], qa[k], b0_r, b1_r);
                mma_bf16_sel(acc[2 * p + 1], qa[k], b2_r, b3_r);
            }
        }

#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) {
            const int64_t b_tile = b0 + static_cast<int64_t>(n) * 8;
            const int64_t b_lane = b_tile + static_cast<int64_t>(lid) * 2;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float v0 = fmaxf(acc[n][half * 2 + 0], 0.f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                float v1 = fmaxf(acc[n][half * 2 + 1], 0.f);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);

                const int64_t nb = static_cast<int64_t>(nbid[half]);
                const float s0 = (b_lane < nb) ? (v0 * inv_sqrt_d) : NEG;
                const float s1 = (b_lane + 1 < nb) ? (v1 * inv_sqrt_d) : NEG;
                const float s2 = __shfl_xor_sync(0xffffffffu, s0, 1);
                const float s3 = __shfl_xor_sync(0xffffffffu, s1, 1);

                if ((gid & 3) == 0 && qrow[half] < rows) {
                    float* const dst_row =
                        score + static_cast<size_t>(qrow[half]) * static_cast<size_t>(score_stride);
                    const bool row_aligned16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;
                    if (row_aligned16 && b_tile + 8 <= static_cast<int64_t>(max_blocks)) {
                        if ((lid & 1) == 0) {
                            *reinterpret_cast<float4*>(dst_row + b_lane) = make_float4(s0, s1, s2, s3);
                        }
                    } else {
                        if (b_lane < static_cast<int64_t>(max_blocks)) dst_row[b_lane] = s0;
                        if (b_lane + 1 < static_cast<int64_t>(max_blocks)) dst_row[b_lane + 1] = s1;
                    }
                }
            }
        }

        if (more) {
            __syncthreads();
            buf = 1 - buf;
        }
    }
#else
    (void) idx_q;
    (void) bf16_pool;
    (void) score;
    (void) score_stride;
    (void) max_blocks;
    (void) idx_block;
    (void) pos;
    (void) rows;
#endif
}

// Per-device reusable BF16 idx_pool scratch (no static-destructor cudaFree to avoid CUDA driver teardown issues).
struct Bf16PoolScratch {
    std::mutex mu;
    uint16_t* ptr = nullptr;
    size_t bytes = 0;
    bool busy = false;
    bool event_valid = false;
    bool has_last_stream = false;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t done_event = nullptr;
};
Bf16PoolScratch g_bf16_pool[64];

bool is_stream_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return true;
    }
    return false;
}

bool v3_ldm_device_ready(int& dev_out, int& sms_out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> state[64];  // 0 = unknown, 1 = ready, -1 = unsupported
    static std::atomic<int> sm_count[64];
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0;
        int sms = 0;
        bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && maj >= 8;
        if (ok) {
            cudaFuncAttributes fa_f32{}, fa_sc{};
            ok = (cudaFuncGetAttributes(&fa_f32, f32_to_bf16_pool_kernel<false>) == cudaSuccess) &&
                 (cudaFuncGetAttributes(&fa_sc, block_scores_bf16_v3_ldm_kernel) == cudaSuccess) &&
                 (fa_f32.ptxVersion >= 80 || fa_f32.binaryVersion >= 80) &&
                 (fa_sc.ptxVersion >= 80 || fa_sc.binaryVersion >= 80);
        }
        if (ok) {
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
                cudaGetLastError();
                sms = 64;
            }
            sm_count[dev].store(sms, std::memory_order_relaxed);
        }
        cudaGetLastError();
        st = ok ? 1 : -1;
        state[dev].store(st, std::memory_order_release);
    }
    if (st <= 0) return false;
    sms_out = sm_count[dev].load(std::memory_order_relaxed);
    return sms_out > 0;
}

// Acquires exclusive ownership of g_bf16_pool[dev], lazily growing to hold max_blocks BF16 rows
// (capped at kMaxPoolScratchBytes) while preserving >= 512 MiB free VRAM headroom.
// Eagerly creates done_event while dev is verified current. Returns nullptr on busy/cap/OOM/error.
uint16_t* acquire_bf16_pool_scratch(int dev, int max_blocks, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 64 || max_blocks <= 0) return nullptr;
    const size_t want_bytes = static_cast<size_t>(max_blocks) * IDX_DIM * sizeof(uint16_t);
    if (want_bytes > kMaxPoolScratchBytes) return nullptr;
    const size_t target_bytes = std::min(
        kMaxPoolScratchBytes,
        ((want_bytes + kPoolAllocGranularity - 1u) / kPoolAllocGranularity) * kPoolAllocGranularity);

    Bf16PoolScratch& ps = g_bf16_pool[dev];
    std::lock_guard<std::mutex> lk(ps.mu);
    if (ps.busy) return nullptr;

    if (ps.done_event == nullptr) {
        if (cudaEventCreateWithFlags(&ps.done_event, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            ps.done_event = nullptr;
            return nullptr;
        }
    }

    if (ps.bytes < want_bytes) {
        size_t free_b = 0;
        size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        cuda_detail::cuda_tier_query_register_anchor();
        free_b = cuda_detail::cuda_tier_uma_clamp_free(free_b, total_b);
        const size_t alloc_bytes = (target_bytes >= want_bytes) ? target_bytes : want_bytes;
        if (free_b <= kMinFreeHeadroomBytes || free_b - kMinFreeHeadroomBytes < alloc_bytes) {
            return nullptr;
        }
        void* next = nullptr;
        if (cudaMalloc(&next, alloc_bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (ps.ptr != nullptr) {
            if (ps.event_valid && ps.done_event != nullptr) {
                (void) cudaEventSynchronize(ps.done_event);
                cudaGetLastError();
            } else if (ps.has_last_stream) {
                (void) cudaStreamSynchronize(ps.last_stream);
                cudaGetLastError();
            }
            (void) cudaFree(ps.ptr);
            cudaGetLastError();
            ps.event_valid = false;
            ps.has_last_stream = false;
            ps.last_stream = nullptr;
        }
        ps.ptr = static_cast<uint16_t*>(next);
        ps.bytes = alloc_bytes;
    }

    if (ps.has_last_stream && ps.last_stream != st) {
        if (ps.event_valid && ps.done_event != nullptr) {
            if (cudaStreamWaitEvent(st, ps.done_event, 0) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
        } else {
            if (cudaStreamSynchronize(ps.last_stream) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            ps.has_last_stream = false;
            ps.last_stream = nullptr;
        }
    }
    ps.busy = true;
    return ps.ptr;
}

void release_bf16_pool_scratch(int dev, cudaStream_t st, bool launched) noexcept {
    if (dev < 0 || dev >= 64) return;
    Bf16PoolScratch& ps = g_bf16_pool[dev];
    std::lock_guard<std::mutex> lk(ps.mu);
    if (launched) {
        if (!is_stream_capturing(st) && ps.done_event != nullptr &&
            cudaEventRecord(ps.done_event, st) == cudaSuccess) {
            ps.event_valid = true;
            ps.has_last_stream = true;
            ps.last_stream = st;
        } else {
            cudaGetLastError();
            if (!is_stream_capturing(st)) {
                (void) cudaStreamSynchronize(st);
                cudaGetLastError();
            }
            ps.event_valid = false;
            ps.has_last_stream = false;
            ps.last_stream = nullptr;
        }
    }
    ps.busy = false;
}

bool launch_f32_to_bf16_pool(const float* idx_pool, const float* pfx_pool, int pfx_blocks,
                             uint16_t* bf16_buf, int max_blocks, cudaStream_t st) noexcept {
    const unsigned grid = static_cast<unsigned>((max_blocks + 7) / 8);
    if (pfx_pool != nullptr && pfx_blocks > 0) {
        f32_to_bf16_pool_kernel<true><<<grid, 256, 0, st>>>(idx_pool, pfx_pool, pfx_blocks, bf16_buf, max_blocks);
    } else {
        f32_to_bf16_pool_kernel<false><<<grid, 256, 0, st>>>(idx_pool, nullptr, 0, bf16_buf, max_blocks);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    return true;
}

bool launch_v3_ldm_score(const float* idx_q, const uint16_t* bf16_buf,
                         float* score, int score_stride, int max_blocks,
                         int idx_block, int64_t pos, int rows, int sms, cudaStream_t st) noexcept {
    const int tiles = (rows + BF_QT - 1) / BF_QT;
    const int stages = (max_blocks + BF_NB - 1) / BF_NB;
    int stripes = (4 * sms + tiles - 1) / tiles;
    if (stripes > std::max(1, stages / 8)) stripes = std::max(1, stages / 8);
    if (stripes < 1) stripes = 1;
    // Tile-first grid: concurrent query tiles share each key stripe in L2 (0-ULP identical).
    block_scores_bf16_v3_ldm_kernel<<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(stripes)),
                                      256, V3_LDM_SMEM, st>>>(
        idx_q, bf16_buf, score, score_stride, max_blocks, idx_block, static_cast<long long>(pos), rows);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }
    return true;
}

bool validate_pool_ptrs(const float* idx_pool, const float* pfx_pool, int pfx_blocks, int max_blocks,
                        const float*& norm_pfx, int& norm_pfx_blocks) noexcept {
    if (max_blocks <= 0 || pfx_blocks < 0) return false;
    if (pfx_blocks > 0 && !pfx_pool) return false;
    const bool two_seg = (pfx_pool != nullptr && pfx_blocks > 0);
    if (two_seg && (reinterpret_cast<uintptr_t>(pfx_pool) & 15u) != 0u) return false;
    if (!idx_pool && (!two_seg || max_blocks > pfx_blocks)) return false;
    if (idx_pool && (reinterpret_cast<uintptr_t>(idx_pool) & 15u) != 0u) return false;
    norm_pfx = two_seg ? pfx_pool : nullptr;
    norm_pfx_blocks = two_seg ? pfx_blocks : 0;
    return true;
}

}  // namespace

void q4_qsa_score_v3_ldm_override(int mode) noexcept {
    g_v3_ldm_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_relaxed);
}

QsaScoreBf16PoolScope::QsaScoreBf16PoolScope(const float* idx_pool, const float* pfx_pool, int pfx_blocks,
                                             int max_blocks, void* stream, bool enable) noexcept {
    if (!enable || !v3_ldm_enabled() || q4_qsa_score_f16acc_ada_ready(stream)) return;

    const float* norm_pfx = nullptr;
    int norm_pfx_blocks = 0;
    if (!validate_pool_ptrs(idx_pool, pfx_pool, pfx_blocks, max_blocks, norm_pfx, norm_pfx_blocks)) return;

    const cudaStream_t st = cs(stream);
    if (is_stream_capturing(st)) return;

    int dev = -1;
    int sms = 0;
    if (!v3_ldm_device_ready(dev, sms)) return;

    uint16_t* const dst = acquire_bf16_pool_scratch(dev, max_blocks, st);
    if (!dst) return;

    if (!launch_f32_to_bf16_pool(idx_pool, norm_pfx, norm_pfx_blocks, dst, max_blocks, st)) {
        release_bf16_pool_scratch(dev, st, /*launched=*/false);
        return;
    }

    binding_.dev = dev;
    binding_.idx_pool = idx_pool;
    binding_.pfx_pool = norm_pfx;
    binding_.pfx_blocks = norm_pfx_blocks;
    binding_.max_blocks = max_blocks;
    binding_.bf16_buf = dst;
    binding_.stream = stream;

    prev_tls_ = t_active_bf16_scope;
    t_active_bf16_scope = &binding_;
    dev_ = dev;
    stream_ = stream;
    active_ = true;
}

QsaScoreBf16PoolScope::~QsaScoreBf16PoolScope() noexcept {
    if (!active_) return;
    t_active_bf16_scope = prev_tls_;
    release_bf16_pool_scratch(dev_, cs(stream_), /*launched=*/true);
    active_ = false;
}

bool q4_qsa_score_v3_ldm_try(const float* idx_q, const float* idx_pool,
                             const float* pfx_pool, int pfx_blocks,
                             float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at) noexcept {
    if (!v3_ldm_enabled()) return false;
    if (at != nullptr) return false;
    if (rows <= 16 || max_blocks <= 0 || idx_heads != IDX_HEADS || idx_dim != IDX_DIM || idx_block <= 0) return false;
    if (score_stride < max_blocks || !idx_q || !score) return false;
    if ((reinterpret_cast<uintptr_t>(idx_q) & 15u) != 0u) return false;

    const cudaStream_t st = cs(stream);
    if (is_stream_capturing(st)) return false;

    int dev = -1;
    int sms = 0;
    if (!v3_ldm_device_ready(dev, sms)) return false;

    // 1. Active thread_local scope check: reuse cached BF16 pool ONLY on exact key match;
    //    on mismatch, fail closed (return false) so we never reuse stale data or clobber the active scope's scratch.
    if (const QsaScoreBf16PoolScope::Binding* const sc = t_active_bf16_scope; sc != nullptr) {
        const float* norm_pfx = nullptr;
        int norm_pfx_blocks = 0;
        if (!validate_pool_ptrs(idx_pool, pfx_pool, pfx_blocks, max_blocks, norm_pfx, norm_pfx_blocks)) return false;
        const bool match = (sc->dev == dev &&
                            sc->idx_pool == idx_pool &&
                            sc->pfx_pool == norm_pfx &&
                            sc->pfx_blocks == norm_pfx_blocks &&
                            sc->max_blocks == max_blocks &&
                            sc->stream == stream &&
                            sc->bf16_buf != nullptr);
        if (!match) return false;
        return launch_v3_ldm_score(idx_q, sc->bf16_buf, score, score_stride, max_blocks,
                                   idx_block, pos, rows, sms, st);
    }

    // 2. Un-scoped on-demand path: require >= 64 rows (tiles >= 2) and >= 512 causally active blocks
    //    to amortize F32->BF16 conversion, converting strictly conv_blocks = clamp((pos + rows) / idx_block, 0, max_blocks).
    if (rows < 64) return false;
    const int64_t hi_nv = (pos + static_cast<int64_t>(rows)) / static_cast<int64_t>(idx_block);
    const int conv_blocks = static_cast<int>(
        std::clamp<int64_t>(hi_nv, static_cast<int64_t>(0), static_cast<int64_t>(max_blocks)));
    if (conv_blocks < 512) return false;

    const float* norm_pfx = nullptr;
    int norm_pfx_blocks = 0;
    if (!validate_pool_ptrs(idx_pool, pfx_pool, pfx_blocks, conv_blocks, norm_pfx, norm_pfx_blocks)) return false;

    uint16_t* const buf = acquire_bf16_pool_scratch(dev, conv_blocks, st);
    if (!buf) return false;

    const bool conv_ok = launch_f32_to_bf16_pool(idx_pool, norm_pfx, norm_pfx_blocks, buf, conv_blocks, st);
    bool ok = conv_ok;
    if (ok) {
        ok = launch_v3_ldm_score(idx_q, buf, score, score_stride, max_blocks,
                                 idx_block, pos, rows, sms, st);
    }
    release_bf16_pool_scratch(dev, st, /*launched=*/conv_ok);
    return ok;
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_score_v3_ldm_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(f32_to_bf16_pool_kernel<false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(block_scores_bf16_v3_ldm_kernel));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif
